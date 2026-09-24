"""BaCR — Boundary-aware Conformal Recalibration.

Two stages, both operating on Stage-1 residuals with the point forecaster frozen:

**Stage 2 (offline, once).** Train the residual-quantile backbone on the
calibration split with the grid-summed pinball loss; early-stop on the
validation Winkler score of the nominal interval.

**Online recalibration (backbone frozen).** At every forecast origin ``t`` the
interval endpoints are read off the quantile grid at *effective* levels, and two
coupled mechanisms — one per step, one per period — keep them calibrated per
component:

1. *Quantile-level tracker* (ACI on the finite grid). Per component ``n`` and
   horizon ``h``, each endpoint with nominal level ``tau`` carries an adjustment
   ``d`` and is issued at ``Psi(tau + d)`` (linear interpolation between grid
   levels). On binary feedback::

       d <- clip( d + eta * (tau - 1[y_true < Psi(tau + d)]) )

   The clip keeps ``tau + d`` inside the grid and on its own side of the
   predicted median (*median inner wall*): an endpoint may widen toward the grid
   edge but never cross the median.

2. *Saturation-anchored affine recalibrator*. Every ``P`` origins, refit a
   per-component affine head on the last ``B`` origins::

       y_adj = center + exp(log_s_n) * (y - center) + b_n      (center = median)
       loss  = pinball(y_adj) + lambda * mean_n (log_s_n - kappa * Sat_n)^2

   ``Sat_n`` is the period-mean, horizon-max *widening saturation*: the fraction
   of the tracker's finite widening budget that component ``n`` spent pinned
   against the grid edge. A persistently strained component is therefore asked
   to expand its own quantile geometry, restoring level-adjustment headroom for
   the tracker. The head is the identity at initialisation. After each refit the
   tracker is reset and warm-started by replaying the just-ended period under
   the new head.

Only the head (``log_s``, ``b``) and the tracker state ``d`` are updated online;
the backbone's forward pass runs under ``no_grad`` throughout.

This file is the flattened, single-configuration form of the four-class chain in
the full release (``exp_conformal_stcp`` -> ``exp_adaptive_cp_pernode`` ->
``..._triggered`` -> ``..._head`` -> ``..._head_periodic``); every ablation
branch has been removed.
"""

import os
from collections import deque

import numpy as np
import torch
from torch import optim
from tqdm import tqdm

from bacr.backbone import QuantileBackbone
from bacr.metrics import PerNodeDataLogger

# Quantile grid: 0.01 .. 0.99 step 0.01. The 90% endpoints (0.05 / 0.95) thus
# keep a 0.04 widening budget toward the grid edges — the delta_max of the
# paper's margin analysis and the denominator of the saturation signal.
GRID_LO, GRID_HI, GRID_STEP = 0.01, 0.99, 0.01


def default_quantile_grid():
    return np.round(np.arange(GRID_LO, GRID_HI + GRID_STEP / 2.0, GRID_STEP),
                    4).tolist()


class EarlyStopping:
    """Keeps the best (lowest) validation score and its checkpoint."""

    def __init__(self, patience=7, verbose=False):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model, path, name="checkpoint.pth"):
        score = -val_loss
        if self.best_score is None or score >= self.best_score:
            self.best_score = score
            if self.verbose:
                print(f"Validation score improved "
                      f"({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving.")
            torch.save(model.state_dict(), os.path.join(path, name))
            self.val_loss_min = val_loss
            self.counter = 0
        else:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} / {self.patience}")
            self.early_stop = self.counter >= self.patience


class BaCR:
    def __init__(self, args, quantiles=None):
        self.args = args
        self.quantiles = list(quantiles or default_quantile_grid())
        self.q = np.asarray(self.quantiles, dtype=np.float64)
        self.device = self._acquire_device()

        # tracked endpoints of the nominal interval + the median (head centre)
        coverage = float(getattr(args.model, "coverage_level", 0.9))
        self.alpha = round(1.0 - coverage, 4)
        self.idx_lo = int(np.abs(self.q - (1.0 - coverage) / 2.0).argmin())
        self.idx_hi = int(np.abs(self.q - (1.0 + coverage) / 2.0).argmin())
        self.mid_idx = int(np.abs(self.q - 0.5).argmin())
        # finite widening budgets toward the grid edges
        self.budget_lo = max(self.q[self.idx_lo] - self.q[0], 1e-9)
        self.budget_hi = max(self.q[-1] - self.q[self.idx_hi], 1e-9)

        self.model = QuantileBackbone(args, self.quantiles).to(self.device)
        # per-component affine head — identity at initialisation
        n_nodes = int(args.model.n_nodes)
        self.log_scale = torch.zeros(n_nodes, device=self.device,
                                     requires_grad=True)
        self.bias = torch.zeros(n_nodes, device=self.device,
                                requires_grad=True)
        self.dm = None            # set by run.py (build_datamodule first!)
        self.data_logger = None

    def _acquire_device(self):
        if getattr(self.args, "use_gpu", True) and torch.cuda.is_available():
            device = torch.device(f"cuda:{int(getattr(self.args, 'gpu', 0))}")
        else:
            device = torch.device("cpu")
        print(f"[BaCR] device={device}")
        return device

    def _loader(self, split):
        if self.dm is None:
            raise ValueError("set exp.dm = build_datamodule(args, indices)")
        bs = int(getattr(self.args.dataset, "batch_size", 32))
        if split == "train":
            return self.dm.train_dataloader(batch_size=bs, shuffle=True)
        if split == "val":
            return self.dm.val_dataloader(batch_size=bs, shuffle=False)
        test_bs = int(getattr(self.args.dataset, "test_batch_size", bs))
        return self.dm.test_dataloader(batch_size=test_bs, shuffle=False)

    # ------------------------------------------------------------------ #
    # forward passes                                                     #
    # ------------------------------------------------------------------ #
    def _backbone(self, batch):
        """batch -> (y_pred [Q,B,T,N,F], y_true [B,T,N,F], mask [B,T,N,F])."""
        x = batch.x.to(self.device)
        y_true = batch.y.to(self.device)
        mask = getattr(batch, "mask_target", None)
        if mask is None:
            mask = getattr(batch, "mask", None)
        mask = mask.to(self.device) if mask is not None else torch.ones_like(y_true)
        if y_true.dim() == 3:
            y_true = y_true.unsqueeze(-1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(-1)
        u = getattr(batch, "u", None)
        u = u.to(self.device) if u is not None else None

        y_pred = self.model(x, u=u)
        assert y_pred.shape[0] == len(self.quantiles), \
            f"expected [Q,B,T,N,F] with Q={len(self.quantiles)}, got {tuple(y_pred.shape)}"
        return y_pred, y_true, mask

    def _head(self, y_pred):
        """Per-component affine map around the predicted median."""
        center = y_pred[self.mid_idx:self.mid_idx + 1]          # [1,B,T,N,F]
        scale = torch.exp(self.log_scale).view(1, 1, 1, -1, 1)
        bias = self.bias.view(1, 1, 1, -1, 1)
        return center + scale * (y_pred - center) + bias

    def _predict(self, batch):
        y_pred, y_true, mask = self._backbone(batch)
        return self._head(y_pred), y_true, mask

    # ------------------------------------------------------------------ #
    # losses and scores                                                  #
    # ------------------------------------------------------------------ #
    def _q_levels(self, like):
        return torch.tensor(self.quantiles, device=like.device,
                            dtype=like.dtype).view(-1, 1, 1, 1, 1)

    def _pinball(self, y_pred, y_true, mask):
        """Grid-summed pinball loss, averaged over valid positions."""
        q = self._q_levels(y_pred)
        err = y_true.unsqueeze(0) - y_pred
        pin = torch.maximum(q * err, (q - 1.0) * err)
        m = mask.unsqueeze(0).float()
        return (pin * m).sum() / (m.sum() + 1e-8)

    def _pernode_pinball(self, y_pred, y_true, mask):
        """Pinball loss averaged *within* each component, then across them, so
        every component contributes equally to the head refit regardless of how
        many valid observations it has."""
        q = self._q_levels(y_pred)
        err = y_true.unsqueeze(0) - y_pred
        pin = torch.maximum(q * err, (q - 1.0) * err)
        m = mask.unsqueeze(0).float()
        dims = (0, 1, 2, 4)
        per_node = (pin * m).sum(dim=dims) / (m.sum(dim=dims) + 1e-8)   # [N]
        return per_node.sum() / (per_node.numel() + 1e-8)

    def _interval_score(self, y_low, y_high, y_true, mask):
        """(Winkler, coverage, width) over valid positions; None if all masked."""
        mask = mask.bool()
        y_high = torch.max(y_high, y_low + 1e-4)
        width = y_high - y_low
        lower = (2.0 / self.alpha) * (y_low - y_true).clamp(min=0)
        upper = (2.0 / self.alpha) * (y_true - y_high).clamp(min=0)
        valid = (width + lower + upper)[mask]
        if valid.numel() == 0:
            return None, None, None
        cov = ((y_true >= y_low) & (y_true <= y_high))[mask].float().mean()
        return valid.mean().item(), cov.item(), width[mask].mean().item()

    # ------------------------------------------------------------------ #
    # Stage 2: backbone training                                         #
    # ------------------------------------------------------------------ #
    def train(self, setting):
        train_loader, val_loader = self._loader("train"), self._loader("val")
        path = os.path.join(self.args.dataset.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        stopper = EarlyStopping(patience=int(self.args.model.patience),
                                verbose=True)
        opt = optim.Adam(self.model.parameters(),
                         lr=float(self.args.model.learning_rate))
        sched = optim.lr_scheduler.MultiStepLR(opt, milestones=[20, 40, 80],
                                              gamma=0.25)

        for epoch in range(int(self.args.model.train_epochs)):
            self.model.train()
            losses = []
            for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1} [train]"):
                opt.zero_grad()
                loss = self._pinball(*self._predict(batch))
                loss.backward()
                opt.step()
                losses.append(loss.item())

            val = self._validate(val_loader)
            print(f"Epoch {epoch + 1} | train={np.mean(losses):.4f} | "
                  f"val_winkler={val:.4f}")
            stopper(val, self.model, path)
            if stopper.early_stop:
                break
            sched.step()

        self.model.load_state_dict(
            torch.load(os.path.join(path, "checkpoint.pth"),
                       map_location=self.device))
        return self.model

    @torch.no_grad()
    def _validate(self, loader):
        self.model.eval()
        scores = []
        for batch in loader:
            y_pred, y_true, mask = self._predict(batch)
            w, _, _ = self._interval_score(y_pred[self.idx_lo],
                                           y_pred[self.idx_hi], y_true, mask)
            if w is not None:
                scores.append(w)
        return float(np.mean(scores)) if scores else 1e9

    # ------------------------------------------------------------------ #
    # mechanism 1: per-component quantile-level tracker (ACI on the grid) #
    # ------------------------------------------------------------------ #
    def _init_deltas(self):
        """Tracker state, [2, T, N] — row 0 = lower endpoint, row 1 = upper."""
        T = int(getattr(self.args.dataset, "pred_len", 1))
        return np.zeros((2, T, int(self.args.model.n_nodes)), dtype=np.float64)

    def _interp_step(self, y_perm, levels):
        """y_perm: [B, N, F, Q] at one horizon; levels: [N] -> [B, N, F]."""
        Q = len(self.quantiles)
        lv = np.clip(levels, self.q[0], self.q[-1])
        j = np.clip(np.searchsorted(self.q, lv, side="right") - 1, 0, Q - 2)
        w = (lv - self.q[j]) / (self.q[j + 1] - self.q[j] + 1e-12)

        B, N, F, _ = y_perm.shape
        j_idx = torch.as_tensor(j, dtype=torch.long, device=y_perm.device)
        j_idx = j_idx.view(1, N, 1, 1).expand(B, N, F, 1)
        lo = y_perm.gather(-1, j_idx).squeeze(-1)
        hi = y_perm.gather(-1, j_idx + 1).squeeze(-1)
        w_t = torch.as_tensor(w, dtype=y_perm.dtype,
                              device=y_perm.device).view(1, N, 1)
        return (1.0 - w_t) * lo + w_t * hi

    def _interp(self, y_pred, levels):
        """y_pred: [Q,B,T,N,F]; levels: [T,N] -> [B,T,N,F]."""
        _, B, T, N, F = y_pred.shape
        out = torch.empty(B, T, N, F, dtype=y_pred.dtype, device=y_pred.device)
        for t in range(T):
            out[:, t] = self._interp_step(y_pred[:, :, t].permute(1, 2, 3, 0),
                                          levels[t])
        return out

    def _bounds(self, y_pred, deltas):
        """Interval at the current effective levels tau + d."""
        y_low = self._interp(y_pred, self.q[self.idx_lo] + deltas[0])
        y_high = self._interp(y_pred, self.q[self.idx_hi] + deltas[1])
        return y_low, y_high

    def _update_deltas(self, y_pred, y_true, mask, deltas):
        """One ACI step per (endpoint, horizon, component), in place."""
        eta = float(getattr(self.args.model, "cov_lr", 0.01))
        q_min, q_max = self.q[0], self.q[-1]
        mask_f = mask.float()

        for t in range(y_pred.shape[2]):
            mask_t = mask_f[:, t]                                   # [B,N,F]
            n_valid = mask_t.sum(dim=(0, 2)).cpu().numpy() + 1e-8   # [N]
            y_true_t = y_true[:, t]
            y_perm = y_pred[:, :, t].permute(1, 2, 3, 0)            # [B,N,F,Q]

            for row, idx in ((0, self.idx_lo), (1, self.idx_hi)):
                tau = self.quantiles[idx]
                q_eff = np.clip(tau + deltas[row, t], q_min, q_max)
                pred_eff = self._interp_step(y_perm, q_eff)         # [B,N,F]
                below = ((y_true_t < pred_eff).float() * mask_t
                         ).sum(dim=(0, 2)).cpu().numpy()
                deltas[row, t] += eta * (tau - below / n_valid)
                # grid clamp + median inner wall: widen toward the grid edge
                # freely, never cross the predicted median
                if tau < 0.5:
                    lo_b, hi_b = q_min - tau, 0.5 - tau
                elif tau > 0.5:
                    lo_b, hi_b = 0.5 - tau, q_max - tau
                else:
                    lo_b, hi_b = q_min - tau, q_max - tau
                deltas[row, t] = np.clip(deltas[row, t], lo_b, hi_b)

    def _saturation(self, deltas):
        """Per-component widening saturation in [0, inf), horizon-max -> [N]."""
        sat_lo = np.maximum(0.0, -deltas[0]) / self.budget_lo       # [T,N]
        sat_hi = np.maximum(0.0, deltas[1]) / self.budget_hi
        return np.maximum(sat_lo, sat_hi).max(axis=0)

    # ------------------------------------------------------------------ #
    # mechanism 2: periodic saturation-anchored head refit                #
    # ------------------------------------------------------------------ #
    def _refit_head(self, buffer, epochs, anchor):
        """Update only {log_scale, bias}; the backbone runs under no_grad.

        The optimiser is rebuilt every period, so each refit starts from fresh
        Adam moments while the head parameters carry over.
        """
        lam = float(getattr(self.args.model, "head_anchor_lambda", 0.0))
        opt = optim.Adam([self.log_scale, self.bias],
                         lr=float(getattr(self.args.model, "node_head_lr",
                                          self.args.model.learning_rate)))
        anchor = anchor.to(self.device)
        self.model.eval()
        for _ in range(epochs):
            for batch in buffer:
                opt.zero_grad()
                with torch.no_grad():
                    y_raw, y_true, mask = self._backbone(batch)
                loss = self._pernode_pinball(self._head(y_raw), y_true, mask)
                if lam > 0:
                    loss = loss + lam * ((self.log_scale - anchor) ** 2).mean()
                loss.backward()
                opt.step()

    @torch.no_grad()
    def _warmstart(self, batches, deltas, passes):
        """Replay recent origins under the new head to re-seed the tracker."""
        self.model.eval()
        for _ in range(passes):
            for batch in batches:
                self._update_deltas(*self._predict(batch), deltas)

    # ------------------------------------------------------------------ #
    # online recalibration                                               #
    # ------------------------------------------------------------------ #
    def run_online(self):
        m = self.args.model
        loader = self._loader("test")
        period = int(getattr(m, "head_period_N", 36))          # P
        buf_size = int(getattr(m, "buffer_size", 128))         # B
        epochs = int(getattr(m, "refine_epochs", 1))           # E
        kappa = float(getattr(m, "head_anchor_alpha", 0.5))    # kappa
        n_warm = int(getattr(m, "n_warmstart_passes", 1))
        warm_on_period = bool(getattr(m, "warmstart_on_period", False))

        deltas = self._init_deltas()
        logger = PerNodeDataLogger()
        buffer = deque(maxlen=buf_size)
        sat_acc = np.zeros(int(m.n_nodes), dtype=np.float64)
        period_steps, n_refits = 0, 0
        results = []

        print(f"[BaCR] online: eta={getattr(m, 'cov_lr', 0.01)}  P={period}  "
              f"B={buf_size}  E={epochs}  lambda="
              f"{getattr(m, 'head_anchor_lambda', 0.0)}  kappa={kappa}  "
              f"head_lr={getattr(m, 'node_head_lr', m.learning_rate)}  "
              f"warmstart_on_period={warm_on_period}", flush=True)

        for t, batch in enumerate(tqdm(loader, desc="BaCR online")):
            with torch.no_grad():
                self.model.eval()
                # ---- 1. predict with the current head and tracker state ----
                y_pred, y_true, mask = self._predict(batch)
                y_low, y_high = self._bounds(y_pred, deltas)

                # ---- 2. score ----
                all_step = self._interval_score(y_low, y_high, y_true, mask)
                last_step = self._interval_score(y_low[:, -1:], y_high[:, -1:],
                                                 y_true[:, -1:], mask[:, -1:])
                if all_step[0] is not None and last_step[0] is not None:
                    results.append(list(all_step) + list(last_step))
                    logger.log(y_low, y_high, y_true, mask, alpha=self.alpha)

                # ---- 3. track (ACI) and accumulate the period saturation ----
                self._update_deltas(y_pred, y_true, mask, deltas)
                sat_acc += self._saturation(deltas)
                period_steps += 1

            buffer.append(batch)

            # ---- 4. every P origins: refit the head, reset + warm-start d ----
            if (t + 1) % period == 0 and period_steps > 0:
                sat_n = sat_acc / period_steps         # period-mean saturation
                print(f"\n[refit@t={t}] |buffer|={len(buffer)}  "
                      f"max_sat={sat_n.max():.3f}  "
                      f"saturated={(sat_n > 0.9).sum()}/{sat_n.size}")
                self._refit_head(
                    buffer, epochs,
                    torch.from_numpy((kappa * sat_n).astype(np.float32)))
                deltas[:] = 0.0
                warm = list(buffer)[-period:] if warm_on_period else list(buffer)
                self._warmstart(warm, deltas, n_warm)
                sat_acc[:] = 0.0
                period_steps = 0
                n_refits += 1

        final = np.mean(results, axis=0)
        self.data_logger = logger
        print(f"Overall   | W:{final[0]:.4f} C:{final[1] * 100:.2f}% "
              f"Width:{final[2]:.4f}")
        print(f"Last Step | W:{final[3]:.4f} C:{final[4] * 100:.2f}% "
              f"Width:{final[5]:.4f}")
        print(f"Head refits: {n_refits} / {len(results)} online steps")
        return final
