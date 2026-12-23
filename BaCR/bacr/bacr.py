"""BaCR — Boundary-aware Conformal Recalibration.

Two stages, both operating on Stage-1 residuals with the point forecaster frozen:

**Stage 2 (offline, once).** Train the residual-quantile backbone on the
calibration split with the grid-summed pinball loss; early-stop on the
validation Winkler score of the nominal interval.

**Online recalibration (backbone frozen).** At every forecast origin ``t`` the
interval endpoints are read off the quantile grid at *effective* levels, and two
coupled mechanisms — one per step, one per period — keep them calibrated per
component:

1. *Quantile-level tracker*. Per component ``n`` and horizon ``h``, each endpoint
   with nominal level ``tau`` carries an adjustment ``d`` and is issued at
   ``Psi(tau + d)`` (linear interpolation between grid levels). Once the target
   has been observed::

       d <- clip( d + eta * (tau - 1[y_true < Psi(tau + d)]) )

   The clip keeps ``tau + d`` inside the grid and on its own side of the
   predicted median: an endpoint may widen toward the grid edge but never cross
   the median.

2. *Saturation-anchored affine recalibrator*. Every ``P`` origins, refit a
   per-component affine head on the last ``B`` origins::

       y_adj = center + exp(log_s_n) * (y - center) + b_n      (center = median)
       loss  = mean_n [ pinball_n(y_adj) / (mad_n * |Q|)
                        + lambda * (log_s_n - kappa * sat_n)^2 ]

   ``pinball_n`` is summed over the quantile grid Q and averaged over the
   observed targets of component ``n``. ``mad_n`` is the mean absolute deviation
   of the residuals of component ``n`` around their median, computed once on the
   held-out part of the calibration split. Dividing by it makes the pinball term
   unit-free, so one ``(lambda, kappa)`` serves components of any scale.

   ``sat_n`` is the period-mean, horizon-max *widening saturation*: the fraction
   of the tracker's finite widening budget that component ``n`` has used. The
   head is the identity at initialisation. After each refit the tracker is reset
   and warm-started by replaying the just-ended period under the new head.

**Causal multi-step feedback.** The target of origin ``t`` at horizon ``h`` is
``X_{t+h}`` and is observed only at time ``t + h``. It reaches the tracker, the
refit buffer and the replay no earlier than that. A missing observation updates
nothing.

Only the head (``log_s``, ``b``) and the tracker state ``d`` are updated online;
the backbone's forward pass runs under ``no_grad`` throughout.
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
        self.tau_lo = self._grid_level((1.0 - coverage) / 2.0)
        self.tau_hi = self._grid_level((1.0 + coverage) / 2.0)
        self.mid_idx = int(np.abs(self.q - 0.5).argmin())
        # finite widening budgets toward the grid edges
        self.budget_lo = self.tau_lo - self.q[0]
        self.budget_hi = self.q[-1] - self.tau_hi
        if min(self.budget_lo, self.budget_hi) <= 0:
            raise ValueError(f"coverage_level={coverage} leaves no widening "
                             f"range on the grid [{self.q[0]}, {self.q[-1]}]")

        self.model = QuantileBackbone(args, self.quantiles).to(self.device)
        # per-component affine head — identity at initialisation
        n_nodes = int(args.model.n_nodes)
        self.log_scale = torch.zeros(n_nodes, device=self.device,
                                     requires_grad=True)
        self.bias = torch.zeros(n_nodes, device=self.device,
                                requires_grad=True)
        self.mad = None           # residual scale per component, set online
        self.dm = None            # set by run.py (build_datamodule first!)
        self.data_logger = None

    def _grid_level(self, tau):
        """The grid value equal to ``tau`` up to rounding, else ``tau`` itself
        (off-grid endpoints are interpolated)."""
        nearest = float(self.q[np.abs(self.q - tau).argmin()])
        return nearest if abs(nearest - tau) < 1e-9 else float(tau)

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
    def _target(self, batch):
        """batch -> (y_true, mask), both [B,T,N,F]; mask is 1 where observed."""
        y_true = batch.y.to(self.device)
        mask = getattr(batch, "mask_target", None)
        if mask is None:
            mask = getattr(batch, "mask", None)
        mask = mask.to(self.device) if mask is not None else torch.ones_like(y_true)
        if y_true.dim() == 3:
            y_true = y_true.unsqueeze(-1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(-1)
        return y_true, mask

    def _backbone(self, batch):
        """batch -> (y_pred [Q,B,T,N,F], y_true [B,T,N,F], mask [B,T,N,F])."""
        y_true, mask = self._target(batch)
        u = getattr(batch, "u", None)
        u = u.to(self.device) if u is not None else None

        y_pred = self.model(batch.x.to(self.device), u=u)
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
        """Backbone training loss: grid-summed pinball, averaged over valid
        positions."""
        q = self._q_levels(y_pred)
        err = y_true.unsqueeze(0) - y_pred
        pin = torch.maximum(q * err, (q - 1.0) * err)
        m = mask.unsqueeze(0).float()
        return (pin * m).sum() / (m.sum() + 1e-8)

    @torch.no_grad()
    def _component_scale(self):
        """mad_n: mean absolute deviation of component n's residuals around their
        median on the validation part of the calibration split -> [N]. Computed
        before the online stage and fixed; no test data are used."""
        ys, ms = [], []
        for batch in self._loader("val"):
            y_true, mask = self._target(batch)
            # horizon index 0 visits every residual of the segment once
            ys.append(y_true[:, 0, :, 0].cpu().numpy())
            ms.append(mask[:, 0, :, 0].cpu().numpy() > 0)
        res = np.where(np.concatenate(ms), np.concatenate(ys), np.nan)   # [L,N]
        mad = np.nanmean(np.abs(res - np.nanmedian(res, axis=0)), axis=0)
        # a component without usable observations gets the median scale
        mad = np.where(np.isfinite(mad) & (mad > 0), mad, np.nanmedian(mad))
        return torch.as_tensor(mad, dtype=torch.float32, device=self.device)

    def _recalibration_loss(self, y_adj, y_true, mask, anchor, lam):
        """Scale-normalised pinball + saturation anchor, averaged over components.

        The pinball term is averaged *within* each component first, so every
        component counts equally however many valid observations it has."""
        q = self._q_levels(y_adj)
        err = y_true.unsqueeze(0) - y_adj
        pin = torch.maximum(q * err, (q - 1.0) * err)
        m = mask.unsqueeze(0).float()
        dims = (0, 1, 2, 4)
        pin_n = (pin * m).sum(dim=dims) / (m.sum(dim=dims) + 1e-8)       # [N]
        loss = (pin_n / self.mad / len(self.quantiles)).mean()
        return loss + lam * ((self.log_scale - anchor) ** 2).mean()

    def _interval_score(self, y_low, y_high, y_true, mask):
        """Mean Winkler score over valid positions; None if all masked."""
        mask = mask.bool()
        if not mask.any():
            return None
        y_high = torch.max(y_high, y_low + 1e-4)
        lower = (2.0 / self.alpha) * (y_low - y_true).clamp(min=0)
        upper = (2.0 / self.alpha) * (y_true - y_high).clamp(min=0)
        return (y_high - y_low + lower + upper)[mask].mean().item()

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
                       map_location=self.device, weights_only=True))
        return self.model

    @torch.no_grad()
    def _validate(self, loader):
        self.model.eval()
        nominal = self._init_deltas()
        scores = []
        for batch in loader:
            y_pred, y_true, mask = self._predict(batch)
            y_low, y_high = self._bounds(y_pred, nominal)
            w = self._interval_score(y_low, y_high, y_true, mask)
            if w is not None:
                scores.append(w)
        return float(np.mean(scores)) if scores else 1e9

    # ------------------------------------------------------------------ #
    # mechanism 1: per-component quantile-level tracker                   #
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
        y_low = self._interp(y_pred, self.tau_lo + deltas[0])
        y_high = self._interp(y_pred, self.tau_hi + deltas[1])
        return y_low, y_high

    @staticmethod
    def _feedback(y_low, y_high, y_true, mask):
        """Outcome of one origin, [3, T, N]: #(y < lower endpoint),
        #(y < upper endpoint) and #observed."""
        m = mask.float()
        return np.stack([(v.float() * m).sum(dim=(0, 3)).cpu().numpy()
                         for v in (y_true < y_low, y_true < y_high,
                                   torch.ones_like(m))])

    @staticmethod
    def _released(recent):
        """Feedback that becomes available after the current step. ``recent[-1-k]``
        is the outcome of origin t-k, whose horizon index k targets X_{t+1}: the
        observation that arrives just before the next forecast is issued."""
        out = np.zeros_like(recent[-1])
        for k in range(min(len(recent), out.shape[1])):
            out[:, k] = recent[-1 - k][:, k]
        return out

    @staticmethod
    def _observed(mask, origin, now):
        """Mask out the targets of ``origin`` that are still in the future when
        step ``now`` ends (horizon index k targets X_{origin+k+1})."""
        k = torch.arange(mask.shape[1], device=mask.device).view(1, -1, 1, 1)
        return mask.float() * (origin + k <= now)

    def _update_deltas(self, feedback, deltas):
        """One tracker step per (endpoint, horizon, component), in place.
        Entries without an observation keep their state."""
        eta = float(getattr(self.args.model, "cov_lr", 0.03))
        below_lo, below_hi, n_obs = feedback
        n = np.maximum(n_obs, 1.0)
        # widen toward the grid edge freely, never cross the predicted median
        for row, tau, below, lo_b, hi_b in (
                (0, self.tau_lo, below_lo, self.q[0] - self.tau_lo, 0.5 - self.tau_lo),
                (1, self.tau_hi, below_hi, 0.5 - self.tau_hi, self.q[-1] - self.tau_hi)):
            new = np.clip(deltas[row] + eta * (tau - below / n), lo_b, hi_b)
            deltas[row] = np.where(n_obs > 0, new, deltas[row])

    def _saturation(self, deltas):
        """Per-component widening saturation in [0, 1], horizon-max -> [N]."""
        sat_lo = np.maximum(0.0, -deltas[0]) / self.budget_lo       # [T,N]
        sat_hi = np.maximum(0.0, deltas[1]) / self.budget_hi
        return np.maximum(sat_lo, sat_hi).max(axis=0)

    # ------------------------------------------------------------------ #
    # mechanism 2: periodic saturation-anchored head refit                #
    # ------------------------------------------------------------------ #
    def _refit_head(self, buffer, now, epochs, anchor):
        """Update only {log_scale, bias}; the backbone runs under no_grad.

        The optimiser is rebuilt every period, so each refit starts from fresh
        Adam moments while the head parameters carry over.
        """
        lam = float(getattr(self.args.model, "head_anchor_lambda", 1.0))
        opt = optim.Adam([self.log_scale, self.bias],
                         lr=float(self.args.model.node_head_lr))
        anchor = anchor.to(self.device)
        self.model.eval()
        for _ in range(epochs):
            for origin, batch in buffer:
                opt.zero_grad()
                with torch.no_grad():
                    y_raw, y_true, mask = self._backbone(batch)
                loss = self._recalibration_loss(
                    self._head(y_raw), y_true,
                    self._observed(mask, origin, now), anchor, lam)
                loss.backward()
                opt.step()

    @torch.no_grad()
    def _warmstart(self, origins, now, deltas):
        """Replay recent origins under the new head to re-seed the tracker."""
        self.model.eval()
        for origin, batch in origins:
            y_pred, y_true, mask = self._predict(batch)
            y_low, y_high = self._bounds(y_pred, deltas)
            self._update_deltas(
                self._feedback(y_low, y_high, y_true,
                               self._observed(mask, origin, now)), deltas)

    # ------------------------------------------------------------------ #
    # online recalibration                                               #
    # ------------------------------------------------------------------ #
    def run_online(self):
        m = self.args.model
        if int(self.args.dataset.test_batch_size) != 1:
            raise ValueError("online recalibration needs test_batch_size = 1")
        loader = self._loader("test")       # consecutive origins, stride 1
        period = int(getattr(m, "head_period_N", 36))          # P
        buf_size = int(getattr(m, "buffer_size", 128))         # B
        epochs = int(getattr(m, "refine_epochs", 1))
        kappa = float(getattr(m, "head_anchor_alpha", 0.5))    # kappa

        self.mad = self._component_scale()
        deltas = self._init_deltas()
        logger = PerNodeDataLogger()
        buffer = deque(maxlen=buf_size)               # (origin, batch)
        recent = deque(maxlen=deltas.shape[1])        # feedback of the last H origins
        sat_acc = np.zeros(int(m.n_nodes), dtype=np.float64)
        n_refits = 0

        print(f"[BaCR] online: eta={m.cov_lr}  P={period}  B={buf_size}  "
              f"lambda={m.head_anchor_lambda}  kappa={kappa}  "
              f"head_lr={m.node_head_lr}  "
              f"median(mad)={self.mad.median().item():.3f}", flush=True)

        for t, batch in enumerate(tqdm(loader, desc="BaCR online")):
            with torch.no_grad():
                self.model.eval()
                # ---- 1. predict with the current head and tracker state ----
                y_pred, y_true, mask = self._predict(batch)
                y_low, y_high = self._bounds(y_pred, deltas)
                if mask.any() and mask[:, -1:].any():
                    logger.log(y_low, y_high, y_true, mask, alpha=self.alpha)

                # ---- 2. track with the feedback observed by now, and ----
                # ----    accumulate the period saturation              ----
                recent.append(self._feedback(y_low, y_high, y_true, mask))
                self._update_deltas(self._released(recent), deltas)
                sat_acc += self._saturation(deltas)

            buffer.append((t, batch))

            # ---- 3. every P origins: refit the head, reset + warm-start d ----
            if (t + 1) % period == 0:
                sat_n = sat_acc / period               # period-mean saturation
                self._refit_head(
                    buffer, t, epochs,
                    torch.from_numpy((kappa * sat_n).astype(np.float32)))
                deltas[:] = 0.0
                self._warmstart(list(buffer)[-period:], t, deltas)
                sat_acc[:] = 0.0
                n_refits += 1

        self.data_logger = logger
        print(f"[BaCR] {n_refits} head refits over {t + 1} forecast origins")
