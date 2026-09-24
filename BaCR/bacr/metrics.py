"""Per-node result logging and the offline metric definitions.

The online loop dumps four per-node arrays of shape ``[B, T, N, F]``
(``coverage / mask / width / winkler``) for its nominal-level intervals; every
reported number is computed from that NPZ, so the metric definitions live in one
place.

Reported per horizon group ("all" = every forecast step, "last" = final step
only):

    cov       marginal coverage (%)          ± std ACROSS NODES
    winkler   Winkler / interval score       ± std ACROSS NODES
    width     interval width                 ± std ACROSS NODES
    worst / worst10 / best10 / best   per-node coverage extremes and deciles

A node enters the per-node statistics only if it has at least ``min_obs_frac``
of the busiest node's valid points (sparse offline sensors otherwise dominate
the dispersion with pure noise).

Usage:
    python -m bacr.metrics out/air_transformer_seed0_bacr.npz
"""

import argparse

import numpy as np
import torch


class PerNodeDataLogger:
    """Collects per-step, per-node interval outcomes for offline scoring."""

    def __init__(self):
        self.cov, self.mask, self.width, self.wink = [], [], [], []

    @torch.no_grad()
    def log(self, y_low, y_high, y_true, mask, alpha=0.1):
        y_high = torch.max(y_high, y_low + 1e-4)
        width = y_high - y_low
        lower = (2.0 / alpha) * (y_low - y_true).clamp(min=0)
        upper = (2.0 / alpha) * (y_true - y_high).clamp(min=0)

        self.cov.append(((y_true >= y_low) & (y_true <= y_high))
                        .to(torch.uint8).cpu().numpy())
        self.mask.append(mask.to(torch.uint8).cpu().numpy())
        # float32, not float16: a diverged interval can exceed float16's max and
        # overflow to inf, which would poison the whole width mean
        self.width.append(width.to(torch.float32).cpu().numpy())
        self.wink.append((width + lower + upper).to(torch.float32).cpu().numpy())

    def save(self, path):
        if not self.cov:
            return
        np.savez_compressed(
            path,
            coverage=np.concatenate(self.cov, axis=0),
            mask=np.concatenate(self.mask, axis=0),
            width=np.concatenate(self.width, axis=0),
            winkler=np.concatenate(self.wink, axis=0),
        )


def _slice(arr, group):
    return arr if group == "all" else arr[:, -1:]


def _per_node(val, mask):
    """Masked sums over (B, T, F) -> (sum val*mask, sum mask), each [N]."""
    return (val * mask).sum(axis=(0, 1, 3)), mask.sum(axis=(0, 1, 3))


def compute_metrics(npz, min_obs_frac=0.5):
    cov = npz["coverage"].astype(np.float64)
    m = npz["mask"].astype(np.float64)
    width = npz["width"].astype(np.float64)
    wink = npz["winkler"].astype(np.float64) if "winkler" in npz.files else None

    out = {}
    for g in ("all", "last"):
        c, mm, w = _slice(cov, g), _slice(m, g), _slice(width, g)
        tot = mm.sum() + 1e-12

        cnum, cden = _per_node(c, mm)
        keep = cden >= min_obs_frac * cden.max()      # well-observed nodes only
        denk = np.maximum(cden[keep], 1e-12)

        cov_n = np.sort(cnum[keep] / denk)
        k = max(1, int(np.ceil(0.1 * cov_n.size)))
        out[f"cov_{g}"] = (c * mm).sum() / tot * 100.0
        out[f"cov_{g}_std"] = cov_n.std() * 100.0
        out[f"worst_{g}"] = cov_n[0] * 100.0
        out[f"worst10_{g}"] = cov_n[:k].mean() * 100.0
        out[f"best10_{g}"] = cov_n[-k:].mean() * 100.0
        out[f"best_{g}"] = cov_n[-1] * 100.0
        out[f"n_nodes_{g}"] = int(cov_n.size)

        wnum, _ = _per_node(w, mm)
        out[f"width_{g}"] = (w * mm).sum() / tot
        out[f"width_{g}_std"] = (wnum[keep] / denk).std()

        if wink is not None:
            wk = _slice(wink, g)
            knum, _ = _per_node(wk, mm)
            out[f"winkler_{g}"] = (wk * mm).sum() / tot
            out[f"winkler_{g}_std"] = (knum[keep] / denk).std()
    return out


def format_row(name, mt):
    def pm(v, s):
        return f"{v:6.2f}±{s:4.2f}"

    def line(g):
        return (f"cov {pm(mt[f'cov_{g}'], mt[f'cov_{g}_std'])}  "
                f"wink {pm(mt[f'winkler_{g}'], mt[f'winkler_{g}_std'])}  "
                f"wid {pm(mt[f'width_{g}'], mt[f'width_{g}_std'])}  | "
                f"worst {mt[f'worst_{g}']:6.2f}  w10 {mt[f'worst10_{g}']:6.2f}  "
                f"b10 {mt[f'best10_{g}']:6.2f}  best {mt[f'best_{g}']:6.2f}")

    return (f"{name:6s} all  | {line('all')}\n"
            f"{name:6s} last | {line('last')}")


def main():
    p = argparse.ArgumentParser(
        description="Print BaCR per-node metrics from a saved result NPZ.")
    p.add_argument("npz")
    p.add_argument("--name", default="BaCR")
    args = p.parse_args()
    with np.load(args.npz) as res:
        print(format_row(args.name, compute_metrics(res)))


if __name__ == "__main__":
    main()
