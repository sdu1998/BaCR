"""BaCR end-to-end entry point.

Trains the Stage-2 residual-quantile backbone once on a dataset's Stage-1
residual artifacts, runs BaCR online recalibration on the test period, writes the
per-node result NPZ, and prints the metric row.

    python run.py --config configs/air.yaml --out out/air_transformer_seed0_bacr.npz

``--ckpt pretrained/air_transformer_seed0.pth`` skips the training and reproduces
the paper's seed-0 run.

The config already points at the bundled AIR/Transformer seed-0 artifacts;
``--residuals`` / ``--indices`` override them for other Stage-1 outputs.
"""

import argparse
import os

import numpy as np
import torch
import yaml

from bacr.bacr import BaCR
from bacr.data import build_datamodule
from bacr.metrics import compute_metrics, format_row


def dict_to_args(cfg):
    """Nested dict -> nested argparse.Namespace (so cfg.model.cov_lr works)."""
    ns = argparse.Namespace()
    for k, v in cfg.items():
        setattr(ns, k, dict_to_args(v) if isinstance(v, dict) else v)
    return ns


def build_experiment(config, residuals=None, indices=None, ckpt_dir=None,
                     epochs=None, cpu=False):
    with open(config, encoding="utf-8") as f:
        args = dict_to_args(yaml.safe_load(f))

    if residuals:
        args.dataset.residuals = os.path.abspath(residuals)
    if indices:
        args.dataset.indices_path = os.path.abspath(indices)
    if ckpt_dir:
        args.dataset.checkpoints = ckpt_dir
    if epochs is not None:
        args.model.train_epochs = int(epochs)
    if cpu:
        args.use_gpu = False

    seed = int(getattr(args, "seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)

    # build the datamodule FIRST: it writes args.model.{model_input_size,
    # exog_size, n_nodes, ...}, which the backbone reads at construction
    dm = build_datamodule(args, np.load(args.dataset.indices_path,
                                       allow_pickle=True))
    exp = BaCR(args)
    exp.dm = dm
    return exp, args


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/air.yaml")
    p.add_argument("--residuals", default=None,
                   help="Stage-1 residuals.h5 (overrides the config path)")
    p.add_argument("--indices", default=None,
                   help="Stage-1 indices.npz (overrides the config path)")
    p.add_argument("--out", default="out/bacr.npz")
    p.add_argument("--ckpt-dir", default="./checkpoints")
    p.add_argument("--ckpt", default=None,
                   help="load a trained backbone and skip Stage-2 training")
    p.add_argument("--epochs", type=int, default=None,
                   help="override train_epochs (e.g. 1 for a smoke run)")
    p.add_argument("--setting", default="bacr_run",
                   help="checkpoint subdirectory name")
    p.add_argument("--cpu", action="store_true")
    cmd = p.parse_args()

    exp, args = build_experiment(cmd.config, cmd.residuals, cmd.indices,
                                cmd.ckpt_dir, cmd.epochs, cmd.cpu)
    print(f"[BaCR] dataset={args.dataset.dataset_name} "
          f"stage1={args.dataset.base_model} n_nodes={args.model.n_nodes} "
          f"epochs={args.model.train_epochs}", flush=True)

    if cmd.ckpt:
        exp.model.load_state_dict(
            torch.load(cmd.ckpt, map_location=exp.device, weights_only=True))
        print(f"[BaCR] backbone <- {cmd.ckpt} (training skipped)", flush=True)
    else:
        exp.train(cmd.setting)

    exp.run_online()

    os.makedirs(os.path.dirname(os.path.abspath(cmd.out)), exist_ok=True)
    exp.data_logger.save(cmd.out)
    print(f"[BaCR] per-node result -> {cmd.out}")

    print(f"\n=== BaCR ({args.dataset.dataset_name}/"
          f"{args.dataset.base_model}) ===")
    print(format_row("BaCR", compute_metrics(np.load(cmd.out))))


if __name__ == "__main__":
    main()
