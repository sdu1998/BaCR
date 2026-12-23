# BaCR

Code for *Conformal Prediction for Multivariate Time Series Forecasting Under
Heterogeneous Distribution Shifts* (ICLR 2027). This package reproduces BaCR on
AIR (AQI-437) with a Transformer Stage-1 model, seed 0.

The method is in `bacr/bacr.py`:

| Paper | Code |
|---|---|
| component-wise trackers | `_update_deltas` |
| saturation signal | `_saturation` |
| residual scale `mad_j` (held-out part of the calibration split) | `_component_scale` |
| scale-normalised pinball loss + saturation penalty | `_recalibration_loss` |
| causal multi-step feedback | `_released` (trackers), `_observed` (buffer and replay) |

The hyperparameters `eta`, `P`, `B`, `lambda` and `kappa` are in `configs/air.yaml`.

## 1. Create the environment

```bash
conda create -n bacr python=3.12 pip -y
conda activate bacr
python -m pip install -r requirements.txt
```

## 2. Verify the bundled Stage-1 artifacts

The residuals and split indices are stored in
`precomputed_stage1/air/transformer/seed0/`.

```bash
cd precomputed_stage1/air/transformer/seed0
sha256sum -c SHA256SUMS
cd ../../../..
```

Both files should report `OK`. They were produced with the CoRel pipeline, from
which parts of `bacr/backbone.py` and `bacr/data.py` are also adapted: Cini,
Jenkins, Mandic, Alippi, Bianchi, *Relational Conformal Prediction for Correlated
Time Series*, ICML 2025 (<https://github.com/andreacini/corel>). Please cite it;
its MIT license requires the notice below to travel with this code.

<details><summary>CoRel MIT license</summary>

```text
MIT License

Copyright (c) 2025 Andrea Cini

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>

## 3. Run BaCR

Run the commands from this directory. To reproduce the paper's seed-0 run from
the released Stage-2 checkpoint (about one minute on a GPU):

```bash
python run.py --ckpt pretrained/air_transformer_seed0.pth --out out/air_transformer_seed0_bacr.npz
```

To train the Stage-2 residual-quantile backbone from scratch first (about ten
minutes on a GPU):

```bash
python run.py --out out/air_transformer_seed0_bacr.npz
```

Both commands load the Stage-1 residuals and split indices, run the online
recalibration over the test stream and save the per-component result to `--out`.
Training also saves its best checkpoint under `checkpoints/bacr_run/`. The raw
AIR series is downloaded and cached through TSL on first use. Add `--epochs 1`
to the second command for a quick smoke test.

Expected result at nominal 90% coverage, all forecast steps:

| | Coverage (%) | Winkler | Width |
|---|---:|---:|---:|
| released checkpoint (seed 0) | 90.4 | 92.2 | 63.4 |
| trained from scratch (one run) | 90.1 | 91.5 | 62.1 |
| paper, mean ± std over 10 seeds | 90.3 ± 0.2 | 91.4 ± 0.8 | 62.7 ± 0.5 |

Each metric is computed per component and then averaged over components.
Components with fewer than half of the largest number of valid test observations
are excluded. The `±` that `run.py` prints is the standard deviation across
components, not across seeds. Training is not bitwise deterministic on a GPU, so
results from scratch vary slightly.

## 4. Recompute metrics

```bash
python -m bacr.metrics out/air_transformer_seed0_bacr.npz
```
