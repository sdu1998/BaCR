# BaCR workflow

This package reproduces BaCR on AIR (AQI-437) with a Transformer Stage-1 model.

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

From the `BaCR_simplified` directory:

```bash
python run.py --config configs/air.yaml --out out/air_transformer_seed0_bacr.npz
```

This command:

1. loads the Stage-1 residuals and split indices;
2. trains the Stage-2 residual-quantile backbone with early stopping;
3. runs online BaCR recalibration over the test stream;
4. saves the result to `out/air_transformer_seed0_bacr.npz`;
5. saves the best checkpoint under `checkpoints/bacr_run/`.

The raw AIR series is downloaded and cached through TSL on first use.

Expected result at nominal 90% coverage (all forecast steps, `±` = std across
components, ≈7 min on one A100): coverage 90.5 ± 0.7, Winkler 88.3 ± 44.9,
width 63.6 ± 32.8. The paper reports 90.6 coverage / 89.5 Winkler. Add
`--epochs 1` for a 1-minute smoke test.

## 4. Recompute metrics

```bash
python -m bacr.metrics out/air_transformer_seed0_bacr.npz
```
