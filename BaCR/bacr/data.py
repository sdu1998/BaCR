"""Stage-1 residual artifacts -> TSL datamodule.

The Stage-1 point forecaster is *not* retrained here. It is consumed through two
frozen artifacts (see README, "Stage-1 artifact contract"):

    residuals.h5   /input        [T, N*W]  residual window fed to the backbone
                   /target       [T, N*H]  residual to be predicted
                   /target_mask  [T, N*H]  1 = observed
    indices.npz    calib_indices, test_indices, valid_input_indices,
                   valid_target_indices

``build_datamodule`` aligns them with the raw dataset's time index, builds the
sliding-window ``SpatioTemporalDataset``, applies the fixed
calibration / validation / test split, and writes the derived sizes the backbone
needs onto ``args.model`` — so it MUST run before the model is constructed.
"""

import numpy as np
import pandas as pd
from tsl.data import (BatchMap, BatchMapItem, SpatioTemporalDataModule,
                      SpatioTemporalDataset)
from tsl.data.datamodule.splitters import FixedIndicesSplitter
from tsl.data.preprocessing import StandardScaler
from tsl.datasets.air_quality import AirQuality as _AirQuality
from tsl.datasets.air_quality import infer_mask


class AirQuality(_AirQuality):
    """AQI-36/437 with forward-filled NaNs (the CoRel loading convention)."""

    def load(self, impute_nans=True):
        df, dist, eval_mask = self.load_raw()
        mask = (~np.isnan(df.values)).astype('uint8')
        if eval_mask is None:
            eval_mask = infer_mask(df, infer_from=self.infer_eval_from)
        eval_mask = eval_mask.values.astype('uint8')
        if len(self.masked_sensors):
            eval_mask[:, self.masked_sensors] = mask[:, self.masked_sensors]
        if impute_nans:
            df = df.fillna(method='ffill').fillna(0.)
        return df, mask, eval_mask, dist


def get_dataset(name: str):
    """Raw dataset behind the residuals (only AIR ships with this release).

    Other CoRel datasets plug in here, e.g. ``MetrLA()`` / ``PemsBay()`` /
    ``LargeST(subset="SD", year=2019)`` from ``tsl.datasets``, provided their
    Stage-1 artifacts are supplied on the command line.
    """
    if name == "air":
        return AirQuality()
    raise ValueError(f"unsupported dataset_name: {name!r}")


def build_datamodule(args, indices):
    ds = args.dataset
    dataset = get_dataset(ds.dataset_name)
    ds_index = dataset.index

    # ---- residual frames, aligned to the dataset's time index ----
    res_input = pd.read_hdf(ds.residuals, key="input").reindex(index=ds_index)
    res_target = pd.read_hdf(ds.residuals, key="target").reindex(index=ds_index)
    try:
        res_mask = pd.read_hdf(ds.residuals,
                               key="target_mask").reindex(index=ds_index)
    except KeyError:
        res_mask = None

    covariates = {"residuals_input": (res_input, "t n f"),
                  "residuals_target": (res_target, "t n f")}
    input_map, target_map = BatchMap(), BatchMap()
    target_map["y"] = BatchMapItem("residuals_target", synch_mode="horizon",
                                   pattern="t n f", preprocess=False)
    if res_mask is not None:
        covariates["mask_target"] = res_mask.astype("bool")
        input_map["mask_target"] = BatchMapItem(["mask_target"],
                                               synch_mode="horizon",
                                               pattern="t n f")
    if bool(getattr(ds, "add_exogenous", False)):
        covariates["u"] = np.concatenate(
            [dataset.datetime_encoded("day").values,
             dataset.datetime_onehot("weekday").values], axis=-1)
        input_map["u"] = BatchMapItem("u", synch_mode="window", pattern="t f")

    # the backbone sees the residual window, optionally stacked with the
    # Stage-1 point forecast target
    inputs = ["residuals_input"]
    model_input_size = int(dataset.n_channels)
    if bool(getattr(ds, "target_as_input", True)):
        inputs.append("target")
        model_input_size += int(dataset.n_channels)
    input_map["x"] = BatchMapItem(inputs, synch_mode="window", pattern="t n f")

    # "all_step" scores every forecast step, "final_step" only the last one
    src_horizon = 1 if args.target == "final_step" else int(ds.pred_len)

    torch_dataset = SpatioTemporalDataset(
        index=ds_index,
        target=dataset.dataframe(),
        mask=dataset.mask,
        covariates=covariates,
        window=int(ds.seq_len),
        stride=int(getattr(ds, "stride", 1)),
        delay=int(getattr(ds, "delay", 0)),
        horizon=src_horizon,
        target_map=target_map,
        input_map=input_map,
    )

    # ---- fixed split: calibration (= Stage-2 training) / val / test ----
    calib_idx, test_idx = _parse_and_filter_indices(torch_dataset, indices)
    val_len = int(float(getattr(ds, "val_ratio", 0.1)) * len(calib_idx))
    calib_idx, val_idx = (calib_idx[:-val_len - torch_dataset.samples_offset],
                          calib_idx[-val_len:])

    scale_axis = (0,) if getattr(ds, "scale_axis", "graph") == "node" else (0, 1)
    dm = SpatioTemporalDataModule(
        dataset=torch_dataset,
        scalers={k: StandardScaler(axis=scale_axis)
                 for k in ("target", "residuals_target", "residuals_input")},
        splitter=FixedIndicesSplitter(train_idxs=calib_idx, val_idxs=val_idx,
                                      test_idxs=test_idx),
        batch_size=int(ds.batch_size),
        workers=int(getattr(ds, "workers", 0)),
    )
    dm.setup()

    # ---- sizes the backbone reads at construction time ----
    args.model.model_input_size = model_input_size
    args.model.model_output_size = int(dataset.n_channels)
    args.model.model_horizon = int(torch_dataset.horizon)
    args.model.exog_size = (int(torch_dataset.input_map.u.shape[-1])
                            if "u" in torch_dataset else 0)
    args.model.n_nodes = int(torch_dataset.n_nodes)
    return dm


# --------------------------------------------------------------------------- #
# split handling                                                              #
# --------------------------------------------------------------------------- #
def _filter_indices(dataset, indices, valid_indices, filter_by):
    """Drop samples that are not fully covered by ``valid_indices``."""
    expanded = dataset.expand_indices(indices)[filter_by].numpy()
    keep = np.apply_along_axis(
        lambda s: np.all(np.in1d(s, valid_indices)), 1, expanded)
    return indices[keep]


def _parse_and_filter_indices(dataset, indices):
    calib = indices["calib_indices"]
    test = indices["test_indices"]
    calib = calib[np.in1d(calib, dataset.indices)]
    test = test[np.in1d(test, dataset.indices)]

    def clean(idx):
        idx = _filter_indices(dataset, idx, indices["valid_input_indices"],
                              filter_by="window")
        return _filter_indices(dataset, idx, indices["valid_target_indices"],
                               filter_by="horizon")

    calib, test = clean(calib), clean(test)
    # a calibration sample whose window overlaps the test period is dropped
    overlapping, _ = dataset.overlapping_indices(calib, test, as_mask=True)
    return calib[~overlapping], test
