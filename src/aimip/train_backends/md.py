"""`aimip train` backend for Monthly Diffusion v0.9 at 1.5 deg (`md-1.5`).

Source of the network, the loss terms and the weight format: `kjhall01/monthly-diffusion` at the commit pinned in
`aimip.md15` (MIT). The authors' script `scripts/train_conditional_pvae_on_era5.py` selects CUDA device 1, reads
fixed paths and calls `CVAE.train_model` (`md/cvae.py:276-444`), which builds its optimizer inside the call, never
saves it and writes weights only when the validation loss improves. A Slurm segment cannot resume from that.

This backend therefore keeps the authors' pieces and re-states only the loop around them:
- model: `md.CVAE`, built from the published `config.pkl` (architecture, variable names, static fields);
- loss: `CVAE.compute_loss`, summed with the model's own weights exactly as `md/cvae.py:366-370`;
- optimizer: `AdamW(lr, weight_decay=1e-4)` over all parameters (`md/cvae.py:319`);
- the seasonality of the target month is the input month during training, as in `md/cvae.py:357`;
- the "best" weights follow the authors' rule (`md/cvae.py:416-419`);
- sample order: the authors' shuffled `DataLoader` (`md/cvae.py:309,320`), drawn from the global generator the
  same way (`authors_epoch_order`), for training and validation; a restart inside an epoch keeps that order.
`aimip train parity md-1.5` runs `CVAE.train_model` itself against this loop (`md_parity_author`).
The loop adds what the authors' call lacks: a restart file with the optimizer and counters written by rename, a stop
at the next update on SIGTERM, one log line per update, and a cap on updates per epoch.

Data layout (both tiers): one NetCDF file per split with `da(time, varlev, lat, lon)` in physical units on the
121 x 240 grid, month-start times in consecutive months, and `varlev` holding the 37 prognostic names of the
checkpoint plus `SSTKSFC`, `CISFC`, `LSMSFC`. Sea-surface temperature and sea-ice cover are NaN over land.

Login-node hooks import neither torch nor numpy.
"""

from __future__ import annotations

import datetime
import fnmatch
import hashlib
import json
import os
import signal
import sys
import tempfile
from typing import Any

from ..errors import ConfigError, ExecutionError, ValidationError
from ..md15 import (
    MD15_COMMIT,
    MD15_CONFIG_SHA256,
    MD15_LAT_COUNT,
    MD15_LON_COUNT,
    MD15_PROGNOSTIC_VARS,
    MD15_SQRT_VARS,
    MD15_STATS_REL_PATH,
    MD15_STATS_SHA256,
    MD15_TREE_FILES,
    MD15_TREE_SHA256,
    MD15_WEIGHTS_REL_PATH,
)

TRAINER_PIN = f"kjhall01/monthly-diffusion@{MD15_COMMIT}"
SUPPORTED: dict[str, dict[str, Any]] = {
    "md-1.5": {
        "init_modes": ["checkpoint", "scratch"],
        "lora": False,
        "venv": "venv-emu",
        "trainer_pin": TRAINER_PIN,
        "network": "CVAE (variational encoder, decoder, latent diffusion predictor)",
        "loss": "reconstruction MSE + KL + denoising MSE + latent population terms (CVAE.compute_loss)",
    }
}

FORCING_VARS: tuple[str, ...] = ("SSTKSFC", "CISFC", "LSMSFC")
DATA_FILE = "data.nc"
FORCING_FILE = "ERA5-0.25deg-monthly-mean-forcing-1978-2024.nc"
CKPT_FORMAT = "aimip-md-train v1"
WEIGHT_DECAY = 1.0e-4  # md/cvae.py:319
DENOISE_EVERY = 20  # md/cvae.py:282,335
_CI_EPS = 1.0e-3  # md/preprocessing.py, preprocess_bounded_variable
_SYNTHETIC_START = {"train": (2000, 1), "valid": (2010, 1)}
_EPOCH_1970 = datetime.date(1970, 1, 1)


# ----------------------------------------------------------------------------- login node


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _data_root(spec: Any) -> str:
    suffix = "/" + MD15_WEIGHTS_REL_PATH
    path = str(spec.checkpoint)
    if not path.endswith(suffix):
        raise ConfigError(f"md-1.5: the registry checkpoint is not at <data>/{MD15_WEIGHTS_REL_PATH}.", field="model")
    return path[: -len(suffix)]


def plan_extra(spec: Any, init_mode: str, opts: dict[str, Any]) -> dict[str, Any]:
    """Check everything the job needs on the login node and return the backend block of the plan."""
    from ..md15 import verify_md15_code_dir

    model = spec.name
    resources, schedule = opts["resources"], opts["schedule"]
    if int(resources["gpus_per_node"]) != 1 or int(resources["nodes"]) != 1:
        raise ConfigError(f"{model}: the trainer runs on one GPU of one node (--gpus 1).", field="gpus")
    if schedule.get("amp"):
        raise ConfigError(f"{model}: mixed precision is not part of the authors' recipe; drop --amp.", field="amp")

    weights = str(opts["init"]["checkpoint_path"])
    config_pkl = os.path.join(os.path.dirname(weights), "config.pkl")
    if os.path.basename(weights) != "weights.pt" or not os.path.isfile(config_pkl) or os.path.islink(config_pkl):
        raise ConfigError(
            f"{model}: --checkpoint must be a weights.pt file with the published config.pkl beside it "
            "(the layout of an `aimip train export` directory).", field="checkpoint")
    if _sha256_file(config_pkl) != MD15_CONFIG_SHA256:
        raise ValidationError(f"{model}: {config_pkl} is not the published config.pkl (SHA-256 differs).",
                              field="checkpoint")

    data_root = _data_root(spec)
    stats = os.path.join(data_root, MD15_STATS_REL_PATH)
    forcing = os.path.join(spec.forcing_sets[0].dir, FORCING_FILE) if spec.forcing_sets else ""
    for path, label in ((stats, "variable statistics"), (forcing, "AIMIP monthly forcing")):
        if not path or not os.path.isfile(path) or os.path.islink(path):
            raise ConfigError(f"{model}: {label} file not found: {path}", field="model",
                              next_command=f"aimip fetch -m {model}")
    if _sha256_file(stats) != MD15_STATS_SHA256:
        raise ValidationError(f"{model}: {stats} differs from the published statistics file.", field="model")
    code = verify_md15_code_dir(data_root)

    for which in ("train", "valid"):
        part = opts["data"][which]
        if part["kind"] == "user":
            _one_data_file(part)
    return {
        "backend": "md",
        "trainer_pin": TRAINER_PIN,
        "code_dir": code["code_dir"],
        "code_tree_sha256": MD15_TREE_SHA256,
        "code_tree_files": MD15_TREE_FILES,
        "config_pkl": config_pkl,
        "config_sha256": MD15_CONFIG_SHA256,
        "stats_file": stats,
        "stats_sha256": MD15_STATS_SHA256,
        "forcing_file": forcing,
        "grid": [MD15_LAT_COUNT, MD15_LON_COUNT],
        "prognostic_variables": list(MD15_PROGNOSTIC_VARS),
        "forcing_variables": list(FORCING_VARS),
        "optimizer": {"type": "AdamW", "weight_decay": WEIGHT_DECAY},
        "authors_settings": {"lr": 1.0e-3, "batch_size": 4, "epochs": 103},
        "plan_fields_not_used": ["n_forward_steps", "num_data_workers", "train_evaluation_samples",
                                 "log_train_every_n_batches"],
    }


def trainer_argv(plan: dict[str, Any], segment: int) -> tuple[list[str], dict[str, str]]:
    """Command of the single trainer rank; it runs in the emulator environment."""
    from ..emu import emu_python
    from ..train_plan import CONFIG_FILE

    config = os.path.join(plan["run_dir"], CONFIG_FILE)
    return [emu_python(), "-I", "-B", "-m", "aimip.train_backends.md", "--train", config], {}


# ----------------------------------------------------------------------------- data files


def _one_data_file(part: dict[str, Any]) -> str:
    names = sorted(n for n in os.listdir(part["path"]) if fnmatch.fnmatchcase(n, part["file_pattern"]))
    if len(names) != 1:
        raise ConfigError(
            f"md-1.5 reads one NetCDF file per split with da(time, varlev, lat, lon); {part['path']} holds "
            f"{len(names)} file(s) matching {part['file_pattern']!r}.", field="data")
    path = os.path.join(part["path"], names[0])
    if os.path.islink(path) or not os.path.isfile(path):
        raise ConfigError(f"md-1.5 data file must be a regular file: {path}", field="data")
    return path


def _month_start_days(year: int, month: int, count: int) -> list[int]:
    out = []
    for k in range(count):
        y, m0 = divmod(year * 12 + (month - 1) + k, 12)
        out.append((datetime.date(y, m0 + 1, 1) - _EPOCH_1970).days)
    return out


def _read_stats(extra: dict[str, Any]) -> dict[str, Any]:
    from ..safe_pickle import open_verified_hash_stream

    with open_verified_hash_stream(extra["stats_file"], extra["stats_sha256"], label="MD-1.5 statistics JSON") as fh:
        return json.loads(fh.read().decode("utf-8"))


def _grid_and_land(forcing_file: str) -> tuple[Any, Any, Any, Any]:
    """Target grid, land cells (sea-surface temperature undefined) and land-sea mask from the AIMIP forcing file."""
    import netCDF4
    import numpy as np

    from ..md15 import find_coincident_1p5_indices

    with netCDF4.Dataset(forcing_file, "r") as ds:
        lat_name = "latitude" if "latitude" in ds.variables else "lat"
        lon_name = "longitude" if "longitude" in ds.variables else "lon"
        for name in (lat_name, lon_name, "sea_surface_temperature", "land_sea_mask"):
            if name not in ds.variables:
                raise ValidationError(f"AIMIP forcing file lacks {name!r}: {forcing_file}")
        grid = find_coincident_1p5_indices(ds.variables[lat_name][:], ds.variables[lon_name][:])
        rows, cols = np.ix_(grid["lat_indices"], grid["lon_indices"])

        def first(name: str) -> Any:
            var = ds.variables[name]
            field = var[0] if var.ndim == 3 else var[:]
            return np.ma.filled(field, np.nan).astype(np.float32)[rows, cols]

        land = ~np.isfinite(first("sea_surface_temperature"))
        lsm = np.nan_to_num(first("land_sea_mask"), nan=0.0)
    return grid["target_lat"], grid["target_lon"], land, lsm


def write_synthetic(plan: dict[str, Any], out_dir: str | None = None) -> dict[str, Any]:
    """Tier-1 smoke data: the checkpoint's variable names and grid, the real land mask, and values drawn around
    the published normalisation means (mean + 0.1 x sigma x N(0, 1) in the normalised space). Plumbing only."""
    import netCDF4
    import numpy as np

    extra = plan["backend_extra"]
    stats = _read_stats(extra)
    lat, lon, land, lsm = _grid_and_land(extra["forcing_file"])
    shape = (MD15_LAT_COUNT, MD15_LON_COUNT)
    names = [*MD15_PROGNOSTIC_VARS, *FORCING_VARS]
    summary: dict[str, Any] = {"names": len(names), "grid": list(shape), "land_cells": int(land.sum())}
    for index, which in enumerate(("train", "valid")):
        part = plan["data"][which]
        target = os.path.join(out_dir, which) if out_dir else part["path"]
        n_time = int(part["n_time"])
        rng = np.random.default_rng(int(plan["schedule"]["seed"]) + index)
        os.makedirs(target, mode=0o755, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target, prefix=".smoke-", delete=False) as temp:
            tmp = temp.name
        try:
            with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
                ds.aimip_note = "Synthetic plumbing test data."
                ds.createDimension("time", n_time)
                ds.createDimension("varlev", len(names))
                ds.createDimension("lat", shape[0])
                ds.createDimension("lon", shape[1])
                tvar = ds.createVariable("time", "i8", ("time",))
                tvar.units, tvar.calendar = "days since 1970-01-01 00:00:00", "proleptic_gregorian"
                tvar[:] = np.asarray(_month_start_days(*_SYNTHETIC_START[which], n_time), dtype=np.int64)
                vvar = ds.createVariable("varlev", str, ("varlev",))
                for k, name in enumerate(names):
                    vvar[k] = name
                ds.createVariable("lat", "f4", ("lat",))[:] = lat
                ds.createVariable("lon", "f4", ("lon",))[:] = lon
                da = ds.createVariable("da", "f4", ("time", "varlev", "lat", "lon"))
                for k, name in enumerate(names):
                    if name == "LSMSFC":
                        da[:, k, :, :] = np.broadcast_to(lsm, (n_time, *shape))
                        continue
                    mu, sigma = float(stats[name]["mu"]), float(stats[name]["sigma"])
                    values = mu + 0.1 * sigma * rng.standard_normal((n_time, *shape), dtype=np.float32)
                    if name in MD15_SQRT_VARS:
                        values = values * values  # statistics describe the square root
                    elif name == "CISFC":
                        values = 1.0 / (1.0 + np.exp(-values))  # statistics describe the logit
                    if name in ("SSTKSFC", "CISFC"):
                        values[:, land] = np.nan
                    da[:, k, :, :] = values.astype(np.float32)
            os.chmod(tmp, 0o644)
            os.replace(tmp, os.path.join(target, DATA_FILE))
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        summary[f"{which}_steps"] = n_time
    return summary


def _read_split(part: dict[str, Any]) -> dict[str, Any]:
    """Read one split in physical units: dates, prognostic (T, 37, H, W), sst, ci, lsm (T, H, W)."""
    import netCDF4
    import numpy as np

    from ..md15 import _decode_nc_string_vector, _decode_nc_time_ym_strings, find_coincident_1p5_indices

    path = os.path.join(part["path"], DATA_FILE) if part["kind"] != "user" else _one_data_file(part)
    with netCDF4.Dataset(path, "r") as ds:
        for name in ("da", "varlev", "time", "lat", "lon"):
            if name not in ds.variables:
                raise ValidationError(f"{path}: variable {name!r} is missing (need da(time, varlev, lat, lon)).")
        dates = _decode_nc_time_ym_strings(ds)
        varlevs = _decode_nc_string_vector(ds.variables["varlev"])
        missing = [n for n in (*MD15_PROGNOSTIC_VARS, *FORCING_VARS) if n not in varlevs]
        if missing:
            raise ValidationError(f"{path}: varlev lacks {missing[:5]} ({len(missing)} missing).")
        da = ds.variables["da"]
        dims = tuple(str(d) for d in da.dimensions)
        if dims != ("time", "varlev", "lat", "lon"):
            raise ValidationError(f"{path}: da has dimensions {dims}, expected (time, varlev, lat, lon).")
        grid = find_coincident_1p5_indices(ds.variables["lat"][:], ds.variables["lon"][:])
        subset = part.get("subset") or {}
        lo, hi = str(subset.get("start_time") or "")[:10], str(subset.get("stop_time") or "")[:10]
        keep = [i for i, d in enumerate(dates) if (not lo or d >= lo) and (not hi or d <= hi)]
        if len(keep) < 2:
            raise ValidationError(f"{path}: fewer than two months in the selected period.")
        if keep != list(range(keep[0], keep[-1] + 1)):
            raise ValidationError(f"{path}: the time axis is not sorted.")
        raw = np.ma.filled(da[keep[0]: keep[-1] + 1], np.nan).astype(np.float32, copy=False)
        raw = raw[:, :, grid["lat_indices"], :][:, :, :, grid["lon_indices"]]
    dates = [dates[i] for i in keep]
    for a, b in zip(dates[:-1], dates[1:]):
        step = (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])
        if step != 1 or a[8:10] != "01" or b[8:10] != "01":
            raise ValidationError(f"{path}: times must be month starts in consecutive months ({a} -> {b}).")
    pick = [varlevs.index(n) for n in MD15_PROGNOSTIC_VARS]
    return {"path": path, "dates": dates, "prognostic": raw[:, pick],
            "sst": raw[:, varlevs.index("SSTKSFC")], "ci": raw[:, varlevs.index("CISFC")],
            "lsm": raw[:, varlevs.index("LSMSFC")]}


def _normalise(split: dict[str, Any], stats: dict[str, Any], masks: dict[str, Any] | None) -> dict[str, Any]:
    """Normalise one split as `md.open_era5_mini` + the authors' training script do.

    Prognostic channels: `aimip.md15.normalize_md15_prognostic_state` (the inference normalisation).
    Forcing channels (`scripts/train_conditional_pvae_on_era5.py:40-51`, `md/preprocessing.py:155-162`):
    a cell undefined at any month of the training split is masked for every month; sea-surface temperature is
    standardised and masked cells become 0; sea-ice cover is clipped to [1e-3, 1 - 1e-3] (masked cells take 1e-3),
    then logit and standardised; the third channel is the time-mean land-sea mask on cells where either field is
    masked and 0 elsewhere. The masks of the training split are reused for the validation split."""
    import numpy as np

    from ..md15 import normalize_md15_prognostic_state

    if masks is None:
        masks = {"sst": np.isfinite(split["sst"]).all(axis=0), "ci": np.isfinite(split["ci"]).all(axis=0)}
    sst_stats, ci_stats = stats["SSTKSFC"], stats["CISFC"]
    sst = np.where(masks["sst"][None], split["sst"], np.nan)
    sst = np.nan_to_num((sst - np.float32(sst_stats["mu"])) / np.float32(sst_stats["sigma"]), nan=0.0)
    ci = np.where(masks["ci"][None], split["ci"], np.nan).astype(np.float64)
    ci = np.where(ci > _CI_EPS, ci, _CI_EPS)
    ci = np.where(ci < 1.0 - _CI_EPS, ci, 1.0 - _CI_EPS)
    ci = (np.log(ci / (1.0 - ci)) - float(ci_stats["mu"])) / float(ci_stats["sigma"])
    lsm_mean = np.nan_to_num(np.nanmean(np.nan_to_num(split["lsm"], nan=0.0), axis=0), nan=0.0)
    third = np.where(masks["sst"] & masks["ci"], 0.0, lsm_mean).astype(np.float32)
    forcing = np.stack([sst.astype(np.float32), ci.astype(np.float32),
                        np.broadcast_to(third, sst.shape).astype(np.float32)], axis=1)
    months = np.asarray([[int(d[5:7])] for d in split["dates"]], dtype=np.float32)
    state = normalize_md15_prognostic_state(split["prognostic"], stats)
    return {"state": state, "forcing": forcing, "months": months, "masks": masks, "pairs": len(split["dates"]) - 1}


# ----------------------------------------------------------------------------- weights and restart files


def _digest(value: Any) -> str:
    import torch

    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _load_once(path: str) -> tuple[Any, str]:
    """Read the file once; return what torch loads from those bytes and their SHA-256."""
    import io

    import torch

    with open(path, "rb") as fh:
        raw = fh.read()
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True), hashlib.sha256(raw).hexdigest()


def _trained_tensors(payload: Any) -> dict[str, Any]:
    """Trainable tensors of a restart file, or every tensor of a plain `weights.pt` state dict."""
    if isinstance(payload, dict) and payload.get("format") == CKPT_FORMAT:
        return {name: payload["model"][name] for name in payload["trainable_names"]}
    return dict(payload)


def fingerprint(ckpt_path: str) -> dict[str, str]:
    """SHA-256 by parameter name: the trainable tensors of a restart file (`ckpt.tar` or its exported copy), or
    all tensors of a `weights.pt`."""
    payload, _ = _load_once(ckpt_path)
    return {name: _digest(value) for name, value in _trained_tensors(payload).items()}


def _atomic_torch_save(payload: Any, path: str) -> None:
    import torch

    # torch.save is given the open file, not the temporary path: its archive writer derives a name from the path
    # (text before the last dot of the file name) and refuses a dot-file name, for which that text is empty.
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _write_json(path: str, payload: dict[str, Any]) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def export_native(plan: dict[str, Any], ckpt_path: str, out_dir: str) -> dict[str, Any]:
    """Write the inference layout into `out_dir`: `weights.pt` (plain state dict, as `md.save_model` writes it)
    and a byte copy of the published `config.pkl`. Returns the primary file and the SHA-256 of both."""
    import shutil

    extra = plan["backend_extra"]
    payload, source_sha = _load_once(ckpt_path)
    state = payload["model"] if isinstance(payload, dict) and payload.get("format") == CKPT_FORMAT else payload
    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    weights = os.path.join(out_dir, "weights.pt")
    _atomic_torch_save(dict(state), weights)
    config = os.path.join(out_dir, "config.pkl")
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=out_dir)
    os.close(fd)
    try:
        shutil.copyfile(extra["config_pkl"], tmp)
        if _sha256_file(tmp) != extra["config_sha256"]:
            raise ExecutionError("The published config.pkl changed after the plan was written.")
        os.chmod(tmp, 0o644)
        os.replace(tmp, config)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return {"primary": "weights.pt", "source_sha256": source_sha,
            "files": {"weights.pt": _sha256_file(weights), "config.pkl": extra["config_sha256"]},
            "use": "Register the directory as the model checkpoint: weights.pt with its SHA-256, config.pkl unchanged."}


# ----------------------------------------------------------------------------- trainer rank


def _import_md(extra: dict[str, Any], snapshot_dir: str) -> Any:
    from ..md15 import load_verified_md_package
    from ..safe_pickle import stage_verified_code_snapshot

    staged = stage_verified_code_snapshot(
        extra["code_dir"], snapshot_dir, expected_tree_sha256=extra["code_tree_sha256"],
        expected_tree_files=extra["code_tree_files"], label="MD-1.5 code directory")
    return load_verified_md_package(staged, verify_tree=True, expected_tree_sha256=extra["code_tree_sha256"],
                                    expected_tree_files=extra["code_tree_files"])


def _build_model(md_module: Any, plan: dict[str, Any], device: Any) -> tuple[Any, int]:
    """The network on `device` and the number of parameters verified equal to the supplied weights."""
    import torch

    from ..md15 import load_md15_cvae
    from ..safe_pickle import pickle_load_verified, torch_load_verified

    extra, init = plan["backend_extra"], plan["init"]
    if init["mode"] == "checkpoint":
        model, _ = load_md15_cvae(os.path.dirname(init["checkpoint_path"]), config_sha256=extra["config_sha256"],
                                  weights_sha256=init["checkpoint_sha256"], device=device, md_module=md_module)
        base = torch_load_verified(init["checkpoint_path"], init["checkpoint_sha256"], map_location="cpu",
                                   weights_only=True, label="MD-1.5 weights.pt")
        checked = 0
        for name, value in model.named_parameters():
            if name not in base or not torch.equal(value.detach().cpu(), base[name]):
                raise ExecutionError(f"Initial parameter differs from the checkpoint: {name}")
            checked += 1
        return model, checked
    cfg = pickle_load_verified(extra["config_pkl"], extra["config_sha256"], map_location="cpu",
                               allow_torch_config=True, label="MD-1.5 config.pkl")
    cfg = dict(cfg)
    cfg["device"] = device
    cfg["statics"] = cfg["statics"].to(device=device, dtype=torch.float32)
    model = md_module.CVAE(**cfg).to(device)
    # Same treatment as the inference loader: on CPU the two latent scalars are parameters, on CUDA they are not
    # (md/diffusion.py:177-178); keep one state-dict layout on both.
    predictor = model.predictor
    for attr in ("latent_mu", "latent_log_sigma"):
        if attr in predictor._parameters and predictor._parameters[attr] is not None:
            setattr(predictor, attr, predictor._parameters.pop(attr).detach().to(device))
    return model, 0


def authors_epoch_order(torch: Any, count: int, batch: int) -> Any:
    """Sample order of one pass, drawn exactly as the authors' loaders draw it.

    `md/cvae.py:309,320` iterates `DataLoader(TensorDataset(...), batch_size, shuffle=True)`. Iterating such a
    loader takes two numbers from the global torch generator before its first batch (the loader's base seed, then
    the seed of its `RandomSampler`) and nothing after. Iterating the same loader over the indices takes the same
    two numbers and yields the same order, so training and validation consume the global generator as the
    authors' loop does and the noise of `compute_loss` follows the same sequence."""
    from torch.utils.data import DataLoader, TensorDataset

    loader = DataLoader(TensorDataset(torch.arange(int(count))), batch_size=int(batch), shuffle=True)
    return torch.cat([part[0] for part in loader])


def _weighted_loss(model: Any, terms: dict[str, Any]) -> Any:
    # md/cvae.py:366-370
    return (terms["Reconstruction"] * model.recon_weight + terms["KL Divergence"] * model.kl_weight
            + terms["Denoising Loss"] * model.prediction_weight
            + terms["Latent Population Mean Loss"] + terms["Latent Population LgVar Loss"])


def _train(config_path: str) -> int:
    import math

    import numpy as np
    import torch

    from ..md15 import select_md15_device
    from ..train_plan import EXPERIMENT_SUBDIR, STATE_DIR, load_plan

    if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
        from ..train_parity import enable_torch_determinism

        enable_torch_determinism(seed=int(os.environ.get("AIMIP_PARITY_SEED", "0")),
                                 warn_only=os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1")

    run_dir = os.path.dirname(os.path.abspath(config_path))
    plan = load_plan(run_dir)
    if plan.get("backend") != "md":
        raise ConfigError(f"{run_dir} is not an md-1.5 training directory.")
    extra, sch = plan["backend_extra"], plan["schedule"]
    os.umask(os.umask(0o077) | 0o022)
    exp_dir = os.path.join(run_dir, EXPERIMENT_SUBDIR)
    ck_dir = os.path.join(exp_dir, "training_checkpoints")
    os.makedirs(ck_dir, mode=0o755, exist_ok=True)
    ckpt, best_ckpt = os.path.join(ck_dir, "ckpt.tar"), os.path.join(ck_dir, "best_ckpt.tar")
    log_path = os.path.join(exp_dir, "out.log")

    stop = {"requested": False}

    def on_term(_signum: int, _frame: Any) -> None:
        stop["requested"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    def log(line: str) -> None:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    device = select_md15_device("cuda:0", torch.cuda.is_available())
    snapshot = os.path.join(exp_dir, ".aimip-md15-code")
    try:
        md_module = _import_md(extra, snapshot)
        stats = _read_stats(extra)
        train = _normalise(_read_split(plan["data"]["train"]), stats, None)
        valid = _normalise(_read_split(plan["data"]["valid"]), stats, train["masks"])
        batch = int(sch["batch_size"])
        per_epoch = math.ceil(train["pairs"] / batch)
        cap = int(sch["batches_per_epoch"] or 0)
        if cap > per_epoch:
            raise ConfigError(f"batches per epoch ({cap}) exceeds what the training split gives ({per_epoch}).")
        per_epoch = cap or per_epoch

        seed = int(sch["seed"])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed % (2**32 - 1))
        model, base_checked = _build_model(md_module, plan, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(sch["lr"]), weight_decay=WEIGHT_DECAY)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        progress = {"epoch": 0, "num_batches_seen": 0, "current_epoch_num_batches_seen": 0}
        best = {"recon": 999.0, "denoise": 999.0}  # md/cvae.py:329
        epoch_order: dict[str, Any] = {"order": None}
        if os.path.isfile(ckpt):
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            if saved.get("format") != CKPT_FORMAT or saved.get("plan_digest") != plan["digest"]:
                raise ExecutionError("The restart file belongs to another training plan.")
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimization"])
            progress = {key: int(saved[key]) for key in progress}
            best = {key: float(saved["best"][key]) for key in best}
            torch.set_rng_state(saved["rng"]["torch"])
            if len(saved["rng"]["cuda"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
            if progress["current_epoch_num_batches_seen"]:
                if saved.get("epoch_order") is None:
                    raise ExecutionError("The restart file stops inside an epoch but holds no sample order for it.")
                epoch_order["order"] = torch.as_tensor(saved["epoch_order"], dtype=torch.int64)
            log(f"Resumed at update {progress['num_batches_seen']} (epoch {progress['epoch']}).")
        else:
            if not names or (plan["init"]["mode"] == "checkpoint" and not base_checked):
                raise ExecutionError("No trainable parameters or checkpoint weights verified at initialization.")
            if plan["smoke"]:
                trainable = {n: _digest(p) for n, p in model.named_parameters() if p.requires_grad}
                from ..train_parity import read_torch_determinism_flags

                _write_json(os.path.join(run_dir, STATE_DIR, "smoke-initial.json"),
                            {"trainable": trainable, "frozen": {}, "base_parameters_checked": base_checked,
                             "determinism_flags": read_torch_determinism_flags(), "environment_shims": []})
            log(f"Initialised {plan['model']} ({plan['init']['mode']}): {len(names)} trainable tensors, "
                f"{train['pairs']} training pairs, {valid['pairs']} validation pairs.")

        data = {}
        for label, part in (("train", train), ("valid", valid)):
            data[label] = tuple(torch.as_tensor(part[key], dtype=torch.float32).to(device)
                                for key in ("forcing", "state", "months"))

        def payload() -> dict[str, Any]:
            return {
                "format": CKPT_FORMAT, "plan_digest": plan["digest"], **progress,
                "optimization": optimizer.state_dict(),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "trainable_names": names, "best": dict(best),
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
                "epoch_order": (epoch_order["order"].tolist()
                                if progress["current_epoch_num_batches_seen"] and epoch_order["order"] is not None
                                else None),
            }

        def batches(label: str, order: Any) -> Any:
            forcing, state, months = data[label]
            for index in order.split(batch):
                index = index.to(device)
                yield (forcing[index], state[index], months[index],
                       forcing[index + 1], state[index + 1], months[index + 1])

        every = int(sch.get("checkpoint_every_n_batches") or 0)
        max_epochs, in_segment = int(sch["epochs"]), 0
        while progress["epoch"] < max_epochs and in_segment < int(sch["segment_epochs"]):
            epoch = progress["epoch"]
            denoise = epoch % DENOISE_EVERY == 2
            done = progress["current_epoch_num_batches_seen"]
            if not done or epoch_order["order"] is None:
                epoch_order["order"] = authors_epoch_order(torch, train["pairs"], batch)
            order = epoch_order["order"][: per_epoch * batch]
            model.train()
            for number, (f0, x0, m0, f1, x1, _m1) in enumerate(batches("train", order)):
                if number < done:
                    continue
                optimizer.zero_grad()
                # The target month's seasonality is the input month, as in md/cvae.py:357.
                terms = model.compute_loss(f0, x0, m0, f1, x1, m0, denoise=denoise, validation=False)
                loss = _weighted_loss(model, terms)
                value = float(loss.item())
                if not math.isfinite(value):
                    log(f"Step {progress['num_batches_seen'] + 1}: loss={value}")
                    raise ExecutionError("Non-finite training loss; the last committed restart file is kept.")
                loss.backward()
                optimizer.step()
                progress["num_batches_seen"] += 1
                progress["current_epoch_num_batches_seen"] += 1
                log(f"Step {progress['num_batches_seen']}: loss={value!r}")
                last_of_epoch = progress["current_epoch_num_batches_seen"] >= per_epoch
                if not last_of_epoch and (stop["requested"] or (every and progress["num_batches_seen"] % every == 0)):
                    _atomic_torch_save(payload(), ckpt)
                if stop["requested"] and not last_of_epoch:
                    log(f"Stopped on signal after update {progress['num_batches_seen']}; restart file written.")
                    return 0

            model.eval()
            sums = {"Reconstruction": 0.0, "Denoising Loss": 0.0}
            count = 0
            with torch.no_grad():
                for f0, x0, m0, f1, x1, m1 in batches("valid", authors_epoch_order(torch, valid["pairs"], batch)):
                    terms = model.compute_loss(f0, x0, m0, f1, x1, m1, denoise=denoise, validation=True)
                    for key in sums:
                        sums[key] += float(terms[key].item()) * x0.size(0)
                    count += x0.size(0)
            recon, pred = sums["Reconstruction"] / count, sums["Denoising Loss"] / count
            progress["epoch"] += 1
            progress["current_epoch_num_batches_seen"] = 0
            in_segment += 1
            improved = recon < best["recon"] and pred < best["denoise"]  # md/cvae.py:416-419
            if improved:
                best = {"recon": recon, "denoise": pred}
            state = payload()
            _atomic_torch_save(state, ckpt)
            if improved:
                _atomic_torch_save(state, best_ckpt)
            log(f"Epoch {progress['epoch']}: valid/reconstruction: {recon:.8g}, valid/denoising: {pred:.8g}"
                + (" (best)" if improved else ""))
            if stop["requested"]:
                log("Stopped on signal at the end of the epoch.")
                break
        return 0
    finally:
        import shutil

        shutil.rmtree(snapshot, ignore_errors=True)


# ----------------------------------------------------------------------------- S4 forecast


def smoke_forecast(plan: dict[str, Any], ckpt_path: str, steps: int) -> dict[str, Any]:
    """Run `steps` months with the trained weights through `aimip.md15.run_md15`, the inference runner.

    `ckpt_path` is a restart file (`ckpt.tar` or its exported copy) or a `weights.pt` with `config.pkl` beside it.
    A restart file is read once: `executed_checkpoint_sha256` is the SHA-256 of those bytes, the weights taken
    from them are written in the inference layout, and the inference loader verifies the SHA-256 of that
    `weights.pt` (`native_weights_sha256`) and of the published `config.pkl` before it loads either."""
    if os.path.basename(ckpt_path) == "weights.pt":
        return _forecast_from_weights(plan, ckpt_path, _sha256_file(ckpt_path), steps)
    with tempfile.TemporaryDirectory(prefix="smoke-native-", dir=plan["run_dir"]) as export_dir:
        exported = export_native(plan, ckpt_path, export_dir)
        weights = os.path.join(export_dir, exported["primary"])
        return _forecast_from_weights(plan, weights, exported["source_sha256"], steps)


def _forecast_from_weights(plan: dict[str, Any], weights: str, source_sha: str, steps: int) -> dict[str, Any]:
    import netCDF4
    import numpy as np

    from ..md15 import _decode_nc_time_ym_strings, run_md15

    run_dir, extra = plan["run_dir"], plan["backend_extra"]
    result: dict[str, Any] = {"steps": int(steps), "ok": False, "all_finite": False, "variables_checked": 0,
                              "executed_checkpoint_sha256": source_sha}
    weights_sha = _sha256_file(weights)
    result["native_weights_sha256"] = weights_sha

    part = plan["data"]["train"]
    ic_file = os.path.join(part["path"], DATA_FILE) if part["kind"] != "user" else _one_data_file(part)
    with netCDF4.Dataset(ic_file, "r") as ds:
        start = _decode_nc_time_ym_strings(ds)[0]
    result["start"] = start
    out_dir = os.path.join(run_dir, "smoke-infer")
    if os.path.exists(out_dir):
        out_dir = tempfile.mkdtemp(prefix="smoke-infer-", dir=run_dir)
    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    job = {
        "steps": int(steps), "members": 1, "seed": int(plan["schedule"]["seed"]),
        "start": f"{start}T00:00:00", "device": "cuda:0",
        "code_dir": extra["code_dir"], "code_is_override": False, "verify_code_tree": True,
        "code_tree_sha256": extra["code_tree_sha256"], "code_tree_files": extra["code_tree_files"],
        "stats_file": extra["stats_file"], "stats_sha256": extra["stats_sha256"],
        "forcing_file": extra["forcing_file"], "ic_file": ic_file,
        "ckpt_dir": os.path.dirname(weights), "config_sha256": extra["config_sha256"], "weights_sha256": weights_sha,
    }
    try:
        summary = run_md15(out_dir, job)
    except SystemExit as exc:
        result["error"] = f"The inference runner stopped the forecast (exit code {exc.code})."
        return result
    result["months_written"] = summary["months_written"]["atmosphere"]
    bad: list[str] = []
    checked = 0
    with netCDF4.Dataset(os.path.join(out_dir, "monthly_mean_predictions.nc"), "r") as ds:
        for name, var in ds.variables.items():
            if "lat" not in var.dimensions or "lon" not in var.dimensions or getattr(var.dtype, "kind", "") != "f":
                continue
            checked += 1
            if not np.isfinite(np.ma.filled(var[:], np.nan)).all():
                bad.append(str(name))
    result.update({"variables_checked": checked, "non_finite_variables": bad,
                   "all_finite": checked > 0 and not bad})
    result["ok"] = bool(result["all_finite"] and result["months_written"] == int(steps))
    return result


def main(argv: list[str]) -> int:
    from ..train_plan import load_plan

    if len(argv) == 2 and argv[0] == "--train":
        return _train(argv[1])
    if len(argv) == 4 and argv[0] == "--export-native":
        print(json.dumps(export_native(load_plan(argv[1]), argv[2], argv[3]), indent=2, sort_keys=True))
        return 0
    if len(argv) == 4 and argv[0] == "--smoke-forecast":
        result = smoke_forecast(load_plan(argv[1]), argv[2], int(argv[3]))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else 1
    print("usage: python -m aimip.train_backends.md --train <run>/train-config.yaml\n"
          "       python -m aimip.train_backends.md --export-native <run> <ckpt.tar> <out-dir>\n"
          "       python -m aimip.train_backends.md --smoke-forecast <run> <ckpt.tar | weights.pt> <months>",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    from ..train_exec import _ensure_writable_home

    _ensure_writable_home()
    try:
        sys.exit(main(sys.argv[1:]))
    except (ConfigError, ExecutionError, ValidationError) as exc:
        print(f"aimip md-1.5 trainer: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
