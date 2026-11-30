"""`aimip train` backend for DLESyM (`dlesym-v1.0`, `dlesym-v0-isccp`, `dlesym-aimip`): the atmosphere network.

A DLESyM release is two networks, atmosphere and ocean, that the authors train in separate runs. This backend
trains the atmosphere network (`HEALPixRecUNet`, HEALPix nside 64) starting from the released PhysicsNeMo module
file; the ocean network of the release is used unchanged in the forecast check. `dlesym-aimip` is the v0 release
run with a prescribed sea-surface temperature; its networks, and so its training, are those of `dlesym-v0-isccp`.

For `dlesym-v0-isccp` and `dlesym-aimip`:
- training delegates directly to the authors' `AtmosSci-DLESM/DLESyM@91ffcbe83f74ff69255ed3c7a5b44c3953c2639b`
  `training.dlwp.trainer.trainer.Trainer` (subclassed only for atomic restart-by-rename, segment boundaries,
  per-step logging, and SIGTERM hooks), `CoupledTimeSeriesDataModule`, `HEALPixRecUNet`, `WeightedMSE`, `Adam`,
  and `CosineAnnealingLR`;
- every recipe value (`learning_rate`, `batch_size`, `amp_mode`, `max_norm`, `WeightedMSE` weights,
  `CosineAnnealingLR` `T_max`/`eta_min`, architecture, scaling, coupling) is read directly from the hash-verified
  released Hydra config `models/dlwp/.hydra/config.yaml` (SHA-256 `4450e142...`), never re-typed;
- synthetic smoke data is written in the authors' prebuilt Zarr layout opened by `CoupledTimeSeriesDataModule`.

For `dlesym-v1.0` (no published training config yet), the PhysicsNeMo `.mdlus` fallback loop is retained unchanged.

Only the smoke test with self-generated data is offered. Training on real data needs the prepared HEALPix store of
the authors' data pipeline, which this package does not describe yet; `plan_extra` refuses it with that reason.

Login-node hooks import neither torch nor numpy.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import threading
import types
from typing import Any

from ..errors import ConfigError, ExecutionError, ValidationError
from .md import _atomic_torch_save, _digest, _load_once, _sha256_file, _write_json

PHYSICSNEMO_PIN = "NVIDIA/physicsnemo@1dacf8d691bb0ab987e8832debacab2dbe0043bb"
TRAINER_PIN = f"{PHYSICSNEMO_PIN} (examples/weather/dlwp_healpix)"

DLESYM_CODE_REPO = "AtmosSci-DLESM/DLESyM"
DLESYM_CODE_COMMIT = "91ffcbe83f74ff69255ed3c7a5b44c3953c2639b"
DLESYM_ARCHIVE_SHA256 = "3d1f1420b98897030711444d9b51e935d81d02d2493ec5327cda09e4ae3941e6"
DLESYM_TREE_SHA256 = "1979ece67aa62d4d9f1cbf74f5b91afc0b36bd612b93f9801eb9b1d969118080"
DLESYM_ATMOS_CONFIG_RELPATH = "models/dlwp/.hydra/config.yaml"
DLESYM_ATMOS_CONFIG_SHA256 = "4450e142be81c3ef2fd107420927af7ebf59aef7aaaf1e6c227f1a667880f618"
DLESYM_ATMOS_CONFIG_LFS_URL = (
    f"https://media.githubusercontent.com/media/{DLESYM_CODE_REPO}/{DLESYM_CODE_COMMIT}/{DLESYM_ATMOS_CONFIG_RELPATH}"
)
DLESYM_V0_TRAINER_PIN = f"{DLESYM_CODE_REPO}@{DLESYM_CODE_COMMIT} (training/dlwp/trainer/trainer.py:Trainer)"

_V1_ENTRY: dict[str, Any] = {
    "init_modes": ["checkpoint"],
    "lora": False,
    "venv": "venv-emu",
    "trainer_pin": TRAINER_PIN,
    "network": "HEALPixRecUNet (atmosphere network of the coupled pair)",
    "loss": "WeightedMSE, authors' HEALPix-64 coupled-atmosphere weights",
}
_V0_ENTRY: dict[str, Any] = {
    "init_modes": ["checkpoint"],
    "lora": False,
    "venv": "venv-emu",
    "trainer_pin": DLESYM_V0_TRAINER_PIN,
    "network": "HEALPixRecUNet (AtmosSci-DLESM/DLESyM@91ffcbe8 models/dlwp/.hydra/config.yaml)",
    "loss": "training.dlwp.trainer.criterion.WeightedMSE (models/dlwp/.hydra/config.yaml)",
}
SUPPORTED: dict[str, dict[str, Any]] = {
    "dlesym-v1.0": dict(_V1_ENTRY),
    "dlesym-v0-isccp": dict(_V0_ENTRY),
    "dlesym-aimip": dict(_V0_ENTRY),
}

# Package layout of each release: version key, directory of the version (empty: the package root), module files
# relative to it, and the inference wrapper that loads the pair.
_V0_LAYOUT = {"version": "v0", "version_dir": "", "atmos": "atmos_model_0.mdlus", "ocean": "ocean_model_0.mdlus",
              "wrapper": "v0"}
_LAYOUTS: dict[str, dict[str, str]] = {
    "dlesym-v1.0": {"version": "v1.0", "version_dir": "checkpoints/v1.0", "atmos": "atmos/atmos_model_0.mdlus",
                    "ocean": "ocean/ocean_model_0.mdlus", "wrapper": "v1"},
    "dlesym-v0-isccp": _V0_LAYOUT,
    "dlesym-aimip": _V0_LAYOUT,
}
# AtmosSci-DLESM/DLESyM, training/configs/trainer/criterion/hpx64_coupled-atmos.yaml and hpx64_coupled-atmos-olr.yaml:
# z500, tau300-700, z1000, t2m0, tcwv0, t850, z250, ws10 (and olr). Keys are the names of the release packages;
# the authors' own names for the same fields are accepted too.
_LOSS_WEIGHTS: dict[str, float] = {
    "z500": 1.5054, "tau300-700": 0.875, "z1000": 0.2817, "t2m": 0.4683, "tcwv": 0.1034, "t850": 0.2619,
    "z250": 2.9634, "ws10m": 0.0231, "rlut": 0.0055,
    "t2m0": 0.4683, "tcwv0": 0.1034, "ws10": 0.0231, "olr": 0.0055,
}
MAX_GRAD_NORM = 0.25  # examples/weather/dlwp_healpix/configs/trainer/dlwp.yaml
CKPT_FORMAT = "aimip-dlesym-train v1"
DATA_FILE = "data.nc"
ZARR_DATASET_NAME = "dlesym_smoke"
_SYNTHETIC_START = {"train": "2000-01-01T00:00:00", "valid": "2001-01-01T00:00:00"}


# ----------------------------------------------------------------------------- pinned DLESyM v0 source & config


def _is_git_lfs_pointer(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(128)
        return head.startswith(b"version https://git-lfs.github.com/spec/v1")
    except OSError:
        return False


def _candidate_data_roots(extra: dict[str, Any] | None = None) -> list[str]:
    roots: list[str] = []
    if isinstance(extra, dict):
        dr = str(extra.get("data_root") or "").strip()
        if dr:
            roots.append(dr)
    env_data = (os.environ.get("AIMIP_DATA") or "").strip()
    if env_data and env_data not in roots:
        roots.append(env_data)
    return roots


def resolve_dlesym_code_dir(
    extra: dict[str, Any] | None = None,
    *,
    required: bool = True,
) -> str | None:
    """Locate the pinned `AtmosSci-DLESM/DLESyM@91ffcbe8` source tree (contains `scripts/train.py` and `training/dlwp`)."""
    candidates: list[str] = []
    env_code = (os.environ.get("AIMIP_DLESYM_CODE") or "").strip()
    if env_code:
        candidates.append(env_code)
    if isinstance(extra, dict):
        ex_code = str(extra.get("dlesym_code_dir") or "").strip()
        if ex_code:
            candidates.append(ex_code)
    for root in _candidate_data_roots(extra):
        candidates.append(os.path.join(root, "train-references", "dlesym-v0-isccp", "source"))
        candidates.append(os.path.join(root, "train-references", "dlesym-aimip", "source"))
        candidates.append(os.path.join(root, "code", "DLESyM"))

    seen: set[str] = set()
    for raw in candidates:
        if not raw:
            continue
        norm = os.path.abspath(raw)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.islink(norm):
            raise ExecutionError(f"Refusing symlinked DLESyM source directory: {norm}")
        if os.path.isdir(norm) and os.path.isfile(os.path.join(norm, "scripts", "train.py")) and os.path.isfile(
            os.path.join(norm, "training", "dlwp", "trainer", "trainer.py")
        ):
            return norm

    if not required:
        return None
    raise ExecutionError(
        f"Pinned {DLESYM_CODE_REPO}@{DLESYM_CODE_COMMIT[:8]} source tree not found. "
        "Run `aimip train parity dlesym-v0-isccp --fetch-reference` on a login node or set AIMIP_DLESYM_CODE."
    )


def resolve_dlesym_atmos_config(
    extra: dict[str, Any] | None = None,
    *,
    code_dir: str | None = None,
    required: bool = True,
) -> str | None:
    """Locate and SHA-256-verify the released `models/dlwp/.hydra/config.yaml` (LFS object, 6252 bytes)."""
    candidates: list[str] = []
    env_cfg = (os.environ.get("AIMIP_DLESYM_CONFIG") or "").strip()
    if env_cfg:
        candidates.append(env_cfg)
    if isinstance(extra, dict):
        ex_cfg = str(extra.get("dlesym_config_path") or "").strip()
        if ex_cfg:
            candidates.append(ex_cfg)
    if code_dir:
        base_code = os.path.abspath(code_dir)
        candidates.append(os.path.join(base_code, DLESYM_ATMOS_CONFIG_RELPATH))
        parent = os.path.dirname(base_code)
        candidates.append(os.path.join(parent, "lfs", DLESYM_ATMOS_CONFIG_RELPATH))
        candidates.append(os.path.join(parent, "models_dlwp_.hydra_config.yaml"))
    for root in _candidate_data_roots(extra):
        for m in ("dlesym-v0-isccp", "dlesym-aimip"):
            candidates.append(os.path.join(root, "train-references", m, "lfs", DLESYM_ATMOS_CONFIG_RELPATH))
            candidates.append(os.path.join(root, "train-references", m, "source", DLESYM_ATMOS_CONFIG_RELPATH))
        candidates.append(os.path.join(root, "code", "DLESyM", DLESYM_ATMOS_CONFIG_RELPATH))

    seen: set[str] = set()
    for raw in candidates:
        if not raw:
            continue
        norm = os.path.abspath(raw)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.islink(norm):
            raise ExecutionError(f"Refusing symlinked DLESyM config: {norm}")
        if not os.path.isfile(norm):
            continue
        if _is_git_lfs_pointer(norm):
            # Inside an unpacked GitHub tarball without LFS checkout, models/dlwp/.hydra/config.yaml is a pointer;
            # keep searching for the fetched LFS object.
            continue
        actual = _sha256_file(norm)
        if actual != DLESYM_ATMOS_CONFIG_SHA256:
            raise ExecutionError(
                f"DLESyM released models/dlwp/.hydra/config.yaml SHA-256 mismatch at {norm}: "
                f"expected {DLESYM_ATMOS_CONFIG_SHA256}, got {actual}."
            )
        return norm

    if not required:
        return None
    raise ExecutionError(
        f"Pinned {DLESYM_CODE_REPO}@{DLESYM_CODE_COMMIT[:8]} {DLESYM_ATMOS_CONFIG_RELPATH} "
        f"(sha256 {DLESYM_ATMOS_CONFIG_SHA256[:12]}...) not found (or only Git LFS pointer present). "
        "Run `aimip train parity dlesym-v0-isccp --fetch-reference` on a login node or set AIMIP_DLESYM_CONFIG."
    )


def load_verified_dlesym_config(config_path: str) -> dict[str, Any]:
    """Verify SHA-256 of *config_path* against `DLESYM_ATMOS_CONFIG_SHA256` and parse it as YAML."""
    import yaml

    if os.path.islink(config_path):
        raise ValidationError(f"Refusing symlinked DLESyM config: {config_path}")
    if not os.path.isfile(config_path):
        raise ConfigError(f"DLESyM config not found: {config_path}", field="author_config")
    actual = _sha256_file(config_path)
    if actual != DLESYM_ATMOS_CONFIG_SHA256:
        raise ValidationError(
            f"DLESyM {DLESYM_ATMOS_CONFIG_RELPATH} SHA-256 mismatch at {config_path}: "
            f"expected {DLESYM_ATMOS_CONFIG_SHA256}, got {actual}."
        )
    with open(config_path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if not isinstance(doc, dict):
        raise ValidationError(f"Malformed DLESyM YAML config: {config_path}")
    return doc


def _parse_hours(val: Any) -> int:
    if isinstance(val, int):
        return int(val)
    text = str(val).strip().upper()
    if text.endswith("H"):
        return int(text[:-1])
    raise ValidationError(f"Unsupported DLESyM time step format: {val!r}")


def dlesym_window_length(cfg: dict[str, Any]) -> int:
    """Compute `TimeSeriesDataset._window_length` (data_loading.py:306-310) directly from the released Hydra config."""
    data = cfg["data"]
    model = cfg["model"]
    presteps = int(model.get("presteps", 0))
    in_t_base = int(data["input_time_dim"])
    in_t = in_t_base + presteps * in_t_base
    out_t = int(data["output_time_dim"])
    dt_h = _parse_hours(data["data_time_step"])
    step_h = _parse_hours(data["time_step"])
    gap_h = _parse_hours(data.get("gap") or data["time_step"])
    if step_h % dt_h != 0 or gap_h % dt_h != 0:
        raise ValidationError(f"DLESyM time_step={step_h}h / gap={gap_h}h not multiples of data_time_step={dt_h}h.")
    interval = step_h // dt_h
    return interval * (in_t - 1) + 1 + (gap_h // dt_h) + interval * (out_t - 1)


def build_dlesym_hydra_overrides(
    *,
    output_dir: str,
    seed: int,
    zarr_dir: str,
    dataset_name: str,
    splits: dict[str, str],
    max_epochs: int,
    num_workers: int = 0,
    checkpoint_name: str | None = None,
    load_weights_only: bool = True,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    hydra_run_dir: str | None = None,
) -> list[str]:
    """Build leaf Hydra CLI overrides for plain `scripts/train.py --config-path <dir> --config-name config`."""
    overrides: list[str] = [
        f"output_dir='{output_dir}'",
        f"seed={int(seed)}",
        f"num_workers={int(num_workers)}",
        f"data.src_directory='{zarr_dir}'",
        f"data.dst_directory='{zarr_dir}'",
        f"data.dataset_name='{dataset_name}'",
        f"data.splits.train_date_start='{splits['train_date_start']}'",
        f"data.splits.train_date_end='{splits['train_date_end']}'",
        f"data.splits.val_date_start='{splits['val_date_start']}'",
        f"data.splits.val_date_end='{splits['val_date_end']}'",
        f"data.splits.test_date_start='{splits['test_date_start']}'",
        f"data.splits.test_date_end='{splits['test_date_end']}'",
        f"trainer.max_epochs={int(max_epochs)}",
    ]
    if checkpoint_name is not None:
        overrides.append(f"checkpoint_name='{checkpoint_name}'")
        overrides.append(f"load_weights_only={'true' if load_weights_only else 'false'}")
    if batch_size is not None:
        overrides.append(f"batch_size={int(batch_size)}")
    if learning_rate is not None:
        overrides.append(f"learning_rate={repr(float(learning_rate))}")
    if hydra_run_dir is not None:
        overrides.append(f"hydra.run.dir='{hydra_run_dir}'")
    return overrides


def build_dlesym_aimip_overrides(
    plan: dict[str, Any],
    *,
    raw_cfg: dict[str, Any],
    exp_dir: str,
    zarr_dir: str,
    dataset_name: str,
    splits: dict[str, str],
) -> list[str]:
    """Build the exact override list our `_train_v0` backend applies on top of `models/dlwp/.hydra/config.yaml`."""
    sch = plan["schedule"]
    bs = int(sch["batch_size"])
    lr = float(sch["lr"])
    bs_ov = bs if bs != int(raw_cfg["batch_size"]) else None
    lr_ov = lr if not math.isclose(lr, float(raw_cfg["learning_rate"]), rel_tol=1e-12, abs_tol=0.0) else None
    return build_dlesym_hydra_overrides(
        output_dir=str(exp_dir),
        seed=int(sch["seed"]),
        zarr_dir=str(zarr_dir),
        dataset_name=str(dataset_name),
        splits=dict(splits),
        max_epochs=int(sch["epochs"]),
        num_workers=int(sch.get("num_data_workers") or 0),
        checkpoint_name=None,
        batch_size=bs_ov,
        learning_rate=lr_ov,
        hydra_run_dir=None,
    )


def build_dlesym_audit_config(
    raw_cfg: dict[str, Any],
    *,
    output_dir: str | None = None,
    seed: int | None = None,
    num_workers: int | None = None,
    zarr_dir: str | None = None,
    dataset_name: str | None = None,
    splits: dict[str, str] | None = None,
    max_epochs: int | None = None,
    checkpoint_name: str | None = None,
    load_weights_only: bool | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
) -> dict[str, Any]:
    """Resolve `models/dlwp/.hydra/config.yaml` interpolations into a concrete audit dict for `diff_configs`."""
    cfg = copy.deepcopy(raw_cfg)
    if output_dir is not None:
        cfg["output_dir"] = str(output_dir)
    if seed is not None:
        cfg["seed"] = int(seed)
    if num_workers is not None:
        cfg["num_workers"] = int(num_workers)
    if checkpoint_name is not None:
        cfg["checkpoint_name"] = str(checkpoint_name)
    if load_weights_only is not None:
        cfg["load_weights_only"] = bool(load_weights_only)
    if batch_size is not None:
        cfg["batch_size"] = int(batch_size)
    if learning_rate is not None:
        cfg["learning_rate"] = float(learning_rate)
    if zarr_dir is not None:
        cfg["data"]["src_directory"] = str(zarr_dir)
        cfg["data"]["dst_directory"] = str(zarr_dir)
    if dataset_name is not None:
        cfg["data"]["dataset_name"] = str(dataset_name)
    if splits is not None:
        cfg["data"]["splits"] = dict(splits)
    if isinstance(cfg["data"].get("splits"), dict):
        cfg["data"]["splits"] = {
            str(k): (v.isoformat() if hasattr(v, "isoformat") else str(v))
            for k, v in cfg["data"]["splits"].items()
        }
    if max_epochs is not None:
        cfg["trainer"]["max_epochs"] = int(max_epochs)

    # Resolve all config interpolations identically to scripts/train.py runtime composition.
    exp_name = str(cfg.get("experiment_name") or "")
    out_dir = str(cfg.get("output_dir") or "").replace("${experiment_name}", exp_name)
    cfg["output_dir"] = out_dir
    bs = int(cfg["batch_size"])
    lr = float(cfg["learning_rate"])
    nw = int(cfg["num_workers"])
    me = int(cfg["trainer"]["max_epochs"])
    data = cfg["data"]
    nside = int(data["nside"])
    data["cube_dim"] = nside
    mod = data["module"]
    mod["src_directory"] = data["src_directory"]
    mod["dst_directory"] = data["dst_directory"]
    mod["dataset_name"] = data["dataset_name"]
    mod["prefix"] = data["prefix"]
    mod["suffix"] = data["suffix"]
    mod["data_format"] = data["data_format"]
    mod["batch_size"] = bs
    mod["input_variables"] = list(data["input_variables"])
    mod["output_variables"] = data["output_variables"]
    mod["constants"] = copy.deepcopy(data["constants"])
    mod["scaling"] = copy.deepcopy(data["scaling"])
    mod["splits"] = copy.deepcopy(data["splits"])
    mod["presteps"] = int(cfg["model"]["presteps"])
    mod["input_time_dim"] = int(data["input_time_dim"])
    mod["output_time_dim"] = int(data["output_time_dim"])
    mod["data_time_step"] = data["data_time_step"]
    mod["time_step"] = data["time_step"]
    mod["gap"] = data["gap"]
    mod["add_insolation"] = bool(data["add_insolation"])
    mod["cube_dim"] = nside
    mod["num_workers"] = nw
    mod["prebuilt_dataset"] = bool(data["prebuilt_dataset"])
    for c in mod.get("couplings") or []:
        params = c.get("params") or {}
        params["batch_size"] = bs
        params["input_time_dim"] = int(data["input_time_dim"])
        params["output_time_dim"] = int(data["output_time_dim"])
        params["presteps"] = int(cfg["model"]["presteps"])

    # scripts/train.py:74-83 runtime model channel assignment.
    in_ch = len(data["input_variables"])
    out_ch = len(data["output_variables"]) if data["output_variables"] is not None else in_ch
    n_const = 0 if data.get("constants") is None else len(data["constants"])
    dec_in = int(bool(data.get("add_insolation", False)))
    model = cfg["model"]
    model["input_time_dim"] = int(data["input_time_dim"])
    model["output_time_dim"] = int(data["output_time_dim"])
    model["delta_time"] = data["time_step"]
    model["couplings"] = copy.deepcopy(mod.get("couplings") or [])
    model["input_channels"] = in_ch
    model["output_channels"] = out_ch
    model["n_constants"] = n_const
    model["decoder_input_channels"] = dec_in

    trainer = cfg["trainer"]
    trainer["output_dir"] = out_dir
    if isinstance(trainer.get("optimizer"), dict):
        trainer["optimizer"]["lr"] = lr
    if isinstance(trainer.get("lr_scheduler"), dict):
        trainer["lr_scheduler"]["optimizer"] = "<runtime-optimizer>"
        trainer["lr_scheduler"]["T_max"] = me
    return cfg


def install_dlesym_env_shims() -> list[str]:
    """Install minimal ImportError / PyTorch-2.x / NumPy-2.x compat shims identically in both parity arms.

    Never alters forward/backward/optimizer/scheduler/loss math; returns exact list of installed shims.
    """
    installed: list[str] = []

    # 1. Optional tensorboard SummaryWriter (trainer.py:9).
    try:
        import torch.utils.tensorboard  # noqa: F401
    except ImportError:
        import torch.utils as _tutils

        tb_mod = types.ModuleType("torch.utils.tensorboard")

        class _NoOpSummaryWriter:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                pass

            def add_scalar(self, *_a: Any, **_kw: Any) -> None:
                pass

            def add_figure(self, *_a: Any, **_kw: Any) -> None:
                pass

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        tb_mod.SummaryWriter = _NoOpSummaryWriter  # type: ignore[attr-defined]
        sys.modules["torch.utils.tensorboard"] = tb_mod
        setattr(_tutils, "tensorboard", tb_mod)
        installed.append("torch.utils.tensorboard.SummaryWriter no-op stub (ImportError only)")

    # 2. Optional torchinfo.summary (scripts/train.py:11).
    try:
        import torchinfo  # noqa: F401
    except ImportError:
        ti_mod = types.ModuleType("torchinfo")
        ti_mod.summary = lambda *_a, **_kw: None  # type: ignore[attr-defined]
        sys.modules["torchinfo"] = ti_mod
        installed.append("torchinfo.summary no-op stub (ImportError only)")

    # 3. Unused top-level import gradient_descent_the_ultimate_optimizer (scripts/train.py:13).
    try:
        import gradient_descent_the_ultimate_optimizer  # noqa: F401
    except ImportError:
        g_mod = types.ModuleType("gradient_descent_the_ultimate_optimizer")
        g_mod.gdtuo = types.ModuleType("gradient_descent_the_ultimate_optimizer.gdtuo")  # type: ignore[attr-defined]
        sys.modules["gradient_descent_the_ultimate_optimizer"] = g_mod
        installed.append("gradient_descent_the_ultimate_optimizer stub (unused scripts/train.py:13 import)")

    # 4. PyTorch 2.7+ removed deprecated `verbose` kwarg from CosineAnnealingLR (config.yaml:237 has verbose: false).
    try:
        import torch.optim.lr_scheduler as _lrs

        _cos = _lrs.CosineAnnealingLR
        if "verbose" not in inspect.signature(_cos.__init__).parameters and not getattr(
            _cos.__init__, "_aimip_verbose_shim", False
        ):
            _orig_init = _cos.__init__

            def _compat_init(self: Any, *args: Any, **kwargs: Any) -> None:
                kwargs.pop("verbose", None)
                _orig_init(self, *args, **kwargs)

            _compat_init._aimip_verbose_shim = True  # type: ignore[attr-defined]
            _cos.__init__ = _compat_init  # type: ignore[method-assign]
            installed.append("CosineAnnealingLR ignores deprecated verbose kwarg removed in PyTorch 2.7+")
    except Exception:
        pass

    # 5. NumPy 2.0+ removed np.infty alias (training/dlwp/utils.py:181,250).
    try:
        import numpy as _np

        if not hasattr(_np, "infty"):
            _np.infty = _np.inf  # type: ignore[attr-defined]
            installed.append("numpy.infty alias restored for NumPy 2.x (training/dlwp/utils.py:181,250)")
    except Exception:
        pass

    # 6. pandas 3.0+ rejects uppercase 'H' in Timedelta ('3H', '6H', '0H' in config.yaml:46,120-122).
    try:
        import pandas as _pd

        try:
            _pd.Timedelta("3H")
        except ValueError:
            if not getattr(_pd.Timedelta, "_aimip_h_compat", False):
                _orig_td = _pd.Timedelta

                def _compat_td(value: Any = None, *args: Any, **kwargs: Any) -> Any:
                    if isinstance(value, str) and value.endswith("H") and value[:-1].lstrip("+-").isdigit():
                        value = value[:-1] + "h"
                    return _orig_td(value, *args, **kwargs)

                _compat_td._aimip_h_compat = True  # type: ignore[attr-defined]
                _pd.Timedelta = _compat_td  # type: ignore[assignment]
                installed.append("pandas.Timedelta uppercase-H compatibility for pandas 3.x")
    except Exception:
        pass

    return installed


def _align_dlesym_capped_activation_buffers(
    src_sd: dict[str, Any],
    *,
    target_sd: dict[str, Any] | None = None,
    drop_redundant_aliases: bool = False,
) -> dict[str, Any]:
    """Align duplicate `SymmetricConvNeXtBlock.activation.cap` constant buffers between PhysicsNeMo `.mdlus` and
    `AtmosSci-DLESM/DLESyM@91ffcbe8`.

    PhysicsNeMo's `SymmetricConvNeXtBlock` stores `self.activation = activation` in addition to appending the same
    `CappedGELU(cap_value=10)` module inside `self.convblock` (`1, 3, 5, 7`), so `.mdlus` checkpoints carry 6
    duplicate `*.activation.cap` buffer entries bit-identical to `*.convblock.1.cap`. `DLESyM@91ffcbe8`'s
    `training/dlwp/model/modules/blocks.py:344-422` places `activation` only in `self.convblock`. Every dropped or
    restored alias is verified bit-identical to its sibling `*.convblock.1.cap` buffer (fail closed otherwise).
    """
    import torch

    aligned = dict(src_sd)
    suffix = ".activation.cap"
    if target_sd is None:
        if drop_redundant_aliases:
            for k in list(aligned.keys()):
                if not k.endswith(suffix):
                    continue
                sibling = k[: -len(suffix)] + ".convblock.1.cap"
                if sibling not in aligned or not torch.equal(aligned[k].detach().cpu(), aligned[sibling].detach().cpu()):
                    raise ValidationError(
                        f"Refusing to drop non-alias DLESyM buffer {k!r} (sibling {sibling!r} missing or unequal)."
                    )
                aligned.pop(k)
        return aligned

    for k in list(aligned.keys()):
        if k in target_sd or not k.endswith(suffix):
            continue
        sibling = k[: -len(suffix)] + ".convblock.1.cap"
        if (
            sibling in aligned
            and sibling in target_sd
            and torch.equal(aligned[k].detach().cpu(), aligned[sibling].detach().cpu())
        ):
            aligned.pop(k)

    for k, target_val in target_sd.items():
        if k in aligned or not k.endswith(suffix):
            continue
        sibling = k[: -len(suffix)] + ".convblock.1.cap"
        if (
            sibling in aligned
            and sibling in target_sd
            and torch.equal(aligned[sibling].detach().cpu(), target_val.detach().cpu())
        ):
            aligned[k] = aligned[sibling].clone()

    return aligned


def export_mdlus_to_dlesym_ckpt(mdlus_path: str, out_ckpt_path: str) -> dict[str, Any]:
    """Save a released `.mdlus` atmosphere network state_dict in DLESyM's `scripts/train.py:115` `.ckpt` layout."""
    model = _load_module(mdlus_path, "cpu")
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    sd = _align_dlesym_capped_activation_buffers(sd, drop_redundant_aliases=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt_path)), mode=0o755, exist_ok=True)
    _atomic_torch_save(
        {
            "model_state_dict": sd,
            "epoch": 0,
            "val_error": float("inf"),
            "iteration": 0,
            "epochs_since_improved": 0,
        },
        out_ckpt_path,
    )
    return {"path": out_ckpt_path, "tensors": len(sd)}


# ----------------------------------------------------------------------------- login node


def _package_files(spec: Any, model: str) -> dict[str, str]:
    layout = _LAYOUTS[model]
    suffix = "/" + os.path.join(layout["version_dir"], layout["atmos"])
    checkpoint = str(spec.checkpoint)
    if not checkpoint.endswith(suffix):
        raise ConfigError(f"{model}: the registry checkpoint is not at <package>{suffix}.", field="model")
    package = checkpoint[: -len(suffix)]
    files = {
        "package_dir": package,
        "top_config": os.path.join(package, "config.yaml"),
        "version_config": os.path.join(package, layout["version_dir"], "config.yaml"),
        "ocean_module": os.path.join(package, layout["version_dir"], layout["ocean"]),
    }
    for key, path in files.items():
        if key != "package_dir" and (not os.path.isfile(path) or os.path.islink(path)):
            raise ConfigError(f"{model}: package file not found: {path}", field="model",
                              next_command=f"aimip fetch -m {model}")
    return files


def plan_extra(spec: Any, init_mode: str, opts: dict[str, Any]) -> dict[str, Any]:
    import yaml
    from ..registry import resolve_data_dir, resolve_playground_dir

    model = spec.name
    layout = _LAYOUTS[model]
    is_v0 = layout["wrapper"] == "v0"
    reg_in = opts.get("registry_inputs") or {}
    raw_data_dir = str(reg_in.get("data_dir") or "").strip() or None
    raw_pg_dir = str(reg_in.get("playground_dir") or "").strip() or None
    data_root = raw_data_dir or resolve_data_dir(None, playground_dir=resolve_playground_dir(raw_pg_dir))
    code_dir: str | None = None
    cfg_path: str | None = None
    if is_v0:
        probe_extra = {"data_root": data_root} if data_root else None
        code_dir = resolve_dlesym_code_dir(probe_extra, required=False)
        cfg_path = resolve_dlesym_atmos_config(probe_extra, code_dir=code_dir, required=False)
        if code_dir is None or cfg_path is None:
            raise ConfigError(
                f"{model} needs the authors' training code: run `aimip train parity {model} --fetch-reference` first",
                field="model",
                next_command=f"aimip train parity {model} --fetch-reference",
            )
    if not opts["smoke"]:
        raise ConfigError(
            f"{model}: training on real data is not available. The authors' trainer reads a prepared HEALPix store "
            "(regridded ERA5 with pre-computed coupled fields) that this package does not describe yet. "
            f"`aimip train smoke new {model}` tests the training path with self-generated data.", field="data")
    resources, schedule = opts["resources"], opts["schedule"]
    if int(resources["gpus_per_node"]) != 1 or int(resources["nodes"]) != 1:
        raise ConfigError(f"{model}: the trainer runs on one GPU of one node (--gpus 1).", field="gpus")
    if not str(opts["init"]["checkpoint_path"]).endswith(".mdlus"):
        raise ConfigError(f"{model}: --checkpoint must be a PhysicsNeMo module file (.mdlus).", field="checkpoint")

    files = _package_files(spec, model)
    with open(files["version_config"], encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    io = cfg["io"]
    if not is_v0 and schedule.get("amp"):
        raise ConfigError(f"{model}: mixed precision is not offered by this backend; drop --amp.", field="amp")
    listed = [str(v) for v in cfg["models"]["atmos_model_checkpoints"]]
    if not listed or listed[0] != os.path.basename(layout["atmos"]):
        raise ConfigError(f"{model}: the package configuration lists {listed[:1]} as its first atmosphere file, "
                          f"not {os.path.basename(layout['atmos'])}.", field="model")
    variables = [str(v) for v in io["atmos_variables"]]
    missing = [v for v in variables if v not in _LOSS_WEIGHTS]
    if missing or io.get("atmos_diagnostic_variables"):
        raise ConfigError(f"{model}: no published loss weight for {missing or io['atmos_diagnostic_variables']}.",
                          field="model")
    constants = [os.path.join(files["package_dir"], f"{name}.npy")
                 for name in ("hpx_lat", "hpx_lon", *io["atmos_constants"], *io["ocean_constants"])]
    for path in constants:
        if not os.path.isfile(path) or os.path.islink(path):
            raise ConfigError(f"{model}: package file not found: {path}", field="model",
                              next_command=f"aimip fetch -m {model}")

    if is_v0:
        assert cfg_path is not None
        rel_cfg = load_verified_dlesym_config(cfg_path)
        loss_weights = [float(w) for w in rel_cfg["trainer"]["criterion"]["weights"]]
        max_norm = float(rel_cfg["trainer"]["max_norm"])
        amp_mode = str(rel_cfg["trainer"]["amp_mode"])
        sched_cfg = rel_cfg["trainer"]["lr_scheduler"]
        authors_settings = {
            "lr": float(rel_cfg["learning_rate"]),
            "batch_size": int(rel_cfg["batch_size"]),
            "max_epochs": int(rel_cfg["trainer"]["max_epochs"]),
            "amp_mode": amp_mode,
            "max_norm": max_norm,
            "lr_schedule": (
                f"CosineAnnealingLR(T_max=max_epochs, eta_min={float(sched_cfg['eta_min']):g})"
            ),
        }
        return {
            "backend": "e2s-dlesym",
            "trainer_pin": DLESYM_V0_TRAINER_PIN,
            "component": "atmos",
            "package_dir": files["package_dir"],
            "data_root": data_root,
            "dlesym_code_dir": code_dir,
            "dlesym_config_path": cfg_path,
            "dlesym_config_sha256": DLESYM_ATMOS_CONFIG_SHA256,
            "version": layout["version"],
            "version_dir": layout["version_dir"],
            "wrapper": layout["wrapper"],
            "module_file": layout["atmos"],
            "ocean_file": layout["ocean"],
            "top_config_sha256": _sha256_file(files["top_config"]),
            "version_config_sha256": _sha256_file(files["version_config"]),
            "ocean_module_sha256": _sha256_file(files["ocean_module"]),
            "variables": variables,
            "coupling_variables": [str(v) for v in io["atmos_coupling_variables"]],
            "loss": {"type": "WeightedMSE", "weights": loss_weights},
            "optimizer": {"type": "Adam"},
            "lr_scheduler": {"type": "CosineAnnealingLR"},
            "amp_mode": amp_mode,
            "max_grad_norm": max_norm,
            "authors_settings": authors_settings,
            "plan_fields_not_used": ["n_forward_steps", "train_evaluation_samples",
                                     "log_train_every_n_batches"],
        }

    return {
        "backend": "e2s-dlesym",
        "trainer_pin": TRAINER_PIN,
        "component": "atmos",
        "package_dir": files["package_dir"],
        "version": layout["version"],
        "version_dir": layout["version_dir"],
        "wrapper": layout["wrapper"],
        "module_file": layout["atmos"],
        "ocean_file": layout["ocean"],
        "top_config_sha256": _sha256_file(files["top_config"]),
        "version_config_sha256": _sha256_file(files["version_config"]),
        "ocean_module_sha256": _sha256_file(files["ocean_module"]),
        "variables": variables,
        "coupling_variables": [str(v) for v in io["atmos_coupling_variables"]],
        "loss": {"type": "WeightedMSE", "weights": [_LOSS_WEIGHTS[v] for v in variables]},
        "optimizer": {"type": "Adam"},
        "max_grad_norm": MAX_GRAD_NORM,
        "authors_settings": {"lr": 1.0e-3, "batch_size": 32, "amp": "fp16",
                             "lr_schedule": "cosine to 4e-5 over the planned epochs"},
        "plan_fields_not_used": ["n_forward_steps", "num_data_workers", "train_evaluation_samples",
                                 "log_train_every_n_batches"],
    }


def trainer_argv(plan: dict[str, Any], segment: int) -> tuple[list[str], dict[str, str]]:
    from ..emu import emu_python
    from ..train_plan import CONFIG_FILE

    config = os.path.join(plan["run_dir"], CONFIG_FILE)
    return [emu_python(), "-I", "-B", "-m", "aimip.train_backends.dlesym", "--train", config], {}


# ----------------------------------------------------------------------------- data


def _version_config(extra: dict[str, Any]) -> dict[str, Any]:
    import yaml

    path = os.path.join(extra["package_dir"], extra["version_dir"], "config.yaml")
    if _sha256_file(path) != extra["version_config_sha256"]:
        raise ValidationError(f"The package configuration changed after the plan was written: {path}")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _data_variables(extra: dict[str, Any]) -> list[str]:
    names = list(extra["variables"])
    return names + [v for v in extra["coupling_variables"] if v not in names]


def _write_synthetic_v0_zarr(plan: dict[str, Any], out_dir: str | None = None) -> dict[str, Any]:
    """Write synthetic DLESyM v0 atmosphere + coupled SST data in the authors' `CoupledTimeSeriesDataModule` Zarr layout.

    Every variable name, scaling parameter, time step, grid dimension, and constant comes directly from the
    hash-verified released `models/dlwp/.hydra/config.yaml` and release package `.npy` constants.
    """
    import numpy as np
    import pandas as pd
    import xarray as xr

    extra = plan["backend_extra"]
    init, sch = plan["init"], plan["schedule"]
    if _sha256_file(init["checkpoint_path"]) != init["checkpoint_sha256"]:
        raise ValidationError("The initial module file changed after the plan was written.")

    code_dir = resolve_dlesym_code_dir(extra, required=False)
    cfg_path = resolve_dlesym_atmos_config(extra, code_dir=code_dir, required=True)
    assert cfg_path is not None
    rel_cfg = load_verified_dlesym_config(cfg_path)

    data_cfg = rel_cfg["data"]
    input_vars = [str(v) for v in data_cfg["input_variables"]]
    output_vars = [str(v) for v in (data_cfg.get("output_variables") or input_vars)]
    coupled_vars: list[str] = []
    for c in data_cfg["module"].get("couplings") or []:
        for v in (c.get("params") or {}).get("variables") or []:
            sv = str(v)
            if sv not in coupled_vars:
                coupled_vars.append(sv)
    channel_in = list(input_vars) + [v for v in coupled_vars if v not in input_vars]
    const_map = data_cfg["constants"]
    const_keys = [str(k) for k in const_map.keys()]
    const_names = [str(v) for v in const_map.values()]
    nside = int(data_cfg["nside"])
    scaling = data_cfg["scaling"]
    dt_hours = _parse_hours(data_cfg["data_time_step"])
    window_length = dlesym_window_length(rel_cfg)

    batch_size = int(sch["batch_size"])
    bpe = int(sch.get("batches_per_epoch") or 1)
    needed_train = bpe * batch_size + window_length - 1
    needed_valid = batch_size + window_length - 1
    n_train = max(int(plan["data"]["train"]["n_time"]), needed_train)
    n_valid = max(int(plan["data"]["valid"]["n_time"]), needed_valid)
    n_total = n_train + n_valid

    pkg_dir = str(extra["package_dir"])
    hpx_lat = np.asarray(np.load(os.path.join(pkg_dir, "hpx_lat.npy")), dtype=np.float32)
    hpx_lon = np.asarray(np.load(os.path.join(pkg_dir, "hpx_lon.npy")), dtype=np.float32)
    const_arrays = []
    for key, var_name in zip(const_keys, const_names):
        cand_key = os.path.join(pkg_dir, f"{key}.npy")
        cand_var = os.path.join(pkg_dir, f"{var_name}.npy")
        src_npy = cand_key if os.path.isfile(cand_key) else cand_var
        const_arrays.append(np.asarray(np.load(src_npy), dtype=np.float32))
    constants_arr = np.stack(const_arrays, axis=0)

    rng = np.random.default_rng(int(sch["seed"]))
    inputs_arr = np.empty((n_total, len(channel_in), 12, nside, nside), dtype=np.float32)
    for k, name in enumerate(channel_in):
        mean, std = float(scaling[name]["mean"]), float(scaling[name]["std"])
        noise = rng.standard_normal((n_total, 12, nside, nside), dtype=np.float32)
        inputs_arr[:, k] = (mean + 0.1 * std * noise).astype(np.float32)
    out_idx = [channel_in.index(v) for v in output_vars]
    targets_arr = inputs_arr[:, out_idx].copy()

    t0 = np.datetime64(_SYNTHETIC_START["train"], "ns")
    step_ns = np.timedelta64(dt_hours, "h").astype("timedelta64[ns]")
    times = t0 + np.arange(n_total, dtype=np.int64) * step_ns
    splits = {
        "train_date_start": pd.Timestamp(times[0]).isoformat(),
        "train_date_end": pd.Timestamp(times[n_train - 1]).isoformat(),
        "val_date_start": pd.Timestamp(times[n_train]).isoformat(),
        "val_date_end": pd.Timestamp(times[n_total - 1]).isoformat(),
        "test_date_start": pd.Timestamp(times[n_train]).isoformat(),
        "test_date_end": pd.Timestamp(times[n_total - 1]).isoformat(),
    }

    zarr_dir = os.path.abspath(out_dir) if out_dir else os.path.abspath(os.path.dirname(plan["data"]["train"]["path"]))
    os.makedirs(zarr_dir, mode=0o755, exist_ok=True)
    for which in ("train", "valid"):
        os.makedirs(os.path.join(zarr_dir, which), mode=0o755, exist_ok=True)
    dataset_name = ZARR_DATASET_NAME
    zarr_path = os.path.join(zarr_dir, f"{dataset_name}.zarr")

    ds = xr.Dataset(
        data_vars={
            "inputs": (("time", "channel_in", "face", "height", "width"), inputs_arr),
            "targets": (("time", "channel_out", "face", "height", "width"), targets_arr),
            "constants": (("channel_c", "face", "height", "width"), constants_arr),
        },
        coords={
            "time": times,
            "channel_in": np.asarray(channel_in, dtype=str),
            "channel_out": np.asarray(output_vars, dtype=str),
            "channel_c": np.asarray(const_names, dtype=str),
            "face": np.arange(12, dtype=np.int64),
            "height": np.arange(nside, dtype=np.int64),
            "width": np.arange(nside, dtype=np.int64),
            "lat": (("face", "height", "width"), hpx_lat),
            "lon": (("face", "height", "width"), hpx_lon),
        },
        attrs={"aimip_note": "Synthetic plumbing test data in DLESyM CoupledTimeSeriesDataModule Zarr layout."},
    )

    tmp_zarr = tempfile.mkdtemp(prefix=".smoke-zarr-", dir=zarr_dir)
    try:
        ds.to_zarr(tmp_zarr, mode="w")
        if os.path.exists(zarr_path):
            shutil.rmtree(zarr_path)
        os.replace(tmp_zarr, zarr_path)
    finally:
        if os.path.exists(tmp_zarr):
            shutil.rmtree(tmp_zarr, ignore_errors=True)

    return {
        "format": "dlesym-zarr-v0",
        "zarr_dir": zarr_dir,
        "dataset_name": dataset_name,
        "zarr_path": zarr_path,
        "splits": splits,
        "names": len(channel_in),
        "grid": [12, nside, nside],
        "step_hours": dt_hours,
        "window_length": window_length,
        "train_steps": n_train,
        "valid_steps": n_valid,
        "batch_size": batch_size,
        "dlesym_config_sha256": DLESYM_ATMOS_CONFIG_SHA256,
    }


def write_synthetic(plan: dict[str, Any], out_dir: str | None = None) -> dict[str, Any]:
    """Tier-1 smoke data on the model's HEALPix grid.

    For v0 (`dlesym-v0-isccp`, `dlesym-aimip`), writes the authors' `CoupledTimeSeriesDataModule` Zarr store;
    for v1.0, writes the NetCDF fallback layout. Plumbing only."""
    if plan["backend_extra"].get("wrapper") == "v0":
        return _write_synthetic_v0_zarr(plan, out_dir)
    import netCDF4
    import numpy as np

    extra = plan["backend_extra"]
    cfg = _version_config(extra)
    nside, scaling = int(cfg["data"]["nside"]), cfg["data"]["scaling"]
    names = _data_variables(extra)
    times = cfg["io"]["atmos_input_times"]
    step_hours = int(times[1]) - int(times[0])
    # One sample spans the network's input and target times (8 for v1.0, 20 for v0). Each split holds at least
    # one capped epoch of samples; the planned length is kept where it already does.
    init, sch = plan["init"], plan["schedule"]
    if _sha256_file(init["checkpoint_path"]) != init["checkpoint_sha256"]:
        raise ValidationError("The initial module file changed after the plan was written.")
    n_in, n_out = _sample_times(_load_module(init["checkpoint_path"], "cpu"))
    needed = n_in + n_out + int(sch["batches_per_epoch"] or 1) * int(sch["batch_size"]) - 1
    summary: dict[str, Any] = {"names": len(names), "grid": [12, nside, nside], "step_hours": step_hours,
                               "sample_times": n_in + n_out}
    for index, which in enumerate(("train", "valid")):
        part = plan["data"][which]
        target = os.path.join(out_dir, which) if out_dir else part["path"]
        n_time = max(int(part["n_time"]), needed)
        rng = np.random.default_rng(int(plan["schedule"]["seed"]) + index)
        os.makedirs(target, mode=0o755, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target, prefix=".smoke-", delete=False) as temp:
            tmp = temp.name
        try:
            with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
                ds.aimip_note = "Synthetic plumbing test data."
                for name, size in (("time", n_time), ("variable", len(names)), ("face", 12),
                                   ("height", nside), ("width", nside)):
                    ds.createDimension(name, size)
                tvar = ds.createVariable("time", "i8", ("time",))
                tvar.units, tvar.calendar = f"hours since {_SYNTHETIC_START[which]}", "proleptic_gregorian"
                tvar[:] = np.arange(n_time, dtype=np.int64) * step_hours
                vvar = ds.createVariable("variable", str, ("variable",))
                for k, name in enumerate(names):
                    vvar[k] = name
                fields = ds.createVariable("fields", "f4", ("time", "variable", "face", "height", "width"))
                for k, name in enumerate(names):
                    mean, std = float(scaling[name]["mean"]), float(scaling[name]["std"])
                    noise = rng.standard_normal((n_time, 12, nside, nside), dtype=np.float32)
                    fields[:, k] = (mean + 0.1 * std * noise).astype(np.float32)
            os.chmod(tmp, 0o644)
            os.replace(tmp, os.path.join(target, DATA_FILE))
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        summary[f"{which}_steps"] = n_time
    return summary


def _read_split(part: dict[str, Any], extra: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalised fields (T, V, F, H, W) in the order atmosphere variables, then coupling variables, and times."""
    import cftime
    import netCDF4
    import numpy as np

    path = os.path.join(part["path"], DATA_FILE)
    names, scaling = _data_variables(extra), cfg["data"]["scaling"]
    with netCDF4.Dataset(path, "r") as ds:
        stored = [str(v) for v in ds.variables["variable"][:]]
        if stored != names:
            raise ValidationError(f"{path}: variables {stored} differ from the model's {names}.")
        raw = np.ma.filled(ds.variables["fields"][:], np.nan).astype(np.float32)
        tvar = ds.variables["time"]
        dates = cftime.num2date(np.asarray(tvar[:]), units=tvar.units, calendar=tvar.calendar)
    if not np.isfinite(raw).all():
        raise ValidationError(f"{path}: non-finite values.")
    times = np.array([np.datetime64(f"{d.year:04d}-{d.month:02d}-{d.day:02d}T{d.hour:02d}:00") for d in dates])
    mean = np.asarray([scaling[n]["mean"] for n in names], dtype=np.float32)[None, :, None, None, None]
    std = np.asarray([scaling[n]["std"] for n in names], dtype=np.float32)[None, :, None, None, None]
    return {"fields": (raw - mean) / std, "times": times}


# ----------------------------------------------------------------------------- trainer rank


def _load_module(path: str, device: Any) -> Any:
    # physicsnemo creates its cache under ~/.cache even for a local checkpoint; in the container $HOME is the
    # read-only host path (Apptainer does not let the wrapper override HOME), so use the job's writable TMPDIR.
    if not os.environ.get("LOCAL_CACHE"):
        import tempfile

        os.environ["LOCAL_CACHE"] = os.path.join(tempfile.gettempdir(), "physicsnemo-cache")
    from physicsnemo import Module

    return Module.from_checkpoint(path).to(device)


def _sample_times(model: Any) -> tuple[int, int]:
    """Input and target times of one training sample: (presteps + 1) input blocks, then one output block."""
    return (int(model.presteps) + 1) * int(model.input_time_dim), int(model.output_time_dim)


def _constants(extra: dict[str, Any], names: list[str]) -> Any:
    import numpy as np

    # (face, constant, height, width), as the inference wrapper stacks them.
    return np.stack([np.load(os.path.join(extra["package_dir"], f"{name}.npy")) for name in names], axis=1)


class _GracefulStop(Exception):
    """Internal control-flow signal raised by `_AimipDLESyMTrainer` after saving a mid-epoch SIGTERM checkpoint."""


def _join_dlesym_checkpoint_threads(target_fn: Any) -> None:
    """Wait for any background `write_checkpoint` threads started by `Trainer.fit` to finish flushing."""
    for t in list(threading.enumerate()):
        if t is threading.current_thread():
            continue
        if getattr(t, "_target", None) is target_fn:
            t.join(timeout=120.0)


def _train_v0(run_dir: str, plan: dict[str, Any]) -> int:
    """Train `dlesym-v0-isccp` / `dlesym-aimip` atmosphere network directly via authors' `Trainer` subclass."""
    import math

    import numpy as np
    import torch

    from ..train_plan import EXPERIMENT_SUBDIR, STATE_DIR

    extra, sch, init = plan["backend_extra"], plan["schedule"], plan["init"]
    seed = int(sch["seed"])
    if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
        from ..train_parity import enable_torch_determinism

        enable_torch_determinism(
            seed=int(os.environ.get("AIMIP_PARITY_SEED", str(seed))),
            warn_only=(os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1"),
        )

    shims = install_dlesym_env_shims()

    os.umask(os.umask(0o077) | 0o022)
    exp_dir = os.path.join(run_dir, EXPERIMENT_SUBDIR)
    ck_dir = os.path.join(exp_dir, "training_checkpoints")
    os.makedirs(ck_dir, mode=0o755, exist_ok=True)
    ckpt, best_ckpt = os.path.join(ck_dir, "ckpt.tar"), os.path.join(ck_dir, "best_ckpt.tar")
    log_path = os.path.join(exp_dir, "out.log")
    smoke_init_path = os.path.join(run_dir, STATE_DIR, "smoke-initial.json")

    stop = {"requested": False}

    def on_term(_signum: int, _frame: Any) -> None:
        stop["requested"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    def log(line: str) -> None:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    if not torch.cuda.is_available():
        raise ConfigError("No GPU is visible in this job; the trainer does not fall back to the CPU.")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True  # Locked back to False by enable_torch_determinism in parity mode.
    torch.cuda.set_device(device)

    if _sha256_file(init["checkpoint_path"]) != init["checkpoint_sha256"]:
        raise ValidationError("The initial module file changed after the plan was written.")
    # Load released .mdlus weights BEFORE seeding so RNG consumption during instantiate(cfg.model)
    # and DataLoader(shuffle=True) is identical to the authors' scripts/train.py.
    ref_sd = {k: v.detach().cpu() for k, v in _load_module(init["checkpoint_path"], "cpu").state_dict().items()}

    code_dir = resolve_dlesym_code_dir(extra, required=True)
    assert code_dir is not None
    cfg_path = resolve_dlesym_atmos_config(extra, code_dir=code_dir, required=True)
    assert cfg_path is not None
    if _sha256_file(cfg_path) != DLESYM_ATMOS_CONFIG_SHA256:
        raise ValidationError(f"DLESyM released config SHA-256 mismatch at {cfg_path}.")

    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)

    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from training.dlwp.trainer.trainer import Trainer as AuthorsTrainer
    from training.dlwp.utils import write_checkpoint as authors_write_checkpoint

    zarr_meta_path = (os.environ.get("AIMIP_DLESYM_ZARR_META") or "").strip() or os.path.join(
        run_dir, STATE_DIR, "smoke-data.json"
    )
    if not os.path.isfile(zarr_meta_path):
        raise ConfigError(f"DLESyM v0 synthetic Zarr metadata not found: {zarr_meta_path}")
    with open(zarr_meta_path, encoding="utf-8") as fh:
        zarr_meta = json.load(fh)
    zarr_dir = str(zarr_meta["zarr_dir"])
    dataset_name = str(zarr_meta["dataset_name"])
    splits = dict(zarr_meta["splits"])

    # Load the hash-verified released models/dlwp/.hydra/config.yaml verbatim; apply the exact audited overrides.
    cfg = OmegaConf.load(cfg_path)
    raw_cfg_dict = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(raw_cfg_dict, dict)
    ours_overrides = build_dlesym_aimip_overrides(
        plan,
        raw_cfg=raw_cfg_dict,
        exp_dir=exp_dir,
        zarr_dir=zarr_dir,
        dataset_name=dataset_name,
        splits=splits,
    )
    total_max_epochs = int(sch["epochs"])
    segment_epochs = int(sch["segment_epochs"])
    for item in ours_overrides:
        key, _, raw_val = item.partition("=")
        val_str = raw_val.strip()
        if len(val_str) >= 2 and val_str[0] == "'" and val_str[-1] == "'":
            val: Any = val_str[1:-1]
        elif val_str in ("true", "false"):
            val = val_str == "true"
        elif key in ("seed", "num_workers", "batch_size", "trainer.max_epochs"):
            val = int(val_str)
        elif key == "learning_rate":
            val = float(val_str)
        else:
            val = val_str
        OmegaConf.update(cfg, key, val)

    # Seed identically to scripts/train.py:65-68.
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    # Instantiate authors' data module, model, criterion, optimizer, lr_scheduler identically to scripts/train.py:71-109.
    data_module = instantiate(cfg.data.module)
    input_channels = len(cfg.data.input_variables)
    output_channels = len(cfg.data.output_variables) if cfg.data.output_variables is not None else input_channels
    constants_arr = data_module.constants
    n_constants = 0 if constants_arr is None else len(constants_arr.keys())
    decoder_input_channels = int(cfg.data.get("add_insolation", 0))
    cfg.model["input_channels"] = input_channels
    cfg.model["output_channels"] = output_channels
    cfg.model["n_constants"] = n_constants
    cfg.model["decoder_input_channels"] = decoder_input_channels
    model = instantiate(cfg.model)
    model.batch_size = cfg.batch_size
    model.learning_rate = cfg.learning_rate

    criterion = instantiate(cfg.trainer.criterion)
    optimizer = instantiate(cfg.trainer.optimizer, params=model.parameters())
    lr_scheduler = instantiate(cfg.trainer.lr_scheduler, optimizer=optimizer) if cfg.trainer.lr_scheduler is not None else None

    ref_sd = _align_dlesym_capped_activation_buffers(ref_sd, target_sd=model.state_dict())
    model.load_state_dict(ref_sd, strict=True)
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]

    progress = {"epoch": 0, "num_batches_seen": 0, "current_epoch_num_batches_seen": 0}
    best = {"valid_loss": float("inf")}
    epochs_since_improved = 0
    cap_batches = int(sch.get("batches_per_epoch") or 0)
    every = int(sch.get("checkpoint_every_n_batches") or 0)

    class _AimipDLESyMTrainer(AuthorsTrainer):  # type: ignore[valid-type,misc]
        """Thin subclass of `AtmosSci-DLESM/DLESyM@91ffcbe8` `Trainer` adding only restart-by-rename,
        per-step `out.log` reporting, segment capping, and SIGTERM hooks; training math is inherited verbatim."""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._aimip_base_loader = self.dataloader_train
            self._aimip_epoch_target = len(self.dataloader_train)
            self._aimip_last_val_loss: float | None = None
            self._aimip_epoch_improved = False
            self._aimip_base_writer = self.writer
            self.writer = _ObserverWriter(self)

        def _aimip_payload(self) -> dict[str, Any]:
            return {
                "format": CKPT_FORMAT,
                "plan_digest": plan["digest"],
                **progress,
                "epochs_since_improved": int(epochs_since_improved),
                "optimization": self.optimizer.state_dict(),
                "scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
                "gscaler": self.gscaler.state_dict(),
                "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                "trainable_names": trainable_names,
                "best": dict(best),
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
            }

    class _EpochSliceLoader:
        """Skip already-completed batches on mid-epoch resume or cap batches_per_epoch in smoke."""

        def __init__(self, base_loader: Any, *, skip: int, cap: int) -> None:
            self._base = base_loader
            self._skip = max(0, int(skip))
            self._cap = int(cap) if cap > 0 else len(base_loader)

        def __len__(self) -> int:
            return max(0, min(len(self._base), self._cap) - self._skip)

        def __iter__(self):
            for idx, batch in enumerate(self._base):
                if idx >= self._cap:
                    break
                if idx < self._skip:
                    continue
                yield batch

    class _ObserverWriter:
        def __init__(self, owner: _AimipDLESyMTrainer) -> None:
            self._owner = owner

        def add_scalar(self, tag: str = "", scalar_value: Any = None, global_step: int = 0, **kw: Any) -> None:
            self._owner._aimip_base_writer.add_scalar(tag=tag, scalar_value=scalar_value, global_step=global_step, **kw)
            if tag == "loss":
                val = float(scalar_value.item() if hasattr(scalar_value, "item") else scalar_value)
                step_num = progress["num_batches_seen"] + 1
                if not math.isfinite(val):
                    log(f"Step {step_num}: loss={val}")
                    raise ExecutionError("Non-finite training loss; the last committed restart file is kept.")
                progress["num_batches_seen"] = step_num
                progress["current_epoch_num_batches_seen"] += 1
                log(f"Step {step_num}: loss={repr(val)}")
                last_of_epoch = progress["current_epoch_num_batches_seen"] >= self._owner._aimip_epoch_target
                if not last_of_epoch and (stop["requested"] or (every and step_num % every == 0)):
                    _atomic_torch_save(self._owner._aimip_payload(), ckpt)
                if stop["requested"] and not last_of_epoch:
                    log(f"Stopped on signal after update {step_num}; restart file written.")
                    raise _GracefulStop()
            elif tag == "val_loss":
                vloss = float(scalar_value.item() if hasattr(scalar_value, "item") else scalar_value)
                self._owner._aimip_last_val_loss = vloss
                improved = vloss < best["valid_loss"]
                self._owner._aimip_epoch_improved = improved
                if improved:
                    best["valid_loss"] = vloss
                log(
                    f"Epoch {progress['epoch'] + 1}: valid/weighted_mse: {repr(vloss)}"
                    + (" (best)" if improved else "")
                )

        def __getattr__(self, name: str) -> Any:
            return getattr(self._owner._aimip_base_writer, name)

    # Resolve only Trainer kwargs (skip lr_scheduler so its unused ${model.optimizer} interpolation is not dereferenced).
    trainer_cfg = {
        k: (
            OmegaConf.to_container(cfg.trainer[k], resolve=True)
            if OmegaConf.is_config(cfg.trainer[k])
            else cfg.trainer[k]
        )
        for k in cfg.trainer.keys()
        if k not in ("_target_", "_recursive_", "criterion", "optimizer", "lr_scheduler")
    }
    trainer = _AimipDLESyMTrainer(
        model=model,
        data_module=data_module,
        criterion=criterion,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        device=device,
        **trainer_cfg,
    )

    if os.path.isfile(ckpt):
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved.get("format") != CKPT_FORMAT or saved.get("plan_digest") != plan["digest"]:
            raise ExecutionError("The restart file belongs to another training plan.")
        trainer.model.load_state_dict(saved["model"], strict=True)
        trainer.optimizer.load_state_dict(saved["optimization"])
        for st in trainer.optimizer.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    st[k] = v.to(device=device)
        if trainer.lr_scheduler is not None and saved.get("scheduler") is not None:
            trainer.lr_scheduler.load_state_dict(saved["scheduler"])
        if saved.get("gscaler") is not None:
            trainer.gscaler.load_state_dict(saved["gscaler"])
        progress = {key: int(saved[key]) for key in progress}
        best = {"valid_loss": float(saved["best"]["valid_loss"])}
        epochs_since_improved = int(saved.get("epochs_since_improved", 0))
        torch.set_rng_state(saved["rng"]["torch"])
        if len(saved["rng"]["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        log(f"Resumed at update {progress['num_batches_seen']} (epoch {progress['epoch']}).")
    else:
        trainable, checked = {}, 0
        for name, value in trainer.model.named_parameters():
            if name not in ref_sd or not torch.equal(value.detach().cpu(), ref_sd[name]):
                raise ExecutionError(f"Initial parameter differs from the checkpoint: {name}")
            checked += 1
            if value.requires_grad:
                trainable[name] = _digest(value)
        if not trainable or not checked:
            raise ExecutionError("No trainable parameters or checkpoint weights verified at initialization.")
        from ..train_parity import read_torch_determinism_flags

        _write_json(
            smoke_init_path,
            {
                "trainable": trainable,
                "frozen": {},
                "base_parameters_checked": checked,
                "determinism_flags": read_torch_determinism_flags(),
                "environment_shims": list(shims),
                "dlesym_config_path": cfg_path,
                "dlesym_config_sha256": DLESYM_ATMOS_CONFIG_SHA256,
            },
        )
        log(
            f"Initialised {plan['model']} via authors' DLESyM Trainer: {len(trainable)} trainable tensors, "
            f"{len(trainer._aimip_base_loader)} train batches/epoch, amp_mode={cfg.trainer.amp_mode}, "
            f"max_norm={cfg.trainer.max_norm}."
        )
    del ref_sd

    in_segment = 0
    while progress["epoch"] < total_max_epochs and in_segment < segment_epochs:
        skip = int(progress["current_epoch_num_batches_seen"])
        base_len = len(trainer._aimip_base_loader)
        trainer._aimip_epoch_target = min(base_len, cap_batches) if cap_batches > 0 else base_len
        if skip > 0 or (cap_batches > 0 and cap_batches < base_len):
            trainer.dataloader_train = _EpochSliceLoader(trainer._aimip_base_loader, skip=skip, cap=cap_batches)
        else:
            trainer.dataloader_train = trainer._aimip_base_loader

        trainer._aimip_epoch_improved = False
        trainer.max_epochs = progress["epoch"] + 1
        try:
            AuthorsTrainer.fit(
                trainer,
                epoch=progress["epoch"],
                validation_error=best["valid_loss"],
                iteration=progress["num_batches_seen"],
                epochs_since_improved=epochs_since_improved,
            )
        except _GracefulStop:
            _join_dlesym_checkpoint_threads(authors_write_checkpoint)
            return 0

        _join_dlesym_checkpoint_threads(authors_write_checkpoint)
        progress["epoch"] += 1
        progress["current_epoch_num_batches_seen"] = 0
        if trainer._aimip_epoch_improved:
            epochs_since_improved = 0
        else:
            epochs_since_improved += 1
        in_segment += 1

        state = trainer._aimip_payload()
        _atomic_torch_save(state, ckpt)
        if trainer._aimip_epoch_improved:
            _atomic_torch_save(state, best_ckpt)
        if stop["requested"]:
            log("Stopped on signal at the end of the epoch.")
            break

    return 0


def _train(config_path: str) -> int:
    import math

    import numpy as np
    import torch
    from ..train_plan import EXPERIMENT_SUBDIR, STATE_DIR, load_plan

    run_dir = os.path.dirname(os.path.abspath(config_path))
    plan = load_plan(run_dir)
    if plan.get("backend") != "e2s-dlesym" or plan["model"] not in SUPPORTED:
        raise ConfigError(f"{run_dir} is not a DLESyM training directory.")
    extra, sch = plan["backend_extra"], plan["schedule"]
    if extra.get("wrapper") == "v0":
        return _train_v0(run_dir, plan)

    from physicsnemo.metrics.climate.healpix_loss import WeightedMSE
    from physicsnemo.utils.insolation import insolation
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

    if not torch.cuda.is_available():
        raise ConfigError("No GPU is visible in this job; the trainer does not fall back to the CPU.")
    device = torch.device("cuda:0")
    cfg = _version_config(extra)
    seed = int(sch["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2**32 - 1))

    init = plan["init"]
    if _sha256_file(init["checkpoint_path"]) != init["checkpoint_sha256"]:
        raise ValidationError("The initial module file changed after the plan was written.")
    model = _load_module(init["checkpoint_path"], device)
    n_in, n_out = _sample_times(model)
    channels, steps, presteps = int(model.input_channels), int(model.integration_steps), int(model.presteps)
    window = n_in + n_out
    n_coupled = int(model.coupled_channels)
    names = _data_variables(extra)
    if channels != len(extra["variables"]) or n_coupled != len(names) - channels:
        raise ExecutionError("The module's channel counts differ from the package configuration.")

    hpx_lat = np.load(os.path.join(extra["package_dir"], "hpx_lat.npy"))
    hpx_lon = np.load(os.path.join(extra["package_dir"], "hpx_lon.npy"))
    constants = torch.as_tensor(_constants(extra, list(cfg["io"]["atmos_constants"])), dtype=torch.float32).to(device)
    data = {}
    for label in ("train", "valid"):
        split = _read_split(plan["data"][label], extra, cfg)
        count = len(split["times"]) - window + 1
        if count < 1:
            raise ConfigError(f"The {label} split has {len(split['times'])} times; one sample needs {window}.")
        sol = insolation(split["times"], hpx_lat, hpx_lon)  # (time, face, height, width)
        data[label] = {"fields": torch.as_tensor(split["fields"]).to(device),
                       "sol": torch.as_tensor(np.asarray(sol), dtype=torch.float32).to(device), "samples": count}

    def sample(label: str, starts: Any) -> tuple[list[Any], Any]:
        """Model inputs `[state, insolation, constants, coupling]` and the target for sample starts `starts`."""
        fields, sol = data[label]["fields"], data[label]["sol"]
        state, target, light, coupled = [], [], [], []
        for start in starts.tolist():
            state.append(fields[start: start + n_in, :channels].permute(2, 0, 1, 3, 4))
            target.append(fields[start + n_in: start + window, :channels].permute(2, 0, 1, 3, 4))
            light.append(sol[start: start + window].permute(1, 0, 2, 3).unsqueeze(2))
            coupled.append(fields[start + n_in - 1, channels:])
        # coupling: (integration entries, batch, variable, face, height, width), constant over the sample
        coupling = torch.stack(coupled).unsqueeze(0).expand(presteps + steps, -1, -1, -1, -1, -1)
        return [torch.stack(state), torch.stack(light), constants, coupling], torch.stack(target)

    criterion = WeightedMSE(weights=list(extra["loss"]["weights"]))
    criterion.loss_weights = criterion.loss_weights.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(sch["lr"]))
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    progress = {"epoch": 0, "num_batches_seen": 0, "current_epoch_num_batches_seen": 0}
    best = {"valid_loss": float("inf")}
    batch = int(sch["batch_size"])
    per_epoch = math.ceil(data["train"]["samples"] / batch)
    cap = int(sch["batches_per_epoch"] or 0)
    if cap > per_epoch:
        raise ConfigError(f"batches per epoch ({cap}) exceeds what the training split gives ({per_epoch}).")
    per_epoch = cap or per_epoch

    if os.path.isfile(ckpt):
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved.get("format") != CKPT_FORMAT or saved.get("plan_digest") != plan["digest"]:
            raise ExecutionError("The restart file belongs to another training plan.")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimization"])
        progress = {key: int(saved[key]) for key in progress}
        best = {"valid_loss": float(saved["best"]["valid_loss"])}
        torch.set_rng_state(saved["rng"]["torch"])
        if len(saved["rng"]["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
        log(f"Resumed at update {progress['num_batches_seen']} (epoch {progress['epoch']}).")
    else:
        reference = dict(_load_module(init["checkpoint_path"], "cpu").named_parameters())
        trainable, checked = {}, 0
        for name, value in model.named_parameters():
            if name not in reference or not torch.equal(value.detach().cpu(), reference[name].detach()):
                raise ExecutionError(f"Initial parameter differs from the checkpoint: {name}")
            checked += 1
            if value.requires_grad:
                trainable[name] = _digest(value)
        del reference
        if not trainable or not checked:
            raise ExecutionError("No trainable parameters or checkpoint weights verified at initialization.")
        _write_json(os.path.join(run_dir, STATE_DIR, "smoke-initial.json"),
                    {"trainable": trainable, "frozen": {}, "base_parameters_checked": checked})
        log(f"Initialised {plan['model']} atmosphere network: {len(trainable)} trainable tensors, "
            f"{data['train']['samples']} training samples, {data['valid']['samples']} validation samples; "
            f"sample = {n_in} input times + {n_out} target times.")

    def payload() -> dict[str, Any]:
        return {
            "format": CKPT_FORMAT, "plan_digest": plan["digest"], **progress,
            "optimization": optimizer.state_dict(),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "trainable_names": trainable_names, "best": dict(best),
            "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
        }

    every = int(sch.get("checkpoint_every_n_batches") or 0)
    max_epochs, in_segment = int(sch["epochs"]), 0
    while progress["epoch"] < max_epochs and in_segment < int(sch["segment_epochs"]):
        generator = torch.Generator().manual_seed(seed * 1_000_003 + progress["epoch"])
        order = torch.randperm(data["train"]["samples"], generator=generator)[: per_epoch * batch]
        done = progress["current_epoch_num_batches_seen"]
        model.train()
        for number, starts in enumerate(order.split(batch)):
            if number < done:
                continue
            inputs, target = sample("train", starts)
            model.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), target)
            value = float(loss.item())
            if not math.isfinite(value):
                log(f"Step {progress['num_batches_seen'] + 1}: loss={value}")
                raise ExecutionError("Non-finite training loss; the last committed restart file is kept.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(extra["max_grad_norm"]))
            optimizer.step()
            progress["num_batches_seen"] += 1
            progress["current_epoch_num_batches_seen"] += 1
            log(f"Step {progress['num_batches_seen']}: loss={value:.8g}")
            last_of_epoch = progress["current_epoch_num_batches_seen"] >= per_epoch
            if not last_of_epoch and (stop["requested"] or (every and progress["num_batches_seen"] % every == 0)):
                _atomic_torch_save(payload(), ckpt)
            if stop["requested"] and not last_of_epoch:
                log(f"Stopped on signal after update {progress['num_batches_seen']}; restart file written.")
                return 0

        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for starts in torch.arange(data["valid"]["samples"]).split(batch):
                inputs, target = sample("valid", starts)
                total += float(criterion(model(inputs), target).item()) * len(starts)
                count += len(starts)
        valid_loss = total / count
        progress["epoch"] += 1
        progress["current_epoch_num_batches_seen"] = 0
        in_segment += 1
        improved = valid_loss < best["valid_loss"]
        if improved:
            best = {"valid_loss": valid_loss}
        state = payload()
        _atomic_torch_save(state, ckpt)
        if improved:
            _atomic_torch_save(state, best_ckpt)
        log(f"Epoch {progress['epoch']}: valid/weighted_mse: {valid_loss:.8g}" + (" (best)" if improved else ""))
        if stop["requested"]:
            log("Stopped on signal at the end of the epoch.")
            break
    return 0


# ----------------------------------------------------------------------------- restart file, export, S4


def fingerprint(ckpt_path: str) -> dict[str, str]:
    """SHA-256 of the trainable tensors of a restart file (`ckpt.tar` or its exported copy), by parameter name."""
    payload, _ = _load_once(ckpt_path)
    if not isinstance(payload, dict) or payload.get("format") != CKPT_FORMAT:
        raise ValidationError(f"Not a DLESyM restart file: {ckpt_path}")
    return {name: _digest(payload["model"][name]) for name in payload["trainable_names"]}


def export_native(plan: dict[str, Any], ckpt_path: str, out_dir: str) -> dict[str, Any]:
    """Write the trained atmosphere network as a PhysicsNeMo module file (`.mdlus`), the format inference loads."""
    payload, source_sha = _load_once(ckpt_path)
    if not isinstance(payload, dict) or payload.get("format") != CKPT_FORMAT:
        raise ValidationError(f"Not a DLESyM restart file: {ckpt_path}")
    model = _load_module(plan["init"]["checkpoint_path"], "cpu")
    export_sd = _align_dlesym_capped_activation_buffers(payload["model"], target_sd=model.state_dict())
    model.load_state_dict(export_sd, strict=True)
    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    name = os.path.basename(plan["backend_extra"]["module_file"])
    target = os.path.join(out_dir, name)
    with tempfile.TemporaryDirectory(dir=out_dir) as staging:
        staged = os.path.join(staging, name)
        _save_module(model, staged)
        os.replace(staged, target)
    return {"primary": name, "source_sha256": source_sha, "files": {name: _sha256_file(target)},
            "use": "Replace the atmosphere module file of a copy of the model package with this file."}


def _save_module(model: Any, target: str) -> None:
    """`Module.save` on a machine without a git executable.

    PhysicsNeMo's `Module.save` asks GitPython for the commit of an enclosing repository on every call
    (`core/module.py` -> `core/version_check.get_physicsnemo_pkg_info`), and GitPython refuses to import where no
    git executable is on PATH, as on compute nodes. `GIT_PYTHON_REFRESH=quiet` is GitPython's own setting for that
    case. The file written is the same: the commit is stored only by `save(verbose=True)`. Loading a module file,
    which is all a forecast does, never takes this path."""
    key = "GIT_PYTHON_REFRESH"
    previous = os.environ.get(key)
    if previous is None:
        os.environ[key] = "quiet"
    try:
        model.save(target)
    finally:
        if previous is None:
            os.environ.pop(key, None)


def _copy(src: str, dst: str, expected_sha256: str | None = None) -> None:
    import shutil

    os.makedirs(os.path.dirname(dst), mode=0o755, exist_ok=True)
    shutil.copyfile(src, dst)
    if expected_sha256 and _sha256_file(dst) != expected_sha256:
        raise ValidationError(f"A package file changed after the plan was written: {src}")


def smoke_forecast(plan: dict[str, Any], ckpt_path: str, steps: int) -> dict[str, Any]:
    """Coupled forecast of `steps` model steps with the trained atmosphere network and the released ocean network.

    A copy of the model package is written into the run directory with the trained module file in place of the
    released one. earth2studio's `load_model` and iterator run on it, on the native HEALPix grid (`DLESyM` for v1,
    `DLESyMv0_ISCCP_ERA5` for v0): the loader and forward code of `aimip run`, without the latitude-longitude
    regridding wrapper. The initial state is synthetic (the release's own means and standard deviations). For v0
    the state carries outgoing longwave radiation directly (`use_ttr=False`), so the conversion from ERA5 net
    thermal radiation is not exercised, and neither is the prescribed sea-surface temperature of `dlesym-aimip`."""
    with tempfile.TemporaryDirectory(prefix="smoke-package-", dir=plan["run_dir"]) as package:
        return _forecast_from_package(plan, ckpt_path, steps, package)


def _forecast_from_package(plan: dict[str, Any], ckpt_path: str, steps: int, package: str) -> dict[str, Any]:
    from collections import OrderedDict

    import numpy as np
    import torch
    from earth2studio.models.auto import Package

    from ..emu_job import _healpix_pad_backend

    extra = plan["backend_extra"]
    cfg = _version_config(extra)
    source, version_dir = extra["package_dir"], extra["version_dir"]
    _copy(os.path.join(source, "config.yaml"), os.path.join(package, "config.yaml"), extra["top_config_sha256"])
    _copy(os.path.join(source, version_dir, "config.yaml"), os.path.join(package, version_dir, "config.yaml"),
          extra["version_config_sha256"])
    _copy(os.path.join(source, version_dir, extra["ocean_file"]),
          os.path.join(package, version_dir, extra["ocean_file"]), extra["ocean_module_sha256"])
    for name in dict.fromkeys(("hpx_lat", "hpx_lon", *cfg["io"]["atmos_constants"], *cfg["io"]["ocean_constants"])):
        _copy(os.path.join(source, f"{name}.npy"), os.path.join(package, f"{name}.npy"))
    exported = export_native(plan, ckpt_path, os.path.dirname(os.path.join(package, version_dir, extra["module_file"])))
    result: dict[str, Any] = {"steps": int(steps), "ok": False, "all_finite": False, "variables_checked": 0,
                              "executed_checkpoint_sha256": exported["source_sha256"],
                              "native_module_sha256": exported["files"][exported["primary"]]}

    result["healpix_padding"] = _healpix_pad_backend()
    device = torch.device("cuda:0")
    if extra.get("wrapper", "v1") == "v0":
        from earth2studio.models.px.dlesym_v0_isccp_era5 import DLESyMv0_ISCCP_ERA5

        model = DLESyMv0_ISCCP_ERA5.load_model(Package(package, cache=False), use_ttr=False)
    else:
        from earth2studio.models.px.dlesym import DLESyM

        model = DLESyM.load_model(Package(package, cache=False), version=extra["version"])
    model = model.to(device)
    coords = model.input_coords()
    n_lead, n_var, nside = len(coords["lead_time"]), len(coords["variable"]), int(model.nside)
    generator = torch.Generator().manual_seed(int(plan["schedule"]["seed"]))
    noise = torch.randn((1, 1, n_lead, n_var, 12, nside, nside), generator=generator)
    x = (model.center.cpu() + 0.1 * model.scale.cpu() * noise)[0].to(device=device, dtype=torch.float32)
    start = OrderedDict(
        [("time", np.array([np.datetime64(_SYNTHETIC_START["train"])])), ("lead_time", coords["lead_time"]),
         ("variable", coords["variable"]), ("face", coords["face"]), ("height", coords["height"]),
         ("width", coords["width"])])
    with torch.no_grad():
        iterator = model.create_iterator(x, start)
        next(iterator)  # the initial state
        result.update(_check_forecast_outputs(model, iterator, steps))
    return result


def _check_forecast_outputs(model, iterator, steps: int) -> dict[str, Any]:
    """Check both realms at every predicted lead each realm actually writes."""
    import torch

    names = set()
    finite = steps > 0
    for _ in range(steps):
        y, coords = next(iterator)
        for extract in (model.retrieve_valid_atmos_outputs, model.retrieve_valid_ocean_outputs):
            field, selected = extract(y, coords)
            valid = field.numel() > 0 and len(selected["variable"]) > 0 and bool(torch.isfinite(field).all())
            finite = finite and valid
            names.update(str(v) for v in selected["variable"])
    return {"variables_checked": len(names), "all_finite": finite, "ok": finite}


def main(argv: list[str]) -> int:
    import json

    from ..train_plan import load_plan

    if len(argv) == 2 and argv[0] == "--train":
        return _train(argv[1])
    if len(argv) == 3 and argv[0] == "--make-init-ckpt":
        print(json.dumps(export_mdlus_to_dlesym_ckpt(argv[1], argv[2]), indent=2, sort_keys=True))
        return 0
    if len(argv) == 4 and argv[0] == "--export-native":
        print(json.dumps(export_native(load_plan(argv[1]), argv[2], argv[3]), indent=2, sort_keys=True))
        return 0
    if len(argv) == 4 and argv[0] == "--smoke-forecast":
        result = smoke_forecast(load_plan(argv[1]), argv[2], int(argv[3]))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else 1
    print("usage: python -m aimip.train_backends.dlesym --train <run>/train-config.yaml\n"
          "       python -m aimip.train_backends.dlesym --export-native <run> <ckpt.tar> <out-dir>\n"
          "       python -m aimip.train_backends.dlesym --smoke-forecast <run> <ckpt.tar> <steps>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    from ..train_exec import _ensure_writable_home

    _ensure_writable_home()
    try:
        sys.exit(main(sys.argv[1:]))
    except (ConfigError, ExecutionError, ValidationError) as exc:
        print(f"aimip DLESyM trainer: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
