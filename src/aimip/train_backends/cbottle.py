"""Training backend for cBottle-3d (`cbottle-3d`, NVIDIA conditional atmospheric generator).

Torch-free at module import time: all torch / numpy / xarray / cbottle / earth2studio imports
stay inside job hooks (`write_synthetic`, `fingerprint`, `smoke_forecast`, and `--train`).

Runs in the existing isolated `venv-emu` (`torch==2.14.0+cu130`, `earth2grid@11dcf1b0`,
`earth2studio@8fa7acb2`, `NVlabs/cBottle@f0f51998` installed `--no-deps`, `aimip` installed
`--no-deps`). Smoke-trains the low-noise expert (`training-state-009856000.checkpoint`,
bounded `sigma in [0.02, 10.0]` via `cbottle.loss.EDMLoss(distribution="log_uniform")`) with
raw `torch.optim.Adam` weights (smoke scope — distinct from upstream `cbottle/training/loop.py`
full-range LR rampup and EMA) in the upstream one-tick integration shape (HPX level 6, 45
channels, batch size >= 2 on 1 GPU) and reloads the trained expert alongside the two published
high-noise experts (`000512000`, `002048000`) through `MixtureOfExpertsDenoiser.from_pretrained`
+ `earth2studio.data.CBottle3D` for S4 verification of all 10 expected output fields.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import socket
import sys
import tempfile
import traceback
import types
import zipfile
from collections.abc import Iterator
from typing import Any

from ..cbottle import (
    CBOTTLE_CKPT_512K_REL_PATH,
    CBOTTLE_CKPT_2048K_REL_PATH,
    CBOTTLE_CKPT_9856K_REL_PATH,
    CBOTTLE_CODE_COMMIT,
    CBOTTLE_CODE_REPO,
    CBOTTLE_DEFAULT_CADENCE,
    CBOTTLE_EXPERT_STEPS,
    CBOTTLE_OUTPUT_VARS,
    CBOTTLE_REQUIRED_ZIP_MEMBERS,
    CBOTTLE_SIGMA_THRESHOLDS,
    CBOTTLE_SST_REL_PATH,
    cbottle_sample_timestamps,
    verified_cbottle_pretrained_loader,
)
from ..errors import ConfigError, ExecutionError, ValidationError
from ..train_plan import EXPERIMENT_SUBDIR, load_plan, sha256_file
from ..validators import validate_safe_path

TRAINER_PIN = f"{CBOTTLE_CODE_REPO}@{CBOTTLE_CODE_COMMIT}"
CBOTTLE_TRAIN_COARSE_SHA256 = "ef07fc4394a06ea6e415ffe27ff19ec8947bd1a5c4ab3277bf9bbb39b07503c3"
TRAINED_EXPERT_STEP = "009856000"
MIN_EFFECTIVE_BATCH_SIZE = 2
SMOKE_FORECAST_START_ISO = "2000-01-01T00:00:00"
CBOTTLE_LOW_NOISE_SIGMA_MIN = 0.02
CBOTTLE_LOW_NOISE_SIGMA_MAX = float(CBOTTLE_SIGMA_THRESHOLDS[-1])

SUPPORTED: dict[str, dict[str, Any]] = {
    "cbottle-3d": {
        "init_modes": ["checkpoint", "scratch"],
        "lora": False,
        "venv": "venv-emu",
        "trainer_pin": TRAINER_PIN,
        "network": "EDMPrecond(SongUNetHPX64, HPX-6, 45 ch, 3-expert MoE)",
        "loss": "cbottle.loss.EDMLoss (bounded log_uniform [0.02, 10.0] via pinned scripts/train_coarse.py:TrainingLoop)",
        "optimizer": "Adam (pinned scripts/train_coarse.py:TrainingLoop lr=1e-4, rampup, nan_to_num, EMA)",
    },
}

_ENV_OVERRIDES: dict[str, str] = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "GIT_PYTHON_REFRESH": "quiet",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "MPLBACKEND": "Agg",
    "TF_CPP_MIN_LOG_LEVEL": "3",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

# Exact default TrainingLoop field values from NVlabs/cBottle@f0f51998
# scripts/train_coarse.py:66-124,706-720 + src/cbottle/config/training/loop.py:20-38.
CBOTTLE_TRAIN_COARSE_DEFAULTS: dict[str, Any] = {
    "run_dir": ".",
    "seed": 0,
    "batch_size": 64,
    "batch_gpu": 2,
    "ema_halflife_kimg": 500,
    "ema_rampup_ratio": 0.05,
    "lr": 0.0001,
    "lr_min": 1e-6,
    "lr_rampup_img": 10_000,
    "lr_flat_imgs": 1_000_000_000,
    "lr_decay_imgs": 0,
    "loss_scaling": 1.0,
    "gradient_clip_max_norm": None,
    "total_ticks": 100_000,
    "steps_per_tick": 500,
    "snapshot_ticks": 5,
    "state_dump_ticks": 5,
    "cudnn_benchmark": True,
    "bf16": False,
    "compile": False,
    "regression": False,
    "p_mean": -1.2,
    "p_std": 1.2,
    "sigma_min": 0.02,
    "sigma_max": 80.0,
    "noise_distribution": "log_normal",
    "with_era5": False,
    "use_labels": False,
    "dataloader_num_workers": 1,
    "label_dropout": 0.0,
    "monthly_sst_input": False,
    "ibtracs_input": False,
    "ibtracs_loss_weight": 0.1,
    "variables": "default",
    "aimip_train_test_split": False,
    "time_length": 1,
    "time_step": 1,
    "channels_last": False,
    "network": {
        "model_channels": 128,
        "include_legacy_calendar_bug": False,
    },
}


def build_cbottle_loop_config(
    plan: dict[str, Any],
    *,
    exp_dir: str,
    total_ticks: int,
    steps_per_tick: int,
    snapshot_ticks: int = 999_999,
) -> dict[str, Any]:
    """Build a `scripts/train_coarse.py:TrainingLoop` config dict using ONLY user/schedule keys + specialist bounds.

    Preserves verbatim from `scripts/train_coarse.py` / `cbottle/config/training/loop.py`:
    `lr` (1e-4), `lr_min` (1e-6), `lr_rampup_img` (10_000), `lr_flat_imgs` (1e9), `lr_decay_imgs` (0),
    `bf16` (False), `loss_scaling` (1.0), `gradient_clip_max_norm` (None), `ema_halflife_kimg` (500),
    `ema_rampup_ratio` (0.05), `p_mean` (-1.2), `p_std` (1.2), `sigma_min` (0.02), and `ibtracs_loss_weight` (0.1).
    """
    extra = plan["backend_extra"]
    sch = plan["schedule"]
    summary = extra.get("model_config_summary") or {}
    eff_batch = max(MIN_EFFECTIVE_BATCH_SIZE, int(extra.get("effective_batch_size", sch.get("batch_size", 1))))

    cfg = copy.deepcopy(CBOTTLE_TRAIN_COARSE_DEFAULTS)
    cfg["run_dir"] = str(exp_dir)
    cfg["seed"] = int(sch["seed"])
    cfg["batch_size"] = eff_batch
    cfg["batch_gpu"] = eff_batch
    cfg["total_ticks"] = int(total_ticks)
    cfg["steps_per_tick"] = int(steps_per_tick)
    cfg["state_dump_ticks"] = 1
    cfg["snapshot_ticks"] = int(snapshot_ticks)
    cfg["dataloader_num_workers"] = 0
    cfg["use_labels"] = int(summary.get("label_dim", 0)) > 0
    cfg["monthly_sst_input"] = int(summary.get("condition_channels", 0)) > 0
    cfg["ibtracs_input"] = bool(summary.get("enable_classifier", False))
    cfg["network"]["model_channels"] = int(summary.get("model_channels", 128))
    cfg["network"]["include_legacy_calendar_bug"] = bool(summary.get("calendar_include_legacy_bug", False))
    # Bounded log_uniform sampler inside the low-noise specialist interval [0.02, 10.0].
    cfg["noise_distribution"] = "log_uniform"
    cfg["sigma_min"] = float(CBOTTLE_LOW_NOISE_SIGMA_MIN)
    cfg["sigma_max"] = float(CBOTTLE_LOW_NOISE_SIGMA_MAX)
    return cfg


def build_cbottle_train_coarse_cli_args(
    loop_cfg: dict[str, Any],
    *,
    name: str,
    output_dir: str,
) -> list[str]:
    """Render `NVlabs/cBottle/scripts/train_coarse.py` CLI args (`convert_underscore_to_hyphen=False`)."""
    args = [
        f"--name={name}",
        f"--output_dir={output_dir}",
        f"--loop.seed={int(loop_cfg['seed'])}",
        f"--loop.batch_size={int(loop_cfg['batch_size'])}",
        f"--loop.batch_gpu={int(loop_cfg['batch_gpu'])}",
        f"--loop.total_ticks={int(loop_cfg['total_ticks'])}",
        f"--loop.steps_per_tick={int(loop_cfg['steps_per_tick'])}",
        f"--loop.state_dump_ticks={int(loop_cfg['state_dump_ticks'])}",
        f"--loop.snapshot_ticks={int(loop_cfg['snapshot_ticks'])}",
        f"--loop.dataloader_num_workers={int(loop_cfg['dataloader_num_workers'])}",
        f"--loop.noise_distribution={loop_cfg['noise_distribution']}",
        f"--loop.sigma_min={loop_cfg['sigma_min']}",
        f"--loop.sigma_max={loop_cfg['sigma_max']}",
    ]
    if loop_cfg.get("use_labels"):
        args.append("--loop.use_labels")
    if loop_cfg.get("monthly_sst_input"):
        args.append("--loop.monthly_sst_input")
    if loop_cfg.get("ibtracs_input"):
        args.append("--loop.ibtracs_input")
    net_cfg = loop_cfg.get("network") or {}
    if int(net_cfg.get("model_channels", 128)) != 128:
        args.append(f"--loop.network.model_channels={int(net_cfg['model_channels'])}")
    if bool(net_cfg.get("include_legacy_calendar_bug", False)):
        args.append("--loop.network.include_legacy_calendar_bug")
    return args


def _install_cbottle_optional_deps_shim() -> list[str]:
    """Install a no-op `torch.utils.tensorboard.SummaryWriter` stub ONLY if `tensorboard` is absent."""
    installed: list[str] = []
    try:
        import torch.utils.tensorboard  # noqa: F401
    except ImportError:
        import torch.utils

        tb_mod = types.ModuleType("torch.utils.tensorboard")

        class SummaryWriter:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def add_scalar(self, *args: Any, **kwargs: Any) -> None:
                pass

            def add_figure(self, *args: Any, **kwargs: Any) -> None:
                pass

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        tb_mod.SummaryWriter = SummaryWriter  # type: ignore[attr-defined]
        sys.modules["torch.utils.tensorboard"] = tb_mod
        setattr(torch.utils, "tensorboard", tb_mod)
        installed.append("torch.utils.tensorboard")
    return installed


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


_CBOTTLE_STATE_RE = re.compile(r"^training-state-(\d+)\.checkpoint$")


def _list_cbottle_checkpoints_since(exp_dir: str, min_nimg: int) -> list[tuple[int, str]]:
    """Return ascending `(cur_nimg, path)` native cBottle checkpoints in *exp_dir* with `cur_nimg > min_nimg`."""
    if not os.path.isdir(exp_dir):
        return []
    found: list[tuple[int, str]] = []
    for fn in os.listdir(exp_dir):
        m = _CBOTTLE_STATE_RE.match(fn)
        if not m:
            continue
        fp = os.path.join(exp_dir, fn)
        if not os.path.isfile(fp) or os.path.islink(fp):
            continue
        nimg = int(m.group(1))
        if nimg > int(min_nimg):
            found.append((nimg, fp))
    found.sort(key=lambda item: item[0])
    return found


def _find_latest_cbottle_checkpoint(exp_dir: str) -> tuple[str | None, int]:
    """Return `(path, cur_nimg)` for the highest-`cur_nimg` native cBottle checkpoint in *exp_dir*."""
    found = _list_cbottle_checkpoints_since(exp_dir, -1)
    if not found:
        return None, 0
    nimg, fp = found[-1]
    return fp, max(0, nimg)


def _resolve_cbottle_train_file(plan: dict[str, Any], state_root: str) -> str:
    """Resolve `synthetic_cbottle.pt` via `smoke-data.json` first, falling back to `plan['data']['train']['path']`."""
    candidates: list[str] = []
    smoke_meta_path = os.path.join(state_root, "smoke-data.json")
    if os.path.isfile(smoke_meta_path):
        with open(smoke_meta_path, encoding="utf-8") as fh:
            smoke_meta = json.load(fh)
        tf = smoke_meta.get("train_file")
        if isinstance(tf, str) and tf.strip():
            candidates.append(tf)
    train_path = str(((plan.get("data") or {}).get("train") or {}).get("path") or "")
    if train_path:
        candidates.append(os.path.join(train_path, "synthetic_cbottle.pt"))
        candidates.append(os.path.join(os.path.dirname(train_path.rstrip("/")), "train", "synthetic_cbottle.pt"))
    for cand in candidates:
        checked = validate_safe_path(cand, label="cbottle synthetic train file")
        if os.path.isfile(checked) and not os.path.islink(checked):
            return checked
    raise ExecutionError(f"Missing cBottle-3d synthetic training file in {candidates}.")


def _resolve_cbottle_valid_file(plan: dict[str, Any], state_root: str) -> str:
    """Resolve validation `synthetic_cbottle.pt` via `smoke-data.json` or `plan['data']['valid']['path']`."""
    candidates: list[str] = []
    smoke_meta_path = os.path.join(state_root, "smoke-data.json")
    if os.path.isfile(smoke_meta_path):
        with open(smoke_meta_path, encoding="utf-8") as fh:
            smoke_meta = json.load(fh)
        vf = smoke_meta.get("valid_file")
        if isinstance(vf, str) and vf.strip():
            candidates.append(vf)
    valid_path = str(((plan.get("data") or {}).get("valid") or {}).get("path") or "")
    if valid_path:
        candidates.append(os.path.join(valid_path, "synthetic_cbottle.pt"))
        candidates.append(os.path.join(os.path.dirname(valid_path.rstrip("/")), "valid", "synthetic_cbottle.pt"))
    for cand in candidates:
        checked = validate_safe_path(cand, label="cbottle synthetic valid file")
        if os.path.isfile(checked) and not os.path.islink(checked):
            return checked
    return _resolve_cbottle_train_file(plan, state_root)

_EXPERT_REL_PATHS: dict[str, str] = {
    "000512000": CBOTTLE_CKPT_512K_REL_PATH,
    "002048000": CBOTTLE_CKPT_2048K_REL_PATH,
    "009856000": CBOTTLE_CKPT_9856K_REL_PATH,
}


# ----------------------------------------------------------------------------- helpers (torch-free)


@contextlib.contextmanager
def _quiet_git_python() -> Iterator[None]:
    """Scope GIT_PYTHON_REFRESH=quiet to the hook that needs it and restore caller's environment."""
    key = "GIT_PYTHON_REFRESH"
    prev = os.environ.get(key)
    try:
        os.environ[key] = "quiet"
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


def resolve_cbottle_train_coarse_path(
    extra: dict[str, Any] | None = None,
    *,
    required: bool = True,
) -> str | None:
    """Locate and hash-verify the pinned `NVlabs/cBottle@f0f51998` `scripts/train_coarse.py`."""
    candidates: list[str] = []
    env_script = (os.environ.get("AIMIP_CBOTTLE_TRAIN_COARSE") or "").strip()
    if env_script:
        candidates.append(env_script)
    env_code = (os.environ.get("AIMIP_CBOTTLE_CODE") or "").strip()
    if env_code:
        candidates.append(os.path.join(env_code, "scripts", "train_coarse.py"))
    if isinstance(extra, dict):
        ex_path = str(extra.get("train_coarse_path") or "").strip()
        if ex_path:
            candidates.append(ex_path)
    roots: list[str] = []
    if isinstance(extra, dict) and str(extra.get("data_root") or "").strip():
        roots.append(str(extra["data_root"]).strip())
    env_data = (os.environ.get("AIMIP_DATA") or "").strip()
    if env_data and env_data not in roots:
        roots.append(env_data)
    for r in roots:
        candidates.append(os.path.join(r, "train-references", "cbottle-3d", "source", "scripts", "train_coarse.py"))
        candidates.append(os.path.join(r, "code", "cBottle", "scripts", "train_coarse.py"))

    seen: set[str] = set()
    for raw in candidates:
        if not raw:
            continue
        norm = os.path.abspath(raw)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.islink(norm):
            raise ExecutionError(f"Refusing symlinked cBottle scripts/train_coarse.py: {norm}")
        if not os.path.isfile(norm):
            continue
        actual = sha256_file(norm)
        if actual != CBOTTLE_TRAIN_COARSE_SHA256:
            raise ExecutionError(
                f"cBottle scripts/train_coarse.py SHA-256 mismatch at {norm}: "
                f"expected {CBOTTLE_TRAIN_COARSE_SHA256}, got {actual}."
            )
        return norm

    if not required:
        return None
    raise ExecutionError(
        f"Pinned NVlabs/cBottle@{CBOTTLE_CODE_COMMIT} scripts/train_coarse.py not found "
        f"(searched {sorted(seen) or 'no candidate paths'}); run "
        f"`aimip train parity cbottle-3d --fetch-reference` or set AIMIP_CBOTTLE_CODE."
    )


def _load_pinned_train_coarse_module(train_coarse_path: str) -> Any:
    """Import the SHA-256 verified authors' `scripts/train_coarse.py` without writing bytecode."""
    checked = os.path.abspath(train_coarse_path)
    if os.path.islink(checked) or not os.path.isfile(checked):
        raise ExecutionError(f"cBottle scripts/train_coarse.py missing or symlinked: {checked}")
    actual = sha256_file(checked)
    if actual != CBOTTLE_TRAIN_COARSE_SHA256:
        raise ExecutionError(
            f"cBottle scripts/train_coarse.py SHA-256 mismatch at {checked}: "
            f"expected {CBOTTLE_TRAIN_COARSE_SHA256}, got {actual}."
        )
    spec = importlib.util.spec_from_file_location("aimip_pinned_cbottle_train_coarse", checked)
    if spec is None or spec.loader is None:
        raise ExecutionError(f"Could not create module spec for {checked}")
    mod = importlib.util.module_from_spec(spec)
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev_dont_write
    return mod


def _validate_cbottle_s4_outputs(
    avail_vars: set[str] | list[str] | tuple[str, ...],
    vals: Any,
    n_steps: int,
    *,
    expected_vars: tuple[str, ...] = CBOTTLE_OUTPUT_VARS,
) -> tuple[list[str], list[str]]:
    """Require all 10 expected cbottle-3d outputs by exact name, 4D shape, and finiteness."""
    import numpy as np

    avail = {str(v) for v in avail_vars}
    missing = [v for v in expected_vars if v not in avail]
    if missing:
        raise ExecutionError(
            f"CBottle3D.VARIABLES missing required output variable(s): {missing}."
        )
    var_names = list(expected_vars)
    arr = np.asarray(vals, dtype=np.float64)
    if (
        arr.ndim != 4
        or arr.shape[0] != int(n_steps)
        or arr.shape[1] != len(var_names)
        or arr.shape[2] < 1
        or arr.shape[3] < 1
    ):
        raise ExecutionError(
            f"Unexpected CBottle3D smoke output shape {arr.shape} for {int(n_steps)} steps "
            f"and {len(var_names)} required variables."
        )
    bad = [
        var_names[i]
        for i in range(len(var_names))
        if not bool(np.isfinite(arr[:, i]).all())
    ]
    return var_names, bad


def _resolve_data_root(opts: dict[str, Any]) -> str:
    from ..registry import resolve_data_dir

    reg = opts.get("registry_inputs") or {}
    return resolve_data_dir(reg.get("data_dir"), playground_dir=reg.get("playground_dir"))


def _require_regular_file(path: str, *, label: str) -> str:
    checked = validate_safe_path(path, label=label)
    if os.path.islink(checked) or not os.path.isfile(checked):
        raise ConfigError(
            f"cBottle-3d required file missing or symlink ({label}): {checked}",
            field="model",
            next_command="aimip fetch -m cbottle-3d",
        )
    return checked


def _inspect_cbottle_archive(path: str, *, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate required ZIP members and parse `model.json` + `batch_info.json` without torch."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            for member_name in names:
                if (
                    not member_name
                    or member_name.startswith("/")
                    or "\\" in member_name
                    or ".." in member_name.split("/")
                ):
                    raise ConfigError(
                        f"Unsafe ZIP member {member_name!r} inside {label}: {path}",
                        field="model",
                    )
            missing = [req for req in CBOTTLE_REQUIRED_ZIP_MEMBERS if req not in names]
            if missing:
                raise ConfigError(
                    f"{label} ({path}) is missing required cBottle archive member(s): {', '.join(missing)}.",
                    field="model",
                )
            model_cfg = json.loads(zf.read("model.json").decode("utf-8"))
            batch_info = json.loads(zf.read("batch_info.json").decode("utf-8"))
    except ConfigError:
        raise
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(
            f"Failed to read cBottle-3d checkpoint archive {label} ({path}): {exc}",
            field="model",
        ) from exc

    if not isinstance(model_cfg, dict) or not isinstance(batch_info, dict):
        raise ConfigError(
            f"Invalid JSON metadata inside {label} ({path}).",
            field="model",
        )
    return model_cfg, batch_info


def _extract_model_summary(model_cfg: dict[str, Any], batch_info: dict[str, Any]) -> dict[str, Any]:
    arch = str(model_cfg.get("architecture") or "unet_hpx64")
    if arch != "unet_hpx64":
        raise ConfigError(
            f"Unsupported cBottle-3d architecture {arch!r}; expected 'unet_hpx64'.",
            field="model",
        )
    channels = batch_info.get("channels")
    if not isinstance(channels, list) or not channels:
        raise ConfigError(
            "cBottle-3d batch_info.json is missing a non-empty 'channels' list.",
            field="model",
        )
    out_channels = int(model_cfg.get("out_channels") or len(channels))
    condition_channels = int(model_cfg.get("condition_channels", 0))
    label_dim = int(model_cfg.get("label_dim", 0))
    time_length = int(model_cfg.get("time_length", 1))
    # Upstream cbottle.models.get_model builds SongUNetHPX64 with fixed HPX level=6 (49,152 pixels)
    # regardless of ModelConfigV1.level (whose default is 10 for unet_hpx1024_patch).
    level = 6 if arch == "unet_hpx64" else int(model_cfg.get("level", 6))
    if out_channels < 1 or condition_channels < 0 or label_dim < 0 or time_length < 1 or level < 1:
        raise ConfigError(
            f"Invalid cBottle-3d model.json dimensions: out_channels={out_channels}, "
            f"condition_channels={condition_channels}, label_dim={label_dim}, "
            f"time_length={time_length}, level={level}.",
            field="model",
        )
    return {
        "architecture": arch,
        "out_channels": out_channels,
        "condition_channels": condition_channels,
        "label_dim": label_dim,
        "time_length": time_length,
        "level": level,
        "npix": (4 ** level) * 12,
        "model_channels": int(model_cfg.get("model_channels", 128)),
        "calendar_include_legacy_bug": bool(model_cfg.get("calendar_include_legacy_bug", True)),
        "enable_classifier": bool(model_cfg.get("enable_classifier", False)),
        "channels": [str(c) for c in channels],
    }


def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    if os.path.islink(path):
        raise ValidationError(f"refusing symlinked {path}")
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, mode=0o755, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _verify_pinned_file(path: str, expected_sha256: str, *, label: str) -> str:
    checked = validate_safe_path(path, label=label)
    if os.path.islink(checked) or not os.path.isfile(checked):
        raise ExecutionError(f"cBottle-3d pinned file missing or symlink ({label}): {checked}")
    actual = sha256_file(checked)
    if actual != expected_sha256:
        raise ExecutionError(
            f"cBottle-3d pinned file digest mismatch ({label}: {checked}): "
            f"expected {expected_sha256[:16]}..., got {actual[:16]}..."
        )
    return checked


# ----------------------------------------------------------------------------- backend interface


def plan_extra(spec: Any, init_mode: str, opts: dict[str, Any]) -> dict[str, Any]:
    """Validate cBottle-3d training options and return strict JSON saved in `plan['backend_extra']`."""
    model_name = str(getattr(spec, "name", ""))
    info = SUPPORTED.get(model_name)
    if info is None:
        raise ConfigError(
            f"Model {model_name!r} is not supported by the cbottle training backend.",
            field="model",
            allowed=sorted(SUPPORTED),
        )
    if init_mode not in info["init_modes"]:
        raise ConfigError(
            f"{model_name}: unsupported init_mode {init_mode!r}.",
            field="init_mode",
            allowed=list(info["init_modes"]),
        )
    if (opts.get("init") or {}).get("lora") or opts.get("lora"):
        raise ConfigError(
            f"{model_name}: LoRA is not supported by cBottle-3d (use full fine-tuning).",
            field="lora",
        )
    data_root = _resolve_data_root(opts)
    train_coarse_path = resolve_cbottle_train_coarse_path({"data_root": data_root}, required=False)
    if train_coarse_path is None:
        raise ConfigError(
            f"{model_name} needs the authors' training code: run `aimip train parity {model_name} --fetch-reference` first",
            field="model",
            next_command=f"aimip train parity {model_name} --fetch-reference",
        )
    if not bool(opts.get("smoke", False)):
        raise ConfigError(
            f"{model_name}: non-smoke training is not yet supported because the full HPX-6 "
            "ERA5 + ICON Zarr archive is not shipped with AIMIP; use `aimip train smoke new cbottle-3d`.",
            field="model",
        )

    res = opts.get("resources") or {}
    nodes = int(res.get("nodes", 1))
    gpus = int(res.get("gpus_per_node", 1))
    if nodes != 1 or gpus != 1:
        raise ConfigError(
            f"{model_name}: single-rank smoke training runs on 1 node x 1 GPU "
            f"(got nodes={nodes}, gpus={gpus}); multi-rank mixed-source distributed training "
            "requires a separate multi-GPU configuration.",
            field="gpus",
        )

    experts: dict[str, dict[str, Any]] = {}
    model_summary: dict[str, Any] | None = None
    for step_tag in CBOTTLE_EXPERT_STEPS:
        rel_path = _EXPERT_REL_PATHS[step_tag]
        cand = os.path.join(data_root, rel_path)
        if step_tag == TRAINED_EXPERT_STEP and not os.path.isfile(cand):
            spec_ckpt = getattr(spec, "checkpoint", None)
            if isinstance(spec_ckpt, str) and os.path.isfile(spec_ckpt):
                cand = spec_ckpt
        checked = _require_regular_file(cand, label=f"cbottle expert {step_tag}")
        model_cfg, batch_info = _inspect_cbottle_archive(checked, label=f"cbottle expert {step_tag}")
        experts[step_tag] = {
            "path": checked,
            "sha256": sha256_file(checked),
        }
        if step_tag == TRAINED_EXPERT_STEP:
            model_summary = _extract_model_summary(model_cfg, batch_info)

    assert model_summary is not None
    sst_path = _require_regular_file(
        os.path.join(data_root, CBOTTLE_SST_REL_PATH),
        label="cbottle amip_midmonth_sst.nc",
    )
    sst_sha256 = sha256_file(sst_path)

    sch = opts.get("schedule") or {}
    req_batch = int(sch.get("batch_size", opts.get("batch_size", 1)))
    if req_batch < 1:
        raise ConfigError(f"{model_name}: batch_size must be >= 1 (got {req_batch}).", field="batch_size")
    effective_batch_size = max(MIN_EFFECTIVE_BATCH_SIZE, req_batch)

    return {
        "backend": "cbottle",
        "model": model_name,
        "init_mode": init_mode,
        "data_root": data_root,
        "venv": info["venv"],
        "trainer_pin": info["trainer_pin"],
        "train_coarse_path": train_coarse_path,
        "train_coarse_sha256": CBOTTLE_TRAIN_COARSE_SHA256 if train_coarse_path else None,
        "trained_expert": TRAINED_EXPERT_STEP,
        "sigma_thresholds": [float(x) for x in CBOTTLE_SIGMA_THRESHOLDS],
        "experts": experts,
        "sst_path": sst_path,
        "sst_sha256": sst_sha256,
        "model_config_summary": model_summary,
        "effective_batch_size": effective_batch_size,
        "smoke_forecast_start": SMOKE_FORECAST_START_ISO,
        "smoke_cadence": CBOTTLE_DEFAULT_CADENCE,
        "single_rank_mixed_labels": bool(model_summary["label_dim"] >= 2),
    }


def trainer_argv(plan: dict[str, Any], segment: int) -> tuple[list[str], dict[str, str]]:
    """Return `(argv, env_overrides)` to launch one cBottle-3d training segment in `venv-emu`."""
    from ..train_exec import _backend_python

    py = _backend_python(plan)
    argv = [
        py,
        "-I",
        "-B",
        "-m",
        "aimip.train_backends.cbottle",
        "--train",
        plan["run_dir"],
        str(int(segment)),
    ]
    return argv, dict(_ENV_OVERRIDES)


# ----------------------------------------------------------------------------- job-side torch helpers


def _tensor_digest(value: Any) -> str:
    import torch

    t = value.detach().cpu()
    if t.is_complex():
        t = torch.view_as_real(t)
    raw = t.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _atomic_torch_save(payload: Any, dest_path: str) -> None:
    """Atomically write a torch archive without passing a dot-file path to `torch.save`."""
    import torch

    dest_dir = os.path.dirname(dest_path) or "."
    os.makedirs(dest_dir, mode=0o755, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ckpt-", dir=dest_dir)
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest_path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _opt_state_cpu(opt_state: dict[str, Any]) -> dict[str, Any]:
    import torch

    out = {"param_groups": opt_state.get("param_groups", []), "state": {}}
    for k, st in (opt_state.get("state") or {}).items():
        if isinstance(st, dict):
            out["state"][k] = {
                sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv)
                for sk, sv in st.items()
            }
        else:
            out["state"][k] = st
    return out


def write_synthetic(plan: dict[str, Any], out_dir: str) -> dict[str, Any]:
    """Write normalized HPX-6 synthetic training/validation tensors matching `model.json`."""
    import torch

    extra = plan["backend_extra"]
    sch = plan["schedule"]
    summary = extra["model_config_summary"]
    out_channels = int(summary["out_channels"])
    condition_channels = int(summary["condition_channels"])
    label_dim = int(summary["label_dim"])
    time_length = int(summary["time_length"])
    npix = int(summary["npix"])
    eff_batch = max(MIN_EFFECTIVE_BATCH_SIZE, int(extra.get("effective_batch_size", sch.get("batch_size", 1))))
    bpe = int(sch.get("batches_per_epoch") or 2)
    seed = int(sch.get("seed") or 0)

    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    train_dir = os.path.join(out_dir, "train")
    valid_dir = os.path.join(out_dir, "valid")
    os.makedirs(train_dir, mode=0o755, exist_ok=True)
    os.makedirs(valid_dir, mode=0o755, exist_ok=True)

    def _build_split(n_samples: int, split_offset: int) -> dict[str, Any]:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + split_offset)
        target = (
            torch.randn((n_samples, out_channels, time_length, npix), generator=gen, dtype=torch.float32) * 0.1
        )
        if condition_channels > 0:
            condition = (
                torch.randn((n_samples, condition_channels, time_length, npix), generator=gen, dtype=torch.float32)
                * 0.25
            ).clamp(-1.0, 1.0)
        else:
            condition = torch.empty((n_samples, 0, time_length, npix), dtype=torch.float32)

        if label_dim > 0:
            labels = torch.zeros((n_samples, label_dim), dtype=torch.float32)
            n_classes = 2 if label_dim >= 2 else 1
            for i in range(n_samples):
                # Alternate ICON (0) and ERA5 (1) within every batch of 2 samples.
                labels[i, i % n_classes] = 1.0
        else:
            labels = torch.empty((n_samples, 0), dtype=torch.float32)

        day_of_year = torch.zeros((n_samples, time_length), dtype=torch.float32)
        second_of_day = torch.zeros((n_samples, time_length), dtype=torch.float32)
        for i in range(n_samples):
            base_day = float((i * 15 + split_offset) % 365)
            base_sec = float(((i + split_offset) % 4) * 21600)
            for t in range(time_length):
                day_of_year[i, t] = (base_day + 0.25 * t) % 365.0
                second_of_day[i, t] = (base_sec + 21600.0 * t) % 86400.0

        return {
            "target": target,
            "condition": condition,
            "labels": labels,
            "day_of_year": day_of_year,
            "second_of_day": second_of_day,
        }

    n_train = max(eff_batch * bpe, eff_batch * 2, 4)
    n_valid = max(eff_batch, 2)
    train_path = os.path.join(train_dir, "synthetic_cbottle.pt")
    valid_path = os.path.join(valid_dir, "synthetic_cbottle.pt")
    _atomic_torch_save(_build_split(n_train, 101), train_path)
    _atomic_torch_save(_build_split(n_valid, 202), valid_path)

    return {
        "model": plan["model"],
        "train_samples": n_train,
        "valid_samples": n_valid,
        "train_file": train_path,
        "valid_file": valid_path,
        "shape": [out_channels, time_length, npix],
        "condition_channels": condition_channels,
        "label_dim": label_dim,
        "effective_batch_size": eff_batch,
    }


def fingerprint(ckpt_path: str) -> dict[str, str]:
    """Return `{param_name: tensor_sha256}` for trained weights in *ckpt_path*."""
    import torch

    checked = validate_safe_path(ckpt_path, label="cbottle checkpoint")
    if os.path.islink(checked) or not os.path.isfile(checked):
        raise ExecutionError(f"cBottle-3d checkpoint missing or symlink: {checked}")
    ck = torch.load(checked, map_location="cpu", weights_only=True)
    sd = ck.get("state_dict") if isinstance(ck, dict) else None
    if not isinstance(sd, dict):
        raise ExecutionError(f"Checkpoint {checked} has no state_dict.")
    keys = ck.get("trainable_keys")
    if isinstance(keys, list) and keys:
        missing = [k for k in keys if k not in sd]
        if missing:
            raise ExecutionError(f"Checkpoint {checked} missing trainable weights: {missing[:4]}")
        return {k: _tensor_digest(sd[k]) for k in keys}
    return {k: _tensor_digest(v) for k, v in sd.items() if isinstance(v, torch.Tensor)}


# ----------------------------------------------------------------------------- S4 forecast reload


def smoke_forecast(plan: dict[str, Any], ckpt_path: str, steps: int = 2) -> dict[str, Any]:
    """Reload trained expert `009856000` inside the 3-expert `CBottle3D` generator and draw `steps` states."""
    with _quiet_git_python():
        import numpy as np
        import torch
        import xarray as xr
        import cbottle.checkpointing
        import cbottle.models
        from earth2studio.data import CBottle3D
        import earth2studio.data.cbottle as cb_mod

        if int(steps) < 1:
            raise ValidationError(f"cbottle-3d smoke_forecast steps must be >= 1 (got {steps}).", field="steps")

        checked_ckpt = validate_safe_path(ckpt_path, label="cbottle trained checkpoint")
        if os.path.islink(checked_ckpt) or not os.path.isfile(checked_ckpt):
            raise ExecutionError(f"cBottle-3d trained checkpoint missing or symlink: {checked_ckpt}")
        executed_sha = sha256_file(checked_ckpt)

        extra = plan["backend_extra"]
        experts = extra["experts"]
        verified_experts: dict[str, str] = {}
        for step_tag in CBOTTLE_EXPERT_STEPS:
            entry = experts.get(step_tag)
            if not isinstance(entry, dict):
                raise ExecutionError(f"train-plan.json missing pinned cBottle expert {step_tag!r}.")
            verified_experts[step_tag] = _verify_pinned_file(
                str(entry["path"]), str(entry["sha256"]), label=f"cbottle expert {step_tag}"
            )
        sst_path = _verify_pinned_file(
            str(extra["sst_path"]), str(extra["sst_sha256"]), label="cbottle amip_midmonth_sst.nc"
        )

        trained_tag = str(extra.get("trained_expert") or TRAINED_EXPERT_STEP)
        if trained_tag not in verified_experts:
            raise ExecutionError(f"Unknown cBottle trained expert tag {trained_tag!r}.")

        saved = torch.load(checked_ckpt, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or not isinstance(saved.get("state_dict"), dict):
            raise ExecutionError(f"Invalid cBottle-3d training checkpoint payload: {checked_ckpt}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        use_cpu_padding = device != "cuda"

        with tempfile.TemporaryDirectory(prefix="aimip-cbottle-s4-") as tmp_dir:
            trained_zip_path = os.path.join(tmp_dir, f"trained-{trained_tag}.checkpoint")
            with cbottle.checkpointing.Checkpoint(verified_experts[trained_tag], "r") as src_ckpt:
                model_config = src_ckpt.read_model_config()
                batch_info = src_ckpt.read_batch_info()

            net = cbottle.models.get_model(model_config, allow_second_order_derivatives=use_cpu_padding)
            net.load_state_dict(saved["state_dict"], strict=True)
            with cbottle.checkpointing.Checkpoint(trained_zip_path, "w") as out_ckpt:
                out_ckpt.write_model_config(model_config)
                out_ckpt.write_batch_info(batch_info)
                out_ckpt.write_model(net)
            del net

            trained_zip_sha256 = sha256_file(trained_zip_path)

            ckpt_paths: list[str] = []
            ckpt_digest_map: dict[str, str] = {}
            for step_tag in CBOTTLE_EXPERT_STEPS:
                if step_tag == trained_tag:
                    ckpt_paths.append(trained_zip_path)
                    ckpt_digest_map[trained_zip_path] = trained_zip_sha256
                else:
                    p = verified_experts[step_tag]
                    ckpt_paths.append(p)
                    ckpt_digest_map[p] = str(experts[step_tag]["sha256"])

            sigma_thresholds = tuple(float(x) for x in extra.get("sigma_thresholds", CBOTTLE_SIGMA_THRESHOLDS))
            with verified_cbottle_pretrained_loader(ckpt_digest_map):
                core = cb_mod.MixtureOfExpertsDenoiser.from_pretrained(
                    ckpt_paths,
                    sigma_thresholds,
                )

            with xr.open_dataset(sst_path, engine="netcdf4") as sst_raw:
                sst_ds = sst_raw.load()

            avail_vars = {str(v) for v in getattr(CBottle3D, "VARIABLES", ())}
            missing_vars = [v for v in CBOTTLE_OUTPUT_VARS if v not in avail_vars]
            if missing_vars:
                raise ExecutionError(
                    f"CBottle3D.VARIABLES missing required cbottle-3d output variable(s): {missing_vars}."
                )
            var_names = list(CBOTTLE_OUTPUT_VARS)

            start_iso = str(extra.get("smoke_forecast_start") or SMOKE_FORECAST_START_ISO)
            cadence = str(extra.get("smoke_cadence") or CBOTTLE_DEFAULT_CADENCE)
            sample_dts = cbottle_sample_timestamps(start_iso, int(steps), cadence=cadence)
            seed = int(plan["schedule"]["seed"])
            batch_sz = min(2, len(sample_dts))

            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            generator = CBottle3D(
                core,
                sst_ds,
                lat_lon=True,
                seed=seed,
                batch_size=batch_sz,
            ).to(device)

            with torch.inference_mode():
                da = generator(sample_dts, var_names)
            if device == "cuda":
                torch.cuda.synchronize()

            checked_vars, bad = _validate_cbottle_s4_outputs(avail_vars, da.values, len(sample_dts))
            variables_checked = len(checked_vars)
            all_finite = variables_checked == len(CBOTTLE_OUTPUT_VARS) and not bad

        return {
            "ok": bool(all_finite),
            "steps": int(steps),
            "all_finite": all_finite,
            "variables_checked": variables_checked,
            "non_finite_variables": bad,
            "executed_checkpoint_sha256": executed_sha,
            "trained_expert": trained_tag,
        }


# ----------------------------------------------------------------------------- training rank (--train / --run-cbottle)


def _count_logged_steps(log_path: str) -> int:
    if not os.path.isfile(log_path):
        return 0
    highest = 0
    with open(log_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s.startswith("Step "):
                continue
            head, _, _ = s.partition(":")
            parts = head.split()
            if len(parts) == 2 and parts[1].isdigit():
                highest = max(highest, int(parts[1]))
    return highest


def _build_synthetic_cbottle_dataset_and_loader(
    split_path: str,
    batch_info: Any,
    *,
    batch_size: int,
) -> tuple[Any, Any]:
    """Build a deterministic infinite sequential dataset + DataLoader over `synthetic_cbottle.pt`."""
    import torch

    split = torch.load(split_path, map_location="cpu", weights_only=True)
    if not isinstance(split, dict) or "target" not in split:
        raise ExecutionError(f"Malformed cBottle-3d synthetic training file: {split_path}")
    n_samples = int(split["target"].shape[0])
    if n_samples < 1:
        raise ExecutionError(f"Empty cBottle-3d synthetic dataset: {split_path}")

    class _SyntheticCBottleDataset(torch.utils.data.IterableDataset):
        def __init__(self) -> None:
            super().__init__()
            self.batch_info = batch_info
            self._split = split
            self._n = n_samples

        def __iter__(self) -> Iterator[dict[str, Any]]:
            idx = 0
            while True:
                i = idx % self._n
                idx += 1
                yield {
                    "target": self._split["target"][i],
                    "condition": self._split["condition"][i],
                    "labels": self._split["labels"][i],
                    "day_of_year": self._split["day_of_year"][i],
                    "second_of_day": self._split["second_of_day"][i],
                }

    ds = _SyntheticCBottleDataset()
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=int(batch_size),
        num_workers=0,
        pin_memory=False,
    )
    return ds, loader


def _build_cbottle_payload(
    plan: dict[str, Any],
    native_ckpt_path: str,
    *,
    trainable_keys: list[str],
    epoch_done: int,
    steps_seen: int,
    val_metric: float | None = None,
    best_val_metric: float | None = None,
) -> dict[str, Any]:
    import torch
    import cbottle.checkpointing

    with cbottle.checkpointing.Checkpoint(native_ckpt_path, "r") as reader:
        with reader.open("net_state.pth", "r") as nfh:
            net_sd = torch.load(nfh, map_location="cpu", weights_only=True)
        opt_sd: dict[str, Any] = {}
        try:
            with reader.open("optimizer_state.pth", "r") as ofh:
                opt_sd = _opt_state_cpu(torch.load(ofh, map_location="cpu", weights_only=False))
        except KeyError:
            opt_sd = {}

    extra = plan["backend_extra"]
    trained_tag = str(extra.get("trained_expert") or TRAINED_EXPERT_STEP)
    payload: dict[str, Any] = {
        "epoch": int(epoch_done),
        "num_batches_seen": int(steps_seen),
        "current_epoch_num_batches_seen": 0,
        "global_step": int(steps_seen),
        "optimization": opt_sd,
        "state_dict": {k: v.detach().cpu().clone() for k, v in net_sd.items()},
        "trainable_keys": list(trainable_keys),
        "model": plan["model"],
        "backend": plan["backend"],
        "trained_expert": trained_tag,
        "plan_digest": plan["digest"],
        "native_checkpoint": native_ckpt_path,
    }
    if val_metric is not None:
        payload["validation_metric"] = float(val_metric)
    if best_val_metric is not None:
        payload["best_validation_metric"] = float(best_val_metric)
    return payload


def _mirror_cbottle_ckpt(
    plan: dict[str, Any],
    native_ckpt_path: str,
    *,
    ckpt_path: str,
    best_path: str,
    trainable_keys: list[str],
    epoch_done: int,
    steps_seen: int,
    state_root: str | None = None,
    val_metric: float | None = None,
) -> None:
    """Mirror native `training-state-*.checkpoint` ZIP into `ckpt.tar` and validation-tracked `best_ckpt.tar`."""
    from . import decide_best_checkpoint_write

    sroot = state_root or os.path.join(plan["run_dir"], "train-state")
    payload = _build_cbottle_payload(
        plan,
        native_ckpt_path,
        trainable_keys=trainable_keys,
        epoch_done=epoch_done,
        steps_seen=steps_seen,
    )
    write_best, best_src, last_val, best_val = decide_best_checkpoint_write(
        sroot,
        step=int(steps_seen),
        best_path=best_path,
        latest_ckpt_src=native_ckpt_path,
        val_metric=val_metric,
    )
    if last_val is not None:
        payload["validation_metric"] = last_val
    if best_val is not None:
        payload["best_validation_metric"] = best_val
    _atomic_torch_save(payload, ckpt_path)
    if write_best:
        if os.path.abspath(best_src) == os.path.abspath(native_ckpt_path):
            best_payload = payload
        else:
            best_doc_path = os.path.join(sroot, "best-validation.json")
            best_step = int(steps_seen)
            if os.path.isfile(best_doc_path):
                with open(best_doc_path, encoding="utf-8") as fh:
                    bdoc = json.load(fh)
                best_step = int(bdoc.get("best_step") or steps_seen)
            bpe = max(1, int(plan["schedule"].get("batches_per_epoch") or 2))
            best_payload = _build_cbottle_payload(
                plan,
                best_src,
                trainable_keys=trainable_keys,
                epoch_done=max(1, best_step // bpe),
                steps_seen=best_step,
                val_metric=best_val,
                best_val_metric=best_val,
            )
        _atomic_torch_save(best_payload, best_path)


def _run_cbottle_child(run_dir: str, segment: int) -> int:
    """Delegate one cBottle-3d segment directly to `cbottle.training.loop.TrainingLoopBase`."""
    with _quiet_git_python():
        shims = _install_cbottle_optional_deps_shim()

        import dataclasses
        import torch
        if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
            from ..train_parity import enable_torch_determinism

            enable_torch_determinism(
                seed=int(os.environ.get("AIMIP_PARITY_SEED", "0")),
                warn_only=(os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1"),
            )
        import cbottle.checkpointing
        import cbottle.distributed as cdist
        import cbottle.loss
        import cbottle.models
        import cbottle.training.loop as cloop

        plan = load_plan(run_dir)
        if plan.get("model") != "cbottle-3d":
            raise ExecutionError(f"cbottle trainer received unexpected model {plan.get('model')!r}.")

        extra = plan["backend_extra"]
        sch = plan["schedule"]
        experts = extra["experts"]
        for step_tag in CBOTTLE_EXPERT_STEPS:
            entry = experts.get(step_tag)
            if not isinstance(entry, dict):
                raise ExecutionError(f"train-plan.json missing pinned cBottle expert {step_tag!r}.")
            _verify_pinned_file(str(entry["path"]), str(entry["sha256"]), label=f"cbottle expert {step_tag}")
        _verify_pinned_file(str(extra["sst_path"]), str(extra["sst_sha256"]), label="cbottle amip_midmonth_sst.nc")

        trained_tag = str(extra.get("trained_expert") or TRAINED_EXPERT_STEP)
        base_ckpt_path = str(experts[trained_tag]["path"])

        train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
        exp_dir = os.path.join(train_root, "exp")
        state_root = os.path.join(run_dir, "train-state")
        os.makedirs(exp_dir, mode=0o755, exist_ok=True)
        os.makedirs(state_root, mode=0o755, exist_ok=True)
        log_path = os.path.join(train_root, "out.log")
        smoke_init_path = os.path.join(state_root, "smoke-initial.json")
        step_state_path = os.path.join(state_root, "cbottle-step-state.json")

        syn_path = _resolve_cbottle_train_file(plan, state_root)
        val_syn_path = _resolve_cbottle_valid_file(plan, state_root)
        with cbottle.checkpointing.Checkpoint(base_ckpt_path, "r") as ckpt_reader:
            pinned_model_cfg = ckpt_reader.read_model_config()
            pinned_batch_info = ckpt_reader.read_batch_info()

        eff_batch = max(MIN_EFFECTIVE_BATCH_SIZE, int(extra.get("effective_batch_size", sch["batch_size"])))
        max_epochs = int(sch["epochs"])
        segment_epochs = int(sch["segment_epochs"])
        bpe = int(sch.get("batches_per_epoch") or 2)

        prev_native_ckpt, prev_nimg = _find_latest_cbottle_checkpoint(exp_dir)
        resumed = prev_native_ckpt is not None and os.path.isfile(os.path.join(exp_dir, cloop.EVENT_LOG_FILE))
        prev_epochs = (prev_nimg // max(1, eff_batch * bpe)) if resumed else 0
        remaining_epochs = max(0, max_epochs - prev_epochs)
        ticks_to_run = min(segment_epochs, remaining_epochs)
        if ticks_to_run <= 0:
            return 0

        loop_cfg = build_cbottle_loop_config(
            plan,
            exp_dir=exp_dir,
            total_ticks=ticks_to_run,
            steps_per_tick=bpe,
        )

        # Single-rank distributed init on an ephemeral loopback port (avoids Slurm port 29500 collisions).
        os.environ["WORLD_SIZE"] = "1"
        os.environ["RANK"] = "0"
        os.environ["LOCAL_RANK"] = "0"
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_pick_free_port())
        if torch.cuda.is_available():
            cdist.init()

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_cpu_padding = dev.type != "cuda"
        prior_steps = max(_count_logged_steps(log_path), prev_nimg // eff_batch if resumed else 0)
        obs_state: dict[str, Any] = {
            "init_recorded": False,
            "steps_seen": int(prior_steps),
            "trainable_keys": [],
            "base_checked": 0,
        }

        train_coarse_path = resolve_cbottle_train_coarse_path(extra, required=True)
        assert train_coarse_path is not None
        train_coarse_mod = _load_pinned_train_coarse_module(train_coarse_path)
        author_loop_cls = train_coarse_mod.TrainingLoop
        author_default_loop = train_coarse_mod.CLI().loop

        @dataclasses.dataclass
        class _AimipCBottleTrainingLoop(author_loop_cls):  # type: ignore[valid-type,misc]
            """Thin subclass of hash-pinned `scripts/train_coarse.py:TrainingLoop` overriding only I/O, data, and hooks.

            Inherits `learning_rate`, `get_optimizer`, `get_loss_fn`, `_curry_net`, `setup_sigma_bins`, and
            `train_step` verbatim from the authors' `scripts/train_coarse.py:TrainingLoop`.
            """

            @property
            def model_config(self) -> Any:
                return pinned_model_cfg

            def get_network(self) -> Any:
                return cbottle.models.get_model(
                    self.model_config,
                    allow_second_order_derivatives=use_cpu_padding,
                )

            def get_data_loaders(self, batch_gpu: int) -> tuple[Any, Any, Any]:
                ds, loader = _build_synthetic_cbottle_dataset_and_loader(
                    syn_path,
                    pinned_batch_info,
                    batch_size=int(batch_gpu),
                )
                _, vloader = _build_synthetic_cbottle_dataset_and_loader(
                    val_syn_path,
                    pinned_batch_info,
                    batch_size=int(batch_gpu),
                )
                return ds, loader, vloader

            def train_step(self, *, target: Any, timestamp: Any = None, **batch: Any) -> Any:
                if not obs_state["init_recorded"]:
                    trainable_params = [(n, p) for n, p in self.net.named_parameters() if p.requires_grad]
                    frozen_params = [(n, p) for n, p in self.net.named_parameters() if not p.requires_grad]
                    if not trainable_params:
                        raise ExecutionError("cBottle-3d network has no trainable parameters.")
                    obs_state["trainable_keys"] = [n for n, _ in trainable_params]
                    if not resumed and not os.path.isfile(smoke_init_path):
                        from ..train_parity import read_torch_determinism_flags

                        det_flags = read_torch_determinism_flags()
                        _write_json_atomic(
                            smoke_init_path,
                            {
                                "trainable": {n: _tensor_digest(p) for n, p in trainable_params},
                                "frozen": {n: _tensor_digest(p) for n, p in frozen_params},
                                "base_parameters_checked": int(obs_state["base_checked"]),
                                "environment_shims": list(shims),
                                "determinism_flags": det_flags,
                                "train_coarse_path": train_coarse_path,
                                "train_coarse_sha256": CBOTTLE_TRAIN_COARSE_SHA256,
                            },
                        )
                    obs_state["init_recorded"] = True

                loss_total = super().train_step(target=target, timestamp=timestamp, **batch)
                tlen = int(loss_total.shape[2])
                lmean = loss_total.detach().sum().mul(float(self.loss_scaling) / (int(self.batch_gpu_total) * tlen))
                loss_val = float(lmean.cpu().item())
                obs_state["steps_seen"] += 1
                step_idx = int(obs_state["steps_seen"])
                if not math.isfinite(loss_val):
                    raise ExecutionError(f"Non-finite EDM denoising loss at step {step_idx}: {loss_val!r}")
                with open(log_path, "a", encoding="utf-8") as log_fh:
                    log_fh.write(f"Step {step_idx}: loss={repr(loss_val)}\n")
                    log_fh.flush()
                return loss_total

            def validate(self, net: Any = None) -> None:
                return None

        try:
            loop_kwargs = {
                f.name: getattr(author_default_loop, f.name)
                for f in dataclasses.fields(author_loop_cls)
                if f.init
            }
            loop_kwargs.update(
                run_dir=exp_dir,
                seed=int(loop_cfg["seed"]),
                batch_size=int(loop_cfg["batch_size"]),
                batch_gpu=int(loop_cfg["batch_gpu"]),
                total_ticks=int(loop_cfg["total_ticks"]),
                steps_per_tick=int(loop_cfg["steps_per_tick"]),
                snapshot_ticks=int(loop_cfg["snapshot_ticks"]),
                state_dump_ticks=int(loop_cfg["state_dump_ticks"]),
                dataloader_num_workers=int(loop_cfg["dataloader_num_workers"]),
                noise_distribution=str(loop_cfg["noise_distribution"]),
                sigma_max=float(loop_cfg["sigma_max"]),
                use_labels=bool(loop_cfg["use_labels"]),
                monthly_sst_input=bool(loop_cfg["monthly_sst_input"]),
                ibtracs_input=bool(loop_cfg["ibtracs_input"]),
                network=train_coarse_mod.SongUnetConfig(
                    model_channels=int(loop_cfg["network"]["model_channels"]),
                    include_legacy_calendar_bug=bool(loop_cfg["network"]["include_legacy_calendar_bug"]),
                ),
                device=dev,
            )
            loop = _AimipCBottleTrainingLoop(**loop_kwargs)
            loop.setup()
            if (
                getattr(loop.loss_fn, "distribution", None) != "log_uniform"
                or not math.isclose(float(getattr(loop.loss_fn, "sigma_min", -1.0)), CBOTTLE_LOW_NOISE_SIGMA_MIN)
                or not math.isclose(float(getattr(loop.loss_fn, "sigma_max", -1.0)), CBOTTLE_LOW_NOISE_SIGMA_MAX)
            ):
                raise ExecutionError(
                    f"cBottle-3d loss_fn specialist bounds mismatch: "
                    f"distribution={getattr(loop.loss_fn, 'distribution', None)!r}, "
                    f"sigma=[{getattr(loop.loss_fn, 'sigma_min', None)}, {getattr(loop.loss_fn, 'sigma_max', None)}]."
                )

            if resumed:
                loop.resume_from_rundir(exp_dir, require_all=True)
            elif str(plan["init"]["mode"]) == "checkpoint":
                loop.resume_from_state(base_ckpt_path, optimizer=False, require_all=True)
                with cbottle.checkpointing.Checkpoint(base_ckpt_path, "r") as verify_reader:
                    with verify_reader.open("net_state.pth", "r") as sfh:
                        ref_sd = torch.load(sfh, map_location="cpu", weights_only=True)
                checked = 0
                for name, param in loop.net.named_parameters():
                    if name not in ref_sd or not isinstance(ref_sd[name], torch.Tensor):
                        raise ExecutionError(f"cBottle-3d checkpoint missing parameter: {name}")
                    ref_t = ref_sd[name].detach().cpu().to(dtype=param.dtype)
                    if not torch.equal(param.detach().cpu(), ref_t):
                        raise ExecutionError(f"Initial parameter differs from cBottle checkpoint: {name}")
                    checked += 1
                if checked == 0:
                    raise ExecutionError("No input checkpoint parameters verified at cBottle-3d initialization.")
                obs_state["base_checked"] = checked
                loop.ema.load_state_dict(loop.net.state_dict(), strict=True)

            loop.train()
            new_ckpts = _list_cbottle_checkpoints_since(exp_dir, prev_nimg)
            if int(obs_state["steps_seen"]) > int(prior_steps) and new_ckpts:
                from . import is_better_validation_metric, record_validation_metric

                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                was_training = loop.net.training
                try:
                    _, eval_loader = _build_synthetic_cbottle_dataset_and_loader(
                        val_syn_path,
                        pinned_batch_info,
                        batch_size=int(loop_cfg["batch_gpu"]),
                    )
                    raw_vb = next(iter(eval_loader))
                    vb_dev = {
                        k: v.to(device=dev) if isinstance(v, torch.Tensor) else v
                        for k, v in raw_vb.items()
                    }
                    best_native = os.path.join(state_root, "aimip-best.checkpoint")
                    for idx_ck, (ck_nimg, ck_fp) in enumerate(new_ckpts):
                        if len(new_ckpts) > 1:
                            with cbottle.checkpointing.Checkpoint(ck_fp, "r") as ck_reader:
                                with ck_reader.open("net_state.pth", "r") as nfh:
                                    ck_sd = torch.load(nfh, map_location=dev, weights_only=True)
                            loop.net.load_state_dict(ck_sd, strict=True)
                        ck_step = (
                            int(obs_state["steps_seen"])
                            if idx_ck == len(new_ckpts) - 1
                            else max(1, ck_nimg // eff_batch)
                        )
                        torch.manual_seed(int(loop_cfg["seed"]) + 9001)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(int(loop_cfg["seed"]) + 9001)
                        loop.net.eval()
                        with torch.no_grad():
                            vloss_total = super(_AimipCBottleTrainingLoop, loop).train_step(**vb_dev)
                            vtlen = int(vloss_total.shape[2])
                            vlmean = vloss_total.detach().sum().mul(
                                float(loop.loss_scaling) / (int(loop.batch_gpu_total) * vtlen)
                            )
                            vloss_val = float(vlmean.cpu().item())
                        if math.isfinite(vloss_val):
                            if is_better_validation_metric(state_root, vloss_val):
                                tmp_best = os.path.join(state_root, f".aimip-best.{os.getpid()}.checkpoint")
                                try:
                                    shutil.copyfile(ck_fp, tmp_best)
                                    os.chmod(tmp_best, 0o644)
                                    os.replace(tmp_best, best_native)
                                finally:
                                    if os.path.exists(tmp_best):
                                        os.unlink(tmp_best)
                            record_validation_metric(
                                state_root,
                                step=ck_step,
                                value=vloss_val,
                                metric_name="val_loss",
                                ckpt_path=best_native,
                            )
                finally:
                    if was_training:
                        loop.net.train()
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state_all(cuda_rng)
            _write_json_atomic(
                step_state_path,
                {
                    "steps_seen": int(obs_state["steps_seen"]),
                    "cur_nimg": int(loop.cur_nimg),
                    "epochs_done": int(prev_epochs + ticks_to_run),
                    "trainable_keys": list(obs_state["trainable_keys"]),
                    "environment_shims": list(shims),
                },
            )
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        return 0


def _train_segment(run_dir: str, segment: int) -> int:
    """Run one cBottle-3d segment via a child process delegating to `cbottle.training.loop.TrainingLoopBase`."""
    import subprocess

    old_umask = os.umask(0o077)
    os.umask(old_umask | 0o022)

    plan = load_plan(run_dir)
    train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
    exp_dir = os.path.join(train_root, "exp")
    ckpt_root = os.path.join(train_root, "training_checkpoints")
    state_root = os.path.join(run_dir, "train-state")
    for p in (train_root, exp_dir, ckpt_root, state_root):
        os.makedirs(p, mode=0o755, exist_ok=True)
    ckpt_path = os.path.join(ckpt_root, "ckpt.tar")
    best_path = os.path.join(ckpt_root, "best_ckpt.tar")
    step_state_path = os.path.join(state_root, "cbottle-step-state.json")

    _, prev_nimg = _find_latest_cbottle_checkpoint(exp_dir)

    child_env = dict(os.environ)
    child_env.update(_ENV_OVERRIDES)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    child_env["PYTHONNOUSERSITE"] = "1"
    child_env["PYTHONSAFEPATH"] = "1"
    child_argv = [
        sys.executable,
        "-B",
        "-s",
        "-m",
        "aimip.train_backends.cbottle",
        "--run-cbottle",
        run_dir,
        str(int(segment)),
    ]

    proc_holder: dict[str, Any] = {"proc": None}

    def _forward_signal(signum: int, _frame: Any) -> None:
        p = proc_holder.get("proc")
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signum)
            except OSError:
                try:
                    p.send_signal(signum)
                except OSError:
                    pass

    old_term = signal.signal(signal.SIGTERM, _forward_signal)
    old_int = signal.signal(signal.SIGINT, _forward_signal)
    try:
        proc = subprocess.Popen(
            child_argv,
            cwd=train_root,
            env=child_env,
            start_new_session=True,
        )
        proc_holder["proc"] = proc
        rc = proc.wait()
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)

    if rc != 0:
        raise ExecutionError(f"cBottle-3d TrainingLoopBase child failed with exit code {rc}.")

    latest_ckpt, after_nimg = _find_latest_cbottle_checkpoint(exp_dir)
    if latest_ckpt is None or after_nimg <= prev_nimg:
        raise ExecutionError(
            f"cBottle-3d native checkpoint did not advance during segment {segment}: "
            f"before={prev_nimg}, after={after_nimg} ({latest_ckpt})."
        )

    eff_batch = max(
        MIN_EFFECTIVE_BATCH_SIZE,
        int(plan["backend_extra"].get("effective_batch_size", plan["schedule"]["batch_size"])),
    )
    steps_seen = after_nimg // eff_batch
    epochs_done = int(segment)
    trainable_keys: list[str] = []
    if os.path.isfile(step_state_path):
        with open(step_state_path, encoding="utf-8") as fh:
            sdoc = json.load(fh)
        steps_seen = int(sdoc.get("steps_seen") or steps_seen)
        epochs_done = int(sdoc.get("epochs_done") or epochs_done)
        trainable_keys = [str(k) for k in (sdoc.get("trainable_keys") or [])]

    _mirror_cbottle_ckpt(
        plan,
        latest_ckpt,
        ckpt_path=ckpt_path,
        best_path=best_path,
        trainable_keys=trainable_keys,
        epoch_done=epochs_done,
        steps_seen=steps_seen,
        state_root=state_root,
    )
    return 0


if __name__ == "__main__":
    from ..train_exec import _ensure_writable_home

    _ensure_writable_home()
    if len(sys.argv) == 4 and sys.argv[1] == "--train":
        try:
            sys.exit(_train_segment(sys.argv[2], int(sys.argv[3])))
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            print(f"cBottle-3d training rank failed: {exc}", file=sys.stderr)
            sys.exit(1)
    if len(sys.argv) == 4 and sys.argv[1] == "--run-cbottle":
        try:
            sys.exit(_run_cbottle_child(sys.argv[2], int(sys.argv[3])))
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            traceback.print_exc(file=sys.stderr)
            print(f"cBottle-3d TrainingLoopBase child failed: {exc}", file=sys.stderr)
            sys.exit(1)
    sys.exit("Usage: python -m aimip.train_backends.cbottle --train <run_dir> <segment> | --run-cbottle <run_dir> <segment>")
