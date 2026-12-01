"""Full-weight training of the OM4 thermo-dynamic network via the authors' 2024 Samudra trainer.

The released weights `samudra_thermo_dynamic_seed1.pt` come from the authors' 2024 run
(`wandb_name: 2024-09-09-convnextunet_v021_hist1_hfds_anom_1975//batch_size=4,epochs=70,hist=1,rand_seed=15,region=global_3D,scheduler=True,unet.ch_width=[157,200,250,300,400],wandb.mode=online`,
epoch 55), produced by `M2LInES/Samudra@85474ae697f42a9902f714bfd0a72cf077a53ff9`
(`src/train_3D.py` + `configs/exp/train_unet_global_3D_all_hfds_anom_1975.yaml`).

This backend delegates directly to a thin subclass (`_AimipSamudra24Trainer`) of the authors'
`src/train_3D.py:Trainer`, overriding only atomic restart-by-rename, segment boundaries, per-step
loss logging, and SIGTERM hooks. Recipe values come from the hash-verified authors' YAML config
plus the explicitly named release overrides from `wandb_name`, never from re-typed constants.
"""

from __future__ import annotations

import copy
import datetime
import fnmatch
import json
import math
import os
import re
import shutil
import signal
import socket
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..errors import ConfigError, ExecutionError, ValidationError
from ..samudra import (
    SAMUDRA_BOUNDARY_VARS, SAMUDRA_CH_WIDTH, SAMUDRA_DEPTH_METERS, SAMUDRA_DILATION,
    SAMUDRA_LICENSED_COMMIT, SAMUDRA_N_OUT, SAMUDRA_STATE_VARS, build_samudra_unet, julian_is_leap, level_of,
)
from ..train_plan import CONFIG_FILE, EXPERIMENT_SUBDIR, STATE_DIR, load_plan, sha256_file
from .md import _atomic_torch_save, _digest, _write_json

SAMUDRA24_CODE_REPO = "M2LInES/Samudra"
SAMUDRA24_CODE_COMMIT = "85474ae697f42a9902f714bfd0a72cf077a53ff9"
SAMUDRA24_ARCHIVE_SHA256 = "e89997c07e3ae3d3e15c2fc0ee6cfba2f922e0d434e16b969fe8073c9660e0bf"
SAMUDRA24_TREE_SHA256 = "0f98338b3babd02272d7b0d12cd3ad9d2e246ea19b0205bd2acb6150b70899f5"
SAMUDRA24_CONFIG_RELPATH = "configs/exp/train_unet_global_3D_all_hfds_anom_1975.yaml"
SAMUDRA24_CONFIG_SHA256 = "a3f0b8c7afb750c7544d9c63b35b99b6a763dc68c64d98a3797d95ece7746f48"
SAMUDRA24_UNET_CONFIG_RELPATH = "configs/exp/unet/unet_3D_all.yaml"
SAMUDRA24_UNET_CONFIG_SHA256 = "36506bf80e20aa88f39053ae1bebb8c32accf4e8acf5007b47f6cbd08682e1f9"
SAMUDRA24_CONF_RELPATH = "configs/conf.yaml"
SAMUDRA24_CONF_SHA256 = "8ed8a237984a637d34f3225bfbeaf82caae4c249654acfe707938c5f7f9a7c19"
SAMUDRA24_TRAINER_PIN = f"{SAMUDRA24_CODE_REPO}@{SAMUDRA24_CODE_COMMIT} (src/train_3D.py:Trainer)"
SAMUDRA24_OSN_ENDPOINT = "https://nyu1.osn.mghpcc.org"
SAMUDRA24_OSN_BUCKET_PREFIX = "m2lines-pubs/Samudra"

# Exact release run overrides recorded in samudra_thermo_dynamic_seed1.pt["wandb_name"]:
# 2024-09-09-convnextunet_v021_hist1_hfds_anom_1975//batch_size=4,epochs=70,hist=1,rand_seed=15,region=global_3D,scheduler=True,unet.ch_width=[157,200,250,300,400],wandb.mode=online
# (wandb.mode is a logging key, see SAMUDRA24_RELEASE_LOGGING_OVERRIDES)
SAMUDRA24_RELEASE_OVERRIDES: dict[str, Any] = {
    "batch_size": 4,
    "epochs": 70,
    "hist": 1,
    "rand_seed": 15,
    "region": "global_3D",
    "scheduler": True,
    "unet.ch_width": [157, 200, 250, 300, 400],
}
SAMUDRA24_RELEASE_T = 70
# Logging-only keys in the release wandb_name: they must match exactly, but neither arm applies them
# (both parity arms run wandb.mode=disabled, a named run/logging key in the config audit).
SAMUDRA24_RELEASE_LOGGING_OVERRIDES: dict[str, Any] = {"wandb.mode": "online"}


def parse_release_wandb_name(name: str) -> dict[str, Any]:
    """Parse key=value overrides from a Samudra-2024 checkpoint `wandb_name` (`<prefix>//<k=v,...>`).

    Splits on top-level commas only (preserving commas inside `[...]` lists) and parses int, bool,
    list[int], and str values. Fails closed with ConfigError on malformed strings.
    """
    if not isinstance(name, str) or "//" not in name:
        raise ConfigError(
            "Samudra-2024 checkpoint wandb_name is missing or malformed (expected '<run>//<k=v,...>')."
        )
    _, tail = name.split("//", 1)
    tail = tail.strip()
    if not tail:
        raise ConfigError(f"Samudra-2024 checkpoint wandb_name has no overrides after '//': {name!r}")

    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in tail:
        if ch == "[":
            depth += 1
            buf.append(ch)
        elif ch == "]":
            depth -= 1
            if depth < 0:
                raise ConfigError(f"Unbalanced brackets in Samudra-2024 wandb_name: {name!r}")
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if depth != 0:
        raise ConfigError(f"Unbalanced brackets in Samudra-2024 wandb_name: {name!r}")
    parts.append("".join(buf).strip())

    parsed: dict[str, Any] = {}
    for item in parts:
        if not item or "=" not in item:
            raise ConfigError(f"Malformed override token {item!r} in Samudra-2024 wandb_name: {name!r}")
        key, _, raw_val = item.partition("=")
        key = key.strip()
        val = raw_val.strip()
        if not key or not val:
            raise ConfigError(f"Empty key or value in Samudra-2024 wandb_name token {item!r}.")
        if val == "True":
            parsed[key] = True
        elif val == "False":
            parsed[key] = False
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            if not inner:
                raise ConfigError(f"Empty list for {key!r} in Samudra-2024 wandb_name: {name!r}")
            elems: list[int] = []
            for elem in inner.split(","):
                s_el = elem.strip()
                if not re.fullmatch(r"-?\d+", s_el):
                    raise ConfigError(f"Non-integer list element {s_el!r} for {key!r} in wandb_name: {name!r}")
                elems.append(int(s_el))
            parsed[key] = elems
        elif re.fullmatch(r"-?\d+", val):
            parsed[key] = int(val)
        else:
            parsed[key] = val
    return parsed


def verify_release_overrides(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify a Samudra-2024 checkpoint's `wandb_name` against `SAMUDRA24_RELEASE_OVERRIDES` and `SAMUDRA24_RELEASE_T`."""
    if not isinstance(payload, dict):
        raise ConfigError("Samudra-2024 checkpoint payload must be a dict.")
    wname = payload.get("wandb_name")
    if not isinstance(wname, str) or not wname.strip():
        raise ConfigError(
            "Samudra-2024 checkpoint is missing 'wandb_name'; cannot verify release overrides."
        )
    parsed = parse_release_wandb_name(wname)
    mismatches: list[str] = []
    for k, expected in SAMUDRA24_RELEASE_OVERRIDES.items():
        if k not in parsed:
            mismatches.append(f"{k}: missing (expected {expected!r})")
        else:
            got = parsed[k]
            if type(got) is not type(expected) or got != expected:
                mismatches.append(f"{k}: got {got!r}, expected {expected!r}")
    for k, expected in SAMUDRA24_RELEASE_LOGGING_OVERRIDES.items():
        if parsed.get(k) != expected:
            mismatches.append(f"{k}: got {parsed.get(k)!r}, expected {expected!r}")
    extra_keys = sorted(
        set(parsed.keys()) - set(SAMUDRA24_RELEASE_OVERRIDES.keys()) - set(SAMUDRA24_RELEASE_LOGGING_OVERRIDES.keys())
    )
    if extra_keys:
        mismatches.append(f"unexpected keys: {extra_keys}")
    if parsed.get("epochs") != SAMUDRA24_RELEASE_T:
        mismatches.append(f"epochs: got {parsed.get('epochs')!r}, expected SAMUDRA24_RELEASE_T={SAMUDRA24_RELEASE_T}")
    if mismatches:
        raise ConfigError(
            "Samudra-2024 checkpoint wandb_name overrides mismatch: " + "; ".join(mismatches)
        )
    return parsed

SUPPORTED = {"samudra-om4": {
    "init_modes": ["checkpoint", "scratch"], "lora": False, "venv": "venv-emu",
    "trainer_pin": SAMUDRA24_TRAINER_PIN,
    "network": "OM4 thermo-dynamic ConvNeXt U-Net (M2LInES/Samudra@85474ae6)",
    "optimizer": "Adam",
    "loss": "decomposed_mse (src/utils/train_utils.py:194)",
}}
GRID = (180, 360)
FORMAT = "aimip-samudra-train-v1"
ZARR24_SUBDIR = "zarr24"
ZARR24_DATA_NAME = "OM4"
ZARR24_MEANS_NAME = "OM4_means"
ZARR24_STDS_NAME = "OM4_stds"
ZARR24_WET_NAME = "OM4_wetmask"
ZARR24_GRID_NAME = "Grid_New.nc"


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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


def resolve_samudra24_code_dir(
    extra: dict[str, Any] | None = None,
    *,
    required: bool = True,
) -> str | None:
    """Locate the pinned `M2LInES/Samudra@85474ae6` source tree (`src/train_3D.py` + `submitit_hydra.py`)."""
    candidates: list[str] = []
    env_code = (os.environ.get("AIMIP_SAMUDRA_CODE") or "").strip()
    if env_code:
        candidates.append(env_code)
    if isinstance(extra, dict):
        ex_code = str(extra.get("samudra_code_dir") or "").strip()
        if ex_code:
            candidates.append(ex_code)
    for root in _candidate_data_roots(extra):
        candidates.append(os.path.join(root, "train-references", "samudra-om4", "source"))
        candidates.append(os.path.join(root, "code", "Samudra-2024"))

    seen: set[str] = set()
    for raw in candidates:
        if not raw:
            continue
        norm = os.path.abspath(raw)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.islink(norm):
            raise ExecutionError(f"Refusing symlinked Samudra-2024 source directory: {norm}")
        if (
            os.path.isdir(norm)
            and os.path.isfile(os.path.join(norm, "submitit_hydra.py"))
            and os.path.isfile(os.path.join(norm, "src", "train_3D.py"))
            and os.path.isfile(os.path.join(norm, SAMUDRA24_CONFIG_RELPATH))
        ):
            return norm

    if not required:
        return None
    raise ExecutionError(
        f"Pinned {SAMUDRA24_CODE_REPO}@{SAMUDRA24_CODE_COMMIT[:8]} source tree not found. "
        "Run `aimip train parity samudra-om4 --fetch-reference` on a login node or set AIMIP_SAMUDRA_CODE."
    )


def resolve_samudra24_python(
    extra: dict[str, Any] | None = None,
    *,
    code_dir: str | None = None,
) -> str:
    """Resolve the Python executable for the 2024 Samudra venv (`venv-samudra24`), refusing to fall back to `venv-emu`."""
    candidates: list[str] = []
    env_py = (os.environ.get("AIMIP_SAMUDRA24_PYTHON") or "").strip()
    if env_py:
        candidates.append(env_py)
    if isinstance(extra, dict):
        ex_py = str(extra.get("samudra24_python") or "").strip()
        if ex_py:
            candidates.append(ex_py)
    if code_dir:
        base = Path(code_dir).resolve()
        for anc in (base.parent, base.parent.parent, base.parent.parent.parent):
            candidates.append(str(anc / "venv-samudra24" / "bin" / "python"))
    for root in _candidate_data_roots(extra):
        candidates.append(os.path.join(root, "train-references", "venv-samudra24", "bin", "python"))

    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise ExecutionError(
        "Samudra-2024 training venv (`venv-samudra24`) not found; refusing to fall back to `venv-emu` "
        "(which lacks `wandb`, `hydra-submitit-launcher`, and `torch==2.12.*`). "
        "Build it on a connected node with `bash install/train-samudra24.sh --data-dir $AIMIP_DATA` "
        "or set `AIMIP_SAMUDRA24_PYTHON=/path/to/venv-samudra24/bin/python`."
    )


def load_verified_samudra24_configs(code_dir: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify SHA-256 of the pinned 2024 Samudra experiment & UNet YAML configs and return `(exp_cfg, unet_cfg)`."""
    import yaml

    exp_path = os.path.join(code_dir, SAMUDRA24_CONFIG_RELPATH)
    unet_path = os.path.join(code_dir, SAMUDRA24_UNET_CONFIG_RELPATH)
    for label, path, expected_sha in (
        ("experiment config", exp_path, SAMUDRA24_CONFIG_SHA256),
        ("unet config", unet_path, SAMUDRA24_UNET_CONFIG_SHA256),
    ):
        if os.path.islink(path):
            raise ValidationError(f"Refusing symlinked Samudra-2024 {label}: {path}")
        if not os.path.isfile(path):
            raise ConfigError(f"Samudra-2024 {label} not found: {path}", field="author_config")
        actual = sha256_file(path)
        if actual != expected_sha:
            raise ValidationError(
                f"Samudra-2024 {label} SHA-256 mismatch at {path}: expected {expected_sha}, got {actual}."
            )
    with open(exp_path, encoding="utf-8") as fh:
        exp_doc = yaml.safe_load(fh)
    with open(unet_path, encoding="utf-8") as fh:
        unet_doc = yaml.safe_load(fh)
    if not isinstance(exp_doc, dict) or not isinstance(unet_doc, dict):
        raise ValidationError(f"Malformed Samudra-2024 YAML configs under {code_dir}.")
    return exp_doc, unet_doc


def samudra24_min_samples(
    *,
    updates: int,
    batch_size: int = 4,
    steps: int = 4,
    hist: int = 1,
    n_val: int = 24,
) -> tuple[int, int]:
    """Return `(N_samples, total_times)` so 1 epoch of `data_CNN_Disk_steps` yields exactly *updates* batches
    and `init_validation_stores` (`N_local=18` on 1 GPU) has full rollout coverage."""
    n_samples = int(updates) * int(batch_size) + int(steps) * (int(hist) + 1) + int(hist)
    e_train = int(hist) + n_samples
    # 1-GPU validation uses N_local = 18 -> 9 windows of (hist+1)=2 steps -> >= 22 steps after e_train.
    n_val_eff = max(int(n_val), 24)
    total_times = e_train + n_val_eff + 4
    return n_samples, total_times


def build_samudra24_hydra_overrides(
    *,
    output_dir: str,
    nets_dir: str,
    data_dir: str,
    run_name: str,
    epochs: int,
    rand_seed: int,
    n_samples: int,
    n_val: int = 24,
    num_workers: int = 0,
    resume_ckpt_path: str | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    t_period: int = SAMUDRA24_RELEASE_T,
    data_zarr: str = ZARR24_DATA_NAME,
    data_means_zarr: str = ZARR24_MEANS_NAME,
    data_stds_zarr: str = ZARR24_STDS_NAME,
    wet_file: str = ZARR24_WET_NAME,
    grid_file: str = ZARR24_GRID_NAME,
    include_hydra_run_dir: bool = True,
    hydra_run_dir: str | None = None,
) -> list[str]:
    """Build Hydra overrides for `submitit_hydra.py` matching the released `samudra_thermo_dynamic_seed1.pt` run."""
    bs = int(SAMUDRA24_RELEASE_OVERRIDES["batch_size"] if batch_size is None else batch_size)
    ch_w = ",".join(str(int(c)) for c in SAMUDRA24_RELEASE_OVERRIDES["unet.ch_width"])
    ov: list[str] = [
        "compute=local",
        "exp=train_unet_global_3D_all_hfds_anom_1975",
        f"name='{run_name}'",
        f"output_dir='{output_dir}'",
        f"experiment_dir='{output_dir}'",
        f"nets_dir='{nets_dir}'",
        f"data_dir='{data_dir}'",
        f"data_zarr='{data_zarr}'",
        f"data_means_zarr='{data_means_zarr}'",
        f"data_stds_zarr='{data_stds_zarr}'",
        f"wet_file='{wet_file}'",
        f"grid_file='{grid_file}'",
        f"region={SAMUDRA24_RELEASE_OVERRIDES['region']}",
        f"hist={int(SAMUDRA24_RELEASE_OVERRIDES['hist'])}",
        f"batch_size={bs}",
        f"scheduler={'True' if SAMUDRA24_RELEASE_OVERRIDES['scheduler'] else 'False'}",
        f"unet.ch_width=[{ch_w}]",
        f"T={int(t_period)}",
        f"epochs={int(epochs)}",
        f"rand_seed={int(rand_seed)}",
        f"num_workers={int(num_workers)}",
        f"N_samples={int(n_samples)}",
        f"N_val={int(n_val)}",
        "wandb.mode=disabled",
    ]
    if resume_ckpt_path is not None:
        ov.append(f"resume_ckpt_path='{resume_ckpt_path}'")
    else:
        ov.append("resume_ckpt_path=null")
    if lr is not None:
        ov.append(f"lr={repr(float(lr))}")
    if include_hydra_run_dir:
        ov.append(f"hydra.run.dir='{hydra_run_dir or output_dir}'")
    return ov


def build_samudra24_aimip_overrides(
    plan: dict[str, Any],
    *,
    code_dir: str,
    zarr24_dir: str,
    zarr_meta: dict[str, Any],
    init_epoch: int,
    init_ckpt_path: str | None,
    t_period: int = SAMUDRA24_RELEASE_T,
) -> list[str]:
    """Build the exact Hydra override list our `_train_2024` backend composes from *plan*."""
    s = plan["schedule"]
    exp = Path(plan["run_dir"]) / EXPERIMENT_SUBDIR
    nets_dir = exp / "saved_nets"
    seed = int(s["seed"])
    updates_per_epoch = int(s.get("batches_per_epoch") or 1)
    batch_size = int(s["batch_size"])
    n_samples = int(
        zarr_meta.get("zarr24_n_samples")
        or samudra24_min_samples(updates=updates_per_epoch, batch_size=batch_size)[0]
    )
    n_val = int(zarr_meta.get("zarr24_n_val") or 24)
    total_end_epoch = int(init_epoch) + int(s["epochs"])
    exp_doc, _ = load_verified_samudra24_configs(code_dir)
    release_lr = float(exp_doc["lr"])
    plan_lr = float(s["lr"])
    lr_override = None if math.isclose(plan_lr, release_lr, rel_tol=1e-12, abs_tol=0.0) else plan_lr
    return build_samudra24_hydra_overrides(
        output_dir=str(exp),
        nets_dir=str(nets_dir),
        data_dir=zarr24_dir,
        run_name="aimip-samudra24",
        epochs=total_end_epoch,
        rand_seed=seed,
        n_samples=n_samples,
        n_val=n_val,
        num_workers=int(s.get("num_data_workers") or 0),
        resume_ckpt_path=init_ckpt_path,
        batch_size=batch_size,
        lr=lr_override,
        t_period=int(t_period),
        include_hydra_run_dir=False,
    )


def build_samudra24_audit_config(
    exp_cfg: dict[str, Any],
    unet_cfg: dict[str, Any],
    *,
    apply_release_overrides: bool = False,
    output_dir: str | None = None,
    nets_dir: str | None = None,
    data_dir: str | None = None,
    data_zarr: str | None = None,
    data_means_zarr: str | None = None,
    data_stds_zarr: str | None = None,
    wet_file: str | None = None,
    grid_file: str | None = None,
    epochs: int | None = None,
    t_period: int | None = None,
    rand_seed: int | None = None,
    num_workers: int | None = None,
    n_samples: int | None = None,
    n_val: int | None = None,
    resume_ckpt_path: str | None = None,
) -> dict[str, Any]:
    """Compose a resolved, JSON-serializable audit dictionary for `diff_configs` against `85474ae6` YAML defaults."""
    cfg = copy.deepcopy(exp_cfg)
    cfg.pop("defaults", None)
    unet = copy.deepcopy(unet_cfg)
    unet.pop("defaults", None)
    cfg["unet"] = unet
    if apply_release_overrides:
        cfg["batch_size"] = int(SAMUDRA24_RELEASE_OVERRIDES["batch_size"])
        cfg["epochs"] = int(SAMUDRA24_RELEASE_OVERRIDES["epochs"])
        cfg["hist"] = int(SAMUDRA24_RELEASE_OVERRIDES["hist"])
        cfg["rand_seed"] = int(SAMUDRA24_RELEASE_OVERRIDES["rand_seed"])
        cfg["region"] = str(SAMUDRA24_RELEASE_OVERRIDES["region"])
        cfg["scheduler"] = bool(SAMUDRA24_RELEASE_OVERRIDES["scheduler"])
        # src/train_3D.py:98,191-204 auto-adjusts ch_width[0] 157->158 and n_out 77->154 for hist=1.
        widths = list(SAMUDRA24_RELEASE_OVERRIDES["unet.ch_width"])
        widths[0] = (int(cfg["hist"]) + 1) * len(SAMUDRA_STATE_VARS) + len(SAMUDRA_BOUNDARY_VARS)
        cfg["unet"]["ch_width"] = widths
        cfg["unet"]["n_out"] = (int(cfg["hist"]) + 1) * len(SAMUDRA_STATE_VARS)
        cfg["T"] = SAMUDRA24_RELEASE_T
    else:
        cfg["T"] = int(cfg["epochs"])

    if output_dir is not None:
        cfg["output_dir"] = str(output_dir)
    if nets_dir is not None:
        cfg["nets_dir"] = str(nets_dir)
    if data_dir is not None:
        cfg["data_dir"] = str(data_dir)
    if data_zarr is not None:
        cfg["data_zarr"] = str(data_zarr)
    if data_means_zarr is not None:
        cfg["data_means_zarr"] = str(data_means_zarr)
    if data_stds_zarr is not None:
        cfg["data_stds_zarr"] = str(data_stds_zarr)
    if wet_file is not None:
        cfg["wet_file"] = str(wet_file)
    if grid_file is not None:
        cfg["grid_file"] = str(grid_file)
    if epochs is not None:
        cfg["epochs"] = int(epochs)
    if t_period is not None:
        cfg["T"] = int(t_period)
    if rand_seed is not None:
        cfg["rand_seed"] = int(rand_seed)
    if num_workers is not None:
        cfg["num_workers"] = int(num_workers)
    if n_samples is not None:
        cfg["N_samples"] = int(n_samples)
    if n_val is not None:
        cfg["N_val"] = int(n_val)
    if resume_ckpt_path is not None:
        cfg["resume_ckpt_path"] = str(resume_ckpt_path)
    return cfg


def is_valid_samudra24_data_dir(data_dir: str | Path) -> bool:
    """Return True if *data_dir* contains all 5 2024 Samudra `train_3D.py` inputs."""
    p = Path(data_dir)
    return (
        (p / ZARR24_DATA_NAME).is_dir()
        and (p / ZARR24_MEANS_NAME).is_dir()
        and (p / ZARR24_STDS_NAME).is_dir()
        and (p / ZARR24_WET_NAME).is_dir()
        and (p / ZARR24_GRID_NAME).is_file()
    )


def resolve_staged_samudra24_data_dir(extra: dict[str, Any] | None = None) -> str | None:
    """Locate an already-staged 2024 OSN OM4 Zarr slice (if present)."""
    candidates: list[str] = []
    env_dir = (os.environ.get("AIMIP_SAMUDRA_DATA_DIR") or "").strip()
    if env_dir:
        candidates.append(env_dir)
    if isinstance(extra, dict):
        ex_dir = str(extra.get("samudra_data_dir") or "").strip()
        if ex_dir:
            candidates.append(ex_dir)
    for root in _candidate_data_roots(extra):
        candidates.append(os.path.join(root, "samudra-om4-2024-slice"))
        candidates.append(os.path.join(root, "train-references", "samudra-om4", "data-slice"))
    for cand in candidates:
        if cand and is_valid_samudra24_data_dir(cand):
            return os.path.abspath(cand)
    return None


def _write_zarr_v2(ds: Any, target: Path) -> None:
    """Write an xarray Dataset atomically as Zarr v2 (`zarr<3` compatible)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=str(target.parent)))
    try:
        try:
            ds.to_zarr(str(tmp), mode="w", zarr_format=2)
        except TypeError:
            ds.to_zarr(str(tmp), mode="w")
        if target.exists():
            shutil.rmtree(target)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def stage_osn_om4_slice(
    out_dir: str | Path,
    *,
    n_times: int = 60,
    start_index: int = 0,
    osn_endpoint: str = SAMUDRA24_OSN_ENDPOINT,
    bucket_prefix: str = SAMUDRA24_OSN_BUCKET_PREFIX,
) -> dict[str, Any]:
    """Materialize a contiguous time slice of the public 2024 OSN OM4 store in the exact `train_3D.py` layout.

    Maps OM4's `wetmask` coordinate into `OM4_wetmask` (Zarr, single var `wetmask(lev, y, x)`) and OM4's
    `areacello` coordinate into `Grid_New.nc` (NetCDF, single var `area_C(yu_ocean, xu_ocean)`), matching
    `src/train_3D.py:145,332` without patching the authors' code.
    """
    import numpy as np
    import s3fs
    import xarray as xr

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": osn_endpoint})
    om4_full = xr.open_zarr(fs.get_mapper(f"{bucket_prefix}/OM4"))
    means_ds = xr.open_zarr(fs.get_mapper(f"{bucket_prefix}/OM4_means")).load()
    stds_ds = xr.open_zarr(fs.get_mapper(f"{bucket_prefix}/OM4_stds")).load()

    end_index = int(start_index) + int(n_times)
    om4_slice = om4_full.isel(time=slice(int(start_index), end_index)).load()

    _write_zarr_v2(om4_slice, out_root / ZARR24_DATA_NAME)
    _write_zarr_v2(means_ds, out_root / ZARR24_MEANS_NAME)
    _write_zarr_v2(stds_ds, out_root / ZARR24_STDS_NAME)

    wet_vals = np.asarray(om4_slice["wetmask"].to_numpy(), dtype=np.float32)
    lev_vals = np.asarray(om4_slice["lev"].to_numpy(), dtype=np.float64)
    wet_ds = xr.Dataset(
        {"wetmask": (("lev", "y", "x"), wet_vals)},
        coords={
            "lev": lev_vals,
            "y": om4_slice["y"].to_numpy(),
            "x": om4_slice["x"].to_numpy(),
        },
    )
    _write_zarr_v2(wet_ds, out_root / ZARR24_WET_NAME)

    area_vals = np.asarray(om4_slice["areacello"].to_numpy(), dtype=np.float32)
    grid_ds = xr.Dataset(
        {"area_C": (("yu_ocean", "xu_ocean"), area_vals)},
        coords={
            "yu_ocean": om4_slice["y"].to_numpy(),
            "xu_ocean": om4_slice["x"].to_numpy(),
        },
    )
    tmp_nc = out_root / f".{ZARR24_GRID_NAME}.tmp"
    grid_ds.to_netcdf(str(tmp_nc))
    os.replace(tmp_nc, out_root / ZARR24_GRID_NAME)

    meta = {
        "source": f"s3://{bucket_prefix} ({osn_endpoint})",
        "data_dir": str(out_root),
        "start_index": int(start_index),
        "n_times": int(om4_slice.sizes["time"]),
        "time_start": str(om4_slice["time"].values[0]),
        "time_end": str(om4_slice["time"].values[-1]),
        "wet_mapping": "OM4.coords['wetmask'] -> OM4_wetmask/wetmask(lev, y, x)",
        "grid_mapping": "OM4.coords['areacello'] -> Grid_New.nc/area_C(yu_ocean, xu_ocean)",
    }
    _write_json(out_root / "slice-meta.json", meta)
    return meta


def _write_synthetic_zarr24(out_dir: Path, *, seed: int, n_times: int) -> dict[str, Any]:
    """Write a self-contained synthetic dataset in the exact 2024 `train_3D.py` Zarr + `Grid_New.nc` layout."""
    import numpy as np
    import xarray as xr

    zroot = out_dir / ZARR24_SUBDIR
    zroot.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    n_lev = len(SAMUDRA_DEPTH_METERS)
    lev = np.asarray(SAMUDRA_DEPTH_METERS, dtype=np.float64)
    y = np.linspace(-89.5, 89.5, GRID[0], dtype=np.float64)
    x = np.linspace(0.5, 359.5, GRID[1], dtype=np.float64)
    times = np.array(
        [np.datetime64("1975-01-03T12:00:00", "ns") + np.timedelta64(5 * i, "D") for i in range(n_times)]
    )

    mask = np.ones((n_lev, *GRID), dtype=np.float32)
    for lvl in range(n_lev):
        mask[lvl, :, : 1 + lvl] = 0.0
    areacello = (np.cos(np.deg2rad(y))[:, None] * np.ones((1, GRID[1]), dtype=np.float32) * 1.0e10).astype(np.float32)

    all_vars = (*SAMUDRA_STATE_VARS, *SAMUDRA_BOUNDARY_VARS)
    data_vars: dict[str, Any] = {}
    means_vars: dict[str, Any] = {}
    stds_vars: dict[str, Any] = {}
    for name in all_vars:
        m = mask[level_of(name)]
        arr = (0.1 * rng.standard_normal((n_times, *GRID), dtype=np.float32) * m).astype(np.float32)
        arr = np.where(m > 0.5, arr, np.nan).astype(np.float32)
        data_vars[name] = (("time", "y", "x"), arr)
        means_vars[name] = ((), np.float32(0.0))
        stds_vars[name] = ((), np.float32(1.0))

    om4_ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": times,
            "y": y,
            "x": x,
            "lev": lev,
            "wetmask": (("lev", "y", "x"), mask),
            "areacello": (("y", "x"), areacello),
        },
    )
    _write_zarr_v2(om4_ds, zroot / ZARR24_DATA_NAME)
    _write_zarr_v2(xr.Dataset(means_vars), zroot / ZARR24_MEANS_NAME)
    _write_zarr_v2(xr.Dataset(stds_vars), zroot / ZARR24_STDS_NAME)
    _write_zarr_v2(
        xr.Dataset({"wetmask": (("lev", "y", "x"), mask)}, coords={"lev": lev, "y": y, "x": x}),
        zroot / ZARR24_WET_NAME,
    )
    grid_ds = xr.Dataset({"area_C": (("yu_ocean", "xu_ocean"), areacello)}, coords={"yu_ocean": y, "xu_ocean": x})
    tmp_nc = zroot / f".{ZARR24_GRID_NAME}.tmp"
    grid_ds.to_netcdf(str(tmp_nc))
    os.replace(tmp_nc, zroot / ZARR24_GRID_NAME)
    return {
        "zarr24_dir": str(zroot),
        "zarr24_times": int(n_times),
        "zarr24_source": "synthetic",
    }


def _split_file(part):
    root = Path(part["path"])
    paths = [p for p in root.iterdir() if fnmatch.fnmatchcase(p.name, part["file_pattern"])]
    if len(paths) != 1 or paths[0].is_symlink() or not paths[0].is_file():
        raise ConfigError(f"Expected one regular OM4 NetCDF trajectory in {root}.")
    return paths[0]


def plan_extra(spec, init_mode, opts):
    s = opts["schedule"]
    if opts["resources"]["nodes"] != 1 or opts["resources"]["gpus_per_node"] != 1 or s["amp"]:
        raise ConfigError("OM4 training requires one GPU and FP32.")
    if spec.timestep_hours != 120 or s["n_forward_steps"] % 2:
        raise ConfigError("OM4 predicts pairs of five-day states; use an even --n-forward-steps.")
    for part in opts["data"].values():
        if part.get("subset"):
            raise ConfigError("Supply separate five-day OM4 NetCDF trajectories for train and validation.")
        if part["engine"] == "netcdf4":
            if part["kind"] != "synthetic":
                _split_file(part)
        elif part["engine"] == "zarr" and part["kind"] != "synthetic" and is_valid_samudra24_data_dir(part["path"]):
            pass
        else:
            raise ConfigError(
                "Supply separate five-day OM4 NetCDF trajectories for train and validation "
                f"(or a complete 2024 Samudra Zarr directory containing {ZARR24_DATA_NAME}, "
                f"{ZARR24_MEANS_NAME}, {ZARR24_STDS_NAME}, {ZARR24_WET_NAME}, and {ZARR24_GRID_NAME})."
            )
    data_root = str((opts.get("registry_inputs") or {}).get("data_dir") or "").strip() or None
    probe_extra = {"data_root": data_root} if data_root else None
    code_dir = resolve_samudra24_code_dir(probe_extra, required=False)
    cfg_path = os.path.join(code_dir, SAMUDRA24_CONFIG_RELPATH) if code_dir else None
    if code_dir is not None:
        load_verified_samudra24_configs(code_dir)
    is_synthetic_smoke = bool(opts.get("smoke")) and (opts["data"].get("train") or {}).get("kind") == "synthetic"
    staged_data = resolve_staged_samudra24_data_dir(probe_extra) if is_synthetic_smoke else None
    return {"history": 2, "days_per_step": 5, "grid_yx": list(GRID),
            "depths_m": list(SAMUDRA_DEPTH_METERS), "state_variables": list(SAMUDRA_STATE_VARS),
            "boundary_variables": list(SAMUDRA_BOUNDARY_VARS), "widths": list(SAMUDRA_CH_WIDTH),
            "dilations": list(SAMUDRA_DILATION), "output_channels": SAMUDRA_N_OUT,
            "precision": "fp32", "max_grad_norm": 1.0, "optimizer": "Adam",
            "scheduler": "CosineAnnealingWarmRestarts",
            "train_drop_last": True, "validation_forward_steps": 2,
            "loss": "sum of channel-mean MSE across predicted pairs",
            "trainer_pin": SAMUDRA24_TRAINER_PIN,
            "data_root": data_root,
            "samudra_code_dir": code_dir,
            "samudra_config_path": cfg_path,
            "samudra_config_sha256": SAMUDRA24_CONFIG_SHA256,
            "samudra_data_dir": staged_data,
            "release_overrides": copy.deepcopy(SAMUDRA24_RELEASE_OVERRIDES),
            "input_format": "OM4 five-day Julian NetCDF / 2024 train_3D.py Zarr (OM4 + OM4_means + OM4_stds + OM4_wetmask + Grid_New.nc)"}


def _isolated_aimip_pythonpath(run_dir: str | Path, *, pkg_dir: Path | None = None) -> str:
    """Create `<run_dir>/train-state/pyshim` exposing ONLY `aimip` (never sibling site-packages)."""
    aimip_pkg = (pkg_dir or Path(__file__).resolve().parents[1]).resolve()
    state_root = Path(run_dir) / STATE_DIR
    if state_root.is_symlink():
        raise ValidationError(f"refusing symlinked {state_root}")
    state_root.mkdir(parents=True, mode=0o755, exist_ok=True)
    os.chmod(state_root, 0o755)
    shim_dir = state_root / "pyshim"
    if shim_dir.is_symlink():
        raise ValidationError(f"refusing symlinked {shim_dir}")
    shim_dir.mkdir(mode=0o755, exist_ok=True)
    os.chmod(shim_dir, 0o755)
    link = shim_dir / "aimip"
    if link.is_symlink():
        if os.readlink(link) == str(aimip_pkg):
            return str(shim_dir)
        link.unlink()
    elif link.exists():
        raise ValidationError(f"refusing non-symlink entry at {link}")
    tmp_link = shim_dir / f".aimip.{os.getpid()}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    os.symlink(str(aimip_pkg), str(tmp_link))
    os.replace(tmp_link, link)
    return str(shim_dir)


def trainer_argv(plan, segment):
    py = resolve_samudra24_python(plan.get("backend_extra"))
    cfg_path = os.path.join(plan["run_dir"], CONFIG_FILE)
    aimip_src = _isolated_aimip_pythonpath(plan["run_dir"])
    return [py, "-B", "-s", "-m", "aimip.train_backends.samudra", cfg_path], {
        "PYTHONPATH": aimip_src,
        "PYTHONNOUSERSITE": "1",
    }


def write_synthetic(plan, out_dir):
    import netCDF4
    import numpy as np

    s = plan["schedule"]
    extra = plan.get("backend_extra") or {}
    out_root = Path(out_dir)
    summary: dict[str, Any] = {"grid_yx": list(GRID), "days_per_step": 5}
    for index, label in enumerate(("train", "valid")):
        root = out_root / label
        root.mkdir(parents=True, exist_ok=True)
        batches = (s["batches_per_epoch"] or 1) if label == "train" else 1
        count = s["batch_size"] * batches + 1 + s["n_forward_steps"]
        rng = np.random.default_rng(s["seed"] + index)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with netCDF4.Dataset(path, "w") as ds:
                ds.aimip_normalization = "OM4-standardized"
                ds.description = "Synthetic normalized fields and synthetic depth-dependent wet mask."
                for name, size in zip(("time", "lev", "y", "x"), (count, len(SAMUDRA_DEPTH_METERS), *GRID)):
                    ds.createDimension(name, size)
                time = ds.createVariable("time", "i4", ("time",))
                time.calendar = "julian"
                time.units = f"days since {2000 + 10 * index}-01-01"
                time[:] = 5 * np.arange(count)
                ds.createVariable("lev", "f4", ("lev",))[:] = SAMUDRA_DEPTH_METERS
                mask = np.ones((len(SAMUDRA_DEPTH_METERS), *GRID), dtype="u1")
                for level in range(len(mask)):
                    mask[level, :, :1 + level] = 0
                ds.createVariable("wetmask", "u1", ("lev", "y", "x"))[:] = mask
                for name in (*SAMUDRA_STATE_VARS, *SAMUDRA_BOUNDARY_VARS):
                    var = ds.createVariable(name, "f4", ("time", "y", "x"))
                    for i in range(count):
                        var[i] = 0.1 * rng.standard_normal(GRID, dtype=np.float32) * mask[level_of(name)]
            os.replace(path, root / "data.nc")
        finally:
            path.unlink(missing_ok=True)
        summary[label + "_times"] = count

    # Also prepare (or bind pre-staged OSN) 2024 train_3D.py Zarr layout when 2024 code or staged data is present.
    staged = resolve_staged_samudra24_data_dir(extra)
    code_dir = resolve_samudra24_code_dir(extra, required=False)
    if staged is not None or code_dir is not None:
        updates_needed = int(s.get("batches_per_epoch") or 1)
        n_samples, min_times = samudra24_min_samples(
            updates=updates_needed,
            batch_size=int(s["batch_size"]),
            steps=4,
            hist=int(SAMUDRA24_RELEASE_OVERRIDES["hist"]),
        )
        if staged is not None:
            summary["zarr24_dir"] = staged
            summary["zarr24_source"] = "osn-staged"
            summary["zarr24_n_samples"] = n_samples
            summary["zarr24_min_times"] = min_times
        else:
            zinfo = _write_synthetic_zarr24(out_root, seed=int(s["seed"]), n_times=max(min_times, 60))
            summary.update(zinfo)
            summary["zarr24_n_samples"] = n_samples
            summary["zarr24_min_times"] = min_times
    return summary


@contextmanager
def _trajectory(part):
    import netCDF4
    import numpy as np

    with netCDF4.Dataset(_split_file(part)) as ds:
        if (getattr(ds, "aimip_normalization", "") != "OM4-standardized"
                or tuple(len(ds.dimensions[k]) for k in ("y", "x")) != GRID
                or not np.array_equal(ds["lev"][:], SAMUDRA_DEPTH_METERS)
                or ds["wetmask"].dimensions != ("lev", "y", "x")):
            raise ConfigError("OM4 requires standardized fields on the native 180×360 grid and 19 depths.")
        t = ds["time"]
        if t.dimensions != ("time",) or getattr(t, "calendar", "") != "julian":
            raise ConfigError("OM4 time must use the Julian calendar.")
        dates = netCDF4.num2date(t[:], t.units, calendar=t.calendar)
        for a, b in zip(dates, dates[1:]):
            leap_boundary = (a.month, a.day) == (12, 28) and julian_is_leap(a.year)
            if b - a != datetime.timedelta(days=5) and not (
                leap_boundary and (b.year, b.month, b.day) == (a.year + 1, 1, 3)
                and b - a == datetime.timedelta(days=6)
            ):
                raise ConfigError("OM4 trajectory must have consecutive five-day timestamps, except for the "
                                  "six-day December 28 to January 3 transition at Julian leap-year end.")
        mask = np.ma.filled(ds["wetmask"][:].astype("f4"), np.nan)
        if not np.isin(mask, (0, 1)).all() or not mask.any(axis=(1, 2)).all():
            raise ConfigError("OM4 wetmask must have binary values and wet cells at each depth.")
        for name in (*SAMUDRA_STATE_VARS, *SAMUDRA_BOUNDARY_VARS):
            if name not in ds.variables or ds[name].dimensions != ("time", "y", "x"):
                raise ConfigError(f"OM4 field {name} must have dimensions (time,y,x).")
        yield ds, mask


def _block(ds, mask, names, first, count, device):
    import numpy as np
    import torch

    fields = np.empty((count, len(names), *GRID), dtype="f4")
    for j, name in enumerate(names):
        values = np.ma.filled(ds[name][first:first + count].astype("f4"), np.nan)
        if len(values) != count:
            raise ConfigError("OM4 window extends past the trajectory.")
        fields[:, j] = np.where(mask[level_of(name)], values, 0)
        if not np.isfinite(fields[:, j]).all():
            raise ConfigError(f"Nonfinite standardized OM4 data at a wet cell in {name}.")
    return torch.from_numpy(fields.reshape(-1, *GRID)).to(device)


def _construct(mask, device):
    import numpy as np
    import torch

    wet = np.stack([mask[level_of(name)] for name in SAMUDRA_STATE_VARS] * 2)
    return build_samudra_unet(torch.from_numpy(wet).to(device)).to(device)


def _load_model(model, path, digest):
    """Prove identity after loading, including BatchNorm and activation buffers."""
    from ..safe_pickle import torch_load_verified

    payload = torch_load_verified(str(path), digest, map_location="cpu", weights_only=True,
                                  label="OM4 checkpoint")
    raw = payload.get("model", payload)
    state = {k.removeprefix("module."): tensor for k, tensor in raw.items()}
    if len(state) != len(raw):
        raise ExecutionError("Duplicate OM4 keys after removing the distributed-training prefix.")
    model.load_state_dict(state, strict=True)
    for name, actual in model.state_dict().items():
        expected = state[name]
        if actual.dtype != expected.dtype or _digest(actual) != _digest(expected):
            raise ExecutionError(f"OM4 checkpoint tensor differs after loading: {name}")
    return len(state)


def _window(model, ds, mask, starts, steps, device, *, score):
    import torch

    def read(names, offset, count):
        return torch.stack([_block(ds, mask, names, start + offset, count, device) for start in starts])

    states = read(SAMUDRA_STATE_VARS, 0, 2)
    loss = 0.0
    for offset in range(0, steps, 2):
        boundary = read(SAMUDRA_BOUNDARY_VARS, offset + 1, 1)
        states = model(torch.cat((states, boundary), dim=1))
        if tuple(states.shape) != (len(starts), SAMUDRA_N_OUT, *GRID) or not states.isfinite().all():
            raise ExecutionError(f"Invalid raw OM4 output for forecast days {5*(offset+1)} and {5*(offset+2)}.")
        if score:
            target = read(SAMUDRA_STATE_VARS, offset + 2, 2)
            loss = loss + (states - target).square().mean(dim=(0, 2, 3)).mean()
    return loss


class _GracefulStop(Exception):
    """Internal control-flow signal raised after writing a mid-epoch SIGTERM restart file."""


def _register_samudra24_resolvers() -> None:
    """Register the exact OmegaConf resolvers used by `M2LInES/Samudra@85474ae6` `submitit_hydra.py:72-86`."""
    import numpy as np
    from omegaconf import OmegaConf

    resolvers = {
        "prod": lambda *a: np.prod(a).item(),
        "replace_slash": lambda s: str(s).replace("/", "."),
        "join_path": lambda *a: os.path.join(*[str(x) for x in a]),
        "join_overlays": lambda *a: ",".join(filter(None, a)),
        "limit_path_length": lambda s: str(s)[:255],
    }
    for name, fn in resolvers.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)


def _optimizer_step_from_state(opt_state: Any) -> int | None:
    if not isinstance(opt_state, dict):
        return None
    st = opt_state.get("state")
    if not isinstance(st, dict) or not st:
        return None
    steps = {
        int(v["step"].item() if hasattr(v["step"], "item") else v["step"])
        for v in st.values()
        if isinstance(v, dict) and "step" in v
    }
    return max(steps) if steps else None


def _train_2024(plan: dict[str, Any], *, code_dir: str, zarr24_dir: str, zarr_meta: dict[str, Any]) -> int:
    """Train `samudra-om4` directly via a thin subclass of `M2LInES/Samudra@85474ae6` `src/train_3D.py:Trainer`."""
    import torch
    import torch.distributed as dist

    s = plan["schedule"]
    extra = plan.get("backend_extra") or {}
    root = Path(plan["run_dir"])
    exp = root / EXPERIMENT_SUBDIR
    ckdir = exp / "training_checkpoints"
    nets_dir = exp / "saved_nets"
    ckdir.mkdir(parents=True, exist_ok=True)
    nets_dir.mkdir(parents=True, exist_ok=True)
    restart = ckdir / "ckpt.tar"
    best_restart = ckdir / "best_ckpt.tar"
    seed = int(s["seed"])
    sig_marker = root / STATE_DIR / "epoch-boundary-signal.json"
    if sig_marker.is_file():
        sig_marker.unlink()

    if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
        from ..train_parity import enable_torch_determinism

        enable_torch_determinism(
            seed=int(os.environ.get("AIMIP_PARITY_SEED", str(seed))),
            warn_only=(os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1"),
        )

    load_verified_samudra24_configs(code_dir)

    stop = {"requested": False}

    def request_stop(_signum: int, _frame: Any) -> None:
        stop["requested"] = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def log(line: str) -> None:
        with open(exp / "out.log", "a", encoding="utf-8") as out:
            print(line, file=out)
        print(line, flush=True)

    # Verify initial checkpoint BEFORE seeding / trainer setup so RNG matches authors' submitit_hydra.py.
    init_mode = str(plan["init"]["mode"])
    init_ckpt_path: str | None = None
    init_state_ref: dict[str, Any] | None = None
    init_epoch = 0
    init_opt_step: int | None = None
    release_overrides_from_ckpt: dict[str, Any] | None = None
    if init_mode == "checkpoint":
        from ..safe_pickle import torch_load_verified

        init_ckpt_path = str(plan["init"]["checkpoint_path"])
        payload = torch_load_verified(
            init_ckpt_path,
            str(plan["init"]["checkpoint_sha256"]),
            map_location="cpu",
            weights_only=True,
            label="OM4 checkpoint",
        )
        # The release-run check applies to the published checkpoint only; a caller-owned --checkpoint
        # (another run of the authors' trainer) keeps its own wandb_name and is not held to the release values.
        if plan["init"].get("checkpoint_source") == "published":
            release_overrides_from_ckpt = verify_release_overrides(payload)
        raw = payload.get("model", payload)
        init_state_ref = {k.removeprefix("module."): v for k, v in raw.items()}
        init_epoch = int(payload.get("epoch", 0))
        init_opt_step = _optimizer_step_from_state(payload.get("optimizer"))
        del payload

    # Single-GPU DDP env for src/utils/dist_utils.py:init_distributed_mode (avoids Slurm env collisions).
    os.environ["BASE_OE_DIR"] = str(exp)
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_pick_free_port())
    os.environ["WANDB_MODE"] = "disabled"

    src_dir = os.path.join(code_dir, "src")
    for p in (src_dir, code_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import hydra
    import src.train_3D as _sam_train_3d
    from src.train_3D import Trainer as AuthorsTrainer

    _register_samudra24_resolvers()

    t_period = int(release_overrides_from_ckpt["epochs"]) if release_overrides_from_ckpt else SAMUDRA24_RELEASE_T
    total_end_epoch = init_epoch + int(s["epochs"])
    overrides = build_samudra24_aimip_overrides(
        plan,
        code_dir=code_dir,
        zarr24_dir=zarr24_dir,
        zarr_meta=zarr_meta,
        init_epoch=init_epoch,
        init_ckpt_path=init_ckpt_path,
        t_period=t_period,
    )

    with hydra.initialize_config_dir(version_base=None, config_dir=os.path.join(code_dir, "configs")):
        cfg = hydra.compose(config_name="conf", overrides=overrides)

    progress = {"epoch": 0, "num_batches_seen": 0, "current_epoch_num_batches_seen": 0, "samudra_epoch": init_epoch}
    best = {"loss": math.inf}

    class _AimipSamudra24Trainer(AuthorsTrainer):  # type: ignore[valid-type,misc]
        """Thin subclass of `M2LInES/Samudra@85474ae6` `src/train_3D.py:Trainer` adding only atomic
        epoch-boundary restart-by-rename, per-step `out.log` logging, segment capping, and SIGTERM hooks.

        Authors' `src/train_3D.py:Trainer` checkpoints at epoch boundaries only (`save_checkpoint(epoch)` at
        the end of each epoch) and resumes from `ckpt['epoch'] + 1`. To keep counters, RNG, and DistributedSampler
        data order identical to the authors' trainer, mid-epoch signals stop without overwriting `ckpt.tar`, so
        resume restarts the interrupted epoch cleanly from batch 0 of the last completed epoch boundary.
        """

        def _aimip_trainable_names(self) -> list[str]:
            return [n for n, p in self.model.module.named_parameters() if p.requires_grad]

        def _aimip_payload(self) -> dict[str, Any]:
            return {
                "format": FORMAT,
                "plan_digest": plan["digest"],
                "epoch": int(progress["epoch"]),
                "samudra_epoch": int(progress["samudra_epoch"]),
                "num_batches_seen": int(progress["num_batches_seen"]),
                "current_epoch_num_batches_seen": int(progress["current_epoch_num_batches_seen"]),
                "model": {k: v.detach().cpu() for k, v in self.model.module.state_dict().items()},
                "optimization": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                "trainable_names": self._aimip_trainable_names(),
                "best_validation_loss": float(best["loss"]),
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
            }

        def train_one_epoch(self, epoch: int):
            # Patch the exact MetricLogger class bound in src/train_3D.py (imported as utils.train_utils.MetricLogger).
            orig_update = _sam_train_3d.MetricLogger.update
            iters = len(self.train_loader)

            def _observed_update(ml_self: Any, n: int = 1, **kw: Any) -> None:
                orig_update(ml_self, n=n, **kw)
                if "loss" in kw and kw["loss"] is not None:
                    val = float(kw["loss"].item() if hasattr(kw["loss"], "item") else kw["loss"])
                    step_num = progress["num_batches_seen"] + 1
                    if not math.isfinite(val):
                        raise ExecutionError(f"Nonfinite OM4 loss at update {step_num}.")
                    progress["num_batches_seen"] = step_num
                    progress["current_epoch_num_batches_seen"] += 1
                    log(f"Step {step_num}: loss={repr(val)}")
                    last_of_epoch = progress["current_epoch_num_batches_seen"] >= iters
                    if stop["requested"] and not last_of_epoch:
                        log(
                            f"Stopped on signal mid-epoch after update {step_num}; authors' Samudra Trainer "
                            "checkpoints at epoch boundaries only, so resume restarts this epoch from the "
                            "last completed epoch boundary."
                        )
                        raise _GracefulStop()

            _sam_train_3d.MetricLogger.update = _observed_update
            try:
                return super().train_one_epoch(epoch)
            finally:
                _sam_train_3d.MetricLogger.update = orig_update

        def validate(self):
            res = super().validate()
            vloss = float(res["loss"])
            if vloss < best["loss"]:
                best["loss"] = vloss
                self._aimip_last_best = True
            log(f"Epoch {progress['epoch'] + 1}: validation loss={repr(vloss)}")
            return res

        def save_checkpoint(self, epoch: int, best: bool = False) -> None:
            super().save_checkpoint(epoch, best=best)
            progress["samudra_epoch"] = int(epoch)

    try:
        trainer = _AimipSamudra24Trainer(cfg)
        if restart.exists():
            saved = torch.load(restart, map_location="cpu", weights_only=True)
            if saved.get("format") != FORMAT or saved.get("plan_digest") != plan["digest"]:
                raise ExecutionError("OM4 restart belongs to another training plan.")
            if int(saved.get("current_epoch_num_batches_seen", 0)) != 0:
                raise ExecutionError(
                    "OM4 restart contains a partial mid-epoch state; authors' Samudra Trainer resumes at "
                    "epoch boundaries only (current_epoch_num_batches_seen must be 0)."
                )
            trainer.model.module.load_state_dict(saved["model"], strict=True)
            trainer.optimizer.load_state_dict(saved["optimization"])
            for st in trainer.optimizer.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        st[k] = v.to(device=trainer.device)
            if trainer.scheduler is not None and saved.get("scheduler") is not None:
                trainer.scheduler.load_state_dict(saved["scheduler"])
            progress["epoch"] = int(saved["epoch"])
            progress["samudra_epoch"] = int(saved.get("samudra_epoch", init_epoch + progress["epoch"]))
            progress["num_batches_seen"] = int(saved["num_batches_seen"])
            progress["current_epoch_num_batches_seen"] = 0
            best["loss"] = float(saved["best_validation_loss"])
            trainer.start_epoch = progress["samudra_epoch"] + 1
            if isinstance(saved.get("rng"), dict):
                torch.set_rng_state(saved["rng"]["torch"])
                if len(saved["rng"]["cuda"]) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
            del saved
            log(f"Resumed at update {progress['num_batches_seen']} (epoch {progress['epoch']}, samudra_epoch={trainer.start_epoch}).")
        else:
            checked = 0
            if init_state_ref is not None:
                cur_sd = trainer.model.module.state_dict()
                for name, expected in init_state_ref.items():
                    if name not in cur_sd:
                        raise ExecutionError(f"OM4 model missing checkpoint tensor: {name}")
                    actual = cur_sd[name].detach().cpu()
                    if actual.dtype != expected.dtype or _digest(actual) != _digest(expected):
                        raise ExecutionError(f"OM4 checkpoint tensor differs after loading: {name}")
                    checked += 1
            if plan["smoke"]:
                from ..train_parity import read_torch_determinism_flags

                initial = {n: _digest(p) for n, p in trainer.model.module.named_parameters() if p.requires_grad}
                _write_json(
                    root / STATE_DIR / "smoke-initial.json",
                    {
                        "trainable": initial,
                        "frozen": {},
                        "base_parameters_checked": len(initial) if checked else 0,
                        "state_tensors_verified": checked,
                        "initial_checkpoint_sha256": plan["init"]["checkpoint_sha256"] if checked else None,
                        "init_epoch": int(init_epoch),
                        "initial_opt_step": init_opt_step,
                        "release_overrides_from_checkpoint": release_overrides_from_ckpt,
                        "determinism_flags": read_torch_determinism_flags(),
                        "environment_shims": [
                            "OM4_wetmask(wetmask) and Grid_New.nc(area_C) materialized verbatim from OM4 coordinates",
                            "single-GPU env:// DDP (RANK=0, WORLD_SIZE=1) for init_distributed_mode",
                        ],
                        "samudra_config_path": os.path.join(code_dir, SAMUDRA24_CONFIG_RELPATH),
                        "samudra_config_sha256": SAMUDRA24_CONFIG_SHA256,
                    },
                )
            log(
                f"OM4 2024 Trainer initialised: {checked} verified tensors; "
                f"{len(trainer._aimip_trainable_names())} trainable; start_epoch={trainer.start_epoch}."
            )
        del init_state_ref

        seg_target = min(total_end_epoch, trainer.start_epoch + int(s["segment_epochs"]) - 1)
        cur_ep = int(trainer.start_epoch)
        while cur_ep <= seg_target:
            trainer.start_epoch = cur_ep
            trainer.epochs = cur_ep
            trainer._aimip_last_best = False
            try:
                AuthorsTrainer.run(trainer)
            except _GracefulStop:
                _write_json(
                    sig_marker,
                    {
                        "epoch": int(progress["epoch"]),
                        "num_batches_seen": int(progress["num_batches_seen"]),
                        "uncommitted_batches": int(progress["current_epoch_num_batches_seen"]),
                    },
                )
                return 0
            progress["epoch"] += 1
            progress["samudra_epoch"] = cur_ep
            progress["current_epoch_num_batches_seen"] = 0
            state_doc = trainer._aimip_payload()
            if trainer._aimip_last_best:
                _atomic_torch_save(state_doc, best_restart)
            _atomic_torch_save(state_doc, restart)
            cur_ep += 1
            if stop["requested"]:
                break
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


_SAMUDRA24_SETUP_HINT = (
    "Samudra-OM4 requires the authors' 2024 trainer (`M2LInES/Samudra@85474ae6`, `src/train_3D.py:Trainer`) "
    "and refuses to fall back to a non-author training loop. Complete setup:\n"
    "  1. Fetch the pinned source tree: `aimip train parity samudra-om4 --fetch-reference` "
    "(or set `AIMIP_SAMUDRA_CODE`).\n"
    "  2. Build the 2024 training venv: `bash install/train-samudra24.sh --data-dir $AIMIP_DATA` "
    "(or set `AIMIP_SAMUDRA24_PYTHON`).\n"
    f"  3. Point `AIMIP_SAMUDRA_DATA_DIR` at a 2024 Zarr directory containing {ZARR24_DATA_NAME}, "
    f"{ZARR24_MEANS_NAME}, {ZARR24_STDS_NAME}, {ZARR24_WET_NAME}, and {ZARR24_GRID_NAME}."
)


def _materialize_user_samudra24_store(plan: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Build or validate a run-local 2024 Samudra Zarr store strictly from `plan['data']`."""
    import numpy as np
    import xarray as xr

    data_cfg = plan.get("data") or {}
    train_part = data_cfg["train"]
    valid_part = data_cfg["valid"]
    s = plan["schedule"]
    hist = int(SAMUDRA24_RELEASE_OVERRIDES["hist"])
    batch_size = int(s["batch_size"])
    bpe = s.get("batches_per_epoch")
    min_updates = int(bpe) if bpe else 1
    min_n_samples, _ = samudra24_min_samples(updates=min_updates, batch_size=batch_size, hist=hist)
    min_val_times = 28  # N_val >= 24 plus 4 rollout steps required by train_3D.py validation

    meta_file = out_dir / "user-data-meta.json"
    if meta_file.is_file():
        cached = json.loads(meta_file.read_text(encoding="utf-8"))
        if (
            cached.get("plan_digest") == plan.get("digest")
            and cached.get("zarr24_dir")
            and is_valid_samudra24_data_dir(cached["zarr24_dir"])
        ):
            return cached

    if train_part["engine"] == "zarr" and valid_part["engine"] == "zarr":
        tr_root = os.path.realpath(train_part["path"])
        va_root = os.path.realpath(valid_part["path"])
        if not is_valid_samudra24_data_dir(tr_root) or not is_valid_samudra24_data_dir(va_root):
            raise ConfigError("User Zarr --data/--valid-data must contain complete 2024 Samudra Zarr stores.")
        if tr_root == va_root:
            with xr.open_zarr(os.path.join(tr_root, ZARR24_DATA_NAME)) as zds:
                total_t = int(zds.sizes["time"])
            if total_t < hist + min_n_samples + min_val_times:
                raise ConfigError(
                    f"OM4 Zarr store {tr_root} has {total_t} timesteps; need at least "
                    f"{hist + min_n_samples + min_val_times} for train ({hist + min_n_samples}) + validation ({min_val_times})."
                )
            n_samples = min_n_samples if bpe else (total_t - hist - min_val_times)
            meta = {
                "plan_digest": plan.get("digest"),
                "zarr24_dir": tr_root,
                "zarr24_n_samples": int(n_samples),
                "zarr24_n_val": 24,
                "zarr24_source": "user-zarr24",
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            _write_json(meta_file, meta)
            return meta

        tr_ds = xr.open_zarr(os.path.join(tr_root, ZARR24_DATA_NAME)).load()
        tr_m = xr.open_zarr(os.path.join(tr_root, ZARR24_MEANS_NAME)).load()
        tr_s = xr.open_zarr(os.path.join(tr_root, ZARR24_STDS_NAME)).load()
        va_ds = xr.open_zarr(os.path.join(va_root, ZARR24_DATA_NAME)).load()
        va_m = xr.open_zarr(os.path.join(va_root, ZARR24_MEANS_NAME)).load()
        va_s = xr.open_zarr(os.path.join(va_root, ZARR24_STDS_NAME)).load()
        if int(tr_ds.sizes["time"]) < hist + min_n_samples:
            raise ConfigError(
                f"OM4 training Zarr {tr_root} has {int(tr_ds.sizes['time'])} timesteps; need >= {hist + min_n_samples}."
            )
        if int(va_ds.sizes["time"]) < min_val_times:
            raise ConfigError(
                f"OM4 validation Zarr {va_root} has {int(va_ds.sizes['time'])} timesteps; need >= {min_val_times}."
            )
        tr_count = (hist + min_n_samples) if bpe else int(tr_ds.sizes["time"])
        va_count = int(va_ds.sizes["time"])
        all_vars = (*SAMUDRA_STATE_VARS, *SAMUDRA_BOUNDARY_VARS)
        data_vars: dict[str, Any] = {}
        means_vars: dict[str, Any] = {}
        stds_vars: dict[str, Any] = {}
        tr_wet = np.asarray(xr.open_zarr(os.path.join(tr_root, ZARR24_WET_NAME))["wetmask"].values, dtype=np.float32)
        for name in all_vars:
            m_mask = tr_wet[level_of(name)] > 0.5
            a_tr = (np.asarray(tr_ds[name].isel(time=slice(0, tr_count)).values, dtype=np.float32) - float(tr_m[name].values)) / float(tr_s[name].values)
            a_va = (np.asarray(va_ds[name].isel(time=slice(0, va_count)).values, dtype=np.float32) - float(va_m[name].values)) / float(va_s[name].values)
            cat = np.concatenate([a_tr, a_va], axis=0)
            data_vars[name] = (("time", "y", "x"), np.where(m_mask[None, :, :], cat, np.nan).astype(np.float32))
            means_vars[name] = ((), np.float32(0.0))
            stds_vars[name] = ((), np.float32(1.0))
        total_t = tr_count + va_count
        times = np.array([np.datetime64("1975-01-03T12:00:00", "ns") + np.timedelta64(5 * i, "D") for i in range(total_t)])
        y = np.asarray(tr_ds["y"].values, dtype=np.float64)
        x = np.asarray(tr_ds["x"].values, dtype=np.float64)
        lev = np.asarray(SAMUDRA_DEPTH_METERS, dtype=np.float64)
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_zarr_v2(
            xr.Dataset(data_vars=data_vars, coords={"time": times, "y": y, "x": x, "lev": lev, "wetmask": (("lev", "y", "x"), tr_wet)}),
            out_dir / ZARR24_DATA_NAME,
        )
        _write_zarr_v2(xr.Dataset(means_vars), out_dir / ZARR24_MEANS_NAME)
        _write_zarr_v2(xr.Dataset(stds_vars), out_dir / ZARR24_STDS_NAME)
        _write_zarr_v2(xr.Dataset({"wetmask": (("lev", "y", "x"), tr_wet)}, coords={"lev": lev, "y": y, "x": x}), out_dir / ZARR24_WET_NAME)
        shutil.copyfile(os.path.join(tr_root, ZARR24_GRID_NAME), out_dir / ZARR24_GRID_NAME)
        meta = {
            "plan_digest": plan.get("digest"),
            "zarr24_dir": str(out_dir),
            "zarr24_n_samples": int(tr_count - hist),
            "zarr24_n_val": int(va_count - 4),
            "zarr24_source": "user-zarr24-pair",
        }
        _write_json(meta_file, meta)
        return meta

    if train_part["engine"] != "netcdf4" or valid_part["engine"] != "netcdf4":
        raise ConfigError("OM4 --data and --valid-data must use matching engines (netcdf4 or zarr).")

    all_vars = (*SAMUDRA_STATE_VARS, *SAMUDRA_BOUNDARY_VARS)
    with _trajectory(train_part) as (tr_ds, tr_mask), _trajectory(valid_part) as (va_ds, va_mask):
        if not np.array_equal(tr_mask, va_mask):
            raise ConfigError("OM4 training and validation trajectories have different wetmask arrays.")
        n_tr_raw = len(tr_ds.dimensions["time"])
        n_va_raw = len(va_ds.dimensions["time"])
        if n_tr_raw < hist + min_n_samples:
            raise ConfigError(
                f"OM4 training trajectory has {n_tr_raw} five-day states; need at least {hist + min_n_samples} "
                f"for batch_size={batch_size} and batches_per_epoch={min_updates}."
            )
        if n_va_raw < min_val_times:
            raise ConfigError(
                f"OM4 validation trajectory has {n_va_raw} five-day states; need at least {min_val_times} "
                "for 2024 Samudra rollout validation."
            )
        tr_count = (hist + min_n_samples) if bpe else n_tr_raw
        va_count = n_va_raw
        y = np.asarray(tr_ds["y"][:], dtype=np.float64) if "y" in tr_ds.variables else np.linspace(-89.5, 89.5, GRID[0], dtype=np.float64)
        x = np.asarray(tr_ds["x"][:], dtype=np.float64) if "x" in tr_ds.variables else np.linspace(0.5, 359.5, GRID[1], dtype=np.float64)
        lev = np.asarray(SAMUDRA_DEPTH_METERS, dtype=np.float64)
        if "areacello" in tr_ds.variables and tr_ds["areacello"].dimensions == ("y", "x"):
            areacello = np.asarray(np.ma.filled(tr_ds["areacello"][:].astype("f4"), 0.0), dtype=np.float32)
        else:
            areacello = (np.cos(np.deg2rad(y))[:, None] * np.ones((1, GRID[1]), dtype=np.float32) * 1.0e10).astype(np.float32)

        data_vars = {}
        means_vars = {}
        stds_vars = {}
        for name in all_vars:
            wet2d = tr_mask[level_of(name)] > 0.5
            tr_arr = np.asarray(np.ma.filled(tr_ds[name][:tr_count].astype("f4"), np.nan), dtype=np.float32)
            va_arr = np.asarray(np.ma.filled(va_ds[name][:va_count].astype("f4"), np.nan), dtype=np.float32)
            if not np.isfinite(tr_arr[:, wet2d]).all() or not np.isfinite(va_arr[:, wet2d]).all():
                raise ConfigError(f"OM4 field {name} contains non-finite values on wet ocean cells.")
            cat = np.concatenate([tr_arr, va_arr], axis=0)
            data_vars[name] = (("time", "y", "x"), np.where(wet2d[None, :, :], cat, np.nan).astype(np.float32))
            means_vars[name] = ((), np.float32(0.0))
            stds_vars[name] = ((), np.float32(1.0))

    total_t = tr_count + va_count
    times = np.array([np.datetime64("1975-01-03T12:00:00", "ns") + np.timedelta64(5 * i, "D") for i in range(total_t)])
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_zarr_v2(
        xr.Dataset(
            data_vars=data_vars,
            coords={"time": times, "y": y, "x": x, "lev": lev, "wetmask": (("lev", "y", "x"), tr_mask), "areacello": (("y", "x"), areacello)},
        ),
        out_dir / ZARR24_DATA_NAME,
    )
    _write_zarr_v2(xr.Dataset(means_vars), out_dir / ZARR24_MEANS_NAME)
    _write_zarr_v2(xr.Dataset(stds_vars), out_dir / ZARR24_STDS_NAME)
    _write_zarr_v2(xr.Dataset({"wetmask": (("lev", "y", "x"), tr_mask)}, coords={"lev": lev, "y": y, "x": x}), out_dir / ZARR24_WET_NAME)
    grid_ds = xr.Dataset({"area_C": (("yu_ocean", "xu_ocean"), areacello)}, coords={"yu_ocean": y, "xu_ocean": x})
    tmp_nc = out_dir / f".{ZARR24_GRID_NAME}.tmp"
    grid_ds.to_netcdf(str(tmp_nc))
    os.replace(tmp_nc, out_dir / ZARR24_GRID_NAME)

    meta = {
        "plan_digest": plan.get("digest"),
        "zarr24_dir": str(out_dir),
        "zarr24_n_samples": int(tr_count - hist),
        "zarr24_n_val": int(va_count - 4),
        "zarr24_source": "user-netcdf",
    }
    _write_json(meta_file, meta)
    return meta


def _train(plan):
    if plan["backend"] != "samudra" or plan["model"] != "samudra-om4":
        raise ConfigError("Expected a Samudra-OM4 training plan.")

    extra = plan.get("backend_extra") or {}
    code_dir = resolve_samudra24_code_dir(extra, required=False)
    if code_dir is None:
        raise ConfigError(
            f"Pinned {SAMUDRA24_CODE_REPO}@{SAMUDRA24_CODE_COMMIT[:8]} source tree not found.\n"
            f"{_SAMUDRA24_SETUP_HINT}"
        )

    root = Path(plan["run_dir"])
    train_kind = ((plan.get("data") or {}).get("train") or {}).get("kind")
    is_user_data = (not plan.get("smoke", True)) or (train_kind not in (None, "synthetic"))
    if is_user_data:
        zarr_meta = _materialize_user_samudra24_store(plan, root / STATE_DIR / "user-zarr24")
        zarr24_dir = str(zarr_meta["zarr24_dir"])
    else:
        zarr_meta_path = root / STATE_DIR / "smoke-data.json"
        zarr_meta = {}
        if zarr_meta_path.is_file():
            zarr_meta = json.loads(zarr_meta_path.read_text(encoding="utf-8"))
        zarr24_dir = (
            (os.environ.get("AIMIP_SAMUDRA_DATA_DIR") or "").strip()
            or str(zarr_meta.get("zarr24_dir") or "").strip()
            or str(extra.get("samudra_data_dir") or "").strip()
        )

    if not zarr24_dir or not is_valid_samudra24_data_dir(zarr24_dir):
        raise ConfigError(
            f"Samudra-2024 Zarr data dir missing or incomplete: {zarr24_dir!r} "
            f"(expected {ZARR24_DATA_NAME}, {ZARR24_MEANS_NAME}, {ZARR24_STDS_NAME}, "
            f"{ZARR24_WET_NAME}, {ZARR24_GRID_NAME}).\n"
            f"{_SAMUDRA24_SETUP_HINT}"
        )
    return _train_2024(plan, code_dir=code_dir, zarr24_dir=zarr24_dir, zarr_meta=zarr_meta)


def fingerprint(ckpt_path):
    import torch

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ExecutionError("Expected an OM4 training export.")
    return {n: _digest(payload["model"][n]) for n in payload["trainable_names"]}


def smoke_forecast(plan, ckpt_path, steps):
    import torch

    if steps < 2 or steps % 2:
        raise ConfigError("OM4 S4 requires complete pairs of five-day predictions.")
    device = torch.device("cuda:0")
    digest = sha256_file(ckpt_path)
    with _trajectory(plan["data"]["valid"]) as (ds, mask), torch.no_grad():
        if len(ds.dimensions["time"]) < steps + 2:
            raise ConfigError("Too few validation times for the OM4 smoke forecast.")
        model = _construct(mask, device)
        checked = _load_model(model, ckpt_path, digest)
        model.eval()
        _window(model, ds, mask, [0], steps, device, score=False)
    return {"ok": True, "steps": steps, "days_per_step": 5, "variables_checked": len(SAMUDRA_STATE_VARS),
            "all_finite": True, "non_finite_variables": [], "state_tensors_verified": checked,
            "executed_checkpoint_sha256": digest}


if __name__ == "__main__":
    from ..train_exec import _ensure_writable_home

    _ensure_writable_home()
    if len(sys.argv) in (4, 5) and sys.argv[1] == "--stage-osn-slice":
        n_t = int(sys.argv[3])
        start_i = int(sys.argv[4]) if len(sys.argv) == 5 else 0
        print(json.dumps(stage_osn_om4_slice(sys.argv[2], n_times=n_t, start_index=start_i), indent=2, sort_keys=True))
        raise SystemExit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "--verify-release-overrides":
        from ..safe_pickle import torch_load_verified

        ck_payload = torch_load_verified(
            sys.argv[2],
            sys.argv[3],
            map_location="cpu",
            weights_only=True,
            label="OM4 checkpoint",
        )
        parsed_ov = verify_release_overrides(ck_payload)
        print(
            json.dumps(
                {
                    "wandb_name": ck_payload["wandb_name"],
                    "epoch": int(ck_payload.get("epoch", 0)),
                    "overrides": parsed_ov,
                },
                sort_keys=True,
            )
        )
        raise SystemExit(0)
    if len(sys.argv) != 2:
        raise SystemExit(
            "Expected a training configuration path, --stage-osn-slice <out-dir> <n-times> [start-idx], "
            "or --verify-release-overrides <ckpt> <sha256>."
        )
    raise SystemExit(_train(load_plan(os.path.dirname(os.path.abspath(sys.argv[1])))))
