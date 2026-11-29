"""Training backend for CAMulator (`camulator`, NCAR MILES/CREDIT).

Torch-free at module import time: all torch / numpy / xarray / credit imports stay inside
job hooks (`write_synthetic`, `fingerprint`, `smoke_forecast`, and `--train`).

Runs in the existing isolated `venv-camulator` (`torch==2.4.1`, `torch_harmonics==0.7.2`,
`numpy==1.26.4`, `aimip` installed `--no-deps`, pinned 380-file `WillyChap/miles-credit@d0eb9add`
on `sys.path` via `miles_credit_camulator.pth`). Keeps all published conservation post-blocks
(`tracer_fixer`, `global_mass_fixer`, `global_water_fixer`, `global_energy_fixer_updown`) and
`WindPP` active during training and S4 forecast reload.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
import types
from collections.abc import Iterator
from typing import Any

from ..camulator import (
    CAMULATOR_CODE_COMMIT,
    CAMULATOR_CONFIG_REL_PATH,
    CAMULATOR_CYCLIC_FORCING_REL_PATH,
    CAMULATOR_DEFAULT_FETCH_STARTS,
    CAMULATOR_IC_SHAPE,
    CAMULATOR_MEAN_REL_PATH,
    CAMULATOR_METADATA_REL_PATH,
    CAMULATOR_STATICS_B_REL_PATH,
    CAMULATOR_STATICS_BE21_REL_PATH,
    CAMULATOR_STATICS_FE21_REL_PATH,
    CAMULATOR_STD_REL_PATH,
    CAMULATOR_TREE_FILES,
    CAMULATOR_TREE_SHA256,
    camulator_ic_rel_path,
    render_camulator_runtime_config,
    verify_camulator_code_dir,
)
from ..errors import ConfigError, ExecutionError, ValidationError
from ..safe_pickle import (
    compute_sha256sum_tree_digest,
    open_verified_hash_stream,
    strip_group_other_write,
)
from ..train_plan import EXPERIMENT_SUBDIR, load_plan, sha256_file
from ..validators import validate_safe_path

TRAINER_PIN = f"WillyChap/miles-credit@{CAMULATOR_CODE_COMMIT}"

SUPPORTED: dict[str, dict[str, Any]] = {
    "camulator": {
        "init_modes": ["checkpoint", "scratch"],
        "lora": False,
        "venv": "venv-camulator",
        "trainer_pin": TRAINER_PIN,
        "network": "Camulator (CrossFormer 3D/2D + conservation PostBlock + WindPP)",
        "loss": "VariableTotalLoss2D (latitude & variable weighted MSE + optional spectral)",
        "optimizer": "AdamW (betas=(0.9, 0.95))",
    },
}

_ENV_OVERRIDES: dict[str, str] = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "GIT_PYTHON_REFRESH": "quiet",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TF_CPP_MIN_LOG_LEVEL": "3",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


# ----------------------------------------------------------------------------- helpers (torch-free)


def _resolve_data_root(opts: dict[str, Any]) -> str:
    from ..registry import resolve_data_dir

    reg = opts.get("registry_inputs") or {}
    return resolve_data_dir(reg.get("data_dir"), playground_dir=reg.get("playground_dir"))


def _resolve_credit_code_for_plan(data_root: str) -> tuple[str, str, int, bool]:
    ovr = (os.environ.get("AIMIP_CAMULATOR_CODE") or "").strip()
    if ovr:
        code_dir = validate_safe_path(ovr, label="AIMIP_CAMULATOR_CODE")
        if not os.path.isdir(code_dir) or os.path.islink(code_dir):
            raise ValidationError(f"AIMIP_CAMULATOR_CODE is missing or symlinked: {code_dir}")
        tree_sha, n_files = compute_sha256sum_tree_digest(code_dir, label="AIMIP_CAMULATOR_CODE")
        return code_dir, tree_sha, int(n_files), True

    info = verify_camulator_code_dir(data_root)
    return str(info["code_dir"]), str(info["tree_sha256"]), int(info["files"]), False


def _verify_credit_code_in_job(extra: dict[str, Any]) -> str:
    src = validate_safe_path(str(extra["code_dir"]), label="CAMulator code_dir")
    if not os.path.isdir(src) or os.path.islink(src):
        raise ValidationError(f"CAMulator code directory missing or symlinked: {src}")
    exp_sha = str(extra.get("code_tree_sha256") or CAMULATOR_TREE_SHA256)
    exp_files = int(extra.get("code_tree_files") or CAMULATOR_TREE_FILES)
    if extra.get("code_is_override") and (
        not extra.get("code_tree_sha256") or extra.get("code_tree_files") is None
    ):
        raise ValidationError(f"Unverified CAMulator override ({src}): missing pinned tree digest.")
    got_sha, got_files = compute_sha256sum_tree_digest(src, label="CAMulator code directory")
    if got_files != exp_files or got_sha.lower() != exp_sha.lower():
        raise ValidationError(
            f"Refusing tampered CAMulator code tree ({src}): expected {exp_files} files / {exp_sha}, "
            f"got {got_files} / {got_sha}."
        )
    return src


@contextlib.contextmanager
def _credit_code_context(extra: dict[str, Any]) -> Iterator[str]:
    """Re-verify miles-credit tree and expose `<code_dir>` and `<code_dir>/climate` without writing bytecode."""
    src = _verify_credit_code_in_job(extra)
    climate_dir = os.path.join(src, "climate")
    saved_sys_path = list(sys.path)
    prev_dont_write = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        for path in (climate_dir, src):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)
        yield src
    finally:
        sys.path[:] = saved_sys_path
        sys.dont_write_bytecode = prev_dont_write


# ----------------------------------------------------------------------------- backend interface


def plan_extra(spec: Any, init_mode: str, opts: dict[str, Any]) -> dict[str, Any]:
    """Validate pinned miles-credit tree and staged CAMulator assets; return strict JSON."""
    if spec.name not in SUPPORTED:
        raise ConfigError(f"Unsupported credit model: {spec.name}", field="model")
    if not opts.get("smoke"):
        raise ConfigError(
            f"{spec.name}: training on supplied data is not available yet (matched 6-hourly 32-level "
            "CAM6 / ERA5-scaled training archives are not published). Use `aimip train smoke new camulator` "
            "to validate the training path with self-generated data.",
            field="data",
        )
    resources = opts["resources"]
    if int(resources["gpus_per_node"]) != 1 or int(resources["nodes"]) != 1:
        raise ConfigError(f"{spec.name}: training smoke runs on one GPU of one node (--gpus 1).", field="gpus")

    data_root = _resolve_data_root(opts)
    code_dir, tree_sha, tree_files, is_ovr = _resolve_credit_code_for_plan(data_root)

    base_config = os.path.join(data_root, CAMULATOR_CONFIG_REL_PATH)
    metadata_yaml = os.path.join(data_root, CAMULATOR_METADATA_REL_PATH)
    mean_nc = os.path.join(data_root, CAMULATOR_MEAN_REL_PATH)
    std_nc = os.path.join(data_root, CAMULATOR_STD_REL_PATH)
    statics_b = os.path.join(data_root, CAMULATOR_STATICS_B_REL_PATH)
    statics_be21 = os.path.join(data_root, CAMULATOR_STATICS_BE21_REL_PATH)
    statics_fe21 = os.path.join(data_root, CAMULATOR_STATICS_FE21_REL_PATH)
    forcing_nc = os.path.join(data_root, CAMULATOR_CYCLIC_FORCING_REL_PATH)
    ic_pth = os.path.join(data_root, camulator_ic_rel_path(CAMULATOR_DEFAULT_FETCH_STARTS[0]))

    for label, path in (
        ("inference config", base_config),
        ("metadata YAML", metadata_yaml),
        ("mean normalization NetCDF", mean_nc),
        ("std normalization NetCDF", std_nc),
        ("statics_b NetCDF", statics_b),
        ("b.e21 statics NetCDF", statics_be21),
        ("f.e21 statics NetCDF", statics_fe21),
        ("cyclic forcing NetCDF", forcing_nc),
        ("1980-01-01 initial-condition tensor", ic_pth),
    ):
        if not os.path.isfile(path) or os.path.islink(path):
            raise ConfigError(
                f"{spec.name}: {label} not found at {path}",
                field="model",
                next_command=f"aimip fetch -m {spec.name}",
            )

    return {
        "model": spec.name,
        "init_mode": init_mode,
        "data_root": data_root,
        "code_dir": code_dir,
        "code_tree_sha256": tree_sha,
        "code_tree_files": int(tree_files),
        "code_is_override": bool(is_ovr),
        "base_config_file": base_config,
        "base_config_sha256": sha256_file(base_config),
        "metadata_file": metadata_yaml,
        "metadata_sha256": sha256_file(metadata_yaml),
        "mean_file": mean_nc,
        "std_file": std_nc,
        "statics_b_file": statics_b,
        "statics_be21_file": statics_be21,
        "statics_fe21_file": statics_fe21,
        "forcing_file": forcing_nc,
        "ic_file": ic_pth,
        "start_iso": CAMULATOR_DEFAULT_FETCH_STARTS[0],
        "ic_shape": list(CAMULATOR_IC_SHAPE),
    }


def trainer_argv(plan: dict[str, Any], segment: int) -> tuple[list[str], dict[str, str]]:
    """Return (argv, env_overrides) for one CAMulator training rank under `venv-camulator`."""
    from ..train_exec import _backend_python

    py = _backend_python(plan)
    argv = [py, "-I", "-B", "-m", "aimip.train_backends.credit", "--train", plan["run_dir"], str(int(segment))]
    return argv, dict(_ENV_OVERRIDES)


# ----------------------------------------------------------------------------- job-side torch helpers


def _tensor_digest(value: Any) -> str:
    import torch

    t = value.detach().cpu()
    if t.is_complex():
        t = torch.view_as_real(t)
    raw = t.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _atomic_torch_save(payload: dict[str, Any], path: str) -> None:
    import torch

    parent = os.path.dirname(path)
    os.makedirs(parent, mode=0o755, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ckpt-", dir=parent)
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


def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    if os.path.islink(path):
        raise ValidationError(f"refusing symlinked {path}")
    parent = os.path.dirname(path)
    os.makedirs(parent, mode=0o755, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _build_runtime_conf(extra: dict[str, Any], work_dir: str, *, ckpt_dir: str, steps: int = 2) -> dict[str, Any]:
    from credit.parser import credit_main_parser

    cfg_path = os.path.join(work_dir, "camulator_train_config.yaml")
    raw_save = os.path.join(work_dir, "raw")
    os.makedirs(raw_save, mode=0o755, exist_ok=True)
    rendered = render_camulator_runtime_config(
        str(extra["base_config_file"]),
        str(extra["base_config_sha256"]),
        checkpoint_dir=ckpt_dir,
        mean_nc=str(extra["mean_file"]),
        std_nc=str(extra["std_file"]),
        statics_b_nc=str(extra["statics_b_file"]),
        statics_be21_nc=str(extra["statics_be21_file"]),
        statics_fe21_nc=str(extra["statics_fe21_file"]),
        metadata_yaml=str(extra["metadata_file"]),
        forcing_nc=str(extra["forcing_file"]),
        ic_pth=str(extra["ic_file"]),
        start_iso=str(extra["start_iso"]),
        steps=int(steps),
        raw_save_dir=raw_save,
        dst_config_path=cfg_path,
    )
    conf = credit_main_parser(rendered, parse_training=False, parse_predict=True, print_summary=False)
    conf["predict"]["mode"] = None
    return conf


def _channel_counts(conf: dict[str, Any]) -> tuple[int, int, int]:
    """Return `(state_channels, input_channels, output_channels)` from the parsed CAMulator config."""
    data = conf["data"]
    levels = int(conf["model"]["levels"])
    n_state = len(data["variables"]) * levels + len(data["surface_variables"])
    n_forcing = (
        len(data.get("static_variables", []))
        + len(data.get("dynamic_forcing_variables", []))
        + len(data.get("forcing_variables", []))
    )
    n_diag = len(data.get("diagnostic_variables", []))
    return n_state, n_state + n_forcing, n_state + n_diag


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


def _verify_and_load_state_dict(
    module: Any,
    raw_sd: dict[str, Any],
    *,
    strip_orig_mod: bool = False,
    label: str = "CAMulator checkpoint",
) -> int:
    """Strictly verify and load all parameters and persistent buffers."""
    import torch

    if not isinstance(raw_sd, dict) or not raw_sd:
        raise ExecutionError(f"{label}: state_dict is empty or malformed.")
    cleaned: dict[str, Any] = {}
    for k, v in raw_sd.items():
        name = str(k).replace("_orig_mod.", "") if strip_orig_mod else str(k)
        if name in cleaned:
            raise ExecutionError(f"{label}: duplicate key {name!r} after prefix normalization.")
        cleaned[name] = v

    model_sd = module.state_dict()
    missing = [k for k in model_sd if k not in cleaned]
    unexpected = [k for k in cleaned if k not in model_sd]
    if missing or unexpected:
        raise ExecutionError(
            f"{label}: strict key check failed (missing={missing[:4]}, unexpected={unexpected[:4]})."
        )

    load_sd: dict[str, Any] = {}
    for k, expected_t in model_sd.items():
        src_v = cleaned[k]
        if not isinstance(src_v, torch.Tensor):
            raise ExecutionError(f"{label}: non-tensor entry for {k!r}.")
        if tuple(src_v.shape) != tuple(expected_t.shape):
            raise ExecutionError(
                f"{label}: shape mismatch for {k!r}: checkpoint {tuple(src_v.shape)} != model {tuple(expected_t.shape)}."
            )
        if src_v.dtype != expected_t.dtype:
            raise ExecutionError(
                f"{label}: dtype mismatch for {k!r}: checkpoint {src_v.dtype} != model {expected_t.dtype}."
            )
        load_sd[k] = src_v

    module.load_state_dict(load_sd, strict=True)
    verified = 0
    for k, actual in module.state_dict().items():
        if not torch.equal(actual.detach().cpu(), load_sd[k].detach().cpu()):
            raise ExecutionError(f"{label}: loaded tensor differs from checkpoint for {k!r}.")
        verified += 1
    if verified == 0:
        raise ExecutionError(f"{label}: no checkpoint tensors verified.")
    return verified


def _install_credit_optional_deps_shim() -> list[str]:
    """Install no-op optuna/echo stubs ONLY if absent (applications/train.py:9,16 unused when trial=False)."""
    installed: list[str] = []
    try:
        import optuna  # noqa: F401
    except ImportError:
        opt_mod = types.ModuleType("optuna")

        class TrialPruned(RuntimeError):
            pass

        opt_mod.TrialPruned = TrialPruned  # type: ignore[attr-defined]
        sys.modules["optuna"] = opt_mod
        installed.append("optuna")
    try:
        from echo.src.base_objective import BaseObjective  # noqa: F401
    except ImportError:
        echo_pkg = types.ModuleType("echo")
        echo_pkg.__path__ = []  # type: ignore[attr-defined]
        echo_src = types.ModuleType("echo.src")
        echo_src.__path__ = []  # type: ignore[attr-defined]
        echo_bo = types.ModuleType("echo.src.base_objective")

        class BaseObjective:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

        echo_bo.BaseObjective = BaseObjective  # type: ignore[attr-defined]
        echo_src.base_objective = echo_bo  # type: ignore[attr-defined]
        echo_pkg.src = echo_src  # type: ignore[attr-defined]
        sys.modules["echo"] = echo_pkg
        sys.modules["echo.src"] = echo_src
        sys.modules["echo.src.base_objective"] = echo_bo
        installed.append("echo.src.base_objective")
    return installed


def build_camulator_train_config(
    plan: dict[str, Any],
    *,
    data_dir: str,
    exp_dir: str,
    resume: bool,
    load_weights: bool,
    total_epochs: int,
    segment_epochs: int,
    batches_per_epoch: int,
    dst_config_path: str | None = None,
    base_config_path: str | None = None,
    base_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Render a native `WillyChap/miles-credit@d0eb9add` `applications/train.py -c` YAML from `camulator_config.yml`.

    Updates ONLY documented leaf user keys (paths, seed, single-GPU mode, schedule/batching/workers,
    skip_validation) plus explicitly audited `(s)` warmstart keys (`trainer.load_optimizer` /
    `trainer.load_scaler` set to `False` on fresh Segment 1 weights-only init; `True` on Segment 2+
    native resume). Preserves verbatim from `camulator_config.yml`: `learning_rate` (1e-4),
    `weight_decay` (0), `amp` (False), `mixed_precision`, `grad_max_norm` (1.0), `grad_accum_every`,
    `use_scheduler`, `forecast_len` (2), `one_shot`, `loss.*`, and all `model.*` / `post_conf.*`
    hyperparameters (including `global_water_fixer.conservation_loss_weight: 0.05`).
    """
    import yaml

    extra = plan["backend_extra"]
    sch = plan["schedule"]
    res = plan["resources"]
    cfg_src = str(base_config_path or extra["base_config_file"])
    cfg_sha = str(base_config_sha256 or extra["base_config_sha256"])

    with open_verified_hash_stream(cfg_src, cfg_sha, label="CAMulator camulator_config.yml") as fh:
        raw_conf = yaml.safe_load(fh.read().decode("utf-8"))
    if not isinstance(raw_conf, dict):
        raise ValidationError("CAMulator camulator_config.yml did not parse to a mapping.")

    conf = copy.deepcopy(raw_conf)
    conf["save_loc"] = exp_dir.rstrip("/") + "/"
    conf["seed"] = int(sch["seed"])

    data_glob = os.path.join(data_dir, "synthetic_*.nc")
    aligned_static = os.path.join(data_dir, "aligned_static.nc")
    data_cfg = conf.setdefault("data", {})
    data_cfg["save_loc"] = data_glob
    data_cfg["save_loc_surface"] = data_glob
    data_cfg["save_loc_dynamic_forcing"] = data_glob
    data_cfg["save_loc_diagnostic"] = data_glob
    data_cfg["save_loc_static"] = aligned_static if os.path.isfile(aligned_static) else str(extra["statics_b_file"])
    data_cfg["save_loc_physics"] = str(extra["statics_b_file"])
    data_cfg["mean_path"] = str(extra["mean_file"])
    data_cfg["std_path"] = str(extra["std_file"])
    data_cfg["train_years"] = [1980, 1981]
    data_cfg["valid_years"] = [2013, 2014]

    if data_cfg.get("scaler_type") != "std_new" or data_cfg.get("static_first") is not True:
        raise ValidationError("CAMulator config must keep scaler_type='std_new' and static_first=True.")

    post_conf = conf.get("model", {}).get("post_conf", {})
    if not post_conf.get("activate"):
        raise ValidationError("CAMulator post_conf must remain active during training.")
    for req_fixer in (
        "tracer_fixer",
        "global_mass_fixer",
        "global_water_fixer",
        "global_energy_fixer_updown",
    ):
        f_block = post_conf.get(req_fixer)
        if not isinstance(f_block, dict) or not f_block.get("activate"):
            raise ValidationError(f"CAMulator conservation fixer {req_fixer!r} must remain active.")
        f_block["mean_path"] = str(extra["mean_file"])
        f_block["std_path"] = str(extra["std_file"])
        if "save_loc_physics" in f_block:
            f_block["save_loc_physics"] = str(extra["statics_be21_file"])

    conf.setdefault("loss", {})["latitude_weights"] = str(extra["statics_fe21_file"])

    # Upstream load_dataset_and_dataloader.py:536-542 always passes prefetch_factor to DataLoader
    # for ERA5_MultiStep_Batcher, which PyTorch rejects when num_workers=0; use >=1 worker.
    workers = max(1, int(sch.get("num_data_workers") or 0))
    bsz = int(sch["batch_size"])
    gpus = int(res["gpus_per_node"])
    nodes = int(res["nodes"])
    trainer_cfg = conf.setdefault("trainer", {})
    trainer_cfg["mode"] = "none" if (gpus == 1 and nodes == 1) else str(trainer_cfg.get("mode") or "ddp")
    trainer_cfg["train_batch_size"] = bsz
    trainer_cfg["valid_batch_size"] = bsz
    trainer_cfg["batches_per_epoch"] = int(batches_per_epoch)
    trainer_cfg["valid_batches_per_epoch"] = 1
    trainer_cfg["thread_workers"] = workers
    trainer_cfg["valid_thread_workers"] = workers
    trainer_cfg["skip_validation"] = bool(plan.get("smoke"))
    trainer_cfg["epochs"] = int(total_epochs)
    trainer_cfg["num_epoch"] = int(segment_epochs)
    trainer_cfg["start_epoch"] = 0
    trainer_cfg["reload_epoch"] = True
    trainer_cfg["load_weights"] = bool(load_weights or resume)
    trainer_cfg["load_optimizer"] = bool(resume)
    trainer_cfg["load_scaler"] = bool(resume)
    trainer_cfg["save_every_epoch"] = False
    trainer_cfg["save_backup_weights"] = False
    trainer_cfg["save_best_weights"] = not bool(plan.get("smoke"))

    if dst_config_path is not None:
        parent = os.path.dirname(dst_config_path)
        os.makedirs(parent, mode=0o755, exist_ok=True)
        tmp_cfg = f"{dst_config_path}.tmp-{os.getpid()}"
        with open(tmp_cfg, "w", encoding="utf-8") as out_fh:
            yaml.safe_dump(conf, out_fh, sort_keys=False)
        strip_group_other_write(tmp_cfg)
        os.replace(tmp_cfg, dst_config_path)
    return conf


def _build_credit_child_env(base_env: Any, *, code_dir: str) -> dict[str, str]:
    """Build sanitized environment for `WillyChap/miles-credit` `applications/train.py` child processes."""
    env = dict(base_env)
    env.update(_ENV_OVERRIDES)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    climate_dir = os.path.join(code_dir, "climate")
    parts = [p for p in (code_dir, climate_dir) if os.path.isdir(p)]
    old_pp = env.get("PYTHONPATH", "")
    if old_pp:
        parts.append(old_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _build_camulator_optimizer(params: Any, conf: dict[str, Any], *, lr: float) -> Any:
    """Build CAMulator's AdamW with explicit configured weight_decay (CREDIT camulator_config.yml:197-201)."""
    import torch

    trainer_cfg = conf.get("trainer") if isinstance(conf, dict) else None
    wd_raw = trainer_cfg.get("weight_decay", 0.0) if isinstance(trainer_cfg, dict) else 0.0
    weight_decay = float(wd_raw) if wd_raw is not None else 0.0
    return torch.optim.AdamW(
        params,
        lr=float(lr),
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )


def write_synthetic(plan: dict[str, Any], out_dir: str) -> dict[str, Any]:
    """Write tier-1 native CREDIT NetCDFs (`synthetic_1980.nc`, `synthetic_2013.nc`) around the verified CAMulator IC."""
    with _quiet_git_python():
        import numpy as np
        import pandas as pd
        import torch
        import xarray as xr

        extra = plan["backend_extra"]
        sch = plan["schedule"]
        bpe = int(sch.get("batches_per_epoch") or 5)
        bsz = int(sch.get("batch_size") or 1)
        seed = int(sch.get("seed") or 0)

        ic = torch.load(extra["ic_file"], map_location="cpu", weights_only=True).float()
        if tuple(ic.shape) != tuple(extra["ic_shape"]):
            raise ExecutionError(
                f"CAMulator IC shape mismatch: got {tuple(ic.shape)}, expected {tuple(extra['ic_shape'])}."
            )

        with _credit_code_context(extra), tempfile.TemporaryDirectory(prefix="aimip-credit-syn-") as work_dir:
            conf = _build_runtime_conf(extra, work_dir, ckpt_dir=os.path.dirname(plan["init"]["checkpoint_path"]))
            n_state, n_in, n_out = _channel_counts(conf)
            if int(ic.shape[1]) != n_in:
                raise ExecutionError(f"IC channel count {int(ic.shape[1])} != config input channels {n_in}.")

        data_cfg = conf["data"]
        upper_vars = list(data_cfg["variables"])
        surf_vars = list(data_cfg.get("surface_variables") or [])
        dyn_vars = list(data_cfg.get("dynamic_forcing_variables") or [])
        diag_vars = list(data_cfg.get("diagnostic_variables") or [])
        static_vars = list(data_cfg.get("static_variables") or [])
        levels = int(conf["model"]["levels"])
        history_len = int(data_cfg.get("history_len") or 1)
        forecast_len = int(data_cfg.get("forecast_len") or 0)
        static_first = bool(data_cfg.get("static_first", True))

        n_train = max(24, bpe * bsz + history_len + forecast_len + 4)
        n_valid = max(12, bsz + history_len + forecast_len + 4)

        with (
            xr.open_dataset(extra["mean_file"]) as raw_mean,
            xr.open_dataset(extra["std_file"]) as raw_std,
            xr.open_dataset(extra["statics_b_file"]) as raw_static,
            xr.open_dataset(extra["statics_fe21_file"]) as raw_weights,
        ):
            mean_ds = raw_mean.load()
            std_ds = raw_std.load()
            static_ds = raw_static.load()
            weights_ds = raw_weights.load()

        # Align static_ds coordinates to mean_ds if float32 vs float64 precision differs
        # (same issue documented in miles-credit climate/Model_State.py:830-845; required so
        # credit/parser.py:1415,1428,1441 .equals() checks pass simultaneously for static, mean, std).
        static_ds_eff = static_ds
        static_aligned_needed = False
        for cname in list(static_ds.coords):
            cname_s = str(cname)
            if "time" in cname_s or cname_s not in mean_ds.coords:
                continue
            if static_ds_eff.coords[cname_s].equals(mean_ds.coords[cname_s]):
                continue
            s_vals = np.asarray(static_ds_eff.coords[cname_s].values)
            m_vals = np.asarray(mean_ds.coords[cname_s].values)
            if s_vals.shape == m_vals.shape and np.allclose(
                s_vals.astype(np.float64), m_vals.astype(np.float64), rtol=1e-5, atol=1e-5
            ):
                static_ds_eff = static_ds_eff.assign_coords({cname_s: mean_ds.coords[cname_s]})
                static_aligned_needed = True
            elif (
                s_vals.shape == m_vals.shape
                and s_vals.ndim == 1
                and cname_s in static_ds_eff.dims
                and np.allclose(s_vals[::-1].astype(np.float64), m_vals.astype(np.float64), rtol=1e-5, atol=1e-5)
            ):
                static_ds_eff = static_ds_eff.isel({cname_s: slice(None, None, -1)}).assign_coords(
                    {cname_s: mean_ds.coords[cname_s]}
                )
                static_aligned_needed = True
            else:
                raise ExecutionError(
                    f"CAMulator coordinate {cname_s!r} incompatible between static "
                    f"({s_vals.dtype}, {s_vals.shape}, {s_vals.flat[0]}..{s_vals.flat[-1]}) and mean "
                    f"({m_vals.dtype}, {m_vals.shape}, {m_vals.flat[0]}..{m_vals.flat[-1]})."
                )

        # Infer exact dim names and coordinate arrays matching training_data_check (credit/parser.py:1341-1452).
        u0_dims = list(mean_ds[upper_vars[0]].dims)
        level_dim = str(u0_dims[0]) if u0_dims else "level"
        if static_vars and static_vars[0] in static_ds_eff:
            lat_dim, lon_dim = [str(d) for d in static_ds_eff[static_vars[0]].dims[-2:]]
        elif "latitude" in static_ds_eff.coords and "longitude" in static_ds_eff.coords:
            lat_dim, lon_dim = "latitude", "longitude"
        else:
            lat_dim, lon_dim = "lat", "lon"

        base_coords: dict[str, Any] = {}
        for ref_ds in (static_ds_eff, mean_ds, std_ds, weights_ds):
            for cname, cda in ref_ds.coords.items():
                cname_s = str(cname)
                if "time" in cname_s or cname_s in base_coords:
                    continue
                base_coords[cname_s] = cda

        base_x = ic[0, :, -1].numpy()  # (C_in, H, W)
        _, h_dim, w_dim = base_x.shape

        os.makedirs(out_dir, mode=0o755, exist_ok=True)
        aligned_static_path: str | None = None
        if static_aligned_needed:
            aligned_static_path = os.path.join(out_dir, "aligned_static.nc")
            fd_s, tmp_s = tempfile.mkstemp(prefix=".syn-static-", suffix=".nc", dir=out_dir)
            os.close(fd_s)
            try:
                static_ds_eff.to_netcdf(tmp_s)
                os.chmod(tmp_s, 0o644)
                os.replace(tmp_s, aligned_static_path)
            finally:
                if os.path.exists(tmp_s):
                    os.unlink(tmp_s)

        summary: dict[str, Any] = {
            "model": plan["model"],
            "data_dir": out_dir,
            "input_shape": list(ic.shape[1:]),
            "output_channels": n_out,
            "state_channels": n_state,
            "train_years": [1980, 1981],
            "valid_years": [2013, 2014],
        }
        if aligned_static_path is not None:
            summary["aligned_static_file"] = aligned_static_path

        def _denorm_to_physical(norm_arr: Any, varname: str, dims: tuple[str, ...], times: Any) -> Any:
            var_coords: dict[str, Any] = {"time": times}
            for d in dims[1:]:
                if d in base_coords:
                    var_coords[d] = base_coords[d]
            da = xr.DataArray(norm_arr.astype(np.float32), dims=dims, coords=var_coords)
            phys = (da * std_ds[varname] + mean_ds[varname]).transpose(*dims).astype(np.float32)
            return phys

        for which, year, count in (("train", 1980, n_train), ("valid", 2013, n_valid)):
            rng = np.random.default_rng(seed + int(which == "valid"))
            times = pd.date_range(f"{year}-01-01", periods=count, freq="6h")
            data_vars: dict[str, Any] = {}

            ch = 0
            for v in upper_vars:
                base_norm = np.broadcast_to(base_x[ch : ch + levels][None, ...], (count, levels, h_dim, w_dim))
                noise = rng.standard_normal((count, levels, h_dim, w_dim)).astype(np.float32) * 0.05
                data_vars[v] = _denorm_to_physical(base_norm + noise, v, ("time", level_dim, lat_dim, lon_dim), times)
                ch += levels

            for v in surf_vars:
                base_norm = np.broadcast_to(base_x[ch][None, ...], (count, h_dim, w_dim))
                noise = rng.standard_normal((count, h_dim, w_dim)).astype(np.float32) * 0.05
                data_vars[v] = _denorm_to_physical(base_norm + noise, v, ("time", lat_dim, lon_dim), times)
                ch += 1

            dyn_ch = (n_state + len(static_vars)) if static_first else n_state
            for v in dyn_vars:
                base_norm = np.broadcast_to(base_x[dyn_ch][None, ...], (count, h_dim, w_dim))
                noise = rng.standard_normal((count, h_dim, w_dim)).astype(np.float32) * 0.05
                data_vars[v] = _denorm_to_physical(base_norm + noise, v, ("time", lat_dim, lon_dim), times)
                dyn_ch += 1

            for v in diag_vars:
                noise = rng.standard_normal((count, h_dim, w_dim)).astype(np.float32) * 0.05
                data_vars[v] = _denorm_to_physical(noise, v, ("time", lat_dim, lon_dim), times)

            ds_coords = {"time": times, **base_coords}
            ds = xr.Dataset(data_vars=data_vars, coords=ds_coords)
            target_path = os.path.join(out_dir, f"synthetic_{year}.nc")
            fd, tmp_nc = tempfile.mkstemp(prefix=f".syn-{year}-", suffix=".nc", dir=out_dir)
            os.close(fd)
            try:
                ds.to_netcdf(tmp_nc)
                os.chmod(tmp_nc, 0o644)
                os.replace(tmp_nc, target_path)
            finally:
                if os.path.exists(tmp_nc):
                    os.unlink(tmp_nc)
            summary[f"{which}_samples"] = count
            summary[f"{which}_file"] = target_path

        # Self-check exact credit/parser.py:1415,1428,1441 .equals() invariants after NetCDF round-trip.
        with xr.open_dataset(summary["train_file"]) as chk_ds:
            ref_static_for_chk = xr.open_dataset(aligned_static_path) if aligned_static_path else None
            try:
                static_chk = ref_static_for_chk if ref_static_for_chk is not None else static_ds_eff
                for ref_label, ref_ds in (("static", static_chk), ("mean", mean_ds), ("std", std_ds)):
                    for cname in ref_ds.coords:
                        cname_s = str(cname)
                        if "time" in cname_s:
                            continue
                        if cname_s not in chk_ds.coords or not chk_ds.coords[cname_s].equals(ref_ds.coords[cname_s]):
                            raise ExecutionError(
                                f"CAMulator synthetic coordinate {cname_s!r} failed .equals() vs {ref_label} "
                                f"(syn={chk_ds.coords[cname_s].dtype if cname_s in chk_ds.coords else None}, "
                                f"{ref_label}={ref_ds.coords[cname_s].dtype})."
                            )
            finally:
                if ref_static_for_chk is not None:
                    ref_static_for_chk.close()

        return summary


def fingerprint(ckpt_path: str) -> dict[str, str]:
    """Return {param_name: tensor_sha256} for trained weights in *ckpt_path*."""
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict") or ck.get("model_state_dict") if isinstance(ck, dict) else None
    if not isinstance(sd, dict):
        raise ExecutionError(f"Checkpoint {ckpt_path} has no state_dict.")
    keys = ck.get("trainable_keys")
    if isinstance(keys, list) and keys:
        missing = [k for k in keys if k not in sd]
        if missing:
            raise ExecutionError(f"Checkpoint {ckpt_path} missing trainable weights: {missing[:4]}")
        return {k: _tensor_digest(sd[k]) for k in keys}
    return {k: _tensor_digest(v) for k, v in sd.items() if isinstance(v, torch.Tensor)}


def smoke_forecast(plan: dict[str, Any], ckpt_path: str, steps: int) -> dict[str, Any]:
    """Reload trained weights into `Camulator` + `CAMulatorStepper` (all conservation fixers + WindPP) and step synchronously."""
    with _quiet_git_python():
        import numpy as np
        import torch
        import xarray as xr

        extra = plan["backend_extra"]
        executed_sha = sha256_file(ckpt_path)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with _credit_code_context(extra), tempfile.TemporaryDirectory(prefix="aimip-credit-s4-") as work_dir:
            from Model_State import CAMulatorStepper, CREDIT_AVAILABLE, POSTBLOCK_AVAILABLE, WINDPP_AVAILABLE
            from credit.models import load_model
            from credit.transforms import Normalize_ERA5_and_Forcing

            for flag_name, flag_val in (
                ("CREDIT_AVAILABLE", CREDIT_AVAILABLE),
                ("POSTBLOCK_AVAILABLE", POSTBLOCK_AVAILABLE),
                ("WINDPP_AVAILABLE", WINDPP_AVAILABLE),
            ):
                if not flag_val:
                    raise ExecutionError(f"CAMulator {flag_name} is False; refusing degraded physics S4 forecast.")

            conf = _build_runtime_conf(extra, work_dir, ckpt_dir=os.path.dirname(ckpt_path), steps=steps)
            model = load_model(conf, load_weights=False)
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ck.get("state_dict") or ck.get("model_state_dict") if isinstance(ck, dict) else None
            if not isinstance(sd, dict):
                raise ExecutionError(f"Trained checkpoint {ckpt_path} has no state_dict.")
            model.load_state_dict(sd, strict=True)
            model = model.to(dev).eval()

            stepper = CAMulatorStepper(model, conf, dev)
            initial_state = torch.load(extra["ic_file"], map_location="cpu", weights_only=True).float().to(dev)

            state_transformer = Normalize_ERA5_and_Forcing(conf)
            with xr.open_dataset(extra["forcing_file"]) as raw_forcing:
                forcing_ds = raw_forcing.load()
            ref_mean = getattr(state_transformer, "mean_ds", None)
            for coord in ("latitude", "longitude", "lat", "lon"):
                if coord not in forcing_ds.coords:
                    continue
                if ref_mean is not None and coord in ref_mean.coords and ref_mean[coord].size == forcing_ds[coord].size:
                    forcing_ds = forcing_ds.assign_coords({coord: ref_mean[coord].values})
                elif forcing_ds[coord].dtype != np.float32:
                    forcing_ds = forcing_ds.assign_coords({coord: forcing_ds[coord].astype("float32")})
            forcing_norm = state_transformer.transform_dataset(forcing_ds)

            sf_vars = list(conf["data"]["static_variables"])
            df_vars = list(conf["data"]["dynamic_forcing_variables"])
            static_arr = np.stack([forcing_ds[s].values for s in sf_vars], axis=0)
            static_forcing = torch.from_numpy(static_arr).float().unsqueeze(0).unsqueeze(2).to(dev)

            levels = int(conf["model"]["levels"])
            upper_vars = list(conf["data"]["variables"])
            surf_vars = list(conf["data"]["surface_variables"])
            diag_vars = list(conf["data"]["diagnostic_variables"])
            out_var_slices: list[tuple[str, int, int]] = []
            idx = 0
            for v in upper_vars:
                out_var_slices.append((v, idx, idx + levels))
                idx += levels
            for v in (*surf_vars, *diag_vars):
                out_var_slices.append((v, idx, idx + 1))
                idx += 1

            bad: list[str] = []
            state = initial_state
            with torch.inference_mode():
                for step_idx in range(int(steps)):
                    if step_idx == 0:
                        pred = stepper.model(state.float())
                        pred = stepper._apply_postprocessing(pred, state.float())
                    else:
                        t_i = step_idx % int(forcing_norm.sizes["time"])
                        dyn_arr = np.stack([forcing_norm[v].isel(time=t_i).values for v in df_vars], axis=0)
                        dyn_forcing = torch.from_numpy(dyn_arr).float().unsqueeze(0).unsqueeze(2).to(dev)
                        pred = stepper.step(state, dyn_forcing, static_forcing)
                    pred_cpu = pred.detach().cpu()
                    for vname, s0, s1 in out_var_slices:
                        if not torch.isfinite(pred_cpu[:, s0:s1]).all() and vname not in bad:
                            bad.append(vname)
                    state = stepper.state_manager.shift_state_forward(state, pred)
            if dev.type == "cuda":
                torch.cuda.synchronize()

            variables_checked = len(out_var_slices)
            all_finite = variables_checked > 0 and not bad
            return {
                "ok": bool(all_finite),
                "steps": int(steps),
                "all_finite": all_finite,
                "variables_checked": variables_checked,
                "non_finite_variables": bad,
                "executed_checkpoint_sha256": executed_sha,
            }


# ----------------------------------------------------------------------------- training rank (--train / --run-credit)


def _resolve_shared_data_dir(plan: dict[str, Any], state_root: str) -> str:
    """Validate and return the native CREDIT NetCDF data directory (`synthetic_1980.nc`, `synthetic_2013.nc`)."""
    candidates: list[str] = []
    smoke_meta_path = os.path.join(state_root, "smoke-data.json")
    if os.path.isfile(smoke_meta_path):
        with open(smoke_meta_path, encoding="utf-8") as fh:
            smoke_meta = json.load(fh)
        meta_dir = smoke_meta.get("data_dir")
        if isinstance(meta_dir, str) and meta_dir.strip():
            candidates.append(meta_dir)
    train_path = str(((plan.get("data") or {}).get("train") or {}).get("path") or "")
    if train_path:
        candidates.append(train_path)
        parent = os.path.dirname(train_path.rstrip("/"))
        if parent and parent not in candidates:
            candidates.append(parent)
    for data_dir in candidates:
        if not os.path.isdir(data_dir):
            continue
        if all(
            os.path.isfile(os.path.join(data_dir, fn)) and not os.path.islink(os.path.join(data_dir, fn))
            for fn in ("synthetic_1980.nc", "synthetic_2013.nc")
        ):
            return data_dir
    raise ExecutionError(
        f"CAMulator native NetCDF training files (synthetic_1980.nc, synthetic_2013.nc) not found in {candidates}."
    )


def _count_logged_steps(log_path: str) -> int:
    """Return the highest `Step N:` index already recorded in *log_path*, or 0."""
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


def _stage_warmstart_checkpoint(plan: dict[str, Any], exp_dir: str, state_root: str) -> int:
    """Strictly verify the published CAMulator checkpoint and stage `<exp_dir>/checkpoint.pt` (`epoch=-1`)."""
    with _quiet_git_python():
        import torch

        extra = plan["backend_extra"]
        init_cfg = plan["init"]
        init_ckpt = str(init_cfg["checkpoint_path"])
        if not os.path.isfile(init_ckpt) or os.path.islink(init_ckpt):
            raise ExecutionError(f"CAMulator warmstart checkpoint missing or symlinked: {init_ckpt}")
        init_sha = sha256_file(init_ckpt)
        expected_sha = init_cfg.get("checkpoint_sha256")
        if expected_sha and init_sha != str(expected_sha):
            raise ExecutionError(
                f"CAMulator warmstart checkpoint sha256 mismatch: got {init_sha}, expected {expected_sha}."
            )

        with _credit_code_context(extra), tempfile.TemporaryDirectory(prefix="aimip-credit-init-") as work_dir:
            from credit.models import load_model

            conf = _build_runtime_conf(extra, work_dir, ckpt_dir=os.path.dirname(init_ckpt))
            model = load_model(conf, load_weights=False)
            raw_ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            ref_sd = (
                raw_ckpt.get("model_state_dict") or raw_ckpt.get("state_dict") or raw_ckpt
                if isinstance(raw_ckpt, dict)
                else {}
            )
            base_checked = _verify_and_load_state_dict(
                model,
                ref_sd,
                strip_orig_mod=False,
                label="CAMulator checkpoint",
            )
            staged_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        os.makedirs(exp_dir, mode=0o755, exist_ok=True)
        native_ckpt = os.path.join(exp_dir, "checkpoint.pt")
        # Plain tensors + int only so applications/train.py:153 torch.load() works under weights_only=True.
        _atomic_torch_save({"epoch": -1, "model_state_dict": staged_sd}, native_ckpt)
        _write_json_atomic(
            os.path.join(state_root, "credit-init-receipt.json"),
            {
                "init_checkpoint_path": init_ckpt,
                "init_checkpoint_sha256": init_sha,
                "staged_checkpoint_path": native_ckpt,
                "staged_checkpoint_sha256": sha256_file(native_ckpt),
                "base_parameters_checked": int(base_checked),
            },
        )
        return int(base_checked)


def _mirror_credit_ckpt(
    plan: dict[str, Any],
    native_ckpt_path: str,
    *,
    ckpt_path: str,
    best_path: str,
    trainable_keys: list[str],
    steps_seen: int,
) -> tuple[int, int]:
    """Mirror native `<exp_dir>/checkpoint.pt` into `training_checkpoints/{ckpt,best_ckpt}.tar`."""
    import torch

    native_ck = torch.load(native_ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(native_ck, dict) or not isinstance(native_ck.get("model_state_dict"), dict):
        raise ExecutionError(f"CAMulator native checkpoint malformed: {native_ckpt_path}")
    native_epoch = int(native_ck.get("epoch", -1))
    if native_epoch < 0:
        raise ExecutionError(f"CAMulator native checkpoint did not advance past warmstart: epoch={native_epoch}")
    sd = {k: v.detach().cpu() for k, v in native_ck["model_state_dict"].items()}
    opt_sd = native_ck.get("optimizer_state_dict") or {}
    completed_epochs = native_epoch + 1
    payload = {
        "epoch": completed_epochs,
        "num_batches_seen": int(steps_seen),
        "current_epoch_num_batches_seen": 0,
        "optimization": opt_sd,
        "optimizer_state_dict": opt_sd,
        "scaler_state_dict": native_ck.get("scaler_state_dict") or {},
        "scheduler_state_dict": native_ck.get("scheduler_state_dict"),
        "state_dict": sd,
        "model_state_dict": sd,
        "trainable_keys": list(trainable_keys),
        "model": plan["model"],
        "backend": plan["backend"],
        "plan_digest": plan["digest"],
        "native_checkpoint": native_ckpt_path,
    }
    _atomic_torch_save(payload, ckpt_path)
    _atomic_torch_save(payload, best_path)
    return completed_epochs, int(steps_seen)


def _run_credit_child(run_dir: str, segment: int, cfg_path: str) -> int:
    """Execute unmodified `WillyChap/miles-credit/applications/train.py -c <cfg_path>` with a read-only observer."""
    with _quiet_git_python():
        plan = load_plan(run_dir)
        extra = plan["backend_extra"]
        code_dir = _verify_credit_code_in_job(extra)
        train_py = os.path.join(code_dir, "applications", "train.py")
        if not os.path.isfile(train_py) or os.path.islink(train_py):
            raise ExecutionError(f"Missing pinned miles-credit entry point: {train_py}")

        train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
        state_root = os.path.join(run_dir, "train-state")
        os.makedirs(train_root, mode=0o755, exist_ok=True)
        os.makedirs(state_root, mode=0o755, exist_ok=True)
        log_path = os.path.join(train_root, "out.log")
        ckpt_path = os.path.join(train_root, "training_checkpoints", "ckpt.tar")
        smoke_init_path = os.path.join(state_root, "smoke-initial.json")
        step_state_path = os.path.join(state_root, "credit-step-state.json")
        init_receipt_path = os.path.join(state_root, "credit-init-receipt.json")

        base_checked = 0
        if os.path.isfile(init_receipt_path):
            try:
                with open(init_receipt_path, encoding="utf-8") as fh:
                    base_checked = int(json.load(fh).get("base_parameters_checked") or 0)
            except (OSError, ValueError, TypeError):
                base_checked = 0

        shims = _install_credit_optional_deps_shim()

        import torch

        if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
            from ..train_parity import enable_torch_determinism

            enable_torch_determinism(
                seed=int(os.environ.get("AIMIP_PARITY_SEED", "0")),
                warn_only=(os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1"),
            )

        prior_steps = _count_logged_steps(log_path)
        if os.path.isfile(ckpt_path):
            try:
                prev_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(prev_ck, dict) and prev_ck.get("num_batches_seen") is not None:
                    prior_steps = max(prior_steps, int(prev_ck["num_batches_seen"]))
            except Exception:
                pass

        with _credit_code_context(extra):
            import credit.trainers.trainerERA5 as trainer_mod

            orig_train_one_epoch = trainer_mod.Trainer.train_one_epoch
            obs_state: dict[str, Any] = {
                "init_recorded": False,
                "steps_seen": int(prior_steps),
                "trainable_keys": [],
            }

            def _observed_train_one_epoch(self_tr: Any, *args: Any, **kwargs: Any) -> Any:
                if not obs_state["init_recorded"]:
                    raw_model = self_tr.model.module if hasattr(self_tr.model, "module") else self_tr.model
                    trainable_params = [(n, p) for n, p in raw_model.named_parameters() if p.requires_grad]
                    frozen_params = [(n, p) for n, p in raw_model.named_parameters() if not p.requires_grad]
                    if not trainable_params:
                        raise ExecutionError("CAMulator model has no trainable parameters.")
                    obs_state["trainable_keys"] = [n for n, _ in trainable_params]
                    if int(segment) == 1 and not os.path.isfile(smoke_init_path):
                        from ..train_parity import read_torch_determinism_flags

                        det_flags = read_torch_determinism_flags()
                        _write_json_atomic(
                            smoke_init_path,
                            {
                                "trainable": {n: _tensor_digest(p) for n, p in trainable_params},
                                "frozen": {n: _tensor_digest(p) for n, p in frozen_params},
                                "base_parameters_checked": int(base_checked),
                                "environment_shims": list(shims),
                                "determinism_flags": det_flags,
                            },
                        )
                    obs_state["init_recorded"] = True

                res = orig_train_one_epoch(self_tr, *args, **kwargs)
                losses = list((res or {}).get("train_loss") or [])
                with open(log_path, "a", encoding="utf-8") as log_fh:
                    for raw_val in losses:
                        val = float(raw_val)
                        obs_state["steps_seen"] += 1
                        step_idx = int(obs_state["steps_seen"])
                        if not math.isfinite(val):
                            raise ExecutionError(f"Non-finite training loss at step {step_idx}: {val}")
                        log_fh.write(f"Step {step_idx}: loss={repr(val)}\n")
                    log_fh.flush()
                _write_json_atomic(
                    step_state_path,
                    {
                        "steps_seen": int(obs_state["steps_seen"]),
                        "trainable_keys": list(obs_state["trainable_keys"]),
                        "environment_shims": list(shims),
                    },
                )
                return res

            trainer_mod.Trainer.train_one_epoch = _observed_train_one_epoch
            saved_argv = list(sys.argv)
            try:
                sys.argv = [train_py, "-c", cfg_path]
                runpy.run_path(train_py, run_name="__main__")
            finally:
                sys.argv = saved_argv
                trainer_mod.Trainer.train_one_epoch = orig_train_one_epoch
        return 0


def _train_segment(run_dir: str, segment: int) -> int:
    """Run one CAMulator training segment by delegating to unmodified `WillyChap/miles-credit/applications/train.py`."""
    with _quiet_git_python():
        import torch

        old_umask = os.umask(0o077)
        os.umask(old_umask | 0o022)

        plan = load_plan(run_dir)
        extra = plan["backend_extra"]
        sch = plan["schedule"]
        code_dir = _verify_credit_code_in_job(extra)

        train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
        ckpt_root = os.path.join(train_root, "training_checkpoints")
        exp_dir = os.path.join(train_root, "exp")
        state_root = os.path.join(run_dir, "train-state")
        os.makedirs(ckpt_root, mode=0o755, exist_ok=True)
        os.makedirs(exp_dir, mode=0o755, exist_ok=True)
        os.makedirs(state_root, mode=0o755, exist_ok=True)
        data_dir = _resolve_shared_data_dir(plan, state_root)

        ckpt_path = os.path.join(ckpt_root, "ckpt.tar")
        best_path = os.path.join(ckpt_root, "best_ckpt.tar")
        native_ckpt = os.path.join(exp_dir, "checkpoint.pt")
        training_log_csv = os.path.join(exp_dir, "training_log.csv")
        step_state_path = os.path.join(state_root, "credit-step-state.json")

        total_epochs = int(sch["epochs"])
        segment_epochs = int(sch["segment_epochs"])
        bpe = int(sch.get("batches_per_epoch") or 5)

        resumed = os.path.isfile(ckpt_path) and os.path.isfile(native_ckpt) and os.path.isfile(training_log_csv)
        if resumed:
            load_weights = True
            prev_native = torch.load(native_ckpt, map_location="cpu", weights_only=False)
            prev_epoch = int(prev_native.get("epoch", -1)) if isinstance(prev_native, dict) else -1
            if prev_epoch < 0:
                raise ExecutionError(f"Invalid resumed CAMulator checkpoint epoch in {native_ckpt}: {prev_epoch}")
            prev_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            prev_steps = int(prev_ck.get("num_batches_seen") or 0) if isinstance(prev_ck, dict) else 0
            if prev_epoch + 1 >= total_epochs:
                return 0
        else:
            prev_epoch = -1
            prev_steps = 0
            load_weights = plan["init"]["mode"] == "checkpoint"
            if load_weights:
                _stage_warmstart_checkpoint(plan, exp_dir, state_root)

        cfg_path = os.path.join(train_root, f"camulator-seg{int(segment)}.yml")
        build_camulator_train_config(
            plan,
            data_dir=data_dir,
            exp_dir=exp_dir,
            resume=resumed,
            load_weights=load_weights,
            total_epochs=total_epochs,
            segment_epochs=segment_epochs,
            batches_per_epoch=bpe,
            dst_config_path=cfg_path,
        )

        child_argv = [
            sys.executable,
            "-B",
            "-s",
            "-m",
            "aimip.train_backends.credit",
            "--run-credit",
            run_dir,
            str(int(segment)),
            cfg_path,
        ]
        child_env = _build_credit_child_env(os.environ, code_dir=code_dir)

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
            raise ExecutionError(f"CAMulator applications/train.py child failed with exit code {rc}.")

        if not os.path.isfile(native_ckpt):
            raise ExecutionError(f"CAMulator applications/train.py did not produce {native_ckpt}.")

        after_native = torch.load(native_ckpt, map_location="cpu", weights_only=False)
        after_epoch = int(after_native.get("epoch", -1)) if isinstance(after_native, dict) else -1
        if after_epoch <= prev_epoch:
            raise ExecutionError(
                f"CAMulator checkpoint epoch did not advance during segment {segment}: "
                f"before={prev_epoch}, after={after_epoch}."
            )

        steps_seen = prev_steps + bpe * (after_epoch - prev_epoch)
        trainable_keys: list[str] = []
        if os.path.isfile(step_state_path):
            with open(step_state_path, encoding="utf-8") as fh:
                step_doc = json.load(fh)
            steps_seen = int(step_doc.get("steps_seen") or steps_seen)
            trainable_keys = [str(k) for k in (step_doc.get("trainable_keys") or [])]
        if steps_seen <= prev_steps:
            raise ExecutionError(
                f"CAMulator optimizer steps did not advance during segment {segment}: "
                f"before={prev_steps}, after={steps_seen}."
            )

        _mirror_credit_ckpt(
            plan,
            native_ckpt,
            ckpt_path=ckpt_path,
            best_path=best_path,
            trainable_keys=trainable_keys,
            steps_seen=steps_seen,
        )
        _verify_credit_code_in_job(extra)
        return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--train":
        try:
            sys.exit(_train_segment(sys.argv[2], int(sys.argv[3])))
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            print(f"CAMulator training rank failed: {exc}", file=sys.stderr)
            sys.exit(1)
    if len(sys.argv) == 5 and sys.argv[1] == "--run-credit":
        try:
            sys.exit(_run_credit_child(sys.argv[2], int(sys.argv[3]), sys.argv[4]))
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            traceback.print_exc(file=sys.stderr)
            print(f"CAMulator applications/train.py child failed: {exc}", file=sys.stderr)
            sys.exit(1)
    sys.exit(
        "Usage: python -m aimip.train_backends.credit --train <run_dir> <segment> "
        "| --run-credit <run_dir> <segment> <cfg_path>"
    )
