"""Training backend for ArchesWeather (`archesweather`) and ArchesWeatherGen (`archesweathergen`).

Torch-free at module import time: all torch / hydra / omegaconf / tensordict / xarray / netCDF4
imports stay inside job hooks (`write_synthetic`, `fingerprint`, `smoke_forecast`, `--train`, and
`--run-hydra`).

Runs the authors' own entry point (`geoarches.main_hydra`) with their own experiment configs
(`experiment=aimip_archesweather` / `experiment=aimip_archesweathergen`) from the pinned
`INRIA/geoarches@4d0c77a1` tree (`geoarches_src.py`, BSD-3-Clause) inside an isolated child process
group under `venv-emu`. Optimizer, LR scheduler, precision (`16-mixed`), gradient clipping,
validation, and checkpoint resume (`exp_dir/checkpoints`) are all native to `geoarches.main_hydra`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..errors import ConfigError, ExecutionError, ValidationError
from ..geoarches_src import GEOARCHES_COMMIT, GEOARCHES_TREE_FILES, GEOARCHES_TREE_SHA256
from ..train_plan import EXPERIMENT_SUBDIR, load_plan, sha256_file

SUPPORTED: dict[str, dict[str, Any]] = {
    "archesweather": {
        "init_modes": ["checkpoint", "scratch"],
        "lora": False,
        "venv": "venv-emu",
        "trainer_pin": f"INRIA/geoarches@{GEOARCHES_COMMIT}",
        "network": "ArchesWeather-M (3D Swin atmospheric forecast module)",
        "loss": "geoarches.main_hydra (experiment=aimip_archesweather)",
        "optimizer": "AdamW + cosine warmup (geoarches ForecastModuleWithCond)",
    },
    "archesweathergen": {
        "init_modes": ["checkpoint", "scratch"],
        "lora": False,
        "venv": "venv-emu",
        "trainer_pin": f"INRIA/geoarches@{GEOARCHES_COMMIT}",
        "network": "ArchesWeatherGen (flow-matching DiffusionModule + 4-seed Mx4)",
        "loss": "geoarches.main_hydra (experiment=aimip_archesweathergen)",
        "optimizer": "AdamW + cosine warmup (geoarches DiffusionModule)",
    },
}

# Computed-at-init persistent buffers created by ArchesWeather layers (backbones/archesweather_layers.py:260).
_AW_OK_MISSING = ("attn.earth_position_index",)
_AW_FORCING_VARS = ["sea_surface_temperature", "sea_ice_cover"]
_AIMIP_TRAIN_YEARS = tuple(str(y) for y in range(1979, 2014))
_AIMIP_VAL_YEARS = ("2013", "2014", "2015")
_ERA5_EXTENSIONS = (".nc", ".nc4", ".h5", ".hdf5", ".grib", ".zarr")

_ENV_OVERRIDES: dict[str, str] = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "GIT_PYTHON_REFRESH": "quiet",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HYDRA_FULL_ERROR": "1",
}

# Scrubbed in the single-node main_hydra child env so Lightning runs world_size cleanly from `devices`.
_SCRUB_CHILD_ENV_KEYS: tuple[str, ...] = (
    "SLURM_JOB_ID",
    "SLURM_JOBID",
    "SLURM_NTASKS",
    "SLURM_NTASKS_PER_NODE",
    "SLURM_PROCID",
    "SLURM_LOCALID",
    "SLURM_NODEID",
    "SLURM_STEP_ID",
    "SLURM_STEP_NUM_TASKS",
    "SLURM_STEP_TASKS_PER_NODE",
    "SLURM_TASKS_PER_NODE",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "SLURM_JOB_NUM_NODES",
    "SLURM_NNODES",
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
)


# ----------------------------------------------------------------------------- helpers (torch-free)


def _resolve_data_root(opts: dict[str, Any]) -> str:
    from ..registry import resolve_data_dir

    reg = opts.get("registry_inputs") or {}
    return resolve_data_dir(reg.get("data_dir"), playground_dir=reg.get("playground_dir"))


def _resolve_geoarches_code_for_plan() -> tuple[str, str, int, bool]:
    """Locate and verify the pinned geoarches source tree without importing torch or writing bytecode."""
    from ..geoarches_src import code_dir, tree_digest
    from ..validators import validate_safe_path

    ovr = (os.environ.get("AIMIP_GEOARCHES_CODE") or "").strip()
    if ovr:
        geo_dir = validate_safe_path(ovr, label="AIMIP_GEOARCHES_CODE")
        if not os.path.isdir(geo_dir) or os.path.islink(geo_dir):
            raise ValidationError(f"AIMIP_GEOARCHES_CODE is missing or symlinked: {geo_dir}")
        digest, n_files = tree_digest(geo_dir)
        return geo_dir, digest, int(n_files), True

    home = os.environ.get("AIMIP_HOME") or os.environ.get("AIMIP_PLAYGROUND")
    candidates: list[str] = []
    emu_py = (os.environ.get("AIMIP_EMU_PYTHON") or "").strip()
    if emu_py:
        candidates.append(code_dir(emu_py))
    if home:
        candidates.append(os.path.join(home.rstrip("/"), "geoarches"))
    candidates.append(code_dir())
    candidates.append("/opt/aimip/geoarches")
    geo_dir = next((c for c in candidates if os.path.isdir(c) and not os.path.islink(c)), candidates[0])
    if not os.path.isdir(geo_dir) or os.path.islink(geo_dir):
        raise ConfigError(
            f"The geoarches source is not installed at {geo_dir}; reinstall with "
            "`install/install-native.sh --with-emu` (or set $AIMIP_GEOARCHES_CODE).",
            field="model",
        )
    digest, n_files = tree_digest(geo_dir)
    if (digest, n_files) != (GEOARCHES_TREE_SHA256, GEOARCHES_TREE_FILES):
        raise ValidationError(
            f"geoarches source tree at {geo_dir} does not match pinned commit {GEOARCHES_COMMIT[:12]} "
            f"(got {n_files} files / {digest}, expected {GEOARCHES_TREE_FILES} / {GEOARCHES_TREE_SHA256})."
        )
    return geo_dir, digest, int(n_files), False


def _verify_geoarches_code_in_job(extra: dict[str, Any]) -> str:
    """Re-verify the geoarches tree inside a compute job before adding it to sys.path."""
    from ..geoarches_src import tree_digest
    from ..validators import validate_safe_path

    root = validate_safe_path(str(extra["geoarches_code_dir"]), label="geoarches_code_dir")
    if not os.path.isdir(root) or os.path.islink(root):
        raise ValidationError(f"geoarches source directory missing or symlinked: {root}")
    digest, n_files = tree_digest(root)
    if extra.get("geoarches_is_override"):
        exp_sha = str(extra.get("geoarches_tree_sha256") or "")
        exp_files = extra.get("geoarches_tree_files")
        if not exp_sha or exp_files is None:
            raise ValidationError("Unverified geoarches override: missing pinned tree digest in training plan.")
        if (digest, int(n_files)) != (exp_sha, int(exp_files)):
            raise ValidationError(
                f"Tampered geoarches override ({root}): expected {exp_files} files / {exp_sha}, "
                f"got {n_files} / {digest}."
            )
    else:
        if (digest, int(n_files)) != (GEOARCHES_TREE_SHA256, GEOARCHES_TREE_FILES):
            raise ValidationError(
                f"geoarches source tree at {root} does not match pinned commit {GEOARCHES_COMMIT[:12]} "
                f"(got {n_files} files / {digest})."
            )
    return root


@contextlib.contextmanager
def _geoarches_code_context(extra: dict[str, Any]) -> Iterator[str]:
    """Verify geoarches and put it first on sys.path with bytecode writes disabled."""
    root = _verify_geoarches_code_in_job(extra)
    saved_sys_path = list(sys.path)
    prev_dont_write = sys.dont_write_bytecode
    prev_env_dw = os.environ.get("PYTHONDONTWRITEBYTECODE")
    try:
        sys.dont_write_bytecode = True
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        sys.path.insert(0, root)
        import geoarches

        if not os.path.realpath(geoarches.__file__).startswith(os.path.realpath(root) + os.sep):
            raise ExecutionError(f"geoarches imported from {geoarches.__file__}, expected {root}")
        yield root
    finally:
        sys.path[:] = saved_sys_path
        sys.dont_write_bytecode = prev_dont_write
        if prev_env_dw is None:
            os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
        else:
            os.environ["PYTHONDONTWRITEBYTECODE"] = prev_env_dw


@contextlib.contextmanager
def _quiet_git_python() -> Iterator[None]:
    """Scope GIT_PYTHON_REFRESH=quiet to the call that needs it and restore the caller's environment."""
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


def _build_hydra_child_env(
    base_env: dict[str, str] | None,
    *,
    geoarches_code_dir: str,
) -> dict[str, str]:
    """Build an isolated child environment for `geoarches.main_hydra` without mutating caller env."""
    env = dict(os.environ if base_env is None else base_env)
    for k in _SCRUB_CHILD_ENV_KEYS:
        env.pop(k, None)
    env.update(_ENV_OVERRIDES)
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{geoarches_code_dir}{os.pathsep}{old_pp}" if old_pp else geoarches_code_dir
    return env


def _dataset_file_names(ds_spec: dict[str, Any] | None) -> list[str]:
    import fnmatch

    if not isinstance(ds_spec, dict):
        return []
    listing = ds_spec.get("listing")
    entries = (
        listing.get("entries")
        if isinstance(listing, dict)
        else (listing if isinstance(listing, list) else None)
    )
    if isinstance(entries, list):
        out: list[str] = []
        for item in entries:
            if isinstance(item, (list, tuple)) and item:
                out.append(os.path.basename(str(item[0])))
            elif isinstance(item, dict) and item.get("name"):
                out.append(os.path.basename(str(item["name"])))
            elif isinstance(item, str):
                out.append(os.path.basename(item))
        return [n for n in out if os.path.splitext(n)[1].lower() in _ERA5_EXTENSIONS]
    files = ds_spec.get("files")
    if isinstance(files, list):
        out = []
        for item in files:
            if isinstance(item, dict) and item.get("name"):
                out.append(os.path.basename(str(item["name"])))
            elif isinstance(item, str):
                out.append(os.path.basename(item))
        return [n for n in out if os.path.splitext(n)[1].lower() in _ERA5_EXTENSIONS]
    path = ds_spec.get("path")
    pattern = str(ds_spec.get("file_pattern") or "*")
    if path and os.path.isdir(path):
        return sorted(
            n
            for n in os.listdir(path)
            if fnmatch.fnmatch(n, pattern) and os.path.splitext(n)[1].lower() in _ERA5_EXTENSIONS
        )
    return []


def _files_have_identical_content(path_a: str, path_b: str) -> bool:
    if os.path.realpath(path_a) == os.path.realpath(path_b):
        return True
    if os.path.exists(path_a) and os.path.exists(path_b):
        if os.path.samefile(path_a, path_b):
            return True
        if os.path.isfile(path_a) and os.path.isfile(path_b):
            if os.path.getsize(path_a) != os.path.getsize(path_b):
                return False
            return sha256_file(path_a) == sha256_file(path_b)
    return False


def _validate_real_era5_aimip_layout(spec_name: str, data_opts: dict[str, Any]) -> None:
    """Validate user-supplied ERA5 directories match `geoarches/dataloaders/era5.py:43-45` year tokens and have no conflicting basenames."""
    train_spec = (data_opts or {}).get("train")
    valid_spec = (data_opts or {}).get("valid")
    train_names = _dataset_file_names(train_spec)
    valid_names = _dataset_file_names(valid_spec)
    if not any(any(yr in name for yr in _AIMIP_TRAIN_YEARS) for name in train_names):
        raise ConfigError(
            f"{spec_name}: training data directory must contain ERA5 files named with aimip_train years "
            "(1979..2013, per geoarches/dataloaders/era5.py:43).",
            field="data",
        )
    if not any(any(yr in name for yr in _AIMIP_VAL_YEARS) for name in valid_names):
        raise ConfigError(
            f"{spec_name}: validation data directory must contain ERA5 files named with aimip_val years "
            "(2013, 2014, or 2015, per geoarches/dataloaders/era5.py:45).",
            field="valid",
        )
    tr_dir = str((train_spec or {}).get("path") or "")
    va_dir = str((valid_spec or {}).get("path") or "")
    if tr_dir and va_dir and os.path.realpath(tr_dir) != os.path.realpath(va_dir):
        shared_names = sorted(set(train_names) & set(valid_names))
        for fname in shared_names:
            src_tr = os.path.join(tr_dir, fname)
            src_va = os.path.join(va_dir, fname)
            if os.path.exists(src_tr) and os.path.exists(src_va) and not _files_have_identical_content(src_tr, src_va):
                raise ConfigError(
                    f"{spec_name}: --data and --valid-data both contain {fname!r} with different contents; "
                    "rename distinct shards or share a single identical boundary file.",
                    field="valid",
                )


def build_hydra_overrides(
    plan: dict[str, Any],
    *,
    data_dir: str,
    exp_dir: str,
    start_step: int,
    target_step: int,
    total_steps: int,
    init_ckpt_dir: str | None = None,
    seed_modelstore_dirs: list[str] | None = None,
) -> list[str]:
    """Compose exact Hydra CLI overrides for `geoarches.main_hydra` (`experiment=aimip_archesweather[gen]`).

    Only user-supplied values (data/stats paths, output dir, step limits, GPU/worker count, seed,
    and initial checkpoint on Segment 1) are overridden; optimizer, scheduler, precision (`16-mixed`),
    gradient clipping (`1`), validation, and checkpointing stay at the authors' values.
    """
    extra = plan["backend_extra"]
    sch = plan["schedule"]
    res = plan["resources"]
    is_gen = extra["kind"] == "gen"
    experiment = str(extra.get("experiment") or ("aimip_archesweathergen" if is_gen else "aimip_archesweather"))
    run_name = os.path.basename(plan["run_dir"].rstrip("/")) or str(plan["model"])

    step_delta = max(1, int(target_step) - int(start_step))
    ckpt_every = int(sch.get("checkpoint_every_n_batches") or 0)
    eff_every = ckpt_every if (0 < ckpt_every <= step_delta) else step_delta
    save_freq = eff_every

    num_workers = 0 if plan["smoke"] else int(sch.get("num_data_workers") or 0)
    limit_val = "1" if plan["smoke"] else "null"
    gpus_per_node = max(1, int(res["gpus_per_node"]))
    per_gpu_batch = max(1, int(sch["batch_size"]) // gpus_per_node)

    overrides = [
        f"experiment={experiment}",
        f"exp_dir={exp_dir}",
        f"name={run_name}",
        f"seed={int(sch['seed'])}",
        "cluster=local",
        f"cluster.batch_size={per_gpu_batch}",
        f"cluster.cpus={num_workers}",
        f"cluster.gpus={gpus_per_node}",
        f"max_steps={int(target_step)}",
        f"save_step_frequency={int(save_freq)}",
        f"module.module.num_training_steps={int(total_steps)}",
        f"dataloader.dataset.switch_recent_data_after_steps={int(total_steps)}",
        f"dataloader.dataset.path={data_dir}",
        f"dataloader.dataset.forcings_path={extra['forcing_file']}",
        f"dataloader.dataset.forcings_stats_path={extra['forcing_stats_file']}",
        f"stats.module.norm_file={extra['norm_stats_file']}",
        f"limit_val_batches={limit_val}",
        "log=False",
    ]
    if not plan.get("smoke") and sch.get("lr") is not None:
        overrides.append(f"module.module.lr={repr(float(sch['lr']))}")
    if is_gen:
        if extra.get("residual_stats_file"):
            overrides.append(
                f"module.compute_state_scaler_args.residual_stats_path={extra['residual_stats_file']}"
            )
        overrides.append("dataloader.dataset.pred_path=null")
        if seed_modelstore_dirs:
            joined = ",".join(seed_modelstore_dirs)
            overrides.append(f"module.module.load_deterministic_model=[{joined}]")
    if init_ckpt_dir is not None:
        overrides.append(f"+load_ckpt={init_ckpt_dir}")
    return overrides


# ----------------------------------------------------------------------------- backend interface


def plan_extra(spec: Any, init_mode: str, opts: dict[str, Any]) -> dict[str, Any]:
    """Validate pinned geoarches tree, staged Zenodo 22795233 files, and data layout; return strict JSON."""
    from ..emu_catalog import (
        AW_CKPT,
        AW_DIR,
        AW_FORCING,
        AW_FORCING_STATS,
        AW_GEN,
        AW_IC,
        AW_NORM_STATS,
        AW_RESIDUAL_STATS,
        AW_SEEDS,
    )

    if spec.name not in SUPPORTED:
        raise ConfigError(f"Unsupported geoarches model: {spec.name}", field="model")
    resources = opts["resources"]
    if int(resources["nodes"]) != 1:
        raise ConfigError(
            f"{spec.name}: multi-node training is not supported yet (--nodes 1 required; "
            "single-node multi-GPU via Lightning DDP is supported).",
            field="nodes",
        )
    data_opts = opts.get("data") or {}
    for split_key, flag_hint in (("train", "--train-start/--train-stop"), ("valid", "--valid-start/--valid-stop")):
        split_spec = data_opts.get(split_key)
        if isinstance(split_spec, dict) and split_spec.get("subset"):
            raise ConfigError(
                f"{spec.name}: date subsetting ({flag_hint}) is not supported because geoarches "
                "Era5Forecasting selects split windows by fixed domain year filters; pass filtered directories or --file-pattern.",
                field="data" if split_key == "train" else "valid",
            )
    if not opts.get("smoke"):
        _validate_real_era5_aimip_layout(spec.name, data_opts)

    data_root = _resolve_data_root(opts)
    geo_dir, geo_sha, geo_files, geo_ovr = _resolve_geoarches_code_for_plan()
    kind = "gen" if spec.name == "archesweathergen" else "mx4"
    experiment = "aimip_archesweathergen" if kind == "gen" else "aimip_archesweather"
    seed_dirs = [os.path.join(data_root, AW_DIR, s) for s in AW_SEEDS]
    gen_dir = os.path.join(data_root, AW_DIR, AW_GEN) if kind == "gen" else None
    train_model_dir = gen_dir if kind == "gen" else os.path.dirname(spec.checkpoint)
    config_yaml = os.path.join(train_model_dir, "config.yaml")
    norm_stats_file = os.path.join(data_root, AW_NORM_STATS)
    forcing_stats_file = os.path.join(data_root, AW_FORCING_STATS)
    forcing_file = os.path.join(data_root, AW_FORCING)
    ic_file = os.path.join(data_root, AW_IC)
    residual_stats_file = os.path.join(data_root, AW_RESIDUAL_STATS) if kind == "gen" else None

    required = [
        ("model config", config_yaml),
        ("normalization stats", norm_stats_file),
        ("forcing stats", forcing_stats_file),
        ("monthly forcing", forcing_file),
        ("initial condition", ic_file),
    ]
    if residual_stats_file is not None:
        required.append(("residual stats", residual_stats_file))
    if kind == "gen":
        for idx, sdir in enumerate(seed_dirs):
            required.append((f"deterministic seed{idx} config", os.path.join(sdir, "config.yaml")))
            required.append((f"deterministic seed{idx} checkpoint", os.path.join(sdir, AW_CKPT)))

    for label, path in required:
        if not os.path.isfile(path):
            raise ConfigError(
                f"{spec.name}: {label} not found at {path}",
                field="model",
                next_command=f"aimip fetch -m {spec.name}",
            )

    recipe_differences: list[dict[str, Any]] = []
    if kind == "gen":
        recipe_differences.append(
            {
                "key": "dataloader.dataset.pred_path",
                "classification": "u",
                "authors_default": "data/outputs/deterministic/aimip-archesweather-m4",
                "aimip_value": None,
                "reason": (
                    "Compute 4-seed Mx4 deterministic predictions on the fly under 16-mixed "
                    "(diffusion.py:185-189; permitted by archesweathergen-aimip.yaml:18) rather than "
                    "reading precomputed predictions from pred_path (era5pred-aimip.yaml:5)."
                ),
            }
        )

    return {
        "model": spec.name,
        "kind": kind,
        "experiment": experiment,
        "init_mode": init_mode,
        "data_root": data_root,
        "train_model_dir": train_model_dir,
        "config_yaml": config_yaml,
        "config_sha256": sha256_file(config_yaml),
        "seed_dirs": seed_dirs,
        "gen_dir": gen_dir,
        "ic_file": ic_file,
        "forcing_file": forcing_file,
        "forcing_stats_file": forcing_stats_file,
        "norm_stats_file": norm_stats_file,
        "residual_stats_file": residual_stats_file,
        "recipe_differences": recipe_differences,
        "geoarches_code_dir": geo_dir,
        "geoarches_tree_sha256": geo_sha,
        "geoarches_tree_files": int(geo_files),
        "geoarches_is_override": bool(geo_ovr),
    }


def trainer_argv(plan: dict[str, Any], segment: int) -> tuple[list[str], dict[str, str]]:
    """Return (argv, env_overrides) for one geoarches training segment coordinator."""
    from ..train_exec import _backend_python

    py = _backend_python(plan)
    argv = [py, "-I", "-B", "-m", "aimip.train_backends.geoarches", "--train", plan["run_dir"], str(int(segment))]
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


def _write_text_atomic(path: str, text: str) -> None:
    if os.path.islink(path):
        raise ValidationError(f"refusing symlinked {path}")
    parent = os.path.dirname(path)
    os.makedirs(parent, mode=0o755, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class _RepeatingDataset:
    """Repeat a small synthetic dataset while forwarding all underlying dataset attributes."""

    def __init__(self, base: Any, min_len: int) -> None:
        self._base = base
        self._base_len = len(base)
        self._len = max(self._base_len, int(min_len))

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> Any:
        return self._base[int(idx) % self._base_len]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _FrozenAvgDetWrapper:
    """Non-nn.Module frozen 4-seed average (ArchesWeather-Mx4) so det_model never enters state_dict()."""

    def __init__(self, det_modules: list[Any], torch_mod: Any) -> None:
        if not det_modules:
            raise ExecutionError("ArchesWeatherGen requires at least one frozen deterministic seed.")
        self._dets = list(det_modules)
        self._torch = torch_mod
        for m in self._dets:
            m.eval()
            if hasattr(m, "parameters"):
                for p in m.parameters():
                    p.requires_grad_(False)

    def eval(self) -> "_FrozenAvgDetWrapper":
        for m in self._dets:
            m.eval()
        return self

    def to(self, *args: Any, **kwargs: Any) -> "_FrozenAvgDetWrapper":
        for m in self._dets:
            m.to(*args, **kwargs)
        return self

    def __call__(self, batch: Any) -> Any:
        with self._torch.no_grad():
            preds = [m(batch) for m in self._dets]
            first = preds[0]
            if isinstance(first, dict) and not hasattr(first, "auto_batch_size_"):
                return {k: self._torch.stack([p[k] for p in preds], dim=0).mean(dim=0) for k in first}
            avg = self._torch.stack(preds, dim=0).mean(dim=0)
            return avg.auto_batch_size_() if hasattr(avg, "auto_batch_size_") else avg


class _MeanOf:
    """Average of deterministic geoarches seed predictions (ArchesWeather-Mx4)."""

    def __init__(self, modules: list[Any], torch_mod: Any) -> None:
        self.modules = list(modules)
        self.torch = torch_mod

    def __call__(self, batch: Any) -> Any:
        return self.torch.stack([m(batch) for m in self.modules], dim=0).mean(dim=0)


def _load_aw_module(
    model_dir: str,
    dotlist: list[str],
    *,
    ckpt_path: str | None = None,
    allow_unexpected: tuple[str, ...] = (),
    strict_ckpt: bool = False,
) -> tuple[Any, Any, int]:
    """Instantiate one geoarches module from config.yaml and optionally load & verify weights."""
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(os.path.join(model_dir, "config.yaml"))
    cfg.merge_with_dotlist(list(dotlist))
    module = instantiate(cfg.module.module, cfg.module, cfg.stats)
    base_checked = 0
    if ckpt_path is not None:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw.get("state_dict") if isinstance(raw, dict) else None
        if not isinstance(sd, dict):
            raise ExecutionError(f"Checkpoint {ckpt_path} has no state_dict.")
        if strict_ckpt:
            load_sd = (
                {k: v for k, v in sd.items() if not k.startswith(allow_unexpected)}
                if allow_unexpected
                else sd
            )
            module.load_state_dict(load_sd, strict=True)
        else:
            res = module.load_state_dict(sd, strict=False)
            bad_missing = [k for k in res.missing_keys if not k.endswith(_AW_OK_MISSING)]
            bad_unused = (
                [k for k in res.unexpected_keys if not k.startswith(allow_unexpected)]
                if allow_unexpected
                else list(res.unexpected_keys)
            )
            if bad_missing or bad_unused:
                raise ExecutionError(
                    f"{model_dir}: checkpoint does not match module "
                    f"(missing {bad_missing[:4]}, unused {bad_unused[:4]})"
                )
        for name, param in module.named_parameters():
            if name in sd and isinstance(sd[name], torch.Tensor):
                ref_t = sd[name].detach().cpu().to(dtype=param.dtype)
                if not torch.equal(param.detach().cpu(), ref_t):
                    raise ExecutionError(f"Initial parameter differs from checkpoint: {name}")
                base_checked += 1
        if base_checked == 0:
            raise ExecutionError(f"No input checkpoint parameters verified for {model_dir}.")
    return module, cfg, base_checked


def _open_era5_dataset(
    cfg: Any,
    data_dir: str,
    forcing_file: str,
    forcing_stats_file: str,
    *,
    domain: str = "aimip_train",
    multistep: int = 1,
    min_len: int = 1,
) -> tuple[Any, str]:
    """Open ERA5 NetCDF files with geoarches' Era5Forecast strictly under the declared *domain*."""
    from geoarches.dataloaders.era5 import Era5Forecast

    if not domain or not str(domain).strip():
        raise ExecutionError("Era5Forecast requires an explicit non-empty domain split selector.")
    dom = str(domain).strip()
    try:
        ds = Era5Forecast(
            stats_cfg=cfg.stats,
            path=data_dir.rstrip("/") + "/",
            domain=dom,
            lead_time_hours=24,
            load_prev=True,
            multistep=int(multistep),
            variables=cfg.stats.module.variables,
            dimension_indexers=dict(level=cfg.stats.module.levels),
            warning_on_nan=False,
            interpolate_input="zero_after_norm",
            forcings_path=forcing_file,
            forcings_stats_path=forcing_stats_file,
            forcing_vars=list(_AW_FORCING_VARS),
        )
    except Exception as exc:
        raise ExecutionError(
            f"Could not open Era5Forecast dataset under {data_dir} for domain={dom!r}: {type(exc).__name__}: {exc}"
        ) from exc
    n_items = len(ds)
    if n_items < int(min_len):
        raise ExecutionError(
            f"Era5Forecast dataset under {data_dir} for domain={dom!r} has {n_items} sample(s) "
            f"(minimum required: {int(min_len)})."
        )
    return ds, dom


def _extract_var_mean_std(stats_ds: Any, var_name: str, ref_arr: Any) -> tuple[Any, Any]:
    """Extract finite mean/std arrays broadcastable to *ref_arr* from stats_ds or ref_arr fallback."""
    import numpy as np

    if stats_ds is not None and var_name in stats_ds.data_vars:
        da = stats_ds[var_name]
        mean_val = None
        std_val = None
        for dim in ("stat", "stats", "statistic"):
            if dim in da.dims:
                coords = [str(x) for x in da.coords[dim].values]
                if "mean" in coords and "std" in coords:
                    mean_val = np.asarray(da.sel({dim: "mean"}).values, dtype=np.float32)
                    std_val = np.asarray(da.sel({dim: "std"}).values, dtype=np.float32)
                    break
        if mean_val is not None and std_val is not None:
            while mean_val.ndim < ref_arr.ndim:
                mean_val = mean_val[..., None]
                std_val = std_val[..., None]
            try:
                m_b = np.broadcast_to(mean_val, ref_arr.shape).astype(np.float32, copy=False)
                s_b = np.broadcast_to(std_val, ref_arr.shape).astype(np.float32, copy=False)
                m_b = np.where(np.isfinite(m_b), m_b, 0.0)
                s_b = np.where(np.isfinite(s_b) & (s_b > 0.0), s_b, 1.0)
                return m_b, s_b
            except ValueError:
                pass
    finite = ref_arr[np.isfinite(ref_arr)]
    m_s = float(np.mean(finite)) if finite.size else 0.0
    s_s = float(np.std(finite)) if finite.size else 1.0
    if not math.isfinite(m_s):
        m_s = 0.0
    if not math.isfinite(s_s) or s_s == 0.0:
        s_s = 1.0
    return (
        np.full(ref_arr.shape, m_s, dtype=np.float32),
        np.full(ref_arr.shape, s_s, dtype=np.float32),
    )


def _write_synthetic_era5_nc(
    target_dir: str,
    *,
    nc_filename: str,
    start_iso: str,
    n_frames: int,
    freq: str,
    seed: int,
    ref_ic_path: str,
    norm_stats_path: str,
) -> str:
    """Write one synthetic ERA5 NetCDF into *target_dir* matching the exact staged reference schema."""
    import numpy as np
    import pandas as pd
    import xarray as xr

    os.makedirs(target_dir, mode=0o755, exist_ok=True)
    rng = np.random.default_rng(seed)
    times = pd.date_range(start_iso, periods=int(n_frames), freq=freq)

    with xr.open_dataset(ref_ic_path) as ref_ic, xr.open_dataset(norm_stats_path) as norm_ds:
        time_dim = "time" if "time" in ref_ic.dims else next(iter(ref_ic.dims))
        coords = {k: ref_ic.coords[k] for k in ref_ic.coords if k != time_dim and time_dim not in ref_ic.coords[k].dims}
        coords[time_dim] = times
        data_vars: dict[str, Any] = {}
        for vname, da in ref_ic.data_vars.items():
            if time_dim not in da.dims:
                data_vars[vname] = da.copy()
                continue
            ref_slice = np.asarray(da.isel({time_dim: 0}).values, dtype=np.float32)
            nan_mask = np.isnan(ref_slice)
            mean_a, std_a = _extract_var_mean_std(norm_ds, str(vname), ref_slice)
            noise = rng.standard_normal((int(n_frames), *ref_slice.shape), dtype=np.float32)
            syn = mean_a[None] + 0.1 * std_a[None] * noise
            if str(vname) == "sea_ice_cover":
                np.clip(syn, 0.0, 1.0, out=syn)
            if nan_mask.any():
                syn = np.where(nan_mask[None], np.nan, syn)
            new_dims = (time_dim, *[d for d in da.dims if d != time_dim])
            data_vars[vname] = (new_dims, syn.astype(np.float32, copy=False), dict(da.attrs))
        syn_ds = xr.Dataset(data_vars=data_vars, coords=coords, attrs={"aimip_note": "Synthetic plumbing test data."})

    nc_path = os.path.join(target_dir, nc_filename)
    fd, tmp_nc = tempfile.mkstemp(prefix=".syn-era5-", suffix=".nc", dir=target_dir)
    os.close(fd)
    try:
        syn_ds.to_netcdf(tmp_nc, engine="netcdf4")
        os.chmod(tmp_nc, 0o644)
        os.replace(tmp_nc, nc_path)
    finally:
        if os.path.exists(tmp_nc):
            os.unlink(tmp_nc)
    return nc_path


def write_synthetic(plan: dict[str, Any], out_dir: str) -> dict[str, Any]:
    """Write tier-1 6-hourly synthetic ERA5 files matching `era5-aimip` (`aimip_train` 1990 + `aimip_val` 2014)."""
    with _quiet_git_python():
        from omegaconf import OmegaConf

        extra = plan["backend_extra"]
        sch = plan["schedule"]
        cfg = OmegaConf.load(extra["config_yaml"])
        dot = [f"stats.module.norm_file={extra['norm_stats_file']}"]
        if extra.get("kind") == "gen" and extra.get("residual_stats_file"):
            dot.append(f"stats.module.residual_stats_path={extra['residual_stats_file']}")
        cfg.merge_with_dotlist(dot)
        ds_cfg = getattr(getattr(cfg, "dataloader", None), "dataset", None)
        multistep = int(ds_cfg.get("multistep", 1)) if ds_cfg is not None and hasattr(ds_cfg, "get") else 1

        # Era5Forecast with aimip_train / aimip_val uses timedelta=6h, lead_time_hours=24h, load_prev=True
        # (geoarches/dataloaders/era5.py:108-118,570-578), so offset = (multistep + 1) * 4 frames.
        gpus_per_node = max(1, int(plan["resources"].get("gpus_per_node", 1)))
        bpe = int(sch.get("batches_per_epoch") or 5)
        bsz = int(sch.get("batch_size") or gpus_per_node)
        offset_frames = (multistep + 1) * 4
        n_train_frames = offset_frames + bpe * bsz
        n_valid_frames = offset_frames + max(4 * gpus_per_node, bsz * 2)
        seed = int(sch.get("seed") or 0)

        os.makedirs(out_dir, mode=0o755, exist_ok=True)
        os.makedirs(os.path.join(out_dir, "train"), mode=0o755, exist_ok=True)
        os.makedirs(os.path.join(out_dir, "valid"), mode=0o755, exist_ok=True)
        era5_dir = os.path.join(out_dir, "era5")
        os.makedirs(era5_dir, mode=0o755, exist_ok=True)

        # Remove stale files and cached XarrayDataset index (netcdf.py:136-138,154-155).
        stale_index = os.path.join(out_dir, "era5_index.json")
        if os.path.isfile(stale_index):
            os.unlink(stale_index)
        for existing in os.listdir(era5_dir):
            if existing.endswith(".nc"):
                os.unlink(os.path.join(era5_dir, existing))

        train_nc = "era5_1990.nc"
        valid_nc = "era5_2014.nc"
        _write_synthetic_era5_nc(
            era5_dir,
            nc_filename=train_nc,
            start_iso="1990-01-01T00:00:00",
            n_frames=n_train_frames,
            freq="6h",
            seed=seed,
            ref_ic_path=extra["ic_file"],
            norm_stats_path=extra["norm_stats_file"],
        )
        _write_synthetic_era5_nc(
            era5_dir,
            nc_filename=valid_nc,
            start_iso="2014-01-01T00:00:00",
            n_frames=n_valid_frames,
            freq="6h",
            seed=seed + 1,
            ref_ic_path=extra["ic_file"],
            norm_stats_path=extra["norm_stats_file"],
        )

        # Verify both aimip_train and aimip_val open cleanly against the staged 1978-2024 forcing file.
        with _geoarches_code_context(extra):
            tr_ds, tr_dom = _open_era5_dataset(
                cfg,
                era5_dir,
                extra["forcing_file"],
                extra["forcing_stats_file"],
                domain="aimip_train",
                multistep=multistep,
                min_len=max(1, bpe * bsz),
            )
            val_ds, val_dom = _open_era5_dataset(
                cfg,
                era5_dir,
                extra["forcing_file"],
                extra["forcing_stats_file"],
                domain="aimip_val",
                multistep=multistep,
                min_len=1,
            )

        return {
            "model": plan["model"],
            "kind": extra["kind"],
            "era5_dir": era5_dir,
            "train_frames": n_train_frames,
            "valid_frames": n_valid_frames,
            "train_samples": len(tr_ds),
            "valid_samples": len(val_ds),
            "cadence_hours": 6,
            "multistep": multistep,
            "nc_filename": train_nc,
            "valid_nc_filename": valid_nc,
            "dataset_domain": tr_dom,
            "val_domain": val_dom,
            "forcing_file": extra["forcing_file"],
            "surface_variables": [str(v) for v in cfg.stats.module.variables["surface"]],
            "level_variables": [str(v) for v in cfg.stats.module.variables["level"]],
            "levels": [float(x) for x in cfg.stats.module.levels],
        }


def fingerprint(ckpt_path: str) -> dict[str, str]:
    """Return {param_name: tensor_sha256} for trained weights in *ckpt_path*."""
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict") if isinstance(ck, dict) else None
    if not isinstance(sd, dict):
        raise ExecutionError(f"Checkpoint {ckpt_path} has no state_dict.")
    keys = ck.get("trainable_keys")
    if isinstance(keys, list) and keys:
        missing = [k for k in keys if k not in sd]
        if missing:
            raise ExecutionError(f"Checkpoint {ckpt_path} missing trainable weights: {missing[:4]}")
        return {k: _tensor_digest(sd[k]) for k in keys}
    return {
        k: _tensor_digest(v)
        for k, v in sd.items()
        if isinstance(v, torch.Tensor) and not k.startswith("det_model.")
    }


def smoke_forecast(plan: dict[str, Any], ckpt_path: str, steps: int) -> dict[str, Any]:
    """Run *steps* daily rollout steps through geoarches with the trained checkpoint and synchronous I/O."""
    with _quiet_git_python():
        import numpy as np
        import pandas as pd
        import torch
        from tensordict import TensorDict

        from ..emu_catalog import AW_CKPT

        extra = plan["backend_extra"]
        executed_sha = sha256_file(ckpt_path)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with _geoarches_code_context(extra):
            from geoarches.dataloaders import nan_util
            from geoarches.dataloaders.era5 import Era5Forecast

            norm_dot = [f"stats.module.norm_file={extra['norm_stats_file']}"]
            if extra["kind"] == "gen":
                dot = norm_dot + [
                    f"stats.module.residual_stats_path={extra['residual_stats_file']}",
                    "module.module.load_deterministic_model=false",
                ]
                module, cfg, _ = _load_aw_module(
                    extra["train_model_dir"],
                    dot,
                    ckpt_path=ckpt_path,
                    allow_unexpected=("det_model.",),
                    strict_ckpt=True,
                )
                seeds = []
                for sdir in extra["seed_dirs"]:
                    sm, _, _ = _load_aw_module(sdir, norm_dot, ckpt_path=os.path.join(sdir, AW_CKPT))
                    seeds.append(sm.to(dev).eval())
                mx4 = _MeanOf(seeds, torch)
                orig_decode = module.embedder.decode
                module.embedder.decode = lambda x: orig_decode(x).auto_batch_size_()
                module.det_model = lambda b: mx4(b).auto_batch_size_()
                module = module.to(dev).eval()
                seed_val = int(plan["schedule"]["seed"])
                step_fn = lambda batch, idx: module.sample(batch, seed=seed_val + 1000 * idx, disable_tqdm=True)
            else:
                module, cfg, _ = _load_aw_module(
                    extra["train_model_dir"], norm_dot, ckpt_path=ckpt_path, strict_ckpt=True
                )
                module = module.to(dev).eval()
                step_fn = lambda batch, idx: module(batch)

            ic_tmp = tempfile.mkdtemp(prefix="aimip-aw-s4-ic-")
            try:
                ic_link = os.path.join(ic_tmp, os.path.basename(extra["ic_file"]))
                os.symlink(extra["ic_file"], ic_link)
                ds = Era5Forecast(
                    stats_cfg=cfg.stats,
                    path=ic_tmp + "/",
                    domain="aimip_rollout_z00",
                    lead_time_hours=24,
                    load_prev=True,
                    multistep=1,
                    variables=cfg.stats.module.variables,
                    dimension_indexers=dict(level=cfg.stats.module.levels),
                    warning_on_nan=False,
                    interpolate_input="zero_after_norm",
                    forcings_path=extra["forcing_file"],
                    forcings_stats_path=extra["forcing_stats_file"],
                    forcing_vars=list(_AW_FORCING_VARS),
                )
                ic = ds[0]
                t_aw = pd.Timestamp(int(ic["timestamp"]), unit="s")
                land = {k: ic["nan_mask"][k][None].to(dev) for k in ("surface", "level")}
                mean = {k: ds.data_mean[k].to(dev) for k in ("surface", "level")}
                std = {k: ds.data_std[k].to(dev) for k in ("surface", "level")}
                sv = [str(v) for v in cfg.stats.module.variables["surface"]]
                lv = [str(v) for v in cfg.stats.module.variables["level"]]

                batch = {k: v[None].to(dev) for k, v in ic.items() if k not in ("next_state", "nan_mask")}
                for k in ("state", "prev_state"):
                    batch[k] = batch[k].auto_batch_size_()

                bad: list[str] = []
                torch.manual_seed(int(plan["schedule"]["seed"]))
                with torch.inference_mode():
                    for i in range(int(steps)):
                        t_cur = t_aw + pd.Timedelta(days=i)
                        f = ds.load_forcings(np.datetime64(t_cur.to_datetime64()))
                        f = nan_util.post_norm_interpolate_nans(
                            (f - ds.forcings_mean) / ds.forcings_std, "zero_after_norm"
                        )
                        batch["forcings"] = f[None].to(dev)
                        batch["timestamp"] = torch.tensor([int(t_cur.timestamp())], device=dev)
                        batch["hour_of_day"] = torch.tensor([0], device=dev)
                        batch["day_of_year"] = torch.tensor([t_cur.dayofyear], device=dev)
                        batch["month"] = torch.tensor([t_cur.month], device=dev)
                        pred = step_fn(batch, i)
                        phys_s = (pred["surface"] * std["surface"] + mean["surface"]).detach().cpu().numpy()[0, :, 0]
                        phys_l = (pred["level"] * std["level"] + mean["level"]).detach().cpu().numpy()[0]
                        ocean = ~land["surface"][0, :, 0].detach().cpu().numpy()
                        for idx, name in enumerate(sv):
                            arr = (
                                phys_s[idx][ocean[idx]]
                                if name in ("sea_surface_temperature", "sea_ice_cover")
                                else phys_s[idx]
                            )
                            if not np.isfinite(arr).all() and f"surface:{name}" not in bad:
                                bad.append(f"surface:{name}")
                        for idx, name in enumerate(lv):
                            if not np.isfinite(phys_l[idx]).all() and f"level:{name}" not in bad:
                                bad.append(f"level:{name}")
                        fed = TensorDict(
                            surface=torch.where(land["surface"], 0.0, pred["surface"]),
                            level=pred["level"].clone(),
                        ).auto_batch_size_()
                        batch["prev_state"], batch["state"] = batch["state"], fed
                if dev.type == "cuda":
                    torch.cuda.synchronize()
            finally:
                shutil.rmtree(ic_tmp, ignore_errors=True)

            variables_checked = len(sv) + len(lv)
            all_finite = variables_checked > 0 and not bad
            return {
                "ok": bool(all_finite),
                "steps": int(steps),
                "all_finite": all_finite,
                "variables_checked": variables_checked,
                "non_finite_variables": bad,
                "executed_checkpoint_sha256": executed_sha,
            }


# ----------------------------------------------------------------------------- native main_hydra helpers


def _stage_seed_modelstore(modelstore_root: str, extra: dict[str, Any]) -> list[str]:
    """Stage `<modelstore_root>/aimip-archesweather-m-seed{0..3}/` in geoarches `load_module` layout."""
    from omegaconf import OmegaConf

    from ..emu_catalog import AW_CKPT

    staged: list[str] = []
    for sdir in extra["seed_dirs"]:
        name = os.path.basename(sdir.rstrip("/"))
        dst = os.path.join(modelstore_root, name)
        ckpt_sub = os.path.join(dst, "checkpoints")
        os.makedirs(ckpt_sub, mode=0o755, exist_ok=True)
        link_path = os.path.join(ckpt_sub, AW_CKPT)
        src_ckpt = os.path.join(sdir, AW_CKPT)
        if os.path.lexists(link_path):
            os.unlink(link_path)
        os.symlink(src_ckpt, link_path)
        cfg = OmegaConf.load(os.path.join(sdir, "config.yaml"))
        cfg.merge_with_dotlist([f"stats.module.norm_file={extra['norm_stats_file']}"])
        _write_text_atomic(os.path.join(dst, "config.yaml"), OmegaConf.to_yaml(cfg, resolve=False))
        staged.append(dst)
    return staged


def _stage_init_checkpoint(
    plan: dict[str, Any],
    modelstore_root: str,
    *,
    seed_modelstore_dirs: list[str] | None,
) -> tuple[str, dict[str, Any]]:
    """Strictly verify the published checkpoint against fresh `pl_module` and stage for `main_hydra` `+load_ckpt`.

    - Every non-exception key MUST match in name, shape, and dtype.
    - Only computed-at-init buffers in `_AW_OK_MISSING` (e.g. `attn.earth_position_index`) may be
      copied from the freshly instantiated `pl_module` and recorded in the returned receipt.
    - For `archesweathergen`, the `det_model.*` keys in the published checkpoint belong to a single
      `det_model` saved under a different config (`diffusion.py:80-81`) and are dropped by the
      authors' own loader (`base_module.py:84`). They are replaced with the 4 verified AIMIP seeds
      (`det_model.core.0..3.*`, matching `archesweathergen-aimip.yaml:18-22` and
      `aimip/emu_job.py:1011-1032`) and recorded in the receipt.
    """
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    extra = plan["backend_extra"]
    is_gen = extra["kind"] == "gen"
    init_ckpt_path = plan["init"]["checkpoint_path"]
    raw = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
    pub_sd = raw.get("state_dict") if isinstance(raw, dict) else None
    if not isinstance(pub_sd, dict) or not pub_sd:
        raise ExecutionError(f"Published checkpoint {init_ckpt_path} has no state_dict.")

    with _geoarches_code_context(extra) as geo_dir:
        config_dir = os.path.join(geo_dir, "geoarches", "configs")
        ov = [
            f"experiment={extra['experiment']}",
            f"stats.module.norm_file={extra['norm_stats_file']}",
        ]
        if is_gen:
            ov.append(f"module.compute_state_scaler_args.residual_stats_path={extra['residual_stats_file']}")
            if seed_modelstore_dirs:
                ov.append("module.module.load_deterministic_model=[" + ",".join(seed_modelstore_dirs) + "]")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="config", overrides=ov)
        OmegaConf.resolve(cfg)
        fresh = instantiate(cfg.module.module, cfg.module, cfg.stats)

    fresh_sd = fresh.state_dict()
    param_names = {n for n, _ in fresh.named_parameters()}
    buffer_names = {n for n, _ in fresh.named_buffers()}

    if is_gen:
        dropped_det_keys = sorted(k for k in pub_sd if k.startswith("det_model."))
        pub_filtered = {k: v for k, v in pub_sd.items() if not k.startswith("det_model.")}
        expected_keys = {k for k in fresh_sd if not k.startswith("det_model.")}
    else:
        dropped_det_keys = []
        pub_filtered = dict(pub_sd)
        expected_keys = set(fresh_sd.keys())

    unexpected = sorted(k for k in pub_filtered if k not in expected_keys)
    missing = sorted(k for k in expected_keys if k not in pub_filtered)
    bad_missing = [
        k
        for k in missing
        if (k in param_names) or (k not in buffer_names) or not k.endswith(_AW_OK_MISSING)
    ]
    if unexpected or bad_missing:
        raise ExecutionError(
            f"{plan['model']}: strict warm-start check failed for {init_ckpt_path} "
            f"(unexpected={unexpected[:4]}, missing={bad_missing[:4]})."
        )

    staged_sd: dict[str, Any] = {}
    verified_tensors = 0
    for k in sorted(expected_keys):
        exp_t = fresh_sd[k]
        if k in pub_filtered:
            src_t = pub_filtered[k]
            if not isinstance(src_t, torch.Tensor):
                raise ExecutionError(f"{plan['model']}: non-tensor entry {k!r} in {init_ckpt_path}.")
            if tuple(src_t.shape) != tuple(exp_t.shape) or src_t.dtype != exp_t.dtype:
                raise ExecutionError(
                    f"{plan['model']}: shape/dtype mismatch for {k!r}: "
                    f"ckpt={tuple(src_t.shape)}/{src_t.dtype} vs model={tuple(exp_t.shape)}/{exp_t.dtype}."
                )
            staged_sd[k] = src_t.detach().cpu().clone()
            verified_tensors += 1
        else:
            # Verified computed-at-init buffer in _AW_OK_MISSING; copy from fresh __init__.
            staged_sd[k] = exp_t.detach().cpu().clone()

    if is_gen:
        for k, v in fresh_sd.items():
            if k.startswith("det_model."):
                staged_sd[k] = v.detach().cpu().clone()

    # Verify the assembled checkpoint loads into fresh pl_module with strict=True.
    fresh.load_state_dict(staged_sd, strict=True)
    del fresh
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    init_dir = os.path.join(modelstore_root, "init-ckpt")
    ckpt_sub = os.path.join(init_dir, "checkpoints")
    os.makedirs(ckpt_sub, mode=0o755, exist_ok=True)
    staged_ckpt_path = os.path.join(ckpt_sub, "checkpoint.ckpt")
    _atomic_torch_save({"state_dict": staged_sd}, staged_ckpt_path)

    receipt = {
        "source_checkpoint": init_ckpt_path,
        "staged_checkpoint": staged_ckpt_path,
        "base_parameters_checked": int(verified_tensors),
        "copied_computed_buffers": missing,
        "dropped_published_det_model_keys": len(dropped_det_keys),
        "dropped_published_det_model_note": (
            "Single det_model saved under a different config (diffusion.py:80-81); "
            "dropped by the authors' loader (base_module.py:84) and replaced by the 4-seed AvgModule."
            if dropped_det_keys
            else None
        ),
        "recipe_differences": extra.get("recipe_differences", []),
    }
    return init_dir, receipt


def _find_latest_lightning_ckpt(exp_dir: str) -> str | None:
    """Return the latest Lightning checkpoint in `<exp_dir>/checkpoints` (highest global_step, then mtime)."""
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    candidates = [
        os.path.join(ckpt_dir, name)
        for name in os.listdir(ckpt_dir)
        if name.endswith(".ckpt") and name != "aimip-best.ckpt" and os.path.isfile(os.path.join(ckpt_dir, name))
    ]
    if not candidates:
        return None

    def _sort_key(path: str) -> tuple[int, float]:
        m = re.search(r"global_step=(\d+)", os.path.basename(path))
        step = int(m.group(1)) if m else -1
        return (step, os.path.getmtime(path))

    candidates.sort(key=_sort_key)
    return candidates[-1]


def _read_lightning_global_step(ckpt_path: str) -> int:
    """Read `global_step` directly from a PyTorch Lightning `.ckpt` file."""
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "global_step" not in ck:
        raise ExecutionError(f"Lightning checkpoint {ckpt_path} is missing `global_step`.")
    return int(ck["global_step"])


def _resolve_shared_era5_dir(plan: dict[str, Any], train_root: str, state_root: str) -> str:
    """Return a single directory visible to both `aimip_train` and `aimip_val` in `geoarches.main_hydra`."""
    smoke_meta = os.path.join(state_root, "smoke-data.json")
    if plan["smoke"] and os.path.isfile(smoke_meta):
        with open(smoke_meta, encoding="utf-8") as fh:
            doc = json.load(fh)
        if doc.get("era5_dir") and os.path.isdir(doc["era5_dir"]):
            return str(doc["era5_dir"])

    train_spec = plan["data"]["train"]
    valid_spec = plan["data"].get("valid") or train_spec
    train_path = os.path.realpath(train_spec["path"])
    valid_path = os.path.realpath(valid_spec.get("path") or train_path)
    train_names = _dataset_file_names(train_spec)
    valid_names = _dataset_file_names(valid_spec)
    if train_path == valid_path:
        all_era5 = sorted(n for n in os.listdir(train_path) if os.path.splitext(n)[1].lower() in _ERA5_EXTENSIONS)
        if sorted(set(train_names) | set(valid_names)) == all_era5:
            return train_path

    # Expose ONLY selected listing entries in one symlink directory for main_hydra, refusing distinct-content collisions.
    merged = os.path.join(train_root, "era5-merged")
    os.makedirs(merged, mode=0o755, exist_ok=True)
    for existing in os.listdir(merged):
        ep = os.path.join(merged, existing)
        if os.path.islink(ep):
            os.unlink(ep)
    stale_idx = os.path.join(train_root, "era5-merged_index.json")
    if os.path.isfile(stale_idx):
        os.unlink(stale_idx)
    sources_by_name: dict[str, str] = {}
    for src_dir, names in ((train_path, train_names), (valid_path, valid_names)):
        for fname in sorted(names):
            src = os.path.join(src_dir, fname)
            if fname in sources_by_name:
                if not _files_have_identical_content(sources_by_name[fname], src):
                    raise ConfigError(
                        f"{plan['model']}: conflicting files named {fname!r} in training ({sources_by_name[fname]}) "
                        f"and validation ({src}) directories.",
                        field="valid",
                    )
                continue
            sources_by_name[fname] = src
            os.symlink(src, os.path.join(merged, fname))
    return merged


def _extract_geoarches_val_metric(metrics: Any) -> tuple[str, float] | None:
    if not isinstance(metrics, dict):
        return None

    def _as_finite(val: Any) -> float | None:
        if hasattr(val, "detach"):
            val = float(val.detach().mean().cpu().item())
        elif isinstance(val, (int, float)):
            val = float(val)
        else:
            return None
        return val if math.isfinite(val) else None

    for key in ("val_loss", "val/loss"):
        if key in metrics and (fv := _as_finite(metrics[key])) is not None:
            return key, fv
    for key in sorted(metrics):
        if str(key).startswith("val_loss/") and (fv := _as_finite(metrics[key])) is not None:
            return str(key), fv
    for prefix, label in (
        ("crps_", "val_crps_mean"),
        ("val_crps_", "val_crps_mean"),
        ("mse_", "val_mse_mean"),
        ("val_mse_", "val_mse_mean"),
    ):
        vals = [fv for k in sorted(metrics) if str(k).startswith(prefix) and (fv := _as_finite(metrics[k])) is not None]
        if vals:
            return label, sum(vals) / len(vals)
    return None


def _build_geoarches_payload(
    plan: dict[str, Any],
    lightning_ckpt_path: str,
    state_root: str,
    *,
    val_metric: float | None = None,
    best_val_metric: float | None = None,
) -> tuple[dict[str, Any], int]:
    import torch

    ck = torch.load(lightning_ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or not isinstance(ck.get("state_dict"), dict):
        raise ExecutionError(f"Malformed Lightning checkpoint: {lightning_ckpt_path}")
    global_step = int(ck.get("global_step", 0))
    sch = plan["schedule"]
    steps_per_epoch = int(sch["batches_per_epoch"]) if sch.get("batches_per_epoch") else max(1, global_step)
    committed_epoch = global_step // steps_per_epoch if steps_per_epoch > 0 else int(ck.get("epoch", 0))
    cur_epoch_batches = global_step % steps_per_epoch if steps_per_epoch > 0 else 0

    sd = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in ck["state_dict"].items()}
    trainable_keys: list[str] = []
    init_path = os.path.join(state_root, "smoke-initial.json")
    if os.path.isfile(init_path):
        with open(init_path, encoding="utf-8") as fh:
            init_doc = json.load(fh)
        t_map = init_doc.get("trainable") or {}
        if isinstance(t_map, dict) and t_map:
            trainable_keys = sorted(t_map.keys())
    if not trainable_keys:
        trainable_keys = sorted(
            k for k, v in sd.items() if isinstance(v, torch.Tensor) and not k.startswith("det_model.")
        )

    payload: dict[str, Any] = {
        "epoch": int(committed_epoch),
        "num_batches_seen": int(global_step),
        "current_epoch_num_batches_seen": int(cur_epoch_batches),
        "global_step": int(global_step),
        "lightning_epoch": int(ck.get("epoch", 0)),
        "lightning_ckpt_path": lightning_ckpt_path,
        "optimization": ck.get("optimizer_states", []),
        "state_dict": sd,
        "trainable_keys": trainable_keys,
        "model": plan["model"],
        "backend": plan["backend"],
        "plan_digest": plan["digest"],
    }
    if val_metric is not None:
        payload["validation_metric"] = float(val_metric)
    if best_val_metric is not None:
        payload["best_validation_metric"] = float(best_val_metric)
    return payload, global_step


def _mirror_lightning_ckpt(
    plan: dict[str, Any],
    lightning_ckpt_path: str,
    *,
    ckpt_path: str,
    best_path: str,
    state_root: str,
    val_metric: float | None = None,
) -> int:
    """Mirror Lightning's native `.ckpt` into `ckpt.tar` and sync `best_ckpt.tar` to the best validation step (or latest if unvalidated)."""
    from . import decide_best_checkpoint_write

    payload, global_step = _build_geoarches_payload(plan, lightning_ckpt_path, state_root)
    write_best, best_src, last_val, best_val = decide_best_checkpoint_write(
        state_root,
        step=global_step,
        best_path=best_path,
        latest_ckpt_src=lightning_ckpt_path,
        val_metric=val_metric,
    )
    if last_val is not None:
        payload["validation_metric"] = last_val
    if best_val is not None:
        payload["best_validation_metric"] = best_val
    _atomic_torch_save(payload, ckpt_path)
    if write_best:
        best_payload = (
            payload
            if os.path.abspath(best_src) == os.path.abspath(lightning_ckpt_path)
            else _build_geoarches_payload(
                plan, best_src, state_root, val_metric=best_val, best_val_metric=best_val
            )[0]
        )
        _atomic_torch_save(best_payload, best_path)
    return global_step


def _normalize_batch_tensordicts(batch: Any) -> None:
    """Align TensorDict batch_size metadata in *batch* for tensordict >= 0.15 (matches emu_job.py:1024-1030).

    geoarches pins tensordict < 0.14 where binary ops between TensorDicts of different batch sizes
    (e.g. `batch["next_state"]` with `batch_size=[B]` because `interpolate_target=none` vs
    `tensordict_apply(...)` with `batch_size=[B, 6]`) act leaf by leaf. In tensordict >= 0.15,
    mismatched batch sizes broadcast and add an extra dimension (5D -> 6D) at `diffusion.py:218`.
    Calling `.auto_batch_size_()` aligns metadata only without altering any numerical values.
    """
    if isinstance(batch, dict):
        for val in batch.values():
            if hasattr(val, "auto_batch_size_"):
                val.auto_batch_size_()


def _apply_tensordict_auto_batch_size_compat(pl_module: Any) -> None:
    """Restore leaf-by-leaf TensorDict arithmetic on `DiffusionModule` under tensordict >= 0.15."""
    if getattr(pl_module, "_aimip_td_compat_applied", False):
        return
    embedder = getattr(pl_module, "embedder", None)
    if embedder is not None and hasattr(embedder, "decode"):
        orig_decode = embedder.decode

        def _decode_compat(x: Any) -> Any:
            out = orig_decode(x)
            return out.auto_batch_size_() if hasattr(out, "auto_batch_size_") else out

        embedder.decode = _decode_compat

    det_model = getattr(pl_module, "det_model", None)
    if det_model is not None and hasattr(det_model, "register_forward_hook"):
        det_model.register_forward_hook(
            lambda _mod, _inp, out: out.auto_batch_size_() if hasattr(out, "auto_batch_size_") else out
        )
    pl_module._aimip_td_compat_applied = True


# ----------------------------------------------------------------------------- child runner (--run-hydra)


def _run_hydra_child(run_dir: str, segment: int, hydra_overrides: list[str]) -> int:
    """Invoke `geoarches.main_hydra.main()` untouched with one strictly read-only observer callback."""
    os.environ["HYDRA_FULL_ERROR"] = "1"
    if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
        from ..train_parity import enable_torch_determinism

        enable_torch_determinism(
            seed=int(os.environ.get("AIMIP_PARITY_SEED", "0")),
            warn_only=(os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1"),
        )
    import torch
    from omegaconf import OmegaConf

    plan = load_plan(run_dir)
    extra = plan["backend_extra"]
    train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
    exp_dir = os.path.join(train_root, "exp")
    log_path = os.path.join(train_root, "out.log")
    state_root = os.path.join(run_dir, "train-state")
    receipt_path = os.path.join(state_root, "geoarches-init-receipt.json")
    init_receipt: dict[str, Any] = {}
    if os.path.isfile(receipt_path):
        with open(receipt_path, encoding="utf-8") as fh:
            init_receipt = json.load(fh)

    os.makedirs(train_root, mode=0o755, exist_ok=True)
    os.makedirs(state_root, mode=0o755, exist_ok=True)

    with _geoarches_code_context(extra):
        import geoarches.main_hydra as gm

        captured_cfg: list[Any] = [None]
        orig_resolve = gm.OmegaConf.resolve

        def _capture_resolve(cfg_obj: Any) -> Any:
            res = orig_resolve(cfg_obj)
            if captured_cfg[0] is None and hasattr(cfg_obj, "get") and cfg_obj.get("exp_dir") is not None:
                captured_cfg[0] = cfg_obj
            return res

        orig_trainer_cls = gm.L.Trainer
        gpus_per_node = int(plan["resources"]["gpus_per_node"])
        is_gen = extra["kind"] == "gen"
        base_checked = int(init_receipt.get("base_parameters_checked", 0))

        class _AimipObserverCallback(gm.L.Callback):
            """Observer callback: full-precision loss logging, smoke-initial/config.yaml, and tensordict>=0.15 compat."""

            def __init__(self) -> None:
                self._log_fh: Any = None
                self._rank_log_fh: Any = None
                self._last_logged_step: int = -1

            def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
                # Apply tensordict >= 0.15 batch_size alignment on all ranks before sanity check / fit.
                if is_gen:
                    _apply_tensordict_auto_batch_size_compat(pl_module)
                rank_id = int(getattr(trainer, "global_rank", os.environ.get("LOCAL_RANK") or 0))
                rank_loss_dir = os.path.join(state_root, "rank-losses")
                os.makedirs(rank_loss_dir, mode=0o755, exist_ok=True)
                self._rank_log_fh = open(os.path.join(rank_loss_dir, f"rank{rank_id}.log"), "a", encoding="utf-8")
                if not getattr(trainer, "is_global_zero", True):
                    return
                # Write exp_dir/config.yaml only if missing (exact equivalent of main_hydra.py:182-189 under log=True).
                cfg_yaml_path = os.path.join(exp_dir, "config.yaml")
                if not os.path.isfile(cfg_yaml_path) and captured_cfg[0] is not None:
                    os.makedirs(exp_dir, mode=0o755, exist_ok=True)
                    _write_text_atomic(cfg_yaml_path, OmegaConf.to_yaml(captured_cfg[0], resolve=True))
                    init_receipt["wrote_exp_config_yaml"] = True
                    _write_json_atomic(receipt_path, init_receipt)

                # Record step-0 trainable (and frozen 4-seed det_model) parameter digests + runtime determinism flags.
                smoke_init_path = os.path.join(state_root, "smoke-initial.json")
                if plan["smoke"] and int(trainer.global_step) == 0 and not os.path.isfile(smoke_init_path):
                    from ..train_parity import read_torch_determinism_flags

                    trainable: dict[str, str] = {}
                    frozen: dict[str, str] = {}
                    for name, param in pl_module.named_parameters():
                        if is_gen and name.startswith("det_model."):
                            frozen[name] = _tensor_digest(param)
                        elif param.requires_grad:
                            trainable[name] = _tensor_digest(param)
                    _write_json_atomic(
                        smoke_init_path,
                        {
                            "trainable": trainable,
                            "frozen": frozen,
                            "determinism_flags": read_torch_determinism_flags(),
                            "base_parameters_checked": base_checked,
                            "copied_computed_buffers": init_receipt.get("copied_computed_buffers", []),
                            "wrote_exp_config_yaml": bool(init_receipt.get("wrote_exp_config_yaml", False)),
                        },
                    )

                self._log_fh = open(log_path, "a", encoding="utf-8")

            def on_train_batch_start(
                self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int
            ) -> None:
                if is_gen:
                    _normalize_batch_tensordicts(batch)

            def on_validation_batch_start(
                self,
                trainer: Any,
                pl_module: Any,
                batch: Any,
                batch_idx: int,
                dataloader_idx: int = 0,
            ) -> None:
                if is_gen:
                    _normalize_batch_tensordicts(batch)

            def on_train_batch_end(
                self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int
            ) -> None:
                cur_step = int(trainer.global_step)
                if cur_step <= self._last_logged_step:
                    return
                loss_obj = outputs["loss"] if isinstance(outputs, dict) else outputs
                if loss_obj is None:
                    for mk in ("train_loss", "train/loss", "loss"):
                        if mk in trainer.callback_metrics:
                            loss_obj = trainer.callback_metrics[mk]
                            break
                if isinstance(loss_obj, torch.Tensor):
                    loss_val = float(loss_obj.detach().mean().cpu().item())
                elif isinstance(loss_obj, (int, float)):
                    loss_val = float(loss_obj)
                else:
                    raise ExecutionError(
                        f"{plan['model']}: training_step produced no numeric loss "
                        f"(got {type(loss_obj).__name__})."
                    )
                self._last_logged_step = cur_step
                if not math.isfinite(loss_val):
                    raise ExecutionError(f"Non-finite training loss at step {cur_step}: {loss_val!r}")
                line = f"Step {cur_step}: loss={repr(loss_val)}\n"
                if self._rank_log_fh is not None:
                    self._rank_log_fh.write(line)
                    self._rank_log_fh.flush()
                if getattr(trainer, "is_global_zero", True) and self._log_fh is not None:
                    self._log_fh.write(line)
                    self._log_fh.flush()

            def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
                if not getattr(trainer, "is_global_zero", True) or getattr(trainer, "sanity_checking", False):
                    return
                cur_step = int(trainer.global_step)
                if cur_step <= 0:
                    return
                extracted = _extract_geoarches_val_metric(dict(getattr(trainer, "callback_metrics", {}) or {}))
                if extracted is None:
                    return
                m_name, m_val = extracted
                from . import (
                    is_better_validation_metric,
                    record_validation_metric,
                    save_lightning_best_snapshot,
                )

                best_native = os.path.join(state_root, "aimip-best.ckpt")
                if is_better_validation_metric(state_root, m_val):
                    save_lightning_best_snapshot(trainer, pl_module, best_native)
                record_validation_metric(
                    state_root, step=cur_step, value=m_val, metric_name=m_name, ckpt_path=best_native
                )
                if self._log_fh is not None:
                    self._log_fh.write(f"Step {cur_step}: validation {m_name}={repr(m_val)}\n")
                    self._log_fh.flush()

            def on_train_end(self, trainer: Any, pl_module: Any) -> None:
                cur_step = int(trainer.global_step)
                if cur_step <= 0:
                    return
                is_zero = bool(getattr(trainer, "is_global_zero", True))
                strategy = getattr(trainer, "strategy", None)
                is_ddp = (
                    int(getattr(trainer, "world_size", 1)) > 1
                    and strategy is not None
                    and callable(getattr(strategy, "broadcast", None))
                )
                if not is_zero and not is_ddp:
                    return
                ckpt_dir = os.path.join(exp_dir, "checkpoints")
                target = os.path.join(ckpt_dir, f"checkpoint_global_step={cur_step}.ckpt")
                should_save = False
                if is_zero and not os.path.isfile(target):
                    os.makedirs(ckpt_dir, mode=0o755, exist_ok=True)
                    should_save = True
                if is_ddp:
                    should_save = bool(strategy.broadcast(should_save))
                if should_save:
                    trainer.save_checkpoint(target)

            def _close_logs(self) -> None:
                if self._log_fh is not None:
                    self._log_fh.close()
                    self._log_fh = None
                if self._rank_log_fh is not None:
                    self._rank_log_fh.close()
                    self._rank_log_fh = None

            def on_fit_end(self, trainer: Any, pl_module: Any) -> None:
                self._close_logs()

            def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
                self._close_logs()

        saved_argv = list(sys.argv)
        reentry_argv = [saved_argv[0], "--run-hydra", run_dir, str(int(segment)), "--", *hydra_overrides]

        def _observed_trainer(*args: Any, **kwargs: Any) -> Any:
            # Restore the `--run-hydra <run_dir> <segment> --` prefix before Lightning's subprocess
            # launcher constructs worker `argv` from `sys.argv[1:]` for non-zero DDP ranks.
            sys.argv = list(reentry_argv)
            cbs = list(kwargs.get("callbacks") or [])
            cbs.append(_AimipObserverCallback())
            kwargs["callbacks"] = cbs
            if torch.cuda.is_available() and gpus_per_node >= 1:
                kwargs["devices"] = gpus_per_node
            elif kwargs.get("devices") in (None, "auto"):
                kwargs["devices"] = 1
            return orig_trainer_cls(*args, **kwargs)

        gm.OmegaConf.resolve = _capture_resolve
        gm.L.Trainer = _observed_trainer
        try:
            sys.argv = [saved_argv[0], *hydra_overrides]
            gm.main()
        finally:
            sys.argv = saved_argv
            gm.L.Trainer = orig_trainer_cls
            gm.OmegaConf.resolve = orig_resolve

    return 0


# ----------------------------------------------------------------------------- training segment coordinator (--train)


def _train_segment(run_dir: str, segment: int) -> int:
    old_umask = os.umask(0o077)
    os.umask(old_umask | 0o022)

    plan = load_plan(run_dir)
    extra = plan["backend_extra"]
    sch = plan["schedule"]
    train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
    exp_dir = os.path.join(train_root, "exp")
    ckpt_root = os.path.join(train_root, "training_checkpoints")
    modelstore_root = os.path.join(train_root, "modelstore")
    state_root = os.path.join(run_dir, "train-state")
    for p in (train_root, ckpt_root, modelstore_root, state_root):
        os.makedirs(p, mode=0o755, exist_ok=True)
    ckpt_path = os.path.join(ckpt_root, "ckpt.tar")
    best_path = os.path.join(ckpt_root, "best_ckpt.tar")
    receipt_path = os.path.join(state_root, "geoarches-init-receipt.json")

    geo_dir = _verify_geoarches_code_in_job(extra)
    data_dir = _resolve_shared_era5_dir(plan, train_root, state_root)

    # Determine segment step bounds from Lightning's native checkpoints under exp_dir/checkpoints.
    latest_existing = _find_latest_lightning_ckpt(exp_dir)
    start_step = _read_lightning_global_step(latest_existing) if latest_existing else 0

    max_epochs = int(sch["epochs"])
    segment_epochs = int(sch["segment_epochs"])
    if sch.get("batches_per_epoch"):
        bpe = int(sch["batches_per_epoch"])
        total_steps = max(1, max_epochs * bpe)
        segment_steps = max(1, segment_epochs * bpe)
    else:
        # Full real-data run without explicit batches_per_epoch: honour authors' 300k default step budget.
        total_steps = max(1, int(sch.get("max_steps") or 300000))
        segment_steps = max(1, math.ceil(total_steps * segment_epochs / max(1, max_epochs)))
    target_step = min(total_steps, start_step + segment_steps)

    if start_step >= total_steps and latest_existing:
        _mirror_lightning_ckpt(plan, latest_existing, ckpt_path=ckpt_path, best_path=best_path, state_root=state_root)
        return 0

    seed_modelstore_dirs: list[str] | None = None
    if extra["kind"] == "gen":
        seed_modelstore_dirs = _stage_seed_modelstore(modelstore_root, extra)

    init_ckpt_dir: str | None = None
    if latest_existing is None:
        if plan["init"]["mode"] == "checkpoint":
            init_ckpt_dir, receipt = _stage_init_checkpoint(
                plan, modelstore_root, seed_modelstore_dirs=seed_modelstore_dirs
            )
            _write_json_atomic(receipt_path, receipt)
        else:
            _write_json_atomic(
                receipt_path,
                {
                    "source_checkpoint": None,
                    "staged_checkpoint": None,
                    "base_parameters_checked": 0,
                    "copied_computed_buffers": [],
                    "dropped_published_det_model_keys": 0,
                    "dropped_published_det_model_note": None,
                    "recipe_differences": extra.get("recipe_differences", []),
                },
            )

    overrides = build_hydra_overrides(
        plan,
        data_dir=data_dir,
        exp_dir=exp_dir,
        start_step=start_step,
        target_step=target_step,
        total_steps=total_steps,
        init_ckpt_dir=init_ckpt_dir,
        seed_modelstore_dirs=seed_modelstore_dirs,
    )

    child_env = _build_hydra_child_env(os.environ, geoarches_code_dir=geo_dir)
    child_env["AIMIP_GEOARCHES_RUN_DIR"] = run_dir
    child_env["AIMIP_GEOARCHES_SEGMENT"] = str(int(segment))
    if int(plan["resources"].get("gpus_per_node", 1)) > 1:
        from ..train_exec import _free_port

        child_env["MASTER_ADDR"] = "127.0.0.1"
        child_env["MASTER_PORT"] = str(_free_port())
    child_cmd = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "aimip.train_backends.geoarches",
        "--run-hydra",
        run_dir,
        str(int(segment)),
        "--",
        *overrides,
    ]

    proc = subprocess.Popen(
        child_cmd,
        cwd=train_root,
        env=child_env,
        start_new_session=True,
    )

    def _forward_signal(signum: int, _frame: Any) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    old_term = signal.signal(signal.SIGTERM, _forward_signal)
    old_int = signal.signal(signal.SIGINT, _forward_signal)
    try:
        rc = proc.wait()
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)

    if rc != 0:
        raise ExecutionError(f"{plan['model']}: geoarches.main_hydra child exited with code {rc}.")

    latest_after = _find_latest_lightning_ckpt(exp_dir)
    if latest_after is None:
        raise ExecutionError(
            f"{plan['model']}: geoarches.main_hydra finished without saving a checkpoint in {exp_dir}/checkpoints."
        )
    new_step = _mirror_lightning_ckpt(
        plan, latest_after, ckpt_path=ckpt_path, best_path=best_path, state_root=state_root
    )
    if new_step <= start_step:
        raise ExecutionError(
            f"{plan['model']}: Lightning global_step did not advance ({start_step} -> {new_step})."
        )
    return 0


if __name__ == "__main__":
    from ..train_exec import _ensure_writable_home

    _ensure_writable_home()
    if len(sys.argv) == 4 and sys.argv[1] == "--train":
        try:
            sys.exit(_train_segment(sys.argv[2], int(sys.argv[3])))
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            traceback.print_exc(file=sys.stderr)
            print(f"geoarches training rank failed: {exc}", file=sys.stderr)
            sys.exit(1)
    if len(sys.argv) >= 5 and sys.argv[1] == "--run-hydra" and "--" in sys.argv:
        sep = sys.argv.index("--")
        try:
            sys.exit(_run_hydra_child(sys.argv[2], int(sys.argv[3]), sys.argv[sep + 1 :]))
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            traceback.print_exc(file=sys.stderr)
            print(f"geoarches main_hydra runner failed: {exc}", file=sys.stderr)
            sys.exit(1)
    if os.environ.get("AIMIP_GEOARCHES_RUN_DIR") and os.environ.get("AIMIP_GEOARCHES_SEGMENT"):
        try:
            sys.exit(
                _run_hydra_child(
                    os.environ["AIMIP_GEOARCHES_RUN_DIR"],
                    int(os.environ["AIMIP_GEOARCHES_SEGMENT"]),
                    sys.argv[1:],
                )
            )
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            traceback.print_exc(file=sys.stderr)
            print(f"geoarches main_hydra worker failed: {exc}", file=sys.stderr)
            sys.exit(1)
    sys.exit("Usage: python -m aimip.train_backends.geoarches --train <run_dir> <segment>")
