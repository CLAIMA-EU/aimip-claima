"""Training backend for Spherical DYffusion (`spherical-dyffusion`, Rose-STL-Lab).

Torch-free at module import time: all torch / numpy / xarray / omegaconf / hydra imports stay
inside job hooks (`write_synthetic`, `fingerprint`, `smoke_forecast`, and `--train`).

Runs in the existing isolated `venv-sdyff` (`torch==2.4.1`, `pytorch-lightning==2.4.0`,
`hydra-core==1.3.2`, `omegaconf==2.3.0`, `torch_harmonics==0.7.2`, `numpy==1.26.4`,
`ai2cm/modulus@94f62e1c`, local `apex.normalization.FusedLayerNorm = torch.nn.LayerNorm` shim,
`aimip` installed `--no-deps`). Trains BOTH stages (Stage 1: temporal interpolator; Stage 2:
DYffusion forecaster conditioned on the updated Stage-1 interpolator) on 7-frame (6-step horizon)
1 deg FV3GFS sequences and runs S4 rollout from the saved pair via `MultiStepStepper.run_on_batch`.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
import types
from collections.abc import Iterator
from typing import Any

from ..errors import ConfigError, ExecutionError, ValidationError
from ..safe_pickle import compute_sha256sum_tree_digest
from ..sdyff import (
    SDYFF_CODE_COMMIT,
    SDYFF_DATA_REL_DIR,
    SDYFF_FORECASTER_CKPT_REL_PATH,
    SDYFF_GRID_SHAPE,
    SDYFF_INTERPOLATOR_CFG_REL_PATH,
    SDYFF_INTERPOLATOR_CKPT_REL_PATH,
    SDYFF_PREDICTED_VARS,
    SDYFF_TREE_FILES,
    SDYFF_TREE_SHA256,
    inject_sdyff_local_interpolator_overrides,
    install_sdyff_offline_runtime_hooks,
    make_sdyff_restricted_pickle_module,
    verify_sdyff_code_dir,
)
from ..train_plan import EXPERIMENT_SUBDIR, load_plan, sha256_file
from ..validators import validate_safe_path

TRAINER_PIN = f"Rose-STL-Lab/spherical-dyffusion@{SDYFF_CODE_COMMIT}"
_SDYFF_EXPERIMENT = "fv3gfs_dyffusion"
SDYFF_FV3GFS_ORIG_SHA256 = "83e333278a703e784fdd69de6d9c0a633c3e5c042426f9d83822880bcf7ad0a4"
SDYFF_STAGED_CONFIG_CAUSE = "upstream-defaults-override-keyword (fv3gfs.yaml:9)"
SDYFF_DYFFUSION_ORIG_SHA256 = "6aa55ae262dcb81f75141bd5fcf135fe6f722e424a1ae6054f75c567a7b7b18f"
SDYFF_DYFFUSION_STAGED_CAUSE = "upstream-missing-base-dyffusion (diffusion/dyffusion.yaml:4)"
SDYFF_PROVENANCE_NOTE = (
    "authors' published tree at a10b3e7f cannot compose as-is (two staged patches: "
    "upstream-defaults-override-keyword (fv3gfs.yaml:9) and "
    "upstream-missing-base-dyffusion (diffusion/dyffusion.yaml:4 deleted)); "
    "verdict compares our trainer against the authors' trainer on the same patched config, "
    "not against a runnable authors' setup"
)
SDYFF_PIN_LABEL = "same patched config; upstream a10b3e7f non-composable as-is (2 staged patches)"
_FV3GFS_ORIG_DEFAULTS_BLOCK = (
    "defaults:\n"
    "  - override /datamodule: fv3gfs_prescriptive_only.yaml\n"
    "  - override /model: sfno.yaml\n"
    "  - /scheduler@module.scheduler: cosine_annealing.yaml\n"
    "  - _self_\n"
)
_FV3GFS_PATCHED_DEFAULTS_BLOCK = (
    "defaults:\n"
    "  - override /datamodule: fv3gfs_prescriptive_only.yaml\n"
    "  - override /model: sfno.yaml\n"
    "  - override /scheduler@module.scheduler: cosine_annealing.yaml\n"
    "  - _self_\n"
)
_DYFFUSION_ORIG_DEFAULTS_BLOCK = (
    "defaults:\n"
    "  - _base_dyffusion.yaml\n"
    "  - _self_\n"
)
_DYFFUSION_PATCHED_DEFAULTS_BLOCK = (
    "defaults:\n"
    "  - _self_\n"
)


def stage_sdyff_config_tree(src_configs_dir: str, dst_configs_dir: str) -> dict[str, Any]:
    """Stage a per-run copy of `spherical-dyffusion/src/configs` with the two minimal Hydra composition patches.

    Upstream `a10b3e7f` cannot compose as-is under Hydra >=1.1 due to two defects:
    1. `src/configs/module/_base_experiment_config.yaml:5` sets `/scheduler@module.scheduler: null`, so
       `experiment/fv3gfs.yaml:9` requires `override `.
    2. `src/configs/diffusion/dyffusion.yaml:4` lists `- _base_dyffusion.yaml`, which does not exist in
       `a10b3e7f` (Hydra `optional` only works on `<group>: <option>`, not bare same-dir files), so line 4
       is deleted in the staged copy.
    Copies the entire config tree (exact file-set equality) and keeps every other file byte-identical.
    Never modifies *src_configs_dir*.
    """
    import yaml

    src_abs = os.path.abspath(src_configs_dir)
    dst_abs = os.path.abspath(dst_configs_dir)
    if src_abs == dst_abs:
        raise ValidationError("Refusing to stage spherical-dyffusion config tree in place over pinned source.")
    if not os.path.isdir(src_abs) or os.path.islink(src_abs):
        raise ValidationError(f"spherical-dyffusion config directory missing or symlinked: {src_abs}")
    src_main = os.path.join(src_abs, "main_config.yaml")
    src_fv3 = os.path.join(src_abs, "experiment", "fv3gfs.yaml")
    src_dyf = os.path.join(src_abs, "diffusion", "dyffusion.yaml")
    for req in (src_main, src_fv3, src_dyf):
        if not os.path.isfile(req) or os.path.islink(req):
            raise ValidationError(f"Missing required spherical-dyffusion config file: {req}")

    # Fail closed on any symlink inside the source config tree.
    src_digests: dict[str, str] = {}
    for root, dirs, files in os.walk(src_abs):
        for d in list(dirs):
            dp = os.path.join(root, d)
            if os.path.islink(dp):
                raise ValidationError(f"Refusing symlink inside spherical-dyffusion config tree: {dp}")
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.islink(fp):
                raise ValidationError(f"Refusing symlink inside spherical-dyffusion config tree: {fp}")
            rel = os.path.relpath(fp, src_abs).replace(os.sep, "/")
            src_digests[rel] = sha256_file(fp)

    orig_sha = src_digests["experiment/fv3gfs.yaml"]
    orig_text = open(src_fv3, encoding="utf-8").read()
    if orig_text.count(_FV3GFS_ORIG_DEFAULTS_BLOCK) != 1:
        raise ValidationError(
            f"Unexpected defaults block in {src_fv3}: expected exact upstream fv3gfs.yaml:6-10 defaults block."
        )
    patched_text = orig_text.replace(_FV3GFS_ORIG_DEFAULTS_BLOCK, _FV3GFS_PATCHED_DEFAULTS_BLOCK, 1)

    orig_doc = yaml.safe_load(orig_text)
    new_doc = yaml.safe_load(patched_text)
    if not isinstance(orig_doc, dict) or not isinstance(new_doc, dict):
        raise ValidationError(f"Failed to parse {src_fv3} as YAML mapping.")
    orig_defaults = orig_doc.get("defaults") or []
    new_defaults = new_doc.get("defaults") or []

    def _strip_override(entry: Any) -> Any:
        if isinstance(entry, dict) and len(entry) == 1:
            k, v = next(iter(entry.items()))
            ks = str(k)
            if ks.startswith("override "):
                ks = ks[len("override ") :]
            return {ks: v}
        return entry

    if [_strip_override(x) for x in orig_defaults] != [_strip_override(x) for x in new_defaults]:
        raise ValidationError("Patched fv3gfs.yaml defaults entries or order differ from original.")
    if not new_defaults or new_defaults[-1] != "_self_":
        raise ValidationError("Patched fv3gfs.yaml must keep _self_ last.")
    orig_rest = {k: v for k, v in orig_doc.items() if k != "defaults"}
    new_rest = {k: v for k, v in new_doc.items() if k != "defaults"}
    if orig_rest != new_rest:
        raise ValidationError("Patched fv3gfs.yaml modified non-defaults content.")

    dyf_orig_sha = src_digests["diffusion/dyffusion.yaml"]
    dyf_orig_text = open(src_dyf, encoding="utf-8").read()
    if dyf_orig_text.count(_DYFFUSION_ORIG_DEFAULTS_BLOCK) != 1:
        raise ValidationError(
            f"Unexpected defaults block in {src_dyf}: expected exact upstream diffusion/dyffusion.yaml:3-5 defaults block."
        )
    dyf_patched_text = dyf_orig_text.replace(_DYFFUSION_ORIG_DEFAULTS_BLOCK, _DYFFUSION_PATCHED_DEFAULTS_BLOCK, 1)
    dyf_orig_doc = yaml.safe_load(dyf_orig_text)
    dyf_new_doc = yaml.safe_load(dyf_patched_text)
    if not isinstance(dyf_orig_doc, dict) or not isinstance(dyf_new_doc, dict):
        raise ValidationError(f"Failed to parse {src_dyf} as YAML mapping.")
    if dyf_new_doc.get("defaults") != ["_self_"]:
        raise ValidationError("Patched diffusion/dyffusion.yaml defaults block unexpected.")
    if {k: v for k, v in dyf_orig_doc.items() if k != "defaults"} != {
        k: v for k, v in dyf_new_doc.items() if k != "defaults"
    }:
        raise ValidationError("Patched diffusion/dyffusion.yaml modified non-defaults content.")

    os.makedirs(os.path.dirname(dst_abs), mode=0o755, exist_ok=True)
    if os.path.exists(dst_abs):
        shutil.rmtree(dst_abs)
    shutil.copytree(src_abs, dst_abs, symlinks=False)

    dst_fv3 = os.path.join(dst_abs, "experiment", "fv3gfs.yaml")
    with open(dst_fv3, "w", encoding="utf-8") as fh:
        fh.write(patched_text)
    os.chmod(dst_fv3, 0o644)
    patched_sha = sha256_file(dst_fv3)

    dst_dyf = os.path.join(dst_abs, "diffusion", "dyffusion.yaml")
    with open(dst_dyf, "w", encoding="utf-8") as fh:
        fh.write(dyf_patched_text)
    os.chmod(dst_dyf, 0o644)
    dyf_patched_sha = sha256_file(dst_dyf)

    # Verify staged file set equals source file set and every other file is byte-identical.
    dst_files: set[str] = set()
    for root, _dirs, files in os.walk(dst_abs):
        for fn in files:
            fp = os.path.join(root, fn)
            dst_files.add(os.path.relpath(fp, dst_abs).replace(os.sep, "/"))
    if dst_files != set(src_digests.keys()):
        raise ValidationError(
            f"Staged spherical-dyffusion config file set differs from source: "
            f"missing={sorted(set(src_digests.keys()) - dst_files)}, "
            f"extra={sorted(dst_files - set(src_digests.keys()))}."
        )
    patched_rels = {"experiment/fv3gfs.yaml", "diffusion/dyffusion.yaml"}
    for rel, expected_sha in src_digests.items():
        dst_fp = os.path.join(dst_abs, *rel.split("/"))
        if rel in patched_rels:
            continue
        if sha256_file(dst_fp) != expected_sha:
            raise ValidationError(f"Staged config file unexpectedly modified: {rel}")

    patches = [
        {
            "cause": SDYFF_STAGED_CONFIG_CAUSE,
            "file": "src/configs/experiment/fv3gfs.yaml",
            "first_default_source": "src/configs/module/_base_experiment_config.yaml:5",
            "original_sha256": orig_sha,
            "patched_sha256": patched_sha,
        },
        {
            "cause": SDYFF_DYFFUSION_STAGED_CAUSE,
            "file": "src/configs/diffusion/dyffusion.yaml",
            "original_sha256": dyf_orig_sha,
            "patched_sha256": dyf_patched_sha,
        },
    ]
    return {
        "cause": SDYFF_STAGED_CONFIG_CAUSE,
        "file": "src/configs/experiment/fv3gfs.yaml",
        "first_default_source": "src/configs/module/_base_experiment_config.yaml:5",
        "staged_configs_dir": dst_abs,
        "staged_main_config": os.path.join(dst_abs, "main_config.yaml"),
        "original_sha256": orig_sha,
        "patched_sha256": patched_sha,
        "patches": patches,
        "provenance": {
            "upstream_composable_as_is": False,
            "comparison_scope": "same-patched-config",
            "staged_patch_count": len(patches),
            "note": SDYFF_PROVENANCE_NOTE,
        },
        "pin_label": SDYFF_PIN_LABEL,
    }

SUPPORTED: dict[str, dict[str, Any]] = {
    "spherical-dyffusion": {
        "init_modes": ["checkpoint", "scratch"],
        "lora": False,
        "venv": "venv-sdyff",
        "trainer_pin": TRAINER_PIN,
        "network": "Spherical DYffusion (frozen released SFNO interpolator + SFNO DYffusion forecaster)",
        "loss": "DYffusion p_losses (run.py experiment=fv3gfs_dyffusion)",
        "optimizer": "AdamW",
    },
}

_ENV_OVERRIDES: dict[str, str] = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "GIT_PYTHON_REFRESH": "quiet",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "WANDB_SILENT": "true",
    "WANDB_CONSOLE": "off",
    "WANDB_DISABLE_SERVICE": "true",
    "WANDB_ERROR_REPORTING": "false",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "MPLBACKEND": "Agg",
    "TQDM_DISABLE": "1",
    "HYDRA_FULL_ERROR": "1",
}


def _apply_offline_env() -> dict[str, str | None]:
    """Enforce offline W&B/HF/GitPython/tqdm settings and return a snapshot to restore on exit."""
    dist_keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    saved: dict[str, str | None] = {}
    for key, val in _ENV_OVERRIDES.items():
        saved[key] = os.environ.get(key)
        os.environ[key] = val
    for dist_key in dist_keys:
        if dist_key not in saved:
            saved[dist_key] = os.environ.get(dist_key)
        os.environ.pop(dist_key, None)
    return saved


def _restore_env(saved: dict[str, str | None]) -> None:
    """Restore environment variables captured by `_apply_offline_env`."""
    for key, prev in saved.items():
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


@contextlib.contextmanager
def _scoped_offline_env() -> Iterator[dict[str, str | None]]:
    saved = _apply_offline_env()
    try:
        yield saved
    finally:
        _restore_env(saved)


def _disable_tqdm_monitor() -> None:
    for mod_name in ("tqdm.std", "tqdm.auto", "tqdm"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        cls = getattr(mod, "tqdm", None)
        if cls is None:
            continue
        try:
            cls.monitor_interval = 0
        except Exception:
            pass
        mon = getattr(cls, "monitor", None)
        if mon is not None:
            try:
                mon.exit()
            except Exception:
                pass
            try:
                cls.monitor = None
            except Exception:
                pass


def _cleanup_sdyff_runtime(
    *,
    pre_existing_pids: set[int] | None = None,
    dist_was_initialized: bool = False,
) -> None:
    """Cleanly stop only resources created inside this hook without disturbing caller-owned state."""
    wb = sys.modules.get("wandb")
    if wb is not None:
        try:
            if getattr(wb, "run", None) is not None and callable(getattr(wb, "finish", None)):
                wb.finish(quiet=True)
        except Exception:
            pass
        try:
            teardown = getattr(wb, "teardown", None)
            if callable(teardown):
                teardown()
        except Exception:
            pass

    _disable_tqdm_monitor()

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        dist = getattr(torch_mod, "distributed", None)
        if dist is not None and not dist_was_initialized:
            try:
                if dist.is_available() and dist.is_initialized():
                    dist.destroy_process_group()
            except Exception:
                pass
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None:
            try:
                if cuda.is_available() and cuda.is_initialized():
                    cuda.synchronize()
                    cuda.empty_cache()
            except Exception:
                pass

    keep_pids = pre_existing_pids if pre_existing_pids is not None else set()
    for child in multiprocessing.active_children():
        if child.pid is not None and child.pid in keep_pids:
            continue
        try:
            child.join(timeout=2.0)
            if child.is_alive():
                child.terminate()
                child.join(timeout=3.0)
        except Exception:
            pass

    gc.collect()


# ----------------------------------------------------------------------------- helpers (torch-free)


def _resolve_data_root(opts: dict[str, Any]) -> str:
    from ..registry import resolve_data_dir

    reg = opts.get("registry_inputs") or {}
    return resolve_data_dir(reg.get("data_dir"), playground_dir=reg.get("playground_dir"))


def _resolve_sdyff_code_for_plan(data_root: str) -> tuple[str, str, int, bool]:
    ovr = (os.environ.get("AIMIP_SDYFF_CODE") or "").strip()
    if ovr:
        code_dir = validate_safe_path(ovr, label="AIMIP_SDYFF_CODE")
        if not os.path.isdir(code_dir) or os.path.islink(code_dir):
            raise ValidationError(f"AIMIP_SDYFF_CODE is missing or symlinked: {code_dir}")
        tree_sha, n_files = compute_sha256sum_tree_digest(code_dir, label="AIMIP_SDYFF_CODE")
        return code_dir, tree_sha, int(n_files), True

    info = verify_sdyff_code_dir(data_root)
    return str(info["code_dir"]), str(info["tree_sha256"]), int(info["files"]), False


def _verify_sdyff_code_in_job(extra: dict[str, Any]) -> str:
    src = validate_safe_path(str(extra["code_dir"]), label="Spherical DYffusion code_dir")
    if not os.path.isdir(src) or os.path.islink(src):
        raise ValidationError(f"Spherical DYffusion code directory missing or symlinked: {src}")
    exp_sha = str(extra.get("code_tree_sha256") or SDYFF_TREE_SHA256)
    exp_files = int(extra.get("code_tree_files") or SDYFF_TREE_FILES)
    if extra.get("code_is_override") and (
        not extra.get("code_tree_sha256") or extra.get("code_tree_files") is None
    ):
        raise ValidationError(f"Unverified Spherical DYffusion override ({src}): missing pinned tree digest.")
    got_sha, got_files = compute_sha256sum_tree_digest(src, label="Spherical DYffusion code directory")
    if got_files != exp_files or got_sha.lower() != exp_sha.lower():
        raise ValidationError(
            f"Refusing tampered Spherical DYffusion code tree ({src}): expected {exp_files} files / "
            f"{exp_sha}, got {got_files} / {got_sha}."
        )
    return src


def _install_apex_shim() -> None:
    import torch

    try:
        import apex.normalization  # noqa: F401
    except ImportError:
        apex_pkg = types.ModuleType("apex")
        apex_pkg.__path__ = []  # type: ignore[attr-defined]
        apex_norm = types.ModuleType("apex.normalization")
        apex_norm.FusedLayerNorm = torch.nn.LayerNorm  # type: ignore[attr-defined]
        apex_pkg.normalization = apex_norm  # type: ignore[attr-defined]
        sys.modules["apex"] = apex_pkg
        sys.modules["apex.normalization"] = apex_norm


@contextlib.contextmanager
def _sdyff_code_context(
    extra: dict[str, Any],
    *,
    interpolator_ckpt: str | None = None,
    interpolator_cfg: str | None = None,
) -> Iterator[str]:
    """Verify code tree, install apex shim + offline W&B/interpolator hooks, and restore caller state."""
    pre_existing_pids = {c.pid for c in multiprocessing.active_children() if c.pid is not None}
    torch_mod = sys.modules.get("torch")
    dist_mod = getattr(torch_mod, "distributed", None) if torch_mod is not None else None
    dist_was_initialized = bool(
        dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized()
    )
    saved_env = _apply_offline_env()
    saved_sys_path = list(sys.path)
    prev_dont_write = sys.dont_write_bytecode
    try:
        code_dir = _verify_sdyff_code_in_job(extra)
        _install_apex_shim()
        sys.dont_write_bytecode = True
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        install_sdyff_offline_runtime_hooks(
            code_dir,
            interpolator_ckpt=interpolator_ckpt or str(extra["interpolator_ckpt"]),
            interpolator_cfg=interpolator_cfg or str(extra["interpolator_cfg"]),
            require_all_hooks=False,
        )
        _disable_tqdm_monitor()
        yield code_dir
    finally:
        _cleanup_sdyff_runtime(
            pre_existing_pids=pre_existing_pids,
            dist_was_initialized=dist_was_initialized,
        )
        sys.path[:] = saved_sys_path
        sys.dont_write_bytecode = prev_dont_write
        _restore_env(saved_env)


# ----------------------------------------------------------------------------- backend interface


def _read_interpolator_run_id(interpolator_cfg: str) -> str:
    """Read `logger.wandb.id` from the staged interpolator Hydra YAML (required by `src/interface.py:273`)."""
    import yaml

    try:
        with open(interpolator_cfg, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
    except Exception:
        return "local-interpolator"
    if isinstance(doc, dict):
        logger_cfg = doc.get("logger")
        if isinstance(logger_cfg, dict):
            wb_cfg = logger_cfg.get("wandb")
            if isinstance(wb_cfg, dict) and wb_cfg.get("id"):
                return str(wb_cfg["id"]).strip()
    return "local-interpolator"


def plan_extra(spec: Any, init_mode: str, opts: dict[str, Any]) -> dict[str, Any]:
    """Validate pinned Spherical DYffusion code, pair checkpoints, and FV3GFS reference file."""
    if spec.name not in SUPPORTED:
        raise ConfigError(f"Unsupported sdyff model: {spec.name}", field="model")
    if not opts.get("smoke"):
        raise ConfigError(
            f"{spec.name}: training on supplied data is not available yet (full FV3GFS training "
            "archives are requester-pays upstream). Use `aimip train smoke new spherical-dyffusion` "
            "to validate both stages with self-generated data.",
            field="data",
        )
    resources = opts["resources"]
    if int(resources["gpus_per_node"]) != 1 or int(resources["nodes"]) != 1:
        raise ConfigError(f"{spec.name}: training smoke runs on one GPU of one node (--gpus 1).", field="gpus")

    data_root = _resolve_data_root(opts)
    code_dir, tree_sha, tree_files, is_ovr = _resolve_sdyff_code_for_plan(data_root)

    forecaster_ckpt = os.path.join(data_root, SDYFF_FORECASTER_CKPT_REL_PATH)
    interpolator_ckpt = os.path.join(data_root, SDYFF_INTERPOLATOR_CKPT_REL_PATH)
    interpolator_cfg = os.path.join(data_root, SDYFF_INTERPOLATOR_CFG_REL_PATH)
    fv3gfs_dir = os.path.join(data_root, SDYFF_DATA_REL_DIR)
    fv3gfs_ic_file = os.path.join(fv3gfs_dir, "2021010100.nc")

    for label, path in (
        ("forecaster checkpoint", forecaster_ckpt),
        ("interpolator checkpoint", interpolator_ckpt),
        ("interpolator hydra config", interpolator_cfg),
        ("FV3GFS reference NetCDF", fv3gfs_ic_file),
    ):
        if not os.path.isfile(path) or os.path.islink(path):
            raise ConfigError(
                f"{spec.name}: {label} not found at {path}",
                field="model",
                next_command=f"aimip fetch -m {spec.name}",
            )

    return {
        "model": spec.name,
        "experiment": _SDYFF_EXPERIMENT,
        "init_mode": init_mode,
        "data_root": data_root,
        "code_dir": code_dir,
        "stats_dir": os.path.join(code_dir, "data_statistics"),
        "code_tree_sha256": tree_sha,
        "code_tree_files": int(tree_files),
        "code_is_override": bool(is_ovr),
        "forecaster_ckpt": forecaster_ckpt,
        "interpolator_ckpt": interpolator_ckpt,
        "interpolator_ckpt_sha256": sha256_file(interpolator_ckpt),
        "interpolator_cfg": interpolator_cfg,
        "interpolator_cfg_sha256": sha256_file(interpolator_cfg),
        "interpolator_run_id": _read_interpolator_run_id(interpolator_cfg),
        "fv3gfs_dir": fv3gfs_dir,
        "fv3gfs_ic_file": fv3gfs_ic_file,
        "grid_shape": list(SDYFF_GRID_SHAPE),
    }


def trainer_argv(plan: dict[str, Any], segment: int) -> tuple[list[str], dict[str, str]]:
    """Return (argv, env_overrides) for one Spherical DYffusion training rank under `venv-sdyff`."""
    from ..train_exec import _backend_python

    py = _backend_python(plan)
    argv = [py, "-I", "-B", "-m", "aimip.train_backends.sdyff", "--train", plan["run_dir"], str(int(segment))]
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


def _load_published_ckpt(path: str) -> dict[str, Any]:
    import torch

    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
        pickle_module=make_sdyff_restricted_pickle_module(),
    )


def _state_dict_digest(sd: dict[str, Any]) -> str:
    """Deterministic SHA-256 digest over all tensor keys, shapes, dtypes, and values in *sd*."""
    import torch

    h = hashlib.sha256()
    count = 0
    for key in sorted(sd.keys()):
        val = sd[key]
        if not isinstance(val, torch.Tensor):
            continue
        h.update(f"{key}:{tuple(val.shape)}:{val.dtype}:{_tensor_digest(val)}\n".encode("utf-8"))
        count += 1
    if count == 0:
        raise ExecutionError("Cannot compute digest of an empty state_dict.")
    return h.hexdigest()


def _verify_frozen_interpolator(ipol_module: Any, fc_module: Any, expected_digest: str) -> None:
    """Assert Stage-1 interpolator weights & EMA buffers remain bitwise identical across Stage 2."""
    got_ipol = _state_dict_digest(ipol_module.state_dict())
    if got_ipol != expected_digest:
        raise ExecutionError(
            f"Stage-1 interpolator mutated during Stage-2 training "
            f"(expected {expected_digest[:12]}, got {got_ipol[:12]})."
        )
    if hasattr(fc_module, "model") and hasattr(fc_module.model, "interpolator"):
        embedded = fc_module.model.interpolator
        got_emb = _state_dict_digest(embedded.state_dict())
        if got_emb != expected_digest:
            raise ExecutionError(
                f"Embedded Stage-1 interpolator in forecaster diverged during Stage 2 "
                f"(expected {expected_digest[:12]}, got {got_emb[:12]})."
            )
        for name, param in embedded.named_parameters():
            if param.requires_grad:
                raise ExecutionError(f"Embedded Stage-1 interpolator parameter {name!r} is not frozen.")


def _build_pair_from_published(
    extra: dict[str, Any],
    *,
    init_mode: str,
    interpolator_ckpt_override: str | None = None,
    forecaster_sd_override: dict[str, Any] | None = None,
    interpolator_sd_override: dict[str, Any] | None = None,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any], int]:
    """Build Stage-1 interpolator and Stage-2 MultiStepStepper (forecaster) and strictly verify weights."""
    import torch
    from omegaconf import OmegaConf
    from src.ace_inference.core.stepper_multistep import MultiStepStepper
    from src.interface import get_lightning_module

    from .arches import _verify_and_load_state_dict

    ipol_raw = _load_published_ckpt(str(extra["interpolator_ckpt"]))
    fc_raw = _load_published_ckpt(str(extra["forecaster_ckpt"]))

    # Instantiate Stage-1 interpolator from its staged Hydra config (matching DYffusion's loader;
    # infer_class_from_ckpt only handles forecaster checkpoints with diffusion_config/timestep_loss_weights).
    ipol_cfg = OmegaConf.load(str(extra["interpolator_cfg"]))
    ipol_cfg = OmegaConf.unsafe_merge(
        ipol_cfg, OmegaConf.from_dotlist(["module.verbose=False", "model.verbose=False"])
    )
    ipol_module = get_lightning_module(ipol_cfg)
    ipol_module.log = lambda *a, **kw: None
    ipol_module.log_dict = lambda *a, **kw: None

    base_checked = 0
    if interpolator_sd_override is not None:
        _verify_and_load_state_dict(
            ipol_module,
            interpolator_sd_override,
            strip_orig_mod=False,
            label="Spherical DYffusion resumed interpolator checkpoint",
        )
    elif init_mode == "checkpoint":
        base_checked += _verify_and_load_state_dict(
            ipol_module,
            ipol_raw["state_dict"],
            strip_orig_mod=False,
            label="Spherical DYffusion interpolator checkpoint",
        )

    fc_state = copy.deepcopy(fc_raw)
    if forecaster_sd_override is not None:
        fc_state["state_dict"] = forecaster_sd_override
    merged_ov = inject_sdyff_local_interpolator_overrides(
        fc_state,
        None,
        interpolator_ckpt=interpolator_ckpt_override or str(extra["interpolator_ckpt"]),
        interpolator_cfg=str(extra["interpolator_cfg"]),
    )
    stepper = MultiStepStepper.from_state(fc_state, load_optimizer=False, overrides=merged_ov)
    fc_module = stepper.module
    fc_module.log = lambda *a, **kw: None
    fc_module.log_dict = lambda *a, **kw: None

    if init_mode == "scratch" and forecaster_sd_override is None:
        # Re-initialize forecaster weights (leaving frozen interpolator architecture intact).
        for name, mod in fc_module.named_modules():
            if "interpolator" in name:
                continue
            if hasattr(mod, "reset_parameters") and callable(mod.reset_parameters):
                mod.reset_parameters()
    elif forecaster_sd_override is None and init_mode == "checkpoint":
        # MultiStepStepper.from_state already called strict load_state_dict; also verify every
        # forecaster parameter and persistent buffer matches fc_raw["state_dict"] by shape, dtype, value.
        fc_sd = fc_raw["state_dict"]
        fc_model_sd = fc_module.state_dict()
        for name, tensor in fc_model_sd.items():
            if "interpolator" in name:
                continue
            if name not in fc_sd:
                raise ExecutionError(f"Forecaster checkpoint missing key: {name}")
            ref_v = fc_sd[name]
            if not isinstance(ref_v, torch.Tensor):
                raise ExecutionError(f"Forecaster checkpoint has non-tensor entry for {name}")
            if tuple(ref_v.shape) != tuple(tensor.shape) or ref_v.dtype != tensor.dtype:
                raise ExecutionError(
                    f"Forecaster checkpoint mismatch for {name}: "
                    f"{tuple(ref_v.shape)}/{ref_v.dtype} != {tuple(tensor.shape)}/{tensor.dtype}"
                )
            if not torch.equal(tensor.detach().cpu(), ref_v.detach().cpu()):
                raise ExecutionError(f"Forecaster initial tensor differs from checkpoint: {name}")
            base_checked += 1

    if init_mode == "checkpoint" and forecaster_sd_override is None and base_checked == 0:
        raise ExecutionError("No input checkpoint tensors verified for Spherical DYffusion pair.")

    return ipol_module, stepper, ipol_raw, fc_raw, base_checked


def write_synthetic(plan: dict[str, Any], out_dir: str) -> dict[str, Any]:
    """Write tier-1 synthetic FV3GFS NetCDFs matching `FV3GFSEnsembleDataModule` (`train/ic_0001`, `validation/ic_0011`)."""
    with _scoped_offline_env():
        import numpy as np
        import xarray as xr

        extra = plan["backend_extra"]
        sch = plan["schedule"]
        bpe = int(sch.get("batches_per_epoch") or 5)
        bsz = int(sch.get("batch_size") or 1)
        n_train_samples = max(10, bpe * bsz + 2)
        n_valid_samples = max(4, bsz + 2)
        seed = int(sch.get("seed") or 0)

        horizon = 6
        window = 1
        with _sdyff_code_context(extra):
            fc_raw = _load_published_ckpt(str(extra["forecaster_ckpt"]))
            hparams = fc_raw.get("hyper_parameters") or {}
            horizon = int(hparams.get("horizon", 6))
            window = int(hparams.get("window", 1))
        seq_len = window + horizon  # 7 frames for 6-step horizon
        n_train_steps = n_train_samples + seq_len - 1
        n_valid_steps = n_valid_samples + seq_len - 1

        stats_dir = str(extra.get("stats_dir") or os.path.join(extra["code_dir"], "data_statistics"))
        std_path = os.path.join(stats_dir, "scaling.nc")
        stds: dict[str, float] = {}
        if os.path.isfile(std_path):
            with xr.open_dataset(std_path) as sds:
                for v in sds.data_vars:
                    sv = float(np.nanmean(sds[v].values))
                    if math.isfinite(sv) and sv > 0.0:
                        stds[str(v)] = sv

        os.makedirs(out_dir, mode=0o755, exist_ok=True)
        h_dim, w_dim = int(extra["grid_shape"][0]), int(extra["grid_shape"][1])
        summary: dict[str, Any] = {
            "model": plan["model"],
            "data_dir": out_dir,
            "seq_len": seq_len,
            "window": window,
            "horizon": horizon,
            "grid": [h_dim, w_dim],
            "variables": [],
        }

        with xr.open_dataset(extra["fv3gfs_ic_file"], use_cftime=True, mask_and_scale=False) as ref_ds:
            total_ref = int(ref_ds.sizes["time"])
            if total_ref < n_train_steps + n_valid_steps:
                raise ExecutionError(
                    f"FV3GFS reference NetCDF {extra['fv3gfs_ic_file']} has {total_ref} timesteps; "
                    f"need at least {n_train_steps + n_valid_steps} for synthetic train+valid splits."
                )
            summary["variables"] = sorted(str(v) for v in ref_ds.data_vars)

            for which, rel_sub, fname, offset, n_steps, n_samples, rng_off in (
                ("train", os.path.join("train", "ic_0001"), "synthetic_0001.nc", 0, n_train_steps, n_train_samples, 0),
                (
                    "valid",
                    os.path.join("validation", "ic_0011"),
                    "synthetic_0011.nc",
                    n_train_steps,
                    n_valid_steps,
                    n_valid_samples,
                    1,
                ),
            ):
                split_dir = os.path.join(out_dir, rel_sub)
                os.makedirs(split_dir, mode=0o755, exist_ok=True)
                target_path = os.path.join(split_dir, fname)
                rng = np.random.default_rng(seed + rng_off)

                sub = ref_ds.isel(time=slice(offset, offset + n_steps)).load()
                for vname in list(sub.data_vars):
                    vstr = str(vname)
                    da = sub[vname]
                    if (
                        vstr.startswith("ak_")
                        or vstr.startswith("bk_")
                        or "time" not in da.dims
                        or vstr in ("ocean_fraction", "land_fraction", "HGTsfc")
                    ):
                        continue
                    if not np.issubdtype(da.dtype, np.floating):
                        continue
                    arr = np.asarray(da.values, dtype=np.float32).copy()
                    sv = stds.get(vstr)
                    if sv is None:
                        fin = arr[np.isfinite(arr)]
                        sv = float(np.std(fin)) if fin.size else 1.0
                        if not math.isfinite(sv) or sv <= 0.0:
                            sv = 1.0
                    noise = rng.standard_normal(arr.shape, dtype=np.float32)
                    arr = arr + np.float32(0.05 * sv) * noise
                    if "specific_total_water" in vstr or vstr == "PRESsfc":
                        np.maximum(arr, np.float32(1e-6), out=arr)
                    sub[vname] = xr.DataArray(arr.astype(da.dtype, copy=False), dims=da.dims, coords=da.coords, attrs=da.attrs)

                fd, tmp_nc = tempfile.mkstemp(prefix=f".syn-{which}-", suffix=".nc", dir=split_dir)
                os.close(fd)
                try:
                    sub.to_netcdf(tmp_nc, engine="netcdf4")
                    os.chmod(tmp_nc, 0o644)
                    os.replace(tmp_nc, target_path)
                finally:
                    if os.path.exists(tmp_nc):
                        os.unlink(tmp_nc)

                summary[f"{which}_samples"] = n_samples
                summary[f"{which}_steps"] = n_steps
                summary[f"{which}_file"] = target_path

        return summary


def fingerprint(ckpt_path: str) -> dict[str, str]:
    """Return {param_name: tensor_sha256} for trained Stage-1 & Stage-2 weights in *ckpt_path*."""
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
    return {k: _tensor_digest(v) for k, v in sd.items() if isinstance(v, torch.Tensor)}


def smoke_forecast(plan: dict[str, Any], ckpt_path: str, steps: int) -> dict[str, Any]:
    """Reload saved Stage-1 interpolator + Stage-2 forecaster pair and run normal EMA `MultiStepStepper.run_on_batch`."""
    with _scoped_offline_env():
        import numpy as np
        import torch
        import xarray as xr

        extra = plan["backend_extra"]
        executed_sha = sha256_file(ckpt_path)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ipol_sd = ck.get("interpolator_state_dict") if isinstance(ck, dict) else None
        fc_sd = ck.get("forecaster_state_dict") if isinstance(ck, dict) else None
        if not isinstance(ipol_sd, dict) or not isinstance(fc_sd, dict):
            raise ExecutionError(f"Trained Spherical DYffusion checkpoint {ckpt_path} missing pair state_dicts.")

        expected_ipol_digest = ck.get("frozen_interpolator_digest") if isinstance(ck, dict) else None
        actual_ipol_digest = _state_dict_digest(ipol_sd)
        if expected_ipol_digest and actual_ipol_digest != str(expected_ipol_digest):
            raise ExecutionError(
                f"Exported interpolator digest {actual_ipol_digest[:12]} does not match "
                f"frozen Stage-1 digest {str(expected_ipol_digest)[:12]}."
            )

        with _sdyff_code_context(extra), tempfile.TemporaryDirectory(prefix="aimip-sdyff-s4-") as work_dir:
            from src.ace_inference.core.optimization import NullOptimization

            # Materialize the trained Stage-1 interpolator checkpoint (including updated EMA) for MultiStepStepper.
            ipol_raw = _load_published_ckpt(str(extra["interpolator_ckpt"]))
            ipol_raw["state_dict"] = ipol_sd
            trained_ipol_path = os.path.join(work_dir, "trained_interpolator.ckpt")
            _atomic_torch_save(ipol_raw, trained_ipol_path)

            ipol_mod, stepper, _, _, _ = _build_pair_from_published(
                extra,
                init_mode="checkpoint",
                interpolator_ckpt_override=trained_ipol_path,
                forecaster_sd_override=fc_sd,
                interpolator_sd_override=ipol_sd,
            )
            if expected_ipol_digest:
                _verify_frozen_interpolator(ipol_mod, stepper.module, str(expected_ipol_digest))
            # Preserve normal upstream EMA inference configuration (SD _base_experiment.py:387-389,828).
            stepper.module.eval()

            # Load `steps + 1` contiguous 6-hourly frames from staged Zenodo FV3GFS reference (synchronous I/O).
            need_vars = list(stepper._config.all_names)
            data: dict[str, torch.Tensor] = {}
            with xr.open_dataset(extra["fv3gfs_ic_file"], decode_times=False) as ds:
                for v in need_vars:
                    if v not in ds.data_vars:
                        continue
                    da = ds[v]
                    if "time" in da.dims:
                        arr = np.asarray(da.isel(time=slice(0, int(steps) + 1)).values, dtype=np.float32)
                    else:
                        arr = np.broadcast_to(
                            np.asarray(da.values, dtype=np.float32)[None], (int(steps) + 1, *da.shape)
                        ).copy()
                    data[v] = torch.from_numpy(arr).unsqueeze(0)  # (1, steps + 1, H, W)

            torch.manual_seed(int(plan["schedule"]["seed"]))
            with torch.inference_mode():
                stepped = stepper.run_on_batch(data, NullOptimization(), n_forward_steps=int(steps))
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            bad: list[str] = []
            checked = 0
            for v in SDYFF_PREDICTED_VARS:
                if v not in stepped.gen_data:
                    bad.append(f"missing:{v}")
                    continue
                checked += 1
                pred_t = stepped.gen_data[v][:, 1 : int(steps) + 1]
                if int(pred_t.shape[1]) != int(steps) or not torch.isfinite(pred_t).all():
                    bad.append(v)

            all_finite = checked > 0 and not bad
            return {
                "ok": bool(all_finite),
                "steps": int(steps),
                "all_finite": all_finite,
                "variables_checked": checked,
                "non_finite_variables": bad,
                "executed_checkpoint_sha256": executed_sha,
                "frozen_interpolator_digest": actual_ipol_digest,
                "use_ema": bool(getattr(stepper.module, "use_ema", False)),
                "interpolator_use_ema": bool(
                    getattr(getattr(stepper.module.model, "interpolator", None), "use_ema", False)
                ),
            }


# ----------------------------------------------------------------------------- native run.py Hydra helpers


def _build_hydra_child_env(base_env: Any, *, sdyff_code_dir: str) -> dict[str, str]:
    """Build sanitized offline environment for `spherical-dyffusion` `run.py` child processes."""
    env = dict(base_env)
    env.update(_ENV_OVERRIDES)
    for dist_key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(dist_key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HYDRA_FULL_ERROR"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = str(sdyff_code_dir)
    return env


FROZEN_INTERPOLATOR_FILE = "frozen-interpolator.pt"

# Variable layout of the released checkpoints (Rose-STL-Lab/spherical-dyffusion HuggingFace release): the forecaster's
# `datamodule_hyper_parameters` and the interpolator's hydra config (interpolator_sfno_paper_v0_hydra_config.yaml:75-147)
# both use forcing [DSWRFtoa] and HGTsfc as the first input channel. The repository's fv3gfs_prescriptive_only.yaml at
# a10b3e7f moved HGTsfc to forcing_names (34 inputs); with that layout the authors' own
# hack_for_imprecise_interpolation (dyffusion.py:655-661) prepends a channel the forecaster lacks and p_losses fails
# (x_t has 34 channels, the interpolation 35). Both arms therefore train with the layout of the released weights,
# checked against the checkpoint in the job (`verify_released_layout`).
RELEASED_OUT_NAMES: tuple[str, ...] = (
    "PRESsfc", "surface_temperature",
    *(f"air_temperature_{k}" for k in range(8)),
    *(f"specific_total_water_{k}" for k in range(8)),
    *(f"eastward_wind_{k}" for k in range(8)),
    *(f"northward_wind_{k}" for k in range(8)),
)
RELEASED_IN_NAMES: tuple[str, ...] = ("HGTsfc", *RELEASED_OUT_NAMES)
RELEASED_FORCING_NAMES: tuple[str, ...] = ("DSWRFtoa",)
RELEASED_DROPOUT_MLP = 0.02
RELEASED_LAYOUT_OVERRIDES: tuple[str, ...] = (
    f"datamodule.forcing_names=[{','.join(RELEASED_FORCING_NAMES)}]",
    f"datamodule.in_names=[{','.join(RELEASED_IN_NAMES)}]",
    f"datamodule.out_names=[{','.join(RELEASED_OUT_NAMES)}]",
    # Released forecaster model_config has dropout_mlp=0.02 (MLP = fc1, act, drop, fc2, drop; weights at fwd.0 and
    # fwd.3); configs/model/sfno.yaml:19 defaults to 0.0 (fwd.0, fwd.2), which cannot hold the released weights.
    f"model.dropout_mlp={RELEASED_DROPOUT_MLP}",
)


def verify_released_layout(forecaster_ckpt: str) -> None:
    """Fail closed unless the released forecaster checkpoint uses RELEASED_* names (job side, imports torch)."""
    ck = _load_published_ckpt(forecaster_ckpt)
    dm = ck.get("datamodule_hyper_parameters") or {}
    got = {k: tuple(dm.get(k) or ()) for k in ("forcing_names", "in_names", "out_names")}
    want = {"forcing_names": RELEASED_FORCING_NAMES, "in_names": RELEASED_IN_NAMES, "out_names": RELEASED_OUT_NAMES}
    if got != want:
        raise ExecutionError(f"Released forecaster datamodule layout differs from RELEASED_*: {got}")
    mc = (ck.get("hyper_parameters") or {}).get("model_config") or {}
    if float(mc.get("dropout_mlp") or 0.0) != RELEASED_DROPOUT_MLP:
        raise ExecutionError(f"Released forecaster dropout_mlp is {mc.get('dropout_mlp')!r}, expected {RELEASED_DROPOUT_MLP}.")


def build_hydra_overrides(
    plan: dict[str, Any],
    *,
    data_dir: str,
    exp_dir: str,
    target_step: int,
    run_name: str | None = None,
) -> list[str]:
    """Build leaf Hydra overrides for `Rose-STL-Lab/spherical-dyffusion@a10b3e7f` `run.py experiment=fv3gfs_dyffusion`.

    Preserves the authors' `fv3gfs.yaml` / `fv3gfs_dyffusion.yaml` recipe (optimizer LR/weight_decay,
    `use_ema=True`, `ema_decay=0.9999`, `CosineAnnealingLR`, `precision=16`, `gradient_clip_val=0.5`,
    frozen released interpolator) and emits ONLY documented leaf `user_keys` plus explicitly audited
    `(s)` differences (`callbacks=default`, `module.optimizer.name=adamw`,
    `+diffusion.hack_for_imprecise_interpolation=True`, and smoke validation horizon overrides).
    """
    extra = plan["backend_extra"]
    sch = plan["schedule"]
    res = plan["resources"]
    experiment = str(extra.get("experiment") or _SDYFF_EXPERIMENT)
    stats_dir = str(extra.get("stats_dir") or os.path.join(extra["code_dir"], "data_statistics"))
    ipol_run_id = str(extra.get("interpolator_run_id") or _read_interpolator_run_id(str(extra["interpolator_cfg"])))
    name = run_name or os.path.basename(str(plan["run_dir"]).rstrip("/")) or "sdyff"
    # The authors' _base_data_config.yaml:17 sets persistent_workers: True, and the step-interval scheduler in
    # _base_experiment.py:1198 builds train_dataloader() before AbstractDataModule._check_args can switch it off,
    # so num_workers=0 fails inside the authors' code. Keep at least one loader worker.
    num_workers = 1 if plan.get("smoke") else max(1, int(sch.get("num_data_workers") or 0))
    batch_size = int(sch["batch_size"])
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    log_dir = os.path.join(exp_dir, "logs")

    overrides: list[str] = [
        f"experiment={experiment}",
        f"work_dir={exp_dir}",
        f"ckpt_dir={ckpt_dir}",
        f"log_dir={log_dir}",
        f"name={name}",
        f"seed={int(sch['seed'])}",
        f"datamodule.data_dir={data_dir}",
        f"datamodule.data_dir_stats={stats_dir}",
        f"datamodule.batch_size={batch_size}",
        f"datamodule.eval_batch_size={batch_size}",
        f"datamodule.num_workers={num_workers}",
        f"trainer.devices={int(res['gpus_per_node'])}",
        f"trainer.num_nodes={int(res['nodes'])}",
        f"+trainer.max_steps={int(target_step)}",
        f"diffusion.interpolator_run_id={ipol_run_id}",
        f"diffusion.interpolator_local_checkpoint_path={extra['interpolator_ckpt']}",
        f"+diffusion.interpolator_local_config_path={extra['interpolator_cfg']}",
        "logger=none",
        "print_config=False",
        # Named (s) overrides audited explicitly in parity.json (not in user_keys):
        "callbacks=default",
        "module.optimizer.name=adamw",
        "+diffusion.hack_for_imprecise_interpolation=True",
        *RELEASED_LAYOUT_OVERRIDES,
    ]
    if int(sch.get("epochs") or 0) > 60:
        overrides.append(f"trainer.max_epochs={int(sch['epochs'])}")
    if plan.get("smoke"):
        overrides.extend(
            [
                "+trainer.limit_val_batches=0",
                "trainer.num_sanity_val_steps=0",
                "datamodule.prediction_horizon=null",
                "datamodule.prediction_horizon_long=null",
            ]
        )
    return overrides


def _find_latest_lightning_ckpt(exp_dir: str) -> str | None:
    """Return the latest Lightning `.ckpt` in `<exp_dir>/checkpoints/` (preferring `last.ckpt`)."""
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    last_ckpt = os.path.join(ckpt_dir, "last.ckpt")
    if os.path.isfile(last_ckpt):
        return last_ckpt
    ckpts = [
        os.path.join(ckpt_dir, fname)
        for fname in os.listdir(ckpt_dir)
        if fname.endswith(".ckpt") and fname != "aimip-best.ckpt" and os.path.isfile(os.path.join(ckpt_dir, fname))
    ]
    if not ckpts:
        return None
    ckpts.sort(key=os.path.getmtime)
    return ckpts[-1]


def _read_lightning_global_step(ckpt_path: str) -> int:
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ExecutionError(f"Malformed Lightning checkpoint: {ckpt_path}")
    return int(ck.get("global_step", 0))


def _resolve_shared_data_dir(plan: dict[str, Any], state_root: str) -> str:
    """Return the FV3GFS data_dir containing `train/ic_0001` and `validation/ic_0011`."""
    smoke_meta_path = os.path.join(state_root, "smoke-data.json")
    if os.path.isfile(smoke_meta_path):
        with open(smoke_meta_path, encoding="utf-8") as fh:
            smoke_meta = json.load(fh)
        data_dir = smoke_meta.get("data_dir")
        if isinstance(data_dir, str) and os.path.isdir(data_dir):
            return data_dir
    train_path = str(((plan.get("data") or {}).get("train") or {}).get("path") or "")
    if train_path:
        parent = os.path.dirname(train_path.rstrip("/"))
        if os.path.isdir(os.path.join(parent, "train")):
            return parent
    raise ExecutionError("Could not resolve Spherical DYffusion synthetic FV3GFS data_dir.")


def _load_forecaster_weights_preserving_interpolator(model: Any, forecaster_ckpt: str) -> int:
    """Strictly load published forecaster + EMA weights while keeping the frozen released interpolator untouched."""
    import torch

    fc_raw = _load_published_ckpt(forecaster_ckpt)
    fc_sd = fc_raw.get("state_dict") if isinstance(fc_raw, dict) else None
    if not isinstance(fc_sd, dict) or not fc_sd:
        raise ExecutionError(f"Forecaster checkpoint has no state_dict: {forecaster_ckpt}")

    model_sd = model.state_dict()
    load_sd: dict[str, Any] = {}
    checked = 0
    for key, target_t in model_sd.items():
        if key.startswith("model.interpolator."):
            # Keep the released interpolator weights loaded & frozen by DYffusion.__init__.
            load_sd[key] = target_t.detach().clone()
            continue
        if key not in fc_sd:
            raise ExecutionError(f"Forecaster checkpoint missing required key: {key!r}")
        src_v = fc_sd[key]
        if not isinstance(src_v, torch.Tensor):
            raise ExecutionError(f"Forecaster checkpoint has non-tensor entry for {key!r}")
        if tuple(src_v.shape) != tuple(target_t.shape) or src_v.dtype != target_t.dtype:
            raise ExecutionError(
                f"Forecaster checkpoint mismatch for {key!r}: "
                f"{tuple(src_v.shape)}/{src_v.dtype} != {tuple(target_t.shape)}/{target_t.dtype}"
            )
        load_sd[key] = src_v
        checked += 1

    unexpected = [k for k in fc_sd if not k.startswith("model.interpolator.") and k not in model_sd]
    if unexpected:
        raise ExecutionError(f"Forecaster checkpoint has unexpected keys: {unexpected[:4]}")
    if checked == 0:
        raise ExecutionError(f"No forecaster tensors verified from {forecaster_ckpt}")

    model.load_state_dict(load_sd, strict=True)
    for key, actual in model.state_dict().items():
        if key.startswith("model.interpolator."):
            continue
        if not torch.equal(actual.detach().cpu(), load_sd[key].detach().cpu()):
            raise ExecutionError(f"Loaded forecaster tensor differs from checkpoint for {key!r}")
    return checked


def _build_sdyff_payload(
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

    fc_sd = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in ck["state_dict"].items()}
    emb_prefix = "model.interpolator."
    ipol_sd = {k[len(emb_prefix) :]: v for k, v in fc_sd.items() if k.startswith(emb_prefix)}
    if not ipol_sd:
        ipol_file = os.path.join(state_root, FROZEN_INTERPOLATOR_FILE)
        if not os.path.isfile(ipol_file):
            raise ExecutionError(
                f"Lightning checkpoint {lightning_ckpt_path} holds no interpolator and {ipol_file} is missing."
            )
        ipol_sd = torch.load(ipol_file, map_location="cpu", weights_only=True)
        fc_sd = {**fc_sd, **{emb_prefix + k: v for k, v in ipol_sd.items()}}
    frozen_ipol_digest = _state_dict_digest(ipol_sd)

    trainable_keys: list[str] = []
    init_path = os.path.join(state_root, "smoke-initial.json")
    if os.path.isfile(init_path):
        with open(init_path, encoding="utf-8") as fh:
            init_doc = json.load(fh)
        expected_ipol = init_doc.get("frozen_interpolator_digest")
        if expected_ipol and str(expected_ipol) != frozen_ipol_digest:
            raise ExecutionError(
                f"Frozen interpolator drifted during Stage-2 training "
                f"(expected {str(expected_ipol)[:12]}, got {frozen_ipol_digest[:12]})."
            )
        frozen_map = init_doc.get("frozen") or {}
        for fk, orig_sha in frozen_map.items():
            if fk not in fc_sd or _tensor_digest(fc_sd[fk]) != orig_sha:
                raise ExecutionError(f"Frozen interpolator parameter {fk!r} mutated during training.")
        t_map = init_doc.get("trainable") or {}
        if isinstance(t_map, dict) and t_map:
            trainable_keys = sorted(t_map.keys())
    if not trainable_keys:
        trainable_keys = sorted(
            k for k, v in fc_sd.items() if isinstance(v, torch.Tensor) and not k.startswith(emb_prefix)
        )

    payload: dict[str, Any] = {
        "epoch": int(committed_epoch),
        "num_batches_seen": int(global_step),
        "current_epoch_num_batches_seen": int(cur_epoch_batches),
        "global_step": int(global_step),
        "lightning_epoch": int(ck.get("epoch", 0)),
        "lightning_ckpt_path": lightning_ckpt_path,
        "frozen_interpolator_digest": frozen_ipol_digest,
        "optimization": ck.get("optimizer_states", []),
        "interpolator_state_dict": ipol_sd,
        "forecaster_state_dict": fc_sd,
        "state_dict": fc_sd,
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
    """Mirror native Lightning `.ckpt` into `ckpt.tar` and validation-tracked `best_ckpt.tar` and verify frozen interpolator."""
    from . import decide_best_checkpoint_write

    payload, global_step = _build_sdyff_payload(plan, lightning_ckpt_path, state_root)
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
            else _build_sdyff_payload(
                plan, best_src, state_root, val_metric=best_val, best_val_metric=best_val
            )[0]
        )
        _atomic_torch_save(best_payload, best_path)
    return global_step


# ----------------------------------------------------------------------------- child runner (--run-hydra)


def _run_hydra_child(run_dir: str, segment: int, hydra_overrides: list[str]) -> int:
    """Invoke `Rose-STL-Lab/spherical-dyffusion@a10b3e7f` `run.py`/`src.train.run_model` with a read-only observer."""
    os.environ["HYDRA_FULL_ERROR"] = "1"
    if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
        from ..train_parity import enable_torch_determinism

        enable_torch_determinism(
            seed=int(os.environ.get("AIMIP_PARITY_SEED", "0")),
            warn_only=(os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1"),
        )
    import hydra
    import pytorch_lightning as pl
    import torch

    plan = load_plan(run_dir)
    extra = plan["backend_extra"]
    train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
    exp_dir = os.path.join(train_root, "exp")
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    log_path = os.path.join(train_root, "out.log")
    state_root = os.path.join(run_dir, "train-state")
    os.makedirs(train_root, mode=0o755, exist_ok=True)
    os.makedirs(state_root, mode=0o755, exist_ok=True)

    resume_ckpt = _find_latest_lightning_ckpt(exp_dir)
    init_mode = str((plan.get("init") or {}).get("mode") or extra.get("init_mode") or "checkpoint")
    base_checked_box: list[int] = [0]

    with _sdyff_code_context(extra) as code_dir:
        import src.train as st

        class _AimipSdyffObserver(pl.Callback):
            """Read-only observer: full-precision loss log, step-0 trainable+frozen digests, and end-of-segment ckpt."""

            def __init__(self) -> None:
                self._log_fh: Any = None
                self._last_logged_step: int = -1

            def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
                if not getattr(trainer, "is_global_zero", True):
                    return
                if hasattr(pl_module, "model") and hasattr(pl_module.model, "interpolator"):
                    for name, param in pl_module.model.interpolator.named_parameters():
                        if param.requires_grad:
                            raise ExecutionError(f"Embedded Stage-1 interpolator parameter {name!r} is not frozen.")

                if hasattr(pl_module, "model") and hasattr(pl_module.model, "interpolator"):
                    self._ipol_digest0 = _state_dict_digest(pl_module.model.interpolator.state_dict())
                # The authors' DYffusion does not save its frozen interpolator in Lightning checkpoints
                # (state_dict holds model.model.* and model_ema.* only); keep the weights it trains with beside them.
                ipol_file = os.path.join(state_root, FROZEN_INTERPOLATOR_FILE)
                if hasattr(pl_module, "model") and hasattr(pl_module.model, "interpolator") and not os.path.isfile(ipol_file):
                    _atomic_torch_save(
                        {k: v.detach().cpu() for k, v in pl_module.model.interpolator.state_dict().items()}, ipol_file
                    )
                smoke_init_path = os.path.join(state_root, "smoke-initial.json")
                if plan["smoke"] and int(trainer.global_step) == 0 and not os.path.isfile(smoke_init_path):
                    from ..train_parity import read_torch_determinism_flags

                    trainable: dict[str, str] = {}
                    frozen: dict[str, str] = {}
                    for name, param in pl_module.named_parameters():
                        if name.startswith("model.interpolator."):
                            frozen[name] = _tensor_digest(param)
                        elif param.requires_grad:
                            trainable[name] = _tensor_digest(param)
                    ipol_digest = (
                        _state_dict_digest(pl_module.model.interpolator.state_dict())
                        if hasattr(pl_module, "model") and hasattr(pl_module.model, "interpolator")
                        else None
                    )
                    _write_json_atomic(
                        smoke_init_path,
                        {
                            "trainable": trainable,
                            "frozen": frozen,
                            "frozen_interpolator_digest": ipol_digest,
                            "determinism_flags": read_torch_determinism_flags(),
                            "base_parameters_checked": int(base_checked_box[0]),
                        },
                    )
                self._log_fh = open(log_path, "a", encoding="utf-8")

            def on_train_batch_end(
                self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int
            ) -> None:
                if not getattr(trainer, "is_global_zero", True):
                    return
                cur_step = int(trainer.global_step)
                if cur_step <= self._last_logged_step:
                    return
                loss_obj = outputs["loss"] if isinstance(outputs, dict) else outputs
                if loss_obj is None:
                    for mk in ("train/loss", "train_loss", "loss"):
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
                if self._log_fh is not None:
                    self._log_fh.write(f"Step {cur_step}: loss={repr(loss_val)}\n")
                    self._log_fh.flush()
                if not math.isfinite(loss_val):
                    raise ExecutionError(f"Non-finite training loss at step {cur_step}: {loss_val!r}")

            def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
                if not getattr(trainer, "is_global_zero", True) or getattr(trainer, "sanity_checking", False):
                    return
                cur_step = int(trainer.global_step)
                if cur_step <= 0:
                    return
                metrics = dict(getattr(trainer, "callback_metrics", {}) or {})
                mon = str(getattr(pl_module, "monitor", "val/avg/crps"))
                for mk in (mon, "val/loss", "val/avg/crps", "val_loss"):
                    if mk in metrics:
                        raw = metrics[mk]
                        val = float(raw.detach().mean().cpu().item() if hasattr(raw, "detach") else raw)
                        if math.isfinite(val):
                            from . import (
                                is_better_validation_metric,
                                record_validation_metric,
                                save_lightning_best_snapshot,
                            )

                            best_native = os.path.join(state_root, "aimip-best.ckpt")
                            if is_better_validation_metric(state_root, val):
                                save_lightning_best_snapshot(trainer, pl_module, best_native)
                            record_validation_metric(
                                state_root, step=cur_step, value=val, metric_name=mk, ckpt_path=best_native
                            )
                            self._last_val_step = cur_step
                            break

            def on_train_end(self, trainer: Any, pl_module: Any) -> None:
                if not getattr(trainer, "is_global_zero", True):
                    return
                # In-memory frozen-interpolator check: the weights the model trained with at the end
                # of this segment must equal those at its start.
                if getattr(self, "_ipol_digest0", None) and hasattr(pl_module.model, "interpolator"):
                    if _state_dict_digest(pl_module.model.interpolator.state_dict()) != self._ipol_digest0:
                        raise ExecutionError("Frozen interpolator changed during this training segment.")
                cur_step = int(trainer.global_step)
                if cur_step > 0:
                    os.makedirs(ckpt_dir, mode=0o755, exist_ok=True)
                    target = os.path.join(ckpt_dir, "last.ckpt")
                    need_save = True
                    if os.path.isfile(target):
                        try:
                            need_save = _read_lightning_global_step(target) < cur_step
                        except Exception:
                            need_save = True
                    if need_save:
                        trainer.save_checkpoint(target)
                    if getattr(self, "_last_val_step", -1) != cur_step:
                        dm = getattr(trainer, "datamodule", None)
                        vdl_fn = getattr(dm, "val_dataloader", None) if dm is not None else None
                        if callable(vdl_fn):
                            def _move_dev(obj: Any, dev: Any) -> Any:
                                if isinstance(obj, torch.Tensor):
                                    return obj.to(dev)
                                if isinstance(obj, dict):
                                    return {k: _move_dev(v, dev) for k, v in obj.items()}
                                if isinstance(obj, list):
                                    return [_move_dev(v, dev) for v in obj]
                                if isinstance(obj, tuple):
                                    return tuple(_move_dev(v, dev) for v in obj)
                                return obj

                            cpu_rng = torch.get_rng_state()
                            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                            was_training = pl_module.training
                            try:
                                torch.manual_seed(int(plan["schedule"]["seed"]) + 9001)
                                vdl_obj = vdl_fn()
                                if isinstance(vdl_obj, (list, tuple)) and vdl_obj:
                                    vdl_obj = vdl_obj[0]
                                raw_vb = next(iter(vdl_obj))
                                pl_module.eval()
                                with torch.no_grad():
                                    vb_dev = _move_dev(raw_vb, pl_module.device)
                                    vout = pl_module.training_step(vb_dev, 0)
                                    vloss_obj = vout["loss"] if isinstance(vout, dict) else vout
                                    vloss_val = (
                                        float(vloss_obj.detach().mean().cpu().item())
                                        if isinstance(vloss_obj, torch.Tensor)
                                        else float(vloss_obj)
                                    )
                                if math.isfinite(vloss_val):
                                    from . import (
                                        is_better_validation_metric,
                                        record_validation_metric,
                                        save_lightning_best_snapshot,
                                    )

                                    best_native = os.path.join(state_root, "aimip-best.ckpt")
                                    if is_better_validation_metric(state_root, vloss_val):
                                        save_lightning_best_snapshot(trainer, pl_module, best_native)
                                    record_validation_metric(
                                        state_root, step=cur_step, value=vloss_val, metric_name="val_loss", ckpt_path=best_native
                                    )
                            except StopIteration:
                                pass
                            finally:
                                if was_training:
                                    pl_module.train()
                                torch.set_rng_state(cpu_rng)
                                if cuda_rng is not None:
                                    torch.cuda.set_rng_state_all(cuda_rng)

            def on_fit_end(self, trainer: Any, pl_module: Any) -> None:
                if self._log_fh is not None:
                    self._log_fh.close()
                    self._log_fh = None

        orig_fit = pl.Trainer.fit

        def _observed_fit(self_trainer: Any, model: Any, *args: Any, **kwargs: Any) -> Any:
            if resume_ckpt is not None:
                kwargs["ckpt_path"] = resume_ckpt
            elif init_mode == "checkpoint":
                base_checked_box[0] = _load_forecaster_weights_preserving_interpolator(
                    model, str(extra["forecaster_ckpt"])
                )
            if not any(isinstance(cb, _AimipSdyffObserver) for cb in getattr(self_trainer, "callbacks", [])):
                self_trainer.callbacks.append(_AimipSdyffObserver())
            return orig_fit(self_trainer, model, *args, **kwargs)

        staged_cfg_dir = os.environ.get("AIMIP_SDYFF_STAGED_CONFIG_DIR") or os.path.join(code_dir, "src", "configs")
        if not os.path.isfile(os.path.join(staged_cfg_dir, "main_config.yaml")):
            raise ExecutionError(f"{plan['model']}: missing main_config.yaml in {staged_cfg_dir}")

        saved_argv = list(sys.argv)
        pl.Trainer.fit = _observed_fit  # type: ignore[method-assign]
        try:
            sys.argv = ["run.py", *hydra_overrides]

            @hydra.main(
                config_path=staged_cfg_dir,
                config_name="main_config.yaml",
                version_base=None,
            )
            def _run_entry(config: Any) -> Any:
                return st.run_model(config)

            _run_entry()
        finally:
            sys.argv = saved_argv
            pl.Trainer.fit = orig_fit  # type: ignore[method-assign]

    return 0


# ----------------------------------------------------------------------------- training segment coordinator (--train)


def _train_segment(run_dir: str, segment: int) -> int:
    with _scoped_offline_env():
        old_umask = os.umask(0o077)
        os.umask(old_umask | 0o022)

        plan = load_plan(run_dir)
        extra = plan["backend_extra"]
        sch = plan["schedule"]
        train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
        exp_dir = os.path.join(train_root, "exp")
        ckpt_root = os.path.join(train_root, "training_checkpoints")
        state_root = os.path.join(run_dir, "train-state")
        for p in (train_root, ckpt_root, state_root):
            os.makedirs(p, mode=0o755, exist_ok=True)
        ckpt_path = os.path.join(ckpt_root, "ckpt.tar")
        best_path = os.path.join(ckpt_root, "best_ckpt.tar")

        code_dir = _verify_sdyff_code_in_job(extra)
        verify_released_layout(str(extra["forecaster_ckpt"]))
        data_dir = _resolve_shared_data_dir(plan, state_root)

        latest_existing = _find_latest_lightning_ckpt(exp_dir)
        start_step = _read_lightning_global_step(latest_existing) if latest_existing else 0

        max_epochs = int(sch["epochs"])
        segment_epochs = int(sch["segment_epochs"])
        if sch.get("batches_per_epoch"):
            bpe = int(sch["batches_per_epoch"])
            total_steps = max(1, max_epochs * bpe)
            segment_steps = max(1, segment_epochs * bpe)
        else:
            total_steps = max(1, int(sch.get("max_steps") or 10000))
            segment_steps = max(1, math.ceil(total_steps * segment_epochs / max(1, max_epochs)))
        target_step = min(total_steps, start_step + segment_steps)

        if start_step >= total_steps and latest_existing:
            _mirror_lightning_ckpt(
                plan, latest_existing, ckpt_path=ckpt_path, best_path=best_path, state_root=state_root
            )
            return 0

        shared_staged_dir = (os.environ.get("AIMIP_SDYFF_STAGED_CONFIG_DIR") or "").strip()
        if shared_staged_dir:
            staged_main = os.path.join(shared_staged_dir, "main_config.yaml")
            if not os.path.isfile(staged_main):
                raise ExecutionError(f"{plan['model']}: shared staged config missing main_config.yaml: {staged_main}")
            staged_cfg_dir = shared_staged_dir
        else:
            staged_receipt = stage_sdyff_config_tree(
                os.path.join(code_dir, "src", "configs"),
                os.path.join(train_root, "staged-configs"),
            )
            _write_json_atomic(os.path.join(state_root, "sdyff-staged-config.json"), staged_receipt)
            staged_cfg_dir = staged_receipt["staged_configs_dir"]
            staged_main = staged_receipt["staged_main_config"]

        overrides = build_hydra_overrides(
            plan,
            data_dir=data_dir,
            exp_dir=exp_dir,
            target_step=target_step,
        )

        child_env = _build_hydra_child_env(os.environ, sdyff_code_dir=code_dir)
        child_env["AIMIP_SDYFF_STAGED_CONFIG_DIR"] = staged_cfg_dir
        child_env["CONFIG_PATH"] = staged_main
        child_cmd = [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "aimip.train_backends.sdyff",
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
            raise ExecutionError(f"{plan['model']}: spherical-dyffusion run.py child exited with code {rc}.")

        latest_after = _find_latest_lightning_ckpt(exp_dir)
        if latest_after is None:
            raise ExecutionError(
                f"{plan['model']}: spherical-dyffusion run.py finished without saving a checkpoint in {exp_dir}/checkpoints."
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
            print(f"Spherical DYffusion training rank failed: {exc}", file=sys.stderr)
            sys.exit(1)
    if len(sys.argv) >= 5 and sys.argv[1] == "--run-hydra" and "--" in sys.argv:
        sep = sys.argv.index("--")
        try:
            sys.exit(_run_hydra_child(sys.argv[2], int(sys.argv[3]), sys.argv[sep + 1 :]))
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            traceback.print_exc(file=sys.stderr)
            print(f"Spherical DYffusion run.py runner failed: {exc}", file=sys.stderr)
            sys.exit(1)
    sys.exit("Usage: python -m aimip.train_backends.sdyff --train <run_dir> <segment>")
