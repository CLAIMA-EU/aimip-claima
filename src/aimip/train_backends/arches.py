"""Training backend for ArchesClimate-SSP (`archesclimate-ssp`).

Torch-free at module import time: all torch / hydra / omegaconf / tensordict imports stay inside
job hooks (`write_synthetic`, `fingerprint`, `smoke_forecast`, and `--train`).

ArchesClimate-SSP has no upstream licence and is NEVER packaged or downloaded by this backend;
users must supply the checkout at `$AIMIP_DATA/code/ArchesClimate-SSP` (verified against the
pinned tree digest) or via `$AIMIP_ARCHES_CODE` (tree digest pinned in the plan and re-verified
in every segment and S4).
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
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
from typing import Any

from ..errors import ConfigError, ExecutionError, ValidationError
from ..train_plan import EXPERIMENT_SUBDIR, load_plan, sha256_file

ARCHES_COMMIT = "06ce82dca2414db4f1b3d6940b61c5cd723f4620"
_ARCHES_CODE_REL_DIR = "code/ArchesClimate-SSP"
_ARCHES_MODULE_CONFIG = "archesclimate-ssp-deterministic"
_ARCHES_CLUSTER_CONFIG = "external"
_REF_SCENARIO = "ssp434"
_REF_MEMMAP_NAME = f"r1i1p1f1_{_REF_SCENARIO}_interpolation.memmap"
_SYN_TRAIN_MEMMAP = "r1i1p1f1_historical_interpolation.memmap"
_SYN_VALID_MEMMAP = _REF_MEMMAP_NAME
_SYN_TEST_MEMMAP = "r1i1p1f1_ssp585_interpolation.memmap"
_LIGHTNING_STEP_RE = re.compile(r"step-(\d+)\.ckpt$")


def _memmap_name_for_token(token: str) -> str:
    tok = str(token).strip()
    if tok.endswith("_interpolation.memmap"):
        return tok
    if tok.startswith("r1i1p1f1_"):
        return f"{tok}_interpolation.memmap"
    return f"r1i1p1f1_{tok}_interpolation.memmap"


def _resolve_synthetic_memmap_names_all(config_yaml: str | None) -> tuple[str, str, str]:
    """Read train_filter / val_filter / test_filter from *config_yaml* and pick matching memmap filenames."""
    if not config_yaml or not os.path.isfile(config_yaml):
        return _SYN_TRAIN_MEMMAP, _SYN_VALID_MEMMAP, _SYN_TEST_MEMMAP

    def _as_tokens(raw: Any) -> list[str]:
        if isinstance(raw, (list, tuple)):
            return [str(x).strip() for x in raw if str(x).strip()]
        if isinstance(raw, str) and raw.strip():
            return [raw.strip()]
        return []

    train_tokens: list[str] = []
    val_tokens: list[str] = []
    test_tokens: list[str] = []

    try:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(config_yaml)

        def _select_list(paths: tuple[str, ...]) -> list[str]:
            for dotted in paths:
                try:
                    val = OmegaConf.select(cfg, dotted, default=None)
                except Exception:
                    continue
                if val is None:
                    continue
                try:
                    resolved = OmegaConf.to_container(val, resolve=True)
                except Exception:
                    resolved = val
                toks = _as_tokens(resolved)
                if toks:
                    return toks
            return []

        train_tokens = _select_list(("dataloader.dataset.train_filter", "module.train_filter"))
        val_tokens = _select_list(("dataloader.dataset.val_filter", "module.val_filter"))
        test_tokens = _select_list(("dataloader.dataset.test_filter", "module.test_filter"))
    except ImportError:
        import yaml

        with open(config_yaml, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}

        def _lookup(root: Any, dotted: str) -> Any:
            cur = root
            for part in dotted.split("."):
                if not isinstance(cur, dict) or part not in cur:
                    return None
                cur = cur[part]
            return cur

        def _resolve_yaml_list(paths: tuple[str, ...]) -> list[str]:
            for dotted in paths:
                val = _lookup(doc, dotted)
                if isinstance(val, str) and val.startswith("${") and val.endswith("}"):
                    val = _lookup(doc, val[2:-1].strip())
                toks = _as_tokens(val)
                if toks:
                    return toks
            return []

        train_tokens = _resolve_yaml_list(("dataloader.dataset.train_filter", "module.train_filter"))
        val_tokens = _resolve_yaml_list(("dataloader.dataset.val_filter", "module.val_filter"))
        test_tokens = _resolve_yaml_list(("dataloader.dataset.test_filter", "module.test_filter"))

    excluded = set(val_tokens) | set(test_tokens)
    eligible_train = [t for t in train_tokens if t not in excluded] or train_tokens
    chosen_train: str | None = None
    if eligible_train:
        if "historical" in eligible_train:
            chosen_train = "historical"
        else:
            chosen_train = next((t for t in eligible_train if t.startswith("ssp")), eligible_train[0])

    chosen_val = val_tokens[0] if val_tokens else None
    chosen_test = test_tokens[0] if test_tokens else None
    train_name = _memmap_name_for_token(chosen_train) if chosen_train else _SYN_TRAIN_MEMMAP
    valid_name = _memmap_name_for_token(chosen_val) if chosen_val else _SYN_VALID_MEMMAP
    test_name = _memmap_name_for_token(chosen_test) if chosen_test else _SYN_TEST_MEMMAP
    return train_name, valid_name, test_name


def _resolve_synthetic_memmap_names(config_yaml: str | None) -> tuple[str, str]:
    """Read train_filter / val_filter from the resolved model config and pick matching memmap filenames."""
    train_name, valid_name, _ = _resolve_synthetic_memmap_names_all(config_yaml)
    return train_name, valid_name
# Exact time axis per leaf in ArchesClimate-SSP@06ce82dc's 0-D memmap dataloader:
# surface (V=8, T, H, W), level (V=5, T, P=17, H, W), lev (V=1, T, Z=10, H, W),
# spatial_forcings (V=19, T, H, W), non_spatial_forcings (V=6, T), ozone (T, C=66, H, W).
_MEMMAP_TIME_AXIS: dict[str, int] = {
    "surface": 1,
    "level": 1,
    "lev": 1,
    "spatial_forcings": 1,
    "non_spatial_forcings": 1,
    "ozone": 0,
}

SUPPORTED: dict[str, dict[str, Any]] = {
    "archesclimate-ssp": {
        "init_modes": ["checkpoint", "scratch"],
        "lora": False,
        "venv": "venv-emu",
        "trainer_pin": f"grahamclyne/ArchesClimate-SSP@{ARCHES_COMMIT}",
        "network": "ArchesClimate-SSP (monthly atmosphere-ocean emulator)",
        "loss": "ArchesClimate training_step",
    },
}

_ENV_OVERRIDES: dict[str, str] = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "GIT_PYTHON_REFRESH": "quiet",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HYDRA_FULL_ERROR": "1",
}


# ----------------------------------------------------------------------------- helpers (torch-free)


def _resolve_data_root(spec: Any, opts: dict[str, Any]) -> str:
    from ..registry import resolve_data_dir

    reg = opts.get("registry_inputs") or {}
    return resolve_data_dir(reg.get("data_dir"), playground_dir=reg.get("playground_dir"))


def _resolve_arches_code_for_plan(data_root: str) -> tuple[str, str, int, bool]:
    """Locate and verify user-supplied ArchesClimate-SSP source without downloading or packaging it."""
    from ..setup_data import compute_arches_tree_digest, verify_arches_code_dir
    from ..validators import validate_safe_path

    ovr = (os.environ.get("AIMIP_ARCHES_CODE") or "").strip()
    if ovr:
        code_dir = validate_safe_path(ovr, label="AIMIP_ARCHES_CODE")
        if not os.path.isdir(code_dir) or os.path.islink(code_dir):
            raise ValidationError(f"AIMIP_ARCHES_CODE is missing or symlinked: {code_dir}")
        tree_sha, tree_files = compute_arches_tree_digest(code_dir)
        return code_dir, tree_sha, int(tree_files), True

    expected_dir = os.path.join(data_root, _ARCHES_CODE_REL_DIR)
    if not os.path.isdir(expected_dir) or os.path.islink(expected_dir):
        raise ConfigError(
            "archesclimate-ssp has no upstream licence and is never packaged: supply the checkout at "
            f"{expected_dir} or set $AIMIP_ARCHES_CODE.",
            field="model",
        )
    info = verify_arches_code_dir(data_root)
    return str(info["code_dir"]), str(info["tree_sha256"]), int(info["files"]), False


def _verify_arches_code_in_job(extra: dict[str, Any]) -> str:
    """Re-verify the user-supplied ArchesClimate-SSP checkout inside a job before importing it."""
    from ..setup_data import compute_arches_tree_digest, verify_arches_code_dir
    from ..validators import validate_safe_path

    src = validate_safe_path(str(extra["code_dir"]), label="ArchesClimate-SSP code_dir")
    if not os.path.isdir(src) or os.path.islink(src):
        raise ValidationError(f"ArchesClimate-SSP code directory missing or symlinked: {src}")
    is_ovr = bool(extra.get("code_is_override", False) or (os.environ.get("AIMIP_ARCHES_CODE") or "").strip())
    if is_ovr:
        exp_sha = extra.get("code_tree_sha256")
        exp_files = extra.get("code_tree_files")
        if not exp_sha or exp_files is None:
            raise ValidationError(
                f"Refusing unverified ArchesClimate-SSP override ({src}): "
                "code_tree_sha256 and code_tree_files must be pinned in the training plan."
            )
        got_sha, got_files = compute_arches_tree_digest(src)
        if got_files != int(exp_files) or got_sha.lower() != str(exp_sha).lower():
            raise ValidationError(
                f"Refusing tampered ArchesClimate-SSP override ({src}): expected "
                f"{exp_files} files / {exp_sha}, got {got_files} / {got_sha}."
            )
    else:
        verify_arches_code_dir(os.path.dirname(os.path.dirname(src)))
    return src


@contextlib.contextmanager
def _staged_arches_code(extra: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Verify and stage a private copy of ArchesClimate-SSP with `cmip_stats_new_ozone.pt` symlinked in."""
    src = _verify_arches_code_in_job(extra)
    stats_file = str(extra["stats_file"])
    if not os.path.isfile(stats_file):
        raise ConfigError(f"ArchesClimate-SSP statistics file missing: {stats_file}")

    work_dir = tempfile.mkdtemp(prefix="aimip-arches-train-")
    saved_sys_path = list(sys.path)
    prev_dont_write = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        code_root = os.path.join(work_dir, "code")
        os.makedirs(code_root, mode=0o700, exist_ok=True)
        dst = os.path.join(code_root, "ArchesClimate")
        shutil.copytree(
            src,
            dst,
            symlinks=True,
            ignore=shutil.ignore_patterns(".git", "*.ipynb", "logs", "__pycache__"),
        )
        for walk_root, _, _ in os.walk(dst, followlinks=False):
            if not os.path.islink(walk_root):
                os.chmod(walk_root, 0o700)
        stats_dir = os.path.join(dst, "stats")
        os.makedirs(stats_dir, mode=0o700, exist_ok=True)
        stats_link = os.path.join(stats_dir, "cmip_stats_new_ozone.pt")
        if os.path.lexists(stats_link):
            os.unlink(stats_link)
        os.symlink(stats_file, stats_link)
        sys.path[:0] = [code_root, dst]

        import ArchesClimate

        if not os.path.realpath(ArchesClimate.__file__).startswith(os.path.realpath(dst)):
            raise ExecutionError(
                f"ArchesClimate imported from {ArchesClimate.__file__}, expected the private copy {dst}"
            )
        yield work_dir, dst
    finally:
        sys.path[:] = saved_sys_path
        sys.dont_write_bytecode = prev_dont_write
        shutil.rmtree(work_dir, ignore_errors=True)


# ----------------------------------------------------------------------------- backend interface


def plan_extra(spec: Any, init_mode: str, opts: dict[str, Any]) -> dict[str, Any]:
    """Validate user-supplied source and staged files; return strict JSON stored in plan['backend_extra']."""
    if spec.name not in SUPPORTED:
        raise ConfigError(f"Unsupported arches model: {spec.name}", field="model")
    if not opts.get("smoke"):
        raise ConfigError(
            f"{spec.name}: real-data training via `aimip train new` is not available yet "
            "(upstream multi-GPU DDP and TensorDict memmap/forcings directory layout are not wired). "
            f"Use `aimip train smoke new {spec.name}` to validate training with self-generated data.",
            field="data",
        )
    resources = opts["resources"]
    if int(resources["gpus_per_node"]) != 1 or int(resources["nodes"]) != 1:
        raise ConfigError(f"{spec.name}: training smoke runs on one GPU of one node (--gpus 1).", field="gpus")
    data_root = _resolve_data_root(spec, opts)
    model_dir = os.path.dirname(spec.checkpoint)
    config_yaml = os.path.join(model_dir, "config.yaml")
    if not os.path.isfile(config_yaml):
        raise ConfigError(
            f"{spec.name}: model config not found at {config_yaml}",
            field="model",
            next_command=f"aimip fetch -m {spec.name}",
        )
    stats_file = os.path.join(data_root, "models", "archesclimate-ssp", "stats", "cmip_stats_new_ozone.pt")
    if not os.path.isfile(stats_file):
        raise ConfigError(
            f"{spec.name}: normalization stats not found at {stats_file}",
            field="model",
            next_command=f"aimip fetch -m {spec.name}",
        )
    reference_dir = os.path.join(data_root, "models", "archesclimate-ssp", "reference_data")
    if not os.path.isdir(reference_dir):
        raise ConfigError(
            f"{spec.name}: reference_data directory not found at {reference_dir}",
            field="model",
            next_command=f"aimip fetch -m {spec.name}",
        )
    memmap_dir = os.path.join(data_root, "inputs", "archesclimate-ssp", "memmap_filled_in")
    ref_memmap_dir = os.path.join(memmap_dir, _REF_MEMMAP_NAME)
    is_synthetic = bool(opts.get("smoke")) and ((opts.get("data") or {}).get("train") or {}).get("kind", "synthetic") == "synthetic"
    if is_synthetic and not os.path.isfile(os.path.join(ref_memmap_dir, "meta.json")):
        raise ConfigError(
            f"{spec.name}: reference scenario memmap not found at {ref_memmap_dir} "
            "(needed to derive exact synthetic smoke shapes).",
            field="model",
            next_command=f"aimip fetch -m {spec.name}",
        )
    code_dir, tree_sha, tree_files, is_ovr = _resolve_arches_code_for_plan(data_root)
    return {
        "model": spec.name,
        "module_config": _ARCHES_MODULE_CONFIG,
        "cluster_config": _ARCHES_CLUSTER_CONFIG,
        "init_mode": init_mode,
        "data_root": data_root,
        "model_dir": model_dir,
        "config_yaml": config_yaml,
        "config_sha256": sha256_file(config_yaml),
        "memmap_dir": memmap_dir,
        "ref_memmap_dir": ref_memmap_dir,
        "reference_dir": reference_dir,
        "stats_file": stats_file,
        "code_dir": code_dir,
        "code_tree_sha256": tree_sha,
        "code_tree_files": int(tree_files),
        "code_is_override": bool(is_ovr),
    }


def trainer_argv(plan: dict[str, Any], segment: int) -> tuple[list[str], dict[str, str]]:
    """Return (argv, env_overrides) for one ArchesClimate-SSP training rank."""
    from ..train_exec import _backend_python

    py = _backend_python(plan)
    argv = [py, "-I", "-B", "-m", "aimip.train_backends.arches", "--train", plan["run_dir"], str(int(segment))]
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


def _opt_state_cpu(opt_state: Any) -> Any:
    import torch

    if isinstance(opt_state, list):
        return [_opt_state_cpu(item) for item in opt_state]
    if isinstance(opt_state, tuple):
        return tuple(_opt_state_cpu(item) for item in opt_state)
    if not isinstance(opt_state, dict):
        return opt_state
    out: dict[str, Any] = {"param_groups": opt_state.get("param_groups", []), "state": {}}
    for k, st in (opt_state.get("state") or {}).items():
        if isinstance(st, dict):
            out["state"][k] = {
                sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv)
                for sk, sv in st.items()
            }
        else:
            out["state"][k] = st
    return out


def _lightning_tools(module: Any) -> tuple[Any, Any]:
    mro_mods = " ".join(c.__module__ for c in type(module).__mro__)
    if "pytorch_lightning" in mro_mods:
        import pytorch_lightning as pl
        from pytorch_lightning.plugins.environments import LightningEnvironment
    else:
        import lightning.pytorch as pl
        from lightning.pytorch.plugins.environments import LightningEnvironment
    return pl, LightningEnvironment


# Computed-at-init persistent buffers in ArchesClimate-SSP@06ce82dc that older checkpoints may omit:
# backbones/archesweather_layers.py:244,402; model/forecast.py:624; model/base_climate_module.py:105.
_ARCHES_OK_MISSING_SUFFIXES: tuple[str, ...] = (
    "attn.earth_position_index",
    "attn_mask",
    "_variogram_auto_weight",
    "drop_probs",
)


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


class _IndexedDataset:
    """Deterministic ordered slice over a dataset, forwarding all underlying attributes."""

    def __init__(self, base: Any, indices: list[int]) -> None:
        self._base = base
        self._indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, pos: int) -> Any:
        return self._base[self._indices[int(pos)]]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _epoch_sample_indices(n_items: int, total_needed: int, *, seed: int, epoch: int) -> list[int]:
    """Deterministic per-epoch shuffled sample indices without repeating batches across mid-epoch resume."""
    import torch

    if n_items < 1:
        raise ExecutionError("Cannot build sample indices for an empty dataset.")
    gen = torch.Generator()
    gen.manual_seed(int(seed) * 1_000_003 + int(epoch))
    out: list[int] = []
    while len(out) < int(total_needed):
        out.extend(int(i) for i in torch.randperm(int(n_items), generator=gen).tolist())
    return out[: int(total_needed)]


def _restore_trainer_global_step(trainer: Any, global_step: int) -> None:
    """Restore Lightning's optimizer-step clock before trainer.fit (AC main_hydra.py:494-500)."""
    step = int(global_step)
    if step <= 0:
        return
    try:
        step_progress = (
            trainer.fit_loop.epoch_loop.automatic_optimization.optim_progress.optimizer.step
        )
        step_progress.total.ready = step
        step_progress.total.completed = step
        step_progress.current.ready = step
        step_progress.current.completed = step
    except AttributeError:
        pass


def _verify_and_load_state_dict(
    module: Any,
    raw_sd: dict[str, Any],
    *,
    ok_missing_suffixes: tuple[str, ...] = (),
    ok_unexpected_prefixes: tuple[str, ...] = (),
    strip_orig_mod: bool = True,
    label: str = "checkpoint",
) -> int:
    """Strictly verify and load all parameters and persistent buffers after documented format exceptions."""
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
    param_names = {n for n, _ in module.named_parameters()}
    missing = [k for k in model_sd if k not in cleaned]
    unexpected = [k for k in cleaned if k not in model_sd]

    bad_missing = [
        k for k in missing if k in param_names or not any(k.endswith(suf) for suf in ok_missing_suffixes)
    ]
    bad_unexpected = [
        k for k in unexpected if not any(k.startswith(pref) for pref in ok_unexpected_prefixes)
    ]
    if bad_missing or bad_unexpected:
        raise ExecutionError(
            f"{label}: strict key check failed (missing={bad_missing[:4]}, unexpected={bad_unexpected[:4]})."
        )

    load_sd: dict[str, Any] = {}
    for k, expected_t in model_sd.items():
        if k not in cleaned:
            continue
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

    module.load_state_dict(load_sd, strict=(len(missing) == 0))
    verified = 0
    for k, actual in module.state_dict().items():
        if k not in load_sd:
            continue
        if not torch.equal(actual.detach().cpu(), load_sd[k].detach().cpu()):
            raise ExecutionError(f"{label}: loaded tensor differs from checkpoint for {k!r}.")
        verified += 1
    if verified == 0:
        raise ExecutionError(f"{label}: no checkpoint tensors verified.")
    return verified


def _evaluate_val_loss(module: Any, val_loader: Any, dev: Any, precision: str) -> float:
    """Evaluate real validation loss over *val_loader* without triggering multi-year rollouts."""
    import torch

    was_training = module.training
    orig_log = getattr(module, "log", None)
    orig_log_dict = getattr(module, "log_dict", None)
    amp_enabled = dev.type == "cuda" and ("16" in precision or "bf16" in precision)
    amp_dtype = torch.bfloat16 if "bf16" in precision else torch.float16
    losses: list[float] = []
    try:
        module.to(dev)
        module.eval()
        module.log = lambda *a, **kw: None
        module.log_dict = lambda *a, **kw: None
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                batch_dev = _to_device(batch, dev)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    out = module.training_step(batch_dev, batch_idx)
                loss_obj = out["loss"] if isinstance(out, dict) else out
                if isinstance(loss_obj, torch.Tensor):
                    val = float(loss_obj.detach().mean().cpu())
                elif isinstance(loss_obj, (int, float)):
                    val = float(loss_obj)
                else:
                    raise ExecutionError(
                        f"Validation step produced no numeric loss (got {type(loss_obj).__name__})."
                    )
                if not math.isfinite(val):
                    raise ExecutionError(f"Non-finite validation loss at batch {batch_idx}: {val}")
                losses.append(val)
    finally:
        if orig_log is not None:
            module.log = orig_log
        if orig_log_dict is not None:
            module.log_dict = orig_log_dict
        module.train(was_training)
    if not losses:
        raise ExecutionError("Validation loader yielded zero batches.")
    return float(sum(losses) / len(losses))


def _to_device(obj: Any, device: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if hasattr(obj, "to") and callable(obj.to) and hasattr(obj, "keys"):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_device(v, device) for v in obj)
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    return obj


def _collate_batch(samples: list[Any]) -> Any:
    import numpy as np
    import torch
    from tensordict import TensorDictBase

    first = samples[0]
    if isinstance(first, TensorDictBase):
        return torch.stack(samples, dim=0)
    if isinstance(first, torch.Tensor):
        return torch.stack(samples, dim=0)
    if isinstance(first, dict):
        return {k: _collate_batch([s[k] for s in samples]) for k in first}
    if isinstance(first, (int, float, np.number)):
        return torch.tensor(samples)
    return list(samples)


def _load_cfg_and_dataset(
    extra: dict[str, Any],
    *,
    memmap_path: str,
    work_dir: str,
    domain: str,
    val_filter: list[str] | None = None,
    test_filter: list[str] | None = None,
    skip_pf: bool | None = None,
) -> tuple[Any, Any]:
    import hydra
    from omegaconf import OmegaConf, open_dict

    dotlist = [
        f"dataloader.dataset.path={memmap_path}",
        f"dataloader.dataset.forcings_path={extra['reference_dir']}/",
        f"cluster.data_path={extra['data_root']}/",
        f"cluster.work_path={work_dir}/",
    ]
    if skip_pf is not None:
        dotlist.append(f"dataloader.dataset.skip_pf={'true' if skip_pf else 'false'}")
    cfg = OmegaConf.load(extra["config_yaml"])
    cfg.merge_with_dotlist(dotlist)
    ds_cfg = cfg.dataloader.dataset
    with open_dict(ds_cfg):
        if val_filter is not None:
            ds_cfg["val_filter"] = list(val_filter)
        if test_filter is not None:
            ds_cfg["test_filter"] = list(test_filter)
    sig = inspect.signature(hydra.utils.get_class(ds_cfg._target_).__init__).parameters
    if not any(p.kind == p.VAR_KEYWORD for p in sig.values()):
        dropped = [k for k in list(ds_cfg.keys()) if k != "_target_" and k not in sig]
        with open_dict(ds_cfg):
            for k in dropped:
                ds_cfg.pop(k)
    inst_kwargs: dict[str, Any] = {"domain": domain, "limit_examples": 0}
    if skip_pf is not None and ("skip_pf" in sig or any(p.kind == p.VAR_KEYWORD for p in sig.values())):
        inst_kwargs["skip_pf"] = bool(skip_pf)
    dataset = hydra.utils.instantiate(ds_cfg, **inst_kwargs)
    return cfg, dataset


def write_synthetic(plan: dict[str, Any], out_dir: str) -> dict[str, Any]:
    """Write tier-1 synthetic TensorDict memmaps matching the exact staged ArchesClimate-SSP schema."""
    import numpy as np
    import tensordict
    import torch
    from tensordict import TensorDict, TensorDictBase

    non_tensor_data_cls = getattr(tensordict, "NonTensorData", None)
    non_tensor_stack_cls = getattr(tensordict, "NonTensorStack", None)

    extra = plan["backend_extra"]
    ref_dir = extra["ref_memmap_dir"]
    if not os.path.isfile(os.path.join(ref_dir, "meta.json")):
        raise ConfigError(f"Reference ArchesClimate-SSP memmap not found: {ref_dir}")

    ref_td = TensorDict.load_memmap(ref_dir)
    has_batch_dim = len(ref_td.batch_size) > 0
    if has_batch_dim:
        total_ref = int(ref_td.batch_size[0])
    else:
        # Published ArchesClimate-SSP memmaps are saved with batch_size=[] (0-D);
        # read authoritative time length from `time` or the dataloader's per-leaf time axis.
        total_ref = 0
        if "time" in ref_td.keys():
            t_val = ref_td["time"]
            raw_t = t_val.data if (non_tensor_data_cls is not None and isinstance(t_val, non_tensor_data_cls)) else t_val
            if not isinstance(raw_t, (dict, str, bytes)) and hasattr(raw_t, "__len__"):
                total_ref = int(len(raw_t))
        if total_ref == 0:
            for leaf_name, t_ax in _MEMMAP_TIME_AXIS.items():
                if leaf_name in ref_td.keys():
                    cand = ref_td[leaf_name]
                    if isinstance(cand, torch.Tensor) and cand.ndim > t_ax:
                        total_ref = int(cand.shape[t_ax])
                        break
    if total_ref < 10:
        raise ExecutionError(
            f"Reference memmap {ref_dir} has too few months ({total_ref}; "
            f"batch_size={tuple(ref_td.batch_size)}) for synthetic slicing."
        )

    sch = plan["schedule"]
    bpe = int(sch.get("batches_per_epoch") or 5)
    bsz = int(sch.get("batch_size") or 1)
    horizon = int(sch.get("n_forward_steps") or 2)
    n_train = min(total_ref - 8, max(16, bpe * bsz + horizon + 4))
    n_valid = min(total_ref - n_train, max(8, bsz + horizon + 4))
    if n_train < 6 or n_valid < 4:
        raise ExecutionError(f"Reference memmap {ref_dir} has too few months ({total_ref}) for synthetic slicing.")

    seed = int(sch.get("seed") or 0)
    summary: dict[str, Any] = {"model": plan["model"], "leaves": {}}
    os.makedirs(out_dir, mode=0o755, exist_ok=True)

    def _slice_sequence(obj: Any, start: int, stop: int) -> Any:
        if isinstance(obj, (dict, str, bytes)):
            return obj
        if hasattr(obj, "__len__") and len(obj) == total_ref:
            sliced = obj[start:stop]
            return sliced.copy() if isinstance(sliced, np.ndarray) else sliced
        return obj

    def _leaf_time_axis(leaf_key: str, tensor: Any) -> int | None:
        if has_batch_dim:
            return 0 if (tensor.ndim >= 1 and int(tensor.shape[0]) == total_ref) else None
        if leaf_key in _MEMMAP_TIME_AXIS:
            ax = _MEMMAP_TIME_AXIS[leaf_key]
            if tensor.ndim <= ax or int(tensor.shape[ax]) != total_ref:
                raise ExecutionError(
                    f"ArchesClimate-SSP memmap leaf {leaf_key!r} has shape {tuple(tensor.shape)}, "
                    f"expected length {total_ref} along dataloader time axis {ax}."
                )
            return ax
        matching = [ax for ax, dim in enumerate(tensor.shape) if int(dim) == total_ref]
        return matching[0] if len(matching) == 1 else None

    def _perturb_window(ref_win: Any, t_ax: int, rng: Any) -> Any:
        """Perturb each (variable, level) channel around its own reference slice, preserving exact NaN masks."""
        if not np.issubdtype(ref_win.dtype, np.floating):
            return ref_win.copy()
        win64 = ref_win.astype(np.float64, copy=False)
        reduce_axes = tuple(sorted({t_ax, ref_win.ndim - 2, ref_win.ndim - 1})) if ref_win.ndim >= 3 else (t_ax,)
        finite_mask = np.isfinite(win64)
        count_fin = finite_mask.sum(axis=reduce_axes, keepdims=True)
        safe_cnt = np.maximum(count_fin, 1)
        mean64 = np.where(finite_mask, win64, 0.0).sum(axis=reduce_axes, keepdims=True) / safe_cnt
        diff64 = np.where(finite_mask, win64 - mean64, 0.0)
        var64 = (diff64 * diff64).sum(axis=reduce_axes, keepdims=True) / safe_cnt
        std32 = np.where(count_fin > 1, np.sqrt(np.maximum(var64, 0.0)), 0.0).astype(np.float32)
        std32 = np.where(np.isfinite(std32), std32, 0.0)

        min_fin = np.where(finite_mask, win64, np.inf).min(axis=reduce_axes, keepdims=True)
        nonneg_ch = (count_fin > 0) & (min_fin >= 0.0)

        noise = rng.standard_normal(ref_win.shape, dtype=np.float32)
        syn = ref_win.astype(np.float32, copy=False) + (0.05 * std32 * noise)
        syn = np.where(nonneg_ch, np.maximum(syn, 0.0), syn)
        return np.ascontiguousarray(np.where(finite_mask, syn, ref_win))

    syn_train_mm, syn_valid_mm, syn_test_mm = _resolve_synthetic_memmap_names_all(extra.get("config_yaml"))

    for which, offset, count, mm_name, rng_offset in (
        ("train", 0, n_train, syn_train_mm, 0),
        ("valid", n_train, n_valid, syn_valid_mm, 1),
        ("test", n_train, n_valid, syn_test_mm, 2),
    ):
        split_dir = os.path.join(out_dir, which)
        os.makedirs(split_dir, mode=0o755, exist_ok=True)
        target_dir = os.path.join(split_dir, mm_name)
        stage_dir = tempfile.mkdtemp(prefix=f".syn-{which}-", dir=split_dir)
        rng = np.random.default_rng(seed + rng_offset)
        sub_batch_size = [count, *list(ref_td.batch_size[1:])] if has_batch_dim else []
        try:
            new_entries: dict[str, Any] = {}
            for key in list(ref_td.keys()):
                val = ref_td[key]
                if isinstance(val, torch.Tensor):
                    t_ax = _leaf_time_axis(str(key), val)
                    if t_ax is None:
                        new_entries[key] = val.detach().cpu().clone()
                        continue
                    ref_win = val.narrow(t_ax, offset, count).detach().cpu().numpy()
                    syn = _perturb_window(ref_win, t_ax, rng)
                    syn_t = torch.from_numpy(syn).to(dtype=val.dtype)
                    new_entries[key] = syn_t
                    if which == "train":
                        summary["leaves"][str(key)] = {
                            "shape": list(syn_t.shape),
                            "time_axis": int(t_ax),
                            "dtype": str(syn_t.dtype),
                        }
                elif non_tensor_data_cls is not None and isinstance(val, non_tensor_data_cls):
                    sliced = _slice_sequence(val.data, offset, offset + count)
                    new_entries[key] = non_tensor_data_cls(sliced, batch_size=sub_batch_size)
                elif (non_tensor_stack_cls is not None and isinstance(val, non_tensor_stack_cls)) or isinstance(
                    val, TensorDictBase
                ):
                    if len(val.batch_size) > 0 and int(val.batch_size[0]) == total_ref:
                        new_entries[key] = val[offset : offset + count].clone()
                    else:
                        new_entries[key] = val.clone()
                else:
                    sliced = _slice_sequence(val, offset, offset + count)
                    new_entries[key] = (
                        non_tensor_data_cls(sliced, batch_size=sub_batch_size)
                        if non_tensor_data_cls is not None
                        else sliced
                    )
            sub = TensorDict(new_entries, batch_size=sub_batch_size)
            sub.memmap_(stage_dir)
            if os.path.exists(target_dir):
                shutil.rmtree(target_dir)
            os.replace(stage_dir, target_dir)
        finally:
            if os.path.exists(stage_dir):
                shutil.rmtree(stage_dir, ignore_errors=True)
        summary[f"{which}_steps"] = count
        summary[f"{which}_memmap"] = target_dir

    # Expose one unified directory holding train/val/test memmaps for upstream main_hydra.py:329-331.
    memmaps_dir = os.path.join(out_dir, "memmaps")
    os.makedirs(memmaps_dir, mode=0o755, exist_ok=True)
    seen_links: set[str] = set()
    for which, mm_name in (
        ("train", syn_train_mm),
        ("valid", syn_valid_mm),
        ("test", syn_test_mm),
    ):
        if mm_name in seen_links:
            continue
        seen_links.add(mm_name)
        link_path = os.path.join(memmaps_dir, mm_name)
        if os.path.islink(link_path) or os.path.isfile(link_path):
            os.unlink(link_path)
        elif os.path.isdir(link_path):
            shutil.rmtree(link_path)
        os.symlink(os.path.join("..", which, mm_name), link_path)
    summary["memmap_dir"] = memmaps_dir
    return summary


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
    return {k: _tensor_digest(v) for k, v in sd.items() if isinstance(v, torch.Tensor)}


def _extract_reference_rollout_windows(
    ref_mm_dir: str,
    *,
    steps: int,
    lead_offset: int = 2,
) -> dict[str, tuple[Any, Any]]:
    """Load (input_window, output_window) numpy arrays in (time, ...) order for surface/level/lev."""
    import numpy as np
    import torch
    from tensordict import TensorDict

    if not ref_mm_dir or not os.path.isfile(os.path.join(ref_mm_dir, "meta.json")):
        raise ExecutionError(f"ArchesClimate-SSP reference memmap not found: {ref_mm_dir}")
    ref_td = TensorDict.load_memmap(ref_mm_dir)
    has_batch_dim = len(ref_td.batch_size) > 0
    out: dict[str, tuple[Any, Any]] = {}
    for key in ("surface", "level", "lev"):
        if key not in ref_td.keys():
            raise ExecutionError(f"Reference memmap {ref_mm_dir} missing leaf {key!r}.")
        val = ref_td[key]
        if not isinstance(val, torch.Tensor):
            raise ExecutionError(f"Reference memmap {ref_mm_dir} leaf {key!r} is not a Tensor.")
        t_ax = 0 if has_batch_dim else _MEMMAP_TIME_AXIS[key]
        if val.ndim <= t_ax or int(val.shape[t_ax]) < int(lead_offset) + int(steps):
            raise ExecutionError(
                f"Reference memmap leaf {key!r} has shape {tuple(val.shape)}; "
                f"need at least {int(lead_offset) + int(steps)} months along time axis {t_ax}."
            )
        in_arr = np.moveaxis(val.narrow(t_ax, 0, int(lead_offset)).detach().cpu().numpy(), t_ax, 0)
        out_arr = np.moveaxis(val.narrow(t_ax, int(lead_offset), int(steps)).detach().cpu().numpy(), t_ax, 0)
        out[key] = (in_arr, out_arr)
    return out


def _check_arches_rollout_outputs(
    *,
    surf: Any,
    lvl: Any,
    lev: Any,
    surf_names: list[str],
    level_names: list[str],
    ref_surf_out: Any,
    ref_lvl_out: Any,
    ref_lev_out: Any,
    ref_surf_in: Any | None = None,
    ref_lvl_in: Any | None = None,
    ref_lev_in: Any | None = None,
    untrained_surf: Any | None = None,
    untrained_lvl: Any | None = None,
    untrained_lev: Any | None = None,
    steps: int,
    stats_nan_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Validate ArchesClimate-SSP S4 rollout outputs per leaf against reference masks and untrained baseline.

    - ``surface`` must be finite at every cell (no masked cells allowed).
    - ``lev`` (ocean ``thetao``) must be finite at every reference-valid cell.
    - When an untrained published baseline rollout is supplied, trained non-finite cells must match
      untrained non-finite cells exactly (cell-for-cell) for every leaf and variable. In ``level``,
      NaNs that the published model itself produces outside the reference memmap mask (as the
      below-ground pressure-level mask shifts with the forecast month) are recorded as
      ``published_model_extra_nan_cells`` rather than hidden.
    - Any NaN added or shifted by training, any Inf anywhere, any all-NaN level slice, an empty
      reference mask, or a shape mismatch fails.
    """
    import numpy as np

    surf_arr = np.asarray(surf)
    lvl_arr = np.asarray(lvl)
    lev_arr = np.asarray(lev)
    n_out = int(surf_arr.shape[0]) if surf_arr.ndim >= 1 else 0
    untrained_checked = all(x is not None for x in (untrained_surf, untrained_lvl, untrained_lev))

    def _align_lev_singleton(arr: Any, target_ndim: int, target_shape: tuple[int, ...]) -> Any:
        a = np.asarray(arr)
        if target_ndim == 4 and a.ndim == 5 and a.shape[1] == 1 and a.shape[2:] == target_shape[1:]:
            return a[:, 0]
        return a

    def _check_leaf(
        leaf_name: str,
        pred: Any,
        ref_out_raw: Any,
        ref_in_raw: Any | None,
        untrained_raw: Any | None,
        var_labels: list[str],
        *,
        expected_ndims: tuple[int, ...],
        allow_mask: bool,
        allow_published_extra_nan: bool = False,
        squeeze_var1: bool = False,
    ) -> dict[str, Any]:
        p = np.asarray(pred)
        r_out = _align_lev_singleton(ref_out_raw, p.ndim, p.shape) if squeeze_var1 else np.asarray(ref_out_raw)
        r_in = (
            (_align_lev_singleton(ref_in_raw, p.ndim, p.shape) if squeeze_var1 else np.asarray(ref_in_raw))
            if ref_in_raw is not None
            else None
        )
        u = (
            (_align_lev_singleton(untrained_raw, p.ndim, p.shape) if squeeze_var1 else np.asarray(untrained_raw))
            if untrained_raw is not None
            else None
        )

        def _err_info(msg: str) -> dict[str, Any]:
            info: dict[str, Any] = {
                "variables_checked": 0,
                "non_finite_variables": list(var_labels),
                "all_finite": False,
                "error": msg,
            }
            if stats_nan_counts is not None and leaf_name in stats_nan_counts:
                info["stats_nan_cells"] = int(stats_nan_counts[leaf_name])
            return info

        if p.ndim not in expected_ndims or p.size == 0:
            return _err_info(f"Invalid {leaf_name} prediction shape {tuple(p.shape)}.")
        if int(p.shape[0]) != int(steps):
            return _err_info(f"{leaf_name} returned {int(p.shape[0])} steps, expected {int(steps)}.")
        if r_out.shape != p.shape:
            return _err_info(
                f"{leaf_name} shape mismatch between prediction {tuple(p.shape)} and reference {tuple(r_out.shape)}."
            )
        if r_in is not None and (r_in.ndim != p.ndim or r_in.shape[0] <= 0 or r_in.shape[1:] != p.shape[1:]):
            return _err_info(
                f"{leaf_name} input reference shape {tuple(r_in.shape)} does not match prediction {tuple(p.shape)}."
            )
        if u is not None and u.shape != p.shape:
            return _err_info(
                f"{leaf_name} untrained baseline shape {tuple(u.shape)} does not match prediction {tuple(p.shape)}."
            )

        # Normalize to (steps, n_var, ...) so variable checks are uniform across surface/level/lev.
        if squeeze_var1 and p.ndim == 4:
            p_v = p[:, None]
            r_out_v = r_out[:, None]
            r_in_v = r_in[:, None] if r_in is not None else None
            u_v = u[:, None] if u is not None else None
        else:
            p_v, r_out_v, r_in_v, u_v = p, r_out, r_in, u

        if not var_labels or int(p_v.shape[1]) != len(var_labels):
            return _err_info(
                f"{leaf_name} variable count {int(p_v.shape[1])} does not match expected {len(var_labels)}."
            )

        if bool(np.isinf(r_out_v).any()) or (r_in_v is not None and bool(np.isinf(r_in_v).any())):
            return _err_info(f"Reference {leaf_name} memmap contains Inf values.")

        ref_out_valid_v = np.isfinite(r_out_v)
        if r_in_v is not None:
            ref_in_valid_v = np.isfinite(r_in_v).all(axis=0, keepdims=True)
            valid_mask_v = ref_out_valid_v & ref_in_valid_v
        else:
            valid_mask_v = ref_out_valid_v

        leaf_error: str | None = None
        if not allow_mask and not bool(valid_mask_v.all()):
            leaf_error = f"{leaf_name} reference mask contains {int((~valid_mask_v).sum())} non-finite cell(s)."

        bad: list[str] = []
        empty_mask_vars: list[str] = []
        no_usable_vars: list[str] = []
        for idx, label in enumerate(var_labels):
            pv = p_v[:, idx]
            mv = valid_mask_v[:, idx]
            mask_non_empty = bool(mv.any()) and bool(mv.any(axis=(-2, -1)).all())
            if not mask_non_empty:
                empty_mask_vars.append(label)
                bad.append(label)
                continue
            p_inf = bool(np.isinf(pv).any())
            p_fin_v = np.isfinite(pv)
            if u_v is not None:
                uv = u_v[:, idx]
                u_inf = bool(np.isinf(uv).any())
                u_fin_v = np.isfinite(uv)
                usable_v = mv & u_fin_v
                usable_non_empty = bool(usable_v.any()) and bool(usable_v.any(axis=(-2, -1)).all())
                if not usable_non_empty:
                    no_usable_vars.append(label)
                    bad.append(label)
                    continue
                exact_non_finite_match = bool(np.array_equal(~p_fin_v, ~u_fin_v))
                if allow_published_extra_nan:
                    var_ok = (not p_inf) and (not u_inf) and exact_non_finite_match
                else:
                    p_valid_ok = bool(p_fin_v[mv].all()) if allow_mask else bool(p_fin_v.all())
                    u_valid_ok = bool(u_fin_v[mv].all()) if allow_mask else bool(u_fin_v.all())
                    var_ok = (
                        (not p_inf)
                        and (not u_inf)
                        and exact_non_finite_match
                        and p_valid_ok
                        and u_valid_ok
                    )
            else:
                usable_v = mv & p_fin_v
                usable_non_empty = bool(usable_v.any()) and bool(usable_v.any(axis=(-2, -1)).all())
                if not usable_non_empty:
                    no_usable_vars.append(label)
                    bad.append(label)
                    continue
                p_valid_ok = bool(p_fin_v[mv].all()) if allow_mask else bool(p_fin_v.all())
                var_ok = (not p_inf) and p_valid_ok
            if not var_ok:
                bad.append(label)

        if empty_mask_vars and leaf_error is None:
            leaf_error = f"Empty reference mask for {', '.join(empty_mask_vars)}."
        elif no_usable_vars and leaf_error is None:
            leaf_error = (
                f"No usable reference-valid and finite cells per lead/level for {', '.join(no_usable_vars)}."
            )

        p_fin = np.isfinite(p_v)
        info = {
            "variables_checked": len(var_labels),
            "non_finite_variables": bad,
            "all_finite": len(var_labels) > 0 and not bad and leaf_error is None,
            "total_cells": int(p_v.size),
            "valid_cells": int(valid_mask_v.sum()),
            "masked_cells": int((~valid_mask_v).sum()),
            "usable_valid_cells": int((valid_mask_v & p_fin).sum()),
            "ref_output_nan_cells": int((~ref_out_valid_v).sum()),
            "ref_input_nan_cells": int((~np.isfinite(r_in_v)).sum()) if r_in_v is not None else 0,
            "trained_nan_cells": int(np.isnan(p_v).sum()),
            "trained_inf_cells": int(np.isinf(p_v).sum()),
            "trained_non_finite_on_valid": int((~p_fin & valid_mask_v).sum()),
        }
        if stats_nan_counts is not None and leaf_name in stats_nan_counts:
            info["stats_nan_cells"] = int(stats_nan_counts[leaf_name])
        if u_v is not None:
            u_nan = np.isnan(u_v)
            t_nan = np.isnan(p_v)
            u_fin = np.isfinite(u_v)
            u_bad_valid = int((~u_fin & valid_mask_v).sum())
            t_bad_where_u_fin = int((~p_fin & u_fin).sum())
            u_bad_where_t_fin = int((~u_fin & p_fin).sum())
            extra_pub_nans = int((u_nan & valid_mask_v).sum())
            info["usable_valid_cells"] = int((valid_mask_v & u_fin & p_fin).sum())
            info.update(
                {
                    "published_model_extra_nan_cells": extra_pub_nans,
                    "untrained_nan_cells": int(u_nan.sum()),
                    "untrained_inf_cells": int(np.isinf(u_v).sum()),
                    "untrained_non_finite_on_valid": u_bad_valid,
                    "trained_nan_where_untrained_finite": t_bad_where_u_fin,
                    "untrained_nan_where_trained_finite": u_bad_where_t_fin,
                    "untrained_matches_trained_nan_mask": bool(np.array_equal(t_nan, u_nan)),
                    "untrained_nan_subset_of_ref_mask": u_bad_valid == 0,
                }
            )
            if not allow_published_extra_nan and u_bad_valid > 0 and leaf_error is None:
                leaf_error = (
                    f"Untrained published checkpoint produced {u_bad_valid} non-finite value(s) on valid {leaf_name} cells."
                )
            elif (t_bad_where_u_fin > 0 or u_bad_where_t_fin > 0) and leaf_error is None:
                leaf_error = (
                    f"Trained non-finite mask differs from untrained published baseline in {leaf_name} "
                    f"(added={t_bad_where_u_fin}, removed={u_bad_where_t_fin})."
                )
        if leaf_error is not None:
            info["error"] = leaf_error
            info["all_finite"] = False
        return info

    surf_info = _check_leaf(
        "surface",
        surf_arr,
        ref_surf_out,
        ref_surf_in,
        untrained_surf,
        [f"surface:{n}" for n in surf_names],
        expected_ndims=(4,),
        allow_mask=False,
        allow_published_extra_nan=False,
    )
    lvl_info = _check_leaf(
        "level",
        lvl_arr,
        ref_lvl_out,
        ref_lvl_in,
        untrained_lvl,
        [f"level:{n}" for n in level_names],
        expected_ndims=(5,),
        allow_mask=True,
        allow_published_extra_nan=True,
    )
    lev_info = _check_leaf(
        "lev",
        lev_arr,
        ref_lev_out,
        ref_lev_in,
        untrained_lev,
        ["ocean:thetao"],
        expected_ndims=(4, 5),
        allow_mask=True,
        allow_published_extra_nan=False,
        squeeze_var1=True,
    )

    leaves = {"surface": surf_info, "level": lvl_info, "lev": lev_info}
    bad = [v for info in leaves.values() for v in info["non_finite_variables"]]
    variables_checked = sum(int(info["variables_checked"]) for info in leaves.values())
    errors = [f"{k}: {info['error']}" for k, info in leaves.items() if info.get("error")]
    all_finite = variables_checked > 0 and not bad and not errors and all(info["all_finite"] for info in leaves.values())
    result: dict[str, Any] = {
        "ok": bool(all_finite and n_out == int(steps)),
        "steps": n_out,
        "all_finite": all_finite,
        "variables_checked": variables_checked,
        "non_finite_variables": bad,
        "leaves": leaves,
        "untrained_baseline_checked": untrained_checked,
    }
    if "published_model_extra_nan_cells" in lvl_info:
        result["published_model_extra_nan_cells"] = int(lvl_info["published_model_extra_nan_cells"])
    if errors:
        result["error"] = "; ".join(errors)
    return result


def smoke_forecast(plan: dict[str, Any], ckpt_path: str, steps: int) -> dict[str, Any]:
    """Run *steps* autoregressive months through ArchesClimate-SSP using trained weights and synchronous I/O."""
    import hydra
    import numpy as np
    import torch

    extra = plan["backend_extra"]
    executed_sha = sha256_file(ckpt_path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = int(plan["schedule"]["seed"])

    with _staged_arches_code(extra) as (work_dir, _dst):
        from ArchesClimate.analysis.compare_runs import load_run_all_vars, load_run_lev, load_run_level_all

        use_real_memmap = os.path.isfile(os.path.join(extra["ref_memmap_dir"], "meta.json"))
        memmap_path = extra["memmap_dir"] if use_real_memmap else plan["data"]["valid"]["path"]
        cfg, dataset = _load_cfg_and_dataset(
            extra,
            memmap_path=memmap_path,
            work_dir=work_dir,
            domain="val",
            val_filter=[_REF_SCENARIO],
            test_filter=[],
            skip_pf=True,
        )
        if len(dataset) < steps:
            raise ExecutionError(f"Forecast dataset has {len(dataset)} months, fewer than requested {steps}.")

        ref_mm_dir = ""
        ds_files = list(getattr(dataset, "files", None) or [])
        if ds_files:
            cand = str(ds_files[0])
            if not os.path.isabs(cand):
                cand = os.path.join(memmap_path, cand)
            if os.path.isfile(os.path.join(cand, "meta.json")):
                ref_mm_dir = cand
        if not ref_mm_dir and use_real_memmap:
            ref_mm_dir = extra["ref_memmap_dir"]
        ref_windows = _extract_reference_rollout_windows(ref_mm_dir, steps=int(steps), lead_offset=2)

        stats_nan_counts: dict[str, int] = {}
        for leaf_key in ("surface", "level", "lev"):
            cnt = 0
            for stat_map in (getattr(dataset, "data_mean", None), getattr(dataset, "data_std", None)):
                if stat_map is not None and leaf_key in stat_map:
                    t_stat = stat_map[leaf_key]
                    arr_stat = t_stat.detach().cpu().numpy() if hasattr(t_stat, "detach") else np.asarray(t_stat)
                    cnt += int((~np.isfinite(arr_stat)).sum())
            stats_nan_counts[leaf_key] = cnt

        def _run_rollout(load_fn: Any, out_subdir: str) -> tuple[Any, Any, Any]:
            mod = hydra.utils.instantiate(cfg.module.module, cfg.module)
            load_fn(mod)
            mod = mod.to(dev).eval()
            torch.manual_seed(seed)
            if dev == "cuda":
                torch.cuda.manual_seed_all(seed)
            chunks = os.path.join(work_dir, out_subdir)
            os.makedirs(chunks, exist_ok=True)
            try:
                with torch.inference_mode():
                    mod.generate_rollouts(
                        cfg=cfg,
                        batch_index=0,
                        test_dataset=dataset,
                        target_name="val",
                        out_dir=chunks,
                        start_member=0,
                        end_member=1,
                        flat_forcings=False,
                        num_rollout_steps=int(steps),
                        num_perturbations_per_member=1,
                        debug=False,
                        seed_index=0,
                        save_all_vars=True,
                    )
                if dev == "cuda":
                    torch.cuda.synchronize()
                s_arr = load_run_all_vars(
                    chunks, dataset.data_mean["surface"].squeeze(-3), dataset.data_std["surface"].squeeze(-3)
                )[0].numpy()
                l_arr = load_run_level_all(chunks, dataset.data_mean["level"], dataset.data_std["level"])[0].numpy()
                o_arr = load_run_lev(
                    chunks, dataset.data_mean["lev"].squeeze(0), dataset.data_std["lev"].squeeze(0)
                )[0].numpy()
                return s_arr, l_arr, o_arr
            finally:
                del mod
                if dev == "cuda":
                    torch.cuda.empty_cache()

        def _load_trained(mod: Any) -> None:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ck.get("state_dict") if isinstance(ck, dict) else None
            if not isinstance(sd, dict):
                raise ExecutionError(f"Trained checkpoint {ckpt_path} has no state_dict.")
            mod.load_state_dict(sd, strict=True)

        surf, lvl, lev = _run_rollout(_load_trained, "rollout_trained")

        untrained_surf = untrained_lvl = untrained_lev = None
        init_cfg = plan.get("init") or {}
        init_ckpt = init_cfg.get("checkpoint_path") if init_cfg.get("mode") == "checkpoint" else None
        if init_ckpt:
            if not os.path.isfile(init_ckpt):
                raise ExecutionError(f"Initial published checkpoint not found for S4 baseline check: {init_ckpt}")

            def _load_untrained(mod: Any) -> None:
                if hasattr(mod, "init_from_ckpt"):
                    mod.init_from_ckpt(init_ckpt, ckpt_fname=None, missing_warning=False, use_ema=False)
                else:
                    raw_ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
                    ref_sd = raw_ck.get("state_dict", raw_ck) if isinstance(raw_ck, dict) else {}
                    mod.load_state_dict(ref_sd, strict=False)

            untrained_surf, untrained_lvl, untrained_lev = _run_rollout(_load_untrained, "rollout_untrained")

        surf_names = [str(v) for v in cfg.module.surface_variables]
        level_names = [str(v) for v in cfg.module.level_variables]
        result = _check_arches_rollout_outputs(
            surf=surf,
            lvl=lvl,
            lev=lev,
            surf_names=surf_names,
            level_names=level_names,
            ref_surf_in=ref_windows["surface"][0],
            ref_surf_out=ref_windows["surface"][1],
            ref_lvl_in=ref_windows["level"][0],
            ref_lvl_out=ref_windows["level"][1],
            ref_lev_in=ref_windows["lev"][0],
            ref_lev_out=ref_windows["lev"][1],
            untrained_surf=untrained_surf,
            untrained_lvl=untrained_lvl,
            untrained_lev=untrained_lev,
            steps=int(steps),
            stats_nan_counts=stats_nan_counts,
        )
        result["executed_checkpoint_sha256"] = executed_sha
        result["reference_memmap"] = os.path.basename(ref_mm_dir)
        return result


# ----------------------------------------------------------------------------- native main_hydra helpers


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


def _build_hydra_child_env(base_env: Any) -> dict[str, str]:
    """Build sanitized environment for `ArchesClimate-SSP` `main_hydra.py` child processes."""
    env = dict(base_env)
    env.update(_ENV_OVERRIDES)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HYDRA_FULL_ERROR"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def build_hydra_overrides(
    plan: dict[str, Any],
    *,
    memmap_dir: str,
    exp_dir: str,
    start_step: int,
    target_step: int,
    total_steps: int,
    warmstart_ckpt: str | None = None,
    run_name: str | None = None,
) -> list[str]:
    """Build leaf Hydra overrides for `ArchesClimate-SSP@06ce82dc` `main_hydra.py`.

    Emits ONLY documented leaf user keys plus explicitly audited `(s)` smoke/multi-segment
    overrides (`compile=False`, `warmstart_strict=False`, and `module.module.num_training_steps`
    only when `total_steps != target_step`). Never overrides precision, optimizer, LR, betas,
    weight decay, warmup, EMA, gradient clip, or pushforward settings.
    """
    extra = plan["backend_extra"]
    sch = plan["schedule"]
    res = plan["resources"]
    module_name = str(extra.get("module_config") or _ARCHES_MODULE_CONFIG)
    cluster_name = str(extra.get("cluster_config") or _ARCHES_CLUSTER_CONFIG)
    name = run_name or os.path.basename(str(plan["run_dir"]).rstrip("/")) or "archesclimate"
    # Upstream main_hydra.py:349 hardcodes prefetch_factor=6, which PyTorch rejects when num_workers=0.
    cpus = max(1, int(sch.get("num_data_workers") or 0))
    overrides: list[str] = [
        f"module={module_name}",
        f"cluster={cluster_name}",
        f"cluster.data_root={extra['data_root']}",
        f"exp_dir={exp_dir}",
        f"model_dir={exp_dir}",
        f"name={name}",
        f"module.module.name={name}",
        f"seed={int(sch['seed'])}",
        f"cluster.batch_size={int(sch['batch_size'])}",
        f"cluster.cpus={cpus}",
        f"cluster.gpus={int(res['gpus_per_node'])}",
        f"+cluster.launcher.nodes={int(res['nodes'])}",
        f"max_steps={int(target_step)}",
        f"dataloader.dataset.path={memmap_dir}",
        f"dataloader.dataset.forcings_path={extra['reference_dir'].rstrip('/')}/",
        "limit_val_batches=0" if plan.get("smoke") else "limit_val_batches=1",
        "log=False",
    ]
    if int(sch.get("epochs") or 0) > 30:
        overrides.append(f"max_epochs={int(sch['epochs'])}")
    if plan.get("smoke"):
        overrides.append("compile=False")
    if int(total_steps) != int(target_step):
        overrides.append(f"module.module.num_training_steps={int(total_steps)}")
    if warmstart_ckpt and int(start_step) == 0:
        overrides.append(f"warmstart_ckpt_path={warmstart_ckpt}")
        overrides.append("warmstart_strict=False")
    return overrides


def _find_latest_lightning_ckpt(exp_dir: str) -> str | None:
    """Return the latest Lightning `.ckpt` in `<exp_dir>/checkpoints/` (highest step, then mtime)."""
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return None
    candidates: list[tuple[int, float, str]] = []
    for fname in os.listdir(ckpt_dir):
        if not fname.endswith(".ckpt") or fname == "aimip-best.ckpt":
            continue
        full = os.path.join(ckpt_dir, fname)
        if not os.path.isfile(full):
            continue
        m = _LIGHTNING_STEP_RE.search(fname)
        step = int(m.group(1)) if m else -1
        candidates.append((step, os.path.getmtime(full), full))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[-1][2]


def _read_lightning_global_step(ckpt_path: str) -> int:
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ExecutionError(f"Malformed Lightning checkpoint: {ckpt_path}")
    return int(ck.get("global_step", 0))


def _resolve_shared_memmap_dir(plan: dict[str, Any], train_root: str, state_root: str) -> str:
    """Return a single directory containing train/val/test memmaps for `main_hydra.py:329-331`."""
    smoke_meta_path = os.path.join(state_root, "smoke-data.json")
    if os.path.isfile(smoke_meta_path):
        with open(smoke_meta_path, encoding="utf-8") as fh:
            smoke_meta = json.load(fh)
        mm_dir = smoke_meta.get("memmap_dir")
        if isinstance(mm_dir, str) and os.path.isdir(mm_dir):
            return mm_dir

    train_path = str(((plan.get("data") or {}).get("train") or {}).get("path") or "")
    valid_path = str(((plan.get("data") or {}).get("valid") or {}).get("path") or "")
    extra = plan["backend_extra"]
    syn_train_mm, syn_valid_mm, syn_test_mm = _resolve_synthetic_memmap_names_all(extra.get("config_yaml"))

    combined = os.path.join(train_root, "memmaps")
    os.makedirs(combined, mode=0o755, exist_ok=True)

    def _link_split(src_dir: str, fallback_name: str) -> str | None:
        if not src_dir or not os.path.isdir(src_dir):
            return None
        entries = sorted(e for e in os.listdir(src_dir) if e.endswith(".memmap"))
        if not entries:
            return None
        linked: str | None = None
        for entry in entries:
            src_item = os.path.realpath(os.path.join(src_dir, entry))
            dst_item = os.path.join(combined, entry)
            if os.path.islink(dst_item) or os.path.isfile(dst_item):
                os.unlink(dst_item)
            elif os.path.isdir(dst_item):
                shutil.rmtree(dst_item)
            os.symlink(src_item, dst_item)
            if linked is None:
                linked = src_item
        return linked

    _link_split(train_path, syn_train_mm)
    val_linked = _link_split(valid_path, syn_valid_mm)
    test_dst = os.path.join(combined, syn_test_mm)
    if not os.path.exists(test_dst):
        test_parent = os.path.join(os.path.dirname(train_path.rstrip("/")), "test") if train_path else ""
        if test_parent and os.path.isdir(os.path.join(test_parent, syn_test_mm)):
            os.symlink(os.path.realpath(os.path.join(test_parent, syn_test_mm)), test_dst)
        elif val_linked is not None:
            os.symlink(val_linked, test_dst)
    return combined


def _resolve_arches_cfg_in_place(cfg: Any, calculate_length_fn: Any = None) -> Any:
    """Resolve all root-referenced OmegaConf interpolations (`${name}`, `${max_steps}`, ...) in place.

    Unlike `geoarches.main_hydra`, `ArchesClimate-SSP@06ce82dc/main_hydra.py` never calls
    `OmegaConf.resolve(cfg)` before `instantiate(cfg.module.module, cfg.module)` (line 357),
    leaving `cfg.module.module.name = "${name}"` (configs/module/archesclimate-ssp-deterministic.yaml:27)
    unresolved on `pl_module.cfg`. Resolving against the root `cfg` here eliminates detached-subconfig
    `InterpolationKeyError` without altering any hyperparameter and clears any temporary
    `calculate_length` resolver so `main_hydra.py:211` still registers it cleanly.
    """
    from omegaconf import OmegaConf

    added_resolver = False
    if calculate_length_fn is not None and not OmegaConf.has_resolver("calculate_length"):
        OmegaConf.register_new_resolver("calculate_length", calculate_length_fn)
        added_resolver = True
    try:
        OmegaConf.resolve(cfg)
    finally:
        if added_resolver and OmegaConf.has_resolver("calculate_length"):
            OmegaConf.clear_resolver("calculate_length")
    return cfg


def _stage_warmstart_checkpoint(plan: dict[str, Any], stage_root: str) -> tuple[str, dict[str, Any]]:
    """Strictly verify the published checkpoint against `archesclimate-ssp-deterministic` and stage a clean warmstart."""
    import hydra
    import torch

    extra = plan["backend_extra"]
    init_ckpt = str(plan["init"]["checkpoint_path"])
    if not os.path.isfile(init_ckpt):
        raise ExecutionError(f"ArchesClimate-SSP initial checkpoint not found: {init_ckpt}")

    module_name = str(extra.get("module_config") or _ARCHES_MODULE_CONFIG)
    cluster_name = str(extra.get("cluster_config") or _ARCHES_CLUSTER_CONFIG)

    with _staged_arches_code(extra) as (_work_dir, dst):
        import main_hydra as am

        with hydra.initialize_config_dir(version_base=None, config_dir=os.path.join(dst, "configs")):
            cfg = hydra.compose(
                config_name="config",
                overrides=[
                    f"module={module_name}",
                    f"cluster={cluster_name}",
                    f"cluster.data_root={extra['data_root']}",
                ],
            )
        _resolve_arches_cfg_in_place(cfg, getattr(am, "calculate_length", None))
        pl_module = hydra.utils.instantiate(cfg.module.module, cfg.module)
        raw_ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        ref_sd = raw_ckpt.get("state_dict", raw_ckpt) if isinstance(raw_ckpt, dict) else {}
        if not isinstance(ref_sd, dict) or not ref_sd:
            raise ExecutionError(f"ArchesClimate-SSP checkpoint has no state_dict: {init_ckpt}")
        norm_ref_keys = {str(k).replace("_orig_mod.", "") for k in ref_sd}
        copied_buffers = sorted(
            k
            for k in pl_module.state_dict()
            if k not in norm_ref_keys and any(k.endswith(suf) for suf in _ARCHES_OK_MISSING_SUFFIXES)
        )
        base_checked = _verify_and_load_state_dict(
            pl_module,
            ref_sd,
            ok_missing_suffixes=_ARCHES_OK_MISSING_SUFFIXES,
            strip_orig_mod=True,
            label="ArchesClimate-SSP checkpoint",
        )
        source_global_step = int(raw_ckpt.get("global_step", 0)) if isinstance(raw_ckpt, dict) else 0
        # Save ONLY plain tensors and primitive Python values so main_hydra.py:376's
        # `torch.load(..., map_location="cpu")` succeeds under PyTorch 2.6+ default weights_only=True.
        clean_payload: dict[str, Any] = {
            "state_dict": {k: v.detach().cpu().clone() for k, v in pl_module.state_dict().items()},
            "global_step": 0,
            "epoch": 0,
            "source_global_step": int(source_global_step),
            "source_checkpoint_sha256": sha256_file(init_ckpt),
        }

    os.makedirs(stage_root, mode=0o755, exist_ok=True)
    warmstart_path = os.path.join(stage_root, "warmstart.ckpt")
    _atomic_torch_save(clean_payload, warmstart_path)
    receipt = {
        "source_checkpoint": init_ckpt,
        "source_checkpoint_sha256": clean_payload["source_checkpoint_sha256"],
        "source_global_step": int(source_global_step),
        "staged_checkpoint": warmstart_path,
        "staged_checkpoint_sha256": sha256_file(warmstart_path),
        "base_parameters_checked": int(base_checked),
        "copied_computed_buffers": copied_buffers,
        "module_config": module_name,
    }
    return warmstart_path, receipt


def _build_arches_payload(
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
        trainable_keys = sorted(k for k, v in sd.items() if isinstance(v, torch.Tensor))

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
    """Mirror native Lightning `.ckpt` into `ckpt.tar` and sync `best_ckpt.tar` to the best validation step (or latest if unvalidated)."""
    from . import decide_best_checkpoint_write

    payload, global_step = _build_arches_payload(plan, lightning_ckpt_path, state_root)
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
            else _build_arches_payload(
                plan, best_src, state_root, val_metric=best_val, best_val_metric=best_val
            )[0]
        )
        _atomic_torch_save(best_payload, best_path)
    return global_step


# ----------------------------------------------------------------------------- child runner (--run-hydra)


def _run_hydra_child(run_dir: str, segment: int, hydra_overrides: list[str]) -> int:
    """Invoke `ArchesClimate-SSP@06ce82dc/main_hydra.py` untouched with one strictly read-only observer callback."""
    os.environ["HYDRA_FULL_ERROR"] = "1"
    if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
        from ..train_parity import enable_torch_determinism

        enable_torch_determinism(
            seed=int(os.environ.get("AIMIP_PARITY_SEED", "0")),
            warn_only=(os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1"),
        )
    import hydra
    import torch
    from omegaconf import OmegaConf

    plan = load_plan(run_dir)
    extra = plan["backend_extra"]
    train_root = os.path.join(run_dir, EXPERIMENT_SUBDIR)
    exp_dir = os.path.join(train_root, "exp")
    log_path = os.path.join(train_root, "out.log")
    state_root = os.path.join(run_dir, "train-state")
    receipt_path = os.path.join(state_root, "arches-init-receipt.json")
    init_receipt: dict[str, Any] = {}
    if os.path.isfile(receipt_path):
        with open(receipt_path, encoding="utf-8") as fh:
            init_receipt = json.load(fh)

    os.makedirs(train_root, mode=0o755, exist_ok=True)
    os.makedirs(state_root, mode=0o755, exist_ok=True)

    with _staged_arches_code(extra) as (_work_dir, dst):
        import main_hydra as am

        expected_main = os.path.realpath(os.path.join(dst, "main_hydra.py"))
        actual_main = os.path.realpath(str(getattr(am, "__file__", "")))
        if actual_main != expected_main:
            raise ExecutionError(
                f"main_hydra imported from {actual_main}, expected private ArchesClimate copy {expected_main}"
            )

        captured_cfg: list[Any] = [None]
        orig_trainer_cls = am.L.Trainer
        gpus_per_node = int(plan["resources"]["gpus_per_node"])
        base_checked = int(init_receipt.get("base_parameters_checked", 0))

        class _AimipObserverCallback(am.L.Callback):
            """Read-only observer: full-precision loss log, smoke-initial/config.yaml, and end-of-segment ckpt."""

            def __init__(self) -> None:
                self._log_fh: Any = None
                self._last_logged_step: int = -1

            def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
                if not getattr(trainer, "is_global_zero", True):
                    return
                # Write exp_dir/config.yaml when log=False so Segment 2+ native resume (main_hydra.py:227) succeeds.
                cfg_yaml_path = os.path.join(exp_dir, "config.yaml")
                if not os.path.isfile(cfg_yaml_path) and captured_cfg[0] is not None:
                    os.makedirs(exp_dir, mode=0o755, exist_ok=True)
                    _write_text_atomic(cfg_yaml_path, OmegaConf.to_yaml(captured_cfg[0], resolve=True))
                    init_receipt["wrote_exp_config_yaml"] = True
                    _write_json_atomic(receipt_path, init_receipt)

                smoke_init_path = os.path.join(state_root, "smoke-initial.json")
                if plan["smoke"] and int(trainer.global_step) == 0 and not os.path.isfile(smoke_init_path):
                    from ..train_parity import read_torch_determinism_flags

                    trainable = {
                        name: _tensor_digest(param)
                        for name, param in pl_module.named_parameters()
                        if param.requires_grad
                    }
                    _write_json_atomic(
                        smoke_init_path,
                        {
                            "trainable": trainable,
                            "frozen": {},
                            "determinism_flags": read_torch_determinism_flags(),
                            "base_parameters_checked": base_checked,
                            "copied_computed_buffers": init_receipt.get("copied_computed_buffers", []),
                            "wrote_exp_config_yaml": bool(init_receipt.get("wrote_exp_config_yaml", False)),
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
                for mk in ("val_rollout_skill", "val_loss", "val/loss"):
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
                cur_step = int(trainer.global_step)
                if cur_step > 0:
                    ckpt_dir = os.path.join(exp_dir, "checkpoints")
                    os.makedirs(ckpt_dir, mode=0o755, exist_ok=True)
                    target = os.path.join(ckpt_dir, f"step-{cur_step:06d}.ckpt")
                    if not os.path.isfile(target):
                        trainer.save_checkpoint(target)
                    if getattr(self, "_last_val_step", -1) != cur_step:
                        vdl = getattr(trainer, "val_dataloaders", None)
                        vds = getattr(vdl, "dataset", None) if vdl is not None else None
                        if vds is not None and len(vds) > 0:
                            cpu_rng = torch.get_rng_state()
                            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                            was_training = pl_module.training
                            try:
                                torch.manual_seed(int(plan["schedule"]["seed"]) + 9001)
                                pl_module.eval()
                                with torch.no_grad():
                                    vbatch = _to_device(_collate_batch([vds[0]]), pl_module.device)
                                    use_cond = torch.ones((vbatch["state"].shape[0],), dtype=torch.bool, device=pl_module.device)
                                    if getattr(pl_module, "use_energy_score", False) and int(getattr(pl_module, "n_energy_score_members", 1)) > 1:
                                        preds = [pl_module.forward(vbatch, use_condition=use_cond) for _ in range(int(pl_module.n_energy_score_members))]
                                    else:
                                        preds = pl_module.forward(vbatch, use_condition=use_cond)
                                    vloss = float(pl_module.loss(preds, vbatch["next_state"]).detach().mean().cpu().item())
                                if math.isfinite(vloss):
                                    from . import (
                                        is_better_validation_metric,
                                        record_validation_metric,
                                        save_lightning_best_snapshot,
                                    )

                                    best_native = os.path.join(state_root, "aimip-best.ckpt")
                                    if is_better_validation_metric(state_root, vloss):
                                        save_lightning_best_snapshot(trainer, pl_module, best_native)
                                    record_validation_metric(
                                        state_root, step=cur_step, value=vloss, metric_name="val_loss", ckpt_path=best_native
                                    )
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

        def _observed_trainer(*args: Any, **kwargs: Any) -> Any:
            cbs = list(kwargs.get("callbacks") or [])
            cbs.append(_AimipObserverCallback())
            kwargs["callbacks"] = cbs
            if torch.cuda.is_available() and gpus_per_node >= 1:
                kwargs["devices"] = gpus_per_node
            else:
                kwargs["devices"] = 1
            return orig_trainer_cls(*args, **kwargs)

        raw_main = getattr(am.main, "__wrapped__", None)

        def _invoke_main() -> Any:
            if callable(raw_main):
                @hydra.main(version_base=None, config_path=os.path.join(dst, "configs"), config_name="config")
                def _wrapped_main(cfg: Any, cli_overrides: Any = None) -> Any:
                    _resolve_arches_cfg_in_place(cfg, getattr(am, "calculate_length", None))
                    captured_cfg[0] = cfg
                    return raw_main(cfg, cli_overrides=cli_overrides)

                return _wrapped_main()
            return am.main()

        saved_argv = list(sys.argv)
        am.L.Trainer = _observed_trainer
        try:
            sys.argv = ["main_hydra.py", *hydra_overrides]
            _invoke_main()
        finally:
            sys.argv = saved_argv
            am.L.Trainer = orig_trainer_cls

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
    stage_root = os.path.join(train_root, "warmstart")
    state_root = os.path.join(run_dir, "train-state")
    for p in (train_root, ckpt_root, state_root):
        os.makedirs(p, mode=0o755, exist_ok=True)
    ckpt_path = os.path.join(ckpt_root, "ckpt.tar")
    best_path = os.path.join(ckpt_root, "best_ckpt.tar")
    receipt_path = os.path.join(state_root, "arches-init-receipt.json")

    _verify_arches_code_in_job(extra)
    memmap_dir = _resolve_shared_memmap_dir(plan, train_root, state_root)

    latest_existing = _find_latest_lightning_ckpt(exp_dir)
    start_step = _read_lightning_global_step(latest_existing) if latest_existing else 0

    max_epochs = int(sch["epochs"])
    segment_epochs = int(sch["segment_epochs"])
    if sch.get("batches_per_epoch"):
        bpe = int(sch["batches_per_epoch"])
        total_steps = max(1, max_epochs * bpe)
        segment_steps = max(1, segment_epochs * bpe)
    else:
        total_steps = max(1, int(sch.get("max_steps") or 22000))
        segment_steps = max(1, math.ceil(total_steps * segment_epochs / max(1, max_epochs)))
    target_step = min(total_steps, start_step + segment_steps)

    if start_step >= total_steps and latest_existing:
        _mirror_lightning_ckpt(plan, latest_existing, ckpt_path=ckpt_path, best_path=best_path, state_root=state_root)
        return 0

    warmstart_ckpt: str | None = None
    if latest_existing is None:
        if plan["init"]["mode"] == "checkpoint":
            warmstart_ckpt, receipt = _stage_warmstart_checkpoint(plan, stage_root)
            _write_json_atomic(receipt_path, receipt)
        else:
            _write_json_atomic(
                receipt_path,
                {
                    "source_checkpoint": None,
                    "staged_checkpoint": None,
                    "base_parameters_checked": 0,
                    "copied_computed_buffers": [],
                    "module_config": str(extra.get("module_config") or _ARCHES_MODULE_CONFIG),
                },
            )

    overrides = build_hydra_overrides(
        plan,
        memmap_dir=memmap_dir,
        exp_dir=exp_dir,
        start_step=start_step,
        target_step=target_step,
        total_steps=total_steps,
        warmstart_ckpt=warmstart_ckpt,
    )

    child_env = _build_hydra_child_env(os.environ)
    child_cmd = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "aimip.train_backends.arches",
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
        raise ExecutionError(f"{plan['model']}: ArchesClimate main_hydra child exited with code {rc}.")

    latest_after = _find_latest_lightning_ckpt(exp_dir)
    if latest_after is None:
        raise ExecutionError(
            f"{plan['model']}: ArchesClimate main_hydra finished without saving a checkpoint in {exp_dir}/checkpoints."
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
            print(f"ArchesClimate-SSP training rank failed: {exc}", file=sys.stderr)
            sys.exit(1)
    if len(sys.argv) >= 5 and sys.argv[1] == "--run-hydra" and "--" in sys.argv:
        sep = sys.argv.index("--")
        try:
            sys.exit(_run_hydra_child(sys.argv[2], int(sys.argv[3]), sys.argv[sep + 1 :]))
        except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError, ValidationError) as exc:
            traceback.print_exc(file=sys.stderr)
            print(f"ArchesClimate-SSP main_hydra runner failed: {exc}", file=sys.stderr)
            sys.exit(1)
    sys.exit("Usage: python -m aimip.train_backends.arches --train <run_dir> <segment>")
