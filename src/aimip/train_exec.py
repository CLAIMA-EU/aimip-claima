"""Job side of `aimip train`: `exec-train`, segment records, smoke data, export, status, smoke verify, submit.

`exec-train <run>` runs once per Slurm array task (`--array=1-K%1`). It is the only process that takes the run
lock, writes markers (STOP, COMPLETE) and segment records; the trainer ranks it starts never touch them.

Segment rules:
- progress = fme's committed restart checkpoint `train/training_checkpoints/ckpt.tar` (`num_batches_seen`,
  `epoch`); fme writes it through a temporary file and `os.replace`, so a killed save leaves the old one.
- a record left in state "running" (coordinator killed, e.g. SIGKILL at the time limit) is reconciled against the
  committed checkpoint before any decision;
- a segment that ends (or was cut) without committed progress writes STOP; later array tasks exit in seconds;
- the run is complete when the committed epoch reaches `max_epochs` (COMPLETE marker).
torch is imported only inside the job (progress reading, smoke data, export checks).
"""

from __future__ import annotations

import datetime
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

from . import __version__
from .errors import ConfigError, ExecutionError, ValidationError
from .train_plan import (
    CONFIG_FILE,
    EXPERIMENT_SUBDIR,
    JOBID_FILE,
    PLAN_FILE,
    SCRIPT_FILE,
    STATE_DIR,
    check_train_job_script,
    load_plan,
    sha256_file,
    train_backend,
    training_fme,
    verify_train_files,
    walltime_seconds,
)

_DIGITS_RE = re.compile(r"\A[0-9]{1,12}\Z")
SMOKE_INFER_STEPS = 8
SMOKE_S4_TIMEOUT_SECONDS = 600


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _env(name: str) -> str:
    """Slurm/CUDA variables: native installs see them directly; the container wrapper passes AIMIP_HOST_<name>."""
    return os.environ.get(name) or os.environ.get(f"AIMIP_HOST_{name}") or ""


def _write_json(path: str, payload: dict[str, Any]) -> None:
    if os.path.islink(path):
        raise ValidationError(f"refusing symlinked {path}")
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


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        return doc if isinstance(doc, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def state_dir(run_dir: str, *, create: bool = False) -> str:
    sd = os.path.join(run_dir, STATE_DIR)
    if os.path.islink(sd):
        raise ValidationError(f"refusing symlinked {sd}")
    if create:
        os.makedirs(os.path.join(sd, "segments"), mode=0o755, exist_ok=True)
    return sd


def ckpt_dir(run_dir: str) -> str:
    return os.path.join(run_dir, EXPERIMENT_SUBDIR, "training_checkpoints")


# ----------------------------------------------------------------------------- progress


def _torch_load(path: str) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc).lower():
            raise
        return torch.load(path, map_location="cpu", weights_only=False)


def _check_run_checkpoint(run_dir: str, path: str) -> None:
    import stat

    for entry in (os.path.join(run_dir, EXPERIMENT_SUBDIR), ckpt_dir(run_dir), path):
        info = os.lstat(entry)
        expected_type = stat.S_ISREG if entry == path else stat.S_ISDIR
        if not expected_type(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValidationError(f"Untrusted training checkpoint path: {entry}")


def read_progress(run_dir: str) -> dict[str, int] | None:
    """Committed progress from fme's restart checkpoint, or None before the first save."""
    path = os.path.join(ckpt_dir(run_dir), "ckpt.tar")
    if not os.path.isfile(path):
        return None
    _check_run_checkpoint(run_dir, path)
    ck = _torch_load(path)
    keys = ("num_batches_seen", "epoch", "current_epoch_num_batches_seen")
    if "optimization" not in ck or any(type(ck.get(k)) is not int or ck[k] < 0 for k in keys):
        raise ExecutionError("Invalid fme restart checkpoint: missing optimizer state or progress counters.")
    return {key: ck[key] for key in keys}


def _batches(progress: dict[str, int] | None) -> int:
    return int(progress["num_batches_seen"]) if progress else 0


def _epochs(progress: dict[str, int] | None) -> int:
    return int(progress["epoch"]) if progress else 0


def list_segment_records(run_dir: str) -> list[dict[str, Any]]:
    seg_dir = os.path.join(state_dir(run_dir), "segments")
    if not os.path.isdir(seg_dir):
        return []
    out: list[dict[str, Any]] = []
    for name in os.listdir(seg_dir):
        if name.endswith(".json") and not name.startswith("."):
            doc = _read_json(os.path.join(seg_dir, name))
            if doc is None:
                raise ExecutionError(f"Unreadable training segment record: {name}")
            doc["_file"] = name
            out.append(doc)
    out.sort(key=lambda r: (int(r.get("seq", 0)), r["_file"]))
    return out


def _record_path(run_dir: str, job: str, task: str) -> str:
    return os.path.join(state_dir(run_dir), "segments", f"{job}_{task}.json")


# ----------------------------------------------------------------------------- devices


def _allocated_cvd(max_devices: int | None = None) -> list[str] | None:
    """CUDA_VISIBLE_DEVICES of the allocation (native: inherited; container: AIMIP_HOST_ copy with ';'),
    restricted to the first *max_devices* entries when narrowing an over-allocation."""
    if "AIMIP_HOST_CUDA_VISIBLE_DEVICES" in os.environ:
        raw = os.environ["AIMIP_HOST_CUDA_VISIBLE_DEVICES"].replace(";", ",")
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        raw = os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        return [str(i) for i in range(max_devices)] if max_devices is not None else None
    devs = [x.strip() for x in raw.split(",") if x.strip()]
    if not devs or any(d.startswith("-") for d in devs):
        return []
    return devs[:max_devices] if max_devices is not None else devs


def gpu_env(
    base: dict[str, str] | None = None,
    *,
    rocm: bool = False,
    max_devices: int | None = None,
) -> dict[str, str]:
    """Keep Slurm's device allocation (or its first *max_devices* entries); torch uses local ordinals within this mask."""
    env = dict(os.environ if base is None else base)
    max_n = int(max_devices) if max_devices is not None else None
    if max_n is not None and max_n < 1:
        raise ValidationError("--gpus must be >= 1", field="gpus")
    if max_n is not None:
        for key in ("SLURM_GPUS_ON_NODE", "AIMIP_HOST_SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE", "SLURM_GPUS"):
            if key in env:
                env[key] = str(max_n)
        for key in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "GPU_DEVICE_ORDINAL"):
            if key in env:
                parts = [x.strip() for x in env[key].split(",") if x.strip()]
                if len(parts) > max_n:
                    env[key] = ",".join(parts[:max_n])
    if rocm:
        # ROCR filters the physical GCDs first. Applying the identical physical IDs a
        # second time as HIP ordinals can hide an allocated device such as GCD 5.
        if "AIMIP_HOST_ROCR_VISIBLE_DEVICES" in env and "ROCR_VISIBLE_DEVICES" not in env:
            env["ROCR_VISIBLE_DEVICES"] = env["AIMIP_HOST_ROCR_VISIBLE_DEVICES"].replace(";", ",")
        if "AIMIP_HOST_HIP_VISIBLE_DEVICES" in env and "HIP_VISIBLE_DEVICES" not in env:
            env["HIP_VISIBLE_DEVICES"] = env["AIMIP_HOST_HIP_VISIBLE_DEVICES"].replace(";", ",")
        if "AIMIP_HOST_CUDA_VISIBLE_DEVICES" in env and "CUDA_VISIBLE_DEVICES" not in env:
            env["CUDA_VISIBLE_DEVICES"] = env["AIMIP_HOST_CUDA_VISIBLE_DEVICES"].replace(";", ",")
        has_rocr = "ROCR_VISIBLE_DEVICES" in env
        rocr = env.get("ROCR_VISIBLE_DEVICES")
        for alias in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            if rocr and env.get(alias) == rocr:
                env.pop(alias)
                env.pop(f"AIMIP_HOST_{alias}", None)
        if max_n is not None:
            hip_key = (
                "HIP_VISIBLE_DEVICES"
                if "HIP_VISIBLE_DEVICES" in env
                else ("CUDA_VISIBLE_DEVICES" if "CUDA_VISIBLE_DEVICES" in env else None)
            )
            r_devs = [x.strip() for x in (rocr or "").split(",") if x.strip()]
            h_devs = [x.strip() for x in env[hip_key].split(",") if x.strip()] if hip_key is not None else []
            if (has_rocr and (not r_devs or any(d.startswith("-") for d in r_devs))) or (
                hip_key is not None and (not h_devs or any(d.startswith("-") for d in h_devs))
            ):
                return env
            if has_rocr and hip_key is not None:
                if all(h.isdigit() and int(h) < len(r_devs) for h in h_devs):
                    eff_r = [r_devs[int(h)] for h in h_devs][:max_n]
                    env["ROCR_VISIBLE_DEVICES"] = ",".join(eff_r)
                    if "AIMIP_HOST_ROCR_VISIBLE_DEVICES" in env:
                        env["AIMIP_HOST_ROCR_VISIBLE_DEVICES"] = ";".join(eff_r)
                    env.pop("HIP_VISIBLE_DEVICES", None)
                    env.pop("AIMIP_HOST_HIP_VISIBLE_DEVICES", None)
                    env.pop("CUDA_VISIBLE_DEVICES", None)
                    env.pop("AIMIP_HOST_CUDA_VISIBLE_DEVICES", None)
                elif len(h_devs) > max_n:
                    env[hip_key] = ",".join(h_devs[:max_n])
                    if f"AIMIP_HOST_{hip_key}" in env:
                        env[f"AIMIP_HOST_{hip_key}"] = ";".join(h_devs[:max_n])
            elif has_rocr:
                if len(r_devs) > max_n:
                    env["ROCR_VISIBLE_DEVICES"] = ",".join(r_devs[:max_n])
                    if "AIMIP_HOST_ROCR_VISIBLE_DEVICES" in env:
                        env["AIMIP_HOST_ROCR_VISIBLE_DEVICES"] = ";".join(r_devs[:max_n])
            elif hip_key is not None:
                if len(h_devs) > max_n:
                    env[hip_key] = ",".join(h_devs[:max_n])
                    if f"AIMIP_HOST_{hip_key}" in env:
                        env[f"AIMIP_HOST_{hip_key}"] = ";".join(h_devs[:max_n])
            else:
                env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(max_n))
        return env
    if "AIMIP_HOST_CUDA_VISIBLE_DEVICES" in env:
        has_cvd = True
        raw_cvd = env["AIMIP_HOST_CUDA_VISIBLE_DEVICES"].replace(";", ",")
    elif "CUDA_VISIBLE_DEVICES" in env:
        has_cvd = True
        raw_cvd = env["CUDA_VISIBLE_DEVICES"]
    else:
        has_cvd = False
        raw_cvd = ""
    devs = [x.strip() for x in raw_cvd.split(",") if x.strip()]
    if has_cvd and (not devs or any(d.startswith("-") for d in devs)):
        empty_val = raw_cvd.strip() if any(d.startswith("-") for d in devs) else ""
        env["CUDA_VISIBLE_DEVICES"] = empty_val
        if "AIMIP_HOST_CUDA_VISIBLE_DEVICES" in env:
            env["AIMIP_HOST_CUDA_VISIBLE_DEVICES"] = empty_val.replace(",", ";")
        return env
    if max_n is not None:
        devs = devs[:max_n] if has_cvd else [str(i) for i in range(max_n)]
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devs)
        if "AIMIP_HOST_CUDA_VISIBLE_DEVICES" in env:
            env["AIMIP_HOST_CUDA_VISIBLE_DEVICES"] = ";".join(devs)
    elif devs:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devs)
    return env


def _plan_gpu_env(plan: dict[str, Any], base: dict[str, str] | None = None) -> dict[str, str]:
    """Build the device-masked environment for *plan* (narrowing over-allocated whole-node jobs to `gpus_per_node`)."""
    res = plan["resources"]
    rocm = str(res.get("image_variant", "")).startswith("rocm-")
    need = int(res["gpus_per_node"])
    charged = int(res.get("charged_devices_per_node", need))
    narrow = bool(res.get("exclusive")) or charged > need
    return gpu_env(base, rocm=rocm, max_devices=need if narrow else None)


def _visible_rocm_gpus() -> list[str]:
    """Ask the same HIP interpreter and use the same device numbering as the trainer ranks."""
    probe = ("import torch; assert torch.version.hip, 'installed torch has no HIP backend'; "
             "print('\\n'.join(f'GPU {i}: {torch.cuda.get_device_name(i)}' for i in range(torch.cuda.device_count())))")
    try:
        res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True,
                             env=gpu_env(rocm=True), timeout=90, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ExecutionError(f"Could not query the allocated ROCm GCDs: {exc}") from exc
    if res.returncode or not res.stdout.strip():
        raise ExecutionError("PyTorch cannot see allocated ROCm GCDs. Check the gfx90a HIP wheel, "
                             "the site's driver and Slurm's ROCR/HIP visibility in this job.")
    return [line for line in res.stdout.splitlines() if re.fullmatch(r"GPU [0-9]+: .+", line)]


def _visible_gpus() -> list[str] | None:
    """`nvidia-smi -L` lines (GPU model + UUID) of the allocated devices, or None without nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        res = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("GPU ")]
    cvd = _allocated_cvd()
    if cvd is not None and all(x.isdigit() for x in cvd):
        keep = set(cvd)
        lines = [ln for ln in lines if (m := re.match(r"GPU (\d+):", ln)) and m.group(1) in keep]
    elif cvd is not None:
        lines = [line for line in lines if any(device in line for device in cvd)]
    return lines


def _gpu_mem_used_mib() -> list[int]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        selected = _allocated_cvd()
        if selected is not None and not selected:
            return []
        ids = [f"--id={','.join(selected)}"] if selected else []
        res = subprocess.run([exe, *ids, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    vals: list[int] = []
    for ln in res.stdout.splitlines():
        ln = ln.strip()
        if ln.isdigit():
            vals.append(int(ln))
    return vals


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ----------------------------------------------------------------------------- trainer launch


def trainer_command(plan: dict[str, Any], config_path: str) -> list[str]:
    """The trainer command of one rank (tests replace this function with a fake trainer)."""
    return [sys.executable, "-I", "-B", "-m", "aimip.train_exec", config_path]


def _canonicalize_fme_tensor(name: str, value: Any) -> tuple[Any, bool]:
    """Canonicalize legacy 4-D SpectralConvS2 weights `(in, out, nlat, 2)` to `(1, nlat, out, in, 2)` (bit-exact)."""
    if str(name).endswith(("filter.filter.weight", "filterfilterweight")) and getattr(value, "ndim", None) == 4:
        return value.detach().unsqueeze(0).permute(0, 3, 2, 1, 4), True
    return value, False


def _tensor_digest(value: Any) -> str:
    import hashlib
    import torch

    c = value.detach().cpu()
    if c.is_complex():
        c = torch.view_as_real(c)
    raw = c.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _extract_fme_batch_time(batch_arg: Any) -> Any:
    """Extract JSON-serializable timestamp strings from an FME BatchData / CoupledBatchData object, if present."""
    t_obj = None
    for cand in (batch_arg, getattr(batch_arg, "atmosphere", None)):
        if cand is None:
            continue
        for attr in ("time", "times"):
            val = getattr(cand, attr, None)
            if val is not None and not callable(val):
                t_obj = val
                break
        if t_obj is not None:
            break
    if t_obj is None:
        return None
    vals = getattr(t_obj, "values", t_obj)
    try:
        ndim = getattr(vals, "ndim", 0)
        if ndim == 2:
            return [[str(x) for x in row] for row in vals]
        if ndim >= 1:
            return [str(x) for x in vals.reshape(-1)]
        return str(vals)
    except Exception:
        return str(vals)


def observe_smoke_batch_losses(stepper):
    """Record exact scalar losses and batch times from this single-rank ACE smoke segment, before display rounding."""
    import logging
    from fme.core.optimization import NullOptimization

    train_on_batch = stepper.train_on_batch
    update = 0

    def observed_batch(*args, **kwargs):
        nonlocal update
        result = train_on_batch(*args, **kwargs)
        optimization = kwargs.get("optimization", args[1] if len(args) > 1 else None)
        if optimization is not None and not isinstance(optimization, NullOptimization):
            update += 1
            value = float(result.get_metrics()["loss"])
            batch_arg = kwargs.get("data", kwargs.get("batch", args[0] if args else None))
            btime = _extract_fme_batch_time(batch_arg)
            rec: dict[str, Any] = {"step": update, "loss_hex": value.hex()}
            if btime is not None:
                rec["batch_time"] = btime
            logging.info("AIMIP_SMOKE_UPDATE %s", json.dumps(rec))
        return result

    stepper.train_on_batch = observed_batch
    return stepper


def _train_rank(config_path: str) -> None:
    plan = load_plan(os.path.dirname(config_path))
    with training_fme(plan["fme_version"], plan["model"]):
        _fme_rank(config_path, plan)


def _fme_rank(config_path: str, plan: dict[str, Any]) -> None:
    import platform
    import dacite
    import fme
    import torch
    from importlib import import_module
    from fme.core.cli import prepare_config, prepare_directory
    from .lora import _classify_lora_key
    from fme.core.distributed.distributed import Distributed
    import fme.core.training_history as training_history_mod

    if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
        from .train_parity import enable_torch_determinism

        enable_torch_determinism(
            seed=int(os.environ.get("AIMIP_PARITY_SEED", "0")),
            warn_only=(os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1"),
        )

    def _quiet_git_sha() -> str | None:
        # fme records `git rev-parse` of the working directory in the training history; compute nodes may have
        # no git binary (FileNotFoundError) and run directories are not repositories. Same policy as inference.
        try:
            out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            return out.decode("ascii").strip()
        except (subprocess.CalledProcessError, OSError):
            return None

    training_history_mod.git_revision_short_hash = _quiet_git_sha

    old_umask = os.umask(0o077)
    os.umask(old_umask | 0o022)
    run_dir = os.path.dirname(config_path)
    package = plan["fme_module"]
    if package not in ("fme.ace.train", "fme.coupled.train"):
        raise ConfigError(f"Unknown fme training entry point: {package}")
    train = import_module(package + ".train")
    schema = import_module(package + ".train_config")
    resources = plan["resources"]
    backend = "rocm" if torch.version.hip else "cuda"
    variant = f"{backend}-{platform.machine()}"
    if resources["image_variant"] != variant or not fme.using_gpu():
        raise ConfigError(f"The training profile requires {resources['image_variant']} on a GPU; observed {variant}.")
    if torch.cuda.device_count() < resources["gpus_per_node"]:
        raise ConfigError("PyTorch sees fewer GPUs than the plan requests.")
    with Distributed.context():
        if not plan["smoke"]:
            train.main(config_path)
            return

        def record_initial(stepper):
            if Distributed.get_instance().is_root() and not os.path.exists(os.path.join(ckpt_dir(run_dir), "ckpt.tar")):
                if package == "fme.coupled.train" and plan["init"]["mode"] == "checkpoint":
                    base = [*stepper.atmosphere.get_base_weights(), *stepper.ocean.get_base_weights()]
                else:
                    base = stepper.get_base_weights() if plan["init"]["mode"] == "checkpoint" else None
                baseline = {}
                frozen = {}
                layout_canonicalized: list[str] = []
                base_checked = 0
                for index, module in enumerate(stepper.modules):
                    for name, value in module.named_parameters():
                        if base is not None and name in base[index]:
                            if not torch.equal(value.detach(), base[index][name]):
                                raise ExecutionError(f"Initial parameter differs from checkpoint: {name}")
                            base_checked += 1
                        elif base is not None and "lora" not in name:
                            raise ExecutionError(f"Initial parameter missing from checkpoint: {name}")
                        canon_val, was_canon = _canonicalize_fme_tensor(name, value)
                        if was_canon:
                            layout_canonicalized.append(f"{index}.{name}")
                        if plan.get("lora"):
                            is_adapter = _classify_lora_key(name) is not None
                            if value.requires_grad != is_adapter:
                                raise ExecutionError(f"LoRA parameter freezing differs from the plan: {name}")
                            if not is_adapter:
                                frozen[f"{index}.{name}"] = _tensor_digest(canon_val)
                        if value.requires_grad:
                            baseline[f"{index}.{name}"] = _tensor_digest(canon_val)
                if plan.get("lora") and not frozen:
                    raise ExecutionError("The LoRA smoke test found no frozen base parameters.")
                if not baseline or (plan["init"]["mode"] == "checkpoint" and not base_checked):
                    raise ExecutionError("No trainable parameters or checkpoint weights verified at initialization.")
                from .train_parity import read_torch_determinism_flags
                import fme as _fme_rt
                import numpy as _np_rt

                _write_json(
                    os.path.join(state_dir(run_dir), "smoke-initial.json"),
                    {
                        "trainable": baseline,
                        "frozen": frozen,
                        "layout_canonicalized": sorted(set(layout_canonicalized)),
                        "determinism_flags": read_torch_determinism_flags(),
                        "runtime": {
                            "torch_version": str(getattr(torch, "__version__", "unknown")),
                            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
                            "numpy_version": str(getattr(_np_rt, "__version__", "unknown")),
                            "fme_version": str(getattr(_fme_rt, "__version__", "unknown")),
                        },
                        "base_parameters_checked": base_checked,
                    },
                )
                if ((plan["model"] in {"ace2-era5", "ace2s-shield-plus", "hiro-acev2", "ace2s", "hiro-ace"}
                        or os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1")
                        and resources["gpus_per_node"] * resources["nodes"] == 1):
                    observe_smoke_batch_losses(stepper)
            return stepper

        raw = prepare_config(config_path)
        new_api = plan["fme_version"] == "2026.10.0"
        if new_api:
            class SmokeConfig(schema.TrainConfig):
                def _get_stepper(self, dataset_info):
                    return record_initial(super()._get_stepper(dataset_info))
            config_type = SmokeConfig
        else:
            class SmokeBuilders(schema.TrainBuilders):
                def get_stepper(self, dataset_info):
                    return record_initial(super().get_stepper(dataset_info))
            config_type = schema.TrainConfig
        config = dacite.from_dict(config_type, raw, config=dacite.Config(strict=True))
        config.set_random_seed()
        config.resume_results = prepare_directory(config.experiment_dir, raw, config.resume_results)
        if new_api:
            train.run_train(config)
        else:
            train.run_train(SmokeBuilders(config), config)


_CONTAINER_AIMIP_ROOT = "/opt/aimip"


def _backend_python(plan: dict[str, Any]) -> str:
    backend = train_backend(plan["backend"])
    if backend is None:
        return sys.executable
    key = backend.SUPPORTED[plan["model"]]["venv"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ConfigError("Invalid installed training environment name.")
    opt_path = os.path.join(_CONTAINER_AIMIP_ROOT, key, "bin", "python")
    home = (os.environ.get("AIMIP_HOME") or "").strip()
    home_path = os.path.join(home, key, "bin", "python") if home else ""
    # Only a container launch (the wrapper passes the verified image digest) may use the image's /opt/aimip;
    # anything else uses its own prefix only.
    sha = (os.environ.get("AIMIP_IMAGE_SHA") or "").strip()
    in_container = re.fullmatch(r"[0-9a-f]{64}", sha) is not None
    home_ok = bool(home_path) and os.access(home_path, os.X_OK)
    if in_container and not home_ok and (os.access(opt_path, os.X_OK) or not home_path):
        path = opt_path
    elif home_path:
        path = home_path
    else:
        raise ConfigError(f"{plan['model']} requires the training environment {key}; AIMIP_HOME is not set.")
    if not os.access(path, os.X_OK):
        raise ConfigError(f"{plan['model']} requires the training environment {path}.")
    return path


def _launch_ranks(plan: dict[str, Any], *, log_tag: str, segment: int = 1) -> dict[str, Any]:
    d = plan["run_dir"]
    res = plan["resources"]
    world = int(res["gpus_per_node"]) * int(res["nodes"])
    # Lightning-managed multi-GPU (`geoarches`) spawns `devices=gpus_per_node` DDP workers inside one coordinator.
    outer_ranks = 1 if plan.get("backend") == "geoarches" else world
    cfg_path = os.path.join(d, CONFIG_FILE)
    sd = state_dir(d)

    rocm = res["image_variant"].startswith("rocm-")
    base_env = _plan_gpu_env(plan)
    backend = train_backend(plan["backend"])
    if backend is None:
        argv = trainer_command(plan, cfg_path)
    else:
        argv, overrides = backend.trainer_argv(plan, segment)
        base_env.update(overrides)

    base_env["GIT_CEILING_DIRECTORIES"] = os.path.dirname(d) or "/"
    base_env["PYTHONUNBUFFERED"] = "1"
    threads = max(1, int(res["cpus_per_task"]) // max(1, world))
    base_env["OMP_NUM_THREADS"] = str(min(threads, 16))
    for k in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "FME_USE_SRUN",
        "AIMIP_PARITY_DETERMINISTIC",
        "AIMIP_PARITY_WARN_ONLY",
        "AIMIP_PARITY_SEED",
        "CUBLAS_WORKSPACE_CONFIG",
    ):
        base_env.pop(k, None)
    if bool(res.get("exclusive")) and int(res["gpus_per_node"]) < int(res.get("charged_devices_per_node", res["gpus_per_node"])):
        for k in (
            "SLURM_GPUS",
            "SLURM_GPUS_ON_NODE",
            "SLURM_GPUS_PER_NODE",
            "SLURM_JOB_GPUS",
            "SLURM_STEP_GPUS",
            "AIMIP_HOST_SLURM_GPUS_ON_NODE",
        ):
            base_env.pop(k, None)
    port = _free_port() if outer_ranks > 1 else 0

    procs: list[subprocess.Popen[bytes]] = []
    logs: list[Any] = []

    term = {"requested": False, "signal": None}

    def forward(signum: int, _frame: Any) -> None:
        term["requested"] = True
        term["signal"] = signum
        for p in procs:
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGTERM)
                except OSError:
                    pass

    old_term = signal.signal(signal.SIGTERM, forward)
    old_int = signal.signal(signal.SIGINT, forward)
    peak: list[int] = []
    rc = 0
    failed_rank: int | None = None
    last_sample = 0.0
    deadline = None
    try:
        for rank in range(outer_ranks):
            if term["requested"]:
                break
            env = dict(base_env)
            if outer_ranks > 1:
                env.update({"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(outer_ranks),
                            "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)})
            if rank == 0:
                out = None  # rank 0 writes to the job's Slurm log
            else:
                fh = open(os.path.join(sd, f"rank{rank}-{log_tag}.log"), "wb")
                logs.append(fh)
                out = fh
            procs.append(subprocess.Popen(argv, cwd=d, env=env, stdout=out,
                                          stderr=subprocess.STDOUT if out is not None else None))
        while True:
            alive = [p for p in procs if p.poll() is None]
            for idx, p in enumerate(procs):
                code = p.poll()
                if code not in (None, 0) and failed_rank is None:
                    failed_rank, rc = idx, int(code)
                    for q in procs:  # one rank died: stop the others, the segment fails
                        if q.poll() is None:
                            try:
                                q.send_signal(signal.SIGTERM)
                            except OSError:
                                pass
            if not alive:
                break
            now = time.monotonic()
            if term["requested"] or failed_rank is not None:
                if deadline is None:
                    deadline = now + max(1, res["signal_grace_seconds"] - 5)
                if now >= deadline:
                    for proc in alive:
                        proc.kill()
            if now - last_sample > 15.0:
                last_sample = now
                used = [] if rocm else _gpu_mem_used_mib()
                if used:
                    peak = [max(a, b) for a, b in zip(peak, used)] if len(peak) == len(used) else used
            time.sleep(1.0)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        for fh in logs:
            fh.close()
    if failed_rank is None:
        codes = [int(p.returncode or 0) for p in procs]
        rc = next((c for c in codes if c != 0), 0)
    return {"rc": rc, "failed_rank": failed_rank, "ranks": world, "terminated": term["requested"],
            "peak_mem_mib": peak}


# ----------------------------------------------------------------------------- smoke data (synthetic)


def generate_synthetic_data(plan: dict[str, Any]) -> dict[str, Any]:
    """Write tier-1 smoke data: the checkpoint's exact variable names, grid, vertical coordinate and time step,
    values drawn around the checkpoint's own normalisation means (mean + 0.1 x std x N(0, 1)). Plumbing only."""
    with training_fme(plan["fme_version"], plan["model"]):
        if plan["fme_module"] == "fme.coupled.train":
            from .train_backends.fme_coupled import write_synthetic
            return write_synthetic(plan)
        return _write_ace_synthetic(plan)


def _write_ace_synthetic(plan):
    import cftime
    import netCDF4
    import numpy as np
    import xarray as xr
    from fme.ace.stepper.single_module import StepperConfig, get_serialized_stepper_vertical_coordinate
    from fme.core.coordinates import SerializableHorizontalCoordinates
    from fme.core.dataset.utils import get_horizontal_coordinates
    from fme.core.device import force_cpu

    state = _torch_load(plan["init"]["checkpoint_path"])["stepper"]
    with force_cpu():
        cfg = StepperConfig.from_stepper_state(state)
        requirements = cfg.get_evaluation_window_data_requirements(plan["schedule"]["n_forward_steps"])
        names = sorted(set(requirements.names))
        step = cfg.as_loaded_dict()["step"]["config"]
        while "wrapped_step" in step:
            step = step["wrapped_step"]["config"]
        ocean = step.get("ocean") or {}
        slab_depth = (ocean.get("slab") or {}).get("mixed_layer_depth_name")
        normalization = step["normalization"]["network"]
        means, stds = normalization["means"], normalization["stds"]
        vertical = get_serialized_stepper_vertical_coordinate(state)
        ak = vertical.ak.detach().cpu().numpy()
        bk = vertical.bk.detach().cpu().numpy()
        dataset_info = state.get("dataset_info", {})
        horizontal = dataset_info.get("horizontal_coordinates")
        if horizontal is not None:
            grid = SerializableHorizontalCoordinates.from_state(horizontal)
        else:
            ic = plan.get("smoke_ic")
            if not ic or not os.path.isfile(ic):
                raise ConfigError("The checkpoint omits its grid coordinates; stage the registered initial condition.")
            with xr.open_dataset(ic, decode_times=False) as initial:
                grid, _ = get_horizontal_coordinates(initial, "latlon", dtype=None)
            expected = state.get("img_shape", dataset_info.get("img_shape"))
            if expected is None:
                expected = next((s[-2:] for s in state.get("data_shapes", {}).values() if len(s) == 4), None)
            if expected is not None and tuple(expected) != tuple(grid.shape):
                raise ConfigError("The initial-condition grid shape differs from the checkpoint.")
    del state, cfg
    dims, coords = grid.dims, grid.coords
    shape = tuple(len(coords[dim]) for dim in dims)
    summary = {"names": len(names), "grid": list(shape), "levels": len(ak),
               "no_stats": sorted(set(names) - means.keys())}
    for which, offset_days in (("train", 0), ("valid", 400)):
        spec = plan["data"][which]
        n_time = int(spec["n_time"])
        rng = np.random.default_rng(plan["schedule"]["seed"] + int(which == "valid"))
        calendar = plan["calendar"]
        start = cftime.datetime(2000, 1, 1, calendar=calendar) + datetime.timedelta(days=offset_days)
        out_dir = spec["path"]
        os.makedirs(out_dir, mode=0o755, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out_dir, prefix=".smoke-", delete=False) as temp:
            path = temp.name
        try:
            with netCDF4.Dataset(path, "w") as ds:
                ds.aimip_note = "Synthetic plumbing test data."
                ds.createDimension("time", n_time)
                t = ds.createVariable("time", "i8", ("time",))
                t.units, t.calendar = f"hours since {start}", calendar
                t[:] = np.arange(n_time) * plan["timestep_hours"]
                for dim in dims:
                    ds.createDimension(dim, len(coords[dim]))
                    ds.createVariable(dim, "f4", (dim,))[:] = coords[dim]
                for i, (a, b) in enumerate(zip(ak, bk, strict=True)):
                    ds.createVariable(f"ak_{i}", "f4").assignValue(a)
                    ds.createVariable(f"bk_{i}", "f4").assignValue(b)
                for name in names:
                    # fme calculates its own static Cartesian coordinates from the grid.
                    if name in ("x", "y", "z"):
                        continue
                    variable = ds.createVariable(name, "f4", ("time", *dims))
                    variable.long_name, variable.units = name, "1"
                    values = rng.standard_normal((n_time, *shape), dtype=np.float32)
                    values *= 0.1 * stds.get(name, 1.0)
                    values += means.get(name, 0.0)
                    if name.endswith("fraction"):
                        np.clip(values, 0, 1, out=values)
                    if name == slab_depth:
                        np.maximum(values, 1.0, out=values)  # fme divides by slab depth in metres
                    variable[:] = values
            os.replace(path, os.path.join(out_dir, "data.nc"))
        finally:
            if os.path.exists(path):
                os.unlink(path)
        summary[f"{which}_steps"] = n_time
    return summary


# ----------------------------------------------------------------------------- export and checks


EXPORT_SOURCES = {"best": "best_ckpt.tar", "latest": "ckpt.tar", "best-inference": "best_inference_ckpt.tar"}


def export_checkpoint(run_dir: str, which: str = "best") -> dict[str, Any]:
    """Copy one fme checkpoint to `<run>/export/`, record sha256 and a checkpoint card; return the card."""
    from .lora import inspect_lora
    from .submit import check_trusted_run_dir, write_in_trusted_dir

    d = check_trusted_run_dir(run_dir)
    plan = load_plan(d)
    if which not in EXPORT_SOURCES:
        raise ValidationError(f"--which must be one of {', '.join(EXPORT_SOURCES)}", field="which")
    src = os.path.join(ckpt_dir(d), EXPORT_SOURCES[which])
    if not os.path.isfile(src):
        raise ConfigError(f"no {which} checkpoint yet: {src}", field="which")
    _check_run_checkpoint(d, src)
    exp_dir = os.path.join(d, "export")
    if os.path.islink(exp_dir):
        raise ValidationError(f"refusing symlinked {exp_dir}")
    os.makedirs(exp_dir, mode=0o755, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=exp_dir, prefix=".checkpoint-", delete=False) as temp:
        tmp = temp.name
    try:
        # fme publishes checkpoints by rename. Opening once selects one complete generation.
        shutil.copyfile(src, tmp)
        sha = sha256_file(tmp)
        info = inspect_lora(tmp) if plan["fme_module"] == "fme.ace.train" else None
        adapter = plan.get("lora")
        if adapter and (info.lora_rank != adapter["rank"] or info.effective_lora_alpha != adapter["alpha"]
                        or not info.has_lora_tensors):
            raise ExecutionError("Exported adapter tensors, rank or alpha differ from the training plan.")
        name = f"{plan['model']}-{plan['digest'][:12]}-{which}-{sha[:12]}.tar"
        dst = os.path.join(exp_dir, name)
        try:
            os.link(tmp, dst)
        except FileExistsError:
            if os.path.islink(dst) or sha256_file(dst) != sha:
                raise ExecutionError(f"Export conflicts with an existing file: {dst}")
    finally:
        os.unlink(tmp)
    ck = _torch_load(dst)
    card = {
        "schema": "aimip-checkpoint-card v1",
        "file": name,
        "sha256": sha,
        "which": which,
        "base_model": plan["model"],
        "init": plan["init"]["mode"],
        "base_checkpoint_sha256": plan["init"]["checkpoint_sha256"],
        "plan_digest": plan["digest"],
        "epoch": int(ck.get("epoch", -1)),
        "num_batches_seen": int(ck.get("num_batches_seen", -1)),
        "lora_rank": info.lora_rank if info else 0,
        "lora_alpha": info.effective_lora_alpha if info else None,
        "spectral_lora_rank": info.spectral_lora_rank if info else 0,
        "data": {k: plan["data"][k]["kind"] for k in ("train", "valid")},
        "smoke": plan["smoke"],
        "trainer": plan.get("trainer_pin") or f"fme {plan['fme_version']}",
        "aimip_version": __version__,
        "image_sha256": os.environ.get("AIMIP_IMAGE_SHA") or None,
        "image_variant": plan["resources"]["image_variant"],
        "use": (f"aimip run {plan['model']} --lora <this file>" if info else
                "Use as the checkpoint in the model's training backend or inference registry."),
        "created_utc": _now(),
    }
    if plan["backend"] in {"md", "e2s-dlesym"}:
        module = "md" if plan["backend"] == "md" else "dlesym"
        card["use"] = (f"Training restart. For inference, use the backend environment to run "
                       f"python -m aimip.train_backends.{module} --export-native <run> <this file> <out-dir>.")
    _write_json(os.path.join(exp_dir, f"{name}.card.json"), card)
    write_in_trusted_dir(exp_dir, f"{name}.sha256", f"{sha}  {name}")
    card["path"] = dst
    return card


def compare_weights(baseline_path: str, new_path: str) -> dict[str, Any]:
    """Compare step-zero parameters with the export.

    base_parameters_checked counts matches to the input checkpoint at initialization.
    frozen_parameters_verified counts frozen parameters still identical at export
    and is present only when the initialization receipt recorded frozen parameters.
    """
    from .lora import _find_all_module_state_dicts

    receipt = _read_json(baseline_path)
    if not receipt or not receipt.get("trainable"):
        raise ExecutionError("The smoke trainer did not record its initial trainable parameters.")
    baseline = receipt["trainable"]
    state = _torch_load(new_path)["stepper"]
    if "atmosphere_state" in state and "ocean_state" in state:
        modules = [m for name in ("atmosphere_state", "ocean_state") for m in _find_all_module_state_dicts(state[name])]
    else:
        modules = _find_all_module_state_dicts(state)
    changed = 0
    for key, original in baseline.items():
        index, name = key.split(".", 1)
        _, state = modules[int(index)]
        if name not in state:
            raise ExecutionError(f"Exported checkpoint is missing trainable parameter {key}")
        changed += _tensor_digest(_canonicalize_fme_tensor(name, state[name])[0]) != original
    for key, original in receipt.get("frozen", {}).items():
        index, name = key.split(".", 1)
        state = modules[int(index)][1]
        if name not in state or _tensor_digest(_canonicalize_fme_tensor(name, state[name])[0]) != original:
            raise ExecutionError(f"Frozen parameter changed or missing from LoRA export: {key}")
    result = {"tensors_compared": len(baseline), "tensors_changed": changed,
              "base_parameters_checked": receipt["base_parameters_checked"]}
    if receipt.get("frozen"):
        result["frozen_parameters_verified"] = len(receipt["frozen"])
    return result


def _smoke_forecast_cli(argv: list[str]) -> int:
    """Private child process: build the smoke config with synchronous NetCDF reads."""
    from functools import partial

    from . import runner
    from .cli import main

    # Bind the existing builder arguments before prepare writes and hashes the config.
    # This interpreter exits immediately after the single local forecast.
    runner.build_inference_config = partial(runner.build_inference_config, num_data_workers=0)
    runner.build_coupled_inference_config = partial(runner.build_coupled_inference_config, num_data_workers=0)
    return main(["run", *argv])


def run_smoke_inference(plan: dict[str, Any], export_path: str, export_sha: str) -> dict[str, Any]:
    """Check the forecast's checkpoint identity, lead times and finite values on each field's valid grid."""
    from .ic import list_model_ics
    from .train_plan import load_train_model

    d = plan["run_dir"]
    out = os.path.join(d, "smoke-infer")
    registry = plan.get("registry_inputs", {})
    spec, entry = load_train_model(plan["model"], **registry)
    if os.path.exists(out):
        out = tempfile.mkdtemp(prefix="smoke-infer-", dir=d)
    infos = list_model_ics(spec)
    if not infos or not infos[0].timestamps:
        return {"ok": False, "error": "no shipped initial condition found (run `aimip fetch -m <model>` first)"}
    start = infos[0].timestamps[0]
    coupled = plan["fme_module"] == "fme.coupled.train"
    steps = 2 if coupled else SMOKE_INFER_STEPS
    cmd = [sys.executable, "-I", "-B", "-m", "aimip.train_exec", "--smoke-forecast", plan["model"],
           "--steps", str(steps), "--start", start, "--no-monthly", "--prediction", "--local",
           "--no-fetch", "--out", out]
    if coupled:
        entry = {**entry, "checkpoint": export_path, "checkpoint_sha256": export_sha}
    else:
        cmd.extend(("--lora", export_path))
    paired = next((fs.name for fs in spec.forcing_sets if infos[0].path in fs.ic_files), None)
    if paired:
        cmd.extend(("--forcing-set", paired))
    # The inference CLI validates every entry in its input registry. Preserve the exact
    # selected entry (including IC pins) for this smoke and for replay of the forecast.
    registry_path = os.path.join(state_dir(d), "smoke-inference-registry.json")
    _write_json(registry_path, {"models": [entry]})
    cmd.extend(("--registry", registry_path))
    for key, flag in (("playground_dir", "--playground"), ("data_dir", "--data")):
        if registry.get(key):
            cmd.extend((flag, registry[key]))
    env = _plan_gpu_env(plan)
    res = subprocess.run(cmd, cwd=d, capture_output=True, text=True, check=False, env=env)
    result: dict[str, Any] = {"steps": steps, "rc": res.returncode, "start": start}
    if res.returncode != 0:
        result.update({"ok": False, "error": (res.stderr or res.stdout)[-2000:]})
        return result
    man = _read_json(os.path.join(out, "aimip-manifest.json")) or {}
    executed_sha = str(man.get("checkpoint_sha256") or "")
    result["executed_checkpoint_sha256"] = executed_sha
    result["executed_matches_export"] = executed_sha == export_sha
    if coupled:
        if not result["executed_matches_export"]:
            return {**result, "ok": False, "error": "Coupled forecast checkpoint differs from the export."}
        extra = plan["backend_extra"]
        checked = []
        with training_fme(plan["fme_version"], plan["model"]):
            from fme.core.dataset_info import DatasetInfo
            from fme.core.device import force_cpu

            with force_cpu():
                state = _torch_load(export_path)["stepper"]
                for realm, n in (("atmosphere", steps * extra["inner_steps"]), ("ocean", steps)):
                    metadata = state[realm + "_state"]["dataset_info"]
                    grid = provider = None
                    if (metadata.get("mask_provider") or {}).get("masks"):
                        info = DatasetInfo.from_state(metadata)
                        grid = info.horizontal_coordinates
                        provider = (info.mask_provider if plan["fme_version"] == "2026.5.1"
                                    else info.spatial_mask_provider)
                    checked.append(_check_predictions(os.path.join(out, realm), n, extra[realm + "_hours"],
                                                      mask_grid=grid, mask_provider=provider))
        result["realms"] = dict(zip(("atmosphere", "ocean"), checked))
    else:
        checked = [_check_predictions(out, steps, plan["timestep_hours"])]
    error = next((item["error"] for item in checked if "error" in item), None)
    if error:
        return {**result, "ok": False, "error": error}
    result["variables_checked"] = sum(item["variables_checked"] for item in checked)
    result["non_finite_variables"] = [v for item in checked for v in item["non_finite_variables"]]
    result["all_finite"] = all(item["all_finite"] for item in checked)
    result["ok"] = result["all_finite"] and result["executed_matches_export"]
    return result


def _check_predictions(out, steps, hours, *, mask_grid=None, mask_provider=None):
    import numpy as np
    import xarray as xr

    pred = os.path.join(out, "autoregressive_predictions.nc")
    if not os.path.isfile(pred):
        return {"error": f"Missing predictions: {pred}"}
    n_vars = 0
    bad: list[str] = []
    with xr.open_dataset(pred, decode_times=False) as ds:
        leads = np.arange(1, steps + 1) * hours * 3_600_000_000
        if ("time" not in ds.coords or ds.time.attrs.get("units") != "microseconds"
                or not np.array_equal(ds.time.values, leads)):
            return {"error": f"Prediction lead times differ from the requested {steps} steps in {pred}."}
        if mask_provider is not None:
            coords = mask_grid.coords
            spatial_dims = tuple(coords)
            for dim, expected in coords.items():
                if dim not in ds.coords or not np.array_equal(ds[dim].values, expected):
                    return {"error": f"Prediction coordinate {dim} differs from the checkpoint mask grid in {pred}."}
        for v in ds.data_vars:
            if "time" not in ds[v].dims or ds[v].ndim < 3:
                continue
            arr = ds[v].values
            if not np.issubdtype(arr.dtype, np.number):
                continue
            n_vars += 1
            finite = np.isfinite(arr)
            mask = mask_provider.get_mask_tensor_for(v) if mask_provider is not None else None
            if mask is not None:
                mask = np.asarray(mask)
                if (ds[v].dims[-len(spatial_dims):] != spatial_dims
                        or mask.shape != tuple(ds.sizes[d] for d in spatial_dims)
                        or not np.isin(mask, [0, 1]).all() or not mask.any()):
                    return {"error": f"Invalid checkpoint mask or prediction dimensions for {v} in {pred}."}
                finite = finite[..., mask.astype(bool)]
            if not finite.all():
                bad.append(str(v))
    return {"variables_checked": n_vars, "non_finite_variables": bad, "all_finite": n_vars > 0 and not bad}


def smoke_finalize(plan: dict[str, Any]) -> dict[str, Any]:
    """Stage S4 inside the job, after the last segment: export, weight comparison, 8-step inference."""
    d = plan["run_dir"]
    path = os.path.join(state_dir(d), "smoke-s4.json")
    s4: dict[str, Any] = {"started_utc": _now(), "active_step": "checkpoint export"}
    try:
        _write_json(path, s4)
        card = export_checkpoint(d, "latest")
        s4["export_sha256"] = card["sha256"]
        s4["export_num_batches_seen"] = card["num_batches_seen"]
        s4["active_step"] = "weight comparison"
        _write_json(path, s4)
        initial_path = os.path.join(state_dir(d), "smoke-initial.json")
        backend = train_backend(plan["backend"])
        if backend is None:
            s4["weights"] = compare_weights(initial_path, card["path"])
        else:
            receipt = _read_json(initial_path) or {}
            original = receipt.get("trainable") or {}
            actual = backend.fingerprint(card["path"])
            if not original or actual.keys() != original.keys():
                raise ExecutionError("Trained parameter names differ from the initialization receipt.")
            if any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)
                   for mapping in (original, actual) for v in mapping.values()):
                raise ExecutionError("Backend parameter fingerprints must be SHA-256 hex digests.")
            s4["weights"] = {"tensors_compared": len(original),
                             "tensors_changed": sum(actual[k] != v for k, v in original.items()),
                             "base_parameters_checked": receipt["base_parameters_checked"]}
        s4["active_step"] = "forecast step"
        _write_json(path, s4)
        if backend is None:
            s4["inference"] = run_smoke_inference(plan, card["path"], card["sha256"])
        else:
            forecast = backend.smoke_forecast(plan, card["path"], 2)
            forecast["executed_matches_export"] = forecast.get("executed_checkpoint_sha256") == card["sha256"]
            forecast["ok"] = bool(forecast.get("ok") and forecast["executed_matches_export"]
                                  and forecast.get("steps") == 2 and forecast.get("variables_checked", 0) > 0
                                  and forecast.get("all_finite") is True)
            s4["inference"] = forecast
    except Exception as exc:  # recorded, reported by `train smoke verify`
        s4["error"] = f"{type(exc).__name__}: {exc}"
    s4["finished_utc"] = _now()
    s4.pop("active_step")
    _write_json(path, s4)
    return s4


def _run_bounded_smoke_finalize(plan: dict[str, Any], segment_deadline: float) -> None:
    """Keep time for the segment to publish the smoke report and STOP before Slurm intervenes."""
    d = plan["run_dir"]
    path = os.path.join(state_dir(d), "smoke-s4.json")
    remaining = segment_deadline - time.monotonic()
    slurm_end = _env("SLURM_JOB_END_TIME")
    if slurm_end.isascii() and slurm_end.isdigit() and int(slurm_end) > 0:
        remaining = min(remaining, int(slurm_end) - time.time())
    timeout = max(0, min(SMOKE_S4_TIMEOUT_SECONDS, int(remaining) - 60))
    record: dict[str, Any] = {"started_utc": _now(), "active_step": "checkpoint export"}
    _write_json(path, record)
    if not timeout:
        record["error"] = "No allocation time left for S4."
        record["timeout_seconds"] = 0
    else:
        cmd = [_backend_python(plan), "-I", "-B", "-m", "aimip.train_exec", "--smoke-finalize", d]
        with subprocess.Popen(cmd, cwd=d, env=_plan_gpu_env(plan), start_new_session=True) as child:
            try:
                rc = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # The S4 worker and forecast belong to the same private process group.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
                record = _read_json(path) or record
                record.update(error="S4 deadline reached.", timeout_seconds=timeout)
            else:
                record = _read_json(path) or record
                if rc == 0 and record.get("finished_utc"):
                    return
                record["error"] = f"S4 worker exited with code {rc} without completing verification."
    record["finished_utc"] = _now()
    _write_json(path, record)


# ----------------------------------------------------------------------------- exec-train


def _ensure_writable_home() -> None:
    """Point HOME (and the XDG cache) at TMPDIR when HOME cannot be written.

    In the container HOME stays the read-only host path (Apptainer does not let the wrapper override it), and
    trainer libraries create caches there (physicsnemo, warp kernels). The job's TMPDIR is the per-run /tmp."""
    home = os.environ.get("HOME") or ""
    if home and os.path.isdir(home) and os.access(home, os.W_OK | os.X_OK):
        return
    tmp = tempfile.gettempdir()
    os.environ["HOME"] = tmp
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tmp, ".cache"))


def exec_train(run_dir: str) -> int:
    """One array task: decide, run one segment of the trainer, record it. Returns the process exit code."""
    _ensure_writable_home()
    from .submit import check_trusted_run_dir

    segment_started = time.monotonic()
    d = check_trusted_run_dir(run_dir)
    plan = load_plan(d)
    verify_train_files(plan, check_data=True, check_checkpoint=True)
    sd = state_dir(d, create=True)
    lock_path = os.path.join(sd, ".lock")
    if os.path.islink(lock_path):
        raise ValidationError(f"refusing symlinked {lock_path}")
    lock_fh = open(lock_path, "a")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_fh.close()
        raise ExecutionError(f"another exec-train holds {lock_path}; refusing a second segment at the same time") from exc
    except OSError as exc:
        lock_fh.close()
        raise ExecutionError(f"Cannot lock the training run: {exc}") from exc
    try:
        # Apply the plan's active GPU mask (`gpus_per_node`) across device probes, memory sampling,
        # synthetic smoke-data setup, rank launch, and S4 smoke verification, then restore os.environ.
        masked_env = _plan_gpu_env(plan, os.environ)
        tracked_gpu_keys = (
            "CUDA_VISIBLE_DEVICES",
            "AIMIP_HOST_CUDA_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "AIMIP_HOST_ROCR_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "AIMIP_HOST_HIP_VISIBLE_DEVICES",
            "SLURM_GPUS_ON_NODE",
            "AIMIP_HOST_SLURM_GPUS_ON_NODE",
            "SLURM_GPUS_PER_NODE",
            "SLURM_GPUS",
            "SLURM_JOB_GPUS",
            "SLURM_STEP_GPUS",
            "GPU_DEVICE_ORDINAL",
        )
        saved_gpu_env = {k: os.environ.get(k) for k in tracked_gpu_keys}
        try:
            for k in tracked_gpu_keys:
                if k in masked_env:
                    os.environ[k] = masked_env[k]
                else:
                    os.environ.pop(k, None)
            if plan["resources"]["image_variant"].startswith("rocm-"):
                # MIOpen's databases require local filesystem locking. Cover the
                # inference subprocess as well as every trainer rank in this segment.
                with tempfile.TemporaryDirectory(prefix="aimip-miopen-", dir="/tmp") as cache:
                    keys = ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR")
                    previous = {key: os.environ.get(key) for key in keys}
                    try:
                        os.environ.update(dict.fromkeys(keys, cache))
                        return _exec_train_locked(plan, sd, segment_started)
                    finally:
                        for key, value in previous.items():
                            if value is None:
                                os.environ.pop(key, None)
                            else:
                                os.environ[key] = value
            return _exec_train_locked(plan, sd, segment_started)
        finally:
            for k, val in saved_gpu_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        lock_fh.close()


def _exec_train_locked(plan: dict[str, Any], sd: str, segment_started: float) -> int:
    d = plan["run_dir"]
    job = _env("SLURM_ARRAY_JOB_ID") or _env("SLURM_JOB_ID") or "local"
    task = _env("SLURM_ARRAY_TASK_ID") or "0"
    if job != "local" and not _DIGITS_RE.match(job):
        job = "local"
    if not _DIGITS_RE.match(task):
        task = "0"
    tag = f"{job}_{task}"
    stop_path, complete_path = os.path.join(sd, "STOP"), os.path.join(sd, "COMPLETE")
    previous = list_segment_records(d)
    seq = max((r["seq"] for r in previous), default=0) + 1
    rec_path = _record_path(d, job, task)
    if os.path.lexists(rec_path):
        tag = f"{tag}_{seq}"
        rec_path = _record_path(d, job, f"{task}_{seq}")

    def skip(reason: str, rc: int) -> int:
        _write_json(rec_path, {"job_id": job, "task_id": task, "seq": seq, "status": "skipped", "reason": reason,
                               "started_utc": _now(), "finished_utc": _now()})
        print(f"aimip exec-train: segment {tag} skipped: {reason}", flush=True)
        return rc

    if os.path.exists(complete_path):
        return skip("training already complete", 0)
    if os.path.exists(stop_path):
        return skip(f"STOP marker present: {(_read_json(stop_path) or {}).get('reason', '?')}", 0)

    progress = read_progress(d)
    for rec in previous:
        for saved in (rec.get("start_progress"), rec.get("end_progress")):
            if saved and (_batches(progress) < _batches(saved) or _epochs(progress) < _epochs(saved)):
                reason = "The committed checkpoint is missing or older than a recorded training segment."
                _write_json(stop_path, {"reason": reason, "written_utc": _now()})
                return skip(reason, 1)
    # Reconcile records left "running" by a coordinator that was killed.
    for rec in list_segment_records(d):
        if rec.get("status") == "running":
            fname = rec.pop("_file")
            rec.update({"status": "interrupted", "end_progress": progress, "finished_utc": _now(),
                        "reason": "coordinator ended without a record (killed); progress read from the committed checkpoint"})
            _write_json(os.path.join(sd, "segments", fname), rec)
    worked = [r for r in list_segment_records(d) if r.get("status") not in ("skipped",)]
    if worked:
        last = worked[-1]
        if (
            last.get("status") != "ok"
            and _batches(last.get("start_progress")) == _batches(last.get("end_progress"))
            and not last.get("epoch_boundary_signal")
        ):
            reason = f"segment {last.get('job_id')}_{last.get('task_id')} ended ({last.get('status')}) without new committed progress"
            _write_json(stop_path, {"reason": reason, "written_utc": _now()})
            return skip(reason, 1)

    max_epochs = int(plan["schedule"]["epochs"])

    def finish(committed: dict[str, int], *, already_complete: bool = False) -> int:
        if plan["smoke"]:
            _run_bounded_smoke_finalize(plan, segment_started + walltime_seconds(plan["resources"]["time"]))
            report = smoke_verify(d)
            if not report["passed"]:
                failures = [f"{name}: {stage.get('error') or stage['result']}"
                            for name, stage in report["stages"].items() if stage["result"] != "passed"]
                reason = f"Smoke verification failed ({', '.join(failures)}). See smoke-report.json."
                _write_json(stop_path, {"reason": reason, "written_utc": _now()})
                if already_complete:
                    return skip(reason, 1)
                print(f"aimip exec-train: segment {tag}: {reason}", flush=True)
                return 1
        _write_json(complete_path, {"epoch": _epochs(committed), "num_batches_seen": _batches(committed),
                                    "written_utc": _now()})
        if already_complete:
            return skip("training already complete", 0)
        return 0

    if progress and _epochs(progress) >= max_epochs:
        return finish(progress, already_complete=True)

    rocm = plan["resources"]["image_variant"].startswith("rocm-")
    if plan["resources"]["site"] == "mn5":
        try:
            check = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                   capture_output=True, text=True, check=True, timeout=30)
            majors = [int(line.partition(".")[0]) for line in check.stdout.splitlines()]
            if not majors or min(majors) < 580:
                raise ValueError(check.stdout.strip())
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            reason = f"MN5 CUDA 13 requires NVIDIA driver 580 or newer on the GPU node; nvidia-smi: {exc}"
            _write_json(stop_path, {"reason": reason, "written_utc": _now()})
            return skip(reason, 1)
    try:
        gpus = _visible_rocm_gpus() if rocm else _visible_gpus()
    except ExecutionError as exc:
        _write_json(stop_path, {"reason": str(exc), "written_utc": _now()})
        return skip(str(exc), 1)
    need = int(plan["resources"]["gpus_per_node"])
    if rocm and len(gpus) != need:
        reason = f"Slurm requested {need} GCD(s), but the HIP runtime sees {len(gpus)}; check the job device mask."
        _write_json(stop_path, {"reason": reason, "written_utc": _now()})
        return skip(reason, 1)
    if gpus is not None and len(gpus) < need:
        return skip(f"the job sees {len(gpus)} GPU(s), the plan needs {need}; nothing started", 1)

    for which in ("train", "valid"):
        spec = plan["data"][which]
        native_layout = plan["backend"] != "fme" or plan["fme_module"] == "fme.coupled.train"
        marker = os.path.join(sd, "smoke-data.json") if native_layout else os.path.join(spec["path"], "data.nc")
        if spec["kind"] == "synthetic" and not os.path.isfile(marker):
            try:
                if plan["backend"] == "fme":
                    summary = generate_synthetic_data(plan)
                else:
                    subprocess.run([_backend_python(plan), "-I", "-B", "-m", "aimip.train_exec",
                                    "--smoke-data", d], cwd=d, env=_plan_gpu_env(plan), check=True)
                    break  # the backend worker atomically published the summary
            except (ImportError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
                reason = f"Synthetic dataset setup failed: {exc}"
                if rocm:
                    reason += " Check the HIP torch and torch-harmonics 0.8.0 native installation."
                _write_json(stop_path, {"reason": reason, "written_utc": _now()})
                return skip(reason, 1)
            _write_json(os.path.join(sd, "smoke-data.json"), summary)
            break

    record: dict[str, Any] = {
        "job_id": job, "task_id": task, "seq": seq, "status": "running", "started_utc": _now(),
        "start_progress": progress, "ranks": need * int(plan["resources"]["nodes"]),
        "gpus": [re.sub(r"\(UUID: [^)]*\)", "", g).strip() for g in (gpus or [])[:need]],
    }
    _write_json(rec_path, record)
    t0 = time.monotonic()
    sig_marker_path = os.path.join(sd, "epoch-boundary-signal.json")
    if os.path.isfile(sig_marker_path) and not os.path.islink(sig_marker_path):
        os.unlink(sig_marker_path)
    launch = _launch_ranks(plan, log_tag=tag, segment=seq)
    sig_marker = _read_json(sig_marker_path)
    if os.path.isfile(sig_marker_path) and not os.path.islink(sig_marker_path):
        os.unlink(sig_marker_path)
    after = read_progress(d)
    record.update({
        "finished_utc": _now(), "wall_seconds": round(time.monotonic() - t0, 1), "rc": launch["rc"],
        "failed_rank": launch["failed_rank"], "terminated_by_signal": launch["terminated"],
        "peak_mem_mib": launch["peak_mem_mib"], "end_progress": after,
    })
    progressed = _batches(after) > _batches(progress)
    uncommitted = int((sig_marker or {}).get("uncommitted_batches") or 0)
    prev_same_epoch_sig = bool(
        worked
        and worked[-1].get("epoch_boundary_signal")
        and _batches(worked[-1].get("end_progress")) == _batches(after)
    )
    if _epochs(after) < _epochs(progress) or _batches(after) < _batches(progress):
        raise ExecutionError("Checkpoint progress regressed during the segment.")
    if launch["rc"] == 0 and (progressed or _epochs(after) > _epochs(progress)):
        record["status"] = "ok"
    elif launch["terminated"] and progressed:
        record["status"] = "interrupted"
    elif launch["rc"] == 0 and uncommitted > 0 and not prev_same_epoch_sig:
        record["status"] = "interrupted"
        record["epoch_boundary_signal"] = True
        record["uncommitted_batches"] = uncommitted
    else:
        record["status"] = "failed" if launch["rc"] != 0 else "no_progress"
    _write_json(rec_path, record)
    if not progressed and record["status"] != "ok" and not record.get("epoch_boundary_signal"):
        _write_json(stop_path, {"reason": f"segment {tag} ended ({record['status']}, rc={launch['rc']}) "
                                          "without new committed progress", "written_utc": _now()})
    if after and _epochs(after) >= max_epochs and record["status"] in ("ok", "interrupted"):
        return finish(after)
    print(f"aimip exec-train: segment {tag} {record['status']} (batches {_batches(progress)} -> {_batches(after)}, "
          f"epochs {_epochs(progress)} -> {_epochs(after)}, rc={launch['rc']})", flush=True)
    return 0 if record["status"] in ("ok", "interrupted") else (launch["rc"] or 1)


# ----------------------------------------------------------------------------- status / verify / submit


_TRAIN_ARRAY_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        "COMPLETED",
        "FAILED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "NODE_FAIL",
        "BOOT_FAIL",
        "DEADLINE",
        "PREEMPTED",
    }
)

_SQUEUE_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        *_TRAIN_ARRAY_TERMINAL_STATES,
        "CD",
        "F",
        "CA",
        "TO",
        "OOM",
        "NF",
        "BF",
        "DL",
        "PR",
    }
)


def _squeue_lines_confirm_empty(lines: list[str], array_job_id: str) -> bool:
    """Return True when `squeue` lines contain zero queued/running tasks for *array_job_id*."""
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split("|") if "|" in s else s.split()
        if not parts:
            continue
        jid_tok = parts[0].strip()
        if jid_tok == array_job_id or jid_tok.startswith(f"{array_job_id}_"):
            st_tok = ((parts[1].strip().split() or [""])[0].rstrip("+").upper()) if len(parts) >= 2 else ""
            if not st_tok or (not st_tok.startswith("CANCELLED") and st_tok not in _SQUEUE_TERMINAL_STATES):
                return False
        elif len(parts) == 1 and jid_tok.isalpha():
            st_tok = jid_tok.rstrip("+").upper()
            if not st_tok.startswith("CANCELLED") and st_tok not in _SQUEUE_TERMINAL_STATES:
                return False
    return True


def _is_train_array_queue_confirmed_empty(run_dir: str, array_job_id: str) -> bool:
    """Confirm via `squeue` (or host-written `<run_dir>/squeue.txt`) that *array_job_id* has no active siblings."""
    from .submit import sanitized_subprocess_env

    squeue_bin = shutil.which("squeue")
    if squeue_bin:
        try:
            proc = subprocess.run(
                [squeue_bin, "-h", "-j", array_job_id, "-o", "%i|%T"],
                capture_output=True,
                text=True,
                env=sanitized_subprocess_env(),
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        if proc.returncode == 0:
            return _squeue_lines_confirm_empty(proc.stdout.splitlines(), array_job_id)
        low_detail = f"{proc.stderr or ''}\n{proc.stdout or ''}".lower()
        return "invalid job id" in low_detail

    squeue_txt = os.path.join(run_dir, "squeue.txt")
    if os.path.isfile(squeue_txt) and not os.path.islink(squeue_txt):
        try:
            with open(squeue_txt, encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except OSError:
            return False
        if any(ln.strip() == f"# confirmed:{array_job_id}" for ln in lines):
            return _squeue_lines_confirm_empty(lines, array_job_id)
    return False


def _expand_slurm_array_spec(spec: str) -> set[int] | None:
    """Expand a Slurm array task range spec (e.g. `'2-4'` or `'2,4-6%1'`) into task IDs, or `None` if malformed."""
    body = spec.split("%", 1)[0].strip()
    if not body:
        return None
    tasks: set[int] = set()
    for part in body.split(","):
        tok = part.strip()
        if tok.isdigit():
            tasks.add(int(tok))
        elif "-" in tok:
            left_s, right_s = tok.split("-", 1)
            if not (left_s.isdigit() and right_s.isdigit()):
                return None
            lo, hi = int(left_s), int(right_s)
            if hi < lo or (hi - lo) > 100_000:
                return None
            tasks.update(range(lo, hi + 1))
        else:
            return None
    return tasks


def _read_train_sacct_lines(run_dir: str, array_job_id: str) -> list[str]:
    """Query `sacct -j <array_job_id>` when available on PATH, else read host-written `<run_dir>/sacct.txt`."""
    from .submit import sanitized_subprocess_env

    sacct_bin = shutil.which("sacct")
    if sacct_bin:
        try:
            proc = subprocess.run(
                [sacct_bin, "-n", "-X", "-P", "-j", array_job_id, "-o", "JobID,State"],
                capture_output=True,
                text=True,
                env=sanitized_subprocess_env(),
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    sacct_txt = os.path.join(run_dir, "sacct.txt")
    if os.path.isfile(sacct_txt) and not os.path.islink(sacct_txt):
        try:
            with open(sacct_txt, encoding="utf-8", errors="replace") as fh:
                return fh.read().splitlines()
        except OSError:
            return []
    return []


def _inspect_train_array_sacct(
    run_dir: str,
    recs: list[dict[str, Any]],
    *,
    job_id: str | None = None,
    segments_planned: int = 1,
    confirm_queue_on_partial: bool = False,
) -> tuple[bool, bool, bool]:
    """Return `(whole_array_terminal, saw_cancelled, saw_non_completed_failure)` for the training Slurm array."""
    running_recs = [r for r in recs if r.get("status") == "running"]
    arr_ids: set[str] = set()
    if job_id and _DIGITS_RE.match(job_id):
        arr_ids.add(job_id)
    for r in running_recs:
        rjid = str(r.get("job_id") or "")
        if not _DIGITS_RE.match(rjid):
            return False, False, False
        arr_ids.add(rjid)
    if not arr_ids:
        for r in recs:
            rjid = str(r.get("job_id") or "")
            if _DIGITS_RE.match(rjid):
                arr_ids.add(rjid)
    if not arr_ids:
        return False, False, False

    need_count = max(1, int(segments_planned))
    saw_cancelled = False
    saw_failure = False

    for arr_jid in sorted(arr_ids):
        lines = _read_train_sacct_lines(run_dir, arr_jid)
        if not lines:
            return False, False, False
        sacct_tasks: set[int] = set()
        matched_rows = 0
        for line in lines:
            parts = line.strip().split("|")
            if len(parts) < 2:
                continue
            raw_id = parts[0].strip()
            if not raw_id or "." in raw_id:
                continue
            if raw_id != arr_jid and not raw_id.startswith(f"{arr_jid}_"):
                continue
            matched_rows += 1
            st_tok = (parts[1].strip().split() or [""])[0].rstrip("+").upper()
            if st_tok.startswith("CANCELLED"):
                saw_cancelled = True
            elif st_tok in _TRAIN_ARRAY_TERMINAL_STATES:
                if st_tok != "COMPLETED":
                    saw_failure = True
            else:
                return False, False, False

            if raw_id == arr_jid:
                sacct_tasks.update(range(1, need_count + 1))
            else:
                rest = raw_id[len(arr_jid) + 1 :]
                if rest.isdigit():
                    sacct_tasks.add(int(rest))
                elif rest.startswith("[") and rest.endswith("]"):
                    expanded = _expand_slurm_array_spec(rest[1:-1])
                    if expanded is None:
                        return False, False, False
                    sacct_tasks.update(expanded)
                else:
                    return False, False, False

        if matched_rows == 0:
            return False, False, False

        for r in running_recs:
            if str(r.get("job_id") or "") != arr_jid:
                continue
            tid_s = str(r.get("task_id") or "").split("_")[0]
            if not _DIGITS_RE.match(tid_s) or int(tid_s) not in sacct_tasks:
                return False, False, False

        done_disk = {
            int(str(r.get("task_id") or "").split("_")[0])
            for r in recs
            if str(r.get("job_id") or "") == arr_jid
            and r.get("status") != "running"
            and _DIGITS_RE.match(str(r.get("task_id") or "").split("_")[0])
        }
        covered = done_disk | sacct_tasks
        if not set(range(1, need_count + 1)).issubset(covered):
            if not (confirm_queue_on_partial and _is_train_array_queue_confirmed_empty(run_dir, arr_jid)):
                return False, False, False

    return True, saw_cancelled, saw_failure


def _reconcile_killed_running_segment(
    recs: list[dict[str, Any]],
    *,
    run_dir: str = "",
    job_id: str | None = None,
    segments_planned: int = 1,
) -> str | None:
    """Return `'cancelled'` / `'interrupted'` when killed `'running'` segments are terminal in `sacct` and no sibling task is queued/running."""
    if not any(r.get("status") == "running" for r in recs):
        return None
    all_term, saw_cancelled, _ = _inspect_train_array_sacct(
        run_dir,
        recs,
        job_id=job_id,
        segments_planned=segments_planned,
        confirm_queue_on_partial=True,
    )
    if not all_term:
        return None
    return "cancelled" if saw_cancelled else "interrupted"


def train_status(run_dir: str, *, site_config_path: str | None = None) -> dict[str, Any]:
    from .submit import check_trusted_run_dir

    d = check_trusted_run_dir(run_dir, site_config_path=site_config_path)
    plan = load_plan(d)
    sd = state_dir(d)
    recs = list_segment_records(d)
    for r in recs:
        r.pop("_file", None)
    job_id = None
    jp = os.path.join(d, JOBID_FILE)
    if os.path.isfile(jp) and not os.path.islink(jp):
        with open(jp, encoding="utf-8") as fh:
            job_id = fh.read().strip() or None
    last_progress = None
    for r in reversed(recs):
        if r.get("end_progress"):
            last_progress = r["end_progress"]
            break
    segs_planned = int(plan["resources"]["segments"])
    state = "prepared"
    if os.path.exists(os.path.join(sd, "COMPLETE")):
        state = "complete"
    elif os.path.exists(os.path.join(sd, "STOP")):
        state = "stopped"
    elif any(r.get("status") == "running" for r in recs):
        state = (
            _reconcile_killed_running_segment(
                recs,
                run_dir=d,
                job_id=job_id,
                segments_planned=segs_planned,
            )
            or "running"
        )
    elif recs:
        all_term, saw_canc, saw_fail = _inspect_train_array_sacct(
            d, recs, job_id=job_id, segments_planned=segs_planned
        )
        if all_term and saw_canc:
            state = "cancelled"
        elif all_term and saw_fail:
            state = "interrupted"
        else:
            state = "between segments"
    elif job_id:
        if job_id == "pending":
            state = "submission unconfirmed"
        else:
            all_term, saw_canc, saw_fail = _inspect_train_array_sacct(
                d, recs, job_id=job_id, segments_planned=segs_planned
            )
            if all_term and saw_canc:
                state = "cancelled"
            elif all_term and saw_fail:
                state = "interrupted"
            else:
                state = "submitted"
    return {
        "run_dir": d, "model": plan["model"], "digest": plan["digest"], "smoke": plan["smoke"], "state": state,
        "job_id": job_id, "epochs_planned": plan["schedule"]["epochs"], "segments_planned": segs_planned,
        "progress": last_progress, "segments": recs,
        "stop_reason": (_read_json(os.path.join(sd, "STOP")) or {}).get("reason"),
        "exports": sorted(n for n in os.listdir(os.path.join(d, "export")) if n.endswith(".tar"))
        if os.path.isdir(os.path.join(d, "export")) else [],
    }


_LOSS_RE = re.compile(r"loss[A-Za-z0-9_/]*'?\"?\s*[:=]\s*(?:tensor\()?([-+]?(?:[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|nan|inf))",
                      re.IGNORECASE)


def _losses_from_file(path: str) -> dict[int, float]:
    vals: dict[int, float] = {}
    if not os.path.isfile(path):
        return vals
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            step = re.search(r"\bStep (\d+): ", line)
            if step:
                metric = _LOSS_RE.search(line, step.end())
                vals[int(step.group(1))] = float(metric.group(1)) if metric else float("nan")
    return vals


def _losses_from_log(run_dir: str) -> dict[int, float]:
    return _losses_from_file(os.path.join(run_dir, EXPERIMENT_SUBDIR, "out.log"))


def _ranks_reporting_loss(run_dir: str, sd: str, *, max_step: int | None = None) -> int:
    import math

    seen_ranks: set[int] = set()
    r0 = _losses_from_log(run_dir)
    if any(math.isfinite(v) for s, v in r0.items() if max_step is None or 1 <= s <= max_step):
        seen_ranks.add(0)
    rl_dir = os.path.join(sd, "rank-losses")
    if os.path.isdir(rl_dir):
        for fn in os.listdir(rl_dir):
            m = re.fullmatch(r"rank(\d+)\.log", fn)
            if m:
                vals = _losses_from_file(os.path.join(rl_dir, fn))
                if any(math.isfinite(v) for s, v in vals.items() if max_step is None or 1 <= s <= max_step):
                    seen_ranks.add(int(m.group(1)))
    if os.path.isdir(sd):
        for fn in os.listdir(sd):
            m = re.fullmatch(r"rank(\d+)-.*\.log", fn)
            if m:
                vals = _losses_from_file(os.path.join(sd, fn))
                if any(math.isfinite(v) for s, v in vals.items() if max_step is None or 1 <= s <= max_step):
                    seen_ranks.add(int(m.group(1)))
    return len(seen_ranks)


def smoke_verify(run_dir: str) -> dict[str, Any]:
    """Evaluate stages S2-S4 from the job's records and write `smoke-report.json` (no user, host, job ID or path)."""
    import math

    from .submit import check_trusted_run_dir

    d = check_trusted_run_dir(run_dir)
    plan = load_plan(d)
    if not plan["smoke"]:
        raise ConfigError(f"{d} is not a smoke-test directory (prepared with `aimip train new`)", field="out")
    sd = state_dir(d)
    bpe = int(plan["schedule"]["batches_per_epoch"] or 0)
    recs = [r for r in list_segment_records(d) if r.get("status") != "skipped"]
    ok_recs = [r for r in recs if r.get("status") == "ok"]
    s2 = next((r for r in ok_recs if _batches(r.get("start_progress")) == 0), None)
    s3 = next((r for r in ok_recs if s2 is not None and r is not s2
               and _batches(r.get("start_progress")) == _batches(s2.get("end_progress"))), None)
    by_step = _losses_from_log(d)
    losses = [by_step[i] for i in range(1, bpe + 1) if i in by_step]
    resumed_losses = [by_step[i] for i in range(bpe + 1, 2 * bpe + 1) if i in by_step]
    s4 = _read_json(os.path.join(sd, "smoke-s4.json")) or {}
    w = s4.get("weights") or {}
    inf = s4.get("inference") or {}
    need = int(plan["resources"]["gpus_per_node"])

    def stage(passed: bool, values: dict[str, Any], ran: bool = True) -> dict[str, Any]:
        return {"result": ("passed" if passed else "failed") if ran else "not run", **values}

    gpus2 = (s2 or {}).get("gpus") or []
    s4_error = None
    if s4.get("timeout_seconds") == 0:
        s4_error = "insufficient allocation time to start S4"
    elif isinstance(s4.get("timeout_seconds"), int):
        step = s4.get("active_step")
        if step not in ("checkpoint export", "weight comparison", "forecast step"):
            step = "verification"
        s4_error = f"{step} did not finish within the {s4['timeout_seconds']}-second S4 limit"
    elif s4.get("error"):
        if "export_sha256" not in s4:
            s4_error = "checkpoint export failed (see private smoke-s4.json)"
        elif "weights" not in s4:
            s4_error = "weight comparison failed (see private smoke-s4.json)"
        else:
            s4_error = "inference failed (see private smoke-s4.json)"
    elif not s4:
        s4_error = "missing export and inference record"
    elif int(w.get("tensors_changed", 0)) <= 0:
        s4_error = "no trainable tensors changed"
    elif s4.get("export_num_batches_seen") != 2 * bpe:
        s4_error = "exported checkpoint has the wrong update count"
    elif plan.get("lora") and not (w.get("frozen_parameters_verified", 0) > 0):
        s4_error = "no frozen LoRA base parameters verified at export"
    elif plan["init"]["mode"] == "checkpoint" and not (w.get("base_parameters_checked", 0) > 0):
        s4_error = "no input checkpoint parameters verified at initialization"
    elif not inf.get("ok"):
        s4_error = "inference verification failed (see private smoke-s4.json)"
    s2_ranks_with_loss = _ranks_reporting_loss(d, sd, max_step=bpe)
    total_ranks_with_loss = _ranks_reporting_loss(d, sd)
    ranks_loss_ok = (s2_ranks_with_loss >= need) if plan["backend"] == "geoarches" else (s2_ranks_with_loss >= 1)
    stages = {
        "S2_first_segment": stage(
            bool(s2) and _batches(s2.get("end_progress")) == bpe and len(gpus2) >= need
            and len(losses) == bpe and all(math.isfinite(x) for x in losses) and ranks_loss_ok,
            {"updates": _batches((s2 or {}).get("end_progress")), "planned": bpe, "ranks": (s2 or {}).get("ranks"),
             "ranks_reporting_loss": s2_ranks_with_loss,
             "devices_seen": len(gpus2), "loss_values": len(losses),
             "first_loss": losses[0] if losses and math.isfinite(losses[0]) else None,
             "last_loss": losses[-1] if losses and math.isfinite(losses[-1]) else None,
             "all_losses_finite": bool(losses) and all(math.isfinite(x) for x in losses),
             "peak_mem_gb": [round(x / 1024.0, 2) for x in (s2 or {}).get("peak_mem_mib", [])],
             "s_per_update": round(s2["wall_seconds"] / max(1, bpe), 3) if s2 and s2.get("wall_seconds") else None},
            ran=s2 is not None),
        "S3_resume": stage(
            bool(s3) and _batches(s3.get("end_progress")) == 2 * bpe
            and len(resumed_losses) == bpe and all(math.isfinite(x) for x in resumed_losses),
            {"resumed_at": _batches((s3 or {}).get("start_progress")),
             "ended_at": _batches((s3 or {}).get("end_progress")), "planned_end": 2 * bpe},
            ran=s3 is not None),
        "S4_export_and_inference": stage(
            s4_error is None,
            {"export_sha256": s4.get("export_sha256"), "tensors_compared": w.get("tensors_compared"),
             "tensors_changed": w.get("tensors_changed"),
             "initial_checkpoint_parameters_verified": w.get("base_parameters_checked"),
             "frozen_parameters_verified": w.get("frozen_parameters_verified"),
             "inference_steps": inf.get("steps"), "inference_all_finite": inf.get("all_finite"),
             "executed_checkpoint_matches_export": inf.get("executed_matches_export"),
             "error": s4_error},
            ran=bool(s4)),
    }
    gpu_model = None
    if gpus2:
        m = re.match(r"GPU \d+: (.*)$", gpus2[0])
        gpu_model = m.group(1).strip() if m else None
    report = {
        "schema": "aimip-smoke-report v1",
        "lora": {k: plan["lora"][k] for k in ("rank", "alpha")} if plan.get("lora") else None,
        "aimip_version": __version__,
        "image_sha256": plan.get("image_sha256"),
        "image_variant": plan["resources"]["image_variant"],
        "trainer": plan.get("trainer_pin") or f"fme {plan['fme_version']}",
        "site_profile": plan["resources"]["site"],
        "gpu_model_reported": gpu_model,
        "devices_per_node": need,
        "ranks_reporting_loss": total_ranks_with_loss,
        "nodes": plan["resources"]["nodes"],
        "model": plan["model"],
        "init": plan["init"]["mode"],
        "initial_checkpoint_sha256": plan["init"]["checkpoint_sha256"],
        "data": "self-generated synthetic" if plan["data"]["train"]["kind"] == "synthetic" else "user-supplied",
        "plan_digest": plan["digest"],
        "stages": stages,
        "passed": all(s["result"] == "passed" for s in stages.values()),
    }
    _write_json(os.path.join(d, "smoke-report.json"), report)
    return report


def verify_submit_train(run_dir: str, script_path: str, prefix: str | None = None) -> str:
    """Host-submit gate (run inside the image by the wrapper, or directly on native installs)."""
    from .submit import _resolve_submit_prefix, check_trusted_run_dir

    d = check_trusted_run_dir(run_dir)
    plan = load_plan(d)
    pfx = prefix or _resolve_submit_prefix(None)
    check_train_job_script(script_path, d, pfx)
    verify_train_files(plan, script_path=script_path, check_data=True, check_checkpoint=True)
    _backend_python(plan)
    if plan.get("backend") == "samudra":
        from .train_backends import samudra as _samudra

        if _samudra.resolve_samudra24_python(plan.get("backend_extra")) is None:
            raise ConfigError(
                f"{plan['model']} requires the 2024 training environment (venv-samudra24 or AIMIP_SAMUDRA24_PYTHON); "
                "run `bash install/train-samudra24.sh --data-dir $AIMIP_DATA`."
            )
    return plan["digest"]


_SBATCH_AMBIGUOUS_TOKENS: tuple[str, ...] = (
    "socket",
    "timed out",
    "timeout",
    "connection",
    "reset by peer",
    "broken pipe",
    "unable to contact",
    "slurm_receive_msg",
    "slurm_send",
    "transport endpoint",
    "zero bytes",
    "communication",
    "temporarily unavailable",
    "try again",
    "eof",
)
_SBATCH_DEFINITE_REJECTION_TOKENS: tuple[str, ...] = (
    "invalid account",
    "invalid partition",
    "invalid qos",
    "invalid feature",
    "invalid constraint",
    "invalid generic resource",
    "invalid gres",
    "invalid argument",
    "invalid directive",
    "invalid time",
    "invalid node",
    "invalid memory",
    "invalid trackable",
    "invalid tres",
    "invalid reservation",
    "unrecognized option",
    "unknown option",
    "ambiguous option",
    "option requires an argument",
    "requested node configuration is not available",
    "time limit specification required",
    "job violates accounting",
    "qos not permitted",
    "account not permitted",
    "group not permitted",
    "partition not permitted",
    "access/permission denied",
    "association",
    "memory specification",
    "explicit memory request",
    "cpu count per node",
    "processor count",
    "gres specification",
    "tres specification",
)


def _is_definite_sbatch_rejection(detail: str) -> bool:
    """Return True only when *detail* is an unambiguous pre-acceptance validation/policy rejection."""
    low = (detail or "").strip().lower()
    if not low:
        return False
    if any(tok in low for tok in _SBATCH_AMBIGUOUS_TOKENS):
        return False
    return any(tok in low for tok in _SBATCH_DEFINITE_REJECTION_TOKENS)


def submit_train(run_dir: str, prefix: str | None = None) -> dict[str, Any]:
    """Native-install submit: private copy, both checks, `sbatch --parsable`. Container installs submit through
    the host wrapper (`aimip train submit` never reaches this code there)."""
    from .submit import _resolve_submit_prefix, check_trusted_run_dir, sanitized_subprocess_env, write_in_trusted_dir

    d = check_trusted_run_dir(run_dir)
    script = os.path.join(d, SCRIPT_FILE)
    if not os.path.isfile(script) or os.path.islink(script):
        raise ConfigError(f"Missing or invalid {SCRIPT_FILE}: prepare the directory with aimip train new first.")
    sbatch = shutil.which("sbatch")
    if sbatch is None:
        raise ConfigError("sbatch not found: run `aimip train submit` on a Slurm login node (host side)")
    pfx = prefix or _resolve_submit_prefix(None)
    lock_path = os.path.join(d, ".train-submit.lock")
    if os.path.islink(lock_path):
        raise ValidationError(f"refusing symlinked {lock_path}")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        if os.path.lexists(os.path.join(d, JOBID_FILE)):
            raise ConfigError(f"{JOBID_FILE} exists. Check Slurm for an accepted job before retrying.")
        priv = tempfile.mkdtemp(prefix="aimip-train-submit.")
        try:
            os.chmod(priv, 0o700)
            copy = os.path.join(priv, SCRIPT_FILE)
            try:
                shutil.copyfile(script, copy)
            except OSError as exc:
                raise ConfigError(f"Cannot copy {SCRIPT_FILE} for verification: {exc.strerror}") from exc
            os.chmod(copy, 0o400)
            digest = verify_submit_train(d, copy, pfx)
            jobid_path = os.path.join(d, JOBID_FILE)
            write_in_trusted_dir(d, JOBID_FILE, "pending")
            try:
                res = subprocess.run([sbatch, "--parsable", copy], capture_output=True, text=True,
                                     env=sanitized_subprocess_env(), timeout=120, check=False)
            except subprocess.TimeoutExpired as exc:
                raise ExecutionError(
                    "sbatch timed out after 120s (keeping train-job.id=pending to prevent duplicate submission; "
                    "check `squeue` / `sacct` before retrying)."
                ) from exc
            except OSError as exc:
                try:
                    if not os.path.islink(jobid_path):
                        os.unlink(jobid_path)
                except OSError:
                    pass
                raise ConfigError(f"sbatch failed: {exc}") from exc
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()
                if 0 < res.returncode < 128 and _is_definite_sbatch_rejection(detail):
                    try:
                        if not os.path.islink(jobid_path):
                            os.unlink(jobid_path)
                    except OSError:
                        pass
                    raise ConfigError(f"sbatch failed: {detail}")
                shown = detail if detail else f"exit status {res.returncode}"
                raise ExecutionError(
                    f"sbatch returned an uncertain transport error or unconfirmed exit ({shown}); "
                    f"keeping {JOBID_FILE}=pending to prevent duplicate submission "
                    "(check `squeue` / `sacct` before retrying)."
                )
            jid = res.stdout.strip().split(";")[0].strip()
            if not _DIGITS_RE.match(jid):
                raise ExecutionError(
                    f"sbatch returned a non-numeric job ID ({res.stdout.strip()!r}); "
                    f"keeping {JOBID_FILE}=pending — check `squeue` / `sacct` before retrying."
                )
            write_in_trusted_dir(d, JOBID_FILE, jid)
        finally:
            shutil.rmtree(priv, ignore_errors=True)
    plan = load_plan(d)
    return {"run_dir": d, "job_id": jid, "digest": digest, "segments": plan["resources"]["segments"]}


# Files a wrapper-side trusted check covers in addition to the inference list (kept here for the tests).
TRAIN_TRUSTED_FILES = (PLAN_FILE, CONFIG_FILE, SCRIPT_FILE, JOBID_FILE)


if __name__ == "__main__":
    _ensure_writable_home()
    if sys.argv[1:2] == ["--smoke-forecast"]:
        sys.exit(_smoke_forecast_cli(sys.argv[2:]))
    if len(sys.argv) == 3 and sys.argv[1] in ("--smoke-finalize", "--smoke-data"):
        from .submit import check_trusted_run_dir

        plan = load_plan(check_trusted_run_dir(sys.argv[2]))
        if not plan["smoke"]:
            sys.exit("S4 requires a training smoke plan.")
        masked_cli_env = _plan_gpu_env(plan, os.environ)
        os.environ.clear()
        os.environ.update(masked_cli_env)
        if sys.argv[1] == "--smoke-data":
            backend = train_backend(plan["backend"])
            summary = backend.write_synthetic(plan, os.path.join(plan["run_dir"], "smoke-data"))
            _write_json(os.path.join(state_dir(plan["run_dir"]), "smoke-data.json"), summary)
        else:
            with training_fme(plan["fme_version"], plan["model"]):
                smoke_finalize(plan)
        sys.exit(0)
    try:
        _train_rank(sys.argv[1])
    except (OSError, RuntimeError, ImportError, ConfigError, ExecutionError) as exc:
        print(f"Training rank failed: {exc}", file=sys.stderr)
        if load_plan(os.path.dirname(sys.argv[1]))["resources"]["image_variant"].startswith("rocm-"):
            print("On LUMI check the HIP torch build, rocFFT, torch-harmonics 0.8.0 and RCCL for multi-GCD jobs.",
                  file=sys.stderr)
        sys.exit(1)
