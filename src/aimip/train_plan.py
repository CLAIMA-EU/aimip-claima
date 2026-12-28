"""`aimip train new` / `aimip train smoke new`: training plan, strict fme config, `train.sbatch` and its gate.

Uncoupled fme 2026.5.1 models use one node, with ranks started inside one container.
Nothing here imports torch at module import; only `--lora` (which must read the published checkpoint's
stepper configuration) imports torch lazily.

Run directory layout written here:
    <run>/train-plan.json      plan + digest (binds config bytes, job-script bytes, checkpoint and data list)
    <run>/train-config.yaml    the complete fme TrainConfig, parsed strictly by fme (dacite strict=True)
    <run>/train.sbatch         `# aimip-train-generated v1`, checked by `check_train_job_script` and its bash twin
Created later by the job: <run>/train/ (fme experiment_dir), <run>/train-state/ (segment records, markers).
"""

from __future__ import annotations

import copy
import datetime
import fnmatch
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from . import __version__
from .errors import ConfigError, RegistryError, ValidationError

if TYPE_CHECKING:
    from .registry import ModelSpec

PLAN_SCHEMA = "aimip-train-plan v1"
SCRIPT_HEADER = "# aimip-train-generated v1"
PLAN_FILE = "train-plan.json"
CONFIG_FILE = "train-config.yaml"
SCRIPT_FILE = "train.sbatch"
JOBID_FILE = "train-job.id"
STATE_DIR = "train-state"
EXPERIMENT_SUBDIR = "train"

TRAIN_RUN_FILES: tuple[str, ...] = (PLAN_FILE, CONFIG_FILE, SCRIPT_FILE, JOBID_FILE, ".train-submit.lock")

# Registry family -> installed training backend. fme keeps its established coordinator.
TRAIN_BACKENDS = {
    "fme": "fme",
    "arches": "arches",
    "geoarches": "geoarches",
    "md": "md",
    "e2s-dlesym": "dlesym",
    "samudra": "samudra",
    "camulator": "credit",
    "sdyff": "sdyff",
    "cbottle": "cbottle",
}


def train_backend(family: str):
    from importlib import import_module

    name = TRAIN_BACKENDS.get(family)
    if name is None:
        raise ConfigError(f"No training backend for registry family {family!r}.", field="model")
    if name == "fme":
        return None
    module = f"{__package__}.train_backends.{name}"
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise
        raise ConfigError(f"Training backend {name} is not installed.", field="model") from exc

# Phase-1 models. `lora`: the network type declares native LoRA fields in fme 2026.5.1
# (NoiseConditionedSFNO or LocalNet).
# `loss`: fme loss type of the published recipe family (EnsembleLoss for the stochastic CRPS models,
# MSE for the deterministic SFNO models).
TRAIN_MODELS: dict[str, dict[str, Any]] = {
    "ace2-era5": {"lora": False, "loss": "MSE", "network": "SphericalFourierNeuralOperatorNet"},
    "ace2-shield": {"lora": False, "loss": "MSE", "network": "SphericalFourierNeuralOperatorNet"},
    "ace2-eamv3": {"lora": False, "loss": "MSE", "network": "SphericalFourierNeuralOperatorNet"},
    "ace2-som": {"lora": False, "loss": "MSE", "network": "SphericalFourierNeuralOperatorNet + slab ocean"},
    "ace2s-shield-plus": {"lora": True, "loss": "EnsembleLoss", "network": "NoiseConditionedSFNO"},
    "hiro-ace": {"lora": True, "loss": "EnsembleLoss", "network": "NoiseConditionedSFNO"},
    "ace2s": {"lora": True, "loss": "EnsembleLoss", "network": "NoiseConditionedSFNO"},
}

COUPLED_MODELS = {"samudrace-cm4": "2026.5.1", "samudrace-e3smv3": "2026.10.0"}
# SHiELD+ one-step-pre-train-config-full.yaml and ACE2S-X-SHiELD fine-tune-xshield.yaml.
# The latter increases the precipitation weight from 0.5 to 5. ACE2S of HiRO-ACE (`ace2s`, `hiro-ace`):
# ai2cm/ace@82aa5536 configs/experiments/2025-11-15-ace2s-x-shield/train-x-shield-multi-step-fine-tuning.yaml,
# whose stepper matches the released ACE2S.ckpt (PRATEsfc 0.5).
_PRECIP_LOSS_WEIGHTS = {"ace2s-shield-plus": 0.5, "hiro-acev2": 5.0, "ace2s": 0.5, "hiro-ace": 0.5}
# X-SHiELD multi-step tuning recipes: global batch 8, train_loader.time_buffer 1.
_XSHIELD_TUNING = {"hiro-acev2", "ace2s", "hiro-ace"}
_PAPER_BATCHES = {
    "ace2-era5": (16, 128),
    "ace2-som": (16, 32),
    "ace2-shield": (16, 128),
    "ace2s-shield-plus": (8, 32),
    "hiro-acev2": (8, 64),
    "ace2s": (8, 64),
    "hiro-ace": (8, 64),
}
_SHIELD_LOSS_WEIGHTS = {
    "air_temperature_0": 0.5, "air_temperature_1": 0.5, "eastward_wind_0": 0.5,
    "northward_wind_0": 0.5, "specific_total_water_0": 0.5, "specific_total_water_1": 0.25,
    "specific_total_water_2": 0.5, "h500": 10.0, "TMP850": 5.0, "Q2m": 0.5,
    "DLWRFsfc": 2.0, "ULWRFsfc": 5.0, "USWRFsfc": 2.0, "DSWRFsfc": 2.0,
    "USWRFtoa": 2.0, "tendency_of_total_water_path_due_to_advection": 0.5, "PRESsfc": 3.0,
}
_ADDITIONAL_FME = {
    "hiro-acev2": {"lora": True, "loss": "EnsembleLoss", "network": "NoiseConditionedSFNO"},
    **{name: {"lora": False, "loss": "EnsembleLoss" if name.endswith("e3smv3") else "MSE",
              "network": "Coupled atmosphere and Samudra ocean"} for name in COUPLED_MODELS},
}


def check_train_model_name(model: str) -> None:
    from .validators import validate_model_name

    validate_model_name(model)
    if model.startswith("neuralgcm-"):
        raise ValidationError(f"{model}: the released NeuralGCM reference trainer requires private Google modules.",
                              field="model")
    if model == "dlesym-v1.1":
        raise ValidationError(f"{model}: no public ensemble CRPS training recipe for this release.", field="model")
    if model == "samudrace2-cm4":
        raise ValidationError(f"{model}: aimip train does not support this model yet (fme 2026.12.0).", field="model")


@contextmanager
def training_fme(version: str, model: str):
    """Select the overlay before importing schema or checkpoint classes."""
    if version != "2026.10.0":
        yield
        return
    import sys
    from .runner import _activate_and_verify_fme_runtime, _evict_overlay_modules

    _, directory, inserted = _activate_and_verify_fme_runtime(version, model_name=model, fme_module="train")
    try:
        yield
    finally:
        if inserted:
            sys.path.remove(directory)
            _evict_overlay_modules(only_under=directory)

# Measured A100-80GB training seconds per sample (batch 1, 2 forward steps, synthetic batches, data loading not
# included), measured on Levante in November 2026.
MEASURED_A100_S_PER_SAMPLE: dict[str, float] = {"ace2-era5": 0.46, "ace2-shield": 0.455, "ace2s-shield-plus": 0.754}

SMOKE_DEFAULTS: dict[str, Any] = {
    "epochs": 2,
    "segment_epochs": 1,
    "segments": 2,
    "batches_per_epoch": 5,
    "n_forward_steps": 2,
    "lr": 1.0e-5,
    "seed": 0,
    "time": "00:30:00",
    "synthetic_train_steps": 24,
    "synthetic_valid_steps": 12,
}

_SBATCH_VAL_RE = re.compile(r"\A[A-Za-z0-9._/:%@+-]+\Z")
_SAFE_PATH_RE = re.compile(r"\A/[A-Za-z0-9._/+-]*\Z")
_TIME_STR_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}(T[0-9]{2}(:[0-9]{2}(:[0-9]{2})?)?)?\Z")
_TRAIN_SBATCH_KEYS: frozenset[str] = frozenset(
    {
        "job-name", "partition", "account", "qos", "nodes", "ntasks-per-node", "gres", "gpus-per-node",
        "cpus-per-task", "mem", "time", "constraint", "reservation", "array", "signal", "output", "error",
    }
)


# ----------------------------------------------------------------------------- helpers


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def plan_digest(plan: dict[str, Any]) -> str:
    body = {k: v for k, v in plan.items() if k != "digest"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_safe_path(path: str, label: str) -> str:
    if not isinstance(path, str) or not _SAFE_PATH_RE.match(path) or ".." in path.split("/"):
        raise ValidationError(f"{label}: unsafe or relative path {path!r}", field=label)
    return path.rstrip("/") or "/"


def parse_lora(raw: str | None) -> dict[str, Any] | None:
    """`--lora RANK[:ALPHA]` -> {"rank": int, "alpha": float}."""
    if raw is None:
        return None
    m = re.fullmatch(r"([0-9]{1,4})(?::([0-9]+(?:\.[0-9]+)?))?", raw.strip())
    if not m:
        raise ValidationError(f"--lora must be RANK or RANK:ALPHA, got {raw!r}", field="lora")
    rank = int(m.group(1))
    if not 1 <= rank <= 1024:
        raise ValidationError("--lora rank must be in [1, 1024]", field="lora")
    alpha = float(m.group(2)) if m.group(2) is not None else float(rank)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValidationError("--lora alpha must be finite and positive", field="lora")
    return {"rank": rank, "alpha": alpha}


def _mem_times(mem: str, factor: int) -> str:
    m = re.fullmatch(r"([0-9]+)([KMGT]?)", mem)
    if not m:
        raise ValidationError(f"cannot scale memory value {mem!r}", field="mem")
    return f"{int(m.group(1)) * factor}{m.group(2)}"


def walltime_seconds(value: str) -> int:
    from .site_config import parse_slurm_walltime_seconds

    return parse_slurm_walltime_seconds(value)


def list_data_files(path: str, pattern: str, *, hash_content: bool = False) -> dict[str, Any]:
    """File list of a training data directory: names, sizes (files) and optional content sha256."""
    def raise_walk_error(error: OSError) -> None:
        raise error

    entries: list[list[Any]] = []
    for name in sorted(os.listdir(path)):
        if not fnmatch.fnmatch(name, pattern):
            continue
        full = os.path.join(path, name)
        if os.path.islink(full):
            raise ValidationError(f"refusing a symlinked data entry: {full}", field="data")
        if os.path.isfile(full):
            row: list[Any] = [name, os.path.getsize(full)]
            if hash_content:
                row.append(sha256_file(full))
            entries.append(row)
        elif os.path.isdir(full):
            if not hash_content:
                entries.append([name, -1])
                continue
            digest = hashlib.sha256()
            total_size = 0
            for parent, dirs, files in os.walk(full, onerror=raise_walk_error):
                dirs.sort()
                for item in dirs + sorted(files):
                    child = os.path.join(parent, item)
                    if os.path.islink(child):
                        raise ValidationError(f"refusing a symlinked data entry: {child}", field="data")
                    if item in dirs:
                        continue
                    if not os.path.isfile(child):
                        raise ValidationError(f"not a regular data file: {child}", field="data")
                    size = os.path.getsize(child)
                    digest.update(canonical_json([os.path.relpath(child, full), size, sha256_file(child)]).encode())
                    total_size += size
            entries.append([name, total_size, digest.hexdigest()])
    if not entries:
        raise ConfigError(f"no data files matching {pattern!r} in {path}", field="data")
    return {
        "entries": entries,
        "list_sha256": sha256_bytes(canonical_json(entries).encode("utf-8")),
        "content_hashed": bool(hash_content),
    }


# ----------------------------------------------------------------------------- fme config builder


def _training_mount(path: str, *, writable: bool, extra_binds: tuple[str, ...] | list[str] = ()) -> str:
    """Check the actual mounts of installed jobs after normal site path validation."""
    run_root = os.environ.get("AIMIP_DEFAULT_OUT_ROOT")
    if not run_root or not os.environ.get("AIMIP_HOME"):
        return path  # Standalone CLI uses the site validators.
    roots = [run_root]
    if not writable:
        roots.append(os.environ.get("AIMIP_DATA", ""))
        roots.extend(re.split(r"[\s:]+", os.environ.get("AIMIP_EXTRA_RO_BINDS", "")))
        roots.extend(extra_binds)
    resolved = os.path.realpath(path)
    for root in filter(None, roots):
        physical = os.path.realpath(root)
        if os.path.commonpath((resolved, physical)) == physical:
            return path
    allowed = (
        "the caller's run root"
        if writable
        else "the run root, AIMIP_DATA, site extra_ro_binds, or train-site container.extra_binds"
    )
    raise ValidationError(f"Training path {path} must be under {allowed}.")


def _dataset_block(d: dict[str, Any]) -> dict[str, Any]:
    block: dict[str, Any] = {"data_path": d["path"], "file_pattern": d["file_pattern"], "engine": d["engine"]}
    subset = d.get("subset")
    if subset:
        block["subset"] = {k: subset[k] for k in ("start_time", "stop_time") if subset.get(k)}
    return block


def build_fme_train_config(plan: dict[str, Any]) -> dict[str, Any]:
    """Deterministic fme 2026.5.1 `TrainConfig` dict from a plan (no user string reaches a path field
    except the validated data/checkpoint paths stored in the plan)."""
    sch = plan["schedule"]
    run_dir = plan["run_dir"]
    ckpt = plan["init"]["checkpoint_path"]
    lora = plan.get("lora")
    if "scratch_stepper" in plan:
        stepper = copy.deepcopy(plan["scratch_stepper"])
    elif lora:
        stepper = copy.deepcopy(lora["stepper_config"])
    else:
        stepper = {"checkpoint_path": ckpt}
    param_init: dict[str, Any] = {}
    if plan["init"]["mode"] == "checkpoint":
        param_init["weights_path"] = ckpt
        if lora:
            param_init["parameters"] = [{"frozen": {"exclude": ["*lora*"]}}]
    train_loader: dict[str, Any] = {
        "dataset": _dataset_block(plan["data"]["train"]),
        "batch_size": sch["batch_size"],
        "num_data_workers": sch["num_data_workers"],
    }
    if sch.get("batches_per_epoch"):
        updates_per_sample = 1 + sch.get("train_time_buffer", 0)
        train_loader["sample_with_replacement"] = (sch["batches_per_epoch"] // updates_per_sample) * sch["batch_size"]
    cfg: dict[str, Any] = {
        "experiment_dir": f"{run_dir}/{EXPERIMENT_SUBDIR}",
        "save_checkpoint": True,
        "max_epochs": sch["epochs"],
        "segment_epochs": sch["segment_epochs"],
        "checkpoint_every_n_batches": sch["checkpoint_every_n_batches"],
        "log_train_every_n_batches": sch["log_train_every_n_batches"],
        "train_evaluation_samples": sch["train_evaluation_samples"],
        "evaluate_before_training": False,
        "seed": sch["seed"],
        "inference": None,
        "logging": {"log_to_screen": True, "log_to_file": True, "log_to_wandb": False},
        "stepper": stepper,
        "stepper_training": {
            "n_forward_steps": sch["n_forward_steps"],
            "loss": {"type": sch["loss"]},
            "parameter_init": param_init,
        },
        "optimization": {
            "optimizer_type": "AdamW",
            "lr": sch["lr"],
            "enable_automatic_mixed_precision": bool(sch["amp"]),
        },
        "train_loader": train_loader,
        "validation_loader": {
            "dataset": _dataset_block(plan["data"]["valid"]),
            "batch_size": sch["batch_size"],
            "num_data_workers": sch["num_data_workers"],
        },
    }
    if "loss_weights" in sch:
        cfg["stepper_training"]["loss"].update(kwargs=sch["loss_kwargs"], weights=sch["loss_weights"])
        cfg["ema"] = {"decay": sch["ema_decay"]}
        cfg["validate_using_ema"] = sch["validate_using_ema"]
        cfg["optimization"]["use_gradient_accumulation"] = sch["use_gradient_accumulation"]
    if "optimizer_kwargs" in sch:
        cfg["optimization"]["kwargs"] = dict(sch["optimizer_kwargs"])
        cfg["validation_loader"]["batch_size"] = sch["validation_batch_size"]
        cfg["evaluate_before_training"] = sch["evaluate_before_training"]
        if sch.get("valid_stride"):
            cfg["validation_loader"]["dataset"].setdefault("subset", {})["step"] = sch["valid_stride"]
        if sch.get("train_time_buffer"):
            cfg["train_loader"]["time_buffer"] = sch["train_time_buffer"]
        if sch["num_data_workers"]:
            cfg["train_loader"]["prefetch_factor"] = 4
            cfg["validation_loader"]["num_data_workers"] = sch["num_data_workers"]
            cfg["validation_loader"]["prefetch_factor"] = 2 if plan["model"] == "hiro-acev2" else 4
        if sch.get("forward_outcomes"):
            cfg["stepper_training"]["n_forward_steps"] = {"outcomes": sch["forward_outcomes"]}
    if plan.get("smoke"):
        cfg["validation_loader"]["sample_with_replacement"] = sch["batch_size"]
    if "n_ensemble" in sch:
        cfg["stepper_training"]["n_ensemble"] = sch["n_ensemble"]
        cfg["stepper_training"]["optimize_last_step_only"] = sch["optimize_last_step_only"]
    if plan["model"] in COUPLED_MODELS:
        from .train_backends.fme_coupled import configure
        configure(cfg, plan)
    if plan["fme_version"] == "2026.10.0":
        cfg["validation"] = {"loader": cfg.pop("validation_loader")}
        cfg["inference"] = []
    return cfg


def render_train_config(plan: dict[str, Any]) -> str:
    import yaml

    header = (
        f"# aimip-train config for {plan['model']}; generated, do not edit: "
        "the job checks these bytes against train-plan.json\n"
    )
    config = build_fme_train_config(plan) if plan["backend"] == "fme" else plan["backend_extra"]
    return header + yaml.safe_dump(config, sort_keys=True, default_flow_style=False)


# ----------------------------------------------------------------------------- job script


def render_train_sbatch(plan: dict[str, Any]) -> str:
    r = plan["resources"]
    d = plan["run_dir"]
    lines = ["#!/bin/bash", SCRIPT_HEADER, f"#SBATCH --job-name={r['job_name']}"]
    for key in ("partition", "account", "qos"):
        if r.get(key):
            lines.append(f"#SBATCH --{key}={r[key]}")
    lines.append(f"#SBATCH --nodes={r['nodes']}")
    lines.append("#SBATCH --ntasks-per-node=1")
    if r["gpu_request"] == "gres":
        lines.append(f"#SBATCH --gres={r['gres']}")
    else:
        alloc_gpus = r.get("charged_devices_per_node", r["gpus_per_node"]) if r.get("exclusive") else r["gpus_per_node"]
        lines.append(f"#SBATCH --gpus-per-node={alloc_gpus}")
    lines.append(f"#SBATCH --cpus-per-task={r['cpus_per_task']}")
    if r.get("hint_nomultithread"):
        lines.append("#SBATCH --hint=nomultithread")
    if r.get("mem"):
        lines.append(f"#SBATCH --mem={r['mem']}")
    lines.append(f"#SBATCH --time={r['time']}")
    if r.get("exclusive"):
        lines.append("#SBATCH --exclusive")
    for key in ("constraint", "reservation"):
        if r.get(key):
            lines.append(f"#SBATCH --{key}={r[key]}")
    lines.append(f"#SBATCH --array=1-{r['segments']}%1")
    lines.append(f"#SBATCH --signal=B:TERM@{r['signal_grace_seconds']}")
    lines.append(f"#SBATCH --output={d}/slurm-%A_%a.out")
    lines.append(f"#SBATCH --error={d}/slurm-%A_%a.err")
    lines.append("")
    lines.append("set -euo pipefail")
    lines.append(f'exec "{r["wrapper"]}" exec-train "{d}"')
    return "\n".join(lines) + "\n"


def check_train_job_script(script_path: str, run_dir: str, prefix: str) -> None:
    """Validate a `# aimip-train-generated v1` job script. Twin of `check_train_job_script` in
    container/aimip-wrapper.in; both are run over tests/wrapper/train_gate_cases.json."""
    d = _check_safe_path(run_dir, "run directory")
    norm_prefix = _check_safe_path(prefix, "install prefix")
    want_exec = f'exec "{norm_prefix}/bin/aimip" exec-train "{d}"'
    try:
        with open(script_path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        raise ConfigError(f"cannot read {script_path}: {exc}") from exc
    if b"\x00" in raw:
        raise ValidationError(f"{script_path} contains NUL bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"{script_path} is not valid UTF-8") from exc
    if not text:
        lines: list[str] = []
    elif text.endswith("\n"):
        lines = text[:-1].split("\n")
    else:
        lines = text.split("\n")

    execs = 0
    for idx, line in enumerate(lines, start=1):
        if idx == 1:
            if line != "#!/bin/bash":
                raise ValidationError("line 1 must be #!/bin/bash")
            continue
        if idx == 2:
            if line != SCRIPT_HEADER:
                raise ValidationError(f"{script_path} is not an aimip training script")
            continue
        if line in ("", "set -euo pipefail", "#SBATCH --hint=nomultithread", "#SBATCH --exclusive"):
            continue
        if line.startswith("#SBATCH --"):
            rest = line[len("#SBATCH --"):]
            if "=" not in rest:
                raise ValidationError(f"unexpected #SBATCH line: {line}")
            key, val = rest.split("=", 1)
            if not val or ".." in val or not _SBATCH_VAL_RE.match(val):
                raise ValidationError(f"unexpected #SBATCH value: {line}")
            if key not in _TRAIN_SBATCH_KEYS:
                raise ValidationError(f"unexpected #SBATCH line: {line}")
            if key in ("nodes", "ntasks-per-node") and not val.isdigit():
                raise ValidationError(f"unexpected #SBATCH value: {line}")
            if key == "array":
                m = re.fullmatch(r"1-([0-9]+)%1", val)
                if not m:
                    raise ValidationError(f"#SBATCH --array must be 1-K%1: {line}")
            if key == "signal" and not re.fullmatch(r"B:TERM@[0-9]+", val):
                raise ValidationError(f"#SBATCH --signal must be B:TERM@<seconds>: {line}")
            if key == "output" and val != f"{d}/slurm-%A_%a.out":
                raise ValidationError(f"slurm log must be {d}/slurm-%A_%a.out: {line}")
            if key == "error" and val != f"{d}/slurm-%A_%a.err":
                raise ValidationError(f"slurm log must be {d}/slurm-%A_%a.err: {line}")
            continue
        if line == want_exec:
            execs += 1
            continue
        raise ValidationError(f"{script_path} has an unexpected line: {line}")
    if execs != 1:
        raise ValidationError(f"{script_path} must have exactly one exec-train line")
    try:
        names = os.listdir(d)
    except OSError:
        names = []
    for name in names:
        if re.fullmatch(r"slurm-.*_.*\.(out|err)", name):
            full = os.path.join(d, name)
            if os.path.islink(full):
                raise ValidationError(f"refusing symlinked slurm log: {full}")
            if os.path.isdir(full):
                raise ValidationError(f"slurm log destination is a directory: {full}")


# ----------------------------------------------------------------------------- planning


def _resolve_resources(
    site: dict[str, Any], *, gpus: int, nodes: int, time: str | None, segments: int, model: str,
    wrapper: str, job_name: str | None,
) -> dict[str, Any]:
    from .train_site import require_job_ready
    from .validators import validate_slurm_time, validate_slurm_token

    require_job_ready(site)
    if site["accelerator"] == "rocm":
        from .train_site import site_check

        if not site_check(site)["ok"]:
            raise ConfigError("LUMI needs a matching native installation: install-native.sh --site lumi --torch rocm. "
                              "Run aimip train site check before preparing the job.", field="train_site")
    slurm = site["slurm"]
    per_node = site["gpu"]["per_node"]
    if nodes != 1:
        raise ValidationError("Phase 1 trains on one node only (--nodes 1)", field="nodes")
    if nodes > slurm["max_nodes"]:
        raise ValidationError(f"--nodes {nodes} exceeds the profile's max_nodes {slurm['max_nodes']}", field="nodes")
    if not 1 <= gpus <= per_node:
        raise ValidationError(f"--gpus must be in [1, {per_node}] on {site['site']}", field="gpus")
    if not 1 <= segments <= slurm["max_segments"]:
        raise ValidationError(f"--segments must be in [1, {slurm['max_segments']}]", field="segments")
    eff_time = validate_slurm_time(time or slurm["max_time"])
    if walltime_seconds(eff_time) > walltime_seconds(slurm["max_time"]):
        raise ValidationError(f"--time {eff_time} exceeds the profile's max_time {slurm['max_time']}", field="time")
    # Exclusive sites schedule whole nodes in Slurm while launching the trainer on the first `gpus` devices only.
    alloc_gpus = per_node if slurm["exclusive"] else gpus
    if slurm["mem_per_gpu"] == "":
        mem = ""
    elif slurm["mem_per_gpu"] == "0":
        mem = "0"
    else:
        mem = _mem_times(slurm["mem_per_gpu"], alloc_gpus)
    res: dict[str, Any] = {
        "site": site["site"],
        "job_name": validate_slurm_token(job_name or f"aimip-train-{model}", "--job-name"),
        "partition": slurm["partition"],
        "account": slurm["account"],
        "qos": slurm["qos"],
        "nodes": nodes,
        "gpus_per_node": gpus,
        "gpu_request": slurm["gpu_request"],
        "gres": slurm["gres_template"].replace("{n}", str(alloc_gpus)) if slurm["gpu_request"] == "gres" else "",
        "cpus_per_task": slurm["cpus_per_gpu"] * alloc_gpus,
        "mem": mem,
        "time": eff_time,
        "exclusive": bool(slurm["exclusive"]),
        "hint_nomultithread": bool(slurm["hint_nomultithread"]),
        "constraint": slurm["constraint"],
        "reservation": slurm["reservation"],
        "segments": segments,
        "signal_grace_seconds": slurm["signal_grace_seconds"],
        "wrapper": wrapper,
        "gpu_model": site["gpu"]["model"],
        "charged_devices_per_node": alloc_gpus,
        "device_select": site["launch"]["device_select"],
        "image_variant": site["image_variant"],
        "container": {
            "gpu_flag": site["container"]["gpu_flag"],
            "unpack_once_per_node": bool(site["container"]["unpack_once_per_node"]),
            "extra_binds": list(site["container"]["extra_binds"]),
        },
    }
    return res


def _time_bound(value: str, *, upper: bool) -> str:
    template = "0000-00-00T23:59:59" if upper else "0000-00-00T00:00:00"
    return value + template[len(value):]


@contextmanager
def _with_site_extra_binds(extra_binds: tuple[str, ...] | list[str]):
    if not extra_binds:
        yield
        return
    prev = os.environ.get("AIMIP_EXTRA_RO_BINDS")
    merged = " ".join(filter(None, [prev or "", *extra_binds]))
    os.environ["AIMIP_EXTRA_RO_BINDS"] = merged
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("AIMIP_EXTRA_RO_BINDS", None)
        else:
            os.environ["AIMIP_EXTRA_RO_BINDS"] = prev


def _data_spec(path: str | None, pattern: str, engine: str, start: str | None, stop: str | None,
               *, label: str, hash_content: bool, paired: bool = False,
               extra_binds: tuple[str, ...] | list[str] = ()) -> dict[str, Any]:
    from .validators import validate_visible_input_path

    if path is None:
        raise ConfigError(f"--{label} DIR is required", field=label)
    with _with_site_extra_binds(extra_binds):
        vis = validate_visible_input_path(path, label=f"--{label}")
    vpath = _training_mount(vis, writable=False, extra_binds=extra_binds)
    if not os.path.isdir(vpath) or os.path.islink(vpath):
        raise ConfigError(f"--{label} must be an existing directory: {vpath}", field=label)
    if engine not in ("netcdf4", "h5netcdf", "zarr"):
        raise ValidationError("--engine must be netcdf4, h5netcdf or zarr", field="engine")
    if not re.fullmatch(r"[A-Za-z0-9._*?-]+", pattern):
        raise ValidationError(f"invalid file pattern {pattern!r}", field="file_pattern")
    if engine == "zarr" and pattern == "*.nc":
        raise ValidationError("--engine zarr needs an explicit --file-pattern (e.g. '*.zarr')", field="file_pattern")
    subset: dict[str, str] = {}
    for key, val in (("start_time", start), ("stop_time", stop)):
        if val is not None:
            if not _TIME_STR_RE.match(val):
                raise ValidationError(f"invalid time {val!r} (use YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)", field=key)
            subset[key] = val
    if paired:
        realms = {key: _data_spec(os.path.join(vpath, key), pattern, engine, start, stop,
                                  label=label, hash_content=hash_content, extra_binds=extra_binds)
                  for key in ("ocean", "atmosphere")}
        return {"kind": "user", "path": vpath, "file_pattern": pattern, "engine": engine,
                "subset": subset or None, "realms": realms}
    listing = list_data_files(vpath, pattern, hash_content=hash_content)
    if start and stop and _time_bound(start, upper=False) > _time_bound(stop, upper=True):
        raise ValidationError(f"--{label} start is after its inclusive stop", field=label)
    return {"kind": "user", "path": vpath, "file_pattern": pattern, "engine": engine, "subset": subset or None,
            "listing": listing}


def _checkpoint_normalization(checkpoint_path: str) -> dict[str, Any]:
    from fme.ace.stepper.single_module import load_stepper_config
    from fme.core.device import force_cpu

    with force_cpu():
        donor = load_stepper_config(checkpoint_path).as_loaded_dict()["step"]["config"]
    while "wrapped_step" in donor:
        donor = donor["wrapped_step"]["config"]
    normalization = donor["normalization"]
    # Legacy ACE2 checkpoints store the effective loss normalizer (residual scales
    # for prognostics, full-field scales for diagnostics) instead of two files.
    if not normalization.get("residual") and not normalization.get("loss"):
        raise ConfigError("Phase-1 scratch training requires the staged full-field and loss scaling statistics.")
    return normalization


def phase1_scratch_stepper(checkpoint_path: str) -> dict[str, Any]:
    """Use the submission's base-stage graph and the staged checkpoint's scaling statistics."""
    from importlib.resources import files
    import yaml

    preset = files("aimip").joinpath("train_presets/ace21-phase1-stepper.yaml")
    stepper = yaml.safe_load(preset.read_text())["stepper"]
    stepper["step"]["config"]["normalization"] = _checkpoint_normalization(checkpoint_path)
    return stepper


def _materialize_lora_stepper(checkpoint_path: str, lora: dict[str, Any], network: str) -> dict[str, Any]:
    """Read the published checkpoint's stepper config (torch, CPU) and set the LoRA fields of its
    NoiseConditionedSFNO builder. Returns a dict that fme's strict loader accepts as `stepper:`."""
    try:
        from fme.ace.stepper.single_module import StepperConfig, load_stepper_config
        from fme.core.device import force_cpu
    except ImportError as exc:
        raise ConfigError(
            "--lora must read the checkpoint's network configuration with fme; run `aimip train new` through the "
            f"installed aimip (container or native GPU environment), not a bare login-node Python ({exc})",
            field="lora",
        ) from exc
    with force_cpu():
        cfg = load_stepper_config(checkpoint_path)
        state = cfg.as_loaded_dict()
    patched = 0

    def visit(node: Any) -> None:
        nonlocal patched
        if isinstance(node, dict):
            if node.get("type") in ("NoiseConditionedSFNO", "LocalNet") and isinstance(node.get("config"), dict):
                node["config"]["lora_rank"] = lora["rank"]
                node["config"]["lora_alpha"] = lora["alpha"]
                patched += 1
            for v in node.values():
                visit(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                visit(v)

    visit(state)
    if patched == 0:
        raise ConfigError(
            f"--lora: no NoiseConditionedSFNO or LocalNet builder found in the checkpoint ({network}); this network has no "
            "native LoRA fields in fme 2026.5.1. Use a full fine-tune instead.",
            field="lora",
        )
    # Only a single trainable network is classified in parameter_init. Extra decoder
    # modules would otherwise inherit fme's default (all parameters trainable).
    step_cfg = state["step"]["config"]
    while "wrapped_step" in step_cfg:
        step_cfg = step_cfg["wrapped_step"]["config"]
    if patched != 1 or step_cfg.get("secondary_decoder") or "secondary_module" in step_cfg:
        raise ConfigError("--lora requires one supported network without auxiliary trainable modules.", field="lora")
    # Store only values representable in the strict YAML config.
    plain = json.loads(json.dumps(state, allow_nan=False))
    StepperConfig.from_state(plain)  # strict nested selector validation, before scheduling
    return plain


def load_train_model(
    model: str, *, registry_path: str | None = None, playground_dir: str | None = None,
    data_dir: str | None = None,
) -> tuple[ModelSpec, dict[str, Any]]:
    """Resolve the normal registry, then apply the normal model parser to the requested entry only."""
    from .registry import _parse_model_entry, resolve_data_dir, resolve_playground_dir, resolve_registry_path

    path = resolve_registry_path(registry_path, data_dir=data_dir)
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RegistryError(f"Cannot read registry {path}: {exc}") from exc
    rows = payload.get("models") if isinstance(payload, dict) else payload
    if isinstance(rows, dict):
        # Mapping-form registries may supply the model name through the key.
        rows = [{"name": key, **row} for key, row in rows.items() if isinstance(row, dict)]
    if not isinstance(rows, list):
        raise RegistryError(f"Registry {path} must contain a list or mapping of models.")
    matches = [row for row in rows if isinstance(row, dict) and row.get("name") == model]
    if not matches:
        raise RegistryError(f"Unknown model {model!r} in {path}.", field="model")
    if len(matches) != 1:
        raise RegistryError(f"Duplicate model name {model!r} in {path}.", field="model")
    entry = matches[0]
    playground = resolve_playground_dir(playground_dir)
    spec = _parse_model_entry(entry, playground, resolve_data_dir(data_dir, playground_dir=playground))
    return spec, entry


def build_train_plan(
    *,
    model: str,
    run_dir: str,
    site: dict[str, Any],
    site_path: str | None,
    init_mode: str = "checkpoint",
    own_checkpoint: str | None = None,
    lora: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    valid: dict[str, Any] | None = None,
    epochs: int = 1,
    segment_epochs: int = 1,
    segments: int | None = None,
    batch_size: int | None = None,
    batches_per_epoch: int | None = None,
    n_forward_steps: int | None = None,
    lr: float = 1.0e-5,
    seed: int = 0,
    gpus: int = 1,
    nodes: int = 1,
    time: str | None = None,
    checkpoint_every_n_batches: int = 500,
    log_train_every_n_batches: int = 50,
    train_evaluation_samples: int | None = None,
    num_data_workers: int = 4,
    amp: bool = False,
    smoke: bool = False,
    job_name: str | None = None,
    registry_path: str | None = None,
    playground_dir: str | None = None,
    data_dir: str | None = None,
) -> dict[str, Any]:
    """Validate every input and return the plan dict (with digest). Writes nothing."""
    from .runner import _resolve_wrapper_bin
    from .validators import validate_finite_float, validate_int_range, validate_run_path, validate_seed

    check_train_model_name(model)
    spec, _ = load_train_model(model, registry_path=registry_path, playground_dir=playground_dir, data_dir=data_dir)
    backend = train_backend(spec.family)
    if backend is None:
        info = TRAIN_MODELS.get(model) or _ADDITIONAL_FME.get(model)
        expected_version = COUPLED_MODELS.get(model, "2026.10.0" if model == "hiro-acev2" else "2026.5.1")
        expected_module = "fme.coupled.inference" if model in COUPLED_MODELS else "fme.ace.inference"
        if not info or spec.fme_module != expected_module or spec.fme_version != expected_version:
            raise ConfigError(f"{model}: expected a supported {expected_module} model at fme {expected_version}.",
                              field="model")
        if expected_version == "2026.10.0" and os.environ.get("AIMIP_IMAGE_SHA") == "native":
            home_dir = (os.environ.get("AIMIP_HOME") or "").rstrip("/")
            env_ov = os.environ.get("AIMIP_FME_2026_10_OVERLAY", "").strip()
            has_ov = bool(env_ov and os.path.isdir(env_ov)) or bool(
                home_dir and os.path.isdir(os.path.join(home_dir, "overlay-fme-2026.10.0"))
            )
            if home_dir and os.path.isfile(os.path.join(home_dir, "train-runtime.json")) and not has_ov:
                raise ConfigError(
                    f"Model {model!r} requires the fme 2026.10.0 overlay ('hiro-acev2', 'samudrace-e3smv3'), "
                    "which is not installed in the partner fme 2026.5.1 native profile; use the container image "
                    "or a full native installation.",
                    field="model",
                )
        if model in COUPLED_MODELS and data and not all("realms" in part for part in (data, valid or {})):
            raise ConfigError("Coupled training requires ocean/ and atmosphere/ directories for each split.")
        if model in COUPLED_MODELS and data and (batches_per_epoch is not None or smoke):
            raise ConfigError("Coupled smoke uses synthetic paired trajectories. For supplied data use train new "
                              "without --batches-per-epoch; the paired dataset determines the epoch length.")
    else:
        info = backend.SUPPORTED.get(model)
        if not info or init_mode not in info["init_modes"]:
            raise ConfigError(f"{model}: training backend {spec.family} does not support {init_mode} initialization.")
        validate_int_range(gpus, "--gpus", min_value=1, max_value=16)
        per_node_limit = int(site["gpu"]["per_node"])
        if not 1 <= gpus <= per_node_limit:
            raise ValidationError(f"--gpus must be in [1, {per_node_limit}] on {site['site']}", field="gpus")
        supports_multigpu_smoke = spec.family == "geoarches"
        if lora or (smoke and gpus != 1 and not supports_multigpu_smoke):
            raise ConfigError(f"{model}: this training backend supports full, single-GPU smoke runs.")

    vrun = _training_mount(validate_run_path(run_dir, label="--out"), writable=True)
    if init_mode not in ("checkpoint", "scratch"):
        raise ValidationError("--init must be checkpoint or scratch", field="init")
    if lora and not info["lora"] and (not own_checkpoint or model in COUPLED_MODELS):
        raise ConfigError(
            f"--lora: {model} uses {info['network']}, which has no native LoRA fields in fme 2026.5.1; "
            "train it with a full fine-tune (no --lora).",
            field="lora",
        )
    if lora and init_mode != "checkpoint":
        raise ConfigError("--lora needs --init checkpoint (LoRA adapters sit on trained weights)", field="lora")

    # Checkpoints are code: the published one is pinned by the registry hash; an own one must be caller-owned.
    published = spec.checkpoint
    site_extra_binds = list((site.get("container") or {}).get("extra_binds") or ())
    if own_checkpoint:
        from .validators import validate_visible_input_path

        with _with_site_extra_binds(site_extra_binds):
            vis_ckpt = validate_visible_input_path(own_checkpoint, label="--checkpoint")
        ckpt = _training_mount(vis_ckpt, writable=False, extra_binds=site_extra_binds)
        if not os.path.isfile(ckpt) or os.path.islink(ckpt):
            raise ConfigError(f"--checkpoint must be a regular file: {ckpt}", field="checkpoint")
        if os.stat(ckpt).st_mode & 0o022:
            raise ValidationError("--checkpoint must not be writable by other users", field="checkpoint")
        if os.stat(ckpt).st_uid != os.geteuid():
            raise ValidationError(f"--checkpoint must be owned by you (a checkpoint is code): {ckpt}", field="checkpoint")
        ckpt_sha = sha256_file(ckpt)
        ckpt_source = "own"
    else:
        ckpt = published
        if not os.path.isfile(ckpt):
            raise ConfigError(
                f"published checkpoint of {model} not found: {ckpt}", field="model",
                next_command=f"aimip fetch -m {model}",
            )
        ckpt_sha = sha256_file(ckpt)
        if not spec.checkpoint_sha256:
            raise ConfigError(f"No published checkpoint SHA-256 recorded for {model}; supply a caller-owned --checkpoint.")
        if ckpt_sha.lower() != spec.checkpoint_sha256.lower():
            raise ValidationError(
                f"published checkpoint SHA-256 mismatch for {model}: registry {spec.checkpoint_sha256}, got {ckpt_sha}",
                field="model",
            )
        ckpt_source = "published"

    validate_int_range(gpus, "--gpus", min_value=1, max_value=16)
    if nodes != 1:
        raise ValidationError("Phase 1 trains on one node only (--nodes 1)", field="nodes")
    world = gpus * nodes
    eff_batch = batch_size if batch_size is not None else world
    if not smoke and batch_size is None and model in _PAPER_BATCHES:
        # ERA5 and SHiELD+ launch four ranks. Retain X-SHiELD's published global batch of 8 on
        # 4-GPU / 8-GCD nodes, and scale at 2 samples/GPU on smaller or non-divisor GPU counts.
        global_batch = _PAPER_BATCHES[model][0]
        if model in _XSHIELD_TUNING and world >= 4 and global_batch % world == 0:
            eff_batch = global_batch
        else:
            eff_batch = (global_batch // 4) * world
    validate_int_range(eff_batch, "--batch-size", min_value=1, max_value=4096)
    if eff_batch % world != 0:
        raise ValidationError(f"--batch-size {eff_batch} must be divisible by the number of GPUs ({world})",
                              field="batch_size")
    validate_int_range(epochs, "--epochs", min_value=1, max_value=100000)
    validate_int_range(segment_epochs, "--segment-epochs", min_value=1, max_value=100000)
    eff_segments = segments if segments is not None else math.ceil(epochs / segment_epochs) + 1
    if eff_segments < math.ceil(epochs / segment_epochs):
        raise ValidationError("--segments cannot cover --epochs at the requested --segment-epochs", field="segments")
    shield_pretraining = model == "ace2s-shield-plus" and init_mode == "scratch"
    paper_horizon = n_forward_steps is None and model in _PRECIP_LOSS_WEIGHTS and not smoke and not shield_pretraining
    if n_forward_steps is None:
        n_forward_steps = 20 if paper_horizon else (1 if shield_pretraining else 2)
    validate_int_range(n_forward_steps, "--n-forward-steps", min_value=1, max_value=64)
    one_step_full_smoke = smoke and model in {"ace2s-shield-plus", *_XSHIELD_TUNING} and lora is None
    if one_step_full_smoke:
        # SHiELD+ one-step pretraining and the shortest X-SHiELD tuning outcome.
        n_forward_steps = 1
        amp = False
    validate_int_range(checkpoint_every_n_batches, "--checkpoint-every", min_value=0, max_value=10_000_000)
    validate_int_range(num_data_workers, "--num-data-workers", min_value=0, max_value=64)
    if batches_per_epoch is not None:
        validate_int_range(batches_per_epoch, "batches per epoch", min_value=1, max_value=10_000_000)
        if model in _XSHIELD_TUNING and not smoke and batches_per_epoch % 2:
            raise ValidationError("HiRO time_buffer=1 yields two updates per sampled batch; use an even --batches-per-epoch.")
    lr_v = validate_finite_float(lr, "--lr")
    if not 0.0 < lr_v < 1.0:
        raise ValidationError("--lr must be in (0, 1)", field="lr")
    validate_seed(seed)

    wrapper = _resolve_wrapper_bin(playground_dir)
    resources = _resolve_resources(site, gpus=gpus, nodes=nodes, time=time, segments=eff_segments, model=model,
                                   wrapper=wrapper, job_name=job_name)

    if smoke and data is None:
        train_d = {"kind": "synthetic", "path": f"{vrun}/smoke-data/train", "file_pattern": "*.nc",
                   "engine": "netcdf4", "subset": None, "n_time": SMOKE_DEFAULTS["synthetic_train_steps"]}
        valid_d = {"kind": "synthetic", "path": f"{vrun}/smoke-data/valid", "file_pattern": "*.nc",
                   "engine": "netcdf4", "subset": None, "n_time": SMOKE_DEFAULTS["synthetic_valid_steps"]}
    else:
        if data is None or valid is None:
            raise ConfigError("--data and --valid-data are required (training and validation directories)",
                              field="data")
        train_d, valid_d = data, valid
        left, right = train_d.get("subset") or {}, valid_d.get("subset") or {}

        def ends_before(a: dict, b: dict) -> bool:
            stop, start = a.get("stop_time"), b.get("start_time")
            return bool(stop and start and _time_bound(stop, upper=True) < _time_bound(start, upper=False))

        same_samudra_zarr = (
            spec.family == "samudra"
            and train_d.get("engine") == "zarr"
            and valid_d.get("engine") == "zarr"
        )
        if (os.path.samefile(train_d["path"], valid_d["path"])
                and not same_samudra_zarr
                and not (ends_before(left, right) or ends_before(right, left))):
            raise ConfigError(
                "training and validation data are the same files and period; give a separate --valid-data "
                "directory or disjoint --train-start/--train-stop and --valid-start/--valid-stop",
                field="valid_data",
            )

    lora_block: dict[str, Any] | None = None
    if lora:
        with training_fme(spec.fme_version, model):
            lora_block = {"rank": lora["rank"], "alpha": lora["alpha"],
                          "stepper_config": _materialize_lora_stepper(ckpt, lora, info["network"])}

    tes = train_evaluation_samples if train_evaluation_samples is not None else (eff_batch if smoke else 1000)
    validate_int_range(tes, "train evaluation samples", min_value=1, max_value=100_000_000)
    tes = max(eff_batch, (tes // eff_batch) * eff_batch)
    est_samples = (batches_per_epoch * eff_batch * epochs) if batches_per_epoch else None
    charge_factor = resources["charged_devices_per_node"] / gpus
    s_per_sample = MEASURED_A100_S_PER_SAMPLE.get(model)
    estimate: dict[str, Any] = {"basis": "not measured"}
    if s_per_sample is not None:
        basis = ("A100 s/sample from Levante train-bench at 2 forward steps, scaled linearly with "
                 "forward steps (compute only, data loading excluded)")
        if resources["exclusive"] and resources["charged_devices_per_node"] > gpus:
            basis += (
                f"; whole node billed ({resources['charged_devices_per_node']} devices charged "
                f"for {gpus} active GPU(s))"
            )
        estimate = {"basis": basis, "s_per_sample_a100": s_per_sample}
        if est_samples is not None:
            estimate["gpu_hours_a100"] = round(
                est_samples * s_per_sample * n_forward_steps / 2 / 3600.0 * charge_factor, 4
            )
    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "aimip_version": __version__,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke": bool(smoke),
        "model": model,
        "backend": spec.family,
        "fme_version": spec.fme_version,
        "fme_module": spec.fme_module.replace(".inference", ".train") if backend is None else None,
        "calendar": spec.calendar,
        "timestep_hours": spec.timestep_hours,
        "network": info.get("network", model),
        "run_dir": vrun,
        "init": {"mode": init_mode, "checkpoint_path": ckpt, "checkpoint_sha256": ckpt_sha,
                 "checkpoint_source": ckpt_source, "published_checkpoint_sha256": spec.checkpoint_sha256 or None},
        "lora": lora_block,
        "smoke_ic": spec.ic_files[0] if smoke and spec.ic_files else None,
        "registry_inputs": {"registry_path": registry_path, "playground_dir": playground_dir, "data_dir": data_dir},
        "data": {"train": train_d, "valid": valid_d},
        "schedule": {
            "epochs": epochs,
            "segment_epochs": segment_epochs,
            "batches_per_epoch": batches_per_epoch,
            "batch_size": eff_batch,
            "n_forward_steps": n_forward_steps,
            "lr": lr_v,
            "seed": seed,
            "loss": info.get("loss", "backend recipe"),
            "loss_kwargs": "fme defaults (authors' kwargs not verified)",
            "amp": bool(amp),
            "checkpoint_every_n_batches": checkpoint_every_n_batches,
            "log_train_every_n_batches": log_train_every_n_batches,
            "train_evaluation_samples": tes,
            "num_data_workers": num_data_workers,
            "optimizer": info.get("optimizer", "backend recipe") if backend else "AdamW",
        },
        "resources": resources,
        "allocation_bound_device_hours": round(
            resources["charged_devices_per_node"] * nodes * walltime_seconds(resources["time"]) * eff_segments / 3600.0, 2
        ),
        "estimate": estimate,
        "site_profile": {"path": site_path, "sha256": sha256_bytes(canonical_json(site).encode("utf-8")),
                         "verified_on_machine": bool(site["status"]["verified_on_machine"])},
        "image_sha256": os.environ.get("AIMIP_IMAGE_SHA") or None,
    }
    if model in _PAPER_BATCHES:
        train_batch, valid_batch = _PAPER_BATCHES[model]
        weights = {**_SHIELD_LOSS_WEIGHTS, "PRATEsfc": _PRECIP_LOSS_WEIGHTS.get(model, 0.5)}
        if model == "ace2-era5":
            for name in ("h500", "TMP850", "Q2m", "PRESsfc"):
                del weights[name]
        elif model in ("ace2-som", "ace2-shield"):
            del weights["PRESsfc"]
        plan["schedule"].update(
            loss_kwargs={"crps_weight": 0.9, "energy_score_weight": 0.1} if model in _PRECIP_LOSS_WEIGHTS else {},
            loss_weights=weights, optimizer_kwargs={"fused": True, "weight_decay": 0.01},
            ema_decay=0.999, validate_using_ema=True,
            use_gradient_accumulation=(model not in {"ace2-shield", "ace2-som"}),
            validation_batch_size=eff_batch if smoke else eff_batch * valid_batch // train_batch,
            evaluate_before_training=model == "hiro-acev2",
            valid_stride=3 if model == "ace2-era5" else None,
            train_time_buffer=1 if model in _XSHIELD_TUNING and not smoke else 0,
        )
        if model in _PRECIP_LOSS_WEIGHTS:
            plan["schedule"].update(n_ensemble=2, optimize_last_step_only=True)
        if paper_horizon:
            plan["schedule"]["forward_outcomes"] = [
                {"steps": steps, "probability": probability}
                for steps, probability in ((1, 0.6), (2, 0.2), (4, 0.1), (12, 0.05), (20, 0.05))
            ]
        if model == "ace2-era5" and init_mode == "scratch" and not own_checkpoint:
            plan["scratch_stepper"] = phase1_scratch_stepper(ckpt)
            plan["network"] = "AIMIP Phase 1 NoiseConditionedSFNO (384 channels, noise disabled)"
        elif own_checkpoint and not lora:
            plan["network"] = "architecture from caller checkpoint"
    if one_step_full_smoke:
        if world == 1 and eff_batch == 1:
            peak = 57.4 if model == "ace2s-shield-plus" else 56.8
            plan["estimate"] = {"basis": f"Weighted CRPS + energy-score FP32 smoke on one A100-80GB: {peak:g} GB peak; "
                                         "wall time for this configuration is unmeasured here."}
        else:
            plan["estimate"] = {"basis": "not measured for the one-step two-member FP32 smoke"}
    elif not smoke and lora is None and model in {"ace2s-shield-plus", *_XSHIELD_TUNING} and (eff_batch // world) >= 2:
        mem_note = (
            f"Full-weight EnsembleLoss uses {eff_batch // world} sample(s)/GPU (global batch {eff_batch}); "
            f"pass --batch-size {world} (1 sample/GPU) or --lora if per-GPU memory is tight."
        )
        prev_basis = plan["estimate"].get("basis", "")
        plan["estimate"]["basis"] = f"{prev_basis}; {mem_note}" if prev_basis else mem_note
    if backend:
        plan["trainer_pin"] = info["trainer_pin"]
        plan["venv"] = info["venv"]
        plan["backend_extra"] = json.loads(json.dumps(backend.plan_extra(spec, init_mode, plan), allow_nan=False))
    elif model in COUPLED_MODELS:
        from .train_backends.fme_coupled import plan_extra
        with training_fme(spec.fme_version, model):
            plan["backend_extra"] = json.loads(json.dumps(plan_extra(spec, init_mode, plan), allow_nan=False))
    plan["files"] = {CONFIG_FILE: sha256_bytes(render_train_config(plan).encode("utf-8")),
                     SCRIPT_FILE: sha256_bytes(render_train_sbatch(plan).encode("utf-8"))}
    plan["digest"] = plan_digest(plan)
    return plan


def render_plan_card(plan: dict[str, Any]) -> str:
    r, s = plan["resources"], plan["schedule"]
    tr, va = plan["data"]["train"], plan["data"]["valid"]
    trainer = plan.get("trainer_pin") or f"fme {plan['fme_version']}"
    gpu_desc = f"{r['nodes']} node x {r['gpus_per_node']} {r['gpu_model']}"
    if r.get("exclusive"):
        gpu_desc += f" (whole node allocated, {r['gpus_per_node']} of {r['charged_devices_per_node']} GPUs used)"
    lines = [
        f"Training plan {plan['digest'][:12]}  ({'smoke test' if plan['smoke'] else 'training run'})",
        f"  model        {plan['model']} ({plan['network']}, {trainer})",
        f"  start from   {plan['init']['mode']}: {plan['init']['checkpoint_source']} checkpoint "
        f"sha256 {plan['init']['checkpoint_sha256'][:16]}...",
        f"  LoRA         {('rank %d, alpha %g' % (plan['lora']['rank'], plan['lora']['alpha'])) if plan['lora'] else 'no (full fine-tune)'}",
        f"  train data   {tr['kind']}: {tr['path']}" + (f" {tr['subset']}" if tr.get("subset") else ""),
        f"  valid data   {va['kind']}: {va['path']}" + (f" {va['subset']}" if va.get("subset") else ""),
        f"  schedule     {s['epochs']} epoch(s), {s['segment_epochs']} per segment, batch {s['batch_size']} (global), "
        f"{s['n_forward_steps']} forward steps, lr {s['lr']:g}, seed {s['seed']}, loss {s['loss']}, "
        f"mixed precision {'on' if s['amp'] else 'off'}"
        + (f", {s['batches_per_epoch']} batches/epoch" if s.get("batches_per_epoch") else ""),
        f"  resources    {r['site']}: {gpu_desc}, "
        f"--time {r['time']}, array 1-{r['segments']}%1",
        f"  upper bound  {plan['allocation_bound_device_hours']} device-hours "
        f"({r['charged_devices_per_node']} charged device(s) x time x segments)",
        f"  estimate     {plan['estimate'].get('gpu_hours_a100', 'n/a')} A100 GPU-h ({plan['estimate']['basis']})",
    ]
    if "n_ensemble" in s:
        lines.append(f"  ensemble     {s['n_ensemble']} members, final-step loss")
    if s.get("forward_outcomes"):
        lines.append("  rollout      sampled steps 1/2/4/12/20 with probabilities 0.6/0.2/0.1/0.05/0.05")
    if "loss_weights" in s and s["loss_kwargs"]:
        lines.append(f"  objective    CRPS {s['loss_kwargs']['crps_weight']:g}, "
                     f"energy score {s['loss_kwargs']['energy_score_weight']:g}, "
                     f"PRATEsfc weight {s['loss_weights']['PRATEsfc']:g}, validation EMA {s['ema_decay']:g}")
    elif "loss_weights" in s:
        lines.append(f"  objective    weighted MSE, validation EMA {s['ema_decay']:g}")
    if not plan["site_profile"]["verified_on_machine"]:
        lines.append(f"  NOTE         the {r['site']} profile is not verified on the machine yet")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- write / verify


def _write_text(path: str, text: str, mode: int = 0o644) -> None:
    if os.path.islink(path):
        raise ValidationError(f"refusing symlinked {path}")
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, mode)
        os.link(tmp, path)  # create once, including across concurrent train new commands
    except FileExistsError as exc:
        raise ConfigError(f"Training file already exists: {path}") from exc
    finally:
        os.unlink(tmp)


def write_train_run(plan: dict[str, Any]) -> dict[str, str]:
    """Create the run directory and write config, job script and plan (plan last)."""
    from .submit import check_trusted_run_dir
    from .validators import makedirs_no_group_other_write

    d = plan["run_dir"]
    if os.path.islink(d):
        raise ValidationError(f"refusing a symlinked run directory: {d}", field="out")
    if os.path.exists(os.path.join(d, PLAN_FILE)):
        raise ConfigError(f"{d} already holds a training plan (one training per directory); choose a new --out",
                          field="out")
    if os.path.isdir(d) and os.listdir(d):
        raise ConfigError(f"{d} is not empty; choose a new --out for training", field="out")
    makedirs_no_group_other_write(d)
    check_trusted_run_dir(d)
    config_text = render_train_config(plan)
    script_text = render_train_sbatch(plan)
    if sha256_bytes(config_text.encode()) != plan["files"][CONFIG_FILE] or \
            sha256_bytes(script_text.encode()) != plan["files"][SCRIPT_FILE]:
        raise ValidationError("internal error: rendered files differ from the plan hashes")
    _write_text(os.path.join(d, CONFIG_FILE), config_text)
    _write_text(os.path.join(d, SCRIPT_FILE), script_text)
    _write_text(os.path.join(d, PLAN_FILE), json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return {"run_dir": d, "plan": os.path.join(d, PLAN_FILE), "config": os.path.join(d, CONFIG_FILE),
            "script": os.path.join(d, SCRIPT_FILE)}


def load_plan(run_dir: str) -> dict[str, Any]:
    from .validators import validate_run_path

    d = _training_mount(validate_run_path(_check_safe_path(run_dir, "run directory")), writable=True)
    # Keep the native submit and job paths under the same control-file checks as the wrapper.
    for name in TRAIN_RUN_FILES:
        control = os.path.join(d, name)
        if os.path.lexists(control):
            mode = os.lstat(control)
            if not stat.S_ISREG(mode.st_mode) or mode.st_uid != os.geteuid() or mode.st_mode & 0o022:
                raise ValidationError(f"Untrusted training control file: {control}")
    path = os.path.join(d, PLAN_FILE)
    if not os.path.isfile(path) or os.path.islink(path):
        raise ConfigError(f"{d} has no {PLAN_FILE} (prepare it with `aimip train new` or `aimip train smoke new`)",
                          field="out")
    try:
        with open(path, encoding="utf-8") as fh:
            plan = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise ValidationError(f"{path} is not an {PLAN_SCHEMA} file")
    if plan.get("run_dir") != d:
        raise ValidationError(f"{path} belongs to {plan.get('run_dir')!r}, not {d!r} (moved directory?)")
    if plan_digest(plan) != plan.get("digest"):
        raise ValidationError(f"{path}: digest mismatch (the plan was edited after preparation)")
    return plan


def verify_train_files(plan: dict[str, Any], *, script_path: str | None = None, check_data: bool = True,
                       check_checkpoint: bool = True) -> None:
    """Re-render config and job script from the plan and compare bytes with the files on disk; re-hash the
    checkpoint and re-list the data. Used by `train verify-submit` (host submit) and `exec-train` (job)."""
    d = plan["run_dir"]
    config_text = render_train_config(plan)
    if sha256_bytes(config_text.encode()) != plan["files"][CONFIG_FILE]:
        raise ValidationError("train-config.yaml rendered from the plan differs from the plan hash")
    with open(os.path.join(d, CONFIG_FILE), "rb") as fh:
        if fh.read() != config_text.encode():
            raise ValidationError(f"{d}/{CONFIG_FILE} was changed after preparation")
    script_text = render_train_sbatch(plan)
    with open(script_path or os.path.join(d, SCRIPT_FILE), "rb") as fh:
        if fh.read() != script_text.encode():
            raise ValidationError(f"{script_path or SCRIPT_FILE} differs from the job script of the plan")
    if check_checkpoint:
        ck = plan["init"]["checkpoint_path"]
        if not os.path.isfile(ck):
            raise ValidationError(f"checkpoint missing: {ck}")
        if sha256_file(ck) != plan["init"]["checkpoint_sha256"]:
            raise ValidationError(f"checkpoint changed after preparation: {ck}")
    if check_data:
        for which in ("train", "valid"):
            dd = plan["data"][which]
            if dd["kind"] != "user":
                continue
            for part in dd["realms"].values() if "realms" in dd else (dd,):
                now = list_data_files(part["path"], part["file_pattern"], hash_content=part["listing"]["content_hashed"])
                if now["list_sha256"] != part["listing"]["list_sha256"]:
                    raise ValidationError(f"{which} data in {part['path']} changed after preparation (file list or sizes)")
