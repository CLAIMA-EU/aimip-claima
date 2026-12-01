"""Training site profile (`train-site.json`), read only by `aimip train`.

The inference site file (`site.json`, `site_config.py`) is not touched: its loader ignores unknown keys and
`aimip site init` rewrites it with a fixed structure, so training keeps its own strict file.
Every key is checked; an unknown key, a wrong type or a `CHANGE_ME` value
that is needed for a job stops with a message naming the field.

Lookup order: `--train-site PATH`, `$AIMIP_TRAIN_SITE_CONFIG`, `$AIMIP_STATE/train-site.json`,
`$AIMIP_HOME/train-site.json`. Presets ship inside the package (`aimip/train_presets/<site>.json`).
No torch import.
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from typing import Any

from .errors import ConfigError, ValidationError
from .validators import validate_safe_path, validate_slurm_mem, validate_slurm_time, validate_slurm_token

PRESET_NAMES: tuple[str, ...] = ("levante", "jupiter", "mn5", "lumi")
CHANGE_ME = "CHANGE_ME"

_SITE_RE = re.compile(r"\A[a-z0-9][a-z0-9_-]{0,31}\Z")
_GRES_TEMPLATE_RE = re.compile(r"\A[A-Za-z0-9_:.-]*\{n\}[A-Za-z0-9_:.-]*\Z")

# key -> (type, required)
_TOP_KEYS: dict[str, tuple[type | tuple[type, ...], bool]] = {
    "schema": (str, True),
    "site": (str, True),
    "arch": (str, True),
    "accelerator": (str, True),
    "image_variant": (str, True),
    "gpu": (dict, True),
    "node": (dict, True),
    "slurm": (dict, True),
    "launch": (dict, True),
    "container": (dict, True),
    "storage": (dict, True),
    "status": (dict, True),
}
_GPU_KEYS = {"model": (str, True), "per_node": (int, True), "mem_gb": (int, True), "devices_per_card": (int, True)}
_NODE_KEYS = {"usable_cores": (int, True), "mem": (str, True)}
_SLURM_KEYS = {
    "partition": (str, True),
    "account": (str, True),
    "qos": (str, True),
    "max_time": (str, True),
    "max_nodes": (int, True),
    "max_segments": (int, True),
    "exclusive": (bool, True),
    "gpu_request": (str, True),
    "gres_template": (str, True),
    "cpus_per_gpu": (int, True),
    "mem_per_gpu": (str, True),
    "constraint": (str, True),
    "reservation": (str, True),
    "hint_nomultithread": (bool, True),
    "signal_grace_seconds": (int, True),
}
_LAUNCH_KEYS = {"single_node": (str, True), "multi_node": (str, True), "device_select": (str, True)}
_CONTAINER_KEYS = {"gpu_flag": (str, True), "unpack_once_per_node": (bool, True), "extra_binds": (list, True)}
_STORAGE_KEYS = {"login_node_internet": (bool, True), "compute_node_internet": (bool, True)}
_STATUS_KEYS = {"verified_on_machine": (bool, True), "source": (str, True), "notes": (str, True)}

_ENUMS: dict[str, tuple[str, ...]] = {
    "arch": ("x86_64", "aarch64"),
    "accelerator": ("cuda", "rocm"),
    "image_variant": ("cuda-x86_64", "cuda-aarch64", "rocm-x86_64"),
    "slurm.gpu_request": ("gres", "gpus_per_node"),
    "launch.single_node": ("ranks_in_container",),
    "launch.multi_node": ("none", "container_per_node"),
    "launch.device_select": ("slurm_bind", "local_rank"),
    "container.gpu_flag": ("--nv", "--rocm"),
}


def _check_block(block: dict[str, Any], spec: dict[str, tuple[Any, bool]], where: str) -> None:
    unknown = sorted(set(block) - set(spec))
    if unknown:
        raise ValidationError(f"train-site.json: unknown key(s) in {where}: {', '.join(unknown)}", field=where)
    for key, (typ, required) in spec.items():
        if key not in block:
            if required:
                raise ValidationError(f"train-site.json: missing key {where}.{key}", field=f"{where}.{key}")
            continue
        val = block[key]
        # bool is a subclass of int: refuse True/False where an int is expected
        if typ is int and isinstance(val, bool):
            raise ValidationError(f"train-site.json: {where}.{key} must be an integer", field=f"{where}.{key}")
        if not isinstance(val, typ):
            raise ValidationError(
                f"train-site.json: {where}.{key} must be {getattr(typ, '__name__', typ)}", field=f"{where}.{key}"
            )


def _enum(value: str, key: str) -> None:
    allowed = _ENUMS[key]
    if value not in allowed:
        raise ValidationError(f"train-site.json: {key}={value!r} not one of {', '.join(allowed)}", field=key)


def validate_train_site(doc: Any) -> dict[str, Any]:
    """Validate a parsed `train-site.json` document strictly and return a deep copy."""
    if not isinstance(doc, dict):
        raise ValidationError("train-site.json must be a JSON object")
    doc = copy.deepcopy(doc)
    _check_block(doc, _TOP_KEYS, "top level")
    if doc["schema"] != "aimip-train-site v1":
        raise ValidationError("train-site.json: schema must be 'aimip-train-site v1'", field="schema")
    if not _SITE_RE.match(doc["site"]):
        raise ValidationError(f"train-site.json: invalid site name {doc['site']!r}", field="site")
    for key in ("arch", "accelerator", "image_variant"):
        _enum(doc[key], key)
    _check_block(doc["gpu"], _GPU_KEYS, "gpu")
    _check_block(doc["node"], _NODE_KEYS, "node")
    _check_block(doc["slurm"], _SLURM_KEYS, "slurm")
    _check_block(doc["launch"], _LAUNCH_KEYS, "launch")
    _check_block(doc["container"], _CONTAINER_KEYS, "container")
    _check_block(doc["storage"], _STORAGE_KEYS, "storage")
    _check_block(doc["status"], _STATUS_KEYS, "status")

    gpu, slurm, launch, cont = doc["gpu"], doc["slurm"], doc["launch"], doc["container"]
    for key, lo, hi in (("per_node", 1, 16), ("mem_gb", 1, 1024), ("devices_per_card", 1, 4)):
        if not lo <= gpu[key] <= hi:
            raise ValidationError(f"train-site.json: gpu.{key} out of range [{lo}, {hi}]", field=f"gpu.{key}")
    if not 1 <= doc["node"]["usable_cores"] <= 1024:
        raise ValidationError("train-site.json: node.usable_cores out of range", field="node.usable_cores")
    _enum(slurm["gpu_request"], "slurm.gpu_request")
    _enum(launch["single_node"], "launch.single_node")
    _enum(launch["multi_node"], "launch.multi_node")
    _enum(launch["device_select"], "launch.device_select")
    _enum(cont["gpu_flag"], "container.gpu_flag")
    if (doc["accelerator"] == "rocm") != (cont["gpu_flag"] == "--rocm"):
        raise ValidationError("train-site.json: accelerator and container.gpu_flag disagree", field="container.gpu_flag")
    if not doc["image_variant"].startswith(f"{doc['accelerator']}-") or not doc["image_variant"].endswith(doc["arch"]):
        raise ValidationError("train-site.json: image_variant does not match accelerator/arch", field="image_variant")

    for key in ("partition", "account", "qos", "constraint", "reservation"):
        val = slurm[key]
        if val and val != CHANGE_ME:
            validate_slurm_token(val, f"train-site.json slurm.{key}")
    if slurm["max_time"] != CHANGE_ME:
        validate_slurm_time(slurm["max_time"])
    if slurm["mem_per_gpu"].strip().lower() == "none":
        slurm["mem_per_gpu"] = ""
    if slurm["mem_per_gpu"] not in (CHANGE_ME, "0", ""):  # "0": whole-node memory; "": omit #SBATCH --mem=
        validate_slurm_mem(slurm["mem_per_gpu"])
    if slurm["mem_per_gpu"] == "0" and not slurm["exclusive"]:
        raise ValidationError(
            "train-site.json: slurm.mem_per_gpu '0' (whole node) needs slurm.exclusive true", field="slurm.mem_per_gpu"
        )
    if doc["node"]["mem"] not in ("0", CHANGE_ME):
        validate_slurm_mem(doc["node"]["mem"])
    if slurm["gpu_request"] == "gres" and not _GRES_TEMPLATE_RE.match(slurm["gres_template"]):
        raise ValidationError(
            "train-site.json: slurm.gres_template must contain {n} (e.g. gpu:a100_80:{n})", field="slurm.gres_template"
        )
    for key, lo, hi in (("max_nodes", 1, 512), ("max_segments", 1, 1000), ("cpus_per_gpu", 1, 256),
                        ("signal_grace_seconds", 30, 3600)):
        if not lo <= slurm[key] <= hi:
            raise ValidationError(f"train-site.json: slurm.{key} out of range [{lo}, {hi}]", field=f"slurm.{key}")
    if slurm["cpus_per_gpu"] * gpu["per_node"] > doc["node"]["usable_cores"]:
        raise ValidationError(
            "train-site.json: slurm.cpus_per_gpu x gpu.per_node exceeds node.usable_cores", field="slurm.cpus_per_gpu"
        )
    for bind in cont["extra_binds"]:
        if not isinstance(bind, str):
            raise ValidationError("train-site.json: container.extra_binds must be strings", field="container.extra_binds")
        validate_safe_path(bind, label="train-site.json container.extra_binds entry")
    return doc


def preset_path(name: str) -> str:
    if name not in PRESET_NAMES:
        raise ValidationError(f"unknown training site preset {name!r}", field="preset", allowed=list(PRESET_NAMES))
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_presets", f"{name}.json")


def load_preset(name: str) -> dict[str, Any]:
    with open(preset_path(name), encoding="utf-8") as fh:
        return validate_train_site(json.load(fh))


def resolve_train_site_path(explicit: str | None = None) -> str | None:
    """Return the first existing training site profile path in lookup order (or the explicit path)."""
    if explicit:
        return validate_safe_path(explicit, label="--train-site")
    env = os.environ.get("AIMIP_TRAIN_SITE_CONFIG", "").strip()
    if env:
        return validate_safe_path(env, label="AIMIP_TRAIN_SITE_CONFIG")
    for base_key in ("AIMIP_STATE", "AIMIP_HOME"):
        base = os.environ.get(base_key, "").strip()
        if base:
            cand = os.path.join(base, "train-site.json")
            if os.path.isfile(cand):
                return cand
    return None


def load_train_site(explicit: str | None = None) -> tuple[str, dict[str, Any]]:
    """Load and validate the training site profile; stop with a hint when none exists."""
    path = resolve_train_site_path(explicit)
    if path is None or not os.path.isfile(path):
        raise ConfigError(
            "No training site profile found (train-site.json). Create one with "
            "`aimip train site init --preset <levante|jupiter|mn5|lumi> --account <acct>`.",
            field="train_site",
            next_command="aimip train site init --preset levante --account <acct>",
        )
    if os.path.islink(path):
        raise ValidationError(f"refusing a symlinked training site profile: {path}", field="train_site")
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read training site profile {path}: {exc}", field="train_site") from exc
    return path, validate_train_site(doc)


def require_job_ready(site: dict[str, Any]) -> None:
    """Refuse a profile that still carries CHANGE_ME in a field a job script needs."""
    slurm = site["slurm"]
    missing = [f"slurm.{k}" for k in ("partition", "account", "max_time", "mem_per_gpu") if slurm[k] == CHANGE_ME]
    if slurm["qos"] == CHANGE_ME:
        missing.append("slurm.qos")
    if site["node"]["mem"] == CHANGE_ME:
        missing.append("node.mem")
    if missing:
        raise ConfigError(
            "training site profile still has CHANGE_ME in: " + ", ".join(missing)
            + " (edit train-site.json or re-run `aimip train site init` with the values)",
            field=missing[0],
        )


def init_train_site(
    *,
    preset: str,
    out_path: str | None,
    account: str | None = None,
    partition: str | None = None,
    qos: str | None = None,
    mem_per_gpu: str | None = None,
    overwrite: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Write a training site profile from a preset with optional overrides; return (path, profile)."""
    doc = load_preset(preset)
    if account is not None:
        doc["slurm"]["account"] = "" if account.strip().lower() == "none" else account.strip()
    if partition is not None:
        doc["slurm"]["partition"] = partition.strip()
    if qos is not None:
        doc["slurm"]["qos"] = "" if qos.strip().lower() == "none" else qos.strip()
    if mem_per_gpu is not None:
        doc["slurm"]["mem_per_gpu"] = "" if mem_per_gpu.strip().lower() == "none" else mem_per_gpu.strip()
    doc = validate_train_site(doc)

    if out_path:
        target = validate_safe_path(out_path, label="--out")
    else:
        target = None
        for base_key in ("AIMIP_HOME", "AIMIP_STATE"):
            base = os.environ.get(base_key, "").strip()
            if base and base_key == "AIMIP_STATE" and not os.path.exists(base):
                os.makedirs(validate_safe_path(base, label="AIMIP_STATE"), mode=0o700, exist_ok=True)
            if base and os.path.isdir(base) and os.access(base, os.W_OK):
                target = os.path.join(base, "train-site.json")
                break
        if target is None:
            raise ConfigError(
                "No writable place for train-site.json ($AIMIP_HOME and $AIMIP_STATE are not writable); pass --out PATH.",
                field="out",
            )
    if os.path.islink(target):
        raise ValidationError(f"refusing a symlinked target: {target}", field="out")
    if os.path.exists(target) and not overwrite:
        raise ConfigError(f"{target} exists; pass --overwrite to replace it.", field="out")
    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        if overwrite:
            os.replace(tmp, target)
        else:
            os.link(tmp, target)
    except FileExistsError as exc:
        raise ConfigError(f"{target} exists; pass --overwrite to replace it.", field="out") from exc
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return target, doc


def site_check(site: dict[str, Any], *, machine: str | None = None) -> dict[str, Any]:
    """Login-node checks that need no Slurm call: architecture, image variant record, CHANGE_ME fields."""
    import platform

    observed_arch = machine or platform.machine()
    checks: list[dict[str, Any]] = []
    checks.append({"check": "arch", "expected": site["arch"], "observed": observed_arch,
                   "ok": observed_arch == site["arch"]})
    variant_file = "/opt/aimip/variant.json"
    if os.environ.get("AIMIP_IMAGE_SHA") == "native" and os.environ.get("AIMIP_HOME"):
        variant_file = os.path.join(os.environ["AIMIP_HOME"], "train-runtime.json")
    observed_variant: str | None = None
    if os.path.isfile(variant_file):
        try:
            with open(variant_file, encoding="utf-8") as fh:
                observed_variant = str(json.load(fh).get("variant") or "") or None
        except (OSError, json.JSONDecodeError):
            observed_variant = None
    if observed_variant is None:
        # Older images do not carry a variant record.
        checks.append({"check": "image_variant", "expected": site["image_variant"], "observed": "not recorded",
                       "ok": site["image_variant"] == f"cuda-{observed_arch}",
                       "note": "no /opt/aimip/variant.json in this image; assumed cuda-<arch>"})
    else:
        checks.append({"check": "image_variant", "expected": site["image_variant"], "observed": observed_variant,
                       "ok": observed_variant == site["image_variant"]})
    try:
        require_job_ready(site)
        checks.append({"check": "job_fields", "ok": True})
    except ConfigError as exc:
        checks.append({"check": "job_fields", "ok": False, "note": str(exc)})
    checks.append({"check": "verified_on_machine", "ok": bool(site["status"]["verified_on_machine"]),
                   "note": site["status"]["notes"]})
    hard = [c for c in checks if c["check"] in ("arch", "image_variant", "job_fields")]
    return {"site": site["site"], "ok": all(c["ok"] for c in hard), "checks": checks}
