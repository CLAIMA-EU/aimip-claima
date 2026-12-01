"""Training backend interface. Importing a backend on the login node must be torch-free.

SUPPORTED maps model names to dicts with init_modes (list of "checkpoint"/"scratch"),
lora (bool), venv (installed environment name), and trainer_pin (upstream revision).
plan_extra(spec, init_mode, opts) returns strict JSON saved as plan["backend_extra"].
spec is the resolved ModelSpec. opts contains the validated plan fields including
run_dir, init, data, schedule, resources, registry_inputs and smoke.

write_synthetic(plan, out_dir) writes both splits below out_dir (run/smoke-data)
and returns a JSON summary. trainer_argv(plan, segment) returns (argv, env_overrides)
for a rank. segment is the 1-based segment sequence number. The rank honours TERM,
resumes its optimizer from train/training_checkpoints/ckpt.tar, and commits by rename.
The checkpoint includes integer epoch, num_batches_seen, current_epoch_num_batches_seen
and optimization alongside the native weights. Record actual per-update loss in
train/out.log as "Step N: loss=VALUE" (N starts at one). On first initialization write
train-state/smoke-initial.json with trainable (name to tensor SHA-256) and
base_parameters_checked (number compared to the supplied pretrained weights).

fingerprint(ckpt_path) returns the matching name-to-SHA-256 mapping for trained weights.
smoke_forecast(plan, ckpt_path, steps) uses the trained checkpoint and synchronous I/O;
return ok, steps, all_finite, variables_checked and executed_checkpoint_sha256.
The coordinator verifies the digest and bounds S4. All accelerator imports stay inside
job hooks. Backend names are selected only from the installed allow-list in train_plan.
"""

from __future__ import annotations

from typing import Any


def is_better_validation_metric(state_root: str, value: float) -> bool:
    """Return True if finite *value* strictly improves on `<state_root>/best-validation.json`."""
    import json
    import math
    import os

    from ..errors import ValidationError

    val = float(value)
    if not math.isfinite(val):
        return False
    tracker_path = os.path.join(state_root, "best-validation.json")
    if os.path.islink(tracker_path):
        raise ValidationError(f"refusing symlinked {tracker_path}")
    if not os.path.isfile(tracker_path):
        return True
    with open(tracker_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    prev_best = doc.get("best_value")
    if prev_best is None or not math.isfinite(float(prev_best)):
        return True
    return val < float(prev_best)


def save_lightning_best_snapshot(trainer: Any, pl_module: Any, dest_path: str) -> None:
    """Atomically write a rank-0 CPU Lightning checkpoint dict without DDP collective barriers."""
    import os
    import tempfile
    import torch

    def _to_cpu(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: _to_cpu(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_cpu(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_to_cpu(v) for v in obj)
        return obj

    sd = {
        k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
        for k, v in pl_module.state_dict().items()
    }
    opt_states = [
        _to_cpu(opt.state_dict())
        for opt in (getattr(trainer, "optimizers", None) or [])
        if hasattr(opt, "state_dict")
    ]
    payload = {
        "global_step": int(trainer.global_step),
        "epoch": int(getattr(trainer, "current_epoch", 0)),
        "state_dict": sd,
        "optimizer_states": opt_states,
    }
    parent = os.path.dirname(dest_path) or "."
    os.makedirs(parent, mode=0o755, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".best-ckpt-", dir=parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, dest_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def record_validation_metric(
    state_root: str,
    *,
    step: int,
    value: float,
    metric_name: str = "val_loss",
    ckpt_path: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Persist validation metric in `<state_root>/best-validation.json`; return `(improved, doc)`."""
    import json
    import math
    import os
    import tempfile

    from ..errors import ValidationError

    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite validation metric {metric_name}={value!r}")
    tracker_path = os.path.join(state_root, "best-validation.json")
    if os.path.islink(tracker_path):
        raise ValidationError(f"refusing symlinked {tracker_path}")
    doc: dict[str, Any] = {}
    if os.path.isfile(tracker_path):
        with open(tracker_path, encoding="utf-8") as fh:
            doc = json.load(fh)
    prev_best = doc.get("best_value")
    improved = prev_best is None or not math.isfinite(float(prev_best)) or val < float(prev_best)
    doc["metric_name"] = str(metric_name)
    doc["last_value"] = val
    doc["last_step"] = int(step)
    if improved:
        doc["best_value"] = val
        doc["best_step"] = int(step)
        if ckpt_path is not None:
            doc["ckpt_path"] = str(ckpt_path)
    os.makedirs(state_root, mode=0o755, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".best-val-", dir=state_root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, tracker_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return improved, doc


def _read_best_ckpt_state(best_path: str) -> tuple[int | None, bool]:
    """Return `(stored_step, has_best_metric)` from an existing `best_ckpt.tar`."""
    import os

    if not os.path.isfile(best_path) or os.path.islink(best_path):
        return None, False
    try:
        import torch

        ck = torch.load(best_path, map_location="cpu", weights_only=False)
    except Exception:
        return None, False
    if not isinstance(ck, dict):
        return None, False
    raw_step = ck.get("num_batches_seen")
    if raw_step is None:
        raw_step = ck.get("global_step")
    try:
        stored_step = int(raw_step) if raw_step is not None else None
    except (TypeError, ValueError):
        stored_step = None
    has_metric = ck.get("best_validation_metric") is not None
    return stored_step, has_metric


def decide_best_checkpoint_write(
    state_root: str,
    *,
    step: int,
    best_path: str,
    latest_ckpt_src: str,
    val_metric: float | None = None,
    metric_name: str = "val_loss",
) -> tuple[bool, str, float | None, float | None]:
    """Return `(write_best, best_src_path, last_val, best_val)` for `_mirror_*_ckpt`.

    When no finite validation metric has been recorded, `best_ckpt.tar` follows `latest_ckpt_src`
    on every segment. When a finite `best_value` is recorded at `best_step`, `best_ckpt.tar` is
    written whenever missing, previously unvalidated, or storing a step != `best_step`.
    """
    import json
    import math
    import os

    from ..errors import ValidationError

    if val_metric is not None and math.isfinite(float(val_metric)):
        record_validation_metric(
            state_root,
            step=int(step),
            value=float(val_metric),
            metric_name=metric_name,
            ckpt_path=latest_ckpt_src,
        )
    tracker_path = os.path.join(state_root, "best-validation.json")
    if os.path.islink(tracker_path):
        raise ValidationError(f"refusing symlinked {tracker_path}")
    if os.path.isfile(tracker_path):
        with open(tracker_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        raw_best = doc.get("best_value")
        raw_last = doc.get("last_value")
        best_val = float(raw_best) if raw_best is not None and math.isfinite(float(raw_best)) else None
        last_val = float(raw_last) if raw_last is not None and math.isfinite(float(raw_last)) else None
        best_step = int(doc["best_step"]) if doc.get("best_step") is not None else None
        recorded_src = str(doc.get("ckpt_path") or "")
        if best_val is not None and best_step is not None:
            stored_step, stored_has_metric = _read_best_ckpt_state(best_path)
            needs_sync = (stored_step != best_step) or (not stored_has_metric)
            if recorded_src and os.path.isfile(recorded_src):
                src = recorded_src
            elif best_step == int(step):
                src = latest_ckpt_src
            else:
                return False, latest_ckpt_src, last_val, best_val
            return needs_sync, src, last_val, best_val
    return True, latest_ckpt_src, None, None
