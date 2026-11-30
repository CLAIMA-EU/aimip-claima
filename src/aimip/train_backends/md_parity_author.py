"""Authors' arm of `aimip train parity md-1.5`: the published `CVAE.train_model` (`md/cvae.py:276-444`).

Run as `python -I -B -m aimip.train_backends.md_parity_author <run-dir> <out-dir> <updates>`, with `<run-dir>` the
parity plan that the aimip arm trains. Everything before the authors' call is done as the aimip arm does it, in
the same order, so both arms reach the call with the same weights and the same global generator state:
the same pinned `md` package (verified tree), the same normalised split, the same seeds, the same model build
from the published `weights.pt` and `config.pkl`. Then `model.train_model(training, validation, lr=...,
num_epochs=sch["epochs"], batch_size=...)` runs as published; `do_diffusion_every_n` keeps the authors' default
(20), as their script `scripts/train_conditional_pvae_on_era5.py:158-164` does, so `num_epochs >= 3` exercises
the `epoch % 20 == 2` denoising branch in both arms.

The one addition is a recorder on `model.compute_loss`: for each training call it evaluates the authors' weighted
sum (`md/cvae.py:366-370`, same terms, same order) on detached values and writes it to `parity-losses.jsonl`. It
returns the authors' terms unchanged and draws no random numbers.

Each epoch runs `batches_per_epoch = ceil(pairs / batch_size)` batches (the authors' call has no cap), so the
parity plan sizes the training split to `batches_per_epoch * batch_size` pairs with `num_epochs * batches_per_epoch
== updates`; anything else is refused.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys
from typing import Any

from ..errors import ConfigError, ExecutionError, ValidationError


def run(run_dir: str, out_dir: str, updates: int) -> int:
    import numpy as np
    import torch

    from ..md15 import select_md15_device
    from ..train_parity import enable_torch_determinism, read_torch_determinism_flags
    from ..train_plan import load_plan
    from .md import _atomic_torch_save, _build_model, _digest, _import_md, _normalise, _read_split, _read_stats
    from .md import _weighted_loss, _write_json

    if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
        enable_torch_determinism(seed=int(os.environ.get("AIMIP_PARITY_SEED", "0")),
                                 warn_only=os.environ.get("AIMIP_PARITY_WARN_ONLY") == "1")

    plan = load_plan(run_dir)
    if plan.get("backend") != "md":
        raise ConfigError(f"{run_dir} is not an md-1.5 training directory.")
    extra, sch = plan["backend_extra"], plan["schedule"]
    os.makedirs(out_dir, mode=0o755, exist_ok=True)
    device = select_md15_device("cuda:0", torch.cuda.is_available())
    snapshot = os.path.join(out_dir, ".aimip-md15-code")
    try:
        md_module = _import_md(extra, snapshot)
        stats = _read_stats(extra)
        train = _normalise(_read_split(plan["data"]["train"]), stats, None)
        valid = _normalise(_read_split(plan["data"]["valid"]), stats, train["masks"])
        batch = int(sch["batch_size"])
        num_epochs = int(sch["epochs"])
        batches_per_epoch = math.ceil(train["pairs"] / batch)
        if batches_per_epoch * num_epochs != int(updates):
            raise ValidationError(
                f"The training split gives {batches_per_epoch} batches/epoch x {num_epochs} epochs = "
                f"{batches_per_epoch * num_epochs}; the authors' arm needs exactly {updates}."
            )

        seed = int(sch["seed"])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed % (2**32 - 1))
        model, base_checked = _build_model(md_module, plan, device)
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or (plan["init"]["mode"] == "checkpoint" and not base_checked):
            raise ExecutionError("No trainable parameters or checkpoint weights verified at initialization.")
        _write_json(os.path.join(out_dir, "initial.json"), {
            "trainable": {n: _digest(p) for n, p in trainable},
            "frozen": {},
            "base_parameters_checked": int(base_checked),
            "determinism_flags": read_torch_determinism_flags(),
            "environment_shims": [],
        })

        def split_dict(part: dict[str, Any]) -> dict[str, Any]:
            n = part["pairs"]
            return {"x": part["state"][:n], "y": part["state"][1:n + 1],
                    "x_forcing": part["forcing"][:n], "y_forcing": part["forcing"][1:n + 1],
                    "x_months": part["months"][:n], "y_months": part["months"][1:n + 1]}

        losses_path = os.path.join(out_dir, "parity-losses.jsonl")
        open(losses_path, "w", encoding="utf-8").close()
        published = model.compute_loss
        sig = inspect.signature(published)
        seen = {"steps": 0, "denoise_steps": 0}

        def recorded(*args: Any, **kwargs: Any) -> Any:
            terms = published(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            if not bound.arguments.get("validation", False):
                is_denoise = bool(bound.arguments.get("denoise", False))
                with torch.no_grad():
                    value = float(_weighted_loss(model, {k: v.detach() for k, v in terms.items()}).item())
                seen["steps"] += 1
                if is_denoise:
                    seen["denoise_steps"] += 1
                with open(losses_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": seen["steps"], "loss_hex": value.hex(), "denoise": is_denoise}) + "\n")
            return terms

        model.compute_loss = recorded
        cwd = os.getcwd()
        os.chdir(out_dir)  # the authors' call writes its .best_*checkpoint<uuid>.pth files to the working directory
        try:
            model.train_model(split_dict(train), split_dict(valid), lr=float(sch["lr"]), num_epochs=num_epochs,
                              batch_size=batch)
        finally:
            os.chdir(cwd)
            model.compute_loss = published
        if seen["steps"] != int(updates):
            raise ExecutionError(f"The authors' train_model ran {seen['steps']} training steps, expected {updates}.")
        if num_epochs >= 3 and seen["denoise_steps"] < 1:
            raise ExecutionError(
                f"The authors' train_model ran {num_epochs} epochs without exercising denoise=True (epoch % 20 == 2)."
            )
        _atomic_torch_save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "global_step": seen["steps"],
                            "denoise_steps": seen["denoise_steps"]}, os.path.join(out_dir, "author-final.pt"))
        return 0
    finally:
        import shutil

        shutil.rmtree(snapshot, ignore_errors=True)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: python -m aimip.train_backends.md_parity_author <run-dir> <out-dir> <updates>", file=sys.stderr)
        return 2
    return run(argv[0], argv[1], int(argv[2]))


if __name__ == "__main__":
    from ..train_exec import _ensure_writable_home

    _ensure_writable_home()
    try:
        sys.exit(main(sys.argv[1:]))
    except (ConfigError, ExecutionError, ValidationError) as exc:
        print(f"aimip md-1.5 parity (authors' arm): {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
