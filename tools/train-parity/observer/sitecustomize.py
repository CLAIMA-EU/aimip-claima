"""Cluster parity observer: fingerprint the reference trainer's initialized parameters before its first update."""
import hashlib
import json
import os
import sys
from pathlib import Path


def install():
    import fme
    import torch
    from aimip.train_exec import observe_smoke_batch_losses
    from fme.ace.train import train_config

    version = os.environ["PARITY_FME_VERSION"]
    source = Path(os.environ["PARITY_FME_SOURCE"]).resolve()
    if fme.__version__ != version or Path(fme.__file__).resolve().parent != source / "fme":
        raise RuntimeError(f"Reference import mismatch: {fme.__version__} at {fme.__file__}")
    pins = {"2026.1.1": "820af33b51076d180b8adef4545ed0b714e9a7cd90a492e28335b8703edea993",
            "2026.4.0": "b38ec1e5f9c1e6cb8b61515791a56f325857a059051fc9bcedf9345b542b7863"}
    if version in pins and hashlib.sha256((source / "fme/ace/stepper/single_module.py").read_bytes()).hexdigest() != pins[version]:
        raise RuntimeError(f"Reference stepper differs from staged author source for {version}")
    if version == "2026.10.0":
        cls, method = train_config.TrainConfig, "_get_stepper"
    else:
        cls, method = train_config.TrainBuilders, "get_stepper"
    original = getattr(cls, method)
    arm = os.environ.get("PARITY_ARM", "reference")

    def observed(self, *args, **kwargs):
        stepper = original(self, *args, **kwargs)
        path = Path(os.environ["PARITY_WORK"]) / f"{arm}-initial.json"
        if not path.exists():
            hashes = {}
            for index, module in enumerate(stepper.modules):
                for name, param in module.named_parameters():
                    if param.requires_grad:
                        data = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                        hashes[f"{index}.{name}"] = hashlib.sha256(memoryview(data)).hexdigest()
            ours = json.loads((path.parent / "ours/train-state/smoke-initial.json").read_text())["trainable"]
            files = ("__init__.py", "ace/train/train_config.py", "core/optimization.py",
                     "core/loss.py", "core/generics/trainer.py")
            source_hashes = {f: hashlib.sha256((source / "fme" / f).read_bytes()).hexdigest() for f in files}
            path.write_text(json.dumps({"trainable": hashes, "version": version, "source": str(source),
                                        "source_sha256": source_hashes}))
            if not hashes or hashes != ours:
                raise RuntimeError("Reference step-zero parameters differ from AIMIP; see the two initial receipts.")
        return observe_smoke_batch_losses(stepper)

    setattr(cls, method, observed)
    if arm == "buffered":
        # A buffered epoch has an even number of updates. Stop only after the
        # native trainer has committed its complete fifth optimizer update.
        from fme.core.generics.trainer import Trainer
        save = Trainer._save_restart_checkpoints

        def stop_after_five(self, *args, **kwargs):
            result = save(self, *args, **kwargs)
            if self.num_batches_seen == 5:
                raise SystemExit(0)
            return result

        Trainer._save_restart_checkpoints = stop_after_five


if os.environ.get("PARITY_WORK"):
    try:
        install()
    except Exception as exc:
        print(f"Parity observer initialization failed: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
