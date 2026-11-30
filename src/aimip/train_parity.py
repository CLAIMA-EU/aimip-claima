"""Built-in training parity verification (`aimip train parity <model>`).

Torch-free at module import time: all `torch` calls stay inside explicit runtime helpers or the
deterministic `sitecustomize.py` wrapper injected into child trainer processes.

Every trainable model carries a data-only `train_reference` entry in `train_references.json`.
`aimip train parity <model>` runs both `aimip train` and the authors' own entry command in
deterministic mode on the same machine, same inputs, same initial checkpoint, and same seed,
comparing per-step losses and final weights bit-for-bit and writing `<out>/parity.json` plus a
per-(model, machine) Markdown row for `docs/training-parity.md`.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .errors import ConfigError, ExecutionError, ValidationError
from .train_plan import sha256_file

PARITY_SCHEMA = "aimip-train-parity v1"
REFERENCES_SCHEMA = "aimip-train-references v1"
VALID_PARITY_STATUSES: frozenset[str] = frozenset(
    {
        "bit-identical",
        "bit-identical-weights",
        "within-noise",
        "not-yet",
        "no-public-recipe",
        "refused",
        "aimip-extension",
    }
)
# Static registry must never carry hand-written measured verdicts; those come only from parity.json.
STATIC_REGISTRY_STATUSES: frozenset[str] = frozenset({"not-yet", "no-public-recipe", "refused", "aimip-extension"})
VALID_VERDICTS: frozenset[str] = frozenset(
    {"bit-identical", "bit-identical-weights", "within-noise", "unaudited", "failed"}
)
BIT_IDENTICAL_WEIGHTS_MAX_REL_LOSS: float = 1.0e-6
_VERDICT_SEVERITY_ORDER: dict[str, int] = {
    "failed": 0,
    "unaudited": 1,
    "within-noise": 2,
    "bit-identical-weights": 3,
    "bit-identical": 4,
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT40_RE = re.compile(r"^[0-9a-f]{40}$")
_FORBIDDEN_USER_KEY_LEAVES: frozenset[str] = frozenset(
    {"precision", "amp", "use_amp", "dtype", "mixed_precision", "bf16", "fp16", "tf32"}
)
_NONDET_OP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"([A-Za-z0-9_.:-]+)\s+does not have a deterministic implementation", re.IGNORECASE),
    re.compile(r"Deterministic behavior was enabled.*?([A-Za-z0-9_.:-]+)\s+is not deterministic", re.IGNORECASE),
    re.compile(r"non-deterministic\s+op(?:erator)?\s+['\"]?([A-Za-z0-9_.:-]+)['\"]?", re.IGNORECASE),
)

_DETERMINISTIC_SITECUSTOMIZE = '''"""Injected by `aimip train parity`: enable deterministic PyTorch kernels in both arms."""
import hashlib as _hashlib
import json as _json
import os
import random
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["HYDRA_FULL_ERROR"] = "1"

if os.environ.get("AIMIP_PARITY_DETERMINISTIC") == "1":
    _seed = int(os.environ.get("AIMIP_PARITY_SEED", "0"))
    _warn_only = os.environ.get("AIMIP_PARITY_WARN_ONLY", "0") == "1"
    random.seed(_seed)
    try:
        import numpy as _np
        _np.random.seed(_seed)
    except Exception:
        pass
    try:
        import torch as _torch
        _torch.manual_seed(_seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(_seed)
        _torch.use_deterministic_algorithms(True, warn_only=_warn_only)
        if _warn_only and not getattr(_torch.use_deterministic_algorithms, "_aimip_warn_locked", False):
            _orig_uda = _torch.use_deterministic_algorithms

            def _locked_uda(_mode, *, warn_only=False, **_kw):
                return _orig_uda(bool(_mode), warn_only=True, **_kw)

            _locked_uda._aimip_warn_locked = True
            _torch.use_deterministic_algorithms = _locked_uda
        if hasattr(_torch.backends, "cudnn"):
            _cudnn = _torch.backends.cudnn
            _cudnn.benchmark = False
            _cudnn.deterministic = True
            if hasattr(_cudnn, "allow_tf32"):
                _cudnn.allow_tf32 = False
            _cudnn_cls = type(_cudnn)
            if not getattr(_cudnn_cls, "_aimip_det_locked", False):
                _orig_cudnn_setattr = _cudnn_cls.__setattr__

                def _locked_cudnn_setattr(self, _attr, _val):
                    if self is _cudnn and _attr == "benchmark" and _val:
                        return _orig_cudnn_setattr(self, _attr, False)
                    if self is _cudnn and _attr == "deterministic" and not _val:
                        return _orig_cudnn_setattr(self, _attr, True)
                    if self is _cudnn and _attr == "allow_tf32" and _val:
                        return _orig_cudnn_setattr(self, _attr, False)
                    return _orig_cudnn_setattr(self, _attr, _val)

                _cudnn_cls.__setattr__ = _locked_cudnn_setattr
                _cudnn_cls._aimip_det_locked = True
        if hasattr(_torch.backends, "cuda") and hasattr(_torch.backends.cuda, "matmul"):
            _mm = _torch.backends.cuda.matmul
            _mm.allow_tf32 = False
            _mm_cls = type(_mm)
            if not getattr(_mm_cls, "_aimip_det_locked", False):
                _orig_mm_setattr = _mm_cls.__setattr__

                def _locked_mm_setattr(self, _attr, _val):
                    if self is _mm and _attr == "allow_tf32" and _val:
                        return _orig_mm_setattr(self, _attr, False)
                    return _orig_mm_setattr(self, _attr, _val)

                _mm_cls.__setattr__ = _locked_mm_setattr
                _mm_cls._aimip_det_locked = True
        if hasattr(_torch, "set_float32_matmul_precision") and not getattr(
            _torch.set_float32_matmul_precision, "_aimip_det_locked", False
        ):
            _orig_set_f32 = _torch.set_float32_matmul_precision

            def _locked_set_f32(_prec):
                return _orig_set_f32("highest")

            _locked_set_f32._aimip_det_locked = True
            _torch.set_float32_matmul_precision = _locked_set_f32
    except ImportError:
        if (
            os.environ.get("AIMIP_PARITY_GEOARCHES_LOG")
            or os.environ.get("AIMIP_PARITY_ARCHES_LOG")
            or os.environ.get("AIMIP_PARITY_SDYFF_LOG")
            or os.environ.get("AIMIP_PARITY_CREDIT_LOG")
            or os.environ.get("AIMIP_PARITY_CBOTTLE_LOG")
            or os.environ.get("AIMIP_PARITY_REQUIRE_TORCH") == "1"
        ):
            raise

if os.environ.get("AIMIP_PARITY_GEOARCHES_LOG"):
    import lightning as _L
    import torch as _torch

    _parity_log_path = os.environ["AIMIP_PARITY_GEOARCHES_LOG"]
    _parity_init_path = os.environ.get("AIMIP_PARITY_GEOARCHES_INIT", "")
    _parity_td_compat = os.environ.get("AIMIP_PARITY_GEOARCHES_TD_COMPAT") == "1"

    def _parity_read_det_flags():
        _cudnn = getattr(_torch.backends, "cudnn", None)
        _matmul = getattr(getattr(_torch.backends, "cuda", None), "matmul", None)
        return {
            "torch_deterministic_algorithms": bool(_torch.are_deterministic_algorithms_enabled()),
            "torch_deterministic_warn_only": bool(_torch.is_deterministic_algorithms_warn_only_enabled()),
            "cudnn_benchmark": bool(_cudnn.benchmark) if _cudnn is not None else None,
            "cudnn_deterministic": bool(_cudnn.deterministic) if _cudnn is not None else None,
            "cudnn_allow_tf32": bool(getattr(_cudnn, "allow_tf32", False)) if _cudnn is not None else None,
            "cuda_matmul_allow_tf32": bool(getattr(_matmul, "allow_tf32", False)) if _matmul is not None else None,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        }

    def _parity_tdigest(_t):
        _c = _t.detach().cpu()
        if _c.is_complex():
            _c = _torch.view_as_real(_c)
        _raw = _c.contiguous().reshape(-1).view(_torch.uint8).numpy()
        return _hashlib.sha256(memoryview(_raw)).hexdigest()

    def _parity_norm_batch(_batch):
        if isinstance(_batch, dict):
            for _v in _batch.values():
                if hasattr(_v, "auto_batch_size_"):
                    _v.auto_batch_size_()

    def _parity_apply_td_compat(_mod):
        if getattr(_mod, "_aimip_parity_td_compat", False):
            return
        _emb = getattr(_mod, "embedder", None)
        if _emb is not None and hasattr(_emb, "decode"):
            _orig_dec = _emb.decode

            def _dec_compat(_x):
                _out = _orig_dec(_x)
                return _out.auto_batch_size_() if hasattr(_out, "auto_batch_size_") else _out

            _emb.decode = _dec_compat
        _det = getattr(_mod, "det_model", None)
        if _det is not None and hasattr(_det, "register_forward_hook"):
            _det.register_forward_hook(
                lambda _m, _i, _o: _o.auto_batch_size_() if hasattr(_o, "auto_batch_size_") else _o
            )
        _mod._aimip_parity_td_compat = True

    class _ParityAuthorCallback(_L.Callback):
        """Read-only parity observer for plain `python -m geoarches.main_hydra`."""

        def __init__(self):
            self._fh = None
            self._last_step = -1

        def on_fit_start(self, trainer, pl_module):
            if _parity_td_compat:
                _parity_apply_td_compat(pl_module)
            if not getattr(trainer, "is_global_zero", True):
                return
            if _parity_init_path and not os.path.exists(_parity_init_path):
                _trainable = {}
                _frozen = {}
                for _name, _param in pl_module.named_parameters():
                    if _parity_td_compat and _name.startswith("det_model."):
                        _frozen[_name] = _parity_tdigest(_param)
                    elif _param.requires_grad:
                        _trainable[_name] = _parity_tdigest(_param)
                os.makedirs(os.path.dirname(_parity_init_path) or ".", exist_ok=True)
                with open(_parity_init_path, "w", encoding="utf-8") as _ifh:
                    _json.dump(
                        {
                            "trainable": _trainable,
                            "frozen": _frozen,
                            "determinism_flags": _parity_read_det_flags(),
                        },
                        _ifh,
                        sort_keys=True,
                    )
            os.makedirs(os.path.dirname(_parity_log_path) or ".", exist_ok=True)
            self._fh = open(_parity_log_path, "w", encoding="utf-8")

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if _parity_td_compat:
                _parity_norm_batch(batch)

        def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            if _parity_td_compat:
                _parity_norm_batch(batch)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if not getattr(trainer, "is_global_zero", True):
                return
            _step = int(trainer.global_step)
            if _step <= self._last_step:
                return
            _loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            if _loss is None:
                for _k in ("train_loss", "train/loss", "loss"):
                    if _k in trainer.callback_metrics:
                        _loss = trainer.callback_metrics[_k]
                        break
            if isinstance(_loss, _torch.Tensor):
                _val = float(_loss.detach().mean().cpu().item())
            else:
                _val = float(_loss)
            self._last_step = _step
            if self._fh is not None:
                self._fh.write(_json.dumps({"step": _step, "loss": _val, "loss_hex": _val.hex()}) + "\\n")
                self._fh.flush()

        def on_fit_end(self, trainer, pl_module):
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    _orig_trainer_fit = _L.Trainer.fit
    if not getattr(_orig_trainer_fit, "_aimip_parity_wrapped", False):
        def _parity_trainer_fit(self, model, *args, **kwargs):
            if not any(isinstance(_cb, _ParityAuthorCallback) for _cb in getattr(self, "callbacks", [])):
                self.callbacks.append(_ParityAuthorCallback())
            return _orig_trainer_fit(self, model, *args, **kwargs)

        _parity_trainer_fit._aimip_parity_wrapped = True
        _L.Trainer.fit = _parity_trainer_fit

if os.environ.get("AIMIP_PARITY_ARCHES_LOG"):
    import lightning as _L
    import torch as _torch

    _arches_log_path = os.environ["AIMIP_PARITY_ARCHES_LOG"]
    _arches_init_path = os.environ.get("AIMIP_PARITY_ARCHES_INIT", "")
    _arches_exp_dir = os.environ.get("AIMIP_PARITY_ARCHES_EXP_DIR", "")
    _arches_gpus = int(os.environ.get("AIMIP_PARITY_ARCHES_GPUS", "1"))

    def _arches_read_det_flags():
        _cudnn = getattr(_torch.backends, "cudnn", None)
        _matmul = getattr(getattr(_torch.backends, "cuda", None), "matmul", None)
        return {
            "torch_deterministic_algorithms": bool(_torch.are_deterministic_algorithms_enabled()),
            "torch_deterministic_warn_only": bool(_torch.is_deterministic_algorithms_warn_only_enabled()),
            "cudnn_benchmark": bool(_cudnn.benchmark) if _cudnn is not None else None,
            "cudnn_deterministic": bool(_cudnn.deterministic) if _cudnn is not None else None,
            "cudnn_allow_tf32": bool(getattr(_cudnn, "allow_tf32", False)) if _cudnn is not None else None,
            "cuda_matmul_allow_tf32": bool(getattr(_matmul, "allow_tf32", False)) if _matmul is not None else None,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        }

    def _arches_tdigest(_t):
        _c = _t.detach().cpu()
        if _c.is_complex():
            _c = _torch.view_as_real(_c)
        _raw = _c.contiguous().reshape(-1).view(_torch.uint8).numpy()
        return _hashlib.sha256(memoryview(_raw)).hexdigest()

    class _ParityArchesCallback(_L.Callback):
        """Read-only parity observer for plain `python main_hydra.py` on ArchesClimate-SSP."""

        def __init__(self):
            self._fh = None
            self._last_step = -1

        def on_fit_start(self, trainer, pl_module):
            if not getattr(trainer, "is_global_zero", True):
                return
            if _arches_init_path and not os.path.exists(_arches_init_path):
                _trainable = {
                    _name: _arches_tdigest(_param)
                    for _name, _param in pl_module.named_parameters()
                    if _param.requires_grad
                }
                os.makedirs(os.path.dirname(_arches_init_path) or ".", exist_ok=True)
                with open(_arches_init_path, "w", encoding="utf-8") as _ifh:
                    _json.dump(
                        {
                            "trainable": _trainable,
                            "frozen": {},
                            "determinism_flags": _arches_read_det_flags(),
                        },
                        _ifh,
                        sort_keys=True,
                    )
            os.makedirs(os.path.dirname(_arches_log_path) or ".", exist_ok=True)
            self._fh = open(_arches_log_path, "w", encoding="utf-8")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if not getattr(trainer, "is_global_zero", True):
                return
            _step = int(trainer.global_step)
            if _step <= self._last_step:
                return
            _loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            if _loss is None:
                for _k in ("train_loss", "train/loss", "loss"):
                    if _k in trainer.callback_metrics:
                        _loss = trainer.callback_metrics[_k]
                        break
            if isinstance(_loss, _torch.Tensor):
                _val = float(_loss.detach().mean().cpu().item())
            else:
                _val = float(_loss)
            self._last_step = _step
            if self._fh is not None:
                self._fh.write(_json.dumps({"step": _step, "loss": _val, "loss_hex": _val.hex()}) + "\\n")
                self._fh.flush()

        def on_train_end(self, trainer, pl_module):
            if not getattr(trainer, "is_global_zero", True):
                return
            _step = int(trainer.global_step)
            if _step > 0 and _arches_exp_dir:
                _ckpt_dir = os.path.join(_arches_exp_dir, "checkpoints")
                os.makedirs(_ckpt_dir, exist_ok=True)
                _target = os.path.join(_ckpt_dir, f"step-{_step:06d}.ckpt")
                if not os.path.isfile(_target):
                    trainer.save_checkpoint(_target)

        def on_fit_end(self, trainer, pl_module):
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    _orig_arches_init = _L.Trainer.__init__
    if not getattr(_orig_arches_init, "_aimip_arches_init_wrapped", False):
        def _parity_arches_init(self, *args, **kwargs):
            if _torch.cuda.is_available() and _arches_gpus >= 1:
                kwargs["devices"] = _arches_gpus
            else:
                kwargs["devices"] = 1
            return _orig_arches_init(self, *args, **kwargs)

        _parity_arches_init._aimip_arches_init_wrapped = True
        _L.Trainer.__init__ = _parity_arches_init

    _orig_arches_fit = _L.Trainer.fit
    if not getattr(_orig_arches_fit, "_aimip_arches_fit_wrapped", False):
        def _parity_arches_fit(self, model, *args, **kwargs):
            _mcfg = getattr(model, "cfg", None)
            if _mcfg is not None and hasattr(_mcfg, "_get_root"):
                try:
                    from omegaconf import OmegaConf as _OC
                    _OC.resolve(_mcfg._get_root())
                except Exception:
                    pass
            if not any(isinstance(_cb, _ParityArchesCallback) for _cb in getattr(self, "callbacks", [])):
                self.callbacks.append(_ParityArchesCallback())
            return _orig_arches_fit(self, model, *args, **kwargs)

        _parity_arches_fit._aimip_arches_fit_wrapped = True
        _L.Trainer.fit = _parity_arches_fit

if os.environ.get("AIMIP_PARITY_SDYFF_LOG"):
    import types as _types
    import torch as _torch
    import pytorch_lightning as _pl

    _sdyff_log_path = os.environ["AIMIP_PARITY_SDYFF_LOG"]
    _sdyff_init_path = os.environ.get("AIMIP_PARITY_SDYFF_INIT", "")
    _sdyff_ckpt_dir = os.environ.get("AIMIP_PARITY_SDYFF_CKPT_DIR", "")
    _sdyff_code_dir = os.environ.get("AIMIP_PARITY_SDYFF_CODE_DIR", "")
    _sdyff_ipol_ckpt = os.environ.get("AIMIP_PARITY_SDYFF_IPOL_CKPT", "")
    _sdyff_ipol_cfg = os.environ.get("AIMIP_PARITY_SDYFF_IPOL_CFG", "")

    try:
        import apex.normalization  # noqa: F401
    except ImportError:
        _apex_pkg = _types.ModuleType("apex")
        _apex_pkg.__path__ = []
        _apex_norm = _types.ModuleType("apex.normalization")
        _apex_norm.FusedLayerNorm = _torch.nn.LayerNorm
        _apex_pkg.normalization = _apex_norm
        sys.modules["apex"] = _apex_pkg
        sys.modules["apex.normalization"] = _apex_norm

    if _sdyff_code_dir and _sdyff_ipol_ckpt and _sdyff_ipol_cfg:
        from aimip.sdyff import install_sdyff_offline_runtime_hooks as _install_sdyff_hooks
        _install_sdyff_hooks(
            _sdyff_code_dir,
            interpolator_ckpt=_sdyff_ipol_ckpt,
            interpolator_cfg=_sdyff_ipol_cfg,
            require_all_hooks=False,
        )

    def _sdyff_read_det_flags():
        _cudnn = getattr(_torch.backends, "cudnn", None)
        _matmul = getattr(getattr(_torch.backends, "cuda", None), "matmul", None)
        return {
            "torch_deterministic_algorithms": bool(_torch.are_deterministic_algorithms_enabled()),
            "torch_deterministic_warn_only": bool(_torch.is_deterministic_algorithms_warn_only_enabled()),
            "cudnn_benchmark": bool(_cudnn.benchmark) if _cudnn is not None else None,
            "cudnn_deterministic": bool(_cudnn.deterministic) if _cudnn is not None else None,
            "cudnn_allow_tf32": bool(getattr(_cudnn, "allow_tf32", False)) if _cudnn is not None else None,
            "cuda_matmul_allow_tf32": bool(getattr(_matmul, "allow_tf32", False)) if _matmul is not None else None,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        }

    def _sdyff_tdigest(_t):
        _c = _t.detach().cpu()
        if _c.is_complex():
            _c = _torch.view_as_real(_c)
        _raw = _c.contiguous().reshape(-1).view(_torch.uint8).numpy()
        return _hashlib.sha256(memoryview(_raw)).hexdigest()

    class _ParitySdyffCallback(_pl.Callback):
        """Read-only parity observer for plain `python run.py experiment=fv3gfs_dyffusion`."""

        def __init__(self):
            self._fh = None
            self._last_step = -1

        def on_fit_start(self, trainer, pl_module):
            if not getattr(trainer, "is_global_zero", True):
                return
            self._ipol0 = {
                _n: _sdyff_tdigest(_p) for _n, _p in pl_module.named_parameters() if _n.startswith("model.interpolator.")
            }
            if _sdyff_init_path and not os.path.exists(_sdyff_init_path):
                _trainable = {}
                _frozen = {}
                for _name, _param in pl_module.named_parameters():
                    if _name.startswith("model.interpolator."):
                        _frozen[_name] = _sdyff_tdigest(_param)
                    elif _param.requires_grad:
                        _trainable[_name] = _sdyff_tdigest(_param)
                os.makedirs(os.path.dirname(_sdyff_init_path) or ".", exist_ok=True)
                with open(_sdyff_init_path, "w", encoding="utf-8") as _ifh:
                    _json.dump(
                        {
                            "trainable": _trainable,
                            "frozen": _frozen,
                            "determinism_flags": _sdyff_read_det_flags(),
                        },
                        _ifh,
                        sort_keys=True,
                    )
            os.makedirs(os.path.dirname(_sdyff_log_path) or ".", exist_ok=True)
            self._fh = open(_sdyff_log_path, "w", encoding="utf-8")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if not getattr(trainer, "is_global_zero", True):
                return
            _step = int(trainer.global_step)
            if _step <= self._last_step:
                return
            _loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            if _loss is None:
                for _k in ("train/loss", "train_loss", "loss"):
                    if _k in trainer.callback_metrics:
                        _loss = trainer.callback_metrics[_k]
                        break
            if isinstance(_loss, _torch.Tensor):
                _val = float(_loss.detach().mean().cpu().item())
            else:
                _val = float(_loss)
            self._last_step = _step
            if self._fh is not None:
                self._fh.write(_json.dumps({"step": _step, "loss": _val, "loss_hex": _val.hex()}) + "\\n")
                self._fh.flush()

        def on_train_end(self, trainer, pl_module):
            if not getattr(trainer, "is_global_zero", True):
                return
            _ipol_now = {
                _n: _sdyff_tdigest(_p) for _n, _p in pl_module.named_parameters() if _n.startswith("model.interpolator.")
            }
            if getattr(self, "_ipol0", None) and _ipol_now != self._ipol0:
                raise RuntimeError("aimip parity: frozen interpolator changed during the authors' run")
            _step = int(trainer.global_step)
            if _step > 0 and _sdyff_ckpt_dir:
                os.makedirs(_sdyff_ckpt_dir, exist_ok=True)
                _target = os.path.join(_sdyff_ckpt_dir, "last.ckpt")
                _need = True
                if os.path.isfile(_target):
                    try:
                        _ck = _torch.load(_target, map_location="cpu", weights_only=False)
                        _need = int(_ck.get("global_step", 0)) < _step
                    except Exception:
                        _need = True
                if _need:
                    trainer.save_checkpoint(_target)

        def on_fit_end(self, trainer, pl_module):
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    _orig_sdyff_fit = _pl.Trainer.fit
    if not getattr(_orig_sdyff_fit, "_aimip_sdyff_fit_wrapped", False):
        def _parity_sdyff_fit(self, model, *args, **kwargs):
            if not any(isinstance(_cb, _ParitySdyffCallback) for _cb in getattr(self, "callbacks", [])):
                self.callbacks.append(_ParitySdyffCallback())
            return _orig_sdyff_fit(self, model, *args, **kwargs)

        _parity_sdyff_fit._aimip_sdyff_fit_wrapped = True
        _pl.Trainer.fit = _parity_sdyff_fit

if os.environ.get("AIMIP_PARITY_CREDIT_LOG"):
    import math as _math
    import types as _types
    import torch as _torch

    _credit_shims = []
    try:
        import optuna as _optuna_check  # noqa: F401
    except ImportError:
        _opt_mod = _types.ModuleType("optuna")

        class _TrialPruned(RuntimeError):
            pass

        _opt_mod.TrialPruned = _TrialPruned
        sys.modules["optuna"] = _opt_mod
        _credit_shims.append("optuna")
    try:
        from echo.src.base_objective import BaseObjective as _bo_check  # noqa: F401
    except ImportError:
        _echo_pkg = _types.ModuleType("echo")
        _echo_pkg.__path__ = []
        _echo_src = _types.ModuleType("echo.src")
        _echo_src.__path__ = []
        _echo_bo = _types.ModuleType("echo.src.base_objective")

        class _BaseObjective:
            def __init__(self, *_a, **_kw):
                pass

        _echo_bo.BaseObjective = _BaseObjective
        _echo_src.base_objective = _echo_bo
        _echo_pkg.src = _echo_src
        sys.modules["echo"] = _echo_pkg
        sys.modules["echo.src"] = _echo_src
        sys.modules["echo.src.base_objective"] = _echo_bo
        _credit_shims.append("echo.src.base_objective")

    import credit as _credit_pkg
    import credit.trainers.trainerERA5 as _credit_tmod

    _credit_src = os.path.realpath(os.environ.get("AIMIP_PARITY_CREDIT_SOURCE") or "")
    if _credit_src:
        _credit_file = os.path.realpath(getattr(_credit_pkg, "__file__", "") or "")
        if _credit_file and not _credit_file.startswith(_credit_src + os.sep):
            raise RuntimeError(f"Authors' credit import mismatch: {_credit_file} (expected under {_credit_src})")

    _credit_log_path = os.environ["AIMIP_PARITY_CREDIT_LOG"]
    _credit_init_path = os.environ.get("AIMIP_PARITY_CREDIT_INIT", "")
    _credit_step = [0]
    _credit_init_done = [False]

    def _credit_tdigest(_t):
        _c = _t.detach().cpu()
        if _c.is_complex():
            _c = _torch.view_as_real(_c)
        _raw = _c.contiguous().reshape(-1).view(_torch.uint8).numpy()
        return _hashlib.sha256(memoryview(_raw)).hexdigest()

    _orig_credit_epoch = _credit_tmod.Trainer.train_one_epoch
    if not getattr(_orig_credit_epoch, "_aimip_credit_wrapped", False):
        def _parity_credit_epoch(self, *_a, **_kw):
            if not _credit_init_done[0]:
                _raw_m = self.model.module if hasattr(self.model, "module") else self.model
                _tr = {n: _credit_tdigest(p) for n, p in _raw_m.named_parameters() if p.requires_grad}
                _fr = {n: _credit_tdigest(p) for n, p in _raw_m.named_parameters() if not p.requires_grad}
                _cudnn = getattr(_torch.backends, "cudnn", None)
                _matmul = getattr(getattr(_torch.backends, "cuda", None), "matmul", None)
                _det = {
                    "torch_deterministic_algorithms": bool(_torch.are_deterministic_algorithms_enabled()),
                    "torch_deterministic_warn_only": bool(
                        _torch.is_deterministic_algorithms_warn_only_enabled()
                    )
                    if hasattr(_torch, "is_deterministic_algorithms_warn_only_enabled")
                    else None,
                    "cudnn_benchmark": bool(_cudnn.benchmark) if _cudnn is not None else None,
                    "cudnn_deterministic": bool(_cudnn.deterministic) if _cudnn is not None else None,
                    "cudnn_allow_tf32": bool(getattr(_cudnn, "allow_tf32", False)) if _cudnn is not None else None,
                    "cuda_matmul_allow_tf32": bool(getattr(_matmul, "allow_tf32", False))
                    if _matmul is not None
                    else None,
                    "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                    "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                    "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                }
                if _credit_init_path:
                    os.makedirs(os.path.dirname(_credit_init_path), exist_ok=True)
                    with open(_credit_init_path, "w", encoding="utf-8") as _ifh:
                        _json.dump(
                            {
                                "trainable": _tr,
                                "frozen": _fr,
                                "determinism_flags": _det,
                                "environment_shims": list(_credit_shims),
                            },
                            _ifh,
                            sort_keys=True,
                        )
                _credit_init_done[0] = True
            _res = _orig_credit_epoch(self, *_a, **_kw)
            _losses = list((_res or {}).get("train_loss") or [])
            os.makedirs(os.path.dirname(_credit_log_path), exist_ok=True)
            with open(_credit_log_path, "a", encoding="utf-8") as _lfh:
                for _raw_v in _losses:
                    _val = float(_raw_v)
                    _credit_step[0] += 1
                    if not _math.isfinite(_val):
                        raise RuntimeError(f"Non-finite author training loss at step {_credit_step[0]}: {_val}")
                    _lfh.write(_json.dumps({"step": _credit_step[0], "loss": _val, "loss_hex": _val.hex()}) + "\\n")
                _lfh.flush()
            return _res

        _parity_credit_epoch._aimip_credit_wrapped = True
        _credit_tmod.Trainer.train_one_epoch = _parity_credit_epoch

if os.environ.get("AIMIP_PARITY_CBOTTLE_LOG"):
    import math as _math
    import types as _types
    import torch as _torch

    _cb_shims = []
    try:
        import torch.utils.tensorboard as _cb_tb_check  # noqa: F401
    except ImportError:
        import torch.utils as _cb_tutils

        _tb_mod = _types.ModuleType("torch.utils.tensorboard")

        class _NoOpSummaryWriter:
            def __init__(self, *_a, **_kw):
                pass

            def add_scalar(self, *_a, **_kw):
                pass

            def add_figure(self, *_a, **_kw):
                pass

            def flush(self):
                pass

            def close(self):
                pass

        _tb_mod.SummaryWriter = _NoOpSummaryWriter
        sys.modules["torch.utils.tensorboard"] = _tb_mod
        setattr(_cb_tutils, "tensorboard", _tb_mod)
        _cb_shims.append("torch.utils.tensorboard")

    import cbottle.checkpointing as _cb_ckpt_mod
    import cbottle.models as _cb_models_mod
    import cbottle.training.loop as _cb_loop_mod

    _cb_log_path = os.environ["AIMIP_PARITY_CBOTTLE_LOG"]
    _cb_init_path = os.environ.get("AIMIP_PARITY_CBOTTLE_INIT", "")
    _cb_data_path = os.environ["AIMIP_PARITY_CBOTTLE_DATA"]
    _cb_init_ckpt = os.environ.get("AIMIP_PARITY_CBOTTLE_INIT_CKPT", "")
    _cb_step = [0]
    _cb_init_done = [False]

    def _cb_tdigest(_t):
        _c = _t.detach().cpu()
        if _c.is_complex():
            _c = _torch.view_as_real(_c)
        _raw = _c.contiguous().reshape(-1).view(_torch.uint8).numpy()
        return _hashlib.sha256(memoryview(_raw)).hexdigest()

    _orig_cb_setup = _cb_loop_mod.TrainingLoopBase.setup
    if not getattr(_orig_cb_setup, "_aimip_cbottle_wrapped", False):
        def _parity_cb_setup(self, *_a, **_kw):
            _pinned_mcfg = None
            _pinned_binfo = None
            if _cb_init_ckpt:
                with _cb_ckpt_mod.Checkpoint(_cb_init_ckpt, "r") as _cr:
                    _pinned_mcfg = _cr.read_model_config()
                    _pinned_binfo = _cr.read_batch_info()

            _split = _torch.load(_cb_data_path, map_location="cpu", weights_only=True)
            _ns = int(_split["target"].shape[0])

            class _ParityCBDataset(_torch.utils.data.IterableDataset):
                def __init__(self_ds):
                    super().__init__()
                    self_ds.batch_info = _pinned_binfo

                def __iter__(self_ds):
                    _i = 0
                    while True:
                        _k = _i % _ns
                        _i += 1
                        yield {
                            "target": _split["target"][_k],
                            "condition": _split["condition"][_k],
                            "labels": _split["labels"][_k],
                            "day_of_year": _split["day_of_year"][_k],
                            "second_of_day": _split["second_of_day"][_k],
                        }

            def _parity_get_loaders(batch_gpu):
                _ds = _ParityCBDataset()
                _dl = _torch.utils.data.DataLoader(_ds, batch_size=int(batch_gpu), num_workers=0, pin_memory=False)
                return _ds, _dl, _dl

            self.get_data_loaders = _parity_get_loaders
            self.validate = lambda net=None: None
            if _pinned_mcfg is not None:
                _use_cpu_pad = not _torch.cuda.is_available()
                self.get_network = lambda: _cb_models_mod.get_model(
                    _pinned_mcfg, allow_second_order_derivatives=_use_cpu_pad
                )

            _ret = _orig_cb_setup(self, *_a, **_kw)

            if _cb_init_ckpt:
                self.resume_from_state(_cb_init_ckpt, optimizer=False, require_all=True)
                self.ema.load_state_dict(self.net.state_dict(), strict=True)

            _orig_ts = self.train_step

            def _observed_ts(*ts_a, **ts_kw):
                if not _cb_init_done[0]:
                    _tr = {n: _cb_tdigest(p) for n, p in self.net.named_parameters() if p.requires_grad}
                    _fr = {n: _cb_tdigest(p) for n, p in self.net.named_parameters() if not p.requires_grad}
                    _cudnn = getattr(_torch.backends, "cudnn", None)
                    _matmul = getattr(getattr(_torch.backends, "cuda", None), "matmul", None)
                    _det = {
                        "torch_deterministic_algorithms": bool(_torch.are_deterministic_algorithms_enabled()),
                        "torch_deterministic_warn_only": bool(
                            _torch.is_deterministic_algorithms_warn_only_enabled()
                        )
                        if hasattr(_torch, "is_deterministic_algorithms_warn_only_enabled")
                        else None,
                        "cudnn_benchmark": bool(_cudnn.benchmark) if _cudnn is not None else None,
                        "cudnn_deterministic": bool(_cudnn.deterministic) if _cudnn is not None else None,
                        "cudnn_allow_tf32": bool(getattr(_cudnn, "allow_tf32", False)) if _cudnn is not None else None,
                        "cuda_matmul_allow_tf32": bool(getattr(_matmul, "allow_tf32", False))
                        if _matmul is not None
                        else None,
                        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                    }
                    if _cb_init_path:
                        os.makedirs(os.path.dirname(_cb_init_path), exist_ok=True)
                        with open(_cb_init_path, "w", encoding="utf-8") as _ifh:
                            _json.dump(
                                {
                                    "trainable": _tr,
                                    "frozen": _fr,
                                    "determinism_flags": _det,
                                    "environment_shims": list(_cb_shims),
                                },
                                _ifh,
                                sort_keys=True,
                            )
                    _cb_init_done[0] = True
                _loss_t = _orig_ts(*ts_a, **ts_kw)
                _tlen = int(_loss_t.shape[2])
                _lmean = _loss_t.detach().sum().mul(float(self.loss_scaling) / (int(self.batch_gpu_total) * _tlen))
                _val = float(_lmean.cpu().item())
                _cb_step[0] += 1
                if not _math.isfinite(_val):
                    raise RuntimeError(f"Non-finite author cBottle loss at step {_cb_step[0]}: {_val}")
                os.makedirs(os.path.dirname(_cb_log_path), exist_ok=True)
                with open(_cb_log_path, "a", encoding="utf-8") as _lfh:
                    _lfh.write(_json.dumps({"step": _cb_step[0], "loss": _val, "loss_hex": _val.hex()}) + "\\n")
                    _lfh.flush()
                return _loss_t

            self.train_step = _observed_ts
            return _ret

        _parity_cb_setup._aimip_cbottle_wrapped = True
        _cb_loop_mod.TrainingLoopBase.setup = _parity_cb_setup

if os.environ.get("AIMIP_PARITY_DLESYM_LOG"):
    import inspect as _dl_inspect
    import math as _dl_math
    import threading as _dl_threading
    import types as _dl_types
    import torch as _torch

    _dl_shims = []
    try:
        import torch.utils.tensorboard as _dl_tb_check  # noqa: F401
    except ImportError:
        import torch.utils as _dl_tutils

        _tb_mod = _dl_types.ModuleType("torch.utils.tensorboard")

        class _NoOpSummaryWriter:
            def __init__(self, *_a, **_kw):
                pass

            def add_scalar(self, *_a, **_kw):
                pass

            def add_figure(self, *_a, **_kw):
                pass

            def flush(self):
                pass

            def close(self):
                pass

        _tb_mod.SummaryWriter = _NoOpSummaryWriter
        sys.modules["torch.utils.tensorboard"] = _tb_mod
        setattr(_dl_tutils, "tensorboard", _tb_mod)
        _dl_shims.append("torch.utils.tensorboard.SummaryWriter no-op stub (ImportError only)")

    try:
        import torchinfo as _dl_ti_check  # noqa: F401
    except ImportError:
        _ti_mod = _dl_types.ModuleType("torchinfo")
        _ti_mod.summary = lambda *_a, **_kw: None
        sys.modules["torchinfo"] = _ti_mod
        _dl_shims.append("torchinfo.summary no-op stub (ImportError only)")

    try:
        import gradient_descent_the_ultimate_optimizer as _dl_g_check  # noqa: F401
    except ImportError:
        _g_mod = _dl_types.ModuleType("gradient_descent_the_ultimate_optimizer")
        _g_mod.gdtuo = _dl_types.ModuleType("gradient_descent_the_ultimate_optimizer.gdtuo")
        sys.modules["gradient_descent_the_ultimate_optimizer"] = _g_mod
        _dl_shims.append("gradient_descent_the_ultimate_optimizer stub (unused scripts/train.py:13 import)")

    try:
        import torch.optim.lr_scheduler as _dl_lrs

        _dl_cos = _dl_lrs.CosineAnnealingLR
        if "verbose" not in _dl_inspect.signature(_dl_cos.__init__).parameters and not getattr(
            _dl_cos.__init__, "_aimip_verbose_shim", False
        ):
            _dl_orig_cos = _dl_cos.__init__

            def _dl_compat_cos(self, *_a, **_kw):
                _kw.pop("verbose", None)
                _dl_orig_cos(self, *_a, **_kw)

            _dl_compat_cos._aimip_verbose_shim = True
            _dl_cos.__init__ = _dl_compat_cos
            _dl_shims.append("CosineAnnealingLR ignores deprecated verbose kwarg removed in PyTorch 2.7+")
    except Exception:
        pass

    try:
        import numpy as _dl_np

        if not hasattr(_dl_np, "infty"):
            _dl_np.infty = _dl_np.inf
            _dl_shims.append("numpy.infty alias restored for NumPy 2.x (training/dlwp/utils.py:181,250)")
    except Exception:
        pass

    try:
        import pandas as _dl_pd

        try:
            _dl_pd.Timedelta("3H")
        except ValueError:
            if not getattr(_dl_pd.Timedelta, "_aimip_h_compat", False):
                _dl_orig_td = _dl_pd.Timedelta

                def _dl_compat_td(_val=None, *_a, **_kw):
                    if isinstance(_val, str) and _val.endswith("H") and _val[:-1].lstrip("+-").isdigit():
                        _val = _val[:-1] + "h"
                    return _dl_orig_td(_val, *_a, **_kw)

                _dl_compat_td._aimip_h_compat = True
                _dl_pd.Timedelta = _dl_compat_td
                _dl_shims.append("pandas.Timedelta uppercase-H compatibility for pandas 3.x")
    except Exception:
        pass

    import training.dlwp.trainer.trainer as _dl_trainer_mod
    from training.dlwp.utils import write_checkpoint as _dl_write_ckpt

    _dl_log_path = os.environ["AIMIP_PARITY_DLESYM_LOG"]
    _dl_init_path = os.environ.get("AIMIP_PARITY_DLESYM_INIT", "")
    _dl_step = [0]

    def _dl_tdigest(_t):
        _c = _t.detach().cpu()
        if _c.is_complex():
            _c = _torch.view_as_real(_c)
        _raw = _c.contiguous().reshape(-1).view(_torch.uint8).numpy()
        return _hashlib.sha256(memoryview(_raw)).hexdigest()

    _orig_dl_fit = _dl_trainer_mod.Trainer.fit
    if not getattr(_orig_dl_fit, "_aimip_dlesym_wrapped", False):
        def _parity_dl_fit(self, *_a, **_kw):
            _tr = {n: _dl_tdigest(p) for n, p in self.model.named_parameters() if p.requires_grad}
            _fr = {n: _dl_tdigest(p) for n, p in self.model.named_parameters() if not p.requires_grad}
            _cudnn = getattr(_torch.backends, "cudnn", None)
            _matmul = getattr(getattr(_torch.backends, "cuda", None), "matmul", None)
            _det = {
                "torch_deterministic_algorithms": bool(_torch.are_deterministic_algorithms_enabled()),
                "torch_deterministic_warn_only": bool(
                    _torch.is_deterministic_algorithms_warn_only_enabled()
                )
                if hasattr(_torch, "is_deterministic_algorithms_warn_only_enabled")
                else None,
                "cudnn_benchmark": bool(_cudnn.benchmark) if _cudnn is not None else None,
                "cudnn_deterministic": bool(_cudnn.deterministic) if _cudnn is not None else None,
                "cudnn_allow_tf32": bool(getattr(_cudnn, "allow_tf32", False)) if _cudnn is not None else None,
                "cuda_matmul_allow_tf32": bool(getattr(_matmul, "allow_tf32", False))
                if _matmul is not None
                else None,
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            }
            if _dl_init_path:
                os.makedirs(os.path.dirname(_dl_init_path), exist_ok=True)
                with open(_dl_init_path, "w", encoding="utf-8") as _ifh:
                    _json.dump(
                        {
                            "trainable": _tr,
                            "frozen": _fr,
                            "determinism_flags": _det,
                            "environment_shims": list(_dl_shims),
                        },
                        _ifh,
                        sort_keys=True,
                    )

            _orig_writer = self.writer
            if _orig_writer is not None and not getattr(_orig_writer, "_aimip_dlesym_wrapped", False):
                _orig_add_scalar = _orig_writer.add_scalar

                def _obs_add_scalar(tag="", scalar_value=None, global_step=0, **_skw):
                    _ret_w = _orig_add_scalar(tag=tag, scalar_value=scalar_value, global_step=global_step, **_skw)
                    if tag == "loss":
                        _val = float(scalar_value.item() if hasattr(scalar_value, "item") else scalar_value)
                        _dl_step[0] += 1
                        if not _dl_math.isfinite(_val):
                            raise RuntimeError(f"Non-finite author DLESyM loss at step {_dl_step[0]}: {_val}")
                        os.makedirs(os.path.dirname(_dl_log_path), exist_ok=True)
                        with open(_dl_log_path, "a", encoding="utf-8") as _lfh:
                            _lfh.write(_json.dumps({"step": _dl_step[0], "loss": _val, "loss_hex": _val.hex()}) + "\\n")
                            _lfh.flush()
                    return _ret_w

                _orig_writer.add_scalar = _obs_add_scalar
                _orig_writer._aimip_dlesym_wrapped = True

            try:
                return _orig_dl_fit(self, *_a, **_kw)
            finally:
                for _t in list(_dl_threading.enumerate()):
                    if _t is _dl_threading.current_thread():
                        continue
                    if getattr(_t, "_target", None) is _dl_write_ckpt:
                        _t.join(timeout=120.0)

        _parity_dl_fit._aimip_dlesym_wrapped = True
        _dl_trainer_mod.Trainer.fit = _parity_dl_fit

if os.environ.get("AIMIP_PARITY_SAMUDRA_LOG"):
    import math as _sm_math
    import torch as _torch
    import src.train_3D as _sm_train_mod

    _sm_log_path = os.environ["AIMIP_PARITY_SAMUDRA_LOG"]
    _sm_init_path = os.environ.get("AIMIP_PARITY_SAMUDRA_INIT", "")
    _sm_step = [0]

    def _sm_tdigest(_t):
        _c = _t.detach().cpu()
        if _c.is_complex():
            _c = _torch.view_as_real(_c)
        _raw = _c.contiguous().reshape(-1).view(_torch.uint8).numpy()
        return _hashlib.sha256(memoryview(_raw)).hexdigest()

    _orig_sm_run = _sm_train_mod.Trainer.run
    if not getattr(_orig_sm_run, "_aimip_samudra_wrapped", False):
        def _parity_sm_run(self, *_a, **_kw):
            _mod = self.model.module if hasattr(self.model, "module") else self.model
            _tr = {n: _sm_tdigest(p) for n, p in _mod.named_parameters() if p.requires_grad}
            _fr = {n: _sm_tdigest(p) for n, p in _mod.named_parameters() if not p.requires_grad}
            _opt_steps = set()
            _opt_state = getattr(self.optimizer, "state", None)
            if isinstance(_opt_state, dict):
                for _slot in _opt_state.values():
                    if isinstance(_slot, dict) and "step" in _slot:
                        _sv = _slot["step"]
                        _opt_steps.add(int(_sv.item() if hasattr(_sv, "item") else _sv))
            _init_opt_step = next(iter(_opt_steps)) if len(_opt_steps) == 1 else None
            _cudnn = getattr(_torch.backends, "cudnn", None)
            _matmul = getattr(getattr(_torch.backends, "cuda", None), "matmul", None)
            _det = {
                "torch_deterministic_algorithms": bool(_torch.are_deterministic_algorithms_enabled()),
                "torch_deterministic_warn_only": bool(
                    _torch.is_deterministic_algorithms_warn_only_enabled()
                )
                if hasattr(_torch, "is_deterministic_algorithms_warn_only_enabled")
                else None,
                "cudnn_benchmark": bool(_cudnn.benchmark) if _cudnn is not None else None,
                "cudnn_deterministic": bool(_cudnn.deterministic) if _cudnn is not None else None,
                "cudnn_allow_tf32": bool(getattr(_cudnn, "allow_tf32", False)) if _cudnn is not None else None,
                "cuda_matmul_allow_tf32": bool(getattr(_matmul, "allow_tf32", False))
                if _matmul is not None
                else None,
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            }
            if _sm_init_path:
                os.makedirs(os.path.dirname(_sm_init_path), exist_ok=True)
                with open(_sm_init_path, "w", encoding="utf-8") as _ifh:
                    _json.dump(
                        {
                            "trainable": _tr,
                            "frozen": _fr,
                            "initial_opt_step": _init_opt_step,
                            "start_epoch": int(getattr(self, "start_epoch", 1)),
                            "determinism_flags": _det,
                            "environment_shims": [
                                "OM4_wetmask(wetmask) and Grid_New.nc(area_C) materialized verbatim from OM4 coordinates",
                                "single-GPU env:// DDP (RANK=0, WORLD_SIZE=1) for init_distributed_mode",
                            ],
                        },
                        _ifh,
                        sort_keys=True,
                    )

            _orig_ml_update = _sm_train_mod.MetricLogger.update

            def _obs_sm_update(_ml_self, n=1, **_ukw):
                _orig_ml_update(_ml_self, n=n, **_ukw)
                if "loss" in _ukw and _ukw["loss"] is not None:
                    _val = float(_ukw["loss"].item() if hasattr(_ukw["loss"], "item") else _ukw["loss"])
                    _sm_step[0] += 1
                    if not _sm_math.isfinite(_val):
                        raise RuntimeError(f"Non-finite author Samudra loss at step {_sm_step[0]}: {_val}")
                    os.makedirs(os.path.dirname(_sm_log_path), exist_ok=True)
                    with open(_sm_log_path, "a", encoding="utf-8") as _lfh:
                        _lfh.write(_json.dumps({"step": _sm_step[0], "loss": _val, "loss_hex": _val.hex()}) + "\\n")
                        _lfh.flush()

            _sm_train_mod.MetricLogger.update = _obs_sm_update
            try:
                return _orig_sm_run(self, *_a, **_kw)
            finally:
                _sm_train_mod.MetricLogger.update = _orig_ml_update

        _parity_sm_run._aimip_samudra_wrapped = True
        _sm_train_mod.Trainer.run = _parity_sm_run

if os.environ.get("AIMIP_PARITY_FME_WORK"):
    import importlib as _importlib
    import logging as _logging
    import torch as _torch
    import fme as _fme
    _fme_mod_name = os.environ.get("AIMIP_PARITY_FME_MODULE") or "fme.ace.train"
    _fme_tc = _importlib.import_module(_fme_mod_name + ".train_config")
    from fme.core.optimization import NullOptimization as _NullOpt

    _fme_work = os.environ["AIMIP_PARITY_FME_WORK"]
    _fme_src = os.path.realpath(os.environ.get("AIMIP_PARITY_FME_SOURCE") or "")
    if _fme_src and os.path.realpath(os.path.dirname(_fme.__file__)) != os.path.join(_fme_src, "fme"):
        raise RuntimeError(f"Authors' fme import mismatch: {_fme.__file__} (expected under {_fme_src}/fme)")

    def _fme_read_det_flags():
        _cudnn = getattr(_torch.backends, "cudnn", None)
        _matmul = getattr(getattr(_torch.backends, "cuda", None), "matmul", None)
        return {
            "torch_deterministic_algorithms": bool(_torch.are_deterministic_algorithms_enabled()),
            "torch_deterministic_warn_only": bool(_torch.is_deterministic_algorithms_warn_only_enabled()),
            "cudnn_benchmark": bool(_cudnn.benchmark) if _cudnn is not None else None,
            "cudnn_deterministic": bool(_cudnn.deterministic) if _cudnn is not None else None,
            "cudnn_allow_tf32": bool(getattr(_cudnn, "allow_tf32", False)) if _cudnn is not None else None,
            "cuda_matmul_allow_tf32": bool(getattr(_matmul, "allow_tf32", False)) if _matmul is not None else None,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        }

    def _fme_tdigest(_t):
        _c = _t.detach().cpu()
        if _c.is_complex():
            _c = _torch.view_as_real(_c)
        _raw = _c.contiguous().reshape(-1).view(_torch.uint8).numpy()
        return _hashlib.sha256(memoryview(_raw)).hexdigest()

    def _fme_canon(_name, _t):
        # fme <= 2026.1 (and legacy wrapped_step) keeps SpectralConvS2 weights as (in, out, nlat, 2);
        # fme 2026.5 loads them through _add_singleton_group_dim + _reorder_weight_dims as (1, nlat, out, in, 2).
        # Applied identically to both arms so 4-D/4-D and 4-D/5-D compare bit-for-bit on the same axis order.
        if str(_name).endswith(("filter.filter.weight", "filterfilterweight")) and _t.ndim == 4:
            return _t.detach().unsqueeze(0).permute(0, 3, 2, 1, 4), True
        return _t, False

    def _fme_observe_losses(_stepper):
        _meth_name = "train_on_batch" if hasattr(_stepper, "train_on_batch") else "run_on_batch"
        _orig_tob = getattr(_stepper, _meth_name)
        _upd = [0]

        def _extract_btime(_batch_arg):
            def _pick_time_attr(_obj):
                if _obj is None:
                    return None
                for _attr in ("time", "times"):
                    _v = getattr(_obj, _attr, None)
                    if _v is not None and not callable(_v):
                        return _v
                return None

            _t_obj = _pick_time_attr(_batch_arg)
            if _t_obj is None:
                _t_obj = _pick_time_attr(getattr(_batch_arg, "atmosphere", None))
            if _t_obj is None and isinstance(_batch_arg, dict):
                _fr = None
                _caller = None
                try:
                    import inspect as _inspect

                    _fr = _inspect.currentframe()
                    _caller = _fr.f_back.f_back if (_fr is not None and _fr.f_back is not None) else None
                    for _ in range(2):
                        if _caller is None:
                            break
                        for _cand in _caller.f_locals.values():
                            if getattr(_cand, "data", None) is _batch_arg:
                                _ct = _pick_time_attr(_cand)
                                if _ct is not None:
                                    _t_obj = _ct
                                    break
                        if _t_obj is not None:
                            break
                        _ct = _pick_time_attr(_caller.f_locals.get("batch"))
                        if _ct is not None:
                            _t_obj = _ct
                            break
                        _caller = _caller.f_back
                except Exception:
                    pass
                finally:
                    del _fr, _caller
            if _t_obj is None:
                return None
            _vals = getattr(_t_obj, "values", _t_obj)
            try:
                _ndim = getattr(_vals, "ndim", 0)
                if _ndim == 2:
                    return [[str(_x) for _x in _row] for _row in _vals]
                if _ndim >= 1:
                    return [str(_x) for _x in _vals.reshape(-1)]
                return str(_vals)
            except Exception:
                return str(_vals)

        def _obs_tob(*_a, **_kw):
            _res = _orig_tob(*_a, **_kw)
            _opt = _kw.get("optimization", _a[1] if len(_a) > 1 else None)
            if _opt is not None and not isinstance(_opt, _NullOpt):
                _upd[0] += 1
                _metrics = _res.get_metrics() if hasattr(_res, "get_metrics") else _res.metrics
                _val = float(_metrics["loss"])
                _batch_arg = _kw.get("data", _kw.get("batch", _a[0] if _a else None))
                _btime = _extract_btime(_batch_arg)
                _rec = {"step": _upd[0], "loss_hex": _val.hex()}
                if _btime is not None:
                    _rec["batch_time"] = _btime
                _logging.info("AIMIP_SMOKE_UPDATE %s", _json.dumps(_rec))
            return _res

        setattr(_stepper, _meth_name, _obs_tob)
        return _stepper

    if hasattr(_fme_tc.TrainConfig, "_get_stepper"):
        _fme_cls, _fme_meth = _fme_tc.TrainConfig, "_get_stepper"
    elif hasattr(_fme_tc, "TrainBuilders"):
        _fme_cls, _fme_meth = _fme_tc.TrainBuilders, "get_stepper"
    else:
        _fme_stepper_mod = _importlib.import_module("fme.core.stepper")
        _fme_cls, _fme_meth = _fme_stepper_mod.SingleModuleStepperConfig, "get_stepper"
    _orig_get_stepper = getattr(_fme_cls, _fme_meth)

    def _parity_get_stepper(self, *_a, **_kw):
        _stepper = _orig_get_stepper(self, *_a, **_kw)
        _init_file = os.path.join(_fme_work, "initial.json")
        if not os.path.exists(_init_file):
            _hashes = {}
            _canon_keys = []
            for _idx, _mod in enumerate(_stepper.modules):
                for _name, _param in _mod.named_parameters():
                    if _param.requires_grad:
                        _ct, _was_c = _fme_canon(_name, _param)
                        if _was_c:
                            _canon_keys.append(f"{_idx}.{_name}")
                        _hashes[f"{_idx}.{_name}"] = _fme_tdigest(_ct)
            os.makedirs(_fme_work, exist_ok=True)
            import numpy as _np_rt
            with open(_init_file, "w", encoding="utf-8") as _fh:
                _json.dump(
                    {
                        "trainable": _hashes,
                        "frozen": {},
                        "layout_canonicalized": sorted(set(_canon_keys)),
                        "fme_version": getattr(_fme, "__version__", "unknown"),
                        "determinism_flags": _fme_read_det_flags(),
                        "runtime": {
                            "python_version": ".".join(str(_v) for _v in sys.version_info[:3]),
                            "torch_version": str(getattr(_torch, "__version__", "unknown")),
                            "cuda_version": getattr(getattr(_torch, "version", None), "cuda", None),
                            "numpy_version": str(getattr(_np_rt, "__version__", "unknown")),
                            "fme_version": str(getattr(_fme, "__version__", "unknown")),
                        },
                    },
                    _fh,
                    sort_keys=True,
                )
        return _fme_observe_losses(_stepper)

    setattr(_fme_cls, _fme_meth, _parity_get_stepper)
'''

_MATRIX_HEADING = "## Machine parity matrix"
_MATRIX_HEADER = (
    "| Model | Machine | Verdict | Deterministic | Max rel loss diff | "
    "Weight diff ‖ΔW‖ / ‖W‖ | Updates | Reference | Date |"
)
_MATRIX_SEP = "|---|---|---|---|---|---|---|---|---|"


# ----------------------------------------------------------------------------- registry (data only)


def default_references_path() -> Path:
    return Path(__file__).resolve().parent / "train_references.json"


def _is_valid_loss_diff_cause(cause: Any) -> bool:
    """Return True iff *cause* names the exact source lines responsible for a reported-loss reduction difference."""
    if not isinstance(cause, dict):
        return False
    summary = cause.get("summary")
    auth_lines = cause.get("author_source_lines")
    aimip_lines = cause.get("aimip_source_lines")
    return bool(
        isinstance(summary, str)
        and summary.strip()
        and isinstance(auth_lines, list)
        and len(auth_lines) > 0
        and all(isinstance(x, str) and x.strip() for x in auth_lines)
        and isinstance(aimip_lines, list)
        and len(aimip_lines) > 0
        and all(isinstance(x, str) and x.strip() for x in aimip_lines)
    )


def _validate_reference_entry(model: str, entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ConfigError(f"train_reference for {model!r} must be an object.", field="model")
    for req in ("source", "config", "entry", "user_keys", "status"):
        if req not in entry:
            raise ConfigError(f"train_reference for {model!r} missing required key {req!r}.", field="model")
    status = entry["status"]
    if status not in STATIC_REGISTRY_STATUSES:
        raise ConfigError(
            f"train_reference for {model!r} has invalid static registry status {status!r} "
            f"(expected one of {sorted(STATIC_REGISTRY_STATUSES)}; measured statuses must come from parity.json).",
            field="model",
        )
    src = entry["source"]
    if not isinstance(src, dict) or not src.get("repo") or not src.get("ref"):
        raise ConfigError(f"train_reference.{model}.source must include non-empty repo and ref.", field="model")
    if src.get("archive_sha256") is not None and not _SHA256_RE.match(str(src["archive_sha256"])):
        raise ConfigError(f"train_reference.{model}.source.archive_sha256 must be a 64-hex SHA-256.", field="model")
    if src.get("tree_sha256") is not None and not _SHA256_RE.match(str(src["tree_sha256"])):
        raise ConfigError(f"train_reference.{model}.source.tree_sha256 must be a 64-hex SHA-256.", field="model")
    if src.get("tree_sha256_format") is not None and src["tree_sha256_format"] not in (
        "rel-nul-sha256",
        "sha256sum",
        "arches-tree",
    ):
        raise ConfigError(
            "train_reference.{model}.source.tree_sha256_format must be 'rel-nul-sha256', 'sha256sum', or 'arches-tree'.".format(
                model=model
            ),
            field="model",
        )

    cfg = entry["config"]
    if not isinstance(cfg, dict) or "path" not in cfg or "sha256" not in cfg:
        raise ConfigError(f"train_reference.{model}.config must include path and sha256 keys.", field="model")
    if cfg["sha256"] is not None and not _SHA256_RE.match(str(cfg["sha256"])):
        raise ConfigError(f"train_reference.{model}.config.sha256 must be a 64-hex SHA-256.", field="model")

    ukeys = entry["user_keys"]
    if not isinstance(ukeys, list) or any(not isinstance(k, str) or not k.strip() for k in ukeys):
        raise ConfigError(f"train_reference.{model}.user_keys must be a list of non-empty strings.", field="model")
    for k in ukeys:
        leaf = k.strip().strip("/").rsplit("/", 1)[-1].lower()
        if leaf in _FORBIDDEN_USER_KEY_LEAVES:
            raise ConfigError(
                f"train_reference.{model}.user_keys must never include precision key {k!r}.",
                field="model",
            )
    if "reported_loss_diff_cause" in entry and entry["reported_loss_diff_cause"] is not None:
        if not _is_valid_loss_diff_cause(entry["reported_loss_diff_cause"]):
            raise ConfigError(
                f"train_reference.{model}.reported_loss_diff_cause must include non-empty summary, "
                f"author_source_lines, and aimip_source_lines.",
                field="model",
            )
    return dict(entry)


def load_train_references(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and strictly validate all `train_reference` entries from `train_references.json`."""
    ref_path = Path(path) if path is not None else default_references_path()
    try:
        raw = json.loads(ref_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot read training reference registry {ref_path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema") != REFERENCES_SCHEMA:
        raise ConfigError(f"Unexpected schema in {ref_path}: expected {REFERENCES_SCHEMA!r}.")
    models = raw.get("models")
    if not isinstance(models, dict) or not models:
        raise ConfigError(f"Empty or malformed models table in {ref_path}.")
    return {str(name): _validate_reference_entry(str(name), entry) for name, entry in models.items()}


def get_train_reference(model: str, *, path: str | Path | None = None) -> dict[str, Any]:
    """Return the validated `train_reference` entry for *model*."""
    refs = load_train_references(path)
    if model not in refs:
        raise ConfigError(
            f"No train_reference registered for model {model!r}. "
            f"Use `aimip train parity --list` to inspect registered models.",
            field="model",
        )
    return refs[model]


def _parse_created_utc(raw: Any) -> datetime.datetime:
    text = str(raw or "").strip()
    if text:
        try:
            dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)


def load_measured_parity_statuses(parity_dir: str | Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Scan *parity_dir* for valid `parity.json` files and return `{model: {machine: newest_summary}}`.

    Picks each `(model, machine)` entry by its recorded `created_utc` (newest wins, never path sort
    order) while retaining all individual reports in `reports` sorted newest-first.
    """
    root = Path(parity_dir)
    grouped: dict[str, dict[str, list[tuple[datetime.datetime, str, dict[str, Any]]]]] = {}
    if not root.is_dir():
        return {}
    for pfile in sorted(root.rglob("parity.json")):
        try:
            doc = json.loads(pfile.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict) or doc.get("schema") != PARITY_SCHEMA:
            continue
        verdict = doc.get("verdict")
        model = doc.get("model")
        machine = doc.get("machine")
        if verdict not in VALID_VERDICTS or not model or not machine:
            continue
        key = "lora" if doc.get("lora") else str(model)
        created_str = str(doc.get("created_utc", ""))
        entry = {
            "verdict": str(verdict),
            "deterministic_mode": bool(doc.get("deterministic_mode")),
            "parity_json": str(pfile),
            "created_utc": created_str,
        }
        grouped.setdefault(key, {}).setdefault(str(machine), []).append(
            (_parse_created_utc(created_str), str(pfile), entry)
        )

    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key, by_machine in grouped.items():
        out[key] = {}
        for machine, items in by_machine.items():
            items.sort(key=lambda it: (it[0], it[1]), reverse=True)
            newest = dict(items[0][2])
            if len(items) > 1:
                newest["reports"] = [it[2] for it in items]
            out[key][machine] = newest
    return out


def list_train_references(
    *,
    path: str | Path | None = None,
    parity_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return a sorted summary list of all registered `train_reference` entries.

    Measured per-machine verdicts come strictly from `parity.json` files under *parity_dir*;
    when measured verdicts exist for a model, `status` takes the measured verdict (using the
    most conservative verdict across machines when multiple machines are present), while
    `static_status` retains the unmeasured registry status.
    """
    refs = load_train_references(path)
    measured = load_measured_parity_statuses(parity_dir) if parity_dir is not None else {}
    rows: list[dict[str, Any]] = []
    for name in sorted(refs):
        r = refs[name]
        by_machine = measured.get(name, {})
        if by_machine:
            verdicts = [str(m["verdict"]) for m in by_machine.values()]
            effective_status = min(verdicts, key=lambda v: _VERDICT_SEVERITY_ORDER.get(v, -1))
        else:
            effective_status = r["status"]
        rows.append(
            {
                "model": name,
                "status": effective_status,
                "static_status": r["status"],
                "measured": by_machine,
                "source": f"{r['source']['repo']}@{r['source']['ref']}",
                "archive_sha256": r["source"]["archive_sha256"],
                "config": r["config"]["path"],
                "config_sha256": r["config"]["sha256"],
                "entry": r["entry"],
                "notes": r.get("notes", ""),
            }
        )
    return rows


# ----------------------------------------------------------------------------- deterministic wrapper


def write_deterministic_sitecustomize(target_dir: str | Path) -> str:
    """Write the deterministic PyTorch `sitecustomize.py` wrapper into *target_dir*."""
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "sitecustomize.py"
    target.write_text(_DETERMINISTIC_SITECUSTOMIZE, encoding="utf-8")
    os.chmod(target, 0o644)
    return str(target)


def deterministic_env(
    base_env: dict[str, str] | None = None,
    *,
    sitecustomize_dir: str | Path,
    seed: int = 0,
    warn_only: bool = False,
) -> dict[str, str]:
    """Build child environment enforcing deterministic cuDNN/cuBLAS kernels without mutating caller env."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(
        {
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "AIMIP_PARITY_DETERMINISTIC": "1",
            "AIMIP_PARITY_SEED": str(int(seed)),
            "AIMIP_PARITY_WARN_ONLY": "1" if warn_only else "0",
            "WANDB_MODE": "disabled",
            "WANDB_DISABLED": "true",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    sc_dir = str(Path(sitecustomize_dir).resolve())
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{sc_dir}{os.pathsep}{old_pp}" if old_pp else sc_dir
    return env


def _lock_cudnn_determinism(cudnn_mod: Any) -> None:
    """Keep `cudnn.benchmark = False` and `cudnn.deterministic = True` even if trainer code flips them later."""
    cudnn_mod.benchmark = False
    cudnn_mod.deterministic = True
    if hasattr(cudnn_mod, "allow_tf32"):
        cudnn_mod.allow_tf32 = False
    cls = type(cudnn_mod)
    if not getattr(cls, "_aimip_det_locked", False):
        orig_setattr = cls.__setattr__

        def _locked_setattr(self: Any, name: str, value: Any) -> None:
            if self is cudnn_mod and name == "benchmark" and value:
                return orig_setattr(self, name, False)
            if self is cudnn_mod and name == "deterministic" and not value:
                return orig_setattr(self, name, True)
            return orig_setattr(self, name, value)

        cls.__setattr__ = _locked_setattr  # type: ignore[method-assign]
        cls._aimip_det_locked = True


def enable_torch_determinism(*, seed: int = 0, warn_only: bool = False) -> None:
    """In-process helper applying the exact deterministic settings used by both parity arms."""
    import random
    import torch

    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=bool(warn_only))
    if warn_only and not getattr(torch.use_deterministic_algorithms, "_aimip_warn_locked", False):
        orig_uda = torch.use_deterministic_algorithms

        def _locked_uda(mode: bool, *, warn_only: bool = False, **kw: Any) -> Any:
            return orig_uda(bool(mode), warn_only=True, **kw)

        _locked_uda._aimip_warn_locked = True  # type: ignore[attr-defined]
        torch.use_deterministic_algorithms = _locked_uda  # type: ignore[assignment]
    if hasattr(torch.backends, "cudnn"):
        _lock_cudnn_determinism(torch.backends.cudnn)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision") and not getattr(
        torch.set_float32_matmul_precision, "_aimip_det_locked", False
    ):
        orig_set_f32 = torch.set_float32_matmul_precision

        def _locked_set_f32(_prec: str) -> None:
            orig_set_f32("highest")

        _locked_set_f32._aimip_det_locked = True  # type: ignore[attr-defined]
        torch.set_float32_matmul_precision = _locked_set_f32  # type: ignore[assignment]


def read_torch_determinism_flags() -> dict[str, Any]:
    """Read back actual active PyTorch/cuDNN/env determinism flags from the live process."""
    import torch

    cudnn = getattr(torch.backends, "cudnn", None)
    matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    return {
        "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "torch_deterministic_warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
        "cudnn_benchmark": bool(cudnn.benchmark) if cudnn is not None else None,
        "cudnn_deterministic": bool(cudnn.deterministic) if cudnn is not None else None,
        "cudnn_allow_tf32": bool(getattr(cudnn, "allow_tf32", False)) if cudnn is not None else None,
        "cuda_matmul_allow_tf32": bool(getattr(matmul, "allow_tf32", False)) if matmul is not None else None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def _verify_arm_determinism_flags(flags: Any, *, strict: bool = True) -> tuple[bool, list[str]]:
    """Verify read-back runtime determinism flags from one arm; fail closed if absent or wrong."""
    if not isinstance(flags, dict):
        return False, ["missing determinism_flags read-back"]
    issues: list[str] = []
    if flags.get("torch_deterministic_algorithms") is not True:
        issues.append(f"torch_deterministic_algorithms={flags.get('torch_deterministic_algorithms')!r}")
    if strict and flags.get("torch_deterministic_warn_only") is not False:
        issues.append(f"torch_deterministic_warn_only={flags.get('torch_deterministic_warn_only')!r}")
    if not strict and flags.get("torch_deterministic_warn_only") is not True:
        issues.append(f"torch_deterministic_warn_only={flags.get('torch_deterministic_warn_only')!r}")
    if flags.get("cudnn_benchmark") is not False:
        issues.append(f"cudnn_benchmark={flags.get('cudnn_benchmark')!r}")
    if flags.get("cudnn_deterministic") is not True:
        issues.append(f"cudnn_deterministic={flags.get('cudnn_deterministic')!r}")
    if str(flags.get("cublas_workspace_config") or "") != ":4096:8":
        issues.append(f"cublas_workspace_config={flags.get('cublas_workspace_config')!r}")
    return (len(issues) == 0), issues


def detect_nondeterministic_op(error_text: str) -> str | None:
    """Extract the offending PyTorch operator name from a deterministic-algorithms RuntimeError."""
    if not error_text:
        return None
    for pat in _NONDET_OP_PATTERNS:
        m = pat.search(error_text)
        if m:
            return m.group(1).strip()
    return None


# ----------------------------------------------------------------------------- config diff & audit


def _raw_diff(left: Any, right: Any, path: str = "") -> list[dict[str, Any]]:
    if isinstance(left, dict) and isinstance(right, dict):
        rows: list[dict[str, Any]] = []
        for key in sorted(left.keys() | right.keys()):
            sub = f"{path}/{key}" if path else str(key)
            rows.extend(_raw_diff(left.get(key, "<absent>"), right.get(key, "<absent>"), sub))
        return rows
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        rows = []
        for i, (a, b) in enumerate(zip(left, right)):
            sub = f"{path}/{i}" if path else str(i)
            rows.extend(_raw_diff(a, b, sub))
        return rows
    return [] if left == right else [{"key": path, "author": left, "aimip": right}]


def _matches_exact_leaf(key_path: str, allowed_keys: list[str] | tuple[str, ...]) -> bool:
    """Exact leaf-key match only — never subtree prefix matching."""
    norm = key_path.strip().strip("/")
    if not norm:
        return False
    allowed = {k.strip().strip("/") for k in allowed_keys if k and k.strip()}
    return norm in allowed


def diff_configs(
    author_cfg: dict[str, Any],
    aimip_cfg: dict[str, Any],
    *,
    user_keys: list[str] | tuple[str, ...],
    smoke_keys: list[str] | tuple[str, ...] = (),
    named_reasons: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Diff *author_cfg* against *aimip_cfg* using exact leaf-key matching only, classifying (u), (s), or (x)."""
    rows = _raw_diff(author_cfg, aimip_cfg)
    counts = {"u": 0, "s": 0, "x": 0}
    unexplained: list[dict[str, Any]] = []
    named_differences: list[dict[str, Any]] = []
    reasons = named_reasons or {}
    for row in rows:
        key = row["key"].strip().strip("/")
        if _matches_exact_leaf(key, user_keys):
            cls = "u"
        elif _matches_exact_leaf(key, smoke_keys):
            cls = "s"
            row["reason"] = reasons.get(key, "documented smoke/recipe override")
            named_differences.append(dict(row))
        else:
            cls = "x"
            unexplained.append(row)
        row["classification"] = cls
        counts[cls] += 1
    return {
        "diffs": rows,
        "counts": counts,
        "unexplained": unexplained,
        "named_differences": named_differences,
    }


def audit_overrides_against_authors(
    overrides_by_arm: dict[str, dict[str, str]],
    *,
    user_keys: list[str] | tuple[str, ...],
    smoke_keys: list[str] | tuple[str, ...] = (),
    named_reasons: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Classify EVERY override key supplied to each arm against the authors' experiment defaults."""
    rows: list[dict[str, Any]] = []
    counts = {"u": 0, "s": 0, "x": 0}
    unexplained: list[dict[str, Any]] = []
    named_differences: list[dict[str, Any]] = []
    reasons = named_reasons or {}
    all_keys = sorted({k for arm_d in overrides_by_arm.values() for k in arm_d})
    for key in all_keys:
        norm = key.strip().strip("/")
        entry: dict[str, Any] = {
            "key": norm,
            "arms": {arm: vals.get(key, "<authors-default>") for arm, vals in overrides_by_arm.items()},
        }
        if _matches_exact_leaf(norm, user_keys):
            cls = "u"
        elif _matches_exact_leaf(norm, smoke_keys):
            cls = "s"
            entry["reason"] = reasons.get(norm, "documented smoke/recipe override")
            named_differences.append(dict(entry))
        else:
            cls = "x"
            unexplained.append(entry)
        entry["classification"] = cls
        counts[cls] += 1
        rows.append(entry)
    return {
        "diffs": rows,
        "counts": counts,
        "unexplained": unexplained,
        "named_differences": named_differences,
    }


# ----------------------------------------------------------------------------- numeric & bit-identical comparison


def _torch_tensor_digest(tensor: Any) -> str:
    import torch

    t = tensor.detach().cpu()
    if t.is_complex():
        t = torch.view_as_real(t)
    raw = t.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def _tensor_vec_and_digest(entry: Any) -> tuple[list[float] | None, str]:
    """Normalize a weight entry from fake dicts (`{sha256, values}`), lists, or real torch tensors."""
    if isinstance(entry, dict) and "sha256" in entry:
        vals = [float(x) for x in entry["values"]] if entry.get("values") is not None else None
        return vals, str(entry["sha256"])
    if isinstance(entry, (list, tuple)):
        vals = [float(x) for x in entry]
        h = hashlib.sha256(",".join(float(x).hex() for x in vals).encode("utf-8")).hexdigest()
        return vals, h
    if hasattr(entry, "detach") and hasattr(entry, "cpu"):
        return None, _torch_tensor_digest(entry)
    raise ExecutionError(f"Unsupported parity weight representation: {type(entry).__name__}")


_CKPT_COMPARE_SCRIPT = """
import hashlib, json, math, sys, zipfile, torch

def _load_any_ckpt(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "net_state.pth" in names:
                with zf.open("net_state.pth", "r") as nfh:
                    sd = torch.load(nfh, map_location="cpu", weights_only=True)
                opt = None
                if "optimizer_state.pth" in names:
                    with zf.open("optimizer_state.pth", "r") as ofh:
                        opt = torch.load(ofh, map_location="cpu", weights_only=False)
                ema_sd = None
                for ema_name in ("ema_state.pth", "model_ema.pth", "ema.pth"):
                    if ema_name in names:
                        with zf.open(ema_name, "r") as efh:
                            ema_sd = torch.load(efh, map_location="cpu", weights_only=False)
                        break
                out = {"state_dict": sd, "optimizer_state_dict": opt}
                if ema_sd is not None:
                    out["ema"] = ema_sd
                return out
    return torch.load(path, map_location="cpu", weights_only=False)

spec = json.loads(sys.stdin.read())
ck_l = _load_any_ckpt(spec["left_ckpt"])
ck_r = _load_any_ckpt(spec["right_ckpt"])
expected_updates = int(spec["updates"])
initial_opt_step = spec.get("initial_opt_step")
expected_opt_step = (int(initial_opt_step) + expected_updates) if initial_opt_step is not None else expected_updates
allowed_nonfinite = set(spec.get("allowed_nonfinite_buffers") or [])

def _extract_sd(ck):
    if not isinstance(ck, dict):
        return None
    sd = ck.get("state_dict")
    if isinstance(sd, dict):
        return sd
    msd = ck.get("model_state_dict")
    if isinstance(msd, dict):
        return msd
    if str(ck.get("format") or "").startswith(("aimip-md-train", "aimip-dlesym-train", "aimip-samudra-train")) and isinstance(ck.get("model"), dict):
        return ck["model"]
    if "optimizer" in ck and "epoch" in ck and isinstance(ck.get("model"), dict):
        return ck["model"]
    return None

def _to_ema_int(val):
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        if val.numel() != 1:
            raise SystemExit(f"Unexpected non-scalar EMA num_updates tensor of shape {tuple(val.shape)}")
        return int(val.detach().cpu().item())
    if hasattr(val, "item") and not isinstance(val, (int, float, str, bytes)):
        return int(val.item())
    return int(val)

_EMA_METADATA_KEYS = {"decay", "num_updates", "faster_decay_at_start", "module_name_to_ema_name"}

def _flatten_ema_obj(obj, prefix=""):
    tensors = {}
    num_updates = None
    if isinstance(obj, dict):
        if "num_updates" in obj and obj["num_updates"] is not None:
            num_updates = _to_ema_int(obj["num_updates"])
        inner = obj.get("ema_params") if "ema_params" in obj else (obj.get("state_dict") if "state_dict" in obj and isinstance(obj["state_dict"], dict) else obj)
        if isinstance(inner, dict):
            for k, v in inner.items():
                if k == "num_updates":
                    if num_updates is None and v is not None:
                        num_updates = _to_ema_int(v)
                    continue
                if k in _EMA_METADATA_KEYS:
                    continue
                full = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, torch.Tensor):
                    tensors[full] = v
                elif isinstance(v, dict):
                    sub_t, sub_n = _flatten_ema_obj(v, prefix=full)
                    tensors.update(sub_t)
                    if num_updates is None and sub_n is not None:
                        num_updates = sub_n
        elif isinstance(inner, (list, tuple)):
            for i, v in enumerate(inner):
                if isinstance(v, torch.Tensor):
                    tensors[f"{prefix}.{i}" if prefix else str(i)] = v
    return tensors, num_updates

def _extract_separate_ema(ck):
    if not isinstance(ck, dict):
        return None
    tensors = {}
    num_updates = None
    found = False
    for top_key in ("ema", "model_ema", "ema_state_dict", "ema_model"):
        if top_key in ck and ck[top_key] is not None:
            t_map, n_upd = _flatten_ema_obj(ck[top_key], prefix=top_key)
            if t_map or n_upd is not None:
                found = True
                tensors.update(t_map)
                if num_updates is None and n_upd is not None:
                    num_updates = n_upd
    cbs = ck.get("callbacks")
    if isinstance(cbs, dict):
        for cb_key, cb_val in cbs.items():
            if "ema" in str(cb_key).lower() and isinstance(cb_val, dict):
                t_map, n_upd = _flatten_ema_obj(cb_val, prefix=f"callbacks.{cb_key}")
                if t_map or n_upd is not None:
                    found = True
                    tensors.update(t_map)
                    if num_updates is None and n_upd is not None:
                        num_updates = n_upd
    return {"tensors": tensors, "num_updates": num_updates} if found else None

def _is_sd_ema_key(name):
    parts = str(name).split(".")
    return any(p in ("model_ema", "ema_model", "ema") for p in parts)

def _check_finite(label, name, t, allow_mask=False):
    if allow_mask and name in allowed_nonfinite:
        return
    if t.is_floating_point() or t.is_complex():
        if not bool(torch.isfinite(t).all().item()):
            raise SystemExit(f"Non-finite numeric state in {label} tensor {name!r}")

sd_l = _extract_sd(ck_l)
sd_r = _extract_sd(ck_r)
dlesym_opt_steps = {}
for label, ck, sd in (("left", ck_l, sd_l), ("right", ck_r, sd_r)):
    if not isinstance(ck, dict) or not isinstance(sd, dict):
        raise SystemExit(f"Malformed checkpoint for {label}")
    gs = ck.get("global_step")
    if gs is not None:
        if int(gs) != expected_updates:
            raise SystemExit(f"Unexpected global_step in {label} checkpoint: {gs} != {expected_updates}")
    else:
        is_dlesym_ck = ("iteration" in ck) or str(ck.get("format") or "").startswith("aimip-dlesym-train")
        opt = ck.get("optimizer_state_dict") or ck.get("optimization") or ck.get("optimizer")
        opt_steps = None
        if isinstance(opt, dict) and isinstance(opt.get("state"), dict) and opt["state"]:
            opt_steps = {
                int(s["step"].item() if hasattr(s["step"], "item") else s["step"])
                for s in opt["state"].values()
                if isinstance(s, dict) and "step" in s
            }
        if is_dlesym_ck:
            iter_n = ck["iteration"] if "iteration" in ck else ck.get("num_batches_seen")
            if iter_n is None or int(iter_n) != expected_updates:
                raise SystemExit(
                    f"Unexpected iteration/num_batches_seen in {label} DLESyM checkpoint: {iter_n} != {expected_updates}"
                )
            if opt_steps is not None:
                dlesym_opt_steps[label] = opt_steps
        elif opt_steps:
            if opt_steps != {expected_opt_step}:
                raise SystemExit(
                    f"Unexpected optimizer step in {label} checkpoint: {sorted(opt_steps)} != [{expected_opt_step}]"
                )
        else:
            raise SystemExit(
                f"Missing optimizer update counter in {label} checkpoint "
                f"(no global_step and no optimizer state step; expected {expected_opt_step})"
            )
if len(dlesym_opt_steps) == 2:
    if dlesym_opt_steps["left"] != dlesym_opt_steps["right"] or not dlesym_opt_steps["left"] or min(dlesym_opt_steps["left"]) < 1:
        raise SystemExit(
            f"DLESyM optimizer step mismatch across arms: left={sorted(dlesym_opt_steps['left'])}, "
            f"right={sorted(dlesym_opt_steps['right'])}"
        )
if set(sd_l.keys()) != set(sd_r.keys()):
    only_l = sorted(set(sd_l.keys()) - set(sd_r.keys()))[:10]
    only_r = sorted(set(sd_r.keys()) - set(sd_l.keys()))[:10]
    raise SystemExit(f"Full state_dict key sets differ: only_aimip={only_l}, only_author={only_r}")

initial = spec["initial"]
frozen_l = spec.get("frozen_left") or {}
frozen_r = spec.get("frozen_right") or {}

def tdigest(t):
    c = t.detach().cpu()
    if c.is_complex():
        c = torch.view_as_real(c)
    raw = c.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()

def tensor_l2_diff(tl, tr):
    if tl.shape != tr.shape or tl.dtype != tr.dtype:
        return None
    dt = torch.complex128 if tl.is_complex() else torch.float64
    return float((tl.detach().cpu().to(dt) - tr.detach().cpu().to(dt)).abs().square().sum().sqrt().item())

frozen_checked = 0
for label, sd, f_init in (("aimip", sd_l, frozen_l), ("author", sd_r, frozen_r)):
    for k, orig_sha in f_init.items():
        if k not in sd:
            raise SystemExit(f"Frozen parameter {k!r} missing from {label} checkpoint")
        if tdigest(sd[k]) != orig_sha:
            raise SystemExit(f"Frozen parameter {k!r} mutated in {label} checkpoint")
        frozen_checked += 1

bit_identical = True
changed_l = 0
changed_r = 0
diff_sq = []
ref_sq = []
mismatched = []
for name in sorted(initial.keys()):
    if name not in sd_l or name not in sd_r:
        raise SystemExit(f"Trainable parameter {name!r} missing from final checkpoint")
    tl = sd_l[name].detach().cpu()
    tr = sd_r[name].detach().cpu()
    _check_finite("aimip", name, tl)
    _check_finite("author", name, tr)
    if tl.shape != tr.shape or tl.dtype != tr.dtype:
        raise SystemExit(f"Parameter shape/dtype mismatch for {name!r}: {tl.shape}/{tl.dtype} vs {tr.shape}/{tr.dtype}")
    hl = tdigest(tl)
    hr = tdigest(tr)
    if hl != hr:
        bit_identical = False
        if len(mismatched) < 20:
            mismatched.append(name)
    changed_l += int(hl != initial[name])
    changed_r += int(hr != initial[name])
    dt = torch.complex128 if tl.is_complex() else torch.float64
    r64 = tr.to(dt)
    diff_sq.append(float((tl.to(dt) - r64).abs().square().sum().item()))
    ref_sq.append(float(r64.abs().square().sum().item()))

# Compare ALL remaining state_dict tensors (buffers, running stats, EMA copies, frozen tensors).
buffer_keys = sorted(k for k in sd_l.keys() if k not in initial)
bit_identical_buffers = True
mismatched_buffers = []
buffer_diffs = {}
buffer_tensors_checked = 0
sd_ema_tensors_checked = 0
sd_ema_bit_identical = True
sd_ema_mismatched = []
sd_ema_diffs = {}
for bname in buffer_keys:
    bl = sd_l[bname]
    br = sd_r[bname]
    is_ema_k = _is_sd_ema_key(bname)
    if isinstance(bl, torch.Tensor) and isinstance(br, torch.Tensor):
        _check_finite("aimip", bname, bl.detach().cpu(), allow_mask=not is_ema_k)
        _check_finite("author", bname, br.detach().cpu(), allow_mask=not is_ema_k)
        buffer_tensors_checked += 1
        if is_ema_k:
            sd_ema_tensors_checked += 1
        if bl.shape != br.shape or bl.dtype != br.dtype or tdigest(bl) != tdigest(br):
            bit_identical_buffers = False
            if len(mismatched_buffers) < 20:
                mismatched_buffers.append(bname)
            bdiff = tensor_l2_diff(bl, br)
            buffer_diffs[bname] = bdiff
            if is_ema_k:
                sd_ema_bit_identical = False
                if len(sd_ema_mismatched) < 20:
                    sd_ema_mismatched.append(bname)
                sd_ema_diffs[bname] = bdiff
    elif bl != br:
        bit_identical_buffers = False
        if len(mismatched_buffers) < 20:
            mismatched_buffers.append(bname)
        buffer_diffs[bname] = None
        if is_ema_k:
            sd_ema_bit_identical = False
            if len(sd_ema_mismatched) < 20:
                sd_ema_mismatched.append(bname)
            sd_ema_diffs[bname] = None

# Compare separate EMA sections if present (cBottle zip ema_state.pth, Lightning EMA callbacks, top-level ema).
sep_ema_l = _extract_separate_ema(ck_l)
sep_ema_r = _extract_separate_ema(ck_r)
if (sep_ema_l is None) != (sep_ema_r is None):
    raise SystemExit("EMA presence mismatch: only one arm checkpoint contains EMA state")
sep_ema_count = 0
sep_ema_bit_identical = True
sep_ema_mismatched = []
sep_ema_diffs = {}
ema_num_updates = None
if sep_ema_l is not None and sep_ema_r is not None:
    if sep_ema_l["num_updates"] != sep_ema_r["num_updates"]:
        sep_ema_bit_identical = False
        sep_ema_mismatched.append("ema.num_updates")
        sep_ema_diffs["ema.num_updates"] = None
    if sep_ema_l["num_updates"] is not None or sep_ema_r["num_updates"] is not None:
        ema_num_updates = [sep_ema_l["num_updates"], sep_ema_r["num_updates"]]
    et_l = sep_ema_l["tensors"]
    et_r = sep_ema_r["tensors"]
    if set(et_l.keys()) != set(et_r.keys()):
        only_el = sorted(set(et_l.keys()) - set(et_r.keys()))[:10]
        only_er = sorted(set(et_r.keys()) - set(et_l.keys()))[:10]
        raise SystemExit(f"EMA tensor key sets differ: only_aimip={only_el}, only_author={only_er}")
    for ek in sorted(et_l.keys()):
        el = et_l[ek].detach().cpu()
        er = et_r[ek].detach().cpu()
        _check_finite("aimip-ema", ek, el)
        _check_finite("author-ema", ek, er)
        sep_ema_count += 1
        if el.shape != er.shape or el.dtype != er.dtype or tdigest(el) != tdigest(er):
            sep_ema_bit_identical = False
            if len(sep_ema_mismatched) < 20:
                sep_ema_mismatched.append(ek)
            sep_ema_diffs[ek] = tensor_l2_diff(el, er)

compared_ema_tensors = sd_ema_tensors_checked + sep_ema_count
bit_identical_ema = bool(sd_ema_bit_identical and sep_ema_bit_identical)
mismatched_ema_keys = (sd_ema_mismatched + sep_ema_mismatched)[:20]
ema_differences_l2 = {**sd_ema_diffs, **sep_ema_diffs}

if min(changed_l, changed_r) == 0:
    raise SystemExit("Weights did not update in both parity arms")

l2_diff = math.sqrt(math.fsum(diff_sq))
l2_ref = math.sqrt(math.fsum(ref_sq))
rel_l2 = 0.0 if bit_identical else (l2_diff / max(l2_ref, 1e-30))
out_doc = {
    "compared_parameters": len(initial),
    "compared_state_dict_keys": len(sd_l),
    "compared_buffers": buffer_tensors_checked,
    "compared_ema_tensors": compared_ema_tensors,
    "changed_tensors": [changed_l, changed_r],
    "bit_identical_final_weights": bool(bit_identical),
    "bit_identical_buffers": bool(bit_identical_buffers),
    "bit_identical_ema": bool(bit_identical_ema),
    "bit_identical_state_dict": bool(bit_identical and bit_identical_buffers and bit_identical_ema),
    "weight_difference_l2": l2_diff,
    "reference_weight_l2": l2_ref,
    "relative_weight_difference_l2": rel_l2,
    "mismatched_keys": mismatched,
    "mismatched_buffer_keys": mismatched_buffers,
    "buffer_differences_l2": buffer_diffs,
    "mismatched_ema_keys": mismatched_ema_keys,
    "ema_differences_l2": ema_differences_l2,
    "frozen_parameters_verified": frozen_checked // 2 if frozen_checked else 0,
}
if ema_num_updates is not None:
    out_doc["ema_num_updates"] = ema_num_updates
print(json.dumps(out_doc))
"""


_FME_CKPT_COMPARE_SCRIPT = """
import glob, hashlib, json, math, os, sys, torch
from aimip.lora import _find_all_module_state_dicts

spec = json.loads(sys.stdin.read())
ck_l = torch.load(spec["left_ckpt"], map_location="cpu", weights_only=False)
ck_r = torch.load(spec["right_ckpt"], map_location="cpu", weights_only=False)
expected_updates = int(spec["updates"])
initial_opt_step = spec.get("initial_opt_step")
expected_opt_step = (int(initial_opt_step) + expected_updates) if initial_opt_step is not None else expected_updates
allowed_nonfinite = set(spec.get("allowed_nonfinite_buffers") or [])

for label, ck in (("aimip", ck_l), ("author", ck_r)):
    if int(ck.get("num_batches_seen", -1)) != expected_updates:
        raise SystemExit(f"Wrong update count in {label} checkpoint: {ck.get('num_batches_seen')} != {expected_updates}")
    opt_block = ck.get("optimization") or {}
    opt_sd = opt_block.get("optimizer_state_dict") or opt_block.get("optimizer") or {}
    opt_state = opt_sd.get("state", {}) if isinstance(opt_sd, dict) else {}
    steps = {
        float(slot["step"].item() if hasattr(slot["step"], "item") else slot["step"])
        for slot in opt_state.values()
        if isinstance(slot, dict) and "step" in slot
    }
    if not steps:
        raise SystemExit(f"Missing optimizer step counters in {label} FME checkpoint (expected {expected_opt_step})")
    if steps != {float(expected_opt_step)}:
        raise SystemExit(f"Unexpected optimizer step counts in {label} checkpoint: {sorted(steps)} != [{float(expected_opt_step)}]")

def _extract_fme_modules(stepper_state):
    if isinstance(stepper_state, dict) and "atmosphere_state" in stepper_state and "ocean_state" in stepper_state:
        return (
            _find_all_module_state_dicts(stepper_state["atmosphere_state"])
            + _find_all_module_state_dicts(stepper_state["ocean_state"])
        )
    return _find_all_module_state_dicts(stepper_state)

def _to_ema_int(val):
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        if val.numel() != 1:
            raise SystemExit(f"Unexpected non-scalar EMA num_updates tensor of shape {tuple(val.shape)}")
        return int(val.detach().cpu().item())
    if hasattr(val, "item") and not isinstance(val, (int, float, str, bytes)):
        return int(val.item())
    return int(val)

_FME_EMA_METADATA_KEYS = {"decay", "num_updates", "faster_decay_at_start", "module_name_to_ema_name"}

def _extract_embedded_fme_ema(ck):
    ema = ck.get("ema")
    if ema is None:
        for alt in ("ema_state_dict", "ema_state"):
            if ck.get(alt) is not None:
                ema = ck.get(alt)
                break
    if ema is None:
        return None, None
    if not isinstance(ema, dict):
        raise SystemExit(f"Malformed FME ema state: {type(ema).__name__}")
    meta = {
        "num_updates": _to_ema_int(ema.get("num_updates")),
        "module_name_to_ema_name": (
            dict(ema["module_name_to_ema_name"])
            if isinstance(ema.get("module_name_to_ema_name"), dict)
            else None
        ),
    }
    params = (
        ema.get("ema_params")
        if "ema_params" in ema
        else (ema.get("shadow_params") if "shadow_params" in ema else ema.get("state_dict"))
    )
    if params is None:
        # 2024 fme EMATracker.get_state() excludes weights and saves only
        # {"decay", "num_updates", "faster_decay_at_start", "module_name_to_ema_name"};
        # never treat those metadata scalars as EMA parameter tensors.
        tensor_items = {
            str(k): v
            for k, v in ema.items()
            if k not in _FME_EMA_METADATA_KEYS and isinstance(v, torch.Tensor)
        }
        if not tensor_items:
            return None, meta
        return {"tensors": tensor_items, "num_updates": meta["num_updates"], "source": "ckpt.ema"}, meta
    if isinstance(params, dict):
        tensors = {
            str(k): v
            for k, v in params.items()
            if k not in _FME_EMA_METADATA_KEYS and isinstance(v, torch.Tensor)
        }
    elif isinstance(params, (list, tuple)):
        tensors = {str(i): v for i, v in enumerate(params) if isinstance(v, torch.Tensor)}
    else:
        raise SystemExit(f"Malformed FME ema_params: {type(params).__name__}")
    if not tensors:
        return None, meta
    return {"tensors": tensors, "num_updates": meta["num_updates"], "source": "ckpt.ema"}, meta

def _stepper_tensors_to_ema_map(mods, own_name_map=None, other_ema_keys=None):
    target = set(other_ema_keys) if other_ema_keys else None
    out = {}
    used = set()
    for i, (_, m) in enumerate(mods):
        for k, v in m.items():
            if not isinstance(v, torch.Tensor):
                continue
            candidates = []
            if isinstance(own_name_map, dict):
                for mk in (f"{i}.{k}", f"{i}.module.{k}", f"{i}._module.{k}", str(k)):
                    mapped = own_name_map.get(mk)
                    if isinstance(mapped, str):
                        m_strip = mapped.replace(".", "")
                        candidates.append(m_strip)
                        candidates.append(mapped)
                        idx_pfx = str(i)
                        if m_strip.startswith(idx_pfx) and not m_strip.startswith(f"{idx_pfx}module"):
                            candidates.append(f"{idx_pfx}module{m_strip[len(idx_pfx):]}")
            cand_dot = f"{i}.{k}"
            cand_strip = cand_dot.replace(".", "")
            cand_mod = f"{i}.module.{k}".replace(".", "") if not str(k).startswith("module.") else cand_strip
            cand_unmod = (
                f"{i}.{str(k)[len('module.'):]}".replace(".", "")
                if str(k).startswith("module.")
                else cand_strip
            )
            cand_priv = f"{i}._module.{k}".replace(".", "") if not str(k).startswith("_module.") else cand_strip
            candidates.extend([cand_strip, cand_mod, cand_unmod, cand_priv, cand_dot, str(k).replace(".", ""), str(k)])
            chosen = None
            if target:
                for c in candidates:
                    if c in target and c not in used:
                        chosen = c
                        break
            if chosen is None:
                chosen = candidates[0]
            used.add(chosen)
            out[chosen] = v
    return out

def _extract_fme_ema_with_legacy_fallback(ck, ckpt_path, raw_mods, own_meta=None, other_ema_keys=None):
    emb, ck_meta = _extract_embedded_fme_ema(ck)
    if emb is not None:
        return emb, None
    eff_meta = own_meta if own_meta is not None else ck_meta
    ckpt_abs = os.path.abspath(str(ckpt_path))
    ckpt_dir = os.path.dirname(ckpt_abs)
    notes = [
        "ckpt.tar 'ema' holds tracker metadata only (no ema_params)"
        if eff_meta is not None
        else "ckpt.tar has no 'ema' key"
    ]
    raw_explicit = (
        [os.path.join(ckpt_dir, "ema_ckpt.tar"), os.path.join(ckpt_dir, "latest_ema_ckpt.tar")]
        + sorted(glob.glob(os.path.join(ckpt_dir, "ema_ckpt_*.tar")), reverse=True)
        + [os.path.join(ckpt_dir, "best_ema_ckpt.tar")]
        + [p for p in sorted(glob.glob(os.path.join(ckpt_dir, "*ema*.tar"))) if os.path.abspath(p) != ckpt_abs]
    )
    seen_paths = set()
    explicit_candidates = []
    for p in raw_explicit:
        ap = os.path.abspath(p)
        if ap != ckpt_abs and ap not in seen_paths:
            seen_paths.add(ap)
            explicit_candidates.append(p)
    for p in explicit_candidates:
        if not os.path.isfile(p):
            continue
        sib = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(sib, dict):
            continue
        sib_step = _to_ema_int(sib.get("num_batches_seen"))
        if sib_step is None:
            notes.append(f"{os.path.basename(p)} records no num_batches_seen")
            continue
        if sib_step != expected_updates:
            notes.append(f"{os.path.basename(p)} at num_batches_seen={sib_step} != {expected_updates}")
            continue
        sib_emb, sib_meta = _extract_embedded_fme_ema(sib)
        if sib_emb is not None:
            if sib_emb["num_updates"] is None and eff_meta is not None:
                sib_emb["num_updates"] = eff_meta.get("num_updates")
            sib_emb["source"] = os.path.basename(p)
            return sib_emb, None
        sib_stepper = (
            sib["stepper"]
            if isinstance(sib.get("stepper"), dict)
            else (sib if ("module" in sib or "step" in sib) else None)
        )
        if sib_stepper is not None:
            sib_mods = _extract_fme_modules(sib_stepper)
            nmap = (eff_meta or {}).get("module_name_to_ema_name") or (sib_meta or {}).get("module_name_to_ema_name")
            tmap = _stepper_tensors_to_ema_map(sib_mods, own_name_map=nmap, other_ema_keys=other_ema_keys)
            if tmap:
                n_upd = (sib_meta or {}).get("num_updates")
                if n_upd is None and eff_meta is not None:
                    n_upd = eff_meta.get("num_updates")
                return {"tensors": tmap, "num_updates": n_upd, "source": os.path.basename(p)}, None
        notes.append(f"{os.path.basename(p)} has no EMA or stepper tensors")
    best_p = os.path.join(ckpt_dir, "best_ckpt.tar")
    if os.path.isfile(best_p):
        best_ck = torch.load(best_p, map_location="cpu", weights_only=False)
        if isinstance(best_ck, dict):
            best_step = _to_ema_int(best_ck.get("num_batches_seen"))
            if best_step is None:
                notes.append("best_ckpt.tar records no num_batches_seen")
            elif best_step != expected_updates:
                notes.append(f"best_ckpt.tar at num_batches_seen={best_step} != {expected_updates}")
            else:
                best_emb, best_meta = _extract_embedded_fme_ema(best_ck)
                if best_emb is not None:
                    if best_emb["num_updates"] is None and eff_meta is not None:
                        best_emb["num_updates"] = eff_meta.get("num_updates")
                    best_emb["source"] = "best_ckpt.tar"
                    return best_emb, None
                if isinstance(best_ck.get("stepper"), dict):
                    best_mods = _extract_fme_modules(best_ck["stepper"])
                    if len(best_mods) == len(raw_mods):
                        differs_from_raw = False
                        for idx, (_, bm) in enumerate(best_mods):
                            rm = raw_mods[idx][1]
                            for k, bv in bm.items():
                                rv = rm.get(k)
                                if isinstance(bv, torch.Tensor) and isinstance(rv, torch.Tensor):
                                    if (
                                        bv.shape != rv.shape
                                        or bv.dtype != rv.dtype
                                        or not torch.equal(bv.detach().cpu(), rv.detach().cpu())
                                    ):
                                        differs_from_raw = True
                                        break
                            if differs_from_raw:
                                break
                        if differs_from_raw:
                            nmap = (eff_meta or {}).get("module_name_to_ema_name") or (best_meta or {}).get(
                                "module_name_to_ema_name"
                            )
                            tmap = _stepper_tensors_to_ema_map(
                                best_mods, own_name_map=nmap, other_ema_keys=other_ema_keys
                            )
                            if tmap:
                                n_upd = (best_meta or {}).get("num_updates")
                                if n_upd is None and eff_meta is not None:
                                    n_upd = eff_meta.get("num_updates")
                                return {"tensors": tmap, "num_updates": n_upd, "source": "best_ckpt.tar"}, None
                        else:
                            notes.append("best_ckpt.tar stepper matches non-EMA ckpt.tar")
    return None, "; ".join(notes)

mods_l = _extract_fme_modules(ck_l["stepper"])
mods_r = _extract_fme_modules(ck_r["stepper"])
if len(mods_l) != len(mods_r):
    raise SystemExit(f"Module count mismatch: {len(mods_l)} vs {len(mods_r)}")

sd_l = {f"{i}.{k}": v for i, (_, m) in enumerate(mods_l) for k, v in m.items()}
sd_r = {f"{i}.{k}": v for i, (_, m) in enumerate(mods_r) for k, v in m.items()}
only_l = sorted(set(sd_l.keys()) - set(sd_r.keys()))
only_r = sorted(set(sd_r.keys()) - set(sd_l.keys()))
extra_keys = []
if only_l or only_r:
    for side, keys_extra, sd_side in (("aimip", only_l, sd_l), ("author", only_r, sd_r)):
        for k in keys_extra:
            val = sd_side[k]
            if k.endswith(".label_encoding") and val is None and not isinstance(val, torch.Tensor):
                extra_keys.append({
                    "key": k,
                    "side": side,
                    "kind": "non_tensor_metadata",
                    "value": None,
                    "used_in_forward": False,
                    "source_cause": (
                        "fme.core.registry.module.Module.get_state() (fme/core/registry/module.py:90-98, "
                        "present in fme>=2026.1.1 / ai2cm/ace@70c966ed, absent in 2024 fme 0.1.0 at "
                        "ai2cm/ace@c8336903 and @af79580d) serializes 'label_encoding': None as non-tensor "
                        "metadata (neither a torch.nn.Parameter nor a registered buffer); for unconditional "
                        "SFNO (module.py:61-64,188-189), Module.__call__ (module.py:78-84) bypasses "
                        "label_encoding and calls self._module(input) directly."
                    ),
                })
            else:
                raise SystemExit(
                    f"Full FME state_dict key sets differ: only_aimip={only_l[:10]}, only_author={only_r[:10]}"
                )

shared_keys = sorted(set(sd_l.keys()) & set(sd_r.keys()))
initial = spec["initial"]
frozen_l = spec.get("frozen_left") or {}
frozen_r = spec.get("frozen_right") or {}

layout_canonicalized_by_arm = {"aimip": [], "author": []}
ema_layout_canonicalized_by_arm = {"aimip": [], "author": []}

def canon(name, t, side=None, is_ema=False):
    # fme <= 2026.1 (and legacy wrapped_step) SpectralConvS2 weight (in, out, nlat, 2) ->
    # fme 2026.5 layout (1, nlat, out, in, 2) via unsqueeze(0).permute(0, 3, 2, 1, 4). Bit-exact.
    # fme.core.ema.EMAModel strips dots from parameter keys (`filter.filter.weight` -> `filterfilterweight`).
    if str(name).endswith(("filter.filter.weight", "filterfilterweight")) and t.ndim == 4:
        if side in layout_canonicalized_by_arm:
            layout_canonicalized_by_arm[side].append(name)
            if is_ema:
                ema_layout_canonicalized_by_arm[side].append(name)
        return t.unsqueeze(0).permute(0, 3, 2, 1, 4)
    return t

def tdigest(t):
    c = t.detach().cpu()
    if c.is_complex():
        c = torch.view_as_real(c)
    raw = c.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()

def tensor_l2_diff(tl, tr):
    if tl.shape != tr.shape or tl.dtype != tr.dtype:
        return None
    dt = torch.complex128 if tl.is_complex() else torch.float64
    return float((tl.detach().cpu().to(dt) - tr.detach().cpu().to(dt)).abs().square().sum().sqrt().item())

def _check_finite(label, name, t, allow_mask=False):
    if allow_mask and name in allowed_nonfinite:
        return
    if t.is_floating_point() or t.is_complex():
        if not bool(torch.isfinite(t).all().item()):
            raise SystemExit(f"Non-finite numeric state in {label} tensor {name!r}")

frozen_checked = 0
for label, sd, f_init in (("aimip", sd_l, frozen_l), ("author", sd_r, frozen_r)):
    for k, orig_sha in f_init.items():
        if k not in sd:
            raise SystemExit(f"Frozen parameter {k!r} missing from {label} FME checkpoint")
        ft = canon(k, sd[k].detach().cpu(), label)
        _check_finite(label, k, ft)
        if tdigest(ft) != orig_sha:
            raise SystemExit(f"Frozen parameter {k!r} mutated in {label} FME checkpoint")
        frozen_checked += 1

bit_identical = True
changed_l = 0
changed_r = 0
diff_sq = []
ref_sq = []
mismatched = []
for name in sorted(initial.keys()):
    if name not in sd_l or name not in sd_r:
        raise SystemExit(f"Trainable parameter {name!r} missing from final FME checkpoint")
    tl = canon(name, sd_l[name].detach().cpu(), "aimip")
    tr = canon(name, sd_r[name].detach().cpu(), "author")
    _check_finite("aimip", name, tl)
    _check_finite("author", name, tr)
    if tl.shape != tr.shape or tl.dtype != tr.dtype:
        raise SystemExit(f"Parameter shape/dtype mismatch for {name!r}: {tl.shape}/{tl.dtype} vs {tr.shape}/{tr.dtype}")
    hl = tdigest(tl)
    hr = tdigest(tr)
    if hl != hr:
        bit_identical = False
        if len(mismatched) < 20:
            mismatched.append(name)
    changed_l += int(hl != initial[name])
    changed_r += int(hr != initial[name])
    dt = torch.complex128 if tl.is_complex() else torch.float64
    r64 = tr.to(dt)
    diff_sq.append(float((tl.to(dt) - r64).abs().square().sum().item()))
    ref_sq.append(float(r64.abs().square().sum().item()))

buffer_keys = sorted(k for k in shared_keys if k not in initial)
bit_identical_buffers = True
mismatched_buffers = []
buffer_diffs = {}
buffer_tensors_checked = 0
for bname in buffer_keys:
    bl = sd_l[bname]
    br = sd_r[bname]
    if isinstance(bl, torch.Tensor) and isinstance(br, torch.Tensor):
        blc = canon(bname, bl.detach().cpu(), "aimip")
        brc = canon(bname, br.detach().cpu(), "author")
        _check_finite("aimip", bname, blc, allow_mask=True)
        _check_finite("author", bname, brc, allow_mask=True)
        buffer_tensors_checked += 1
        if blc.shape != brc.shape or blc.dtype != brc.dtype or tdigest(blc) != tdigest(brc):
            bit_identical_buffers = False
            if len(mismatched_buffers) < 20:
                mismatched_buffers.append(bname)
            buffer_diffs[bname] = tensor_l2_diff(blc, brc)
    elif bl != br:
        bit_identical_buffers = False
        if len(mismatched_buffers) < 20:
            mismatched_buffers.append(bname)
        buffer_diffs[bname] = None

# Compare FME EMA state (`ema.ema_params` / `ema.num_updates` or 2024 sibling EMA checkpoint) when present.
emb_l, meta_l = _extract_embedded_fme_ema(ck_l)
emb_r, meta_r = _extract_embedded_fme_ema(ck_r)
ema_l, ema_note_l = (
    (emb_l, None)
    if emb_l is not None
    else _extract_fme_ema_with_legacy_fallback(
        ck_l,
        spec["left_ckpt"],
        mods_l,
        own_meta=meta_l,
        other_ema_keys=(emb_r["tensors"].keys() if emb_r is not None else None),
    )
)
ema_r, ema_note_r = (
    (emb_r, None)
    if emb_r is not None
    else _extract_fme_ema_with_legacy_fallback(
        ck_r,
        spec["right_ckpt"],
        mods_r,
        own_meta=meta_r,
        other_ema_keys=(ema_l["tensors"].keys() if ema_l is not None else None),
    )
)
compared_ema_tensors = 0
bit_identical_ema = True
mismatched_ema_keys = []
ema_differences_l2 = {}
ema_num_updates = None
ema_not_comparable = None
if (ema_l is None) != (ema_r is None):
    missing_side = "author" if ema_r is None else "aimip"
    missing_note = ema_note_r if ema_r is None else ema_note_l
    note_sfx = f" ({missing_note})" if missing_note else ""
    ema_not_comparable = (
        f"EMA presence mismatch / EMA not comparable: {missing_side} FME checkpoint has no EMA state{note_sfx}"
    )
    bit_identical_ema = False
    mismatched_ema_keys = ["ema"]
    ema_differences_l2 = {"ema": None}
elif ema_l is not None and ema_r is not None:
    both_embedded = ema_l.get("source") == "ckpt.ema" and ema_r.get("source") == "ckpt.ema"
    if (both_embedded or (ema_l["num_updates"] is not None and ema_r["num_updates"] is not None)) and (
        ema_l["num_updates"] != ema_r["num_updates"]
    ):
        bit_identical_ema = False
        mismatched_ema_keys.append("ema.num_updates")
        ema_differences_l2["ema.num_updates"] = None
    if ema_l["num_updates"] is not None or ema_r["num_updates"] is not None:
        ema_num_updates = [ema_l["num_updates"], ema_r["num_updates"]]
    et_l = ema_l["tensors"]
    et_r = ema_r["tensors"]
    if set(et_l.keys()) != set(et_r.keys()):
        only_el = sorted(set(et_l.keys()) - set(et_r.keys()))[:10]
        only_er = sorted(set(et_r.keys()) - set(et_l.keys()))[:10]
        if both_embedded:
            raise SystemExit(f"FME EMA key sets differ: only_aimip={only_el}, only_author={only_er}")
        bit_identical_ema = False
        for mk in (only_el + only_er)[:20]:
            mismatched_ema_keys.append(mk)
            ema_differences_l2[mk] = None
    for ek in sorted(set(et_l.keys()) & set(et_r.keys())):
        el = canon(ek, et_l[ek].detach().cpu(), "aimip", is_ema=True)
        er = canon(ek, et_r[ek].detach().cpu(), "author", is_ema=True)
        _check_finite("aimip-ema", ek, el)
        _check_finite("author-ema", ek, er)
        compared_ema_tensors += 1
        if el.shape != er.shape or el.dtype != er.dtype or tdigest(el) != tdigest(er):
            bit_identical_ema = False
            if len(mismatched_ema_keys) < 20:
                mismatched_ema_keys.append(ek)
            ema_differences_l2[ek] = tensor_l2_diff(el, er)

if min(changed_l, changed_r) == 0:
    raise SystemExit("Weights did not update in both parity arms")

l2_diff = math.sqrt(math.fsum(diff_sq))
l2_ref = math.sqrt(math.fsum(ref_sq))
rel_l2 = 0.0 if bit_identical else (l2_diff / max(l2_ref, 1e-30))
out_payload = {
    "compared_parameters": len(initial),
    "compared_state_dict_keys": len(shared_keys),
    "compared_buffers": buffer_tensors_checked,
    "compared_ema_tensors": compared_ema_tensors,
    "changed_tensors": [changed_l, changed_r],
    "bit_identical_final_weights": bool(bit_identical),
    "bit_identical_buffers": bool(bit_identical_buffers),
    "bit_identical_ema": bool(bit_identical_ema),
    "bit_identical_state_dict": bool(bit_identical and bit_identical_buffers and bit_identical_ema and not extra_keys),
    "weight_difference_l2": l2_diff,
    "reference_weight_l2": l2_ref,
    "relative_weight_difference_l2": rel_l2,
    "mismatched_keys": mismatched,
    "mismatched_buffer_keys": mismatched_buffers,
    "buffer_differences_l2": buffer_diffs,
    "mismatched_ema_keys": mismatched_ema_keys,
    "ema_differences_l2": ema_differences_l2,
    "frozen_parameters_verified": frozen_checked // 2 if frozen_checked else 0,
}
if ema_num_updates is not None:
    out_payload["ema_num_updates"] = ema_num_updates
if ema_not_comparable is not None:
    out_payload["ema_not_comparable"] = ema_not_comparable
if ema_l is not None or ema_r is not None:
    out_payload["ema_source_by_arm"] = {
        "aimip": ema_l.get("source") if ema_l is not None else None,
        "author": ema_r.get("source") if ema_r is not None else None,
    }
if extra_keys:
    out_payload["extra_state_dict_keys"] = extra_keys
lc_per_arm = {
    side: sorted(set(names))
    for side, names in layout_canonicalized_by_arm.items()
    if names
}
if lc_per_arm:
    out_payload["layout_canonicalized"] = sorted(
        set(layout_canonicalized_by_arm["aimip"]) | set(layout_canonicalized_by_arm["author"])
    )
    out_payload["layout_canonicalized_by_arm"] = lc_per_arm
ema_lc_per_arm = {
    side: sorted(set(names))
    for side, names in ema_layout_canonicalized_by_arm.items()
    if names
}
if ema_lc_per_arm:
    out_payload["ema_layout_canonicalized_by_arm"] = ema_lc_per_arm
print(json.dumps(out_payload))
"""


def _compare_ckpt_pair_via_python(
    left_arm: dict[str, Any],
    right_arm: dict[str, Any],
    initial_hashes: dict[str, str],
    *,
    updates: int,
) -> dict[str, Any]:
    """Compare two Lightning or FME checkpoints inside the backend venv Python (keeps parent torch-free)."""
    py = str(left_arm.get("python") or right_arm.get("python") or "")
    if not py:
        raise ExecutionError("Checkpoint parity arm missing backend python path.")
    ckpt_kind = str(left_arm.get("ckpt_kind") or right_arm.get("ckpt_kind") or "lightning")
    script = _FME_CKPT_COMPARE_SCRIPT if ckpt_kind == "fme" else _CKPT_COMPARE_SCRIPT
    init_opt_l = left_arm.get("initial_opt_step")
    init_opt_r = right_arm.get("initial_opt_step")
    if init_opt_l is not None and init_opt_r is not None and int(init_opt_l) != int(init_opt_r):
        raise ExecutionError(
            f"Initial optimizer step mismatch across parity arms: left={init_opt_l}, right={init_opt_r}"
        )
    initial_opt_step = init_opt_l if init_opt_l is not None else init_opt_r
    allowed_nf = sorted(
        set(left_arm.get("allowed_nonfinite_buffers") or []) | set(right_arm.get("allowed_nonfinite_buffers") or [])
    )
    spec = {
        "left_ckpt": str(left_arm["ckpt_path"]),
        "right_ckpt": str(right_arm["ckpt_path"]),
        "updates": int(updates),
        "initial_opt_step": int(initial_opt_step) if initial_opt_step is not None else None,
        "initial": initial_hashes,
        "frozen_left": left_arm.get("frozen_initial") or {},
        "frozen_right": right_arm.get("frozen_initial") or {},
        "allowed_nonfinite_buffers": allowed_nf,
    }
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [py, "-I", "-B", "-c", script],
        input=json.dumps(spec),
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise ExecutionError(f"Checkpoint weight comparison failed: {msg}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ExecutionError(f"Invalid checkpoint comparator output: {proc.stdout!r}") from exc


def _compare_weight_maps(
    left_map: dict[str, Any],
    right_map: dict[str, Any],
    initial_hashes: dict[str, str],
) -> dict[str, Any]:
    if not initial_hashes:
        raise ExecutionError("Initial parameter receipt is empty.")
    expected_keys = set(initial_hashes.keys())
    if set(left_map.keys()) != expected_keys or set(right_map.keys()) != expected_keys:
        raise ExecutionError("Parameter key sets differ between parity arms and initial receipt.")

    bit_identical = True
    changed_left = 0
    changed_right = 0
    diff_sq: list[float] = []
    ref_sq: list[float] = []
    mismatched_keys: list[str] = []

    for name in sorted(expected_keys):
        l_entry = left_map[name]
        r_entry = right_map[name]
        if hasattr(l_entry, "detach") and hasattr(r_entry, "detach"):
            import torch

            tl = l_entry.detach().cpu()
            tr = r_entry.detach().cpu()
            if (tl.is_floating_point() or tl.is_complex()) and not bool(torch.isfinite(tl).all().item()):
                raise ExecutionError(f"Non-finite numeric state in aimip weight {name!r}.")
            if (tr.is_floating_point() or tr.is_complex()) and not bool(torch.isfinite(tr).all().item()):
                raise ExecutionError(f"Non-finite numeric state in author weight {name!r}.")
            if tl.shape != tr.shape or tl.dtype != tr.dtype:
                raise ExecutionError(f"Parameter shape/dtype mismatch for {name!r}: {tl.shape} != {tr.shape}")
            l_sha = _torch_tensor_digest(tl)
            r_sha = _torch_tensor_digest(tr)
            dt = torch.complex128 if tl.is_complex() else torch.float64
            r64 = tr.to(dt)
            diff_sq.append(float((tl.to(dt) - r64).abs().square().sum().item()))
            ref_sq.append(float(r64.abs().square().sum().item()))
        else:
            l_vals, l_sha = _tensor_vec_and_digest(l_entry)
            r_vals, r_sha = _tensor_vec_and_digest(r_entry)
            if l_vals is not None and not all(math.isfinite(v) for v in l_vals):
                raise ExecutionError(f"Non-finite numeric state in aimip weight {name!r}.")
            if r_vals is not None and not all(math.isfinite(v) for v in r_vals):
                raise ExecutionError(f"Non-finite numeric state in author weight {name!r}.")
            if l_vals is not None and r_vals is not None:
                if len(l_vals) != len(r_vals):
                    raise ExecutionError(f"Parameter length mismatch for {name!r}: {len(l_vals)} != {len(r_vals)}")
                for a, b in zip(l_vals, r_vals):
                    diff_sq.append((a - b) * (a - b))
                    ref_sq.append(b * b)
        if l_sha != r_sha:
            bit_identical = False
            mismatched_keys.append(name)
        changed_left += int(l_sha != initial_hashes[name])
        changed_right += int(r_sha != initial_hashes[name])

    if min(changed_left, changed_right) == 0:
        raise ExecutionError("Weights did not update in both parity arms.")

    l2_diff: float | None = math.sqrt(math.fsum(diff_sq)) if diff_sq else (0.0 if bit_identical else None)
    l2_ref: float | None = math.sqrt(math.fsum(ref_sq)) if ref_sq else (1.0 if bit_identical else None)
    rel_l2: float | None = (
        0.0
        if bit_identical
        else (l2_diff / max(l2_ref, 1e-30) if (l2_diff is not None and l2_ref is not None) else None)
    )
    return {
        "compared_parameters": len(expected_keys),
        "changed_tensors": [changed_left, changed_right],
        "bit_identical_final_weights": bool(bit_identical),
        "weight_difference_l2": l2_diff,
        "reference_weight_l2": l2_ref,
        "relative_weight_difference_l2": rel_l2,
        "mismatched_keys": mismatched_keys[:20],
    }


def _compare_loss_lists(ours_losses: list[float], author_losses: list[float], updates: int) -> dict[str, Any]:
    if len(ours_losses) != int(updates) or len(author_losses) != int(updates):
        raise ExecutionError(
            f"Expected {updates} per-step losses per arm, got ours={len(ours_losses)}, author={len(author_losses)}."
        )
    rows: list[dict[str, Any]] = []
    exact = True
    max_rel = 0.0
    for idx, (a, b) in enumerate(zip(ours_losses, author_losses), start=1):
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise ExecutionError(f"Non-finite loss at step {idx}: ours={fa!r}, author={fb!r}.")
        step_exact = fa.hex() == fb.hex()
        exact &= step_exact
        rel = 0.0 if step_exact else abs(fa - fb) / max(abs(fb), 1e-30)
        max_rel = max(max_rel, rel)
        rows.append(
            {
                "step": idx,
                "aimip": fa,
                "aimip_hex": fa.hex(),
                "author": fb,
                "author_hex": fb.hex(),
                "bit_identical": step_exact,
                "relative": rel,
            }
        )
    return {
        "losses": rows,
        "exact_logged_losses": bool(exact),
        "max_relative_loss_difference": float(max_rel),
    }


def _compare_buffer_maps(
    left_buffers: dict[str, Any] | None,
    right_buffers: dict[str, Any] | None,
    *,
    allowed_nonfinite: set[str] | None = None,
) -> dict[str, Any]:
    l_buf = left_buffers or {}
    r_buf = right_buffers or {}
    allowed_nf = allowed_nonfinite or set()
    if set(l_buf.keys()) != set(r_buf.keys()):
        only_l = sorted(set(l_buf.keys()) - set(r_buf.keys()))[:10]
        only_r = sorted(set(r_buf.keys()) - set(l_buf.keys()))[:10]
        raise ExecutionError(f"Buffer key sets differ between parity arms: only_aimip={only_l}, only_author={only_r}")
    mismatched: list[str] = []
    buffer_diffs: dict[str, float | None] = {}
    for name in sorted(l_buf.keys()):
        l_vals, l_sha = _tensor_vec_and_digest(l_buf[name])
        r_vals, r_sha = _tensor_vec_and_digest(r_buf[name])
        if name not in allowed_nf:
            if l_vals is not None and not all(math.isfinite(v) for v in l_vals):
                raise ExecutionError(f"Non-finite numeric state in aimip buffer {name!r}.")
            if r_vals is not None and not all(math.isfinite(v) for v in r_vals):
                raise ExecutionError(f"Non-finite numeric state in author buffer {name!r}.")
            if hasattr(l_buf[name], "detach") and hasattr(r_buf[name], "detach"):
                import torch

                for side, t_obj in (("aimip", l_buf[name].detach().cpu()), ("author", r_buf[name].detach().cpu())):
                    if (t_obj.is_floating_point() or t_obj.is_complex()) and not bool(torch.isfinite(t_obj).all().item()):
                        raise ExecutionError(f"Non-finite numeric state in {side} buffer {name!r}.")
        if l_sha != r_sha:
            mismatched.append(name)
            if l_vals is not None and r_vals is not None and len(l_vals) == len(r_vals):
                buffer_diffs[name] = math.sqrt(math.fsum((a - b) * (a - b) for a, b in zip(l_vals, r_vals)))
            else:
                buffer_diffs[name] = None
    return {
        "compared_buffers": len(l_buf),
        "bit_identical_buffers": len(mismatched) == 0,
        "mismatched_buffer_keys": mismatched[:20],
        "buffer_differences_l2": buffer_diffs,
    }


def canonicalize_fme_parameter(name: str, tensor: Any) -> tuple[Any, bool]:
    """Canonicalize legacy 4-D SpectralConvS2 filter weights `(in, out, nlat, 2)` -> `(1, nlat, out, in, 2)` (bit-exact)."""
    if str(name).endswith(("filter.filter.weight", "filterfilterweight")) and getattr(tensor, "ndim", None) == 4:
        return tensor.detach().unsqueeze(0).permute(0, 3, 2, 1, 4), True
    return tensor, False


def _compare_ema_maps(
    left_ema: dict[str, Any] | None,
    right_ema: dict[str, Any] | None,
) -> dict[str, Any]:
    if (left_ema is None) != (right_ema is None):
        raise ExecutionError("EMA presence mismatch: only one parity arm contains EMA state.")
    if left_ema is None and right_ema is None:
        return {
            "compared_ema_tensors": 0,
            "bit_identical_ema": True,
            "mismatched_ema_keys": [],
            "ema_differences_l2": {},
        }
    assert isinstance(left_ema, dict) and isinstance(right_ema, dict)

    def _norm_ema_num(val: Any) -> int | None:
        if val is None:
            return None
        if hasattr(val, "numel") and callable(val.numel) and int(val.numel()) != 1:
            raise ExecutionError(f"Unexpected non-scalar EMA num_updates value: {val!r}")
        if hasattr(val, "item") and not isinstance(val, (int, float, str, bytes)):
            return int(val.item())
        return int(val)

    _ema_meta_keys = {"decay", "num_updates", "faster_decay_at_start", "module_name_to_ema_name"}
    l_num = _norm_ema_num(left_ema.get("num_updates"))
    r_num = _norm_ema_num(right_ema.get("num_updates"))
    l_params = (
        left_ema.get("ema_params")
        if "ema_params" in left_ema
        else {k: v for k, v in left_ema.items() if k not in _ema_meta_keys}
    )
    r_params = (
        right_ema.get("ema_params")
        if "ema_params" in right_ema
        else {k: v for k, v in right_ema.items() if k not in _ema_meta_keys}
    )
    if not isinstance(l_params, dict) or not isinstance(r_params, dict):
        raise ExecutionError("Malformed EMA params dict in parity arm.")
    if set(l_params.keys()) != set(r_params.keys()):
        only_l = sorted(set(l_params.keys()) - set(r_params.keys()))[:10]
        only_r = sorted(set(r_params.keys()) - set(l_params.keys()))[:10]
        raise ExecutionError(f"EMA key sets differ between parity arms: only_aimip={only_l}, only_author={only_r}")
    mismatched: list[str] = []
    ema_diffs: dict[str, float | None] = {}
    ema_lc_by_arm: dict[str, list[str]] = {"aimip": [], "author": []}
    if l_num != r_num:
        mismatched.append("ema.num_updates")
        ema_diffs["ema.num_updates"] = None
    for name in sorted(l_params.keys()):
        l_entry, l_was_c = canonicalize_fme_parameter(name, l_params[name])
        r_entry, r_was_c = canonicalize_fme_parameter(name, r_params[name])
        if l_was_c:
            ema_lc_by_arm["aimip"].append(name)
        if r_was_c:
            ema_lc_by_arm["author"].append(name)
        l_vals, l_sha = _tensor_vec_and_digest(l_entry)
        r_vals, r_sha = _tensor_vec_and_digest(r_entry)
        if l_vals is not None and not all(math.isfinite(v) for v in l_vals):
            raise ExecutionError(f"Non-finite numeric state in aimip EMA tensor {name!r}.")
        if r_vals is not None and not all(math.isfinite(v) for v in r_vals):
            raise ExecutionError(f"Non-finite numeric state in author EMA tensor {name!r}.")
        if hasattr(l_entry, "detach") and hasattr(r_entry, "detach"):
            import torch

            for side, t_obj in (("aimip", l_entry.detach().cpu()), ("author", r_entry.detach().cpu())):
                if (t_obj.is_floating_point() or t_obj.is_complex()) and not bool(torch.isfinite(t_obj).all().item()):
                    raise ExecutionError(f"Non-finite numeric state in {side} EMA tensor {name!r}.")
        if l_sha != r_sha:
            mismatched.append(name)
            if l_vals is not None and r_vals is not None and len(l_vals) == len(r_vals):
                ema_diffs[name] = math.sqrt(math.fsum((a - b) * (a - b) for a, b in zip(l_vals, r_vals)))
            elif (
                hasattr(l_entry, "detach")
                and hasattr(r_entry, "detach")
                and l_entry.shape == r_entry.shape
                and l_entry.dtype == r_entry.dtype
            ):
                import torch

                dt = torch.complex128 if l_entry.is_complex() else torch.float64
                ema_diffs[name] = float(
                    (l_entry.detach().cpu().to(dt) - r_entry.detach().cpu().to(dt)).abs().square().sum().sqrt().item()
                )
            else:
                ema_diffs[name] = None
    out: dict[str, Any] = {
        "compared_ema_tensors": len(l_params),
        "bit_identical_ema": len(mismatched) == 0,
        "mismatched_ema_keys": mismatched[:20],
        "ema_differences_l2": ema_diffs,
    }
    if l_num is not None or r_num is not None:
        out["ema_num_updates"] = [l_num, r_num]
    ema_lc_clean = {side: sorted(set(names)) for side, names in ema_lc_by_arm.items() if names}
    if ema_lc_clean:
        out["ema_layout_canonicalized_by_arm"] = ema_lc_clean
    return out


def _compare_arm_weights(
    left_arm: dict[str, Any],
    right_arm: dict[str, Any],
    initial_hashes: dict[str, str],
    *,
    updates: int,
) -> dict[str, Any]:
    if "ckpt_path" in left_arm and "ckpt_path" in right_arm:
        return _compare_ckpt_pair_via_python(left_arm, right_arm, initial_hashes, updates=updates)
    allowed_nf = set(left_arm.get("allowed_nonfinite_buffers") or []) | set(right_arm.get("allowed_nonfinite_buffers") or [])
    w_cmp = _compare_weight_maps(left_arm["weights"], right_arm["weights"], initial_hashes)
    b_cmp = _compare_buffer_maps(left_arm.get("buffers"), right_arm.get("buffers"), allowed_nonfinite=allowed_nf)
    e_cmp = _compare_ema_maps(left_arm.get("ema"), right_arm.get("ema"))
    extra_keys = list(left_arm.get("extra_state_dict_keys") or []) + list(right_arm.get("extra_state_dict_keys") or [])
    res = {
        **w_cmp,
        **b_cmp,
        **e_cmp,
        "compared_state_dict_keys": w_cmp["compared_parameters"] + b_cmp["compared_buffers"],
        "bit_identical_state_dict": bool(
            w_cmp["bit_identical_final_weights"]
            and b_cmp["bit_identical_buffers"]
            and e_cmp["bit_identical_ema"]
            and not extra_keys
        ),
    }
    if extra_keys:
        res["extra_state_dict_keys"] = extra_keys
    return res


def _is_valid_audit(config_audit: Any) -> bool:
    if not isinstance(config_audit, dict):
        return False
    counts = config_audit.get("counts")
    return (
        isinstance(counts, dict)
        and isinstance(counts.get("x"), int)
        and isinstance(config_audit.get("diffs"), list)
    )


def compare_parity_arms(
    ours_arm: dict[str, Any],
    author_arm: dict[str, Any],
    *,
    updates: int,
    config_audit: dict[str, Any] | None = None,
    deterministic_mode: bool = True,
    nondeterministic_op: str | None = None,
    unexplained_config_diffs: int | None = None,
    repeat_arms: tuple[dict[str, Any], dict[str, Any]] | None = None,
    reported_loss_diff_cause: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two parity arm results and assign verdict (`bit-identical` | `bit-identical-weights` | `within-noise` | `unaudited` | `failed`)."""
    ours_init = ours_arm.get("initial") or {}
    author_init = author_arm.get("initial") or {}
    if not ours_init or ours_init != author_init:
        raise ExecutionError("Initial trainable parameter digests differ between parity arms.")

    # Verify frozen weights (e.g. LoRA base weights or AW-Gen 4-seed det_model) stayed identical.
    frozen_checked = 0
    if not ("ckpt_path" in ours_arm and "ckpt_path" in author_arm):
        for label, arm in (("aimip", ours_arm), ("author", author_arm)):
            frozen_init = arm.get("frozen_initial") or {}
            frozen_final = arm.get("frozen_final") or {}
            if frozen_init:
                for k, orig_sha in frozen_init.items():
                    if k not in frozen_final:
                        raise ExecutionError(f"Frozen parameter {k!r} missing from {label} final weights.")
                    _, final_sha = _tensor_vec_and_digest(frozen_final[k])
                    if final_sha != orig_sha:
                        raise ExecutionError(f"Frozen parameter {k!r} mutated in {label} arm.")
                    frozen_checked += 1

    loss_cmp = _compare_loss_lists(ours_arm["losses"], author_arm["losses"], updates)
    weight_cmp = _compare_arm_weights(ours_arm, author_arm, ours_init, updates=updates)
    if "frozen_parameters_verified" in weight_cmp:
        ckpt_frozen = int(weight_cmp.pop("frozen_parameters_verified") or 0)
        if ckpt_frozen:
            frozen_checked = ckpt_frozen * 2

    # Read back runtime determinism flags observed in BOTH arms.
    strict_det = bool(deterministic_mode and nondeterministic_op is None)
    ours_det_ok, ours_det_issues = _verify_arm_determinism_flags(
        ours_arm.get("determinism_flags"), strict=strict_det
    )
    auth_det_ok, auth_det_issues = _verify_arm_determinism_flags(
        author_arm.get("determinism_flags"), strict=strict_det
    )
    determinism_verified = bool(ours_det_ok and auth_det_ok)
    observed_determinism = {
        "aimip": ours_arm.get("determinism_flags"),
        "author": author_arm.get("determinism_flags"),
        "aimip_issues": ours_det_issues,
        "author_issues": auth_det_issues,
    }

    has_audit = _is_valid_audit(config_audit)
    if unexplained_config_diffs is None:
        unexplained_n = int(config_audit["counts"]["x"]) if has_audit else None
    else:
        unexplained_n = int(unexplained_config_diffs)

    ours_rt = ours_arm.get("runtime") if isinstance(ours_arm.get("runtime"), dict) else None
    auth_rt = author_arm.get("runtime") if isinstance(author_arm.get("runtime"), dict) else None
    env_diffs: list[dict[str, Any]] = []
    if ours_rt is not None and auth_rt is not None:
        for rkey in ("torch_version", "cuda_version", "numpy_version", "fme_version"):
            ov, av = ours_rt.get(rkey), auth_rt.get(rkey)
            if ov is not None and av is not None and str(ov) != str(av):
                env_diffs.append({"key": rkey, "aimip": str(ov), "author": str(av)})
    torch_diff = next((d for d in env_diffs if d["key"] == "torch_version"), None)
    extra_sd_keys = list(weight_cmp.get("extra_state_dict_keys") or [])
    if extra_sd_keys:
        weight_cmp = {**weight_cmp, "bit_identical_state_dict": False}
    has_cross_runtime_or_meta_diff = bool(torch_diff is not None or extra_sd_keys)
    extra_keys_note = (
        f"; extra non-tensor metadata keys: {[e['key'] for e in extra_sd_keys]} "
        f"(value=None, unused in forward; see extra_state_dict_keys)"
        if extra_sd_keys
        else ""
    )

    buffers_compared = (
        isinstance(weight_cmp.get("bit_identical_buffers"), bool)
        and isinstance(weight_cmp.get("compared_buffers"), int)
    )
    buffers_bit_identical = bool(buffers_compared and weight_cmp.get("bit_identical_buffers") is True)
    ema_compared = (
        isinstance(weight_cmp.get("bit_identical_ema"), bool)
        and isinstance(weight_cmp.get("compared_ema_tensors"), int)
    )
    ema_bit_identical = bool(
        (not ema_compared and "bit_identical_ema" not in weight_cmp)
        or (ema_compared and weight_cmp.get("bit_identical_ema") is True)
    )

    same_arm_spread: dict[str, Any] | None = None
    if not has_audit:
        verdict = "unaudited"
        reason = "Config audit missing or malformed; bit-identical requires a verified config audit."
    elif (unexplained_n or 0) > 0:
        verdict = "failed"
        reason = f"{unexplained_n} unexplained config difference(s)."
    elif strict_det:
        if not determinism_verified:
            verdict = "failed"
            reason = (
                f"Deterministic runtime flags not verified in both arms "
                f"(aimip={ours_det_issues}, author={auth_det_issues})."
            )
        elif (
            not has_cross_runtime_or_meta_diff
            and loss_cmp["exact_logged_losses"]
            and weight_cmp["bit_identical_final_weights"]
            and buffers_bit_identical
            and ema_bit_identical
        ):
            verdict = "bit-identical"
            reason = "Losses, final weights, buffers, and EMA state match bit-for-bit in verified deterministic mode."
        elif (
            has_cross_runtime_or_meta_diff
            and weight_cmp["bit_identical_final_weights"]
            and buffers_bit_identical
            and ema_bit_identical
            and (
                loss_cmp["exact_logged_losses"]
                or loss_cmp["max_relative_loss_difference"] <= BIT_IDENTICAL_WEIGHTS_MAX_REL_LOSS
            )
        ):
            verdict = "bit-identical-weights"
            reason = (
                f"All shared weights, buffers, and EMA state match bit-for-bit in verified deterministic mode "
                f"(max_rel_loss={loss_cmp['max_relative_loss_difference']:.3e}), but arms are not "
                f"strictly bit-identical due to cross-runtime / metadata differences{extra_keys_note}."
            )
        elif (
            not has_cross_runtime_or_meta_diff
            and weight_cmp["bit_identical_final_weights"]
            and buffers_bit_identical
            and ema_bit_identical
            and loss_cmp["max_relative_loss_difference"] <= BIT_IDENTICAL_WEIGHTS_MAX_REL_LOSS
            and _is_valid_loss_diff_cause(reported_loss_diff_cause)
        ):
            verdict = "bit-identical-weights"
            reason = (
                f"Final weights, buffers, and EMA state match bit-for-bit in verified deterministic mode; "
                f"reported scalar loss differs by {loss_cmp['max_relative_loss_difference']:.3e} "
                f"(<= {BIT_IDENTICAL_WEIGHTS_MAX_REL_LOSS:.0e}) due to source-verified reduction difference: "
                f"{reported_loss_diff_cause['summary']}"
            )
        else:
            verdict = "failed"
            rel_w = weight_cmp["relative_weight_difference_l2"]
            rel_w_s = f"{rel_w:.3e}" if rel_w is not None else "n/a"
            buf_ok = weight_cmp.get("bit_identical_buffers") if buffers_compared else "uncompared"
            ema_ok = weight_cmp.get("bit_identical_ema") if ema_compared else "n/a"
            reason = (
                f"Deterministic arms diverged (max_rel_loss={loss_cmp['max_relative_loss_difference']:.3e}, "
                f"rel_weight_l2={rel_w_s}, bit_identical_buffers={buf_ok}, bit_identical_ema={ema_ok}){extra_keys_note}."
            )
    elif nondeterministic_op is not None and repeat_arms is not None:
        ours_rep, author_rep = repeat_arms
        ours_rep_init = ours_rep.get("initial") or {}
        auth_rep_init = author_rep.get("initial") or {}
        rep_init_ok = bool(
            ours_rep_init == ours_init
            and auth_rep_init == author_init
            and (ours_rep.get("frozen_initial") or {}) == (ours_arm.get("frozen_initial") or {})
            and (author_rep.get("frozen_initial") or {}) == (author_arm.get("frozen_initial") or {})
        )
        ours_rep_det_ok, ours_rep_det_issues = _verify_arm_determinism_flags(
            ours_rep.get("determinism_flags"), strict=False
        )
        auth_rep_det_ok, auth_rep_det_issues = _verify_arm_determinism_flags(
            author_rep.get("determinism_flags"), strict=False
        )
        observed_determinism["aimip_repeat"] = ours_rep.get("determinism_flags")
        observed_determinism["author_repeat"] = author_rep.get("determinism_flags")
        observed_determinism["aimip_repeat_issues"] = ours_rep_det_issues
        observed_determinism["author_repeat_issues"] = auth_rep_det_issues
        determinism_verified = bool(determinism_verified and ours_rep_det_ok and auth_rep_det_ok)

        ours_self_w = _compare_arm_weights(ours_arm, ours_rep, ours_init, updates=updates)
        auth_self_w = _compare_arm_weights(author_arm, author_rep, author_init, updates=updates)
        ours_self_l = _compare_loss_lists(ours_arm["losses"], ours_rep["losses"], updates)
        auth_self_l = _compare_loss_lists(author_arm["losses"], author_rep["losses"], updates)
        w_spread = max(
            ours_self_w["relative_weight_difference_l2"],
            auth_self_w["relative_weight_difference_l2"],
        )
        l_spread = max(
            ours_self_l["max_relative_loss_difference"],
            auth_self_l["max_relative_loss_difference"],
        )
        rep_buffers_compared = (
            buffers_compared
            and isinstance(ours_self_w.get("bit_identical_buffers"), bool)
            and isinstance(ours_self_w.get("compared_buffers"), int)
            and isinstance(auth_self_w.get("bit_identical_buffers"), bool)
            and isinstance(auth_self_w.get("compared_buffers"), int)
        )
        cross_mismatched_bufs = list(weight_cmp.get("mismatched_buffer_keys") or [])
        ours_mismatched_bufs = list(ours_self_w.get("mismatched_buffer_keys") or [])
        auth_mismatched_bufs = list(auth_self_w.get("mismatched_buffer_keys") or [])
        cross_buf_diffs = weight_cmp.get("buffer_differences_l2")
        ours_buf_diffs = ours_self_w.get("buffer_differences_l2")
        auth_buf_diffs = auth_self_w.get("buffer_differences_l2")
        if not rep_buffers_compared:
            buffers_within_noise = False
        elif buffers_bit_identical:
            buffers_within_noise = True
        elif (
            isinstance(cross_buf_diffs, dict)
            and isinstance(ours_buf_diffs, dict)
            and isinstance(auth_buf_diffs, dict)
            and cross_mismatched_bufs
            and len(cross_mismatched_bufs) < 20
        ):
            buffers_within_noise = True
            for bkey in cross_mismatched_bufs:
                cdiff = cross_buf_diffs.get(bkey)
                if cdiff is None or not math.isfinite(float(cdiff)):
                    buffers_within_noise = False
                    break
                odiff = ours_buf_diffs.get(bkey, 0.0)
                adiff = auth_buf_diffs.get(bkey, 0.0)
                if odiff is None or adiff is None:
                    buffers_within_noise = False
                    break
                bspread = max(float(odiff), float(adiff))
                if not math.isfinite(bspread) or float(cdiff) > bspread:
                    buffers_within_noise = False
                    break
        else:
            buffers_within_noise = False
        cross_mismatched_ema = list(weight_cmp.get("mismatched_ema_keys") or [])
        cross_ema_diffs = weight_cmp.get("ema_differences_l2")
        ours_ema_diffs = ours_self_w.get("ema_differences_l2")
        auth_ema_diffs = auth_self_w.get("ema_differences_l2")
        if ema_bit_identical:
            ema_within_noise = True
        elif (
            isinstance(cross_ema_diffs, dict)
            and isinstance(ours_ema_diffs, dict)
            and isinstance(auth_ema_diffs, dict)
            and cross_mismatched_ema
            and len(cross_mismatched_ema) < 20
        ):
            ema_within_noise = True
            for ekey in cross_mismatched_ema:
                cdiff = cross_ema_diffs.get(ekey)
                if cdiff is None or not math.isfinite(float(cdiff)):
                    ema_within_noise = False
                    break
                odiff = ours_ema_diffs.get(ekey, 0.0)
                adiff = auth_ema_diffs.get(ekey, 0.0)
                if odiff is None or adiff is None:
                    ema_within_noise = False
                    break
                espread = max(float(odiff), float(adiff))
                if not math.isfinite(espread) or float(cdiff) > espread:
                    ema_within_noise = False
                    break
        else:
            ema_within_noise = False
        same_arm_spread = {
            "ours_weight_rel_l2": ours_self_w["relative_weight_difference_l2"],
            "author_weight_rel_l2": auth_self_w["relative_weight_difference_l2"],
            "max_weight_rel_l2": w_spread,
            "ours_max_rel_loss": ours_self_l["max_relative_loss_difference"],
            "author_max_rel_loss": auth_self_l["max_relative_loss_difference"],
            "max_rel_loss": l_spread,
            "buffers_compared": bool(rep_buffers_compared),
            "buffers_within_noise": bool(buffers_within_noise),
            "ema_within_noise": bool(ema_within_noise),
            "repeat_controls_verified": bool(rep_init_ok and ours_rep_det_ok and auth_rep_det_ok),
            "ours_mismatched_buffers": ours_mismatched_bufs,
            "author_mismatched_buffers": auth_mismatched_bufs,
            "repeat_pairs_per_arm": 1,
        }
        if (
            rep_init_ok
            and determinism_verified
            and not has_cross_runtime_or_meta_diff
            and weight_cmp["relative_weight_difference_l2"] <= w_spread
            and loss_cmp["max_relative_loss_difference"] <= l_spread
            and buffers_within_noise
            and ema_within_noise
        ):
            verdict = "within-noise"
            reason = (
                f"Non-deterministic op {nondeterministic_op!r}: cross-arm diff "
                f"({weight_cmp['relative_weight_difference_l2']:.3e}) <= same-arm spread ({w_spread:.3e}); "
                f"buffers verified (compared={weight_cmp.get('compared_buffers')}, "
                f"bit_identical={buffers_bit_identical}); "
                f"EMA verified (compared={weight_cmp.get('compared_ema_tensors', 0)}, "
                f"bit_identical={ema_bit_identical})."
            )
        else:
            verdict = "failed"
            if not rep_init_ok:
                reason = (
                    f"Non-deterministic op {nondeterministic_op!r}: repeat control arms did not start from "
                    f"identical initial/frozen digests."
                )
            elif not determinism_verified:
                reason = (
                    f"Non-deterministic op {nondeterministic_op!r}: fallback warn_only=True determinism flags "
                    f"not verified in both arms and repeat controls "
                    f"(aimip={ours_det_issues}, author={auth_det_issues}, "
                    f"aimip_repeat={ours_rep_det_issues}, author_repeat={auth_rep_det_issues})."
                )
            elif not rep_buffers_compared:
                reason = (
                    f"Non-deterministic op {nondeterministic_op!r}: buffers were not compared in both arms "
                    f"(fail closed)."
                )
            elif has_cross_runtime_or_meta_diff:
                rel_w = weight_cmp["relative_weight_difference_l2"]
                rel_w_s = f"{rel_w:.3e}" if rel_w is not None else "n/a"
                reason = (
                    f"Cross-version / runtime arms diverged under warn_only=True ({nondeterministic_op!r}): "
                    f"max_rel_loss={loss_cmp['max_relative_loss_difference']:.3e}, rel_weight_l2={rel_w_s}, "
                    f"same_arm_spread={w_spread:.3e}{extra_keys_note}."
                )
            elif not buffers_within_noise:
                reason = (
                    f"Non-deterministic op {nondeterministic_op!r}: cross-arm buffer mismatch "
                    f"({cross_mismatched_bufs[:6]}) exceeds same-arm numeric repeat spread."
                )
            elif (
                weight_cmp["relative_weight_difference_l2"] > w_spread
                or loss_cmp["max_relative_loss_difference"] > l_spread
            ):
                reason = (
                    f"Non-deterministic op {nondeterministic_op!r}: cross-arm diff "
                    f"({weight_cmp['relative_weight_difference_l2']:.3e}) exceeds same-arm spread ({w_spread:.3e})."
                )
            elif not ema_within_noise:
                reason = (
                    f"Non-deterministic op {nondeterministic_op!r}: cross-arm EMA mismatch "
                    f"({cross_mismatched_ema[:6]}) exceeds same-arm numeric repeat spread."
                )
            else:
                reason = (
                    f"Non-deterministic op {nondeterministic_op!r}: cross-arm diff "
                    f"({weight_cmp['relative_weight_difference_l2']:.3e}) exceeds same-arm spread ({w_spread:.3e})."
                )
    else:
        verdict = "failed"
        reason = "Non-deterministic op encountered without repeat-arm spread measurement."

    ours_times = ours_arm.get("batch_times")
    auth_times = author_arm.get("batch_times")
    expect_batch_times = bool(
        ours_arm.get("require_batch_times")
        or author_arm.get("require_batch_times")
        or ("batch_times" in ours_arm)
        or ("batch_times" in author_arm)
    )
    batch_times_doc: dict[str, Any] | None = None
    if expect_batch_times:
        have_lists = (
            isinstance(ours_times, list)
            and isinstance(auth_times, list)
            and len(ours_times) == int(updates)
            and len(auth_times) == int(updates)
        )
        recorded = bool(
            have_lists and (any(x is not None for x in ours_times) or any(x is not None for x in auth_times))
        )
        all_present = bool(
            have_lists and all(a is not None and b is not None for a, b in zip(ours_times, auth_times))
        )
        times_equal = bool(all_present and all(a == b for a, b in zip(ours_times, auth_times)))
        if have_lists:
            for row, ot, at in zip(loss_cmp["losses"], ours_times, auth_times):
                row["aimip_batch_time"] = ot
                row["author_batch_time"] = at
                row["batch_time_equal"] = bool(ot is not None and at is not None and ot == at)
        batch_times_doc = {
            "recorded": bool(recorded),
            "equal": bool(times_equal),
            "missing": not all_present,
            "aimip": list(ours_times) if isinstance(ours_times, list) else None,
            "author": list(auth_times) if isinstance(auth_times, list) else None,
        }
        if not times_equal:
            if verdict in ("bit-identical", "bit-identical-weights", "within-noise"):
                verdict = "failed"
            if not all_present:
                reason = f"{reason} [batch_times_equal=False; missing or incomplete batch timestamps]"
            else:
                reason = f"{reason} [batch_times_equal=False]"
        else:
            reason = f"{reason} [batch_times_equal=True]"

    ema_nc = weight_cmp.get("ema_not_comparable")
    if ema_nc:
        if verdict in ("bit-identical", "bit-identical-weights", "within-noise"):
            verdict = "failed"
        reason = f"{reason} [{ema_nc}]"

    if torch_diff is not None:
        reason = (
            f"{reason} [recorded runtime difference: torch aimip={torch_diff['aimip']} "
            f"vs author={torch_diff['author']}]"
        )

    out: dict[str, Any] = {
        "verdict": verdict,
        "reason": reason,
        "audited": bool(has_audit),
        "deterministic_mode": bool(strict_det and determinism_verified),
        "determinism_verified": bool(determinism_verified),
        "observed_determinism": observed_determinism,
        "nondeterministic_op": nondeterministic_op,
        "unexplained_config_diffs": unexplained_n,
        "updates": int(updates),
        **loss_cmp,
        **weight_cmp,
    }
    if batch_times_doc is not None:
        out["batch_times"] = batch_times_doc
    if ours_rt is not None or auth_rt is not None:
        out["arm_runtime"] = {"aimip": ours_rt, "author": auth_rt}
    if env_diffs:
        out["environment_differences"] = env_diffs
    if extra_sd_keys:
        out["extra_state_dict_keys"] = extra_sd_keys
    lc_aimip = sorted(
        set(ours_arm.get("layout_canonicalized") or [])
        | set((weight_cmp.get("layout_canonicalized_by_arm") or {}).get("aimip") or [])
        | set((weight_cmp.get("ema_layout_canonicalized_by_arm") or {}).get("aimip") or [])
    )
    lc_author = sorted(
        set(author_arm.get("layout_canonicalized") or [])
        | set((weight_cmp.get("layout_canonicalized_by_arm") or {}).get("author") or [])
        | set((weight_cmp.get("ema_layout_canonicalized_by_arm") or {}).get("author") or [])
    )
    if lc_aimip or lc_author:
        out["layout_canonicalized"] = sorted(set(lc_aimip) | set(lc_author))
        out["layout_canonicalized_by_arm"] = {"aimip": lc_aimip, "author": lc_author}
    if frozen_checked:
        out["frozen_parameters_verified"] = frozen_checked // 2
    if same_arm_spread is not None:
        out["same_arm_spread"] = same_arm_spread
    if verdict == "bit-identical-weights" and reported_loss_diff_cause is not None:
        out["reported_loss_diff_cause"] = copy.deepcopy(reported_loss_diff_cause)
    return out


# ----------------------------------------------------------------------------- speed-up gate (Section 3)


def check_speedup_gate(parity_source: str | Path | dict[str, Any], *, machine: str) -> bool:
    """Return True iff *parity_source* proves audited, bit-identical deterministic parity on *machine*."""
    if isinstance(parity_source, dict):
        doc = parity_source
    else:
        p = Path(parity_source)
        if not p.is_file():
            return False
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
    if not isinstance(doc, dict) or doc.get("schema") != PARITY_SCHEMA:
        return False
    return bool(
        str(doc.get("machine") or "") == str(machine)
        and doc.get("audited") is True
        and _is_valid_audit(doc.get("config_audit"))
        and doc.get("deterministic_mode") is True
        and doc.get("determinism_verified") is True
        and doc.get("verdict") == "bit-identical"
        and doc.get("unexplained_config_diffs") == 0
        and doc.get("bit_identical_final_weights") is True
        and doc.get("bit_identical_buffers") is True
        and doc.get("bit_identical_ema", True) is True
        and doc.get("bit_identical_state_dict") is True
        and doc.get("exact_logged_losses") is True
        and not doc.get("extra_state_dict_keys")
        and not doc.get("environment_differences")
        and (doc.get("provenance") or {}).get("upstream_composable_as_is") is not False
    )


# ----------------------------------------------------------------------------- docs table writer (Section 4)


def _fmt_metric(val: float, *, exact: bool) -> str:
    if exact or val == 0.0:
        return "0"
    return f"{val:.2e}"


def format_parity_table_row(parity_doc: dict[str, Any]) -> str:
    """Format one human-readable Markdown row for `docs/training-parity.md` (one row per model × machine)."""
    model = str(parity_doc["model"])
    if parity_doc.get("lora"):
        model = f"{model} (LoRA {parity_doc['lora']})"
    machine = str(parity_doc.get("machine") or "unknown")
    verdict = str(parity_doc["verdict"])
    if parity_doc.get("deterministic_mode"):
        det = "yes"
    elif parity_doc.get("nondeterministic_op"):
        det = f"fallback ({parity_doc['nondeterministic_op']})"
    else:
        det = "unverified"
    loss_s = _fmt_metric(
        float(parity_doc.get("max_relative_loss_difference", 0.0)),
        exact=bool(parity_doc.get("exact_logged_losses")),
    )
    rel_w_val = parity_doc.get("relative_weight_difference_l2")
    wt_s = (
        "0, identical bits"
        if parity_doc.get("bit_identical_final_weights")
        else (f"{float(rel_w_val):.2e}" if rel_w_val is not None else "n/a")
    )
    updates = int(parity_doc.get("updates", 0))
    ref = parity_doc.get("train_reference") or {}
    src = ref.get("source") or {}
    ref_s = f"{src.get('repo', '?')}@{src.get('ref', '?')}" if src else "aimip-extension"
    if parity_doc.get("pin_label"):
        ref_s = f"{ref_s} ({parity_doc['pin_label']})"
    date_s = str(parity_doc.get("created_utc", ""))[:10] or datetime.date.today().isoformat()
    return f"| `{model}` | `{machine}` | `{verdict}` | {det} | {loss_s} | {wt_s} | {updates} | `{ref_s}` | {date_s} |"


def update_parity_docs_table(docs_path: str | Path, parity_doc: dict[str, Any]) -> str:
    """Insert or replace the `(model, machine)` row in `docs/training-parity.md` atomically."""
    path = Path(docs_path)
    text = path.read_text(encoding="utf-8") if path.is_file() else "# Same training as the authors\n"
    new_row = format_parity_table_row(parity_doc)
    row_key = (
        f"`{parity_doc['model']}`"
        if not parity_doc.get("lora")
        else f"`{parity_doc['model']} (LoRA {parity_doc['lora']})`"
    )
    machine_key = f"`{parity_doc.get('machine') or 'unknown'}`"

    lines = text.splitlines()
    if _MATRIX_HEADING not in lines:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend([_MATRIX_HEADING, "", _MATRIX_HEADER, _MATRIX_SEP, new_row])
    else:
        heading_idx = lines.index(_MATRIX_HEADING)
        sep_idx = None
        for i in range(heading_idx + 1, len(lines)):
            if lines[i].strip().startswith("|---"):
                sep_idx = i
                break
        if sep_idx is None:
            lines.insert(heading_idx + 1, "")
            lines.insert(heading_idx + 2, _MATRIX_HEADER)
            lines.insert(heading_idx + 3, _MATRIX_SEP)
            lines.insert(heading_idx + 4, new_row)
        else:
            end_idx = sep_idx + 1
            replaced = False
            while end_idx < len(lines) and lines[end_idx].lstrip().startswith("|"):
                cols = [c.strip() for c in lines[end_idx].strip().strip("|").split("|")]
                if len(cols) >= 2 and cols[0] == row_key and cols[1] == machine_key:
                    lines[end_idx] = new_row
                    replaced = True
                    break
                end_idx += 1
            if not replaced:
                lines.insert(end_idx, new_row)

    updated = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".parity-doc-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(updated)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return new_row


# ----------------------------------------------------------------------------- orchestrator


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".parity-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)
            fh.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _detect_machine_label(explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    site_env = (os.environ.get("AIMIP_SITE") or "").strip()
    if site_env:
        return site_env
    return f"{platform.system().lower()}-{platform.machine().lower()}"


# ----------------------------------------------------------------------------- live geoarches parity runner

_GEOARCHES_STEP_RE = re.compile(r"^Step\s+(\d+):\s+loss=([^\s]+)\s*$")


def _parse_geoarches_aimip_losses(log_path: str | Path, updates: int) -> list[float]:
    """Parse exact per-step float losses from `aimip train`'s `out.log` (`Step K: loss=repr(val)`)."""
    p = Path(log_path)
    if not p.is_file():
        raise ExecutionError(f"AIMIP geoarches training log missing: {p}")
    losses: list[float] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        m = _GEOARCHES_STEP_RE.match(line.strip())
        if not m:
            continue
        step = int(m.group(1))
        val = float(m.group(2))
        if step != len(losses) + 1 or not math.isfinite(val):
            raise ExecutionError(f"Invalid step/loss record in {p}: {line!r}")
        losses.append(val)
    if len(losses) != int(updates):
        raise ExecutionError(f"Expected {updates} per-step losses in {p}, found {len(losses)}.")
    return losses


def _parse_geoarches_author_losses(jsonl_path: str | Path, updates: int) -> list[float]:
    """Parse exact per-step hex losses recorded by the parity wrapper on plain `geoarches.main_hydra`."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise ExecutionError(f"Authors' geoarches parity loss log missing: {p}")
    losses: list[float] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        step = int(rec["step"])
        val = float.fromhex(str(rec["loss_hex"]))
        if step != len(losses) + 1 or not math.isfinite(val) or val.hex() != str(rec["loss_hex"]):
            raise ExecutionError(f"Invalid authors' loss record in {p}: {rec!r}")
        losses.append(val)
    if len(losses) != int(updates):
        raise ExecutionError(f"Expected {updates} per-step losses in {p}, found {len(losses)}.")
    return losses


def _overrides_to_dict(overrides: list[str]) -> dict[str, str]:
    """Convert Hydra `k=v` override strings into a nested/slash-keyed dict for `diff_configs`."""
    out: dict[str, str] = {}
    for item in overrides:
        k, sep, v = item.partition("=")
        if not sep:
            continue
        clean_k = k.lstrip("+").replace(".", "/")
        out[clean_k] = v
    return out


def _trim_cuda_visible_devices(env: dict[str, str], gpus: int) -> None:
    """Restrict CUDA_VISIBLE_DEVICES to the first *gpus* entries if more GPUs are exposed."""
    raw = (env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if raw:
        parts = [x.strip() for x in raw.split(",") if x.strip()]
        if len(parts) > int(gpus):
            env["CUDA_VISIBLE_DEVICES"] = ",".join(parts[: int(gpus)])
    elif int(gpus) == 1:
        # Leave unset when Slurm hasn't set it unless multi-GPU auto-detection is a risk;
        # `geoarches` single-GPU parity runs on `--gres=gpu:1` where CUDA_VISIBLE_DEVICES has 1 entry.
        pass


def _dir_nc_digests(directory: str | Path) -> dict[str, str]:
    p = Path(directory)
    return {
        f.name: sha256_file(str(f))
        for f in sorted(p.iterdir())
        if f.is_file() and f.suffix.lower() in (".nc", ".nc4")
    }


def _run_subprocess_checked(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    log_file: Path,
    label: str,
) -> None:
    """Run one trainer arm subprocess; re-raise RuntimeError on deterministic-op errors so 2x2 fallback triggers."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        text = log_file.read_text(encoding="utf-8", errors="replace")
        tail = "\n".join(text.splitlines()[-40:])
        nondet = detect_nondeterministic_op(text)
        if nondet is not None:
            raise RuntimeError(f"Non-deterministic op {nondet!r} triggered (see {log_file}):\n{tail}")
        raise ExecutionError(f"{label} failed with exit code {proc.returncode} (see {log_file}):\n{tail}")


_GEOARCHES_NAMED_RECIPE_REASONS: dict[str, str] = {
    "module/module/num_training_steps": (
        "AIMIP multi-segment trainer sets num_training_steps=total_steps; on a 1-segment parity run "
        "this equals max_steps, which authors' aimip_archesweather[gen].yaml resolves natively via ${max_steps}."
    ),
    "dataloader/dataset/switch_recent_data_after_steps": (
        "AIMIP multi-segment trainer sets switch_recent_data_after_steps=total_steps; on a 1-segment parity run "
        "this equals max_steps, which authors' era5[pred]-aimip.yaml resolves natively via ${max_steps}."
    ),
    "dataloader/dataset/pred_path": (
        "archesweathergen sets dataloader.dataset.pred_path=null to compute 4-seed Mx4 deterministic predictions "
        "on the fly under 16-mixed (diffusion.py:185-189; permitted by archesweathergen-aimip.yaml:18) instead of "
        "reading precomputed predictions from era5pred-aimip.yaml:5."
    ),
}


def _build_geoarches_author_overrides(
    plan: dict[str, Any],
    *,
    data_dir: str,
    exp_dir: str,
    run_name: str,
    updates: int,
    init_ckpt_dir: str,
    seed_modelstore_dirs: list[str] | None,
) -> list[str]:
    """Build plain authors' `python -m geoarches.main_hydra` overrides using ONLY documented leaf user_keys
    (plus named `dataloader.dataset.pred_path=null` for AW-Gen); omits `num_training_steps` and
    `switch_recent_data_after_steps` so Hydra resolves `${max_steps}` natively."""
    extra = plan["backend_extra"]
    sch = plan["schedule"]
    res = plan["resources"]
    is_gen = extra["kind"] == "gen"
    experiment = str(extra.get("experiment") or ("aimip_archesweathergen" if is_gen else "aimip_archesweather"))
    overrides = [
        f"experiment={experiment}",
        f"exp_dir={exp_dir}",
        f"name={run_name}",
        f"seed={int(sch['seed'])}",
        "cluster=local",
        f"cluster.batch_size={int(sch['batch_size'])}",
        "cluster.cpus=0",
        f"cluster.gpus={int(res['gpus_per_node'])}",
        f"max_steps={int(updates)}",
        f"save_step_frequency={int(updates)}",
        f"dataloader.dataset.path={data_dir}",
        f"dataloader.dataset.forcings_path={extra['forcing_file']}",
        f"dataloader.dataset.forcings_stats_path={extra['forcing_stats_file']}",
        f"stats.module.norm_file={extra['norm_stats_file']}",
        "limit_val_batches=1",
        "log=False",
        f"+load_ckpt={init_ckpt_dir}",
    ]
    if is_gen:
        if extra.get("residual_stats_file"):
            overrides.append(
                f"module.compute_state_scaler_args.residual_stats_path={extra['residual_stats_file']}"
            )
        overrides.append("dataloader.dataset.pred_path=null")
        if seed_modelstore_dirs:
            overrides.append(f"module.module.load_deterministic_model=[{','.join(seed_modelstore_dirs)}]")
    return overrides


def _prepare_smoke_data_for_plan(plan: dict[str, Any]) -> None:
    """Write tier-1 smoke synthetic data using the plan's own backend (never calling fme writer for non-fme backends)."""
    from .train_exec import _backend_python, generate_synthetic_data

    state_dir = Path(plan["run_dir"]) / "train-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if plan.get("backend") == "fme":
        summary = generate_synthetic_data(plan)
        _write_json_atomic(state_dir / "smoke-data.json", summary)
        return

    run_dir = str(plan["run_dir"])
    py = _backend_python(plan)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [py, "-I", "-B", "-m", "aimip.train_exec", "--smoke-data", run_dir],
        cwd=run_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ExecutionError(
            f"{plan.get('model')}: backend synthetic data generation failed (rc={proc.returncode}): {detail}"
        )


def _ensure_git_on_path(out_path: Path, env: dict[str, str]) -> bool:
    """Ensure `git` resolves on *env['PATH']*; if absent on compute nodes, add an exit-128 stub (matches compare.sh).

    Returns True iff the `git-unavailable` stub was added so the caller records it in `environment_shims`.
    """
    if shutil.which("git", path=env.get("PATH")) is not None:
        return False
    stub_dir = out_path / ".parity-git-unavailable"
    stub_dir.mkdir(parents=True, exist_ok=True)
    stub = stub_dir / "git"
    if not stub.is_file():
        stub.write_text("#!/bin/sh\nexit 128\n", encoding="utf-8")
        os.chmod(stub, 0o700)
    old_path = env.get("PATH", "")
    env["PATH"] = f"{stub_dir}{os.pathsep}{old_path}" if old_path else str(stub_dir)
    return True


def _stage_author_geoarches_modelstore(
    ours_ms_root: Path,
    author_ms_root: Path,
    seed_names: list[str] | None,
) -> tuple[str, list[str] | None]:
    """Stage an independent modelstore for the authors' geoarches arm with verified identical seed & init contents."""
    author_ms_root.mkdir(parents=True, exist_ok=True)
    ours_init_ckpt = ours_ms_root / "init-ckpt" / "checkpoints" / "checkpoint.ckpt"
    if not ours_init_ckpt.is_file():
        raise ExecutionError(f"AIMIP arm staged init checkpoint not found: {ours_init_ckpt}")
    auth_init_dir = author_ms_root / "init-ckpt"
    auth_init_ckpt_dir = auth_init_dir / "checkpoints"
    auth_init_ckpt_dir.mkdir(parents=True, exist_ok=True)
    auth_init_ckpt = auth_init_ckpt_dir / "checkpoint.ckpt"
    if auth_init_ckpt.exists() or auth_init_ckpt.is_symlink():
        auth_init_ckpt.unlink()
    os.symlink(str(ours_init_ckpt.resolve()), str(auth_init_ckpt))
    if sha256_file(str(auth_init_ckpt)) != sha256_file(str(ours_init_ckpt)):
        raise ExecutionError("Authors' staged init checkpoint digest differs from AIMIP arm.")

    if not seed_names:
        return str(auth_init_dir), None

    auth_seed_dirs: list[str] = []
    for sname in seed_names:
        src_dir = ours_ms_root / sname
        src_cfg = src_dir / "config.yaml"
        src_ckpts = list((src_dir / "checkpoints").glob("*.ckpt")) if (src_dir / "checkpoints").is_dir() else []
        if not src_cfg.is_file() or not src_ckpts:
            raise ExecutionError(f"AIMIP arm staged seed directory incomplete: {src_dir}")
        dst_dir = author_ms_root / sname
        dst_ckpt_dir = dst_dir / "checkpoints"
        dst_ckpt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_cfg, dst_dir / "config.yaml")
        if sha256_file(str(dst_dir / "config.yaml")) != sha256_file(str(src_cfg)):
            raise ExecutionError(f"Seed config digest mismatch for {sname}.")
        for ck in src_ckpts:
            dst_ck = dst_ckpt_dir / ck.name
            if dst_ck.exists() or dst_ck.is_symlink():
                dst_ck.unlink()
            os.symlink(str(ck.resolve()), str(dst_ck))
            if sha256_file(str(dst_ck)) != sha256_file(str(ck)):
                raise ExecutionError(f"Seed checkpoint digest mismatch for {sname}/{ck.name}.")
        auth_seed_dirs.append(str(dst_dir))
    return str(auth_init_dir), auth_seed_dirs


def _build_geoarches_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None = None,
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Prepare shared synthetic data and return a live `(arm_runner, config_audit, meta)` for `archesweather[gen]`."""
    from .train_backends import geoarches
    from .train_exec import _backend_python
    from .train_plan import build_train_plan, write_train_run
    from .train_site import load_train_site

    site_path, site_doc = load_train_site(train_site)
    ours_base = out_path / "ours"
    base_plan = build_train_plan(
        model=model,
        run_dir=str(ours_base),
        site=site_doc,
        site_path=site_path,
        init_mode="checkpoint",
        epochs=1,
        segment_epochs=1,
        segments=1,
        batch_size=int(gpus),
        batches_per_epoch=int(updates),
        n_forward_steps=1,
        seed=int(seed),
        gpus=int(gpus),
        nodes=1,
        checkpoint_every_n_batches=int(updates),
        log_train_every_n_batches=1,
        num_data_workers=0,
        smoke=True,
    )
    write_train_run(base_plan)
    _prepare_smoke_data_for_plan(base_plan)

    extra = base_plan["backend_extra"]
    verified_geo_dir = geoarches._verify_geoarches_code_in_job(extra)
    geo_dir = str(Path(author_source).resolve()) if author_source else verified_geo_dir
    source_proof = _verify_pinned_commit_source_tree(model, Path(geo_dir), model_ref)
    exp_yaml = Path(geo_dir) / str(model_ref["config"]["path"])
    if not exp_yaml.is_file():
        raise ConfigError(f"{model}: pinned experiment config not found at {exp_yaml}", field="author_config")
    exp_sha = sha256_file(str(exp_yaml))
    pinned_sha = model_ref["config"].get("sha256")
    if not pinned_sha:
        raise ValidationError(f"{model}: pinned config.sha256 is null (fail closed).")
    if exp_sha != pinned_sha:
        raise ValidationError(
            f"{model}: experiment config SHA-256 mismatch at {exp_yaml}: got {exp_sha}, expected {pinned_sha}."
        )

    smoke_meta = json.loads((ours_base / "train-state" / "smoke-data.json").read_text(encoding="utf-8"))
    shared_era5_dir = str(smoke_meta["era5_dir"])
    initial_data_digests = _dir_nc_digests(shared_era5_dir)
    if not initial_data_digests:
        raise ExecutionError(f"{model}: synthetic ERA5 directory is empty: {shared_era5_dir}")

    venv_py = _backend_python(base_plan)
    is_gen = extra["kind"] == "gen"
    seed_names = [os.path.basename(s.rstrip("/")) for s in extra.get("seed_dirs", [])] if is_gen else None
    ours_ms_default = ours_base / "train" / "modelstore"
    author_ms_default = out_path / "author" / "modelstore"
    ours_init_ckpt_dir = str(ours_ms_default / "init-ckpt")
    author_init_ckpt_dir = str(author_ms_default / "init-ckpt")
    ours_seed_dirs_ms = [str(ours_ms_default / sname) for sname in seed_names] if seed_names else None
    author_seed_dirs_ms = [str(author_ms_default / sname) for sname in seed_names] if seed_names else None

    ours_ov = geoarches.build_hydra_overrides(
        base_plan,
        data_dir=shared_era5_dir,
        exp_dir=str(ours_base / "train" / "exp"),
        start_step=0,
        target_step=int(updates),
        total_steps=int(updates),
        init_ckpt_dir=ours_init_ckpt_dir,
        seed_modelstore_dirs=ours_seed_dirs_ms,
    )
    author_ov = _build_geoarches_author_overrides(
        base_plan,
        data_dir=shared_era5_dir,
        exp_dir=str(out_path / "author" / "exp"),
        run_name="author",
        updates=int(updates),
        init_ckpt_dir=author_init_ckpt_dir,
        seed_modelstore_dirs=author_seed_dirs_ms,
    )
    named_smoke_keys = [
        "module/module/num_training_steps",
        "dataloader/dataset/switch_recent_data_after_steps",
    ]
    if is_gen:
        named_smoke_keys.append("dataloader/dataset/pred_path")

    # Audit EVERY override key of BOTH arms against the authors' experiment defaults,
    # and separately diff aimip overrides vs authors' arm overrides.
    vs_defaults = audit_overrides_against_authors(
        {"aimip": _overrides_to_dict(ours_ov), "author": _overrides_to_dict(author_ov)},
        user_keys=model_ref["user_keys"],
        smoke_keys=named_smoke_keys,
        named_reasons=_GEOARCHES_NAMED_RECIPE_REASONS,
    )
    arm_diff = diff_configs(
        _overrides_to_dict(author_ov),
        _overrides_to_dict(ours_ov),
        user_keys=model_ref["user_keys"],
        smoke_keys=named_smoke_keys,
        named_reasons=_GEOARCHES_NAMED_RECIPE_REASONS,
    )
    combined_unexplained = list(vs_defaults["unexplained"]) + list(arm_diff["unexplained"])
    config_audit = {
        "diffs": vs_defaults["diffs"],
        "aimip_vs_author_diffs": arm_diff["diffs"],
        "named_differences": vs_defaults["named_differences"],
        "counts": {
            "u": vs_defaults["counts"]["u"],
            "s": vs_defaults["counts"]["s"],
            "x": len(combined_unexplained),
        },
        "unexplained": combined_unexplained,
    }

    state: dict[str, Any] = {
        "ours_ms_root": ours_ms_default,
    }

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path

        if arm_name == "aimip":
            if rep is None:
                arm_dir = ours_base
                arm_plan = base_plan
            else:
                arm_dir = prefix / "ours"
                arm_plan = build_train_plan(
                    model=model,
                    run_dir=str(arm_dir),
                    site=site_doc,
                    site_path=site_path,
                    init_mode="checkpoint",
                    epochs=1,
                    segment_epochs=1,
                    segments=1,
                    batch_size=int(gpus),
                    batches_per_epoch=int(updates),
                    n_forward_steps=1,
                    seed=int(seed),
                    gpus=int(gpus),
                    nodes=1,
                    checkpoint_every_n_batches=int(updates),
                    log_train_every_n_batches=1,
                    num_data_workers=0,
                    smoke=True,
                )
                write_train_run(arm_plan)
                (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ours_base / "train-state" / "smoke-data.json", arm_dir / "train-state" / "smoke-data.json")

            argv, ov_env = geoarches.trainer_argv(arm_plan, 1)
            run_env = {**det_env, **ov_env}
            _trim_cuda_visible_devices(run_env, gpus)
            _run_subprocess_checked(
                argv,
                cwd=str(arm_dir),
                env=run_env,
                log_file=arm_dir / "parity-aimip-console.log",
                label=f"{model} aimip arm",
            )
            geoarches._verify_geoarches_code_in_job(extra)
            if _dir_nc_digests(shared_era5_dir) != initial_data_digests:
                raise ExecutionError(f"{model}: shared synthetic ERA5 files changed during aimip arm.")

            ms_root = arm_dir / "train" / "modelstore"
            state["ours_ms_root"] = ms_root

            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            ckpt_path = geoarches._find_latest_lightning_ckpt(str(arm_dir / "train" / "exp"))
            if not ckpt_path:
                raise ExecutionError(f"{model}: aimip arm produced no Lightning checkpoint.")
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": init_doc.get("frozen") or {},
                "determinism_flags": init_doc.get("determinism_flags"),
                "losses": _parse_geoarches_aimip_losses(arm_dir / "train" / "out.log", updates),
                "ckpt_path": ckpt_path,
                "python": venv_py,
            }

        # Authors' arm: plain `python -B -P -m geoarches.main_hydra` with its own staged modelstore (identical contents).
        author_root = prefix / "author"
        author_root.mkdir(parents=True, exist_ok=True)
        ours_ms_root = Path(state["ours_ms_root"])
        auth_init_dir, auth_seed_dirs = _stage_author_geoarches_modelstore(
            ours_ms_root,
            author_root / "modelstore",
            seed_names,
        )
        overrides = _build_geoarches_author_overrides(
            base_plan,
            data_dir=shared_era5_dir,
            exp_dir=str(author_root / "exp"),
            run_name="author",
            updates=int(updates),
            init_ckpt_dir=auth_init_dir,
            seed_modelstore_dirs=auth_seed_dirs,
        )
        author_env = geoarches._build_hydra_child_env(det_env, geoarches_code_dir=geo_dir)
        # Keep parity sitecustomize directory FIRST on PYTHONPATH ahead of geoarches_code_dir.
        sc_dir = str((out_path / ".parity-det").resolve())
        author_env["PYTHONPATH"] = f"{sc_dir}{os.pathsep}{geo_dir}"
        author_env["PYTHONNOUSERSITE"] = "1"
        author_env["AIMIP_PARITY_GEOARCHES_LOG"] = str(author_root / "parity-losses.jsonl")
        author_env["AIMIP_PARITY_GEOARCHES_INIT"] = str(author_root / "initial.json")
        if is_gen:
            author_env["AIMIP_PARITY_GEOARCHES_TD_COMPAT"] = "1"
        _trim_cuda_visible_devices(author_env, gpus)

        cmd = [venv_py, "-B", "-P", "-m", "geoarches.main_hydra", *overrides]
        _run_subprocess_checked(
            cmd,
            cwd=str(author_root),
            env=author_env,
            log_file=author_root / "parity-author-console.log",
            label=f"{model} authors' main_hydra arm",
        )
        geoarches._verify_geoarches_code_in_job(extra)
        if _dir_nc_digests(shared_era5_dir) != initial_data_digests:
            raise ExecutionError(f"{model}: shared synthetic ERA5 files changed during authors' arm.")

        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        ckpt_path = geoarches._find_latest_lightning_ckpt(str(author_root / "exp"))
        if not ckpt_path:
            raise ExecutionError(f"{model}: authors' main_hydra arm produced no Lightning checkpoint.")
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": init_doc.get("frozen") or {},
            "determinism_flags": init_doc.get("determinism_flags"),
            "losses": _parse_geoarches_author_losses(author_root / "parity-losses.jsonl", updates),
            "ckpt_path": ckpt_path,
            "python": venv_py,
        }

    meta = {
        "author_source": geo_dir,
        "author_source_verification": source_proof,
        "author_config": str(exp_yaml),
        "verified_author_config_sha256": exp_sha,
        "shared_era5_dir": shared_era5_dir,
        "shared_data_sha256": initial_data_digests,
        "tensordict_compat": is_gen,
    }
    return _live_runner, config_audit, meta


# ----------------------------------------------------------------------------- live ArchesClimate-SSP parity runner

_ARCHES_NAMED_RECIPE_REASONS: dict[str, str] = {
    "compile": (
        "configs/config.yaml:41 disables torch.compile (compile=False) for quick interactive smoke/parity "
        "runs; applied identically to both arms."
    ),
    "warmstart_strict": (
        "Warm-starts weights-only from the strictly verified published inference checkpoint "
        "(main_hydra.py:273-280, global_step=0); applied identically to both arms."
    ),
    "module/module/num_training_steps": (
        "AIMIP multi-segment trainer sets num_training_steps=total_steps; on a 1-segment parity run "
        "both arms leave Hydra's native ${max_steps} interpolation untouched."
    ),
}


def _dir_memmap_digests(directory: str | Path) -> dict[str, str]:
    """Hash every regular file inside synthetic TensorDict memmap directories under *directory*."""
    root = Path(directory)
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for entry in sorted(root.iterdir()):
        if not entry.name.endswith(".memmap"):
            continue
        target = entry.resolve()
        if not target.is_dir():
            continue
        for walk_root, _dirs, files in os.walk(target):
            for fname in sorted(files):
                fpath = Path(walk_root) / fname
                if fpath.is_file():
                    rel = f"{entry.name}/{fpath.relative_to(target).as_posix()}"
                    out[rel] = sha256_file(str(fpath))
    return out


def _build_arches_author_overrides(
    plan: dict[str, Any],
    *,
    memmap_dir: str,
    exp_dir: str,
    run_name: str,
    updates: int,
    warmstart_ckpt: str,
) -> list[str]:
    """Build plain authors' `python main_hydra.py` overrides using ONLY documented leaf user_keys
    plus explicitly audited `(s)` smoke/warmstart keys (`compile=False`, `warmstart_strict=False`)."""
    extra = plan["backend_extra"]
    sch = plan["schedule"]
    res = plan["resources"]
    module_name = str(extra.get("module_config") or "archesclimate-ssp-deterministic")
    cluster_name = str(extra.get("cluster_config") or "external")
    cpus = max(1, int(sch.get("num_data_workers") or 0))
    return [
        f"module={module_name}",
        f"cluster={cluster_name}",
        f"cluster.data_root={extra['data_root']}",
        f"exp_dir={exp_dir}",
        f"model_dir={exp_dir}",
        f"name={run_name}",
        f"module.module.name={run_name}",
        f"seed={int(sch['seed'])}",
        f"cluster.batch_size={int(sch['batch_size'])}",
        f"cluster.cpus={cpus}",
        f"cluster.gpus={int(res['gpus_per_node'])}",
        f"+cluster.launcher.nodes={int(res['nodes'])}",
        f"max_steps={int(updates)}",
        f"dataloader.dataset.path={memmap_dir}",
        f"dataloader.dataset.forcings_path={extra['reference_dir'].rstrip('/')}/",
        "limit_val_batches=0",
        "log=False",
        "compile=False",
        f"warmstart_ckpt_path={warmstart_ckpt}",
        "warmstart_strict=False",
    ]


def _stage_author_arches_code(src_dir: str, stats_file: str, stage_parent: Path) -> tuple[Path, Path]:
    """Stage a private copy of ArchesClimate-SSP with `cmip_stats_new_ozone.pt` symlinked in (never mutating src)."""
    code_root = stage_parent / "code"
    dst = code_root / "ArchesClimate"
    if dst.exists():
        shutil.rmtree(dst)
    code_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src_dir,
        dst,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", "*.ipynb", "logs", "__pycache__"),
    )
    stats_dir = dst / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats_link = stats_dir / "cmip_stats_new_ozone.pt"
    if stats_link.exists() or stats_link.is_symlink():
        stats_link.unlink()
    os.symlink(os.path.realpath(stats_file), str(stats_link))
    return code_root, dst


def _build_arches_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None = None,
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Prepare shared synthetic memmaps and return a live `(arm_runner, config_audit, meta)` for `archesclimate-ssp`."""
    from .train_backends import arches
    from .train_exec import _backend_python
    from .train_plan import build_train_plan, write_train_run
    from .train_site import load_train_site

    site_path, site_doc = load_train_site(train_site)
    ours_base = out_path / "ours"
    base_plan = build_train_plan(
        model=model,
        run_dir=str(ours_base),
        site=site_doc,
        site_path=site_path,
        init_mode="checkpoint",
        epochs=1,
        segment_epochs=1,
        segments=1,
        batch_size=int(gpus),
        batches_per_epoch=int(updates),
        n_forward_steps=1,
        seed=int(seed),
        gpus=int(gpus),
        nodes=1,
        checkpoint_every_n_batches=int(updates),
        log_train_every_n_batches=1,
        num_data_workers=1,
        smoke=True,
    )
    write_train_run(base_plan)
    _prepare_smoke_data_for_plan(base_plan)

    extra = base_plan["backend_extra"]
    verified_code_dir = arches._verify_arches_code_in_job(extra)
    arches_author_dir = str(Path(author_source).resolve()) if author_source else verified_code_dir
    if not Path(arches_author_dir).is_dir():
        raise ConfigError(f"{model}: author source directory not found: {arches_author_dir}", field="author_source")
    source_proof = _verify_pinned_commit_source_tree(model, Path(arches_author_dir), model_ref)
    mod_yaml = Path(arches_author_dir) / str(model_ref["config"]["path"])
    if not mod_yaml.is_file():
        raise ConfigError(f"{model}: pinned module config not found at {mod_yaml}", field="author_config")
    mod_sha = sha256_file(str(mod_yaml))
    pinned_sha = model_ref["config"].get("sha256")
    if not pinned_sha:
        raise ValidationError(f"{model}: pinned config.sha256 is null (fail closed).")
    if mod_sha != pinned_sha:
        raise ValidationError(
            f"{model}: module config SHA-256 mismatch at {mod_yaml}: got {mod_sha}, expected {pinned_sha}."
        )

    smoke_meta = json.loads((ours_base / "train-state" / "smoke-data.json").read_text(encoding="utf-8"))
    shared_memmap_dir = str(smoke_meta["memmap_dir"])
    initial_data_digests = _dir_memmap_digests(shared_memmap_dir)
    if not initial_data_digests:
        raise ExecutionError(f"{model}: synthetic memmap directory is empty: {shared_memmap_dir}")

    venv_py = _backend_python(base_plan)
    ours_warmstart_default = str(ours_base / "train" / "warmstart" / "warmstart.ckpt")
    author_warmstart_default = str(out_path / "author" / "warmstart.ckpt")

    ours_ov = arches.build_hydra_overrides(
        base_plan,
        memmap_dir=shared_memmap_dir,
        exp_dir=str(ours_base / "train" / "exp"),
        start_step=0,
        target_step=int(updates),
        total_steps=int(updates),
        warmstart_ckpt=ours_warmstart_default,
    )
    author_ov = _build_arches_author_overrides(
        base_plan,
        memmap_dir=shared_memmap_dir,
        exp_dir=str(out_path / "author" / "exp"),
        run_name="author",
        updates=int(updates),
        warmstart_ckpt=author_warmstart_default,
    )
    named_smoke_keys = [
        "compile",
        "warmstart_strict",
        "module/module/num_training_steps",
    ]
    vs_defaults = audit_overrides_against_authors(
        {"aimip": _overrides_to_dict(ours_ov), "author": _overrides_to_dict(author_ov)},
        user_keys=model_ref["user_keys"],
        smoke_keys=named_smoke_keys,
        named_reasons=_ARCHES_NAMED_RECIPE_REASONS,
    )
    arm_diff = diff_configs(
        _overrides_to_dict(author_ov),
        _overrides_to_dict(ours_ov),
        user_keys=model_ref["user_keys"],
        smoke_keys=named_smoke_keys,
        named_reasons=_ARCHES_NAMED_RECIPE_REASONS,
    )
    combined_unexplained = list(vs_defaults["unexplained"]) + list(arm_diff["unexplained"])
    config_audit = {
        "diffs": vs_defaults["diffs"],
        "aimip_vs_author_diffs": arm_diff["diffs"],
        "named_differences": vs_defaults["named_differences"],
        "counts": {
            "u": vs_defaults["counts"]["u"],
            "s": vs_defaults["counts"]["s"],
            "x": len(combined_unexplained),
        },
        "unexplained": combined_unexplained,
    }

    state: dict[str, Any] = {
        "ours_warmstart_ckpt": ours_warmstart_default,
    }

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path

        if arm_name == "aimip":
            if rep is None:
                arm_dir = ours_base
                arm_plan = base_plan
            else:
                arm_dir = prefix / "ours"
                arm_plan = build_train_plan(
                    model=model,
                    run_dir=str(arm_dir),
                    site=site_doc,
                    site_path=site_path,
                    init_mode="checkpoint",
                    epochs=1,
                    segment_epochs=1,
                    segments=1,
                    batch_size=int(gpus),
                    batches_per_epoch=int(updates),
                    n_forward_steps=1,
                    seed=int(seed),
                    gpus=int(gpus),
                    nodes=1,
                    checkpoint_every_n_batches=int(updates),
                    log_train_every_n_batches=1,
                    num_data_workers=1,
                    smoke=True,
                )
                write_train_run(arm_plan)
                (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ours_base / "train-state" / "smoke-data.json", arm_dir / "train-state" / "smoke-data.json")

            argv, ov_env = arches.trainer_argv(arm_plan, 1)
            run_env = {**det_env, **ov_env}
            _trim_cuda_visible_devices(run_env, gpus)
            _run_subprocess_checked(
                argv,
                cwd=str(arm_dir),
                env=run_env,
                log_file=arm_dir / "parity-aimip-console.log",
                label=f"{model} aimip arm",
            )
            arches._verify_arches_code_in_job(extra)
            if _dir_memmap_digests(shared_memmap_dir) != initial_data_digests:
                raise ExecutionError(f"{model}: shared synthetic memmaps changed during aimip arm.")

            ws_ckpt = arm_dir / "train" / "warmstart" / "warmstart.ckpt"
            if not ws_ckpt.is_file():
                raise ExecutionError(f"{model}: aimip arm staged warmstart checkpoint missing: {ws_ckpt}")
            state["ours_warmstart_ckpt"] = str(ws_ckpt)

            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            ckpt_path = arches._find_latest_lightning_ckpt(str(arm_dir / "train" / "exp"))
            if not ckpt_path:
                raise ExecutionError(f"{model}: aimip arm produced no Lightning checkpoint.")
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": init_doc.get("frozen") or {},
                "determinism_flags": init_doc.get("determinism_flags"),
                "losses": _parse_geoarches_aimip_losses(arm_dir / "train" / "out.log", updates),
                "ckpt_path": ckpt_path,
                "python": venv_py,
            }

        # Authors' arm: plain `python -B -P <staged>/main_hydra.py` with identical verified warmstart.ckpt.
        author_root = prefix / "author"
        author_root.mkdir(parents=True, exist_ok=True)
        ours_ws = Path(state["ours_warmstart_ckpt"])
        if not ours_ws.is_file():
            raise ExecutionError(f"{model}: AIMIP arm staged warmstart checkpoint missing: {ours_ws}")
        author_ws = author_root / "warmstart.ckpt"
        if author_ws.exists() or author_ws.is_symlink():
            author_ws.unlink()
        os.symlink(str(ours_ws.resolve()), str(author_ws))
        if sha256_file(str(author_ws)) != sha256_file(str(ours_ws)):
            raise ExecutionError(f"{model}: authors' staged warmstart checkpoint digest differs from AIMIP arm.")

        author_code_root, author_dst = _stage_author_arches_code(
            arches_author_dir,
            str(extra["stats_file"]),
            author_root,
        )
        author_exp = author_root / "exp"
        overrides = _build_arches_author_overrides(
            base_plan,
            memmap_dir=shared_memmap_dir,
            exp_dir=str(author_exp),
            run_name="author",
            updates=int(updates),
            warmstart_ckpt=str(author_ws),
        )
        author_env = arches._build_hydra_child_env(det_env)
        sc_dir = str((out_path / ".parity-det").resolve())
        author_env["PYTHONPATH"] = f"{sc_dir}{os.pathsep}{author_code_root}{os.pathsep}{author_dst}"
        author_env["PYTHONNOUSERSITE"] = "1"
        author_env["AIMIP_PARITY_ARCHES_LOG"] = str(author_root / "parity-losses.jsonl")
        author_env["AIMIP_PARITY_ARCHES_INIT"] = str(author_root / "initial.json")
        author_env["AIMIP_PARITY_ARCHES_EXP_DIR"] = str(author_exp)
        author_env["AIMIP_PARITY_ARCHES_GPUS"] = str(int(gpus))
        _trim_cuda_visible_devices(author_env, gpus)

        cmd = [venv_py, "-B", "-P", str(author_dst / "main_hydra.py"), *overrides]
        _run_subprocess_checked(
            cmd,
            cwd=str(author_root),
            env=author_env,
            log_file=author_root / "parity-author-console.log",
            label=f"{model} authors' main_hydra arm",
        )
        arches._verify_arches_code_in_job(extra)
        if _dir_memmap_digests(shared_memmap_dir) != initial_data_digests:
            raise ExecutionError(f"{model}: shared synthetic memmaps changed during authors' arm.")

        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        ckpt_path = arches._find_latest_lightning_ckpt(str(author_exp))
        if not ckpt_path:
            raise ExecutionError(f"{model}: authors' main_hydra arm produced no Lightning checkpoint.")
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": init_doc.get("frozen") or {},
            "determinism_flags": init_doc.get("determinism_flags"),
            "losses": _parse_geoarches_author_losses(author_root / "parity-losses.jsonl", updates),
            "ckpt_path": ckpt_path,
            "python": venv_py,
        }

    meta = {
        "author_source": arches_author_dir,
        "author_source_verification": source_proof,
        "author_config": str(mod_yaml),
        "verified_author_config_sha256": mod_sha,
        "shared_memmap_dir": shared_memmap_dir,
        "shared_data_sha256": initial_data_digests,
    }
    return _live_runner, config_audit, meta


# ----------------------------------------------------------------------------- live Spherical DYffusion parity runner

_SDYFF_NAMED_RECIPE_REASONS: dict[str, str] = {
    "callbacks": (
        "src/configs/main_config.yaml:14 and config_utils.py:629-630 require callbacks=default when logger=none "
        "(offline, no W&B); applied identically to both arms."
    ),
    "module/optimizer/name": (
        "src/configs/experiment/fv3gfs.yaml:19 documents module.optimizer.name=adamw when apex.optimizers.FusedAdam "
        "is not installed (venv-sdyff ships only the apex.normalization.FusedLayerNorm shim); applied identically to both arms."
    ),
    "diffusion/hack_for_imprecise_interpolation": (
        "src/configs/inference/ckpts_from_huggingface_10years.yaml:29 and src/diffusion/dyffusion.py:41-42,655 "
        "require hack_for_imprecise_interpolation=True for the released HuggingFace interpolator checkpoint; "
        "applied identically to both arms."
    ),
    "datamodule/forcing_names": (
        "released checkpoints use forcing [DSWRFtoa] (forecaster datamodule_hyper_parameters; "
        "interpolator_sfno_paper_v0_hydra_config.yaml:75); repo fv3gfs_prescriptive_only.yaml:22 lists [DSWRFtoa, HGTsfc] "
        "and fails in p_losses with the released interpolator (sdyff.RELEASED_LAYOUT_OVERRIDES); applied identically to both arms."
    ),
    "datamodule/in_names": (
        "released checkpoints take HGTsfc as the first input channel (35 inputs; forecaster datamodule_hyper_parameters, "
        "interpolator_sfno_paper_v0_hydra_config.yaml:77); repo fv3gfs_prescriptive_only.yaml:25 has 34; "
        "verified against the checkpoint in the job; applied identically to both arms."
    ),
    "datamodule/out_names": (
        "explicit 34-name list of the released forecaster (datamodule_hyper_parameters) instead of the repo "
        "interpolation out_names: ${datamodule.in_names} (fv3gfs_prescriptive_only.yaml:60); applied identically to both arms."
    ),
    "model/dropout_mlp": (
        "released forecaster model_config dropout_mlp=0.02 (its MLP weights sit at fwd.0 and fwd.3); "
        "configs/model/sfno.yaml:19 defaults to 0.0, whose MLP cannot hold the released weights; "
        "checked against the checkpoint in the job; applied identically to both arms."
    ),
    "datamodule/prediction_horizon": (
        "Smoke/parity sets datamodule.prediction_horizon=null so FV3GFSEnsembleDataModule.setup('fit') uses "
        "horizon=6 (fv3gfs_ensemble.py:207) instead of requiring 505 timesteps on short synthetic NetCDFs; "
        "applied identically to both arms."
    ),
    "datamodule/prediction_horizon_long": (
        "Smoke/parity sets datamodule.prediction_horizon_long=null so FV3GFSEnsembleDataModule.setup('fit') skips "
        "opening the 1464-step validation loader (fv3gfs_ensemble.py:167) on short synthetic NetCDFs; "
        "applied identically to both arms."
    ),
}


def _dir_nc_tree_digests(directory: str | Path) -> dict[str, str]:
    """Hash every NetCDF file recursively under *directory*."""
    root = Path(directory)
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for walk_root, _dirs, files in os.walk(root):
        for fname in sorted(files):
            if not fname.lower().endswith((".nc", ".nc4")):
                continue
            fpath = Path(walk_root) / fname
            if fpath.is_file():
                out[fpath.relative_to(root).as_posix()] = sha256_file(str(fpath))
    return out


def _build_sdyff_author_overrides(
    plan: dict[str, Any],
    *,
    data_dir: str,
    exp_dir: str,
    run_name: str,
    updates: int,
) -> list[str]:
    """Build plain authors' `python run.py experiment=fv3gfs_dyffusion` overrides using ONLY documented leaf
    user_keys plus explicitly audited `(s)` offline/smoke/interpolator overrides."""
    from .train_backends.sdyff import RELEASED_LAYOUT_OVERRIDES

    extra = plan["backend_extra"]
    sch = plan["schedule"]
    res = plan["resources"]
    experiment = str(extra.get("experiment") or "fv3gfs_dyffusion")
    stats_dir = str(extra.get("stats_dir") or os.path.join(extra["code_dir"], "data_statistics"))
    ipol_run_id = str(extra.get("interpolator_run_id") or "local-interpolator")
    batch_size = int(sch["batch_size"])
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    log_dir = os.path.join(exp_dir, "logs")
    return [
        f"experiment={experiment}",
        f"work_dir={exp_dir}",
        f"ckpt_dir={ckpt_dir}",
        f"log_dir={log_dir}",
        f"name={run_name}",
        f"seed={int(sch['seed'])}",
        f"datamodule.data_dir={data_dir}",
        f"datamodule.data_dir_stats={stats_dir}",
        f"datamodule.batch_size={batch_size}",
        f"datamodule.eval_batch_size={batch_size}",
        "datamodule.num_workers=1",  # authors' persistent_workers: True needs a worker (see sdyff.py)
        f"trainer.devices={int(res['gpus_per_node'])}",
        f"trainer.num_nodes={int(res['nodes'])}",
        f"+trainer.max_steps={int(updates)}",
        f"diffusion.interpolator_run_id={ipol_run_id}",
        f"diffusion.interpolator_local_checkpoint_path={extra['interpolator_ckpt']}",
        f"+diffusion.interpolator_local_config_path={extra['interpolator_cfg']}",
        "logger=none",
        "print_config=False",
        "callbacks=default",
        "module.optimizer.name=adamw",
        "+diffusion.hack_for_imprecise_interpolation=True",
        *RELEASED_LAYOUT_OVERRIDES,
        "+trainer.limit_val_batches=0",
        "trainer.num_sanity_val_steps=0",
        "datamodule.prediction_horizon=null",
        "datamodule.prediction_horizon_long=null",
    ]


def _build_sdyff_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None = None,
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Prepare shared synthetic FV3GFS NetCDFs and return a live `(arm_runner, config_audit, meta)` for `spherical-dyffusion`."""
    from .train_backends import sdyff
    from .train_exec import _backend_python
    from .train_plan import build_train_plan, write_train_run
    from .train_site import load_train_site

    site_path, site_doc = load_train_site(train_site)
    ours_base = out_path / "ours"
    base_plan = build_train_plan(
        model=model,
        run_dir=str(ours_base),
        site=site_doc,
        site_path=site_path,
        init_mode="scratch",
        epochs=1,
        segment_epochs=1,
        segments=1,
        batch_size=int(gpus),
        batches_per_epoch=int(updates),
        n_forward_steps=6,
        seed=int(seed),
        gpus=int(gpus),
        nodes=1,
        checkpoint_every_n_batches=int(updates),
        log_train_every_n_batches=1,
        num_data_workers=0,
        smoke=True,
    )
    write_train_run(base_plan)
    _prepare_smoke_data_for_plan(base_plan)

    extra = base_plan["backend_extra"]
    verified_code_dir = sdyff._verify_sdyff_code_in_job(extra)
    sdyff_author_dir = str(Path(author_source).resolve()) if author_source else verified_code_dir
    if not Path(sdyff_author_dir).is_dir():
        raise ConfigError(f"{model}: author source directory not found: {sdyff_author_dir}", field="author_source")
    source_proof = _verify_pinned_commit_source_tree(model, Path(sdyff_author_dir), model_ref)
    exp_yaml = Path(sdyff_author_dir) / str(model_ref["config"]["path"])
    if not exp_yaml.is_file():
        raise ConfigError(f"{model}: pinned experiment config not found at {exp_yaml}", field="author_config")
    exp_sha = sha256_file(str(exp_yaml))
    pinned_sha = model_ref["config"].get("sha256")
    if not pinned_sha:
        raise ValidationError(f"{model}: pinned config.sha256 is null (fail closed).")
    if exp_sha != pinned_sha:
        raise ValidationError(
            f"{model}: experiment config SHA-256 mismatch at {exp_yaml}: got {exp_sha}, expected {pinned_sha}."
        )

    smoke_meta = json.loads((ours_base / "train-state" / "smoke-data.json").read_text(encoding="utf-8"))
    shared_data_dir = str(smoke_meta["data_dir"])
    initial_data_digests = _dir_nc_tree_digests(shared_data_dir)
    if not initial_data_digests:
        raise ExecutionError(f"{model}: synthetic FV3GFS directory has no NetCDF files: {shared_data_dir}")

    staged_receipt = sdyff.stage_sdyff_config_tree(
        str(Path(sdyff_author_dir) / "src" / "configs"),
        str(out_path / "staged-configs"),
    )
    pinned_patches = model_ref.get("staged_config_patches")
    if isinstance(pinned_patches, list):
        pinned_by_file = {
            str(p.get("file") or ""): str(p.get("original_sha256") or "")
            for p in pinned_patches
            if isinstance(p, dict)
        }
    else:
        pinned_patch = (
            model_ref.get("staged_config_patch")
            if isinstance(model_ref.get("staged_config_patch"), dict)
            else None
        )
        pinned_by_file = (
            {str(pinned_patch.get("file") or ""): str(pinned_patch.get("original_sha256") or "")}
            if pinned_patch
            else {}
        )
    staged_diff_rows: list[dict[str, Any]] = []
    for patch in staged_receipt["patches"]:
        pfile = str(patch["file"])
        expected_orig = pinned_by_file.get(pfile)
        if expected_orig and patch["original_sha256"] != expected_orig:
            raise ValidationError(
                f"{model}: pinned {pfile} SHA-256 mismatch: got {patch['original_sha256']}, "
                f"expected {expected_orig}."
            )
        rel_key = pfile.removeprefix("src/configs/") + "/defaults"
        staged_diff_rows.append(
            {
                "key": rel_key,
                "author": f"sha256:{patch['original_sha256']}",
                "aimip": f"sha256:{patch['patched_sha256']}",
                "classification": "s",
                "reason": patch["cause"],
            }
        )

    venv_py = _backend_python(base_plan)
    ours_ov = sdyff.build_hydra_overrides(
        base_plan,
        data_dir=shared_data_dir,
        exp_dir=str(ours_base / "train" / "exp"),
        target_step=int(updates),
    )
    author_ov = _build_sdyff_author_overrides(
        base_plan,
        data_dir=shared_data_dir,
        exp_dir=str(out_path / "author" / "exp"),
        run_name="author",
        updates=int(updates),
    )
    named_smoke_keys = list(_SDYFF_NAMED_RECIPE_REASONS.keys())
    vs_defaults = audit_overrides_against_authors(
        {"aimip": _overrides_to_dict(ours_ov), "author": _overrides_to_dict(author_ov)},
        user_keys=model_ref["user_keys"],
        smoke_keys=named_smoke_keys,
        named_reasons=_SDYFF_NAMED_RECIPE_REASONS,
    )
    arm_diff = diff_configs(
        _overrides_to_dict(author_ov),
        _overrides_to_dict(ours_ov),
        user_keys=model_ref["user_keys"],
        smoke_keys=named_smoke_keys,
        named_reasons=_SDYFF_NAMED_RECIPE_REASONS,
    )
    combined_unexplained = list(vs_defaults["unexplained"]) + list(arm_diff["unexplained"])
    config_audit = {
        "diffs": [*vs_defaults["diffs"], *staged_diff_rows],
        "aimip_vs_author_diffs": arm_diff["diffs"],
        "named_differences": [*vs_defaults["named_differences"], *staged_diff_rows],
        "counts": {
            "u": vs_defaults["counts"]["u"],
            "s": vs_defaults["counts"]["s"] + len(staged_diff_rows),
            "x": len(combined_unexplained),
        },
        "unexplained": combined_unexplained,
    }

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path

        if arm_name == "aimip":
            if rep is None:
                arm_dir = ours_base
                arm_plan = base_plan
            else:
                arm_dir = prefix / "ours"
                arm_plan = build_train_plan(
                    model=model,
                    run_dir=str(arm_dir),
                    site=site_doc,
                    site_path=site_path,
                    init_mode="scratch",
                    epochs=1,
                    segment_epochs=1,
                    segments=1,
                    batch_size=int(gpus),
                    batches_per_epoch=int(updates),
                    n_forward_steps=6,
                    seed=int(seed),
                    gpus=int(gpus),
                    nodes=1,
                    checkpoint_every_n_batches=int(updates),
                    log_train_every_n_batches=1,
                    num_data_workers=0,
                    smoke=True,
                )
                write_train_run(arm_plan)
                (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ours_base / "train-state" / "smoke-data.json", arm_dir / "train-state" / "smoke-data.json")

            argv, ov_env = sdyff.trainer_argv(arm_plan, 1)
            run_env = {**det_env, **ov_env}
            run_env["AIMIP_SDYFF_STAGED_CONFIG_DIR"] = staged_receipt["staged_configs_dir"]
            run_env["CONFIG_PATH"] = staged_receipt["staged_main_config"]
            _trim_cuda_visible_devices(run_env, gpus)
            _run_subprocess_checked(
                argv,
                cwd=str(arm_dir),
                env=run_env,
                log_file=arm_dir / "parity-aimip-console.log",
                label=f"{model} aimip arm",
            )
            sdyff._verify_sdyff_code_in_job(extra)
            for _p in staged_receipt["patches"]:
                _rel_p = str(_p["file"]).removeprefix("src/configs/")
                _staged_fp = str(Path(staged_receipt["staged_configs_dir"]) / _rel_p)
                if sha256_file(_staged_fp) != _p["patched_sha256"]:
                    raise ExecutionError(f"{model}: staged {_rel_p} changed during aimip arm.")
            if _dir_nc_tree_digests(shared_data_dir) != initial_data_digests:
                raise ExecutionError(f"{model}: shared synthetic FV3GFS files changed during aimip arm.")

            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            ckpt_path = sdyff._find_latest_lightning_ckpt(str(arm_dir / "train" / "exp"))
            if not ckpt_path:
                raise ExecutionError(f"{model}: aimip arm produced no Lightning checkpoint.")
            # The authors' DYffusion keeps the released interpolator out of its Lightning checkpoints (state_dict holds
            # model.model.* and model_ema.* only) and reloads it from the released file on every start, so the frozen
            # interpolator is compared across arms at step 0 (author branch below), not in the final checkpoints.
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": {},
                "determinism_flags": init_doc.get("determinism_flags"),
                "losses": _parse_geoarches_aimip_losses(arm_dir / "train" / "out.log", updates),
                "ckpt_path": ckpt_path,
                "python": venv_py,
            }

        # Authors' arm: plain `python -B -s <sdyff>/run.py experiment=fv3gfs_dyffusion ...` on the SAME staged config tree.
        author_root = prefix / "author"
        author_root.mkdir(parents=True, exist_ok=True)
        author_exp = author_root / "exp"
        overrides = _build_sdyff_author_overrides(
            base_plan,
            data_dir=shared_data_dir,
            exp_dir=str(author_exp),
            run_name="author",
            updates=int(updates),
        )
        author_env = sdyff._build_hydra_child_env(det_env, sdyff_code_dir=sdyff_author_dir)
        sc_dir = str((out_path / ".parity-det").resolve())
        author_env["PYTHONPATH"] = f"{sc_dir}{os.pathsep}{sdyff_author_dir}"
        author_env["PYTHONNOUSERSITE"] = "1"
        author_env["PYTHONSAFEPATH"] = "1"
        author_env["CONFIG_PATH"] = staged_receipt["staged_main_config"]
        author_env["AIMIP_PARITY_SDYFF_LOG"] = str(author_root / "parity-losses.jsonl")
        author_env["AIMIP_PARITY_SDYFF_INIT"] = str(author_root / "initial.json")
        author_env["AIMIP_PARITY_SDYFF_CKPT_DIR"] = str(author_exp / "checkpoints")
        author_env["AIMIP_PARITY_SDYFF_CODE_DIR"] = sdyff_author_dir
        author_env["AIMIP_PARITY_SDYFF_IPOL_CKPT"] = str(extra["interpolator_ckpt"])
        author_env["AIMIP_PARITY_SDYFF_IPOL_CFG"] = str(extra["interpolator_cfg"])
        _trim_cuda_visible_devices(author_env, gpus)

        cmd = [venv_py, "-B", "-s", str(Path(sdyff_author_dir) / "run.py"), *overrides]
        _run_subprocess_checked(
            cmd,
            cwd=str(author_root),
            env=author_env,
            log_file=author_root / "parity-author-console.log",
            label=f"{model} authors' run.py arm",
        )
        sdyff._verify_sdyff_code_in_job(extra)
        for _p in staged_receipt["patches"]:
            _rel_p = str(_p["file"]).removeprefix("src/configs/")
            _staged_fp = str(Path(staged_receipt["staged_configs_dir"]) / _rel_p)
            if sha256_file(_staged_fp) != _p["patched_sha256"]:
                raise ExecutionError(f"{model}: staged {_rel_p} changed during authors' arm.")
        if _dir_nc_tree_digests(shared_data_dir) != initial_data_digests:
            raise ExecutionError(f"{model}: shared synthetic FV3GFS files changed during authors' arm.")

        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        ours_init = json.loads((ours_base / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
        if not init_doc.get("frozen") or (init_doc.get("frozen") or {}) != (ours_init.get("frozen") or {}):
            raise ExecutionError(f"{model}: frozen interpolator digests differ between arms at step 0 (or are missing).")
        ckpt_path = sdyff._find_latest_lightning_ckpt(str(author_exp))
        if not ckpt_path:
            raise ExecutionError(f"{model}: authors' run.py arm produced no Lightning checkpoint.")
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": {},
            "determinism_flags": init_doc.get("determinism_flags"),
            "losses": _parse_geoarches_author_losses(author_root / "parity-losses.jsonl", updates),
            "ckpt_path": ckpt_path,
            "python": venv_py,
        }

    meta = {
        "author_source": sdyff_author_dir,
        "author_source_verification": source_proof,
        "author_config": str(exp_yaml),
        "verified_author_config_sha256": exp_sha,
        "shared_data_dir": shared_data_dir,
        "shared_data_sha256": initial_data_digests,
        "staged_config_patch": {
            "cause": staged_receipt["cause"],
            "file": staged_receipt["file"],
            "first_default_source": staged_receipt["first_default_source"],
            "original_sha256": staged_receipt["original_sha256"],
            "patched_sha256": staged_receipt["patched_sha256"],
            "patches": staged_receipt["patches"],
        },
        "provenance": staged_receipt["provenance"],
        "pin_label": staged_receipt["pin_label"],
        "environment_shims": [
            "both arms: apex.normalization.FusedLayerNorm -> torch.nn.LayerNorm shim installed on ImportError "
            "(NVIDIA apex is absent in the native/container venv)",
            "both arms: datamodule.num_workers >= 1 (1 in parity) because authors' _base_data_config.yaml:17 "
            "sets persistent_workers=True before AbstractDataModule._check_args runs",
        ],
    }
    return _live_runner, config_audit, meta


# ----------------------------------------------------------------------------- CAMulator (miles-credit) live runner

_CREDIT_NAMED_RECIPE_REASONS: dict[str, str] = {
    "data/train_years/1": (
        "smoke/parity synthetic dataset spans one training year (synthetic_1980.nc -> train_years=[1980, 1981]); "
        "credit/parser.py:1153,1164-1167 requires one yearly file per year in range(train_years[0], train_years[1])"
    ),
    "trainer/load_optimizer": (
        "fresh weights-only warmstart from the published CAMulator inference checkpoint "
        "(published checkpoint carries no optimizer state; segment 2+ native resume sets load_optimizer=True)"
    ),
    "trainer/load_scaler": (
        "fresh weights-only warmstart from the published CAMulator inference checkpoint "
        "(published checkpoint carries no GradScaler state; segment 2+ native resume sets load_scaler=True)"
    ),
}


def _build_credit_author_cmd(python_exe: str, credit_code_dir: str, cfg_path: str) -> list[str]:
    """Build plain `WillyChap/miles-credit/applications/train.py -c <cfg>` argv (Python 3.10+ safe; no `-P`)."""
    train_py = str(Path(credit_code_dir) / "applications" / "train.py")
    return [str(python_exe), "-B", "-s", train_py, "-c", str(cfg_path)]


def _build_credit_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None = None,
    author_config: str | None = None,
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Prepare shared native CREDIT NetCDFs and return a live `(arm_runner, config_audit, meta)` for `camulator`."""
    import yaml

    from .train_backends import credit
    from .train_exec import _backend_python
    from .train_plan import build_train_plan, write_train_run
    from .train_site import load_train_site

    if int(gpus) != 1:
        raise ConfigError(f"{model}: live parity runs on one GPU (--gpus 1).", field="gpus")

    site_path, site_doc = load_train_site(train_site)
    ours_base = out_path / "ours"
    base_plan = build_train_plan(
        model=model,
        run_dir=str(ours_base),
        site=site_doc,
        site_path=site_path,
        init_mode="checkpoint",
        epochs=1,
        segment_epochs=1,
        segments=1,
        batch_size=1,
        batches_per_epoch=int(updates),
        n_forward_steps=2,
        seed=int(seed),
        gpus=1,
        nodes=1,
        checkpoint_every_n_batches=int(updates),
        log_train_every_n_batches=1,
        num_data_workers=1,
        smoke=True,
    )
    write_train_run(base_plan)
    _prepare_smoke_data_for_plan(base_plan)

    extra = base_plan["backend_extra"]
    verified_code_dir = credit._verify_credit_code_in_job(extra)
    credit_author_dir = str(Path(author_source).resolve()) if author_source else verified_code_dir
    if not Path(credit_author_dir).is_dir():
        raise ConfigError(f"{model}: author source directory not found: {credit_author_dir}", field="author_source")
    source_proof = _verify_pinned_commit_source_tree(model, Path(credit_author_dir), model_ref)
    author_train_py = Path(credit_author_dir) / "applications" / "train.py"
    if not author_train_py.is_file():
        raise ConfigError(
            f"{model}: pinned applications/train.py not found at {author_train_py}",
            field="author_source",
        )

    if author_config:
        cfg_yaml = Path(author_config).resolve()
    else:
        candidate = Path(credit_author_dir) / str(model_ref["config"]["path"])
        cfg_yaml = candidate if candidate.is_file() else Path(str(extra["base_config_file"]))
    if not cfg_yaml.is_file():
        raise ConfigError(f"{model}: pinned camulator_config.yml not found at {cfg_yaml}", field="author_config")
    cfg_sha = sha256_file(str(cfg_yaml))
    pinned_sha = model_ref["config"].get("sha256")
    if not pinned_sha:
        raise ValidationError(f"{model}: pinned config.sha256 is null (fail closed).")
    if cfg_sha != pinned_sha:
        raise ValidationError(
            f"{model}: camulator_config.yml SHA-256 mismatch at {cfg_yaml}: got {cfg_sha}, expected {pinned_sha}."
        )

    raw_author_cfg = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    if not isinstance(raw_author_cfg, dict):
        raise ValidationError(f"{model}: camulator_config.yml did not parse to a mapping: {cfg_yaml}")

    smoke_meta = json.loads((ours_base / "train-state" / "smoke-data.json").read_text(encoding="utf-8"))
    shared_data_dir = str(smoke_meta["data_dir"])
    initial_data_digests = _dir_nc_tree_digests(shared_data_dir)
    if not initial_data_digests:
        raise ExecutionError(f"{model}: synthetic CREDIT directory has no NetCDF files: {shared_data_dir}")

    ours_audit_cfg = credit.build_camulator_train_config(
        base_plan,
        data_dir=shared_data_dir,
        exp_dir=str(ours_base / "train" / "exp"),
        resume=False,
        load_weights=True,
        total_epochs=1,
        segment_epochs=1,
        batches_per_epoch=int(updates),
        base_config_path=str(cfg_yaml),
        base_config_sha256=cfg_sha,
    )
    author_audit_cfg = credit.build_camulator_train_config(
        base_plan,
        data_dir=shared_data_dir,
        exp_dir=str(out_path / "author" / "exp"),
        resume=False,
        load_weights=True,
        total_epochs=1,
        segment_epochs=1,
        batches_per_epoch=int(updates),
        base_config_path=str(cfg_yaml),
        base_config_sha256=cfg_sha,
    )

    smoke_keys = list(_CREDIT_NAMED_RECIPE_REASONS.keys())
    vs_defaults = diff_configs(
        raw_author_cfg,
        ours_audit_cfg,
        user_keys=model_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=_CREDIT_NAMED_RECIPE_REASONS,
    )
    arm_diff = diff_configs(
        author_audit_cfg,
        ours_audit_cfg,
        user_keys=model_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=_CREDIT_NAMED_RECIPE_REASONS,
    )
    combined_unexplained = list(vs_defaults["unexplained"]) + list(arm_diff["unexplained"])
    config_audit = {
        "diffs": vs_defaults["diffs"],
        "aimip_vs_author_diffs": arm_diff["diffs"],
        "named_differences": vs_defaults["named_differences"],
        "counts": {
            "u": vs_defaults["counts"]["u"],
            "s": vs_defaults["counts"]["s"],
            "x": len(combined_unexplained),
        },
        "unexplained": combined_unexplained,
    }

    venv_py = _backend_python(base_plan)
    init_ckpt_path = str(base_plan["init"]["checkpoint_path"])
    init_ckpt_sha = sha256_file(init_ckpt_path)

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path

        if arm_name == "aimip":
            if rep is None:
                arm_dir = ours_base
                arm_plan = base_plan
            else:
                arm_dir = prefix / "ours"
                arm_plan = build_train_plan(
                    model=model,
                    run_dir=str(arm_dir),
                    site=site_doc,
                    site_path=site_path,
                    init_mode="checkpoint",
                    epochs=1,
                    segment_epochs=1,
                    segments=1,
                    batch_size=1,
                    batches_per_epoch=int(updates),
                    n_forward_steps=2,
                    seed=int(seed),
                    gpus=1,
                    nodes=1,
                    checkpoint_every_n_batches=int(updates),
                    log_train_every_n_batches=1,
                    num_data_workers=1,
                    smoke=True,
                )
                arm_plan["data"]["train"]["path"] = shared_data_dir
                if isinstance(arm_plan["data"].get("valid"), dict):
                    arm_plan["data"]["valid"]["path"] = shared_data_dir
                write_train_run(arm_plan)
                (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(
                    ours_base / "train-state" / "smoke-data.json",
                    arm_dir / "train-state" / "smoke-data.json",
                )

            argv, ov_env = credit.trainer_argv(arm_plan, 1)
            run_env = {**det_env, **ov_env}
            _trim_cuda_visible_devices(run_env, gpus)
            _run_subprocess_checked(
                argv,
                cwd=str(arm_dir),
                env=run_env,
                log_file=arm_dir / "parity-aimip-console.log",
                label=f"{model} aimip arm",
            )
            credit._verify_credit_code_in_job(extra)
            if _dir_nc_tree_digests(shared_data_dir) != initial_data_digests:
                raise ExecutionError(f"{model}: shared synthetic CREDIT files changed during aimip arm.")

            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            ckpt_path = arm_dir / "train" / "exp" / "checkpoint.pt"
            if not ckpt_path.is_file():
                raise ExecutionError(f"{model}: aimip arm produced no native CREDIT checkpoint: {ckpt_path}")
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": init_doc.get("frozen") or {},
                "determinism_flags": init_doc.get("determinism_flags"),
                "environment_shims": init_doc.get("environment_shims") or [],
                "losses": _parse_geoarches_aimip_losses(arm_dir / "train" / "out.log", updates),
                "ckpt_path": str(ckpt_path),
                "python": venv_py,
            }

        # Authors' arm: plain `python -B -s <miles-credit>/applications/train.py -c <cfg>` loading raw published ckpt.
        author_root = prefix / "author"
        author_exp = author_root / "exp"
        author_exp.mkdir(parents=True, exist_ok=True)
        author_init_ckpt = author_exp / "checkpoint.pt"
        shutil.copyfile(init_ckpt_path, author_init_ckpt)
        if sha256_file(str(author_init_ckpt)) != init_ckpt_sha:
            raise ExecutionError(f"{model}: staged author warmstart checkpoint digest mismatch.")

        author_cfg_file = author_root / "author-camulator.yml"
        credit.build_camulator_train_config(
            base_plan,
            data_dir=shared_data_dir,
            exp_dir=str(author_exp),
            resume=False,
            load_weights=True,
            total_epochs=1,
            segment_epochs=1,
            batches_per_epoch=int(updates),
            dst_config_path=str(author_cfg_file),
            base_config_path=str(cfg_yaml),
            base_config_sha256=cfg_sha,
        )

        sc_dir = str((out_path / ".parity-det").resolve())
        author_env = credit._build_credit_child_env(det_env, code_dir=credit_author_dir)
        author_env["PYTHONPATH"] = f"{sc_dir}{os.pathsep}{author_env['PYTHONPATH']}"
        author_env["AIMIP_PARITY_CREDIT_LOG"] = str(author_root / "parity-losses.jsonl")
        author_env["AIMIP_PARITY_CREDIT_INIT"] = str(author_root / "initial.json")
        author_env["AIMIP_PARITY_CREDIT_SOURCE"] = credit_author_dir
        _trim_cuda_visible_devices(author_env, gpus)

        cmd = _build_credit_author_cmd(venv_py, credit_author_dir, str(author_cfg_file))
        _run_subprocess_checked(
            cmd,
            cwd=str(author_root),
            env=author_env,
            log_file=author_root / "parity-author-console.log",
            label=f"{model} authors' applications/train.py arm",
        )
        credit._verify_credit_code_in_job(extra)
        if _dir_nc_tree_digests(shared_data_dir) != initial_data_digests:
            raise ExecutionError(f"{model}: shared synthetic CREDIT files changed during authors' arm.")

        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        ckpt_path = author_exp / "checkpoint.pt"
        if not ckpt_path.is_file():
            raise ExecutionError(f"{model}: authors' applications/train.py arm produced no checkpoint: {ckpt_path}")
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": init_doc.get("frozen") or {},
            "determinism_flags": init_doc.get("determinism_flags"),
            "environment_shims": init_doc.get("environment_shims") or [],
            "losses": _parse_geoarches_author_losses(author_root / "parity-losses.jsonl", updates),
            "ckpt_path": str(ckpt_path),
            "python": venv_py,
        }

    meta = {
        "author_source": credit_author_dir,
        "author_source_verification": source_proof,
        "author_config": str(cfg_yaml),
        "verified_author_config_sha256": cfg_sha,
        "shared_data_dir": shared_data_dir,
        "shared_data_sha256": initial_data_digests,
        "environment_shims": [
            "optional optuna/echo.src.base_objective stub installed only on ImportError "
            "(unused by applications/train.py when trial=False)"
        ],
    }
    return _live_runner, config_audit, meta


# ----------------------------------------------------------------------------- md-1.5 live runner

_MD_SCRIPT_SETTINGS_RE = {
    "num_epochs": re.compile(r"^n_epochs\s*=\s*(\d+)\s*$", re.M),
    "batch_size": re.compile(r"^batch_size\s*=\s*(\d+)\s*$", re.M),
    "lr": re.compile(r"^learning_rate\s*=\s*([0-9.eE+-]+)\s*$", re.M),
}
_MD_PARITY_EPOCHS = 3
_MD_NAMED_RECIPE_REASONS: dict[str, str] = {
    "num_epochs": (
        "parity runs 3 epochs (epochs 0..2 so epoch 2 exercises the epoch % 20 == 2 denoising branch); "
        "the authors' script trains 103 epochs (scripts/train_conditional_pvae_on_era5.py:24)"
    ),
}


def _md_script_settings(script_path: Path) -> dict[str, Any]:
    """Read lr, batch size and epochs from the authors' `scripts/train_conditional_pvae_on_era5.py` (fail closed)."""
    text = script_path.read_text(encoding="utf-8")
    out: dict[str, Any] = {}
    for key, rx in _MD_SCRIPT_SETTINGS_RE.items():
        found = rx.findall(text)
        if len(found) != 1:
            raise ValidationError(f"md-1.5: cannot read {key} from {script_path} (found {len(found)} assignments).")
        out[key] = float(found[0]) if key == "lr" else int(found[0])
    return out


def _md_cvae_defaults(cvae_path: Path) -> dict[str, Any]:
    """Read optimizer, weight_decay, and do_diffusion_every_n directly from pinned upstream `md/cvae.py` (fail closed)."""
    import ast

    if not cvae_path.is_file():
        raise ValidationError(f"md-1.5: upstream md/cvae.py not found at {cvae_path}.")
    tree = ast.parse(cvae_path.read_text(encoding="utf-8"), filename=str(cvae_path))
    train_fn: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "CVAE":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "train_model":
                    train_fn = item
                    break
    if train_fn is None:
        raise ValidationError(f"md-1.5: cannot locate CVAE.train_model in {cvae_path}.")

    # Extract default value of `do_diffusion_every_n` from signature.
    denoise_every: int | None = None
    pos_args = list(train_fn.args.args)
    pos_defaults = list(train_fn.args.defaults)
    offset = len(pos_args) - len(pos_defaults)
    for idx, arg in enumerate(pos_args):
        if arg.arg == "do_diffusion_every_n" and idx >= offset:
            val_node = pos_defaults[idx - offset]
            if isinstance(val_node, ast.Constant) and isinstance(val_node.value, int):
                denoise_every = int(val_node.value)
    for arg, val_node in zip(train_fn.args.kwonlyargs, train_fn.args.kw_defaults):
        if arg.arg == "do_diffusion_every_n" and isinstance(val_node, ast.Constant) and isinstance(val_node.value, int):
            denoise_every = int(val_node.value)
    if denoise_every is None:
        raise ValidationError(f"md-1.5: cannot parse do_diffusion_every_n default from {cvae_path}.")

    # Extract optimizer class name and weight_decay constant from `train_model` body.
    opt_names: set[str] = set()
    weight_decays: set[float] = set()
    for node in ast.walk(train_fn):
        if isinstance(node, ast.Call):
            fn_name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else "")
            )
            if fn_name in ("AdamW", "Adam", "SGD"):
                opt_names.add(fn_name)
                for kw in node.keywords:
                    if kw.arg == "weight_decay" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                        weight_decays.add(float(kw.value.value))
    if len(opt_names) != 1 or len(weight_decays) != 1:
        raise ValidationError(
            f"md-1.5: cannot unambiguously parse optimizer/weight_decay from {cvae_path} "
            f"(optimizers={sorted(opt_names)}, weight_decays={sorted(weight_decays)})."
        )
    return {
        "optimizer": next(iter(opt_names)),
        "weight_decay": next(iter(weight_decays)),
        "do_diffusion_every_n": denoise_every,
    }


def _build_md_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None = None,
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Live `(arm_runner, config_audit, meta)` for `md-1.5`: our loop against the authors' `CVAE.train_model`.

    Both arms read one synthetic split of `updates x batch_size` training pairs (batch size from the authors'
    script), start from the published weights and run one epoch, so the authors' call, which has no cap, makes
    exactly `updates` optimizer steps."""
    from .train_backends import md
    from .train_exec import _backend_python
    from .train_plan import build_train_plan, plan_digest, write_train_run
    from .train_site import load_train_site

    if int(gpus) != 1:
        raise ConfigError(f"{model}: live parity runs on one GPU (--gpus 1).", field="gpus")

    site_path, site_doc = load_train_site(train_site)
    ours_base = out_path / "ours"
    probe = build_train_plan(model=model, run_dir=str(ours_base), site=site_doc, site_path=site_path,
                             init_mode="checkpoint", epochs=1, segment_epochs=1, segments=1, batch_size=1,
                             batches_per_epoch=int(updates), n_forward_steps=2, seed=int(seed), gpus=1, nodes=1,
                             checkpoint_every_n_batches=int(updates), log_train_every_n_batches=1,
                             num_data_workers=1, smoke=True)
    code_dir = str(probe["backend_extra"]["code_dir"])
    md_author_dir = str(Path(author_source).resolve()) if author_source else code_dir
    if Path(md_author_dir).resolve() != Path(code_dir).resolve():
        raise ConfigError(f"{model}: both arms import the verified md package at {code_dir}; "
                          f"--author-source {md_author_dir} differs.", field="author_source")
    source_proof = _verify_pinned_commit_source_tree(model, Path(md_author_dir), model_ref)
    script = Path(md_author_dir) / str(model_ref["config"]["path"])
    if not script.is_file():
        raise ConfigError(f"{model}: authors' training script not found at {script}", field="author_config")
    script_sha = sha256_file(str(script))
    pinned_sha = model_ref["config"].get("sha256")
    if not pinned_sha:
        raise ValidationError(f"{model}: pinned config.sha256 is null (fail closed).")
    if script_sha != pinned_sha:
        raise ValidationError(f"{model}: {script} SHA-256 mismatch: got {script_sha}, expected {pinned_sha}.")
    authors = _md_script_settings(script)
    batch = int(authors["batch_size"])
    parity_epochs = _MD_PARITY_EPOCHS
    batches_per_epoch = max(1, math.ceil(int(updates) / parity_epochs))
    effective_updates = parity_epochs * batches_per_epoch

    def make_plan(run_dir: Path) -> dict[str, Any]:
        plan = build_train_plan(model=model, run_dir=str(run_dir), site=site_doc, site_path=site_path,
                                init_mode="checkpoint", epochs=parity_epochs, segment_epochs=parity_epochs,
                                segments=1, batch_size=batch, batches_per_epoch=batches_per_epoch,
                                n_forward_steps=2, seed=int(seed), gpus=1, nodes=1,
                                checkpoint_every_n_batches=effective_updates, log_train_every_n_batches=1,
                                num_data_workers=1, smoke=True, lr=float(authors["lr"]))
        # Three epochs (0, 1, 2) of `batches_per_epoch` batches each so epoch 2 runs `denoise=True` (epoch % 20 == 2).
        plan["data"]["train"]["n_time"] = batches_per_epoch * batch + 1
        plan["digest"] = plan_digest(plan)
        return plan

    base_plan = make_plan(ours_base)
    write_train_run(base_plan)
    _prepare_smoke_data_for_plan(base_plan)
    shared = {which: str(base_plan["data"][which]["path"]) for which in ("train", "valid")}
    data_digests = {which: _dir_nc_tree_digests(path) for which, path in shared.items()}
    if not all(data_digests.values()):
        raise ExecutionError(f"{model}: synthetic md-1.5 split has no NetCDF file: {shared}")

    sch = base_plan["schedule"]
    cvae_defaults = _md_cvae_defaults(Path(md_author_dir) / "md" / "cvae.py")
    author_cfg = {**authors, **cvae_defaults}
    ours_cfg = {"num_epochs": int(sch["epochs"]), "batch_size": int(sch["batch_size"]), "lr": float(sch["lr"]),
                "weight_decay": md.WEIGHT_DECAY, "do_diffusion_every_n": md.DENOISE_EVERY,
                "optimizer": str(base_plan["backend_extra"]["optimizer"]["type"])}
    audit = diff_configs(author_cfg, ours_cfg, user_keys=model_ref["user_keys"],
                         smoke_keys=list(_MD_NAMED_RECIPE_REASONS), named_reasons=_MD_NAMED_RECIPE_REASONS)
    config_audit = {
        "diffs": audit["diffs"],
        "aimip_vs_author_diffs": [],
        "named_differences": audit["named_differences"],
        "counts": dict(audit["counts"]),
        "unexplained": list(audit["unexplained"]),
    }

    venv_py = _backend_python(base_plan)

    def check_data(label: str) -> None:
        if {which: _dir_nc_tree_digests(path) for which, path in shared.items()} != data_digests:
            raise ExecutionError(f"{model}: shared synthetic md-1.5 files changed during the {label} arm.")

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path
        if arm_name == "aimip":
            if rep is None:
                arm_dir, arm_plan = ours_base, base_plan
            else:
                arm_dir = prefix / "ours"
                arm_plan = make_plan(arm_dir)
                for which in ("train", "valid"):
                    arm_plan["data"][which]["path"] = shared[which]
                arm_plan["digest"] = plan_digest(arm_plan)
                write_train_run(arm_plan)
            argv, ov_env = md.trainer_argv(arm_plan, 1)
            run_env = {**det_env, **ov_env}
            _trim_cuda_visible_devices(run_env, gpus)
            _run_subprocess_checked(argv, cwd=str(arm_dir), env=run_env,
                                    log_file=arm_dir / "parity-aimip-console.log", label=f"{model} aimip arm")
            check_data("aimip")
            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            ckpt_path = arm_dir / "train" / "training_checkpoints" / "ckpt.tar"
            if not ckpt_path.is_file():
                raise ExecutionError(f"{model}: aimip arm produced no restart file: {ckpt_path}")
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": init_doc.get("frozen") or {},
                "determinism_flags": init_doc.get("determinism_flags"),
                "environment_shims": init_doc.get("environment_shims") or [],
                "losses": _parse_geoarches_aimip_losses(arm_dir / "train" / "out.log", effective_updates),
                "ckpt_path": str(ckpt_path),
                "python": venv_py,
            }

        # Authors' arm: `CVAE.train_model` of the verified package, 3 epochs (covering epoch 2 denoise=True), on the aimip arm's plan and data.
        author_root = prefix / "author"
        author_root.mkdir(parents=True, exist_ok=True)
        run_env = dict(det_env)
        _trim_cuda_visible_devices(run_env, gpus)
        cmd = [venv_py, "-I", "-B", "-m", "aimip.train_backends.md_parity_author", str(ours_base),
               str(author_root), str(effective_updates)]
        _run_subprocess_checked(cmd, cwd=str(author_root), env=run_env,
                                log_file=author_root / "parity-author-console.log",
                                label=f"{model} authors' CVAE.train_model arm")
        check_data("authors'")
        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        ckpt_path = author_root / "author-final.pt"
        if not ckpt_path.is_file():
            raise ExecutionError(f"{model}: authors' arm produced no final weights: {ckpt_path}")
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": init_doc.get("frozen") or {},
            "determinism_flags": init_doc.get("determinism_flags"),
            "environment_shims": init_doc.get("environment_shims") or [],
            "losses": _parse_geoarches_author_losses(author_root / "parity-losses.jsonl", effective_updates),
            "ckpt_path": str(ckpt_path),
            "python": venv_py,
        }

    meta = {
        "author_source": md_author_dir,
        "author_source_verification": source_proof,
        "author_config": str(script),
        "verified_author_config_sha256": script_sha,
        "shared_data_dir": shared["train"],
        "shared_data_sha256": data_digests["train"],
        "effective_updates": effective_updates,
        "md_parity_epochs": parity_epochs,
        "md_parity_batches_per_epoch": batches_per_epoch,
        "denoise_epoch_covered": True,
        "environment_shims": [
            "recorder on CVAE.compute_loss in the authors' arm: evaluates md/cvae.py:366-370 on detached terms "
            "for the loss log; returns the authors' terms unchanged and draws no random numbers"
        ],
    }
    return _live_runner, config_audit, meta


# ----------------------------------------------------------------------------- cBottle-3d live runner

_CBOTTLE_NAMED_RECIPE_REASONS: dict[str, str] = {
    "noise_distribution": (
        "bounded log_uniform noise sampler for the low-noise specialist expert 009856000 "
        "(cbottle/loss.py:62-67,113-114) instead of unbounded log_normal (scripts/train_coarse.py:93)"
    ),
    "sigma_max": (
        "low-noise specialist expert 009856000 upper sigma threshold 10.0 "
        "(CBOTTLE_SIGMA_THRESHOLDS[-1]; scripts/train_coarse.py:92 defaults to full-range 80.0)"
    ),
    "use_labels": (
        "derived from the published cBottle-3d checkpoint ModelConfigV1 (label_dim=1024); "
        "scripts/train_coarse.py:97 defaults to False for unconditional ICON training"
    ),
    "monthly_sst_input": (
        "derived from the published cBottle-3d checkpoint ModelConfigV1 (condition_channels=1); "
        "scripts/train_coarse.py:101 defaults to False"
    ),
    "ibtracs_input": (
        "derived from the published cBottle-3d checkpoint ModelConfigV1 (enable_classifier); "
        "scripts/train_coarse.py:102 defaults to False"
    ),
    "network/model_channels": (
        "derived from the published cBottle-3d checkpoint ModelConfigV1 (scripts/train_coarse.py:68)"
    ),
    "network/include_legacy_calendar_bug": (
        "derived from the published cBottle-3d checkpoint ModelConfigV1 (calendar_include_legacy_bug=True); "
        "scripts/train_coarse.py:69 defaults to False"
    ),
}


def _build_cbottle_author_cmd(python_exe: str, cbottle_source_dir: str, cli_args: list[str]) -> list[str]:
    """Build plain `NVlabs/cBottle/scripts/train_coarse.py` argv (Python 3.10+ safe; no `-P`)."""
    train_py = str(Path(cbottle_source_dir) / "scripts" / "train_coarse.py")
    return [str(python_exe), "-B", "-s", train_py, *cli_args]


def _build_cbottle_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None = None,
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Prepare shared synthetic HPX-6 tensors and return a live `(arm_runner, config_audit, meta)` for `cbottle-3d`."""
    from .train_backends import cbottle
    from .train_exec import _backend_python
    from .train_plan import build_train_plan, write_train_run
    from .train_site import load_train_site

    if int(gpus) != 1:
        raise ConfigError(f"{model}: live parity runs on one GPU (--gpus 1).", field="gpus")

    site_path, site_doc = load_train_site(train_site)
    ours_base = out_path / "ours"
    base_plan = build_train_plan(
        model=model,
        run_dir=str(ours_base),
        site=site_doc,
        site_path=site_path,
        init_mode="checkpoint",
        epochs=1,
        segment_epochs=1,
        segments=1,
        batch_size=cbottle.MIN_EFFECTIVE_BATCH_SIZE,
        batches_per_epoch=int(updates),
        n_forward_steps=1,
        seed=int(seed),
        gpus=1,
        nodes=1,
        checkpoint_every_n_batches=int(updates),
        log_train_every_n_batches=1,
        num_data_workers=0,
        smoke=True,
    )
    write_train_run(base_plan)
    _prepare_smoke_data_for_plan(base_plan)

    if author_source:
        raw_src = Path(author_source)
        if (raw_src / "reference-receipt.json").is_file() and (raw_src / "source").is_dir():
            cbottle_author_dir = str((raw_src / "source").resolve())
        else:
            cbottle_author_dir = str(raw_src.resolve())
    else:
        staged_ref = _resolve_train_ref_root() / model / "source"
        if not staged_ref.is_dir():
            raise ConfigError(
                f"{model}: authors' NVlabs/cBottle@f0f51998 source tree not found at {staged_ref}; "
                f"run `aimip train parity {model} --fetch-reference` on a login node or pass --author-source.",
                field="author_source",
            )
        cbottle_author_dir = str(staged_ref.resolve())

    source_proof = _verify_pinned_commit_source_tree(model, Path(cbottle_author_dir), model_ref)

    train_coarse_py = Path(cbottle_author_dir) / str(model_ref["config"]["path"])
    if not train_coarse_py.is_file():
        raise ConfigError(
            f"{model}: pinned scripts/train_coarse.py not found at {train_coarse_py}",
            field="author_source",
        )
    tc_sha = sha256_file(str(train_coarse_py))
    pinned_sha = model_ref["config"].get("sha256")
    if not pinned_sha:
        raise ValidationError(f"{model}: pinned config.sha256 is null (fail closed).")
    if tc_sha != pinned_sha:
        raise ValidationError(
            f"{model}: scripts/train_coarse.py SHA-256 mismatch at {train_coarse_py}: got {tc_sha}, expected {pinned_sha}."
        )

    smoke_meta = json.loads((ours_base / "train-state" / "smoke-data.json").read_text(encoding="utf-8"))
    shared_train_file = str(smoke_meta["train_file"])
    if not Path(shared_train_file).is_file():
        raise ExecutionError(f"{model}: synthetic cBottle training file missing: {shared_train_file}")
    initial_data_sha = sha256_file(shared_train_file)

    ours_loop_cfg = cbottle.build_cbottle_loop_config(
        base_plan,
        exp_dir=str(ours_base / "train" / "exp"),
        total_ticks=1,
        steps_per_tick=int(updates),
    )
    author_loop_cfg = cbottle.build_cbottle_loop_config(
        base_plan,
        exp_dir=str(out_path / "author" / "exp"),
        total_ticks=1,
        steps_per_tick=int(updates),
    )
    smoke_keys = list(_CBOTTLE_NAMED_RECIPE_REASONS.keys())
    vs_defaults = diff_configs(
        cbottle.CBOTTLE_TRAIN_COARSE_DEFAULTS,
        ours_loop_cfg,
        user_keys=model_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=_CBOTTLE_NAMED_RECIPE_REASONS,
    )
    arm_diff = diff_configs(
        author_loop_cfg,
        ours_loop_cfg,
        user_keys=model_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=_CBOTTLE_NAMED_RECIPE_REASONS,
    )
    combined_unexplained = list(vs_defaults["unexplained"]) + list(arm_diff["unexplained"])
    config_audit = {
        "diffs": vs_defaults["diffs"],
        "aimip_vs_author_diffs": arm_diff["diffs"],
        "named_differences": vs_defaults["named_differences"],
        "counts": {
            "u": vs_defaults["counts"]["u"],
            "s": vs_defaults["counts"]["s"],
            "x": len(combined_unexplained),
        },
        "unexplained": combined_unexplained,
    }

    extra = base_plan["backend_extra"]
    trained_tag = str(extra.get("trained_expert") or cbottle.TRAINED_EXPERT_STEP)
    init_ckpt_path = str(extra["experts"][trained_tag]["path"])
    venv_py = _backend_python(base_plan)

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path

        if arm_name == "aimip":
            if rep is None:
                arm_dir = ours_base
                arm_plan = base_plan
            else:
                arm_dir = prefix / "ours"
                arm_plan = build_train_plan(
                    model=model,
                    run_dir=str(arm_dir),
                    site=site_doc,
                    site_path=site_path,
                    init_mode="checkpoint",
                    epochs=1,
                    segment_epochs=1,
                    segments=1,
                    batch_size=cbottle.MIN_EFFECTIVE_BATCH_SIZE,
                    batches_per_epoch=int(updates),
                    n_forward_steps=1,
                    seed=int(seed),
                    gpus=1,
                    nodes=1,
                    checkpoint_every_n_batches=int(updates),
                    log_train_every_n_batches=1,
                    num_data_workers=0,
                    smoke=True,
                )
                write_train_run(arm_plan)
                (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(
                    ours_base / "train-state" / "smoke-data.json",
                    arm_dir / "train-state" / "smoke-data.json",
                )

            argv, ov_env = cbottle.trainer_argv(arm_plan, 1)
            run_env = {**det_env, **ov_env}
            run_env["AIMIP_CBOTTLE_CODE"] = cbottle_author_dir
            _trim_cuda_visible_devices(run_env, gpus)
            _run_subprocess_checked(
                argv,
                cwd=str(arm_dir),
                env=run_env,
                log_file=arm_dir / "parity-aimip-console.log",
                label=f"{model} aimip arm",
            )
            if sha256_file(shared_train_file) != initial_data_sha:
                raise ExecutionError(f"{model}: shared synthetic cBottle file changed during aimip arm.")

            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            native_ckpt, _ = cbottle._find_latest_cbottle_checkpoint(str(arm_dir / "train" / "exp"))
            if not native_ckpt:
                raise ExecutionError(f"{model}: aimip arm produced no native cBottle checkpoint.")
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": init_doc.get("frozen") or {},
                "determinism_flags": init_doc.get("determinism_flags"),
                "environment_shims": init_doc.get("environment_shims") or [],
                "losses": _parse_geoarches_aimip_losses(arm_dir / "train" / "out.log", updates),
                "ckpt_path": native_ckpt,
                "python": venv_py,
            }

        # Authors' arm: plain `python -B -s <cBottle>/scripts/train_coarse.py ...`.
        author_root = prefix / "author"
        author_exp = author_root / "exp"
        author_exp.mkdir(parents=True, exist_ok=True)
        author_cfg = cbottle.build_cbottle_loop_config(
            base_plan,
            exp_dir=str(author_exp),
            total_ticks=1,
            steps_per_tick=int(updates),
        )
        cli_args = cbottle.build_cbottle_train_coarse_cli_args(
            author_cfg,
            name="exp",
            output_dir=str(author_root),
        )
        sc_dir = str((out_path / ".parity-det").resolve())
        author_src_pkg = str(Path(cbottle_author_dir) / "src")
        pp_parts = [sc_dir]
        if Path(author_src_pkg).is_dir():
            pp_parts.append(author_src_pkg)
        author_env = dict(det_env)
        author_env.update(cbottle._ENV_OVERRIDES)
        author_env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        author_env["PYTHONNOUSERSITE"] = "1"
        author_env["PYTHONSAFEPATH"] = "1"
        author_env["WORLD_SIZE"] = "1"
        author_env["RANK"] = "0"
        author_env["LOCAL_RANK"] = "0"
        author_env["MASTER_ADDR"] = "127.0.0.1"
        author_env["MASTER_PORT"] = str(cbottle._pick_free_port())
        author_env["AIMIP_PARITY_CBOTTLE_LOG"] = str(author_root / "parity-losses.jsonl")
        author_env["AIMIP_PARITY_CBOTTLE_INIT"] = str(author_root / "initial.json")
        author_env["AIMIP_PARITY_CBOTTLE_DATA"] = shared_train_file
        author_env["AIMIP_PARITY_CBOTTLE_INIT_CKPT"] = init_ckpt_path
        _trim_cuda_visible_devices(author_env, gpus)

        cmd = _build_cbottle_author_cmd(venv_py, cbottle_author_dir, cli_args)
        _run_subprocess_checked(
            cmd,
            cwd=str(author_root),
            env=author_env,
            log_file=author_root / "parity-author-console.log",
            label=f"{model} authors' scripts/train_coarse.py arm",
        )
        if sha256_file(shared_train_file) != initial_data_sha:
            raise ExecutionError(f"{model}: shared synthetic cBottle file changed during authors' arm.")

        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        native_ckpt, _ = cbottle._find_latest_cbottle_checkpoint(str(author_exp))
        if not native_ckpt:
            raise ExecutionError(f"{model}: authors' scripts/train_coarse.py arm produced no checkpoint.")
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": init_doc.get("frozen") or {},
            "determinism_flags": init_doc.get("determinism_flags"),
            "environment_shims": init_doc.get("environment_shims") or [],
            "losses": _parse_geoarches_author_losses(author_root / "parity-losses.jsonl", updates),
            "ckpt_path": native_ckpt,
            "python": venv_py,
        }

    meta = {
        "author_source": cbottle_author_dir,
        "author_source_verification": source_proof,
        "author_config": str(train_coarse_py),
        "verified_author_config_sha256": tc_sha,
        "shared_data_file": shared_train_file,
        "shared_data_sha256": {os.path.basename(shared_train_file): initial_data_sha},
        "environment_shims": [
            "optional torch.utils.tensorboard.SummaryWriter stub installed only on ImportError",
            "synthetic HPX-6 IterableDataset replaces ERA5/ICON Zarr loader and skips matplotlib validate() identically in both arms",
            "get_network replaced identically in both arms to construct cbottle.models.get_model(pinned_model_cfg) from the published checkpoint ModelConfigV1",
            "warm-start via resume_from_state(init_ckpt, optimizer=False, require_all=True) applied identically in both arms",
            "EMA weights synchronized from initial net state_dict (ema.load_state_dict(net.state_dict(), strict=True)) identically in both arms",
        ],
    }
    return _live_runner, config_audit, meta


# ----------------------------------------------------------------------------- DLESyM v0 live runner

_DLESYM_PARITY_MODELS: frozenset[str] = frozenset({"dlesym-v0-isccp", "dlesym-aimip"})

_DLESYM_NAMED_RECIPE_REASONS: dict[str, str] = {
    "trainer/lr_scheduler/T_max": (
        "tracks trainer.max_epochs via `${trainer.max_epochs}` (models/dlwp/.hydra/config.yaml:234,240); "
        "parity runs 1 epoch of --updates batches vs 250 epochs in full training (applied identically in both arms)"
    ),
    "hydra/run/dir": (
        "run/path key redirecting Hydra @hydra.main metadata into the authors' run directory "
        "(absent in aimip arm, which composes the same YAML via OmegaConf.load)"
    ),
}


def _build_dlesym_author_cmd(
    python_exe: str,
    dlesym_source_dir: str,
    hydra_cfg_dir: str,
    overrides: list[str],
) -> list[str]:
    train_py = str(Path(dlesym_source_dir) / "scripts" / "train.py")
    return [
        python_exe,
        "-B",
        "-s",
        train_py,
        "--config-path",
        str(hydra_cfg_dir),
        "--config-name",
        "config",
        *overrides,
    ]


def _resolve_dlesym_parity_config(
    model: str,
    dlesym_author_dir: str,
    model_ref: dict[str, Any],
    *,
    author_config: str | None = None,
) -> tuple[Path, str]:
    """Locate and SHA-256-verify `models/dlwp/.hydra/config.yaml` (LFS object, 6252 bytes) for DLESyM v0 parity."""
    from .train_backends import dlesym

    pinned_sha = model_ref["config"].get("sha256")
    if not pinned_sha:
        raise ValidationError(f"{model}: pinned config.sha256 is null (fail closed).")
    if author_config:
        cand = Path(author_config).resolve()
        if cand.is_symlink() or not cand.is_file():
            raise ConfigError(f"{model}: --author-config not found or symlinked: {cand}", field="author_config")
        got_sha = sha256_file(str(cand))
        if got_sha != pinned_sha:
            raise ValidationError(
                f"{model}: --author-config SHA-256 mismatch at {cand}: got {got_sha}, expected {pinned_sha}."
            )
        return cand, got_sha

    cfg_path = dlesym.resolve_dlesym_atmos_config(code_dir=dlesym_author_dir, required=False)
    if cfg_path is None:
        raise ConfigError(
            f"{model}: released {model_ref['config']['path']} (sha256 {pinned_sha[:12]}...) not found for "
            f"{dlesym_author_dir} (Git LFS pointer only). Run `aimip train parity {model} --fetch-reference` "
            f"on a login node or pass --author-config.",
            field="author_config",
        )
    cand = Path(cfg_path).resolve()
    got_sha = sha256_file(str(cand))
    if got_sha != pinned_sha:
        raise ValidationError(
            f"{model}: {cand} SHA-256 mismatch: got {got_sha}, expected {pinned_sha}."
        )
    return cand, got_sha


def _build_dlesym_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None = None,
    author_config: str | None = None,
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Prepare shared synthetic Zarr data and return a live `(arm_runner, config_audit, meta)` for DLESyM v0."""
    from .train_backends import dlesym
    from .train_exec import _backend_python
    from .train_plan import (
        CONFIG_FILE,
        SCRIPT_FILE,
        build_train_plan,
        plan_digest,
        render_train_config,
        render_train_sbatch,
        sha256_bytes,
        write_train_run,
    )
    from .train_site import load_train_site

    if int(gpus) != 1:
        raise ConfigError(f"{model}: DLESyM v0 live parity currently runs on 1 GPU (--gpus 1).", field="gpus")

    if author_source:
        raw_src = Path(author_source)
        if (raw_src / "reference-receipt.json").is_file() and (raw_src / "source").is_dir():
            dlesym_author_dir = str((raw_src / "source").resolve())
        else:
            dlesym_author_dir = str(raw_src.resolve())
    else:
        staged_ref = None
        for cand_model in (model, "dlesym-v0-isccp", "dlesym-aimip"):
            cand_dir = _resolve_train_ref_root() / cand_model / "source"
            if cand_dir.is_dir():
                staged_ref = cand_dir
                break
        if staged_ref is None:
            raise ConfigError(
                f"{model}: authors' {dlesym.DLESYM_CODE_REPO}@{dlesym.DLESYM_CODE_COMMIT[:8]} source tree not found; "
                f"run `aimip train parity {model} --fetch-reference` on a login node or pass --author-source.",
                field="author_source",
            )
        dlesym_author_dir = str(staged_ref.resolve())

    source_proof = _verify_pinned_commit_source_tree(model, Path(dlesym_author_dir), model_ref)
    cfg_file, cfg_sha = _resolve_dlesym_parity_config(
        model, dlesym_author_dir, model_ref, author_config=author_config
    )
    raw_cfg = dlesym.load_verified_dlesym_config(str(cfg_file))

    author_batch_size = int(raw_cfg["batch_size"])
    author_lr = float(raw_cfg["learning_rate"])
    window_len = dlesym.dlesym_window_length(raw_cfg)
    n_train_steps = int(updates) * author_batch_size + window_len - 1
    n_valid_steps = author_batch_size + window_len - 1

    site_path, site_doc = load_train_site(train_site)
    ours_base = out_path / "ours"

    def _make_plan(run_dir: Path) -> dict[str, Any]:
        plan = build_train_plan(
            model=model,
            run_dir=str(run_dir),
            site=site_doc,
            site_path=site_path,
            init_mode="checkpoint",
            epochs=1,
            segment_epochs=1,
            segments=1,
            batch_size=author_batch_size,
            batches_per_epoch=int(updates),
            n_forward_steps=1,
            lr=author_lr,
            seed=int(seed),
            gpus=1,
            nodes=1,
            checkpoint_every_n_batches=int(updates),
            log_train_every_n_batches=1,
            num_data_workers=0,
            smoke=True,
        )
        plan["backend_extra"]["dlesym_code_dir"] = dlesym_author_dir
        plan["backend_extra"]["dlesym_config_path"] = str(cfg_file)
        plan["data"]["train"]["n_time"] = n_train_steps
        plan["data"]["valid"]["n_time"] = n_valid_steps
        plan["files"] = {
            CONFIG_FILE: sha256_bytes(render_train_config(plan).encode("utf-8")),
            SCRIPT_FILE: sha256_bytes(render_train_sbatch(plan).encode("utf-8")),
        }
        plan["digest"] = plan_digest(plan)
        return plan

    base_plan = _make_plan(ours_base)
    write_train_run(base_plan)
    (ours_base / "train-state").mkdir(parents=True, exist_ok=True)
    prev_code = os.environ.get("AIMIP_DLESYM_CODE")
    prev_cfg = os.environ.get("AIMIP_DLESYM_CONFIG")
    os.environ["AIMIP_DLESYM_CODE"] = dlesym_author_dir
    os.environ["AIMIP_DLESYM_CONFIG"] = str(cfg_file)
    try:
        _prepare_smoke_data_for_plan(base_plan)
    finally:
        if prev_code is None:
            os.environ.pop("AIMIP_DLESYM_CODE", None)
        else:
            os.environ["AIMIP_DLESYM_CODE"] = prev_code
        if prev_cfg is None:
            os.environ.pop("AIMIP_DLESYM_CONFIG", None)
        else:
            os.environ["AIMIP_DLESYM_CONFIG"] = prev_cfg

    smoke_meta_path = ours_base / "train-state" / "smoke-data.json"
    smoke_meta = json.loads(smoke_meta_path.read_text(encoding="utf-8"))
    shared_zarr_dir = str(smoke_meta["zarr_dir"])
    shared_dataset_name = str(smoke_meta["dataset_name"])
    shared_zarr_path = str(smoke_meta["zarr_path"])
    shared_splits = dict(smoke_meta["splits"])
    if not Path(shared_zarr_path).is_dir():
        raise ExecutionError(f"{model}: synthetic DLESyM Zarr store missing: {shared_zarr_path}")
    initial_data_sha = _hash_source_tree(Path(shared_zarr_path))

    ours_ov = dlesym.build_dlesym_aimip_overrides(
        base_plan,
        raw_cfg=raw_cfg,
        exp_dir=str(ours_base / "train"),
        zarr_dir=shared_zarr_dir,
        dataset_name=shared_dataset_name,
        splits=shared_splits,
    )
    author_ov = dlesym.build_dlesym_hydra_overrides(
        output_dir=str(out_path / "author" / "exp"),
        seed=int(seed),
        zarr_dir=shared_zarr_dir,
        dataset_name=shared_dataset_name,
        splits=shared_splits,
        max_epochs=1,
        num_workers=0,
        checkpoint_name="init.ckpt",
        load_weights_only=True,
        hydra_run_dir=str(out_path / "author" / "hydra_run"),
    )
    smoke_keys = list(_DLESYM_NAMED_RECIPE_REASONS.keys())
    vs_defaults = audit_overrides_against_authors(
        {"aimip": _overrides_to_dict(ours_ov), "author": _overrides_to_dict(author_ov)},
        user_keys=model_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=_DLESYM_NAMED_RECIPE_REASONS,
    )
    arm_diff = diff_configs(
        _overrides_to_dict(author_ov),
        _overrides_to_dict(ours_ov),
        user_keys=model_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=_DLESYM_NAMED_RECIPE_REASONS,
    )
    derived_diff_rows = [
        {
            "key": "trainer/lr_scheduler/T_max",
            "arms": {"aimip": "1 (via ${trainer.max_epochs})", "author": "1 (via ${trainer.max_epochs})"},
            "classification": "s",
            "reason": _DLESYM_NAMED_RECIPE_REASONS["trainer/lr_scheduler/T_max"],
        }
    ]
    combined_unexplained = list(vs_defaults["unexplained"]) + list(arm_diff["unexplained"])
    config_audit = {
        "diffs": [*vs_defaults["diffs"], *derived_diff_rows],
        "aimip_vs_author_diffs": arm_diff["diffs"],
        "named_differences": [*vs_defaults["named_differences"], *derived_diff_rows],
        "counts": {
            "u": vs_defaults["counts"]["u"],
            "s": vs_defaults["counts"]["s"] + len(derived_diff_rows),
            "x": len(combined_unexplained),
        },
        "unexplained": combined_unexplained,
    }

    init_mdlus_path = str(base_plan["init"]["checkpoint_path"])
    venv_py = _backend_python(base_plan)

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path

        if arm_name == "aimip":
            if rep is None:
                arm_dir = ours_base
                arm_plan = base_plan
            else:
                arm_dir = prefix / "ours"
                arm_plan = _make_plan(arm_dir)
                write_train_run(arm_plan)
                (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(smoke_meta_path, arm_dir / "train-state" / "smoke-data.json")

            argv, ov_env = dlesym.trainer_argv(arm_plan, 1)
            run_env = {**det_env, **ov_env}
            run_env["AIMIP_DLESYM_CODE"] = dlesym_author_dir
            run_env["AIMIP_DLESYM_CONFIG"] = str(cfg_file)
            run_env["AIMIP_DLESYM_ZARR_META"] = str(arm_dir / "train-state" / "smoke-data.json")
            _trim_cuda_visible_devices(run_env, gpus)
            _run_subprocess_checked(
                argv,
                cwd=str(arm_dir),
                env=run_env,
                log_file=arm_dir / "parity-aimip-console.log",
                label=f"{model} aimip arm",
            )
            if _hash_source_tree(Path(shared_zarr_path)) != initial_data_sha:
                raise ExecutionError(f"{model}: shared synthetic DLESyM Zarr store changed during aimip arm.")

            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            ckpt_path = arm_dir / "train" / "training_checkpoints" / "ckpt.tar"
            if not ckpt_path.is_file():
                raise ExecutionError(f"{model}: aimip arm produced no restart checkpoint: {ckpt_path}")
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": init_doc.get("frozen") or {},
                "determinism_flags": init_doc.get("determinism_flags"),
                "environment_shims": init_doc.get("environment_shims") or [],
                "losses": _parse_geoarches_aimip_losses(arm_dir / "train" / "out.log", updates),
                "ckpt_path": str(ckpt_path),
                "python": venv_py,
            }

        # Authors' arm: plain `python -B -s <DLESyM>/scripts/train.py --config-path <dir> --config-name config ...`.
        author_root = prefix / "author"
        author_exp = author_root / "exp"
        author_hydra_cfg = author_root / "hydra_cfg"
        author_hydra_run = author_root / "hydra_run"
        author_exp.mkdir(parents=True, exist_ok=True)
        author_hydra_cfg.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cfg_file, author_hydra_cfg / "config.yaml")

        # Export the exact released atmos_model_0.mdlus state_dict into DLESyM's native init.ckpt format.
        author_init_ckpt = author_exp / "tensorboard" / "checkpoints" / "init.ckpt"
        _run_subprocess_checked(
            [
                venv_py,
                "-I",
                "-B",
                "-m",
                "aimip.train_backends.dlesym",
                "--make-init-ckpt",
                init_mdlus_path,
                str(author_init_ckpt),
            ],
            cwd=str(author_root),
            env={**det_env},
            log_file=author_root / "parity-make-init-ckpt.log",
            label=f"{model} prepare authors' warm-start checkpoint",
        )

        overrides = (
            list(author_ov)
            if rep is None
            else dlesym.build_dlesym_hydra_overrides(
                output_dir=str(author_exp),
                seed=int(seed),
                zarr_dir=shared_zarr_dir,
                dataset_name=shared_dataset_name,
                splits=shared_splits,
                max_epochs=1,
                num_workers=0,
                checkpoint_name="init.ckpt",
                load_weights_only=True,
                hydra_run_dir=str(author_hydra_run),
            )
        )
        sc_dir = str((out_path / ".parity-det").resolve())
        author_env = dict(det_env)
        author_env["PYTHONPATH"] = os.pathsep.join([sc_dir, dlesym_author_dir])
        author_env["PYTHONNOUSERSITE"] = "1"
        author_env["PYTHONSAFEPATH"] = "1"
        author_env["AIMIP_PARITY_DLESYM_LOG"] = str(author_root / "parity-losses.jsonl")
        author_env["AIMIP_PARITY_DLESYM_INIT"] = str(author_root / "initial.json")
        _trim_cuda_visible_devices(author_env, gpus)

        cmd = _build_dlesym_author_cmd(venv_py, dlesym_author_dir, str(author_hydra_cfg), overrides)
        _run_subprocess_checked(
            cmd,
            cwd=str(author_root),
            env=author_env,
            log_file=author_root / "parity-author-console.log",
            label=f"{model} authors' scripts/train.py arm",
        )
        if _hash_source_tree(Path(shared_zarr_path)) != initial_data_sha:
            raise ExecutionError(f"{model}: shared synthetic DLESyM Zarr store changed during authors' arm.")

        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        last_ckpt = author_exp / "tensorboard" / "checkpoints" / "last.ckpt"
        if not last_ckpt.is_file():
            raise ExecutionError(f"{model}: authors' scripts/train.py arm produced no checkpoint: {last_ckpt}")
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": init_doc.get("frozen") or {},
            "determinism_flags": init_doc.get("determinism_flags"),
            "environment_shims": init_doc.get("environment_shims") or [],
            "losses": _parse_geoarches_author_losses(author_root / "parity-losses.jsonl", updates),
            "ckpt_path": str(last_ckpt),
            "python": venv_py,
        }

    meta = {
        "author_source": dlesym_author_dir,
        "author_source_verification": source_proof,
        "author_config": str(cfg_file),
        "verified_author_config_sha256": cfg_sha,
        "shared_data_file": shared_zarr_path,
        "shared_data_sha256": {os.path.basename(shared_zarr_path): initial_data_sha},
        "environment_shims": [
            "optional torch.utils.tensorboard.SummaryWriter no-op stub installed only on ImportError in both arms",
            "optional torchinfo.summary and unused gradient_descent_the_ultimate_optimizer stubs installed only on ImportError in both arms",
            "CosineAnnealingLR ignores deprecated verbose kwarg removed in PyTorch 2.7+ identically in both arms",
            "numpy.infty alias restored for NumPy 2.x and pandas.Timedelta uppercase-H compat for pandas 3.x identically in both arms",
            "warm-start from released atmos_model_0.mdlus state_dict applied identically in both arms (native checkpoint_name=init.ckpt load_weights_only=true in authors' scripts/train.py)",
            "released physicsnemo .mdlus duplicate SymmetricConvNeXtBlock.activation.cap alias buffers (verified bit-identical to sibling convblock.1.cap == 10.0) dropped identically on load into DLESyM@91ffcbe8 HEALPixRecUNet in both arms",
        ],
    }
    return _live_runner, config_audit, meta


# ----------------------------------------------------------------------------- Samudra-OM4 (2024) live runner

_SAMUDRA_NAMED_RECIPE_REASONS: dict[str, str] = {
    "compute": (
        "run/path key selecting configs/compute/local.yaml (Hydra RUN mode in-process vs slurm launcher in conf.yaml:3); "
        "applied identically in both arms"
    ),
    "exp": (
        "selects the pinned authors' experiment YAML configs/exp/train_unet_global_3D_all_hfds_anom_1975.yaml "
        "(required by conf.yaml:4 `exp: ???`); applied identically in both arms"
    ),
    "wandb/mode": (
        "run/logging key disabling online W&B network calls on offline compute nodes (matches base YAML default `disabled`); "
        "applied identically in both arms"
    ),
    "hydra/run/dir": (
        "run/path key redirecting Hydra @hydra.main output into the authors' run directory "
        "(absent in aimip arm, which composes the same YAML via hydra.compose)"
    ),
    "batch_size": (
        "released samudra_thermo_dynamic_seed1.pt wandb_name specifies batch_size=4 "
        "(vs 32 in configs/exp/train_unet_global_3D_all_hfds_anom_1975.yaml); applied identically in both arms"
    ),
    "hist": (
        "released samudra_thermo_dynamic_seed1.pt wandb_name specifies hist=1 "
        "(vs 0 in base YAML); applied identically in both arms"
    ),
    "region": (
        "released samudra_thermo_dynamic_seed1.pt wandb_name specifies region=global_3D "
        "(required by src/train_3D.py:104 vs global_1 in base YAML); applied identically in both arms"
    ),
    "scheduler": (
        "released samudra_thermo_dynamic_seed1.pt wandb_name specifies scheduler=True "
        "(CosineAnnealingWarmRestarts vs False in base YAML); applied identically in both arms"
    ),
    "T": (
        "released samudra_thermo_dynamic_seed1.pt was trained with epochs=70 and T=${epochs}=70 "
        "(preserved as T=70 so CosineAnnealingWarmRestarts matches the epoch-55 checkpoint); applied identically in both arms"
    ),
    "unet/ch_width": (
        "released wandb_name specifies unet.ch_width=[157,200,250,300,400] (auto-adjusted 157->158 by "
        "src/train_3D.py:98,191-197 for hist=1); applied identically in both arms"
    ),
    "unet/ch_width/0": (
        "released wandb_name specifies unet.ch_width=[157,200,250,300,400], auto-adjusted 157->158 by "
        "src/train_3D.py:98,191-197 for hist=1 (77*2+4=158); applied identically in both arms"
    ),
    "unet/ch_width/1": (
        "released wandb_name specifies unet.ch_width=[157,200,250,300,400] (vs [80,24,45,90,180] in unet_3D_all.yaml); "
        "applied identically in both arms"
    ),
    "unet/ch_width/2": (
        "released wandb_name specifies unet.ch_width=[157,200,250,300,400] (vs [80,24,45,90,180] in unet_3D_all.yaml); "
        "applied identically in both arms"
    ),
    "unet/ch_width/3": (
        "released wandb_name specifies unet.ch_width=[157,200,250,300,400] (vs [80,24,45,90,180] in unet_3D_all.yaml); "
        "applied identically in both arms"
    ),
    "unet/ch_width/4": (
        "released wandb_name specifies unet.ch_width=[157,200,250,300,400] (vs [80,24,45,90,180] in unet_3D_all.yaml); "
        "applied identically in both arms"
    ),
    "unet/n_out": (
        "auto-adjusted 77->154 by src/train_3D.py:99,198-204 for hist=1 (2*77=154 output channels); "
        "applied identically in both arms"
    ),
    "N_samples": (
        "N-update parity epoch length (updates*batch_size + steps*(hist+1) + hist) so 1 epoch of "
        "data_CNN_Disk_steps yields exactly --updates batches; applied identically in both arms"
    ),
    "N_val": (
        "N-update parity validation slice length (24 five-day steps covering 1-GPU N_local=18 rollout); "
        "applied identically in both arms"
    ),
}


def _build_samudra_author_cmd(
    python_exe: str,
    samudra_source_dir: str,
    overrides: list[str],
) -> list[str]:
    entry_py = str(Path(samudra_source_dir) / "submitit_hydra.py")
    return [
        python_exe,
        "-B",
        "-s",
        entry_py,
        *overrides,
    ]


def _build_samudra_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None = None,
    author_python: str | None = None,
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Prepare shared 2024 OM4 Zarr inputs and return a live `(arm_runner, config_audit, meta)` for `samudra-om4`."""
    from .train_backends import samudra
    from .train_plan import (
        CONFIG_FILE,
        SCRIPT_FILE,
        build_train_plan,
        plan_digest,
        render_train_config,
        render_train_sbatch,
        sha256_bytes,
        write_train_run,
    )
    from .train_site import load_train_site

    if int(gpus) != 1:
        raise ConfigError(f"{model}: Samudra-OM4 live parity currently runs on 1 GPU (--gpus 1).", field="gpus")

    if author_source:
        raw_src = Path(author_source)
        if (raw_src / "reference-receipt.json").is_file() and (raw_src / "source").is_dir():
            samudra_author_dir = str((raw_src / "source").resolve())
        else:
            samudra_author_dir = str(raw_src.resolve())
    else:
        staged_ref = _resolve_train_ref_root() / "samudra-om4" / "source"
        if staged_ref.is_dir():
            samudra_author_dir = str(staged_ref.resolve())
        else:
            found = samudra.resolve_samudra24_code_dir(required=False)
            if found is None:
                raise ConfigError(
                    f"{model}: authors' {samudra.SAMUDRA24_CODE_REPO}@{samudra.SAMUDRA24_CODE_COMMIT[:8]} "
                    f"source tree not found; run `aimip train parity {model} --fetch-reference` on a login node "
                    f"or pass --author-source.",
                    field="author_source",
                )
            samudra_author_dir = found

    source_proof = _verify_pinned_commit_source_tree(model, Path(samudra_author_dir), model_ref)
    exp_cfg, unet_cfg = samudra.load_verified_samudra24_configs(samudra_author_dir)
    cfg_file = Path(samudra_author_dir) / samudra.SAMUDRA24_CONFIG_RELPATH
    cfg_sha = sha256_file(str(cfg_file))

    venv_py = (
        str(Path(author_python).resolve())
        if author_python
        else samudra.resolve_samudra24_python(code_dir=samudra_author_dir)
    )
    if not (os.path.isfile(venv_py) and os.access(venv_py, os.X_OK)):
        raise ConfigError(f"{model}: Samudra-2024 Python executable not found or not executable: {venv_py}")

    author_batch_size = int(samudra.SAMUDRA24_RELEASE_OVERRIDES["batch_size"])
    author_lr = float(exp_cfg["lr"])
    n_samples, _ = samudra.samudra24_min_samples(
        updates=int(updates),
        batch_size=author_batch_size,
        steps=int(exp_cfg["steps"]),
        hist=int(samudra.SAMUDRA24_RELEASE_OVERRIDES["hist"]),
    )
    n_val = 24

    site_path, site_doc = load_train_site(train_site)
    ours_base = out_path / "ours"
    aimip_src_root = str(Path(__file__).resolve().parents[1])

    def _make_plan(run_dir: Path) -> dict[str, Any]:
        plan = build_train_plan(
            model=model,
            run_dir=str(run_dir),
            site=site_doc,
            site_path=site_path,
            init_mode="checkpoint",
            epochs=1,
            segment_epochs=1,
            segments=1,
            batch_size=author_batch_size,
            batches_per_epoch=int(updates),
            n_forward_steps=int(exp_cfg["steps"]),
            lr=author_lr,
            seed=int(seed),
            gpus=1,
            nodes=1,
            amp=False,
            checkpoint_every_n_batches=int(updates),
            log_train_every_n_batches=1,
            num_data_workers=0,
            smoke=True,
        )
        plan["backend_extra"]["samudra_code_dir"] = samudra_author_dir
        plan["backend_extra"]["samudra24_python"] = venv_py
        plan["files"] = {
            CONFIG_FILE: sha256_bytes(render_train_config(plan).encode("utf-8")),
            SCRIPT_FILE: sha256_bytes(render_train_sbatch(plan).encode("utf-8")),
        }
        plan["digest"] = plan_digest(plan)
        return plan

    base_plan = _make_plan(ours_base)
    write_train_run(base_plan)
    (ours_base / "train-state").mkdir(parents=True, exist_ok=True)

    prep_env = dict(os.environ)
    prep_env["PYTHONDONTWRITEBYTECODE"] = "1"
    prep_env["PYTHONNOUSERSITE"] = "1"
    prep_env["PYTHONPATH"] = aimip_src_root
    prep_env["AIMIP_SAMUDRA_CODE"] = samudra_author_dir
    prep_env["AIMIP_SAMUDRA24_PYTHON"] = venv_py
    _run_subprocess_checked(
        [venv_py, "-B", "-s", "-m", "aimip.train_exec", "--smoke-data", str(ours_base)],
        cwd=str(ours_base),
        env=prep_env,
        log_file=ours_base / "parity-prepare-data.log",
        label=f"{model} prepare 2024 OM4 Zarr data",
    )

    smoke_meta_path = ours_base / "train-state" / "smoke-data.json"
    smoke_meta = json.loads(smoke_meta_path.read_text(encoding="utf-8"))
    shared_zarr24_dir = str(smoke_meta.get("zarr24_dir") or "").strip()
    if not shared_zarr24_dir or not samudra.is_valid_samudra24_data_dir(shared_zarr24_dir):
        raise ExecutionError(f"{model}: 2024 OM4 Zarr store missing or incomplete: {shared_zarr24_dir!r}")
    data_source_label = str(smoke_meta.get("zarr24_source") or "synthetic")
    initial_data_sha = _hash_source_tree(Path(shared_zarr24_dir))

    init_ckpt_path = str(base_plan["init"]["checkpoint_path"])
    init_ckpt_sha = str(base_plan["init"]["checkpoint_sha256"])

    # Verify the released checkpoint's wandb_name overrides BEFORE launching either arm.
    verify_proc = subprocess.run(
        [
            venv_py,
            "-B",
            "-s",
            "-m",
            "aimip.train_backends.samudra",
            "--verify-release-overrides",
            init_ckpt_path,
            init_ckpt_sha,
        ],
        cwd=str(ours_base),
        env=prep_env,
        capture_output=True,
        text=True,
    )
    if verify_proc.returncode != 0:
        detail = (verify_proc.stderr or verify_proc.stdout or "").strip()
        raise ConfigError(f"{model}: checkpoint wandb_name verification failed: {detail}")
    ckpt_release_info = json.loads(verify_proc.stdout)
    release_overrides_from_ckpt = dict(ckpt_release_info["overrides"])
    release_wandb_name = str(ckpt_release_info["wandb_name"])
    verified_init_epoch = int(ckpt_release_info["epoch"])
    verified_t_period = int(release_overrides_from_ckpt["epochs"])

    ours_ov = samudra.build_samudra24_aimip_overrides(
        base_plan,
        code_dir=samudra_author_dir,
        zarr24_dir=shared_zarr24_dir,
        zarr_meta=smoke_meta,
        init_epoch=verified_init_epoch,
        init_ckpt_path=init_ckpt_path,
        t_period=verified_t_period,
    )
    author_ov = samudra.build_samudra24_hydra_overrides(
        output_dir=str(out_path / "author" / "exp"),
        nets_dir=str(out_path / "author" / "exp" / "saved_nets"),
        data_dir=shared_zarr24_dir,
        run_name="author-samudra24",
        epochs=verified_init_epoch + 1,
        rand_seed=int(seed),
        n_samples=n_samples,
        n_val=n_val,
        num_workers=0,
        resume_ckpt_path=init_ckpt_path,
        batch_size=int(release_overrides_from_ckpt["batch_size"]),
        lr=None,
        t_period=verified_t_period,
        include_hydra_run_dir=True,
        hydra_run_dir=str(out_path / "author" / "hydra_run"),
    )
    smoke_keys = list(_SAMUDRA_NAMED_RECIPE_REASONS.keys())
    vs_defaults = audit_overrides_against_authors(
        {"aimip": _overrides_to_dict(ours_ov), "author": _overrides_to_dict(author_ov)},
        user_keys=model_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=_SAMUDRA_NAMED_RECIPE_REASONS,
    )
    arm_diff = diff_configs(
        _overrides_to_dict(author_ov),
        _overrides_to_dict(ours_ov),
        user_keys=model_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=_SAMUDRA_NAMED_RECIPE_REASONS,
    )
    combined_unexplained = list(vs_defaults["unexplained"]) + list(arm_diff["unexplained"])
    ours_plan_lr = float(base_plan["schedule"]["lr"])
    config_audit = {
        "diffs": vs_defaults["diffs"],
        "aimip_vs_author_diffs": arm_diff["diffs"],
        "named_differences": vs_defaults["named_differences"],
        "lr_audit": {
            "ours_plan_lr": ours_plan_lr,
            "author_exp_yaml_lr": author_lr,
            "equal_to_authors_yaml": bool(math.isclose(ours_plan_lr, author_lr, rel_tol=1e-12, abs_tol=0.0)),
        },
        "counts": {
            "u": vs_defaults["counts"]["u"],
            "s": vs_defaults["counts"]["s"],
            "x": len(combined_unexplained),
        },
        "unexplained": combined_unexplained,
    }

    shared_state = {"init_epoch": verified_init_epoch}

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path

        if arm_name == "aimip":
            if rep is None:
                arm_dir = ours_base
                arm_plan = base_plan
            else:
                arm_dir = prefix / "ours"
                arm_plan = _make_plan(arm_dir)
                write_train_run(arm_plan)
                (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(smoke_meta_path, arm_dir / "train-state" / "smoke-data.json")

            argv, ov_env = samudra.trainer_argv(arm_plan, 1)
            run_env = dict(det_env)
            for k, v in ov_env.items():
                if k == "PYTHONPATH" and run_env.get("PYTHONPATH"):
                    run_env[k] = os.pathsep.join([run_env["PYTHONPATH"], v])
                else:
                    run_env[k] = v
            run_env["AIMIP_SAMUDRA_CODE"] = samudra_author_dir
            run_env["AIMIP_SAMUDRA24_PYTHON"] = venv_py
            run_env["AIMIP_SAMUDRA_DATA_DIR"] = shared_zarr24_dir
            _trim_cuda_visible_devices(run_env, gpus)
            _run_subprocess_checked(
                argv,
                cwd=str(arm_dir),
                env=run_env,
                log_file=arm_dir / "parity-aimip-console.log",
                label=f"{model} aimip arm",
            )
            if _hash_source_tree(Path(shared_zarr24_dir)) != initial_data_sha:
                raise ExecutionError(f"{model}: shared 2024 OM4 Zarr store changed during aimip arm.")

            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            if init_doc.get("init_epoch") is not None:
                shared_state["init_epoch"] = int(init_doc["init_epoch"])
            ckpt_path = arm_dir / "train" / "training_checkpoints" / "ckpt.tar"
            if not ckpt_path.is_file():
                raise ExecutionError(f"{model}: aimip arm produced no restart checkpoint: {ckpt_path}")
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": init_doc.get("frozen") or {},
                "initial_opt_step": init_doc.get("initial_opt_step"),
                "determinism_flags": init_doc.get("determinism_flags"),
                "environment_shims": init_doc.get("environment_shims") or [],
                "losses": _parse_geoarches_aimip_losses(arm_dir / "train" / "out.log", updates),
                "ckpt_path": str(ckpt_path),
                "python": venv_py,
            }

        # Authors' arm: plain `python -B -s <Samudra@85474ae6>/submitit_hydra.py compute=local exp=...`.
        author_root = prefix / "author"
        author_exp = author_root / "exp"
        author_nets = author_exp / "saved_nets"
        author_hydra_run = author_root / "hydra_run"
        author_exp.mkdir(parents=True, exist_ok=True)
        author_nets.mkdir(parents=True, exist_ok=True)

        target_epoch = int(shared_state["init_epoch"]) + 1
        overrides = (
            list(author_ov)
            if (rep is None and target_epoch == verified_init_epoch + 1)
            else samudra.build_samudra24_hydra_overrides(
                output_dir=str(author_exp),
                nets_dir=str(author_nets),
                data_dir=shared_zarr24_dir,
                run_name="author-samudra24",
                epochs=target_epoch,
                rand_seed=int(seed),
                n_samples=n_samples,
                n_val=n_val,
                num_workers=0,
                resume_ckpt_path=init_ckpt_path,
                batch_size=int(release_overrides_from_ckpt["batch_size"]),
                lr=None,
                t_period=verified_t_period,
                include_hydra_run_dir=True,
                hydra_run_dir=str(author_hydra_run),
            )
        )
        sc_dir = str((out_path / ".parity-det").resolve())
        author_env = dict(det_env)
        author_env["PYTHONPATH"] = os.pathsep.join(
            [sc_dir, samudra_author_dir, os.path.join(samudra_author_dir, "src")]
        )
        author_env["PYTHONNOUSERSITE"] = "1"
        author_env["PYTHONSAFEPATH"] = "1"
        author_env["BASE_OE_DIR"] = str(author_root)
        author_env["RANK"] = "0"
        author_env["LOCAL_RANK"] = "0"
        author_env["WORLD_SIZE"] = "1"
        author_env["MASTER_ADDR"] = "127.0.0.1"
        author_env["MASTER_PORT"] = str(samudra._pick_free_port())
        author_env["WANDB_MODE"] = "disabled"
        author_env["AIMIP_PARITY_SAMUDRA_LOG"] = str(author_root / "parity-losses.jsonl")
        author_env["AIMIP_PARITY_SAMUDRA_INIT"] = str(author_root / "initial.json")
        _trim_cuda_visible_devices(author_env, gpus)

        cmd = _build_samudra_author_cmd(venv_py, samudra_author_dir, overrides)
        _run_subprocess_checked(
            cmd,
            cwd=samudra_author_dir,
            env=author_env,
            log_file=author_root / "parity-author-console.log",
            label=f"{model} authors' submitit_hydra.py arm",
        )
        if _hash_source_tree(Path(shared_zarr24_dir)) != initial_data_sha:
            raise ExecutionError(f"{model}: shared 2024 OM4 Zarr store changed during authors' arm.")

        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        saved_pts = sorted(author_nets.glob(f"convnextunet_epoch_{target_epoch}_*.pt"))
        if not saved_pts:
            saved_pts = sorted(author_nets.glob("convnextunet_epoch_*.pt"))
        if not saved_pts:
            raise ExecutionError(f"{model}: authors' submitit_hydra.py arm produced no checkpoint in {author_nets}")
        author_ckpt = saved_pts[-1]
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": init_doc.get("frozen") or {},
            "initial_opt_step": init_doc.get("initial_opt_step"),
            "determinism_flags": init_doc.get("determinism_flags"),
            "environment_shims": init_doc.get("environment_shims") or [],
            "losses": _parse_geoarches_author_losses(author_root / "parity-losses.jsonl", updates),
            "ckpt_path": str(author_ckpt),
            "python": venv_py,
        }

    meta = {
        "author_source": samudra_author_dir,
        "author_source_verification": source_proof,
        "author_python": venv_py,
        "author_config": str(cfg_file),
        "verified_author_config_sha256": cfg_sha,
        "shared_data_file": shared_zarr24_dir,
        "shared_data_source": data_source_label,
        "shared_data_sha256": {os.path.basename(shared_zarr24_dir): initial_data_sha},
        "release_wandb_name": release_wandb_name,
        "release_overrides_from_checkpoint": release_overrides_from_ckpt,
        "environment_shims": [
            "OM4_wetmask(wetmask) and Grid_New.nc(area_C) materialized verbatim from OM4 coordinates identically in both arms",
            "single-GPU env:// DDP (RANK=0, WORLD_SIZE=1) supplied identically in both arms for init_distributed_mode",
        ],
    }
    return _live_runner, config_audit, meta


# ----------------------------------------------------------------------------- train-reference staging & ACE live runner

_ACE_PARITY_MODELS: frozenset[str] = frozenset(
    {"ace2-era5", "ace2-som", "ace2-shield", "ace2s-shield-plus", "hiro-acev2", "ace2s", "hiro-ace", "samudrace-cm4"}
)
_ACE_SHIELD_RELEASE_SHA256 = "4d11bf3ceb714d2c0ca971a5a7c1304efeab01f70edfe8a318e7816af0fbab25"
_ACE_ERA5_DONOR_SHA256 = "0e2522df5a8db087f18bcebea6e88277cea7c3b71892b868c427aca27673edc2"


def _resolve_train_ref_root(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir).resolve() / "train-references"
    env_data = (os.environ.get("AIMIP_DATA") or "").strip()
    if env_data:
        return Path(env_data).resolve() / "train-references"
    from .registry import resolve_data_dir

    return Path(resolve_data_dir(None)).resolve() / "train-references"


def _safe_extract_tar_gz(archive_file: Path, dest_dir: Path) -> Path:
    """Safely unpack a pinned tar.gz archive, accepting only relative in-tree symlinks.

    Refuses path traversal, absolute or escaping symlinks (including multi-hop chains),
    hardlinks, and device/special files.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    root_real = dest_dir.resolve()
    top_dirs: set[str] = set()
    with tarfile.open(archive_file, "r:gz") as tf:
        members = tf.getmembers()
        symlink_paths: set[str] = set()
        for m in members:
            if m.islnk():
                raise ValidationError(f"Refusing hardlink in train-reference archive: {m.name}")
            if m.isdev() or m.ischr() or m.isblk() or m.isfifo():
                raise ValidationError(f"Refusing device/special file in train-reference archive: {m.name}")
            if not (m.isdir() or m.isfile() or m.issym()):
                raise ValidationError(f"Refusing unsupported entry type in train-reference archive: {m.name}")
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise ValidationError(f"Refusing unsafe path in train-reference archive: {m.name}")
            target = Path(os.path.normpath(str(root_real / m.name)))
            if target != root_real and not str(target).startswith(str(root_real) + os.sep):
                raise ValidationError(f"Archive path escapes destination: {m.name}")
            parts = Path(m.name).parts
            if parts:
                top_dirs.add(parts[0])
            if m.issym():
                symlink_paths.add(os.path.normpath(m.name))

        contain_root = root_real
        if len(top_dirs) == 1:
            only_top = next(iter(top_dirs))
            if any(len(Path(m.name).parts) > 1 or (m.isdir() and Path(m.name).parts == (only_top,)) for m in members):
                contain_root = Path(os.path.normpath(str(root_real / only_top)))

        for m in members:
            norm_parts = Path(os.path.normpath(m.name)).parts
            for idx in range(1, len(norm_parts)):
                prefix = os.path.normpath(os.path.join(*norm_parts[:idx]))
                if prefix in symlink_paths:
                    raise ValidationError(f"Refusing archive entry traversing symlink prefix: {m.name}")
            if m.issym():
                link_target = m.linkname
                if not link_target or os.path.isabs(link_target) or link_target.startswith("/"):
                    raise ValidationError(
                        f"Refusing absolute symlink in train-reference archive: {m.name} -> {link_target}"
                    )
                link_path = Path(os.path.normpath(str(root_real / m.name)))
                resolved_target = Path(os.path.normpath(os.path.join(str(link_path.parent), link_target)))
                if resolved_target != contain_root and not str(resolved_target).startswith(str(contain_root) + os.sep):
                    raise ValidationError(
                        f"Refusing escaping symlink in train-reference archive: {m.name} -> {link_target}"
                    )

        # Extract directories first, regular files second, and relative symlinks last so writes never traverse links.
        for m in members:
            if m.isdir():
                (root_real / m.name).mkdir(parents=True, exist_ok=True)
        for m in members:
            if m.isfile():
                out_f = root_real / m.name
                out_f.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is not None:
                    with src, open(out_f, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        created_links: list[tuple[Path, str]] = []
        for m in members:
            if m.issym():
                out_l = root_real / m.name
                out_l.parent.mkdir(parents=True, exist_ok=True)
                if out_l.exists() or out_l.is_symlink():
                    out_l.unlink()
                os.symlink(m.linkname, out_l)
                created_links.append((out_l, m.linkname))

        # Re-verify resolved targets on disk to block multi-hop symlink chains escaping contain_root.
        contain_real = contain_root.resolve()
        for out_l, link_target in created_links:
            try:
                final_target = out_l.resolve()
            except (OSError, RuntimeError) as exc:
                raise ValidationError(
                    f"Refusing unresolvable symlink in train-reference archive: {out_l.name} -> {link_target}: {exc}"
                ) from exc
            if final_target != contain_real and not str(final_target).startswith(str(contain_real) + os.sep):
                raise ValidationError(
                    f"Refusing escaping symlink chain in train-reference archive: {out_l.name} -> {link_target}"
                )
    if len(top_dirs) == 1:
        only = root_real / next(iter(top_dirs))
        if only.is_dir():
            return only
    return root_real


def _hash_source_tree(root: Path) -> str:
    """Compute a deterministic SHA-256 manifest digest over all regular files and relative in-tree symlinks in *root*."""
    resolved = Path(root).resolve()
    if not resolved.is_dir() or Path(root).is_symlink():
        raise ValidationError(f"Source tree missing or symlinked: {root}")
    root_str = str(resolved)

    def _record_in_tree_symlink(full: str) -> str:
        link_target = os.readlink(full)
        if not link_target or os.path.isabs(link_target):
            raise ValidationError(f"Refusing absolute symlink inside source tree: {full} -> {link_target}")
        dest = Path(os.path.join(os.path.dirname(full), link_target)).resolve()
        if dest != resolved and not str(dest).startswith(root_str + os.sep):
            raise ValidationError(f"Refusing escaping symlink inside source tree: {full} -> {link_target}")
        rel = os.path.relpath(full, root_str).replace(os.sep, "/")
        return f"{rel}\0LINK:{link_target}\n"

    records: list[str] = []
    for dirpath, dirs, files in os.walk(resolved, followlinks=False):
        kept_dirs: list[str] = []
        for d in sorted(d for d in dirs if d not in (".git", "__pycache__")):
            dp = os.path.join(dirpath, d)
            if os.path.islink(dp):
                records.append(_record_in_tree_symlink(dp))
            else:
                kept_dirs.append(d)
        dirs[:] = kept_dirs
        for fname in sorted(files):
            if fname.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(dirpath, fname)
            if os.path.islink(full):
                records.append(_record_in_tree_symlink(full))
                continue
            rel = os.path.relpath(full, root_str).replace(os.sep, "/")
            records.append(f"{rel}\0{sha256_file(full)}\n")
    if not records:
        raise ValidationError(f"Source tree contains no regular files: {root}")
    return hashlib.sha256("".join(sorted(records)).encode("utf-8")).hexdigest()


def _verify_pinned_commit_source_tree(
    model: str,
    source_dir: Path,
    model_ref: dict[str, Any],
) -> dict[str, Any]:
    """Prove *source_dir* matches the pinned commit in *model_ref* via fetch receipt + tree SHA-256 or clean .git HEAD.

    Fails closed (`ValidationError`) if neither proof is present or verified.
    """
    src = model_ref["source"]
    repo = str(src.get("repo") or "")
    pinned_ref = str(src.get("ref") or "")
    pinned_arch = str(src.get("archive_sha256") or "")
    if not _COMMIT40_RE.match(pinned_ref) or not _SHA256_RE.match(pinned_arch):
        raise ValidationError(f"{model}: train_reference must pin a 40-hex commit ref and 64-hex archive_sha256.")
    if not source_dir.is_dir() or source_dir.is_symlink():
        raise ValidationError(f"{model}: author source directory missing or symlinked: {source_dir}")

    resolved = source_dir.resolve()
    tree_fmt = str(src.get("tree_sha256_format") or "rel-nul-sha256")
    if tree_fmt == "sha256sum":
        from .safe_pickle import compute_sha256sum_tree_digest

        live_tree_sha, _ = compute_sha256sum_tree_digest(
            str(resolved), label=f"{model} author source tree", allow_in_tree_symlinks=True
        )
    elif tree_fmt == "arches-tree":
        from .setup_data import compute_arches_tree_digest

        # Upstream ArchesClimate-SSP@06ce82dc ships three in-tree relative symlinks under configs/module/;
        # verify every symlink stays strictly inside the tree root before hashing (relpath, LINK:target).
        root_str = str(resolved)
        for dirpath, dirs, files in os.walk(root_str, followlinks=False):
            for name in (*dirs, *files):
                full = os.path.join(dirpath, name)
                if os.path.islink(full):
                    link_target = os.readlink(full)
                    if os.path.isabs(link_target):
                        raise ValidationError(f"{model}: refusing absolute symlink inside source tree: {full} -> {link_target}")
                    dest = Path(os.path.join(dirpath, link_target)).resolve()
                    if dest != resolved and not str(dest).startswith(root_str + os.sep):
                        raise ValidationError(f"{model}: refusing escaping symlink inside source tree: {full} -> {link_target}")
        live_tree_sha, _ = compute_arches_tree_digest(root_str)
    elif tree_fmt == "rel-nul-sha256":
        live_tree_sha = _hash_source_tree(resolved)
    else:
        raise ValidationError(f"{model}: unsupported source.tree_sha256_format: {tree_fmt!r}")

    pinned_tree_sha = src.get("tree_sha256")
    if pinned_tree_sha is not None:
        if not _SHA256_RE.match(str(pinned_tree_sha)):
            raise ValidationError(f"{model}: invalid source.tree_sha256 in train_reference: {pinned_tree_sha!r}")
        if live_tree_sha != str(pinned_tree_sha):
            raise ValidationError(
                f"{model}: author source tree at {resolved} does not match pinned {repo}@{pinned_ref} "
                f"(tree sha256 {live_tree_sha} != pinned {pinned_tree_sha}, format={tree_fmt})."
            )
        return {
            "method": "pinned-tree-sha256",
            "repo": repo,
            "ref": pinned_ref,
            "archive_sha256": pinned_arch,
            "source_tree_sha256": live_tree_sha,
            "tree_sha256_format": tree_fmt,
        }

    receipt_tree_sha = _hash_source_tree(resolved) if tree_fmt != "rel-nul-sha256" else live_tree_sha
    receipt_path = resolved.parent / "reference-receipt.json"
    if receipt_path.is_file() and not receipt_path.is_symlink():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationError(f"{model}: unreadable reference-receipt.json at {receipt_path}: {exc}") from exc
        rec_src = receipt.get("source_dir")
        rec_tree = receipt.get("source_tree_sha256")
        if (
            receipt.get("model") == model
            and receipt.get("ref") == pinned_ref
            and receipt.get("archive_sha256") == pinned_arch
            and isinstance(rec_src, str)
            and Path(rec_src).resolve() == resolved
            and isinstance(rec_tree, str)
            and _SHA256_RE.match(rec_tree)
        ):
            if rec_tree != receipt_tree_sha:
                raise ValidationError(
                    f"{model}: staged author source tree at {resolved} was modified after fetch "
                    f"(tree sha256 {receipt_tree_sha} != receipt {rec_tree})."
                )
            return {
                "method": "fetch-receipt+tree-sha256",
                "repo": repo,
                "ref": pinned_ref,
                "archive_sha256": pinned_arch,
                "source_tree_sha256": receipt_tree_sha,
            }

    if (resolved / ".git").exists():
        head_proc = subprocess.run(
            ["git", "-C", str(resolved), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if head_proc.returncode == 0:
            head_sha = head_proc.stdout.strip()
            if head_sha != pinned_ref:
                raise ValidationError(
                    f"{model}: git checkout at {resolved} is at {head_sha!r}, expected pinned {pinned_ref!r}."
                )
            st_proc = subprocess.run(
                ["git", "-C", str(resolved), "status", "--porcelain"],
                capture_output=True,
                text=True,
            )
            if st_proc.returncode != 0 or st_proc.stdout.strip():
                raise ValidationError(
                    f"{model}: git checkout at {resolved} is dirty; refusing unverified local modifications."
                )
            return {
                "method": "git-head-clean",
                "repo": repo,
                "ref": pinned_ref,
                "source_tree_sha256": live_tree_sha,
            }

    raise ValidationError(
        f"{model}: cannot prove {resolved} matches pinned {repo}@{pinned_ref} "
        f"(no matching reference-receipt.json with verified source_tree_sha256 and no clean .git checkout at HEAD={pinned_ref}); "
        f"run `aimip train parity {model} --fetch-reference` on a login node."
    )


def fetch_train_reference(
    model: str,
    *,
    data_dir: str | Path | None = None,
    archive_path: str | Path | None = None,
    references_path: str | Path | None = None,
) -> dict[str, Any]:
    """Download (or verify local) pinned authors' archive, check archive_sha256, and unpack into
    `$AIMIP_DATA/train-references/<model>/`."""
    model_ref = get_train_reference(model, path=references_path)
    src = model_ref["source"]
    ref_sha = str(src.get("ref") or "")
    expected_arch_sha = src.get("archive_sha256")
    if not _COMMIT40_RE.match(ref_sha):
        raise ValidationError(f"{model}: train_reference.source.ref must be a 40-hex commit to fetch (got {ref_sha!r}).")
    if not expected_arch_sha or not _SHA256_RE.match(str(expected_arch_sha)):
        raise ValidationError(f"{model}: train_reference.source.archive_sha256 is null/invalid (fail closed).")

    import http.client
    import urllib.error
    from .errors import AimipError

    ref_root = _resolve_train_ref_root(data_dir) / model
    url = f"https://github.com/{src['repo']}/archive/{ref_sha}.tar.gz"
    tmp_arch: Path | None = None
    try:
        ref_root.mkdir(parents=True, exist_ok=True)
        try:
            if archive_path is not None:
                arch_file = Path(archive_path).resolve()
                if not arch_file.is_file():
                    raise ConfigError(f"Local archive not found: {archive_path}", field="author_source")
            else:
                fd, tmp_name = tempfile.mkstemp(prefix=f".ref-{model}-", suffix=".tar.gz", dir=str(ref_root))
                os.close(fd)
                tmp_arch = Path(tmp_name)
                urllib.request.urlretrieve(url, str(tmp_arch))
                arch_file = tmp_arch

            got_sha = sha256_file(str(arch_file))
            if got_sha != expected_arch_sha:
                raise ValidationError(
                    f"{model}: train-reference archive SHA-256 mismatch for {url}: "
                    f"got {got_sha}, expected {expected_arch_sha}."
                )

            staging = Path(tempfile.mkdtemp(prefix=f".unpack-{model}-", dir=str(ref_root)))
            try:
                unpacked_root = _safe_extract_tar_gz(arch_file, staging)
                target_src = ref_root / "source"
                if target_src.exists():
                    shutil.rmtree(target_src)
                shutil.move(str(unpacked_root), str(target_src))
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        finally:
            if tmp_arch is not None and tmp_arch.exists():
                tmp_arch.unlink()

        cfg_path = model_ref["config"].get("path")
        cfg_sha = model_ref["config"].get("sha256")
        resolved_cfg: str | None = None
        if cfg_path:
            cand = ref_root / "source" / cfg_path
            if cand.is_file():
                head_bytes = cand.read_bytes()[:256]
                if head_bytes.startswith(b"version https://git-lfs.github.com/spec/v1"):
                    ptr_text = cand.read_text(encoding="utf-8", errors="replace")
                    ptr_oid = None
                    for line in ptr_text.splitlines():
                        if line.startswith("oid sha256:"):
                            ptr_oid = line.split("oid sha256:", 1)[1].strip()
                            break
                    if cfg_sha and ptr_oid != cfg_sha:
                        raise ValidationError(
                            f"{model}: Git LFS pointer OID mismatch at {cand}: got {ptr_oid}, expected {cfg_sha}."
                        )
                    # Fetch the LFS object into ref_root/lfs/ without mutating ref_root/source (preserves source_tree_sha256).
                    lfs_dest = ref_root / "lfs" / cfg_path
                    lfs_dest.parent.mkdir(parents=True, exist_ok=True)
                    lfs_url = f"https://media.githubusercontent.com/media/{src['repo']}/{ref_sha}/{cfg_path}"
                    fd_lfs, tmp_lfs_name = tempfile.mkstemp(prefix=f".lfs-{model}-", dir=str(lfs_dest.parent))
                    os.close(fd_lfs)
                    try:
                        urllib.request.urlretrieve(lfs_url, tmp_lfs_name)
                        got_cfg_sha = sha256_file(tmp_lfs_name)
                        if cfg_sha and got_cfg_sha != cfg_sha:
                            raise ValidationError(
                                f"{model}: fetched Git LFS config SHA-256 mismatch from {lfs_url}: "
                                f"got {got_cfg_sha}, expected {cfg_sha}."
                            )
                        os.chmod(tmp_lfs_name, 0o644)
                        os.replace(tmp_lfs_name, lfs_dest)
                    finally:
                        if os.path.exists(tmp_lfs_name):
                            os.unlink(tmp_lfs_name)
                    resolved_cfg = str(lfs_dest)
                else:
                    got_cfg_sha = sha256_file(str(cand))
                    if cfg_sha and got_cfg_sha != cfg_sha:
                        raise ValidationError(
                            f"{model}: unpacked config SHA-256 mismatch at {cand}: got {got_cfg_sha}, expected {cfg_sha}."
                        )
                    resolved_cfg = str(cand)

        source_tree_sha = _hash_source_tree(ref_root / "source")
        receipt = {
            "model": model,
            "repo": src["repo"],
            "ref": ref_sha,
            "archive_sha256": expected_arch_sha,
            "source_dir": str(ref_root / "source"),
            "source_tree_sha256": source_tree_sha,
            "config_path": resolved_cfg,
            "url": url,
        }
        _write_json_atomic(ref_root / "reference-receipt.json", receipt)
        return receipt
    except AimipError:
        raise
    except (OSError, urllib.error.URLError, tarfile.TarError, http.client.HTTPException) as exc:
        raise ExecutionError(f"{model}: cannot stage training reference into {ref_root}: {exc}") from exc


def fingerprint_release_package_overlay(
    overlay_dir: str | Path,
    *,
    package_name: str,
    package_version: str,
) -> dict[str, Any]:
    """Identify an installed released-package overlay by its dist-info METADATA and SHA-256 of installed files."""
    root = Path(overlay_dir).resolve()
    if not root.is_dir():
        raise ValidationError(f"Release-package overlay directory not found: {overlay_dir}")

    dist_info_name = f"{package_name}-{package_version}.dist-info"
    dist_info = root / dist_info_name
    if not dist_info.is_dir():
        raise ValidationError(
            f"Release-package overlay {root} is missing expected {dist_info_name} (fail closed)."
        )
    meta_file = dist_info / "METADATA"
    if not meta_file.is_file():
        raise ValidationError(f"Release-package overlay {dist_info} is missing METADATA.")

    meta_name = None
    meta_ver = None
    for line in meta_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("Name:") and meta_name is None:
            meta_name = line.split(":", 1)[1].strip()
        elif line.startswith("Version:") and meta_ver is None:
            meta_ver = line.split(":", 1)[1].strip()
    if (meta_name or "").lower() != package_name.lower() or meta_ver != package_version:
        raise ValidationError(
            f"Overlay {dist_info} METADATA mismatch: got {meta_name}=={meta_ver}, "
            f"expected {package_name}=={package_version}."
        )

    pkg_dir = root / package_name
    if not pkg_dir.is_dir():
        raise ValidationError(f"Release-package overlay {root} is missing package directory {package_name}/.")

    records: list[str] = []
    for sub in (pkg_dir, dist_info):
        for dirpath, dirs, files in os.walk(sub, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for d in dirs:
                if os.path.islink(os.path.join(dirpath, d)):
                    raise ValidationError(f"Symlink refused in release-package overlay: {os.path.join(dirpath, d)}")
            for fname in sorted(files):
                if fname.endswith((".pyc", ".pyo")):
                    continue
                full = os.path.join(dirpath, fname)
                if os.path.islink(full):
                    raise ValidationError(f"Symlink refused in release-package overlay: {full}")
                rel = os.path.relpath(full, str(root)).replace(os.sep, "/")
                records.append(f"{rel}\0{sha256_file(full)}\n")
    if not records:
        raise ValidationError(f"Release-package overlay {root} contains no regular files.")
    tree_sha = hashlib.sha256("".join(sorted(records)).encode("utf-8")).hexdigest()
    return {
        "pin_kind": "release-package",
        "label": "authors' release, not commit",
        "package": f"{package_name}=={package_version}",
        "overlay_dir": str(root),
        "dist_info": dist_info_name,
        "tree_sha256": tree_sha,
        "file_count": len(records),
    }


def _resolve_author_source_and_config(
    model: str,
    model_ref: dict[str, Any],
    *,
    author_source: str | None,
    author_config: str | None,
    data_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Honour explicit `--author-source`/`--author-config`, falling back to overlay or `$AIMIP_DATA/train-references/<model>/`."""
    staged_src: Path | None = None
    src_spec = model_ref["source"]
    if author_source is not None:
        staged_src = Path(author_source).resolve()
        if not staged_src.is_dir():
            raise ConfigError(f"{model}: --author-source directory not found: {author_source}", field="author_source")
    else:
        if src_spec.get("pin_kind") == "release-package" and src_spec.get("package_version") == "2026.10.0":
            for cand_raw in (
                os.environ.get("AIMIP_FME_2026_10_OVERLAY"),
                os.path.join(os.environ.get("AIMIP_HOME") or "/opt/aimip", "overlay-fme-2026.10.0"),
            ):
                if cand_raw and Path(cand_raw).is_dir():
                    staged_src = Path(cand_raw).resolve()
                    break
        if staged_src is None:
            try:
                cand = _resolve_train_ref_root(data_dir) / model / "source"
                if cand.is_dir():
                    staged_src = cand
            except Exception:
                staged_src = None
    if staged_src is None:
        raise ConfigError(
            f"{model}: pass --author-source DIR (or stage via `aimip train parity {model} --fetch-reference`).",
            field="author_source",
        )

    staged_cfg: Path | None = None
    if author_config is not None:
        staged_cfg = Path(author_config).resolve()
        if not staged_cfg.is_file():
            raise ConfigError(f"{model}: --author-config file not found: {author_config}", field="author_config")
    else:
        rel_cfg = model_ref["config"].get("path")
        if rel_cfg:
            cand_cfg = staged_src / rel_cfg
            if cand_cfg.is_file():
                staged_cfg = cand_cfg
    if staged_cfg is None:
        raise ConfigError(
            f"{model}: pass --author-config PATH (not found under {staged_src}).",
            field="author_config",
        )

    pinned_cfg_sha = model_ref["config"].get("sha256")
    if not pinned_cfg_sha:
        raise ValidationError(f"{model}: train_reference.config.sha256 is null (fail closed).")
    got_cfg_sha = sha256_file(str(staged_cfg))
    if got_cfg_sha != pinned_cfg_sha:
        raise ValidationError(
            f"{model}: author config SHA-256 mismatch at {staged_cfg}: got {got_cfg_sha}, expected {pinned_cfg_sha}."
        )
    return staged_src, staged_cfg


def _parse_fme_smoke_updates(log_path: str | Path, updates: int) -> tuple[list[float], list[Any]]:
    """Parse exact `AIMIP_SMOKE_UPDATE` hex losses and optional `batch_time` records from an FME `out.log`."""
    p = Path(log_path)
    if not p.is_file():
        raise ExecutionError(f"FME training log missing: {p}")
    losses: list[float] = []
    batch_times: list[Any] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        _, marker, payload = line.partition("AIMIP_SMOKE_UPDATE ")
        if not marker:
            continue
        rec = json.loads(payload)
        if type(rec.get("step")) is not int or rec["step"] != len(losses) + 1:
            raise ExecutionError(f"Unexpected optimizer step in {p}: {rec!r}")
        val = float.fromhex(str(rec["loss_hex"]))
        if not math.isfinite(val) or val.hex() != str(rec["loss_hex"]):
            raise ExecutionError(f"Invalid hex loss in {p}: {rec!r}")
        losses.append(val)
        batch_times.append(rec.get("batch_time"))
    if len(losses) != int(updates):
        raise ExecutionError(f"Expected {updates} AIMIP_SMOKE_UPDATE records in {p}, found {len(losses)}.")
    return losses, batch_times


def _parse_fme_smoke_losses(log_path: str | Path, updates: int) -> list[float]:
    """Parse exact `AIMIP_SMOKE_UPDATE` hex losses from an FME `out.log`."""
    losses, _ = _parse_fme_smoke_updates(log_path, updates)
    return losses


_ACE_FRESH_INIT_SCRIPT = """
import copy, dataclasses, json, os, sys, yaml, torch, dacite, fme
from pathlib import Path
from fme.ace.train.train_config import TrainBuilders, TrainConfig
from fme.core.device import force_cpu
from fme.core.distributed.distributed import Distributed
from fme.core.rand import set_seed

spec = json.loads(sys.stdin.read())
src = Path(spec["author_source"]).resolve()
if Path(fme.__file__).resolve().parent != src / "fme":
    raise SystemExit(f"Fresh init imported wrong fme: {fme.__file__} (expected {src}/fme)")
raw = yaml.safe_load(Path(spec["init_yaml"]).read_text(encoding="utf-8"))
with force_cpu(), Distributed.context():
    cfg = dacite.from_dict(TrainConfig, raw, config=dacite.Config(strict=True))
    ds = TrainBuilders(cfg).get_train_data()
    set_seed(int(spec["seed"]))
    stepper = cfg.stepper.get_stepper(ds.dataset_info)
    torch.save({"stepper": stepper.get_state()}, spec["out_ckpt"])
"""

_ACE_GRAPH_NORMALIZE_SCRIPT = """
import copy, dataclasses, json, sys, torch, yaml
from pathlib import Path
from fme.ace.stepper.single_module import SingleModuleStepperConfig, StepperConfig, load_stepper_config
from fme.core.device import force_cpu
from fme.core.normalizer import StandardNormalizer
from fme.core.registry.module import ModuleSelector

STEPPER_TRAINING_KEYS = ("loss", "train_n_forward_steps", "n_ensemble", "optimize_last_step_only", "parameter_init")
spec = json.loads(sys.stdin.read())
def _inner_step(step_node):
    while isinstance(step_node.get("config"), dict) and "wrapped_step" in step_node["config"]:
        step_node = step_node["config"]["wrapped_step"]
    return step_node

def _plain_norm_dict(norm_state):
    return {
        "means": {str(k): float(v.item() if hasattr(v, "item") else v) for k, v in norm_state["means"].items()},
        "stds": {str(k): float(v.item() if hasattr(v, "item") else v) for k, v in norm_state["stds"].items()},
    }

def norm(graph):
    resolved = StepperConfig.from_state(copy.deepcopy(graph)).as_loaded_dict()
    inner = _inner_step(resolved["step"])
    if inner.get("type") == "single_module":
        b = inner["config"]["builder"]
        b["config"] = dataclasses.asdict(ModuleSelector(**b).module_config)
    return resolved

def _find_diffs(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                out.append(f"{prefix}/{k}")
            else:
                out.extend(_find_diffs(a[k], b[k], f"{prefix}/{k}"))
        return out
    if a != b:
        return [prefix or "/"]
    return []

paper = yaml.safe_load(Path(spec["author_config"]).read_text(encoding="utf-8"))
with force_cpu():
    graph = load_stepper_config(spec["checkpoint"]).as_loaded_dict()
    donor_cfg = _inner_step(graph["step"])["config"]
    paper_stepper = copy.deepcopy(paper["stepper"])
    is_legacy_flat = "step" not in paper_stepper
    if is_legacy_flat:
        ckpt_stepper = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)["stepper"]
        ckpt_norm = ckpt_stepper.get("normalizer")
        ckpt_loss_norm = ckpt_stepper.get("loss_normalizer") or ckpt_norm
        if ckpt_norm is None:
            ckpt_norm = donor_cfg["normalization"]["network"]
            ckpt_loss_norm = donor_cfg["normalization"].get("residual") or ckpt_norm
        net_norm_dict = _plain_norm_dict(ckpt_norm)
        loss_norm_dict = _plain_norm_dict(ckpt_loss_norm)
        paper_stepper["normalization"] = copy.deepcopy(net_norm_dict)
        if "residual_normalization" in paper_stepper or "loss_normalization" in paper_stepper:
            paper_stepper.pop("residual_normalization", None)
            paper_stepper["loss_normalization"] = copy.deepcopy(loss_norm_dict)
        upgraded = SingleModuleStepperConfig.from_state(copy.deepcopy(paper_stepper)).to_stepper_config(
            StandardNormalizer.from_state(net_norm_dict),
            StandardNormalizer.from_state(loss_norm_dict),
        ).as_loaded_dict()
        diffs = _find_diffs(norm(upgraded), norm(graph))
    else:
        _inner_step(paper_stepper["step"])["config"]["normalization"] = copy.deepcopy(donor_cfg["normalization"])
        # fme <= 2026.1 keeps the training settings inside `stepper:`; they are not part of the architecture.
        graph_only = {k: v for k, v in paper_stepper.items() if k not in STEPPER_TRAINING_KEYS}
        diffs = _find_diffs(norm(graph_only), norm(graph))
print(json.dumps({
    "equal": len(diffs) == 0,
    "diff": diffs[:15],
    "paper_stepper": paper_stepper,
    "legacy_flat_stepper": is_legacy_flat,
    "stepper_training_keys": sorted(k for k in paper_stepper if k in STEPPER_TRAINING_KEYS),
}))
"""

_COUPLED_GRAPH_NORMALIZE_SCRIPT = """
import copy, dataclasses, json, sys, torch, yaml
from pathlib import Path
from fme.core.device import force_cpu
from fme.core.registry.module import ModuleSelector
from fme.coupled.stepper import CoupledStepperConfig

spec = json.loads(sys.stdin.read())
def _inner_step(step_node):
    while isinstance(step_node.get("config"), dict) and "wrapped_step" in step_node["config"]:
        step_node = step_node["config"]["wrapped_step"]
    return step_node

def norm(graph):
    resolved = CoupledStepperConfig.from_state(copy.deepcopy(graph)).get_state()
    for realm in ("ocean", "atmosphere"):
        inner = _inner_step(resolved[realm]["stepper"]["step"])
        if inner.get("type") == "single_module":
            b = inner["config"]["builder"]
            b["config"] = dataclasses.asdict(ModuleSelector(**b).module_config)
    return resolved

def _find_diffs(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                out.append(f"{prefix}/{k}")
            else:
                out.extend(_find_diffs(a[k], b[k], f"{prefix}/{k}"))
        return out
    if a != b:
        return [prefix or "/"]
    return []

paper = yaml.safe_load(Path(spec["author_config"]).read_text(encoding="utf-8"))
with force_cpu():
    ckpt_state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)["stepper"]
    graph = CoupledStepperConfig.from_state(ckpt_state["config"]).get_state()
    paper_stepper = copy.deepcopy(paper["stepper"])
    for realm in ("ocean", "atmosphere"):
        donor_cfg = _inner_step(graph[realm]["stepper"]["step"])["config"]
        _inner_step(paper_stepper[realm]["stepper"]["step"])["config"]["normalization"] = copy.deepcopy(
            donor_cfg["normalization"]
        )
    ofp_inherited = False
    if "ocean_fraction_prediction" not in paper_stepper and graph.get("ocean_fraction_prediction") is not None:
        paper_stepper["ocean_fraction_prediction"] = copy.deepcopy(graph["ocean_fraction_prediction"])
        ofp_inherited = True
    diffs = _find_diffs(norm(paper_stepper), norm(graph))
print(json.dumps({
    "equal": len(diffs) == 0,
    "diff": diffs[:15],
    "paper_stepper": paper_stepper,
    "ocean_fraction_prediction_inherited": ofp_inherited,
}))
"""


def _resolve_fme_pythonpath(src_dir: Path, *, model: str) -> tuple[Path, bool]:
    """Return `(fme_import_root, is_legacy_layout)` for modern `<repo>/fme/` or 2024 `<repo>/fme/fme/` trees."""
    if (src_dir / "fme" / "__init__.py").is_file():
        return src_dir, False
    if (src_dir / "fme" / "fme" / "__init__.py").is_file():
        return src_dir / "fme", True
    raise ConfigError(
        f"{model}: {src_dir} does not contain fme/__init__.py or fme/fme/__init__.py.",
        field="author_source",
    )


def _apply_legacy_fme_sample_cap(
    cfg: dict[str, Any],
    *,
    updates: int,
    batch_size: int,
    subset_samples: int | None = None,
) -> int:
    """Cap 2024 fme 0.1.0 epochs to exact `updates` train batches and 1 validation batch via `dataset.subset`.

    2024 fme 0.1.0 `DataLoaderConfig` has no `sample_with_replacement` field, so dropping
    `sample_with_replacement` without bounding `dataset.subset` runs every sample window in the
    24-step synthetic file (22 samples for `n_forward_steps=2`). Both 2024 fme 0.1.0 (`_xarray.py:51`)
    and 2026 fme (`xarray.py:999`) slice sample windows identically via `Slice(start=0, stop=N)`.

    When `subset_samples` is given (e.g. `1` for an order-pinned check), each epoch sees
    `subset_samples * batch_size` training samples (`subset_samples` updates) and `max_epochs` /
    `segment_epochs` are set to `updates // subset_samples` so total optimizer updates stay exact.
    Returns the configured number of epochs (`1` when `subset_samples is None`).
    """
    if subset_samples is not None:
        sub_n = int(subset_samples)
        if sub_n < 1:
            raise ValidationError("--subset-samples must be >= 1.", field="subset_samples")
        if int(updates) % sub_n != 0:
            raise ValidationError(
                f"--updates ({updates}) must be divisible by --subset-samples ({sub_n}).",
                field="subset_samples",
            )
        n_epochs = int(updates) // sub_n
        n_train = sub_n * int(batch_size)
        cfg["max_epochs"] = n_epochs
        cfg["segment_epochs"] = n_epochs
    else:
        n_epochs = 1
        n_train = int(updates) * int(batch_size)
    n_valid = int(batch_size)
    for loader_key, stop in (("train_loader", n_train), ("validation_loader", n_valid)):
        loader = cfg.get(loader_key)
        if not isinstance(loader, dict):
            continue
        loader.pop("sample_with_replacement", None)
        ds = loader.get("dataset")
        if isinstance(ds, dict):
            ds["subset"] = {"start": 0, "stop": stop}
        elif isinstance(ds, list):
            for entry in ds:
                if isinstance(entry, dict):
                    entry["subset"] = {"start": 0, "stop": stop}
    return n_epochs


def _build_fme_author_cmd(author_python: str, fme_train_mod: str, ref_yaml_path: Path | str) -> list[str]:
    """Build authors' FME subprocess argv compatible with both Python 3.10 (2024 fme) and 3.11+ (no `-P` flag)."""
    return [str(author_python), "-B", "-s", "-m", str(fme_train_mod), str(ref_yaml_path)]


def _build_ace_live_runner(
    model: str,
    *,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    model_ref: dict[str, Any],
    author_source: str | None,
    author_config: str | None,
    author_python: str | None = None,
    train_site: str | None = None,
    subset_samples: int | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Prepare shared inputs/initial checkpoint and return a live `(arm_runner, config_audit, meta)` for ACE models."""
    import yaml
    from .train_exec import exec_train
    from .train_plan import build_train_plan, phase1_scratch_stepper, write_train_run
    from .train_site import load_train_site

    out_path.mkdir(parents=True, exist_ok=True)
    src_dir, cfg_file = _resolve_author_source_and_config(
        model, model_ref, author_source=author_source, author_config=author_config
    )
    fme_import_root, is_legacy_fme_layout = _resolve_fme_pythonpath(src_dir, model=model)
    resolved_author_py = str(
        author_python or os.environ.get("AIMIP_PARITY_AUTHOR_PYTHON") or sys.executable
    )
    if author_python is not None and not Path(resolved_author_py).is_file():
        raise ConfigError(f"{model}: --author-python interpreter not found: {resolved_author_py}", field="author_python")

    release_pin_receipt: dict[str, Any] | None = None
    source_proof: dict[str, Any] | None = None
    if model_ref["source"].get("pin_kind") == "release-package":
        release_pin_receipt = fingerprint_release_package_overlay(
            src_dir,
            package_name=str(model_ref["source"]["package_name"]),
            package_version=str(model_ref["source"]["package_version"]),
        )
    else:
        source_proof = _verify_pinned_commit_source_tree(model, src_dir, model_ref)

    site_path, site_doc = load_train_site(train_site)
    paper_yaml = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    own_ckpt: str | None = None

    if model == "ace2-era5":
        donor_dir = out_path / "donor"
        donor_plan = build_train_plan(
            model=model,
            run_dir=str(donor_dir),
            site=site_doc,
            site_path=site_path,
            init_mode="checkpoint",
            epochs=1,
            segment_epochs=1,
            segments=1,
            batch_size=int(gpus),
            batches_per_epoch=int(updates),
            n_forward_steps=2,
            lr=1e-4,
            seed=int(seed),
            gpus=int(gpus),
            nodes=1,
            checkpoint_every_n_batches=int(updates),
            log_train_every_n_batches=1,
            num_data_workers=0,
            smoke=True,
        )
        write_train_run(donor_plan)
        _prepare_smoke_data_for_plan(donor_plan)
        donor_ckpt = donor_plan["init"]["checkpoint_path"]
        graph = phase1_scratch_stepper(donor_ckpt)
        indep = copy.deepcopy(paper_yaml["stepper"])
        indep["step"]["config"]["normalization"] = copy.deepcopy(graph["step"]["config"]["normalization"])
        donor_cfg = yaml.safe_load((donor_dir / "train-config.yaml").read_text(encoding="utf-8"))
        init_yaml_doc = copy.deepcopy(paper_yaml)
        init_yaml_doc.update(
            stepper=indep,
            inference=None,
            train_loader=donor_cfg["train_loader"],
            validation_loader=donor_cfg["validation_loader"],
        )
        init_yaml_path = out_path / "initialization.yaml"
        init_yaml_path.write_text(yaml.safe_dump(init_yaml_doc), encoding="utf-8")
        shared_ckpt = out_path / "fresh-phase1.tar"
        init_env = dict(os.environ)
        init_env.update(
            {
                "PYTHONPATH": str(src_dir),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-P", "-c", _ACE_FRESH_INIT_SCRIPT],
            input=json.dumps(
                {
                    "author_source": str(src_dir),
                    "init_yaml": str(init_yaml_path),
                    "out_ckpt": str(shared_ckpt),
                    "seed": int(seed),
                }
            ),
            env=init_env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise ExecutionError(
                f"ace2-era5 fresh Phase-1 initialization failed: {(proc.stderr or proc.stdout).strip()}"
            )
        own_ckpt = str(shared_ckpt)
    elif model == "ace2s-shield-plus":
        import torch

        donor_dir = out_path / "donor"
        donor_plan = build_train_plan(
            model=model,
            run_dir=str(donor_dir),
            site=site_doc,
            site_path=site_path,
            init_mode="checkpoint",
            epochs=1,
            segment_epochs=1,
            segments=1,
            batch_size=int(gpus),
            batches_per_epoch=int(updates),
            n_forward_steps=1,
            lr=1e-4,
            seed=int(seed),
            gpus=int(gpus),
            nodes=1,
            checkpoint_every_n_batches=int(updates),
            log_train_every_n_batches=1,
            num_data_workers=0,
            smoke=True,
        )
        donor_ckpt = donor_plan["init"]["checkpoint_path"]
        state = torch.load(donor_ckpt, weights_only=False, map_location="cpu")["stepper"]
        state["config"]["step"]["config"]["corrector"].pop("total_energy_budget_correction", None)
        shared_ckpt = out_path / "shield-paper-initial.tar"
        torch.save({"stepper": state}, str(shared_ckpt))
        own_ckpt = str(shared_ckpt)

    coupled = model == "samudrace-cm4"
    arm_lr = 1e-5 if coupled else 1e-4
    arm_n_steps = 1 if model in ("ace2s-shield-plus", "hiro-acev2", "ace2s", "hiro-ace") else 2

    ours_base = out_path / "ours"
    base_plan = build_train_plan(
        model=model,
        run_dir=str(ours_base),
        site=site_doc,
        site_path=site_path,
        init_mode="checkpoint",
        own_checkpoint=own_ckpt,
        epochs=1,
        segment_epochs=1,
        segments=1,
        batch_size=int(gpus),
        batches_per_epoch=int(updates),
        n_forward_steps=arm_n_steps,
        lr=arm_lr,
        seed=int(seed),
        gpus=int(gpus),
        nodes=1,
        checkpoint_every_n_batches=int(updates),
        log_train_every_n_batches=1,
        num_data_workers=0,
        smoke=True,
    )
    write_train_run(base_plan)
    _prepare_smoke_data_for_plan(base_plan)

    # Verify normalized stepper architecture matches the authors' YAML identically.
    norm_env = dict(os.environ)
    if base_plan.get("fme_version") == "2026.10.0":
        old_pp = norm_env.get("PYTHONPATH", "")
        norm_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{old_pp}" if old_pp else str(src_dir)
    norm_script = _COUPLED_GRAPH_NORMALIZE_SCRIPT if coupled else _ACE_GRAPH_NORMALIZE_SCRIPT
    norm_proc = subprocess.run(
        [sys.executable, "-B", "-P", "-c", norm_script],
        input=json.dumps({"author_config": str(cfg_file), "checkpoint": base_plan["init"]["checkpoint_path"]}),
        env=norm_env,
        capture_output=True,
        text=True,
    )
    if norm_proc.returncode != 0:
        raise ExecutionError(
            f"{model}: stepper architecture verification failed: {(norm_proc.stderr or norm_proc.stdout).strip()}"
        )
    norm_res = json.loads(norm_proc.stdout)
    if not norm_res.get("equal"):
        raise ExecutionError(
            f"{model}: authors' stepper architecture differs from shared checkpoint (diff={norm_res.get('diff')})."
        )

    is_legacy_fme = bool(is_legacy_fme_layout or norm_res.get("legacy_flat_stepper"))
    stepper_holds_training = bool(norm_res.get("stepper_training_keys")) and not is_legacy_fme
    # fme 2026.1 and 2026.5 draw sample_with_replacement differently (batch_times_equal=False at N updates), so with
    # --subset-samples the 2026.1 arms get the same sample cap as the 2024 arms: N fixed samples per epoch, order-free.
    order_pinned_cap = bool(stepper_holds_training and subset_samples is not None)
    ours_yaml = yaml.safe_load((ours_base / "train-config.yaml").read_text(encoding="utf-8"))
    ref_cfg = copy.deepcopy(paper_yaml)
    ref_cfg["stepper"] = norm_res["paper_stepper"]
    if order_pinned_cap:
        _apply_legacy_fme_sample_cap(ours_yaml, updates=int(updates), batch_size=int(gpus), subset_samples=subset_samples)
        (ours_base / "train-config.yaml").write_text(yaml.safe_dump(ours_yaml), encoding="utf-8")
    if is_legacy_fme:
        # 2024 fme 0.1.0 (c8336903 / af79580d) TrainConfig has no seed, checkpoint_every_n_batches,
        # train_evaluation_samples, or sample_with_replacement, and requires non-None InlineInferenceConfig.
        # Drop sample_with_replacement and cap dataset.subset to [0, updates*gpus) (or [0, subset_samples*gpus)
        # over updates//subset_samples epochs when --subset-samples is given) and [0, gpus) (valid) in BOTH arms.
        legacy_n_epochs = _apply_legacy_fme_sample_cap(
            ours_yaml,
            updates=int(updates),
            batch_size=int(gpus),
            subset_samples=subset_samples,
        )
        (ours_base / "train-config.yaml").write_text(yaml.safe_dump(ours_yaml), encoding="utf-8")
        ref_cfg.update(
            experiment_dir=str(out_path / "author"),
            max_epochs=legacy_n_epochs,
            segment_epochs=legacy_n_epochs,
            log_train_every_n_batches=1,
            inference={
                "n_forward_steps": 1,
                "forward_steps_in_memory": 1,
                "epochs": {"start": legacy_n_epochs + 1},
                "loader": {
                    "dataset": {
                        "data_path": base_plan["data"]["valid"]["path"],
                        "engine": "netcdf4",
                        "file_pattern": "*.nc",
                    },
                    "start_indices": {"first": 0, "n_initial_conditions": 1, "interval": 1},
                    "num_data_workers": 0,
                },
            },
        )
    else:
        ref_cfg.update(
            experiment_dir=str(out_path / "author"),
            seed=int(seed),
            max_epochs=1,
            segment_epochs=1,
            log_train_every_n_batches=1,
            checkpoint_every_n_batches=int(updates),
            train_evaluation_samples=1,
            inference=(
                copy.deepcopy(ours_yaml["inference"])
                if coupled
                else ([] if model == "hiro-acev2" else None)
            ),
        )
    ref_cfg.setdefault("logging", {})["log_to_wandb"] = False
    for split in ("train", "valid"):
        if split == "train":
            loader = ref_cfg["train_loader"]
        elif model == "hiro-acev2":
            loader = ref_cfg["validation"]["loader"]
        else:
            loader = ref_cfg["validation_loader"]
        if coupled:
            data_cfg = {
                realm: {
                    "data_path": str(Path(base_plan["data"][split]["path"]) / realm),
                    "engine": "netcdf4",
                    "file_pattern": "*.nc",
                }
                for realm in ("ocean", "atmosphere")
            }
            loader.update(
                dataset=data_cfg,
                batch_size=int(gpus),
                num_data_workers=0,
            )
            loader.pop("prefetch_factor", None)
            loader.pop("sample_with_replacement", None)
        elif is_legacy_fme:
            data_cfg = [
                {
                    "data_path": base_plan["data"][split]["path"],
                    "engine": "netcdf4",
                    "file_pattern": "*.nc",
                }
            ]
            loader.update(
                dataset=data_cfg,
                batch_size=int(gpus),
                num_data_workers=0,
            )
            loader.pop("prefetch_factor", None)
            loader.pop("sample_with_replacement", None)
        else:
            data_cfg = {
                "data_path": base_plan["data"][split]["path"],
                "engine": "netcdf4",
                "file_pattern": "*.nc",
            }
            if model == "ace2-era5" and split == "valid":
                data_cfg["subset"] = {"step": 3}
            loader.update(
                dataset=data_cfg,
                batch_size=int(gpus),
                num_data_workers=0,
                sample_with_replacement=int(updates) if split == "train" else 1,
            )
            loader.pop("prefetch_factor", None)
    if is_legacy_fme or order_pinned_cap:
        _apply_legacy_fme_sample_cap(
            ref_cfg,
            updates=int(updates),
            batch_size=int(gpus),
            subset_samples=subset_samples,
        )
    if coupled:
        ref_cfg.setdefault("stepper_training", {})["n_coupled_steps"] = arm_n_steps
        ref_cfg["stepper_training"]["parameter_init"] = {
            "checkpoint_path": base_plan["init"]["checkpoint_path"]
        }
    elif is_legacy_fme or stepper_holds_training:
        ref_cfg["stepper"]["parameter_init"] = {
            "weights_path": base_plan["init"]["checkpoint_path"]
        }
    else:
        ref_cfg.setdefault("stepper_training", {})["parameter_init"] = {
            "weights_path": base_plan["init"]["checkpoint_path"]
        }
    if model == "hiro-acev2":
        ref_cfg["stepper_training"]["n_forward_steps"] = 1
        ref_cfg["train_loader"]["time_buffer"] = 0
    elif model in ("ace2s", "hiro-ace"):
        # fme 2026.1.0 layout (ai2cm/ace@82aa5536): the forward-step schedule sits in stepper.train_n_forward_steps.
        ref_cfg["stepper"]["train_n_forward_steps"] = 1
        ref_cfg["train_loader"]["time_buffer"] = 0

    # Audit effective training config differences outside stepper (which was verified above).
    exp_cmp = copy.deepcopy(ref_cfg)
    act_cmp = copy.deepcopy(ours_yaml)
    if is_legacy_fme:
        # Promote legacy 2024 fme 0.1.0 stepper.{loss,parameter_init} and list datasets into
        # the 2026 TrainConfig shape solely for comparing the same semantic hyperparameters.
        legacy_stepper = exp_cmp.get("stepper") or {}
        st_blk = exp_cmp.setdefault("stepper_training", {})
        if "loss" in legacy_stepper and "loss" not in st_blk:
            st_blk["loss"] = copy.deepcopy(legacy_stepper["loss"])
        if "parameter_init" in legacy_stepper and "parameter_init" not in st_blk:
            st_blk["parameter_init"] = copy.deepcopy(legacy_stepper["parameter_init"])
        for lk in ("train_loader", "validation_loader"):
            ds_val = (exp_cmp.get(lk) or {}).get("dataset")
            if isinstance(ds_val, list) and len(ds_val) == 1:
                exp_cmp[lk]["dataset"] = ds_val[0]
        exp_cmp.setdefault("logging", {}).setdefault("log_to_screen", True)
        exp_cmp.setdefault("logging", {}).setdefault("log_to_file", True)
    if stepper_holds_training:
        # fme 2026.1.0 keeps loss, ensemble, forward-step schedule and parameter_init in `stepper:`; fme 2026.5.1
        # moved them to `stepper_training:` (n_forward_steps). Promote them for the comparison only; the authors'
        # arm runs the YAML in its own layout.
        held = exp_cmp.get("stepper") or {}
        st_blk = exp_cmp.setdefault("stepper_training", {})
        for key in norm_res["stepper_training_keys"]:
            dst = "n_forward_steps" if key == "train_n_forward_steps" else key
            if dst in st_blk:
                raise ExecutionError(f"{model}: authors' YAML sets {key} both in stepper and stepper_training.")
            st_blk[dst] = copy.deepcopy(held[key])
    exp_cmp.pop("stepper", None)
    act_cmp.pop("stepper", None)
    if "n_forward_steps" in exp_cmp:
        exp_cmp.setdefault("stepper_training", {})["n_forward_steps"] = exp_cmp.pop("n_forward_steps")
    for side in (exp_cmp, act_cmp):
        if side.get("optimization", {}).get("optimizer_type") == "FusedAdam":
            side["optimization"]["optimizer_type"] = "AdamW"
            side["optimization"].setdefault("kwargs", {})["fused"] = True
        side.get("optimization", {}).setdefault("use_gradient_accumulation", False)
        side.setdefault("evaluate_before_training", False)
        if coupled:
            for comp in ("ocean", "atmosphere"):
                comp_cfg = side.get("stepper_training", {}).get(comp, {})
                if isinstance(comp_cfg, dict):
                    if comp_cfg.get("parameter_init") == {"weights_path": None}:
                        comp_cfg.pop("parameter_init", None)
                    comp_cfg.get("loss", {}).setdefault("kwargs", {})
        else:
            side.get("train_loader", {}).setdefault("time_buffer", 0)
            side.get("stepper_training", {}).get("loss", {}).setdefault("kwargs", {})
        for lk in ("project", "entity", "wandb_dir_in_experiment_dir"):
            side.get("logging", {}).pop(lk, None)

    expected_pi = (
        {"checkpoint_path": base_plan["init"]["checkpoint_path"]}
        if coupled
        else {"weights_path": base_plan["init"]["checkpoint_path"]}
    )
    if exp_cmp.get("stepper_training", {}).get("parameter_init") != expected_pi:
        raise ExecutionError(f"{model}: unexpected stepper_training.parameter_init in authors' reference YAML.")

    ace_smoke_keys = [
        "stepper_training/parameter_init",
        "validation_loader/dataset/subset/step",
        "inference",
        "stepper_training/n_forward_steps",
        "stepper_training/n_coupled_steps",
        "train_loader/dataset/subset",
        "validation_loader/dataset/subset",
        "train_loader/time_buffer",
    ]
    ace_named_reasons = {
        "stepper_training/parameter_init": (
            "Authors' YAML loads the shared checkpoint via stepper_training.parameter_init; "
            "AIMIP loads the identical checkpoint (verified by normalized graph "
            "comparison and step-0 parameter SHA-256 receipt)."
        ),
        "inference": "Disabled during N-update parity smoke in both arms.",
        "validation_loader/dataset/subset/step": "Single-sample synthetic validation split for N-update parity.",
        "stepper_training/n_coupled_steps": (
            "Coupled N-update parity smoke sets n_coupled_steps=2 in both arms (full paper config uses 4)."
        ),
        "train_loader/time_buffer": (
            "Single-update parity comparison sets train_loader.time_buffer=0 in both arms (real HiRO training "
            "keeps time_buffer=1; see docs/training-parity.md)."
        ),
    }
    config_audit = diff_configs(
        exp_cmp,
        act_cmp,
        user_keys=model_ref["user_keys"],
        smoke_keys=ace_smoke_keys,
        named_reasons=ace_named_reasons,
    )
    # Also audit shared parity edits against the UNTOUCHED authors' YAML for EVERY ACE model (including ace2-era5)
    # so dataset replacement, sample_with_replacement, prefetch_factor, time_buffer, inference, and step overrides
    # shared by both arms are explicitly named per key.
    seen_audit_keys = {r["key"] for r in config_audit["diffs"]}
    vs_paper_diffs: list[dict[str, Any]] = []

    def _add_paper_diff(key: str, author_val: Any, aimip_val: Any, reason: str, kind: str = "s") -> None:
        if author_val == aimip_val:
            return
        rec = {
            "key": key,
            "author": author_val,
            "aimip": aimip_val,
            "kind": kind,
            "reason": reason,
            "against": "authors' YAML",
        }
        vs_paper_diffs.append(rec)
        if key not in seen_audit_keys:
            seen_audit_keys.add(key)
            config_audit["diffs"].append(rec)
            config_audit["counts"][kind] = int(config_audit["counts"].get(kind, 0)) + 1
            if kind == "s":
                config_audit.setdefault("named_differences", []).append(rec)

    paper_train_loader = paper_yaml.get("train_loader") or {}
    eff_train_loader = act_cmp.get("train_loader") or {}
    paper_valid_loader = (
        (paper_yaml.get("validation") or {}).get("loader")
        if model == "hiro-acev2"
        else paper_yaml.get("validation_loader")
    ) or {}
    eff_valid_loader = (
        (act_cmp.get("validation") or {}).get("loader")
        if model == "hiro-acev2"
        else act_cmp.get("validation_loader")
    ) or {}
    valid_prefix = "validation/loader" if model == "hiro-acev2" else "validation_loader"

    _add_paper_diff(
        "train_loader/dataset",
        paper_train_loader.get("dataset"),
        eff_train_loader.get("dataset"),
        "Both parity arms read the shared synthetic/sliced training dataset instead of the authors' full archive.",
    )
    _add_paper_diff(
        f"{valid_prefix}/dataset",
        paper_valid_loader.get("dataset"),
        eff_valid_loader.get("dataset"),
        "Both parity arms read the shared synthetic/sliced validation dataset instead of the authors' full archive.",
    )
    _add_paper_diff(
        "train_loader/prefetch_factor",
        paper_train_loader.get("prefetch_factor"),
        eff_train_loader.get("prefetch_factor"),
        "Dropped in both parity arms when num_data_workers=0 (PyTorch forbids prefetch_factor with 0 workers).",
    )
    _add_paper_diff(
        f"{valid_prefix}/prefetch_factor",
        paper_valid_loader.get("prefetch_factor"),
        eff_valid_loader.get("prefetch_factor"),
        "Dropped in both parity arms when num_data_workers=0 (PyTorch forbids prefetch_factor with 0 workers).",
    )
    _add_paper_diff(
        "train_loader/sample_with_replacement",
        paper_train_loader.get("sample_with_replacement"),
        eff_train_loader.get("sample_with_replacement"),
        "Sized to N-update parity in both arms (or dropped when using --subset-samples).",
        kind="u" if "train_loader/sample_with_replacement" in model_ref["user_keys"] else "s",
    )
    _add_paper_diff(
        f"{valid_prefix}/sample_with_replacement",
        paper_valid_loader.get("sample_with_replacement"),
        eff_valid_loader.get("sample_with_replacement"),
        "Sized to single-batch validation in both parity arms.",
        kind="u" if f"{valid_prefix}/sample_with_replacement" in model_ref["user_keys"] else "s",
    )
    _add_paper_diff(
        "inference",
        "<authors' inline inference block>" if paper_yaml.get("inference") is not None else None,
        act_cmp.get("inference"),
        ace_named_reasons["inference"],
    )
    paper_held = paper_yaml.get("stepper") or {}
    paper_steps = (paper_yaml.get("stepper_training") or {}).get(
        "n_forward_steps", paper_held.get("train_n_forward_steps")
    )
    if paper_steps is not None and paper_steps != arm_n_steps:
        _add_paper_diff(
            "stepper_training/n_forward_steps",
            paper_steps,
            arm_n_steps,
            "N-update parity runs a fixed forward-step count in both arms; real training keeps the authors' schedule.",
        )
    if paper_train_loader.get("time_buffer", 0) != eff_train_loader.get("time_buffer", 0):
        _add_paper_diff(
            "train_loader/time_buffer",
            paper_train_loader.get("time_buffer", 0),
            eff_train_loader.get("time_buffer", 0),
            ace_named_reasons["train_loader/time_buffer"],
        )
    if order_pinned_cap or is_legacy_fme:
        _add_paper_diff(
            "train_loader/dataset/subset",
            (paper_train_loader.get("dataset") or {}).get("subset")
            if isinstance(paper_train_loader.get("dataset"), dict)
            else None,
            (eff_train_loader.get("dataset") or {}).get("subset")
            if isinstance(eff_train_loader.get("dataset"), dict)
            else None,
            f"Fixed sample subset ({subset_samples or updates} sample(s)) pinned in both arms for order-free comparison.",
        )
    if coupled:
        paper_n_coupled = paper_yaml.get("stepper_training", {}).get("n_coupled_steps")
        if paper_n_coupled != arm_n_steps:
            _add_paper_diff(
                "stepper_training/n_coupled_steps",
                paper_n_coupled,
                arm_n_steps,
                ace_named_reasons["stepper_training/n_coupled_steps"],
            )
        if norm_res.get("ocean_fraction_prediction_inherited"):
            _add_paper_diff(
                "stepper/ocean_fraction_prediction",
                "<absent in finetune-config.yaml>",
                "inherited from coupled checkpoint",
                (
                    "cm4-piControl/finetune-config.yaml omits stepper.ocean_fraction_prediction "
                    "(present in cm4-piControl/train-config.yaml and the published coupled checkpoint); "
                    "inherited identically into both arms for graph parity."
                ),
            )
    config_audit["vs_untouched_authors_yaml"] = vs_paper_diffs

    def _collect_data_digests() -> dict[str, str]:
        if coupled:
            return {
                f"{split}/{realm}": sha256_file(str(Path(spec["path"]) / realm / "data.nc"))
                for split, spec in base_plan["data"].items()
                for realm in ("ocean", "atmosphere")
            }
        return {
            split: sha256_file(str(Path(spec["path"]) / "data.nc"))
            for split, spec in base_plan["data"].items()
        }

    initial_data_digests = _collect_data_digests()
    git_shim_probe = dict(os.environ)
    uses_git_stub = _ensure_git_on_path(out_path, git_shim_probe)
    env_shims: list[str] = ["git-unavailable-stub-exit-128"] if uses_git_stub else []
    if stepper_holds_training:
        # fme 2026.1.0 imports pkg_resources (fme/core/cuhpx/tools.py:19); Python 3.12 venvs ship no setuptools.
        env_shims.append("setuptools<81 installed in the prefix venv on the parity site for pkg_resources "
                         "(fme 2026.1.0 fme/core/cuhpx/tools.py:19; the image pins setuptools 84 without it)")

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        prefix = out_path / f"repeat-{rep}" if rep is not None else out_path
        if arm_name == "aimip":
            if rep is None:
                arm_dir = ours_base
            else:
                arm_dir = prefix / "ours"
                rep_plan = build_train_plan(
                    model=model,
                    run_dir=str(arm_dir),
                    site=site_doc,
                    site_path=site_path,
                    init_mode="checkpoint",
                    own_checkpoint=own_ckpt,
                    epochs=1,
                    segment_epochs=1,
                    segments=1,
                    batch_size=int(gpus),
                    batches_per_epoch=int(updates),
                    n_forward_steps=arm_n_steps,
                    lr=arm_lr,
                    seed=int(seed),
                    gpus=int(gpus),
                    nodes=1,
                    checkpoint_every_n_batches=int(updates),
                    log_train_every_n_batches=1,
                    num_data_workers=0,
                    smoke=True,
                )
                write_train_run(rep_plan)
                if is_legacy_fme or order_pinned_cap:
                    rep_cfg = yaml.safe_load((arm_dir / "train-config.yaml").read_text(encoding="utf-8"))
                    _apply_legacy_fme_sample_cap(
                        rep_cfg,
                        updates=int(updates),
                        batch_size=int(gpus),
                        subset_samples=subset_samples,
                    )
                    (arm_dir / "train-config.yaml").write_text(yaml.safe_dump(rep_cfg), encoding="utf-8")
                (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)
                for split in ("train", "valid"):
                    if coupled:
                        for realm in ("ocean", "atmosphere"):
                            dst_nc = Path(rep_plan["data"][split]["path"]) / realm / "data.nc"
                            dst_nc.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(Path(base_plan["data"][split]["path"]) / realm / "data.nc", dst_nc)
                    else:
                        dst_nc = Path(rep_plan["data"][split]["path"]) / "data.nc"
                        dst_nc.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(Path(base_plan["data"][split]["path"]) / "data.nc", dst_nc)

            run_env = dict(det_env)
            for dk in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "FME_USE_SRUN", "PYTHONPATH"):
                run_env.pop(dk, None)
            run_env["PYTHONNOUSERSITE"] = "1"
            if base_plan.get("fme_version") == "2026.10.0":
                run_env["AIMIP_FME_2026_10_OVERLAY"] = str(src_dir)
            _ensure_git_on_path(out_path, run_env)
            _trim_cuda_visible_devices(run_env, gpus)
            # Use -B -P -s (path-isolated without -E) so PYTHONHASHSEED=0 is honoured identically to the
            # authors' arm (fme <= 2026.5.1 builds loss_names via list(set(out_names)) in single_module.py:159).
            cmd = [sys.executable, "-B", "-P", "-s", "-m", "aimip.train_exec", str(arm_dir / "train-config.yaml")]
            _run_subprocess_checked(
                cmd,
                cwd=str(arm_dir),
                env=run_env,
                log_file=arm_dir / "parity-aimip-console.log",
                label=f"{model} aimip arm",
            )
            if _collect_data_digests() != initial_data_digests:
                raise ExecutionError(f"{model}: shared synthetic data changed during aimip arm.")
            init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
            arm_losses, arm_batch_times = _parse_fme_smoke_updates(arm_dir / "train" / "out.log", updates)
            return {
                "initial": init_doc["trainable"],
                "frozen_initial": init_doc.get("frozen") or {},
                "layout_canonicalized": list(init_doc.get("layout_canonicalized") or []),
                "determinism_flags": init_doc.get("determinism_flags"),
                "runtime": init_doc.get("runtime"),
                "losses": arm_losses,
                "batch_times": arm_batch_times,
                "require_batch_times": True,
                "ckpt_path": str(arm_dir / "train" / "training_checkpoints" / "ckpt.tar"),
                "ckpt_kind": "fme",
                "python": sys.executable,
            }

        author_root = prefix / "author"
        author_root.mkdir(parents=True, exist_ok=True)
        arm_ref_cfg = copy.deepcopy(ref_cfg)
        arm_ref_cfg["experiment_dir"] = str(author_root)
        ref_yaml_path = author_root / "reference.yaml"
        ref_yaml_path.write_text(yaml.safe_dump(arm_ref_cfg), encoding="utf-8")

        sc_dir = str((out_path / ".parity-det").resolve())
        author_env = dict(det_env)
        for dk in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "FME_USE_SRUN"):
            author_env.pop(dk, None)
        _ensure_git_on_path(out_path, author_env)
        fme_train_mod = "fme.coupled.train" if coupled else "fme.ace.train"
        author_env["PYTHONPATH"] = f"{sc_dir}{os.pathsep}{fme_import_root}"
        author_env["PYTHONNOUSERSITE"] = "1"
        author_env["PYTHONSAFEPATH"] = "1"
        author_env["AIMIP_PARITY_FME_WORK"] = str(author_root)
        author_env["AIMIP_PARITY_FME_SOURCE"] = str(fme_import_root)
        author_env["AIMIP_PARITY_FME_MODULE"] = fme_train_mod
        author_env["AIMIP_PARITY_REQUIRE_TORCH"] = "1"
        _trim_cuda_visible_devices(author_env, gpus)

        cmd = _build_fme_author_cmd(resolved_author_py, fme_train_mod, ref_yaml_path)
        _run_subprocess_checked(
            cmd,
            cwd=str(author_root),
            env=author_env,
            log_file=author_root / "parity-author-console.log",
            label=f"{model} authors' {fme_train_mod} arm",
        )
        if _collect_data_digests() != initial_data_digests:
            raise ExecutionError(f"{model}: shared synthetic data changed during authors' arm.")
        init_doc = json.loads((author_root / "initial.json").read_text(encoding="utf-8"))
        auth_losses, auth_batch_times = _parse_fme_smoke_updates(author_root / "out.log", updates)
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": init_doc.get("frozen") or {},
            "layout_canonicalized": list(init_doc.get("layout_canonicalized") or []),
            "determinism_flags": init_doc.get("determinism_flags"),
            "runtime": init_doc.get("runtime"),
            "losses": auth_losses,
            "batch_times": auth_batch_times,
            "require_batch_times": True,
            "ckpt_path": str(author_root / "training_checkpoints" / "ckpt.tar"),
            "ckpt_kind": "fme",
            "python": sys.executable,
        }

    meta = {
        "author_source": str(src_dir),
        "author_source_verification": source_proof,
        "author_fme_pythonpath": str(fme_import_root),
        "author_python": resolved_author_py,
        "author_config": str(cfg_file),
        "verified_author_config_sha256": sha256_file(str(cfg_file)),
        "shared_data_sha256": initial_data_digests,
        "environment_shims": env_shims,
        "release_package_pin": release_pin_receipt,
        "pin_label": release_pin_receipt["label"] if release_pin_receipt else None,
        "subset_samples": int(subset_samples) if subset_samples is not None else None,
    }
    return _live_runner, config_audit, meta


def _build_lora_live_runner(
    model: str,
    *,
    lora: str,
    updates: int,
    gpus: int,
    seed: int,
    out_path: Path,
    lora_ref: dict[str, Any],
    train_site: str | None = None,
) -> tuple[
    Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
]:
    """Build live `(arm_runner, config_audit, meta)` for two-run deterministic LoRA reproducibility.

    Runs `aimip train` twice (`lora_run1`, `lora_run2`) from the same published weights, synthetic
    dataset, seed, and LoRA configuration, then compares per-step losses, batch times, adapter weights,
    buffers, EMA state, and verifies all frozen base weights remained bit-identical to initialization.
    """
    import yaml

    from .train_plan import (
        CONFIG_FILE,
        SCRIPT_FILE,
        build_train_plan,
        parse_lora,
        plan_digest,
        render_train_config,
        render_train_sbatch,
        sha256_bytes,
        write_train_run,
    )
    from .train_site import load_train_site

    if int(gpus) != 1:
        raise ConfigError(f"{model} (--lora {lora}): live parity runs on one GPU (--gpus 1).", field="gpus")
    parsed_lora = parse_lora(lora)
    site_path, site_doc = load_train_site(train_site)

    def _make_plan(run_dir: Path, shared_data: dict[str, str] | None = None) -> dict[str, Any]:
        plan = build_train_plan(
            model=model,
            run_dir=str(run_dir),
            site=site_doc,
            site_path=site_path,
            init_mode="checkpoint",
            epochs=1,
            segment_epochs=1,
            segments=1,
            batch_size=int(gpus),
            batches_per_epoch=int(updates),
            n_forward_steps=1,
            lr=1.0e-5,
            seed=int(seed),
            gpus=int(gpus),
            nodes=1,
            checkpoint_every_n_batches=int(updates),
            log_train_every_n_batches=1,
            num_data_workers=0,
            smoke=True,
            lora=parsed_lora,
        )
        if shared_data is not None:
            for split in ("train", "valid"):
                plan["data"][split]["path"] = shared_data[split]
            plan["files"] = {
                CONFIG_FILE: sha256_bytes(render_train_config(plan).encode("utf-8")),
                SCRIPT_FILE: sha256_bytes(render_train_sbatch(plan).encode("utf-8")),
            }
            plan["digest"] = plan_digest(plan)
        return plan

    run1_dir = out_path / "lora_run1"
    run1_plan = _make_plan(run1_dir)
    write_train_run(run1_plan)
    _prepare_smoke_data_for_plan(run1_plan)
    shared_data = {split: str(run1_plan["data"][split]["path"]) for split in ("train", "valid")}

    run2_dir = out_path / "lora_run2"
    run2_plan = _make_plan(run2_dir, shared_data=shared_data)
    write_train_run(run2_plan)

    run1_cfg = yaml.safe_load((run1_dir / "train-config.yaml").read_text(encoding="utf-8"))
    run2_cfg = yaml.safe_load((run2_dir / "train-config.yaml").read_text(encoding="utf-8"))
    config_audit = diff_configs(run1_cfg, run2_cfg, user_keys=lora_ref["user_keys"])

    def _collect_data_digests() -> dict[str, str]:
        return {
            split: sha256_file(str(Path(shared_data[split]) / "data.nc"))
            for split in ("train", "valid")
        }

    initial_data_digests = _collect_data_digests()
    git_shim_probe = dict(os.environ)
    uses_git_stub = _ensure_git_on_path(out_path, git_shim_probe)
    env_shims: list[str] = ["git-unavailable-stub-exit-128"] if uses_git_stub else []

    def _live_runner(arm_name: str, det_env: dict[str, str], ctx: dict[str, Any]) -> dict[str, Any]:
        rep = ctx.get("repeat")
        if rep is None:
            arm_dir = run1_dir if arm_name == "lora_run1" else run2_dir
        else:
            arm_dir = out_path / f"repeat-{rep}" / arm_name
            rep_plan = _make_plan(arm_dir, shared_data=shared_data)
            write_train_run(rep_plan)
        (arm_dir / "train-state").mkdir(parents=True, exist_ok=True)

        run_env = dict(det_env)
        for dk in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "FME_USE_SRUN", "PYTHONPATH"):
            run_env.pop(dk, None)
        run_env["PYTHONNOUSERSITE"] = "1"
        _ensure_git_on_path(out_path, run_env)
        _trim_cuda_visible_devices(run_env, gpus)
        cmd = [sys.executable, "-B", "-P", "-s", "-m", "aimip.train_exec", str(arm_dir / "train-config.yaml")]
        _run_subprocess_checked(
            cmd,
            cwd=str(arm_dir),
            env=run_env,
            log_file=arm_dir / f"parity-{arm_name}-console.log",
            label=f"{model} {arm_name} (--lora {lora})",
        )
        if _collect_data_digests() != initial_data_digests:
            raise ExecutionError(f"{model}: shared synthetic data changed during {arm_name}.")
        init_doc = json.loads((arm_dir / "train-state" / "smoke-initial.json").read_text(encoding="utf-8"))
        frozen_init = init_doc.get("frozen") or {}
        if not frozen_init:
            raise ExecutionError(f"{model} (--lora {lora}): {arm_name} recorded no frozen base parameters.")
        arm_losses, arm_batch_times = _parse_fme_smoke_updates(arm_dir / "train" / "out.log", updates)
        return {
            "initial": init_doc["trainable"],
            "frozen_initial": frozen_init,
            "layout_canonicalized": list(init_doc.get("layout_canonicalized") or []),
            "determinism_flags": init_doc.get("determinism_flags"),
            "runtime": init_doc.get("runtime"),
            "losses": arm_losses,
            "batch_times": arm_batch_times,
            "require_batch_times": True,
            "ckpt_path": str(arm_dir / "train" / "training_checkpoints" / "ckpt.tar"),
            "ckpt_kind": "fme",
            "python": sys.executable,
        }

    meta = {
        "shared_data_sha256": initial_data_digests,
        "environment_shims": env_shims,
    }
    return _live_runner, config_audit, meta


def _require_pinned_reference_for_run(model: str, model_ref: dict[str, Any]) -> None:
    """Fail closed on unpinned commit ref, null archive_sha256, or null config.sha256 before a live run.

    Supports either:
    - a 40-hex git commit ref + 64-hex `archive_sha256`, OR
    - an explicit `pin_kind == "release-package"` (`package_name` + `package_version`, verified at runtime
      by dist-info METADATA + installed file tree SHA-256 and labelled "authors' release, not commit").
    """
    src = model_ref["source"]
    cfg = model_ref["config"]
    if src.get("pin_kind") == "release-package":
        if not src.get("package_name") or not src.get("package_version"):
            raise ValidationError(
                f"{model}: release-package pin requires non-empty source.package_name and source.package_version."
            )
    else:
        if not _COMMIT40_RE.match(str(src.get("ref") or "")):
            raise ValidationError(
                f"{model}: live parity requires a full 40-hex commit ref in train_reference.source.ref "
                f"(got {src.get('ref')!r})."
            )
        if not src.get("archive_sha256") or not _SHA256_RE.match(str(src["archive_sha256"])):
            raise ValidationError(
                f"{model}: live parity requires a pinned 64-hex train_reference.source.archive_sha256 (got null/invalid)."
            )
    if not cfg.get("path") or not cfg.get("sha256") or not _SHA256_RE.match(str(cfg["sha256"])):
        raise ValidationError(
            f"{model}: live parity requires a pinned train_reference.config.path and 64-hex config.sha256 (got null/invalid)."
        )


def run_parity(
    model: str,
    *,
    updates: int = 5,
    gpus: int = 1,
    out_dir: str | Path | None = None,
    machine: str | None = None,
    seed: int = 0,
    lora: str | None = None,
    author_source: str | None = None,
    author_config: str | None = None,
    author_python: str | None = None,
    subset_samples: int | None = None,
    train_site: str | None = None,
    plan_only: bool = False,
    update_docs: str | Path | None = None,
    references_path: str | Path | None = None,
    author_cfg_dict: dict[str, Any] | None = None,
    aimip_cfg_dict: dict[str, Any] | None = None,
    smoke_keys: list[str] | tuple[str, ...] = (),
    arm_runner: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Plan or execute `aimip train parity <model>` and write `parity.json` + Markdown row."""
    if int(updates) < 1:
        raise ValidationError("--updates must be >= 1.", field="updates")
    if int(gpus) < 1:
        raise ValidationError("--gpus must be >= 1.", field="gpus")
    if subset_samples is not None:
        if int(subset_samples) < 1:
            raise ValidationError("--subset-samples must be >= 1.", field="subset_samples")
        if int(updates) % int(subset_samples) != 0:
            raise ValidationError(
                f"--updates ({updates}) must be divisible by --subset-samples ({subset_samples}).",
                field="subset_samples",
            )

    ref = get_train_reference("lora" if lora else model, path=references_path)
    model_ref = get_train_reference(model, path=references_path)
    machine_label = _detect_machine_label(machine)

    if not lora and model_ref["status"] == "no-public-recipe":
        raise ConfigError(
            f"{model}: no public authors' training recipe registered ({model_ref.get('notes') or 'no-public-recipe'}).",
            field="model",
        )
    if not lora and model_ref["status"] == "refused":
        raise ConfigError(
            f"{model}: training is refused ({model_ref.get('notes') or 'refused'}).",
            field="model",
        )

    # Verify supplied author config SHA-256 against the pinned train_reference; fail closed if pinned hash is null.
    verified_config_sha: str | None = None
    if author_config is not None:
        cfg_p = Path(author_config)
        if not cfg_p.is_file():
            raise ConfigError(f"Author config not found: {author_config}", field="author_config")
        pinned_sha = model_ref["config"].get("sha256")
        if not pinned_sha:
            raise ValidationError(
                f"{model}: cannot verify author_config because train_reference.config.sha256 is null (fail closed)."
            )
        verified_config_sha = sha256_file(str(cfg_p))
        if verified_config_sha != pinned_sha:
            raise ValidationError(
                f"Author config SHA-256 mismatch for {model}: got {verified_config_sha}, expected {pinned_sha}."
            )

    config_audit: dict[str, Any] | None = None
    if author_cfg_dict is not None and aimip_cfg_dict is not None:
        config_audit = diff_configs(
            author_cfg_dict,
            aimip_cfg_dict,
            user_keys=ref["user_keys"],
            smoke_keys=smoke_keys,
        )

    created_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path = Path(out_dir).resolve() if out_dir is not None else None
    sc_dir = (out_path / ".parity-det") if out_path is not None else None

    plan_doc: dict[str, Any] = {
        "schema": PARITY_SCHEMA,
        "mode": "lora-reproducibility" if lora else "author-parity",
        "model": model,
        "lora": lora,
        "machine": machine_label,
        "updates": int(updates),
        "gpus": int(gpus),
        "seed": int(seed),
        "train_reference": copy.deepcopy(ref if lora else model_ref),
        "author_source": str(author_source) if author_source else None,
        "author_config": str(author_config) if author_config else None,
        "verified_author_config_sha256": verified_config_sha,
        "deterministic_settings": {
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "torch_use_deterministic_algorithms": True,
            "cudnn_benchmark": False,
            "cudnn_deterministic": True,
            "cudnn_allow_tf32": False,
            "cuda_matmul_allow_tf32": False,
            "num_data_workers": 0,
            "extra_settings_note": (
                "cudnn_allow_tf32=False, cuda_matmul_allow_tf32=False, and OMP_NUM_THREADS=1 go beyond "
                "the base deterministic settings and are applied identically to both arms; actual runtime flags are read "
                "back in each arm and recorded in observed_determinism."
            ),
        },
        "config_audit": config_audit,
        "aimip_version": __version__,
        "created_utc": created_utc,
    }
    if subset_samples is not None:
        plan_doc["subset_samples"] = int(subset_samples)

    if plan_only:
        if out_path is not None:
            _write_json_atomic(out_path / "parity-plan.json", plan_doc)
        return plan_doc

    if not lora:
        _require_pinned_reference_for_run(model, model_ref)

    if config_audit is not None and config_audit["counts"]["x"] > 0:
        bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
        raise ExecutionError(
            f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
        )

    if out_path is None:
        out_path = Path(tempfile.mkdtemp(prefix=f"aimip-parity-{model}-"))
        sc_dir = out_path / ".parity-det"
    out_path.mkdir(parents=True, exist_ok=True)

    if arm_runner is None:
        if lora:
            arm_runner, live_audit, live_meta = _build_lora_live_runner(
                model,
                lora=lora,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                lora_ref=ref,
                train_site=train_site,
            )
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "environment_shims": live_meta.get("environment_shims", []),
                }
            )
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching LoRA parity runs for {model}: {bad_keys}"
                )
        elif not lora and model in ("archesweather", "archesweathergen"):
            arm_runner, live_audit, live_meta = _build_geoarches_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                train_site=train_site,
            )
            # Live audit always supersedes any caller-supplied config dicts.
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "tensordict_compat": live_meta["tensordict_compat"],
                }
            )
            if live_meta.get("author_source_verification") is not None:
                plan_doc["author_source_verification"] = live_meta["author_source_verification"]
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        elif not lora and model == "archesclimate-ssp":
            arm_runner, live_audit, live_meta = _build_arches_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                train_site=train_site,
            )
            # Live audit always supersedes any caller-supplied config dicts.
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc["deterministic_settings"]["num_data_workers"] = 1
            plan_doc["deterministic_settings"]["num_data_workers_note"] = (
                "Upstream ArchesClimate-SSP main_hydra.py:349 hardcodes prefetch_factor=6, which PyTorch rejects "
                "when num_workers=0; cluster.cpus=1 is deterministic here because lead_times=[1] makes "
                "CMIPForecastLeadTime.__getitem__ RNG-free."
            )
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                }
            )
            if live_meta.get("author_source_verification") is not None:
                plan_doc["author_source_verification"] = live_meta["author_source_verification"]
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        elif not lora and model == "spherical-dyffusion":
            arm_runner, live_audit, live_meta = _build_sdyff_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                train_site=train_site,
            )
            # Live audit always supersedes any caller-supplied config dicts.
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "staged_config_patch": live_meta["staged_config_patch"],
                    "provenance": live_meta["provenance"],
                    "pin_label": live_meta["pin_label"],
                    "environment_shims": live_meta.get("environment_shims", []),
                }
            )
            if live_meta.get("author_source_verification") is not None:
                plan_doc["author_source_verification"] = live_meta["author_source_verification"]
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        elif not lora and model == "camulator":
            arm_runner, live_audit, live_meta = _build_credit_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                author_config=author_config,
                train_site=train_site,
            )
            # Live audit always supersedes any caller-supplied config dicts.
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "environment_shims": live_meta.get("environment_shims", []),
                }
            )
            if live_meta.get("author_source_verification") is not None:
                plan_doc["author_source_verification"] = live_meta["author_source_verification"]
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        elif not lora and model == "cbottle-3d":
            arm_runner, live_audit, live_meta = _build_cbottle_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                train_site=train_site,
            )
            # Live audit always supersedes any caller-supplied config dicts.
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "environment_shims": live_meta.get("environment_shims", []),
                }
            )
            if live_meta.get("author_source_verification") is not None:
                plan_doc["author_source_verification"] = live_meta["author_source_verification"]
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        elif not lora and model in _ACE_PARITY_MODELS:
            arm_runner, live_audit, live_meta = _build_ace_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                author_config=author_config,
                author_python=author_python,
                train_site=train_site,
                subset_samples=subset_samples,
            )
            # Live audit always supersedes any caller-supplied config dicts.
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "environment_shims": live_meta.get("environment_shims", []),
                }
            )
            if live_meta.get("author_source_verification") is not None:
                plan_doc["author_source_verification"] = live_meta["author_source_verification"]
            if live_meta.get("release_package_pin") is not None:
                plan_doc["release_package_pin"] = live_meta["release_package_pin"]
            if live_meta.get("pin_label"):
                plan_doc["pin_label"] = live_meta["pin_label"]
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        elif not lora and model == "md-1.5":
            arm_runner, live_audit, live_meta = _build_md_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                train_site=train_site,
            )
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_source_verification": live_meta["author_source_verification"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "md_parity_epochs": live_meta["md_parity_epochs"],
                    "md_parity_batches_per_epoch": live_meta["md_parity_batches_per_epoch"],
                    "denoise_epoch_covered": live_meta["denoise_epoch_covered"],
                    "environment_shims": live_meta.get("environment_shims", []),
                }
            )
            if live_meta.get("effective_updates"):
                updates = int(live_meta["effective_updates"])
                plan_doc["updates"] = updates
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        elif not lora and model in _DLESYM_PARITY_MODELS:
            arm_runner, live_audit, live_meta = _build_dlesym_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                author_config=author_config,
                train_site=train_site,
            )
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "environment_shims": live_meta.get("environment_shims", []),
                }
            )
            if live_meta.get("author_source_verification") is not None:
                plan_doc["author_source_verification"] = live_meta["author_source_verification"]
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        elif not lora and model == "samudra-om4":
            arm_runner, live_audit, live_meta = _build_samudra_live_runner(
                model,
                updates=int(updates),
                gpus=int(gpus),
                seed=int(seed),
                out_path=out_path,
                model_ref=model_ref,
                author_source=author_source,
                author_python=author_python,
                train_site=train_site,
            )
            config_audit = live_audit
            plan_doc["config_audit"] = config_audit
            plan_doc.update(
                {
                    "author_source": live_meta["author_source"],
                    "author_python": live_meta["author_python"],
                    "author_config": live_meta["author_config"],
                    "verified_author_config_sha256": live_meta["verified_author_config_sha256"],
                    "shared_data_source": live_meta["shared_data_source"],
                    "shared_data_sha256": live_meta["shared_data_sha256"],
                    "release_wandb_name": live_meta["release_wandb_name"],
                    "release_overrides_from_checkpoint": live_meta["release_overrides_from_checkpoint"],
                    "environment_shims": live_meta.get("environment_shims", []),
                }
            )
            if live_meta.get("author_source_verification") is not None:
                plan_doc["author_source_verification"] = live_meta["author_source_verification"]
            if config_audit["counts"]["x"] > 0:
                bad_keys = [r["key"] for r in config_audit["unexplained"][:6]]
                raise ExecutionError(
                    f"Unexplained config differences before launching parity arms for {model}: {bad_keys}"
                )
        else:
            raise ConfigError(
                f"{model}: live cluster execution requires staged authors' source/config via "
                f"--author-source/--author-config or `aimip train parity {model} --fetch-reference` "
                f"(or pass `--plan-only` on a login node to inspect the pinned reference).",
                field="model",
            )

    assert sc_dir is not None
    write_deterministic_sitecustomize(sc_dir)
    det_env = deterministic_env(sitecustomize_dir=sc_dir, seed=seed, warn_only=False)

    arm_a_name = "lora_run1" if lora else "aimip"
    arm_b_name = "lora_run2" if lora else "author"
    ctx = {
        "model": model,
        "updates": int(updates),
        "gpus": int(gpus),
        "seed": int(seed),
        "lora": lora,
        "out_dir": str(out_path),
        "train_reference": copy.deepcopy(ref if lora else model_ref),
    }

    nondet_op: str | None = None
    repeat_arms: tuple[dict[str, Any], dict[str, Any]] | None = None
    try:
        arm_a = arm_runner(arm_a_name, det_env, ctx)
        arm_b = arm_runner(arm_b_name, det_env, ctx)
    except RuntimeError as exc:
        nondet_op = detect_nondeterministic_op(str(exc))
        if nondet_op is None:
            raise
        # Section 2 fallback: run each arm twice with warn_only=True to measure same-arm spread.
        fallback_env = deterministic_env(sitecustomize_dir=sc_dir, seed=seed, warn_only=True)
        arm_a = arm_runner(arm_a_name, fallback_env, {**ctx, "repeat": 1})
        arm_b = arm_runner(arm_b_name, fallback_env, {**ctx, "repeat": 1})
        arm_a_rep = arm_runner(arm_a_name, fallback_env, {**ctx, "repeat": 2})
        arm_b_rep = arm_runner(arm_b_name, fallback_env, {**ctx, "repeat": 2})
        repeat_arms = (arm_a_rep, arm_b_rep)

    cmp_res = compare_parity_arms(
        arm_a,
        arm_b,
        updates=updates,
        config_audit=config_audit,
        deterministic_mode=(nondet_op is None),
        nondeterministic_op=nondet_op,
        repeat_arms=repeat_arms,
        reported_loss_diff_cause=(model_ref.get("reported_loss_diff_cause") if not lora else None),
    )

    parity_doc: dict[str, Any] = {
        **plan_doc,
        **cmp_res,
    }
    if isinstance(parity_doc.get("train_reference"), dict):
        parity_doc["train_reference"] = copy.deepcopy(parity_doc["train_reference"])
        parity_doc["train_reference"]["status"] = parity_doc["verdict"]
    if parity_doc.get("pin_label"):
        parity_doc["reason"] = f"{parity_doc['reason']} [{parity_doc['pin_label']}]"
    parity_doc["speedup_gate_passed"] = check_speedup_gate(parity_doc, machine=machine_label)
    parity_doc["table_row"] = format_parity_table_row(parity_doc)

    parity_json = out_path / "parity.json"
    _write_json_atomic(parity_json, parity_doc)
    parity_doc["parity_json"] = str(parity_json)

    if update_docs is not None:
        update_parity_docs_table(update_docs, parity_doc)

    return parity_doc
