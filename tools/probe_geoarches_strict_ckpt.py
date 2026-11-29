#!/usr/bin/env python3
"""CPU-only probe:
1. Verify strict=True loading of staged Zenodo ArchesWeather (seeds 0..3) and ArchesWeatherGen checkpoints.
2. Compare the published ArchesWeatherGen `det_model.*` tensors against each seed0..3 and against the
   4-seed elementwise mean of weights, plus inspect staged `aimip-archesweathergen/config.yaml`.

Usage (under venv-emu on Levante):
    python3 tools/probe_geoarches_strict_ckpt.py --data-root /path/to/aimip-data
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# Never write __pycache__ into the verified pinned geoarches source tree.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def _stage_seed_dir(tmp_root: Path, src_dir: Path, norm_file: Path) -> Path:
    from omegaconf import OmegaConf

    dst = tmp_root / src_dir.name
    ckpt_sub = dst / "checkpoints"
    ckpt_sub.mkdir(parents=True, exist_ok=True)
    os.symlink(str(src_dir / "checkpoint.ckpt"), str(ckpt_sub / "checkpoint.ckpt"))
    cfg = OmegaConf.load(str(src_dir / "config.yaml"))
    cfg.merge_with_dotlist([f"stats.module.norm_file={norm_file}"])
    OmegaConf.save(cfg, str(dst / "config.yaml"))
    return dst


def _load_sd(ckpt_path: Path) -> dict[str, Any]:
    import torch

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    return raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw


def _compare_det_weights(label: str, det_sd: dict[str, Any], cand_sd: dict[str, Any]) -> None:
    import torch

    shared = sorted(k for k in det_sd if k in cand_sd)
    missing_in_cand = sorted(k for k in det_sd if k not in cand_sd)
    extra_in_cand = sorted(k for k in cand_sd if k not in det_sd)

    exact = 0
    max_diff = -1.0
    max_key = ""
    sum_mean_diff = 0.0
    n_float = 0
    shape_mismatches = 0

    for k in shared:
        a = det_sd[k].detach().cpu()
        b = cand_sd[k].detach().cpu()
        if tuple(a.shape) != tuple(b.shape):
            shape_mismatches += 1
            continue
        if a.dtype == b.dtype and torch.equal(a, b):
            exact += 1
        diff = (a.float() - b.float()).abs()
        cur_max = float(diff.max().item()) if diff.numel() else 0.0
        if cur_max > max_diff:
            max_diff = cur_max
            max_key = k
        if diff.numel():
            sum_mean_diff += float(diff.mean().item())
            n_float += 1

    avg_diff = (sum_mean_diff / n_float) if n_float else 0.0
    print(
        f"  vs {label:16s}: shared={len(shared)} missing={len(missing_in_cand)} "
        f"extra={len(extra_in_cand)} shape_mismatch={shape_mismatches} "
        f"exact_equal={exact}/{len(shared)} max_abs_diff={max_diff:.6e} "
        f"mean_abs_diff={avg_diff:.6e} (worst={max_key})"
    )


def _probe_det_model(aw_root: Path) -> None:
    import torch
    from omegaconf import OmegaConf

    gen_dir = aw_root / "aimip-archesweathergen"
    gen_cfg_path = gen_dir / "config.yaml"
    print("=== published aimip-archesweathergen/config.yaml ===")
    if gen_cfg_path.is_file():
        gcfg = OmegaConf.load(str(gen_cfg_path))
        mod_blk = OmegaConf.select(gcfg, "module.module")
        dl_blk = OmegaConf.select(gcfg, "dataloader.dataset")
        print(f"  module.module.load_deterministic_model: {OmegaConf.select(gcfg, 'module.module.load_deterministic_model')}")
        print(f"  module.module.learn_residual: {OmegaConf.select(gcfg, 'module.module.learn_residual')}")
        print(f"  module.module.conditional: {OmegaConf.select(gcfg, 'module.module.conditional')}")
        print(f"  dataloader.dataset._target_: {OmegaConf.select(gcfg, 'dataloader.dataset._target_')}")
        print(f"  dataloader.dataset.pred_path: {OmegaConf.select(gcfg, 'dataloader.dataset.pred_path')}")
        if mod_blk is None or dl_blk is None:
            print(f"  top_keys: {list(gcfg.keys())}")
    else:
        print(f"  missing: {gen_cfg_path}")

    gen_sd = _load_sd(gen_dir / "checkpoint.ckpt")
    det_sd = {k[len("det_model."):]: v for k, v in gen_sd.items() if k.startswith("det_model.")}
    non_det_sd = {k: v for k, v in gen_sd.items() if not k.startswith("det_model.")}
    print(f"=== published aimip-archesweathergen det_model.* comparison ===")
    print(f"  gen_sd_total={len(gen_sd)}  non_det={len(non_det_sd)}  det_model={len(det_sd)}")
    print(f"  det_model sample keys[:5]: {sorted(det_sd.keys())[:5]}")

    seed_sds: list[dict[str, Any]] = []
    for i in range(4):
        sd_i = _load_sd(aw_root / f"aimip-archesweather-m-seed{i}" / "checkpoint.ckpt")
        seed_sds.append(sd_i)
        _compare_det_weights(f"seed{i}", det_sd, sd_i)

    # 4-seed elementwise mean of weights
    common_seed_keys = sorted(set(seed_sds[0]).intersection(*seed_sds[1:]))
    mean_sd: dict[str, Any] = {}
    for k in common_seed_keys:
        tensors = [s[k].detach().cpu() for s in seed_sds]
        if all(t.is_floating_point() for t in tensors):
            mean_sd[k] = torch.stack([t.float() for t in tensors], dim=0).mean(dim=0).to(dtype=tensors[0].dtype)
        else:
            mean_sd[k] = tensors[0]
    _compare_det_weights("4-seed weight mean", det_sd, mean_sd)


def _probe_non_det_strict(geo_dir: Path, aw_root: Path) -> None:
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    norm_file = aw_root / "stats" / "daily_averaged_aimip_norm_stats.nc"
    residual_file = aw_root / "stats" / "residual_std_aimip_213852624.nc"
    config_dir = str(geo_dir / "geoarches" / "configs")
    gen_sd = _load_sd(aw_root / "aimip-archesweathergen" / "checkpoint.ckpt")
    non_det_sd = {k: v for k, v in gen_sd.items() if not k.startswith("det_model.")}

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg_gen = compose(
            config_name="config",
            overrides=[
                "experiment=aimip_archesweathergen",
                f"stats.module.norm_file={norm_file}",
                f"module.compute_state_scaler_args.residual_stats_path={residual_file}",
                "module.module.load_deterministic_model=false",
            ],
        )
        OmegaConf.resolve(cfg_gen)
        mod_gen = instantiate(cfg_gen.module.module, cfg_gen.module, cfg_gen.stats)

    model_sd = mod_gen.state_dict()
    param_names = {n for n, _ in mod_gen.named_parameters()}
    missing = sorted(k for k in model_sd if k not in non_det_sd)
    unexpected = sorted(k for k in non_det_sd if k not in model_sd)
    missing_params = [k for k in missing if k in param_names]
    print("=== archesweathergen non-det diffusion weights strict check (load_deterministic_model=false) ===")
    print(f"  model_sd={len(model_sd)}  non_det_sd={len(non_det_sd)}")
    print(f"  missing_total={len(missing)} (params={len(missing_params)}, buffers={len(missing) - len(missing_params)})")
    if missing:
        print(f"    missing[:10]: {missing[:10]}")
    print(f"  unexpected_total={len(unexpected)}")
    if unexpected:
        print(f"    unexpected[:10]: {unexpected[:10]}")
    shape_dtype_diff = [
        k for k, exp in model_sd.items()
        if k in non_det_sd and (tuple(non_det_sd[k].shape) != tuple(exp.shape) or non_det_sd[k].dtype != exp.dtype)
    ]
    print(f"  shape_dtype_diff={len(shape_dtype_diff)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=os.environ.get("AIMIP_DATA", ""),
        help="Path to AIMIP data root containing models/archesweather/.",
    )
    parser.add_argument(
        "--geoarches",
        default=os.environ.get("AIMIP_GEOARCHES_CODE", ""),
        help="Path to geoarches@4d0c77a1 tree (defaults to <venv-parent>/geoarches).",
    )
    args = parser.parse_args()

    if not args.data_root:
        raise SystemExit("Pass --data-root or set AIMIP_DATA.")
    data_root = Path(args.data_root).resolve()

    if args.geoarches:
        geo_dir = Path(args.geoarches).resolve()
    else:
        geo_dir = Path(sys.executable).resolve().parents[2] / "geoarches"
    if not (geo_dir / "geoarches").is_dir():
        raise SystemExit(f"geoarches package not found under {geo_dir}")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["GIT_PYTHON_REFRESH"] = "quiet"
    sys.path.insert(0, str(geo_dir))

    aw_root = data_root / "models" / "archesweather"
    _probe_det_model(aw_root)
    _probe_non_det_strict(geo_dir, aw_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
