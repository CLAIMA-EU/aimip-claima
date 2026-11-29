"""Training configuration and paired smoke trajectories for the SamudrACE checkpoints."""

import os
import tempfile

from ..errors import ConfigError


def plan_extra(spec, init_mode, opts):
    from fme.core.device import force_cpu
    from fme.coupled.stepper import CoupledStepperConfig
    from ..train_exec import _torch_load

    with force_cpu():
        state = _torch_load(opts["init"]["checkpoint_path"])["stepper"]
        config = CoupledStepperConfig.from_state(state["config"])
        extra = {"stepper": config.get_state(), "inner_steps": config.n_inner_steps,
                "ocean_hours": int(config.ocean_timestep.total_seconds() // 3600),
                "atmosphere_hours": int(config.atmosphere_timestep.total_seconds() // 3600),
                "ocean_ic": spec.ocean_ic_files[0] if spec.ocean_ic_files else None}
        if opts["fme_version"] == "2026.5.1":
            extra["inline_start_indices"] = [0] * (opts["resources"]["nodes"] * opts["resources"]["gpus_per_node"])
        return extra


def configure(cfg, plan):
    from ..train_plan import _SHIELD_LOSS_WEIGHTS, _dataset_block

    cfg["stepper"] = plan["backend_extra"]["stepper"]
    s = plan["schedule"]
    cfg["stepper_training"] = {
        "n_coupled_steps": s["n_forward_steps"],
        "atmosphere": {"loss": {"type": s["loss"]}},
        "ocean": {"loss": {"type": "MSE"}},
        "parameter_init": {"checkpoint_path": plan["init"]["checkpoint_path"]}
        if plan["init"]["mode"] == "checkpoint" else {},
    }
    if plan["model"] == "samudrace-cm4":
        # Authors' cm4-piControl/finetune-config.yaml (ai2cm/ace@4ca6589b5189).
        atmos_weights = {k: v for k, v in _SHIELD_LOSS_WEIGHTS.items() if k != "PRESsfc"}
        atmos_weights["PRATEsfc"] = 0.5
        cfg["ema"] = {"decay": 0.999}
        cfg["validate_using_ema"] = True
        cfg["optimization"]["kwargs"] = {"fused": True, "weight_decay": 0.01}
        cfg["optimization"]["use_gradient_accumulation"] = True
        cfg["optimization"]["scheduler"] = {"type": "CosineAnnealingLR"}
        cfg["stepper_training"]["ocean"]["loss_contributions"] = {"n_steps": 4, "weight": 1.0}
        cfg["stepper_training"]["atmosphere"]["loss"]["weights"] = atmos_weights
        cfg["stepper_training"]["atmosphere"]["loss_contributions"] = {"n_steps": 2, "weight": 1.0}
    elif plan["smoke"]:
        # Run the whole coupling interval but keep gradients for its last atmosphere
        # step and the ocean update to limit peak activation memory.
        atmos = cfg["stepper_training"]["atmosphere"]
        if plan["fme_version"] == "2026.5.1":
            atmos["loss_contributions"] = {"optimize_last_step_only": True}
        else:
            atmos["optimize_last_step_only"] = True
    for split, key in (("train", "train_loader"), ("valid", "validation_loader")):
        data = plan["data"][split]
        cfg[key]["dataset"] = {
            realm: _dataset_block(data["realms"][realm] if "realms" in data
                                  else {**data, "path": os.path.join(data["path"], realm)})
            for realm in ("atmosphere", "ocean")
        }
        cfg[key].pop("sample_with_replacement", None)
    if plan["fme_version"] == "2026.5.1":
        valid = cfg["validation_loader"]["dataset"]
        if any(part.get("subset") for part in valid.values()):
            raise ConfigError("Coupled inline validation needs a separate unsliced validation directory.")
        # Older plans bind their original list into the config digest.
        indices = plan["backend_extra"].get("inline_start_indices", list(range(plan["resources"]["gpus_per_node"])))
        cfg["inference"] = {"loader": {"dataset": valid, "num_data_workers": 0,
                                       "start_indices": {"list": indices}},
                            "n_coupled_steps": 1, "coupled_steps_in_memory": 1,
                            "epochs": {"start": s["epochs"] + 1}}


def write_synthetic(plan):
    import netCDF4
    import numpy as np
    import torch
    import xarray as xr
    from fme.core.dataset.utils import get_horizontal_coordinates
    from fme.core.device import force_cpu
    from fme.coupled.stepper import load_coupled_stepper

    with force_cpu():
        model = load_coupled_stepper(plan["init"]["checkpoint_path"])
    cfg = model._config
    sch = plan["schedule"]
    horizon = sch["n_forward_steps"]
    req = cfg.get_evaluation_window_data_requirements(horizon)
    summary = {}
    for split in ("train", "valid"):
        batches = sch["batches_per_epoch"] if split == "train" else 1
        n_ocean = batches * sch["batch_size"] + horizon
        rng = np.random.default_rng(sch["seed"] + int(split == "valid"))
        for realm, count, names in (
            ("ocean", n_ocean, req.ocean_requirements.names),
            ("atmosphere", (n_ocean - 1) * cfg.n_inner_steps + 1, req.atmosphere_requirements.names),
        ):
            info = getattr(model.training_dataset_info, realm)
            if info.get_state()["horizontal_coordinates"] is None:
                ic = plan["smoke_ic"] if realm == "atmosphere" else plan["backend_extra"]["ocean_ic"]
                if not ic:
                    raise ConfigError(f"Stage a registered {realm} IC to supply the missing checkpoint grid.")
                with xr.open_dataset(ic, decode_times=False) as initial:
                    grid, _ = get_horizontal_coordinates(initial, "latlon", dtype=None)
                if tuple(grid.shape) != tuple(info.img_shape):
                    raise ConfigError(f"The registered {realm} IC grid differs from the checkpoint shape.")
            else:
                grid = info.horizontal_coordinates
            dims = tuple(grid.dims)
            shape = tuple(len(grid.coords[k]) for k in dims)
            component = getattr(model, realm)
            stats = component.normalizer.get_state()
            means, stds = stats["means"], stats["stds"]
            root = os.path.join(plan["data"][split]["path"], realm)
            os.makedirs(root, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=root, prefix=".shard-")
            os.close(fd)
            try:
                with netCDF4.Dataset(tmp, "w") as ds:
                    ds.createDimension("time", count)
                    t = ds.createVariable("time", "i8", ("time",))
                    t.units = "hours since " + ("2000" if split == "train" else "2002") + "-01-01"
                    t.calendar = plan["calendar"]
                    t[:] = np.arange(count) * plan["backend_extra"][realm + "_hours"]
                    for k in dims:
                        ds.createDimension(k, len(grid.coords[k]))
                        ds.createVariable(k, "f4", (k,))[:] = grid.coords[k]
                    vertical = info.vertical_coordinate
                    for key in ("ak", "bk", "idepth"):
                        for i, value in enumerate(getattr(vertical, key, ())):
                            ds.createVariable(f"{key}_{i}", "f4").assignValue(float(value))
                    if getattr(vertical, "deptho", None) is not None:
                        ds.createVariable("deptho", "f4", dims)[:] = vertical.deptho.cpu().numpy()
                    masks = (info.get_state().get("mask_provider") or {}).get("masks", {})
                    for key, mask in masks.items():
                        ds.createVariable(key, "f4", dims)[:] = mask.cpu().numpy()
                    output_masker = None
                    if masks:
                        if plan["fme_version"] == "2026.5.1":
                            output_masker = info.mask_provider.build_output_masker()
                        else:
                            output_masker = info.spatial_mask_provider.build_output_spatial_masker()
                    for key in sorted(set(names) - {"x", "y", "z"} - set(ds.variables)):
                        var = ds.createVariable(key, "f4", ("time", *dims))
                        metadata = info.variable_metadata.get(key)
                        var.long_name = metadata.long_name if metadata else key
                        var.units = metadata.units if metadata else "1"
                        # FME excludes invalid predictions from loss using the TARGET NaNs.
                        invalid = None
                        if output_masker is not None and key in component.out_names:
                            template = torch.zeros(shape, dtype=torch.float32, device="cpu")
                            invalid = output_masker({key: template})[key].isnan().numpy()
                        mean, std = float(means.get(key, 0.0)), float(stds.get(key, 1.0))
                        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
                            raise ConfigError(f"Invalid {realm} normalization for {key}: mean={mean}, std={std}")
                        for i in range(count):
                            values = rng.standard_normal(shape, dtype=np.float32)
                            values *= 0.1 * std
                            values += mean
                            if "fraction" in key:
                                np.clip(values, 0, 1, out=values)
                            if invalid is not None:
                                values[invalid] = np.nan
                            var[i] = values
                os.replace(tmp, os.path.join(root, "data.nc"))
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            summary[split + "_" + realm + "_times"] = count
    return summary
