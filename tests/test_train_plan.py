"""Tests for `aimip.train_site`, `aimip.train_plan`, Python/bash training gate parity,
inference byte-identity, and torch/fme-free CLI imports.
"""

from __future__ import annotations

import copy
import json
import os
import pathlib
import subprocess
import sys
from typing import Any

import pytest
import yaml

from aimip.cli import main
from aimip.errors import ConfigError, RegistryError, ValidationError
from aimip.submit import check_job_script
from aimip.train_plan import (
    CONFIG_FILE,
    PLAN_FILE,
    SCRIPT_FILE,
    SMOKE_DEFAULTS,
    TRAIN_MODELS,
    _data_spec,
    build_fme_train_config,
    build_train_plan,
    check_train_job_script,
    load_plan,
    parse_lora,
    plan_digest,
    render_plan_card,
    render_train_config,
    render_train_sbatch,
    verify_train_files,
    write_train_run,
)
from aimip.train_site import (
    CHANGE_ME,
    PRESET_NAMES,
    init_train_site,
    load_preset,
    load_train_site,
    require_job_ready,
    site_check,
    validate_train_site,
)

from conftest import sha256_path, write_fake_ic_netcdf

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TRAIN_GATE_CASES_PATH = REPO_ROOT / "tests" / "wrapper" / "train_gate_cases.json"
WRAPPER_TEMPLATE_PATH = REPO_ROOT / "container" / "aimip-wrapper.in"
TRAIN_GATE_CASES: list[dict[str, Any]] = json.loads(
    TRAIN_GATE_CASES_PATH.read_text(encoding="utf-8")
)


def _extract_bash_fn(wrapper_text: str, fn_name: str) -> str:
    """Extract a top-level bash function definition (`fn_name() { ... }`) from aimip-wrapper.in."""
    marker = f"{fn_name}() {{"
    start = wrapper_text.find(marker)
    assert start != -1, f"function {fn_name} not found in {WRAPPER_TEMPLATE_PATH}"
    end = wrapper_text.find("\n}\n", start)
    assert end != -1, f"closing brace for {fn_name} not found in {WRAPPER_TEMPLATE_PATH}"
    return wrapper_text[start : end + 2]


@pytest.fixture
def train_playground(
    tmp_path: pathlib.Path,
    allow_tmp_run_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Complete offline playground with all 7 Phase-1 fme models, one coupled model, and user data dirs."""
    monkeypatch.delenv("AIMIP_TRAIN_SITE_CONFIG", raising=False)
    pg_dir = tmp_path / "train_pg"
    runs_dir = allow_tmp_run_root / "train-runs"
    pg_dir.mkdir()
    runs_dir.mkdir()
    (pg_dir / "bin").mkdir()
    wrapper = pg_dir / "bin" / "aimip"
    wrapper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    wrapper.chmod(0o755)

    models_entries: list[dict[str, Any]] = []
    ckpts: dict[str, pathlib.Path] = {}
    shas: dict[str, str] = {}
    calendars = {
        "ace2-era5": "proleptic_gregorian",
        "ace2-shield": "julian",
        "ace2-eamv3": "noleap",
        "ace2-som": "proleptic_gregorian",
        "ace2s-shield-plus": "julian",
        "hiro-ace": "julian",
        "ace2s": "julian",
    }
    for idx, model in enumerate(sorted(TRAIN_MODELS)):
        ckpt = pg_dir / "models" / model / "ckpt.tar"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(f"fake-ckpt-bytes-for-{model}-{idx}".encode("utf-8"))
        sha = sha256_path(ckpt)
        ckpts[model] = ckpt
        shas[model] = sha
        ic_path = write_fake_ic_netcdf(
            pg_dir / "models" / model / "ic" / "ic_1979.nc",
            ["1979-01-01T00:00:00"],
            calendar=calendars[model],
            seed=idx + 1,
        )
        forcing_dir = pg_dir / "inputs" / model / "amip-hist"
        forcing_dir.mkdir(parents=True, exist_ok=True)
        (forcing_dir / "forcing_1979.nc").write_bytes(b"f" * 64)
        models_entries.append(
            {
                "name": model,
                "family": "fme",
                "fme_module": "fme.ace.inference",
                "fme_version": "2026.5.1",
                "calendar": calendars[model],
                "checkpoint": f"${{PLAYGROUND}}/models/{model}/ckpt.tar",
                "checkpoint_sha256": sha,
                "ic_files": [f"${{PLAYGROUND}}/models/{model}/ic/ic_1979.nc"],
                "forcing_sets": [
                    {
                        "name": "amip-hist",
                        "dir": f"${{PLAYGROUND}}/inputs/{model}/amip-hist",
                        "window": ["1979-01-01T00:00:00", "2014-12-31T18:00:00"],
                    }
                ],
                "timestep_hours": 6,
                "stochastic": bool(TRAIN_MODELS[model]["lora"]),
                "default_n_ensemble_per_ic": 1,
                "notes": f"Synthetic test entry for {model}",
            }
        )

    # Also add a coupled non-Phase-1 model to verify rejection (must satisfy full registry.py schema).
    coupled_ckpt = pg_dir / "models" / "samudrace-cm4" / "ckpt.tar"
    coupled_ckpt.parent.mkdir(parents=True, exist_ok=True)
    coupled_ckpt.write_bytes(b"fake-samudrace-cm4-ckpt")
    coupled_ic_dir = pg_dir / "models" / "samudrace-cm4" / "ic"
    coupled_ic_dir.mkdir(parents=True, exist_ok=True)
    (coupled_ic_dir / "atmo_ic.nc").write_bytes(b"fake-coupled-atmo-ic")
    (coupled_ic_dir / "ocean_ic.nc").write_bytes(b"fake-coupled-ocean-ic")
    coupled_forcing = pg_dir / "inputs" / "samudrace-cm4" / "picontrol"
    coupled_ocean_forcing = pg_dir / "inputs" / "samudrace-cm4" / "picontrol_ocean"
    coupled_forcing.mkdir(parents=True, exist_ok=True)
    coupled_ocean_forcing.mkdir(parents=True, exist_ok=True)
    (coupled_forcing / "forcing.nc").write_bytes(b"fake-coupled-atmo-forcing")
    (coupled_ocean_forcing / "ocean_forcing.nc").write_bytes(b"fake-coupled-ocean-forcing")
    models_entries.append(
        {
            "name": "samudrace-cm4",
            "family": "fme",
            "fme_module": "fme.coupled.inference",
            "fme_version": "2026.5.1",
            "calendar": "noleap",
            "checkpoint": "${PLAYGROUND}/models/samudrace-cm4/ckpt.tar",
            "checkpoint_sha256": sha256_path(coupled_ckpt),
            "ic_files": ["${PLAYGROUND}/models/samudrace-cm4/ic/atmo_ic.nc"],
            "ocean_ic_files": ["${PLAYGROUND}/models/samudrace-cm4/ic/ocean_ic.nc"],
            "forcing_sets": [
                {
                    "name": "picontrol",
                    "dir": "${PLAYGROUND}/inputs/samudrace-cm4/picontrol",
                    "ocean_dir": "${PLAYGROUND}/inputs/samudrace-cm4/picontrol_ocean",
                    "window": ["1979-01-01T00:00:00", "1980-12-31T00:00:00"],
                }
            ],
            "timestep_hours": 120,
            "stochastic": False,
            "default_n_ensemble_per_ic": 1,
            "notes": "Coupled model (out of Phase-1 scope)",
        }
    )

    reg_path = pg_dir / "registry.json"
    reg_path.write_text(
        json.dumps({"schema_version": 2, "models": models_entries}, indent=2),
        encoding="utf-8",
    )

    train_data_dir = pg_dir / "train_data" / "train"
    valid_data_dir = pg_dir / "train_data" / "valid"
    train_data_dir.mkdir(parents=True)
    valid_data_dir.mkdir(parents=True)
    (train_data_dir / "shard_01.nc").write_bytes(b"train-shard-01-payload")
    (train_data_dir / "shard_02.nc").write_bytes(b"train-shard-02-payload")
    (valid_data_dir / "val_01.nc").write_bytes(b"valid-shard-01-payload")

    site_path, site_doc = init_train_site(
        preset="levante",
        out_path=str(pg_dir / "train-site.json"),
        account="proj_gpu",
        overwrite=True,
    )

    (pg_dir / "site.json").write_text(
        json.dumps(
            {
                "name": "levante",
                "scheduler": "slurm",
                "runtime": "apptainer",
                "sbatch": {
                    "partition": "gpu",
                    "account": "proj_gpu",
                    "gres": "gpu:a100_80:1",
                    "cpus_per_task": 32,
                    "mem": "64G",
                    "max_time": "12:00:00",
                },
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("AIMIP_PLAYGROUND", str(pg_dir))
    monkeypatch.setenv("AIMIP_REGISTRY", str(reg_path))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(runs_dir))
    monkeypatch.setenv("AIMIP_TRAIN_SITE_CONFIG", site_path)
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "sha256:trainimage0001")

    return {
        "pg_dir": pg_dir,
        "runs_dir": runs_dir,
        "scratch_sim": allow_tmp_run_root,
        "registry_path": reg_path,
        "ckpts": ckpts,
        "shas": shas,
        "train_data_dir": train_data_dir,
        "valid_data_dir": valid_data_dir,
        "site_path": site_path,
        "site": site_doc,
        "wrapper": wrapper,
    }


# ----------------------------------------------------------------------------- train_site.py


@pytest.mark.parametrize("preset", PRESET_NAMES)
def test_all_shipped_train_site_presets_validate(preset: str) -> None:
    doc = load_preset(preset)
    assert doc["site"] == preset
    assert doc["schema"] == "aimip-train-site v1"
    # Every shipped preset keeps account as CHANGE_ME until initialised.
    assert doc["slurm"]["account"] == CHANGE_ME
    with pytest.raises(ConfigError, match="CHANGE_ME"):
        require_job_ready(doc)


def test_validate_train_site_rejects_malformed_profiles() -> None:
    base = load_preset("levante")
    base["slurm"]["account"] = "proj_gpu"
    require_job_ready(base)

    # Unknown top-level key
    bad = copy.deepcopy(base)
    bad["extra_unknown"] = 1
    with pytest.raises(ValidationError, match="unknown key"):
        validate_train_site(bad)

    # Unknown nested key
    bad = copy.deepcopy(base)
    bad["slurm"]["extra_key"] = "x"
    with pytest.raises(ValidationError, match="unknown key"):
        validate_train_site(bad)

    # Bool where int expected
    bad = copy.deepcopy(base)
    bad["gpu"]["per_node"] = True
    with pytest.raises(ValidationError, match="integer"):
        validate_train_site(bad)

    # Accelerator / gpu_flag mismatch (failure test: wrong site profile)
    bad = copy.deepcopy(base)
    bad["container"]["gpu_flag"] = "--rocm"
    with pytest.raises(ValidationError, match="disagree"):
        validate_train_site(bad)

    # image_variant mismatch with arch
    bad = copy.deepcopy(base)
    bad["image_variant"] = "cuda-aarch64"
    with pytest.raises(ValidationError, match="image_variant"):
        validate_train_site(bad)

    # mem_per_gpu="0" requires exclusive=True
    bad = copy.deepcopy(base)
    bad["slurm"]["mem_per_gpu"] = "0"
    bad["slurm"]["exclusive"] = False
    with pytest.raises(ValidationError, match="exclusive"):
        validate_train_site(bad)

    # cpus_per_gpu * per_node > usable_cores
    bad = copy.deepcopy(base)
    bad["slurm"]["cpus_per_gpu"] = 64
    with pytest.raises(ValidationError, match="usable_cores"):
        validate_train_site(bad)

    # gres_template missing {n}
    bad = copy.deepcopy(base)
    bad["slurm"]["gres_template"] = "gpu:a100_80:1"
    with pytest.raises(ValidationError, match=r"\{n\}"):
        validate_train_site(bad)

    # unsafe extra_binds path
    bad = copy.deepcopy(base)
    bad["container"]["extra_binds"] = ["/opt/../etc"]
    with pytest.raises(ValidationError):
        validate_train_site(bad)


def test_init_and_load_train_site_roundtrip_and_symlink_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AIMIP_TRAIN_SITE_CONFIG", raising=False)
    target = tmp_path / "train-site.json"
    p, doc = init_train_site(
        preset="mn5",
        out_path=str(target),
        account="ehpc01",
        partition="acc",
        qos="acc_ehpc",
    )
    assert p == str(target)
    assert doc["slurm"]["account"] == "ehpc01"
    assert doc["slurm"]["qos"] == "acc_ehpc"

    # Refuses overwrite without --overwrite
    with pytest.raises(ConfigError, match="exists"):
        init_train_site(preset="levante", out_path=str(target), account="proj_gpu")

    # Overwrites cleanly with --overwrite and supports account='none'
    _, doc2 = init_train_site(
        preset="levante",
        out_path=str(target),
        account="none",
        overwrite=True,
    )
    assert doc2["slurm"]["account"] == ""
    loaded_path, loaded_doc = load_train_site(str(target))
    assert loaded_path == str(target)
    assert loaded_doc == doc2

    # Refuses symlinked profile
    link = tmp_path / "link-site.json"
    os.symlink(target, link)
    with pytest.raises(ValidationError, match="symlink"):
        load_train_site(str(link))


def test_site_check_detects_wrong_site_profile_arch_and_rocm_mismatch() -> None:
    """Failure test: wrong site profile (ROCm profile on CUDA image, or aarch64 on x86_64)."""
    levante = load_preset("levante")
    levante["slurm"]["account"] = "proj_gpu"
    res_ok = site_check(levante, machine="x86_64")
    assert res_ok["ok"] is True

    # LUMI (rocm-x86_64) checked against a CUDA x86_64 image must fail image_variant (and max_time CHANGE_ME)
    lumi = load_preset("lumi")
    lumi["slurm"]["account"] = "project_465000001"
    lumi["slurm"]["max_time"] = "24:00:00"
    res_rocm = site_check(lumi, machine="x86_64")
    assert res_rocm["ok"] is False
    by_name = {c["check"]: c for c in res_rocm["checks"]}
    assert by_name["arch"]["ok"] is True
    assert by_name["image_variant"]["ok"] is False

    # JUPITER (aarch64) checked on an x86_64 host must fail arch and image_variant
    jupiter = load_preset("jupiter")
    jupiter["slurm"]["account"] = "jsc_acct"
    res_arm = site_check(jupiter, machine="x86_64")
    assert res_arm["ok"] is False
    by_name_arm = {c["check"]: c for c in res_arm["checks"]}
    assert by_name_arm["arch"]["ok"] is False
    assert by_name_arm["image_variant"]["ok"] is False


# ----------------------------------------------------------------------------- train_plan.py


@pytest.mark.parametrize("model", sorted(TRAIN_MODELS))
def test_build_plan_and_fme_config_for_all_seven_phase1_models(
    model: str,
    train_playground: dict[str, Any],
) -> None:
    td = _data_spec(
        str(train_playground["train_data_dir"]),
        "*.nc",
        "netcdf4",
        None,
        None,
        label="data",
        hash_content=False,
    )
    vd = _data_spec(
        str(train_playground["valid_data_dir"]),
        "*.nc",
        "netcdf4",
        None,
        None,
        label="valid-data",
        hash_content=False,
    )
    out = train_playground["runs_dir"] / f"run_{model}"
    plan = build_train_plan(
        model=model,
        run_dir=str(out),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        init_mode="checkpoint",
        data=td,
        valid=vd,
        epochs=2,
        segment_epochs=1,
        batch_size=2,
        batches_per_epoch=(6 if model in {"ace2s", "hiro-ace"} else 5),  # X-SHiELD time_buffer=1: even count
        n_forward_steps=2,
        lr=1.0e-5,
        seed=42,
        gpus=1,
        nodes=1,
    )
    assert plan["model"] == model
    assert plan["fme_module"] == "fme.ace.train"
    assert plan["digest"] == plan_digest(plan)

    cfg = build_fme_train_config(plan)
    assert cfg["experiment_dir"] == f"{out}/train"
    assert cfg["save_checkpoint"] is True
    assert cfg["max_epochs"] == 2
    assert cfg["segment_epochs"] == 1
    assert cfg["evaluate_before_training"] is False
    assert cfg["inference"] is None
    assert cfg["logging"] == {"log_to_screen": True, "log_to_file": True, "log_to_wandb": False}
    assert cfg["stepper"] == {"checkpoint_path": str(train_playground["ckpts"][model])}
    assert cfg["stepper_training"]["n_forward_steps"] == 2
    if model in {"ace2s-shield-plus", "ace2s", "hiro-ace"}:
        _assert_shield_recipe(cfg, precip_weight=0.5)
    elif model == "ace2-era5":
        assert cfg["stepper_training"]["loss"] == {
            "type": "MSE", "kwargs": {}, "weights": {
                "air_temperature_0": 0.5, "air_temperature_1": 0.5, "eastward_wind_0": 0.5,
                "northward_wind_0": 0.5, "specific_total_water_0": 0.5, "specific_total_water_1": 0.25,
                "specific_total_water_2": 0.5, "PRATEsfc": 0.5, "DLWRFsfc": 2, "ULWRFsfc": 5,
                "USWRFsfc": 2, "DSWRFsfc": 2, "USWRFtoa": 2, "tendency_of_total_water_path_due_to_advection": 0.5,
            },
        }
        assert cfg["validation_loader"]["dataset"]["subset"]["step"] == 3
        assert cfg["ema"] == {"decay": 0.999} and cfg["validate_using_ema"]
    elif model in {"ace2-som", "ace2-shield"}:
        assert cfg["stepper_training"]["loss"] == {
            "type": "MSE", "kwargs": {}, "weights": {
                "air_temperature_0": 0.5, "air_temperature_1": 0.5, "eastward_wind_0": 0.5,
                "northward_wind_0": 0.5, "specific_total_water_0": 0.5, "specific_total_water_1": 0.25,
                "specific_total_water_2": 0.5, "PRATEsfc": 0.5, "h500": 10.0, "TMP850": 5.0,
                "Q2m": 0.5, "DLWRFsfc": 2.0, "ULWRFsfc": 5.0, "USWRFsfc": 2.0, "DSWRFsfc": 2.0,
                "USWRFtoa": 2.0, "tendency_of_total_water_path_due_to_advection": 0.5,
            },
        }
        assert cfg["ema"] == {"decay": 0.999} and cfg["validate_using_ema"]
    else:
        assert cfg["stepper_training"]["loss"] == {"type": TRAIN_MODELS[model]["loss"]}
    assert cfg["stepper_training"]["parameter_init"] == {
        "weights_path": str(train_playground["ckpts"][model])
    }
    paper_models = {"ace2s-shield-plus", "ace2-era5", "ace2-som", "ace2-shield", "ace2s", "hiro-ace"}
    assert cfg["optimization"] == {
        "optimizer_type": "AdamW",
        "lr": 1.0e-5,
        "enable_automatic_mixed_precision": False,
        **({"use_gradient_accumulation": (model not in {"ace2-shield", "ace2-som"}), "kwargs": {"fused": True, "weight_decay": 0.01}}
           if model in paper_models else {}),
    }
    # ace2s and hiro-ace: authors' time_buffer=1 gives two updates per sampled batch (6 // 2 x batch 2).
    assert cfg["train_loader"]["sample_with_replacement"] == (6 if model in {"ace2s", "hiro-ace"} else 10)
    if model in {"ace2s", "hiro-ace"}:
        assert cfg["train_loader"]["time_buffer"] == 1
    assert cfg["validation_loader"]["num_data_workers"] == 4

    # Rendered YAML parses back cleanly and matches build_fme_train_config
    rendered = render_train_config(plan)
    assert yaml.safe_load(rendered) == cfg

    # Rendered sbatch passes the training gate and is rejected by the inference gate
    paths = write_train_run(plan)
    check_train_job_script(paths["script"], str(out), str(train_playground["pg_dir"]))
    with pytest.raises(ValidationError):
        check_job_script(paths["script"], str(out), str(train_playground["pg_dir"]))


def test_init_modes_scratch_own_checkpoint_and_lora(
    train_playground: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aimip.train_plan as tp

    td = _data_spec(str(train_playground["train_data_dir"]), "*.nc", "netcdf4", None, None, label="data", hash_content=False)
    vd = _data_spec(str(train_playground["valid_data_dir"]), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False)

    stats = {"network": {"means": {"x": 0}, "stds": {"x": 1}}, "loss": {"means": {"x": 0}, "stds": {"x": 2}}}
    monkeypatch.setattr(tp, "_checkpoint_normalization", lambda path: stats)
    scratch_plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "scratch_run"),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        init_mode="scratch",
        data=td,
        valid=vd,
        epochs=1,
        lr=1e-4,
        amp=True,
    )
    scratch_cfg = build_fme_train_config(scratch_plan)
    step = scratch_cfg["stepper"]["step"]["config"]
    assert step["normalization"] == stats
    assert step["builder"]["type"] == "NoiseConditionedSFNO"
    assert step["builder"]["config"]["embed_dim"] == 384 and step["builder"]["config"]["noise_embed_dim"] == 0
    assert scratch_cfg["stepper_training"]["parameter_init"] == {}
    assert scratch_cfg["optimization"]["enable_automatic_mixed_precision"] is True

    # Own checkpoint (caller-owned under visible root)
    own_ckpt = train_playground["runs_dir"] / "my_base.tar"
    own_ckpt.write_bytes(b"my-custom-trained-weights")
    own_plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "own_ckpt_run"),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        init_mode="checkpoint",
        own_checkpoint=str(own_ckpt),
        data=td,
        valid=vd,
        epochs=1,
        lr=1e-5,
    )
    assert own_plan["init"]["checkpoint_source"] == "own"
    assert own_plan["init"]["checkpoint_sha256"] == sha256_path(own_ckpt)

    # parse_lora validation
    assert parse_lora(None) is None
    assert parse_lora("8") == {"rank": 8, "alpha": 8.0}
    assert parse_lora("8:16.5") == {"rank": 8, "alpha": 16.5}
    for bad in ("0", "2000", "abc", "-4", "8:"):
        with pytest.raises(ValidationError):
            parse_lora(bad)

    # Deterministic model refuses --lora
    with pytest.raises(ConfigError, match="no native LoRA"):
        build_train_plan(
            model="ace2-era5",
            run_dir=str(train_playground["runs_dir"] / "bad_lora_det"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            lora=parse_lora("8"),
            data=td,
            valid=vd,
            epochs=1,
            lr=1e-5,
        )

    # --lora with --init scratch refused
    with pytest.raises(ConfigError, match="--init checkpoint"):
        build_train_plan(
            model="ace2s-shield-plus",
            run_dir=str(train_playground["runs_dir"] / "bad_lora_scratch"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            init_mode="scratch",
            lora=parse_lora("8"),
            data=td,
            valid=vd,
            epochs=1,
            lr=1e-5,
        )

    # Stochastic model with --lora uses materialized stepper config + frozen exclude *lora*
    fake_stepper_cfg = {
        "step": {
            "type": "single_module",
            "config": {
                "builder": {
                    "type": "NoiseConditionedSFNO",
                    "config": {"embed_dim": 64, "lora_rank": 8, "lora_alpha": 16.0},
                }
            },
        }
    }
    monkeypatch.setattr(tp, "_materialize_lora_stepper", lambda ckpt, lora, net: fake_stepper_cfg)
    lora_plan = build_train_plan(
        model="ace2s-shield-plus",
        run_dir=str(train_playground["runs_dir"] / "lora_ok"),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        init_mode="checkpoint",
        lora=parse_lora("8:16"),
        data=td,
        valid=vd,
        epochs=1,
        lr=1e-4,
    )
    lora_cfg = build_fme_train_config(lora_plan)
    assert lora_cfg["stepper"] == fake_stepper_cfg
    assert lora_cfg["stepper_training"]["parameter_init"] == {
        "weights_path": str(train_playground["ckpts"]["ace2s-shield-plus"]),
        "parameters": [{"frozen": {"exclude": ["*lora*"]}}],
    }
    assert "rank 8, alpha 16" in render_plan_card(lora_plan)


def test_plan_validation_rejects_bad_resources_data_and_models(
    train_playground: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    td = _data_spec(str(train_playground["train_data_dir"]), "*.nc", "netcdf4", None, None, label="data", hash_content=False)
    vd = _data_spec(str(train_playground["valid_data_dir"]), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False)

    # Coupled model rejects flat (unpaired) inputs and requires ocean/ and atmosphere/ directories
    with pytest.raises(ConfigError, match="ocean/ and atmosphere/"):
        build_train_plan(
            model="samudrace-cm4",
            run_dir=str(train_playground["runs_dir"] / "bad_samudrace_flat"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            data=td,
            valid=vd,
        )

    # Coupled paired-data production check: paired dirs cannot combine with batches_per_epoch or smoke
    coupled_tr = train_playground["pg_dir"] / "coupled_data" / "train"
    coupled_va = train_playground["pg_dir"] / "coupled_data" / "valid"
    for split_root in (coupled_tr, coupled_va):
        for realm in ("atmosphere", "ocean"):
            rdir = split_root / realm
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "shard_01.nc").write_bytes(b"coupled-shard")
    coupled_td = _data_spec(str(coupled_tr), "*.nc", "netcdf4", None, None, label="data", hash_content=False, paired=True)
    coupled_vd = _data_spec(str(coupled_va), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False, paired=True)
    with pytest.raises(ConfigError, match="paired"):
        build_train_plan(
            model="samudrace-cm4",
            run_dir=str(train_playground["runs_dir"] / "bad_samudrace_bpe"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            data=coupled_td,
            valid=coupled_vd,
            batches_per_epoch=5,
        )
    with pytest.raises(ConfigError, match="paired"):
        build_train_plan(
            model="samudrace-cm4",
            run_dir=str(train_playground["runs_dir"] / "bad_samudrace_smoke"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            data=coupled_td,
            valid=coupled_vd,
            smoke=True,
        )

    # Batch size not divisible by GPUs
    with pytest.raises(ValidationError, match="divisible"):
        build_train_plan(
            model="ace2-era5",
            run_dir=str(train_playground["runs_dir"] / "bad_bs"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            data=td,
            valid=vd,
            gpus=4,
            batch_size=6,
        )

    # Multi-node refused in Phase 1
    with pytest.raises(ValidationError, match="one node"):
        build_train_plan(
            model="ace2-era5",
            run_dir=str(train_playground["runs_dir"] / "bad_nodes"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            data=td,
            valid=vd,
            nodes=2,
        )

    # Exclusive site (JUPITER) accepts --gpus 1..4 with a whole-node Slurm request & whole-node billing,
    # refuses --gpus 0 / --gpus 5 (> per_node), refuses walltime > 12h, and leaves Levante unchanged.
    jupiter = load_preset("jupiter")
    jupiter["slurm"]["account"] = "jsc_proj"
    for bad_gpus in (0, 5):
        with pytest.raises(ValidationError, match="gpus"):
            build_train_plan(
                model="ace2-era5",
                run_dir=str(train_playground["runs_dir"] / f"jup_bad_{bad_gpus}gpu"),
                site=jupiter,
                site_path=None,
                data=td,
                valid=vd,
                gpus=bad_gpus,
            )
    jup_1gpu = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "jup_1gpu"),
        site=jupiter,
        site_path=None,
        data=td,
        valid=vd,
        epochs=2,
        segment_epochs=1,
        batches_per_epoch=5,
        gpus=1,
        time="06:00:00",
    )
    assert jup_1gpu["resources"]["gpus_per_node"] == 1
    assert jup_1gpu["resources"]["charged_devices_per_node"] == 4
    assert jup_1gpu["resources"]["gres"] == "gpu:4"
    assert jup_1gpu["resources"]["cpus_per_task"] == 288
    assert jup_1gpu["resources"]["mem"] == "0"
    assert jup_1gpu["resources"]["exclusive"] is True
    assert jup_1gpu["allocation_bound_device_hours"] == 72.0  # 4 charged devices * 6h * 3 segments
    jup_1gpu_sbatch = render_train_sbatch(jup_1gpu)
    assert "#SBATCH --partition=booster" in jup_1gpu_sbatch
    assert "#SBATCH --gres=gpu:4" in jup_1gpu_sbatch
    assert "#SBATCH --cpus-per-task=288" in jup_1gpu_sbatch
    assert "#SBATCH --mem=0" in jup_1gpu_sbatch
    assert "#SBATCH --exclusive" in jup_1gpu_sbatch
    jup_1gpu_card = render_plan_card(jup_1gpu)
    assert "whole node allocated, 1 of 4 GPUs used" in jup_1gpu_card
    assert "(4 charged device(s) x time x segments)" in jup_1gpu_card

    # Compare against identical 1-GPU Levante plan: Levante requests/charges 1 GPU; JUPITER charges 4x whole node.
    lev_1gpu = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "lev_1gpu_cmp"),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        data=td,
        valid=vd,
        epochs=2,
        segment_epochs=1,
        batches_per_epoch=5,
        gpus=1,
        time="06:00:00",
    )
    assert lev_1gpu["resources"]["gpus_per_node"] == 1
    assert lev_1gpu["resources"]["charged_devices_per_node"] == 1
    assert lev_1gpu["resources"]["gres"] == "gpu:a100_80:1"
    assert lev_1gpu["resources"]["cpus_per_task"] == 32
    assert lev_1gpu["resources"]["mem"] == "64G"
    assert lev_1gpu["resources"]["exclusive"] is False
    assert lev_1gpu["allocation_bound_device_hours"] == 18.0
    assert "whole node allocated" not in render_plan_card(lev_1gpu)
    assert jup_1gpu["estimate"]["gpu_hours_a100"] == round(lev_1gpu["estimate"]["gpu_hours_a100"] * 4, 4)

    # Exclusive site with gpu_request="gpus_per_node" also requests all node GPUs in #SBATCH while using gpus_per_node=1.
    jup_gpn = copy.deepcopy(jupiter)
    jup_gpn["slurm"]["gpu_request"] = "gpus_per_node"
    jup_gpn["slurm"]["gres_template"] = ""
    jup_gpn_plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "jup_gpn_1gpu"),
        site=jup_gpn,
        site_path=None,
        data=td,
        valid=vd,
        gpus=1,
        time="06:00:00",
    )
    jup_gpn_sbatch = render_train_sbatch(jup_gpn_plan)
    assert "#SBATCH --gpus-per-node=4" in jup_gpn_sbatch
    assert "#SBATCH --exclusive" in jup_gpn_sbatch
    assert jup_gpn_plan["resources"]["gpus_per_node"] == 1

    with pytest.raises(ValidationError, match="max_time"):
        build_train_plan(
            model="ace2-era5",
            run_dir=str(train_playground["runs_dir"] / "jup_24h"),
            site=jupiter,
            site_path=None,
            data=td,
            valid=vd,
            gpus=4,
            time="24:00:00",
        )
    jup_plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "jup_ok"),
        site=jupiter,
        site_path=None,
        data=td,
        valid=vd,
        gpus=4,
        time="06:00:00",
    )
    jup_sbatch = render_train_sbatch(jup_plan)
    assert "#SBATCH --partition=booster" in jup_sbatch
    assert "#SBATCH --gres=gpu:4" in jup_sbatch
    assert "#SBATCH --exclusive" in jup_sbatch
    assert "#SBATCH --mem=0" in jup_sbatch
    jup_card = render_plan_card(jup_plan)
    assert "whole node allocated, 4 of 4 GPUs used" in jup_card
    assert "not verified on the machine yet" in jup_card

    # Same directory and identical period for train/valid refused
    with pytest.raises(ConfigError, match="same files and period"):
        build_train_plan(
            model="ace2-era5",
            run_dir=str(train_playground["runs_dir"] / "same_data"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            data=td,
            valid=td,
        )

    # Same directory with disjoint TimeSlice subsets accepted
    td_sub = _data_spec(
        str(train_playground["train_data_dir"]), "*.nc", "netcdf4",
        "2000-01-01", "2000-06-30", label="data", hash_content=False,
    )
    vd_sub = _data_spec(
        str(train_playground["train_data_dir"]), "*.nc", "netcdf4",
        "2000-07-01", "2000-12-31", label="valid-data", hash_content=False,
    )
    sub_plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "disjoint_sub"),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        data=td_sub,
        valid=vd_sub,
    )
    sub_cfg = build_fme_train_config(sub_plan)
    assert sub_cfg["train_loader"]["dataset"]["subset"] == {
        "start_time": "2000-01-01", "stop_time": "2000-06-30"
    }
    assert sub_cfg["validation_loader"]["dataset"]["subset"] == {
        "start_time": "2000-07-01", "stop_time": "2000-12-31", "step": 3
    }

    # zarr engine requires explicit file_pattern
    with pytest.raises(ValidationError, match="file-pattern"):
        _data_spec(str(train_playground["train_data_dir"]), "*.nc", "zarr", None, None, label="data", hash_content=False)

    # Unmounted path outside visible roots refused
    outside = tmp_path / "unmounted_data"
    outside.mkdir()
    (outside / "x.nc").write_bytes(b"123")
    with pytest.raises(ValidationError):
        _data_spec(str(outside), "*.nc", "netcdf4", None, None, label="data", hash_content=False)


def test_plan_validation_rejects_missing_malformed_and_unsupported_models(
    train_playground: dict[str, Any],
) -> None:
    """Separate coverage for malformed names, explicitly unsupported releases, and missing registry entries."""
    td = _data_spec(str(train_playground["train_data_dir"]), "*.nc", "netcdf4", None, None, label="data", hash_content=False)
    vd = _data_spec(str(train_playground["valid_data_dir"]), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False)

    for malformed in ("../bad", "bad model", "ace2;rm"):
        with pytest.raises(ValidationError):
            build_train_plan(
                model=malformed,
                run_dir=str(train_playground["runs_dir"] / "bad_malformed"),
                site=train_playground["site"],
                site_path=train_playground["site_path"],
                data=td,
                valid=vd,
            )

    for unsupported, expected_msg in (
        ("neuralgcm-0.7", "private Google modules"),
        ("neuralgcm-2.8", "private Google modules"),
        ("dlesym-v1.1", "CRPS"),
        ("samudrace2-cm4", "does not support this model yet"),
    ):
        with pytest.raises(ValidationError, match=expected_msg):
            build_train_plan(
                model=unsupported,
                run_dir=str(train_playground["runs_dir"] / f"unsupported_{unsupported}"),
                site=train_playground["site"],
                site_path=train_playground["site_path"],
                data=td,
                valid=vd,
            )

    for missing in ("unknown-model", "samudra-om4"):
        with pytest.raises(RegistryError, match="Unknown model"):
            build_train_plan(
                model=missing,
                run_dir=str(train_playground["runs_dir"] / f"missing_{missing}"),
                site=train_playground["site"],
                site_path=train_playground["site_path"],
                data=td,
                valid=vd,
            )


def test_verify_train_files_catches_tampered_plan_config_script_ckpt_and_missing_data(
    train_playground: dict[str, Any],
) -> None:
    """Failure tests: edited train.sbatch, edited config/plan, mutated checkpoint, missing data after prep."""
    td = _data_spec(str(train_playground["train_data_dir"]), "*.nc", "netcdf4", None, None, label="data", hash_content=True)
    vd = _data_spec(str(train_playground["valid_data_dir"]), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=True)
    out = train_playground["runs_dir"] / "tamper_check"
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(out),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        data=td,
        valid=vd,
        epochs=1,
        lr=1e-5,
    )
    write_train_run(plan)
    loaded = load_plan(str(out))
    verify_train_files(loaded)

    # Writing a second time into the same dir is refused
    with pytest.raises(ConfigError, match="already holds"):
        write_train_run(plan)

    # 1. Edited train.sbatch (even 1 extra newline/comment) rejected by verify_train_files
    script_p = out / SCRIPT_FILE
    orig_script = script_p.read_text(encoding="utf-8")
    script_p.write_text(orig_script + "# sneaky edit\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="differs"):
        verify_train_files(loaded)
    script_p.write_text(orig_script, encoding="utf-8")

    # 2. Edited train-config.yaml rejected
    cfg_p = out / CONFIG_FILE
    orig_cfg = cfg_p.read_text(encoding="utf-8")
    cfg_p.write_text(orig_cfg + "\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="changed after preparation"):
        verify_train_files(loaded)
    cfg_p.write_text(orig_cfg, encoding="utf-8")

    # 3. Missing data shard after preparation rejected
    victim_shard = train_playground["train_data_dir"] / "shard_02.nc"
    victim_bytes = victim_shard.read_bytes()
    victim_shard.unlink()
    with pytest.raises(ValidationError, match="changed after preparation"):
        verify_train_files(loaded)
    victim_shard.write_bytes(victim_bytes)
    verify_train_files(loaded)

    # 4. Same-size content swap caught when --hash-data was enabled
    victim_shard.write_bytes(b"X" * len(victim_bytes))
    with pytest.raises(ValidationError, match="changed after preparation"):
        verify_train_files(loaded)
    victim_shard.write_bytes(victim_bytes)

    # 5. Tampered train-plan.json fails load_plan digest check
    plan_p = out / PLAN_FILE
    tampered = json.loads(plan_p.read_text(encoding="utf-8"))
    tampered["schedule"]["lr"] = 0.5
    plan_p.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(ValidationError, match="digest mismatch"):
        load_plan(str(out))


# ----------------------------------------------------------------------------- shared Python/bash gate parity


@pytest.mark.parametrize("case", TRAIN_GATE_CASES, ids=[c["name"] for c in TRAIN_GATE_CASES])
def test_train_gate_parity_between_python_and_bash_wrapper(
    case: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    """Every case in `tests/wrapper/train_gate_cases.json` gets identical accept/refuse in Python and bash."""
    # Prefix with '.' catches unescaped regex metacharacters.
    prefix = tmp_path / "pre.v1"
    wrong_prefix = tmp_path / "preXv1"
    run_dir = tmp_path / "run_case"
    other_dir = tmp_path / "other_case"
    for d in (prefix, wrong_prefix, run_dir, other_dir):
        d.mkdir(parents=True, exist_ok=True)

    setup = case.get("setup")
    if setup == "symlink_train_log":
        os.symlink(other_dir / "victim.out", run_dir / "slurm-123_1.out")
    elif setup == "dir_train_log":
        (run_dir / "slurm-123_1.err").mkdir()

    def _subst(s: str) -> str:
        return (
            s.replace("{PREFIX}", str(prefix))
            .replace("{WRONG_PREFIX}", str(wrong_prefix))
            .replace("{RUN_DIR}", str(run_dir))
            .replace("{OTHER_DIR}", str(other_dir))
        )

    if "raw_text" in case:
        body = _subst(case["raw_text"])
    else:
        body = "\n".join(_subst(ln) for ln in case["lines"]) + "\n"

    script_path = run_dir / SCRIPT_FILE
    script_path.write_bytes(body.encode("utf-8"))

    # 1. Python gate
    py_err = ""
    try:
        check_train_job_script(str(script_path), str(run_dir), str(prefix))
        py_accepted = True
    except (ValidationError, ConfigError) as exc:
        py_accepted = False
        py_err = str(exc)

    # 2. Bash twin extracted directly from container/aimip-wrapper.in
    wrapper_text = WRAPPER_TEMPLATE_PATH.read_text(encoding="utf-8")
    bash_fn = _extract_bash_fn(wrapper_text, "check_train_job_script")
    harness = (
        "set -u\n"
        f"PREFIX={str(prefix)!r}\n"
        'die() { echo "aimip: $*" >&2; exit 2; }\n'
        f"{bash_fn}\n"
        'check_train_job_script "$1" "$2"\n'
    )
    bash_res = subprocess.run(
        ["/bin/bash", "-c", harness, "gate-test", str(script_path), str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    bash_accepted = bash_res.returncode == 0

    want = bool(case["accept"])
    assert py_accepted is want, f"Python gate mismatch on {case['name']}: err={py_err!r}"
    assert bash_accepted is want, (
        f"Bash gate mismatch on {case['name']}: rc={bash_res.returncode}, stderr={bash_res.stderr!r}"
    )
    assert py_accepted == bash_accepted


def test_python_train_gate_rejects_nul_bytes(tmp_path: pathlib.Path) -> None:
    prefix = tmp_path / "pfx"
    run_dir = tmp_path / "run"
    prefix.mkdir()
    run_dir.mkdir()
    sp = run_dir / SCRIPT_FILE
    sp.write_bytes(
        b"#!/bin/bash\n# aimip-train-generated v1\n\x00"
        + f'exec "{prefix}/bin/aimip" exec-train "{run_dir}"\n'.encode("utf-8")
    )
    with pytest.raises(ValidationError, match="NUL"):
        check_train_job_script(str(sp), str(run_dir), str(prefix))


# ----------------------------------------------------------------------------- Hard Rule 1: inference byte-identity & no torch import


def test_inference_artifacts_byte_identical_with_training_installed_and_mutant_caught(
    playground_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure test + Hard Rule 1: inference config/job.sbatch/plan digest unchanged by training setup,
    and a 1-byte whitespace edit to job.sbatch is caught."""
    base_out = playground_env["runs_dir"] / "infer_before_train"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01T00:00:00",
                "--steps",
                "8",
                "--seed",
                "7",
                "--out",
                str(base_out),
                "--dry-run",
            ]
        )
        == 0
    )

    # Now initialize a training site profile and prepare a smoke training run alongside
    site_file = playground_env["playground_dir"] / "train-site.json"
    init_train_site(preset="levante", out_path=str(site_file), account="proj_gpu", overwrite=True)
    monkeypatch.setenv("AIMIP_TRAIN_SITE_CONFIG", str(site_file))
    train_out = playground_env["runs_dir"] / "sibling_train_smoke"
    assert (
        main(
            [
                "train",
                "smoke",
                "new",
                "ace2-era5",
                "--out",
                str(train_out),
            ]
        )
        == 0
    )

    # Re-run the exact same inference preparation in a second directory and compare normalised bytes
    after_out = playground_env["runs_dir"] / "infer_after_train"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01T00:00:00",
                "--steps",
                "8",
                "--seed",
                "7",
                "--out",
                str(after_out),
                "--dry-run",
            ]
        )
        == 0
    )

    b_norm = (base_out / "config.yaml").read_text(encoding="utf-8").replace(str(base_out), "<OUT>")
    a_norm = (after_out / "config.yaml").read_text(encoding="utf-8").replace(str(after_out), "<OUT>")
    assert b_norm == a_norm

    bs_norm = (base_out / "job.sbatch").read_text(encoding="utf-8").replace(str(base_out), "<OUT>")
    as_norm = (after_out / "job.sbatch").read_text(encoding="utf-8").replace(str(after_out), "<OUT>")
    assert bs_norm == as_norm

    # Verify 1-byte whitespace mutant in job.sbatch is caught by both byte comparator and submit gate
    orig_sbatch = (after_out / "job.sbatch").read_text(encoding="utf-8")
    mutant = after_out / "job_mutant.sbatch"
    mutant.write_text(orig_sbatch.rstrip("\n") + " \n", encoding="utf-8")
    assert mutant.read_bytes() != (after_out / "job.sbatch").read_bytes()
    with pytest.raises(ValidationError):
        check_job_script(str(mutant), str(after_out), str(playground_env["playground_dir"]))


def test_no_torch_or_fme_imported_for_models_run_dry_run_and_train_cli(
    train_playground: dict[str, Any],
) -> None:
    """Hard Rule 1: `aimip models`, `run --dry-run`, `train --help`, `train site`, `train new`, and
    `train smoke new` must never import `torch` or `fme`."""
    import aimip

    src_root = pathlib.Path(aimip.__file__).resolve().parent.parent
    scratch_sim: pathlib.Path = train_playground["scratch_sim"]
    infer_dir = train_playground["runs_dir"] / "no_torch_infer"
    train_dir = train_playground["runs_dir"] / "no_torch_train"
    smoke_dir = train_playground["runs_dir"] / "no_torch_smoke"
    site_out = train_playground["pg_dir"] / "no_torch_site.json"

    child_code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['fme'] = None\n"
        "import aimip.validators as v\n"
        f"v.ALLOWED_RUN_ROOTS = ({str(scratch_sim) + '/'!r},)\n"
        "from aimip.cli import build_parser, main\n"
        "build_parser()\n"
        "for mod in ('aimip.train_plan', 'aimip.train_site', 'aimip.train_exec', 'aimip.train_kit'):\n"
        "    assert mod not in sys.modules, f'build_parser imported {mod}'\n"
        "assert main(['models']) == 0\n"
        f"assert main(['run', '-m', 'ace2-era5', '--start', '1979-01-01T00:00:00', "
        f"'--steps', '8', '--out', {str(infer_dir)!r}, '--dry-run']) == 0\n"
        "try:\n"
        "    main(['train', '--help'])\n"
        "except SystemExit as e:\n"
        "    assert e.code == 0\n"
        f"assert main(['train', 'site', 'init', '--preset', 'levante', '--account', 'proj_gpu', "
        f"'--out', {str(site_out)!r}, '--overwrite']) == 0\n"
        f"assert main(['train', 'site', 'show', '--train-site', {str(site_out)!r}]) == 0\n"
        f"assert main(['train', 'new', 'ace2-era5', '--data', {str(train_playground['train_data_dir'])!r}, "
        f"'--valid-data', {str(train_playground['valid_data_dir'])!r}, '--epochs', '1', '--lr', '1e-5', "
        f"'--train-site', {str(site_out)!r}, '--out', {str(train_dir)!r}]) == 0\n"
        f"assert main(['train', 'smoke', 'new', 'ace2-era5', '--train-site', {str(site_out)!r}, "
        f"'--out', {str(smoke_dir)!r}]) == 0\n"
        "assert sys.modules.get('torch') is None\n"
        "assert sys.modules.get('fme') is None\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root)
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert (train_dir / PLAN_FILE).is_file()
    assert (smoke_dir / PLAN_FILE).is_file()


# ----------------------------------------------------------------------------- MN5 / LUMI presets, native installer & LoRA smoke


def test_mn5_and_lumi_presets_bsc_csc_fields_change_me_only_account_and_rocm_gate(
    train_playground: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MN5 (BSC) and LUMI (CSC/ROCm) presets have CHANGE_ME only on account and enforce ROCm runtime."""
    import platform

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    # 1. MareNostrum 5 ACC preset (H100-64GB, 4/node, 80 cores, partition=acc, qos=acc_ehpc, 72h, no internet)
    mn5 = load_preset("mn5")
    assert mn5["arch"] == "x86_64"
    assert mn5["accelerator"] == "cuda"
    assert mn5["image_variant"] == "cuda-x86_64"
    assert mn5["gpu"] == {"model": "H100-64GB", "per_node": 4, "mem_gb": 64, "devices_per_card": 1}
    assert mn5["node"] == {"usable_cores": 80, "mem": "0"}
    assert mn5["slurm"]["partition"] == "acc"
    assert mn5["slurm"]["qos"] == "acc_ehpc"
    assert mn5["slurm"]["max_time"] == "72:00:00"
    assert mn5["slurm"]["exclusive"] is False
    assert mn5["slurm"]["gpu_request"] == "gres"
    assert mn5["slurm"]["gres_template"] == "gpu:{n}"
    assert mn5["slurm"]["cpus_per_gpu"] == 20
    assert mn5["slurm"]["mem_per_gpu"] == "96G"
    assert mn5["storage"] == {"login_node_internet": False, "compute_node_internet": False}
    # CHANGE_ME only on slurm.account
    mn5_change_me = [k for k, v in mn5["slurm"].items() if v == CHANGE_ME]
    assert mn5_change_me == ["account"]
    assert mn5["node"]["mem"] != CHANGE_ME

    mn5["slurm"]["account"] = "ehpc01"
    require_job_ready(mn5)
    assert site_check(mn5, machine="x86_64")["ok"] is True

    mn5_1gpu = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "mn5_1gpu"),
        site=mn5,
        site_path=None,
        smoke=True,
        epochs=2,
        segment_epochs=1,
        segments=2,
        batches_per_epoch=5,
        gpus=1,
        time="00:30:00",
    )
    mn5_paths = write_train_run(mn5_1gpu)
    mn5_sbatch = pathlib.Path(mn5_paths["script"]).read_text(encoding="utf-8")
    assert "#SBATCH --partition=acc" in mn5_sbatch
    assert "#SBATCH --account=ehpc01" in mn5_sbatch
    assert "#SBATCH --qos=acc_ehpc" in mn5_sbatch
    assert "#SBATCH --gres=gpu:1" in mn5_sbatch
    assert "#SBATCH --cpus-per-task=20" in mn5_sbatch
    assert "#SBATCH --mem=96G" in mn5_sbatch
    assert "--exclusive" not in mn5_sbatch
    check_train_job_script(mn5_paths["script"], str(train_playground["runs_dir"] / "mn5_1gpu"), str(train_playground["pg_dir"]))

    mn5_4gpu = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "mn5_4gpu"),
        site=mn5,
        site_path=None,
        smoke=True,
        epochs=2,
        segment_epochs=1,
        segments=2,
        batches_per_epoch=5,
        gpus=4,
        time="00:30:00",
    )
    mn5_4_sbatch = render_train_sbatch(mn5_4gpu)
    assert "#SBATCH --gres=gpu:4" in mn5_4_sbatch
    assert "#SBATCH --cpus-per-task=80" in mn5_4_sbatch
    assert "#SBATCH --mem=384G" in mn5_4_sbatch

    # 2. LUMI-G preset (MI250X-GCD, 8/node, 56 cores, small-g, --gpus-per-node, local_rank, --rocm)
    lumi = load_preset("lumi")
    assert lumi["arch"] == "x86_64"
    assert lumi["accelerator"] == "rocm"
    assert lumi["image_variant"] == "rocm-x86_64"
    assert lumi["gpu"] == {"model": "MI250X-GCD", "per_node": 8, "mem_gb": 64, "devices_per_card": 2}
    assert lumi["node"] == {"usable_cores": 56, "mem": "0"}
    assert lumi["slurm"]["partition"] == "small-g"
    assert lumi["slurm"]["qos"] == ""
    assert lumi["slurm"]["max_time"] == "72:00:00"
    assert lumi["slurm"]["exclusive"] is False
    assert lumi["slurm"]["gpu_request"] == "gpus_per_node"
    assert lumi["slurm"]["gres_template"] == ""
    assert lumi["slurm"]["cpus_per_gpu"] == 7
    assert lumi["slurm"]["mem_per_gpu"] == "56G"
    assert lumi["launch"]["device_select"] == "local_rank"
    assert lumi["container"]["gpu_flag"] == "--rocm"
    assert lumi["storage"] == {"login_node_internet": True, "compute_node_internet": False}
    lumi_change_me = [k for k, v in lumi["slurm"].items() if v == CHANGE_ME]
    assert lumi_change_me == ["account"]

    lumi["slurm"]["account"] = "project_465000001"
    require_job_ready(lumi)

    # Without matching native ROCm runtime record, build_train_plan refuses cleanly with install guidance
    with pytest.raises(ConfigError, match="install-native.sh --site lumi --torch rocm"):
        build_train_plan(
            model="ace2-era5",
            run_dir=str(train_playground["runs_dir"] / "lumi_no_rocm"),
            site=lumi,
            site_path=None,
            smoke=True,
            epochs=2,
            segment_epochs=1,
            segments=2,
            batches_per_epoch=5,
            gpus=1,
            time="00:30:00",
        )

    # With native train-runtime.json recording rocm-x86_64, site_check and build_train_plan succeed
    pg_dir: pathlib.Path = train_playground["pg_dir"]
    (pg_dir / "train-runtime.json").write_text(
        json.dumps({"variant": "rocm-x86_64", "torch": "2.9.1+rocm6.4", "fme": "2026.5.1"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "native")
    monkeypatch.setenv("AIMIP_HOME", str(pg_dir))
    chk_lumi = site_check(lumi, machine="x86_64")
    assert chk_lumi["ok"] is True
    by_name = {c["check"]: c for c in chk_lumi["checks"]}
    assert by_name["image_variant"]["observed"] == "rocm-x86_64"
    assert by_name["image_variant"]["ok"] is True

    lumi_1gcd = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "lumi_1gcd"),
        site=lumi,
        site_path=None,
        smoke=True,
        epochs=2,
        segment_epochs=1,
        segments=2,
        batches_per_epoch=5,
        gpus=1,
        time="00:30:00",
    )
    lumi_paths = write_train_run(lumi_1gcd)
    lumi_sbatch = pathlib.Path(lumi_paths["script"]).read_text(encoding="utf-8")
    assert "#SBATCH --partition=small-g" in lumi_sbatch
    assert "#SBATCH --gpus-per-node=1" in lumi_sbatch
    assert "#SBATCH --cpus-per-task=7" in lumi_sbatch
    assert "#SBATCH --mem=56G" in lumi_sbatch
    assert "#SBATCH --gres=" not in lumi_sbatch
    check_train_job_script(lumi_paths["script"], str(train_playground["runs_dir"] / "lumi_1gcd"), str(pg_dir))

    # Full 8-GCD node request on LUMI
    lumi_8gcd = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "lumi_8gcd"),
        site=lumi,
        site_path=None,
        smoke=True,
        epochs=2,
        segment_epochs=1,
        segments=2,
        batches_per_epoch=5,
        gpus=8,
        time="00:30:00",
    )
    lumi_8_sbatch = render_train_sbatch(lumi_8gcd)
    assert "#SBATCH --gpus-per-node=8" in lumi_8_sbatch
    assert "#SBATCH --cpus-per-task=56" in lumi_8_sbatch
    assert "#SBATCH --mem=448G" in lumi_8_sbatch


def test_native_installer_lumi_mn5_dry_run_and_option_guards(tmp_path: pathlib.Path) -> None:
    """Native training install scripts pass `bash -n`, ship valid presets, and enforce `--site`/`--torch` guards."""
    for rel in (
        "install/install-native.sh",
        "install/train-native.sh",
        "install/train-wheels.sh",
        "install/train-partner.sh",
    ):
        chk = subprocess.run(["bash", "-n", str(REPO_ROOT / rel)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"bash -n failed for {rel}: {chk.stderr}"

    for site, expected_gpu_check in (("mn5", "nvidia-smi"), ("lumi", "rocminfo")):
        preset = json.loads((REPO_ROOT / "install" / "presets" / f"{site}.json").read_text(encoding="utf-8"))
        assert preset["name"] == site
        assert preset["scheduler"] == "slurm"
        assert preset["gpu_check"] == expected_gpu_check
        change_me = [k for k, v in preset["sbatch"].items() if v == CHANGE_ME]
        assert change_me == ["account"]

    installer = str(REPO_ROOT / "install" / "install-native.sh")
    # Option guards run before Python version check
    bad_cases = [
        (["--prefix", str(tmp_path / "p1"), "--site", "lumi", "--torch", "cuda"], "lumi requires --torch rocm"),
        (["--prefix", str(tmp_path / "p2"), "--site", "mn5", "--torch", "rocm"], "mn5 requires --torch cuda"),
        (["--prefix", str(tmp_path / "p3"), "--site", "lumi", "--with-emu"], "native fme training profile"),
        (["--prefix", str(tmp_path / "p4"), "--site", "levante", "--torch", "rocm"], "lumi and mn5 profiles"),
    ]
    for extra_args, expected_err in bad_cases:
        res = subprocess.run(["bash", installer, *extra_args], capture_output=True, text=True, check=False)
        assert res.returncode == 2
        assert expected_err in res.stderr

    if sys.version_info >= (3, 12):
        for site, backend, expected_torch in (
            ("lumi", "rocm", "torch==2.9.1+rocm6.4"),
            ("mn5", "cuda", "torch==2.14.0+cu130"),
        ):
            pfx = tmp_path / f"native_{site}"
            rr = tmp_path / f"runs_{site}"
            res = subprocess.run(
                [
                    "bash",
                    installer,
                    "--prefix",
                    str(pfx),
                    "--site",
                    site,
                    "--torch",
                    backend,
                    "--account",
                    "proj01",
                    "--run-root",
                    str(rr),
                    "--python",
                    sys.executable,
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"
            assert expected_torch in res.stdout
            assert (pfx / "site.json").is_file()
            assert (pfx / "bin" / "aimip").is_file()


def test_train_wheels_bootstraps_pip_via_venv_and_cleans_up(tmp_path: pathlib.Path) -> None:
    """`install/train-wheels.sh` works when the host CPython 3.12 has `venv` but no `pip` module, and cleans up `$build`."""
    wheels_sh = REPO_ROOT / "install" / "train-wheels.sh"
    script_text = wheels_sh.read_text(encoding="utf-8")
    assert '"$python" -m pip' not in script_text
    assert '"$python" -I -m pip' not in script_text

    fake_venv_py = tmp_path / "fake-venv-python"
    fake_venv_py.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        'printf "%s\\n" "$*" >> "$FAKE_PIP_LOG"\n'
        'if [ "${FAKE_FAIL_ON_FIRST_PIP:-0}" = "1" ] && [ "${2:-}" = "-m" ] && [ "${3:-}" = "pip" ]; then\n'
        '  echo "simulated pip failure" >&2\n'
        "  exit 1\n"
        "fi\n"
        'wdir=""\n'
        'prev=""\n'
        "has_harmonics=0\n"
        "has_fme=0\n"
        'for arg in "$@"; do\n'
        '  if [ "$prev" = "--wheel-dir" ]; then\n'
        '    wdir="$arg"\n'
        "  fi\n"
        '  case "$arg" in\n'
        "    *torch_harmonics-0.8.0.tar.gz*) has_harmonics=1 ;;\n"
        "    fme==2026.5.1) has_fme=1 ;;\n"
        "  esac\n"
        '  prev="$arg"\n'
        "done\n"
        'if [ -n "$wdir" ]; then\n'
        '  if [ "$has_harmonics" = "1" ]; then\n'
        '    touch "$wdir/torch_harmonics-0.8.0-cp312-cp312-linux_x86_64.whl"\n'
        '  elif [ "$has_fme" = "1" ]; then\n'
        '    touch "$wdir/fme-2026.5.1-py3-none-any.whl"\n'
        '    touch "$wdir/aimip-0.0.0-py3-none-any.whl"\n'
        "  else\n"
        '    touch "$wdir/torch-wheel.whl"\n'
        "  fi\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_venv_py.chmod(0o755)

    # Host Python 3.12 stub with `-m venv` support but NO `pip` module (reproduces Spack python3.12).
    no_pip_py = tmp_path / "no-pip-python3.12"
    no_pip_py.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        'for arg in "$@"; do\n'
        '  if [ "$arg" = "pip" ]; then\n'
        '    echo "No module named pip" >&2\n'
        "    exit 1\n"
        "  fi\n"
        "done\n"
        'if [ "${1:-}" = "-c" ]; then\n'
        "  exit 0\n"
        "fi\n"
        'if [ "${1:-}" = "-I" ] && [ "${2:-}" = "-c" ]; then\n'
        '  rm -rf "${4:?missing build dir}"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "${1:-}" = "-m" ] && [ "${2:-}" = "venv" ]; then\n'
        '  vdir="${3:?missing venv dir}"\n'
        '  mkdir -p "$vdir/bin"\n'
        '  cp "$FAKE_VENV_PY" "$vdir/bin/python"\n'
        '  chmod 755 "$vdir/bin/python"\n'
        "  exit 0\n"
        "fi\n"
        'echo "unexpected host python args: $*" >&2\n'
        "exit 99\n",
        encoding="utf-8",
    )
    no_pip_py.chmod(0o755)

    for site, expected_index, expected_torch in (
        ("lumi", "https://download.pytorch.org/whl/rocm6.4", "torch==2.9.1+rocm6.4"),
        ("mn5", "https://download.pytorch.org/whl/cu130", "torch==2.14.0+cu130"),
    ):
        scratch_tmp = tmp_path / f"tmp_{site}"
        scratch_tmp.mkdir()
        out_dir = tmp_path / f"wheels_{site}"
        pip_log = tmp_path / f"pip_{site}.log"
        env = {
            **os.environ,
            "TMPDIR": str(scratch_tmp),
            "FAKE_VENV_PY": str(fake_venv_py),
            "FAKE_PIP_LOG": str(pip_log),
        }
        res = subprocess.run(
            ["bash", str(wheels_sh), site, str(no_pip_py), str(out_dir), str(REPO_ROOT)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"
        logged = pip_log.read_text(encoding="utf-8").splitlines()
        assert logged[0] == f"-I -m pip wheel --wheel-dir {out_dir} --index-url {expected_index} {expected_torch}"
        assert (out_dir / "torch-wheel.whl").is_file()
        assert (out_dir / "torch_harmonics-0.8.0-cp312-cp312-linux_x86_64.whl").is_file()
        assert (out_dir / "fme-2026.5.1-py3-none-any.whl").is_file()
        assert list(scratch_tmp.glob("aimip-harmonics-*")) == []

    # Cleanup trap also removes the temporary venv directory when the first pip call fails.
    fail_tmp = tmp_path / "tmp_fail"
    fail_tmp.mkdir()
    fail_log = tmp_path / "pip_fail.log"
    fail_res = subprocess.run(
        ["bash", str(wheels_sh), "lumi", str(no_pip_py), str(tmp_path / "wheels_fail"), str(REPO_ROOT)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "TMPDIR": str(fail_tmp),
            "FAKE_VENV_PY": str(fake_venv_py),
            "FAKE_PIP_LOG": str(fail_log),
            "FAKE_FAIL_ON_FIRST_PIP": "1",
        },
        check=False,
    )
    assert fail_res.returncode != 0
    assert "simulated pip failure" in fail_res.stderr
    assert list(fail_tmp.glob("aimip-harmonics-*")) == []


def test_smoke_new_lora_supports_stochastic_models_and_refuses_deterministic(
    train_playground: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`aimip train smoke new <model> --lora` works for ace2s, ace2s-shield-plus, hiro-ace and refuses deterministic."""
    import aimip.train_plan as tp

    def _fake_materialize(ckpt: str, lora: dict[str, Any], network: str) -> dict[str, Any]:
        return {
            "step": {
                "type": "single_module",
                "config": {
                    "builder": {
                        "type": "NoiseConditionedSFNO",
                        "config": {"embed_dim": 64, "lora_rank": lora["rank"], "lora_alpha": lora["alpha"]},
                    }
                },
            }
        }

    monkeypatch.setattr(tp, "_materialize_lora_stepper", _fake_materialize)

    sd = SMOKE_DEFAULTS
    for model in ("ace2s", "ace2s-shield-plus", "hiro-ace"):
        out = train_playground["runs_dir"] / f"smoke_lora_{model}"
        plan = build_train_plan(
            model=model,
            run_dir=str(out),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            init_mode="checkpoint",
            lora=parse_lora("8:16"),
            epochs=sd["epochs"],
            segment_epochs=sd["segment_epochs"],
            segments=sd["segments"],
            batch_size=1,
            batches_per_epoch=sd["batches_per_epoch"],
            n_forward_steps=sd["n_forward_steps"],
            lr=sd["lr"],
            seed=sd["seed"],
            gpus=1,
            nodes=1,
            time=sd["time"],
            checkpoint_every_n_batches=sd["batches_per_epoch"],
            log_train_every_n_batches=1,
            num_data_workers=0,
            smoke=True,
        )
        assert plan["smoke"] is True
        assert plan["lora"]["rank"] == 8
        assert plan["lora"]["alpha"] == 16.0
        cfg = build_fme_train_config(plan)
        assert cfg["stepper"]["step"]["config"]["builder"]["config"]["lora_rank"] == 8
        assert cfg["stepper"]["step"]["config"]["builder"]["config"]["lora_alpha"] == 16.0
        assert cfg["stepper_training"]["parameter_init"] == {
            "weights_path": str(train_playground["ckpts"][model]),
            "parameters": [{"frozen": {"exclude": ["*lora*"]}}],
        }
        assert cfg["stepper_training"]["n_forward_steps"] == sd["n_forward_steps"]
        if model in {"ace2s-shield-plus", "ace2s", "hiro-ace"}:
            assert cfg["stepper_training"]["n_ensemble"] == 2
            assert cfg["stepper_training"]["optimize_last_step_only"] is True
        else:
            assert "n_ensemble" not in cfg["stepper_training"]
            assert "optimize_last_step_only" not in cfg["stepper_training"]
        assert "rank 8, alpha 16" in render_plan_card(plan)

    # Full (non-LoRA) SHiELD+ smoke uses one step, two members, optimize_last_step_only=true, FP32, no optimization.checkpoint
    shield_full = build_train_plan(
        model="ace2s-shield-plus",
        run_dir=str(train_playground["runs_dir"] / "smoke_full_shield_plus"),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        init_mode="checkpoint",
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=1,
        batches_per_epoch=sd["batches_per_epoch"],
        n_forward_steps=sd["n_forward_steps"],
        lr=sd["lr"],
        seed=sd["seed"],
        gpus=1,
        nodes=1,
        time=sd["time"],
        checkpoint_every_n_batches=sd["batches_per_epoch"],
        log_train_every_n_batches=1,
        num_data_workers=0,
        amp=True,
        smoke=True,
    )
    shield_cfg = build_fme_train_config(shield_full)
    _assert_shield_recipe(shield_cfg, precip_weight=0.5)
    assert shield_full["schedule"]["n_forward_steps"] == 1
    assert shield_full["schedule"]["n_ensemble"] == 2
    assert shield_full["schedule"]["optimize_last_step_only"] is True
    assert shield_full["schedule"]["amp"] is False
    assert shield_cfg["stepper_training"]["n_forward_steps"] == 1
    assert shield_cfg["stepper_training"]["n_ensemble"] == 2
    assert shield_cfg["stepper_training"]["optimize_last_step_only"] is True
    assert shield_cfg["optimization"]["enable_automatic_mixed_precision"] is False
    assert "checkpoint" not in shield_cfg["optimization"]
    assert yaml.safe_load(render_train_config(shield_full)) == shield_cfg

    for det_model in ("ace2-era5", "ace2-shield", "ace2-eamv3", "ace2-som"):
        with pytest.raises(ConfigError, match="no native LoRA"):
            build_train_plan(
                model=det_model,
                run_dir=str(train_playground["runs_dir"] / f"smoke_lora_bad_{det_model}"),
                site=train_playground["site"],
                site_path=train_playground["site_path"],
                init_mode="checkpoint",
                lora=parse_lora("8"),
                epochs=sd["epochs"],
                segment_epochs=sd["segment_epochs"],
                segments=sd["segments"],
                batch_size=1,
                batches_per_epoch=sd["batches_per_epoch"],
                gpus=1,
                time=sd["time"],
                smoke=True,
            )


def test_hiro_acev2_full_smoke_recipe(
    train_playground: dict[str, Any],
) -> None:
    """hiro-acev2 full smoke renders 1 step, 2 members, optimize_last_step_only=true, AMP false on 1 GPU."""
    pg_dir: pathlib.Path = train_playground["pg_dir"]
    ckpt = pg_dir / "models" / "hiro-acev2" / "ACE2S-X-SHiELD.ckpt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"fake-hiro-acev2-checkpoint")
    ic_path = write_fake_ic_netcdf(
        pg_dir / "models" / "hiro-acev2" / "ic" / "ic_2014.nc",
        ["2014-01-01T00:00:00"],
        calendar="julian",
        seed=99,
    )
    forcing_dir = pg_dir / "inputs" / "hiro-acev2" / "amip-2014-2023"
    forcing_dir.mkdir(parents=True, exist_ok=True)
    (forcing_dir / "forcing_2014.nc").write_bytes(b"f" * 64)

    reg_path = pg_dir / "hiro_acev2_registry.json"
    reg_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "models": [
                    {
                        "name": "hiro-acev2",
                        "family": "fme",
                        "fme_module": "fme.ace.inference",
                        "fme_version": "2026.10.0",
                        "calendar": "julian",
                        "checkpoint": str(ckpt),
                        "checkpoint_sha256": sha256_path(ckpt),
                        "ic_files": [str(ic_path)],
                        "forcing_sets": [
                            {
                                "name": "amip-2014-2023",
                                "dir": str(forcing_dir),
                                "window": ["2014-01-01T00:00:00", "2023-12-31T18:00:00"],
                            }
                        ],
                        "timestep_hours": 6,
                        "stochastic": True,
                        "default_n_ensemble_per_ic": 1,
                        "notes": "Synthetic HiRO-ACEv2 test entry.",
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    sd = SMOKE_DEFAULTS
    plan = build_train_plan(
        model="hiro-acev2",
        run_dir=str(train_playground["runs_dir"] / "smoke_full_hiro_acev2"),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        init_mode="checkpoint",
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=1,
        batches_per_epoch=sd["batches_per_epoch"],
        n_forward_steps=sd["n_forward_steps"],
        lr=sd["lr"],
        seed=sd["seed"],
        gpus=1,
        nodes=1,
        time=sd["time"],
        checkpoint_every_n_batches=sd["batches_per_epoch"],
        log_train_every_n_batches=1,
        num_data_workers=0,
        amp=True,
        smoke=True,
        registry_path=str(reg_path),
    )
    cfg = build_fme_train_config(plan)
    assert plan["resources"]["gpus_per_node"] == 1
    assert plan["schedule"]["n_forward_steps"] == 1
    assert plan["schedule"]["n_ensemble"] == 2
    assert plan["schedule"]["optimize_last_step_only"] is True
    assert plan["schedule"]["amp"] is False
    assert cfg["stepper_training"]["n_forward_steps"] == 1
    assert cfg["stepper_training"]["n_ensemble"] == 2
    assert cfg["stepper_training"]["optimize_last_step_only"] is True
    assert cfg["optimization"]["enable_automatic_mixed_precision"] is False
    assert "checkpoint" not in cfg["optimization"]
    assert "validation" in cfg and "validation_loader" not in cfg
    assert cfg["inference"] == []
    assert yaml.safe_load(render_train_config(plan)) == cfg
    _assert_shield_recipe(cfg, precip_weight=5.0)
    assert cfg["train_loader"].get("time_buffer", 0) == 0
    assert cfg["evaluate_before_training"]
    args = dict(model="hiro-acev2", run_dir=str(train_playground["runs_dir"] / "hiro_full"),
                site=train_playground["site"], site_path=train_playground["site_path"], registry_path=str(reg_path),
                data=_data_spec(str(train_playground["train_data_dir"]), "*.nc", "netcdf4", None, None,
                                label="data", hash_content=False),
                valid=_data_spec(str(train_playground["valid_data_dir"]), "*.nc", "netcdf4", None, None,
                                 label="valid-data", hash_content=False))
    with pytest.raises(ValidationError, match="even"):
        build_train_plan(**args, batches_per_epoch=5)
    full = build_fme_train_config(build_train_plan(**args, batches_per_epoch=6))
    assert full["train_loader"]["time_buffer"] == 1
    assert full["train_loader"]["sample_with_replacement"] == 3 * full["train_loader"]["batch_size"]
    assert full["stepper_training"]["n_forward_steps"]["outcomes"] == [
        {"steps": n, "probability": p} for n, p in ((1, 0.6), (2, 0.2), (4, 0.1), (12, 0.05), (20, 0.05))]


def _assert_shield_recipe(cfg: dict[str, Any], precip_weight: float) -> None:
    assert cfg["stepper_training"]["loss"] == {
        "type": "EnsembleLoss", "kwargs": {"crps_weight": 0.9, "energy_score_weight": 0.1},
        "weights": {
            "air_temperature_0": 0.5, "air_temperature_1": 0.5, "eastward_wind_0": 0.5,
            "northward_wind_0": 0.5, "specific_total_water_0": 0.5, "specific_total_water_1": 0.25,
            "specific_total_water_2": 0.5, "PRATEsfc": precip_weight, "h500": 10, "TMP850": 5,
            "Q2m": 0.5, "DLWRFsfc": 2, "ULWRFsfc": 5, "USWRFsfc": 2, "DSWRFsfc": 2,
            "USWRFtoa": 2, "tendency_of_total_water_path_due_to_advection": 0.5, "PRESsfc": 3,
        },
    }
    assert cfg["ema"] == {"decay": 0.999}
    assert cfg["validate_using_ema"] is True
    assert cfg["optimization"]["use_gradient_accumulation"] is True


def test_lora_live_runner_builds_real_plans_with_parsed_lora_and_shared_data(
    train_playground: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_build_lora_live_runner` parses raw `--lora 8` via `parse_lora` and builds verifiable plans for both arms."""
    import aimip.train_parity as train_parity
    import aimip.train_plan as tp

    def _fake_materialize(ckpt: str, lora: dict[str, Any], network: str) -> dict[str, Any]:
        return {
            "step": {
                "type": "single_module",
                "config": {
                    "builder": {
                        "type": "NoiseConditionedSFNO",
                        "config": {"embed_dim": 64, "lora_rank": lora["rank"], "lora_alpha": lora["alpha"]},
                    }
                },
            }
        }

    def _fake_prepare_smoke(plan: dict[str, Any]) -> None:
        for split in ("train", "valid"):
            d = pathlib.Path(plan["data"][split]["path"])
            d.mkdir(parents=True, exist_ok=True)
            (d / "data.nc").write_bytes(f"synthetic-{split}".encode("utf-8"))

    monkeypatch.setattr(tp, "_materialize_lora_stepper", _fake_materialize)
    monkeypatch.setattr(train_parity, "_prepare_smoke_data_for_plan", _fake_prepare_smoke)

    out_path = train_playground["runs_dir"] / "parity_lora_ace2s"
    lora_ref = train_parity.get_train_reference("lora")
    _runner, config_audit, meta = train_parity._build_lora_live_runner(
        "ace2s",
        lora="8",
        updates=2,
        gpus=1,
        seed=42,
        out_path=out_path,
        lora_ref=lora_ref,
        train_site=train_playground["site_path"],
    )

    assert config_audit["counts"]["x"] == 0
    assert set(meta["shared_data_sha256"].keys()) == {"train", "valid"}
    for arm in ("lora_run1", "lora_run2"):
        arm_dir = out_path / arm
        plan = load_plan(str(arm_dir))
        assert plan["lora"]["rank"] == 8
        assert plan["lora"]["alpha"] == 8.0
        verify_train_files(plan, script_path=str(arm_dir / "train.sbatch"), check_data=False, check_checkpoint=True)
    p1 = load_plan(str(out_path / "lora_run1"))
    p2 = load_plan(str(out_path / "lora_run2"))
    assert p1["data"]["train"]["path"] == p2["data"]["train"]["path"]
    assert p1["data"]["valid"]["path"] == p2["data"]["valid"]["path"]


def test_partner_wheel_builder_places_temp_venv_beside_out_when_tmpdir_unset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without TMPDIR, train-wheels.sh creates its disposable build venv beside $out rather than under /tmp."""
    monkeypatch.delenv("TMPDIR", raising=False)
    log_file = tmp_path / "wheel_build.log"
    scratch_dir = tmp_path / "scratch_proj"
    out_dir = scratch_dir / "wheels"
    fake_cxx = tmp_path / "g++"
    fake_cxx.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_cxx.chmod(0o755)
    fake_py = tmp_path / "py312"
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, shutil, sys\n"
        f"log = pathlib.Path({str(log_file)!r})\n"
        "args = [a for a in sys.argv[1:] if a != '-I']\n"
        "if args[:2] == ['-m', 'venv']:\n"
        "    vdir = pathlib.Path(args[2])\n"
        "    (vdir / 'bin').mkdir(parents=True, exist_ok=True)\n"
        "    shutil.copy2(__file__, vdir / 'bin' / 'python')\n"
        "    (vdir / 'bin' / 'python').chmod(0o755)\n"
        "    with log.open('a', encoding='utf-8') as fh:\n"
        "        fh.write(f'VENV={vdir}\\n')\n"
        "    sys.exit(0)\n"
        "if args[:2] == ['-m', 'pip']:\n"
        "    with log.open('a', encoding='utf-8') as fh:\n"
        "        fh.write(f'PIP_TMPDIR={os.environ.get(\"TMPDIR\", \"\")}\\n')\n"
        "    if '--wheel-dir' in args:\n"
        "        wd = pathlib.Path(args[args.index('--wheel-dir') + 1])\n"
        "        wd.mkdir(parents=True, exist_ok=True)\n"
        "        if any('torch_harmonics-0.8.0' in a for a in args):\n"
        "            (wd / 'torch_harmonics-0.8.0-cp312-cp312-linux_x86_64.whl').write_bytes(b'whl')\n"
        "    sys.exit(0)\n"
        "if args[:1] == ['-c'] and 'shutil.rmtree' in args[1]:\n"
        "    shutil.rmtree(args[2], ignore_errors=True)\n"
        "    sys.exit(0)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "TMPDIR"}
    env["CXX"] = str(fake_cxx)
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "install" / "train-wheels.sh"), "lumi", str(fake_py), str(out_dir), str(REPO_ROOT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    recorded = log_file.read_text(encoding="utf-8")
    assert f"VENV={scratch_dir}/aimip-harmonics-" in recorded
    assert f"PIP_TMPDIR={scratch_dir}/aimip-harmonics-" in recorded


def test_train_site_container_extra_binds_and_sealed_container_resources(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    train_playground: dict[str, Any],
) -> None:
    """train-site.json container.extra_binds admits external training data and seals container settings in resources."""
    ext_train = tmp_path / "external_bind" / "era5_train"
    ext_valid = tmp_path / "external_bind" / "era5_valid"
    ext_train.mkdir(parents=True)
    ext_valid.mkdir(parents=True)
    (ext_train / "1979.nc").write_bytes(b"CDF\x01")
    (ext_valid / "1980.nc").write_bytes(b"CDF\x01")

    site = load_preset("jupiter")
    site["slurm"]["account"] = "jup01"
    if site["slurm"].get("qos") == CHANGE_ME:
        site["slurm"]["qos"] = ""
    site["container"]["extra_binds"] = [str(tmp_path / "external_bind")]
    site = validate_train_site(site)
    site_file = tmp_path / "jupiter-site.json"
    site_file.write_text(json.dumps(site), encoding="utf-8")
    monkeypatch.setenv("AIMIP_TRAIN_SITE_CONFIG", str(site_file))

    ds_train = _data_spec(
        str(ext_train),
        "*.nc",
        "netcdf4",
        None,
        None,
        label="data",
        hash_content=False,
        extra_binds=site["container"]["extra_binds"],
    )
    ds_valid = _data_spec(
        str(ext_valid),
        "*.nc",
        "netcdf4",
        None,
        None,
        label="valid-data",
        hash_content=False,
        extra_binds=site["container"]["extra_binds"],
    )
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(train_playground["runs_dir"] / "jup_bind_run"),
        site=site,
        site_path=str(site_file),
        data=ds_train,
        valid=ds_valid,
        epochs=2,
        batches_per_epoch=4,
        gpus=4,
    )
    assert plan["resources"]["container"] == {
        "gpu_flag": "--nv",
        "unpack_once_per_node": True,
        "extra_binds": [str(tmp_path / "external_bind")],
    }


def test_partner_native_profile_without_overlay_reports_2026_10_requirement(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    train_playground: dict[str, Any],
) -> None:
    """Partner 2026.5.1 native profile fails early with a clear overlay message for hiro-acev2."""
    import types
    from aimip.runner import _activate_and_verify_fme_runtime

    home = tmp_path / "partner_native"
    home.mkdir()
    (home / "train-runtime.json").write_text(
        '{"variant":"cuda-x86_64","fme":"2026.5.1"}\n', encoding="utf-8"
    )
    monkeypatch.setenv("AIMIP_HOME", str(home))
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(home))
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "native")
    monkeypatch.delenv("AIMIP_REGISTRY", raising=False)
    monkeypatch.delenv("AIMIP_FME_2026_10_OVERLAY", raising=False)
    # The container image has the overlay at its default place, and the suite also runs there.
    monkeypatch.setattr("aimip.runner.DEFAULT_FME_OVERLAY_ROOT", str(tmp_path / "no-overlays"))

    site = load_preset("mn5")
    site["slurm"]["account"] = "ehpc01"
    site = validate_train_site(site)
    with pytest.raises(ConfigError, match="fme 2026.10.0 overlay.*hiro-acev2"):
        build_train_plan(
            model="hiro-acev2",
            run_dir=str(train_playground["runs_dir"] / "hiro_v2_partner"),
            site=site,
            site_path=None,
            smoke=True,
            gpus=1,
            data_dir=str(home),
        )

    fake_fme = types.ModuleType("fme")
    fake_fme.__version__ = "2026.5.1"
    monkeypatch.setitem(sys.modules, "fme", fake_fme)
    with pytest.raises(ConfigError, match="fme 2026.10.0 overlay"):
        _activate_and_verify_fme_runtime(
            "2026.10.0", model_name="hiro-acev2", fme_module="fme.ace.inference"
        )


def test_init_train_site_under_readonly_home_overrides_shared_prefix_profile(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When $AIMIP_HOME is read-only and already contains a shared train-site.json, init_train_site writes to $AIMIP_STATE and load_train_site selects it."""
    from aimip.train_site import resolve_train_site_path

    ro_home = tmp_path / "ro_prefix"
    ro_home.mkdir()
    state_dir = tmp_path / "user_state"
    monkeypatch.setenv("AIMIP_HOME", str(ro_home))
    monkeypatch.setenv("AIMIP_STATE", str(state_dir))
    monkeypatch.delenv("AIMIP_TRAIN_SITE_CONFIG", raising=False)

    init_train_site(preset="mn5", out_path=str(ro_home / "train-site.json"), account="shared_acct")
    real_access = os.access
    monkeypatch.setattr(
        "os.access",
        lambda p, mode: False if (os.fspath(p) == str(ro_home) and (mode & os.W_OK)) else real_access(p, mode),
    )

    written_path, _ = init_train_site(preset="mn5", out_path=None, account="user_acct")
    assert written_path == str(state_dir / "train-site.json")
    assert resolve_train_site_path() == str(state_dir / "train-site.json")
    loaded_path, loaded_doc = load_train_site()
    assert loaded_path == str(state_dir / "train-site.json")
    assert loaded_doc["slurm"]["account"] == "user_acct"


def test_site_mem_per_gpu_none_omits_sbatch_mem_directive(
    train_playground: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    """`--mem-per-gpu none` / `slurm.mem_per_gpu = ''` omits `#SBATCH --mem=` and passes job-script verification."""
    site_out = tmp_path / "mn5-no-mem.json"
    assert (
        main(
            [
                "train",
                "site",
                "init",
                "--preset",
                "mn5",
                "--account",
                "ehpc01",
                "--qos",
                "acc_ehpc",
                "--mem-per-gpu",
                "none",
                "--out",
                str(site_out),
            ]
        )
        == 0
    )
    _, site_doc = load_train_site(str(site_out))
    assert site_doc["slurm"]["mem_per_gpu"] == ""

    td = _data_spec(
        str(train_playground["train_data_dir"]), "*.nc", "netcdf4", None, None, label="data", hash_content=False
    )
    vd = _data_spec(
        str(train_playground["valid_data_dir"]), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False
    )
    out = train_playground["runs_dir"] / "mn5_no_mem_run"
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(out),
        site=site_doc,
        site_path=str(site_out),
        data=td,
        valid=vd,
        gpus=4,
        epochs=1,
        segment_epochs=1,
    )
    assert plan["resources"]["mem"] == ""
    paths = write_train_run(plan)
    sbatch_text = pathlib.Path(paths["script"]).read_text(encoding="utf-8")
    assert "#SBATCH --mem=" not in sbatch_text
    verify_train_files(plan, script_path=paths["script"], check_data=True, check_checkpoint=True)
    check_train_job_script(paths["script"], str(out), str(train_playground["pg_dir"]))


def test_xshield_tuning_default_batch_scales_across_gpu_counts_without_non_divisor_crash(
    train_playground: dict[str, Any],
) -> None:
    """Default batch size for ace2s/hiro-ace avoids 8-on-1-GPU blowup, accepts 3 GPUs, and preserves measured SHiELD+ estimates."""
    td = _data_spec(
        str(train_playground["train_data_dir"]), "*.nc", "netcdf4", None, None, label="data", hash_content=False
    )
    vd = _data_spec(
        str(train_playground["valid_data_dir"]), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False
    )

    for gpus, expected_batch in ((1, 2), (2, 4), (3, 6), (4, 8)):
        plan = build_train_plan(
            model="hiro-ace",
            run_dir=str(train_playground["runs_dir"] / f"hiro_default_g{gpus}"),
            site=train_playground["site"],
            site_path=train_playground["site_path"],
            data=td,
            valid=vd,
            epochs=1,
            segment_epochs=1,
            batches_per_epoch=4,
            gpus=gpus,
        )
        assert plan["schedule"]["batch_size"] == expected_batch
        assert plan["schedule"]["batch_size"] % gpus == 0
        assert "Full-weight EnsembleLoss uses 2 sample(s)/GPU" in plan["estimate"]["basis"]

    # Measured ace2s-shield-plus keeps gpu_hours_a100, s_per_sample_a100, and whole-node billing alongside memory advice.
    lev_shield = build_train_plan(
        model="ace2s-shield-plus",
        run_dir=str(train_playground["runs_dir"] / "shield_plus_lev_est"),
        site=train_playground["site"],
        site_path=train_playground["site_path"],
        data=td,
        valid=vd,
        epochs=1,
        segment_epochs=1,
        batches_per_epoch=4,
        gpus=1,
    )
    assert lev_shield["estimate"]["s_per_sample_a100"] == 0.754
    assert lev_shield["estimate"]["gpu_hours_a100"] > 0
    lev_card = render_plan_card(lev_shield)
    assert f"estimate     {lev_shield['estimate']['gpu_hours_a100']} A100 GPU-h" in lev_card
    assert "n/a A100 GPU-h" not in lev_card
    assert "A100 s/sample from Levante train-bench" in lev_card
    assert "Full-weight EnsembleLoss uses 2 sample(s)/GPU (global batch 2)" in lev_card

    jupiter = load_preset("jupiter")
    jupiter["slurm"]["account"] = "jsc_proj"
    jup_shield = build_train_plan(
        model="ace2s-shield-plus",
        run_dir=str(train_playground["runs_dir"] / "shield_plus_jup_est"),
        site=jupiter,
        site_path=None,
        data=td,
        valid=vd,
        epochs=1,
        segment_epochs=1,
        batches_per_epoch=4,
        gpus=1,
        time="06:00:00",
    )
    assert jup_shield["estimate"]["s_per_sample_a100"] == 0.754
    expected_jup_gpu_h = round(
        4 * jup_shield["schedule"]["batch_size"] * 0.754 * jup_shield["schedule"]["n_forward_steps"] / 2 / 3600.0 * 4,
        4,
    )
    assert jup_shield["estimate"]["gpu_hours_a100"] == expected_jup_gpu_h
    jup_card = render_plan_card(jup_shield)
    assert f"estimate     {jup_shield['estimate']['gpu_hours_a100']} A100 GPU-h" in jup_card
    assert "n/a A100 GPU-h" not in jup_card
    assert "whole node billed (4 devices charged for 1 active GPU(s))" in jup_card
    assert "whole node allocated, 1 of 4 GPUs used" in jup_card
    assert "Full-weight EnsembleLoss uses 2 sample(s)/GPU (global batch 2)" in jup_card


def test_fme_coupled_configure_accepts_validation_time_subset(
    train_playground: dict[str, Any],
) -> None:
    """Coupled 2026.5.1 configuration preserves validation_loader subset while keeping disabled inline inference unsliced."""
    coupled_tr = train_playground["pg_dir"] / "coupled_sub" / "train"
    coupled_va = train_playground["pg_dir"] / "coupled_sub" / "valid"
    for split_root in (coupled_tr, coupled_va):
        for realm in ("atmosphere", "ocean"):
            rdir = split_root / realm
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "shard_01.nc").write_bytes(b"coupled-shard")

    td = _data_spec(
        str(coupled_tr), "*.nc", "netcdf4", "0001-01-01", "0005-12-31", label="data", hash_content=False, paired=True
    )
    vd = _data_spec(
        str(coupled_va),
        "*.nc",
        "netcdf4",
        "0006-01-01",
        "0006-12-31",
        label="valid-data",
        hash_content=False,
        paired=True,
    )
    fake_plan = {
        "model": "samudrace-cm4",
        "backend": "fme",
        "fme_module": "fme.coupled.train",
        "fme_version": "2026.5.1",
        "run_dir": str(train_playground["runs_dir"] / "coupled_subset_ok"),
        "smoke": False,
        "init": {
            "mode": "checkpoint",
            "checkpoint_path": str(train_playground["pg_dir"] / "models" / "samudrace-cm4" / "ckpt.tar"),
        },
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "schedule": {
            "epochs": 2,
            "segment_epochs": 1,
            "batch_size": 1,
            "batches_per_epoch": None,
            "n_forward_steps": 1,
            "loss": "MSE",
            "lr": 1e-5,
            "amp": False,
            "seed": 0,
            "checkpoint_every_n_batches": 100,
            "log_train_every_n_batches": 10,
            "train_evaluation_samples": 4,
            "num_data_workers": 2,
        },
        "data": {"train": td, "valid": vd},
        "backend_extra": {"stepper": {"type": "coupled"}, "inline_start_indices": [0]},
    }
    cfg = build_fme_train_config(fake_plan)
    for realm in ("atmosphere", "ocean"):
        assert "subset" in cfg["validation_loader"]["dataset"][realm]
        assert "subset" not in cfg["inference"]["loader"]["dataset"][realm]
    assert cfg["inference"]["epochs"] == {"start": 3}


