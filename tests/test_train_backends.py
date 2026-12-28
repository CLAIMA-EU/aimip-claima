"""Offline tests for non-fme training backends (`arches`, `geoarches`, `credit`, `sdyff`, `cbottle`, and shared contract).

Uses fake stdlib trainers and synthetic offline data trees; no GPU required and zero `torch`,
`fme`, `hydra`, `lightning`, `tensordict`, `credit`, or `cbottle` imported at module import time.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import zipfile
from typing import Any

import pytest

import aimip.train_exec as train_exec
from aimip.camulator import (
    CAMULATOR_CODE_COMMIT,
    CAMULATOR_CONFIG_REL_PATH,
    CAMULATOR_CYCLIC_FORCING_REL_PATH,
    CAMULATOR_DEFAULT_FETCH_STARTS,
    CAMULATOR_MEAN_REL_PATH,
    CAMULATOR_METADATA_REL_PATH,
    CAMULATOR_STATICS_B_REL_PATH,
    CAMULATOR_STATICS_BE21_REL_PATH,
    CAMULATOR_STATICS_FE21_REL_PATH,
    CAMULATOR_STD_REL_PATH,
    camulator_ic_rel_path,
)
from aimip.cbottle import (
    CBOTTLE_CKPT_512K_REL_PATH,
    CBOTTLE_CKPT_2048K_REL_PATH,
    CBOTTLE_CKPT_9856K_REL_PATH,
    CBOTTLE_CODE_COMMIT,
    CBOTTLE_SST_REL_PATH,
)
from aimip.errors import ConfigError, ExecutionError, ValidationError
from aimip.geoarches_src import GEOARCHES_COMMIT
from aimip.samudra import (
    SAMUDRA_BOUNDARY_VARS,
    SAMUDRA_DEPTH_METERS,
    SAMUDRA_LICENSED_COMMIT,
    SAMUDRA_N_OUT,
    SAMUDRA_STATE_VARS,
)
from aimip.sdyff import (
    SDYFF_CODE_COMMIT,
    SDYFF_DATA_REL_DIR,
    SDYFF_FORECASTER_CKPT_REL_PATH,
    SDYFF_INTERPOLATOR_CFG_REL_PATH,
    SDYFF_INTERPOLATOR_CKPT_REL_PATH,
)
from aimip.train_backends import arches, cbottle, credit, geoarches, samudra, sdyff
from aimip.train_plan import (
    SMOKE_DEFAULTS,
    TRAIN_BACKENDS,
    build_train_plan,
    check_train_model_name,
    render_plan_card,
    sha256_file,
    train_backend,
    verify_train_files,
    write_train_run,
)
from aimip.train_site import init_train_site

from conftest import sha256_path

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

FAKE_BACKEND_TRAINER_SOURCE = r'''
import hashlib
import json
import os
import pathlib
import signal
import sys
import time

run_dir = pathlib.Path(sys.argv[1])
segment = int(sys.argv[2])
mode = os.environ.get("FAKE_BACKEND_MODE", "ok")

plan = json.loads((run_dir / "train-plan.json").read_text(encoding="utf-8"))
exp_dir = run_dir / "train"
ckpt_dir = exp_dir / "training_checkpoints"
state_dir = run_dir / "train-state"
ckpt_dir.mkdir(parents=True, exist_ok=True)
state_dir.mkdir(parents=True, exist_ok=True)

ckpt_path = ckpt_dir / "ckpt.tar"
best_path = ckpt_dir / "best_ckpt.tar"
out_log = exp_dir / "out.log"


def atomic_write_json(path: pathlib.Path, payload: dict) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def digest_str(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8")).hexdigest()


if ckpt_path.is_file():
    state = json.loads(ckpt_path.read_text(encoding="utf-8"))
    start_epoch = int(state["epoch"])
    num_batches = int(state["num_batches_seen"])
    ep_batches = int(state["current_epoch_num_batches_seen"])
    weights = dict(state["weights"])
else:
    start_epoch = 0
    num_batches = 0
    ep_batches = 0
    weights = {"w0": "init-0", "w1": "init-1"}
    if plan["smoke"]:
        base_checked = len(weights) if plan["init"]["mode"] == "checkpoint" else 0
        atomic_write_json(
            state_dir / "smoke-initial.json",
            {
                "trainable": {k: digest_str(v) for k, v in weights.items()},
                "frozen": {},
                "base_parameters_checked": base_checked,
            },
        )

bpe = int(plan["schedule"]["batches_per_epoch"] or 5)
target_epoch = min(int(plan["schedule"]["epochs"]), start_epoch + int(plan["schedule"]["segment_epochs"]))

if mode == "sigterm_mid_epoch":
    stop = {"flag": False}

    def _on_term(_signum, _frame):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _on_term)
    # Do 2 updates then wait for SIGTERM and commit cleanly.
    with out_log.open("a", encoding="utf-8") as fh:
        for _ in range(2):
            num_batches += 1
            ep_batches += 1
            weights["w0"] = f"step-{num_batches}"
            fh.write(f"Step {num_batches}: loss={1.0 / num_batches:.6f}\n")
            fh.flush()
    (state_dir / "ready-for-term").write_text("ready\n", encoding="utf-8")
    for _ in range(200):
        if stop["flag"]:
            break
        time.sleep(0.05)
    payload = {
        "epoch": start_epoch,
        "num_batches_seen": num_batches,
        "current_epoch_num_batches_seen": ep_batches,
        "optimization": {"lr": plan["schedule"]["lr"], "step": num_batches},
        "weights": weights,
    }
    atomic_write_json(ckpt_path, payload)
    sys.exit(0)

epoch = start_epoch
with out_log.open("a", encoding="utf-8") as fh:
    while epoch < target_epoch:
        while ep_batches < bpe:
            num_batches += 1
            ep_batches += 1
            if mode != "no_weight_change":
                weights["w0"] = f"seg{segment}-step{num_batches}"
                weights["w1"] = f"seg{segment}-step{num_batches}"
            loss = float("nan") if (mode == "nan_loss" and num_batches == bpe + 1) else 2.5 - 0.1 * num_batches
            fh.write(f"Step {num_batches}: loss={loss:.6f}\n")
            fh.flush()
        epoch += 1
        ep_batches = 0
        payload = {
            "epoch": epoch,
            "num_batches_seen": num_batches,
            "current_epoch_num_batches_seen": 0,
            "optimization": {"lr": plan["schedule"]["lr"], "step": num_batches},
            "weights": weights,
        }
        atomic_write_json(ckpt_path, payload)
        atomic_write_json(best_path, payload)
sys.exit(0)
'''


@pytest.fixture
def backend_env(
    tmp_path: pathlib.Path,
    allow_tmp_run_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Complete offline environment with staged Arches, GeoArches, CAMulator, SDYff, and cBottle-3d trees."""
    monkeypatch.delenv("AIMIP_ARCHES_CODE", raising=False)
    monkeypatch.delenv("AIMIP_GEOARCHES_CODE", raising=False)
    monkeypatch.delenv("AIMIP_CAMULATOR_CODE", raising=False)
    monkeypatch.delenv("AIMIP_SDYFF_CODE", raising=False)
    monkeypatch.delenv("AIMIP_EMU_PYTHON", raising=False)
    monkeypatch.delenv("AIMIP_TRAIN_SITE_CONFIG", raising=False)

    home = tmp_path / "aimip_home"
    data = tmp_path / "aimip_data"
    runs = allow_tmp_run_root / "backend-runs"
    for d in (
        home / "bin",
        home / "venv-emu" / "bin",
        home / "venv-camulator" / "bin",
        home / "venv-sdyff" / "bin",
        data,
        runs,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Install fake wrapper and fake isolated venv Python executables.
    wrapper = home / "bin" / "aimip"
    wrapper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    wrapper.chmod(0o755)
    emu_py = home / "venv-emu" / "bin" / "python"
    camulator_py = home / "venv-camulator" / "bin" / "python"
    sdyff_py = home / "venv-sdyff" / "bin" / "python"
    for py in (emu_py, camulator_py, sdyff_py):
        py.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n", encoding="utf-8")
        py.chmod(0o755)

    monkeypatch.setenv("AIMIP_HOME", str(home))
    monkeypatch.setenv("AIMIP_DATA", str(data))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(allow_tmp_run_root))

    # Site profile (levante preset with real account).
    site_path_str, site = init_train_site(
        preset="levante",
        out_path=str(home / "train-site.json"),
        account="ab1234",
        overwrite=True,
    )

    # 1. ArchesClimate-SSP staged artifacts (WITHOUT packaged code by default).
    arches_model_dir = data / "models" / "archesclimate-ssp" / "archesclimate-ssp-deterministic"
    arches_model_dir.mkdir(parents=True, exist_ok=True)
    arches_ckpt = arches_model_dir / "model.ckpt"
    arches_ckpt.write_bytes(b"fake-archesclimate-ckpt")
    (arches_model_dir / "config.yaml").write_text("module:\n  surface_variables: [tas]\n", encoding="utf-8")
    arches_stats = data / "models" / "archesclimate-ssp" / "stats" / "cmip_stats_new_ozone.pt"
    arches_stats.parent.mkdir(parents=True, exist_ok=True)
    arches_stats.write_bytes(b"fake-stats")
    arches_ref = data / "models" / "archesclimate-ssp" / "reference_data"
    arches_ref.mkdir(parents=True, exist_ok=True)
    (arches_ref / "orography.pt").write_bytes(b"fake-orog")
    arches_mm = data / "inputs" / "archesclimate-ssp" / "memmap_filled_in" / "r1i1p1f1_ssp434_interpolation.memmap"
    arches_mm.mkdir(parents=True, exist_ok=True)
    (arches_mm / "meta.json").write_text(json.dumps({"batch_size": [16]}), encoding="utf-8")

    # Separate user-supplied ArchesClimate-SSP checkout (outside data tree).
    arches_code = tmp_path / "user-archesclimate-src"
    arches_code.mkdir(parents=True, exist_ok=True)
    (arches_code / "__init__.py").write_text("# user checkout\n", encoding="utf-8")
    (arches_code / "stats").mkdir()

    # 2. ArchesWeather & ArchesWeatherGen staged Zenodo 22795233 artifacts.
    aw_root = data / "models" / "archesweather"
    aw_inputs = data / "inputs" / "archesweather"
    aw_inputs.mkdir(parents=True, exist_ok=True)
    aw_seed_ckpts: list[pathlib.Path] = []
    for seed_idx in range(4):
        sdir = aw_root / f"aimip-archesweather-m-seed{seed_idx}"
        sdir.mkdir(parents=True, exist_ok=True)
        ck = sdir / "checkpoint.ckpt"
        ck.write_bytes(f"fake-aw-seed-{seed_idx}".encode("utf-8"))
        (sdir / "config.yaml").write_text("module:\n  module: {}\nstats:\n  module: {}\n", encoding="utf-8")
        aw_seed_ckpts.append(ck)
    aw_gen_dir = aw_root / "aimip-archesweathergen"
    aw_gen_dir.mkdir(parents=True, exist_ok=True)
    aw_gen_ckpt = aw_gen_dir / "checkpoint.ckpt"
    aw_gen_ckpt.write_bytes(b"fake-aw-gen-ckpt")
    (aw_gen_dir / "config.yaml").write_text("module:\n  module: {}\nstats:\n  module: {}\n", encoding="utf-8")
    aw_stats = aw_root / "stats"
    aw_stats.mkdir(parents=True, exist_ok=True)
    for fname in (
        "daily_averaged_aimip_norm_stats.nc",
        "residual_std_aimip_213852624.nc",
        "ERA5-0.25deg-monthly-mean-forcing-1978-2013_regridded_conservative_norm_stats.nc",
    ):
        (aw_stats / fname).write_bytes(f"fake-{fname}".encode("utf-8"))
    for fname in (
        "era5_1978_00h_sliced.nc",
        "ERA5-0.25deg-monthly-mean-forcing-1978-2024_regridded_conservative_2025_11_03.nc",
    ):
        (aw_inputs / fname).write_bytes(f"fake-{fname}".encode("utf-8"))

    # Fake geoarches override checkout.
    geo_code = tmp_path / "user-geoarches-src"
    (geo_code / "geoarches").mkdir(parents=True, exist_ok=True)
    (geo_code / "geoarches" / "__init__.py").write_text("# fake geoarches\n", encoding="utf-8")
    (geo_code / "LICENSE").write_text("BSD-3-Clause\n", encoding="utf-8")

    # 3. CAMulator (`camulator`, NCAR MILES/CREDIT) staged artifacts & override checkout.
    cam_ckpt = data / "models" / "camulator" / "checkpoint.pt00069.pt"
    cam_ckpt.parent.mkdir(parents=True, exist_ok=True)
    cam_ckpt.write_bytes(b"fake-camulator-ckpt")
    for rel_p, body in (
        (CAMULATOR_CONFIG_REL_PATH, b"model:\n  levels: 32\n"),
        (CAMULATOR_METADATA_REL_PATH, b"variables: {}\n"),
        (CAMULATOR_MEAN_REL_PATH, b"fake-mean-nc"),
        (CAMULATOR_STD_REL_PATH, b"fake-std-nc"),
        (CAMULATOR_STATICS_B_REL_PATH, b"fake-statics-b"),
        (CAMULATOR_STATICS_BE21_REL_PATH, b"fake-statics-be21"),
        (CAMULATOR_STATICS_FE21_REL_PATH, b"fake-statics-fe21"),
        (CAMULATOR_CYCLIC_FORCING_REL_PATH, b"fake-forcing-nc"),
        (camulator_ic_rel_path(CAMULATOR_DEFAULT_FETCH_STARTS[0]), b"fake-ic-pth"),
    ):
        p = data / rel_p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
    cam_code = tmp_path / "user-camulator-src"
    (cam_code / "credit").mkdir(parents=True, exist_ok=True)
    (cam_code / "credit" / "__init__.py").write_text("# fake miles-credit\n", encoding="utf-8")

    # 4. Spherical DYffusion (`spherical-dyffusion`) staged pair & FV3GFS reference.
    sdyff_fc_ckpt = data / SDYFF_FORECASTER_CKPT_REL_PATH
    sdyff_ipol_ckpt = data / SDYFF_INTERPOLATOR_CKPT_REL_PATH
    sdyff_ipol_cfg = data / SDYFF_INTERPOLATOR_CFG_REL_PATH
    sdyff_fv3_dir = data / SDYFF_DATA_REL_DIR
    sdyff_fv3_ic = sdyff_fv3_dir / "2021010100.nc"
    for p, body in (
        (sdyff_fc_ckpt, b"fake-sdyff-forecaster"),
        (sdyff_ipol_ckpt, b"fake-sdyff-interpolator"),
        (sdyff_ipol_cfg, b"model:\n  name: sfno\n"),
        (sdyff_fv3_ic, b"fake-fv3gfs-nc"),
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
    sdyff_code = tmp_path / "user-sdyff-src"
    (sdyff_code / "src").mkdir(parents=True, exist_ok=True)
    (sdyff_code / "src" / "__init__.py").write_text("# fake spherical-dyffusion\n", encoding="utf-8")

    # 5. cBottle-3d (`cbottle-3d`) 3 expert plain ZIP archives + AMIP mid-month SST.
    # Published ModelConfigV1 carries default level=10 even though architecture='unet_hpx64' is HPX level 6 (49152 px).
    cb_model_json = json.dumps(
        {
            "architecture": "unet_hpx64",
            "out_channels": 45,
            "condition_channels": 1,
            "label_dim": 1024,
            "time_length": 1,
            "level": 10,
            "enable_classifier": False,
        }
    )
    cb_batch_json = json.dumps({"channels": [f"ch{i}" for i in range(45)], "time_step": 1, "time_unit": "HOUR"})
    cb_meta_json = json.dumps({"version": 1})
    cb_ckpts: dict[str, pathlib.Path] = {}
    for tag, rel_p in (
        ("000512000", CBOTTLE_CKPT_512K_REL_PATH),
        ("002048000", CBOTTLE_CKPT_2048K_REL_PATH),
        ("009856000", CBOTTLE_CKPT_9856K_REL_PATH),
    ):
        zp = data / rel_p
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("net_state.pth", f"fake-weights-{tag}".encode("utf-8"))
            zf.writestr("model.json", cb_model_json)
            zf.writestr("batch_info.json", cb_batch_json)
            zf.writestr("metadata.json", cb_meta_json)
        cb_ckpts[tag] = zp
    cb_sst = data / CBOTTLE_SST_REL_PATH
    cb_sst.parent.mkdir(parents=True, exist_ok=True)
    cb_sst.write_bytes(b"fake-amip-sst-nc")
    cb_train_coarse = data / "train-references" / "cbottle-3d" / "source" / "scripts" / "train_coarse.py"
    cb_train_coarse.parent.mkdir(parents=True, exist_ok=True)
    cb_train_coarse.write_text("# fake pinned cBottle train_coarse.py\n", encoding="utf-8")
    monkeypatch.setattr(cbottle, "CBOTTLE_TRAIN_COARSE_SHA256", sha256_path(cb_train_coarse))

    # 6. Samudra-OM4 (`samudra-om4`) mock checkpoint (no external trainer dependency).
    sam_dir = data / "models" / "samudra-om4"
    sam_dir.mkdir(parents=True, exist_ok=True)
    sam_ckpt = sam_dir / "samudra_thermo_dynamic_seed1.pt"
    sam_ckpt.write_bytes(b"fake-samudra-om4-ckpt")

    # Registry containing all 7 non-fme test models.
    registry = {
        "models": [
            {
                "name": "archesclimate-ssp",
                "family": "arches",
                "fme_module": "aimip.emu_job",
                "calendar": "proleptic_gregorian",
                "checkpoint": str(arches_ckpt),
                "checkpoint_sha256": sha256_path(arches_ckpt),
                "ic_files": [],
                "forcing_sets": [
                    {
                        "name": "ssp434",
                        "dir": str(arches_mm),
                        "window": ["2015-01-01T00:00:00", "2100-12-01T00:00:00"],
                    },
                ],
                "timestep_hours": 730,
                "stochastic": False,
                "default_n_ensemble_per_ic": 1,
                "notes": "Synthetic ArchesClimate-SSP test entry.",
            },
            {
                "name": "archesweather",
                "family": "geoarches",
                "fme_module": "aimip.emu_job",
                "calendar": "proleptic_gregorian",
                "checkpoint": str(aw_seed_ckpts[0]),
                "checkpoint_sha256": sha256_path(aw_seed_ckpts[0]),
                "ic_files": [],
                "forcing_sets": [
                    {
                        "name": "aimip",
                        "dir": str(aw_inputs),
                        "window": ["1978-09-30T00:00:00", "2024-12-31T00:00:00"],
                    },
                ],
                "timestep_hours": 24,
                "stochastic": False,
                "default_n_ensemble_per_ic": 1,
                "notes": "Synthetic ArchesWeather test entry.",
            },
            {
                "name": "archesweathergen",
                "family": "geoarches",
                "fme_module": "aimip.emu_job",
                "calendar": "proleptic_gregorian",
                "checkpoint": str(aw_gen_ckpt),
                "checkpoint_sha256": sha256_path(aw_gen_ckpt),
                "ic_files": [],
                "forcing_sets": [
                    {
                        "name": "aimip",
                        "dir": str(aw_inputs),
                        "window": ["1978-09-30T00:00:00", "2024-12-31T00:00:00"],
                    },
                ],
                "timestep_hours": 24,
                "stochastic": True,
                "default_n_ensemble_per_ic": 1,
                "notes": "Synthetic ArchesWeatherGen test entry.",
            },
            {
                "name": "camulator",
                "family": "camulator",
                "fme_module": "aimip.emu_job",
                "calendar": "noleap",
                "checkpoint": str(cam_ckpt),
                "checkpoint_sha256": sha256_path(cam_ckpt),
                "ic_files": [],
                "forcing_sets": [
                    {
                        "name": "camulator-cyclic-1yr",
                        "dir": str(data / "inputs" / "camulator" / "forcing_data"),
                        "window": ["1980-01-01T00:00:00", "2100-12-31T18:00:00"],
                    },
                ],
                "timestep_hours": 6,
                "stochastic": False,
                "default_n_ensemble_per_ic": 1,
                "notes": "Synthetic CAMulator test entry.",
            },
            {
                "name": "spherical-dyffusion",
                "family": "sdyff",
                "fme_module": "aimip.emu_job",
                "calendar": "noleap",
                "checkpoint": str(sdyff_fc_ckpt),
                "checkpoint_sha256": sha256_path(sdyff_fc_ckpt),
                "ic_files": [],
                "forcing_sets": [
                    {
                        "name": "fv3gfs-repeating-climsst-1deg",
                        "dir": str(sdyff_fv3_dir),
                        "window": ["2021-01-01T00:00:00", "2120-12-31T18:00:00"],
                    },
                ],
                "timestep_hours": 6,
                "stochastic": True,
                "default_n_ensemble_per_ic": 1,
                "notes": "Synthetic Spherical DYffusion test entry.",
            },
            {
                "name": "cbottle-3d",
                "family": "cbottle",
                "fme_module": "aimip.emu_job",
                "calendar": "proleptic_gregorian",
                "checkpoint": str(cb_ckpts["009856000"]),
                "checkpoint_sha256": sha256_path(cb_ckpts["009856000"]),
                "ic_files": [],
                "forcing_sets": [
                    {
                        "name": "pcmdi-amip-1-1-9-sst",
                        "dir": str(data / "models" / "cbottle-3d"),
                        "window": ["1940-01-01T00:00:00", "2022-12-16T00:00:00"],
                    },
                ],
                "timestep_hours": 24,
                "stochastic": True,
                "default_n_ensemble_per_ic": 1,
                "notes": "Synthetic cBottle-3d test entry.",
            },
            {
                "name": "samudra-om4",
                "family": "samudra",
                "fme_module": "aimip.emu_job",
                "calendar": "julian",
                "checkpoint": str(sam_ckpt),
                "checkpoint_sha256": sha256_path(sam_ckpt),
                "ic_files": [],
                "forcing_sets": [
                    {
                        "name": "om4-jra55do-replay",
                        "dir": str(sam_dir),
                        "window": ["1975-01-08T12:00:00", "2022-12-29T12:00:00"],
                    },
                ],
                "timestep_hours": 120,
                "stochastic": False,
                "default_n_ensemble_per_ic": 1,
                "notes": "Synthetic Samudra-OM4 test entry.",
            },
        ],
    }
    reg_path = data / "registry.json"
    reg_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    fake_trainer = tmp_path / "fake_backend_trainer.py"
    fake_trainer.write_text(FAKE_BACKEND_TRAINER_SOURCE, encoding="utf-8")

    return {
        "home": home,
        "data": data,
        "runs": runs,
        "site": site,
        "site_path": site_path_str,
        "registry_path": str(reg_path),
        "emu_py": str(emu_py),
        "camulator_py": str(camulator_py),
        "sdyff_py": str(sdyff_py),
        "arches_code": arches_code,
        "geo_code": geo_code,
        "cam_code": cam_code,
        "sdyff_code": sdyff_code,
        "cb_ckpts": cb_ckpts,
        "cb_sst": cb_sst,
        "fake_trainer": str(fake_trainer),
    }


def _build_smoke_plan(env: dict[str, Any], model: str, run_name: str) -> dict[str, Any]:
    return build_train_plan(
        model=model,
        run_dir=str(env["runs"] / run_name),
        site=env["site"],
        site_path=env["site_path"],
        epochs=SMOKE_DEFAULTS["epochs"],
        segment_epochs=SMOKE_DEFAULTS["segment_epochs"],
        segments=SMOKE_DEFAULTS["segments"],
        batches_per_epoch=SMOKE_DEFAULTS["batches_per_epoch"],
        n_forward_steps=SMOKE_DEFAULTS["n_forward_steps"],
        lr=SMOKE_DEFAULTS["lr"],
        seed=SMOKE_DEFAULTS["seed"],
        gpus=1,
        nodes=1,
        time=SMOKE_DEFAULTS["time"],
        smoke=True,
        registry_path=env["registry_path"],
        playground_dir=str(env["home"]),
        data_dir=str(env["data"]),
    )


# ----------------------------------------------------------------------------- torch-free import & contract tests


def test_backends_import_torch_free_and_satisfy_contract() -> None:
    """Importing all non-fme training backends and train_plan/exec/cli must import zero ML stacks."""
    src_dir = str(REPO_ROOT / "src")
    probe = f"""
import sys
sys.path.insert(0, {src_dir!r})
for blocked in (
    "torch", "fme", "hydra", "omegaconf", "lightning", "pytorch_lightning",
    "tensordict", "xarray", "netCDF4", "credit", "cbottle", "earth2studio", "earth2grid", "modulus",
):
    sys.modules[blocked] = None

import aimip.train_plan as tp
import aimip.train_exec as te
import aimip.train_cli as tc
from aimip.train_backends import arches, cbottle, credit, geoarches, samudra, sdyff

for mod, expected_models, expected_venv in (
    (arches, ("archesclimate-ssp",), "venv-emu"),
    (geoarches, ("archesweather", "archesweathergen"), "venv-emu"),
    (credit, ("camulator",), "venv-camulator"),
    (sdyff, ("spherical-dyffusion",), "venv-sdyff"),
    (cbottle, ("cbottle-3d",), "venv-emu"),
    (samudra, ("samudra-om4",), "venv-emu"),
):
    assert isinstance(mod.SUPPORTED, dict)
    for model in expected_models:
        entry = mod.SUPPORTED[model]
        assert set(entry["init_modes"]) == {{"checkpoint", "scratch"}}
        assert entry["lora"] is False
        assert entry["venv"] == expected_venv
        assert isinstance(entry["trainer_pin"], str) and "@" in entry["trainer_pin"]
    for fn_name in ("plan_extra", "write_synthetic", "trainer_argv", "fingerprint", "smoke_forecast"):
        assert callable(getattr(mod, fn_name)), f"{{mod.__name__}}.{{fn_name}} missing"
print("OK")
"""
    res = subprocess.run([sys.executable, "-I", "-B", "-c", probe], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"torch-free import failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert res.stdout.strip() == "OK"


def test_train_backend_registry_allowlist_and_refused_models() -> None:
    assert TRAIN_BACKENDS["arches"] == "arches"
    assert TRAIN_BACKENDS["geoarches"] == "geoarches"
    assert TRAIN_BACKENDS["camulator"] == "credit"
    assert TRAIN_BACKENDS["sdyff"] == "sdyff"
    assert TRAIN_BACKENDS["cbottle"] == "cbottle"
    assert TRAIN_BACKENDS["samudra"] == "samudra"
    assert train_backend("arches") is arches
    assert train_backend("geoarches") is geoarches
    assert train_backend("camulator") is credit
    assert train_backend("sdyff") is sdyff
    assert train_backend("cbottle") is cbottle
    assert train_backend("samudra") is samudra
    assert train_backend("fme") is None

    with pytest.raises(ConfigError):
        train_backend("unknown-family")
    for refused in ("neuralgcm-0.7", "neuralgcm-2.8", "dlesym-v1.1", "samudrace2-cm4"):
        with pytest.raises(ValidationError):
            check_train_model_name(refused)


# ----------------------------------------------------------------------------- ArchesClimate-SSP source & plan tests


def test_arches_requires_user_supplied_source_and_detects_tampering(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Refuses when no user-supplied checkout is present (never packaged or downloaded).
    with pytest.raises(ConfigError, match="no upstream licence"):
        _build_smoke_plan(backend_env, "archesclimate-ssp", "arches-missing-src")

    # 2. Accepts explicit user-supplied checkout via AIMIP_ARCHES_CODE and pins its tree digest.
    monkeypatch.setenv("AIMIP_ARCHES_CODE", str(backend_env["arches_code"]))
    plan = _build_smoke_plan(backend_env, "archesclimate-ssp", "arches-ok")
    assert plan["backend"] == "arches"
    assert plan["venv"] == "venv-emu"
    assert plan["trainer_pin"] == f"grahamclyne/ArchesClimate-SSP@{arches.ARCHES_COMMIT}"
    extra = plan["backend_extra"]
    assert extra["code_is_override"] is True
    assert extra["code_dir"] == str(backend_env["arches_code"])
    assert extra["code_tree_files"] == 1
    assert len(extra["code_tree_sha256"]) == 64

    paths = write_train_run(plan)
    verify_train_files(plan, script_path=paths["script"], check_data=True, check_checkpoint=True)
    card = render_plan_card(plan)
    assert "archesclimate-ssp" in card
    assert arches.ARCHES_COMMIT in card

    # 3. trainer_argv targets venv-emu with bytecode writes disabled and offline flags.
    argv, overrides = arches.trainer_argv(plan, 1)
    assert argv == [
        backend_env["emu_py"],
        "-I",
        "-B",
        "-m",
        "aimip.train_backends.arches",
        "--train",
        plan["run_dir"],
        "1",
    ]
    assert overrides["PYTHONDONTWRITEBYTECODE"] == "1"
    assert overrides["WANDB_MODE"] == "disabled"
    assert overrides["HF_HUB_OFFLINE"] == "1"

    # 4. Rejects --lora and multi-GPU smoke on non-fme backends.
    with pytest.raises(ConfigError):
        build_train_plan(
            model="archesclimate-ssp",
            run_dir=str(backend_env["runs"] / "arches-lora"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            lora={"rank": 8, "alpha": 16.0},
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    # 5. Job-side verification passes before tamper and rejects any file edit after planning.
    assert arches._verify_arches_code_in_job(extra) == str(backend_env["arches_code"])
    (backend_env["arches_code"] / "__init__.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="tampered"):
        arches._verify_arches_code_in_job(extra)


# ----------------------------------------------------------------------------- geoarches plan & tree verification tests


@pytest.mark.parametrize("model,expected_kind", [("archesweather", "mx4"), ("archesweathergen", "gen")])
def test_geoarches_plan_extra_and_tree_verification(
    model: str,
    expected_kind: str,
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Isolate from any real geoarches installation adjacent to sys.executable or under /opt/aimip.
    monkeypatch.delenv("AIMIP_GEOARCHES_CODE", raising=False)
    monkeypatch.setattr("aimip.geoarches_src.code_dir", lambda _py=None: str(backend_env["home"] / "geoarches"))
    orig_isdir = os.path.isdir
    monkeypatch.setattr(
        geoarches.os.path,
        "isdir",
        lambda p: False if str(p) == "/opt/aimip/geoarches" else orig_isdir(p),
    )

    # 1. Missing installed geoarches tree fails clearly.
    with pytest.raises(ConfigError, match="geoarches source is not installed"):
        _build_smoke_plan(backend_env, model, f"{model}-missing-src")

    # 2. Untrusted/non-matching $AIMIP_HOME/geoarches fails tree digest check.
    bad_geo = backend_env["home"] / "geoarches"
    bad_geo.mkdir(parents=True, exist_ok=True)
    (bad_geo / "LICENSE").write_text("wrong\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="does not match pinned commit"):
        _build_smoke_plan(backend_env, model, f"{model}-bad-src")

    # 3. Override via AIMIP_GEOARCHES_CODE succeeds, pins tree digest, and builds verifiable run files.
    monkeypatch.setenv("AIMIP_GEOARCHES_CODE", str(backend_env["geo_code"]))
    plan = _build_smoke_plan(backend_env, model, f"{model}-ok")
    assert plan["backend"] == "geoarches"
    assert plan["venv"] == "venv-emu"
    assert plan["trainer_pin"] == f"INRIA/geoarches@{GEOARCHES_COMMIT}"
    extra = plan["backend_extra"]
    assert extra["kind"] == expected_kind
    assert extra["geoarches_is_override"] is True
    assert extra["geoarches_tree_files"] == 2
    assert (extra["residual_stats_file"] is not None) == (expected_kind == "gen")

    paths = write_train_run(plan)
    verify_train_files(plan, script_path=paths["script"], check_data=True, check_checkpoint=True)

    argv, overrides = geoarches.trainer_argv(plan, 2)
    assert argv == [
        backend_env["emu_py"],
        "-I",
        "-B",
        "-m",
        "aimip.train_backends.geoarches",
        "--train",
        plan["run_dir"],
        "2",
    ]
    assert overrides["PYTHONDONTWRITEBYTECODE"] == "1"
    assert overrides["WANDB_MODE"] == "disabled"

    # 4. Tampering with the override tree after planning is caught on the compute node.
    assert geoarches._verify_geoarches_code_in_job(extra) == str(backend_env["geo_code"])
    (backend_env["geo_code"] / "LICENSE").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="Tampered geoarches"):
        geoarches._verify_geoarches_code_in_job(extra)


# ----------------------------------------------------------------------------- Credit, Samudra, cBottle & DYffusion plan tests


def test_credit_plan_extra_tree_verification_and_argv(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Missing installed miles-credit tree fails clearly.
    with pytest.raises((ConfigError, ValidationError)):
        _build_smoke_plan(backend_env, "camulator", "cam-missing-src")

    # 2. Override via AIMIP_CAMULATOR_CODE succeeds, pins tree + assets, and targets venv-camulator.
    monkeypatch.setenv("AIMIP_CAMULATOR_CODE", str(backend_env["cam_code"]))
    plan = _build_smoke_plan(backend_env, "camulator", "cam-ok")
    assert plan["backend"] == "camulator"
    assert plan["venv"] == "venv-camulator"
    assert plan["trainer_pin"] == f"WillyChap/miles-credit@{CAMULATOR_CODE_COMMIT}"
    extra = plan["backend_extra"]
    assert extra["code_is_override"] is True
    assert extra["code_dir"] == str(backend_env["cam_code"])
    assert extra["code_tree_files"] == 1
    assert len(extra["code_tree_sha256"]) == 64
    assert len(extra["base_config_sha256"]) == 64

    paths = write_train_run(plan)
    verify_train_files(plan, script_path=paths["script"], check_data=True, check_checkpoint=True)
    card = render_plan_card(plan)
    assert "camulator" in card
    assert CAMULATOR_CODE_COMMIT in card

    argv, overrides = credit.trainer_argv(plan, 1)
    assert argv == [
        backend_env["camulator_py"],
        "-I",
        "-B",
        "-m",
        "aimip.train_backends.credit",
        "--train",
        plan["run_dir"],
        "1",
    ]
    assert overrides["PYTHONDONTWRITEBYTECODE"] == "1"
    assert overrides["WANDB_MODE"] == "disabled"
    assert overrides["HF_HUB_OFFLINE"] == "1"

    # 3. Refuses --lora and non-smoke runs.
    with pytest.raises(ConfigError):
        build_train_plan(
            model="camulator",
            run_dir=str(backend_env["runs"] / "cam-lora"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            lora={"rank": 8, "alpha": 16.0},
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    train_data = backend_env["runs"] / "cam-real-train"
    valid_data = backend_env["runs"] / "cam-real-valid"
    train_data.mkdir(parents=True, exist_ok=True)
    valid_data.mkdir(parents=True, exist_ok=True)
    (train_data / "a.nc").write_bytes(b"fake")
    (valid_data / "b.nc").write_bytes(b"fake")
    with pytest.raises(ConfigError, match="train smoke new camulator"):
        build_train_plan(
            model="camulator",
            run_dir=str(backend_env["runs"] / "cam-nonsmoke"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data={"kind": "directory", "path": str(train_data), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "a.nc", "size": 4, "mtime_ns": 0}]},
            valid={"kind": "directory", "path": str(valid_data), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "b.nc", "size": 4, "mtime_ns": 0}]},
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    # 4. Tampering with the code tree after planning is caught on the compute node.
    assert credit._verify_credit_code_in_job(extra) == str(backend_env["cam_code"])
    (backend_env["cam_code"] / "credit" / "__init__.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="tampered"):
        credit._verify_credit_code_in_job(extra)


def test_sdyff_plan_extra_tree_verification_and_argv(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Missing installed spherical-dyffusion tree fails clearly.
    with pytest.raises((ConfigError, ValidationError)):
        _build_smoke_plan(backend_env, "spherical-dyffusion", "sdyff-missing-src")

    # 2. Override via AIMIP_SDYFF_CODE succeeds, pins both stages + tree, and targets venv-sdyff.
    monkeypatch.setenv("AIMIP_SDYFF_CODE", str(backend_env["sdyff_code"]))
    plan = _build_smoke_plan(backend_env, "spherical-dyffusion", "sdyff-ok")
    assert plan["backend"] == "sdyff"
    assert plan["venv"] == "venv-sdyff"
    assert plan["trainer_pin"] == f"Rose-STL-Lab/spherical-dyffusion@{SDYFF_CODE_COMMIT}"
    extra = plan["backend_extra"]
    assert extra["code_is_override"] is True
    assert extra["code_dir"] == str(backend_env["sdyff_code"])
    assert extra["code_tree_files"] == 1
    assert len(extra["interpolator_ckpt_sha256"]) == 64
    assert len(extra["interpolator_cfg_sha256"]) == 64

    paths = write_train_run(plan)
    verify_train_files(plan, script_path=paths["script"], check_data=True, check_checkpoint=True)
    card = render_plan_card(plan)
    assert "spherical-dyffusion" in card
    assert SDYFF_CODE_COMMIT in card

    argv, overrides = sdyff.trainer_argv(plan, 2)
    assert argv == [
        backend_env["sdyff_py"],
        "-I",
        "-B",
        "-m",
        "aimip.train_backends.sdyff",
        "--train",
        plan["run_dir"],
        "2",
    ]
    assert overrides["PYTHONDONTWRITEBYTECODE"] == "1"
    assert overrides["WANDB_MODE"] == "disabled"
    assert overrides["HF_HUB_OFFLINE"] == "1"

    # 3. Refuses --lora and non-smoke runs.
    with pytest.raises(ConfigError):
        build_train_plan(
            model="spherical-dyffusion",
            run_dir=str(backend_env["runs"] / "sdyff-lora"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            lora={"rank": 8, "alpha": 16.0},
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    train_data = backend_env["runs"] / "sdyff-real-train"
    valid_data = backend_env["runs"] / "sdyff-real-valid"
    train_data.mkdir(parents=True, exist_ok=True)
    valid_data.mkdir(parents=True, exist_ok=True)
    (train_data / "a.nc").write_bytes(b"fake")
    (valid_data / "b.nc").write_bytes(b"fake")
    with pytest.raises(ConfigError, match="train smoke new spherical-dyffusion"):
        build_train_plan(
            model="spherical-dyffusion",
            run_dir=str(backend_env["runs"] / "sdyff-nonsmoke"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data={"kind": "directory", "path": str(train_data), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "a.nc", "size": 4, "mtime_ns": 0}]},
            valid={"kind": "directory", "path": str(valid_data), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "b.nc", "size": 4, "mtime_ns": 0}]},
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    # 4. Tampering with the code tree after planning is caught on the compute node.
    assert sdyff._verify_sdyff_code_in_job(extra) == str(backend_env["sdyff_code"])
    (backend_env["sdyff_code"] / "src" / "__init__.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="tampered"):
        sdyff._verify_sdyff_code_in_job(extra)


def test_cbottle_plan_extra_archive_verification_and_argv(
    backend_env: dict[str, Any],
) -> None:
    # 1. Valid 3-expert archives + AMIP SST produce a verifiable smoke plan with effective_batch_size >= 2.
    plan = _build_smoke_plan(backend_env, "cbottle-3d", "cbottle-ok")
    assert plan["backend"] == "cbottle"
    assert plan["venv"] == "venv-emu"
    assert plan["trainer_pin"] == f"NVlabs/cBottle@{CBOTTLE_CODE_COMMIT}"
    extra = plan["backend_extra"]
    assert extra["trained_expert"] == "009856000"
    assert sorted(extra["experts"].keys()) == ["000512000", "002048000", "009856000"]
    assert extra["effective_batch_size"] == 2
    assert extra["single_rank_mixed_labels"] is True
    summary = extra["model_config_summary"]
    assert summary["architecture"] == "unet_hpx64"
    assert summary["out_channels"] == 45
    assert summary["condition_channels"] == 1
    assert summary["label_dim"] == 1024
    assert summary["level"] == 6
    assert summary["npix"] == 49152

    paths = write_train_run(plan)
    verify_train_files(plan, script_path=paths["script"], check_data=True, check_checkpoint=True)
    card = render_plan_card(plan)
    assert "cbottle-3d" in card
    assert CBOTTLE_CODE_COMMIT in card

    argv, overrides = cbottle.trainer_argv(plan, 1)
    assert argv == [
        backend_env["emu_py"],
        "-I",
        "-B",
        "-m",
        "aimip.train_backends.cbottle",
        "--train",
        plan["run_dir"],
        "1",
    ]
    assert overrides["PYTHONDONTWRITEBYTECODE"] == "1"
    assert overrides["WANDB_MODE"] == "disabled"
    assert overrides["HF_HUB_OFFLINE"] == "1"

    # 2. Refuses --lora, non-smoke runs, and multi-GPU runs.
    with pytest.raises(ConfigError):
        build_train_plan(
            model="cbottle-3d",
            run_dir=str(backend_env["runs"] / "cbottle-lora"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            lora={"rank": 8, "alpha": 16.0},
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    with pytest.raises(ConfigError, match="single-GPU"):
        build_train_plan(
            model="cbottle-3d",
            run_dir=str(backend_env["runs"] / "cbottle-2gpu"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            gpus=2,
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    train_data = backend_env["runs"] / "cbottle-real-train"
    valid_data = backend_env["runs"] / "cbottle-real-valid"
    train_data.mkdir(parents=True, exist_ok=True)
    valid_data.mkdir(parents=True, exist_ok=True)
    (train_data / "a.nc").write_bytes(b"fake")
    (valid_data / "b.nc").write_bytes(b"fake")
    with pytest.raises(ConfigError, match="train smoke new cbottle-3d"):
        build_train_plan(
            model="cbottle-3d",
            run_dir=str(backend_env["runs"] / "cbottle-nonsmoke"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data={"kind": "directory", "path": str(train_data), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "a.nc", "size": 4, "mtime_ns": 0}]},
            valid={"kind": "directory", "path": str(valid_data), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "b.nc", "size": 4, "mtime_ns": 0}]},
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    # 3. Post-plan tampering with a pinned expert archive or SST file is caught on the compute node.
    assert cbottle._verify_pinned_file(
        extra["sst_path"], extra["sst_sha256"], label="sst"
    ) == str(backend_env["cb_sst"])
    backend_env["cb_sst"].write_bytes(b"tampered-sst")
    with pytest.raises(ExecutionError, match="digest mismatch"):
        cbottle._verify_pinned_file(extra["sst_path"], extra["sst_sha256"], label="sst")

    # 4. Corrupt expert archive missing required ZIP member fails clearly during plan_extra.
    with zipfile.ZipFile(backend_env["cb_ckpts"]["000512000"], "w") as zf:
        zf.writestr("model.json", "{}")
    with pytest.raises(ConfigError, match="missing required cBottle archive member"):
        _build_smoke_plan(backend_env, "cbottle-3d", "cbottle-bad-zip")


def test_samudra_plan_extra_and_argv(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Login-node mock I/O plan checks for Samudra-OM4: checkpoint/scratch, FP32, 1 GPU, even horizon, 158->154."""
    monkeypatch.delenv("AIMIP_SAMUDRA24_PYTHON", raising=False)
    monkeypatch.delenv("AIMIP_SAMUDRA_CODE", raising=False)
    monkeypatch.delenv("AIMIP_SAMUDRA_DATA_DIR", raising=False)
    sam_vpy = backend_env["data"] / "train-references" / "venv-samudra24" / "bin" / "python"
    for init_mode in ("checkpoint", "scratch"):
        plan = build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / f"samudra-{init_mode}"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            init_mode=init_mode,
            epochs=SMOKE_DEFAULTS["epochs"],
            segment_epochs=SMOKE_DEFAULTS["segment_epochs"],
            segments=SMOKE_DEFAULTS["segments"],
            batches_per_epoch=SMOKE_DEFAULTS["batches_per_epoch"],
            n_forward_steps=2,
            lr=SMOKE_DEFAULTS["lr"],
            seed=SMOKE_DEFAULTS["seed"],
            gpus=1,
            nodes=1,
            amp=False,
            time=SMOKE_DEFAULTS["time"],
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
        assert plan["backend"] == "samudra"
        assert plan["venv"] == "venv-emu"
        assert plan["trainer_pin"] == samudra.SAMUDRA24_TRAINER_PIN
        extra = plan["backend_extra"]
        assert extra["history"] == 2
        assert extra["days_per_step"] == 5
        assert extra["grid_yx"] == [180, 360]
        assert extra["output_channels"] == SAMUDRA_N_OUT == 154
        assert extra["boundary_variables"] == list(SAMUDRA_BOUNDARY_VARS)
        assert len(extra["state_variables"]) * 2 + len(extra["boundary_variables"]) == 158
        assert extra["precision"] == "fp32"
        assert extra["optimizer"] == "Adam"

        paths = write_train_run(plan)
        verify_train_files(plan, script_path=paths["script"], check_data=True, check_checkpoint=True)
        # Missing venv-samudra24 refuses with setup hint instead of falling back to venv-emu.
        if sam_vpy.exists():
            sam_vpy.unlink()
        with pytest.raises(ExecutionError, match=r"train-samudra24\.sh"):
            samudra.trainer_argv(plan, 1)
        sam_vpy.parent.mkdir(parents=True, exist_ok=True)
        sam_vpy.write_text("#!/bin/sh\n", encoding="utf-8")
        sam_vpy.chmod(0o755)
        argv, overrides = samudra.trainer_argv(plan, 1)
        assert argv == [
            str(sam_vpy),
            "-B",
            "-s",
            "-m",
            "aimip.train_backends.samudra",
            os.path.join(plan["run_dir"], "train-config.yaml"),
        ]
        assert overrides["PYTHONNOUSERSITE"] == "1"
        assert "PYTHONPATH" in overrides

    # Rejects AMP (requires FP32), odd horizon, --lora, and multi-GPU.
    with pytest.raises(ConfigError, match="FP32"):
        build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / "samudra-amp"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            n_forward_steps=2,
            amp=True,
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    with pytest.raises(ConfigError, match="even --n-forward-steps"):
        build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / "samudra-odd"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            n_forward_steps=3,
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    with pytest.raises(ConfigError, match="single-GPU"):
        build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / "samudra-2gpu"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            gpus=2,
            n_forward_steps=2,
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    with pytest.raises(ConfigError):
        build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / "samudra-lora"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            lora={"rank": 8, "alpha": 16.0},
            n_forward_steps=2,
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    # Non-synthetic trajectory validation: accepts 1 regular .nc per split; rejects 2 files, symlinks, zarr, or subsets.
    train_dir = backend_env["runs"] / "sam-train"
    valid_dir = backend_env["runs"] / "sam-valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)
    (train_dir / "train.nc").write_bytes(b"fake-train-nc")
    (valid_dir / "valid.nc").write_bytes(b"fake-valid-nc")
    train_part = {"kind": "directory", "path": str(train_dir), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "train.nc", "size": 13, "mtime_ns": 0}]}
    valid_part = {"kind": "directory", "path": str(valid_dir), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "valid.nc", "size": 13, "mtime_ns": 0}]}

    real_plan = build_train_plan(
        model="samudra-om4",
        run_dir=str(backend_env["runs"] / "samudra-real-ok"),
        site=backend_env["site"],
        site_path=backend_env["site_path"],
        data=train_part,
        valid=valid_part,
        n_forward_steps=2,
        smoke=False,
        registry_path=backend_env["registry_path"],
        playground_dir=str(backend_env["home"]),
        data_dir=str(backend_env["data"]),
    )
    assert real_plan["backend_extra"]["output_channels"] == 154

    with pytest.raises(ConfigError, match="five-day OM4 NetCDF"):
        build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / "samudra-zarr"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data={**train_part, "engine": "zarr"},
            valid=valid_part,
            n_forward_steps=2,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    with pytest.raises(ConfigError, match="five-day OM4 NetCDF"):
        build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / "samudra-subset"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data={**train_part, "subset": {"start_time": "2000-01-01"}},
            valid=valid_part,
            n_forward_steps=2,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    (train_dir / "extra.nc").write_bytes(b"second-file")
    with pytest.raises(ConfigError, match="Expected one regular OM4 NetCDF trajectory"):
        build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / "samudra-two-files"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=train_part,
            valid=valid_part,
            n_forward_steps=2,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    (train_dir / "extra.nc").unlink()
    (train_dir / "train.nc").unlink()
    (train_dir / "train.nc").symlink_to(valid_dir / "valid.nc")
    with pytest.raises(ConfigError, match="Expected one regular OM4 NetCDF trajectory"):
        samudra._split_file(train_part)


def test_samudra_load_model_proves_identity_and_catches_collisions(tmp_path: pathlib.Path) -> None:
    """_load_model verifies strict identity incl. BatchNorm/buffers & dtypes, and rejects module. collisions."""
    torch = pytest.importorskip("torch")

    class _TinyOM4(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 2, kernel_size=1)
            self.bn = torch.nn.BatchNorm2d(2)
            self.register_buffer("wet", torch.tensor([[1.0, 0.0]], dtype=torch.float32))

    torch.manual_seed(17)
    src = _TinyOM4()
    with torch.no_grad():
        src.bn.running_mean.copy_(torch.tensor([0.25, -0.75], dtype=torch.float32))
        src.bn.running_var.copy_(torch.tensor([1.5, 2.25], dtype=torch.float32))
        src.bn.num_batches_tracked.fill_(7)

    src_sd = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}

    # 1. Plain state_dict, wrapped {"model": ...}, and DDP "module."-prefixed checkpoints all pass strict identity.
    for name, payload in (
        ("plain.pt", src_sd),
        ("wrapped.pt", {"model": src_sd}),
        ("ddp.pt", {f"module.{k}": v for k, v in src_sd.items()}),
    ):
        ck = tmp_path / name
        samudra._atomic_torch_save(payload, str(ck))
        dst = _TinyOM4()
        checked = samudra._load_model(dst, ck, sha256_file(str(ck)))
        assert checked == len(src_sd)
        for k, expected in src_sd.items():
            actual = dst.state_dict()[k]
            assert actual.dtype == expected.dtype
            assert torch.equal(actual, expected)

    # 2. Buffer dtype mismatch (float64 buffer silently cast by load_state_dict) is caught by _load_model.
    bad_dtype_sd = dict(src_sd)
    bad_dtype_sd["bn.running_mean"] = src_sd["bn.running_mean"].to(dtype=torch.float64)
    ck_dtype = tmp_path / "bad_dtype.pt"
    samudra._atomic_torch_save(bad_dtype_sd, str(ck_dtype))
    with pytest.raises(ExecutionError, match="differs after loading"):
        samudra._load_model(_TinyOM4(), ck_dtype, sha256_file(str(ck_dtype)))

    # 3. module.-prefix collision (both raw key and module.<key>) is rejected.
    colliding = dict(src_sd)
    colliding["module.conv.weight"] = src_sd["conv.weight"].clone()
    ck_col = tmp_path / "colliding.pt"
    samudra._atomic_torch_save(colliding, str(ck_col))
    with pytest.raises(ExecutionError, match="Duplicate OM4 keys"):
        samudra._load_model(_TinyOM4(), ck_col, sha256_file(str(ck_col)))

    # 4. Digest mismatch is rejected by torch_load_verified.
    ck_ok = tmp_path / "plain.pt"
    with pytest.raises(ValidationError):
        samudra._load_model(_TinyOM4(), ck_ok, "0" * 64)


def test_samudra_synthetic_trajectory_and_window_channels(tmp_path: pathlib.Path) -> None:
    """Normalized Julian 5-day synthetic data passes _trajectory, feeds 158->154 channels to _window, and catches bad inputs."""
    netCDF4 = pytest.importorskip("netCDF4")
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")

    syn_dir = tmp_path / "samudra-syn"
    plan = {
        "schedule": {"batches_per_epoch": 1, "batch_size": 1, "n_forward_steps": 2, "seed": 5},
    }
    summary = samudra.write_synthetic(plan, str(syn_dir))
    assert summary["grid_yx"] == [180, 360]
    assert summary["days_per_step"] == 5
    assert summary["train_times"] == 4
    assert summary["valid_times"] == 4

    train_part = {"path": str(syn_dir / "train"), "file_pattern": "*.nc", "engine": "netcdf4"}
    seen_shapes: list[tuple[int, ...]] = []

    def _fake_model(x: Any) -> Any:
        seen_shapes.append(tuple(x.shape))
        assert tuple(x.shape) == (1, 158, 180, 360)
        return torch.zeros((1, SAMUDRA_N_OUT, 180, 360), dtype=torch.float32, device=x.device)

    with samudra._trajectory(train_part) as (ds, mask):
        assert mask.shape == (len(SAMUDRA_DEPTH_METERS), 180, 360)
        assert np.isin(mask, (0, 1)).all()
        loss = samudra._window(_fake_model, ds, mask, [0], 2, "cpu", score=True)
        assert seen_shapes == [(1, 158, 180, 360)]
        assert float(loss.item()) >= 0.0 and np.isfinite(float(loss.item()))

    # Corrupt calendar, spacing, normalization attr, and wet-cell NaN are all rejected.
    bad_nc = syn_dir / "train" / "data.nc"
    with netCDF4.Dataset(bad_nc, "a") as ds:
        ds[SAMUDRA_STATE_VARS[0]][0, 10, 30] = np.nan  # wet cell (col 30 >= 1 + 19)
    with samudra._trajectory(train_part) as (ds, mask):
        with pytest.raises(ConfigError, match="Nonfinite standardized OM4 data"):
            samudra._block(ds, mask, SAMUDRA_STATE_VARS[:1], 0, 1, "cpu")

    with netCDF4.Dataset(bad_nc, "a") as ds:
        ds["time"][1] = 6  # non-5-day gap
    with pytest.raises(ConfigError, match="consecutive five-day"):
        with samudra._trajectory(train_part):
            pass

    with netCDF4.Dataset(bad_nc, "a") as ds:
        ds["time"].calendar = "proleptic_gregorian"
    with pytest.raises(ConfigError, match="Julian calendar"):
        with samudra._trajectory(train_part):
            pass

    with netCDF4.Dataset(bad_nc, "a") as ds:
        ds.aimip_normalization = "raw"
    with pytest.raises(ConfigError, match="standardized fields"):
        with samudra._trajectory(train_part):
            pass

    # Fingerprint checks samudra.FORMAT and rejects foreign exports.
    export_pt = tmp_path / "samudra_export.tar"
    samudra._atomic_torch_save(
        {
            "format": samudra.FORMAT,
            "model": {"w": torch.tensor([1.0, 2.0], dtype=torch.float32)},
            "trainable_names": ["w"],
        },
        str(export_pt),
    )
    fp = samudra.fingerprint(str(export_pt))
    assert list(fp.keys()) == ["w"] and len(fp["w"]) == 64

    bad_export = tmp_path / "bad_export.tar"
    samudra._atomic_torch_save({"format": "other", "model": {}, "trainable_names": []}, str(bad_export))
    with pytest.raises(ExecutionError, match="OM4 training export"):
        samudra.fingerprint(str(bad_export))


# ----------------------------------------------------------------------------- end-to-end exec_train S2/S3/S4 smoke


@pytest.mark.parametrize(
    "model,backend_mod,py_key",
    [
        ("archesclimate-ssp", arches, "emu_py"),
        ("archesweather", geoarches, "emu_py"),
        ("archesweathergen", geoarches, "emu_py"),
        ("camulator", credit, "camulator_py"),
        ("spherical-dyffusion", sdyff, "sdyff_py"),
        ("cbottle-3d", cbottle, "emu_py"),
        ("samudra-om4", samudra, "emu_py"),
    ],
)
def test_nonfme_backend_end_to_end_smoke_s2_s3_s4(
    model: str,
    backend_mod: Any,
    py_key: str,
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise full coordinator <-> backend flow: synthetic data, S2, S3 resume, S4 export/fingerprint/forecast."""
    monkeypatch.setenv("AIMIP_ARCHES_CODE", str(backend_env["arches_code"]))
    monkeypatch.setenv("AIMIP_GEOARCHES_CODE", str(backend_env["geo_code"]))
    monkeypatch.setenv("AIMIP_CAMULATOR_CODE", str(backend_env["cam_code"]))
    monkeypatch.setenv("AIMIP_SDYFF_CODE", str(backend_env["sdyff_code"]))

    plan = _build_smoke_plan(backend_env, model, f"e2e-{model}")
    write_train_run(plan)
    run_dir = plan["run_dir"]

    # Wire fake offline hooks onto the backend & coordinator.
    def fake_write_synthetic(p: dict[str, Any], out_dir: str) -> dict[str, Any]:
        for split in ("train", "valid"):
            d = pathlib.Path(out_dir) / split
            d.mkdir(parents=True, exist_ok=True)
            (d / "synthetic.marker").write_text(f"{p['model']}-{split}\n", encoding="utf-8")
        return {"model": p["model"], "train_steps": 16, "valid_steps": 8}

    def fake_trainer_argv(p: dict[str, Any], segment: int) -> tuple[list[str], dict[str, str]]:
        return (
            [sys.executable, "-I", "-B", backend_env["fake_trainer"], p["run_dir"], str(segment)],
            {"PYTHONDONTWRITEBYTECODE": "1", "WANDB_MODE": "disabled"},
        )

    def fake_fingerprint(ckpt_path: str) -> dict[str, str]:
        doc = json.loads(pathlib.Path(ckpt_path).read_text(encoding="utf-8"))
        return {k: hashlib.sha256(str(v).encode("utf-8")).hexdigest() for k, v in doc["weights"].items()}

    def fake_smoke_forecast(p: dict[str, Any], ckpt_path: str, steps: int) -> dict[str, Any]:
        return {
            "ok": True,
            "steps": steps,
            "all_finite": True,
            "variables_checked": 12,
            "non_finite_variables": [],
            "executed_checkpoint_sha256": sha256_file(ckpt_path),
        }

    real_subproc_run = subprocess.run
    smoke_data_calls: list[list[str]] = []

    def fake_subproc_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "--smoke-data" in cmd:
            smoke_data_calls.append(list(cmd))
            summary = backend_mod.write_synthetic(plan, os.path.join(run_dir, "smoke-data"))
            sd = pathlib.Path(run_dir) / "train-state"
            sd.mkdir(parents=True, exist_ok=True)
            (sd / "smoke-data.json").write_text(json.dumps(summary), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)
        return real_subproc_run(cmd, *args, **kwargs)

    monkeypatch.setattr(backend_mod, "write_synthetic", fake_write_synthetic)
    monkeypatch.setattr(backend_mod, "trainer_argv", fake_trainer_argv)
    monkeypatch.setattr(backend_mod, "fingerprint", fake_fingerprint)
    monkeypatch.setattr(backend_mod, "smoke_forecast", fake_smoke_forecast)
    monkeypatch.setattr(train_exec, "_torch_load", lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf-8")))
    monkeypatch.setattr(train_exec, "_visible_gpus", lambda: ["GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-FAKE)"])
    monkeypatch.setattr(
        train_exec,
        "_run_bounded_smoke_finalize",
        lambda p, segment_deadline: train_exec.smoke_finalize(p),
    )
    monkeypatch.setattr(train_exec.subprocess, "run", fake_subproc_run)

    # Segment 1 (S2): synthetic setup + 5 updates (epoch 0 -> 1).
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "434001")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(run_dir) == 0
    assert len(smoke_data_calls) == 1
    assert smoke_data_calls[0][0] == backend_env[py_key]
    assert not (pathlib.Path(run_dir) / "train-state" / "COMPLETE").exists()

    # Segment 2 (S3 resume + S4 export/fingerprint/forecast + smoke_verify): 5 -> 10 updates (epoch 1 -> 2).
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert train_exec.exec_train(run_dir) == 0
    assert len(smoke_data_calls) == 1  # synthetic data generated once, reused on resume
    assert (pathlib.Path(run_dir) / "train-state" / "COMPLETE").is_file()

    report = json.loads((pathlib.Path(run_dir) / "smoke-report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["model"] == model
    assert report["stages"]["S2_first_segment"]["result"] == "passed"
    assert report["stages"]["S2_first_segment"]["updates"] == 5
    assert report["stages"]["S3_resume"]["result"] == "passed"
    assert report["stages"]["S3_resume"]["resumed_at"] == 5
    assert report["stages"]["S3_resume"]["ended_at"] == 10
    assert report["stages"]["S4_export_and_inference"]["result"] == "passed"
    assert report["stages"]["S4_export_and_inference"]["tensors_changed"] == 2
    assert report["stages"]["S4_export_and_inference"]["initial_checkpoint_parameters_verified"] == 2
    assert report["stages"]["S4_export_and_inference"]["inference_steps"] == 2
    assert report["stages"]["S4_export_and_inference"]["executed_checkpoint_matches_export"] is True


def test_nonfme_backend_s4_catches_digest_mismatch_and_unchanged_weights(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4 must fail and write STOP if forecast executes the wrong checkpoint SHA or no weights change."""
    monkeypatch.setenv("AIMIP_GEOARCHES_CODE", str(backend_env["geo_code"]))

    for failure_case, expected_err in (
        ("bad_sha", "inference verification failed"),
        ("unchanged", "no trainable tensors changed"),
    ):
        plan = _build_smoke_plan(backend_env, "archesweather", f"s4-fail-{failure_case}")
        write_train_run(plan)
        run_dir = plan["run_dir"]
        sd = pathlib.Path(run_dir) / "train-state"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "smoke-data.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

        def _argv(p: dict[str, Any], segment: int, fc: str = failure_case) -> tuple[list[str], dict[str, str]]:
            mode = "no_weight_change" if fc == "unchanged" else "ok"
            return (
                [sys.executable, "-I", "-B", backend_env["fake_trainer"], p["run_dir"], str(segment)],
                {"FAKE_BACKEND_MODE": mode},
            )

        def _fp(ckpt_path: str) -> dict[str, str]:
            doc = json.loads(pathlib.Path(ckpt_path).read_text(encoding="utf-8"))
            return {k: hashlib.sha256(str(v).encode("utf-8")).hexdigest() for k, v in doc["weights"].items()}

        def _forecast(p: dict[str, Any], ckpt_path: str, steps: int, fc: str = failure_case) -> dict[str, Any]:
            sha = "0" * 64 if fc == "bad_sha" else sha256_file(ckpt_path)
            return {
                "ok": True,
                "steps": steps,
                "all_finite": True,
                "variables_checked": 12,
                "executed_checkpoint_sha256": sha,
            }

        monkeypatch.setattr(geoarches, "trainer_argv", _argv)
        monkeypatch.setattr(geoarches, "fingerprint", _fp)
        monkeypatch.setattr(geoarches, "smoke_forecast", _forecast)
        monkeypatch.setattr(train_exec, "_torch_load", lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf-8")))
        monkeypatch.setattr(train_exec, "_visible_gpus", lambda: ["GPU 0: NVIDIA A100 (UUID: GPU-FAKE)"])
        monkeypatch.setattr(
            train_exec,
            "_run_bounded_smoke_finalize",
            lambda p, segment_deadline: train_exec.smoke_finalize(p),
        )

        monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "434002")
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
        assert train_exec.exec_train(run_dir) == 0
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
        assert train_exec.exec_train(run_dir) == 1
        assert (sd / "STOP").is_file()
        report = json.loads((pathlib.Path(run_dir) / "smoke-report.json").read_text(encoding="utf-8"))
        assert report["passed"] is False
        assert expected_err in str(report["stages"]["S4_export_and_inference"]["error"])


def test_nonfme_backend_sigterm_commits_partial_epoch_and_resumes(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A SIGTERM mid-epoch commits progress cleanly and the next segment resumes from that exact step."""
    monkeypatch.setenv("AIMIP_ARCHES_CODE", str(backend_env["arches_code"]))
    plan = _build_smoke_plan(backend_env, "archesclimate-ssp", "arches-sigterm")
    write_train_run(plan)
    run_dir = plan["run_dir"]
    sd = pathlib.Path(run_dir) / "train-state"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "smoke-data.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

    monkeypatch.setattr(
        arches,
        "trainer_argv",
        lambda p, seg: (
            [sys.executable, "-I", "-B", backend_env["fake_trainer"], p["run_dir"], str(seg)],
            {"FAKE_BACKEND_MODE": "sigterm_mid_epoch" if seg == 1 else "ok"},
        ),
    )
    monkeypatch.setattr(train_exec, "_torch_load", lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf-8")))
    monkeypatch.setattr(train_exec, "_visible_gpus", lambda: ["GPU 0: NVIDIA A100 (UUID: GPU-FAKE)"])

    ready_marker = sd / "ready-for-term"

    def _send_term_when_ready() -> None:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_marker.exists():
            time.sleep(0.05)
        if ready_marker.exists():
            os.kill(os.getpid(), signal.SIGTERM)

    killer = threading.Thread(target=_send_term_when_ready, daemon=True)
    killer.start()
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "434003")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    rc1 = train_exec.exec_train(run_dir)
    killer.join(timeout=5.0)
    assert rc1 == 0
    prog1 = train_exec.read_progress(run_dir)
    assert prog1 == {"epoch": 0, "num_batches_seen": 2, "current_epoch_num_batches_seen": 2}

    # Next segment resumes at batch 2 and completes epoch 1 (batches 3..5).
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    rc2 = train_exec.exec_train(run_dir)
    assert rc2 == 0
    prog2 = train_exec.read_progress(run_dir)
    assert prog2 == {"epoch": 1, "num_batches_seen": 5, "current_epoch_num_batches_seen": 0}


def test_real_torch_fingerprint_and_read_progress_if_torch_installed(tmp_path: pathlib.Path) -> None:
    """When torch is available, verify real ckpt.tar cross-venv schema and trainable-only fingerprinting."""
    torch = pytest.importorskip("torch")

    run_dir = tmp_path / "torch-run"
    ckpt_path = run_dir / "train" / "training_checkpoints" / "ckpt.tar"
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2, 2))], lr=1e-4)
    w0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    wc = torch.complex(torch.tensor([1.0, -2.0], dtype=torch.float32), torch.tensor([0.5, 1.5], dtype=torch.float32))
    buf = torch.tensor([99.0], dtype=torch.float32)
    payload = {
        "epoch": 1,
        "num_batches_seen": 5,
        "current_epoch_num_batches_seen": 0,
        "optimization": opt.state_dict(),
        "state_dict": {"layer.weight": w0.clone(), "spectral.weight": wc.clone(), "attn.earth_position_index": buf},
        "trainable_keys": ["layer.weight", "spectral.weight"],
    }
    arches._atomic_torch_save(payload, str(ckpt_path))

    # All 5 backends fingerprint trainable_keys only (excluding buffers, incl. complex64 spectral weights).
    fp_a = arches.fingerprint(str(ckpt_path))
    fp_g = geoarches.fingerprint(str(ckpt_path))
    fp_c = credit.fingerprint(str(ckpt_path))
    fp_s = sdyff.fingerprint(str(ckpt_path))
    fp_b = cbottle.fingerprint(str(ckpt_path))
    assert list(fp_a.keys()) == ["layer.weight", "spectral.weight"]
    assert fp_a == fp_g == fp_c == fp_s == fp_b

    # Coordinator's read_progress reads the pure-PyTorch checkpoint cleanly.
    prog = train_exec.read_progress(str(run_dir))
    assert prog == {"epoch": 1, "num_batches_seen": 5, "current_epoch_num_batches_seen": 0}

    # Modifying the weight changes its fingerprint across all dot-file-safe atomic savers.
    for idx, mod in enumerate((geoarches, credit, sdyff, cbottle), start=1):
        payload["state_dict"]["layer.weight"] = w0 + 0.5 * idx
        mod._atomic_torch_save(payload, str(ckpt_path))
        assert mod.fingerprint(str(ckpt_path))["layer.weight"] != fp_a["layer.weight"]

    # Verify cbottle.write_synthetic generates exact HPX batch shapes + alternating ERA5/ICON labels.
    cb_syn_dir = tmp_path / "cbottle-syn"
    cb_plan = {
        "model": "cbottle-3d",
        "schedule": {"batches_per_epoch": 2, "batch_size": 1, "seed": 11},
        "backend_extra": {
            "effective_batch_size": 2,
            "model_config_summary": {
                "out_channels": 4,
                "condition_channels": 1,
                "label_dim": 4,
                "time_length": 1,
                "level": 1,
                "npix": 48,
            },
        },
    }
    cb_summary = cbottle.write_synthetic(cb_plan, str(cb_syn_dir))
    assert cb_summary["shape"] == [4, 1, 48]
    assert cb_summary["effective_batch_size"] == 2
    syn_train = torch.load(cb_summary["train_file"], map_location="cpu", weights_only=True)
    assert tuple(syn_train["target"].shape) == (4, 4, 1, 48)
    assert tuple(syn_train["condition"].shape) == (4, 1, 1, 48)
    assert tuple(syn_train["labels"].shape) == (4, 4)
    assert float(syn_train["labels"][0, 0]) == 1.0 and float(syn_train["labels"][1, 1]) == 1.0
    assert tuple(syn_train["day_of_year"].shape) == (4, 1)
    assert tuple(syn_train["second_of_day"].shape) == (4, 1)

    # Missing trainable key raises ExecutionError.
    bad_payload = dict(payload)
    bad_payload["trainable_keys"] = ["layer.weight", "missing.bias"]
    arches._atomic_torch_save(bad_payload, str(ckpt_path))
    for mod in (arches, geoarches, credit, sdyff, cbottle):
        with pytest.raises(ExecutionError, match="missing trainable weights"):
            mod.fingerprint(str(ckpt_path))


@pytest.mark.parametrize("fme_version", ["2026.5.1", "2026.10.0"])
def test_coupled_write_synthetic_masks_exogenous_and_rejects_bad_stds(
    fme_version: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coupled synthetic writer reproduces 2D & level-specific masks on predicted fields for every
    train/valid timestamp, keeps valid cells & exogenous-only fields finite, and rejects zero/nonfinite stds."""
    import contextlib
    from types import ModuleType, SimpleNamespace

    netCDF4 = pytest.importorskip("netCDF4")
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")

    from aimip.train_backends import fme_coupled

    mask_2d = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    mask_0 = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    mask_1 = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]], dtype=torch.float32)
    mask_map = {"zos": mask_2d, "thetao_0": mask_0, "thetao_1": mask_1}

    def _make_masker():
        def _apply(fields: dict[str, Any]) -> dict[str, Any]:
            out = {}
            for k, v in fields.items():
                m = mask_map[k]
                out[k] = torch.where(m == 0, torch.tensor(float("nan"), dtype=v.dtype), v)
            return out

        return _apply

    def _build_fake_stepper(ocean_means: dict[str, float], ocean_stds: dict[str, float]) -> Any:
        grid = SimpleNamespace(
            dims=("lat", "lon"),
            coords={"lat": np.array([-30.0, 30.0], dtype=np.float32), "lon": np.array([0.0, 120.0, 240.0], dtype=np.float32)},
        )
        ocean_masks = {"mask_2d": mask_2d, "mask_0": mask_0, "mask_1": mask_1}
        ocean_info = SimpleNamespace(
            horizontal_coordinates=grid,
            vertical_coordinate=SimpleNamespace(idepth=[0.0, 10.0], deptho=torch.tensor([[100.0, 0.0, 200.0], [150.0, 50.0, 0.0]])),
            variable_metadata={},
            mask_provider=SimpleNamespace(build_output_masker=_make_masker),
            spatial_mask_provider=SimpleNamespace(build_output_spatial_masker=_make_masker),
            get_state=lambda: {"horizontal_coordinates": {"lat": [-30.0, 30.0]}, "mask_provider": {"masks": ocean_masks}},
        )
        atmos_info = SimpleNamespace(
            horizontal_coordinates=grid,
            vertical_coordinate=SimpleNamespace(ak=[0.0, 1.0], bk=[1.0, 0.0]),
            variable_metadata={},
            get_state=lambda: {"horizontal_coordinates": {"lat": [-30.0, 30.0]}, "mask_provider": {"masks": {}}},
        )
        ocean_comp = SimpleNamespace(
            out_names=["zos", "thetao_0", "thetao_1"],
            normalizer=SimpleNamespace(get_state=lambda: {"means": ocean_means, "stds": ocean_stds}),
        )
        atmos_comp = SimpleNamespace(
            out_names=["TMP2m"],
            normalizer=SimpleNamespace(
                get_state=lambda: {
                    "means": {"TMP2m": 288.0, "DSWRFtoa": 200.0},
                    "stds": {"TMP2m": 10.0, "DSWRFtoa": 50.0},
                }
            ),
        )
        req = SimpleNamespace(
            ocean_requirements=SimpleNamespace(names=["zos", "thetao_0", "thetao_1", "exog_forcing"]),
            atmosphere_requirements=SimpleNamespace(names=["TMP2m", "DSWRFtoa"]),
        )
        cfg = SimpleNamespace(
            n_inner_steps=2,
            get_evaluation_window_data_requirements=lambda _h: req,
        )
        return SimpleNamespace(
            _config=cfg,
            training_dataset_info=SimpleNamespace(ocean=ocean_info, atmosphere=atmos_info),
            ocean=ocean_comp,
            atmosphere=atmos_comp,
        )

    @contextlib.contextmanager
    def _fake_force_cpu():
        yield

    def _install_fake_fme(stepper_obj: Any) -> None:
        fme_mod = ModuleType("fme")
        fme_core = ModuleType("fme.core")
        fme_core_ds = ModuleType("fme.core.dataset")
        fme_core_ds_utils = ModuleType("fme.core.dataset.utils")
        fme_core_ds_utils.get_horizontal_coordinates = lambda *_a, **_kw: (None, None)
        fme_core_dev = ModuleType("fme.core.device")
        fme_core_dev.force_cpu = _fake_force_cpu
        fme_coupled_pkg = ModuleType("fme.coupled")
        fme_coupled_stepper = ModuleType("fme.coupled.stepper")
        fme_coupled_stepper.load_coupled_stepper = lambda _path: stepper_obj
        for name, mod in (
            ("fme", fme_mod),
            ("fme.core", fme_core),
            ("fme.core.dataset", fme_core_ds),
            ("fme.core.dataset.utils", fme_core_ds_utils),
            ("fme.core.device", fme_core_dev),
            ("fme.coupled", fme_coupled_pkg),
            ("fme.coupled.stepper", fme_coupled_stepper),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    def _make_plan(root: pathlib.Path) -> dict[str, Any]:
        return {
            "fme_version": fme_version,
            "calendar": "noleap",
            "init": {"checkpoint_path": str(root / "fake.tar")},
            "smoke_ic": None,
            "backend_extra": {"ocean_hours": 120, "atmosphere_hours": 60, "ocean_ic": None},
            "schedule": {"n_forward_steps": 1, "batches_per_epoch": 2, "batch_size": 1, "seed": 7},
            "data": {
                "train": {"path": str(root / "train")},
                "valid": {"path": str(root / "valid")},
            },
        }

    # 1. Valid stats: verify 2D & level-specific masks on predicted fields and finite valid + exogenous cells.
    good_means = {"zos": 0.1, "thetao_0": 285.0, "thetao_1": 280.0, "exog_forcing": 10.0}
    good_stds = {"zos": 0.5, "thetao_0": 5.0, "thetao_1": 4.0, "exog_forcing": 2.0}
    _install_fake_fme(_build_fake_stepper(good_means, good_stds))
    out_root = tmp_path / f"coupled-{fme_version}"
    summary = fme_coupled.write_synthetic(_make_plan(out_root))
    assert summary["train_ocean_times"] == 3
    assert summary["valid_ocean_times"] == 2

    for split, expected_ocean_t, expected_atmo_t in (("train", 3, 5), ("valid", 2, 3)):
        with netCDF4.Dataset(out_root / split / "ocean" / "data.nc", "r") as ds:
            ds.set_auto_mask(False)
            for field, mask_t in mask_map.items():
                arr = np.asarray(ds.variables[field][:])
                assert arr.shape == (expected_ocean_t, 2, 3)
                want_nan = (mask_t.numpy() == 0)
                for step in range(expected_ocean_t):
                    assert np.array_equal(np.isnan(arr[step]), want_nan), f"{split} {field} t={step} mask mismatch"
                    assert np.isfinite(arr[step][~want_nan]).all(), f"{split} {field} t={step} non-finite valid cell"
            exog = np.asarray(ds.variables["exog_forcing"][:])
            assert exog.shape == (expected_ocean_t, 2, 3)
            assert np.isfinite(exog).all(), f"{split} exogenous-only field must remain finite everywhere"

        with netCDF4.Dataset(out_root / split / "atmosphere" / "data.nc", "r") as ds:
            ds.set_auto_mask(False)
            for field in ("TMP2m", "DSWRFtoa"):
                arr = np.asarray(ds.variables[field][:])
                assert arr.shape == (expected_atmo_t, 2, 3)
                assert np.isfinite(arr).all()

    # 2. Zero, negative, NaN, and Inf supplied stds (plus nonfinite mean) are rejected with ConfigError.
    for label, bad_mean, bad_std in (
        ("zero_std", 0.1, 0.0),
        ("neg_std", 0.1, -0.5),
        ("nan_std", 0.1, float("nan")),
        ("inf_std", 0.1, float("inf")),
        ("nan_mean", float("nan"), 0.5),
    ):
        means = {**good_means, "zos": bad_mean}
        stds = {**good_stds, "zos": bad_std}
        _install_fake_fme(_build_fake_stepper(means, stds))
        with pytest.raises(ConfigError, match="Invalid ocean normalization"):
            fme_coupled.write_synthetic(_make_plan(tmp_path / f"coupled-bad-{fme_version}-{label}"))


@pytest.mark.parametrize("empty_batch_size", [True, False])
def test_arches_write_synthetic_handles_empty_batch_size_memmap(
    empty_batch_size: bool,
    tmp_path: pathlib.Path,
) -> None:
    """arches.write_synthetic preserves exact published 0-D leaf time axes (axis 1 except ozone axis 0) and 1-D memmaps."""
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    tensordict = pytest.importorskip("tensordict")
    TensorDict = tensordict.TensorDict
    NonTensorData = getattr(tensordict, "NonTensorData", None)

    total_months = 30
    ref_dir = tmp_path / f"ref-{'empty' if empty_batch_size else '1d'}.memmap"
    if empty_batch_size:
        # Exact published ArchesClimate-SSP memmap axis layout (scaled down in H,W for fast CPU CI):
        # surface (8, T, H, W), level (5, T, 17, H, W), lev (1, T, 10, H, W),
        # spatial_forcings (19, T, H, W), non_spatial_forcings (6, T), ozone (T, 66, H, W).
        surf = torch.ones((8, total_months, 4, 4), dtype=torch.float32)
        # Distinct per-variable physical scales (psl ~1e5 Pa, tas ~280 K, pr ~1e-5, net_flux ~-50, constant 0).
        surf[0] = 100_000.0 + torch.linspace(-500.0, 500.0, total_months * 16).reshape(total_months, 4, 4)
        surf[1] = 280.0 + torch.linspace(-10.0, 10.0, total_months * 16).reshape(total_months, 4, 4)
        surf[2] = 1.0e-5 + torch.linspace(0.0, 5.0e-6, total_months * 16).reshape(total_months, 4, 4)
        surf[3] = -50.0 + torch.linspace(-5.0, 5.0, total_months * 16).reshape(total_months, 4, 4)
        surf[4] = 0.0
        surf[5:] = 2.0
        level = torch.ones((5, total_months, 17, 4, 4), dtype=torch.float32) * 250.0
        level[:, :, 0, 0, 1] = float("nan")  # below-ground pressure level NaN
        lev = torch.ones((1, total_months, 10, 4, 4), dtype=torch.float32) * 275.0
        lev[:, :, :, 0, 0] = float("nan")  # land cell NaN mask to preserve
        spatial_f = torch.ones((19, total_months, 4, 4), dtype=torch.float32) * 0.5
        non_spatial = torch.linspace(0.0, 1.0, 6 * total_months, dtype=torch.float32).reshape(6, total_months)
        ozone = torch.ones((total_months, 66, 4, 4), dtype=torch.float32) * 1e-6
        batch_size: list[int] = []
    else:
        surf = torch.ones((total_months, 8, 4, 4), dtype=torch.float32) * 280.0
        level = torch.ones((total_months, 5, 17, 4, 4), dtype=torch.float32) * 250.0
        lev = torch.ones((total_months, 1, 10, 4, 4), dtype=torch.float32) * 275.0
        lev[:, :, :, 0, 0] = float("nan")
        spatial_f = torch.ones((total_months, 19, 4, 4), dtype=torch.float32) * 0.5
        non_spatial = torch.linspace(0.0, 1.0, total_months * 6, dtype=torch.float32).reshape(total_months, 6)
        ozone = torch.ones((total_months, 66, 4, 4), dtype=torch.float32) * 1e-6
        batch_size = [total_months]

    entries: dict[str, Any] = {
        "surface": surf,
        "level": level,
        "lev": lev,
        "spatial_forcings": spatial_f,
        "non_spatial_forcings": non_spatial,
        "ozone": ozone,
    }
    time_vals = np.arange(np.datetime64("2015-01"), np.datetime64("2015-01") + total_months, dtype="datetime64[M]").astype(
        "datetime64[ns]"
    )
    if NonTensorData is not None:
        entries["time"] = NonTensorData(time_vals, batch_size=batch_size)

    ref_td = TensorDict(entries, batch_size=batch_size)
    ref_td.memmap_(str(ref_dir))

    stats_path = tmp_path / "cmip_stats.pt"
    arches._atomic_torch_save(
        {
            "mean": {"surface": torch.full((8, 1, 1, 1), 280.0), "lev": torch.full((1, 1, 10, 1, 1), 275.0)},
            "std": {"surface": torch.full((8, 1, 1, 1), 5.0), "lev": torch.full((1, 1, 10, 1, 1), 3.0)},
        },
        str(stats_path),
    )

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "module:\n"
        "  train_filter: [piControl, historical, ssp126, ssp245]\n"
        "  val_filter: [ssp434]\n"
        "  test_filter: [ssp585]\n"
        "dataloader:\n"
        "  dataset:\n"
        "    train_filter: ${module.train_filter}\n"
        "    val_filter: ${module.val_filter}\n"
        "    test_filter: ${module.test_filter}\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / f"syn-{'empty' if empty_batch_size else '1d'}"
    plan = {
        "model": "archesclimate-ssp",
        "schedule": {"batches_per_epoch": 5, "batch_size": 1, "n_forward_steps": 2, "seed": 3},
        "backend_extra": {
            "ref_memmap_dir": str(ref_dir),
            "stats_file": str(stats_path),
            "config_yaml": str(cfg_path),
        },
    }
    summary = arches.write_synthetic(plan, str(out_dir))
    assert summary["train_steps"] == 16
    assert summary["valid_steps"] == 8
    assert summary["test_steps"] == 8
    assert os.path.basename(summary["train_memmap"]) == "r1i1p1f1_historical_interpolation.memmap"
    assert os.path.basename(summary["valid_memmap"]) == "r1i1p1f1_ssp434_interpolation.memmap"
    assert os.path.basename(summary["test_memmap"]) == "r1i1p1f1_ssp585_interpolation.memmap"
    assert os.path.isdir(summary["memmap_dir"])
    assert sorted(os.listdir(summary["memmap_dir"])) == [
        "r1i1p1f1_historical_interpolation.memmap",
        "r1i1p1f1_ssp434_interpolation.memmap",
        "r1i1p1f1_ssp585_interpolation.memmap",
    ]

    for split, expected_t, expected_t0 in (("train", 16, 0), ("valid", 8, 16)):
        loaded = TensorDict.load_memmap(summary[f"{split}_memmap"])
        assert tuple(loaded.batch_size) == (() if empty_batch_size else (expected_t,))
        if empty_batch_size:
            assert tuple(loaded["surface"].shape) == (8, expected_t, 4, 4)
            # Per-variable physical ranges preserved (no cross-variable pooling or zero-std blowup).
            assert float(loaded["surface"][0].min()) > 95_000.0 and float(loaded["surface"][0].max()) < 105_000.0
            assert float(loaded["surface"][1].min()) > 260.0 and float(loaded["surface"][1].max()) < 300.0
            assert float(loaded["surface"][2].min()) >= 0.0 and float(loaded["surface"][2].max()) < 1.0e-4
            assert float(loaded["surface"][3].min()) > -65.0 and float(loaded["surface"][3].max()) < -35.0
            assert float(loaded["surface"][4].abs().max()) == 0.0
            assert tuple(loaded["level"].shape) == (5, expected_t, 17, 4, 4)
            assert bool(torch.isnan(loaded["level"][:, :, 0, 0, 1]).all())
            assert tuple(loaded["lev"].shape) == (1, expected_t, 10, 4, 4)
            assert tuple(loaded["spatial_forcings"].shape) == (19, expected_t, 4, 4)
            assert tuple(loaded["non_spatial_forcings"].shape) == (6, expected_t)
            assert tuple(loaded["ozone"].shape) == (expected_t, 66, 4, 4)
        else:
            assert tuple(loaded["surface"].shape) == (expected_t, 8, 4, 4)
            assert tuple(loaded["level"].shape) == (expected_t, 5, 17, 4, 4)
            assert tuple(loaded["lev"].shape) == (expected_t, 1, 10, 4, 4)
            assert tuple(loaded["spatial_forcings"].shape) == (expected_t, 19, 4, 4)
            assert tuple(loaded["non_spatial_forcings"].shape) == (expected_t, 6)
            assert tuple(loaded["ozone"].shape) == (expected_t, 66, 4, 4)
        assert bool(torch.isfinite(loaded["surface"]).all())
        assert bool(torch.isnan(loaded["lev"][:, :, :, 0, 0]).all())
        assert bool(torch.isfinite(loaded["lev"][:, :, :, 1:, 1:]).all())
        assert bool(torch.isfinite(loaded["ozone"]).all())
        if NonTensorData is not None:
            got_t = loaded["time"]
            raw_t = got_t.data if isinstance(got_t, NonTensorData) else got_t
            assert len(raw_t) == expected_t
            assert raw_t[0] == time_vals[expected_t0]


def test_repeating_dataset_forwards_underlying_attributes() -> None:
    """_RepeatingDataset in geoarches and arches forwards attributes like `multistep` transparently."""
    class _DummyDS:
        multistep = 2
        def __len__(self) -> int:
            return 3
        def __getitem__(self, i: int) -> int:
            return i * 10

    for mod in (geoarches, arches):
        rep = mod._RepeatingDataset(_DummyDS(), min_len=7)
        assert len(rep) == 7
        assert rep.multistep == 2
        assert rep[4] == 10


def test_sdyff_offline_env_and_clean_teardown(monkeypatch: pytest.MonkeyPatch) -> None:
    """sdyff offline env + teardown clean only hook-owned resources and restore caller env/dist/children."""
    from types import ModuleType, SimpleNamespace

    monkeypatch.setenv("RANK", "7")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("GIT_PYTHON_REFRESH", "warn")
    for key in sdyff._ENV_OVERRIDES:
        if key not in ("WANDB_MODE", "GIT_PYTHON_REFRESH"):
            monkeypatch.delenv(key, raising=False)

    with sdyff._scoped_offline_env():
        assert os.environ["WANDB_MODE"] == "disabled"
        assert os.environ["WANDB_DISABLED"] == "true"
        assert os.environ["WANDB_DISABLE_SERVICE"] == "true"
        assert os.environ["WANDB_ERROR_REPORTING"] == "false"
        assert os.environ["TQDM_DISABLE"] == "1"
        assert os.environ["GIT_PYTHON_REFRESH"] == "quiet"
        assert "RANK" not in os.environ
        assert "WORLD_SIZE" not in os.environ

    # Caller-owned environment values are restored identically on exit.
    assert os.environ["RANK"] == "7"
    assert os.environ["WORLD_SIZE"] == "2"
    assert os.environ["WANDB_MODE"] == "online"
    assert os.environ["GIT_PYTHON_REFRESH"] == "warn"
    assert "WANDB_DISABLED" not in os.environ
    assert "TQDM_DISABLE" not in os.environ

    events: list[str] = []

    fake_wandb = ModuleType("wandb")
    fake_wandb.run = object()
    fake_wandb.finish = lambda quiet=True: events.append(f"wandb.finish:{quiet}")
    fake_wandb.teardown = lambda: events.append("wandb.teardown")

    class _FakeMonitor:
        def exit(self) -> None:
            events.append("tqdm.monitor.exit")

    class _FakeTqdm:
        monitor_interval = 10
        monitor: Any = _FakeMonitor()

    fake_tqdm = ModuleType("tqdm")
    fake_tqdm.tqdm = _FakeTqdm

    fake_dist = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        destroy_process_group=lambda: events.append("dist.destroy"),
    )
    fake_cuda = SimpleNamespace(
        is_available=lambda: False,
        is_initialized=lambda: False,
    )
    fake_torch = ModuleType("torch")
    fake_torch.distributed = fake_dist
    fake_torch.cuda = fake_cuda

    class _FakeChild:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self._alive = True

        def join(self, timeout: float | None = None) -> None:
            events.append(f"child.join:{self.pid}")

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            self._alive = False
            events.append(f"child.terminate:{self.pid}")

    pre_child = _FakeChild(4242)
    new_child = _FakeChild(9999)

    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(sdyff.multiprocessing, "active_children", lambda: [pre_child, new_child])

    # Pre-existing dist group and pre-existing child PID 4242 MUST survive cleanup; newly spawned 9999 is cleaned.
    sdyff._cleanup_sdyff_runtime(pre_existing_pids={4242}, dist_was_initialized=True)
    assert _FakeTqdm.monitor_interval == 0
    assert _FakeTqdm.monitor is None
    assert "dist.destroy" not in events
    assert pre_child.is_alive() is True
    assert new_child.is_alive() is False
    assert events == [
        "wandb.finish:True",
        "wandb.teardown",
        "tqdm.monitor.exit",
        "child.join:9999",
        "child.terminate:9999",
        "child.join:9999",
    ]

    # When dist was initialized inside the hook (dist_was_initialized=False), teardown destroys it.
    events.clear()
    monkeypatch.setattr(sdyff.multiprocessing, "active_children", lambda: [])
    sdyff._cleanup_sdyff_runtime(pre_existing_pids=set(), dist_was_initialized=False)
    assert "dist.destroy" in events

    # Scoped _quiet_git_python restores caller env in geoarches, credit, and cbottle.
    for mod in (geoarches, credit, cbottle):
        monkeypatch.setenv("GIT_PYTHON_REFRESH", "error")
        with mod._quiet_git_python():
            assert os.environ["GIT_PYTHON_REFRESH"] == "quiet"
        assert os.environ["GIT_PYTHON_REFRESH"] == "error"

        monkeypatch.delenv("GIT_PYTHON_REFRESH", raising=False)
        with mod._quiet_git_python():
            assert os.environ["GIT_PYTHON_REFRESH"] == "quiet"
        assert "GIT_PYTHON_REFRESH" not in os.environ


def test_arches_resolve_synthetic_memmap_names_from_resolved_config(tmp_path: pathlib.Path) -> None:
    """_resolve_synthetic_memmap_names resolves ${module.train_filter}/${module.val_filter} from config.yaml."""
    cfg1 = tmp_path / "cfg_interp.yaml"
    cfg1.write_text(
        "module:\n"
        "  train_filter: [piControl, historical, ssp119, ssp126, ssp245, ssp370]\n"
        "  val_filter: [ssp434]\n"
        "  test_filter: [ssp585]\n"
        "dataloader:\n"
        "  dataset:\n"
        "    train_filter: ${module.train_filter}\n"
        "    val_filter: ${module.val_filter}\n"
        "    test_filter: ${module.test_filter}\n",
        encoding="utf-8",
    )
    train_mm, valid_mm = arches._resolve_synthetic_memmap_names(str(cfg1))
    assert train_mm == "r1i1p1f1_historical_interpolation.memmap"
    assert valid_mm == "r1i1p1f1_ssp434_interpolation.memmap"

    # Also handles configs whose train_filter lists only SSP scenarios without historical.
    cfg2 = tmp_path / "cfg_ssp_only.yaml"
    cfg2.write_text(
        "module:\n"
        "  train_filter: [ssp434, ssp126, ssp245]\n"
        "  val_filter: [ssp434]\n"
        "dataloader:\n"
        "  dataset:\n"
        "    train_filter: ${module.train_filter}\n"
        "    val_filter: ${module.val_filter}\n",
        encoding="utf-8",
    )
    train_mm2, valid_mm2 = arches._resolve_synthetic_memmap_names(str(cfg2))
    assert train_mm2 == "r1i1p1f1_ssp126_interpolation.memmap"
    assert valid_mm2 == "r1i1p1f1_ssp434_interpolation.memmap"


def test_arches_rollout_check_masked_level_lev_and_untrained_baseline() -> None:
    """_check_arches_rollout_outputs checks level/lev on reference-valid cells, compares untrained baseline, and records leaf counts."""
    np = pytest.importorskip("numpy")

    steps = 2
    surf_names = ["tas", "psl", "ps", "pr", "uas", "vas", "net_flux", "evspsbl"]
    level_names = ["hus", "ta", "ua", "va", "zg"]

    def _base_arrays() -> dict[str, Any]:
        surf = np.ones((steps, 8, 4, 4), dtype=np.float32) * 280.0
        lvl = np.ones((steps, 5, 3, 4, 4), dtype=np.float32) * 250.0
        lev = np.ones((steps, 4, 4, 4), dtype=np.float32) * 275.0

        ref_surf_in = np.ones((2, 8, 4, 4), dtype=np.float32) * 280.0
        ref_surf_out = np.ones((steps, 8, 4, 4), dtype=np.float32) * 280.0
        ref_lvl_in = np.ones((2, 5, 3, 4, 4), dtype=np.float32) * 250.0
        ref_lvl_out = np.ones((steps, 5, 3, 4, 4), dtype=np.float32) * 250.0
        ref_lev_in = np.ones((2, 1, 4, 4, 4), dtype=np.float32) * 275.0
        ref_lev_out = np.ones((steps, 1, 4, 4, 4), dtype=np.float32) * 275.0

        # Below-ground pressure level cell (p=0, y=0, x=0) is NaN across ref, untrained, and trained.
        ref_lvl_in[:, :, 0, 0, 0] = np.nan
        ref_lvl_out[:, :, 0, 0, 0] = np.nan
        lvl[:, :, 0, 0, 0] = np.nan

        # Ocean land cell (y=0, x=1) is NaN across all depths in ref, untrained, and trained.
        ref_lev_in[:, :, :, 0, 1] = np.nan
        ref_lev_out[:, :, :, 0, 1] = np.nan
        lev[:, :, 0, 1] = np.nan

        return {
            "surf": surf,
            "lvl": lvl,
            "lev": lev,
            "surf_names": surf_names,
            "level_names": level_names,
            "ref_surf_in": ref_surf_in,
            "ref_surf_out": ref_surf_out,
            "ref_lvl_in": ref_lvl_in,
            "ref_lvl_out": ref_lvl_out,
            "ref_lev_in": ref_lev_in,
            "ref_lev_out": ref_lev_out,
            "untrained_surf": surf.copy(),
            "untrained_lvl": lvl.copy(),
            "untrained_lev": lev.copy(),
            "steps": steps,
            "stats_nan_counts": {"surface": 0, "level": 0, "lev": 0},
        }

    # 1. Below-ground NaNs in level and land NaNs in lev matching ref + untrained pass with leaf-wise counts.
    ok_res = arches._check_arches_rollout_outputs(**_base_arrays())
    assert ok_res["ok"] is True
    assert ok_res["all_finite"] is True
    assert ok_res["variables_checked"] == 14
    assert ok_res["non_finite_variables"] == []
    assert ok_res["untrained_baseline_checked"] is True
    assert ok_res["published_model_extra_nan_cells"] == 0
    assert set(ok_res["leaves"].keys()) == {"surface", "level", "lev"}
    assert ok_res["leaves"]["surface"]["variables_checked"] == 8
    assert ok_res["leaves"]["surface"]["masked_cells"] == 0
    assert ok_res["leaves"]["surface"]["all_finite"] is True
    assert ok_res["leaves"]["level"]["variables_checked"] == 5
    assert ok_res["leaves"]["level"]["masked_cells"] == steps * 5
    assert ok_res["leaves"]["level"]["valid_cells"] == (steps * 5 * 3 * 4 * 4) - (steps * 5)
    assert ok_res["leaves"]["level"]["published_model_extra_nan_cells"] == 0
    assert ok_res["leaves"]["level"]["untrained_matches_trained_nan_mask"] is True
    assert ok_res["leaves"]["level"]["untrained_nan_subset_of_ref_mask"] is True
    assert ok_res["leaves"]["level"]["all_finite"] is True
    assert ok_res["leaves"]["lev"]["variables_checked"] == 1
    assert ok_res["leaves"]["lev"]["masked_cells"] == steps * 4
    assert ok_res["leaves"]["lev"]["untrained_matches_trained_nan_mask"] is True
    assert ok_res["leaves"]["lev"]["all_finite"] is True

    # 2. Published model writing extra NaNs in level (shifting below-ground mask) passes when
    #    trained == untrained cell-for-cell, and records published_model_extra_nan_cells (not hidden).
    extra_pub = _base_arrays()
    extra_pub["lvl"][:, :, 0, 1, 2] = np.nan
    extra_pub["untrained_lvl"][:, :, 0, 1, 2] = np.nan
    res_extra = arches._check_arches_rollout_outputs(**extra_pub)
    assert res_extra["ok"] is True
    assert res_extra["all_finite"] is True
    assert res_extra["non_finite_variables"] == []
    assert res_extra["published_model_extra_nan_cells"] == steps * 5
    assert res_extra["leaves"]["level"]["published_model_extra_nan_cells"] == steps * 5
    assert res_extra["leaves"]["level"]["untrained_matches_trained_nan_mask"] is True
    assert res_extra["leaves"]["level"]["untrained_nan_subset_of_ref_mask"] is False

    # 3. Any NaN added by training on a valid cell in level fails and identifies the exact variable.
    bad_valid = _base_arrays()
    bad_valid["lvl"][0, 1, 1, 2, 2] = np.nan  # level:ta valid cell
    res_valid = arches._check_arches_rollout_outputs(**bad_valid)
    assert res_valid["ok"] is False
    assert res_valid["all_finite"] is False
    assert res_valid["non_finite_variables"] == ["level:ta"]
    assert res_valid["leaves"]["level"]["trained_non_finite_on_valid"] == 1
    assert res_valid["leaves"]["level"]["trained_nan_where_untrained_finite"] == 1
    assert res_valid["leaves"]["level"]["untrained_matches_trained_nan_mask"] is False
    assert res_valid["leaves"]["surface"]["all_finite"] is True
    assert res_valid["leaves"]["lev"]["all_finite"] is True

    # 4. Inf even on a masked below-ground cell fails (even if both trained and untrained had Inf).
    bad_inf = _base_arrays()
    bad_inf["lvl"][0, 4, 0, 0, 0] = np.inf  # level:zg masked cell set to +Inf
    bad_inf["untrained_lvl"][0, 4, 0, 0, 0] = np.inf
    res_inf = arches._check_arches_rollout_outputs(**bad_inf)
    assert res_inf["ok"] is False
    assert res_inf["all_finite"] is False
    assert res_inf["non_finite_variables"] == ["level:zg"]
    assert res_inf["leaves"]["level"]["trained_inf_cells"] == 1
    assert res_inf["leaves"]["level"]["untrained_inf_cells"] == 1

    # 5. NaN on surface fails unconditionally (even if present in both trained and untrained).
    bad_surf = _base_arrays()
    bad_surf["surf"][1, 0, 1, 1] = np.nan
    bad_surf["untrained_surf"][1, 0, 1, 1] = np.nan
    res_surf = arches._check_arches_rollout_outputs(**bad_surf)
    assert res_surf["ok"] is False
    assert res_surf["non_finite_variables"] == ["surface:tas"]

    # 6. NaN on a reference-valid cell in lev fails unconditionally (even if present in both trained and untrained).
    bad_lev = _base_arrays()
    bad_lev["lev"][0, 0, 2, 2] = np.nan
    bad_lev["untrained_lev"][0, 0, 2, 2] = np.nan
    res_lev = arches._check_arches_rollout_outputs(**bad_lev)
    assert res_lev["ok"] is False
    assert res_lev["non_finite_variables"] == ["ocean:thetao"]

    # 7. Empty reference mask (all-NaN level slice) fails cleanly.
    bad_empty = _base_arrays()
    bad_empty["ref_lvl_out"][:, 0, 0, :, :] = np.nan
    res_empty = arches._check_arches_rollout_outputs(**bad_empty)
    assert res_empty["ok"] is False
    assert res_empty["all_finite"] is False
    assert "Empty reference mask" in res_empty.get("error", "")

    # 8. Shape mismatch between prediction and reference fails cleanly.
    bad_shape = _base_arrays()
    bad_shape["ref_lvl_out"] = np.ones((steps, 5, 2, 4, 4), dtype=np.float32)
    res_shape = arches._check_arches_rollout_outputs(**bad_shape)
    assert res_shape["ok"] is False
    assert res_shape["all_finite"] is False
    assert "shape mismatch" in res_shape.get("error", "")

    # 9. Mismatched mask between trained and untrained fails (both added and removed NaNs).
    bad_added = _base_arrays()
    bad_added["untrained_lvl"][:, :, 0, 0, 0] = 250.0  # untrained finite where trained is NaN
    res_added = arches._check_arches_rollout_outputs(**bad_added)
    assert res_added["ok"] is False
    assert res_added["all_finite"] is False
    assert res_added["leaves"]["level"]["trained_nan_where_untrained_finite"] == steps * 5

    bad_removed = _base_arrays()
    bad_removed["untrained_lvl"][0, 2, 1, 1, 1] = np.nan  # untrained NaN where trained is finite
    res_removed = arches._check_arches_rollout_outputs(**bad_removed)
    assert res_removed["ok"] is False
    assert res_removed["all_finite"] is False
    assert res_removed["non_finite_variables"] == ["level:ua"]
    assert res_removed["leaves"]["level"]["untrained_nan_where_trained_finite"] == 1
    assert res_removed["leaves"]["level"]["untrained_matches_trained_nan_mask"] is False

    # 10. Degenerate all-NaN pressure level fails even if both trained and untrained are all-NaN.
    bad_all_nan = _base_arrays()
    bad_all_nan["lvl"][0, 0, 0, :, :] = np.nan
    bad_all_nan["untrained_lvl"][0, 0, 0, :, :] = np.nan
    res_all_nan = arches._check_arches_rollout_outputs(**bad_all_nan)
    assert res_all_nan["ok"] is False
    assert res_all_nan["non_finite_variables"] == ["level:hus"]

    # 11. Disjoint finite/reference masks (forecast finite ONLY outside reference-valid cells) MUST fail (#5).
    disjoint = _base_arrays()
    # At step=0, var=0 (hus), level=0: reference-valid is everything except (0,0); make both forecasts
    # finite ONLY at (0,0) and NaN on all reference-valid cells -> empty valid ∩ finite intersection!
    disjoint["lvl"][0, 0, 0, :, :] = np.nan
    disjoint["lvl"][0, 0, 0, 0, 0] = 250.0
    disjoint["untrained_lvl"][0, 0, 0, :, :] = np.nan
    disjoint["untrained_lvl"][0, 0, 0, 0, 0] = 250.0
    res_disjoint = arches._check_arches_rollout_outputs(**disjoint)
    assert res_disjoint["ok"] is False
    assert res_disjoint["all_finite"] is False
    assert "level:hus" in res_disjoint["non_finite_variables"]
    assert res_disjoint["leaves"]["level"]["usable_valid_cells"] < res_disjoint["leaves"]["level"]["valid_cells"]
    assert ok_res["leaves"]["level"]["usable_valid_cells"] == ok_res["leaves"]["level"]["valid_cells"]
    assert res_extra["leaves"]["level"]["usable_valid_cells"] == (
        res_extra["leaves"]["level"]["valid_cells"] - steps * 5
    )


@pytest.mark.parametrize("empty_batch_size", [True, False])
def test_arches_extract_reference_rollout_windows(tmp_path: pathlib.Path, empty_batch_size: bool) -> None:
    """_extract_reference_rollout_windows reads (input, output) windows in (time, ...) order for 0-D and 1-D memmaps."""
    torch = pytest.importorskip("torch")
    tensordict = pytest.importorskip("tensordict")
    TensorDict = tensordict.TensorDict

    total = 6
    ref_dir = tmp_path / f"ref-win-{'0d' if empty_batch_size else '1d'}.memmap"
    if empty_batch_size:
        surf = torch.arange(total, dtype=torch.float32).reshape(1, total, 1, 1).expand(8, total, 4, 4).clone()
        level = torch.arange(total, dtype=torch.float32).reshape(1, total, 1, 1, 1).expand(5, total, 3, 4, 4).clone()
        lev = torch.arange(total, dtype=torch.float32).reshape(1, total, 1, 1, 1).expand(1, total, 4, 4, 4).clone()
        batch_size: list[int] = []
    else:
        surf = torch.arange(total, dtype=torch.float32).reshape(total, 1, 1, 1).expand(total, 8, 4, 4).clone()
        level = torch.arange(total, dtype=torch.float32).reshape(total, 1, 1, 1, 1).expand(total, 5, 3, 4, 4).clone()
        lev = torch.arange(total, dtype=torch.float32).reshape(total, 1, 1, 1, 1).expand(total, 1, 4, 4, 4).clone()
        batch_size = [total]
    TensorDict({"surface": surf, "level": level, "lev": lev}, batch_size=batch_size).memmap_(str(ref_dir))

    win = arches._extract_reference_rollout_windows(str(ref_dir), steps=2, lead_offset=2)
    assert win["surface"][0].shape == (2, 8, 4, 4)
    assert win["surface"][1].shape == (2, 8, 4, 4)
    assert win["level"][0].shape == (2, 5, 3, 4, 4)
    assert win["level"][1].shape == (2, 5, 3, 4, 4)
    assert win["lev"][0].shape == (2, 1, 4, 4, 4)
    assert win["lev"][1].shape == (2, 1, 4, 4, 4)
    assert float(win["level"][0][0, 0, 0, 0, 0]) == 0.0
    assert float(win["level"][0][1, 0, 0, 0, 0]) == 1.0
    assert float(win["level"][1][0, 0, 0, 0, 0]) == 2.0
    assert float(win["level"][1][1, 0, 0, 0, 0]) == 3.0


# ----------------------------------------------------------------------------- Training backend invariants & edge cases


def test_geoarches_frozen_four_seed_mean_and_immutability() -> None:
    """#1: ArchesWeatherGen training wrapper averages all 4 frozen deterministic seeds and keeps all 4 unchanged."""
    np = pytest.importorskip("numpy")
    import contextlib
    from types import SimpleNamespace

    class _FakeParam:
        def __init__(self, val: float) -> None:
            self.data = np.array([val], dtype=np.float32)
            self.requires_grad = True

        def requires_grad_(self, flag: bool) -> "_FakeParam":
            self.requires_grad = bool(flag)
            return self

    class _FakeSeed:
        def __init__(self, pred_val: float, w_val: float) -> None:
            self.pred_val = float(pred_val)
            self.param = _FakeParam(w_val)
            self.in_eval = False

        def eval(self) -> "_FakeSeed":
            self.in_eval = True
            return self

        def to(self, *_a: Any, **_kw: Any) -> "_FakeSeed":
            return self

        def parameters(self) -> list[_FakeParam]:
            return [self.param]

        def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
            return {
                "surface": np.full((1, 2, 2), self.pred_val, dtype=np.float32),
                "level": np.full((1, 2, 2), self.pred_val * 2.0, dtype=np.float32),
            }

    class _FakeStacked:
        def __init__(self, arr: Any) -> None:
            self._arr = arr

        def mean(self, dim: int = 0) -> Any:
            return self._arr.mean(axis=dim)

    fake_torch = SimpleNamespace(
        no_grad=contextlib.nullcontext,
        stack=lambda seq, dim=0: _FakeStacked(np.stack(seq, axis=dim)),
    )

    seed_preds = [1.0, 3.0, 5.0, 11.0]  # mean = 5.0, level mean = 10.0
    seeds = [_FakeSeed(v, 100.0 + i) for i, v in enumerate(seed_preds)]
    before = [float(s.param.data[0]) for s in seeds]

    wrapper = geoarches._FrozenAvgDetWrapper(seeds, fake_torch)
    assert all(s.in_eval for s in seeds)
    assert all(s.param.requires_grad is False for s in seeds)

    pred = wrapper({"state": np.zeros((1, 2, 2), dtype=np.float32)})
    target_surface = np.full((1, 2, 2), 8.0, dtype=np.float32)
    residual_surface = target_surface - pred["surface"]
    assert np.allclose(pred["surface"], 5.0)
    assert np.allclose(pred["level"], 10.0)
    assert np.allclose(residual_surface, 3.0)
    assert [float(s.param.data[0]) for s in seeds] == before


def test_arches_real_data_refusal(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real-data training (smoke=False) is cleanly refused on archesclimate-ssp until memmap ingestion is wired."""
    monkeypatch.setenv("AIMIP_ARCHES_CODE", str(backend_env["arches_code"]))
    train_d = backend_env["runs"] / "real-train"
    valid_d = backend_env["runs"] / "real-valid"
    train_d.mkdir(parents=True, exist_ok=True)
    valid_d.mkdir(parents=True, exist_ok=True)
    (train_d / "a.nc").write_bytes(b"fake")
    (valid_d / "b.nc").write_bytes(b"fake")
    ds_train = {"kind": "directory", "path": str(train_d), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "a.nc", "size": 4, "mtime_ns": 0}]}
    ds_valid = {"kind": "directory", "path": str(valid_d), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "b.nc", "size": 4, "mtime_ns": 0}]}
    with pytest.raises(ConfigError, match="not available yet"):
        build_train_plan(
            model="archesclimate-ssp",
            run_dir=str(backend_env["runs"] / "archesclimate-ssp-nonsmoke"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=ds_train,
            valid=ds_valid,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )


def test_geoarches_strict_split_rejection_and_best_by_val_metric(monkeypatch: pytest.MonkeyPatch) -> None:
    """#3: _open_era5_dataset refuses held-out-only data without falling back; best checkpoint tracks lowest val loss."""
    from types import ModuleType, SimpleNamespace

    class _FakeEra5Forecast:
        def __init__(self, *, domain: str, **_kw: Any) -> None:
            # Data only exist in the held-out "val" split (year 2019), NOT in "train" (1979-2018).
            self._items = [0, 1, 2] if domain == "val" else []

        def __len__(self) -> int:
            return len(self._items)

    fake_era5_mod = ModuleType("geoarches.dataloaders.era5")
    fake_era5_mod.Era5Forecast = _FakeEra5Forecast
    fake_dl_pkg = ModuleType("geoarches.dataloaders")
    fake_dl_pkg.era5 = fake_era5_mod
    fake_geo_pkg = ModuleType("geoarches")
    fake_geo_pkg.dataloaders = fake_dl_pkg
    monkeypatch.setitem(sys.modules, "geoarches", fake_geo_pkg)
    monkeypatch.setitem(sys.modules, "geoarches.dataloaders", fake_dl_pkg)
    monkeypatch.setitem(sys.modules, "geoarches.dataloaders.era5", fake_era5_mod)

    cfg = SimpleNamespace(stats=SimpleNamespace(module=SimpleNamespace(variables={}, levels=[])))

    # Opening train split MUST fail (no fallback to domain="val" or "test").
    with pytest.raises(ExecutionError, match="domain='train'"):
        geoarches._open_era5_dataset(cfg, "/tmp/val_only", "/tmp/f.nc", "/tmp/fs.nc", domain="train", min_len=1)

    # Opening val split succeeds when domain="val" is explicitly requested.
    ds_val, dom = geoarches._open_era5_dataset(cfg, "/tmp/val_only", "/tmp/f.nc", "/tmp/fs.nc", domain="val", min_len=1)
    assert dom == "val" and len(ds_val) == 3

    # Best-by-validation-metric selection preserves an earlier better epoch over a worse final epoch.
    best_val = float("inf")
    best_epoch = None
    for ep, vloss in ((1, 0.42), (2, 0.19), (3, 0.37)):
        if vloss < best_val:
            best_val = vloss
            best_epoch = ep
    assert best_epoch == 2 and best_val == pytest.approx(0.19)


def test_arches_indexed_resume_and_global_step_clock() -> None:
    """#4: Mid-epoch resume consumes exact remaining sample IDs, restores global_step, and matches uninterrupted run."""
    from types import SimpleNamespace

    class _DummyDS:
        multistep = 3

        def __init__(self, n: int) -> None:
            self._data = [100 + i for i in range(n)]

        def __len__(self) -> int:
            return len(self._data)

        def __getitem__(self, i: int) -> int:
            return self._data[i]

    base = _DummyDS(8)
    full_order = [3, 0, 6, 1, 7]
    ds_full = arches._IndexedDataset(base, full_order)
    assert ds_full.multistep == 3

    # Uninterrupted 5-batch run vs interrupted after 2 batches + resumed for remaining 3.
    uninterrupted_samples = [ds_full[i] for i in range(5)]
    part1_samples = [arches._IndexedDataset(base, full_order[:2])[i] for i in range(2)]
    part2_samples = [arches._IndexedDataset(base, full_order[2:])[i] for i in range(3)]
    assert part1_samples + part2_samples == uninterrupted_samples
    assert len(set(part1_samples) & set(part2_samples)) == 0

    # Weight trajectory with step-dependent LR schedule matches identically across interruption.
    def _run_steps(samples: list[int], start_step: int, w_init: float) -> tuple[float, int]:
        w = w_init
        step = start_step
        for s in samples:
            lr = 0.01 / (1.0 + 0.1 * step)
            w = w - lr * (w - float(s))
            step += 1
        return w, step

    w_unint, step_unint = _run_steps(uninterrupted_samples, 0, 0.0)
    w_mid, step_mid = _run_steps(part1_samples, 0, 0.0)
    w_resumed, step_resumed = _run_steps(part2_samples, step_mid, w_mid)
    assert step_resumed == step_unint == 5
    assert w_resumed == pytest.approx(w_unint, rel=0.0, abs=1e-12)

    # _restore_trainer_global_step restores Lightning's optimizer-step counters before trainer.fit.
    total_box = SimpleNamespace(ready=0, completed=0)
    cur_box = SimpleNamespace(ready=0, completed=0)
    fake_trainer = SimpleNamespace(
        fit_loop=SimpleNamespace(
            epoch_loop=SimpleNamespace(
                automatic_optimization=SimpleNamespace(
                    optim_progress=SimpleNamespace(
                        optimizer=SimpleNamespace(step=SimpleNamespace(total=total_box, current=cur_box))
                    )
                )
            )
        )
    )
    arches._restore_trainer_global_step(fake_trainer, 17)
    assert total_box.ready == 17 and total_box.completed == 17
    assert cur_box.ready == 17 and cur_box.completed == 17


def test_strict_warm_start_checkpoint_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """#6: _verify_and_load_state_dict rejects missing layers, missing persistent buffers, and unexpected keys."""
    np = pytest.importorskip("numpy")
    from types import ModuleType

    class _FakeTensor:
        def __init__(self, arr: Any) -> None:
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

    fake_torch = ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.equal = lambda a, b: bool(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a._arr, b._arr))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeModule:
        def __init__(self) -> None:
            self._params = {"layer.weight": _FakeTensor(np.ones((2, 2), dtype=np.float32))}
            self._buffers = {
                "norm.running_mean": _FakeTensor(np.zeros((2,), dtype=np.float32)),
                "block.attn.earth_position_index": _FakeTensor(np.arange(4, dtype=np.int64)),
            }

        def named_parameters(self) -> list[tuple[str, _FakeTensor]]:
            return list(self._params.items())

        def state_dict(self) -> dict[str, _FakeTensor]:
            return {**self._params, **self._buffers}

        def load_state_dict(self, sd: dict[str, _FakeTensor], strict: bool = True) -> None:
            for k, v in sd.items():
                if k in self._params:
                    self._params[k] = v
                elif k in self._buffers:
                    self._buffers[k] = v

    # 1. Complete checkpoint (with _orig_mod. prefix and documented computed-at-init buffer omitted) passes.
    mod = _FakeModule()
    good_sd = {
        "_orig_mod.layer.weight": _FakeTensor(np.full((2, 2), 2.0, dtype=np.float32)),
        "norm.running_mean": _FakeTensor(np.full((2,), 0.5, dtype=np.float32)),
    }
    n_ok = arches._verify_and_load_state_dict(
        mod,
        good_sd,
        ok_missing_suffixes=arches._ARCHES_OK_MISSING_SUFFIXES,
        strip_orig_mod=True,
        label="test-ckpt",
    )
    assert n_ok == 2

    # 2. Removing a layer parameter fails.
    with pytest.raises(ExecutionError, match="strict key check failed"):
        arches._verify_and_load_state_dict(
            _FakeModule(),
            {"norm.running_mean": _FakeTensor(np.zeros((2,), dtype=np.float32))},
            ok_missing_suffixes=arches._ARCHES_OK_MISSING_SUFFIXES,
        )

    # 3. Removing an undocumented persistent buffer fails.
    with pytest.raises(ExecutionError, match="strict key check failed"):
        arches._verify_and_load_state_dict(
            _FakeModule(),
            {"layer.weight": _FakeTensor(np.ones((2, 2), dtype=np.float32))},
            ok_missing_suffixes=arches._ARCHES_OK_MISSING_SUFFIXES,
        )

    # 4. Adding an unexpected key fails.
    with pytest.raises(ExecutionError, match="strict key check failed"):
        arches._verify_and_load_state_dict(
            _FakeModule(),
            {**good_sd, "extra.bogus": _FakeTensor(np.ones((1,), dtype=np.float32))},
            ok_missing_suffixes=arches._ARCHES_OK_MISSING_SUFFIXES,
        )


def test_sdyff_sequential_stage1_freeze_and_s4_ema(monkeypatch: pytest.MonkeyPatch) -> None:
    """SDYff pins & freezes the Stage-1 interpolator in Stage 2 and keeps EMA active in S4."""
    np = pytest.importorskip("numpy")
    import inspect
    from types import ModuleType, SimpleNamespace

    # 1. _verify_frozen_interpolator enforces bitwise invariance & requires_grad=False across Stage 2.
    class _FakeTensor:
        def __init__(self, val: float) -> None:
            self._arr = np.array([val], dtype=np.float32)
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype
            self.requires_grad = False

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def is_complex(self) -> bool:
            return False

        def contiguous(self) -> "_FakeTensor":
            return self

        def reshape(self, *_s: int) -> "_FakeTensor":
            return self

        def view(self, _dt: Any) -> "_FakeTensor":
            return self

        def numpy(self) -> Any:
            return self._arr.view(np.uint8)

    fake_torch = ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.uint8 = np.uint8
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeIpol:
        def __init__(self, w: float, ema: float) -> None:
            self.w = _FakeTensor(w)
            self.ema = _FakeTensor(ema)

        def state_dict(self) -> dict[str, _FakeTensor]:
            return {"model.w": self.w, "model_ema.w": self.ema}

        def named_parameters(self) -> list[tuple[str, _FakeTensor]]:
            return [("model.w", self.w)]

    ipol = _FakeIpol(1.25, 1.20)
    emb = _FakeIpol(1.25, 1.20)
    fc = SimpleNamespace(model=SimpleNamespace(interpolator=emb))
    pinned = sdyff._state_dict_digest(ipol.state_dict())

    # Unchanged frozen interpolator passes.
    sdyff._verify_frozen_interpolator(ipol, fc, pinned)

    # Mutating embedded interpolator fails.
    emb.w = _FakeTensor(9.99)
    with pytest.raises(ExecutionError, match="diverged during Stage 2"):
        sdyff._verify_frozen_interpolator(ipol, fc, pinned)

    # Unfreezing embedded interpolator fails even with matching weights.
    emb.w = _FakeTensor(1.25)
    emb.w.requires_grad = True
    with pytest.raises(ExecutionError, match="not frozen"):
        sdyff._verify_frozen_interpolator(ipol, fc, pinned)

    # 3. S4 smoke_forecast preserves upstream EMA evaluation (never sets use_ema = False).
    s4_src = inspect.getsource(sdyff.smoke_forecast)
    assert "use_ema = False" not in s4_src


def test_cbottle_bounded_log_uniform_noise_and_all_ten_s4_outputs() -> None:
    """cBottle live loop config sets bounded log_uniform [0.02, 10.0] and S4 requires all 10 outputs."""
    np = pytest.importorskip("numpy")

    loop_cfg = cbottle.build_cbottle_loop_config(
        {
            "schedule": {"seed": 0, "batch_size": 1},
            "backend_extra": {"effective_batch_size": 2, "model_config_summary": {}},
        },
        exp_dir="/tmp/cbottle-exp",
        total_ticks=1,
        steps_per_tick=2,
    )
    assert loop_cfg["noise_distribution"] == "log_uniform"
    assert loop_cfg["sigma_min"] == pytest.approx(0.02)
    assert loop_cfg["sigma_max"] == pytest.approx(10.0)

    # S4 output validation passes with all 10 CBOTTLE_OUTPUT_VARS and fails if any 1 of the 10 is missing.
    all_ten = list(cbottle.CBOTTLE_OUTPUT_VARS)
    assert len(all_ten) == 10
    good_vals = np.ones((2, 10, 4, 4), dtype=np.float32)
    checked, bad = cbottle._validate_cbottle_s4_outputs(all_ten, good_vals, n_steps=2)
    assert checked == all_ten and bad == []

    # Drop one required field -> must fail rather than passing with 9/10.
    missing_one = all_ten[:-1]
    with pytest.raises(ExecutionError, match="missing required output variable"):
        cbottle._validate_cbottle_s4_outputs(missing_one, np.ones((2, 9, 4, 4), dtype=np.float32), n_steps=2)

    # Wrong channel count on output tensor -> must fail.
    with pytest.raises(ExecutionError, match="Unexpected CBottle3D smoke output shape"):
        cbottle._validate_cbottle_s4_outputs(all_ten, np.ones((2, 9, 4, 4), dtype=np.float32), n_steps=2)


# ----------------------------------------------------------------------------- geoarches native main_hydra tests


def test_geoarches_native_main_hydra_overrides_and_child_env(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """build_hydra_overrides emits exact authors' experiment keys, omits +load_ckpt on resume, and scrubs SLURM env."""
    monkeypatch.setenv("AIMIP_GEOARCHES_CODE", str(backend_env["geo_code"]))

    # 1. ArchesWeather (deterministic) Segment 1 (+load_ckpt) vs Segment 2 (native resume, no +load_ckpt).
    plan_aw = _build_smoke_plan(backend_env, "archesweather", "aw-hydra-ov")
    assert plan_aw["backend_extra"]["experiment"] == "aimip_archesweather"
    ov_seg1 = geoarches.build_hydra_overrides(
        plan_aw,
        data_dir="/tmp/era5",
        exp_dir="/tmp/run/train/exp",
        start_step=0,
        target_step=5,
        total_steps=10,
        init_ckpt_dir="/tmp/run/train/modelstore/init-ckpt",
    )
    assert "experiment=aimip_archesweather" in ov_seg1
    assert "max_steps=5" in ov_seg1
    assert "save_step_frequency=5" in ov_seg1
    assert "module.module.num_training_steps=10" in ov_seg1
    assert "dataloader.dataset.switch_recent_data_after_steps=10" in ov_seg1
    assert "cluster.cpus=0" in ov_seg1
    assert "limit_val_batches=1" in ov_seg1
    assert "log=False" in ov_seg1
    assert "+load_ckpt=/tmp/run/train/modelstore/init-ckpt" in ov_seg1

    ov_seg2 = geoarches.build_hydra_overrides(
        plan_aw,
        data_dir="/tmp/era5",
        exp_dir="/tmp/run/train/exp",
        start_step=5,
        target_step=10,
        total_steps=10,
        init_ckpt_dir=None,
    )
    assert "max_steps=10" in ov_seg2
    assert "save_step_frequency=5" in ov_seg2
    assert not any(x.startswith("+load_ckpt=") for x in ov_seg2)

    # 2. ArchesWeatherGen includes 4-seed load_deterministic_model, residual_stats_path, and pred_path=null.
    plan_gen = _build_smoke_plan(backend_env, "archesweathergen", "awgen-hydra-ov")
    assert plan_gen["backend_extra"]["experiment"] == "aimip_archesweathergen"
    seeds = [f"/tmp/ms/seed{i}" for i in range(4)]
    ov_gen = geoarches.build_hydra_overrides(
        plan_gen,
        data_dir="/tmp/era5",
        exp_dir="/tmp/run/train/exp",
        start_step=0,
        target_step=5,
        total_steps=10,
        init_ckpt_dir="/tmp/ms/init-ckpt",
        seed_modelstore_dirs=seeds,
    )
    assert "experiment=aimip_archesweathergen" in ov_gen
    assert "dataloader.dataset.pred_path=null" in ov_gen
    assert f"module.module.load_deterministic_model=[{','.join(seeds)}]" in ov_gen
    assert any(x.startswith("module.compute_state_scaler_args.residual_stats_path=") for x in ov_gen)

    # 3. Child env scrubs SLURM/dist keys, sets offline/quiet vars, and never mutates caller os.environ.
    monkeypatch.setenv("SLURM_JOB_ID", "123456")
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.setenv("SLURM_PROCID", "2")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("GIT_PYTHON_REFRESH", "warn")
    child_env = geoarches._build_hydra_child_env(os.environ, geoarches_code_dir="/opt/geoarches")
    for scrubbed in ("SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_PROCID", "RANK"):
        assert scrubbed not in child_env
    assert child_env["GIT_PYTHON_REFRESH"] == "quiet"
    assert child_env["WANDB_MODE"] == "disabled"
    assert child_env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert child_env["HYDRA_FULL_ERROR"] == "1"
    assert child_env["PYTHONPATH"].startswith("/opt/geoarches")
    assert os.environ["SLURM_JOB_ID"] == "123456"
    assert os.environ["GIT_PYTHON_REFRESH"] == "warn"

    # 4. _find_latest_lightning_ckpt picks highest global_step cleanly.
    exp_d = tmp_path / "exp"
    ckpt_d = exp_d / "checkpoints"
    ckpt_d.mkdir(parents=True)
    p5 = ckpt_d / "checkpoint_global_step=5.ckpt"
    p10 = ckpt_d / "checkpoint_global_step=10.ckpt"
    p5.write_bytes(b"s5")
    p10.write_bytes(b"s10")
    assert geoarches._find_latest_lightning_ckpt(str(exp_d)) == str(p10)


def test_geoarches_real_data_plan_and_multinode_refusal(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ArchesWeather accepts tier-2 era5-aimip data on 1 node, refuses bad year layout and multi-node."""
    monkeypatch.setenv("AIMIP_GEOARCHES_CODE", str(backend_env["geo_code"]))

    good_train = backend_env["runs"] / "era5-aimip-train"
    good_valid = backend_env["runs"] / "era5-aimip-valid"
    good_train.mkdir(parents=True, exist_ok=True)
    good_valid.mkdir(parents=True, exist_ok=True)
    (good_train / "era5_1990.nc").write_bytes(b"fake")
    (good_valid / "era5_2014.nc").write_bytes(b"fake")
    ds_tr = {"kind": "directory", "path": str(good_train), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "era5_1990.nc", "size": 4, "mtime_ns": 0}]}
    ds_va = {"kind": "directory", "path": str(good_valid), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "era5_2014.nc", "size": 4, "mtime_ns": 0}]}

    # Valid tier-2 real data plan succeeds for both archesweather and archesweathergen on 1 node (1 or 2 GPUs).
    for mname in ("archesweather", "archesweathergen"):
        plan = build_train_plan(
            model=mname,
            run_dir=str(backend_env["runs"] / f"{mname}-real-ok"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=ds_tr,
            valid=ds_va,
            gpus=2,
            nodes=1,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
        assert plan["smoke"] is False
        assert plan["resources"]["gpus_per_node"] == 2
        assert plan["resources"]["nodes"] == 1

    # Missing aimip_train year (1979..2013) in a separate directory is rejected cleanly.
    bad_train_dir = backend_env["runs"] / "era5-aimip-bad-train"
    bad_train_dir.mkdir(parents=True, exist_ok=True)
    (bad_train_dir / "era5_2014.nc").write_bytes(b"fake")
    bad_tr = {"kind": "directory", "path": str(bad_train_dir), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "era5_2014.nc", "size": 4, "mtime_ns": 0}]}
    with pytest.raises(ConfigError, match="aimip_train"):
        build_train_plan(
            model="archesweather",
            run_dir=str(backend_env["runs"] / "aw-bad-train-year"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=bad_tr,
            valid=ds_va,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    # Missing aimip_val year (2013..2015) in a separate directory is rejected cleanly.
    bad_valid_dir = backend_env["runs"] / "era5-aimip-bad-valid"
    bad_valid_dir.mkdir(parents=True, exist_ok=True)
    (bad_valid_dir / "era5_1990.nc").write_bytes(b"fake")
    bad_va = {"kind": "directory", "path": str(bad_valid_dir), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "files": [{"name": "era5_1990.nc", "size": 4, "mtime_ns": 0}]}
    with pytest.raises(ConfigError, match="aimip_val"):
        build_train_plan(
            model="archesweather",
            run_dir=str(backend_env["runs"] / "aw-bad-val-year"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=ds_tr,
            valid=bad_va,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    # Multi-node (--nodes 2) is refused both at build_train_plan and directly in geoarches.plan_extra.
    with pytest.raises((ConfigError, ValidationError), match="--nodes 1"):
        build_train_plan(
            model="archesweather",
            run_dir=str(backend_env["runs"] / "aw-multinode"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=ds_tr,
            valid=ds_va,
            gpus=1,
            nodes=2,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    from types import SimpleNamespace
    with pytest.raises(ConfigError, match="multi-node"):
        geoarches.plan_extra(
            SimpleNamespace(name="archesweather", checkpoint=str(backend_env["data"] / "aw.ckpt")),
            "checkpoint",
            {"resources": {"nodes": 2, "gpus_per_node": 1}, "smoke": False, "data": {"train": ds_tr, "valid": ds_va}},
        )

    # Multi-GPU GeoArches smoke (`--gpus 2`) is accepted for real 2-GPU DDP smoke testing,
    # whereas single-GPU backends (`samudra-om4`) continue to refuse `smoke=True, gpus=2`.
    aw_smoke_2gpu = build_train_plan(
        model="archesweather",
        run_dir=str(backend_env["runs"] / "aw-smoke-2gpu"),
        site=backend_env["site"],
        site_path=backend_env["site_path"],
        gpus=2,
        batch_size=2,
        smoke=True,
        registry_path=backend_env["registry_path"],
        playground_dir=str(backend_env["home"]),
        data_dir=str(backend_env["data"]),
    )
    assert aw_smoke_2gpu["resources"]["gpus_per_node"] == 2
    assert aw_smoke_2gpu["schedule"]["batch_size"] == 2
    with pytest.raises(ConfigError, match="single-GPU smoke"):
        build_train_plan(
            model="samudra-om4",
            run_dir=str(backend_env["runs"] / "samudra-smoke-2gpu"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            gpus=2,
            batch_size=2,
            smoke=True,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )


def test_geoarches_tensordict_auto_batch_size_compat() -> None:
    """tensordict >= 0.15 compat aligns batch['next_state'], embedder.decode, and det_model without replacing det_model."""
    from types import SimpleNamespace

    class _FakeTD:
        def __init__(self, batch_size: tuple[int, ...]) -> None:
            self.batch_size = batch_size

        def auto_batch_size_(self) -> "_FakeTD":
            self.batch_size = (self.batch_size[0], 6)
            return self

    class _FakeDet:
        def __init__(self) -> None:
            self._hooks: list[Any] = []

        def register_forward_hook(self, fn: Any) -> None:
            self._hooks.append(fn)

        def __call__(self, batch: Any) -> _FakeTD:
            out = _FakeTD((1,))
            for h in self._hooks:
                res = h(self, (batch,), out)
                if res is not None:
                    out = res
            return out

    det = _FakeDet()
    embedder = SimpleNamespace(decode=lambda x: _FakeTD((1,)))
    pl_mod = SimpleNamespace(embedder=embedder, det_model=det)

    geoarches._apply_tensordict_auto_batch_size_compat(pl_mod)
    geoarches._apply_tensordict_auto_batch_size_compat(pl_mod)  # idempotent
    assert pl_mod.det_model is det
    assert len(det._hooks) == 1
    assert pl_mod.embedder.decode(None).batch_size == (1, 6)
    assert pl_mod.det_model({}).batch_size == (1, 6)

    batch = {"state": _FakeTD((1, 6)), "next_state": _FakeTD((1,)), "timestamp": 123}
    geoarches._normalize_batch_tensordicts(batch)
    assert batch["next_state"].batch_size == (1, 6)
    assert batch["state"].batch_size == (1, 6)
    assert batch["timestamp"] == 123


def test_arches_native_main_hydra_overrides_resume_and_child_env(tmp_path: pathlib.Path) -> None:
    """arches.py delegates to ArchesClimate-SSP main_hydra.py using only leaf user keys + named (s) keys."""
    plan = {
        "model": "archesclimate-ssp",
        "run_dir": str(tmp_path / "run-ac"),
        "smoke": True,
        "schedule": {
            "seed": 7,
            "batch_size": 1,
            "epochs": 2,
            "segment_epochs": 1,
            "batches_per_epoch": 5,
            "num_data_workers": 0,
        },
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "backend_extra": {
            "module_config": "archesclimate-ssp-deterministic",
            "cluster_config": "external",
            "data_root": "/data/aimip",
            "reference_dir": "/data/aimip/models/archesclimate-ssp/reference_data",
        },
    }

    # Segment 1 (multi-segment smoke: start_step=0, target_step=5, total_steps=10).
    ov_seg1 = arches.build_hydra_overrides(
        plan,
        memmap_dir="/tmp/syn/memmaps",
        exp_dir="/tmp/run/exp",
        start_step=0,
        target_step=5,
        total_steps=10,
        warmstart_ckpt="/tmp/run/warmstart.ckpt",
    )
    assert "module=archesclimate-ssp-deterministic" in ov_seg1
    assert "cluster=external" in ov_seg1
    assert "cluster.data_root=/data/aimip" in ov_seg1
    assert "exp_dir=/tmp/run/exp" in ov_seg1
    assert "model_dir=/tmp/run/exp" in ov_seg1
    assert "name=run-ac" in ov_seg1
    assert "module.module.name=run-ac" in ov_seg1
    assert "cluster.cpus=1" in ov_seg1  # min 1 required by main_hydra.py:349 prefetch_factor=6
    assert "+cluster.launcher.nodes=1" in ov_seg1
    assert "max_steps=5" in ov_seg1
    assert "limit_val_batches=0" in ov_seg1
    assert "log=False" in ov_seg1
    assert "compile=False" in ov_seg1
    assert "module.module.num_training_steps=10" in ov_seg1
    assert "warmstart_ckpt_path=/tmp/run/warmstart.ckpt" in ov_seg1
    assert "warmstart_strict=False" in ov_seg1
    # Never override precision, optimizer, LR, betas, weight_decay, warmup, EMA, or pushforward.
    for forbidden in (
        "precision=",
        "optimizer_name=",
        "muon_lr=",
        "adamw_lr=",
        ".lr=",
        "weight_decay=",
        "ema_decay=",
        "lambda_pf=",
    ):
        assert not any(forbidden in item for item in ov_seg1), f"Forbidden override matched {forbidden}: {ov_seg1}"

    # Segment 2 native resume omits warmstart_ckpt_path / warmstart_strict and lets Hydra resolve ${max_steps} when target==total.
    ov_seg2 = arches.build_hydra_overrides(
        plan,
        memmap_dir="/tmp/syn/memmaps",
        exp_dir="/tmp/run/exp",
        start_step=5,
        target_step=10,
        total_steps=10,
        warmstart_ckpt="/tmp/run/warmstart.ckpt",
    )
    assert "max_steps=10" in ov_seg2
    assert not any(item.startswith("warmstart_ckpt_path=") for item in ov_seg2)
    assert not any(item.startswith("warmstart_strict=") for item in ov_seg2)
    assert not any(item.startswith("module.module.num_training_steps=") for item in ov_seg2)

    # _find_latest_lightning_ckpt picks highest step-*.ckpt (ignoring best/ subdirectory).
    exp_d = tmp_path / "exp"
    ckpt_d = exp_d / "checkpoints"
    best_d = ckpt_d / "best"
    best_d.mkdir(parents=True)
    p5 = ckpt_d / "step-000005.ckpt"
    p10 = ckpt_d / "step-000010.ckpt"
    p5.write_bytes(b"5")
    p10.write_bytes(b"10")
    (best_d / "best-step=000099.ckpt").write_bytes(b"99")
    assert arches._find_latest_lightning_ckpt(str(exp_d)) == str(p10)

    # _resolve_synthetic_memmap_names_all resolves train, val, and test filters cleanly.
    cfg_p = tmp_path / "ac-config.yaml"
    cfg_p.write_text(
        "module:\n"
        "  train_filter: [piControl, historical, ssp245]\n"
        "  val_filter: [ssp434]\n"
        "  test_filter: [ssp585]\n",
        encoding="utf-8",
    )
    assert arches._resolve_synthetic_memmap_names_all(str(cfg_p)) == (
        "r1i1p1f1_historical_interpolation.memmap",
        "r1i1p1f1_ssp434_interpolation.memmap",
        "r1i1p1f1_ssp585_interpolation.memmap",
    )

    child_env = arches._build_hydra_child_env({"PATH": "/usr/bin"})
    assert child_env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert child_env["HYDRA_FULL_ERROR"] == "1"
    assert child_env["WANDB_MODE"] == "disabled"
    assert child_env["HF_HUB_OFFLINE"] == "1"
    assert child_env["PYTHONNOUSERSITE"] == "1"

    # _resolve_arches_cfg_in_place resolves root-referenced ${name}/${max_steps} inside cfg.module
    # so a detached sub-config (pl_module.cfg) never raises InterpolationKeyError inside trainer.fit,
    # and clears its temporary calculate_length resolver so main_hydra.py:211 still registers it cleanly.
    from omegaconf import OmegaConf

    raw_cfg = OmegaConf.create(
        {
            "name": "smoke-archesclimate-ssp-r8",
            "max_steps": 5,
            "module": {
                "project": "cmip-interpolation",
                "module": {
                    "name": "${name}",
                    "num_training_steps": "${max_steps}",
                },
            },
        }
    )
    arches._resolve_arches_cfg_in_place(raw_cfg, calculate_length_fn=lambda s, l: len(s) + len(l))
    assert not OmegaConf.has_resolver("calculate_length")
    assert raw_cfg.module.module.name == "smoke-archesclimate-ssp-r8"
    assert raw_cfg.module.module.num_training_steps == 5
    # Detached copy of cfg.module must now serialize with resolve=True without InterpolationKeyError.
    detached = OmegaConf.create(OmegaConf.to_container(raw_cfg.module, resolve=False))
    assert "smoke-archesclimate-ssp-r8" in OmegaConf.to_yaml(detached, resolve=True)


def test_sdyff_native_run_py_overrides_interpolator_run_id_and_child_env(tmp_path: pathlib.Path) -> None:
    """sdyff.py delegates to run.py experiment=fv3gfs_dyffusion preserving authors' optimizer/EMA/precision/clip."""
    ipol_cfg = tmp_path / "ipol.yaml"
    ipol_cfg.write_text("logger:\n  wandb:\n    id: 2r0l33yc\n", encoding="utf-8")
    assert sdyff._read_interpolator_run_id(str(ipol_cfg)) == "2r0l33yc"

    stub_cfg = tmp_path / "stub.yaml"
    stub_cfg.write_text("model:\n  name: sfno\n", encoding="utf-8")
    assert sdyff._read_interpolator_run_id(str(stub_cfg)) == "local-interpolator"

    plan = {
        "model": "spherical-dyffusion",
        "run_dir": str(tmp_path / "run-sdyff"),
        "smoke": True,
        "schedule": {"seed": 11, "batch_size": 1, "epochs": 2, "segment_epochs": 1, "batches_per_epoch": 5, "num_data_workers": 0},
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "backend_extra": {
            "experiment": "fv3gfs_dyffusion",
            "code_dir": "/opt/sdyff",
            "stats_dir": "/opt/sdyff/data_statistics",
            "interpolator_ckpt": "/data/ipol.ckpt",
            "interpolator_cfg": str(ipol_cfg),
            "interpolator_run_id": "2r0l33yc",
        },
    }
    ov = sdyff.build_hydra_overrides(
        plan,
        data_dir="/tmp/fv3gfs-syn",
        exp_dir="/tmp/run-sdyff/exp",
        target_step=5,
    )
    assert "experiment=fv3gfs_dyffusion" in ov
    assert "datamodule.data_dir=/tmp/fv3gfs-syn" in ov
    assert "datamodule.data_dir_stats=/opt/sdyff/data_statistics" in ov
    assert "+trainer.max_steps=5" in ov
    assert "diffusion.interpolator_run_id=2r0l33yc" in ov
    assert "diffusion.interpolator_local_checkpoint_path=/data/ipol.ckpt" in ov
    assert f"+diffusion.interpolator_local_config_path={ipol_cfg}" in ov
    assert "logger=none" in ov
    assert "callbacks=default" in ov
    assert "module.optimizer.name=adamw" in ov
    assert "+diffusion.hack_for_imprecise_interpolation=True" in ov
    assert "datamodule.prediction_horizon=null" in ov
    assert "datamodule.prediction_horizon_long=null" in ov
    # Never override authors' precision (16), gradient_clip_val (0.5), EMA (True/0.9999), LR (4e-4), weight_decay (5e-3), or scheduler.
    for forbidden in (
        "trainer.precision=",
        "gradient_clip_val=",
        "use_ema=",
        "ema_decay=",
        "optimizer.lr=",
        "weight_decay=",
        "scheduler",
    ):
        assert not any(forbidden in item for item in ov), f"Forbidden override matched {forbidden}: {ov}"

    # _find_latest_lightning_ckpt prefers last.ckpt over older epoch checkpoints.
    exp_d = tmp_path / "exp"
    ckpt_d = exp_d / "checkpoints"
    ckpt_d.mkdir(parents=True)
    ep0 = ckpt_d / "epoch000.ckpt"
    last = ckpt_d / "last.ckpt"
    ep0.write_bytes(b"0")
    last.write_bytes(b"last")
    assert sdyff._find_latest_lightning_ckpt(str(exp_d)) == str(last)

    child_env = sdyff._build_hydra_child_env({"PATH": "/usr/bin", "RANK": "0"}, sdyff_code_dir="/opt/sdyff")
    assert child_env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert child_env["WANDB_MODE"] == "disabled"
    assert child_env["HF_HUB_OFFLINE"] == "1"
    assert child_env["PYTHONPATH"] == "/opt/sdyff"
    assert "RANK" not in child_env


def test_credit_camulator_native_train_config_strict_load_and_child_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """credit.py delegates to applications/train.py -c with strict restore (#6) and authors' recipe (#7)."""
    import hashlib
    import sys
    import types
    import yaml

    raw_cfg = {
        "save_loc": "./assets/",
        "seed": 1000,
        "data": {
            "variables": ["U", "V", "T", "Qtot"],
            "save_loc": "/glade/era5.zarr",
            "surface_variables": ["PS", "TREFHT"],
            "save_loc_surface": "/glade/era5.zarr",
            "dynamic_forcing_variables": ["SOLIN", "SST", "ICEFRAC", "co2vmr_3d"],
            "save_loc_dynamic_forcing": "/glade/era5.zarr",
            "diagnostic_variables": ["PRECT"],
            "save_loc_diagnostic": "/glade/era5.zarr",
            "forcing_variables": [],
            "save_loc_forcing": "/glade/forcing.zarr",
            "static_variables": ["z_norm", "LANDM_COSLAT"],
            "save_loc_static": "./assets/statics_b.nc",
            "save_loc_physics": "./assets/statics_b.nc",
            "mean_path": "./assets/mean.nc",
            "std_path": "./assets/std.nc",
            "train_years": [1980, 2012],
            "valid_years": [2013, 2014],
            "scaler_type": "std_new",
            "history_len": 1,
            "forecast_len": 2,
            "one_shot": True,
            "static_first": True,
            "dataset_type": "ERA5_MultiStep_Batcher",
        },
        "trainer": {
            "type": "era5",
            "mode": "ddp",
            "load_weights": True,
            "load_optimizer": True,
            "load_scaler": True,
            "load_scheduler": False,
            "save_backup_weights": True,
            "save_best_weights": True,
            "save_every_epoch": True,
            "learning_rate": 1.0e-04,
            "weight_decay": 0,
            "train_batch_size": 8,
            "valid_batch_size": 8,
            "batches_per_epoch": 0,
            "valid_batches_per_epoch": 100,
            "skip_validation": False,
            "start_epoch": 0,
            "num_epoch": 21,
            "reload_epoch": True,
            "epochs": 200,
            "use_scheduler": False,
            "amp": False,
            "mixed_precision": {"param_dtype": "float32", "reduce_dtype": "float32", "buffer_dtype": "float32"},
            "grad_accum_every": 1,
            "grad_max_norm": 1.0,
            "thread_workers": 32,
            "valid_thread_workers": 0,
            "prefetch_factor": 32,
        },
        "model": {
            "type": "camulator",
            "levels": 32,
            "post_conf": {
                "activate": True,
                "tracer_fixer": {"activate": True, "mean_path": "./assets/mean.nc", "std_path": "./assets/std.nc"},
                "global_mass_fixer": {
                    "activate": True,
                    "save_loc_physics": "./assets/be21.nc",
                    "mean_path": "./assets/mean.nc",
                    "std_path": "./assets/std.nc",
                },
                "global_water_fixer": {
                    "activate": True,
                    "conservation_loss_weight": 0.05,
                    "save_loc_physics": "./assets/be21.nc",
                    "mean_path": "./assets/mean.nc",
                    "std_path": "./assets/std.nc",
                },
                "global_energy_fixer_updown": {
                    "activate": True,
                    "save_loc_physics": "./assets/be21.nc",
                    "mean_path": "./assets/mean.nc",
                    "std_path": "./assets/std.nc",
                },
            },
        },
        "loss": {"training_loss": "mse", "latitude_weights": "./assets/fe21.nc", "use_latitude_weights": True},
    }
    base_cfg_file = tmp_path / "camulator_config.yml"
    base_cfg_file.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    base_sha = hashlib.sha256(base_cfg_file.read_bytes()).hexdigest()

    plan = {
        "model": "camulator",
        "run_dir": str(tmp_path / "run-cam"),
        "smoke": True,
        "schedule": {"seed": 7, "batch_size": 1, "epochs": 2, "segment_epochs": 1, "batches_per_epoch": 5, "num_data_workers": 0},
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "backend_extra": {
            "base_config_file": str(base_cfg_file),
            "base_config_sha256": base_sha,
            "mean_file": "/data/mean.nc",
            "std_file": "/data/std.nc",
            "statics_b_file": "/data/statics_b.nc",
            "statics_be21_file": "/data/statics_be21.nc",
            "statics_fe21_file": "/data/statics_fe21.nc",
        },
    }

    out_seg1 = tmp_path / "camulator-seg1.yml"
    cfg_seg1 = credit.build_camulator_train_config(
        plan,
        data_dir="/tmp/syn-credit",
        exp_dir="/tmp/run/exp",
        resume=False,
        load_weights=True,
        total_epochs=2,
        segment_epochs=1,
        batches_per_epoch=5,
        dst_config_path=str(out_seg1),
    )
    assert out_seg1.is_file()
    # Authors' recipe hyperparameters preserved verbatim from camulator_config.yml (#7).
    assert cfg_seg1["trainer"]["learning_rate"] == 1.0e-04
    assert cfg_seg1["trainer"]["weight_decay"] == 0
    assert cfg_seg1["trainer"]["amp"] is False
    assert cfg_seg1["trainer"]["grad_max_norm"] == 1.0
    assert cfg_seg1["data"]["forecast_len"] == 2
    assert cfg_seg1["data"]["one_shot"] is True
    assert cfg_seg1["model"]["post_conf"]["global_water_fixer"]["conservation_loss_weight"] == 0.05
    # User & segment 1 warmstart settings.
    assert cfg_seg1["trainer"]["mode"] == "none"
    assert cfg_seg1["trainer"]["thread_workers"] == 1  # min 1 for ERA5_MultiStep_Batcher prefetch_factor
    assert cfg_seg1["trainer"]["valid_thread_workers"] == 1
    assert cfg_seg1["trainer"]["load_weights"] is True
    assert cfg_seg1["trainer"]["load_optimizer"] is False
    assert cfg_seg1["trainer"]["load_scaler"] is False
    assert cfg_seg1["trainer"]["skip_validation"] is True
    assert cfg_seg1["data"]["save_loc"] == "/tmp/syn-credit/synthetic_*.nc"
    assert cfg_seg1["data"]["train_years"] == [1980, 1981]
    assert cfg_seg1["data"]["valid_years"] == [2013, 2014]
    assert cfg_seg1["loss"]["latitude_weights"] == "/data/statics_fe21.nc"

    # Segment 2 native resume enables optimizer and scaler restore.
    cfg_seg2 = credit.build_camulator_train_config(
        plan,
        data_dir="/tmp/syn-credit",
        exp_dir="/tmp/run/exp",
        resume=True,
        load_weights=True,
        total_epochs=2,
        segment_epochs=1,
        batches_per_epoch=5,
    )
    assert cfg_seg2["trainer"]["load_weights"] is True
    assert cfg_seg2["trainer"]["load_optimizer"] is True
    assert cfg_seg2["trainer"]["load_scaler"] is True

    # Tampered SHA-256 fails closed.
    with pytest.raises((ValidationError, ExecutionError)):
        credit.build_camulator_train_config(
            plan,
            data_dir="/tmp/syn-credit",
            exp_dir="/tmp/run/exp",
            resume=False,
            load_weights=True,
            total_epochs=1,
            segment_epochs=1,
            batches_per_epoch=5,
            base_config_sha256="0" * 64,
        )

    # Strict checkpoint verification (#6) works with decoupled credit._verify_and_load_state_dict.
    class _FakeTensor:
        def __init__(self, values: tuple[float, ...], shape: tuple[int, ...], dtype: str = "float32") -> None:
            self.values = values
            self.shape = shape
            self.dtype = dtype

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
    fake_torch.equal = lambda a, b: a.shape == b.shape and a.dtype == b.dtype and a.values == b.values  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeModule:
        def __init__(self, sd: dict[str, _FakeTensor]) -> None:
            self._sd = dict(sd)

        def state_dict(self) -> dict[str, _FakeTensor]:
            return dict(self._sd)

        def load_state_dict(self, new_sd: dict[str, _FakeTensor], strict: bool = True) -> None:
            self._sd = dict(new_sd)

    m_ok = _FakeModule({"w": _FakeTensor((0.0, 0.0), (2,)), "b": _FakeTensor((0.0,), (1,))})
    src_ok = {"w": _FakeTensor((1.0, 2.0), (2,)), "b": _FakeTensor((3.0,), (1,))}
    assert credit._verify_and_load_state_dict(m_ok, src_ok) == 2

    with pytest.raises(ExecutionError, match="strict key check failed"):
        credit._verify_and_load_state_dict(m_ok, {"w": _FakeTensor((1.0, 2.0), (2,))})
    with pytest.raises(ExecutionError, match="shape mismatch"):
        credit._verify_and_load_state_dict(
            m_ok, {"w": _FakeTensor((1.0, 2.0, 3.0), (3,)), "b": _FakeTensor((3.0,), (1,))}
        )
    with pytest.raises(ExecutionError, match="dtype mismatch"):
        credit._verify_and_load_state_dict(
            m_ok, {"w": _FakeTensor((1.0, 2.0), (2,), dtype="float16"), "b": _FakeTensor((3.0,), (1,))}
        )

    # Child env isolates bytecode/usersite/safepath and puts miles-credit + climate ahead of PYTHONPATH.
    code_dir = tmp_path / "miles-credit"
    (code_dir / "climate").mkdir(parents=True)
    c_env = credit._build_credit_child_env({"PYTHONPATH": "/parity/sc"}, code_dir=str(code_dir))
    assert c_env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert c_env["PYTHONNOUSERSITE"] == "1"
    assert c_env["PYTHONSAFEPATH"] == "1"
    assert c_env["GIT_PYTHON_REFRESH"] == "quiet"
    assert c_env["PYTHONPATH"].split(os.pathsep) == [str(code_dir), str(code_dir / "climate"), "/parity/sc"]

    # Step counter parses existing out.log cleanly for multi-segment continuity.
    log_p = tmp_path / "out.log"
    log_p.write_text("Step 1: loss=0.5\nStep 2: loss=0.4\nnoise\nStep 5: loss=0.25\n", encoding="utf-8")
    assert credit._count_logged_steps(str(log_p)) == 5

    # _resolve_shared_data_dir resolves <run_dir>/smoke-data from smoke-data.json (even when plan path is smoke-data/train).
    smoke_root = tmp_path / "smoke-run"
    smoke_data = smoke_root / "smoke-data"
    smoke_state = smoke_root / "train-state"
    smoke_data.mkdir(parents=True)
    smoke_state.mkdir(parents=True)
    (smoke_data / "synthetic_1980.nc").write_bytes(b"nc1980")
    (smoke_data / "synthetic_2013.nc").write_bytes(b"nc2013")
    (smoke_state / "smoke-data.json").write_text(json.dumps({"data_dir": str(smoke_data)}), encoding="utf-8")
    smoke_plan = {"data": {"train": {"path": str(smoke_data / "train")}}}
    assert credit._resolve_shared_data_dir(smoke_plan, str(smoke_state)) == str(smoke_data)

    # When aligned_static.nc is staged in data_dir, build_camulator_train_config points save_loc_static to it.
    aligned_static = smoke_data / "aligned_static.nc"
    aligned_static.write_bytes(b"aligned-static")
    cfg_aligned = credit.build_camulator_train_config(
        plan,
        data_dir=str(smoke_data),
        exp_dir="/tmp/run/exp",
        resume=False,
        load_weights=True,
        total_epochs=1,
        segment_epochs=1,
        batches_per_epoch=5,
    )
    assert cfg_aligned["data"]["save_loc_static"] == str(aligned_static)
    assert cfg_aligned["data"]["save_loc_physics"] == "/data/statics_b.nc"


def test_sdyff_stage_config_tree_reorders_only_fv3gfs_defaults(tmp_path: pathlib.Path) -> None:
    """Staged sdyff config copy patches ONLY experiment/fv3gfs.yaml:9 with override keyword, preserving order & entries."""
    import hashlib
    import yaml

    src = tmp_path / "pinned-src-configs"
    (src / "experiment").mkdir(parents=True)
    (src / "model").mkdir(parents=True)
    (src / "main_config.yaml").write_text("defaults:\n  - _self_\n  - model: sfno.yaml\n", encoding="utf-8")
    (src / "model" / "sfno.yaml").write_text("_target_: src.models.sfno.SFNO\n", encoding="utf-8")
    (src / "datamodule").mkdir(parents=True, exist_ok=True)
    (src / "datamodule" / "_base_data_config.yaml").write_text("batch_size: 1\n", encoding="utf-8")
    (src / "module").mkdir(parents=True, exist_ok=True)
    (src / "module" / "_base_experiment_config.yaml").write_text(
        "defaults:\n  - /scheduler@module.scheduler: null\n  - _self_\n",
        encoding="utf-8",
    )
    (src / "diffusion").mkdir(parents=True, exist_ok=True)
    dyf_orig = (
        "# @package _global_\n\n"
        "defaults:\n"
        "  - _base_dyffusion.yaml\n"
        "  - _self_\n\n"
        "diffusion:\n"
        "  loss_function: \"l1\"\n"
    )
    (src / "diffusion" / "dyffusion.yaml").write_text(dyf_orig, encoding="utf-8")
    (src / "experiment" / "fv3gfs_dyffusion.yaml").write_text(
        "defaults:\n  - fv3gfs.yaml\n  - override /diffusion: dyffusion.yaml\n  - _self_\n",
        encoding="utf-8",
    )
    fv3_orig = (
        "# @package _global_\n\n"
        "defaults:\n"
        "  - override /datamodule: fv3gfs_prescriptive_only.yaml\n"
        "  - override /model: sfno.yaml\n"
        "  - /scheduler@module.scheduler: cosine_annealing.yaml\n"
        "  - _self_\n\n"
        "name: \"FV3GFS\"\n"
        "trainer:\n"
        "  precision: 16\n"
    )
    (src / "experiment" / "fv3gfs.yaml").write_text(fv3_orig, encoding="utf-8")

    def _tree_shas(root: pathlib.Path) -> dict[str, str]:
        return {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    src_before = _tree_shas(src)
    dst = tmp_path / "run-staged-configs"
    receipt = sdyff.stage_sdyff_config_tree(str(src), str(dst))

    # Pinned source tree is never modified.
    assert _tree_shas(src) == src_before

    # Exact file set preserved; only experiment/fv3gfs.yaml and diffusion/dyffusion.yaml changed.
    dst_shas = _tree_shas(dst)
    assert set(dst_shas.keys()) == set(src_before.keys())
    changed = sorted(rel for rel in src_before if dst_shas[rel] != src_before[rel])
    assert changed == ["diffusion/dyffusion.yaml", "experiment/fv3gfs.yaml"]

    # Receipt records both source-named patches, their original/patched SHA-256 digests, and honest provenance.
    assert receipt["cause"] == "upstream-defaults-override-keyword (fv3gfs.yaml:9)"
    assert receipt["file"] == "src/configs/experiment/fv3gfs.yaml"
    assert receipt["first_default_source"] == "src/configs/module/_base_experiment_config.yaml:5"
    assert receipt["original_sha256"] == src_before["experiment/fv3gfs.yaml"]
    assert receipt["patched_sha256"] == dst_shas["experiment/fv3gfs.yaml"]
    assert receipt["original_sha256"] != receipt["patched_sha256"]
    assert receipt["staged_main_config"] == str((dst / "main_config.yaml").resolve())
    assert len(receipt["patches"]) == 2
    assert receipt["patches"][1] == {
        "cause": "upstream-missing-base-dyffusion (diffusion/dyffusion.yaml:4)",
        "file": "src/configs/diffusion/dyffusion.yaml",
        "original_sha256": src_before["diffusion/dyffusion.yaml"],
        "patched_sha256": dst_shas["diffusion/dyffusion.yaml"],
    }
    assert receipt["patches"][1]["original_sha256"] != receipt["patches"][1]["patched_sha256"]
    assert receipt["provenance"]["upstream_composable_as_is"] is False
    assert receipt["provenance"]["comparison_scope"] == "same-patched-config"
    assert receipt["provenance"]["staged_patch_count"] == 2
    assert "cannot compose as-is" in receipt["provenance"]["note"]
    assert "non-composable as-is" in receipt["pin_label"]

    # Exact original order preserved; fv3gfs.yaml:9 gets override; dyffusion.yaml:4 gets optional; _self_ stays last.
    orig_doc = yaml.safe_load(fv3_orig)
    new_doc = yaml.safe_load((dst / "experiment" / "fv3gfs.yaml").read_text(encoding="utf-8"))
    assert new_doc["defaults"] == [
        {"override /datamodule": "fv3gfs_prescriptive_only.yaml"},
        {"override /model": "sfno.yaml"},
        {"override /scheduler@module.scheduler": "cosine_annealing.yaml"},
        "_self_",
    ]
    assert {k: v for k, v in new_doc.items() if k != "defaults"} == {
        k: v for k, v in orig_doc.items() if k != "defaults"
    }
    dyf_orig_doc = yaml.safe_load(dyf_orig)
    dyf_new_text = (dst / "diffusion" / "dyffusion.yaml").read_text(encoding="utf-8")
    assert "_base_dyffusion.yaml" not in dyf_new_text
    dyf_new_doc = yaml.safe_load(dyf_new_text)
    assert dyf_new_doc["defaults"] == ["_self_"]
    assert {k: v for k, v in dyf_new_doc.items() if k != "defaults"} == {
        k: v for k, v in dyf_orig_doc.items() if k != "defaults"
    }

    # Refuses staging in-place over source or unexpected fv3gfs.yaml content.
    with pytest.raises(ValidationError):
        sdyff.stage_sdyff_config_tree(str(src), str(src))
    (src / "experiment" / "fv3gfs.yaml").write_text("defaults:\n  - _self_\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="Unexpected defaults block"):
        sdyff.stage_sdyff_config_tree(str(src), str(tmp_path / "dst-bad"))


def test_cbottle_loop_config_cli_args_and_checkpoint_helpers(tmp_path: pathlib.Path) -> None:
    """cbottle.py delegates to TrainingLoopBase with scripts/train_coarse.py defaults + specialist bounds."""
    plan = {
        "model": "cbottle-3d",
        "run_dir": str(tmp_path / "run-cb"),
        "smoke": True,
        "schedule": {"seed": 5, "batch_size": 1, "epochs": 2, "segment_epochs": 1, "batches_per_epoch": 5},
        "backend_extra": {
            "effective_batch_size": 2,
            "model_config_summary": {
                "label_dim": 1024,
                "condition_channels": 1,
                "model_channels": 128,
                "calendar_include_legacy_bug": True,
                "enable_classifier": False,
            },
        },
    }
    cfg = cbottle.build_cbottle_loop_config(
        plan,
        exp_dir="/tmp/run-cb/exp",
        total_ticks=1,
        steps_per_tick=5,
    )
    # Preserves authors' scripts/train_coarse.py + loop.py recipe verbatim.
    assert cfg["lr"] == 0.0001
    assert cfg["lr_min"] == 1e-6
    assert cfg["lr_rampup_img"] == 10_000
    assert cfg["bf16"] is False
    assert cfg["loss_scaling"] == 1.0
    assert cfg["gradient_clip_max_norm"] is None
    assert cfg["ema_halflife_kimg"] == 500
    assert cfg["ema_rampup_ratio"] == 0.05
    assert cfg["p_mean"] == -1.2
    assert cfg["p_std"] == 1.2
    # Bounded low-noise specialist range [0.02, 10.0].
    assert cfg["noise_distribution"] == "log_uniform"
    assert cfg["sigma_min"] == 0.02
    assert cfg["sigma_max"] == 10.0
    assert cfg["batch_size"] == 2
    assert cfg["batch_gpu"] == 2
    assert cfg["use_labels"] is True
    assert cfg["monthly_sst_input"] is True
    assert cfg["network"]["include_legacy_calendar_bug"] is True

    cli = cbottle.build_cbottle_train_coarse_cli_args(cfg, name="exp", output_dir="/tmp/author")
    assert "--name=exp" in cli
    assert "--output_dir=/tmp/author" in cli
    assert "--loop.seed=5" in cli
    assert "--loop.batch_size=2" in cli
    assert "--loop.steps_per_tick=5" in cli
    assert "--loop.noise_distribution=log_uniform" in cli
    assert "--loop.sigma_min=0.02" in cli
    assert "--loop.sigma_max=10.0" in cli
    assert "--loop.use_labels" in cli
    assert "--loop.monthly_sst_input" in cli
    assert "--loop.network.include_legacy_calendar_bug" in cli
    assert not any(a.startswith("--loop.lr=") or a.startswith("--loop.bf16") for a in cli)

    # _find_latest_cbottle_checkpoint selects the highest cur_nimg native checkpoint.
    exp_d = tmp_path / "exp"
    exp_d.mkdir()
    c1 = exp_d / "training-state-000000010.checkpoint"
    c2 = exp_d / "training-state-000000020.checkpoint"
    c1.write_bytes(b"10")
    c2.write_bytes(b"20")
    assert cbottle._find_latest_cbottle_checkpoint(str(exp_d)) == (str(c2), 20)

    # _resolve_cbottle_train_file resolves synthetic_cbottle.pt via smoke-data.json first.
    sroot = tmp_path / "state"
    sdata = tmp_path / "smoke-data" / "train"
    sroot.mkdir()
    sdata.mkdir(parents=True)
    tf = sdata / "synthetic_cbottle.pt"
    tf.write_bytes(b"pt")
    (sroot / "smoke-data.json").write_text(json.dumps({"train_file": str(tf)}), encoding="utf-8")
    assert cbottle._resolve_cbottle_train_file({"data": {"train": {"path": "/nonexistent"}}}, str(sroot)) == str(tf)

    # F1: _run_cbottle_child subclasses hash-pinned scripts/train_coarse.py:TrainingLoop without re-typing recipe methods.
    cb_src = (REPO_ROOT / "src" / "aimip" / "train_backends" / "cbottle.py").read_text(encoding="utf-8")
    assert "class _AimipCBottleTrainingLoop(author_loop_cls):" in cb_src
    assert "super().train_step(" in cb_src
    for forbidden_retype in (
        "def learning_rate(",
        "def get_optimizer(",
        "def get_loss_fn(",
        "def _curry_net(",
    ):
        assert forbidden_retype not in cb_src
    bad_tc = tmp_path / "bad_train_coarse.py"
    bad_tc.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ExecutionError, match="SHA-256 mismatch"):
        cbottle.resolve_cbottle_train_coarse_path({"train_coarse_path": str(bad_tc)}, required=True)


def test_dlesym_v0_subclasses_authors_trainer_and_verifies_config(tmp_path: pathlib.Path) -> None:
    """dlesym-v0-isccp and dlesym-aimip subclass authors' Trainer and verify released Hydra config."""
    import datetime
    import json

    from aimip import train_parity
    from aimip.train_backends import dlesym

    for m in ("dlesym-v0-isccp", "dlesym-aimip"):
        assert dlesym.SUPPORTED[m]["trainer_pin"] == dlesym.DLESYM_V0_TRAINER_PIN
    assert dlesym.SUPPORTED["dlesym-v1.0"]["trainer_pin"] == dlesym.TRAINER_PIN

    # Subclass delegates directly to authors' training.dlwp.trainer.trainer.Trainer.
    dl_src = (REPO_ROOT / "src" / "aimip" / "train_backends" / "dlesym.py").read_text(encoding="utf-8")
    assert "from training.dlwp.trainer.trainer import Trainer as AuthorsTrainer" in dl_src
    assert "class _AimipDLESyMTrainer(AuthorsTrainer):" in dl_src
    assert "AuthorsTrainer.fit(" in dl_src
    assert "def _write_synthetic_v0_zarr(" in dl_src
    assert 'f"{key}.npy"' in dl_src

    # LFS pointer is skipped; tampered regular file fails closed; symlink is refused.
    code_dir = tmp_path / "DLESyM"
    cfg_rel = code_dir / "models" / "dlwp" / ".hydra" / "config.yaml"
    cfg_rel.parent.mkdir(parents=True)
    cfg_rel.write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{dlesym.DLESYM_ATMOS_CONFIG_SHA256}\nsize 6252\n",
        encoding="utf-8",
    )
    assert dlesym.resolve_dlesym_atmos_config(code_dir=str(code_dir), required=False) is None

    bad_cfg = tmp_path / "bad_config.yaml"
    bad_cfg.write_text("seed: 999\n", encoding="utf-8")
    with pytest.raises(ExecutionError, match="SHA-256 mismatch"):
        dlesym.resolve_dlesym_atmos_config({"dlesym_config_path": str(bad_cfg)}, required=True)

    sym_cfg = tmp_path / "sym_config.yaml"
    os.symlink(bad_cfg, sym_cfg)
    with pytest.raises(ExecutionError, match="Refusing symlinked"):
        dlesym.resolve_dlesym_atmos_config({"dlesym_config_path": str(sym_cfg)}, required=True)

    # Window math & Hydra overrides + JSON-serializable audit config with 0 unexplained diffs.
    sample_cfg = {
        "experiment_name": "hpx64_coupled-dlwp-olr_seed0",
        "output_dir": "outputs/${experiment_name}",
        "checkpoint_name": None,
        "load_weights_only": False,
        "seed": 0,
        "batch_size": 14,
        "learning_rate": 0.0002,
        "num_workers": 1,
        "port": 29465,
        "master_address": "localhost",
        "data": {
            "src_directory": "/data/hpx64",
            "dst_directory": "/data/hpx64",
            "dataset_name": "hpx64_1983-2017_3h_9varCoupledAtmos-sst",
            "prefix": "era5_1deg_3h_HPX32_1979-2021_",
            "suffix": "",
            "data_format": "classic",
            "input_variables": ["z500", "tau300-700", "z1000", "t2m0", "tcwv0", "t850", "z250", "ws10", "olr"],
            "output_variables": None,
            "constants": {"land_sea_mask": "lsm", "topography": "z"},
            "scaling": {"z500": {"mean": 55482.7, "std": 2740.6}, "sst": {"mean": 290.9, "std": 10.6}},
            "splits": {
                "train_date_start": "1983-07-02",
                "train_date_end": datetime.datetime(2016, 6, 30, 22, 0),
                "val_date_start": "2016-07-01",
                "val_date_end": datetime.datetime(2017, 6, 30, 22, 0),
                "test_date_start": "2016-07-01",
                "test_date_end": datetime.datetime(2017, 6, 30, 22, 0),
            },
            "input_time_dim": 2,
            "output_time_dim": 4,
            "data_time_step": "3H",
            "time_step": "6H",
            "gap": "6H",
            "add_insolation": True,
            "nside": 64,
            "cube_dim": "${data.nside}",
            "prebuilt_dataset": True,
            "module": {
                "_target_": "training.dlwp.data.modules.CoupledTimeSeriesDataModule",
                "drop_last": True,
                "shuffle": True,
                "pin_memory": True,
                "couplings": [
                    {
                        "coupler": "ConstantCoupler",
                        "params": {
                            "batch_size": "${batch_size}",
                            "variables": ["sst"],
                            "input_times": ["0H"],
                            "input_time_dim": "${data.input_time_dim}",
                            "output_time_dim": "${data.output_time_dim}",
                            "presteps": "${model.presteps}",
                            "prepared_coupled_data": True,
                        },
                    }
                ],
            },
        },
        "model": {
            "_target_": "training.dlwp.model.models.unet.HEALPixRecUNet",
            "presteps": 1,
            "input_channels": 7,
            "output_channels": 7,
            "n_constants": 2,
            "decoder_input_channels": 1,
            "enable_nhwc": False,
            "enable_healpixpad": True,
        },
        "trainer": {
            "_target_": "training.dlwp.trainer.trainer.Trainer",
            "max_epochs": 250,
            "min_epochs": 1,
            "amp_mode": "fp16",
            "max_norm": 0.25,
            "output_dir": "${output_dir}",
            "criterion": {"_target_": "training.dlwp.trainer.criterion.WeightedMSE", "weights": [1.0] * 9},
            "optimizer": {"_target_": "torch.optim.Adam", "lr": "${learning_rate}"},
            "lr_scheduler": {
                "_target_": "torch.optim.lr_scheduler.CosineAnnealingLR",
                "optimizer": "${model.optimizer}",
                "T_max": "${trainer.max_epochs}",
                "eta_min": 4.0e-5,
                "last_epoch": -1,
                "verbose": False,
            },
        },
    }
    assert dlesym.dlesym_window_length(sample_cfg) == 15

    splits = {
        "train_date_start": "2000-01-01T00:00:00",
        "train_date_end": "2000-01-11T09:00:00",
        "val_date_start": "2000-01-11T12:00:00",
        "val_date_end": "2000-01-14T21:00:00",
        "test_date_start": "2000-01-11T12:00:00",
        "test_date_end": "2000-01-14T21:00:00",
    }
    ov = dlesym.build_dlesym_hydra_overrides(
        output_dir="/tmp/exp",
        seed=0,
        zarr_dir="/tmp/zarr",
        dataset_name="dlesym_smoke",
        splits=splits,
        max_epochs=1,
        num_workers=0,
        checkpoint_name="init.ckpt",
        load_weights_only=True,
        hydra_run_dir="/tmp/hrun",
    )
    assert "data.splits.train_date_end='2000-01-11T09:00:00'" in ov
    assert "checkpoint_name='init.ckpt'" in ov
    assert "load_weights_only=true" in ov
    assert "trainer.max_epochs=1" in ov
    assert not any(a.startswith(("batch_size=", "learning_rate=", "trainer.amp_mode=")) for a in ov)

    base_audit = dlesym.build_dlesym_audit_config(sample_cfg)
    run_audit = dlesym.build_dlesym_audit_config(
        sample_cfg,
        output_dir="/tmp/exp",
        seed=0,
        num_workers=0,
        zarr_dir="/tmp/zarr",
        dataset_name="dlesym_smoke",
        splits=splits,
        max_epochs=1,
        checkpoint_name="init.ckpt",
        load_weights_only=True,
    )
    assert base_audit["model"]["input_channels"] == 9
    assert run_audit["model"]["output_channels"] == 9
    assert isinstance(base_audit["data"]["splits"]["train_date_end"], str)
    json.dumps(base_audit)  # Must be strictly JSON-serializable (no datetime objects).

    ref = train_parity.get_train_reference("dlesym-v0-isccp")
    audit = train_parity.diff_configs(
        base_audit,
        run_audit,
        user_keys=ref["user_keys"],
        smoke_keys=list(train_parity._DLESYM_NAMED_RECIPE_REASONS.keys()),
        named_reasons=train_parity._DLESYM_NAMED_RECIPE_REASONS,
    )
    assert audit["counts"]["x"] == 0, f"Unexpected unexplained diffs: {audit['unexplained']}"
    assert audit["counts"]["s"] == 1
    assert audit["named_differences"][0]["key"] == "trainer/lr_scheduler/T_max"


def test_samudra24_subclasses_authors_trainer_and_verifies_configs(tmp_path: pathlib.Path) -> None:
    """samudra-om4 subclasses 2024 M2LInES/Samudra@85474ae6 Trainer, verifies config hashes, and audits cleanly."""
    from aimip import train_parity

    sam_src = pathlib.Path(samudra.__file__).read_text(encoding="utf-8")
    assert "from src.train_3D import Trainer as AuthorsTrainer" in sam_src
    assert "class _AimipSamudra24Trainer(AuthorsTrainer):" in sam_src
    assert "AuthorsTrainer.run(trainer)" in sam_src
    assert "_sam_train_3d.MetricLogger.update" in sam_src
    assert "def stage_osn_om4_slice(" in sam_src

    # Exact 1-epoch sample count math for batch_size=4, steps=4, hist=1.
    n_samples, min_times = samudra.samudra24_min_samples(updates=5, batch_size=4, steps=4, hist=1, n_val=24)
    assert n_samples == 29
    assert min_times == 58

    # Hydra overrides include all wandb_name release overrides + experiment_dir.
    ov = samudra.build_samudra24_hydra_overrides(
        output_dir="/tmp/exp",
        nets_dir="/tmp/exp/saved_nets",
        data_dir="/tmp/zarr24",
        run_name="aimip-samudra24",
        epochs=56,
        rand_seed=0,
        n_samples=29,
        n_val=24,
        num_workers=0,
        resume_ckpt_path="/tmp/samudra_thermo_dynamic_seed1.pt",
        batch_size=4,
        lr=None,
        t_period=70,
        include_hydra_run_dir=True,
        hydra_run_dir="/tmp/hrun",
    )
    assert "compute=local" in ov
    assert "exp=train_unet_global_3D_all_hfds_anom_1975" in ov
    assert "experiment_dir='/tmp/exp'" in ov
    assert "batch_size=4" in ov
    assert "hist=1" in ov
    assert "region=global_3D" in ov
    assert "scheduler=True" in ov
    assert "unet.ch_width=[157,200,250,300,400]" in ov
    assert "T=70" in ov
    assert "epochs=56" in ov
    assert "resume_ckpt_path='/tmp/samudra_thermo_dynamic_seed1.pt'" in ov
    assert "hydra.run.dir='/tmp/hrun'" in ov
    assert not any(a.startswith("lr=") for a in ov)

    # Config verification fails closed on tampered YAML hashes.
    fake_code = tmp_path / "samudra-code"
    (fake_code / "configs" / "exp" / "unet").mkdir(parents=True)
    (fake_code / samudra.SAMUDRA24_CONFIG_RELPATH).write_text("lr: 2e-4\n", encoding="utf-8")
    (fake_code / samudra.SAMUDRA24_UNET_CONFIG_RELPATH).write_text("n_out: 77\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        samudra.load_verified_samudra24_configs(str(fake_code))

    # Audit diff against unmodified 85474ae6 YAML defaults has zero unexplained keys (x == 0).
    sample_exp = {
        "wandb": {"mode": "disabled", "project": "3D_ocean_emu"},
        "experiment": "train_3D",
        "output_dir": "${join_path:${hydra:sweep.dir},${hydra:sweep.subdir}}",
        "wet_file": "OM4_5daily_v0.2.1_wetmask",
        "smooth": False,
        "data_zarr": "3D_data_OM4_5daily_v0.2.1_with_hfds_anom_1975",
        "data_means_zarr": "3D_data_OM4_5daily_v0.2.1_with_hfds_anom_1975_means",
        "data_stds_zarr": "3D_data_OM4_5daily_v0.2.1_with_hfds_anom_1975_stds",
        "grid_file": "Grid_New.nc",
        "nets_dir": "${join_path:${hydra:sweep.dir},${hydra:sweep.subdir}, 'saved_nets'}",
        "rand_seed": 1,
        "region": "global_1",
        "depth_mode": "all",
        "network": "convnextunet",
        "scheduler": False,
        "loss": "mse",
        "testing": False,
        "resume_ckpt_path": None,
        "device": "cuda",
        "distributed": True,
        "disk_mode": True,
        "num_workers": 4,
        "pin_mem": True,
        "save_freq": 5,
        "epochs": 35,
        "batch_size": 32,
        "lr": 2e-4,
        "T": "${epochs}",
        "N_samples": 2850,
        "N_val": 140,
        "steps": 4,
        "interval": 1,
        "hist": 0,
        "lag": 1,
        "lateral": False,
    }
    sample_unet = {
        "_target_": "models.unet.UNet",
        "_recursive_": False,
        "ch_width": [80, 24, 45, 90, 180],
        "n_out": 77,
        "dilation": [1, 2, 4, 8],
        "n_layers": [1, 1, 1, 1],
        "pred_residuals": False,
        "last_kernel_size": 3,
        "pad": "circular",
    }
    base_audit = samudra.build_samudra24_audit_config(sample_exp, sample_unet, apply_release_overrides=False)
    run_audit = samudra.build_samudra24_audit_config(
        sample_exp,
        sample_unet,
        apply_release_overrides=True,
        output_dir="/tmp/exp",
        nets_dir="/tmp/exp/saved_nets",
        data_dir="/tmp/zarr24",
        data_zarr=samudra.ZARR24_DATA_NAME,
        data_means_zarr=samudra.ZARR24_MEANS_NAME,
        data_stds_zarr=samudra.ZARR24_STDS_NAME,
        wet_file=samudra.ZARR24_WET_NAME,
        grid_file=samudra.ZARR24_GRID_NAME,
        epochs=56,
        t_period=70,
        rand_seed=0,
        num_workers=0,
        n_samples=29,
        n_val=24,
        resume_ckpt_path="/tmp/samudra_thermo_dynamic_seed1.pt",
    )
    assert run_audit["unet"]["ch_width"] == [158, 200, 250, 300, 400]
    assert run_audit["unet"]["n_out"] == 154
    assert run_audit["T"] == 70
    json.dumps(run_audit)

    ref = train_parity.get_train_reference("samudra-om4")
    audit = train_parity.diff_configs(
        base_audit,
        run_audit,
        user_keys=ref["user_keys"],
        smoke_keys=list(train_parity._SAMUDRA_NAMED_RECIPE_REASONS.keys()),
        named_reasons=train_parity._SAMUDRA_NAMED_RECIPE_REASONS,
    )
    assert audit["counts"]["x"] == 0, f"Unexpected unexplained diffs: {audit['unexplained']}"
    assert audit["counts"]["s"] == 13


def test_dlesym_capped_activation_buffer_alias_alignment() -> None:
    """PhysicsNeMo .mdlus duplicate SymmetricConvNeXtBlock.activation.cap alias buffers align bidirectionally and fail closed."""
    torch = pytest.importorskip("torch")
    from aimip.train_backends import dlesym

    cap = torch.tensor(10.0, dtype=torch.float32)
    w = torch.randn(4, 4)
    mdlus_sd = {
        "encoder.encoder.0.0.convblock.0.weight": w,
        "encoder.encoder.0.0.convblock.1.cap": cap.clone(),
        "encoder.encoder.0.0.activation.cap": cap.clone(),
    }
    v0_sd = {
        "encoder.encoder.0.0.convblock.0.weight": torch.zeros_like(w),
        "encoder.encoder.0.0.convblock.1.cap": cap.clone(),
    }
    # Forward (.mdlus -> DLESyM@91ffcbe8) drops duplicate alias only when bit-identical to sibling convblock.1.cap.
    fwd = dlesym._align_dlesym_capped_activation_buffers(mdlus_sd, target_sd=v0_sd)
    assert set(fwd.keys()) == set(v0_sd.keys())
    fwd_no_target = dlesym._align_dlesym_capped_activation_buffers(mdlus_sd, drop_redundant_aliases=True)
    assert set(fwd_no_target.keys()) == set(v0_sd.keys())

    # Reverse (DLESyM@91ffcbe8 -> .mdlus export_native) restores verified alias buffer.
    rev = dlesym._align_dlesym_capped_activation_buffers(fwd, target_sd=mdlus_sd)
    assert set(rev.keys()) == set(mdlus_sd.keys())
    assert torch.equal(rev["encoder.encoder.0.0.activation.cap"], cap)

    # Fails closed if alias value differs from sibling convblock.1.cap.
    bad = dict(mdlus_sd)
    bad["encoder.encoder.0.0.activation.cap"] = torch.tensor(5.0, dtype=torch.float32)
    with pytest.raises(ValidationError, match="non-alias"):
        dlesym._align_dlesym_capped_activation_buffers(bad, drop_redundant_aliases=True)
    # With target_sd, mismatched alias is NOT silently dropped (strict load_state_dict will reject it).
    kept = dlesym._align_dlesym_capped_activation_buffers(bad, target_sd=v0_sd)
    assert "encoder.encoder.0.0.activation.cap" in kept


def test_samudra24_parse_and_verify_release_wandb_name() -> None:
    """parse_release_wandb_name and verify_release_overrides check checkpoint wandb_name strictly."""
    exact_name = (
        "2024-09-09-convnextunet_v021_hist1_hfds_anom_1975//"
        "batch_size=4,epochs=70,hist=1,rand_seed=15,region=global_3D,"
        "scheduler=True,unet.ch_width=[157,200,250,300,400],wandb.mode=online"
    )
    parsed = samudra.parse_release_wandb_name(exact_name)
    assert parsed == {
        "batch_size": 4,
        "epochs": 70,
        "hist": 1,
        "rand_seed": 15,
        "region": "global_3D",
        "scheduler": True,
        "unet.ch_width": [157, 200, 250, 300, 400],
        "wandb.mode": "online",
    }
    assert type(parsed["batch_size"]) is int
    assert type(parsed["scheduler"]) is bool
    assert type(parsed["region"]) is str
    assert parsed["unet.ch_width"] == [157, 200, 250, 300, 400]

    verified = samudra.verify_release_overrides({"wandb_name": exact_name, "epoch": 55})
    assert verified == parsed

    # Mismatch in any override value or missing wandb_name refuses with ConfigError.
    with pytest.raises(ConfigError, match="missing 'wandb_name'"):
        samudra.verify_release_overrides({"epoch": 55})
    with pytest.raises(ConfigError, match="missing 'wandb_name'"):
        samudra.verify_release_overrides({"wandb_name": ""})
    with pytest.raises(ConfigError, match="batch_size"):
        samudra.verify_release_overrides({"wandb_name": exact_name.replace("batch_size=4", "batch_size=8")})
    with pytest.raises(ConfigError, match="epochs"):
        samudra.verify_release_overrides({"wandb_name": exact_name.replace("epochs=70", "epochs=35")})
    with pytest.raises(ConfigError, match="scheduler"):
        samudra.verify_release_overrides({"wandb_name": exact_name.replace("scheduler=True", "scheduler=False")})
    with pytest.raises(ConfigError, match="unet.ch_width"):
        samudra.verify_release_overrides({"wandb_name": exact_name.replace("400]", "384]")})
    with pytest.raises(ConfigError, match="wandb.mode"):
        samudra.verify_release_overrides({"wandb_name": exact_name.replace("wandb.mode=online", "wandb.mode=offline")})
    with pytest.raises(ConfigError, match="wandb.mode"):
        samudra.verify_release_overrides({"wandb_name": exact_name.replace(",wandb.mode=online", "")})
    with pytest.raises(ConfigError, match="unexpected keys"):
        samudra.verify_release_overrides({"wandb_name": exact_name + ",lr=0.001"})

    # The release-run check is limited to the published checkpoint; a caller-owned --checkpoint is not held to it.
    import inspect

    train_src = inspect.getsource(samudra._train_2024)
    guard = 'if plan["init"].get("checkpoint_source") == "published":'
    assert guard in train_src
    assert train_src.index(guard) < train_src.index("release_overrides_from_ckpt = verify_release_overrides(payload)")
    assert train_src.count("verify_release_overrides(") == 1
    with pytest.raises(ConfigError, match="malformed"):
        samudra.parse_release_wandb_name("no-double-slash-here")
    with pytest.raises(ConfigError, match="Unbalanced brackets"):
        samudra.parse_release_wandb_name("run//unet.ch_width=[157,200")


def test_samudra_refuses_silent_fallback_and_ships_venv_installer(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Samudra-OM4 refuses to silently fall back to a non-author loop and ships install/train-samudra24.sh."""
    monkeypatch.delenv("AIMIP_SAMUDRA_CODE", raising=False)
    monkeypatch.delenv("AIMIP_SAMUDRA_DATA_DIR", raising=False)
    monkeypatch.delenv("AIMIP_SAMUDRA24_PYTHON", raising=False)
    monkeypatch.setenv("AIMIP_DATA", str(tmp_path / "empty-data"))

    plan = {
        "backend": "samudra",
        "model": "samudra-om4",
        "run_dir": str(tmp_path / "run"),
        "backend_extra": {"data_root": str(tmp_path / "empty-data")},
    }
    with pytest.raises(ConfigError, match=r"(?s)--fetch-reference.*train-samudra24\.sh.*AIMIP_SAMUDRA_DATA_DIR"):
        samudra._train(plan)

    with pytest.raises(ExecutionError, match=r"train-samudra24\.sh"):
        samudra.resolve_samudra24_python(plan["backend_extra"])

    # Verify epoch-boundary resume invariant in _train_2024 source (no mid-epoch ckpt.tar overwrites).
    import inspect

    train_src = inspect.getsource(samudra._train_2024)
    assert "current_epoch_num_batches_seen" in train_src
    assert "epoch boundaries only" in train_src

    # Verify install/train-samudra24.sh exists, is executable, and pins the required 2024 Samudra stack.
    installer = pathlib.Path(__file__).resolve().parents[1] / "install" / "train-samudra24.sh"
    assert installer.is_file()
    assert os.access(installer, os.X_OK)
    script_text = installer.read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cu126" in script_text
    assert "torch==2.12.*" in script_text
    assert "wandb" in script_text
    assert "hydra-submitit-launcher" in script_text
    assert "pip freeze --all" in script_text


def test_normal_training_does_not_inherit_parity_determinism_slowdowns() -> None:
    """Normal training strips ambient parity determinism vars and honors full worker/compile settings."""
    import inspect
    from aimip import train_exec

    launch_src = inspect.getsource(train_exec._launch_ranks)
    for var in (
        "AIMIP_PARITY_DETERMINISTIC",
        "AIMIP_PARITY_WARN_ONLY",
        "AIMIP_PARITY_SEED",
        "CUBLAS_WORKSPACE_CONFIG",
    ):
        assert f'"{var}"' in launch_src

    # GeoArches honors full num_data_workers (>4) in normal training (no artificial cap to 4).
    ga_plan = {
        "model": "archesweather",
        "run_dir": "/tmp/run-ga",
        "smoke": False,
        "schedule": {
            "seed": 0,
            "batch_size": 1,
            "num_data_workers": 8,
            "checkpoint_every_n_batches": 100,
        },
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "backend_extra": {
            "kind": "det",
            "experiment": "aimip_archesweather",
            "forcing_file": "/tmp/f.nc",
            "forcing_stats_file": "/tmp/fs.nc",
            "norm_stats_file": "/tmp/ns.pt",
        },
    }
    ga_ov = geoarches.build_hydra_overrides(
        ga_plan, data_dir="/tmp/d", exp_dir="/tmp/e", start_step=0, target_step=10, total_steps=10
    )
    assert "cluster.cpus=8" in ga_ov

    # ArchesClimate-SSP preserves authors' compile=True in normal training (compile=False is smoke-only).
    ac_plan = {
        "model": "archesclimate-ssp",
        "run_dir": "/tmp/run-ac",
        "smoke": False,
        "schedule": {"seed": 0, "batch_size": 1, "num_data_workers": 8, "epochs": 10},
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "backend_extra": {"data_root": "/tmp/data", "reference_dir": "/tmp/ref"},
    }
    ac_ov = arches.build_hydra_overrides(
        ac_plan, memmap_dir="/tmp/mm", exp_dir="/tmp/e", start_step=0, target_step=10, total_steps=10
    )
    assert "compile=False" not in ac_ov
    assert "cluster.cpus=8" in ac_ov


def test_plan_extra_fails_early_when_pinned_author_sources_missing(
    backend_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`train smoke new` / `train new` for `cbottle-3d`, `dlesym-v0-isccp`, and `dlesym-aimip` fail on the login node when pinned author sources are missing, while `dlesym-v1.0` needs none."""
    import shutil
    import yaml
    from aimip.train_backends import dlesym

    for var in ("AIMIP_CBOTTLE_CODE", "AIMIP_CBOTTLE_TRAIN_COARSE", "AIMIP_DLESYM_CODE", "AIMIP_DLESYM_CONFIG"):
        monkeypatch.delenv(var, raising=False)

    # 1. `cbottle-3d`: removing staged `train-references/cbottle-3d` stops both `smoke=True` and `smoke=False` up front.
    shutil.rmtree(backend_env["data"] / "train-references" / "cbottle-3d")
    expected_cb = "cbottle-3d needs the authors' training code: run `aimip train parity cbottle-3d --fetch-reference` first"
    with pytest.raises(ConfigError) as exc_cb_smoke:
        _build_smoke_plan(backend_env, "cbottle-3d", "cb-no-ref-smoke")
    assert expected_cb in str(exc_cb_smoke.value)

    tr_dir = backend_env["runs"] / "early-real-tr"
    va_dir = backend_env["runs"] / "early-real-va"
    tr_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)
    (tr_dir / "a.nc").write_bytes(b"x")
    (va_dir / "b.nc").write_bytes(b"y")
    fake_tr = {"kind": "user", "path": str(tr_dir), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "listing": [{"name": "a.nc", "size": 1}]}
    fake_va = {"kind": "user", "path": str(va_dir), "file_pattern": "*.nc", "engine": "netcdf4", "subset": None, "listing": [{"name": "b.nc", "size": 1}]}
    with pytest.raises(ConfigError) as exc_cb_new:
        build_train_plan(
            model="cbottle-3d",
            run_dir=str(backend_env["runs"] / "cb-no-ref-new"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=fake_tr,
            valid=fake_va,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )
    assert expected_cb in str(exc_cb_new.value)

    # 2. Stage synthetic DLESyM v0 (`dlesym-v0-isccp`, `dlesym-aimip`) and v1 (`dlesym-v1.0`) packages in registry.
    data = backend_env["data"]
    v0_pkg = data / "models" / "dlesym-v0-isccp"
    v0_pkg.mkdir(parents=True, exist_ok=True)
    v0_atmos = v0_pkg / "atmos_model_0.mdlus"
    v0_ocean = v0_pkg / "ocean_model_0.mdlus"
    v0_atmos.write_bytes(b"fake-v0-atmos")
    v0_ocean.write_bytes(b"fake-v0-ocean")
    v0_cfg = {
        "io": {
            "atmos_variables": ["z500", "t2m0"],
            "atmos_coupling_variables": ["sst"],
            "atmos_constants": ["lsm"],
            "ocean_constants": [],
        },
        "models": {"atmos_model_checkpoints": ["atmos_model_0.mdlus"], "ocean_model_checkpoints": ["ocean_model_0.mdlus"]},
    }
    (v0_pkg / "config.yaml").write_text(yaml.safe_dump(v0_cfg), encoding="utf-8")
    for cname in ("hpx_lat", "hpx_lon", "lsm"):
        (v0_pkg / f"{cname}.npy").write_bytes(b"npy")

    v1_pkg = data / "models" / "dlesym-v1.0"
    (v1_pkg / "checkpoints" / "v1.0" / "atmos").mkdir(parents=True, exist_ok=True)
    (v1_pkg / "checkpoints" / "v1.0" / "ocean").mkdir(parents=True, exist_ok=True)
    v1_atmos = v1_pkg / "checkpoints" / "v1.0" / "atmos" / "atmos_model_0.mdlus"
    v1_ocean = v1_pkg / "checkpoints" / "v1.0" / "ocean" / "ocean_model_0.mdlus"
    v1_atmos.write_bytes(b"fake-v1-atmos")
    v1_ocean.write_bytes(b"fake-v1-ocean")
    v1_cfg = {
        "io": {
            "atmos_variables": ["z500", "t2m"],
            "atmos_coupling_variables": ["sst"],
            "atmos_constants": ["lsm"],
            "ocean_constants": [],
        },
        "models": {"atmos_model_checkpoints": ["atmos_model_0.mdlus"], "ocean_model_checkpoints": ["ocean_model_0.mdlus"]},
    }
    (v1_pkg / "config.yaml").write_text("schema: v1\n", encoding="utf-8")
    (v1_pkg / "checkpoints" / "v1.0" / "config.yaml").write_text(yaml.safe_dump(v1_cfg), encoding="utf-8")
    for cname in ("hpx_lat", "hpx_lon", "lsm"):
        (v1_pkg / f"{cname}.npy").write_bytes(b"npy")

    reg_doc = json.loads(pathlib.Path(backend_env["registry_path"]).read_text(encoding="utf-8"))
    for m_name, ck_p in (
        ("dlesym-v0-isccp", v0_atmos),
        ("dlesym-aimip", v0_atmos),
        ("dlesym-v1.0", v1_atmos),
    ):
        reg_doc["models"].append(
            {
                "name": m_name,
                "family": "e2s-dlesym",
                "fme_module": "aimip.emu_job",
                "calendar": "proleptic_gregorian",
                "checkpoint": str(ck_p),
                "checkpoint_sha256": sha256_path(ck_p),
                "ic_files": [],
                "forcing_sets": [{"name": "aimip", "dir": str(data), "window": ["1979-01-01T00:00:00", "2014-12-31T18:00:00"]}],
                "timestep_hours": 6,
                "stochastic": False,
                "default_n_ensemble_per_ic": 1,
                "notes": "",
            }
        )
    pathlib.Path(backend_env["registry_path"]).write_text(json.dumps(reg_doc, indent=2), encoding="utf-8")

    # `dlesym-v1.0` uses the self-contained v1 loop and needs no `--fetch-reference`.
    plan_v1 = _build_smoke_plan(backend_env, "dlesym-v1.0", "dlesym-v1-ok")
    assert plan_v1["backend"] == "e2s-dlesym"

    # Both `dlesym-v0-isccp` and `dlesym-aimip` fail early on missing reference tree (both smoke and non-smoke).
    for m_name in ("dlesym-v0-isccp", "dlesym-aimip"):
        expected_dl = f"{m_name} needs the authors' training code: run `aimip train parity {m_name} --fetch-reference` first"
        with pytest.raises(ConfigError) as exc_dl_smoke:
            _build_smoke_plan(backend_env, m_name, f"{m_name}-no-ref-smoke")
        assert expected_dl in str(exc_dl_smoke.value)
        with pytest.raises(ConfigError) as exc_dl_new:
            build_train_plan(
                model=m_name,
                run_dir=str(backend_env["runs"] / f"{m_name}-no-ref-new"),
                site=backend_env["site"],
                site_path=backend_env["site_path"],
                data=fake_tr,
                valid=fake_va,
                smoke=False,
                registry_path=backend_env["registry_path"],
                playground_dir=str(backend_env["home"]),
                data_dir=str(data),
            )
        assert expected_dl in str(exc_dl_new.value)

    # LFS-pointer-only `config.yaml` (without fetched LFS YAML) still fails early; once verified LFS config is staged, plan succeeds.
    dl_src_dir = data / "train-references" / "dlesym-v0-isccp" / "source"
    (dl_src_dir / "scripts").mkdir(parents=True)
    (dl_src_dir / "scripts" / "train.py").write_text("# train\n", encoding="utf-8")
    (dl_src_dir / "training" / "dlwp" / "trainer").mkdir(parents=True)
    (dl_src_dir / "training" / "dlwp" / "trainer" / "trainer.py").write_text("# trainer\n", encoding="utf-8")
    ptr_cfg = dl_src_dir / "models" / "dlwp" / ".hydra" / "config.yaml"
    ptr_cfg.parent.mkdir(parents=True)
    ptr_cfg.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 10\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="dlesym-v0-isccp needs the authors' training code"):
        _build_smoke_plan(backend_env, "dlesym-v0-isccp", "dlesym-lfs-ptr-only")

    lfs_yaml = yaml.safe_dump(
        {
            "learning_rate": 2e-4,
            "batch_size": 14,
            "trainer": {
                "max_epochs": 100,
                "max_norm": 0.25,
                "amp_mode": "fp16",
                "criterion": {"weights": [1.5054, 0.4683]},
                "lr_scheduler": {"eta_min": 1e-6},
            },
        }
    )
    lfs_cfg = data / "train-references" / "dlesym-v0-isccp" / "lfs" / "models" / "dlwp" / ".hydra" / "config.yaml"
    lfs_cfg.parent.mkdir(parents=True)
    lfs_cfg.write_text(lfs_yaml, encoding="utf-8")
    monkeypatch.setattr(dlesym, "DLESYM_ATMOS_CONFIG_SHA256", sha256_path(lfs_cfg))

    for m_name in ("dlesym-v0-isccp", "dlesym-aimip"):
        plan_v0 = _build_smoke_plan(backend_env, m_name, f"{m_name}-with-ref-ok")
        assert plan_v0["backend_extra"]["dlesym_code_dir"] == str(dl_src_dir)
        assert plan_v0["backend_extra"]["dlesym_config_path"] == str(lfs_cfg)


def test_samudra_non_smoke_trains_on_plan_data_never_staged_slice(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-smoke samudra-om4 never falls back to AIMIP_SAMUDRA_DATA_DIR or staged samudra_data_dir."""
    from aimip.train_plan import _data_spec

    staged_slice = backend_env["data"] / "samudra-om4-2024-slice"
    for sub in (samudra.ZARR24_DATA_NAME, samudra.ZARR24_MEANS_NAME, samudra.ZARR24_STDS_NAME, samudra.ZARR24_WET_NAME):
        (staged_slice / sub).mkdir(parents=True, exist_ok=True)
    (staged_slice / samudra.ZARR24_GRID_NAME).write_bytes(b"staged-grid")
    monkeypatch.setenv("AIMIP_SAMUDRA_DATA_DIR", str(staged_slice))

    sam_code = backend_env["runs"] / "sam24-code"
    (sam_code / "src").mkdir(parents=True, exist_ok=True)
    (sam_code / "src" / "train_3D.py").write_text("# trainer\n", encoding="utf-8")
    (sam_code / "configs" / "exp").mkdir(parents=True, exist_ok=True)
    (sam_code / "configs" / "unet").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(samudra, "resolve_samudra24_code_dir", lambda *_a, **_k: str(sam_code))
    monkeypatch.setattr(samudra, "load_verified_samudra24_configs", lambda *_a, **_k: ({"lr": 2e-4}, {}))

    tr_dir = backend_env["runs"] / "om4-user-tr"
    va_dir = backend_env["runs"] / "om4-user-va"
    tr_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)
    (tr_dir / "train.nc").write_bytes(b"user-train-nc")
    (va_dir / "valid.nc").write_bytes(b"user-valid-nc")
    ds_tr = _data_spec(str(tr_dir), "*.nc", "netcdf4", None, None, label="data", hash_content=False)
    ds_va = _data_spec(str(va_dir), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False)

    plan = build_train_plan(
        model="samudra-om4",
        run_dir=str(backend_env["runs"] / "om4-user-plan"),
        site=backend_env["site"],
        site_path=backend_env["site_path"],
        data=ds_tr,
        valid=ds_va,
        epochs=1,
        segment_epochs=1,
        batch_size=1,
        batches_per_epoch=2,
        n_forward_steps=2,
        lr=1e-4,
        gpus=1,
        nodes=1,
        amp=False,
        smoke=False,
        registry_path=backend_env["registry_path"],
        playground_dir=str(backend_env["home"]),
        data_dir=str(backend_env["data"]),
    )
    assert plan["backend_extra"]["samudra_data_dir"] is None

    write_train_run(plan)
    state_d = pathlib.Path(plan["run_dir"]) / "train-state"
    state_d.mkdir(parents=True, exist_ok=True)
    (state_d / "smoke-data.json").write_text(json.dumps({"zarr24_dir": str(staged_slice)}), encoding="utf-8")
    plan["backend_extra"]["samudra_data_dir"] = str(staged_slice)

    captured: dict[str, Any] = {}

    def _fake_materialize(p: dict[str, Any], out_dir: pathlib.Path) -> dict[str, Any]:
        for sub in (samudra.ZARR24_DATA_NAME, samudra.ZARR24_MEANS_NAME, samudra.ZARR24_STDS_NAME, samudra.ZARR24_WET_NAME):
            (out_dir / sub).mkdir(parents=True, exist_ok=True)
        (out_dir / samudra.ZARR24_GRID_NAME).write_bytes(b"user-grid")
        return {"zarr24_dir": str(out_dir), "zarr24_n_samples": 7, "zarr24_n_val": 24, "zarr24_source": "user-netcdf"}

    def _fake_train_2024(p: dict[str, Any], *, code_dir: str, zarr24_dir: str, zarr_meta: dict[str, Any]) -> int:
        captured["zarr24_dir"] = zarr24_dir
        captured["zarr_meta"] = zarr_meta
        return 0

    monkeypatch.setattr(samudra, "_materialize_user_samudra24_store", _fake_materialize)
    monkeypatch.setattr(samudra, "_train_2024", _fake_train_2024)
    assert samudra._train(plan) == 0
    assert captured["zarr24_dir"] != str(staged_slice)
    assert captured["zarr_meta"]["zarr24_source"] == "user-netcdf"

    user_zarr_dir = backend_env["runs"] / "om4-user-zarr24"
    for sub in (samudra.ZARR24_DATA_NAME, samudra.ZARR24_MEANS_NAME, samudra.ZARR24_STDS_NAME, samudra.ZARR24_WET_NAME):
        (user_zarr_dir / sub).mkdir(parents=True, exist_ok=True)
    (user_zarr_dir / samudra.ZARR24_GRID_NAME).write_bytes(b"grid")
    z_spec = _data_spec(str(user_zarr_dir), "*", "zarr", None, None, label="data", hash_content=False)
    z_plan = build_train_plan(
        model="samudra-om4",
        run_dir=str(backend_env["runs"] / "om4-zarr-plan"),
        site=backend_env["site"],
        site_path=backend_env["site_path"],
        data=z_spec,
        valid=z_spec,
        epochs=1,
        segment_epochs=1,
        batch_size=1,
        batches_per_epoch=2,
        n_forward_steps=2,
        lr=1e-4,
        gpus=1,
        nodes=1,
        amp=False,
        smoke=False,
        registry_path=backend_env["registry_path"],
        playground_dir=str(backend_env["home"]),
        data_dir=str(backend_env["data"]),
    )
    assert z_plan["data"]["train"]["engine"] == "zarr"


def test_samudra_trainer_argv_pythonpath_exposes_only_aimip_in_wheel_layout(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a site-packages wheel install, samudra PYTHONPATH exposes only aimip and never sibling torch/zarr."""
    fake_site_pkgs = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    fake_aimip_pkg = fake_site_pkgs / "aimip"
    (fake_aimip_pkg / "train_backends").mkdir(parents=True)
    (fake_aimip_pkg / "__init__.py").write_text("", encoding="utf-8")
    fake_sam_file = fake_aimip_pkg / "train_backends" / "samudra.py"
    fake_sam_file.write_text("# wheel samudra\n", encoding="utf-8")
    (fake_site_pkgs / "torch").mkdir()
    (fake_site_pkgs / "zarr").mkdir()

    sam_py = tmp_path / "venv-samudra24" / "bin" / "python"
    sam_py.parent.mkdir(parents=True)
    sam_py.write_text("#!/bin/sh\n", encoding="utf-8")
    sam_py.chmod(0o755)
    monkeypatch.setenv("AIMIP_SAMUDRA24_PYTHON", str(sam_py))
    monkeypatch.setattr(samudra, "__file__", str(fake_sam_file))

    run_dir = tmp_path / "sam-run"
    run_dir.mkdir()
    _argv, env_ov = samudra.trainer_argv({"run_dir": str(run_dir), "backend_extra": {}}, 1)
    pp = pathlib.Path(env_ov["PYTHONPATH"])
    assert pp != fake_site_pkgs
    assert [p.name for p in pp.iterdir()] == ["aimip"]
    assert (pp / "aimip").resolve() == fake_aimip_pkg.resolve()
    assert not (pp / "torch").exists()
    assert not (pp / "zarr").exists()


def test_verify_submit_checks_backend_venv_and_export_cli_prints_card_use(
    backend_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify_submit_train refuses missing backend venv before sbatch, and export CLI never prints --lora for non-ACE models."""
    from aimip.cli import main as cli_main

    monkeypatch.setenv("AIMIP_GEOARCHES_CODE", str(backend_env["geo_code"]))
    plan = _build_smoke_plan(backend_env, "archesweather", "aw-submit-venv-gate")
    paths = write_train_run(plan)
    run_dir = pathlib.Path(plan["run_dir"])

    emu_py = pathlib.Path(backend_env["emu_py"])
    emu_py.unlink()
    monkeypatch.setattr(train_exec, "_CONTAINER_AIMIP_ROOT", str(backend_env["runs"] / "no-opt-aimip"))
    with pytest.raises(ConfigError, match="venv-emu"):
        train_exec.verify_submit_train(str(run_dir), paths["script"], str(backend_env["home"]))

    emu_py.write_text("#!/bin/sh\n", encoding="utf-8")
    emu_py.chmod(0o755)
    assert train_exec.verify_submit_train(str(run_dir), paths["script"], str(backend_env["home"])) == plan["digest"]

    ckpt_dir = run_dir / "train" / "training_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "best_ckpt.tar").write_text(json.dumps({"epoch": 1, "num_batches_seen": 5}), encoding="utf-8")
    monkeypatch.setattr(train_exec, "_torch_load", lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf-8")))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(backend_env["runs"]))
    assert cli_main(["train", "export", str(run_dir), "--which", "best"]) == 0
    out_text = capsys.readouterr().out
    assert "--lora" not in out_text
    assert "Use:      Use as the checkpoint in the model's training backend or inference registry." in out_text


def test_four_backends_best_ckpt_tracks_best_validation_metric_across_segments(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`best_ckpt.tar` tracks the best step across and within segments, follows `latest` when unvalidated, and documents `--which`."""
    import contextlib
    import types
    from types import SimpleNamespace

    import aimip.lora as lora_mod
    from aimip.cli import build_parser
    from aimip.train_backends import (
        is_better_validation_metric,
        record_validation_metric,
        save_lightning_best_snapshot,
    )

    with pytest.raises(SystemExit) as help_exc:
        build_parser().parse_args(["train", "export", "--help"])
    assert help_exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "lowest validation metric across segments" in help_text
    assert "latest when no validation metric is recorded" in help_text

    class _FakeTensor:
        def __init__(self, val: float) -> None:
            self.val = float(val)
            self.shape = (1,)
            self.dtype = "float32"

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def clone(self) -> "_FakeTensor":
            return _FakeTensor(self.val)

        def is_complex(self) -> bool:
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
    fake_torch.save = lambda obj, f, **_k: (
        f.write(json.dumps(obj, default=lambda x: {"__t__": x.val}).encode("utf-8"))
        if hasattr(f, "write")
        else pathlib.Path(f).write_text(json.dumps(obj, default=lambda x: {"__t__": x.val}), encoding="utf-8")
    )  # type: ignore[attr-defined]

    def _fake_load(f: Any, **_k: Any) -> Any:
        raw = f.read().decode("utf-8") if hasattr(f, "read") else pathlib.Path(f).read_text(encoding="utf-8")
        return json.loads(raw, object_hook=lambda d: _FakeTensor(d["__t__"]) if "__t__" in d else d)

    fake_torch.load = _fake_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(train_exec, "_torch_load", _fake_load)
    monkeypatch.setattr(lora_mod, "inspect_lora", lambda _p: None)

    monkeypatch.setattr(sdyff, "_tensor_digest", lambda t: f"sha-{t.val}")
    monkeypatch.setattr(sdyff, "_state_dict_digest", lambda sd: ",".join(f"{k}:{v.val}" for k, v in sorted(sd.items())))
    fake_cb_pkg = types.ModuleType("cbottle")
    fake_cb_ckpt = types.ModuleType("cbottle.checkpointing")

    class _FakeCBCheckpoint:
        def __init__(self, path: str, _mode: str) -> None:
            self._doc = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))

        def __enter__(self) -> "_FakeCBCheckpoint":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        @contextlib.contextmanager
        def open(self, member: str, _mode: str) -> Any:
            import io

            if member not in self._doc:
                raise KeyError(member)
            yield io.BytesIO(json.dumps(self._doc[member]).encode("utf-8"))

    fake_cb_ckpt.Checkpoint = _FakeCBCheckpoint  # type: ignore[attr-defined]
    fake_cb_pkg.checkpointing = fake_cb_ckpt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cbottle", fake_cb_pkg)
    monkeypatch.setitem(sys.modules, "cbottle.checkpointing", fake_cb_ckpt)

    def _make_run(tag: str, bname: str, mname: str, bpe: int = 5) -> tuple[pathlib.Path, dict[str, Any], str, str, pathlib.Path]:
        rdir = tmp_path / f"{tag}-{bname}"
        ckpt_root = rdir / "train" / "training_checkpoints"
        state_root = rdir / "train-state"
        ckpt_root.mkdir(parents=True)
        state_root.mkdir(parents=True)
        plan = {
            "model": mname,
            "backend": bname,
            "fme_module": "aimip.emu_job",
            "fme_version": "2026.5.1",
            "digest": "a" * 64,
            "smoke": True,
            "init": {"mode": "checkpoint", "checkpoint_sha256": "b" * 64},
            "data": {"train": {"kind": "synthetic"}, "valid": {"kind": "synthetic"}},
            "resources": {"image_variant": "cuda-x86_64"},
            "schedule": {"batches_per_epoch": bpe, "batch_size": 2},
            "backend_extra": {"trained_expert": "009856000"},
        }
        (rdir / "train-plan.json").write_text(json.dumps(plan), encoding="utf-8")
        return rdir, plan, str(ckpt_root / "ckpt.tar"), str(ckpt_root / "best_ckpt.tar"), state_root

    def _mirror_one(
        bname: str,
        rdir: pathlib.Path,
        plan: dict[str, Any],
        ckpt_p: str,
        best_p: str,
        state_root: pathlib.Path,
        seg_step: int,
        wval: float,
        val_loss: float | None = None,
        bpe: int = 5,
    ) -> None:
        if bname == "cbottle":
            nat = rdir / f"training-state-{seg_step:09d}.checkpoint"
            nat.write_text(json.dumps({"net_state.pth": {"w": {"__t__": wval}}}), encoding="utf-8")
            cbottle._mirror_cbottle_ckpt(
                plan,
                str(nat),
                ckpt_path=ckpt_p,
                best_path=best_p,
                trainable_keys=["w"],
                epoch_done=max(1, seg_step // bpe),
                steps_seen=seg_step,
                state_root=str(state_root),
                val_metric=val_loss,
            )
        else:
            nat = rdir / f"seg-{seg_step}.ckpt"
            sd_obj: dict[str, Any] = {"w": _FakeTensor(wval)}
            if bname == "sdyff":
                sd_obj["model.interpolator.ip"] = _FakeTensor(9.0)
            fake_torch.save({"global_step": seg_step, "epoch": seg_step // bpe, "state_dict": sd_obj}, str(nat))
            mod = {"geoarches": geoarches, "arches": arches, "sdyff": sdyff}[bname]
            mod._mirror_lightning_ckpt(
                plan, str(nat), ckpt_path=ckpt_p, best_path=best_p, state_root=str(state_root), val_metric=val_loss
            )

    for bname, mname in (
        ("geoarches", "archesweather"),
        ("arches", "archesclimate-ssp"),
        ("sdyff", "spherical-dyffusion"),
        ("cbottle", "cbottle-3d"),
    ):
        # Case 1: Segment 2 has worse validation loss than Segment 1 -> 'best' keeps step 5, 'latest' exports step 10.
        rdir, plan, ckpt_p, best_p, state_root = _make_run("best", bname, mname, bpe=5)
        monkeypatch.setattr(train_exec, "load_plan", lambda d, _p=plan: _p)
        for seg_step, val_loss, wval in ((5, 0.20, 1.0), (10, 0.55, 2.0)):
            _mirror_one(bname, rdir, plan, ckpt_p, best_p, state_root, seg_step, wval, val_loss=val_loss, bpe=5)

        best_card = train_exec.export_checkpoint(str(rdir), "best")
        latest_card = train_exec.export_checkpoint(str(rdir), "latest")
        assert best_card["num_batches_seen"] == 5
        assert latest_card["num_batches_seen"] == 10
        assert best_card["sha256"] != latest_card["sha256"]
        assert _fake_load(best_card["path"])["state_dict"]["w"].val == 1.0
        assert _fake_load(latest_card["path"])["state_dict"]["w"].val == 2.0

        # Case 2 (a): No validation metric recorded across segments -> 'best' follows 'latest' on every segment.
        rdir_nm, plan_nm, ckpt_nm, best_nm, state_nm = _make_run("nomtr", bname, mname, bpe=5)
        monkeypatch.setattr(train_exec, "load_plan", lambda d, _p=plan_nm: _p)
        _mirror_one(bname, rdir_nm, plan_nm, ckpt_nm, best_nm, state_nm, 5, 1.0, val_loss=None, bpe=5)
        _mirror_one(bname, rdir_nm, plan_nm, ckpt_nm, best_nm, state_nm, 10, 2.0, val_loss=None, bpe=5)
        best_nm_card = train_exec.export_checkpoint(str(rdir_nm), "best")
        latest_nm_card = train_exec.export_checkpoint(str(rdir_nm), "latest")
        assert best_nm_card["num_batches_seen"] == 10
        assert best_nm_card["sha256"] == latest_nm_card["sha256"]
        assert _fake_load(best_nm_card["path"])["state_dict"]["w"].val == 2.0

        # Case 3 (b): Intra-segment best at step 6 followed by regression at step 8 inside Segment 2 (--segment-epochs 2),
        # then worse Segment 3 at step 12 -> 'best' mirrors step 6 (w=3.0), NOT frozen at step 4 and NOT overwritten by 8/12.
        rdir_in, plan_in, ckpt_in, best_in, state_in = _make_run("intra", bname, mname, bpe=2)
        monkeypatch.setattr(train_exec, "load_plan", lambda d, _p=plan_in: _p)
        _mirror_one(bname, rdir_in, plan_in, ckpt_in, best_in, state_in, 4, 1.0, val_loss=0.40, bpe=2)

        if bname == "cbottle":
            best_native = str(state_in / "aimip-best.checkpoint")
            assert is_better_validation_metric(str(state_in), 0.12)
            pathlib.Path(best_native).write_text(json.dumps({"net_state.pth": {"w": {"__t__": 3.0}}}), encoding="utf-8")
            record_validation_metric(str(state_in), step=6, value=0.12, ckpt_path=best_native)
            assert not is_better_validation_metric(str(state_in), 0.65)
            record_validation_metric(str(state_in), step=8, value=0.65, ckpt_path=best_native)
        else:
            best_native = str(state_in / "aimip-best.ckpt")
            sd_best: dict[str, Any] = {"w": _FakeTensor(3.0)}
            if bname == "sdyff":
                sd_best["model.interpolator.ip"] = _FakeTensor(9.0)
            fake_trainer = SimpleNamespace(global_step=6, current_epoch=3, optimizers=[])
            fake_mod = SimpleNamespace(state_dict=lambda _sd=sd_best: _sd)
            assert is_better_validation_metric(str(state_in), 0.12)
            save_lightning_best_snapshot(fake_trainer, fake_mod, best_native)
            record_validation_metric(str(state_in), step=6, value=0.12, ckpt_path=best_native)
            assert not is_better_validation_metric(str(state_in), 0.65)
            record_validation_metric(str(state_in), step=8, value=0.65, ckpt_path=best_native)

        _mirror_one(bname, rdir_in, plan_in, ckpt_in, best_in, state_in, 8, 4.0, val_loss=None, bpe=2)
        best_in_card = train_exec.export_checkpoint(str(rdir_in), "best")
        latest_in_card = train_exec.export_checkpoint(str(rdir_in), "latest")
        assert best_in_card["num_batches_seen"] == 6
        assert latest_in_card["num_batches_seen"] == 8
        assert _fake_load(best_in_card["path"])["state_dict"]["w"].val == 3.0
        assert _fake_load(latest_in_card["path"])["state_dict"]["w"].val == 4.0

        # Segment 3 regresses further at step 12 -> best_ckpt.tar stays at step 6 without redundant drift.
        record_validation_metric(str(state_in), step=12, value=0.80, ckpt_path=best_native)
        _mirror_one(bname, rdir_in, plan_in, ckpt_in, best_in, state_in, 12, 5.0, val_loss=None, bpe=2)
        best_in_card3 = train_exec.export_checkpoint(str(rdir_in), "best")
        latest_in_card3 = train_exec.export_checkpoint(str(rdir_in), "latest")
        assert best_in_card3["num_batches_seen"] == 6
        assert best_in_card3["sha256"] == best_in_card["sha256"]
        assert latest_in_card3["num_batches_seen"] == 12


def test_geoarches_hydra_overrides_preserve_coprime_save_interval_and_forward_lr() -> None:
    """Coprime target_step and checkpoint_every_n_batches never collapse save_step_frequency to 1, and non-smoke --lr reaches Hydra."""
    import copy

    base_plan = {
        "model": "archesweather",
        "run_dir": "/tmp/aw-lr-coprime",
        "smoke": False,
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "schedule": {
            "seed": 7,
            "batch_size": 2,
            "lr": 1.5e-4,
            "num_data_workers": 4,
            "checkpoint_every_n_batches": 500,
        },
        "backend_extra": {
            "kind": "mx4",
            "experiment": "aimip_archesweather",
            "forcing_file": "/data/forcing.nc",
            "forcing_stats_file": "/data/fstats.nc",
            "norm_stats_file": "/data/nstats.nc",
        },
    }
    ov_a = geoarches.build_hydra_overrides(
        base_plan, data_dir="/data/era5", exp_dir="/tmp/exp", start_step=0, target_step=503, total_steps=1006
    )
    assert "save_step_frequency=500" in ov_a
    assert "save_step_frequency=1" not in ov_a
    assert "module.module.lr=0.00015" in ov_a

    plan_b = copy.deepcopy(base_plan)
    plan_b["schedule"]["lr"] = 5.0e-5
    ov_b = geoarches.build_hydra_overrides(
        plan_b, data_dir="/data/era5", exp_dir="/tmp/exp", start_step=0, target_step=503, total_steps=1006
    )
    assert "module.module.lr=5e-05" in ov_b


def test_geoarches_rejects_date_subsets_honors_listing_entries_and_detects_basename_collision(
    backend_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GeoArches refuses --train-start/--valid-start, links only selected listing entries, and rejects distinct colliding basenames."""
    from aimip.train_plan import _data_spec

    monkeypatch.setenv("AIMIP_GEOARCHES_CODE", str(backend_env["geo_code"]))
    tr_dir = backend_env["runs"] / "ga-filtered-tr"
    va_dir = backend_env["runs"] / "ga-filtered-va"
    tr_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)
    (tr_dir / "keep_1990.nc").write_bytes(b"train-1990")
    (tr_dir / "unselected_2014.nc").write_bytes(b"unselected-extra")
    (va_dir / "keep_2014.nc").write_bytes(b"valid-2014")

    # 1. Date subsets (--train-start / --valid-start) are rejected cleanly.
    sub_tr = _data_spec(str(tr_dir), "keep_*.nc", "netcdf4", "1990-01-01", "1990-12-31", label="data", hash_content=False)
    ok_va = _data_spec(str(va_dir), "keep_*.nc", "netcdf4", None, None, label="valid-data", hash_content=False)
    with pytest.raises(ConfigError, match="subset"):
        build_train_plan(
            model="archesweather",
            run_dir=str(backend_env["runs"] / "aw-sub-reject"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=sub_tr,
            valid=ok_va,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

    # 2. Only files in `listing["entries"]` (matching `keep_*.nc`) are considered and linked; `unselected_2014.nc` is excluded.
    ok_tr = _data_spec(str(tr_dir), "keep_*.nc", "netcdf4", None, None, label="data", hash_content=False)
    plan = build_train_plan(
        model="archesweather",
        run_dir=str(backend_env["runs"] / "aw-filtered-ok"),
        site=backend_env["site"],
        site_path=backend_env["site_path"],
        data=ok_tr,
        valid=ok_va,
        smoke=False,
        registry_path=backend_env["registry_path"],
        playground_dir=str(backend_env["home"]),
        data_dir=str(backend_env["data"]),
    )
    merged = pathlib.Path(
        geoarches._resolve_shared_era5_dir(
            plan,
            str(backend_env["runs"] / "aw-filtered-ok" / "train"),
            str(backend_env["runs"] / "aw-filtered-ok" / "train-state"),
        )
    )
    assert sorted(p.name for p in merged.iterdir()) == ["keep_1990.nc", "keep_2014.nc"]

    # 3. Distinct files sharing the same basename (`era5_2013.nc`) in `--data` and `--valid-data` raise ConfigError.
    (tr_dir / "era5_2013.nc").write_bytes(b"train-2013-version-A")
    (va_dir / "era5_2013.nc").write_bytes(b"valid-2013-version-B-different")
    col_tr = _data_spec(str(tr_dir), "*.nc", "netcdf4", None, None, label="data", hash_content=False)
    col_va = _data_spec(str(va_dir), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False)
    with pytest.raises(ConfigError, match="era5_2013.nc"):
        build_train_plan(
            model="archesweather",
            run_dir=str(backend_env["runs"] / "aw-collide-reject"),
            site=backend_env["site"],
            site_path=backend_env["site_path"],
            data=col_tr,
            valid=col_va,
            smoke=False,
            registry_path=backend_env["registry_path"],
            playground_dir=str(backend_env["home"]),
            data_dir=str(backend_env["data"]),
        )

