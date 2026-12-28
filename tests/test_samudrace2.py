"""Offline tests for `samudrace2-cm4` (SamudrACE2-CM4, fme 2026.12.0):
- the three scenarios (piControl, 1pctCO2, abrupt4xCO2) and their forcing in `config.yaml`
- members and seeds, and continuation with or without the noise generator that fme stores in `restart.nc`
- `series_file_pattern` and `constants` of a forcing set, and the integrity check of the series file
- the fme 2026.12.0 overlay
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pytest
import xarray as xr
import yaml

from aimip.cli import main
from aimip.errors import RegistryError
from aimip.ic import FME_NOISE_STATE_VARIABLE, FME_STATE_PREFIX, _merge_restart_files, inspect_ic_file
from aimip.registry import build_default_registry_payload, load_registry
from aimip.setup_data import SetupYearConfig
from conftest import parse_cli_json
from test_models_and_fetch import (
    _install_fake_fme_package,
    _populate_extra_fme_data_tree_and_lock,
    _write_icx3_netcdf,
)

MODEL = "samudrace2-cm4"
FORCING = f"inputs/{MODEL}/forcing"


@pytest.fixture()
def fetched(
    tmp_path: pathlib.Path,
    allow_tmp_run_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[pathlib.Path, pathlib.Path]:
    """The model fetched from an offline mirror: `(data_dir, runs_dir)`."""
    site_path = tmp_path / "test-site.json"
    site_path.write_text(
        json.dumps(
            {
                "name": "levante",
                "scheduler": "slurm",
                "runtime": "apptainer",
                "sbatch": {
                    "partition": "gpu", "account": "test_gpu", "gres": "gpu:a100_80:1", "cpus_per_task": 32,
                    "mem": "64G", "max_time": "12:00:00",
                },
                "run_root": str(tmp_path / "site-runs"),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    hf_mirror, lock_p, data_dir = tmp_path / "hf", tmp_path / "s2.lock", tmp_path / "data"
    _populate_extra_fme_data_tree_and_lock(
        hf_mirror, SetupYearConfig(som_years=(2032,), hiro_native_years=(2014,)), lock_p
    )
    runs_dir = allow_tmp_run_root / "s2_runs"
    runs_dir.mkdir()
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_path))
    monkeypatch.setenv("AIMIP_DATA", str(data_dir))
    monkeypatch.setenv("AIMIP_LOCK", str(lock_p))
    monkeypatch.setenv("AIMIP_HF_MIRROR", f"file://{hf_mirror}")
    monkeypatch.delenv("AIMIP_REGISTRY", raising=False)
    assert main(["fetch", "-m", MODEL, "--json"]) == 0
    capsys.readouterr()
    return data_dir, runs_dir


def _dry_run(out: pathlib.Path, start: str, steps: int, *extra: str) -> int:
    return main(["run", "-m", MODEL, "--start", start, "--steps", str(steps), "--out", str(out), "--dry-run", *extra])


def _config(out: pathlib.Path) -> dict[str, Any]:
    return yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))


def _manifest(out: pathlib.Path) -> dict[str, Any]:
    return json.loads((out / "aimip-manifest.json").read_text(encoding="utf-8"))


def _write_fme_restart(path: pathlib.Path, timestamp: str, var_names: tuple[str, ...], n_samples: int, seed: int) -> None:
    """A restart as fme 2026.12.0 writes it: no `sample` coordinate, embedded dry-air mass and noise generator."""
    _write_icx3_netcdf(path, timestamp=timestamp, var_names=var_names, with_sample_coord=False, n_samples=n_samples, seed=seed)
    with xr.open_dataset(path, engine="netcdf4", decode_times=False) as ds:
        full = ds.load()
    mass = f"{FME_STATE_PREFIX}stepper__corrector_state.global_dry_air_mass"
    state = {
        mass: xr.DataArray(
            np.full((n_samples, 1, 1), 98000.0, dtype=np.float32), dims=("sample", f"{mass}_dim1", f"{mass}_dim2")
        ),
        f"{FME_STATE_PREFIX}stepper__random_state.present": xr.DataArray(True),
        FME_NOISE_STATE_VARIABLE: xr.DataArray(
            np.arange(16, dtype=np.uint8), dims=(f"{FME_NOISE_STATE_VARIABLE}_dim0",)
        ),
    }
    # The state first, as fme may order the variables in any way.
    out = xr.Dataset({**state, **full.data_vars}, coords=full.coords, attrs={**full.attrs, "_fme_schema_version": 1})
    out.to_netcdf(path, mode="w", engine="netcdf4")


def _finished_run(runs_dir: pathlib.Path, name: str, end: str, *, n_samples: int = 1, scenario: str | None = None) -> pathlib.Path:
    """A finished run directory with paired restarts; *scenario* writes the manifest entry a continuation reads."""
    run = runs_dir / name
    _write_fme_restart(run / "atmosphere" / "restart.nc", end, ("TMP2m", "PRESsfc"), n_samples, 200)
    _write_fme_restart(run / "ocean" / "restart.nc", end, ("sst", "thetao_0"), n_samples, 201)
    if scenario is not None:
        (run / "aimip-manifest.json").write_text(
            json.dumps({"model": MODEL, "forcing_set": {"name": scenario}}), encoding="utf-8"
        )
    return run


def test_picontrol_repeats_the_forcing_year_for_atmosphere_and_ocean(fetched, capsys) -> None:
    data_dir, runs_dir = fetched
    out = runs_dir / "ctl"
    assert _dry_run(out, "0244-01-06T00:00:00", 730, "--seed", "7") == 0
    cfg = _config(out)
    forcing_dir = str(data_dir / FORCING)
    assert cfg["n_coupled_steps"] == 730 and cfg["seed"] == 7
    assert cfg["forcing_loader"]["atmosphere"]["dataset"] == {
        "data_path": forcing_dir, "file_pattern": "atmosphere_piControl_0244.nc", "n_repeats": 11,
    }
    assert cfg["forcing_loader"]["ocean"]["dataset"] == {
        "data_path": forcing_dir, "file_pattern": "ocean_piControl_0244.nc", "n_repeats": 11,
    }
    assert cfg["initial_condition"]["ocean"]["path"].endswith("ic/0244-01-06T000000/ocean/initial_condition.nc")
    assert cfg["data_writer"]["ocean"] == {"save_prediction_files": False, "save_monthly_files": True}
    man = _manifest(out)
    assert man["forcing_set"]["name"] == "piControl" and man["registry_entry"]["fme_version"] == "2026.12.0"
    assert man["series_forcing_files_sha256"] is None

    # The window ends with abrupt4xCO2's: the control may go on, but not beyond 0451.
    capsys.readouterr()
    assert _dry_run(runs_dir / "too_long", "0244-01-06T00:00:00", 73 * 207) == 2
    assert "0451-01-01" in capsys.readouterr().err


def test_1pctco2_merges_the_co2_series_over_the_repeated_year(fetched, capsys) -> None:
    data_dir, runs_dir = fetched
    out = runs_dir / "onepct"
    assert _dry_run(out, "0001-01-06T00:00:00", 6) == 0
    cfg, forcing_dir = _config(out), str(data_dir / FORCING)
    # All 139 years, whatever the length of the run: fme wants the same times in all merged files.
    assert cfg["forcing_loader"]["atmosphere"]["dataset"] == {
        "merge": [
            {"data_path": forcing_dir, "file_pattern": "carbon_dioxide_1pctCO2_0001-0139.nc"},
            {"data_path": forcing_dir, "file_pattern": "atmosphere_1pctCO2_0001.nc", "n_repeats": 139},
        ]
    }
    assert cfg["forcing_loader"]["ocean"]["dataset"]["n_repeats"] == 139
    man = _manifest(out)
    assert man["forcing_set"]["name"] == "1pctCO2"
    assert [pathlib.Path(p).name for p in man["series_forcing_files_sha256"]] == ["carbon_dioxide_1pctCO2_0001-0139.nc"]

    assert _dry_run(runs_dir / "full", "0001-01-06T00:00:00", 139 * 73 - 1) == 0
    capsys.readouterr()
    assert _dry_run(runs_dir / "beyond", "0001-01-06T00:00:00", 139 * 73) == 2
    assert "0140-01-01" in capsys.readouterr().err


def test_abrupt4xco2_overwrites_co2_and_must_be_named(fetched, capsys) -> None:
    data_dir, runs_dir = fetched
    out = runs_dir / "abrupt"
    assert _dry_run(out, "0301-01-01T00:00:00", 73, "--forcing-set", "abrupt4xCO2") == 0
    cfg = _config(out)
    atmosphere = cfg["forcing_loader"]["atmosphere"]["dataset"]
    assert atmosphere["overwrite"] == {"constant": {"carbon_dioxide": 1137.048}}
    assert atmosphere["file_pattern"] == "atmosphere_piControl_0244.nc" and atmosphere["n_repeats"] == 58
    assert "overwrite" not in cfg["forcing_loader"]["ocean"]["dataset"]
    assert _manifest(out)["forcing_set"]["constants"] == {"carbon_dioxide": 1137.048}

    # Without --forcing-set the same state starts a control run.
    ctl = runs_dir / "ctl_0301"
    assert _dry_run(ctl, "0301-01-01T00:00:00", 73) == 0
    assert _manifest(ctl)["forcing_set"]["name"] == "piControl"
    assert "overwrite" not in _config(ctl)["forcing_loader"]["atmosphere"]["dataset"]

    # 150 years from 0301 is the longest abrupt4xCO2 run.
    assert _dry_run(runs_dir / "y150", "0301-01-01T00:00:00", 150 * 73, "--forcing-set", "abrupt4xCO2") == 0
    capsys.readouterr()
    assert _dry_run(runs_dir / "y151", "0301-01-01T00:00:00", 150 * 73 + 1, "--forcing-set", "abrupt4xCO2") == 2
    assert _dry_run(runs_dir / "no_state", "0302-01-01T00:00:00", 6) == 2


def test_members_share_the_state_and_get_paired_ic_files(fetched) -> None:
    _data_dir, runs_dir = fetched
    out = runs_dir / "members"
    assert _dry_run(out, "0244-01-06T00:00:00", 6, "--members", "4", "--seed", "3") == 0
    cfg = _config(out)
    assert cfg["n_ensemble_per_ic"] == 1 and cfg["seed"] == 3
    for realm in ("atmosphere", "ocean"):
        assert cfg["initial_condition"][realm]["path"] == str(out / f"ic_members_{realm}.nc")
        with xr.open_dataset(out / f"ic_members_{realm}.nc", engine="netcdf4", decode_times=False) as ds:
            assert ds.sizes["sample"] == 4


def test_continuation_goes_on_with_the_stored_noise_unless_a_seed_is_given(fetched, capsys) -> None:
    _data_dir, runs_dir = fetched
    prev = _finished_run(runs_dir, "prev", "0311-01-01T00:00:00", n_samples=2, scenario="abrupt4xCO2")
    info = inspect_ic_file(str(prev / "atmosphere" / "restart.nc"))
    assert info.has_noise_state and info.variable_names == ("TMP2m", "PRESsfc") and info.grid_shape == (4, 8)

    # 1. No --seed: fme reads the restarts themselves; scenario and members come from the previous run.
    out = runs_dir / "cont"
    capsys.readouterr()
    assert _dry_run(out, "0311-01-01T00:00:00", 6, "--ic", str(prev)) == 0
    assert "Omitting --seed" not in capsys.readouterr().err
    cfg, man = _config(out), _manifest(out)
    assert cfg["initial_condition"]["atmosphere"]["path"] == str(prev / "atmosphere" / "restart.nc")
    assert cfg["initial_condition"]["ocean"]["path"] == str(prev / "ocean" / "restart.nc")
    assert man["noise_from_restart"] is True and man["seed_warning"] is None
    assert man["forcing_set"]["name"] == "abrupt4xCO2"

    # 2. --seed: fme would ignore it with the stored generator, so the run gets plain copies of the two states.
    out = runs_dir / "branch"
    assert _dry_run(out, "0311-01-01T00:00:00", 6, "--ic", str(prev), "--seed", "5") == 0
    cfg, man = _config(out), _manifest(out)
    assert cfg["seed"] == 5 and man["noise_from_restart"] is False
    for realm, var in (("atmosphere", "TMP2m"), ("ocean", "sst")):
        copy = out / f"ic_members_{realm}.nc"
        assert cfg["initial_condition"][realm]["path"] == str(copy)
        with xr.open_dataset(copy, engine="netcdf4") as new, xr.open_dataset(prev / realm / "restart.nc", engine="netcdf4") as old:
            assert not [v for v in new.variables if str(v).startswith(FME_STATE_PREFIX)]
            assert "_fme_schema_version" not in new.attrs
            np.testing.assert_array_equal(new[var].values, old[var].values)

    # 3. More members than the restart holds: an ensemble that branches from it, also from plain copies.
    out = runs_dir / "ensemble"
    assert _dry_run(out, "0311-01-01T00:00:00", 6, "--ic", str(prev), "--members", "6", "--seed", "5") == 0
    copy = inspect_ic_file(str(out / "ic_members_atmosphere.nc"))
    assert copy.n_samples == 6 and not copy.has_noise_state and copy.grid_shape == (4, 8)


def test_continuation_without_a_known_scenario_is_refused(fetched, capsys) -> None:
    _data_dir, runs_dir = fetched
    prev = _finished_run(runs_dir, "orphan", "0311-01-01T00:00:00")
    capsys.readouterr()
    assert _dry_run(runs_dir / "cont_orphan", "0311-01-01T00:00:00", 6, "--ic", str(prev)) == 2
    assert "--forcing-set" in capsys.readouterr().err


def test_collected_restarts_are_plain_states(tmp_path: pathlib.Path, allow_tmp_run_root: pathlib.Path) -> None:
    paths = []
    for i in range(2):
        p = allow_tmp_run_root / f"r{i}" / "restart.nc"
        _write_fme_restart(p, "0311-01-01T00:00:00", ("TMP2m", "PRESsfc"), 1, 300 + i)
        paths.append(str(p))
    merged = allow_tmp_run_root / "merged.nc"
    info = _merge_restart_files(
        paths, str(merged), expected_iso=None, ref_ic_path=None, ref_calendar=None, ref_units=None
    )
    assert info.n_samples == 2 and info.grid_shape == (4, 8) and not info.has_noise_state
    with xr.open_dataset(merged, engine="netcdf4") as ds:
        assert set(ds.data_vars) == {"TMP2m", "PRESsfc", "time"} and "_fme_schema_version" not in ds.attrs


def test_forcing_set_series_and_constants_are_validated(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("AIMIP_DATA", str(data_dir))

    def load(model: str, set_name: str, change: dict[str, Any], drop: tuple[str, ...] = ()) -> Any:
        payload = build_default_registry_payload()
        entry = next(m for m in payload["models"] if m["name"] == model)
        fs = next(f for f in entry["forcing_sets"] if f["name"] == set_name)
        fs.update(change)
        for key in drop:
            fs.pop(key)
        path = tmp_path / "registry.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return load_registry(str(path), data_dir=str(data_dir))

    sets = {fs.name: fs for fs in load(MODEL, "abrupt4xCO2", {"constants": {"carbon_dioxide": 568}})[MODEL].forcing_sets}
    assert sets["abrupt4xCO2"].constants == (("carbon_dioxide", 568.0),)
    assert sets["1pctCO2"].series_file_pattern == "carbon_dioxide_1pctCO2_0001-0139.nc"
    for bad in ({}, [], {"carbon dioxide": 1.0}, {"carbon_dioxide": "1137"}, {"carbon_dioxide": True}, {"carbon_dioxide": float("nan")}):
        with pytest.raises(RegistryError, match="constants"):
            load(MODEL, "abrupt4xCO2", {"constants": bad})
    with pytest.raises(RegistryError, match="series_file_pattern"):
        load(MODEL, "1pctCO2", {}, drop=("repeat_period_hours", "repeat_base_start"))
    with pytest.raises(RegistryError, match="only valid for coupled models"):
        load("ace2-som", "1xCO2", {"constants": {"carbon_dioxide": 400.0}})


def test_exec_fme_uses_the_2026_12_overlay_and_checks_the_series_file(
    fetched, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    data_dir, runs_dir = fetched
    base = _install_fake_fme_package(tmp_path / "base_fme", version="2026.5.1")
    overlay_10 = _install_fake_fme_package(tmp_path / "overlay_10", version="2026.10.0")
    overlay_12 = _install_fake_fme_package(tmp_path / "overlay_12", version="2026.12.0")
    monkeypatch.syspath_prepend(str(base))
    monkeypatch.setenv("AIMIP_FME_2026_10_OVERLAY", str(overlay_10))
    monkeypatch.setenv("AIMIP_FME_2026_12_OVERLAY", str(overlay_12))

    out = runs_dir / "exec"
    assert _dry_run(out, "0001-01-06T00:00:00", 6, "--seed", "11") == 0
    assert main(["exec-fme", str(out)]) == 0
    trace = json.loads((out / "fme_runtime_trace.json").read_text(encoding="utf-8"))
    assert trace["version"] == "2026.12.0" and str(overlay_12.resolve()) in trace["file"] and trace["cfg_seed"] == 11
    man = _manifest(out)
    assert man["rc"] == 0 and man["fme_version_imported"] == "2026.12.0" and man["cudnn_benchmark"] is False

    # An overlay of another version is refused before the run.
    monkeypatch.setenv("AIMIP_FME_2026_12_OVERLAY", str(overlay_10))
    out = runs_dir / "exec_wrong"
    assert _dry_run(out, "0001-01-06T00:00:00", 6) == 0
    capsys.readouterr()
    assert main(["exec-fme", str(out)]) == 2
    assert "requires fme==2026.12.0, but imported fme=='2026.10.0'" in capsys.readouterr().err

    # The CO2 series is bound to the run like the other forcing files.
    monkeypatch.setenv("AIMIP_FME_2026_12_OVERLAY", str(overlay_12))
    out = runs_dir / "exec_tampered"
    assert _dry_run(out, "0001-01-06T00:00:00", 6) == 0
    (data_dir / FORCING / "carbon_dioxide_1pctCO2_0001-0139.nc").write_bytes(b"other CO2")
    capsys.readouterr()
    assert main(["exec-fme", str(out)]) == 2
    assert "carbon_dioxide_1pctCO2_0001-0139.nc" in capsys.readouterr().err
    assert not (out / "fme_runtime_trace.json").exists()


def test_ic_list_shows_the_three_coupled_states(fetched, capsys) -> None:
    assert main(["ic", "list", "-m", MODEL, "--json"]) == 0
    res = parse_cli_json(capsys.readouterr().out)
    assert len(res["ic_files"]) == len(res["ocean_ic_files"]) == 3
