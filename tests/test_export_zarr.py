"""`aimip export`: runs -> one Zarr v3 store with GeoZarr metadata and optional HEALPix / lat-lon copies."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from aimip import export_zarr
from aimip.errors import ConfigError

xr = pytest.importorskip("xarray")
zarr = pytest.importorskip("zarr")


def _run(root: pathlib.Path, name: str, *, rc: int = 0, nlat: int = 18, nlon: int = 36, ocean: bool = False,
         descending: bool = False, calendar: str = "proleptic_gregorian") -> pathlib.Path:
    run = root / name
    run.mkdir(parents=True)
    (run / "aimip-manifest.json").write_text(json.dumps({
        "rc": rc, "aimip_version": "test", "steps": 4, "members": 1, "start_time": "2000-01-01T00:00:00",
        "registry_entry": {"name": name.removeprefix("t-"), "family": "fme"},
    }))
    dlat = 180 / nlat
    lat = np.arange(-90 + dlat / 2, 90, dlat)
    if descending:
        lat = lat[::-1]
    lon = np.arange(0, 360, 360 / nlon) + 180 / nlon
    tas = np.broadcast_to(280 + lat[:, None] * 0 + 0 * lon[None, :], (1, 2, nlat, nlon)).astype(np.float32).copy()
    tas[..., 0, :] = 250.0
    ds = xr.Dataset(
        {"tas": (("sample", "time", "lat", "lon"), tas, {"units": "K"}),
         "counts": (("sample", "time"), np.ones((1, 2), dtype=np.int64)),
         "valid_time": (("sample", "time"), np.array([[0, 31]]), {"units": "days since 2000-01-15", "calendar": calendar})},
        coords={"time": [0, 1], "lat": lat, "lon": lon},
    )
    sub = run / "ocean" if ocean else run
    sub.mkdir(exist_ok=True)
    ds.to_netcdf(sub / "monthly_mean_predictions.nc")
    ds.to_netcdf(sub / "monthly_mean_target.nc")
    return run


def test_healpix_centres_level0_and_counts() -> None:
    lat, lon = export_zarr.healpix_centers(0)
    north = np.degrees(np.arcsin(2 / 3))
    np.testing.assert_allclose(lat, [north] * 4 + [0] * 4 + [-north] * 4, atol=1e-12)
    np.testing.assert_allclose(lon, [45, 135, 225, 315, 0, 90, 180, 270, 45, 135, 225, 315], atol=1e-12)
    lat5, lon5 = export_zarr.healpix_centers(5)
    assert lat5.size == 12 * 4**5
    assert len(set(zip(np.round(lat5, 9), np.round(lon5, 9)))) == lat5.size
    assert abs(lat5.mean()) < 1e-9  # equal-area cells: symmetric about the equator


def test_parse_regrid() -> None:
    assert export_zarr.parse_regrid("healpix:6") == ("healpix", 6)
    assert export_zarr.parse_regrid("latlon:0.25") == ("latlon", 0.25)
    assert export_zarr.grid_label("latlon", 0.25) == "ll0p25"
    assert export_zarr.grid_label("healpix", 6) == "z6"
    for bad in ("healpix:20", "latlon:0.7", "gaussian:1"):
        with pytest.raises(ConfigError):
            export_zarr.parse_regrid(bad)


def test_geozarr_attrs_regular_and_gaussian() -> None:
    a = export_zarr.geozarr_attrs(np.arange(-89.5, 90, 1.0), np.arange(0.5, 360, 1.0))
    assert a["proj:code"] == "EPSG:4326"
    assert [c["name"] for c in a["zarr_conventions"]] == ["proj:", "spatial:"]
    assert a["spatial:transform"] == [1.0, 0.0, 0.0, 0.0, 1.0, -90.0]
    assert a["spatial:bbox"] == [0.0, -90.0, 360.0, 90.0]
    assert a["spatial:registration"] == "pixel"
    node = export_zarr.geozarr_attrs(np.linspace(-90, 90, 181), np.arange(0, 360, 1.0))
    assert node["spatial:registration"] == "node"
    gauss = export_zarr.geozarr_attrs(np.array([-80.0, -30.0, 30.0, 85.0]), np.arange(0, 360, 90.0))
    assert "spatial:transform" not in gauss


def test_export_layout_timestep_cellmethod_then_grid_then_model(tmp_path: pathlib.Path) -> None:
    runs = tmp_path / "runs"
    _run(runs, "t-a")
    _run(runs, "t-b", ocean=True, descending=True, nlat=36, nlon=72, calendar="noleap")
    _run(runs, "t-failed", rc=1)
    pt = runs / "t-a" / "monthly_mean_predictions.nc"  # add a point-in-time variable and a pressure-level file
    ds = xr.load_dataset(pt, decode_times=False)
    ds["snap"] = ds["tas"].assign_attrs(cell_methods="time: point")
    pt.unlink()
    ds.to_netcdf(pt)
    lv = ds[["counts", "valid_time"]].assign(ta=ds["tas"].expand_dims(level=[500, 850], axis=2))
    lv.to_netcdf(runs / "t-a" / "monthly_levels.nc")

    out = tmp_path / "all.zarr"
    res = export_zarr.export_runs([str(runs)], str(out), regrids=["healpix:3", "latlon:10"], min_zoom=1)

    assert res["groups"] == ["P1M_mean", "P1M_point"]
    assert {c["group"] for c in res["datasets"]} == {
        *(f"P1M_mean/{g}/{m}" for g in ("z3", "z2", "z1", "ll10") for m in ("a", "b")),
        "P1M_mean/native_atm/a", "P1M_mean/native_ocean/b",
        *(f"P1M_point/{g}/a" for g in ("z3", "z2", "z1", "ll10", "native_atm")),
    }
    assert res["skipped"] == [{"run": "t-failed", "reason": "not finished successfully (rc=1)"}]
    root_meta = json.loads((out / "zarr.json").read_text())
    assert root_meta["zarr_format"] == 3 and "consolidated_metadata" in root_meta
    assert "consolidated_metadata" in json.loads((out / "P1M_mean" / "zarr.json").read_text())
    root = zarr.open_group(str(out), mode="r")
    ms = root["P1M_mean"].attrs["multiscales"]["layout"]
    assert [m["asset"] for m in ms] == ["z3", "z2", "z1"] and ms[1]["derived_from"] == "z3"
    assert root["P1M_mean/z2"].attrs["dggs"] == {"name": "healpix", "refinement_level": 2, "indexing_scheme": "nested"}

    nat = xr.open_zarr(out, group="P1M_mean/native_atm/a")
    assert set(nat.data_vars) == {"tas", "ta"}  # two files merged; single member: no sample dimension
    assert nat.ta.dims == ("time", "pressure", "lat", "lon") and list(nat.pressure.values) == [85000, 50000]
    assert set(xr.open_zarr(out, group="P1M_point/native_atm/a").data_vars) == {"snap"}
    assert root["P1M_point/native_atm/a/snap"].attrs["cell_methods"] == "time: point"
    attrs = root["P1M_mean/native_atm/a"].attrs
    assert attrs["proj:code"] == "EPSG:4326" and attrs["aimip:model"] == "a" and attrs["aimip:run"] == "t-a"

    oce = xr.open_zarr(out, group="P1M_mean/native_ocean/b")
    assert float(oce.lat[0]) < float(oce.lat[-1])  # flipped to ascending
    assert str(oce.time.values[0])[:10] == "2000-01-01" and oce.time.attrs.get("calendar", "noleap") == "noleap"

    z3 = xr.open_zarr(out, group="P1M_mean/z3/a")
    assert z3.tas.dims == ("time", "cell") and z3.sizes["cell"] == 12 * 4**3
    assert z3.cell.attrs["standard_name"] == "healpix_index"
    assert z3.crs.attrs["refinement_level"] == 3 and z3.crs.attrs["indexing_scheme"] == "nested"
    assert z3.tas.attrs["grid_mapping"] == "crs"
    lat, _ = export_zarr.healpix_centers(3)
    assert np.allclose(z3.tas.values[:, lat > -70], 280.0)  # only the southernmost row was 250 K
    z1 = xr.open_zarr(out, group="P1M_mean/z1/a")
    assert z1.sizes["cell"] == 48 and "z0" not in root["P1M_mean"]
    np.testing.assert_allclose(z1.tas.values, z3.tas.values.reshape(2, 48, 16).mean(-1), rtol=1e-6)
    assert set(xr.open_zarr(out, group="P1M_mean/z3/b").data_vars) == {"tas"}

    ll = xr.open_zarr(out, group="P1M_mean/ll10/a")
    np.testing.assert_allclose(ll.tas.values, nat.tas.values)  # same 10-degree grid: identity
    assert root["P1M_mean/ll10/a"].attrs["spatial:transform"] == [10.0, 0.0, 0.0, 0.0, 10.0, -90.0]

    with pytest.raises(ConfigError, match="exists"):
        export_zarr.export_runs([str(runs / "t-a")], str(out))
    res2 = export_zarr.export_runs([str(runs / "t-b")], str(out), overwrite=True, include_native=False,
                                   regrids=["healpix:1"])
    assert [c["group"] for c in res2["datasets"]] == ["P1M_mean/z1/b", "P1M_mean/z0/b"]
    assert not (tmp_path / "all.zarr.partial").exists()


def test_export_refuses_two_runs_of_one_model(tmp_path: pathlib.Path) -> None:
    _run(tmp_path / "r", "t-a")
    second = _run(tmp_path / "r2", "t-a2")
    m = json.loads((second / "aimip-manifest.json").read_text())
    m["registry_entry"]["name"] = "a"
    (second / "aimip-manifest.json").write_text(json.dumps(m))
    with pytest.raises(ConfigError, match="both a"):
        export_zarr.export_runs([str(tmp_path / "r"), str(second)], str(tmp_path / "x.zarr"))
