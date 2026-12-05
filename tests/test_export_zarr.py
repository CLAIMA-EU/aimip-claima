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
    assert export_zarr.regrid_group_name("latlon", 0.25) == "latlon_0p25"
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


def test_export_writes_one_store_with_native_and_regridded_groups(tmp_path: pathlib.Path) -> None:
    runs = tmp_path / "runs"
    _run(runs, "t-a")
    _run(runs, "t-b", ocean=True, descending=True, nlat=36, nlon=72, calendar="noleap")
    _run(runs, "t-failed", rc=1)
    out = tmp_path / "all.zarr"
    res = export_zarr.export_runs([str(runs)], str(out), regrids=["healpix:3", "latlon:10"])

    assert [c["group"] for c in res["datasets"]] == ["t-a/atmosphere/mean_predictions", "t-b/ocean/mean_predictions"]
    assert res["skipped"] == [{"run": "t-failed", "reason": "not finished successfully (rc=1)"}]
    assert json.loads((out / "zarr.json").read_text())["zarr_format"] == 3
    root = zarr.open_group(str(out), mode="r")
    assert len(root.attrs["aimip:datasets"]) == 2

    nat = xr.open_zarr(out, group="t-b/ocean/mean_predictions/native", consolidated=False)
    assert float(nat.lat[0]) < float(nat.lat[-1])  # flipped to ascending
    assert set(nat.data_vars) == {"tas"}
    assert str(nat.time.values[0])[:10] == "2000-01-01" and nat.time.dtype == object  # noleap -> cftime, first day
    assert zarr.open_group(str(out), mode="r")["t-b/ocean/mean_predictions/native"].attrs["aimip:model"] == "b"

    hp = xr.open_zarr(out, group="t-a/atmosphere/mean_predictions/healpix_3", consolidated=False)
    assert hp.tas.dims == ("sample", "time", "cell") and hp.sizes["cell"] == 12 * 4**3
    assert hp.cell.attrs == {"grid_name": "healpix", "level": 3, "indexing_scheme": "nested",
                             "long_name": "HEALPix cell id"}
    # Interior cells keep the uniform 280 K; only the southernmost row was 250 K.
    assert np.allclose(hp.tas.where(hp.lat > -70).dropna("cell"), 280.0)

    ll = xr.open_zarr(out, group="t-a/atmosphere/mean_predictions/latlon_10", consolidated=False)
    assert ll.sizes == {"sample": 1, "time": 2, "lat": 18, "lon": 36}
    ll_attrs = zarr.open_group(str(out), mode="r")["t-a/atmosphere/mean_predictions/latlon_10"].attrs
    assert ll_attrs["spatial:transform"] == [10.0, 0.0, 0.0, 0.0, 10.0, -90.0]
    a_nat = xr.open_zarr(out, group="t-a/atmosphere/mean_predictions/native", consolidated=False)
    np.testing.assert_allclose(ll.tas.values, a_nat.tas.values)  # same 10-degree grid: identity

    with pytest.raises(ConfigError, match="exists"):
        export_zarr.export_runs([str(runs / "t-a")], str(out))
    res2 = export_zarr.export_runs([str(runs / "t-a")], str(out), overwrite=True, include_native=False,
                                   regrids=["healpix:1"])
    assert res2["datasets"][0]["grids"] == ["healpix_1"]
    assert not (tmp_path / "all.zarr.partial").exists()
