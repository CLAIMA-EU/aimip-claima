import pytest

from aimip.errors import ConfigError
from aimip.train_backends import dlesym, samudra


@pytest.mark.parametrize("bad_field", [None, "atmosphere", "ocean"])
def test_dlesym_checks_both_realms_only_at_their_output_leads(bad_field):
    torch = pytest.importorskip("torch")

    class CoupledOutput:
        @staticmethod
        def retrieve_valid_atmos_outputs(y, coords):
            return y[:, 0], {"variable": ["air"]}

        @staticmethod
        def retrieve_valid_ocean_outputs(y, coords):
            return y[-1:, 1], {"variable": ["sst"]}

    # Two atmospheric leads, one ocean lead. The other ocean slot is unwritten.
    y = torch.tensor([[1.0, float("nan")], [2.0, 3.0]])
    final = y.clone()
    if bad_field == "atmosphere":
        final[0, 0] = float("inf")
    if bad_field == "ocean":
        final[1, 1] = float("nan")
    result = dlesym._check_forecast_outputs(CoupledOutput(), iter([(y, {}), (final, {})]), 2)
    assert result == {"ok": bad_field is None, "all_finite": bad_field is None, "variables_checked": 2}


@pytest.mark.parametrize(("origin", "offsets", "accepted"), [
    ("1900-12-23", [0, 5, 11, 16], True),  # 1900 is a Julian leap year.
    ("1901-12-23", [0, 5, 10, 15], True),
    ("1901-12-23", [0, 5, 11, 16], False),
    ("1900-12-22", [0, 5, 11, 16], False),
    ("1900-12-23", [0, 5, 11.25, 16.25], False),
])
def test_om4_trajectory_julian_year_end(tmp_path, monkeypatch, origin, offsets, accepted):
    nc = pytest.importorskip("netCDF4")
    monkeypatch.setattr(samudra, "GRID", (1, 1))
    monkeypatch.setattr(samudra, "SAMUDRA_DEPTH_METERS", (5,))
    monkeypatch.setattr(samudra, "SAMUDRA_STATE_VARS", ("thetao",))
    monkeypatch.setattr(samudra, "SAMUDRA_BOUNDARY_VARS", ("forcing",))
    with nc.Dataset(tmp_path / "data.nc", "w") as ds:
        ds.aimip_normalization = "OM4-standardized"
        for name, size in (("time", 4), ("lev", 1), ("y", 1), ("x", 1)):
            ds.createDimension(name, size)
        time = ds.createVariable("time", "f8", ("time",))
        time.calendar = "julian"
        time.units = f"days since {origin}"
        time[:] = offsets
        ds.createVariable("lev", "f4", ("lev",))[:] = [5]
        ds.createVariable("wetmask", "i1", ("lev", "y", "x"))[:] = 1
        for name in ("thetao", "forcing"):
            ds.createVariable(name, "f4", ("time", "y", "x"))
    trajectory = samudra._trajectory({"path": str(tmp_path), "file_pattern": "*.nc"})
    if accepted:
        with trajectory as (ds, _):
            assert len(ds.dimensions["time"]) == 4
    else:
        with pytest.raises(ConfigError, match="consecutive five-day"), trajectory:
            pass
