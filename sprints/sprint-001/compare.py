"""Compare aimip ace2-era5 runs with ERA5 from a sprint pack: global-mean monthly values and their error.

usage: python3 compare.py <ERA5 year file from the pack> <run dir> [<run dir> ...]
  e.g. python3 compare.py $D/era5_ace2_2002.nc $S/runs/base-run-2000 $S/runs/ft-run-2000

On Levante: module load python3 (gives numpy, xarray, netCDF4).

- Global means use cos(latitude) weights (an approximation of the area weights on the Gaussian grid).
- ERA5 monthly means are taken over the 6-hourly values of the pack year.
- The runs' monthly means come from monthly_mean_predictions.nc. Each run month is matched to ERA5 by its
  year and month (valid_time). A month counts only if it is complete: one value per 6 hours of the month (the first
  month of a run may lack one, the initial state). Every ERA5 month must be complete too.
- Annual means and RMSE are printed only for runs that cover all 12 months of the ERA5 year. The annual mean
  weights each month by its number of days.
- A run must hold one ensemble member (sample); for ensembles, compare each member's run directory separately.
"""
import calendar
import sys
from pathlib import Path

import numpy as np
import xarray as xr

VARS = {  # name: (label, unit, factor)
    "TMP2m": ("2 m temperature", "K", 1.0),
    "PRATEsfc": ("precipitation", "mm/day", 86400.0),
    "PRESsfc": ("surface pressure", "hPa", 0.01),
    "ULWRFtoa": ("outgoing longwave (TOA)", "W/m2", 1.0),
    "h500": ("500 hPa height", "m", 1.0),
}


def gmean(da):
    la, lo = ("lat", "lon") if "lat" in da.dims else ("latitude", "longitude")
    w = np.cos(np.deg2rad(da[la]))
    return da.weighted(w).mean((la, lo))


def era5_monthly(path):
    ds = xr.open_dataset(path)
    years = np.unique(ds["time"].dt.year.values)
    if len(years) != 1:
        sys.exit(f"{path}: expected one year of ERA5, found {list(years)}")
    year = int(years[0])
    n = np.bincount(ds["time"].dt.month.values, minlength=13)[1:]
    short = [m for m in range(1, 13) if n[m - 1] < 4 * calendar.monthrange(year, m)[1]]
    if short:
        sys.exit(f"{path}: ERA5 year {year} lacks 6-hourly values in months {short}")
    out = {v: gmean(ds[v]).groupby("time.month").mean().values * VARS[v][2] for v in VARS}
    return year, out


def run_monthly(run, year):
    ds = xr.open_dataset(Path(run) / "monthly_mean_predictions.nc")
    if ds.sizes.get("sample", 1) != 1:
        sys.exit(f"{run}: {ds.sizes['sample']} ensemble members; compare one member per run directory")
    vt = ds["valid_time"].isel(sample=0)
    counts = ds["counts"].isel(sample=0).values
    idx = {}  # month (1..12) -> position in the run file
    for i, t in enumerate(vt.values):
        t = np.datetime64(t, "D").astype(object)
        if t.year != year:
            continue
        full = 4 * calendar.monthrange(year, t.month)[1]
        if counts[i] >= (full - 1 if i == 0 else full):  # only the first month lacks the initial state
            idx[t.month] = i
    missing = [m for m in range(1, 13) if m not in idx]
    out = {}
    for v in VARS:
        if v not in ds:
            continue
        g = gmean(ds[v].isel(sample=0)).values * VARS[v][2]
        out[v] = {m: g[i] for m, i in idx.items()}
    return out, missing


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    year, era = era5_monthly(sys.argv[1])
    days = np.array([calendar.monthrange(year, m)[1] for m in range(1, 13)], dtype=float)
    runs = {Path(r).name: run_monthly(r, year) for r in sys.argv[2:]}
    print(f"ERA5: {sys.argv[1]} (year {year})")
    for name, (_, missing) in runs.items():
        note = "all 12 months" if not missing else f"{12 - len(missing)} months; missing or incomplete: {missing}"
        print(f"run {name}: {note}")
    full = {n: r for n, (r, missing) in runs.items() if not missing}
    if not full:
        sys.exit("\nno run covers all 12 months of the ERA5 year: no annual mean or RMSE")
    print()
    print("Annual global mean (months weighted by their number of days)")
    print(f"{'variable':30s} {'ERA5':>9s}" + "".join(f" {n[:18]:>18s}" for n in full))
    for v, (label, unit, _) in VARS.items():
        row = f"{label + ' (' + unit + ')':30s} {np.average(era[v], weights=days):9.3f}"
        for r in full.values():
            row += (f" {np.average([r[v][m] for m in range(1, 13)], weights=days):18.3f}" if v in r
                    else f" {'-':>18s}")
        print(row)
    print()
    print("RMSE of the 12 monthly global means against ERA5")
    print(f"{'variable':30s} {'':>9s}" + "".join(f" {n[:18]:>18s}" for n in full))
    for v, (label, unit, _) in VARS.items():
        row = f"{label + ' (' + unit + ')':30s} {'':>9s}"
        for r in full.values():
            if v in r:
                d = np.array([r[v][m] for m in range(1, 13)]) - era[v]
                row += f" {np.sqrt(np.mean(d ** 2)):18.4f}"
            else:
                row += f" {'-':>18s}"
        print(row)


if __name__ == "__main__":
    main()
