"""Job side of the DLESyM / ArchesClimate-SSP / ArchesWeather families. Runs in the emulator venv (started by `aimip.emu`):

    python -I -m aimip.emu_job stage <run-dir>     DLESyM: ERA5 state at <start> from ARCO-ERA5 -> <run-dir>/ic_era5.pt
    python -I -m aimip.emu_job run <run-dir>       the rollout -> <run-dir>/{atmosphere,ocean}/monthly_mean_predictions.nc

Outputs follow the fme layout so `aimip summary` reads them: variables (sample, time, lat, lon), `valid_time`
(sample, time) and `counts` (sample, time). For ArchesClimate-SSP, dataset item 0 uses state 2015-02 with previous
state 2015-01, so the first output month is March 2015. ArchesWeather writes the pressure-level variables to
`atmosphere/monthly_levels.nc` (sample, time, level, lat, lon) and its last states to `restart.nc` (continuation).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

# Never emit `.pyc` / `__pycache__` inside `$AIMIP_DATA/code/*` trees verified by `find -type f` SHA-256.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

TIME_UNITS = "days since 1970-01-01 00:00:00"
T2M_BAND_K = (200.0, 330.0)   # a global-mean 2-m temperature outside this band means the rollout has blown up
TP6_EPS = 1e-8   # DLESyM v1.1 tp6 = log(P + eps) - log(eps), P = 6-h precipitation in m
EXIT_UNSTABLE = 5


def _log(msg: str) -> None:
    print(f"[aimip.emu_job] {msg}", flush=True)


def _setup_tmp() -> str:
    import multiprocessing.util

    # AF_UNIX sockets (torch DataLoader workers, multiprocessing.resource_sharer) live in multiprocessing's temp dir,
    # and a socket path longer than 107 characters fails ("AF_UNIX path too long"), which hangs the job until its
    # time limit. The parent may already have pointed TMPDIR into a long run directory, so the temp dir is created
    # in the short system /tmp explicitly, whatever TMPDIR says.
    saved_tempdir = tempfile.tempdir
    short = "/tmp" if os.path.isdir("/tmp") and os.access("/tmp", os.W_OK) else None
    tempfile.tempdir = short
    try:
        multiprocessing.util.get_temp_dir()
    finally:
        tempfile.tempdir = saved_tempdir
    tmp = os.environ.get("AIMIP_EMU_TMP") or tempfile.mkdtemp()
    os.makedirs(tmp, mode=0o700, exist_ok=True)
    for sub in ("e2s-cache", "mpl"):
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
    # Worker processes that are SPAWNED (not forked) start a fresh multiprocessing temp dir under TMPDIR, so TMPDIR
    # itself must be short: it is a symlink /tmp/aimip-<random> -> the run's temp dir. Files still land in the run
    # directory; only the path the workers see is short.
    tmpdir_for_env = tmp
    if short and len(tmp) > 40:
        import secrets

        for _ in range(8):
            link = os.path.join(short, "aimip-" + secrets.token_hex(6))
            try:
                os.symlink(tmp, link)
            except FileExistsError:
                continue
            except OSError:
                break
            tmpdir_for_env = link
            break
    tempfile.tempdir = tmpdir_for_env
    os.environ["TMPDIR"] = tmpdir_for_env
    return tmp


def _load_job(out_dir: str) -> dict:
    real = os.path.realpath(out_dir)
    with open(os.path.join(real, "config.yaml"), encoding="utf-8") as fh:
        job = json.load(fh)
    if os.path.realpath(job.get("out_dir", "")) != real:
        raise SystemExit(f"config.yaml out_dir {job.get('out_dir')!r} does not match {real}")
    return job


# ------------------------------------------------------------------ monthly-mean netCDF writer (fme-like layout)

class MonthlyWriter:
    """Monthly means of one realm, written month by month to <out>/<realm>/monthly_mean_predictions.nc.

    With *levels*, every variable gets a `level` dimension: (sample, time, level, lat, lon)."""

    def __init__(self, path: str, names: list, lat, lon, n_members: int, attrs: dict | None = None,
                 extra: dict | None = None, levels=None, level_units: str = "hPa"):
        import netCDF4
        import numpy as np

        self.np = np
        self.path = path
        self.n_members = int(n_members)
        self.lat = np.asarray(lat, dtype="f8")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.ds = netCDF4.Dataset(path + ".part", "w", format="NETCDF4")
        self.ds.createDimension("sample", n_members)
        self.ds.createDimension("time", None)
        self.ds.createDimension("lat", len(lat))
        self.ds.createDimension("lon", len(lon))
        dims: tuple = ("sample", "time", "lat", "lon")
        chunks: tuple = (1, 1, len(lat), len(lon))
        if levels is not None:
            self.ds.createDimension("level", len(levels))
            lv = self.ds.createVariable("level", "f8", ("level",))
            lv[:] = np.asarray(levels, dtype="f8")
            lv.units = level_units
            dims = ("sample", "time", "level", "lat", "lon")
            chunks = (1, 1, len(levels), len(lat), len(lon))
        for name, vals, units in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            v = self.ds.createVariable(name, "f8", (name,))
            v[:] = np.asarray(vals, dtype="f8")
            v.units = units
        t = self.ds.createVariable("time", "f8", ("time",))
        t.units, t.calendar, t.long_name = TIME_UNITS, "proleptic_gregorian", "first day of the month"
        vt = self.ds.createVariable("valid_time", "f8", ("sample", "time"))
        vt.units, vt.calendar = TIME_UNITS, "proleptic_gregorian"
        self.ds.createVariable("counts", "i4", ("sample", "time"))
        self.vars = {}
        for n in names:
            meta = (extra or {}).get(n, {})
            v = self.ds.createVariable(
                n,
                "f4",
                dims,
                zlib=True,
                complevel=1,
                shuffle=True,
                chunksizes=chunks,
                fill_value=np.float32(np.nan),
            )
            for k, val in meta.items():
                setattr(v, k, val)
            self.vars[n] = v
        for k, val in (attrs or {}).items():
            setattr(self.ds, k, val)
        self.months: list = []                   # month labels in time order (shared by all members)

    def _index(self, month) -> int:
        if month not in self.months:
            self.months.append(month)
            self.months.sort()
        return self.months.index(month)

    def write(self, member: int, month, fields: dict, count: int) -> None:
        np = self.np
        is_new = month not in self.months
        i = self._index(month)
        day = (np.datetime64(str(month) + "-01") - np.datetime64("1970-01-01")).astype("timedelta64[D]").astype(float)
        self.ds["time"][i] = day
        if is_new:
            self.ds["valid_time"][:, i] = day
            self.ds["counts"][:, i] = 0
            for v in self.vars.values():
                v[:, i, ...] = np.nan
        self.ds["valid_time"][member, i] = day
        self.ds["counts"][member, i] = int(count)
        for n, arr in fields.items():
            self.vars[n][member, i, ...] = arr

    def close(self) -> None:
        self.ds.close()
        os.replace(self.path + ".part", self.path)


class MonthAccumulator:
    def __init__(self, torch):
        self.torch = torch
        self.month, self.sum, self.n = None, None, 0

    def add(self, month, x):
        flushed = None
        if self.month is not None and month != self.month:
            flushed = self.pop()
        if self.sum is None:
            self.month, self.sum, self.n = month, self.torch.zeros_like(x, dtype=self.torch.float64), 0
        self.sum += x.double()
        self.n += 1
        return flushed

    def pop(self):
        if self.sum is None:
            return None
        out = (self.month, (self.sum / self.n).float().cpu().numpy(), self.n)
        self.month, self.sum, self.n = None, None, 0
        return out


class ExtraOutputs:
    """The `--output` files of an emulator job (resolved by aimip/outputs.py), at the run directory's top level.

    Per file: the state at every step, the mean over blocks of steps (optionally only a range of blocks), or monthly
    means, of the requested variables (all if none are named). The job calls add() with every step's states as
    groups of (names, tensor), the tensor's first dimension running over the names. Block sums stay on the device
    and cover only the requested variables. The time of a value is the mean time of its steps, as fme labels its
    coarsened outputs. *post(name, array)* converts a field before it is written (units, grid order)."""

    def __init__(self, out_dir: str, resolved: list, *, lat, lon, n_members: int, units: dict | None = None,
                 levels=None, level_names=(), attrs: dict | None = None, post=None):
        import netCDF4
        import numpy as np

        self.np = np
        self.post = post or (lambda name, arr: arr)
        self.units = units or {}
        self.levels = levels
        self.level_names = set(level_names)
        self.n_members = int(n_members)
        self.lat, self.lon = np.asarray(lat, "f8"), np.asarray(lon, "f8")
        self.items = []
        for r in resolved:
            path = os.path.join(out_dir, r["file"])
            ds = netCDF4.Dataset(path + ".part", "w", format="NETCDF4")
            ds.createDimension("sample", self.n_members)
            ds.createDimension("time", None)
            ds.createDimension("lat", len(self.lat))
            ds.createDimension("lon", len(self.lon))
            for name, vals, u in (("lat", self.lat, "degrees_north"), ("lon", self.lon, "degrees_east")):
                v = ds.createVariable(name, "f8", (name,))
                v[:] = vals
                v.units = u
            for tn, dims in (("time", ("time",)), ("valid_time", ("sample", "time"))):
                v = ds.createVariable(tn, "f8", dims)
                v.units, v.calendar = TIME_UNITS, "proleptic_gregorian"
                v.long_name = "mean time of the states in each value"
            ds.createVariable("counts", "i4", ("sample", "time")).long_name = "model states averaged"
            for k, val in (attrs or {}).items():
                setattr(ds, k, val)
            ds.aimip_output = r["request"]
            ds.description = r["description"]
            self.items.append({"r": r, "path": path, "ds": ds, "vars": {}, "acc": None, "months": []})

    def _ensure_vars(self, item, groups) -> list:
        """(group index, row, name) of the requested variables present in *groups*; creates them on first use."""
        want = item["r"]["names"]
        picks = [(gi, k, n) for gi, (names, _) in enumerate(groups) for k, n in enumerate(names)
                 if not want or n in want]
        ds = item["ds"]
        for _, _, n in picks:
            if n not in item["vars"]:
                if n in self.level_names and "level" not in ds.dimensions:     # only files with level variables
                    ds.createDimension("level", len(self.levels))
                    lv = ds.createVariable("level", "f8", ("level",))
                    lv[:] = self.np.asarray(self.levels, "f8")
                    lv.units = "hPa"
                dims = (("sample", "time", "level", "lat", "lon") if n in self.level_names
                        else ("sample", "time", "lat", "lon"))
                chunks = tuple(1 if d in ("sample", "time") else ds.dimensions[d].size for d in dims)
                v = ds.createVariable(
                    n,
                    "f4",
                    dims,
                    zlib=True,
                    complevel=1,
                    shuffle=True,
                    chunksizes=chunks,
                    fill_value=self.np.float32(self.np.nan),
                )
                if n in self.units:
                    v.units = self.units[n]
                item["vars"][n] = v
        return picks

    def _write(self, item, member: int, index: int, t_days: float, count: int, fields: dict) -> None:
        ds = item["ds"]
        cur_len = len(ds.dimensions["time"])
        if index >= cur_len:
            for slot in range(cur_len, index + 1):
                ds["time"][slot] = t_days
                ds["valid_time"][:, slot] = t_days
                ds["counts"][:, slot] = 0
                for v in item["vars"].values():
                    v[:, slot, ...] = self.np.nan
        else:
            ds["time"][index] = t_days
        ds["valid_time"][member, index] = t_days
        ds["counts"][member, index] = int(count)
        for n, arr in fields.items():
            item["vars"][n][member, index, ...] = self.post(n, arr)

    def add(self, member: int, step: int, t, groups) -> None:
        """*step*: 1-based step of this run; *t*: numpy datetime64 time of these states."""
        np = self.np
        t_days = float((np.datetime64(t, "s") - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "D"))
        for item in self.items:
            r = item["r"]
            picks = self._ensure_vars(item, groups)
            if r["freq"] == "monthly":
                month = np.datetime64(t, "M")
                acc = item["acc"]
                if acc is not None and acc["key"] != month:
                    self._flush_month(item, member)
                    acc = None
                if acc is None:
                    item["acc"] = acc = {"key": month, "sum": {}, "t": 0.0, "n": 0}
            else:
                block = int(r["block_steps"])
                i = (step - 1) // block
                if r["index_slice"] and not (r["index_slice"][0] <= i < r["index_slice"][1]):
                    continue
                acc = item["acc"]
                if acc is None:
                    item["acc"] = acc = {"key": i, "sum": {}, "t": 0.0, "n": 0}
            for gi, k, n in picks:
                x = groups[gi][1][k]
                x = x.double() if hasattr(x, "double") else np.asarray(x, "f8")
                acc["sum"][n] = x if n not in acc["sum"] else acc["sum"][n] + x
            acc["t"] += t_days
            acc["n"] += 1
            if r["freq"] != "monthly" and acc["n"] == int(r["block_steps"]):
                index = acc["key"] - (r["index_slice"][0] if r["index_slice"] else 0)
                self._write(item, member, index, acc["t"] / acc["n"], acc["n"], self._means(acc))
                item["acc"] = None

    def _means(self, acc) -> dict:
        out = {}
        for n, s in acc["sum"].items():
            m = s / acc["n"]
            out[n] = (m.float().cpu().numpy() if hasattr(m, "cpu") else m.astype("f4"))
        return out

    def _flush_month(self, item, member: int) -> None:
        acc = item["acc"]
        if acc is None or acc["n"] == 0:
            return
        months = item["months"]
        if acc["key"] not in months:
            months.append(acc["key"])
        self._write(item, member, months.index(acc["key"]), acc["t"] / acc["n"], acc["n"], self._means(acc))
        item["acc"] = None

    def end_member(self, member: int) -> None:
        for item in self.items:
            if item["r"]["freq"] == "monthly":
                self._flush_month(item, member)
            item["acc"] = None

    def close(self) -> None:
        for item in self.items:
            item["ds"].close()
            os.replace(item["path"] + ".part", item["path"])


# ------------------------------------------------------------------ DLESyM

class Unstable(Exception):
    """A month with non-finite values or an out-of-band global-mean t2m."""

    def __init__(self, month, member, why):
        super().__init__(f"member {member}: {why} in {month}")
        self.month, self.member, self.why = str(month), member, why


def _check_month(names, arr, lat, month, member):
    import numpy as np

    if not np.isfinite(arr).all():
        bad = [n for i, n in enumerate(names) if not np.isfinite(arr[i]).all()]
        raise Unstable(month, member, f"non-finite values in {', '.join(bad[:4])}")
    if "t2m" in names:
        w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, arr.shape[-1]))
        g = float((arr[names.index("t2m")] * w).sum() / w.sum())
        if not T2M_BAND_K[0] <= g <= T2M_BAND_K[1]:
            raise Unstable(month, member, f"global-mean t2m {g:.1f} K outside {T2M_BAND_K[0]:.0f}-{T2M_BAND_K[1]:.0f} K")


def _healpix_pad_backend(device: str = "cuda") -> str:
    """Select earth2grid's HEALPix padding backend and record it in emu-result.json.

    earth2grid is built with its CUDA padding kernel (`healpixpad_cuda`); if an environment was built without it,
    or if the active GPU's compute capability is outside the compiled CUDA arch list, fall back to the pure-PyTorch
    `indexing` backend and warn that DLESyM v1.1 values differ from the CUDA kernel."""
    try:
        import earth2grid.healpix._padding as hp_pad
        from earth2grid.healpix._padding import cuda as hp_cuda
    except ImportError:
        return "unavailable"
    if hp_pad.current_pad_backend() == hp_pad.PaddingBackends.cuda:
        if getattr(hp_cuda, "healpixpad_cuda", None) is None:
            hp_pad._backend = hp_pad.PaddingBackends.indexing
            _log("WARNING: healpixpad_cuda is not installed; using earth2grid's indexing padding (DLESyM v1.1 values "
                 "differ from the CUDA kernel). Rebuild with install/install-container.sh or install/install-native.sh --with-emu.")
        elif device.startswith("cuda"):
            import torch
            from .safe_pickle import cuda_arch_list_supports_cap, resolve_compiled_cuda_arch_list

            get_cap = getattr(torch.cuda, "get_device_capability", None)
            if callable(get_cap) and torch.cuda.is_available():
                dev_idx = (
                    int(device.split(":", 1)[1])
                    if ":" in device and device.split(":", 1)[1].isdigit()
                    else 0
                )
                maj, minr = get_cap(dev_idx)
                arch_str = resolve_compiled_cuda_arch_list()
                if not cuda_arch_list_supports_cap(arch_str, int(maj), int(minr)):
                    hp_pad._backend = hp_pad.PaddingBackends.indexing
                    _log(f"WARNING: GPU compute capability {maj}.{minr} is outside healpixpad_cuda build list "
                         f"({arch_str}); falling back to earth2grid indexing padding.")
    return hp_pad.current_pad_backend().name


def _dlesym_model(job: dict, device: str):
    from earth2studio.models.auto import Package

    _log(f"earth2grid HEALPix padding backend: {_healpix_pad_backend(device)}")

    pkg = Package(job["package_dir"], cache=False)
    if job["flavor"] == "v0":
        from earth2studio.models.px.dlesym_v0_isccp_era5 import DLESyMv0_ISCCP_ERA5LatLon as M

        model = M.load_model(pkg, use_ttr=True)
    else:
        from earth2studio.models.px import DLESyMLatLon

        model = DLESyMLatLon.load_model(pkg, version=job["version"])
    return model.to(device)


def month_weights(t, starts) -> tuple[int, float]:
    """(k, w): the value at time *t* is (1 - w) * month[k] + w * month[k + 1], linear in time between the month-start
    stamps *starts* (numpy datetime64, ascending), as the authors' DLESyM AIMIP forcing (monthly -> daily `interp`)."""
    import numpy as np

    t = np.datetime64(t, "ns")
    starts = np.asarray(starts).astype("datetime64[ns]")
    k = int(np.searchsorted(starts, t, side="right")) - 1
    if k == len(starts) - 1 and k >= 1 and t == starts[-1]:
        return k - 1, 1.0                   # exactly the last stamp
    if k < 0 or k + 1 >= len(starts):
        raise SystemExit(f"the prescribed SST does not cover {t} (forcing {starts[0]} .. {starts[-1]})")
    return k, float((t - starts[k]) / (starts[k + 1] - starts[k]))


class PrescribedSST:
    """AIMIP SST (Zenodo 17065758, 0.25 deg monthly, stamped at the first of each month) on DLESyM's HEALPix grid.

    Land cells are filled with the model's own SST NaN interpolation and the field is mapped with the model's own
    lat-lon -> HEALPix regridder, exactly as Earth2Studio prepares the SST of the ERA5 initial state. As a front and
    rear hook it replaces the SST of every input and output lead time, so the atmosphere and the ocean coupling see the
    prescribed SST (the authors' "ground-truth" ocean model) and the ocean output is the prescribed SST."""

    def __init__(self, model, path: str, device: str):
        import netCDF4
        import numpy as np

        self.model, self.device = model, device
        self.ds = netCDF4.Dataset(path)
        lat = np.asarray(self.ds["latitude"][:], "f8")
        lon = np.asarray(self.ds["longitude"][:], "f8")
        if lat.shape != (721,) or lon.shape != (1440,) or abs(lat[0] - 90) > 1e-6 or abs(lon[1] - 0.25) > 1e-6:
            raise SystemExit(f"{path}: expected the 0.25-degree grid 90..-90, 0..359.75")
        tv = self.ds["time"]
        dates = netCDF4.num2date(tv[:], tv.units, getattr(tv, "calendar", "standard"),
                                 only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        self.starts = np.array([np.datetime64(d.replace(tzinfo=None), "ns") for d in dates])
        if not all(np.datetime64(s, "D") == np.datetime64(np.datetime64(s, "M"), "D") for s in self.starts):
            raise SystemExit(f"{path}: SST time stamps are not month starts")
        self.lat, self.lon = lat, lon
        sst0 = np.ma.filled(self.ds["sea_surface_temperature"][0], np.nan)
        self.land_mask = ~np.isfinite(sst0)
        if "land_sea_mask" in self.ds.variables:
            lsm0 = np.ma.filled(self.ds["land_sea_mask"][0], 0.0)
            if lsm0.shape == self.land_mask.shape:
                self.land_mask = self.land_mask | (lsm0 >= 0.5)
        self.cache: dict = {}
        self.used: set = set()

    def _month(self, k: int):
        from collections import OrderedDict

        import numpy as np
        import torch

        if k not in self.cache:
            v = np.ma.filled(self.ds["sea_surface_temperature"][k], np.nan).astype("f4")
            x = torch.from_numpy(v)[None, None, None, None]
            coords = OrderedDict(batch=np.zeros(1), time=np.zeros(1), lead_time=np.zeros(1),
                                 variable=np.array(["sst"]), lat=self.lat, lon=self.lon)
            filled = self.model._nan_interpolate_sst(x, coords)
            hpx = self.model.to_hpx(filled.to(self.device))[0, 0, 0, 0]
            if not torch.isfinite(hpx).all():
                raise SystemExit(f"prescribed SST month {self.starts[k]} has non-finite values on HEALPix")
            self.cache = {kk: vv for kk, vv in self.cache.items() if kk >= k - 1}   # the two months in use
            self.cache[k] = hpx
            self.used.add(k)
        return self.cache[k]

    def at(self, t):
        k, w = month_weights(t, self.starts)
        return (1.0 - w) * self._month(k) + w * self._month(k + 1)

    def hook(self, x, coords):
        import numpy as np
        import torch

        if x.is_inference() and not torch.is_inference_mode_enabled():
            x = x.clone()   # Earth2Studio's tensors come from inference mode; in-place updates need a normal tensor
        vi = list(coords["variable"]).index("sst")
        for ti, t0 in enumerate(coords["time"]):
            for li, lt in enumerate(coords["lead_time"]):
                x[:, ti, li, vi] = self.at(np.datetime64(t0) + lt)
        return x, coords


def stage_dlesym(out_dir: str, job: dict) -> None:
    import numpy as np
    import torch
    from earth2studio.data import ARCO_ERA5
    from earth2studio.data.utils import fetch_data

    model = _dlesym_model(job, "cpu")
    ic = model.input_coords()
    t0 = np.array([np.datetime64(job["start"])])
    x, coords = fetch_data(source=ARCO_ERA5(cache=False), time=t0, variable=np.array(ic["variable"]),
                           lead_time=ic["lead_time"], device="cpu")
    # ERA5 SST is NaN over land; DLESyM fills those cells internally (dlesym.py:1564-1590).
    names = [str(v) for v in coords.get("variable", ic["variable"])]
    nan_vars = [n for i, n in enumerate(names) if not torch.isfinite(x[..., i, :, :]).all()]
    if [n for n in nan_vars if n != "sst"]:
        raise SystemExit(f"ERA5 initial state has non-finite values in {nan_vars} (only sst may, over land)")
    target = os.path.join(out_dir, "ic_era5.pt")
    torch.save({"x": x, "coords": {k: np.asarray(v) for k, v in coords.items()}, "start": job["start"],
                "model": job["model"]}, target + ".part")
    os.replace(target + ".part", target)
    print(
        f"[aimip.emu_job] STAGED {job['model']} {tuple(x.shape)} variables={len(ic['variable'])} -> {target}",
        file=sys.stderr,
        flush=True,
    )


def _mask_dlesym_ocean_fields(fields: dict, ocean_land_mask) -> dict:
    """Mask land grid cells to NaN in DLESyM ocean monthly outputs after stability checks."""
    import numpy as np

    if ocean_land_mask is None or "sst" not in fields:
        return fields
    sst_arr = np.asarray(fields["sst"], dtype=np.float32)
    if sst_arr.shape != ocean_land_mask.shape:
        return fields
    out = dict(fields)
    out["sst"] = np.where(ocean_land_mask, np.float32(np.nan), sst_arr)
    return out


def run_dlesym(out_dir: str, job: dict) -> dict:
    from collections import OrderedDict

    import numpy as np
    import torch

    requested_device = str(job.get("device", "cuda"))
    if requested_device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit(
                f"{requested_device} requested for {job.get('model', 'dlesym')}, "
                "but CUDA is unavailable in this job; refusing silent CPU fallback."
            )
        dev = requested_device
    elif requested_device == "cpu":
        dev = "cpu"
    else:
        raise SystemExit(f"Unsupported device {requested_device!r} for {job.get('model', 'dlesym')}.")
    model = _dlesym_model(job, dev)
    sst = None
    if job.get("sst_forcing"):
        sst = PrescribedSST(model, job["sst_forcing"], dev)
        model.front_hook = sst.hook      # Earth2Studio applies both on the HEALPix grid around every coupled step
        model.rear_hook = sst.hook
        _log(f"prescribed SST from {job['sst_forcing']} ({sst.starts[0]} .. {sst.starts[-1]})")
    staged = torch.load(os.path.join(out_dir, "ic_era5.pt"), weights_only=False)
    ocean_land_mask = sst.land_mask if sst is not None else None
    if ocean_land_mask is None:
        staged_vars = [str(v) for v in staged.get("coords", {}).get("variable", ())]
        if "sst" in staged_vars:
            sst_vi = staged_vars.index("sst")
            ic_sst = staged["x"][0, 0, -1, sst_vi].detach().cpu().numpy()
            if not np.isfinite(ic_sst).all():
                ocean_land_mask = ~np.isfinite(ic_sst)
    start = np.datetime64(job["start"])
    end = start + np.timedelta64(6 * int(job["steps"]), "h")
    hours_per_step = int(model.atmos_output_times[-1] / np.timedelta64(1, "h"))
    n_iter = int(np.ceil(6 * int(job["steps"]) / hours_per_step))
    n_members = int(job["members"])
    attrs = {"source": f"{job['model']} (Earth2Studio DLESyM, checkpoint {job['version']})", "start": job["start"],
             "aimip_family": "e2s-dlesym"}
    if sst is not None:
        attrs["sst"] = ("prescribed: AIMIP Phase 1 forcing (Zenodo 17065758), linear in time between the monthly "
                        "stamps, land filled internally for HEALPix stepping and masked to NaN over land in ocean files")
    files = {"atmosphere": "atmosphere/monthly_mean_predictions.nc", "ocean": "ocean/monthly_mean_predictions.nc",
             "precip": "atmosphere/monthly_precip.nc"}
    precip_meta = {"tp6": {"long_name": "monthly mean of tp6 = log(P + eps) - log(eps)"},
                   "tp6_exp": {"long_name": "monthly mean of exp(tp6)"},
                   "tp06": {"units": "m per 6 h", "long_name": "6-hour precipitation, monthly mean",
                            "comment": f"eps * (mean(exp(tp6)) - 1), eps = {TP6_EPS} (inferred from the authors' pipeline)"}}
    writers: dict = {}
    written: dict = {}

    def flush(key, names, member, done):
        month, arr, count = done
        _check_month(names, arr, writers[key].lat, month, member)
        fields = {n: arr[i] for i, n in enumerate(names)}
        if key == "ocean":
            fields = _mask_dlesym_ocean_fields(fields, ocean_land_mask)
        elif key == "precip":
            fields["tp06"] = (TP6_EPS * (arr[1].astype("f8") - 1.0)).astype("f4")
        writers[key].write(member, month, fields, count)
        written[key] = written.get(key, 0) + 1

    extra_box: dict = {}

    def extra_add(member, t, names, x, lat, lon):
        """--output files: the atmosphere state at every 6-h step (aimip/outputs.py)."""
        if "w" not in extra_box:
            extra_box["w"] = ExtraOutputs(out_dir, job["outputs"], lat=lat, lon=lon, n_members=n_members, attrs=attrs)
        step = int((np.datetime64(t, "s") - np.datetime64(start, "s")) / np.timedelta64(6, "h"))
        extra_box["w"].add(member, step, t, [(names, x)])

    def extra_end(member):
        if "w" in extra_box:
            extra_box["w"].end_member(member)

    unstable = None
    try:
        _dlesym_members(model, staged, job, end, n_iter, hours_per_step, writers, files, attrs, precip_meta,
                        flush, n_members, dev, extra_add if job.get("outputs") else None, extra_end)
    except Unstable as exc:
        unstable = exc
        _log(f"UNSTABLE {exc}: the run stops; months before it are written")
    for w in writers.values():
        w.close()
    if "w" in extra_box:
        extra_box["w"].close()
    out = {"iterations_per_member": n_iter, "hours_per_iteration": hours_per_step, "months_written": written,
           "members": n_members, "healpix_pad_backend": _healpix_pad_backend(dev)}
    if sst is not None:
        used = sorted(sst.used)
        out["prescribed_sst"] = {"file": job["sst_forcing"], "months_used": len(used),
                                 "first": str(sst.starts[used[0]])[:10] if used else None,
                                 "last": str(sst.starts[used[-1]])[:10] if used else None}
    if unstable is not None:
        out.update({"unstable_from": unstable.month, "unstable_member": unstable.member, "unstable_reason": unstable.why})
    return out


def _dlesym_members(model, staged, job, end, n_iter, hours_per_step, writers, files, attrs, precip_meta, flush,
                    n_members, dev, extra_add=None, extra_end=None):
    from collections import OrderedDict

    import numpy as np
    import torch

    fresh_seed = torch.initial_seed()      # reset torch's global RNG per member so member results are order-independent
    for member in range(n_members):
        seed = int(job["seed"]) + member
        # Every member starts from the same initial process RNG state; members differ through the model's own noise
        # generator below (`seed + member`).
        torch.manual_seed(fresh_seed)
        if getattr(model, "use_cln", False):
            model.set_rng(seed)            # v1.1 samples conditional-layer-norm noise every step
        it = model.create_iterator(staged["x"].to(dev), OrderedDict(staged["coords"]))
        next(it)                           # the initial state
        acc: dict = {}
        names_of: dict = {}
        tw = time.time()
        for _ in range(n_iter):
            y, yc = next(it)
            for realm, fn in (("atmosphere", model.retrieve_valid_atmos_outputs),
                              ("ocean", model.retrieve_valid_ocean_outputs)):
                ya, yac = fn(y, yc)
                names = [str(v) for v in yac["variable"]]
                base = np.asarray(yac["time"])[0]
                leads = np.asarray(yac["lead_time"])
                step_h = int((leads[1] - leads[0]) / np.timedelta64(1, "h")) if len(leads) > 1 else hours_per_step
                groups = []
                if "tp6" in names:         # accumulate exp(tp6) too: its monthly mean gives P = eps * (mean - 1)
                    k = names.index("tp6")
                    tp = ya[..., k:k + 1, :, :]
                    groups.append(("precip", torch.cat([tp, torch.exp(tp.double()).to(ya.dtype)], dim=-3), ["tp6", "tp6_exp"]))
                    keep = [i for i, v in enumerate(names) if v != "tp6"]
                    ya, names = ya[..., keep, :, :], [names[i] for i in keep]
                groups.insert(0, (realm, ya, names))
                for key, fields, fnames in groups:
                    if key not in writers:
                        all_names = fnames + (["tp06"] if key == "precip" else [])
                        writers[key] = MonthlyWriter(os.path.join(job["out_dir"], files[key]), all_names, np.asarray(yac["lat"]),
                                                     np.asarray(yac["lon"]), n_members, attrs=attrs,
                                                     extra=precip_meta if key == "precip" else None)
                    names_of[key] = fnames
                    a = acc.setdefault(key, MonthAccumulator(torch))
                    for j, lt in enumerate(leads):
                        t = base + lt
                        if t > end:
                            break
                        if extra_add is not None and key == "atmosphere":
                            extra_add(member, t, fnames, fields[0, j] if fields.dim() == 5 else fields[0, 0, j],
                                      np.asarray(yac["lat"]), np.asarray(yac["lon"]))
                        if key == "precip":
                            t = t - np.timedelta64(step_h // 2, "h")   # a 6-h accumulation belongs to its interval
                        done = a.add(np.datetime64(t, "M"), fields[0, j] if fields.dim() == 5 else fields[0, 0, j])
                        if done is not None:
                            flush(key, fnames, member, done)
        for key, a in acc.items():
            done = a.pop()
            if done is not None:
                flush(key, names_of[key], member, done)
        if extra_end is not None:
            extra_end(member)
        _log(f"member {member} seed {seed} done in {time.time() - tw:.1f}s")


# ------------------------------------------------------------------ ArchesClimate-SSP

def _arches_code_dir(data_root: str | None = None) -> str:
    """Resolve `$AIMIP_DATA/code/ArchesClimate-SSP` (downloaded from its author at first use)."""
    override = os.environ.get("AIMIP_ARCHES_CODE")
    if override:
        if os.path.isdir(override):
            return override
        raise FileNotFoundError(f"AIMIP_ARCHES_CODE does not exist: {override}")
    candidates: list[str] = []
    if data_root:
        candidates.append(os.path.join(data_root, "code", "ArchesClimate-SSP"))
    env_data = os.environ.get("AIMIP_DATA")
    if env_data:
        candidates.append(os.path.join(env_data, "code", "ArchesClimate-SSP"))
    for home_var in ("AIMIP_HOME", "AIMIP_PLAYGROUND"):
        root = os.environ.get(home_var)
        if root:
            candidates.append(os.path.join(root, "data", "code", "ArchesClimate-SSP"))
    for cand in candidates:
        if os.path.isdir(cand):
            return cand
    target = candidates[0] if candidates else "$AIMIP_DATA/code/ArchesClimate-SSP"
    raise FileNotFoundError(
        f"ArchesClimate-SSP source directory not found at {target}; "
        "run `aimip fetch -m archesclimate-ssp` first."
    )


def run_arches(out_dir: str, job: dict) -> dict:
    tmp = os.environ.get("AIMIP_EMU_TMP") or tempfile.gettempdir()
    data_root = os.path.dirname(os.path.dirname(job["memmap_dir"]))
    # The package reads its statistics through importlib.resources (ArchesClimate/stats/); the data tree may be
    # read-only, so a private copy of the code gets the downloaded statistics file linked in.
    from .errors import ValidationError
    from .setup_data import compute_arches_tree_digest, verify_arches_code_dir
    from .validators import validate_safe_path

    if job.get("code_dir"):
        src = validate_safe_path(str(job["code_dir"]), label="ArchesClimate-SSP code_dir")
    else:
        src = _arches_code_dir(data_root)
    is_ovr = bool(job.get("code_is_override", False) or os.environ.get("AIMIP_ARCHES_CODE"))
    if is_ovr:
        exp_sha = job.get("code_tree_sha256")
        exp_files = job.get("code_tree_files")
        if exp_sha is None or exp_files is None:
            raise ValidationError(
                f"Refusing unverified AIMIP_ARCHES_CODE override ({src}): "
                "code_tree_sha256 and code_tree_files must be pinned in the job manifest."
            )
        got_sha, got_files = compute_arches_tree_digest(src)
        if got_files != int(exp_files) or got_sha.lower() != str(exp_sha).lower():
            raise ValidationError(
                f"Refusing tampered ArchesClimate-SSP override ({src}): expected "
                f"{exp_files} files / {exp_sha}, got {got_files} / {got_sha}."
            )
    else:
        verify_arches_code_dir(os.path.dirname(os.path.dirname(src)))
    code_root = os.path.join(tmp, "code")
    if os.path.lexists(code_root):
        shutil.rmtree(code_root)
    os.makedirs(code_root, mode=0o700, exist_ok=True)
    dst = os.path.join(code_root, "ArchesClimate")
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(".git", "*.ipynb", "logs"))
    for walk_root, _, _ in os.walk(dst, followlinks=False):
        if not os.path.islink(walk_root):
            os.chmod(walk_root, 0o700)
    stats_link = os.path.join(dst, "stats", "cmip_stats_new_ozone.pt")
    if os.path.lexists(stats_link):
        os.unlink(stats_link)
    os.symlink(job["stats_file"], stats_link)
    sys.path[:0] = [code_root, dst]          # `ArchesClimate.*` and the repo's top-level `analysis`

    import inspect

    import hydra
    import numpy as np
    import torch
    from omegaconf import open_dict

    import ArchesClimate
    from ArchesClimate.analysis.compare_runs import load_run_all_vars, load_run_lev, load_run_level_all

    if not os.path.realpath(ArchesClimate.__file__).startswith(os.path.realpath(dst)):
        raise SystemExit(f"ArchesClimate imported from {ArchesClimate.__file__}, expected the private copy {dst}")
    torch.manual_seed(int(job["seed"]))
    dotlist = [
        f"dataloader.dataset.path={job['memmap_dir']}",
        f"dataloader.dataset.forcings_path={job['reference_dir']}/",
        f"cluster.data_path={data_root}/",
        f"cluster.work_path={tmp}/",
        "dataloader.dataset.skip_pf=true",
    ]
    # Not load_module(): with a directory it loads the NEWEST *.ckpt it finds (base_module.py:79-117), so an extra file
    # would replace the pinned weights. Perform the same steps directly with the verified checkpoint file.
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(os.path.join(job["model_dir"], "config.yaml"))
    cfg.merge_with_dotlist(dotlist)
    module = hydra.utils.instantiate(cfg.module.module, cfg.module)
    if not os.path.isfile(job["checkpoint"]):
        raise SystemExit(f"checkpoint {job['checkpoint']} is not a file")
    module.init_from_ckpt(job["checkpoint"], ckpt_fname=None, missing_warning=False, use_ema=True)
    module = module.to("cuda").eval()
    ds_cfg = cfg.dataloader.dataset
    sig = inspect.signature(hydra.utils.get_class(ds_cfg._target_).__init__).parameters
    dropped = []
    if not any(p.kind == p.VAR_KEYWORD for p in sig.values()):
        dropped = [k for k in list(ds_cfg.keys()) if k != "_target_" and k not in sig]
        with open_dict(ds_cfg):
            for k in dropped:
                ds_cfg.pop(k)
    _log(f"dataset keys unknown to the public code, dropped: {dropped}")
    dataset = hydra.utils.instantiate(ds_cfg, domain=job["domain"], limit_examples=0, skip_pf=True)
    # The scenario reaches the dataset only through domain + the checkpoint's val/test filters: verify the file opened.
    ds_files = [str(f) for f in (getattr(dataset, "files", None) or [])]
    filters = {k: list(ds_cfg.get(k) or []) for k in ("val_filter", "test_filter")}
    _log(f"dataset files: {ds_files}; filters: {filters}")
    tag = f"_{job['scenario']}_interpolation.memmap"
    if len(ds_files) != 1 or tag not in ds_files[0]:
        raise SystemExit(f"domain {job['domain']!r} opened {ds_files}, expected exactly one file containing {tag!r}")
    steps = int(job["steps"])
    if len(dataset) < steps:
        raise SystemExit(f"scenario {job['scenario']} has {len(dataset)} usable months, fewer than --steps {steps}")
    chunks = os.path.join(tmp, "rollout")
    os.makedirs(chunks, exist_ok=True)
    tw = time.time()
    with torch.inference_mode():
        module.generate_rollouts(cfg=cfg, batch_index=0, test_dataset=dataset, target_name=job["domain"],
                                 out_dir=chunks, start_member=0, end_member=1, flat_forcings=False,
                                 num_rollout_steps=steps, num_perturbations_per_member=1, debug=False,
                                 seed_index=0, save_all_vars=True)
    torch.cuda.synchronize()
    roll_s = time.time() - tw
    surf = load_run_all_vars(chunks, dataset.data_mean["surface"].squeeze(-3), dataset.data_std["surface"].squeeze(-3))[0].numpy()
    lvl = load_run_level_all(chunks, dataset.data_mean["level"], dataset.data_std["level"])[0].numpy()
    lev = load_run_lev(chunks, dataset.data_mean["lev"].squeeze(0), dataset.data_std["lev"].squeeze(0))[0].numpy()
    n = surf.shape[0]
    if n != steps:
        raise SystemExit(f"rollout returned {n} months, expected {steps}")
    lat = np.linspace(-89.375, 89.375, 144)
    lon = np.linspace(1.25, 358.75, 144)
    y0, m0 = (int(v) for v in job["first_output_month"].split("-"))
    months = [np.datetime64(f"{y0 + (m0 - 1 + k) // 12:04d}-{(m0 - 1 + k) % 12 + 1:02d}", "M") for k in range(n)]
    units = {"tas": "K", "psl": "Pa", "ps": "Pa", "pr": "kg m-2 s-1", "uas": "m s-1", "vas": "m s-1",
             "net_flux": "W m-2", "evspsbl": "kg m-2 s-1"}
    surf_names = [str(v) for v in cfg.module.surface_variables]
    attrs = {"source": f"ArchesClimate-SSP deterministic, IPSL-CM6A-LR r1i1p1f1 {job['scenario']} from 2015",
             "aimip_family": "arches", "first_output_month": job["first_output_month"]}
    w = MonthlyWriter(os.path.join(out_dir, "atmosphere", "monthly_mean_predictions.nc"), surf_names, lat, lon, 1,
                      attrs=attrs, extra={v: {"units": units.get(v, "")} for v in surf_names})
    for k in range(n):
        w.write(0, months[k], {v: surf[k, i] for i, v in enumerate(surf_names)}, 1)
    w.close()
    thetao = lev.astype("f4")
    if float(np.nanmean(thetao[:, 0])) > 100.0:
        thetao = thetao - 273.15
    wo = MonthlyWriter(os.path.join(out_dir, "ocean", "monthly_mean_predictions.nc"), ["thetao_0"], lat, lon, 1,
                       attrs=attrs, extra={"thetao_0": {"units": "degC", "long_name": "sea water potential temperature, top level"}})
    for k in range(n):
        wo.write(0, months[k], {"thetao_0": thetao[k, 0]}, 1)
    wo.close()
    _write_levels(os.path.join(out_dir, "atmosphere", "monthly_levels.nc"), lvl, [str(v) for v in cfg.module.level_variables],
                  np.array([p / 100.0 for p in cfg.module.pressure_levels]), lat, lon, months, "level", "hPa", attrs)
    _write_levels(os.path.join(out_dir, "ocean", "monthly_thetao.nc"), thetao[:, None], ["thetao"],
                  np.array(list(cfg.module.depth_levels), dtype="f8"), lat, lon, months, "depth", "m", attrs)
    shutil.rmtree(chunks, ignore_errors=True)
    tas = surf[:, surf_names.index("tas")] if "tas" in surf_names else None
    first_year = None
    if tas is not None:
        wgt = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
        first_year = float((tas[: min(12, n)] * wgt).sum(axis=(1, 2)).mean() / wgt.sum())
    return {"months": n, "first_month": str(months[0]), "last_month": str(months[-1]), "rollout_seconds": round(roll_s, 1),
            "global_mean_tas_first_12_months_K": first_year, "dropped_dataset_keys": dropped,
            "dataset_files": ds_files, "dataset_filters": filters}


def _write_levels(path, arr, names, levels, lat, lon, months, dim, units, attrs) -> None:
    """(time, var, level, lat, lon) -> one netCDF with (time, level, lat, lon) per variable."""
    import netCDF4
    import numpy as np

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with netCDF4.Dataset(path + ".part", "w") as ds:
        ds.createDimension("time", len(months))
        ds.createDimension(dim, len(levels))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        t = ds.createVariable("time", "f8", ("time",))
        t.units, t.calendar = TIME_UNITS, "proleptic_gregorian"
        t[:] = [(np.datetime64(str(m) + "-01") - np.datetime64("1970-01-01")).astype("timedelta64[D]").astype(float) for m in months]
        lv = ds.createVariable(dim, "f8", (dim,))
        lv[:], lv.units = levels, units
        for name, vals, u in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            v = ds.createVariable(name, "f8", (name,))
            v[:], v.units = vals, u
        for i, n in enumerate(names):
            v = ds.createVariable(
                n,
                "f4",
                ("time", dim, "lat", "lon"),
                zlib=True,
                complevel=1,
                shuffle=True,
                chunksizes=(1, len(levels), len(lat), len(lon)),
                fill_value=np.float32(np.nan),
            )
            v[:] = arr[:, i]
        for k, val in attrs.items():
            setattr(ds, k, val)
    os.replace(path + ".part", path)


# ------------------------------------------------------------------ ArchesWeather / ArchesWeatherGen (geoarches)

# Buffers the backbone computes when it is built (the checkpoints do not store them).
AW_OK_MISSING = ("attn.earth_position_index",)
# geoarches name -> (output name, units); geopotential is written as geopotential height zg = z / g0.
AW_SURFACE_OUT = {"10m_u_component_of_wind": ("uas", "m s-1"), "10m_v_component_of_wind": ("vas", "m s-1"),
                  "2m_temperature": ("tas", "K"), "mean_sea_level_pressure": ("psl", "Pa"),
                  "sea_surface_temperature": ("sst", "K"), "sea_ice_cover": ("sic", "1")}
AW_LEVEL_OUT = {"geopotential": ("zg", "m"), "u_component_of_wind": ("ua", "m s-1"),
                "v_component_of_wind": ("va", "m s-1"), "temperature": ("ta", "K"),
                "specific_humidity": ("hus", "kg kg-1"), "vertical_velocity": ("wap", "Pa s-1")}
G0 = 9.80665


def _geoarches_code() -> str:
    """Verify the pinned geoarches tree next to this interpreter's environment and import it from there."""
    from .geoarches_src import GEOARCHES_COMMIT, code_dir, verify

    root = code_dir()
    if os.environ.get("AIMIP_GEOARCHES_CODE"):
        _log(f"WARNING: geoarches from AIMIP_GEOARCHES_CODE={root}; the pinned tree digest is not checked")
    else:
        verify(root)
    # A native tree is writable by its owner: bytecode written into it would change the tree digest for the next run.
    sys.dont_write_bytecode = True
    sys.path.insert(0, root)
    import geoarches

    if not os.path.realpath(geoarches.__file__).startswith(os.path.realpath(root) + os.sep):
        raise SystemExit(f"geoarches imported from {geoarches.__file__}, expected {root}")
    _log(f"geoarches {GEOARCHES_COMMIT[:12]} from {root}")
    return root


def _aw_module(model_dir: str, dotlist: list, torch, allow_unexpected: tuple = ()):
    """Build one geoarches module from its config and load the pinned checkpoint file (weights only, no pickle).

    Not geoarches' load_module(): it loads the newest *.ckpt in the directory with weights_only=False and ignores
    every key mismatch. Here only the buffers in AW_OK_MISSING may be missing, and only keys with a prefix in
    *allow_unexpected* may be left unused."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from .emu_catalog import AW_CKPT

    cfg = OmegaConf.load(os.path.join(model_dir, "config.yaml"))
    cfg.merge_with_dotlist(list(dotlist))
    module = instantiate(cfg.module.module, cfg.module, cfg.stats)
    ckpt = torch.load(os.path.join(model_dir, AW_CKPT), map_location="cpu", weights_only=True)
    res = module.load_state_dict(ckpt["state_dict"], strict=False)
    bad_missing = [k for k in res.missing_keys if not k.endswith(AW_OK_MISSING)]
    bad_unused = [k for k in res.unexpected_keys if not k.startswith(allow_unexpected)] if allow_unexpected else list(res.unexpected_keys)
    if bad_missing or bad_unused:
        raise SystemExit(f"{model_dir}: checkpoint does not match the model (missing {bad_missing[:4]}, "
                         f"unused {bad_unused[:4]})")
    unused = len(res.unexpected_keys)
    return module.eval(), cfg, unused


def _aw_write_restart(path: str, job: dict, saved: list, *, valid_time: str, step_index: int, month: str,
                      sv: list, lv: list, levels: list, lat_internal, lon_internal) -> None:
    """Write the states the next step needs, per member, exactly as the model consumes them.

    state_* / prev_state_*: normalized float32 tensors on geoarches' internal grid (latitude north first, longitude
    rolled by half the globe); surface SST / sea-ice cover are 0 over land, as fed back. month_sum_* / month_days: the
    float64 sums of the physical daily states of *month* when the run stopped inside it (written only then), so the
    continuation completes that month's mean."""
    import netCDF4
    import numpy as np

    from .emu_catalog import AW_RESTART_FORMAT
    from .geoarches_src import GEOARCHES_COMMIT

    s0 = saved[0]
    ds = netCDF4.Dataset(path + ".part", "w", format="NETCDF4")
    try:
        for name, size in (("sample", len(saved)), ("surface_variable", s0["state_surface"].shape[0]),
                           ("surface_level", s0["state_surface"].shape[1]),
                           ("level_variable", s0["state_level"].shape[0]), ("level", s0["state_level"].shape[1]),
                           ("lat", s0["state_level"].shape[2]), ("lon", s0["state_level"].shape[3])):
            ds.createDimension(name, size)
        for name, vals, units in (("level", levels, "hPa"), ("lat", lat_internal, "degrees_north"),
                                  ("lon", lon_internal, "degrees_east")):
            v = ds.createVariable(name, "f8", (name,))
            v[:] = np.asarray(vals, dtype="f8")
            v.units = units
        sdims = ("sample", "surface_variable", "surface_level", "lat", "lon")
        ldims = ("sample", "level_variable", "level", "lat", "lon")
        carry = month != ""
        arrays = [("state_surface", "f4", sdims), ("prev_state_surface", "f4", sdims),
                  ("state_level", "f4", ldims), ("prev_state_level", "f4", ldims)]
        if carry:
            arrays += [("month_sum_surface", "f8", sdims), ("month_sum_level", "f8", ldims)]
        for name, dtype, dims in arrays:
            v = ds.createVariable(name, dtype, dims, zlib=True, complevel=1, fill_value=False,
                                  chunksizes=(1, 1) + tuple(len(ds.dimensions[d]) for d in dims[2:]))
            for k, m in enumerate(saved):
                v[k] = m[name]
        days = ds.createVariable("month_days", "i4", ("sample",))
        days[:] = np.asarray([m["month_days"] for m in saved], dtype="i4")
        attrs = {"aimip_restart_format": AW_RESTART_FORMAT, "model": job["model"], "valid_time": valid_time,
                 "step_index": int(step_index), "seed": int(job["seed"]), "package_digest": job["package_digest"],
                 "geoarches_commit": GEOARCHES_COMMIT, "month": month,
                 "surface_variables": ",".join(sv), "level_variables": ",".join(lv),
                 "comment": "states at valid_time and one day earlier, normalized with the pinned statistics, on "
                            "geoarches' internal grid; continue with: aimip run -m " + job["model"] + " --ic <this run "
                            "directory> --start " + valid_time}
        for k, val in attrs.items():
            setattr(ds, k, val)
    finally:
        ds.close()
    os.replace(path + ".part", path)


def _aw_read_restart(path: str, job: dict, *, sv: list, lv: list, levels: list, shapes: dict) -> dict:
    """Read a restart written by _aw_write_restart and check it against this job (the file's SHA-256 was verified
    against the manifest before the job started)."""
    import netCDF4
    import numpy as np

    from .emu_catalog import AW_RESTART_FORMAT
    from .geoarches_src import GEOARCHES_COMMIT

    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        a = {k: ds.getncattr(k) for k in ds.ncattrs()}
        want = {"aimip_restart_format": AW_RESTART_FORMAT, "model": job["model"], "valid_time": job["start"],
                "seed": int(job["seed"]), "package_digest": job["package_digest"], "geoarches_commit": GEOARCHES_COMMIT,
                "surface_variables": ",".join(sv), "level_variables": ",".join(lv)}
        bad = [k for k, v in want.items() if str(a.get(k)) != str(v)]
        if len(ds.dimensions["sample"]) != int(job["members"]):
            bad.append("sample")
        if not np.array_equal(np.asarray(ds["level"][:], dtype="f8"), np.asarray(levels, dtype="f8")):
            bad.append("level")
        for name in ("state_surface", "state_level"):
            if tuple(ds[name].shape[1:]) != tuple(shapes[name]):
                bad.append(name)
        if bad:
            raise SystemExit(f"restart {path} does not match this run: {', '.join(bad)}")
        month = str(a.get("month", ""))
        members = []
        for k in range(int(job["members"])):
            m = {n: np.array(ds[n][k]) for n in ("state_surface", "prev_state_surface", "state_level", "prev_state_level")}
            m["month_days"] = int(ds["month_days"][k])
            if month:
                m["month_sum_surface"] = np.array(ds["month_sum_surface"][k])
                m["month_sum_level"] = np.array(ds["month_sum_level"][k])
            elif m["month_days"]:
                raise SystemExit(f"restart {path}: member {k} has month_days without a month")
            members.append(m)
    return {"month": month, "step_index": int(a["step_index"]), "members": members}


def run_geoarches(out_dir: str, job: dict) -> dict:
    """ArchesWeather-Mx4 / ArchesWeatherGen rollout as described in arXiv:2605.29976 section 2.3.

    - initial state X_t = ERA5 daily mean of 1978-09-30, previous state 1978-09-29 (era5_1978_00h_sliced.nc);
    - each daily step predicts X_{t+1} from (X_t, X_{t-1}) and the monthly SST / sea-ice forcing of the month of
      t+1, conditioned on the day of year (and hour 0) of t, like geoarches' own multistep loop;
    - ArchesWeather-Mx4: the four ArchesWeather-M networks are averaged at every step;
    - ArchesWeatherGen: flow-matching sample (25 steps) around the Mx4 prediction; step i of member k uses the
      noise seed (seed + k) + 1000 i, the authors' sample_rollout scheme;
    - predicted SST and sea-ice cover are set to 0 (normalized) where the initial state has no ocean value before
      they are fed back, and written as NaN there;
    - steps are counted from 1978-09-30, also in a continuation (job["restart_file"]): it reads the two states and
      the unfinished month's sums from restart.nc and continues the same noise sequence, so the result equals one
      longer run. Every run that ends without an unstable month writes restart.nc.
    """
    import numpy as np
    import pandas as pd
    import torch

    requested_device = str(job.get("device", "cuda"))
    if requested_device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit(
                f"{requested_device} requested for {job.get('model', 'geoarches')}, "
                "but CUDA is unavailable in this job; refusing silent CPU fallback."
            )
        dev = requested_device
    elif requested_device == "cpu":
        dev = "cpu"
    else:
        raise SystemExit(f"Unsupported device {requested_device!r} for {job.get('model', 'geoarches')}.")

    _geoarches_code()
    from geoarches.dataloaders import nan_util
    from geoarches.dataloaders.era5 import Era5Forecast
    from tensordict import TensorDict

    from .emu_catalog import AW_RESTART, AW_START
    torch.set_grad_enabled(False)
    t_load = time.time()
    norm = [f"stats.module.norm_file={job['norm_stats_file']}"]
    seeds = []
    for d in job["seed_dirs"]:
        m, seed_cfg, _ = _aw_module(d, norm, torch)
        seeds.append(m.to(dev))
    mx4 = _MeanOf(seeds, torch)
    gen_unused = None
    if job["kind"] == "gen":
        # The generative checkpoint also stores one deterministic network (det_model.*). The published AIMIP config
        # (load_deterministic_model = the four seeds) replaces it with ArchesWeather-Mx4, as geoarches'
        # load_module does; aimip builds the module without it and attaches the four verified seeds.
        dot = norm + [f"stats.module.residual_stats_path={job['residual_stats_file']}",
                      "module.module.load_deterministic_model=false"]
        gen, cfg, gen_unused = _aw_module(job["gen_dir"], dot, torch, allow_unexpected=("det_model.",))
        # geoarches pins tensordict < 0.14, where +/- between TensorDicts of different batch sizes act leaf by leaf.
        # tensordict 0.15 broadcasts the batch dimensions instead: in DiffusionModule.sample the decoder output (batch
        # size [1]) meets states that geoarches' own helpers give auto batch sizes ([1, 6]), and the shapes blow up.
        # Giving the decoder output and the Mx4 prediction auto batch sizes too restores the leaf-by-leaf arithmetic.
        decode = gen.embedder.decode
        gen.embedder.decode = lambda x: decode(x).auto_batch_size_()
        gen.det_model = lambda b: mx4(b).auto_batch_size_()
        gen = gen.to(dev)
        step_fn = lambda batch, i, member_seed: gen.sample(batch, seed=member_seed + 1000 * i, disable_tqdm=True)
    else:
        cfg = seed_cfg
        step_fn = lambda batch, i, member_seed: mx4(batch)
    load_s = time.time() - t_load

    ic_dir = os.path.join(os.environ.get("AIMIP_EMU_TMP") or tempfile.gettempdir(), "aw-ic")
    os.makedirs(ic_dir, exist_ok=True)
    link = os.path.join(ic_dir, os.path.basename(job["ic_file"]))
    if not os.path.lexists(link):
        os.symlink(job["ic_file"], link)
    ds = Era5Forecast(stats_cfg=cfg.stats, path=ic_dir + "/", domain="aimip_rollout_z00", lead_time_hours=24,
                      load_prev=True, multistep=1, variables=cfg.stats.module.variables,
                      dimension_indexers=dict(level=cfg.stats.module.levels), warning_on_nan=False,
                      interpolate_input="zero_after_norm", forcings_path=job["forcing_file"],
                      forcings_stats_path=job["forcing_stats_file"],
                      forcing_vars=["sea_surface_temperature", "sea_ice_cover"])
    ic = ds[0]
    t_aw = pd.Timestamp(int(ic["timestamp"]), unit="s")
    if t_aw != pd.Timestamp(AW_START):
        raise SystemExit(f"initial state is {t_aw}, expected {AW_START}")
    i0 = (pd.Timestamp(job["start"]) - t_aw).days          # global index of the first step (0 unless continuing)
    if job.get("restart_file") is None and i0 != 0:
        raise SystemExit(f"start {job['start']} without a restart")
    land = {k: ic["nan_mask"][k][None].to(dev) for k in ("surface", "level")}
    sv = list(cfg.stats.module.variables["surface"])
    lv = list(cfg.stats.module.variables["level"])
    levels = [float(x) for x in cfg.stats.module.levels]
    if set(sv) != set(AW_SURFACE_OUT) or set(lv) != set(AW_LEVEL_OUT):
        raise SystemExit(f"unexpected model variables {sv} / {lv}")
    if bool(land["level"].any()) or [i for i, v in enumerate(sv) if bool(land["surface"][0, i].any())
                                     and v not in ("sea_surface_temperature", "sea_ice_cover")]:
        raise SystemExit("the initial state has missing values outside SST / sea-ice cover")
    # aimip's own arithmetic below works on plain tensors (leaf by leaf), never on TensorDicts.
    mean = {k: ds.data_mean[k].to(dev) for k in ("surface", "level")}
    std = {k: ds.data_std[k].to(dev) for k in ("surface", "level")}

    forcing_cache: dict = {}

    def forcing_for(state_time):
        """Normalized SST / sea-ice forcing of the month of state_time + 1 day (geoarches' load_forcings)."""
        key = (state_time + pd.Timedelta(days=1)).strftime("%Y-%m")
        if key not in forcing_cache:
            forcing_cache.clear()
            f = ds.load_forcings(np.datetime64(state_time.to_datetime64()))
            f = nan_util.post_norm_interpolate_nans((f - ds.forcings_mean) / ds.forcings_std, "zero_after_norm")
            forcing_cache[key] = f[None].to(dev)
        return forcing_cache[key]

    # geoarches' convert_to_tensordict flips latitude to north-first and rolls longitude by half the globe ("focus on
    # Europe"); its convert_to_xarray undoes both. The writer below undoes the roll, so the files use the input grid.
    lat = np.sort(np.asarray(ds.coords["latitude"], dtype="f8"))[::-1]
    lon = np.asarray(ds.coords["longitude"], dtype="f8")
    half = len(lon) // 2
    restart = None
    if job.get("restart_file"):
        restart = _aw_read_restart(job["restart_file"], job, sv=sv, lv=lv, levels=levels,
                                   shapes={"state_surface": ic["state"]["surface"].shape,
                                           "state_level": ic["state"]["level"].shape})
        if restart["step_index"] != i0:
            raise SystemExit(f"restart step_index {restart['step_index']} != {i0}")
    first_day = t_aw + pd.Timedelta(days=i0 + 1)
    attrs = {"source": f"{job['model']} (geoarches, Zenodo 22795233), daily steps from the ERA5 daily mean of "
                       "1978-09-30", "aimip_family": "geoarches", "first_output_day": first_day.strftime("%Y-%m-%d"),
             "comment": "monthly means of the model's daily-mean states; sst and sic are the model's own daily "
                        "predictions (it also receives the monthly forcing), NaN over land; counts = days in the mean"}
    if restart is not None:
        attrs["continues"] = (f"{job['restart_file']} (step {i0}, state of {job['start'][:10]})"
                              + (f"; month {restart['month']} includes the days of the run it continues"
                                 if restart["month"] else ""))
    surf_names = [AW_SURFACE_OUT[v][0] for v in sv]
    lev_names = [AW_LEVEL_OUT[v][0] for v in lv]
    n_members = int(job["members"])
    ws = MonthlyWriter(os.path.join(out_dir, "atmosphere", "monthly_mean_predictions.nc"), surf_names, lat, lon,
                       n_members, attrs=attrs, extra={AW_SURFACE_OUT[v][0]: {"units": AW_SURFACE_OUT[v][1]} for v in sv})
    wl = MonthlyWriter(os.path.join(out_dir, "atmosphere", "monthly_levels.nc"), lev_names, lat, lon, n_members,
                       attrs=attrs, extra={AW_LEVEL_OUT[v][0]: {"units": AW_LEVEL_OUT[v][1]} for v in lv},
                       levels=levels, level_units="hPa")
    zg_i = lv.index("geopotential")
    w_lat = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    extra = None
    if job.get("outputs"):          # --output files: the daily states (aimip/outputs.py)
        def post(name, arr):
            return np.roll(arr / G0 if name == "zg" else arr, -half, axis=-1)

        extra = ExtraOutputs(out_dir, job["outputs"], lat=lat, lon=lon, n_members=n_members,
                             units={**{AW_SURFACE_OUT[v][0]: AW_SURFACE_OUT[v][1] for v in sv},
                                    **{AW_LEVEL_OUT[v][0]: AW_LEVEL_OUT[v][1] for v in lv}},
                             levels=levels, level_names=lev_names, attrs=attrs, post=post)

    def flush(member, month, acc, n):
        surf = (acc["surface"][0, :, 0] / n).float().cpu().numpy()
        lev = (acc["level"][0] / n).float().cpu().numpy()
        lev[zg_i] = lev[zg_i] / G0
        ocean = ~land["surface"][0, :, 0].cpu().numpy()
        bad = [v for i, v in enumerate(sv)
               if not np.isfinite(surf[i][ocean[i]] if v in ("sea_surface_temperature", "sea_ice_cover") else surf[i]).all()]
        bad += [v for i, v in enumerate(lv) if not np.isfinite(lev[i]).all()]
        if bad:
            raise Unstable(month, member, f"non-finite values in {', '.join(bad[:4])}")
        g = float((surf[sv.index("2m_temperature")] * w_lat).sum() / w_lat.sum())
        if not T2M_BAND_K[0] <= g <= T2M_BAND_K[1]:
            raise Unstable(month, member, f"global-mean tas {g:.1f} K outside {T2M_BAND_K[0]:.0f}-{T2M_BAND_K[1]:.0f} K")
        surf, lev = np.roll(surf, -half, axis=-1), np.roll(lev, -half, axis=-1)
        ws.write(member, month, {surf_names[i]: surf[i] for i in range(len(sv))}, n)
        wl.write(member, month, {lev_names[i]: lev[i] for i in range(len(lv))}, n)
        return g

    steps = int(job["steps"])
    t_end = t_aw + pd.Timedelta(days=i0 + steps)              # last output day = state time of the restart
    carry = (t_end + pd.Timedelta(days=1)).month == t_end.month
    saved: list = []
    unstable = None
    first_year: list = []
    tw = time.time()
    try:
        for member in range(n_members):
            member_seed = int(job["seed"]) + member
            torch.manual_seed(member_seed)
            batch = {k: v[None].to(dev) for k, v in ic.items() if k not in ("next_state", "nan_mask")}
            for k in ("state", "prev_state"):
                batch[k] = batch[k].auto_batch_size_()
            acc, n, month = None, 0, None
            if restart is not None:
                r = restart["members"][member]
                for k in ("state", "prev_state"):
                    # device=dev like the initial state's TensorDict: geoarches moves its constant masks to state.device
                    batch[k] = TensorDict(surface=torch.from_numpy(r[f"{k}_surface"])[None],
                                          level=torch.from_numpy(r[f"{k}_level"])[None], device=dev).auto_batch_size_()
                if r["month_days"]:
                    month = np.datetime64(restart["month"], "M")
                    acc = {k: torch.from_numpy(r[f"month_sum_{k}"])[None].to(dev) for k in ("surface", "level")}
                    n = r["month_days"]
            for i in range(i0, i0 + steps):
                t_cur = t_aw + pd.Timedelta(days=i)
                t_next = t_cur + pd.Timedelta(days=1)
                batch["forcings"] = forcing_for(t_cur)
                batch["timestamp"] = torch.tensor([int(t_cur.timestamp())], device=dev)
                batch["hour_of_day"] = torch.tensor([0], device=dev)
                batch["day_of_year"] = torch.tensor([t_cur.dayofyear], device=dev)
                batch["month"] = torch.tensor([t_cur.month], device=dev)
                pred = step_fn(batch, i, member_seed)
                phys = {k: (pred[k] * std[k] + mean[k]).double() for k in ("surface", "level")}
                phys["surface"] = torch.where(land["surface"], torch.nan, phys["surface"])
                if extra is not None:   # step i + 1 - i0 of this run gives the daily-mean state of day t_next
                    extra.add(member, i + 1 - i0, np.datetime64(t_next.to_datetime64(), "s"),
                              [(surf_names, phys["surface"][0, :, 0]), (lev_names, phys["level"][0])])
                m_next = np.datetime64(t_next.strftime("%Y-%m"), "M")
                if month is not None and m_next != month:
                    g = flush(member, month, acc, n)
                    if member == 0 and len(first_year) < 12:
                        first_year.append(g)
                    acc, n = None, 0
                month = m_next
                acc = phys if acc is None else {k: acc[k] + phys[k] for k in acc}
                n += 1
                fed = TensorDict(surface=torch.where(land["surface"], 0.0, pred["surface"]),
                                 level=pred["level"].clone()).auto_batch_size_()
                batch["prev_state"], batch["state"] = batch["state"], fed
                done = i + 1 - i0
                if done % 365 == 0:
                    _log(f"member {member}: {done} days, {(time.time() - tw) / (done + member * steps):.3f} s/day")
            saved.append({"state_surface": batch["state"]["surface"][0].cpu().numpy(),
                          "state_level": batch["state"]["level"][0].cpu().numpy(),
                          "prev_state_surface": batch["prev_state"]["surface"][0].cpu().numpy(),
                          "prev_state_level": batch["prev_state"]["level"][0].cpu().numpy(),
                          "month_days": n if carry else 0,
                          **({"month_sum_surface": acc["surface"][0].cpu().numpy(),
                              "month_sum_level": acc["level"][0].cpu().numpy()} if carry else {})})
            g = flush(member, month, acc, n)
            if member == 0 and len(first_year) < 12:
                first_year.append(g)
            if extra is not None:
                extra.end_member(member)
    except Unstable as exc:
        unstable = exc
        _log(f"UNSTABLE {exc}: the run stops; months before it are written")
    ws.close()
    wl.close()
    if extra is not None:
        extra.close()
    restart_path = None
    if unstable is None:
        restart_path = os.path.join(out_dir, AW_RESTART)
        _aw_write_restart(restart_path, job, saved, valid_time=t_end.strftime("%Y-%m-%dT%H:%M:%S"),
                          step_index=i0 + steps, month=t_end.strftime("%Y-%m") if carry else "", sv=sv, lv=lv,
                          levels=levels, lat_internal=lat, lon_internal=np.roll(lon, half))
    roll_s = time.time() - tw
    out = {"days_per_member": steps, "members": n_members, "load_seconds": round(load_s, 1),
           "rollout_seconds": round(roll_s, 1), "seconds_per_day": round(roll_s / max(1, steps * n_members), 4),
           "global_mean_tas_first_12_months_K": float(np.mean(first_year)) if first_year else None,
           "device": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"}
    if gen_unused is not None:
        out["gen_checkpoint_unused_det_model_keys"] = gen_unused
    out["first_step_index"] = i0
    if restart_path is not None:
        out["restart"] = {"path": restart_path, "valid_time": t_end.strftime("%Y-%m-%dT%H:%M:%S"),
                          "step_index": i0 + steps, "open_month": t_end.strftime("%Y-%m") if carry else None}
    if unstable is not None:
        out.update({"unstable_from": unstable.month, "unstable_member": unstable.member, "unstable_reason": unstable.why})
    return out


class _MeanOf:
    """Average of several geoarches modules' predictions at one step (ArchesWeather-Mx4)."""

    def __init__(self, modules, torch):
        self.modules, self.torch = list(modules), torch

    def __call__(self, batch):
        return self.torch.stack([m(batch) for m in self.modules], dim=0).mean(dim=0)


# ------------------------------------------------------------------ entry point

def main(argv: list) -> int:
    if len(argv) != 2 or argv[0] not in ("stage", "run"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, out_dir = argv
    _setup_tmp()
    job = _load_job(out_dir)
    t0 = time.time()
    if mode == "stage":
        if job["family"] == "e2s-dlesym":
            stage_dlesym(job["out_dir"], job)
            return 0
        if job["family"] == "samudra":
            from .samudra import stage_samudra

            stage_samudra(job["out_dir"], job)
            return 0
        raise SystemExit("only DLESyM and Samudra need staged initial/window data")
    if job["family"] == "e2s-dlesym":
        result = run_dlesym(job["out_dir"], job)
    elif job["family"] == "arches":
        result = run_arches(job["out_dir"], job)
    elif job["family"] == "geoarches":
        result = run_geoarches(job["out_dir"], job)
    elif job["family"] == "samudra":
        from .samudra import run_samudra

        result = run_samudra(job["out_dir"], job)
    elif job["family"] == "md":
        from .md15 import run_md15

        result = run_md15(job["out_dir"], job)
    elif job["family"] == "camulator":
        from .camulator import run_camulator

        result = run_camulator(job["out_dir"], job)
    elif job["family"] == "cbottle":
        from .cbottle import run_cbottle

        result = run_cbottle(job["out_dir"], job)
    elif job["family"] == "sdyff":
        from .sdyff import run_sdyff

        result = run_sdyff(job["out_dir"], job)
    else:
        raise SystemExit(f"unknown family {job['family']!r}")
    result["process_seconds"] = round(time.time() - t0, 1)
    rc = EXIT_UNSTABLE if result.get("unstable_from") else 0
    target = os.path.join(job["out_dir"], "emu-result.json")
    with open(target + ".part", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    os.replace(target + ".part", target)
    _log(f"DONE {job['model']} {json.dumps(result)}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
