"""Export finished runs into one Zarr v3 store with GeoZarr metadata, optionally regridded to HEALPix or lat-lon.

Layout: one subtree per output interval and cell method, the grid below it, then one group per model::

    <out>.zarr/
      P1M_mean/                 multiscales: z6 ... z0 (with --regrid healpix:<level>)
        z6/<model>/<vars>       HEALPix zoom 6 (nested), down to --min-zoom
        ...
        ll1/<model>/<vars>      --regrid latlon:<degrees>
        native_atm/<model>/     the model's own grid; atmosphere and ocean grids can differ there
        native_ocean/<model>/
      P1M_point/                variables with ``cell_methods: time: point``
        ...

Subtree names are ``<timestep>_<cellmethod>``: ISO 8601 output interval (``P1M``) and ``mean`` or ``point`` (from
each variable's ``cell_methods``). With a HEALPix regrid each subtree carries a ``multiscales`` attribute listing its
zooms, so viewers such as gridlook offer them as levels when opened at ``<out>.zarr/<timestep>_<cellmethod>``. On
HEALPix and lat-lon grids a model's atmosphere and ocean variables share a group. Arrays have dimensions
``(time, [pressure | depth], cell)`` (or ``lat, lon``), ``sample`` only for runs with more than one member, a ``crs``
variable of shape ``[1]``, ``time`` in seconds since 1950-01-01, sharded blosc chunks (the layout hiopy writes for
ICON), and the store has consolidated metadata at its root and at each subtree.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from .errors import ConfigError, ValidationError

PROJ_CONVENTION = {
    "uuid": "f17cb550-5864-4468-aeb7-f3180cfb622f",
    "schema_url": "https://raw.githubusercontent.com/zarr-experimental/geo-proj/refs/tags/v1/schema.json",
    "spec_url": "https://github.com/zarr-experimental/geo-proj/blob/v1/README.md",
    "name": "proj:",
    "description": "Coordinate reference system information for geospatial data",
}
SPATIAL_CONVENTION = {
    "uuid": "689b58e2-cf7b-45e0-9fff-9cfc0883d6b4",
    "schema_url": "https://raw.githubusercontent.com/zarr-conventions/spatial/refs/tags/v1/schema.json",
    "spec_url": "https://github.com/zarr-conventions/spatial/blob/v1/README.md",
    "name": "spatial:",
    "description": "Spatial coordinate information",
}

# Files a run writes that are not predictions (targets, restarts, diagnostics) are not exported.
_SKIP_STEMS = ("monthly_mean_target",)
_DROP_VARS = ("counts", "valid_time", "init_time")


# --------------------------------------------------------------------------------------------- grids


def parse_regrid(spec: str) -> tuple[str, float | int]:
    """``healpix:<level>`` or ``latlon:<degrees>`` -> (kind, parameter)."""
    m = re.fullmatch(r"\s*(healpix|hp)\s*:\s*(\d+)\s*", spec)
    if m:
        level = int(m.group(2))
        if not 0 <= level <= 12:
            raise ConfigError(f"--regrid {spec!r}: HEALPix level must be 0..12")
        return "healpix", level
    m = re.fullmatch(r"\s*latlon\s*:\s*([0-9]*\.?[0-9]+)\s*", spec)
    if m:
        deg = float(m.group(1))
        if not 0.05 <= deg <= 10 or abs(180 / deg - round(180 / deg)) > 1e-9:
            raise ConfigError(f"--regrid {spec!r}: resolution must divide 180 degrees (0.05..10)")
        return "latlon", deg
    raise ConfigError(f"--regrid {spec!r}: expected healpix:<level> or latlon:<degrees>")


def grid_label(kind: str, param: float | int | None) -> str:
    if kind == "native":
        return "native"
    if kind == "healpix":
        return f"z{int(param)}"
    return "ll" + f"{float(param):g}".replace(".", "p")


def _compact_bits(v: np.ndarray) -> np.ndarray:
    """Keep the even bits of *v*, packed (the inverse of bit interleaving)."""
    v = v & 0x5555555555555555
    v = (v | (v >> 1)) & 0x3333333333333333
    v = (v | (v >> 2)) & 0x0F0F0F0F0F0F0F0F
    v = (v | (v >> 4)) & 0x00FF00FF00FF00FF
    v = (v | (v >> 8)) & 0x0000FFFF0000FFFF
    v = (v | (v >> 16)) & 0x00000000FFFFFFFF
    return v


def healpix_centers(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude (degrees, lon in [0, 360)) of every HEALPix cell centre, nested order."""
    nside = 1 << level
    ipix = np.arange(12 * nside * nside, dtype=np.int64)
    face = ipix // (nside * nside)
    p = ipix % (nside * nside)
    ix = _compact_bits(p)
    iy = _compact_bits(p >> 1)
    jrll = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)[face]
    jpll = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)[face]
    jr = jrll * nside - ix - iy - 1

    nr = np.full_like(jr, nside)
    z = (2 * nside - jr) * 2.0 / (3.0 * nside)
    kshift = (jr - nside) & 1
    north = jr < nside
    south = jr > 3 * nside
    nr = np.where(north, jr, np.where(south, 4 * nside - jr, nr))
    cap = 1.0 - nr.astype(np.float64) ** 2 / (3.0 * nside * nside)
    z = np.where(north, cap, np.where(south, -cap, z))
    kshift = np.where(north | south, 0, kshift)

    jp = (jpll * nr + ix - iy + 1 + kshift) // 2
    jp = np.where(jp > 4 * nside, jp - 4 * nside, jp)
    jp = np.where(jp < 1, jp + 4 * nside, jp)
    phi = (jp - (kshift + 1) * 0.5) * (math.pi / 2) / nr
    lat = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    lon = np.degrees(phi) % 360.0
    return lat, lon


def _interp_latlon(
    values: np.ndarray, lat: np.ndarray, lon: np.ndarray, tlat: np.ndarray, tlon: np.ndarray, method: str
) -> np.ndarray:
    """Interpolate ``values[..., lat, lon]`` (lat ascending, lon in [0, 360)) to target points.

    Longitude wraps around; target latitudes outside the source rows take the nearest row. Returns
    ``[..., n_targets]``.
    """
    from scipy.interpolate import RegularGridInterpolator

    lead = values.shape[:-2]
    flat = values.reshape((-1,) + values.shape[-2:])
    lon_ext = np.concatenate([lon[-1:] - 360.0, lon, lon[:1] + 360.0])
    flat = np.concatenate([flat[..., -1:], flat, flat[..., :1]], axis=-1)
    grid_vals = np.moveaxis(flat, 0, -1)  # (lat, lon, k)
    interp = RegularGridInterpolator((lat, lon_ext), grid_vals, method=method, bounds_error=False, fill_value=None)
    pts = np.stack([np.clip(tlat, lat[0], lat[-1]), np.mod(tlon - lon_ext[0], 360.0) + lon_ext[0]], axis=-1)
    out = interp(pts)  # (n_targets, k)
    return np.moveaxis(out, -1, 0).reshape(lead + (tlat.shape[0],)).astype(values.dtype, copy=False)


# ------------------------------------------------------------------------------------ GeoZarr attrs


def _is_regular(x: np.ndarray) -> bool:
    if x.size < 2:
        return False
    d = np.diff(x.astype(np.float64))
    return bool(np.allclose(d, d[0], rtol=1e-5, atol=1e-6))


def geozarr_attrs(lat: np.ndarray, lon: np.ndarray) -> dict[str, Any]:
    """GeoZarr ``proj:`` and ``spatial:`` attributes for a lat-lon dataset (lat ascending)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    attrs: dict[str, Any] = {
        "zarr_conventions": [PROJ_CONVENTION, SPATIAL_CONVENTION],
        "proj:code": "EPSG:4326",
        "spatial:dimensions": ["lat", "lon"],
        "spatial:shape": [int(lat.size), int(lon.size)],
    }
    poles = lat.size > 1 and math.isclose(abs(lat[0]), 90.0, abs_tol=1e-4) and math.isclose(abs(lat[-1]), 90.0, abs_tol=1e-4)
    attrs["spatial:registration"] = "node" if poles else "pixel"
    if _is_regular(lat) and _is_regular(lon):
        dy = float(lat[1] - lat[0])
        dx = float(lon[1] - lon[0])
        if poles:
            x0, y0 = float(lon[0]), float(lat[0])
            bbox = [x0, y0, float(lon[-1]), float(lat[-1])]
        else:
            x0, y0 = float(lon[0]) - dx / 2, float(lat[0]) - dy / 2
            bbox = [x0, y0, x0 + dx * lon.size, y0 + dy * lat.size]
        attrs["spatial:transform"] = [dx, 0.0, x0, 0.0, dy, y0]
        attrs["spatial:bbox"] = bbox
    else:
        # Gaussian or otherwise irregular latitudes: no affine transform; coordinates are in the lat/lon arrays.
        dx = float(lon[1] - lon[0]) if lon.size > 1 else 0.0
        attrs["spatial:bbox"] = [float(lon[0]) - dx / 2, -90.0, float(lon[-1]) + dx / 2, 90.0]
    return attrs


# ---------------------------------------------------------------------------------------- discovery


def _manifest(run_dir: str) -> dict[str, Any] | None:
    try:
        with open(os.path.join(run_dir, "aimip-manifest.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def find_runs(targets: Sequence[str]) -> list[str]:
    """Run directories named by *targets*: a run directory, or a directory holding run directories."""
    runs: list[str] = []
    for t in targets:
        t = os.path.abspath(t)
        if not os.path.isdir(t):
            raise ConfigError(f"{t}: not a directory")
        if os.path.isfile(os.path.join(t, "aimip-manifest.json")):
            runs.append(t)
            continue
        found = sorted(d for d in glob.glob(os.path.join(t, "*")) if os.path.isfile(os.path.join(d, "aimip-manifest.json")))
        if not found:
            raise ConfigError(f"{t}: no aimip-manifest.json here or in its subdirectories")
        runs.extend(found)
    seen: set[str] = set()
    return [r for r in runs if not (r in seen or seen.add(r))]


def run_products(run_dir: str) -> list[tuple[str, str, str]]:
    """(component, product, path) for each monthly prediction file of a run."""
    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "**", "monthly_*.nc"), recursive=True)):
        stem = os.path.basename(path)[:-3]
        if stem in _SKIP_STEMS:
            continue
        rel = os.path.relpath(os.path.dirname(path), run_dir)
        component = "ocean" if rel.split(os.sep)[0] == "ocean" else "atmosphere"
        out.append((component, stem[len("monthly_"):], path))
    return out


# ------------------------------------------------------------------------------------ normalisation


def _is_time(da: Any) -> bool:
    if np.issubdtype(da.dtype, np.datetime64):
        return True
    import cftime

    return da.dtype == object and da.size > 0 and isinstance(da.values.flat[0], cftime.datetime)


def normalize(ds: Any) -> Any:
    """Common form: ``time`` as month-start datetimes, lat ascending, lon in [0, 360), no bookkeeping variables."""
    import xarray as xr

    if "valid_time" in ds.variables:
        vt = ds["valid_time"]
        if "sample" in vt.dims:
            vt = vt.isel(sample=0, drop=True)
        if not _is_time(vt) and "units" in vt.attrs:
            # Model calendars (noleap, 360_day) decode to cftime objects.
            vt = xr.decode_cf(vt.reset_coords(drop=True).to_dataset(name="v"), use_cftime=None)["v"]
        if "time" in vt.dims and _is_time(vt):
            ds = ds.assign_coords(time=("time", vt.values))
    if "time" in ds.coords and not _is_time(ds["time"]):
        ds = xr.decode_cf(ds, decode_times=True)
    if "time" in ds.coords and _is_time(ds["time"]):
        # Models label a month by its first day or its middle; use the first day everywhere.
        t = ds["time"]
        if np.issubdtype(t.dtype, np.datetime64):
            first = t.values.astype("datetime64[M]").astype("datetime64[ns]")
        else:
            first = np.array([v.replace(day=1, hour=0, minute=0, second=0, microsecond=0) for v in t.values])
        ds = ds.assign_coords(time=("time", first, {"long_name": "first day of the month"}))
    ds = ds.drop_vars([v for v in _DROP_VARS if v in ds.variables])
    if "lat" not in ds.dims or "lon" not in ds.dims:
        raise ValidationError("expected lat and lon dimensions")
    if ds["lat"].size > 1 and float(ds["lat"][0]) > float(ds["lat"][-1]):
        ds = ds.isel(lat=slice(None, None, -1))
    lon = np.mod(ds["lon"].values.astype(np.float64), 360.0)
    ds = ds.assign_coords(lon=("lon", lon, ds["lon"].attrs)).sortby("lon")
    ds["lat"].attrs.update(standard_name="latitude", units="degrees_north")
    ds["lon"].attrs.update(standard_name="longitude", units="degrees_east")
    return ds.drop_encoding()


def regrid(ds: Any, kind: str, param: float | int, method: str) -> Any:
    """Regrid every (…, lat, lon) variable of a normalised dataset."""
    import xarray as xr

    lat = ds["lat"].values.astype(np.float64)
    lon = ds["lon"].values.astype(np.float64)
    if kind == "healpix":
        level = int(param)
        tlat, tlon = healpix_centers(level)
        tdims: tuple[str, ...] = ("cell",)
        tshape: tuple[int, ...] = (tlat.size,)
        coords: dict[str, Any] = _healpix_coords(level)
    else:
        deg = float(param)
        glat = np.arange(-90 + deg / 2, 90, deg)
        glon = np.arange(deg / 2, 360, deg)
        mlat, mlon = np.meshgrid(glat, glon, indexing="ij")
        tlat, tlon = mlat.ravel(), mlon.ravel()
        tdims, tshape = ("lat", "lon"), (glat.size, glon.size)
        coords = {
            "lat": ("lat", glat, {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": ("lon", glon, {"standard_name": "longitude", "units": "degrees_east"}),
        }
    keep = {k: v for k, v in ds.coords.items() if not {"lat", "lon"} & set(v.dims)}
    out = xr.Dataset(coords={**keep, **coords}, attrs=dict(ds.attrs))
    for name, da in ds.data_vars.items():
        if da.dims[-2:] != ("lat", "lon"):
            if not {"lat", "lon"} & set(da.dims):
                out[name] = da
            continue
        vals = _interp_latlon(np.asarray(da.values), lat, lon, tlat, tlon, method)
        attrs = dict(da.attrs)
        if kind == "healpix":
            attrs["grid_mapping"] = "crs"
        out[name] = (da.dims[:-2] + tdims, vals.reshape(vals.shape[:-1] + tshape), attrs)
    out.attrs["aimip_regrid"] = f"{kind}:{param:g} ({method} from {lat.size}x{lon.size} lat-lon)"
    return out


def _healpix_coords(level: int) -> dict[str, Any]:
    lat, lon = healpix_centers(level)
    return {
        "cell": ("cell", np.arange(lat.size, dtype=np.int64), {
            "grid_name": "healpix", "level": level, "indexing_scheme": "nested", "long_name": "HEALPix cell id",
        }),
        "lat": ("cell", lat, {"standard_name": "latitude", "units": "degrees_north"}),
        "lon": ("cell", lon, {"standard_name": "longitude", "units": "degrees_east"}),
        "crs": ((), 0, {"grid_mapping_name": "healpix", "healpix_nside": 1 << level, "healpix_order": "nest"}),
    }


def coarsen_healpix(ds: Any) -> Any:
    """One zoom coarser: each parent cell is the NaN-ignoring mean of its four nested children."""
    import warnings

    import xarray as xr

    level = int(ds["cell"].attrs["level"]) - 1
    keep = {k: v for k, v in ds.coords.items() if "cell" not in v.dims and k != "crs"}
    out = xr.Dataset(coords={**keep, **_healpix_coords(level)}, attrs=dict(ds.attrs))
    for name, da in ds.data_vars.items():
        if "cell" not in da.dims:
            out[name] = da
            continue
        v = np.asarray(da.values)
        v = v.reshape(v.shape[:-1] + (v.shape[-1] // 4, 4))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[name] = (da.dims, np.nanmean(v, axis=-1).astype(da.dtype), dict(da.attrs))
    return out


_SECONDS_EPOCH = "seconds since 1950-01-01T00:00:00.000000"


def _hiopy_form(ds: Any) -> Any:
    """Drop a single-member ``sample``; pressure levels become ``pressure`` in Pa, surface first."""
    if "sample" in ds.dims and ds.sizes["sample"] == 1:
        ds = ds.isel(sample=0, drop=True)
    if "level" in ds.dims:
        units = str(ds["level"].attrs.get("units", "hPa")).lower()
        factor = 100.0 if units in ("hpa", "mbar", "mb") else 1.0
        ds = ds.sortby("level", ascending=False)
        pa = np.round(ds["level"].values.astype(np.float64) * factor).astype(np.int64)
        ds = ds.rename(level="pressure").assign_coords(pressure=("pressure", pa))
    return ds


def _time_seconds(t: Any) -> tuple[np.ndarray, str]:
    """Seconds since 1950-01-01 and the calendar of a decoded time coordinate."""
    if np.issubdtype(t.dtype, np.datetime64):
        secs = (t.values.astype("datetime64[s]") - np.datetime64("1950-01-01", "s")).astype(np.int64)
        return secs, "proleptic_gregorian"
    import cftime

    cal = t.values.flat[0].calendar
    return np.asarray(cftime.date2num(list(t.values), "seconds since 1950-01-01 00:00:00", calendar=cal), dtype=np.int64), cal


def _json_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    keep = ("units", "long_name", "standard_name", "comment", "description")
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in attrs.items() if k in keep}


def write_group(root: Any, name: str, ds: Any, *, cell_method: str, timestep: str, attrs: dict[str, Any]) -> None:
    """Write *ds* as group *name* of the open Zarr v3 group *root* in hiopy's array layout."""
    from zarr.codecs import BloscCodec, ZstdCodec

    zstd = ZstdCodec(level=0, checksum=False)
    blosc = BloscCodec(typesize=4, cname="zstd", clevel=6, shuffle="shuffle")
    healpix = "cell" in ds.dims
    gattrs = {**attrs, "Conventions": "CF-1.13"}
    if not healpix:
        gattrs.update(geozarr_attrs(ds["lat"].values, ds["lon"].values))
    g = root.create_group(name, attributes=gattrs)

    def coord(cname: str, values: np.ndarray, cattrs: dict[str, Any]) -> None:
        values = np.asarray(values)
        a = g.create_array(cname, shape=values.shape, dtype=values.dtype, chunks=values.shape, compressors=zstd,
                           fill_value=0, dimension_names=[cname],
                           attributes={"_ARRAY_DIMENSIONS": [cname], **cattrs})
        a[...] = values

    if healpix:
        level = int(ds["cell"].attrs["level"])
        coord("cell", np.arange(ds.sizes["cell"], dtype=np.int64), {"standard_name": "healpix_index"})
        crs_attrs = {"grid_mapping_name": "healpix", "refinement_level": level, "indexing_scheme": "nested"}
    else:
        coord("lat", ds["lat"].values.astype(np.float64),
              {"standard_name": "latitude", "units": "degrees_north", "axis": "Y"})
        coord("lon", ds["lon"].values.astype(np.float64),
              {"standard_name": "longitude", "units": "degrees_east", "axis": "X"})
        crs_attrs = {"grid_mapping_name": "latitude_longitude"}
    crs = g.create_array("crs", shape=(1,), dtype="float32", chunks=(1,), compressors=zstd, fill_value=0.0,
                         dimension_names=["crs"], attributes={"_ARRAY_DIMENSIONS": ["crs"], **crs_attrs})
    crs[...] = np.zeros(1, dtype=np.float32)
    if "time" in ds.coords:
        secs, cal = _time_seconds(ds["time"])
        coord("time", secs, {"standard_name": "time", "axis": "T", "calendar": cal, "units": _SECONDS_EPOCH,
                             "iso8601_dt": timestep})
    if "pressure" in ds.dims:
        coord("pressure", ds["pressure"].values, {"standard_name": "air_pressure", "units": "Pa", "axis": "Z",
                                                  "positive": "up"})
    if "depth" in ds.dims:
        coord("depth", ds["depth"].values.astype(np.float64),
              {"standard_name": "depth", "units": str(ds["depth"].attrs.get("units", "m")), "axis": "Z",
               "positive": "down"})
    if "sample" in ds.dims:
        coord("sample", np.arange(ds.sizes["sample"], dtype=np.int64), {"long_name": "ensemble member"})

    for vname, da in ds.data_vars.items():
        dims = list(da.dims)
        chunk = tuple(1 if d in ("sample", "time") else (min(n, 196608) if d == "cell" else n)
                      for d, n in zip(dims, da.shape))
        a = g.create_array(vname, shape=da.shape, dtype="float32", chunks=chunk, shards=chunk, compressors=blosc,
                           fill_value=np.nan, dimension_names=dims,
                           attributes={"_ARRAY_DIMENSIONS": dims, "grid_mapping": "crs",
                                       "cell_methods": f"time: {cell_method}", "_FillValue": "AAAAAAAA+H8=",
                                       **_json_attrs(da.attrs)})
        a[...] = np.asarray(da.values, dtype=np.float32)


def _provenance(manifest: dict[str, Any], run: str) -> dict[str, Any]:
    reg = manifest.get("registry_entry") or {}
    keys = ("aimip_version", "start_time", "end_time", "steps", "members", "seed", "checkpoint_sha256", "forcing_set")
    prov = {k: manifest[k] for k in keys if manifest.get(k) is not None}
    prov.update(model=reg.get("name"), family=reg.get("family") or manifest.get("family"), run=run, argv=manifest.get("argv"))
    return {f"aimip:{k}": v for k, v in prov.items() if v is not None}


def _realm(component: str) -> str:
    return "ocean" if component == "ocean" else "atm"


def _cell_method(da: Any) -> str:
    return "point" if "time: point" in str(da.attrs.get("cell_methods", "")) else "mean"


def _timestep(ds: Any) -> str:
    """ISO 8601 interval of the output; every export source today is monthly."""
    return "P1M"


def run_datasets(run_dir: str) -> dict[tuple[str, str, str], Any]:
    """{(realm, timestep, cell_method): normalised dataset} for one run, its output files merged."""
    import xarray as xr

    parts: dict[tuple[str, str, str], list[Any]] = {}
    for component, product, path in run_products(run_dir):
        with xr.open_dataset(path, decode_times=False) as raw:
            ds = normalize(raw.load())
        ds.attrs = {k: v for k, v in ds.attrs.items() if not k.startswith(("spatial:", "proj:", "zarr_conventions"))}
        for cm in ("mean", "point"):
            names = [n for n, da in ds.data_vars.items() if _cell_method(da) == cm]
            if names:
                parts.setdefault((_realm(component), _timestep(ds), cm), []).append((product, ds[names]))
    out = {}
    for key, items in parts.items():
        seen: dict[str, str] = {}
        for product, ds in items:
            for n in ds.data_vars:
                if n in seen:
                    raise ValidationError(f"{run_dir}: variable {n!r} is in both {seen[n]} and {product}")
                seen[n] = product
        try:
            out[key] = xr.merge([ds for _, ds in items], join="exact", combine_attrs="drop_conflicts")
        except ValueError as exc:
            raise ValidationError(f"{run_dir}: output files of {key[0]} do not share a grid and times: {exc}") from exc
    return out


def _merge_realms(parts: dict[str, Any], what: str) -> Any:
    """Atmosphere and ocean of one model on a shared grid, as one dataset."""
    import xarray as xr

    seen: dict[str, str] = {}
    for realm, ds in parts.items():
        for n in ds.data_vars:
            if n in seen:
                raise ValidationError(f"{what}: variable {n!r} is in both {seen[n]} and {realm}")
            seen[n] = realm
    try:
        return xr.merge(list(parts.values()), join="exact", combine_attrs="drop_conflicts")
    except ValueError as exc:
        raise ValidationError(f"{what}: atmosphere and ocean do not share times: {exc}") from exc


MULTISCALES_CONVENTION = {
    "uuid": "d35379db-88df-4056-af3a-620245f8e347",
    "schema_url": "https://raw.githubusercontent.com/zarr-conventions/multiscales/refs/tags/v1/schema.json",
    "spec_url": "https://github.com/zarr-conventions/multiscales/blob/v1/README.md",
    "name": "multiscales",
    "description": "Multiscale layout of zarr datasets",
}


def multiscales_attrs(top: int, bottom: int) -> dict[str, Any]:
    """``multiscales`` attributes for HEALPix zoom groups ``z<top>`` ... ``z<bottom>``, each the mean of its children."""
    layout: list[dict[str, Any]] = [{"asset": f"z{top}"}]
    layout += [{"asset": f"z{z}", "derived_from": f"z{z + 1}", "transform": {"scale": [4.0], "translation": [0.0]},
                "resampling_method": "mean"} for z in range(top - 1, bottom - 1, -1)]
    return {"zarr_conventions": [MULTISCALES_CONVENTION], "multiscales": {"layout": layout}}


def export_runs(
    targets: Sequence[str],
    out: str,
    *,
    regrids: Iterable[str] = (),
    method: str = "linear",
    include_native: bool = True,
    min_zoom: int = 0,
    overwrite: bool = False,
    progress: Any = None,
) -> dict[str, Any]:
    """Write every finished run under *targets* into the Zarr v3 store *out*."""
    import zarr

    if method not in ("linear", "nearest"):
        raise ConfigError(f"--method {method!r}: expected linear or nearest")
    grids = [parse_regrid(s) for s in regrids]
    if not include_native and not grids:
        raise ConfigError("--no-native needs at least one --regrid")
    for kind, param in grids:
        if kind == "healpix" and not 0 <= min_zoom <= int(param):
            raise ConfigError(f"--min-zoom {min_zoom} must be between 0 and the HEALPix level {param}")
    if sum(k == "healpix" for k, _ in grids) > 1:
        raise ConfigError("give one --regrid healpix:<level>; the coarser zooms are written with it")
    out = os.path.abspath(out)
    if os.path.exists(out) and not overwrite:
        raise ConfigError(f"{out} exists (use --overwrite)")
    runs = find_runs(targets)

    plans: list[tuple[str, str, str, dict[str, Any]]] = []
    skipped: list[dict[str, str]] = []
    models: dict[str, str] = {}
    for run_dir in runs:
        manifest = _manifest(run_dir) or {}
        run = os.path.basename(run_dir.rstrip(os.sep))
        if manifest.get("rc") != 0:
            skipped.append({"run": run, "reason": f"not finished successfully (rc={manifest.get('rc')})"})
            continue
        model = (manifest.get("registry_entry") or {}).get("name") or run
        if model in models:
            raise ConfigError(f"runs {models[model]} and {run} are both {model}; export them to separate stores")
        if not run_products(run_dir):
            skipped.append({"run": run, "reason": "no monthly_*.nc prediction files"})
            continue
        models[model] = run
        plans.append((model, run, run_dir, _provenance(manifest, run)))
    if not plans:
        raise ValidationError("no finished runs with prediction files to export", allowed=[s["run"] for s in skipped])

    partial = out + ".partial"
    shutil.rmtree(partial, ignore_errors=True)
    root = zarr.open_group(partial, mode="w", zarr_format=3,
                           attributes={"title": "aimip-claima runs", "Conventions": "CF-1.13"})
    healpix = next((int(p) for k, p in grids if k == "healpix"), None)
    subtrees: dict[str, Any] = {}
    levels: dict[tuple[str, str], Any] = {}

    def subtree(step: str, cm: str) -> Any:
        name = f"{step}_{cm}"
        if name not in subtrees:
            attrs = {"title": f"aimip-claima runs ({name})", "Conventions": "CF-1.13"}
            if healpix is not None:
                attrs.update(multiscales_attrs(healpix, min_zoom))
            subtrees[name] = root.create_group(name, attributes=attrs)
        return subtrees[name]

    def level(step: str, cm: str, grid: str) -> Any:
        if (f"{step}_{cm}", grid) not in levels:
            attrs = {}
            if grid.startswith("z"):
                attrs = {"dggs": {"name": "healpix", "refinement_level": int(grid[1:]), "indexing_scheme": "nested"}}
            levels[(f"{step}_{cm}", grid)] = subtree(step, cm).create_group(grid, attributes=attrs)
        return levels[(f"{step}_{cm}", grid)]

    catalog: list[dict[str, Any]] = []
    for model, run, run_dir, prov in plans:
        datasets = {k: _hiopy_form(v) for k, v in run_datasets(run_dir).items()}
        by_step: dict[tuple[str, str], dict[str, Any]] = {}
        for (realm, step, cm), ds in datasets.items():
            by_step.setdefault((step, cm), {})[realm] = ds

        def put(ds: Any, step: str, cm: str, grid: str) -> None:
            group = f"{step}_{cm}/{grid}/{model}"
            if progress:
                progress(f"export: {group}")
            write_group(level(step, cm, grid), model, ds, cell_method=cm, timestep=step, attrs=prov)
            catalog.append({
                "group": group, "model": model, "run": run, "grid": grid, "timestep": step, "cell_method": cm,
                "variables": sorted(ds.data_vars),
                "shape": [int(ds.sizes[d]) for d in (("cell",) if "cell" in ds.dims else ("lat", "lon"))],
                "time": [str(t)[:10] for t in ds["time"].values] if "time" in ds.coords else [],
            })

        if include_native:
            for (realm, step, cm), ds in sorted(datasets.items()):
                put(ds, step, cm, f"native_{realm}")
        for kind, param in grids:
            for (step, cm), parts in sorted(by_step.items()):
                part = _merge_realms({r: regrid(d, kind, param, method) for r, d in parts.items()}, f"{model} {step}_{cm}")
                put(part, step, cm, grid_label(kind, param))
                if kind == "healpix":
                    for _ in range(int(param) - min_zoom):
                        part = coarsen_healpix(part)
                        put(part, step, cm, grid_label("healpix", int(part["cell"].attrs["level"])))

    for name in subtrees:
        zarr.consolidate_metadata(partial, path=name)
    zarr.consolidate_metadata(partial)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.replace(partial, out)
    return {"out": out, "groups": sorted(subtrees), "datasets": catalog, "skipped": skipped}
