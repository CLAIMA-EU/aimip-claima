"""Export finished runs into one Zarr v3 store with GeoZarr metadata, optionally regridded to HEALPix or lat-lon.

Layout of the store::

    <out>.zarr/                                   root group: catalog of every dataset
      <run>/<component>/<product>/                dataset group (one per output file)
        native/                                   the run's own grid, GeoZarr proj: + spatial:
        latlon_<deg>/                             optional regular lat-lon grid, GeoZarr proj: + spatial:
        healpix_<level>/                          optional HEALPix nested grid (xdggs ``cell_ids`` attributes)

``<component>`` is ``atmosphere`` or ``ocean``; ``<product>`` is the file name without ``monthly_`` and ``.nc``
(``mean_predictions``, ``levels``, ``thetao``, ``precip``). Grids differ between models, so each dataset keeps its
own coordinates; a regridded child gives every run the same grid.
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


def regrid_group_name(kind: str, param: float | int) -> str:
    if kind == "healpix":
        return f"healpix_{int(param)}"
    return "latlon_" + f"{float(param):g}".replace(".", "p")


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
        coords: dict[str, Any] = {
            "cell": ("cell", np.arange(tlat.size, dtype=np.int64), {
                "grid_name": "healpix", "level": level, "indexing_scheme": "nested", "long_name": "HEALPix cell id",
            }),
            "lat": ("cell", tlat, {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": ("cell", tlon, {"standard_name": "longitude", "units": "degrees_east"}),
        }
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
        out[name] = (da.dims[:-2] + tdims, vals.reshape(vals.shape[:-1] + tshape), dict(da.attrs))
    out.attrs["aimip_regrid"] = f"{kind}:{param:g} ({method} from {lat.size}x{lon.size} lat-lon)"
    return out


def _chunks(ds: Any) -> dict[str, dict[str, Any]]:
    enc = {}
    for name, da in ds.data_vars.items():
        chunks = tuple(
            1 if d in ("sample", "time", "level", "depth") else min(s, 262144 if d == "cell" else s)
            for d, s in zip(da.dims, da.shape)
        )
        enc[name] = {"chunks": chunks}
    return enc


# -------------------------------------------------------------------------------------------- export


def _provenance(manifest: dict[str, Any], src: str) -> dict[str, Any]:
    reg = manifest.get("registry_entry") or {}
    keys = ("aimip_version", "start_time", "end_time", "steps", "members", "seed", "checkpoint_sha256", "forcing_set")
    prov = {k: manifest[k] for k in keys if manifest.get(k) is not None}
    prov.update(model=reg.get("name"), family=reg.get("family") or manifest.get("family"), source_file=src)
    return {f"aimip:{k}": v for k, v in prov.items() if v is not None}


def export_runs(
    targets: Sequence[str],
    out: str,
    *,
    regrids: Iterable[str] = (),
    method: str = "linear",
    include_native: bool = True,
    overwrite: bool = False,
    progress: Any = None,
) -> dict[str, Any]:
    """Write every finished run under *targets* into the Zarr v3 store *out*; return a catalog dict."""
    import xarray as xr
    import zarr

    if method not in ("linear", "nearest"):
        raise ConfigError(f"--method {method!r}: expected linear or nearest")
    grids = [parse_regrid(s) for s in regrids]
    if not include_native and not grids:
        raise ConfigError("--no-native needs at least one --regrid")
    out = os.path.abspath(out)
    if os.path.exists(out) and not overwrite:
        raise ConfigError(f"{out} exists (use --overwrite)")
    runs = find_runs(targets)

    tmp = out + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    catalog: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    run_names: set[str] = set()
    for run_dir in runs:
        manifest = _manifest(run_dir) or {}
        name = os.path.basename(run_dir.rstrip(os.sep))
        if manifest.get("rc") != 0:
            skipped.append({"run": name, "reason": f"not finished successfully (rc={manifest.get('rc')})"})
            continue
        if name in run_names:
            raise ConfigError(f"two runs are both named {name!r}; export them separately")
        run_names.add(name)
        products = run_products(run_dir)
        if not products:
            skipped.append({"run": name, "reason": "no monthly_*.nc prediction files"})
            continue
        for component, product, path in products:
            group = f"{name}/{component}/{product}"
            if progress:
                progress(f"export: {group}")
            with xr.open_dataset(path, decode_times=False) as raw:
                ds = normalize(raw.load())
            prov = _provenance(manifest, os.path.relpath(path, run_dir))
            written = []
            levels = ([("native", None, None)] if include_native else []) + [
                (regrid_group_name(k, p), k, p) for k, p in grids
            ]
            for sub, kind, param in levels:
                part = ds if kind is None else regrid(ds, kind, param, method)
                if kind != "healpix":
                    part.attrs.update(geozarr_attrs(part["lat"].values, part["lon"].values))
                part.attrs.update(prov)
                part.to_zarr(tmp, group=f"{group}/{sub}", mode="w", zarr_format=3, consolidated=False,
                             encoding=_chunks(part))
                written.append(sub)
            catalog.append({
                "group": group,
                "model": prov.get("aimip:model"),
                "component": component,
                "product": product,
                "grids": written,
                "native_shape": [int(ds["lat"].size), int(ds["lon"].size)],
                "variables": sorted(ds.data_vars),
                "time": [str(t)[:10] for t in ds["time"].values] if "time" in ds.coords else [],
            })
    if not catalog:
        shutil.rmtree(tmp, ignore_errors=True)
        raise ValidationError("no finished runs with prediction files to export", allowed=[s["run"] for s in skipped])

    root = zarr.open_group(tmp, mode="a", zarr_format=3)
    root.attrs.update({
        "title": "aimip-claima simulation outputs",
        "aimip:datasets": [{k: c[k] for k in ("group", "model", "component", "product", "grids")} for c in catalog],
    })
    for run in sorted(run_names):
        if run in root:
            m = _manifest(next(r for r in runs if os.path.basename(r.rstrip(os.sep)) == run)) or {}
            root[run].attrs.update({"aimip:model": (m.get("registry_entry") or {}).get("name"),
                                    "aimip:argv": m.get("argv")})
    if os.path.exists(out):
        shutil.rmtree(out)
    os.replace(tmp, out)
    return {"out": out, "datasets": catalog, "skipped": skipped}
