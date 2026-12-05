# Exporting runs to one Zarr store

`aimip export` writes the monthly predictions of finished runs into one Zarr v3 store, with GeoZarr metadata, and
can add copies regridded to HEALPix or to a regular lat-lon grid, so that runs from different models sit on the
same grid.

```bash
pip install 'aimip[export]'          # zarr >= 3; already present in the aimip venv
aimip export /path/to/runs --out aimip-runs.zarr --regrid healpix:6 --regrid latlon:1
```

Each argument is a run directory, or a directory that holds run directories (for example your run root). Runs whose
manifest does not show `rc = 0` are skipped and listed. The store is written to `<out>.partial` and renamed when it is
complete, so a store at `<out>` is always whole. An existing store is replaced only with `--overwrite`.

| option | |
|---|---|
| `--regrid healpix:<level>` | HEALPix, nested order, `12·4^level` cells (level 6: 49 152 cells, about 0.9°) |
| `--regrid latlon:<degrees>` | regular cell-centred lat-lon grid; the resolution must divide 180 |
| `--method linear\|nearest` | interpolation for `--regrid` (default `linear`) |
| `--no-native` | write only the regridded copies |
| `--json` | print the catalog as JSON |

## Layout

```
aimip-runs.zarr/                                   root: attribute aimip:datasets lists every dataset
  <run>/                                           attributes aimip:model, aimip:argv
    <component>/<product>/                         atmosphere or ocean / mean_predictions, levels, thetao, precip
      native/                                      the run's own grid
      healpix_<level>/                             if requested
      latlon_<deg>/                                if requested (latlon_0p25 for 0.25°)
```

One group per output file: `monthly_mean_predictions.nc` becomes `mean_predictions`, `monthly_levels.nc` becomes
`levels`, and so on. Targets, restarts and diagnostics are not exported. The groups stay separate because the
models use different grids (1° Gaussian, 1°, 1.5°, 0.25°, 2.5°×1.25°) and different variable names; the regridded
copies share a grid, but the variable names are still each model's own.

In every group:

- `time` is the first day of each month, in the model's calendar (`noleap` runs keep cftime dates; the ACE2 models
  and md-1.5 label months by their middle in their own files).
- `lat` runs south to north, `lon` from 0 to 360.
- `counts`, `valid_time` and `init_time` are dropped; `sample` (ensemble member) is kept.
- Arrays are chunked one month and one member (and one level) per chunk, compressed with zstd.
- Attributes record the run: `aimip:model`, `aimip:family`, `aimip:start_time`, `aimip:steps`, `aimip:members`,
  `aimip:seed`, `aimip:checkpoint_sha256`, `aimip:aimip_version`, `aimip:source_file`.

## GeoZarr

`native/` and `latlon_*/` groups follow the GeoZarr conventions ([minispec](https://eopf-explorer.github.io/data-model/geozarr-minispec/)):
they declare the `proj:` and `spatial:` conventions in `zarr_conventions` and set

- `proj:code` = `EPSG:4326`,
- `spatial:dimensions` = `["lat", "lon"]`, `spatial:shape`, `spatial:bbox`,
- `spatial:registration`: `node` for grids with points on the poles (archesweather, md-1.5, cbottle, DLESyM),
  `pixel` otherwise,
- `spatial:transform` (affine, row 0 is the southernmost row) for regular grids only. The ACE2 / SamudrACE
  family uses Gaussian latitudes, which no affine transform describes; their positions are in the `lat` array.

`healpix_*/` groups are not rasters, so they carry no `spatial:` attributes. Their `cell` coordinate holds the
nested cell ids with the attributes `grid_name = healpix`, `level`, `indexing_scheme = nested`, which
[xdggs](https://xdggs.readthedocs.io) reads; `lat` and `lon` hold the cell centres.

```python
import xarray as xr
ds = xr.open_zarr("aimip-runs.zarr", group="t-ace2-era5/atmosphere/mean_predictions/healpix_6", consolidated=False)
```

## Regridding

Both targets interpolate from the cell centres of the native grid (bilinear by default, longitude wraps around,
latitudes beyond the outermost source row take that row). This is not conservative: area means change slightly and
fluxes are not conserved exactly. For the runs on the GB10 test machine the global-mean 2 m temperature moved by at
most 0.004 K (ace2-era5: 285.1575 K native, 285.1582 K at HEALPix level 6, 285.1577 K at 1°). Ocean fields are NaN
over land; with `linear`, cells next to the coast that touch land become NaN too, and `nearest` keeps more of them.

## Not done yet

- **Multiscales.** Each grid is a single resolution. The layout leaves room for a GeoZarr `multiscales` pyramid
  (for HEALPix the coarser levels are means over four child cells).
- **Conservative regridding** for fluxes and precipitation.
- **Common variable names.** Each model keeps its own names (`TMP2m`, `tas`, `t2m`).
- **Appending** runs to an existing store; today the store is written in one go.
