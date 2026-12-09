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
| `--regrid healpix:<level>` | HEALPix, nested order, `12·4^level` cells (level 6: 49 152 cells, about 0.9°), plus every coarser zoom |
| `--min-zoom <n>` | coarsest HEALPix zoom to write (default 0, the full pyramid) |
| `--regrid latlon:<degrees>` | regular cell-centred lat-lon grid; the resolution must divide 180 |
| `--method linear\|nearest` | interpolation for `--regrid` (default `linear`) |
| `--no-native` | write only the regridded copies |
| `--json` | print the catalog as JSON |

## Layout

```
aimip-runs.zarr/
  P1M_mean/                 monthly means; multiscales attribute listing z6 ... z0
    z6/<model>/<vars>       HEALPix zoom 6, e.g. P1M_mean/z6/ace2-era5/TMP2m
    ...
    z0/<model>/<vars>
    ll1/<model>/<vars>      --regrid latlon:1
    native_atm/<model>/     the model's own grid
    native_ocean/<model>/
  P1M_point/                variables whose cell_methods says time: point (md-1.5's monthly states)
    ...
```

| part | values |
|---|---|
| `<timestep>_<cellmethod>` | ISO 8601 output interval (every export is monthly today, `P1M`) and `mean` or `point` |
| grid | `z<level>` (HEALPix zoom), `ll<deg>` (lat-lon, `ll0p25` for 0.25°), `native_atm` / `native_ocean` |
| `<model>` | the registry name (`ace2-era5`, `samudra-om4`) |

On HEALPix and lat-lon grids a model's atmosphere and ocean variables sit in one group; on the native grid they stay
apart because the grids can differ. Each coarser zoom is the mean of the four nested child cells (NaN-ignoring, so
coastal ocean cells keep a value when one child is ocean); HEALPix cells have equal area, so global means are the
same at every zoom.

All output files of a run that fall into one group are merged: `monthly_mean_predictions.nc`, `monthly_levels.nc`,
`monthly_thetao.nc` and `monthly_precip.nc` of a model end up as variables of one `<model>` group. Targets,
restarts and diagnostics are not exported. Two runs of the same model cannot go into one store; export them
separately. Variable names are each model's own (`TMP2m`, `tas`, `t2m`).

Arrays follow the layout hiopy writes for ICON's HEALPix output:

- dimensions `(time, [pressure | depth], cell)` or `(time, …, lat, lon)`; `sample` (ensemble member) only for runs
  with more than one member;
- `time` in seconds since 1950-01-01, the first day of each month, in the model's calendar, with `iso8601_dt`;
- pressure levels as `pressure` in Pa, surface first; `lat` south to north, `lon` from 0 to 360;
- `counts`, `valid_time` and `init_time` are dropped;
- float32, one chunk (and shard) per month and member, blosc zstd, NaN as fill value, `cell_methods = time: <cm>`;
- consolidated metadata at the root and in each `<timestep>_<cellmethod>` group;
- group attributes record the run: `aimip:model`, `aimip:run`, `aimip:argv`, `aimip:family`, `aimip:start_time`,
  `aimip:steps`, `aimip:members`, `aimip:seed`, `aimip:checkpoint_sha256`, `aimip:aimip_version`.

```python
import xarray as xr
ds = xr.open_zarr("aimip-runs.zarr", group="P1M_mean/z6/ace2-era5")
```

## Viewing in gridlook

[gridlook](https://github.com/d70-t/gridlook) reads one `multiscales` pyramid per URL. Open a subtree,
`…/aimip-runs.zarr/P1M_mean`, to get the HEALPix zooms as levels and every model's variables. Opened at the store
root, gridlook lists every subtree but offers levels only for the first.

## GeoZarr

`native_*` and `ll*` groups follow the GeoZarr conventions ([minispec](https://eopf-explorer.github.io/data-model/geozarr-minispec/)):
they declare the `proj:` and `spatial:` conventions in `zarr_conventions` and set

- `proj:code` = `EPSG:4326`,
- `spatial:dimensions` = `["lat", "lon"]`, `spatial:shape`, `spatial:bbox`,
- `spatial:registration`: `node` for grids with points on the poles (archesweather, md-1.5, cbottle, DLESyM),
  `pixel` otherwise,
- `spatial:transform` (affine, row 0 is the southernmost row) for regular grids only. The ACE2 / SamudrACE
  family uses Gaussian latitudes, which no affine transform describes; their positions are in the `lat` array.

With a HEALPix regrid each `<timestep>_<cellmethod>` group declares the
[`multiscales`](https://github.com/zarr-conventions/multiscales) convention: `z<level>` is the first asset and each
coarser zoom is `derived_from` the next finer one with scale 4 and `resampling_method = mean`. Each `z<level>` group
carries `dggs = {name: healpix, refinement_level, indexing_scheme: nested}`. HEALPix groups are not rasters, so they
have no `spatial:` attributes: `cell` holds the nested cell ids (`standard_name = healpix_index`), and a `crs`
variable (`grid_mapping_name = healpix`, `refinement_level`, `indexing_scheme = nested`) is named by every data
variable in `grid_mapping`.

## Regridding

Both targets interpolate from the cell centres of the native grid (bilinear by default, longitude wraps around,
latitudes beyond the outermost source row take that row). This is not conservative: area means change slightly and
fluxes are not conserved exactly. For the runs on the GB10 test machine the global-mean 2 m temperature moved by at
most 0.004 K (ace2-era5: 285.1575 K native, 285.1582 K at HEALPix level 6, 285.1577 K at 1°). Ocean fields are NaN
over land; with `linear`, cells next to the coast that touch land become NaN too, and `nearest` keeps more of them.

## Not done yet

- **A GeoZarr DGGS convention** for HEALPix; the `dggs` and `crs` attributes follow xdggs and hiopy until one exists.
- **Other time steps** (daily, 6-hourly `--output` files): each would become its own `<timestep>_<cellmethod>`
  subtree; the export reads monthly files only.
- **Conservative regridding** for fluxes and precipitation.
- **Common variable names.** Each model keeps its own names (`TMP2m`, `tas`, `t2m`).
- **Appending** runs to an existing store; today the store is written in one go.
