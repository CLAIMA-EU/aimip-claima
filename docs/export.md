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
aimip-runs.zarr/                                   root: aimip:layout, aimip:datasets (catalog of every group)
  <grid>_<timestep>_<cellmethod>_<realm>/          e.g. z6_P1M_mean_atm, native_P1M_point_atm, ll1_P1M_mean_ocean
    <model>/                                       that model's variables (ace2-era5/TMP2m, ...)
```

| part | values |
|---|---|
| `<grid>` | `native` (the model's own grid), `z<level>` (HEALPix zoom), `ll<deg>` (lat-lon, `ll0p25` for 0.25°) |
| `<timestep>` | ISO 8601 output interval; every model's export is monthly, `P1M` |
| `<cellmethod>` | `mean` (monthly means), or `point` for variables whose `cell_methods` says `time: point` (md-1.5's monthly states) |
| `<realm>` | `atm` or `ocean` |

With `--regrid healpix:6` the store holds zooms `z6` down to `z0` side by side, so a reader picks a resolution by
group name, all models included. Each coarser zoom is the mean of the four nested child cells (NaN-ignoring, so
coastal ocean cells keep a value when one child is ocean); HEALPix cells have equal area, so global means are the
same at every zoom.

All output files of a run that fall into one group are merged: `monthly_mean_predictions.nc`, `monthly_levels.nc`,
`monthly_thetao.nc` and `monthly_precip.nc` of a model end up as variables of one `<model>` group. Targets,
restarts and diagnostics are not exported. Two runs of the same model cannot go into one store; export them
separately. Variable names are each model's own (`TMP2m`, `tas`, `t2m`).

In every group:

- `time` is the first day of each month, in the model's calendar (`noleap` runs keep cftime dates; the ACE2 models
  and md-1.5 label months by their middle in their own files).
- `lat` runs south to north, `lon` from 0 to 360.
- `counts`, `valid_time` and `init_time` are dropped; `sample` (ensemble member) is kept.
- Arrays are chunked one month and one member (and one level) per chunk, compressed with zstd.
- Attributes record the run: `aimip:model`, `aimip:run`, `aimip:argv`, `aimip:family`, `aimip:start_time`,
  `aimip:steps`, `aimip:members`, `aimip:seed`, `aimip:checkpoint_sha256`, `aimip:aimip_version`.

## GeoZarr

`native_*` and `ll*` groups follow the GeoZarr conventions ([minispec](https://eopf-explorer.github.io/data-model/geozarr-minispec/)):
they declare the `proj:` and `spatial:` conventions in `zarr_conventions` and set

- `proj:code` = `EPSG:4326`,
- `spatial:dimensions` = `["lat", "lon"]`, `spatial:shape`, `spatial:bbox`,
- `spatial:registration`: `node` for grids with points on the poles (archesweather, md-1.5, cbottle, DLESyM),
  `pixel` otherwise,
- `spatial:transform` (affine, row 0 is the southernmost row) for regular grids only. The ACE2 / SamudrACE
  family uses Gaussian latitudes, which no affine transform describes; their positions are in the `lat` array.

`z<level>` groups are not rasters, so they carry no `spatial:` attributes. Their `cell` coordinate holds the
nested cell ids with the attributes `grid_name = healpix`, `level`, `indexing_scheme = nested`, which
[xdggs](https://xdggs.readthedocs.io) reads, and a `crs` variable (`grid_mapping_name = healpix`, `healpix_nside`,
`healpix_order = nest`) that the data variables name in `grid_mapping`; `lat` and `lon` hold the cell centres.

```python
import xarray as xr
ds = xr.open_zarr("aimip-runs.zarr", group="z6_P1M_mean_atm/ace2-era5", consolidated=False)
```

## Regridding

Both targets interpolate from the cell centres of the native grid (bilinear by default, longitude wraps around,
latitudes beyond the outermost source row take that row). This is not conservative: area means change slightly and
fluxes are not conserved exactly. For the runs on the GB10 test machine the global-mean 2 m temperature moved by at
most 0.004 K (ace2-era5: 285.1575 K native, 285.1582 K at HEALPix level 6, 285.1577 K at 1°). Ocean fields are NaN
over land; with `linear`, cells next to the coast that touch land become NaN too, and `nearest` keeps more of them.

## Not done yet

- **GeoZarr `multiscales` attributes** for the HEALPix pyramid: the zooms are sibling groups named by zoom, which
  that convention does not describe; GeoZarr has no DGGS convention yet.
- **Other time steps** (daily, 6-hourly output): `<timestep>` is ready for them, the export reads monthly files only.
- **Conservative regridding** for fluxes and precipitation.
- **Common variable names.** Each model keeps its own names (`TMP2m`, `tas`, `t2m`).
- **Appending** runs to an existing store; today the store is written in one go.
