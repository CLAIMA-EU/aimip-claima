# Training with your own data

`aimip train` can fine-tune (or train from scratch) any model marked "yes" in the table of
`docs/training.md` → *Models*: the ACE family (`ace2-era5`, `ace2-shield`, `ace2-eamv3`, `ace2-som`, `ace2s`,
`ace2s-shield-plus`, `hiro-ace`, `hiro-acev2`), `samudrace-cm4`, `samudrace-e3smv3`, `archesweather`,
`archesweathergen`, `md-1.5`, `samudra-om4`. For the ACE models the code, the starting weights and the training
recipe come with aimip; **the only thing you bring is the data**. The other models have their own data layout and,
for `samudra-om4`, extra setup (see *Other models* below). This page describes the ACE models.

## What the data must look like

`--data DIR` is a directory of NetCDF files that together hold **every variable the model reads and every
variable it predicts** (for Zarr stores give the directory that contains them and add
`--engine zarr --file-pattern '*.zarr'`):

- on the model's grid (same latitudes and longitudes, same order),
- with a regular time axis at the model's time step (6 hours for the ACE models),
- with the same variable names and units as the model was trained with (fine-tuning reuses the normalisation
  stored in the checkpoint, so a variable in other units is simply wrong),
- one or more files; they are read as one time series (`--file-pattern`, default `*.nc`).

Training and validation can come from the same directory (non-overlapping `--train-*` and `--valid-*` periods)
or from two directories (`--valid-data DIR`). The data must lie under your run root, `$AIMIP_DATA`, or a
directory in `extra_ro_binds` (`/work` on Levante); the container sees nothing else.

`aimip show <model>` prints the model card: grid, time step, calendar and the list of variables.

## Example: ACE2-ERA5

Grid: 180 × 360 Gaussian ("F90"), latitudes −89.24…89.24, longitudes 0.5…359.5. Time step: 6 hours
(00, 06, 12, 18 UTC). Dimensions `time`, `latitude`, `longitude`. Also needed in the file: `ak_0 … ak_8`,
`bk_0 … bk_8` (the hybrid coefficients of the 9 layer interfaces, scalars).

| kind | variables |
|---|---|
| forcing (read, not predicted) | `DSWRFtoa`, `HGTsfc`, `land_fraction`, `ocean_fraction`, `sea_ice_fraction`, `global_mean_co2` |
| prognostic (read and predicted) | `PRESsfc`, `surface_temperature`, `TMP2m`, `Q2m`, `UGRD10m`, `VGRD10m`, and for k = 0…7: `air_temperature_k`, `specific_total_water_k`, `eastward_wind_k`, `northward_wind_k` |
| diagnostic (predicted only) | `LHTFLsfc`, `SHTFLsfc`, `PRATEsfc`, `ULWRFsfc`, `ULWRFtoa`, `DLWRFsfc`, `DSWRFsfc`, `USWRFsfc`, `USWRFtoa`, `tendency_of_total_water_path_due_to_advection`, `TMP850`, `h500` |

Units: K, Pa, kg/kg, m/s, W/m², kg/m²/s (precipitation, water tendency), m (`HGTsfc`, `h500`), fractions 0–1,
`global_mean_co2` as a mole fraction (400 ppm is 0.0004, not 400);
fluxes are means over the 6 hours ending at the time stamp, positive in the direction of the name (up/down).
Layers are pressure-weighted means between the ERA5 model levels 0, 48, 67, 79, 90, 100, 109, 119, 137.

The sprint packs are made exactly like this, and their files are the best template: open one
(`/work/ab0995/a270308/sprint-era5/era5-ace2-2000-2002/era5_ace2_2000.nc`) and copy its names, attributes and
layout. The scripts that built them from the DKRZ ERA5 pool are in
`/work/ab0995/a270308/sprint-era5/tools/` (`build_day.py`: one day from ERA5 model levels, surface fields and
fluxes, with CDO; `assemble_year.py`: one year file; `README-pack.md`: what was done and how it compares with the
authors' data). Any other years of ERA5 can be made with them on Levante.

## Check new data before a long run

The smoke test accepts your data and runs the whole chain in about 10 minutes (two short training segments, the
second resuming from the first, export, 8 inference steps):

```bash
aimip train smoke new ace2-era5 --data <your dir> \
    --train-start 2000-01-01 --train-stop 2001-12-31 \
    --valid-start 2002-01-01 --valid-stop 2002-12-31 --out smoke-mydata
aimip train submit smoke-mydata
squeue --me                                # wait until the job is gone
aimip train smoke verify smoke-mydata      # writes smoke-report.json: passed / failed per stage
```

Training and validation must not be the same files and the same period: give separate periods (as above, with
your own dates) or a separate `--valid-data DIR`; otherwise `smoke new` and `train new` stop with a message.

Missing variables, a wrong grid or a broken time axis show up here, not after an hour in the queue. Then prepare
the real run with `aimip train new <model> --data <your dir> ...` as in the sprint guide; `train new` prints the
plan (data periods, number of samples, resources) without submitting anything.

## Other models

The variables, grid and time step differ (ArchesWeather: 1 day; Samudra and the SamudrACE ocean: 5 days;
MD-1.5: 1 month), and so does the layout:

- `md-1.5` reads exactly one NetCDF file per split with `da(time, varlev, lat, lon)`;
- `samudrace-cm4` and `samudrace-e3smv3` (coupled) need `--data DIR` with two subdirectories, `atmosphere/` and
  `ocean/`;
- `samudra-om4` trains only in a native installation (not the container), with the authors' pinned 2024 source
  and its own environment.

Details for each model are in the model notes of `docs/training.md`. LoRA (train small adapters, keep the
published weights frozen) is available for `ace2s`, `ace2s-shield-plus`, `hiro-ace` and `hiro-acev2`
(`--lora 8`); the `ace2-*` models, `ace2-era5` included, are fine-tuned in full (`--lora` stops with a message).
