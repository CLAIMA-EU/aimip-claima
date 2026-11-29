# Training and fine-tuning

`aimip train` trains or fine-tunes a model on a Slurm GPU machine and gives you a checkpoint that `aimip run`
can use. It is for the command line only: the chat assistant, the MCP server and the web UI do not offer it.

Everything else in aimip-claima works as before. Training has its own commands, its own files in the run
directory and its own job script; `aimip run`, `aimip submit` and their outputs are not changed by it.

**Status.** Training and parity have been verified on Levante A100 80 GB (see
[Same training as the authors](training-parity.md) for the per-model parity verdicts and job IDs, and
[Models](#models) below for which backends support full training vs smoke tests only). Other sites (`mn5`, `lumi`,
`jupiter`) have presets that have not been run yet.

## What you need

- A container installation of aimip-claima on a machine with Slurm ([installation](installation.md)), and
  `aimip doctor` without errors.
- The model's published files (`aimip fetch -m <model>`), as for a normal run.
- Training data in the format the model's training code reads (see [Data](#data)). aimip does not download
  training data.
- A training site profile for the machine (next section).

## 1. The training site profile

Training jobs need more than the settings in `site.json`: GPUs per node, how the machine wants GPUs requested,
time limits for long chains of jobs. These are in a second file, `train-site.json`. `site.json` is not changed.

```bash
aimip train site init --preset levante --account <your-account>
aimip train site show      # the profile in use, and which file it comes from
aimip train site check     # compares the profile with this machine and image; submits nothing
```

- Presets: `levante`, `jupiter`, `mn5`, `lumi`. Each preset says in its `status` block whether its values were
  checked on the machine. Only `levante` has been. The table in [Sites](#sites) shows what each preset sets.
- The file is looked up in this order: `--train-site PATH`, the installation directory, your state directory
  (`<run root>/.aimip-state/`). In a container installation the installation directory is read-only for
  users, so `init` writes to the state directory. The install owner can place one `train-site.json` in the
  installation directory for everybody.
- `--partition`, `--qos` and `--account` override the preset. `--qos none` and `--account none` leave that Slurm
  line out of the job script.

## 2. A smoke test first

The smoke test checks the whole chain in a few minutes: about 10 optimizer updates in two Slurm segments (so the
second one must resume from the checkpoint of the first), an export, and 8 inference steps with the result.

```bash
aimip train smoke new ace2-era5 --out smoke-ace2
aimip train submit smoke-ace2
aimip train status smoke-ace2          # repeat until both segments have finished
aimip train smoke verify smoke-ace2    # checks the stages and writes smoke-report.json
```

Without `--data` the smoke test builds a small synthetic data set in the run directory. It tests the machinery
only; the weights it produces mean nothing. The report says which kind of data was used.

`smoke-report.json` contains no user name, host name or path, so it can be passed on.

For a model with LoRA support, `aimip train smoke new ace2s --lora 8 --out smoke-lora` runs the same chain with
LoRA adapters ([LoRA](#lora)). It also checks that the published weights are unchanged in the result.

On a machine where the profile shares nodes (`levante`, `mn5`, `lumi`) the smoke test uses one GPU unless you give
`--gpus`. Each of the two segments has a time limit of 30 minutes.

## 3. A training run

```bash
aimip train new ace2-era5 \
    --data /work/myproject/ace2-train --train-start 1990-01-01 --train-stop 1999-12-31 \
    --valid-start 2000-01-01 --valid-stop 2000-12-31 \
    --epochs 4 --lr 1e-5 --gpus 4 --out ft-ace2-era5
```

This writes the run directory and prints a plan card: the model, the weights it starts from and their sha256,
the data and periods, updates per epoch, the GPUs, the number of Slurm segments and the estimated GPU-hours
(with "not measured" where no measurement exists). Nothing is submitted yet. Read the card.

```bash
aimip train submit ft-ace2-era5        # checks the job script and the plan, then submits one job array
aimip train status ft-ace2-era5        # segments, progress, stop reason, exports
aimip train export ft-ace2-era5        # copies the best checkpoint to ft-ace2-era5/export/
aimip run -m ace2-era5 --lora <run root>/ft-ace2-era5/export/<file>.tar --start 2001-01-01 --length 1y
```

`aimip run --lora` takes any checkpoint of the same model, not only LoRA checkpoints; the option keeps its
name. The manifest of that run records the sha256 of the checkpoint, which ties the output to the training run.

### Starting weights and what is trained

| Option | Meaning |
|---|---|
| `--init checkpoint` (default) | start from the published weights of the model |
| `--checkpoint FILE` | start from your own checkpoint of the same model; the file must be yours |
| `--init scratch` | the same network with new weights |
| `--lora RANK[:ALPHA]` | train LoRA adapters only; for `ace2s-shield-plus`, `hiro-ace`, `ace2s` |

A checkpoint is a Python pickle and can run code when it is loaded. Use only checkpoints you made or trust.

### Schedule and resources

| Option | Default | Meaning |
|---|---|---|
| `--epochs N` | required | total epochs |
| `--lr X` | required | learning rate (AdamW for most models; Adam for DLESyM; for `samudra-om4` checkpoint fine-tuning, the checkpoint's saved optimizer state sets the LR as in `src/train_3D.py`) |
| `--batch-size N` | number of GPUs | global batch size; must be divisible by the number of GPUs |
| `--batches-per-epoch N` | whole data set once | sample this many batches per epoch |
| `--n-forward-steps N` | 2 | model steps per training sample |
| `--segment-epochs N` | 1 | epochs per Slurm segment; choose it so that one segment fits `--time` |
| `--segments K` | enough for all epochs, plus one | size of the job array |
| `--checkpoint-every N` | 500 | save the restart checkpoint every N batches |
| `--amp` | off | automatic mixed precision |
| `--seed N` | 0 | random seed |
| `--gpus N` | 1 | GPUs on the node |
| `--time HH:MM:SS` | profile `max_time` | time limit of one segment |
| `--num-data-workers N` | 4 | data loader processes |

Mixed precision is off unless you ask for it, because it changes the numbers against a run without it.

## LoRA

LoRA adds small adapter matrices to the network and trains only these. The published weights stay frozen.

```bash
aimip train new ace2s --lora 8 \
    --data /work/myproject/shield-train --train-start 1990-01-01 --train-stop 1999-12-31 \
    --valid-start 2000-01-01 --valid-stop 2000-12-31 \
    --epochs 2 --lr 1e-5 --gpus 1 --out lora-ace2s
aimip train submit lora-ace2s
aimip train export lora-ace2s
aimip run -m ace2s --lora <run root>/lora-ace2s/export/<file>.tar --start 2001-01-01 --length 1y
```

- **Option.** `--lora RANK` or `--lora RANK:ALPHA`. The rank is between 1 and 1024. Without `ALPHA`, alpha equals the
  rank. The plan card shows both.
- **Models.** `ace2s-shield-plus`, `hiro-ace` and `ace2s`. Their network type has LoRA fields in the training
  code. For the four `ace2-*` models `--lora` stops with a message; fine-tune them without it.
- **Starting weights.** LoRA needs trained weights below the adapters: the published ones (default) or your own
  checkpoint of the same model (`--checkpoint FILE`). `--init scratch` with `--lora` is refused.
- **What is trained.** `train-config.yaml` freezes every parameter except those with `lora` in the name. The LoRA
  smoke test checks this on the result: the frozen parameters of the export must equal the starting weights.
- **Preparing the run.** `aimip train new --lora` reads the network settings from the checkpoint. Run it with the
  installed `aimip` command, which has the training code.
- **The export** is a complete checkpoint: the starting weights and the adapters in one file. `aimip run --lora`
  needs nothing else.
- **Looking at an export.** `aimip lora info <file>` prints rank, alpha and the size of the adapter tensors.
  `aimip lora scale <file> --alpha X --out <new file>` writes a copy with another alpha (0 switches the adapters
  off). Both commands existed before training was added and work on exports unchanged.

Which of the three models has passed the LoRA smoke test on which machine is in
[Rows actually run](#rows-actually-run).

## How restarts work

A training usually does not fit into one job. `aimip train submit` therefore submits **one job array that runs
one task at a time**. Each task is a segment:

- it resumes from the restart checkpoint in the run directory, trains `--segment-epochs` epochs and ends;
- shortly before the time limit Slurm sends a signal and the trainer saves a checkpoint;
- when all epochs are done, the remaining tasks end within seconds;
- when a segment fails, the chain stops and `aimip train status` shows the reason.

The array uses at most GPUs × `--time` × segments. That upper bound is on the plan card next to the estimate.

A run directory is submitted once. To train again, make a new directory.

## Several GPUs

`--gpus N` uses N GPUs of one node. aimip starts one training process per GPU inside one container. Training
across several nodes is not available yet.

## The run directory

```
<run root>/<name>/
  train-plan.json      the plan and its digest
  train-config.yaml    the configuration the trainer reads, written in full by aimip
  train.sbatch         the job script (do not edit it: `train submit` refuses a changed script)
  train-job.id         the Slurm job ID after submission
  train-state/         one record per segment; STOP or COMPLETE when the chain has ended
  slurm-<job>_<task>.out, .err
  export/              checkpoints copied by `aimip train export` (never overwritten)
  smoke-data/, smoke-report.json     smoke tests only
```

`aimip train export --which best|latest|best-inference` chooses the checkpoint. An export is named after the
model, the plan digest and the choice, and is never replaced by other content.

## Data

- `--data DIR` is a directory of files that hold **every variable the model reads and writes**, on the model's
  grid, with a regular time axis at the model's time step. The files that `aimip setup` and `aimip fetch`
  download are forcing and initial conditions for inference; they are not training data.
- `--valid-data DIR` gives separate validation files. Without it, validation uses `--data`, and the training and
  validation periods must not overlap.
- `--file-pattern` (default `*.nc`) and `--engine netcdf4|h5netcdf|zarr` say how the files are read.
- `--hash-data` records the sha256 of every data file in the plan. Without it the plan records names and sizes.
- **Where the data must be.** The container sees only the data directory of the installation, your run root and
  the directories listed under `extra_ro_binds` in `site.json` (on Levante: `/work`). Training data and your own
  checkpoints must lie under one of these. The same holds for the run directory: keep it under the run root.
- Fine-tuning uses the normalisation stored in the checkpoint. No separate statistics files are needed.

Where to get training data: the ACE2-ERA5 training set is published by its authors in a cloud bucket that
charges the downloader. For most other models no public training set was found. You bring the data.

## Models

| Model | Fine-tune and from scratch | LoRA | Backend / notes |
|---|---|---|---|
| `ace2-era5`, `ace2-shield`, `ace2-eamv3`, `ace2-som` | yes | no (the network has no LoRA fields) | `fme.ace.train` (`fme 2026.5.1`) |
| `ace2s-shield-plus`, `hiro-ace`, `ace2s` | yes | yes | `fme.ace.train` (`fme 2026.5.1`) |
| `hiro-acev2` | yes | yes | `fme.ace.train` (`fme 2026.10.0` overlay) |
| `samudrace-cm4`, `samudrace-e3smv3` | yes (`no-public-recipe`) | no | `fme.coupled.train`; `samudrace-cm4` applies the Apr 2026 `cm4-piControl/finetune-config.yaml` recipe (no Sep/Oct 2025 training YAML is published); `samudrace-e3smv3` uses `optimize_last_step_only=True` in smoke tests only |
| `archesweather`, `archesweathergen` | yes (1–N GPUs, single node) | no | `geoarches.main_hydra` (`venv-emu`) |
| `archesclimate-ssp` | smoke test only | no | `ArchesClimate-SSP/main_hydra.py` (`venv-emu`); non-smoke real-data memmap ingestion not wired yet |
| `camulator` | yes (1 GPU, FP32) | no | `WillyChap/miles-credit/applications/train.py` (`venv-camulator`) |
| `md-1.5` | yes (1 GPU, FP32) | no | `aimip` resumable loop around authors' `CVAE` pieces (`venv-emu`); parity checked against `CVAE.train_model` over 3 epochs (covering the `epoch % 20 == 2` denoise epoch) |
| `spherical-dyffusion` | yes (1 GPU) | no | `Rose-STL-Lab/spherical-dyffusion` `src.train.run_model` (`venv-sdyff`, 2 staged Hydra config patches + `FusedLayerNorm` shim) |
| `cbottle-3d` | smoke test only | no | `NVlabs/cBottle` `scripts/train_coarse.py:TrainingLoop` subclass (`venv-emu`) |
| `dlesym-v0-isccp`, `dlesym-aimip` | smoke test only (`dlesym.py`) | no | `AtmosSci-DLESM/DLESyM` `Trainer` subclass (`venv-emu`) |
| `dlesym-v1.0` | smoke test only (`dlesym.py`) | no | `aimip` Adam + WeightedMSE loop (`no-public-recipe`; no authors' v1.0 release recipe) |
| `samudra-om4` | yes (1 GPU, FP32, requires 2024 setup below) | no | `M2LInES/Samudra@85474ae6` `src/train_3D.py:Trainer` subclass (`venv-samudra24`, epoch-boundary resume) |
| `dlesym-v1.1`, `neuralgcm-*` | refused | no | no public ensemble CRPS recipe (`dlesym-v1.1`); private Google modules (`neuralgcm-*`) |

- **`archesweathergen` recipe note (`dataloader.dataset.pred_path=null`).** The authors' `era5pred-aimip.yaml` reads precomputed 4-seed deterministic predictions from `pred_path`. Because `aimip train` does not ship precomputed ERA5 residual archives, it sets `dataloader.dataset.pred_path=null` (classified as a named difference `(s)`) and computes the 4-seed ArchesWeather-Mx4 deterministic prediction on the fly inside each training step under `16-mixed` (`geoarches/lightning_modules/diffusion.py:185-189`, as permitted by the authors' `archesweathergen-aimip.yaml` comment). The published checkpoint's single `det_model.*` weights (saved under a different config, `diffusion.py:80-81`) are dropped just as the authors' own loader does (`base_module.py:84`) and replaced by the 4 verified AIMIP seeds.
- **`samudra-om4` 2024 trainer setup.** `samudra-om4` runs the authors' 2024 `M2LInES/Samudra@85474ae6` `src/train_3D.py:Trainer` and refuses to fall back to any other loop or to `venv-emu`. Before training or running smoke/parity on `samudra-om4`, prepare all three pieces:
  1. Fetch the pinned source tree on a connected node: `aimip train parity samudra-om4 --fetch-reference` (or set `AIMIP_SAMUDRA_CODE`).
  2. Build the isolated 2024 training venv (`$AIMIP_DATA/train-references/venv-samudra24`, with `torch==2.12.*` cu126, `wandb`, `hydra-submitit-launcher`, `xarray`, `zarr`, etc.):
     ```bash
     bash install/train-samudra24.sh --data-dir "$AIMIP_DATA"
     ```
     (or point `AIMIP_SAMUDRA24_PYTHON` at its `bin/python`). The script checks imports and writes `venv-samudra24-freeze.txt` beside the venv.
  3. Set `AIMIP_SAMUDRA_DATA_DIR` to a 2024 Zarr directory containing `OM4`, `OM4_means`, `OM4_stds`, `OM4_wetmask`, and `Grid_New.nc` (for smoke tests, `aimip` stages a small synthetic Zarr directory automatically when the pinned code tree is present). Note that `src/train_3D.py:Trainer` checkpoints at epoch boundaries only, so mid-epoch preemption restarts the interrupted epoch from the last completed epoch boundary.

For the `bit-identical` and `within-noise` rows in [Same training as the authors](training-parity.md), training through
`aimip train` gives the same weight updates as the authors' own training code (see that page for the `failed` and
`no-public-recipe` rows where that does not apply). Normal `aimip train new`/`resume` runs without the parity
determinism slowdowns (`torch.use_deterministic_algorithms`, `cudnn.benchmark=False`, TF32 off, `OMP_NUM_THREADS=1`),
keeping each backend's authors performance settings.

## Sites

What each preset sets. "Checked" means that the values were compared with the machine itself. Smoke tests are
listed separately, in [Rows actually run](#rows-actually-run).

| Preset | Machine and GPUs per node | Partition, QoS | GPU request | Cores and memory per GPU | Longest segment | Checked |
|---|---|---|---|---|---|---|
| `levante` | Levante, 4 × A100 80 GB | `gpu` | `--gres=gpu:a100_80:N` | 32, 64 GB | 12 h | yes |
| `mn5` | MareNostrum 5 ACC, 4 × H100 64 GB | `acc`, `acc_ehpc` | `--gres=gpu:N` | 20, 96 GB | 72 h | no |
| `lumi` | LUMI-G, 4 × MI250X = 8 GPU devices of 64 GB | `small-g` | `--gpus-per-node=N` | 7, 56 GB | 72 h | no |
| `jupiter` | JUPITER Booster, 4 × GH200 | `booster` | `--gres=gpu:4`, whole node | 72 | 12 h | no |

- **MareNostrum 5.** The login and compute nodes have no connection to the internet. Everything is carried in:
  the software, the model files and the test data. Your project may use another QoS than `acc_ehpc`
  (`bsc_queues` lists yours); give it with `aimip train site init --preset mn5 --qos <qos> --account <project>`.
- **LUMI-G.** The GPUs are AMD. The published container image is built for NVIDIA GPUs and cannot be used there;
  training on LUMI-G uses an installation with the AMD (ROCm) build of PyTorch. This is another PyTorch version
  than on the NVIDIA machines, because the newest version has no build for the ROCm versions that the GPU driver
  of LUMI supports. Slurm counts each MI250X card as two GPU devices, and `--gpus` counts devices.
- **JUPITER.** The preset asks for whole nodes, so `--gpus` must be 4.

For `mn5` and `lumi` there is a test kit: one archive with the software, the profile and a script that installs,
runs the smoke test and writes the report. [The partner test](training-partner-test.md) describes it.

## Rows actually run

Levante A100 80 GB parity measurements (with job IDs) are recorded in
[Same training as the authors](training-parity.md); smoke checks (S2–S4) have passed on Levante A100 80 GB for the
measured models. Partner-site smoke reports (`mn5`, `lumi`, `jupiter`) will be added here as `smoke-report.json`
artifacts arrive.

| Model | LoRA | Machine | GPU | GPUs | Data | Stages passed | aimip version | Date |
|---|---|---|---|---|---|---|---|---|
| (see [training-parity.md](training-parity.md) for Levante parity jobs; partner `smoke-report.json` rows pending) | | | | | | | | |

## If something goes wrong

| Message or symptom | What to do |
|---|---|
| `No training site profile found` | `aimip train site init --preset <name> --account <acct>` |
| `already submitted (… train-job.id exists)` | a run directory is submitted once; make a new one with `aimip train new` |
| `… is not an aimip training script` or `unexpected … line` | `train.sbatch` was edited; create the run directory again |
| the data directory is "not found" although it exists | it is outside the directories the container sees; see [Data](#data) |
| `aimip submit <training dir>` says there is no `job.sbatch` | use `aimip train submit` for training directories |
| the chain stopped early | `aimip train status <dir>` shows the stop reason; the segment's output is in `slurm-<job>_<task>.out` in the run directory |
