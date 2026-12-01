# Training on MareNostrum 5 and LUMI-G

This page is for anyone installing `aimip-claima` and running `aimip train` on **MareNostrum 5** (BSC) or **LUMI-G**
(CSC). `aimip train` fine-tunes AI climate emulators on Slurm GPU clusters ([Training and fine-tuning](training.md)).
Training and parity have been verified on NVIDIA A100 GPUs; MareNostrum 5 (`mn5`) and LUMI-G (`lumi`) ship built-in
training presets whose first runs happen on these machines.

Start by installing `aimip-claima` for your cluster, setting up the training site profile, and running the two-segment
smoke test on `ace2-era5` before training on your own data.

## What you need

- A Slurm project account with GPU budget, and a shared project or scratch directory with at least **60 GB** of free
  space (`ace2-era5` uses 20.5 GiB of model files, plus the container image or Python virtual environment and a few
  1.8 GB checkpoints). Paths may contain only letters, digits and `. _ / + -` (no spaces).
- **On MareNostrum 5:** Apptainer or Singularity on the cluster, plus a second Linux `x86_64` machine **with internet**
  and Apptainer or Singularity (no GPU needed) to build the offline bundle and copy it in with `rsync`.
- **On LUMI-G:** **CPython 3.12** and a C/C++ compiler (`gcc`/`g++`) on a LUMI login node, and an installation directory
  on `/scratch/<project>` or `/flash/<project>` (not `$HOME`). Keep the same Python 3.12 module available in your shell
  when submitting jobs, or pass `--python /absolute/path/to/python3.12` to the installer.

## 1. Install `aimip-claima`

### MareNostrum 5 (H100, no internet on the cluster)

Neither the login nodes nor the compute nodes of MareNostrum 5 reach the internet. Build a container bundle on a
connected Linux `x86_64` machine ([Clusters without internet](installation.md#clusters-without-internet-for-example-marenostrum-5));
the container image inside the bundle already includes PyTorch 2.14.0 (CUDA 13.0) and the `fme` training packages
(`fme 2026.5.1` and the `fme 2026.10.0` overlay).

**On a Linux `x86_64` machine with internet and Apptainer or Singularity:**

```bash
git clone https://github.com/CLAIMA-EU/aimip-claima.git
cd aimip-claima
install/install-container.sh \
    --prefix /big/disk/aimip \
    --run-root /big/disk/aimip-runs \
    --site local \
    --build
/big/disk/aimip/bin/aimip fetch -m ace2-era5
/big/disk/aimip/bin/aimip bundle -m ace2-era5 --out /big/disk/aimip-bundle
rsync -a /big/disk/aimip-bundle/ <user>@<mn5-login>:/gpfs/projects/<project>/aimip/
```

If you already know other `fme` models you want to train (for example `ace2s` or `hiro-ace`), run `aimip fetch -m <model>`
for each one and pass them all as a comma-separated list to `aimip bundle -m ace2-era5,ace2s,...`.

**On a MareNostrum 5 login node:**

Load Apptainer or Singularity if your environment provides it through `module`, point `APPTAINER_TMPDIR` at a local disk
with at least **20.0 GiB** free (when `APPTAINER_TMPDIR` is unset and the image must be unpacked, the installer and
`aimip` check local temp space and stop before unpacking if less than 20.0 GiB is available; set
`export APPTAINER_TMPDIR=/path/to/local-scratch` to use another local directory),
and run the container installer **without** `--build` so it reuses the bundled image without network access:

```bash
export APPTAINER_TMPDIR=/tmp
cd /gpfs/projects/<project>/aimip/aimip-claima
install/install-container.sh \
    --prefix /gpfs/projects/<project>/aimip \
    --run-root /gpfs/scratch/<project>/<user>/aimip-runs \
    --site generic-slurm \
    --partition acc \
    --account <project> \
    --allow-group-parents
export PATH=/gpfs/projects/<project>/aimip/bin:$PATH
aimip fetch -m ace2-era5
aimip doctor
```

`--allow-group-parents` is needed because project and scratch directories on both machines are writable by the project group
(`drwxrws---`), and aimip-claima otherwise refuses a run directory below such a parent. With the flag it accepts these
set-group-ID project directories above the run root and still refuses anything group-writable inside it; the remaining
risk is that a member of your project group could rename your run directory between the check and the job.
`aimip doctor` names the parent directory and the group.

`aimip fetch -m ace2-era5` verifies the bundled model files against `aimip.lock` and downloads nothing when all files
are in place.

### LUMI-G (AMD MI250X, ROCm, internet on login nodes)

The container image is built for NVIDIA GPUs and cannot run on LUMI-G. Instead, run the native installer on a LUMI
login node with `--site lumi --torch rocm`: it builds a wheelhouse with `torch==2.9.1+rocm6.4`, compiles
`torch-harmonics==0.8.0` against that ROCm build, installs `fme==2026.5.1` and `aimip` into `<prefix>/venv`, and
records the `rocm-x86_64` training runtime.

```bash
git clone https://github.com/CLAIMA-EU/aimip-claima.git
cd aimip-claima
install/install-native.sh \
    --site lumi \
    --torch rocm \
    --prefix /scratch/<project>/<user>/aimip \
    --run-root /scratch/<project>/<user>/aimip-runs \
    --account <project> \
    --allow-group-parents
export PATH=/scratch/<project>/<user>/aimip/bin:$PATH
aimip doctor
aimip fetch -m ace2-era5
```

Two things must be in place before the installer runs, because LUMI's default environment has neither: a
CPython 3.12 with its headers (the system Python is 3.6 and `cray-python` is 3.11; for example install one under your
project directory with Miniforge or `uv python install 3.12`) and a C++ compiler of GCC 8 or newer for the
`torch-harmonics` build (the default is GCC 7.5; for example `module load PrgEnv-gnu`). The wheel build stops at once
with a message if the compiler is too old. If `python3.12` is not the first Python 3.12 on your `PATH`, pass
`--python /path/to/python3.12` to `install/install-native.sh`. `aimip fetch -m ace2-era5` downloads and checksum-verifies the `ace2-era5` files on the
login node so compute jobs need no internet access. The `lumi` preset sets `gpus_per_node="1"` (no `--gres`) by
default in `site.json`; passing `--gpus N` (or `--gres G` / `--gpus-per-node N`) at install replaces that default
rather than keeping both Slurm GPU lines.

## 2. Write and check the training site profile

Create `train-site.json` from your cluster's preset and check it on the login node (this submits no job):

**On MareNostrum 5:**

```bash
aimip train site init --preset mn5 --account <project>
aimip train site show
aimip train site check
```

The `mn5` preset sets `--partition=acc` and `--qos=acc_ehpc`. If your project uses another QoS (`bsc_queues` lists the
queues open to your account, such as `acc_debug` or `acc_bsces`), pass `--qos <your-qos>` (add `--mem-per-gpu none` if
that QoS rejects explicit `#SBATCH --mem=` lines, and `--overwrite` if `train-site.json` already exists):

```bash
aimip train site init --preset mn5 --account <project> --qos <your-qos> --overwrite
```

**On LUMI-G:**

```bash
aimip train site init --preset lumi --account <project>
aimip train site show
aimip train site check
```

The `lumi` preset uses `--partition=small-g` and requests GPUs with `--gpus-per-node`. Use `--partition` or `--qos` on
`aimip train site init` if your allocation requires another queue.

## 3. Run the smoke test

Run the standard two-segment smoke test from [Training and fine-tuning, section 2](training.md#2-a-smoke-test-first):

```bash
aimip train smoke new ace2-era5 --out smoke-ace2
aimip train submit smoke-ace2
aimip train status smoke-ace2          # repeat until both segments have finished
aimip train smoke verify smoke-ace2    # checks the stages and writes smoke-report.json
```

What this runs:

1. `aimip train submit` submits **one Slurm job array of two tasks that run one after the other** (`1-2%1`).
2. Segment 1 generates a small synthetic data set inside the run directory and runs 5 training updates from the
   published `ace2-era5` checkpoint.
3. Segment 2 resumes from Segment 1's checkpoint for 5 more updates, exports the resulting checkpoint, checks that
   trainable weights changed, and runs an 8-step forecast with the export.
4. `aimip train smoke verify` checks all stages and writes `<run root>/smoke-ace2/smoke-report.json`.

To test LoRA adapter training as well (after `aimip fetch -m ace2s`, bundled first on MareNostrum 5):

```bash
aimip train smoke new ace2s --lora 8 --out smoke-lora
aimip train submit smoke-lora
aimip train status smoke-lora
aimip train smoke verify smoke-lora
```

On MareNostrum 5 (when `archesweather` is included in the bundle), you can also smoke-test multi-GPU ArchesWeather
with `aimip train smoke new archesweather --gpus 2 --out smoke-aw2`. If `aimip train submit` hits an ambiguous
`sbatch` timeout or transport failure, it keeps `train-job.id` set to `pending` and asks you to check `squeue` /
`sacct` before retrying; definite Slurm rejections clear `train-job.id` so you can fix the profile and re-submit.
After training, `aimip train export <dir>` defaults to `--which best` (lowest validation metric across segments, or
`latest` when a run records no validation metric).

### What the smoke test costs

| | MareNostrum 5 ACC | LUMI-G |
|---|---|---|
| Jobs | 2 array tasks, one after the other | 2 array tasks, one after the other |
| Resources per task | 1 H100, 20 cores, 96 GB, partition `acc` | 1 GPU device (half an MI250X), 7 cores, 56 GB, partition `small-g` |
| Time limit per task | 30 minutes | 30 minutes |
| Upper bound | 1 GPU-hour | 1 device-hour, billed as 0.5 GPU-hours |

The upper bound is the wall-time limit allowed by the job script; `smoke-report.json` records the measured seconds per
update of the first segment.

## 4. Train your own model

Once the smoke test passes, prepare and submit real fine-tuning or LoRA runs as described in
[Training and fine-tuning, section 3](training.md#3-a-training-run), with input requirements in
[Data](training.md#data) and supported models in [Models](training.md#models):

- **MareNostrum 5 (container bundle):** supports the `fme` training models (`ace2-era5`, `ace2-shield`, `ace2-eamv3`,
  `ace2-som`, `ace2s-shield-plus`, `hiro-ace`, `ace2s`, `hiro-acev2`, `samudrace-cm4`, `samudrace-e3smv3`) and the
  offline `venv-emu` models (`archesweather`, `archesweathergen`, `md-1.5`, plus smoke tests for `archesclimate-ssp`
  and `cbottle-3d`). Fetch each model on the connected machine and include it in `aimip bundle -m ...` (for `cbottle-3d`, also run `aimip train parity cbottle-3d --fetch-reference` once on the connected login node before `aimip bundle`; DLESyM models cannot be bundled for offline clusters yet), and copy your
  training NetCDF/Zarr data onto MareNostrum 5 under your run root, `<prefix>/data`, or a directory listed in
  `extra_ro_binds` in `<prefix>/site.json`.
- **LUMI-G (`--site lumi --torch rocm`):** installs the `fme 2026.5.1` training profile (`ace2-era5`, `ace2-shield`,
  `ace2-eamv3`, `ace2-som`, `ace2s-shield-plus`, `hiro-ace`, `ace2s`, `samudrace-cm4`). Fetch any of these models on a
  LUMI login node with `aimip fetch -m <model>` before preparing the run.

## Known risks

Both machines:

- **Partition or QoS names.** If `partition` or `qos` in `train-site.json` does not match what your project is allowed
  to use, `sbatch` refuses the job before anything runs. Check `aimip train site show` and re-run
  `aimip train site init --preset <mn5|lumi> --account <project> --partition <p> --qos <q> --overwrite`.
- **Python 3.12.** On LUMI-G, `install/install-native.sh --site lumi` requires CPython 3.12 on `x86_64` and stops
  immediately without it. On MareNostrum 5, Python 3.12 comes inside the container image, while `install-container.sh`
  uses the host `python3` only to write `site.json`.

MareNostrum 5:

- **GPU driver.** The container image ships PyTorch 2.14.0 built for CUDA 13.0, which requires an NVIDIA driver of
  version **580 or newer** on the GPU nodes (`nvidia-smi` shows the version). With an older driver, the first segment
  stops with a clear driver-version message.
- **Memory request.** `train.sbatch` requests `#SBATCH --mem=96G` per GPU by default. If Slurm on your MareNostrum 5
  partition or QoS rejects explicit `--mem` requests, re-run `aimip train site init --preset mn5 --account <project> --mem-per-gpu none --overwrite` to omit `#SBATCH --mem=`.

LUMI-G:

- **AMD GPUs are untested.** The native LUMI profile installs PyTorch 2.9.1 built for ROCm 6.4 (newer PyTorch releases
  publish wheels for ROCm 7.2, while LUMI's GPU driver guarantees ROCm 6.1 to 7.0). Neither `fme` nor the models have
  been run on AMD GPUs yet, so runtime or numerical issues in the first segment are possible.
- **A virtual environment on Lustre.** LUMI documentation advises against placing `pip` virtual environments directly on
  Lustre because of tens of thousands of small files. Install under `/scratch/<project>` or `/flash/<project>` (never
  `$HOME`), and remove the prefix directory when you no longer need it.
- **One GPU device only.** Start with single-device runs (`--gpus 1`, the smoke-test default). Multi-device training
  (`--gpus` > 1) relies on RCCL and has not been tested yet.

## If something fails

Open an issue at <https://github.com/CLAIMA-EU/aimip-claima/issues> and attach:

1. `<run root>/<run dir>/smoke-report.json` (if `smoke verify` produced one — it records software versions, reported GPU
   model and stage verdicts, with no user name, host name, path or job number);
2. the output of `aimip train status <run dir>`; and
3. the failing `slurm-<job>_<task>.out` and `slurm-<job>_<task>.err` files from the run directory (or the terminal
   output if installation or submission failed before a job ran) — **remove any private paths, user names, account IDs
   or node names you do not want public**.

We will reproduce, fix the issue and answer in the issue thread.

## Where the settings come from

- LUMI-G partitions and limits: <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/partitions/>;
  GPU jobs: <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/lumig-job/>;
  billing: <https://docs.lumi-supercomputer.eu/runjobs/lumi_env/billing/>;
  Python installations: <https://docs.lumi-supercomputer.eu/software/installing/python/>;
  ROCm versions: <https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/r/rocm/>.
- MareNostrum 5 hardware (4 H100 of 64 GB and 80 cores per node) and offline nodes: the BSC presentation
  "MareNostrum 5, System and Support" of October 2025. Queue and QoS names follow the BSC user guide,
  <https://www.bsc.es/supportkc/docs/MareNostrum5/slurm/>.
- PyTorch builds for ROCm: <https://download.pytorch.org/whl/rocm6.4/torch/>. NVIDIA driver needed for CUDA 13:
  <https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html>, table 3.
