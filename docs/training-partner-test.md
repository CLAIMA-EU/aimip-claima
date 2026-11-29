# The partner test: `aimip train` on MareNostrum 5 and LUMI-G

This page is for staff at BSC and CSC who agreed to run one test for us. We have no account on your machine, so
we cannot run it ourselves. The test takes one command and gives one small JSON file to send back.

`aimip train` fine-tunes AI climate emulators on Slurm GPU machines ([Training and fine-tuning](training.md)). The
table "Rows actually run" on that page lists the machines it has run on. MareNostrum 5 and LUMI-G are **not** in
it. Your run is the first one there.

## What the test does

You get one archive, `aimip-train-<site>-ace2-era5.tar.gz`. Its script `RUN-ME.sh` does this:

1. checks every file of the archive against `SHA256SUMS`;
2. makes a working directory `aimip-partner-XXXXXXXX` in the scratch directory you name, and installs everything
   there: a Python virtual environment from the wheels in the archive, and the published ACE2-ERA5 files;
3. writes the Slurm settings for your machine and checks them (`aimip train site init`, `aimip train site check`);
4. prepares a smoke test and submits it as **one job array of two tasks that run one after the other**;
5. waits for the jobs, checks the result and writes `smoke-report.json`.

The two jobs do about ten training updates on a small synthetic data set that the first job writes itself. The
second job must continue from the checkpoint of the first. Then the result is exported and used for an 8-step
forecast. The weights it produces mean nothing; the test is about the machinery.

Nothing is downloaded. The installation, the runs and the report are all in the working directory. No job is
submitted except this array.

## What you need

- A Slurm account (project) with GPU budget, and a scratch directory of that project.
- **CPython 3.12** on the login node and on the GPU nodes, as `python3.12` on the `PATH`. If it has another name or
  comes from a module, load the module and set `AIMIP_PYTHON=/path/to/python3.12`. The wheels in the archive are
  built for 3.12 only. Keep the same modules loaded when you submit, because the jobs use the same interpreter.
- Disk: the archive (about 22 GB of it are the published ACE2-ERA5 files), its unpacked copy, the Python
  environment and a few checkpoints of 1.8 GB each. Plan for 60 GB and for tens of thousands of files. Unpack the
  archive on the same file system as the scratch directory: the model files are then linked, not copied again.

## How to run it

```bash
tar -xzf aimip-train-<site>-ace2-era5.tar.gz -C <some directory>
cd <some directory>
bash RUN-ME.sh <account> /absolute/path/to/scratch
```

- **MareNostrum 5:** the kit asks for the QoS `acc_ehpc`. If your project uses another one (`bsc_queues` lists
  them), set it first: `export AIMIP_PARTNER_QOS=acc_debug`.
- **If you log out** while the jobs wait, the script stops but the jobs do not. It has printed the command to
  finish the check later: `<working directory>/native/bin/aimip train smoke verify <working directory>/runs/smoke`.
- **LoRA variant** (optional, needs a kit built for `ace2s`, `hiro-ace` or `ace2s-shield-plus`):
  `bash RUN-ME.sh <account> /absolute/path/to/scratch --lora 8`.

## What it costs

| | MareNostrum 5 ACC | LUMI-G |
|---|---|---|
| Jobs | 2, one after the other | 2, one after the other |
| Resources per job | 1 H100, 20 cores, 96 GB | 1 GPU device (half an MI250X), 7 cores, 56 GB, partition `small-g` |
| Time limit per job | 30 minutes | 30 minutes |
| Upper bound | 1 GPU-hour | 1 device-hour, billed as 0.5 GPU-hours |

The upper bound is what the job script allows. We have no measured run time for these machines; the report
gives the seconds per update of the first job.

## What to send back

- `<working directory>/runs/smoke/smoke-report.json`. It holds the versions, the GPU model reported in the job,
  and for each stage "passed", "failed" or "not run". It contains no user name, host name, path or job number.
- If a stage failed, also the output of
  `<working directory>/native/bin/aimip train status <working directory>/runs/smoke` and the two files
  `slurm-<job>_<task>.out` and `.err` of the failed task from that directory. These do contain paths and node
  names; remove what you do not want to share.
- If the script stopped before it submitted anything: the last lines it printed.

## Known risks

Both machines:

- **Python 3.12.** Without it nothing is installed and the script stops at once.
- **A partition or QoS name that is not right for your project.** Then `sbatch` refuses the job and nothing runs.
  The settings are in `train-site.json` in the kit; tell us what is wrong in it.

MareNostrum 5:

- **GPU driver.** The archive holds PyTorch 2.14.0 built for CUDA 13.0, which needs an NVIDIA driver of version 580
  or newer. With an older driver the first job fails with a message from PyTorch. `nvidia-smi` shows the version.
- **Memory request.** The job script contains `#SBATCH --mem=96G`. If your Slurm does not accept a memory request
  on this partition, the job is refused.

LUMI-G:

- **AMD GPUs are untested.** The archive holds PyTorch 2.9.1 built for ROCm 6.4. The newest PyTorch is built for
  ROCm 7.2 only, and the LUMI software pages guarantee the GPU driver for ROCm 6.1 to 7.0. The training code and
  the model have not been run with this PyTorch build. A failure in the first job is possible, and it is what we
  need to learn.
- **A virtual environment on Lustre.** The LUMI documentation asks users not to install pip environments directly
  on the parallel file system. This test does, for one short run: tens of thousands of small files in the working
  directory. Please put it on `/scratch/<project>` or `/flash/<project>` and delete it afterwards. Tell us if you
  want it packaged in another way (container wrapper or a container image).
- **One GPU device only.** The test does not exercise training on several devices. That needs the communication
  library RCCL and is a second test.

## Afterwards

Delete the working directory (`aimip-partner-XXXXXXXX` in your scratch directory) and the unpacked archive.

## Where the settings come from

- LUMI-G partitions and limits: <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/partitions/>;
  GPU jobs: <https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/lumig-job/>;
  billing: <https://docs.lumi-supercomputer.eu/runjobs/lumi_env/billing/>;
  Python installations: <https://docs.lumi-supercomputer.eu/software/installing/python/>;
  ROCm versions: <https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/r/rocm/>.
- MareNostrum 5 hardware (4 H100 of 64 GB and 80 cores per node) and the missing internet connection: the BSC
  presentation "MareNostrum 5, System and Support" of October 2025. Queue and QoS names follow the BSC user guide,
  <https://www.bsc.es/supportkc/docs/MareNostrum5/slurm/>. Please correct us where the machine differs.
- PyTorch builds for ROCm: <https://download.pytorch.org/whl/rocm6.4/torch/>. NVIDIA driver needed for CUDA 13:
  <https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html>, table 3.
