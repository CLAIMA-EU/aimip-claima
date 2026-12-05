# Installing aimip-claima

This page takes you from an empty directory to a working installation of aimip-claima and a first test run. The command
is `aimip`. Plan for about an hour: 20–40 minutes for the installer, then a 20 GB download and a few minutes on a GPU
for the test run.

Everything goes into one directory of your choice, the **prefix**:

```
/big/disk/aimip/            the prefix
├── bin/aimip               the command you will use
├── site.json               your cluster settings (partition, account, where runs go, ...)
├── images/                 container mode: the container image
├── venv/, venv-emu/, ...   native mode: the Python environments
└── data/                   model checkpoints and input data, downloaded when first needed
```

Your runs go to a second directory, the **run root**.

These pages describe the development version on `main`. For the latest release, check out its tag
(`git checkout v1.3.1`) and read the documentation in that checkout.

## 1. Check what you have

| you need | how to check |
|---|---|
| an NVIDIA GPU: A100, H100, GH200 or newer | `nvidia-smi` on a GPU node |
| an NVIDIA driver for CUDA 13.0 or newer | `nvidia-smi` shows `CUDA Version: 13.0` (or higher) in its first lines (older CUDA 12.x drivers: see [Special situations](#special-situations)) |
| a container runtime (Apptainer, Singularity, Docker or Podman), **or** Python 3.12 with `venv` (`python3.12 -m venv --help`) | `apptainer --version`, `singularity --version`, `docker --version`, `podman --version`, `python3.12 --version` |
| disk space: ~10 GB for the software in container mode (~25 GB while `--build` runs) or ~15–35 GB in native mode, plus the models you use (20 GB for the first test model, ~250 GB / ~230 GiB on disk for all 22 models) | `df -h /big/disk` |
| internet access where you install and where you prepare runs (none at all: see [clusters without internet](#clusters-without-internet-for-example-marenostrum-5)) | `python3 -c "import urllib.request; urllib.request.urlopen('https://huggingface.co')"` |
| `bash`, `git`, `python3` (3.8 or newer, for the installer itself), `tar`, `sha256sum` | |

Compute nodes do not need internet: models are downloaded when a run is prepared, normally on a login node.

On an older GPU (V100 and earlier) most models run, but `dlesym-v1.1` needs an extra build step; see
[Special situations](#special-situations).

## 2. Choose container or native mode

Answer one question: **does your machine have Apptainer, Singularity, Docker or Podman?**

- **Yes: use container mode.** Every library comes inside one image, so nothing on the machine can break it, and
  results are reproducible across machines. On HPC clusters this is usually Apptainer or Singularity.
- **No: use native mode.** The installer creates Python virtual environments. You need Python 3.12 (including `venv` / `ensurepip`) and, when building `--with-emu`, `--with-camulator` or `--with-sdyff`, a C/C++ compiler (`c++`, `g++` or `clang++`).

Both modes give the same `aimip` command, the same run directories and, in our tests, the same numbers. Use `install/install-container.sh` or `install/install-native.sh` rather than plain `pip install .`: the 22 models span conflicting software stacks and require the isolated environments the installers set up.

## 3. Choose two directories

- **The prefix** holds the software and the model data. Put it on a large disk, not in a home directory with a
  small quota: all 22 models take about 250 GB (~230 GiB) on disk (~175 GB / ~163 GiB downloaded).
- **The run root** is where your runs are written. A ten-year run writes tens of gigabytes. A scratch file system is
  fine, but copy results you want to keep if your site deletes old files there.

The examples below use `/big/disk/aimip` and `/big/disk/aimip-runs`. Replace them with your own paths. Paths may
contain only letters, digits and `. _ / + -` (no spaces).

## 4. Get the code

```bash
git clone https://github.com/CLAIMA-EU/aimip-claima.git
cd aimip-claima
```

## 5. Run the installer

Pick the case that matches your machine. Run the installer in `tmux` or `screen`, or with `nohup`: building the image
takes a while, and a dropped connection would stop it.

### 5a. Container mode on a Slurm cluster (Apptainer or Singularity)

```bash
export APPTAINER_TMPDIR=/tmp        # node-local disk, NEVER Lustre or GPFS (see "Apptainer is slow" below)

install/install-container.sh \
    --prefix /big/disk/aimip \
    --run-root /big/disk/aimip-runs \
    --site generic-slurm \
    --partition gpu \
    --account myproject \
    --build
```

| option | what to give |
|---|---|
| `--site generic-slurm` | the settings preset (`levante`, `jupiter`, `mn5`, `lumi`, `generic-slurm`, or `local` for a machine without a scheduler) |
| `--run-root /big/disk/aimip-runs` | where runs are written (recommended on clusters so runs do not fill `$HOME`) |
| `--partition gpu` | the Slurm partition with GPUs on your cluster (`sinfo` lists them) |
| `--account myproject` | the account your GPU hours are charged to, or `none` if your cluster has no accounts |
| `--gres gpu:1` | optional: how to ask for GPUs (`--gres gpu:a100:1`, `--gpus-per-node N`, or `--gpus N`; `lumi` defaults to `gpus_per_node="1"`, and passing `--gpus N` or `--gres G` replaces it; `none` omits the directive) |
| `--mem 64G` | optional: memory per job (`0` requests whole-node memory, as on `jupiter`), or `none` to omit `#SBATCH --mem` on clusters whose GPU partitions allocate memory per GPU automatically |
| `--qos <qos>` / `--constraint <arch>` | optional: default Slurm `--qos` or `--constraint` (`--constraint` takes one feature token, no `&` or `\|`; for a boolean expression such as `a100&80gb`, use `SBATCH_CONSTRAINT`; `--hint none` omits `#SBATCH --hint=nomultithread`) |
| `--build` | builds the image on this machine (20–40 minutes, no root needed). Leave it out only for a release version: then the installer downloads the ready image `ghcr.io/claima-eu/aimip-claima:<version>` instead |

For any other cluster-specific Slurm flag that aimip-claima does not write into `job.sbatch` (such as a reservation), export the matching `SBATCH_*` environment variable before `aimip submit` (for example `export SBATCH_RESERVATION=myres`, `SBATCH_QOS=...`, or `SBATCH_CONSTRAINT=...`); `sbatch` reads them directly.

The installer first writes the settings, so a missing option stops it within seconds. It then builds the image (log
in `/big/disk/aimip/build/build-<version>.log`), writes the command `/big/disk/aimip/bin/aimip` and tests it. It ends
like this:

```
WRAPPER_TESTS pass=... fail=0 bash=...
aimip-claima 1.4.0.dev0

Installed aimip-claima (container mode) 1.4.0.dev0 in /big/disk/aimip
Next:
  ...
```

The container sees your files read-only, except the run root and the data directory (pass `--ro-bind <dir>` to mount extra read-only directories). Note that the launcher pins the absolute path of the container runtime (`apptainer` or `singularity`) found during installation, so GPU compute nodes must provide it at that same path.

### 5b. Container mode on a workstation (Docker or Podman, no Slurm)

Docker and Podman need the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
so that containers can use the GPU (`docker run --rm --gpus all ubuntu nvidia-smi` must work).

```bash
install/install-container.sh \
    --prefix /big/disk/aimip \
    --run-root /big/disk/aimip-runs \
    --site local \
    --runtime docker \
    --build
```

Use `--runtime podman` for Podman. With `--site local`, runs start on this machine instead of going to a queue.

### 5c. Native mode (no container)

```bash
install/install-native.sh \
    --prefix /big/disk/aimip \
    --run-root /big/disk/aimip-runs \
    --site generic-slurm \
    --partition gpu \
    --account myproject \
    --with-emu
```

The `--site`, `--partition` and `--account` options are the same as in 5a (`--site local` on a workstation). The
`--with-…` options choose which model environments to build:

| option | models | extra |
|---|---|---|
| none | the Ai2 models: the ACE family and SamudrACE | |
| `--with-emu` | also DLESyM, ArchesClimate-SSP, ArchesWeather and ArchesWeatherGen, Samudra-OM4, MD-1.5, cBottle-3d | needs a C/C++ compiler |
| `--with-camulator` | also CAMulator | a separate x86_64 environment (needs a C/C++ compiler; PyTorch 2.4.1 for CUDA 12.1 — A100/H100 only, not ARM or Blackwell) |
| `--with-sdyff` | also Spherical DYffusion | a separate x86_64 environment (needs a C/C++ compiler; PyTorch 2.4.1 for CUDA 12.1 — A100/H100 only, not ARM or Blackwell) |

`--python /path/to/python3.12` picks the interpreter if `python3.12` is not on your `PATH`. `--dry-run` checks the
options without installing anything. At the end the installer runs the test suite in the new environment and prints
the next steps.

## 6. Put `aimip` on your PATH

```bash
echo 'export PATH=/big/disk/aimip/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
aimip --version
```

Optional, tab completion of commands, model names and options:

```bash
echo 'source <(aimip completion bash)' >> ~/.bashrc     # zsh: aimip completion zsh
```

## 7. Check the installation

```bash
aimip doctor
```

```
PASS   site_config            site=generic-slurm scheduler=slurm runtime=apptainer partition=gpu account=myproject
PASS   runtime                container runtime=apptainer (...; image=/big/disk/aimip/images/aimip-1.4.0.dev0.sif)
INFO   gpu                    no GPU here — jobs run on GPU nodes via the scheduler (partition=gpu)
PASS   scheduler              Slurm tools found on host (sbatch, squeue, sacct, scancel)
PASS   data_root              /big/disk/aimip/data (... GiB free, 0 model(s) ready)
PASS   permissions            run_root=/big/disk/aimip-runs (owner-only writable, safe ancestry)
PASS   image_version          aimip-claima 1.4.0.dev0 matches /big/disk/aimip/VERSION
Overall: ok (7/7 passed)
```

On a login node without a GPU the `gpu` line is `INFO`, not a failure: the jobs run on the GPU nodes. Every failed
check prints what to do. `aimip site show` prints your settings, and `aimip models` lists the models.

## 8. Make a first test run

```bash
aimip run ace2-era5 --start 1979-01-01 --steps 8 --name first    # downloads ace2-era5 (20.5 GiB) the first time
aimip submit first
aimip watch first                                                 # waits until the job has finished
aimip summary first
```

The last command prints the global-mean 2 m temperature of January 1979:

```
MONTH    COUNTS  TMP2m (K)  surface_temperature (K)  air_temperature_7 (K)
-------  ------  ---------  -----------------------  ---------------------
1979-01  8       285.1577   285.8979                 282.9760
```

This is the output on a GH200. A `TMP2m` of `285.1578` on an A100 (`285.1577` on a GH200) means the installation
works. Without Slurm, run the first command with
`--local` added, and leave out `submit` and `watch`. The [user guide](user-guide.md) explains each step.

## Model data

Models are downloaded **when you first use them**: the first `aimip run` with a model downloads that model, checks
every file and prints what it downloads. To download in advance:

```bash
aimip fetch -m ace2-era5           # one model
aimip setup --models all           # all 22 models: ~175 GB (~163 GiB) of downloads, ~250 GB (~230 GiB) on disk
```

On clusters that limit work on login nodes, run `aimip setup` in a CPU job if your compute nodes have internet access, or on a login or data-transfer node otherwise. `aimip show <model>` shows whether a
model is installed and how much it needs.

| model | download |
|---|---|
| `ace2-era5` | 20.5 GiB |
| `ace2-shield`, `ace2s-shield-plus`, `hiro-ace`, `ace2-eamv3` | checkpoints of 1.7–3.0 GiB each, plus the files their forcing is built from (SHiELD forcing 20.3 GiB, AIMIP SST 4.3 GiB, EAMv3 files 4.3 GiB) |
| `ace2-som` 8.7 · `ace2s` 7.6 · `hiro-acev2` 8.9 · `samudrace-cm4` 3.1 · `samudrace-e3smv3` 2.5 GiB | |
| `dlesym-v1.0` 0.16 · `dlesym-v1.1` 0.04 · `dlesym-v0-isccp` 0.29 GiB | plus 0.4 GB of ERA5 initial state for each run |
| `dlesym-aimip` | the `dlesym-v0-isccp` files plus the AIMIP SST forcing (4.3 GiB, shared with the ACE models that use it) |
| `archesclimate-ssp` | 33.5 GiB (both scenarios) |
| `archesweather`, `archesweathergen` | 2.0 GiB, plus 1.3 or 1.8 GiB of checkpoints unpacked from it |
| `samudra-om4` 1.5 · `md-1.5` 0.03 (plus the AIMIP SST) · `camulator` 5.9 · `cbottle-3d` 3.2 · `spherical-dyffusion` 25.3 GiB | `samudra-om4` also copies about 1.5 GB of ocean data per simulated year into each run |

Every file is checked against the lock file shipped with aimip-claima (`src/aimip/aimip.lock`): its size and its SHA-256
checksum must match, so you run exactly the files the model's authors published. Some forcing files are built on your
machine from the authors' data; they must match the lock bit for bit too.

### One installation for a whole group

Install once as one user (the owner); colleagues add `/big/disk/aimip/bin` to their `PATH` and use it with their
own run roots. Only the owner can download models: when someone else needs a model that is not there, aimip-claima says
`model X is not installed here: ask the install owner to run 'aimip fetch -m X'`.

aimip-claima refuses checkpoints and input files that someone else could have changed: they must belong to `root`, to you
or to the owner of the installation, and must not be writable by group or others (`chmod go-w <file>`).

If your `--run-root` (`'/gpfs/scratch/myproject/${USER}/aimip-runs'`) sits under a shared project directory that is group-writable with the `setgid` bit (`drwxrws---`, `drwxrwsr-x`), aimip-claima refuses it by default; pass `--allow-group-parents` to the installer to accept a `setgid` project parent strictly above your private run root (the choice applies to everyone who uses this installation, and `aimip doctor` will note the parent and its group). Members of that project group can rename your run root, and while aimip-claima refuses a replacement it finds at a check, it cannot notice one made while a native job is starting — if you do not trust every member of the group, use a run root whose parents are not group-writable.

## Special situations

**Using the container image directly.** In container mode `aimip` is a small host script that runs each command
inside the image (`<prefix>/images/aimip.sif`, or the Docker/Podman image) with the right mounts and environment, and
keeps runs inside your run root. To work with the image yourself:

```bash
aimip container-cmd run ace2-era5 --start 1979-01-01 --steps 8 --name first   # prints the apptainer/docker command
aimip container-shell                                                          # a shell inside the image
```

`container-cmd` prints the exact command the script would run for that `aimip` command (image, `-B` mounts, `--env`
settings; `--nv` or `--gpus all` is always included) and starts no container: copy it into your own job scripts or change it. `container-shell` opens a shell in
the image with the same mounts and settings; `aimip …` and `python -m aimip …` work inside. `submit`, `cancel`,
`watch`, `status`, `logs`, `ls`, `chat` and `ui` are not available through `container-cmd`, since they act on the host (Slurm)
or pass credentials; run them with `aimip` as usual. When you change the printed command, the safety checks of the
script (paths inside your run root, no symlinks) are yours to keep.

**Compute nodes without internet.** Nothing to do: `aimip run` downloads what a run needs when it prepares the run,
on the machine where you type it. DLESyM (`dlesym-*`) also downloads its ERA5 start state then, and Samudra-OM4 its
ocean data.

**No Slurm, or another scheduler (PBS, LSF, ...).** Install with `--site local`. Inside an interactive or batch
allocation with a GPU, run `aimip run … --local`: the model runs at once. With your own job scripts: prepare the run
where there is internet (`aimip run …` without `--local`), and put the `aimip exec-fme <run dir>` line from its
`job.sbatch` into your job script.

**No internet anywhere on the cluster** (you can log in and copy files in, but nothing can be downloaded): see
[the next section](#clusters-without-internet-for-example-marenostrum-5).

**A web proxy.** Export `https_proxy` and `http_proxy` (plus `no_proxy` and, if your site uses a custom TLS certificate bundle, `SSL_CERT_FILE` or `REQUESTS_CA_BUNDLE`) before installing and before `aimip fetch`, `aimip setup`, or `aimip run`; container and native modes forward them for downloads and staging while keeping compute-node `exec-fme` jobs offline. Custom CA files must belong to `root` or you (missing or shared-account CA files are ignored with a warning); files in `aimip.lock` are verified by SHA-256 after download, whereas per-run staged data (DLESyM, Samudra-OM4) and `aimip chat` traffic rely on your trust in the site proxy.

**Apptainer is slow** (every `aimip` command takes minutes or hangs and prints "Converting SIF file to temporary sandbox" / `tmp-rootfs`).
On clusters where unprivileged Apptainer cannot mount `.sif` squashfs images directly, Apptainer unpacks the image into `APPTAINER_TMPDIR` on **every** `aimip` call. Putting `APPTAINER_TMPDIR` on a shared parallel file system (**Lustre, GPFS or NFS**, such as `/work` or `/scratch`) creates hundreds of thousands of small-file metadata operations and can hang `aimip doctor` for 45+ minutes instead of ~1 minute on node-local `/tmp`. Always keep `APPTAINER_TMPDIR` on a **node-local disk** (`/tmp`, `/dev/shm`, or node-local NVMe `$SLURM_TMPDIR` — never Lustre or GPFS; check `df -hT /tmp` and allow at least 20 GB per concurrent unpacked container), and add the line to your `~/.bashrc` (the installer and `aimip` launcher also skip shared file systems when `APPTAINER_TMPDIR` is unset and warn if it points to one):

```bash
export APPTAINER_TMPDIR=/tmp        # or node-local $SLURM_TMPDIR — NEVER Lustre or GPFS
```

When `APPTAINER_TMPDIR` is unset and the container must be unpacked or built (`--build`, `--unsquash`, `container-shell`, or per-node training sandboxes), the installer and `aimip` check local temp directories for at least **20.0 GiB** of free space before unpacking and stop at once with the required and available space if none has enough; set `export APPTAINER_TMPDIR=/path/to/dir` (also copied to `SINGULARITY_TMPDIR`) to choose another directory explicitly.

**The image build stops at `mksquashfs`** on a shared login node: too many threads. Run the installer again with
`AIMIP_BUILD_THREADS=2` in front of it. If the login node disables unprivileged user namespaces / fakeroot for `apptainer build`, build the `.sif` image on a workstation or VM of the same architecture and copy it into `<prefix>/images/aimip-<version>.sif` (or prepare an offline bundle with `aimip bundle`), then run `install-container.sh` without `--build`.

**Clusters with CUDA 12.x drivers (or CPU-only checks).** The default environments install PyTorch `2.14.0+cu130` (requiring an NVIDIA driver supporting CUDA 13.0+). On a cluster whose host driver supports CUDA 12.x only, use native mode with a matching PyTorch wheel index (for example `AIMIP_TORCH_INDEX=https://download.pytorch.org/whl/cu128 install/install-native.sh ...`); note that bit-for-bit agreement is qualified against CUDA 13.0 (`cu130`). GPU jobs refuse silent CPU fallback when no usable GPU or compatible CUDA driver is visible; for local `fme` checks without a GPU, `FME_FORCE_CPU=1` forces CPU execution unconditionally, while `AIMIP_ALLOW_CPU_FALLBACK=1` uses a healthy GPU when available and falls back to CPU only when no usable GPU or driver is present.

**aarch64 machines (ARM GPU nodes such as GH200) and Blackwell GPUs (B100/B200, RTX 50 series).** There is no published aarch64 image, so the installer builds one (it switches
to `--build` by itself; about 10 minutes on a GH200 node with a fast local `/tmp`). The image runs only on the
architecture it was built for. Where the login nodes are x86_64 and the GPU nodes aarch64, install and use aimip-claima
on a GPU node, in a batch job or an interactive allocation, and run with `--local` (if the aarch64 GPU nodes have no internet while the x86_64 login nodes do, download model data into `<prefix>/data` from an x86_64 login node or prepare an offline bundle on an internet-connected aarch64 machine with `aimip bundle`). Note that `camulator` and `spherical-dyffusion` run in their own environment pinned to PyTorch 2.4.1 for CUDA 12.1 (`2.4.1+cu121`), which has no build for Blackwell GPUs (`B100/B200`, `RTX 50` series; `sm_100+`) or for ARM (`aarch64`). Run these two models on an A100 or H100 node; all other models use PyTorch for CUDA 13 (`2.14.0+cu130`; see [Known limits](../README.md#known-limits)). On an NVIDIA GB10 (Blackwell, compute capability 12.1, aarch64) in native mode, the other 20 models ran, and
`ace2-era5` gave the reference number of the [first run](user-guide.md#your-first-run-step-by-step) exactly.
`ace2-shield`, `ace2s-shield-plus` and `hiro-ace` need one extra step there: they use `raw/co2_global_mean.nc`, which
aimip-claima builds from the ACE2-ERA5 forcing, and built on aarch64 it has a different SHA-256 from the one in
`aimip.lock` (probably floating-point differences in the fit that extends the series). Strict verification then
rejects these models, and `aimip run` reports `Unknown model '<model>' … registry: (none)`. Accept the locally built
file once with `aimip fetch -m ace2-shield,ace2s-shield-plus,hiro-ace --accept-derived`; downloaded files are still
verified strictly.

On aarch64, the `aimip` command unpacks the image (`--unsquash`) only for GPU runs (`exec-fme`, and `run` or `ic` with `--local`; about 9 seconds and 15 GB in `APPTAINER_TMPDIR`, so ensure at least 20 GB free per concurrent GPU job via `df -hT /tmp` or point `APPTAINER_TMPDIR` at a node-local NVMe `$SLURM_TMPDIR` — never Lustre or GPFS), while lightweight metadata and status commands mount the image file directly. On
the GH200 nodes we tested, the fme models failed at their first step with `cuFFT error: CUFFT_INTERNAL_ERROR` when the
image was read from a mounted image file, and worked when it was unpacked. `--unsquash no` (or `yes`) on the installer
switches this off (or on, on other machines), and `APPTAINER_UNSQUASH=1` (or `0`) overrides it per command.

**GPUs older than Ampere.** The DLESyM HEALPix kernel is compiled for compute capabilities `8.0`, `8.6`, `8.9`, `9.0`,
`10.0` and `12.0+PTX` (A100, A40, L40S, RTX 30/40/50, H100, GH200, B100/B200). For another GPU (such as V100 or T4),
`aimip doctor` warns that DLESyM falls back to a slower PyTorch path with different numerics; add its compute capability
to `TORCH_CUDA_ARCH_LIST` in `container/Dockerfile` (then install with `--build`) or in `install/install-native.sh`.

## Clusters without internet (for example MareNostrum 5)

On some clusters no node can reach the internet. You can log in with SSH and copy files in with `scp` or `rsync`, but
the cluster cannot download anything: the installer cannot fetch or build the image, and aimip-claima cannot download
models. Prepare everything on a second machine that has internet, then copy it over.

The second machine needs Linux on the same processor type as the cluster (x86_64 for MareNostrum 5), Apptainer or
Singularity, and disk space for the models you want. It needs no GPU. A login node of another cluster or a Linux
workstation will do.

**On the machine with internet:**

1. Install aimip-claima in container mode as in [section 5](#5-run-the-installer), with `--site local` (these site
   settings are not copied; leave out `--build` for a release version):

   ```bash
   git clone https://github.com/CLAIMA-EU/aimip-claima.git
   cd aimip-claima
   install/install-container.sh --prefix /big/disk/aimip --run-root /big/disk/aimip-runs --site local --build
   ```

2. Download the models you will use:

   ```bash
   aimip fetch -m ace2-era5
   aimip fetch -m archesweather
   ```

3. Put everything the cluster needs for these models into one new directory, the bundle:

   ```bash
   aimip bundle -m ace2-era5,archesweather --out /big/disk/aimip-bundle
   ```

   It holds the container image, every file of the models (including the files their forcing is built from) and the
   aimip-claima source of the same version, with the steps for the cluster in `BUNDLE.md`. It is laid out like an
   installation directory. For ArchesWeather alone it is 7.2 GiB, 4.3 GiB of it the image.

4. Copy it to the cluster, to where the installation should live there:

   ```bash
   rsync -a --chmod=go-w /big/disk/aimip-bundle/ mycluster:/gpfs/projects/myproject/aimip/
   ```

**On the cluster:**

5. If the cluster provides Apptainer or Singularity as a module, load it (`module avail apptainer singularity`
   shows what there is). Then run the installer from the bundle, with the bundle as the prefix, the cluster's settings
   and **without** `--build`. It finds the image, checks that it holds the same version as the source, and downloads
   nothing:

   ```bash
   cd /gpfs/projects/myproject/aimip/aimip-claima
   install/install-container.sh --prefix /gpfs/projects/myproject/aimip \
       --run-root '/gpfs/scratch/myproject/${USER}/aimip-runs' \
       --site generic-slurm --partition <partition> --account <project>
   ```

   If the installer refuses a group-writable parent directory, read [One installation for a whole group](#one-installation-for-a-whole-group) before adding `--allow-group-parents`.

6. Check the copied files against the lock file (nothing is downloaded when they are all there) and the installation:

   ```bash
   export PATH=/gpfs/projects/myproject/aimip/bin:$PATH
   aimip fetch -m ace2-era5
   aimip fetch -m archesweather
   aimip doctor
   ```

   When you prepare runs, add `--no-fetch`: if a file is missing, the run then stops at once with a clear message
   instead of waiting for a network that is not there.

To add models later, fetch them on the machine with internet, make a bundle of the new models, copy its `data/`
directory into the installation on the cluster (`rsync -a --chmod=go-w <bundle>/data/ mycluster:/gpfs/projects/myproject/aimip/data/`)
and run `aimip fetch -m <model>` there. To update aimip-claima, make a new bundle with the new version and install
from it.

What does not work on such a cluster:

- **DLESyM** (`dlesym-*`) and **Samudra-OM4**: they download their starting data each time a run is prepared (ERA5
  from Google Cloud, ocean states from OSN); `aimip bundle` refuses them.
- **Native mode**: it installs Python packages from the internet.
- **CAMulator** from start dates other than 1980-01-01 and 1981-01-01: `aimip fetch` downloads only the files for
  these two. For another start, prepare one run with that start on the machine with internet (`aimip run camulator
  --start …` downloads the extra files) before you make the bundle; it includes the extra files it finds.
- **Docker or Podman** on the machine with internet: `aimip bundle` needs the Apptainer or Singularity image file.

**Extra Slurm flags,** such as the QoS that MareNostrum 5 uses to choose a queue: pass `--qos <your QoS>` (and `--mem none` if the partition forbids `#SBATCH --mem`) to the installer or `aimip run`, or set Slurm environment variables before `aimip submit` (for example `export SBATCH_QOS=<your QoS>` or `export SBATCH_RESERVATION=<res>`).

## Changing the settings later

`aimip site show` prints the current defaults. Every run can override them (`--partition`, `--account`, `--gres`,
`--cpus-per-task`, `--mem`, `--qos`, `--constraint`, `--hint`, `--time`; see the [user guide](user-guide.md#running-on-a-cluster)). To change the
defaults, run the installer again with the same `--prefix` and the new options (in native mode, pass `--reconfigure` so `site.json` and `bin/aimip` are updated offline without rebuilding the Python environments): it keeps the image, environments and data that
are already there.

## Updating

```bash
cd aimip-claima
git pull
install/install-container.sh --prefix /big/disk/aimip ... --build    # the same options as before
```

Run the installer again with the same options (native mode: `install/install-native.sh` as before; existing optional environments `venv-emu`, `venv-camulator` and `venv-sdyff` are rebuilt cleanly in lockstep so `aimip` stays at the same version everywhere). Passing `--build`
(or installing a new release version) builds a new image and replaces the old one; the model data are kept. Each run
directory records the aimip-claima version it was prepared with.

## Uninstalling

Delete the prefix and your run root. With Docker or Podman also remove the image (`docker rmi <image>`). aimip-claima writes
nothing else, except `~/.aimip/` if you stored credentials for the assistant there.

## Installer options

| option | container | native | meaning |
|---|---|---|---|
| `--prefix DIR` | yes | yes | where to install (required) |
| `--site generic-slurm \| local \| levante \| jupiter \| mn5 \| lumi` | yes | yes | the settings preset (`lumi` defaults to `gpus_per_node="1"`; `jupiter` sets `--mem=0`) |
| `--partition P`, `--account A\|none`, `--gres G\|none`, `--gpus-per-node N\|none`, `--gpus N\|none` | yes | yes | Slurm defaults for every run (passing `--gpus`, `--gpus-per-node`, or `--gres` replaces the preset's GPU directive) |
| `--run-root R` | yes | yes | where runs go (default: `$HOME/aimip-runs`, with a warning on Slurm presets — pass a scratch/project path on clusters; on Levante `/scratch/<letter>/<user>/aimip-runs`) |
| `--allow-group-parents` | yes | yes | allow a `setgid` (`2775`/`2770`) group-writable project parent strictly above your private `--run-root` (default: refused; see [One installation for a whole group](#one-installation-for-a-whole-group)) |
| `--build` | yes | | build the image here instead of downloading it |
| `--image REF` | yes | | use another image, for example a copy in your site's registry |
| `--runtime auto\|apptainer\|singularity\|docker\|podman` | yes | | which container runtime to use (default: the first one found, in this order: Apptainer, Singularity, Podman, Docker) |
| `--unsquash auto\|yes\|no` | yes | | unpack the image for GPU runs (default: on aarch64 only) |
| `--with-emu`, `--with-camulator`, `--with-sdyff` | | yes | which model environments to build (table in 5c) |
| `--python PATH` | | yes | the Python 3.12 interpreter to use |
| `--reconfigure` | | yes | update `site.json` and `bin/aimip` in an existing native installation without rebuilding Python environments |
| `--dry-run` | | yes | check the options and write the settings only |

The presets are in `install/presets/`. The defaults of `generic-slurm`: one GPU (`gpu:1`), 16 CPUs, 64 GB of memory,
at most 12 hours per job.

How the installations were tested, and which results agree bit for bit between the two modes, is in
[testing.md](testing.md).
