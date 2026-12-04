# Sprint: fine-tune ACE2-ERA5 on three years of ERA5

## Task

**Goal.** See how ACE2-ERA5 changes when it is fine-tuned on a short piece of ERA5 from different decades.

**Each person**

1. installs aimip-claima on Levante (step 1, about 10 minutes);
2. takes one data pack (table below), fine-tunes ACE2-ERA5 on its first two years and validates on the third;
3. runs the fine-tuned model and the original model for the validation year;
4. compares both runs with ERA5 of that year (global-mean monthly 2 m temperature, precipitation, surface pressure,
   outgoing longwave radiation) and with each other;
5. optionally repeats with another setting: more epochs (`--epochs 3`) or another learning rate (`--lr 1e-4`).
   (LoRA is not available for ACE2-ERA5: `--lora` stops with a message, the model is fine-tuned in full.)

**Result to report** (one slide or a few lines each): pack, settings, training time, validation loss at the end,
the table of global means (ERA5 / original / fine-tuned), and what changed.

| pack | train | validate and compare | path on Levante |
|---|---|---|---|
| 1990–1992 | 1990–1991 | 1992 | `/work/ab0995/a270308/sprint-era5/era5-ace2-1990-1992` |
| 2000–2002 | 2000–2001 | 2002 | `/work/ab0995/a270308/sprint-era5/era5-ace2-2000-2002` |
| 2010–2012 | 2010–2011 | 2012 | `/work/ab0995/a270308/sprint-era5/era5-ace2-2010-2012` |

Each pack is three NetCDF files, one per year, 13.5 GB each: 6-hourly ERA5 on the 1° Gaussian grid of ACE2-ERA5,
8 layers, all 56 variables the model reads or predicts. How they were made: `README.md` in the pack directory.
**The packs need no download** (step 1 fetches the model weights and forcing): the packs are readable by every Levante user, and the aimip container sees
`/work`, so `--data` points straight at them.

## What you need

- A Levante account in a project with GPU hours (`<project>_gpu`, e.g. `ab0995_gpu`).
- About 60 GB free in your scratch (`/scratch/<letter>/<user>`): about 30 GB installation with model data, about
  12 GB per training run.

All commands run on a Levante login node, best inside `tmux` (nothing stops when the connection drops). Set these
first, and again in every new shell:

```bash
export S=/scratch/${USER:0:1}/$USER/sprint          # your working directory
export ACC=ab0995_gpu                                # your GPU account
export P=era5-ace2-2000-2002                         # your pack
export D=/work/ab0995/a270308/sprint-era5/$P
export Y=$(echo $P | cut -d- -f3)                    # first year of the pack, e.g. 2000
export PATH=$S/aimip/bin:$PATH:/work/ab0995/a270308/sprint-era5/sqfuse-helpers   # squashfuse, see below
aimip() { command -v squashfuse_ll > /dev/null || { echo "squashfuse missing: run the export lines first" >&2; return 1; }; command aimip "$@"; }
mkdir -p $S && cd $S
```

**Why the `sqfuse-helpers` line and the `aimip()` guard.** With `squashfuse` on the `PATH`, Apptainer mounts the
container image (7.9 GB file) in about a second, on the login node and in the GPU jobs. Without it, every `aimip`
command silently unpacks the image into `/tmp` of the node (26–38 GB and 1–2 minutes each time), and with many
users this fills the shared `/tmp` of the login node. The guard stops `aimip` in a shell where the `export` lines are missing, but only where the `aimip()` line was
run too: in every new shell run the whole block, not only the `PATH` line.
Never point `APPTAINER_TMPDIR` at `/work` or `/scratch`. On another machine, make the same tools with
`mamba create -p $S/sqfuse -c conda-forge squashfuse fuse-overlayfs` and append `$S/sqfuse/bin` to the `PATH`.

## 1. Install aimip-claima (about 10 minutes, once)

The container image is ready on `/work`, built from the same commit and tested. Copy it and install **without
`--build`**, so nobody builds an image on a shared login node. Run the block as it is: each line stops the chain if
the previous one failed.

```bash
module load git
I=/work/ab0995/a270308/sprint-era5/image
type squashfuse_ll && cd $S && { [ -d aimip-claima ] || git clone https://github.com/CLAIMA-EU/aimip-claima.git; } \
  && cd aimip-claima && git checkout 18de111 \
  && mkdir -p $S/aimip/images \
  && cp $I/aimip-1.4.0.dev0.sif $I/aimip-1.4.0.dev0.src.sha256 $S/aimip/images/ \
  && (cd $S/aimip/images && sha256sum -c $I/SHA256SUMS) \
  && chmod u+w $S/aimip/images/aimip-1.4.0.dev0.sif $S/aimip/images/aimip-1.4.0.dev0.src.sha256 \
  && bash install/install-container.sh --prefix $S/aimip --site levante --account $ACC --run-root $S/runs \
  && cd $S && aimip --version \
  && aimip fetch -m ace2-era5      # weights and forcing of the original model, 4–6 minutes
```

`git checkout 18de111` keeps the source matching the image. **Never add `--build` on Levante**: if the installer
asks for it (another commit, missing image file), stop and tell the organisers. The ERA5 packs were checked
centrally (`SHA256SUMS` in each pack), so there is no need to check them again. The block can be run again
(it reuses the clone), but **not while a job of yours runs**: the copy rewrites the image those jobs have mounted.

Then set up training for Levante and run the training smoke test (about 10 minutes plus queue): two short
training segments, the second continuing from the checkpoint of the first, an export and 8 inference steps,
on synthetic data.

```bash
aimip train site init --preset levante --account $ACC --mem-per-gpu 128G
aimip train site check
cd $S/runs
aimip train smoke new ace2-era5 --out smoke-ace2
aimip train submit smoke-ace2
squeue --me                            # wait until the job is gone (do not loop on aimip train status)
aimip train status smoke-ace2          # both segments finished
aimip train smoke verify smoke-ace2    # every stage should say passed
```

`--mem-per-gpu 128G` is needed: with the preset's 64 GB the validation of ACE2-ERA5 runs out of memory.

## 2. Fine-tune (about 35 minutes on one A100)

```bash
cd $S/runs
aimip train new ace2-era5 --data $D \
    --train-start $Y-01-01 --train-stop $((Y+1))-12-31 \
    --valid-start $((Y+2))-01-01 --valid-stop $((Y+2))-12-31 \
    --epochs 1 --lr 1e-5 --gpus 1 --time 01:30:00 --out ft-$Y
aimip train submit ft-$Y
squeue --me                     # wait until the job is gone, then:
aimip train status ft-$Y        # completed
aimip train export ft-$Y        # writes ft-$Y/export/<name>.tar
```

`train new` prints the plan (data, schedule, resources) and submits nothing; read it before `train submit`.
Keep `--time 01:30:00`: one epoch on two years needs about 31 minutes with validation (measured), and a short
time limit lets Slurm start the job in gaps between long jobs (without it the job asks for 12 hours and waits much
longer).

### Stop and continue

A training runs as a Slurm job array of **segments**, one after the other. Each segment saves a checkpoint every
500 batches (`--checkpoint-every N`) and again when Slurm stops it at its time limit; the next segment continues
from it by itself. Longer trainings therefore need nothing extra: with `--epochs 3 --segment-epochs 1` each
segment trains one epoch (`train new` prints the number of segments in the plan).

To stop a training by hand and continue later:

```bash
cd $S/runs
scancel $(cut -d_ -f1 $S/runs/ft-$Y/train-job.id)     # stop a RUNNING job; it saves a checkpoint before it ends
squeue --me                                            # wait until the job is gone
aimip train status ft-$Y                               # State: cancelled, and the number of batches done
ls -l $S/runs/ft-$Y/train/training_checkpoints/        # ckpt.tar (7 GB)

# continue later: a new run that starts from the weights of that checkpoint
cd $S/runs && ls -l $S/runs/ft-$Y/train/training_checkpoints/ckpt.tar && \
aimip train new ace2-era5 --data $D \
    --train-start $Y-01-01 --train-stop $((Y+1))-12-31 \
    --valid-start $((Y+2))-01-01 --valid-stop $((Y+2))-12-31 \
    --epochs 1 --lr 1e-5 --gpus 1 --time 01:30:00 \
    --checkpoint $S/runs/ft-$Y/train/training_checkpoints/ckpt.tar --out ft-$Y-cont
aimip train submit ft-$Y-cont
```

A run directory is submitted only once (`aimip train submit` on a cancelled run says `already submitted`), so the
continuation is a new directory. Its plan says `start from: checkpoint: own checkpoint`; it takes the weights,
while the epoch count, the learning-rate schedule and the optimizer state start again. Continue only if
`ckpt.tar` has its full size (about 7 GB); a job cancelled while still waiting in the queue has no checkpoint.
Tested on Levante: stopped after 145 batches, checkpoint written at the stop, continuation trained 100 batches
from it and finished.

## 3. Run the fine-tuned and the original model for the validation year

Both runs start from the ERA5 state of 1 January of the validation year, taken from the pack (aimip ships start
states only for 1979 and 2001, so we make our own):

```bash
module load cdo
cdo -s seltimestep,1 $D/era5_ace2_$((Y+2)).nc $S/runs/ic-$((Y+2)).nc       # 14 MB, a few seconds
CK=$(ls $S/runs/ft-$Y/export/*.tar | head -1)                               # paths must be absolute
cd $S/runs
aimip run ace2-era5 --lora $CK --ic $S/runs/ic-$((Y+2)).nc --start $((Y+2))-01-01 --length 1y --name ft-run-$Y
aimip run ace2-era5            --ic $S/runs/ic-$((Y+2)).nc --start $((Y+2))-01-01 --length 1y --name base-run-$Y
aimip submit ft-run-$Y && aimip submit base-run-$Y
aimip watch ft-run-$Y && aimip watch base-run-$Y
aimip summary ft-run-$Y; aimip summary base-run-$Y
```

`aimip run` prepares the run on the login node and takes 1–3 minutes (measured).
A one-year run takes about 4 minutes on the GPU. Outputs are in `$S/runs/<name>/`.

## 4. Compare with ERA5

```bash
module load python3
python3 /work/ab0995/a270308/sprint-era5/compare.py $D/era5_ace2_$((Y+2)).nc $S/runs/base-run-$Y $S/runs/ft-run-$Y
```

It prints, for ERA5 and each run, the annual global mean of 2 m temperature, precipitation, surface pressure,
outgoing longwave radiation and 500 hPa height, and the RMSE of the 12 monthly global means against ERA5
(about 20 seconds). Run months are matched to ERA5 by date; a run that does not cover all 12 months of the ERA5
year is listed with its missing months and gets no annual numbers. Our rehearsal with this guide (pack 2000–2002,
one epoch, `--lr 1e-5`, runs for 2002):

```
ERA5: /work/ab0995/a270308/sprint-era5/era5-ace2-2000-2002/era5_ace2_2002.nc (year 2002)
run base-run-2000: all 12 months
run ft-run-2000: all 12 months

Annual global mean (months weighted by their number of days)
variable                            ERA5      base-run-2000        ft-run-2000
2 m temperature (K)              287.531            287.507            287.468
precipitation (mm/day)             2.938              2.865              2.922
surface pressure (hPa)           985.644            985.616            985.580
outgoing longwave (TOA) (W/m2)   242.337            242.217            242.237
500 hPa height (m)              5662.963           5662.377           5660.181

RMSE of the 12 monthly global means against ERA5
variable                                      base-run-2000        ft-run-2000
2 m temperature (K)                                  0.1011             0.1246
precipitation (mm/day)                               0.0786             0.0576
surface pressure (hPa)                               0.0321             0.0655
outgoing longwave (TOA) (W/m2)                       0.4204             0.3872
500 hPa height (m)                                   2.5133             3.9512
```

One epoch moves the model a little, in both directions: precipitation and outgoing longwave get closer to ERA5,
2 m temperature and 500 hPa height drift further. Is that the same for your pack and your settings?

Maps and other diagnostics are in each run directory: `monthly_mean_predictions.nc` (monthly means of every
variable), `time_mean_diagnostics.nc`, `annual_diagnostics.nc`, `power_spectrum_diagnostics.nc`.


## Without a Levante account

The packs can also be downloaded by link (valid until 17 December 2026; about 96 MB/s measured, 7 minutes per pack):

```bash
mkdir -p <run root>/data/era5-ace2-2000-2002 && cd <run root>/data/era5-ace2-2000-2002
while read f u; do curl -fL --retry 5 -o "$f" "$u"; done < era5-ace2-2000-2002.urls
sha256sum -c SHA256SUMS
```

`<pack>.urls` is the link list in [`links/`](links/) (one line per file, file name then link); all links and a ready
command are in [`DATA-LINKS.md`](DATA-LINKS.md).

Then install aimip-claima on your machine ([installation](https://github.com/CLAIMA-EU/aimip-claima/blob/main/docs/installation.md))
and use `--data <run root>/data/<pack>` in step 2. Machines without internet on the cluster (MareNostrum 5) need
the offline route: `docs/installation.md`, section on `aimip bundle`, and the pack copied in with `rsync`.

## If something goes wrong

| symptom | what to do |
|---|---|
| `Permission denied` on `$D` | tell the organisers |
| training cannot find the data | check `ls $D`; the path must be under `/work` or your run root |
| job waits long in the queue | `squeue --me --start`; keep `--gpus 1` |
| installer says "re-run with --build" | do not; check `git checkout 18de111` and the copied files, else tell the organisers |
| an `aimip` command was killed (Ctrl-C twice, lost connection) | on the same login node where it ran (`hostname`; `ssh levanteN`): `pgrep -u $USER -a squashfuse; pgrep -u $USER -a fuse-overlayfs`; if no `aimip` or other Apptainer command of yours runs on this node, `kill <PID>` for exactly the PIDs these lines show; if unsure, ask the organisers (`fusermount -u` does not apply) |
| `aimip` says "squashfuse missing" | run the `export` lines and the `aimip()` line from the top again |
| anything else | `aimip doctor`, then the logs in `$S/runs/ft-$Y/` |
