# Sprint 001: full fine-tuning of ACE2-ERA5 on Levante A100, step by step

The short version of [`SPRINT-GUIDE.md`](SPRINT-GUIDE.md) (the full guide with explanations). Own data:
[`CUSTOM-DATA.md`](CUSTOM-DATA.md); slides: [`claima-sprint-001.pdf`](claima-sprint-001.pdf); comparison script:
[`compare.py`](compare.py).

**What we do:** a full fine-tune of the published ACE2-ERA5 weights (all weights train; LoRA is not available for
the `ace2-*` models, see [LoRA](#lora-other-models) below). Train on 2 years of ERA5, validate on the 3rd, then run
the fine-tuned and the original model for that year and compare both with ERA5.

**Data:** three ready ERA5 packs on Levante, nothing to download:

| pack | train | validate | path |
|---|---|---|---|
| 1990–1992 | 1990–91 | 1992 | `/work/ab0995/a270308/sprint-era5/era5-ace2-1990-1992` |
| 2000–2002 | 2000–01 | 2002 | `/work/ab0995/a270308/sprint-era5/era5-ace2-2000-2002` |
| 2010–2012 | 2010–11 | 2012 | `/work/ab0995/a270308/sprint-era5/era5-ace2-2010-2012` |

Each pack holds 3 NetCDF files, one per year, about 13.5 GB each. The data is 6-hourly ERA5 on the ACE2-ERA5 grid
(1° Gaussian, 8 layers) and contains all 56 fields the model reads or predicts, so a pack goes into `--data` as it
is. No Levante access? Download the packs by link: [`DATA-LINKS.md`](DATA-LINKS.md) (valid until 17 December 2026).

**You need:**

- a Levante project with GPU hours (`<project>_gpu`);
- about 60 GB free in your `/scratch`.

Work on a login node, best inside `tmux`.

## 0. Environment: run this whole block in EVERY new shell

```bash
export S=/scratch/${USER:0:1}/$USER/sprint
export ACC=ab0995_gpu                      # your GPU account
export P=era5-ace2-2000-2002               # your pack
export D=/work/ab0995/a270308/sprint-era5/$P
export Y=$(echo $P | cut -d- -f3)
export PATH=$S/aimip/bin:$PATH:/work/ab0995/a270308/sprint-era5/sqfuse-helpers
aimip() { command -v squashfuse_ll > /dev/null || { echo "squashfuse missing: run the export lines first" >&2; return 1; }; command aimip "$@"; }
mkdir -p $S && cd $S
```

⚠️ The `sqfuse-helpers` line makes Apptainer *mount* the container image. Without it, every `aimip` call unpacks
about 30 GB into the shared `/tmp` of the login node.

- **Never use `--build`.**
- Never set `APPTAINER_TMPDIR` to `/work` or `/scratch`.

## 1. Install (about 10 minutes, once)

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
  && aimip fetch -m ace2-era5
```

Smoke test (about 10 minutes plus queue):

```bash
aimip train site init --preset levante --account $ACC --mem-per-gpu 128G
aimip train site check
cd $S/runs
aimip train smoke new ace2-era5 --out smoke-ace2
aimip train submit smoke-ace2
squeue --me                          # wait until the job is gone
aimip train smoke verify smoke-ace2  # every stage: passed
```

## 2. Fine-tune (about 35 minutes on one A100)

```bash
cd $S/runs
aimip train new ace2-era5 --data $D \
    --train-start $Y-01-01 --train-stop $((Y+1))-12-31 \
    --valid-start $((Y+2))-01-01 --valid-stop $((Y+2))-12-31 \
    --epochs 1 --lr 1e-5 --gpus 1 --time 01:30:00 --out ft-$Y
aimip train submit ft-$Y
squeue --me                    # wait until the job is gone
aimip train status ft-$Y       # completed
aimip train export ft-$Y       # writes ft-$Y/export/<name>.tar
```

`train new` only prints the plan; read it before `submit`. Keep `--time 01:30:00` so the job starts sooner.

**Stop and continue.**

- **Stop:** `scancel` on a running job writes a checkpoint, `ckpt.tar` (about 7 GB).
- **Continue:** make a new run with `--checkpoint $S/runs/ft-$Y/train/training_checkpoints/ckpt.tar --out ft-$Y-cont`;
  the rest of the command stays as above.
- Details are in [`SPRINT-GUIDE.md`](SPRINT-GUIDE.md#stop-and-continue).

## 3. Run the fine-tuned and the original model for the validation year (about 4 minutes each)

```bash
module load cdo
cdo -s seltimestep,1 $D/era5_ace2_$((Y+2)).nc $S/runs/ic-$((Y+2)).nc
CK=$(ls $S/runs/ft-$Y/export/*.tar | head -1)
cd $S/runs
aimip run ace2-era5 --lora $CK --ic $S/runs/ic-$((Y+2)).nc --start $((Y+2))-01-01 --length 1y --name ft-run-$Y
aimip run ace2-era5            --ic $S/runs/ic-$((Y+2)).nc --start $((Y+2))-01-01 --length 1y --name base-run-$Y
aimip submit ft-run-$Y && aimip submit base-run-$Y
aimip watch ft-run-$Y && aimip watch base-run-$Y
```

`--lora` in `aimip run` accepts any checkpoint of the model, a full fine-tune too.

## 4. Compare with ERA5 (about 20 seconds)

```bash
module load python3
python3 /work/ab0995/a270308/sprint-era5/compare.py $D/era5_ace2_$((Y+2)).nc $S/runs/base-run-$Y $S/runs/ft-run-$Y
```

It prints the annual global means and the RMSE of the 12 monthly means against ERA5 for 2 m temperature,
precipitation, surface pressure, outgoing longwave and 500 hPa height.

Then try other settings:

- more epochs: `--epochs 3`;
- another learning rate: `--lr 1e-4`;
- another pack.

Post your table and settings in a thread in Mattermost #sprints.

**Measured on Levante:**

- install: 2 minutes, plus 4–6 minutes of model download;
- one epoch: 31 minutes;
- one-year run: about 4 minutes.

## LoRA (other models)

LoRA trains small adapter matrices and keeps the published weights frozen. It works for **`ace2s`,
`ace2s-shield-plus`, `hiro-ace` and `hiro-acev2`**. For the `ace2-*` models (`ace2-era5`, `ace2-shield`,
`ace2-eamv3`, `ace2-som`), `--lora` stops with a message because their network has no LoRA fields.

- **Already tested:** LoRA training was checked on Levante when the training code was built: a smoke test, and a
  reproducibility test with `ace2s --lora 8` in which two runs gave bit-identical results (see
  `docs/training-parity.md`).
- **Not tested on the ERA5 packs:** the LoRA models were trained on SHiELD simulation data, not on ERA5, so they
  need data in their own format (variables and grid).
- **To try the chain without data**, run the smoke test on synthetic data:

```bash
aimip fetch -m ace2s
aimip train smoke new ace2s --lora 8 --out smoke-lora
aimip train submit smoke-lora
squeue --me                          # wait until the job is gone
aimip train smoke verify smoke-lora  # also checks that the published weights are unchanged
```

For real LoRA training, follow `docs/training.md` → *LoRA*. The command is `aimip train new ace2s --lora 8 --data
<dir> ...`, and the run uses the export with `aimip run -m ace2s --lora <export>.tar`.

Bugs and ideas go to [GitHub issues](https://github.com/CLAIMA-EU/aimip-claima/issues). Questions go to Mattermost
#sprints.
