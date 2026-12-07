# Training bench: one H100 64 GB vs one A100 80 GB

Twelve emulators were trained with aimip on one NVIDIA H100 64 GB (MareNostrum 5 ACC) and on one NVIDIA A100 80 GB
(DKRZ Levante), with the same software, recipe, data and number of updates on both GPUs. Results: `RESULTS.md`.

`recipes/<model>-long/` and `recipes/<model>-smoke/` hold the `train-config.yaml`, `train-plan.json` and `train.sbatch`
that aimip generated for each H100 run. Site paths are replaced by placeholders (`<PREFIX>` install prefix,
`<RUN_ROOT>` run root, `<TRAIN_SITE_JSON>` site profile, `<ACCOUNT>` Slurm account), so the digests inside
`train-plan.json` no longer match these copies; they are for reading, not for submitting.

## Software
aimip 1.4.0.dev0 (this repository, main 18de111), torch 2.14.0+cu130. fme 2026.5.1 for the seven fme long runs;
the fme 2026.10.0 overlay for the HiRO-ACEv2 and SamudrACE-E3SMv3 smoke runs; geoarches for ArchesWeather/Gen;
the samudra 2024 trainer for Samudra-OM4.

## Rerunning
Prepare each run with `aimip train new` (or `aimip train smoke new`) on your own site, using the options in the table
below, then `aimip train submit <run>`. Training data were generated with aimip's data generators for the bench;
`--data` / `--valid-data` point to your own copies.

| Run | Options of `aimip train new <model> --out <run>` |
|---|---|
| ace2-era5, ace2-shield, ace2-som, ace2-eamv3 | `--epochs 4 --segment-epochs 4 --segments 1 --batch-size 2 --lr 1e-5 --seed 0 --gpus 1 --nodes 1 --time 01:55:00 --checkpoint-every 500 --num-data-workers 4` |
| ace2s-shield-plus | `--epochs 10 --segment-epochs 10 --segments 1 --batch-size 1 --lr 1e-5 --seed 0 --gpus 1 --nodes 1 --time 01:55:00 --checkpoint-every 500 --num-data-workers 4` |
| hiro-ace (ace2s-shield-plus data) | `--epochs 14 --segment-epochs 14 --segments 1 --batch-size 1 --lr 1e-5 --seed 0 --gpus 1 --nodes 1 --time 01:55:00 --checkpoint-every 500 --num-data-workers 4` |
| samudrace-cm4 | `--epochs 9 --segment-epochs 9 --segments 1 --batch-size 1 --lr 1e-5 --n-forward-steps 2 --seed 0 --gpus 1 --nodes 1 --time 01:55:00 --checkpoint-every 500 --num-data-workers 4` |
| archesweather | `--epochs 7 --segment-epochs 7 --segments 1 --batch-size 1 --batches-per-epoch 1000 --lr 1e-5 --seed 0 --gpus 1 --nodes 1 --time 01:55:00 --checkpoint-every 1000 --num-data-workers 8` |
| archesweathergen | `--epochs 4 --segment-epochs 4 --segments 1 --batch-size 1 --batches-per-epoch 1000 --lr 1e-5 --seed 0 --gpus 1 --nodes 1 --time 01:55:00 --checkpoint-every 1000 --num-data-workers 8` |
| samudra-om4 (zarr store as both train and valid) | `--epochs 5 --segment-epochs 5 --segments 1 --batch-size 2 --batches-per-epoch 400 --lr 1e-5 --seed 0 --engine zarr --file-pattern OM4 --gpus 1 --nodes 1 --time 01:55:00 --checkpoint-every 400 --num-data-workers 12` |
| hiro-acev2, samudrace-e3smv3 | `aimip train smoke new <model> --out <run> --gpus 1 --nodes 1 --time 00:30:00` |

## Limits found
- HiRO-ACEv2 full recipe: CUDA OOM on the one tested 80 GB A100 in end-of-epoch validation (aimip sets validation
  batch 8 at training batch 1). SamudrACE-E3SMv3 full recipe: CUDA OOM on that A100 in the first update (1 and 2
  coupled steps). More than one GPU was not tested. Neither full recipe was run on the 64 GB H100.
- All other models ran on the 64 GB H100, including ACE2S-SHiELD+ (62 523 MiB) and hiro-ace (63 667 MiB) of
  65 247 MiB. Peaks were sampled every 15 s, so the real peak may be slightly higher.
