# Same training as the authors

`aimip train` should change model weights in the same way as the authors' own training code. Each model with a public
training recipe is checked with `aimip train parity <model>`:
- both arms start from the same synthetic or sliced data, the same initial weights, and the same seed;
- both arms run with deterministic PyTorch/cuDNN flags verified in-process (`warn_only=False`, falling back to
  `warn_only=True` with two repeats per arm when an op has no deterministic CUDA kernel);
- `aimip train` makes five optimizer updates;
- the authors' trainer, run from its hash-verified configuration file, makes five optimizer updates too;
- only user keys (paths, seed, step/epoch count, worker count) differ by default; every other configuration difference
  is audited and named.

The parity runner compares the per-step losses, final trainable weights, and all remaining state-dict buffers after the
fifth update. The reference registry is in `src/aimip/train_references.json` and the runner is in
`src/aimip/train_parity.py`.

## Results

Levante A100 80 GB, one GPU per arm, five updates, deterministic flags verified in both arms.

| Model | Authors' code and config (repo@commit, file) | How our arm runs (authors' entry point) | Verdict | Largest relative loss difference | ‖ΔW‖/‖W‖ after 5 updates | Named differences (short) | Levante job |
|---|---|---|---|---|---|---|---|
| `archesweather` | `INRIA/geoarches@4d0c77a1`, `geoarches/configs/experiment/aimip_archesweather.yaml` | `python -m geoarches.main_hydra` | `bit-identical` | `0` | `0`, identical bits | none beyond user keys | — |
| `archesweathergen` | `INRIA/geoarches@4d0c77a1`, `geoarches/configs/experiment/aimip_archesweathergen.yaml` | `python -m geoarches.main_hydra` | `bit-identical` | `0` | `0`, identical bits | `pred_path=null` (on-the-fly 4-seed Mx4 in both arms) | — |
| `ace2-era5` | `ai2cm/ace@70c966ed` (`fme 2026.1.1`), `configs/ace-train-config.yaml` (AIMIP Phase 1 v0.1) | `python -m fme.ace.train` | `bit-identical` | `0` | `0`, identical bits | `parameter_init`, smoke `inference` off | — |
| `ace2s-shield-plus` | `ai2cm/ace@4ca6589b` (`fme 2026.4.0`), `one-step-pre-train-config-full.yaml` | `python -m fme.ace.train` | `bit-identical` | `0` | `0`, identical bits | `parameter_init`, smoke `inference` off | — |
| `hiro-acev2` | `ai2cm/ace` (`fme==2026.10.0` release package), `configs/ace/fine-tune-xshield.yaml` | `python -m fme.ace.train` | `bit-identical` | `0` | `0`, identical bits | `time_buffer=0` in both arms for 5-update parity (`1` in real training) | — |
| `ace2s` | `ai2cm/ace@82aa5536` (`fme 2026.1.0`), `configs/experiments/2025-11-15-ace2s-x-shield/train-x-shield-multi-step-fine-tuning.yaml` | `python -m fme.ace.train` | `bit-identical` | `0` | `0`, identical bits | `--subset-samples 1` order pin; `SpectralConvS2` layout canonicalized | `29345335` (re-check `29347491`) |
| `hiro-ace` | `ai2cm/ace@82aa5536` (`fme 2026.1.0`), `configs/experiments/2025-11-15-ace2s-x-shield/train-x-shield-multi-step-fine-tuning.yaml` | `python -m fme.ace.train` | `bit-identical` | `0` | `0`, identical bits | `--subset-samples 1` order pin; `SpectralConvS2` layout canonicalized | `29345336` (re-check `29347492`) |
| `camulator` | `WillyChap/miles-credit@d0eb9add`, `climate/camulator_config.yml` | `python applications/train.py` | `bit-identical` | `0` | `0`, identical bits | smoke validation off | `29341724` |
| `md-1.5` | `kjhall01/monthly-diffusion@b077d3bc`, `scripts/train_conditional_pvae_on_era5.py` | authors' `CVAE.train_model` | `bit-identical` | `0` | `0`, identical bits | none beyond user keys | `29343417` |
| `spherical-dyffusion` | `Rose-STL-Lab/spherical-dyffusion@a10b3e7f`, `src/configs/experiment/fv3gfs_dyffusion.yaml` | `python run.py` | `bit-identical` (same patched config) | `0` | `0`, identical bits | tree at `a10b3e7f` cannot compose as-is (2 staged patches: `fv3gfs.yaml:9` override keyword, `diffusion/dyffusion.yaml:4` deleted); released-checkpoint layout (`HGTsfc` input, `DSWRFtoa` forcing, `dropout_mlp=0.02`); frozen interpolator | `29347490` |
| `dlesym-v0-isccp` | `AtmosSci-DLESM/DLESyM@91ffcbe8`, `models/dlwp/.hydra/config.yaml` (Git LFS) | authors' `Trainer` subclass (`scripts/train.py`) | `bit-identical` | `0` | `0`, identical bits | `T_max=1` for 1-epoch parity; duplicate `.mdlus` `activation.cap` alias dropped identically in both arms | `29349736` |
| `dlesym-aimip` | `AtmosSci-DLESM/DLESyM@91ffcbe8`, `models/dlwp/.hydra/config.yaml` (Git LFS) | authors' `Trainer` subclass (`scripts/train.py`) | `bit-identical` | `0` | `0`, identical bits | `T_max=1` for 1-epoch parity; duplicate `.mdlus` `activation.cap` alias dropped identically in both arms | `29349737` |
| `archesclimate-ssp` | `grahamclyne/ArchesClimate-SSP@06ce82dc`, `configs/module/archesclimate-ssp-deterministic.yaml` | `python main_hydra.py` | `within-noise` (diff `0`, buffers bit-identical) | `0` | `0`, identical bits | `avg_pool3d_backward_cuda` non-deterministic (`warn_only=True`); `compile=False`, `warmstart_strict=False` | `29343155` |
| `cbottle-3d` | `NVlabs/cBottle@f0f51998`, `scripts/train_coarse.py` | authors' `TrainingLoop` subclass (`scripts/train_coarse.py`) | `within-noise` (diff `0`, buffers bit-identical) | `0` | `0`, identical bits | `_bincount_cuda` non-deterministic (`warn_only=True`); low-noise specialist bounds + 5 checkpoint-derived architecture keys | `29343154` |
| `ace2-shield` | `ai2cm/ace@c8336903` (2024 `fme`), `experiments/training-shield-amip/base-config.yaml` | `python -m fme.ace.train` | `failed` (explained) | `4.35e-7` | `2.34e-6` | `--subset-samples 1`; cross-PyTorch numerics (authors' 2024 `fme` requires torch 2.4.1, ours uses torch 2.14) | — |
| `ace2-som` | `ai2cm/ace@af79580d` (2024 `fme`), `ACE2-SOM-experiments/base-config-multi-climate.yaml` | `python -m fme.ace.train` | `failed` (explained) | `8.14e-7` | `3.77e-6` | `--subset-samples 1`; cross-PyTorch numerics (authors' 2024 `fme` requires torch 2.4.1, ours uses torch 2.14) | — |
| `samudra-om4` | `M2LInES/Samudra@85474ae6`, `configs/exp/train_unet_global_3D_all_hfds_anom_1975.yaml` | authors' 2024 `src/train_3D.py` `Trainer` subclass (`submitit_hydra.py`) | `bit-identical` | `0` | `0`, identical bits | `wandb_name` release overrides (`batch_size=4`, `hist=1`, `region=global_3D`, `scheduler=True`, `T=70`, `unet.ch_width`, `n_out=154`), parity `N_samples`/`N_val` | `29350052` |
| `ace2-eamv3` | `ai2cm/ace@4ca6589b`, none published | `python -m fme.ace.train` | `no-public-trainer` | — | — | `fme` is public, but no training config for `allenai/ACE2-EAMv3` is published (`ai2cm/ace` has E3SM data-processing configs only; HF repo has no training YAML) | — |
| `samudrace-cm4` | `ai2cm/ace@1beed635`, none published | `python -m fme.coupled.train` | `no-public-trainer` | — | — | no faithful training config for the Sep/Oct 2025 `allenai/SamudrACE-CM4-piControl` checkpoint (GRL repo has figure notebooks only; later Apr 2026 `cm4-piControl` YAML uses a different atmosphere corrector and `crps_training` schema; Mar 2025 coupled YAML differs on `sea_ice_fraction` and 350 of 376 leaves) | — |
| `samudrace-e3smv3` | `ai2cm/ace@4ca6589b`, none published | `python -m fme.coupled.train` | `no-public-trainer` | — | — | no coupled training config for `allenai/SamudrACE-E3SMv3` is published (`ai2cm/ace` has E3SMv3 data-processing configs only; HF repo has inference config only) | — |
| `dlesym-v1.0` | `NVIDIA/physicsnemo@1dacf8d6`, none published | `examples/weather/dlwp_healpix/train.py` | `no-public-trainer` | — | — | release package holds inference config only; `physicsnemo` ships example `hpx32` configs and `AtmosSci-DLESM/DLESyM` publishes v0 configs only, not the v1.0 release training recipe | — |
| `dlesym-v1.1` | `NVIDIA/physicsnemo@1dacf8d6`, none published | refused | `refused` | — | — | no public ensemble CRPS training recipe | — |
| `lora` | `aimip-claima` (no authors' LoRA trainer) | `aimip train new <model> --lora RANK[:ALPHA]` | `aimip-extension` | — | — | two-run deterministic reproducibility check (losses, adapter weights, buffers, frozen base weights) | — |

## What this shows and what it does not

- `bit-identical` means both arms ran the same code path and produced the same per-step losses, trainable weights, and
  state-dict buffers over five updates on synthetic or sliced data. It is not a full training run on the authors'
  datasets, and it does not prove that published release checkpoints can be reproduced from scratch.
- For `spherical-dyffusion`, the authors' published tree at `a10b3e7f` cannot compose as-is because of two upstream
  Hydra config errors. The verdict compares our trainer against the authors' trainer on the same patched config, not
  against an unmodified runnable authors' setup.
- For `hiro-acev2`, parity sets `train_loader.time_buffer=0` in both arms so five single updates draw the same samples.
  Real training keeps `train_loader.time_buffer=1`.
- For `ace2-era5`, the AIMIP Phase 1 weights are not published; the registry model is the earlier ACE2-ERA5 checkpoint.
  The row checks the training recipe, not reproduction of those weights.
- `within-noise` (`archesclimate-ssp`, `cbottle-3d`) means a CUDA op (`avg_pool3d_backward_cuda`, `_bincount_cuda`) has
  no deterministic implementation, so both arms ran with `warn_only=True` and two repeats each. On Levante A100, cross-arm
  loss and weight differences were `0` and all buffers matched bit for bit.
- `failed` (`ace2-shield`, `ace2-som`) reflects a PyTorch version boundary rather than a recipe mismatch: the authors'
  2024 `fme` requires PyTorch 2.4.1 whereas `aimip` uses PyTorch 2.14. With `--subset-samples 1` fixing batch order,
  remaining relative differences are `4.35e-7` / `8.14e-7` in loss and `2.34e-6` / `3.77e-6` in weights.
- `no-public-trainer` (`ace2-eamv3`, `samudrace-cm4`, `samudrace-e3smv3`, `dlesym-v1.0`) and `refused` (`dlesym-v1.1`)
  mean the authors did not publish a training recipe matching the released checkpoint, so no parity comparison was
  possible.
- `lora` is an `aimip` extension with no authors' equivalent; parity checks bit-identical reproducibility across two
  runs and verifies that base weights stay frozen.
