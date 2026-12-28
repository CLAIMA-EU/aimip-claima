# Same training as the authors

`aimip train` should change model weights in the same way as the authors' own training code. Each model with a public
training recipe is checked with `aimip train parity <model>`:
- both arms start from the same synthetic or sliced data, the same initial weights, and the same seed;
- both arms run with deterministic PyTorch/cuDNN flags verified in-process (`warn_only=False`, falling back to
  `warn_only=True` with two repeats per arm when an op has no deterministic CUDA kernel); those flags apply only to
  `aimip train parity`, never to normal `aimip train new`/`resume`;
- `aimip train` makes five optimizer updates (six over three epochs for `md-1.5` so epoch 2 exercises the
  `epoch % 20 == 2` denoising branch);
- the authors' trainer, run from its hash-verified configuration file, makes the same updates too;
- only user keys (paths, seed, step/epoch count, worker count, batch size, sampling with replacement, validation and
  logging switches, trainer mode, checkpoint-load flags — see `user_keys` per model in
  `src/aimip/train_references.json` for the exact leaf list) differ by default; every other configuration difference
  is audited and named.

The parity runner compares the per-step losses, final trainable weights, all remaining state-dict buffers, and EMA
state (`ema.ema_params`/`ema.num_updates` in `fme` — or the sibling `ema_ckpt.tar` written next to `ckpt.tar` by 2024
`fme`, where `ckpt["ema"]` stores tracker metadata only — plus EMA tensors in any other backend that keeps an EMA,
reported as `compared_ema_tensors`) after the final update. The reference registry is in
`src/aimip/train_references.json` and the runner is in `src/aimip/train_parity.py`.

## Results

Levante A100 80 GB, one GPU per arm, five updates (six over three epochs for `md-1.5`), deterministic flags verified in
both arms, measured on a single build.

| Model | Authors' code and config (repo@commit, file) | How our arm runs | Verdict | Largest relative loss difference | ‖ΔW‖/‖W‖ after parity updates | Named differences & declared shims (short) | Levante job |
|---|---|---|---|---|---|---|---|
| `archesweather` | `INRIA/geoarches@4d0c77a1`, `geoarches/configs/experiment/aimip_archesweather.yaml` | `python -m geoarches.main_hydra` | `bit-identical` | `0` | `0`, identical bits | none beyond user keys; `tensordict>=0.15` compat hook | `29364529` |
| `archesweathergen` | `INRIA/geoarches@4d0c77a1`, `geoarches/configs/experiment/aimip_archesweathergen.yaml` | `python -m geoarches.main_hydra` | `bit-identical` | `0` | `0`, identical bits | `pred_path=null` (on-the-fly 4-seed Mx4 in both arms); `tensordict>=0.15` compat hook | `29364530` |
| `ace2-era5` | `ai2cm/ace@70c966ed` (`fme 2026.1.1`), `configs/ace-train-config.yaml` (AIMIP Phase 1 v0.1) | `python -m fme.ace.train` (`fme 2026.5.1`) | `bit-identical` | `0` | `0`, identical bits | `parameter_init`, smoke `inference` off; two `fme` versions gave identical bits (`torch 2.14.0+cu130` both arms); 71 EMA tensors bit-identical | `29364539` |
| `ace2s-shield-plus` | `ai2cm/ace@4ca6589b` (`fme 2026.4.0`), `one-step-pre-train-config-full.yaml` | `python -m fme.ace.train` (`fme 2026.5.1`) | `bit-identical` | `0` | `0`, identical bits | `parameter_init`, smoke `inference` off; 135 EMA tensors bit-identical | `29364540` |
| `hiro-acev2` | `ai2cm/ace` (`fme==2026.10.0` release package), `configs/ace/fine-tune-xshield.yaml` | `python -m fme.ace.train` (`fme 2026.10.0`) | `bit-identical` (authors' release, not commit) | `0` | `0`, identical bits | `time_buffer=0` in both arms for 5-update parity (`1` in real training); 135 EMA tensors bit-identical | `29364541` |
| `ace2s` | `ai2cm/ace@82aa5536` (`fme 2026.1.0`), `configs/experiments/2025-11-15-ace2s-x-shield/train-x-shield-multi-step-fine-tuning.yaml` | `python -m fme.ace.train` (`fme 2026.5.1`) | `bit-identical` | `0` | `0`, identical bits | `--subset-samples 1` order pin; `SpectralConvS2` layout canonicalized (author 4-D -> 5-D, weights & EMA); 103 EMA tensors bit-identical | `29364542` |
| `hiro-ace` | `ai2cm/ace@82aa5536` (`fme 2026.1.0`), `configs/experiments/2025-11-15-ace2s-x-shield/train-x-shield-multi-step-fine-tuning.yaml` | `python -m fme.ace.train` (`fme 2026.5.1`) | `bit-identical` | `0` | `0`, identical bits | `--subset-samples 1` order pin; `SpectralConvS2` layout canonicalized (author 4-D -> 5-D, weights & EMA); 103 EMA tensors bit-identical | `29364543` |
| `camulator` | `WillyChap/miles-credit@d0eb9add`, `climate/camulator_config.yml` | `python applications/train.py` | `bit-identical` | `0` | `0`, identical bits | smoke validation off; `optuna`/`echo` stubs on `ImportError` | `29364531` |
| `md-1.5` | `kjhall01/monthly-diffusion@b077d3bc`, `scripts/train_conditional_pvae_on_era5.py` | `aimip` resumable loop around the authors' `CVAE` pieces; parity against `CVAE.train_model` | `bit-identical` | `0` | `0`, identical bits | `num_epochs=3` in parity (covers epoch 2 `denoise=True` branch) | `29364532` |
| `spherical-dyffusion` | `Rose-STL-Lab/spherical-dyffusion@a10b3e7f`, `src/configs/experiment/fv3gfs_dyffusion.yaml` | `src.train.run_model` (`run.py`) | `bit-identical` (same patched config) | `0` | `0`, identical bits | tree at `a10b3e7f` cannot compose as-is (2 staged patches: `fv3gfs.yaml:9` override keyword, `diffusion/dyffusion.yaml:4` deleted); released-checkpoint layout (`HGTsfc` input, `DSWRFtoa` forcing, `dropout_mlp=0.02`); frozen interpolator; 125 EMA tensors bit-identical; both arms install `apex.normalization.FusedLayerNorm -> torch.nn.LayerNorm` shim on `ImportError` and `datamodule.num_workers >= 1` (`1` in parity) | `29364533` |
| `dlesym-v0-isccp` | `AtmosSci-DLESM/DLESyM@91ffcbe8`, `models/dlwp/.hydra/config.yaml` (Git LFS) | authors' `Trainer` subclass (`scripts/train.py`) | `bit-identical` | `0` | `0`, identical bits | `T_max=1` for 1-epoch parity; duplicate `.mdlus` `activation.cap` alias dropped identically in both arms; optional-dep shims | `29364534` |
| `dlesym-aimip` | `AtmosSci-DLESM/DLESyM@91ffcbe8`, `models/dlwp/.hydra/config.yaml` (Git LFS) | authors' `Trainer` subclass (`scripts/train.py`) | `bit-identical` | `0` | `0`, identical bits | `T_max=1` for 1-epoch parity; duplicate `.mdlus` `activation.cap` alias dropped identically in both arms; optional-dep shims | `29364535` |
| `archesclimate-ssp` | `grahamclyne/ArchesClimate-SSP@06ce82dc`, `configs/module/archesclimate-ssp-deterministic.yaml` | `python main_hydra.py` | `within-noise` (diff `0`, 34 buffers + 560 EMA tensors bit-identical) | `0` | `0`, identical bits | `avg_pool3d_backward_cuda` non-deterministic (`warn_only=True`); smoke `compile=False`, `warmstart_strict=False`; buffers & EMA compared | `29364536` |
| `cbottle-3d` | `NVlabs/cBottle@f0f51998`, `scripts/train_coarse.py` | authors' `TrainingLoop` subclass (`scripts/train_coarse.py`) | `within-noise` (diff `0`, 13 buffers bit-identical) | `0` | `0`, identical bits | `_bincount_cuda` non-deterministic (`warn_only=True`); low-noise specialist bounds + 5 checkpoint-derived architecture keys; `tensorboard` stub | `29364537` |
| `ace2-shield` | `ai2cm/ace@c8336903` (2024 `fme`), `experiments/training-shield-amip/base-config.yaml` | `python -m fme.ace.train` (`fme 2026.5.1`) | `failed` (cross-version) | `4.353e-7` | `2.341e-6` | `--subset-samples 1`; `cumsum_cuda_kernel` (`warn_only=True`, same-arm spread `0`); `SpectralConvS2` 4-D layout canonicalized in both arms; 103 EMA tensors compared (authors' `ema_ckpt.tar`); arms differ in both PyTorch (`2.4.1+cu121` vs `2.14.0+cu130`) and `fme` version (2024 vs `2026.5.1`) | `29364545` |
| `ace2-som` | `ai2cm/ace@af79580d` (2024 `fme`), `ACE2-SOM-experiments/base-config-multi-climate.yaml` | `python -m fme.ace.train` (`fme 2026.5.1`) | `failed` (cross-version) | `8.136e-7` | `3.772e-6` | `--subset-samples 1`; `cumsum_cuda_kernel` (`warn_only=True`, same-arm spread `0`); `SpectralConvS2` 4-D layout canonicalized in both arms; 103 EMA tensors compared (authors' `ema_ckpt.tar`); arms differ in both PyTorch (`2.4.1+cu121` vs `2.14.0+cu130`) and `fme` version (2024 vs `2026.5.1`) | `29364546` |
| `samudra-om4` | `M2LInES/Samudra@85474ae6`, `configs/exp/train_unet_global_3D_all_hfds_anom_1975.yaml` | authors' 2024 `src/train_3D.py` `Trainer` subclass (`submitit_hydra.py`) | `bit-identical` | `0` | `0`, identical bits | `wandb_name` release overrides (`batch_size=4`, `hist=1`, `region=global_3D`, `scheduler=True`, `T=70`, `unet.ch_width`, `n_out=154`), parity `N_samples`/`N_val`; single-GPU `env://` DDP shim | `29364538` |
| `ace2-eamv3` | `ai2cm/ace@4ca6589b`, none published | `python -m fme.ace.train` (`fme 2026.5.1`) | `no-public-recipe` | — | — | `fme` is public, but no training config for `allenai/ACE2-EAMv3` is published (`ai2cm/ace` has E3SM data-processing configs only; HF repo has no training YAML); `aimip train` applies standard `fme.ace.train` MSE/AdamW settings over the checkpoint's stepper | — |
| `samudrace-cm4` | `ai2cm/ace@1beed635`, none published | `python -m fme.coupled.train` (`fme 2026.5.1`) | `no-public-recipe` | — | — | no faithful training config for the Sep/Oct 2025 `allenai/SamudrACE-CM4-piControl` checkpoint (GRL repo has figure notebooks only; later Apr 2026 `cm4-piControl` YAML uses a different atmosphere corrector and `crps_training` schema; Mar 2025 coupled YAML differs on `sea_ice_fraction` and 350 of 376 leaves); `aimip train` applies the Apr 2026 `cm4-piControl/finetune-config.yaml` optimizer/EMA/loss-weight recipe (`fme_coupled.py`) as the closest published SamudrACE-CM4 fine-tuning settings | — |
| `samudrace-e3smv3` | `ai2cm/ace@4ca6589b`, none published | `python -m fme.coupled.train` (`fme 2026.10.0`) | `no-public-recipe` | — | — | no coupled training config for `allenai/SamudrACE-E3SMv3` is published (`ai2cm/ace` has E3SMv3 data-processing configs only; HF repo has inference config only); `aimip train` applies coupled `EnsembleLoss`/MSE defaults over the checkpoint's stepper, with `optimize_last_step_only=True` in smoke tests only to bound activation memory | — |
| `samudrace2-cm4` | `ai2cm/ace@73e41d54` (`fme 2026.12.0`), not compared | refused | `refused` | — | — | not wired yet: `aimip train` knows `fme` 2026.5.1 and 2026.10.0, this model needs 2026.12.0 | — |
| `dlesym-v1.0` | `NVIDIA/physicsnemo@1dacf8d6`, none published | `aimip` loop; no authors' trainer for the released checkpoint | `no-public-recipe` | — | — | release package holds inference config only; `physicsnemo` ships example `hpx32` configs and `AtmosSci-DLESM/DLESyM` publishes v0 configs only; `aimip train` runs its own smoke-only Adam + WeightedMSE loop | — |
| `dlesym-v1.1` | `NVIDIA/physicsnemo@1dacf8d6`, none published | refused | `refused` | — | — | no public ensemble CRPS training recipe | — |
| `lora` (`ace2s --lora 8`) | `aimip-claima` (no authors' LoRA trainer) | `aimip train new <model> --lora RANK[:ALPHA]` | `bit-identical` (`aimip-extension`) | `0` | `0`, identical bits | two-run deterministic reproducibility check (`ace2s --lora 8`: losses, batch times, adapter weights, buffers, 56 EMA tensors, and all frozen base weights verified bit-identical to initialization) | `29364544` |

## What this shows and what it does not

- `bit-identical` means both arms ran with the same configuration, seeds, and data (using the pinned authors' `fme`
  version vs installed `fme 2026.5.1` on the ACE rows where applicable, the `aimip` resumable loop vs `CVAE.train_model`
  on `md-1.5`, and declared shims where listed) and produced the same per-step losses, trainable weights, state-dict
  buffers, and EMA tensors over the parity updates on synthetic or sliced data. It is not a full training run on the
  authors' datasets, and it does not prove that published release checkpoints can be reproduced from scratch.
- For ACE / `fme` models, the module architectures carry no persistent tensor buffers, so `compared_buffers: 0` in
  `parity.json` is expected; the comparator still checks the full module state dict (every trainable weight plus
  non-tensor metadata keys) and compares `ema.ema_params` and `ema.num_updates` bit for bit (`compared_ema_tensors`;
  for 2024 `fme`, where `EMATracker.get_state()` excludes weights from `ckpt.tar`, the EMA shadow weights are read from
  the sibling `ema_ckpt.tar` only when its recorded `num_batches_seen` matches the parity update count).
- For `spherical-dyffusion`, the authors' published tree at `a10b3e7f` cannot compose as-is because of two upstream
  Hydra config errors. Both arms also install the `apex.normalization.FusedLayerNorm -> torch.nn.LayerNorm` shim on
  `ImportError` (because `apex` is absent in the native/container venv) and set `datamodule.num_workers >= 1` (`1` in
  parity, required by upstream `persistent_workers: True`). The verdict compares our trainer against the authors'
  trainer on the same patched config and shims, not against an unmodified runnable authors' setup.
- For `hiro-acev2`, parity sets `train_loader.time_buffer=0` in both arms so five single updates draw the same samples.
  Real training keeps `train_loader.time_buffer=1`.
- For `ace2-era5`, the AIMIP Phase 1 weights are not published; the registry model is the earlier ACE2-ERA5 checkpoint.
  The row checks the training recipe, not reproduction of those weights.
- `within-noise` (`archesclimate-ssp`, `cbottle-3d`) means a CUDA op (`avg_pool3d_backward_cuda`, `_bincount_cuda`) has
  no deterministic implementation, so both arms ran with `warn_only=True` and two repeats each. On Levante A100, cross-arm
  loss and weight differences were `0` and all buffers (plus all 560 EMA tensors on `archesclimate-ssp`) matched bit for bit.
- `failed` (`ace2-shield`, `ace2-som`): the two arms differ in **both** PyTorch version (authors' 2024 `fme` requires
  PyTorch `2.4.1+cu121`, whereas `aimip` uses PyTorch `2.14.0+cu130`) **and** `fme` version (2024 `fme` vs `2026.5.1`),
  and no run separates the two effects. Cross-version differences never receive `within-noise` (which is reserved for a
  measured non-deterministic op with repeat spread on the same runtime). Under `warn_only=True` (`cumsum_cuda_kernel`,
  same-arm repeat spread `0`), with `--subset-samples 1` fixing batch order, `fme 2026.5.1`'s non-tensor
  `0.label_encoding: None` metadata key recorded, and all 103 EMA tensors compared against the authors' `ema_ckpt.tar`,
  remaining relative differences are `4.353e-7` / `8.136e-7` in loss and `2.341e-6` / `3.772e-6` in weights.
- `no-public-recipe` (`ace2-eamv3`, `samudrace-cm4`, `samudrace-e3smv3`, `dlesym-v1.0`) and `refused` (`dlesym-v1.1`)
  mean the authors' trainer packages exist, but no training recipe matching the released checkpoint was published, so no
  parity comparison was possible. The table above notes the recipe `aimip train` applies in each case.
- `samudrace2-cm4` is `refused` for another reason: `aimip train` does not support its `fme` version (2026.12.0) yet.
- `lora` is an `aimip` extension with no authors' equivalent; `aimip train parity <model> --lora RANK[:ALPHA]` runs two
  deterministic LoRA runs from the same seed and synthetic data and checks bit-identical losses, batch times, adapter
  weights, buffers, EMA state, and verifies that all frozen base weights stay bit-identical to initialization.
