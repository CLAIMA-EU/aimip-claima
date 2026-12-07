# Results — one H100 64 GB (MareNostrum 5) vs one A100 80 GB (Levante), December 2026

Ratio = A100 time / H100 time (> 1: H100 faster). For each model the same software ran on both GPUs (aimip 1.4.0.dev0,
torch 2.14.0+cu130; fme 2026.5.1 for the seven fme long runs, the fme 2026.10.0 overlay for the two smoke runs,
own runtimes for ArchesWeather/Gen and Samudra-OM4), with the same recipe, data and number of updates.
One run per GPU type on shared nodes; all on a single GPU.

## Long training runs

| Model | Updates | Job time s (A100 / H100) | Job ratio | Training-loop ratio | Peak MiB (A100 / H100) |
|---|---|---|---|---|---|
| ACE2-ERA5 | 3196 | 4843 / 3190 | 1.52× | 1.44× (epochs) | 34 437 / 34 129 |
| ACE2S-SHiELD+ | 1200 | 4769 / 3204 | 1.49× | 1.41× (epochs) | 66 295 / 62 523 |
| SamudrACE-CM4 | 450 | 4867 / 3537 | 1.38× | 1.33× (epochs) | 29 385 / 29 913 |
| ACE2-SHiELD | 3196 | 4792 / 3152 | 1.52× | 1.47× (mean epoch) | 47 353 / 46 775 |
| ACE2-SOM | 3196 | 4945 / 3329 | 1.49× | 1.43× (mean epoch) | 47 465 / 46 643 |
| ACE2-EAMv3 | 3196 | 4689 / 3198 | 1.47× | 1.46× (mean epoch) | 45 241 / 44 585 |
| ArchesWeather | 7000 attempted, 6994 applied | 3491 / 2516 | 1.39× | 1.29× (1000-step bars incl. validation) | 26 079 / 26 537 |
| hiro-ace | 1680 | 4949 / 3302 | 1.50× | 1.41× (epochs) | 67 675 / 63 667 |
| Samudra-OM4 | 2000 | 4206 / 2773 | 1.52× | 1.59× (epochs 2–5) | 42 197 / 43 307 |
| ArchesWeatherGen | 4000 attempted, 3994 applied | 3365 / 2353 | 1.43× | 1.27× (update bars) | 19 017 / 19 037 |

Final losses agree between the two GPUs within 0.06 % (seven runs within 0.01 %; hiro-ace 0.06 %, final train
0.408713 / 0.408478; ACE2S-SHiELD+ final train and validation about 0.03 %, its 24 logged step losses within 0.42 %;
ArchesWeatherGen: stochastic loss, final CRPS within 0.9 %).
ACE2S-SHiELD+ draws its forward horizon from 1/2/4/12/20 steps (see its train-config.yaml).
Epoch times include validation where the trainer logs it that way. Time outside the training loop (start-up,
checkpoint writes) was not broken down.

## Smoke configuration only (full recipe ran out of memory on the one tested 80 GB A100)

Step median = median of the eight within-segment log intervals.

| Model | Updates | Step median s (A100 / H100) | Ratio | Peak MiB (A100 / H100) |
|---|---|---|---|---|
| SamudrACE-E3SMv3 | 10 | 5.343 / 4.122 | 1.30× | 47 943 / 47 433 |
| HiRO-ACEv2 | 10 | 1.064 / 0.661 | information only | 60 447 / 59 353 |

HiRO-ACEv2: one of ten step losses differed by 2.16 % between the GPUs (limit 1 %), and the A100 step times fell
into two groups, so no speed ratio is given. The smoke configuration does run on the 64 GB H100.
