# Sprint day: training emulators with aimip-claima

**Goal of the day:** everybody trains an emulator on a GPU cluster with `aimip train`, sees what fine-tuning
changes, and tells us what breaks. Pick any track; do as much as you like.

| | what | time | how |
|---|---|---|---|
| **0** | **Install and test.** Install aimip-claima, run the training smoke test (two short segments, the second continues from the checkpoint of the first, export, inference). | 20 min plus queue | [`SPRINT-GUIDE.md`](SPRINT-GUIDE.md) step 1 |
| **1** | **Fine-tune ACE2-ERA5 on three years of ERA5.** Take one of the three packs (1990–92, 2000–02, 2010–12), train on two years, validate on the third, run the original and your model for that year and compare with ERA5. | 1–1.5 h | [`SPRINT-GUIDE.md`](SPRINT-GUIDE.md) steps 2–4 (short version: [`FINE-TUNING.md`](FINE-TUNING.md)) |
| **2** | **Change the training.** More epochs, another learning rate, other years, another pack; stop a training and continue it later; compare with the others. | open | [`SPRINT-GUIDE.md`](SPRINT-GUIDE.md) → *Stop and continue*, [`docs/training.md`](../../docs/training.md) |
| **3** | **Your own model or data.** Fine-tune another trainable model (ACE family, SamudrACE, ArchesWeather, MD-1.5, Samudra), or ACE2 on your own data (other years, other reanalysis, a model run). For the ACE models aimip brings the code, weights and recipe and you bring data in the model's format; the other models have their own data layout (Samudra-OM4 also needs a native installation). | open | [`CUSTOM-DATA.md`](CUSTOM-DATA.md) |

**Needs:** a Levante account with GPU hours (or another Slurm cluster with an NVIDIA GPU, see
[`docs/installation.md`](../../docs/installation.md)), about 60 GB in your scratch. Data for track 1 is ready on Levante
(`/work/ab0995/a270308/sprint-era5/`) and as download links for other machines ([`DATA-LINKS.md`](DATA-LINKS.md)).

**Please report** (a few lines or one slide each): what you ran, the settings, how long it took (queue, training,
inference), the comparison table from `compare.py`, and **everything that went wrong or was unclear**, with
the command and the error. Bugs are the most useful result of the day.

**Measured on Levante (A100 80 GB):** installation 2 min (ready image) plus 4–6 min model download, one epoch on two years of ERA5
31 min with validation, export 2 min, one-year inference 4 min, comparison 20 s.
