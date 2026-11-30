"""Training backend interface. Importing a backend on the login node must be torch-free.

SUPPORTED maps model names to dicts with init_modes (list of "checkpoint"/"scratch"),
lora (bool), venv (installed environment name), and trainer_pin (upstream revision).
plan_extra(spec, init_mode, opts) returns strict JSON saved as plan["backend_extra"].
spec is the resolved ModelSpec. opts contains the validated plan fields including
run_dir, init, data, schedule, resources, registry_inputs and smoke.

write_synthetic(plan, out_dir) writes both splits below out_dir (run/smoke-data)
and returns a JSON summary. trainer_argv(plan, segment) returns (argv, env_overrides)
for a rank. segment is the 1-based segment sequence number. The rank honours TERM,
resumes its optimizer from train/training_checkpoints/ckpt.tar, and commits by rename.
The checkpoint includes integer epoch, num_batches_seen, current_epoch_num_batches_seen
and optimization alongside the native weights. Record actual per-update loss in
train/out.log as "Step N: loss=VALUE" (N starts at one). On first initialization write
train-state/smoke-initial.json with trainable (name to tensor SHA-256) and
base_parameters_checked (number compared to the supplied pretrained weights).

fingerprint(ckpt_path) returns the matching name-to-SHA-256 mapping for trained weights.
smoke_forecast(plan, ckpt_path, steps) uses the trained checkpoint and synchronous I/O;
return ok, steps, all_finite, variables_checked and executed_checkpoint_sha256.
The coordinator verifies the digest and bounds S4. All accelerator imports stay inside
job hooks. Backend names are selected only from the installed allow-list in train_plan.
"""
