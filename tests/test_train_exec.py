"""Offline tests for `aimip.train_exec`: `exec-train` segment state machine, multi-rank launch,
failure/recovery tests (SIGKILL mid-save reconciliation, zero-progress STOP, SIGTERM forwarding,
missing data, wrong GPU count, concurrent lock), `export_checkpoint`, `compare_weights`, and
`smoke_verify`. Uses a fake stdlib trainer via `trainer_command` monkeypatch; no GPU and no
torch imported at module import time.
"""

from __future__ import annotations

import fcntl
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

import aimip.train_exec as train_exec
from aimip.errors import ConfigError, ExecutionError, ValidationError

_ORIG_VISIBLE_GPUS = train_exec._visible_gpus
_ORIG_GPU_MEM_USED_MIB = train_exec._gpu_mem_used_mib
_ORIG_SUBPROCESS_POPEN = subprocess.Popen
_SAVED_EMU_PYTHON = os.environ.get("AIMIP_EMU_PYTHON")
from aimip.train_plan import (
    SMOKE_DEFAULTS,
    _data_spec,
    build_train_plan,
    plan_digest,
    write_train_run,
)
from aimip.train_site import init_train_site

from conftest import sha256_path, write_fake_fme_checkpoint

FAKE_TRAINER_SOURCE = r'''
import json
import os
import pathlib
import signal
import sys
import time
import yaml

cfg_path = sys.argv[1]
cfg = yaml.safe_load(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
exp_dir = pathlib.Path(cfg["experiment_dir"])
ckpt_dir = exp_dir / "training_checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)

rank = int(os.environ.get("RANK", "0"))
mode = os.environ.get("FAKE_TRAINER_MODE", "ok")

# Record environment seen by each rank (proves distinct RANK/LOCAL_RANK, shared MASTER_PORT, no FME_USE_SRUN).
env_record = {
    "RANK": os.environ.get("RANK"),
    "LOCAL_RANK": os.environ.get("LOCAL_RANK"),
    "WORLD_SIZE": os.environ.get("WORLD_SIZE"),
    "MASTER_ADDR": os.environ.get("MASTER_ADDR"),
    "MASTER_PORT": os.environ.get("MASTER_PORT"),
    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "ROCR_VISIBLE_DEVICES": os.environ.get("ROCR_VISIBLE_DEVICES"),
    "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
    "MIOPEN_USER_DB_PATH": os.environ.get("MIOPEN_USER_DB_PATH"),
    "MIOPEN_CUSTOM_CACHE_DIR": os.environ.get("MIOPEN_CUSTOM_CACHE_DIR"),
    "FME_USE_SRUN": os.environ.get("FME_USE_SRUN"),
}
(exp_dir / f"rank_{rank}_env.json").write_text(json.dumps(env_record), encoding="utf-8")

ckpt_path = ckpt_dir / "ckpt.tar"
best_path = ckpt_dir / "best_ckpt.tar"
out_log = exp_dir / "out.log"


def atomic_write_json(path: pathlib.Path, payload: dict) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


if ckpt_path.is_file():
    state = json.loads(ckpt_path.read_text(encoding="utf-8"))
    start_epoch = int(state.get("epoch", 0))
    start_batches = int(state.get("num_batches_seen", 0))
else:
    start_epoch = 0
    start_batches = 0

if mode == "fail_no_progress":
    sys.exit(2)

if mode == "fail_rank1":
    if rank == 1:
        time.sleep(0.2)
        sys.exit(3)
    got_term = {"flag": False}

    def _on_term(_signum, _frame):
        got_term["flag"] = True
        (exp_dir / f"rank_{rank}_terminated.txt").write_text("terminated\n", encoding="utf-8")
        sys.exit(143)

    signal.signal(signal.SIGTERM, _on_term)
    for _ in range(150):
        time.sleep(0.1)
    sys.exit(0)

if mode == "sigterm_save":
    def _on_term_save(_signum, _frame):
        if rank == 0:
            atomic_write_json(
                ckpt_path,
                {
                    "epoch": start_epoch,
                    "num_batches_seen": start_batches + 3,
                    "current_epoch_num_batches_seen": 3,
                    "optimization": {"optimizer_state_dict": {}},
                },
            )
            with open(out_log, "a", encoding="utf-8") as fh:
                fh.write(f"Step {start_batches + 3}: {{'batch_loss': 0.42, 'lr': 1e-05}}\n")
        # Matches fme/core/generics/trainer.py:202 (`sys.exit(1)` after saving restart ckpt)
        sys.exit(1)

    signal.signal(signal.SIGTERM, _on_term_save)
    # Give parent `_launch_ranks` time to install its SIGTERM handler after Popen before signalling ready.
    time.sleep(0.25)
    (exp_dir / "sigterm_ready").write_text("ready\n", encoding="utf-8")
    for _ in range(150):
        time.sleep(0.1)
    sys.exit(0)

# Normal ("ok") or "nan_loss" mode: advance segment_epochs capped at max_epochs.
tl = cfg["train_loader"]
bs = int(tl["batch_size"])
swr = tl.get("sample_with_replacement")
bpe = int(swr // bs) if swr else 5
seg_epochs = int(cfg.get("segment_epochs") or cfg["max_epochs"])
max_epochs = int(cfg["max_epochs"])
end_epoch = min(start_epoch + seg_epochs, max_epochs)
added_epochs = max(0, end_epoch - start_epoch)
added_batches = added_epochs * bpe
end_batches = start_batches + added_batches

if rank == 0:
    with open(out_log, "a", encoding="utf-8") as fh:
        for step in range(start_batches + 1, end_batches + 1):
            loss_val = "nan" if (mode == "nan_loss" and step == end_batches) else f"{0.5 - 0.01 * step:.4f}"
            fh.write(f"Step {step}: {{'batch_loss': {loss_val}, 'lr': 1e-05}}\n")
    payload = {
        "epoch": end_epoch,
        "num_batches_seen": end_batches,
        "current_epoch_num_batches_seen": 0,
        "resumed_from_batches": start_batches,
        "optimization": {"optimizer_state_dict": {}},
    }
    atomic_write_json(ckpt_path, payload)
    atomic_write_json(best_path, payload)
'''


@pytest.fixture
def exec_env(
    playground_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Offline training execution fixture with fake stdlib trainer and JSON checkpoint loader."""
    import aimip.lora as lora_mod

    monkeypatch.delenv("AIMIP_TRAIN_SITE_CONFIG", raising=False)
    for key in (
        "SLURM_JOB_ID",
        "SLURM_ARRAY_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "AIMIP_HOST_SLURM_JOB_ID",
        "AIMIP_HOST_SLURM_ARRAY_JOB_ID",
        "AIMIP_HOST_SLURM_ARRAY_TASK_ID",
        "SLURM_JOB_END_TIME",
        "AIMIP_HOST_SLURM_JOB_END_TIME",
        "CUDA_VISIBLE_DEVICES",
        "AIMIP_HOST_CUDA_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "MIOPEN_USER_DB_PATH",
        "MIOPEN_CUSTOM_CACHE_DIR",
        "FAKE_TRAINER_MODE",
    ):
        monkeypatch.delenv(key, raising=False)

    pg_dir: pathlib.Path = playground_env["playground_dir"]
    site_path, site_doc = init_train_site(
        preset="levante",
        out_path=str(pg_dir / "train-site.json"),
        account="proj_gpu",
        overwrite=True,
    )
    monkeypatch.setenv("AIMIP_TRAIN_SITE_CONFIG", site_path)

    fake_trainer = tmp_path / "fake_trainer.py"
    fake_trainer.write_text(FAKE_TRAINER_SOURCE, encoding="utf-8")

    monkeypatch.setattr(
        train_exec,
        "trainer_command",
        lambda plan, cfg_path: [sys.executable, "-B", str(fake_trainer), cfg_path],
    )
    monkeypatch.setattr(
        train_exec,
        "_torch_load",
        lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf-8")),
    )
    monkeypatch.setattr(
        train_exec,
        "_visible_gpus",
        lambda: [
            "GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-fake-0)",
            "GPU 1: NVIDIA A100-SXM4-80GB (UUID: GPU-fake-1)",
        ],
    )
    monkeypatch.setattr(train_exec, "_gpu_mem_used_mib", lambda: [10240])
    monkeypatch.setattr(
        lora_mod,
        "inspect_lora",
        lambda p: SimpleNamespace(
            lora_rank=0,
            effective_lora_alpha=None,
            spectral_lora_rank=0,
            has_lora_tensors=False,
        ),
    )

    def _fake_synth(plan: dict[str, Any]) -> dict[str, Any]:
        for which in ("train", "valid"):
            out_dir = pathlib.Path(plan["data"][which]["path"])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "data.nc").write_bytes(b"fake-synthetic-nc")
        return {"names": 2, "grid": [4, 8], "levels": 2, "train_steps": 24, "valid_steps": 12}

    monkeypatch.setattr(train_exec, "generate_synthetic_data", _fake_synth)
    monkeypatch.setattr(
        train_exec,
        "compare_weights",
        lambda baseline_p, new_p: {
            "tensors_compared": 10,
            "tensors_changed": 6,
            "base_parameters_checked": 10,
        },
    )
    monkeypatch.setattr(
        train_exec,
        "run_smoke_inference",
        lambda plan, exp_path, exp_sha: {
            "ok": True,
            "steps": 8,
            "rc": 0,
            "start": "1979-01-01T00:00:00",
            "executed_checkpoint_sha256": exp_sha,
            "executed_matches_export": True,
            "variables_checked": 2,
            "non_finite_variables": [],
            "all_finite": True,
        },
    )
    monkeypatch.setattr(
        train_exec,
        "_run_bounded_smoke_finalize",
        lambda plan, _deadline=None: train_exec.smoke_finalize(plan),
    )

    train_data = pg_dir / "train_data" / "train"
    valid_data = pg_dir / "train_data" / "valid"
    train_data.mkdir(parents=True)
    valid_data.mkdir(parents=True)
    (train_data / "shard_01.nc").write_bytes(b"shard-01-bytes")
    (train_data / "shard_02.nc").write_bytes(b"shard-02-bytes")
    (valid_data / "val_01.nc").write_bytes(b"val-01-bytes")

    return {
        **playground_env,
        "site_path": site_path,
        "site": site_doc,
        "fake_trainer": fake_trainer,
        "train_data": train_data,
        "valid_data": valid_data,
    }


def _prepare_smoke(exec_env: dict[str, Any], name: str, *, gpus: int = 1) -> pathlib.Path:
    run_dir = exec_env["runs_dir"] / name
    sd = SMOKE_DEFAULTS
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(run_dir),
        site=exec_env["site"],
        site_path=exec_env["site_path"],
        init_mode="checkpoint",
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=gpus,
        batches_per_epoch=sd["batches_per_epoch"],
        n_forward_steps=sd["n_forward_steps"],
        lr=sd["lr"],
        seed=sd["seed"],
        gpus=gpus,
        nodes=1,
        time=sd["time"],
        checkpoint_every_n_batches=sd["batches_per_epoch"],
        log_train_every_n_batches=1,
        num_data_workers=0,
        smoke=True,
    )
    write_train_run(plan)
    return run_dir


# ----------------------------------------------------------------------------- happy-path 2-segment smoke + spare task


def test_exec_train_two_segment_smoke_resume_complete_spare_skip_and_verify(
    exec_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _prepare_smoke(exec_env, "smoke_happy_2seg")
    base_sha_before = sha256_path(exec_env["era5_ckpt"])

    # Segment 1 (batches 0 -> 5, epoch 0 -> 1)
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9001")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(str(run_dir)) == 0

    st1 = train_exec.train_status(str(run_dir))
    assert st1["state"] == "between segments"
    assert st1["progress"]["epoch"] == 1
    assert st1["progress"]["num_batches_seen"] == 5
    assert (run_dir / "smoke-data" / "train" / "data.nc").is_file()

    # Segment 2 (resumes at batch 5 -> 10, epoch 1 -> 2, triggers COMPLETE + smoke_finalize)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert train_exec.exec_train(str(run_dir)) == 0

    ckpt_final = json.loads(
        (run_dir / "train" / "training_checkpoints" / "ckpt.tar").read_text(encoding="utf-8")
    )
    assert ckpt_final["resumed_from_batches"] == 5
    assert ckpt_final["num_batches_seen"] == 10
    assert (run_dir / "train-state" / "COMPLETE").is_file()
    assert (run_dir / "train-state" / "smoke-s4.json").is_file()

    st2 = train_exec.train_status(str(run_dir))
    assert st2["state"] == "complete"
    assert len(st2["exports"]) == 1

    # Segment 3 (spare array task): skips cleanly without invoking trainer
    called = {"n": 0}
    monkeypatch.setattr(
        train_exec,
        "trainer_command",
        lambda plan, cfg: (called.__setitem__("n", called["n"] + 1) or [sys.executable]),
    )
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    assert train_exec.exec_train(str(run_dir)) == 0
    assert called["n"] == 0
    rec3 = json.loads((run_dir / "train-state" / "segments" / "9001_3.json").read_text(encoding="utf-8"))
    assert rec3["status"] == "skipped"

    # smoke_verify passes all stages and leaks no user/host/job-id/path
    report = train_exec.smoke_verify(str(run_dir))
    assert report["passed"] is True
    assert report["stages"]["S2_first_segment"]["result"] == "passed"
    assert report["stages"]["S3_resume"]["result"] == "passed"
    assert report["stages"]["S4_export_and_inference"]["result"] == "passed"
    assert report["data"] == "self-generated synthetic"
    raw_report = (run_dir / "smoke-report.json").read_text(encoding="utf-8")
    assert str(run_dir) not in raw_report
    assert "9001" not in raw_report
    host = socket.gethostname()
    if host and host not in ("levante", "jupiter", "mn5", "lumi"):
        assert host not in raw_report

    # Published base checkpoint remained read-only / byte-identical
    assert sha256_path(exec_env["era5_ckpt"]) == base_sha_before


# ----------------------------------------------------------------------------- multi-rank single-node launch


def test_exec_train_multi_rank_sets_distinct_ranks_and_stops_siblings_on_failure(
    exec_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = _prepare_smoke(exec_env, "smoke_2gpu_ok", gpus=2)
    monkeypatch.setenv("AIMIP_HOST_CUDA_VISIBLE_DEVICES", "0;1")
    monkeypatch.setenv("AIMIP_HOST_SLURM_ARRAY_JOB_ID", "9100")
    monkeypatch.setenv("AIMIP_HOST_SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(str(run_dir)) == 0

    e0 = json.loads((run_dir / "train" / "rank_0_env.json").read_text(encoding="utf-8"))
    e1 = json.loads((run_dir / "train" / "rank_1_env.json").read_text(encoding="utf-8"))
    assert e0["RANK"] == "0" and e0["LOCAL_RANK"] == "0"
    assert e1["RANK"] == "1" and e1["LOCAL_RANK"] == "1"
    assert e0["WORLD_SIZE"] == "2" and e1["WORLD_SIZE"] == "2"
    assert e0["MASTER_ADDR"] == "127.0.0.1" and e1["MASTER_ADDR"] == "127.0.0.1"
    assert e0["MASTER_PORT"] == e1["MASTER_PORT"] and int(e0["MASTER_PORT"]) > 0
    assert e0["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert e0["FME_USE_SRUN"] is None and e1["FME_USE_SRUN"] is None
    assert (run_dir / "train-state" / "rank1-9100_1.log").is_file()

    # Now test 1 rank failing -> coordinator terminates sibling rank 0 and writes STOP (no progress)
    fail_dir = _prepare_smoke(exec_env, "smoke_2gpu_rank1_fail", gpus=2)
    monkeypatch.setenv("FAKE_TRAINER_MODE", "fail_rank1")
    monkeypatch.setenv("AIMIP_HOST_SLURM_ARRAY_JOB_ID", "9101")
    monkeypatch.setenv("AIMIP_HOST_SLURM_ARRAY_TASK_ID", "1")
    rc = train_exec.exec_train(str(fail_dir))
    assert rc == 3
    rec = json.loads((fail_dir / "train-state" / "segments" / "9101_1.json").read_text(encoding="utf-8"))
    assert rec["status"] == "failed"
    assert rec["failed_rank"] == 1
    assert (fail_dir / "train" / "rank_0_terminated.txt").is_file()
    assert (fail_dir / "train-state" / "STOP").is_file()


# ----------------------------------------------------------------------------- failure tests: SIGKILL reconciliation, STOP, SIGTERM


def test_interrupted_segment_reconciliation_ignores_tmp_and_resumes_then_zero_progress_stops(
    exec_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure test: coordinator killed mid-save after committed batch 4;
    next segment reconciles record, ignores stale .tmp, resumes at 4; a later zero-progress failure writes STOP."""
    run_dir = _prepare_smoke(exec_env, "smoke_sigkill_recover")
    seg_dir = run_dir / "train-state" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    cdir = run_dir / "train" / "training_checkpoints"
    cdir.mkdir(parents=True, exist_ok=True)

    # Simulate committed checkpoint at batch 4 (with optimizer state) + partial unreplaced .tmp from killed save
    (cdir / "ckpt.tar").write_text(
        json.dumps(
            {
                "epoch": 0,
                "num_batches_seen": 4,
                "current_epoch_num_batches_seen": 4,
                "optimization": {"optimizer_state_dict": {}},
            }
        ),
        encoding="utf-8",
    )
    (cdir / ".deadbeef-partial.tmp").write_bytes(b"corrupt-partial-write")

    # Simulate segment 1 left stuck in "running" because coordinator received SIGKILL
    (seg_dir / "9200_1.json").write_text(
        json.dumps(
            {
                "job_id": "9200",
                "task_id": "1",
                "seq": 1,
                "status": "running",
                "started_utc": "2026-11-26T10:00:00Z",
                "start_progress": None,
                "ranks": 1,
                "gpus": ["GPU 0: NVIDIA A100-SXM4-80GB"],
            }
        ),
        encoding="utf-8",
    )

    # Segment 2 must reconcile 9200_1 as "interrupted" with committed progress=4 (NOT write STOP) and resume!
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9200")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert train_exec.exec_train(str(run_dir)) == 0
    assert not (run_dir / "train-state" / "STOP").exists()

    rec1 = json.loads((seg_dir / "9200_1.json").read_text(encoding="utf-8"))
    assert rec1["status"] == "interrupted"
    assert rec1["end_progress"]["num_batches_seen"] == 4

    rec2 = json.loads((seg_dir / "9200_2.json").read_text(encoding="utf-8"))
    assert rec2["status"] == "ok"
    assert rec2["start_progress"]["num_batches_seen"] == 4
    assert rec2["end_progress"]["num_batches_seen"] == 9  # 4 + 1 segment_epoch (5 batches)

    # Now simulate a zero-progress kill: segment 3 left "running" at batches=9 with no new commit
    (seg_dir / "9200_3.json").write_text(
        json.dumps(
            {
                "job_id": "9200",
                "task_id": "3",
                "seq": 3,
                "status": "running",
                "started_utc": "2026-11-26T10:05:00Z",
                "start_progress": {"epoch": 1, "num_batches_seen": 9, "current_epoch_num_batches_seen": 0},
                "ranks": 1,
                "gpus": ["GPU 0: NVIDIA A100-SXM4-80GB"],
            }
        ),
        encoding="utf-8",
    )
    # Segment 4 sees reconciled 9200_3 made zero progress (9 -> 9), writes STOP, and refuses to waste the array!
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "4")
    assert train_exec.exec_train(str(run_dir)) == 1
    assert (run_dir / "train-state" / "STOP").is_file()
    assert train_exec.train_status(str(run_dir))["state"] == "stopped"

    # Segment 5 sees STOP and skips immediately with rc=0
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "5")
    assert train_exec.exec_train(str(run_dir)) == 0
    rec5 = json.loads((seg_dir / "9200_5.json").read_text(encoding="utf-8"))
    assert rec5["status"] == "skipped"
    assert "STOP" in rec5["reason"]


def test_exec_train_forwards_sigterm_saves_progress_and_continues(
    exec_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SIGTERM grace test: forwarding SIGTERM lets the trainer commit progress -> 'interrupted' without STOP."""
    run_dir = _prepare_smoke(exec_env, "smoke_sigterm")
    monkeypatch.setenv("FAKE_TRAINER_MODE", "sigterm_save")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9300")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")

    ready_file = run_dir / "train" / "sigterm_ready"

    def _send_sigterm() -> None:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if ready_file.is_file():
                os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(0.05)

    t = threading.Thread(target=_send_sigterm, daemon=True)
    t.start()
    rc = train_exec.exec_train(str(run_dir))
    t.join(timeout=5.0)

    assert rc == 0
    rec = json.loads((run_dir / "train-state" / "segments" / "9300_1.json").read_text(encoding="utf-8"))
    assert rec["status"] == "interrupted"
    assert rec["terminated_by_signal"] is True
    assert rec["end_progress"]["num_batches_seen"] == 3
    assert not (run_dir / "train-state" / "STOP").exists()


# ----------------------------------------------------------------------------- failure tests: missing data, GPU count, lock


def test_exec_train_aborts_before_launch_when_data_missing_or_gpu_count_wrong_or_locked(
    exec_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure tests: missing data shard, insufficient visible GPUs, and concurrent flock."""
    td = _data_spec(str(exec_env["train_data"]), "*.nc", "netcdf4", None, None, label="data", hash_content=False)
    vd = _data_spec(str(exec_env["valid_data"]), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False)
    run_dir = exec_env["runs_dir"] / "user_data_missing_test"
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(run_dir),
        site=exec_env["site"],
        site_path=exec_env["site_path"],
        data=td,
        valid=vd,
        epochs=1,
        lr=1e-5,
    )
    write_train_run(plan)

    launched = {"n": 0}
    monkeypatch.setattr(
        train_exec,
        "trainer_command",
        lambda p, c: (launched.__setitem__("n", launched["n"] + 1) or [sys.executable]),
    )

    # 1. Remove a staged shard after preparation -> ValidationError before trainer runs
    shard2 = exec_env["train_data"] / "shard_02.nc"
    saved = shard2.read_bytes()
    shard2.unlink()
    with pytest.raises(ValidationError, match="changed after preparation"):
        train_exec.exec_train(str(run_dir))
    assert launched["n"] == 0
    assert not (run_dir / "train").exists()
    shard2.write_bytes(saved)

    # 2. Fewer visible GPUs than plan requires -> skips with rc=1, trainer never starts
    gpu2_dir = _prepare_smoke(exec_env, "gpu_mismatch_dir", gpus=2)
    monkeypatch.setattr(
        train_exec,
        "_visible_gpus",
        lambda: ["GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-only-one)"],
    )
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9400")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(str(gpu2_dir)) == 1
    assert launched["n"] == 0
    rec = json.loads((gpu2_dir / "train-state" / "segments" / "9400_1.json").read_text(encoding="utf-8"))
    assert rec["status"] == "skipped"
    assert "sees 1 GPU" in rec["reason"]

    # 3. Concurrent flock held -> raises ExecutionError immediately
    lock_dir = run_dir / "train-state"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = lock_dir / ".lock"
    with open(lock_file, "a") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(ExecutionError, match="holds"):
                train_exec.exec_train(str(run_dir))
        finally:
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)


# ----------------------------------------------------------------------------- smoke_verify negative cases & real compare_weights


def test_smoke_verify_fails_on_nan_loss_and_non_smoke_dir(
    exec_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = _prepare_smoke(exec_env, "smoke_nan_loss")
    monkeypatch.setenv("FAKE_TRAINER_MODE", "nan_loss")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9500")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(str(run_dir)) == 0
    capsys.readouterr()
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    # Finishing segment runs smoke_verify; NaN loss causes verification to fail (rc=1, STOP written, one reason line).
    assert train_exec.exec_train(str(run_dir)) == 1
    out_lines = [ln for ln in capsys.readouterr().out.splitlines() if "Smoke verification failed" in ln]
    assert len(out_lines) == 1
    assert "aimip exec-train: segment 9500_2: Smoke verification failed (" in out_lines[0]
    assert "S2_first_segment: failed" in out_lines[0]
    assert (run_dir / "train-state" / "STOP").is_file()
    stop_doc = json.loads((run_dir / "train-state" / "STOP").read_text(encoding="utf-8"))
    assert "S2_first_segment: failed" in stop_doc["reason"]
    assert not (run_dir / "train-state" / "COMPLETE").exists()

    rep = train_exec.smoke_verify(str(run_dir))
    assert rep["passed"] is False
    assert rep["stages"]["S2_first_segment"]["result"] == "failed"
    assert rep["stages"]["S2_first_segment"]["all_losses_finite"] is False

    # Non-smoke directory raises ConfigError
    td = _data_spec(str(exec_env["train_data"]), "*.nc", "netcdf4", None, None, label="data", hash_content=False)
    vd = _data_spec(str(exec_env["valid_data"]), "*.nc", "netcdf4", None, None, label="valid-data", hash_content=False)
    normal_dir = exec_env["runs_dir"] / "not_a_smoke"
    write_train_run(
        build_train_plan(
            model="ace2-era5",
            run_dir=str(normal_dir),
            site=exec_env["site"],
            site_path=exec_env["site_path"],
            data=td,
            valid=vd,
            epochs=1,
            lr=1e-5,
            smoke=False,
        )
    )
    with pytest.raises(ConfigError, match="not a smoke-test"):
        train_exec.smoke_verify(str(normal_dir))


def test_compare_weights_uses_fingerprint_receipt_and_detects_changed_tensors(
    tmp_path: pathlib.Path,
) -> None:
    """Failure test: real `compare_weights` compares a step-0 trainable-parameter fingerprint
    receipt against the exported checkpoint, reporting exact changed count and `base_parameters_checked`."""
    torch = pytest.importorskip("torch")
    from aimip.lora import _find_all_module_state_dicts

    base = write_fake_fme_checkpoint(tmp_path / "base.tar", lora_rank=0, lora_alpha=None)
    base_sha = sha256_path(base)
    base_ck = torch.load(str(base), map_location="cpu", weights_only=False)
    modules = _find_all_module_state_dicts(base_ck["stepper"])
    trainable = {
        f"{idx}.{name}": train_exec._tensor_digest(val)
        for idx, (_, sd) in enumerate(modules)
        for name, val in sd.items()
    }
    receipt_path = tmp_path / "smoke-initial.json"
    receipt_path.write_text(
        json.dumps({"trainable": trainable, "base_parameters_checked": len(trainable)}),
        encoding="utf-8",
    )

    # 1. Identical copy -> 0 changed
    same = tmp_path / "same.tar"
    same.write_bytes(base.read_bytes())
    res_same = train_exec.compare_weights(str(receipt_path), str(same))
    assert res_same == {
        "tensors_compared": 3,
        "tensors_changed": 0,
        "base_parameters_checked": 3,
    }

    # 2. Small fine-tune nudge (+1e-4) -> 1 tensor changed, base_parameters_checked preserved
    ck = torch.load(str(base), map_location="cpu", weights_only=False)
    ck["stepper"]["step"]["module"]["module.decoder.weight"] = (
        ck["stepper"]["step"]["module"]["module.decoder.weight"] + 1e-4
    )
    ft = tmp_path / "finetuned.tar"
    torch.save(ck, str(ft))
    res_ft = train_exec.compare_weights(str(receipt_path), str(ft))
    assert res_ft == {
        "tensors_compared": 3,
        "tensors_changed": 1,
        "base_parameters_checked": 3,
    }

    # 3. Missing fingerprint receipt raises ExecutionError
    with pytest.raises(ExecutionError, match="initial trainable"):
        train_exec.compare_weights(str(tmp_path / "missing.json"), str(ft))

    # Base checkpoint never modified
    assert sha256_path(base) == base_sha


# ----------------------------------------------------------------------------- LUMI/ROCm device selection & LoRA smoke


def test_gpu_env_rocm_and_cuda_device_selection_and_visible_rocm_gpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fake env-var tests for ROCm/CUDA device masking and `_visible_rocm_gpus` error handling."""
    # 1. ROCm: identical HIP/CUDA aliases matching ROCR_VISIBLE_DEVICES are dropped to prevent double-masking
    env_single = train_exec.gpu_env(
        {"ROCR_VISIBLE_DEVICES": "5", "HIP_VISIBLE_DEVICES": "5", "CUDA_VISIBLE_DEVICES": "5"},
        rocm=True,
    )
    assert env_single["ROCR_VISIBLE_DEVICES"] == "5"
    assert "HIP_VISIBLE_DEVICES" not in env_single
    assert "CUDA_VISIBLE_DEVICES" not in env_single

    # 8-GCD full node mask
    eight = "0,1,2,3,4,5,6,7"
    env_eight = train_exec.gpu_env(
        {"ROCR_VISIBLE_DEVICES": eight, "HIP_VISIBLE_DEVICES": eight, "CUDA_VISIBLE_DEVICES": eight},
        rocm=True,
    )
    assert env_eight["ROCR_VISIBLE_DEVICES"] == eight
    assert "HIP_VISIBLE_DEVICES" not in env_eight
    assert "CUDA_VISIBLE_DEVICES" not in env_eight

    # Distinct ordinal HIP mask alongside physical ROCR mask is preserved
    env_distinct = train_exec.gpu_env(
        {"ROCR_VISIBLE_DEVICES": "4,5", "HIP_VISIBLE_DEVICES": "0,1"},
        rocm=True,
    )
    assert env_distinct["ROCR_VISIBLE_DEVICES"] == "4,5"
    assert env_distinct["HIP_VISIBLE_DEVICES"] == "0,1"

    # HIP-only environment (no ROCR_VISIBLE_DEVICES) is preserved
    env_hip_only = train_exec.gpu_env({"HIP_VISIBLE_DEVICES": "0,1"}, rocm=True)
    assert env_hip_only["HIP_VISIBLE_DEVICES"] == "0,1"

    # 2. CUDA: container AIMIP_HOST_CUDA_VISIBLE_DEVICES semicolons restored to commas
    env_cuda = train_exec.gpu_env({"AIMIP_HOST_CUDA_VISIBLE_DEVICES": "0;2;3"}, rocm=False)
    assert env_cuda["CUDA_VISIBLE_DEVICES"] == "0,2,3"

    # 3. `_visible_rocm_gpus` parses 8 GCDs and passes de-duplicated ROCm env
    seen_env: dict[str, Any] = {}
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", eight)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", eight)

    def _fake_probe_ok(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen_env.update(kwargs.get("env") or {})
        stdout = "\n".join(f"GPU {i}: AMD Instinct MI250X/MI250" for i in range(8)) + "\n"
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(train_exec.subprocess, "run", _fake_probe_ok)
    gcds = train_exec._visible_rocm_gpus()
    assert len(gcds) == 8
    assert gcds[0] == "GPU 0: AMD Instinct MI250X/MI250"
    assert seen_env.get("ROCR_VISIBLE_DEVICES") == eight
    assert "HIP_VISIBLE_DEVICES" not in seen_env

    # 4. Failed HIP probe / empty stdout raises clear ExecutionError (not a raw traceback)
    monkeypatch.setattr(
        train_exec.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="AssertionError: no HIP"),
    )
    with pytest.raises(ExecutionError, match="ROCm GCDs"):
        train_exec._visible_rocm_gpus()

    monkeypatch.setattr(
        train_exec.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    with pytest.raises(ExecutionError, match="gfx90a"):
        train_exec._visible_rocm_gpus()

    def _raise_oserror(cmd: list[str], **kw: Any) -> Any:
        raise OSError("probe failed")

    monkeypatch.setattr(train_exec.subprocess, "run", _raise_oserror)
    with pytest.raises(ExecutionError, match="Could not query"):
        train_exec._visible_rocm_gpus()


def test_exec_train_rocm_lumi_device_selection_miopen_cache_and_insufficient_gcds(
    exec_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LUMI ROCm segment sets private MIOpen cache, avoids HIP double-masking, and skips on too few GCDs."""
    import platform
    from aimip.train_site import load_preset

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    pg_dir: pathlib.Path = exec_env["playground_dir"]
    (pg_dir / "train-runtime.json").write_text(
        json.dumps({"variant": "rocm-x86_64", "torch": "2.9.1+rocm6.4", "fme": "2026.5.1"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "native")
    monkeypatch.setenv("AIMIP_HOME", str(pg_dir))

    lumi = load_preset("lumi")
    lumi["slurm"]["account"] = "project_465000001"
    sd = SMOKE_DEFAULTS
    run_dir = exec_env["default_out_root"] / "lumi_rocm_2gcd"
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(run_dir),
        site=lumi,
        site_path=None,
        init_mode="checkpoint",
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=2,
        batches_per_epoch=sd["batches_per_epoch"],
        n_forward_steps=sd["n_forward_steps"],
        lr=sd["lr"],
        seed=sd["seed"],
        gpus=2,
        nodes=1,
        time=sd["time"],
        checkpoint_every_n_batches=sd["batches_per_epoch"],
        log_train_every_n_batches=1,
        num_data_workers=0,
        smoke=True,
    )
    write_train_run(plan)

    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "4,5")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9600")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    monkeypatch.setattr(
        train_exec,
        "_visible_rocm_gpus",
        lambda: [
            "GPU 0: AMD Instinct MI250X/MI250",
            "GPU 1: AMD Instinct MI250X/MI250",
        ],
    )

    assert train_exec.exec_train(str(run_dir)) == 0
    e0 = json.loads((run_dir / "train" / "rank_0_env.json").read_text(encoding="utf-8"))
    e1 = json.loads((run_dir / "train" / "rank_1_env.json").read_text(encoding="utf-8"))
    assert e0["RANK"] == "0" and e0["LOCAL_RANK"] == "0" and e0["WORLD_SIZE"] == "2"
    assert e1["RANK"] == "1" and e1["LOCAL_RANK"] == "1" and e1["WORLD_SIZE"] == "2"
    assert e0["ROCR_VISIBLE_DEVICES"] == "4,5"
    assert e0["HIP_VISIBLE_DEVICES"] is None
    assert e0["CUDA_VISIBLE_DEVICES"] is None
    # Node-local /tmp MIOpen cache set for both vars during the segment and cleaned/restored after
    assert e0["MIOPEN_USER_DB_PATH"] is not None
    assert e0["MIOPEN_USER_DB_PATH"].startswith("/tmp/aimip-miopen-")
    assert e0["MIOPEN_CUSTOM_CACHE_DIR"] == e0["MIOPEN_USER_DB_PATH"]
    assert not os.path.exists(e0["MIOPEN_USER_DB_PATH"])
    assert "MIOPEN_USER_DB_PATH" not in os.environ
    assert "MIOPEN_CUSTOM_CACHE_DIR" not in os.environ

    rec = json.loads((run_dir / "train-state" / "segments" / "9600_1.json").read_text(encoding="utf-8"))
    assert rec["status"] == "ok"
    assert rec["gpus"] == ["GPU 0: AMD Instinct MI250X/MI250", "GPU 1: AMD Instinct MI250X/MI250"]

    # Insufficient visible ROCm GCDs writes STOP and skips cleanly before launching trainer
    short_dir = exec_env["default_out_root"] / "lumi_rocm_short"
    short_plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(short_dir),
        site=lumi,
        site_path=None,
        init_mode="checkpoint",
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=2,
        batches_per_epoch=sd["batches_per_epoch"],
        gpus=2,
        nodes=1,
        time=sd["time"],
        smoke=True,
    )
    write_train_run(short_plan)
    launched = {"n": 0}
    monkeypatch.setattr(
        train_exec,
        "trainer_command",
        lambda p, c: (launched.__setitem__("n", launched["n"] + 1) or [sys.executable]),
    )
    monkeypatch.setattr(
        train_exec,
        "_visible_rocm_gpus",
        lambda: ["GPU 0: AMD Instinct MI250X/MI250"],
    )
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9601")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(str(short_dir)) == 1
    assert launched["n"] == 0
    assert (short_dir / "train-state" / "STOP").is_file()

    # MN5 pre-580 NVIDIA driver check writes STOP and skips before launching trainer
    mn5 = load_preset("mn5")
    mn5["slurm"]["account"] = "ehpc01"
    mn5_dir = exec_env["default_out_root"] / "mn5_old_driver"
    mn5_plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(mn5_dir),
        site=mn5,
        site_path=None,
        init_mode="checkpoint",
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=1,
        batches_per_epoch=sd["batches_per_epoch"],
        gpus=1,
        nodes=1,
        time=sd["time"],
        smoke=True,
    )
    write_train_run(mn5_plan)
    monkeypatch.setattr(
        train_exec.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="550.90.07\n", stderr=""),
    )
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9602")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(str(mn5_dir)) == 1
    assert launched["n"] == 0
    stop_doc = json.loads((mn5_dir / "train-state" / "STOP").read_text(encoding="utf-8"))
    assert "580" in stop_doc["reason"]


def test_exec_train_lora_smoke_end_to_end(
    exec_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2-segment LoRA smoke records lora_rank/lora_alpha on export & smoke-report.json without leaks."""
    import aimip.lora as lora_mod
    import aimip.train_plan as train_plan_mod
    from aimip.train_plan import parse_lora

    monkeypatch.setattr(
        train_plan_mod,
        "_materialize_lora_stepper",
        lambda ckpt, lora, net: {
            "step": {
                "type": "single_module",
                "config": {
                    "builder": {
                        "type": "NoiseConditionedSFNO",
                        "config": {"embed_dim": 64, "lora_rank": lora["rank"], "lora_alpha": lora["alpha"]},
                    }
                },
            }
        },
    )
    monkeypatch.setattr(
        lora_mod,
        "inspect_lora",
        lambda p: SimpleNamespace(
            lora_rank=8,
            effective_lora_alpha=16.0,
            spectral_lora_rank=0,
            has_lora_tensors=True,
        ),
    )
    monkeypatch.setattr(
        train_exec,
        "compare_weights",
        lambda baseline_p, new_p: {
            "tensors_compared": 4,
            "tensors_changed": 4,
            "base_parameters_checked": 3,
            "frozen_parameters_verified": 3,
        },
    )

    sd = SMOKE_DEFAULTS
    run_dir = exec_env["runs_dir"] / "smoke_lora_e2e"
    plan = build_train_plan(
        model="ace2s-shield-plus",
        run_dir=str(run_dir),
        site=exec_env["site"],
        site_path=exec_env["site_path"],
        init_mode="checkpoint",
        lora=parse_lora("8:16"),
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=1,
        batches_per_epoch=sd["batches_per_epoch"],
        n_forward_steps=sd["n_forward_steps"],
        lr=sd["lr"],
        seed=sd["seed"],
        gpus=1,
        nodes=1,
        time=sd["time"],
        checkpoint_every_n_batches=sd["batches_per_epoch"],
        log_train_every_n_batches=1,
        num_data_workers=0,
        smoke=True,
    )
    write_train_run(plan)

    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9700")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(str(run_dir)) == 0
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert train_exec.exec_train(str(run_dir)) == 0

    assert (run_dir / "train-state" / "COMPLETE").is_file()
    export_cards = list((run_dir / "export").glob("*.card.json"))
    assert len(export_cards) == 1
    card = json.loads(export_cards[0].read_text(encoding="utf-8"))
    assert card["base_model"] == "ace2s-shield-plus"
    assert card["lora_rank"] == 8
    assert card["lora_alpha"] == 16.0

    rep = train_exec.smoke_verify(str(run_dir))
    assert rep["passed"] is True
    assert rep["lora"] == {"rank": 8, "alpha": 16.0}
    raw_report = (run_dir / "smoke-report.json").read_text(encoding="utf-8")
    assert str(run_dir) not in raw_report
    assert "9700" not in raw_report


def test_compare_weights_enforces_frozen_base_parameters_for_lora(
    tmp_path: pathlib.Path,
) -> None:
    """Real `compare_weights` allows LoRA adapter updates and rejects any mutated frozen base tensor."""
    torch = pytest.importorskip("torch")
    from aimip.lora import _classify_lora_key, _find_all_module_state_dicts

    base = write_fake_fme_checkpoint(tmp_path / "lora_base.tar", lora_rank=8, lora_alpha=16.0)
    base_ck = torch.load(str(base), map_location="cpu", weights_only=False)
    modules = _find_all_module_state_dicts(base_ck["stepper"])
    trainable: dict[str, str] = {}
    frozen: dict[str, str] = {}
    for idx, (_, state) in enumerate(modules):
        for name, val in state.items():
            if _classify_lora_key(name) is not None:
                trainable[f"{idx}.{name}"] = train_exec._tensor_digest(val)
            else:
                frozen[f"{idx}.{name}"] = train_exec._tensor_digest(val)
    assert len(trainable) == 4 and len(frozen) == 3

    receipt = tmp_path / "lora-smoke-initial.json"
    receipt.write_text(
        json.dumps({"trainable": trainable, "frozen": frozen, "base_parameters_checked": len(frozen)}),
        encoding="utf-8",
    )

    # Updating only a LoRA tensor passes and leaves frozen base weights intact
    ck_ok = torch.load(str(base), map_location="cpu", weights_only=False)
    ck_ok["stepper"]["step"]["module"]["module.encoder.conv.lora_up.weight"] = (
        ck_ok["stepper"]["step"]["module"]["module.encoder.conv.lora_up.weight"] + 1e-3
    )
    ok_path = tmp_path / "lora_ok.tar"
    torch.save(ck_ok, str(ok_path))
    res = train_exec.compare_weights(str(receipt), str(ok_path))
    assert res == {
        "tensors_compared": 4,
        "tensors_changed": 1,
        "base_parameters_checked": 3,
        "frozen_parameters_verified": 3,
    }

    # Mutating a frozen base tensor is rejected with ExecutionError
    ck_bad = torch.load(str(ok_path), map_location="cpu", weights_only=False)
    ck_bad["stepper"]["step"]["module"]["module.decoder.weight"] = (
        ck_bad["stepper"]["step"]["module"]["module.decoder.weight"] + 1e-3
    )
    bad_path = tmp_path / "lora_bad_frozen.tar"
    torch.save(ck_bad, str(bad_path))
    with pytest.raises(ExecutionError, match="Frozen parameter changed or missing from LoRA export"):
        train_exec.compare_weights(str(receipt), str(bad_path))


# ----------------------------------------------------------------------------- Rehearsal fix: no-worker smoke CLI, bounded S4 process-group timeout & report reasons


def test_smoke_forecast_cli_sets_zero_data_workers_in_config_and_run_smoke_inference_uses_it(
    playground_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_smoke_forecast_cli` binds `num_data_workers=0` in the generated config, and `run_smoke_inference`
    invokes `--smoke-forecast` with a single-model `smoke-inference-registry.json`."""
    import aimip.runner as runner_mod

    # Preserve runner builders so monkeypatch restores them after _smoke_forecast_cli binds num_data_workers=0.
    monkeypatch.setattr(runner_mod, "build_inference_config", runner_mod.build_inference_config)
    monkeypatch.setattr(runner_mod, "build_coupled_inference_config", runner_mod.build_coupled_inference_config)

    out_dir = playground_env["runs_dir"] / "smoke_forecast_noworker"
    rc = train_exec._smoke_forecast_cli(
        [
            "ace2-era5",
            "--start",
            "1979-01-01T00:00:00",
            "--steps",
            "8",
            "--no-monthly",
            "--prediction",
            "--no-fetch",
            "--out",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    cfg = yaml.safe_load((out_dir / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["forcing_loader"]["num_data_workers"] == 0
    assert cfg["n_forward_steps"] == 8

    # Verify `run_smoke_inference` delegates to `-m aimip.train_exec --smoke-forecast` with a narrowed registry.
    pg_dir: pathlib.Path = playground_env["playground_dir"]
    site_path, site_doc = init_train_site(
        preset="levante",
        out_path=str(pg_dir / "train-site-s4.json"),
        account="proj_gpu",
        overwrite=True,
    )
    run_dir = playground_env["runs_dir"] / "smoke_infer_cmd_check"
    sd = SMOKE_DEFAULTS
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(run_dir),
        site=site_doc,
        site_path=site_path,
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=1,
        batches_per_epoch=sd["batches_per_epoch"],
        gpus=1,
        time=sd["time"],
        smoke=True,
    )
    write_train_run(plan)
    train_exec.state_dir(str(run_dir), create=True)

    seen_cmd: list[str] = []

    def _capture_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen_cmd.extend(cmd)
        return SimpleNamespace(returncode=1, stdout="", stderr="stubbed forecast")

    monkeypatch.setattr(train_exec.subprocess, "run", _capture_run)
    res = train_exec.run_smoke_inference(plan, str(playground_env["era5_ckpt"]), playground_env["era5_sha"])
    assert res["ok"] is False
    assert seen_cmd[:6] == [sys.executable, "-I", "-B", "-m", "aimip.train_exec", "--smoke-forecast"]
    assert seen_cmd[6] == "ace2-era5"
    reg_idx = seen_cmd.index("--registry") + 1
    narrow_reg = pathlib.Path(seen_cmd[reg_idx])
    assert narrow_reg == run_dir / "train-state" / "smoke-inference-registry.json"
    reg_doc = json.loads(narrow_reg.read_text(encoding="utf-8"))
    assert [m["name"] for m in reg_doc["models"]] == ["ace2-era5"]


def test_bounded_smoke_finalize_timeout_kills_process_group_and_reports_reasons(
    playground_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_run_bounded_smoke_finalize` kills the entire S4 process group on timeout and `smoke_verify`
    records exact, sanitized failure reasons in `smoke-report.json`."""
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    monkeypatch.delenv("AIMIP_HOST_SLURM_JOB_END_TIME", raising=False)
    monkeypatch.delenv("AIMIP_TRAIN_SITE_CONFIG", raising=False)

    pg_dir: pathlib.Path = playground_env["playground_dir"]
    site_path, site_doc = init_train_site(
        preset="levante",
        out_path=str(pg_dir / "train-site-bounded.json"),
        account="proj_gpu",
        overwrite=True,
    )
    run_dir = playground_env["runs_dir"] / "bounded_s4_run"
    sd = SMOKE_DEFAULTS
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(run_dir),
        site=site_doc,
        site_path=site_path,
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=1,
        batches_per_epoch=sd["batches_per_epoch"],
        gpus=1,
        time=sd["time"],
        smoke=True,
    )
    write_train_run(plan)
    sd_path = pathlib.Path(train_exec.state_dir(str(run_dir), create=True))
    s4_path = sd_path / "smoke-s4.json"

    # 1. Remaining allocation time within 60s margin (and SLURM_JOB_END_TIME clamp) -> timeout=0 without spawning
    spawned = {"n": 0}
    real_popen = subprocess.Popen

    def _forbid_popen(*args: Any, **kwargs: Any) -> Any:
        spawned["n"] += 1
        raise AssertionError("Popen must not be called when timeout == 0")

    monkeypatch.setattr(train_exec.subprocess, "Popen", _forbid_popen)
    train_exec._run_bounded_smoke_finalize(plan, time.monotonic() + 30.0)
    assert spawned["n"] == 0
    s4_zero = json.loads(s4_path.read_text(encoding="utf-8"))
    assert s4_zero["timeout_seconds"] == 0
    assert s4_zero["error"] == "No allocation time left for S4."
    assert s4_zero.get("finished_utc")
    rep_zero = train_exec.smoke_verify(str(run_dir))
    assert rep_zero["passed"] is False
    assert rep_zero["stages"]["S4_export_and_inference"]["error"] == "insufficient allocation time to start S4"

    # Also verify SLURM_JOB_END_TIME clamps timeout to 0 even when segment_deadline is far away
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(int(time.time()) + 30))
    train_exec._run_bounded_smoke_finalize(plan, time.monotonic() + 3600.0)
    assert json.loads(s4_path.read_text(encoding="utf-8"))["timeout_seconds"] == 0
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)

    # 2. Process-group timeout kills both S4 worker and its grandchild, preserving active_step in report reason
    monkeypatch.setattr(train_exec, "SMOKE_S4_TIMEOUT_SECONDS", 2)
    hanging_worker = (
        "import json, os, pathlib, subprocess, sys, time\n"
        "sd = pathlib.Path(sys.argv[1]) / 'train-state'\n"
        "s4_tmp = sd / '.s4.tmp'\n"
        "s4_tmp.write_text(json.dumps({'started_utc': '2026-11-26T10:00:00Z', 'active_step': 'forecast step'}), encoding='utf-8')\n"
        "os.replace(s4_tmp, sd / 'smoke-s4.json')\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "pid_tmp = sd / '.gc.tmp'\n"
        "pid_tmp.write_text(str(gc.pid), encoding='utf-8')\n"
        "os.replace(pid_tmp, sd / 'grandchild.pid')\n"
        "time.sleep(60)\n"
    )
    popen_calls: list[dict[str, Any]] = []

    def _spawn_hanging(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        popen_calls.append({"cmd": list(cmd), "start_new_session": kwargs.get("start_new_session")})
        return real_popen(
            [sys.executable, "-c", hanging_worker, str(run_dir)],
            cwd=kwargs.get("cwd"),
            start_new_session=bool(kwargs.get("start_new_session")),
        )

    monkeypatch.setattr(train_exec.subprocess, "Popen", _spawn_hanging)
    train_exec._run_bounded_smoke_finalize(plan, time.monotonic() + 600.0)
    assert len(popen_calls) == 1
    assert popen_calls[0]["start_new_session"] is True
    assert popen_calls[0]["cmd"][-2:] == ["--smoke-finalize", str(run_dir)]

    # Grandchild in the same process group must be terminated by os.killpg(..., SIGKILL)
    gpid = int((sd_path / "grandchild.pid").read_text(encoding="utf-8").strip())
    dead = False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            dead = True
            break
        stat_p = pathlib.Path(f"/proc/{gpid}/stat")
        if stat_p.is_file():
            stat_txt = stat_p.read_text(encoding="utf-8", errors="ignore")
            rparen = stat_txt.rfind(")")
            if rparen != -1 and stat_txt[rparen + 2 : rparen + 3] == "Z":
                dead = True
                break
        time.sleep(0.05)
    assert dead, f"grandchild pid {gpid} survived S4 process-group SIGKILL"

    s4_to = json.loads(s4_path.read_text(encoding="utf-8"))
    assert s4_to["error"] == "S4 deadline reached."
    assert s4_to["timeout_seconds"] == 2
    assert s4_to["active_step"] == "forecast step"
    assert s4_to.get("finished_utc")

    rep_to = train_exec.smoke_verify(str(run_dir))
    assert rep_to["passed"] is False
    assert rep_to["stages"]["S4_export_and_inference"]["result"] == "failed"
    assert (
        rep_to["stages"]["S4_export_and_inference"]["error"]
        == "forecast step did not finish within the 2-second S4 limit"
    )
    assert str(run_dir) not in (run_dir / "smoke-report.json").read_text(encoding="utf-8")

    # 3. Non-zero S4 worker exit without finished_utc + stage-specific report reasons
    def _spawn_crash(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        return real_popen(
            [sys.executable, "-c", "import sys; sys.exit(7)"],
            cwd=kwargs.get("cwd"),
            start_new_session=bool(kwargs.get("start_new_session")),
        )

    monkeypatch.setattr(train_exec.subprocess, "Popen", _spawn_crash)
    train_exec._run_bounded_smoke_finalize(plan, time.monotonic() + 600.0)
    s4_crash = json.loads(s4_path.read_text(encoding="utf-8"))
    assert s4_crash["error"] == "S4 worker exited with code 7 without completing verification."
    assert (
        train_exec.smoke_verify(str(run_dir))["stages"]["S4_export_and_inference"]["error"]
        == "checkpoint export failed (see private smoke-s4.json)"
    )

    # Stage-specific S4 failure reasons (weight comparison vs inference)
    s4_path.write_text(
        json.dumps({"export_sha256": "a" * 64, "error": "ExecutionError: bad weights"}),
        encoding="utf-8",
    )
    assert (
        train_exec.smoke_verify(str(run_dir))["stages"]["S4_export_and_inference"]["error"]
        == "weight comparison failed (see private smoke-s4.json)"
    )

    s4_path.write_text(
        json.dumps(
            {
                "export_sha256": "a" * 64,
                "weights": {"tensors_compared": 3, "tensors_changed": 1, "base_parameters_checked": 3},
                "error": "RuntimeError: infer crashed",
            }
        ),
        encoding="utf-8",
    )
    assert (
        train_exec.smoke_verify(str(run_dir))["stages"]["S4_export_and_inference"]["error"]
        == "inference failed (see private smoke-s4.json)"
    )


def test_check_predictions_coupled_masks_and_coordinate_guards(
    tmp_path: pathlib.Path,
) -> None:
    """Coupled S4 `_check_predictions` uses FME-style `mask_provider.get_mask_tensor_for(name)` and
    `mask_grid.coords` (lat/lon): outside-mask NaNs pass, wet-cell NaN/Inf at second lead fail,
    unknown/unmasked fields stay strict, and reversed coordinates or all-invalid masks fail."""
    netCDF4 = pytest.importorskip("netCDF4")
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")

    steps, hours = 2, 120
    leads = np.arange(1, steps + 1, dtype=np.int64) * hours * 3_600_000_000
    lat_vals = np.array([-30.0, 30.0], dtype=np.float32)
    lon_vals = np.array([0.0, 120.0, 240.0], dtype=np.float32)

    mask_2d = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    mask_0 = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float32)

    class _FakeMaskProvider:
        def __init__(self, mapping: dict[str, Any]) -> None:
            self.masks = dict(mapping)

        def get_mask_tensor_for(self, name: str) -> Any:
            return self.masks.get(name)

    mask_grid = SimpleNamespace(
        dims=("lat", "lon"),
        shape=(2, 3),
        coords={
            "lat": torch.tensor(lat_vals, dtype=torch.float32),
            "lon": torch.tensor(lon_vals, dtype=torch.float32),
        },
    )
    provider = _FakeMaskProvider({"zos": mask_2d, "thetao_0": mask_0})

    def _write_pred(
        name: str,
        *,
        zos: Any,
        thetao_0: Any,
        unmasked_var: Any,
        lat: Any = lat_vals,
        lon: Any = lon_vals,
    ) -> pathlib.Path:
        out_dir = tmp_path / name
        out_dir.mkdir(parents=True, exist_ok=True)
        with netCDF4.Dataset(out_dir / "autoregressive_predictions.nc", "w") as ds:
            ds.createDimension("sample", 1)
            ds.createDimension("time", steps)
            ds.createDimension("lat", len(lat))
            ds.createDimension("lon", len(lon))
            t = ds.createVariable("time", "i8", ("time",))
            t.units = "microseconds"
            t[:] = leads
            ds.createVariable("lat", "f4", ("lat",))[:] = lat
            ds.createVariable("lon", "f4", ("lon",))[:] = lon
            for vname, arr in (("zos", zos), ("thetao_0", thetao_0), ("unmasked_var", unmasked_var)):
                v = ds.createVariable(vname, "f4", ("sample", "time", "lat", "lon"))
                v[:] = arr
        return out_dir

    def _base_arrays() -> tuple[Any, Any, Any]:
        zos = np.ones((1, steps, 2, 3), dtype=np.float32)
        zos[:, :, mask_2d.numpy() == 0] = np.nan
        thetao_0 = np.full((1, steps, 2, 3), 285.0, dtype=np.float32)
        thetao_0[:, :, mask_0.numpy() == 0] = np.nan
        unmasked = np.full((1, steps, 2, 3), 10.0, dtype=np.float32)
        return zos, thetao_0, unmasked

    # 1. Outside-mask NaNs pass across both leads; unmasked field finite everywhere.
    zos_ok, th0_ok, unm_ok = _base_arrays()
    ok_dir = _write_pred("masked_ok", zos=zos_ok, thetao_0=th0_ok, unmasked_var=unm_ok)
    res_ok = train_exec._check_predictions(str(ok_dir), steps, hours, mask_grid=mask_grid, mask_provider=provider)
    assert "error" not in res_ok
    assert res_ok["all_finite"] is True
    assert res_ok["variables_checked"] == 3
    assert res_ok["non_finite_variables"] == []

    # Without a mask provider (unmasked realm), the same dry-cell NaNs fail strictly.
    res_strict = train_exec._check_predictions(str(ok_dir), steps, hours)
    assert res_strict["all_finite"] is False
    assert set(res_strict["non_finite_variables"]) == {"zos", "thetao_0"}

    # 2. Wet-cell NaN at second lead fails.
    zos_nan, th0_nan, unm_nan = _base_arrays()
    th0_nan[0, 1, 1, 2] = np.nan  # wet cell in mask_0 (dry in mask_2d), second lead only
    nan_dir = _write_pred("wet_nan_lead2", zos=zos_nan, thetao_0=th0_nan, unmasked_var=unm_nan)
    res_nan = train_exec._check_predictions(str(nan_dir), steps, hours, mask_grid=mask_grid, mask_provider=provider)
    assert res_nan["all_finite"] is False
    assert "thetao_0" in res_nan["non_finite_variables"]

    # 3. Wet-cell Inf at second lead fails.
    zos_inf, th0_inf, unm_inf = _base_arrays()
    zos_inf[0, 1, 0, 0] = np.inf  # wet cell in mask_2d, second lead only
    inf_dir = _write_pred("wet_inf_lead2", zos=zos_inf, thetao_0=th0_inf, unmasked_var=unm_inf)
    res_inf = train_exec._check_predictions(str(inf_dir), steps, hours, mask_grid=mask_grid, mask_provider=provider)
    assert res_inf["all_finite"] is False
    assert "zos" in res_inf["non_finite_variables"]

    # 4. Unknown/unmasked field is strictly checked even at cells masked out for other variables.
    zos_u, th0_u, unm_u = _base_arrays()
    unm_u[0, 0, 0, 1] = np.nan  # dry cell in mask_2d/mask_0, but unmasked_var has no mask
    unm_dir = _write_pred("unmasked_strict", zos=zos_u, thetao_0=th0_u, unmasked_var=unm_u)
    res_unm = train_exec._check_predictions(str(unm_dir), steps, hours, mask_grid=mask_grid, mask_provider=provider)
    assert res_unm["all_finite"] is False
    assert "unmasked_var" in res_unm["non_finite_variables"]

    # 5. Reversed latitude or longitude coordinates fail.
    rev_lat_dir = _write_pred("rev_lat", zos=zos_ok, thetao_0=th0_ok, unmasked_var=unm_ok, lat=lat_vals[::-1])
    res_rev_lat = train_exec._check_predictions(str(rev_lat_dir), steps, hours, mask_grid=mask_grid, mask_provider=provider)
    assert not res_rev_lat.get("all_finite")
    assert "error" in res_rev_lat

    rev_lon_dir = _write_pred("rev_lon", zos=zos_ok, thetao_0=th0_ok, unmasked_var=unm_ok, lon=lon_vals[::-1])
    res_rev_lon = train_exec._check_predictions(str(rev_lon_dir), steps, hours, mask_grid=mask_grid, mask_provider=provider)
    assert not res_rev_lon.get("all_finite")
    assert "error" in res_rev_lon

    # 6. All-invalid (all-zero) mask fails instead of vacuously passing.
    all_zero_provider = _FakeMaskProvider({"zos": torch.zeros((2, 3), dtype=torch.float32), "thetao_0": mask_0})
    zos_all_nan = np.full((1, steps, 2, 3), np.nan, dtype=np.float32)
    zero_dir = _write_pred("all_invalid_mask", zos=zos_all_nan, thetao_0=th0_ok, unmasked_var=unm_ok)
    res_zero = train_exec._check_predictions(str(zero_dir), steps, hours, mask_grid=mask_grid, mask_provider=all_zero_provider)
    assert not res_zero.get("all_finite")


def test_backend_python_prefers_aimip_home_venv_and_falls_back_to_opt_aimip(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_backend_python` uses `/opt/aimip/<venv>` when `AIMIP_HOME` is a container host prefix, and `<AIMIP_HOME>/<venv>` on native installs."""
    opt_root = tmp_path / "opt_aimip"
    home_root = tmp_path / "host_prefix"
    home_root.mkdir()
    monkeypatch.setattr(train_exec, "_CONTAINER_AIMIP_ROOT", str(opt_root))
    monkeypatch.setenv("AIMIP_HOME", str(home_root))
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "0" * 64)  # container launch

    plan = {"backend": "geoarches", "model": "archesweather"}

    # 1. Neither `AIMIP_HOME/venv-emu` nor `/opt/aimip/venv-emu` exists -> ConfigError naming `AIMIP_HOME` path.
    with pytest.raises(ConfigError, match=str(home_root / "venv-emu" / "bin" / "python")):
        train_exec._backend_python(plan)

    # 2. Container mode: `AIMIP_HOME` is host prefix without `venv-emu`, `/opt/aimip/venv-emu/bin/python` exists -> returns `/opt` path.
    opt_py = opt_root / "venv-emu" / "bin" / "python"
    opt_py.parent.mkdir(parents=True)
    opt_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    opt_py.chmod(0o755)
    assert train_exec._backend_python(plan) == str(opt_py)

    # 2b. Without a valid image digest (native, unknown or unset) an unrelated /opt/aimip interpreter is never used.
    for native_sha in ("native", "unknown", "", None):
        if native_sha is None:
            monkeypatch.delenv("AIMIP_IMAGE_SHA", raising=False)
        else:
            monkeypatch.setenv("AIMIP_IMAGE_SHA", native_sha)
        with pytest.raises(ConfigError, match=str(home_root / "venv-emu" / "bin" / "python")):
            train_exec._backend_python(plan)
        monkeypatch.delenv("AIMIP_HOME")
        with pytest.raises(ConfigError, match="AIMIP_HOME is not set"):
            train_exec._backend_python(plan)
        monkeypatch.setenv("AIMIP_HOME", str(home_root))
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "0" * 64)

    # 3. Native mode: `AIMIP_HOME/venv-emu/bin/python` exists -> prefers `AIMIP_HOME` path over `/opt`.
    home_py = home_root / "venv-emu" / "bin" / "python"
    home_py.parent.mkdir(parents=True)
    home_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    home_py.chmod(0o755)
    assert train_exec._backend_python(plan) == str(home_py)

    # 4. `fme` models return `sys.executable` directly without probing `venv-*`.
    assert train_exec._backend_python({"backend": "fme", "model": "ace2-era5"}) == sys.executable


def test_ensure_writable_home_moves_read_only_home_to_tmpdir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A HOME the job cannot write (the container case) is replaced by TMPDIR; a writable HOME stays."""
    job_tmp = tmp_path / "job-tmp"
    job_tmp.mkdir()
    monkeypatch.setattr(train_exec.tempfile, "gettempdir", lambda: str(job_tmp))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    monkeypatch.setenv("HOME", str(tmp_path / "missing-home"))
    train_exec._ensure_writable_home()
    assert os.environ["HOME"] == str(job_tmp)
    assert os.environ["XDG_CACHE_HOME"] == str(job_tmp / ".cache")

    own_home = tmp_path / "own-home"
    own_home.mkdir()
    monkeypatch.setenv("HOME", str(own_home))
    train_exec._ensure_writable_home()
    assert os.environ["HOME"] == str(own_home)


def _collect_backend_supported_models() -> list[tuple[str, str, str]]:
    from aimip.train_plan import TRAIN_BACKENDS, train_backend

    rows: list[tuple[str, str, str]] = []
    for family in sorted(TRAIN_BACKENDS):
        backend = train_backend(family)
        if backend is None:
            continue
        for model_name, meta in sorted(backend.SUPPORTED.items()):
            rows.append((family, model_name, str(meta["venv"])))
    assert len(rows) >= 11
    return rows


_ALL_BACKEND_SUPPORTED_MODELS = _collect_backend_supported_models()


@pytest.mark.parametrize(
    ("family", "model_name", "venv_key"),
    _ALL_BACKEND_SUPPORTED_MODELS,
    ids=[f"{fam}:{mdl}" for fam, mdl, _ in _ALL_BACKEND_SUPPORTED_MODELS],
)
def test_backend_python_all_supported_models(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    model_name: str,
    venv_key: str,
) -> None:
    """Every backend `SUPPORTED` entry picks `/opt/aimip/<venv>` in containers, `<AIMIP_HOME>/<venv>` natively, and raises with the prefix path when missing natively."""
    opt_root = tmp_path / "opt_aimip"
    home_root = tmp_path / "native_prefix"
    home_root.mkdir()
    opt_py = opt_root / venv_key / "bin" / "python"
    opt_py.parent.mkdir(parents=True)
    opt_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    opt_py.chmod(0o755)

    monkeypatch.setattr(train_exec, "_CONTAINER_AIMIP_ROOT", str(opt_root))
    monkeypatch.setenv("AIMIP_HOME", str(home_root))
    plan = {"backend": family, "model": model_name}

    # Container case: 64-hex AIMIP_IMAGE_SHA and host prefix without venv -> /opt/aimip/<venv>/bin/python.
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "a" * 64)
    assert train_exec._backend_python(plan) == str(opt_py)

    # Native without the venv (even when /opt/aimip/<venv> exists) -> raises ConfigError with the prefix path.
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "native")
    expected_home_py = home_root / venv_key / "bin" / "python"
    with pytest.raises(ConfigError) as exc_info:
        train_exec._backend_python(plan)
    assert str(expected_home_py) in str(exc_info.value)

    # Native with the venv -> picks <AIMIP_HOME>/<venv>/bin/python over /opt/aimip/<venv>/bin/python.
    expected_home_py.parent.mkdir(parents=True)
    expected_home_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    expected_home_py.chmod(0o755)
    assert train_exec._backend_python(plan) == str(expected_home_py)


# Explicit allow-list for direct HOME / tilde-cache accesses across `src/aimip/train*.py` and `src/aimip/train_backends/*.py`.
_HOME_GUARD_ALLOWLIST: dict[tuple[str, str, str], str] = {
    (
        "src/aimip/train_exec.py",
        "_ensure_writable_home",
        'os.environ.get("HOME"',
    ): "Reads current HOME to verify whether it is an existing writable directory.",
    (
        "src/aimip/train_exec.py",
        "_ensure_writable_home",
        'os.environ["HOME"]',
    ): "Redirects non-writable container HOME to the per-run writable TMPDIR.",
}


def test_readonly_home_static_guard() -> None:
    """Static guard over `src/aimip/train*.py` and `src/aimip/train_backends/*.py` for HOME/tilde accesses and `_ensure_writable_home()` entry points."""
    import ast
    import io
    import tokenize

    for key, reason in _HOME_GUARD_ALLOWLIST.items():
        assert isinstance(reason, str) and reason.strip() and "\n" not in reason, f"Missing one-line reason for {key}"

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    targets = sorted({*repo_root.glob("src/aimip/train*.py"), *repo_root.glob("src/aimip/train_backends/*.py")})
    assert len(targets) >= 17

    patterns: tuple[tuple[str, tuple[str, ...]], ...] = (
        ('expanduser("~', ('expanduser("~', "expanduser('~")),
        ("Path.home()", ("Path.home(",)),
        ('os.environ.get("HOME"', ('os.environ.get("HOME"', "os.environ.get('HOME'", 'os.getenv("HOME"', "os.getenv('HOME'")),
        (
            'os.environ["HOME"]',
            (
                'os.environ["HOME"]',
                "os.environ['HOME']",
                'os.environ.setdefault("HOME"',
                "os.environ.setdefault('HOME'",
            ),
        ),
        ('"~/.cache"', ('"~/.cache"', "'~/.cache'")),
    )

    def _starts_with_ensure_writable_home(stmts: list[ast.stmt]) -> bool:
        idx = 0
        if (
            idx < len(stmts)
            and isinstance(stmts[idx], ast.Expr)
            and isinstance(stmts[idx].value, ast.Constant)
            and isinstance(stmts[idx].value.value, str)
        ):
            idx += 1
        if (
            idx < len(stmts)
            and isinstance(stmts[idx], ast.ImportFrom)
            and stmts[idx].module == "train_exec"
            and len(stmts[idx].names) == 1
            and stmts[idx].names[0].name == "_ensure_writable_home"
            and stmts[idx].names[0].asname is None
        ):
            idx += 1
        if idx >= len(stmts):
            return False
        stmt = stmts[idx]
        return (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "_ensure_writable_home"
            and not stmt.value.args
            and not stmt.value.keywords
        )

    def _is_dunder_main_if(node: ast.AST) -> bool:
        if not isinstance(node, ast.If):
            return False
        test = node.test
        if not isinstance(test, ast.Compare):
            return False
        if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq) or len(test.comparators) != 1:
            return False
        left, right = test.left, test.comparators[0]
        return (
            isinstance(left, ast.Name)
            and left.id == "__name__"
            and isinstance(right, ast.Constant)
            and right.value == "__main__"
        ) or (
            isinstance(right, ast.Name)
            and right.id == "__name__"
            and isinstance(left, ast.Constant)
            and left.value == "__main__"
        )

    unexpected_hits: list[str] = []
    seen_allow_keys: set[tuple[str, str, str]] = set()
    main_blocks: list[str] = []
    unchecked_mains: list[str] = []
    exec_train_checked = False

    for path in targets:
        rel = path.relative_to(repo_root).as_posix()
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)

        func_spans: list[tuple[int, int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_spans.append((node.lineno, node.end_lineno or node.lineno, node.name))
                if rel == "src/aimip/train_exec.py" and node.name == "exec_train":
                    assert _starts_with_ensure_writable_home(node.body), "exec_train must call _ensure_writable_home() first"
                    exec_train_checked = True
            elif _is_dunder_main_if(node):
                loc = f"{rel}:{node.lineno}"
                main_blocks.append(loc)
                if not _starts_with_ensure_writable_home(node.body):
                    unchecked_mains.append(loc)

        comment_cols: dict[int, int] = {}
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                comment_cols[tok.start[0]] = tok.start[1]

        for lineno, raw_line in enumerate(src.splitlines(), start=1):
            code_line = raw_line[: comment_cols[lineno]] if lineno in comment_cols else raw_line
            enclosing = "<module>"
            best_span = 10**9
            for start_ln, end_ln, fn_name in func_spans:
                if start_ln <= lineno <= end_ln and (end_ln - start_ln) <= best_span:
                    enclosing = fn_name
                    best_span = end_ln - start_ln
            for canonical, needles in patterns:
                if any(needle in code_line for needle in needles):
                    hit_key = (rel, enclosing, canonical)
                    if hit_key in _HOME_GUARD_ALLOWLIST:
                        seen_allow_keys.add(hit_key)
                    else:
                        unexpected_hits.append(f"{rel}:{lineno} ({enclosing}) matched {canonical}: {code_line.strip()}")

    assert exec_train_checked, "src/aimip/train_exec.py:exec_train not found"
    assert len(main_blocks) >= 10, f"Expected __main__ blocks in train_exec + backends, saw {main_blocks}"
    assert unchecked_mains == [], f"__main__ blocks missing leading _ensure_writable_home(): {unchecked_mains}"
    assert unexpected_hits == [], "Disallowed HOME / tilde-cache hits:\n" + "\n".join(unexpected_hits)
    assert seen_allow_keys == set(_HOME_GUARD_ALLOWLIST), (
        f"Stale _HOME_GUARD_ALLOWLIST entries: {set(_HOME_GUARD_ALLOWLIST) - seen_allow_keys}"
    )


def test_readonly_home_behaviour_subprocess(tmp_path: pathlib.Path) -> None:
    """`python -I -c` with non-existent HOME and writable TMPDIR keeps all library caches inside TMPDIR."""
    root = tmp_path.resolve()
    ro_parent = root / "ro_parent"
    ro_parent.mkdir()
    bad_home = ro_parent / "nonexistent_home"
    job_tmp = root / "job_tmpdir"
    job_tmp.mkdir()
    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"

    script = (
        "import importlib, json, os, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "bad_home, job_tmp = sys.argv[2], sys.argv[3]\n"
        "assert os.environ.get('HOME') == bad_home\n"
        "assert not os.path.exists(bad_home)\n"
        "import aimip.train_exec as train_exec\n"
        "train_exec._ensure_writable_home()\n"
        "assert os.environ['HOME'] == job_tmp, os.environ['HOME']\n"
        "assert os.environ['XDG_CACHE_HOME'] == os.path.join(job_tmp, '.cache'), os.environ['XDG_CACHE_HOME']\n"
        "imported = []\n"
        "for mod_name in ('physicsnemo', 'warp', 'hydra', 'lightning'):\n"
        "    try:\n"
        "        importlib.import_module(mod_name)\n"
        "        imported.append(mod_name)\n"
        "    except ImportError:\n"
        "        continue\n"
        "print(json.dumps({'home': os.environ['HOME'], 'xdg': os.environ['XDG_CACHE_HOME'], 'imported': imported}))\n"
    )

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "USER": os.environ.get("USER", "aimip"),
        "HOME": str(bad_home),
        "TMPDIR": str(job_tmp),
        "TMP": str(job_tmp),
        "TEMP": str(job_tmp),
        "LC_ALL": "C",
    }
    if "LD_LIBRARY_PATH" in os.environ:
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]

    ro_parent.chmod(0o555)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script, str(src_dir), str(bad_home), str(job_tmp)],
            env=env,
            cwd=str(job_tmp),
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        ro_parent.chmod(0o755)

    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["home"] == str(job_tmp)
    assert payload["xdg"] == str(job_tmp / ".cache")
    assert not bad_home.exists()
    outside = [
        str(p)
        for p in root.rglob("*")
        if p not in (ro_parent, job_tmp) and job_tmp not in p.parents
    ]
    assert outside == [], f"Unexpected writes outside TMPDIR: {outside}"


def test_jupiter_exclusive_1gpu_launch_env_masks_single_device_across_ranks_probes_and_s4(
    exec_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whole-node exclusive site (`jupiter`, 4 GPUs allocated) with `--gpus 1` launches 1 rank seeing 1 GPU."""
    from aimip.train_plan import render_train_sbatch
    from aimip.train_site import load_preset

    # 1. Direct `gpu_env(..., max_devices=...)` checks across container `;` lists, UUIDs, unset cgroups, and ROCm.
    env_c1 = train_exec.gpu_env(
        {
            "AIMIP_HOST_CUDA_VISIBLE_DEVICES": "0;1;2;3",
            "AIMIP_HOST_SLURM_GPUS_ON_NODE": "4",
        },
        rocm=False,
        max_devices=1,
    )
    assert env_c1["CUDA_VISIBLE_DEVICES"] == "0"
    assert env_c1["AIMIP_HOST_CUDA_VISIBLE_DEVICES"] == "0"
    assert env_c1["AIMIP_HOST_SLURM_GPUS_ON_NODE"] == "1"

    env_uuid2 = train_exec.gpu_env(
        {
            "CUDA_VISIBLE_DEVICES": "GPU-u2,GPU-u3,GPU-u0,GPU-u1",
            "SLURM_GPUS_ON_NODE": "4",
            "SLURM_JOB_GPUS": "2,3,0,1",
        },
        rocm=False,
        max_devices=2,
    )
    assert env_uuid2["CUDA_VISIBLE_DEVICES"] == "GPU-u2,GPU-u3"
    assert env_uuid2["SLURM_GPUS_ON_NODE"] == "2"
    assert env_uuid2["SLURM_JOB_GPUS"] == "2,3"

    env_unset = train_exec.gpu_env({}, rocm=False, max_devices=1)
    assert env_unset["CUDA_VISIBLE_DEVICES"] == "0"

    # Explicitly empty CUDA masks must stay empty (never become device "0").
    env_empty_native = train_exec.gpu_env({"CUDA_VISIBLE_DEVICES": ""}, rocm=False, max_devices=1)
    assert env_empty_native["CUDA_VISIBLE_DEVICES"] == ""
    env_empty_host = train_exec.gpu_env({"AIMIP_HOST_CUDA_VISIBLE_DEVICES": ""}, rocm=False, max_devices=1)
    assert env_empty_host["CUDA_VISIBLE_DEVICES"] == ""
    assert env_empty_host["AIMIP_HOST_CUDA_VISIBLE_DEVICES"] == ""
    env_neg = train_exec.gpu_env({"CUDA_VISIBLE_DEVICES": "-1"}, rocm=False, max_devices=1)
    assert env_neg["CUDA_VISIBLE_DEVICES"] == "-1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("AIMIP_HOST_CUDA_VISIBLE_DEVICES", raising=False)
    assert train_exec._allocated_cvd(max_devices=1) == []
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert train_exec._allocated_cvd(max_devices=1) == ["0"]

    # ROCm masking: preserve shared-site masks, honour CUDA_VISIBLE_DEVICES without adding HIP_VISIBLE_DEVICES=0,
    # and resolve ROCR + HIP ordinal combinations from the effective visible list without invalidating HIP ordinals.
    env_rocm1 = train_exec.gpu_env(
        {
            "ROCR_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
            "HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        },
        rocm=True,
        max_devices=1,
    )
    assert env_rocm1["ROCR_VISIBLE_DEVICES"] == "0"
    assert "HIP_VISIBLE_DEVICES" not in env_rocm1
    assert "CUDA_VISIBLE_DEVICES" not in env_rocm1

    env_rocm_cvd_only = train_exec.gpu_env({"CUDA_VISIBLE_DEVICES": "5"}, rocm=True, max_devices=1)
    assert env_rocm_cvd_only["CUDA_VISIBLE_DEVICES"] == "5"
    assert "HIP_VISIBLE_DEVICES" not in env_rocm_cvd_only

    env_rocm_cvd_cut = train_exec.gpu_env({"CUDA_VISIBLE_DEVICES": "5,6,7"}, rocm=True, max_devices=2)
    assert env_rocm_cvd_cut["CUDA_VISIBLE_DEVICES"] == "5,6"
    assert "HIP_VISIBLE_DEVICES" not in env_rocm_cvd_cut

    env_rocm_hip_ord = train_exec.gpu_env(
        {"ROCR_VISIBLE_DEVICES": "4,5", "HIP_VISIBLE_DEVICES": "1"},
        rocm=True,
        max_devices=1,
    )
    assert env_rocm_hip_ord["ROCR_VISIBLE_DEVICES"] == "5"
    assert "HIP_VISIBLE_DEVICES" not in env_rocm_hip_ord

    env_rocm_empty = train_exec.gpu_env({"ROCR_VISIBLE_DEVICES": ""}, rocm=True, max_devices=1)
    assert env_rocm_empty["ROCR_VISIBLE_DEVICES"] == ""
    assert "HIP_VISIBLE_DEVICES" not in env_rocm_empty

    # Shared-site plans (`exclusive: false`) never narrow or synthesize masks in `_plan_gpu_env`.
    lumi_shared = load_preset("lumi")
    lumi_shared["slurm"]["account"] = "project_462"
    lumi_plan_dict = {
        "resources": {
            "gpus_per_node": 1,
            "charged_devices_per_node": 1,
            "exclusive": False,
            "image_variant": lumi_shared["image_variant"],
        }
    }
    lumi_env = train_exec._plan_gpu_env(lumi_plan_dict, {"CUDA_VISIBLE_DEVICES": "5", "SLURM_NTASKS": "1"})
    assert lumi_env["CUDA_VISIBLE_DEVICES"] == "5"
    assert "HIP_VISIBLE_DEVICES" not in lumi_env
    assert lumi_env["SLURM_NTASKS"] == "1"

    # 2. End-to-end `exec_train` on JUPITER (`exclusive: true`, 4x GH200 allocated, `--gpus 1` used).
    jupiter = load_preset("jupiter")
    jupiter["slurm"]["account"] = "jsc_proj"
    sd = SMOKE_DEFAULTS
    run_dir = exec_env["runs_dir"] / "jupiter_smoke_1gpu"
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(run_dir),
        site=jupiter,
        site_path=None,
        init_mode="checkpoint",
        epochs=sd["epochs"],
        segment_epochs=sd["segment_epochs"],
        segments=sd["segments"],
        batch_size=1,
        batches_per_epoch=sd["batches_per_epoch"],
        n_forward_steps=sd["n_forward_steps"],
        lr=sd["lr"],
        seed=sd["seed"],
        gpus=1,
        nodes=1,
        time=sd["time"],
        checkpoint_every_n_batches=sd["batches_per_epoch"],
        log_train_every_n_batches=1,
        num_data_workers=0,
        smoke=True,
    )
    write_train_run(plan)
    sbatch_text = render_train_sbatch(plan)
    assert "#SBATCH --gres=gpu:4" in sbatch_text
    assert "#SBATCH --exclusive" in sbatch_text

    # Install a fake 4-GPU `nvidia-smi` and restore real `_visible_gpus` / `_gpu_mem_used_mib`
    # to prove device probing and memory sampling also restrict to the 1 active GPU.
    fake_bin = tmp_path / "jup_bin"
    fake_bin.mkdir()
    fake_smi = fake_bin / "nvidia-smi"
    fake_smi.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-L" ]; then\n'
        '  printf "GPU 0: NVIDIA GH200 480GB (UUID: GPU-gh0)\\n"\n'
        '  printf "GPU 1: NVIDIA GH200 480GB (UUID: GPU-gh1)\\n"\n'
        '  printf "GPU 2: NVIDIA GH200 480GB (UUID: GPU-gh2)\\n"\n'
        '  printf "GPU 3: NVIDIA GH200 480GB (UUID: GPU-gh3)\\n"\n'
        "  exit 0\n"
        "fi\n"
        'case "$1" in\n'
        "  --id=2) echo 14336 ;;\n"
        "  *) printf '11111\\n22222\\n14336\\n44444\\n' ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    fake_smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")
    monkeypatch.setattr(train_exec, "_visible_gpus", _ORIG_VISIBLE_GPUS)
    monkeypatch.setattr(train_exec, "_gpu_mem_used_mib", _ORIG_GPU_MEM_USED_MIB)

    seen_s4_cvd: list[str | None] = []
    orig_s4 = train_exec.run_smoke_inference

    def _check_s4_env(p: dict[str, Any], exp_path: str, exp_sha: str) -> dict[str, Any]:
        seen_s4_cvd.append(train_exec._plan_gpu_env(p).get("CUDA_VISIBLE_DEVICES"))
        return orig_s4(p, exp_path, exp_sha)

    monkeypatch.setattr(train_exec, "run_smoke_inference", _check_s4_env)

    monkeypatch.setenv("AIMIP_HOST_CUDA_VISIBLE_DEVICES", "2;3;0;1")
    monkeypatch.setenv("AIMIP_HOST_SLURM_GPUS_ON_NODE", "4")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "4")
    monkeypatch.setenv("SLURM_JOB_GPUS", "2,3,0,1")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9801")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")

    assert train_exec.exec_train(str(run_dir)) == 0
    assert (run_dir / "train" / "rank_0_env.json").is_file()
    assert not (run_dir / "train" / "rank_1_env.json").exists()
    e0 = json.loads((run_dir / "train" / "rank_0_env.json").read_text(encoding="utf-8"))
    assert e0["CUDA_VISIBLE_DEVICES"] == "2"
    assert e0["RANK"] is None
    assert e0["LOCAL_RANK"] is None
    assert e0["WORLD_SIZE"] is None
    assert e0["FME_USE_SRUN"] is None

    rec1 = json.loads((run_dir / "train-state" / "segments" / "9801_1.json").read_text(encoding="utf-8"))
    assert rec1["ranks"] == 1
    assert rec1["gpus"] == ["GPU 2: NVIDIA GH200 480GB"]
    # Caller's host environment is restored cleanly after exec_train returns.
    assert os.environ["AIMIP_HOST_CUDA_VISIBLE_DEVICES"] == "2;3;0;1"
    assert os.environ["SLURM_GPUS_ON_NODE"] == "4"

    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert train_exec.exec_train(str(run_dir)) == 0
    assert seen_s4_cvd == ["2"]
    report = train_exec.smoke_verify(str(run_dir))
    assert report["passed"] is True
    assert report["devices_per_node"] == 1
    assert report["stages"]["S2_first_segment"]["devices_seen"] == 1


def test_geoarches_multigpu_single_coordinator_and_slurm_env_scope(
    exec_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`geoarches` with `--gpus 2` launches one coordinator running one 2-rank Lightning fit; shared sites keep `SLURM_*`."""
    from aimip.train_backends import geoarches
    from aimip.train_plan import PLAN_FILE

    spawned_calls: list[tuple[list[str], dict[str, str]]] = []

    class _FakeProc:
        def __init__(self, argv: list[str], *, env: dict[str, str], **kwargs: Any) -> None:
            spawned_calls.append((list(argv), dict(env)))
            self.returncode = 0
            self.pid = 41000 + len(spawned_calls)

        def poll(self) -> int:
            return 0

        def wait(self) -> int:
            return 0

        def kill(self) -> None:
            return None

        def send_signal(self, _sig: int) -> None:
            return None

    monkeypatch.setattr(train_exec.subprocess, "Popen", _FakeProc)

    # 1. Exclusive whole-node site (`jupiter`, 4 GPUs allocated) with `archesweather` `--gpus 2`:
    #    `_launch_ranks` spawns 1 coordinator (not 2!), narrows CUDA_VISIBLE_DEVICES to 2 GPUs,
    #    preserves `SLURM_NTASKS`, and removes conflicting 4-GPU `SLURM_*GPU*` vars.
    geo_run = exec_env["runs_dir"] / "jup_geo_2gpu"
    geo_run.mkdir(parents=True, exist_ok=True)
    train_exec.state_dir(str(geo_run), create=True)
    geo_plan: dict[str, Any] = {
        "model": "archesweather",
        "backend": "geoarches",
        "smoke": False,
        "run_dir": str(geo_run),
        "init": {"mode": "scratch", "checkpoint_path": None},
        "schedule": {
            "epochs": 1,
            "segment_epochs": 1,
            "batches_per_epoch": 4,
            "batch_size": 2,
            "num_data_workers": 2,
            "checkpoint_every_n_batches": 4,
            "seed": 0,
        },
        "backend_extra": {
            "kind": "mx4",
            "experiment": "aimip_archesweather",
            "geoarches_code_dir": str(tmp_path / "geo_src"),
            "forcing_file": "/f",
            "forcing_stats_file": "/fs",
            "norm_stats_file": "/ns",
        },
        "resources": {
            "gpus_per_node": 2,
            "charged_devices_per_node": 4,
            "nodes": 1,
            "cpus_per_task": 24,
            "exclusive": True,
            "image_variant": "cuda-aarch64",
            "signal_grace_seconds": 60,
        },
    }
    (geo_run / PLAN_FILE).write_text(json.dumps(geo_plan), encoding="utf-8")

    monkeypatch.setattr(
        geoarches,
        "trainer_argv",
        lambda p, seg: (["/fake/venv-emu/bin/python", "-m", "aimip.train_backends.geoarches", "--train", p["run_dir"], str(seg)], {}),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,0,1")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "4")
    monkeypatch.setenv("SLURM_JOB_GPUS", "2,3,0,1")

    res_geo = train_exec._launch_ranks(geo_plan, log_tag="seg1", segment=1)
    assert res_geo["rc"] == 0
    assert res_geo["ranks"] == 2
    assert len(spawned_calls) == 1
    _, coord_env = spawned_calls[0]
    assert coord_env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert coord_env["OMP_NUM_THREADS"] == "12"
    assert coord_env.get("RANK") is None
    assert coord_env.get("WORLD_SIZE") is None
    assert coord_env.get("SLURM_NTASKS") == "1"
    assert coord_env.get("SLURM_PROCID") == "0"
    assert "SLURM_GPUS_ON_NODE" not in coord_env
    assert "SLURM_JOB_GPUS" not in coord_env

    # 2. Shared non-exclusive site (`levante`, `exclusive: false`): `_launch_ranks` preserves `SLURM_NTASKS`
    #    and `SLURM_GPUS_ON_NODE` untouched, while `fme` (`backend=None`) still launches 2 outer ranks for `gpus=2`.
    spawned_calls.clear()
    fme_run = exec_env["runs_dir"] / "lev_fme_2gpu"
    fme_run.mkdir(parents=True, exist_ok=True)
    train_exec.state_dir(str(fme_run), create=True)
    fme_plan: dict[str, Any] = {
        "model": "ace2-era5",
        "backend": "fme",
        "run_dir": str(fme_run),
        "resources": {
            "gpus_per_node": 2,
            "charged_devices_per_node": 2,
            "nodes": 1,
            "cpus_per_task": 16,
            "exclusive": False,
            "image_variant": "cuda-x86_64",
            "signal_grace_seconds": 60,
        },
    }
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "2")
    res_fme = train_exec._launch_ranks(fme_plan, log_tag="seg1", segment=1)
    assert res_fme["rc"] == 0
    assert res_fme["ranks"] == 2
    assert len(spawned_calls) == 2
    assert spawned_calls[0][1]["RANK"] == "0"
    assert spawned_calls[1][1]["RANK"] == "1"
    assert spawned_calls[0][1]["SLURM_NTASKS"] == "1"
    assert spawned_calls[0][1]["SLURM_GPUS_ON_NODE"] == "2"

    # 3. Real Lightning launcher argv construction + 2-rank DDP worker re-entry:
    #    Restore real `subprocess.Popen`, run `python -m aimip.train_backends.geoarches --run-hydra ...`
    #    with a 2-rank CPU DDP `L.Trainer`, assert the child worker `argv` constructed by Lightning's
    #    launcher contains the `--run-hydra <run_dir> <segment> --` prefix, verify both ranks complete
    #    optimizer updates and report losses, and verify `smoke_verify` records `ranks_reporting_loss == 2`.
    monkeypatch.setattr(train_exec.subprocess, "Popen", _ORIG_SUBPROCESS_POPEN)
    from aimip.geoarches_src import tree_digest

    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    emu_candidates = [
        _SAVED_EMU_PYTHON,
        str(pathlib.Path(sys.executable).resolve().parents[2] / "venv-emu" / "bin" / "python"),
        "/opt/aimip/venv-emu/bin/python",
        sys.executable,
    ]
    worker_py = sys.executable
    has_real_lightning = False
    for cand in emu_candidates:
        if not cand or not os.path.isfile(cand) or not os.access(cand, os.X_OK):
            continue
        probe = subprocess.run(
            [cand, "-I", "-c", "import torch, omegaconf, lightning"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            worker_py = cand
            has_real_lightning = True
            break

    shim_dir = tmp_path / "py_shim"
    shim_dir.mkdir(parents=True, exist_ok=True)
    if not has_real_lightning:
        probe_oc = subprocess.run([worker_py, "-I", "-c", "import omegaconf"], capture_output=True, check=False)
        if probe_oc.returncode != 0:
            (shim_dir / "omegaconf.py").write_text(
                "import json\n"
                "class OmegaConf:\n"
                "    @staticmethod\n"
                "    def create(d):\n"
                "        return dict(d)\n"
                "    @staticmethod\n"
                "    def resolve(cfg):\n"
                "        return cfg\n"
                "    @staticmethod\n"
                "    def to_yaml(cfg, resolve=True):\n"
                "        return json.dumps(cfg) + '\\n'\n",
                encoding="utf-8",
            )

    geo_src = tmp_path / "geo_ddp_src"
    (geo_src / "geoarches").mkdir(parents=True, exist_ok=True)
    (geo_src / "geoarches" / "__init__.py").write_text("", encoding="utf-8")
    (geo_src / "geoarches" / "main_hydra.py").write_text(
        "import __main__\n"
        "import json\n"
        "import os\n"
        "import subprocess\n"
        "import sys\n"
        "from omegaconf import OmegaConf\n"
        "try:\n"
        "    import torch\n"
        "except ImportError:\n"
        "    torch = None\n"
        "try:\n"
        "    import lightning as L\n"
        "    _REAL_L = True\n"
        "except ImportError:\n"
        "    _REAL_L = False\n"
        "    class _Callback:\n"
        "        pass\n"
        "    class _FallbackTrainer:\n"
        "        def __init__(self, *args, callbacks=None, devices=1, max_steps=2, **kwargs):\n"
        "            self.callbacks = list(callbacks or [])\n"
        "            self.devices = int(devices)\n"
        "            self.max_steps = int(max_steps)\n"
        "            self.global_rank = int(os.environ.get('LOCAL_RANK', '0'))\n"
        "            self.is_global_zero = (self.global_rank == 0)\n"
        "            self.global_step = 0\n"
        "            self.callback_metrics = {}\n"
        "        def fit(self, model, *args, **kwargs):\n"
        "            if self.global_rank == 0 and self.devices > 1:\n"
        "                # Exact Lightning _SubprocessScriptLauncher command construction.\n"
        "                cmd = ([sys.executable, os.path.abspath(sys.argv[0])] if __main__.__spec__ is None\n"
        "                       else [sys.executable, '-m', __main__.__spec__.name]) + sys.argv[1:]\n"
        "                cenv = dict(os.environ)\n"
        "                cenv['LOCAL_RANK'] = '1'\n"
        "                cenv['WORLD_SIZE'] = str(self.devices)\n"
        "                p = subprocess.Popen(cmd, env=cenv)\n"
        "                rc = p.wait()\n"
        "                if rc != 0:\n"
        "                    raise RuntimeError(f'worker rank 1 exited with {rc}')\n"
        "            for cb in self.callbacks:\n"
        "                if hasattr(cb, 'on_fit_start'):\n"
        "                    cb.on_fit_start(self, model)\n"
        "            for step in range(1, self.max_steps + 1):\n"
        "                self.global_step = step\n"
        "                out = {'loss': 0.5 / step + 0.01 * self.global_rank}\n"
        "                for cb in self.callbacks:\n"
        "                    if hasattr(cb, 'on_train_batch_end'):\n"
        "                        cb.on_train_batch_end(self, model, out, None, step - 1)\n"
        "            for cb in self.callbacks:\n"
        "                if hasattr(cb, 'on_fit_end'):\n"
        "                    cb.on_fit_end(self, model)\n"
        "    class L:\n"
        "        Callback = _Callback\n"
        "        Trainer = _FallbackTrainer\n"
        "\n"
        "def main():\n"
        "    expected = json.loads(os.environ['TEST_EXPECTED_OVERRIDES'])\n"
        "    assert sys.argv[1:] == expected, f'Hydra entry expected overrides {expected}, got {sys.argv[1:]}'\n"
        "    exp_dir = os.environ['TEST_EXP_DIR']\n"
        "    OmegaConf.resolve(OmegaConf.create({'exp_dir': exp_dir}))\n"
        "    spawn_log = os.environ['TEST_SPAWN_LOG']\n"
        "    orig_popen = subprocess.Popen\n"
        "    def _recording_popen(cmd, *a, **kw):\n"
        "        if isinstance(cmd, (list, tuple)) and any('geoarches' in str(x) for x in cmd):\n"
        "            with open(spawn_log, 'a', encoding='utf-8') as fh:\n"
        "                fh.write(json.dumps(list(cmd)) + '\\n')\n"
        "        return orig_popen(cmd, *a, **kw)\n"
        "    subprocess.Popen = _recording_popen\n"
        "    try:\n"
        "        if _REAL_L and torch is not None:\n"
        "            class _TinyMod(L.LightningModule):\n"
        "                def __init__(self):\n"
        "                    super().__init__()\n"
        "                    self.w = torch.nn.Parameter(torch.tensor([1.0, -0.5]))\n"
        "                def training_step(self, batch, batch_idx):\n"
        "                    return ((batch[0] * self.w).sum(dim=-1) ** 2).mean()\n"
        "                def configure_optimizers(self):\n"
        "                    return torch.optim.SGD(self.parameters(), lr=0.05)\n"
        "            ds = torch.utils.data.TensorDataset(torch.ones((4, 2), dtype=torch.float32))\n"
        "            loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)\n"
        "            trainer = L.Trainer(\n"
        "                accelerator='cpu',\n"
        "                devices=2,\n"
        "                strategy='ddp',\n"
        "                max_steps=2,\n"
        "                logger=False,\n"
        "                enable_checkpointing=False,\n"
        "                enable_progress_bar=False,\n"
        "                enable_model_summary=False,\n"
        "                num_sanity_val_steps=0,\n"
        "            )\n"
        "            trainer.fit(_TinyMod(), loader)\n"
        "        else:\n"
        "            class _DummyMod:\n"
        "                def named_parameters(self):\n"
        "                    return []\n"
        "            trainer = L.Trainer(accelerator='cpu', devices=2, strategy='ddp', max_steps=2)\n"
        "            trainer.fit(_DummyMod())\n"
        "    finally:\n"
        "        subprocess.Popen = orig_popen\n",
        encoding="utf-8",
    )
    geo_sha, geo_nfiles = tree_digest(str(geo_src))

    ddp_run = exec_env["runs_dir"] / "geo_smoke_2gpu_ddp"
    ddp_run.mkdir(parents=True, exist_ok=True)
    ddp_plan: dict[str, Any] = {
        "schema": "aimip-train-plan v1",
        "model": "archesweather",
        "backend": "geoarches",
        "fme_version": None,
        "trainer_pin": "INRIA/geoarches@test",
        "smoke": True,
        "lora": None,
        "digest": "b" * 64,
        "image_sha256": None,
        "run_dir": str(ddp_run),
        "init": {"mode": "checkpoint", "checkpoint_path": "/ckpt", "checkpoint_sha256": "c" * 64},
        "data": {"train": {"kind": "synthetic"}, "valid": {"kind": "synthetic"}},
        "schedule": {
            "epochs": 2,
            "segment_epochs": 1,
            "batches_per_epoch": 2,
            "batch_size": 2,
            "num_data_workers": 0,
            "checkpoint_every_n_batches": 2,
            "seed": 0,
        },
        "backend_extra": {
            "kind": "mx4",
            "experiment": "aimip_archesweather",
            "geoarches_code_dir": str(geo_src),
            "geoarches_is_override": True,
            "geoarches_tree_sha256": geo_sha,
            "geoarches_tree_files": geo_nfiles,
            "forcing_file": "/f",
            "forcing_stats_file": "/fs",
            "norm_stats_file": "/ns",
        },
        "resources": {
            "site": "levante",
            "gpus_per_node": 2,
            "charged_devices_per_node": 2,
            "nodes": 1,
            "cpus_per_task": 8,
            "exclusive": False,
            "image_variant": "cuda-x86_64",
            "signal_grace_seconds": 60,
        },
    }
    ddp_plan["digest"] = plan_digest(ddp_plan)
    (ddp_run / PLAN_FILE).write_text(json.dumps(ddp_plan), encoding="utf-8")
    (ddp_run / PLAN_FILE).chmod(0o600)

    exp_dir = ddp_run / "train" / "exp"
    overrides = geoarches.build_hydra_overrides(
        ddp_plan,
        data_dir=str(tmp_path / "era5"),
        exp_dir=str(exp_dir),
        start_step=0,
        target_step=2,
        total_steps=4,
    )
    assert "cluster.gpus=2" in overrides
    assert "cluster.batch_size=1" in overrides

    spawn_log = tmp_path / "spawned_workers.jsonl"
    worker_env = geoarches._build_hydra_child_env(os.environ, geoarches_code_dir=str(geo_src))
    pypath_parts = [str(geo_src), str(src_dir)]
    if (shim_dir / "omegaconf.py").is_file():
        pypath_parts.append(str(shim_dir))
    if worker_env.get("PYTHONPATH"):
        for part in worker_env["PYTHONPATH"].split(os.pathsep):
            if part and part not in pypath_parts:
                pypath_parts.append(part)
    worker_env.update(
        {
            "PYTHONPATH": os.pathsep.join(pypath_parts),
            "CUDA_VISIBLE_DEVICES": "",
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(train_exec._free_port()),
            "AIMIP_GEOARCHES_RUN_DIR": str(ddp_run),
            "AIMIP_GEOARCHES_SEGMENT": "1",
            # The child process does not see the monkeypatched allowed roots; allow the test runs dir
            # explicitly so the test does not depend on where the temp directory lives.
            "AIMIP_RUN_ROOTS": str(exec_env["runs_dir"]),
            "TEST_EXPECTED_OVERRIDES": json.dumps(overrides),
            "TEST_EXP_DIR": str(exp_dir),
            "TEST_SPAWN_LOG": str(spawn_log),
        }
    )
    proc = subprocess.run(
        [worker_py, "-B", "-m", "aimip.train_backends.geoarches", "--run-hydra", str(ddp_run), "1", "--", *overrides],
        env=worker_env,
        cwd=str(ddp_run),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    # Lightning's launcher constructed the rank-1 child command WITH `--run-hydra <run_dir> 1 --`.
    assert spawn_log.is_file(), f"No rank-1 worker subprocess spawned; stdout={proc.stdout} stderr={proc.stderr}"
    worker_cmds = [json.loads(ln) for ln in spawn_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(worker_cmds) == 1
    w_argv = worker_cmds[0]
    assert "--run-hydra" in w_argv
    rh_idx = w_argv.index("--run-hydra")
    assert w_argv[rh_idx : rh_idx + 4] == ["--run-hydra", str(ddp_run), "1", "--"]
    assert w_argv[rh_idx + 4 :] == overrides

    # Both rank 0 and rank 1 completed optimizer updates and recorded finite step losses.
    r0_log = ddp_run / "train-state" / "rank-losses" / "rank0.log"
    r1_log = ddp_run / "train-state" / "rank-losses" / "rank1.log"
    assert r0_log.is_file() and r1_log.is_file()
    assert set(train_exec._losses_from_file(str(r0_log))) == {1, 2}
    assert set(train_exec._losses_from_file(str(r1_log))) == {1, 2}
    assert train_exec._ranks_reporting_loss(str(ddp_run), str(ddp_run / "train-state"), max_step=2) == 2

    # Populate S2/S3/S4 records for `smoke_verify` and verify `ranks_reporting_loss == 2` is recorded and enforced.
    with open(ddp_run / "train" / "out.log", "a", encoding="utf-8") as fh:
        fh.write("Step 3: loss=0.2\nStep 4: loss=0.15\n")
    seg_dir = ddp_run / "train-state" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    for seq, s_b, e_b in ((1, 0, 2), (2, 2, 4)):
        (seg_dir / f"8800_{seq}.json").write_text(
            json.dumps(
                {
                    "job_id": "8800",
                    "task_id": str(seq),
                    "seq": seq,
                    "status": "ok",
                    "wall_seconds": 10.0,
                    "ranks": 2,
                    "gpus": ["GPU 0: NVIDIA A100-SXM4-80GB", "GPU 1: NVIDIA A100-SXM4-80GB"],
                    "peak_mem_mib": [8192, 8192],
                    "start_progress": {"epoch": seq - 1, "num_batches_seen": s_b, "current_epoch_num_batches_seen": 0}
                    if s_b
                    else None,
                    "end_progress": {"epoch": seq, "num_batches_seen": e_b, "current_epoch_num_batches_seen": 0},
                }
            ),
            encoding="utf-8",
        )
    (ddp_run / "train-state" / "smoke-s4.json").write_text(
        json.dumps(
            {
                "export_sha256": "d" * 64,
                "export_num_batches_seen": 4,
                "weights": {"tensors_compared": 4, "tensors_changed": 4, "base_parameters_checked": 4},
                "inference": {"ok": True, "steps": 2, "all_finite": True, "executed_matches_export": True},
            }
        ),
        encoding="utf-8",
    )
    ddp_report = train_exec.smoke_verify(str(ddp_run))
    assert ddp_report["passed"] is True
    assert ddp_report["ranks_reporting_loss"] == 2
    assert ddp_report["stages"]["S2_first_segment"]["ranks_reporting_loss"] == 2

    # If rank 1 failed to report a loss, 2-GPU GeoArches smoke fails S2 verification.
    r1_log.unlink()
    ddp_report_missing_r1 = train_exec.smoke_verify(str(ddp_run))
    assert ddp_report_missing_r1["passed"] is False
    assert ddp_report_missing_r1["stages"]["S2_first_segment"]["ranks_reporting_loss"] == 1
    assert ddp_report_missing_r1["stages"]["S2_first_segment"]["result"] == "failed"


def test_mid_epoch_boundary_signal_resumes_next_segment_and_cancel_handles_train_job_id(
    exec_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-epoch graceful signal on an epoch-boundary trainer does not write STOP, `aimip cancel` cancels `train-job.id`, and killed running segments reconcile via `sacct`."""
    import aimip.services.core as core_svc
    from aimip.train_plan import JOBID_FILE

    run_dir = exec_env["runs_dir"] / "epoch_boundary_sig_run"
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(run_dir),
        site=exec_env["site"],
        site_path=str(exec_env["site_path"]),
        epochs=1,
        segment_epochs=1,
        segments=2,
        batch_size=1,
        batches_per_epoch=4,
        n_forward_steps=2,
        lr=1e-4,
        gpus=1,
        nodes=1,
        num_data_workers=0,
        smoke=True,
        registry_path=str(exec_env["registry_path"]),
        playground_dir=str(exec_env["playground_dir"]),
        data_dir=str(exec_env["playground_dir"]),
    )
    write_train_run(plan)
    monkeypatch.setattr(train_exec, "generate_synthetic_data", lambda _p: {"ok": True})
    for split in ("train", "valid"):
        d = pathlib.Path(plan["data"][split]["path"])
        d.mkdir(parents=True, exist_ok=True)
        (d / "data.nc").write_bytes(b"syn")

    def _fake_launch_sig(_plan: dict[str, Any], *, log_tag: str, segment: int = 1) -> dict[str, Any]:
        sd = pathlib.Path(_plan["run_dir"]) / "train-state"
        (sd / "epoch-boundary-signal.json").write_text(
            json.dumps({"epoch": 0, "num_batches_seen": 0, "uncommitted_batches": 2}),
            encoding="utf-8",
        )
        return {"rc": 0, "failed_rank": None, "ranks": 1, "terminated": True, "peak_mem_mib": []}

    monkeypatch.setattr(train_exec, "_launch_ranks", _fake_launch_sig)
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9800")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    assert train_exec.exec_train(str(run_dir)) == 0
    assert not (run_dir / "train-state" / "STOP").exists()
    rec1 = json.loads((run_dir / "train-state" / "segments" / "9800_1.json").read_text(encoding="utf-8"))
    assert rec1["status"] == "interrupted"
    assert rec1["epoch_boundary_signal"] is True

    # `core_svc.cancel` recognizes `train-job.id` on training run directories.
    (run_dir / JOBID_FILE).write_text("9800\n", encoding="utf-8")
    scancel_calls: list[list[str]] = []
    fake_scancel = tmp_path / "scancel"
    fake_scancel.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_scancel.chmod(0o755)
    orig_subp_run = core_svc.subprocess.run

    def _only_intercept_scancel(cmd: Any, **kw: Any) -> Any:
        if list(cmd)[:1] == [str(fake_scancel)]:
            scancel_calls.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return orig_subp_run(cmd, **kw)

    monkeypatch.setattr(core_svc.shutil, "which", lambda name: str(fake_scancel) if name == "scancel" else None)
    monkeypatch.setattr(core_svc.subprocess, "run", _only_intercept_scancel)
    res = core_svc.cancel(str(run_dir))
    assert res["cancelled"] is True
    assert res["attempt_id"] == "9800"
    assert scancel_calls == [[str(fake_scancel), "9800"]]

    # If a segment record was left `running` because Slurm SIGKILL/OOM-killed the coordinator, `train_status` reconciles via `sacct`
    # both when the whole array is listed and when `sacct` lists only the failed/cancelled task with no pending/running remainder.
    rec2_path = run_dir / "train-state" / "segments" / "9800_2.json"
    rec2_path.write_text(
        json.dumps({"job_id": "9800", "task_id": "2", "seq": 2, "status": "running", "started_utc": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    fake_sacct = tmp_path / "sacct"
    fake_sacct.write_text("#!/bin/sh\nprintf '9800_1|COMPLETED\\n9800_2|OUT_OF_MEMORY\\n'\n", encoding="utf-8")
    fake_sacct.chmod(0o755)
    monkeypatch.setattr(train_exec.shutil, "which", lambda name: str(fake_sacct) if name == "sacct" else None)
    assert train_exec.train_status(str(run_dir))["state"] == "interrupted"

    fake_sacct.write_text("#!/bin/sh\nprintf '9800_2|OUT_OF_MEMORY\\n'\n", encoding="utf-8")
    snap_oom = train_exec.train_status(str(run_dir))
    assert snap_oom["state"] == "interrupted"

    fake_sacct.write_text("#!/bin/sh\nprintf '9800_2|CANCELLED by 1000\\n'\n", encoding="utf-8")
    snap_canc = train_exec.train_status(str(run_dir))
    assert snap_canc["state"] == "cancelled"


def test_rocm_host_env_masks_and_whole_array_container_sacct_reconciliation(
    exec_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gpu_env(rocm=True)` honors `AIMIP_HOST_{ROCR,HIP}_VISIBLE_DEVICES`, container `train_status` reconciles from host `sacct.txt` without `sacct`, and partial array cancellation stays `running`/cancellable until the whole array is terminal."""
    import aimip.services.core as core_svc
    from aimip.train_plan import JOBID_FILE

    # 1. `gpu_env(rocm=True)` preserves `AIMIP_HOST_ROCR_VISIBLE_DEVICES` / `AIMIP_HOST_HIP_VISIBLE_DEVICES`.
    rocm_single = train_exec.gpu_env(
        {"AIMIP_HOST_ROCR_VISIBLE_DEVICES": "5", "AIMIP_HOST_HIP_VISIBLE_DEVICES": "5"},
        rocm=True,
    )
    assert rocm_single["ROCR_VISIBLE_DEVICES"] == "5"
    assert "HIP_VISIBLE_DEVICES" not in rocm_single
    rocm_cut = train_exec.gpu_env(
        {"AIMIP_HOST_ROCR_VISIBLE_DEVICES": "4;5;6;7"},
        rocm=True,
        max_devices=2,
    )
    assert rocm_cut["ROCR_VISIBLE_DEVICES"] == "4,5"
    assert rocm_cut["AIMIP_HOST_ROCR_VISIBLE_DEVICES"] == "4;5"
    rocm_empty = train_exec.gpu_env({"AIMIP_HOST_ROCR_VISIBLE_DEVICES": ""}, rocm=True, max_devices=1)
    assert rocm_empty["ROCR_VISIBLE_DEVICES"] == ""

    # 2. 3-segment training array (`segments=3`) with task 1 killed (`running` on disk):
    run_dir = exec_env["runs_dir"] / "array_whole_reconcile"
    plan = build_train_plan(
        model="ace2-era5",
        run_dir=str(run_dir),
        site=exec_env["site"],
        site_path=str(exec_env["site_path"]),
        epochs=2,
        segment_epochs=1,
        segments=3,
        batch_size=1,
        batches_per_epoch=2,
        n_forward_steps=2,
        lr=1e-4,
        gpus=1,
        nodes=1,
        num_data_workers=0,
        smoke=True,
        registry_path=str(exec_env["registry_path"]),
        playground_dir=str(exec_env["playground_dir"]),
        data_dir=str(exec_env["playground_dir"]),
    )
    write_train_run(plan)
    (run_dir / JOBID_FILE).write_text("9911\n", encoding="utf-8")
    seg_dir = run_dir / "train-state" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    (seg_dir / "9911_1.json").write_text(
        json.dumps({"job_id": "9911", "task_id": "1", "seq": 1, "status": "running", "started_utc": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )

    # Container environment with NO `sacct` binary inside image: reads host-written `<run_dir>/sacct.txt`.
    monkeypatch.setattr(train_exec.shutil, "which", lambda _name: None)
    (run_dir / "sacct.txt").write_text(
        "9911_1|CANCELLED by 1000|00:02:00|0:15\n9911_[2-3]|PENDING|00:00:00|0:0\n",
        encoding="utf-8",
    )
    # Tasks 2-3 are still PENDING -> whole array is NOT terminal -> stays `running` and `cancel` still cancels `9911`.
    assert train_exec.train_status(str(run_dir))["state"] == "running"

    real_subp_run = subprocess.run
    fake_scancel = tmp_path / "scancel"
    fake_scancel.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_scancel.chmod(0o755)
    scancel_calls: list[list[str]] = []

    def _only_intercept_scancel_arr(cmd: Any, **kw: Any) -> Any:
        if list(cmd)[:1] == [str(fake_scancel)]:
            scancel_calls.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_subp_run(cmd, **kw)

    monkeypatch.setattr(core_svc.shutil, "which", lambda name: str(fake_scancel) if name == "scancel" else None)
    monkeypatch.setattr(core_svc.subprocess, "run", _only_intercept_scancel_arr)
    res_cancel = core_svc.cancel(str(run_dir))
    assert res_cancel["cancelled"] is True
    assert scancel_calls == [[str(fake_scancel), "9911"]]

    # Once `9911_[2-3]` is also `CANCELLED` in `sacct.txt` (still without `sacct` in container), `train_status` -> `cancelled` and `cancel` refuses.
    (run_dir / "sacct.txt").write_text(
        "9911_1|CANCELLED by 1000|00:02:00|0:15\n9911_[2-3]|CANCELLED by 1000|00:00:00|0:0\n",
        encoding="utf-8",
    )
    assert train_exec.train_status(str(run_dir))["state"] == "cancelled"
    with pytest.raises(ConfigError, match="terminal state"):
        core_svc.cancel(str(run_dir))

    # 3. Partial `sacct` (only task 1 OOM listed, sibling rows 2-3 absent from `sacct`):
    #    Remove `sacct.txt` first so `train_status` cannot fall back to the earlier all-cancelled file.
    (run_dir / "sacct.txt").unlink()
    sacct_marker = tmp_path / "sacct_ran.marker"
    squeue_marker = tmp_path / "squeue_ran.marker"
    fake_sacct = tmp_path / "sacct_partial"
    fake_squeue = tmp_path / "squeue_partial"
    fake_sacct.write_text(
        f"#!/bin/sh\nprintf '1\\n' > '{sacct_marker}'\nprintf '9911_1|OUT_OF_MEMORY|00:02:00|0:125\\n'\n",
        encoding="utf-8",
    )
    fake_squeue.write_text(
        f"#!/bin/sh\nprintf '1\\n' > '{squeue_marker}'\nprintf '9911_[2-3]|PENDING\\n'\n",
        encoding="utf-8",
    )
    fake_sacct.chmod(0o755)
    fake_squeue.chmod(0o755)

    def _which_slurm(name: str) -> str | None:
        return {
            "sacct": str(fake_sacct),
            "squeue": str(fake_squeue),
            "scancel": str(fake_scancel),
        }.get(name)

    monkeypatch.setattr(core_svc.shutil, "which", _which_slurm)

    assert train_exec.train_status(str(run_dir))["state"] == "running"
    assert sacct_marker.is_file() and squeue_marker.is_file()
    scancel_calls.clear()
    res_partial_live = core_svc.cancel(str(run_dir))
    assert res_partial_live["cancelled"] is True
    assert scancel_calls == [[str(fake_scancel), "9911"]]

    # Transient `squeue` RPC error (not `"Invalid job id"`) does NOT confirm empty queue -> stays `running` and cancellable.
    fake_squeue.write_text(
        "#!/bin/sh\necho 'slurm_load_jobs error: Socket timed out' >&2\nexit 1\n",
        encoding="utf-8",
    )
    assert train_exec.train_status(str(run_dir))["state"] == "running"
    scancel_calls.clear()
    assert core_svc.cancel(str(run_dir))["cancelled"] is True
    assert scancel_calls == [[str(fake_scancel), "9911"]]

    # Queue confirmed empty (exit 0, empty stdout) -> `interrupted` and `cancel` refuses terminal state.
    squeue_marker.unlink()
    fake_squeue.write_text(f"#!/bin/sh\nprintf '1\\n' > '{squeue_marker}'\nexit 0\n", encoding="utf-8")
    assert train_exec.train_status(str(run_dir))["state"] == "interrupted"
    assert squeue_marker.is_file()
    with pytest.raises(ConfigError, match="terminal state"):
        core_svc.cancel(str(run_dir))

    # Queue confirmed empty via Slurm post-MinJobAge `"Invalid job id specified"` -> `cancelled` for CANCELLED task 1.
    fake_sacct.write_text("#!/bin/sh\nprintf '9911_1|CANCELLED by 1000|00:02:00|0:15\\n'\n", encoding="utf-8")
    fake_squeue.write_text(
        "#!/bin/sh\necho 'slurm_load_jobs error: Invalid job id specified' >&2\nexit 1\n",
        encoding="utf-8",
    )
    assert train_exec.train_status(str(run_dir))["state"] == "cancelled"

    # Container fallback via host-written `sacct.txt` + `squeue.txt` when `sacct`/`squeue` binaries are absent:
    monkeypatch.setattr(
        core_svc.shutil,
        "which",
        lambda name: str(fake_scancel) if name == "scancel" else None,
    )
    (run_dir / "sacct.txt").write_text("9911_1|OUT_OF_MEMORY|00:02:00|0:125\n", encoding="utf-8")
    (run_dir / "squeue.txt").write_text("# confirmed:9911\n9911_2|PENDING\n", encoding="utf-8")
    assert train_exec.train_status(str(run_dir))["state"] == "running"
    scancel_calls.clear()
    assert core_svc.cancel(str(run_dir))["cancelled"] is True
    assert scancel_calls == [[str(fake_scancel), "9911"]]

    (run_dir / "squeue.txt").write_text("# confirmed:9911\n", encoding="utf-8")
    assert train_exec.train_status(str(run_dir))["state"] == "interrupted"

    # Once the wrapper invalidates a stale `squeue.txt` (on failed/unavailable `squeue`), partial accounting stays active & cancellable.
    (run_dir / "squeue.txt").unlink()
    assert train_exec.train_status(str(run_dir))["state"] == "running"
    scancel_calls.clear()
    assert core_svc.cancel(str(run_dir))["cancelled"] is True
    assert scancel_calls == [[str(fake_scancel), "9911"]]



