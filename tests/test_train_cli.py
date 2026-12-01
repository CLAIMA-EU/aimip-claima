"""End-to-end offline CLI tests for `aimip train ...` (human + `--json`), submit gate isolation,
and console-only guarantees. No GPU and no torch imported at module import time.
"""

from __future__ import annotations

import json
import os
import pathlib
import socket
from types import SimpleNamespace
from typing import Any

import pytest

from aimip.cli import main
from aimip.train_plan import CONFIG_FILE, JOBID_FILE, PLAN_FILE, SCRIPT_FILE, SMOKE_DEFAULTS

from conftest import parse_cli_json, sha256_path


@pytest.fixture
def cli_train_env(
    playground_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Extend `playground_env` with fake training data dirs, a Levante train-site.json, and fake sbatch."""
    monkeypatch.delenv("AIMIP_TRAIN_SITE_CONFIG", raising=False)
    pg_dir: pathlib.Path = playground_env["playground_dir"]
    runs_dir: pathlib.Path = playground_env["runs_dir"]

    train_data = pg_dir / "train_data" / "train"
    valid_data = pg_dir / "train_data" / "valid"
    train_data.mkdir(parents=True)
    valid_data.mkdir(parents=True)
    (train_data / "t01.nc").write_bytes(b"fake-train-nc-01")
    (valid_data / "v01.nc").write_bytes(b"fake-valid-nc-01")

    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    sbatch_log = tmp_path / "sbatch.log"
    fake_sbatch = fakebin / "sbatch"
    fake_sbatch.write_text(
        "#!/bin/bash\n"
        f'echo "$@" >> "{sbatch_log}"\n'
        "echo '543210;levante'\n",
        encoding="utf-8",
    )
    fake_sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fakebin}:{os.environ.get('PATH', '')}")

    site_file = pg_dir / "train-site.json"
    assert (
        main(
            [
                "train",
                "site",
                "init",
                "--preset",
                "levante",
                "--account",
                "proj_gpu",
                "--out",
                str(site_file),
                "--overwrite",
            ]
        )
        == 0
    )
    monkeypatch.setenv("AIMIP_TRAIN_SITE_CONFIG", str(site_file))

    return {
        **playground_env,
        "train_data": train_data,
        "valid_data": valid_data,
        "site_file": site_file,
        "sbatch_log": sbatch_log,
    }


def test_train_site_init_show_and_check_human_and_json(
    cli_train_env: dict[str, Any],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aimip.train_site as train_site_mod

    out_site = tmp_path / "custom-site.json"
    rc = main(
        [
            "train",
            "site",
            "init",
            "--preset",
            "levante",
            "--account",
            "acct_1",
            "--out",
            str(out_site),
            "--json",
        ]
    )
    assert rc == 0
    res = parse_cli_json(capsys.readouterr().out)
    assert res["path"] == str(out_site)
    assert res["profile"]["slurm"]["account"] == "acct_1"

    # `show --json`
    assert main(["train", "site", "show", "--train-site", str(out_site), "--json"]) == 0
    shown = parse_cli_json(capsys.readouterr().out)
    assert shown["profile"]["site"] == "levante"

    # `check` passes on matching x86_64 host
    orig_check = train_site_mod.site_check
    monkeypatch.setattr(train_site_mod, "site_check", lambda doc: orig_check(doc, machine="x86_64"))
    assert main(["train", "site", "check", "--train-site", str(out_site), "--json"]) == 0
    chk_ok = parse_cli_json(capsys.readouterr().out)
    assert chk_ok["ok"] is True

    # `check` fails with rc=1 for LUMI (rocm-x86_64) against assumed CUDA x86_64 image
    lumi_site = tmp_path / "lumi-site.json"
    assert (
        main(
            [
                "train",
                "site",
                "init",
                "--preset",
                "lumi",
                "--account",
                "project_465000001",
                "--out",
                str(lumi_site),
            ]
        )
        == 0
    )
    capsys.readouterr()
    rc_fail = main(["train", "site", "check", "--train-site", str(lumi_site), "--json"])
    assert rc_fail == 1
    chk_fail = parse_cli_json(capsys.readouterr().out)
    assert chk_fail["ok"] is False


def test_train_new_and_smoke_new_human_and_json(
    cli_train_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = cli_train_env["runs_dir"] / "cli_train_new"
    rc = main(
        [
            "train",
            "new",
            "ace2-era5",
            "--data",
            str(cli_train_env["train_data"]),
            "--valid-data",
            str(cli_train_env["valid_data"]),
            "--epochs",
            "3",
            "--segment-epochs",
            "1",
            "--lr",
            "1e-5",
            "--batches-per-epoch",
            "5",
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = parse_cli_json(capsys.readouterr().out)
    assert payload["run_dir"] == str(out_dir)
    assert len(payload["digest"]) == 64
    assert payload["plan"]["schedule"]["epochs"] == 3
    assert payload["plan"]["resources"]["segments"] == 4  # ceil(3/1) + 1
    assert (out_dir / PLAN_FILE).is_file()
    assert (out_dir / CONFIG_FILE).is_file()
    assert (out_dir / SCRIPT_FILE).is_file()

    # Human smoke new (tier 1 synthetic, no --data)
    smoke_dir = cli_train_env["runs_dir"] / "cli_smoke_syn"
    rc_s = main(["train", "smoke", "new", "ace2-era5", "--out", str(smoke_dir)])
    assert rc_s == 0
    out_text = capsys.readouterr().out
    assert "smoke test" in out_text
    assert f"aimip train submit {smoke_dir}" in out_text
    plan = json.loads((smoke_dir / PLAN_FILE).read_text(encoding="utf-8"))
    assert plan["smoke"] is True
    assert plan["data"]["train"]["kind"] == "synthetic"
    assert plan["schedule"]["epochs"] == SMOKE_DEFAULTS["epochs"]
    assert plan["schedule"]["batches_per_epoch"] == SMOKE_DEFAULTS["batches_per_epoch"]
    assert plan["schedule"]["num_data_workers"] == 0

    # Tier 2 smoke new (user-supplied real data)
    smoke_real = cli_train_env["runs_dir"] / "cli_smoke_real"
    rc_r = main(
        [
            "train",
            "smoke",
            "new",
            "ace2-era5",
            "--data",
            str(cli_train_env["train_data"]),
            "--valid-data",
            str(cli_train_env["valid_data"]),
            "--out",
            str(smoke_real),
            "--json",
        ]
    )
    assert rc_r == 0
    real_res = parse_cli_json(capsys.readouterr().out)
    assert real_res["plan"]["data"]["train"]["kind"] == "user"

    # Exclusive whole-node site (JUPITER): accepts --gpus 1 (whole node allocated, 1 of 4 GPUs used),
    # defaults _default_gpus to 1 for 1-GPU backends / non-fme smoke and 4 for fme, and refuses --gpus 5.
    import aimip.train_cli as train_cli_mod
    from aimip.train_site import load_preset

    jup_site = cli_train_env["playground_dir"] / "jupiter-train-site.json"
    assert (
        main(
            [
                "train",
                "site",
                "init",
                "--preset",
                "jupiter",
                "--account",
                "jsc_proj",
                "--out",
                str(jup_site),
            ]
        )
        == 0
    )
    capsys.readouterr()
    jup_doc = load_preset("jupiter")
    jup_doc["slurm"]["account"] = "jsc_proj"
    assert train_cli_mod._default_gpus(SimpleNamespace(gpus=None, model="ace2-era5"), jup_doc, smoke=True) == 4
    assert train_cli_mod._default_gpus(SimpleNamespace(gpus=None, model="dlesym-aimip"), jup_doc, smoke=True) == 1
    assert train_cli_mod._default_gpus(SimpleNamespace(gpus=None, model="archesweather"), jup_doc, smoke=True) == 1
    assert train_cli_mod._default_gpus(SimpleNamespace(gpus=None, model="archesweather"), jup_doc, smoke=False) == 4
    assert train_cli_mod._default_gpus(SimpleNamespace(gpus=None, model="md-1.5"), jup_doc, smoke=False) == 1

    jup_smoke_1gpu = cli_train_env["runs_dir"] / "cli_jup_smoke_1gpu"
    rc_j1 = main(
        [
            "train",
            "smoke",
            "new",
            "ace2-era5",
            "--gpus",
            "1",
            "--train-site",
            str(jup_site),
            "--out",
            str(jup_smoke_1gpu),
        ]
    )
    assert rc_j1 == 0
    j1_card = capsys.readouterr().out
    assert "whole node allocated, 1 of 4 GPUs used" in j1_card
    j1_sbatch = (jup_smoke_1gpu / SCRIPT_FILE).read_text(encoding="utf-8")
    assert "#SBATCH --gres=gpu:4" in j1_sbatch
    assert "#SBATCH --exclusive" in j1_sbatch

    rc_j5 = main(
        [
            "train",
            "smoke",
            "new",
            "ace2-era5",
            "--gpus",
            "5",
            "--train-site",
            str(jup_site),
            "--out",
            str(cli_train_env["runs_dir"] / "cli_jup_smoke_5gpu"),
        ]
    )
    assert rc_j5 == 2
    assert "[1, 4]" in capsys.readouterr().err


def test_train_new_rejects_bad_lora_and_batch_size(
    cli_train_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Deterministic model with --lora -> exit 2
    rc_lora = main(
        [
            "train",
            "new",
            "ace2-era5",
            "--lora",
            "8",
            "--data",
            str(cli_train_env["train_data"]),
            "--valid-data",
            str(cli_train_env["valid_data"]),
            "--epochs",
            "1",
            "--lr",
            "1e-5",
            "--out",
            str(cli_train_env["runs_dir"] / "bad_lora_cli"),
        ]
    )
    assert rc_lora == 2
    assert "LoRA" in capsys.readouterr().err

    # Non-divisible batch size -> exit 2
    rc_bs = main(
        [
            "train",
            "new",
            "ace2-era5",
            "--gpus",
            "4",
            "--batch-size",
            "6",
            "--data",
            str(cli_train_env["train_data"]),
            "--valid-data",
            str(cli_train_env["valid_data"]),
            "--epochs",
            "1",
            "--lr",
            "1e-5",
            "--out",
            str(cli_train_env["runs_dir"] / "bad_bs_cli"),
        ]
    )
    assert rc_bs == 2
    assert "divisible" in capsys.readouterr().err


def test_train_submit_verify_submit_status_and_cross_dir_refusal(
    cli_train_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = cli_train_env["runs_dir"] / "cli_submit_run"
    assert main(["train", "smoke", "new", "ace2-era5", "--out", str(run_dir)]) == 0
    capsys.readouterr()

    # Initial status is "prepared"
    assert main(["train", "status", str(run_dir), "--json"]) == 0
    st0 = parse_cli_json(capsys.readouterr().out)
    assert st0["state"] == "prepared"
    assert st0["job_id"] is None

    # `verify-submit` accepts unmodified script
    assert (
        main(
            [
                "train",
                "verify-submit",
                str(run_dir),
                "--script-path",
                str(run_dir / SCRIPT_FILE),
            ]
        )
        == 0
    )
    assert "TRAIN_VERIFIED " in capsys.readouterr().out

    # `verify-submit` rejects edited script
    edited = run_dir / "edited.sbatch"
    edited.write_text((run_dir / SCRIPT_FILE).read_text(encoding="utf-8") + "echo bad\n", encoding="utf-8")
    assert main(["train", "verify-submit", str(run_dir), "--script-path", str(edited)]) != 0
    capsys.readouterr()
    edited.unlink()

    # Inference `aimip submit` MUST refuse a training directory
    assert main(["submit", str(run_dir)]) == 2
    capsys.readouterr()

    # `train submit` submits via fake sbatch and writes train-job.id
    assert main(["train", "submit", str(run_dir), "--json"]) == 0
    sub = parse_cli_json(capsys.readouterr().out)
    assert sub["job_id"] == "543210"
    assert sub["segments"] == SMOKE_DEFAULTS["segments"]
    assert (run_dir / JOBID_FILE).read_text(encoding="utf-8").strip() == "543210"

    # Double submit is refused
    assert main(["train", "submit", str(run_dir)]) == 2
    capsys.readouterr()

    # Status now reports "submitted"
    assert main(["train", "status", str(run_dir), "--json"]) == 0
    st1 = parse_cli_json(capsys.readouterr().out)
    assert st1["state"] == "submitted"
    assert st1["job_id"] == "543210"

    # Human status prints cleanly
    assert main(["train", "status", str(run_dir)]) == 0
    st_text = capsys.readouterr().out
    assert "543210" in st_text
    assert "submitted" in st_text

    # `train submit` MUST refuse an inference directory
    infer_dir = cli_train_env["runs_dir"] / "cli_infer_dir"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01T00:00:00",
                "--steps",
                "8",
                "--out",
                str(infer_dir),
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "train",
                "verify-submit",
                str(infer_dir),
                "--script-path",
                str(infer_dir / "job.sbatch"),
            ]
        )
        == 2
    )
    capsys.readouterr()
    # `train submit` MUST refuse an inference directory cleanly with exit code 2 (ConfigError, never FileNotFoundError)
    rc_cross = main(["train", "submit", str(infer_dir)])
    assert rc_cross == 2
    assert "train.sbatch" in capsys.readouterr().err
    assert not (infer_dir / JOBID_FILE).exists()

    # Symlinked train.sbatch is also refused cleanly with exit code 2
    os.symlink(infer_dir / "job.sbatch", infer_dir / SCRIPT_FILE)
    rc_sym = main(["train", "submit", str(infer_dir)])
    assert rc_sym == 2
    assert "train.sbatch" in capsys.readouterr().err
    assert not (infer_dir / JOBID_FILE).exists()


def test_train_export_and_smoke_verify_cli(
    cli_train_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aimip.lora as lora_mod
    import aimip.train_exec as train_exec

    run_dir = cli_train_env["runs_dir"] / "cli_export_smoke"
    assert main(["train", "smoke", "new", "ace2-era5", "--out", str(run_dir)]) == 0
    capsys.readouterr()

    ckpt_dir = run_dir / "train" / "training_checkpoints"
    ckpt_dir.mkdir(parents=True)
    best_ckpt = ckpt_dir / "best_ckpt.tar"
    best_ckpt.write_text(json.dumps({"epoch": 2, "num_batches_seen": 10}), encoding="utf-8")

    monkeypatch.setattr(
        train_exec,
        "_torch_load",
        lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf-8")),
    )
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

    assert main(["train", "export", str(run_dir), "--which", "best", "--json"]) == 0
    card = parse_cli_json(capsys.readouterr().out)
    exp_path = pathlib.Path(card["path"])
    assert exp_path.is_file()
    assert card["sha256"] == sha256_path(best_ckpt)
    assert card["epoch"] == 2
    assert card["num_batches_seen"] == 10
    assert pathlib.Path(f"{exp_path}.card.json").is_file()
    assert pathlib.Path(f"{exp_path}.sha256").is_file()

    # Re-exporting identical bytes is idempotent
    first_bytes = exp_path.read_bytes()
    assert main(["train", "export", str(run_dir), "--which", "best"]) == 0
    capsys.readouterr()
    assert exp_path.read_bytes() == first_bytes

    # Changing the source creates a second content-addressed export and keeps the first file's bytes intact
    best_ckpt.write_text(
        json.dumps({"epoch": 3, "num_batches_seen": 15, "optimization": {}}),
        encoding="utf-8",
    )
    assert main(["train", "export", str(run_dir), "--which", "best", "--json"]) == 0
    card2 = parse_cli_json(capsys.readouterr().out)
    exp_path2 = pathlib.Path(card2["path"])
    assert exp_path2 != exp_path
    assert exp_path2.is_file()
    assert card2["sha256"] != card["sha256"]
    assert exp_path.read_bytes() == first_bytes

    # Populate passing smoke records + 10 step losses + smoke-s4.json (with base_parameters_checked) and verify CLI
    seg_dir = run_dir / "train-state" / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    (seg_dir / "7777_1.json").write_text(
        json.dumps(
            {
                "job_id": "7777",
                "task_id": "1",
                "seq": 1,
                "status": "ok",
                "started_utc": "2026-11-26T10:00:00Z",
                "finished_utc": "2026-11-26T10:01:00Z",
                "wall_seconds": 60.0,
                "ranks": 1,
                "gpus": ["GPU 0: NVIDIA A100-SXM4-80GB"],
                "peak_mem_mib": [12288],
                "start_progress": None,
                "end_progress": {"epoch": 1, "num_batches_seen": 5, "current_epoch_num_batches_seen": 0},
            }
        ),
        encoding="utf-8",
    )
    (seg_dir / "7777_2.json").write_text(
        json.dumps(
            {
                "job_id": "7777",
                "task_id": "2",
                "seq": 2,
                "status": "ok",
                "started_utc": "2026-11-26T10:02:00Z",
                "finished_utc": "2026-11-26T10:03:00Z",
                "wall_seconds": 55.0,
                "ranks": 1,
                "gpus": ["GPU 0: NVIDIA A100-SXM4-80GB"],
                "peak_mem_mib": [12288],
                "start_progress": {"epoch": 1, "num_batches_seen": 5, "current_epoch_num_batches_seen": 0},
                "end_progress": {"epoch": 2, "num_batches_seen": 10, "current_epoch_num_batches_seen": 0},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "train" / "out.log").write_text(
        "".join(
            f"Step {step}: {{'batch_loss': {0.55 - 0.01 * step:.4f}, 'lr': 1e-05}}\n"
            for step in range(1, 11)
        ),
        encoding="utf-8",
    )
    (run_dir / "train-state" / "smoke-s4.json").write_text(
        json.dumps(
            {
                "export_sha256": card["sha256"],
                "export_num_batches_seen": 10,
                "weights": {
                    "tensors_compared": 10,
                    "tensors_changed": 4,
                    "base_parameters_checked": 10,
                },
                "inference": {"ok": True, "steps": 8, "all_finite": True, "executed_matches_export": True},
            }
        ),
        encoding="utf-8",
    )

    assert main(["train", "smoke", "verify", str(run_dir), "--json"]) == 0
    rep = parse_cli_json(capsys.readouterr().out)
    assert rep["passed"] is True
    assert rep["stages"]["S4_export_and_inference"]["initial_checkpoint_parameters_verified"] == 10
    assert rep["gpu_model_reported"] == "NVIDIA A100-SXM4-80GB"
    report_raw = (run_dir / "smoke-report.json").read_text(encoding="utf-8")
    # Privacy / public-repo hygiene: no absolute run path, no Slurm job ID, no hostname
    assert str(run_dir) not in report_raw
    assert "7777" not in report_raw
    host = socket.gethostname()
    if host and host not in ("levante", "jupiter", "mn5", "lumi"):
        assert host not in report_raw


def test_training_is_console_only_not_exposed_in_mcp_or_agent() -> None:
    """Owner scope: training must NOT be exposed as an agent or MCP tool."""
    from aimip.agent.tools import AgentTools
    from aimip.mcp_server import McpToolset

    mcp_public = [m for m in dir(McpToolset) if not m.startswith("_")]
    agent_public = [m for m in dir(AgentTools) if not m.startswith("_")]
    assert not any("train" in m.lower() for m in mcp_public), f"MCP leaked train tool: {mcp_public}"
    assert not any("train" in m.lower() for m in agent_public), f"Agent leaked train tool: {agent_public}"


def test_train_smoke_new_lora_cli_accepts_stochastic_and_refuses_deterministic(
    cli_train_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`aimip train smoke new <model> --lora 8[:16]` works on stochastic models and exits 2 on deterministic."""
    import aimip.train_plan as train_plan_mod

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

    lora_dir = cli_train_env["runs_dir"] / "cli_smoke_lora_ok"
    rc = main(
        [
            "train",
            "smoke",
            "new",
            "ace2s-shield-plus",
            "--lora",
            "8:16",
            "--out",
            str(lora_dir),
            "--json",
        ]
    )
    assert rc == 0
    res = parse_cli_json(capsys.readouterr().out)
    assert res["plan"]["smoke"] is True
    assert res["plan"]["model"] == "ace2s-shield-plus"
    assert res["plan"]["lora"]["rank"] == 8
    assert res["plan"]["lora"]["alpha"] == 16.0
    assert (lora_dir / PLAN_FILE).is_file()
    assert (lora_dir / CONFIG_FILE).is_file()
    assert (lora_dir / SCRIPT_FILE).is_file()

    # Deterministic model refuses --lora on smoke new with exit code 2
    bad_dir = cli_train_env["runs_dir"] / "cli_smoke_lora_det"
    rc_bad = main(["train", "smoke", "new", "ace2-era5", "--lora", "8", "--out", str(bad_dir)])
    assert rc_bad == 2
    assert "no native LoRA" in capsys.readouterr().err
    assert not bad_dir.exists()


@pytest.mark.parametrize(
    ("verdict", "rc_expected", "ok_expected"),
    [("bit-identical", 0, True), ("within-noise", 0, True), ("failed", 1, False), ("unaudited", 1, False)],
)
def test_parity_json_exit_status_follows_verdict(monkeypatch, capsys, verdict, rc_expected, ok_expected):
    """`aimip train parity --json` must not report success for a comparison that did not pass."""
    import aimip.train_parity as train_parity_mod

    def fake_run_parity(model, **kwargs):
        return {"model": model, "verdict": verdict, "reason": "test", "table_row": "| row |", "parity_json": "p.json"}

    monkeypatch.setattr(train_parity_mod, "run_parity", fake_run_parity)
    rc = main(["train", "parity", "ace2s", "--json"])
    assert rc == rc_expected
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is ok_expected
    assert doc["result"]["verdict"] == verdict


def test_fetch_reference_failure_exits_nonzero_with_clean_message(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`aimip train parity <model> --fetch-reference` returns non-zero with one clean message (no traceback) on read-only data or network failure."""
    import subprocess
    import sys
    import urllib.error
    import urllib.request
    import aimip.train_parity as train_parity_mod

    src_dir = pathlib.Path(__file__).resolve().parents[1] / "src"
    ro_data = tmp_path / "ro_data"
    ro_data.mkdir()
    ro_data.chmod(0o555)
    try:
        for model in ("dlesym-v0-isccp", "cbottle-3d"):
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(tmp_path),
                "AIMIP_DATA": str(ro_data),
                "LC_ALL": "C",
            }
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    "import sys; sys.path.insert(0, sys.argv[1]); from aimip.cli import main; raise SystemExit(main(sys.argv[2:]))",
                    str(src_dir),
                    "train",
                    "parity",
                    model,
                    "--fetch-reference",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if os.geteuid() != 0:
                assert proc.returncode != 0, f"{model}: expected non-zero exit on read-only AIMIP_DATA"
                assert "Traceback" not in proc.stderr and "Traceback" not in proc.stdout
                assert proc.stderr.strip().startswith("aimip error:")
    finally:
        ro_data.chmod(0o755)

    # Network failure on a writable data dir also frames cleanly via AimipError and returns non-zero (text and --json).
    rw_data = tmp_path / "rw_data"
    rw_data.mkdir()
    monkeypatch.setenv("AIMIP_DATA", str(rw_data))

    def _offline_urlretrieve(*_a: Any, **_kw: Any) -> Any:
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(urllib.request, "urlretrieve", _offline_urlretrieve)
    capsys.readouterr()
    rc_txt = main(["train", "parity", "cbottle-3d", "--fetch-reference"])
    captured_txt = capsys.readouterr()
    assert rc_txt != 0
    assert "Traceback" not in captured_txt.err and "Traceback" not in captured_txt.out
    assert captured_txt.err.strip().startswith("aimip error:")

    rc_json = main(["train", "parity", "cbottle-3d", "--fetch-reference", "--json"])
    captured_json = capsys.readouterr()
    assert rc_json != 0
    assert "Traceback" not in captured_json.err
    err_doc = json.loads(captured_json.out)
    assert err_doc["ok"] is False


def test_train_submit_clears_pending_on_definite_rejection_and_retains_on_rpc_timeout(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_train_env: dict[str, Any],
) -> None:
    """Definite sbatch rejection removes train-job.id allowing retry; ambiguous RPC timeout keeps pending."""
    from aimip.errors import ConfigError, ExecutionError
    from aimip.train_exec import submit_train

    run_dir = cli_train_env["runs_dir"] / "retry_submit_run"
    assert main(["train", "smoke", "new", "ace2-era5", "--out", str(run_dir), "--gpus", "1"]) == 0

    fbin = tmp_path / "sb_bin"
    fbin.mkdir()
    sb = fbin / "sbatch"
    monkeypatch.setenv("PATH", f"{fbin}:/usr/bin:/bin")

    # 1. Definite scheduler rejection clears train-job.id so retry succeeds.
    sb.write_text(
        "#!/bin/sh\necho 'sbatch: error: Batch job submission failed: Invalid qos specification' >&2\nexit 1\n",
        encoding="utf-8",
    )
    sb.chmod(0o755)
    with pytest.raises(ConfigError, match="Invalid qos"):
        submit_train(str(run_dir))
    assert not (run_dir / JOBID_FILE).exists()

    # Retry with working sbatch succeeds on the same run directory.
    sb.write_text("#!/bin/sh\necho 556677\n", encoding="utf-8")
    res = submit_train(str(run_dir))
    assert res["job_id"] == "556677"
    assert (run_dir / JOBID_FILE).read_text(encoding="utf-8").strip() == "556677"

    # 2. Ambiguous exits (RPC timeout, empty stderr, Connection reset by peer, signal kill) ALL keep train-job.id=pending.
    ambiguous_scripts = (
        ("timeout_msg", "#!/bin/sh\necho 'sbatch: error: slurm_receive_msg: Socket timed out on send/recv operation' >&2\nexit 1\n"),
        ("empty_stderr", "#!/bin/sh\nexit 1\n"),
        ("conn_reset", "#!/bin/sh\necho 'sbatch: error: Batch job submission failed: Connection reset by peer' >&2\nexit 1\n"),
        ("sigkill", "#!/bin/sh\nkill -9 $$\n"),
    )
    for tag, script_body in ambiguous_scripts:
        run_amb = cli_train_env["runs_dir"] / f"uncertain_{tag}"
        assert main(["train", "smoke", "new", "ace2-era5", "--out", str(run_amb), "--gpus", "1"]) == 0
        sb.write_text(script_body, encoding="utf-8")
        sb.chmod(0o755)
        with pytest.raises(ExecutionError, match="squeue"):
            submit_train(str(run_amb))
        assert (run_amb / JOBID_FILE).read_text(encoding="utf-8").strip() == "pending"
        with pytest.raises(ConfigError, match="train-job.id exists"):
            submit_train(str(run_amb))

    # 3. Client start failure (`OSError` before RPC) clears train-job.id so retry succeeds after fixing sbatch.
    run_oserr = cli_train_env["runs_dir"] / "oserror_submit_run"
    assert main(["train", "smoke", "new", "ace2-era5", "--out", str(run_oserr), "--gpus", "1"]) == 0
    sb.write_text("not-a-valid-shebang-binary\n", encoding="utf-8")
    sb.chmod(0o755)
    with pytest.raises(ConfigError, match="sbatch failed"):
        submit_train(str(run_oserr))
    assert not (run_oserr / JOBID_FILE).exists()

