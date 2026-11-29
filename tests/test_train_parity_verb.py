"""Offline, torch-free tests for `aimip train parity`."""

from __future__ import annotations

import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aimip import cli, train_parity
from aimip.errors import ConfigError, ExecutionError, ValidationError


REPO_ROOT = Path(__file__).resolve().parents[1]

_OK_DET_FLAGS = {
    "torch_deterministic_algorithms": True,
    "torch_deterministic_warn_only": False,
    "cudnn_benchmark": False,
    "cudnn_deterministic": True,
    "cudnn_allow_tf32": False,
    "cuda_matmul_allow_tf32": False,
    "cublas_workspace_config": ":4096:8",
    "pythonhashseed": "0",
    "omp_num_threads": "1",
}

_WARN_DET_FLAGS = {
    **_OK_DET_FLAGS,
    "torch_deterministic_warn_only": True,
}


def _vec_sha(values: list[float]) -> str:
    return hashlib.sha256(",".join(float(x).hex() for x in values).encode("utf-8")).hexdigest()


def _arm_payload(
    *,
    init_vals: list[float],
    final_vals: list[float],
    losses: list[float],
    buffers: dict[str, list[float]] | None = None,
    frozen_init_vals: list[float] | None = None,
    frozen_final_vals: list[float] | None = None,
    determinism_flags: dict | None = _OK_DET_FLAGS,
) -> dict:
    payload: dict = {
        "initial": {"w": _vec_sha(init_vals)},
        "weights": {"w": {"values": final_vals, "sha256": _vec_sha(final_vals)}},
        "losses": losses,
        "determinism_flags": determinism_flags,
    }
    if buffers is not None:
        payload["buffers"] = {k: {"values": v, "sha256": _vec_sha(v)} for k, v in buffers.items()}
    if frozen_init_vals is not None:
        payload["frozen_initial"] = {"base.w": _vec_sha(frozen_init_vals)}
        f_final = frozen_init_vals if frozen_final_vals is None else frozen_final_vals
        payload["frozen_final"] = {"base.w": {"values": f_final, "sha256": _vec_sha(f_final)}}
    return payload


def _ok_cfg_pair(model: str = "ace2-era5") -> tuple[dict, dict]:
    return (
        {"experiment_dir": "/author/out", "optimization": {"lr": 1e-4}},
        {"experiment_dir": "/aimip/out", "optimization": {"lr": 1e-4}},
    )


def test_train_parity_import_is_torch_free():
    """Verify in a fresh interpreter (unpolluted by earlier pytest modules) that train_parity imports zero torch."""
    src_dir = str(REPO_ROOT / "src")
    probe = (
        f"import sys; sys.path.insert(0, {src_dir!r}); "
        "import aimip.train_parity, aimip.train_cli, aimip.train_exec; "
        "from aimip.train_backends import geoarches; "
        "assert 'torch' not in sys.modules, 'torch imported at module import time'"
    )
    res = subprocess.run([sys.executable, "-I", "-B", "-c", probe], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout


def test_train_references_registry_pins_leaf_keys_and_no_hand_set_verdicts(tmp_path):
    refs = train_parity.load_train_references()
    default_reg = json.loads((REPO_ROOT / "src" / "aimip" / "registry.default.json").read_text(encoding="utf-8"))
    reg_models = {entry["name"] for entry in default_reg["models"]}
    assert reg_models.issubset(set(refs.keys()))
    assert "lora" in refs
    assert refs["lora"]["status"] == "aimip-extension"

    # Static registry never hand-sets bit-identical or within-noise.
    for name, entry in refs.items():
        assert entry["status"] in train_parity.STATIC_REGISTRY_STATUSES
        if name != "lora":
            assert entry["status"] in ("not-yet", "no-public-trainer")
        assert entry["user_keys"], f"{name} must declare leaf user_keys"

    # Staged & reviewed 40-hex pins + archive hashes.
    assert refs["camulator"]["source"]["ref"] == "d0eb9add439f09bd25883f4393296f3266b5876d"
    assert refs["camulator"]["source"]["archive_sha256"] is not None
    assert refs["spherical-dyffusion"]["source"]["ref"] == "a10b3e7f1ae529193537a128c86b531adb45f23b"
    assert refs["spherical-dyffusion"]["source"]["archive_sha256"] is not None
    assert refs["samudra-om4"]["source"]["ref"] == "85474ae697f42a9902f714bfd0a72cf077a53ff9"
    assert refs["samudra-om4"]["source"]["archive_sha256"].startswith("e89997c0")
    assert refs["md-1.5"]["source"]["ref"] == "b077d3bcbf602a6b363d5a9da28cf1dc3583c4fb"
    assert refs["md-1.5"]["source"]["archive_sha256"] is not None
    assert refs["cbottle-3d"]["source"]["ref"] == "f0f519987589cc0b368ab892a1adfb2fb30a5587"
    assert refs["cbottle-3d"]["source"]["archive_sha256"] is not None

    # DLESyM models are 'not-yet' with real public trainer repos.
    assert refs["dlesym-v1.0"]["status"] == "no-public-trainer"
    assert refs["dlesym-v1.1"]["status"] == "not-yet"
    for m in ("dlesym-v1.0", "dlesym-v1.1"):
        assert refs[m]["source"]["repo"] == "NVIDIA/physicsnemo"
        assert refs[m]["source"]["ref"].startswith("1dacf8d6")
    for m in ("dlesym-v0-isccp", "dlesym-aimip"):
        assert refs[m]["status"] == "not-yet"
        assert refs[m]["source"]["repo"] == "AtmosSci-DLESM/DLESyM"
        assert refs[m]["source"]["ref"].startswith("91ffcbe8")

    # Precision keys and hand-set bit-identical status are rejected by registry validator.
    bad_prec = tmp_path / "bad_prec.json"
    bad_prec.write_text(
        json.dumps(
            {
                "schema": train_parity.REFERENCES_SCHEMA,
                "models": {
                    "m": {
                        "source": {"repo": "org/repo", "ref": "a" * 40, "archive_sha256": "b" * 64},
                        "config": {"path": "cfg.yaml", "sha256": "c" * 64},
                        "entry": "python train.py",
                        "user_keys": ["cluster/precision"],
                        "status": "not-yet",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="precision"):
        train_parity.load_train_references(bad_prec)

    bad_status = tmp_path / "bad_status.json"
    bad_status.write_text(
        json.dumps(
            {
                "schema": train_parity.REFERENCES_SCHEMA,
                "models": {
                    "m": {
                        "source": {"repo": "org/repo", "ref": "a" * 40, "archive_sha256": "b" * 64},
                        "config": {"path": "cfg.yaml", "sha256": "c" * 64},
                        "entry": "python train.py",
                        "user_keys": ["exp_dir"],
                        "status": "bit-identical",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="static registry status"):
        train_parity.load_train_references(bad_status)


def test_no_public_trainer_model_is_refused(tmp_path):
    custom_reg = tmp_path / "refs.json"
    custom_reg.write_text(
        json.dumps(
            {
                "schema": train_parity.REFERENCES_SCHEMA,
                "models": {
                    "closed-model": {
                        "source": {"repo": "org/closed", "ref": "none", "archive_sha256": None},
                        "config": {"path": None, "sha256": None},
                        "entry": None,
                        "user_keys": [],
                        "status": "no-public-trainer",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="no public authors' trainer"):
        train_parity.run_parity("closed-model", out_dir=tmp_path, plan_only=True, references_path=custom_reg)


def test_exact_leaf_matching_never_accepts_subtrees_or_precision(tmp_path):
    """listing 'stepper' or 'cluster' must NEVER whitelist 'stepper/loss' or 'cluster/precision'."""
    audit = train_parity.diff_configs(
        {"stepper": {"loss": "MSE"}, "cluster": {"precision": "16-mixed", "batch_size": 4}},
        {"stepper": {"loss": "L1"}, "cluster": {"precision": "32-true", "batch_size": 1}},
        user_keys=["stepper", "cluster", "cluster/batch_size"],
    )
    assert audit["counts"] == {"u": 1, "s": 0, "x": 2}
    bad_keys = sorted(r["key"] for r in audit["unexplained"])
    assert bad_keys == ["cluster/precision", "stepper/loss"]

    # Unexplained config diff aborts before launching trainers.
    called = False

    def _never_called(arm, env, ctx):
        nonlocal called
        called = True
        return {}

    with pytest.raises(ExecutionError, match="Unexplained config differences"):
        train_parity.run_parity(
            "ace2-era5",
            updates=2,
            out_dir=tmp_path,
            machine="test-a100",
            author_cfg_dict={"experiment_dir": "/a", "optimization": {"lr": 1e-4}},
            aimip_cfg_dict={"experiment_dir": "/b", "optimization": {"lr": 2e-4}},
            arm_runner=_never_called,
        )
    assert called is False


def test_missing_audit_gives_unaudited_never_bit_identical(tmp_path):
    """without a config audit, verdict MUST be 'unaudited' and speed-up gate MUST be False."""
    init = [1.0, 2.0]
    final = [0.9, 2.1]

    def runner(arm_name, env, ctx):
        return _arm_payload(init_vals=init, final_vals=final, losses=[0.5, 0.4])

    doc = train_parity.run_parity(
        "ace2-era5",
        updates=2,
        out_dir=tmp_path / "unaudited-out",
        machine="levante-a100-80gb",
        arm_runner=runner,
    )
    assert doc["verdict"] == "unaudited"
    assert doc["audited"] is False
    assert doc["speedup_gate_passed"] is False
    assert train_parity.check_speedup_gate(doc, machine="levante-a100-80gb") is False


def test_null_archive_or_config_hash_fails_closed(tmp_path):
    """null archive_sha256, null config.sha256, or non-40-hex commit fails closed before live run."""
    with pytest.raises(ValidationError, match="archive_sha256|config.sha256|40-hex"):
        train_parity.run_parity("dlesym-v1.1", updates=2, out_dir=tmp_path / "d1", machine="test-a100")

    bad_ref_reg = tmp_path / "bad_ref.json"
    bad_ref_reg.write_text(
        json.dumps(
            {
                "schema": train_parity.REFERENCES_SCHEMA,
                "models": {
                    "short-ref-model": {
                        "source": {"repo": "org/repo", "ref": "deadbeef", "archive_sha256": "a" * 64},
                        "config": {"path": "cfg.yaml", "sha256": "b" * 64},
                        "entry": "python train.py",
                        "user_keys": ["exp_dir"],
                        "status": "not-yet",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="40-hex"):
        train_parity.run_parity(
            "short-ref-model", updates=2, out_dir=tmp_path / "h1", machine="test-a100", references_path=bad_ref_reg
        )

    dummy_cfg = tmp_path / "cfg.yaml"
    dummy_cfg.write_text("x: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="no public authors' trainer"):
        train_parity.run_parity("ace2-eamv3", author_config=str(dummy_cfg), plan_only=True)
    shipped = json.loads((Path(train_parity.__file__).with_name("train_references.json")).read_text(encoding="utf-8"))
    null_cfg = dict(shipped["models"]["ace2-eamv3"], status="not-yet")
    null_reg = tmp_path / "null-config-refs.json"
    null_reg.write_text(json.dumps({**shipped, "models": {"null-config-model": null_cfg}}), encoding="utf-8")
    with pytest.raises(ValidationError, match="fail closed"):
        train_parity.run_parity(
            "null-config-model", author_config=str(dummy_cfg), plan_only=True, references_path=null_reg
        )


def test_deterministic_wrapper_and_env_do_not_mutate_caller(tmp_path):
    sc_path = train_parity.write_deterministic_sitecustomize(tmp_path / "det")
    py_compile.compile(sc_path, doraise=True)
    text = Path(sc_path).read_text(encoding="utf-8")
    assert "use_deterministic_algorithms(True" in text
    assert "are_deterministic_algorithms_enabled" in text
    assert "cudnn.benchmark = False" in text
    assert "cudnn.deterministic = True" in text

    base = {"PYTHONPATH": "/existing/path", "KEEP": "1"}
    env = train_parity.deterministic_env(base, sitecustomize_dir=tmp_path / "det", seed=7, warn_only=False)
    assert base == {"PYTHONPATH": "/existing/path", "KEEP": "1"}
    assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert env["PYTHONHASHSEED"] == "0"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["AIMIP_PARITY_DETERMINISTIC"] == "1"
    assert env["AIMIP_PARITY_SEED"] == "7"
    assert env["AIMIP_PARITY_WARN_ONLY"] == "0"
    assert env["PYTHONPATH"].startswith(str((tmp_path / "det").resolve()) + os.pathsep)


def test_run_parity_bit_identical_buffers_determinism_readback_and_speedup_gate(tmp_path):
    init = [1.0, 2.0, -3.0]
    final = [0.95, 2.05, -2.9]
    losses = [0.5, 0.45, 0.41, 0.38, 0.36]
    a_cfg, o_cfg = _ok_cfg_pair()

    def good_runner(arm_name, env, ctx):
        return _arm_payload(
            init_vals=init,
            final_vals=final,
            losses=losses,
            buffers={"norm.running_mean": [0.1, 0.2]},
        )

    doc = train_parity.run_parity(
        "ace2-era5",
        updates=5,
        out_dir=tmp_path / "parity-ok",
        machine="levante-a100-80gb",
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=good_runner,
    )
    assert doc["verdict"] == "bit-identical"
    assert doc["audited"] is True
    assert doc["deterministic_mode"] is True
    assert doc["determinism_verified"] is True
    assert doc["bit_identical_final_weights"] is True
    assert doc["bit_identical_buffers"] is True
    assert doc["bit_identical_state_dict"] is True
    assert doc["speedup_gate_passed"] is True
    assert doc["deterministic_settings"]["cudnn_allow_tf32"] is False
    assert doc["deterministic_settings"]["OMP_NUM_THREADS"] == "1"
    assert "extra_settings_note" in doc["deterministic_settings"]

    parity_json = tmp_path / "parity-ok" / "parity.json"
    assert train_parity.check_speedup_gate(parity_json, machine="levante-a100-80gb") is True
    assert train_parity.check_speedup_gate(parity_json, machine="mn5-h100") is False

    # Measured status in list_train_references comes from parity.json and sets effective status.
    listed = {r["model"]: r for r in train_parity.list_train_references(parity_dir=tmp_path)}
    assert listed["ace2-era5"]["measured"]["levante-a100-80gb"]["verdict"] == "bit-identical"
    assert listed["ace2-era5"]["status"] == "bit-identical"
    assert listed["ace2-era5"]["static_status"] == "not-yet"

    # Buffer mismatch MUST fail bit-identical even if trainable weights and losses match.
    def bad_buf_runner(arm_name, env, ctx):
        buf = [0.1, 0.2] if arm_name == "aimip" else [0.1, 0.25]
        return _arm_payload(init_vals=init, final_vals=final, losses=losses, buffers={"norm.running_mean": buf})

    buf_fail = train_parity.run_parity(
        "ace2-era5",
        updates=5,
        out_dir=tmp_path / "bad-buf",
        machine="levante-a100-80gb",
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=bad_buf_runner,
    )
    assert buf_fail["verdict"] == "failed"
    assert buf_fail["bit_identical_final_weights"] is True
    assert buf_fail["bit_identical_buffers"] is False
    assert buf_fail["bit_identical_state_dict"] is False
    assert buf_fail["speedup_gate_passed"] is False

    # Unverified determinism flags MUST fail bit-identical even if bits match.
    def bad_det_runner(arm_name, env, ctx):
        flags = _OK_DET_FLAGS if arm_name == "aimip" else {**_OK_DET_FLAGS, "cudnn_benchmark": True}
        return _arm_payload(init_vals=init, final_vals=final, losses=losses, determinism_flags=flags)

    det_fail = train_parity.run_parity(
        "ace2-era5",
        updates=5,
        out_dir=tmp_path / "bad-det",
        machine="levante-a100-80gb",
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=bad_det_runner,
    )
    assert det_fail["verdict"] == "failed"
    assert det_fail["determinism_verified"] is False
    assert det_fail["deterministic_mode"] is False
    assert det_fail["speedup_gate_passed"] is False


def test_run_parity_nondeterministic_op_fallback_within_noise_and_exceeds_spread(tmp_path):
    init = [1.0, 2.0, 3.0]
    a_cfg, o_cfg = _ok_cfg_pair()

    def runner_within_noise(arm_name, env, ctx):
        if env["AIMIP_PARITY_WARN_ONLY"] == "0":
            raise RuntimeError(
                "scatter_add_cuda_kernel does not have a deterministic implementation, "
                "but you set 'torch.use_deterministic_algorithms(True)'."
            )
        rep = ctx["repeat"]
        if arm_name == "aimip" and rep == 1:
            return _arm_payload(init_vals=init, final_vals=[0.9, 2.1, 3.0], losses=[0.5, 0.4], determinism_flags=_WARN_DET_FLAGS)
        if arm_name == "author" and rep == 1:
            return _arm_payload(init_vals=init, final_vals=[0.90002, 2.1, 3.0], losses=[0.50001, 0.4], determinism_flags=_WARN_DET_FLAGS)
        if arm_name == "aimip" and rep == 2:
            return _arm_payload(init_vals=init, final_vals=[0.90010, 2.1, 3.0], losses=[0.50005, 0.4], determinism_flags=_WARN_DET_FLAGS)
        return _arm_payload(init_vals=init, final_vals=[0.90012, 2.1, 3.0], losses=[0.50006, 0.4], determinism_flags=_WARN_DET_FLAGS)

    doc = train_parity.run_parity(
        "ace2-era5",
        updates=2,
        out_dir=tmp_path / "within-noise",
        machine="levante-a100-80gb",
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=runner_within_noise,
    )
    assert doc["verdict"] == "within-noise"
    assert doc["deterministic_mode"] is False
    assert doc["nondeterministic_op"] == "scatter_add_cuda_kernel"
    assert doc["same_arm_spread"]["repeat_pairs_per_arm"] == 1
    assert doc["speedup_gate_passed"] is False

    def runner_exceeds_spread(arm_name, env, ctx):
        if env["AIMIP_PARITY_WARN_ONLY"] == "0":
            raise RuntimeError("aten::scatter_add_ does not have a deterministic implementation")
        rep = ctx["repeat"]
        if arm_name == "aimip" and rep == 1:
            return _arm_payload(init_vals=init, final_vals=[0.9, 2.1, 3.0], losses=[0.5, 0.4], determinism_flags=_WARN_DET_FLAGS)
        if arm_name == "author" and rep == 1:
            return _arm_payload(init_vals=init, final_vals=[0.905, 2.1, 3.0], losses=[0.505, 0.4], determinism_flags=_WARN_DET_FLAGS)
        if arm_name == "aimip" and rep == 2:
            return _arm_payload(init_vals=init, final_vals=[0.90001, 2.1, 3.0], losses=[0.50001, 0.4], determinism_flags=_WARN_DET_FLAGS)
        return _arm_payload(init_vals=init, final_vals=[0.90501, 2.1, 3.0], losses=[0.50501, 0.4], determinism_flags=_WARN_DET_FLAGS)

    bad = train_parity.run_parity(
        "ace2-era5",
        updates=2,
        out_dir=tmp_path / "exceeds-spread",
        machine="levante-a100-80gb",
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=runner_exceeds_spread,
    )
    assert bad["verdict"] == "failed"
    assert bad["nondeterministic_op"] == "aten::scatter_add_"


def test_lora_extension_reproducibility_and_frozen_weight_check(tmp_path):
    init = [0.0, 0.1]
    final = [0.02, 0.13]
    base_w = [5.0, -4.0]
    seen_arms: list[str] = []
    a_cfg, o_cfg = _ok_cfg_pair()

    def lora_runner(arm_name, env, ctx):
        seen_arms.append(arm_name)
        assert ctx["lora"] == "8:16"
        return _arm_payload(
            init_vals=init,
            final_vals=final,
            losses=[0.3, 0.25],
            frozen_init_vals=base_w,
            frozen_final_vals=base_w,
        )

    doc = train_parity.run_parity(
        "ace2-era5",
        updates=2,
        lora="8:16",
        out_dir=tmp_path / "lora-ok",
        machine="levante-a100-80gb",
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=lora_runner,
    )
    assert seen_arms == ["lora_run1", "lora_run2"]
    assert doc["mode"] == "lora-reproducibility"
    assert doc["verdict"] == "bit-identical"
    assert doc["frozen_parameters_verified"] == 1
    assert "(LoRA 8:16)" in doc["table_row"]

    def bad_lora_runner(arm_name, env, ctx):
        return _arm_payload(
            init_vals=init,
            final_vals=final,
            losses=[0.3, 0.25],
            frozen_init_vals=base_w,
            frozen_final_vals=[5.1, -4.0],
        )

    with pytest.raises(ExecutionError, match="Frozen parameter"):
        train_parity.run_parity(
            "ace2-era5",
            updates=2,
            lora="8:16",
            out_dir=tmp_path / "lora-bad",
            machine="levante-a100-80gb",
            author_cfg_dict=a_cfg,
            aimip_cfg_dict=o_cfg,
            arm_runner=bad_lora_runner,
        )


def test_author_config_sha256_mismatch_is_rejected(tmp_path):
    tampered = tmp_path / "ace-train-config.yaml"
    tampered.write_text("not the authors config\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        train_parity.run_parity(
            "ace2-era5",
            author_config=str(tampered),
            out_dir=tmp_path / "out",
            plan_only=True,
        )


def test_update_parity_docs_table_inserts_updates_and_preserves_prose(tmp_path):
    docs_copy = tmp_path / "training-parity.md"
    shutil.copyfile(REPO_ROOT / "docs" / "training-parity.md", docs_copy)
    a_cfg, o_cfg = _ok_cfg_pair()

    init = [1.0, 2.0]
    final = [0.9, 2.1]

    def runner(arm_name, env, ctx):
        return _arm_payload(init_vals=init, final_vals=final, losses=[0.5, 0.4])

    train_parity.run_parity(
        "ace2-era5",
        updates=2,
        out_dir=tmp_path / "r1",
        machine="levante-a100-80gb",
        update_docs=docs_copy,
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=runner,
    )
    train_parity.run_parity(
        "ace2-era5",
        updates=2,
        out_dir=tmp_path / "r2",
        machine="mn5-h100",
        update_docs=docs_copy,
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=runner,
    )
    train_parity.run_parity(
        "ace2-era5",
        updates=5,
        out_dir=tmp_path / "r3",
        machine="levante-a100-80gb",
        update_docs=docs_copy,
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=lambda a, e, c: _arm_payload(
            init_vals=init, final_vals=final, losses=[0.5, 0.4, 0.35, 0.31, 0.29]
        ),
    )

    content = docs_copy.read_text(encoding="utf-8")
    assert "# Same training as the authors" in content
    assert "## Machine parity matrix" in content
    matrix_rows = [
        line
        for line in content.split("## Machine parity matrix", 1)[1].splitlines()
        if line.startswith("| `ace2-era5` |")
    ]
    assert len(matrix_rows) == 2
    lev_row = [r for r in matrix_rows if "`levante-a100-80gb`" in r][0]
    mn5_row = [r for r in matrix_rows if "`mn5-h100`" in r][0]
    assert "| 5 |" in lev_row
    assert "| 2 |" in mn5_row
    assert "0, identical bits" in lev_row


def test_cli_train_parity_list_and_plan_only(tmp_path, capsys):
    rc = cli.main(["train", "parity", "--list", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    rows = payload["result"]["references"]
    assert any(r["model"] == "ace2-era5" and r["status"] == "not-yet" for r in rows)
    assert any(r["model"] == "archesweather" for r in rows)
    assert any(r["model"] == "archesweathergen" for r in rows)
    assert any(r["model"] == "lora" and r["status"] == "aimip-extension" for r in rows)

    out_dir = tmp_path / "cli-plan"
    rc = cli.main(
        [
            "train",
            "parity",
            "archesweather",
            "--plan-only",
            "--updates",
            "5",
            "--machine",
            "levante-a100-80gb",
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    plan_payload = json.loads(capsys.readouterr().out)
    assert plan_payload["ok"] is True
    doc = plan_payload["result"]
    assert doc["model"] == "archesweather"
    assert doc["machine"] == "levante-a100-80gb"
    assert doc["deterministic_settings"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert (out_dir / "parity-plan.json").is_file()


def test_geoarches_author_overrides_audit_against_defaults_and_readback(tmp_path):
    """authors' arm passes exact user_keys only; pred_path/num_training_steps are named (s)."""
    sc_path = Path(train_parity.write_deterministic_sitecustomize(tmp_path / "sc"))
    py_compile.compile(str(sc_path), doraise=True)
    sc_text = sc_path.read_text(encoding="utf-8")
    assert "AIMIP_PARITY_GEOARCHES_LOG" in sc_text
    assert "_parity_read_det_flags" in sc_text

    # Loss parsers round-trip exact float bits.
    expected = [13.69356632232666, 13.712345123291016, 13.855117797851562]
    aimip_log = tmp_path / "out.log"
    aimip_log.write_text(
        "\n".join(f"Step {i}: loss={repr(v)}" for i, v in enumerate(expected, start=1)) + "\n",
        encoding="utf-8",
    )
    author_log = tmp_path / "parity-losses.jsonl"
    author_log.write_text(
        "\n".join(json.dumps({"step": i, "loss": v, "loss_hex": v.hex()}) for i, v in enumerate(expected, start=1))
        + "\n",
        encoding="utf-8",
    )
    assert [x.hex() for x in train_parity._parse_geoarches_aimip_losses(aimip_log, 3)] == [x.hex() for x in expected]
    assert [x.hex() for x in train_parity._parse_geoarches_author_losses(author_log, 3)] == [x.hex() for x in expected]

    # Authors' arm omits num_training_steps and switch_recent_data_after_steps; audit names pred_path=null as (s).
    gen_plan = {
        "model": "archesweathergen",
        "run_dir": "/tmp/run/ours",
        "smoke": True,
        "schedule": {"seed": 0, "batch_size": 1},
        "resources": {"gpus_per_node": 1},
        "backend_extra": {
            "kind": "gen",
            "experiment": "aimip_archesweathergen",
            "forcing_file": "/data/f.nc",
            "forcing_stats_file": "/data/fs.nc",
            "norm_stats_file": "/data/ns.nc",
            "residual_stats_file": "/data/rs.nc",
        },
    }
    author_ov = train_parity._build_geoarches_author_overrides(
        gen_plan,
        data_dir="/tmp/era5",
        exp_dir="/tmp/author/exp",
        run_name="author",
        updates=5,
        init_ckpt_dir="/tmp/init",
        seed_modelstore_dirs=["/tmp/s0", "/tmp/s1", "/tmp/s2", "/tmp/s3"],
    )
    assert not any(x.startswith("module.module.num_training_steps=") for x in author_ov)
    assert not any(x.startswith("dataloader.dataset.switch_recent_data_after_steps=") for x in author_ov)
    assert "dataloader.dataset.pred_path=null" in author_ov

    gen_ref = train_parity.get_train_reference("archesweathergen")
    assert "dataloader/dataset/pred_path" not in gen_ref["user_keys"]
    assert "cluster/precision" not in gen_ref["user_keys"]

    from aimip.train_backends import geoarches

    ours_ov = geoarches.build_hydra_overrides(
        gen_plan,
        data_dir="/tmp/era5",
        exp_dir="/tmp/ours/exp",
        start_step=0,
        target_step=5,
        total_steps=5,
        init_ckpt_dir="/tmp/init",
        seed_modelstore_dirs=["/tmp/s0", "/tmp/s1", "/tmp/s2", "/tmp/s3"],
    )
    audit = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(ours_ov), "author": train_parity._overrides_to_dict(author_ov)},
        user_keys=gen_ref["user_keys"],
        smoke_keys=[
            "module/module/num_training_steps",
            "dataloader/dataset/switch_recent_data_after_steps",
            "dataloader/dataset/pred_path",
        ],
        named_reasons=train_parity._GEOARCHES_NAMED_RECIPE_REASONS,
    )
    assert audit["counts"]["x"] == 0
    named_keys = {d["key"] for d in audit["named_differences"]}
    assert named_keys == {
        "dataloader/dataset/pred_path",
        "dataloader/dataset/switch_recent_data_after_steps",
        "module/module/num_training_steps",
    }

    # Injecting cluster.precision=32-true MUST be flagged as (x) unexplained.
    bad_audit = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(ours_ov + ["cluster.precision=32-true"]), "author": train_parity._overrides_to_dict(author_ov)},
        user_keys=gen_ref["user_keys"],
        smoke_keys=[
            "module/module/num_training_steps",
            "dataloader/dataset/switch_recent_data_after_steps",
            "dataloader/dataset/pred_path",
        ],
    )
    assert bad_audit["counts"]["x"] == 1
    assert bad_audit["unexplained"][0]["key"] == "cluster/precision"


def test_prepare_smoke_data_dispatches_to_backend_smoke_data_not_ace(tmp_path, monkeypatch):
    """Supervisor (1): non-fme parity plans (geoarches) must invoke backend --smoke-data, never fme generate_synthetic_data."""
    import aimip.train_exec as te

    fme_called: list[str] = []
    sub_cmds: list[list[str]] = []

    def _fake_gen(plan):
        fme_called.append(plan["model"])
        return {"ok": True}

    def _fake_run(cmd, **kwargs):
        sub_cmds.append(list(cmd))

        class _R:
            returncode = 0
            stdout = ""
            stderr = ""

        return _R()

    monkeypatch.setattr(te, "generate_synthetic_data", _fake_gen)
    monkeypatch.setattr(te, "_backend_python", lambda plan: "/opt/aimip/venv-emu/bin/python")
    monkeypatch.setattr(train_parity.subprocess, "run", _fake_run)

    geo_dir = tmp_path / "geo-run"
    geo_dir.mkdir()
    assert not (geo_dir / "train-state").exists()
    train_parity._prepare_smoke_data_for_plan(
        {"model": "archesweather", "backend": "geoarches", "run_dir": str(geo_dir)}
    )
    assert (geo_dir / "train-state").is_dir()
    assert fme_called == []
    assert sub_cmds == [["/opt/aimip/venv-emu/bin/python", "-I", "-B", "-m", "aimip.train_exec", "--smoke-data", str(geo_dir)]]

    fme_dir = tmp_path / "ace-run"
    fme_dir.mkdir()
    train_parity._prepare_smoke_data_for_plan(
        {"model": "ace2-era5", "backend": "fme", "run_dir": str(fme_dir)}
    )
    assert fme_called == ["ace2-era5"]
    assert (fme_dir / "train-state" / "smoke-data.json").is_file()


def test_git_unavailable_shim_and_live_audit_precedence(tmp_path, monkeypatch):
    """exit-128 git stub when git is missing, and live audit overrides caller dicts."""
    # 1. When PATH has no git binary, _ensure_git_on_path creates an executable stub returning 128.
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env_a = {"PATH": str(empty_bin)}
    env_b = {"PATH": str(empty_bin)}
    assert train_parity._ensure_git_on_path(tmp_path / "run", env_a) is True
    assert train_parity._ensure_git_on_path(tmp_path / "run", env_b) is True
    assert env_a["PATH"] == env_b["PATH"]
    stub_git = shutil.which("git", path=env_a["PATH"])
    assert stub_git is not None
    res = subprocess.run([stub_git, "rev-parse", "HEAD"], capture_output=True)
    assert res.returncode == 128

    # 2. Live audit always supersedes caller-supplied author_cfg_dict/aimip_cfg_dict.
    fake_live_audit = {
        "diffs": [{"key": "optimization/lr", "classification": "x"}],
        "counts": {"u": 0, "s": 0, "x": 1},
        "unexplained": [{"key": "optimization/lr", "classification": "x"}],
        "named_differences": [],
    }
    monkeypatch.setattr(
        train_parity,
        "_build_geoarches_live_runner",
        lambda *a, **kw: (
            lambda *_x: {},
            fake_live_audit,
            {
                "author_source": "/src",
                "author_config": "/cfg",
                "verified_author_config_sha256": "a" * 64,
                "shared_data_sha256": {},
                "tensordict_compat": False,
            },
        ),
    )
    with pytest.raises(ExecutionError, match="Unexplained config differences"):
        train_parity.run_parity(
            "archesweather",
            updates=2,
            out_dir=tmp_path / "live-wins",
            machine="test-a100",
            author_cfg_dict={"exp_dir": "/a"},
            aimip_cfg_dict={"exp_dir": "/b"},
        )


def test_ace_parity_honours_explicit_author_flags_and_fetch_train_reference(tmp_path):
    """Supervisor (2): explicit --author-source/--author-config are honoured, and fetch_train_reference verifies sha256 & unpacks."""
    import io
    import tarfile

    # 1. Build a small pinned tar.gz archive + custom registry to test fetch_train_reference end-to-end offline.
    cfg_bytes = b"experiment_dir: /results\nmax_epochs: 1\n"
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    arch_path = tmp_path / "ace-pin.tar.gz"
    with tarfile.open(arch_path, "w:gz") as tf:
        ti = tarfile.TarInfo("ace-pin/configs/ace-train-config.yaml")
        ti.size = len(cfg_bytes)
        tf.addfile(ti, io.BytesIO(cfg_bytes))
        ti2 = tarfile.TarInfo("ace-pin/fme/__init__.py")
        ti2.size = 0
        tf.addfile(ti2, io.BytesIO(b""))
    arch_sha = hashlib.sha256(arch_path.read_bytes()).hexdigest()

    custom_reg = tmp_path / "refs.json"
    custom_reg.write_text(
        json.dumps(
            {
                "schema": train_parity.REFERENCES_SCHEMA,
                "models": {
                    "ace2-era5": {
                        "source": {"repo": "ai2cm/ace", "ref": "a" * 40, "archive_sha256": arch_sha},
                        "config": {"path": "configs/ace-train-config.yaml", "sha256": cfg_sha},
                        "entry": "python -m fme.ace.train {config}",
                        "user_keys": ["experiment_dir"],
                        "status": "not-yet",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    data_root = tmp_path / "data"
    receipt = train_parity.fetch_train_reference(
        "ace2-era5",
        data_dir=data_root,
        archive_path=arch_path,
        references_path=custom_reg,
    )
    assert Path(receipt["source_dir"]).is_dir()
    assert Path(receipt["config_path"]).is_file()
    assert (data_root / "train-references" / "ace2-era5" / "reference-receipt.json").is_file()

    # Auto-discovery from $AIMIP_DATA/train-references/<model>/source works without explicit flags.
    ref = train_parity.get_train_reference("ace2-era5", path=custom_reg)
    src_auto, cfg_auto = train_parity._resolve_author_source_and_config(
        "ace2-era5", ref, author_source=None, author_config=None, data_dir=data_root
    )
    assert src_auto == Path(receipt["source_dir"]).resolve()
    assert cfg_auto == Path(receipt["config_path"]).resolve()

    # Explicit --author-source and --author-config are honoured directly.
    explicit_cfg = tmp_path / "explicit.yaml"
    explicit_cfg.write_bytes(cfg_bytes)
    src_exp, cfg_exp = train_parity._resolve_author_source_and_config(
        "ace2-era5", ref, author_source=receipt["source_dir"], author_config=str(explicit_cfg)
    )
    assert src_exp == Path(receipt["source_dir"]).resolve()
    assert cfg_exp == explicit_cfg.resolve()

    # Tampered archive SHA-256 is refused.
    bad_arch = tmp_path / "tampered.tar.gz"
    bad_arch.write_bytes(b"corrupt")
    with pytest.raises(ValidationError, match="archive SHA-256 mismatch"):
        train_parity.fetch_train_reference(
            "ace2-era5", data_dir=data_root, archive_path=bad_arch, references_path=custom_reg
        )

    # train_exec._fme_rank honors AIMIP_PARITY_DETERMINISTIC and records determinism_flags.
    import inspect
    from aimip import train_exec

    fme_rank_src = inspect.getsource(train_exec._fme_rank)
    assert "AIMIP_PARITY_DETERMINISTIC" in fme_rank_src
    assert "read_torch_determinism_flags" in fme_rank_src


def test_fme_observer_wrapper_is_signature_agnostic_across_call_shapes(tmp_path, caplog):
    """Supervisor (ace2-era5 29330199): observer passes through positional, keyword, NullOptimization, and omitted optimization."""
    import logging
    from types import ModuleType, SimpleNamespace

    class _FakeNullOpt:
        pass

    class _FakeRealOpt:
        pass

    class _FakeStepper:
        def __init__(self):
            self.calls = []

        def train_on_batch(self, data, optimization=None, **kwargs):
            self.calls.append((data, optimization, kwargs))
            return SimpleNamespace(get_metrics=lambda: {"loss": data})

    # 1. Compile the ENTIRE generated `sitecustomize.py` and extract `_fme_observe_losses` via AST.
    import ast
    import textwrap

    sc_path = Path(train_parity.write_deterministic_sitecustomize(tmp_path / "sc"))
    sc_text = sc_path.read_text(encoding="utf-8")
    compile(sc_text, str(sc_path), "exec")
    sc_tree = ast.parse(sc_text, filename=str(sc_path))
    fn_node = next(
        n for n in ast.walk(sc_tree) if isinstance(n, ast.FunctionDef) and n.name == "_fme_observe_losses"
    )
    fn_src = textwrap.dedent("\n".join(sc_text.splitlines()[fn_node.lineno - 1 : fn_node.end_lineno]))
    ns = {"_NullOpt": _FakeNullOpt, "_logging": logging, "_json": json}
    exec(compile(fn_src, str(sc_path), "exec"), ns)

    stepper = _FakeStepper()
    ns["_fme_observe_losses"](stepper)
    with caplog.at_level(logging.INFO):
        stepper.train_on_batch(99.0)                                    # omitted optimization (_log_first_batch_metrics)
        stepper.train_on_batch(88.0, _FakeNullOpt())                    # positional NullOptimization
        stepper.train_on_batch(77.0, optimization=_FakeNullOpt())       # keyword NullOptimization
        stepper.train_on_batch(1.25, _FakeRealOpt())                    # positional real optimizer -> step 1
        stepper.train_on_batch(0.75, optimization=_FakeRealOpt())       # keyword real optimizer -> step 2
        stepper.train_on_batch(data=0.5, optimization=_FakeRealOpt())   # all-keyword real optimizer -> step 3
    assert len(stepper.calls) == 6
    out_log = tmp_path / "author.log"
    out_log.write_text(caplog.text, encoding="utf-8")
    assert train_parity._parse_fme_smoke_losses(out_log, 3) == [1.25, 0.75, 0.5]

    # 2. Test `aimip.train_exec.observe_smoke_batch_losses` with the exact same call shapes.
    from aimip import train_exec

    fake_opt_mod = ModuleType("fme.core.optimization")
    fake_opt_mod.NullOptimization = _FakeNullOpt
    fake_core_mod = ModuleType("fme.core")
    fake_core_mod.optimization = fake_opt_mod
    fake_fme_mod = ModuleType("fme")
    fake_fme_mod.core = fake_core_mod

    saved = {k: sys.modules.get(k) for k in ("fme", "fme.core", "fme.core.optimization")}
    try:
        sys.modules["fme"] = fake_fme_mod
        sys.modules["fme.core"] = fake_core_mod
        sys.modules["fme.core.optimization"] = fake_opt_mod
        caplog.clear()
        stepper2 = _FakeStepper()
        train_exec.observe_smoke_batch_losses(stepper2)
        with caplog.at_level(logging.INFO):
            stepper2.train_on_batch(99.0)
            stepper2.train_on_batch(88.0, optimization=_FakeNullOpt())
            stepper2.train_on_batch(2.5, _FakeRealOpt())
            stepper2.train_on_batch(1.5, optimization=_FakeRealOpt())
        out_log2 = tmp_path / "aimip.log"
        out_log2.write_text(caplog.text, encoding="utf-8")
        assert train_parity._parse_fme_smoke_losses(out_log2, 2) == [2.5, 1.5]
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_cudnn_lock_release_pin_and_author_geoarches_modelstore(tmp_path):
    """Supervisor pv4 fixes: (1) cudnn.benchmark lock; (2) nested --out mkdir; (3) HiRO release-package pin; (4) AW-Gen own author modelstore."""
    # (1) _lock_cudnn_determinism keeps benchmark=False & deterministic=True even if trainer flips them back.
    class _FakeCudnn:
        benchmark = True
        deterministic = False
        allow_tf32 = True

    c = _FakeCudnn()
    train_parity._lock_cudnn_determinism(c)
    assert c.benchmark is False
    assert c.deterministic is True
    assert c.allow_tf32 is False
    c.benchmark = True
    c.deterministic = False
    assert c.benchmark is False
    assert c.deterministic is True

    # (2) Nested non-existent --out directory is created automatically.
    nested_out = tmp_path / "nonexistent" / "pv4" / "ace2s-shield-plus"
    assert not nested_out.exists()
    a_cfg, o_cfg = _ok_cfg_pair()
    doc = train_parity.run_parity(
        "ace2-era5",
        updates=2,
        out_dir=nested_out,
        machine="levante-a100",
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=lambda _a, _e, _c: _arm_payload(init_vals=[1.0], final_vals=[0.9], losses=[0.5, 0.4]),
    )
    assert nested_out.is_dir()
    assert doc["verdict"] == "bit-identical"

    # (3) Released-package pin (hiro-acev2 -> fme==2026.10.0) verified by dist-info + tree sha256.
    hiro_ref = train_parity.get_train_reference("hiro-acev2")
    assert hiro_ref["source"]["pin_kind"] == "release-package"
    train_parity._require_pinned_reference_for_run("hiro-acev2", hiro_ref)

    ov = tmp_path / "overlay-fme-2026.10.0"
    (ov / "fme-2026.10.0.dist-info").mkdir(parents=True)
    (ov / "fme-2026.10.0.dist-info" / "METADATA").write_text("Name: fme\nVersion: 2026.10.0\n", encoding="utf-8")
    (ov / "fme").mkdir()
    (ov / "fme" / "__init__.py").write_text("__version__ = '2026.10.0'\n", encoding="utf-8")
    pin = train_parity.fingerprint_release_package_overlay(ov, package_name="fme", package_version="2026.10.0")
    assert pin["label"] == "authors' release, not commit"
    assert pin["file_count"] == 2
    assert len(pin["tree_sha256"]) == 64

    with pytest.raises(ValidationError, match="missing expected"):
        train_parity.fingerprint_release_package_overlay(ov, package_name="fme", package_version="2026.5.1")

    row = train_parity.format_parity_table_row({**doc, "train_reference": hiro_ref, "pin_label": pin["label"]})
    assert "authors' release, not commit" in row

    # (4) _stage_author_geoarches_modelstore stages an independent modelstore with exact aimip-archesweather-m-seed0..3 names.
    ours_ms = tmp_path / "ours" / "train" / "modelstore"
    (ours_ms / "init-ckpt" / "checkpoints").mkdir(parents=True)
    (ours_ms / "init-ckpt" / "checkpoints" / "checkpoint.ckpt").write_bytes(b"init-bytes")
    seed_names = [f"aimip-archesweather-m-seed{i}" for i in range(4)]
    for sname in seed_names:
        (ours_ms / sname / "checkpoints").mkdir(parents=True)
        (ours_ms / sname / "config.yaml").write_text(f"seed: {sname}\n", encoding="utf-8")
        (ours_ms / sname / "checkpoints" / "checkpoint.ckpt").write_bytes(f"ckpt-{sname}".encode())

    auth_ms = tmp_path / "author" / "modelstore"
    auth_init, auth_seeds = train_parity._stage_author_geoarches_modelstore(ours_ms, auth_ms, seed_names)
    assert Path(auth_init) == auth_ms / "init-ckpt"
    assert len(auth_seeds) == 4
    for sname, sdir in zip(seed_names, auth_seeds):
        assert Path(sdir) == auth_ms / sname
        assert (Path(sdir) / "config.yaml").read_text(encoding="utf-8") == f"seed: {sname}\n"
        assert (Path(sdir) / "checkpoints" / "checkpoint.ckpt").read_bytes() == f"ckpt-{sname}".encode()


def test_bit_identical_weights_verdict_registry_status_and_next_models(tmp_path):
    """Supervisor 6fe5841: distinct bit-identical-weights verdict, registry status from measured verdict, and ace2-som/ace2-shield/samudrace-cm4."""
    from aimip.train_backends import fme_coupled

    # 1. ace2-era5 carries the source-proven reported_loss_diff_cause in train_references.json.
    era5_ref = train_parity.get_train_reference("ace2-era5")
    cause = era5_ref["reported_loss_diff_cause"]
    assert train_parity._is_valid_loss_diff_cause(cause)
    assert any("fme/core/loss.py:527-530" in s for s in cause["author_source_lines"])
    assert any("fme/core/loss.py:52-75" in s for s in cause["aimip_source_lines"])
    assert any("single_module.py:1661" in s for s in cause["aimip_source_lines"])

    # 2. Distinct verdict 'bit-identical-weights': weights + buffers identical, loss diff <= 1e-6 WITH source-named cause.
    a_cfg, o_cfg = _ok_cfg_pair()

    def _loss_ulp_runner(arm_name, env, ctx):
        losses = [1.0, 0.9] if arm_name == "author" else [1.0 + 1.0e-7, 0.9]
        return _arm_payload(init_vals=[1.0, 2.0], final_vals=[0.95, 1.95], losses=losses, buffers={"b": [0.1]})

    out_biw = tmp_path / "biw"
    doc = train_parity.run_parity(
        "ace2-era5",
        updates=2,
        out_dir=out_biw,
        machine="levante-a100-80gb",
        author_cfg_dict=a_cfg,
        aimip_cfg_dict=o_cfg,
        arm_runner=_loss_ulp_runner,
    )
    assert doc["verdict"] == "bit-identical-weights"
    assert doc["bit_identical_final_weights"] is True
    assert doc["bit_identical_buffers"] is True
    assert doc["exact_logged_losses"] is False
    assert doc["reported_loss_diff_cause"] == cause
    assert doc["train_reference"]["status"] == "bit-identical-weights"
    # 'bit-identical' itself (and speedup gate) is NOT relaxed!
    assert doc["speedup_gate_passed"] is False
    assert train_parity.check_speedup_gate(doc, machine="levante-a100-80gb") is False

    # Registry status in list_train_references takes the measured verdict 'bit-identical-weights'.
    listed = {r["model"]: r for r in train_parity.list_train_references(parity_dir=out_biw)}
    assert listed["ace2-era5"]["status"] == "bit-identical-weights"
    assert listed["ace2-era5"]["static_status"] == "not-yet"
    assert listed["ace2-era5"]["measured"]["levante-a100-80gb"]["verdict"] == "bit-identical-weights"

    # 3. Fail closed: WITHOUT source-named cause, identical weights + 1e-7 loss diff MUST still fail.
    audit = train_parity.diff_configs(a_cfg, o_cfg, user_keys=era5_ref["user_keys"])
    ours_arm = _loss_ulp_runner("aimip", {}, {})
    auth_arm = _loss_ulp_runner("author", {}, {})
    no_cause = train_parity.compare_parity_arms(
        ours_arm, auth_arm, updates=2, config_audit=audit, deterministic_mode=True, reported_loss_diff_cause=None
    )
    assert no_cause["verdict"] == "failed"

    # 4. Fail closed: loss diff > 1e-6 MUST fail even with a valid cause.
    big_loss_ours = _arm_payload(
        init_vals=[1.0, 2.0], final_vals=[0.95, 1.95], losses=[1.0 + 2.0e-6, 0.9], buffers={"b": [0.1]}
    )
    too_big = train_parity.compare_parity_arms(
        big_loss_ours, auth_arm, updates=2, config_audit=audit, deterministic_mode=True, reported_loss_diff_cause=cause
    )
    assert too_big["verdict"] == "failed"

    # 5. Fail closed: buffer mismatch MUST fail even with identical weights + tiny loss diff + valid cause.
    bad_buf_ours = _arm_payload(
        init_vals=[1.0, 2.0], final_vals=[0.95, 1.95], losses=[1.0 + 1.0e-7, 0.9], buffers={"b": [0.2]}
    )
    bad_buf = train_parity.compare_parity_arms(
        bad_buf_ours, auth_arm, updates=2, config_audit=audit, deterministic_mode=True, reported_loss_diff_cause=cause
    )
    assert bad_buf["verdict"] == "failed"

    # 6. Provenance of ace2-som, ace2-shield, and samudrace-cm4: never fake mismatched 4ca6589b baselines.
    som_ref = train_parity.get_train_reference("ace2-som")
    assert som_ref["source"]["ref"] == "af79580d046e68f5271f4a297a56939952a5bcde"
    assert som_ref["source"]["archive_sha256"] == "87f55d2770fae9cf185cad6215932656b4f2a8d683837d0e66eff28a482564ec"
    assert som_ref["config"]["path"] == "ACE2-SOM-experiments/base-config-multi-climate.yaml"
    assert som_ref["status"] == "not-yet"
    train_parity._require_pinned_reference_for_run("ace2-som", som_ref)

    shield_ref = train_parity.get_train_reference("ace2-shield")
    assert shield_ref["source"]["ref"] == "c8336903ecc6651fb304f36e19fda4a2b37e4aea"
    assert shield_ref["source"]["archive_sha256"] == "5f28af87d3692b137aeed60552d5e6fdcaa4315f1159e8007e2f9889feeb2efe"
    assert shield_ref["config"]["path"] == "experiments/training-shield-amip/base-config.yaml"
    assert shield_ref["status"] == "not-yet"
    train_parity._require_pinned_reference_for_run("ace2-shield", shield_ref)

    cm4_ref = train_parity.get_train_reference("samudrace-cm4")
    assert cm4_ref["source"]["ref"] == "1beed63512e307ef4c66b579eedc940e196451a1"
    assert cm4_ref["config"]["path"] is None
    assert cm4_ref["status"] == "no-public-trainer"

    # Verify fme_coupled.configure emits the verified cm4-piControl finetune recipe.
    cfg = {
        "optimization": {"optimizer_type": "AdamW", "lr": 1e-5, "enable_automatic_mixed_precision": False},
        "train_loader": {"dataset": {}, "batch_size": 1, "num_data_workers": 0, "sample_with_replacement": 5},
        "validation_loader": {"dataset": {}, "batch_size": 1, "num_data_workers": 0, "sample_with_replacement": 1},
    }
    plan = {
        "model": "samudrace-cm4",
        "fme_version": "2026.5.1",
        "smoke": True,
        "init": {"mode": "checkpoint", "checkpoint_path": "/ckpt/cm4.tar"},
        "schedule": {"n_forward_steps": 2, "loss": "MSE", "epochs": 1},
        "resources": {"nodes": 1, "gpus_per_node": 1},
        "data": {
            "train": {"path": "/tmp/tr", "file_pattern": "*.nc", "engine": "netcdf4"},
            "valid": {"path": "/tmp/va", "file_pattern": "*.nc", "engine": "netcdf4"},
        },
        "backend_extra": {"stepper": {"ocean": {}, "atmosphere": {}}, "inline_start_indices": [0]},
    }
    fme_coupled.configure(cfg, plan)
    assert cfg["ema"] == {"decay": 0.999}
    assert cfg["validate_using_ema"] is True
    assert cfg["optimization"]["use_gradient_accumulation"] is True
    assert cfg["optimization"]["kwargs"] == {"fused": True, "weight_decay": 0.01}
    assert cfg["optimization"]["scheduler"] == {"type": "CosineAnnealingLR"}
    assert cfg["stepper_training"]["ocean"]["loss_contributions"] == {"n_steps": 4, "weight": 1.0}
    assert cfg["stepper_training"]["atmosphere"]["loss_contributions"] == {"n_steps": 2, "weight": 1.0}
    assert len(cfg["stepper_training"]["atmosphere"]["loss"]["weights"]) == 17


def test_legacy_2024_fme_layout_and_author_python_flag(tmp_path):
    """Support both modern <repo>/fme/ and 2024 <repo>/fme/fme/ layouts plus --author-python."""
    modern = tmp_path / "ace-modern"
    (modern / "fme").mkdir(parents=True)
    (modern / "fme" / "__init__.py").write_text("", encoding="utf-8")
    root, is_legacy = train_parity._resolve_fme_pythonpath(modern, model="ace2-era5")
    assert root == modern
    assert is_legacy is False

    legacy = tmp_path / "ace-2024"
    (legacy / "fme" / "fme").mkdir(parents=True)
    (legacy / "fme" / "fme" / "__init__.py").write_text("", encoding="utf-8")
    root2, is_legacy2 = train_parity._resolve_fme_pythonpath(legacy, model="ace2-shield")
    assert root2 == legacy / "fme"
    assert is_legacy2 is True

    empty = tmp_path / "ace-empty"
    empty.mkdir()
    with pytest.raises(ConfigError, match="fme/fme/__init__.py"):
        train_parity._resolve_fme_pythonpath(empty, model="ace2-som")

    # CLI accepts --author-python alongside --author-source / --author-config.
    parser = cli.build_parser()
    ns = parser.parse_args(
        [
            "train",
            "parity",
            "ace2-shield",
            "--plan-only",
            "--author-source",
            str(legacy),
            "--author-python",
            "/opt/venv-fme-2024/bin/python",
        ]
    )
    assert ns.author_python == "/opt/venv-fme-2024/bin/python"

    # Cross-PyTorch runtime differences (e.g. torch 2.9 vs 2.4.1) are recorded honestly, never hidden.
    a_cfg, o_cfg = _ok_cfg_pair()
    audit = train_parity.diff_configs(a_cfg, o_cfg, user_keys=train_parity.get_train_reference("ace2-shield")["user_keys"])
    ours_arm = {
        **_arm_payload(init_vals=[1.0], final_vals=[0.9], losses=[0.5, 0.4]),
        "runtime": {"torch_version": "2.9.0", "cuda_version": "13.0", "numpy_version": "2.5.3", "fme_version": "2026.5.1"},
    }
    auth_arm = {
        **_arm_payload(init_vals=[1.0], final_vals=[0.9], losses=[0.5, 0.4]),
        "runtime": {"torch_version": "2.4.1+cu121", "cuda_version": "12.1", "numpy_version": "1.26.4", "fme_version": "0.1.0"},
    }
    cmp_rt = train_parity.compare_parity_arms(ours_arm, auth_arm, updates=2, config_audit=audit, deterministic_mode=True)
    assert cmp_rt["arm_runtime"]["aimip"]["torch_version"] == "2.9.0"
    assert cmp_rt["arm_runtime"]["author"]["torch_version"] == "2.4.1+cu121"
    assert any(d["key"] == "torch_version" for d in cmp_rt["environment_differences"])
    assert "torch aimip=2.9.0 vs author=2.4.1+cu121" in cmp_rt["reason"]


def test_partner_kit_script_syntax_and_parity_flag():
    script = REPO_ROOT / "install" / "train-partner.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    text = script.read_text(encoding="utf-8")
    assert "--parity" in text
    assert "train parity" in text


def test_archesclimate_ssp_reference_and_parity_override_audit(tmp_path):
    """archesclimate-ssp reference pins main_hydra.py + deterministic YAML and audits all overrides."""
    from aimip.train_backends import arches

    ac_ref = train_parity.get_train_reference("archesclimate-ssp")
    assert ac_ref["entry"] == "python main_hydra.py module=archesclimate-ssp-deterministic cluster=external"
    assert ac_ref["config"]["path"] == "configs/module/archesclimate-ssp-deterministic.yaml"
    assert ac_ref["config"]["sha256"] == "e5f0a4048f97181dfb28a1bad5f619c9eda39c02fd04b9a196bced0cb4d4a25d"
    assert "compile" not in ac_ref["user_keys"]
    assert "warmstart_strict" not in ac_ref["user_keys"]
    assert "cluster/precision" not in ac_ref["user_keys"]
    assert "module/module/name" in ac_ref["user_keys"]

    plan = {
        "model": "archesclimate-ssp",
        "run_dir": str(tmp_path / "ours"),
        "smoke": True,
        "schedule": {"seed": 0, "batch_size": 1, "epochs": 1, "segment_epochs": 1, "batches_per_epoch": 5, "num_data_workers": 1},
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "backend_extra": {
            "module_config": "archesclimate-ssp-deterministic",
            "cluster_config": "external",
            "data_root": "/data/aimip",
            "reference_dir": "/data/aimip/models/archesclimate-ssp/reference_data",
        },
    }
    ours_ov = arches.build_hydra_overrides(
        plan,
        memmap_dir="/tmp/syn/memmaps",
        exp_dir="/tmp/ours/exp",
        start_step=0,
        target_step=5,
        total_steps=5,
        warmstart_ckpt="/tmp/ours/warmstart.ckpt",
    )
    author_ov = train_parity._build_arches_author_overrides(
        plan,
        memmap_dir="/tmp/syn/memmaps",
        exp_dir="/tmp/author/exp",
        run_name="author",
        updates=5,
        warmstart_ckpt="/tmp/author/warmstart.ckpt",
    )
    smoke_keys = ["compile", "warmstart_strict", "module/module/num_training_steps"]
    audit = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(ours_ov), "author": train_parity._overrides_to_dict(author_ov)},
        user_keys=ac_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._ARCHES_NAMED_RECIPE_REASONS,
    )
    assert audit["counts"]["x"] == 0
    assert {d["key"] for d in audit["named_differences"]} == {"compile", "warmstart_strict"}

    arm_diff = train_parity.diff_configs(
        train_parity._overrides_to_dict(author_ov),
        train_parity._overrides_to_dict(ours_ov),
        user_keys=ac_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._ARCHES_NAMED_RECIPE_REASONS,
    )
    assert arm_diff["counts"]["x"] == 0

    # Injecting precision override MUST be flagged as unexplained (x).
    bad = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(ours_ov + ["cluster.precision=32-true"]), "author": train_parity._overrides_to_dict(author_ov)},
        user_keys=ac_ref["user_keys"],
        smoke_keys=smoke_keys,
    )
    assert bad["counts"]["x"] == 1
    assert bad["unexplained"][0]["key"] == "cluster/precision"

    # Parity sitecustomize includes the ArchesClimate-SSP author observer hook.
    sc_dir = tmp_path / "sc"
    train_parity.write_deterministic_sitecustomize(sc_dir)
    sc_text = (sc_dir / "sitecustomize.py").read_text(encoding="utf-8")
    assert "AIMIP_PARITY_ARCHES_LOG" in sc_text
    assert "_ParityArchesCallback" in sc_text


def test_legacy_fme_sample_cap_bounds_both_arms_to_exact_updates():
    """2024 fme 0.1.0 lacks sample_with_replacement; both arms cap dataset.subset to exact updates*batch_size."""
    ours_yaml = {
        "train_loader": {
            "dataset": {"data_path": "/tmp/train", "engine": "netcdf4", "file_pattern": "*.nc"},
            "batch_size": 1,
            "num_data_workers": 0,
            "sample_with_replacement": 5,
        },
        "validation_loader": {
            "dataset": {"data_path": "/tmp/valid", "engine": "netcdf4", "file_pattern": "*.nc"},
            "batch_size": 1,
            "num_data_workers": 0,
            "sample_with_replacement": 1,
        },
    }
    ref_cfg = {
        "train_loader": {
            "dataset": [{"data_path": "/tmp/train", "engine": "netcdf4", "file_pattern": "*.nc"}],
            "batch_size": 1,
            "num_data_workers": 0,
        },
        "validation_loader": {
            "dataset": [{"data_path": "/tmp/valid", "engine": "netcdf4", "file_pattern": "*.nc"}],
            "batch_size": 1,
            "num_data_workers": 0,
        },
    }
    train_parity._apply_legacy_fme_sample_cap(ours_yaml, updates=5, batch_size=1)
    train_parity._apply_legacy_fme_sample_cap(ref_cfg, updates=5, batch_size=1)

    assert "sample_with_replacement" not in ours_yaml["train_loader"]
    assert "sample_with_replacement" not in ours_yaml["validation_loader"]
    assert ours_yaml["train_loader"]["dataset"]["subset"] == {"start": 0, "stop": 5}
    assert ours_yaml["validation_loader"]["dataset"]["subset"] == {"start": 0, "stop": 1}
    assert ref_cfg["train_loader"]["dataset"][0]["subset"] == {"start": 0, "stop": 5}
    assert ref_cfg["validation_loader"]["dataset"][0]["subset"] == {"start": 0, "stop": 1}

    # Multi-GPU batch_size=2 scales sample count to updates * batch_size = 10 train, 2 valid.
    multi_cfg = {
        "train_loader": {"dataset": {"data_path": "/tmp/train"}, "sample_with_replacement": 10},
        "validation_loader": {"dataset": [{"data_path": "/tmp/valid"}]},
    }
    train_parity._apply_legacy_fme_sample_cap(multi_cfg, updates=5, batch_size=2)
    assert multi_cfg["train_loader"]["dataset"]["subset"] == {"start": 0, "stop": 10}
    assert multi_cfg["validation_loader"]["dataset"][0]["subset"] == {"start": 0, "stop": 2}

    # Normalized comparison between authors' list-dataset and AIMIP's dict-dataset yields 0 diffs.
    exp_cmp = {
        "train_loader": {**ref_cfg["train_loader"], "dataset": ref_cfg["train_loader"]["dataset"][0]},
        "validation_loader": {**ref_cfg["validation_loader"], "dataset": ref_cfg["validation_loader"]["dataset"][0]},
    }
    audit = train_parity.diff_configs(
        exp_cmp,
        ours_yaml,
        user_keys=train_parity.get_train_reference("ace2-shield")["user_keys"],
    )
    assert audit["counts"]["x"] == 0
    assert audit["diffs"] == []


def test_spherical_dyffusion_reference_and_parity_override_audit(tmp_path):
    """spherical-dyffusion reference pins run.py experiment=fv3gfs_dyffusion and audits all overrides."""
    from aimip.train_backends import sdyff

    sd_ref = train_parity.get_train_reference("spherical-dyffusion")
    assert sd_ref["entry"] == "python run.py experiment=fv3gfs_dyffusion"
    assert sd_ref["config"]["path"] == "src/configs/experiment/fv3gfs_dyffusion.yaml"
    assert sd_ref["config"]["sha256"] == "f7f2fb9bdc2dfbc3f016b0be3f1b82f2adf63e8322791c64c8662770ca6a2b36"
    patch_meta = sd_ref["staged_config_patch"]
    assert patch_meta["cause"] == sdyff.SDYFF_STAGED_CONFIG_CAUSE
    assert patch_meta["file"] == "src/configs/experiment/fv3gfs.yaml"
    assert patch_meta["first_default_source"] == "src/configs/module/_base_experiment_config.yaml:5"
    assert patch_meta["original_sha256"] == sdyff.SDYFF_FV3GFS_ORIG_SHA256
    assert "upstream-defaults-override-keyword" in sd_ref["notes"]
    for not_user in (
        "trainer/precision",
        "module/optimizer/name",
        "callbacks",
        "diffusion/hack_for_imprecise_interpolation",
        "datamodule/prediction_horizon",
        "datamodule/prediction_horizon_long",
    ):
        assert not_user not in sd_ref["user_keys"]

    plan = {
        "model": "spherical-dyffusion",
        "run_dir": str(tmp_path / "ours"),
        "smoke": True,
        "schedule": {"seed": 11, "batch_size": 1, "epochs": 1, "segment_epochs": 1, "batches_per_epoch": 5, "num_data_workers": 0},
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "backend_extra": {
            "experiment": "fv3gfs_dyffusion",
            "code_dir": "/opt/sdyff",
            "stats_dir": "/opt/sdyff/data_statistics",
            "interpolator_ckpt": "/data/ipol.ckpt",
            "interpolator_cfg": "/data/ipol.yaml",
            "interpolator_run_id": "2r0l33yc",
        },
    }
    ours_ov = sdyff.build_hydra_overrides(
        plan,
        data_dir="/tmp/syn-fv3gfs",
        exp_dir="/tmp/ours/exp",
        target_step=5,
    )
    author_ov = train_parity._build_sdyff_author_overrides(
        plan,
        data_dir="/tmp/syn-fv3gfs",
        exp_dir="/tmp/author/exp",
        run_name="author",
        updates=5,
    )
    smoke_keys = list(train_parity._SDYFF_NAMED_RECIPE_REASONS.keys())
    audit = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(ours_ov), "author": train_parity._overrides_to_dict(author_ov)},
        user_keys=sd_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._SDYFF_NAMED_RECIPE_REASONS,
    )
    assert audit["counts"]["x"] == 0
    assert {d["key"] for d in audit["named_differences"]} == set(smoke_keys)

    arm_diff = train_parity.diff_configs(
        train_parity._overrides_to_dict(author_ov),
        train_parity._overrides_to_dict(ours_ov),
        user_keys=sd_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._SDYFF_NAMED_RECIPE_REASONS,
    )
    assert arm_diff["counts"]["x"] == 0

    # Injecting trainer.precision=32 MUST be flagged as unexplained (x).
    bad = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(ours_ov + ["trainer.precision=32"]), "author": train_parity._overrides_to_dict(author_ov)},
        user_keys=sd_ref["user_keys"],
        smoke_keys=smoke_keys,
    )
    assert bad["counts"]["x"] == 1
    assert bad["unexplained"][0]["key"] == "trainer/precision"

    # Parity sitecustomize includes the Spherical DYffusion observer hook and locks float32 matmul precision.
    sc_dir = tmp_path / "sc"
    train_parity.write_deterministic_sitecustomize(sc_dir)
    sc_text = (sc_dir / "sitecustomize.py").read_text(encoding="utf-8")
    assert "AIMIP_PARITY_SDYFF_LOG" in sc_text
    assert "_ParitySdyffCallback" in sc_text
    assert "_locked_set_f32" in sc_text


def test_fme_author_python_cmd_compatible_with_python_310() -> None:
    """--author-python must not pass Python-3.11-only `-P` so 2024 fme runs cleanly on Python 3.10.10."""
    cmd = train_parity._build_fme_author_cmd("/opt/venv-fme2024/bin/python", "fme.ace.train", "/tmp/ref.yaml")
    assert cmd == ["/opt/venv-fme2024/bin/python", "-B", "-s", "-m", "fme.ace.train", "/tmp/ref.yaml"]
    assert "-P" not in cmd


def test_camulator_reference_parity_config_audit_and_sitecustomize(tmp_path) -> None:
    """camulator reference pins applications/train.py -c climate/camulator_config.yml and audits diffs."""
    import copy
    import hashlib
    import yaml

    from aimip.train_backends import credit

    cam_ref = train_parity.get_train_reference("camulator")
    assert cam_ref["entry"] == "python applications/train.py -c {config}"
    assert cam_ref["config"]["path"] == "climate/camulator_config.yml"
    assert cam_ref["config"]["sha256"] == "b8b0e53b26bfa8b013468bfac22bae2c028a18e4a28fd3e10ebdf4154ab26743"
    for not_user in (
        "trainer/amp",
        "trainer/mixed_precision",
        "trainer/learning_rate",
        "trainer/weight_decay",
        "trainer/grad_max_norm",
        "trainer/load_optimizer",
        "trainer/load_scaler",
        "data/forecast_len",
    ):
        assert not_user not in cam_ref["user_keys"]

    raw_cfg = {
        "save_loc": "./assets/",
        "seed": 1000,
        "data": {
            "variables": ["U", "V", "T", "Qtot"],
            "save_loc": "/glade/era5.zarr",
            "surface_variables": ["PS", "TREFHT"],
            "save_loc_surface": "/glade/era5.zarr",
            "dynamic_forcing_variables": ["SOLIN", "SST", "ICEFRAC", "co2vmr_3d"],
            "save_loc_dynamic_forcing": "/glade/era5.zarr",
            "diagnostic_variables": ["PRECT"],
            "save_loc_diagnostic": "/glade/era5.zarr",
            "forcing_variables": [],
            "save_loc_forcing": "/glade/forcing.zarr",
            "static_variables": ["z_norm", "LANDM_COSLAT"],
            "save_loc_static": "./assets/statics_b.nc",
            "save_loc_physics": "./assets/statics_b.nc",
            "mean_path": "./assets/mean.nc",
            "std_path": "./assets/std.nc",
            "train_years": [1980, 2012],
            "valid_years": [2013, 2014],
            "scaler_type": "std_new",
            "history_len": 1,
            "forecast_len": 2,
            "one_shot": True,
            "static_first": True,
            "dataset_type": "ERA5_MultiStep_Batcher",
        },
        "trainer": {
            "type": "era5",
            "mode": "ddp",
            "load_weights": True,
            "load_optimizer": True,
            "load_scaler": True,
            "load_scheduler": False,
            "save_backup_weights": True,
            "save_best_weights": True,
            "save_every_epoch": True,
            "learning_rate": 1.0e-04,
            "weight_decay": 0,
            "train_batch_size": 8,
            "valid_batch_size": 8,
            "batches_per_epoch": 0,
            "valid_batches_per_epoch": 100,
            "skip_validation": False,
            "start_epoch": 0,
            "num_epoch": 21,
            "reload_epoch": True,
            "epochs": 200,
            "use_scheduler": False,
            "amp": False,
            "mixed_precision": {"param_dtype": "float32", "reduce_dtype": "float32", "buffer_dtype": "float32"},
            "grad_accum_every": 1,
            "grad_max_norm": 1.0,
            "thread_workers": 32,
            "valid_thread_workers": 0,
            "prefetch_factor": 32,
        },
        "model": {
            "type": "camulator",
            "levels": 32,
            "post_conf": {
                "activate": True,
                "tracer_fixer": {"activate": True, "mean_path": "./assets/mean.nc", "std_path": "./assets/std.nc"},
                "global_mass_fixer": {
                    "activate": True,
                    "save_loc_physics": "./assets/be21.nc",
                    "mean_path": "./assets/mean.nc",
                    "std_path": "./assets/std.nc",
                },
                "global_water_fixer": {
                    "activate": True,
                    "conservation_loss_weight": 0.05,
                    "save_loc_physics": "./assets/be21.nc",
                    "mean_path": "./assets/mean.nc",
                    "std_path": "./assets/std.nc",
                },
                "global_energy_fixer_updown": {
                    "activate": True,
                    "save_loc_physics": "./assets/be21.nc",
                    "mean_path": "./assets/mean.nc",
                    "std_path": "./assets/std.nc",
                },
            },
        },
        "loss": {"training_loss": "mse", "latitude_weights": "./assets/fe21.nc", "use_latitude_weights": True},
    }
    cfg_path = tmp_path / "camulator_config.yml"
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()

    plan = {
        "model": "camulator",
        "run_dir": str(tmp_path / "ours"),
        "smoke": True,
        "schedule": {"seed": 0, "batch_size": 1, "epochs": 1, "segment_epochs": 1, "batches_per_epoch": 5, "num_data_workers": 1},
        "resources": {"gpus_per_node": 1, "nodes": 1},
        "backend_extra": {
            "base_config_file": str(cfg_path),
            "base_config_sha256": cfg_sha,
            "mean_file": "/data/mean.nc",
            "std_file": "/data/std.nc",
            "statics_b_file": "/data/statics_b.nc",
            "statics_be21_file": "/data/statics_be21.nc",
            "statics_fe21_file": "/data/statics_fe21.nc",
        },
    }
    ours_cfg = credit.build_camulator_train_config(
        plan,
        data_dir="/tmp/syn-credit",
        exp_dir="/tmp/ours/exp",
        resume=False,
        load_weights=True,
        total_epochs=1,
        segment_epochs=1,
        batches_per_epoch=5,
    )
    author_cfg = credit.build_camulator_train_config(
        plan,
        data_dir="/tmp/syn-credit",
        exp_dir="/tmp/author/exp",
        resume=False,
        load_weights=True,
        total_epochs=1,
        segment_epochs=1,
        batches_per_epoch=5,
    )

    smoke_keys = list(train_parity._CREDIT_NAMED_RECIPE_REASONS.keys())
    audit = train_parity.diff_configs(
        raw_cfg,
        ours_cfg,
        user_keys=cam_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._CREDIT_NAMED_RECIPE_REASONS,
    )
    assert audit["counts"]["x"] == 0
    assert {d["key"] for d in audit["named_differences"]} == {
        "data/train_years/1",
        "trainer/load_optimizer",
        "trainer/load_scaler",
    }

    pair_audit = train_parity.diff_configs(
        author_cfg,
        ours_cfg,
        user_keys=cam_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._CREDIT_NAMED_RECIPE_REASONS,
    )
    assert pair_audit["counts"]["x"] == 0

    # Injecting trainer.amp=True or trainer.weight_decay=0.01 MUST be flagged as unexplained (x).
    bad_amp = copy.deepcopy(ours_cfg)
    bad_amp["trainer"]["amp"] = True
    amp_audit = train_parity.diff_configs(
        raw_cfg,
        bad_amp,
        user_keys=cam_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._CREDIT_NAMED_RECIPE_REASONS,
    )
    assert amp_audit["counts"]["x"] == 1
    assert amp_audit["unexplained"][0]["key"] == "trainer/amp"

    bad_wd = copy.deepcopy(ours_cfg)
    bad_wd["trainer"]["weight_decay"] = 0.01
    wd_audit = train_parity.diff_configs(
        raw_cfg,
        bad_wd,
        user_keys=cam_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._CREDIT_NAMED_RECIPE_REASONS,
    )
    assert wd_audit["counts"]["x"] == 1
    assert wd_audit["unexplained"][0]["key"] == "trainer/weight_decay"

    # Author command uses -B -s (Python 3.10+ safe) and never passes -P.
    cmd = train_parity._build_credit_author_cmd("/opt/venv-camulator/bin/python", "/opt/miles-credit", "/tmp/cfg.yml")
    assert cmd == ["/opt/venv-camulator/bin/python", "-B", "-s", "/opt/miles-credit/applications/train.py", "-c", "/tmp/cfg.yml"]
    assert "-P" not in cmd

    # Generated sitecustomize.py compiles cleanly and includes the CREDIT parity observer hook.
    sc_dir = tmp_path / "sc"
    train_parity.write_deterministic_sitecustomize(sc_dir)
    sc_text = (sc_dir / "sitecustomize.py").read_text(encoding="utf-8")
    compile(sc_text, str(sc_dir / "sitecustomize.py"), "exec")
    assert "AIMIP_PARITY_CREDIT_LOG" in sc_text
    assert "_parity_credit_epoch" in sc_text
    assert "_locked_uda" in sc_text


def test_fme_label_encoding_extra_key_and_cross_torch_honest_verdicts() -> None:
    """FME 2026 0.label_encoding (None non-tensor metadata) + torch 2.9 vs 2.4.1 never aborts and never claims bit-identical."""
    # Comparator script compiles cleanly and explicitly records label_encoding provenance while failing closed on other keys.
    compile(train_parity._FME_CKPT_COMPARE_SCRIPT, "<fme-ckpt-compare>", "exec")
    assert ".label_encoding" in train_parity._FME_CKPT_COMPARE_SCRIPT
    assert "non_tensor_metadata" in train_parity._FME_CKPT_COMPARE_SCRIPT
    assert "Full FME state_dict key sets differ" in train_parity._FME_CKPT_COMPARE_SCRIPT

    a_cfg, o_cfg = _ok_cfg_pair()
    audit = train_parity.diff_configs(a_cfg, o_cfg, user_keys=train_parity.get_train_reference("ace2-shield")["user_keys"])
    label_meta = [
        {
            "key": "0.label_encoding",
            "side": "aimip",
            "kind": "non_tensor_metadata",
            "value": None,
            "used_in_forward": False,
            "source_cause": "fme.core.registry.module.Module.get_state() (fme/core/registry/module.py:90-98)",
        }
    ]
    rt_ours = {"torch_version": "2.9.0", "cuda_version": "13.0", "numpy_version": "2.5.3", "fme_version": "2026.1.1"}
    rt_auth = {"torch_version": "2.4.1+cu121", "cuda_version": "12.1", "numpy_version": "1.26.4", "fme_version": "0.1.0"}

    # 1. Shared keys bit-identical + 0.label_encoding + torch 2.9 vs 2.4.1 -> bit-identical-weights (never bit-identical).
    cmp_shared = train_parity.compare_parity_arms(
        {**_arm_payload(init_vals=[1.0], final_vals=[0.9], losses=[0.5, 0.4]), "runtime": rt_ours, "extra_state_dict_keys": label_meta},
        {**_arm_payload(init_vals=[1.0], final_vals=[0.9], losses=[0.5, 0.4]), "runtime": rt_auth},
        updates=2,
        config_audit=audit,
        deterministic_mode=True,
    )
    assert cmp_shared["verdict"] == "bit-identical-weights"
    assert cmp_shared["bit_identical_final_weights"] is True
    assert cmp_shared["bit_identical_state_dict"] is False
    assert cmp_shared["extra_state_dict_keys"][0]["key"] == "0.label_encoding"
    assert cmp_shared["extra_state_dict_keys"][0]["used_in_forward"] is False
    assert "0.label_encoding" in cmp_shared["reason"]
    assert "torch aimip=2.9.0 vs author=2.4.1+cu121" in cmp_shared["reason"]
    assert not train_parity.check_speedup_gate(
        {"schema": train_parity.PARITY_SCHEMA, "machine": "levante", "config_audit": audit, **cmp_shared},
        machine="levante",
    )

    # 2. Small cross-torch drift (1e-6) + 0.label_encoding -> within-noise with losses and causes reported.
    cmp_drift = train_parity.compare_parity_arms(
        {**_arm_payload(init_vals=[1.0], final_vals=[0.9 + 1e-6], losses=[0.5 + 1e-6, 0.4]), "runtime": rt_ours, "extra_state_dict_keys": label_meta},
        {**_arm_payload(init_vals=[1.0], final_vals=[0.9], losses=[0.5, 0.4]), "runtime": rt_auth},
        updates=2,
        config_audit=audit,
        deterministic_mode=True,
    )
    assert cmp_drift["verdict"] == "within-noise"
    assert len(cmp_drift["losses"]) == 2
    assert cmp_drift["extra_state_dict_keys"][0]["key"] == "0.label_encoding"
    assert "torch aimip=2.9.0 vs author=2.4.1+cu121" in cmp_drift["reason"]

    # 3. Large divergence (1e-2) still fails honestly even across torch versions.
    cmp_bad = train_parity.compare_parity_arms(
        {**_arm_payload(init_vals=[1.0], final_vals=[0.91], losses=[0.52, 0.4]), "runtime": rt_ours, "extra_state_dict_keys": label_meta},
        {**_arm_payload(init_vals=[1.0], final_vals=[0.9], losses=[0.5, 0.4]), "runtime": rt_auth},
        updates=2,
        config_audit=audit,
        deterministic_mode=True,
    )
    assert cmp_bad["verdict"] == "failed"


def test_cbottle_reference_parity_config_audit_and_sitecustomize(tmp_path) -> None:
    """cbottle-3d reference pins scripts/train_coarse.py and audits specialist bounds."""
    import copy

    from aimip.train_backends import cbottle

    cb_ref = train_parity.get_train_reference("cbottle-3d")
    assert cb_ref["entry"] == "python scripts/train_coarse.py"
    assert cb_ref["config"]["path"] == "scripts/train_coarse.py"
    assert cb_ref["config"]["sha256"] == "ef07fc4394a06ea6e415ffe27ff19ec8947bd1a5c4ab3277bf9bbb39b07503c3"
    for not_user in (
        "bf16",
        "lr",
        "loss_scaling",
        "gradient_clip_max_norm",
        "ema_halflife_kimg",
        "noise_distribution",
        "sigma_max",
        "use_labels",
        "monthly_sst_input",
        "ibtracs_input",
        "network/model_channels",
        "network/include_legacy_calendar_bug",
    ):
        assert not_user not in cb_ref["user_keys"]

    plan = {
        "model": "cbottle-3d",
        "run_dir": str(tmp_path / "ours"),
        "smoke": True,
        "schedule": {"seed": 0, "batch_size": 2, "epochs": 1, "segment_epochs": 1, "batches_per_epoch": 5},
        "backend_extra": {
            "effective_batch_size": 2,
            "model_config_summary": {
                "label_dim": 1024,
                "condition_channels": 1,
                "model_channels": 128,
                "calendar_include_legacy_bug": True,
                "enable_classifier": False,
            },
        },
    }
    ours_cfg = cbottle.build_cbottle_loop_config(plan, exp_dir="/tmp/ours/exp", total_ticks=1, steps_per_tick=5)
    author_cfg = cbottle.build_cbottle_loop_config(plan, exp_dir="/tmp/author/exp", total_ticks=1, steps_per_tick=5)
    smoke_keys = list(train_parity._CBOTTLE_NAMED_RECIPE_REASONS.keys())

    audit = train_parity.diff_configs(
        cbottle.CBOTTLE_TRAIN_COARSE_DEFAULTS,
        ours_cfg,
        user_keys=cb_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._CBOTTLE_NAMED_RECIPE_REASONS,
    )
    assert audit["counts"]["x"] == 0
    assert {d["key"] for d in audit["named_differences"]} == {
        "noise_distribution",
        "sigma_max",
        "use_labels",
        "monthly_sst_input",
        "network/include_legacy_calendar_bug",
    }

    pair_audit = train_parity.diff_configs(
        author_cfg,
        ours_cfg,
        user_keys=cb_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._CBOTTLE_NAMED_RECIPE_REASONS,
    )
    assert pair_audit["counts"]["x"] == 0

    # Injecting bf16=True or lr=1e-3 MUST be flagged as unexplained (x).
    bad_bf16 = copy.deepcopy(ours_cfg)
    bad_bf16["bf16"] = True
    bf16_audit = train_parity.diff_configs(
        cbottle.CBOTTLE_TRAIN_COARSE_DEFAULTS,
        bad_bf16,
        user_keys=cb_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._CBOTTLE_NAMED_RECIPE_REASONS,
    )
    assert bf16_audit["counts"]["x"] == 1
    assert bf16_audit["unexplained"][0]["key"] == "bf16"

    bad_lr = copy.deepcopy(ours_cfg)
    bad_lr["lr"] = 1e-3
    lr_audit = train_parity.diff_configs(
        cbottle.CBOTTLE_TRAIN_COARSE_DEFAULTS,
        bad_lr,
        user_keys=cb_ref["user_keys"],
        smoke_keys=smoke_keys,
        named_reasons=train_parity._CBOTTLE_NAMED_RECIPE_REASONS,
    )
    assert lr_audit["counts"]["x"] == 1
    assert lr_audit["unexplained"][0]["key"] == "lr"

    # Author command uses -B -s (Python 3.10+ safe) and never passes -P.
    cmd = train_parity._build_cbottle_author_cmd("/opt/venv-emu/bin/python", "/opt/cBottle", ["--name=exp"])
    assert cmd == ["/opt/venv-emu/bin/python", "-B", "-s", "/opt/cBottle/scripts/train_coarse.py", "--name=exp"]
    assert "-P" not in cmd

    # Generated sitecustomize.py and _CKPT_COMPARE_SCRIPT compile cleanly with cBottle hooks + TF32 locks.
    sc_dir = tmp_path / "sc"
    train_parity.write_deterministic_sitecustomize(sc_dir)
    sc_text = (sc_dir / "sitecustomize.py").read_text(encoding="utf-8")
    compile(sc_text, str(sc_dir / "sitecustomize.py"), "exec")
    assert "AIMIP_PARITY_CBOTTLE_LOG" in sc_text
    assert "_parity_cb_setup" in sc_text
    assert "_locked_mm_setattr" in sc_text
    compile(train_parity._CKPT_COMPARE_SCRIPT, "<ckpt-compare>", "exec")
    assert "net_state.pth" in train_parity._CKPT_COMPARE_SCRIPT


def test_legacy_fme_subset_samples_cap_and_cli_plan(tmp_path, capsys):
    """--subset-samples pins legacy-fme to N samples/epoch over updates//N epochs and rejects non-divisors."""
    cfg_default = {
        "max_epochs": 1,
        "segment_epochs": 1,
        "train_loader": {"dataset": {"data_path": "/t"}, "sample_with_replacement": 5},
        "validation_loader": {"dataset": {"data_path": "/v"}, "sample_with_replacement": 1},
    }
    assert train_parity._apply_legacy_fme_sample_cap(cfg_default, updates=5, batch_size=1) == 1
    assert cfg_default["max_epochs"] == 1
    assert cfg_default["segment_epochs"] == 1
    assert cfg_default["train_loader"]["dataset"]["subset"] == {"start": 0, "stop": 5}
    assert cfg_default["validation_loader"]["dataset"]["subset"] == {"start": 0, "stop": 1}
    assert "sample_with_replacement" not in cfg_default["train_loader"]

    cfg_pinned = {
        "max_epochs": 1,
        "segment_epochs": 1,
        "train_loader": {"dataset": [{"data_path": "/t"}]},
        "validation_loader": {"dataset": [{"data_path": "/v"}]},
    }
    n_epochs = train_parity._apply_legacy_fme_sample_cap(
        cfg_pinned, updates=5, batch_size=1, subset_samples=1
    )
    assert n_epochs == 5
    assert cfg_pinned["max_epochs"] == 5
    assert cfg_pinned["segment_epochs"] == 5
    assert cfg_pinned["train_loader"]["dataset"][0]["subset"] == {"start": 0, "stop": 1}
    assert cfg_pinned["validation_loader"]["dataset"][0]["subset"] == {"start": 0, "stop": 1}

    with pytest.raises(ValidationError, match="divisible"):
        train_parity._apply_legacy_fme_sample_cap(cfg_pinned, updates=5, batch_size=1, subset_samples=2)
    with pytest.raises(ValidationError, match=">= 1"):
        train_parity._apply_legacy_fme_sample_cap(cfg_pinned, updates=5, batch_size=1, subset_samples=0)

    out_dir = tmp_path / "pinned-plan"
    rc = cli.main(
        [
            "train",
            "parity",
            "ace2-shield",
            "--updates",
            "5",
            "--subset-samples",
            "1",
            "--plan-only",
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["result"]["subset_samples"] == 1
    saved = json.loads((out_dir / "parity-plan.json").read_text(encoding="utf-8"))
    assert saved["subset_samples"] == 1

    with pytest.raises(ValidationError, match="divisible"):
        train_parity.run_parity("ace2-shield", updates=5, subset_samples=2, plan_only=True)


def test_fme_observer_records_batch_times_for_batchdata_and_legacy_dict(tmp_path, caplog):
    """Both sitecustomize and train_exec observers log per-step batch_time for 2026 BatchData and 2024 dict calls."""
    import ast
    import logging
    import textwrap
    from types import ModuleType, SimpleNamespace

    class _FakeArray2D:
        ndim = 2

        def __init__(self, rows):
            self._rows = rows

        def __iter__(self):
            return iter(self._rows)

    class _FakeNullOpt:
        pass

    class _FakeRealOpt:
        pass

    sc_path = Path(train_parity.write_deterministic_sitecustomize(tmp_path / "sc"))
    sc_text = sc_path.read_text(encoding="utf-8")
    compile(sc_text, str(sc_path), "exec")
    sc_tree = ast.parse(sc_text, filename=str(sc_path))
    fn_node = next(
        n for n in ast.walk(sc_tree) if isinstance(n, ast.FunctionDef) and n.name == "_fme_observe_losses"
    )
    fn_src = textwrap.dedent("\n".join(sc_text.splitlines()[fn_node.lineno - 1 : fn_node.end_lineno]))
    ns = {"_NullOpt": _FakeNullOpt, "_logging": logging, "_json": json}
    exec(compile(fn_src, str(sc_path), "exec"), ns)

    # 1. Legacy 2024 fme shape: run_on_batch(batch.data, optimization=...) with batch in caller locals.
    class _LegacyStepper:
        def run_on_batch(self, data, optimization=None, **kwargs):
            return SimpleNamespace(metrics={"loss": data["loss"]})

    legacy_stepper = _LegacyStepper()
    ns["_fme_observe_losses"](legacy_stepper)

    def _fake_legacy_train_loop(stepper):
        # Decoy local with callable `.time` (like the stdlib `time` module) must be ignored.
        time = SimpleNamespace(time=lambda: 0.0)
        assert callable(time.time)
        # 2024 fme 0.1.0 BatchData uses plural `.times` (utils.py:91); support both `.times` and `.time`.
        batches = [
            SimpleNamespace(
                data={"loss": 3.5},
                times=SimpleNamespace(values=_FakeArray2D([["2000-01-01 00:00:00", "2000-01-01 06:00:00"]])),
            ),
            SimpleNamespace(
                data={"loss": 2.25},
                time=SimpleNamespace(values=_FakeArray2D([["2000-01-01 00:00:00", "2000-01-01 06:00:00"]])),
            ),
        ]
        for batch in batches:
            stepper.run_on_batch(batch.data, optimization=_FakeRealOpt())

    with caplog.at_level(logging.INFO):
        _fake_legacy_train_loop(legacy_stepper)
    legacy_log = tmp_path / "legacy.log"
    legacy_log.write_text(caplog.text, encoding="utf-8")
    losses, btimes = train_parity._parse_fme_smoke_updates(legacy_log, 2)
    assert losses == [3.5, 2.25]
    assert btimes == [
        [["2000-01-01 00:00:00", "2000-01-01 06:00:00"]],
        [["2000-01-01 00:00:00", "2000-01-01 06:00:00"]],
    ]

    # 2. Modern 2026 fme shape: train_exec.observe_smoke_batch_losses(stepper) with BatchData.
    from aimip import train_exec

    class _ModernStepper:
        def train_on_batch(self, batch, optimization=None, **kwargs):
            return SimpleNamespace(get_metrics=lambda: {"loss": batch.data["loss"]})

    fake_opt_mod = ModuleType("fme.core.optimization")
    fake_opt_mod.NullOptimization = _FakeNullOpt
    fake_core_mod = ModuleType("fme.core")
    fake_core_mod.optimization = fake_opt_mod
    fake_fme_mod = ModuleType("fme")
    fake_fme_mod.core = fake_core_mod

    saved = {k: sys.modules.get(k) for k in ("fme", "fme.core", "fme.core.optimization")}
    try:
        sys.modules["fme"] = fake_fme_mod
        sys.modules["fme.core"] = fake_core_mod
        sys.modules["fme.core.optimization"] = fake_opt_mod
        caplog.clear()
        modern_stepper = _ModernStepper()
        train_exec.observe_smoke_batch_losses(modern_stepper)
        b1 = SimpleNamespace(
            data={"loss": 3.5},
            time=SimpleNamespace(values=_FakeArray2D([["2000-01-01 00:00:00", "2000-01-01 06:00:00"]])),
        )
        b2 = SimpleNamespace(
            data={"loss": 2.25},
            time=SimpleNamespace(values=_FakeArray2D([["2000-01-01 12:00:00", "2000-01-01 18:00:00"]])),
        )
        with caplog.at_level(logging.INFO):
            modern_stepper.train_on_batch(b1, _FakeNullOpt())
            modern_stepper.train_on_batch(b1, _FakeRealOpt())
            modern_stepper.train_on_batch(b2, optimization=_FakeRealOpt())
        modern_log = tmp_path / "modern.log"
        modern_log.write_text(caplog.text, encoding="utf-8")
        m_losses, m_btimes = train_parity._parse_fme_smoke_updates(modern_log, 2)
        assert m_losses == [3.5, 2.25]
        assert m_btimes == [
            [["2000-01-01 00:00:00", "2000-01-01 06:00:00"]],
            [["2000-01-01 12:00:00", "2000-01-01 18:00:00"]],
        ]
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_compare_parity_arms_reports_batch_times_equality_in_verdict_and_json():
    """compare_parity_arms records per-step batch_times and exposes [batch_times_equal=...] in the verdict reason."""
    audit = train_parity.diff_configs({"lr": 1e-4}, {"lr": 1e-4}, user_keys=[])
    t0 = [["2000-01-01 00:00:00", "2000-01-01 06:00:00"]]
    t1 = [["2000-01-01 12:00:00", "2000-01-01 18:00:00"]]

    arm_a = _arm_payload(init_vals=[1.0], final_vals=[2.0], losses=[1.5, 1.0])
    arm_b = _arm_payload(init_vals=[1.0], final_vals=[2.0], losses=[1.5, 1.0])
    arm_a["batch_times"] = [t0, t1]
    arm_b["batch_times"] = [t0, t1]

    eq_res = train_parity.compare_parity_arms(arm_a, arm_b, updates=2, config_audit=audit)
    assert eq_res["verdict"] == "bit-identical"
    assert eq_res["batch_times"] == {
        "recorded": True,
        "equal": True,
        "aimip": [t0, t1],
        "author": [t0, t1],
    }
    assert all(row["batch_time_equal"] is True for row in eq_res["losses"])
    assert eq_res["losses"][0]["aimip_batch_time"] == t0
    assert eq_res["losses"][0]["author_batch_time"] == t0
    assert "[batch_times_equal=True]" in eq_res["reason"]

    arm_b_perm = {**arm_b, "batch_times": [t1, t0]}
    neq_res = train_parity.compare_parity_arms(arm_a, arm_b_perm, updates=2, config_audit=audit)
    assert neq_res["batch_times"]["recorded"] is True
    assert neq_res["batch_times"]["equal"] is False
    assert [row["batch_time_equal"] for row in neq_res["losses"]] == [False, False]
    assert "[batch_times_equal=False]" in neq_res["reason"]

    arm_b_missing = {**arm_b, "batch_times": [None, None]}
    miss_res = train_parity.compare_parity_arms(arm_a, arm_b_missing, updates=2, config_audit=audit)
    assert miss_res["batch_times"]["recorded"] is True
    assert miss_res["batch_times"]["equal"] is False
    assert "[batch_times_equal=False]" in miss_res["reason"]


def test_credit_and_cbottle_determinism_flags_schema_and_enforcement(tmp_path):
    """Both aimip and author arms for camulator and cbottle-3d enforce and report all 9 determinism flag keys."""
    sc_path = Path(train_parity.write_deterministic_sitecustomize(tmp_path / "sc"))
    sc_text = sc_path.read_text(encoding="utf-8")
    compile(sc_text, str(sc_path), "exec")

    credit_block = sc_text.split('if os.environ.get("AIMIP_PARITY_CREDIT_LOG"):', 1)[1].split(
        'if os.environ.get("AIMIP_PARITY_CBOTTLE_LOG"):', 1
    )[0]
    cbottle_block = sc_text.split('if os.environ.get("AIMIP_PARITY_CBOTTLE_LOG"):', 1)[1].split(
        'if os.environ.get("AIMIP_PARITY_FME_WORK"):', 1
    )[0]

    required_keys = (
        '"torch_deterministic_algorithms"',
        '"torch_deterministic_warn_only"',
        '"cudnn_benchmark"',
        '"cudnn_deterministic"',
        '"cudnn_allow_tf32"',
        '"cuda_matmul_allow_tf32"',
        '"cublas_workspace_config"',
        '"pythonhashseed"',
        '"omp_num_threads"',
    )
    for label, block in (("credit", credit_block), ("cbottle", cbottle_block)):
        for rk in required_keys:
            assert rk in block, f"{label} sitecustomize missing {rk}"
        assert '"deterministic_algorithms"' not in block, f"{label} sitecustomize still uses stale key"
        assert '"matmul_allow_tf32"' not in block, f"{label} sitecustomize still uses stale key"

    for rel in ("src/aimip/train_backends/credit.py", "src/aimip/train_backends/cbottle.py"):
        src_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "enable_torch_determinism(" in src_text
        assert "read_torch_determinism_flags()" in src_text
        assert '"deterministic_algorithms":' not in src_text


def test_cbottle_pinned_commit_source_tree_verification(tmp_path):
    """_verify_pinned_commit_source_tree refuses unverified directories and accepts verified fetch receipts."""
    import io
    import tarfile

    pinned_ref = "f0f519987589cc0b368ab892a1adfb2fb30a5587"
    tc_bytes = b"# synthetic train_coarse.py\n"
    loss_bytes = b"# synthetic loss.py\n"
    tc_sha = hashlib.sha256(tc_bytes).hexdigest()

    arch_path = tmp_path / "cBottle.tar.gz"
    with tarfile.open(arch_path, "w:gz") as tf:
        for rel, payload in (
            (f"cBottle-{pinned_ref}/scripts/train_coarse.py", tc_bytes),
            (f"cBottle-{pinned_ref}/src/cbottle/loss.py", loss_bytes),
        ):
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    arch_sha = hashlib.sha256(arch_path.read_bytes()).hexdigest()

    refs_doc = {
        "schema": train_parity.REFERENCES_SCHEMA,
        "models": {
            "cbottle-3d": {
                "source": {
                    "repo": "NVlabs/cBottle",
                    "ref": pinned_ref,
                    "archive_sha256": arch_sha,
                },
                "config": {
                    "path": "scripts/train_coarse.py",
                    "sha256": tc_sha,
                },
                "entry": "python scripts/train_coarse.py",
                "user_keys": ["run_dir"],
                "status": "not-yet",
            }
        },
    }
    refs_file = tmp_path / "refs.json"
    refs_file.write_text(json.dumps(refs_doc), encoding="utf-8")
    model_ref = refs_doc["models"]["cbottle-3d"]

    live_cb_ref = train_parity.get_train_reference("cbottle-3d")
    assert live_cb_ref["source"]["archive_sha256"] == "904e2e2e563b0c035f961e235d4081c4800fc4b1ab2767a507016ae2f2144fc1"
    assert live_cb_ref["source"]["tree_sha256"] == "273cb2aeddd419dcd233cf81be8139b664f48366e308db66f98fe06529cd71ce"

    data_dir = tmp_path / "aimip-data"
    receipt = train_parity.fetch_train_reference(
        "cbottle-3d",
        data_dir=data_dir,
        archive_path=arch_path,
        references_path=refs_file,
    )
    assert len(receipt["source_tree_sha256"]) == 64
    fetched_src = Path(receipt["source_dir"])

    proof = train_parity._verify_pinned_commit_source_tree("cbottle-3d", fetched_src, model_ref)
    assert proof["method"] == "fetch-receipt+tree-sha256"
    assert proof["ref"] == pinned_ref
    assert proof["source_tree_sha256"] == receipt["source_tree_sha256"]

    # Copying the tree without a receipt or .git MUST be refused even though scripts/train_coarse.py matches.
    unverified_copy = tmp_path / "unverified-cbottle"
    shutil.copytree(fetched_src, unverified_copy)
    with pytest.raises(ValidationError, match="cannot prove"):
        train_parity._verify_pinned_commit_source_tree("cbottle-3d", unverified_copy, model_ref)

    # Modifying a single file inside the fetched tree MUST be refused.
    (fetched_src / "src" / "cbottle" / "loss.py").write_bytes(b"# tampered\n")
    with pytest.raises(ValidationError, match="modified after fetch"):
        train_parity._verify_pinned_commit_source_tree("cbottle-3d", fetched_src, model_ref)

    # When source.tree_sha256 is pinned in train_references.json, unverified copies are accepted iff tree sha matches.
    pinned_ref_with_tree = {
        **model_ref,
        "source": {**model_ref["source"], "tree_sha256": receipt["source_tree_sha256"]},
    }
    tree_proof = train_parity._verify_pinned_commit_source_tree("cbottle-3d", unverified_copy, pinned_ref_with_tree)
    assert tree_proof["method"] == "pinned-tree-sha256"
    assert tree_proof["source_tree_sha256"] == receipt["source_tree_sha256"]
    (unverified_copy / "src" / "cbottle" / "loss.py").write_bytes(b"# different commit\n")
    with pytest.raises(ValidationError, match="does not match pinned"):
        train_parity._verify_pinned_commit_source_tree("cbottle-3d", unverified_copy, pinned_ref_with_tree)

    # cartopy>=0.24.1 (cBottle pyproject.toml:39 -> diagnostics.py:20) is wired into venv-emu recipes.
    assert "axial-attention fasteners cartopy" in (REPO_ROOT / "install" / "install-native.sh").read_text(encoding="utf-8")
    assert "axial-attention fasteners cartopy" in (REPO_ROOT / "container" / "Dockerfile").read_text(encoding="utf-8")
    assert "cartopy==0.26.0" in (REPO_ROOT / "container" / "constraints-emu.txt").read_text(encoding="utf-8").splitlines()


def test_sdyff_two_staged_patches_and_non_composable_provenance():
    """spherical-dyffusion reference, docs row, and speedup gate honestly carry the two-patch non-composable provenance."""
    from aimip.train_backends import sdyff

    ref = train_parity.get_train_reference("spherical-dyffusion")
    patches = ref.get("staged_config_patches") or []
    assert [p["cause"] for p in patches] == [
        "upstream-defaults-override-keyword (fv3gfs.yaml:9)",
        "upstream-missing-base-dyffusion (diffusion/dyffusion.yaml:4)",
    ]
    assert patches[0]["original_sha256"] == sdyff.SDYFF_FV3GFS_ORIG_SHA256
    assert patches[1]["original_sha256"] == sdyff.SDYFF_DYFFUSION_ORIG_SHA256
    prov = ref.get("provenance") or {}
    assert prov.get("upstream_composable_as_is") is False
    assert prov.get("comparison_scope") == "same-patched-config"
    assert prov.get("staged_patch_count") == 2
    assert "cannot compose as-is" in prov.get("note", "")

    audit = train_parity.diff_configs({"lr": 1e-4}, {"lr": 1e-4}, user_keys=[])
    fake_doc = {
        "schema": train_parity.PARITY_SCHEMA,
        "model": "spherical-dyffusion",
        "machine": "levante-a100",
        "updates": 5,
        "verdict": "bit-identical",
        "audited": True,
        "config_audit": audit,
        "deterministic_mode": True,
        "determinism_verified": True,
        "unexplained_config_diffs": 0,
        "bit_identical_final_weights": True,
        "bit_identical_buffers": True,
        "bit_identical_state_dict": True,
        "exact_logged_losses": True,
        "max_relative_loss_difference": 0.0,
        "relative_weight_difference_l2": 0.0,
        "train_reference": ref,
        "provenance": prov,
        "pin_label": sdyff.SDYFF_PIN_LABEL,
        "created_utc": "2026-11-28T11:00:00Z",
    }
    row = train_parity.format_parity_table_row(fake_doc)
    assert "same patched config; upstream a10b3e7f non-composable as-is (2 staged patches)" in row
    assert train_parity.check_speedup_gate(fake_doc, machine="levante-a100") is False


def test_f2_provenance_gate_wired_into_all_live_runners_and_sha256sum_format(tmp_path):
    """F2: every live parity runner enforces _verify_pinned_commit_source_tree and tree_sha256 pins match codebase."""
    import inspect
    from aimip import camulator, geoarches_src, md15, safe_pickle, sdyff, setup_data
    from aimip.train_backends import dlesym as dlesym_backend
    from aimip.train_backends import samudra as samudra_backend

    expected_pins = {
        "archesweather": (geoarches_src.GEOARCHES_TREE_SHA256, "rel-nul-sha256"),
        "archesweathergen": (geoarches_src.GEOARCHES_TREE_SHA256, "rel-nul-sha256"),
        "archesclimate-ssp": (setup_data.ARCHES_TREE_SHA256, "arches-tree"),
        "camulator": (camulator.CAMULATOR_TREE_SHA256, "sha256sum"),
        "spherical-dyffusion": (sdyff.SDYFF_TREE_SHA256, "sha256sum"),
        "md-1.5": (md15.MD15_TREE_SHA256, "sha256sum"),
        "cbottle-3d": ("273cb2aeddd419dcd233cf81be8139b664f48366e308db66f98fe06529cd71ce", "rel-nul-sha256"),
        "ace2s": ("3f16ae2e0746b32fd2c4c65547d1b9367f50074ce7cfc31713e18b5e713b9bd4", "rel-nul-sha256"),
        "hiro-ace": ("3f16ae2e0746b32fd2c4c65547d1b9367f50074ce7cfc31713e18b5e713b9bd4", "rel-nul-sha256"),
        "dlesym-v0-isccp": (dlesym_backend.DLESYM_TREE_SHA256, "rel-nul-sha256"),
        "dlesym-aimip": (dlesym_backend.DLESYM_TREE_SHA256, "rel-nul-sha256"),
        "samudra-om4": (samudra_backend.SAMUDRA24_TREE_SHA256, "rel-nul-sha256"),
    }
    for model, (exp_sha, exp_fmt) in expected_pins.items():
        ref = train_parity.get_train_reference(model)
        assert ref["source"]["tree_sha256"] == exp_sha, f"{model}: tree_sha256 mismatch"
        assert (ref["source"].get("tree_sha256_format") or "rel-nul-sha256") == exp_fmt

    for fn in (
        train_parity._build_geoarches_live_runner,
        train_parity._build_arches_live_runner,
        train_parity._build_sdyff_live_runner,
        train_parity._build_credit_live_runner,
        train_parity._build_cbottle_live_runner,
        train_parity._build_dlesym_live_runner,
        train_parity._build_samudra_live_runner,
        train_parity._build_ace_live_runner,
        train_parity._build_md_live_runner,
    ):
        assert "_verify_pinned_commit_source_tree(" in inspect.getsource(fn)

    # Verify sha256sum format passes on exact tree and fails closed on a single-byte edit.
    tree = tmp_path / "credit-tree"
    tree.mkdir(mode=0o755)
    f = tree / "train.py"
    f.write_text("print('ok')\n", encoding="utf-8")
    os.chmod(tree, 0o755)
    os.chmod(f, 0o644)
    digest, _ = safe_pickle.compute_sha256sum_tree_digest(str(tree), label="test tree")
    fake_ref = {
        "source": {
            "repo": "WillyChap/miles-credit",
            "ref": "d" * 40,
            "archive_sha256": "a" * 64,
            "tree_sha256": digest,
            "tree_sha256_format": "sha256sum",
        }
    }
    proof = train_parity._verify_pinned_commit_source_tree("camulator", tree, fake_ref)
    assert proof["method"] == "pinned-tree-sha256"
    assert proof["tree_sha256_format"] == "sha256sum"
    f.write_text("print('tampered')\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="does not match pinned"):
        train_parity._verify_pinned_commit_source_tree("camulator", tree, fake_ref)

    # Verify arches-tree format hashes in-tree relative symlinks as (path, LINK:target) and refuses escaping links.
    arches_tree = tmp_path / "arches-tree"
    mod_dir = arches_tree / "configs" / "module"
    mod_dir.mkdir(parents=True)
    (mod_dir / "real.yaml").write_text("a: 1\n", encoding="utf-8")
    os.symlink("real.yaml", mod_dir / "alias.yaml")
    arches_digest, _ = setup_data.compute_arches_tree_digest(str(arches_tree))
    arches_ref = {
        "source": {
            "repo": "grahamclyne/ArchesClimate-SSP",
            "ref": "0" * 40,
            "archive_sha256": "b" * 64,
            "tree_sha256": arches_digest,
            "tree_sha256_format": "arches-tree",
        }
    }
    arches_proof = train_parity._verify_pinned_commit_source_tree("archesclimate-ssp", arches_tree, arches_ref)
    assert arches_proof["method"] == "pinned-tree-sha256"
    assert arches_proof["tree_sha256_format"] == "arches-tree"
    os.symlink("../../../outside.yaml", mod_dir / "escape.yaml")
    with pytest.raises(ValidationError, match="escaping symlink"):
        train_parity._verify_pinned_commit_source_tree("archesclimate-ssp", arches_tree, arches_ref)


def test_f3_within_noise_checks_buffers_and_fails_closed_when_uncompared(tmp_path, monkeypatch):
    """F3 + warn_only audit: within-noise requires warn_only=True in both arms, equal/repeat-explained buffers, and survives >40-line logs."""
    audit = train_parity.diff_configs({"lr": 1e-4}, {"lr": 1e-4}, user_keys=[])

    # 1. Equal buffers + warn_only=True under non-deterministic op -> within-noise.
    a = _arm_payload(init_vals=[1.0], final_vals=[2.0], losses=[1.0, 0.5], buffers={"b": [1.0]}, determinism_flags=_WARN_DET_FLAGS)
    b = _arm_payload(init_vals=[1.0], final_vals=[2.0], losses=[1.0, 0.5], buffers={"b": [1.0]}, determinism_flags=_WARN_DET_FLAGS)
    ok = train_parity.compare_parity_arms(
        a, b, updates=2, config_audit=audit,
        deterministic_mode=False, nondeterministic_op="_bincount_cuda", repeat_arms=(a, b),
    )
    assert ok["verdict"] == "within-noise"
    assert ok["determinism_verified"] is True
    assert ok["same_arm_spread"]["buffers_compared"] is True
    assert ok["same_arm_spread"]["buffers_within_noise"] is True

    # 1b. Mismatched warn_only flag in fallback mode (strict warn_only=False on one arm) -> FAILED.
    a_strict = _arm_payload(init_vals=[1.0], final_vals=[2.0], losses=[1.0, 0.5], buffers={"b": [1.0]}, determinism_flags=_OK_DET_FLAGS)
    fail_warn = train_parity.compare_parity_arms(
        a_strict, b, updates=2, config_audit=audit,
        deterministic_mode=False, nondeterministic_op="_bincount_cuda", repeat_arms=(a_strict, b),
    )
    assert fail_warn["verdict"] == "failed"
    assert fail_warn["determinism_verified"] is False
    assert "warn_only=True" in fail_warn["reason"]

    # 2. Cross-arm buffer mismatch NOT present in same-arm repeats -> FAILED.
    b_bad_buf = _arm_payload(init_vals=[1.0], final_vals=[2.0], losses=[1.0, 0.5], buffers={"b": [9.0]}, determinism_flags=_WARN_DET_FLAGS)
    fail_buf = train_parity.compare_parity_arms(
        a, b_bad_buf, updates=2, config_audit=audit,
        deterministic_mode=False, nondeterministic_op="_bincount_cuda", repeat_arms=(a, b_bad_buf),
    )
    assert fail_buf["verdict"] == "failed"
    assert fail_buf["same_arm_spread"]["buffers_within_noise"] is False
    assert "buffer mismatch" in fail_buf["reason"]

    # 3. Cross-arm buffer mismatch ALSO present in same-arm repeat -> within-noise.
    a_rep_buf = _arm_payload(init_vals=[1.0], final_vals=[2.0], losses=[1.0, 0.5], buffers={"b": [2.0]}, determinism_flags=_WARN_DET_FLAGS)
    ok_rep_buf = train_parity.compare_parity_arms(
        a, b_bad_buf, updates=2, config_audit=audit,
        deterministic_mode=False, nondeterministic_op="_bincount_cuda", repeat_arms=(a_rep_buf, b_bad_buf),
    )
    assert ok_rep_buf["verdict"] == "within-noise"
    assert ok_rep_buf["same_arm_spread"]["buffers_within_noise"] is True

    # 4. Buffers not compared (missing keys from weight comparator) -> fail closed in both modes.
    orig_cmp = train_parity._compare_arm_weights

    def _no_buf_cmp(*args, **kwargs):
        res = orig_cmp(*args, **kwargs)
        res.pop("bit_identical_buffers", None)
        res.pop("compared_buffers", None)
        return res

    monkeypatch.setattr(train_parity, "_compare_arm_weights", _no_buf_cmp)
    fail_uncompared_det = train_parity.compare_parity_arms(a_strict, a_strict, updates=2, config_audit=audit)
    assert fail_uncompared_det["verdict"] == "failed"
    fail_uncompared_nd = train_parity.compare_parity_arms(
        a, b, updates=2, config_audit=audit,
        deterministic_mode=False, nondeterministic_op="_bincount_cuda", repeat_arms=(a, b),
    )
    assert fail_uncompared_nd["verdict"] == "failed"
    assert fail_uncompared_nd["same_arm_spread"]["buffers_compared"] is False
    assert "not compared" in fail_uncompared_nd["reason"]

    # 5. _run_subprocess_checked preserves detect_nondeterministic_op even when the error is >40 lines before EOF.
    monkeypatch.setattr(train_parity, "_compare_arm_weights", orig_cmp)
    long_log = tmp_path / "long-nondet.log"
    with pytest.raises(RuntimeError) as exc_info:
        train_parity._run_subprocess_checked(
            [
                sys.executable,
                "-c",
                "import sys; print('RuntimeError: _bincount_cuda does not have a deterministic implementation'); "
                "print('\\n'.join(f'noise {i}' for i in range(60))); sys.exit(1)",
            ],
            cwd=str(tmp_path),
            env=dict(os.environ),
            log_file=long_log,
            label="cbottle-3d aimip arm",
        )
    assert train_parity.detect_nondeterministic_op(str(exc_info.value)) == "_bincount_cuda"


def test_md15_script_settings_read_from_authors_script_fail_closed(tmp_path: Path) -> None:
    script = tmp_path / "train_conditional_pvae_on_era5.py"
    script.write_text("n_epochs = 103\nbatch_size = 4\nlearning_rate = 1e-3\n", encoding="utf-8")
    assert train_parity._md_script_settings(script) == {"num_epochs": 103, "batch_size": 4, "lr": 1e-3}
    script.write_text("n_epochs = 103\nbatch_size = 4\nbatch_size = 8\nlearning_rate = 1e-3\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="batch_size"):
        train_parity._md_script_settings(script)
    script.write_text("n_epochs = 103\nlearning_rate = 1e-3\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="batch_size"):
        train_parity._md_script_settings(script)


def test_md15_parity_routes_to_authors_train_model_arm() -> None:
    src = Path(train_parity.__file__).read_text(encoding="utf-8")
    assert 'model == "md-1.5":\n            arm_runner, live_audit, live_meta = _build_md_live_runner(' in src
    author = Path(train_parity.__file__).with_name("train_backends") / "md_parity_author.py"
    text = author.read_text(encoding="utf-8")
    assert "model.train_model(" in text and "num_epochs=1" in text
    assert "do_diffusion_every_n" not in text.split("model.train_model(", 1)[1].split(")", 1)[0]


def test_md15_authors_epoch_order_matches_authors_dataloader_rng_use() -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader, TensorDataset

    from aimip.train_backends.md import authors_epoch_order

    n, batch = 21, 4
    data = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3)
    torch.manual_seed(123)
    authors = [b[0] for b in DataLoader(TensorDataset(data), batch_size=batch, shuffle=True)]
    after_authors = torch.rand(4)
    torch.manual_seed(123)
    order = authors_epoch_order(torch, n, batch)
    after_ours = torch.rand(4)
    ours = [data[idx] for idx in order.split(batch)]
    assert len(ours) == len(authors) == 6
    assert all(torch.equal(a, b) for a, b in zip(ours, authors))
    assert torch.equal(after_ours, after_authors)
    src = Path(train_parity.__file__).with_name("train_backends").joinpath("md.py").read_text(encoding="utf-8")
    assert "1_000_003" not in src
    assert 'epoch_order["order"] = authors_epoch_order(torch, train["pairs"], batch)' in src
    assert 'batches("valid", authors_epoch_order(torch, valid["pairs"], batch))' in src


def test_ace2s_hiro_ace_use_authors_82aa5536_xshield_recipe() -> None:
    from aimip import train_plan

    for model in ("ace2s", "hiro-ace"):
        ref = train_parity.get_train_reference(model)
        assert ref["source"]["ref"] == "82aa5536d543b832b9b2d999d5b7ea4c20fb58dc"
        assert ref["config"]["path"].endswith("2025-11-15-ace2s-x-shield/train-x-shield-multi-step-fine-tuning.yaml")
        assert model in train_parity._ACE_PARITY_MODELS
        assert train_plan._PRECIP_LOSS_WEIGHTS[model] == 0.5
        assert train_plan._PAPER_BATCHES[model] == (8, 64)
        assert model in train_plan._XSHIELD_TUNING
    compile(train_parity._ACE_GRAPH_NORMALIZE_SCRIPT, "<ace-normalize>", "exec")
    assert '"train_n_forward_steps"' in train_parity._ACE_GRAPH_NORMALIZE_SCRIPT
    assert '"stepper_training_keys"' in train_parity._ACE_GRAPH_NORMALIZE_SCRIPT


def test_sdyff_released_variable_layout_in_both_arms() -> None:
    from aimip.train_backends import sdyff

    assert sdyff.RELEASED_IN_NAMES[0] == "HGTsfc" and len(sdyff.RELEASED_IN_NAMES) == 35
    assert len(sdyff.RELEASED_OUT_NAMES) == 34 and sdyff.RELEASED_FORCING_NAMES == ("DSWRFtoa",)
    assert sdyff.RELEASED_IN_NAMES[1:] == sdyff.RELEASED_OUT_NAMES
    src_parity = Path(train_parity.__file__).read_text(encoding="utf-8")
    src_backend = Path(sdyff.__file__).read_text(encoding="utf-8")
    assert "model.dropout_mlp=" in " ".join(sdyff.RELEASED_LAYOUT_OVERRIDES)
    assert src_parity.count("*RELEASED_LAYOUT_OVERRIDES,") == 1 and src_backend.count("*RELEASED_LAYOUT_OVERRIDES,") == 1
    assert 'verify_released_layout(str(extra["forecaster_ckpt"]))' in src_backend
    for key in ("datamodule/forcing_names", "datamodule/in_names", "datamodule/out_names", "model/dropout_mlp"):
        assert key in train_parity._SDYFF_NAMED_RECIPE_REASONS


def test_dlesym_v0_reference_parity_routing_sitecustomize_and_lfs_fetch(tmp_path: Path, monkeypatch) -> None:
    """DLESyM v0 pinned references, live runner dispatch, sitecustomize observer, and Git LFS config fetch."""
    import tarfile

    from aimip.train_backends import dlesym

    for m in ("dlesym-v0-isccp", "dlesym-aimip"):
        ref = train_parity.get_train_reference(m)
        assert ref["source"]["repo"] == "AtmosSci-DLESM/DLESyM"
        assert ref["source"]["ref"] == dlesym.DLESYM_CODE_COMMIT
        assert ref["source"]["archive_sha256"] == dlesym.DLESYM_ARCHIVE_SHA256
        assert ref["source"]["tree_sha256"] == dlesym.DLESYM_TREE_SHA256
        assert ref["config"]["path"] == "models/dlwp/.hydra/config.yaml"
        assert ref["config"]["sha256"] == dlesym.DLESYM_ATMOS_CONFIG_SHA256
        assert ref["status"] == "not-yet"
        train_parity._require_pinned_reference_for_run(m, ref)
        for not_user in ("learning_rate", "batch_size", "trainer/amp_mode", "trainer/max_norm", "trainer/lr_scheduler/T_max"):
            assert not_user not in ref["user_keys"]

    # Routing & syntax checks for observer and checkpoint comparator.
    src_parity = Path(train_parity.__file__).read_text(encoding="utf-8")
    assert "model in _DLESYM_PARITY_MODELS:\n            arm_runner, live_audit, live_meta = _build_dlesym_live_runner(" in src_parity
    compile(train_parity._DETERMINISTIC_SITECUSTOMIZE, "<sitecustomize>", "exec")
    assert "AIMIP_PARITY_DLESYM_LOG" in train_parity._DETERMINISTIC_SITECUSTOMIZE
    assert "AIMIP_PARITY_DLESYM_INIT" in train_parity._DETERMINISTIC_SITECUSTOMIZE
    compile(train_parity._CKPT_COMPARE_SCRIPT, "<ckpt-compare>", "exec")
    assert "aimip-dlesym-train" in train_parity._CKPT_COMPARE_SCRIPT

    # Git LFS pointer inside unpacked tarball fetches LFS object into ref_root/lfs/ without mutating source/.
    real_yaml = b"experiment_name: hpx64_coupled-dlwp-olr_seed0\nseed: 0\n"
    real_sha = hashlib.sha256(real_yaml).hexdigest()
    lfs_ptr = f"version https://git-lfs.github.com/spec/v1\noid sha256:{real_sha}\nsize {len(real_yaml)}\n".encode("utf-8")

    stage = tmp_path / "pkg" / "DLESyM-test"
    (stage / "models" / "dlwp" / ".hydra").mkdir(parents=True)
    (stage / "models" / "dlwp" / ".hydra" / "config.yaml").write_bytes(lfs_ptr)
    (stage / "scripts").mkdir(parents=True)
    (stage / "scripts" / "train.py").write_text("# stub\n", encoding="utf-8")
    arch = tmp_path / "dlesym.tar.gz"
    with tarfile.open(arch, "w:gz") as tf:
        tf.add(stage, arcname="DLESyM-test")
    arch_sha = hashlib.sha256(arch.read_bytes()).hexdigest()
    expected_tree_sha = train_parity._hash_source_tree(stage)

    refs_file = tmp_path / "refs.json"
    refs_file.write_text(
        json.dumps(
            {
                "schema": train_parity.REFERENCES_SCHEMA,
                "models": {
                    "dlesym-v0-isccp": {
                        "source": {
                            "repo": "AtmosSci-DLESM/DLESyM",
                            "ref": "9" * 40,
                            "archive_sha256": arch_sha,
                            "tree_sha256": expected_tree_sha,
                        },
                        "config": {"path": "models/dlwp/.hydra/config.yaml", "sha256": real_sha},
                        "entry": "python scripts/train.py",
                        "user_keys": ["output_dir", "seed"],
                        "status": "not-yet",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    fetched_urls: list[str] = []

    def _fake_urlretrieve(url: str, filename: str):
        fetched_urls.append(url)
        Path(filename).write_bytes(real_yaml)
        return filename, None

    monkeypatch.setattr(train_parity.urllib.request, "urlretrieve", _fake_urlretrieve)
    receipt = train_parity.fetch_train_reference(
        "dlesym-v0-isccp",
        data_dir=tmp_path / "data",
        archive_path=arch,
        references_path=refs_file,
    )
    assert len(fetched_urls) == 1
    assert fetched_urls[0].startswith("https://media.githubusercontent.com/media/AtmosSci-DLESM/DLESyM/")
    assert receipt["source_tree_sha256"] == expected_tree_sha
    assert Path(receipt["config_path"]).read_bytes() == real_yaml
    # Unpacked source/ still holds the untouched LFS pointer so source_tree_sha256 stays pristine.
    assert Path(receipt["source_dir"], "models/dlwp/.hydra/config.yaml").read_bytes() == lfs_ptr


def test_fme_spectral_filter_layout_canonicalized_across_fme_versions() -> None:
    torch = pytest.importorskip("torch")
    script = train_parity._FME_CKPT_COMPARE_SCRIPT
    assert "def canon(name, t):" in script and "tl = canon(name," in script and "tr = canon(name," in script
    assert "_fme_tdigest(_fme_canon(_name, _param))" in Path(train_parity.__file__).read_text(encoding="utf-8")
    old = torch.arange(3 * 4 * 5 * 2, dtype=torch.float32).reshape(3, 4, 5, 2)  # (in, out, nlat, 2)
    new = old.unsqueeze(0).permute(0, 3, 2, 1, 4)  # fme 2026.5 (group, nlat, out, in, 2)
    assert tuple(new.shape) == (1, 5, 4, 3, 2)
    assert torch.equal(new[0, 2, 1, 0], old[0, 1, 2])  # same (in=0, out=1, lat=2) entry


def test_sdyff_frozen_interpolator_kept_beside_authors_checkpoints() -> None:
    from aimip.train_backends import sdyff

    src = Path(sdyff.__file__).read_text(encoding="utf-8")
    assert sdyff.FROZEN_INTERPOLATOR_FILE == "frozen-interpolator.pt"
    assert "pl_module.model.interpolator.state_dict().items()}, ipol_file" in src
    assert "ipol_sd = torch.load(ipol_file, map_location=\"cpu\", weights_only=True)" in src


def test_ace_order_pinned_sample_cap_for_fme_2026_1_arms() -> None:
    src = Path(train_parity.__file__).read_text(encoding="utf-8")
    assert "order_pinned_cap = bool(stepper_holds_training and subset_samples is not None)" in src
    assert src.count("if is_legacy_fme or order_pinned_cap:") == 2
    cfg = {"train_loader": {"dataset": {"data_path": "x"}, "sample_with_replacement": 5},
           "validation_loader": {"dataset": {"data_path": "y"}, "sample_with_replacement": 1}}
    assert train_parity._apply_legacy_fme_sample_cap(cfg, updates=5, batch_size=1, subset_samples=1) == 5
    assert cfg["train_loader"]["dataset"]["subset"] == {"start": 0, "stop": 1}
    assert "sample_with_replacement" not in cfg["train_loader"] and cfg["max_epochs"] == 5


def test_samudra24_reference_parity_routing_sitecustomize_and_ckpt_compare() -> None:
    """samudra-om4 2024 pinned reference, live runner dispatch, sitecustomize observer, and ckpt comparator."""
    from aimip.train_backends import samudra

    ref = train_parity.get_train_reference("samudra-om4")
    assert ref["source"]["repo"] == "M2LInES/Samudra"
    assert ref["source"]["ref"] == samudra.SAMUDRA24_CODE_COMMIT
    assert ref["source"]["archive_sha256"] == samudra.SAMUDRA24_ARCHIVE_SHA256
    assert ref["source"]["tree_sha256"] == samudra.SAMUDRA24_TREE_SHA256
    assert ref["config"]["path"] == samudra.SAMUDRA24_CONFIG_RELPATH
    assert ref["config"]["sha256"] == samudra.SAMUDRA24_CONFIG_SHA256
    assert ref["status"] == "not-yet"
    train_parity._require_pinned_reference_for_run("samudra-om4", ref)
    for not_user in ("lr", "batch_size", "hist", "region", "scheduler", "T", "unet/ch_width", "unet/n_out", "N_samples"):
        assert not_user not in ref["user_keys"]

    src_parity = Path(train_parity.__file__).read_text(encoding="utf-8")
    assert 'elif not lora and model == "samudra-om4":\n            arm_runner, live_audit, live_meta = _build_samudra_live_runner(' in src_parity
    compile(train_parity._DETERMINISTIC_SITECUSTOMIZE, "<sitecustomize>", "exec")
    assert "AIMIP_PARITY_SAMUDRA_LOG" in train_parity._DETERMINISTIC_SITECUSTOMIZE
    assert "AIMIP_PARITY_SAMUDRA_INIT" in train_parity._DETERMINISTIC_SITECUSTOMIZE
    compile(train_parity._CKPT_COMPARE_SCRIPT, "<ckpt-compare>", "exec")
    assert "aimip-samudra-train" in train_parity._CKPT_COMPARE_SCRIPT
    assert "expected_opt_step" in train_parity._CKPT_COMPARE_SCRIPT
    assert 'ck.get("optimizer")' in train_parity._CKPT_COMPARE_SCRIPT

    import inspect

    runner_src = inspect.getsource(train_parity._build_samudra_live_runner)
    assert 'n_forward_steps=int(exp_cfg["steps"])' in runner_src
    assert "n_forward_steps=2" not in runner_src


def test_review_446_ace_records_against_yaml_and_sdyff_in_memory_interpolator_checks() -> None:
    src = Path(train_parity.__file__).read_text(encoding="utf-8")
    assert 'if model in ("hiro-acev2", "ace2s", "hiro-ace"):' in src
    assert '"against": "authors\' YAML"' in src
    assert 'raise RuntimeError("aimip parity: frozen interpolator changed during the authors\' run")' in src
    from aimip.train_backends import sdyff

    backend = Path(sdyff.__file__).read_text(encoding="utf-8")
    assert "self._ipol_digest0 = _state_dict_digest(pl_module.model.interpolator.state_dict())" in backend
    assert 'raise ExecutionError("Frozen interpolator changed during this training segment.")' in backend


def test_review_448_dlesym_and_samudra_audit_actual_launch_overrides() -> None:
    """DLESyM and Samudra runners audit actual per-arm launch overrides and catch planted diffs."""
    import inspect

    from aimip.train_backends import dlesym, samudra

    dl_src = inspect.getsource(train_parity._build_dlesym_live_runner)
    assert "dlesym.build_dlesym_aimip_overrides(" in dl_src
    assert "dlesym.build_dlesym_hydra_overrides(" in dl_src
    assert "audit_overrides_against_authors(" in dl_src
    assert '{"aimip": _overrides_to_dict(ours_ov), "author": _overrides_to_dict(author_ov)}' in dl_src
    assert "build_dlesym_audit_config(" not in dl_src

    sm_src = inspect.getsource(train_parity._build_samudra_live_runner)
    assert "--verify-release-overrides" in sm_src
    assert "samudra.build_samudra24_aimip_overrides(" in sm_src
    assert "samudra.build_samudra24_hydra_overrides(" in sm_src
    assert "audit_overrides_against_authors(" in sm_src
    assert '{"aimip": _overrides_to_dict(ours_ov), "author": _overrides_to_dict(author_ov)}' in sm_src
    assert "build_samudra24_audit_config(" not in sm_src
    assert '"release_overrides_from_checkpoint"' in sm_src

    # 1. DLESyM: actual per-arm launch overrides pass with 0 unexplained keys; planted differing key is caught.
    dl_ref = train_parity.get_train_reference("dlesym-v0-isccp")
    dl_raw = {"batch_size": 14, "learning_rate": 2.0e-4}
    dl_splits = {
        "train_date_start": "2000-01-01T00:00:00",
        "train_date_end": "2000-01-11T09:00:00",
        "val_date_start": "2000-01-11T12:00:00",
        "val_date_end": "2000-01-14T21:00:00",
        "test_date_start": "2000-01-11T12:00:00",
        "test_date_end": "2000-01-14T21:00:00",
    }
    dl_plan = {"schedule": {"batch_size": 14, "lr": 2.0e-4, "seed": 0, "epochs": 1, "num_data_workers": 0}}
    dl_ours_ov = dlesym.build_dlesym_aimip_overrides(
        dl_plan, raw_cfg=dl_raw, exp_dir="/tmp/ours/train", zarr_dir="/tmp/z", dataset_name="ds", splits=dl_splits
    )
    dl_auth_ov = dlesym.build_dlesym_hydra_overrides(
        output_dir="/tmp/author/exp",
        seed=0,
        zarr_dir="/tmp/z",
        dataset_name="ds",
        splits=dl_splits,
        max_epochs=1,
        num_workers=0,
        checkpoint_name="init.ckpt",
        load_weights_only=True,
        hydra_run_dir="/tmp/author/hydra_run",
    )
    dl_smoke = list(train_parity._DLESYM_NAMED_RECIPE_REASONS.keys())
    dl_vs = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(dl_ours_ov), "author": train_parity._overrides_to_dict(dl_auth_ov)},
        user_keys=dl_ref["user_keys"],
        smoke_keys=dl_smoke,
        named_reasons=train_parity._DLESYM_NAMED_RECIPE_REASONS,
    )
    dl_arm = train_parity.diff_configs(
        train_parity._overrides_to_dict(dl_auth_ov),
        train_parity._overrides_to_dict(dl_ours_ov),
        user_keys=dl_ref["user_keys"],
        smoke_keys=dl_smoke,
        named_reasons=train_parity._DLESYM_NAMED_RECIPE_REASONS,
    )
    assert dl_vs["counts"]["x"] == 0 and dl_arm["counts"]["x"] == 0
    assert any(r["key"] == "hydra/run/dir" and r["classification"] == "s" for r in dl_arm["diffs"])

    # Plant a differing batch_size in ours plan -> must appear as unexplained in BOTH vs_defaults and arm_diff.
    dl_bad_plan = {"schedule": {"batch_size": 8, "lr": 2.0e-4, "seed": 0, "epochs": 1, "num_data_workers": 0}}
    dl_bad_ov = dlesym.build_dlesym_aimip_overrides(
        dl_bad_plan, raw_cfg=dl_raw, exp_dir="/tmp/ours/train", zarr_dir="/tmp/z", dataset_name="ds", splits=dl_splits
    )
    dl_bad_vs = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(dl_bad_ov), "author": train_parity._overrides_to_dict(dl_auth_ov)},
        user_keys=dl_ref["user_keys"],
        smoke_keys=dl_smoke,
        named_reasons=train_parity._DLESYM_NAMED_RECIPE_REASONS,
    )
    dl_bad_arm = train_parity.diff_configs(
        train_parity._overrides_to_dict(dl_auth_ov),
        train_parity._overrides_to_dict(dl_bad_ov),
        user_keys=dl_ref["user_keys"],
        smoke_keys=dl_smoke,
        named_reasons=train_parity._DLESYM_NAMED_RECIPE_REASONS,
    )
    assert any(r["key"] == "batch_size" for r in dl_bad_vs["unexplained"])
    assert any(r["key"] == "batch_size" for r in dl_bad_arm["unexplained"])

    # 2. Samudra: actual per-arm launch overrides cover compute/exp/wandb/mode/hydra/run/dir and catch planted lr diff.
    sm_ref = train_parity.get_train_reference("samudra-om4")
    sm_ours_ov = samudra.build_samudra24_hydra_overrides(
        output_dir="/tmp/ours/train",
        nets_dir="/tmp/ours/train/saved_nets",
        data_dir="/tmp/z24",
        run_name="aimip-samudra24",
        epochs=56,
        rand_seed=0,
        n_samples=29,
        n_val=24,
        num_workers=0,
        resume_ckpt_path="/tmp/ckpt.pt",
        batch_size=4,
        lr=None,
        t_period=70,
        include_hydra_run_dir=False,
    )
    sm_auth_ov = samudra.build_samudra24_hydra_overrides(
        output_dir="/tmp/author/exp",
        nets_dir="/tmp/author/exp/saved_nets",
        data_dir="/tmp/z24",
        run_name="author-samudra24",
        epochs=56,
        rand_seed=0,
        n_samples=29,
        n_val=24,
        num_workers=0,
        resume_ckpt_path="/tmp/ckpt.pt",
        batch_size=4,
        lr=None,
        t_period=70,
        include_hydra_run_dir=True,
        hydra_run_dir="/tmp/author/hydra_run",
    )
    sm_smoke = list(train_parity._SAMUDRA_NAMED_RECIPE_REASONS.keys())
    sm_vs = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(sm_ours_ov), "author": train_parity._overrides_to_dict(sm_auth_ov)},
        user_keys=sm_ref["user_keys"],
        smoke_keys=sm_smoke,
        named_reasons=train_parity._SAMUDRA_NAMED_RECIPE_REASONS,
    )
    sm_arm = train_parity.diff_configs(
        train_parity._overrides_to_dict(sm_auth_ov),
        train_parity._overrides_to_dict(sm_ours_ov),
        user_keys=sm_ref["user_keys"],
        smoke_keys=sm_smoke,
        named_reasons=train_parity._SAMUDRA_NAMED_RECIPE_REASONS,
    )
    assert sm_vs["counts"]["x"] == 0 and sm_arm["counts"]["x"] == 0
    audited_keys = {r["key"] for r in sm_vs["diffs"]}
    for must_have in ("compute", "exp", "wandb/mode", "hydra/run/dir", "unet/ch_width"):
        assert must_have in audited_keys
    assert any(r["key"] == "hydra/run/dir" and r["classification"] == "s" for r in sm_arm["diffs"])

    # Plant a differing lr in ours overrides -> caught as unexplained in BOTH vs_defaults and arm_diff.
    sm_bad_ov = [*sm_ours_ov, "lr=0.001"]
    sm_bad_vs = train_parity.audit_overrides_against_authors(
        {"aimip": train_parity._overrides_to_dict(sm_bad_ov), "author": train_parity._overrides_to_dict(sm_auth_ov)},
        user_keys=sm_ref["user_keys"],
        smoke_keys=sm_smoke,
        named_reasons=train_parity._SAMUDRA_NAMED_RECIPE_REASONS,
    )
    sm_bad_arm = train_parity.diff_configs(
        train_parity._overrides_to_dict(sm_auth_ov),
        train_parity._overrides_to_dict(sm_bad_ov),
        user_keys=sm_ref["user_keys"],
        smoke_keys=sm_smoke,
        named_reasons=train_parity._SAMUDRA_NAMED_RECIPE_REASONS,
    )
    assert any(r["key"] == "lr" for r in sm_bad_vs["unexplained"])
    assert any(r["key"] == "lr" for r in sm_bad_arm["unexplained"])
