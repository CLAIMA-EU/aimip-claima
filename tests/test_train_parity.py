import importlib.util
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def parity():
    script = Path(__file__).resolve().parents[1] / "tools/train-parity/parity.py"
    spec = importlib.util.spec_from_file_location("parity", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_relative_distance_uses_all_reference_weights_including_imaginary_parts(parity):
    torch = pytest.importorskip("torch")
    from aimip.train_exec import _tensor_digest

    ref = {"bias": torch.tensor([0.]), "spectral": torch.tensor([3+4j])}
    ours = {"bias": torch.tensor([3.]), "spectral": torch.tensor([3+8j])}
    initial = {k: _tensor_digest(torch.ones_like(v)) for k, v in ref.items()}
    metrics = parity.weight_metrics(ours, ref, initial)
    assert metrics["reference_weight_l2"] == metrics["weight_difference_l2"] == 5
    assert metrics["relative_weight_difference_l2"] == 1
    assert not metrics["bit_identical_final_weights"]


def test_comparison_allows_only_assigned_experiment_dirs(parity, tmp_path):
    expected = {"experiment_dir": str(tmp_path / "reference"), "optimization": {"lr": 0.001}}
    actual = {"experiment_dir": str(tmp_path / "ours/train"), "optimization": {"lr": 0.002}}
    with pytest.raises(ValueError, match="experiment_dir"):
        parity.check_experiment_dirs(expected.copy(), expected.copy(), tmp_path)
    parity.check_experiment_dirs(expected, actual, tmp_path)
    assert [row["key"] for row in parity.changes(expected, actual)] == ["/optimization/lr"]


def test_observed_losses_round_trip_below_display_precision(parity, tmp_path, caplog):
    torch = pytest.importorskip("torch")
    null = pytest.importorskip("fme.core.optimization").NullOptimization
    from aimip.train_exec import observe_smoke_batch_losses

    expected = [torch.tensor(0.7383 + i * 1e-6, dtype=torch.float32) for i in range(5)]
    stepper = SimpleNamespace(train_on_batch=lambda data, optimization: SimpleNamespace(get_metrics=lambda: {"loss": data}))
    observe_smoke_batch_losses(stepper)
    with caplog.at_level(logging.INFO):
        stepper.train_on_batch(torch.tensor(22.), optimization=object.__new__(null))
        for value in expected:
            result = stepper.train_on_batch(value, optimization=object())
            assert result.get_metrics()["loss"] is value
    log = tmp_path / "out.log"
    log.write_text(caplog.text)
    assert parity.losses(log) == [x.item() for x in expected]
    assert len(set(parity.losses(log))) == 5


@pytest.mark.parametrize("steps", [[], [1, 2, 3, 4], [1, 2, 2, 4, 5], [2, 1, 3, 4, 5], list(range(1, 7))])
def test_rounded_or_incomplete_evidence_cannot_pass(parity, tmp_path, steps):
    log = tmp_path / "out.log"
    rounded = [f"Step {i}: {{'batch_loss': tensor(0.7383, device='cuda:0')}}" for i in range(1, 6)]
    records = ["AIMIP_SMOKE_UPDATE " + json.dumps({"step": i, "loss_hex": (0.7383).hex()}) for i in steps]
    log.write_text("\n".join(rounded + records))
    with pytest.raises(ValueError):
        parity.losses(log)


def test_shield_pair_preserves_release_weights_and_other_correctors(parity, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from aimip.train_plan import sha256_file

    donor = tmp_path / "release.tar"
    weights = torch.tensor([1.0, -2.0])
    energy = {"method": "constant_temperature", "constant_unaccounted_heating": 1.13}
    rest = {"conserve_dry_air": True, "moisture_budget_correction": "advection_and_precipitation"}
    step = {"type": "single_module", "config": {"corrector": {**rest, "total_energy_budget_correction": energy}}}
    torch.save({"stepper": {"config": {"step": step}, "step": {"module": {"w": weights}}}}, donor)
    release_sha = sha256_file(str(donor))
    source = tmp_path / "one-step.yaml"
    source.write_text("stepper: {step: {config: {corrector: {conserve_dry_air: true}}}}")
    monkeypatch.setattr(parity, "SHIELD_RELEASE_SHA256", release_sha)
    monkeypatch.setitem(parity.AUTHOR_YAML_SHA256, "ace2s-shield-plus", sha256_file(str(source)))
    (tmp_path / "donor").mkdir()
    plan = {"model": "ace2s-shield-plus", "init": {"checkpoint_source": "published",
            "checkpoint_path": str(donor), "checkpoint_sha256": release_sha}}
    (tmp_path / "donor/train-plan.json").write_text(json.dumps(plan))
    parity.shield_initial(tmp_path, source)
    derived = tmp_path / "shield-paper-initial.tar"
    state = torch.load(derived, map_location="cpu", weights_only=False)["stepper"]
    assert state["config"]["step"]["config"]["corrector"] == rest
    assert torch.equal(state["step"]["module"]["w"], weights)
    assert sha256_file(str(donor)) == release_sha
    receipt = parity.read(tmp_path / "identity.json")
    assert receipt["source_checkpoint_sha256"] == release_sha
    assert receipt["shared_initial_sha256"] == sha256_file(str(derived))
    assert receipt["release_corrector"]["total_energy_budget_correction"] == energy
