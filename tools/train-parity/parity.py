"""Cluster-only preparation and comparison for the three paired A100 jobs."""
import copy
import dataclasses
import json
import math
import sys
from pathlib import Path

import yaml


AUTHOR_YAML_SHA256 = {
    "ace2-era5": "58a5c6bbdf72c50269743155d009069cff4482e60358d56193de293174bce259",
    "ace2s-shield-plus": "e27a611a541ba9f9ae5d6d1737979b6c43b4aae2269a174c2f0d9b9fb5eabb23",
    "hiro-acev2": "09dd0ff196f0e10d3e122a4e87c13693cb18109a12d6902a1275907952bc7fa4",
}
SHIELD_RELEASE_SHA256 = "4d11bf3ceb714d2c0ca971a5a7c1304efeab01f70edfe8a318e7816af0fbab25"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def changes(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        rows = []
        for key in sorted(left.keys() | right.keys()):
            rows.extend(changes(left.get(key, "<absent>"), right.get(key, "<absent>"), f"{path}/{key}"))
        return rows
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [row for i, (a, b) in enumerate(zip(left, right)) for row in changes(a, b, f"{path}/{i}")]
    return [] if left == right else [{"key": path, "author": left, "aimip": right}]


def stepper_from_paper(paper, statistics):
    graph = copy.deepcopy(paper["stepper"])
    cfg = graph["step"]["config"]
    if set(cfg["normalization"]) != {"network", "residual"}:
        raise ValueError("Unknown normalization contract in author YAML")
    cfg["normalization"] = copy.deepcopy(statistics)
    return graph


def audited_changes(author, generated):
    rows = changes(author, generated)
    for row in rows:
        path = row["key"]
        root = path.split("/")[1]
        if root == "stepper":
            reason = "u: shared checkpoint or its scaling statistics; resolved architecture checked independently"
        elif root in {"optimization", "n_forward_steps"}:
            reason = "equivalent fme schema or optimizer alias; effective keys checked independently"
        elif root == "stepper_training" and "/parameter_init" in path:
            reason = "u: identical measured initialization"
        elif root == "stepper_training" and "/n_forward_steps" in path:
            reason = "s: fixed comparison horizon, or equivalent relocation of the ERA5 two-step setting"
        elif root in {"train_loader", "validation", "validation_loader"}:
            reason = "s: common synthetic split, single example, worker and sampling settings"
        elif root in {"train_evaluation_samples", "inference", "checkpoint_every_n_batches", "log_train_every_n_batches"}:
            reason = "s: five-update measurement and bounded evaluation"
        elif root in {"experiment_dir", "max_epochs", "segment_epochs", "seed", "logging"}:
            reason = "u: job location, run length, seed and local logging"
        else:
            reason = "schema default only if effective-config-diff is empty; otherwise x"
        row["classification"] = reason
    return rows


def normalized_graph(graph):
    from fme.ace.stepper.single_module import StepperConfig
    from fme.core.registry.module import ModuleSelector

    resolved = StepperConfig.from_state(copy.deepcopy(graph)).as_loaded_dict()
    cfg = resolved["step"]["config"]
    if resolved["step"]["type"] == "single_module":
        builder = cfg["builder"]
        builder["config"] = dataclasses.asdict(ModuleSelector(**builder).module_config)
    return resolved


def seed_inputs(work, source):
    from fme.core.device import force_cpu
    from fme.core.distributed.distributed import Distributed
    from aimip.train_exec import generate_synthetic_data
    from aimip.train_plan import phase1_scratch_stepper, sha256_file

    donor_plan = read(work / "donor/train-plan.json")
    donor = donor_plan["init"]["checkpoint_path"]
    if sha256_file(donor) != "0e2522df5a8db087f18bcebea6e88277cea7c3b71892b868c427aca27673edc2":
        raise ValueError("Unexpected ACE2-ERA5 statistics donor")
    if sha256_file(str(source)) != AUTHOR_YAML_SHA256["ace2-era5"]:
        raise ValueError("Expected the original Phase-1 training YAML")
    paper = yaml.safe_load(source.read_text())
    with force_cpu(), Distributed.context():
        graph = phase1_scratch_stepper(donor)
        independent = stepper_from_paper(paper, graph["step"]["config"]["normalization"])
        if normalized_graph(graph) != normalized_graph(independent):
            raise ValueError("Packaged scratch architecture differs from supplied Phase-1 YAML")
        builder = graph["step"]["config"]["builder"]
        assert (builder["type"], builder["config"]["embed_dim"], builder["config"]["noise_embed_dim"]) == (
            "NoiseConditionedSFNO", 384, 0)
        generate_synthetic_data(donor_plan)
        donor_cfg = yaml.safe_load((work / "donor/train-config.yaml").read_text())
        paper.update(stepper=independent, inference=None, train_loader=donor_cfg["train_loader"],
                     validation_loader=donor_cfg["validation_loader"])
        (work / "initialization.yaml").write_text(yaml.safe_dump(paper))


def fresh(work):
    """Serialize the fresh graph with the older trainer so both versions can read it."""
    import os
    import torch
    import dacite
    import fme
    from fme.ace.train.train_config import TrainBuilders, TrainConfig
    from fme.core.device import force_cpu
    from fme.core.distributed.distributed import Distributed
    from fme.core.rand import set_seed
    from aimip.train_plan import sha256_file

    if fme.__version__ != "2026.1.1" or Path(fme.__file__).resolve().parent != Path(os.environ["PARITY_FME_SOURCE"]) / "fme":
        raise ValueError("Fresh initialization must use the staged Phase-1 trainer")
    raw = yaml.safe_load((work / "initialization.yaml").read_text())
    with force_cpu(), Distributed.context():
        cfg = dacite.from_dict(TrainConfig, raw, config=dacite.Config(strict=True))
        dataset = TrainBuilders(cfg).get_train_data()
        set_seed(0)
        model = cfg.stepper.get_stepper(dataset.dataset_info)
        shared = work / "fresh-phase1.tar"
        torch.save({"stepper": model.get_state()}, shared)
    write(work / "identity.json", {"model": "Phase-1 recipe parity, not Phase-1 weights",
          "statistics_donor_sha256": read(work / "donor/train-plan.json")["init"]["checkpoint_sha256"],
          "initialization": "fresh Phase-1 architecture, fme seed 0", "shared_initial_sha256": sha256_file(str(shared))})


def shield_initial(work, source):
    """Keep the release tensors and use the training corrector for this pair of jobs."""
    import torch
    from aimip.train_plan import sha256_file

    plan = read(work / "donor/train-plan.json")
    donor = plan["init"]["checkpoint_path"]
    if (plan["model"] != "ace2s-shield-plus" or plan["init"]["checkpoint_source"] != "published"
            or plan["init"]["checkpoint_sha256"] != SHIELD_RELEASE_SHA256
            or sha256_file(donor) != SHIELD_RELEASE_SHA256):
        raise ValueError("Expected the pinned published SHiELD+ checkpoint")
    if sha256_file(str(source)) != AUTHOR_YAML_SHA256["ace2s-shield-plus"]:
        raise ValueError("Expected the pinned SHiELD+ one-step training YAML")
    paper_corrector = yaml.safe_load(source.read_text())["stepper"]["step"]["config"]["corrector"]
    key = "total_energy_budget_correction"
    if key in paper_corrector:
        raise ValueError("Recheck the explicit energy correction in the author YAML")

    state = torch.load(donor, weights_only=False, map_location="cpu")["stepper"]
    step = state["config"]["step"]
    if step["type"] != "single_module":
        raise ValueError("Expected the published SHiELD+ single-module stepper")
    corrector = step["config"]["corrector"]
    before = copy.deepcopy(corrector)
    # At the authors' trainer commit 4ca6589b the omitted energy correction defaults to None.
    corrector.pop(key, None)
    shared = work / "shield-paper-initial.tar"
    with shared.open("xb") as out:
        torch.save({"stepper": state}, out)
    write(work / "identity.json", {
        "source_checkpoint_sha256": SHIELD_RELEASE_SHA256, "shared_initial_sha256": sha256_file(str(shared)),
        "author_yaml_sha256": AUTHOR_YAML_SHA256["ace2s-shield-plus"],
        "release_corrector": before, "paired_initial_corrector": corrector,
        "effective_paper_energy_correction": None,
    })


def check_experiment_dirs(expected, actual, work):
    for config, destination in ((expected, work / "reference"), (actual, work / "ours/train")):
        if config.pop("experiment_dir", None) != str(destination):
            raise ValueError(f"Expected experiment_dir {destination}")


def prepare(work, source):
    from aimip.train_plan import training_fme, sha256_file

    plan = read(work / "ours/train-plan.json")
    model = plan["model"]
    if sha256_file(str(source)) != AUTHOR_YAML_SHA256[model]:
        raise ValueError(f"Wrong author YAML for {model}")
    paper = yaml.safe_load(source.read_text())
    cfg = copy.deepcopy(paper)
    ours = yaml.safe_load((work / "ours/train-config.yaml").read_text())
    initial = plan["init"]["checkpoint_path"]
    if ours["stepper"] != {"checkpoint_path": initial}:
        raise ValueError("Generated trainer selected a different graph from the shared checkpoint")
    if sha256_file(initial) != plan["init"]["checkpoint_sha256"]:
        raise ValueError("Initial checkpoint changed")
    with training_fme(plan["fme_version"], model):
        from fme.ace.stepper.single_module import load_stepper_config
        from fme.core.device import force_cpu
        with force_cpu():
            graph = load_stepper_config(initial).as_loaded_dict()
            donor_cfg = graph["step"]["config"]
            while "wrapped_step" in donor_cfg:
                donor_cfg = donor_cfg["wrapped_step"]["config"]
            cfg["stepper"] = stepper_from_paper(paper, donor_cfg["normalization"])
            graph_diff = changes(normalized_graph(cfg["stepper"]), normalized_graph(graph))
    write(work / "stepper-diff.json", graph_diff)
    if graph_diff:
        raise ValueError(f"Author architecture differs from the shared checkpoint; inspect {work}/stepper-diff.json")
    if model in {"ace2-era5", "ace2s-shield-plus"}:
        if plan["init"]["checkpoint_sha256"] != read(work / "identity.json")["shared_initial_sha256"]:
            raise ValueError(f"{model} must use the prepared shared initialization")

    # Start with the original YAML. Replace only job/data/measurement controls;
    # optimizer, loss, EMA, ensemble, model and all channel lists stay independent.
    cfg.update(experiment_dir=str(work / "reference"), seed=0, max_epochs=2, segment_epochs=1,
               log_train_every_n_batches=1, checkpoint_every_n_batches=5, train_evaluation_samples=1,
               inference=[] if model == "hiro-acev2" else None)
    cfg["logging"]["log_to_wandb"] = False
    for split in ("train", "valid"):
        if split == "train":
            loader = cfg["train_loader"]
        elif model == "hiro-acev2":
            loader = cfg["validation"]["loader"]
        else:
            loader = cfg["validation_loader"]
        data = {"data_path": plan["data"][split]["path"], "engine": "netcdf4", "file_pattern": "*.nc"}
        if model == "ace2-era5" and split == "valid":
            data["subset"] = {"step": 3}
        loader.update(dataset=data, batch_size=1, num_data_workers=0,
                      sample_with_replacement=5 if split == "train" else 1)
        loader.pop("prefetch_factor", None)
    cfg["stepper_training"]["parameter_init"] = {"weights_path": initial}
    if model == "hiro-acev2":
        cfg["stepper_training"]["n_forward_steps"] = 1
        control = copy.deepcopy(cfg)
        control["experiment_dir"] = str(work / "buffered")
        (work / "buffered.yaml").write_text(yaml.safe_dump(control))
        cfg["train_loader"]["time_buffer"] = 0
    (work / "reference.yaml").write_text(yaml.safe_dump(cfg))
    write(work / "raw-yaml-diff.json", audited_changes(paper, ours))
    write(work / "reference-overrides.json", audited_changes(paper, cfg))
    # Also compare everything outside the graph after normalizing documented
    # schema/default aliases. A surprising change aborts before consuming a GPU.
    expected = copy.deepcopy(cfg)
    actual = copy.deepcopy(ours)
    check_experiment_dirs(expected, actual, work)
    expected.pop("stepper")
    actual.pop("stepper")
    if "n_forward_steps" in expected:
        expected["stepper_training"]["n_forward_steps"] = expected.pop("n_forward_steps")
    for side in (expected, actual):
        if side["optimization"]["optimizer_type"] == "FusedAdam":
            side["optimization"]["optimizer_type"] = "AdamW"
            side["optimization"]["kwargs"]["fused"] = True
        side.setdefault("evaluate_before_training", False)
        side["train_loader"].setdefault("time_buffer", 0)
        side["stepper_training"]["loss"].setdefault("kwargs", {})
        for key in ("project", "entity", "wandb_dir_in_experiment_dir"):
            side["logging"].pop(key, None)
    residual = changes(expected, actual)
    write(work / "effective-config-diff.json", residual)
    if residual:
        raise ValueError(f"Unexplained training-config differences: {residual}")
    write(work / "inputs.json", {"author_yaml": str(source), "author_sha256": sha256_file(str(source)),
                                 "model": model, "checkpoint_sha256": sha256_file(initial)})


def losses(path):
    values = []
    for line in path.read_text().splitlines():
        _, marker, payload = line.partition("AIMIP_SMOKE_UPDATE ")
        if marker:
            record = json.loads(payload)
            if type(record["step"]) is not int or record["step"] != len(values) + 1:
                raise ValueError(f"Unexpected optimizer update {record['step']} in {path}")
            value = float.fromhex(record["loss_hex"])
            if not math.isfinite(value) or value.hex() != record["loss_hex"]:
                raise ValueError(f"Invalid full-precision loss for update {record['step']} in {path}")
            values.append(value)
    if len(values) != 5:
        raise ValueError(f"Expected five finite full-precision loss records in {path}, found {values}")
    return values


def final_weights(path, names):
    import torch
    from aimip.lora import _find_all_module_state_dicts

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["num_batches_seen"] != 5:
        raise ValueError(f"Wrong update count in {path}: {ck['num_batches_seen']}")
    state = ck["optimization"]["optimizer_state_dict"]["state"]
    steps = {float(slot["step"]) for slot in state.values()}
    if steps != {5}:
        raise ValueError(f"Expected five AdamW updates in {path}, observed {steps}")
    modules = _find_all_module_state_dicts(ck["stepper"])
    out = {}
    for key in names:
        index, name = key.split(".", 1)
        out[key] = modules[int(index)][1][name]
    return out


def data_digests(work):
    from aimip.train_plan import sha256_file

    data = read(work / "ours/train-plan.json")["data"]
    return {split: sha256_file(str(Path(spec["path"]) / "data.nc")) for split, spec in data.items()}


def weight_metrics(a, b, initial):
    import torch
    from aimip.train_exec import _tensor_digest

    squares = []
    reference_squares = []
    equal = True
    changed_a = changed_b = 0
    for name, left in a.items():
        right = b[name]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f"Parameter shape or type mismatch: {name}")
        dtype = torch.complex128 if left.is_complex() else torch.float64
        reference = right.to(dtype)
        squares.append((left.to(dtype) - reference).abs().square().sum().item())
        reference_squares.append(reference.abs().square().sum().item())
        left_hash, right_hash = _tensor_digest(left), _tensor_digest(right)
        equal &= left_hash == right_hash
        changed_a += left_hash != initial[name]
        changed_b += right_hash != initial[name]
    if min(changed_a, changed_b) == 0:
        raise ValueError("Weights did not update in both runs")
    norm = math.sqrt(math.fsum(squares))
    reference_norm = math.sqrt(math.fsum(reference_squares))
    if not math.isfinite(norm) or not math.isfinite(reference_norm) or reference_norm == 0:
        raise ValueError("Cannot normalize the weight difference by the reference trainable-parameter norm")
    return {"optimizer_updates": 5, "weight_difference_l2": norm, "reference_weight_l2": reference_norm,
            "relative_weight_difference_l2": norm / reference_norm, "bit_identical_final_weights": equal,
            "compared_parameters": len(initial), "changed_tensors": [changed_a, changed_b]}


def compare_repeats(first, second):
    """Compare each trainer with itself across two retained SHiELD+ jobs."""
    if first.resolve() == second.resolve():
        raise ValueError("Supply two different jobs")
    initial = read(first / "ours/train-state/smoke-initial.json")["trainable"]
    source_hashes = read(first / "reference-initial.json")["source_sha256"]
    baseline = read(first / "ours/train-plan.json")
    hashes = read(first / "data-before-reference.json")
    for work in (first, second):
        plan = read(work / "ours/train-plan.json")
        reference_initial = read(work / "reference-initial.json")
        if (plan["model"] != "ace2s-shield-plus" or plan["fme_version"] != baseline["fme_version"]
                or plan["schedule"] != baseline["schedule"] or data_digests(work) != hashes
                or read(work / "data-before-reference.json") != hashes
                or read(work / "inputs.json")["author_sha256"] != AUTHOR_YAML_SHA256[plan["model"]]
                or read(work / "identity.json")["source_checkpoint_sha256"] != SHIELD_RELEASE_SHA256
                or reference_initial["source_sha256"] != source_hashes or reference_initial["trainable"] != initial
                or read(work / "ours/train-state/smoke-initial.json")["trainable"] != initial):
            raise ValueError(f"Repeat identity, schedule, trainer or data mismatch in {work}")
    report = {"first_job": str(first), "second_job": str(second)}
    for arm in ("ours/train", "reference"):
        path = Path(arm) / "training_checkpoints/ckpt.tar"
        report[arm] = weight_metrics(final_weights(first / path, initial), final_weights(second / path, initial), initial)
        print(arm, json.dumps(report[arm]), flush=True)
    write(second / "parity-repeat-weights.json", report)


def compare(work, *, weights_only=False):
    plan = read(work / "ours/train-plan.json")
    initial = read(work / "ours/train-state/smoke-initial.json")["trainable"]
    a = final_weights(work / "ours/train/training_checkpoints/ckpt.tar", initial)
    if not weights_only:
        x = losses(work / "ours/train/out.log")
    fingerprints = data_digests(work)
    if fingerprints != read(work / "data-before-reference.json"):
        raise ValueError("Shared synthetic training or validation data changed during the comparison")
    result = {"data_sha256": fingerprints, "loss_evidence": "unassessed" if weights_only else "native scalar hex"}
    for arm in (["reference", "buffered"] if plan["model"] == "hiro-acev2" else ["reference"]):
        if not initial or read(work / f"{arm}-initial.json")["trainable"] != initial:
            raise ValueError(f"Missing or unequal initial parameters for {arm}")
        b = final_weights(work / arm / "training_checkpoints/ckpt.tar", initial)
        result[arm] = weight_metrics(a, b, initial)
        if not weights_only:
            y = losses(work / arm / "out.log")
            rows = [{"step": i, "aimip": v, "author": w,
                     "relative": abs(v-w) / max(abs(w), 1e-30)} for i, (v, w) in enumerate(zip(x, y), 1)]
            for row in rows:
                print(arm, json.dumps(row), flush=True)
            result[arm].update(losses=rows, max_relative_loss_difference=max(r["relative"] for r in rows),
                               exact_logged_losses=x == y)
        print(arm, "weight_difference_l2", result[arm]["weight_difference_l2"],
              "reference_weight_l2", result[arm]["reference_weight_l2"],
              "relative_weight_difference_l2", result[arm]["relative_weight_difference_l2"],
              "bit_identical", result[arm]["bit_identical_final_weights"], flush=True)
        del b
    if weights_only:
        write(work / "parity-weights.json", result)
        return
    write(work / "parity.json", result)
    if result["reference"]["max_relative_loss_difference"] > 1e-5:
        raise SystemExit("Matched FP32 arms exceeded 1e-5; see parity.json")
    if plan["model"] == "hiro-acev2" and not (
        result["reference"]["bit_identical_final_weights"] and result["reference"]["exact_logged_losses"]
    ):
        raise SystemExit("Same-version HiRO matched arms differ; see parity.json before claiming exact parity")


if __name__ == "__main__":
    command, work, *args = sys.argv[1:]
    if command == "check-losses":
        print(json.dumps(losses(Path(work))))
    elif command == "repeat-weights":
        (other,) = args
        compare_repeats(Path(work), Path(other))
    elif command in {"compare", "weights-only"}:
        from aimip.train_plan import training_fme
        plan = read(Path(work) / "ours/train-plan.json")
        with training_fme(plan["fme_version"], plan["model"]):
            compare(Path(work), weights_only=command == "weights-only")
    elif command == "record-data":
        write(Path(work) / "data-before-reference.json", data_digests(Path(work)))
    elif command == "seed":
        fresh(Path(work))
    elif command == "shield-initial":
        shield_initial(Path(work), Path(args[0]))
    elif command in {"seed-inputs", "prepare"}:
        (seed_inputs if command == "seed-inputs" else prepare)(Path(work), Path(args[0]))
    else:
        raise SystemExit("Expected seed-inputs, seed, shield-initial, prepare, record-data, check-losses, compare, weights-only or repeat-weights")
