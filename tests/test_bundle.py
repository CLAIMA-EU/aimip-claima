"""`aimip bundle`: the files of chosen models, the image and the source, laid out as an installation prefix."""
from __future__ import annotations

import json
import os
import pathlib

import pytest

from aimip import __version__
from aimip.bundle import bundle_contents, make_bundle
from aimip.errors import ConfigError


def _fake_install(tmp_path: pathlib.Path, models: list[str]) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A prefix with an image and every file the models need, and a source tree of this version."""
    from aimip.registry import build_default_registry_payload
    from aimip.setup_data import build_artifact_catalog

    prefix = tmp_path / "prefix"
    data = prefix / "data"
    (prefix / "images").mkdir(parents=True)
    (prefix / "images" / f"aimip-{__version__}.sif").write_bytes(b"image")
    reg = {m["name"]: m for m in build_default_registry_payload()["models"]}
    rels = {rel for rel, spec in build_artifact_catalog().items() if set(models) & set(spec.models_needed)}
    rels |= {r for m in models for r in reg[m]["required_files"]}
    for rel in rels:
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10)
    src = tmp_path / "checkout"
    (src / "install").mkdir(parents=True)
    (src / "install" / "install-container.sh").write_text("#!/bin/bash\n")
    (src / "container").mkdir()
    (src / "container" / "VERSION").write_text(__version__ + "\n")
    (src / ".git").mkdir()
    (src / ".git" / "HEAD").write_text("ref\n")
    return prefix, data, src


def test_contents_and_refusals(tmp_path):
    prefix, data, _ = _fake_install(tmp_path, ["ace2-era5"])
    c = bundle_contents(["ace2-era5"], str(data))
    assert c["missing"] == [] and "models/ace2-era5/ace2_era5_ckpt.tar" in c["files"] and c["code_dirs"] == []
    os.remove(data / "models/ace2-era5/ace2_era5_ckpt.tar")
    assert bundle_contents(["ace2-era5"], str(data))["missing"] == ["models/ace2-era5/ace2_era5_ckpt.tar"]
    with pytest.raises(ConfigError, match=r"dlesym-aimip \(downloads its ERA5 starting state"):
        bundle_contents(["ace2-era5", "dlesym-aimip"], str(data))
    with pytest.raises(ConfigError, match="Unknown model"):
        bundle_contents(["no-such-model"], str(data))


def test_make_bundle(tmp_path, monkeypatch):
    prefix, data, src = _fake_install(tmp_path, ["ace2-era5", "archesweather"])
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(prefix))
    monkeypatch.setenv("AIMIP_DATA", str(data))
    out = tmp_path / "bundle"
    msgs: list[str] = []
    m = make_bundle(["ace2-era5", "archesweather"], str(out), source=str(src), runtime="apptainer",
                    progress=msgs.append)
    assert (out / "images" / f"aimip-{__version__}.sif").read_bytes() == b"image"
    assert not (out / "images" / f"aimip-{__version__}.src.sha256").exists()
    assert (out / "data/models/ace2-era5/ace2_era5_ckpt.tar").is_file()
    assert (out / "aimip-claima/install/install-container.sh").is_file() and not (out / "aimip-claima/.git").exists()
    saved = json.loads((out / "bundle.json").read_text())
    assert saved["models"] == ["ace2-era5", "archesweather"] and saved == m
    assert all((out / "data" / rel).is_file() for rel in saved["files"])
    steps = (out / "BUNDLE.md").read_text()
    assert "install/install-container.sh --prefix /path/to/aimip" in steps and "aimip fetch -m archesweather" in steps
    assert msgs[-1].startswith("aimip bundle: done")

    # When the building prefix has `image.src.sha256`, `make_bundle` writes `images/aimip-<version>.src.sha256` next to the SIF.
    (prefix / "image.src.sha256").write_text("b" * 64 + "\n", encoding="utf-8")
    out_with_src = tmp_path / "bundle_with_src_sha"
    make_bundle(["ace2-era5"], str(out_with_src), source=str(src), runtime="apptainer", progress=msgs.append)
    assert (out_with_src / "images" / f"aimip-{__version__}.src.sha256").read_text(encoding="utf-8") == "b" * 64 + "\n"

    # Optional `train-references/<model>` is included when present for any bundled model.
    (data / "train-references" / "ace2-era5" / "source").mkdir(parents=True)
    (data / "train-references" / "ace2-era5" / "source" / "marker.txt").write_text("ref\n", encoding="utf-8")
    out_with_opt_ref = tmp_path / "bundle_with_opt_ref"
    make_bundle(["ace2-era5"], str(out_with_opt_ref), source=str(src), runtime="apptainer", progress=msgs.append)
    assert (out_with_opt_ref / "data" / "train-references" / "ace2-era5" / "source" / "marker.txt").is_file()

    with pytest.raises(ConfigError, match="not empty"):
        make_bundle(["ace2-era5"], str(out), source=str(src), runtime="apptainer", progress=msgs.append)
    with pytest.raises(ConfigError, match="container installation"):
        make_bundle(["ace2-era5"], str(tmp_path / "b2"), source=str(src), runtime="native", progress=msgs.append)
    (src / "container" / "VERSION").write_text("0.0.1\n")
    with pytest.raises(ConfigError, match="holds aimip-claima 0.0.1"):
        make_bundle(["ace2-era5"], str(tmp_path / "b3"), source=str(src), runtime="apptainer", progress=msgs.append)


def test_make_bundle_requires_and_includes_cbottle_train_references(tmp_path, monkeypatch):
    import hashlib
    from aimip.train_backends import cbottle as cbottle_mod

    prefix, data, src = _fake_install(tmp_path, ["cbottle-3d"])
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(prefix))
    monkeypatch.setenv("AIMIP_DATA", str(data))

    # Inference-only users without `train-references/cbottle-3d` or `code/cBottle` can still bundle `cbottle-3d`.
    cb_infer_only = tmp_path / "cb_infer_only"
    m_inf = make_bundle(["cbottle-3d"], str(cb_infer_only), source=str(src), runtime="apptainer", progress=lambda _: None)
    assert m_inf["code_dirs"] == []
    assert (cb_infer_only / "bundle.json").is_file()

    # Stage `train-references/cbottle-3d/source/scripts/train_coarse.py` (and `code/cBottle/extra.txt`) and bundle.
    tc_bytes = b"# fake pinned train_coarse.py\n"
    monkeypatch.setattr(cbottle_mod, "CBOTTLE_TRAIN_COARSE_SHA256", hashlib.sha256(tc_bytes).hexdigest())
    tc_file = data / "train-references" / "cbottle-3d" / "source" / "scripts" / "train_coarse.py"
    tc_file.parent.mkdir(parents=True)
    tc_file.write_bytes(tc_bytes)
    code_cb = data / "code" / "cBottle" / "README.md"
    code_cb.parent.mkdir(parents=True)
    code_cb.write_text("cBottle checkout\n", encoding="utf-8")

    cb_out = tmp_path / "cb_bundle_ok"
    m = make_bundle(["cbottle-3d"], str(cb_out), source=str(src), runtime="apptainer", progress=lambda _: None)
    assert "train-references/cbottle-3d" in m["code_dirs"]
    assert "code/cBottle" in m["code_dirs"]
    assert (cb_out / "data" / "train-references" / "cbottle-3d" / "source" / "scripts" / "train_coarse.py").read_bytes() == tc_bytes
    assert (cb_out / "data" / "code" / "cBottle" / "README.md").is_file()


def test_make_bundle_preserves_in_tree_symlinks_and_refuses_escaping_links(tmp_path, monkeypatch):
    from aimip.setup_data import compute_arches_tree_digest

    prefix, data, src = _fake_install(tmp_path, ["archesclimate-ssp"])
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(prefix))
    monkeypatch.setenv("AIMIP_DATA", str(data))

    # Stage `code/ArchesClimate-SSP` and `train-references/archesclimate-ssp/source` with relative in-tree symlinks.
    code_mod_dir = data / "code" / "ArchesClimate-SSP" / "configs" / "module"
    code_mod_dir.mkdir(parents=True)
    (code_mod_dir / "base.yaml").write_text("lr: 1e-4\n", encoding="utf-8")
    os.symlink("base.yaml", code_mod_dir / "alias.yaml")

    ref_src = data / "train-references" / "archesclimate-ssp" / "source"
    ref_mod_dir = ref_src / "configs" / "module"
    ref_mod_dir.mkdir(parents=True)
    (ref_mod_dir / "target.yaml").write_text("seed: 0\n", encoding="utf-8")
    os.symlink("../module/target.yaml", ref_mod_dir / "rel_link.yaml")

    orig_code_digest = compute_arches_tree_digest(str(data / "code" / "ArchesClimate-SSP"))
    orig_ref_digest = compute_arches_tree_digest(str(ref_src))

    out_ok = tmp_path / "arches_bundle_ok"
    make_bundle(["archesclimate-ssp"], str(out_ok), source=str(src), runtime="apptainer", progress=lambda _: None)

    copied_code_link = out_ok / "data" / "code" / "ArchesClimate-SSP" / "configs" / "module" / "alias.yaml"
    copied_ref_link = out_ok / "data" / "train-references" / "archesclimate-ssp" / "source" / "configs" / "module" / "rel_link.yaml"
    assert copied_code_link.is_symlink() and os.readlink(copied_code_link) == "base.yaml"
    assert copied_ref_link.is_symlink() and os.readlink(copied_ref_link) == "../module/target.yaml"
    assert compute_arches_tree_digest(str(out_ok / "data" / "code" / "ArchesClimate-SSP")) == orig_code_digest
    assert compute_arches_tree_digest(str(out_ok / "data" / "train-references" / "archesclimate-ssp" / "source")) == orig_ref_digest

    # Escaping relative symlink and absolute symlink inside a reference tree are refused before creating `out`.
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("secret\n", encoding="utf-8")
    bad_link = ref_mod_dir / "escape.yaml"
    os.symlink("../../../../../../outside_secret.txt", bad_link)
    with pytest.raises(ConfigError, match="escaping symlink"):
        make_bundle(["archesclimate-ssp"], str(tmp_path / "arches_bad_rel"), source=str(src), runtime="apptainer", progress=lambda _: None)
    assert not (tmp_path / "arches_bad_rel").exists()

    bad_link.unlink()
    ref_receipt = data / "train-references" / "archesclimate-ssp" / "reference-receipt.json"
    ref_receipt.write_text("{}\n", encoding="utf-8")
    os.symlink("../../../reference-receipt.json", bad_link)
    with pytest.raises(ConfigError, match="escaping symlink"):
        make_bundle(["archesclimate-ssp"], str(tmp_path / "arches_bad_src_escape"), source=str(src), runtime="apptainer", progress=lambda _: None)
    assert not (tmp_path / "arches_bad_src_escape").exists()

    bad_link.unlink()
    os.symlink(str(outside_file), bad_link)
    with pytest.raises(ConfigError, match="absolute symlink"):
        make_bundle(["archesclimate-ssp"], str(tmp_path / "arches_bad_abs"), source=str(src), runtime="apptainer", progress=lambda _: None)
    assert not (tmp_path / "arches_bad_abs").exists()


def test_bundle_carries_portable_derived_overrides_and_setup_names_fetch_command(tmp_path, monkeypatch):
    from aimip.families import _load_derived_overrides
    from aimip.runner import _model_has_recorded_derived_override

    prefix, data, src = _fake_install(tmp_path, ["ace2-era5", "ace2-eamv3"])
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(prefix))
    monkeypatch.setenv("AIMIP_DATA", str(data))

    (data / "derived-overrides.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "lock_path": "/builder/only/aimip.lock",
                "overrides": [
                    {
                        "rel_path": "inputs/ace2-era5/ic/ic_1979.nc",
                        "models": ["ace2-era5"],
                        "expected_sha256": "a" * 64,
                        "actual_sha256": "b" * 64,
                    },
                    {
                        "rel_path": "inputs/ace2-eamv3/ic/ic_1994.nc",
                        "models": ["ace2-eamv3"],
                        "expected_sha256": "c" * 64,
                        "actual_sha256": "d" * 64,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "bundle_ovr"
    manifest = make_bundle(["ace2-era5"], str(out), source=str(src), runtime="apptainer", progress=lambda _: None)
    assert "derived-overrides.json" in manifest["files"]
    bundled_ovr = json.loads((out / "data" / "derived-overrides.json").read_text(encoding="utf-8"))
    assert bundled_ovr["lock_path"] is None
    assert [it["models"] for it in bundled_ovr["overrides"]] == [["ace2-era5"]]
    assert _load_derived_overrides(data_dir=str(out / "data")) == {"inputs/ace2-era5/ic/ic_1979.nc": "b" * 64}
    assert _model_has_recorded_derived_override(str(out / "data"), "ace2-era5") is True
    assert _model_has_recorded_derived_override(str(out / "data"), "ace2-eamv3") is False
    assert "aimip fetch -m ace2-era5 --accept-derived" in (out / "BUNDLE.md").read_text(encoding="utf-8")


def test_bundle_includes_staged_md15_ic_and_camulator_names_no_fetch_flag(tmp_path):
    from aimip.setup_data import ensure_camulator_selected_assets

    _, data, _ = _fake_install(tmp_path, ["md-1.5"])
    (data / "code" / "monthly-diffusion").mkdir(parents=True, exist_ok=True)
    assert bundle_contents(["md-1.5"], str(data))["missing"] == []
    md_ic = data / "inputs" / "md-1.5" / "ic" / "ic_2015-01-01.nc"
    md_ic.parent.mkdir(parents=True, exist_ok=True)
    md_ic.write_bytes(b"CDF\x02md15ic")
    c_md = bundle_contents(["md-1.5"], str(data))
    assert "inputs/md-1.5/ic/ic_2015-01-01.nc" in c_md["files"]

    empty_cam = tmp_path / "empty_cam_data"
    empty_cam.mkdir()
    with pytest.raises(ConfigError, match=r"--no-fetch") as exc_info:
        ensure_camulator_selected_assets(
            str(empty_cam),
            start_iso="1981-01-01T00:00:00",
            scenario="camulator-cyclic-1yr",
            auto_fetch=False,
        )
    assert "--no-auto-fetch" not in str(exc_info.value)

