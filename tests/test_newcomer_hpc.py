"""Regression tests for first installs on HPC clusters other than Levante."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
from typing import Any

import pytest

from aimip import __version__
from aimip.bundle import make_bundle
from aimip.camulator import camulator_python
from aimip.errors import ConfigError, ValidationError
from aimip.plan_types import RunSpec
from aimip.sdyff import sdyff_python
from aimip.services import core as core_svc
from aimip.services import doctor, prepare
from aimip.submit import check_ancestry, check_trusted_run_dir

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCKERFILE_PATH = REPO_ROOT / "container" / "Dockerfile"
GEN_DEF_PATH = REPO_ROOT / "container" / "gen_apptainer_def.py"
WRAPPER_TEMPLATE_PATH = REPO_ROOT / "container" / "aimip-wrapper.in"
INSTALL_CONTAINER_PATH = REPO_ROOT / "install" / "install-container.sh"
INSTALL_NATIVE_PATH = REPO_ROOT / "install" / "install-native.sh"


@pytest.fixture
def safe_gate_root() -> Any:
    """Create a 0700 workspace under `/tmp` so ancestry checks depend only on explicit test setup."""
    base = "/tmp" if os.path.isdir("/tmp") else None
    root = pathlib.Path(tempfile.mkdtemp(prefix="aimip-t417.", dir=base))
    os.chmod(root, 0o700)
    try:
        yield root
    finally:
        for dirpath, dirnames, _ in os.walk(root):
            for dname in dirnames:
                p = os.path.join(dirpath, dname)
                if not os.path.islink(p):
                    try:
                        os.chmod(p, 0o700)
                    except OSError:
                        pass
        shutil.rmtree(root, ignore_errors=True)


def _stage_fake_bundle_model_files(
    tmp_path: pathlib.Path, models: list[str]
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    from aimip.bundle import bundle_contents

    prefix = tmp_path / "bundle_pfx"
    data = prefix / "data"
    data.mkdir(parents=True, exist_ok=True)
    (prefix / "images").mkdir(parents=True, exist_ok=True)
    (prefix / "images" / f"aimip-{__version__}.sif").write_bytes(b"FAKE_SIF_IMAGE")
    initial = bundle_contents(models, str(data))
    code_dirs = set(initial["code_dirs"])
    for code_rel in sorted(code_dirs):
        code_dir = data / code_rel
        code_dir.mkdir(parents=True, exist_ok=True)
        (code_dir / ".bundle_marker").write_text("ok\n", encoding="utf-8")
    for rel in initial["missing"]:
        if rel in code_dirs:
            continue
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 16)
    assert bundle_contents(models, str(data))["missing"] == []
    src = tmp_path / "bundle_src"
    (src / "install").mkdir(parents=True, exist_ok=True)
    (src / "install" / "install-container.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (src / "container").mkdir(exist_ok=True)
    (src / "container" / "VERSION").write_text(__version__ + "\n", encoding="utf-8")
    return prefix, data, src


def _render_test_wrapper(
    prefix: pathlib.Path,
    fakebin: pathlib.Path,
    run_root: pathlib.Path,
    out_bin: pathlib.Path,
    *,
    allow_group_parents: bool = False,
    unsquash: bool = False,
) -> pathlib.Path:
    sif = prefix / "img.sif"
    if not sif.is_file():
        prefix.mkdir(parents=True, exist_ok=True)
        sif.write_bytes(b"TEST_SIF_BYTES")
        (prefix / "image.sha256").write_text(hashlib.sha256(b"TEST_SIF_BYTES").hexdigest() + "\n", encoding="utf-8")
    fakebin.mkdir(parents=True, exist_ok=True)
    sbatch = fakebin / "sbatch"
    if not sbatch.is_file():
        sbatch.write_text("#!/bin/bash\necho 4242\n", encoding="utf-8")
        sbatch.chmod(0o755)
    fakert = fakebin / "fakert"
    if not fakert.is_file():
        fakert.write_text("#!/bin/bash\necho FAKERT_OK\n", encoding="utf-8")
        fakert.chmod(0o755)
    tpl = WRAPPER_TEMPLATE_PATH.read_text(encoding="utf-8")
    rendered = (
        tpl.replace("@PREFIX@", str(prefix))
        .replace("@RUNTIME@", "apptainer")
        .replace("@RUNTIME_BIN@", str(fakert))
        .replace("@IMAGE@", str(sif))
        .replace("@SCHEDULER@", "slurm")
        .replace("@RUN_ROOT@", str(run_root))
        .replace("@EXTRA_RO@", "")
        .replace("@UNSQUASH@", "1" if unsquash else "0")
        .replace("@ALLOW_GROUP_PARENTS@", "1" if allow_group_parents else "0")
    )
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_text(rendered, encoding="utf-8")
    out_bin.chmod(0o755)
    return out_bin


def test_f01_container_camulator_and_sdyff_venvs_early_env_check_and_bundle_guard(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """missing runtime env fails BEFORE downloading; x86_64 container recipe builds venv-camulator & venv-sdyff; bundle refuses images lacking them."""
    # 1. Missing isolated runtime fails BEFORE downloading multi-GiB model files or creating run_dir
    #    (both via `services.prepare -> resolve_model_for_prepare` and direct `emu.prepare_emu_run`).
    from aimip.emu import prepare_emu_run
    from aimip.registry import PACKAGE_DEFAULT_REGISTRY_PATH, load_registry
    import aimip.runner as runner_mod
    import aimip.setup_data as setup_data_mod
    import aimip.validators as validators_mod

    runs_dir = safe_gate_root / "f01_runs"
    runs_dir.mkdir()
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))
    pg_dir = safe_gate_root / "f01_pg"
    data_dir = pg_dir / "data"
    (pg_dir / "bin").mkdir(parents=True)
    (pg_dir / "bin" / "aimip").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (pg_dir / "bin" / "aimip").chmod(0o755)
    data_dir.mkdir(parents=True)
    site_path = pg_dir / "site.json"
    site_path.write_text(
        json.dumps(
            {
                "name": "generic-slurm",
                "scheduler": "slurm",
                "runtime": "native",
                "sbatch": {
                    "partition": "gpu",
                    "account": "proj",
                    "gres": "gpu:1",
                    "cpus_per_task": 16,
                    "mem": "64G",
                    "max_time": "12:00:00",
                },
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(pg_dir))
    monkeypatch.setenv("AIMIP_HOME", str(pg_dir))
    monkeypatch.setenv("AIMIP_DATA", str(data_dir))
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_path))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(runs_dir))
    monkeypatch.setenv("AIMIP_STATE", str(runs_dir / ".aimip-state"))

    download_calls: list[str] = []

    def _forbid_ensure_model_files_ready(spec: Any, **kwargs: Any) -> Any:
        download_calls.append(f"runner:{spec.name}")
        raise AssertionError(f"Should have checked runtime env BEFORE downloading {spec.name}")

    def _forbid_fetch_model(model: Any, **kwargs: Any) -> Any:
        download_calls.append(f"setup_data:{model}")
        raise AssertionError(f"Should have checked runtime env BEFORE fetch_model({model})")

    monkeypatch.setattr(runner_mod, "ensure_model_files_ready", _forbid_ensure_model_files_ready)
    monkeypatch.setattr(setup_data_mod, "fetch_model", _forbid_fetch_model)

    monkeypatch.setenv("AIMIP_CAMULATOR_PYTHON", str(safe_gate_root / "missing_cam_py"))
    with pytest.raises(ConfigError, match="CAMulator environment"):
        prepare(
            RunSpec(model="camulator", start="1980-01-01T00:00:00", steps=4, name="cam-missing-env"),
            allow_fetch=True,
        )
    assert download_calls == []
    assert not (runs_dir / "cam-missing-env").exists()

    default_catalog = load_registry(
        registry_path=PACKAGE_DEFAULT_REGISTRY_PATH,
        playground_dir=str(pg_dir),
        data_dir=str(data_dir),
    )
    with pytest.raises(ConfigError, match="CAMulator environment"):
        prepare_emu_run(
            model=default_catalog["camulator"],
            start_iso="1980-01-01T00:00:00",
            steps=4,
            out_dir=str(runs_dir / "cam-direct-missing"),
            ic_path=None,
            ocean_ic_path=None,
            members=None,
            seed=0,
            lora_path=None,
            forcing_set_name=None,
            mode="dry-run",
            slurm_opts=None,
            site_config=None,
            playground_dir=str(pg_dir),
            data_dir=str(data_dir),
            auto_fetch=True,
            argv=None,
        )
    assert download_calls == []
    assert not (runs_dir / "cam-direct-missing").exists()

    monkeypatch.delenv("AIMIP_CAMULATOR_PYTHON", raising=False)
    monkeypatch.setenv("AIMIP_SDYFF_PYTHON", str(safe_gate_root / "missing_sdyff_py"))
    with pytest.raises(ConfigError, match="Spherical DYffusion environment"):
        prepare(
            RunSpec(model="spherical-dyffusion", start="2021-01-01T00:00:00", steps=124, name="sdyff-missing-env"),
            allow_fetch=True,
        )
    assert download_calls == []
    assert not (runs_dir / "sdyff-missing-env").exists()
    monkeypatch.delenv("AIMIP_SDYFF_PYTHON", raising=False)

    # 2. Dockerfile and generated apptainer.def build both isolated environments before chmod/pytest.
    def_out = safe_gate_root / "apptainer.def"
    gen_res = subprocess.run(
        [sys.executable, str(GEN_DEF_PATH), str(DOCKERFILE_PATH), str(def_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen_res.returncode == 0, gen_res.stderr
    dockerfile_txt = DOCKERFILE_PATH.read_text(encoding="utf-8")
    def_txt = def_out.read_text(encoding="utf-8")
    for recipe_txt in (dockerfile_txt, def_txt):
        assert "constraints-camulator.txt" in recipe_txt
        assert "constraints-sdyff.txt" in recipe_txt
        assert "/opt/aimip/venv-camulator" in recipe_txt
        assert "/opt/aimip/venv-sdyff" in recipe_txt
        assert "install_camulator_source_tree" in recipe_txt
        assert "install_sdyff_apex_shim" in recipe_txt
        assert "AIMIP_CAMULATOR_OK" in recipe_txt
        assert "AIMIP_SDYFF_OK" in recipe_txt
    post_section = def_txt.split("%post\n", 1)[1].split("\n%", 1)[0]
    assert "${CAMULATOR_TORCH_INDEX}" not in post_section
    assert "${SDYFF_TORCH_INDEX}" not in post_section
    assert post_section.index("/opt/aimip/venv-camulator") < post_section.index("chmod -R go-w /opt/aimip")
    assert post_section.index("/opt/aimip/venv-sdyff") < post_section.index("chmod -R go-w /opt/aimip")
    assert post_section.index("chmod -R go-w /opt/aimip") < post_section.index("python -m pytest")

    # 3. Container mode without venv-camulator/venv-sdyff gives container-specific guidance and refuses `aimip bundle`.
    fake_opt = safe_gate_root / "fake_opt_aimip"
    (fake_opt / "venv" / "bin").mkdir(parents=True)
    (fake_opt / "venv" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (fake_opt / "venv" / "bin" / "python").chmod(0o755)
    monkeypatch.setenv("AIMIP_CONTAINER_OPT_ROOT", str(fake_opt))

    with pytest.raises(ConfigError) as exc_cam_cnt:
        camulator_python()
    assert "install-native.sh" not in str(exc_cam_cnt.value)
    assert "container" in str(exc_cam_cnt.value).lower()

    with pytest.raises(ConfigError) as exc_sdyff_cnt:
        sdyff_python()
    assert "install-native.sh" not in str(exc_sdyff_cnt.value)
    assert "container" in str(exc_sdyff_cnt.value).lower()

    b_pfx, b_data, b_src = _stage_fake_bundle_model_files(safe_gate_root, ["camulator", "spherical-dyffusion"])
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(b_pfx))
    monkeypatch.setenv("AIMIP_HOME", str(b_pfx))
    monkeypatch.setenv("AIMIP_DATA", str(b_data))
    with pytest.raises(ConfigError, match="venv-camulator"):
        make_bundle(
            ["camulator"],
            str(safe_gate_root / "bundle_out_bad"),
            source=str(b_src),
            runtime="apptainer",
            progress=lambda _: None,
        )
    with pytest.raises(ConfigError, match="venv-sdyff"):
        make_bundle(
            ["spherical-dyffusion"],
            str(safe_gate_root / "bundle_out_bad_sdyff"),
            source=str(b_src),
            runtime="apptainer",
            progress=lambda _: None,
        )

    for vname in ("venv-camulator", "venv-sdyff"):
        vpy = fake_opt / vname / "bin" / "python"
        vpy.parent.mkdir(parents=True, exist_ok=True)
        vpy.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        vpy.chmod(0o755)
    assert camulator_python() == str(fake_opt / "venv-camulator" / "bin" / "python")
    assert sdyff_python() == str(fake_opt / "venv-sdyff" / "bin" / "python")
    manifest = make_bundle(
        ["camulator", "spherical-dyffusion"],
        str(safe_gate_root / "bundle_out_ok"),
        source=str(b_src),
        runtime="apptainer",
        progress=lambda _: None,
    )
    assert manifest["models"] == ["camulator", "spherical-dyffusion"]


def test_f02_setgid_2775_project_parent_accepted_above_run_root_and_threats_blocked(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """setgid 2775 HPC project roots strictly above caller-owned `go-w` run_root are accepted, while all 7 unsafe ancestry threats stay blocked."""
    import aimip.validators as validators_mod

    gpfs_proj = safe_gate_root / "gpfs_projects_myproject"
    gpfs_scratch = safe_gate_root / "gpfs_scratch_myproject"
    for d in (gpfs_proj, gpfs_scratch):
        d.mkdir()
        try:
            os.chown(d, -1, os.getegid())
        except OSError:
            pass
        os.chmod(d, 0o2775)
        st_d = d.stat().st_mode
        assert (st_d & (stat.S_ISGID | stat.S_IWGRP)) == (stat.S_ISGID | stat.S_IWGRP)
        assert not (st_d & stat.S_IWOTH)

    user_dir = gpfs_scratch / "alice"
    run_root = user_dir / "aimip-runs"
    run_root.mkdir(parents=True)
    os.chmod(user_dir, (user_dir.stat().st_mode & ~0o022) | 0o700)
    os.chmod(run_root, (run_root.stat().st_mode & ~0o022) | 0o700)

    pg_dir = gpfs_proj / "aimip"
    (pg_dir / "bin").mkdir(parents=True)
    (pg_dir / "data").mkdir(parents=True)
    os.chmod(pg_dir, (pg_dir.stat().st_mode & ~0o022) | 0o755)
    os.chmod(pg_dir / "bin", ((pg_dir / "bin").stat().st_mode & ~0o022) | 0o755)
    os.chmod(pg_dir / "data", ((pg_dir / "data").stat().st_mode & ~0o022) | 0o755)
    (pg_dir / "VERSION").write_text(__version__ + "\n", encoding="utf-8")

    fakebin = safe_gate_root / "f02_fakebin"
    wrapper_def = _render_test_wrapper(
        pg_dir, fakebin, run_root, safe_gate_root / "aimip-f02-def", allow_group_parents=False
    )
    wrapper_bin = _render_test_wrapper(
        pg_dir, fakebin, run_root, pg_dir / "bin" / "aimip", allow_group_parents=True
    )

    site_payload = {
        "name": "generic-slurm",
        "scheduler": "none",
        "runtime": "native",
        "sbatch": {},
        "run_root": str(run_root),
        "extra_ro_binds": [],
        "gpu_check": "nvidia-smi",
    }
    site_path = pg_dir / "site.json"
    site_path.write_text(json.dumps(site_payload), encoding="utf-8")
    monkeypatch.setenv("AIMIP_HOME", str(pg_dir))
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(pg_dir))
    monkeypatch.setenv("AIMIP_DATA", str(pg_dir / "data"))
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_path))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(run_root))
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{run_root}/", f"{os.path.realpath(str(run_root))}/"))

    def _mk_run(rdir: pathlib.Path) -> pathlib.Path:
        rdir.mkdir(parents=True, exist_ok=True)
        os.chmod(rdir, (rdir.stat().st_mode & ~0o022) | 0o755)
        (rdir / "config.yaml").write_text("{}\n", encoding="utf-8")
        (rdir / "config.yaml").chmod(0o644)
        (rdir / "job.sbatch").write_text(
            f'#!/bin/bash\n# aimip-generated v1\n\nset -euo pipefail\n"{pg_dir}/bin/aimip" exec-fme "{rdir}"\n',
            encoding="utf-8",
        )
        (rdir / "job.sbatch").chmod(0o644)
        return rdir

    def _run_wrapper_submit(bin_path: pathlib.Path, target: pathlib.Path) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
        return subprocess.run(
            [str(bin_path), "submit", str(target)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # Default (`allow_group_parents` off): setgid 2775 parent above `run_root` is refused.
    run_dir = _mk_run(run_root / "first")
    with pytest.raises(ValidationError, match="writable by others without sticky bit"):
        check_trusted_run_dir(str(run_dir))
    doc_def = doctor(site_config_path=str(site_path))
    perm_def = next(c for c in doc_def["checks"] if c["name"] == "permissions")
    assert perm_def["ok"] is False and perm_def["status"] == "fail", perm_def
    assert _run_wrapper_submit(wrapper_def, run_dir).returncode != 0

    # Allowed when opted in (`allow_group_parents=True`): setgid 2775 project parent strictly above caller-owned `go-w` run_root,
    # with `doctor` permissions check returning `ok=True` and `status='warn'`.
    site_path.write_text(json.dumps({**site_payload, "allow_group_parents": True}), encoding="utf-8")
    assert check_trusted_run_dir(str(run_dir)) == str(run_dir).rstrip("/")
    assert core_svc._canonicalize_run_path(str(run_dir), label="run", for_output=True) == os.path.realpath(str(run_dir))
    doc = doctor(site_config_path=str(site_path))
    perm_check = next(c for c in doc["checks"] if c["name"] == "permissions")
    assert perm_check["ok"] is True and perm_check["status"] == "warn", perm_check
    assert "can rename the run root after checks" in perm_check["detail"]
    w_ok = _run_wrapper_submit(wrapper_bin, run_dir)
    assert w_ok.returncode == 0, w_ok.stderr + w_ok.stdout

    # Blocked threat 1: setgid 2775 INSIDE run_root (`run_root/shared_inside/r_bad`).
    inside_2775 = run_root / "shared_inside"
    inside_2775.mkdir()
    try:
        os.chown(inside_2775, -1, os.getegid())
    except OSError:
        pass
    os.chmod(inside_2775, 0o2775)
    bad_inside_run = _mk_run(inside_2775 / "r_bad")
    with pytest.raises(ValidationError, match="writable by others without sticky bit"):
        check_trusted_run_dir(str(bad_inside_run))
    with pytest.raises(ValidationError, match="writable by others without sticky bit"):
        core_svc._canonicalize_run_path(str(bad_inside_run), label="run", for_output=True)
    assert _run_wrapper_submit(wrapper_bin, bad_inside_run).returncode != 0

    # Blocked threat 2: `run_root` ITSELF is group-writable 2775 (`bad_rr_2775/r_at_rr`).
    bad_rr_2775 = safe_gate_root / "bad_rr_2775"
    bad_rr_2775.mkdir()
    try:
        os.chown(bad_rr_2775, -1, os.getegid())
    except OSError:
        pass
    os.chmod(bad_rr_2775, 0o2775)
    run_at_bad_rr = _mk_run(bad_rr_2775 / "r_at_rr")
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(bad_rr_2775))
    with pytest.raises(ValidationError, match="writable by others without sticky bit"):
        check_trusted_run_dir(str(run_at_bad_rr))
    w_bad_rr = _render_test_wrapper(pg_dir, fakebin, bad_rr_2775, safe_gate_root / "aimip-bad-rr", allow_group_parents=True)
    assert _run_wrapper_submit(w_bad_rr, run_at_bad_rr).returncode != 0
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(run_root))

    # Blocked threat 3: 2775 parent OUTSIDE configured `run_root` (`outside_2775/r_out`).
    outside_2775 = safe_gate_root / "outside_2775"
    outside_2775.mkdir()
    try:
        os.chown(outside_2775, -1, os.getegid())
    except OSError:
        pass
    os.chmod(outside_2775, 0o2775)
    outside_run = _mk_run(outside_2775 / "r_out")
    with pytest.raises(ValidationError, match="writable by others without sticky bit"):
        check_trusted_run_dir(str(outside_run))
    assert _run_wrapper_submit(wrapper_bin, outside_run).returncode != 0

    # Blocked threat 4: caller-owned symlink inside `run_root` escaping into an external 2775 directory.
    (outside_2775 / "sub").mkdir()
    os.chmod(outside_2775 / "sub", 0o755)
    esc_real = _mk_run(outside_2775 / "sub" / "r_esc")
    alias = run_root / "escape_alias"
    alias.symlink_to(outside_2775 / "sub")
    esc_via_alias = alias / "r_esc"
    (esc_real / "job.sbatch").write_text(
        f'#!/bin/bash\n# aimip-generated v1\n\nset -euo pipefail\n"{pg_dir}/bin/aimip" exec-fme "{esc_via_alias}"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="writable by others without sticky bit"):
        check_trusted_run_dir(str(esc_via_alias))
    assert _run_wrapper_submit(wrapper_bin, esc_via_alias).returncode != 0

    # Blocked threat 5: non-setgid 0775 parent (`drwxrwxr-x`, even above `run_root`).
    plain_775 = safe_gate_root / "plain_0775"
    plain_775.mkdir()
    os.chmod(plain_775, 0o0775)
    plain_rr = plain_775 / "alice" / "runs"
    plain_rr.mkdir(parents=True)
    os.chmod(plain_rr.parent, 0o755)
    os.chmod(plain_rr, 0o755)
    plain_run = _mk_run(plain_rr / "r_plain")
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(plain_rr))
    with pytest.raises(ValidationError, match="writable by others without sticky bit"):
        check_trusted_run_dir(str(plain_run))
    w_plain = _render_test_wrapper(pg_dir, fakebin, plain_rr, safe_gate_root / "aimip-plain775", allow_group_parents=True)
    assert _run_wrapper_submit(w_plain, plain_run).returncode != 0
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(run_root))

    # Blocked threat 6: world-writable setgid 2777 parent without sticky bit (`drwxrwsrwx`).
    ww_2777 = safe_gate_root / "ww_2777"
    ww_2777.mkdir()
    try:
        os.chown(ww_2777, -1, os.getegid())
    except OSError:
        pass
    os.chmod(ww_2777, 0o2777)
    ww_rr = ww_2777 / "alice" / "runs"
    ww_rr.mkdir(parents=True)
    os.chmod(ww_rr.parent, (ww_rr.parent.stat().st_mode & ~0o022) | 0o755)
    os.chmod(ww_rr, (ww_rr.stat().st_mode & ~0o022) | 0o755)
    ww_run = _mk_run(ww_rr / "r_ww")
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(ww_rr))
    with pytest.raises(ValidationError, match="writable by others without sticky bit"):
        check_trusted_run_dir(str(ww_run))
    w_ww = _render_test_wrapper(pg_dir, fakebin, ww_rr, safe_gate_root / "aimip-ww2777", allow_group_parents=True)
    assert _run_wrapper_submit(w_ww, ww_run).returncode != 0
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(run_root))

    # Blocked threat 7: symlink owned by another user in ancestry (even above `run_root`).
    foreign_link = gpfs_scratch / "foreign_link"
    foreign_link.symlink_to(user_dir)
    real_lstat = os.lstat

    def _fake_foreign_lstat(p: Any, *a: Any, **kw: Any) -> os.stat_result:
        st_res = real_lstat(p, *a, **kw)
        if os.fspath(p) == str(foreign_link):
            vals = list(st_res)
            vals[4] = os.geteuid() + 1000
            return os.stat_result(vals)
        return st_res

    with monkeypatch.context() as mp_fk:
        mp_fk.setattr(os, "lstat", _fake_foreign_lstat)
        with pytest.raises(ValidationError, match="symlink owned by"):
            check_ancestry(str(foreign_link / "aimip-runs" / "first"))

    inst_doc = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    assert "/gpfs/scratch/myproject/${USER}/aimip-runs" in inst_doc


def test_f03_install_container_build_rebuilds_existing_sif_and_tracks_source_digest(
    safe_gate_root: pathlib.Path,
) -> None:
    """`install-container.sh --build` rebuilds an existing SIF of the same VERSION, while reconfiguration without `--build` reuses matching SIFs."""
    real_version = (REPO_ROOT / "container" / "VERSION").read_text(encoding="utf-8").strip()
    runs_root = safe_gate_root / "runs_f03"
    runs_root.mkdir()

    fakebin = safe_gate_root / "fakebin_f03"
    fakebin.mkdir()
    fake_uname = fakebin / "uname"
    fake_uname.write_text('#!/bin/sh\necho "${FAKE_UNAME_ARCH:-x86_64}"\n', encoding="utf-8")
    fake_uname.chmod(0o755)

    rt_log = safe_gate_root / "f03_rt.log"
    fake_apptainer = fakebin / "apptainer"
    fake_apptainer.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, pathlib, sys
            log_path = pathlib.Path({str(rt_log)!r})
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write("APPTAINER " + " ".join(sys.argv[1:]) + "\\n")
            args = sys.argv[1:]
            while args and args[0] == "-s":
                args = args[1:]
            if args and args[0] == "build":
                if os.environ.get("FAKE_FORBID_BUILD") == "1":
                    sys.stderr.write("unexpected apptainer build\\n")
                    sys.exit(99)
                dst = pathlib.Path(args[-2])
                dst.parent.mkdir(parents=True, exist_ok=True)
                payload = os.environ.get("FAKE_SIF_PAYLOAD", "DEFAULT_SIF").encode("utf-8")
                dst.write_bytes(payload)
                sys.exit(0)
            if args and args[0] == "exec":
                if "--version" in args:
                    print({real_version!r})
                    sys.exit(0)
                if "python" in args:
                    py_idx = args.index("python")
                    py_args = args[py_idx + 1:]
                    code_idx = py_args.index("-c")
                    code = py_args[code_idx + 1]
                    rest = py_args[code_idx + 2:]
                    import types
                    sys.modules["aimip"] = types.SimpleNamespace(__version__={real_version!r})
                    sys.argv = ["-c", *rest]
                    exec(compile(code, "<string>", "exec"), {{"__name__": "__main__"}})
                sys.exit(0)
            sys.exit(0)
            """
        ),
        encoding="utf-8",
    )
    fake_apptainer.chmod(0o755)

    def _run_cnt(prefix: pathlib.Path, extra: list[str], env_ov: dict[str, str]) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
        env["TMPDIR"] = str(safe_gate_root)
        env["AIMIP_MIN_TMP_KIB"] = "1024"
        for k in ("FAKE_SIF_PAYLOAD", "FAKE_UNAME_ARCH", "FAKE_FORBID_BUILD"):
            env.pop(k, None)
        env.update(env_ov)
        return subprocess.run(
            [
                "/bin/bash",
                str(INSTALL_CONTAINER_PATH),
                "--prefix",
                str(prefix),
                "--run-root",
                str(runs_root),
                "--runtime",
                "apptainer",
                *extra,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    pfx = safe_gate_root / "pfx_f03"
    sif_path = pfx / "images" / f"aimip-{real_version}.sif"

    r1 = _run_cnt(pfx, ["--site", "local", "--build"], {"FAKE_SIF_PAYLOAD": "SIF_V1_BEFORE_PULL"})
    assert r1.returncode == 0, r1.stderr + r1.stdout
    assert sif_path.read_bytes() == b"SIF_V1_BEFORE_PULL"

    r2 = _run_cnt(pfx, ["--site", "local", "--build"], {"FAKE_SIF_PAYLOAD": "SIF_V2_AFTER_PULL"})
    assert r2.returncode == 0, r2.stderr + r2.stdout
    assert "reusing it" not in r2.stdout
    assert sif_path.read_bytes() == b"SIF_V2_AFTER_PULL"
    assert (pfx / "image.sha256").read_text(encoding="utf-8").strip() == hashlib.sha256(b"SIF_V2_AFTER_PULL").hexdigest()
    assert (pfx / "image.src.sha256").is_file()

    r3 = _run_cnt(
        pfx,
        ["--site", "generic-slurm", "--partition", "gpu_new", "--account", "proj_new"],
        {"FAKE_FORBID_BUILD": "1"},
    )
    assert r3.returncode == 0, r3.stderr + r3.stdout
    assert sif_path.read_bytes() == b"SIF_V2_AFTER_PULL"
    assert json.loads((pfx / "site.json").read_text(encoding="utf-8"))["sbatch"]["partition"] == "gpu_new"

    (pfx / "image.src.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    r4_x86 = _run_cnt(pfx, ["--site", "local"], {"FAKE_FORBID_BUILD": "1"})
    assert r4_x86.returncode == 2
    assert "--build" in r4_x86.stderr

    r4_arm = _run_cnt(pfx, ["--site", "local"], {"FAKE_UNAME_ARCH": "aarch64", "FAKE_SIF_PAYLOAD": "SIF_V3_ARM_AUTO"})
    assert r4_arm.returncode == 0, r4_arm.stderr + r4_arm.stdout
    assert sif_path.read_bytes() == b"SIF_V3_ARM_AUTO"

    pfx_bundle_arm = safe_gate_root / "pfx_bundle_arm"
    bundle_sif = pfx_bundle_arm / "images" / f"aimip-{real_version}.sif"
    bundle_sif.parent.mkdir(parents=True)
    bundle_sif.write_bytes(b"BUNDLED_ARM64_SIF")
    r5_bundle = _run_cnt(
        pfx_bundle_arm,
        ["--site", "generic-slurm", "--partition", "gh200", "--account", "proj"],
        {"FAKE_UNAME_ARCH": "aarch64", "FAKE_FORBID_BUILD": "1"},
    )
    assert r5_bundle.returncode == 0, r5_bundle.stderr + r5_bundle.stdout
    assert bundle_sif.read_bytes() == b"BUNDLED_ARM64_SIF"


def test_f04_proxy_and_ca_vars_forwarded_in_container_and_stage_job_env(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """proxy + custom TLS CA vars reach network container commands and stage `_job_env`, never offline `exec-fme` or `argv`."""
    import aimip.emu as emu_mod

    fakebin = safe_gate_root / "f04_fakebin"
    fakebin.mkdir()
    fakert = fakebin / "fakert"
    fakert.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$@" > "$FAKE_RT_LOG.argv"\n'
        'env > "$FAKE_RT_LOG.env"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fakert.chmod(0o755)

    pfx = safe_gate_root / "f04_pfx"
    runs_dir = safe_gate_root / "f04_runs"
    (pfx / "data").mkdir(parents=True)
    runs_dir.mkdir(mode=0o700)
    wrapper_bin = _render_test_wrapper(pfx, fakebin, runs_dir, pfx / "bin" / "aimip")

    ca_dir = safe_gate_root / "f04_certs"
    ca_dir.mkdir(mode=0o700)
    corp_ca = ca_dir / "corp_root_ca.pem"
    corp_ca.write_text("-----BEGIN CERTIFICATE-----\nFAKE\n-----END CERTIFICATE-----\n", encoding="utf-8")
    corp_ca.chmod(0o600)
    corp_ca_link = ca_dir / "ca-bundle.crt"
    corp_ca_link.symlink_to(corp_ca)
    corp_ca_real = os.path.realpath(str(corp_ca))

    rt_log = safe_gate_root / "f04_rt"
    proxy_url = "http://user:s3cr3t@proxy.hpc.internal:8080"
    no_proxy_val = "localhost,127.0.0.1,.hpc.internal"
    base_env = dict(os.environ)
    base_env.update(
        {
            "PATH": f"{fakebin}:{os.environ.get('PATH', '')}",
            "FAKE_RT_LOG": str(rt_log),
            "https_proxy": proxy_url,
            "http_proxy": "http://proxy.hpc.internal:8080",
            "no_proxy": no_proxy_val,
            "NO_PROXY": no_proxy_val,
            "SSL_CERT_FILE": str(corp_ca_link),
            "REQUESTS_CA_BUNDLE": str(corp_ca),
            "AWS_CA_BUNDLE": str(corp_ca),
        }
    )

    # 1. Apptainer `fetch` receives proxies + resolved CA bundle via APPTAINERENV_ (no commas or credentials in --env argv).
    r_fetch = subprocess.run([str(wrapper_bin), "fetch", "-m", "ace2-era5"], env=base_env, capture_output=True, text=True, check=False)
    assert r_fetch.returncode == 0, r_fetch.stderr
    argv_lines = (safe_gate_root / "f04_rt.argv").read_text(encoding="utf-8").splitlines()
    env_lines = (safe_gate_root / "f04_rt.env").read_text(encoding="utf-8").splitlines()
    env_map = dict(line.split("=", 1) for line in env_lines if "=" in line)

    assert env_map.get("APPTAINERENV_https_proxy") == proxy_url
    assert env_map.get("SINGULARITYENV_https_proxy") == proxy_url
    assert env_map.get("APPTAINERENV_http_proxy") == "http://proxy.hpc.internal:8080"
    assert env_map.get("APPTAINERENV_no_proxy") == no_proxy_val
    assert env_map.get("APPTAINERENV_NO_PROXY") == no_proxy_val
    assert env_map.get("APPTAINERENV_SSL_CERT_FILE") == corp_ca_real
    assert env_map.get("APPTAINERENV_REQUESTS_CA_BUNDLE") == corp_ca_real
    assert env_map.get("APPTAINERENV_AWS_CA_BUNDLE") == corp_ca_real
    assert argv_lines.count(f"{corp_ca_real}:{corp_ca_real}:ro") == 1
    assert "s3cr3t" not in "\n".join(argv_lines)
    for i, tok in enumerate(argv_lines[:-1]):
        if tok == "--env":
            assert "," not in argv_lines[i + 1]

    # 2. Offline compute-node `exec-fme` NEVER receives proxy vars or custom CA mounts.
    offline_run = runs_dir / "r_offline"
    offline_run.mkdir(mode=0o700)
    r_exec = subprocess.run([str(wrapper_bin), "exec-fme", str(offline_run)], env=base_env, capture_output=True, text=True, check=False)
    assert r_exec.returncode == 0, r_exec.stderr
    exec_argv = (safe_gate_root / "f04_rt.argv").read_text(encoding="utf-8").splitlines()
    exec_env = dict(
        line.split("=", 1)
        for line in (safe_gate_root / "f04_rt.env").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert "APPTAINERENV_https_proxy" not in exec_env
    assert "APPTAINERENV_SSL_CERT_FILE" not in exec_env
    assert f"{corp_ca_real}:{corp_ca_real}:ro" not in exec_argv

    # 3. Docker runtime forwards `-e <VAR>` (without `=secret` in argv) and deduplicated `-v <ca>:<ca>:ro`.
    doc_pfx = safe_gate_root / "f04_doc_pfx"
    (doc_pfx / "data").mkdir(parents=True)
    doc_sha = "a" * 64
    (doc_pfx / "image.sha256").write_text(f"sha256:{doc_sha}\n", encoding="utf-8")
    fakedocker = fakebin / "fakedocker"
    fakedocker.write_text(
        "#!/bin/bash\n"
        'if [ "${1:-}" = "image" ] && [ "${2:-}" = "inspect" ]; then\n'
        f'  printf "sha256:{doc_sha}\\n"\n'
        "  exit 0\n"
        "fi\n"
        'printf "%s\\n" "$@" > "$FAKE_RT_LOG.argv"\n'
        'env > "$FAKE_RT_LOG.env"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fakedocker.chmod(0o755)
    doc_tpl = WRAPPER_TEMPLATE_PATH.read_text(encoding="utf-8")
    doc_wrapper = doc_pfx / "bin" / "aimip"
    doc_wrapper.parent.mkdir(parents=True, exist_ok=True)
    doc_wrapper.write_text(
        doc_tpl.replace("@PREFIX@", str(doc_pfx))
        .replace("@RUNTIME@", "docker")
        .replace("@RUNTIME_BIN@", str(fakedocker))
        .replace("@IMAGE@", f"sha256:{doc_sha}")
        .replace("@SCHEDULER@", "none")
        .replace("@RUN_ROOT@", str(runs_dir))
        .replace("@EXTRA_RO@", "")
        .replace("@UNSQUASH@", "0"),
        encoding="utf-8",
    )
    doc_wrapper.chmod(0o755)
    r_doc = subprocess.run([str(doc_wrapper), "fetch", "-m", "ace2-era5"], env=base_env, capture_output=True, text=True, check=False)
    assert r_doc.returncode == 0, r_doc.stderr
    doc_argv = (safe_gate_root / "f04_rt.argv").read_text(encoding="utf-8").splitlines()
    doc_env = dict(
        line.split("=", 1)
        for line in (safe_gate_root / "f04_rt.env").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert "https_proxy" in doc_argv
    assert "no_proxy" in doc_argv
    assert "SSL_CERT_FILE" in doc_argv
    assert doc_env.get("SSL_CERT_FILE") == corp_ca_real
    assert doc_argv.count(f"{corp_ca_real}:{corp_ca_real}:ro") == 1
    assert "s3cr3t" not in "\n".join(doc_argv)

    # 4. Native/container `_stage_dlesym_ic` and `_stage_samudra_window` preserve proxy + CA vars, while offline `_job_env` strips them.
    monkeypatch.setenv("https_proxy", proxy_url)
    monkeypatch.setenv("http_proxy", "http://proxy.hpc.internal:8080")
    monkeypatch.setenv("no_proxy", no_proxy_val)
    monkeypatch.setenv("SSL_CERT_FILE", corp_ca_real)
    monkeypatch.setenv("AWS_CA_BUNDLE", corp_ca_real)
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET_LLM_KEY_DO_NOT_LEAK")
    monkeypatch.setattr(emu_mod, "emu_python", lambda: "/opt/aimip/venv-emu/bin/python")

    dlesym_dir = safe_gate_root / "f04_dlesym_stage"
    samudra_dir = safe_gate_root / "f04_samudra_stage"
    dlesym_dir.mkdir(mode=0o700)
    samudra_dir.mkdir(mode=0o700)
    stage_envs: list[dict[str, str]] = []

    def _fake_stage_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        stage_envs.append(dict(kwargs.get("env") or {}))
        target = cmd[-1]
        if target == str(dlesym_dir):
            ic_f = dlesym_dir / "ic_era5.pt"
            ic_f.write_bytes(b"FAKE_ERA5_PT")
            ic_f.chmod(0o600)
        elif target == str(samudra_dir):
            w_dir = samudra_dir / "window"
            z_dir = w_dir / "OM4.zarr"
            z_dir.mkdir(parents=True, exist_ok=True)
            w_dir.chmod(0o700)
            z_dir.chmod(0o700)
            wj = w_dir / "window.json"
            wj.write_text('{"ok": true}\n', encoding="utf-8")
            wj.chmod(0o600)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(emu_mod.subprocess, "run", _fake_stage_run)
    emu_mod._stage_dlesym_ic(str(dlesym_dir))
    emu_mod._stage_samudra_window(str(samudra_dir))
    assert len(stage_envs) == 2
    for s_env in stage_envs:
        assert s_env.get("https_proxy") == proxy_url
        assert s_env.get("http_proxy") == "http://proxy.hpc.internal:8080"
        assert s_env.get("no_proxy") == no_proxy_val
        assert s_env.get("SSL_CERT_FILE") == corp_ca_real
        assert s_env.get("AWS_CA_BUNDLE") == corp_ca_real
        assert "GEMINI_API_KEY" not in s_env

    offline_job_env = emu_mod._job_env(str(dlesym_dir), "/opt/aimip/venv-emu/bin/python")
    assert "https_proxy" not in offline_job_env
    assert "SSL_CERT_FILE" not in offline_job_env
    assert "AWS_CA_BUNDLE" not in offline_job_env


def _make_py312_shim(work_dir: pathlib.Path) -> str:
    if sys.version_info >= (3, 12):
        return sys.executable
    shim = work_dir / "py312_shim"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "class _V(tuple):\n"
        "    major, minor, micro, releaselevel, serial = 3, 12, 0, 'final', 0\n"
        "sys.version_info = _V((3, 12, 0, 'final', 0))\n"
        "args = sys.argv[1:]\n"
        "if args and args[0] == '-c':\n"
        "    code = args[1]; sys.argv = ['-c', *args[2:]]; exec(compile(code, '<string>', 'exec'), {'__name__': '__main__'})\n"
        "elif args and args[0] == '-':\n"
        "    code = sys.stdin.read(); sys.argv = ['-', *args[1:]]; exec(compile(code, '<stdin>', 'exec'), {'__name__': '__main__'})\n"
        "elif args and args[0] == '-V':\n"
        "    print('Python 3.12.0')\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    return str(shim)


def test_f05_optional_mem_and_hint_plus_qos_and_constraint_end_to_end(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--mem none` and `--hint none` omit `#SBATCH --mem/--hint`, and `--qos` / `--constraint` work end-to-end."""
    from aimip.cli import main as cli_main
    from aimip.runner import SlurmOptions, render_sbatch_script
    from aimip.services import plan
    from aimip.services.cards import merge_config_and_cli
    from aimip.site_config import SiteConfig, load_site_config
    from aimip.submit import check_job_script
    import aimip.validators as validators_mod

    py312 = _make_py312_shim(safe_gate_root)
    runs_dir = safe_gate_root / "f05_runs"
    runs_dir.mkdir(mode=0o700)
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))

    # 1. `install-native.sh` accepts `--mem none --hint none --qos ... --constraint ...`.
    nat_pfx = safe_gate_root / "f05_nat"
    r_nat = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(nat_pfx),
            "--site",
            "generic-slurm",
            "--partition",
            "acc_bscls",
            "--account",
            "bsc99",
            "--gres",
            "gpu:1",
            "--mem",
            "none",
            "--hint",
            "none",
            "--qos",
            "acc_bscls",
            "--constraint",
            "hopper",
            "--run-root",
            str(runs_dir),
            "--python",
            py312,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nat.returncode == 0, r_nat.stderr + r_nat.stdout
    nat_site = load_site_config(str(nat_pfx / "site.json"))
    assert nat_site.mem == ""
    assert nat_site.hint == ""
    assert nat_site.qos == "acc_bscls"
    assert nat_site.constraint == "hopper"

    # 2. `install-container.sh` accepts `--mem none --hint none --qos ... --constraint ...`.
    cnt_pfx = safe_gate_root / "f05_cnt"
    real_version = (REPO_ROOT / "container" / "VERSION").read_text(encoding="utf-8").strip()
    (cnt_pfx / "images").mkdir(parents=True)
    (cnt_pfx / "images" / f"aimip-{real_version}.sif").write_bytes(b"F05_PREBUILT_SIF")
    fakebin = safe_gate_root / "f05_fakebin"
    fakebin.mkdir()
    fake_appt = fakebin / "apptainer"
    fake_appt.write_text(
        textwrap.dedent(
            f"""\
            #!/bin/bash
            set -u
            if [ "${{1:-}}" = "-s" ] && [ "${{2:-}}" = "exec" ]; then
              shift 2
              while [ $# -gt 0 ]; do
                case "$1" in
                  --containall|--cleanenv|--no-home|--unsquash|--nv) shift;;
                  --pwd|-B|--env) shift 2;;
                  *) break;;
                esac
              done
              shift
              if [ "${{1:-}}" = "python" ]; then
                shift
                while [ $# -gt 0 ]; do
                  case "$1" in -I|-B) shift;; *) break;; esac
                done
                if [ "${{1:-}}" = "-c" ]; then exit 0; fi
                if [ "${{1:-}}" = "-m" ] && [ "${{2:-}}" = "aimip" ] && [ "${{3:-}}" = "--version" ]; then
                  printf 'aimip-claima %s\\n' {real_version!r}
                  exit 0
                fi
              fi
              exit 0
            fi
            exit 2
            """
        ),
        encoding="utf-8",
    )
    fake_appt.chmod(0o755)
    (fakebin / "sbatch").write_text("#!/bin/bash\necho 7777\n", encoding="utf-8")
    (fakebin / "sbatch").chmod(0o755)
    cnt_env = dict(os.environ)
    cnt_env["PATH"] = f"{fakebin}:{os.environ.get('PATH', '')}"
    r_cnt = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--prefix",
            str(cnt_pfx),
            "--site",
            "generic-slurm",
            "--runtime",
            "apptainer",
            "--partition",
            "booster",
            "--account",
            "proj_b",
            "--mem",
            "none",
            "--hint",
            "none",
            "--qos",
            "qos_gpu",
            "--constraint",
            "a100",
            "--run-root",
            str(runs_dir),
        ],
        env=cnt_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cnt.returncode == 0, r_cnt.stderr + r_cnt.stdout
    cnt_site = load_site_config(str(cnt_pfx / "site.json"))
    assert cnt_site.mem == ""
    assert cnt_site.hint == ""
    assert cnt_site.qos == "qos_gpu"
    assert cnt_site.constraint == "a100"

    # 3. `aimip site init` supports `--mem none --hint none --qos ... --constraint ...`, while default sbatch dict shape stays unchanged.
    cli_site = safe_gate_root / "f05_cli_site.json"
    assert (
        cli_main(
            [
                "site",
                "init",
                "--preset",
                "generic-slurm",
                "--out",
                str(cli_site),
                "--partition",
                "acc_bscls",
                "--account",
                "bsc99",
                "--mem",
                "none",
                "--hint",
                "none",
                "--qos",
                "gp_acc",
                "--constraint",
                "hopper",
                "--run-root",
                str(runs_dir),
                "--overwrite",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    loaded_cli_site = load_site_config(str(cli_site))
    assert loaded_cli_site.mem == ""
    assert loaded_cli_site.hint == ""
    assert loaded_cli_site.qos == "gp_acc"
    assert loaded_cli_site.constraint == "hopper"

    # 4. `render_sbatch_script` omits `--mem` and `--hint`, emits `--qos` and `--constraint`, and passes both submit gates!
    run_dir = runs_dir / "mn5_job"
    run_dir.mkdir(mode=0o700)
    opts = SlurmOptions.from_site(loaded_cli_site)
    script_txt = render_sbatch_script(
        model_name="ace2-era5",
        out_dir=str(run_dir),
        playground_dir=str(cnt_pfx),
        slurm_opts=opts,
        default_walltime="00:20:00",
    )
    sbatch_lines = script_txt.splitlines()
    assert "#SBATCH --qos=gp_acc" in sbatch_lines
    assert "#SBATCH --constraint=hopper" in sbatch_lines
    assert not any(line.startswith("#SBATCH --mem") for line in sbatch_lines)
    assert not any(line.startswith("#SBATCH --hint") for line in sbatch_lines)

    sbatch_file = run_dir / "job.sbatch"
    sbatch_file.write_text(script_txt, encoding="utf-8")
    sbatch_file.chmod(0o600)
    check_job_script(str(sbatch_file), str(run_dir), str(cnt_pfx))
    r_sub = subprocess.run([str(cnt_pfx / "bin" / "aimip"), "submit", str(run_dir)], env=cnt_env, capture_output=True, text=True, check=False)
    assert r_sub.returncode == 0, r_sub.stderr

    # `#SBATCH --hint=multithread` MUST remain refused by both Python and wrapper gates.
    bad_dir = runs_dir / "bad_hint_job"
    bad_dir.mkdir(mode=0o700)
    bad_sbatch = bad_dir / "job.sbatch"
    bad_sbatch.write_text(
        "#!/bin/bash\n# aimip-generated v1\n#SBATCH --hint=multithread\n"
        f'"{cnt_pfx}/bin/aimip" exec-fme "{bad_dir}"\n',
        encoding="utf-8",
    )
    bad_sbatch.chmod(0o600)
    with pytest.raises(ValidationError):
        check_job_script(str(bad_sbatch), str(bad_dir), str(cnt_pfx))
    r_bad_sub = subprocess.run([str(cnt_pfx / "bin" / "aimip"), "submit", str(bad_dir)], env=cnt_env, capture_output=True, text=True, check=False)
    assert r_bad_sub.returncode != 0

    # 5. `plan` + `experiment.yaml` (`merge_config_and_cli`) round-trip `qos`, `constraint`, `hint`, `mem=none`, and Levante stays unchanged.
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(cnt_pfx))
    monkeypatch.setenv("AIMIP_HOME", str(cnt_pfx))
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(cli_site))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(runs_dir))
    exp_yaml = safe_gate_root / "exp_f05.yaml"
    exp_yaml.write_text(
        "model: ace2-era5\nstart: '1979-01-01T00:00:00'\nsteps: 4\n"
        "resources:\n  qos: gp_debug\n  constraint: hopper\n  mem: none\n  hint: none\n",
        encoding="utf-8",
    )
    merged_spec = merge_config_and_cli(str(exp_yaml), {"resources": {"qos": "gp_acc"}})
    resolved_plan = plan(merged_spec, playground_dir=str(cnt_pfx), site_config_path=str(cli_site))
    assert resolved_plan.resources["qos"] == "gp_acc"
    assert resolved_plan.resources["constraint"] == "hopper"
    assert resolved_plan.resources["mem"] == ""
    assert resolved_plan.canonical_payload["resources"]["qos"] == "gp_acc"
    assert resolved_plan.canonical_payload["resources"]["constraint"] == "hopper"
    assert resolved_plan.canonical_payload["resources"]["hint"] == ""

    lev_site = SiteConfig(
        name="levante",
        scheduler="slurm",
        runtime="apptainer",
        partition="gpu",
        account="dkrz_test",
        gres="gpu:a100_80:1",
        cpus_per_task=32,
        mem="64G",
        max_time="12:00:00",
        run_root=str(runs_dir),
    )
    lev_script = render_sbatch_script(
        model_name="ace2-era5",
        out_dir=str(run_dir),
        playground_dir=str(cnt_pfx),
        slurm_opts=SlurmOptions.from_site(lev_site),
        default_walltime="00:20:00",
    ).splitlines()
    assert "#SBATCH --hint=nomultithread" in lev_script
    assert "#SBATCH --mem=64G" in lev_script
    assert not any(line.startswith(("#SBATCH --qos=", "#SBATCH --constraint=")) for line in lev_script)


def test_f06_aarch64_and_blackwell_torch24_refusal_for_camulator_and_sdyff(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`install-native.sh --with-camulator/--with-sdyff` refuses default cu121 on aarch64 up front; Blackwell GPUs fail fast with clear error."""
    import torch
    from aimip.camulator import run_camulator
    from aimip.sdyff import run_sdyff

    py312 = _make_py312_shim(safe_gate_root)
    runs_dir = safe_gate_root / "f06_runs"
    runs_dir.mkdir(mode=0o700)

    arm_bin = safe_gate_root / "f06_arm_bin"
    arm_bin.mkdir()
    fake_uname = arm_bin / "uname"
    fake_uname.write_text(
        "#!/bin/bash\n"
        'if [ "${1:-}" = "-m" ]; then echo aarch64; else echo Linux; fi\n',
        encoding="utf-8",
    )
    fake_uname.chmod(0o755)
    fake_cxx = arm_bin / "g++"
    fake_cxx.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    fake_cxx.chmod(0o755)

    arm_env = dict(os.environ)
    arm_env["PATH"] = f"{arm_bin}:{os.environ.get('PATH', '')}"
    arm_env.pop("AIMIP_CAMULATOR_TORCH_INDEX", None)
    arm_env.pop("AIMIP_SDYFF_TORCH_INDEX", None)

    # 1. `install-native.sh --with-camulator` and `--with-sdyff` fail immediately on `aarch64` with actionable message.
    for flag, pfx_name in (("--with-camulator", "arm_cam"), ("--with-sdyff", "arm_sdyff")):
        pfx = safe_gate_root / pfx_name
        res = subprocess.run(
            [
                "/bin/bash",
                str(INSTALL_NATIVE_PATH),
                "--prefix",
                str(pfx),
                "--site",
                "local",
                "--run-root",
                str(runs_dir),
                "--python",
                py312,
                flag,
                "--dry-run",
            ],
            env=arm_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2
        assert "aarch64" in res.stderr
        assert "2.4.1" in res.stderr
        assert flag in res.stderr
        assert not (pfx / "bin" / "aimip").exists()

    # `--with-emu` on `aarch64` (20 PyTorch 2.14+cu130 models) continues to succeed, as does explicit custom wheel index override.
    pfx_emu = safe_gate_root / "arm_emu_ok"
    res_emu = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(pfx_emu),
            "--site",
            "local",
            "--run-root",
            str(runs_dir),
            "--python",
            py312,
            "--with-emu",
            "--dry-run",
        ],
        env=arm_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_emu.returncode == 0, res_emu.stderr

    custom_env = dict(arm_env)
    custom_env["AIMIP_CAMULATOR_TORCH_INDEX"] = "https://wheels.example.org/aarch64"
    pfx_ovr = safe_gate_root / "arm_cam_ovr"
    res_ovr = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(pfx_ovr),
            "--site",
            "local",
            "--run-root",
            str(runs_dir),
            "--python",
            py312,
            "--with-camulator",
            "--dry-run",
        ],
        env=custom_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ovr.returncode == 0, res_ovr.stderr

    # 2. Blackwell GPUs (`sm_100` B200 / `sm_120` GB10) fail fast at startup when PyTorch lacks `sm_100+` / PTX, while A100 (`sm_80`) passes.
    cu121_archs = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: list(cu121_archs), raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (10, 0), raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_a: "NVIDIA B200", raising=False)

    bw_out = runs_dir / "bw_job"
    bw_out.mkdir(mode=0o700)
    with pytest.raises(ConfigError, match=r"NVIDIA B200.*sm_100"):
        run_camulator(str(bw_out), {"device": "cuda"})

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0), raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_a: "NVIDIA GB10", raising=False)
    with pytest.raises(ConfigError, match=r"NVIDIA GB10.*sm_120"):
        run_sdyff(str(bw_out), {"device": "cuda"})

    # A100 `(8, 0)` (`sm_80`) passes the GPU architecture gate and reaches code_dir verification as normal.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (8, 0), raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_a: "NVIDIA A100-SXM4-80GB", raising=False)
    missing_code = safe_gate_root / "missing_cam_code"
    with pytest.raises((ConfigError, ValidationError), match="miles-credit|CAMulator|missing"):
        run_camulator(str(bw_out), {"device": "cuda", "code_dir": str(missing_code)})


def test_f07_prereq_checks_missing_venv_ensurepip_and_userns_mksquashfs_build_hints(
    safe_gate_root: pathlib.Path,
) -> None:
    """`install-native.sh` checks `venv`+`ensurepip` up front; `install-container.sh --build` diagnoses userns/mksquashfs errors; docs align."""
    runs_dir = safe_gate_root / "f07_runs"
    runs_dir.mkdir(mode=0o700)

    # 1. Fake Python 3.12 lacking `ensurepip` (Debian/Ubuntu without `python3.12-venv`) is caught before creating prefix/venvs.
    no_venv_py = safe_gate_root / "py312_no_ensurepip"
    no_venv_py.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args and args[0] == '-c':\n"
        "    code = args[1]\n"
        "    if 'ensurepip' in code or 'venv' in code:\n"
        "        sys.exit(1)\n"
        "    class _V(tuple):\n"
        "        major, minor, micro, releaselevel, serial = 3, 12, 0, 'final', 0\n"
        "    sys.version_info = _V((3, 12, 0, 'final', 0))\n"
        "    exec(compile(code, '<string>', 'exec'), {'__name__': '__main__'})\n"
        "elif args and args[0] == '-V':\n"
        "    print('Python 3.12.0')\n",
        encoding="utf-8",
    )
    no_venv_py.chmod(0o755)
    pfx_novenv = safe_gate_root / "f07_novenv"
    r_novenv = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(pfx_novenv),
            "--site",
            "local",
            "--run-root",
            str(runs_dir),
            "--python",
            str(no_venv_py),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_novenv.returncode == 2
    assert "venv" in r_novenv.stderr.lower()
    assert not (pfx_novenv / "bin" / "aimip").exists()

    # 2. `install-container.sh --build` surfaces actionable userns/fakeroot and `mksquashfs` hints when `apptainer build` fails.
    fakebin = safe_gate_root / "f07_fakebin"
    fakebin.mkdir()
    fake_appt = fakebin / "apptainer"
    fake_appt.write_text(
        textwrap.dedent(
            """\
            #!/bin/bash
            set -u
            if [ "${1:-}" = "build" ]; then
              if [ "${FAKE_BUILD_ERR:-}" = "userns" ]; then
                echo "FATAL: Failed to create user namespace: user namespace disabled" >&2
              elif [ "${FAKE_BUILD_ERR:-}" = "mksquashfs" ]; then
                echo "FATAL: while creating SIF: mksquashfs: executable file not found in \\$PATH" >&2
              fi
              exit 1
            fi
            exit 0
            """
        ),
        encoding="utf-8",
    )
    fake_appt.chmod(0o755)

    env_uns = dict(os.environ)
    env_uns["PATH"] = f"{fakebin}:{os.environ.get('PATH', '')}"
    env_uns["AIMIP_MIN_TMP_KIB"] = "1024"
    env_uns["FAKE_BUILD_ERR"] = "userns"
    r_uns = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--prefix",
            str(safe_gate_root / "f07_uns"),
            "--site",
            "local",
            "--runtime",
            "apptainer",
            "--run-root",
            str(runs_dir),
            "--build",
        ],
        env=env_uns,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_uns.returncode == 2
    assert "user namespace" in r_uns.stderr.lower()
    assert "bundle" in r_uns.stderr.lower()

    env_sq = dict(env_uns)
    env_sq["FAKE_BUILD_ERR"] = "mksquashfs"
    r_sq = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--prefix",
            str(safe_gate_root / "f07_sq"),
            "--site",
            "local",
            "--runtime",
            "apptainer",
            "--run-root",
            str(runs_dir),
            "--build",
        ],
        env=env_sq,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_sq.returncode == 2
    assert "mksquashfs" in r_sq.stderr.lower()
    assert "squashfs" in r_sq.stderr.lower()

    # 3. `README.md` includes a concise Requirements summary before `## Where to start`, and `docs/installation.md` §2 names all 3 compiler flags.
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Requirements" in readme_txt
    assert readme_txt.index("## Requirements") < readme_txt.index("## Where to start")
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    sec2 = inst_txt.split("## 2. Choose container or native mode", 1)[1].split("## 3.", 1)[0]
    assert "--with-camulator" in sec2 and "--with-sdyff" in sec2


def test_f08_generic_slurm_warns_when_run_root_omitted_defaulting_to_home(
    safe_gate_root: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """omitting `--run-root` on `generic-slurm` warns loudly that runs default to `${HOME}/aimip-runs`, while `--site local` does not."""
    from aimip.cli import main as cli_main

    py312 = _make_py312_shim(safe_gate_root)
    fake_home = safe_gate_root / "f08_home"
    fake_home.mkdir(mode=0o700)
    runs_dir = safe_gate_root / "f08_runs"
    runs_dir.mkdir(mode=0o700)

    env_base = dict(os.environ)
    env_base["HOME"] = str(fake_home)

    # 1. `install-native.sh --site generic-slurm` without `--run-root` warns on stderr.
    r_nat_warn = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(safe_gate_root / "f08_nat_warn"),
            "--site",
            "generic-slurm",
            "--partition",
            "gpu",
            "--account",
            "proj",
            "--python",
            py312,
            "--dry-run",
        ],
        env=env_base,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nat_warn.returncode == 0, r_nat_warn.stderr
    assert "WARNING" in r_nat_warn.stderr
    assert "--run-root" in r_nat_warn.stderr

    # `--site local` without `--run-root` and `--site generic-slurm --run-root <scratch>` emit NO warning.
    r_nat_local = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(safe_gate_root / "f08_nat_local"),
            "--site",
            "local",
            "--python",
            py312,
            "--dry-run",
        ],
        env=env_base,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nat_local.returncode == 0
    assert "WARNING" not in r_nat_local.stderr

    r_nat_rr = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(safe_gate_root / "f08_nat_rr"),
            "--site",
            "generic-slurm",
            "--partition",
            "gpu",
            "--account",
            "proj",
            "--run-root",
            str(runs_dir),
            "--python",
            py312,
            "--dry-run",
        ],
        env=env_base,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nat_rr.returncode == 0
    assert "WARNING" not in r_nat_rr.stderr

    # 2. `install-container.sh --site generic-slurm` without `--run-root` warns on stderr.
    cnt_pfx = safe_gate_root / "f08_cnt_warn"
    real_version = (REPO_ROOT / "container" / "VERSION").read_text(encoding="utf-8").strip()
    (cnt_pfx / "images").mkdir(parents=True)
    (cnt_pfx / "images" / f"aimip-{real_version}.sif").write_bytes(b"F08_SIF")
    fakebin = safe_gate_root / "f08_fakebin"
    fakebin.mkdir()
    fake_appt = fakebin / "apptainer"
    fake_appt.write_text(
        textwrap.dedent(
            f"""\
            #!/bin/bash
            set -u
            if [ "${{1:-}}" = "-s" ] && [ "${{2:-}}" = "exec" ]; then
              shift 2
              while [ $# -gt 0 ]; do
                case "$1" in
                  --containall|--cleanenv|--no-home|--unsquash|--nv) shift;;
                  --pwd|-B|--env) shift 2;;
                  *) break;;
                esac
              done
              shift
              if [ "${{1:-}}" = "python" ]; then
                shift
                while [ $# -gt 0 ]; do
                  case "$1" in -I|-B) shift;; *) break;; esac
                done
                if [ "${{1:-}}" = "-c" ]; then exit 0; fi
                if [ "${{1:-}}" = "-m" ] && [ "${{2:-}}" = "aimip" ] && [ "${{3:-}}" = "--version" ]; then
                  printf 'aimip-claima %s\\n' {real_version!r}
                  exit 0
                fi
              fi
              exit 0
            fi
            exit 2
            """
        ),
        encoding="utf-8",
    )
    fake_appt.chmod(0o755)
    (fakebin / "sbatch").write_text("#!/bin/bash\necho 8888\n", encoding="utf-8")
    (fakebin / "sbatch").chmod(0o755)
    cnt_env = dict(env_base)
    cnt_env["PATH"] = f"{fakebin}:{os.environ.get('PATH', '')}"
    r_cnt_warn = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--prefix",
            str(cnt_pfx),
            "--site",
            "generic-slurm",
            "--runtime",
            "apptainer",
            "--partition",
            "gpu",
            "--account",
            "proj",
        ],
        env=cnt_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cnt_warn.returncode == 0, r_cnt_warn.stderr + r_cnt_warn.stdout
    assert "WARNING" in r_cnt_warn.stderr
    assert "--run-root" in r_cnt_warn.stderr

    # 3. `aimip site init --preset generic-slurm` without `--run-root` warns on stderr too.
    site_out = safe_gate_root / "f08_site.json"
    assert (
        cli_main(
            [
                "site",
                "init",
                "--preset",
                "generic-slurm",
                "--out",
                str(site_out),
                "--partition",
                "gpu",
                "--account",
                "proj",
                "--overwrite",
            ]
        )
        == 0
    )
    err_txt = capsys.readouterr().err
    assert "WARNING" in err_txt and "--run-root" in err_txt


def test_f09_site_init_defaults_to_generic_slurm_and_missing_apptainer_hides_levante_spack_path(
    safe_gate_root: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`aimip site init` defaults `--preset` to `generic-slurm`, and missing `apptainer` gives a generic module hint without `/sw/spack-levante`."""
    from aimip.cli import main as cli_main
    from aimip.site_config import init_site_config, load_site_config

    runs_dir = safe_gate_root / "f09_runs"
    runs_dir.mkdir(mode=0o700)

    # 1. `aimip site init` (and `init_site_config`) without `--preset` defaults to `generic-slurm` rather than `levante`.
    cli_site = safe_gate_root / "f09_cli_site.json"
    assert (
        cli_main(
            [
                "site",
                "init",
                "--out",
                str(cli_site),
                "--partition",
                "gpu_p",
                "--account",
                "proj_a",
                "--run-root",
                str(runs_dir),
                "--overwrite",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    cfg_cli = load_site_config(str(cli_site))
    assert cfg_cli.name == "generic-slurm"
    assert cfg_cli.gres == "gpu:1"
    assert cfg_cli.cpus_per_task == 16
    assert cfg_cli.extra_ro_binds == ()

    api_site = safe_gate_root / "f09_api_site.json"
    _, cfg_api = init_site_config(
        out_path=str(api_site),
        partition="gpu_p",
        account="proj_a",
        run_root=str(runs_dir),
        overwrite=True,
    )
    assert cfg_api.name == "generic-slurm"
    assert cfg_api.extra_ro_binds == ()

    # 2. `install-container.sh --runtime apptainer` without `apptainer` on PATH prints a generic hint, never `/sw/spack-levante/...`.
    min_bin = safe_gate_root / "f09_minbin"
    min_bin.mkdir()
    for tool in ("dirname", "tr", "uname", "ls", "sed", "awk", "sha256sum", "shasum", "python3"):
        tpath = shutil.which(tool)
        if tpath:
            (min_bin / tool).symlink_to(tpath)
    env_no_appt = dict(os.environ)
    env_no_appt["PATH"] = str(min_bin)
    r_no_appt = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--prefix",
            str(safe_gate_root / "f09_no_appt"),
            "--site",
            "generic-slurm",
            "--runtime",
            "apptainer",
            "--partition",
            "gpu",
            "--account",
            "proj",
            "--run-root",
            str(runs_dir),
        ],
        env=env_no_appt,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_no_appt.returncode == 2
    assert "spack-levante" not in r_no_appt.stderr
    assert "apptainer not found on PATH" in r_no_appt.stderr
    assert "module load" in r_no_appt.stderr


def test_f02_r1_allow_group_parents_opt_in_doctor_warning_and_site_show(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """setgid 2775 parents are refused by default, enabled only via `--allow-group-parents` (shown in `site show`), and `doctor` warns naming parent+group."""
    import grp
    from aimip.cli import main as cli_main
    from aimip.services import render_doctor_report
    from aimip.site_config import load_site_config
    import aimip.validators as validators_mod

    py312 = _make_py312_shim(safe_gate_root)
    gpfs_scratch = safe_gate_root / "r1_gpfs_scratch"
    gpfs_scratch.mkdir()
    try:
        os.chown(gpfs_scratch, -1, os.getegid())
    except OSError:
        pass
    os.chmod(gpfs_scratch, 0o2775)
    scratch_real = os.path.realpath(str(gpfs_scratch))
    try:
        expected_grp = grp.getgrgid(gpfs_scratch.stat().st_gid).gr_name
    except KeyError:
        expected_grp = str(gpfs_scratch.stat().st_gid)

    user_dir = gpfs_scratch / "alice"
    run_root = user_dir / "aimip-runs"
    run_root.mkdir(parents=True)
    os.chmod(user_dir, (user_dir.stat().st_mode & ~0o022) | 0o700)
    os.chmod(run_root, (run_root.stat().st_mode & ~0o022) | 0o700)

    pg_dir = safe_gate_root / "r1_pg"
    (pg_dir / "bin").mkdir(parents=True)
    (pg_dir / "data").mkdir(parents=True)
    (pg_dir / "VERSION").write_text(__version__ + "\n", encoding="utf-8")

    site_path = pg_dir / "site.json"
    site_path.write_text(
        json.dumps(
            {
                "name": "local",
                "scheduler": "none",
                "runtime": "native",
                "sbatch": {},
                "run_root": str(run_root),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIMIP_HOME", str(pg_dir))
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(pg_dir))
    monkeypatch.setenv("AIMIP_DATA", str(pg_dir / "data"))
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_path))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(run_root))
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{run_root}/", f"{os.path.realpath(str(run_root))}/"))

    run_dir = run_root / "first"
    run_dir.mkdir()
    os.chmod(run_dir, (run_dir.stat().st_mode & ~0o022) | 0o755)
    (run_dir / "config.yaml").write_text("{}\n", encoding="utf-8")
    (run_dir / "config.yaml").chmod(0o644)
    (run_dir / "job.sbatch").write_text(
        f'#!/bin/bash\n# aimip-generated v1\n\nset -euo pipefail\n"{pg_dir}/bin/aimip" exec-fme "{run_dir}"\n',
        encoding="utf-8",
    )
    (run_dir / "job.sbatch").chmod(0o644)

    fakebin = safe_gate_root / "r1_fakebin"
    default_wrapper = _render_test_wrapper(pg_dir, fakebin, run_root, pg_dir / "bin" / "aimip")

    # 1. Default (`allow_group_parents` off): 2775 parent above `run_root` is REFUSED everywhere (as on main), naming `--allow-group-parents`.
    with pytest.raises(ValidationError, match=r"writable by others without sticky bit.*--allow-group-parents"):
        check_trusted_run_dir(str(run_dir))
    with pytest.raises(ValidationError, match=r"writable by others without sticky bit.*--allow-group-parents"):
        core_svc._canonicalize_run_path(str(run_dir), label="run", for_output=True)
    doc_default = doctor(site_config_path=str(site_path))
    perm_def = next(c for c in doc_default["checks"] if c["name"] == "permissions")
    assert perm_def["status"] == "fail"
    assert not doc_default["ok"]

    w_env = dict(os.environ)
    w_env["PATH"] = f"{fakebin}:{w_env.get('PATH', '')}"
    r_sub_def = subprocess.run([str(default_wrapper), "submit", str(run_dir)], env=w_env, capture_output=True, text=True, check=False)
    assert r_sub_def.returncode != 0
    assert "--allow-group-parents" in r_sub_def.stderr

    # 2. Both installers and `aimip site init` accept `--allow-group-parents`, persist it in `site.json`, and show it in `aimip site show`.
    nat_pfx = safe_gate_root / "r1_nat_pfx"
    r_nat = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(nat_pfx),
            "--site",
            "local",
            "--run-root",
            str(run_root),
            "--allow-group-parents",
            "--python",
            py312,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nat.returncode == 0, r_nat.stderr
    assert load_site_config(str(nat_pfx / "site.json")).allow_group_parents is True

    cnt_pfx = safe_gate_root / "r1_cnt_pfx"
    real_version = (REPO_ROOT / "container" / "VERSION").read_text(encoding="utf-8").strip()
    (cnt_pfx / "images").mkdir(parents=True)
    (cnt_pfx / "images" / f"aimip-{real_version}.sif").write_bytes(b"R1_SIF")
    fake_appt = fakebin / "apptainer"
    fake_appt.write_text(
        textwrap.dedent(
            f"""\
            #!/bin/bash
            set -u
            if [ "${{1:-}}" = "-s" ] && [ "${{2:-}}" = "exec" ]; then
              shift 2
              while [ $# -gt 0 ]; do
                case "$1" in
                  --containall|--cleanenv|--no-home|--unsquash|--nv) shift;;
                  --pwd|-B|--env) shift 2;;
                  *) break;;
                esac
              done
              shift
              if [ "${{1:-}}" = "python" ]; then
                shift
                while [ $# -gt 0 ]; do
                  case "$1" in -I|-B) shift;; *) break;; esac
                done
                if [ "${{1:-}}" = "-c" ]; then exit 0; fi
                if [ "${{1:-}}" = "-m" ] && [ "${{2:-}}" = "aimip" ] && [ "${{3:-}}" = "--version" ]; then
                  printf 'aimip-claima %s\\n' {real_version!r}
                  exit 0
                fi
              fi
              exit 0
            fi
            exit 2
            """
        ),
        encoding="utf-8",
    )
    fake_appt.chmod(0o755)
    r_cnt = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--prefix",
            str(cnt_pfx),
            "--site",
            "generic-slurm",
            "--runtime",
            "apptainer",
            "--partition",
            "gpu",
            "--account",
            "proj",
            "--run-root",
            str(run_root),
            "--allow-group-parents",
        ],
        env=w_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cnt.returncode == 0, r_cnt.stderr + r_cnt.stdout
    assert load_site_config(str(cnt_pfx / "site.json")).allow_group_parents is True

    capsys.readouterr()
    assert cli_main(["site", "show", "--site-config", str(cnt_pfx / "site.json")]) == 0
    show_out = capsys.readouterr().out
    assert "--allow-group-parents" in show_out

    # 3. With `--allow-group-parents` enabled in `site.json` and wrapper: 2775 parent above `run_root` is accepted,
    #    and `aimip doctor` emits a single `warn` naming the parent directory and its group!
    monkeypatch.setenv("AIMIP_HOME", str(cnt_pfx))
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(cnt_pfx))
    monkeypatch.setenv("AIMIP_DATA", str(cnt_pfx / "data"))
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(cnt_pfx / "site.json"))
    (cnt_pfx / "data").mkdir(exist_ok=True)

    cnt_run = run_root / "second"
    cnt_run.mkdir()
    os.chmod(cnt_run, (cnt_run.stat().st_mode & ~0o022) | 0o755)
    (cnt_run / "job.sbatch").write_text(
        f'#!/bin/bash\n# aimip-generated v1\n\nset -euo pipefail\n"{cnt_pfx}/bin/aimip" exec-fme "{cnt_run}"\n',
        encoding="utf-8",
    )
    (cnt_run / "job.sbatch").chmod(0o644)

    assert check_trusted_run_dir(str(cnt_run)) == str(cnt_run).rstrip("/")
    assert core_svc._canonicalize_run_path(str(cnt_run), label="run", for_output=True) == os.path.realpath(str(cnt_run))
    r_sub_opt = subprocess.run([str(cnt_pfx / "bin" / "aimip"), "submit", str(cnt_run)], env=w_env, capture_output=True, text=True, check=False)
    assert r_sub_opt.returncode == 0, r_sub_opt.stderr

    doc_opt = doctor(site_config_path=str(cnt_pfx / "site.json"))
    perm_checks = [c for c in doc_opt["checks"] if c["name"] == "permissions"]
    assert len(perm_checks) == 1
    perm_opt = perm_checks[0]
    assert perm_opt["ok"] is True
    assert perm_opt["status"] == "warn"
    assert (str(gpfs_scratch) in perm_opt["detail"]) or (scratch_real in perm_opt["detail"])
    assert expected_grp in perm_opt["detail"]
    assert "can rename the run root after checks" in perm_opt["detail"]
    assert "native installs read the job's config by path" in perm_opt["detail"]
    rendered_doc = render_doctor_report(doc_opt)
    assert any(line.startswith("WARN") and "permissions" in line for line in rendered_doc.splitlines())

    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    tr_txt = (REPO_ROOT / "docs" / "troubleshooting.md").read_text(encoding="utf-8")
    assert "--allow-group-parents" in inst_txt
    assert "--allow-group-parents" in tr_txt


def test_f04_ca_bundle_missing_or_foreign_owned_warns_and_is_not_forwarded(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """missing or foreign-owned CA bundle vars warn and are omitted rather than aborting commands."""
    import aimip.emu as emu_mod

    fakebin = safe_gate_root / "f04_warn_bin"
    fakebin.mkdir()
    fakert = fakebin / "fakert"
    fakert.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$@" > "$FAKE_RT_LOG.argv"\n'
        'env > "$FAKE_RT_LOG.env"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fakert.chmod(0o755)

    real_ls = shutil.which("ls") or "/bin/ls"
    foreign_ca = safe_gate_root / "shared_conda_cacert.pem"
    foreign_ca.write_text("-----BEGIN CERTIFICATE-----\nCONDA\n-----END CERTIFICATE-----\n", encoding="utf-8")
    foreign_ca.chmod(0o644)
    foreign_ca_real = os.path.realpath(str(foreign_ca))

    fake_ls = fakebin / "ls"
    fake_ls.write_text(
        "#!/bin/bash\n"
        f'if [ "${{1:-}}" = "-ln" ] && [ "${{2:-}}" = {foreign_ca_real!r} ]; then\n'
        f'  printf -- "-rw-r--r-- 1 65534 65534 64 Jan  1 00:00 %s\\n" {foreign_ca_real!r}\n'
        "  exit 0\n"
        "fi\n"
        f'exec {real_ls!r} "$@"\n',
        encoding="utf-8",
    )
    fake_ls.chmod(0o755)

    pfx = safe_gate_root / "f04_warn_pfx"
    runs_dir = safe_gate_root / "f04_warn_runs"
    (pfx / "data").mkdir(parents=True)
    runs_dir.mkdir(mode=0o700)
    wrapper_bin = _render_test_wrapper(pfx, fakebin, runs_dir, pfx / "bin" / "aimip")
    rt_log = safe_gate_root / "f04_warn_rt"

    # 1. Missing CA file: warns on stderr, command succeeds (`rc == 0`), CA var not forwarded, proxy var still forwarded.
    missing_ca = safe_gate_root / "does_not_exist_ca.pem"
    env_miss = dict(os.environ)
    env_miss.update(
        {
            "PATH": f"{fakebin}:{os.environ.get('PATH', '')}",
            "FAKE_RT_LOG": str(rt_log),
            "https_proxy": "http://proxy.hpc.internal:8080",
            "SSL_CERT_FILE": str(missing_ca),
        }
    )
    r_miss = subprocess.run([str(wrapper_bin), "fetch", "-m", "ace2-era5"], env=env_miss, capture_output=True, text=True, check=False)
    assert r_miss.returncode == 0, r_miss.stderr
    assert "warning" in r_miss.stderr.lower() and "ssl_cert_file" in r_miss.stderr.lower()
    miss_argv = (safe_gate_root / "f04_warn_rt.argv").read_text(encoding="utf-8").splitlines()
    miss_env = dict(
        line.split("=", 1)
        for line in (safe_gate_root / "f04_warn_rt.env").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert "APPTAINERENV_SSL_CERT_FILE" not in miss_env
    assert str(missing_ca) not in "\n".join(miss_argv)
    assert miss_env.get("APPTAINERENV_https_proxy") == "http://proxy.hpc.internal:8080"

    # 2. Foreign-owned CA file (neither root nor caller): warns on stderr, command succeeds, CA var not forwarded or mounted.
    env_for = dict(os.environ)
    env_for.update(
        {
            "PATH": f"{fakebin}:{os.environ.get('PATH', '')}",
            "FAKE_RT_LOG": str(rt_log),
            "REQUESTS_CA_BUNDLE": str(foreign_ca),
        }
    )
    r_for = subprocess.run([str(wrapper_bin), "fetch", "-m", "ace2-era5"], env=env_for, capture_output=True, text=True, check=False)
    assert r_for.returncode == 0, r_for.stderr
    assert "warning" in r_for.stderr.lower() and "requests_ca_bundle" in r_for.stderr.lower()
    for_argv = (safe_gate_root / "f04_warn_rt.argv").read_text(encoding="utf-8").splitlines()
    for_env = dict(
        line.split("=", 1)
        for line in (safe_gate_root / "f04_warn_rt.env").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert "APPTAINERENV_REQUESTS_CA_BUNDLE" not in for_env
    assert foreign_ca_real not in "\n".join(for_argv)

    # 3. Native `_job_env(..., allow_network_proxy=True)` warns and omits missing, foreign-owned, or group-writable CA files,
    #    while forwarding a valid caller-owned CA file.
    for ck in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "AWS_CA_BUNDLE"):
        monkeypatch.delenv(ck, raising=False)

    capsys.readouterr()
    monkeypatch.setenv("SSL_CERT_FILE", str(missing_ca))
    jenv_miss = emu_mod._job_env(str(runs_dir), allow_network_proxy=True)
    assert "SSL_CERT_FILE" not in jenv_miss
    assert "SSL_CERT_FILE" in capsys.readouterr().err
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)

    real_stat = os.stat

    def _fake_foreign_stat(p: Any, *a: Any, **kw: Any) -> os.stat_result:
        st_r = real_stat(p, *a, **kw)
        if os.fspath(p) == foreign_ca_real:
            vals = list(st_r)
            vals[4] = os.geteuid() + 1000
            return os.stat_result(vals)
        return st_r

    capsys.readouterr()
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", foreign_ca_real)
    with monkeypatch.context() as mp_st:
        mp_st.setattr(os, "stat", _fake_foreign_stat)
        jenv_for = emu_mod._job_env(str(runs_dir), allow_network_proxy=True)
    assert "REQUESTS_CA_BUNDLE" not in jenv_for
    assert "REQUESTS_CA_BUNDLE" in capsys.readouterr().err
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

    gw_ca = safe_gate_root / "group_writable_ca.pem"
    gw_ca.write_text("-----BEGIN CERTIFICATE-----\nGW\n-----END CERTIFICATE-----\n", encoding="utf-8")
    os.chmod(gw_ca, 0o664)
    capsys.readouterr()
    monkeypatch.setenv("CURL_CA_BUNDLE", str(gw_ca))
    jenv_gw = emu_mod._job_env(str(runs_dir), allow_network_proxy=True)
    assert "CURL_CA_BUNDLE" not in jenv_gw
    assert "CURL_CA_BUNDLE" in capsys.readouterr().err
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)

    valid_ca = safe_gate_root / "caller_owned_ca.pem"
    valid_ca.write_text("-----BEGIN CERTIFICATE-----\nOK\n-----END CERTIFICATE-----\n", encoding="utf-8")
    os.chmod(valid_ca, 0o600)
    capsys.readouterr()
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(valid_ca))
    jenv_ok = emu_mod._job_env(str(runs_dir), allow_network_proxy=True)
    assert jenv_ok.get("REQUESTS_CA_BUNDLE") == os.path.realpath(str(valid_ca))
    assert capsys.readouterr().err == ""


def test_f05_docs_state_single_token_constraint_limit() -> None:
    """docs state `--constraint` takes a single token (no `&` or `|`), escape `\\|` inside table cells, and point to `SBATCH_CONSTRAINT`."""
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    sp_txt = (REPO_ROOT / "docs" / "slurm-and-paths.md").read_text(encoding="utf-8")
    for doc_txt in (inst_txt, sp_txt):
        assert "SBATCH_CONSTRAINT" in doc_txt
        assert "`&`" in doc_txt
    cons_rows = [line for line in inst_txt.splitlines() if line.startswith("|") and "--constraint <arch>" in line]
    assert len(cons_rows) == 1
    assert r"\|" in cons_rows[0]
    assert cons_rows[0].count("|") - cons_rows[0].count(r"\|") == 3


def test_f02_r1_recheck_container_doctor_and_offline_recipe(
    safe_gate_root: pathlib.Path,
) -> None:
    """R1c & R1d: container `aimip doctor` reports host 2775 parent via `AIMIP_HOST_*`; offline recipe omits `--allow-group-parents`."""
    import grp as grp_mod
    import re

    gpfs_scratch = safe_gate_root / "gpfs" / "scratch" / "r1c_proj"
    user_dir = gpfs_scratch / "alice"
    run_root = user_dir / "aimip-runs"
    run_root.mkdir(parents=True)
    try:
        os.chown(gpfs_scratch, -1, os.getegid())
    except OSError:
        pass
    os.chmod(gpfs_scratch, 0o2775)
    os.chmod(user_dir, (user_dir.stat().st_mode & ~0o022) | 0o755)
    os.chmod(run_root, (run_root.stat().st_mode & ~0o022) | 0o755)
    scratch_real = os.path.realpath(str(gpfs_scratch))
    expected_grp = grp_mod.getgrgid(gpfs_scratch.stat().st_gid).gr_name

    pfx = safe_gate_root / "r1c_cnt_pfx"
    (pfx / "data").mkdir(parents=True)
    (pfx / "VERSION").write_text(__version__ + "\n", encoding="utf-8")
    fakebin = safe_gate_root / "r1c_fakebin"
    fakebin.mkdir()
    fakert = fakebin / "fakert"
    fakert.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, subprocess, sys
            args = sys.argv[1:]
            while args and args[0] == "-s":
                args = args[1:]
            assert args and args[0] == "exec", args
            args = args[1:]
            cenv = {{"PATH": os.environ.get("PATH", "/usr/bin:/bin")}}
            while args:
                if args[0] in ("--containall", "--cleanenv", "--no-home", "--unsquash", "--nv"):
                    args = args[1:]
                elif args[0] in ("--pwd", "-B"):
                    args = args[2:]
                elif args[0] == "--env":
                    k, _, v = args[1].partition("=")
                    cenv[k] = v
                    args = args[2:]
                else:
                    break
            args = args[1:]
            assert args and args[0] == "python", args
            args = args[1:]
            while args and args[0] in ("-I", "-B"):
                args = args[1:]
            assert args[:2] == ["-m", "aimip"], args
            cli_argv = args[2:]
            code = (
                f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r})\\n"
                "import aimip.submit as sub_mod, aimip.services.core as core_mod\\n"
                "from aimip.cli import main\\n"
                "sub_mod.find_group_writable_setgid_ancestors = lambda _p: []\\n"
                "core_mod.check_ancestry = lambda *a, **kw: None\\n"
                "raise SystemExit(main(sys.argv[1:]))\\n"
            )
            res = subprocess.run([{sys.executable!r}, "-B", "-c", code, *cli_argv], env=cenv, check=False)
            raise SystemExit(res.returncode)
            """
        ),
        encoding="utf-8",
    )
    fakert.chmod(0o755)

    wrapper_def = _render_test_wrapper(pfx, fakebin, run_root, safe_gate_root / "aimip-r1c-def", allow_group_parents=False)
    wrapper_opt = _render_test_wrapper(pfx, fakebin, run_root, pfx / "bin" / "aimip", allow_group_parents=True)
    w_env = dict(os.environ)
    w_env["PATH"] = f"{fakebin}:{w_env.get('PATH', '')}"

    site_base = {
        "name": "generic-slurm",
        "scheduler": "slurm",
        "runtime": "apptainer",
        "sbatch": {"partition": "gpu", "account": "proj"},
        "run_root": str(run_root),
        "extra_ro_binds": [],
        "gpu_check": "nvidia-smi",
    }

    # 1. Default (`ALLOW_GROUP_PARENTS=0`): container `aimip doctor` fails `permissions` naming `--allow-group-parents`
    #    even when inside the container synthetic stub parents hide the host 2775 directory.
    (pfx / "site.json").write_text(json.dumps(site_base), encoding="utf-8")
    r_def = subprocess.run([str(wrapper_def), "doctor", "--json"], env=w_env, capture_output=True, text=True, check=False)
    assert r_def.returncode != 0
    payload_def = json.loads(r_def.stdout)["result"]
    perm_def = next(c for c in payload_def["checks"] if c["name"] == "permissions")
    assert perm_def["ok"] is False and perm_def["status"] == "fail", perm_def
    assert "--allow-group-parents" in perm_def["detail"]

    # 2. Opt-in (`ALLOW_GROUP_PARENTS=1`): container `aimip doctor` emits `WARN permissions` naming the host 2775 parent + group.
    (pfx / "site.json").write_text(json.dumps({**site_base, "allow_group_parents": True}), encoding="utf-8")
    r_opt_txt = subprocess.run([str(wrapper_opt), "doctor"], env=w_env, capture_output=True, text=True, check=False)
    assert any(
        line.startswith("WARN") and "permissions" in line and "group-writable parent" in line
        for line in r_opt_txt.stdout.splitlines()
    ), r_opt_txt.stdout + r_opt_txt.stderr
    assert (str(gpfs_scratch) in r_opt_txt.stdout) or (scratch_real in r_opt_txt.stdout)
    assert expected_grp in r_opt_txt.stdout

    r_opt_json = subprocess.run([str(wrapper_opt), "doctor", "--json"], env=w_env, capture_output=True, text=True, check=False)
    payload_opt = json.loads(r_opt_json.stdout)["result"]
    perm_opt = next(c for c in payload_opt["checks"] if c["name"] == "permissions")
    assert perm_opt["ok"] is True and perm_opt["status"] == "warn", perm_opt
    assert "group-writable parent" in perm_opt["detail"]
    assert (str(gpfs_scratch) in perm_opt["detail"]) or (scratch_real in perm_opt["detail"])
    assert expected_grp in perm_opt["detail"]

    # 3. `docs/installation.md` offline recipe omits `--allow-group-parents` from copy-paste `bash` blocks and points to group section.
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    offline_sec = inst_txt.split("## Clusters without internet", 1)[1].split("\n## ", 1)[0]
    bash_blocks = re.findall(r"```bash\n(.*?)```", offline_sec, flags=re.S)
    assert bash_blocks
    for blk in bash_blocks:
        assert "--allow-group-parents" not in blk
    assert "--allow-group-parents" in offline_sec
    assert "#one-installation-for-a-whole-group" in offline_sec


def test_dockerfile_copy_sources_staged_in_install_container_build_context(
    safe_gate_root: pathlib.Path,
) -> None:
    """`install-container.sh --build` stages every `COPY` source from `container/Dockerfile` (including `docs`) into `$PREFIX/build/ctx`."""
    import re

    df_txt = DOCKERFILE_PATH.read_text(encoding="utf-8").replace("\\\n", " ")
    copy_sources = [
        s
        for srcs, _ in re.findall(r"^COPY (.+) (\S+)$", df_txt, re.M)
        for s in srcs.split()
        if not s.startswith("--")
    ]
    assert "docs" in copy_sources

    real_version = (REPO_ROOT / "container" / "VERSION").read_text(encoding="utf-8").strip()
    runs_dir = safe_gate_root / "ctx_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    staged_report = safe_gate_root / "staged_ctx_report.json"

    fakebin = safe_gate_root / "ctx_fakebin"
    fakebin.mkdir()
    fake_appt = fakebin / "apptainer"
    fake_appt.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json, os, pathlib, sys
            args = sys.argv[1:]
            while args and args[0] == "-s":
                args = args[1:]
            if args and args[0] == "build":
                sys.stderr.write("INFO:    User not listed in /etc/subuid, trying root-mapped namespace\\n")
                sys.stderr.write("INFO:    Using fakeroot command combined with root-mapped user namespace\\n")
                dst_sif = pathlib.Path(args[-2])
                def_path = pathlib.Path(args[-1])
                def_txt = def_path.read_text(encoding="utf-8")
                files_block = def_txt.split("\\n%files\\n", 1)[1].split("\\n%", 1)[0]
                cwd = pathlib.Path.cwd()
                present = []
                for raw_ln in files_block.splitlines():
                    ln = raw_ln.strip()
                    if not ln:
                        continue
                    src_rel, dst_p = ln.split(None, 1)
                    if not (cwd / src_rel).exists():
                        sys.stderr.write(
                            f"FATAL:   unable to copy files from host to container fs: while copying [{{src_rel}}] "
                            f"to {{dst_p}}: exit status 1: /usr/bin/cp: cannot stat '{{src_rel}}': No such file or directory\\n"
                        )
                        sys.exit(1)
                    present.append(src_rel)
                pathlib.Path({str(staged_report)!r}).write_text(json.dumps(present), encoding="utf-8")
                dst_sif.parent.mkdir(parents=True, exist_ok=True)
                dst_sif.write_bytes(b"BUILT_SIF_WITH_ALL_COPY_SOURCES")
                sys.exit(0)
            if args and args[0] == "exec":
                if "--version" in args:
                    print({real_version!r})
                    sys.exit(0)
                if "python" in args and "-c" in args:
                    c_idx = args.index("-c")
                    code = args[c_idx + 1]
                    rest = args[c_idx + 2:]
                    import types
                    sys.modules["aimip"] = types.SimpleNamespace(__version__={real_version!r})
                    sys.argv = ["-c", *rest]
                    exec(compile(code, "<string>", "exec"), {{"__name__": "__main__"}})
                sys.exit(0)
            sys.exit(0)
            """
        ),
        encoding="utf-8",
    )
    fake_appt.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
    env["TMPDIR"] = str(safe_gate_root)
    env["AIMIP_MIN_TMP_KIB"] = "1024"
    cnt_pfx = safe_gate_root / "ctx_cnt_pfx"
    r_build = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--prefix",
            str(cnt_pfx),
            "--site",
            "local",
            "--runtime",
            "apptainer",
            "--run-root",
            str(runs_dir),
            "--build",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_build.returncode == 0, r_build.stderr + r_build.stdout
    staged_list = json.loads(staged_report.read_text(encoding="utf-8"))
    for expected_src in copy_sources:
        assert expected_src in staged_list, f"{expected_src} missing from staged %files: {staged_list}"


def test_f07_diagnose_apptainer_build_failure_no_false_userns_on_info_and_prints_last_fatal(
    safe_gate_root: pathlib.Path,
) -> None:
    """`diagnose_apptainer_build_failure` ignores `INFO:` userns/fakeroot lines on non-userns failures (printing the last `FATAL:` line), while still diagnosing genuine userns/fakeroot errors."""
    runs_dir = safe_gate_root / "f07_diag_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)

    fakebin = safe_gate_root / "f07_diag_fakebin"
    fakebin.mkdir()
    fake_appt = fakebin / "apptainer"
    fake_appt.write_text(
        textwrap.dedent(
            """\
            #!/bin/bash
            set -u
            if [ "${1:-}" = "build" ]; then
              if [ "${FAKE_BUILD_MODE:-}" = "copy_fatal" ]; then
                echo "INFO:    User not listed in /etc/subuid, trying root-mapped namespace" >&2
                echo "INFO:    Using fakeroot command combined with root-mapped user namespace" >&2
                echo "FATAL:   earlier non-final fatal line" >&2
                echo "FATAL:   unable to copy files from host to container fs: while copying [docs] to /opt/aimip/src/docs: exit status 1: /usr/bin/cp: cannot stat 'docs': No such file or directory" >&2
              elif [ "${FAKE_BUILD_MODE:-}" = "userns_fatal" ]; then
                echo "INFO:    Starting build..." >&2
                echo "FATAL:   could not use fakeroot: no mapping for current user in /etc/subuid and user namespaces are disabled" >&2
              fi
              exit 1
            fi
            exit 0
            """
        ),
        encoding="utf-8",
    )
    fake_appt.chmod(0o755)

    def _run_build(mode: str, sub: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
        env["TMPDIR"] = str(safe_gate_root)
        env["AIMIP_MIN_TMP_KIB"] = "1024"
        env["FAKE_BUILD_MODE"] = mode
        return subprocess.run(
            [
                "/bin/bash",
                str(INSTALL_CONTAINER_PATH),
                "--prefix",
                str(safe_gate_root / sub),
                "--site",
                "local",
                "--runtime",
                "apptainer",
                "--run-root",
                str(runs_dir),
                "--build",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # 1. Non-userns failure (with normal `INFO:` fakeroot/userns lines): no false userns hint, prints last `FATAL:` line.
    r_copy = _run_build("copy_fatal", "pfx_copy_fatal")
    assert r_copy.returncode == 2
    assert "unprivileged user namespaces" not in r_copy.stderr.lower()
    diag_lines = [ln for ln in r_copy.stderr.splitlines() if ln.startswith("install-container:")]
    assert diag_lines, r_copy.stderr
    assert "cannot stat 'docs'" in diag_lines[-1]
    assert "earlier non-final fatal line" not in diag_lines[-1]

    # 2. Genuine userns/fakeroot failure: emits the userns/fakeroot hint.
    r_userns = _run_build("userns_fatal", "pfx_userns_fatal")
    assert r_userns.returncode == 2
    assert "unprivileged user namespaces / fakeroot are disabled" in r_userns.stderr


def test_f10_unsquash_only_on_gpu_commands_and_mixed_arch_docs(
    safe_gate_root: pathlib.Path,
) -> None:
    """`UNSQUASH=1` passes `--unsquash` only on GPU commands (`exec-fme`, `run --local`, `ic ... --local`), with `APPTAINER_UNSQUASH=1|0` override."""
    pfx = safe_gate_root / "f10_pfx"
    runs_dir = safe_gate_root / "f10_runs"
    (pfx / "data").mkdir(parents=True)
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)

    fakebin = safe_gate_root / "f10_fakebin"
    fakebin.mkdir()
    rt_log = safe_gate_root / "f10_rt"
    fakert = fakebin / "fakert"
    fakert.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$@" > "$FAKE_RT_LOG.argv"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fakert.chmod(0o755)

    wrapper_unsq = _render_test_wrapper(pfx, fakebin, runs_dir, pfx / "bin" / "aimip", unsquash=True)
    wrapper_plain = _render_test_wrapper(pfx, fakebin, runs_dir, safe_gate_root / "aimip-plain", unsquash=False)

    r_f10 = runs_dir / "r_f10"
    r_f10.mkdir()
    os.chmod(r_f10, 0o755)
    (r_f10 / "plan.json").write_text("{}\n", encoding="utf-8")
    (r_f10 / "plan.json").chmod(0o644)
    (r_f10 / "job.sbatch").write_text(
        f'#!/bin/bash\n# aimip-generated v1\n\nset -euo pipefail\n"{pfx}/bin/aimip" exec-fme "{r_f10}"\n',
        encoding="utf-8",
    )
    (r_f10 / "job.sbatch").chmod(0o644)

    def _run_w(wbin: pathlib.Path, argv: list[str], extra_env: dict[str, str] | None = None) -> list[str]:
        argv_file = pathlib.Path(f"{rt_log}.argv")
        argv_file.unlink(missing_ok=True)
        env = dict(os.environ)
        env.pop("APPTAINER_UNSQUASH", None)
        env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
        env["FAKE_RT_LOG"] = str(rt_log)
        if extra_env:
            env.update(extra_env)
        res = subprocess.run([str(wbin), *argv], env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{argv}: {res.stderr}\n{res.stdout}"
        return argv_file.read_text(encoding="utf-8").splitlines()

    # 1. Lightweight / non-GPU commands skip `--unsquash` even when `UNSQUASH=1`.
    for cpu_cmd in (
        ["--version"],
        ["models"],
        ["doctor"],
        ["fetch", "-m", "ace2-era5"],
        ["run", "ace2-era5", "--start", "1979-01-01", "--steps", "8"],
        ["run", "ace2-era5", "--local", "--help"],
        ["ic", "list", "-m", "ace2-era5"],
        ["submit", str(r_f10)],
    ):
        logged_argv = _run_w(wrapper_unsq, cpu_cmd)
        assert "--unsquash" not in logged_argv, f"{cpu_cmd} unexpectedly passed --unsquash: {logged_argv}"

    # 2. GPU execution commands (`exec-fme`, `run --local`, `ic ... --local`) DO pass `--unsquash` when `UNSQUASH=1`.
    for gpu_cmd in (
        ["exec-fme", str(r_f10)],
        ["run", "ace2-era5", "--start", "1979-01-01", "--steps", "8", "--local"],
        ["ic", "spin", "-m", "ace2-era5", "--local"],
    ):
        logged_argv = _run_w(wrapper_unsq, gpu_cmd)
        assert logged_argv[:3] == ["-s", "exec", "--unsquash"], f"{gpu_cmd} missing --unsquash: {logged_argv}"

    # 3. `APPTAINER_UNSQUASH=0|1` overrides per call.
    assert "--unsquash" not in _run_w(wrapper_unsq, ["exec-fme", str(r_f10)], {"APPTAINER_UNSQUASH": "0"})
    assert _run_w(wrapper_plain, ["models"], {"APPTAINER_UNSQUASH": "1"})[:3] == ["-s", "exec", "--unsquash"]

    # 4. Docs warn about `/tmp` capacity (`20 GB` / `SLURM_TMPDIR`) and mixed-arch GH200 offline GPU workflow.
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    assert "20 GB" in inst_txt
    assert "SLURM_TMPDIR" in inst_txt
    assert "x86_64" in inst_txt and "aimip bundle" in inst_txt


def test_f11_install_native_reconfigure_clean_venv_and_existing_optional_venv_sync(
    safe_gate_root: pathlib.Path,
) -> None:
    """`install-native.sh --reconfigure` updates `site.json` + launcher offline; full rebuilds clear stale files and keep existing optional venvs in sync."""
    import importlib.util
    from aimip.site_config import load_site_config

    spec_tsn = importlib.util.spec_from_file_location(
        "_tsn_f11", str(REPO_ROOT / "tests" / "test_submit_and_native.py")
    )
    assert spec_tsn is not None and spec_tsn.loader is not None
    tsn = importlib.util.module_from_spec(spec_tsn)
    spec_tsn.loader.exec_module(tsn)

    real_version = (REPO_ROOT / "container" / "VERSION").read_text(encoding="utf-8").strip()
    stub_dir = safe_gate_root / "f11_stub"
    stub_dir.mkdir()
    stub_py = tsn._make_stub_native_python(stub_dir, real_version)
    fakebin = safe_gate_root / "f11_fakebin"
    fakebin.mkdir()
    fake_cxx = fakebin / "c++"
    fake_cxx.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_cxx.chmod(0o755)

    runs_dir = safe_gate_root / "f11_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    pfx = safe_gate_root / "f11_native_pfx"

    def _run_nat(target_pfx: pathlib.Path, args: list[str], env_ov: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
        env["TMPDIR"] = str(safe_gate_root)
        for k in (
            "FAKE_NATIVE_FAIL_MATCH",
            "FAKE_NATIVE_FME_VER",
            "FAKE_NATIVE_OVERLAY_VER",
            "FAKE_NATIVE_TORCH_VER",
            "FAKE_NATIVE_TORCH24_VER",
            "FAKE_NATIVE_AIMIP_VER",
            "FAKE_NATIVE_OMIT_HEALPIXPAD",
            "FAKE_NATIVE_OMIT_APEX_SHIM",
            "FAKE_NATIVE_GEOARCHES_FAIL",
            "FAKE_PYTEST_LOG",
            "FAKE_PYTEST_RC",
        ):
            env.pop(k, None)
        if env_ov:
            env.update(env_ov)
        return subprocess.run(
            ["/bin/bash", str(INSTALL_NATIVE_PATH), "--prefix", str(target_pfx), "--python", str(stub_py), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # 1. `--reconfigure` on a non-existent prefix fails immediately with an actionable message.
    r_bad_reconf = _run_nat(safe_gate_root / "f11_missing_pfx", ["--reconfigure", "--partition", "gpu2"])
    assert r_bad_reconf.returncode != 0
    assert "--reconfigure" in r_bad_reconf.stderr

    # 2. Initial full install with `--with-emu`.
    r_init = _run_nat(
        pfx,
        [
            "--site",
            "generic-slurm",
            "--partition",
            "gpu1",
            "--account",
            "proj1",
            "--run-root",
            str(runs_dir),
            "--with-emu",
        ],
    )
    assert r_init.returncode == 0, r_init.stderr + r_init.stdout

    stale_mod = pfx / "venv" / "lib" / "python3.12" / "site-packages" / "stale_removed_mod.py"
    stale_mod.write_text("STALE = 1\n", encoding="utf-8")
    emu_aimip_init = pfx / "venv-emu" / "lib" / "python3.12" / "site-packages" / "aimip" / "__init__.py"
    emu_aimip_init.write_text('__version__ = "0.0.0-stale"\n', encoding="utf-8")

    # 3. `--reconfigure` updates `site.json` + `bin/aimip` offline without running `pip` or touching `venv`.
    r_reconf = _run_nat(
        pfx,
        ["--reconfigure", "--partition", "gpu2", "--qos", "fast"],
        {"FAKE_NATIVE_FAIL_MATCH": "pip"},
    )
    assert r_reconf.returncode == 0, r_reconf.stderr + r_reconf.stdout
    cfg_reconf = load_site_config(str(pfx / "site.json"))
    assert cfg_reconf.partition == "gpu2"
    assert cfg_reconf.account == "proj1"
    assert cfg_reconf.qos == "fast"
    assert cfg_reconf.run_root == str(runs_dir)
    assert stale_mod.is_file()

    # 4. Full re-run WITHOUT `--with-emu` clears stale files from `venv` AND auto-rebuilds existing `venv-emu` so `aimip` never drifts.
    r_upgrade = _run_nat(
        pfx,
        ["--site", "generic-slurm", "--partition", "gpu3", "--account", "proj3", "--run-root", str(runs_dir)],
    )
    assert r_upgrade.returncode == 0, r_upgrade.stderr + r_upgrade.stdout
    assert "venv-emu" in r_upgrade.stderr
    assert not stale_mod.exists()
    assert real_version in emu_aimip_init.read_text(encoding="utf-8")
    assert "0.0.0-stale" not in emu_aimip_init.read_text(encoding="utf-8")

    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    assert "--reconfigure" in inst_txt


def test_f12_standardized_disk_and_download_sizes_across_installers_and_docs() -> None:
    """installers and `docs/installation.md` give consistent measured download (~175 GB / ~163 GiB) and disk (~250 GB / ~230 GiB) sizes."""
    cnt_txt = INSTALL_CONTAINER_PATH.read_text(encoding="utf-8")
    nat_txt = INSTALL_NATIVE_PATH.read_text(encoding="utf-8")
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")

    for txt in (cnt_txt, nat_txt, inst_txt):
        assert "215 GB" not in txt
        assert "260 GB" not in txt
        assert "160 GiB" not in txt
        assert "175 GB" in txt
        assert "250 GB" in txt

    assert "163 GiB" in inst_txt
    assert "230 GiB" in inst_txt
    assert "10 GB" in inst_txt
    assert "15–35 GB" in inst_txt


def test_f13_offline_download_hints_and_github_code_archive_part_resume(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """network/offline download failures include login-node/`aimip bundle`/`--no-fetch` guidance, and GitHub code archives resume via deterministic `.part` files."""
    import io
    import types
    import urllib.error
    import urllib.request
    import aimip.camulator as camulator_mod
    import aimip.setup_data as setup_data_mod

    for mir_var in ("AIMIP_HF_MIRROR", "AIMIP_ZENODO_MIRROR", "AIMIP_URL_MIRROR", "AIMIP_CAMULATOR_CODE"):
        monkeypatch.delenv(mir_var, raising=False)

    # 1. Offline / DNS failure hints on `download_hf_artifact`, `download_zenodo_artifact`, and `download_url_artifact`.
    def _offline_hf(**_kw: Any) -> str:
        raise OSError("Temporary failure in name resolution")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=_offline_hf))
    with pytest.raises(ConfigError) as exc_hf:
        setup_data_mod.download_hf_artifact(
            repo="allenai/ACE2-ERA5",
            path_in_repo="ace2_era5_ckpt.tar",
            revision="116ef6196452e7e5aa2b01340eb745de87451b13",
            dst_path=str(safe_gate_root / "f13_hf.tar"),
            hf_home=str(safe_gate_root / "f13_hf_home"),
        )
    assert "aimip fetch" in str(exc_hf.value)
    assert "--no-fetch" in str(exc_hf.value)

    def _offline_urlopen(req: Any, timeout: float = 120.0) -> Any:
        raise urllib.error.URLError("Temporary failure in name resolution")

    monkeypatch.setattr(urllib.request, "urlopen", _offline_urlopen)
    with pytest.raises(ConfigError) as exc_zen:
        setup_data_mod.download_zenodo_artifact(
            record="17065758",
            filename="test.nc",
            url="https://zenodo.org/records/17065758/files/test.nc?download=1",
            dst_path=str(safe_gate_root / "f13_zen.nc"),
        )
    assert "aimip fetch" in str(exc_zen.value)
    assert "--no-fetch" in str(exc_zen.value)

    with pytest.raises(ConfigError) as exc_url:
        setup_data_mod.download_url_artifact(
            url="https://github.com/example/repo/archive/abc.tar.gz",
            dst_path=str(safe_gate_root / "f13_url.tar.gz"),
        )
    assert "aimip fetch" in str(exc_url.value)
    assert "--no-fetch" in str(exc_url.value)

    # 2. Interrupted GitHub code archive download keeps deterministic `.part` and resumes via `Range: bytes=<offset>-`.
    full_payload = b"HEAD_PART_" * 8 + b"TAIL_PART_" * 8  # 160 bytes
    data_dir = safe_gate_root / "f13_data"
    data_dir.mkdir()

    seen_ranges: list[str | None] = []
    call_idx = [0]

    class _InterruptedResponse:
        status = 200

        def __init__(self) -> None:
            self._sent = False

        def read(self, _n: int = -1) -> bytes:
            if not self._sent:
                self._sent = True
                return full_payload[:80]
            raise OSError("Connection reset by peer")

        def __enter__(self) -> "_InterruptedResponse":
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class _Resume206Response(io.BytesIO):
        status = 206

        def __enter__(self) -> "_Resume206Response":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _resume_urlopen(req: urllib.request.Request, timeout: float = 120.0) -> Any:
        hdrs = {k.lower(): v for k, v in req.header_items()}
        seen_ranges.append(hdrs.get("range"))
        call_idx[0] += 1
        if call_idx[0] == 1:
            return _InterruptedResponse()
        return _Resume206Response(full_payload[80:])

    monkeypatch.setattr(urllib.request, "urlopen", _resume_urlopen)
    extracted_bytes: list[bytes] = []

    def _fake_extract_cam(archive_path: str, target_dir: str, **_kw: Any) -> dict[str, Any]:
        extracted_bytes.append(pathlib.Path(archive_path).read_bytes())
        os.makedirs(target_dir, exist_ok=True)
        return {"code_dir": target_dir, "tree_sha256": "f" * 64, "files": 1}

    monkeypatch.setattr(camulator_mod, "extract_and_verify_camulator_archive", _fake_extract_cam)

    # First attempt fails mid-stream and leaves `.part` of 80 bytes on disk.
    with pytest.raises(ConfigError):
        setup_data_mod.ensure_camulator_code(
            str(data_dir),
            archive_url="https://github.com/WillyChap/miles-credit/archive/test.tar.gz",
            expected_archive_size=len(full_payload),
        )
    part_files = list((data_dir / "code").glob("*.part"))
    assert len(part_files) == 1 and part_files[0].stat().st_size == 80

    # Second attempt sends `Range: bytes=80-`, completes 160-byte archive, extracts, and cleans up `.part` and `.tar.gz`.
    res_cam = setup_data_mod.ensure_camulator_code(
        str(data_dir),
        archive_url="https://github.com/WillyChap/miles-credit/archive/test.tar.gz",
        expected_archive_size=len(full_payload),
    )
    assert res_cam["downloaded"] is True
    assert seen_ranges == [None, "bytes=80-"]
    assert extracted_bytes == [full_payload]
    assert list((data_dir / "code").glob("*.part")) == []
    assert list((data_dir / "code").glob("*.tar.gz")) == []

    # 3. `ensure_arches_code` also resumes via `.part` and removes corrupt `.part` on `ValidationError`.
    arches_data = safe_gate_root / "f13_arches_data"
    (arches_data / "code").mkdir(parents=True)
    arches_part = arches_data / "code" / f".arches_{setup_data_mod.ARCHES_COMMIT[:12]}.tar.gz.part"
    arches_part.write_bytes(full_payload[:80])
    monkeypatch.setattr(setup_data_mod, "ARCHES_ARCHIVE_SIZE", len(full_payload))
    seen_arches_ranges: list[str | None] = []

    def _arches_206_urlopen(req: urllib.request.Request, timeout: float = 120.0) -> Any:
        hdrs = {k.lower(): v for k, v in req.header_items()}
        seen_arches_ranges.append(hdrs.get("range"))
        return _Resume206Response(full_payload[80:])

    monkeypatch.setattr(urllib.request, "urlopen", _arches_206_urlopen)

    def _reject_tampered_arches(_archive_p: str, _target_d: str) -> dict[str, Any]:
        raise ValidationError("SHA-256 mismatch")

    monkeypatch.setattr(setup_data_mod, "extract_and_verify_arches_archive", _reject_tampered_arches)
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        setup_data_mod.ensure_arches_code(
            str(arches_data),
            archive_url="https://github.com/grahamclyne/ArchesClimate-SSP/archive/test.tar.gz",
        )
    assert seen_arches_ranges == ["bytes=80-"]
    assert not arches_part.exists()


def test_f14_bundle_relative_paths_source_equals_direct_out_mount_and_chmod_go_w(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`aimip bundle` resolves relative `--out`/`--source` and `--source=`, binds `--out` directly (not `dirname(--out):rw`), strips `go-w`, and documents `rsync -a --chmod=go-w`."""
    from aimip.bundle import bundle_contents

    big_disk = safe_gate_root / "big_disk"
    pfx = big_disk / "aimip"
    runs_dir = big_disk / "runs"
    cwd_dir = big_disk / "work_cwd"
    src_sub = cwd_dir / "src_checkout"
    (pfx / "data").mkdir(parents=True)
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    src_sub.mkdir(parents=True)

    fakebin = safe_gate_root / "f14_fakebin"
    fakebin.mkdir()
    rt_log = safe_gate_root / "f14_rt"
    fakert = fakebin / "fakert"
    fakert.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$@" > "$FAKE_RT_LOG.argv"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fakert.chmod(0o755)
    wrapper_bin = _render_test_wrapper(pfx, fakebin, runs_dir, pfx / "bin" / "aimip")

    env = dict(os.environ)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
    env["FAKE_RT_LOG"] = str(rt_log)
    r_w = subprocess.run(
        [str(wrapper_bin), "bundle", "-m", "ace2-era5", "--out", "./rel-bundle", "--source=./src_checkout"],
        cwd=str(cwd_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_w.returncode == 0, r_w.stderr + r_w.stdout
    w_argv = pathlib.Path(f"{rt_log}.argv").read_text(encoding="utf-8").splitlines()
    expected_out_abs = os.path.realpath(str(cwd_dir)) + "/rel-bundle"
    expected_src_abs = os.path.realpath(str(src_sub))
    parent_abs = os.path.realpath(str(cwd_dir))
    assert expected_out_abs in w_argv
    assert f"--source={expected_src_abs}" in w_argv
    assert f"{expected_src_abs}:{expected_src_abs}:ro" in w_argv
    assert f"{expected_out_abs}:{expected_out_abs}:rw" in w_argv
    assert f"{parent_abs}:{parent_abs}:rw" not in w_argv

    # Direct `make_bundle` accepts relative `out` & `source`, strips `go-w` on staged files, and writes `rsync -a --chmod=go-w`.
    stage_root = safe_gate_root / "f14_stage"
    b_pfx, b_data, _b_src = _stage_fake_bundle_model_files(stage_root, ["ace2-era5"])
    first_rel = sorted(bundle_contents(["ace2-era5"], str(b_data))["files"])[0]
    os.chmod(b_data / first_rel, 0o664)
    monkeypatch.chdir(stage_root)
    manifest = make_bundle(
        ["ace2-era5"],
        "./rel_py_bundle",
        source="./bundle_src",
        prefix=str(b_pfx),
        data_dir=str(b_data),
        runtime="apptainer",
        progress=lambda _m: None,
    )
    out_bundle = stage_root / "rel_py_bundle"
    assert out_bundle.is_dir()
    assert manifest["models"] == ["ace2-era5"]
    for dp, dns, fns in os.walk(out_bundle):
        assert os.lstat(dp).st_mode & 0o022 == 0, f"bundle dir {dp} remained group/other-writable"
        for fn in fns:
            fp = os.path.join(dp, fn)
            assert os.lstat(fp).st_mode & 0o022 == 0, f"bundle file {fp} remained group/other-writable"
    bundle_md = (out_bundle / "BUNDLE.md").read_text(encoding="utf-8")
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    assert "rsync -a --chmod=go-w" in bundle_md
    assert "rsync -a --chmod=go-w" in inst_txt


def test_f15_readme_quickstart_includes_watch_and_summary_reports_prepared_or_active_state(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`README.md` includes `aimip watch my-first-year`; `summary` on unsubmitted or pending/running runs suggests `submit` or `watch`."""
    import re
    from aimip.services import summary as svc_summary
    import aimip.status as status_mod
    import aimip.validators as validators_mod

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    first_bash = re.search(r"```bash\n(.*?)```", readme_txt, flags=re.S)
    assert first_bash is not None
    blk = first_bash.group(1)
    assert "aimip submit my-first-year" in blk
    assert "aimip watch my-first-year" in blk
    assert "aimip summary my-first-year" in blk
    assert blk.index("aimip submit my-first-year") < blk.index("aimip watch my-first-year") < blk.index("aimip summary my-first-year")

    runs_dir = safe_gate_root / "f15_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    site_path = safe_gate_root / "f15_site.json"
    site_path.write_text(
        json.dumps(
            {
                "name": "generic-slurm",
                "scheduler": "slurm",
                "runtime": "native",
                "sbatch": {"partition": "gpu", "account": "proj"},
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_path))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(runs_dir))
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))
    monkeypatch.setattr(status_mod, "_query_sacct_with_raw", lambda _jid: (None, None))

    rdir = runs_dir / "my-first-year"
    rdir.mkdir()
    os.chmod(rdir, 0o755)
    (rdir / "aimip-manifest.json").write_text(
        json.dumps({"registry_entry": {"name": "ace2-era5"}, "mode": "slurm", "steps": 8, "members": 1}),
        encoding="utf-8",
    )
    (rdir / "aimip-manifest.json").chmod(0o644)
    (rdir / "job.sbatch").write_text("#!/bin/bash\n# aimip-generated v1\n", encoding="utf-8")
    (rdir / "job.sbatch").chmod(0o644)

    # 1. Prepared (unsubmitted) run -> suggests `aimip submit my-first-year`.
    with pytest.raises(ConfigError) as exc_prep:
        svc_summary("my-first-year", site_config_path=str(site_path))
    assert "prepared" in str(exc_prep.value).lower()
    assert "aimip submit my-first-year" in str(exc_prep.value)
    assert exc_prep.value.next_command == "aimip submit my-first-year"

    # 2. Submitted PENDING Slurm job -> mentions job ID + state and suggests `aimip watch my-first-year`.
    (rdir / "slurm.jobid").write_text("98765\n", encoding="utf-8")
    (rdir / "slurm.jobid").chmod(0o644)
    (rdir / "sacct.txt").write_text("98765|PENDING|00:00:12|0:0\n", encoding="utf-8")
    (rdir / "sacct.txt").chmod(0o644)
    with pytest.raises(ConfigError) as exc_pend:
        svc_summary("my-first-year", site_config_path=str(site_path))
    assert "98765" in str(exc_pend.value)
    assert "pending" in str(exc_pend.value).lower()
    assert "aimip watch my-first-year" in str(exc_pend.value)
    assert exc_pend.value.next_command == "aimip watch my-first-year"


def test_f16_ic_list_partial_registry_unfetched_missing_assets_archesweather_and_md15(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ic list` discovers unfetched models even with partial `registry.json` (`exit_code == 3`), fixes `archesweather*` message, and explains `md-1.5`."""
    from aimip.cli import main as cli_main
    from aimip.registry import build_default_registry_payload

    pg_dir = safe_gate_root / "f16_pg"
    data_dir = pg_dir / "data"
    data_dir.mkdir(parents=True)
    partial_reg = build_default_registry_payload(["ace2-era5"], root_placeholder=str(data_dir))
    (data_dir / "registry.json").write_text(json.dumps(partial_reg, indent=2) + "\n", encoding="utf-8")

    monkeypatch.delenv("AIMIP_REGISTRY", raising=False)
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(pg_dir))
    monkeypatch.setenv("AIMIP_DATA", str(data_dir))

    # 1. Known unfetched model (`hiro-acev2`) when `registry.json` only lists `ace2-era5` -> `MissingAssetsError` (`rc == 3`), NOT `Unknown model`.
    capsys.readouterr()
    rc_unfetched = cli_main(["ic", "list", "-m", "hiro-acev2"])
    cap_unf = capsys.readouterr()
    assert rc_unfetched == 3, cap_unf.err
    assert "unknown model" not in cap_unf.err.lower()
    assert "not downloaded yet" in cap_unf.err
    assert "aimip fetch -m hiro-acev2" in cap_unf.err

    # 2. `archesweather` and `archesweathergen` report their shipped 1978-09-30 Zenodo 22795233 state (NOT `ERA5 at --start`).
    for aw_model in ("archesweather", "archesweathergen"):
        capsys.readouterr()
        rc_aw = cli_main(["ic", "list", "-m", aw_model])
        err_aw = capsys.readouterr().err
        assert rc_aw == 2
        assert "1978-09-30" in err_aw
        assert "22795233" in err_aw
        assert "ERA5 at --start" not in err_aw

    # 3. `md-1.5` with no staged `.nc` files prints a clear `--ic` explanation instead of a bare empty header.
    capsys.readouterr()
    rc_md = cli_main(["ic", "list", "-m", "md-1.5"])
    out_md = capsys.readouterr().out
    assert rc_md == 0
    assert "--ic" in out_md

    # 4. `docs/troubleshooting.md` reflects the `not downloaded yet` message on `aimip ic list`.
    tr_txt = (REPO_ROOT / "docs" / "troubleshooting.md").read_text(encoding="utf-8")
    assert "`Unknown model '<model>'` from `aimip ic list`" not in tr_txt
    assert "not downloaded yet" in tr_txt


def test_f17_status_and_ls_render_prepared_display_state_before_submit(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`aimip status` and `aimip ls` render `prepared` (not `unknown`) before `aimip submit`."""
    from aimip.cli import main as cli_main
    import aimip.validators as validators_mod

    runs_dir = safe_gate_root / "f17_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    site_path = safe_gate_root / "f17_site.json"
    site_path.write_text(
        json.dumps(
            {
                "name": "generic-slurm",
                "scheduler": "slurm",
                "runtime": "native",
                "sbatch": {"partition": "gpu", "account": "proj"},
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_path))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(runs_dir))
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))

    rdir = runs_dir / "first"
    rdir.mkdir()
    os.chmod(rdir, 0o755)
    (rdir / "aimip-manifest.json").write_text(
        json.dumps({"registry_entry": {"name": "ace2-era5"}, "mode": "slurm", "steps": 8, "members": 1}),
        encoding="utf-8",
    )
    (rdir / "aimip-manifest.json").chmod(0o644)
    (rdir / "job.sbatch").write_text("#!/bin/bash\n# aimip-generated v1\n", encoding="utf-8")
    (rdir / "job.sbatch").chmod(0o644)

    capsys.readouterr()
    assert cli_main(["status", "first", "--site-config", str(site_path)]) == 0
    st_out = capsys.readouterr().out
    assert "State:         prepared" in st_out
    assert "State:         unknown" not in st_out

    assert cli_main(["ls", "--site-config", str(site_path)]) == 0
    ls_out = capsys.readouterr().out
    assert "prepared" in ls_out
    assert "unknown" not in ls_out


def test_f18_watch_prints_only_on_state_transitions_and_defaults_to_unbounded_timeout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`aimip watch` prints only on `(state, job_id)` transitions (no duplicate 5s spam) and does not time out after 3600s unless `--timeout` is given."""
    from aimip.cli import build_parser, main as cli_main

    parsed = build_parser().parse_args(["watch", "first"])
    assert parsed.timeout is None

    snapshots = iter(
        [
            {"state": "pending", "display_state": "pending", "slurm_job_id": "555", "run_name": "first", "out_dir": "/tmp/first", "model": "ace2-era5", "elapsed": "00:00:00"},
            {"state": "pending", "display_state": "pending", "slurm_job_id": "555", "run_name": "first", "out_dir": "/tmp/first", "model": "ace2-era5", "elapsed": "00:05:00"},
            {"state": "pending", "display_state": "pending", "slurm_job_id": "555", "run_name": "first", "out_dir": "/tmp/first", "model": "ace2-era5", "elapsed": "00:35:00"},
            {"state": "running", "display_state": "running", "slurm_job_id": "555", "run_name": "first", "out_dir": "/tmp/first", "model": "ace2-era5", "elapsed": "01:10:00"},
            {"state": "running", "display_state": "running", "slurm_job_id": "555", "run_name": "first", "out_dir": "/tmp/first", "model": "ace2-era5", "elapsed": "02:00:00"},
            {"state": "completed", "display_state": "completed", "slurm_job_id": "555", "run_name": "first", "out_dir": "/tmp/first", "model": "ace2-era5", "elapsed": "02:30:00"},
        ]
    )
    fake_now = [0.0]

    def _fake_monotonic() -> float:
        fake_now[0] += 1800.0  # advances > 3600s across polls without triggering default timeout!
        return fake_now[0]

    monkeypatch.setattr(core_svc, "status", lambda _r, **_kw: next(snapshots))
    monkeypatch.setattr(core_svc.time, "monotonic", _fake_monotonic)

    capsys.readouterr()
    rc = cli_main(["watch", "first", "--interval", "0.05"])
    out_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert rc == 0
    assert len(out_lines) == 3, out_lines
    assert out_lines[0].startswith("[1] first") and "state=pending" in out_lines[0]
    assert out_lines[1].startswith("[4] first") and "state=running" in out_lines[1]
    assert out_lines[2].startswith("[6] first") and "state=completed" in out_lines[2]


def test_f10b_apptainer_tmpdir_never_defaults_to_shared_fs_honors_preset_and_warns_on_lustre(
    safe_gate_root: pathlib.Path,
) -> None:
    """wrapper & installer never default APPTAINER_TMPDIR to Lustre/GPFS, honor pre-set APPTAINER_TMPDIR, warn when on a shared FS, and state node-local disk in docs."""
    lustre_dir = safe_gate_root / "lustre_work"
    lustre_dir.mkdir(mode=0o700)
    local_nvme = safe_gate_root / "local_nvme"
    local_nvme.mkdir(mode=0o700)
    runs_dir = safe_gate_root / "f10b_runs"
    runs_dir.mkdir(mode=0o700)
    fakebin = safe_gate_root / "f10b_fakebin"
    fakebin.mkdir()
    seen_w_tmp = safe_gate_root / "f10b_w_tmp.txt"
    seen_build_tmp = safe_gate_root / "f10b_build_tmp.txt"

    fake_df = fakebin / "df"
    fake_df.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, sys
            args = [a for a in sys.argv[1:] if not a.startswith("-")]
            tgt = os.path.realpath(args[-1]) if args else "/"
            lustre_real = os.path.realpath({str(lustre_dir)!r})
            fstype = "lustre" if (tgt == lustre_real or tgt.startswith(lustre_real + "/")) else "tmpfs"
            print("Filesystem Type 1024-blocks Used Available Capacity Mounted on")
            print(f"dev {{fstype}} 50000000 100 49999900 1% /mnt")
            """
        ),
        encoding="utf-8",
    )
    fake_df.chmod(0o755)

    fakert = fakebin / "fakert"
    fakert.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, pathlib
            pathlib.Path({str(seen_w_tmp)!r}).write_text(
                os.environ.get("APPTAINER_TMPDIR", "") + "|" + os.environ.get("SINGULARITY_TMPDIR", ""),
                encoding="utf-8",
            )
            print("FAKERT_OK")
            """
        ),
        encoding="utf-8",
    )
    fakert.chmod(0o755)

    fake_apptainer = fakebin / "apptainer"
    fake_apptainer.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, pathlib, sys, types
            args = sys.argv[1:]
            while args and args[0] == "-s":
                args = args[1:]
            if args and args[0] == "build":
                pathlib.Path({str(seen_build_tmp)!r}).write_text(
                    os.environ.get("APPTAINER_TMPDIR", ""), encoding="utf-8"
                )
                dst = pathlib.Path(args[-2])
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"F10B_SIF_PAYLOAD")
                sys.exit(0)
            if args and args[0] == "exec":
                if "--version" in args:
                    print({__version__!r})
                    sys.exit(0)
                if "python" in args:
                    py_args = args[args.index("python") + 1:]
                    c_idx = py_args.index("-c")
                    sys.modules["aimip"] = types.SimpleNamespace(__version__={__version__!r})
                    sys.argv = ["-c", *py_args[c_idx + 2:]]
                    exec(compile(py_args[c_idx + 1], "<string>", "exec"), {{"__name__": "__main__"}})
                sys.exit(0)
            sys.exit(0)
            """
        ),
        encoding="utf-8",
    )
    fake_apptainer.chmod(0o755)

    wrapper_bin = _render_test_wrapper(
        safe_gate_root / "f10b_wpfx",
        fakebin,
        runs_dir,
        safe_gate_root / "f10b_wpfx" / "bin" / "aimip",
    )

    def _clean_env(ov: dict[str, str]) -> dict[str, str]:
        env = dict(os.environ)
        env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
        for k in ("APPTAINER_TMPDIR", "SINGULARITY_TMPDIR", "SLURM_TMPDIR", "TMPDIR", "APPTAINER_UNSQUASH", "AIMIP_MIN_TMP_KIB"):
            env.pop(k, None)
        env.update(ov)
        return env

    # 1. Wrapper: when APPTAINER_TMPDIR is unset and TMPDIR is on Lustre, skips Lustre and defaults to node-local /tmp.
    r_wa = subprocess.run(
        [str(wrapper_bin), "models"],
        env=_clean_env({"TMPDIR": str(lustre_dir)}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_wa.returncode == 0, r_wa.stderr
    assert seen_w_tmp.read_text(encoding="utf-8") == "/tmp|/tmp"
    assert "shared filesystem" not in r_wa.stderr.lower()

    # 2. Wrapper: when APPTAINER_TMPDIR is explicitly on Lustre, warns immediately naming Lustre and APPTAINER_TMPDIR=/tmp.
    r_wb = subprocess.run(
        [str(wrapper_bin), "doctor"],
        env=_clean_env({"APPTAINER_TMPDIR": str(lustre_dir)}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_wb.returncode == 0, r_wb.stderr
    assert "shared filesystem" in r_wb.stderr.lower()
    assert "lustre" in r_wb.stderr.lower()
    assert "APPTAINER_TMPDIR=/tmp" in r_wb.stderr

    def _run_cnt(prefix: pathlib.Path, env_ov: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "/bin/bash",
                str(INSTALL_CONTAINER_PATH),
                "--prefix",
                str(prefix),
                "--run-root",
                str(runs_dir),
                "--runtime",
                "apptainer",
                "--site",
                "local",
                "--build",
            ],
            env=_clean_env(env_ov),
            capture_output=True,
            text=True,
            check=False,
        )

    # 3. Installer: honors pre-set local APPTAINER_TMPDIR even when TMPDIR points to Lustre.
    r_ic = _run_cnt(
        safe_gate_root / "f10b_cnt_local",
        {"APPTAINER_TMPDIR": str(local_nvme), "TMPDIR": str(lustre_dir)},
    )
    assert r_ic.returncode == 0, r_ic.stderr + r_ic.stdout
    assert seen_build_tmp.read_text(encoding="utf-8").startswith(str(local_nvme) + "/")
    assert "shared filesystem" not in r_ic.stderr.lower()

    # 4. Installer: skips Lustre TMPDIR when APPTAINER_TMPDIR is unset, and warns when APPTAINER_TMPDIR is on Lustre.
    r_id1 = _run_cnt(safe_gate_root / "f10b_cnt_skip_lustre", {"TMPDIR": str(lustre_dir)})
    assert r_id1.returncode == 0, r_id1.stderr + r_id1.stdout
    assert seen_build_tmp.read_text(encoding="utf-8").startswith("/tmp/")
    assert "shared filesystem" not in r_id1.stderr.lower()

    r_id2 = _run_cnt(safe_gate_root / "f10b_cnt_warn_lustre", {"APPTAINER_TMPDIR": str(lustre_dir), "TMPDIR": "/tmp"})
    assert r_id2.returncode == 0, r_id2.stderr + r_id2.stdout
    assert "shared filesystem" in r_id2.stderr.lower()
    assert "lustre" in r_id2.stderr.lower()

    # 4b. When every automatic local candidate is < 20 GiB (default threshold) and APPTAINER_TMPDIR is unset,
    #     install-container.sh fails BEFORE calling `apptainer build`, naming required 20.0 GiB and available space,
    #     while explicit APPTAINER_TMPDIR=<dir> still succeeds.
    fake_df.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, sys
            args = [a for a in sys.argv[1:] if not a.startswith("-")]
            tgt = os.path.realpath(args[-1]) if args else "/"
            lustre_real = os.path.realpath({str(lustre_dir)!r})
            fstype = "lustre" if (tgt == lustre_real or tgt.startswith(lustre_real + "/")) else "tmpfs"
            if "-T" in sys.argv[1:]:
                print("Filesystem Type 1024-blocks Used Available Capacity Mounted on")
                print(f"dev {{fstype}} 10485760 5242880 5242880 50% /mnt")
            else:
                print("Filesystem 1024-blocks Used Available Capacity Mounted on")
                print("dev 10485760 5242880 5242880 50% /mnt")
            """
        ),
        encoding="utf-8",
    )
    seen_build_tmp.unlink(missing_ok=True)
    r_too_small = _run_cnt(safe_gate_root / "f10b_cnt_small", {"TMPDIR": str(lustre_dir)})
    assert r_too_small.returncode == 2
    assert not seen_build_tmp.exists()
    assert "20.0 GiB" in r_too_small.stderr and "5.0 GiB" in r_too_small.stderr
    r_explicit_small = _run_cnt(
        safe_gate_root / "f10b_cnt_explicit_small",
        {"APPTAINER_TMPDIR": str(local_nvme)},
    )
    assert r_explicit_small.returncode == 0, r_explicit_small.stderr + r_explicit_small.stdout

    # 5. Docs plainly require node-local disk (never Lustre/GPFS) and remove "fast /scratch".
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    tr_txt = (REPO_ROOT / "docs" / "troubleshooting.md").read_text(encoding="utf-8")
    assert "Lustre" in inst_txt and "GPFS" in inst_txt
    assert "fast `/scratch`" not in inst_txt and "fast scratch" not in inst_txt
    assert "Lustre" in tr_txt


def test_f19_user_guide_lora_scopes_to_uncoupled_ace_and_coupled_samudrace_rejected(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`docs/user-guide.md` restricts `--lora` to the 8 uncoupled ACE models (not SamudrACE), matching `plan` and `ic spin`."""
    from aimip.ic import prepare_spin
    from aimip.registry import PACKAGE_DEFAULT_REGISTRY_PATH, load_registry
    import aimip.validators as validators_mod

    ug_txt = (REPO_ROOT / "docs" / "user-guide.md").read_text(encoding="utf-8")
    assert "(the ACE and SamudrACE models only)" not in ug_txt
    assert "uncoupled ACE" in ug_txt
    assert "SamudrACE" in ug_txt

    runs_dir = safe_gate_root / "f19_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    pg_dir = safe_gate_root / "f19_pg"
    data_dir = pg_dir / "data"
    data_dir.mkdir(parents=True)
    site_path = safe_gate_root / "f19_site.json"
    site_path.write_text(
        json.dumps(
            {
                "name": "local",
                "scheduler": "none",
                "runtime": "native",
                "sbatch": {},
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))

    dummy_lora = runs_dir / "my_lora.tar"
    dummy_lora.write_bytes(b"dummy")
    dummy_lora.chmod(0o644)

    with pytest.raises(ConfigError, match="not supported for coupled model"):
        core_svc.plan(
            RunSpec(model="samudrace-cm4", start="0311-01-01", steps=4, lora=str(dummy_lora), mode="local"),
            site_config_path=str(site_path),
            playground_dir=str(pg_dir),
            data_dir=str(data_dir),
        )

    reg = load_registry(PACKAGE_DEFAULT_REGISTRY_PATH, data_dir=str(data_dir))
    with pytest.raises(ConfigError, match="not supported for coupled model"):
        prepare_spin(
            model=reg["samudrace-cm4"],
            from_times=["0311-01-01T00:00:00"],
            to_time="0311-01-02T00:00:00",
            spin_dir=str(runs_dir / "spin_cm4"),
            lora_path=str(dummy_lora),
            playground_dir=str(pg_dir),
            data_dir=str(data_dir),
            auto_fetch=False,
        )


def test_f20_md15_reverse_ddpm_steps_is_15_across_catalog_registries_and_plan_card(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`md-1.5` reports `15 reverse DDPM steps/month` (never `250`) in `emu_catalog`, packaged registries, and `plan` cards."""
    from aimip.emu_catalog import registry_entries
    from aimip.registry import build_default_registry_payload
    import aimip.validators as validators_mod

    cat_md = next(e for e in registry_entries("${DATA}") if e["name"] == "md-1.5")
    assert "15 reverse DDPM steps/month" in cat_md["notes"]
    assert "250 reverse DDPM" not in cat_md["notes"]

    for reg_name in ("registry.default.json", "registry.example.json"):
        reg_doc = json.loads((REPO_ROOT / "src" / "aimip" / reg_name).read_text(encoding="utf-8"))
        md_doc = next(m for m in reg_doc["models"] if m["name"] == "md-1.5")
        assert "15 reverse DDPM steps/month" in md_doc["notes"]
        assert "250 reverse DDPM" not in md_doc["notes"]

    assert (
        json.loads((REPO_ROOT / "src" / "aimip" / "registry.default.json").read_text(encoding="utf-8"))
        == build_default_registry_payload()
    )

    runs_dir = safe_gate_root / "f20_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    pg_dir = safe_gate_root / "f20_pg"
    data_dir = pg_dir / "data"
    data_dir.mkdir(parents=True)
    site_path = safe_gate_root / "f20_site.json"
    site_path.write_text(
        json.dumps(
            {
                "name": "local",
                "scheduler": "none",
                "runtime": "native",
                "sbatch": {},
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))

    for members in (1, 3):
        resolved = core_svc.plan(
            RunSpec(model="md-1.5", start="2015-01-01", steps=2, members=members, mode="local"),
            site_config_path=str(site_path),
            playground_dir=str(pg_dir),
            data_dir=str(data_dir),
        )
        assert "15 reverse DDPM steps/month" in resolved.ensemble_note
        assert "250 reverse DDPM" not in resolved.ensemble_note


def test_f21_unquoted_iso_datetimes_in_experiment_yaml_parse_and_plan_cleanly(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """unquoted YAML ISO datetimes (`start:` / `end:`, including pre-1000 years and `Z`) format with `T` and 4-digit years instead of crashing `validate_iso_timestamp`."""
    from aimip.services import load_experiment_yaml, merge_config_and_cli
    import aimip.validators as validators_mod

    runs_dir = safe_gate_root / "f21_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    pg_dir = safe_gate_root / "f21_pg"
    data_dir = pg_dir / "data"
    data_dir.mkdir(parents=True)
    site_path = safe_gate_root / "f21_site.json"
    site_path.write_text(
        json.dumps(
            {
                "name": "local",
                "scheduler": "none",
                "runtime": "native",
                "sbatch": {},
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))

    # 1. Pre-1000 unquoted datetimes (`0425-01-03T12:00:00` .. `0425-12-29T12:00:00`) preserve 4-digit years and `T`.
    e3sm_yaml = safe_gate_root / "e3sm_unquoted.yaml"
    e3sm_yaml.write_text(
        "model: samudrace-e3smv3\nstart: 0425-01-03T12:00:00\nend: 0425-12-29T12:00:00\nmembers: 3\nmode: local\n",
        encoding="utf-8",
    )
    loaded_e3sm = load_experiment_yaml(str(e3sm_yaml))
    assert loaded_e3sm["start"] == "0425-01-03T12:00:00"
    assert loaded_e3sm["end"] == "0425-12-29T12:00:00"
    spec_e3sm = merge_config_and_cli(str(e3sm_yaml), {})
    plan_e3sm = core_svc.plan(
        spec_e3sm,
        site_config_path=str(site_path),
        playground_dir=str(pg_dir),
        data_dir=str(data_dir),
    )
    assert plan_e3sm.start_time == "0425-01-03T12:00:00"
    assert plan_e3sm.steps == 72

    # 2. UTC `Z` suffix and plain date without spurious `cli_overrides` when CLI repeats same `--start`.
    era5_yaml = safe_gate_root / "era5_unquoted.yaml"
    era5_yaml.write_text(
        "model: ace2-era5\nstart: 1979-01-01T00:00:00Z\nend: 1979-01-03T00:00:00\nmode: local\n",
        encoding="utf-8",
    )
    spec_era5 = merge_config_and_cli(str(era5_yaml), {"start": "1979-01-01T00:00:00"})
    assert spec_era5.cli_overrides == ()
    plan_era5 = core_svc.plan(
        spec_era5,
        site_config_path=str(site_path),
        playground_dir=str(pg_dir),
        data_dir=str(data_dir),
    )
    assert plan_era5.steps == 8

    # 3. Non-UTC timezone offset is rejected cleanly with `ValidationError`.
    bad_tz_yaml = safe_gate_root / "bad_tz.yaml"
    bad_tz_yaml.write_text("model: ace2-era5\nstart: 1979-01-01T00:00:00+02:00\nsteps: 4\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="timezone"):
        load_experiment_yaml(str(bad_tz_yaml))


def test_f22_pyproject_dependencies_and_multi_venv_installer_guidance() -> None:
    """`pyproject.toml` includes `huggingface_hub` and explains `install-container.sh`/`install-native.sh` multi-venv isolation, matched in `docs/installation.md`."""
    import tomllib

    pyproj_path = REPO_ROOT / "pyproject.toml"
    pyproj_txt = pyproj_path.read_text(encoding="utf-8")
    pyproj = tomllib.loads(pyproj_txt)
    deps = pyproj["project"]["dependencies"]
    assert any(d.startswith("huggingface_hub") for d in deps), deps
    assert "install-container.sh" in pyproj_txt
    assert "install-native.sh" in pyproj_txt

    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    assert "pip install" in inst_txt


def test_f23_f24_remove_noop_submit_in_docs_and_align_installer_next_banners() -> None:
    """remove residual no-op `--submit` from docs/installers and sync `Next:` banners with `docs/installation.md` §§6–8."""
    sp_txt = (REPO_ROOT / "docs" / "slurm-and-paths.md").read_text(encoding="utf-8")
    tst_txt = (REPO_ROOT / "docs" / "testing.md").read_text(encoding="utf-8")
    ug_txt = (REPO_ROOT / "docs" / "user-guide.md").read_text(encoding="utf-8")
    cnt_txt = INSTALL_CONTAINER_PATH.read_text(encoding="utf-8")
    nat_txt = INSTALL_NATIVE_PATH.read_text(encoding="utf-8")

    assert "--submit" not in sp_txt
    assert "--submit" not in tst_txt
    assert "--out /big/disk/aimip-runs/spin --submit" not in ug_txt

    for inst_script in (cnt_txt, nat_txt):
        assert "--submit" not in inst_script
        assert "--steps 1460" not in inst_script
        assert "aimip doctor" in inst_script
        assert "aimip run ace2-era5 --start 1979-01-01 --steps 8 --name first" in inst_script
        assert "aimip submit first" in inst_script
        assert "aimip watch first" in inst_script
        assert "aimip summary first" in inst_script


def test_fable_p2_6_cuda_driver_check_at_gpu_job_start(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU job startup checks host NVIDIA driver CUDA version and stops with one clear sentence when older than PyTorch's CUDA runtime."""
    import yaml
    import aimip.runner as runner_mod
    import aimip.validators as validators_mod

    fakebin = safe_gate_root / "p26_fakebin"
    fakebin.mkdir()
    fake_smi = fakebin / "nvidia-smi"
    fake_smi.write_text(
        "#!/bin/sh\n"
        "echo '+-----------------------------------------------------------------------------------------+'\n"
        "echo '| NVIDIA-SMI 550.54.15              Driver Version: 550.54.15      CUDA Version: 12.4     |'\n"
        "echo '+-----------------------------------------------------------------------------------------+'\n",
        encoding="utf-8",
    )
    fake_smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fakebin}:{os.environ.get('PATH', '')}")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    with pytest.raises(ConfigError) as exc_old:
        runner_mod.check_host_cuda_driver_for_torch("13.0", model_name="ace2-era5")
    msg = str(exc_old.value)
    assert "CUDA 12.4" in msg
    assert "CUDA 13.0+" in msg
    assert "AIMIP_TORCH_INDEX" in msg

    # Matching or older PyTorch CUDA build (e.g. cu124 via AIMIP_TORCH_INDEX or cu121) passes cleanly.
    runner_mod.check_host_cuda_driver_for_torch("12.4", model_name="ace2-era5")
    runner_mod.check_host_cuda_driver_for_torch("12.1", model_name="camulator")

    # End-to-end `exec_fme` records `rc == 1` and the driver mismatch message in `aimip-manifest.json`.
    runs_dir = safe_gate_root / "p26_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))

    rdir = runs_dir / "r_drv"
    rdir.mkdir(mode=0o755)
    os.chmod(rdir, 0o755)
    ckpt = runs_dir / "ckpt.tar"
    ckpt.write_bytes(b"CKPT_P26")
    ic_f = runs_dir / "ic.nc"
    ic_f.write_bytes(b"IC_P26")
    (rdir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "checkpoint_path": str(ckpt),
                "experiment_dir": str(rdir),
                "initial_condition": {"path": str(ic_f)},
            }
        ),
        encoding="utf-8",
    )
    (rdir / "aimip-manifest.json").write_text(
        json.dumps(
            {
                "registry_entry": {
                    "name": "ace2-era5",
                    "family": "fme",
                    "fme_module": "fme.ace.inference",
                    "fme_version": "2026.5.1",
                },
                "checkpoint_path": str(ckpt),
                "checkpoint_sha256": hashlib.sha256(b"CKPT_P26").hexdigest(),
                "ic_path": str(ic_f),
                "ic_sha256": hashlib.sha256(b"IC_P26").hexdigest(),
                "seed": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner_mod, "_default_torch_cuda_version", lambda: "13.0")
    with pytest.raises(ConfigError, match="CUDA 12.4"):
        runner_mod.exec_fme(str(rdir))
    updated_manifest = json.loads((rdir / "aimip-manifest.json").read_text(encoding="utf-8"))
    assert updated_manifest["rc"] == 1
    assert "CUDA 12.4" in updated_manifest["error"]


def test_fable_p2_7_installation_cpu_job_setup_qualified_with_internet_and_dt_node() -> None:
    """`docs/installation.md` qualifies `aimip setup` in a CPU job with compute-node internet vs login/data-transfer node."""
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    assert "if your compute nodes have internet" in inst_txt
    assert "data-transfer" in inst_txt


def test_fable_p2_9_standalone_exec_fme_pbs_lsf_recipe_and_active_status_watch(
    playground_env: dict[str, Any],
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """standalone `aimip exec-fme <run_dir>` (PBS/LSF recipe without `aimip submit`) executes cleanly and reports `running` -> `completed` in `status`/`watch`."""
    from aimip.cli import main as cli_main
    import aimip.validators as validators_mod

    runs_dir = safe_gate_root / "p29_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(runs_dir))
    monkeypatch.setattr(validators_mod, "ALLOWED_RUN_ROOTS", (f"{runs_dir}/", f"{os.path.realpath(str(runs_dir))}/"))
    local_site = safe_gate_root / "p29_local_site.json"
    local_site.write_text(
        json.dumps(
            {
                "name": "local",
                "scheduler": "none",
                "runtime": "native",
                "sbatch": {},
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(local_site))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    assert (
        cli_main(
            [
                "run",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "8",
                "--name",
                "pbs-t417",
                "--site-config",
                str(local_site),
            ]
        )
        == 0
    )
    capsys.readouterr()
    out_dir = runs_dir / "pbs-t417"
    sbatch_txt = (out_dir / "job.sbatch").read_text(encoding="utf-8")
    assert f'exec-fme "{out_dir}"' in sbatch_txt
    assert not (out_dir / "slurm.jobid").exists()
    assert not (out_dir / "submit-intent.json").exists()

    mid_run_status_file = safe_gate_root / "p29_mid_status.json"
    fake_pkg = safe_gate_root / "p29_fake_site"
    (fake_pkg / "fme" / "ace" / "inference").mkdir(parents=True)
    (fake_pkg / "fme" / "__init__.py").write_text('__version__ = "2026.5.1"\n', encoding="utf-8")
    (fake_pkg / "fme" / "core.py").write_text("def set_seed(seed: int) -> None:\n    pass\n", encoding="utf-8")
    (fake_pkg / "fme" / "ace" / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "fme" / "ace" / "inference" / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "fme" / "ace" / "inference" / "__main__.py").write_text(
        textwrap.dedent(
            f"""\
            import json, pathlib
            from aimip.services import status as svc_status
            st = svc_status("pbs-t417", site_config_path={str(local_site)!r})
            pathlib.Path({str(mid_run_status_file)!r}).write_text(
                json.dumps({{"state": st["state"], "display_state": st["display_state"], "awaiting_submit": st["awaiting_submit"]}}),
                encoding="utf-8",
            )
            """
        ),
        encoding="utf-8",
    )
    for mod_k in [k for k in list(sys.modules) if k == "fme" or k.startswith("fme.")]:
        monkeypatch.delitem(sys.modules, mod_k, raising=False)
    monkeypatch.syspath_prepend(str(fake_pkg))

    assert cli_main(["exec-fme", str(out_dir)]) == 0
    capsys.readouterr()

    # During standalone PBS/LSF `exec-fme` (with `started_utc` set and no `slurm.jobid`/`local.pid`), status is `running` (NOT `prepared`/`unknown`)!
    mid_st = json.loads(mid_run_status_file.read_text(encoding="utf-8"))
    assert mid_st == {"state": "running", "display_state": "running", "awaiting_submit": False}

    post_st = core_svc.status("pbs-t417", site_config_path=str(local_site))
    assert post_st["state"] == "completed"
    assert post_st["display_state"] == "completed"

    # Container wrapper also accepts standalone `exec-fme <out_dir>` without `submit`.
    fakebin = safe_gate_root / "p29_wbin"
    wrapper = _render_test_wrapper(safe_gate_root / "p29_wpfx", fakebin, runs_dir, safe_gate_root / "p29_wpfx" / "bin" / "aimip")
    w_env = dict(os.environ)
    w_env["PATH"] = f"{fakebin}:{w_env.get('PATH', '')}"
    r_w = subprocess.run([str(wrapper), "exec-fme", str(out_dir)], env=w_env, capture_output=True, text=True, check=False)
    assert r_w.returncode == 0, r_w.stderr


def test_fable_p3_11_unified_container_build_time_estimate() -> None:
    """container build-time estimate uses a single consistent figure (`20–40 minutes` / `20-40 minutes`)."""
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    cnt_txt = INSTALL_CONTAINER_PATH.read_text(encoding="utf-8")
    assert "30–40 minutes" not in inst_txt
    assert "10–45 minutes" not in inst_txt
    assert "20–40 minutes" in inst_txt
    assert "20-40 minutes" in cnt_txt


def test_f25_walltime_tables_cover_all_five_newer_models() -> None:
    """wall-time and timing tables in `docs/slurm-and-paths.md` and `docs/user-guide.md` list Samudra-OM4, MD-1.5, CAMulator, cBottle-3d, and Spherical DYffusion."""
    sp_txt = (REPO_ROOT / "docs" / "slurm-and-paths.md").read_text(encoding="utf-8")
    wall_section = sp_txt.split("## Wall time", 1)[1].split("## Paths", 1)[0]
    ug_txt = (REPO_ROOT / "docs" / "user-guide.md").read_text(encoding="utf-8")
    timing_section = ug_txt.split("### How long it takes", 1)[1].split("### Continuing a run", 1)[0]

    for model_label in ("Samudra-OM4", "MD-1.5", "CAMulator", "cBottle-3d", "Spherical DYffusion"):
        assert model_label in wall_section, f"{model_label} missing from slurm-and-paths.md Wall time table"
        assert model_label in timing_section, f"{model_label} missing from user-guide.md timing table"


def test_fable_p3_17_readme_lists_osn_among_download_sources() -> None:
    """`README.md` includes OSN alongside Hugging Face, Zenodo, GitHub, and ARCO-ERA5."""
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "OSN" in readme_txt


def test_fable_p3_18_installers_support_repeatable_ro_bind_option(
    safe_gate_root: pathlib.Path,
) -> None:
    """`install-container.sh` and `install-native.sh` accept repeatable `--ro-bind DIR`, populate `site.json` & `EXTRA_RO`, and `docs/slurm-and-paths.md` documents it."""
    runs_dir = safe_gate_root / "p318_runs"
    runs_dir.mkdir(mode=0o700)
    os.chmod(runs_dir, 0o700)
    fakebin = safe_gate_root / "p318_fakebin"
    fakebin.mkdir()
    fake_apptainer = fakebin / "apptainer"
    fake_apptainer.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import pathlib, sys, types
            args = sys.argv[1:]
            while args and args[0] == "-s":
                args = args[1:]
            if args and args[0] == "build":
                dst = pathlib.Path(args[-2])
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"P318_SIF")
                sys.exit(0)
            if args and args[0] == "exec":
                if "--version" in args:
                    print({__version__!r})
                    sys.exit(0)
                if "python" in args:
                    py_args = args[args.index("python") + 1:]
                    c_idx = py_args.index("-c")
                    sys.modules["aimip"] = types.SimpleNamespace(__version__={__version__!r})
                    sys.argv = ["-c", *py_args[c_idx + 2:]]
                    exec(compile(py_args[c_idx + 1], "<string>", "exec"), {{"__name__": "__main__"}})
            sys.exit(0)
            """
        ),
        encoding="utf-8",
    )
    fake_apptainer.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
    env["TMPDIR"] = str(safe_gate_root)
    env["AIMIP_MIN_TMP_KIB"] = "1024"

    cnt_pfx = safe_gate_root / "p318_cnt"
    r_cnt = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--prefix",
            str(cnt_pfx),
            "--run-root",
            str(runs_dir),
            "--runtime",
            "apptainer",
            "--site",
            "local",
            "--build",
            "--ro-bind",
            "/data/shared_a/",
            "--ro-bind=/data/shared_b",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cnt.returncode == 0, r_cnt.stderr + r_cnt.stdout
    cnt_site = json.loads((cnt_pfx / "site.json").read_text(encoding="utf-8"))
    assert cnt_site["extra_ro_binds"] == ["/data/shared_a", "/data/shared_b"]
    assert 'EXTRA_RO="/data/shared_a /data/shared_b"' in (cnt_pfx / "bin" / "aimip").read_text(encoding="utf-8")

    nat_pfx = safe_gate_root / "p318_nat"
    r_nat = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(nat_pfx),
            "--python",
            sys.executable,
            "--run-root",
            str(runs_dir),
            "--site",
            "local",
            "--dry-run",
            "--ro-bind",
            "/data/shared_a",
            "--ro-bind",
            "/data/shared_b",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_nat.returncode == 0, r_nat.stderr + r_nat.stdout
    nat_site = json.loads((nat_pfx / "site.json").read_text(encoding="utf-8"))
    assert nat_site["extra_ro_binds"] == ["/data/shared_a", "/data/shared_b"]

    r_bad = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--prefix",
            str(safe_gate_root / "p318_bad"),
            "--python",
            sys.executable,
            "--run-root",
            str(runs_dir),
            "--site",
            "local",
            "--dry-run",
            "--ro-bind",
            "relative/dir",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_bad.returncode == 2

    sp_txt = (REPO_ROOT / "docs" / "slurm-and-paths.md").read_text(encoding="utf-8")
    assert "--ro-bind" in sp_txt


def test_fable_p3_19_installation_notes_pinned_runtime_path_on_compute_nodes() -> None:
    """`docs/installation.md` §5a notes that container mode pins the runtime path at install time so compute nodes need it at the same path."""
    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    sec_5a = inst_txt.split("### 5a.", 1)[1].split("### 5b.", 1)[0]
    assert "compute nodes" in sec_5a
    assert "same path" in sec_5a


def test_f26_completion_covers_output_qos_constraint_generator_geoarches_zsh_json_and_subcommands() -> None:
    """`render_completion` includes `--output`/`--qos`/`--constraint`/`--hint`, `generator`, `geoarches`, zsh `completion --json`, and `ic`/`lora`/`site` subcommand flags."""
    from aimip.completion import PLAN_FLAGS, render_completion

    for fl in ("--output", "--qos", "--constraint", "--hint"):
        assert fl in PLAN_FLAGS

    bash_s = render_completion("bash")
    zsh_s = render_completion("zsh")
    for s in (bash_s, zsh_s):
        assert "generator" in s
        assert "geoarches" in s
        assert "--spin-dir" in s and "--from" in s
        assert "--alpha" in s
        assert "--preset" in s and "--allow-group-parents" in s
    zsh_comp_block = zsh_s.split("completion)", 1)[1].split(";;", 1)[0]
    assert "--json" in zsh_comp_block


def test_f27_user_guide_clarifies_json_excludes_interactive_commands() -> None:
    """`docs/user-guide.md` states that every non-interactive command (all except `chat`, `ui`, and `mcp`) accepts `--json`."""
    ug_txt = (REPO_ROOT / "docs" / "user-guide.md").read_text(encoding="utf-8")
    assert "Every command accepts `--json`" not in ug_txt
    assert "except `chat`, `ui` and `mcp`" in ug_txt


def test_f28_safe_path_and_validators_name_allowed_chars_and_federated_home_at_hint(
    safe_gate_root: pathlib.Path,
) -> None:
    """path character errors name allowed characters (`A-Za-z0-9._/+-`) and suggest `--run-root` when `$HOME` / path contains `@`."""
    from aimip.submit import check_safe_path
    from aimip.validators import validate_safe_path

    with pytest.raises(ValidationError) as exc_sub:
        check_safe_path("/home/alice@uni.edu/aimip-runs")
    assert "refusing path: /home/alice@uni.edu/aimip-runs" in str(exc_sub.value)
    assert "A-Za-z0-9._/+-" in str(exc_sub.value)
    assert "--run-root" in str(exc_sub.value)

    with pytest.raises(ValidationError) as exc_val:
        validate_safe_path("/home/alice@uni.edu/aimip-runs")
    assert "'@'" in str(exc_val.value)
    assert "--run-root" in str(exc_val.value)

    fakebin = safe_gate_root / "f28_fakebin"
    wrapper = _render_test_wrapper(
        safe_gate_root / "f28_wpfx",
        fakebin,
        pathlib.Path("${HOME}/aimip-runs"),
        safe_gate_root / "f28_wpfx" / "bin" / "aimip",
    )
    w_env = dict(os.environ)
    w_env["PATH"] = f"{fakebin}:{w_env.get('PATH', '')}"
    w_env["HOME"] = "/home/alice@uni.edu"
    r_w = subprocess.run([str(wrapper), "ls"], env=w_env, capture_output=True, text=True, check=False)
    assert r_w.returncode == 2
    assert "refusing path: /home/alice@uni.edu/aimip-runs" in r_w.stderr
    assert "A-Za-z0-9._/+-" in r_w.stderr
    assert "--run-root" in r_w.stderr

    r_cnt = subprocess.run(
        ["/bin/bash", str(INSTALL_CONTAINER_PATH), "--prefix", "/tmp/alice@uni.edu/aimip"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cnt.returncode == 2
    assert "A-Za-z0-9._/+-" in r_cnt.stderr


def test_installers_refuse_macos_darwin_with_readme_requirements_message(
    safe_gate_root: pathlib.Path,
) -> None:
    """Both `install-container.sh` and `install-native.sh` stop early on macOS (`uname -s = Darwin`) pointing to the README Requirements box, while allowing WSL2 (`uname -s = Linux`)."""
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "> **Requirements: Linux with an NVIDIA GPU.**" in readme_txt
    assert "**macOS is not supported**" in readme_txt
    assert "on-a-windows-pc-with-an-nvidia-gpu-wsl2" in readme_txt
    assert "Windows PC with an NVIDIA GPU (WSL2)" in readme_txt

    darwin_bin = safe_gate_root / "darwin_bin"
    darwin_bin.mkdir()
    fake_uname = darwin_bin / "uname"
    fake_uname.write_text(
        '#!/bin/sh\nif [ "${1:-}" = "-s" ] || [ $# -eq 0 ]; then echo Darwin; else echo arm64; fi\n',
        encoding="utf-8",
    )
    fake_uname.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{darwin_bin}:{env.get('PATH', '')}"

    for inst_script in (INSTALL_CONTAINER_PATH, INSTALL_NATIVE_PATH):
        res = subprocess.run(
            ["/bin/bash", str(inst_script), "--prefix", str(safe_gate_root / "mac_pfx")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2, f"{inst_script.name} did not exit 2 on Darwin: {res.stderr}"
        assert "macOS is not supported" in res.stderr
        assert "Requirements: Linux with an NVIDIA GPU" in res.stderr
        assert "README.md" in res.stderr

    # WSL2 reports `uname -s = Linux` (`uname -r = ...-microsoft-standard-WSL2`) and must NOT be refused.
    wsl_bin = safe_gate_root / "wsl_bin"
    wsl_bin.mkdir()
    wsl_uname = wsl_bin / "uname"
    wsl_uname.write_text(
        "#!/bin/sh\n"
        'case "${1:-}" in\n'
        '  -r) echo "5.15.167.4-microsoft-standard-WSL2";;\n'
        '  -m) echo "x86_64";;\n'
        '  *) echo "Linux";;\n'
        "esac\n",
        encoding="utf-8",
    )
    wsl_uname.chmod(0o755)
    py312 = _make_py312_shim(safe_gate_root)
    wsl_runs = safe_gate_root / "wsl_runs"
    wsl_runs.mkdir(mode=0o700)
    wsl_env = dict(os.environ)
    wsl_env["PATH"] = f"{wsl_bin}:{wsl_env.get('PATH', '')}"

    res_wsl_nat = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_NATIVE_PATH),
            "--site",
            "local",
            "--prefix",
            str(safe_gate_root / "wsl_pfx"),
            "--run-root",
            str(wsl_runs),
            "--python",
            py312,
            "--dry-run",
        ],
        env=wsl_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_wsl_nat.returncode == 0, res_wsl_nat.stderr
    assert "macOS is not supported" not in res_wsl_nat.stderr

    res_wsl_cnt = subprocess.run(
        [
            "/bin/bash",
            str(INSTALL_CONTAINER_PATH),
            "--site",
            "local",
            "--runtime",
            "nonexistent-rt-check",
            "--prefix",
            str(safe_gate_root / "wsl_cnt_pfx"),
            "--run-root",
            str(wsl_runs),
        ],
        env=wsl_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "macOS is not supported" not in res_wsl_cnt.stderr
    assert "no container runtime found" in res_wsl_cnt.stderr


def test_f06_blackwell_and_arm_messages_align_with_readme_known_limits(
    safe_gate_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Messages and docs align with the `README.md` `## Known limits` section for Blackwell and ARM."""
    import platform
    import types
    from aimip.safe_pickle import check_cuda_arch_supported

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Known limits" in readme_txt
    assert "GH200 or newer" not in readme_txt
    assert "[Known limits](#known-limits)" in readme_txt

    inst_txt = (REPO_ROOT / "docs" / "installation.md").read_text(encoding="utf-8")
    assert "Run these two models on an A100 or H100 node" in inst_txt
    assert "../README.md#known-limits" in inst_txt

    fake_torch = types.SimpleNamespace(
        __version__="2.4.1+cu121",
        cuda=types.SimpleNamespace(
            get_device_capability=lambda _idx: (10, 0),
            get_arch_list=lambda: ["sm_80", "sm_90"],
            get_device_name=lambda _idx: "NVIDIA B200",
        ),
    )
    with pytest.raises(ConfigError) as exc_bw:
        check_cuda_arch_supported(fake_torch, model_name="camulator", device="cuda")
    assert "A100 or H100 node" in str(exc_bw.value)
    assert "Known limits" in str(exc_bw.value)

    fake_croot = safe_gate_root / "opt_aimip_arm"
    (fake_croot / "venv" / "bin").mkdir(parents=True)
    monkeypatch.setenv("AIMIP_CONTAINER_OPT_ROOT", str(fake_croot))
    monkeypatch.delenv("AIMIP_CAMULATOR_PYTHON", raising=False)
    monkeypatch.delenv("AIMIP_SDYFF_PYTHON", raising=False)
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")

    for fn in (camulator_python, sdyff_python):
        with pytest.raises(ConfigError) as exc_arm:
            fn()
        assert "A100 or H100 node" in str(exc_arm.value)
        assert "Known limits" in str(exc_arm.value)

    nat_txt = INSTALL_NATIVE_PATH.read_text(encoding="utf-8")
    assert "A100 or H100 node" in nat_txt
    assert "Known limits" in nat_txt


def test_explicit_site_config_threads_allow_group_parents_without_env_vars(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    playground_env: dict[str, Any],
    allow_tmp_run_root: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Explicit site_config_path with allow_group_parents=True and an external run_root outside ALLOWED_RUN_ROOTS works end-to-end across prepare/verify/logs/ls/status."""
    from aimip import services

    monkeypatch.delenv("AIMIP_SITE_CONFIG", raising=False)
    monkeypatch.delenv("AIMIP_DEFAULT_OUT_ROOT", raising=False)

    # Place `proj` outside `allow_tmp_run_root` (`tmp_path / 'scratch'`) so `run_root` is allowed ONLY by `alt_site.json`.
    proj = tmp_path / "ext_sgid_proj"
    proj.mkdir()
    assert not str(proj).startswith(str(allow_tmp_run_root))
    try:
        os.chown(proj, -1, os.getegid())
    except OSError:
        pass
    os.chmod(proj, 0o2775)
    if not (os.stat(proj).st_mode & stat.S_ISGID):
        pytest.skip("filesystem did not preserve S_ISGID")

    run_root = proj / "alice" / "runs"
    run_root.mkdir(parents=True)
    os.chmod(proj / "alice", 0o755)
    os.chmod(run_root, 0o755)

    ext_ro = tmp_path / "ext_ro_lora"
    ext_ro.mkdir()
    os.chmod(ext_ro, 0o755)
    assert not str(ext_ro).startswith(str(allow_tmp_run_root))

    alt_site = allow_tmp_run_root / "alt_site.json"
    alt_site.write_text(
        json.dumps(
            {
                "name": "mn5",
                "scheduler": "slurm",
                "runtime": "native",
                "sbatch": {
                    "partition": "acc",
                    "account": "ehpc01",
                    "qos": "acc_ehpc",
                    "gres": "gpu:1",
                    "cpus_per_task": 20,
                    "mem": "96G",
                    "max_time": "12:00:00",
                },
                "run_root": str(run_root),
                "extra_ro_binds": [str(ext_ro)],
                "allow_group_parents": True,
            }
        ),
        encoding="utf-8",
    )

    prep = services.prepare(
        RunSpec(model="ace2-era5", start="1979-01-01", steps=4, name="alt-site-run"),
        site_config_path=str(alt_site),
        playground_dir=str(playground_env["playground_dir"]),
        data_dir=str(playground_env["playground_dir"]),
        registry_path=str(playground_env["registry_path"]),
    )
    assert check_trusted_run_dir(prep.run_dir, site_config_path=str(alt_site)) == prep.run_dir
    verified_dir, _, _ = services.verify_prepared_run_for_submit(
        prep.run_dir,
        require_plan=True,
        site_config_path=str(alt_site),
        playground_dir=str(playground_env["playground_dir"]),
        data_dir=str(playground_env["playground_dir"]),
        registry_path=str(playground_env["registry_path"]),
    )
    assert verified_dir == prep.run_dir

    # `logs`, `ls`, and `status` honor both `run_root` and `allow_group_parents` from `--site-config`,
    # while calls without `site_config_path` reject the external/2775 root or omit the run.
    log_path = pathlib.Path(prep.run_dir) / "slurm-4242.out"
    log_path.write_text("HELLO_FROM_ALT_SITE_LOG\n", encoding="utf-8")
    log_path.chmod(0o644)

    with pytest.raises(ValidationError):
        services.logs(prep.run_dir)
    assert services.ls(str(run_root)) == []
    assert services.ls() == []

    log_res = services.logs("alt-site-run", site_config_path=str(alt_site))
    assert "HELLO_FROM_ALT_SITE_LOG" in log_res["content"]
    ls_res = services.ls(site_config_path=str(alt_site))
    assert [item["name"] for item in ls_res] == ["alt-site-run"]
    st_res = services.status("alt-site-run", site_config_path=str(alt_site))
    assert st_res["out_dir"] == prep.run_dir
    assert st_res["run_name"] == "alt-site-run"

    # LoRA file visible ONLY through `alt_site.json` (`extra_ro_binds`) passes BOTH `plan` and `prepare`
    # (including the second `adapter.validate` inside `prepare`), and fails under the ambient site.
    from aimip.cli import main as cli_main
    from conftest import write_fake_fme_checkpoint, write_fake_ic_netcdf

    lora_ckpt = write_fake_fme_checkpoint(ext_ro / "adapter.tar", lora_rank=4, lora_alpha=8.0)
    lora_ckpt.chmod(0o644)
    lora_spec = RunSpec(model="ace2-era5", start="1979-01-01", steps=4, name="lora-alt", lora=str(lora_ckpt))
    with pytest.raises(ValidationError):
        services.plan(
            lora_spec,
            playground_dir=str(playground_env["playground_dir"]),
            data_dir=str(playground_env["playground_dir"]),
            registry_path=str(playground_env["registry_path"]),
        )
    with pytest.raises(ValidationError):
        services.prepare(
            lora_spec,
            playground_dir=str(playground_env["playground_dir"]),
            data_dir=str(playground_env["playground_dir"]),
            registry_path=str(playground_env["registry_path"]),
        )

    lora_plan = services.plan(
        lora_spec,
        site_config_path=str(alt_site),
        playground_dir=str(playground_env["playground_dir"]),
        data_dir=str(playground_env["playground_dir"]),
        registry_path=str(playground_env["registry_path"]),
    )
    lora_prep = services.prepare(
        lora_spec,
        site_config_path=str(alt_site),
        playground_dir=str(playground_env["playground_dir"]),
        data_dir=str(playground_env["playground_dir"]),
        registry_path=str(playground_env["registry_path"]),
    )
    assert lora_prep.plan.digest == lora_plan.digest

    # `aimip ic spin` and `aimip ic spin --collect` honor `--site-config` for explicit-only run_root & LoRA.
    spin_ic_out = run_root / "spun_19790103.nc"
    spin_dir = pathlib.Path(f"{spin_ic_out}.spin")
    common_cli = [
        "--playground",
        str(playground_env["playground_dir"]),
        "--data",
        str(playground_env["playground_dir"]),
        "--registry",
        str(playground_env["registry_path"]),
    ]
    assert (
        cli_main(
            [
                "ic",
                "spin",
                "-m",
                "ace2-era5",
                "--from",
                "1979-01-01T00:00:00,1979-01-02T00:00:00",
                "--to",
                "1979-01-03T00:00:00",
                "--lora",
                str(lora_ckpt),
                "--out",
                str(spin_ic_out),
                "--dry-run",
                "--site-config",
                str(alt_site),
                *common_cli,
            ]
        )
        == 0
    )
    for idx in (0, 1):
        rst = write_fake_ic_netcdf(
            spin_dir / str(idx) / "restart.nc",
            ["1979-01-03T00:00:00"],
            calendar="proleptic_gregorian",
            sample_dim="sample",
            spatial_dims=("lat", "lon"),
            seed=50 + idx,
        )
        rst.chmod(0o644)

    assert (
        cli_main(
            [
                "ic",
                "spin",
                "--collect",
                "--out",
                str(spin_ic_out),
                *common_cli,
            ]
        )
        != 0
    )
    assert not spin_ic_out.exists()
    assert (
        cli_main(
            [
                "ic",
                "spin",
                "--collect",
                "--out",
                str(spin_ic_out),
                "--site-config",
                str(alt_site),
                *common_cli,
            ]
        )
        == 0
    )
    assert spin_ic_out.is_file()

    # Omitted `--out` with `AIMIP_DEFAULT_OUT_ROOT` unset resolves the ambient `$AIMIP_PLAYGROUND/site.json`
    # `run_root` (`playground_env["default_out_root"]`) by default, and switches to `alt_site.json`'s `run_root`
    # when `--site-config` is passed.
    from conftest import parse_cli_json

    default_out_root = playground_env["default_out_root"]
    capsys.readouterr()
    assert (
        cli_main(
            [
                "ic",
                "spin",
                "-m",
                "ace2-era5",
                "--from",
                "1979-01-01T00:00:00,1979-01-02T00:00:00",
                "--to",
                "1979-01-03T00:00:00",
                "--dry-run",
                "--json",
                *common_cli,
            ]
        )
        == 0
    )
    ambient_spin = parse_cli_json(capsys.readouterr().out)
    assert str(ambient_spin["spin_dir"]).startswith(f"{default_out_root}/ace2-era5-spin-1979-01-03T000000-")
    assert (pathlib.Path(ambient_spin["spin_dir"]) / "spin-manifest.json").is_file()

    capsys.readouterr()
    assert (
        cli_main(
            [
                "ic",
                "spin",
                "-m",
                "ace2-era5",
                "--from",
                "1979-01-01T00:00:00,1979-01-02T00:00:00",
                "--to",
                "1979-01-03T00:00:00",
                "--lora",
                str(lora_ckpt),
                "--dry-run",
                "--site-config",
                str(alt_site),
                "--json",
                *common_cli,
            ]
        )
        == 0
    )
    captured_no_out = capsys.readouterr()
    assert "aimip note:" in captured_no_out.err and "wall-time estimate multiplied by" in captured_no_out.err
    no_out_spin = parse_cli_json(captured_no_out.out)
    assert str(no_out_spin["spin_dir"]).startswith(f"{run_root}/ace2-era5-spin-1979-01-03T000000-")
    assert (pathlib.Path(no_out_spin["spin_dir"]) / "spin-manifest.json").is_file()



