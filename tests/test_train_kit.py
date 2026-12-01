"""Offline tests for `aimip.train_kit` (`aimip train kit make --site {mn5,lumi} --out <dir>`):
tarball contents, single-year 3-file smoke-registry trimming, SHA256SUMS integrity,
`RUN-ME.sh` `bash -n` syntax and argument guards, zero secret/user/host/path leakage,
`_wheel_closure` offline pip resolver + wheel byte-identity checks, and error handling.
No GPU, no network, and no torch/fme imported at module import time.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tarfile
import zipfile
from types import SimpleNamespace
from typing import Any

import pytest

import aimip
import aimip.train_kit as train_kit
from aimip.cli import main
from aimip.errors import ConfigError

from conftest import parse_cli_json, sha256_path

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def kit_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Offline kit-builder fixture with tiny locked assets, fake wheelhouse, and real repo scripts."""
    work = tmp_path / "builder_private_dir"
    fake_pkg = work / "pkg"
    fake_presets = fake_pkg / "train_presets"
    fake_presets.mkdir(parents=True)
    for site in ("mn5", "lumi"):
        shutil.copyfile(
            REPO_ROOT / "src" / "aimip" / "train_presets" / f"{site}.json",
            fake_presets / f"{site}.json",
        )

    data_dir = work / "data"
    specs: dict[str, dict[str, Any]] = {
        "ace2-era5": {
            "ckpt": "models/ace2-era5/ace2_era5_ckpt.tar",
            "ic": "inputs/ace2-era5/ic/ic_1979.nc",
            "ic_extra": "inputs/ace2-era5/ic/ic_2001.nc",
            "forcing_dir": "inputs/ace2-era5/amip-hist",
            "forcing_y1": "inputs/ace2-era5/amip-hist/forcing_1979.nc",
            "forcing_y2": "inputs/ace2-era5/amip-hist/forcing_1980.nc",
            "window": ["1979-01-01T00:00:00", "2014-12-31T18:00:00"],
        },
        "ace2s": {
            "ckpt": "models/ace2s/ace2s_ckpt.tar",
            "ic": "inputs/ace2s/ic/ic_2014.nc",
            "ic_extra": "inputs/ace2s/ic/ic_2023.nc",
            "forcing_dir": "inputs/ace2s/amip-hist",
            "forcing_y1": "inputs/ace2s/amip-hist/forcing_2014.nc",
            "forcing_y2": "inputs/ace2s/amip-hist/forcing_2015.nc",
            "window": ["2014-01-01T00:00:00", "2022-12-31T18:00:00"],
        },
    }

    lock_files: dict[str, dict[str, Any]] = {}
    registry_models: list[dict[str, Any]] = []
    shipped_assets: dict[str, list[str]] = {}
    for model, info in specs.items():
        all_rels = [info["ckpt"], info["ic"], info["ic_extra"], info["forcing_y1"], info["forcing_y2"]]
        shipped_assets[model] = [info["ckpt"], info["ic"], info["forcing_y1"]]
        for rel in all_rels:
            fp = data_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(f"synthetic-locked-asset:{model}:{rel}\n".encode("utf-8"))
            lock_files[rel] = {"sha256": sha256_path(fp), "size": fp.stat().st_size}
        registry_models.append(
            {
                "name": model,
                "family": "fme",
                "fme_version": "2026.5.1",
                "fme_module": "fme.ace.inference",
                "calendar": "proleptic_gregorian",
                "checkpoint": f"${{DATA}}/{info['ckpt']}",
                "checkpoint_sha256": lock_files[info["ckpt"]]["sha256"],
                "ic_files": [f"${{DATA}}/{info['ic']}", f"${{DATA}}/{info['ic_extra']}"],
                "ic_sha256": {
                    f"${{DATA}}/{info['ic']}": lock_files[info["ic"]]["sha256"],
                    f"${{DATA}}/{info['ic_extra']}": lock_files[info["ic_extra"]]["sha256"],
                },
                "forcing_sets": [
                    {
                        "name": "amip-hist",
                        "dir": f"${{DATA}}/{info['forcing_dir']}",
                        "window": info["window"],
                    }
                ],
                "required_files": all_rels,
                "timestep_hours": 6,
                "stochastic": model == "ace2s",
                "default_n_ensemble_per_ic": 1,
                "notes": f"Synthetic kit test model {model}",
            }
        )

    (fake_pkg / "registry.default.json").write_text(
        json.dumps({"schema_version": 3, "models": registry_models}, indent=2),
        encoding="utf-8",
    )
    (fake_pkg / "aimip.lock").write_text(
        json.dumps({"schema_version": 1, "files": lock_files}, indent=2),
        encoding="utf-8",
    )

    wheelhouse = work / "wheelhouse"
    wheelhouse.mkdir()
    wh_aimip = wheelhouse / f"aimip-{aimip.__version__}-py3-none-any.whl"
    wh_fme = wheelhouse / "fme-2026.5.1-py3-none-any.whl"
    wh_torch_mn5 = wheelhouse / "torch-2.14.0+cu130-cp312-cp312-linux_x86_64.whl"
    wh_torch_lumi = wheelhouse / "torch-2.9.1+rocm6.4-cp312-cp312-linux_x86_64.whl"
    for wh in (wh_aimip, wh_fme, wh_torch_mn5, wh_torch_lumi):
        wh.write_bytes(f"fake-wheel-bytes:{wh.name}\n".encode("utf-8"))

    monkeypatch.setattr(train_kit, "__file__", str(fake_pkg / "train_kit.py"))
    monkeypatch.setenv("AIMIP_DATA", str(data_dir))
    monkeypatch.setenv("GEMINI_API_KEY", "SYNTHETIC_KIT_SECRET_999")

    def _fake_closure(site: str, root: pathlib.Path, tmp: pathlib.Path, wh: str | None) -> list[pathlib.Path]:
        torch_whl = wh_torch_lumi if site == "lumi" else wh_torch_mn5
        return sorted([wh_aimip, wh_fme, torch_whl])

    monkeypatch.setattr(train_kit, "_wheel_closure", _fake_closure)

    return {
        "work": work,
        "fake_pkg": fake_pkg,
        "data_dir": data_dir,
        "wheelhouse": wheelhouse,
        "wheels": {
            "aimip": wh_aimip,
            "fme": wh_fme,
            "mn5": wh_torch_mn5,
            "lumi": wh_torch_lumi,
        },
        "shipped_assets": shipped_assets,
    }


@pytest.mark.parametrize("site", ("mn5", "lumi"))
def test_make_kit_builds_verified_clean_tarball_for_mn5_and_lumi(
    site: str,
    kit_env: dict[str, Any],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`aimip train kit make --site {mn5,lumi}` produces a verified, 3-file, leak-free tarball."""
    out_dir = tmp_path / f"kit_out_{site}"
    rc = main(
        [
            "train",
            "kit",
            "make",
            "--site",
            site,
            "--out",
            str(out_dir),
            "--source",
            str(REPO_ROOT),
            "--wheelhouse",
            str(kit_env["wheelhouse"]),
            "--model",
            "ace2-era5",
            "--json",
        ]
    )
    assert rc == 0
    res = parse_cli_json(capsys.readouterr().out)
    assert res["site"] == site
    assert res["model"] == "ace2-era5"
    archive = pathlib.Path(res["archive"])
    assert archive == (out_dir / f"aimip-train-{site}-ace2-era5.tar.gz").resolve()
    assert archive.is_file()

    # Refuses to overwrite an existing kit archive
    with pytest.raises(ConfigError, match="already exists"):
        train_kit.make_kit(site, str(out_dir), source=str(REPO_ROOT), wheelhouse=str(kit_env["wheelhouse"]))

    expected_torch_whl = kit_env["wheels"][site].name
    expected_members = {
        "RUN-ME.sh",
        "kit.json",
        "smoke-registry.json",
        "train-site.json",
        "SHA256SUMS",
        "install/install-native.sh",
        "install/train-native.sh",
        "install/train-wheels.sh",
        "install/train-partner.sh",
        "install/presets/lumi.json",
        "install/presets/mn5.json",
        "container/VERSION",
        "container/constraints.txt",
        "pyproject.toml",
        "LICENSE",
        "THIRD_PARTY.md",
        "THIRD_PARTY-PACKAGES.md",
        f"wheels/{kit_env['wheels']['aimip'].name}",
        f"wheels/{kit_env['wheels']['fme'].name}",
        f"wheels/{expected_torch_whl}",
        *(f"data/{rel}" for rel in kit_env["shipped_assets"]["ace2-era5"]),
    }

    extract_dir = tmp_path / f"extracted_{site}"
    extract_dir.mkdir()
    member_bytes: dict[str, bytes] = {}
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        names = {m.name for m in members}
        assert names == expected_members

        for m in members:
            # Safe relative paths and anonymized tar headers (no builder uid/gid/uname/gname)
            assert not m.name.startswith("/")
            assert ".." not in m.name.split("/")
            assert m.uid == 0 and m.gid == 0
            assert m.uname == "" and m.gname == ""
            if m.name.endswith(".sh"):
                assert m.mode & 0o777 == 0o755
            elif m.name != "SHA256SUMS":
                assert m.mode & 0o777 == 0o644

            fh = tar.extractfile(m)
            assert fh is not None
            raw = fh.read()
            member_bytes[m.name] = raw
            target = extract_dir / m.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            if m.name.endswith(".sh"):
                target.chmod(0o755)

    # Verify SHA256SUMS covers every non-SHA256SUMS file with exact SHA-256 digests
    sums_lines = member_bytes["SHA256SUMS"].decode("utf-8").splitlines()
    parsed_sums: dict[str, str] = {}
    for line in sums_lines:
        digest, rel = line.split("  ", 1)
        parsed_sums[rel] = digest
    assert set(parsed_sums) == expected_members - {"SHA256SUMS"}
    for rel, digest in parsed_sums.items():
        assert digest == hashlib.sha256(member_bytes[rel]).hexdigest(), f"SHA256 mismatch for {rel}"

    # Verify kit.json, smoke-registry.json (trimmed to 3 files + single year), and train-site.json
    kit_meta = json.loads(member_bytes["kit.json"].decode("utf-8"))
    assert kit_meta == {"site": site, "model": "ace2-era5", "aimip": aimip.__version__}
    smoke_reg = json.loads(member_bytes["smoke-registry.json"].decode("utf-8"))
    assert smoke_reg["schema_version"] == 3
    assert len(smoke_reg["models"]) == 1
    m_entry = smoke_reg["models"][0]
    assert m_entry["name"] == "ace2-era5"
    assert m_entry["required_files"] == kit_env["shipped_assets"]["ace2-era5"]
    assert m_entry["ic_files"] == ["${DATA}/inputs/ace2-era5/ic/ic_1979.nc"]
    assert m_entry["forcing_sets"][0]["window"] == ["1979-01-01T00:00:00", "1979-12-31T18:00:00"]

    site_profile = json.loads(member_bytes["train-site.json"].decode("utf-8"))
    assert site_profile["site"] == site
    assert site_profile["slurm"]["account"] == "CHANGE_ME"

    # Every shipped shell script in the tarball passes `bash -n`
    for sh_rel in (
        "RUN-ME.sh",
        "install/install-native.sh",
        "install/train-native.sh",
        "install/train-wheels.sh",
        "install/train-partner.sh",
    ):
        chk = subprocess.run(
            ["bash", "-n", str(extract_dir / sh_rel)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert chk.returncode == 0, f"bash -n failed for {sh_rel}: {chk.stderr}"

    # Privacy & secret hygiene: no builder paths, secrets, hostnames, or usernames leaked into kit metadata/scripts
    forbidden_global = [
        "SYNTHETIC_KIT_SECRET_999",
        "builder_private_dir",
        str(tmp_path),
        str(REPO_ROOT),
    ]
    home_dir = os.path.expanduser("~")
    if home_dir and home_dir != "/" and len(home_dir) > 4:
        forbidden_global.append(home_dir)
    host = socket.gethostname()
    if host and host not in ("mn5", "lumi", "localhost") and len(host) > 3:
        forbidden_global.append(host)

    for rel in (
        "RUN-ME.sh",
        "kit.json",
        "smoke-registry.json",
        "train-site.json",
        "SHA256SUMS",
        "install/presets/lumi.json",
        "install/presets/mn5.json",
        "install/train-native.sh",
        "install/train-wheels.sh",
    ):
        text = member_bytes[rel].decode("utf-8")
        for needle in forbidden_global:
            assert needle not in text, f"leaked {needle!r} into {rel}"

    user = getpass.getuser()
    if user and len(user) >= 4 and user not in ("root", "user", "test", "lumi", "aimip"):
        for rel in ("RUN-ME.sh", "kit.json", "smoke-registry.json", "train-site.json", "SHA256SUMS"):
            assert user not in member_bytes[rel].decode("utf-8"), f"leaked username {user!r} into {rel}"


def test_make_kit_rejects_bad_site_model_missing_or_tampered_data_and_bad_source(
    kit_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "kit_neg"

    # Unsupported site rejected at CLI and function level
    # The aimip parser frames argparse errors as ValidationError and returns exit code 2.
    assert main(["train", "kit", "make", "--site", "levante", "--out", str(out_dir)]) == 2
    assert "invalid choice: 'levante'" in capsys.readouterr().err

    with pytest.raises(ConfigError, match="mn5 or lumi"):
        train_kit.make_kit("levante", str(out_dir), source=str(REPO_ROOT))

    # Unsupported model rejected
    with pytest.raises(ConfigError, match="supported fme training model"):
        train_kit.make_kit("mn5", str(out_dir), source=str(REPO_ROOT), model="samudrace-cm4")

    # Bad --source rejected
    bad_src = tmp_path / "empty_src"
    bad_src.mkdir()
    with pytest.raises(ConfigError, match="--source"):
        train_kit.make_kit("mn5", str(out_dir), source=str(bad_src))

    # Tampered data file vs aimip.lock rejected and no archive created
    ckpt = kit_env["data_dir"] / "models/ace2-era5/ace2_era5_ckpt.tar"
    orig_bytes = ckpt.read_bytes()
    ckpt.write_bytes(orig_bytes + b"tampered")
    with pytest.raises(ConfigError, match="differs from the published lock"):
        train_kit.make_kit("mn5", str(out_dir), source=str(REPO_ROOT), wheelhouse=str(kit_env["wheelhouse"]))
    assert not (out_dir / "aimip-train-mn5-ace2-era5.tar.gz").exists()

    # Missing locked asset rejected
    ckpt.unlink()
    with pytest.raises(ConfigError, match="Missing locked input"):
        train_kit.make_kit("mn5", str(out_dir), source=str(REPO_ROOT), wheelhouse=str(kit_env["wheelhouse"]))
    ckpt.write_bytes(orig_bytes)

    # Unset AIMIP_DATA rejected
    monkeypatch.delenv("AIMIP_DATA", raising=False)
    monkeypatch.delenv("AIMIP_PLAYGROUND", raising=False)
    monkeypatch.delenv("AIMIP_HOME", raising=False)
    with pytest.raises(ConfigError, match="AIMIP_DATA"):
        train_kit.make_kit("mn5", str(out_dir), source=str(REPO_ROOT), wheelhouse=str(kit_env["wheelhouse"]))


@pytest.mark.parametrize(
    ("site", "expected_torch"),
    [("lumi", "torch==2.9.1+rocm6.4"), ("mn5", "torch==2.14.0+cu130")],
)
def test_wheel_closure_checks_platform_runs_offline_pip_and_verifies_aimip_wheel(
    site: str,
    expected_torch: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_wheel_closure` enforces Linux x86_64 3.12, pins backend torch + constraints, verifies aimip wheel bytes, and blocks escaping URLs."""
    fake_pkg = tmp_path / "fake_aimip_pkg"
    fake_pkg.mkdir()
    (fake_pkg / "__init__.py").write_bytes(b"__version__ = '1.4.0.dev0'\n")
    (fake_pkg / "train_kit.py").write_bytes(b"# marker\n")
    monkeypatch.setattr(train_kit, "__file__", str(fake_pkg / "train_kit.py"))

    wh = tmp_path / "wheels"
    wh.mkdir()
    w_aimip = wh / f"aimip-{aimip.__version__}-py3-none-any.whl"
    with zipfile.ZipFile(w_aimip, "w") as zf:
        zf.writestr("aimip/__init__.py", (fake_pkg / "__init__.py").read_bytes())
        zf.writestr("aimip/train_kit.py", (fake_pkg / "train_kit.py").read_bytes())
    w_torch = wh / "torch-fake.whl"
    w_torch.write_bytes(b"w2")

    # 1. Wrong platform/version refused before invoking pip
    monkeypatch.setattr(
        train_kit,
        "sys",
        SimpleNamespace(platform="darwin", version_info=(3, 12, 7), executable=sys.executable, stderr=sys.stderr),
    )
    monkeypatch.setattr(train_kit.platform, "machine", lambda: "x86_64")
    with pytest.raises(ConfigError, match="CPython 3.12, Linux x86_64"):
        train_kit._wheel_closure(site, REPO_ROOT, tmp_path / "t1", str(wh))

    # 2. Matching Linux x86_64 3.12 invokes offline pip dry-run with exact site torch pin & constraints
    monkeypatch.setattr(
        train_kit,
        "sys",
        SimpleNamespace(platform="linux", version_info=(3, 12, 7), executable=sys.executable, stderr=sys.stderr),
    )
    seen_cmds: list[list[str]] = []

    def _fake_pip_ok(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen_cmds.append(list(cmd))
        rep_path = pathlib.Path(cmd[cmd.index("--report") + 1])
        rep_path.write_text(
            json.dumps(
                {
                    "install": [
                        {"metadata": {"name": "torch"}, "download_info": {"url": w_torch.resolve().as_uri()}},
                        {"metadata": {"name": "aimip"}, "download_info": {"url": w_aimip.resolve().as_uri()}},
                    ]
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(train_kit.subprocess, "run", _fake_pip_ok)
    t2 = tmp_path / "t2"
    t2.mkdir()
    selected = train_kit._wheel_closure(site, REPO_ROOT, t2, str(wh))
    assert selected == sorted([w_aimip.resolve(), w_torch.resolve()])
    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    assert "--dry-run" in cmd
    assert "--no-index" in cmd
    assert "--only-binary=:all:" in cmd
    assert "-c" in cmd and str(REPO_ROOT / "container/constraints.txt") in cmd
    assert expected_torch in cmd
    assert "fme==2026.5.1" in cmd

    # 3. Stale/mismatched aimip wheel bytes are rejected
    with zipfile.ZipFile(w_aimip, "w") as zf:
        zf.writestr("aimip/__init__.py", b"__version__ = 'stale'\n")
        zf.writestr("aimip/train_kit.py", (fake_pkg / "train_kit.py").read_bytes())
    with pytest.raises(ConfigError, match="Partner wheel differs"):
        train_kit._wheel_closure(site, REPO_ROOT, t2, str(wh))

    # 4. Missing aimip wheel from resolved closure is rejected
    def _fake_pip_no_aimip(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        rep_path = pathlib.Path(cmd[cmd.index("--report") + 1])
        rep_path.write_text(
            json.dumps({"install": [{"metadata": {"name": "torch"}, "download_info": {"url": w_torch.resolve().as_uri()}}]}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(train_kit.subprocess, "run", _fake_pip_no_aimip)
    with pytest.raises(ConfigError, match="missing the AIMIP package"):
        train_kit._wheel_closure(site, REPO_ROOT, t2, str(wh))

    # 5. Wheel URL outside wheelhouse is rejected
    outside = tmp_path / "outside.whl"
    outside.write_bytes(b"evil")

    def _fake_pip_escape(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        rep_path = pathlib.Path(cmd[cmd.index("--report") + 1])
        rep_path.write_text(
            json.dumps({"install": [{"metadata": {"name": "torch"}, "download_info": {"url": outside.resolve().as_uri()}}]}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(train_kit.subprocess, "run", _fake_pip_escape)
    t3 = tmp_path / "t3"
    t3.mkdir()
    with pytest.raises(ConfigError, match="outside the partner wheelhouse"):
        train_kit._wheel_closure(site, REPO_ROOT, t3, str(wh))


def test_partner_run_me_script_rejects_bad_args_account_scratch_and_non_lora_model(
    kit_env: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    """`RUN-ME.sh` refuses invalid invocation, CHANGE_ME account, bad scratch, and `--lora` on non-LoRA kit."""
    out_dir = tmp_path / "kit_runme"
    res = train_kit.make_kit(
        "mn5",
        str(out_dir),
        source=str(REPO_ROOT),
        model="ace2-era5",
        wheelhouse=str(kit_env["wheelhouse"]),
    )
    extracted = tmp_path / "runme_extracted"
    extracted.mkdir()
    with tarfile.open(res["archive"], "r:gz") as tar:
        for m in tar.getmembers():
            fh = tar.extractfile(m)
            assert fh is not None
            dst = extracted / m.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(fh.read())
            if m.name.endswith(".sh"):
                dst.chmod(0o755)

    run_me = extracted / "RUN-ME.sh"
    scratch = tmp_path / "scratch_root"
    scratch.mkdir()

    # 1. Missing arguments -> exit 2
    p0 = subprocess.run(["bash", str(run_me)], capture_output=True, text=True, check=False)
    assert p0.returncode == 2
    assert "Usage:" in p0.stderr

    # 2. CHANGE_ME account -> exit 2
    p1 = subprocess.run(["bash", str(run_me), "CHANGE_ME", str(scratch)], capture_output=True, text=True, check=False)
    assert p1.returncode == 2
    assert "Invalid Slurm account" in p1.stderr

    # 3. Relative or non-existent scratch directory -> exit 2
    p2 = subprocess.run(["bash", str(run_me), "ehpc01", "relative/dir"], capture_output=True, text=True, check=False)
    assert p2.returncode == 2
    assert "shared scratch directory" in p2.stderr

    # 4. Unexpected third flag -> exit 2
    p3 = subprocess.run(
        ["bash", str(run_me), "ehpc01", str(scratch), "--bad-flag", "8"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 2
    assert "--lora" in p3.stderr

    # 5. `--lora 8` on an ace2-era5 kit -> exit 2 before creating any workdir or calling sbatch
    if shutil.which("sha256sum"):
        fakebin = tmp_path / "fake_slurm_bin"
        fakebin.mkdir()
        sbatch_marker = tmp_path / "sbatch_called"
        for tool in ("sbatch", "squeue"):
            t = fakebin / tool
            t.write_text(f"#!/bin/bash\ntouch {str(sbatch_marker)!r}\nexit 0\n", encoding="utf-8")
            t.chmod(0o755)
        env = dict(os.environ)
        env["PATH"] = f"{fakebin}:{env.get('PATH', '')}"
        env["AIMIP_PYTHON"] = sys.executable
        p4 = subprocess.run(
            ["bash", str(run_me), "ehpc01", str(scratch), "--lora", "8"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert p4.returncode == 2
        assert "Build a LoRA kit" in p4.stderr
        assert not sbatch_marker.exists()
        assert list(scratch.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="install-native.sh requires Linux")
def test_partner_kit_run_me_allows_setgid_scratch_parent(
    kit_env: dict[str, Any],
    tmp_path: pathlib.Path,
) -> None:
    """Extracted RUN-ME.sh passes --allow-group-parents so smoke preparation succeeds under a 2775 setgid scratch parent."""
    out_dir = tmp_path / "kit_sgid"
    res = train_kit.make_kit(
        "mn5",
        str(out_dir),
        source=str(REPO_ROOT),
        model="ace2-era5",
        wheelhouse=str(kit_env["wheelhouse"]),
    )
    extracted = tmp_path / "kit_sgid_extracted"
    extracted.mkdir()
    with tarfile.open(res["archive"], "r:gz") as tar:
        for m in tar.getmembers():
            fh = tar.extractfile(m)
            assert fh is not None
            dst = extracted / m.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(fh.read())
            if m.name.endswith(".sh"):
                dst.chmod(0o755)

    scratch = tmp_path / "gpfs_scratch_proj"
    scratch.mkdir()
    try:
        os.chown(scratch, -1, os.getegid())
    except OSError:
        pass
    os.chmod(scratch, 0o2775)
    if not (os.stat(scratch).st_mode & 0o2000):
        pytest.skip("filesystem stripped S_ISGID on scratch test directory")

    fbin = tmp_path / "fakebin"
    fbin.mkdir()
    src_dir = str(REPO_ROOT / "src")
    vpy_body = (
        f"#!{sys.executable}\n"
        "import platform, sys\n"
        "platform.machine = lambda: 'x86_64'\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "a = sys.argv[1:]\n"
        "while a and a[0] in ('-I', '-B'):\n"
        "    a = a[1:]\n"
        "if a[:2] == ['-m', 'pip']:\n"
        "    sys.exit(0)\n"
        "if a and a[0] == '-':\n"
        "    print(f'{a[1]}-x86_64')\n"
        "    sys.exit(0)\n"
        "if a[:2] == ['-m', 'aimip']:\n"
        "    from aimip.cli import main\n"
        "    sys.exit(main(a[2:]))\n"
        "if a[:1] == ['-c']:\n"
        "    exec(compile(a[1], '<c>', 'exec'))\n"
        "sys.exit(0)\n"
    )
    stub_py = fbin / "python3.12"
    stub_py.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "while args and args[0] in ('-I', '-B'):\n"
        "    args = args[1:]\n"
        "if args[:2] == ['-m', 'venv']:\n"
        "    vdir = pathlib.Path(args[2])\n"
        "    (vdir / 'bin').mkdir(parents=True, exist_ok=True)\n"
        "    vpy = vdir / 'bin' / 'python'\n"
        f"    vpy.write_text({vpy_body!r}, encoding='utf-8')\n"
        "    vpy.chmod(0o755)\n"
        "    sys.exit(0)\n"
        "if args[:1] == ['-c']:\n"
        "    import platform\n"
        "    platform.machine = lambda: 'x86_64'\n"
        "    sys.version_info = (3, 12, 0, 'final', 0)\n"
        "    exec(compile(args[1], '<c>', 'exec'))\n"
        "    sys.exit(0)\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "if args and args[0] == '-':\n"
        "    code = sys.stdin.read()\n"
        "    sys.argv = ['-', *args[1:]]\n"
        "    exec(compile(code, '<stdin>', 'exec'))\n"
        "    sys.exit(0)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    stub_py.chmod(0o755)
    (fbin / "sbatch").write_text("#!/bin/bash\necho 4242\n", encoding="utf-8")
    (fbin / "squeue").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (fbin / "sleep").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (fbin / "sbatch").chmod(0o755)
    (fbin / "squeue").chmod(0o755)
    (fbin / "sleep").chmod(0o755)

    env = {
        **os.environ,
        "PATH": f"{fbin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "AIMIP_PYTHON": str(stub_py),
    }
    proc = subprocess.run(
        ["bash", "RUN-ME.sh", "ehpc01", str(scratch)],
        cwd=str(extracted),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "Submitted Slurm array 4242" in proc.stdout, f"stdout={proc.stdout}\nstderr={proc.stderr}"
