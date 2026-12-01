"""Tests for CUDA arch list / doctor GPU capability warnings, unmeasured-GPU wall-time scaling,
incremental `cbottle-3d` monthly NetCDF output + `aimip status` progress, `--replace` on terminal
runs, and pre-download size reporting in `aimip fetch` / first-use auto-fetch.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import json
import os
import pathlib
import re
import types
from typing import Any
import zipfile

import netCDF4
import numpy as np
import pytest
import torch
import xarray as xr

from aimip import DEFAULT_CUDA_ARCH_LIST
from aimip.cbottle import (
    CBOTTLE_BATCH_SIZE,
    CBOTTLE_CHECKPOINT_REL_PATHS,
    CBOTTLE_CODE_COMMIT,
    CBOTTLE_CODE_REPO,
    CBOTTLE_DATA_LICENCE,
    CBOTTLE_DATE_ORDER,
    CBOTTLE_DEFAULT_CADENCE,
    CBOTTLE_E2S_COMMIT,
    CBOTTLE_HF_REPO,
    CBOTTLE_HF_REVISION,
    CBOTTLE_OUTPUT_VARS,
    CBOTTLE_SEED_SCHEME,
    CBOTTLE_SST_REL_PATH,
    _write_cbottle_monthly_netcdf,
    run_cbottle,
)
from aimip.cli import main
from aimip.emu_catalog import registry_entries
from aimip.errors import ApprovalError
from aimip.lora import sha256_file
from aimip.md15 import (
    MD15_CODE_REL_DIR,
    MD15_CONFIG_REL_PATH,
    MD15_CONFIG_SHA256,
    MD15_GITHUB_ARCHIVE_SIZE,
    MD15_STATS_REL_PATH,
    MD15_STATS_SHA256,
    MD15_TREE_FILES,
    MD15_TREE_SHA256,
    MD15_WEIGHTS_REL_PATH,
    MD15_WEIGHTS_SHA256,
)
from aimip.plan_types import RunSpec
from aimip.services import plan as svc_plan, prepare as svc_prepare, verify_prepared_run_for_submit
from aimip.services.approval import record_sealed_prepared
from aimip.setup_data import SetupYearConfig, build_artifact_catalog, fetch_model
from aimip.site_config import SiteConfig
from aimip.status import get_run_status, summarize_run
from aimip.submit import current_local_host
from conftest import parse_cli_json

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

_CBOTTLE_CHANNELS_45 = [
    *(f"{v}{p}" for v in ("U", "V", "T", "Z") for p in (1000, 850, 700, 500, 300, 200, 50, 10)),
    "tcwv",
    "cllvi",
    "clivi",
    "tas",
    "uas",
    "vas",
    "rlut",
    "rsut",
    "pres_msl",
    "pr",
    "rsds",
    "sst",
    "sic",
]


def _write_cbottle_ckpt_zip(path: pathlib.Path, *, seed_val: float = 1.0) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    state = OrderedDict(
        [
            ("device_buffer", torch.zeros(1, dtype=torch.float32)),
            ("model.pos_embed", torch.full((1, 4, 8), seed_val, dtype=torch.float32)),
        ]
    )
    torch.save(state, buf)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("net_state.pth", buf.getvalue())
        zf.writestr(
            "model.json",
            json.dumps(
                {
                    "architecture": "unet_hpx64",
                    "model_channels": 192,
                    "out_channels": 45,
                    "calendar_include_legacy_bug": True,
                }
            ),
        )
        zf.writestr(
            "batch_info.json",
            json.dumps(
                {
                    "channels": _CBOTTLE_CHANNELS_45,
                    "time_step": 1,
                    "time_unit": "HOUR",
                    "scales": [1.0] * 45,
                }
            ),
        )
        zf.writestr("metadata.json", json.dumps({"version": 1}))
    return sha256_file(str(path))


def _write_cbottle_sst_nc(path: pathlib.Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 2)
        ds.createDimension("lat", 6)
        ds.createDimension("lon", 12)
        v_t = ds.createVariable("time", "f8", ("time",))
        v_t.units = "days since 1870-01-01"
        v_t.calendar = "gregorian"
        v_t[:] = [45670.5, 45700.0]
        v_lat = ds.createVariable("lat", "f8", ("lat",))
        v_lat[:] = np.linspace(-75.0, 75.0, 6)
        v_lon = ds.createVariable("lon", "f8", ("lon",))
        v_lon[:] = np.linspace(15.0, 345.0, 12)
        v_sst = ds.createVariable("tosbcs", "f4", ("time", "lat", "lon"))
        v_sst.units = "degC"
        v_sst[:] = np.full((2, 6, 12), 18.5, dtype=np.float32)
        ds.source_id = "PCMDI-AMIP-1-1-9"
        ds.license = "CC BY 4.0"
    return sha256_file(str(path))


def test_cuda_arch_list_consistency_and_doctor_gpu_capability_warning(
    tmp_path: pathlib.Path,
    allow_tmp_run_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify compiled CUDA arch list across Dockerfile + native installer, and `aimip doctor` GPU capability warnings."""
    assert DEFAULT_CUDA_ARCH_LIST == "8.0;8.6;8.9;9.0;10.0;12.0+PTX"
    dockerfile_txt = (REPO_ROOT / "container" / "Dockerfile").read_text(encoding="utf-8")
    native_txt = (REPO_ROOT / "install" / "install-native.sh").read_text(encoding="utf-8")
    assert f'TORCH_CUDA_ARCH_LIST="{DEFAULT_CUDA_ARCH_LIST}"' in dockerfile_txt
    assert "/opt/aimip/variant.json" in dockerfile_txt and "cuda_arch_list" in dockerfile_txt
    assert DEFAULT_CUDA_ARCH_LIST in native_txt
    assert "$PREFIX/variant.json" in native_txt and "cuda_arch_list" in native_txt

    fbin = tmp_path / "doc_gpu_bin"
    fbin.mkdir()
    for tool in ("sbatch", "squeue", "sacct", "scancel"):
        p = fbin / tool
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)

    fake_smi = fbin / "nvidia-smi"
    fake_smi.write_text(
        "#!/bin/sh\n"
        'if [ "${1:-}" = "-L" ]; then\n'
        '  echo "GPU 0: ${FAKE_GPU_NAME:-NVIDIA L40S} (UUID: GPU-0000)"\n'
        "  exit 0\n"
        "fi\n"
        'echo "${FAKE_GPU_NAME:-NVIDIA L40S}, ${FAKE_GPU_CAP:-8.9}"\n',
        encoding="utf-8",
    )
    fake_smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fbin}:/usr/bin:/bin")

    pg_dir = tmp_path / "pg_doc"
    pg_dir.mkdir()
    data_dir = tmp_path / "data_doc"
    data_dir.mkdir()
    run_root = allow_tmp_run_root / "doc_runs"
    run_root.mkdir()
    site_file = pg_dir / "site.json"
    site_file.write_text(
        json.dumps(
            {
                "name": "generic-slurm",
                "scheduler": "slurm",
                "runtime": "native",
                "sbatch": {
                    "partition": "gpu",
                    "account": "acct",
                    "gres": "gpu:1",
                    "cpus_per_task": 8,
                    "mem": "32G",
                    "max_time": "08:00:00",
                },
                "run_root": str(run_root),
                "extra_ro_binds": [],
                "gpu_check": str(fake_smi),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIMIP_PLAYGROUND", str(pg_dir))
    monkeypatch.setenv("AIMIP_DATA", str(data_dir))
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_file))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(run_root))

    # 1. Capability 8.9 (L40S) against legacy list `8.0;9.0+PTX` triggers a qualified WARN without promising fallback.
    variant_file = pg_dir / "variant.json"
    variant_file.write_text(
        json.dumps({"variant": "cuda-x86_64", "cuda_arch_list": "8.0;9.0+PTX"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FAKE_GPU_NAME", "NVIDIA L40S")
    monkeypatch.setenv("FAKE_GPU_CAP", "8.9")
    assert main(["doctor"]) == 0
    out_warn = capsys.readouterr().out
    assert "WARN   gpu" in out_warn
    assert "NVIDIA L40S" in out_warn
    assert "8.9" in out_warn
    assert "8.0;9.0+PTX" in out_warn
    assert "the DLESyM CUDA kernel was not compiled for this GPU" in out_warn
    assert "DLESyM may fall back to plain PyTorch or fail at start" in out_warn

    # 1b. Forward-compatible PTX (`10.0` >= `9.0+PTX`) passes without warning.
    monkeypatch.setenv("FAKE_GPU_NAME", "NVIDIA B200")
    monkeypatch.setenv("FAKE_GPU_CAP", "10.0")
    assert main(["doctor"]) == 0
    out_ptx = capsys.readouterr().out
    assert "PASS   gpu" in out_ptx
    assert "WARN   gpu" not in out_ptx

    # 2. Capability 8.9 against the updated default list `8.0;8.6;8.9;9.0;10.0;12.0+PTX` passes cleanly without warning.
    monkeypatch.setenv("FAKE_GPU_NAME", "NVIDIA L40S")
    monkeypatch.setenv("FAKE_GPU_CAP", "8.9")
    variant_file.write_text(
        json.dumps({"variant": "cuda-x86_64", "cuda_arch_list": DEFAULT_CUDA_ARCH_LIST}),
        encoding="utf-8",
    )
    assert main(["doctor"]) == 0
    out_pass = capsys.readouterr().out
    assert "PASS   gpu" in out_pass
    assert "WARN   gpu" not in out_pass

    # 3. Capability 7.5 (Tesla T4) against `8.0;8.6;8.9;9.0;10.0;12.0+PTX` warns cleanly (including container host-env path).
    monkeypatch.setenv("AIMIP_HOST_GPU_STATUS", "present")
    monkeypatch.setenv("AIMIP_HOST_GPU_LINE", "GPU 0: Tesla T4 (UUID: GPU-9999)")
    monkeypatch.setenv("AIMIP_HOST_GPU_CAP", "7.5")
    assert main(["doctor"]) == 0
    out_t4 = capsys.readouterr().out
    assert "WARN   gpu" in out_t4
    assert "Tesla T4" in out_t4 and "7.5" in out_t4
    assert "DLESyM may fall back to plain PyTorch or fail at start" in out_t4


def test_walltime_safety_factor_measured_vs_unmeasured_gpus(
    playground_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify 1x wall-time on measured GPUs (A100/H100/GH200) vs 4x (capped) + stderr notice on unmeasured GPUs."""
    empty_bin = tmp_path / "no_smi_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    runs_dir: pathlib.Path = playground_env["runs_dir"]
    pg_dir: pathlib.Path = playground_env["playground_dir"]

    def _write_site(gres: str, *, constraint: str = "", max_time: str = "12:00:00", gpu_check: str = "nvidia-smi") -> pathlib.Path:
        sf = tmp_path / f"site_{gres.replace(':', '_')}_{constraint or 'noc'}_{max_time.replace(':', '')}.json"
        sf.write_text(
            json.dumps(
                {
                    "name": "test-cluster",
                    "scheduler": "slurm",
                    "runtime": "native",
                    "sbatch": {
                        "partition": "gpu",
                        "account": "acct",
                        "gres": gres,
                        "cpus_per_task": 16,
                        "mem": "64G",
                        "max_time": max_time,
                        **({"constraint": constraint} if constraint else {}),
                    },
                    "run_root": str(runs_dir),
                    "extra_ro_binds": [],
                    "gpu_check": gpu_check,
                }
            ),
            encoding="utf-8",
        )
        return sf

    # 1. Site profile specifies measured GPUs (`A100`, `H100`, `GH200`, or via `constraint`) -> 1x (00:20:00), no note.
    for gres_val, con_val in (("gpu:a100_80:1", ""), ("gpu:h100:1", ""), ("gpu:gh200:1", ""), ("gpu:1", "gh200")):
        sf_m = _write_site(gres_val, constraint=con_val)
        p_m = svc_plan(RunSpec(model="ace2-era5", start="1979-01-01", steps=100), site_config_path=str(sf_m))
        assert p_m.resources["time"] == "00:20:00"
        assert p_m.resources["walltime_gpu_factor"] == 1

    out_a100 = runs_dir / "wt_a100"
    sf_a100 = _write_site("gpu:a100_80:1")
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "100",
                "--site-config",
                str(sf_a100),
                "--out",
                str(out_a100),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "multiplied by 4x" not in capsys.readouterr().err

    # 2. Site profile specifies an unmeasured GPU (`gpu:l40s:1`) -> 4x (01:20:00), stderr note names l40s & `--time`,
    #    and `verify_prepared_run_for_submit` agrees with the 4x plan digest and sbatch!
    sf_l40s = _write_site("gpu:l40s:1")
    out_l40s = runs_dir / "wt_l40s"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "100",
                "--site-config",
                str(sf_l40s),
                "--out",
                str(out_l40s),
                "--dry-run",
            ]
        )
        == 0
    )
    cap_l40s = capsys.readouterr()
    note_lines = [ln for ln in cap_l40s.err.splitlines() if "multiplied by 4x" in ln]
    assert len(note_lines) == 1
    assert "l40s" in note_lines[0].lower() and "01:20:00" in note_lines[0] and "--time" in note_lines[0]
    assert "#SBATCH --time=01:20:00" in (out_l40s / "job.sbatch").read_text(encoding="utf-8")
    verify_prepared_run_for_submit(str(out_l40s), require_plan=True, playground_dir=str(pg_dir), site_config_path=str(sf_l40s))

    # 3. Generic `gres="gpu:1"` without `nvidia-smi` -> assumes unmeasured (4x); with `nvidia-smi` -> checks detected GPU!
    sf_gen = _write_site("gpu:1")
    p_unknown = svc_plan(RunSpec(model="ace2-era5", start="1979-01-01", steps=100), site_config_path=str(sf_gen))
    assert p_unknown.resources["time"] == "01:20:00"
    assert p_unknown.resources["walltime_gpu_factor"] == 4

    smi_bin_dir = tmp_path / "smi_bin"
    smi_bin_dir.mkdir()
    fake_smi = smi_bin_dir / "nvidia-smi"
    fake_smi.write_text('#!/bin/sh\necho "${FAKE_PREP_GPU:-NVIDIA H100 PCIe}"\n', encoding="utf-8")
    fake_smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(smi_bin_dir))

    monkeypatch.setenv("FAKE_PREP_GPU", "NVIDIA H100 PCIe")
    p_smi_h100 = svc_plan(RunSpec(model="ace2-era5", start="1979-01-01", steps=100), site_config_path=str(sf_gen))
    assert p_smi_h100.resources["time"] == "00:20:00"
    assert p_smi_h100.resources["walltime_gpu_factor"] == 1

    # 3b. Sealing check: preparing on a generic Slurm site with an A100 (`1x`, `00:20:00`), then running
    #     `verify_prepared_run_for_submit` in a GPU-less environment (`PATH=empty_bin`, no `nvidia-smi`)
    #     must reuse the sealed GPU decision (`1x`) rather than replanning at `4x` and failing digest verification!
    monkeypatch.setenv("FAKE_PREP_GPU", "NVIDIA A100-SXM4-80GB")
    out_sealed = runs_dir / "wt_sealed_a100"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "100",
                "--site-config",
                str(sf_gen),
                "--out",
                str(out_sealed),
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert "#SBATCH --time=00:20:00" in (out_sealed / "job.sbatch").read_text(encoding="utf-8")
    monkeypatch.setenv("PATH", str(empty_bin))
    verified_dir, verified_dig, _ = verify_prepared_run_for_submit(
        str(out_sealed),
        require_plan=True,
        playground_dir=str(pg_dir),
        site_config_path=str(sf_gen),
    )
    assert verified_dir == str(out_sealed) and verified_dig
    # Tampering `#SBATCH --time` after sealing must still fail `verify_prepared_run_for_submit`!
    orig_sbatch = (out_sealed / "job.sbatch").read_text(encoding="utf-8")
    (out_sealed / "job.sbatch").write_text(
        orig_sbatch.replace("#SBATCH --time=00:20:00", "#SBATCH --time=01:20:00"),
        encoding="utf-8",
    )
    with pytest.raises(ApprovalError):
        verify_prepared_run_for_submit(
            str(out_sealed),
            require_plan=True,
            playground_dir=str(pg_dir),
            site_config_path=str(sf_gen),
        )
    (out_sealed / "job.sbatch").write_text(orig_sbatch, encoding="utf-8")

    # 3c. Legacy pre-change `plan.json` (prepared before `walltime_gpu_factor` / `walltime_gpu_label` existed in
    #     `resources`): `verify_prepared_run_for_submit` on a GPU-less node (`PATH=empty_bin`) must use the
    #     historical 1x calculation and verify the exact legacy digest without replanning at 4x!
    out_legacy = runs_dir / "wt_legacy_1x"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "100",
                "--site-config",
                str(sf_a100),
                "--out",
                str(out_legacy),
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()
    # Rewrite `plan.json` + authoritative seal using the exact pre-change schema (`_legacy_omit_gpu_safety=True`) on `sf_gen`:
    legacy_spec = RunSpec(model="ace2-era5", start="1979-01-01", steps=100, out=str(out_legacy))
    legacy_resolved = svc_plan(
        legacy_spec,
        playground_dir=str(pg_dir),
        site_config_path=str(sf_gen),
        _sealed_gpu_safety=(1, "legacy"),
        _legacy_omit_gpu_safety=True,
    )
    assert "walltime_gpu_factor" not in legacy_resolved.resources
    assert "walltime_gpu_label" not in legacy_resolved.resources
    assert legacy_resolved.resources["time"] == "00:20:00"
    # Update `job.sbatch` and `aimip-manifest.json` for `sf_gen` (`gres=gpu:1`, `cpus_per_task=16`, `time=00:20:00`):
    (out_legacy / "job.sbatch").write_text(
        (out_sealed / "job.sbatch").read_text(encoding="utf-8").replace(str(out_sealed), str(out_legacy)),
        encoding="utf-8",
    )
    leg_man = json.loads((out_legacy / "aimip-manifest.json").read_text(encoding="utf-8"))
    leg_man["slurm"]["gres"] = "gpu:1"
    leg_man["slurm"]["cpus_per_task"] = 16
    leg_man["slurm"]["time"] = "00:20:00"
    (out_legacy / "aimip-manifest.json").write_text(json.dumps(leg_man, indent=2), encoding="utf-8")
    leg_hashes = {
        fn: sha256_file(str(out_legacy / fn))
        for fn in ("config.yaml", "job.sbatch", "aimip-manifest.json")
    }
    leg_doc = legacy_resolved.to_dict()
    leg_doc["artifact_hashes"] = dict(leg_hashes)
    (out_legacy / "plan.json").write_text(json.dumps(leg_doc, indent=2), encoding="utf-8")
    (out_legacy / "plan.json").chmod(0o644)
    record_sealed_prepared(
        digest=legacy_resolved.digest,
        run_dir=str(out_legacy),
        artifact_hashes=leg_hashes,
        site_config_path=str(sf_gen),
    )
    monkeypatch.setenv("PATH", str(empty_bin))
    leg_dir_ok, leg_dig_ok, _ = verify_prepared_run_for_submit(
        str(out_legacy),
        require_plan=True,
        playground_dir=str(pg_dir),
        site_config_path=str(sf_gen),
    )
    assert leg_dir_ok == str(out_legacy) and leg_dig_ok == legacy_resolved.digest

    monkeypatch.setenv("PATH", str(smi_bin_dir))
    monkeypatch.setenv("FAKE_PREP_GPU", "NVIDIA L40S")
    assert (
        main(
            [
                "plan",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "100",
                "--site-config",
                str(sf_gen),
            ]
        )
        == 0
    )
    plan_cap = capsys.readouterr()
    assert "NVIDIA L40S" in plan_cap.err and "multiplied by 4x to 01:20:00" in plan_cap.err and "--time" in plan_cap.err

    # 4. Capped at site `max_time`: when base 1x (`00:20:00`) fits inside `max_time` (`00:45:00`) and only the 4x
    #    multiplier hits the cap, print ONLY the unmeasured-GPU note (NOT the misleading "exceeds site max_time ... split" warning).
    monkeypatch.setenv("PATH", str(empty_bin))
    sf_capped = _write_site("gpu:l40s:1", max_time="00:45:00")
    p_cap = svc_plan(RunSpec(model="ace2-era5", start="1979-01-01", steps=100), site_config_path=str(sf_capped))
    assert p_cap.resources["time"] == "00:45:00"
    assert p_cap.resources["walltime_capped"] is True

    out_mult_cap = runs_dir / "wt_mult_capped"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "100",
                "--site-config",
                str(sf_capped),
                "--out",
                str(out_mult_cap),
                "--dry-run",
            ]
        )
        == 0
    )
    cap_mult = capsys.readouterr()
    assert "capped at site max_time 00:45:00" in cap_mult.err
    assert "exceeds site max_time" not in cap_mult.err
    assert "split long runs" not in cap_mult.err
    assert "job may stop before end" not in cap_mult.out

    # When even the 1x estimate exceeds `max_time` (`max_time="00:25:00"`, 30 model years -> ~3h30m on 1x A100),
    # the "exceeds site max_time ... split long runs" warning IS emitted!
    sf_true_cap = _write_site("gpu:a100_80:1", max_time="00:25:00")
    out_true_cap = runs_dir / "wt_true_capped"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "20000",
                "--site-config",
                str(sf_true_cap),
                "--out",
                str(out_true_cap),
                "--dry-run",
            ]
        )
        == 0
    )
    err_true_cap = capsys.readouterr().err
    assert "exceeds site max_time" in err_true_cap and "split long runs" in err_true_cap

    # 5. Built-in presets (`mn5.json` -> H100 1x, `levante.json` -> A100 1x, `lumi.json` -> MI250X 4x):
    mn5_raw = json.loads((REPO_ROOT / "install" / "presets" / "mn5.json").read_text(encoding="utf-8"))
    mn5_raw["sbatch"]["account"] = "acct"
    mn5_raw["run_root"] = str(runs_dir)
    sf_mn5 = tmp_path / "mn5_site.json"
    sf_mn5.write_text(json.dumps(mn5_raw), encoding="utf-8")
    mn5_cfg = SiteConfig.from_dict(mn5_raw)
    assert mn5_cfg.gpu_model == "h100"
    assert SiteConfig.from_dict(mn5_cfg.to_dict()).gpu_model == "h100"
    out_mn5 = runs_dir / "wt_mn5_default"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "100",
                "--site-config",
                str(sf_mn5),
                "--out",
                str(out_mn5),
                "--dry-run",
            ]
        )
        == 0
    )
    cap_mn5 = capsys.readouterr()
    assert "#SBATCH --time=00:20:00" in (out_mn5 / "job.sbatch").read_text(encoding="utf-8")
    assert "not in the measured timing set" not in cap_mn5.err
    assert "exceeds site max_time" not in cap_mn5.err

    lev_raw = json.loads((REPO_ROOT / "install" / "presets" / "levante.json").read_text(encoding="utf-8"))
    assert SiteConfig.from_dict(lev_raw).gpu_model == "a100"
    lumi_raw = json.loads((REPO_ROOT / "install" / "presets" / "lumi.json").read_text(encoding="utf-8"))
    lumi_raw["sbatch"]["account"] = "acct"
    lumi_raw["run_root"] = str(runs_dir)
    sf_lumi = tmp_path / "lumi_site.json"
    sf_lumi.write_text(json.dumps(lumi_raw), encoding="utf-8")
    p_lumi = svc_plan(RunSpec(model="ace2-era5", start="1979-01-01", steps=100), site_config_path=str(sf_lumi))
    assert p_lumi.resources["walltime_gpu_factor"] == 4
    assert p_lumi.resources["walltime_gpu_label"] == "mi250x"

    out_ovr = runs_dir / "wt_explicit_time"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "100",
                "--time",
                "00:35:00",
                "--site-config",
                str(sf_l40s),
                "--out",
                str(out_ovr),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "multiplied by 4x" not in capsys.readouterr().err
    assert "#SBATCH --time=00:35:00" in (out_ovr / "job.sbatch").read_text(encoding="utf-8")


def test_cbottle_incremental_monthly_output_and_timeout_status(
    tmp_path: pathlib.Path,
    allow_tmp_run_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `run_cbottle` flushes completed months as it goes so a mid-run timeout keeps finished months and `aimip status` reports progress."""
    import sys

    data_dir = tmp_path / "cb_inc_data"
    pg_dir = tmp_path / "cb_inc_pg"
    (pg_dir / "bin").mkdir(parents=True)
    (pg_dir / "bin" / "aimip").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    lock_files: dict[str, dict[str, Any]] = {}
    ckpt_shas: dict[str, str] = {}
    for idx, rel in enumerate(CBOTTLE_CHECKPOINT_REL_PATHS):
        p = data_dir / rel
        sha = _write_cbottle_ckpt_zip(p, seed_val=float(idx + 1))
        ckpt_shas[rel] = sha
        lock_files[rel] = {
            "size": p.stat().st_size,
            "sha256": sha,
            "source": {
                "kind": "hf",
                "repo": CBOTTLE_HF_REPO,
                "path": rel[len("models/cbottle-3d/") :],
                "revision": CBOTTLE_HF_REVISION,
            },
        }
    sst_p = data_dir / CBOTTLE_SST_REL_PATH
    sst_sha = _write_cbottle_sst_nc(sst_p)
    lock_files[CBOTTLE_SST_REL_PATH] = {
        "size": sst_p.stat().st_size,
        "sha256": sst_sha,
        "source": {
            "kind": "hf",
            "repo": CBOTTLE_HF_REPO,
            "path": "amip_midmonth_sst.nc",
            "revision": CBOTTLE_HF_REVISION,
        },
    }

    cb_entry = next(e for e in registry_entries(str(data_dir)) if e["name"] == "cbottle-3d")
    cb_entry = dict(cb_entry, checkpoint_sha256=ckpt_shas[CBOTTLE_CHECKPOINT_REL_PATHS[-1]])
    reg_file = data_dir / "registry.json"
    reg_file.write_text(json.dumps({"schema_version": 3, "generated_by": "test", "models": [cb_entry]}), encoding="utf-8")
    lock_file = tmp_path / "cb_inc.lock"
    lock_file.write_text(json.dumps({"schema_version": 1, "files": lock_files}), encoding="utf-8")

    runs_dir = allow_tmp_run_root / "cb_inc_runs"
    runs_dir.mkdir()
    site_file = pg_dir / "site.json"
    site_file.write_text(
        json.dumps(
            {
                "name": "levante",
                "scheduler": "slurm",
                "runtime": "native",
                "sbatch": {
                    "partition": "gpu",
                    "account": "acct",
                    "gres": "gpu:a100_80:1",
                    "cpus_per_task": 16,
                    "mem": "64G",
                    "max_time": "08:00:00",
                },
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    fake_emu_py = tmp_path / "fake_emu_py"
    fake_emu_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_emu_py.chmod(0o755)

    monkeypatch.setenv("AIMIP_PLAYGROUND", str(pg_dir))
    monkeypatch.setenv("AIMIP_DATA", str(data_dir))
    monkeypatch.setenv("AIMIP_REGISTRY", str(reg_file))
    monkeypatch.setenv("AIMIP_LOCK", str(lock_file))
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_file))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(runs_dir))
    monkeypatch.setenv("AIMIP_EMU_PYTHON", str(fake_emu_py))

    abort_in_march = {"enabled": False}

    class _FakeMoE:
        @classmethod
        def from_pretrained(cls, paths: list[str], sigmas: tuple[float, float]) -> _FakeMoE:
            for cp in paths:
                with zipfile.ZipFile(cp, "r") as zf_in:
                    with zf_in.open("net_state.pth") as nfh:
                        torch.load(nfh, map_location="cpu")
            return cls()

    class _FakeCBottle3D:
        VARIABLES = np.array(list(CBOTTLE_OUTPUT_VARS))

        def __init__(self, core: Any, sst_ds: Any, *, lat_lon: bool = True, seed: int = 0, batch_size: int = 4) -> None:
            self.seed = seed
            self.batch_size = batch_size

        def to(self, _device: str) -> _FakeCBottle3D:
            return self

        def __call__(self, times: list[Any], variables: list[str]) -> xr.DataArray:
            if abort_in_march["enabled"] and any(dt.month == 3 and dt.day >= 8 for dt in times):
                raise TimeoutError("simulated Slurm walltime expiry mid-March")
            rng = np.random.default_rng(int(self.seed) * 1009 + self.batch_size * 37)
            lat = np.linspace(90.0, -90.0, 9, dtype=np.float64)
            lon = np.linspace(0.0, 330.0, 12, dtype=np.float64)
            arr = np.zeros((len(times), len(variables), lat.size, lon.size), dtype=np.float32)
            noise = float(rng.normal(0.0, 0.25))
            for ti, dt in enumerate(times):
                for vi, vname in enumerate(variables):
                    arr[ti, vi] = np.float32((285.0 + dt.month + noise) if vname == "t2m" else (1.0 + vi * 0.1))
            return xr.DataArray(
                arr,
                dims=("time", "variable", "lat", "lon"),
                coords={"time": times, "variable": variables, "lat": lat, "lon": lon},
            )

    e2s_pkg = types.ModuleType("earth2studio")
    e2s_data_pkg = types.ModuleType("earth2studio.data")
    e2s_cb_pkg = types.ModuleType("earth2studio.data.cbottle")
    e2s_data_pkg.CBottle3D = _FakeCBottle3D  # type: ignore[attr-defined]
    e2s_cb_pkg.MixtureOfExpertsDenoiser = _FakeMoE  # type: ignore[attr-defined]
    e2s_pkg.data = e2s_data_pkg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "earth2studio", e2s_pkg)
    monkeypatch.setitem(sys.modules, "earth2studio.data", e2s_data_pkg)
    monkeypatch.setitem(sys.modules, "earth2studio.data.cbottle", e2s_cb_pkg)

    # Reference 2-month completed run (`1995-01`, `1995-02`) with seed=11
    prep_ref = svc_prepare(RunSpec(model="cbottle-3d", start="1995-01-01", length="2m", seed=11, name="cb-ref-2m"))
    job_ref = json.loads((pathlib.Path(prep_ref.run_dir) / "config.yaml").read_text(encoding="utf-8"))
    job_ref["device"] = "cpu"
    run_cbottle(prep_ref.run_dir, job_ref)
    ref_series = summarize_run(prep_ref.run_dir)["variables"]["t2m"]["series"]

    # Timed-out 3-month run (`1995-01`, `1995-02`, killed midway through `1995-03`)
    prep_to = svc_prepare(RunSpec(model="cbottle-3d", start="1995-01-01", length="3m", seed=11, name="cb-timeout-3m"))
    job_to = json.loads((pathlib.Path(prep_to.run_dir) / "config.yaml").read_text(encoding="utf-8"))
    job_to["device"] = "cpu"
    abort_in_march["enabled"] = True
    with pytest.raises(TimeoutError, match="mid-March"):
        run_cbottle(prep_to.run_dir, job_to)

    partial_nc = pathlib.Path(prep_to.run_dir) / "monthly_mean_predictions.nc"
    assert partial_nc.is_file()
    with xr.open_dataset(partial_nc, engine="netcdf4", decode_times=False) as ds_p:
        assert ds_p.attrs["Conventions"] == "CF-1.8"
        assert ds_p.attrs["seed_scheme"] == CBOTTLE_SEED_SCHEME
        assert int(ds_p.sizes["time"]) == 2

    partial_series = summarize_run(prep_to.run_dir)["variables"]["t2m"]["series"]
    assert [r["month"] for r in partial_series] == ["1995-01", "1995-02"]
    assert [r["counts"] for r in partial_series] == [31, 28]
    assert partial_series == ref_series

    # Simulate Slurm TIMEOUT state (job killed before writing `"finished"` in aimip-manifest.json) and check `aimip status`.
    empty_bin = tmp_path / "no_sacct_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    (pathlib.Path(prep_to.run_dir) / "slurm.jobid").write_text("54321\n", encoding="utf-8")
    (pathlib.Path(prep_to.run_dir) / "sacct.txt").write_text("54321|TIMEOUT|01:20:00|0:15\n", encoding="utf-8")

    capsys.readouterr()
    assert main(["status", "cb-timeout-3m"]) == 0
    st_txt = capsys.readouterr().out
    assert "State:         timeout" in st_txt
    assert "Progress:      2/3 month(s) written (through 1995-02)" in st_txt

    assert main(["status", "cb-timeout-3m", "--json"]) == 0
    st_json = parse_cli_json(capsys.readouterr().out)
    assert st_json["state"] == "timeout"
    assert st_json["artifacts"]["emu-progress.json"] is True
    assert st_json["progress"]["months_completed"] == 2
    assert st_json["progress"]["months_total"] == 3
    assert st_json["progress"]["last_month"] == "1995-02"

    # Boundary check: daily sampling from `1995-02-01` (28 days = 7 exact batches of 4),
    # followed by a timeout on the VERY FIRST March batch (`1995-03-01 .. 1995-03-04`) BEFORE any March
    # draw returns — February MUST already be flushed to `monthly_mean_predictions.nc` and `emu-progress.json`!
    abort_first_march_batch = {"enabled": True}
    orig_call = _FakeCBottle3D.__call__

    def _call_abort_march1(self: _FakeCBottle3D, times: list[Any], variables: list[str]) -> xr.DataArray:
        if abort_first_march_batch["enabled"] and any(dt.month == 3 for dt in times):
            raise TimeoutError("simulated timeout on first March batch (1995-03-01)")
        return orig_call(self, times, variables)

    monkeypatch.setattr(_FakeCBottle3D, "__call__", _call_abort_march1)
    abort_in_march["enabled"] = False
    prep_feb = svc_prepare(RunSpec(model="cbottle-3d", start="1995-02-01", steps=59, seed=17, name="cb-feb-boundary"))
    job_feb = json.loads((pathlib.Path(prep_feb.run_dir) / "config.yaml").read_text(encoding="utf-8"))
    job_feb["device"] = "cpu"
    with pytest.raises(TimeoutError, match="first March batch"):
        run_cbottle(prep_feb.run_dir, job_feb)

    feb_nc = pathlib.Path(prep_feb.run_dir) / "monthly_mean_predictions.nc"
    assert feb_nc.is_file()
    assert not list(pathlib.Path(prep_feb.run_dir).glob("monthly_mean_predictions.nc.*"))
    feb_series = summarize_run(prep_feb.run_dir)["variables"]["t2m"]["series"]
    assert [r["month"] for r in feb_series] == ["1995-02"]
    assert [r["counts"] for r in feb_series] == [28]
    feb_prog = json.loads((pathlib.Path(prep_feb.run_dir) / "emu-progress.json").read_text(encoding="utf-8"))
    assert feb_prog["months_completed"] == 1
    assert feb_prog["months_total"] == 2
    assert feb_prog["last_month"] == "1995-02"

    # Linear I/O + full multi-member parity check:
    # Compare a completed 2-member, 3-month `run_cbottle` file against `_write_cbottle_monthly_netcdf`
    # across EVERY variable, coordinate, `counts`, dimension size, and attribute, and verify `slabs_written == 6`!
    abort_first_march_batch["enabled"] = False
    captured_batches: dict[tuple[int, str], list[np.ndarray]] = {}
    active_member_tracker = {"idx": -1}
    orig_init = _FakeCBottle3D.__init__

    def _tracking_init(
        self: _FakeCBottle3D, core: Any, sst_ds: Any, *, lat_lon: bool = True, seed: int = 0, batch_size: int = 4
    ) -> None:
        active_member_tracker["idx"] += 1
        self._m_idx = active_member_tracker["idx"]  # type: ignore[attr-defined]
        orig_init(self, core, sst_ds, lat_lon=lat_lon, seed=seed, batch_size=batch_size)

    def _tracking_call(self: _FakeCBottle3D, times: list[Any], variables: list[str]) -> xr.DataArray:
        da = orig_call(self, times, variables)
        vals64 = np.asarray(da.values, dtype=np.float64)
        for j_i, dt_v in enumerate(times):
            ym_k = f"{dt_v.year:04d}-{dt_v.month:02d}"
            captured_batches.setdefault((self._m_idx, ym_k), []).append(vals64[j_i])  # type: ignore[attr-defined]
        return da

    monkeypatch.setattr(_FakeCBottle3D, "__init__", _tracking_init)
    monkeypatch.setattr(_FakeCBottle3D, "__call__", _tracking_call)

    prep_mm = svc_prepare(
        RunSpec(model="cbottle-3d", start="1995-01-01", length="3m", members=2, seed=23, name="cb-parity-2x3m")
    )
    job_mm = json.loads((pathlib.Path(prep_mm.run_dir) / "config.yaml").read_text(encoding="utf-8"))
    job_mm["device"] = "cpu"
    res_mm = run_cbottle(prep_mm.run_dir, job_mm)
    assert res_mm["slabs_written"] == 6  # Linear: 2 members * 3 months = 6 slabs (not quadratic 21!)
    assert isinstance(res_mm["flush_seconds"], float) and res_mm["flush_seconds"] >= 0.0

    inc_nc = pathlib.Path(prep_mm.run_dir) / "monthly_mean_predictions.nc"
    legacy_nc = tmp_path / "legacy_reference_monthly.nc"
    months_mm = ["1995-01", "1995-02", "1995-03"]
    ref_fields: dict[tuple[int, str], Any] = {}
    ref_counts: dict[tuple[int, str], int] = {}
    for (mi_k, ym_k), draws in captured_batches.items():
        stacked = np.stack(draws, axis=0)
        ref_fields[(mi_k, ym_k)] = np.mean(stacked, axis=0).astype(np.float32)
        ref_counts[(mi_k, ym_k)] = len(draws)

    # Take expected coordinates and global provenance attributes directly from the test fixture and pinned
    # cBottle metadata (NOT read back from `inc_nc`), so any coordinate or attribute regression is caught!
    lat_ref = np.linspace(90.0, -90.0, 9, dtype=np.float64)
    lon_ref = np.linspace(0.0, 330.0, 12, dtype=np.float64)
    expected_global_attrs = {
        "Conventions": "CF-1.8",
        "source": f"cBottle-3d ({CBOTTLE_CODE_REPO}@{CBOTTLE_CODE_COMMIT[:8]}, earth2studio@{CBOTTLE_E2S_COMMIT[:8]})",
        "weights_source": f"hf://{CBOTTLE_HF_REPO}@{CBOTTLE_HF_REVISION}",
        "sst_source_id": "PCMDI-AMIP-1-1-9",
        "sst_licence": CBOTTLE_DATA_LICENCE,
        "generator_semantics": (
            "conditional atmospheric state generator; adjacent days are independent diffusion draws "
            "conditioned only on (day_of_year, hour_of_day) and monthly mid-point SST (tosbcs)"
        ),
        "seed": 23,
        "seed_scheme": CBOTTLE_SEED_SCHEME,
        "batch_size": CBOTTLE_BATCH_SIZE,
        "cadence": CBOTTLE_DEFAULT_CADENCE,
        "date_order": CBOTTLE_DATE_ORDER,
    }

    _write_cbottle_monthly_netcdf(
        str(legacy_nc),
        var_names=list(CBOTTLE_OUTPUT_VARS),
        lat=lat_ref,
        lon=lon_ref,
        months=months_mm,
        monthly_fields=ref_fields,
        monthly_counts=ref_counts,
        n_members=2,
        attrs=expected_global_attrs,
    )

    with netCDF4.Dataset(str(inc_nc), "r") as ds_new, netCDF4.Dataset(str(legacy_nc), "r") as ds_old:
        assert ds_new.ncattrs() == ds_old.ncattrs()
        for ak in ds_old.ncattrs():
            assert ds_new.getncattr(ak) == ds_old.getncattr(ak)
        assert {dn: len(dv) for dn, dv in ds_new.dimensions.items()} == {
            dn: len(dv) for dn, dv in ds_old.dimensions.items()
        }
        # Deliberate dimension kind difference: `sample`, `lat`, `lon` remain fixed in both writers,
        # while `time` is unlimited in the incremental writer (matching `MonthlyWriter`) for O(1) per-month appends.
        for fixed_dim in ("sample", "lat", "lon"):
            assert ds_new.dimensions[fixed_dim].isunlimited() is False
            assert ds_old.dimensions[fixed_dim].isunlimited() is False
        assert ds_old.dimensions["time"].isunlimited() is False
        assert ds_new.dimensions["time"].isunlimited() is True
        assert list(ds_new.variables.keys()) == list(ds_old.variables.keys())
        for vname in ds_old.variables:
            vn = ds_new.variables[vname]
            vo = ds_old.variables[vname]
            assert vn.dimensions == vo.dimensions
            assert vn.dtype == vo.dtype
            assert vn.shape == vo.shape
            assert vn.ncattrs() == vo.ncattrs()
            for vk in vo.ncattrs():
                a_new, a_old = vn.getncattr(vk), vo.getncattr(vk)
                if isinstance(a_old, (float, np.floating)) and np.isnan(a_old):
                    assert np.isnan(a_new)
                else:
                    assert a_new == a_old
            np.testing.assert_array_equal(vn[:], vo[:])


def test_run_replace_terminal_runs_refusals_and_troubleshooting_docs(
    playground_env: dict[str, Any],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--replace` moves terminal runs to `<name>.replaced-<timestamp>`, refuses queued/running, and updates refusal/troubleshooting guidance."""
    fbin = tmp_path / "slurm_replace_bin"
    fbin.mkdir()
    next_jid_file = tmp_path / "next_jid.txt"
    next_jid_file.write_text("9001\n", encoding="utf-8")
    fake_sbatch = fbin / "sbatch"
    fake_sbatch.write_text(
        "#!/bin/sh\n"
        f'jid=$(cat "{next_jid_file}")\n'
        f'echo $((jid + 1)) > "{next_jid_file}"\n'
        'echo "$jid"\n',
        encoding="utf-8",
    )
    fake_sbatch.chmod(0o755)
    fake_squeue = fbin / "squeue"
    fake_squeue.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_squeue.chmod(0o755)
    sacct_table = tmp_path / "fake_sacct_table.txt"
    sacct_table.write_text("", encoding="utf-8")
    fake_sacct = fbin / "sacct"
    fake_sacct.write_text(
        "#!/bin/sh\n"
        'want_j=""\n'
        'while [ $# -gt 0 ]; do\n'
        '  case "$1" in\n'
        '    -j) want_j="$2"; shift 2;;\n'
        '    -j*) want_j="${1#-j}"; shift;;\n'
        '    *) shift;;\n'
        '  esac\n'
        'done\n'
        f'[ -f "{sacct_table}" ] || exit 0\n'
        f'awk -F"|" -v q="$want_j" \'BEGIN{{n=split(q,a,",")}} {{for(i=1;i<=n;i++) if(($1"")==(a[i]"") || index($1,a[i]".")==1) print}}\' "{sacct_table}"\n',
        encoding="utf-8",
    )
    fake_sacct.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fbin}:/usr/bin:/bin")
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "native")

    out_root: pathlib.Path = playground_env["default_out_root"]

    # 1. Prepare and submit `exp1`, then mark it as Slurm TIMEOUT (without `"finished"` in aimip-manifest.json).
    assert main(["run", "-m", "ace2-era5", "--start", "1979-01-01", "--steps", "4", "--name", "exp1", "--dry-run"]) == 0
    capsys.readouterr()
    assert main(["submit", "exp1"]) == 0
    capsys.readouterr()

    exp1_dir = out_root / "exp1"
    # Status JSON check: runs without `emu-progress.json` do NOT get `"emu-progress.json": False` in `artifacts`!
    st_exp1_initial = get_run_status(str(exp1_dir))
    assert "emu-progress.json" not in st_exp1_initial["artifacts"]

    sacct_table.write_text("9001|TIMEOUT|00:20:00|0:15\n", encoding="utf-8")
    (exp1_dir / "sacct.txt").write_text("9001|TIMEOUT|00:20:00|0:15\n", encoding="utf-8")
    (exp1_dir / "partial_marker.txt").write_text("keep-me\n", encoding="utf-8")

    # Without `--replace`: `run`, `submit`, and `cancel` all refuse and name `--replace`!
    assert main(["run", "-m", "ace2-era5", "--start", "1979-01-01", "--steps", "4", "--name", "exp1", "--dry-run"]) == 2
    err_run = capsys.readouterr().err
    assert "--replace" in err_run and "exp1.replaced-" in err_run and "timeout" in err_run

    assert main(["submit", "exp1"]) == 2
    err_sub = capsys.readouterr().err
    assert "already submitted" in err_sub and "--replace" in err_sub

    assert main(["cancel", "exp1"]) == 2
    err_can = capsys.readouterr().err
    assert "terminal state" in err_can and "--replace" in err_can

    # Invalid arguments with `--replace` fail BEFORE moving `exp1`!
    assert (
        main(["run", "-m", "ace2-era5", "--start", "BAD-DATE", "--steps", "4", "--name", "exp1", "--replace", "--dry-run"])
        == 2
    )
    capsys.readouterr()
    assert (exp1_dir / "partial_marker.txt").is_file()
    assert not list(out_root.glob("exp1.replaced-*"))

    # With `--replace`: old `exp1` is moved to `exp1.replaced-<timestamp>` (not deleted), new `exp1` prepares & submits!
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--time",
                "02:00:00",
                "--name",
                "exp1",
                "--replace",
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()
    replaced_dirs = sorted(out_root.glob("exp1.replaced-*"))
    assert len(replaced_dirs) == 1
    assert re.match(r"^exp1\.replaced-\d{8}T\d{6}Z$", replaced_dirs[0].name)
    assert (replaced_dirs[0] / "partial_marker.txt").read_text(encoding="utf-8") == "keep-me\n"
    assert not (exp1_dir / "partial_marker.txt").exists()
    assert not (exp1_dir / "slurm.jobid").exists()
    assert "#SBATCH --time=02:00:00" in (exp1_dir / "job.sbatch").read_text(encoding="utf-8")
    assert main(["submit", "exp1"]) == 0
    capsys.readouterr()

    # 2. Queued (`PENDING`), running (`RUNNING`), preempted (`PREEMPTED`), and requeued (`REQUEUED`) runs are refused!
    for active_state in ("PENDING", "RUNNING", "PREEMPTED", "REQUEUED"):
        sacct_table.write_text(f"9002|{active_state}|00:01:00|0:0\n", encoding="utf-8")
        (exp1_dir / "sacct.txt").write_text(f"9002|{active_state}|00:01:00|0:0\n", encoding="utf-8")
        assert (
            main(
                [
                    "run",
                    "-m",
                    "ace2-era5",
                    "--start",
                    "1979-01-01",
                    "--steps",
                    "4",
                    "--name",
                    "exp1",
                    "--replace",
                    "--dry-run",
                ]
            )
            == 2
        )
        err_act = capsys.readouterr().err
        assert "active or queued" in err_act
        assert len(list(out_root.glob("exp1.replaced-*"))) == 1

    # 2b. Unresolved Slurm state (`sacct` returns empty output OR only a finished step `9002.0` without allocation `9002`)
    #     is refused even if stale `sacct.txt` said TIMEOUT!
    for sacct_rows in ("", "9002.0|COMPLETED|00:05:00|0:0\n"):
        sacct_table.write_text(sacct_rows, encoding="utf-8")
        (exp1_dir / "sacct.txt").write_text("9002|TIMEOUT|00:20:00|0:15\n", encoding="utf-8")
        assert (
            main(
                [
                    "run",
                    "-m",
                    "ace2-era5",
                    "--start",
                    "1979-01-01",
                    "--steps",
                    "4",
                    "--name",
                    "exp1",
                    "--replace",
                    "--dry-run",
                ]
            )
            == 2
        )
        err_unres = capsys.readouterr().err
        assert "cannot be verified as terminal" in err_unres
        assert len(list(out_root.glob("exp1.replaced-*"))) == 1

    # 2c. Exact run-root boundary check: `--out <run_root> --replace` MUST be refused even if a terminal
    #     manifest sits at `<run_root>/aimip-manifest.json`, leaving `<run_root>` and its sibling runs untouched!
    root_manifest = out_root / "aimip-manifest.json"
    root_manifest.write_text(
        json.dumps({"schema_version": 2, "model": "ace2-era5", "finished": "2026-01-01T00:00:00Z", "rc": 0}),
        encoding="utf-8",
    )
    try:
        assert (
            main(
                [
                    "run",
                    "-m",
                    "ace2-era5",
                    "--start",
                    "1979-01-01",
                    "--steps",
                    "4",
                    "--out",
                    str(out_root),
                    "--replace",
                    "--dry-run",
                ]
            )
            == 2
        )
        err_root = capsys.readouterr().err
        assert "run root itself" in err_root
        assert out_root.is_dir() and exp1_dir.is_dir()
        assert not list(out_root.parent.glob(f"{out_root.name}.replaced-*"))
    finally:
        root_manifest.unlink(missing_ok=True)

    # 2d. Spin sibling check: a spin whose member 0 failed (`rc=1`) while member 1 is still `RUNNING`
    #     reports overall `state == 'failed'`, yet `--replace` MUST refuse until member 1 is also terminal!
    spin_dir = out_root / "spin_partial"
    m0_dir = spin_dir / "0"
    m1_dir = spin_dir / "1"
    m0_dir.mkdir(parents=True)
    m1_dir.mkdir(parents=True)
    spin_dir.chmod(0o755)
    m0_dir.chmod(0o755)
    m1_dir.chmod(0o755)
    (m0_dir / "aimip-manifest.json").write_text(
        json.dumps({"schema_version": 2, "model": "ace2-era5", "finished": "2026-01-01T00:05:00Z", "rc": 1}),
        encoding="utf-8",
    )
    (m0_dir / "aimip-manifest.json").chmod(0o644)
    (m1_dir / "aimip-manifest.json").write_text(
        json.dumps({"schema_version": 2, "model": "ace2-era5"}),
        encoding="utf-8",
    )
    (m1_dir / "aimip-manifest.json").chmod(0o644)
    (m1_dir / "slurm.jobid").write_text("9050\n", encoding="utf-8")
    (m1_dir / "slurm.jobid").chmod(0o644)
    (spin_dir / "spin-manifest.json").write_text(
        json.dumps(
            {
                "model": "ace2-era5",
                "mode": "submit",
                "target_time": "1979-01-02T00:00:00",
                "members": [
                    {"experiment_dir": str(m0_dir), "from_time": "1979-01-01T00:00:00", "steps": 4},
                    {"experiment_dir": str(m1_dir), "from_time": "1979-01-01T00:00:00", "steps": 4},
                ],
            }
        ),
        encoding="utf-8",
    )
    (spin_dir / "spin-manifest.json").chmod(0o644)
    sacct_table.write_text("9050|RUNNING|00:03:00|0:0\n", encoding="utf-8")
    assert get_run_status(str(spin_dir))["state"] == "failed"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--name",
                "spin_partial",
                "--replace",
                "--dry-run",
            ]
        )
        == 2
    )
    err_spin = capsys.readouterr().err
    assert "member 1" in err_spin
    assert not list(out_root.glob("spin_partial.replaced-*"))

    # Once member 1 also reaches a terminal Slurm state (`CANCELLED`), `--replace` succeeds!
    sacct_table.write_text("9050|CANCELLED|00:04:00|0:15\n", encoding="utf-8")
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--name",
                "spin_partial",
                "--replace",
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(list(out_root.glob("spin_partial.replaced-*"))) == 1

    # 2e. Local container runs: launch-host verification, cancel-requested refusal wording, dead local PID,
    #     and normally finished local container run (`finished` in manifest with `local.pid` still on disk and no marker):
    monkeypatch.setenv("AIMIP_HOST_NODE", "node-alpha")
    assert current_local_host() == "node-alpha"
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "a" * 64)
    assert main(["run", "-m", "ace2-era5", "--start", "1979-01-01", "--steps", "4", "--name", "loc_cont", "--dry-run"]) == 0
    capsys.readouterr()
    loc_dir = out_root / "loc_cont"
    (loc_dir / "local.pid").write_text("42424\n", encoding="utf-8")
    (loc_dir / "local.pid").chmod(0o644)
    (loc_dir / "submit-intent.json").write_text(
        json.dumps(
            {
                "state": "submitted_local",
                "run_dir": str(loc_dir),
                "local_host": "node-alpha",
                "local_pid": 42424,
                "local_pgid": 42424,
                "local_start_id": "proc:111",
            }
        ),
        encoding="utf-8",
    )
    (loc_dir / "submit-intent.json").chmod(0o644)
    (loc_dir / "cancel-requested.txt").write_text("pid=42424 pgid=42424 requested_by=test\n", encoding="utf-8")
    (loc_dir / "cancel-requested.txt").chmod(0o644)

    # Before `local-exited.txt` is written (still terminating on host): refuses WITHOUT telling user to run `aimip cancel` again!
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--name",
                "loc_cont",
                "--replace",
                "--dry-run",
            ]
        )
        == 2
    )
    err_canc = capsys.readouterr().err
    assert "cancellation was already requested" in err_canc
    assert "aimip cancel" not in err_canc

    # Checking from a DIFFERENT host (`node-beta`) refuses with a clear cross-host message (even with a forged marker for `node-beta`)!
    monkeypatch.setenv("AIMIP_HOST_NODE", "node-beta")
    (loc_dir / "local-exited.txt").write_text("pid=42424 host=node-beta reason=not_found\n", encoding="utf-8")
    (loc_dir / "local-exited.txt").chmod(0o644)
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--name",
                "loc_cont",
                "--replace",
                "--dry-run",
            ]
        )
        == 2
    )
    err_diff_host = capsys.readouterr().err
    assert "node-alpha" in err_diff_host and "node-beta" in err_diff_host

    # Back on the launch host (`node-alpha`), once the launch host wrapper records `local-exited.txt`,
    # `status` reports `cancelled` and `--replace` succeeds!
    monkeypatch.setenv("AIMIP_HOST_NODE", "node-alpha")
    (loc_dir / "local-exited.txt").write_text("pid=42424 host=node-alpha reason=not_found\n", encoding="utf-8")
    (loc_dir / "local-exited.txt").chmod(0o644)
    assert get_run_status(str(loc_dir))["state"] == "cancelled"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--name",
                "loc_cont",
                "--replace",
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(list(out_root.glob("loc_cont.replaced-*"))) == 1

    # 2f. Local container run that ended normally (`finished` and `rc` in manifest, `local.pid` still on disk,
    #     and NO `local-exited.txt` marker): without `--replace` it refuses as `completed` (NOT `running`),
    #     and with `--replace` it archives cleanly!
    (loc_dir / "local.pid").write_text("42425\n", encoding="utf-8")
    (loc_dir / "local.pid").chmod(0o644)
    loc_man = json.loads((loc_dir / "aimip-manifest.json").read_text(encoding="utf-8"))
    loc_man["finished"] = "2026-01-02T00:05:00Z"
    loc_man["rc"] = 0
    (loc_dir / "aimip-manifest.json").write_text(json.dumps(loc_man, indent=2), encoding="utf-8")
    (loc_dir / "aimip-manifest.json").chmod(0o644)
    assert not (loc_dir / "local-exited.txt").exists()

    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--name",
                "loc_cont",
                "--dry-run",
            ]
        )
        == 2
    )
    err_fin_norep = capsys.readouterr().err
    assert "completed" in err_fin_norep and "--replace" in err_fin_norep
    assert "Cancel it first" not in err_fin_norep

    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--name",
                "loc_cont",
                "--replace",
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(list(out_root.glob("loc_cont.replaced-*"))) == 2
    monkeypatch.setenv("AIMIP_IMAGE_SHA", "native")
    monkeypatch.delenv("AIMIP_HOST_NODE", raising=False)

    # 3. Unsubmitted `prepared` run refuses `--replace` (only terminal runs may be replaced).
    assert main(["run", "-m", "ace2-era5", "--start", "1979-01-01", "--steps", "4", "--name", "unsub", "--dry-run"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4",
                "--name",
                "unsub",
                "--replace",
                "--dry-run",
            ]
        )
        == 2
    )
    assert "not been started yet" in capsys.readouterr().err

    # 4. Troubleshooting guide documents `--replace` and `<name>.replaced-<timestamp>`.
    ts_doc = (REPO_ROOT / "docs" / "troubleshooting.md").read_text(encoding="utf-8")
    assert "--replace" in ts_doc and ".replaced-<timestamp>" in ts_doc


def test_fetch_and_autofetch_print_download_size_summary_before_downloading(
    tmp_path: pathlib.Path,
    allow_tmp_run_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `aimip fetch` and first-use `aimip run` print `will download N files, X GiB (Y GiB already present)` before downloading."""
    import aimip.setup_data as setup_data_mod

    yc = SetupYearConfig(som_years=(2032, 2033), hiro_native_years=(2014, 2015))
    monkeypatch.setattr(setup_data_mod, "SetupYearConfig", lambda: yc)
    catalog = build_artifact_catalog(years=yc)

    hf_store = tmp_path / "hf_store"
    lock_files: dict[str, dict[str, Any]] = {}
    som_specs = [(rel, sp) for rel, sp in catalog.items() if "ace2-som" in sp.models_needed]
    assert len(som_specs) == 8

    for idx, (rel_p, sp) in enumerate(som_specs):
        assert sp.hf_repo and sp.hf_path
        src_p = hf_store / sp.hf_repo / sp.hf_path
        src_p.parent.mkdir(parents=True, exist_ok=True)
        # Use ~20 MiB payloads on two files so GiB totals are distinct non-zero values (`0.04 GiB`, `0.02 GiB`).
        payload = (bytes([65 + idx]) * (20 * 1024 * 1024)) if idx < 2 else f"som-{idx}-{rel_p}\n".encode("utf-8")
        src_p.write_bytes(payload)
        lock_files[rel_p] = {
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "role": sp.role,
            "models": list(sp.models_output),
            "source": sp.default_source_dict(zenodo_md5=hashlib.md5(payload).hexdigest()),
        }

    lock_path = tmp_path / "size_summary.lock"
    lock_path.write_text(json.dumps({"schema_version": 1, "files": lock_files}), encoding="utf-8")

    total_bytes = sum(int(v["size"]) for v in lock_files.values())
    total_gib = f"{total_bytes / (1024 ** 3):.2f} GiB"

    buf = io.StringIO()
    stream_at_first_dl: list[str] = []

    def _recording_hf(*, repo: str, path_in_repo: str, revision: str, dst_path: str, hf_home: str, **_kw: Any) -> str:
        if not stream_at_first_dl:
            stream_at_first_dl.append(buf.getvalue())
        src = hf_store / repo / path_in_repo
        dst = pathlib.Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        return dst_path

    # 1. Fresh directory: message appears in stream BEFORE the first download callback runs!
    data_fresh = tmp_path / "data_fresh"
    pg_dir = tmp_path / "pg_sz"
    (pg_dir / "bin").mkdir(parents=True)
    (pg_dir / "bin" / "aimip").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fetch_model(
        "ace2-som",
        dest_dir=str(data_fresh),
        playground_dir=str(pg_dir),
        lock_path=str(lock_path),
        hf_downloader=_recording_hf,
        progress_stream=buf,
    )
    assert len(stream_at_first_dl) == 1
    assert f"will download 8 files, {total_gib} (0.00 GiB already present)" in stream_at_first_dl[0]

    # 2. Partial directory (remove 1 of the two 20 MiB files + 1 small file -> 2 missing, 6 already present):
    removed_rels = [som_specs[0][0], som_specs[2][0]]
    for rr in removed_rels:
        (data_fresh / rr).unlink()
    missing_b = sum(int(lock_files[rr]["size"]) for rr in removed_rels)
    present_b = total_bytes - missing_b
    buf2 = io.StringIO()
    stream_at_partial_dl: list[str] = []

    def _recording_hf2(*, repo: str, path_in_repo: str, revision: str, dst_path: str, hf_home: str, **_kw: Any) -> str:
        if not stream_at_partial_dl:
            stream_at_partial_dl.append(buf2.getvalue())
        src = hf_store / repo / path_in_repo
        dst = pathlib.Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        return dst_path

    fetch_model(
        "ace2-som",
        dest_dir=str(data_fresh),
        playground_dir=str(pg_dir),
        lock_path=str(lock_path),
        hf_downloader=_recording_hf2,
        progress_stream=buf2,
    )
    assert len(stream_at_partial_dl) == 1
    assert (
        f"will download 2 files, {missing_b / (1024 ** 3):.2f} GiB ({present_b / (1024 ** 3):.2f} GiB already present)"
        in stream_at_partial_dl[0]
    )

    # 3. All files present: reports `will download 0 files, 0.00 GiB (<total> already present)`.
    buf3 = io.StringIO()
    fetch_model(
        "ace2-som",
        dest_dir=str(data_fresh),
        playground_dir=str(pg_dir),
        lock_path=str(lock_path),
        hf_downloader=_recording_hf2,
        progress_stream=buf3,
    )
    assert f"will download 0 files, 0.00 GiB ({total_gib} already present)" in buf3.getvalue()

    # 4. First-use download via `aimip run` prints the same summary to stderr before downloading.
    data_auto = tmp_path / "data_auto"
    runs_dir = allow_tmp_run_root / "auto_sz_runs"
    runs_dir.mkdir()
    site_file = pg_dir / "site.json"
    site_file.write_text(
        json.dumps(
            {
                "name": "levante",
                "scheduler": "slurm",
                "runtime": "native",
                "sbatch": {
                    "partition": "gpu",
                    "account": "acct",
                    "gres": "gpu:a100_80:1",
                    "cpus_per_task": 16,
                    "mem": "64G",
                    "max_time": "08:00:00",
                },
                "run_root": str(runs_dir),
                "extra_ro_binds": [],
                "gpu_check": "nvidia-smi",
            }
        ),
        encoding="utf-8",
    )
    # Write a real IC netCDF into hf_store so `aimip run` IC inspection succeeds after first-use fetch!
    from conftest import write_fake_ic_netcdf

    ic_rels = [r for r, _ in som_specs if "/ic/" in r]
    for ic_r in ic_rels:
        ic_sp = catalog[ic_r]
        assert ic_sp.hf_repo and ic_sp.hf_path
        ic_src = hf_store / ic_sp.hf_repo / ic_sp.hf_path
        write_fake_ic_netcdf(
            ic_src,
            ["2032-01-01T00:00:00"],
            calendar="proleptic_gregorian",
            spatial_dims=("lat", "lon"),
        )
        raw_ic = ic_src.read_bytes()
        lock_files[ic_r]["size"] = len(raw_ic)
        lock_files[ic_r]["sha256"] = hashlib.sha256(raw_ic).hexdigest()
    lock_path.write_text(json.dumps({"schema_version": 1, "files": lock_files}), encoding="utf-8")
    auto_total_gib = f"{sum(int(v['size']) for v in lock_files.values()) / (1024 ** 3):.2f} GiB"

    monkeypatch.setenv("AIMIP_PLAYGROUND", str(pg_dir))
    monkeypatch.setenv("AIMIP_DATA", str(data_auto))
    monkeypatch.setenv("AIMIP_LOCK", str(lock_path))
    monkeypatch.setenv("AIMIP_SITE_CONFIG", str(site_file))
    monkeypatch.setenv("AIMIP_DEFAULT_OUT_ROOT", str(runs_dir))
    monkeypatch.setenv("AIMIP_HF_MIRROR", f"file://{hf_store}")
    monkeypatch.delenv("AIMIP_REGISTRY", raising=False)

    assert (
        main(
            [
                "run",
                "-m",
                "ace2-som",
                "--start",
                "2032-01-01T00:00:00",
                "--steps",
                "4",
                "--forcing-set",
                "1xCO2",
                "--name",
                "som-autofetch",
                "--dry-run",
            ]
        )
        == 0
    )
    err_auto = capsys.readouterr().err
    assert f"will download 8 files, {auto_total_gib} (0.00 GiB already present)" in err_auto

    # 5. Archive transfer accounting: with `md-1.5` forcing + ICs already cached on disk and
    #    the 63,744,574-byte GitHub code+weights archive missing, `fetch_model("md-1.5", ...)` MUST report
    #    `will download 1 files, 0.06 GiB (...)` BEFORE downloading the archive (never `0 files`)!
    md_data = tmp_path / "md15_archive_sz_data"
    md_lock_files: dict[str, dict[str, Any]] = {}
    md_specs = [(rel, sp) for rel, sp in catalog.items() if "md-1.5" in sp.models_needed]
    cached_hf_bytes = 0
    for idx, (rel_p, sp) in enumerate(md_specs):
        if sp.source_kind in ("hf", "zenodo", "url"):
            payload = f"md15-input-{idx}-{rel_p}\n".encode("utf-8")
            dst_f = md_data / rel_p
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            dst_f.write_bytes(payload)
            cached_hf_bytes += len(payload)
            md_lock_files[rel_p] = {
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "role": sp.role,
                "models": list(sp.models_output),
                "source": sp.default_source_dict(zenodo_md5=hashlib.md5(payload).hexdigest()),
            }
        elif sp.source_kind == "github_archive":
            want_sha = (
                MD15_CONFIG_SHA256
                if rel_p == MD15_CONFIG_REL_PATH
                else (MD15_WEIGHTS_SHA256 if rel_p == MD15_WEIGHTS_REL_PATH else MD15_STATS_SHA256)
            )
            md_lock_files[rel_p] = {
                "size": 16,
                "sha256": want_sha,
                "role": sp.role,
                "models": list(sp.models_output),
                "source": sp.default_source_dict(),
            }

    md_lock_path = tmp_path / "md15_sz.lock"
    md_lock_path.write_text(json.dumps({"schema_version": 1, "files": md_lock_files}), encoding="utf-8")
    md_buf = io.StringIO()
    md_stream_before_archive: list[str] = []

    def _sentinel_md15_fetcher(dest_dir: str, *, progress_stream: Any = None, **_kw: Any) -> dict[str, Any]:
        md_stream_before_archive.append(md_buf.getvalue())
        raise RuntimeError("stop-after-headline-check")

    with pytest.raises(RuntimeError, match="stop-after-headline-check"):
        fetch_model(
            "md-1.5",
            dest_dir=str(md_data),
            playground_dir=str(pg_dir),
            lock_path=str(md_lock_path),
            md15_code_fetcher=_sentinel_md15_fetcher,
            progress_stream=md_buf,
        )
    assert len(md_stream_before_archive) == 1
    exp_md_gib = f"{MD15_GITHUB_ARCHIVE_SIZE / (1024 ** 3):.2f} GiB"
    exp_cached_gib = f"{cached_hf_bytes / (1024 ** 3):.2f} GiB"
    assert (
        f"aimip fetch: [md-1.5] will download 1 files, {exp_md_gib} ({exp_cached_gib} already present)"
        in md_stream_before_archive[0]
    )
    assert f"{MD15_GITHUB_ARCHIVE_SIZE} B" in md_stream_before_archive[0]

    # 6. Unknown size in lock: pending file with `size: None` prints `size unknown for 1 file(s)`!
    unk_data = tmp_path / "unk_sz_data"
    unk_lock_files = json.loads(json.dumps(lock_files))
    first_som_rel = som_specs[0][0]
    for r_k in list(unk_lock_files.keys()):
        if r_k != first_som_rel:
            src_sp = catalog[r_k]
            assert src_sp.hf_repo and src_sp.hf_path
            dst_p = unk_data / r_k
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            dst_p.write_bytes((hf_store / src_sp.hf_repo / src_sp.hf_path).read_bytes())
    unk_lock_files[first_som_rel]["size"] = None
    unk_lock_path = tmp_path / "unk_sz.lock"
    unk_lock_path.write_text(json.dumps({"schema_version": 1, "files": unk_lock_files}), encoding="utf-8")
    unk_buf = io.StringIO()

    def _sentinel_hf_unk(**_kw: Any) -> str:
        raise RuntimeError("stop-unk-check")

    with pytest.raises(RuntimeError, match="stop-unk-check"):
        fetch_model(
            "ace2-som",
            dest_dir=str(unk_data),
            playground_dir=str(pg_dir),
            lock_path=str(unk_lock_path),
            hf_downloader=_sentinel_hf_unk,
            progress_stream=unk_buf,
        )
    assert "will download 1 files, 0.00 GiB, size unknown for 1 file(s)" in unk_buf.getvalue()


def test_mn5_lumi_max_time_and_gpus_per_node_inference_submission_gate(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    playground_env: dict[str, Any],
) -> None:
    """mn5/lumi presets allow multi-hour jobs (>30m) and --gpus-per-node / --gpus pass prepare + check_job_script."""
    from aimip.submit import check_job_script

    for preset_file in ("mn5.json", "lumi.json"):
        raw = json.loads((REPO_ROOT / "install" / "presets" / preset_file).read_text(encoding="utf-8"))
        assert raw["sbatch"]["max_time"] == "72:00:00"

    lumi_raw = json.loads((REPO_ROOT / "install" / "presets" / "lumi.json").read_text(encoding="utf-8"))
    lumi_raw["sbatch"]["account"] = "project_465000001"
    lumi_raw["run_root"] = str(playground_env["runs_dir"])
    sf = tmp_path / "lumi_gpn.json"
    sf.write_text(json.dumps(lumi_raw), encoding="utf-8")

    out_dir = playground_env["runs_dir"] / "lumi_gpn_run"
    assert (
        main(
            [
                "run",
                "-m",
                "ace2-era5",
                "--start",
                "1979-01-01",
                "--steps",
                "4000",
                "--site-config",
                str(sf),
                "--out",
                str(out_dir),
                "--dry-run",
            ]
        )
        == 0
    )
    capsys.readouterr()
    sbatch_text = (out_dir / "job.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --gpus-per-node=1\n" in sbatch_text
    assert "#SBATCH --gres=" not in sbatch_text
    assert "#SBATCH --time=00:30:00" not in sbatch_text
    check_job_script(str(out_dir / "job.sbatch"), str(out_dir), str(playground_env["playground_dir"]))

    assert main(["plan", "-m", "ace2-era5", "--start", "1979-01-01", "--steps", "4", "--site-config", str(sf)]) == 0
    lumi_card = capsys.readouterr().out
    assert "gpus-per-node=1" in lumi_card
    assert "gres=<none>" not in lumi_card

    assert main(["plan", "-m", "ace2-era5", "--start", "1979-01-01", "--steps", "4", "--gpus-per-node", "2"]) == 0
    gpn_card = capsys.readouterr().out
    assert "gpus-per-node=2" in gpn_card
    assert "gres=<none>" not in gpn_card

