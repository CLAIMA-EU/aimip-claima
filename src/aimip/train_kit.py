"""Build an offline, single-model Slurm smoke kit on the connected staging host."""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from typing import BinaryIO
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import __version__
from .errors import ConfigError, RegistryError
from .registry import resolve_data_dir
from .train_plan import TRAIN_MODELS, load_train_model

_SITES = {"lumi": "2.9.1+rocm6.4", "mn5": "2.14.0+cu130"}


class _HashedReader:
    """Hash exactly the bytes tar writes, including multi-GB checkpoints."""

    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size: int) -> bytes:
        chunk = self.stream.read(size)
        self.hash.update(chunk)
        return chunk


def _source(site: str, source: str | None) -> Path:
    candidates = [Path(source)] if source else [Path.cwd(), Path(__file__).resolve().parents[2], Path("/opt/aimip/src")]
    if not source and os.environ.get("AIMIP_HOME"):
        candidates.insert(0, Path(os.environ["AIMIP_HOME"]) / "share/train-kit")
    for root in candidates:
        required = ("install/train-native.sh", "install/train-wheels.sh", "install/train-partner.sh",
                    "install/install-native.sh", f"install/presets/{site}.json", "container/constraints.txt",
                    "container/VERSION")
        if all((root / name).is_file() for name in required):
            if (root / "container/VERSION").read_text().strip() == __version__:
                return root.resolve()
    raise ConfigError("Pass --source <matching aimip-claima checkout> to supply the native installer.")


def _wheel_closure(site: str, root: Path, tmp: Path, wheelhouse: str | None) -> list[Path]:
    if sys.platform != "linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        raise ConfigError("Build the kit on CPython 3.12, Linux x86_64 so the resolver selects partner wheels.")
    wheels = Path(wheelhouse).resolve() if wheelhouse else tmp / "wheels"
    if not wheelhouse:
        # Build the AIMIP wheel from the public package files only. pip must never
        # discover local setup hooks, untracked modules or build leftovers.
        clean = tmp / "source"
        clean.mkdir()
        shutil.copyfile(root / "pyproject.toml", clean / "pyproject.toml")
        shutil.copyfile(root / "LICENSE", clean / "LICENSE")
        if (root / ".git").exists():
            cmd = ["git", "-C", str(root), "ls-files", "-z", "--", "src/aimip"]
            paths = [Path(os.fsdecode(p)) for p in subprocess.check_output(cmd).split(b"\0") if p]
            for rel in paths:
                src = root / rel
                if src.is_symlink() or not src.resolve().is_relative_to(root) or not src.is_file():
                    raise ConfigError(f"Expected a regular source file: {rel}")
                dst = clean / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        else:
            # Installed images may carry a source export without .git. Use the
            # distribution's file inventory instead of walking an unpacked tree.
            from importlib.metadata import distribution

            dist = distribution("aimip")
            for item in dist.files or ():
                if item.parts[0] == "aimip" and "__pycache__" not in item.parts:
                    dst = clean / "src" / item
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(dist.locate_file(item), dst)
        subprocess.run(["bash", str(root / "install/train-wheels.sh"), site, sys.executable, str(wheels), str(clean)],
                       check=True, stdout=sys.stderr)
    # Only archive wheels actually selected by a fresh, offline resolver. This
    # also catches an incomplete closure, wrong architecture or wrong backend.
    report = tmp / "resolved.json"
    cmd = [sys.executable, "-I", "-m", "pip", "install", "--disable-pip-version-check", "--dry-run",
           "--ignore-installed", "--no-index", "--only-binary=:all:", "--find-links", str(wheels),
           "-c", str(root / "container/constraints.txt"), "--report", str(report),
           f"aimip=={__version__}", "fme==2026.5.1", f"torch=={_SITES[site]}"]
    subprocess.run(cmd, check=True, stdout=sys.stderr)
    selected = []
    aimip_checked = False
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot read the pip installation report: {exc}") from exc
    rows = payload.get("install") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ConfigError("Invalid pip installation report: expected an install list.")
    for index, item in enumerate(rows):
        download = item.get("download_info") if isinstance(item, dict) else None
        location = download.get("url") if isinstance(download, dict) else None
        if not isinstance(location, str) or not location:
            raise ConfigError(f"Invalid pip installation report: install[{index}] requires download_info.url.")
        url = urlsplit(location)
        path = Path(unquote(url.path))
        if url.scheme != "file" or url.netloc or path.resolve().parent != wheels.resolve() or path.suffix != ".whl":
            raise ConfigError("Wheel resolution referenced a file outside the partner wheelhouse.")
        metadata = item.get("metadata")
        name = metadata.get("name") if isinstance(metadata, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"Invalid pip installation report: install[{index}] requires metadata.name.")
        if name.lower() == "aimip":
            with zipfile.ZipFile(path) as wheel:
                # Development commits can share a version. Verify the actual installed
                # code and registry before distributing an externally staged wheel.
                package = Path(__file__).parent
                for src in sorted(package.rglob("*")):
                    if src.is_file() and src.suffix in {".py", ".json", ".lock", ".js", ".css", ".html"}:
                        member = "aimip/" + src.relative_to(package).as_posix()
                        if member not in wheel.namelist() or wheel.read(member) != src.read_bytes():
                            raise ConfigError(f"Partner wheel differs from this installation: {member}")
            aimip_checked = True
        selected.append(path)
    if not aimip_checked:
        raise ConfigError("The resolved wheelhouse is missing the AIMIP package.")
    return sorted(selected)


def make_kit(site: str, out: str, *, source: str | None = None, model: str = "ace2-era5",
             wheelhouse: str | None = None) -> dict[str, str]:
    if site not in _SITES or model not in TRAIN_MODELS:
        raise ConfigError("Select site mn5 or lumi and a supported fme training model.")
    root = _source(site, source)
    data = resolve_data_dir()
    if not data:
        raise ConfigError(f"Stage the model with aimip fetch -m {model} and set AIMIP_DATA.")
    pkg = Path(__file__).parent
    try:
        spec, entry = load_train_model(model, registry_path=str(pkg / "registry.default.json"), data_dir=data)
    except RegistryError as exc:
        raise ConfigError(f"Invalid packaged kit registry for {model}: {exc}", field="model") from exc
    if spec.family != "fme" or spec.fme_module != "fme.ace.inference" or spec.fme_version != "2026.5.1":
        raise ConfigError(f"Packaged kit entry for {model} requires an uncoupled fme 2026.5.1 model.")
    pins = json.loads((pkg / "aimip.lock").read_text())["files"]
    # Advertise exactly the shipped window in the kit's private data registry.
    # All three files retain their canonical relative paths and original pins.
    forcing = entry["forcing_sets"][0].copy()
    ic = (forcing.get("ic_files") or entry["ic_files"])[0]
    first, last = forcing["window"]
    year = first[:4]
    directory = forcing["dir"].removeprefix("${DATA}/")
    candidates = [f"{directory}/{stem}{year}.nc" for stem in ("forcing_", "")]
    years = [path for path in candidates if path in spec.required_files]
    if len(years) != 1:
        raise ConfigError(f"{model} requires one registered forcing file for {year} in {directory}.")
    assets = [entry["checkpoint"].removeprefix("${DATA}/"), ic.removeprefix("${DATA}/"), years[0]]
    if not set(assets).issubset(spec.required_files):
        raise ConfigError(f"{model} has no locked single-year smoke layout.")
    forcing["window"] = [first, min(last, year + "-12-31T18:00:00")]
    if forcing.get("ic_files"):
        forcing["ic_files"] = [ic]
    ic_hashes = entry.get("ic_sha256")
    if not isinstance(ic_hashes, dict) or not ic_hashes.get(ic):
        raise ConfigError(f"Packaged registry for {model} lacks ic_sha256 for {ic}.")
    entry.update(ic_files=[ic], ic_sha256={ic: ic_hashes[ic]}, forcing_sets=[forcing],
                 required_files=assets)
    for rel in assets:
        if not (Path(data) / rel).is_file() or not pins.get(rel, {}).get("sha256"):
            raise ConfigError(f"Missing locked input {rel}. Stage aimip fetch -m {model} before building the kit.")
    dest = Path(out).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / f"aimip-train-{site}-{model}.tar.gz"
    if archive.exists():
        raise ConfigError(f"Kit already exists: {archive}")
    with tempfile.TemporaryDirectory(dir=dest, prefix=".kit-") as private:
        tmp = Path(private)
        try:
            wheels = _wheel_closure(site, root, tmp, wheelhouse)
        except (subprocess.CalledProcessError, OSError, zipfile.BadZipFile) as exc:
            raise ConfigError(f"Partner wheel preparation failed: {exc}") from exc
        files = {f"wheels/{p.name}": p for p in wheels}
        files.update({f"data/{rel}": Path(data) / rel for rel in assets})
        for rel in ("install/install-native.sh", "install/train-native.sh", "install/train-wheels.sh",
                    "install/presets/lumi.json", "install/presets/mn5.json", "container/VERSION",
                    "container/constraints.txt", "pyproject.toml", "LICENSE", "THIRD_PARTY.md",
                    "THIRD_PARTY-PACKAGES.md"):
            files[rel] = root / rel
        files["train-site.json"] = pkg / "train_presets" / f"{site}.json"
        files["install/train-partner.sh"] = root / "install/train-partner.sh"
        files["RUN-ME.sh"] = root / "install/train-partner.sh"
        registry = tmp / "smoke-registry.json"
        registry.write_text(json.dumps({"schema_version": 3, "models": [entry]}, indent=2) + "\n")
        files["smoke-registry.json"] = registry
        metadata = tmp / "kit.json"
        metadata.write_text(json.dumps({"site": site, "model": model, "aimip": __version__}) + "\n")
        files["kit.json"] = metadata
        checksums = []
        with tarfile.open(tmp / "kit.tar.gz", "w:gz", compresslevel=1, format=tarfile.PAX_FORMAT) as tar:
            for name, src in sorted(files.items()):
                with src.open("rb") as stream:
                    reader = _HashedReader(stream)
                    info = tarfile.TarInfo(name)
                    info.mode = 0o755 if name.endswith(".sh") else 0o644
                    info.size = os.fstat(stream.fileno()).st_size
                    tar.addfile(info, reader)
                    digest = reader.hash.hexdigest()
                    if name.startswith("data/") and digest != pins[name[5:]]["sha256"]:
                        raise ConfigError(f"Data differs from the published lock: {name}")
                checksums.append(f"{digest}  {name}\n")
            payload = "".join(checksums).encode()
            info = tarfile.TarInfo("SHA256SUMS")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        try:
            os.link(tmp / "kit.tar.gz", archive)
        except FileExistsError as exc:
            raise ConfigError(f"Kit already exists: {archive}") from exc
    return {"archive": str(archive), "model": model, "site": site}
