"""Generate apptainer.def from container/Dockerfile and stage its COPY build context."""
import os
import re
import shutil
import sys


def parse_copy_entries(df: str):
    """Return `[(src, dst), ...]` for every `COPY` instruction in normalized Dockerfile text *df*."""
    entries = []
    for srcs, dst in re.findall(r"^COPY (.+) (\S+)$", df, re.M):
        for s in srcs.split():
            if s.startswith("--"):
                continue
            entries.append((s, dst))
    return entries


def stage_build_context(dockerfile_path: str, repo_dir: str, ctx_dir: str):
    """Copy every `COPY` source from *dockerfile_path* under *repo_dir* into a clean *ctx_dir*."""
    with open(dockerfile_path, encoding="utf-8") as fh:
        df = fh.read().replace("\\\n", " ")
    entries = parse_copy_entries(df)
    if not entries:
        raise RuntimeError(f"No COPY instructions found in {dockerfile_path}")
    if os.path.exists(ctx_dir):
        shutil.rmtree(ctx_dir)
    os.makedirs(ctx_dir, exist_ok=True)
    roots = []
    for src_rel, _ in entries:
        top = src_rel.strip("/").split("/", 1)[0]
        if top and top not in roots:
            roots.append(top)
    for top in roots:
        src_p = os.path.join(repo_dir, top)
        dst_p = os.path.join(ctx_dir, top)
        if not os.path.exists(src_p):
            raise FileNotFoundError(f"Dockerfile COPY source missing in repository: {src_p}")
        if os.path.isdir(src_p):
            shutil.copytree(
                src_p,
                dst_p,
                symlinks=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache"),
            )
        else:
            shutil.copy2(src_p, dst_p)
    for src_rel, _ in entries:
        staged_p = os.path.join(ctx_dir, src_rel.strip("/"))
        if not os.path.exists(staged_p):
            raise FileNotFoundError(f"Staged context missing Dockerfile COPY source: {src_rel} ({staged_p})")
    return [src_rel for src_rel, _ in entries]


def generate_apptainer_def(dockerfile_path: str, out_path: str, base_override: str = "") -> None:
    with open(dockerfile_path, encoding="utf-8") as fh:
        df = fh.read().replace("\\\n", " ")

    base = re.search(r"ARG BASE_IMAGE=(\S+)", df).group(1)
    if base_override:
        base = base_override
    build_args = {k: v for k, v in re.findall(r"^ARG (\w+)=(\S+)$", df, re.M) if k != "BASE_IMAGE"}

    def _sub_build_args(cmd: str) -> str:
        for k, v in build_args.items():
            cmd = cmd.replace(f"${{{k}}}", v)
        return cmd

    runs = [_sub_build_args(r.strip()) for r in re.findall(r"^RUN (.+)$", df, re.M)]
    files = []
    for s, dst in parse_copy_entries(df):
        if dst.endswith("/"):
            files.append(f"    {s} {dst.rstrip('/')}/{os.path.basename(s.rstrip('/'))}")
        else:
            files.append(f"    {s} {dst}")
    post = "\n".join("    " + r.replace(" && ", " \\\n      && ") for r in runs)
    out = f"""Bootstrap: docker
From: {base}
# GENERATED from container/Dockerfile by gen_apptainer_def.py — do not edit by hand.

%files
{chr(10).join(files)}

%post
    set -e
    umask 022
    export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1 PATH=/opt/aimip/venv/bin:$PATH
{post}

%environment
    export PYTHONNOUSERSITE=1 PATH=/opt/aimip/venv/bin:$PATH

%runscript
    exec python -B -m aimip "$@"
"""
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(out)


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--stage-context":
        if len(args) != 4:
            sys.stderr.write("usage: gen_apptainer_def.py --stage-context <Dockerfile> <repo_dir> <ctx_dir>\n")
            return 2
        stage_build_context(args[1], args[2], args[3])
        return 0
    if len(args) < 2:
        sys.stderr.write("usage: gen_apptainer_def.py <Dockerfile> <apptainer.def> [base_image]\n")
        return 2
    generate_apptainer_def(args[0], args[1], args[2] if len(args) > 2 else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
