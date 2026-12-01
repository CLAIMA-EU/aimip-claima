"""Argument parsing and handlers for `aimip train ...` and the job verb `aimip exec-train`.

Kept out of cli.py so the inference parser and handlers stay as they are; cli.py only registers these
sub-parsers and dispatches. Console only: none of these verbs is exposed to the chat agent, MCP server or UI.
No torch import at module import time.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any


def _emit(result: Any) -> int:
    print(json.dumps({"aimip": "1", "ok": True, "result": result}, indent=2, default=str))
    return 0


def _add_resource_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("resources (from the training site profile)")
    g.add_argument("--train-site", dest="train_site", default=None,
                   help="train-site.json path (default: $AIMIP_TRAIN_SITE_CONFIG, $AIMIP_HOME/train-site.json, "
                        "$AIMIP_STATE/train-site.json).")
    g.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="GPUs used on the node (default: 1; per_node on exclusive sites for multi-GPU models, 1 for 1-GPU models).",
    )
    g.add_argument("--nodes", type=int, default=1, help="Nodes (Phase 1: 1).")
    g.add_argument("--time", default=None, help="Time limit of one segment HH:MM:SS (default: profile max_time).")
    g.add_argument("--job-name", dest="job_name", default=None, help="Slurm job name.")


def _add_data_args(p: argparse.ArgumentParser, *, required: bool) -> None:
    g = p.add_argument_group("data")
    g.add_argument("--data", dest="train_data", default=None, required=required,
                   help="fme training files under the run root, AIMIP_DATA or extra_ro_binds, with a regular time axis.")
    g.add_argument("--valid-data", dest="valid_data", default=None,
                   help="Directory with validation files (default: --data, then disjoint periods are required).")
    g.add_argument("--file-pattern", dest="file_pattern", default="*.nc", help="File glob (default: *.nc).")
    g.add_argument("--engine", default="netcdf4", choices=("netcdf4", "h5netcdf", "zarr"), help="xarray engine.")
    g.add_argument("--train-start", dest="train_start", default=None, help="First training time (YYYY-MM-DD[THH...]).")
    g.add_argument("--train-stop", dest="train_stop", default=None, help="Last training time (inclusive).")
    g.add_argument("--valid-start", dest="valid_start", default=None, help="First validation time.")
    g.add_argument("--valid-stop", dest="valid_stop", default=None, help="Last validation time (inclusive).")
    g.add_argument("--hash-data", dest="hash_data", action="store_true",
                   help="Record sha256 of every data file (slow for large sets; otherwise names and sizes only).")


def add_train_parsers(subparsers: Any) -> None:
    """Register `train` and `exec-train` on the top-level `aimip` sub-parser object."""

    p_train = subparsers.add_parser(
        "train",
        help="Train or fine-tune a model (console only): site profile, plan, submit, status, export, smoke test.",
    )
    tsub = p_train.add_subparsers(dest="train_command", required=True, parser_class=type(p_train))

    kit = tsub.add_parser("kit", help="Build a portable training smoke-test kit.")
    kit_sub = kit.add_subparsers(dest="kit_command", required=True, parser_class=type(p_train))
    make = kit_sub.add_parser("make")
    make.add_argument("--site", choices=("mn5", "lumi"), required=True)
    make.add_argument("--out", required=True, help="Directory for the partner tarball.")
    make.add_argument("--source", help="Matching aimip-claima source checkout.")
    make.add_argument("--wheelhouse", help="Use a staged site-specific wheel closure instead of building one.")
    make.add_argument("--model", default="ace2-era5", help="Model whose locked files to include.")
    make.add_argument("--json", action="store_true")

    # site
    p_site = tsub.add_parser("site", help="Training site profile (train-site.json): init, show, check.")
    ssub = p_site.add_subparsers(dest="train_site_command", required=True, parser_class=type(p_train))
    p_si = ssub.add_parser("init", help="Write train-site.json from a preset.")
    p_si.add_argument("--preset", required=True)
    p_si.add_argument("--account", default=None, help="Slurm account ('none' omits it).")
    p_si.add_argument("--partition", default=None)
    p_si.add_argument("--qos", default=None, help="Slurm QoS ('none' omits it).")
    p_si.add_argument(
        "--mem-per-gpu",
        dest="mem_per_gpu",
        default=None,
        help="Slurm memory per GPU (e.g. 96G; 'none' omits #SBATCH --mem=).",
    )
    p_si.add_argument("--out", default=None, help="Target path (default: $AIMIP_HOME or $AIMIP_STATE/train-site.json).")
    p_si.add_argument("--overwrite", action="store_true")
    p_si.add_argument("--json", action="store_true")
    for name, hlp in (("show", "Print the effective training site profile."),
                      ("check", "Compare the profile with this machine and image (login node, submits nothing).")):
        p = ssub.add_parser(name, help=hlp)
        p.add_argument("--train-site", dest="train_site", default=None)
        p.add_argument("--json", action="store_true")

    # new
    p_new = tsub.add_parser("new", help="Prepare a training run directory (plan, fme config, train.sbatch).")
    p_new.add_argument("model", help="Model to train.")
    p_new.add_argument("--out", required=True, help="New run directory under an allowed run root.")
    p_new.add_argument("--init", dest="init_mode", default="checkpoint", choices=("checkpoint", "scratch"),
                       help="checkpoint: start from the published (or --checkpoint) weights; scratch: same network, "
                            "new weights.")
    p_new.add_argument("--checkpoint", dest="own_checkpoint", default=None,
                       help="Caller-owned fme checkpoint under the run root, AIMIP_DATA or extra_ro_binds.")
    p_new.add_argument("--lora", default=None, metavar="RANK[:ALPHA]",
                       help="Train LoRA adapters only (NoiseConditionedSFNO models: ace2s-shield-plus, hiro-ace, ace2s).")
    p_new.add_argument("--epochs", type=int, required=True)
    p_new.add_argument("--segment-epochs", dest="segment_epochs", type=int, default=1,
                       help="Epochs per Slurm segment (default 1); choose so one segment fits --time.")
    p_new.add_argument("--segments", type=int, default=None,
                       help="Array size K (default: ceil(epochs/segment-epochs)+1; spare tasks exit in seconds).")
    p_new.add_argument("--batch-size", dest="batch_size", type=int, default=None,
                       help="Global batch size, divisible by GPU count. Defaults to the model recipe where known.")
    p_new.add_argument("--batches-per-epoch", dest="batches_per_epoch", type=int, default=None,
                       help="Sample this many batches per epoch with replacement (default: the whole data set once).")
    p_new.add_argument("--n-forward-steps", dest="n_forward_steps", type=int,
                       help="Fixed rollout length. SHiELD+ pretraining defaults to one step; SHiELD+ tuning and HiRO ACEv2 use the paper's sampled schedule.")
    p_new.add_argument("--lr", type=float, required=True, help="Learning rate (AdamW).")
    p_new.add_argument("--seed", type=int, default=0)
    p_new.add_argument("--amp", action="store_true",
                       help="Automatic mixed precision (off by default: follow the authors' setting).")
    p_new.add_argument("--checkpoint-every", dest="checkpoint_every", type=int, default=500,
                       help="Save the restart checkpoint every N batches (default 500).")
    p_new.add_argument("--num-data-workers", dest="num_data_workers", type=int, default=4)
    p_new.add_argument("--json", action="store_true")
    _add_data_args(p_new, required=True)
    _add_resource_args(p_new)

    # smoke
    p_smoke = tsub.add_parser("smoke", help="Fixed ~10-update smoke test with one restart, export and 8-step inference.")
    smsub = p_smoke.add_subparsers(dest="train_smoke_command", required=True, parser_class=type(p_train))
    p_sn = smsub.add_parser("new", help="Prepare a smoke-test directory (synthetic data unless --data is given).")
    p_sn.add_argument("model")
    p_sn.add_argument("--lora", metavar="RANK[:ALPHA]", help="Smoke-test adapter training, export and inference.")
    p_sn.add_argument("--out", required=True)
    p_sn.add_argument("--checkpoint", dest="own_checkpoint", help="Caller-owned starting checkpoint.")
    p_sn.add_argument("--json", action="store_true")
    _add_data_args(p_sn, required=False)
    _add_resource_args(p_sn)
    p_sv = smsub.add_parser("verify", help="Check stages S2-S4 and write smoke-report.json.")
    p_sv.add_argument("out", help="Training directory under the caller's run root, or its run name.")
    p_sv.add_argument("--json", action="store_true")

    for name, hlp in (("submit", "Check train.sbatch and the plan, then submit the array job (host side)."),
                      ("status", "Segments, progress, stop reason and exports of a training run.")):
        p = tsub.add_parser(name, help=hlp)
        p.add_argument("out", help="Training directory under the caller's run root, or its run name.")
        p.add_argument("--json", action="store_true")

    p_vs = tsub.add_parser("verify-submit", help="Internal: verify a private copy of train.sbatch against the plan.")
    p_vs.add_argument("out")
    p_vs.add_argument("--script-path", dest="script_path", required=True)

    p_ex = tsub.add_parser("export", help="Copy a trained checkpoint to <run>/export/ for `aimip run --lora`.")
    p_ex.add_argument("out", help="Training directory under the caller's run root, or its run name.")
    p_ex.add_argument(
        "--which",
        default="best",
        choices=("best", "latest", "best-inference"),
        help=(
            "Checkpoint to export: 'best' (lowest validation metric across segments, "
            "or latest when no validation metric is recorded), 'latest', or "
            "'best-inference' (default: best)."
        ),
    )
    p_ex.add_argument("--json", action="store_true")

    # parity
    p_par = tsub.add_parser(
        "parity",
        help="Verify bit-for-bit training parity against the registered authors' trainer in deterministic mode.",
    )
    p_par.add_argument("model", nargs="?", default=None, help="Model name (omit with --list).")
    p_par.add_argument("--list", dest="list_refs", action="store_true",
                       help="List all registered train_reference entries and their parity status.")
    p_par.add_argument("--parity-dir", dest="parity_dir", default=None,
                       help="Directory containing measured parity.json artifacts (default: $AIMIP_PARITY_DIR).")
    p_par.add_argument("--updates", type=int, default=5, help="Optimizer updates to compare (default 5).")
    p_par.add_argument(
        "--subset-samples",
        dest="subset_samples",
        type=int,
        default=None,
        help="Optional sample subset size per epoch for legacy-fme order-pinned parity checks (e.g. 1 = 5 epochs on sample 0).",
    )
    p_par.add_argument("--gpus", type=int, default=1, help="GPUs on one node (default 1).")
    p_par.add_argument("--seed", type=int, default=0, help="Shared random seed (default 0).")
    p_par.add_argument("--out", default=None, help="Output directory for parity.json and evidence.")
    p_par.add_argument("--machine", default=None, help="Machine label (e.g. levante-a100, mn5-h100, lumi-mi250x).")
    p_par.add_argument("--lora", default=None, metavar="RANK[:ALPHA]",
                       help="Run LoRA deterministic two-run self-reproducibility check (aimip-extension).")
    p_par.add_argument("--author-source", dest="author_source", default=None,
                       help="Staged authors' source tree directory.")
    p_par.add_argument("--author-config", dest="author_config", default=None,
                       help="Staged authors' config file (verified against pinned SHA-256).")
    p_par.add_argument("--author-python", dest="author_python", default=None,
                       help="Python interpreter for the authors' arm (e.g. reference-only 2024 fme venv; default: $AIMIP_PARITY_AUTHOR_PYTHON or current python).")
    p_par.add_argument("--train-site", dest="train_site", default=None,
                       help="Training site profile path (default: configured training site).")
    p_par.add_argument("--fetch-reference", dest="fetch_reference", action="store_true",
                       help="Download pinned authors' archive, verify archive_sha256, and unpack into $AIMIP_DATA/train-references/<model>/.")
    p_par.add_argument("--plan-only", dest="plan_only", action="store_true",
                       help="Validate train_reference and emit deterministic parity plan without running GPUs.")
    p_par.add_argument("--update-docs", dest="update_docs", default=None,
                       help="Insert/update the per-(model, machine) row in docs/training-parity.md.")
    p_par.add_argument("--json", action="store_true")

    p_job = subparsers.add_parser("exec-train", help="Job entry point of train.sbatch (one segment per array task).")
    p_job.add_argument("out")


def _site(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    from .train_site import load_train_site

    return load_train_site(getattr(args, "train_site", None))


def _data_pair(args: argparse.Namespace, site: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    from .train_plan import COUPLED_MODELS, _data_spec

    eb = list(((site or {}).get("container") or {}).get("extra_binds") or ())
    train = _data_spec(args.train_data, args.file_pattern, args.engine, args.train_start, args.train_stop,
                       label="data", hash_content=args.hash_data, paired=args.model in COUPLED_MODELS, extra_binds=eb)
    valid = _data_spec(args.valid_data or args.train_data, args.file_pattern, args.engine, args.valid_start,
                       args.valid_stop, label="valid-data", hash_content=args.hash_data, paired=args.model in COUPLED_MODELS,
                       extra_binds=eb)
    return train, valid


def _default_gpus(args: argparse.Namespace, site: dict[str, Any], *, smoke: bool = False) -> int:
    """Resolve default trainer `--gpus`: whole node on exclusive sites only when the model/mode supports multi-GPU."""
    if args.gpus is not None:
        return int(args.gpus)
    if not site["slurm"]["exclusive"]:
        return 1
    from .train_plan import COUPLED_MODELS, TRAIN_MODELS, _ADDITIONAL_FME

    is_fme = args.model in TRAIN_MODELS or args.model in _ADDITIONAL_FME or args.model in COUPLED_MODELS
    if is_fme or (not smoke and args.model in {"archesweather", "archesweathergen"}):
        return int(site["gpu"]["per_node"])
    return 1


def _prepare(plan: dict[str, Any], as_json: bool) -> int:
    from .train_plan import render_plan_card, write_train_run

    paths = write_train_run(plan)
    if as_json:
        return _emit({"digest": plan["digest"], **paths, "plan": plan})
    print(render_plan_card(plan))
    print()
    print(f"Prepared {paths['run_dir']}")
    print(f"Next:     aimip train submit {paths['run_dir']}")
    return 0


def dispatch(args: argparse.Namespace) -> int:
    """Run one `train` or `exec-train` command (exceptions are framed by cli.main)."""
    if args.command == "exec-train":
        from .train_exec import exec_train

        return int(exec_train(args.out))

    cmd = args.train_command
    if cmd == "kit":
        from .train_kit import make_kit

        result = make_kit(args.site, args.out, source=args.source, model=args.model, wheelhouse=args.wheelhouse)
        if args.json:
            return _emit(result)
        print(result["archive"])
        return 0
    if cmd == "new" or (cmd == "smoke" and args.train_smoke_command == "new"):
        from .train_plan import check_train_model_name

        check_train_model_name(args.model)
    if cmd in ("new", "smoke", "export", "submit", "status") and "/" not in args.out:
        from .services.core import resolve_run_target

        args.out, _ = resolve_run_target(args.out, for_output=(cmd == "new" or getattr(args, "train_smoke_command", None) == "new"))
    if cmd == "site":
        from .train_site import init_train_site, site_check

        if args.train_site_command == "init":
            path, doc = init_train_site(
                preset=args.preset,
                out_path=args.out,
                account=args.account,
                partition=args.partition,
                qos=args.qos,
                mem_per_gpu=args.mem_per_gpu,
                overwrite=args.overwrite,
            )
            if args.json:
                return _emit({"path": path, "profile": doc})
            print(f"Wrote training site profile {path} (preset={args.preset}).")
            if not doc["status"]["verified_on_machine"]:
                print(f"Note: {doc['status']['notes']}")
            return 0
        path, doc = _site(args)
        if args.train_site_command == "show":
            if args.json:
                return _emit({"path": path, "profile": doc})
            print(f"Training site profile: {path}")
            print(json.dumps(doc, indent=2))
            return 0
        res = site_check(doc)
        if args.json:
            _emit(res)
        else:
            for c in res["checks"]:
                mark = "ok  " if c["ok"] else "FAIL"
                extra = f" expected={c.get('expected')} observed={c.get('observed')}" if "expected" in c else ""
                note = f" ({c['note']})" if c.get("note") else ""
                print(f"{mark} {c['check']}{extra}{note}")
            print("site check passed" if res["ok"] else "site check FAILED")
        return 0 if res["ok"] else 1

    if cmd == "new":
        from .train_plan import build_train_plan, parse_lora

        site_path, site = _site(args)
        train, valid = _data_pair(args, site)
        plan = build_train_plan(
            model=args.model, run_dir=args.out, site=site, site_path=site_path, init_mode=args.init_mode,
            own_checkpoint=args.own_checkpoint, lora=parse_lora(args.lora), data=train, valid=valid,
            epochs=args.epochs, segment_epochs=args.segment_epochs, segments=args.segments,
            batch_size=args.batch_size, batches_per_epoch=args.batches_per_epoch,
            n_forward_steps=args.n_forward_steps, lr=args.lr, seed=args.seed, gpus=_default_gpus(args, site),
            nodes=args.nodes, time=args.time, checkpoint_every_n_batches=args.checkpoint_every,
            num_data_workers=args.num_data_workers, amp=args.amp, job_name=args.job_name,
        )
        return _prepare(plan, args.json)

    if cmd == "smoke":
        if args.train_smoke_command == "new":
            from .train_plan import COUPLED_MODELS, SMOKE_DEFAULTS, build_train_plan, parse_lora

            site_path, site = _site(args)
            train = valid = None
            if args.train_data is not None:
                train, valid = _data_pair(args, site)
            elif any((args.valid_data, args.train_start, args.train_stop, args.valid_start, args.valid_stop, args.hash_data)):
                from .errors import ValidationError

                raise ValidationError("Smoke data selection requires --data DIR.", field="data")
            sd = SMOKE_DEFAULTS
            paper_model = args.model in {"ace2-era5", "ace2s-shield-plus", "hiro-acev2", "ace2s", "hiro-ace"}
            if args.own_checkpoint and not paper_model:
                from .errors import ValidationError
                raise ValidationError("Smoke --checkpoint is supported for ace2-era5, ace2s-shield-plus, hiro-acev2, ace2s and hiro-ace.")
            gpus = _default_gpus(args, site, smoke=True)
            plan = build_train_plan(
                model=args.model, run_dir=args.out, site=site, site_path=site_path, init_mode="checkpoint",
                lora=parse_lora(args.lora), own_checkpoint=args.own_checkpoint, data=train, valid=valid,
                epochs=sd["epochs"], segment_epochs=sd["segment_epochs"],
                segments=sd["segments"], batch_size=gpus, batches_per_epoch=sd["batches_per_epoch"],
                n_forward_steps=1 if args.model in COUPLED_MODELS else sd["n_forward_steps"],
                lr=1e-4 if paper_model else sd["lr"], seed=sd["seed"], gpus=gpus, nodes=args.nodes,
                time=args.time or sd["time"], checkpoint_every_n_batches=sd["batches_per_epoch"],
                log_train_every_n_batches=1, num_data_workers=0, smoke=True, job_name=args.job_name,
            )
            return _prepare(plan, args.json)
        from .train_exec import smoke_verify

        report = smoke_verify(args.out)
        if args.json:
            _emit(report)
        else:
            for name, st in report["stages"].items():
                print(f"{st['result']:>8}  {name}")
            print("smoke test PASSED" if report["passed"] else "smoke test FAILED")
            print(f"Report:   {args.out.rstrip('/')}/smoke-report.json")
        return 0 if report["passed"] else 1

    if cmd == "submit":
        from .train_exec import submit_train

        res = submit_train(args.out)
        if args.json:
            return _emit(res)
        print(f"submitted training job {res['job_id']} ({res['segments']} segment(s))   "
              f"(then: aimip train status {res['run_dir']})")
        return 0

    if cmd == "verify-submit":
        from .train_exec import verify_submit_train

        digest = verify_submit_train(args.out, args.script_path)
        print(f"TRAIN_VERIFIED {digest}")
        return 0

    if cmd == "status":
        from .train_exec import train_status

        st = train_status(args.out)
        if args.json:
            return _emit(st)
        prog = st["progress"] or {}
        print(f"Run:       {st['run_dir']}  ({st['model']}, plan {st['digest'][:12]}{', smoke test' if st['smoke'] else ''})")
        print(f"State:     {st['state']}" + (f" — {st['stop_reason']}" if st.get("stop_reason") else ""))
        print(f"Job:       {st['job_id'] or 'not submitted'}  (segments planned: {st['segments_planned']})")
        print(f"Progress:  epoch {prog.get('epoch', 0)}/{st['epochs_planned']}, batches {prog.get('num_batches_seen', 0)}")
        for r in st["segments"]:
            sp, ep = r.get("start_progress") or {}, r.get("end_progress") or {}
            print(f"  segment {r.get('job_id')}_{r.get('task_id')}: {r.get('status')}  batches "
                  f"{sp.get('num_batches_seen', 0)} -> {ep.get('num_batches_seen', '-')}  wall {r.get('wall_seconds', '-')} s")
        if st["exports"]:
            print("Exports:   " + ", ".join(st["exports"]))
        return 0

    if cmd == "export":
        from .train_exec import export_checkpoint

        card = export_checkpoint(args.out, args.which)
        if args.json:
            return _emit(card)
        print(f"Exported {card['path']} (sha256 {card['sha256']}, epoch {card['epoch']}, "
              f"batches {card['num_batches_seen']})")
        use_hint = str(card["use"]).replace("<this file>", str(card["path"])).replace("<run>", str(args.out))
        print(f"Use:      {use_hint}")
        return 0

    if cmd == "parity":
        from .errors import ValidationError
        from .train_parity import fetch_train_reference, list_train_references, run_parity

        if args.fetch_reference and args.plan_only:
            model_hint = args.model or "<model>"
            raise ValidationError(
                f"--fetch-reference and --plan-only cannot be combined; "
                f"run `aimip train parity {model_hint} --fetch-reference` first, "
                f"then `aimip train parity {model_hint} --plan-only`.",
                field="plan_only",
            )
        if args.list_refs and (args.fetch_reference or args.plan_only):
            other = "--fetch-reference" if args.fetch_reference else "--plan-only"
            raise ValidationError(
                f"--list and {other} cannot be combined.",
                field="list",
            )
        if args.list_refs:
            pdir = args.parity_dir or os.environ.get("AIMIP_PARITY_DIR") or None
            rows = list_train_references(parity_dir=pdir)
            if args.json:
                return _emit({"references": rows})
            print(f"{'MODEL':<22} {'STATUS':<22} {'SOURCE':<38} CONFIG")
            for r in rows:
                print(f"{r['model']:<22} {r['status']:<22} {r['source']:<38} {r['config'] or '-'}")
            return 0
        if not args.model:
            raise ValidationError("Supply a model name or pass --list.", field="model")
        if args.fetch_reference:
            receipt = fetch_train_reference(args.model)
            if args.json:
                return _emit(receipt)
            print(f"Staged train reference for {receipt['model']}: {receipt['source_dir']}")
            print(f"Archive SHA-256: {receipt['archive_sha256']}")
            if receipt.get("source_tree_sha256"):
                print(f"Tree SHA-256:    {receipt['source_tree_sha256']}")
            if receipt.get("config_path"):
                print(f"Config:          {receipt['config_path']}")
            return 0
        res = run_parity(
            args.model,
            updates=args.updates,
            gpus=args.gpus,
            out_dir=args.out,
            machine=args.machine,
            seed=args.seed,
            lora=args.lora,
            author_source=args.author_source,
            author_config=args.author_config,
            author_python=args.author_python,
            train_site=args.train_site,
            plan_only=args.plan_only,
            update_docs=args.update_docs,
            subset_samples=args.subset_samples,
        )
        passed = bool(args.plan_only) or res.get("verdict") in ("bit-identical", "within-noise")
        if args.json:
            print(json.dumps({"aimip": "1", "ok": passed, "result": res}, indent=2, default=str))
            return 0 if passed else 1
        if args.plan_only:
            ref = res["train_reference"]
            print(f"Parity plan: {res['model']} ({res['mode']}, machine={res['machine']})")
            print(f"Reference:   {ref['source']['repo']}@{ref['source']['ref']}  status={ref['status']}")
            print(f"Config:      {ref['config']['path'] or '-'}  sha256={ref['config']['sha256'] or '-'}")
            print(f"Entry:       {ref['entry'] or '-'}")
            print(f"User keys:   {', '.join(ref['user_keys'])}")
            return 0
        print(res["table_row"])
        print(f"Verdict: {res['verdict']} ({res['reason']})")
        print(f"Report:  {res['parity_json']}")
        return 0 if passed else 1

    raise ValueError(f"unhandled train command {cmd!r}")
