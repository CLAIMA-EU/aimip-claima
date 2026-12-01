"""TTY and plain non-TTY formatters for plan cards, model cards, `doctor`, `ls`, `watch`, and `--config` files."""

from __future__ import annotations

import datetime
import os
import re
from typing import Any

import yaml

from ..errors import ValidationError
from ..validators import validate_safe_path
from .approval import format_bytes
from .types import ResolvedPlan, RunSpec, coerce_bool, coerce_optional_int, coerce_outputs

_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_ANSI_OSC_RE = re.compile(r"\x1b\].*?(?:\x07|\x1b\\)", re.DOTALL)
_ANSI_ESC2_RE = re.compile(r"\x1b[@-Z\\-_]")

ALLOWED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "start",
        "steps",
        "length",
        "end",
        "members",
        "seed",
        "ic",
        "ocean_ic",
        "lora",
        "forcing_set",
        "name",
        "out",
        "monthly",
        "prediction",
        "outputs",
        "mode",
        "resources",
        "partition",
        "account",
        "gres",
        "gpus_per_node",
        "gpus",
        "cpus_per_task",
        "mem",
        "qos",
        "constraint",
        "hint",
        "time",
        "job_name",
    }
)

ALLOWED_RESOURCE_KEYS: frozenset[str] = frozenset(
    {
        "partition",
        "account",
        "gres",
        "gpus_per_node",
        "gpus",
        "cpus_per_task",
        "mem",
        "qos",
        "constraint",
        "hint",
        "time",
        "job_name",
    }
)


def sanitize_terminal_text(raw: str) -> str:
    """Strip ANSI escape sequences and terminal control bytes (preserving `\\n` and `\\t`)."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _ANSI_OSC_RE.sub("", text)
    text = _ANSI_CSI_RE.sub("", text)
    text = _ANSI_ESC2_RE.sub("", text)
    cleaned: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch in ("\n", "\t") or (32 <= code < 127) or code >= 160:
            cleaned.append(ch)
    return "".join(cleaned)


def _normalize_yaml_temporal(key: str, val: Any) -> Any:
    if isinstance(val, datetime.datetime):
        if val.tzinfo is not None and val.utcoffset() != datetime.timedelta(0):
            raise ValidationError(
                f"Non-UTC timezone offset in {key!r} is not supported ({val.isoformat()!r}); "
                "use 'YYYY-MM-DDTHH:MM:SS'.",
                field=key,
            )
        if val.microsecond != 0:
            raise ValidationError(
                f"Sub-second precision in {key!r} is not supported ({val.isoformat()!r}); "
                "use 'YYYY-MM-DDTHH:MM:SS'.",
                field=key,
            )
        return f"{val.year:04d}-{val.month:02d}-{val.day:02d}T{val.hour:02d}:{val.minute:02d}:{val.second:02d}"
    if isinstance(val, datetime.date):
        return f"{val.year:04d}-{val.month:02d}-{val.day:02d}"
    return val


def load_experiment_yaml(path: str) -> dict[str, Any]:
    """Load and validate an `experiment.yaml` file (`--config`)."""
    validated_path = validate_safe_path(
        os.path.abspath(path) if not path.startswith("/") else path,
        label="--config file",
    )
    if os.path.islink(validated_path) or not os.path.isfile(validated_path):
        raise ValidationError(
            f"Experiment config file not found or symlinked: {validated_path}",
            field="config",
        )
    try:
        with open(validated_path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as exc:
        raise ValidationError(
            f"Failed to parse experiment config {validated_path}: {exc}",
            field="config",
        ) from exc

    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValidationError(
            f"Experiment config {validated_path} must be a YAML mapping.",
            field="config",
        )
    provenance_only_keys = frozenset({"config_file", "cli_overrides"})
    unknown = sorted(set(raw.keys()) - ALLOWED_CONFIG_KEYS - provenance_only_keys)
    if unknown:
        raise ValidationError(
            f"Unknown key(s) in {validated_path}: {', '.join(unknown)}.",
            field=unknown[0],
            allowed=sorted(ALLOWED_CONFIG_KEYS),
        )
    res_block = raw.get("resources")
    if res_block is not None:
        if not isinstance(res_block, dict):
            raise ValidationError(
                f"'resources' in {validated_path} must be a mapping.",
                field="resources",
            )
        bad_res = sorted(set(res_block.keys()) - ALLOWED_RESOURCE_KEYS)
        if bad_res:
            raise ValidationError(
                f"Unknown resource key(s) in {validated_path}: {', '.join(bad_res)}.",
                field=f"resources.{bad_res[0]}",
                allowed=sorted(ALLOWED_RESOURCE_KEYS),
            )
    return {
        k: _normalize_yaml_temporal(k, v)
        for k, v in raw.items()
        if k not in provenance_only_keys
    }


def merge_config_and_cli(
    config_path: str | None,
    cli_values: dict[str, Any],
) -> RunSpec:
    """Merge optional `--config experiment.yaml` with explicit CLI flags and record `cli_overrides`."""
    cfg = load_experiment_yaml(config_path) if config_path else {}
    merged_res: dict[str, Any] = dict(cfg.get("resources") or {})
    for rk in ALLOWED_RESOURCE_KEYS:
        if rk in cfg and cfg[rk] is not None:
            merged_res[rk] = cfg[rk]

    overrides: list[str] = []

    def _pick(key: str, default: Any = None) -> Any:
        cli_val = cli_values.get(key)
        has_cfg = key in cfg and cfg[key] is not None
        if cli_val is not None:
            if config_path and (has_cfg or key in cfg):
                if cfg.get(key) != cli_val:
                    overrides.append(f"{key}={cli_val!r}")
            elif config_path:
                overrides.append(f"{key}={cli_val!r}")
            return cli_val
        if has_cfg:
            return cfg[key]
        return default

    # Horizon override rule: an explicit CLI `--steps`, `--length`, or `--end` clears horizon keys from YAML.
    cli_horizons = [k for k in ("steps", "length", "end") if cli_values.get(k) is not None]
    if cli_horizons:
        for hk in ("steps", "length", "end"):
            if hk not in cli_horizons and hk in cfg and cfg[hk] is not None:
                cfg = {k: v for k, v in cfg.items() if k != hk}

    # Output override rule: an explicit CLI `--name` clears YAML `out` and vice-versa.
    if cli_values.get("name") is not None and "out" in cfg:
        cfg = {k: v for k, v in cfg.items() if k != "out"}
    elif cli_values.get("out") is not None and "name" in cfg:
        cfg = {k: v for k, v in cfg.items() if k != "name"}

    cli_res = cli_values.get("resources") or {}
    for rk, rv in cli_res.items():
        if rv is not None:
            if config_path and merged_res.get(rk) != rv:
                overrides.append(f"resources.{rk}={rv!r}")
            merged_res[rk] = rv

    model_val = _pick("model")
    start_val = _pick("start")
    if not model_val:
        raise ValidationError(
            "Missing required model name (pass `<model>` / `-m <model>` or set `model:` in --config).",
            field="model",
            next_command="aimip models",
        )
    if not start_val:
        raise ValidationError(
            "Missing required start timestamp (pass `--start YYYY-MM-DD` or set `start:` in --config).",
            field="start",
            next_command=f"aimip show {model_val}",
        )

    steps_raw = _pick("steps")
    length_raw = _pick("length")
    end_raw = _pick("end")
    members_raw = _pick("members")
    seed_raw = _pick("seed")
    ic_raw = _pick("ic")
    ocean_ic_raw = _pick("ocean_ic")
    lora_raw = _pick("lora")
    forcing_raw = _pick("forcing_set")
    name_raw = _pick("name")
    out_raw = _pick("out")
    monthly_raw = _pick("monthly", True)
    pred_raw = _pick("prediction", False)
    outputs_raw = _pick("outputs")
    mode_raw = _pick("mode", "slurm")

    if merged_res.get("cpus_per_task") is not None:
        merged_res["cpus_per_task"] = coerce_optional_int(
            merged_res["cpus_per_task"], "resources.cpus_per_task"
        )

    return RunSpec(
        model=str(model_val),
        start=str(start_val),
        steps=coerce_optional_int(steps_raw, "steps"),
        length=str(length_raw) if length_raw is not None else None,
        end=str(end_raw) if end_raw is not None else None,
        members=coerce_optional_int(members_raw, "members"),
        seed=coerce_optional_int(seed_raw, "seed"),
        ic=str(ic_raw) if ic_raw is not None else None,
        ocean_ic=str(ocean_ic_raw) if ocean_ic_raw is not None else None,
        lora=str(lora_raw) if lora_raw is not None else None,
        forcing_set=str(forcing_raw) if forcing_raw is not None else None,
        name=str(name_raw) if name_raw is not None else None,
        out=str(out_raw) if out_raw is not None else None,
        monthly=coerce_bool(monthly_raw, "monthly", default=True),
        prediction=coerce_bool(pred_raw, "prediction", default=False),
        outputs=coerce_outputs(outputs_raw),
        resources=merged_res,
        mode=str(mode_raw),
        config_file=validate_safe_path(
            os.path.abspath(config_path) if not config_path.startswith("/") else config_path,
            label="--config file",
        )
        if config_path
        else None,
        cli_overrides=tuple(overrides),
    )


def _hms_seconds(value: str) -> int:
    """Slurm time `[D-]HH:MM:SS` in seconds (0 if unparsable)."""
    try:
        days, _, hms = value.rpartition("-")
        parts = [int(p) for p in hms.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        return int(days or 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]
    except ValueError:
        return 0


def render_plan_card(plan: ResolvedPlan, *, is_tty: bool = False) -> str:
    """Render a `ResolvedPlan` as either a rich TTY card or a deterministic plain-ASCII non-TTY card."""
    use_ansi = bool(is_tty and not os.environ.get("NO_COLOR"))
    b_on = "\x1b[1m" if use_ansi else ""
    b_off = "\x1b[0m" if use_ansi else ""
    dim_on = "\x1b[2m" if use_ansi else ""

    n_cached = len(plan.assets) - len(plan.missing_assets)
    n_missing = len(plan.missing_assets)
    if n_missing == 0:
        inputs_line = f"{n_cached} cached, 0 to fetch (0 B)"
    else:
        if all(a.prospective for a in plan.missing_assets):
            if plan.family == "e2s-dlesym":
                src_hint = "ARCO-ERA5"
            elif plan.family == "samudra":
                src_hint = "OSN (m2lines-pubs/Samudra)"
            else:
                src_hint = "staging source"
        else:
            src_hint = "Hugging Face / Zenodo"
        inputs_line = (
            f"{n_cached} cached, {n_missing} to fetch (~{format_bytes(plan.missing_bytes)} from {src_hint})"
        )

    res = plan.resources
    basis = res.get("estimate_basis") or "1x A100-80GB baseline"
    sched = plan.runtime_identity.get("scheduler", "slurm")
    if sched == "slurm" and plan.spec.mode != "local":
        if res.get("gpus_per_node"):
            gpu_clause = f"gpus-per-node={res['gpus_per_node']}"
        elif res.get("gpus"):
            gpu_clause = f"gpus={res['gpus']}"
        else:
            gpu_clause = f"gres={res.get('gres') or '<none>'}"
        res_line = (
            f"slurm partition={res.get('partition')} account={res.get('account') or '<none>'} "
            f"{gpu_clause} wall={res.get('time')} "
            f"(~{res.get('gpu_hours_estimate', 0):.3f} GPU-h; basis: {basis})"
        )
        over = float(res.get("gpu_hours_estimate") or 0) * 3600 > _hms_seconds(str(res.get("time") or ""))
        if plan.family == "geoarches" and (res.get("walltime_capped") or over):
            # ArchesWeather writes its monthly files and restart.nc only when the run ends.
            res_line += (
                (f" [CAPPED from {res.get('walltime_uncapped')}: " if res.get("walltime_capped") else " [")
                + "outputs and restart.nc are written only at the end, so a job stopped at the limit keeps nothing"
                + ("; the expected time exceeds the wall time: use fewer steps or members per run" if over else "")
                + "]"
            )
        elif res.get("walltime_capped"):
            gpu_fac = max(1, int(res.get("walltime_gpu_factor") or 1))
            base_unc_s = _hms_seconds(str(res.get("walltime_uncapped") or "")) // gpu_fac
            cap_s = _hms_seconds(str(res.get("time") or ""))
            if base_unc_s > cap_s:
                res_line += (
                    f" [CAPPED from {res.get('walltime_uncapped')}: job may stop before end; continue from restart.nc]"
                )
            else:
                res_line += (
                    f" [{gpu_fac}x unmeasured-GPU buffer capped at {res.get('time')} from {res.get('walltime_uncapped')}]"
                )
    else:
        res_line = (
            f"local execution (~{res.get('gpu_hours_estimate', 0):.3f} GPU-h, est. {res.get('time')}; basis: {basis})"
        )

    if plan.family == "arches":
        period_line = (
            f"outputs 2015-03 .. {plan.end_time[:7]}  ({plan.steps} steps / monthly means, "
            f"start={plan.start_time[:10]}, calendar={plan.calendar})"
        )
        ic_line = "2015-02 IPSL scenario state (previous 2015-01)"
    elif plan.family == "geoarches":
        first_day = (datetime.date.fromisoformat(plan.start_time[:10]) + datetime.timedelta(days=1)).isoformat()
        period_line = (
            f"outputs {first_day} .. {plan.end_time[:10]}  ({plan.steps} daily steps / monthly means, "
            f"start={plan.start_time[:10]}, calendar={plan.calendar})"
        )
        ic_line = (
            f"restart of a previous run (states of {plan.start_time[:10]} and the day before): {plan.ic_source}"
            if plan.spec.ic
            else "ERA5 daily-mean state of 1978-09-30 (previous 1978-09-29), Zenodo 22795233"
        )
    elif plan.family == "md":
        period_line = (
            f"outputs {plan.start_time[:7]} .. {plan.end_time[:7]}  "
            f"({plan.steps} monthly steps / single monthly states, calendar={plan.calendar})"
        )
        ic_line = f"{plan.ic_source or 'user --ic NetCDF'} @ {plan.start_time[:10]}"
        if not plan.ic_checked:
            ic_line += " (not staged yet; pass --ic <path.nc> or stage before prepare)"
    elif plan.family == "cbottle":
        period_line = (
            f"{plan.start_time} -> {plan.end_time}  "
            f"({plan.steps} daily synoptic draws, batch_size=4, calendar={plan.calendar})"
        )
        ic_line = "none (conditional state generator without state memory)"
    elif plan.family == "sdyff":
        period_line = (
            f"repeating cycle from {plan.start_time[:10]}  "
            f"({plan.steps} steps, dt=6h, coarsen_factor=4 -> nominal cycle months 0001-.., calendar={plan.calendar})"
        )
        ic_line = f"{plan.ic_source or 'FV3GFS 2021 reference cycle'} @ {plan.start_time}"
    else:
        period_line = (
            f"{plan.start_time} -> {plan.end_time}  "
            f"({plan.steps} steps, dt={plan.timestep_hours}h, calendar={plan.calendar})"
        )
        ic_line = f"{plan.ic_source or 'shipped IC'} @ {plan.start_time}"
        if not plan.ic_checked:
            ic_line += " (initial condition: not checked until the files are fetched)"

    title_target = plan.run_name or os.path.basename(plan.output_dir)
    digest_tag = f"prospective digest {plan.short_digest}" if plan.requires_staging else f"digest {plan.short_digest}"
    header = (
        f"{b_on}PLAN {title_target}{b_off}  {dim_on}[{digest_tag}]{b_off}"
        if use_ansi
        else f"PLAN {title_target}  [{digest_tag}]"
    )

    out_note = "  [exists]" if os.path.exists(plan.output_dir) else ""
    if plan.spec.monthly and plan.spec.prediction:
        outputs_line = "monthly means (monthly_mean_predictions.nc) + full step predictions (--prediction: large output)"
    elif plan.spec.prediction:
        outputs_line = "full step predictions only (--prediction: large output; monthly means disabled)"
    elif plan.spec.monthly and plan.family == "geoarches":
        outputs_line = "monthly means (monthly_mean_predictions.nc; pressure levels in monthly_levels.nc) + restart.nc"
    elif plan.spec.monthly and plan.family == "samudra":
        from ..samudra import samudra_complete_months_for_span

        if samudra_complete_months_for_span(plan.start_time, int(plan.steps)):
            outputs_line = "monthly means (ocean/monthly_mean_predictions.nc)"
        else:
            outputs_line = (
                "none (0 complete calendar months produced at this horizon; "
                "increase --steps to span a full Julian month)"
            )
    elif plan.spec.monthly:
        outputs_line = "monthly means (monthly_mean_predictions.nc)"
    else:
        outputs_line = "restart state only (restart.nc)"
    extra_outputs = list((plan.canonical_payload or {}).get("outputs") or [])
    if extra_outputs:
        from ..model_variables import output_names
        from ..outputs import describe_outputs, output_grid
        from .metadata import MODEL_CARDS

        grid_cells, level_names, n_levels = output_grid(plan.family)
        if grid_cells is None:
            grid_m = re.match(r"\s*(\d+)\s*x\s*(\d+)", str((MODEL_CARDS.get(plan.model) or {}).get("grid") or ""))
            grid_cells = int(grid_m.group(1)) * int(grid_m.group(2)) if grid_m else None
        extra_lines = describe_outputs(
            extra_outputs,
            members=int(plan.members or 1),
            grid_cells=grid_cells,
            level_names=level_names,
            n_levels=n_levels,
            all_names=output_names(plan.model, plan.family),
        )
        outputs_line = outputs_line + "".join(f"\n               + {line}" for line in extra_lines)
    digest_line = (
        f"  digest:      {plan.short_digest}  (approval prefix: {plan.approval_prefix}; "
        "prospective prepare stage — final submit digest after staging)"
        if plan.requires_staging
        else f"  digest:      {plan.short_digest}  (approval prefix: {plan.approval_prefix})"
    )
    lines = [
        header,
        f"  model:       {plan.model} ({plan.family}, status={plan.status_tier}, task={plan.task})",
        f"  period:      {period_line}",
        f"  ic:          {ic_line}",
    ]
    if plan.ic_provenance:
        lines.append(f"  ic_note:     {plan.ic_provenance}")
    lines.extend(
        [
            f"  ensemble:    {plan.members} member(s), seed={plan.seed}  ({plan.ensemble_note or plan.ensemble_strategy})",
            f"  forcing:     {plan.forcing_set or '(none)'}",
            f"  inputs:      {inputs_line}",
            f"  outputs:     {outputs_line}",
            f"  resources:   {res_line}",
            f"  output:      {plan.output_dir}{out_note}",
        ]
    )
    if plan.limitations:
        lines.append(f"  limits:      {plan.limitations}")
    lines.append(digest_line)
    if plan.lora_checkpoint:
        lines.append(f"  lora:        {plan.lora_checkpoint}")
    if plan.cli_overrides:
        lines.append(f"  overrides:   {', '.join(plan.cli_overrides)}")
    return "\n".join(lines)


def render_show_card(card: dict[str, Any], *, include_examples: bool = False, all_variables: bool = False) -> str:
    """Format `services.show(model)` for terminal output."""
    from ..model_variables import full_listing, summary

    fsets = ", ".join(
        f"{fs['name']} ({fs['window'][0][:10]}..{fs['window'][1][:10]})"
        for fs in card.get("forcing_sets", [])
    )
    if card.get("family") in ("arches", "md"):
        step_label = "1mo step"
    elif card.get("family") == "cbottle":
        step_label = "conditional generator (1d synoptic draws, no time step)"
    else:
        step_label = f"{card['timestep_hours']}h step"
    ver_note = f", verified on {card['verified_on']}" if card.get("verified_on") else ""
    lines = [
        f"{card['name']} — {card['title']}",
        f"  status:      {card['status']}{ver_note}   (task: {card['task']}, family: {card['family']})",
        f"  step/cal:    {step_label}, calendar={card['calendar']}, stochastic={card['stochastic']}",
        f"  grid:        {card['grid']}",
        f"  forcing:     {fsets or '(none)'}",
        *(
            [f"  ic:          {card['ic_provenance']}"]
            if card.get("ic_provenance")
            else []
        ),
        f"  outputs:     {', '.join(card.get('outputs', [])) or '(not recorded)'}",
        *(
            [f"  variables:   {line}" if i == 0 else f"               {line}"
             for i, line in enumerate(full_listing(card["name"]))]
            if all_variables
            else [f"  variables:   {summary(card['name']) or '(not recorded)'}"]
        ),
        f"  installed:   {'yes' if card.get('installed') else 'no'} ({card.get('cached_files', 0)}/{card.get('total_files', 0)} files, ~{format_bytes(card.get('total_bytes', 0))})",
        f"  cost:        {card['cost_note']}",
        f"  licence:     {card['licence']}",
        f"  limits:      {card['limitations']}",
    ]
    if card.get("upstream_url"):
        lines.append(f"  upstream:    {card['upstream_url']}")
    if include_examples or card.get("examples"):
        examples = card.get("examples") or []
        if include_examples:
            lines.append("  examples:")
            for ex in examples:
                lines.append(f"    {ex}")
        elif examples:
            lines.append(f"  example:     {examples[0]}")
    return "\n".join(lines)


def render_doctor_report(report: dict[str, Any]) -> str:
    """Format `services.doctor()` check table with PASS / INFO / FAIL badges and fix hints."""
    lines = []
    for chk in report.get("checks", []):
        st = str(chk.get("status") or ("pass" if chk.get("ok") else "fail")).lower()
        if st == "warn":
            badge = "WARN"
        elif st == "info":
            badge = "INFO"
        elif chk.get("ok"):
            badge = "PASS"
        else:
            badge = "FAIL"
        lines.append(f"{badge:<6} {chk['name']:<22} {chk['detail']}")
        if not chk.get("ok") and chk.get("fix_hint"):
            lines.append(f"       fix: {chk['fix_hint']}")
    overall = "ok" if report.get("ok") else "issues detected"
    lines.append(f"Overall: {overall} ({report.get('passed', 0)}/{report.get('total', 0)} passed)")
    return "\n".join(lines)
