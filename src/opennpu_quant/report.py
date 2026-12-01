"""Write report folders (tables, JSON and summaries) from verified result files.

Only results whose hashes match their complete.json (and the recorded run status) are
reported as measured; missing or failed measurements are never treated as zeros.
"""

from pathlib import Path
from ._io import atomic_json, atomic_text, read_json
from ._identity import run_config_identity
from ._locking import report_source_lock, report_output_lock
from .raw_report import build_report, write_tables
from .results import (
    RAW_FIELDS,
    SCHEMA_VERSION,
    normalize_formats,
    raw_export_row,
    report_policy,
    summarize,
    table_text,
    tables,
    warn_obsolete_reports,
)
from .run_records import current_records, record_directory, run_folder_record


def report(
    directory,
    *,
    formats=None,
    table_profile=None,
    output=None,
    models=None,
    conditions=None,
):
    """Compare matched FP32 denominators without treating missing results as zero."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(
            f"Not a run directory: {directory}. Pass an existing run folder"
        )
    with report_source_lock(directory):
        return _report_from_saved_format_locked(
            directory,
            formats=formats,
            table_profile=table_profile,
            output=output,
            models=models,
            conditions=conditions,
        )


def _report_from_saved_format_locked(
    directory,
    *,
    formats=None,
    table_profile=None,
    output=None,
    models=None,
    conditions=None,
):
    """Select a saved run format under the caller's source lock."""
    if record_directory(directory) is not None:
        return report_from_settings_locked(
            directory,
            output=output,
            formats=formats,
            table_profile=table_profile,
            models=models,
            conditions=conditions,
        )
    selected_formats = normalize_formats(formats)
    directory = Path(directory)
    if (directory / "run.json").is_file():
        if (directory / "effective_config.json").is_file():
            raise ValueError("Ambiguous run folder: both execution formats are present")
        raise ValueError(
            "Archived replay results are not supported by this report command"
        )
    if not (directory / "effective_config.json").is_file():
        raise ValueError(
            f"Not a run directory: {directory} (effective_config.json is missing). "
            "Pass <output>/<experiment name>, e.g. workspace/runs/core10"
        )
    config = read_json(directory / "effective_config.json")
    policy = report_policy(config.get("report"))
    status_path = directory / "status.json"
    status = read_json(status_path) if status_path.is_file() else {}
    for requested, available, label in (
        (models, config["models"], "models"),
        (conditions, config["conditions"], "conditions"),
    ):
        if requested is not None and (not requested or set(requested) - set(available)):
            raise ValueError("Unknown or empty " + label)
    every = [
        run_folder_record(directory, config, status, policy, model, condition)
        for model in config["models"]
        for condition in config["conditions"]
    ]
    metadata = dict(
        kind="standalone_run",
        config_identity=run_config_identity(config),
        report_policy=policy,
    )
    return publish_report(
        select_records(every, models, conditions),
        directory,
        output or directory,
        selected_formats,
        table_profile,
        metadata,
        baselines=every,
    )


def select_records(records, models=None, conditions=None):
    """Records of the requested models and conditions; None selects all."""
    return [
        r
        for r in records
        if (models is None or r["model"] in models)
        and (conditions is None or r["condition"] in conditions)
    ]


def settings_document(settings, records, summary):
    """settings.json of a report folder: run settings and the reported measurements."""
    value = dict(settings)
    value["measurements"] = [
        dict(
            model=r["model"],
            condition=r["condition"],
            state=r["state"],
            samples=r.get("samples"),
            expected_samples=r.get("expected_samples"),
            runtime=r.get("runtime", {}),
            finished_at=r.get("finished_at"),
        )
        for r in records
    ]
    value["environment_diagnostics"] = [
        dict(model=r["model"], condition=r["condition"], **r["environment_diagnostic"])
        for r in summary["rows"]
    ]
    value["mean_recovery"] = summary["mean_recovery"]
    return value


def publish_report(
    records, source, output, formats, table_profile, metadata, refresh=False, **options
):
    """Write one report folder under its lock; every run report goes through here."""
    with report_output_lock(source, output):
        return _write_report(
            records, output, formats, table_profile, metadata, refresh, **options
        )


def _write_report(
    records,
    directory,
    formats,
    table_profile,
    metadata,
    refresh=False,
    *,
    baselines=None,
    settings=None,
):
    """Write the tables, JSON reports and settings.json of one report folder.

    ``baselines`` are all records of the run, so environment diagnostics do not
    depend on a model or condition filter. ``settings`` is the run's stored
    settings; when given, settings.json describes the reported records.
    """
    rows = tables(records, baselines=baselines)[0]
    result = summarize(records, rows=rows, policy=metadata.get("report_policy"))
    export_records(
        records,
        directory,
        formats=formats,
        table_profile=table_profile,
        metadata=metadata,
        summary=result,
        refresh=refresh,
        baselines=baselines,
    )
    if settings is not None:
        atomic_json(
            Path(directory) / "settings.json",
            settings_document(settings, records, result),
        )
    if table_profile:
        result["raw_data"] = build_report(
            records, profile=table_profile, baselines=baselines
        )
    return result


def export_records(
    records,
    directory,
    *,
    metadata=None,
    formats=None,
    table_profile=None,
    summary=None,
    refresh=False,
    baselines=None,
):
    """Write requested reports, optionally refreshing existing run reports too.

    ``refresh`` also rewrites supported report files in unselected formats, as
    a run does after each condition or model. Obsolete metrics tables are
    preserved. A standalone report warns about them here, and a run warns once
    before its first refresh. ``baselines`` is passed to :func:`tables` for
    environment diagnostics.
    """
    selected = normalize_formats(formats)
    directory = Path(directory)
    if not refresh:
        warn_obsolete_reports(directory)

    def wanted(name, requested):
        return requested or (refresh and (directory / name).is_file())

    raw_files = ["raw_data.metadata.json"] + [
        stem + "." + suffix
        for stem in ("raw_data", "raw_data.partial")
        for suffix in ("csv", "tsv")
    ]
    compatible = None
    if table_profile or any(wanted(name, False) for name in raw_files):
        compatible = build_report(
            records, profile=table_profile or "opennpu_raw", baselines=baselines
        )
    rows = tables(records, baselines=baselines)[0]
    if summary is None:
        summary = summarize(
            records, rows=rows, policy=(metadata or {}).get("report_policy")
        )
    raw_rows = [raw_export_row(row) for row in rows]
    directory.mkdir(parents=True, exist_ok=True)
    for suffix, delimiter, encoding in (
        ("csv", ",", "utf-8-sig"),
        ("tsv", "\t", "utf-8"),
    ):
        filename = "results." + suffix
        if wanted(filename, suffix in selected and not table_profile):
            atomic_text(
                directory / filename,
                table_text(raw_rows, RAW_FIELDS, delimiter=delimiter),
                encoding,
            )
    if wanted("records.json", "json" in selected):
        atomic_json(
            directory / "records.json",
            dict(
                schema_version=SCHEMA_VERSION, metadata=metadata or {}, records=records
            ),
        )
    if wanted("summary.json", "json" in selected):
        atomic_json(directory / "summary.json", summary)
    if wanted("summary.md", "md" in selected):
        atomic_text(
            directory / "summary.md",
            _markdown(
                summary["rows"],
                summary["mean_recovery"],
                summary["report_policy"]["target_mean_recovery"],
                summary["target_met"],
            ),
            "utf-8",
        )
    if compatible is not None:
        write_tables(
            compatible,
            directory,
            source=metadata,
            selected=selected if table_profile else frozenset(),
            refresh_existing=refresh,
        )
    from .ort.diagnostics import warn_diagnostics

    warn_diagnostics(rows)
    return rows


def _markdown(rows, means, target, target_met):
    from .ort.diagnostics import diagnostic_lines

    lines = [
        "# Evaluation results",
        "",
        "QDQ / matched FP32 × 100; arithmetic mean with equal weight per model.",
        "",
        "| Model | Condition | Metric | Accuracy (%) | Recovery (%) | Samples | Complete |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        ratio = "—" if r["recovery_pct"] is None else f"{r['recovery_pct']:.4f}"
        accuracy = "—" if r["value_pct"] is None else f"{r['value_pct']:.4f}"
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['metric']} | {accuracy} | {ratio} | {r['samples']} | {r['complete']} |"
        )
    lines += ["", "## Complete cohort mean", ""] + [
        f"- {c}: {v:.4f}%"
        if v is not None
        else f"- {c}: incomplete / unmatched denominator"
        for c, v in means.items()
    ]
    if target is not None:
        lines += ["", f"Target mean recovery: {target:g}%", ""]
        lines += [
            f"- {c}: "
            + ("not evaluated" if value is None else "met" if value else "not met")
            for c, value in target_met.items()
        ]
    lines += [
        "",
        "These metrics describe QDQ accuracy. Integer-kernel or shift execution is not implied.",
        "A complete local cohort does not certify equivalence to published/reference dataset bytes.",
    ]
    diagnostics = diagnostic_lines(rows)
    if diagnostics:
        lines += ["", "## Environment diagnostics", ""]
        lines += ["- " + line for line in diagnostics]
    return "\n".join(lines) + "\n"


def report_from_settings_locked(
    root,
    *,
    output=None,
    formats=None,
    table_profile=None,
    models=None,
    conditions=None,
    refresh=False,
):
    """Report a settings-based run under the caller's source lock.

    current_records handles its supported record schemas. A different output
    directory is locked separately while publishing the report.
    """
    root = Path(root)
    state = record_directory(root)
    if state is None:
        raise ValueError(f"Not a run directory: {root}. Pass an existing run folder")
    settings = read_json(state / "settings.json")
    records, policy = current_records(root, state=state, settings=settings)
    for requested, key in ((models, "model"), (conditions, "condition")):
        if requested is not None and (
            not requested or set(requested) - {r[key] for r in records}
        ):
            raise ValueError("Unknown or empty " + key + " filter")
    destination = (Path(output) if output else root).resolve()
    # A separate report folder gets the settings of the results it contains.
    # The run folder's settings.json always describes the whole run, and an
    # archived snapshot keeps its own settings.json.
    describes_results = destination != root.resolve() or (
        models is None and conditions is None
    )
    return publish_report(
        select_records(records, models, conditions),
        root,
        destination,
        "csv" if formats is None else formats,
        table_profile,
        dict(kind="public_run", report_policy=policy),
        refresh,
        baselines=records,
        settings=settings
        if describes_results and destination != state.resolve()
        else None,
    )
