"""CLI for setup checks, export, run and saved-result reporting.

build_parser() defines every option; each command has one handler function. Errors the
user can fix (bad settings, missing files) exit with code 2 and a one-line message.
"""

import argparse
import contextlib
import json
import math
import os
import sys
import warnings

from . import __version__
from .exceptions import EXPECTED_ERRORS

DATASETS = (
    "imagenet",
    "coco",
    "widerface",
    "voc",
    "lfw_mobilefacenet",
)
# Commands that only read result files and never import numerical runtimes.
METADATA_COMMANDS = ("report", "results")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
)
FILESYSTEM_HINTS = {
    FileExistsError: "Choose a new --output path; existing files are preserved.",
    IsADirectoryError: "Pass a file path instead of a directory.",
    NotADirectoryError: "Check that each parent path is a directory.",
    PermissionError: "Check read/write permission for the specified path.",
}


def _path_options(parser, *, output=False):
    group = parser.add_argument_group(
        "Paths",
        "Precedence: CLI > OPENNPU_QUANT_* environment variables > local YAML "
        "> defaults. Directory defaults are relative to home.",
    )
    group.add_argument(
        "--home", help="Workspace root (OPENNPU_QUANT_HOME, default: ./workspace)"
    )
    group.add_argument(
        "--models-dir",
        help="Exported models (OPENNPU_QUANT_MODELS, default: <home>/models)",
    )
    group.add_argument(
        "--data-dir",
        help="Dataset manifests (OPENNPU_QUANT_DATA, default: <home>/data)",
    )
    group.add_argument(
        "--cache-dir",
        help="Calibration, input and download caches (OPENNPU_QUANT_CACHE, default: <home>/cache)",
    )
    group.add_argument(
        "--output",
        help=(
            "Run parent folder. Writes <output>/<experiment name> (OPENNPU_QUANT_RUNS, default: <home>/runs)"
            if output
            else argparse.SUPPRESS
        ),
    )
    group.add_argument(
        "--weights-dir",
        help="Original checkpoints and upstream sources (OPENNPU_QUANT_WEIGHTS, default: <home>/weights)",
    )
    group.add_argument(
        "--local-config",
        help="Path settings YAML (default: ./opennpu_quant.local.yaml)",
    )


def _add_report_options(parser, *, default="csv"):
    parser.add_argument(
        "--format",
        help=f"Comma-separated csv,tsv,json,md (default: {default})",
    )
    parser.add_argument(
        "--table-profile",
        choices=("opennpu_raw",),
        help="Write the 15-column raw_data (full evaluations) and raw_data.partial tables in place of the results table",
    )


def sample_limit(value):
    if value == "full":
        return value
    try:
        count = int(value)
        if count > 0:
            return count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected a positive sample count or full")


def _add_run_options(run):
    _add_report_options(run)
    source = run.add_mutually_exclusive_group()
    source.add_argument(
        "-c",
        "--config",
        help="Packaged experiment (core10 or cnn30) or YAML path (default: core10)",
    )
    run.add_argument(
        "--models",
        help="Comma-separated model names from 'opennpu-quant models' or local recipes",
    )
    run.add_argument(
        "--conditions",
        help="Comma-separated condition names. Both presets: fp32, pot_rtn, pot_adaround, float_rtn, float_adaround, sym_pot_rtn, sym_pot_adaround. Config runs include fp32 automatically. Existing ONNX configs use exactly the requested conditions",
    )
    run.add_argument(
        "--device",
        help="Evaluation and AdaRound device: cuda:N or cpu. Defaults to the config (cuda:0 in general presets). Also used for calibration when calibration.device=run",
    )
    run.add_argument(
        "--limit",
        type=sample_limit,
        help="Maximum evaluation samples or full. Default: the experiment config. LFW requires all 6000 pairs",
    )
    run.add_argument(
        "--calibration-samples",
        type=int,
        help="Override calibration sample counts for all datasets",
    )
    run.add_argument(
        "--adaround-steps",
        type=int,
        help="Override AdaRound steps per layer (packaged configs: 10000)",
    )
    memory = run.add_argument_group(
        "AdaRound memory", "Optional activation cache budgets. Unused by FP32 and RTN."
    )
    memory.add_argument(
        "--host-cache-gib",
        type=float,
        help="Activation cache RAM budget in GiB (default: 4)",
    )
    memory.add_argument(
        "--gpu-cache-mib",
        dest="gpu_cache_mib",
        metavar="MIB",
        type=float,
        help="Activation cache GPU budget in MiB (default: 512). Does not change adaround.window_bytes",
    )
    # Deprecated name of --gpu-cache-mib. It never set adaround.window_bytes.
    memory.add_argument(
        "--gpu-window-mib",
        dest="gpu_window_mib",
        metavar="MIB",
        type=float,
        help=argparse.SUPPRESS,
    )
    memory.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the AdaRound intermediate activation cache",
    )
    run.add_argument(
        "--no-input-cache",
        action="store_true",
        help="Decode calibration inputs instead of using the disk cache",
    )
    run.add_argument(
        "--recalibrate",
        action="store_true",
        help="Recollect FP32 calibration and rebuild selected INT8 conditions",
    )
    run.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Print the evaluation summary as JSON and send progress messages to stderr",
    )
    raw = run.add_mutually_exclusive_group()
    raw.add_argument(
        "--raw-samples",
        type=int,
        help="Capture inputs, raw outputs and predictions for the first N samples",
    )
    raw.add_argument("--raw-sample-ids", help="Capture comma-separated sample IDs")
    run.add_argument(
        "--raw-max-mib", type=int, help="Raw tensor byte budget in MiB (default: 256)"
    )
    for name, help_text in {
        "force": "Bypass completed-result reuse and recompute selected results. Calibration caches and AdaRound checkpoints may still be reused",
        "save-models": "Save each INT8 condition's network.onnx under models/<model>/<condition>/",
        "save-predictions": "Save per-sample predictions for comparison and debugging to predictions.jsonl.gz",
        "strict-versions": "Fail unless ONNX Runtime is the verified version 1.20.2",
        "dry-run": "Check settings without inference: print the effective configuration and paths, or the preparation state of each condition of an evaluation config",
    }.items():
        run.add_argument("--" + name, action="store_true", help=help_text)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="opennpu-quant",
        description="ONNX QDQ: float/PoT RTN and fixed-encoding AdaRound",
        epilog="See README.md for model preparation, quantization and reproduction examples.",
    )
    parser.add_argument(
        "--version", action="version", version="opennpu-quant " + __version__
    )
    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser(
        "info",
        help="Environment and path diagnostics",
        description="Show environment and path diagnostics without downloading assets.",
    )
    _path_options(info, output=True)
    info.set_defaults(handler=_info)

    demo = sub.add_parser(
        "demo",
        help="Check quantization and evaluation with a demo model",
        description="Run a demo model without downloads. Scores check the execution path and do not measure pretrained accuracy.",
    )
    demo.add_argument(
        "--adaround", action="store_true", help="Also run fixed-encoding AdaRound"
    )
    demo.add_argument(
        "--device",
        default="cuda:0",
        help="Execution device: cuda:N (default: cuda:0) or cpu",
    )
    demo.set_defaults(handler=_demo)

    models = sub.add_parser(
        "models",
        help="List packaged model recipes",
        description="List the packaged model recipe names for export and run.",
    )
    models.set_defaults(handler=_models)

    export = sub.add_parser(
        "export",
        help="Create a model from its pinned original checkpoint",
        description="Export a model from its pinned original checkpoint into the models folder.",
    )
    export.add_argument("model", help="Model name from 'opennpu-quant models'")
    _path_options(export)
    export.add_argument(
        "--weights", help="Use a local original checkpoint with required checksum"
    )
    export.add_argument("--source-dir", help="Local pinned upstream checkout")
    export.add_argument(
        "--python", help="Optional exporter interpreter (default: current interpreter)"
    )
    export.add_argument(
        "--validation",
        choices=("strict", "functional"),
        default="strict",
        help="Compatibility option: both values use the same checks and record finite framework differences. Graph integrity checks remain mandatory",
    )
    export.set_defaults(handler=_export)

    data = sub.add_parser(
        "data",
        help="Prepare manifests and aligned LFW crops",
        description="Prepare dataset manifests or inspect their status.",
    )
    data_commands = data.add_subparsers(dest="data_command", required=True)
    prepare = data_commands.add_parser(
        "prepare",
        help="Prepare a dataset manifest",
        description="Prepare image manifests, optionally downloading supported datasets. LFW also writes aligned face crops.",
    )
    prepare.add_argument(
        "dataset",
        choices=DATASETS,
        help="Dataset whose calibration and validation lists will be prepared",
    )
    _path_options(prepare)
    prepare.add_argument(
        "--root",
        required=True,
        help="Dataset folder containing existing images or receiving --download inputs. For VOC, this folder contains JPEGImages directly",
    )
    prepare.add_argument(
        "--source",
        choices=["hf", "folder"],
        default="folder",
        help="folder: local images (default). hf: ImageNet Hugging Face format",
    )
    prepare.add_argument(
        "--download",
        action="store_true",
        help="Download and extract COCO 2017, VOC2012, ImageNet (--source hf) or pinned LFW assets",
    )
    prepare.set_defaults(handler=_data_prepare)
    status = data_commands.add_parser(
        "status",
        help="Show prepared dataset counts",
        description="Show calibration and validation counts from existing dataset manifests.",
    )
    _path_options(status)
    status.set_defaults(handler=_data_status)

    run = sub.add_parser(
        "run",
        help="Generate models or evaluate fixed models, then report",
        description="Generate models or evaluate existing ONNX using an experiment config. Models and data must already be available.",
    )
    _path_options(run, output=True)
    _add_run_options(run)
    run.set_defaults(handler=_run)

    report = sub.add_parser(
        "report",
        help="Rebuild tables from a run folder",
        description="Rebuild tables and summaries from an existing run folder without inference.",
    )
    report.add_argument(
        "run_dir",
        help="Run folder written by run, or an archived run snapshot",
    )
    _add_report_options(report)
    report.add_argument("--output", help="Report destination (default: run folder)")
    report.add_argument(
        "--models", help="Comma-separated models to include (default: all in the run)"
    )
    report.add_argument(
        "--conditions",
        help="Comma-separated conditions to include (default: all in the run)",
    )
    report.add_argument(
        "--stdout",
        choices=["tsv", "csv"],
        help="Print only the raw table to stdout (report files are still written)",
    )
    report.set_defaults(handler=_report)

    results = sub.add_parser(
        "results",
        help="Export measurement records without inference",
        description="Read a portable measurement file such as records.json without inference.",
    )
    results.add_argument(
        "records_json",
        help="Measurement records file, e.g. records.json (not a folder)",
    )
    results.add_argument(
        "--output",
        help="Destination folder for the CSV, TSV, JSON and Markdown exports",
    )
    results.add_argument(
        "--stdout",
        choices=["tsv", "csv"],
        help="Print only the raw table for Excel or redirection",
    )
    _add_report_options(results, default="csv,json")
    results.set_defaults(handler=_results)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    metadata_only = args.command in METADATA_COMMANDS
    if not metadata_only:
        # Respect deliberate user limits; these defaults apply before numerical imports.
        for key in THREAD_VARIABLES:
            os.environ.setdefault(key, "1")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            import cv2

            cv2.setNumThreads(1)
        except ImportError:
            pass
    try:
        value = dispatch(args)
        if value is not None:
            if args.command == "run" and not args.dry_run and not args.json_output:
                _print_run_summary(value)
            else:
                print(json.dumps(value, ensure_ascii=False, indent=2, default=str))
            if args.command == "run" and any(
                value.get(section, {}).get(state, 0) > 0
                for section in ("execution", "validation")
                for state in ("failed", "pending")
            ):
                parser.exit(1)
    except tuple(FILESYSTEM_HINTS) as error:
        hint = next(
            h for kind, h in FILESYSTEM_HINTS.items() if isinstance(error, kind)
        )
        parser.exit(2, f"{type(error).__name__}: {error}. {hint}\n")
    except EXPECTED_ERRORS as error:
        parser.exit(2, f"{type(error).__name__}: {error}\n")


def dispatch(args):
    """Run the handler selected by build_parser()."""
    return args.handler(args)


def _names(text):
    return [name.strip() for name in text.split(",") if name.strip()]


def _paths(args):
    from .paths import Paths

    keys = ["home", "models_dir", "data_dir", "cache_dir", "output", "weights_dir"]
    return Paths.resolve(
        **{k: getattr(args, k, None) for k in keys},
        local=getattr(args, "local_config", None),
    )


def _print_table(rows, delimiter):
    from .results import RAW_FIELDS, raw_export_row, table_text

    print(
        table_text(
            [raw_export_row(row) for row in rows],
            RAW_FIELDS,
            delimiter="\t" if delimiter == "tsv" else ",",
        ),
        end="",
    )


def _info(args):
    from .envcheck import info

    paths = _paths(args)
    return dict(**info(), paths=paths.to_dict())


def _demo(args):
    from .demo import run

    return run(adaround=args.adaround, device=args.device)


def _models(args):
    from .models.spec import model_names

    return model_names()


def _export(args):
    from .export.launcher import export

    return export(
        args.model,
        _paths(args),
        weights=args.weights,
        source=args.source_dir,
        python=args.python,
        **({"validation": args.validation} if args.validation != "strict" else {}),
    )


def _data_prepare(args):
    from .data.prepare import prepare

    manifest = _paths(args).data / args.dataset / "manifest.json"
    prepared = prepare(
        args.dataset,
        args.root,
        manifest,
        source=args.source,
        download=args.download,
    )
    value = dict(
        manifest=str(manifest),
        validation=len(prepared["validation"]),
        calibration=len(prepared["calibration"]),
    )
    if args.dataset == "lfw_mobilefacenet":
        from ._io import read_json

        value["matches_reference_crops"] = read_json(
            manifest.parent / "alignment.json"
        )["matches_reference_crops"]
        value["openblas_core"] = read_json(
            manifest.parent / "alignment_environment.json"
        )["openblas_core"]
    return value


def _data_status(args):
    from ._io import read_json

    data = _paths(args).data
    status = {}
    for name in DATASETS:
        path = data / name / "manifest.json"
        if path.exists():
            manifest = read_json(path)
            status[name] = dict(
                calibration=len(manifest["calibration"]),
                validation=len(manifest["validation"]),
                root=manifest["root"],
            )
    return status


def _report(args):
    from .report import report

    result = report(
        args.run_dir,
        formats=args.format,
        table_profile=args.table_profile,
        output=args.output,
        models=_names(args.models) if args.models is not None else None,
        conditions=_names(args.conditions) if args.conditions is not None else None,
    )
    if args.stdout:
        if args.table_profile:
            from .results import table_text

            print(
                table_text(
                    result["raw_data"]["full"],
                    delimiter="," if args.stdout == "csv" else "\t",
                ),
                end="",
            )
        else:
            _print_table(result["rows"], args.stdout)
        return None
    return result["mean_recovery"]


def _results(args):
    from .results import read_records, tables, normalize_formats
    from .report import publish_report

    formats = normalize_formats(args.format)
    if args.format is not None and not args.output:
        raise ValueError("--format requires --output; use --stdout for console output")

    if args.table_profile and not args.output:
        raise ValueError(
            "--table-profile requires --output to retain partial tables and metadata"
        )
    from contextlib import nullcontext
    from pathlib import Path
    from ._locking import report_source_lock

    source = Path(args.records_json).resolve().parent
    guard = report_source_lock(source) if args.output else nullcontext()
    with guard:
        payload = read_records(args.records_json)
        rows = tables(payload["records"])[0]
        if args.output:
            publish_report(
                payload["records"],
                source,
                args.output,
                formats,
                args.table_profile,
                payload.get("metadata") or {},
            )
        if not args.output:
            from .ort.diagnostics import warn_diagnostics

            warn_diagnostics(rows)
        if args.stdout:
            if args.table_profile:
                from .raw_report import build_report
                from .results import table_text

                print(
                    table_text(
                        build_report(payload["records"], profile=args.table_profile)[
                            "full"
                        ],
                        delimiter="," if args.stdout == "csv" else "\t",
                    ),
                    end="",
                )
            else:
                _print_table(rows, args.stdout)
            return None
        return dict(
            records=len(rows),
            completed=sum(r["complete"] for r in rows),
            output=args.output,
        )


def _run(args):
    from pathlib import Path
    from ._io import read_yaml

    if args.config and Path(args.config).is_file():
        value = read_yaml(Path(args.config))
        if isinstance(value, dict) and value.get("mode") == "evaluate":
            return _evaluate_saved(args)
    from .configuration import load_config, scheme_for_condition, validate
    from .models.spec import model_names
    from .results import normalize_formats

    formats = normalize_formats(args.format or "csv")

    paths = _paths(args)
    config = load_config(args.config or "core10")
    if args.models:
        config["models"] = _names(args.models)
    packaged = model_names()
    for name in config["models"]:
        local = paths.models / name / "recipe.yaml"
        if name not in packaged and not local.is_file():
            raise ValueError(
                f"Unknown model '{name}'. Packaged models: {', '.join(packaged)}; "
                f"a local model needs {local}"
            )
    if args.conditions:
        chosen = _names(args.conditions)
        unknown = [n for n in chosen if n not in config["conditions"]]
        if unknown:
            raise ValueError(
                f"Unknown condition(s): {', '.join(unknown)}. "
                f"Available: {', '.join(config['conditions'])}"
            )
        if "fp32" not in chosen:
            if "fp32" not in config["conditions"]:
                raise ValueError(
                    "conditions.fp32 is required for --conditions to include the baseline. Add fp32: {} to conditions."
                )
            chosen.insert(0, "fp32")
        config["conditions"] = {k: config["conditions"][k] for k in chosen}
    if args.limit == "full":
        config["evaluation"]["limit"] = None
        args.limit = None
    _apply_run_overrides(config, args)
    validate(config, models_dir=paths.models)
    if args.strict_versions:
        from .ort.session import runtime
        from .ort.config import OrtConfig

        runtime(OrtConfig.cpu(strict_versions=True))
    if args.dry_run:
        # Resolve each condition, including distinct RTN and AdaRound percentiles.
        percentiles = {
            model: {
                condition: (scheme.percentile if scheme else None)
                for condition in config["conditions"]
                for scheme in [scheme_for_condition(config, model, condition)]
            }
            for model in config["models"]
        }
        return dict(
            config=config,
            percentiles=percentiles,
            paths=paths.to_dict(),
            will_download=False,
        )
    from .public_run import generate as run

    progress = (
        contextlib.redirect_stdout(sys.stderr)
        if args.json_output
        else contextlib.nullcontext()
    )
    with progress:
        result = run(
            config,
            paths,
            force=args.force,
            recalibrate=args.recalibrate,
            formats=formats,
            table_profile=args.table_profile,
        )
    return dict(
        output=str(paths.runs / config["name"]),
        device=config["runtime"]["device"],
        rows=result["rows"],
        mean_recovery=result["mean_recovery"],
    )


def _print_run_summary(result):
    from .results import SUCCESS, percent

    def percentage(value):
        return "—" if value is None else f"{value:.4f}%"

    metrics = [json.loads(row["metrics_json"]) for row in result["rows"]]
    show_top5 = any("top5" in values for values in metrics)
    header = ["Model", "Condition", "Metric", "Accuracy"]
    if show_top5:
        header.append("Top-5")
    header += ["Recovery", "Samples", "Evaluation", "State"]
    lines = [header]
    for row, values in zip(result["rows"], metrics):
        line = [
            row["model"],
            row["condition"],
            row["metric"],
            percentage(row["value_pct"]),
        ]
        if show_top5:
            line.append(percentage(percent(values.get("top5"))))
        success = row["state"] in SUCCESS
        line += [
            percentage(row["recovery_pct"]),
            f"{row['samples'] if row['samples'] is not None else '—'} / {row['expected_samples'] if row['expected_samples'] is not None else '—'}",
            ("full" if row["complete"] else "partial") if success else "—",
            row["state"],
        ]
        lines.append(line)
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    print("Device:", result["device"])
    execution = result.get("execution", {})
    if execution:
        print(
            "Conditions:",
            ", ".join(
                f"{key}={execution.get(key, 0)}"
                for key in ("completed", "failed", "pending")
            ),
        )
    for line in lines:
        print(
            "  ".join(value.ljust(width) for value, width in zip(line, widths)).rstrip()
        )
    print("\nFull-evaluation mean recovery:")
    for condition, value in result["mean_recovery"].items():
        detail = (
            percentage(value)
            if value is not None
            else "not aggregated (requires full evaluation and matched FP32 results)"
        )
        print(f"  {condition}: {detail}")
    print("\nOutput:", result["output"])


def _apply_capture_overrides(output, args):
    """Use the CLI capture selection in place of the selection in the config."""
    if args.raw_samples is not None:
        output["raw_samples"] = args.raw_samples
        output.pop("raw_sample_ids", None)
    if args.raw_sample_ids is not None:
        output["raw_sample_ids"] = _names(args.raw_sample_ids)
        if not output["raw_sample_ids"]:
            raise ValueError("--raw-sample-ids must not be empty")
        output.pop("raw_samples", None)
    if args.raw_max_mib is not None:
        output["raw_max_bytes"] = args.raw_max_mib * 1024**2
    if args.save_predictions:
        output["save_predictions"] = True


def _apply_run_overrides(config, args):
    """Copy run flags into the experiment mapping; validate() checks the result."""
    if args.device:
        config["runtime"]["device"] = args.device
    if args.limit is not None:
        # sample_limit() accepts only positive counts; _run() turns "full" into None.
        config["evaluation"]["limit"] = args.limit
    if args.calibration_samples is not None:
        if args.calibration_samples < 1:
            raise ValueError("Positive calibration count required")
        config["calibration"]["samples"] = {
            k: args.calibration_samples for k in config["calibration"]["samples"]
        }
    if args.adaround_steps is not None:
        config["adaround"]["steps"] = args.adaround_steps
    _apply_capture_overrides(config["output"], args)
    if args.save_models:
        config["output"]["save_qdq_models"] = True
    if args.gpu_window_mib is not None:
        if args.gpu_cache_mib is not None:
            raise ValueError("Use --gpu-cache-mib; --gpu-window-mib is its old name")
        warnings.warn(
            "--gpu-window-mib is deprecated; use --gpu-cache-mib. It sets the "
            "activation cache GPU budget, not adaround.window_bytes",
            FutureWarning,
            stacklevel=2,
        )
        args.gpu_cache_mib = args.gpu_window_mib
    cache = config.setdefault("activation_cache", {})
    for value, field, unit, option in (
        (args.host_cache_gib, "host_bytes", 1024**3, "--host-cache-gib"),
        (args.gpu_cache_mib, "device_bytes", 1024**2, "--gpu-cache-mib"),
    ):
        if value is not None:
            if value < 0 or not math.isfinite(value) or not math.isfinite(value * unit):
                raise ValueError(f"{option} must be a finite nonnegative byte budget")
            cache[field] = int(value * unit)
    if args.no_cache:
        cache["enabled"] = False
    if args.no_input_cache:
        config["calibration"].setdefault("input_cache", {})["enabled"] = False


def _evaluate_saved(args):
    from .evaluation_config import load, select
    from .public_run import evaluate_config
    from .configuration import check_device
    from .evaluation.capture import settings

    for key in (
        "calibration_samples",
        "adaround_steps",
        "recalibrate",
        "no_cache",
        "no_input_cache",
        "host_cache_gib",
        "gpu_cache_mib",
        "gpu_window_mib",
        "save_models",
    ):
        if getattr(args, key, None) is not None and getattr(args, key) is not False:
            raise ValueError(
                "--"
                + key.replace("_", "-")
                + " does not apply to existing ONNX evaluation"
            )
    config, catalog, folder = load(args.config)
    if args.models:
        config["models"] = _names(args.models)
    if args.conditions:
        config["conditions"] = _names(args.conditions)
    if args.device:
        config["runtime"]["device"] = args.device
    check_device(config["runtime"].get("device", "cuda:0"), "runtime.device")
    if args.limit is not None:
        config["evaluation"]["limit"] = None if args.limit == "full" else args.limit
    _apply_capture_overrides(config["output"], args)
    settings(config["output"])
    select(config, catalog)
    progress = (
        contextlib.redirect_stdout(sys.stderr)
        if args.json_output
        else contextlib.nullcontext()
    )
    with progress:
        return evaluate_config(
            config,
            catalog,
            folder,
            _paths(args),
            force=args.force,
            dry_run=args.dry_run,
            formats=args.format,
            table_profile=args.table_profile,
            strict_versions=args.strict_versions,
        )
