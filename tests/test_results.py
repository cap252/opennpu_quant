import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from opennpu_quant._io import atomic_json, object_hash, sha256
from opennpu_quant.report import export_records
from opennpu_quant.results import (
    tables,
    normalize_scheme,
    read_records,
)


def record(condition="fp32", value=0.8, **changes):
    result = dict(
        run_id="r",
        model="m",
        model_name="Test Model",
        condition=condition,
        state="completed",
        origin="standalone_run",
        primary_metric="top1",
        dataset="imagenet",
        split="validation",
        samples=100,
        expected_samples=100,
        complete=True,
        evaluation_identity="same-inputs",
        model_source={"repo": "https://example.test/model"},
        metrics={
            "top1": {"value": value, "unit": "fraction"},
            "top5": {"value": 0.95, "unit": "fraction"},
        },
        quantization=None
        if condition == "fp32"
        else normalize_scheme(
            dict(
                scope="all",
                activation_symmetric=False,
                weight_granularity="per_channel",
                method="percentile",
                percentile=99.9,
                activation_scale="pot_ceil",
                weight_scale="pot_ceil",
            )
        ),
        evidence={
            "result_hash_verified": True,
            "model_identity": "source",
            "preprocessing_identity": "pre",
            "source_code_identity": "code",
            "runtime": {"optimization": "ORT_DISABLE_ALL"},
        },
    )
    result.update(changes)
    return result


class ResultTests(unittest.TestCase):
    def test_historical_origin_is_rejected_regardless_of_pairing_evidence(self):
        for case in ("matching", "runtime", "source_code_identity", "missing"):
            with self.subTest(case=case):
                base = record(origin="historical_research")
                quantized = record("q", 0.78, origin="historical_research")
                if case == "missing":
                    quantized["evidence"].clear()
                elif case == "runtime":
                    quantized["evidence"][case] = {"optimization": "ORT_ENABLE_ALL"}
                elif case == "source_code_identity":
                    quantized["evidence"][case] = "different-code"
                with self.assertRaisesRegex(ValueError, "historical_research"):
                    tables([base, quantized])

    def test_mixed_historical_records_are_rejected_before_export(self):
        records = [record(), record("q", 0.78, origin="historical_research")]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "records.json"
            atomic_json(source, dict(schema_version=1, records=records))
            before = source.read_bytes()
            for action in (
                lambda: tables(records),
                lambda: read_records(source),
                lambda: export_records(records, root / "direct"),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "historical_research.*run 'r'.*model 'm'.*condition 'q'",
                ):
                    action()
            self.assertFalse((root / "direct").exists())
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "opennpu_quant",
                    "results",
                    str(source),
                    "--output",
                    str(root / "cli"),
                    "--stdout",
                    "csv",
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(2, result.returncode, result.stderr)
            self.assertEqual("", result.stdout)
            for text in (
                "historical_research",
                "run 'r'",
                "model 'm'",
                "condition 'q'",
            ):
                self.assertIn(text, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse((root / "cli").exists())
            self.assertEqual(before, source.read_bytes())

    def test_other_origins_keep_existing_pairing_behavior(self):
        rows, _ = tables([record(origin="custom"), record("q", 0.78, origin="custom")])
        self.assertEqual("passed", rows[1]["pairing_status"])
        self.assertEqual(97.5, rows[1]["recovery_pct"])

    def test_units_pairing_missing_and_zero(self):
        base, q = record(), record("pot_rtn", 0.78)
        rows, detail = tables([base, q])
        self.assertAlmostEqual(97.5, rows[1]["recovery_pct"])
        self.assertAlmostEqual(-2, rows[1]["delta_pp"])
        self.assertEqual(78, rows[1]["int8_pct"])
        self.assertIsNone(rows[0]["int8_pct"])
        self.assertEqual(4, len(detail))
        q["metrics"]["top1"] = {"value": 78, "unit": "percent"}
        self.assertAlmostEqual(97.5, tables([base, q])[0][1]["recovery_pct"])
        q["evaluation_identity"] = "different-inputs"
        self.assertIsNone(tables([base, q])[0][1]["recovery_pct"])
        q = record(
            "pending",
            None,
            state="pending",
            metrics={},
            complete=False,
            evaluation_identity=None,
        )
        row = tables([base, q])[0][1]
        self.assertEqual(80, row["fp32_pct"])
        self.assertIsNone(row["int8_pct"])
        self.assertIsNone(row["recovery_pct"])
        self.assertIsNone(
            tables([record(value=0), record("q", 0)])[0][1]["recovery_pct"]
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            tables([base, base])
        with self.assertRaises(ValueError):
            tables([record(value=float("nan"))])
        q = record("q", 0.78)
        q["metrics"]["top1"]["unit"] = "unknown"
        self.assertIsNone(tables([base, q])[0][1]["recovery_pct"])

    def test_identity_mismatch_and_missing_evidence_are_unmatched(self):
        for field in ("model_identity", "preprocessing_identity"):
            for missing in (True, False):
                with self.subTest(field=field, missing=missing):
                    base, q = record(), record("q", 0.78)
                    if missing:
                        q["evidence"].pop(field)
                    else:
                        q["evidence"][field] = "other"
                    row = tables([base, q])[0][1]
                    self.assertIsNone(row["recovery_pct"])
                    self.assertEqual(
                        "insufficient_evidence" if missing else "mismatch",
                        row["pairing_status"],
                    )

    def test_excel_raw_schema_unicode_and_details_roundtrip(self):
        base, q = record(), record("q", 0.78)
        q["model_name"] = "=1+1\t위험\n줄"
        q["metric_details"] = {"per_class_iou": [0.2, None, 0.4]}
        with tempfile.TemporaryDirectory() as temp:
            export_records([base, q], temp, formats="csv,tsv,json")
            p = Path(temp)
            self.assertTrue(
                (p / "results.csv").read_bytes().startswith(b"\xef\xbb\xbf")
            )
            content = (p / "results.tsv").read_text()
            self.assertEqual(3, len(content.splitlines()))
            cells = list(csv.DictReader(io.StringIO(content), delimiter="\t"))
            self.assertTrue(cells[1]["model"].startswith("'="))
            self.assertEqual(78, float(cells[1]["int8_accuracy"]))
            self.assertEqual(97.5, float(cells[1]["recovery_percent"]))
            self.assertEqual(
                q["metric_details"],
                read_records(p / "records.json")["records"][1]["metric_details"],
            )
            self.assertEqual([base, q], read_records(p / "records.json")["records"])
            self.assertEqual(
                {"results.csv", "results.tsv", "records.json", "summary.json"},
                {f.name for f in p.iterdir() if f.is_file()},
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "opennpu_quant",
                    "results",
                    str(p / "records.json"),
                    "--stdout",
                    "tsv",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(content, completed.stdout)
            self.assertIn(
                "pending (unverified device, unverified cpu_numerics)", completed.stderr
            )
            code = """
import sys, json, contextlib, io
from opennpu_quant.cli import main
with contextlib.redirect_stdout(io.StringIO()):
    main(['results',sys.argv[1]])
print(json.dumps(sorted({'numpy','onnx','onnxruntime','torch','tensorflow','cv2'} & set(sys.modules))))
"""
            checked = subprocess.run(
                [sys.executable, "-O", "-c", code, str(p / "records.json")],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual([], json.loads(checked.stdout))

    def test_obsolete_metric_tables_are_preserved_and_warned_in_all_report_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = "run_id,model,condition,metric,value,unit\nr,m,q,top1,0.78,fraction\n"
            obsolete = {
                root / "metrics.csv": old.encode("utf-8-sig"),
                root / "metrics.tsv": old.replace(",", "\t").encode(),
            }
            for path, content in obsolete.items():
                path.write_bytes(content)
            # Standalone reports warn on every call. Run refreshes stay quiet,
            # because a run warns once before its first refresh.
            for refresh, profile, formats in (
                (False, None, "csv"),
                (False, "opennpu_raw", "tsv"),
                (True, None, "tsv"),
                (True, "opennpu_raw", "csv"),
            ):
                with self.subTest(refresh=refresh, profile=profile, formats=formats):
                    expectation = (self.assertNoLogs if refresh else self.assertLogs)(
                        "opennpu_quant.results", "WARNING"
                    )
                    with expectation as logs:
                        export_records(
                            [record(), record("q", 0.4)],
                            root,
                            formats=formats,
                            table_profile=profile,
                            refresh=refresh,
                        )
                    if not refresh:
                        self.assertEqual(1, len(logs.records))
                        message = logs.records[0].getMessage()
                        for path in obsolete:
                            self.assertIn(str(path), message)
                        self.assertIn("not updated", message)
                        self.assertIn("Check and remove", message)
                    self.assertEqual(obsolete, {p: p.read_bytes() for p in obsolete})
            rows = list(
                csv.DictReader((root / "results.csv").open(encoding="utf-8-sig"))
            )
            self.assertEqual(40, float(rows[1]["int8_accuracy"]))
            self.assertEqual(50, float(rows[1]["recovery_percent"]))
            atomic_json(
                root / "records.json",
                dict(schema_version=1, records=[record(), record("q", 0.4)]),
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "opennpu_quant",
                    "results",
                    str(root / "records.json"),
                    "--output",
                    str(root),
                    "--format",
                    "csv",
                    "--stdout",
                    "csv",
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("Obsolete report files are not updated:", result.stderr)
            self.assertNotIn("Obsolete", result.stdout)
            rows = list(csv.DictReader(io.StringIO(result.stdout)))
            self.assertEqual(40, float(rows[1]["int8_accuracy"]))
            self.assertEqual(obsolete, {p: p.read_bytes() for p in obsolete})

    def test_report_preserves_partial_denominators_and_rejects_tampering(self):
        from opennpu_quant.report import report

        cfg = dict(
            name="test",
            models=["m"],
            conditions={"fp32": {}, "pot_rtn": {"scheme": "pot"}},
            schemes={
                "pot": dict(
                    scope="all",
                    activation_symmetric=False,
                    weight_granularity="per_channel",
                    method="percentile",
                    percentile=99.9,
                )
            },
            adaround={},
            evaluation={"split": "validation"},
        )
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            atomic_json(p / "effective_config.json", cfg)

            def write(c, v):
                f = p / "m" / c / "result.json"
                r = dict(
                    model="m",
                    title="Test",
                    metric="top1",
                    value=v,
                    metrics={"top1": v, "top5": 0.9},
                    samples=5,
                    expected_samples=100,
                    complete=False,
                    reference=False,
                    model_identity="source",
                    preprocessing_identity="pre",
                    evaluation_identity="same",
                    config_identity=object_hash(cfg),
                    scheme=cfg["schemes"]["pot"] if c != "fp32" else None,
                    model_metadata={
                        "source": {"repo": "https://example.test"},
                        "dataset": "imagenet",
                        "metric": "top1",
                    },
                )
                atomic_json(f, r)
                atomic_json(
                    f.parent / "complete.json",
                    {"result_sha256": sha256(f), "files": {}},
                )

            write("fp32", 0.8)
            write("pot_rtn", 0.78)
            value = report(p)
            self.assertEqual(2, len(value["rows"]))
            self.assertIsNone(value["mean_recovery"]["pot_rtn"])
            self.assertAlmostEqual(97.5, value["rows"][1]["recovery_pct"])
            (p / "m/pot_rtn/result.json").write_text("{}")
            value = report(p)
            self.assertEqual("unverified", value["rows"][1]["state"])
            self.assertIsNone(value["rows"][1]["value_pct"])
            report(p, formats="md")
            self.assertIn("—", (p / "summary.md").read_text())
            self.assertTrue((p / "records.json").is_file())
            code = """
import sys, json, contextlib, io
from opennpu_quant.cli import main
with contextlib.redirect_stdout(io.StringIO()):
    main(['report',sys.argv[1],'--stdout','tsv'])
print(json.dumps(sorted({'numpy','onnx','onnxruntime','torch','tensorflow','cv2'} & set(sys.modules))))
"""
            checked = subprocess.run(
                [sys.executable, "-O", "-c", code, str(p)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual([], json.loads(checked.stdout))


class EnvironmentReportTests(unittest.TestCase):
    def test_recovery_and_formats_share_diagnostics_without_numerical_imports(self):
        import copy
        from opennpu_quant.raw_report import build_report
        from opennpu_quant.results import summarize
        from opennpu_quant.ort.config import OrtConfig

        env = dict(
            device="cuda:0",
            cpu_numerics={"features": {"AVX2": True}},
            packages={"numpy": "1.26.4"},
            execution=OrtConfig.cuda(memory_limit=6 * 1024**3).to_dict(),
            kernel_driver="driver",
            driver_libraries={"libraries": [dict(name="libcuda.so.1", sha256="x")]},
            loaded_libraries={
                "libraries": [
                    dict(name=name, sha256="x")
                    for name in (
                        "libcudart.so",
                        "libcublas.so",
                        "libcudnn.so",
                        "libonnxruntime_providers_cuda.so",
                    )
                ]
            },
        )
        for case in ("same", "cpu", "library", "memory", "device", "missing"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                other = copy.deepcopy(env)
                if case == "cpu":
                    other["cpu_numerics"]["features"]["AVX2"] = False
                elif case == "library":
                    other["packages"]["numpy"] = "changed"
                elif case == "memory":
                    other["execution"] = OrtConfig.cuda(
                        memory_limit=8 * 1024**3
                    ).to_dict()
                elif case == "device":
                    other["device"] = "cpu"
                elif case == "missing":
                    other.pop("cpu_numerics")
                records = [
                    record(runtime=env, full_evaluation=True),
                    record("q", 0.78, runtime=other, full_evaluation=True),
                ]
                rows, _ = tables(records)
                self.assertEqual("passed", rows[1]["pairing_status"])
                self.assertEqual(97.5, rows[1]["recovery_pct"])
                self.assertEqual(97.5, summarize(records)["mean_recovery"]["q"])
                expected = (
                    "pass"
                    if case in {"same", "memory"}
                    else "pending"
                    if case == "missing"
                    else "warning"
                )
                self.assertEqual(expected, rows[1]["environment_diagnostic"]["state"])
                raw = build_report(records)
                self.assertEqual(
                    rows[1]["environment_diagnostic"],
                    raw["metadata"]["records"][1]["environment_diagnostic"],
                )
                atomic_json(
                    root / "records.json", dict(schema_version=1, records=records)
                )
                # Run the real CLI handler while denying all inference dependencies.
                code = """
import importlib.abc, sys, json
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'numpy', 'onnx', 'onnxruntime', 'torch', 'tensorflow'}:
            raise ImportError('Numerical import forbidden: ' + name)
sys.meta_path.insert(0, Block())
from opennpu_quant.cli import main
main(['results', sys.argv[1], '--output', sys.argv[2], '--format', 'csv,tsv,json,md', '--table-profile', 'opennpu_raw'])
"""
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        code,
                        str(root / "records.json"),
                        str(root / "out"),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(0, proc.returncode, proc.stderr)
                self.assertEqual(2, json.loads(proc.stdout)["completed"])
                self.assertEqual(
                    case not in {"same", "memory"},
                    "Recorded environment diagnostics" in proc.stderr,
                )
                summary = json.loads((root / "out/summary.json").read_text())
                metadata = json.loads((root / "out/raw_data.metadata.json").read_text())
                self.assertEqual(rows, summary["rows"])
                self.assertEqual(
                    rows[1]["environment_diagnostic"],
                    metadata["records"][1]["environment_diagnostic"],
                )
                self.assertEqual(
                    case not in {"same", "memory"},
                    "Environment diagnostics" in (root / "out/summary.md").read_text(),
                )
                for suffix, delimiter in (("csv", ","), ("tsv", "\t")):
                    with (root / ("out/raw_data." + suffix)).open(
                        encoding="utf-8-sig", newline=""
                    ) as stream:
                        parsed = list(csv.DictReader(stream, delimiter=delimiter))
                    self.assertEqual(2, len(parsed))
                    self.assertEqual("97.5", parsed[1]["recovery_percent"])

    def test_ordinary_runtime_records_compare_without_inventing_host_evidence(self):
        from opennpu_quant.ort.diagnostics import compare

        env = dict(
            providers=["CPUExecutionProvider"],
            provider_options=[],
            cpu_numerics={"features": {}},
            numpy="1.26.4",
            onnx="1.17.0",
            onnxruntime="1.20.2",
            optimization="ORT_DISABLE_ALL",
        )
        self.assertEqual("pass", compare(env, env)["state"])
        other = dict(env, optimization="ORT_ENABLE_ALL")
        result = compare(env, other)
        self.assertEqual("warning", result["state"])
        self.assertIn("execution", result["mismatches"])
        self.assertEqual("pending", compare({}, {})["state"])
