"""Local runs end to end: execution, saved results, reuse checks and reports."""

import copy
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as n
from PIL import Image
import yaml

from opennpu_quant._feeds import feed_digest
from opennpu_quant._io import atomic_json, read_json, sha256
from opennpu_quant.configuration import load_config
from opennpu_quant.models.preprocess import preprocess
from opennpu_quant.models.spec import ModelSpec
from opennpu_quant.paths import Paths
from opennpu_quant.runner import run


def fixture(root, *, external=False, host=None):
    root.mkdir(parents=True, exist_ok=True)
    local = root / "local.yaml"
    local.write_text("{}\n")
    paths = Paths.resolve(home=root, local=local)
    directory = paths.models / "toy"
    directory.mkdir(parents=True)
    model = h.make_model(
        h.make_graph(
            [
                h.make_node("Flatten", ["images"], ["flat"], name="flatten"),
                h.make_node(
                    "Gemm", ["flat", "weight", "bias"], ["logits"], name="classifier"
                ),
            ],
            "toy",
            [h.make_tensor_value_info("images", 1, [1, 3, 4, 4])],
            [h.make_tensor_value_info("logits", 1, [1, 6])],
            [
                n.from_array(
                    np.arange(288, dtype=np.float32).reshape(48, 6) / 300, "weight"
                ),
                n.from_array(np.arange(6, dtype=np.float32) / 10, "bias"),
            ],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    options = (
        dict(
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.bin",
            size_threshold=0,
        )
        if external
        else {}
    )
    onnx.save_model(model, directory / "network.onnx", **options)
    recipe = copy.deepcopy(ModelSpec.load("resnet18").recipe)
    recipe["name"] = "toy"
    recipe["decode"]["profile"] = "stable_topk_v1"
    recipe["preprocess"].update(resize=4, crop=4)
    recipe["input"]["shape"] = [1, 3, 4, 4]
    if host:
        inp, out, shape = (
            ("images", "prepared", [1, 3, 4, 4])
            if host == "preprocess"
            else ("logits", "scores", [1, 6])
        )
        graph = h.make_model(
            h.make_graph(
                [h.make_node("Add", [inp, "offset"], [out])],
                host,
                [h.make_tensor_value_info(inp, 1, shape)],
                [h.make_tensor_value_info(out, 1, shape)],
                [n.from_array(np.zeros(shape, np.float32), "offset")],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.save_model(
            graph,
            directory / (host + ".onnx"),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=host + ".bin",
            size_threshold=0,
        )
        recipe["graphs"][host] = host + ".onnx"
        if host == "preprocess":
            recipe["network_input_map"] = {"images": "prepared"}
        else:
            recipe["decode"]["output"] = "scores"
    (directory / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    images = root / "images"
    images.mkdir()
    for i in range(4):
        Image.fromarray(np.full((5, 7, 3), i * 50 + 30, np.uint8)).save(
            images / f"{i}.png"
        )
    atomic_json(
        paths.data / "imagenet/manifest.json",
        dict(
            dataset="imagenet",
            root=str(images),
            expected_samples=2,
            calibration=[dict(id=i, path=f"{i}.png", target=5) for i in range(2)],
            validation=[dict(id=i, path=f"{i}.png", target=5) for i in range(2, 4)],
            annotations={},
            reference_bytes_verified=False,
        ),
    )
    config = load_config()
    config["runtime"]["device"] = "cpu"
    config["name"] = "reliability"
    config["models"] = ["toy"]
    config["percentiles"]["toy"] = dict(pot=99.9, float=99.9)
    config["calibration"]["samples"]["imagenet"] = 2
    config["conditions"] = {k: config["conditions"][k] for k in ("fp32", "pot_rtn")}
    # These runs exercise run mechanics with independent tensor statistics, the API
    # default. Tests of shared quantizer groups set quantizer_sharing themselves.
    for scheme in config["schemes"].values():
        scheme.pop("quantizer_sharing", None)
    return paths, config


class ResultReliabilityTests(unittest.TestCase):
    def test_generation_requires_requested_samples(self):
        for expected, limit, exit_code in (
            (3, 3, 2),
            (3, None, 2),
            (3, 2, 0),
            (2, 3, 0),
        ):
            with (
                self.subTest(expected=expected, limit=limit),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                paths, config = fixture(root)
                config["conditions"] = {"fp32": {}}
                config["evaluation"]["limit"] = limit
                manifest = paths.data / "imagenet/manifest.json"
                data = read_json(manifest)
                data["expected_samples"] = expected
                atomic_json(manifest, data)
                config_file = root / "config.json"
                atomic_json(config_file, config)
                process = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "opennpu_quant",
                        "run",
                        "-c",
                        str(config_file),
                        "--home",
                        str(root),
                        "--local-config",
                        str(root / "local.yaml"),
                        "--json",
                    ],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(exit_code, process.returncode, process.stderr)
                output = paths.runs / config["name"]
                directory = output / ".state/toy/fp32"
                if exit_code:
                    self.assertIn("Missing evaluation samples", process.stderr)
                    self.assertEqual(
                        "failed", read_json(output / ".state/status.json")["state"]
                    )
                    self.assertFalse((directory / "complete.json").exists())
                    self.assertFalse((directory / "result.json").exists())
                else:
                    result = json.loads(process.stdout)
                    self.assertEqual("completed", result["rows"][0]["state"])
                    record = read_json(directory / "result.json")
                    self.assertEqual(2, record["samples"])
                    self.assertEqual(expected == 2, record["full_evaluation"])
                    self.assertTrue((directory / "complete.json").is_file())

    def test_valid_histogram_settings_match_api_and_reuse_statistics(self):
        from opennpu_quant import quantize
        from opennpu_quant.configuration import runtime, scheme_for_condition
        from opennpu_quant.data.samples import Dataset
        from opennpu_quant.models.bundle import ModelBundle

        for bins, quantized in ((32, 16), (2048, 128)):
            with (
                self.subTest(histogram_bins=bins),
                tempfile.TemporaryDirectory() as temp,
            ):
                root = Path(temp)
                paths, config = fixture(root)
                config["calibration"]["histogram_bins"] = bins
                for scheme in config["schemes"].values():
                    scheme["quantized_bins"] = quantized
                config["schemes"]["float"].update(
                    method="entropy", percentile=None, quantized_bins=quantized // 2
                )
                config["conditions"]["float_rtn"] = {"scheme": "float"}
                config_file = root / "experiment.yaml"
                config_file.write_text(yaml.safe_dump(config))
                command = [
                    sys.executable,
                    "-B",
                    "-m",
                    "opennpu_quant",
                    "run",
                    "-c",
                    str(config_file),
                    "--home",
                    str(root),
                    "--json",
                ]
                for extra in (["--dry-run"], []):
                    process = subprocess.run(
                        [*command, *extra],
                        cwd=root,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(0, process.returncode, process.stderr)
                    json.loads(process.stdout)
                out = paths.runs / config["name"]
                bundle = ModelBundle.from_directory(
                    ModelSpec.load(paths.models / "toy/recipe.yaml"),
                    paths.models / "toy",
                )
                feeds = Dataset(paths.data / "imagenet/manifest.json").feeds(bundle, 2)
                for condition in ("pot_rtn", "float_rtn"):
                    scheme = scheme_for_condition(config, "toy", condition)
                    expected = quantize(
                        bundle.paths["network"], feeds, scheme, ort=runtime(config)
                    )
                    model = out / "models/toy" / condition / "network.onnx"
                    self.assertEqual(
                        expected.model.SerializeToString(),
                        onnx.load(model).SerializeToString(),
                    )
                    record = read_json(out / ".state/toy" / condition / "result.json")
                    self.assertEqual(2, record["samples"])
                process = subprocess.run(
                    command, cwd=root, capture_output=True, text=True, timeout=60
                )
                self.assertEqual(0, process.returncode, process.stderr)
                self.assertTrue(
                    all(
                        state["state"] == "reused"
                        for state in read_json(out / ".state/status.json")["models"][
                            "toy"
                        ]["conditions"].values()
                    )
                )
                # A different run must also consume the cached statistics for both policies.
                cache = paths.cache / "calibration/toy"
                saved = {
                    str(p.relative_to(cache)): sha256(p)
                    for p in cache.rglob("*")
                    if p.is_file()
                }
                self.assertEqual(1, len(list(cache.glob("*/complete.json"))))
                config["name"] += "-new-evaluation"
                config_file.write_text(yaml.safe_dump(config))
                process = subprocess.run(
                    command, cwd=root, capture_output=True, text=True, timeout=60
                )
                self.assertEqual(0, process.returncode, process.stderr)
                self.assertEqual(
                    saved,
                    {
                        str(p.relative_to(cache)): sha256(p)
                        for p in cache.rglob("*")
                        if p.is_file()
                    },
                )
                for condition in ("pot_rtn", "float_rtn"):
                    self.assertEqual(
                        sha256(out / "models/toy" / condition / "network.onnx"),
                        sha256(
                            paths.runs
                            / config["name"]
                            / "models/toy"
                            / condition
                            / "network.onnx"
                        ),
                    )

    def test_success_refreshes_existing_files_without_cross_product(self):
        from opennpu_quant.report import report

        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            manifest = paths.data / "imagenet/manifest.json"
            data = read_json(manifest)
            data["validation"][1]["target"] = 0
            atomic_json(manifest, data)
            config["evaluation"]["limit"] = 1
            run(config, paths, formats="csv,tsv,json,md")
            output = paths.runs / config["name"]
            report(output, formats="csv", table_profile="opennpu_raw")
            inventory = {p.name for p in output.iterdir() if p.is_file()}

            def check(expected, samples):
                for suffix, delimiter in (("csv", ","), ("tsv", "\t")):
                    for stem in ("results",):
                        with (output / (stem + "." + suffix)).open(
                            encoding="utf-8-sig", newline=""
                        ) as stream:
                            rows = list(csv.DictReader(stream, delimiter=delimiter))
                        self.assertTrue(rows)
                        if stem == "results":
                            self.assertEqual(2, len(rows))
                            self.assertTrue(
                                all(float(r["fp32_accuracy"]) == expected for r in rows)
                            )
                        else:
                            top1 = [r for r in rows if r["metric"] == "top1"]
                            self.assertEqual(2, len(top1))
                            self.assertTrue(
                                all(float(r["value"]) == expected / 100 for r in top1)
                            )
                raw = []
                for stem in ("raw_data", "raw_data.partial"):
                    with (output / (stem + ".csv")).open(
                        encoding="utf-8-sig", newline=""
                    ) as stream:
                        raw.extend(csv.DictReader(stream))
                self.assertEqual(2, len(raw))
                self.assertTrue(all(float(r["fp32_accuracy"]) == expected for r in raw))
                summary = read_json(output / "summary.json")
                self.assertEqual(2, len(summary["rows"]))
                self.assertTrue(
                    all(
                        r["value_pct"] == expected and r["samples"] == samples
                        for r in summary["rows"]
                    )
                )
                records = read_json(output / "records.json")["records"]
                self.assertTrue(
                    all(
                        r["metrics"]["top1"]["value"] == expected / 100 for r in records
                    )
                )
                self.assertIn(f"{expected:.4f}", (output / "summary.md").read_text())
                self.assertEqual(
                    inventory, {p.name for p in output.iterdir() if p.is_file()}
                )
                self.assertFalse((output / "raw_data.tsv").exists())
                self.assertFalse((output / "raw_data.partial.tsv").exists())

            check(100.0, 1)
            config["evaluation"]["limit"] = 2
            run(config, paths, force=True, formats="csv", table_profile="opennpu_raw")
            check(50.0, 2)
            with (
                patch(
                    "opennpu_quant.runner._collect_statistics",
                    side_effect=AssertionError("calibration reused"),
                ),
                patch(
                    "opennpu_quant.runner._rtn_from_statistics",
                    side_effect=AssertionError("model reused"),
                ),
                patch(
                    "opennpu_quant.runner.evaluate",
                    side_effect=AssertionError("evaluation reused"),
                ),
            ):
                run(config, paths, formats="csv", table_profile="opennpu_raw")
            check(50.0, 2)
            config["evaluation"]["limit"] = 1
            run(config, paths, force=True, formats="csv")
            check(100.0, 1)

    def test_model_progress_refreshes_reports_before_next_model_starts(self):
        from opennpu_quant.runner import _run_model

        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            shutil.copytree(paths.models / "toy", paths.models / "other")
            recipe = paths.models / "other/recipe.yaml"
            content = yaml.safe_load(recipe.read_text())
            content["name"] = "other"
            recipe.write_text(yaml.safe_dump(content))
            config["models"].append("other")
            config["percentiles"]["other"] = dict(config["percentiles"]["toy"])
            config["conditions"] = {"fp32": {}}
            config["evaluation"]["limit"] = 1
            manifest = paths.data / "imagenet/manifest.json"
            data = read_json(manifest)
            data["validation"][1]["target"] = 0
            atomic_json(manifest, data)
            run(config, paths, formats="csv,tsv,json")
            output = paths.runs / config["name"]
            config["evaluation"]["limit"] = 2
            observed = []

            def inspect_progress(name, *args, **kwargs):
                if name == "other":
                    with (output / "results.tsv").open(newline="") as stream:
                        rows = list(csv.DictReader(stream, delimiter="\t"))
                    self.assertEqual(2, len(rows))
                    self.assertCountEqual(
                        ["", "50.0"], [r["fp32_accuracy"] for r in rows]
                    )
                    summary = read_json(output / "summary.json")["rows"]
                    by_model = {r["model"]: r for r in summary}
                    self.assertEqual(50.0, by_model["toy"]["value_pct"])
                    self.assertIsNone(by_model["other"]["value_pct"])
                    status = read_json(output / ".state/status.json")["models"]
                    self.assertEqual("completed", status["toy"]["state"])
                    observed.append(name)
                return _run_model(name, *args, **kwargs)

            with patch("opennpu_quant.runner._run_model", side_effect=inspect_progress):
                run(config, paths, force=True, formats="csv")
            self.assertEqual(["other"], observed)

    def test_failed_and_interrupted_reruns_refresh_all_existing_reports(self):
        from opennpu_quant.report import report

        for error, state in (
            (RuntimeError("evaluation failed"), "failed"),
            (KeyboardInterrupt(), "interrupted"),
        ):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as temp:
                paths, config = fixture(Path(temp))
                config["conditions"] = {"fp32": {}}
                run(config, paths, formats="csv,tsv,json,md")
                output = paths.runs / config["name"]
                report(output, formats="csv", table_profile="opennpu_raw")
                inventory = {p.name for p in output.iterdir() if p.is_file()}
                with (
                    patch("opennpu_quant.runner.evaluate", side_effect=error),
                    self.assertRaises(type(error)),
                ):
                    run(
                        config,
                        paths,
                        force=True,
                        formats="csv",
                        table_profile="opennpu_raw",
                    )
                self.assertEqual(
                    state, read_json(output / ".state/status.json")["state"]
                )
                row = read_json(output / "summary.json")["rows"][0]
                self.assertFalse(row["complete"])
                self.assertIsNone(row["value_pct"])
                for suffix, delimiter in (("csv", ","), ("tsv", "\t")):
                    with (output / ("results." + suffix)).open(
                        encoding="utf-8-sig", newline=""
                    ) as stream:
                        rows = list(csv.DictReader(stream, delimiter=delimiter))
                    self.assertEqual(1, len(rows))
                    self.assertEqual("", rows[0]["fp32_accuracy"])
                for stem in ("raw_data", "raw_data.partial"):
                    with (output / (stem + ".csv")).open(
                        encoding="utf-8-sig", newline=""
                    ) as stream:
                        self.assertEqual([], list(csv.DictReader(stream)))
                self.assertNotIn("100.0000", (output / "summary.md").read_text())
                self.assertEqual(
                    inventory, {p.name for p in output.iterdir() if p.is_file()}
                )

    def test_cli_corrupt_image_is_a_user_error_without_completed_result(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, config = fixture(root)
            config["conditions"] = {"fp32": {}}
            image = root / "images/2.png"
            image.write_bytes(b"not an image")
            settings = root / "experiment.yaml"
            settings.write_text(yaml.safe_dump(config))
            output = root / "failed-run"
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "opennpu_quant",
                    "run",
                    "-c",
                    str(settings),
                    "--models-dir",
                    str(paths.models),
                    "--data-dir",
                    str(paths.data),
                    "--cache-dir",
                    str(paths.cache),
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(2, result.returncode, result.stderr)
            self.assertIn("UnidentifiedImageError", result.stderr)
            self.assertIn(str(image), result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            output = output / config["name"]
            self.assertEqual(
                "failed", read_json(output / ".state/status.json")["state"]
            )
            self.assertFalse((output / ".state/toy/fp32/complete.json").exists())
            self.assertFalse((output / ".state/toy/fp32/result.json").exists())

    def test_report_format_changes_reuse_completed_measurements(self):
        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            run(config, paths, formats="csv,json,md")
            output = paths.runs / config["name"]
            measured = {p: p.read_bytes() for p in output.rglob("result.json")}
            with (
                patch(
                    "opennpu_quant.runner._rtn_from_statistics",
                    side_effect=AssertionError("unexpected quantization"),
                ),
                patch(
                    "opennpu_quant.runner.evaluate",
                    side_effect=AssertionError("unexpected inference"),
                ),
            ):
                run(config, paths, formats="tsv", table_profile="opennpu_raw")
            self.assertEqual(measured, {p: p.read_bytes() for p in measured})
            conditions = read_json(output / ".state/status.json")["models"]["toy"][
                "conditions"
            ]
            self.assertTrue(all(r["state"] == "reused" for r in conditions.values()))
            self.assertTrue((output / "raw_data.tsv").is_file())
            self.assertFalse((output / "raw_data.csv").exists())
            self.assertTrue((output / "results.csv").is_file())
            self.assertFalse((output / "accuracy.csv").exists())

    def test_corrupt_completion_evidence_refreshes_existing_reports(self):
        from opennpu_quant.report import report

        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            config["conditions"] = {"fp32": {}}
            run(config, paths, formats="csv,tsv,json,md")
            output = paths.runs / config["name"]
            report(output, formats="csv,tsv,json,md", table_profile="opennpu_raw")
            proof = output / ".state/toy/fp32/complete.json"
            for corrupt in (b"{broken", b"[]", b'{"files": []}'):
                with self.subTest(proof=corrupt):
                    proof.write_bytes(corrupt)
                    with patch(
                        "opennpu_quant.runner.evaluate",
                        side_effect=RuntimeError("persistent evaluation failure"),
                    ) as evaluate:
                        with self.assertRaisesRegex(
                            RuntimeError, "persistent evaluation failure"
                        ):
                            run(config, paths, formats="csv")
                    self.assertEqual(1, evaluate.call_count)
                    self.assertEqual(
                        "failed", read_json(output / ".state/status.json")["state"]
                    )
                    summary = read_json(output / "summary.json")
                    self.assertEqual("failed", summary["rows"][0]["state"])
                    self.assertFalse(summary["rows"][0]["complete"])
                    self.assertIsNone(summary["rows"][0]["recovery_pct"])
                    self.assertIsNone(summary["mean_recovery"]["fp32"])
                    for ext, delimiter in (("csv", ","), ("tsv", "\t")):
                        with (output / ("results." + ext)).open(
                            encoding="utf-8-sig", newline=""
                        ) as stream:
                            rows = list(csv.DictReader(stream, delimiter=delimiter))
                        self.assertEqual(1, len(rows))
                        self.assertEqual("", rows[0]["fp32_accuracy"])
                        for name in ("raw_data", "raw_data.partial"):
                            with (output / (name + "." + ext)).open(
                                encoding="utf-8-sig", newline=""
                            ) as stream:
                                self.assertEqual(
                                    [],
                                    list(csv.DictReader(stream, delimiter=delimiter)),
                                )
                    self.assertNotIn("100.0000", (output / "summary.md").read_text())
                    attempt = read_json(output / ".state/status.json")["attempt_id"]
                    archived = (
                        output
                        / ".state/.evaluations"
                        / attempt
                        / "toy/fp32/complete.json"
                    )
                    self.assertEqual(corrupt, archived.read_bytes())
                    self.assertFalse(proof.exists())
                    run(config, paths, force=True, formats="csv")
            run(config, paths, formats="csv,json,md")
            self.assertEqual(
                "reused",
                read_json(output / ".state/status.json")["models"]["toy"]["conditions"][
                    "fp32"
                ]["state"],
            )
            proof.write_bytes(b"{broken")
            self.assertEqual("unverified", report(output)["rows"][0]["state"])

    def test_failed_force_does_not_complete_old_quantized_result(self):
        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            run(config, paths, formats="csv,json,md")
            output = paths.runs / config["name"]
            old = output / ".state/toy/pot_rtn/result.json"
            old_bytes = old.read_bytes()
            network = paths.models / "toy/network.onnx"
            model = onnx.load(network)
            model.graph.initializer[1].CopyFrom(
                n.from_array(np.arange(6, dtype=np.float32) + 1, "bias")
            )
            onnx.save_model(model, network)
            with patch(
                "opennpu_quant.runner._rtn_from_statistics",
                side_effect=RuntimeError("injected failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected failure"):
                    run(config, paths, force=True, formats="csv,json,md")
            self.assertEqual(old_bytes, old.read_bytes(), "keep the prior measurement")
            summary = read_json(output / "summary.json")
            row = next(r for r in summary["rows"] if r["condition"] == "pot_rtn")
            self.assertEqual("failed", row["state"])
            self.assertFalse(row["complete"])
            self.assertIsNone(row["recovery_pct"])
            self.assertIsNone(summary["mean_recovery"]["pot_rtn"])

    def test_verified_reuse_records_original_attempt_and_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            run(config, paths, formats="csv,json,md")
            output = paths.runs / config["name"]
            target = output / ".state/toy/pot_rtn/result.json"
            original = target.read_bytes()
            with patch(
                "opennpu_quant.runner.evaluate",
                side_effect=AssertionError("must reuse"),
            ):
                result = run(config, paths, formats="csv,json,md")
            self.assertTrue(all(r["complete"] for r in result["rows"]))
            self.assertEqual(original, target.read_bytes())
            status = read_json(output / ".state/status.json")
            reused = status["models"]["toy"]["conditions"]["pot_rtn"]
            self.assertEqual("reused", reused["state"])
            self.assertNotEqual(status["attempt_id"], reused["measurement_attempt_id"])
            self.assertEqual(sha256(target), reused["result_sha256"])
            self.assertEqual(read_json(target)["identity"], reused["identity"])

    def test_external_network_and_host_data_invalidate_completed_result(self):
        for graph in ("network", "preprocess", "postprocess"):
            with self.subTest(graph=graph), tempfile.TemporaryDirectory() as temp:
                paths, config = fixture(
                    Path(temp),
                    external=graph == "network",
                    host=graph if graph != "network" else None,
                )
                config["conditions"] = {"fp32": {}}
                run(config, paths, formats="csv,json,md")
                directory = paths.models / "toy"
                path = directory / (graph + ".onnx")
                header_hash = sha256(path)
                header = onnx.load(path, load_external_data=False)
                tensor = header.graph.initializer[-1]
                ext = {v.key: v.value for v in tensor.external_data}
                with (directory / ext["location"]).open("r+b") as stream:
                    stream.seek(int(ext.get("offset", 0)))
                    stream.write(np.float32(100).tobytes())
                self.assertEqual(header_hash, sha256(path))
                with patch(
                    "opennpu_quant.runner.evaluate",
                    side_effect=AssertionError("not authorized to recompute"),
                ):
                    with self.assertRaisesRegex(ValueError, "changed"):
                        run(config, paths, formats="csv,json,md")
                summary = read_json(paths.runs / config["name"] / "summary.json")
                self.assertFalse(summary["rows"][0]["complete"])

    def test_identical_content_relocation_can_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, config = fixture(root / "original", external=True, host="preprocess")
            config["conditions"] = {"fp32": {}}
            run(config, paths, formats="csv,json,md")
            moved = root / "moved_models"
            shutil.copytree(paths.models, moved)
            relocated = Paths.resolve(
                home=paths.home, models_dir=moved, local=paths.home / "local.yaml"
            )
            with patch(
                "opennpu_quant.runner.evaluate",
                side_effect=AssertionError("same content"),
            ):
                result = run(config, relocated, formats="csv,json,md")
            self.assertTrue(result["rows"][0]["complete"])

    def test_report_refuses_different_source_without_attempt_status(
        self,
    ):
        import shutil
        from opennpu_quant.report import report

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, config = fixture(root)
            run(config, paths, formats="csv,json,md")
            output = paths.runs / config["name"]
            prior = root / "previous_int8"
            shutil.copytree(output / ".state/toy/pot_rtn", prior)
            network = paths.models / "toy/network.onnx"
            model = onnx.load(network)
            model.graph.initializer[1].CopyFrom(
                n.from_array(np.arange(6, dtype=np.float32) + 1, "bias")
            )
            onnx.save_model(model, network)
            run(config, paths, force=True, formats="csv,json,md")
            shutil.copytree(prior, output / ".state/toy/pot_rtn", dirs_exist_ok=True)
            (output / ".state/status.json").unlink()
            row = next(r for r in report(output)["rows"] if r["condition"] == "pot_rtn")
            self.assertIsNone(
                row["value_pct"], "missing status cannot attest a measurement"
            )
            self.assertIsNone(row["recovery_pct"])
            self.assertEqual("unverified", row["state"])

    def test_relocated_images_use_the_local_host_mapping_during_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths, config = fixture(root, host="preprocess")
            directory = paths.models / "toy"
            # The host adds one; feeding the raw image would produce a different digest.
            (directory / "preprocess.bin").write_bytes(
                np.ones((1, 3, 4, 4), np.float32).tobytes()
            )
            images = root / "relocated images"
            (root / "images").rename(images)
            local = root / "image-paths.yaml"
            local.write_text(yaml.safe_dump({"datasets": {"imagenet": str(images)}}))
            paths = Paths.resolve(home=root, local=local)
            recipe = ModelSpec.load(directory / "recipe.yaml").recipe
            manifest = read_json(paths.data / "imagenet/manifest.json")
            expected = hashlib.sha256()
            for row in manifest["calibration"]:
                with Image.open(images / row["path"]) as image:
                    tensor, _ = preprocess(
                        image, recipe["preprocess"], recipe["input"]["layout"]
                    )
                expected.update(feed_digest({"images": tensor + 1}).encode())

            config["conditions"] = {"pot_rtn": config["conditions"]["pot_rtn"]}
            run(config, paths)
            state = paths.runs / config["name"] / ".state"
            (generation,) = (state / ".generated/toy").glob("*/generation.json")
            self.assertEqual(
                expected.hexdigest(), read_json(generation)["input_identity"]
            )
            result = read_json(state / "toy/pot_rtn/result.json")
            self.assertTrue(result["full_evaluation"])
            self.assertEqual(len(manifest["validation"]), result["samples"])

    def test_effective_input_mapping_invalidates_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp), host="preprocess")
            config["conditions"] = {"fp32": {}}
            directory = paths.models / "toy"
            (directory / "preprocess.bin").write_bytes(
                np.ones((1, 3, 4, 4), np.float32).tobytes()
            )
            run(config, paths, formats="csv,json,md")
            atomic_json(
                directory / "model.json",
                dict(
                    files={p.name: sha256(p) for p in directory.glob("*.onnx")},
                    network_input_map={"images": "images"},
                ),
            )
            with self.assertRaisesRegex(ValueError, "changed"):
                run(config, paths, formats="csv,json,md")

    def test_recomputed_result_does_not_attest_an_earlier_attempts_files(self):
        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            config["output"]["save_predictions"] = True
            run(config, paths, formats="csv,json,md")
            condition = paths.runs / config["name"] / ".state/toy/pot_rtn"
            self.assertTrue((condition / "predictions.jsonl.gz").is_file())
            config["output"]["save_predictions"] = False
            result = run(config, paths, force=True, formats="csv,json,md")
            self.assertFalse((condition / "predictions.jsonl.gz").exists())
            files = read_json(condition / "complete.json")["files"]
            self.assertNotIn("predictions.jsonl.gz", files)
            self.assertTrue(all(r["state"] == "completed" for r in result["rows"]))

    def test_report_failure_while_handling_an_error_keeps_the_original_error(self):
        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            with (
                patch(
                    "opennpu_quant.runner._rtn_from_statistics",
                    side_effect=RuntimeError("injected failure"),
                ),
                patch(
                    "opennpu_quant.runner.report_from_settings_locked",
                    side_effect=ValueError("report failure"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected failure"):
                    run(config, paths, formats="csv,json,md")

    def test_undefined_primary_metric_lists_the_available_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            paths, config = fixture(Path(temp))
            recipe_path = paths.models / "toy/recipe.yaml"
            recipe = yaml.safe_load(recipe_path.read_text())
            recipe["metric"] = "top3"
            recipe_path.write_text(yaml.safe_dump(recipe))
            with self.assertRaisesRegex(ValueError, "'top3'.*available: top1, top5"):
                run(config, paths, formats="csv,json,md")


if __name__ == "__main__":
    unittest.main()
