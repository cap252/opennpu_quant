"""Public API signatures, documented examples and run-reuse guidance."""

import contextlib
import copy
import doctest
import importlib.util
import inspect
import io
import json
from tests.library_fixtures import small_config

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import opennpu_quant as api
from opennpu_quant._feeds import feed_digest
from opennpu_quant._io import atomic_json, read_json
from opennpu_quant.paths import Paths
from opennpu_quant.runner import run
from tests.library_fixtures import toy_model, feeds


class PublicDocumentationTests(unittest.TestCase):
    def test_evaluate_rejects_incomplete_sample_stream_before_finalizing(self):
        from tests.library_fixtures import samples

        items = list(samples())
        for expected, limit in ((4, None), (4, 3)):
            with self.subTest(expected=expected, limit=limit):
                evaluator = api.TopKClassification()
                with patch.object(
                    evaluator, "finalize", wraps=evaluator.finalize
                ) as finish:
                    with self.assertRaisesRegex(
                        ValueError, "Missing evaluation samples"
                    ):
                        api.evaluate(
                            toy_model(),
                            iter(items[:2]),
                            evaluator=evaluator,
                            expected_samples=expected,
                            limit=limit,
                        )
                    finish.assert_not_called()
        full = api.evaluate(
            toy_model(),
            iter(items),
            evaluator=api.TopKClassification(),
            expected_samples=4,
        )
        self.assertTrue(full.complete)
        self.assertEqual(4, full.samples)
        partial = api.evaluate(
            toy_model(),
            iter(items),
            evaluator=api.TopKClassification(),
            expected_samples=4,
            limit=2,
        )
        self.assertFalse(partial.complete)
        self.assertEqual(2, partial.samples)

    def test_public_names_and_signatures_are_preserved(self):
        expected = json.loads(
            (Path(__file__).parent / "fixtures/public_api_signatures.json").read_text()
        )
        self.assertEqual(list(expected), api.__all__)
        actual = {
            name: str(inspect.signature(getattr(api, name))) for name in api.__all__
        }
        self.assertEqual(expected, actual)

    def test_documented_internal_imports_keep_their_signatures(self):
        """Docs that import beyond the public names rely on these exact signatures."""
        expected = json.loads(
            (Path(__file__).parent / "fixtures/documented_internals.json").read_text()
        )
        root = Path(__file__).parents[1]
        documented = set()
        for page in [root / "README.md", *sorted((root / "docs").rglob("*.md"))]:
            for module, names in re.findall(
                r"^from (opennpu_quant\.[\w.]+) import ([\w, ]+)$",
                page.read_text(encoding="utf-8"),
                re.M,
            ):
                documented.update(f"{module}.{n.strip()}" for n in names.split(","))
        self.assertEqual(sorted(expected), sorted(documented))
        for path, signature in expected.items():
            module, name = path.rsplit(".", 1)
            with self.subTest(path=path):
                value = getattr(importlib.import_module(module), name)
                self.assertEqual(signature, str(inspect.signature(value)))

    def test_each_public_name_has_contract_and_example(self):
        for name in api.__all__:
            with self.subTest(name=name):
                doc = inspect.getdoc(getattr(api, name)) or ""
                self.assertIn("Examples", doc)
                self.assertTrue("Parameters" in doc or "Attributes" in doc)
                if inspect.isfunction(getattr(api, name)):
                    self.assertIn("Returns", doc)

    def test_documented_examples_execute_with_the_stated_inputs(self):
        model = toy_model()
        result = api.quantize(model, feeds, config=api.QuantizationConfig())
        signatures = [feed_digest(feed) for feed in feeds()]

        def verify_source():
            self.assertEqual(signatures, [feed_digest(feed) for feed in feeds()])

        context = dict(
            model=model,
            feeds=feeds,
            result=result,
            identity={"ordered_feeds": signatures},
            verify_source=verify_source,
        )
        for name in api.__all__:
            with self.subTest(name=name):
                if name == "apply_adaround" and not importlib.util.find_spec("torch"):
                    self.skipTest("Torch is not installed")
                parser = doctest.DocTestParser()
                test = parser.get_doctest(
                    inspect.getdoc(getattr(api, name)) or "",
                    dict(context),
                    name,
                    None,
                    0,
                )
                self.assertGreater(len(test.examples), 0)
                runner = doctest.DocTestRunner()
                output = io.StringIO()
                result_doc = runner.run(test, out=output.write)
                self.assertEqual(0, result_doc.failed, output.getvalue())

    def test_bare_import_remains_light_and_creates_no_files(self):
        code = """
import sys, json
from pathlib import Path
import opennpu_quant
print(json.dumps(dict(
    public_count=len(opennpu_quant.__all__),
    numerical_modules=sorted({'numpy', 'onnx', 'onnxruntime', 'torch', 'tensorflow'} & set(sys.modules)),
    created_files=sorted(p.name for p in Path('.').iterdir()),
)))
"""
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-O", "-c", code],
                cwd=folder,
                text=True,
                capture_output=True,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(
                dict(public_count=16, numerical_modules=[], created_files=[]),
                json.loads(result.stdout),
            )

    def test_replay_factory_contract_remains_unchanged(self):
        model = toy_model()
        stats = api.calibrate(model, feeds)
        self.assertEqual(4, stats.sample_count)
        quantized = api.quantize(model, stats, config=api.QuantizationConfig())
        for make_bad in (
            lambda: list(feeds()),
            lambda: tuple(feeds()),
            lambda: feeds(),
        ):
            with self.subTest(kind=type(make_bad()).__name__):
                with self.assertRaisesRegex(TypeError, "factory"):
                    api.calibrate(model, make_bad())
                if not importlib.util.find_spec("torch"):
                    self.skipTest("Torch is not installed")
                with self.assertRaisesRegex(TypeError, "factory"):
                    api.apply_adaround(model, quantized, make_bad())


class ReuseGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        local = self.root / "local.yaml"
        local.write_text("{}\n")
        self.paths = Paths.resolve(home=self.root, local=local)
        self.config = small_config()

    def config_conflict(self, before, after):
        out = self.paths.runs / after["name"]
        recorded = out / ".state/settings.json"
        atomic_json(recorded, dict(schema_version=2, mode="generate", config=before))
        marker = out / "prior-result.json"
        atomic_json(marker, {"measured": "keep"})
        saved = recorded.read_bytes(), marker.read_bytes()
        with patch("opennpu_quant.runner._run_model") as model_run:
            with self.assertRaises(ValueError) as caught:
                run(after, self.paths, formats="csv,json,md")
            model_run.assert_not_called()
        self.assertEqual(saved, (recorded.read_bytes(), marker.read_bytes()))
        self.assertFalse((out / ".state/status.json").exists())
        message = str(caught.exception)
        self.assertIn("--output", message)
        self.assertIn("--force", message)
        self.assertLess(message.index("--output"), message.index("--force"))
        self.assertIn("calibration caches", message)
        self.assertIn("checkpoints may still be reused", message)
        return message

    def test_config_added_removed_and_changed_paths_are_sorted(self):
        before, after = copy.deepcopy(self.config), copy.deepcopy(self.config)
        del before["runtime"]["cuda"]["gpu_mem_limit"]
        del after["activation_cache"]
        after["calibration"]["input_cache"]["enabled"] = False
        message = self.config_conflict(before, after)
        paths = [
            "activation_cache",
            "calibration.input_cache.enabled",
            "runtime.cuda.gpu_mem_limit",
        ]
        self.assertIn("Changed keys: " + ", ".join(paths) + ".", message)
        self.assertNotIn("more)", message)

    def test_changed_keys_are_limited_to_ten_with_remaining_count(self):
        before, after = copy.deepcopy(self.config), copy.deepcopy(self.config)
        updates = {
            "activation_cache.device_bytes": 1024,
            "activation_cache.device_reserve_bytes": 0,
            "activation_cache.host_bytes": 2048,
            "adaround.steps": 20,
            "adaround.batch_size": 2,
            "adaround.window_samples": 4,
            "adaround.window_bytes": 1024,
            "adaround.window_steps": 5,
            "adaround.seed": 2,
            "adaround.learning_rate": 0.002,
            "adaround.regularization": 0.02,
            "adaround.warmup_fraction": 0.3,
        }
        for path, value in updates.items():
            section, name = path.split(".")
            after[section][name] = value
        message = self.config_conflict(before, after)
        paths = sorted(updates)
        self.assertIn("Changed keys: " + ", ".join(paths[:10]) + " (+2 more).", message)
        for path in paths[10:]:
            self.assertNotIn(path, message)

    def test_unchanged_configuration_still_reuses_verified_results(self):
        from tests.test_result_reliability import fixture

        paths, config = fixture(self.root)
        with contextlib.redirect_stdout(io.StringIO()):
            run(config, paths, formats="csv,json,md")
        out = paths.runs / config["name"]
        complete = out / ".state/toy/pot_rtn/complete.json"
        original = complete.read_bytes()
        with (
            patch("opennpu_quant.runner._collect_statistics") as calibration,
            patch("opennpu_quant.runner._rtn_from_statistics") as quantization,
            patch("opennpu_quant.runner.evaluate") as evaluation,
        ):
            run(config, paths, formats="csv,json,md")
            calibration.assert_not_called()
            quantization.assert_not_called()
            evaluation.assert_not_called()
        self.assertEqual(original, complete.read_bytes())
        self.assertEqual(
            {"identity", "result_sha256", "model_sha256", "files"},
            set(read_json(complete)),
        )
        self.assertEqual(
            "reused",
            read_json(out / ".state/status.json")["models"]["toy"]["conditions"][
                "pot_rtn"
            ]["state"],
        )

    def test_opaque_identity_conflict_lists_candidates_without_inventing_cause(self):
        from tests.test_result_reliability import fixture

        paths, config = fixture(self.root)
        with contextlib.redirect_stdout(io.StringIO()):
            run(config, paths, formats="csv,json,md")
        out = paths.runs / config["name"]
        saved = {
            p: p.read_bytes()
            for p in out.rglob("*.json")
            if p.name in ("complete.json", "result.json")
        }
        with patch("opennpu_quant.runner.code_identity", return_value="different-code"):
            with self.assertRaises(ValueError) as caught:
                run(config, paths, formats="csv,json,md")
        message = str(caught.exception)
        for word in (
            "identity",
            "fp32",
            "Possible causes",
            "code",
            "model",
            "inputs",
            "settings",
            "exact cause",
        ):
            self.assertIn(word, message)
        self.assertIn("--output", message)
        self.assertIn("--force", message)
        self.assertLess(message.index("--output"), message.index("--force"))
        self.assertEqual(saved, {p: p.read_bytes() for p in saved})
        self.assertEqual("failed", read_json(out / ".state/status.json")["state"])

    def test_force_keeps_existing_bypass_behavior(self):
        before = copy.deepcopy(self.config)
        before["evaluation"]["limit"] = 1
        out = self.paths.runs / self.config["name"]
        atomic_json(
            out / ".state/settings.json",
            dict(schema_version=2, mode="generate", config=before),
        )
        with (
            patch("opennpu_quant.runner._run_model") as model_run,
            patch(
                "opennpu_quant.runner.report_from_settings_locked",
                return_value={"mean_recovery": {}},
            ),
        ):
            run(self.config, self.paths, force=True, formats="csv,json,md")
        self.assertEqual(len(self.config["models"]), model_run.call_count)
        self.assertEqual(self.config, read_json(out / ".state/settings.json")["config"])


if __name__ == "__main__":
    unittest.main()
