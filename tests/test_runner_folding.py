"""Placement-specific folding checks across generation, reuse and ordered evaluation."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper

from opennpu_quant import runner
from opennpu_quant._io import read_json
from opennpu_quant.graph import folding
from tests.test_result_reliability import fixture


def unfolded_source(paths):
    path = paths.models / "toy/network.onnx"
    model = onnx.load(path)
    graph = model.graph
    graph.node[0].input[0] = "scaled"
    graph.node.insert(
        0, helper.make_node("Conv", ["images", "kernel"], ["conv"], group=3)
    )
    graph.node.insert(
        1, helper.make_node("Mul", ["conv", "factor"], ["scaled"], name="affine")
    )
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.ones((3, 1, 1, 1), np.float32), "kernel"),
            numpy_helper.from_array(np.full((1, 3, 1, 1), 2, np.float32), "factor"),
        ]
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


class RunnerFoldingTests(unittest.TestCase):
    def test_mixed_plans_share_one_scan_on_cold_and_disk_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = fixture(Path(tmp))
            for name, scope in (("group_all", "all"), ("group_basic", "basic")):
                config["schemes"][name] = dict(
                    config["schemes"]["pot"],
                    scope=scope,
                    quantizer_sharing="groups",
                    percentile=99.9,
                )
                config["conditions"][name] = {"scheme": name}
            for stage in ("cold", "statistics"):
                config["name"] = stage
                with (
                    self.subTest(stage=stage),
                    patch.object(folding, "unfolded", wraps=folding.unfolded) as scan,
                    patch.object(
                        runner, "_collect_statistics", wraps=runner._collect_statistics
                    ) as collect,
                ):
                    runner.run(config, paths)
                    self.assertEqual(1, scan.call_count)
                    self.assertEqual(3 if stage == "cold" else 0, collect.call_count)

    def test_unfolded_source_fails_before_fp32_and_feed_consumption(self):
        for sharing in ("legacy", "groups"):
            with self.subTest(sharing=sharing), tempfile.TemporaryDirectory() as tmp:
                paths, config = fixture(Path(tmp))
                unfolded_source(paths)
                config["schemes"]["pot"]["quantizer_sharing"] = sharing
                with (
                    patch.object(
                        runner,
                        "evaluate",
                        side_effect=AssertionError("early inference"),
                    ),
                    patch.object(
                        runner.Dataset,
                        "samples",
                        side_effect=AssertionError("early feeds"),
                    ),
                    patch.object(folding, "unfolded", wraps=folding.unfolded) as scan,
                    self.assertRaisesRegex(ValueError, "folded.*affine"),
                ):
                    runner.run(config, paths)
                self.assertEqual(1, scan.call_count)
                state = paths.runs / config["name"] / ".state"
                conditions = read_json(state / "status.json")["models"]["toy"][
                    "conditions"
                ]
                self.assertEqual("failed", conditions["pot_rtn"]["state"])
                self.assertEqual("folding", conditions["pot_rtn"]["phase"])
                self.assertEqual("pending", conditions["fp32"]["state"])
                self.assertFalse((state / "toy/fp32/result.json").exists())

    def test_status_identifies_the_condition_while_folding(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = fixture(Path(tmp))
            status = paths.runs / config["name"] / ".state/status.json"
            snapshots = {}
            unfold = folding.unfolded
            evaluate = runner._ModelRun._evaluate

            def snapshot():
                return {
                    name: (row["state"], row.get("phase"))
                    for name, row in read_json(status)["models"]["toy"][
                        "conditions"
                    ].items()
                }

            def scan(model):
                snapshots["folding"] = snapshot()
                return unfold(model)

            def measure(job, network, directory):
                snapshots[directory.name] = snapshot()
                return evaluate(job, network, directory)

            with (
                patch.object(folding, "unfolded", scan),
                patch.object(runner._ModelRun, "_evaluate", measure),
            ):
                runner.run(config, paths)
            self.assertEqual(
                {"fp32": ("pending", None), "pot_rtn": ("running", "folding")},
                snapshots["folding"],
            )
            self.assertEqual(
                {"fp32": ("running", None), "pot_rtn": ("pending", None)},
                snapshots["fp32"],
            )
            self.assertEqual(
                {"fp32": ("completed", None), "pot_rtn": ("running", None)},
                snapshots["pot_rtn"],
            )
            self.assertEqual({("completed", None)}, set(snapshot().values()))

    def test_condition_time_includes_its_preflight_and_its_own_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = fixture(Path(tmp))
            elapsed = 0
            unfold = folding.unfolded
            evaluate = runner._ModelRun._evaluate

            def scan(model):
                nonlocal elapsed
                elapsed += 9
                return unfold(model)

            def measure(job, network, directory):
                nonlocal elapsed
                elapsed += 3 if directory.name == "fp32" else 5
                return evaluate(job, network, directory)

            with (
                patch.object(
                    runner, "time", SimpleNamespace(monotonic=lambda: elapsed)
                ),
                patch.object(folding, "unfolded", scan),
                patch.object(runner._ModelRun, "_evaluate", measure),
            ):
                runner.run(config, paths)
            records = paths.runs / config["name"] / ".state/toy"
            self.assertEqual(3, read_json(records / "fp32/result.json")["elapsed_s"])
            self.assertEqual(
                14, read_json(records / "pot_rtn/result.json")["elapsed_s"]
            )

    def test_preflight_binds_external_weights_to_the_selected_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = fixture(Path(tmp), external=True)
            connections = runner._ModelRun.connections
            weights = paths.models / "toy/weights.bin"

            def replace_weights(job):
                result = connections(job)
                with weights.open("r+b") as file:
                    first_byte = file.read(1)[0]
                    file.seek(0)
                    file.write(bytes([first_byte ^ 1]))
                return result

            with (
                patch.object(runner._ModelRun, "connections", replace_weights),
                patch.object(
                    runner, "evaluate", side_effect=AssertionError("early inference")
                ),
                self.assertRaisesRegex(ValueError, "Network changed"),
            ):
                runner.run(config, paths)

    def test_fp32_and_independent_can_run_an_unfolded_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = fixture(Path(tmp))
            unfolded_source(paths)
            config["schemes"]["pot"].update(
                placement="independent", fuse_activations=False
            )
            with patch.object(
                folding, "unfolded", side_effect=AssertionError("unexpected scan")
            ):
                runner.run(config, paths)
                config["conditions"] = {"fp32": {}}
                config["name"] = "fp32_only"
                runner.run(config, paths)

    def test_verified_evaluations_and_saved_models_do_not_rescan(self):
        for save in (False, True):
            with self.subTest(save=save), tempfile.TemporaryDirectory() as tmp:
                paths, config = fixture(Path(tmp))
                config["output"]["save_qdq_models"] = save
                runner.run(config, paths)
                with patch.object(
                    folding, "unfolded", side_effect=AssertionError("unexpected scan")
                ):
                    runner.run(config, paths)
                    if save:
                        config["evaluation"]["limit"] = 1
                        runner.run(config, paths)
                if save:
                    generated = (
                        paths.runs / config["name"] / ".state/toy/pot_rtn/result.json"
                    )
                    self.assertEqual(
                        "reused", read_json(generated)["model_generation"]["state"]
                    )
                with patch.object(folding, "unfolded", wraps=folding.unfolded) as scan:
                    runner.run(config, paths, force=True)
                    self.assertEqual(1, scan.call_count)
