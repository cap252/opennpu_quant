"""Calibration on source inputs: a fixed-input network calibrated through its traced network."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
import yaml

from opennpu_quant.configuration import validate
from opennpu_quant.quant.adaround import _encodings
from opennpu_quant.runner import run
from tests.test_result_reliability import fixture

PREPROCESS = dict(
    kind="letterbox_dynamic", size=8, pad_value=114, stride=4, rectangular=False
)


def network(height, width, extra=False):
    """Conv features pooled into a classifier, so the traced network reads any size.

    Like a real trace, the traced network computes its Reshape target from Shape nodes,
    which the fixed network holds as a constant. Its node indices, and the index-based
    names of encoded weights, therefore differ from the fixed network's.
    """
    rng = np.random.default_rng(3)
    traced = isinstance(height, str)
    nodes = [
        h.make_node("Conv", ["images", "w", "b"], ["c"], name="conv", pads=[1] * 4),
        h.make_node("Relu", ["c"], ["r"], name="relu"),
        h.make_node("GlobalAveragePool", ["r"], ["p"], name="pool"),
        h.make_node("Reshape", ["p", "shape"], ["f"], name="flatten"),
        h.make_node("Gemm", ["f", "gw", "gb"], ["logits"], name="classifier"),
    ]
    inits = [
        nh.from_array(rng.normal(size=(8, 3, 3, 3)).astype(np.float32), "w"),
        nh.from_array(rng.normal(size=8).astype(np.float32) * 0.1, "b"),
        nh.from_array(rng.normal(size=(8, 6)).astype(np.float32), "gw"),
        nh.from_array(np.zeros(6, np.float32), "gb"),
    ]
    if traced:
        nodes[:0] = [
            h.make_node("Shape", ["images"], ["dims"], name="dims"),
            h.make_node("Gather", ["dims", "zero"], ["batch"], name="batch"),
            h.make_node("Unsqueeze", ["batch", "axes"], ["batch1"], name="batch1"),
            h.make_node("Concat", ["batch1", "rest"], ["shape"], name="target", axis=0),
        ]
        inits += [
            nh.from_array(np.array(0, np.int64), "zero"),
            nh.from_array(np.array([0], np.int64), "axes"),
            nh.from_array(np.array([-1], np.int64), "rest"),
        ]
    else:
        inits.append(nh.from_array(np.array([1, -1], np.int64), "shape"))
    if extra:
        at = next(i for i, n in enumerate(nodes) if n.name == "pool")
        nodes.insert(at, h.make_node("Conv", ["r", "w2"], ["r2"], name="extra"))
        nodes[at + 1].input[0] = "r2"
        inits.append(nh.from_array(np.eye(8, dtype=np.float32)[:, :, None, None], "w2"))
    graph = h.make_graph(
        nodes,
        "toy",
        [h.make_tensor_value_info("images", 1, [1, 3, height, width])],
        [h.make_tensor_value_info("logits", 1, [1, 6])],
        inits,
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def source_fixture(root, *, extra=False):
    """toy: fixed 4x4 network with a traced calibration network. ref: the traced network
    as an ordinary model with the source preprocessing."""
    paths, config = fixture(root)
    directory = paths.models / "toy"
    onnx.save(network(4, 4), directory / "network.onnx")
    onnx.save(network("height", "width", extra), directory / "calibration.onnx")
    recipe = yaml.safe_load((directory / "recipe.yaml").read_text())
    recipe["export"]["dynamic_spatial"] = True
    recipe["calibration"] = dict(network="calibration.onnx", preprocess=PREPROCESS)
    (directory / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    reference = paths.models / "ref"
    reference.mkdir()
    onnx.save(network("height", "width"), reference / "network.onnx")
    recipe = {k: v for k, v in recipe.items() if k != "calibration"}
    recipe.update(name="ref", preprocess=PREPROCESS)
    recipe["input"]["shape"] = [1, 3, "height", "width"]
    (reference / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    config["models"] = ["toy", "ref"]
    config["percentiles"]["ref"] = config["percentiles"]["toy"]
    config["calibration"]["source_inputs"] = ["toy"]
    config["output"]["save_qdq_models"] = True
    config["evaluation"]["limit"] = 1
    # Enough steps and rate that AdaRound changes codes of the toy layers.
    config["adaround"].update(
        steps=40,
        learning_rate=0.05,
        warmup_fraction=0.0,
        batch_size=2,
        window_samples=2,
        window_steps=2,
        device="cpu",
    )
    return paths, config


def parameters(path):
    """Activation encodings and operator-paired encoded inputs, by value."""
    return _encodings(onnx.load(path))


class SourceInputTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is not installed")
    def test_fixed_network_takes_the_traced_network_quantization(self):
        for sharing in ("legacy", "groups"):
            with self.subTest(sharing), tempfile.TemporaryDirectory() as tmp:
                paths, config = source_fixture(Path(tmp))
                config["schemes"]["pot"]["quantizer_sharing"] = sharing
                config["conditions"]["pot_adaround"] = dict(scheme="pot", adaround=True)
                run(config, paths)
                state = paths.runs / config["name"] / ".state"
                for condition in ("pot_rtn", "pot_adaround"):
                    toy = parameters(state / "toy" / condition / "model.onnx")
                    ref = parameters(state / "ref" / condition / "model.onnx")
                    self.assertEqual({"conv", "classifier"}, set(toy[1]))
                    self.assertEqual(ref, toy)
                rtn = parameters(state / "toy/pot_rtn/model.onnx")
                codes = parameters(state / "toy/pot_adaround/model.onnx")
                self.assertNotEqual(rtn, codes)
                names = [
                    {
                        t.name
                        for t in onnx.load(
                            state / m / "pot_rtn/model.onnx"
                        ).graph.initializer
                    }
                    for m in ("toy", "ref")
                ]
                self.assertNotEqual(*names)
                audit = json.loads(
                    (state / "toy/pot_adaround/quantization.json").read_text()
                )
                self.assertEqual("calibration", audit["adaround"]["network"])
                folded = onnx.load(state / "toy/pot_rtn/model.onnx")
                dims = folded.graph.input[0].type.tensor_type.shape.dim
                self.assertEqual([4, 4], [d.dim_value for d in dims[2:]])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is not installed")
    def test_calibration_network_changes_generation_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = source_fixture(Path(tmp))
            config["models"] = ["toy"]
            config["conditions"]["pot_adaround"] = dict(scheme="pot", adaround=True)
            state = paths.runs / config["name"] / ".state" / "toy"
            conditions = ("fp32", "pot_rtn", "pot_adaround")

            def results():
                return {
                    c: json.loads((state / c / "result.json").read_text())
                    for c in conditions
                }

            run(config, paths)
            first = results()
            # The source preprocessing feeds only calibration and AdaRound. It is
            # part of the INT8 generation identity, so a forced rerun after a
            # change starts a new generation instead of the earlier checkpoint.
            recipe_path = paths.models / "toy" / "recipe.yaml"
            recipe = yaml.safe_load(recipe_path.read_text())
            recipe["calibration"]["preprocess"]["size"] = 12
            recipe_path.write_text(yaml.safe_dump(recipe))
            run(config, paths, force=True)
            second = results()
            self.assertEqual(first["fp32"]["identity"], second["fp32"]["identity"])
            self.assertEqual(
                first["fp32"]["evaluation_identity"],
                second["fp32"]["evaluation_identity"],
            )
            self.assertNotIn("calibration", second["fp32"]["graph_identities"])
            for condition in conditions[1:]:
                self.assertIn("calibration", second[condition]["graph_identities"])
                self.assertNotEqual(
                    first[condition]["model_generation"]["identity"],
                    second[condition]["model_generation"]["identity"],
                )

    def test_fp32_runs_do_not_read_the_calibration_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = source_fixture(Path(tmp))
            config["models"] = ["toy"]
            config["conditions"] = {"fp32": config["conditions"]["fp32"]}
            (paths.models / "toy" / "calibration.onnx").unlink()
            run(config, paths)
            result = json.loads(
                (
                    paths.runs / config["name"] / ".state/toy/fp32/result.json"
                ).read_text()
            )
            self.assertEqual("completed", result["state"])

    def test_differing_calibration_network_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = source_fixture(Path(tmp), extra=True)
            config["models"] = ["toy"]
            config["schemes"]["pot"]["quantizer_sharing"] = "groups"
            with self.assertRaisesRegex(ValueError, "observations differ"):
                run(config, paths)

    def test_source_inputs_name_known_models_with_a_calibration_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, config = source_fixture(Path(tmp))
            for sources, message in (
                (["other"], "unknown models: other"),
                (["toy", "toy"], "distinct model names"),
                (["ref"], "no calibration network"),
            ):
                config["calibration"]["source_inputs"] = sources
                with self.subTest(sources), self.assertRaisesRegex(ValueError, message):
                    validate(config, models_dir=paths.models)
            # A listed model outside the selection is ignored, as with a preset and --models.
            config["calibration"]["source_inputs"] = ["toy"]
            config["models"] = ["ref"]
            validate(config, models_dir=paths.models)


if __name__ == "__main__":
    unittest.main()
