"""Network cleanup preserves numerical behavior, host boundaries and mutable defaults."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from opennpu_quant.export.finalize import finalize, outputs, simplify
from opennpu_quant.graph.folding import unfolded


def model(nodes, tensors=(), shape=(1, 1, 4, 4), output_shape=None, extra_inputs=()):
    return h.make_model(
        h.make_graph(
            nodes,
            "cleanup",
            [h.make_tensor_value_info("images", 1, shape), *extra_inputs],
            [h.make_tensor_value_info("output", 1, output_shape or shape)],
            list(tensors),
        ),
        ir_version=8,
        opset_imports=[h.make_opsetid("", 18)],
    )


class NetworkSimplifyTests(unittest.TestCase):
    recipe = dict(
        name="cleanup_fixture",
        task="detection",
        export=dict(family="fixture"),
        graphs=dict(network="network.onnx"),
    )

    def export(self, graph, feeds, recipe=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            onnx.save(graph, root / "raw.onnx")
            recipe = recipe or self.recipe
            proof = finalize(
                root / "raw.onnx", recipe, feeds, outputs(graph, feeds), root
            )
            return proof, {
                role: onnx.load(root / file) for role, file in recipe["graphs"].items()
            }

    def test_network_noops_are_removed_even_when_full_graph_simplify_is_disabled(self):
        graph = model(
            [
                h.make_node("AveragePool", ["images"], ["pooled"], kernel_shape=[4, 4]),
                h.make_node("Reshape", ["pooled", "shape"], ["before_conv"]),
                h.make_node("Conv", ["before_conv", "weight"], ["convolved"]),
                h.make_node("Relu", ["convolved"], ["activated"]),
                h.make_node("Reshape", ["activated", "shape"], ["features"]),
                h.make_node(
                    "Reshape", ["features", "shape"], ["output"], name="host_reshape"
                ),
            ],
            [
                nh.from_array(np.array([1, 1, 1, 1], np.int64), "shape"),
                nh.from_array(np.ones((1, 1, 1, 1), np.float32), "weight"),
            ],
            output_shape=(1, 1, 1, 1),
        )
        for full_setting in ({}, {"simplify": False}):
            recipe = copy.deepcopy(self.recipe)
            recipe["export"].update(
                full_setting,
                split=dict(network_input="images", network_outputs=["features"]),
            )
            recipe["graphs"]["postprocess"] = "postprocess.onnx"
            with self.subTest(full_setting=full_setting):
                proof, graphs = self.export(
                    graph,
                    [{"images": np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)}],
                    recipe,
                )
                self.assertNotIn(
                    "Reshape", [n.op_type for n in graphs["network"].graph.node]
                )
                self.assertEqual(
                    ["Reshape"], [n.op_type for n in graphs["postprocess"].graph.node]
                )
                self.assertEqual(
                    ["features"], [v.name for v in graphs["network"].graph.output]
                )
                self.assertGreaterEqual(
                    proof["transformations"]["network_simplify_passes"], 1
                )
                self.assertEqual(
                    {"features": 0.0}, proof["checks"][0]["network_simplify"]
                )

    def test_dynamic_input_contract_and_multiple_shapes_are_preserved(self):
        graph = model(
            [
                h.make_node("Identity", ["images"], ["alias"]),
                h.make_node("Relu", ["alias"], ["output"]),
            ],
            shape=(1, 1, "height", "width"),
        )
        feeds = [
            {"images": np.arange(n * m, dtype=np.float32).reshape(1, 1, n, m) - 2}
            for n, m in ((2, 3), (5, 2))
        ]
        proof, graphs = self.export(graph, feeds)
        self.assertEqual(
            graph.graph.input[0].type, graphs["network"].graph.input[0].type
        )
        self.assertNotIn("Identity", [n.op_type for n in graphs["network"].graph.node])
        self.assertTrue(
            all(c["network_simplify"] == {"output": 0.0} for c in proof["checks"])
        )

    def test_simplify_preserves_initializer_defaults_and_caller_graph(self):
        graph = model(
            [h.make_node("Add", ["images", "offset"], ["output"])],
            [nh.from_array(np.asarray(1, np.float32), "offset")],
            extra_inputs=[h.make_tensor_value_info("offset", 1, [])],
        )
        original = graph.SerializeToString()
        result, _ = simplify(graph, self.recipe)
        self.assertEqual(original, graph.SerializeToString())
        self.assertIn("offset", [v.name for v in result.graph.input])
        value = np.ones((1, 1, 4, 4), np.float32)
        for feed, want in (
            ({"images": value}, 2),
            ({"images": value, "offset": np.asarray(4, np.float32)}, 5),
        ):
            np.testing.assert_array_equal(
                outputs(result, [feed])[0]["output"], np.full_like(value, want)
            )

    def test_recipe_optimizer_exclusion_preserves_zero_padding_with_negative_inputs(
        self,
    ):
        graph = model(
            [
                h.make_node("Pad", ["images", "pads", "zero"], ["padded"]),
                h.make_node(
                    "MaxPool",
                    ["padded"],
                    ["output"],
                    kernel_shape=[2, 2],
                    strides=[1, 1],
                ),
            ],
            [
                nh.from_array(np.array([0, 0, 0, 0, 0, 0, 1, 1], np.int64), "pads"),
                nh.from_array(np.asarray(0, np.float32), "zero"),
            ],
            shape=(1, 1, 2, 2),
        )
        recipe = copy.deepcopy(self.recipe)
        recipe["export"]["skipped_optimizers"] = ["fuse_pad_into_pool"]
        feed = {"images": np.full((1, 1, 2, 2), -2, np.float32)}
        _, graphs = self.export(graph, [feed], recipe)
        self.assertIn("Pad", [n.op_type for n in graphs["network"].graph.node])
        np.testing.assert_array_equal(
            outputs(graphs["network"], [feed])[0]["output"],
            np.array([[[[-2, 0], [0, 0]]]], np.float32),
        )

    def test_cleanup_folds_operators_exposed_by_shape_computed_reshape(self):
        for tail in ("Mul", "BatchNormalization"):
            with self.subTest(tail=tail):
                tensors = [
                    nh.from_array(np.ones((1, 1, 1, 1), np.float32), "weight"),
                    nh.from_array(np.array([2], np.float32), "scale"),
                ]
                if tail == "Mul":
                    inputs = ["reshaped", "scale"]
                else:
                    inputs = ["reshaped", "scale", "bias", "mean", "variance"]
                    tensors.extend(
                        nh.from_array(np.array([value], np.float32), name)
                        for name, value in (("bias", 1), ("mean", 0), ("variance", 1))
                    )
                graph = model(
                    [
                        h.make_node("Conv", ["images", "weight"], ["convolved"]),
                        h.make_node("Shape", ["images"], ["shape"]),
                        h.make_node("Reshape", ["convolved", "shape"], ["reshaped"]),
                        h.make_node(tail, inputs, ["output"]),
                    ],
                    tensors,
                )
                _, graphs = self.export(
                    graph, [{"images": np.ones((1, 1, 4, 4), np.float32)}]
                )
                self.assertEqual(
                    ["Conv"], [n.op_type for n in graphs["network"].graph.node]
                )
                self.assertEqual([], unfolded(graphs["network"]))

    def test_initializer_override_survives_constant_folding_and_conv_fusion(self):
        for pattern in ("partial_constant_path", "conv_bias"):
            with self.subTest(pattern=pattern):
                if pattern == "partial_constant_path":
                    nodes = [
                        h.make_node("Mul", ["offset", "two"], ["doubled"]),
                        h.make_node("Add", ["images", "doubled"], ["shifted"]),
                        h.make_node("Add", ["shifted", "offset"], ["output"]),
                    ]
                    tensors = [nh.from_array(np.asarray(2, np.float32), "two")]
                    shape = []
                else:
                    nodes = [
                        h.make_node("Conv", ["images", "weight"], ["convolved"]),
                        h.make_node("Add", ["convolved", "offset"], ["output"]),
                    ]
                    tensors = [
                        nh.from_array(np.ones((1, 1, 1, 1), np.float32), "weight")
                    ]
                    shape = [1, 1, 1, 1]
                graph = model(
                    nodes,
                    [*tensors, nh.from_array(np.ones(shape, np.float32), "offset")],
                    extra_inputs=[h.make_tensor_value_info("offset", 1, shape)],
                )
                before = graph.SerializeToString()
                result, _ = simplify(graph, self.recipe)
                self.assertEqual(before, graph.SerializeToString())
                feeds = [{"images": np.ones((1, 1, 4, 4), np.float32)}]
                feeds.append({**feeds[0], "offset": np.full(shape, 4, np.float32)})
                for expected, actual in zip(
                    outputs(graph, feeds), outputs(result, feeds)
                ):
                    np.testing.assert_array_equal(expected["output"], actual["output"])

    def test_simplifier_cannot_change_public_contract_or_defaults(self):
        graph = model(
            [h.make_node("Add", ["images", "offset"], ["output"])],
            [nh.from_array(np.asarray(1, np.float32), "offset")],
            extra_inputs=[h.make_tensor_value_info("offset", 1, [])],
        )
        for mutation, message in (
            ("input", "graph input contract"),
            ("output", "graph output names or dtypes"),
            ("default", "runtime-overridable initializer defaults"),
        ):

            def changed(candidate, **kwargs):
                if mutation == "input":
                    del candidate.graph.input[-1]
                elif mutation == "output":
                    candidate.graph.output[0].name = "renamed"
                else:
                    del candidate.graph.initializer[:]
                    candidate.graph.initializer.append(
                        nh.from_array(np.asarray(4, np.float32), "offset")
                    )
                return candidate, True

            with (
                self.subTest(mutation=mutation),
                patch("onnxsim.simplify", side_effect=changed),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    simplify(graph, self.recipe)

    def test_numerically_changed_cleanup_fails_before_saving(self):
        graph = model(
            [h.make_node("Add", ["images", "offset"], ["output"])],
            [nh.from_array(np.asarray(1, np.float32), "offset")],
        )
        feeds = [{"images": np.ones((1, 1, 4, 4), np.float32)}]

        def changed(candidate, **kwargs):
            candidate.graph.initializer[0].CopyFrom(
                nh.from_array(np.asarray(2, np.float32), "offset")
            )
            return candidate, True

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            onnx.save(graph, root / "raw.onnx")
            refs = outputs(graph, feeds)
            with (
                patch("onnxsim.simplify", side_effect=changed),
                self.assertRaisesRegex(
                    ValueError, "Network simplification changed fixture outputs"
                ),
            ):
                finalize(root / "raw.onnx", self.recipe, feeds, refs, root)
            self.assertFalse((root / "network.onnx").exists())


if __name__ == "__main__":
    unittest.main()
