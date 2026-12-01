import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import helper, numpy_helper

from opennpu_quant._io import sha256
import opennpu_quant.export.finalize as finalize_module
from opennpu_quant.export.finalize import finalize, outputs
from opennpu_quant.export import fixed_input
from opennpu_quant.export.fixed_input import check_fixtures, fold, shape_subgraph
from tools.fold_fixed_spatial import convert, main

TENSOR = onnx.TensorProto


def model(nodes, inputs, outputs, inits):
    graph = helper.make_graph(nodes, "g", inputs, outputs, inits)
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )


def segmentation():
    """Conv features plus a pooled branch resized to the feature size, like an ASPP pool."""
    weight = numpy_helper.from_array(
        np.random.default_rng(0).normal(size=(4, 3, 1, 1)).astype(np.float32), "w"
    )
    return model(
        [
            helper.make_node("Conv", ["images", "w"], ["c"]),
            helper.make_node("GlobalAveragePool", ["c"], ["p"]),
            helper.make_node("Shape", ["c"], ["s"]),
            helper.make_node("Gather", ["s", "two"], ["h"]),
            helper.make_node("Gather", ["s", "three"], ["w_"]),
            helper.make_node("Unsqueeze", ["h", "axes"], ["h1"]),
            helper.make_node("Unsqueeze", ["w_", "axes"], ["w1"]),
            helper.make_node("Concat", ["prefix", "h1", "w1"], ["sizes"], axis=0),
            helper.make_node("Resize", ["p", "", "", "sizes"], ["r"], mode="nearest"),
            helper.make_node("Add", ["c", "r"], ["logits"]),
        ],
        [
            helper.make_tensor_value_info(
                "images", TENSOR.FLOAT, [1, 3, "height", "width"]
            )
        ],
        [
            helper.make_tensor_value_info(
                "logits", TENSOR.FLOAT, [1, 4, "height", "width"]
            )
        ],
        [
            weight,
            numpy_helper.from_array(np.array(2, np.int64), "two"),
            numpy_helper.from_array(np.array(3, np.int64), "three"),
            numpy_helper.from_array(np.array([0], np.int64), "axes"),
            numpy_helper.from_array(np.array([1, 4], np.int64), "prefix"),
        ],
    )


def detector():
    """A head output and its shape for the host grid, like a split YOLO detector."""
    network = model(
        [
            helper.make_node("Relu", ["images"], ["head"]),
            helper.make_node("Shape", ["head"], ["head_shape"]),
        ],
        [
            helper.make_tensor_value_info(
                "images", TENSOR.FLOAT, [1, 3, "height", "width"]
            )
        ],
        [
            helper.make_tensor_value_info(
                "head", TENSOR.FLOAT, [1, 3, "height", "width"]
            ),
            helper.make_tensor_value_info("head_shape", TENSOR.INT64, [4]),
        ],
        [],
    )
    post = model(
        [
            helper.make_node("Gather", ["head_shape", "two"], ["ny"]),
            helper.make_node("Range", ["zero", "ny", "one"], ["grid"]),
            helper.make_node("Cast", ["grid"], ["grid_f"], to=TENSOR.FLOAT),
            helper.make_node("Unsqueeze", ["grid_f", "axes"], ["grid_y"]),
            helper.make_node("Add", ["head", "grid_y"], ["predictions"]),
        ],
        [
            helper.make_tensor_value_info(
                "head", TENSOR.FLOAT, [1, 3, "height", "width"]
            ),
            helper.make_tensor_value_info("head_shape", TENSOR.INT64, [4]),
        ],
        [
            helper.make_tensor_value_info(
                "predictions", TENSOR.FLOAT, [1, 3, "height", "width"]
            )
        ],
        [
            numpy_helper.from_array(np.array(2, np.int64), "two"),
            numpy_helper.from_array(np.array(0, np.int64), "zero"),
            numpy_helper.from_array(np.array(1, np.int64), "one"),
            numpy_helper.from_array(np.array([1], np.int64), "axes"),
        ],
    )
    return network, post


def labelled_detector():
    """detector() whose host graph also reads an input-dependent integer output."""
    network = model(
        [
            helper.make_node("Relu", ["images"], ["head"]),
            helper.make_node("ArgMax", ["head"], ["label"], axis=1, keepdims=1),
            helper.make_node("Shape", ["head"], ["head_shape"]),
        ],
        [
            helper.make_tensor_value_info(
                "images", TENSOR.FLOAT, [1, 3, "height", "width"]
            )
        ],
        [
            helper.make_tensor_value_info(
                "head", TENSOR.FLOAT, [1, 3, "height", "width"]
            ),
            helper.make_tensor_value_info(
                "label", TENSOR.INT64, [1, 1, "height", "width"]
            ),
            helper.make_tensor_value_info("head_shape", TENSOR.INT64, [4]),
        ],
        [],
    )
    _, post = detector()
    post.graph.input.append(
        helper.make_tensor_value_info("label", TENSOR.INT64, [1, 1, "height", "width"])
    )
    post.graph.node[-1].output[0] = "shifted"
    post.graph.node.extend(
        [
            helper.make_node("Cast", ["label"], ["label_f"], to=TENSOR.FLOAT),
            helper.make_node("Add", ["shifted", "label_f"], ["predictions"]),
        ]
    )
    return network, post


def folder(root, network, post=None, outputs=None):
    root.mkdir(parents=True)
    onnx.save(network, str(root / "network.onnx"))
    files = {"network.onnx": sha256(root / "network.onnx")}
    if post is not None:
        onnx.save(post, str(root / "postprocess.onnx"))
        files["postprocess.onnx"] = sha256(root / "postprocess.onnx")
    manifest = {"files": files, "network_input_map": {"images": "images"}}
    if outputs is not None:
        manifest["network_outputs"] = outputs
    (root / "model.json").write_text(json.dumps(manifest))


CALIBRATION = dict(
    network="calibration.onnx", preprocess=dict(kind="letterbox_dynamic")
)


def recipe(shape, calibration=None):
    value = dict(
        name="fixed_fixture",
        task="segmentation",
        input=dict(shape=shape, layout="NCHW"),
        export=dict(family="fixture", dynamic_spatial=True),
        graphs=dict(network="network.onnx"),
    )
    if calibration:
        value["calibration"] = calibration
    return value


def export(root, fixed, size=16, calibration=None):
    """finalize() on the dynamic segmentation trace with two fixtures of one size."""
    raw = segmentation()
    rng = np.random.default_rng(0)
    shape = (1, 3, size, size)
    feeds = [{"images": rng.normal(size=shape).astype(np.float32)} for _ in range(2)]
    onnx.save(raw, str(root / "raw.onnx"))
    return finalize(
        root / "raw.onnx", recipe(fixed, calibration), feeds, outputs(raw, feeds), root
    )


class FoldFixedSpatialTests(unittest.TestCase):
    def test_export_folds_a_dynamic_trace_at_the_fixed_recipe_input(self):
        with tempfile.TemporaryDirectory() as temp:
            result = export(Path(temp), [1, 3, 16, 16])
            network = onnx.load(str(Path(temp) / "network.onnx"))
        self.assertEqual(
            [1, 3, 16, 16],
            [d.dim_value for d in network.graph.input[0].type.tensor_type.shape.dim],
        )
        self.assertEqual([], shape_subgraph(network)[1])
        record = result["transformations"]["fixed_input"]
        self.assertEqual(2, record["fixtures_identical"])
        self.assertTrue(record["outputs_identical"])
        self.assertEqual(["logits"], result["network_outputs"])

    def test_export_keeps_the_trace_as_the_calibration_network(self):
        with tempfile.TemporaryDirectory() as temp:
            export(Path(temp), [1, 3, 16, 16], calibration=CALIBRATION)
            traced = onnx.load(str(Path(temp) / "calibration.onnx"))
            network = onnx.load(str(Path(temp) / "network.onnx"))
        dims = traced.graph.input[0].type.tensor_type.shape.dim
        self.assertEqual(["height", "width"], [d.dim_param for d in dims[2:]])
        self.assertTrue(shape_subgraph(traced)[1])
        self.assertEqual([], shape_subgraph(network)[1])
        weights = {t.name: t.raw_data for t in network.graph.initializer}
        for tensor in traced.graph.initializer:
            if tensor.name in weights:
                self.assertEqual(weights[tensor.name], tensor.raw_data)

    def test_symbolic_recipe_input_keeps_the_dynamic_graph(self):
        with tempfile.TemporaryDirectory() as temp:
            result = export(Path(temp), [1, 3, "height", "width"])
            network = onnx.load(str(Path(temp) / "network.onnx"))
        self.assertNotIn("fixed_input", result["transformations"])
        dims = network.graph.input[0].type.tensor_type.shape.dim
        self.assertEqual(["height", "width"], [d.dim_param for d in dims[2:]])

    def test_only_fixed_input_exports_scale_the_partition_tolerance(self):
        for shape, scaled in (
            ([1, 3, 16, 16], True),
            ([1, 3, "height", "width"], False),
        ):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as temp:
                with mock.patch.object(
                    finalize_module, "compare", wraps=finalize_module.compare
                ) as spy:
                    export(Path(temp), shape)
                used = [call.kwargs.get("scaled", False) for call in spy.call_args_list]
                self.assertEqual(scaled, any(used))

    def test_export_fixtures_must_have_the_fixed_input_shape(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "fixed input shape"):
                export(Path(temp), [1, 3, 8, 8])
            self.assertFalse((Path(temp) / "network.onnx").exists())

    def test_resize_sizes_fold_to_constants_with_identical_outputs(self):
        source = segmentation()
        static, post, record = fold(source, None, [1, 3, 16, 16])
        self.assertIsNone(post)
        self.assertEqual(
            [1, 3, 16, 16],
            [d.dim_value for d in static.graph.input[0].type.tensor_type.shape.dim],
        )
        self.assertEqual([], shape_subgraph(static)[1])
        self.assertNotIn("Shape", {n.op_type for n in static.graph.node})
        self.assertTrue(record["outputs_identical"])
        self.assertLess(record["nodes_after"], record["nodes_before"])

    def test_shape_outputs_move_into_the_postprocess_graph(self):
        network, post = detector()
        static, folded_post, record = fold(network, post, [1, 3, 8, 12])
        self.assertEqual(["head"], [o.name for o in static.graph.output])
        self.assertEqual(["head"], [i.name for i in folded_post.graph.input])
        self.assertEqual({"head_shape": [1, 3, 8, 12]}, record["shapes_to_postprocess"])
        self.assertEqual([], shape_subgraph(static)[1])

    def test_input_dependent_integer_outputs_stay_network_outputs(self):
        network, post = labelled_detector()
        static, folded_post, record = fold(network, post, [1, 3, 8, 12])
        self.assertEqual(["head", "label"], [o.name for o in static.graph.output])
        self.assertEqual({"head_shape": [1, 3, 8, 12]}, record["shapes_to_postprocess"])
        rng = np.random.default_rng(5)
        feeds = [
            {"images": rng.normal(size=(1, 3, 8, 12)).astype(np.float32)}
            for _ in range(2)
        ]
        self.assertEqual(
            2, check_fixtures((network, post), (static, folded_post), feeds)
        )

    def test_export_rejects_foldable_operators_after_the_fixed_fold(self):
        real = fixed_input.fold

        def with_batch_norm(network, post, shape):
            static, post, record = real(network, post, shape)
            graph = static.graph
            conv = next(i for i, n in enumerate(graph.node) if n.op_type == "Conv")
            source = graph.node[conv].output[0]
            for node in graph.node:
                node.input[:] = [
                    f"{source}_bn" if x == source else x for x in node.input
                ]
            graph.initializer.extend(
                numpy_helper.from_array(value, name)
                for name, value in (
                    ("bn_scale", np.ones(4, np.float32)),
                    ("bn_bias", np.zeros(4, np.float32)),
                    ("bn_mean", np.zeros(4, np.float32)),
                    ("bn_var", np.ones(4, np.float32)),
                )
            )
            graph.node.insert(
                conv + 1,
                helper.make_node(
                    "BatchNormalization",
                    [source, "bn_scale", "bn_bias", "bn_mean", "bn_var"],
                    [f"{source}_bn"],
                ),
            )
            return static, post, record

        with tempfile.TemporaryDirectory() as temp:
            with mock.patch.object(fixed_input, "fold", with_batch_norm):
                with self.assertRaisesRegex(ValueError, "fold into Conv"):
                    export(Path(temp), [1, 3, 16, 16])
            self.assertFalse((Path(temp) / "network.onnx").exists())

    def test_conflicting_fixed_size_is_rejected(self):
        source = segmentation()
        source.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 32
        with self.assertRaisesRegex(ValueError, "conflicts"):
            fold(source, None, [1, 3, 16, 16])

    def test_convert_checks_hashes_and_records_the_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            network, post = detector()
            folder(root / "source", network, post)
            convert(root / "source", root / "target", recipe([1, 3, 8, 8]))
            manifest = json.loads((root / "target/model.json").read_text())
            self.assertEqual(
                json.loads((root / "source/model.json").read_text())["files"],
                manifest["source_files"],
            )
            for name, digest in manifest["files"].items():
                self.assertEqual(digest, sha256(root / "target" / name))
            self.assertIn("fixed_input", manifest["validation"]["transformations"])
            onnx.save(segmentation(), str(root / "source/network.onnx"))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                convert(root / "source", root / "other", recipe([1, 3, 8, 8]))

    def test_convert_records_folded_outputs_and_seeded_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            network, post = detector()
            folder(root / "source", network, post, outputs=["head", "head_shape"])
            convert(root / "source", root / "target", recipe([1, 3, 8, 8]))
            manifest = json.loads((root / "target/model.json").read_text())
            self.assertEqual(["head"], manifest["network_outputs"])
            record = manifest["validation"]["transformations"]["fixed_input"]
            self.assertEqual(3, record["seeded_fixtures_identical"])

    def test_convert_keeps_the_source_network_for_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            network, post = detector()
            folder(root / "source", network, post)
            convert(root / "source", root / "target", recipe([1, 3, 8, 8], CALIBRATION))
            manifest = json.loads((root / "target/model.json").read_text())
            self.assertEqual(
                sha256(root / "source/network.onnx"),
                manifest["files"]["calibration.onnx"],
            )
            self.assertEqual(
                sha256(root / "target/calibration.onnx"),
                manifest["files"]["calibration.onnx"],
            )

    def test_convert_rejects_a_folded_source_for_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            static, post, _ = fold(*detector(), [1, 3, 8, 8])
            folder(root / "source", static, post)
            with self.assertRaisesRegex(ValueError, "symbolic spatial axes"):
                convert(
                    root / "source", root / "target", recipe([1, 3, 8, 8], CALIBRATION)
                )
            self.assertFalse((root / "target").exists())

    def test_existing_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(SystemExit):
                main([temp, temp, "yolox"])


if __name__ == "__main__":
    unittest.main()
