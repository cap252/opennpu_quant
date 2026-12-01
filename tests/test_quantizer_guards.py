"""Runtime function expansion, range guards and graph bindings."""

import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from opennpu_quant import OrtConfig, quantize
from opennpu_quant.ort.session import create_session
from opennpu_quant.quant.engine import audit_runtime
from opennpu_quant.quant.parameters import verify_parameters
from tests.test_shared_quantizers import model, config, plan


class QuantizerGuardTests(unittest.TestCase):
    def test_standard_function_expansions_preserve_audit_and_outputs(self):
        for op, opset in (
            ("HardSwish", 14),
            ("HardSwish", 18),
            ("Mish", 18),
            ("Mish", 21),
        ):
            with self.subTest(op=op, opset=opset), tempfile.TemporaryDirectory() as d:
                m = model(
                    [h.make_node(op, ["x"], ["y"], name="act")],
                    [("x", [5])],
                    [("y", [5])],
                )
                m.opset_import[0].version = opset
                feed = {"x": np.array([-5, -1, 0, 2, 6], np.float32)}
                q = quantize(m, lambda: iter([feed]), config=config())
                source, runtime = Path(d) / "source.onnx", Path(d) / "runtime.onnx"
                onnx.save(q.model, source)
                first = create_session(source, OrtConfig.cpu(), optimized=runtime).run(
                    None, feed
                )[0]
                second = create_session(runtime, OrtConfig.cpu()).run(None, feed)[0]
                np.testing.assert_array_equal(first, second)
                self.assertTrue(audit_runtime(source, runtime, q.audit)["passed"])
                changed = onnx.load(runtime)
                inner = next(
                    n
                    for n in changed.graph.node
                    if n.op_type in ("HardSigmoid", "Softplus")
                )
                inner.input[0] = (
                    "x"  # Bypasses a required Q/DQ only inside the expansion.
                )
                with self.assertRaisesRegex(ValueError, "binding"):
                    verify_parameters(changed, q.audit, runtime=True)
                if op == "HardSwish":
                    changed = onnx.load(runtime)
                    inner = next(
                        n for n in changed.graph.node if n.op_type == "HardSigmoid"
                    )
                    next(a for a in inner.attribute if a.name == "alpha").f = 0.2
                    with self.assertRaisesRegex(ValueError, "binding"):
                        verify_parameters(changed, q.audit, runtime=True)

    def test_clip_dtype_extrema_are_unbounded_not_fixed_ranges(self):
        limit = np.finfo(np.float32).max
        for low, high in ((0, limit), (-limit, 6), (-limit, limit)):
            for symmetric in (False, True):
                with self.subTest(low=low, high=high, symmetric=symmetric):
                    m = model(
                        [h.make_node("Clip", ["x", "lo", "hi"], ["y"])],
                        [("x", [4])],
                        [("y", [4])],
                        [
                            nh.from_array(np.array(low, np.float32), "lo"),
                            nh.from_array(np.array(high, np.float32), "hi"),
                        ],
                    )
                    feed = {"x": np.array([-2, 1, 2, 5], np.float32)}
                    q = quantize(
                        m,
                        lambda: iter([feed]),
                        config=config(activation_symmetric=symmetric),
                    )
                    actual = create_session(q.model, OrtConfig.cpu()).run(None, feed)[0]
                    np.testing.assert_allclose(
                        actual, np.clip(feed["x"], low, high), atol=0.06, rtol=0
                    )

    def test_range_expanding_resize_uses_output_observations(self):
        feed = {"x": np.array([[[[0, 0], [3, 3]]]], np.float32)}
        for sharing in ("legacy", "groups"):
            for mode, coords in (
                ("linear", "tf_crop_and_resize"),
                ("cubic", "half_pixel"),
            ):
                with self.subTest(sharing=sharing, mode=mode):
                    m = model(
                        [
                            h.make_node(
                                "Resize",
                                ["x", "roi", "", "size"],
                                ["y"],
                                mode=mode,
                                coordinate_transformation_mode=coords,
                                extrapolation_value=100.0,
                            )
                        ],
                        [("x", [1, 1, 2, 2])],
                        [("y", [1, 1, 4, 4])],
                        [
                            nh.from_array(
                                np.array([0, 0, -1, -1, 1, 1, 2, 2], np.float32), "roi"
                            ),
                            nh.from_array(np.array([1, 1, 4, 4], np.int64), "size"),
                        ],
                    )
                    q = quantize(
                        m,
                        lambda: iter([feed]),
                        config=replace(config(), quantizer_sharing=sharing),
                    )
                    original = create_session(m, OrtConfig.cpu()).run(None, feed)[0]
                    actual = create_session(q.model, OrtConfig.cpu()).run(None, feed)[0]
                    self.assertGreater(original.max(), 3)
                    np.testing.assert_allclose(
                        actual,
                        original,
                        atol=0.45 if mode == "linear" else 0.03,
                        rtol=0,
                    )

    def test_weight_and_bias_consumer_rewiring_is_rejected(self):
        m = model(
            [
                h.make_node("Conv", ["x", "w1", "b1"], ["one"], name="first"),
                h.make_node("Conv", ["x", "w2", "b2"], ["two"], name="second"),
                h.make_node("Add", ["one", "two"], ["y"]),
            ],
            [("x", [1, 1, 1, 2])],
            [("y", [1, 1, 1, 2])],
            [
                nh.from_array(np.array([[[[v]]]], np.float32), n)
                for n, v in (("w1", 1), ("w2", -2))
            ]
            + [
                nh.from_array(np.array([v], np.float32), n)
                for n, v in (("b1", 1), ("b2", -3))
            ],
        )
        for sharing in ("legacy", "groups"):
            q = quantize(
                m,
                lambda: iter([{"x": np.array([[[[1, 5]]]], np.float32)}]),
                config=replace(config(), quantizer_sharing=sharing),
            )
            for position in (1, 2):
                for runtime in (False, True):
                    with self.subTest(
                        sharing=sharing, position=position, runtime=runtime
                    ):
                        changed = copy.deepcopy(q.model)
                        a, b = [n for n in changed.graph.node if n.op_type == "Conv"]
                        b.input[position] = a.input[position]
                        with self.assertRaisesRegex(ValueError, "binding"):
                            verify_parameters(changed, q.audit, runtime=runtime)

    def test_dynamic_clip_bound_rewiring_is_rejected(self):
        m = model(
            [h.make_node("Clip", ["x", "", "cap"], ["y"])],
            [("x", [4]), ("cap", []), ("other", [])],
            [("y", [4])],
        )
        feed = {
            "x": np.array([-2, 1, 3, 5], np.float32),
            "cap": np.array(3, np.float32),
            "other": np.array(1, np.float32),
        }
        q = quantize(m, lambda: iter([feed]), config=config())
        for runtime in (False, True):
            changed = copy.deepcopy(q.model)
            next(n for n in changed.graph.node if n.op_type == "Clip").input[2] = (
                "other"
            )
            with self.assertRaisesRegex(ValueError, "binding"):
                verify_parameters(changed, q.audit, runtime=runtime)

    def test_redundant_relu_preserves_nonnegative_concat_sharing(self):
        def network(extra):
            nodes = [
                h.make_node("Relu", ["a"], ["ra"]),
                h.make_node("Relu", ["b"], ["rb"]),
                h.make_node("Concat", ["ra", "rb"], ["cat"], axis=0),
            ]
            if extra:
                nodes.append(h.make_node("Relu", ["cat"], ["y"]))
            return model(
                nodes, [("a", [257]), ("b", [257])], [("y" if extra else "cat", [514])]
            )

        one, two = network(False), network(True)
        self.assertEqual(len(plan(one)["groups"]), 1)
        self.assertEqual(len(plan(two)["groups"]), 1)
        feed = {
            "a": np.linspace(-3, 5, 257, dtype=np.float32),
            "b": np.linspace(0, 9, 257, dtype=np.float32),
        }
        results = [
            quantize(m, lambda: iter([feed]), config=config()) for m in (one, two)
        ]
        values = [
            create_session(q.model, OrtConfig.cpu()).run(None, feed)[0] for q in results
        ]
        np.testing.assert_array_equal(*values)

    def test_generated_parameter_names_cannot_capture_a_public_input(self):
        name = "__matrix_g00000_scale"
        m = model([h.make_node("Relu", [name], ["y"])], [(name, [2])], [("y", [2])])
        with self.assertRaisesRegex(ValueError, "Reserved namespace"):
            quantize(
                m, lambda: iter([{name: np.array([1, 2], np.float32)}]), config=config()
            )

    def test_constant_conv_input_keeps_bias_when_no_activation_scale_exists(self):
        m = model(
            [
                h.make_node("Conv", ["constant", "w", "b"], ["c"]),
                h.make_node("Add", ["c", "x"], ["y"]),
            ],
            [("x", [1, 1, 1, 2])],
            [("y", [1, 1, 1, 2])],
            [
                nh.from_array(np.array([[[[1, 2]]]], np.float32), "constant"),
                nh.from_array(np.ones((1, 1, 1, 1), np.float32), "w"),
                nh.from_array(np.array([3], np.float32), "b"),
            ],
        )
        q = quantize(
            m,
            lambda: iter([{"x": np.zeros((1, 1, 1, 2), np.float32)}]),
            config=config(),
        )
        actual = create_session(q.model, OrtConfig.cpu()).run(
            None, {"x": np.zeros((1, 1, 1, 2), np.float32)}
        )[0]
        np.testing.assert_allclose(actual, [[[[4, 5]]]], atol=0.04, rtol=0)

    def test_catalog_validates_stored_policy_with_migration_rules(self):
        from opennpu_quant._io import atomic_json
        from opennpu_quant.evaluation_config import load
        from tests.test_public_run import evaluation_fixture

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _, _, catalog = evaluation_fixture(root)
            fields = catalog["models"]["toy"]["variants"]["pot_rtn"]["scheme"]
            fields.update(placement="npu", quantizer_sharing="groups")
            fields.pop("fuse_activations", None)
            atomic_json(root / "catalog.json", catalog)
            with self.assertRaisesRegex(ValueError, "fuse_activations"):
                load(root / "evaluate.yaml")
            fields["fuse_activations"] = False
            atomic_json(root / "catalog.json", catalog)
            load(root / "evaluate.yaml")

    def test_changed_feeds_are_not_saved_under_an_earlier_cache_key(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from opennpu_quant import runner
        from opennpu_quant.graph.model import model_identity

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            m = model([h.make_node("Relu", ["a"], ["y"])], [("a", [2])], [("y", [2])])
            network = root / "model.onnx"
            onnx.save(m, network)
            worker = runner._ModelRun.__new__(runner._ModelRun)
            worker.bundle = SimpleNamespace(paths={"network": network})
            worker.graphs = {"network": model_identity(network)}
            worker._folding_checked = False
            worker._collections = {}
            worker.name, worker.out = "toy", root
            worker.paths = SimpleNamespace(cache=root / "cache")
            worker.config = {"calibration": {"device": "run", "histogram_bins": 128}}
            worker.ort = OrtConfig.cpu()
            worker.recalibration_request = None
            calls = iter(
                [1, 2, 2]
            )  # Fingerprint scan differs from both calibration passes.
            worker.factory = lambda: iter(
                [{"a": np.array([next(calls), 3], np.float32)}]
            )
            with patch.object(
                runner, "save_statistics", wraps=runner.save_statistics
            ) as save:
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    worker._collect_statistics(config())
                save.assert_not_called()
            self.assertFalse(list(root.glob("cache/**/complete.json")))

    def test_missing_binding_evidence_cannot_disable_graph_audit(self):
        m = model([h.make_node("Relu", ["a"], ["y"])], [("a", [2])], [("y", [2])])
        q = quantize(
            m, lambda: iter([{"a": np.array([-1, 2], np.float32)}]), config=config()
        )
        missing = copy.deepcopy(q.audit)
        del missing["graph_bindings"]
        with self.assertRaisesRegex(ValueError, "Missing graph binding evidence"):
            verify_parameters(q.model, missing)
        altered = copy.deepcopy(q.audit)
        altered["graph_bindings"]["nodes"][0]["inputs"][0] = "a"
        with self.assertRaisesRegex(ValueError, "binding evidence changed"):
            verify_parameters(q.model, altered)

    def test_constant_clip_bound_value_tampering_is_rejected(self):
        m = model(
            [
                h.make_node(
                    "Constant", [], ["lo"], value=nh.from_array(np.array(0, np.float32))
                ),
                h.make_node(
                    "Constant", [], ["hi"], value=nh.from_array(np.array(6, np.float32))
                ),
                h.make_node("Clip", ["x", "lo", "hi"], ["y"]),
            ],
            [("x", [2])],
            [("y", [2])],
        )
        q = quantize(
            m, lambda: iter([{"x": np.array([-1, 5], np.float32)}]), config=config()
        )
        changed = copy.deepcopy(q.model)
        high = next(n for n in changed.graph.node if n.output[0] == "hi")
        high.attribute[0].t.CopyFrom(nh.from_array(np.array(1, np.float32)))
        with self.assertRaisesRegex(ValueError, "consumer binding"):
            verify_parameters(changed, q.audit)

    def test_runtime_constant_scalar_and_shape_forms_remain_valid(self):
        m = model(
            [
                h.make_node("Constant", [], ["lo"], value_float=0.0),
                h.make_node("Constant", [], ["hi"], value_float=6.0),
                h.make_node("Constant", [], ["shape"], value_ints=[1, 2]),
                h.make_node("Clip", ["x", "lo", "hi"], ["c"]),
                h.make_node("Reshape", ["c", "shape"], ["y"]),
            ],
            [("x", [2])],
            [("y", [1, 2])],
        )
        q = quantize(
            m, lambda: iter([{"x": np.array([-1, 5], np.float32)}]), config=config()
        )
        with tempfile.TemporaryDirectory() as d:
            source, runtime = Path(d) / "source.onnx", Path(d) / "runtime.onnx"
            onnx.save(q.model, source)
            create_session(source, OrtConfig.cpu(), optimized=runtime)
            self.assertTrue(audit_runtime(source, runtime, q.audit)["passed"])
