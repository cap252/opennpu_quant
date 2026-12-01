"""End-to-end contracts for Concat observers, structural integers and graph evidence."""

import copy
import importlib.util
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from opennpu_quant import OrtConfig, calibrate, quantize
from opennpu_quant.ort.session import create_session
from opennpu_quant.quant import engine, groups
from opennpu_quant.quant.engine import audit_runtime
from opennpu_quant.quant.parameters import verify_parameters
from tests.test_shared_quantizers import binding, config, model


def concat_case(kind, initializer):
    feed = {"x": np.array([[-2, 2]], np.float32)}
    nodes, inits = [], []
    if kind == "empty":
        operand = nh.from_array(np.empty((1, 0), np.float32), "s")
        expected = feed["x"]
        if initializer:
            inits.append(operand)
        else:
            nodes.append(h.make_node("Constant", [], ["s"], value=operand))
    else:
        operand = h.make_sparse_tensor(
            nh.from_array(np.array([4, 7], np.float32), "s"),
            nh.from_array(np.array([0, 2], np.int64)),
            [1, 3],
        )
        expected = np.array([[-2, 2, 4, 0, 7, 4, 0, 7]], np.float32)
        if not initializer:
            nodes.append(h.make_node("Constant", [], ["s"], sparse_value=operand))
    nodes.append(h.make_node("Concat", ["x", "s", "s"], ["y"], axis=1))
    m = model(nodes, [("x", [1, 2])], [("y", list(expected.shape))], inits)
    if kind == "sparse" and initializer:
        m.graph.sparse_initializer.append(operand)
    return m, feed, expected


def shape_case(initializer):
    weight = nh.from_array(np.eye(2, dtype=np.int64), "ident")
    nodes = [h.make_node("Shape", ["x"], ["shape"])]
    if not initializer:
        nodes.append(h.make_node("Constant", [], ["ident"], value=weight))
    nodes.extend(
        [
            h.make_node("MatMul", ["shape", "ident"], ["dims"]),
            h.make_node("Reshape", ["x", "dims"], ["y"]),
        ]
    )
    m = model(nodes, [("x", [2, 3])], [("y", [2, 3])], [weight] if initializer else [])
    return m, {"x": np.arange(6, dtype=np.float32).reshape(2, 3)}


def hint_case():
    m = model(
        [h.make_node("Neg", ["x"], ["y"])],
        [("x", [2]), ("hint", [])],
        [("y", [2])],
        [nh.from_array(np.array(3, np.float32), "hint")],
    )
    return m, {"x": np.array([-1, 2], np.float32)}


def clip_case():
    m = model(
        [h.make_node("Clip", ["x", "", "cap"], ["y"])],
        [("x", [2]), ("cap", [])],
        [("y", [2])],
        [nh.from_array(np.array(3, np.float32), "cap")],
    )
    return m, {"x": np.array([1, 4], np.float32)}


def transpose_case():
    return model(
        [h.make_node("Transpose", ["x"], ["y"], perm=[1, 0])],
        [("x", [2, 2])],
        [("y", [2, 2])],
    ), {"x": np.arange(4, dtype=np.float32).reshape(2, 2)}


def run_model(m, feed):
    return create_session(m, OrtConfig.cpu()).run(None, feed)[0]


class CalibrationContractTests(unittest.TestCase):
    def check_execution(self, result, feed, expected, atol):
        with tempfile.TemporaryDirectory() as tmp:
            source, runtime = Path(tmp) / "qdq.onnx", Path(tmp) / "runtime.onnx"
            onnx.save(result.model, source)
            before = create_session(source, OrtConfig.cpu(), optimized=runtime).run(
                None, feed
            )[0]
            np.testing.assert_allclose(before, expected, rtol=0, atol=atol)
            np.testing.assert_array_equal(run_model(runtime, feed), before)
            self.assertTrue(audit_runtime(source, runtime, result.audit)["passed"])

    def test_concat_histogram_matches_dense_result_with_empty_or_sparse_operands(self):
        for kind in ("empty", "sparse"):
            for initializer in (False, True):
                m, f, expected = concat_case(kind, initializer)
                np.testing.assert_array_equal(run_model(m, f), expected)
                for mode in ("groups", "legacy"):
                    with self.subTest(kind=kind, initializer=initializer, mode=mode):
                        cfg = replace(config(), quantizer_sharing=mode)
                        stats = calibrate(m, lambda: iter([f]), config=cfg)
                        key = (
                            binding(stats.quantizer_plan, "y")["group"]
                            if mode == "groups"
                            else "y"
                        )
                        row = stats.histograms.rows[key]
                        np.testing.assert_array_equal(
                            row["signed"],
                            np.histogram(expected, bins=row["signed_edges"])[0],
                        )
                        np.testing.assert_array_equal(
                            row["absolute"],
                            np.histogram(abs(expected), bins=row["absolute_edges"])[0],
                        )
                        self.assertEqual(row["count"], expected.size)
                        self.check_execution(
                            quantize(m, stats, config=cfg), f, expected, 0.05
                        )

    def test_empty_observations_count_sites_and_require_some_real_values(self):
        m = model(
            [h.make_node("Concat", ["x", "x"], ["y"], axis=0)],
            [("x", [None])],
            [("y", [None])],
        )
        samples = [dict(x=np.array(values, np.float32)) for values in ([], [1, 2])]
        stats = calibrate(m, lambda: iter(samples), config=config())
        group = binding(stats.quantizer_plan, "y")["group"]
        self.assertEqual(stats.minmax[group], {"lowest": 1.0, "highest": 2.0})
        self.assertEqual(stats.histograms.rows[group]["count"], 4)
        self.assertEqual(stats.histograms.rows[group]["images"], 4)
        with self.assertRaisesRegex(ValueError, "No FP32 calibration values"):
            calibrate(m, lambda: iter(samples[:1]), config=config())

    def test_integer_shape_matmul_stays_exact_in_both_constant_forms(self):
        for mode in ("legacy", "groups"):
            for initializer in (False, True):
                with self.subTest(mode=mode, initializer=initializer):
                    m, f = shape_case(initializer)
                    q = quantize(
                        m,
                        lambda: iter([f]),
                        config=replace(config(), quantizer_sharing=mode),
                    )
                    self.assertFalse(q.audit["weights"])
                    matmul = next(
                        n for n in q.model.graph.node if n.op_type == "MatMul"
                    )
                    self.assertEqual(list(matmul.input), ["shape", "ident"])
                    self.check_execution(q, f, run_model(m, f), 0.03)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is not installed")
    def test_adaround_uses_same_sparse_source_node_indices_as_rtn(self):
        from opennpu_quant import AdaroundConfig, apply_adaround

        m, feed, values = concat_case("sparse", True)
        m.graph.initializer.append(
            nh.from_array(np.arange(16, dtype=np.float32).reshape(8, 2) / 10, "w")
        )
        m.graph.node.append(h.make_node("MatMul", ["y", "w"], ["z"]))
        m.graph.output[0].CopyFrom(h.make_tensor_value_info("z", 1, [1, 2]))
        result = quantize(m, lambda: iter([feed]), config=config())
        tuned = apply_adaround(
            m,
            result,
            lambda: iter([feed]),
            AdaroundConfig(
                steps=2, batch_size=1, window_samples=1, window_steps=1, device="cpu"
            ),
        )
        self.assertTrue(verify_parameters(tuned.model, tuned.audit)["passed"])
        np.testing.assert_allclose(
            run_model(tuned.model, feed),
            values @ nh.to_array(m.graph.initializer[0]),
            rtol=0.02,
        )

    def test_unused_public_default_accepts_original_feeds(self):
        m, f = hint_case()
        for mode in ("legacy", "groups"):
            with self.subTest(mode=mode):
                q = quantize(
                    m,
                    lambda: iter([f]),
                    config=replace(config(), quantizer_sharing=mode),
                )
                self.assertEqual(list(m.graph.input), list(q.model.graph.input))
                self.assertEqual(
                    next(t for t in q.model.graph.initializer if t.name == "hint"),
                    m.graph.initializer[0],
                )
                for feed in (f, dict(f, hint=np.array(9, np.float32))):
                    self.check_execution(q, feed, run_model(m, feed), 0.02)


class EvidenceContractTests(unittest.TestCase):
    def test_public_default_and_effective_attributes_are_audited(self):
        for factory in (clip_case, transpose_case):
            for mode in ("legacy", "groups"):
                with (
                    self.subTest(case=factory.__name__, mode=mode),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    m, feed = factory()
                    q = quantize(
                        m,
                        lambda: iter([feed]),
                        config=replace(config(), quantizer_sharing=mode),
                    )
                    source, runtime = (
                        Path(tmp) / "source.onnx",
                        Path(tmp) / "runtime.onnx",
                    )
                    onnx.save(q.model, source)
                    create_session(source, OrtConfig.cpu(), optimized=runtime)
                    self.assertTrue(audit_runtime(source, runtime, q.audit)["passed"])
                    for runtime_graph in (False, True):
                        changed = (
                            onnx.load(runtime)
                            if runtime_graph
                            else copy.deepcopy(q.model)
                        )
                        if factory is clip_case:
                            next(
                                t for t in changed.graph.initializer if t.name == "cap"
                            ).CopyFrom(nh.from_array(np.array(1, np.float32), "cap"))
                        else:
                            node = next(
                                n
                                for n in changed.graph.node
                                if n.op_type == "Transpose"
                            )
                            next(a for a in node.attribute if a.name == "perm").ints[
                                :
                            ] = [0, 1]
                        self.assertGreater(
                            np.max(
                                abs(run_model(changed, feed) - run_model(q.model, feed))
                            ),
                            0.9,
                        )
                        if runtime_graph:
                            onnx.save(changed, runtime)
                            with self.assertRaisesRegex(
                                ValueError, "binding|attribute|contract"
                            ):
                                audit_runtime(source, runtime, q.audit)
                        else:
                            with self.assertRaisesRegex(
                                ValueError, "binding|attribute|contract"
                            ):
                                verify_parameters(changed, q.audit)

    def test_legacy_activation_sources_and_public_results_are_verified(self):
        m = model(
            [h.make_node("Neg", ["a"], ["p"]), h.make_node("Neg", ["b"], ["q"])],
            [("a", [2]), ("b", [2])],
            [("p", [2]), ("q", [2])],
        )
        feed = dict(a=np.array([-1, 4], np.float32), b=np.array([4, -1], np.float32))
        q = quantize(
            m,
            lambda: iter([feed]),
            config=replace(config(), quantizer_sharing="legacy"),
        )
        for source in ("public_input", "public_output"):
            changed = copy.deepcopy(q.model)
            if source == "public_input":
                next(
                    n
                    for n in changed.graph.node
                    if n.op_type == "QuantizeLinear" and n.input[0] == "a"
                ).input[0] = "b"
            else:
                p, other = (
                    next(n for n in changed.graph.node if n.output[0] == v)
                    for v in ("p", "q")
                )
                p.output[0], other.output[0] = "q", "p"
            np.testing.assert_array_equal(run_model(changed, feed), [-4, 1])
            np.testing.assert_array_equal(run_model(q.model, feed), [1, -4])
            for runtime in (False, True):
                with (
                    self.subTest(source=source, runtime=runtime),
                    self.assertRaisesRegex(ValueError, "binding"),
                ):
                    verify_parameters(changed, q.audit, runtime=runtime)

    def test_effective_default_permutation_is_equivalent(self):
        m, f = transpose_case()
        q = quantize(m, lambda: iter([f]), config=config())
        equivalent = copy.deepcopy(q.model)
        node = next(n for n in equivalent.graph.node if n.op_type == "Transpose")
        del node.attribute[:]
        np.testing.assert_array_equal(run_model(q.model, f), run_model(equivalent, f))
        self.assertTrue(verify_parameters(equivalent, q.audit, runtime=True)["passed"])

    def test_public_shape_and_default_optionality_are_checked(self):
        m, f = clip_case()
        q = quantize(m, lambda: iter([f]), config=config())
        for field in ("shape", "default"):
            altered = copy.deepcopy(q.model)
            if field == "shape":
                altered.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
            else:
                altered.graph.initializer.remove(
                    next(t for t in altered.graph.initializer if t.name == "cap")
                )
            for runtime in (False, True):
                with (
                    self.subTest(field=field, runtime=runtime),
                    self.assertRaisesRegex(ValueError, "contract"),
                ):
                    verify_parameters(altered, q.audit, runtime=runtime)

    def test_groups_builds_one_plan_per_quantize_and_no_legacy_encodings(self):
        m, f, _ = concat_case("empty", True)
        cfg = config()
        for source in (lambda: iter([f]), calibrate(m, lambda: iter([f]), config=cfg)):
            with (
                patch.object(
                    groups, "build_group_plan", wraps=groups.build_group_plan
                ) as build,
                patch.object(
                    engine, "_shared_encodings", wraps=engine._shared_encodings
                ) as legacy,
            ):
                quantize(m, source, config=cfg)
                self.assertEqual(build.call_count, 1)
                legacy.assert_not_called()
