"""Regression coverage for Concat fanout, ORT constant/clone handling and catalog defaults."""

import copy
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from opennpu_quant import OrtConfig, Scheme, calibrate, quantize
from opennpu_quant._io import atomic_json
from opennpu_quant.ort.session import create_session
from opennpu_quant.quant.engine import audit_runtime
from opennpu_quant.quant.parameters import verify_parameters
from tests.test_shared_quantizers import binding, config, model


def run_model(m, feed):
    return create_session(m, OrtConfig.cpu()).run(None, feed)


class ConcatFanoutTests(unittest.TestCase):
    def test_raw_prelu_reader_keeps_concat_inputs_independent(self):
        # Small branch's value 1 is lost on the much larger shared INT8 grid.
        feed = dict(
            a=np.array([1], np.float32),
            b=np.array([1000], np.float32),
            x=np.array([-10, 0], np.float32),
        )
        for public_concat in (False, True):
            with self.subTest(public_concat=public_concat):
                outputs = [("relu", [2]), ("prelu", [2])]
                if public_concat:
                    outputs.append(("cat", [2]))
                m = model(
                    [
                        h.make_node("Relu", ["a"], ["ra"]),
                        h.make_node("Relu", ["b"], ["rb"]),
                        h.make_node("Concat", ["ra", "rb"], ["cat"], axis=0),
                        h.make_node("Relu", ["cat"], ["relu"]),
                        h.make_node("PRelu", ["x", "cat"], ["prelu"]),
                    ],
                    [(k, list(v.shape)) for k, v in feed.items()],
                    outputs,
                )
                q = quantize(m, lambda: iter([feed]), config=config())
                p = q.audit["quantizer_groups"]
                self.assertNotEqual(
                    binding(p, "ra")["group"], binding(p, "rb")["group"]
                )
                np.testing.assert_allclose(
                    run_model(q.model, feed)[1], run_model(m, feed)[1], atol=0.05
                )

    def test_skipped_concat_observes_each_fp32_input_occurrence(self):
        feed = dict(a=np.array([2], np.float32), b=np.array([-1, 5], np.float32))
        for fixed in (False, True):
            with self.subTest(initializer=fixed):
                m = model(
                    [h.make_node("Concat", ["a", "b", "a"], ["cat"], axis=0)],
                    [("a", [1])] if fixed else [("a", [1]), ("b", [2])],
                    [("cat", [4]), ("a", [1])]
                    if fixed
                    else [("cat", [4]), ("a", [1]), ("b", [2])],
                    [nh.from_array(feed["b"], "b")] if fixed else [],
                )
                f = {"a": feed["a"]} if fixed else feed
                stats = calibrate(m, lambda: iter([f]), config=config())
                p = stats.quantizer_plan
                group_id = binding(p, "cat")["group"]
                group = next(g for g in p["groups"] if g["id"] == group_id)
                self.assertEqual(group["observers"], ["a", "b", "a"])
                self.assertEqual(stats.histograms.rows[group_id]["images"], 3)
                self.assertEqual(stats.histograms.rows[group_id]["count"], 4)
                self.assertFalse(
                    any(d["action"] == "merge_concat" for d in p["decisions"])
                )


class RuntimeBindingTests(unittest.TestCase):
    def test_cuda_memory_copies_preserve_the_actual_conv_bias_source(self):
        shape = [1, 1, 1, 1]
        m = model(
            [
                h.make_node("Conv", ["x", "w", "a"], ["first"], name="first"),
                h.make_node("Conv", ["x", "w", "b"], ["second"], name="second"),
                h.make_node("Add", ["first", "second"], ["y"]),
            ],
            [("x", shape)],
            [("y", shape)],
            [
                nh.from_array(np.ones(shape, np.float32), "w"),
                nh.from_array(np.array([2], np.float32), "a"),
                nh.from_array(np.array([-3], np.float32), "b"),
            ],
        )
        feed = {"x": np.ones(shape, np.float32)}
        for mode in ("legacy", "groups"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                q = quantize(
                    m,
                    lambda: iter([feed]),
                    config=replace(config(), quantizer_sharing=mode),
                    ort=OrtConfig.cpu(),
                )
                executed = copy.deepcopy(q.model)
                first, second = [n for n in executed.graph.node if n.op_type == "Conv"]
                bias, other = first.input[2], second.input[2]
                first.input[2] = "on_device"
                index = list(executed.graph.node).index(first)
                executed.graph.node.insert(
                    index, h.make_node("MemcpyToHost", [bias], ["on_host"])
                )
                executed.graph.node.insert(
                    index + 1, h.make_node("MemcpyFromHost", ["on_host"], ["on_device"])
                )
                source, runtime = Path(tmp) / "source.onnx", Path(tmp) / "runtime.onnx"
                onnx.save(q.model, source)
                onnx.save(executed, runtime)
                self.assertTrue(audit_runtime(source, runtime, q.audit)["passed"])
                self.assertTrue(
                    verify_parameters(executed, q.audit, runtime=True)["passed"]
                )
                self.assertEqual(first.input[2], "on_device")
                with self.assertRaisesRegex(ValueError, "binding"):
                    verify_parameters(executed, q.audit)
                transfer = next(
                    n for n in executed.graph.node if n.output[0] == "on_host"
                )
                transfer.input[0] = other
                with self.assertRaisesRegex(ValueError, "binding"):
                    verify_parameters(executed, q.audit, runtime=True)
                transfer.input[0] = "on_device"
                with self.assertRaisesRegex(ValueError, "Cyclic"):
                    verify_parameters(executed, q.audit, runtime=True)
                transfer.input[0] = bias
                transfer.domain = "custom"
                with self.assertRaisesRegex(ValueError, "binding"):
                    verify_parameters(executed, q.audit, runtime=True)

    def check_ort_constants(self, m, feed):
        for mode in ("legacy", "groups"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                q = quantize(
                    m,
                    lambda: iter([feed]),
                    config=replace(config(), quantizer_sharing=mode),
                )
                source, runtime = Path(tmp) / "source.onnx", Path(tmp) / "runtime.onnx"
                onnx.save(q.model, source)
                expected = create_session(
                    source, OrtConfig.cpu(), optimized=runtime
                ).run(None, feed)
                actual = run_model(runtime, feed)
                np.testing.assert_array_equal(actual[0], expected[0])
                executed = onnx.load(runtime)
                self.assertFalse(
                    any(n.op_type == "Constant" for n in executed.graph.node)
                )
                self.assertTrue(audit_runtime(source, runtime, q.audit)["passed"])
                if executed.graph.sparse_initializer:
                    for change in ("indices", "values"):
                        altered = copy.deepcopy(executed)
                        sparse = altered.graph.sparse_initializer[0]
                        if change == "indices":
                            positions = nh.to_array(sparse.indices)
                            moved = [1, 2] if positions.ndim == 1 else [[0, 1], [1, 0]]
                            sparse.indices.CopyFrom(
                                nh.from_array(
                                    np.asarray(moved, dtype=positions.dtype),
                                    sparse.indices.name,
                                )
                            )
                        else:
                            sparse.values.CopyFrom(
                                nh.from_array(
                                    nh.to_array(sparse.values) * 0.5, sparse.values.name
                                )
                            )
                        self.assertFalse(
                            np.array_equal(actual[0], run_model(altered, feed)[0]),
                            change,
                        )
                        with self.assertRaisesRegex(ValueError, "binding"):
                            verify_parameters(altered, q.audit, runtime=True)

    def test_dead_constant_may_disappear(self):
        m = model(
            [
                h.make_node("Constant", [], ["unused"], value_float=4.0),
                h.make_node("Neg", ["x"], ["out"]),
            ],
            [("x", [2])],
            [("out", [2])],
        )
        self.check_ort_constants(m, {"x": np.array([-1, 2], np.float32)})

    def test_sparse_weight_constant_may_be_lifted(self):
        for indices in ([0, 3], [[0, 0], [1, 1]]):
            with self.subTest(indices=indices):
                sparse = h.make_sparse_tensor(
                    nh.from_array(np.array([1, 2], np.float32), "wval"),
                    nh.from_array(np.array(indices, np.int64)),
                    [2, 2],
                )
                m = model(
                    [
                        h.make_node("Constant", [], ["w"], sparse_value=sparse),
                        h.make_node("MatMul", ["x", "w"], ["out"]),
                    ],
                    [("x", [1, 2])],
                    [("out", [1, 2])],
                )
                self.check_ort_constants(m, {"x": np.array([[-1, 2]], np.float32)})

    def test_public_constant_cannot_be_removed_or_changed(self):
        m = model(
            [
                h.make_node("Constant", [], ["cap"], value_float=3.0),
                h.make_node("Neg", ["x"], ["out"]),
            ],
            [("x", [2])],
            [("out", [2]), ("cap", [])],
        )
        feed = {"x": np.array([1, 2], np.float32)}
        q = quantize(m, lambda: iter([feed]), config=config())
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp) / "runtime.onnx"
            create_session(q.model, OrtConfig.cpu(), optimized=runtime)
            executed = onnx.load(runtime)
            cap = next(t for t in executed.graph.initializer if t.name == "cap")
            cap.CopyFrom(nh.from_array(np.array(1, np.float32), "cap"))
            with self.assertRaisesRegex(ValueError, "binding"):
                verify_parameters(executed, q.audit, runtime=True)

    def test_fixed_clip_cap_cannot_be_replaced_by_a_public_default(self):
        cap = np.array(3, np.float32)
        m = model(
            [
                h.make_node("Clip", ["x", "", "fixed"], ["out"]),
                h.make_node("Clip", ["x", "", "option"], ["other"]),
            ],
            [("x", [2]), ("option", [])],
            [("out", [2]), ("other", [2])],
            [nh.from_array(cap, "fixed"), nh.from_array(cap, "option")],
        )
        feed = {"x": np.array([1, 4], np.float32)}
        q = quantize(m, lambda: iter([feed]), config=config())
        altered = copy.deepcopy(q.model)
        next(
            n
            for n in altered.graph.node
            if n.op_type == "Clip" and n.input[2] == "fixed"
        ).input[2] = "option"
        override = dict(feed, option=np.array(1, np.float32))
        self.assertGreater(run_model(q.model, override)[0][1], 2.9)
        self.assertLess(run_model(altered, override)[0][1], 1.1)
        with self.assertRaisesRegex(ValueError, "binding"):
            verify_parameters(altered, q.audit, runtime=True)

    def test_missing_scale_audit_cannot_bypass_runtime_bindings(self):
        m = model([h.make_node("Neg", ["x"], ["out"])], [("x", [2])], [("out", [2])])
        q = quantize(
            m, lambda: iter([{"x": np.array([-1, 2], np.float32)}]), config=config()
        )
        del q.audit["scale_audit"]
        with tempfile.TemporaryDirectory() as tmp:
            source, runtime = Path(tmp) / "source.onnx", Path(tmp) / "runtime.onnx"
            onnx.save(q.model, source)
            altered = copy.deepcopy(q.model)
            next(n for n in altered.graph.node if n.op_type == "Neg").input[0] = "x"
            onnx.save(altered, runtime)
            with self.assertRaisesRegex(ValueError, "scale audit"):
                audit_runtime(source, runtime, q.audit)

    def test_existing_dense_graph_evidence_remains_verifiable(self):
        fixture = Path(__file__).parent / "fixtures" / "bindings-v1"
        for mode in ("legacy", "groups"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                source = fixture / (mode + ".onnx")
                audit = json.loads((fixture / (mode + ".json")).read_text())
                self.assertEqual(audit["graph_bindings"]["version"], 1)
                self.assertTrue(verify_parameters(source, audit)["passed"])
                runtime = Path(tmp) / "runtime.onnx"
                feed = {"x": np.array([1, 4], np.float32)}
                expected = create_session(
                    source, OrtConfig.cpu(), optimized=runtime
                ).run(None, feed)
                np.testing.assert_array_equal(run_model(runtime, feed)[0], expected[0])
                executed = onnx.load(runtime)
                self.assertFalse(any("unused" in n.output for n in executed.graph.node))
                self.assertFalse(
                    any(t.name == "unused" for t in executed.graph.initializer)
                )
                self.assertTrue(
                    verify_parameters(executed, audit, runtime=True)["passed"]
                )
                self.assertTrue(audit_runtime(source, runtime, audit)["passed"])
                cap = next(t for t in executed.graph.initializer if t.name == "cap")
                cap.CopyFrom(nh.from_array(np.array(1, np.float32), "cap"))
                onnx.save(executed, runtime)
                with self.assertRaisesRegex(ValueError, "binding"):
                    verify_parameters(executed, audit, runtime=True)
                with self.assertRaisesRegex(ValueError, "binding"):
                    audit_runtime(source, runtime, audit)

    def test_omitted_clone_zero_point_means_zero(self):
        m = model([h.make_node("Neg", ["x"], ["out"])], [("x", [2])], [("out", [2])])
        f = {"x": np.array([1, 2], np.float32)}
        for symmetric in (False, True):
            with self.subTest(symmetric=symmetric):
                q = quantize(
                    m, lambda: iter([f]), config=config(activation_symmetric=symmetric)
                )
                runtime = copy.deepcopy(q.model)
                neg = next(n for n in runtime.graph.node if n.op_type == "Neg")
                dq = next(n for n in runtime.graph.node if n.output[0] == neg.input[0])
                clone = copy.deepcopy(dq)
                clone.name += ".clone"
                clone.output[0] += ".clone"
                del clone.input[2:]
                neg.input[0] = clone.output[0]
                runtime.graph.node.insert(list(runtime.graph.node).index(neg), clone)
                if symmetric:
                    np.testing.assert_array_equal(
                        run_model(q.model, f)[0], run_model(runtime, f)[0]
                    )
                    self.assertTrue(
                        verify_parameters(runtime, q.audit, runtime=True)["passed"]
                    )
                else:
                    self.assertFalse(
                        np.array_equal(
                            run_model(q.model, f)[0], run_model(runtime, f)[0]
                        )
                    )
                    with self.assertRaisesRegex(ValueError, "runtime QDQ|binding"):
                        verify_parameters(runtime, q.audit, runtime=True)


class CatalogPolicyTests(unittest.TestCase):
    def test_short_scheme_and_explicit_defaults_have_same_evaluation_record(self):
        from opennpu_quant.evaluation_config import load
        from opennpu_quant.public_run import _selection, evaluate_config
        from tests.test_public_run import evaluation_fixture

        for mode in ("groups", "legacy"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths, cfg, cat = evaluation_fixture(root, sharing=mode)
                variant = cat["models"]["toy"]["variants"]["pot_rtn"]
                # Include each setting that differs from the stored defaults.
                short = {
                    k: v
                    for k, v in variant["scheme"].items()
                    if v != Scheme.from_dict({}).to_dict().get(k)
                }
                if "fuse_activations" in variant["scheme"]:
                    short["fuse_activations"] = variant["scheme"]["fuse_activations"]
                records, identities = [], []
                for index, scheme in enumerate((short, variant["scheme"])):
                    variant["scheme"] = scheme
                    atomic_json(root / "catalog.json", cat)
                    cfg, loaded, folder = load(root / "evaluate.yaml")
                    identities.append(_selection(cfg, loaded)[2])
                    cfg["name"] = f"evaluated{index}"
                    records.append(
                        evaluate_config(cfg, loaded if index else cat, folder, paths)[
                            "rows"
                        ][1]
                    )
                self.assertEqual(records[0]["scope"], "all")
                self.assertEqual(
                    json.loads(records[0]["quantization_json"]).get(
                        "quantizer_sharing", "legacy"
                    ),
                    mode,
                )
                self.assertNotIn("scope", short)
                self.assertEqual(identities[0], identities[1])
                for key in (
                    "quantization_json",
                    "scope",
                    "weight_granularity",
                    "percentile",
                    "int8_pct",
                ):
                    self.assertEqual(records[0][key], records[1][key], key)


class ExportCheckpointTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is not installed")
    def test_yolov7_case_sensitive_local_checkpoint_reaches_upstream_loader(self):
        from types import ModuleType
        from unittest.mock import patch

        import torch

        from opennpu_quant.export.extended_torch import build

        def attempt_load(name, map_location):
            # Match the pinned downloader's existence test before torch.load.
            self.assertTrue(Path(name.lower()).is_file(), name)
            self.assertEqual(Path(name).read_bytes(), b"local checkpoint")
            return torch.nn.Identity()

        experimental = ModuleType("models.experimental")
        experimental.attempt_load = attempt_load
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "Weights.PT"
            checkpoint.write_bytes(b"local checkpoint")
            original_cwd = Path.cwd()
            with patch.dict(sys.modules, {"models.experimental": experimental}):
                built, _ = build({"export": {"family": "yolov7"}}, checkpoint, None)
            self.assertEqual(Path.cwd(), original_cwd)
            self.assertEqual(built(torch.tensor(42)).item(), 42)
