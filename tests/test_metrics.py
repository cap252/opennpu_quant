"""Metric definitions: Top-K ranking, WIDER FACE AP against the official evaluation, COCO undefined values and detection decoding."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from opennpu_quant import EvaluationSample, TopKClassification
from opennpu_quant.evaluation.dataset_metrics import wider_face_ap


def sample(target=None, sample_id="1"):
    return EvaluationSample(sample_id, {}, target)


class TopKTests(unittest.TestCase):
    def test_integer_logits_preserve_exact_order_and_values(self):
        cases = [
            (np.uint8, [0, 1, 2, 3, 4, 5]),
            (np.int8, [-128, 1, 2, 3, 4, 5]),
            (np.int64, [-(2**63), -1, 0, 1, 2**63 - 2, 2**63 - 1]),
            (np.uint64, [0, 1, 2, 2**53, 2**64 - 2, 2**64 - 1]),
            (np.int64, [2**53 + i for i in range(1, 7)]),
            (np.uint64, [2**63 + i for i in range(1, 7)]),
        ]
        for dtype, values in cases:
            with self.subTest(dtype=dtype, values=values):
                logits = np.array([values], dtype=dtype)
                before = logits.copy()
                logits.flags.writeable = False
                metric = TopKClassification()
                metric.update({"logits": logits}, sample(target=5))
                self.assertEqual({"top1": 1.0, "top5": 1.0}, metric.finalize())
                self.assertEqual([5, 4, 3, 2, 1], metric.prediction["top5"])
                self.assertEqual(values[:0:-1], metric.prediction["top5_logits"])
                np.testing.assert_array_equal(before, logits)
                self.assertEqual(np.dtype(dtype), logits.dtype)

    def test_ties_at_top1_and_top5_keep_lower_class_indices(self):
        for dtype in (np.float32, np.int8, np.uint8):
            for values, target, expected in (
                ([1, 1, 1, 1, 1, 1], 0, {"top1": 1.0, "top5": 1.0}),
                ([1, 1, 1, 1, 1, 1], 5, {"top1": 0.0, "top5": 0.0}),
                ([4, 3, 2, 1, 1, 1], 4, {"top1": 0.0, "top5": 1.0}),
                ([4, 3, 2, 1, 1, 1], 5, {"top1": 0.0, "top5": 0.0}),
            ):
                with self.subTest(dtype=dtype, values=values, target=target):
                    logits = np.array([values], dtype=dtype)
                    before = logits.copy()
                    metric = TopKClassification()
                    metric.update({"logits": logits}, sample(target=target))
                    self.assertEqual(expected, metric.finalize())
                    self.assertEqual([0, 1, 2, 3, 4], metric.prediction["top5"])
                    self.assertEqual(values[:5], metric.prediction["top5_logits"])
                    np.testing.assert_array_equal(before, logits)

    def test_tied_logits_rank_the_lower_class_first(self):
        metric = TopKClassification(topk=(1,))
        logits = np.asarray([[1, 3, 3, 0, 0, 0]], np.float32)
        metric.update({"logits": logits}, sample(target=1))
        self.assertEqual({"top1": 1.0}, metric.finalize())
        self.assertEqual([1, 2, 0, 3, 4], metric.prediction["top5"])

    def test_topk_must_be_distinct_positive_integers(self):
        for topk in ((), (1, 1, 5), (0,), (1.5,), (True,)):
            with self.subTest(topk=topk):
                with self.assertRaisesRegex(ValueError, "distinct positive"):
                    TopKClassification(topk=topk)
        self.assertEqual((1, 5), TopKClassification(topk=iter((1, 5))).topk)


class WiderFaceApTests(unittest.TestCase):
    def truth(self, easy):
        return [
            dict(
                image_id=1,
                boxes=[[10, 10, 20, 20]],
                keep=dict(easy=easy, medium=[0], hard=[0]),
            )
        ]

    def test_setting_without_faces_is_omitted_instead_of_nan(self):
        detections = {1: [[10, 10, 20, 20, 0.9], [60, 60, 10, 10, 0.1]]}
        result = wider_face_ap(detections, self.truth(easy=[]))
        self.assertEqual({"AP_medium": 1.0, "AP_hard": 1.0}, result)

    def test_no_detections_score_zero(self):
        self.assertEqual(
            {"AP_easy": 0.0, "AP_medium": 0.0, "AP_hard": 0.0},
            wider_face_ap({1: []}, self.truth(easy=[0])),
        )

    def test_scores_above_one_are_normalized_like_the_reference(self):
        # The reference normalizes from min(scores, 1) to max(scores, 0). Here the true
        # face (3.0) and a false positive (2.9985) then pass the first threshold together.
        detections = {1: [[10, 10, 20, 20, 3.0], [300, 300, 20, 20, 2.9985]]}
        truth = self.truth(easy=[0])
        self.assertEqual(
            official_wider_ap(detections, truth), wider_face_ap(detections, truth)
        )
        self.assertEqual(0.5, wider_face_ap(detections, truth)["AP_easy"])

    def test_matches_the_official_evaluation(self):
        cases = {f"seed {seed}": synthetic_wider(seed) for seed in range(6)}
        # Raw scores above 1: the reference normalizes from a minimum of at most 1.
        cases["scores above one"] = synthetic_wider(7, score_range=(1.5, 4.0))
        for name, (detections, truth) in cases.items():
            with self.subTest(case=name):
                expected = official_wider_ap(detections, truth)
                actual = wider_face_ap(detections, truth)
                self.assertEqual(set(expected), set(actual))
                for key, value in expected.items():
                    self.assertAlmostEqual(value, actual[key], places=12, msg=key)
                self.assertGreater(len({round(v, 6) for v in expected.values()}), 1)


def official_wider_ap(detections_by_image, ground_truth):
    """The official WIDER FACE evaluation (widerface_evaluate/evaluation.py), transcribed.

    Detections must be stored in descending score order, as detectors write them.
    """

    def overlaps(boxes, query):
        result = np.zeros((len(boxes), len(query)))
        for k, q in enumerate(query):
            area = (q[2] - q[0] + 1) * (q[3] - q[1] + 1)
            for n, b in enumerate(boxes):
                iw = min(b[2], q[2]) - max(b[0], q[0]) + 1
                if iw > 0:
                    ih = min(b[3], q[3]) - max(b[1], q[1]) + 1
                    if ih > 0:
                        union = (b[2] - b[0] + 1) * (b[3] - b[1] + 1) + area - iw * ih
                        result[n, k] = iw * ih / union
        return result

    def image_eval(pred, gt, ignore):
        pred, gt = pred.copy(), gt.copy()
        pred_recall = np.zeros(pred.shape[0])
        recall_list = np.zeros(gt.shape[0])
        proposal_list = np.ones(pred.shape[0])
        pred[:, 2] += pred[:, 0]
        pred[:, 3] += pred[:, 1]
        gt[:, 2] += gt[:, 0]
        gt[:, 3] += gt[:, 1]
        table = overlaps(pred[:, :4], gt)
        for h in range(pred.shape[0]):
            max_overlap, max_idx = table[h].max(), table[h].argmax()
            if max_overlap >= 0.5:
                if ignore[max_idx] == 0:
                    recall_list[max_idx] = -1
                    proposal_list[h] = -1
                elif recall_list[max_idx] == 0:
                    recall_list[max_idx] = 1
            pred_recall[h] = len(np.where(recall_list == 1)[0])
        return pred_recall, proposal_list

    def img_pr_info(pred, proposal_list, pred_recall):
        info = np.zeros((1000, 2))
        for t in range(1000):
            r_index = np.where(pred[:, 4] >= 1 - (t + 1) / 1000)[0]
            if len(r_index):
                r_index = r_index[-1]
                info[t, 0] = len(np.where(proposal_list[: r_index + 1] == 1)[0])
                info[t, 1] = pred_recall[r_index]
        return info

    def voc_ap(rec, prec):
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
        i = np.where(mrec[1:] != mrec[:-1])[0]
        return np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

    preds = {
        item["image_id"]: np.asarray(
            detections_by_image[item["image_id"]], np.float64
        ).reshape(-1, 5)
        for item in ground_truth
    }
    max_score, min_score = 0, 1
    for v in preds.values():
        if len(v):
            max_score = max(np.max(v[:, -1]), max_score)
            min_score = min(np.min(v[:, -1]), min_score)
    for v in preds.values():
        if len(v):
            v[:, -1] = (v[:, -1] - min_score) / (max_score - min_score)
    result = {}
    for setting in ("easy", "medium", "hard"):
        count_face = 0
        pr_curve = np.zeros((1000, 2))
        for item in ground_truth:
            pred = preds[item["image_id"]]
            gt = np.asarray(item["boxes"], np.float64).reshape(-1, 4)
            keep = (
                np.asarray(item["keep"][setting], int) + 1
            )  # 1-based in the .mat files
            count_face += len(keep)
            if len(gt) == 0 or len(pred) == 0:
                continue
            ignore = np.zeros(gt.shape[0])
            if len(keep):
                ignore[keep - 1] = 1
            pred_recall, proposal_list = image_eval(pred, gt, ignore)
            pr_curve += img_pr_info(pred, proposal_list, pred_recall)
        precision = pr_curve[:, 1] / pr_curve[:, 0]
        recall = pr_curve[:, 1] / count_face
        result["AP_" + setting] = voc_ap(recall, precision)
    return result


def synthetic_wider(seed, score_range=(0.05, 0.95)):
    """Faces with nested easy/medium/hard subsets, near and far detections."""
    rng = np.random.default_rng(seed)
    truth, detections = [], {}
    for image_id in range(12):
        faces = int(rng.integers(1, 7))
        boxes = [
            [int(x), int(y), int(w), int(h)]
            for x, y, w, h in zip(
                rng.integers(0, 400, faces),
                rng.integers(0, 400, faces),
                rng.integers(8, 60, faces),
                rng.integers(8, 60, faces),
            )
        ]
        hard = list(range(faces))
        medium = [i for i in hard if rng.random() < 0.7]
        easy = [i for i in medium if rng.random() < 0.6]
        truth.append(
            dict(
                image_id=image_id,
                boxes=boxes,
                keep=dict(easy=easy, medium=medium, hard=hard),
            )
        )
        rows = []
        for x, y, w, h in boxes:
            for _ in range(int(rng.integers(0, 3))):
                dx, dy = rng.integers(-6, 7, 2)
                dw, dh = rng.integers(-8, 9, 2)
                rows.append([x + dx, y + dy, max(1, w + dw), max(1, h + dh)])
        for _ in range(int(rng.integers(0, 3))):
            rows.append([int(v) for v in rng.integers(450, 600, 2)] + [20, 20])
        scores = rng.uniform(*score_range, len(rows))
        detections[image_id] = [row + [float(s)] for row, s in zip(rows, scores)]
    # An exact IoU of 0.5 with the +1 pixel convention: 10x10 face, 20x10 detection.
    truth.append(
        dict(
            image_id=99, boxes=[[0, 0, 9, 9]], keep=dict(easy=[0], medium=[0], hard=[0])
        )
    )
    detections[99] = [[0, 0, 19, 9, float(np.mean(score_range))]]
    # The best score is a false positive, so every threshold has a proposal.
    detections[100] = [[700, 700, 20, 20, score_range[1] + 0.01]]
    truth.append(
        dict(
            image_id=100,
            boxes=[[10, 10, 20, 20]],
            keep=dict(easy=[], medium=[], hard=[0]),
        )
    )
    for key, rows in detections.items():
        detections[key] = sorted(rows, key=lambda row: -row[4])
    return detections, truth


class DecoderTests(unittest.TestCase):
    POLICY = dict(
        multi_label=False,
        confidence_threshold=0.001,
        max_nms_candidates=30000,
        nms_iou_threshold=0.5,
        max_detections=300,
    )

    def test_yolo_boxes_return_to_original_pixels(self):
        from opennpu_quant.models.decode import yolo

        # Letterbox into 640 at scale 1.6: a wide 400x200 image is padded by 160 rows,
        # a tall 200x400 image by 160 columns. The box is 160x80 letterbox pixels.
        cases = (
            ([0, 160], [400, 200], [320, 320, 160, 80], [150, 75, 100, 50]),
            ([160, 0], [200, 400], [320, 320, 160, 80], [50, 175, 100, 50]),
        )
        for pad, size, xywh, expected in cases:
            with self.subTest(pad=pad):
                meta = dict(scale=[1.6, 1.6], pad=pad, original_size=size)
                row = np.zeros(85, np.float32)
                row[:4] = xywh
                row[4], row[5 + 2] = 0.9, 1.0
                detections = yolo(
                    row[None, None], meta, list(range(1, 81)), self.POLICY
                )
                self.assertEqual(1, len(detections))
                self.assertEqual(3, detections[0]["category_id"])
                np.testing.assert_allclose(expected, detections[0]["bbox"], rtol=1e-6)

    def test_nms_keeps_a_box_whose_overlap_equals_the_threshold(self):
        from opennpu_quant.models.decode import greedy_nms

        boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 20], [0, 0, 10, 11]], np.float32)
        scores = np.array([0.9, 0.8, 0.7], np.float32)
        # IoU(0, 1) is exactly 0.5 and stays; IoU(0, 2) is 10/11 and is removed.
        self.assertEqual([0, 1], greedy_nms(boxes, scores, 0.5).tolist())

    def test_retinaface_drops_scores_at_the_threshold(self):
        from opennpu_quant.models.decode import decode_retinaface

        priors = np.array([[0.25, 0.25, 0.1, 0.1], [0.75, 0.75, 0.1, 0.1]], np.float32)
        loc = np.zeros((2, 4), np.float32)
        conf = np.array([[0.5, 0.5], [0.4, 0.6]], np.float32)
        settings = dict(
            prior_box=dict(variance=[0.1, 0.2]),
            score_threshold=0.5,
            nms_iou=0.4,
            max_detections=750,
        )
        boxes, scores = decode_retinaface(
            loc, conf, priors, settings, (100, 100), (200, 100)
        )
        self.assertEqual([0.6], [round(float(s), 6) for s in scores])
        np.testing.assert_allclose([[140, 70, 160, 80]], boxes, rtol=1e-6)


@unittest.skipUnless(
    importlib.util.find_spec("pycocotools"), "pycocotools is not installed"
)
class CocoTests(unittest.TestCase):
    def test_undefined_ranges_are_omitted_and_stdout_stays_clean(self):
        from opennpu_quant.evaluation.coco import CocoMetric

        annotations = dict(
            info={},
            images=[dict(id=1, width=200, height=200)],
            categories=[dict(id=1, name="thing")],
            annotations=[
                dict(
                    id=1,
                    image_id=1,
                    category_id=1,
                    bbox=[20, 20, 60, 60],
                    area=3600,
                    iscrowd=0,
                )
            ],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "instances.json"
            path.write_text(json.dumps(annotations))
            metric = CocoMetric(path)
            metric.update(
                [dict(category_id=1, bbox=[20, 20, 60, 60], score=0.9)], sample()
            )
            with (
                contextlib.redirect_stdout(io.StringIO()) as out,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                metrics = metric.finalize()
        self.assertEqual("", out.getvalue())
        self.assertAlmostEqual(1.0, metrics["AP"])
        self.assertNotIn("AP_small", metrics)
        self.assertTrue(all(value >= 0 for value in metrics.values()))


if __name__ == "__main__":
    unittest.main()
