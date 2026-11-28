"""Exhaustive unit tests for pure-NumPy detector mAP@0.5 and OCR accuracy metrics."""

from __future__ import annotations

import numpy as np
import pytest

from edgealpr_export.errors import EvaluationError
from edgealpr_export.evaluate.metrics import (
    compute_average_precision,
    compute_edit_distance,
    compute_iou_matrix,
    compute_map50,
    compute_ocr_metrics,
    decode_ctc_greedy,
    nms_xyxy,
)
from edgealpr_export.types import DetectorBox


def test_compute_iou_matrix_exact_values() -> None:
    """Verify IoU matrix on identical, disjoint, and partial-overlap xyxy boxes."""
    a = np.asarray([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], dtype=np.float64)
    b = np.asarray([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]], dtype=np.float64)
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (2, 2)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50.0 / 150.0)
    assert iou[1, 0] == pytest.approx(0.0)
    assert iou[1, 1] == pytest.approx(0.0)

    empty = np.zeros((0, 4), dtype=np.float64)
    assert compute_iou_matrix(empty, b).shape == (0, 2)


def test_nms_xyxy_suppresses_overlapping_and_keeps_disjoint() -> None:
    """NMS keeps highest-scoring overlapping box and retains distinct boxes."""
    boxes = np.asarray(
        [
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 10.0, 10.0],
            [50.0, 50.0, 60.0, 60.0],
        ],
        dtype=np.float64,
    )
    scores = np.asarray([0.6, 0.9, 0.7], dtype=np.float64)
    kept = nms_xyxy(boxes, scores, iou_threshold=0.5)
    assert kept == [1, 2]
    assert nms_xyxy(np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64), 0.5) == []


def test_compute_average_precision_and_map50() -> None:
    """Verify hand-computed AP@0.5 and mAP@0.5 across perfect, partial, and empty predictions."""
    rec = np.asarray([0.5, 1.0], dtype=np.float64)
    prec = np.asarray([1.0, 1.0], dtype=np.float64)
    assert compute_average_precision(rec, prec) == pytest.approx(1.0)

    gt = {
        "img0": [DetectorBox(10.0, 10.0, 50.0, 50.0, class_id=0)],
        "img1": [DetectorBox(20.0, 20.0, 60.0, 60.0, class_id=0)],
    }
    perfect_preds = {
        "img0": [DetectorBox(10.0, 10.0, 50.0, 50.0, class_id=0, score=0.95)],
        "img1": [DetectorBox(20.0, 20.0, 60.0, 60.0, class_id=0, score=0.90)],
    }
    assert compute_map50(perfect_preds, gt).map_50 == pytest.approx(1.0)

    # One TP (rank 1, P=1.0, R=0.5), one FP duplicate (rank 2, P=0.5, R=0.5), one miss -> AP = 0.5
    partial_preds = {
        "img0": [
            DetectorBox(10.0, 10.0, 50.0, 50.0, class_id=0, score=0.95),
            DetectorBox(10.0, 10.0, 50.0, 50.0, class_id=0, score=0.80),
        ],
        "img1": [],
    }
    assert compute_map50(partial_preds, gt).map_50 == pytest.approx(0.5)
    assert compute_map50({"img0": [], "img1": []}, gt).map_50 == pytest.approx(0.0)


def test_decode_ctc_greedy_and_ocr_metrics() -> None:
    """Verify CTC blank/repeat collapsing, edit distance, exact-match, and char accuracy."""
    charset = ["-", "A", "B", "1", "2"]
    # Sequence of argmax indices: [1(A), 1(A), 0(-), 1(A), 2(B), 3(1), 0(-), 4(2)] -> "AAB12"
    step_indices = [1, 1, 0, 1, 2, 3, 0, 4]
    logits = np.full((1, len(step_indices), len(charset)), -5.0, dtype=np.float32)
    for t, idx in enumerate(step_indices):
        logits[0, t, idx] = 5.0

    assert decode_ctc_greedy(logits, charset, blank_token_index=0) == "AAB12"
    assert compute_edit_distance("29A12345", "29A12345") == 0
    assert compute_edit_distance("29A1234", "29A12345") == 1
    assert compute_edit_distance("", "ABC") == 3

    metrics = compute_ocr_metrics(
        predictions=["29A12345", "30F99998"],
        targets=["29A12345", "30F99999"],
    )
    # 1/2 exact match = 0.5; 1 edit out of 16 total chars -> 15/16 = 0.9375
    assert metrics.plate_exact_match == pytest.approx(0.5)
    assert metrics.char_accuracy == pytest.approx(15.0 / 16.0)

    with pytest.raises(EvaluationError, match="zero target"):
        compute_ocr_metrics([""], [""])
