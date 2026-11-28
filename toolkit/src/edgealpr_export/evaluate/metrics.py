"""Pure-NumPy detector mAP@0.5, NMS, CTC greedy decoding, and OCR accuracy metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

from edgealpr_export.errors import EvaluationError
from edgealpr_export.types import DetectorAccuracyMetrics, DetectorBox, OcrAccuracyMetrics


def compute_iou_matrix(
    boxes_a: npt.NDArray[np.float64],
    boxes_b: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute pairwise IoU matrix of shape (N, M) for xyxy bounding boxes."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float64)

    x1 = np.maximum(boxes_a[:, 0:1], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, 1:2], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, 2:3], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, 3:4], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2:3] - boxes_a[:, 0:1]) * np.maximum(
        0.0, boxes_a[:, 3:4] - boxes_a[:, 1:2]
    )
    area_b = np.maximum(0.0, boxes_b[None, :, 2] - boxes_b[None, :, 0]) * np.maximum(
        0.0, boxes_b[None, :, 3] - boxes_b[None, :, 1]
    )
    union = area_a + area_b - inter_area
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-12), 0.0)


def nms_xyxy(
    boxes: npt.NDArray[np.float64],
    scores: npt.NDArray[np.float64],
    iou_threshold: float,
) -> list[int]:
    """Run deterministic greedy Non-Maximum Suppression on xyxy boxes."""
    if boxes.shape[0] == 0:
        return []

    order = sorted(range(len(scores)), key=lambda idx: (-float(scores[idx]), idx))
    kept: list[int] = []
    remaining = np.asarray(order, dtype=np.int64)

    while remaining.size > 0:
        best = int(remaining[0])
        kept.append(best)
        if remaining.size == 1:
            break
        rest = remaining[1:]
        ious = compute_iou_matrix(boxes[best : best + 1], boxes[rest])[0]
        remaining = rest[ious <= iou_threshold]

    return kept


def compute_average_precision(
    recalls: npt.NDArray[np.float64],
    precisions: npt.NDArray[np.float64],
) -> float:
    """Compute all-point interpolated Average Precision (VOC 2010+ continuous envelope)."""
    if recalls.size == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recalls.astype(np.float64), [1.0]))
    mpre = np.concatenate(([0.0], precisions.astype(np.float64), [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]

    change_idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change_idx + 1] - mrec[change_idx]) * mpre[change_idx + 1]))
    return float(min(1.0, max(0.0, ap)))


def _compute_class_ap(
    *,
    class_id: int,
    predictions_by_image: Mapping[str, Sequence[DetectorBox]],
    ground_truths_by_image: Mapping[str, Sequence[DetectorBox]],
    iou_threshold: float,
) -> float:
    gt_by_image: dict[str, npt.NDArray[np.float64]] = {}
    matched_by_image: dict[str, npt.NDArray[np.bool_]] = {}
    total_gt = 0

    for img_id, gt_boxes in ground_truths_by_image.items():
        cls_gts = [b for b in gt_boxes if b.class_id == class_id]
        if cls_gts:
            arr = np.asarray([[b.x1, b.y1, b.x2, b.y2] for b in cls_gts], dtype=np.float64)
            gt_by_image[img_id] = arr
            matched_by_image[img_id] = np.zeros(len(cls_gts), dtype=np.bool_)
            total_gt += len(cls_gts)

    if total_gt == 0:
        return 0.0

    cls_preds: list[tuple[float, str, int, DetectorBox]] = []
    for img_id in sorted(predictions_by_image):
        for pred_idx, box in enumerate(predictions_by_image[img_id]):
            if box.class_id != class_id:
                continue
            score = 1.0 if box.score is None else float(box.score)
            cls_preds.append((score, img_id, pred_idx, box))

    if not cls_preds:
        return 0.0

    cls_preds.sort(key=lambda item: (-item[0], item[1], item[2]))
    tp = np.zeros(len(cls_preds), dtype=np.float64)
    fp = np.zeros(len(cls_preds), dtype=np.float64)

    for idx, (_, img_id, _, pred_box) in enumerate(cls_preds):
        gt_arr = gt_by_image.get(img_id)
        if gt_arr is None or gt_arr.shape[0] == 0:
            fp[idx] = 1.0
            continue

        pred_arr = np.asarray(
            [[pred_box.x1, pred_box.y1, pred_box.x2, pred_box.y2]],
            dtype=np.float64,
        )
        ious = compute_iou_matrix(pred_arr, gt_arr)[0]
        best_gt = int(np.argmax(ious))
        best_iou = float(ious[best_gt])

        if best_iou >= iou_threshold and not bool(matched_by_image[img_id][best_gt]):
            matched_by_image[img_id][best_gt] = True
            tp[idx] = 1.0
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    return compute_average_precision(recalls, precisions)


def compute_map50(
    predictions_by_image: Mapping[str, Sequence[DetectorBox]],
    ground_truths_by_image: Mapping[str, Sequence[DetectorBox]],
    *,
    iou_threshold: float = 0.5,
) -> DetectorAccuracyMetrics:
    """Compute mean Average Precision at IoU=0.5 across all ground-truth classes."""
    present_classes = sorted(
        {box.class_id for boxes in ground_truths_by_image.values() for box in boxes}
    )
    if not present_classes:
        raise EvaluationError("Cannot compute detector mAP@0.5 with zero ground-truth boxes.")

    aps = [
        _compute_class_ap(
            class_id=cls_id,
            predictions_by_image=predictions_by_image,
            ground_truths_by_image=ground_truths_by_image,
            iou_threshold=iou_threshold,
        )
        for cls_id in present_classes
    ]
    map_50 = float(np.mean(np.asarray(aps, dtype=np.float64)))
    return DetectorAccuracyMetrics(map_50=min(1.0, max(0.0, map_50)))


def decode_ctc_greedy(
    logits: npt.NDArray[np.generic],
    charset: Sequence[str],
    blank_token_index: int,
) -> str:
    """Decode [T, C] or [1, T, C] CTC output via greedy argmax collapse."""
    arr = np.asarray(logits)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise EvaluationError(f"Expected batch size 1 for CTC decode, got shape {arr.shape}.")
        arr = arr[0]
    if arr.ndim != 2:
        raise EvaluationError(f"Expected 2D [T, C] CTC logits, got shape {arr.shape}.")
    if arr.shape[1] != len(charset):
        raise EvaluationError(
            f"CTC output class count ({arr.shape[1]}) does not match "
            f"charset length ({len(charset)})."
        )

    indices = np.argmax(arr, axis=-1)
    tokens: list[str] = []
    prev_idx: int | None = None
    for raw_idx in indices:
        idx = int(raw_idx)
        if idx != blank_token_index and idx != prev_idx:
            tokens.append(charset[idx])
        prev_idx = idx
    return "".join(tokens)


def compute_edit_distance(predicted: str, target: str) -> int:
    """Compute exact Levenshtein edit distance between two plate strings."""
    if predicted == target:
        return 0
    if len(predicted) < len(target):
        predicted, target = target, predicted
    if not target:
        return len(predicted)

    prev_row = list(range(len(target) + 1))
    for i, ch_p in enumerate(predicted, start=1):
        curr_row = [i]
        for j, ch_t in enumerate(target, start=1):
            insert_cost = curr_row[j - 1] + 1
            delete_cost = prev_row[j] + 1
            sub_cost = prev_row[j - 1] + (0 if ch_p == ch_t else 1)
            curr_row.append(min(insert_cost, delete_cost, sub_cost))
        prev_row = curr_row
    return prev_row[-1]


def compute_ocr_metrics(
    predictions: Sequence[str],
    targets: Sequence[str],
) -> OcrAccuracyMetrics:
    """Compute plate exact-match rate and normalized character accuracy on [0.0, 1.0]."""
    if len(predictions) != len(targets):
        raise EvaluationError(
            f"OCR predictions length ({len(predictions)}) != targets length ({len(targets)})."
        )
    if not targets:
        raise EvaluationError("Cannot compute OCR metrics on an empty target list.")

    exact_matches = sum(1 for pred, tgt in zip(predictions, targets, strict=True) if pred == tgt)
    plate_exact_match = exact_matches / float(len(targets))

    total_chars = sum(len(tgt) for tgt in targets)
    if total_chars <= 0:
        raise EvaluationError("Cannot compute OCR character accuracy with zero target characters.")
    total_edits = sum(
        compute_edit_distance(pred, tgt) for pred, tgt in zip(predictions, targets, strict=True)
    )
    char_accuracy = max(0.0, min(1.0, 1.0 - (total_edits / float(total_chars))))

    return OcrAccuracyMetrics(
        plate_exact_match=plate_exact_match,
        char_accuracy=char_accuracy,
    )
