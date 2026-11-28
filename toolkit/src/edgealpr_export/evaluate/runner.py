"""Manifest-driven ONNX Runtime CPU evaluation runner for FP32 and INT8 models."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from edgealpr_export.errors import EvaluationError
from edgealpr_export.evaluate.metrics import (
    compute_map50,
    compute_ocr_metrics,
    decode_ctc_greedy,
    nms_xyxy,
)
from edgealpr_export.parity.preprocess import _extract_target_hw, preprocess_image
from edgealpr_export.quantize.datasets import LoadedDatasets
from edgealpr_export.types import (
    DetectorAccuracyMetrics,
    DetectorBox,
    DetectorOutputSpec,
    DetectorPostprocessSpec,
    InputTensorSpec,
    LetterboxResizePolicy,
    ModelEntry,
    OcrAccuracyMetrics,
    OcrOutputSpec,
    OcrPostprocessSpec,
)


def _create_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        return ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise EvaluationError(
            f"Failed to initialize ONNX Runtime CPU session for {onnx_path}: {exc}"
        ) from exc


def _unscale_xyxy_boxes(
    boxes_xyxy: npt.NDArray[np.float64],
    *,
    src_wh: tuple[int, int],
    input_spec: InputTensorSpec,
) -> npt.NDArray[np.float64]:
    if boxes_xyxy.shape[0] == 0:
        return boxes_xyxy

    src_w, src_h = src_wh
    target_h, target_w = _extract_target_hw(input_spec)
    out = boxes_xyxy.copy()
    policy = input_spec.resize_policy

    if isinstance(policy, LetterboxResizePolicy):
        scale = min(target_w / src_w, target_h / src_h)
        new_w = max(1, round(src_w * scale))
        new_h = max(1, round(src_h * scale))
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        out[:, [0, 2]] = (out[:, [0, 2]] - float(paste_x)) * (float(src_w) / float(new_w))
        out[:, [1, 3]] = (out[:, [1, 3]] - float(paste_y)) * (float(src_h) / float(new_h))
    else:
        out[:, [0, 2]] = out[:, [0, 2]] * (float(src_w) / float(target_w))
        out[:, [1, 3]] = out[:, [1, 3]] * (float(src_h) / float(target_h))

    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(src_w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(src_h))
    return out


def _decode_detector_tensor(
    raw_output: npt.NDArray[np.generic],
    *,
    output_spec: DetectorOutputSpec,
    postprocess_spec: DetectorPostprocessSpec,
    input_spec: InputTensorSpec,
    src_wh: tuple[int, int],
) -> tuple[DetectorBox, ...]:
    arr = np.asarray(raw_output, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise EvaluationError(f"Expected batch size 1 for detector output, got {arr.shape}.")
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise EvaluationError(f"Unsupported detector output shape: {arr.shape}.")

    sem = output_spec.semantics
    coords = arr[:, :4].copy()
    if sem.coords_normalized:
        target_h, target_w = _extract_target_hw(input_spec)
        coords[:, [0, 2]] *= float(target_w)
        coords[:, [1, 3]] *= float(target_h)

    if sem.box_format == "xywh":
        cx = coords[:, 0]
        cy = coords[:, 1]
        half_w = coords[:, 2] * 0.5
        half_h = coords[:, 3] * 0.5
        boxes_xyxy = np.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), axis=1)
    else:
        boxes_xyxy = coords

    if sem.score_semantics == "objectness_times_class":
        if arr.shape[1] < 6:
            raise EvaluationError(
                f"Detector output with objectness_times_class needs >= 6 cols, got {arr.shape[1]}."
            )
        class_scores = arr[:, 4:5] * arr[:, 5:]
    elif sem.score_semantics == "class_prob":
        class_scores = arr[:, 4:]
    else:
        raw_scores = arr[:, 4:]
        class_scores = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -60.0, 60.0)))

    best_classes = np.argmax(class_scores, axis=1)
    best_scores = class_scores[np.arange(class_scores.shape[0]), best_classes]

    keep_mask = best_scores >= float(postprocess_spec.conf_threshold)
    if not bool(np.any(keep_mask)):
        return ()

    filt_boxes = _unscale_xyxy_boxes(
        boxes_xyxy[keep_mask],
        src_wh=src_wh,
        input_spec=input_spec,
    )
    filt_scores = best_scores[keep_mask]
    filt_classes = best_classes[keep_mask]

    valid_geom = (filt_boxes[:, 2] > filt_boxes[:, 0]) & (filt_boxes[:, 3] > filt_boxes[:, 1])
    if not bool(np.any(valid_geom)):
        return ()

    filt_boxes = filt_boxes[valid_geom]
    filt_scores = filt_scores[valid_geom]
    filt_classes = filt_classes[valid_geom]

    decoded: list[DetectorBox] = []
    if sem.nms_applied:
        for idx in range(filt_boxes.shape[0]):
            decoded.append(
                DetectorBox(
                    x1=float(filt_boxes[idx, 0]),
                    y1=float(filt_boxes[idx, 1]),
                    x2=float(filt_boxes[idx, 2]),
                    y2=float(filt_boxes[idx, 3]),
                    class_id=int(filt_classes[idx]),
                    score=min(1.0, max(0.0, float(filt_scores[idx]))),
                )
            )
        return tuple(decoded)

    for cls_id in sorted({int(c) for c in filt_classes}):
        cls_idx = np.where(filt_classes == cls_id)[0]
        kept_local = nms_xyxy(
            filt_boxes[cls_idx],
            filt_scores[cls_idx],
            float(postprocess_spec.nms_iou_threshold),
        )
        for local_i in kept_local:
            global_i = int(cls_idx[local_i])
            decoded.append(
                DetectorBox(
                    x1=float(filt_boxes[global_i, 0]),
                    y1=float(filt_boxes[global_i, 1]),
                    x2=float(filt_boxes[global_i, 2]),
                    y2=float(filt_boxes[global_i, 3]),
                    class_id=cls_id,
                    score=min(1.0, max(0.0, float(filt_scores[global_i]))),
                )
            )
    return tuple(decoded)


def _run_checked_inference(
    session: ort.InferenceSession,
    *,
    input_name: str,
    input_tensor: npt.NDArray[np.float32],
    sample_id: str,
) -> list[npt.NDArray[np.generic]]:
    try:
        raw_outs = cast(list[object], session.run(None, {input_name: input_tensor}))
    except Exception as exc:
        raise EvaluationError(
            f"ONNX Runtime inference failed on evaluation image {sample_id!r}: {exc}"
        ) from exc

    if not raw_outs:
        raise EvaluationError(f"Model returned zero output tensors on {sample_id!r}.")

    arrays: list[npt.NDArray[np.generic]] = []
    for idx, item in enumerate(raw_outs):
        arr = np.asarray(item)
        if not bool(np.isfinite(arr).all()):
            raise EvaluationError(
                f"Model produced non-finite (NaN or Inf) values in output[{idx}] "
                f"on evaluation image {sample_id!r}."
            )
        arrays.append(arr)
    return arrays


def evaluate_model(
    *,
    onnx_path: Path,
    model_entry: ModelEntry,
    datasets: LoadedDatasets,
    charset: tuple[str, ...] | None = None,
) -> DetectorAccuracyMetrics | OcrAccuracyMetrics:
    """Evaluate a detector or OCR ONNX model on the held-out evaluation dataset."""
    session = _create_cpu_session(onnx_path)
    input_spec = model_entry.input

    if model_entry.role == "detector":
        if not isinstance(model_entry.output, DetectorOutputSpec) or not isinstance(
            model_entry.postprocess, DetectorPostprocessSpec
        ):
            raise EvaluationError("Detector evaluation requires DetectorOutput/Postprocess specs.")
        preds_by_image: dict[str, tuple[DetectorBox, ...]] = {}
        gts_by_image: dict[str, tuple[DetectorBox, ...]] = {}
        for det_sample in datasets.detector_samples:
            try:
                with Image.open(det_sample.image.abs_path) as img:
                    img.load()
                    src_wh = img.size
                    tensor = preprocess_image(img, input_spec)
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                raise EvaluationError(
                    f"Failed to preprocess evaluation image {det_sample.image.rel_path!r}: {exc}"
                ) from exc

            outs = _run_checked_inference(
                session,
                input_name=input_spec.tensor_name,
                input_tensor=tensor,
                sample_id=det_sample.image.rel_path,
            )
            preds_by_image[det_sample.image.rel_path] = _decode_detector_tensor(
                outs[0],
                output_spec=model_entry.output,
                postprocess_spec=model_entry.postprocess,
                input_spec=input_spec,
                src_wh=src_wh,
            )
            gts_by_image[det_sample.image.rel_path] = det_sample.boxes

        return compute_map50(preds_by_image, gts_by_image, iou_threshold=0.5)

    if not isinstance(model_entry.output, OcrOutputSpec) or not isinstance(
        model_entry.postprocess, OcrPostprocessSpec
    ):
        raise EvaluationError("OCR evaluation requires OcrOutput/Postprocess specs.")
    if charset is None:
        raise EvaluationError("OCR evaluation requires a loaded charset.")

    predicted_texts: list[str] = []
    target_texts: list[str] = []
    for ocr_sample in datasets.ocr_samples:
        try:
            with Image.open(ocr_sample.image.abs_path) as img:
                img.load()
                tensor = preprocess_image(img, input_spec)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise EvaluationError(
                f"Failed to preprocess evaluation image {ocr_sample.image.rel_path!r}: {exc}"
            ) from exc

        outs = _run_checked_inference(
            session,
            input_name=input_spec.tensor_name,
            input_tensor=tensor,
            sample_id=ocr_sample.image.rel_path,
        )
        decoded = decode_ctc_greedy(
            outs[0],
            charset=charset,
            blank_token_index=model_entry.postprocess.blank_token_index,
        )
        predicted_texts.append(decoded)
        target_texts.append(ocr_sample.text)

    return compute_ocr_metrics(predicted_texts, target_texts)
