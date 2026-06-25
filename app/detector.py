from typing import List, Tuple

import numpy as np
from ultralytics import YOLO


def yolo_person_detections(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf: float,
    iou_nms: float,
) -> List[Tuple[np.ndarray, float, np.ndarray]]:
    """Return list[(box_xyxy, conf, roi_bgr)] for COCO person class (class 0).

    Performance rule: single forward pass per frame using:
        results = model(frame, verbose=False)[0]

    No multiple predict() calls, and no heavy streaming inference.
    """

    results = model(frame_bgr, conf=conf, iou=iou_nms, verbose=False)[0]

    boxes = results.boxes
    if boxes is None:
        return []

    out: List[Tuple[np.ndarray, float, np.ndarray]] = []

    for b in boxes:
        cls = int(b.cls.item())
        if cls != 0:
            continue

        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
        score = float(b.conf.item())

        x1i = max(0, int(x1))
        y1i = max(0, int(y1))
        x2i = min(frame_bgr.shape[1] - 1, int(x2))
        y2i = min(frame_bgr.shape[0] - 1, int(y2))
        if x2i <= x1i or y2i <= y1i:
            continue

        roi = frame_bgr[y1i:y2i, x1i:x2i]
        box_xyxy = np.array([x1, y1, x2, y2], dtype=np.float32)
        out.append((box_xyxy, score, roi))

    return out

