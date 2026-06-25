import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    if denom <= 0:
        return 0.0
    return float(inter / denom)


def estimate_height_px(box_xyxy: np.ndarray) -> float:
    return float(box_xyxy[3] - box_xyxy[1])

    



    


def estimate_height_cm(
    box_xyxy: np.ndarray,
    height_scale_cm_per_px: float = 0.30,
) -> float:
    """Approximate human height from bbox pixel height.

    This project uses a lightweight heuristic (no camera calibration).
    Tune height_scale_cm_per_px for better demo accuracy.
    """
    h_px = estimate_height_px(box_xyxy)
    return float(h_px * height_scale_cm_per_px)


def classify_body_type(aspect_ratio: float) -> str:
    if aspect_ratio < 0.45:
        return "Slim"
    if aspect_ratio > 0.62:
        return "Broad"
    return "Average"


def mean_color_bgr(roi_bgr: np.ndarray) -> Tuple[Tuple[int, int, int], np.ndarray]:
    mean_bgr = roi_bgr.reshape(-1, 3).mean(axis=0)
    mean_bgr = mean_bgr.astype(np.uint8)
    b, g, r = mean_bgr.tolist()
    return (int(r), int(g), int(b)), mean_bgr


def kmeans_dominant_color_bgr(
    roi_bgr: np.ndarray,
    k: int = 3,
    sample_pixels: int = 5000,
    attempts: int = 3,
    seed: int = 42,
) -> Tuple[Tuple[int, int, int], np.ndarray]:
    import cv2

    pixels = roi_bgr.reshape(-1, 3)
    n = pixels.shape[0]
    if n == 0:
        return (128, 128, 128), np.array([128, 128, 128], dtype=np.uint8)

    if n > sample_pixels:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=sample_pixels, replace=False)
        sample = pixels[idx]
    else:
        sample = pixels

    sample = sample.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _compactness, labels, centers = cv2.kmeans(
        sample,
        k,
        None,
        criteria,
        attempts,
        cv2.KMEANS_PP_CENTERS,
    )

    labels = labels.reshape(-1)
    counts = np.bincount(labels, minlength=k)
    best = int(np.argmax(counts))
    center_bgr = centers[best].astype(np.uint8)
    b, g, r = center_bgr.tolist()
    return (int(r), int(g), int(b)), center_bgr


def color_signature(roi_bgr: np.ndarray, method: str = "kmeans") -> np.ndarray:
    """Return a small dominant-color signature vector for matching.

    Performance requirement: when using KMeans, resize ROI to (32, 32) first.
    """
    if roi_bgr.size == 0:
        return np.array([0, 0, 0], dtype=np.float32)

    if method == "mean":
        _rgb, mean_bgr = mean_color_bgr(roi_bgr)
        return mean_bgr.astype(np.float32)

    # kmeans path
    import cv2

    small = cv2.resize(roi_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    _rgb, dom_bgr = kmeans_dominant_color_bgr(small)
    return dom_bgr.astype(np.float32)


def color_distance(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.linalg.norm(sig_a.astype(np.float32) - sig_b.astype(np.float32)))


@dataclass
class FPSCounter:
    last_t: float = time.time()
    frames: int = 0
    fps: float = 0.0

    def update(self) -> float:
        self.frames += 1
        now = time.time()
        dt = now - self.last_t
        if dt >= 1.0:
            self.fps = self.frames / dt
            self.frames = 0
            self.last_t = now
        return self.fps

