from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# from person_analysis_reid_system.app.color_analyzer import (
#     dominant_dress_color_hex,
#     dominant_dress_color_name,
# )
# from person_analysis_reid_system.app.utils import (
#     classify_body_type,
#     color_distance,
#     color_signature,
#     estimate_height_cm,
#     estimate_height_px,
#     iou_xyxy,
# )
from color_analyzer import (
    dominant_dress_color_hex,
    dominant_dress_color_name,
)

from utils import (
    classify_body_type,
    color_distance,
    color_signature,
    estimate_height_cm,
    estimate_height_px,
    iou_xyxy,
)



@dataclass
class Track:
    track_id: int
    box_xyxy: np.ndarray
    conf: float

    # Color signature for Re-ID matching
    color_sig: np.ndarray

    last_seen_ts: float
    age_frames: int = 0
    missed_frames: int = 0

    # Display/loggable attributes
    dress_color_name: str = ""
    dress_color_hex: str = ""  # optional/internal
    body_type: str = ""
    height_px: float = 0.0
    height_cm: float = 0.0



class PersonTracker:
    """Lightweight multi-person tracker + color-based ReID memory."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 30,
        reid_ttl_seconds: float = 20.0,
        color_method: str = "kmeans",
        color_match_threshold: float = 45.0,
    ):
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.reid_ttl_seconds = reid_ttl_seconds
        self.color_method = color_method
        self.color_match_threshold = color_match_threshold

        self._next_id = 1
        self.active_tracks: Dict[int, Track] = {}
        self.archive: Dict[int, Track] = {}

    def _now(self) -> float:
        return time.time()

    def _try_reid(
        self,
        box_xyxy: np.ndarray,
        det_conf: float,
        roi_bgr: np.ndarray,
    ) -> Optional[Track]:
        sig = color_signature(roi_bgr, method=self.color_method)
        hex_color, _ = dominant_dress_color_hex(roi_bgr, method=self.color_method)
        color_name = dominant_dress_color_name(roi_bgr, method=self.color_method)
        now = self._now()

        # Purge expired archive
        to_del = [
            tid
            for tid, tr in self.archive.items()
            if (now - tr.last_seen_ts) > self.reid_ttl_seconds
        ]
        for tid in to_del:
            self.archive.pop(tid, None)

        best_id = None
        best_dist = float("inf")

        for tid, tr in self.archive.items():
            dist = color_distance(sig, tr.color_sig)
            if dist < best_dist:
                best_dist = dist
                best_id = tid

        if best_id is None or best_dist > self.color_match_threshold:
            return None

        archived = self.archive[best_id]
        resurrect = Track(
            track_id=archived.track_id,
            box_xyxy=box_xyxy.copy(),
            conf=float(det_conf),
            color_sig=sig,
            last_seen_ts=now,
            missed_frames=0,
            age_frames=0,
            dress_color_name=color_name,
            dress_color_hex=hex_color,
            body_type="",
            height_px=0.0,
        )

        aspect_ratio = float(
            (box_xyxy[2] - box_xyxy[0]) / max(1e-6, (box_xyxy[3] - box_xyxy[1]))
        )
        resurrect.body_type = classify_body_type(aspect_ratio)
        resurrect.height_px = estimate_height_px(box_xyxy)
        resurrect.height_cm = estimate_height_cm(box_xyxy)

        return resurrect

    def _update_archive_from_missing(self):
        now = self._now()
        to_move = [
            tid
            for tid, tr in self.active_tracks.items()
            if tr.missed_frames > 0 and tr.missed_frames >= self.max_missed_frames
        ]
        for tid in to_move:
            tr = self.active_tracks.pop(tid)
            tr.last_seen_ts = now
            self.archive[tid] = tr

    def update(self, detections: List[Tuple[np.ndarray, float, np.ndarray]]) -> List[Track]:
        now = self._now()

        for tr in self.active_tracks.values():
            tr.missed_frames += 1

        det_boxes = [d[0] for d in detections]
        assigned_dets = set()

        # Greedy IoU association
        for tid, tr in list(self.active_tracks.items()):
            best_iou = 0.0
            best_det_idx = -1

            for i, box in enumerate(det_boxes):
                if i in assigned_dets:
                    continue
                iou = iou_xyxy(tr.box_xyxy, box)
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = i

            if best_det_idx >= 0 and best_iou >= self.iou_threshold:
                box_xyxy, conf, roi_bgr = detections[best_det_idx]

                sig = color_signature(roi_bgr, method=self.color_method)
                hex_color, _ = dominant_dress_color_hex(roi_bgr, method=self.color_method)
                color_name = dominant_dress_color_name(roi_bgr, method=self.color_method)

                tr.box_xyxy = box_xyxy.copy()
                tr.conf = float(conf)
                tr.color_sig = sig
                tr.last_seen_ts = now
                tr.missed_frames = 0
                tr.age_frames += 1

                tr.dress_color_hex = hex_color
                tr.dress_color_name = color_name

                aspect_ratio = float(
                    (box_xyxy[2] - box_xyxy[0])
                    / max(1e-6, (box_xyxy[3] - box_xyxy[1]))
                )
                tr.body_type = classify_body_type(aspect_ratio)
                tr.height_px = estimate_height_px(box_xyxy)
                tr.height_cm = estimate_height_cm(box_xyxy)



                assigned_dets.add(best_det_idx)

        # Create new tracks for unassigned detections
        for i, (box_xyxy, conf, roi_bgr) in enumerate(detections):
            if i in assigned_dets:
                continue

            # Try re-id
            reid_track = self._try_reid(box_xyxy, conf, roi_bgr)
            if reid_track is not None and reid_track.track_id not in self.active_tracks:
                self.active_tracks[reid_track.track_id] = reid_track
                continue

            # New id
            sig = color_signature(roi_bgr, method=self.color_method)
            hex_color, _ = dominant_dress_color_hex(roi_bgr, method=self.color_method)
            color_name = dominant_dress_color_name(roi_bgr, method=self.color_method)

            aspect_ratio = float(
                (box_xyxy[2] - box_xyxy[0])
                / max(1e-6, (box_xyxy[3] - box_xyxy[1]))
            )
            tr = Track(
                track_id=self._next_id,
                box_xyxy=box_xyxy.copy(),
                conf=float(conf),
                color_sig=sig,
                last_seen_ts=now,
                missed_frames=0,
                age_frames=0,
                dress_color_name=color_name,
                dress_color_hex=hex_color,
                body_type=classify_body_type(aspect_ratio),
                height_px=estimate_height_px(box_xyxy),
            )
            self.active_tracks[self._next_id] = tr
            self._next_id += 1

        self._update_archive_from_missing()
        return list(self.active_tracks.values())

