# import argparse
# import os
# import time


# from typing import List, Tuple


# import cv2
# import numpy as np
# from ultralytics import YOLO

# # Allow running as a script (no package __init__ required)
# import sys
# from person_analysis_reid_system.app.tracker import PersonTracker
# _THIS_DIR = os.path.dirname(__file__)
# _PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
# if _PROJECT_ROOT not in sys.path:
#     from person_analysis_reid_system.app.tracker import PersonTracker

# from person_analysis_reid_system.app.detector import yolo_person_detections
# from person_analysis_reid_system.app.utils import FPSCounter
# from person_analysis_reid_system.config.config import get_config
# from person_analysis_reid_system.data.logging_utils import CsvLogger

import sys
import os
import numpy as np
import argparse
import time


from typing import List, Tuple


import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from tracker import PersonTracker
from detector import yolo_person_detections
from utils import FPSCounter

from config.config import get_config
from data.logging_utils import CsvLogger

def resize_to_fixed(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)


def draw_tracks(frame: np.ndarray, tracks, fps_val: float, tracker_archive_count: int):
    for tr in tracks:
        x1, y1, x2, y2 = tr.box_xyxy.astype(int).tolist()

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"ID: {tr.track_id} | {tr.dress_color_name or 'Unknown'} | {tr.conf:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        if tr.body_type:
            cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), (0, 0, 0), -1)

        cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    hud = f"FPS {fps_val:.1f} | Active {len(tracks)} | Archived {tracker_archive_count}"
    cv2.putText(frame, hud, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)


def get_args():
    p = argparse.ArgumentParser(description="Real-time person detection + tracking + re-identification")
    p.add_argument("--source", type=str, default="0", help="Webcam index or video file")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="YOLOv8 weights")
    p.add_argument("--conf", type=float, default=0.25, help="Detection confidence")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU")

    # tracking
    p.add_argument("--iou_threshold", type=float, default=0.3, help="Tracker IoU association threshold")
    p.add_argument("--max_missed", type=int, default=30, help="Frames to keep track before archiving")
    p.add_argument("--reid_ttl", type=float, default=20.0, help="Seconds to keep color signatures for re-ID")
    p.add_argument("--color_method", type=str, default="kmeans", choices=["kmeans", "mean"], help="Color signature")
    p.add_argument("--color_match_threshold", type=float, default=45.0, help="Lower is stricter")

    # display/perf
    p.add_argument("--resize", type=int, default=960, help="(legacy) max width resize for faster processing")

    # logging
    p.add_argument("--log_csv", type=str, default="data/logs.csv", help="CSV path for logging")
    p.add_argument("--no_log", action="store_true", help="Disable CSV logging")

    return p.parse_args()


def main():
    args = get_args()

    cfg = get_config(
        iou_threshold=args.iou_threshold,
        max_missed_frames=args.max_missed,
        reid_ttl_seconds=args.reid_ttl,
        color_method=args.color_method,
        color_match_threshold=args.color_match_threshold,
        resize_w=640,
        resize_h=480,
        height_scale_cm_per_px=0.30,
    )

    model = YOLO(args.model)
    model.fuse()

    source = 0 if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    tracker = PersonTracker(
        iou_threshold=cfg.iou_threshold,
        max_missed_frames=cfg.max_missed_frames,
        reid_ttl_seconds=cfg.reid_ttl_seconds,
        color_method=cfg.color_method,
        color_match_threshold=cfg.color_match_threshold,
    )

    fps = FPSCounter()

    logger = None
    if not args.no_log:
        log_path = args.log_csv
        if not os.path.isabs(log_path):
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
            log_path = os.path.join(repo_root, log_path)
        logger = CsvLogger(log_path)

    runtime_data = {}  # track_id -> {color, frames_seen, last_pos}

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = resize_to_fixed(frame, cfg.resize_w, cfg.resize_h)

        detections = yolo_person_detections(model, frame, conf=args.conf, iou_nms=args.iou)
        tracks = tracker.update(detections)
        fps_val = fps.update()

        if logger is not None:
            ts = time.time()
            logger.log_tracks(tracks, timestamp=ts)

        for tr in tracks:
            tid = tr.track_id
            last_pos = tr.box_xyxy.astype(int).tolist()  # [x1,y1,x2,y2]

            runtime_entry = runtime_data.setdefault(
                tid,
                {
                    "color": tr.dress_color_name or "Unknown",
                    "frames_seen": 0,
                    "last_pos": last_pos,
                },
            )
            runtime_entry["color"] = tr.dress_color_name or "Unknown"
            runtime_entry["frames_seen"] += 1
            runtime_entry["last_pos"] = last_pos

        draw_tracks(frame, tracks, fps_val, tracker_archive_count=len(tracker.archive))
        cv2.imshow("Person Detect-Track-ReID", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    for tr in list(tracker.active_tracks.values()) + list(tracker.archive.values()):
        tid = tr.track_id
        if tid not in runtime_data:
            runtime_data[tid] = {
                "color": tr.dress_color_name or "Unknown",
                "frames_seen": 0,
                "last_pos": tr.box_xyxy.astype(int).tolist(),
            }

    print("===== FINAL REPORT =====")
    print(f"\nTotal Persons Detected: {len(runtime_data)}\n")

    for tid in sorted(runtime_data.keys()):
        entry = runtime_data[tid]
        color = entry.get("color", "Unknown")
        frames_seen = entry.get("frames_seen", 0)
        last_pos = entry.get("last_pos")

        print(f"Person ID: {tid}")
        print(f"Color: {color}")
        print(f"Frames Seen: {frames_seen}")
        if last_pos is not None:
            x1, y1, x2, y2 = last_pos
            print(f"Last Known Position: [{x1}, {y1}, {x2}, {y2}]")
        print("")

    print("========================")


if __name__ == "__main__":
    main()

