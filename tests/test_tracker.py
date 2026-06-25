import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(__file__)
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))

# Ensure project root is on sys.path for imports
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# The package folder is named `person-analysis-reid-system`, which is not a valid Python identifier.
# We therefore add its parent to sys.path and import the internal Python package `person_analysis_reid_system`.
from person_analysis_reid_system.app.tracker import PersonTracker


def test_reid_color_match_resurrects_same_id():
    tracker = PersonTracker(color_match_threshold=1e9)  # very permissive

    box1 = np.array([0, 0, 10, 10], dtype=np.float32)
    roi1 = np.full((10, 10, 3), (0, 0, 255), dtype=np.uint8)  # red-ish in BGR
    tracker.update([(box1, 0.9, roi1)])

    # Force archive move
    for _ in range(tracker.max_missed_frames):
        tracker.update([])

    assert len(tracker.archive) == 1
    archived_id = next(iter(tracker.archive.keys()))

    box2 = np.array([50, 50, 60, 60], dtype=np.float32)
    roi2 = np.full((10, 10, 3), (0, 0, 255), dtype=np.uint8)
    tracks = tracker.update([(box2, 0.8, roi2)])

    ids = {t.track_id for t in tracks}
    assert archived_id in ids


def test_iou_association_keeps_same_id():
    tracker = PersonTracker(iou_threshold=0.2, max_missed_frames=5, reid_ttl_seconds=1e6)

    box1 = np.array([0, 0, 10, 10], dtype=np.float32)
    roi = np.full((10, 10, 3), (0, 255, 0), dtype=np.uint8)
    t1 = tracker.update([(box1, 0.9, roi)])
    id1 = t1[0].track_id

    box2 = np.array([1, 1, 11, 11], dtype=np.float32)
    t2 = tracker.update([(box2, 0.85, roi)])
    assert t2[0].track_id == id1

