import csv
import os
from typing import Iterable


class CsvLogger:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        self._ensure_header()

    def _ensure_header(self):
        if os.path.exists(self.csv_path) and os.path.getsize(self.csv_path) > 0:
            return
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "id",
                    "timestamp",
                    "dress_color",

                    "conf",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "body_type",
                    "height_px",
                ]
            )

    def log_tracks(self, tracks: Iterable, timestamp: float):
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for tr in tracks:
                x1, y1, x2, y2 = tr.box_xyxy.astype(int).tolist()
                w.writerow(
                    [
                        tr.track_id,
                        timestamp,
                        getattr(tr, "dress_color_name", tr.dress_color_hex),

                        getattr(tr, "conf", 0.0),
                        x1,
                        y1,
                        x2,
                        y2,
                        getattr(tr, "body_type", ""),
                        getattr(tr, "height_px", 0.0),
                    ]
                )

