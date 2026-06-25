from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    iou_threshold: float
    max_missed_frames: int

    reid_ttl_seconds: float
    color_method: str
    color_match_threshold: float
    resize_w: int
    resize_h: int
    height_scale_cm_per_px: float


def get_config(
    iou_threshold: float,
    max_missed_frames: int,
    reid_ttl_seconds: float,
    color_method: str,
    color_match_threshold: float,
    resize_w: int = 640,
    resize_h: int = 480,
    height_scale_cm_per_px: float = 0.30,
) -> Config:
    return Config(
        iou_threshold=iou_threshold,
        max_missed_frames=max_missed_frames,
        reid_ttl_seconds=reid_ttl_seconds,
        color_method=color_method,
        color_match_threshold=color_match_threshold,
        resize_w=resize_w,
        resize_h=resize_h,
        height_scale_cm_per_px=height_scale_cm_per_px,
    )


