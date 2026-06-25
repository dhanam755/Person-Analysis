import numpy as np

from utils import color_signature


def hex_from_bgr_sig(sig: np.ndarray) -> str:
    b, g, r = [int(x) for x in sig.tolist()]
    return f"#{r:02x}{g:02x}{b:02x}"


def dominant_dress_color_hex(roi_bgr: np.ndarray, method: str = "kmeans") -> tuple[str, np.ndarray]:
    """Return (hex, signature_vector(BGR))."""
    sig = color_signature(roi_bgr, method=method)
    return hex_from_bgr_sig(sig), sig


def dress_color_name_from_bgr(bgr: np.ndarray) -> str:
    """Map a dominant BGR color to one of: Red/Blue/Green/Yellow/Unknown."""
    b, g, r = [int(x) for x in bgr.tolist()]

    # Normalize to reduce sensitivity to brightness
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx <= 20 and (mx - mn) <= 15:
        return "Unknown"

    # Determine hue-ish by channel dominance
    if r >= g and r >= b:
        # red or yellow depending on green
        if g >= 120 or (g - b) >= 40:
            return "Yellow"
        return "Red"

    if b >= r and b >= g:
        return "Blue"

    if g >= r and g >= b:
        # green vs yellow-ish already handled by r dominance; still keep
        if r >= 120:
            return "Yellow"
        return "Green"

    return "Unknown"


def dominant_dress_color_name(roi_bgr: np.ndarray, method: str = "kmeans") -> str:
    sig = color_signature(roi_bgr, method=method)
    bgr = sig.astype(np.uint8)
    return dress_color_name_from_bgr(bgr)


def dominant_dress_color_hex_and_name(
    roi_bgr: np.ndarray,
    method: str = "kmeans",
) -> tuple[str, str, np.ndarray]:
    """Convenience: return (hex, name, signature_vector)."""
    sig = color_signature(roi_bgr, method=method)
    hex_color = hex_from_bgr_sig(sig)
    name = dress_color_name_from_bgr(sig.astype(np.uint8))
    return hex_color, name, sig

