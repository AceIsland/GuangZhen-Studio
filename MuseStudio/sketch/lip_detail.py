"""Stabilize the apparent focus of a tracked mouth without blending video frames."""

import cv2
import numpy as np
from scipy import ndimage


def _edge_ratio(luma, roi):
    # The ratio responds to changes in edge width even if the mouth opens
    # and the contrast of the teeth against the mouth changes considerably.
    def rms(radius):
        residual = luma[roi] - cv2.GaussianBlur(luma, (0, 0), radius)[roi]
        return np.sqrt(np.mean(residual * residual))

    return rms(0.78) / max(1.0, rms(1.85))


def corrections(predictions, centers):
    """Return bounded luminance adjustments, local to this actor and this take."""
    h, w = predictions[0].shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    changes = np.zeros((len(predictions), h, w), dtype=np.float32)
    if len(predictions) < 3:
        return changes
    readings = []
    for i, (bgr, (mx, my)) in enumerate(zip(predictions, centers, strict=True)):
        x, y = round(mx), round(my)
        # This is the same sharpening as the compositing pass, evaluated on luma.
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray += 0.52 * (gray - cv2.GaussianBlur(gray, (0, 0), 0.92))
        # Subtract the broad edge response to avoid flashing tooth highlights.
        detail = (gray - cv2.GaussianBlur(gray, (0, 0), 0.70)) - 0.30 * (
            gray - cv2.GaussianBlur(gray, (0, 0), 1.62)
        )
        roi = np.s_[max(0, y - 10) : y + 12, max(0, x - 19) : x + 19]
        base = _edge_ratio(gray, roi)
        high = _edge_ratio(gray + detail, roi)
        low = _edge_ratio(gray - 0.6 * detail, roi)
        readings.append((base, high, low))
        changes[i] = detail

    # Only the scalar focus estimate crosses a frame boundary. Each correction
    # uses that frame's own pixels, so teeth cannot leak into a closed mouth.
    base, high, low = np.asarray(readings, dtype=float).T
    target = ndimage.median_filter(base, size=9, mode="nearest")
    delta = ndimage.gaussian_filter1d(target, 2.6, mode="nearest") - base
    gains = np.where(
        delta > 0, delta / np.maximum(high - base, 0.012), 0.6 * delta / np.maximum(base - low, 0.012)
    )
    for i, ((mx, my), gain) in enumerate(zip(centers, np.clip(gains, -0.58, 1.15), strict=True)):
        distance = ((xx - mx) / 27) ** 2 + ((yy - my - 1) / 15) ** 2
        fade = np.clip((1.17 - distance) * 2.5, 0, 1)
        changes[i] = np.clip(gain * changes[i], -9, 9) * fade
    return changes
