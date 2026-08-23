"""
Solution 6 — Interactive Visualization & Verification Interface.

Pure helper functions used by the Streamlit review step: drawing a
measurement legend onto the overlay image, and formatting an audit-trail
entry each time a clinician adjusts or signs off on a measurement. The
interactive controls (sliders, override inputs, sign-off button) live in
app.py since they're Streamlit-specific.
"""
from __future__ import annotations

import datetime as _dt

import cv2
import numpy as np


def draw_legend(image_bgr: np.ndarray, entries: list[tuple[str, str]]) -> np.ndarray:
    """Draw a small translucent legend panel (label -> value pairs) in the
    bottom-left corner of the image."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    pad = 10
    line_h = 22
    panel_h = pad * 2 + line_h * len(entries)
    panel_w = 260
    x0, y0 = 10, h - panel_h - 10

    sub = out[y0 : y0 + panel_h, x0 : x0 + panel_w].copy()
    overlay = np.zeros_like(sub)
    blended = cv2.addWeighted(sub, 0.35, overlay, 0.65, 0)
    out[y0 : y0 + panel_h, x0 : x0 + panel_w] = blended
    cv2.rectangle(out, (x0, y0), (x0 + panel_w, y0 + panel_h), (200, 200, 200), 1)

    for i, (label, value) in enumerate(entries):
        ty = y0 + pad + line_h * i + 15
        cv2.putText(out, f"{label}: {value}", (x0 + 10, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def audit_entry(action: str, detail: str) -> dict:
    return {
        "timestamp": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "detail": detail,
    }
