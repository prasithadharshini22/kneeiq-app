"""
Solution 1 — Classical Image Processing (OpenCV-based segmentation)
Solution 2 — Deep-Learning-style segmentation

Both expose the same signature so the rest of the pipeline is agnostic to
which "engine" produced the mask:

    result = segment(image_bgr, mode="classical" | "deep_learning")
    result -> dict(mask, femur_box, tibia_box, joint_gap_px, overlay, contours)

Solution 2 note
----------------
A real U-Net/CNN checkpoint (trained on labeled MRI/X-ray masks, e.g. the
OAI dataset referenced in the deck) is not bundled with this hackathon demo.
`_segment_deep_learning` implements a clearly-labeled, drop-in-replaceable
stand-in (adaptive thresholding + morphology) so the *pipeline contract* —
mask in, dimensions out — is real and demonstrable end-to-end today. Swap
`_segment_deep_learning` for `model.predict(image)` once a trained
checkpoint is available; nothing downstream needs to change.
"""
from __future__ import annotations

import cv2
import numpy as np


def make_synthetic_knee_image(width: int = 640, height: int = 640, seed: int | None = None) -> np.ndarray:
    """Generate a plausible grayscale AP-knee-radiograph-style synthetic
    image so the app is fully demoable without real patient data. Returns
    a BGR uint8 image."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width), 18, dtype=np.uint8)

    # soft tissue gradient background
    yy, xx = np.mgrid[0:height, 0:width]
    vignette = 1 - ((xx - width / 2) ** 2 + (yy - height / 2) ** 2) / (1.3 * (width / 2) ** 2)
    vignette = np.clip(vignette, 0, 1)
    img = (img + vignette * 35).astype(np.uint8)

    cx = width // 2
    joint_y = int(height * 0.48)
    gap = int(rng.integers(24, 44))  # px joint space -> proxy for meniscus thickness
    femur_bottom = joint_y - gap // 2   # lowest row belonging to femur
    tibia_top = joint_y + gap // 2      # highest row belonging to tibia

    femur_w = int(width * 0.30)
    condyle_h = 80

    # femur: rounded condyle (bottom half of an ellipse) + straight shaft above it
    condyle = np.zeros((height, width), np.uint8)
    cv2.ellipse(condyle, (cx, femur_bottom), (femur_w, condyle_h), 0, 0, 360, 255, -1)
    row_mask = np.zeros_like(condyle)
    row_mask[: femur_bottom + 1, :] = 255
    condyle = cv2.bitwise_and(condyle, row_mask)
    img[condyle > 0] = 215
    shaft_w = int(femur_w * 0.55)
    cv2.rectangle(img, (cx - shaft_w, 40), (cx + shaft_w, femur_bottom - condyle_h), 198, -1)

    # tibia: flat plateau + shaft below
    tibia_w = int(width * 0.27)
    cv2.rectangle(img, (cx - tibia_w, tibia_top), (cx + tibia_w, tibia_top + 130), 208, -1)
    cv2.rectangle(img, (cx - int(tibia_w * 0.5), tibia_top + 130), (cx + int(tibia_w * 0.5), height - 30), 200, -1)

    # subtle cortical outline on the tibial plateau only (the condyle
    # already has a filled edge from the ellipse fill above)
    cv2.rectangle(img, (cx - tibia_w, tibia_top), (cx + tibia_w, tibia_top + 130), 232, 3)

    # meniscus wedge shadows sitting inside the joint gap, either side
    cv2.ellipse(img, (cx - tibia_w + 25, joint_y), (30, max(gap // 2, 6)), 0, 0, 360, 150, -1)
    cv2.ellipse(img, (cx + tibia_w - 25, joint_y), (30, max(gap // 2, 6)), 0, 0, 360, 150, -1)

    noise = rng.normal(0, 6, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _largest_contours(mask: np.ndarray, n: int = 6):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    return [c for c in contours[:n] if cv2.contourArea(c) > 400]


def _measure_joint_gap(mask: np.ndarray, cx: int, window: int = 40) -> int:
    """Scan a band of columns around the joint's horizontal center and
    find the background run that separates the femur (top) bone run from
    the tibia (bottom) bone run in the central third of the image, i.e.
    the joint space. Returns the median gap in pixels across columns
    where a clean split was found, so a single noisy/merged column can't
    collapse the whole measurement."""
    h, _ = mask.shape
    band_top, band_bottom = int(h * 0.30), int(h * 0.72)
    gaps = []
    for x in range(max(cx - window, 0), min(cx + window, mask.shape[1])):
        col = mask[band_top:band_bottom, x]
        ys = np.where(col > 0)[0]
        if len(ys) < 10:
            continue
        diffs = np.diff(ys)
        if len(diffs) == 0:
            continue
        biggest = int(diffs.max())
        if biggest >= 6:  # a real background run, not just 1-2px noise
            gaps.append(biggest)
    if not gaps:
        return 20
    return int(np.median(gaps))


def _bone_boxes_from_mask(mask: np.ndarray):
    """Split a binary bone mask into an upper (femur) and lower (tibia)
    region using the mask's own vertical center of mass, then return
    bounding boxes + the pixel gap between them along the joint line."""
    ys, xs = np.where(mask > 0)
    if len(ys) < 50:
        h, w = mask.shape
        return (0, 0, w, h // 2), (0, h // 2, w, h // 2), h // 10

    mid = int(np.mean(ys))
    upper = mask.copy()
    upper[mid:, :] = 0
    lower = mask.copy()
    lower[:mid, :] = 0

    def bbox(m):
        ys2, xs2 = np.where(m > 0)
        if len(ys2) == 0:
            return (0, 0, 0, 0)
        return int(xs2.min()), int(ys2.min()), int(xs2.max() - xs2.min()), int(ys2.max() - ys2.min())

    femur_box = bbox(upper)
    tibia_box = bbox(lower)

    cx = mask.shape[1] // 2
    gap_px = _measure_joint_gap(mask, cx)
    return femur_box, tibia_box, gap_px


def _segment_classical(gray: np.ndarray):
    """Solution 1: grayscale -> blur -> Canny edges -> contour/threshold
    based bone segmentation."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    _, bone_mask = cv2.threshold(blur, 150, 255, cv2.THRESH_BINARY)
    bone_mask = cv2.morphologyEx(bone_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    bone_mask = cv2.morphologyEx(bone_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours = _largest_contours(bone_mask)
    femur_box, tibia_box, gap_px = _bone_boxes_from_mask(bone_mask)
    return {
        "mask": bone_mask,
        "edges": edges,
        "contours": contours,
        "femur_box": femur_box,
        "tibia_box": tibia_box,
        "joint_gap_px": gap_px,
        "engine": "Classical CV (Canny + contour/threshold)",
    }


def _segment_deep_learning(gray: np.ndarray):
    """Solution 2 stand-in: adaptive thresholding + morphological cleanup
    approximates a trained U-Net's smoother, less-threshold-sensitive
    mask. Same output contract as the classical engine — this function is
    the single place to swap in `model.predict()` once weights exist."""
    blur = cv2.bilateralFilter(gray, 7, 60, 60)
    bone_mask = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, -8
    )
    bone_mask = cv2.morphologyEx(bone_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    bone_mask = cv2.morphologyEx(bone_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    # keep only sizeable components (denoise), mimicking a trained model's
    # cleaner instance masks
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bone_mask, connectivity=8)
    clean = np.zeros_like(bone_mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 1500:
            clean[labels == i] = 255
    bone_mask = clean

    edges = cv2.Canny(bone_mask, 50, 150)
    contours = _largest_contours(bone_mask)
    femur_box, tibia_box, gap_px = _bone_boxes_from_mask(bone_mask)
    return {
        "mask": bone_mask,
        "edges": edges,
        "contours": contours,
        "femur_box": femur_box,
        "tibia_box": tibia_box,
        "joint_gap_px": gap_px,
        "engine": "Deep-Learning-style (adaptive segmentation, U-Net-ready interface)",
    }


def segment(image_bgr: np.ndarray, mode: str = "classical") -> dict:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if mode == "deep_learning":
        result = _segment_deep_learning(gray)
    else:
        result = _segment_classical(gray)
    result["mode"] = mode
    return result


def build_overlay(image_bgr: np.ndarray, seg: dict, teal_bgr=(166, 184, 22), navy_bgr=(64, 35, 11)) -> np.ndarray:
    """Draw contours + femur/tibia boxes + joint line on a copy of the image."""
    overlay = image_bgr.copy()
    cv2.drawContours(overlay, seg["contours"], -1, teal_bgr, 2)

    fx, fy, fw, fh = seg["femur_box"]
    tx, ty, tw, th = seg["tibia_box"]
    if fw and fh:
        cv2.rectangle(overlay, (fx, fy), (fx + fw, fy + fh), navy_bgr, 2)
        cv2.putText(overlay, "Femur", (fx, max(fy - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, navy_bgr, 2, cv2.LINE_AA)
    if tw and th:
        cv2.rectangle(overlay, (tx, ty), (tx + tw, ty + th), navy_bgr, 2)
        cv2.putText(overlay, "Tibia", (tx, ty + th + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, navy_bgr, 2, cv2.LINE_AA)

    cx = image_bgr.shape[1] // 2
    if fh and th:
        y1 = fy + fh
        y2 = ty
        cv2.line(overlay, (cx - 60, y1), (cx - 60, y2), teal_bgr, 3)
        cv2.putText(overlay, "Meniscus gap", (cx - 55, (y1 + y2) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, teal_bgr, 2, cv2.LINE_AA)
    return overlay
