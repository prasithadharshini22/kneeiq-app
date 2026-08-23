"""
Pixel-space segmentation output -> millimetre-scale clinical measurements.

Real deployments calibrate `pixel_spacing_mm` from the DICOM
PixelSpacing tag; this demo lets the user supply it (or a reference
object) via the sidebar, defaulting to a plausible AP-knee-radiograph value.
"""
from __future__ import annotations

# Typical single-view AP-radiograph AP:ML ratios used to derive an
# anterior-posterior estimate from the one measurable (medial-lateral)
# width when only a frontal image is available. Documented as an
# approximation in the UI — a lateral view or MRI volume would measure
# AP directly.
FEMUR_AP_TO_ML_RATIO = 0.86
TIBIA_AP_TO_ML_RATIO = 0.72


def px_to_mm(px: float, pixel_spacing_mm: float) -> float:
    return round(px * pixel_spacing_mm, 2)


def compute_measurements(seg: dict, pixel_spacing_mm: float) -> dict:
    fx, fy, fw, fh = seg["femur_box"]
    tx, ty, tw, th = seg["tibia_box"]

    femoral_ml = px_to_mm(fw, pixel_spacing_mm)
    tibial_ml = px_to_mm(tw, pixel_spacing_mm)
    meniscus_thickness_mm = px_to_mm(seg["joint_gap_px"], pixel_spacing_mm)

    femoral_ap = round(femoral_ml * FEMUR_AP_TO_ML_RATIO, 2)
    tibial_ap = round(tibial_ml * TIBIA_AP_TO_ML_RATIO, 2)

    return {
        "meniscus_thickness_mm": meniscus_thickness_mm,
        "femoral_ml_mm": femoral_ml,
        "femoral_ap_mm": femoral_ap,
        "tibial_ml_mm": tibial_ml,
        "tibial_ap_mm": tibial_ap,
        "pixel_spacing_mm": pixel_spacing_mm,
        "engine": seg.get("engine", "unknown"),
    }
