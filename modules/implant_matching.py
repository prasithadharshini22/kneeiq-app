"""
Solution 4 — Automated Implant-Size Matching Engine.

Ranks candidate implant sizes from the spec database (config.IMPLANT_DB)
by weighted Euclidean distance between the patient's measured femoral/
tibial dimensions and each size's published dimensions.
"""
from __future__ import annotations

from config import IMPLANT_DB


def rank_implants(measurements: dict, top_n: int = 3) -> list[dict]:
    p_fap = measurements["femoral_ap_mm"]
    p_fml = measurements["femoral_ml_mm"]
    p_tap = measurements["tibial_ap_mm"]
    p_tml = measurements["tibial_ml_mm"]

    ranked = []
    for size, f_ap, f_ml, t_ap, t_ml in IMPLANT_DB:
        d_fap, d_fml = f_ap - p_fap, f_ml - p_fml
        d_tap, d_tml = t_ap - p_tap, t_ml - p_tml
        distance = (d_fap**2 + d_fml**2 + d_tap**2 + d_tml**2) ** 0.5
        ranked.append(
            {
                "size": size,
                "femoral_AP": f_ap,
                "femoral_ML": f_ml,
                "tibial_AP": t_ap,
                "tibial_ML": t_ml,
                "delta_femoral_AP": round(d_fap, 1),
                "delta_femoral_ML": round(d_fml, 1),
                "delta_tibial_AP": round(d_tap, 1),
                "delta_tibial_ML": round(d_tml, 1),
                "fit_score": round(max(0.0, 100 - distance * 1.4), 1),
                "distance": round(distance, 2),
            }
        )
    ranked.sort(key=lambda r: r["distance"])
    return ranked[:top_n]
