"""
Solution 3 — Statistical & Demographic Correlation Analysis.

Benchmarks a patient's measured meniscus thickness against age/sex-matched
population norms (config.MENISCUS_NORMS) using a simple z-score, and
reports how far the value sits toward the illustrative OA-cohort mean.
Correlation, not causation — framed as a screening signal, not a diagnosis.
"""
from __future__ import annotations

import math

from config import MENISCUS_NORMS


def _lookup_norm(age: int, sex: str):
    for amin, amax, s, mean_mm, sd_mm, oa_mean_mm in MENISCUS_NORMS:
        if amin <= age <= amax and s == sex:
            return mean_mm, sd_mm, oa_mean_mm
    # fall back to closest bracket by sex
    candidates = [r for r in MENISCUS_NORMS if r[2] == sex]
    candidates.sort(key=lambda r: min(abs(age - r[0]), abs(age - r[1])))
    _, _, _, mean_mm, sd_mm, oa_mean_mm = candidates[0]
    return mean_mm, sd_mm, oa_mean_mm


def analyze(thickness_mm: float, age: int, sex: str) -> dict:
    mean_mm, sd_mm, oa_mean_mm = _lookup_norm(age, sex)
    z = (thickness_mm - mean_mm) / sd_mm if sd_mm else 0.0
    # percentile via normal CDF approximation
    percentile = round(100 * 0.5 * (1 + math.erf(z / math.sqrt(2))), 1)

    # distance toward the OA-cohort mean vs the healthy mean, 0=healthy,1=OA-like
    span = mean_mm - oa_mean_mm
    oa_likeness = 0.0 if span <= 0 else max(0.0, min(1.0, (mean_mm - thickness_mm) / span))

    if oa_likeness >= 0.66:
        risk_band = "Elevated"
    elif oa_likeness >= 0.33:
        risk_band = "Borderline"
    else:
        risk_band = "Within expected range"

    return {
        "age": age,
        "sex": sex,
        "population_mean_mm": mean_mm,
        "population_sd_mm": sd_mm,
        "oa_cohort_mean_mm": oa_mean_mm,
        "z_score": round(z, 2),
        "percentile": percentile,
        "oa_likeness": round(oa_likeness * 100, 1),
        "risk_band": risk_band,
    }
