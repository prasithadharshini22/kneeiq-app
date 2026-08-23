"""
Extra feature — Diet & Health Measures.

Returns general, non-prescriptive lifestyle guidance keyed to the
patient's OA-likeness risk band from Solution 3. Purely educational
content: paired everywhere with the app-wide disclaimer and a "consult
your clinician / dietitian" note. Not a prescription, not personalized
medical advice.
"""
from __future__ import annotations

from config import DIET_HEALTH_TIPS


def get_recommendations(risk_band: str) -> dict:
    return DIET_HEALTH_TIPS.get(risk_band, DIET_HEALTH_TIPS["Within expected range"])
