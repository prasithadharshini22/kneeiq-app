"""
Central configuration: palette, copy, and synthetic-but-plausible clinical
reference data used across the pipeline (implant DB, meniscus-thickness
norms). Swap these for real institutional datasets in production.
"""

APP_TITLE = "KneeIQ — AI Meniscus & Implant Sizing Assistant"
APP_TAGLINE = "From raw knee image to a clinician-verified sizing recommendation."

# ---------------------------------------------------------------- palette --
# "Reading-room console" identity: deep clinical navy, a monitor-glow
# teal for live/interactive data, warm amber and clinical coral reserved
# for risk signals only. Grounded in imaging-console aesthetics, not a
# generic tech gradient.
INK = "#0A1626"          # near-black navy — hero / deep surfaces
NAVY = "#0F2544"         # primary brand navy
NAVY_2 = "#1B3A63"       # secondary navy — gradients, hover states
TEAL = "#1FCBB6"         # signal teal — the one accent that "glows"
TEAL_DARK = "#0E9384"    # teal for text-on-light (AA contrast)
AMBER = "#D98E2B"        # borderline / caution
WARN = "#D98E2B"         # alias kept for backward compatibility
GOOD = "#0E9384"
BAD = "#D9503A"          # clinical coral-red, not pure alarm red
BG = "#F3F6FA"           # page background — cool paper, not warm cream
CARD = "#FFFFFF"
MUTED = "#5B6B80"
BORDER = "#E1E7F0"
TEXT_INK = "#0E1826"

FONT_DISPLAY = "'Space Grotesk', 'Segoe UI', sans-serif"
FONT_BODY = "'Inter', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Consolas', monospace"

PHASES = {
    1: {"label": "Foundation", "solutions": [1, 3]},
    2: {"label": "Precision", "solutions": [2]},
    3: {"label": "Clinical Utility", "solutions": [4, 5, 6]},
}

PIPELINE_STEPS = [
    ("Image Input", "Upload or simulate an X-ray / MRI slice."),
    ("Segmentation", "Classical CV or Deep-Learning-style masking of femur, tibia & meniscus."),
    ("Measurement", "Convert pixel geometry into millimetre-scale joint & meniscus dimensions."),
    ("OA Correlation", "Benchmark measurements against age/sex-matched population norms."),
    ("Implant Matching", "Rank the closest-fitting implant sizes from the spec database."),
    ("AI Report + Review", "LLM-drafted summary, clinician overlay review & sign-off."),
]

# ---------------------------------------------------- meniscus reference --
# Approximate, literature-informed normal medial meniscus thickness ranges
# (mm) by age bracket & sex, plus an illustrative OA-cohort mean. Synthetic
# calibration data for demo purposes — replace with an institutional /
# OAI-derived cohort before any clinical use.
MENISCUS_NORMS = [
    # age_min, age_max, sex, mean_mm, sd_mm, oa_mean_mm
    (18, 39, "Female", 5.8, 0.6, 4.6),
    (18, 39, "Male", 6.3, 0.6, 5.0),
    (40, 59, "Female", 5.5, 0.6, 4.2),
    (40, 59, "Male", 6.0, 0.6, 4.6),
    (60, 90, "Female", 5.0, 0.7, 3.6),
    (60, 90, "Male", 5.5, 0.7, 4.0),
]

# --------------------------------------------------------- implant sizes --
# Synthetic femoral/tibial component spec table (mm), modeled loosely on
# published TKA sizing ranges. Illustrative reference module only.
IMPLANT_DB = [
    # size, femoral_AP, femoral_ML, tibial_AP, tibial_ML
    (1, 55.5, 59.0, 40.0, 60.0),
    (2, 58.5, 62.5, 42.5, 63.0),
    (3, 61.5, 66.0, 45.0, 66.5),
    (4, 64.5, 70.0, 47.5, 70.0),
    (5, 67.5, 73.5, 50.0, 73.5),
    (6, 70.5, 77.0, 52.5, 77.0),
    (7, 73.5, 80.5, 55.0, 80.5),
    (8, 76.5, 84.0, 57.5, 84.0),
]

DISCLAIMER = (
    "Research / hackathon prototype. Outputs are AI-assisted estimates, not a "
    "diagnosis or a prescription — all findings require clinician review and "
    "sign-off before any clinical or surgical use."
)

# ------------------------------------------------------------- languages --
LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Tamil": "ta",
    "Spanish": "es",
    "French": "fr",
}

# ----------------------------------------------- diet & lifestyle advice --
# General, non-prescriptive lifestyle guidance for knee-joint health.
# Educational only — not a prescription; always paired with the disclaimer
# and a "talk to your clinician / dietitian" note in the UI.
DIET_HEALTH_TIPS = {
    "Within expected range": {
        "summary": "Measurements look within the expected range for this age/sex group. Focus is on maintenance and prevention.",
        "diet": [
            "Balanced diet with adequate protein to support muscle around the joint",
            "Include calcium & vitamin D sources (dairy, leafy greens, fortified foods) for bone health",
            "Omega-3 rich foods (fish, walnuts, flaxseed) — associated with lower joint inflammation",
            "Maintain a healthy hydration level to support cartilage cushioning",
        ],
        "lifestyle": [
            "Regular low-impact activity — walking, swimming, cycling",
            "Maintain a healthy body weight to reduce joint load",
            "Quadriceps & hamstring strengthening to support knee stability",
            "Routine check-ups to monitor any change over time",
        ],
    },
    "Borderline": {
        "summary": "Measurements are at the border of the expected range — a good time for proactive lifestyle steps and closer monitoring.",
        "diet": [
            "Anti-inflammatory diet pattern (vegetables, fruits, whole grains, olive oil)",
            "Limit processed sugar & refined carbohydrates, linked with inflammation",
            "Adequate protein intake to preserve muscle mass supporting the joint",
            "Consider a registered dietitian consult for a personalized plan",
        ],
        "lifestyle": [
            "Low-impact exercise (swimming, cycling, elliptical) over high-impact running",
            "Gradual weight management if BMI is elevated — even 5-10% loss reduces joint load meaningfully",
            "Physiotherapist-guided strengthening & flexibility routine",
            "Follow-up imaging/assessment at a clinician-recommended interval",
        ],
    },
    "Elevated": {
        "summary": "The OA-likeness score is elevated — this is a signal for clinical follow-up, not a diagnosis. Lifestyle steps below support joint health alongside professional care.",
        "diet": [
            "Anti-inflammatory diet emphasis: leafy greens, berries, fatty fish, nuts, olive oil",
            "Reduce ultra-processed food, excess sugar, and excess sodium",
            "Discuss vitamin D / calcium status and any supplements with a clinician before starting",
            "Weight-management plan with a dietitian if applicable — significant joint-load benefit",
        ],
        "lifestyle": [
            "Prioritize a clinician visit to confirm findings with proper imaging/exam",
            "Low-impact movement only until cleared — avoid high-impact loading",
            "Physiotherapy referral for joint-support strengthening and gait assessment",
            "Consider assistive measures (supportive footwear, knee bracing) if advised by a clinician",
        ],
    },
}
