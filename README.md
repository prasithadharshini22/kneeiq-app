# KneeIQ — AI-Assisted Meniscus & Implant Sizing

Streamlit + LangChain reference app implementing **all 6 solutions** from
the problem brief as one working pipeline:

```
Image → Segmentation (S1/S2) → Measurement → OA Correlation (S3)
      → Implant Matching (S4) → AI Report (S5) → Review & Sign-off (S6)
```

## 1. Run it (2 minutes)

```bash
cd knee_oa_app
python3 -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
streamlit run app.py
```

No real patient image? Click **"🎲 Generate demo image"** in the app —
it synthesizes a plausible AP-knee-radiograph-style image so the whole
pipeline is demoable with zero setup, offline, in front of judges.

No OpenAI/Anthropic key? Leave the sidebar LLM provider on **"None"** —
Solution 5 automatically drops to a deterministic offline report template
that still shows every number. If you *do* add a key and the call fails
for any reason (no wifi at the venue, rate limit, bad key), the app
**catches it and falls back automatically** — the demo never breaks on
stage.

## 2. What maps to what

| Slide / Solution | Where it lives | What it does |
|---|---|---|
| Solution 1 — Classical CV | `modules/segmentation.py` (`_segment_classical`) | Grayscale → Canny edges → threshold/contour bone segmentation |
| Solution 2 — Deep Learning | `modules/segmentation.py` (`_segment_deep_learning`) | Adaptive-threshold + morphology stand-in behind the *same* interface a trained U-Net would use — swap in `model.predict()` later with zero downstream changes |
| Measurement | `modules/measurement.py` | Pixel → mm conversion via `pixel_spacing`; AP estimated from ML via literature ratios on a single frontal view |
| Solution 3 — Statistical/Demographic Correlation | `modules/correlation.py` | Z-score & percentile vs age/sex-matched norms, OA-likeness score |
| Solution 4 — Implant Matching | `modules/implant_matching.py` | Ranks `config.IMPLANT_DB` by weighted distance to measured dimensions |
| Solution 5 — AI Reporting | `modules/report_generator.py` | LangChain `ChatOpenAI` / `ChatAnthropic` call with a guaranteed offline fallback |
| Solution 6 — Visualization & Review | `modules/visualization.py` + `app.py` (Review tab) | Overlay + legend, clinician override, sign-off, audit trail, exportable report |

`config.py` holds the palette, the phased roadmap, the synthetic implant
spec table, and the meniscus-thickness reference norms — all clearly
labeled as illustrative/synthetic calibration data to swap for a real
institutional dataset (e.g. OAI) before any clinical use.

## 3. Two-minute demo script

1. **Hook (10s):** "Knee OA assessment today is manual, subjective, and
   slow — and implant sizing depends on the same inconsistent process.
   We built one pipeline that automates all of it, with a clinician
   always in the loop."
2. **Generate a demo image**, hit **Run full AI pipeline**.
3. **Segmentation tab:** point out the femur/tibia boxes + joint-space
   overlay; toggle the sidebar to "Compare both" to show Solution 1 vs 2
   side by side — explainability vs accuracy trade-off.
4. **OA Correlation tab:** show the percentile/OA-likeness bar — "this is
   where raw geometry becomes a clinically meaningful signal."
5. **Implant Matching tab:** ranked shortlist, not a black-box single
   answer — "standardizes sizing without removing surgeon judgment."
6. **AI Report tab:** plain-language draft for physician sign-off.
7. **Review & Sign-off tab:** *this is the differentiator* — override a
   measurement, watch downstream numbers recompute live, sign off, show
   the audit trail, download the report. "Human-in-the-loop, just like
   FDA-cleared AI imaging tools."
8. **Roadmap tab:** close on the phased plan — "Phase 1 ships today,
   Phase 2 adds a trained model when labeled data exists, Phase 3 is
   already built."

## 4. Honest caveats to state if asked

- The synthetic demo image and reference norms are illustrative, not a
  validated clinical dataset — the interface contract (mask → mm →
  correlation → matching) is real and production-shaped.
- Solution 2's "deep learning" engine is a clearly-labeled classical
  stand-in behind the same function signature a trained U-Net would use;
  no trained checkpoint ships with a 2-hour build.
- AP dimensions are estimated from a single frontal view via literature
  ratios; a lateral view or MRI volume would measure AP directly.
