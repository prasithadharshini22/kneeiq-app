"""
Solution 5 — AI-Generated Clinical Summary (LangChain LLM reporting layer).

Structured numeric outputs from Solutions 1-4 are handed to an LLM (via
LangChain) which drafts a plain-language, clinician-facing summary.

Reliability note: hackathon demos die when Wi-Fi or an API key does. This
module ALWAYS returns a usable report — if no API key is configured, the
LangChain call fails, or there's no network, it transparently falls back
to a deterministic, template-based summary built from the same structured
data, and labels the report accordingly.
"""
from __future__ import annotations

from config import DISCLAIMER
from modules import translate as translate_mod


PROMPT_TEMPLATE = """You are a clinical-imaging assistant drafting a DRAFT, \
plain-language summary for a physician to review before it is finalized. \
Be concise (120-180 words), factual, and clearly label this as AI-assisted. \
Do not state a diagnosis; describe findings and note that clinician review \
is required. Write the entire summary in {language} — do not mix languages.

Patient context:
- Age: {age}, Sex: {sex}

Segmentation & measurement ({engine}):
- Medial meniscus thickness (proxy from joint space): {thickness} mm
- Femoral dimensions (AP x ML): {f_ap} x {f_ml} mm
- Tibial dimensions (AP x ML): {t_ap} x {t_ml} mm

Population correlation:
- Age/sex-matched normal mean: {pop_mean} mm (SD {pop_sd})
- Percentile vs normal population: {percentile}
- OA-likeness score: {oa_likeness}% ({risk_band})

Top implant-size candidate:
- Size {top_size} (fit score {top_fit}/100)

Write the summary now, in {language}."""


def _template_fallback(ctx: dict) -> str:
    return (
        f"**AI-Drafted Summary (offline template — no LLM call made)**\n\n"
        f"Patient: {ctx['age']}-year-old {ctx['sex'].lower()}. Automated segmentation "
        f"({ctx['engine']}) estimated a medial meniscus thickness (joint-space proxy) of "
        f"**{ctx['thickness']} mm**, against an age/sex-matched normal mean of "
        f"{ctx['pop_mean']} mm (SD {ctx['pop_sd']}) — the "
        f"{ctx['percentile']}th percentile for this demographic. The composite "
        f"OA-likeness score is **{ctx['oa_likeness']}%**, flagged as *{ctx['risk_band']}*. "
        f"Femoral dimensions were estimated at {ctx['f_ap']} x {ctx['f_ml']} mm (AP x ML) "
        f"and tibial dimensions at {ctx['t_ap']} x {ctx['t_ml']} mm. Cross-referencing the "
        f"implant specification database, the closest-fitting component is **Size "
        f"{ctx['top_size']}** (fit score {ctx['top_fit']}/100); see the ranked shortlist "
        f"for alternatives. This is a screening-level, AI-assisted estimate only — "
        f"correlation with meniscus thickness is not diagnostic of OA on its own. "
        f"**Clinician review, image verification, and clinical correlation are required "
        f"before this informs any diagnostic or surgical decision.**"
    )


def _build_context(measurements: dict, corr: dict, top_implant: dict, age: int, sex: str, language: str = "English") -> dict:
    return {
        "age": age,
        "sex": sex,
        "language": language,
        "engine": measurements.get("engine", "n/a"),
        "thickness": measurements["meniscus_thickness_mm"],
        "f_ap": measurements["femoral_ap_mm"],
        "f_ml": measurements["femoral_ml_mm"],
        "t_ap": measurements["tibial_ap_mm"],
        "t_ml": measurements["tibial_ml_mm"],
        "pop_mean": corr["population_mean_mm"],
        "pop_sd": corr["population_sd_mm"],
        "percentile": corr["percentile"],
        "oa_likeness": corr["oa_likeness"],
        "risk_band": corr["risk_band"],
        "top_size": top_implant["size"],
        "top_fit": top_implant["fit_score"],
    }


def generate_report(
    measurements: dict,
    corr: dict,
    top_implant: dict,
    age: int,
    sex: str,
    provider: str = "none",
    api_key: str | None = None,
    model_name: str | None = None,
    language: str = "English",
) -> dict:
    """Returns {"text": str, "source": "llm"|"fallback", "note": str}."""
    ctx = _build_context(measurements, corr, top_implant, age, sex, language)

    if provider == "none" or not api_key:
        fallback_text = _template_fallback(ctx)
        note = "No LLM provider configured — using deterministic offline template."
        if language != "English":
            result = translate_mod.translate_text(fallback_text, language)
            if result["translated"]:
                fallback_text = result["text"]
                note += f" Machine-translated to {language} (Google Translate)."
            else:
                note += f" {result['note']}" if result["note"] else f" Could not translate to {language} — showing English."
        return {
            "text": fallback_text,
            "source": "fallback",
            "note": note,
        }

    try:
        prompt_text = PROMPT_TEMPLATE.format(**ctx)

        if provider == "openai":
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=model_name or "gpt-4o-mini", api_key=api_key, temperature=0.3)
        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            llm = ChatAnthropic(model=model_name or "claude-3-5-haiku-latest", api_key=api_key, temperature=0.3)
        else:
            raise ValueError(f"Unknown provider: {provider}")

        from langchain_core.messages import HumanMessage

        response = llm.invoke([HumanMessage(content=prompt_text)])
        text = response.content if hasattr(response, "content") else str(response)
        return {
            "text": text.strip() + f"\n\n---\n*{DISCLAIMER}*",
            "source": "llm",
            "note": f"Generated via LangChain + {provider} ({model_name or 'default model'}).",
        }
    except Exception as exc:  # noqa: BLE001 - any failure must degrade gracefully
        fallback = _template_fallback(ctx)
        note = f"LLM call failed ({exc.__class__.__name__}: {exc}); showing offline template instead."
        if language != "English":
            result = translate_mod.translate_text(fallback, language)
            if result["translated"]:
                fallback = result["text"]
                note += f" Machine-translated to {language} (Google Translate)."
        return {
            "text": fallback,
            "source": "fallback",
            "note": note,
        }
