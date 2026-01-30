# ai_api/ocr_engine.py

import re
import io
from typing import Dict, Any

from PIL import Image
import pytesseract


# ===========================
# Small helpers
# ===========================

def _to_float(s: str):
    try:
        # Replace common OCR issues like commas
        s = s.replace(",", ".")
        return float(re.findall(r"[0-9]+\.?[0-9]*", s)[0])
    except Exception:
        return None


def _find_first(pattern: str, text: str, flags=re.IGNORECASE):
    m = re.search(pattern, text, flags)
    return m.groups() if m else None


# ===========================
# Lazy PaddleOCR loader
# ===========================

_ocr_model = None


def _get_paddle_ocr():
    """
    Load PaddleOCR exactly once (safe with Django autoreload).
    """
    global _ocr_model
    if _ocr_model is None:
        from paddleocr import PaddleOCR
        _ocr_model = PaddleOCR(use_angle_cls=True, lang="en")
    return _ocr_model


def _run_ocr_paddle(image: Image.Image) -> str:
    """
    High-accuracy OCR using PaddleOCR.
    Falls back to pytesseract if anything goes wrong.
    """
    try:
        ocr = _get_paddle_ocr()
        result = ocr.ocr(image, cls=True)
        lines = []
        for block in result:
            if isinstance(block, list):
                for item in block:
                    lines.append(item[1][0])
        raw_text = "\n".join(lines)
        if raw_text.strip():
            return raw_text
    except Exception:
        pass

    # Fallback
    return pytesseract.image_to_string(image)


# ===========================
# Main extraction
# ===========================

def extract_inbody(file_bytes: bytes) -> Dict[str, Any]:
    """
    Accepts raw file bytes of an InBody report (JPG/PNG/PDF page -> image).
    Returns a structured dict that is JSON-serializable.
    """

    # 1) Load image
    image = Image.open(io.BytesIO(file_bytes))

    # 2) OCR
    raw_text = _run_ocr_paddle(image)
    text = raw_text.lower()

    # 3) Base dict (backwards-compatible keys)
    extracted: Dict[str, Any] = {
        "raw_text": raw_text,

        # flat fields (what your Page 3 already uses)
        "weight": None,
        "smm": None,
        "pbf": None,
        "bmi": None,
        "visceral_fat": None,
        "tbw": None,
        "protein": None,
        "minerals": None,
        "body_fat_mass": None,

        # NEW structured sub-sections
        "header": {},
        "body_composition": {},
        "muscle_fat": {},
        "obesity": {},
        "segmental_lean": {},
        "segmental_fat": {},
        "research_params": {},
        "history": {},
        "scores": {},
    }

    # -----------------------------
    # HEADER SECTION
    # -----------------------------
    # Example line (OCR’d):
    # "id | height | age | gender | test date / time"
    # "| 00011 172cm 63 male 14.03.2025. 20:47"

    header_match = _find_first(
        r"\b(\d{3,6})\s+(\d{3})\s*cm\s+(\d{1,2})\s+(male|female)\s+"
        r"(\d{2}\.\d{2}\.\d{4}).*?(\d{2}:\d{2})",
        text,
    )
    if header_match:
        rid, h_cm, age, gender, date_str, time_str = header_match
        extracted["header"] = {
            "report_id": rid,
            "height_cm": _to_float(h_cm),
            "age": _to_float(age),
            "gender": gender.capitalize(),
            "test_date": date_str,   # keep as string
            "test_time": time_str,
        }

    # -----------------------------
    # BODY COMPOSITION ANALYSIS
    # -----------------------------
    # Look around the "body composition analysis" block
    # and extract TBW, Protein, Minerals, Body Fat Mass, Weight.

    # Total Body Water
    m = _find_first(r"total body water.*?([0-9]+\.?[0-9]*)", text)
    if m:
        tbw = _to_float(m[0])
        extracted["tbw"] = tbw
        extracted["body_composition"]["total_body_water_l"] = tbw

    # Protein
    m = _find_first(r"protein ?\(kg\)?.*?([0-9]+\.?[0-9]*)", text)
    if m:
        protein = _to_float(m[0])
        extracted["protein"] = protein
        extracted["body_composition"]["protein_kg"] = protein

    # Minerals
    m = _find_first(r"minerals ?\(kg\)?.*?([0-9]+\.?[0-9]*)", text)
    if m:
        minerals = _to_float(m[0])
        extracted["minerals"] = minerals
        extracted["body_composition"]["minerals_kg"] = minerals

    # Body Fat Mass
    m = _find_first(r"body fat mass ?\(kg\)?.*?([0-9]+\.?[0-9]*)", text)
    if m:
        bfm = _to_float(m[0])
        extracted["body_fat_mass"] = bfm
        extracted["body_composition"]["body_fat_mass_kg"] = bfm

    # Weight
    # Prefer the "sum of above weight (kg) ..." line,
    # because there may be other "weight" words.
    m = _find_first(r"sum of the above.*?weight ?\(kg\)?.*?([0-9]+\.?[0-9]*)", text)
    if not m:
        # fallback generic
        m = _find_first(r"\bweight ?\(kg\)?.*?([0-9]+\.?[0-9]*)", text)
    if m:
        w = _to_float(m[0])
        extracted["weight"] = w
        extracted["body_composition"]["weight_kg"] = w

    # -----------------------------
    # MUSCLE–FAT ANALYSIS
    # -----------------------------
    # SMM (skeletal muscle mass)
    m = _find_first(r"smm.*?([0-9]+\.?[0-9]*)", text)
    if m:
        smm = _to_float(m[0])
        extracted["smm"] = smm
        extracted["muscle_fat"]["smm_kg"] = smm

    # Reuse body fat mass and weight for this section
    if extracted["weight"] is not None:
        extracted["muscle_fat"]["weight_kg"] = extracted["weight"]
    if extracted["body_fat_mass"] is not None:
        extracted["muscle_fat"]["body_fat_mass_kg"] = extracted["body_fat_mass"]

    # -----------------------------
    # OBESITY ANALYSIS (BMI, PBF)
    # -----------------------------
    m = _find_first(r"\bbmi\b.*?([0-9]+\.?[0-9]*)", text)
    if m:
        bmi = _to_float(m[0])
        extracted["bmi"] = bmi
        extracted["obesity"]["bmi"] = bmi

    m = _find_first(r"\bpbf\b.*?([0-9]+\.?[0-9]*)", text)
    if m:
        pbf = _to_float(m[0])
        extracted["pbf"] = pbf
        extracted["obesity"]["pbf_percent"] = pbf

    # -----------------------------
    # VISERAL FAT / RESEARCH PARAMS
    # -----------------------------
    # Basal Metabolic Rate
    m = _find_first(r"basal metabolic rate.*?([0-9]+\.?[0-9]*)", text)
    if m:
        bmr = _to_float(m[0])
        extracted["research_params"]["bmr_kcal"] = bmr

    # Waist-Hip Ratio
    m = _find_first(r"waist-?hip ratio.*?([0-9]+\.?[0-9]*)", text)
    if m:
        whr = _to_float(m[0])
        extracted["research_params"]["whr"] = whr

    # Visceral Fat Level
    m = _find_first(r"visceral fat level.*?([0-9]+\.?[0-9]*)", text)
    if m:
        v = _to_float(m[0])
        extracted["visceral_fat"] = v
        extracted["research_params"]["visceral_fat_level"] = v

    # Obesity Degree
    m = _find_first(r"obesity degree.*?([0-9]+\.?[0-9]*)", text)
    if m:
        obdeg = _to_float(m[0])
        extracted["research_params"]["obesity_degree_percent"] = obdeg

    # -----------------------------
    # INBODY SCORE
    # -----------------------------
    m = _find_first(r"inbody score.*?([0-9]{2,3})\s*/\s*([0-9]{2,3})", text)
    if m:
        score = _to_float(m[0])
        max_score = _to_float(m[1])
        extracted["scores"]["inbody_score"] = score
        extracted["scores"]["inbody_score_max"] = max_score

    # -----------------------------
    # SEGMENTAL LEAN & FAT
    # (heuristic: capture 5 consecutive kg values after section title)
    # -----------------------------
    def _extract_five_after(title: str, t: str):
        idx = t.find(title)
        if idx == -1:
            return [None] * 5
        sub = t[idx: idx + 800]  # window after title
        vals = re.findall(r"([0-9]+\.?[0-9]*)\s*kg", sub)
        out = []
        for v in vals[:5]:
            out.append(_to_float(v))
        while len(out) < 5:
            out.append(None)
        return out

    # Segmental Lean Analysis
    la, ra, trunk, ll, rl = _extract_five_after("segmental lean analysis", text)
    extracted["segmental_lean"] = {
        "left_arm_kg": la,
        "right_arm_kg": ra,
        "trunk_kg": trunk,
        "left_leg_kg": ll,
        "right_leg_kg": rl,
    }

    # Segmental Fat Analysis
    fla, fra, ftrunk, fll, frl = _extract_five_after("segmental fat analysis", text)
    extracted["segmental_fat"] = {
        "left_arm_kg": fla,
        "right_arm_kg": fra,
        "trunk_kg": ftrunk,
        "left_leg_kg": fll,
        "right_leg_kg": frl,
    }

    # -----------------------------
    # BODY COMPOSITION HISTORY
    # -----------------------------
    # At bottom: "Body Composition History ... Weight (kg) 71.2 ... SMM (kg) 30.3 ... PBF (%) 23.7"
    hist_idx = text.find("body composition history")
    if hist_idx != -1:
        hist_block = text[hist_idx: hist_idx + 600]
        hw = _find_first(r"weight ?\(kg\).*?([0-9]+\.?[0-9]*)", hist_block)
        hsmm = _find_first(r"smm ?\(kg\).*?([0-9]+\.?[0-9]*)", hist_block)
        hpbf = _find_first(r"pbf ?\(%\).*?([0-9]+\.?[0-9]*)", hist_block)

        extracted["history"] = {
            "weight_kg": _to_float(hw[0]) if hw else None,
            "smm_kg": _to_float(hsmm[0]) if hsmm else None,
            "pbf_percent": _to_float(hpbf[0]) if hpbf else None,
        }

    return extracted
