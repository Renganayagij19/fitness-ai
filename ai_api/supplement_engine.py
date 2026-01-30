# ai_api/supplement_engine.py
import math
from typing import Dict, Any

# Physiological safe ranges (minimum, maximum) — conservative clinical defaults
SAFE_LIMITS = {
    "whey":     (0.0, 60.0),   # grams/day (whey per serving; total protein handled separately)
    "creatine": (3.0, 5.0),    # grams/day
    "bcaa":     (3.0, 15.0),   # grams/day
    "multivitamin_mg": (50.0, 1000.0),  # mg/day for generic multivitamin (cap large)
    "water_l":  (1.5, 6.0)     # liters/day (lower/upper safe bounds)
}

# Recommended protein per kg depending on goal
PROTEIN_RANGES_G_PER_KG = {
    "maintenance": (1.2, 1.6),
    "hypertrophy": (1.6, 2.2),
    "cutting": (1.6, 2.4),  # higher protein helps preserve muscle
    "endurance": (1.4, 1.8),
}

def clamp(value: float, low: float, high: float) -> float:
    try:
        v = float(value)
    except Exception:
        return float(low)
    if math.isnan(v):
        return float(low)
    return max(float(low), min(float(high), v))

def compute_protein_target_grams(user: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute a safe protein target range (grams/day) based on weight (kg) and goal.
    user should contain: weight_kg (float), goal (str), smm_kg (optional), activity_level (optional)
    Returns { 'min_g', 'max_g', 'recommended_g' }
    """
    weight = user.get("weight_kg")
    if weight is None:
        # fallback average
        weight = user.get("estimated_weight_kg", 70.0)

    goal = (user.get("goal") or "").lower()
    if "bulk" in goal or "gain" in goal or "hypertrophy" in goal:
        rng = PROTEIN_RANGES_G_PER_KG["hypertrophy"]
    elif "cut" in goal or "lose" in goal or "cutting" in goal:
        rng = PROTEIN_RANGES_G_PER_KG["cutting"]
    elif "endurance" in goal:
        rng = PROTEIN_RANGES_G_PER_KG["endurance"]
    else:
        rng = PROTEIN_RANGES_G_PER_KG["maintenance"]

    min_g = rng[0] * weight
    max_g = rng[1] * weight

    # if skeletal muscle mass (SMM) is provided, nudge the middle toward SMM proportion
    smm = user.get("smm_kg")
    recommended = (min_g + max_g) / 2.0
    if smm:
        # modest adjustment: more SMM -> slightly higher protein within range
        factor = 1.0 + max(0.0, (smm / (weight + 1.0) - 0.45))  # 0.45 approximate SMM ratio baseline
        recommended = clamp(recommended * factor, min_g, max_g)

    return {"min_g": round(min_g, 1), "max_g": round(max_g, 1), "recommended_g": round(recommended, 1)}

def normalized_model_to_safe(model_preds: Dict[str, float], user: Dict[str, Any]) -> Dict[str, Any]:
    """
    Accepts raw model predictions (keys: whey, creatine, bcaa, multivitamin_mg, water_l)
    Returns a dict with:
      - 'raw': raw model outputs
      - 'clamped': clamped-to-safe-range values
      - 'protein_target': computed protein target using weight/goal
      - 'final_recommendation': recommended final dose (grams or mg/l)
    """
    raw = model_preds.copy()

    # default missing keys
    keys = ["whey", "creatine", "bcaa", "multivitamin_mg", "water_l"]
    for k in keys:
        if k not in raw:
            raw[k] = 0.0

    # clamp each using SAFE_LIMITS
    clamped = {}
    clamped["whey"] = clamp(raw["whey"], *SAFE_LIMITS["whey"])
    clamped["creatine"] = clamp(raw["creatine"], *SAFE_LIMITS["creatine"])
    clamped["bcaa"] = clamp(raw["bcaa"], *SAFE_LIMITS["bcaa"])
    clamped["multivitamin_mg"] = clamp(raw.get("multivitamin_mg", 0.0), *SAFE_LIMITS["multivitamin_mg"])
    clamped["water_l"] = clamp(raw.get("water_l", 2.5), *SAFE_LIMITS["water_l"])

    # Compute protein target from user data (grams/day)
    protein_target = compute_protein_target_grams(user)

    # Make final recommendations:
    # - For whey: recommend either model value clamped OR a portion of protein target (e.g. 30-40% of daily protein),
    #   but do not exceed clamp. We'll recommend max of clamped value and a whey-serving estimate derived from protein target.
    protein_total_rec = protein_target["recommended_g"]
    # assume whey portion: 30% of protein_total (this is a choice — could be adjusted)
    whey_serving_est = protein_total_rec * 0.30
    # final whey recommendation: choose a conservative approach: mean of clamped and whey_serving_est
    final_whey = round((clamped["whey"] + clamp(whey_serving_est, *SAFE_LIMITS["whey"])) / 2.0, 1)

    # Creatine: if user already over safe, clamp; otherwise keep clamped (3-5 g/day)
    final_creatine = round(clamped["creatine"], 1)

    # BCAA: keep clamped but if protein_total >= 1.6g/kg, BCAA can be lower; choose min(clamped, 10)
    final_bcaa = round(min(clamped["bcaa"], 15.0), 1)

    # Multivitamin: clamp, but flag 0 -> suggest at least a standard multivitamin
    final_multi = round(clamped["multivitamin_mg"], 1)
    if final_multi < 50:
        final_multi = max(final_multi, 100.0)

    # Water: compute suggested water by weight/activity if available
    weight = user.get("weight_kg")
    suggested_water = clamped["water_l"]
    if weight:
        # base ~ 0.033 L/kg -> roughly 33 mL per kg; add if activity high
        base = clamp(weight * 0.033, *SAFE_LIMITS["water_l"])
        activity = (user.get("activity_level") or "").lower()
        add = 0.0
        if "high" in activity or "very" in activity or "intense" in activity:
            add = 0.5
        elif "moderate" in activity:
            add = 0.25
        suggested_water = clamp(max(clamped["water_l"], base + add), *SAFE_LIMITS["water_l"])
        suggested_water = round(suggested_water, 2)

    final = {
        "whey_g": final_whey,
        "creatine_g": final_creatine,
        "bcaa_g": final_bcaa,
        "multivitamin_mg": final_multi,
        "water_l": suggested_water,
    }

    return {
        "raw": {k: round(float(v), 3) for k, v in raw.items()},
        "clamped": clamped,
        "protein_target": protein_target,
        "final_recommendation": final
    }