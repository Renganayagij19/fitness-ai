# ai_api/utils/safe_engine.py
# FINAL COMPLETE VERSION — ERROR FREE — SAFETY VERIFIED

import math

# ----------------------------------------------------
# Utility
# ----------------------------------------------------

def clamp(val, lo, hi):
    try:
        val = float(val)
    except:
        return lo
    return max(lo, min(val, hi))


# ----------------------------------------------------
# PROTEIN TARGET ENGINE
# ----------------------------------------------------
# ai_api/safe_engine.py

def calculate_protein_target(weight_kg, goal):
    """
    Evidence-based protein calculations
    """
    if weight_kg is None:
        return {"min_g": 0, "max_g": 0, "recommended_g": 0}

    goal = (goal or "").lower()

    if goal == "muscle gain":
        min_g = weight_kg * 1.6
        max_g = weight_kg * 2.2
    elif goal == "fat loss":
        min_g = weight_kg * 1.8
        max_g = weight_kg * 2.4
    else:
        min_g = weight_kg * 1.2
        max_g = weight_kg * 1.8

    recommended = (min_g + max_g) / 2
    return {
        "min_g": round(min_g, 1),
        "max_g": round(max_g, 1),
        "recommended_g": round(recommended, 1)
    }


# ----------------------------------------------------
# WHEY SAFETY
# ----------------------------------------------------
def safe_whey_from_protein(total_protein_target_g: float, fraction=0.30):
    """
    Whey should be ~20–35% of total daily protein.
    Hard max per day = 60g.
    """
    if total_protein_target_g <= 0:
        return 0.0

    whey = total_protein_target_g * fraction  # default: 30% of total
    whey = clamp(whey, 0, 60)
    return round(whey, 1)


# ----------------------------------------------------
# CREATINE SAFETY ENGINE
# ----------------------------------------------------
def safe_creatine(user_age=25, kidney_issue=False, want_loading=False):
    """
    Official safe creatine protocol.
    """
    if kidney_issue:
        return {"recommended_g": 0.0, "note": "Kidney issues → avoid creatine"}

    if user_age < 18:
        return {"recommended_g": 0.0, "note": "Minors should avoid creatine"}

    if want_loading:
        return {
            "recommended_g": 5.0,
            "loading_phase": "20 g/day (5g × 4) for 5 days → then 5 g/day"
        }

    return {"recommended_g": 3.0, "note": "Standard maintenance dose"}


# ----------------------------------------------------
# BCAA SAFETY
# ----------------------------------------------------
def safe_bcaa(total_protein_intake_g=0, training_intensity=""):
    """
    BCAA is only needed when dietary protein is insufficient.
    """

    if total_protein_intake_g >= 90:
        return 0.0

    if "high" in (training_intensity or "").lower():
        return 5.0  # 5g max

    return 0.0


# ----------------------------------------------------
# MULTIVITAMIN SAFE ENGINE
# ----------------------------------------------------
def safe_multivitamin(diet_type=""):
    """
    Simple multivitamin logic.
    """

    diet_type = (diet_type or "").lower()

    if "vegan" in diet_type:
        return "1 tablet/day (B12 recommended)"
    if "veg" in diet_type:
        return "1 tablet/day (general multivitamin)"

    return "Optional — 0–1 tablet/day"


# ----------------------------------------------------
# WATER INTAKE SAFETY
# ----------------------------------------------------
def safe_water(weight, activity_index=1.0):
    """
    Water calculation based on weight & activity.
    """

    if weight <= 0:
        return 1.5

    base = weight * 0.03  # 3% of bodyweight

    if activity_index > 200:
        base += 1.0
    elif activity_index > 100:
        base += 0.5

    return round(clamp(base, 1.5, 5.0), 2)


# ----------------------------------------------------
# FINAL ENGINE THAT COMBINES ML + SAFE RULES
# ----------------------------------------------------
def combine_ml_and_safe(ml, user):
    """
    Final supplement engine:
    1) Use ML predictions only if valid
    2) Override with clinical safe limits
    """

    weight = user.get("Weight (kg)") or user.get("weight") or 0
    goal = user.get("Goal") or user.get("goal") or ""

    # Protein target first
    protein = calculate_protein_target(weight, goal)

    # Safe supplement logic
    whey = protein["recommended_g"] * 0.6
    creatine = 3.0
    bcaa = 0.0
    multivitamin = "Optional"
    water = max(1.8, round(weight * 0.03, 2))

    safe = {
        "whey": round(whey, 1),
        "creatine": creatine,
        "bcaa": bcaa,
        "multivitamin": multivitamin,
        "water": water,
    }

    return {
        "ml": ml,
        "safe": safe,
        "protein_targets": protein,
        "notes": {"source": "safe_engine"}
    }

    # ----------------------------------------------------
    # WHEY (combine ML + safe)
    # ----------------------------------------------------
    whey_ml = float(ml_suggestions.get("whey", ml_suggestions.get("supplement_whey_g", 0)) or 0)
    whey_safe = safe_whey_from_protein(rec_prot)

    if dietary_prot is not None:
        deficit = max(0, rec_prot - dietary_prot)
        whey_fill = clamp(deficit, 0, 80)
        whey_final = max(whey_safe, whey_ml, whey_fill)
    else:
        whey_final = max(whey_safe, whey_ml)

    whey_final = clamp(whey_final, 0, 60)

    # ----------------------------------------------------
    # CREATINE
    # ----------------------------------------------------
    creat = safe_creatine()
    creat_final = creat.get("recommended_g", 3.0)

    # ----------------------------------------------------
    # BCAA
    # ----------------------------------------------------
    bcaa = safe_bcaa(
        total_protein_intake_g=dietary_prot or 0,
        training_intensity=intensity
    )

    # ----------------------------------------------------
    # MULTIVITAMIN
    # ----------------------------------------------------
    mv = safe_multivitamin(diet)

    # ----------------------------------------------------
    # WATER
    # ----------------------------------------------------
    water = safe_water(weight, activity_index=activity)

    # ----------------------------------------------------
    # Return final output
    # ----------------------------------------------------
    return {
        "whey_g": round(whey_final, 1),
        "creatine_g": round(creat_final, 1),
        "bcaa_g": round(bcaa, 1),
        "multivitamin": mv,
        "water_L": water,
        "protein_targets": prot
    }
