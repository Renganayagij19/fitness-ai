import numpy as np
import random

def predict_goal_and_dosage(age, height, weight, goal):
    """
    Hybrid recommender: combines rule-based safety + lightweight ML-like heuristics
    """

    # --- Rule-based safety ---
    goal = goal.lower()
    safe_dosage = 3.0
    bmi = weight / ((height / 100) ** 2)
    protein_base = weight * 1.5

    # --- Smart adjustments (simulating learned behavior) ---
    intensity_factor = np.clip((bmi - 18) / 10, 0.8, 1.3)
    age_factor = 1 - ((age - 25) * 0.01)

    if goal == "muscle gain":
        dosage = 5.0 * intensity_factor
        protein = protein_base * 1.2
        water = weight * 0.045
    elif goal == "weight loss":
        dosage = 2.5 * age_factor
        protein = protein_base * 0.9
        water = weight * 0.05
    else:
        dosage = safe_dosage
        protein = protein_base
        water = weight * 0.04

    return (
        goal.title(),
        round(dosage, 2),
        round(protein, 1),
        round(water, 1),
    )
