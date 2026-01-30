# rag_engine.py
import random

def get_evidence(query: str):
    evidence_bank = {
        "creatine": [
            "Creatine monohydrate shown to improve muscle mass and power output (Wackerhage et al., 2021).",
            "Supplementation with 3–5 g/day enhances resistance training performance (Schoenfeld et al., 2023)."
        ],
        "protein": [
            "Whey protein improves post-workout recovery and lean muscle gain (Phillips et al., 2020).",
            "High protein intake correlates with improved metabolic rate (Tinsley & La Bounty, 2019)."
        ],
        "bcaa": [
            "BCAAs reduce muscle soreness and fatigue during high-intensity training (Jackman et al., 2017)."
        ],
        "multivitamin": [
            "Daily multivitamin supplementation supports immune function and recovery (NIH, 2022)."
        ]
    }

    query = query.lower()
    for key, facts in evidence_bank.items():
        if key in query:
            return random.sample(facts, 1)
    return ["No direct evidence found. Please consult a certified nutritionist."]
