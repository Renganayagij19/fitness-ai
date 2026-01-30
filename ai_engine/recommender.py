import joblib
import numpy as np
from ai_engine.rag_engine import get_evidence

def get_ai_recommendation(data):
    goal_model = joblib.load("models/goal_model.pkl")
    dosage_model = joblib.load("models/dosage_model.pkl")
    features = np.array([[data.get("Age", 25), data.get("Weight (kg)", 70), data.get("Frequency (sessions per week)", 3)]])
    predicted_goal = goal_model.predict(features)[0]
    dosage = float(dosage_model.predict(features)[0])
    evidence = get_evidence(predicted_goal)
    return {
        "predicted_goal": predicted_goal,
        "recommended_dosage": round(dosage, 2),
        "evidence": evidence
    }
