import os
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

BASE = "/mnt/d/fitness_ai_final"
MODEL_DIR = os.path.join(BASE, "models")
DATA_PATH = os.path.join(BASE, "data/processed/final_dataset.csv")
OUT_DIR = MODEL_DIR

# Load artifacts
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
goal_model = joblib.load(os.path.join(MODEL_DIR, "goal_model.pkl"))
dosage_model = joblib.load(os.path.join(MODEL_DIR, "dosage_model.pkl"))

# Load data
df = pd.read_csv(DATA_PATH)
print(f"✅ Dataset loaded: {df.shape}")

# Remove target columns if present
targets = ["Goal", "supplement_creatine_g", "supplement_whey_g"]
df = df.drop(columns=[c for c in targets if c in df.columns], errors="ignore")

# Apply label encoders
for col, le in label_encoders.items():
    if col in df.columns:
        df[col] = df[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)

# Derive engineered features (if missing)
if "BMI" not in df.columns and all(c in df.columns for c in ["Height (cm)", "Weight (kg)"]):
    df["BMI"] = df["Weight (kg)"] / ((df["Height (cm)"] / 100) ** 2)

if "Workout_Load" not in df.columns and all(c in df.columns for c in ["Duration (minutes per session)", "Frequency (sessions per week)"]):
    df["Workout_Load"] = df["Duration (minutes per session)"] * df["Frequency (sessions per week)"]

# Add missing numeric columns expected during training
expected_features = list(getattr(scaler, "feature_names_in_", df.columns))
for feat in expected_features:
    if feat not in df.columns:
        print(f"⚠️ Adding missing feature: {feat} (filled with 0)")
        df[feat] = 0

# Reorder columns
df = df.reindex(columns=expected_features, fill_value=0)

# Handle NaNs
df = df.fillna(df.median(numeric_only=True))

# Scale
X_scaled = scaler.transform(df)

# ========== SHAP for regression (dosage model) ==========
print("🔍 Generating SHAP explanations for dosage model...")

try:
    explainer = shap.TreeExplainer(dosage_model)
    shap_values = explainer.shap_values(X_scaled[:200])
except Exception as e:
    print("⚠️ TreeExplainer failed due to model compatibility. Using KernelExplainer instead.\nError:", e)
    # Use only a few samples for speed
    background = shap.sample(X_scaled, 50, random_state=42)
    explainer = shap.KernelExplainer(dosage_model.predict, background)
    shap_values = explainer.shap_values(X_scaled[:50], nsamples=100)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_scaled[:50], feature_names=df.columns, show=False)
plt.title("SHAP Summary — Dosage Model")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "shap_dosage_summary.png"))
plt.close()
print("✅ Saved: shap_dosage_summary.png")

# Local explanation for first user
try:
    sample = X_scaled[:1]
    vals = explainer.shap_values(sample)
    plt.figure(figsize=(8, 5))
    shap.plots.waterfall(
        shap.Explanation(
            values=vals[0] if isinstance(vals, list) else vals,
            base_values=getattr(explainer, "expected_value", 0),
            data=sample[0],
            feature_names=df.columns,
        ),
        show=False
    )
    plt.title("Local SHAP — Dosage Prediction (User 1)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "shap_dosage_user1.png"))
    plt.close()
    print("✅ Saved: shap_dosage_user1.png")
except Exception as e:
    print("⚠️ Could not create local SHAP plot:", e)

print("🎯 All SHAP plots saved successfully in:", OUT_DIR)

# Local explanation for first user
try:
    sample = X_scaled[:1]
    vals = explainer.shap_values(sample)

    # Handle SHAP array shape differences automatically
    if isinstance(vals, list):
        vals = vals[0]
    if isinstance(vals, np.ndarray) and vals.ndim > 1:
        vals = vals[0]

    plt.figure(figsize=(8, 5))
    shap.plots.waterfall(
        shap.Explanation(
            values=vals,
            base_values=np.mean(getattr(explainer, "expected_value", 0)),
            data=sample[0],
            feature_names=df.columns,
        ),
        show=False
    )
    plt.title("Local SHAP — Dosage Prediction (User 1)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "shap_dosage_user1.png"))
    plt.close()
    print("✅ Saved: shap_dosage_user1.png")
except Exception as e:
    print("⚠️ Could not create local SHAP plot:", e)
