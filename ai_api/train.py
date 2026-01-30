# train.py — Full training + SHAP PNG generation (Option B)
# Usage: python train.py
# Requirements: pandas, numpy, scikit-learn, xgboost, joblib, shap, matplotlib

import os
import sys
import re
import json
import math
import joblib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
RND = 42
np.random.seed(RND)

# ---------- Paths (auto-detect common locations) ----------
CSV_WIN = r"D:\fitness_ai_final\data\raw\final_dataset_augmented_3000.csv"
CSV_POSIX = "/mnt/d/fitness_ai_final/data/raw/final_dataset_augmented_3000.csv"

if os.path.exists(CSV_WIN):
    INPUT_CSV = CSV_WIN
elif os.path.exists(CSV_POSIX):
    INPUT_CSV = CSV_POSIX
else:
    print("ERROR: Augmented CSV not found at expected paths.")
    print("Searched:", CSV_WIN, "and", CSV_POSIX)
    sys.exit(1)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(INPUT_CSV), "..", ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
PROCESSED_CSV = os.path.join(PROCESSED_DIR, "dataset_3000.csv")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

print("Using dataset:", INPUT_CSV)
print("Models folder:", MODELS_DIR)
print("Processed CSV:", PROCESSED_CSV)

# ---------- Config ----------
TARGETS = [
    "supplement_whey_g",
    "supplement_creatine_g",
    "supplement_BCAA_g",
    "supplement_multivitamin_mg",
    "Water Intake (L/day)"
]

CANDIDATE_FEATURES = [
    "Age","Gender","Height (cm)","Weight (kg)",
    "Body Fat %","Muscle Mass (kg)","BMI",
    "Workout Type","Intensity","Duration (minutes per session)",
    "Frequency (sessions per week)","Diet Type","Meals per day",
    "Sleep Hours per night","Energy Level (1–5)","Recovery Score",
    "Activity Index","Goal"
]

# ---------- Helpers ----------
def safe_name(s):
    s = s.replace(" ", "_")
    return re.sub(r"[^\w\-_\.]", "", s)

def clean_ctgan(df):
    """Conservative cleaning of common CTGAN artifacts and numeric coercion heuristic."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            s = df[col].astype(str).str.strip()
            s = s.str.replace(r'^[\[\(\{]+', '', regex=True)
            s = s.str.replace(r'[\]\)\}]+$', '', regex=True)
            s = s.str.replace('"', '', regex=False).str.replace("'", "", regex=False)
            s = s.str.replace(",", "", regex=False)
            s = s.str.strip()
            coerced = pd.to_numeric(s, errors='coerce')
            if coerced.notna().sum() >= max(1, int(0.25 * len(coerced))):
                df[col] = coerced
            else:
                df[col] = s
    return df

def coerce_numeric_cols(df, cols):
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(r'[^\d\-\+eE\.]', '', regex=True), errors='coerce')
            df[c] = df[c].fillna(df[c].median())
    return df

# ---------- Load ----------

df_raw = pd.read_csv(INPUT_CSV)
print("Raw shape:", df_raw.shape)

# Remove corrupted "Energy Level" variants if present
bad_energy = [c for c in df_raw.columns if "Energy Level" in c and c != "Energy Level (1–5)"]
if bad_energy:
    print("Dropping corrupted Energy Level columns:", bad_energy)
    df_raw.drop(columns=bad_energy, inplace=True)

df = clean_ctgan(df_raw)

# ---------- Determine features & targets ----------
features = [c for c in CANDIDATE_FEATURES if c in df.columns]
targets = [t for t in TARGETS if t in df.columns]

print("Features used:", features)
print("Targets found:", targets)
if not targets:
    print("No targets found. Exiting.")
    sys.exit(1)

# ---------- Build processed DF ----------
df_proc = df[features + targets].copy()

# Coerce object-cols that look numeric
for col in df_proc.columns:
    if df_proc[col].dtype == object:
        tmp = pd.to_numeric(df_proc[col].astype(str).str.replace(r'[^\d\-\+eE\.]', '', regex=True), errors='coerce')
        if tmp.notna().sum() >= max(1, int(0.25 * len(tmp))):
            df_proc[col] = tmp

# Fill missing values
for col in df_proc.columns:
    if pd.api.types.is_numeric_dtype(df_proc[col]):
        df_proc[col] = df_proc[col].fillna(df_proc[col].median())
    else:
        mode = df_proc[col].mode(dropna=True)
        df_proc[col] = df_proc[col].fillna(mode.iloc[0] if not mode.empty else "")

# Save processed CSV for reproducibility and UI
df_proc.to_csv(PROCESSED_CSV, index=False)
print("Saved processed:", PROCESSED_CSV)

# ---------- Feature typing ----------
numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(df_proc[c])]
categorical_features = [c for c in features if c not in numeric_features]

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

# Save feature metadata (used by UI)
meta = {"features": features, "numeric": numeric_features, "categorical": categorical_features}
with open(os.path.join(MODELS_DIR, "feature_metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("Saved feature metadata")

# ---------- Preprocessor ----------
transformers = []
if numeric_features:
    transformers.append(("num", StandardScaler(), numeric_features))
if categorical_features:
    transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features))

preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

# ---------- Training loop ----------
for target in targets:
    print("\n---------- TRAINING:", target, "----------")
    X = df_proc[features].copy()
    y = pd.to_numeric(df_proc[target], errors='coerce').fillna(df_proc[target].median())

    # ensure numeric features are numeric
    X = coerce_numeric_cols(X, numeric_features)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=RND)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("xgb", xgb.XGBRegressor(
            n_estimators=260, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror",
            random_state=RND, n_jobs=4))
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"MAE: {mae:.4f} | R2: {r2:.4f}")

    # Save model with joblib
    safe = safe_name(target)
    model_path = os.path.join(MODELS_DIR, f"{safe}_model.pkl")
    joblib.dump(pipeline, model_path, compress=3)
    print("Saved model:", model_path)

    # Save background CSV sample for SHAP
    try:
        bg_raw = X_train.sample(min(200, len(X_train)), random_state=RND)
        bg_csv = os.path.join(MODELS_DIR, f"{safe}_background_raw.csv")
        bg_raw.to_csv(bg_csv, index=False)
        print("Saved background CSV:", bg_csv)
    except Exception as e:
        print("Warning saving background CSV:", e)

    # --------- SHAP PNG generation (robust) ----------
    try:
        preproc = pipeline.named_steps["preprocessor"]
        # Transform background for explainer
        bg_proc_array = preproc.transform(bg_raw)

        # Build feature names after preprocessing
        feature_names = numeric_features.copy()
        if categorical_features:
            ohe = preproc.named_transformers_["cat"]
            try:
                cat_names = list(ohe.get_feature_names_out(categorical_features))
            except Exception:
                # fallback: pseudo names
                cat_names = []
                # produce minimal columns via transform of single-row
                try:
                    sample_df = pd.DataFrame([bg_raw.iloc[0][categorical_features]])
                    sample_ohe = ohe.transform(sample_df)
                    for i, c in enumerate(categorical_features):
                        # estimate number of encoded columns for each categorical feature by splitting evenly
                        # fallback names:
                        for j in range(sample_ohe.shape[1] // len(categorical_features) + 1):
                            cat_names.append(f"{c}_enc_{j}")
                except Exception:
                    # final fallback
                    cat_names = [f"cat_{i}" for i in range(bg_proc_array.shape[1] - len(numeric_features))]
            feature_names += cat_names

        # create DataFrame for bg_proc so SHAP aligns with names
        try:
            df_bg_proc = pd.DataFrame(bg_proc_array, columns=feature_names)
        except Exception:
            df_bg_proc = pd.DataFrame(bg_proc_array)

        # robust explainer — uses model.predict
        explainer = shap.Explainer(pipeline.predict, df_bg_proc)
        sv = explainer(df_bg_proc)  # shap.Explanation

        # SUMMARY DOT PLOT
        plt.figure(figsize=(8,6))
        shap.summary_plot(sv.values, df_bg_proc, show=False)
        summary_path = os.path.join(MODELS_DIR, f"{safe}_summary_plot.png")
        plt.savefig(summary_path, dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved:", summary_path)

        # BAR PLOT
        plt.figure(figsize=(6,4))
        shap.summary_plot(sv.values, df_bg_proc, plot_type="bar", show=False)
        bar_path = os.path.join(MODELS_DIR, f"{safe}_bar_plot.png")
        plt.savefig(bar_path, dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved:", bar_path)

        # WATERFALL for a sample (use a test sample)
        sample_df = X_test.iloc[[0]]
        sample_proc = preproc.transform(sample_df)
        # make DataFrame for sample_proc to pass to explainer
        try:
            df_sample_proc = pd.DataFrame(sample_proc, columns=df_bg_proc.columns)
        except Exception:
            df_sample_proc = pd.DataFrame(sample_proc)
        sample_sv = explainer(df_sample_proc)
        plt.figure(figsize=(7,9))
        shap.plots.waterfall(sample_sv[0], max_display=12, show=False)
        wf_path = os.path.join(MODELS_DIR, f"{safe}_waterfall_plot.png")
        plt.savefig(wf_path, dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved:", wf_path)

    except Exception as e:
        print("Warning: SHAP PNG generation failed for", target, "->", repr(e))
        # continue (model already saved)

print("\nALL DONE. Check the models folder for .pkl, background CSVs and PNGs:")
print(MODELS_DIR)
