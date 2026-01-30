import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error
import xgboost as xgb
import joblib

# ============================================================
# 1. LOAD DATA
# ============================================================
data_path = "/mnt/d/fitness_ai_final/data/processed/final_dataset.csv"
df = pd.read_csv(data_path)
print(f"✅ Dataset Loaded: {df.shape}")

# ============================================================
# 2. ENCODING + FEATURE ENGINEERING
# ============================================================
label_encoders = {}
categorical_cols = df.select_dtypes(include=['object']).columns

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Derived features
if all(c in df.columns for c in ["Height (cm)", "Weight (kg)"]):
    df["BMI"] = df["Weight (kg)"] / ((df["Height (cm)"] / 100) ** 2)

if all(c in df.columns for c in ["Duration (minutes per session)", "Frequency (sessions per week)"]):
    df["Workout_Load"] = df["Duration (minutes per session)"] * df["Frequency (sessions per week)"]

# ============================================================
# 3. DEFINE TARGETS
# ============================================================
target_goal = "Goal"
target_dosage = "supplement_creatine_g"  # You can change to predict other dosages

X = df.drop(columns=[target_goal, target_dosage], errors="ignore")
y_goal = df[target_goal]
y_dosage = df[target_dosage]

# ============================================================
# 4. TRAIN/TEST SPLIT
# ============================================================
X_train, X_test, y_goal_train, y_goal_test, y_dosage_train, y_dosage_test = train_test_split(
    X, y_goal, y_dosage, test_size=0.2, random_state=42
)

# ============================================================
# 5. SCALING
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# 6. TRAIN GOAL MODEL (CLASSIFICATION)
# ============================================================
goal_model = xgb.XGBClassifier(
    eval_metric="mlogloss",
    use_label_encoder=False,
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

goal_model.fit(X_train_scaled, y_goal_train)
goal_preds = goal_model.predict(X_test_scaled)
goal_acc = accuracy_score(y_goal_test, goal_preds)
print(f"🎯 Goal Prediction Accuracy: {goal_acc * 100:.2f}%")

# ============================================================
# 7. TRAIN DOSAGE MODEL (REGRESSION)
# ============================================================
dosage_model = xgb.XGBRegressor(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

dosage_model.fit(X_train_scaled, y_dosage_train)
dosage_preds = dosage_model.predict(X_test_scaled)

r2 = r2_score(y_dosage_test, dosage_preds)
mae = mean_absolute_error(y_dosage_test, dosage_preds)
print(f"💊 Dosage Prediction → R²: {r2:.3f}, MAE: {mae:.3f}")

# ============================================================
# 8. SAVE MODELS & ENCODERS
# ============================================================
os.makedirs("/mnt/d/fitness_ai_final/models", exist_ok=True)

joblib.dump(goal_model, "/mnt/d/fitness_ai_final/models/goal_model.pkl")
joblib.dump(dosage_model, "/mnt/d/fitness_ai_final/models/dosage_model.pkl")
joblib.dump(scaler, "/mnt/d/fitness_ai_final/models/scaler.pkl")
joblib.dump(label_encoders, "/mnt/d/fitness_ai_final/models/label_encoders.pkl")
joblib.dump(X.columns.tolist(), "../models/feature_columns.pkl")

print("\n✅ Models trained & saved successfully!")
print("📁 Saved in: /mnt/d/fitness_ai_final/models/")
