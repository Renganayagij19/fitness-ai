import pandas as pd
import numpy as np
import os

from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer
from sklearn.preprocessing import OrdinalEncoder
from imblearn.over_sampling import SMOTENC

RND = 42
np.random.seed(RND)

# ---------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------
df = pd.read_csv("../data/raw/final_dataset.csv")
target_col = "Goal"

# ---------------------------------------------------------
# 2. DETECT NUMERIC/CATEGORICAL
# ---------------------------------------------------------
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != target_col]

categorical_cols = [c for c in df.columns if c not in numeric_cols and c != target_col]

print("Numeric:", numeric_cols)
print("Categorical:", categorical_cols)

# ---------------------------------------------------------
# 3. CLEAN MISSING VALUES
# ---------------------------------------------------------
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode().iloc[0])

df[target_col] = df[target_col].fillna(df[target_col].mode().iloc[0])

# ---------------------------------------------------------
# 4. BUILD METADATA FOR CTGAN
# ---------------------------------------------------------
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(df)

# ---------------------------------------------------------
# 5. TRAIN CTGAN
# ---------------------------------------------------------
print("\nTraining CTGAN...")

synth = CTGANSynthesizer(
    metadata=metadata,
    enforce_rounding=True,
    epochs=200,
)

synth.fit(df)

print("CTGAN training complete!")

# ---------------------------------------------------------
# 6. GENERATE SYNTHETIC SAMPLES
# ---------------------------------------------------------
print("\nGenerating 1500 CTGAN samples...")
synthetic_df = synth.sample(1500)

# Fix column types
for col in numeric_cols:
    synthetic_df[col] = pd.to_numeric(synthetic_df[col], errors='coerce').fillna(df[col].median())

for col in categorical_cols:
    synthetic_df[col] = synthetic_df[col].astype(str)

synthetic_df[target_col] = synthetic_df[target_col].astype(str)

print("Synthetic CTGAN shape:", synthetic_df.shape)

# ---------------------------------------------------------
# 7. COMBINE ORIGINAL + CTGAN
# ---------------------------------------------------------
combined = pd.concat([df, synthetic_df], ignore_index=True)

# ---------------------------------------------------------
# 8. APPLY SMOTENC
# ---------------------------------------------------------
X = combined.drop(columns=[target_col])
y = combined[target_col]

enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
X[categorical_cols] = enc.fit_transform(X[categorical_cols])

categorical_index = [X.columns.get_loc(c) for c in categorical_cols]

print("\nApplying SMOTENC...")

sm = SMOTENC(
    categorical_features=categorical_index,
    random_state=42
)

X_res, y_res = sm.fit_resample(X, y)

df_res = pd.DataFrame(X_res, columns=X.columns)
df_res[target_col] = y_res

print("After SMOTE:", df_res[target_col].value_counts())

# ---------------------------------------------------------
# 9. SMART AUGMENTATION
# ---------------------------------------------------------
def smart_noise(df_part):
    df_new = df_part.copy()
    for col in numeric_cols:
        df_new[col] += np.random.normal(0, 0.02, len(df_part))
    return df_new

def smart_scale(df_part):
    df_new = df_part.copy()
    scale = np.random.uniform(0.97, 1.05)
    for col in numeric_cols:
        df_new[col] *= scale
    return df_new

extra = []
classes = df_res[target_col].unique()

for cls in classes:
    cls_df = df_res[df_res[target_col] == cls]
    extra.append(smart_noise(cls_df.sample(100, replace=True)))
    extra.append(smart_scale(cls_df.sample(100, replace=True)))

extra_df = pd.concat(extra, ignore_index=True)

# ---------------------------------------------------------
# 10. FINAL MERGE → EXACT 3000 ROWS
# ---------------------------------------------------------
final = pd.concat([df_res, extra_df], ignore_index=True)
final = final.sample(3000, replace=True, random_state=42).reset_index(drop=True)

# ---------------------------------------------------------
# 11. SAVE
# ---------------------------------------------------------
os.makedirs("../data/processed", exist_ok=True)
output_path = "../data/processed/final_dataset_combined_3000.csv"
final.to_csv(output_path, index=False)

print("\n🎉 DONE! Saved:", output_path)
print("Final shape:", final.shape)