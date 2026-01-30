import pandas as pd
import numpy as np
import re
import os

# -------------------------------------------
# Paths (Linux/WSL version)
# -------------------------------------------
input_path = "/mnt/d/fitness_ai_final/data/raw/Dataset.csv"
output_path = "/mnt/d/fitness_ai_final/data/processed/final_dataset.csv"


# Ensure output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# -------------------------------------------
# 1. Load dataset
# -------------------------------------------
df = pd.read_csv(input_path)
print(f"✅ Dataset Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# -------------------------------------------
# 2. Process Body Fat % and Muscle Mass (kg)
# -------------------------------------------
def approximate_value(val):
    if pd.isna(val) or 'Unknown' in str(val):
        return np.nan
    # Extract numbers from ranges like '15-20%' or '30-35'
    nums = re.findall(r'\d+', str(val))
    if len(nums) == 2:
        return (float(nums[0]) + float(nums[1])) / 2
    elif len(nums) == 1:
        return float(nums[0])
    else:
        return np.nan

df['Body Fat %'] = df['Body Fat %'].apply(approximate_value)
df['Muscle Mass (kg)'] = df['Muscle Mass (kg)'].apply(approximate_value)

# Fill missing values with median
df['Body Fat %'].fillna(df['Body Fat %'].median(), inplace=True)
df['Muscle Mass (kg)'].fillna(df['Muscle Mass (kg)'].median(), inplace=True)

# -------------------------------------------
# 3. Process Supplements Columns
# -------------------------------------------
def parse_supplements(row):
    creatine, whey, bcaa, mv = 0, 0, 0, 0
    text = str(row.get('Dosages for Selected Supplements', ''))

    # Creatine
    m = re.search(r'(\d+\.?\d*)\s*g', text, re.IGNORECASE)
    if m:
        creatine = float(m.group(1))

    # Whey
    m_whey = re.findall(r'(\d+\.?\d*)\s*(?:g|grams|scoop)', text, re.IGNORECASE)
    if m_whey:
        # If multiple values, assume first is creatine, second is whey
        if len(m_whey) > 1:
            whey = float(m_whey[1])
        elif len(m_whey) == 1 and 'whey' in text.lower():
            whey = float(m_whey[0])

    # BCAA
    m_bcaa = re.search(r'(\d+\.?\d*)\s*g.*BCAA', text, re.IGNORECASE)
    if m_bcaa:
        bcaa = float(m_bcaa.group(1))

    # Multivitamin
    m_mv = re.search(r'(\d+\.?\d*)\s*mg.*vitamin', text, re.IGNORECASE)
    if m_mv:
        mv = float(m_mv.group(1))

    return pd.Series([creatine, whey, bcaa, mv])

df[['supplement_creatine_g', 'supplement_whey_g', 'supplement_BCAA_g', 'supplement_multivitamin_mg']] = df.apply(parse_supplements, axis=1)

# -------------------------------------------
# 4. Drop old supplement columns
# -------------------------------------------
for c in ['Supplements Taken', 'Dosages for Selected Supplements']:
    if c in df.columns:
        df.drop(columns=c, inplace=True)

# -------------------------------------------
# 5. Move supplement columns after 'Meals per day'
# -------------------------------------------
cols = df.columns.tolist()
if 'Meals per day' in cols:
    meals_idx = cols.index('Meals per day') + 1
else:
    meals_idx = len(cols)

supp_cols = ['supplement_creatine_g', 'supplement_whey_g', 'supplement_BCAA_g', 'supplement_multivitamin_mg']

for c in supp_cols:
    if c in cols:
        cols.remove(c)

for i, c in enumerate(supp_cols):
    cols.insert(meals_idx + i, c)

df = df[cols]

# -------------------------------------------
# 6. Fill missing supplement values with 0
# -------------------------------------------
df[supp_cols] = df[supp_cols].fillna(0)

# -------------------------------------------
# 7. Fill Recovery Score with median
# -------------------------------------------
if 'Recovery Score' in df.columns:
    df['Recovery Score'] = df['Recovery Score'].fillna(df['Recovery Score'].median())

# -------------------------------------------
# 8. Save processed dataset
# -------------------------------------------
df.to_csv(output_path, index=False)
print(f"💾 Processed dataset saved to: {output_path}")

print("\n✅ Dataset processed successfully! Columns ready for model training.")
print(df.head())