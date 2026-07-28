"""
TASK 1 + 2: Data Collection & Cleaning
Simple script to clean the air quality data
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("LOADING DATA...")
print("=" * 60)

# Load the data
df = pd.read_excel("Hyderabad-Air-Quality-Data-main/HYD Air Quality data.xlsx")
print(f"\n✅ Loaded {df.shape[0]} rows and {df.shape[1]} columns")

# Display basic info
print("\n📊 DATA OVERVIEW:")
print(df.head())


print("\n❌ MISSING VALUES BEFORE CLEANING:")
missing = df.isnull().sum()
print(missing[missing > 0])

# ============================================
# CLEANING STEP 1: Fill missing values
# ============================================
print("\n" + "=" * 60)
print("STEP 1: Fixing Missing Values...")
print("=" * 60)

# For weather and pollution columns, use forward fill then backward fill
numeric_cols = df.select_dtypes(include=[np.number]).columns

for col in numeric_cols:
    df[col] = df[col].fillna(method='ffill').fillna(method='bfill')

print("✅ Missing values filled using forward/backward fill")

# ============================================
# CLEANING STEP 2: Remove rows with completely invalid data
# ============================================
print("\n" + "=" * 60)
print("STEP 2: Removing Invalid Rows...")
print("=" * 60)

initial_rows = len(df)
df = df.dropna(subset=['Date', 'AQI'])
final_rows = len(df)

print(f"✅ Removed {initial_rows - final_rows} rows with missing Date or AQI")
print(f"   Remaining rows: {final_rows}")

# ============================================
# CLEANING STEP 3: Remove outliers using IQR method
# ============================================
print("\n" + "=" * 60)
print("STEP 3: Detecting Outliers...")
print("=" * 60)

outlier_columns = ['PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'NO2 (ug/m3)', 'SO2 (ug/m3)', 'CO (mg/m3)']

for col in outlier_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    print(f"   {col}: {len(outliers)} outliers detected")

    # Remove extreme outliers (beyond 3*IQR)
    extreme = df[(df[col] < Q1 - 3*IQR) | (df[col] > Q3 + 3*IQR)]
    df = df[~df.index.isin(extreme.index)]

print(f"✅ Extreme outliers removed. Rows remaining: {len(df)}")

# ============================================
# CLEANING STEP 4: Convert AQI to numeric
# ============================================
print("\n" + "=" * 60)
print("STEP 4: Converting AQI to Numeric...")
print("=" * 60)

# If AQI is object type, try to convert
if df['AQI'].dtype == 'object':
    df['AQI'] = pd.to_numeric(df['AQI'], errors='coerce')
    df = df.dropna(subset=['AQI'])
    print("✅ AQI converted to numeric")

# ============================================
# FINAL CHECKS
# ============================================
print("\n" + "=" * 60)
print("FINAL DATA SUMMARY:")
print("=" * 60)

print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nDate Range: {df['Date'].min()} to {df['Date'].max()}")
print(f"\nAQI Statistics:")
print(df['AQI'].describe())

print(f"\n✅ NO MORE MISSING VALUES:")
print(df.isnull().sum().sum())

# ============================================
# SAVE CLEANED DATA
# ============================================
print("\n" + "=" * 60)
print("SAVING CLEANED DATA...")
print("=" * 60)

output_path = "air_quality_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"✅ Saved to: {output_path}")

print("\n" + "=" * 60)
print("✨ DATA CLEANING COMPLETE! ✨")
print("=" * 60)
print(f"\nYou now have a clean dataset with {len(df)} records ready for ML!")
