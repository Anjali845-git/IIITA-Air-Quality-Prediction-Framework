"""
TASK 3: Feature Engineering
Create new features that help ML models predict AQI better
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("LOADING CLEANED DATA...")
print("=" * 60)

df = pd.read_csv('data/processed/air_quality_cleaned.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

print(f"✅ Loaded {len(df)} rows")
print(f"Columns: {df.shape[1]}")

# ============================================
# FEATURE ENGINEERING STEP 1: LAG FEATURES
# ============================================
print("\n" + "=" * 60)
print("STEP 1: Creating LAG Features (Past Values)...")
print("=" * 60)

# The data is daily: the 'h' suffix is historical naming and means rows (days), not hours.
# Cleaning removes some days, so a lag can occasionally span a calendar gap.
lag_periods = [1, 3, 6, 12, 24]

for lag in lag_periods:
    df[f'AQI_lag_{lag}h'] = df['AQI'].shift(lag)
    print(f"✅ Created AQI_lag_{lag}h (AQI {lag} rows/days earlier)")

# ============================================
# FEATURE ENGINEERING STEP 2: ROLLING FEATURES
# ============================================
print("\n" + "=" * 60)
print("STEP 2: Creating ROLLING Features (Moving Averages)...")
print("=" * 60)

# Rolling mean and std for AQI.
# NOTE: each window includes the current day's AQI (the target). This suits same-day
# estimation only; src/07_validity_checks.py measures the effect of removing it.
windows = [3, 6, 12, 24]

for window in windows:
    df[f'AQI_rolling_mean_{window}h'] = df['AQI'].rolling(window=window).mean()
    df[f'AQI_rolling_std_{window}h'] = df['AQI'].rolling(window=window).std()
    print(f"✅ Created rolling mean & std for {window}h window")

# ============================================
# FEATURE ENGINEERING STEP 3: TEMPORAL FEATURES
# ============================================
print("\n" + "=" * 60)
print("STEP 3: Creating TEMPORAL Features (Time-based)...")
print("=" * 60)

# Extract time components
df['hour'] = df['Date'].dt.hour
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month
df['quarter'] = df['Date'].dt.quarter
df['dayofweek'] = df['Date'].dt.dayofweek
df['dayofyear'] = df['Date'].dt.dayofyear

# With daily data hour is always 0, so hour and is_night are constant and carry no signal
df['is_night'] = ((df['hour'] >= 20) | (df['hour'] < 6)).astype(int)

# Create is_weekend
df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)

# Create season
def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Summer'
    elif month in [6, 7, 8, 9]:
        return 'Monsoon'
    else:
        return 'Post-Monsoon'

df['season'] = df['month'].apply(get_season)

print("✅ Created temporal features:")
print("   - hour, day, month, quarter")
print("   - day of week, day of year")
print("   - is_night, is_weekend")
print("   - season")

# ============================================
# FEATURE ENGINEERING STEP 4: WIND DIRECTION ENCODING
# ============================================
print("\n" + "=" * 60)
print("STEP 4: Encoding WIND DIRECTION...")
print("=" * 60)

# Convert wind direction from degrees to sin/cos (circular encoding)
df['WD_sin'] = np.sin(np.radians(df['WD (degree)']))
df['WD_cos'] = np.cos(np.radians(df['WD (degree)']))

print("✅ Wind direction encoded to sin/cos components")

# ============================================
# FEATURE ENGINEERING STEP 5: POLYNOMIAL FEATURES
# ============================================
print("\n" + "=" * 60)
print("STEP 5: Creating POLYNOMIAL Features...")
print("=" * 60)

# Create interaction features for key variables
df['PM25_PM10_ratio'] = df['PM2.5 (ug/m3)'] / (df['PM10 (ug/m3)'] + 0.001)
df['Temp_Humidity_interaction'] = df['Temp (degree C)'] * df['RH (%)']
df['Wind_Pressure_interaction'] = df['WS (m/s)'] * df['BP (mmHg)']

print("✅ Created interaction features:")
print("   - PM2.5/PM10 ratio")
print("   - Temperature × Humidity")
print("   - Wind Speed × Pressure")

# ============================================
# FINAL PROCESSING
# ============================================
print("\n" + "=" * 60)
print("FINAL PROCESSING...")
print("=" * 60)

# Drop rows with NaN created by lag/rolling features
df_final = df.dropna()

print(f"✅ Removed rows with NaN values from lag/rolling features")
print(f"   Final dataset: {len(df_final)} rows")

# ============================================
# SAVE FEATURED DATA
# ============================================
print("\n" + "=" * 60)
print("SAVING FEATURED DATA...")
print("=" * 60)

# Select columns for final dataset
feature_columns = df_final.columns.tolist()

output_path = "data/processed/air_quality_featured.csv"
df_final.to_csv(output_path, index=False)

print(f"✅ Saved to: {output_path}")
print(f"\n📊 FEATURE SUMMARY:")
print(f"   Total features created: {len(feature_columns)}")
print(f"   Original columns: 25")
print(f"   New features added: {len(feature_columns) - 25}")

print(f"\n✨ NEW FEATURES:")
new_features = [col for col in feature_columns if col not in
                ['Date', 'PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'NO (ug/m3)',
                 'NO2 (ug/m3)', 'NOx (ppb)', 'NH3 (ug/m3)', 'SO2 (ug/m3)',
                 'CO (mg/m3)', 'Ozone (ug/m3)', 'Benzene (ug/m3)',
                 'Toluene (ug/m3)', 'Temp (degree C)', 'RH (%)', 'WS (m/s)',
                 'WD (degree)', 'SR (W/mt2)', 'BP (mmHg)', 'VWS (m/s)',
                 'AT (degree C)', 'RF (mm)', 'Xylene (ug/m3)', 'TOT-RF (mm)',
                 'AQI', 'AQI Category']]

for i, feature in enumerate(sorted(new_features), 1):
    print(f"   {i}. {feature}")

print("\n" + "=" * 60)
print("✨ FEATURE ENGINEERING COMPLETE! ✨")
print("=" * 60)
print(f"\nYour data is now ready for Machine Learning!")
