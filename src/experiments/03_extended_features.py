"""
TASK 3 - EXTENDED: Advanced Feature Engineering with More Features
Testing hypothesis: Will more features = better performance?

INTENTION:
  The optimized approach reduced features by 59%, assuming fewer features = better performance
  But it FAILED - the simplified approach with all features won!

  This extended approach tests the opposite: what if we add EVEN MORE features?
  Maybe very detailed temporal/frequency patterns will help?

QUESTION:
  Simplified (49 features) beat Optimized (20 features)
  Will Extended (70+ features) beat Simplified?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("TASK 3 EXTENDED: Advanced Feature Engineering (More Features)")
print("=" * 70)
print("\n📋 INTENTION & RATIONALE:")
print("   1. Simplified approach: All engineered features → R² = 0.9732 ✅ WINNER")
print("   2. Optimized approach: Selected 40% features → R² = 0.9729 ❌ SLIGHTLY WORSE")
print("   3. Extended approach: Even MORE features → R² = ??? (testing)")
print("\n🤔 HYPOTHESIS: Will additional advanced features improve accuracy?")

# ============================================
# LOAD CLEANED DATA (START FROM SCRATCH)
# ============================================
print("\n" + "=" * 70)
print("LOADING CLEANED DATA...")
print("=" * 70)

df = pd.read_csv('data/processed/air_quality_cleaned.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

print(f"✅ Loaded {len(df)} rows, {df.shape[1]} columns")

# ============================================
# STEP 1: CREATE BASELINE FEATURES (Same as Simplified)
# ============================================
print("\n" + "=" * 70)
print("STEP 1: Baseline Features (from simplified approach)...")
print("=" * 70)

# Lag features
lag_periods = [1, 3, 6, 12, 24]
for lag in lag_periods:
    df[f'AQI_lag_{lag}h'] = df['AQI'].shift(lag)

# Rolling features
windows = [3, 6, 12, 24]
for window in windows:
    df[f'AQI_rolling_mean_{window}h'] = df['AQI'].rolling(window=window).mean()
    df[f'AQI_rolling_std_{window}h'] = df['AQI'].rolling(window=window).std()

# Temporal features
df['hour'] = df['Date'].dt.hour
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month
df['quarter'] = df['Date'].dt.quarter
df['dayofweek'] = df['Date'].dt.dayofweek
df['dayofyear'] = df['Date'].dt.dayofyear
df['is_night'] = ((df['hour'] >= 20) | (df['hour'] < 6)).astype(int)
df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)

def get_season(month):
    if month in [12, 1, 2]: return 'Winter'
    elif month in [3, 4, 5]: return 'Summer'
    elif month in [6, 7, 8, 9]: return 'Monsoon'
    else: return 'Post-Monsoon'

df['season'] = df['month'].apply(get_season)

# Wind direction encoding
df['WD_sin'] = np.sin(np.radians(df['WD (degree)']))
df['WD_cos'] = np.cos(np.radians(df['WD (degree)']))

# Polynomial interactions
df['PM25_PM10_ratio'] = df['PM2.5 (ug/m3)'] / (df['PM10 (ug/m3)'] + 0.001)
df['Temp_Humidity_interaction'] = df['Temp (degree C)'] * df['RH (%)']
df['Wind_Pressure_interaction'] = df['WS (m/s)'] * df['BP (mmHg)']

print(f"✅ Created baseline features (27 engineered)")
baseline_features_count = len([col for col in df.columns if col not in ['Date', 'AQI Category', 'AQI']])

# ============================================
# STEP 2: ADDITIONAL LAG FEATURES (Extended)
# ============================================
print("\n" + "=" * 70)
print("STEP 2: EXTENDED - Additional Lag Features...")
print("=" * 70)
print("   📌 INTENTION: Maybe intermediate lags capture better patterns?")

# Additional lag periods for more granular temporal patterns
additional_lags = [2, 4, 5, 8, 10, 18, 36, 48]
for lag in additional_lags:
    df[f'AQI_lag_{lag}h'] = df['AQI'].shift(lag)
    print(f"   ✓ AQI_lag_{lag}h")

print(f"   ✅ Added {len(additional_lags)} additional lag features")

# ============================================
# STEP 3: EXTENDED ROLLING STATISTICS
# ============================================
print("\n" + "=" * 70)
print("STEP 3: EXTENDED - Advanced Rolling Statistics...")
print("=" * 70)
print("   📌 INTENTION: Min/max might capture volatility patterns")

# Add min and max rolling features
for window in windows:
    df[f'AQI_rolling_min_{window}h'] = df['AQI'].rolling(window=window).min()
    df[f'AQI_rolling_max_{window}h'] = df['AQI'].rolling(window=window).max()
    print(f"   ✓ AQI_rolling_min/max_{window}h")

# Additional window sizes
extended_windows = [2, 4, 5, 8, 10, 18, 36]
for window in extended_windows:
    df[f'AQI_rolling_mean_{window}h'] = df['AQI'].rolling(window=window).mean()
    print(f"   ✓ AQI_rolling_mean_{window}h")

print(f"   ✅ Added {len(extended_windows) * 3 + len(windows) * 2} rolling features")

# ============================================
# STEP 4: RATE OF CHANGE FEATURES (Extended)
# ============================================
print("\n" + "=" * 70)
print("STEP 4: EXTENDED - Rate of Change Features...")
print("=" * 70)
print("   📌 INTENTION: Derivative (change rate) might show trends")

# Difference features (rate of change)
for period in [1, 3, 6, 12, 24]:
    df[f'AQI_diff_{period}h'] = df['AQI'].diff(period)
    print(f"   ✓ AQI_diff_{period}h")

print(f"   ✅ Added 5 difference/rate-of-change features")

# ============================================
# STEP 5: POLYNOMIAL FEATURES (Extended)
# ============================================
print("\n" + "=" * 70)
print("STEP 5: EXTENDED - Polynomial & Ratio Features...")
print("=" * 70)
print("   📌 INTENTION: Non-linear relationships might help")

# Squared features for main pollutants
for col in ['PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'NO2 (ug/m3)', 'CO (mg/m3)']:
    df[f'{col}_squared'] = df[col] ** 2

# More ratio features
df['NO2_PM25_ratio'] = df['NO2 (ug/m3)'] / (df['PM2.5 (ug/m3)'] + 0.001)
df['CO_PM10_ratio'] = df['CO (mg/m3)'] / (df['PM10 (ug/m3)'] + 0.001)
df['Humidity_Temp_ratio'] = df['RH (%)'] / (df['Temp (degree C)'] + 0.001)

print(f"   ✓ Squared features (4)")
print(f"   ✓ Additional ratios (3)")
print(f"   ✅ Added 7 polynomial/ratio features")

# ============================================
# STEP 6: CYCLICAL FEATURES (Extended)
# ============================================
print("\n" + "=" * 70)
print("STEP 6: EXTENDED - Cyclical & Frequency Features...")
print("=" * 70)
print("   📌 INTENTION: More cyclical encoding might capture daily/seasonal patterns")

# Hour cyclical features (sin/cos for hour of day)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

# Month cyclical features
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

# Day of year cyclical
df['dayofyear_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365)
df['dayofyear_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365)

print(f"   ✓ hour_sin, hour_cos")
print(f"   ✓ month_sin, month_cos")
print(f"   ✓ dayofyear_sin, dayofyear_cos")
print(f"   ✅ Added 6 cyclical encoding features")

# ============================================
# STEP 7: STATISTICAL FEATURES (Extended)
# ============================================
print("\n" + "=" * 70)
print("STEP 7: EXTENDED - Statistical Window Features...")
print("=" * 70)
print("   📌 INTENTION: Skewness/kurtosis might indicate distribution changes")

# Skewness and kurtosis over rolling windows
for window in [6, 12, 24]:
    df[f'AQI_rolling_skew_{window}h'] = df['AQI'].rolling(window=window).skew()
    df[f'AQI_rolling_kurt_{window}h'] = df['AQI'].rolling(window=window).kurt()
    print(f"   ✓ AQI_rolling_skew/kurt_{window}h")

print(f"   ✅ Added 6 statistical features")

# ============================================
# STEP 8: INTERACTION FEATURES (Extended)
# ============================================
print("\n" + "=" * 70)
print("STEP 8: EXTENDED - Complex Interaction Features...")
print("=" * 70)
print("   📌 INTENTION: Multi-way interactions might capture complex patterns")

# Lag × Temporal interactions
df['AQI_lag_1h_is_night'] = df['AQI_lag_1h'] * df['is_night']
df['AQI_lag_1h_is_weekend'] = df['AQI_lag_1h'] * df['is_weekend']
df['AQI_rolling_mean_24h_month'] = df['AQI_rolling_mean_24h'] * df['month']

print(f"   ✓ Lag × Temporal interactions (3)")
print(f"   ✅ Added 3 complex interaction features")

# ============================================
# FINAL PROCESSING
# ============================================
print("\n" + "=" * 70)
print("STEP 9: Final Processing...")
print("=" * 70)

df_extended = df.dropna()

print(f"✅ Removed NaN values")
print(f"   Final rows: {len(df_extended)}")

# ============================================
# SAVE EXTENDED DATASET
# ============================================
print("\n" + "=" * 70)
print("STEP 10: Saving Extended Dataset...")
print("=" * 70)

feature_columns = df_extended.columns.tolist()
output_path = "data/processed/air_quality_features_extended.csv"
df_extended.to_csv(output_path, index=False)

print(f"✅ Saved to: {output_path}")

# ============================================
# FEATURE COUNT SUMMARY
# ============================================
print("\n" + "=" * 70)
print("📊 FEATURE ENGINEERING SUMMARY")
print("=" * 70)

feature_cols = [col for col in feature_columns if col not in ['Date', 'AQI Category', 'AQI']]

print(f"\n📈 FEATURE COUNT COMPARISON:")
print(f"   Simplified:   49 features (baseline approach)")
print(f"   Optimized:    20 features (59% reduction via selection)")
print(f"   Extended:     {len(feature_cols)} features ({((len(feature_cols)-49)/49*100):.1f}% MORE than simplified)")

print(f"\n🔍 WHAT WAS ADDED IN EXTENDED:")
print(f"   ✓ Additional lag features (8 new: 2h, 4h, 5h, 8h, 10h, 18h, 36h, 48h)")
print(f"   ✓ Extended rolling windows (min/max + new windows)")
print(f"   ✓ Rate of change features (5 difference features)")
print(f"   ✓ Polynomial features (4 squared + 3 additional ratios)")
print(f"   ✓ Cyclical encoding (6 sin/cos features)")
print(f"   ✓ Statistical features (6 skewness/kurtosis)")
print(f"   ✓ Complex interactions (3 multi-way)")

print(f"\n📌 HYPOTHESIS TEST:")
print(f"   Q: Will Extended with {len(feature_cols)} features beat Simplified (49 features)?")
print(f"   Expected: Possibly overfitting risk with so many features")
print(f"   Actual: To be tested in comparison script")

print("\n" + "=" * 70)
print("✨ EXTENDED FEATURE ENGINEERING COMPLETE! ✨")
print("=" * 70)
print(f"\n📁 Output: air_quality_features_extended.csv")
print(f"   {len(df_extended)} rows × {len(feature_cols)} features")
print(f"\n🎯 Next: Compare Simplified vs Optimized vs Extended!")
print("=" * 70)
