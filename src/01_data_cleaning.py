"""
TASK 1 & 2: Data Collection & Cleaning
Loads air quality data, handles missing values, removes outliers, and exports clean dataset.
"""

import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

DATA_SOURCE = "data/raw/Hyderabad-Air-Quality-Data-main/HYD Air Quality data.xlsx"
OUTPUT_PATH = "data/processed/air_quality_cleaned.csv"
OUTLIER_COLUMNS = ['PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'NO2 (ug/m3)', 'SO2 (ug/m3)', 'CO (mg/m3)']
IQR_EXTREME_MULTIPLIER = 3


def print_section(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def load_data(filepath):
    df = pd.read_excel(filepath)
    print(f"✅ Loaded {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def fill_missing_values(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].ffill().bfill()
    print("✅ Missing values filled using forward/backward fill")
    return df


def remove_invalid_rows(df):
    initial_count = len(df)
    df = df.dropna(subset=['Date', 'AQI'])
    removed = initial_count - len(df)
    print(f"✅ Removed {removed} rows with missing Date or AQI")
    return df


def remove_extreme_outliers(df):
    for col in OUTLIER_COLUMNS:
        if col not in df.columns:
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - IQR_EXTREME_MULTIPLIER * iqr
        upper = q3 + IQR_EXTREME_MULTIPLIER * iqr

        extreme_count = len(df[(df[col] < lower) | (df[col] > upper)])
        df = df[(df[col] >= lower) & (df[col] <= upper)]
        print(f"   {col}: {extreme_count} extreme outliers removed")

    return df


def ensure_numeric_aqi(df):
    if df['AQI'].dtype == 'object':
        df['AQI'] = pd.to_numeric(df['AQI'], errors='coerce')
        df = df.dropna(subset=['AQI'])
        print("✅ AQI converted to numeric")
    return df


def print_summary(df):
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Date Range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"\nAQI Statistics:\n{df['AQI'].describe()}")
    print(f"\nMissing Values: {df.isnull().sum().sum()}")


if __name__ == "__main__":
    print_section("DATA CLEANING PIPELINE")

    print_section("Step 1: Loading Data")
    df = load_data(DATA_SOURCE)

    print_section("Step 2: Filling Missing Values")
    df = fill_missing_values(df)

    print_section("Step 3: Removing Invalid Rows")
    df = remove_invalid_rows(df)

    print_section("Step 4: Removing Extreme Outliers")
    df = remove_extreme_outliers(df)

    print_section("Step 5: Ensuring Numeric AQI")
    df = ensure_numeric_aqi(df)

    print_section("Final Summary")
    print_summary(df)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n✅ Cleaned data saved to: {OUTPUT_PATH}")
    print_section("✨ DATA CLEANING COMPLETE")
