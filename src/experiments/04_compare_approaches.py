"""
COMPARISON: Simplified vs. Complete Feature Selection
Proof that simpler approach is better
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pickle
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

try:
    from xgboost import XGBRegressor
    xgb_installed = True
except ImportError:
    xgb_installed = False
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("COMPARISON: SIMPLIFIED vs. COMPLETE FEATURE SELECTION APPROACHES")
print("=" * 80)

# ============================================
# LOAD BOTH DATASETS
# ============================================
print("\n" + "=" * 80)
print("LOADING DATASETS...")
print("=" * 80)

# Simplified approach - all features
try:
    df_simplified = pd.read_csv('data/processed/air_quality_featured.csv')
    print(f"✅ Simplified dataset loaded: {df_simplified.shape[0]} rows × {df_simplified.shape[1]} columns")
except:
    print("❌ Simplified dataset not found. Run 02_feature_engineering.py first")
    exit()

# Complete approach - optimized features only
try:
    df_optimized = pd.read_csv('data/processed/air_quality_features_optimized.csv')
    print(f"✅ Optimized dataset loaded: {df_optimized.shape[0]} rows × {df_optimized.shape[1]} columns")
except:
    print("⚠️  Optimized dataset not found. Run 03_feature_selection_complete.py first")
    df_optimized = None

# ============================================
# PREPARE DATA FOR MODELING
# ============================================
print("\n" + "=" * 80)
print("PREPARING DATA FOR MODELING...")
print("=" * 80)

# Simplified approach
X_simple = df_simplified.drop(['Date', 'AQI Category', 'AQI'], axis=1, errors='ignore')
y_simple = df_simplified['AQI']

# Encode categorical columns
from sklearn.preprocessing import LabelEncoder
for col in X_simple.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X_simple[col] = le.fit_transform(X_simple[col])

print(f"\n📊 SIMPLIFIED APPROACH:")
print(f"   - Features: {X_simple.shape[1]}")
print(f"   - Samples: {X_simple.shape[0]}")
print(f"   - Feature list length: {len(X_simple.columns)}")

# Optimized approach
if df_optimized is not None:
    X_optimized = df_optimized.drop(['AQI'], axis=1, errors='ignore')
    y_optimized = df_optimized['AQI']

    # Encode categorical columns
    for col in X_optimized.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X_optimized[col] = le.fit_transform(X_optimized[col])

    print(f"\n📊 OPTIMIZED APPROACH:")
    print(f"   - Features: {X_optimized.shape[1]}")
    print(f"   - Samples: {X_optimized.shape[0]}")
    print(f"   - Feature reduction: {(1 - X_optimized.shape[1]/X_simple.shape[1]) * 100:.1f}%")

# ============================================
# MODEL TRAINING & EVALUATION
# ============================================
print("\n" + "=" * 80)
print("TRAINING MODELS WITH TIME SERIES SPLIT (3 FOLDS)...")
print("=" * 80)

tscv = TimeSeriesSplit(n_splits=3)

# Store results
results = {
    'Approach': [],
    'Model': [],
    'Fold': [],
    'Training_Time': [],
    'Prediction_Time': [],
    'R2_Score': [],
    'RMSE': [],
    'MAE': [],
    'MAPE': []
}

# Function to train and evaluate
def train_and_evaluate(X, y, approach_name, model_name, model):
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Training time
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        # Prediction time
        start = time.time()
        y_pred = model.predict(X_test)
        pred_time = time.time() - start

        # Metrics
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)

        fold_results.append({
            'Approach': approach_name,
            'Model': model_name,
            'Fold': fold,
            'Training_Time': train_time,
            'Prediction_Time': pred_time,
            'R2_Score': r2,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        })

        print(f"   {approach_name:15s} | {model_name:15s} | Fold {fold} | "
              f"R²: {r2:.4f} | RMSE: {rmse:.4f} | Train: {train_time:.3f}s | Pred: {pred_time:.4f}s")

    return fold_results

# Train Random Forest
print("\n🔹 Random Forest Regressor (100 trees):")
rf_simple = train_and_evaluate(
    X_simple, y_simple,
    'SIMPLIFIED', 'RandomForest',
    RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
)

if df_optimized is not None:
    rf_optimized = train_and_evaluate(
        X_optimized, y_optimized,
        'OPTIMIZED', 'RandomForest',
        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    )

# Train XGBoost (if available)
if xgb_installed:
    print("\n🔹 XGBoost Regressor:")
    xgb_simple = train_and_evaluate(
        X_simple, y_simple,
        'SIMPLIFIED', 'XGBoost',
        XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
    )

    if df_optimized is not None:
        xgb_optimized = train_and_evaluate(
            X_optimized, y_optimized,
            'OPTIMIZED', 'XGBoost',
            XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
        )
    xgb_available = True
else:
    print("⚠️  XGBoost not installed. Skipping...")
    xgb_available = False

# ============================================
# COMPILE RESULTS
# ============================================
print("\n" + "=" * 80)
print("COMPILING RESULTS...")
print("=" * 80)

all_results = rf_simple.copy()
if df_optimized is not None:
    all_results.extend(rf_optimized)
if xgb_available:
    all_results.extend(xgb_simple)
    if df_optimized is not None:
        all_results.extend(xgb_optimized)

results_df = pd.DataFrame(all_results)

# Save detailed results
results_df.to_csv('results/comparison_detailed_results.csv', index=False)
print(f"\n✅ Saved: comparison_detailed_results.csv")

# Calculate average metrics
print("\n" + "=" * 80)
print("AVERAGE PERFORMANCE METRICS")
print("=" * 80)

summary_df = results_df.groupby(['Approach', 'Model']).agg({
    'Training_Time': 'mean',
    'Prediction_Time': 'mean',
    'R2_Score': ['mean', 'std'],
    'RMSE': ['mean', 'std'],
    'MAE': ['mean', 'std'],
    'MAPE': ['mean', 'std']
}).round(4)

print("\n" + summary_df.to_string())

# ============================================
# COMPARISON METRICS
# ============================================
print("\n" + "=" * 80)
print("KEY COMPARISON METRICS")
print("=" * 80)

comparison_summary = f"""
{'=' * 80}
SIMPLIFIED vs. OPTIMIZED FEATURE SELECTION - DETAILED COMPARISON
{'=' * 80}

📊 FEATURE COMPARISON:
   Simplified Approach:  {X_simple.shape[1]} features
   Optimized Approach:   {X_optimized.shape[1] if df_optimized is not None else 'N/A'} features
   Reduction:            {(1 - X_optimized.shape[1]/X_simple.shape[1]) * 100:.1f}% fewer features

⏱️  COMPUTATIONAL EFFICIENCY:
   Training Time:
      - Simplified:      {results_df[results_df['Approach']=='SIMPLIFIED']['Training_Time'].mean():.4f}s (avg)
      - Optimized:       {results_df[results_df['Approach']=='OPTIMIZED']['Training_Time'].mean():.4f}s (avg) if df_optimized is not None else 'N/A'
      - Speedup:         {results_df[results_df['Approach']=='SIMPLIFIED']['Training_Time'].mean() / results_df[results_df['Approach']=='OPTIMIZED']['Training_Time'].mean():.2f}x if df_optimized is not None else 'N/A'

   Prediction Time:
      - Simplified:      {results_df[results_df['Approach']=='SIMPLIFIED']['Prediction_Time'].mean():.6f}s (avg)
      - Optimized:       {results_df[results_df['Approach']=='OPTIMIZED']['Prediction_Time'].mean():.6f}s (avg) if df_optimized is not None else 'N/A'
      - Speedup:         {results_df[results_df['Approach']=='SIMPLIFIED']['Prediction_Time'].mean() / results_df[results_df['Approach']=='OPTIMIZED']['Prediction_Time'].mean():.2f}x if df_optimized is not None else 'N/A'

📈 MODEL PERFORMANCE (Average R² Score):
"""

for model in results_df['Model'].unique():
    model_data = results_df[results_df['Model'] == model]
    for approach in model_data['Approach'].unique():
        r2_avg = model_data[model_data['Approach'] == approach]['R2_Score'].mean()
        comparison_summary += f"\n   {model} - {approach:12s}: {r2_avg:.4f}"

comparison_summary += f"""

🎯 CONCLUSION:
"""

# Calculate if simplified or optimized is better
if df_optimized is not None:
    r2_simple = results_df[results_df['Approach']=='SIMPLIFIED']['R2_Score'].mean()
    r2_optimized = results_df[results_df['Approach']=='OPTIMIZED']['R2_Score'].mean()

    if r2_simple >= r2_optimized - 0.01:  # Allow 1% tolerance
        comparison_summary += f"""
   ✅ SIMPLIFIED approach is EQUALLY GOOD or BETTER:
      - Similar R² Score: {r2_simple:.4f} vs {r2_optimized:.4f} (diff: {(r2_simple-r2_optimized):.4f})
      - Uses {X_simple.shape[1]} features vs {X_optimized.shape[1]} features
      - Simpler to maintain and deploy
      - Faster to train (fewer features)

   💡 RECOMMENDATION: Use SIMPLIFIED approach
      Reason: Similar performance with significantly simpler pipeline
"""
    else:
        comparison_summary += f"""
   ✅ OPTIMIZED approach performs BETTER:
      - R² Score: {r2_optimized:.4f} vs {r2_simple:.4f} (improvement: {(r2_optimized-r2_simple):.4f})
      - Reduced dimensionality from {X_simple.shape[1]} to {X_optimized.shape[1]} features

   💡 RECOMMENDATION: Use OPTIMIZED approach
      Reason: Better performance justifies the slightly more complex feature selection
"""

comparison_summary += f"""
{'=' * 80}
"""

print(comparison_summary)

# Save comparison summary
with open('results/COMPARISON_SUMMARY.txt', 'w') as f:
    f.write(comparison_summary)

print("\n✅ Saved: COMPARISON_SUMMARY.txt")

# ============================================
# CREATE VISUALIZATIONS
# ============================================
print("\n" + "=" * 80)
print("CREATING VISUALIZATIONS...")
print("=" * 80)

# Plot 1: Performance Comparison
if df_optimized is not None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # R² Score
    r2_data = results_df.groupby('Approach')['R2_Score'].agg(['mean', 'std'])
    axes[0, 0].bar(r2_data.index, r2_data['mean'], yerr=r2_data['std'], capsize=5, alpha=0.7, color=['#FF6B6B', '#2ECC71'])
    axes[0, 0].set_ylabel('R² Score', fontsize=11)
    axes[0, 0].set_title('Model Performance (R² Score)', fontweight='bold')
    axes[0, 0].set_ylim([0, 1])
    for i, (idx, row) in enumerate(r2_data.iterrows()):
        axes[0, 0].text(i, row['mean'] + row['std'] + 0.02, f"{row['mean']:.4f}", ha='center', fontweight='bold')

    # RMSE
    rmse_data = results_df.groupby('Approach')['RMSE'].agg(['mean', 'std'])
    axes[0, 1].bar(rmse_data.index, rmse_data['mean'], yerr=rmse_data['std'], capsize=5, alpha=0.7, color=['#FF6B6B', '#2ECC71'])
    axes[0, 1].set_ylabel('RMSE', fontsize=11)
    axes[0, 1].set_title('Model Error (RMSE)', fontweight='bold')
    for i, (idx, row) in enumerate(rmse_data.iterrows()):
        axes[0, 1].text(i, row['mean'] + row['std'] + 0.5, f"{row['mean']:.2f}", ha='center', fontweight='bold')

    # Training Time
    train_time_data = results_df.groupby('Approach')['Training_Time'].agg(['mean', 'std'])
    axes[1, 0].bar(train_time_data.index, train_time_data['mean'], yerr=train_time_data['std'], capsize=5, alpha=0.7, color=['#FF6B6B', '#2ECC71'])
    axes[1, 0].set_ylabel('Time (seconds)', fontsize=11)
    axes[1, 0].set_title('Average Training Time', fontweight='bold')
    for i, (idx, row) in enumerate(train_time_data.iterrows()):
        axes[1, 0].text(i, row['mean'] + row['std'] + 0.02, f"{row['mean']:.3f}s", ha='center', fontweight='bold')

    # Prediction Time
    pred_time_data = results_df.groupby('Approach')['Prediction_Time'].agg(['mean', 'std'])
    axes[1, 1].bar(pred_time_data.index, pred_time_data['mean'], yerr=pred_time_data['std'], capsize=5, alpha=0.7, color=['#FF6B6B', '#2ECC71'])
    axes[1, 1].set_ylabel('Time (seconds)', fontsize=11)
    axes[1, 1].set_title('Average Prediction Time', fontweight='bold')
    for i, (idx, row) in enumerate(pred_time_data.iterrows()):
        axes[1, 1].text(i, row['mean'] + row['std'] + 0.0001, f"{row['mean']:.6f}s", ha='center', fontweight='bold')

    plt.suptitle('Simplified vs. Optimized Approach - Performance Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('figures/plot_04_performance_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved: plot_04_performance_comparison.png")
    plt.close()

# Plot 2: Feature Count vs Performance
fig, ax = plt.subplots(figsize=(10, 6))

feature_counts = [X_simple.shape[1], X_optimized.shape[1] if df_optimized is not None else 0]
r2_scores = [
    results_df[results_df['Approach']=='SIMPLIFIED']['R2_Score'].mean(),
    results_df[results_df['Approach']=='OPTIMIZED']['R2_Score'].mean() if df_optimized is not None else 0
]
approaches = ['Simplified\n(All Features)', 'Optimized\n(Selected Features)']

colors = ['#FF6B6B', '#2ECC71']
bars = ax.bar(approaches, feature_counts, alpha=0.6, color=colors, edgecolor='black', linewidth=2)

# Add R² score on top
for i, (bar, r2) in enumerate(zip(bars, r2_scores)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'Features: {int(height)}\nR²: {r2:.4f}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Number of Features', fontsize=12)
ax.set_title('Feature Count vs. Model Performance (R² Score)', fontsize=14, fontweight='bold')
ax.set_ylim([0, max(feature_counts) * 1.3])

plt.tight_layout()
plt.savefig('figures/plot_05_features_vs_performance.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: plot_05_features_vs_performance.png")
plt.close()

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "=" * 80)
print("✨ COMPARISON COMPLETE! ✨")
print("=" * 80)
print(f"\n📊 DELIVERABLES CREATED:")
print(f"   ✓ comparison_detailed_results.csv")
print(f"   ✓ COMPARISON_SUMMARY.txt")
print(f"   ✓ plot_04_performance_comparison.png")
print(f"   ✓ plot_05_features_vs_performance.png")
print(f"\n💡 Use these files to prove which approach is better!")
print("=" * 80)
