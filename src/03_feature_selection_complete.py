"""
TASK 3 - COMPLETE: Feature Selection and Importance Analysis
Full implementation with SHAP, Mutual Information, RFECV, and Boruta
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_regression, RFECV
from sklearn.model_selection import TimeSeriesSplit
import shap
import pickle

print("=" * 70)
print("TASK 3 COMPLETE: FEATURE SELECTION & IMPORTANCE ANALYSIS")
print("=" * 70)

# ============================================
# STEP 1: LOAD FEATURED DATA
# ============================================
print("\n" + "=" * 70)
print("STEP 1: Loading Featured Data...")
print("=" * 70)

df = pd.read_csv('data/processed/air_quality_featured.csv')
print(f"✅ Loaded {len(df)} rows × {df.shape[1]} columns")

# Separate features and target
X = df.drop(['Date', 'AQI Category', 'AQI'], axis=1)
y = df['AQI']

print(f"\n📊 Features: {X.shape[1]}")
print(f"   Target (AQI): {y.shape[0]} values")

# Encode categorical features if any
categorical_cols = X.select_dtypes(include=['object']).columns
if len(categorical_cols) > 0:
    print(f"\n🔄 Encoding categorical features: {list(categorical_cols)}")
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        le_dict[col] = le
    print(f"✅ Encoded {len(categorical_cols)} categorical features")

feature_names = X.columns.tolist()
X_array = X.values

# ============================================
# STEP 2: MUTUAL INFORMATION ANALYSIS
# ============================================
print("\n" + "=" * 70)
print("STEP 2: Mutual Information Feature Importance...")
print("=" * 70)

mi_scores = mutual_info_regression(X, y, random_state=42)
mi_df = pd.DataFrame({
    'Feature': feature_names,
    'MI_Score': mi_scores
}).sort_values('MI_Score', ascending=False)

print(f"✅ Calculated Mutual Information for {len(mi_df)} features")
print(f"\nTop 10 by Mutual Information:")
print(mi_df.head(10).to_string(index=False))

# ============================================
# STEP 3: RANDOM FOREST FEATURE IMPORTANCE
# ============================================
print("\n" + "=" * 70)
print("STEP 3: Random Forest Feature Importance...")
print("=" * 70)

print("Training Random Forest... (this may take a moment)")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X, y)

rf_importance = pd.DataFrame({
    'Feature': feature_names,
    'RF_Importance': rf_model.feature_importances_
}).sort_values('RF_Importance', ascending=False)

print(f"✅ Random Forest model trained")
print(f"\nTop 10 by Random Forest Importance:")
print(rf_importance.head(10).to_string(index=False))

# ============================================
# STEP 4: SHAP FEATURE IMPORTANCE
# ============================================
print("\n" + "=" * 70)
print("STEP 4: SHAP Feature Importance Analysis...")
print("=" * 70)

print("Calculating SHAP values... (this may take a moment)")
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X)

shap_importance = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_Importance': np.abs(shap_values).mean(axis=0)
}).sort_values('SHAP_Importance', ascending=False)

print(f"✅ SHAP analysis complete")
print(f"\nTop 10 by SHAP Importance:")
print(shap_importance.head(10).to_string(index=False))

# ============================================
# STEP 5: RFECV - RECURSIVE FEATURE ELIMINATION
# ============================================
print("\n" + "=" * 70)
print("STEP 5: RFECV (Recursive Feature Elimination with CV)...")
print("=" * 70)

print("Running RFECV... (this may take a while)")
tscv = TimeSeriesSplit(n_splits=3)
rfecv = RFECV(
    estimator=RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1),
    step=1,
    cv=tscv,
    scoring='r2',
    n_jobs=-1
)
rfecv.fit(X, y)

rfecv_features = pd.DataFrame({
    'Feature': feature_names,
    'RFECV_Rank': rfecv.ranking_,
    'RFECV_Selected': rfecv.support_
}).sort_values('RFECV_Rank')

selected_features_rfecv = rfecv_features[rfecv_features['RFECV_Selected']]['Feature'].tolist()

print(f"✅ RFECV analysis complete")
print(f"   Optimal features selected: {rfecv.n_features_}")
print(f"   CV Score: {rfecv.cv_results_['mean_test_score'][-1]:.4f}")
print(f"\nSelected features ({len(selected_features_rfecv)}):")
for i, feat in enumerate(selected_features_rfecv, 1):
    print(f"   {i}. {feat}")

# ============================================
# STEP 6: BORUTA ALGORITHM
# ============================================
print("\n" + "=" * 70)
print("STEP 6: Boruta Feature Selection...")
print("=" * 70)

try:
    from boruta import BorutaPy

    print("Running Boruta... (this may take a while)")
    boruta_selector = BorutaPy(
        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        n_estimators='auto',
        random_state=42,
        verbose=0,
        max_iter=100
    )
    boruta_selector.fit(X_array, y.values)

    boruta_features = pd.DataFrame({
        'Feature': feature_names,
        'Boruta_Rank': boruta_selector.ranking_,
        'Boruta_Selected': boruta_selector.support_
    }).sort_values('Boruta_Rank')

    selected_features_boruta = boruta_features[boruta_features['Boruta_Selected']]['Feature'].tolist()

    print(f"✅ Boruta analysis complete")
    print(f"   Features selected: {len(selected_features_boruta)}")
    print(f"\nSelected features ({len(selected_features_boruta)}):")
    for i, feat in enumerate(selected_features_boruta, 1):
        print(f"   {i}. {feat}")

    boruta_available = True

except ImportError:
    print("⚠️  Boruta not installed. Install with: pip install boruta-py")
    boruta_available = False
    selected_features_boruta = []

# ============================================
# STEP 7: FEATURE RANKING CONSENSUS
# ============================================
print("\n" + "=" * 70)
print("STEP 7: Feature Importance Consensus Ranking...")
print("=" * 70)

# Normalize all importance scores to 0-100 scale
def normalize_scores(scores):
    return (scores - scores.min()) / (scores.max() - scores.min()) * 100

mi_norm = normalize_scores(mi_df['MI_Score'].values)
rf_norm = normalize_scores(rf_importance['RF_Importance'].values)
shap_norm = normalize_scores(shap_importance['SHAP_Importance'].values)

# Create consensus ranking
consensus_df = pd.DataFrame({
    'Feature': feature_names,
    'MI_Norm': mi_df.set_index('Feature').loc[feature_names, 'MI_Score'].values,
    'RF_Norm': rf_importance.set_index('Feature').loc[feature_names, 'RF_Importance'].values,
    'SHAP_Norm': shap_importance.set_index('Feature').loc[feature_names, 'SHAP_Importance'].values,
})

consensus_df['MI_Norm'] = normalize_scores(consensus_df['MI_Norm'].values)
consensus_df['RF_Norm'] = normalize_scores(consensus_df['RF_Norm'].values)
consensus_df['SHAP_Norm'] = normalize_scores(consensus_df['SHAP_Norm'].values)

consensus_df['Consensus_Score'] = consensus_df[['MI_Norm', 'RF_Norm', 'SHAP_Norm']].mean(axis=1)
consensus_df = consensus_df.sort_values('Consensus_Score', ascending=False)

print(f"✅ Consensus ranking created (average of MI, RF, SHAP)")
print(f"\nTop 20 Features by Consensus Score:")
print(consensus_df[['Feature', 'Consensus_Score']].head(20).to_string(index=False))

# ============================================
# STEP 8: SELECT OPTIMAL FEATURE SET
# ============================================
print("\n" + "=" * 70)
print("STEP 8: Selecting Optimal Feature Set...")
print("=" * 70)

# Select top features (e.g., top 30 or 70% of features)
n_features_optimal = max(20, int(len(feature_names) * 0.4))  # At least 20, at most 40% of features
selected_features_optimal = consensus_df['Feature'].head(n_features_optimal).tolist()

print(f"✅ Selected {n_features_optimal} optimal features (top 40% by consensus score)")
print(f"\nOptimal Features:")
for i, feat in enumerate(selected_features_optimal, 1):
    score = consensus_df[consensus_df['Feature'] == feat]['Consensus_Score'].values[0]
    print(f"   {i:2d}. {feat:30s} (Score: {score:.2f})")

# ============================================
# STEP 9: CREATE OPTIMIZED DATASETS
# ============================================
print("\n" + "=" * 70)
print("STEP 9: Creating Optimized Datasets...")
print("=" * 70)

# Dataset with optimal features only
X_optimized = df[selected_features_optimal + ['AQI']].copy()
X_optimized.to_csv('data/processed/air_quality_features_optimized.csv', index=False)

# Full featured dataset (for comparison)
X_full = df.copy()
X_full.to_csv('data/processed/air_quality_features_full.csv', index=False)

print(f"✅ Optimized dataset: air_quality_features_optimized.csv")
print(f"   - Rows: {len(X_optimized)}")
print(f"   - Features: {len(selected_features_optimal)}")
print(f"\n✅ Full dataset: air_quality_features_full.csv")
print(f"   - Rows: {len(X_full)}")
print(f"   - Features: {X_full.shape[1]}")

# ============================================
# STEP 10: SAVE FEATURE IMPORTANCE REPORTS
# ============================================
print("\n" + "=" * 70)
print("STEP 10: Saving Feature Importance Reports...")
print("=" * 70)

# Save all importance rankings
consensus_df.to_csv('results/feature_importance_consensus.csv', index=False)
mi_df.to_csv('results/feature_importance_mutual_information.csv', index=False)
rf_importance.to_csv('results/feature_importance_random_forest.csv', index=False)
shap_importance.to_csv('results/feature_importance_shap.csv', index=False)
rfecv_features.to_csv('results/feature_selection_rfecv.csv', index=False)

if boruta_available:
    boruta_features.to_csv('results/feature_selection_boruta.csv', index=False)

print(f"✅ Saved feature importance reports:")
print(f"   - feature_importance_consensus.csv")
print(f"   - feature_importance_mutual_information.csv")
print(f"   - feature_importance_random_forest.csv")
print(f"   - feature_importance_shap.csv")
print(f"   - feature_selection_rfecv.csv")
if boruta_available:
    print(f"   - feature_selection_boruta.csv")

# ============================================
# STEP 11: CREATE VISUALIZATIONS
# ============================================
print("\n" + "=" * 70)
print("STEP 11: Creating Visualizations...")
print("=" * 70)

# Plot 1: Consensus Feature Importance
plt.figure(figsize=(12, 10))
top_features = consensus_df.head(25)
plt.barh(range(len(top_features)), top_features['Consensus_Score'].values)
plt.yticks(range(len(top_features)), top_features['Feature'].values)
plt.xlabel('Consensus Importance Score', fontsize=12)
plt.title('Top 25 Features - Consensus Ranking\n(Average of MI, RF, SHAP)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/plot_01_consensus_importance.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: plot_01_consensus_importance.png")
plt.close()

# Plot 2: Method Comparison (Top 15 features)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
top_15 = consensus_df.head(15)

axes[0, 0].barh(range(len(top_15)), normalize_scores(mi_df.set_index('Feature').loc[top_15['Feature'], 'MI_Score'].values))
axes[0, 0].set_yticks(range(len(top_15)))
axes[0, 0].set_yticklabels(top_15['Feature'].values)
axes[0, 0].set_xlabel('Normalized Score')
axes[0, 0].set_title('Mutual Information', fontweight='bold')

axes[0, 1].barh(range(len(top_15)), normalize_scores(rf_importance.set_index('Feature').loc[top_15['Feature'], 'RF_Importance'].values))
axes[0, 1].set_yticks(range(len(top_15)))
axes[0, 1].set_yticklabels(top_15['Feature'].values)
axes[0, 1].set_xlabel('Normalized Score')
axes[0, 1].set_title('Random Forest', fontweight='bold')

axes[1, 0].barh(range(len(top_15)), normalize_scores(shap_importance.set_index('Feature').loc[top_15['Feature'], 'SHAP_Importance'].values))
axes[1, 0].set_yticks(range(len(top_15)))
axes[1, 0].set_yticklabels(top_15['Feature'].values)
axes[1, 0].set_xlabel('Normalized Score')
axes[1, 0].set_title('SHAP', fontweight='bold')

axes[1, 1].barh(range(len(top_15)), top_15['Consensus_Score'].values)
axes[1, 1].set_yticks(range(len(top_15)))
axes[1, 1].set_yticklabels(top_15['Feature'].values)
axes[1, 1].set_xlabel('Normalized Score')
axes[1, 1].set_title('Consensus (Average)', fontweight='bold')

plt.suptitle('Feature Importance Comparison - Top 15 Features', fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('figures/plot_02_method_comparison.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: plot_02_method_comparison.png")
plt.close()

# Plot 3: Feature Count Comparison
fig, ax = plt.subplots(figsize=(10, 6))
methods = ['Original\nAll Features', 'RFECV', 'Boruta', 'Top 40%\n(Consensus)']
counts = [len(feature_names), len(selected_features_rfecv), len(selected_features_boruta), n_features_optimal]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#2ECC71']

bars = ax.bar(methods, counts, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax.set_ylabel('Number of Features', fontsize=12)
ax.set_title('Feature Count by Selection Method', fontsize=14, fontweight='bold')
ax.set_ylim(0, max(counts) * 1.2)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/plot_03_feature_count_comparison.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: plot_03_feature_count_comparison.png")
plt.close()

# ============================================
# STEP 12: SUMMARY REPORT
# ============================================
print("\n" + "=" * 70)
print("STEP 12: SUMMARY REPORT")
print("=" * 70)

summary = f"""
{'=' * 70}
FEATURE SELECTION ANALYSIS - SUMMARY REPORT
{'=' * 70}

📊 DATASET INFORMATION:
   - Total Samples: {len(df)}
   - Original Features: {len(feature_names)}
   - Target Variable: AQI

🔍 FEATURE SELECTION METHODS:

1. MUTUAL INFORMATION (MI)
   - Measures statistical dependence between features and target
   - Top 5 features: {', '.join(mi_df['Feature'].head(5).tolist())}

2. RANDOM FOREST IMPORTANCE
   - Tree-based feature importance (MDI)
   - Top 5 features: {', '.join(rf_importance['Feature'].head(5).tolist())}

3. SHAP VALUES
   - Explains feature contributions to predictions
   - Top 5 features: {', '.join(shap_importance['Feature'].head(5).tolist())}

4. RFECV (Recursive Feature Elimination with CV)
   - Iteratively removes features based on importance
   - Features selected: {len(selected_features_rfecv)}
   - CV Score: {rfecv.cv_results_['mean_test_score'][-1]:.4f}

5. BORUTA ALGORITHM
   - Statistical test for feature relevance
   - Features selected: {len(selected_features_boruta)}

📈 CONSENSUS RANKING:
   - Average importance from MI, RF, and SHAP
   - Top 5 features: {', '.join(consensus_df['Feature'].head(5).tolist())}

✅ OPTIMAL FEATURE SET:
   - Selection Method: Top 40% by Consensus Score
   - Features Selected: {n_features_optimal} out of {len(feature_names)}
   - Reduction: {(1 - n_features_optimal/len(feature_names)) * 100:.1f}%

📁 OUTPUT FILES:
   - air_quality_features_optimized.csv (optimized dataset)
   - air_quality_features_full.csv (complete dataset)
   - feature_importance_consensus.csv
   - feature_importance_mutual_information.csv
   - feature_importance_random_forest.csv
   - feature_importance_shap.csv
   - feature_selection_rfecv.csv
   - feature_selection_boruta.csv
   - plot_01_consensus_importance.png
   - plot_02_method_comparison.png
   - plot_03_feature_count_comparison.png

{'=' * 70}
"""

print(summary)

# Save summary to file
with open('results/FEATURE_SELECTION_SUMMARY.txt', 'w') as f:
    f.write(summary)

print("\n✅ Summary saved to: FEATURE_SELECTION_SUMMARY.txt")

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "=" * 70)
print("✨ FEATURE SELECTION COMPLETE! ✨")
print("=" * 70)
print(f"\n🎯 KEY FINDINGS:")
print(f"   ✓ Created features: {len(feature_names)}")
print(f"   ✓ Methods used: MI, RF, SHAP, RFECV, Boruta")
print(f"   ✓ Optimal set: {n_features_optimal} features ({(n_features_optimal/len(feature_names)*100):.1f}% of original)")
print(f"   ✓ Dimensionality reduction: {(1 - n_features_optimal/len(feature_names)) * 100:.1f}%")
print(f"\n📊 Next step: Compare model performance using both datasets!")
print("=" * 70)
