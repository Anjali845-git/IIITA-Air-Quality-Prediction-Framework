"""
TASK 5: Hybrid Transformer-CatBoost Model (Complete)
Combines deep learning (Transformer) with gradient boosting (CatBoost)
Includes: Training, SHAP Explainability, Residual Analysis, Baseline Comparison
"""

import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from catboost import CatBoostRegressor
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, MultiHeadAttention, Dense, LayerNormalization, Dropout, Flatten, Reshape, Lambda
from tensorflow.keras.optimizers import Adam
import shap
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# SETUP
# ============================================================================
print("=" * 80)
print("TASK 5: HYBRID TRANSFORMER-CATBOOST MODEL (COMPLETE)")
print("=" * 80)

# Load data
print("\n📚 Loading featured data...")
df = pd.read_csv('data/processed/air_quality_featured.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

X = df.drop(['AQI', 'AQI Category', 'Date', 'season'], axis=1)
y = df['AQI']
feature_names = X.columns.tolist()

print(f"✅ Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
print(f"   Target variable (AQI) range: {y.min():.2f} - {y.max():.2f}")

# ============================================================================
# TRANSFORMER ARCHITECTURE
# ============================================================================
def create_transformer_model(input_shape, num_heads=4, ff_dim=128):
    """Create a Transformer encoder model with positional encoding"""
    inputs = Input(shape=input_shape)

    # Reshape for attention: (batch, features) -> (batch, 1, features)
    x = Reshape((1, input_shape[0]))(inputs)

    # Dense layer to project input
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)

    # Multi-head attention
    attention = MultiHeadAttention(num_heads=num_heads, key_dim=16)(x, x)
    x = LayerNormalization()(attention + x)

    # Feed-forward network
    ff = Dense(ff_dim, activation='relu')(x)
    ff = Dense(64)(ff)
    x = LayerNormalization()(ff + x)

    # Output layer - flatten and reconstruct
    x = Flatten()(x)

    # Feature extraction layer (32 dims for hybrid features)
    extracted_features = Dense(32, activation='relu')(x)
    extracted_features = Dropout(0.2)(extracted_features)

    # Reconstruction layer (for autoencoder training)
    reconstructed = Dense(input_shape[0])(extracted_features)

    # Return model that reconstructs input (for training)
    # But we'll use intermediate layer for feature extraction
    model = Model(inputs=inputs, outputs=reconstructed)

    # Also create an encoder model for feature extraction
    encoder = Model(inputs=inputs, outputs=extracted_features)

    return model, encoder

# ============================================================================
# TIME SERIES VALIDATION
# ============================================================================
print("\n⏰ Setting up Time Series Cross-Validation...")
tscv = TimeSeriesSplit(n_splits=5)

# ============================================================================
# TRAIN HYBRID MODEL
# ============================================================================
print("\n" + "=" * 80)
print("TRAINING HYBRID TRANSFORMER-CATBOOST MODEL")
print("=" * 80)

fold_metrics = {
    'train_r2': [], 'test_r2': [],
    'test_rmse': [], 'test_mae': [], 'test_mape': [],
    'test_mse': []
}

all_transformer_models = []
all_catboost_models = []
all_y_pred = []
all_y_test = []
all_residuals = []
fold_num = 1

for train_idx, test_idx in tscv.split(X):
    print(f"\n🔄 Fold {fold_num}/5...")

    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ===== STEP 1: Train Transformer =====
    print(f"   ├─ Training Transformer encoder...")
    transformer_full, transformer_encoder = create_transformer_model((X_train_scaled.shape[1],))
    transformer_full.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    transformer_full.fit(
        X_train_scaled, X_train_scaled,
        epochs=30,
        batch_size=32,
        validation_split=0.1,
        verbose=0
    )

    # Extract transformer features using encoder
    X_train_transformer = transformer_encoder.predict(X_train_scaled, verbose=0)
    X_test_transformer = transformer_encoder.predict(X_test_scaled, verbose=0)
    print(f"   ├─ Transformer features: {X_train_transformer.shape}")

    # ===== STEP 2: Combine features (original + transformer) =====
    X_train_hybrid = np.hstack([X_train_scaled, X_train_transformer])
    X_test_hybrid = np.hstack([X_test_scaled, X_test_transformer])
    print(f"   ├─ Hybrid feature set: {X_train_hybrid.shape}")

    # ===== STEP 3: Train CatBoost on hybrid features =====
    print(f"   └─ Training CatBoost on hybrid features...")
    catboost_model = CatBoostRegressor(
        iterations=150,
        depth=8,
        learning_rate=0.05,
        random_state=42,
        verbose=False
    )
    catboost_model.fit(X_train_hybrid, y_train)

    # Predictions
    y_pred_train = catboost_model.predict(X_train_hybrid)
    y_pred_test = catboost_model.predict(X_test_hybrid)

    # Residuals
    residuals = y_test - y_pred_test

    # Calculate metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_mape = mean_absolute_percentage_error(y_test, y_pred_test) * 100

    fold_metrics['train_r2'].append(train_r2)
    fold_metrics['test_r2'].append(test_r2)
    fold_metrics['test_rmse'].append(test_rmse)
    fold_metrics['test_mae'].append(test_mae)
    fold_metrics['test_mse'].append(test_mse)
    fold_metrics['test_mape'].append(test_mape)

    all_transformer_models.append(transformer_encoder)
    all_catboost_models.append(catboost_model)
    all_y_pred.append(y_pred_test)
    all_y_test.append(y_test.values)
    all_residuals.append(residuals.values)

    print(f"   Results: R² = {test_r2:.4f}, RMSE = {test_rmse:.2f}, MAE = {test_mae:.2f}, MAPE = {test_mape:.2f}%")
    fold_num += 1

# ============================================================================
# RESULTS SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("HYBRID MODEL PERFORMANCE SUMMARY")
print("=" * 80)

hybrid_results = {
    'train_r2_mean': np.mean(fold_metrics['train_r2']),
    'train_r2_std': np.std(fold_metrics['train_r2']),
    'test_r2_mean': np.mean(fold_metrics['test_r2']),
    'test_r2_std': np.std(fold_metrics['test_r2']),
    'test_rmse_mean': np.mean(fold_metrics['test_rmse']),
    'test_rmse_std': np.std(fold_metrics['test_rmse']),
    'test_mae_mean': np.mean(fold_metrics['test_mae']),
    'test_mae_std': np.std(fold_metrics['test_mae']),
    'test_mse_mean': np.mean(fold_metrics['test_mse']),
    'test_mse_std': np.std(fold_metrics['test_mse']),
    'test_mape_mean': np.mean(fold_metrics['test_mape']),
    'test_mape_std': np.std(fold_metrics['test_mape']),
}

print(f"\n✅ Hybrid Transformer-CatBoost Model")
print(f"   Train R² (mean ± std): {hybrid_results['train_r2_mean']:.4f} ± {hybrid_results['train_r2_std']:.4f}")
print(f"   Test R²  (mean ± std): {hybrid_results['test_r2_mean']:.4f} ± {hybrid_results['test_r2_std']:.4f}")
print(f"   RMSE    (mean ± std): {hybrid_results['test_rmse_mean']:.2f} ± {hybrid_results['test_rmse_std']:.2f}")
print(f"   MAE     (mean ± std): {hybrid_results['test_mae_mean']:.2f} ± {hybrid_results['test_mae_std']:.2f}")
print(f"   MSE     (mean ± std): {hybrid_results['test_mse_mean']:.2f} ± {hybrid_results['test_mse_std']:.2f}")
print(f"   MAPE    (mean ± std): {hybrid_results['test_mape_mean']:.2f}% ± {hybrid_results['test_mape_std']:.2f}%")

# ============================================================================
# RESIDUAL ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("RESIDUAL ANALYSIS")
print("=" * 80)

all_residuals_combined = np.concatenate(all_residuals)
all_y_test_combined = np.concatenate(all_y_test)
all_y_pred_combined = np.concatenate(all_y_pred)

residual_stats = {
    'mean': np.mean(all_residuals_combined),
    'std': np.std(all_residuals_combined),
    'min': np.min(all_residuals_combined),
    'max': np.max(all_residuals_combined),
    'median': np.median(all_residuals_combined),
    'q25': np.percentile(all_residuals_combined, 25),
    'q75': np.percentile(all_residuals_combined, 75),
}

print(f"\n📊 Residual Statistics:")
print(f"   Mean:   {residual_stats['mean']:.4f}")
print(f"   Std:    {residual_stats['std']:.4f}")
print(f"   Median: {residual_stats['median']:.4f}")
print(f"   Min:    {residual_stats['min']:.4f}")
print(f"   Max:    {residual_stats['max']:.4f}")
print(f"   Q1:     {residual_stats['q25']:.4f}")
print(f"   Q3:     {residual_stats['q75']:.4f}")

# Residual plots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Residuals vs Fitted
axes[0, 0].scatter(all_y_pred_combined, all_residuals_combined, alpha=0.5, s=20)
axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[0, 0].set_xlabel('Fitted Values')
axes[0, 0].set_ylabel('Residuals')
axes[0, 0].set_title('Residuals vs Fitted Values')
axes[0, 0].grid(True, alpha=0.3)

# Histogram of residuals
axes[0, 1].hist(all_residuals_combined, bins=30, edgecolor='black', alpha=0.7)
axes[0, 1].set_xlabel('Residuals')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Distribution of Residuals')
axes[0, 1].grid(True, alpha=0.3)

# Q-Q plot
from scipy import stats
stats.probplot(all_residuals_combined, dist="norm", plot=axes[1, 0])
axes[1, 0].set_title('Q-Q Plot')
axes[1, 0].grid(True, alpha=0.3)

# Residuals over time
axes[1, 1].plot(all_residuals_combined, alpha=0.7)
axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Sample Index')
axes[1, 1].set_ylabel('Residuals')
axes[1, 1].set_title('Residuals Over Time')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/05_residual_analysis.png', dpi=300, bbox_inches='tight')
print(f"\n✅ Saved: 05_residual_analysis.png")
plt.close()

# ============================================================================
# SHAP EXPLAINABILITY (on final fold model)
# ============================================================================
print("\n" + "=" * 80)
print("SHAP EXPLAINABILITY ANALYSIS")
print("=" * 80)

print(f"\n🎯 Computing SHAP values on final fold model...")

# Use last fold's models for SHAP
final_catboost = all_catboost_models[-1]
X_test_final_hybrid = np.hstack([
    all_transformer_models[-1].predict(tscv.split(X).__next__()[1] if False else X.iloc[list(tscv.split(X))[-1][1]].reset_index(drop=True).values, verbose=0),
    X.iloc[list(tscv.split(X))[-1][1]].reset_index(drop=True).values
])

# Simpler approach: use the test data from last fold
train_idx, test_idx = list(tscv.split(X))[-1]
X_test_last = X.iloc[test_idx].reset_index(drop=True)
scaler_last = StandardScaler()
X_train_last = X.iloc[train_idx].reset_index(drop=True)
X_train_scaled_last = scaler_last.fit_transform(X_train_last)
X_test_scaled_last = scaler_last.transform(X_test_last)

X_train_transformer_last = all_transformer_models[-1].predict(X_train_scaled_last, verbose=0)
X_test_transformer_last = all_transformer_models[-1].predict(X_test_scaled_last, verbose=0)

X_train_hybrid_last = np.hstack([X_train_scaled_last, X_train_transformer_last])
X_test_hybrid_last = np.hstack([X_test_scaled_last, X_test_transformer_last])

# Create SHAP explainer
explainer = shap.TreeExplainer(final_catboost)
shap_values = explainer.shap_values(X_test_hybrid_last)

print(f"✅ SHAP values computed: shape {shap_values.shape}")

# Summary plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_hybrid_last, plot_type="bar", show=False)
plt.title('SHAP Feature Importance (Hybrid Model)')
plt.tight_layout()
plt.savefig('figures/05_shap_feature_importance.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: 05_shap_feature_importance.png")
plt.close()

# Dependence plots for top 4 features
shap_abs_mean = np.abs(shap_values).mean(axis=0)
top_features_idx = np.argsort(shap_abs_mean)[-4:][::-1]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, feature_idx in enumerate(top_features_idx):
    ax = axes[idx]
    shap.dependence_plot(feature_idx, shap_values, X_test_hybrid_last,
                         show=False, ax=ax)
    ax.set_title(f'SHAP Dependence: Feature {feature_idx}')

plt.tight_layout()
plt.savefig('figures/05_shap_dependence_plots.png', dpi=300, bbox_inches='tight')
print(f"✅ Saved: 05_shap_dependence_plots.png")
plt.close()

# ============================================================================
# LOAD BASELINE RESULTS FOR COMPARISON
# ============================================================================
print("\n" + "=" * 80)
print("COMPARISON WITH BASELINE MODELS")
print("=" * 80)

try:
    baseline_df = pd.read_csv('results/baseline_models_results.csv')

    # Add hybrid model results
    hybrid_row = pd.DataFrame({
        'Model': ['Transformer-CatBoost Hybrid'],
        'Train R²': [hybrid_results['train_r2_mean']],
        'Test R²': [hybrid_results['test_r2_mean']],
        'RMSE': [hybrid_results['test_rmse_mean']],
        'MAE': [hybrid_results['test_mae_mean']],
        'MAPE (%)': [hybrid_results['test_mape_mean']]
    })

    comparison_df = pd.concat([baseline_df, hybrid_row], ignore_index=True)
    comparison_df = comparison_df.sort_values('Test R²', ascending=False).reset_index(drop=True)

    print("\n📊 ALL MODELS COMPARISON (Sorted by Test R²):")
    print(comparison_df.to_string(index=False))

    # Save comparison
    comparison_df.to_csv('results/05_hybrid_baseline_comparison.csv', index=False)
    print(f"\n✅ Saved: 05_hybrid_baseline_comparison.csv")

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # R² Comparison
    axes[0].barh(comparison_df['Model'], comparison_df['Test R²'], color='steelblue')
    axes[0].set_xlabel('Test R²')
    axes[0].set_title('R² Score Comparison')
    axes[0].grid(True, alpha=0.3, axis='x')

    # RMSE Comparison
    axes[1].barh(comparison_df['Model'], comparison_df['RMSE'], color='coral')
    axes[1].set_xlabel('RMSE')
    axes[1].set_title('RMSE Comparison (Lower is Better)')
    axes[1].grid(True, alpha=0.3, axis='x')

    # MAE Comparison
    axes[2].barh(comparison_df['Model'], comparison_df['MAE'], color='lightgreen')
    axes[2].set_xlabel('MAE')
    axes[2].set_title('MAE Comparison (Lower is Better)')
    axes[2].grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig('figures/05_model_comparison_metrics.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved: 05_model_comparison_metrics.png")
    plt.close()

except FileNotFoundError:
    print("⚠️  Baseline results file not found. Skipping comparison.")

# ============================================================================
# SAVE MODELS AND RESULTS
# ============================================================================
print("\n" + "=" * 80)
print("SAVING MODELS AND RESULTS")
print("=" * 80)

# Save hybrid metrics
with open('results/05_hybrid_model_metrics.json', 'w') as f:
    hybrid_results_json = {k: float(v) for k, v in hybrid_results.items()}
    json.dump(hybrid_results_json, f, indent=2)
print("✅ Saved: 05_hybrid_model_metrics.json")

# Save residual stats
with open('results/05_residual_statistics.json', 'w') as f:
    residual_stats_json = {k: float(v) for k, v in residual_stats.items()}
    json.dump(residual_stats_json, f, indent=2)
print("✅ Saved: 05_residual_statistics.json")

# Save final models
all_transformer_models[-1].save('models/model_transformer_final.h5')
print("✅ Saved: model_transformer_final.h5")

with open('models/model_catboost_hybrid_final.pkl', 'wb') as f:
    pickle.dump(all_catboost_models[-1], f)
print("✅ Saved: model_catboost_hybrid_final.pkl")

# Save SHAP explainer
with open('models/05_shap_explainer.pkl', 'wb') as f:
    pickle.dump(explainer, f)
print("✅ Saved: 05_shap_explainer.pkl")

# Save predictions for reference
predictions_df = pd.DataFrame({
    'actual': all_y_test_combined,
    'predicted': all_y_pred_combined,
    'residuals': all_residuals_combined,
    'absolute_error': np.abs(all_y_test_combined - all_y_pred_combined)
})
predictions_df.to_csv('results/05_hybrid_predictions.csv', index=False)
print("✅ Saved: 05_hybrid_predictions.csv")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("✨ TASK 5 COMPLETE!")
print("=" * 80)

print("\n📦 DELIVERABLES:")
print("   Models:")
print("   ├─ model_transformer_final.h5")
print("   └─ model_catboost_hybrid_final.pkl")
print("\n   Metrics & Analysis:")
print("   ├─ 05_hybrid_model_metrics.json")
print("   ├─ 05_residual_statistics.json")
print("   ├─ 05_hybrid_predictions.csv")
print("   └─ 05_hybrid_baseline_comparison.csv")
print("\n   Visualizations:")
print("   ├─ 05_residual_analysis.png (4 residual plots)")
print("   ├─ 05_shap_feature_importance.png")
print("   ├─ 05_shap_dependence_plots.png (Top 4 features)")
print("   └─ 05_model_comparison_metrics.png (vs baselines)")
print("\n   Explainability:")
print("   └─ 05_shap_explainer.pkl")

print("\n📊 KEY RESULTS:")
print(f"   Hybrid Model Test R²: {hybrid_results['test_r2_mean']:.4f}")
print(f"   RMSE: {hybrid_results['test_rmse_mean']:.2f}")
print(f"   MAE: {hybrid_results['test_mae_mean']:.2f}")
print(f"   MAPE: {hybrid_results['test_mape_mean']:.2f}%")

print("\n✅ Ready for Task 6: Evaluation, Validation & Deployment")
