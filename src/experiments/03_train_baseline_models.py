"""
TASK 4: Train Baseline Machine Learning Models
Train and compare: RF, XGBoost, LightGBM, CatBoost, Extra Trees, HistGradientBoosting, Bayesian Ridge
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import BayesianRidge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')
import pickle
import json

print("=" * 70)
print("TASK 4: TRAINING BASELINE MACHINE LEARNING MODELS")
print("=" * 70)

# ============================================
# LOAD AND PREPARE DATA
# ============================================
print("\n📚 Loading featured data...")
df = pd.read_csv('data/processed/air_quality_featured.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Separate features and target
X = df.drop(['AQI', 'AQI Category', 'Date'], axis=1)
y = df['AQI']

print(f"✅ Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
print(f"   Target variable (AQI) range: {y.min():.2f} - {y.max():.2f}")

# ============================================
# TIME SERIES SPLIT (Proper way for time series)
# ============================================
print("\n⏰ Setting up Time Series Cross-Validation...")
tscv = TimeSeriesSplit(n_splits=5)
print(f"✅ Using {tscv.get_n_splits()} time-series folds")

# ============================================
# DEFINE MODELS
# ============================================
print("\n🤖 Initializing models...")

models = {
    'Random Forest': RandomForestRegressor(
        n_estimators=200,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0
    ),

    'XGBoost': XGBRegressor(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    ),

    'LightGBM': LGBMRegressor(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    ),

    'CatBoost': CatBoostRegressor(
        iterations=200,
        depth=8,
        learning_rate=0.05,
        random_state=42,
        verbose=False
    ),

    'Extra Trees': ExtraTreesRegressor(
        n_estimators=200,
        max_depth=25,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
        verbose=0
    ),

    'HistGradientBoosting': HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=8,
        learning_rate=0.05,
        random_state=42,
        verbose=0
    ),

    'Bayesian Ridge': BayesianRidge(
        n_iter=300,
        tol=1e-3
    )
}

print(f"✅ {len(models)} models initialized")

# ============================================
# TRAINING & EVALUATION
# ============================================
print("\n" + "=" * 70)
print("TRAINING MODELS WITH TIME SERIES CROSS-VALIDATION...")
print("=" * 70)

results = {}
trained_models = {}
fold_results = {model_name: [] for model_name in models.keys()}

for model_name, model in models.items():
    print(f"\n🔄 Training {model_name}...")

    fold_metrics = {
        'train_r2': [],
        'test_r2': [],
        'test_rmse': [],
        'test_mae': [],
        'test_mape': []
    }

    fold_num = 1

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Scale features (except for tree-based models, but consistent is good)
        scaler = StandardScaler()
        if model_name != 'CatBoost':  # CatBoost handles scaling internally
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            model.fit(X_train_scaled, y_train)
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)

        # Calculate metrics
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        test_mae = mean_absolute_error(y_test, y_pred_test)
        test_mape = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100

        fold_metrics['train_r2'].append(train_r2)
        fold_metrics['test_r2'].append(test_r2)
        fold_metrics['test_rmse'].append(test_rmse)
        fold_metrics['test_mae'].append(test_mae)
        fold_metrics['test_mape'].append(test_mape)

        print(f"   Fold {fold_num}: R² = {test_r2:.4f}, RMSE = {test_rmse:.2f}, MAE = {test_mae:.2f}")
        fold_num += 1

    # Average metrics across folds
    results[model_name] = {
        'train_r2_mean': np.mean(fold_metrics['train_r2']),
        'train_r2_std': np.std(fold_metrics['train_r2']),
        'test_r2_mean': np.mean(fold_metrics['test_r2']),
        'test_r2_std': np.std(fold_metrics['test_r2']),
        'test_rmse_mean': np.mean(fold_metrics['test_rmse']),
        'test_rmse_std': np.std(fold_metrics['test_rmse']),
        'test_mae_mean': np.mean(fold_metrics['test_mae']),
        'test_mae_std': np.std(fold_metrics['test_mae']),
        'test_mape_mean': np.mean(fold_metrics['test_mape']),
        'test_mape_std': np.std(fold_metrics['test_mape']),
    }

    fold_results[model_name] = fold_metrics
    trained_models[model_name] = model

# ============================================
# RESULTS SUMMARY
# ============================================
print("\n" + "=" * 70)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 70)

results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Train R²': [results[m]['train_r2_mean'] for m in results.keys()],
    'Test R²': [results[m]['test_r2_mean'] for m in results.keys()],
    'RMSE': [results[m]['test_rmse_mean'] for m in results.keys()],
    'MAE': [results[m]['test_mae_mean'] for m in results.keys()],
    'MAPE (%)': [results[m]['test_mape_mean'] for m in results.keys()],
})

results_df = results_df.sort_values('Test R²', ascending=False).reset_index(drop=True)
print("\n" + results_df.to_string(index=False))

# ============================================
# SAVE RESULTS
# ============================================
print("\n" + "=" * 70)
print("SAVING RESULTS AND MODELS...")
print("=" * 70)

# Save results to CSV
results_df.to_csv('results/baseline_models_results.csv', index=False)
print("✅ Saved: baseline_models_results.csv")

# Save detailed results
with open('results/baseline_models_metrics.json', 'w') as f:
    # Convert numpy types to Python types for JSON serialization
    results_json = {}
    for model_name, metrics in results.items():
        results_json[model_name] = {k: float(v) for k, v in metrics.items()}
    json.dump(results_json, f, indent=2)
print("✅ Saved: baseline_models_metrics.json")

# Save trained models
for model_name, model in trained_models.items():
    filename = f"models/model_baseline_{model_name.lower().replace(' ', '_')}.pkl"
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"✅ Saved: {filename}")

# ============================================
# BEST MODEL
# ============================================
best_model_name = results_df.iloc[0]['Model']
best_r2 = results_df.iloc[0]['Test R²']

print("\n" + "=" * 70)
print("🏆 BEST BASELINE MODEL")
print("=" * 70)
print(f"Model: {best_model_name}")
print(f"Test R²: {best_r2:.4f}")
print(f"This means: Explains {best_r2*100:.1f}% of AQI variance")

print("\n" + "=" * 70)
print("✨ TASK 4 COMPLETE!")
print("=" * 70)
print("\nNext: Build Hybrid Transformer-CatBoost Model (Task 5)")
