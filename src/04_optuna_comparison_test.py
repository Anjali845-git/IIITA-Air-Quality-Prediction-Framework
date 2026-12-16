"""
OPTUNA HYPERPARAMETER TUNING COMPARISON TEST
Compare fixed hyperparameters vs Optuna-optimized for Random Forest
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import optuna
from optuna.pruners import MedianPruner
import warnings
warnings.filterwarnings('ignore')
import json

print("=" * 80)
print("OPTUNA HYPERPARAMETER TUNING COMPARISON TEST")
print("=" * 80)

# Load data
print("\n📚 Loading data...")
df = pd.read_csv('data/processed/air_quality_featured.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

X = df.drop(['AQI', 'AQI Category', 'Date', 'season'], axis=1)
y = df['AQI']

print(f"✅ Data loaded: {X.shape[0]} samples, {X.shape[1]} features")

# ============================================================================
# TEST 1: FIXED HYPERPARAMETERS (Current approach)
# ============================================================================
print("\n" + "=" * 80)
print("TEST 1: FIXED HYPERPARAMETERS (Current in Task 4)")
print("=" * 80)

tscv = TimeSeriesSplit(n_splits=5)
fixed_metrics = {
    'fold_r2': [],
    'fold_rmse': [],
    'fold_mae': []
}

fold_num = 1
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Fixed hyperparameters
    rf_fixed = RandomForestRegressor(
        n_estimators=200,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )

    rf_fixed.fit(X_train_scaled, y_train)
    y_pred = rf_fixed.predict(X_test_scaled)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    fixed_metrics['fold_r2'].append(r2)
    fixed_metrics['fold_rmse'].append(rmse)
    fixed_metrics['fold_mae'].append(mae)

    print(f"Fold {fold_num}: R² = {r2:.4f}, RMSE = {rmse:.2f}, MAE = {mae:.2f}")
    fold_num += 1

fixed_r2_mean = np.mean(fixed_metrics['fold_r2'])
fixed_r2_std = np.std(fixed_metrics['fold_r2'])
fixed_rmse_mean = np.mean(fixed_metrics['fold_rmse'])
fixed_mae_mean = np.mean(fixed_metrics['fold_mae'])

print(f"\n✅ Fixed Params Summary:")
print(f"   R² (mean ± std): {fixed_r2_mean:.4f} ± {fixed_r2_std:.4f}")
print(f"   RMSE: {fixed_rmse_mean:.2f}")
print(f"   MAE: {fixed_mae_mean:.2f}")

# ============================================================================
# TEST 2: OPTUNA-OPTIMIZED HYPERPARAMETERS
# ============================================================================
print("\n" + "=" * 80)
print("TEST 2: OPTUNA-OPTIMIZED HYPERPARAMETERS")
print("=" * 80)

print("\n🔍 Running Optuna optimization...")

# Define objective function for Optuna
def objective(trial):
    """Objective function for Optuna optimization"""
    # Suggest hyperparameters
    n_estimators = trial.suggest_int('n_estimators', 100, 500, step=50)
    max_depth = trial.suggest_int('max_depth', 10, 50)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)

    # Cross-validation with TimeSeriesSplit
    cv_scores = []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )

        rf.fit(X_train_scaled, y_train)
        y_pred = rf.predict(X_test_scaled)
        r2 = r2_score(y_test, y_pred)
        cv_scores.append(r2)

    return np.mean(cv_scores)

# Create study and optimize
study = optuna.create_study(
    direction='maximize',
    pruner=MedianPruner(n_warmup_steps=3)
)

study.optimize(objective, n_trials=20, show_progress_bar=True)

print(f"\n✅ Optuna optimization complete!")
print(f"   Best trial: {study.best_trial.number}")
print(f"   Best R² (CV avg): {study.best_value:.4f}")
print(f"\n   Best hyperparameters:")
for key, value in study.best_params.items():
    print(f"   ├─ {key}: {value}")

# ============================================================================
# TEST 3: TRAIN WITH BEST OPTUNA PARAMS
# ============================================================================
print("\n" + "=" * 80)
print("TEST 3: EVALUATE BEST OPTUNA PARAMS")
print("=" * 80)

optuna_metrics = {
    'fold_r2': [],
    'fold_rmse': [],
    'fold_mae': []
}

fold_num = 1
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Optuna-optimized hyperparameters
    rf_optuna = RandomForestRegressor(
        n_estimators=study.best_params['n_estimators'],
        max_depth=study.best_params['max_depth'],
        min_samples_split=study.best_params['min_samples_split'],
        min_samples_leaf=study.best_params['min_samples_leaf'],
        random_state=42,
        n_jobs=-1,
        verbose=0
    )

    rf_optuna.fit(X_train_scaled, y_train)
    y_pred = rf_optuna.predict(X_test_scaled)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    optuna_metrics['fold_r2'].append(r2)
    optuna_metrics['fold_rmse'].append(rmse)
    optuna_metrics['fold_mae'].append(mae)

    print(f"Fold {fold_num}: R² = {r2:.4f}, RMSE = {rmse:.2f}, MAE = {mae:.2f}")
    fold_num += 1

optuna_r2_mean = np.mean(optuna_metrics['fold_r2'])
optuna_r2_std = np.std(optuna_metrics['fold_r2'])
optuna_rmse_mean = np.mean(optuna_metrics['fold_rmse'])
optuna_mae_mean = np.mean(optuna_metrics['fold_mae'])

print(f"\n✅ Optuna Params Summary:")
print(f"   R² (mean ± std): {optuna_r2_mean:.4f} ± {optuna_r2_std:.4f}")
print(f"   RMSE: {optuna_rmse_mean:.2f}")
print(f"   MAE: {optuna_mae_mean:.2f}")

# ============================================================================
# COMPARISON & FINDINGS
# ============================================================================
print("\n" + "=" * 80)
print("COMPARISON: FIXED vs OPTUNA-OPTIMIZED")
print("=" * 80)

r2_improvement = ((optuna_r2_mean - fixed_r2_mean) / fixed_r2_mean) * 100
rmse_improvement = ((fixed_rmse_mean - optuna_rmse_mean) / fixed_rmse_mean) * 100
mae_improvement = ((fixed_mae_mean - optuna_mae_mean) / fixed_mae_mean) * 100

print(f"\n{'Metric':<20} {'Fixed Params':<20} {'Optuna Params':<20} {'Improvement':<20}")
print("-" * 80)
print(f"{'R² (mean)':<20} {fixed_r2_mean:.4f}{'':<14} {optuna_r2_mean:.4f}{'':<14} {r2_improvement:+.2f}%")
print(f"{'R² (std)':<20} {fixed_r2_std:.4f}{'':<14} {optuna_r2_std:.4f}{'':<14}")
print(f"{'RMSE':<20} {fixed_rmse_mean:.2f}{'':<15} {optuna_rmse_mean:.2f}{'':<15} {rmse_improvement:+.2f}%")
print(f"{'MAE':<20} {fixed_mae_mean:.2f}{'':<15} {optuna_mae_mean:.2f}{'':<15} {mae_improvement:+.2f}%")

# ============================================================================
# VERDICT
# ============================================================================
print("\n" + "=" * 80)
print("VERDICT")
print("=" * 80)

if abs(r2_improvement) < 1.0:
    verdict = "MARGINAL"
    recommendation = "Keep fixed params (already near-optimal)"
elif r2_improvement > 2:
    verdict = "SIGNIFICANT"
    recommendation = "Implement Optuna for all models"
else:
    verdict = "MODERATE"
    recommendation = "Optional: Implement Optuna if time permits"

print(f"\n📊 Improvement Level: {verdict}")
print(f"   R² improvement: {r2_improvement:+.2f}%")
print(f"   RMSE improvement: {rmse_improvement:+.2f}%")
print(f"   MAE improvement: {mae_improvement:+.2f}%")

print(f"\n💡 Recommendation: {recommendation}")

# Save comparison report
report = {
    'test': 'Random Forest: Fixed vs Optuna Hyperparameter Tuning',
    'fixed_params': {
        'n_estimators': 200,
        'max_depth': 25,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'r2_mean': float(fixed_r2_mean),
        'r2_std': float(fixed_r2_std),
        'rmse_mean': float(fixed_rmse_mean),
        'mae_mean': float(fixed_mae_mean)
    },
    'optuna_params': {
        **study.best_params,
        'r2_mean': float(optuna_r2_mean),
        'r2_std': float(optuna_r2_std),
        'rmse_mean': float(optuna_rmse_mean),
        'mae_mean': float(optuna_mae_mean)
    },
    'improvement': {
        'r2_percent': float(r2_improvement),
        'rmse_percent': float(rmse_improvement),
        'mae_percent': float(mae_improvement),
        'verdict': verdict,
        'recommendation': recommendation
    }
}

with open('results/04_optuna_comparison_report.json', 'w') as f:
    json.dump(report, f, indent=2)

print("\n✅ Saved: 04_optuna_comparison_report.json")

print("\n" + "=" * 80)
print("✨ COMPARISON COMPLETE")
print("=" * 80)
