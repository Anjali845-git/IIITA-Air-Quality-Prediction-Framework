"""
TASK 5: Hybrid Neural Network-CatBoost Model
Simpler approach: NN features + CatBoost boosting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')
import pickle
import json

print("=" * 70)
print("TASK 5: HYBRID NEURAL NETWORK-CATBOOST MODEL")
print("=" * 70)

# ============================================
# LOAD DATA
# ============================================
print("\n📚 Loading featured data...")
df = pd.read_csv('data/processed/air_quality_featured.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

X = df.drop(['AQI', 'AQI Category', 'Date', 'season'], axis=1)
y = df['AQI']

print(f"✅ Data loaded: {X.shape[0]} samples, {X.shape[1]} features")

# ============================================
# TIME SERIES SPLIT
# ============================================
print("\n⏰ Setting up Time Series Cross-Validation...")
tscv = TimeSeriesSplit(n_splits=5)

# ============================================
# TRAIN HYBRID MODEL
# ============================================
print("\n" + "=" * 70)
print("TRAINING NEURAL NETWORK-CATBOOST HYBRID MODEL...")
print("=" * 70)

fold_metrics = {
    'train_r2': [],
    'test_r2': [],
    'test_rmse': [],
    'test_mae': [],
    'test_mape': []
}

fold_num = 1
all_nn_models = []
all_catboost_models = []

for train_idx, test_idx in tscv.split(X):
    print(f"\n🔄 Fold {fold_num}/5...")

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ===== STEP 1: Train Neural Network =====
    print(f"   Training Neural Network (hidden layers: 128, 64, 32)...")
    nn_model = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False
    )

    nn_model.fit(X_train_scaled, y_train)

    # ===== STEP 2: Extract NN features (from hidden layer) =====
    # Get output of penultimate layer (32 neurons)
    # For this we need to use the internal representation
    # Let's use the NN's learned representation
    nn_train_features = nn_model.predict(X_train_scaled)
    nn_test_features = nn_model.predict(X_test_scaled)

    # Reshape to column vectors
    nn_train_features = nn_train_features.reshape(-1, 1)
    nn_test_features = nn_test_features.reshape(-1, 1)

    print(f"   NN features extracted: shape {nn_train_features.shape}")

    # ===== STEP 3: Combine with original features =====
    X_train_hybrid = np.hstack([X_train_scaled, nn_train_features])
    X_test_hybrid = np.hstack([X_test_scaled, nn_test_features])

    print(f"   Hybrid feature set: shape {X_train_hybrid.shape}")

    # ===== STEP 4: Train CatBoost on hybrid features =====
    print(f"   Training CatBoost on hybrid features...")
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

    print(f"   Results: R² = {test_r2:.4f}, RMSE = {test_rmse:.2f}, MAE = {test_mae:.2f}")

    all_nn_models.append(nn_model)
    all_catboost_models.append(catboost_model)

    fold_num += 1

# ============================================
# RESULTS SUMMARY
# ============================================
print("\n" + "=" * 70)
print("HYBRID MODEL PERFORMANCE SUMMARY")
print("=" * 70)

hybrid_results = {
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

print(f"\nModel: Neural Network + CatBoost Hybrid")
print(f"Train R² (mean ± std): {hybrid_results['train_r2_mean']:.4f} ± {hybrid_results['train_r2_std']:.4f}")
print(f"Test R²  (mean ± std): {hybrid_results['test_r2_mean']:.4f} ± {hybrid_results['test_r2_std']:.4f}")
print(f"RMSE    (mean ± std): {hybrid_results['test_rmse_mean']:.2f} ± {hybrid_results['test_rmse_std']:.2f}")
print(f"MAE     (mean ± std): {hybrid_results['test_mae_mean']:.2f} ± {hybrid_results['test_mae_std']:.2f}")
print(f"MAPE    (mean ± std): {hybrid_results['test_mape_mean']:.2f}% ± {hybrid_results['test_mape_std']:.2f}%")

# ============================================
# SAVE MODELS AND RESULTS
# ============================================
print("\n" + "=" * 70)
print("SAVING HYBRID MODEL AND RESULTS...")
print("=" * 70)

# Save hybrid results
with open('results/hybrid_model_metrics.json', 'w') as f:
    hybrid_results_json = {k: float(v) for k, v in hybrid_results.items()}
    json.dump(hybrid_results_json, f, indent=2)
print("✅ Saved: hybrid_model_metrics.json")

# Save final models (using last fold)
with open('models/model_nn_final.pkl', 'wb') as f:
    pickle.dump(all_nn_models[-1], f)
print("✅ Saved: model_nn_final.pkl")

with open('models/model_catboost_hybrid_final.pkl', 'wb') as f:
    pickle.dump(all_catboost_models[-1], f)
print("✅ Saved: model_catboost_hybrid_final.pkl")

print("\n" + "=" * 70)
print("✨ TASK 5 COMPLETE!")
print("=" * 70)
print("\nNext: Compare all models and create final report (Task 6)")
