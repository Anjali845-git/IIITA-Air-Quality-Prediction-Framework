"""
TASK 5: Hybrid Transformer-CatBoost Model
Combines deep learning (Transformer) with gradient boosting (CatBoost)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from catboost import CatBoostRegressor
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, MultiHeadAttention, Dense, LayerNormalization, Dropout, Flatten, concatenate
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')
import pickle
import json

print("=" * 70)
print("TASK 5: HYBRID TRANSFORMER-CATBOOST MODEL")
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
# TRANSFORMER ARCHITECTURE
# ============================================
def create_transformer_model(input_shape, num_heads=4, ff_dim=128):
    """Create a Transformer encoder model"""
    inputs = Input(shape=input_shape)

    # Reshape for multi-head attention (batch, sequence_length, features)
    # For tabular data, we treat it as sequence_length=1
    x = inputs
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)

    # Multi-head attention
    attention = MultiHeadAttention(num_heads=num_heads, key_dim=16)(x, x)
    x = LayerNormalization()(attention + x)

    # Feed-forward network
    ff = Dense(ff_dim, activation='relu')(x)
    ff = Dense(64)(ff)
    x = LayerNormalization()(ff + x)

    # Output: flatten and extract features
    x = Flatten()(x)
    transformer_features = Dense(32, activation='relu')(x)
    transformer_features = Dropout(0.2)(transformer_features)

    model = Model(inputs=inputs, outputs=transformer_features)
    return model

# ============================================
# TIME SERIES SPLIT
# ============================================
print("\n⏰ Setting up Time Series Cross-Validation...")
tscv = TimeSeriesSplit(n_splits=5)

# ============================================
# TRAIN HYBRID MODEL
# ============================================
print("\n" + "=" * 70)
print("TRAINING TRANSFORMER-CATBOOST HYBRID MODEL...")
print("=" * 70)

fold_metrics = {
    'train_r2': [],
    'test_r2': [],
    'test_rmse': [],
    'test_mae': [],
    'test_mape': []
}

fold_num = 1
all_transformer_models = []
all_catboost_models = []

for train_idx, test_idx in tscv.split(X):
    print(f"\n🔄 Fold {fold_num}/5...")

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ===== STEP 1: Train Transformer =====
    print(f"   Training Transformer encoder...")
    transformer = create_transformer_model((X_train_scaled.shape[1],))

    # Compile and train transformer
    transformer.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    transformer.fit(
        X_train_scaled, X_train_scaled,
        epochs=30,
        batch_size=32,
        validation_split=0.1,
        verbose=0
    )

    # Extract transformer features
    X_train_transformer = transformer.predict(X_train_scaled, verbose=0)
    X_test_transformer = transformer.predict(X_test_scaled, verbose=0)

    print(f"   Transformer features extracted: shape {X_train_transformer.shape}")

    # ===== STEP 2: Combine with original features =====
    X_train_hybrid = np.hstack([X_train_scaled, X_train_transformer])
    X_test_hybrid = np.hstack([X_test_scaled, X_test_transformer])

    print(f"   Hybrid feature set: shape {X_train_hybrid.shape}")

    # ===== STEP 3: Train CatBoost on hybrid features =====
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

    all_transformer_models.append(transformer)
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

print(f"\nModel: Transformer + CatBoost Hybrid")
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
all_transformer_models[-1].save('models/model_transformer_final.h5')
print("✅ Saved: model_transformer_final.h5")

with open('models/model_catboost_final.pkl', 'wb') as f:
    pickle.dump(all_catboost_models[-1], f)
print("✅ Saved: model_catboost_final.pkl")

print("\n" + "=" * 70)
print("✨ TASK 5 COMPLETE!")
print("=" * 70)
print("\nNext: Compare all models and create final report (Task 6)")
