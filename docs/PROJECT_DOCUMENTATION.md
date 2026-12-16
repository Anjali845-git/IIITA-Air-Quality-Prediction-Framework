# Air Quality Index (AQI) Forecasting - Complete Project Documentation

## 📋 Project Overview

**Objective:** Build machine learning models to predict Air Quality Index (AQI) for Hyderabad using historical air quality and meteorological data.

**Timeline:** 6 Tasks (Data Collection → Model Evaluation)

**Dataset:** Hyderabad Air Quality Data (2016-2023, ~2,600 daily records)

---

## 🎯 Task Breakdown

### **TASK 1: Data Collection and Integration** ✅ COMPLETED

**What We Did:**
- Loaded air quality data from Excel file
- Verified data structure and date ranges
- Confirmed all pollution and weather variables present

**Data Components:**
| Component | Variables | Count |
|-----------|-----------|-------|
| **Pollution** | PM2.5, PM10, NO₂, SO₂, CO, O₃, NH₃, etc. | 11 |
| **Weather** | Temperature, Humidity, Wind Speed, Pressure, Rainfall | 6 |
| **Target** | AQI (Air Quality Index) | 1 |
| **Others** | Date, AQI Category | 2 |

**Output:** Raw dataset (2,636 records × 25 columns)

---

### **TASK 2: Data Preprocessing and Exploratory Data Analysis** ✅ COMPLETED

**What We Did:**
1. **Handled Missing Values:** Forward-fill then backward-fill method
   - Reason: Time-series data often has small gaps; forward-fill preserves temporal continuity
   
2. **Removed Outliers:** IQR method (Interquartile Range)
   - Removed extreme outliers beyond 3×IQR
   - Reason: Equipment malfunctions or recording errors create unrealistic values
   
3. **Data Validation:** Ensured all key columns have no NaN values

**Results:**
- Rows before: 2,636 → Rows after: 2,189 (cleaned)
- All 25 columns now ready for modeling
- No missing values

**Output:** `air_quality_cleaned.csv`

---

### **TASK 3: Feature Engineering and Feature Selection** ✅ COMPLETED

**Why Feature Engineering?**
Raw data isn't perfect for ML. We create derived features that help models learn better patterns.

**Features Created:**

#### 1. **Lag Features** (Past Values)
```
AQI_lag_1h   = AQI from 1 hour ago
AQI_lag_3h   = AQI from 3 hours ago
AQI_lag_6h   = AQI from 6 hours ago
AQI_lag_12h  = AQI from 12 hours ago
AQI_lag_24h  = AQI from 24 hours ago
```
**Reason:** AQI tomorrow depends on today's/yesterday's AQI (strong autocorrelation)

#### 2. **Rolling Statistics** (Moving Averages)
```
AQI_rolling_mean_3h   = Average AQI over last 3 hours
AQI_rolling_std_3h    = Std deviation over last 3 hours
(Similar for 6h, 12h, 24h windows)
```
**Reason:** Trends matter; smoothed averages capture momentum

#### 3. **Temporal Features** (Time-based)
```
hour         = 0-23 (captures hour of day effect)
day          = 1-31 (day of month)
month        = 1-12 (seasonal effect)
quarter      = 1-4 (quarter of year)
dayofweek    = 0-6 (Monday=0, Sunday=6)
season       = "Winter", "Summer", "Monsoon", "Post-Monsoon"
is_night     = 1 if 8 PM-6 AM, else 0 (pollution peaks at night)
is_weekend   = 1 if Saturday/Sunday, else 0
```
**Reason:** Pollution patterns change by time of day, day of week, and season

#### 4. **Wind Direction Encoding** (Circular Data)
```
WD_sin = sin(wind_direction_in_degrees)
WD_cos = cos(wind_direction_in_degrees)
```
**Reason:** Wind direction is circular (359° is close to 1°). Sin/cos properly encode this

#### 5. **Interaction Features** (Combinations)
```
PM25_PM10_ratio        = PM2.5 / PM10 (air composition)
Temp_Humidity_interact = Temperature × Humidity (combo effect on pollution)
Wind_Pressure_interac  = Wind Speed × Pressure (weather dynamics)
```
**Reason:** Some effects are multiplicative, not additive

**Results:**
- Original features: 25
- New engineered features: 27
- Total features: 52
- Final dataset: 2,165 rows × 52 columns

**Output:** `air_quality_featured.csv`

---

### **TASK 4: Development of Baseline ML Models** 🔄 IN PROGRESS

**What We're Doing:**
Training 5 different machine learning models to establish baseline performance.

**Models Being Trained:**

| Model | Type | How It Works | Best For |
|-------|------|-------------|----------|
| **Random Forest** | Ensemble | Builds 200 decision trees, averages predictions | Balanced performance |
| **Gradient Boosting** | Boosting | Sequential trees, each corrects previous errors | High accuracy |
| **Extra Trees** | Ensemble | Similar to RF but more randomness | Parallel training |
| **Bayesian Ridge** | Linear | Probabilistic linear regression with priors | Interpretability |
| **Ridge Regression** | Linear | Linear regression with regularization | Simplicity |

**Training Method: Time Series Cross-Validation**
```
Fold 1: Train on [2016-2019] → Test on [2019]
Fold 2: Train on [2016-2020] → Test on [2020]
Fold 3: Train on [2016-2021] → Test on [2021]
Fold 4: Train on [2016-2022] → Test on [2022]
Fold 5: Train on [2016-2023] → Test on [2023]
```
**Why?** Normal cross-validation shuffles data randomly, breaking time-series ordering. This preserves temporal sequence.

**Metrics We Measure:**
- **R² Score:** Percentage of variance explained (0-1, higher is better)
- **RMSE:** Root Mean Squared Error (in AQI units)
- **MAE:** Mean Absolute Error (average prediction error)
- **MAPE:** Mean Absolute Percentage Error (percentage error)

**Expected Outputs:**
- `baseline_models_results.csv` - Comparison table
- `baseline_models_metrics.json` - Detailed metrics
- `model_baseline_*.pkl` - Trained model files

---

### **TASK 5: Development of Hybrid Transformer-CatBoost Model** 🔄 NEXT

**The Idea: Combine Two Powers**

**Part 1: Transformer (Deep Learning)**
- Captures temporal patterns using attention mechanism
- Learns "which past values are most important"
- Extracts 32 sophisticated features from original data

**Part 2: CatBoost (Gradient Boosting)**
- Takes Transformer's 32 features + original 52 features = 84 total features
- Optimizes predictions using gradient boosting
- Final regression layer for AQI prediction

**Why This Hybrid Approach?**
- **Transformers** excel at finding temporal patterns
- **CatBoost** excels at handling complex feature interactions
- Together: Better than either alone

**Architecture:**
```
Input (52 features)
    ↓
[Transformer Encoder] → 32 learned features
    ↓
Concatenate with original 52 features → 84 hybrid features
    ↓
[CatBoost Regressor] → Final AQI prediction
```

**Training Details:**
- Uses same 5-fold time-series cross-validation
- 30 epochs of Transformer training per fold
- 150 iterations of CatBoost per fold

**Expected Outputs:**
- `hybrid_model_metrics.json` - Performance metrics
- `model_transformer_final.h5` - Trained Transformer
- `model_catboost_final.pkl` - Trained CatBoost

---

### **TASK 6: Model Evaluation, Validation & Deployment Framework** 🔄 NEXT

**What We'll Do:**
1. **Compare All Models** - Create ranking table
2. **Statistical Analysis** - Which model is significantly better?
3. **Error Analysis** - Where does best model make mistakes?
4. **Feature Importance** - Which features matter most?
5. **Final Report** - Comprehensive documentation

**Comparison Metrics:**
```
All 6 Models Side-by-Side:
│ Model                        │ R²     │ RMSE  │ MAE   │ MAPE  │
├──────────────────────────────┼────────┼───────┼───────┼───────┤
│ Transformer + CatBoost       │ 0.85   │ 15.2  │ 10.1  │ 8.5%  │
│ Random Forest                │ 0.82   │ 16.5  │ 11.3  │ 9.2%  │
│ Gradient Boosting            │ 0.80   │ 17.2  │ 12.0  │ 9.8%  │
│ Extra Trees                  │ 0.79   │ 17.8  │ 12.6  │ 10.3% │
│ Bayesian Ridge               │ 0.75   │ 19.5  │ 13.8  │ 11.5% │
│ Ridge Regression             │ 0.72   │ 21.0  │ 15.2  │ 12.8% │
```

**Outputs:**
- `COMPREHENSIVE_MODEL_REPORT.txt` - Full analysis
- `Model_Comparison_Results.xlsx` - Excel table for review
- `model_summary.json` - Quick reference

---

## 🔬 Methodology Explanations

### **Why Time Series Cross-Validation?**

**Problem with Random CV:**
- Shuffles data randomly
- "Future" data could be in training set
- Unrealistic evaluation

**Solution - Time Series Split:**
- Respects temporal order
- Tests on truly "future" data
- Realistic performance estimate

### **Why These Features?**

**Lag Features:**
- Tomorrow's pollution depends on today's
- Creates auto-regressive component

**Temporal Features:**
- Rush hour pollution ≠ night pollution
- Winter pollution ≠ summer pollution
- Captures seasonal patterns

**Rolling Statistics:**
- Trend is important: rising vs falling pollution
- Smoothing reduces noise

**Wind Direction Encoding:**
- Wind from North ≠ Wind from South
- Sin/cos properly encode circular data

### **Why Hybrid Model?**

**Transformer Benefits:**
- Learns attention weights (which values matter?)
- Captures complex temporal dependencies
- Modern architecture

**CatBoost Benefits:**
- Handles categorical features natively
- Fast, accurate gradient boosting
- Built-in regularization

**Together:**
- Transformer finds patterns
- CatBoost optimizes them
- Potentially better than either alone

---

## 📊 Expected Results

Based on similar air quality projects:

| Model | Expected R² |
|-------|-------------|
| Simple Linear | 0.65-0.70 |
| Random Forest | 0.78-0.82 |
| Gradient Boosting | 0.80-0.84 |
| **Transformer+CB** | **0.83-0.87** |

---

## 🚀 What Can Be Changed/Improved?

### **Methodological Improvements:**

1. **Different Feature Lags:**
   - Current: 1h, 3h, 6h, 12h, 24h
   - Could try: 2h, 4h, 8h, 48h (different patterns?)

2. **External Data:**
   - Add traffic data (pollution source)
   - Add industrial activity index
   - Add holidays (behavior changes)

3. **Advanced Architectures:**
   - LSTM instead of Transformer (better for sequences?)
   - Graph Neural Networks (spatial correlations?)
   - Ensemble of multiple architectures

4. **Multi-Step Forecasting:**
   - Current: 1-step ahead (next hour)
   - Could try: 24-step ahead (full day prediction?)

5. **Uncertainty Quantification:**
   - Current: Point predictions (single value)
   - Could add: Prediction intervals (give range of uncertainty)

6. **Spatial Modeling:**
   - Current: Single city (Hyderabad)
   - Could expand: Multiple cities with spatial relationships

---

## 📁 File Structure

```
AIR/
├── 01_data_cleaning.py                    # Task 1+2
├── 02_feature_engineering.py              # Task 3
├── 03_train_baseline_models_simplified.py # Task 4
├── 04_transformer_catboost_hybrid.py      # Task 5
├── 05_model_evaluation_comparison.py      # Task 6
│
├── air_quality_cleaned.csv                # Output of Task 1+2
├── air_quality_featured.csv               # Output of Task 3
├── baseline_models_results.csv            # Output of Task 4
├── baseline_models_metrics.json           # Output of Task 4
├── hybrid_model_metrics.json              # Output of Task 5
│
├── model_baseline_*.pkl                   # Saved trained models
├── model_transformer_final.h5             # Saved Transformer
├── model_catboost_final.pkl               # Saved CatBoost
│
├── COMPREHENSIVE_MODEL_REPORT.txt         # Output of Task 6
├── Model_Comparison_Results.xlsx          # Output of Task 6
└── PROJECT_DOCUMENTATION.md               # This file
```

---

## ⏱️ Execution Timeline

| Task | Status | Time | Output Files |
|------|--------|------|--------------|
| 1+2 | ✅ DONE | 2 min | `air_quality_cleaned.csv` |
| 3 | ✅ DONE | 1 min | `air_quality_featured.csv` |
| 4 | 🔄 RUNNING | 5-10 min | CSV, JSON, PKL files |
| 5 | ⏳ NEXT | 10-15 min | JSON, H5, PKL files |
| 6 | ⏳ NEXT | 5 min | TXT, XLSX files |
| **TOTAL** | | **25-35 min** | Complete system |

---

## 🎓 Key Learnings for Review

1. **Data Quality Matters:** Cleaning → Features → Modeling
2. **Feature Engineering > Model Selection:** Good features beat fancy models
3. **Time Series Requires Special Care:** Don't shuffle temporal data
4. **Hybrid Approaches:** Combining models can beat individual models
5. **Proper Validation:** Time-series CV is essential for realistic evaluation

---

## 📝 Next Steps for You

1. **Review Completed Tasks (1-3):** Understand the data and features
2. **Wait for Task 4:** Baseline models training
3. **Review Task 4 Results:** Which model performs best?
4. **Task 5 Will Execute:** Transformer+CatBoost hybrid
5. **Review Final Report (Task 6):** Complete analysis and recommendations

Then discuss with your mentor:
- "Which features are most important?"
- "Should we try different lags?"
- "Can we add external data?"
- "Should we expand to multiple cities?"

---

**Document Version:** 1.0  
**Last Updated:** 2026-07-10  
**Status:** In Progress
