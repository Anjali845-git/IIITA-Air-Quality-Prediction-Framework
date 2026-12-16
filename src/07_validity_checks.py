"""How much of the same-day score comes from leakage, and does ML beat the AQI formula?

Every setup is scored on the same TimeSeriesSplit test days:
1. CPCB formula: AQI computed from PM2.5 and PM10 only, no training.
2. Extra Trees exactly as trained in 04_train_models.py.
3. Extra Trees with rolling features rebuilt from previous days only.
"""
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from aqi import particulate_aqi

WINDOWS = [3, 6, 12, 24]


def past_only_rolling(X, dates, clean):
    """Replace rolling features with versions that exclude the current day's AQI."""
    X = X.copy()
    past = clean.set_index("Date")["AQI"].sort_index().shift(1)
    for w in WINDOWS:
        X[f"AQI_rolling_mean_{w}h"] = dates.map(past.rolling(w).mean())
        X[f"AQI_rolling_std_{w}h"] = dates.map(past.rolling(w).std())
    return X


def score(predict, X, y):
    folds = []
    for train, test in TimeSeriesSplit(n_splits=5).split(X):
        pred = predict(train, test)
        folds.append((r2_score(y[test], pred), mean_squared_error(y[test], pred) ** 0.5,
                      mean_absolute_error(y[test], pred)))
    return pd.DataFrame(folds, columns=["R²", "RMSE", "MAE"]).mean()


def main():
    df = pd.read_csv("data/processed/air_quality_featured.csv", parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    clean = pd.read_csv("data/processed/air_quality_cleaned.csv", parse_dates=["Date"])
    y = df["AQI"]
    X = df.drop(columns=["AQI", "AQI Category", "Date", "season"])
    X_past = past_only_rolling(X, df["Date"], clean)
    ok = X_past.notna().all(axis=1)  # the earliest day lacks a full 24-day history
    X, X_past, y = (d[ok].reset_index(drop=True) for d in (X, X_past, y))
    formula = particulate_aqi(X["PM2.5 (ug/m3)"], X["PM10 (ug/m3)"])

    def extra_trees(features):
        def predict(train, test):
            model = ExtraTreesRegressor(n_estimators=200, max_depth=25, min_samples_split=5,
                                        random_state=42, n_jobs=-1)
            return model.fit(features.iloc[train], y[train]).predict(features.iloc[test])
        return predict

    table = pd.DataFrame({
        "CPCB formula (PM2.5 and PM10 only, no ML)": score(lambda _, test: formula[test], X, y),
        "Extra Trees, original features": score(extra_trees(X), X, y),
        "Extra Trees, rolling features from past days only": score(extra_trees(X_past), X_past, y),
    }).T.rename_axis("Setup").reset_index()
    table.to_csv("results/07_validity_checks.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
