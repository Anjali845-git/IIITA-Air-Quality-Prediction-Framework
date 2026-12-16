"""Rank all ten same-day models and plot the comparison."""
import json

import matplotlib.pyplot as plt
import pandas as pd

NAMES = {"R²": "test_r2", "RMSE": "test_rmse", "MAE": "test_mae", "MAPE (%)": "test_mape"}


def main():
    with open("results/04_baseline_metrics.json") as f:
        metrics = json.load(f)
    with open("results/05_hybrid_model_metrics.json") as f:
        metrics["Transformer-CatBoost Hybrid"] = json.load(f)

    rows = []
    for model, m in metrics.items():
        row = {"Model": model, "Train R²": m["train_r2_mean"]}
        row.update({label: m[f"{key}_mean"] for label, key in NAMES.items()})
        row["R² std"] = m["test_r2_std"]
        rows.append(row)
    ranking = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
    ranking.insert(0, "Rank", ranking.index + 1)
    ranking.to_csv("results/06_model_ranking.csv", index=False)
    print(ranking.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, metric, note in [(axes[0], "R²", "higher is better"), (axes[1], "MAE", "lower is better")]:
        colors = ["#1f6f8b" if i == 0 else "#a9c5cf" for i in ranking.index]
        bars = ax.barh(ranking["Model"], ranking[metric], color=colors)
        ax.bar_label(bars, fmt="%.3f" if metric == "R²" else "%.2f", padding=3, fontsize=9)
        ax.set_title(f"{metric} ({note})", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.12)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig("figures/06_model_comparison.png", dpi=160)


if __name__ == "__main__":
    main()
