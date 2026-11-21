"""Result figures for CP2 Chapter 4, in the same visual style as the CP1 figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "axes.edgecolor": "#666666", "axes.labelcolor": "#333333",
    "text.color": "#333333", "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.6,
    "figure.dpi": 200,
})
NAVY, BLUE, GREEN, RED, ORANGE, GREY = ("#1F3864", "#4472C4", "#2E7D32",
                                        "#C00000", "#ED7D31", "#808080")
SET_COLOR = {"Technical": BLUE, "Fundamental": ORANGE, "Combined": GREEN}
MODELS = ["Logistic Regression", "XGBoost", "LSTM"]
SETS = ["Technical", "Fundamental", "Combined"]

folds = pd.read_csv("results_all_folds.csv")
summary = pd.read_csv("results_summary.csv")
base = folds[folds["model"] == "Baseline (always up)"]["macro_f1"].mean()

# =====================================================================
# FIG 4.1 — macro-F1 per fold, one panel per model
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), sharey=True)
for ax, m in zip(axes, MODELS):
    for s in SETS:
        sub = folds[(folds["model"] == m) & (folds["feature_set"] == s)].sort_values("fold")
        ax.plot(sub["fold"], sub["macro_f1"], marker="o", ms=4.5, lw=1.6,
                color=SET_COLOR[s], label=s)
    ax.axhline(base, color=RED, ls="--", lw=1.1)
    ax.set_title(m, fontsize=10.5, color=NAVY, fontweight="bold")
    ax.set_xlabel("Walk-forward fold", fontsize=9.5)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.tick_params(labelsize=9)
axes[0].set_ylabel("Macro-F1", fontsize=10)
handles = [plt.Line2D([], [], color=SET_COLOR[s], marker="o", ms=4.5, lw=1.6,
                      label=s) for s in SETS]
handles.append(plt.Line2D([], [], color=RED, ls="--", lw=1.1,
                          label=f"Always-up baseline ({base:.3f})"))
fig.legend(handles=handles, fontsize=8.8, frameon=False, ncol=4,
           loc="lower center", bbox_to_anchor=(0.5, -0.1))
fig.suptitle("Macro-F1 by walk-forward fold, model and feature set",
             fontsize=12, color=NAVY, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("Figure_4_1_fold_performance.png", bbox_inches="tight")
plt.close()

# =====================================================================
# FIG 4.2 — pooled macro-F1 with bootstrap intervals
# =====================================================================
fig, ax = plt.subplots(figsize=(8.8, 4.2))
w, xs, labels = 0.26, [], []
for i, m in enumerate(MODELS):
    for j, s in enumerate(SETS):
        r = summary[(summary["model"] == m) & (summary["feature_set"] == s)].iloc[0]
        x = i + (j - 1) * w
        ax.bar(x, r["pooled_macro_f1"], width=w * 0.92, color=SET_COLOR[s],
               edgecolor="white", linewidth=0.6)
        ax.errorbar(x, r["pooled_macro_f1"],
                    yerr=[[r["pooled_macro_f1"] - r["ci_low"]],
                          [r["ci_high"] - r["pooled_macro_f1"]]],
                    fmt="none", ecolor="#333333", elinewidth=1.1, capsize=3.5)
        ax.text(x, r["ci_high"] + 0.006, f"{r['pooled_macro_f1']:.3f}",
                ha="center", fontsize=7.6)
    xs.append(i); labels.append(m)
ax.axhline(base, color=RED, ls="--", lw=1.2)
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("Pooled macro-F1", fontsize=10)
ax.set_ylim(0, max(summary["ci_high"]) * 1.22)
ax.grid(axis="x", visible=False)
ax.legend(handles=[Patch(color=SET_COLOR[s], label=s) for s in SETS]
                  + [plt.Line2D([], [], color=RED, ls="--", lw=1.2,
                                label=f"Always-up baseline ({base:.3f})")],
          fontsize=9, frameon=False, ncol=4, loc="upper center",
          bbox_to_anchor=(0.5, 1.13))
ax.set_title("Pooled macro-F1 with 95 per cent block-bootstrap intervals",
             fontsize=12, color=NAVY, fontweight="bold", pad=26)
plt.tight_layout()
plt.savefig("Figure_4_2_pooled_performance.png", bbox_inches="tight")
plt.close()

# =====================================================================
# FIG 4.3 — feature importance, combined set
# =====================================================================
try:
    NICE = {
        "bb_position": "Bollinger band position", "price_to_sma200": "Price / SMA-200",
        "macd_hist": "MACD histogram", "atr_pct": "ATR (normalised)",
        "volume_ratio": "Volume ratio", "volume_change": "Volume change",
        "momentum_5": "Momentum, 5 days", "ret_lag1": "Return t-1",
        "ret_lag2": "Return t-2", "rev_qoq": "Revenue growth, QoQ",
        "rev_yoy": "Revenue growth, YoY", "gross_margin": "Gross margin",
        "gm_change": "Gross margin change, QoQ", "gm_yoy": "Gross margin change, YoY",
        "days_since_earnings": "Days since earnings",
    }
    imp = pd.read_csv("results_importance.csv").sort_values("xgb_importance")
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    colors = [BLUE if b == "Technical" else ORANGE for b in imp["block"]]
    ax.barh([NICE.get(f, f) for f in imp["feature"]], imp["xgb_importance"],
            color=colors, height=0.66)
    uniform = 1.0 / len(imp)
    ax.axvline(uniform, color=GREY, ls=":", lw=1.3)
    ax.text(uniform - 0.0015, len(imp) - 0.35,
            f"equal importance (1/{len(imp)} = {uniform:.3f})",
            fontsize=8, color="#555555", va="top", ha="right")
    for y, v in enumerate(imp["xgb_importance"]):
        ax.text(v + 0.0015, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, imp["xgb_importance"].max() * 1.22)
    ax.set_xlabel("Mean XGBoost gain importance (combined feature set, five folds)",
                  fontsize=10)
    ax.tick_params(labelsize=9)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=BLUE, label="Technical"),
                       Patch(color=ORANGE, label="Fundamental")],
              fontsize=9, frameon=False, ncol=2,
              loc="lower center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("Feature importance in the combined model",
                 fontsize=12, color=NAVY, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig("Figure_4_3_feature_importance.png", bbox_inches="tight")
    plt.close()
except FileNotFoundError:
    print("skipped Figure 4.3 (importance results not present)")

# =====================================================================
# FIG 4.4 — how often each model predicts "up" against the actual rate
# =====================================================================
actual_up = folds[folds["model"] == "Baseline (always up)"]["accuracy"].mean()
fig, ax = plt.subplots(figsize=(8.8, 3.8))
x = np.arange(len(MODELS) * len(SETS))
vals = [summary[(summary["model"] == m) & (summary["feature_set"] == s)]
        ["pred_up_rate"].iloc[0] for m in MODELS for s in SETS]
cols = [SET_COLOR[s] for m in MODELS for s in SETS]
names = [f"{m.split()[0]}\n{s}" for m in MODELS for s in SETS]
ax.bar(x, vals, color=cols, width=0.66, edgecolor="white", linewidth=0.6)
ax.axhline(actual_up, color=RED, ls="--", lw=1.2)
ax.text(-0.45, 1.19, f"Dashed line: actual up rate on the test folds ({actual_up:.3f})",
        fontsize=8.6, color=RED, ha="left", va="top")
for xi, v in zip(x, vals):
    ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.3)
ax.set_ylabel("Share of test days predicted up", fontsize=10)
ax.set_ylim(0, 1.22)
ax.grid(axis="x", visible=False)
ax.set_title("Prediction balance: how often each configuration predicts an increase",
             fontsize=12, color=NAVY, fontweight="bold", pad=10)
plt.tight_layout()
plt.savefig("Figure_4_4_prediction_balance.png", bbox_inches="tight")
plt.close()

print("figures written")
