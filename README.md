# NVIDIA Next-Day Direction: Technical vs Fundamental Features

Capstone Project 2, BSc (Hons) Data Analytics, Sunway University
Student: Chan Yue Yan · Supervisor: Prof. Lau Sian Lun

**Live demo:** https://chanyueyan0409-afk.github.io/CP2-Demo/

The study asks whether company fundamentals (quarterly revenue and gross margin) help to predict the next-day direction of NVIDIA's share price, compared with technical indicators alone, when models are evaluated without look-ahead.

## Design

- Data: daily NVIDIA prices (Aug 2011 – Jul 2026) and 60 quarters of revenue and gross margin. Each quarter's figures enter the data only 30 days after the quarter ends.
- Features: 9 technical and 6 fundamental, in three sets (technical, fundamental, combined). No pair of features correlates above 0.8.
- Models: Logistic Regression, XGBoost and LSTM (main comparison, 9 setups). Random Forest and SVM were run afterwards as a supplementary robustness check.
- Validation: expanding-window walk-forward, 5 folds of 300 test days, 1-day embargo, scaler fitted and hyper-parameters tuned on training data only.
- Metrics: macro-F1, accuracy and ROC-AUC, compared with always predicting "up" (53.8% of test days).

## Main results

- XGBoost on combined features ranks up days slightly above chance: ROC-AUC 0.542 (95% block-bootstrap CI 0.515–0.571), significant after a Bonferroni correction in the main analysis but not in two robustness checks (ten test windows: 0.534; actual release dates: 0.527).
- No setup is more accurate than always predicting "up".
- Adding fundamentals gives no reliable improvement: +0.024 macro-F1 for XGBoost in the main analysis (p = 0.062), +0.011 with ten test windows and 0.000 with actual release dates; the other models do worse.

## Repository contents

| Path | Contents |
|---|---|
| `index.html` | Interactive demo (single self-contained file) |
| `code/` | Python scripts: dataset build, walk-forward experiments, statistics, figures |
| `data/` | Source price/revenue data and the model-ready dataset |
| `results/` | Per-fold results, summary tables, statistical tests and per-day predictions |
| `figures/` | Chapter 4 figures |
| `robustness/` | Ten-window and actual-release-date checks: scripts, the 60 release dates with sources, and summaries |

## Reproducing

```bash
pip install pandas numpy scikit-learn xgboost scipy matplotlib tensorflow
cp data/*.csv code/ && cd code
python build_cp2_dataset.py      # builds nvidia_cp2_dataset.csv
python run_classical.py          # Logistic Regression and XGBoost
python run_lstm.py               # LSTM (three seeds)
python analyze.py                # statistical tests
python analyze_accuracy_auc.py   # accuracy vs majority class, ROC-AUC intervals
python run_supplementary.py      # Random Forest and SVM robustness check
python analyze_supp.py
```

The two robustness checks are in `robustness/`: `release_dates.csv` lists each quarter's actual release date and source, and `build_cp2_dataset.py` there rebuilds the dataset with those dates.

This is an academic study of historical data. It is not investment advice.
