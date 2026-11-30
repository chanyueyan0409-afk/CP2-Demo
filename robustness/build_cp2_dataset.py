# =============================================================================
# CP2 dataset builder
# 1. Load the verified NVIDIA daily price data (the same file used in CP1, same period as the proposal)
# 2. Compute the extended set of technical indicators
# 3. Merge quarterly revenue and gross margin (lagged 30 days to prevent look-ahead) and derive fundamental features
# 4. Create the prediction target and write a model-ready dataset
#
# Run:       python build_cp2_dataset.py
# Requires:  pip install pandas numpy
#
# Note: prices cover the fixed period 2011-08-02 -> 2026-07-31, matching the sample period
# stated in the CP1 proposal. A fixed end date keeps the results reproducible; downloading the
# latest data on every run would change every result with the run date.
# =============================================================================

import pandas as pd
import numpy as np

SRC ="nvidia_real_data_with_revenue.csv"   # verified price data from CP1
OUT = "nvidia_cp2_dataset.csv"
LAG_DAYS = 30          # days after quarter end before figures are used (prevents look-ahead)

# -----------------------------------------------------------------------------
# 1. Load price data
# -----------------------------------------------------------------------------
df = pd.read_csv(SRC)
df["date"] = pd.to_datetime(df["date"])
df = df[["date", "open", "high", "low", "close", "volume"]]
df = df.sort_values("date").reset_index(drop=True)
print(f"Loaded {len(df)} trading days: {df['date'].min().date()} → {df['date'].max().date()}")

# -----------------------------------------------------------------------------
# 2. Technical indicators
# -----------------------------------------------------------------------------
c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

# --- Moving averages (as in CP1) ---
for w in (20, 50, 200):
    df[f"sma_{w}"] = c.rolling(w).mean()
# Price relative to its moving average (more stable in scale than the raw average)
for w in (20, 50, 200):
    df[f"price_to_sma{w}"] = c / df[f"sma_{w}"]

# --- RSI-14 (as in CP1) ---
delta = c.diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
df["rsi_14"] = 100 - (100 / (1 + gain / loss))

# --- MACD (new): difference of fast and slow EMAs, captures momentum turns ---
ema12 = c.ewm(span=12, adjust=False).mean()
ema26 = c.ewm(span=26, adjust=False).mean()
df["macd"] = ema12 - ema26
df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
df["macd_hist"] = df["macd"] - df["macd_signal"]

# --- ATR-14 (new): average true range, a volatility measure ---
tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
df["atr_14"] = tr.rolling(14).mean()
df["atr_pct"] = df["atr_14"] / c        # normalised, comparable across periods

# --- Realised volatility (new): 20-day standard deviation of returns, annualised ---
ret = c.pct_change()
df["daily_return"] = ret
df["volatility_20"] = ret.rolling(20).std() * np.sqrt(252)

# --- Volume features (new) ---
df["volume_ratio"] = v / v.rolling(20).mean()   # today's volume / 20-day average volume
df["volume_change"] = v.pct_change()

# --- Multi-horizon momentum (new): returns over different windows ---
for w in (5, 20, 60):
    df[f"momentum_{w}"] = c.pct_change(w)

# --- Bollinger band position (new): where the price sits within the band, 0 to 1 ---
bb_mid = c.rolling(20).mean()
bb_std = c.rolling(20).std()
df["bb_position"] = (c - (bb_mid - 2 * bb_std)) / (4 * bb_std)

# --- Lagged returns ---
df["ret_lag1"] = ret.shift(1)
df["ret_lag2"] = ret.shift(2)

# -----------------------------------------------------------------------------
# 3. Fundamentals: quarterly revenue (source: Macrotrends), effective only 30 days after quarter end
# -----------------------------------------------------------------------------
# Quarter-end date, revenue (US$ million, Macrotrends), gross margin (TTM %, Macrotrends)
quarterly = [
    ("2011-07-31", 1017, 49.29),
    ("2011-10-31", 1066, 50.7),
    ("2012-01-31", 953, 51.45),
    ("2012-04-30", 925, 51.38),
    ("2012-07-31", 1044, 51.43),
    ("2012-10-31", 1204, 51.65),
    ("2013-01-31", 1107, 52.03),
    ("2013-04-30", 955, 52.97),
    ("2013-07-31", 977, 53.92),
    ("2013-10-31", 1054, 54.61),
    ("2014-01-31", 1144, 54.92),
    ("2014-04-30", 1103, 55.0),
    ("2014-07-31", 1103, 55.09),
    ("2014-10-31", 1225, 55.04),
    ("2015-01-31", 1251, 55.51),
    ("2015-04-30", 1151, 55.98),
    ("2015-07-31", 1153, 55.71),
    ("2015-10-31", 1305, 55.99),
    ("2016-01-31", 1401, 56.11),
    ("2016-04-30", 1305, 56.33),
    ("2016-07-31", 1428, 57.01),
    ("2016-10-31", 2004, 57.84),
    ("2017-01-31", 2173, 58.8),
    ("2017-04-30", 1937, 59.16),
    ("2017-07-31", 2230, 59.18),
    ("2017-10-31", 2636, 59.31),
    ("2018-01-31", 2911, 59.93),
    ("2018-04-30", 3207, 61.36),
    ("2018-07-31", 3123, 62.41),
    ("2018-10-31", 3181, 62.51),
    ("2019-01-31", 2205, 61.21),
    ("2019-04-30", 2220, 59.64),
    ("2019-07-31", 2579, 58.57),
    ("2019-10-31", 3014, 59.49),
    ("2020-01-31", 3105, 61.99),
    ("2020-04-30", 3080, 63.47),
    ("2020-07-31", 3866, 62.84),
    ("2020-10-31", 4726, 62.62),
    ("2021-01-31", 5003, 62.34),
    ("2021-04-30", 5661, 62.43),
    ("2021-07-31", 6507, 63.76),
    ("2021-10-31", 7103, 64.4),
    ("2022-01-31", 7643, 64.93),
    ("2022-04-30", 8288, 65.26),
    ("2022-07-31", 6704, 60.45),
    ("2022-10-31", 5931, 57.84),
    ("2023-01-31", 6051, 56.93),
    ("2023-04-30", 7192, 56.31),
    ("2023-07-31", 13507, 64.62),
    ("2023-10-31", 18120, 69.85),
    ("2024-01-31", 22103, 72.72),
    ("2024-04-30", 26044, 75.29),
    ("2024-07-31", 30040, 75.98),
    ("2024-10-31", 35082, 75.86),
    ("2025-01-31", 39331, 74.99),
    ("2025-04-30", 44062, 70.11),
    ("2025-07-31", 46743, 69.85),
    ("2025-10-31", 57006, 70.05),
    ("2026-01-31", 68127, 71.07),
    ("2026-04-30", 81615, 74.15),
]
q = pd.DataFrame(quarterly, columns=["quarter_end", "revenue", "gross_margin"])
q["quarter_end"] = pd.to_datetime(q["quarter_end"])

# --- Derived fundamental features (computed at quarterly level, then carried to daily rows) ---
# Note: the raw revenue level is not used as a feature. It grew about 27-fold over the sample
# (from about 1,155M to about 31,729M), so a model trained on early folds would face values far
# outside its training range in later folds: extrapolation rather than prediction. Growth rates
# are used instead because they are stationary and comparable over time. Gross margin varies only
# mildly (about 1.3-fold) and is used directly.
q["rev_qoq"] = q["revenue"].pct_change()        # revenue growth vs previous quarter
q["rev_yoy"] = q["revenue"].pct_change(4)       # revenue growth vs 4 quarters earlier
q["gm_change"] = q["gross_margin"].diff()       # quarterly change in gross margin (pp)
q["gm_yoy"] = q["gross_margin"].diff(4)         # year-on-year change in gross margin (pp)

# Becomes 'publicly available' only after a 30-day lag
# Variant: each quarter becomes available on the calendar day after NVIDIA actually released it
# (releases come after the market close, so the first trading day that can use it is the next one).
rel = pd.read_csv("release_dates.csv", parse_dates=["quarter_end", "release_date"])
assert len(rel) == len(q) and (rel["quarter_end"].values == q["quarter_end"].values).all()
q["available_date"] = rel["release_date"].values + pd.Timedelta(days=1)
q = q.sort_values("available_date")

df = pd.merge_asof(
    df.sort_values("date"),
    q[["available_date", "revenue", "rev_qoq", "rev_yoy",
       "gross_margin", "gm_change", "gm_yoy"]],
    left_on="date", right_on="available_date", direction="backward")

# Days since the last earnings release (suggested by Prof Lau)
df["days_since_earnings"] = (df["date"] - df["available_date"]).dt.days
df = df.drop(columns=["available_date"]).rename(columns={"revenue": "quarterly_revenue"})
# quarterly_revenue is kept in the output for reference and plotting, but is not a model feature (see FUND)

# -----------------------------------------------------------------------------
# 4. Target: 1 if tomorrow's close is higher than today's
# -----------------------------------------------------------------------------
df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
df = df.iloc[:-1]          # the last day has no 'tomorrow'; drop it

# -----------------------------------------------------------------------------
# 5. Output and checks
# -----------------------------------------------------------------------------
# --- Final technical feature set ---
# Highly collinear columns were removed (CP1 feedback flagged pairs above 0.8):
#   price_to_sma20 / sma50 / rsi_14  -> overlap heavily with bb_position; keep bb_position
#   macd / macd_signal               -> r = 0.95 with each other; keep only their difference macd_hist
#   volatility_20                    -> r = 0.84 with atr_pct; keep atr_pct
#   momentum_20 / momentum_60        -> overlap with other trend columns; keep momentum_5
# After pruning, the largest pairwise correlation is 0.73; no pair exceeds 0.8.
TECH = ["bb_position",      # position within the 20-day Bollinger band (short-term overbought/oversold)
        "price_to_sma200",  # price relative to the 200-day average (long-term trend)
        "macd_hist",        # MACD histogram (momentum turns)
        "atr_pct",          # normalised average true range (volatility)
        "volume_ratio",     # today's volume / 20-day average volume
        "volume_change",    # daily change in volume
        "momentum_5",       # 5-day return (short-term momentum)
        "ret_lag1",         # previous day's return
        "ret_lag2"]         # return two days earlier
# --- Final fundamental feature set ---
# Removed: quarterly_revenue (raw level, non-stationary, see above)
#          rev_growth_streak (r = 0.90 with raw revenue, also trending)
#          EPS (Macrotrends split-adjusted values have only two decimals; the 22 quarters of 2011-2016
#               take only three distinct values, 0 / 0.01 / 0.02, too coarse to carry information)
# After pruning, the largest pairwise correlation is 0.74; no pair exceeds 0.8.
FUND = ["rev_qoq",             # revenue growth vs previous quarter
        "rev_yoy",             # revenue growth vs 4 quarters earlier
        "gross_margin",        # gross margin (TTM %)
        "gm_change",           # quarterly change in gross margin
        "gm_yoy",              # year-on-year change in gross margin
        "days_since_earnings"] # days since last earnings release

df.to_csv(OUT, index=False)

core = df.dropna(subset=TECH + FUND)
print(f"\nOutput: {OUT}")
print(f"Total rows: {len(df)}")
print(f"Model-ready rows: {len(core)}  ({core['date'].min().date()} → {core['date'].max().date()})")
print(f"Technical features: {len(TECH)}    Fundamental features: {len(FUND)}")
print(f"Class balance: up {core['target'].mean()*100:.1f}% / down {(1-core['target'].mean())*100:.1f}%")
print("\nCorrelation of each feature with the target:")
corr = core[TECH + FUND + ["target"]].corr()["target"].drop("target")
print(corr.reindex(corr.abs().sort_values(ascending=False).index).round(4).to_string())

# Collinearity check: CP1 feedback flagged technical indicators correlated above 0.8
import itertools
ALLF = TECH + FUND
cm = core[ALLF].corr().abs()
pairs = [(a, b, cm.loc[a, b]) for a, b in itertools.combinations(ALLF, 2)]
worst = max(pairs, key=lambda x: x[2])
over = [p for p in pairs if p[2] > 0.8]
print(f"\nCollinearity check, all features: max |r| = {worst[2]:.2f} ({worst[0]} ~ {worst[1]})")
print(f"Pairs above 0.8: {len(over)}" + ("  <- should be 0" if over else "  ✓"))
