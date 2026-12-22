import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import TimeSeriesSplit

from src.evaluation.causal_signals import causal_change_score, align_asof

# =========================
# LOAD DATA
# =========================

unrest = pd.read_csv("data/processed/unrest_index.csv")
etas = pd.read_csv("data/processed/etas_output.csv")
dl = pd.read_csv("data/processed/dl_anomalies.csv")

unrest["time"] = pd.to_datetime(unrest["time"])
etas["time"] = pd.to_datetime(etas["time"])
dl["time"] = pd.to_datetime(dl["time"])

unrest = unrest.sort_values("time").reset_index(drop=True)

# =========================
# LABEL: future event within horizon (this is the TARGET, not a feature).
# Right-censored rows (label window extends past the catalog end) are
# excluded from training and metrics.
# =========================

window_days = 7
horizon = pd.Timedelta(days=window_days)
catalog_end = etas["time"].max()

event_times = etas[etas["magnitude"] >= 1.5]["time"]

def has_future_event(t):
    return np.any((event_times > t) & (event_times <= t + horizon))

unrest["event"] = unrest["time"].apply(has_future_event).astype(int)
unrest["censored"] = (unrest["time"] > catalog_end - horizon).astype(int)
print(f"Catalog end: {catalog_end} | right-censored rows excluded from fit/metrics: {int(unrest['censored'].sum())}")

# =========================
# MERGE SIGNALS with explicit alignment (merge_asof + coverage check)
# =========================

df, cov_dl = align_asof(unrest, dl, on="time", cols=["dl_is_anomaly"],
                        tolerance="7D", min_coverage=0.5)

# Causal changepoint proxy from the unrest series itself (expanding window only).
# The retrospective changepoint_output.csv is intentionally NOT used as a feature.
df["changepoint"] = causal_change_score(df["time"], df["unrest_index"]).values
print(f"Causal changepoint flags: {int(df['changepoint'].sum())} / {len(df)}")

# =========================
# CLASS BALANCE (on non-censored rows)
# =========================

usable = df[df["censored"] == 0]
print("\n=== CLASS DISTRIBUTION (non-censored) ===")
print(usable["event"].value_counts())

if usable["event"].sum() == 0:
    raise ValueError("No events in the usable (non-censored) series -> increase window_days or check timestamps")

# =========================
# CAUSAL TIME SPLIT (train 80% / test 20% by time), censored excluded
# =========================

TRAIN_FRAC = 0.8
split_idx = int(TRAIN_FRAC * len(df))
cutoff = df["time"].iloc[split_idx - 1]
train_mask = (df.index < split_idx) & (df["censored"] == 0)
test_mask = (df.index >= split_idx) & (df["censored"] == 0)

print(f"\nTrain/test cutoff (time): {cutoff}  (train={int(train_mask.sum())}, test={int(test_mask.sum())}, censored excluded={int(df['censored'].sum())})")

if df.loc[train_mask, "event"].sum() == 0 or df.loc[train_mask, "event"].sum() == int(train_mask.sum()):
    raise ValueError("Train split has a single class -> cannot fit LogisticRegression (check label coverage)")

# =========================
# FEATURES (normalized with TRAIN statistics only -> no look-ahead)
# =========================

X = df[["unrest_index", "dl_is_anomaly", "changepoint"]].copy()

mu = X.loc[train_mask, "unrest_index"].mean()
sd = X.loc[train_mask, "unrest_index"].std() + 1e-9
X["unrest_index"] = (X["unrest_index"] - mu) / sd

y = df["event"].values

# =========================
# MODEL: fit on TRAIN only
# =========================

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X[train_mask], y[train_mask])

# Full-model probabilities for ALL rows (operational output continuity)
df["p_event"] = model.predict_proba(X)[:, 1]

# Out-of-fold probabilities on TRAIN (for the calibrator, so calibration
# is not fit on optimistic in-sample probabilities)
n_splits = min(5, max(2, int(train_mask.sum()) // 20))
tscv = TimeSeriesSplit(n_splits=n_splits)
df["p_event_oof"] = np.nan
train_positions = np.where(train_mask)[0]
for fold, (tr, va) in enumerate(tscv.split(train_positions)):
    tr_idx = train_positions[tr]
    va_idx = train_positions[va]
    m = LogisticRegression(class_weight="balanced", max_iter=1000)
    m.fit(X.iloc[tr_idx], y[tr_idx])
    df.loc[df.index[va_idx], "p_event_oof"] = m.predict_proba(X.iloc[va_idx])[:, 1]
print(f"OOF probabilities generated on train with {n_splits} expanding folds "
      f"(notna={int(df['p_event_oof'].notna().sum())})")

# =========================
# RESULTS (metrics on TEST only, censored excluded -> out-of-sample)
# =========================

print("\n=== PROBABILISTIC MODEL (train fit, test metrics) ===")
print("Train event rate:", y[train_mask].mean())
if test_mask.sum() > 0:
    print("Test event rate:", y[test_mask].mean())
    print("Brier (test, out-of-sample):", brier_score_loss(y[test_mask], df.loc[test_mask, "p_event"]))

print("\nCoefficients (fit on train):")
for name, c in zip(X.columns, model.coef_[0]):
    print(name, round(c, 4))

print("\nRisk stats (all rows):")
print("Mean P(event):", df["p_event"].mean())
print("Max P(event):", df["p_event"].max())

# =========================
# HIGH RISK REGIME (threshold from TRAIN predictions only)
# =========================

thr = df.loc[train_mask, "p_event"].quantile(0.95)
high = df[df["p_event"] >= thr]

print("\nHigh-risk mean unrest:", high["unrest_index"].mean())
print("High-risk threshold (train 95th pct):", thr)

df[["time", "p_event", "p_event_oof"]].to_csv(
    "data/processed/probabilistic_risk_score.csv",
    index=False
)

print("\nSaved: probabilistic_risk_score.csv (columns: time, p_event, p_event_oof)")
