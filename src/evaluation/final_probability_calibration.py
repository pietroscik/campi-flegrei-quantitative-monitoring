import pandas as pd
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

# =========================
# LOAD PREDICTIONS
# =========================

df = pd.read_csv("data/processed/probabilistic_risk_score.csv")
df["time"] = pd.to_datetime(df["time"])

etas = pd.read_csv("data/processed/etas_output.csv")
etas["time"] = pd.to_datetime(etas["time"])

# =========================
# GROUND TRUTH (7-day horizon)
# (etichetta = target di previsione; non e' una feature)
# =========================

event_times = etas[etas["magnitude"] >= 1.5]["time"]

def label_event(t):
    return np.any((event_times > t) & (event_times <= t + pd.Timedelta(days=7)))

df["event"] = df["time"].apply(label_event).astype(int)
df = df.sort_values("time").reset_index(drop=True)

# =========================
# CAUSAL TIME SPLIT (same 80/20 as the risk model)
# =========================

TRAIN_FRAC = 0.8
split_idx = int(TRAIN_FRAC * len(df))
train_mask = df.index < split_idx
test_mask = ~train_mask
print(f"Calibration train/test cutoff (time): {df['time'].iloc[split_idx - 1]} "
      f"(train={train_mask.sum()}, test={test_mask.sum()})")

# =========================
# RAW PROBABILITY
# =========================

p_raw = df["p_event"].values
y = df["event"].values

# =========================
# ISOTONIC CALIBRATION (fit on TRAIN only -> no in-sample calibration)
# =========================

iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(p_raw[train_mask], y[train_mask])

df["p_calibrated"] = iso.transform(p_raw)

# =========================
# METRICS BEFORE / AFTER (computed on TEST only -> out-of-sample)
# =========================

if test_mask.sum() > 0:
    brier_raw = brier_score_loss(y[test_mask], p_raw[test_mask])
    brier_cal = brier_score_loss(y[test_mask], df.loc[test_mask, "p_calibrated"])
else:
    brier_raw = brier_cal = float("nan")

print("\n=== FINAL CALIBRATION (test-only metrics) ===")
print("Brier raw (test):", brier_raw)
print("Brier calibrated (test):", brier_cal)

# =========================
# DISTRIBUTION SHIFT
# =========================

print("\n=== DISTRIBUTION SHIFT ===")
print("Mean raw prob:", p_raw.mean())
print("Mean calibrated prob:", df["p_calibrated"].mean())
print("Observed event rate:", y.mean())

# =========================
# HIGH RISK CHECK (threshold from TRAIN only)
# =========================

thr = np.quantile(df.loc[train_mask, "p_calibrated"], 0.95)
high = df[df["p_calibrated"] >= thr]

print("\n=== HIGH RISK REGIME ===")
print("High-risk event rate (all rows):", high["event"].mean())
print("High-risk mean raw:", high["p_event"].mean())
print("High-risk threshold (train 95th pct):", thr)

# =========================
# SAVE OUTPUT
# =========================

df[["time", "p_event", "p_calibrated"]].to_csv(
    "data/processed/probabilistic_risk_score_calibrated.csv",
    index=False
)

print("\nSaved: probabilistic_risk_score_calibrated.csv")
