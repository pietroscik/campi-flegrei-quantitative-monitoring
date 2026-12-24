import pandas as pd
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from src.evaluation.causal_signals import climatology_benchmark, load_temporal_markers, purge_main_split

# =========================
# LOAD PREDICTIONS (p_event = full model; p_event_oof = out-of-fold on train)
# =========================

df = pd.read_csv("data/processed/probabilistic_risk_score.csv")
df["time"] = pd.to_datetime(df["time"])

etas = pd.read_csv("data/processed/etas_output.csv")
etas["time"] = pd.to_datetime(etas["time"])

# =========================
# GROUND TRUTH (7-day horizon) + right-censoring exclusion
# =========================

window_days = 7
horizon = pd.Timedelta(days=window_days)
markers = load_temporal_markers()  # cross-validated markers
completeness_cutoff = markers["completeness_cutoff"]
print(f"completeness_cutoff={completeness_cutoff} (query_end - {markers['lag_days']}d; censoring uses this)")

event_times = etas[etas["magnitude"] >= 1.5]["time"]

def label_event(t):
    return np.any((event_times > t) & (event_times <= t + horizon))

df["event"] = df["time"].apply(label_event).astype(int)
df["censored"] = (df["time"] > completeness_cutoff - horizon).astype(int)
df = df.sort_values("time").reset_index(drop=True)
print(f"Right-censored rows excluded: {int(df['censored'].sum())} "
      f"(completeness_cutoff {completeness_cutoff} - horizon {window_days}d)")

# =========================
# CAUSAL TIME SPLIT (same 80/20 as the risk model), censored excluded
# =========================

TRAIN_FRAC = 0.8
split_idx = int(TRAIN_FRAC * len(df))
purged_train_pos, n_purged = purge_main_split(df["time"], split_idx, window_days)
train_mask = df.index.isin(purged_train_pos) & (df["censored"] == 0)
test_mask = (df.index >= split_idx) & (df["censored"] == 0)
print(f"Main split purge: {n_purged} embargo-band train rows excluded")
print(f"Calibration train/test cutoff (time): {df['time'].iloc[split_idx - 1]} "
      f"(train={int(train_mask.sum())}, test={int(test_mask.sum())})")

# =========================
# RAW PROBABILITY
# =========================

p_raw = df["p_event"].values
y = df["event"].values

# =========================
# ISOTONIC CALIBRATION fit on OUT-OF-FOLD train probabilities only
# (avoids calibrating on optimistic in-sample predictions)
# =========================

cal_mask = train_mask & df["p_event_oof"].notna().values
if cal_mask.sum() < 10:
    raise RuntimeError("Not enough OOF train rows to fit the calibrator (need >= 10)")

iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(df.loc[cal_mask, "p_event_oof"], y[cal_mask])
print(f"Isotonic calibrator fit on {int(cal_mask.sum())} out-of-fold train rows")

df["p_calibrated"] = iso.transform(p_raw)

# =========================
# METRICS BEFORE / AFTER (TEST only, censored excluded -> out-of-sample)
# =========================

print("\n=== FINAL CALIBRATION (test-only metrics) ===")
if test_mask.sum() > 0:
    brier_raw = brier_score_loss(y[test_mask], p_raw[test_mask])
    brier_cal = brier_score_loss(y[test_mask], df.loc[test_mask, "p_calibrated"])
    bench = climatology_benchmark(y[train_mask], y[test_mask], df.loc[test_mask, "p_calibrated"])
    print("Brier raw (test):", brier_raw)
    print("Brier calibrated (test):", brier_cal)
    print(f"Climatology: base_rate(train)={bench['base_rate_train']:.4f}, "
          f"Brier_clim(test)={bench['brier_climatology']:.4f}, BSS={bench['bss']:.4f} (reported as-is, even if negative)")
else:
    brier_raw = brier_cal = float("nan")

# =========================
# DISTRIBUTION SHIFT
# =========================

print("\n=== DISTRIBUTION SHIFT ===")
print("Mean raw prob:", p_raw.mean())
print("Mean calibrated prob:", df["p_calibrated"].mean())
print("Observed event rate (non-censored):", y[df["censored"] == 0].mean())

# =========================
# HIGH RISK CHECK (threshold from TRAIN, non-censored only)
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
