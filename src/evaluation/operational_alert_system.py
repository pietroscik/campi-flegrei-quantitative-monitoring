import pandas as pd
import numpy as np

from src.evaluation.causal_signals import causal_change_score, align_asof, purge_main_split

# =========================
# LOAD CALIBRATED DATA
# =========================

df = pd.read_csv("data/processed/probabilistic_risk_score_calibrated.csv")
df["time"] = pd.to_datetime(df["time"])

unrest = pd.read_csv("data/processed/unrest_index.csv")
dl = pd.read_csv("data/processed/dl_anomalies.csv")

# =========================
# MERGE SIGNALS with explicit alignment (merge_asof + coverage check, fail-closed)
# =========================

df, cov_unrest = align_asof(df, unrest, on="time", cols=["unrest_index"],
                            tolerance="7D", min_coverage=0.999)  # contract error (binding registry)
if df["unrest_index"].isna().any():
    raise RuntimeError("unrest_index NaN after alignment: contract error")
df, cov_dl = align_asof(df, dl, on="time", cols=["dl_is_anomaly"],
                        tolerance="7D", min_coverage=0.5)  # contract unknown (binding)
df["dl_is_anomaly"] = df["dl_is_anomaly"].fillna(-1)  # unknown -> sentinel, never 0

# Causal changepoint proxy (expanding window only) - the retrospective
# changepoint_output.csv is intentionally not used as a signal here.
df["changepoint"] = causal_change_score(df["time"], df["unrest_index"]).values

# =========================
# TREND COMPUTATION (uses only past values -> causal)
# =========================

df["unrest_trend"] = df["unrest_index"].diff().rolling(3).mean()
df["trend_signal"] = (df["unrest_trend"] > 0).astype(int)

# =========================
# CORE THRESHOLDS (quantiles on TRAIN portion only -> no look-ahead)
# =========================

TRAIN_FRAC = 0.8
split_idx = int(TRAIN_FRAC * len(df))
purged_train_pos, _ = purge_main_split(df["time"], split_idx, 7)
train_mask = df.index.isin(purged_train_pos)

p_yellow = df.loc[train_mask, "p_calibrated"].quantile(0.80)
p_red = df.loc[train_mask, "p_calibrated"].quantile(0.95)

print(f"Thresholds from train portion only (first {TRAIN_FRAC:.0%} by time): "
      f"YELLOW>={p_yellow:.4f}, RED>={p_red:.4f}")

# =========================
# PERSISTENCE WINDOWS (rolling on past values -> causal)
# =========================

window = 3

df["high_risk"] = (df["p_calibrated"] >= p_yellow).astype(int)
df["red_risk"] = (df["p_calibrated"] >= p_red).astype(int)

df["persist_yellow"] = df["high_risk"].rolling(window).sum() >= window
df["persist_red"] = df["red_risk"].rolling(window).sum() >= window

# =========================
# MULTI-SIGNAL CONFIRMATION
# =========================

df["multi_signal"] = (
    (df["dl_is_anomaly"] > 0) |
    (df["changepoint"] > 0) |
    (df["trend_signal"] > 0)
).astype(int)

# =========================
# FINAL ALERT LOGIC
# =========================

df["alert_level"] = "GREEN"

df.loc[
    (df["persist_yellow"]) & (df["multi_signal"]),
    "alert_level"
] = "YELLOW"

df.loc[
    (df["persist_red"]) & (df["multi_signal"]),
    "alert_level"
] = "RED"

# override rule (extreme risk)
df.loc[
    df["p_calibrated"] > p_red * 1.2,
    "alert_level"
] = "RED"

# =========================
# SUMMARY
# =========================

print("\n=== OPERATIONAL ALERT SYSTEM ===")

print("\nAlert distribution:")
print(df["alert_level"].value_counts())

print("\nRisk by level:")
print(df.groupby("alert_level")["p_calibrated"].mean())

# =========================
# STABILITY CHECK
# =========================

print("\n=== SYSTEM STABILITY ===")

switches = (df["alert_level"] != df["alert_level"].shift()).sum()

print("State transitions:", switches)

# =========================
# OUTPUT
# =========================

df[["time", "p_calibrated", "alert_level"]].to_csv(
    "data/processed/operational_alert_system.csv",
    index=False
)

print("\nSaved: operational_alert_system.csv")
