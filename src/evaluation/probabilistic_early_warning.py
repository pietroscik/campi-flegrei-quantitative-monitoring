import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.evaluation.causal_signals import (
    align_asof,
    causal_change_score,
    climatology_benchmark,
    load_temporal_markers,
    purge_main_split,
    purged_time_series_folds,
)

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
if unrest["unrest_index"].isna().any():
    raise RuntimeError("unrest_index has NaN values: contract SIGNAL_CONTRACTS['unrest_index']=error")

# =========================
# OBSERVATION END (explicit, fail-closed) + LABEL + RIGHT-CENSORING
# Label = future event within horizon (target definition, not a feature).
# Rows whose label window extends past observation_end are censored:
# excluded from training AND metrics.
# =========================

window_days = 7
horizon = pd.Timedelta(days=window_days)

markers = load_temporal_markers()  # cross-validated: query_end/observation_end/completeness_cutoff
observation_end = markers["observation_end"]
completeness_cutoff = markers["completeness_cutoff"]
print(f"query_end={markers['query_end']} | observation_end={observation_end} | "
      f"completeness_cutoff={completeness_cutoff} (query_end - {markers['lag_days']}d lag; "
      f"censoring uses completeness_cutoff)")

event_times = etas[etas["magnitude"] >= 1.5]["time"]

def has_future_event(t):
    return np.any((event_times > t) & (event_times <= t + horizon))

unrest["event"] = unrest["time"].apply(has_future_event).astype(int)
unrest["censored"] = (unrest["time"] > completeness_cutoff - horizon).astype(int)
print(f"Right-censored rows excluded from fit/metrics: {int(unrest['censored'].sum())} "
      f"(completeness_cutoff {completeness_cutoff} - horizon {window_days}d)")

# =========================
# MERGE SIGNALS with explicit alignment (coverage check BEFORE any imputation)
# =========================

df, cov_dl = align_asof(unrest, dl, on="time", cols=["dl_is_anomaly"],
                        tolerance="7D", min_coverage=0.5)  # semantics from binding SIGNAL_CONTRACTS
# contract dl_is_anomaly=unknown: absent row = day not covered -> sentinel -1 (NEVER 0), flag kept
df["dl_is_anomaly"] = df["dl_is_anomaly"].fillna(-1)

# Causal changepoint proxy (expanding window only; no retrospective file)
df["changepoint"] = causal_change_score(df["time"], df["unrest_index"]).values
print(f"Causal changepoint flags: {int(df['changepoint'].sum())} / {len(df)}")

# =========================
# CLASS BALANCE (non-censored)
# =========================

usable = df[df["censored"] == 0]
print("\n=== CLASS DISTRIBUTION (non-censored) ===")
print(usable["event"].value_counts())

if usable["event"].sum() == 0:
    raise ValueError("No events in the usable (non-censored) series -> increase window_days or check timestamps")

# =========================
# CAUSAL TIME SPLIT (80/20), censored excluded
# =========================

TRAIN_FRAC = 0.8
split_idx = int(TRAIN_FRAC * len(df))
cutoff = df["time"].iloc[split_idx - 1]
# PURGE dello split principale: le righe di train il cui label window (t, t+7d]
# tocca il periodo di test vengono escluse dal fit del modello principale
purged_train_pos, n_purged = purge_main_split(df["time"], split_idx, window_days)
train_mask = df.index.isin(purged_train_pos) & (df["censored"] == 0)
test_mask = (df.index >= split_idx) & (df["censored"] == 0)
print(f"\nTrain/test cutoff (time): {cutoff}  (train={int(train_mask.sum())}, test={int(test_mask.sum())}, censored excluded={int(df['censored'].sum())}, purge embargo band={n_purged} rows)")

if df.loc[train_mask, "event"].sum() == 0 or df.loc[train_mask, "event"].sum() == int(train_mask.sum()):
    raise ValueError("Train split has a single class -> cannot fit LogisticRegression")

# =========================
# FEATURES (train-only normalization; missing flags kept explicit)
# =========================

X = df[["unrest_index", "dl_is_anomaly", "dl_is_anomaly_missing", "changepoint"]].copy()

mu = X.loc[train_mask, "unrest_index"].mean()
sd = X.loc[train_mask, "unrest_index"].std() + 1e-9
X["unrest_index"] = (X["unrest_index"] - mu) / sd

y = df["event"].values

# =========================
# MODEL: fit on TRAIN only; purged OOF folds on train for the calibrator
# =========================

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X[train_mask], y[train_mask])
df["p_event"] = model.predict_proba(X)[:, 1]

train_times = df.loc[train_mask, "time"]
n_splits = min(5, max(2, int(train_mask.sum()) // 20))
folds = purged_time_series_folds(train_times, horizon_days=window_days, n_splits=n_splits)
df["p_event_oof"] = np.nan
train_positions = np.where(train_mask)[0]
for tr_p, va in folds:
    tr_idx = train_positions[tr_p]
    va_idx = train_positions[va]
    if len(tr_idx) < 10 or len(va_idx) == 0:
        continue
    # preprocessing FOLD-SPECIFIC: scaler stimato solo sul train del fold (no preprocessing leakage)
    Xtr = X.iloc[tr_idx].copy()
    Xva = X.iloc[va_idx].copy()
    mu_f = Xtr["unrest_index"].mean()
    sd_f = Xtr["unrest_index"].std() + 1e-9
    Xtr["unrest_index"] = (Xtr["unrest_index"] - mu_f) / sd_f
    Xva["unrest_index"] = (Xva["unrest_index"] - mu_f) / sd_f
    m = LogisticRegression(class_weight="balanced", max_iter=1000)
    m.fit(Xtr, y[tr_idx])
    df.loc[df.index[va_idx], "p_event_oof"] = m.predict_proba(Xva)[:, 1]
print(f"OOF with purged folds ({window_days}d embargo, strict < boundary) + per-fold normalization: "
      f"{n_splits} folds, notna={int(df['p_event_oof'].notna().sum())}")

# =========================
# METRICS on TEST only (censored excluded) + CLimatology benchmark
# base rate from TRAIN only; BSS reported even if negative
# =========================

print("\n=== PROBABILISTIC MODEL (train fit, test metrics) ===")
print("Train event rate:", y[train_mask].mean())
if test_mask.sum() > 0:
    print("Test event rate:", y[test_mask].mean())
    bench = climatology_benchmark(y[train_mask], y[test_mask], df.loc[test_mask, "p_event"])
    print("Brier (test, out-of-sample):", bench["brier_model"])
    print(f"Climatology benchmark: base_rate(train)={bench['base_rate_train']:.4f}, "
          f"Brier_clim(test)={bench['brier_climatology']:.4f}, BSS={bench['bss']:.4f} "
          f"(negative reported as-is)")

print("\nCoefficients (fit on train):")
for name, c in zip(X.columns, model.coef_[0]):
    print(name, round(c, 4))

print("\nRisk stats (all rows): mean P(event):", df["p_event"].mean(), " max:", df["p_event"].max())

thr = df.loc[train_mask, "p_event"].quantile(0.95)
high = df[df["p_event"] >= thr]
print("\nHigh-risk mean unrest:", high["unrest_index"].mean(), "| threshold (train 95th pct):", thr)

df[["time", "p_event", "p_event_oof"]].to_csv(
    "data/processed/probabilistic_risk_score.csv",
    index=False
)
print("\nSaved: probabilistic_risk_score.csv (columns: time, p_event, p_event_oof)")
