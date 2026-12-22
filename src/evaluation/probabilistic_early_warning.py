import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

# =========================
# LOAD DATA
# =========================

unrest = pd.read_csv("data/processed/unrest_index.csv")
etas = pd.read_csv("data/processed/etas_output.csv")
dl = pd.read_csv("data/processed/dl_anomalies.csv")
cp = pd.read_csv("data/processed/changepoint_output.csv")

unrest["time"] = pd.to_datetime(unrest["time"])
etas["time"] = pd.to_datetime(etas["time"])
dl["time"] = pd.to_datetime(dl["time"])
cp["time"] = pd.to_datetime(cp["time"])

# =========================
# SORT
# =========================

unrest = unrest.sort_values("time").reset_index(drop=True)

# =========================
# BUILD FUTURE EVENT LABEL
# (l'etichetta puo' usare eventi futuri: e' il target della previsione;
#  le FEATURE devono pero' essere causali - vedi split sotto)
# =========================

window_days = 7

event_times = etas[etas["magnitude"] >= 1.5]["time"]

def has_future_event(t):
    return np.any((event_times > t) & (event_times <= t + pd.Timedelta(days=window_days)))

unrest["event"] = unrest["time"].apply(has_future_event).astype(int)

# =========================
# MERGE SIGNALS
# =========================

df = unrest.merge(dl[["time", "dl_is_anomaly"]], on="time", how="left")
df = df.merge(cp[["time", "changepoint"]], on="time", how="left")
df = df.fillna(0)
df = df.sort_values("time").reset_index(drop=True)

# =========================
# CLASS BALANCE
# =========================

print("\n=== CLASS DISTRIBUTION ===")
print(df["event"].value_counts())

if df["event"].sum() == 0:
    raise ValueError("No events in the whole series -> increase window_days or check timestamps")

# =========================
# CAUSAL TIME SPLIT (train 80% / test 20% by time)
# =========================

TRAIN_FRAC = 0.8
split_idx = int(TRAIN_FRAC * len(df))
cutoff = df["time"].iloc[split_idx - 1]
train_mask = df.index < split_idx
test_mask = ~train_mask

print(f"\nTrain/test cutoff (time): {cutoff}  (train={train_mask.sum()} rows, test={test_mask.sum()} rows)")

if df.loc[train_mask, "event"].sum() == 0 or df.loc[train_mask, "event"].sum() == train_mask.sum():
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
# MODEL (fit on TRAIN only; predict on all rows for output continuity)
# =========================

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X[train_mask], y[train_mask])

df["p_event"] = model.predict_proba(X)[:, 1]

# =========================
# RESULTS (metrics on TEST only -> out-of-sample)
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

df[["time", "p_event"]].to_csv(
    "data/processed/probabilistic_risk_score.csv",
    index=False
)

print("\nSaved: probabilistic_risk_score.csv")
