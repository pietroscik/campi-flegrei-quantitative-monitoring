"""Causal signal helpers for the risk-factor chain (PR #31, round 4).

Criteri (audit round 4):
1. purged_time_series_folds / purge_main_split: embargo sull'orizzonte label con
   boundary STRETTO (<): la label e' (t, t+horizon], quindi t+horizon == fold_start
   e' ancora leakage (un evento esattamente a fold_start apparterrebbe al fold).
2. climatology_benchmark: base rate SOLO train; BSS reportato anche se negativo.
3. load_observation_end: fine osservabilita' = fine query API (non completezza
   garantita - documentato in observation_end.meta.txt dalla pipeline).
4. align_asof: distingue record assente (nessuna riga entro tolerance) da valore
   nullo in record presente; coverage per OGNUNA delle colonne; impute_zero solo
   per colonne verificate binarie e solo per record assenti; null in record
   presenti -> raise (mai convertito a zero).
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

# Documented per-signal ABSENCE CONTRACT (source of truth, not inferred from values).
# Provenance is verifiable in the generator code:
#  - dl_anomalies.csv: src/deep_learning_models.py ~L806-809 writes ONE ROW PER DAY with
#    explicit 0/1 dl_is_anomaly -> a present 0 = "analyzed, no anomaly" (observed zero);
#    an ABSENT row = day not covered by the DL pass = UNKNOWN (never impute to 0).
#  - unrest_index.csv: base continuous signal produced by src/analysis/multi_signal_model.py;
#    must always be present -> error on absence/null.
# Semantics: "no_event" (absent = phenomenon not flagged; impute 0 only if binary),
#             "unknown"  (absent = unknown; keep missing + flag, never impute),
#             "error"    (absent/null = contract violation; raise).
SIGNAL_CONTRACTS = {
    "dl_is_anomaly": {
        "absence_semantics": "unknown",
        "provenance": "src/deep_learning_models.py L795-809: anomaly_df has one row per daily_rate.index day, dl_is_anomaly in {0,1}; absent row = day not covered",
    },
    "unrest_index": {
        "absence_semantics": "error",
        "provenance": "src/analysis/multi_signal_model.py build_unrest_index(): base signal, must be complete",
    },
}


def causal_change_score(times, values, z_thresh: float = 2.0) -> pd.Series:
    """Binary causal change flag: |x_t - expanding_mean(<t)| / expanding_std(<t)
    >= z_thresh. Usa solo dati disponibili a t (no look-ahead)."""
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    v = pd.Series(np.asarray(values, dtype=float)).reset_index(drop=True)
    if v.isna().any():
        raise ValueError("causal_change_score: NaN in values - missing data must not become 'no change' (flag 0)")
    exp_mean = v.expanding().mean().shift(1)
    exp_std = v.expanding().std().shift(1).replace(0, np.nan).fillna(1e-9) + 1e-9
    z = (v - exp_mean) / exp_std
    flag = (z.abs() >= z_thresh).astype(int)
    return pd.Series(flag.values, index=t.values)


def purged_time_series_folds(times, horizon_days: float, n_splits: int = 5):
    """Expanding folds with purge STRETTO: train row t kept iff t+horizon < va_start
    (label window (t, t+horizon] must not even touch the validation fold)."""
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    horizon = pd.Timedelta(days=horizon_days)
    positions = np.arange(len(t))
    folds = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(positions):
        va_start = t.iloc[va[0]]
        keep = t.iloc[tr] + horizon < va_start
        folds.append((tr[keep.values], va))
    return folds


def purge_main_split(times, split_idx: int, horizon_days: float):
    """Purge della fascia embargo tra split principale train/test: train row t kept
    iff t+horizon < test_start. Returns (purged_train_positions, n_purged)."""
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    horizon = pd.Timedelta(days=horizon_days)
    test_start = t.iloc[split_idx]
    train_pos = np.arange(split_idx)
    keep = t.iloc[train_pos] + horizon < test_start
    return train_pos[keep.values], int((~keep).sum())


def climatology_benchmark(y_train, y_test, p_test):
    """Climatology benchmark: constant base rate from TRAIN only; BSS on test."""
    y_train = np.asarray(y_train, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    p_test = np.asarray(p_test, dtype=float)
    base = float(y_train.mean())
    brier_clim = float(np.mean((y_test - base) ** 2))
    brier_model = float(np.mean((y_test - p_test) ** 2))
    bss = 1.0 - brier_model / brier_clim if brier_clim > 0 else float("nan")
    return {"base_rate_train": base, "brier_climatology": brier_clim,
            "brier_model": brier_model, "bss": bss}


def load_temporal_markers(proc_dir: str = "data/processed", config_path: str = "config.yaml"):
    """Load and CROSS-VALIDATE the three temporal markers (fail-closed):
      query_end           = INGV API request end
      observation_end     = upper bound of observable time (must be <= query_end)
      completeness_cutoff = query_end - risk_chain.completeness_lag_days (from config)
    Invariants: observation_end <= query_end; completeness_cutoff == query_end - lag;
    completeness_cutoff <= query_end. Any violation raises RuntimeError."""
    import yaml
    qe = pd.to_datetime(open(f"{proc_dir}/query_end.txt").read().strip())
    oe = pd.to_datetime(open(f"{proc_dir}/observation_end.txt").read().strip())
    cc = pd.to_datetime(open(f"{proc_dir}/completeness_cutoff.txt").read().strip())
    # fail-closed: no silent default when the config is missing/unreadable
    if not os.path.exists(config_path):
        raise RuntimeError(f"config not found: {config_path} (fail-closed, no default lag)")
    try:
        with open(config_path) as f:
            lag_days = yaml.safe_load(f)["risk_chain"]["completeness_lag_days"]
    except Exception as e:
        raise RuntimeError(f"cannot read risk_chain.completeness_lag_days from {config_path}: {e}")
    # stessa validazione di run_pipeline (fail-closed uniforme): intero positivo, no bool
    if not isinstance(lag_days, int) or isinstance(lag_days, bool) or lag_days <= 0:
        raise RuntimeError(
            f"risk_chain.completeness_lag_days deve essere un intero positivo, trovato: {lag_days!r}"
        )
    problems = []
    if oe > qe:
        problems.append(f"observation_end {oe} > query_end {qe}")
    if cc > qe:
        problems.append(f"completeness_cutoff {cc} after query_end {qe} (impossible)")
    if cc != qe - pd.Timedelta(days=lag_days):
        problems.append(f"completeness_cutoff {cc} != query_end {qe} - {lag_days}d (config lag)")
    if problems:
        raise RuntimeError("Temporal markers inconsistent: " + "; ".join(problems))
    return {"query_end": qe, "observation_end": oe,
            "completeness_cutoff": cc, "lag_days": lag_days}


def load_observation_end(path: str = "data/processed/observation_end.txt") -> pd.Timestamp:
    """Explicit end of observability = INGV API query end (written at fetch time).
    NOT a completeness guarantee (see observation_end.meta.txt); NOT the max
    event timestamp. Fail-closed if missing/unparseable."""
    if not os.path.exists(path):
        raise RuntimeError(
            f"observation_end file missing: {path} "
            "(run_pipeline must write it at ingestion; refusing to guess from max timestamp)"
        )
    raw = open(path).read().strip()
    try:
        return pd.to_datetime(raw)
    except Exception as e:
        raise RuntimeError(f"observation_end not parseable in {path}: {raw!r} ({e})")


def load_completeness_cutoff(path: str = "data/processed/completeness_cutoff.txt") -> pd.Timestamp:
    """EXPERIMENTAL ESTIMATE (proxy-based): query_end - risk_chain.completeness_lag_days.
    The lag value is the MAXIMUM observed in the repo's dayrun sample (23d, see
    docs/completeness_lag.md), a report-freshness proxy - NOT a direct measure of
    INGV event-publication latency and NOT a guarantee of label completeness.
    Distinct from query_end (API end) and observation_end (observability upper bound).
    Fail-closed if missing."""
    if not os.path.exists(path):
        raise RuntimeError(f"completeness_cutoff missing: {path} (run_pipeline must write it)")
    return pd.to_datetime(open(path).read().strip())


def align_asof(df: pd.DataFrame, signal: pd.DataFrame, on: str, cols: list,
               tolerance: str, min_coverage: float = 0.5, impute_zero: bool = False,
               absence_semantics: str = None):
    """absence_semantics, if passed, must EQUAL the registry value (binding contract);
    passing a different value raises. Unknown columns default to 'error'."""
    """Align signal onto df grid (merge_asof backward, within tolerance).

    Contract missing != zero:
    - per OGNUNA delle colonne calcola coverage (matched e non-null)
    - '_missing' = record assente (nessuna riga entro tolerance)
    - '_null'    = record presente ma valore nullo -> MAI convertito a zero (raise)
    - impute_zero=True ammesso solo per colonne verificate binarie
      (valori non nulli subset di {0,1}) e solo per record ASSENTI, dopo coverage check
    Returns (merged_df, {col: coverage}).
    """
    s = signal[[on] + list(cols)].copy()
    s[on] = pd.to_datetime(s[on])
    s["__present"] = 1.0
    s = s.sort_values(on)
    left = df.copy()
    left[on] = pd.to_datetime(left[on])
    left = left.sort_values(on)
    merged = pd.merge_asof(left, s, on=on, direction="backward",
                           tolerance=pd.Timedelta(tolerance))

    cov = {}
    for c in cols:
        reg = SIGNAL_CONTRACTS.get(c)
        sem = reg["absence_semantics"] if reg else "error"
        if absence_semantics is not None and absence_semantics != sem:
            raise RuntimeError(
                f"Signal '{c}': absence_semantics override not allowed "
                f"(registry says '{sem}', caller passed '{absence_semantics}')"
            )
        absent = merged["__present"].isna()
        null_val = merged[c].isna() & merged["__present"].notna()
        merged[f"{c}_missing"] = absent.astype(int)
        merged[f"{c}_null"] = null_val.astype(int)
        coverage = float(merged[c].notna().mean()) if len(merged) else 0.0
        cov[c] = coverage
        print(f"Signal alignment '{c}': coverage={coverage:.1%} "
              f"(tolerance={tolerance}, min_required={min_coverage:.0%}, "
              f"absent={int(absent.sum())}, null_in_present={int(null_val.sum())})")
        if coverage < min_coverage:
            raise RuntimeError(
                f"Signal '{c}' coverage {coverage:.1%} < {min_coverage:.0%}: "
                "temporal grids not aligned - refusing any imputation"
            )
        if null_val.any():
            raise RuntimeError(
                f"Signal '{c}' has {int(null_val.sum())} present-but-null values: "
                "missing is not zero - refusing imputation"
            )
        if impute_zero and sem != "no_event":
            raise RuntimeError(
                f"Signal '{c}': impute_zero=True requires absence_semantics='no_event' "
                f"(registry says '{sem}') - missing must not become zero"
            )
        if sem == "error" and absent.any():
            raise RuntimeError(
                f"Signal '{c}' absence_semantics=error but {int(absent.sum())} records absent: "
                "contract violation"
            )
        if sem == "unknown":
            # absence stays missing (NaN + flag); never imputed
            print(f"Signal '{c}': absence_semantics=unknown -> {int(absent.sum())} absent kept as missing")
        elif sem == "no_event":
            if impute_zero:
                non_null = merged[c].dropna().unique()
                if not set(non_null.tolist()).issubset({0, 1, 0.0, 1.0}):
                    raise RuntimeError(
                        f"Signal '{c}' is not binary (values {non_null.tolist()[:5]}): "
                        "impute_zero allowed only for binary flags with semantics=no_event"
                    )
                merged[c] = merged[c].fillna(0)  # only absent records, contract no_event
                print(f"Signal '{c}': absence_semantics=no_event + binary verified -> "
                      f"{int(absent.sum())} absent records imputed to 0 (after coverage check)")
            else:
                raise RuntimeError(f"Signal '{c}': semantics=no_event requires impute_zero=True")
    merged = merged.drop(columns=["__present"])
    return merged.sort_values(on).reset_index(drop=True), cov
