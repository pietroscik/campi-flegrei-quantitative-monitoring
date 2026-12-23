"""Causal signal helpers for the risk-factor chain (PR #31, round 3).

Criteri di accettazione (audit):
1. purged_time_series_folds: embargo temporale reale sull'orizzonte delle label
   (una riga di train whose target window (t, t+horizon] intersects the val fold
   viene esclusa dal training) - non basta togliere 7 righe.
2. climatology_benchmark: base rate stimato SOLO sul train, Brier + BSS sul test,
   nessun ricalibro/soglia sul test; BSS negativo viene riportato, non nascosto.
3. load_observation_end: fine osservabilita' ESPLICITA (file scritto dalla pipeline
   al fetch), non il max timestamp degli input.
4. align_asof: distingue zero osservato / dato assente / non allineabile;
   fillna(0) solo per flag binari e solo DOPO il check di coverage.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def causal_change_score(times, values, z_thresh: float = 2.0) -> pd.Series:
    """Binary causal change flag: at each t, |x_t - expanding_mean(<t)| /
    expanding_std(<t) >= z_thresh. Uses only data available at t (no look-ahead).
    Replaces the retrospective CUSUM/PELT flag from changepoint_output.csv."""
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    v = pd.Series(np.asarray(values, dtype=float)).reset_index(drop=True)
    exp_mean = v.expanding().mean().shift(1)
    exp_std = v.expanding().std().shift(1).replace(0, np.nan).fillna(1e-9) + 1e-9
    z = (v - exp_mean) / exp_std
    flag = (z.abs() >= z_thresh).astype(int)
    return pd.Series(flag.values, index=t.values)


def purged_time_series_folds(times, horizon_days: float, n_splits: int = 5):
    """Expanding-window folds with PURGE on the label horizon.

    For each validation fold [va_start, va_end], a train row at time t is kept
    only if its label window (t, t+horizon] does NOT intersect the fold:
    kept iff t + horizon <= va_start (train rows are all before the fold).
    Returns list of (train_idx, val_idx) numpy arrays.
    """
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    horizon = pd.Timedelta(days=horizon_days)
    positions = np.arange(len(t))
    folds = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(positions):
        va_start = t.iloc[va[0]]
        keep = t.iloc[tr] + horizon <= va_start  # label window ends before fold start
        folds.append((tr[keep.values], va))
    return folds


def climatology_benchmark(y_train, y_test, p_test):
    """Climatology benchmark: constant base-rate prediction from TRAIN only.

    Returns dict with base_rate_train, brier_climatology, brier_model, bss.
    BSS = 1 - brier_model / brier_climatology (negative reported as-is).
    """
    y_train = np.asarray(y_train, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    p_test = np.asarray(p_test, dtype=float)
    base = float(y_train.mean())
    brier_clim = float(np.mean((y_test - base) ** 2))
    brier_model = float(np.mean((y_test - p_test) ** 2))
    bss = 1.0 - brier_model / brier_clim if brier_clim > 0 else float("nan")
    return {
        "base_rate_train": base,
        "brier_climatology": brier_clim,
        "brier_model": brier_model,
        "bss": bss,
    }


def load_observation_end(path: str = "data/processed/observation_end.txt") -> pd.Timestamp:
    """Explicit end of observability, written by run_pipeline at fetch time.
    NOT the max timestamp of the inputs (that would be the last event, not the
    end of data coverage). Fail-closed if missing/unparseable."""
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


def align_asof(df: pd.DataFrame, signal: pd.DataFrame, on: str, cols: list,
               tolerance: str, min_coverage: float = 0.5, impute_zero: bool = False):
    """Align `signal` onto df's grid with merge_asof (backward, within tolerance).

    - adds a '<col>_missing' indicator (1 = not alignable / absent) for each col
    - reports coverage; raises RuntimeError if coverage < min_coverage
    - impute_zero=True is allowed ONLY for binary flags (contract: no row in the
      signal = phenomenon not flagged); the fill happens ONLY after the coverage
      check passes. Continuous signals must keep NaN and are handled by caller.
    """
    s = signal[[on] + list(cols)].dropna(subset=[on]).copy()
    s[on] = pd.to_datetime(s[on])
    s = s.sort_values(on)
    left = df.copy()
    left[on] = pd.to_datetime(left[on])
    left = left.sort_values(on)
    merged = pd.merge_asof(left, s, on=on, direction="backward",
                           tolerance=pd.Timedelta(tolerance))
    for c in cols:
        merged[f"{c}_missing"] = merged[c].isna().astype(int)
    cov = float(merged[cols[0]].notna().mean()) if len(merged) else 0.0
    print(f"Signal alignment '{cols[0]}': coverage={cov:.1%} "
          f"(tolerance={tolerance}, min_required={min_coverage:.0%}, "
          f"missing_rows={int(merged[f'{cols[0]}_missing'].sum())})")
    if cov < min_coverage:
        raise RuntimeError(
            f"Signal '{cols[0]}' aligned on only {cov:.1%} of rows "
            f"(min {min_coverage:.0%}): temporal grids not aligned - refusing imputation"
        )
    if impute_zero:
        # only after coverage check, only for binary flags
        for c in cols:
            merged[c] = merged[c].fillna(0)
        print(f"Imputation contract: '{cols[0]}' binary flag missing->0 "
              f"(absence of signal row = phenomenon not flagged), after coverage check")
    return merged.sort_values(on).reset_index(drop=True), cov
