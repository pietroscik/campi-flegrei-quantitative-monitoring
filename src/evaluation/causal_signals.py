"""Causal signal helpers for the risk-factor chain (PR #31 audit fixes).

- causal_change_score: changepoint proxy computed with EXPANDING windows only,
  so at each time t it uses exclusively data available at t (no look-ahead).
  Replaces the retrospective CUSUM/PELT flag from changepoint_output.csv.
- align_asof: align an event-level signal onto a regular time grid with an
  explicit tolerance, report coverage, and FAIL CLOSED if coverage is too low
  (instead of silently turning unmatched rows into zeros).
"""

import numpy as np
import pandas as pd


def causal_change_score(times, values, z_thresh: float = 2.0) -> pd.Series:
    """Binary causal change flag: at each t, |x_t - expanding_mean(<t)| /
    expanding_std(<t) >= z_thresh. Uses only data strictly before/at t."""
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    v = pd.Series(np.asarray(values, dtype=float)).reset_index(drop=True)
    exp_mean = v.expanding().mean().shift(1)
    exp_std = v.expanding().std().shift(1).replace(0, np.nan).fillna(1e-9) + 1e-9
    z = (v - exp_mean) / exp_std
    flag = (z.abs() >= z_thresh).astype(int)
    return pd.Series(flag.values, index=t.values)


def align_asof(df: pd.DataFrame, signal: pd.DataFrame, on: str, cols: list,
               tolerance: str, min_coverage: float = 0.5):
    """Align `signal` onto df's grid with pd.merge_asof (backward, within tolerance).

    Returns (merged_df, coverage). Raises RuntimeError if coverage < min_coverage:
    a formally-valid output must not be produced from misaligned signals.
    Unmatched rows are set to 0 ONLY after the coverage check has passed.
    """
    s = signal[[on] + list(cols)].dropna(subset=[on]).copy()
    s[on] = pd.to_datetime(s[on])
    s = s.sort_values(on)
    left = df.copy()
    left[on] = pd.to_datetime(left[on])
    left = left.sort_values(on)
    merged = pd.merge_asof(left, s, on=on, direction="backward",
                           tolerance=pd.Timedelta(tolerance))
    cov = float(merged[cols[0]].notna().mean()) if len(merged) else 0.0
    print(f"Signal alignment '{cols[0]}': coverage={cov:.1%} "
          f"(tolerance={tolerance}, min_required={min_coverage:.0%})")
    if cov < min_coverage:
        raise RuntimeError(
            f"Signal '{cols[0]}' aligned on only {cov:.1%} of rows "
            f"(min {min_coverage:.0%}): temporal grids not aligned - refusing to fill with zeros"
        )
    merged[cols] = merged[cols].fillna(0)
    return merged.sort_values(on).reset_index(drop=True), cov
