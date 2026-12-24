# Changelog

## [Unreleased] — PR #31 (branch `vibe/risk-factors-step-95-560be4`, audited at SHA `4cee069350e440883028f416aaedbd873b3676e4`)

Reactivates and hardens the risk-factor chain (pipeline step 9.5), previously orphaned code in `src/evaluation/`.

### Added
- `run_pipeline.py` step 9.5: regenerates `probabilistic_risk_score.csv`, `probabilistic_risk_score_calibrated.csv`, `operational_alert_system.csv` via `src.evaluation.*` with `check=True` (fail-closed).
- `src/evaluation/causal_signals.py`: causal changepoint score (expanding windows only), purged time-series folds (strict `<` boundary on the label horizon), main-split purge, climatology benchmark (train-only base rate, BSS reported as-is), temporal-marker loader with cross-validation, `align_asof` with per-column coverage and binding absence-semantics registry (`SIGNAL_CONTRACTS`, with provenance).
- Temporal markers written at ingestion: `query_end.txt`, `observation_end.txt`, `completeness_cutoff.txt` (+ `.meta.txt` documenting that the cutoff is an **experimental proxy-based estimate, not a completeness guarantee**).
- `risk_chain.completeness_lag_days` (config, mandatory, validated positive-int; value 23 = maximum observed in the dayrun sample, see `docs/completeness_lag.md`).
- `tests/test_risk_chain.py`: 27 test functions (35 items with parametrization) covering purge boundary, censoring, marker invariants, absence semantics, fail-closed paths, and integration with realistic misaligned grids.
- `docs/completeness_lag.md`: empirical lag evidence from 12 dayruns (15–23 days, median ≈ 19, max 23).

### Fixed
- `run_pipeline.py` no longer swallows internal errors (re-raises → non-zero exit); `ci.yml` greps `PIPELINE FAILED` as a safety net.
- Leakage fixes in the risk chain: train-only normalization, per-fold OOF normalization, train-only thresholds, purged splits, right-censoring with `completeness_cutoff`, no silent missing→zero imputation.

### Notes
- Passing tests and green CI certify **software correctness within the declared perimeter** — they are **not** a certification of predictive skill or scientific validity. The chain remains a research prototype; official alerts remain with INGV / Protezione Civile.
- Open scientific items (P1, tracked separately): causality of the upstream Unrest Index; walk-forward multi-split validation with uncertainty intervals; direct measurement of INGV publication latency.
