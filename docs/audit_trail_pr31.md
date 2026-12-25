# Audit trail — PR #31 (risk-factor chain)

- **PR**: #31 (OPEN, draft, not merged) — branch `vibe/risk-factors-step-95-560be4`
- **Audited SHA**: `4cee069350e440883028f416aaedbd873b3676e4`
- **`main`**: untouched by the PR
- **CI on the audited SHA**: runs 51602030971 (pull_request) and 51602022354 (push), both `success`; 35 test items passed; GitGuardian pass

## 1. Perimeter and method

Perimeter: the 9 files changed by PR #31 (+1038/−84): `run_pipeline.py`, `src/evaluation/{causal_signals,probabilistic_early_warning,final_probability_calibration,operational_alert_system}.py`, `tests/test_risk_chain.py`, `.github/workflows/ci.yml`, `config.yaml`, `docs/completeness_lag.md` (+ this note, README, CHANGELOG in the docs step).

Method: full-diff review of the SHA; AST-level check that every name imported from `causal_signals` exists; contract cross-check between `_check_risk_inputs` (pipeline) and the modules' actual `read_csv` calls; causality review of splits/purge/censoring; grep for residual fallbacks and TODO/FIXME; doc-vs-config coherence (`docs/completeness_lag.md` ↔ `config.yaml`); CI verification on the exact head SHA.

**Not in the perimeter**: `src/analysis/multi_signal_model.py` and all upstream analysis — deliberately untouched (open P1, see §4).

## 2. Control table — outcomes and evidence

| # | Control | Outcome | Evidence |
|---|---------|---------|----------|
| 1 | Step 9.5 wiring, `check=True`, fail-closed propagation | verified | `run_pipeline.py` step 9.5; `_check_risk_inputs`; pipeline re-raises → exit≠0; `ci.yml` grep `PIPELINE FAILED` |
| 2 | Input contract (existence/schema/freshness of 3 CSV + 3 temporal markers) | verified | required dicts in `_check_risk_inputs`; modules read exactly those files |
| 3 | Purge on OOF folds and on the main split, strict `<` boundary | verified | `purged_time_series_folds`, `purge_main_split` (`keep = t + horizon < va_start`); unit tests incl. boundary-touching row |
| 4 | Train-only normalization; per-fold OOF normalization | verified | code + CI log (`per-fold normalization`) |
| 5 | Right-censoring via `completeness_cutoff` (not query end, not max event ts) | verified | `censored = time > completeness_cutoff − horizon`; test moves markers independently |
| 6 | Temporal-marker invariants (`observation_end ≤ query_end`, `cutoff = query_end − lag`) | verified | `load_temporal_markers` + `_check_risk_inputs`; unit tests for oe>qe, cc mismatch, cc>qe |
| 7 | Lag config mandatory and validated (positive int, no bool, no fallback) at both entry points | verified | `run_pipeline.py` + `load_temporal_markers`; parametrized tests 0, −1, 1.5, "23", true; source-level regression guard |
| 8 | Absence contract: binding registry, provenance, missing≠zero (absent vs null distinguished, sentinel −1, never 0 for `unknown`) | verified | `SIGNAL_CONTRACTS` with provenance (`src/deep_learning_models.py` L795-809: one row per day, explicit 0/1); override raises; `causal_change_score` raises on NaN |
| 9 | Climatology benchmark: train-only base rate, BSS on test, negative reported as-is | verified | `climatology_benchmark`; CI logs `BSS=-0.18` raw / `+0.05` calibrated, single split |
| 10 | CI green on the audited SHA; 35 tests | verified (software execution) | runs 51602030971 / 51602022354 |
| 11 | Upstream Unrest Index causality (centered 30d windows, full-series normalization, nearest/linear alignment) | **not verified — open P1** | `multi_signal_model.py` untouched by the PR |
| 12 | Walk-forward multi-split validation with uncertainty intervals | **to be demonstrated — open P1** | only a single 80/20 split exists |
| 13 | Direct measurement of INGV publication latency | **to be demonstrated — open P1** | `completeness_lag_days: 23` is a proxy-based experimental estimate (max of 12 dayruns, median ≈19; `docs/completeness_lag.md`) |

## 3. Classification

- **Verified (software, within the declared perimeter)**: controls 1–10.
- **Partially verified**: calibrated BSS ≈ +0.05 on a **single** split — preliminary evidence, not a proof of generalization.
- **To be demonstrated**: controls 11–13 (P1).
- **Not authorized for operational use**: the whole chain. Research prototype only; official volcanic alerts remain with INGV / Protezione Civile.

## 4. Code validation vs data/model validation

Code validation (controls 1–10, CI, tests) certifies that the software executes the declared controls. It does **not** certify data quality, temporal-causality of upstream features, or predictive skill of the model. Those belong to the P1 scientific validation, which is tracked separately and is not hidden by a green CI.

## 5. Traceability of `completeness_lag_days = 23`

Value = maximum observed lag in the repo's own dayrun sample (12 runs, 11 distinct days, 15–23 days, median ≈ 19; table in `docs/completeness_lag.md`). It is a **proxy of report freshness**, not a direct measurement of INGV event-publication latency, and not a guarantee of label completeness. The pipeline writes the semantic in `data/processed/observation_end.meta.txt` at every run.
