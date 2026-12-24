"""
Tests for the risk-factor chain (PR #31 step 9.5, round 3 audit criteria):

    src.evaluation.probabilistic_early_warning   -> probabilistic_risk_score.csv
    src.evaluation.final_probability_calibration -> probabilistic_risk_score_calibrated.csv
    src.evaluation.operational_alert_system      -> operational_alert_system.csv

Unit tests import src.evaluation.causal_signals directly and FAIL if:
- purge is insufficient (label window intersects a val fold),
- the climatology benchmark leaks test info,
- observation_end is missing/guessed,
- a missing signal is silently converted to zero.
Integration tests run the modules as scripts in a tmp dir with realistic
misaligned grids (weekly unrest vs event-level etas/dl).
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from src.evaluation.causal_signals import (  # noqa: E402
    SIGNAL_CONTRACTS,
    align_asof,
    climatology_benchmark,
    load_observation_end,
    load_temporal_markers,
    purge_main_split,
    purged_time_series_folds,
)

REPO_LAG_DAYS = yaml.safe_load(open(REPO_ROOT / "config.yaml"))["risk_chain"]["completeness_lag_days"]

MOD_RISK = "src.evaluation.probabilistic_early_warning"
MOD_CAL = "src.evaluation.final_probability_calibration"
MOD_OPS = "src.evaluation.operational_alert_system"


# ---------- unit tests: purge ----------

def test_purge_excludes_rows_whose_label_window_intersects_val_fold():
    times = pd.Series(pd.date_range("2024-01-01", periods=60, freq="1D"))
    horizon = 7
    folds = purged_time_series_folds(times, horizon_days=horizon, n_splits=3)
    assert len(folds) == 3
    for tr, va in folds:
        va_start = times.iloc[va[0]]
        # STRICT boundary: label window (t, t+7d] must end STRICTLY before va_start;
        # t+horizon == va_start is still leakage (event exactly at fold start is in the fold)
        assert (times.iloc[tr] + pd.Timedelta(days=horizon) < va_start).all(), \
            "purge insufficiente: boundary <= invece di < (t+horizon == va_start e' leakage)"


def test_purge_boundary_strict_excludes_touching_row():
    # fold val starting at day 30; train row at day 23 has label window (23, 30]
    # which includes day 30 == va_start -> must be purged
    times = pd.Series(pd.date_range("2024-01-01", periods=60, freq="1D"))
    folds = purged_time_series_folds(times, horizon_days=7, n_splits=3)
    for tr, va in folds:
        va_start = times.iloc[va[0]]
        touching = np.where(times.iloc[tr] + pd.Timedelta(days=7) == va_start)[0]
        assert len(touching) == 0, "row con t+horizon == va_start non purgata (boundary errato)"


def test_purge_main_split_excludes_embargo_band():
    times = pd.Series(pd.date_range("2024-01-01", periods=100, freq="1D"))
    split_idx = 80
    purged, n_purged = purge_main_split(times, split_idx, horizon_days=7)
    test_start = times.iloc[split_idx]
    # no train row may have a label window touching the test period
    assert (times.iloc[purged] + pd.Timedelta(days=7) < test_start).all()
    assert n_purged == 7  # days 73..79 (t+7 >= day 80)


def test_purge_differs_from_plain_split():
    # without purge, the last train rows would have label windows inside the val fold
    times = pd.Series(pd.date_range("2024-01-01", periods=60, freq="1D"))
    from sklearn.model_selection import TimeSeriesSplit
    plain = list(TimeSeriesSplit(n_splits=3).split(np.arange(60)))
    purged = purged_time_series_folds(times, horizon_days=7, n_splits=3)
    for (tr_p, va), (tr_0, _) in zip(purged, plain):
        assert len(tr_p) < len(tr_0)  # purge removed rows


# ---------- unit tests: climatology benchmark ----------

def test_climatology_uses_train_only_and_reports_bss():
    y_train = np.array([0, 0, 0, 1])          # base rate 0.25
    y_test = np.array([1, 1, 0, 0])
    p_test = np.array([0.9, 0.9, 0.1, 0.1])
    b = climatology_benchmark(y_train, y_test, p_test)
    assert b["base_rate_train"] == pytest.approx(0.25)          # NOT test mean (0.5)
    assert b["brier_climatology"] == pytest.approx(np.mean((y_test - 0.25) ** 2))
    assert b["brier_model"] == pytest.approx(np.mean((y_test - p_test) ** 2))
    assert b["bss"] == pytest.approx(1 - b["brier_model"] / b["brier_climatology"])


def test_negative_bss_is_reported_not_hidden():
    y_train = np.array([0, 0, 1, 1])          # base 0.5
    y_test = np.array([1, 1, 0, 0])           # clim brier = 0.25
    p_test = np.array([0.0, 0.0, 1.0, 1.0])   # perfectly wrong -> brier 1.0
    b = climatology_benchmark(y_train, y_test, p_test)
    assert b["bss"] < 0 and b["bss"] == pytest.approx(1 - 1.0 / 0.25)


# ---------- unit tests: observation_end ----------


def test_observation_end_not_guessed_from_max_timestamp(tmp_path):
    f = tmp_path / "observation_end.txt"
    f.write_text("2026-12-22T06:30:33")
    assert load_observation_end(str(f)) == pd.Timestamp("2026-12-22T06:30:33")


# ---------- unit tests: missing != zero ----------

def test_align_asof_keeps_missing_flag_and_never_silent_zero(tmp_path):
    grid = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=10, freq="7D")})
    sig = pd.DataFrame({"time": pd.to_datetime(["2024-01-02", "2024-01-16", "2024-01-30"]),
                        "flag": [1, 1, 1]})
    merged, cov = align_asof(grid, sig.rename(columns={"flag": "dl_is_anomaly"}), on="time",
                             cols=["dl_is_anomaly"], tolerance="7D", min_coverage=0.3)
    assert cov["dl_is_anomaly"] == pytest.approx(0.3)  # coverage per colonna (dict)
    assert merged["dl_is_anomaly"].isna().sum() == 7            # absent != zero
    assert merged["dl_is_anomaly_missing"].sum() == 7            # explicit missing flag
    # impute_zero only for binary flags, after coverage check; flag column preserved
    # dl_is_anomaly is "unknown" in the registry: impute_zero=True without no_event semantics must raise
    with pytest.raises(RuntimeError, match="no_event|override"):
        align_asof(grid, sig.rename(columns={"flag": "dl_is_anomaly"}), on="time",
                   cols=["dl_is_anomaly"], tolerance="7D", min_coverage=0.3, impute_zero=True)


def test_align_asof_low_coverage_raises(tmp_path):
    grid = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=10, freq="7D")})
    sig = pd.DataFrame({"time": pd.to_datetime(["2030-01-01"]), "flag": [1]})
    with pytest.raises(RuntimeError, match="refusing"):
        align_asof(grid, sig, on="time", cols=["flag"], tolerance="7D", min_coverage=0.5)


def test_align_asof_rejects_null_in_present_and_non_binary(tmp_path):
    grid = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=10, freq="7D")})
    # present-but-null value -> must raise, never become zero
    sig_null = pd.DataFrame({"time": pd.to_datetime(["2024-01-02", "2024-01-09"]),
                             "dl_is_anomaly": [1.0, np.nan]})
    with pytest.raises(RuntimeError, match="present-but-null|not zero"):
        align_asof(grid, sig_null, on="time", cols=["dl_is_anomaly"], tolerance="7D",
                   min_coverage=0.1, impute_zero=True)
    # non-binary column with impute_zero=True -> must raise
    SIGNAL_CONTRACTS["cont_test"] = {"absence_semantics": "no_event", "provenance": "test"}
    try:
        sig_cont = pd.DataFrame({"time": pd.date_range("2024-01-02", periods=10, freq="7D"),
                                 "cont_test": np.linspace(0.1, 2.0, 10)})
        with pytest.raises(RuntimeError, match="not binary"):
            align_asof(grid, sig_cont, on="time", cols=["cont_test"], tolerance="7D",
                       min_coverage=0.5, impute_zero=True)
    finally:
        del SIGNAL_CONTRACTS["cont_test"]


def test_align_asof_coverage_per_column(tmp_path):
    grid = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=10, freq="7D")})
    SIGNAL_CONTRACTS["ok"] = {"absence_semantics": "unknown", "provenance": "test"}
    SIGNAL_CONTRACTS["bad"] = {"absence_semantics": "unknown", "provenance": "test"}
    try:
        sig = pd.DataFrame({
            "time": pd.date_range("2024-01-02", periods=10, freq="7D"),
            "ok": [1.0] * 10,
            "bad": [np.nan] * 10,  # present rows but all null -> coverage 0 + null-in-present
        })
        with pytest.raises(RuntimeError):
            align_asof(grid, sig, on="time", cols=["ok", "bad"], tolerance="7D",
                       min_coverage=0.5)
    finally:
        del SIGNAL_CONTRACTS["ok"], SIGNAL_CONTRACTS["bad"]



# ---------- integration tests (subprocess, realistic misaligned grids) ----------

def _make_synthetic_processed(base: Path, *, with_dl: bool = True,
                              dl_year: int = 2024, min_mag: float = 1.5):
    proc = base / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)

    times = pd.date_range("2024-01-01", periods=104, freq="7D")  # weekly grid
    idx = pd.Series(range(len(times)), index=times)

    unrest = pd.DataFrame({
        "time": times,
        "unrest_index": idx.rolling(4).mean().fillna(0.0) + 0.1 * idx.values,
    })
    unrest.to_csv(proc / "unrest_index.csv", index=False)

    # config.yaml in cwd (modules are fail-closed on config): lag = repo value
    (base / "config.yaml").write_text(f"risk_chain:\n  completeness_lag_days: {REPO_LAG_DAYS}\n")
    # three distinct temporal markers; cutoff = grid end - config lag (invariants hold)
    (proc / "query_end.txt").write_text(times[-1].isoformat())
    (proc / "observation_end.txt").write_text(times[-1].isoformat())
    (proc / "completeness_cutoff.txt").write_text((times[-1] - pd.Timedelta(days=REPO_LAG_DAYS)).isoformat())

    ev_times = pd.date_range(f"{dl_year}-01-03 06:12:33", periods=73, freq="10D")
    mags = [2.0, 1.0, 2.5, 1.2, 3.0, 1.1] * 13
    etas = pd.DataFrame({
        "time": ev_times,
        "magnitude": [m if m >= min_mag else 1.0 for m in mags[:len(ev_times)]],
    })
    etas.to_csv(proc / "etas_output.csv", index=False)

    if with_dl:
        dl_times = pd.date_range(f"{dl_year}-01-02 03:45:00", periods=120, freq="6D")
        dl = pd.DataFrame({"time": dl_times,
                           "dl_is_anomaly": (np.arange(120) % 7 == 0).astype(int)})
        dl.to_csv(proc / "dl_anomalies.csv", index=False)


def _run_module(mod: str, cwd: Path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-m", mod], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


def test_happy_path_realistic_misaligned_grids(tmp_path):
    _make_synthetic_processed(tmp_path)
    for mod in (MOD_RISK, MOD_CAL, MOD_OPS):
        r = _run_module(mod, tmp_path)
        assert r.returncode == 0, f"{mod} failed:\n{r.stdout}\n{r.stderr}"

    risk = pd.read_csv(tmp_path / "data/processed/probabilistic_risk_score.csv")
    cal = pd.read_csv(tmp_path / "data/processed/probabilistic_risk_score_calibrated.csv")
    ops = pd.read_csv(tmp_path / "data/processed/operational_alert_system.csv")
    assert list(risk.columns) == ["time", "p_event", "p_event_oof"]
    assert list(cal.columns) == ["time", "p_event", "p_calibrated"]
    assert list(ops.columns) == ["time", "p_calibrated", "alert_level"]
    assert risk["p_event"].between(0, 1).all()
    assert cal["p_calibrated"].between(0, 1).all()
    assert set(ops["alert_level"]).issubset({"GREEN", "YELLOW", "RED"})
    assert len(risk) == len(cal) == len(ops) == 104


def test_censoring_benchmark_purge_in_logs(tmp_path):
    _make_synthetic_processed(tmp_path)
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "completeness_cutoff=" in r.stdout
    assert "Right-censored rows excluded" in r.stdout
    import re as _re
    m = _re.search(r"Right-censored rows excluded from fit/metrics: (\d+)", r.stdout)
    assert m and int(m.group(1)) > 0  # synthetic: cutoff 14d before grid end -> censored rows exist
    assert "purge embargo band" in r.stdout          # purge sullo split principale
    assert "OOF with purged folds" in r.stdout and "per-fold normalization" in r.stdout
    assert "BSS=" in r.stdout                     # climatology benchmark reported
    assert "coverage=" in r.stdout                # alignment coverage reported
    r2 = _run_module(MOD_CAL, tmp_path)
    assert r2.returncode == 0, r2.stderr
    assert "BSS=" in r2.stdout and "Brier calibrated (test)" in r2.stdout


def test_low_coverage_fails_closed(tmp_path):
    _make_synthetic_processed(tmp_path, dl_year=2030)  # dl grid years away -> coverage ~0
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert "coverage" in r.stdout + r.stderr
    assert not (tmp_path / "data/processed/probabilistic_risk_score.csv").exists()


def test_temporal_markers_invariants(tmp_path):
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    qe = pd.Timestamp("2026-12-24T06:00:00")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("risk_chain:\n  completeness_lag_days: 23\n")
    def write(oe, cc):
        (proc / "query_end.txt").write_text(qe.isoformat())
        (proc / "observation_end.txt").write_text(oe.isoformat())
        (proc / "completeness_cutoff.txt").write_text(cc.isoformat())
    # consistent -> ok
    write(qe, qe - pd.Timedelta(days=23))
    m = load_temporal_markers(proc_dir=str(proc), config_path=str(cfg))
    assert m["query_end"] == qe and m["lag_days"] == 23
    # observation_end > query_end -> fail
    write(qe + pd.Timedelta(days=1), qe - pd.Timedelta(days=23))
    with pytest.raises(RuntimeError, match="observation_end"):
        load_temporal_markers(proc_dir=str(proc), config_path=str(cfg))
    # cutoff != query_end - lag -> fail
    write(qe, qe - pd.Timedelta(days=10))
    with pytest.raises(RuntimeError, match="completeness_cutoff"):
        load_temporal_markers(proc_dir=str(proc), config_path=str(cfg))
    # cutoff after query_end (impossible date) -> fail
    write(qe, qe + pd.Timedelta(days=1))
    with pytest.raises(RuntimeError, match="impossible|completeness_cutoff"):
        load_temporal_markers(proc_dir=str(proc), config_path=str(cfg))


def test_inconsistent_marker_fails_module(tmp_path):
    # integration: cutoff incoerente con query_end - lag -> il modulo deve fallire
    _make_synthetic_processed(tmp_path)
    proc = tmp_path / "data/processed"
    qe = pd.Timestamp((proc / "query_end.txt").read_text().strip())
    (proc / "completeness_cutoff.txt").write_text((qe - pd.Timedelta(days=5)).isoformat())  # lag errato
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert "inconsistent" in r.stderr or "completeness_cutoff" in r.stderr


def test_temporal_markers_fail_closed_without_config(tmp_path):
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    qe = pd.Timestamp("2026-12-24T06:00:00")
    (proc / "query_end.txt").write_text(qe.isoformat())
    (proc / "observation_end.txt").write_text(qe.isoformat())
    (proc / "completeness_cutoff.txt").write_text((qe - pd.Timedelta(days=23)).isoformat())
    with pytest.raises(RuntimeError, match="config not found"):
        load_temporal_markers(proc_dir=str(proc), config_path=str(tmp_path / "nope.yaml"))


def test_pipeline_lag_config_is_mandatory_no_fallback():
    # regression guard: run_pipeline non deve avere fallback a 14 (o altri default) sul lag
    src = (REPO_ROOT / "run_pipeline.py").read_text(encoding="utf-8")
    assert "completeness_lag_days', 14" not in src
    assert "completeness_lag_days', 23)" not in src  # _check_risk_inputs senza default
    assert "OBBLIGATORIA" in src  # fail-closed esplicito
    cfg = yaml.safe_load(open(REPO_ROOT / "config.yaml"))
    lag = cfg["risk_chain"]["completeness_lag_days"]
    assert isinstance(lag, int) and not isinstance(lag, bool) and lag > 0


@pytest.mark.parametrize("bad", [0, -1, 1.5, "23", True])
def test_temporal_markers_reject_invalid_lag(tmp_path, bad):
    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    qe = pd.Timestamp("2026-12-24T06:00:00")
    (proc / "query_end.txt").write_text(qe.isoformat())
    (proc / "observation_end.txt").write_text(qe.isoformat())
    (proc / "completeness_cutoff.txt").write_text((qe - pd.Timedelta(days=23)).isoformat())
    cfg = tmp_path / "config.yaml"
    cfg.write_text("risk_chain:\n  completeness_lag_days: " + repr(bad) + "\n")
    with pytest.raises(RuntimeError, match="intero positivo"):
        load_temporal_markers(proc_dir=str(proc), config_path=str(cfg))


def test_missing_temporal_markers_fail(tmp_path):
    _make_synthetic_processed(tmp_path)
    (tmp_path / "data/processed/completeness_cutoff.txt").unlink()
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert "completeness_cutoff" in r.stderr
    # observation_end removed -> also fails
    _make_synthetic_processed(tmp_path)
    (tmp_path / "data/processed/observation_end.txt").unlink()
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert "observation_end" in r.stderr


def test_completeness_cutoff_drives_censoring(tmp_path):
    # marker relations + censoring must depend on completeness_cutoff ONLY
    import re as _re
    _make_synthetic_processed(tmp_path)
    proc = tmp_path / "data/processed"
    markers = load_temporal_markers(proc_dir=str(proc), config_path=str(REPO_ROOT / "config.yaml"))
    assert markers["completeness_cutoff"] == pd.Timestamp("2025-12-22") - pd.Timedelta(days=REPO_LAG_DAYS)
    cut0 = markers["completeness_cutoff"]

    def censored_count():
        r = _run_module(MOD_RISK, tmp_path)
        assert r.returncode == 0, r.stderr
        m = _re.search(r"Right-censored rows excluded from fit/metrics: (\d+)", r.stdout)
        return int(m.group(1))

    n0 = censored_count()
    # move ONLY observation_end earlier (still <= query_end, invariants hold) -> censoring unchanged
    (proc / "observation_end.txt").write_text((pd.Timestamp("2025-12-22") - pd.Timedelta(days=30)).isoformat())
    assert censored_count() == n0
    # move query_end AND completeness_cutoff together by -7d (invariants still hold) -> more rows censored
    qe0 = pd.Timestamp((proc / "query_end.txt").read_text().strip())
    (proc / "query_end.txt").write_text((qe0 - pd.Timedelta(days=7)).isoformat())
    (proc / "completeness_cutoff.txt").write_text((cut0 - pd.Timedelta(days=7)).isoformat())
    assert censored_count() > n0


# ---------- absence semantics contract ----------

def test_absence_semantics_error_raises_on_absent(tmp_path):
    # unrest_index is registered as "error" in SIGNAL_CONTRACTS
    grid = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=10, freq="7D")})
    sig = pd.DataFrame({"time": pd.to_datetime(["2024-01-02"]), "unrest_index": [1.0]})  # 1/10 matched
    with pytest.raises(RuntimeError, match="contract violation"):
        align_asof(grid, sig, on="time", cols=["unrest_index"], tolerance="7D",
                   min_coverage=0.05)  # registry semantics=error, no override


def test_registry_is_binding_override_raises(tmp_path):
    # dl_is_anomaly is registered "unknown"; passing "no_event" must raise
    grid = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=10, freq="7D")})
    sig = pd.DataFrame({"time": pd.to_datetime(["2024-01-02"]), "dl_is_anomaly": [1.0]})
    with pytest.raises(RuntimeError, match="override not allowed"):
        align_asof(grid, sig, on="time", cols=["dl_is_anomaly"], tolerance="7D",
                   min_coverage=0.05, impute_zero=True, absence_semantics="no_event")


def test_absence_semantics_unknown_keeps_missing_never_zero(tmp_path):
    # dl_is_anomaly: registry says "unknown" (provenance: one row per day in the generator)
    assert SIGNAL_CONTRACTS["dl_is_anomaly"]["absence_semantics"] == "unknown"
    assert "deep_learning_models" in SIGNAL_CONTRACTS["dl_is_anomaly"]["provenance"]
    grid = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=10, freq="7D")})
    sig = pd.DataFrame({"time": pd.to_datetime(["2024-01-02", "2024-01-09"]), "dl_is_anomaly": [1.0, 1.0]})
    merged, cov = align_asof(grid, sig, on="time", cols=["dl_is_anomaly"], tolerance="7D",
                             min_coverage=0.1)  # registry semantics=unknown, no override
    assert merged["dl_is_anomaly"].isna().sum() == 8          # absent kept as NaN, NOT zero
    assert merged["dl_is_anomaly_missing"].sum() == 8
    assert (merged.loc[merged["dl_is_anomaly"].notna(), "dl_is_anomaly"] == 1).all()


def test_absence_semantics_no_event_imputes_only_binary(tmp_path):
    # no_event path exists but only for a signal REGISTERED as no_event (monkeypatch a test entry)
    SIGNAL_CONTRACTS["test_flag"] = {"absence_semantics": "no_event", "provenance": "test"}
    try:
        grid = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=10, freq="7D")})
        sig = pd.DataFrame({"time": pd.to_datetime(["2024-01-02", "2024-01-09"]), "test_flag": [1.0, 0.0]})
        merged, cov = align_asof(grid, sig, on="time", cols=["test_flag"], tolerance="7D",
                                 min_coverage=0.1, impute_zero=True)
        assert merged["test_flag"].isna().sum() == 0       # absent -> 0 per contratto no_event
        assert merged["test_flag_missing"].sum() == 8     # flag still records what was absent
    finally:
        del SIGNAL_CONTRACTS["test_flag"]


def test_missing_input_fails_closed(tmp_path):
    _make_synthetic_processed(tmp_path, with_dl=False)
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert not (tmp_path / "data/processed/probabilistic_risk_score.csv").exists()


def test_single_class_labels_fail(tmp_path):
    _make_synthetic_processed(tmp_path, min_mag=99.0)
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert "No events" in r.stdout + r.stderr
