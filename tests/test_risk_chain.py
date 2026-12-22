"""
Integration tests for the risk-factor chain (PR #31 step 9.5, audit fixes):

    src.evaluation.probabilistic_early_warning   -> probabilistic_risk_score.csv
    src.evaluation.final_probability_calibration -> probabilistic_risk_score_calibrated.csv
    src.evaluation.operational_alert_system      -> operational_alert_system.csv

The modules are top-level scripts reading/writing `data/processed/*` relative to
cwd, so each test builds a synthetic `data/processed` inside a tmp dir (with
REALISTIC misaligned time grids: weekly unrest vs event-level dl/etas) and runs
the modules with cwd=tmp and PYTHONPATH=<repo root>.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

MOD_RISK = "src.evaluation.probabilistic_early_warning"
MOD_CAL = "src.evaluation.final_probability_calibration"
MOD_OPS = "src.evaluation.operational_alert_system"


def _make_synthetic_processed(base: Path, *, with_dl: bool = True,
                              dl_offset_days: int = 0, dl_year: int = 2024,
                              min_mag: float = 1.5):
    """Realistic grids: weekly unrest_index; event-level etas/dl (NOT coincident)."""
    proc = base / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)

    times = pd.date_range("2024-01-01", periods=104, freq="7D")  # 2 years, weekly
    idx = pd.Series(range(len(times)), index=times)

    unrest = pd.DataFrame({
        "time": times,
        "unrest_index": idx.rolling(4).mean().fillna(0.0) + 0.1 * idx.values,
    })
    unrest.to_csv(proc / "unrest_index.csv", index=False)

    # event-level catalog: one event every ~10 days on its own (event) grid
    ev_times = pd.date_range(f"{dl_year}-01-03 06:12:33", periods=73, freq="10D")
    mags = [2.0, 1.0, 2.5, 1.2, 3.0, 1.1] * 13
    etas = pd.DataFrame({
        "time": ev_times,
        "magnitude": [m if m >= min_mag else 1.0 for m in mags[:len(ev_times)]],
    })
    etas.to_csv(proc / "etas_output.csv", index=False)

    if with_dl:
        # dl anomalies on an event-level grid, shifted off the weekly grid
        dl_times = pd.date_range(f"{dl_year}-01-02 03:45:00", periods=120, freq="6D") + pd.Timedelta(days=dl_offset_days)
        dl = pd.DataFrame({
            "time": dl_times,
            "dl_is_anomaly": (np.arange(120) % 7 == 0).astype(int),
        })
        dl.to_csv(proc / "dl_anomalies.csv", index=False)


def _run_module(mod: str, cwd: Path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", mod],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=300,
    )


def test_happy_path_realistic_misaligned_grids(tmp_path):
    _make_synthetic_processed(tmp_path, dl_offset_days=3)  # dl grid off the weekly grid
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


def test_alignment_coverage_is_reported_and_enforced(tmp_path):
    _make_synthetic_processed(tmp_path, dl_offset_days=3)
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode == 0, r.stderr
    # coverage of the event-level signal on the weekly grid must be reported...
    assert "Signal alignment 'dl_is_anomaly': coverage=" in r.stdout
    # ...and above the fail-closed threshold
    import re
    m = re.search(r"coverage=([0-9.]+)%", r.stdout)
    assert m and float(m.group(1)) >= 50.0


def test_low_coverage_fails_closed(tmp_path):
    # dl signal on a grid 6 years away -> coverage ~0 -> must refuse, not fill zeros
    _make_synthetic_processed(tmp_path, dl_year=2030)
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert "coverage" in r.stdout + r.stderr
    assert not (tmp_path / "data/processed/probabilistic_risk_score.csv").exists()


def test_causal_split_censoring_and_oof(tmp_path):
    _make_synthetic_processed(tmp_path)
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Train/test cutoff" in r.stdout
    assert "Brier (test, out-of-sample)" in r.stdout      # metrics only on test
    assert "right-censored rows excluded" in r.stdout       # fix 4: censoring
    assert "OOF probabilities generated" in r.stdout        # fix 3: out-of-fold

    risk = pd.read_csv(tmp_path / "data/processed/probabilistic_risk_score.csv")
    # OOF probabilities exist only within the train portion (first 80%), never on test
    assert risk["p_event_oof"].notna().sum() > 0
    assert risk["p_event_oof"].iloc[83:].isna().all()


def test_calibration_uses_oof_not_insample(tmp_path):
    _make_synthetic_processed(tmp_path)
    assert _run_module(MOD_RISK, tmp_path).returncode == 0
    r = _run_module(MOD_CAL, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Isotonic calibrator fit on" in r.stdout and "out-of-fold train rows" in r.stdout
    assert "Brier raw (test)" in r.stdout and "Brier calibrated (test)" in r.stdout


def test_missing_input_fails_closed(tmp_path):
    _make_synthetic_processed(tmp_path, with_dl=False)  # no dl_anomalies.csv
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert not (tmp_path / "data/processed/probabilistic_risk_score.csv").exists()


def test_single_class_labels_fail(tmp_path):
    _make_synthetic_processed(tmp_path, min_mag=99.0)  # no M>=1.5 -> all labels 0
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert "No events" in r.stdout + r.stderr
