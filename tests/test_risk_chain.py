"""
Integration tests for the risk-factor chain (PR #31 step 9.5):

    src.evaluation.probabilistic_early_warning   -> probabilistic_risk_score.csv
    src.evaluation.final_probability_calibration -> probabilistic_risk_score_calibrated.csv
    src.evaluation.operational_alert_system        -> operational_alert_system.csv

The modules are top-level scripts reading/writing `data/processed/*` relative to
the current working directory, so each test builds a synthetic `data/processed`
inside a tmp dir and runs the modules with cwd=tmp and PYTHONPATH=<repo root>.
"""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

MOD_RISK = "src.evaluation.probabilistic_early_warning"
MOD_CAL = "src.evaluation.final_probability_calibration"
MOD_OPS = "src.evaluation.operational_alert_system"


def _make_synthetic_processed(base: Path, *, with_changepoint: bool = True,
                              min_mag: float = 1.5, shift_dl: bool = False):
    proc = base / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)

    times = pd.date_range("2024-01-01", periods=104, freq="7D")  # 2 years, weekly
    rng = pd.Series(range(len(times)), index=times)

    unrest = pd.DataFrame({
        "time": times,
        "unrest_index": rng.rolling(4).mean().fillna(0.0) + 0.1 * rng.values,
    })
    unrest.to_csv(proc / "unrest_index.csv", index=False)

    # event-level catalog: one event every ~10 days, magnitudes cycling
    ev_times = pd.date_range("2024-01-03", periods=73, freq="10D")
    mags = [2.0, 1.0, 2.5, 1.2, 3.0, 1.1] * 13
    etas = pd.DataFrame({
        "time": ev_times,
        "magnitude": [m if m >= min_mag else 1.0 for m in mags[:len(ev_times)]],
    })
    etas.to_csv(proc / "etas_output.csv", index=False)

    dl_times = times + pd.Timedelta(days=1) if shift_dl else times
    dl = pd.DataFrame({
        "time": dl_times,
        "dl_is_anomaly": (rng.values % 7 == 0).astype(int),
    })
    dl.to_csv(proc / "dl_anomalies.csv", index=False)

    if with_changepoint:
        cp = pd.DataFrame({
            "time": times,
            "changepoint": (rng.values % 13 == 0).astype(int),
        })
        cp.to_csv(proc / "changepoint_output.csv", index=False)


def _run_module(mod: str, cwd: Path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", mod],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=300,
    )


def test_happy_path_all_outputs(tmp_path):
    _make_synthetic_processed(tmp_path)
    for mod in (MOD_RISK, MOD_CAL, MOD_OPS):
        r = _run_module(mod, tmp_path)
        assert r.returncode == 0, f"{mod} failed:\n{r.stdout}\n{r.stderr}"

    risk = pd.read_csv(tmp_path / "data/processed/probabilistic_risk_score.csv")
    cal = pd.read_csv(tmp_path / "data/processed/probabilistic_risk_score_calibrated.csv")
    ops = pd.read_csv(tmp_path / "data/processed/operational_alert_system.csv")

    assert list(risk.columns) == ["time", "p_event"]
    assert list(cal.columns) == ["time", "p_event", "p_calibrated"]
    assert list(ops.columns) == ["time", "p_calibrated", "alert_level"]
    assert risk["p_event"].between(0, 1).all()
    assert cal["p_calibrated"].between(0, 1).all()
    assert set(ops["alert_level"]).issubset({"GREEN", "YELLOW", "RED"})
    assert len(risk) == len(cal) == len(ops) == 104


def test_causal_split_is_logged_and_test_metrics_reported(tmp_path):
    _make_synthetic_processed(tmp_path)
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Train/test cutoff" in r.stdout
    assert "Brier (test, out-of-sample)" in r.stdout  # metriche solo su test


def test_missing_input_fails_closed(tmp_path):
    _make_synthetic_processed(tmp_path, with_changepoint=False)
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0  # fail-closed: no changepoint_output.csv -> error, no output
    assert not (tmp_path / "data/processed/probabilistic_risk_score.csv").exists()


def test_single_class_labels_fail(tmp_path):
    _make_synthetic_processed(tmp_path, min_mag=99.0)  # no M>=1.5 -> all labels 0
    r = _run_module(MOD_RISK, tmp_path)
    assert r.returncode != 0
    assert "No events" in r.stdout + r.stderr


def test_misaligned_timestamps_still_succeed(tmp_path):
    _make_synthetic_processed(tmp_path, shift_dl=True)  # dl times offset by 1 day
    for mod in (MOD_RISK, MOD_CAL, MOD_OPS):
        r = _run_module(mod, tmp_path)
        assert r.returncode == 0, f"{mod} failed:\n{r.stdout}\n{r.stderr}"
    ops = pd.read_csv(tmp_path / "data/processed/operational_alert_system.csv")
    assert len(ops) == 104
