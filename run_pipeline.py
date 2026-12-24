import os

# Silenzia gli avvisi di TensorFlow (oneDNN, GPU, C++ logs)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import logging
import time
import traceback
import yaml
import pandas as pd
import sys
import subprocess
from src.ingestion.fetch_ingv import fetch_ingv_events, save_raw
from src.preprocessing.clean_catalog import build_catalog
from src.analysis.b_value import run_b_analysis
from src.analysis.anomaly_bvalue import run_anomaly
from src.analysis.multi_signal_model import run_multisignal
from src.analysis.early_warning import run_warning_system
from src.analysis.etas_mle import run_mle
from src.analysis.etas_model import run_etas
from src.deep_learning_models import run_dl_pipeline

try:
    from src.modeling.benioff import run_benioff_analysis
    from src.modeling.changepoint import run_changepoint_analysis
    from src.modeling.csd import run_csd_analysis
    from src.modeling.csi import run_csi_analysis
    from src.modeling.sarima import run_sarima_analysis
    MODELING_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Modeling modules not fully available: {e}")
    MODELING_AVAILABLE = False

from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def _check_risk_inputs(run_start, lag_days):
    """Precondizioni fail-closed per lo step 9.5: ogni input deve esistere,
    essere non vuoto, avere lo schema atteso ed essere fresco (prodotto in questo run)."""
    required = {
        "data/processed/unrest_index.csv": ["time", "unrest_index"],
        "data/processed/etas_output.csv": ["time", "magnitude"],
        "data/processed/dl_anomalies.csv": ["time", "dl_is_anomaly"],
        # changepoint_output.csv non e' più input della catena di rischio:
        # e' retrospettivo (CUSUM/PELT su tutta la serie) e viene sostituito
        # dal segnale causale in src/evaluation/causal_signals.py
    }
    # file testuali con i marker temporali espliciti (scrittura allo step 1)
    txt_required = {
        "data/processed/query_end.txt",
        "data/processed/observation_end.txt",
        "data/processed/completeness_cutoff.txt",
    }
    problems = []
    for path, cols in required.items():
        if not os.path.exists(path):
            problems.append(f"{path} mancante")
            continue
        df_in = pd.read_csv(path)
        if df_in.empty:
            problems.append(f"{path} vuoto")
            continue
        missing_cols = [c for c in cols if c not in df_in.columns]
        if missing_cols:
            problems.append(f"{path} colonne mancanti: {missing_cols}")
            continue
        if os.path.getmtime(path) < run_start:
            problems.append(f"{path} non fresco (mtime prima dell'avvio del run)")
    marker_vals = {}
    for path in txt_required:
        if not os.path.exists(path):
            problems.append(f"{path} mancante (marker temporali espliciti richiesti)")
            continue
        raw = open(path).read().strip()
        try:
            marker_vals[path] = pd.to_datetime(raw)
        except Exception:
            problems.append(f"{path} non parseabile come data: {raw!r}")
            continue
        if os.path.getmtime(path) < run_start:
            problems.append(f"{path} non fresco (mtime prima dell'avvio del run)")
    # invarianti fra i marker: observation_end <= query_end; completeness_cutoff == query_end - lag
    if len(marker_vals) == 3:
        qe = marker_vals["data/processed/query_end.txt"]
        oe = marker_vals["data/processed/observation_end.txt"]
        cc = marker_vals["data/processed/completeness_cutoff.txt"]
        if oe > qe:
            problems.append(f"observation_end {oe} > query_end {qe}")
        if cc > qe:
            problems.append(f"completeness_cutoff {cc} dopo query_end {qe} (impossibile)")
        if cc != qe - timedelta(days=lag_days):
            problems.append(f"completeness_cutoff {cc} != query_end {qe} - {lag_days}d (config lag)")
    if problems:
        raise RuntimeError("Step 9.5 input non validi (fail-closed): " + "; ".join(problems))

def pipeline():
    logging.info("[PIPELINE START]")
    run_start = time.time()

    # Assicurati che le cartelle di output esistano
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # Load configuration
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    try:
        # 1. INGESTION
        logging.info("Step 1: Ingestion...")
        
        # Use configurable temporal window (default to long-term for statistical validity)
        window_type = config.get('data', {}).get('temporal_window', 'long_term')
        window_days_map = {
            'short_term': config['data']['temporal_windows']['short_term'],
            'medium_term': config['data']['temporal_windows']['medium_term'],
            'long_term': config['data']['temporal_windows']['long_term'],
            'historical': None  # No limit - all available data
        }
        
        end = datetime.now()
        days_to_fetch = window_days_map.get(window_type, config['data']['temporal_windows']['long_term'])
        
        if days_to_fetch is None:
            # Historical mode: fetch maximum available data (e.g., 20+ years)
            start = end - timedelta(days=7300)  # 20 years default for historical
            logging.info(f"Using HISTORICAL window: 20+ years ({start.date()} to {end.date()})")
        else:
            start = end - timedelta(days=days_to_fetch)
            logging.info(f"Using {window_type.upper()} window: {days_to_fetch} days ({start.date()} to {end.date()})")

        # Chunking requests to avoid INGV API limits
        chunk_size_days = 365
        current_start = start
        dfs = []
        
        while current_start < end:
            current_end = min(current_start + timedelta(days=chunk_size_days), end)
            logging.info(f"Fetching API chunk: {current_start.date()} to {current_end.date()}")
            chunk_df = fetch_ingv_events(
                starttime=current_start.isoformat(),
                endtime=current_end.isoformat(),
                minmag=config['b_value']['m0'],
                maxlat=config['data']['bbox']['max_lat'],
                minlat=config['data']['bbox']['min_lat'],
                maxlon=config['data']['bbox']['max_lon'],
                minlon=config['data']['bbox']['min_lon']
            )
            if chunk_df is not None and not chunk_df.empty:
                dfs.append(chunk_df)
            current_start = current_end
            
        if not dfs:
            raise ValueError("No data retrieved from INGV API.")
            
        df = pd.concat(dfs, ignore_index=True)

        save_raw(df)

        # Three distinct temporal markers for the risk chain (written at fetch time):
        #  query_end            = end of the INGV API request
        #  observation_end      = upper bound of observable time (API query end; NOT last event ts)
        #  completeness_cutoff  = query_end - completeness_lag_days: EXPERIMENTAL ESTIMATE
        #                         (proxy-based, NOT a completeness guarantee) of the last
        #                         instant with sufficiently complete labels
        # OBBLIGATORIO e validato: niente fallback. Chiave mancante o non intera positiva -> fail-closed.
        try:
            lag_days = config['risk_chain']['completeness_lag_days']
        except (KeyError, TypeError):
            raise RuntimeError("config mancante: risk_chain.completeness_lag_days è OBBLIGATORIA (fail-closed, no default)")
        if not isinstance(lag_days, int) or isinstance(lag_days, bool) or lag_days <= 0:
            raise RuntimeError(f"risk_chain.completeness_lag_days deve essere un intero positivo, trovato: {lag_days!r}")
        completeness_cutoff = end - timedelta(days=lag_days)
        with open("data/processed/query_end.txt", "w") as f:
            f.write(end.isoformat())
        with open("data/processed/observation_end.txt", "w") as f:
            f.write(end.isoformat())
        with open("data/processed/completeness_cutoff.txt", "w") as f:
            f.write(completeness_cutoff.isoformat())
        with open("data/processed/observation_end.meta.txt", "w") as f:
            f.write("query_end = INGV API request end.\n"
                    "observation_end = query_end (upper bound of observable time, NOT last event ts, NOT completeness).\n"
                    f"completeness_cutoff = query_end - {lag_days}d (risk_chain.completeness_lag_days): "
                    "EXPERIMENTAL ESTIMATE (proxy-based, NOT a completeness guarantee) of the last instant "
                    "with sufficiently complete labels; censoring uses THIS.\n"
                    "INGV reporting latency means true completeness may be earlier.\n"
                    f"Lag value justified empirically in docs/completeness_lag.md "
                    f"(observed 15-23d, median ~19d on dayruns 12-12..23-12); {lag_days}d = upper observed bound.\n")

        # 2. CLEANING
        logging.info("Step 2: Cleaning...")
        clean_df = build_catalog("data/raw/ingv_events.csv")

        # 3. B-VALUE with configurable window sizes
        logging.info("Step 3: B-Value Analysis...")
        window_events = config['b_value'].get('window_events_medium', 300)
        m0 = config['b_value']['m0']
        run_b_analysis(window_events=window_events, m0=m0, config=config)

        # 4. ANOMALY
        logging.info("Step 4: Anomaly Detection...")
        run_anomaly()

        # 5. MULTI-SIGNAL
        logging.info("Step 5: Multi-Signal Model...")
        run_multisignal()

        # 6. ETAS MLE
        logging.info("Step 6: ETAS MLE & Intensity Modeling...")
        run_mle()
        run_etas()

        # 7. DEEP LEARNING
        logging.info("Step 7: Deep Learning Forecasting & Anomalies...")
        run_dl_pipeline()

        # 8. EARLY WARNING
        logging.info("Step 8: Early Warning System (Hybrid)...")
        run_warning_system()

        # 9. ADVANCED MODELING
        if MODELING_AVAILABLE:
            logging.info("Step 9: Advanced Modeling (CSD, CSI, Benioff, SARIMA, Changepoint)...")
            run_benioff_analysis()
            run_changepoint_analysis()
            run_csd_analysis()
            run_csi_analysis()
            run_sarima_analysis()
        else:
            logging.warning("Skipping Advanced Modeling due to missing dependencies.")

        # 9.5. RISK FACTORS (probabilistic risk score + operational alert system)
        # Nota: richiede changepoint_output.csv (step 9), quindi gira dopo il modeling.
        # Fail-closed: se un input manca o non e' fresco la pipeline fallisce (no output stanti).
        logging.info("Step 9.5: Risk Factors (probabilistic score & operational alerts)...")
        _check_risk_inputs(run_start, config['risk_chain']['completeness_lag_days'])  # già validato sopra
        for mod in [
            "src.evaluation.probabilistic_early_warning",   # -> probabilistic_risk_score.csv
            "src.evaluation.final_probability_calibration",  # -> probabilistic_risk_score_calibrated.csv
            "src.evaluation.operational_alert_system",       # -> operational_alert_system.csv
        ]:
            subprocess.run([sys.executable, "-m", mod], check=True)

        # 10. VALIDATION
        logging.info("Step 10: Running Validation Engine...")
        # Eseguito come modulo per permettere l'importazione da src.deep_learning_models
        subprocess.run([sys.executable, "-m", "src.validation_engine"])

        # 11. FIGURES & REPORT
        logging.info("Step 11: Generating Figures and Reports...")
        subprocess.run([sys.executable, "scripts/generate_paper_figures.py"])
        subprocess.run([sys.executable, "scripts/generate_summary_figure.py"])
        subprocess.run([sys.executable, "scripts/generate_report.py"])

        logging.info("[PIPELINE COMPLETE]")
    except Exception as e:
        logging.error(f"[PIPELINE FAILED] Error: {e}")
        logging.error(traceback.format_exc())
        raise  # fail-closed: exit code non-zero cosi' CI/workflow rilevano il fallimento


if __name__ == "__main__":
    pipeline()
