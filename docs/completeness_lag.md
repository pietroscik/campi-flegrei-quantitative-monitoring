# Stima empirica della latenza di reporting del catalogo INGV

Il valore `risk_chain.completeness_lag_days` in `config.yaml` usa l'evidenza empirica
del repository stesso: il ritardo tra la data del dayrun (auto-commit su `main`)
e il "Data di riferimento" del report generato (ultimo dato effectively processato).

| Dayrun (commit) | Data run | Data di riferimento report | Lag (giorni) |
|---|---|---|---|
| 5117d73 | 2026-12-12 | 2026-11-21 | 21 |
| ef4c153 | 2026-12-13 | 2026-11-28 | 15 |
| 895679a | 2026-12-15 | 2026-11-28 | 17 |
| e49bfd0 / 70334de | 2026-12-16 | 2026-11-28 | 18 |
| 9b28a05 | 2026-12-17 | 2026-11-28 | 19 |
| 803c193 | 2026-12-18 | 2026-11-28 | 20 |
| ffea4a6 | 2026-12-19 | 2026-11-28 | 21 |
| 050fca1 | 2026-12-20 | 2026-11-28 | 22 |
| 08095e0 | 2026-12-21 | 2026-11-28 | 23 |
| 4f66ae9 | 2026-12-22 | 2026-12-05 | 17 |
| 0c52461 | 2026-12-23 | 2026-12-05 | 18 |

**Osservato**: lag 15–23 giorni, mediana ≈ 19 giorni.

`completeness_lag_days: 21` e' scelto come estremo superiore osservato (conservativo).
Non e' una misura assoluta di completezza del catalogo: e' un bound superiore
dell'errore di censura Based sui dati disponibili nel repo.

`completeness_cutoff = query_end - completeness_lag_days` e' il marker usato per la
censura a destra nelle etichette (vedi `src/evaluation/causal_signals.py`).
