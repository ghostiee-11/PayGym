# Calibration

PayGym fits two things from public data: the issuer side, from NPCI's monthly UPI remitter-bank statistics, and the shape and frequency of gateway outages, from public status pages. Everything else is a stated assumption, swept in experiments (see each scenario card).

Rebuild with `paygym data verify`, `paygym calibrate`, then `uv run python docs/figures.py`. The NPCI files are downloaded by hand (`data/SOURCES.md`). Fitted values are frozen in `src/paygym/calibration/snapshots/` under the date `2026-12-24`, and scenarios pin that date.

## Issuers (NPCI)

**Data.** 24 monthly files, Dec 2024 to Nov 2026, with each bank's volume, Approved %, BD (business declines, customer-caused) and TD (technical declines, bank-side). Fit window Dec 2024 to Dec 2025; held out Jan to Nov 2026 (D-13o).

**Model.** For each of the 20 largest banks by volume, the volume-weighted mean of BD and TD over the fit window. In the simulator, BD is the user-failure probability for UPI, and `TD / (1 - BD)` is the issuer-technical failure probability (D-13b). Bank weights are volume shares.

**Fit against the data** (predicted approval `1 - BD - TD` against each bank-month, volume-weighted mean absolute error):

| | Fit months | Held-out months |
|---|---|---|
| Raw | 0.80 pp | 2.42 pp |
| Each month's shift removed | 0.47 pp | 1.13 pp |
| Noise floor (month-to-month SD within the fit window) | 0.89 pp | |

![NPCI errors](img/npci_errors.png)

**Reading.** The fit-window error is below the noise floor, so a constant per-bank rate is as good as a static fit can be. The plan's ±0.5 pp target was below that floor and has been replaced by the four numbers above (D-13q). The held-out error is mostly one common shift: BD across these banks rose from 8.6% (Dec 2025) to 11.3% (Nov 2026). With that shift removed, held-out error is 1.13 pp. Month-level user-side drift is not modelled in this version.

**Engine check.** Running `issuer_outage-v1` for 600 s, the simulated BD and TD of each of the 20 banks match the fitted values they were given (max |z| 2.36 for BD and 2.26 for TD over 40 comparisons, consistent with sampling noise).

## Gateway outages (status pages)

**Data.** 75 production incidents with a duration above zero: Juspay (9, Feb 2024 to May 2026, from 25 notices with sandbox ones removed), Worldpay (43, last 6 weeks) and GoCardless (23, since Feb 2026). Derived table: `data/processed/outages.csv`.

**Durations.** Heavy-tailed. Juspay's median is 9 minutes against a mean of 70. Pooling log-durations with a per-provider mean gives a lognormal SD of 1.79.

| Test (pooled by PIT, Lilliefors-conservative) | KS D | p |
|---|---|---|
| Exponential with each provider's mean | 0.375 | < 1e-4 |
| Lognormal | 0.101 | 0.40 |

![Outage durations](img/outage_durations.png)

**Model.** Exponential holding times are rejected, so gateway regimes are semi-Markov: the degraded state's holding time is lognormal with SD 1.79 and the same mean as the transition rate implies (D-13r). Frequency and mean come from Juspay, the only Indian gateway with public history: 0.0134 incidents per day, mean 70 minutes.

**Limits.** Status pages under-report short blips, so the blip rate is swept, not fitted. Juspay contributes only 9 incidents; the frequency estimate is rough.

## Scenario checks

Each card lists a static-routing run that reproduces its story. The plots show the true success rate excluding user failures (from ground truth, 10 s windows) for static routing and for the best eligible gateway per attempt.

| Scenario | Plot |
|---|---|
| `ipl_surge-v1` | ![](img/scenario_ipl_surge-v1.png) |
| `issuer_outage-v1` | ![](img/scenario_issuer_outage-v1.png) |
| `slow_drift-v1` | ![](img/scenario_slow_drift-v1.png) |
| `fee_change-v1` | ![](img/scenario_fee_change-v1.png) |
| `flapping-v1` | ![](img/scenario_flapping-v1.png) |
| `upi_api_surge-v1` | ![](img/scenario_upi_api_surge-v1.png) |

## Performance

One `ipl_surge-v1` run with static routing (8.6M attempts) takes 27 s on an Apple Silicon laptop (arm64, 8 cores); 1M attempts take under 9 s, against a 60 s target.
