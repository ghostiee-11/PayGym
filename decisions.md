# PayGym decisions

This log records every decision, why it was made, and the main alternative rejected. Keep each entry to one line. Add a new line before the code that depends on it lands. The full plan is in [`plans/execution-plan.md`](plans/execution-plan.md).

## Product
| ID | Decision | Why | Rejected |
|---|---|---|---|
| D-01 | Build a **testbed** (simulator + OPE benchmark), not another router | Routers already exist (Juspay OSS, Razorpay, Stripe, Adyen). An open environment with ground truth does not | Building "a bandit router", which would duplicate Juspay |
| D-02 | Name it **PayGym** | Short, and borrows the Gymnasium mental model. Free on PyPI (checked 2026-12-24) | RouteGym (less specific) |
| D-03 | Three target users: researchers, payments engineers, learners | Each has a distinct entry point: `make`, the BYOL CLI, tutorials | Researchers only, which gives no real-world pull |
| D-04 | Ship in public releases v0.1 → v0.2 → v0.3 → v1.0 | Each release is a working product plus a post, so momentum and feedback start early | One big-bang launch at the end |

## Modelling
| ID | Decision | Why | Rejected |
|---|---|---|---|
| D-05 | Success probability is a logit-additive model plus latent regimes | Interpretable, every term can be calibrated separately, and it is cheap to sample | A neural world model (can't be explained or calibrated) |
| D-06 | Regimes are a 3-state HMM plus OU drift plus scripted events | Covers sudden outages, slow drift and reproducible incidents (IPL) | Drift only, which misses sudden collapses |
| D-07 | **Capacity coupling** (overloading a gateway lowers its SR) | Real behaviour that punishes herding, and a blind spot of greedy routers | An exogenous world where routing has no effect |
| D-07a | Capacity penalty `k(ρ) = 1` up to capacity, `exp(-κ(ρ-1))` above it, with load over a 1 s window | One parameter, smooth, no penalty below capacity, and `κ` is easy to sweep | A logistic penalty (two parameters with no data to fit them) |
| D-08 | Separate gateway-caused from user-caused failures | Routing can't fix insufficient funds, so policies shouldn't be blamed for it | One "failure" label |
| D-09 | Delayed and pending outcomes through a delay queue | UPI pending and late success are real; immediate feedback flatters every policy | Immediate rewards |
| D-10 | **Common random numbers** per transaction | Coupled counterfactuals give low-variance policy comparisons | Independent draws (noisy comparisons) |
| D-10a | Per-transaction uniforms are pre-drawn per order for up to 3 attempts, indexed by order, not consumed in call order | Retries depend on outcomes; sequential draws would make one policy change shift every later draw and break CRN | Drawing uniforms lazily as attempts happen |
| D-11 | A policy's true value comes from a CRN rollout | Stays correct under capacity interference | Per-transaction counterfactuals (wrong when load matters) |
| D-11a | Dynamic oracle is per-bucket greedy water-filling on true `p` and `k`; regret uses expected, not realised, successes | Exact when gateway value is concave in load, checked by brute force otherwise; expected successes remove outcome noise from regret curves | Per-transaction argmax (wrong under capacity); realised-success regret (noisy) |
| D-12 | Scenarios are versioned (`ipl_surge-v1`) and frozen | Old results stay reproducible (the Gymnasium convention) | Mutable scenarios |
| D-13 | Every scenario has a "card" citing public sources and pinning a calibration snapshot | Answers the "it's just synthetic" criticism; old results stay reproducible | Undocumented parameters |
| D-13a | **Semi-synthetic: real public data sets the parameters, the simulator supplies the counterfactuals** | No public routing-log dataset exists, and real logs can't show what other gateways would have done anyway (the IHDP approach) | Purely invented parameters; waiting for a company to share logs |
| D-13b | NPCI BD/TD stats calibrate issuer rates; BD = user-caused, remitter-bank TD = **issuer-technical (not routing-fixable)**. Revised 2026-12-24 | Remitter-bank TD is the bank's own system failing; switching gateway does not avoid it. The earlier "TD = routing-fixable" mapping would have overstated what routing can win | TD = routing-fixable (the original mapping, wrong); treating every decline as a gateway failure |
| D-13g | Three failure classes: gateway-caused, issuer-technical, user-caused | Only the first is fixable by routing; the second needs its own class once TD maps there | Two classes (gateway vs everything else) |
| D-13h | Gateway×issuer interaction is a stated assumption, swept in P4, not "calibrated" | Its only public source is thin (one vendor claim so far), and it is the term that gives routing its value | Claiming it is calibrated; hiding it |
| D-13i | Quote outage-history spans as actually collected | Statuspage's `incidents.json` returns only recent incidents; claiming "2 years" without checking would be false | Assuming a span before the P0 audit |
| D-13j | NPCI files are downloaded by hand and verified by SHA-256; `paygym data fetch` never requests NPCI | NPCI's CDN refuses automated requests, and PayGym does not work around access controls | Scraping with a browser user agent |
| D-13k | The IPL collapse shape comes from published incident accounts, not NPCI monthly TD | Monthly TD is 0.0 to 0.6% and averages away 90-second collapses | Deriving acute events from monthly averages |
| D-13l | Ask NPCI in writing for permission to link to its statistics pages and publish derived tables | Its terms require written permission for internal links | Linking without asking |
| D-13m | Incident-shape targets (like 98.5% to 92%) are matched on success rate excluding user-caused failures; both rates are reported | NPCI BD alone is 5 to 24%, so a reported 98.5% cannot include customer declines | Matching the full success rate to 98.5% |
| D-13n | An NPCI file's month is the month selected on the page, not the month in its title; mismatches are logged in `data/npci_manifest.csv` | Two files (Sep 2025, Aug 2026) carry the wrong month in their title; their volumes confirm the selector month | Trusting the title row |
| D-13o | NPCI calibration window: Dec 2024 to Nov 2026 (24 months); fit on Dec 2024 to Dec 2025, hold out Jan to Nov 2026 | Earlier months link to the wrong file or crash the page; 13 fit and 11 held-out months is enough for the ±1 pp check | Waiting for older months; in-sample checks only |
| D-13p | NPCI files were fetched through the user's own browser with their approval, one page visit per file, never through the site's API | Same access a person has, at a person's pace | Scripting the JSON endpoint |
| D-13q | NPCI fit is a static per-bank mean; it is scored four ways (fit, held-out, each raw and with each month's shift removed) against the month-to-month noise floor, replacing the ±0.5 / ±1 pp targets. Fit 0.80 pp vs floor 0.89 pp; held-out 2.42 pp raw, 1.13 pp demeaned | Weighted BD rises from 8.6% to 11.3% over 2026, so held-out error is mostly a common drift, not bank structure; ±0.5 pp is below the noise floor and no static fit can reach it | Keeping unreachable targets; fitting a trend, deferred until a scenario needs user-side drift |
| D-13r | Gateway regimes are semi-Markov: degraded holding time is lognormal (sigma 1.79, pooled over 75 production incidents from Juspay, Worldpay and GoCardless) with the CTMC mean kept; frequency and mean come from Juspay only (0.0134 incidents per day, mean 70 min, median 9 min) | Exponential holding is rejected by KS (D 0.375, p < 1e-4); lognormal is not (D 0.10, p 0.40). Keeping the mean leaves rates and stationary shares unchanged | Plain CTMC with a documented mismatch; per-provider sigma (too few incidents) |
| D-13s | Network-wide failures (the UPI switch) are a scripted per-method failure probability, combined with the issuer term and logged as ISSUER_DOWN, so they stay non-routable | The April 2025 UPI outage hit every bank and gateway for UPI only; it is neither one issuer nor one gateway | A new failure code (schema change for one scenario); modelling it as a gateway offset on every gateway (would count as routable) |
| D-13c | Status-page incident histories calibrate outage frequency and duration, pooled across providers with a per-provider effect. Revised 2026-12-24 | The P0 audit found thin public history: Razorpay exposes no history, Juspay has 9 production incidents since 2024, Statuspage APIs cap at 50 incidents. Pooling is the only way to fit a duration distribution | Fitting per gateway (too few incidents); hand-picked outage rates |
| D-13d | Official status pages are the primary source; aggregators only cross-check | Aggregator counts disagree with each other | Fitting on aggregator data |
| D-13e | Commit derived parameters and small processed tables only, except NPCI: its raw and processed tables stay local, only fitted parameters are committed. Revised 2026-12-24 | NPCI terms grant no data licence and prohibit caching; other sources allow derived tables with attribution | Committing raw scrapes; committing NPCI tables |
| D-13f | Validate the calibration on held-out later months | Shows the fit is not overfit to one month | In-sample validation only |

## Engine and performance
| ID | Decision | Why | Rejected |
|---|---|---|---|
| D-14 | **Time-bucketed, vectorised engine** (100 ms buckets, NumPy) | Hits 1M txns in under 60 s, and stale-within-bucket state is realistic | A per-event heap loop (too slow in Python) |
| D-15 | Bucket size = 1 gives an exact event mode | Tests run exactly; benchmarks run fast | Two separate engines |
| D-16 | Gymnasium wrapper alongside the native batch API | Researchers expect `step()`; the batch API stays fast | Gymnasium only (no batching, no delayed feedback) |
| D-17 | Numba only if py-spy shows a hotspot | Avoids a heavy dependency until profiling shows it is needed | Numba or Cython from day one |
| D-18 | `SeedSequence.spawn` for multiprocess seeds | Independent, reproducible worker streams | Seeds built from `seed + i` (correlated) |

## ML (policies, OPE, detectors)
| ID | Decision | Why | Rejected |
|---|---|---|---|
| D-19 | `Policy.act()` returns the **full propensity matrix** | OPE needs logged propensities; this is the key data contract | Returning only the chosen action |
| D-20 | Juspay-style SR-window policy, re-implemented from public docs | A strong industry baseline inside the package, with no licence problems | Ignoring the industry baseline |
| D-21 | Discounted TS + BOCPD-gated hybrid as the headline policy | Combines non-stationary learning with explicit change detection, which is the IPL story | Deep RL (overkill and unstable for this problem) |
| D-21a | The hybrid wipes a gateway's statistics in every cell when its BOCPD alarms, keeps a 2% uniform floor, and uses gamma 0.999 | The wipe lets TS re-learn at once after an outage or a recovery; the floor keeps a drained gateway observed so its recovery can raise an alarm; detection handles abrupt change, so calm periods can afford long memory | Forced exploration bursts after an alarm (one more knob, same effect) |
| D-22 | Hierarchical-pooled TS for sparse cells | Cold-start gateways and rare issuers are common in practice | Flat per-cell priors |
| D-23 | GBT greedy policy (LightGBM) as a Doppler-style baseline | Razorpay publicly uses gradient-boosted trees, so this mirrors industry | Skipping supervised baselines |
| D-24 | TS draws a fixed set of posterior samples per (cell, eligibility) group each bucket; each transaction routes by one of them at random, so its propensity is exactly that group's sample share, with no error. Posteriors with both Beta parameters above 10 are sampled as Normals. Revised 2026-12-24 | Exact propensities keep IPS and DR unbiased, and it is faster than per-transaction draws plus a separate Monte Carlo estimate | Monte Carlo propensities with a standard error (approximate, needed a floor to stay positive) |
| D-24a | D-TS takes an optional `uniform_mix`: that share of traffic routes uniformly over eligible gateways, so every propensity is at least uniform_mix / eligible gateways. `paygym ope` warns when the target puts mass where the logger had zero probability | Sample-share propensities are exact but can be zero: D-TS logs gave no support to 2.6 to 7.9% of target mass, which biased IPS by about -3 pp. Default stays 0 so P2 results are unchanged | Flooring propensities in the log only (would make them wrong) |
| D-25 | Seven OPE estimators, including Switch-DR and DR-shrinkage | Covers the bias-variance range researchers compare | IPS only |
| D-26 | Validate OPE on the Open Bandit Dataset first | Matching known numbers on real data before trusting the synthetic results | Synthetic-only validation |
| D-27 | OPE refuses zero-propensity logs | Silent wrong answers are worse than a loud error | Imputing propensities |
| D-27a | After refusing, diagnose identifiable cells, offer a labelled DM-only estimate, and plan the exploration needed (`paygym ope plan`) | Most production routers are greedy, so refusing alone would make BYOL useless for its main audience | Refusing and stopping there |
| D-27b | Policy comparisons use paired per-seed difference CIs, not CI overlap | CRN makes runs paired; overlap tests throw away that variance reduction and miss real differences | "Non-overlapping CIs" as the test |
| D-27c | The OPE estimand is the expected first-attempt success rate of the target policy | Retries depend on the merchant's retry rules, not the router; the first attempt is what the routing choice controls | Order-level success (mixes retry policy into the estimate) |
| D-27d | Reward model for DM and DR: per (issuer, method, gateway) cell means, shrunk to the gateway mean with prior weight 20, 2-fold cross-fitted | Simple, fast, no new dependency; cross-fitting keeps DR's bias term honest | GBT reward model (slower, adds LightGBM to the core install) |
| D-27e | Clipping, switching and shrinkage thresholds are tuned per log by estimated MSE (a 95% upper bound on the bias against the unbiased estimator, squared, plus variance) over quantiles of the positive weights. Revised 2026-12-24 | The first default, the 99th percentile of the weights, lost up to 30% of the value when under 1% of the weights carried it (epsilon-greedy logs): clipped IPS error 11.4 pp against 1.5 pp for plain IPS. The plain plug-in bias then picked thresholds that leaned on the biased reward model: Switch-DR and DR-shrinkage CIs covered 24 to 66% | A fixed threshold; a fixed percentile |
| D-27f | The exploration plan takes an explicit `--gap` (assumed per-arm success gap) to price exploration | With no gap, exploration cost on a log of the logger's own arms is zero, which reads as free | Inferring the gap from the log (circular) |
| D-27h | The plan prices exploration with a time fixed-effects reward model (level per cell and 5-minute bin, plus a gateway offset per cell) | Cell means compare the chosen gateway, seen all along, with alternatives seen only early, so a later shock flipped the cost's sign under issuer outage | A sliding-window cell mean (tested: worse in every scenario, since untried gateways have no recent data) |
| D-27g | The OPE validation pools only scenarios where targets keep gateways under capacity; IPL is reported on its own as the interference case | Under IPL targets every estimator, DM included, is off by about 29 pp: importance weighting assumes no interference between transactions, and capacity breaks it. Pooling would hide both the estimator ranking and this finding | Pooling all scenarios; dropping IPL |
| D-28 | BOCPD vs CUSUM vs Page-Hinkley vs SR-window | Shows a Bayesian method against the industry default at equal false-alarm rates | A single detector |
| D-28a | Detectors read one gateway's matured outcomes as (successes, attempts) per bucket. CUSUM, Page-Hinkley and SR-window restart after an alarm with a fresh 30-bucket reference; BOCPD alarms when P(run length <= 3) crosses the threshold upward | Restarting gives a recovery its own alarm; BOCPD's run-length posterior already restarts itself | One shared fixed reference (misses recoveries) |
| D-29 | Sensitivity analysis with Kendall's τ on rankings | Shows conclusions are robust, not tuned to one parameter set | A single parameter setting |

## Systems (Rust router)
| ID | Decision | Why | Rejected |
|---|---|---|---|
| D-30 | **Rust (axum + tokio)** decision service | User's choice. Upstream fit with Juspay (also Rust), memory safety, and in demand at fintech companies | C++ (more boilerplate, no upstream fit); Python only (weak latency story) |
| D-31 | Only 3 policies in Rust (SR-window, D-TS, SW-UCB) | These matter in production; the rest stay in Python | Porting every policy (wasted effort) |
| D-32 | Sharded arm state, ring buffers, snapshot/restore | No global lock, bounded memory, survives restarts | A single mutex on a HashMap |
| D-33 | Event time comes from the request, never the wall clock | Deterministic replays, immune to clock skew | Wall-clock windows |
| D-34 | Idempotent feedback (txn_id LRU dedupe) | Payment systems resend; double counting corrupts SR | Trusting the client |
| D-35 | HTTP + JSON first, gRPC (tonic) only if load tests need it | Simpler to debug and integrate; p99 ≤ 5 ms is reachable over HTTP for this payload size | gRPC from day one |
| D-36 | Python and Rust parity is statistical, not byte-exact, proven by an equivalence test (TOST, ±0.2 pp over 20 paired seeds). Revised 2026-12-24 | Different RNGs make byte equality impossible. Overlapping CIs do not prove equivalence; TOST does | Forcing a shared RNG; "CIs overlap" (the original test, wrong) |
| D-37 | Measured with k6 + Criterion; numbers published with hardware | Credible, reproducible latency claims | Hand-wavy "fast" |
| D-37a | Headline router number is max throughput at p99 ≤ 5 ms under a hard load (200 gateways × 50 cells, TS with K = 100/1000 draws, concurrent feedback), compared against a FastAPI build of the same policies | p99 < 10 ms at 2k RPS for a bandit lookup is easy in any language, so it proved nothing; a same-hardware comparison does | "p99 < 10 ms at 2k RPS" alone |
| D-37b | Both routers share D-TS posterior draws per (key, eligibility) within a 0.1 s tick of event time (`--tick-s`); the propensity stays the exact share of those draws | Fresh K x G Beta draws per request cost 1.2 ms (K = 100) and 15 ms (K = 1000) at 200 gateways, over the p99 budget before HTTP; the Python policy already shares draws within a simulator bucket, so this matches the reference | Fresh draws per request (misses the budget); a Normal approximation everywhere (changes the policy) |
| D-37c | Docker Compose runs the router, a simulator driver, Prometheus and Grafana; the per-gateway panels read the policy's own windowed or discounted counts, rendered at scrape time. The Redpanda streaming profile is dropped | Shows the router in production shape with no cost on the routing path; the driver already streams the simulator into the router over HTTP, so Kafka would add a dependency and show nothing new | Per-decision labelled counters (a registry lookup per route); a Redpanda replay profile |

## Data
| ID | Decision | Why | Rejected |
|---|---|---|---|
| D-38 | Attempt log in **Parquet** (schema v1), partitioned by scenario/run | Columnar, compact, readable by every tool | CSV (slow, untyped); a database (needless setup) |
| D-39 | DuckDB for analysis, Narwhals in the report code | Zero-setup SQL; Narwhals runs on pandas or Polars and builds on the user's OSS work | A pandas-only lock-in |
| D-40 | **No Kafka in the core**; Redpanda only in the optional streaming demo | Keeps the install light; the demo still shows production shape | Kafka as a required dependency |
| D-41 | Ground truth is stored as the logit's time-varying factors per bucket (gateway offset, issuer failure, seasonality, load) plus expected success per attempt; any (transaction, gateway) probability is recomputed from them. Revised 2026-12-24 | Per (bucket, gateway, cell) storage would be about 480M values at 200 gateways; the factors are exact and small | Per-transaction vectors; per-cell tables |
| D-41a | `propensity_vec` and `eligible_mask` are logged only when G is 32 or less; the chosen action's propensity is always logged | IPS and DR need only the logged action's propensity; full vectors cost n x G | Always logging vectors |

## OSS, docs and launch
| ID | Decision | Why | Rejected |
|---|---|---|---|
| D-42 | **Apache-2.0** licence | Permissive with a patent grant, so companies can adopt it | MIT (no patent grant); AGPL (scares companies off) |
| D-43 | Juspay's engine runs only as a separate Docker service, never vendored | Its AGPL never touches PayGym's code | Copying or linking its code |
| D-44 | One monorepo (Python package + Rust crate) | A single CI, one place for issues, atomic changes across both | Two repos |
| D-45 | uv + hatchling + ruff + pyright + pytest/hypothesis | Fast, modern, and the standard in 2026 | poetry, flake8 or mypy combinations |
| D-46 | mkdocs-material + mkdocstrings for the docs | Best-looking docs for the least effort; API pages are auto-generated | Sphinx (heavier) |
| D-47 | Panel + HoloViews for the dashboard | The user's HoloViz expertise; a strong recruiter signal | Streamlit (generic) |
| D-48 | Leaderboard on GitHub Pages, nightly Actions, **hidden scenarios from a secret seed** | Free, transparent, and resistant to overfitting | A hosted backend (costs money, needs ops) |
| D-48a | Hidden scenarios scored only post-merge on `main`; PR CI scores public scenarios without secrets; policies run in a no-network subprocess | Fork PRs get no secrets, and running untrusted code with the seed would leak it; in-process policies could read env memory | Scoring hidden scenarios on PRs (`pull_request_target` with secrets) |
| D-48b | Seed the leaderboard with every PayGym policy and Juspay before launch, and invite named researchers | An empty leaderboard looks worse than none | Launching and waiting for submissions |
| D-49 | Leaderboard shows rank bands from paired differences with Holm correction | Ties are pairs whose corrected paired-difference CI contains zero | Single-number ranks; CI overlap |
| D-50 | PyPI trusted publishing + CITATION.cff + Zenodo DOI | Secure releases, and the project can be cited | Manual uploads with tokens |
| D-51 | Contact Juspay maintainers through a Discussion before any PR | Respectful, and more likely to be merged | A surprise PR |
| D-52 | Every post states "not affiliated" and uses no company logos | Avoids impersonation and keeps trust | Using brand assets |
| D-53 | Report null results honestly | A credible benchmark is worth more than a flashy claim | Dropping unfavourable results |
| D-58 | Write a research paper, not just a technical report; target the NeurIPS Datasets & Benchmarks track, arXiv preprint first | The Open Bandit Dataset and Pipeline is direct precedent in that track; a peer-reviewed benchmark is the strongest hiring and credibility signal | A 6-8 page report only |
| D-59 | The paper is organised around five research questions (RQ1-RQ5), including simulator ablations and a Dream11 reproduction | Reviewers accept benchmarks for what they reveal and ask first why a simulator should be trusted; RQ4-RQ5 answer that | A results dump with no questions |
| D-60 | Every policy gets an equal tuning budget, tuned on public scenarios and reported on hidden ones | Untuned baselines are the most common reason benchmark papers are rejected | Default hyperparameters for baselines |
| D-61 | `paygym paper reproduce` regenerates every table and figure, and CI runs it | A paper whose numbers can't be regenerated isn't a benchmark | Hand-made figures |
| D-62 | Write each paper section in the phase that produces its results | No separate writing crunch at the end; results get written down while fresh | Writing the whole paper in P7 |
| D-63 | Seek a faculty co-author or mentor in P0 | Helps with arXiv endorsement, framing and review odds | Submitting with no outside reader |
| D-64 | Regret is measured on first attempts only, in expected successes, against an oracle rolled out on the same seed | First attempts are identical across policies under common random numbers; retries depend on the policy, so they are scored by the order SR instead | Regret over all attempts (different attempt sets per policy) |
| D-65 | A bucket is a degradation window when any gateway is not healthy or sits at least 1 logit below its base | IPL degradation is a scripted offset, not a regime state, so state alone misses it; 1 logit is about 2 to 3 pp near 98% | Regime state only; any negative offset (drift would flag everything) |
| D-66 | Non-stationary bandits forget per second of event time, not per pull; untuned literature defaults (D-UCB and SW-UCB xi 0.6, gamma 0.99 per second, 60 s window, eps 0.05) until the equal tuning budget of P4 (D-60) | Pulls arrive in batches of hundreds per bucket, so per-pull discounting would tie memory to traffic volume | Per-pull discounting |
| D-67 | The dynamic oracle fills overloaded buckets greedily in 32 steps per bucket rather than one transaction at a time | Exact greedy is too slow for 8M-attempt runs; the brute-force test bounds the gap below 1% on small buckets | Exact per-transaction greedy |

## Process
| ID | Decision | Why | Rejected |
|---|---|---|---|
| D-54 | About 8 weeks full-time (vacation), full scope; cut line is v0.3 | The user has the time and chose full scope at full speed; the cut line still guarantees a launchable product | A 16-week plan (proposed in review, rejected by the user); cutting scope |
| D-55 | Tiny commits (2-6 words, no co-author, no em dash) | The user's standing preference | Large multi-topic commits |
| D-56 | A test for every branch, loop or parser; small tests preferred | Correctness matters for a benchmark; light tests stay maintained | Heavy fixture frameworks |
| D-57 | A decision line here before the code that depends on it | Keeps the reasoning traceable end to end | Writing the reasons afterwards |

## File map (planned): what each file is for
| Path | Purpose |
|---|---|
| `decisions.md` | This log: the why behind everything |
| `plans/execution-plan.md` | Phase plan, design, edge cases, launch, risks |
| `README.md` | Pitch, hero GIF, 60-second quickstart, badges, "not affiliated" note |
| `LICENSE` | Apache-2.0 (D-42) |
| `CITATION.cff` | Lets researchers cite PayGym (D-50) |
| `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` | Contributor onboarding; required for community trust |
| `CHANGELOG.md` | Per-release notes (Keep a Changelog format) |
| `pyproject.toml`, `uv.lock` | Python packaging and pinned dev environment (D-45) |
| `Cargo.toml` | Rust workspace root (D-44) |
| `docker-compose.yml` | Simulator + router + dashboard; `streaming` profile adds Redpanda (D-40) |
| `mkdocs.yml`, `docs/` | Docs site, design.md, scenario cards, tutorials, BYOL schema, devlog (D-46) |
| `src/paygym/core/types.py` | ContextBatch, Decision, FeedbackBatch, FailureCode: the data contract (D-19) |
| `src/paygym/env/world.py` | Gateways, issuers, methods, base logits (D-05) |
| `src/paygym/env/regimes.py` | HMM regimes, OU drift, seasonality, scripted events (D-06) |
| `src/paygym/env/capacity.py` | Load-to-success-rate penalty (D-07) |
| `src/paygym/env/outcomes.py` | CRN draws, failure codes, latency, pending and late success (D-08, D-09, D-10) |
| `src/paygym/env/engine.py` | Bucketed engine + delay queue (D-14, D-15) |
| `src/paygym/env/gym_wrapper.py` | Gymnasium-compatible API (D-16) |
| `src/paygym/calibration/` | fetch → parse → fit → validate → freeze pipeline: NPCI loader, status-page loader, fitters (D-13a to D-13f) |
| `data/SOURCES.md` | Each source's URL, licence, terms of service and retrieval date (D-13e) |
| `data/processed/` | Small tidy Parquet files (npci_decline_monthly, gateway_incidents), committed with attribution |
| `data/raw/` | Git-ignored raw downloads, rebuilt with `paygym data fetch` |
| `src/paygym/calibration/snapshots/{params,outages}-<date>.yaml` | Frozen fitted parameters with their sources; scenarios pin one by date (`calibrated_on`) |
| `docs/calibration.md` | Simulated vs real plots and held-out validation results |
| `src/paygym/scenarios/` | Registry + versioned YAML scenarios (D-12, D-13) |
| `src/paygym/policies/` | baselines, bandits, contextual, hybrid, `remote.py` (HTTP client for the Rust router or Juspay) |
| `src/paygym/detectors.py` | BOCPD, CUSUM, Page-Hinkley, SR-window (D-28) |
| `src/paygym/ope/` | Estimators, CIs, validation, BYOL loader (D-25, D-26, D-27) |
| `src/paygym/metrics.py` | Regret, SR windows, HHI, fee-adjusted value, detection delay |
| `src/paygym/evaluate.py` | Multi-seed parallel runner with CIs (D-18) |
| `src/paygym/attemptlog.py` | Parquet writer and reader. Named this way so it does not shadow stdlib `logging` (D-38) |
| `src/paygym/report/` | Markdown/HTML reports and figures (Narwhals, D-39) |
| `src/paygym/dashboard/app.py` | Panel live dashboard (D-47) |
| `src/paygym/cli.py` | `paygym run`, `paygym ope`, `paygym ope plan`, `paygym report`, `paygym paper reproduce` |
| `router/` | Rust axum service: api, state shards, 3 policies, snapshot, metrics (D-30 to D-37) |
| `Dockerfile`, `docker-compose.yml`, `docker/` | Router and driver images, Prometheus and Grafana config, `check.sh` smoke test run in CI (D-37c) |
| `router-py/` | The same 3 policies in FastAPI, used only as the benchmark comparison and fallback (D-37a) |
| `adapters/juspay/` | Compose file + config to run the real decision-engine as a service (D-43) |
| `tests/unit`, `property`, `statistical`, `determinism`, `integration` | One folder per kind of guarantee (D-56) |
| `benchmarks/` | Leaderboard config + public results JSON; hidden params never committed (D-48) |
| `examples/` | quickstart.py, custom_policy.py, byol_ope.ipynb, colab.ipynb |
| `loadtest/k6.js` | Router load and spike tests (D-37) |
| `paper/` | LaTeX source of the paper, kept local and git-ignored until submission; every figure generated by `paygym paper reproduce` (D-58 to D-61) |
| `.github/workflows/` | ci.yml, bench-nightly.yml (leaderboard), release.yml (trusted publishing), docs.yml |
| `.github/ISSUE_TEMPLATE/` | bug, new scenario, new policy |
