# Scenario card: `ipl_surge-v1`

Status: frozen (P1). Config: `src/paygym/scenarios/ipl_surge-v1.yaml`, calibrated on snapshot `2026-12-24`. Any change to its behaviour needs `ipl_surge-v2`.

## Story

Minutes before the first ball of a high-profile cricket match, payment traffic surges and one large gateway degrades. Success rate falls from 98.5% to 95% and then to 92% in about 90 seconds. A router that keeps sending traffic to the degraded gateway loses most of the success it could have kept; a router that overreacts piles traffic onto the next gateway and overloads it.

**What it tests:** detection speed, reaction without herding (capacity coupling), and behaviour under delayed UPI feedback during a surge.

## Source event

Razorpay, IPL 2024 opener: success rate fell from 98.5% to 95% to 92% about 90 seconds before the first ball (Analytics India Magazine, "Inside Razorpay's engineering behind billions of transactions"). The account gives the levels and the speed. It does not give traffic volumes, the number of gateways, the cause, or the recovery time; those are assumptions below.

**Which success rate:** NPCI reports business declines of 5% to 24% per remitter bank (Nov 2026), so a 98.5% rate cannot include customer-caused declines. The scenario's target metric is therefore success rate **excluding user-caused failures** (wrong PIN, limits, abandonment). Both that metric and the full rate are reported.

## Timeline (event time, seconds)

| t | Event |
|---|---|
| 0 to 600 | Baseline traffic, all gateways healthy |
| 600 to 1080 | Traffic ramps to the surge multiplier |
| 1110 | Gateway `G1` (largest share under static routing) starts degrading |
| 1155 | Static-routing SR excluding user failures reaches 95% |
| 1200 | Static-routing SR excluding user failures reaches 92% (first ball) |
| 1200 to 1200 + R | `G1` stays degraded for recovery time `R` |
| end | 2400 |

## Parameters

Gateways are numbered from 1 here and from 0 in code: `G1` is gateway 0.

| Parameter | Value | Source or status |
|---|---|---|
| SR levels 98.5% / 95% / 92% and 90 s window | as in timeline | Sourced: AIM account |
| `G1` base SR and degradation offset `δ` | base SR 0.9873; `δ` ramps 0 → −1.467 (1155 s) → −2.009 logit (1200 s), held to 1500 s | Derived from the sourced levels by `paygym.scenarios.solve.solve_ipl`: first-attempt SR excluding user failures on `G1` |
| Issuer mix and issuer-technical rate | top 20 NPCI remitter banks: volume weights and TD, Dec 2024 to Dec 2025 | Sourced: NPCI (D-13o, D-13q). The archive does not reach Mar 2024, so the event's month is not matched |
| User-caused failure rate | NPCI BD per bank | Sourced: NPCI |
| Number of gateways | 6 | Assumption, swept 3 to 20 |
| Method mix | UPI 80%, card 15%, other 5% | Assumption informed by NPCI UPI volumes, swept |
| Surge multiplier | 10x baseline | Assumption (no public figure), swept 3x to 20x |
| Baseline arrival rate | 500 transactions per second | Assumption, swept |
| Capacity `cap_g` | `G1` 7500 tps (1.5x the 5000 tps peak it carries under static routing); others 1250 tps (1.5x an even share), so no single backup can absorb all of `G1` | Assumption, swept 1.1x to 3x |
| Capacity penalty `κ` | 1.0 | Assumption, swept 0.25 to 4 |
| Gateway×issuer interaction | logit SD 0.5 | Assumption (vendor claims only), swept 0 to 1.5 (D-13h) |
| Recovery time `R` | 300 s | Assumption, swept 60 s to 1800 s; a Juspay notice shows a 2-minute failover |
| UPI pending probability and duration | 2%, LogNormal with median 60 s | Assumption, swept; to be informed by NPCI deemed-approved and UDIR rates in P1 |
| Retry probability after failure | 0.5 | Assumption, swept |
| Static routing baseline | fixed priority by base SR | Definition |
| Random gateway outages | Juspay rate (0.0134 per day) and mean (70 min), lognormal shape | Sourced: status pages (D-13r); rare within 40 minutes |

## Check

One run with static routing (seed 1, 8.6M attempts): SR excluding user failures over 10 s windows is 98.5% before 1110 s, 95.2% around 1155 s, 92.1% around 1200 s, and back to 98.6% after 1500 s. `tests/unit/test_scenarios.py` checks the solved levels to ±0.05 pp in expectation.

## Known limitations

- One public account defines the event. The cause (gateway, bank or network) is unknown; the scenario places it in one gateway because that is the case routing can address. `issuer_outage-v1` covers the case where routing cannot help.
- Volumes and gateway count are invented and swept. Headline results are reported across the sweep, not at the default values.
- Not affiliated with Razorpay. The scenario reproduces a publicly reported shape, not Razorpay's systems or data.
