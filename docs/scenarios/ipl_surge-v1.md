# Scenario card: `ipl_surge-v1`

Status: draft (P0). Parameter values marked "fit in P1" are filled in from the calibration snapshot and then frozen with the scenario version.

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

| Parameter | Value | Source or status |
|---|---|---|
| SR levels 98.5% / 95% / 92% and 90 s window | as in timeline | Sourced: AIM account |
| `G1` degradation offset `δ` | solved in P1 so static routing reproduces 95% and 92% at the stated times | Derived from the sourced levels |
| Issuer base rates `b_issuer`, issuer-technical rate | fit to NPCI remitter-bank Approved / BD / TD, top 20 banks | Sourced: NPCI, snapshot month chosen in P1 (Mar 2024 if the archive reaches it, to match the event) |
| User-caused failure rate | NPCI BD per bank | Sourced: NPCI |
| Number of gateways | 6 | Assumption, swept 3 to 20 |
| Method mix | UPI 80%, card 15%, other 5% | Assumption informed by NPCI UPI volumes, swept |
| Surge multiplier | 10x baseline | Assumption (no public figure), swept 3x to 20x |
| Baseline arrival rate | 500 transactions per second | Assumption, swept |
| Capacity `cap_g` | 1.5x each gateway's share of peak traffic under static routing | Assumption, swept 1.1x to 3x |
| Capacity penalty `κ` | 1.0 | Assumption, swept 0.25 to 4 |
| Gateway×issuer interaction | spread spanning 0 to 20 points | Assumption (vendor claims only), swept (D-13h) |
| Recovery time `R` | 300 s | Assumption, swept 60 s to 1800 s; a Juspay notice shows a 2-minute failover |
| UPI pending probability and duration | 2%, LogNormal with median 60 s | Assumption, swept; to be informed by NPCI deemed-approved and UDIR rates in P1 |
| Retry probability after failure | 0.5 | Assumption, swept |
| Static routing baseline | fixed priority by base SR | Definition |

## Known limitations

- One public account defines the event. The cause (gateway, bank or network) is unknown; the scenario places it in one gateway because that is the case routing can address. `issuer_outage-v1` covers the case where routing cannot help.
- Volumes and gateway count are invented and swept. Headline results are reported across the sweep, not at the default values.
- Not affiliated with Razorpay. The scenario reproduces a publicly reported shape, not Razorpay's systems or data.
