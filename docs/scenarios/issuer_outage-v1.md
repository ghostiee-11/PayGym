# Scenario card: `issuer_outage-v1`

Status: frozen (P1). Config: `src/paygym/scenarios/issuer_outage-v1.yaml`, calibrated on snapshot `2026-12-24`. Shared defaults: `_common.yaml`.

## Story

The largest remitter bank (State Bank of India, about 29% of UPI volume among the top 20) has a 10-minute technical outage. Its payments fail on every gateway alike.

**What it tests:** whether a router or detector can tell an issuer failure from a gateway failure. Routing cannot recover these payments, so the best policy changes nothing; a router that blames its gateways churns traffic and can overload a backup.

## Timeline (event time, seconds)

| t | Event |
|---|---|
| 0 to 600 | Baseline, all healthy |
| 600 to 1200 | Issuer 0 (SBI) down: issuer-technical failure probability 0.95 |
| 1200 to 1800 | Recovered |

## Parameters

| Parameter | Value | Source or status |
|---|---|---|
| Issuer mix, BD, TD | top 20 NPCI remitter banks, Dec 2024 to Dec 2025 | Sourced: NPCI (D-13o, D-13q) |
| Outage length | 600 s | Assumption, swept |
| Failure probability while down | 0.95 | Assumption, swept; NPCI publishes monthly TD only, not outage depth |
| Gateways, traffic, interaction | as `_common.yaml` (6 gateways, 500 tps, logit SD 0.5) | Assumptions, swept |

## Check

One run with static routing (seed 1, 995k attempts): SR excluding user failures is 98.7% before, 71.7% during, and 98.7% after the outage.

## Known limitations

- NPCI's monthly TD cannot show how deep or long a single outage is; both are swept.
- Failures are identical across gateways by construction. Real issuer outages may hit some acquirer paths harder; the gateway×issuer interaction term does not model that.
