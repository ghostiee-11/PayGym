# Scenario card: `slow_drift-v1`

Status: frozen (P1). Config: `src/paygym/scenarios/slow_drift-v1.yaml`, calibrated on snapshot `2026-12-24`. Shared defaults: `_common.yaml`.

## Story

No outage happens. Each gateway's success drifts independently and slowly over an hour, so the best gateway changes without any event a detector could flag.

**What it tests:** tracking gradual non-stationarity. Stationary bandits and long SR windows lag behind; short windows chase noise.

## Parameters

| Parameter | Value | Source or status |
|---|---|---|
| Drift | Ornstein-Uhlenbeck per gateway, time constant 30 min (θ = 1/1800 s), stationary SD 0.5 logit | Assumption, swept. No public data on gradual gateway drift |
| Horizon | 3600 s | Definition |
| Issuers, gateways, traffic | as `_common.yaml` | See that file |

## Check

One run (seed 1, 1.9M attempts): logit offsets have SD 0.50 as set, and the gateway with the highest true success changes 39 times in the hour. Static routing's SR excluding user failures moves from 96.2% (first 10 min) to 97.9% (middle) to 99.3% (last 10 min) as gateway 0 drifts.

## Known limitations

- Drift size and speed are assumptions. NPCI's month-level drift (BD rising 3 pp over 2026, D-13q) is user-side, which is a different term and is not modelled here.
