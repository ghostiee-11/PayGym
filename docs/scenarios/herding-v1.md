# Scenario card: `herding-v1`

Status: frozen (P4). Config: `src/paygym/scenarios/herding-v1.yaml`, calibrated on snapshot `2026-12-24`. Shared defaults: `_common.yaml`.

## Story

Gateway 0, the best gateway, can carry 300 tps, 60% of base traffic. Above that its success falls with load (capacity factor exp(-kappa (rho - 1)), kappa 1). Every other gateway has spare capacity.

**What it tests:** herding. A router that sends everything to the gateway with the best recent success rate overloads it, sees the rate fall, moves everyone away, and swings back. The best response splits traffic near gateway 0's capacity.

## Parameters

| Parameter | Value | Source or status |
|---|---|---|
| Gateway 0 capacity | 300 tps (60% of 500 tps base traffic) | Assumption, swept with capacity tightness in P4 |
| kappa | 1.0 | Assumption, swept 0.25 to 4 |
| Horizon | 1800 s | Definition |

## Check

Seed 0, expected first-attempt success over the run: static priority (all traffic on gateway 0) 47.0%; SR-window 90.9% with 8% of traffic left on gateway 0 after 900 s (it over-corrects to gateway 1, 78%); discounted TS 90.8% (30% on gateway 0); BOCPD-gated TS 91.2% (48% on gateway 0).

## Known limitations

- Capacity is a fixed rate per gateway. Real limits are often per merchant and per method, and degrade through latency before errors.
