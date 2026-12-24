# Scenario card: `cold_start-v1`

Status: frozen (P4). Config: `src/paygym/scenarios/cold_start-v1.yaml`, calibrated on snapshot `2026-12-24`. Shared defaults: `_common.yaml`.

## Story

A merchant onboards gateway 5 at 600 s. It has no history in any (issuer x method) cell, and it is the best gateway from then on (gateway-leg SR 99.8% against 99.0% for gateway 0).

**What it tests:** cold start and sparse cells. A router that learns each cell separately must explore gateway 5 in every cell; one that pools across cells can learn it from the busy cells and carry that to the sparse ones.

## Parameters

| Parameter | Value | Source or status |
|---|---|---|
| Onboarding | Gateway 5 ineligible until 600 s, eligible after | Definition |
| Gateway 5 base SR | 99.8% | Assumption, chosen so the new gateway is clearly worth finding |
| Horizon | 1800 s | Definition |

## Check

Seed 0 and 1, expected regret per first attempt against the best gateway, in the first 20 s after onboarding: flat discounted TS 0.85 and 1.07 pp, hierarchical-pooled TS 0.60 and 0.75 pp. Tested in `test_pooled_ts_learns_a_new_gateway_faster_than_flat_ts`.

## Known limitations

- One gateway joins at a known time. Gateways that leave, or join with a ramp-up of their own reliability, are not modelled.
