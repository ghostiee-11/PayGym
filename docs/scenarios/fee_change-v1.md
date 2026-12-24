# Scenario card: `fee_change-v1`

Status: frozen (P1). Config: `src/paygym/scenarios/fee_change-v1.yaml`, calibrated on snapshot `2026-12-24`. Shared defaults: `_common.yaml`.

## Story

Gateway 1 is almost as reliable as gateway 0 and cheaper (1.9% against 2.0%). At 900 s it raises its fee to 2.4% and keeps it.

**What it tests:** cost-aware routing. A router that trades success for cost should move traffic away from gateway 1 after the change; one that optimises success alone will not react, and should not.

## Parameters

| Parameter | Value | Source or status |
|---|---|---|
| Fees | 2.0%, 1.9%, 1.8%, 1.8%, 1.7%, 1.6% by gateway; gateway 1 becomes 2.4% at 900 s | Assumption, in the range of published Indian MDR for cards and wallets; UPI P2M is zero-MDR for most merchants, so fees are a modelling device here |
| Horizon | 1800 s | Definition |

## Check

One run (seed 1): gateway 1's median fee is 1.90% of amount before 900 s and 2.40% after. Success is unchanged (98.7% excluding user failures in both halves).

## Known limitations

- One flat percentage fee per gateway; no slab pricing, no per-method fees in this version.
