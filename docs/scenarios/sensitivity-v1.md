# Scenario card: `sensitivity-v1`

Status: frozen (P4). Config: `src/paygym/scenarios/sensitivity-v1.yaml`, calibrated on snapshot `2026-12-24`. Shared defaults: `_common.yaml`.

## Story

Gateway 0, the best gateway, loses 2 logits of success for 300 s from 600 s, then recovers. Nothing else happens.

**What it tests:** nothing on its own. It is the base world of the P4 sensitivity sweep (`experiments/p4_sweep.py`), which moves one parameter at a time from here: outage depth and length, feedback delay, gateway count, gateway 0's capacity, the gateway x issuer interaction spread and the rate of 10 s blips.

## Parameters

| Parameter | Value | Source or status |
|---|---|---|
| Outage | Gateway 0, -2 logits, 600 to 900 s | Assumption, swept from -0.5 to -5 logits and 30 to 900 s |
| Horizon | 1800 s | Definition |

## Check

The sweep's default point is this world at a tenth of the traffic; its policy ranking is in `docs/results/sensitivity.md`.

## Known limitations

- One outage on one gateway. The sweep varies its size and length but not its shape.
