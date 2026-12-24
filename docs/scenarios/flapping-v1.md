# Scenario card: `flapping-v1`

Status: frozen (P1). Config: `src/paygym/scenarios/flapping-v1.yaml`, calibrated on snapshot `2026-12-24`. Shared defaults: `_common.yaml`.

## Story

Gateway 0, the best gateway, flaps: it is down for 30 s every 2 minutes, ten times between 300 s and 1410 s, and healthy in between.

**What it tests:** reaction speed in both directions. A good router leaves fast when gateway 0 goes down and comes back fast when it recovers, instead of abandoning the best gateway after the first flap.

## Parameters

| Parameter | Value | Source or status |
|---|---|---|
| Flap pattern | 30 s down every 120 s, 10 times | Assumption, swept. Juspay's notices include short automated failovers of about 2 minutes (D-13r), but no public flap pattern |
| Horizon | 1800 s | Definition |

## Check

One run with static routing (seed 1, 1.0M attempts): SR excluding user failures is 98.7% before the first flap, 0% on first attempts during a flap (static routing keeps sending to gateway 0; retries fail over), and 98.7% between flaps and after the last one.

## Known limitations

- The pattern is regular. Real flapping is irregular; the semi-Markov regimes give irregular outages in long scenarios.
