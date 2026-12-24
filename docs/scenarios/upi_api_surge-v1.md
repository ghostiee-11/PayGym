# Scenario card: `upi_api_surge-v1`

Status: frozen (P1). Config: `src/paygym/scenarios/upi_api_surge-v1.yaml`, calibrated on snapshot `2026-12-24`. Shared defaults: `_common.yaml`.

## Story

Some banks flood the UPI switch with repeated status-check calls. UPI payments fail nationwide for about five hours, across every bank and every gateway. Cards keep working.

**What it tests:** whether routers and detectors stay calm when failures are widespread but not routable. Every gateway looks equally bad for UPI, so moving traffic gains nothing, and a detector that alarms on every gateway at once should point at the network, not at a gateway.

## Source event

12 April 2025. NPCI attributed the outage to an excess of "Check Transaction" API requests from some banks, sent repeatedly and for old transactions. Reported failures ran from about 11:40 to 16:40 IST, and the success rate fell below 50% ([Outlook Money](https://www.outlookmoney.com/banking/upi-outage-attributed-to-surge-in-api-calls-from-banks-says-npci), [Business Standard](https://www.business-standard.com/industry/banking/npci-meets-major-banks-upi-apps-to-discuss-recent-outages-faced-by-network-125041501236_1.html)). NPCI's later circular limits status checks to three, the first 90 seconds after the transaction.

## Timeline (event time, seconds; t = 1800 s is 11:40 IST)

| t | Event |
|---|---|
| 0 to 1800 | Baseline |
| 1800 to 2700 | UPI network failure probability ramps from 0 to 0.5 |
| 2700 to 18900 | Held at 0.5 for UPI intent and collect |
| 18900 to 19800 | Ramps back to 0 (about 16:40 IST) |
| 19800 to 21600 | Recovered |

## Parameters

| Parameter | Value | Source or status |
|---|---|---|
| Duration and clock time | about 5 hours, 11:40 to 16:40 IST | Sourced: press reports above |
| Depth | failure probability 0.5, giving UPI success below 50% | Sourced level ("below 50%"); the exact value and its constancy are assumptions, swept |
| Affected methods | UPI intent and collect only | Sourced: reports concern UPI |
| Ramp times | 15 minutes each way | Assumption |
| Base traffic | 200 tps | Assumption, so one run stays near 4M attempts |
| Issuers, gateways | as `_common.yaml` | See that file |

## Check

One run with static routing (seed 1, 5.3M attempts): UPI first-attempt success is 91.0% before, 45.5% during (49.3% excluding user failures) and 91.1% after. Card success stays at 98.7% throughout.

## Known limitations

- The cause was a load feedback loop at the switch. The scenario scripts the resulting failure rate; it does not model status-check traffic or how retries feed the overload.
- Reports describe the failures as intermittent; the scenario holds one level. Real depth over the five hours is not public.
