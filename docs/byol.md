# Bring your own logs

`paygym ope` estimates how a different routing policy would have performed on your own traffic, from your router's logs, with confidence intervals. It runs locally; nothing is uploaded.

```bash
paygym ope --logs attempts.parquet --target target.yaml        # estimate
paygym ope plan --logs attempts.parquet --target target.yaml   # exploration plan
paygym sample --out out/sample                                 # a sample log to try it on
```

## Log schema

One Parquet row per payment attempt.

| Column | Required | Meaning |
|---|---|---|
| `action` | yes | Gateway the router chose: index (0, 1, ...) or name |
| `outcome` | yes | 1 if the attempt succeeded, else 0 |
| `propensity` | yes | Probability the router gave the chosen gateway at decision time. Use 1.0 for a deterministic router, or leave it empty |
| `issuer` | yes | Issuing bank: code or name |
| `method` | yes | Payment method: code or name |
| `attempt_no` | no | 1 for first attempts; only first attempts are scored, because retries depend on the router |
| `ts` | no | Decision time in seconds (epoch or relative). Used only to convert rows into days in the plan |
| `eligible_mask` | no | List of 0/1 per gateway: which gateways could have been chosen. All gateways when absent |
| `propensity_vec` | no | List of probabilities per gateway at decision time. When present, `paygym ope` measures exactly how much of the target's choices the logger gave zero probability, and warns |
| `amount` | no | Not used yet |

Rows are refused, with the reason, when a column is missing, `outcome` is not 0/1, a propensity is above 1, or a logged action is marked ineligible.

## Target policy

A YAML file or inline YAML. The target must be a fixed policy: an adaptive policy's choices depend on outcomes it never saw in your log.

```yaml
type: static            # first eligible gateway in this order
order: [2, 0, 1]
---
type: weights           # fixed split, renormalised over eligible gateways
weights: [0.5, 0.3, 0.2]
---
type: mix               # 10% uniform exploration on top of a base policy
eps: 0.1
base: {type: static, order: [1, 0, 2]}
---
type: uniform
```

## What you get

**If your router randomises** (logged propensities between 0 and 1): the effective sample size and seven estimates with 95% intervals (bootstrap, or `--ci bernstein`):

| Estimator | Needs | Note |
|---|---|---|
| IPS | propensities | Unbiased; high variance when weights are large |
| clipped IPS | propensities | Weights capped at a threshold tuned by estimated MSE |
| SNIPS | propensities | Self-normalised; robust to propensities off by a constant |
| DM | reward model | Model only; no unbiasedness guarantee |
| DR | both | Unbiased if either propensities or model are right |
| Switch-DR | both | DR correction only where weights are below a threshold tuned by estimated MSE |
| DR-shrinkage | both | Weights shrunk toward zero (Su et al. 2020) |

The reward model is a success rate per (issuer, method, gateway), shrunk toward the gateway's average, cross-fitted over two folds.

**If your router is deterministic** (always the top gateway, so propensities are 1 or missing), no importance-weighted estimate is possible, and `paygym ope` says so instead of returning a wrong number. It prints:

1. The (issuer, method) cells where the target would use a gateway your router never tried there, with their traffic share. The target's value is not identifiable from the log on those cells.
2. A DM estimate, labelled as model-based. On cells the router never explored, the model has nothing to learn from.
3. An exploration plan: for exploration rates of 1% to 20% (uniform over eligible gateways), how many attempts and days of logging would give a DR interval of `--ci-width` (default 0.3 pp), and the success rate the exploration costs. The cost assumes untried gateways are `--gap` worse than the chosen one (default 1 pp), because the log cannot tell.

## How far to trust it

PayGym checks these estimators against simulated ground truth, including logs with wrong propensities: see the OPE validation table in the docs. Two limits apply to real logs. Estimates assume each attempt's outcome does not depend on how the rest of the traffic was routed, so they ignore capacity effects (herding). They also assume the traffic mix in the log is the mix you care about.
