# PayGym design

Status: frozen for P1. A change to anything here needs a line in `decisions.md` first.

## 1. Entities and time

- **Gateways** `g = 1..G` (3 to 200), each with capacity `cap_g` (transactions per second), fees per method, and a latency profile.
- **Cells** `c = (issuer, method)`. Issuers 10 to 50 banks; methods `card, upi_intent, upi_collect, netbanking, wallet`. Card transactions also carry network and BIN country, folded into the issuer.
- **Eligibility** `E[t, c, g] ∈ {0,1}`, piecewise constant, changed only by scenario events.
- **Time** is event time in seconds (float). The engine advances in buckets of `Δ = 0.1 s` by default. `Δ` small enough that each bucket holds at most one transaction gives exact per-event mode (D-15).

## 2. True success probability

For a transaction in cell `c` with amount `m` routed to gateway `g` at time `t`:

```
logit q(t,c,g) = b_g + b_issuer + b_method + b_{g,issuer} + f(m) + s(hour(t))
                 + r_g(t) + d_g(t)
p(t,c,g)       = sigmoid(logit q) * (1 - fail_issuer(t, issuer))
p_eff(t,c,g)   = p(t,c,g) * k(ρ_g(t)),   ρ_g = load_g / cap_g
k(ρ)           = 1                     if ρ <= 1
               = exp(-κ (ρ - 1))       if ρ > 1
```

- `b_{g,issuer} ~ Normal(0, σ_int²)`. `σ_int` is the swept assumption of D-13h, set so the 95% range of the spread spans 0 to 20 points.
- `f(m)`: piecewise constant over amount buckets. `s(h)`: two-term Fourier series in hour of day.
- `r_g(t)`: gateway regime offset. A 3-state continuous-time Markov chain over `{healthy, degraded, down}` with offsets `{0, -δ_g, -∞}`. Scripted events override the chain for their window.
- `d_g(t)`: Ornstein-Uhlenbeck drift, `dd = -θ d dt + σ dW`, stepped exactly per bucket.
- `fail_issuer(t, i)`: probability of an issuer-technical failure. Its own 2-state chain `{up, down}` plus a base rate fitted to NPCI TD. It is identical across gateways, so routing cannot avoid it (D-13b).
- `fail_net(t, m)`: probability of a network-wide technical failure for method `m` (for example the UPI switch), scripted per scenario. It combines with the issuer term as `fail = 1 - (1 - fail_issuer)(1 - fail_net)` and is also not routable (D-13s).
- `load_g(t)`: transactions sent to `g` in the last 1 s (a sliding window over buckets). Capacity coupling makes `p_eff` depend on the policy, which is why ground truth needs rollouts (section 6).

## 3. Outcome of one attempt

Each attempt has pre-drawn uniforms (section 5). With `u_user`, `u_issuer`, `u_route`, `u_lat`:

1. If `u_user < p_user(c)`: **user-caused** failure (`insufficient_funds, user_abandon, wrong_pin, risk_decline`, split by fixed shares). `p_user` is fitted to NPCI BD for UPI and set per method otherwise.
2. Else if `u_issuer < fail`: **issuer-technical** failure (`issuer_down`).
3. Else if `u_route < p_eff(t,c,g)`: **success**.
4. Else **gateway-caused** failure (`gateway_error`).

Latency is `LogNormal(μ_g, σ_g)` from `u_lat`. If latency exceeds the timeout `T` (default 30 s for cards, 120 s for UPI), the attempt is a `timeout` failure at `T`. If step 3 had succeeded, the timeout resolves as a **late success** with probability `π_late`, reported at maturity. Each attempt is counted once, at its final state.

Steps 1 and 2 do not depend on `g`, so routing cannot change them. Under common random numbers they are identical for every policy (edge case #8).

## 4. Feedback delay and retries

- **Maturity:** `matured_ts = ts + latency` for cards. For UPI, with probability `π_pending` the outcome stays pending for `LogNormal(μ_pend, σ_pend)` minutes. Policies see an outcome only at its `matured_ts` (edge case #9). Matured feedback is delivered at bucket boundaries.
- **Retries:** after a failure the customer retries with probability `π_retry(failure_code)` after `LogNormal` seconds. The retry is a new attempt with the same `order_id`, `attempt_no + 1`. With merchant failover on, the failed gateway is removed from the retry's eligible set (edge case #12). At most 3 attempts per order.
- **Double debit:** a gateway-caused failure debits the customer with probability `π_debit` and is reversed after a delay. Counted per order (edge case #11).

## 5. Randomness and common random numbers

- One root `SeedSequence(seed)` spawns independent streams: `arrivals, regimes, issuer_regimes, drift, attempt, policy`. Each stream is used only for its own purpose (D-18).
- **Per-order random blocks.** When an order arrives, the `attempt` stream draws its whole block for every possible attempt: 7 uniforms (user failure, user failure code, issuer failure, routing, late success, pending, retry) and 3 standard normals (latency, pending duration, retry delay) per attempt. Arrivals do not depend on the policy, so blocks are drawn in the same order for every policy, and whether attempt 2 happens never shifts another order's draws. Two policies on the same seed therefore differ only through their decisions (D-10, D-10a). Only the blocks of orders waiting to retry are kept in memory.
- World paths (arrivals, regimes, drift) do not depend on the policy and are drawn up front for the whole horizon.
- The policy gets its own stream, so a randomised policy never perturbs the world.

## 6. Ground truth and oracles

- **Stored ground truth:** per `(bucket, gateway, cell)`, the capacity-free probability `p` and the realised load. Never per transaction (D-41).
- **Policy true value:** the policy's success rate when rolled out on the same seed (D-11). Logged outcomes are exact draws from that rollout, so the rollout mean equals the logged mean (edge case #29).
- **Dynamic oracle (capacity-aware):** in each bucket, allocate that bucket's arrivals to eligible gateways to maximise expected successes given true `p` and `k(ρ)`, taking the load from earlier buckets as given. Solved by greedy water-filling: send each next transaction where its marginal gain is largest. This is exact when each gateway's expected successes `n · p · k(n / cap)` is concave in `n` over the loads reached, which holds for `κ ≤ 1`. For larger `κ` it is a heuristic; a test compares it with brute force on small instances and reports the gap. The oracle is myopic across buckets, so it is a strong reference, not a proven upper bound: regret can be slightly negative and is reported as computed.
- **Static best in hindsight:** the single fixed gateway priority per cell with the highest rollout value over the horizon.
- **Regret** of a policy = oracle expected successes minus the policy's expected successes. Expected successes are computed from true `p_eff`, not realised draws, which removes outcome noise from the regret curve.

## 7. Interfaces

```python
@dataclass(frozen=True)
class ContextBatch:  # n transactions decided in one bucket
    ts: np.ndarray  # float64[n] event time
    txn_id: np.ndarray  # int64[n]
    order_id: np.ndarray  # int64[n]
    attempt_no: np.ndarray  # int8[n]
    issuer: np.ndarray  # int16[n]
    method: np.ndarray  # int8[n]
    amount: np.ndarray  # float64[n]
    eligible: np.ndarray  # bool[n, G]


@dataclass(frozen=True)
class Decision:
    action: np.ndarray  # int16[n], eligible[i, action[i]] must be True
    propensity: np.ndarray  # float64[n, G], rows sum to 1, zero where ineligible
    propensity_se: np.ndarray | None  # float64[n, G] for Monte Carlo propensities (D-24)


@dataclass(frozen=True)
class FeedbackBatch:  # outcomes that matured since the last call
    txn_id: np.ndarray  # int64[k]
    action: np.ndarray  # int16[k]
    outcome: np.ndarray  # bool[k]
    failure_code: np.ndarray  # int8[k], FailureCode values
    latency_ms: np.ndarray  # float64[k]
    ts: np.ndarray  # float64[k] decision time
    matured_ts: np.ndarray  # float64[k]


class Policy(Protocol):
    name: str

    def reset(self, seed: np.random.SeedSequence, n_gateways: int) -> None: ...
    def act(self, ctx: ContextBatch) -> Decision: ...
    def update(self, fb: FeedbackBatch) -> None: ...
```

The engine checks every `Decision`: actions must be eligible, propensities must be zero off the eligible set and sum to 1 within 1e-9. A violation raises an error naming the transaction (edge case #14). Policies never receive the world, the ground truth or another policy's state (edge case #40).

## 8. Engine loop

```
for each bucket [t, t+Δ):
    deliver FeedbackBatch of attempts with matured_ts in [t, t+Δ)  -> policy.update
    build ContextBatch of new orders and due retries arriving in the bucket
    decision = policy.act(ctx); validate
    load_g += counts per gateway; compute p_eff with the current load
    resolve outcomes from pre-drawn uniforms (section 3)
    schedule maturity and retries; append attempts to the attempt log
    record ground truth for the bucket
```

Everything inside a bucket is vectorised with NumPy. Target: 1M transactions under 60 s on a laptop with a trivial policy (D-14).

## 9. Metrics

Each is reported per seed and aggregated with a 95% CI. Comparisons use paired per-seed differences (D-27b).

| Metric | Definition |
|---|---|
| Success rate | Successful attempts / attempts; also per order (any attempt succeeds) |
| SR in degradation windows | Success rate restricted to buckets where any eligible gateway is not healthy |
| Regret | Section 6, cumulative and per window |
| Fee-adjusted value | Sum over successes of `amount - fee` |
| Exploration cost | Regret accumulated in buckets where every gateway is healthy |
| Traffic concentration | Herfindahl-Hirschman index of gateway shares per minute |
| Time to detect / recover | Seconds from a regime change to the policy moving most traffic away / back |
| Customer p99 latency | Over attempts, including timeouts |
| OPE error | Estimate minus rollout value; absolute and relative; CI coverage over seeds |

## 10. Attempt log

Parquet, schema `v1`, partitioned as `scenario=<id>/run=<seed>` (D-38). `attempts.parquet` columns: `run_id, bucket, ts, txn_id, order_id, attempt_no, issuer, method, amount, action, propensity (chosen action), outcome, failure_code, latency_ms, fee, matured_ts`, plus `propensity_vec` and `eligible_mask` when G is 32 or less (D-41a). `ground_truth.parquet` holds per-bucket `season, gw_offset, gw_state, issuer_fail, network_fail, load_tps`; `ground_truth_attempts.parquet` holds per-attempt `gt_p_success` and `gt_p_best` (D-41). The same seed must give byte-identical files.
