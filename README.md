# PayGym

An open, non-stationary payment-routing simulator and off-policy evaluation (OPE) benchmark: "Gymnasium for payment routing".

PayGym knows every gateway's true success probability at every moment, so regret, detection delay and OPE error are exact, not estimated.

**Status:** early development (v0.1). Six calibrated scenarios, eight routing policies, a capacity-aware oracle, and multi-seed evaluation with paired confidence intervals. Off-policy evaluation comes in v0.2.

## Quickstart

```bash
pip install paygym  # not on PyPI yet: pip install git+https://github.com/ghostiee-11/PayGym
```

```python
import paygym
from paygym.policies.bandits import DiscountedTS
from paygym.policies.baselines import StaticPriority
from paygym.policies.sr_window import SRWindow

if __name__ == "__main__":
    # The IPL-surge gateway collapse at a tenth of its traffic, in 0.5 s decision buckets,
    # so it finishes in under a minute. Drop the overrides for the full scenario.
    res = paygym.evaluate(
        [StaticPriority(), SRWindow(), DiscountedTS()],
        scenarios=["ipl_surge-v1"],
        seeds=range(2),
        overrides={"horizon_s": 1500.0, "bucket_s": 0.5, "traffic": {"base_tps": 50.0}},
    )
    print(res.paired("ipl_surge-v1", "d_ts", "static_priority", "sr_excl_user"))
    print(res.report("out/quickstart"))  # Markdown, HTML, JSON and a regret chart
```

Scenarios: `paygym.list_scenarios()`. Each has a card in [docs/scenarios/](docs/scenarios/) and pins a calibration snapshot ([docs/calibration.md](docs/calibration.md)). A Gymnasium environment is in `paygym.gym.PayGymEnv` (`pip install paygym[gym]`).

## Rust router demo

```bash
docker compose up --build
```

Starts the Rust router (`router/`, Discounted Thompson sampling), a driver that replays the flapping-gateway scenario through it about 200x faster than real time, Prometheus, and Grafana at http://localhost:3000 with the "PayGym router" dashboard: each gateway's estimated success rate and traffic share, throughput and route latency. `docker compose stop` saves the router's state and the next start restores it.

## Development

```bash
uv sync
uv run pytest
cargo test
```

## Notice

Independent open-source project, not affiliated with Razorpay, Juspay, Stripe, Dream11 or any other company named in this repository.

## License

Apache-2.0. See [LICENSE](LICENSE).
