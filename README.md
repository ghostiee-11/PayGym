# PayGym

An open, non-stationary payment-routing simulator and off-policy evaluation (OPE) benchmark: "Gymnasium for payment routing".

PayGym knows every gateway's true success probability at every moment, so regret, detection delay and OPE error are exact, not estimated.

**Status:** early development (phase 0). Nothing is usable yet.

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
