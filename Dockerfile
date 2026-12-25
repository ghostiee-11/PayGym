# Two images from one file: `router` (the Rust service) and `sim` (the Python demo driver).
FROM rust:1.100-slim-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY router router
RUN cargo build --release --locked -p paygym-router

FROM debian:bookworm-slim AS router
COPY --from=build /src/target/release/paygym-router /usr/local/bin/
RUN mkdir /data && chown 65534 /data
USER 65534
EXPOSE 8080
ENTRYPOINT ["paygym-router"]

FROM astral/uv:0.9-python3.12-bookworm-slim AS sim
WORKDIR /app
ENV UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src src
RUN uv sync --locked --no-dev
COPY experiments experiments
ENTRYPOINT ["uv", "run", "--no-sync", "python", "experiments/p5_demo.py"]
