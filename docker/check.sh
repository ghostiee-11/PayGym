#!/bin/sh
# Smoke test for docker-compose.yml: the driver's traffic reaches the router, Prometheus
# scrapes all 6 gateways, Grafana serves the dashboard, and the router saves its snapshot on
# `docker compose stop` and restores it on start, and a restarted driver resumes its clock.
# Needs docker, curl and jq.
set -eu
q() { curl -sf "localhost:9090/api/v1/query" --data-urlencode "query=$1" | jq -r '.data.result[0].value[1] // 0'; }
docker compose up -d --build
sr='count(router_gateway_successes / router_gateway_attempts >= 0)'
ready() {
  [ "$(q "$sr")" = 6 ] && docker compose logs sim | grep 'run 0 from event time 0 s' &&
    curl -sf localhost:3000/api/dashboards/uid/paygym-router | jq -e '.dashboard.panels | length == 4'
}
for _ in $(seq 60); do ready && break; sleep 5; done
echo "gateways with a success rate: $(q "$sr"), routed: $(q router_route_total)"
ready
docker compose stop router
docker compose logs router | grep 'snapshot: Ok'
docker compose start router
sleep 2
docker compose logs router | grep 'restored d_ts from snapshot'
docker compose start sim  # it exited when the router stopped; it must resume, not restart at 0
for _ in $(seq 30); do docker compose logs sim | grep -E 'run 0 from event time [1-9]' && break; sleep 5; done
docker compose logs sim | grep -E 'run 0 from event time [1-9]'
echo ok
