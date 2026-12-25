#!/bin/sh
# Smoke test for docker-compose.yml: the driver's traffic reaches the router, Prometheus
# scrapes all 6 gateways, Grafana serves the dashboard, and the router saves its snapshot on
# `docker compose stop` and restores it on start. Needs docker, curl and jq.
set -eu
q() { curl -sf "localhost:9090/api/v1/query" --data-urlencode "query=$1" | jq -r '.data.result[0].value[1] // 0'; }
docker compose up -d --build
for _ in $(seq 60); do
  [ "$(q 'count(router_gateway_successes / router_gateway_attempts >= 0)')" = 6 ] && break
  sleep 5
done
echo "gateways with a success rate: $(q 'count(router_gateway_successes / router_gateway_attempts >= 0)')"
echo "routed: $(q 'router_route_total')"
[ "$(q 'count(router_gateway_successes / router_gateway_attempts >= 0)')" = 6 ]
docker compose logs sim | grep 'run 0:'
curl -sf localhost:3000/api/dashboards/uid/paygym-router | jq -e '.dashboard.panels | length == 4'
docker compose stop router
docker compose logs router | grep 'snapshot: Ok'
docker compose start router
sleep 2
docker compose logs router | grep 'restored d_ts from snapshot'
echo ok
