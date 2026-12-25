// One iteration = one routing request, then its feedback (D-37a: concurrent feedback).
// Env: URL, RATE (iterations/s), DUR, T0 (event-time origin, epoch s), RUN (txn id prefix), OUT.
import http from "k6/http";
import { Trend } from "k6/metrics";

const route = new Trend("route_ms", true);
const H = { headers: { "content-type": "application/json" } };

export const options = {
  summaryTrendStats: ["p(50)", "p(99)", "max"],
  scenarios: {
    load: {
      executor: "constant-arrival-rate",
      rate: Number(__ENV.RATE),
      timeUnit: "1s",
      duration: __ENV.DUR || "10s",
      preAllocatedVUs: 50,
      maxVUs: 400,
    },
  },
};

export default function () {
  const ts = Date.now() / 1000 - Number(__ENV.T0);
  const issuer = Math.floor(Math.random() * 10); // 10 issuers x 5 methods = 50 cells
  const method = Math.floor(Math.random() * 5);
  const r = http.post(`${__ENV.URL}/v1/route`, JSON.stringify({ ts, issuer, method }), H);
  route.add(r.timings.duration);
  if (r.status !== 200) return;
  const fb = { txn_id: `${__ENV.RUN}-${__VU}-${__ITER}`, ts, issuer, method,
               gateway: r.json("gateway"), success: Math.random() < 0.9 };
  http.post(`${__ENV.URL}/v1/feedback`, JSON.stringify(fb), H);
}

export function handleSummary(data) {
  return { [__ENV.OUT]: JSON.stringify(data.metrics) };
}
