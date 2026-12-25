//! HTTP + JSON front for `service::Service` (D-35). Route and feedback take one object or an
//! array (the simulator sends a bucket at a time). Flags: see `usage`.

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use metrics::{counter, histogram};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use paygym_router::policy::{Config, Decision};
use paygym_router::service::{Feedback, RouteReq, Service};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    fn into_vec(self) -> (Vec<T>, bool) {
        match self {
            OneOrMany::One(x) => (vec![x], false),
            OneOrMany::Many(v) => (v, true),
        }
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum Routed {
    One(Decision),
    Many(Vec<Decision>),
}

struct App {
    svc: Service,
    prom: PrometheusHandle,
    snapshot: Option<String>,
}

type Res<T> = Result<Json<T>, (StatusCode, String)>;

fn bad(e: String) -> (StatusCode, String) {
    counter!("router_bad_requests_total").increment(1);
    (StatusCode::BAD_REQUEST, e)
}

async fn route(State(app): State<Arc<App>>, Json(body): Json<OneOrMany<RouteReq>>) -> Res<Routed> {
    let t0 = Instant::now();
    let (reqs, many) = body.into_vec();
    let out = reqs
        .iter()
        .map(|r| app.svc.route(r))
        .collect::<Result<Vec<_>, _>>()
        .map_err(bad)?;
    counter!("router_route_total").increment(out.len() as u64);
    histogram!("router_route_seconds").record(t0.elapsed().as_secs_f64());
    Ok(Json(if many {
        Routed::Many(out)
    } else {
        Routed::One(out.into_iter().next().unwrap())
    }))
}

async fn feedback(
    State(app): State<Arc<App>>,
    Json(body): Json<OneOrMany<Feedback>>,
) -> Res<Value> {
    let (fbs, _) = body.into_vec();
    let mut applied = 0;
    for f in &fbs {
        applied += app.svc.feedback(f).map_err(bad)? as u64;
    }
    let dup = fbs.len() as u64 - applied;
    counter!("router_feedback_total").increment(applied);
    counter!("router_feedback_duplicate_total").increment(dup);
    Ok(Json(json!({"applied": applied, "duplicates": dup})))
}

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    let g: Vec<Value> = app
        .svc
        .health()
        .iter()
        .enumerate()
        .map(|(i, &(s, n))| {
            let rate = if n > 0.0 { Some(s / n) } else { None };
            json!({"gateway": i, "successes": s, "attempts": n, "success_rate": rate})
        })
        .collect();
    Json(json!({"policy": app.svc.cfg, "clock": app.svc.clock(), "gateways": g}))
}

/// Exporter output plus the policy's own per-gateway view, computed at scrape time so the
/// hot path pays nothing. Attempts are the policy's windowed or discounted counts.
async fn metrics(State(app): State<Arc<App>>) -> String {
    let mut out = app.prom.render();
    let h = app.svc.health();
    for (name, pick) in [("attempts", 1), ("successes", 0)] {
        out += &format!("# TYPE router_gateway_{name} gauge\n");
        for (g, &(s, n)) in h.iter().enumerate() {
            let v = if pick == 1 { n } else { s };
            out += &format!("router_gateway_{name}{{gateway=\"{g}\"}} {v}\n");
        }
    }
    out
}

fn write_snapshot(app: &App) -> Result<String, String> {
    let path = app.snapshot.as_ref().ok_or("started without --snapshot")?;
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, app.svc.snapshot()).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())?; // atomic swap
    Ok(path.clone())
}

async fn snapshot(State(app): State<Arc<App>>) -> Res<Value> {
    let path = write_snapshot(&app).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(json!({"written": path})))
}

fn usage() -> ! {
    eprintln!(
        "usage: paygym-router [--policy sr_window|d_ts|sw_ucb] [--gateways 5] [--methods 4]\n  \
         [--host 127.0.0.1] [--port 8080] [--shards 64] [--seed 0] [--snapshot PATH] [--dedup 1000000]\n  \
         [--gamma 0.99] [--draws 128] [--tick-s 0.1] [--window-s 60] [--xi 0.6]\n  \
         [--bucket-size 100] [--max-buckets 10] [--hedging 0.05]\n\
         A snapshot file that exists is restored at start and overrides the policy flags."
    );
    std::process::exit(2)
}

#[tokio::main]
async fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    const FLAGS: [&str; 17] = [
        "--policy",
        "--host",
        "--gateways",
        "--methods",
        "--port",
        "--shards",
        "--seed",
        "--snapshot",
        "--gamma",
        "--draws",
        "--window-s",
        "--xi",
        "--bucket-size",
        "--max-buckets",
        "--hedging",
        "--tick-s",
        "--dedup",
    ];
    let known = |k: &String| FLAGS.contains(&k.as_str());
    if argv.len() % 2 == 1 || !argv.iter().step_by(2).all(known) {
        usage();
    }
    let args: HashMap<&str, &str> = argv
        .chunks(2)
        .map(|p| (&p[0][2..], p[1].as_str()))
        .collect();
    fn arg<T: std::str::FromStr>(a: &HashMap<&str, &str>, k: &str, d: T) -> T {
        a.get(k)
            .map_or(d, |v| v.parse().unwrap_or_else(|_| usage()))
    }
    let cfg = match arg(&args, "policy", "d_ts".to_string()).as_str() {
        "sr_window" => Config::SrWindow {
            bucket_size: arg(&args, "bucket-size", 100),
            max_buckets: arg(&args, "max-buckets", 10),
            hedging: arg(&args, "hedging", 0.05),
        },
        "d_ts" => Config::DTs {
            gamma: arg(&args, "gamma", 0.99),
            draws: arg(&args, "draws", 128),
            tick_s: arg(&args, "tick-s", 0.1),
        },
        "sw_ucb" => Config::SwUcb {
            window_s: arg(&args, "window-s", 60.0),
            xi: arg(&args, "xi", 0.6),
        },
        _ => usage(),
    };
    let snap_path = args.get("snapshot").map(|s| s.to_string());
    let svc = match snap_path.as_ref().and_then(|p| std::fs::read(p).ok()) {
        Some(bytes) => {
            let s = Service::restore(&bytes).expect("snapshot is corrupt");
            eprintln!("restored {} from snapshot", s.cfg.name());
            s
        }
        None => Service::new(
            cfg,
            arg(&args, "gateways", 5),
            arg(&args, "methods", 4),
            arg(&args, "shards", 64),
            arg(&args, "seed", 0),
            arg(&args, "dedup", 1_000_000),
        ),
    };
    let prom = PrometheusBuilder::new().install_recorder().unwrap();
    let upkeep = prom.clone();
    tokio::spawn(async move {
        loop {
            // without this, histogram samples pile up until a scrape (exporter docs)
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            upkeep.run_upkeep();
        }
    });
    let app = Arc::new(App {
        svc,
        prom,
        snapshot: snap_path,
    });
    let router = Router::new()
        .route("/v1/route", post(route))
        .route("/v1/feedback", post(feedback))
        .route("/v1/health/gateways", get(health))
        .route("/v1/admin/snapshot", post(snapshot))
        .route("/metrics", get(metrics))
        .with_state(app.clone());
    let host = arg(&args, "host", "127.0.0.1".to_string()); // 0.0.0.0 in a container
    let port: u16 = arg(&args, "port", 8080);
    let listener = tokio::net::TcpListener::bind((host.as_str(), port))
        .await
        .unwrap();
    eprintln!("{} listening on {host}:{port}", app.svc.cfg.name());
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            use tokio::signal::unix::{SignalKind, signal};
            let mut term = signal(SignalKind::terminate()).unwrap(); // docker stop
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
        })
        .await
        .unwrap();
    if app.snapshot.is_some() {
        eprintln!("snapshot: {:?}", write_snapshot(&app));
    }
}
