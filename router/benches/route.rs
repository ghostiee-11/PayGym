//! Cost of one routing decision and one feedback in the policy core, no HTTP, at the load
//! test's size (200 gateways). D-TS state is warmed so posteriors take the Normal path, as
//! they do in steady traffic.

use criterion::{Criterion, criterion_group, criterion_main};
use paygym_router::policy::Config;
use paygym_router::rng::Rng;
use std::hint::black_box;

const G: usize = 200;

fn bench(c: &mut Criterion) {
    let eligible = vec![true; G];
    let configs = [
        (
            "d_ts_k100",
            Config::DTs {
                gamma: 0.99,
                draws: 100,
                tick_s: 0.0,
            },
        ),
        (
            "d_ts_k1000",
            Config::DTs {
                gamma: 0.99,
                draws: 1000,
                tick_s: 0.0,
            },
        ),
        (
            "d_ts_k100_cached",
            Config::DTs {
                gamma: 0.99,
                draws: 100,
                tick_s: 0.1,
            },
        ),
        (
            "d_ts_k1000_cached",
            Config::DTs {
                gamma: 0.99,
                draws: 1000,
                tick_s: 0.1,
            },
        ),
        (
            "sw_ucb",
            Config::SwUcb {
                window_s: 60.0,
                xi: 0.6,
            },
        ),
        (
            "sr_window",
            Config::SrWindow {
                bucket_size: 100,
                max_buckets: 10,
                hedging: 0.05,
            },
        ),
    ];
    for (name, cfg) in configs {
        let mut st = cfg.new_state(G);
        let mut rng = Rng::new(0);
        for i in 0..50 * G {
            st.feedback(&cfg, 1.0, i % G, rng.uniform() < 0.9); // about 50 attempts each
        }
        c.bench_function(&format!("route/{name}"), |b| {
            b.iter(|| black_box(st.route(&cfg, 2.0, &eligible, &mut rng)))
        });
        let mut i = 0;
        c.bench_function(&format!("feedback/{name}"), |b| {
            b.iter(|| {
                i += 1;
                st.feedback(&cfg, 2.0, i % G, true)
            })
        });
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
