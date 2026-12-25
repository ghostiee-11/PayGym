//! The service state behind the HTTP layer: policy states sharded by key (D-32), idempotent
//! feedback (D-34), per-gateway health and JSON snapshots. No HTTP here, so it is unit tested.

use crate::policy::{Config, Decision, State};
use crate::rng::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Deserialize)]
pub struct RouteReq {
    pub ts: f64,
    pub issuer: u32,
    pub method: u32,
    /// Missing means every gateway is eligible.
    pub eligible: Option<Vec<bool>>,
}

#[derive(Deserialize)]
pub struct Feedback {
    pub txn_id: String,
    pub ts: f64,
    pub issuer: u32,
    pub method: u32,
    pub gateway: usize,
    pub success: bool,
}

#[derive(Serialize, Deserialize)]
struct Shard {
    states: HashMap<u64, State>,
    rng: Rng,
}

/// Remembered txn ids, sharded by id hash so they spread evenly whatever the policy's key.
#[derive(Serialize, Deserialize)]
struct Seen {
    ids: HashSet<u64>,
    order: VecDeque<u64>, // oldest first; evicted past `dedup_cap`
}

#[derive(Serialize, Deserialize)]
pub struct Service {
    pub cfg: Config,
    pub gateways: usize,
    pub methods: u32,
    dedup_cap: usize,
    shards: Vec<Mutex<Shard>>,
    seen: Vec<Mutex<Seen>>,
    /// Latest event time of an accepted request, as f64 bits (for ts >= 0 they order like the
    /// numbers). A client attaching to a restored router starts after it.
    #[serde(default)]
    clock: AtomicU64,
}

/// 64-bit FNV-1a: 8 bytes per remembered id instead of the string. Two ids collide with
/// odds near n^2 / 2^65 (3e-8 at a million), and a collision drops a real outcome as a resend.
fn fnv1a(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

impl Seen {
    /// Sized at twice the cap: under half full, the table clears its tombstones in place
    /// instead of doubling once they pile up (a late one-off jump the 72 h soak showed).
    fn new(cap: usize) -> Self {
        Seen {
            ids: HashSet::with_capacity(2 * cap),
            order: VecDeque::with_capacity(cap + 1),
        }
    }
}

impl Service {
    /// `dedup`: txn ids remembered in all, split evenly over the shards.
    pub fn new(
        cfg: Config,
        gateways: usize,
        methods: u32,
        n_shards: usize,
        seed: u64,
        dedup: usize,
    ) -> Self {
        let cap = (dedup / n_shards).max(1);
        let shards = (0..n_shards as u64)
            .map(|i| {
                Mutex::new(Shard {
                    states: HashMap::new(),
                    rng: Rng::new(seed.wrapping_add(i)),
                })
            })
            .collect();
        Service {
            cfg,
            gateways,
            methods,
            dedup_cap: cap,
            shards,
            seen: (0..n_shards).map(|_| Mutex::new(Seen::new(cap))).collect(),
            clock: AtomicU64::new(0),
        }
    }

    fn key(&self, ts: f64, issuer: u32, method: u32) -> Result<u64, String> {
        if !ts.is_finite() || ts < 0.0 {
            return Err(format!("bad ts {ts}"));
        }
        if method >= self.methods {
            return Err(format!("method {method} >= {}", self.methods));
        }
        Ok(self.cfg.key(issuer, method, self.methods))
    }

    fn tick(&self, ts: f64) {
        self.clock.fetch_max((ts + 0.0).to_bits(), Relaxed); // + 0.0 turns -0.0 into 0.0
    }

    pub fn clock(&self) -> f64 {
        f64::from_bits(self.clock.load(Relaxed))
    }

    fn shard(&self, key: u64) -> std::sync::MutexGuard<'_, Shard> {
        self.shards[(key % self.shards.len() as u64) as usize]
            .lock()
            .unwrap()
    }

    pub fn route(&self, r: &RouteReq) -> Result<Decision, String> {
        let key = self.key(r.ts, r.issuer, r.method)?;
        let all = vec![true; self.gateways];
        let eligible = r.eligible.as_ref().unwrap_or(&all);
        if eligible.len() != self.gateways || !eligible.contains(&true) {
            return Err("eligible needs one entry per gateway and one true".into());
        }
        self.tick(r.ts);
        let mut sh = self.shard(key);
        let Shard { states, rng, .. } = &mut *sh;
        let st = states
            .entry(key)
            .or_insert_with(|| self.cfg.new_state(self.gateways));
        Ok(st.route(&self.cfg, r.ts, eligible, rng))
    }

    /// Ok(false) for a txn_id already seen, which changes nothing.
    pub fn feedback(&self, f: &Feedback) -> Result<bool, String> {
        let key = self.key(f.ts, f.issuer, f.method)?;
        if f.gateway >= self.gateways {
            return Err(format!("gateway {} >= {}", f.gateway, self.gateways));
        }
        self.tick(f.ts);
        let id = fnv1a(&f.txn_id);
        {
            let mut seen = self.seen[(id % self.seen.len() as u64) as usize]
                .lock()
                .unwrap();
            if !seen.ids.insert(id) {
                return Ok(false);
            }
            seen.order.push_back(id);
            if seen.order.len() > self.dedup_cap {
                let old = seen.order.pop_front().unwrap();
                seen.ids.remove(&old);
            }
        } // released before the state lock: never two locks at once
        self.shard(key)
            .states
            .entry(key)
            .or_insert_with(|| self.cfg.new_state(self.gateways))
            .feedback(&self.cfg, f.ts, f.gateway, f.success);
        Ok(true)
    }

    /// (successes, attempts) per gateway, summed over every key.
    pub fn health(&self) -> Vec<(f64, f64)> {
        let mut tot = vec![(0.0, 0.0); self.gateways];
        for sh in &self.shards {
            for st in sh.lock().unwrap().states.values() {
                for (t, c) in tot.iter_mut().zip(st.counts()) {
                    *t = (t.0 + c.0, t.1 + c.1);
                }
            }
        }
        tot
    }

    /// ponytail: shards are locked one at a time, so a snapshot taken under traffic is not one
    /// instant; take it quiesced (or on shutdown) when that matters.
    pub fn snapshot(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap()
    }

    pub fn restore(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s_cfg() -> Config {
        Config::DTs {
            gamma: 0.99,
            draws: 64,
            tick_s: 0.0,
        }
    }

    fn svc() -> Service {
        Service::new(s_cfg(), 3, 2, 4, 7, 1000)
    }

    fn fb(id: &str, ts: f64, gateway: usize, success: bool) -> Feedback {
        Feedback {
            txn_id: id.into(),
            ts,
            issuer: 1,
            method: 0,
            gateway,
            success,
        }
    }

    fn req(ts: f64) -> RouteReq {
        RouteReq {
            ts,
            issuer: 1,
            method: 0,
            eligible: None,
        }
    }

    #[test]
    fn duplicate_feedback_counts_once() {
        let s = svc();
        assert_eq!(s.feedback(&fb("a", 1.0, 2, true)), Ok(true));
        assert_eq!(s.feedback(&fb("a", 1.0, 2, true)), Ok(false));
        assert_eq!(s.health()[2], (1.0, 1.0));
    }

    #[test]
    fn dedup_memory_is_bounded() {
        let mut s = svc();
        s.dedup_cap = 2;
        for id in ["a", "b", "c"] {
            s.feedback(&fb(id, 1.0, 0, true)).unwrap();
        }
        let held: usize = s.seen.iter().map(|m| m.lock().unwrap().ids.len()).sum();
        assert!(held <= 2 * s.seen.len()); // at most dedup_cap per id shard
        s.dedup_cap = 1;
        let one = Service::new(s.cfg.clone(), 3, 2, 1, 7, 1); // one id shard: strict FIFO
        for id in ["a", "b"] {
            one.feedback(&fb(id, 1.0, 0, true)).unwrap();
        }
        assert_eq!(one.feedback(&fb("a", 1.0, 0, true)), Ok(true)); // "a" was evicted
        assert_eq!(one.feedback(&fb("a", 1.0, 0, true)), Ok(false));
    }

    #[test]
    fn dedup_tables_never_grow_under_churn() {
        let s = Service::new(s_cfg(), 3, 2, 1, 7, 1000);
        let size = |s: &Service| {
            let seen = s.seen[0].lock().unwrap();
            (seen.ids.capacity(), seen.order.capacity())
        };
        // capacity() is items plus free room: tombstones lower it, only a resize raises it
        let start = size(&s);
        for i in 0..200_000 {
            s.feedback(&fb(&i.to_string(), 1.0, 0, true)).unwrap();
            let now = size(&s);
            assert!(
                now.0 <= start.0 && now.1 == start.1,
                "grew at {i}: {now:?} > {start:?}"
            );
        }
    }

    #[test]
    fn rejects_bad_input() {
        let s = svc();
        assert!(s.feedback(&fb("x", 1.0, 3, true)).is_err());
        assert!(s.feedback(&fb("x", f64::NAN, 0, true)).is_err());
        let mut r = req(1.0);
        r.method = 2;
        assert!(s.route(&r).is_err());
        r.method = 0;
        r.eligible = Some(vec![false; 3]);
        assert!(s.route(&r).is_err());
        r.eligible = Some(vec![true; 2]);
        assert!(s.route(&r).is_err());
        assert_eq!(s.clock(), 0.0); // rejected requests leave the clock alone
        s.route(&req(-0.0)).unwrap(); // -0.0 bits would be the largest u64
        s.route(&req(2.0)).unwrap();
        assert_eq!(s.clock(), 2.0);
    }

    #[test]
    fn snapshot_restores_identical_decisions() {
        let s = svc();
        for t in 0..200 {
            let d = s.route(&req(t as f64)).unwrap();
            s.feedback(&fb(&t.to_string(), t as f64, d.gateway, d.gateway == 1))
                .unwrap();
        }
        let r = Service::restore(&s.snapshot()).unwrap();
        assert_eq!(r.clock(), 199.0);
        for t in 200..260 {
            assert_eq!(s.route(&req(t as f64)), r.route(&req(t as f64)));
        }
        assert_eq!(r.feedback(&fb("5", 5.0, 0, true)), Ok(false)); // dedup survives too
    }
}
