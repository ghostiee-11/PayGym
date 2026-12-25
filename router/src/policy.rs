//! The three production policies (D-31), matching `paygym.policies` in Python:
//! SR-window with hedging (state per payment method), discounted Thompson sampling and
//! sliding-window UCB (state per issuer x method cell). Each state value covers one key and
//! is updated only in event time from requests, never the wall clock (D-33).

use crate::rng::Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum Config {
    SrWindow {
        bucket_size: u32,
        max_buckets: usize,
        hedging: f64,
    },
    DTs {
        gamma: f64,
        draws: usize,
        /// Draws are shared by a key's requests within one tick of event time, as the Python
        /// policy shares them within a bucket (D-37b); 0 draws fresh for every request.
        tick_s: f64,
    },
    SwUcb {
        window_s: f64,
        xi: f64,
    },
}

impl Config {
    pub fn name(&self) -> &'static str {
        match self {
            Config::SrWindow { .. } => "sr_window",
            Config::DTs { .. } => "d_ts",
            Config::SwUcb { .. } => "sw_ucb",
        }
    }

    /// The state key: payment method for SR-window, the (issuer, method) cell otherwise.
    pub fn key(&self, issuer: u32, method: u32, n_methods: u32) -> u64 {
        match self {
            Config::SrWindow { .. } => method as u64,
            _ => issuer as u64 * n_methods as u64 + method as u64,
        }
    }

    pub fn new_state(&self, g: usize) -> State {
        match self {
            Config::SrWindow { .. } => State::SrWindow {
                closed: vec![VecDeque::new(); g],
                cur: vec![(0, 0); g],
                score: vec![1.0; g], // decision-engine default for gateways with no history
            },
            Config::DTs { .. } => State::DTs {
                s: vec![0.0; g],
                n: vec![0.0; g],
                t: 0.0,
                cache: None,
            },
            Config::SwUcb { window_s, .. } => {
                let k = (window_s.round() as usize).max(1);
                State::SwUcb {
                    ring: vec![vec![(0.0, 0.0); g]; k],
                    s: vec![0.0; g],
                    n: vec![0.0; g],
                    sec: 0,
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum State {
    SrWindow {
        closed: Vec<VecDeque<(u32, u32)>>,
        cur: Vec<(u32, u32)>,
        score: Vec<f64>,
    },
    DTs {
        s: Vec<f64>,
        n: Vec<f64>,
        t: f64,
        cache: Option<Draws>,
    },
    SwUcb {
        ring: Vec<Vec<(f64, f64)>>,
        s: Vec<f64>,
        n: Vec<f64>,
        sec: i64,
    },
}

/// One tick's posterior draws for one key: each draw's winner, and their shares.
/// ponytail: one entry per key, so alternating eligibility patterns redraw every request;
/// key by pattern if real traffic does that.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Draws {
    tick: i64,
    eligible: Vec<bool>,
    winners: Vec<u32>,
    propensity: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Decision {
    pub gateway: usize,
    pub propensity: Vec<f64>,
}

fn argmax(score: &[f64], eligible: &[bool]) -> usize {
    let mut best = usize::MAX;
    for (g, (&s, &e)) in score.iter().zip(eligible).enumerate() {
        if e && (best == usize::MAX || s > score[best]) {
            best = g; // ties go to the lowest index, as numpy's argmax
        }
    }
    best
}

fn one_hot(g: usize, len: usize) -> Vec<f64> {
    let mut p = vec![0.0; len];
    p[g] = 1.0;
    p
}

/// `draws` posterior samples over the eligible gateways: each sample's winner and the
/// share of samples each gateway wins.
fn draw(s: &[f64], n: &[f64], eligible: &[bool], draws: usize, rng: &mut Rng, tick: i64) -> Draws {
    let g = eligible.len();
    // per gateway, once: Beta(a, b), or (mean, sd) of its Normal stand-in
    let post: Vec<(bool, f64, f64)> = (0..g)
        .map(|i| {
            let (a, b) = (1.0 + s[i], 1.0 + n[i] - s[i]);
            if a.min(b) > 10.0 {
                let var = a * b / ((a + b).powi(2) * (a + b + 1.0));
                (true, a / (a + b), var.sqrt())
            } else {
                (false, a, b)
            }
        })
        .collect();
    let mut sample = vec![0.0; g];
    let mut wins = vec![0usize; g];
    let winners = (0..draws)
        .map(|_| {
            for (i, &(normal, x, y)) in post.iter().enumerate() {
                sample[i] = if !eligible[i] {
                    f64::NEG_INFINITY // never wins; skip the draw
                } else if normal {
                    x + y * rng.normal()
                } else {
                    rng.beta(x, y)
                };
            }
            let w = argmax(&sample, eligible);
            wins[w] += 1;
            w as u32
        })
        .collect();
    Draws {
        tick,
        eligible: eligible.to_vec(),
        winners,
        propensity: wins.iter().map(|&w| w as f64 / draws as f64).collect(),
    }
}

impl State {
    /// Discounted TS forgets by gamma per second; SW-UCB drops seconds that left the window.
    fn advance(&mut self, cfg: &Config, ts: f64) {
        match (self, cfg) {
            (State::DTs { s, n, t, .. }, Config::DTs { gamma, .. }) if ts > *t => {
                let f = gamma.powf(ts - *t);
                s.iter_mut().chain(n.iter_mut()).for_each(|x| *x *= f);
                *t = ts;
            }
            (State::SwUcb { ring, s, n, sec }, Config::SwUcb { .. }) => {
                let now = ts as i64;
                let k = ring.len() as i64;
                if now <= *sec {
                    return;
                }
                for j in (*sec + 1)..=now.min(*sec + k) {
                    let slot = &mut ring[j.rem_euclid(k) as usize];
                    for (g, x) in slot.iter_mut().enumerate() {
                        s[g] = (s[g] - x.0).max(0.0); // round-off
                        n[g] = (n[g] - x.1).max(0.0);
                        *x = (0.0, 0.0);
                    }
                }
                *sec = now;
            }
            _ => {}
        }
    }

    /// Routes one transaction. `eligible` must have at least one true entry.
    pub fn route(&mut self, cfg: &Config, ts: f64, eligible: &[bool], rng: &mut Rng) -> Decision {
        self.advance(cfg, ts);
        let g = eligible.len();
        match (self, cfg) {
            (State::SrWindow { score, .. }, Config::SrWindow { hedging, .. }) => {
                let head = argmax(score, eligible);
                let alts = eligible
                    .iter()
                    .enumerate()
                    .filter(|&(i, &e)| e && i != head)
                    .count();
                let h = if alts > 0 { *hedging } else { 0.0 };
                let mut p: Vec<f64> = (0..g)
                    .map(|i| {
                        if eligible[i] && i != head {
                            h / alts as f64
                        } else {
                            0.0
                        }
                    })
                    .collect();
                p[head] = 1.0 - h;
                let u = rng.uniform();
                let mut acc = 0.0;
                let mut gateway = head;
                for (i, &pi) in p.iter().enumerate() {
                    acc += pi;
                    if pi > 0.0 && u < acc {
                        gateway = i;
                        break;
                    }
                }
                Decision {
                    gateway,
                    propensity: p,
                }
            }
            (State::DTs { s, n, cache, .. }, Config::DTs { draws, tick_s, .. }) => {
                // `draws` posterior samples; the propensity is the exact share each gateway
                // wins, and the transaction takes the winner of one sample at random (D-24).
                let tick = (ts / tick_s).floor() as i64; // tick_s 0: inf or NaN, never reused
                let fresh = matches!(cache, Some(c) if *tick_s > 0.0 && c.tick == tick
                    && c.eligible == eligible);
                if !fresh {
                    *cache = Some(draw(s, n, eligible, *draws, rng, tick));
                }
                let c = cache.as_ref().unwrap();
                Decision {
                    gateway: c.winners[rng.below(*draws)] as usize,
                    propensity: c.propensity.clone(),
                }
            }
            (State::SwUcb { s, n, .. }, Config::SwUcb { xi, .. }) => {
                let total: f64 = n.iter().sum::<f64>().max(1.0).max(std::f64::consts::E);
                let score: Vec<f64> = (0..g)
                    .map(|i| {
                        if n[i] > 0.0 {
                            s[i] / n[i] + (xi * total.ln() / n[i]).sqrt()
                        } else {
                            f64::INFINITY // untried gateways first
                        }
                    })
                    .collect();
                let gateway = argmax(&score, eligible);
                Decision {
                    gateway,
                    propensity: one_hot(gateway, g),
                }
            }
            _ => unreachable!("state built from a different config"),
        }
    }

    /// Records one matured outcome. Out-of-order outcomes (ts before the state's clock) count
    /// with the weight they would have had: discounted, or dropped if outside the window.
    pub fn feedback(&mut self, cfg: &Config, ts: f64, gateway: usize, success: bool) {
        let o = if success { 1.0 } else { 0.0 };
        match (&mut *self, cfg) {
            (
                State::SrWindow { closed, cur, score },
                Config::SrWindow {
                    bucket_size,
                    max_buckets,
                    ..
                },
            ) => {
                let c = &mut cur[gateway];
                *c = (c.0 + success as u32, c.1 + 1);
                if c.1 == *bucket_size {
                    let q = &mut closed[gateway];
                    q.push_back(*c);
                    if q.len() > *max_buckets {
                        q.pop_front();
                    }
                    *c = (0, 0);
                    let (k, n) = q.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
                    score[gateway] = k as f64 / n as f64;
                }
            }
            (State::DTs { t, .. }, Config::DTs { gamma, .. }) => {
                let w = if ts < *t { gamma.powf(*t - ts) } else { 1.0 };
                self.advance(cfg, ts);
                if let State::DTs { s, n, .. } = self {
                    s[gateway] += w * o;
                    n[gateway] += w;
                }
            }
            (State::SwUcb { .. }, Config::SwUcb { .. }) => {
                self.advance(cfg, ts);
                if let State::SwUcb { ring, s, n, sec } = self {
                    let k = ring.len() as i64;
                    let at = ts as i64;
                    if at <= *sec - k {
                        return; // already outside the window
                    }
                    let slot = &mut ring[at.rem_euclid(k) as usize][gateway];
                    *slot = (slot.0 + o, slot.1 + 1.0);
                    s[gateway] += o;
                    n[gateway] += 1.0;
                }
            }
            _ => unreachable!("state built from a different config"),
        }
    }

    /// (successes, attempts) per gateway as the policy currently weighs them.
    pub fn counts(&self) -> Vec<(f64, f64)> {
        match self {
            State::SrWindow { closed, cur, .. } => closed
                .iter()
                .zip(cur)
                .map(|(q, c)| {
                    q.iter()
                        .chain([c])
                        .fold((0.0, 0.0), |a, b| (a.0 + b.0 as f64, a.1 + b.1 as f64))
                })
                .collect(),
            State::DTs { s, n, .. } | State::SwUcb { s, n, .. } => {
                s.iter().copied().zip(n.iter().copied()).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [bool; 3] = [true, true, true];

    /// Share of the last quarter of `steps` decisions that went to gateway 0 (the best).
    fn best_share(cfg: &Config, p: [f64; 3], steps: usize) -> f64 {
        let mut st = cfg.new_state(3);
        let mut rng = Rng::new(3);
        let mut best = 0;
        for t in 0..steps {
            let ts = t as f64 * 0.01;
            let d = st.route(cfg, ts, &ALL, &mut rng);
            best += (t >= steps * 3 / 4 && d.gateway == 0) as usize;
            let ok = rng.uniform() < p[d.gateway];
            st.feedback(cfg, ts, d.gateway, ok);
        }
        best as f64 / (steps / 4) as f64
    }

    #[test]
    fn every_policy_settles_on_the_best_gateway() {
        let cfgs = [
            Config::SrWindow {
                bucket_size: 100,
                max_buckets: 10,
                hedging: 0.05,
            },
            Config::DTs {
                gamma: 0.99,
                draws: 128,
                tick_s: 0.0,
            },
            Config::SwUcb {
                window_s: 60.0,
                xi: 0.6,
            },
        ];
        for cfg in &cfgs {
            let share = best_share(cfg, [0.95, 0.7, 0.5], 20_000);
            assert!(
                share > 0.85,
                "{} chose the best gateway {share}",
                cfg.name()
            );
        }
    }

    #[test]
    fn propensities_sum_to_one_and_respect_eligibility() {
        let el = [false, true, true];
        for cfg in [
            Config::SrWindow {
                bucket_size: 10,
                max_buckets: 3,
                hedging: 0.1,
            },
            Config::DTs {
                gamma: 0.99,
                draws: 64,
                tick_s: 0.0,
            },
            Config::SwUcb {
                window_s: 5.0,
                xi: 0.6,
            },
        ] {
            let mut st = cfg.new_state(3);
            let mut rng = Rng::new(1);
            for t in 0..500 {
                let d = st.route(&cfg, t as f64, &el, &mut rng);
                assert!(el[d.gateway] && d.propensity[0] == 0.0);
                assert!((d.propensity.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                st.feedback(&cfg, t as f64, d.gateway, t % 3 != 0);
            }
        }
    }

    #[test]
    fn ts_propensity_is_the_share_of_draws() {
        let cfg = Config::DTs {
            gamma: 1.0,
            draws: 100,
            tick_s: 0.0,
        };
        let mut st = cfg.new_state(2);
        if let State::DTs { s, n, .. } = &mut st {
            *s = vec![50.0, 45.0];
            *n = vec![100.0, 100.0]; // close arms: both win some draws
        }
        let mut rng = Rng::new(4);
        let (mut freq, mut prop) = (0.0, 0.0);
        let k = 20_000;
        for _ in 0..k {
            let d = st.route(&cfg, 0.0, &[true, true], &mut rng);
            freq += (d.gateway == 0) as u8 as f64 / k as f64;
            prop += d.propensity[0] / k as f64;
        }
        assert!(
            prop > 0.6 && prop < 0.9 && (freq - prop).abs() < 0.01,
            "{freq} {prop}"
        );
    }

    #[test]
    fn ts_reuses_draws_within_a_tick() {
        let cfg = Config::DTs {
            gamma: 1.0,
            draws: 64,
            tick_s: 0.1,
        };
        let mut st = cfg.new_state(3);
        let mut rng = Rng::new(5);
        let tick = |st: &State| match st {
            State::DTs { cache: Some(c), .. } => c.tick,
            _ => -1,
        };
        let a = st.route(&cfg, 1.01, &ALL, &mut rng);
        let b = st.route(&cfg, 1.09, &ALL, &mut rng);
        assert_eq!((a.propensity, tick(&st)), (b.propensity, 10));
        st.route(&cfg, 1.11, &ALL, &mut rng);
        assert_eq!(tick(&st), 11); // new tick, new draws
        let d = st.route(&cfg, 1.12, &[false, true, true], &mut rng);
        assert_eq!(d.propensity[0], 0.0); // new eligibility, new draws
        assert_ne!(d.gateway, 0);
    }

    #[test]
    fn discounting_is_stable_over_a_simulated_day() {
        // 24 h of one outcome per 10 ms: sums stay finite and near their steady state 1/(1-g)
        let cfg = Config::DTs {
            gamma: 0.99,
            draws: 8,
            tick_s: 0.0,
        };
        let mut st = cfg.new_state(1);
        for t in 0..8_640_000u64 {
            st.feedback(&cfg, t as f64 * 0.01, 0, true);
        }
        if let State::DTs { s, n, .. } = &st {
            let steady = 100.0 / (1.0 - 0.99f64.powf(0.01)) / 100.0; // per-second rate 100
            assert!(
                n[0].is_finite() && (n[0] / steady - 1.0).abs() < 0.01,
                "{}",
                n[0]
            );
            assert!((s[0] - n[0]).abs() < 1e-6 * n[0]);
        }
    }

    #[test]
    fn sliding_window_forgets_and_ignores_stale_feedback() {
        let cfg = Config::SwUcb {
            window_s: 10.0,
            xi: 0.6,
        };
        let mut st = cfg.new_state(2);
        for t in 0..10 {
            st.feedback(&cfg, t as f64, 0, false);
        }
        st.feedback(&cfg, 30.0, 1, true); // 20 s later: gateway 0's failures have expired
        st.feedback(&cfg, 5.0, 0, false); // arrives late, already outside the window
        if let State::SwUcb { n, .. } = &st {
            assert_eq!(n, &vec![0.0, 1.0]);
        }
    }

    #[test]
    fn sr_window_scores_closed_buckets_only() {
        let cfg = Config::SrWindow {
            bucket_size: 4,
            max_buckets: 2,
            hedging: 0.0,
        };
        let mut st = cfg.new_state(2);
        for ok in [true, true, false, false, true, true, true] {
            st.feedback(&cfg, 0.0, 0, ok);
        }
        if let State::SrWindow { score, cur, .. } = &st {
            assert_eq!(score[0], 0.5); // one closed bucket: 2 of 4
            assert_eq!(cur[0], (3, 3)); // open bucket not scored yet
            assert_eq!(score[1], 1.0); // no history: default
        }
    }
}
