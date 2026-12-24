//! xoshiro256++ (Blackman and Vigna) with the samplers the policies need. Own code, so the
//! core has no dependencies and every draw is reproducible from a seed.

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Rng {
    s: [u64; 4],
    spare: Option<f64>, // Box-Muller makes normals in pairs
}

impl Rng {
    /// Seeds the state through SplitMix64, as the xoshiro authors recommend.
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
            spare: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let out = (s[0].wrapping_add(s[3])).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform integer in [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize % n.max(1)
    }

    /// Standard normal by Box-Muller; the pair's second value is kept for the next call.
    pub fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let u = 1.0 - self.uniform(); // (0, 1]
        let r = (-2.0 * u.ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * self.uniform()).sin_cos();
        self.spare = Some(r * sin);
        r * cos
    }

    /// Gamma(shape, 1) by Marsaglia and Tsang (2000), boosted for shape < 1.
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = 1.0 - self.uniform();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = 1.0 - self.uniform();
            if u < 1.0 - 0.0331 * x.powi(4) || u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                // the first test is the paper's squeeze: it skips both logs most of the time
                return d * v;
            }
        }
    }

    pub fn beta(&mut self, a: f64, b: f64) -> f64 {
        let x = self.gamma(a);
        x / (x + self.gamma(b))
    }
}

#[cfg(test)]
mod tests {
    use super::Rng;

    fn moments(f: impl FnMut() -> f64, n: usize) -> (f64, f64) {
        let v: Vec<f64> = std::iter::repeat_with(f).take(n).collect();
        let m = v.iter().sum::<f64>() / n as f64;
        (m, v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n as f64)
    }

    #[test]
    fn samplers_match_their_moments() {
        let mut r = Rng::new(7);
        let n = 200_000;
        let (m, v) = moments(|| r.uniform(), n);
        assert!((m - 0.5).abs() < 0.005 && (v - 1.0 / 12.0).abs() < 0.002);
        let (m, v) = moments(|| r.normal(), n);
        assert!(m.abs() < 0.01 && (v - 1.0).abs() < 0.02);
        for shape in [0.5, 1.0, 3.0, 50.0] {
            let (m, v) = moments(|| r.gamma(shape), n);
            assert!((m / shape - 1.0).abs() < 0.02, "gamma({shape}) mean {m}");
            assert!((v / shape - 1.0).abs() < 0.05, "gamma({shape}) var {v}");
        }
        let (a, b) = (2.0, 5.0);
        let (m, v) = moments(|| r.beta(a, b), n);
        assert!((m - a / (a + b)).abs() < 0.003);
        assert!((v - a * b / ((a + b).powi(2) * (a + b + 1.0))).abs() < 0.001);
    }

    #[test]
    fn same_seed_same_stream() {
        let (mut a, mut b) = (Rng::new(1), Rng::new(1));
        assert!((0..100).all(|_| a.next_u64() == b.next_u64()));
    }
}
