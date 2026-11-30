//! CPU sampler over the GPU logits: softcap -> top-k -> temperature -> top-p -> draw.

/// A temperature below this is greedy. Dividing a logit by a temperature of 1e-30 overflows to infinity, and the
/// softmax of infinities is NaN; at 1e-6 the distribution is already a single token to f32 precision.
pub const GREEDY_BELOW: f32 = 1e-6;

/// Logits and scaled logits are kept inside this, so differences and `exp` stay finite.
const FINITE: f32 = 1e30;

/// A top-k as a client or a flag gives it: 0 turns the cut off (every token stays a candidate), as in llama.cpp.
/// `serve-openai` (`Sampling::for_request`) and `run` / `chat` (`--top-k`) both read it through here, so one value
/// means one thing on both. `Sampler::new` itself takes the cut already resolved (it clamps 0 to 1).
pub fn top_k_from_flag(k: u64) -> usize {
    if k == 0 { usize::MAX } else { usize::try_from(k).unwrap_or(usize::MAX) }
}

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub softcap: f32,
    state: u64,
    cand: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, softcap: f32, seed: u64) -> Sampler {
        Sampler { temp, top_k: top_k.max(1), top_p, softcap, state: seed ^ 0x9E37_79B9_7F4A_7C15, cand: Vec::with_capacity(256) }
    }

    /// True for a temperature of 0, a negative one, NaN, or anything under `GREEDY_BELOW`.
    pub fn greedy(&self) -> bool { !(self.temp >= GREEDY_BELOW) }

    fn next_f32(&mut self) -> f32 {
        // splitmix64
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Draw a token from `logits`. NaN logits are never candidates and infinite ones are clamped to a huge finite
    /// value, so a broken row of logits cannot panic (the release profile aborts on panic) or produce NaN weights; with
    /// no usable logit at all the answer is token 0. A `top_k` of `usize::MAX` (what the server passes for `top_k: 0`,
    /// "off") makes every token a candidate.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        // top-k on raw logits (softcap is monotonic, so the order is the same)
        let k = self.top_k.min(logits.len());
        self.cand.clear();
        if k >= logits.len() {
            // every token is a candidate: no selection loop
            self.cand.extend(logits.iter().enumerate().filter(|(_, x)| !x.is_nan()).map(|(i, &x)| (x.clamp(f32::MIN, f32::MAX), i as u32)));
        } else {
            let mut floor = f32::NEG_INFINITY;
            for (i, &x) in logits.iter().enumerate() {
                if x.is_nan() { continue; }
                let x = x.clamp(f32::MIN, f32::MAX);
                if x <= floor && self.cand.len() == k { continue; }
                if self.cand.len() < k {
                    self.cand.push((x, i as u32));
                    if self.cand.len() == k { floor = self.cand.iter().map(|c| c.0).fold(f32::INFINITY, f32::min); }
                } else {
                    let j = self.cand.iter().position(|c| c.0 == floor).unwrap();
                    self.cand[j] = (x, i as u32);
                    floor = self.cand.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
                }
            }
        }
        if self.cand.is_empty() { return 0; }
        self.cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        let c = self.softcap;
        let t = self.temp.max(GREEDY_BELOW);
        let scaled: Vec<f32> = self.cand.iter().map(|&(x, _)| ((if c > 0.0 { c * (x / c).tanh() } else { x }) / t).clamp(-FINITE, FINITE)).collect();
        let m = scaled[0];
        let mut p: Vec<f32> = scaled.iter().map(|&x| (x - m).exp()).collect();
        let sum: f32 = p.iter().sum();
        for v in p.iter_mut() { *v /= sum; }
        // top-p cut
        let mut cum = 0.0;
        let mut n = p.len();
        for (i, &v) in p.iter().enumerate() { cum += v; if cum >= self.top_p { n = i + 1; break; } }
        let total: f32 = p[..n].iter().sum();
        let mut r = self.next_f32() * total;
        for i in 0..n { r -= p[i]; if r <= 0.0 { return self.cand[i].1; } }
        self.cand[n - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draws(s: &mut Sampler, logits: &[f32], n: usize) -> Vec<u32> {
        (0..n).map(|_| s.sample(logits)).collect()
    }

    #[test]
    fn nan_logits_never_panic_and_are_never_chosen() {
        let mut s = Sampler::new(1.0, 64, 1.0, 0.0, 1);
        let logits = [1.0, f32::NAN, 3.0, f32::NAN, 2.0];
        for t in draws(&mut s, &logits, 200) {
            assert!(t == 0 || t == 2 || t == 4, "chose the NaN token {t}");
        }
        // the same with top-k off, and with a small k that must skip the NaNs while it selects
        let mut s = Sampler::new(1.0, usize::MAX, 1.0, 0.0, 1);
        assert!(draws(&mut s, &logits, 200).iter().all(|&t| t == 0 || t == 2 || t == 4));
        let mut s = Sampler::new(1.0, 2, 1.0, 0.0, 1);
        assert!(draws(&mut s, &logits, 200).iter().all(|&t| t == 2 || t == 4), "the top 2 of the non-NaN logits are 3.0 and 2.0");
    }

    #[test]
    fn all_nan_logits_return_token_zero_instead_of_aborting() {
        for k in [64usize, usize::MAX] {
            let mut s = Sampler::new(1.0, k, 0.95, 30.0, 9);
            assert_eq!(s.sample(&[f32::NAN; 8]), 0);
        }
    }

    #[test]
    fn infinite_logits_stay_finite() {
        let mut s = Sampler::new(1.0, 64, 0.95, 0.0, 3);
        for t in draws(&mut s, &[f32::INFINITY, 1.0, f32::NEG_INFINITY, 0.5], 100) {
            assert!(t < 4);
        }
        assert_eq!(s.sample(&[f32::INFINITY, 1.0, 0.0]), 0, "+inf is the most likely token, not a NaN");
    }

    #[test]
    fn a_huge_logit_over_a_tiny_temperature_does_not_overflow_into_nan_weights() {
        // f32::MAX / 1e-6 is infinity: without the clamp the softmax is NaN and the draw falls through to the last
        // candidate, which is the wrong token
        let mut s = Sampler::new(1e-6, 64, 0.95, 0.0, 1);
        assert_eq!(draws(&mut s, &[f32::MAX, 1.0, 0.5], 20), vec![0; 20]);
        let mut s = Sampler::new(1e-6, usize::MAX, 0.95, 0.0, 1);
        assert_eq!(draws(&mut s, &[1.0, f32::MAX, 0.5], 20), vec![1; 20]);
    }

    #[test]
    fn a_temperature_below_one_in_a_million_is_greedy() {
        for t in [0.0f32, -1.0, 1e-30, 1e-7, f32::MIN_POSITIVE / 2.0, f32::NAN] {
            assert!(Sampler::new(t, 64, 0.95, 0.0, 1).greedy(), "{t}");
        }
        assert!(!Sampler::new(1e-6, 64, 0.95, 0.0, 1).greedy());
        assert!(!Sampler::new(1.0, 64, 0.95, 0.0, 1).greedy());
        // and a sampler that is asked to draw at such a temperature still gives the argmax, with no NaN weights
        let mut s = Sampler::new(1e-30, 64, 0.95, 0.0, 1);
        assert_eq!(draws(&mut s, &[0.0, 5.0, 4.9], 50), vec![1; 50]);
    }

    #[test]
    fn top_k_one_is_the_argmax_and_a_huge_k_reaches_every_token() {
        let logits = [0.0f32, 0.0, 0.0, 0.0, 0.0];
        let mut one = Sampler::new(1.0, 1, 1.0, 0.0, 5);
        assert_eq!(draws(&mut one, &[1.0, 3.0, 2.0], 50), vec![1; 50]);
        let mut all = Sampler::new(1.0, usize::MAX, 1.0, 0.0, 5);
        let seen: std::collections::BTreeSet<u32> = draws(&mut all, &logits, 400).into_iter().collect();
        assert_eq!(seen.len(), 5, "equal logits, no top-k: every token comes up, not only the first: {seen:?}");
    }

    #[test]
    fn a_top_k_flag_of_zero_is_off_and_anything_else_is_the_cut() {
        assert_eq!(top_k_from_flag(0), usize::MAX);
        assert_eq!(top_k_from_flag(1), 1);
        assert_eq!(top_k_from_flag(64), 64);
        assert_eq!(top_k_from_flag(u64::MAX), usize::MAX);
        // through a sampler: 0 reaches every token, 1 is the argmax
        let logits = [0.0f32; 5];
        let mut off = Sampler::new(1.0, top_k_from_flag(0), 1.0, 0.0, 5);
        let seen: std::collections::BTreeSet<u32> = draws(&mut off, &logits, 400).into_iter().collect();
        assert_eq!(seen.len(), 5, "{seen:?}");
        let mut one = Sampler::new(1.0, top_k_from_flag(1), 1.0, 0.0, 5);
        assert_eq!(draws(&mut one, &[1.0, 3.0, 2.0], 50), vec![1; 50]);
    }

    #[test]
    fn a_full_vocabulary_without_top_k_is_fast() {
        // 200k logits: the selection loop is quadratic in k, so "off" must not go through it
        let logits: Vec<f32> = (0..200_000).map(|i| ((i * 7919) % 1000) as f32 / 100.0).collect();
        let mut s = Sampler::new(1.0, usize::MAX, 0.95, 30.0, 2);
        let t0 = std::time::Instant::now();
        for _ in 0..5 {
            let t = s.sample(&logits);
            assert!((t as usize) < logits.len());
        }
        assert!(t0.elapsed() < std::time::Duration::from_secs(2), "{:?}", t0.elapsed());
    }
}
