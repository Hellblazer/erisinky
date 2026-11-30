//! CPU sampler over the GPU logits: softcap -> top-k -> temperature -> top-p -> draw.
//!
//! A NaN logit only comes from a GPU fault, and a draw that skips it is a wrong answer that looks like a right one. These
//! paths abort on any NaN in the row they read (`abort_on_nan`, `Sampler::sample_or_abort`): CPU-sampled decode in `Session`
//! and in the batch modes' first token, and greedy single-stream decode in `Session` (the logits row of each step and of the
//! prefill's last position). Not checked: the batch modes' GPU argmax and GPU sampler, multistream, the persona servers
//! and the 256K pool, which never read a logits row on the CPU.

/// A temperature below this is greedy. Dividing a logit by a temperature of 1e-30 overflows to infinity, and the
/// softmax of infinities is NaN; at 1e-6 the distribution is already a single token to f32 precision.
pub const GREEDY_BELOW: f32 = 1e-6;

/// Logits and scaled logits are kept inside this, so differences and `exp` stay finite.
const FINITE: f32 = 1e30;

/// A top-k as a client or a flag gives it, held to `cap` (the most candidates the consumer keeps; `usize::MAX` for one
/// with no limit): 0 turns the cut off, as in llama.cpp, which is every candidate the consumer keeps, so `cap`; anything
/// else is held to `1..=cap`. Every reader of a top-k flag or request field (`serve-openai`, `run` / `chat`, the batch
/// modes, multistream, the persona and web-UI servers) goes through here, so one value means one thing on all of them.
/// `Sampler::new` itself takes the cut already resolved (it clamps 0 to 1).
pub fn top_k_capped(flag: u64, cap: usize) -> usize {
    let k = if flag == 0 { usize::MAX } else { usize::try_from(flag).unwrap_or(usize::MAX) };
    k.clamp(1, cap.max(1))
}

/// Below this many candidates `sort_desc` uses the comparison sort: the counting passes cost more than they save.
const RADIX_MIN: usize = 4096;

/// Sort `v` by value, largest first, exactly as `v.sort_by(|a, b| b.0.total_cmp(&a.0))` does (the sort is stable, so
/// equal values keep their order in `v`), but in three counting passes over an order-preserving integer key instead
/// of `n log n` comparisons. With the top-k cut off every token of a 200k vocabulary is a candidate, and the
/// comparison sort alone took about a fifth of a decode step. `v` must hold no NaN. `scratch` is only a
/// buffer of the same length.
fn sort_desc(v: &mut Vec<(f32, u32)>, scratch: &mut Vec<(f32, u32)>) {
    if v.len() < RADIX_MIN {
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        return;
    }
    // `total_cmp` order as an unsigned key (flip all bits of a negative, the sign bit of a positive), reversed for
    // largest-first. A stable LSD radix sort on it keeps the original order of equal keys.
    let key = |x: f32| {
        let b = x.to_bits();
        !(b ^ (((b as i32) >> 31) as u32 | 0x8000_0000))
    };
    scratch.clear();
    scratch.resize(v.len(), (0.0, 0));
    for (shift, bits) in [(0u32, 11u32), (11, 11), (22, 10)] {
        let mask = (1usize << bits) - 1;
        let mut start = [0usize; 1 << 11];
        for &(x, _) in v.iter() {
            start[(key(x) >> shift) as usize & mask] += 1;
        }
        let mut sum = 0;
        for s in start.iter_mut().take(mask + 1) {
            let n = *s;
            *s = sum;
            sum += n;
        }
        for &e in v.iter() {
            let d = (key(e.0) >> shift) as usize & mask;
            scratch[start[d]] = e;
            start[d] += 1;
        }
        std::mem::swap(v, scratch);
    }
}

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub softcap: f32,
    state: u64,
    cand: Vec<(f32, u32)>,
    scratch: Vec<(f32, u32)>,
    /// Scaled logits, then weights, one per candidate; kept between draws so a top-k-off draw over the whole vocabulary
    /// allocates nothing.
    weights: Vec<f32>,
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, softcap: f32, seed: u64) -> Sampler {
        Sampler { temp, top_k: top_k.max(1), top_p, softcap, state: seed ^ 0x9E37_79B9_7F4A_7C15, cand: Vec::with_capacity(256), scratch: Vec::new(), weights: Vec::new() }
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

    /// `sample`, but any NaN logit in the row is a GPU fault: report it and abort (`metal::fatal`), the way a failed command
    /// buffer does.
    pub fn sample_or_abort(&mut self, logits: &[f32]) -> u32 {
        let (token, nan) = self.sample_counting(logits);
        if nan > 0 { nan_fault(nan, logits.len()); }
        token.unwrap_or_else(|| crate::metal::fatal("sampler: no logits to draw from"))
    }

    /// Draw a token from `logits`. NaN logits are never candidates and infinite ones are clamped to a huge finite
    /// value, so a broken row of logits cannot panic (the release profile aborts on panic) or produce NaN weights. With
    /// no usable logit at all (every one NaN, which only a GPU fault produces) the answer is `None`. A `top_k` of
    /// `usize::MAX` (what the server passes for `top_k: 0`, "off") makes every token a candidate.
    pub fn sample(&mut self, logits: &[f32]) -> Option<u32> { self.sample_counting(logits).0 }

    /// `sample`, and how many logits of the row were NaN.
    fn sample_counting(&mut self, logits: &[f32]) -> (Option<u32>, usize) {
        let mut nan = 0usize;
        // top-k on raw logits (softcap is monotonic, so the order is the same)
        let k = self.top_k.min(logits.len());
        self.cand.clear();
        if k >= logits.len() {
            // every token is a candidate: no selection loop
            self.cand.extend(logits.iter().enumerate().filter(|(_, x)| !x.is_nan()).map(|(i, &x)| (x.clamp(f32::MIN, f32::MAX), i as u32)));
            nan = logits.len() - self.cand.len();
        } else {
            let mut floor = f32::NEG_INFINITY;
            for (i, &x) in logits.iter().enumerate() {
                if x.is_nan() { nan += 1; continue; }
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
        if self.cand.is_empty() { return (None, nan); }
        sort_desc(&mut self.cand, &mut self.scratch);
        let c = self.softcap;
        let t = self.temp.max(GREEDY_BELOW);
        let mut p = std::mem::take(&mut self.weights);
        p.clear();
        p.extend(self.cand.iter().map(|&(x, _)| ((if c > 0.0 { c * (x / c).tanh() } else { x }) / t).clamp(-FINITE, FINITE)));
        let m = p[0];
        for v in p.iter_mut() { *v = (*v - m).exp(); }
        let sum: f32 = p.iter().sum();
        for v in p.iter_mut() { *v /= sum; }
        // top-p cut
        let mut cum = 0.0;
        let mut n = p.len();
        for (i, &v) in p.iter().enumerate() { cum += v; if cum >= self.top_p { n = i + 1; break; } }
        let total: f32 = p[..n].iter().sum();
        let mut r = self.next_f32() * total;
        let mut pick = self.cand[n - 1].1;
        for i in 0..n { r -= p[i]; if r <= 0.0 { pick = self.cand[i].1; break; } }
        self.weights = p;
        (Some(pick), nan)
    }
}

fn nan_fault(nan: usize, len: usize) -> ! {
    crate::metal::fatal(&format!("sampler: {nan} of {len} logits are NaN (a GPU fault); refusing to guess a token"))
}

/// Abort (`metal::fatal`) if any logit of the row is NaN. For the paths that read a row without sampling it on the CPU.
pub fn abort_on_nan(logits: &[f32]) {
    let nan = logits.iter().filter(|x| x.is_nan()).count();
    if nan > 0 { nan_fault(nan, logits.len()); }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draws(s: &mut Sampler, logits: &[f32], n: usize) -> Vec<u32> {
        (0..n).map(|_| s.sample(logits).unwrap()).collect()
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
    fn all_nan_logits_are_no_token_not_token_zero() {
        for k in [64usize, usize::MAX] {
            let mut s = Sampler::new(1.0, k, 0.95, 30.0, 9);
            assert_eq!(s.sample(&[f32::NAN; 8]), None);
            // a row that follows a broken one is unaffected
            assert!(s.sample(&[1.0, 2.0]).is_some());
        }
    }

    #[test]
    fn sample_or_abort_aborts_on_an_all_nan_row_and_draws_from_a_clean_one() {
        crate::metal::induce::assert_aborts("sampler::tests::sample_or_abort_aborts_on_an_all_nan_row_and_draws_from_a_clean_one", || {
            let mut s = Sampler::new(1.0, 64, 0.95, 0.0, 1);
            assert!(s.sample_or_abort(&[1.0, 5.0, 2.0]) < 3, "a clean row is drawn from");
            s.sample_or_abort(&[f32::NAN; 4]);
        }, "4 of 4 logits are NaN");
    }

    /// One NaN among usable logits, with the cut off and with a small cut (the two selection paths).
    #[test]
    fn sample_or_abort_aborts_on_a_single_nan_with_top_k_off() {
        crate::metal::induce::assert_aborts("sampler::tests::sample_or_abort_aborts_on_a_single_nan_with_top_k_off", || {
            Sampler::new(1.0, usize::MAX, 1.0, 0.0, 1).sample_or_abort(&[1.0, f32::NAN, 3.0, 2.0]);
        }, "1 of 4 logits are NaN");
    }

    #[test]
    fn sample_or_abort_aborts_on_a_single_nan_under_a_small_top_k() {
        crate::metal::induce::assert_aborts("sampler::tests::sample_or_abort_aborts_on_a_single_nan_under_a_small_top_k", || {
            Sampler::new(1.0, 2, 1.0, 0.0, 1).sample_or_abort(&[1.0, f32::NAN, 3.0, 2.0]);
        }, "1 of 4 logits are NaN");
    }

    #[test]
    fn abort_on_nan_aborts_on_one_nan_and_passes_a_clean_row() {
        crate::metal::induce::assert_aborts("sampler::tests::abort_on_nan_aborts_on_one_nan_and_passes_a_clean_row", || {
            abort_on_nan(&[0.0, f32::INFINITY, f32::NEG_INFINITY]);
            abort_on_nan(&[0.0, f32::NAN]);
        }, "1 of 2 logits are NaN");
    }

    #[test]
    fn infinite_logits_stay_finite() {
        let mut s = Sampler::new(1.0, 64, 0.95, 0.0, 3);
        for t in draws(&mut s, &[f32::INFINITY, 1.0, f32::NEG_INFINITY, 0.5], 100) {
            assert!(t < 4);
        }
        assert_eq!(s.sample(&[f32::INFINITY, 1.0, 0.0]), Some(0), "+inf is the most likely token, not a NaN");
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
    fn a_top_k_flag_of_zero_is_off_and_anything_else_is_the_cut_held_to_the_cap() {
        for (cap, want) in [(usize::MAX, [usize::MAX, 1, 64, usize::MAX]), (64, [64, 1, 64, 64]), (128, [128, 1, 64, 128]), (512, [512, 1, 64, 512])] {
            let got = [0u64, 1, 64, u64::MAX].map(|flag| top_k_capped(flag, cap));
            assert_eq!(got, want, "cap {cap}");
        }
        assert_eq!(top_k_capped(40, 128), 40);
        assert_eq!(top_k_capped(5000, 128), 128);
        assert_eq!(top_k_capped(7, 0), 1, "a cap of 0 still keeps one candidate");
        // through a sampler: 0 reaches every token, 1 is the argmax
        let logits = [0.0f32; 5];
        let mut off = Sampler::new(1.0, top_k_capped(0, usize::MAX), 1.0, 0.0, 5);
        let seen: std::collections::BTreeSet<u32> = draws(&mut off, &logits, 400).into_iter().collect();
        assert_eq!(seen.len(), 5, "{seen:?}");
        let mut one = Sampler::new(1.0, top_k_capped(1, usize::MAX), 1.0, 0.0, 5);
        assert_eq!(draws(&mut one, &[1.0, 3.0, 2.0], 50), vec![1; 50]);
    }

    #[test]
    fn the_counting_sort_is_the_stable_comparison_sort() {
        // random values with many duplicates, both zeros, extremes and infinities, at sizes either side of RADIX_MIN
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for n in [0usize, 1, 5, RADIX_MIN - 1, RADIX_MIN, 20_000, 200_000] {
            let mut v: Vec<(f32, u32)> = (0..n as u32)
                .map(|i| {
                    let r = next();
                    let x = match r % 11 {
                        0 => 0.0,
                        1 => -0.0,
                        2 => f32::MAX,
                        3 => f32::MIN,
                        4 => f32::INFINITY,
                        5 => f32::NEG_INFINITY,
                        6 => ((r >> 8) % 7) as f32 - 3.0, // heavy duplicates
                        _ => ((r >> 16) as i32 as f32) / 1000.0,
                    };
                    (x, i)
                })
                .collect();
            let mut want = v.clone();
            want.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut scratch = Vec::new();
            sort_desc(&mut v, &mut scratch);
            assert_eq!(v.len(), want.len());
            assert!(v.iter().zip(&want).all(|(a, b)| a.0.to_bits() == b.0.to_bits() && a.1 == b.1), "n={n}: differs from sort_by");
        }
    }

    #[test]
    fn a_top_k_off_draw_is_the_draw_of_the_comparison_sort() {
        // the whole sampler over a 50k vocabulary agrees with a reference that sorts with sort_by
        let logits: Vec<f32> = (0..50_000u32).map(|i| (((i.wrapping_mul(2_654_435_761)) >> 8) % 4000) as f32 / 100.0 - 20.0).collect();
        for (top_p, softcap) in [(0.95f32, 0.0f32), (1.0, 30.0), (0.3, 0.0)] {
            let mut a = Sampler::new(0.9, usize::MAX, top_p, softcap, 7);
            let mut b = Sampler::new(0.9, usize::MAX, top_p, softcap, 7);
            b.cand = Vec::new();
            for _ in 0..40 {
                assert_eq!(a.sample(&logits), Some(reference_sample(&mut b, &logits)), "top_p {top_p}");
            }
        }
    }

    /// The sampler as it was before `sort_desc`: the same steps with `sort_by`.
    fn reference_sample(s: &mut Sampler, logits: &[f32]) -> u32 {
        let mut cand: Vec<(f32, u32)> = logits.iter().enumerate().filter(|(_, x)| !x.is_nan()).map(|(i, &x)| (x.clamp(f32::MIN, f32::MAX), i as u32)).collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        let c = s.softcap;
        let t = s.temp.max(GREEDY_BELOW);
        let scaled: Vec<f32> = cand.iter().map(|&(x, _)| ((if c > 0.0 { c * (x / c).tanh() } else { x }) / t).clamp(-FINITE, FINITE)).collect();
        let m = scaled[0];
        let mut p: Vec<f32> = scaled.iter().map(|&x| (x - m).exp()).collect();
        let sum: f32 = p.iter().sum();
        for v in p.iter_mut() { *v /= sum; }
        let mut cum = 0.0;
        let mut n = p.len();
        for (i, &v) in p.iter().enumerate() { cum += v; if cum >= s.top_p { n = i + 1; break; } }
        let total: f32 = p[..n].iter().sum();
        let mut r = s.next_f32() * total;
        for i in 0..n { r -= p[i]; if r <= 0.0 { return cand[i].1; } }
        cand[n - 1].1
    }

    #[test]
    fn a_full_vocabulary_without_top_k_is_fast() {
        // 200k logits: the selection loop is quadratic in k, so "off" must not go through it
        let logits: Vec<f32> = (0..200_000).map(|i| ((i * 7919) % 1000) as f32 / 100.0).collect();
        let mut s = Sampler::new(1.0, usize::MAX, 0.95, 30.0, 2);
        let t0 = std::time::Instant::now();
        for _ in 0..5 {
            let t = s.sample(&logits).unwrap();
            assert!((t as usize) < logits.len());
        }
        assert!(t0.elapsed() < std::time::Duration::from_secs(2), "{:?}", t0.elapsed());
    }
}
