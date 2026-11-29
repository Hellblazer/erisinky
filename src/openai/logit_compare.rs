// SPDX-License-Identifier: GPL-3.0-or-later
//! Position-by-position comparison of two runs' logits (RDR-017 gate G1c, bead gj36.2.15): argmax agreement and
//! KL(reference || other), with the same formula `inkling check --ref` uses (`main.rs` `check`): the engine's raw
//! logits go through the softcap, then a log-sum-exp. The sums are done in f64 so the number is the divergence of the
//! two runs and not rounding in the sum.
//!
//! The reference is path B (cold prefill from position 0), the other is path A (incremental prefill through the
//! prefix cache). Identical inputs give agreement n/n and KL exactly 0.

use super::engine_api::argmax;

/// G1c (RDR-017 §P1): at most one disagreeing position in 64, worst KL at most 0.01.
pub const G1C_MAX_DISAGREE: usize = 1;
pub const G1C_MAX_WORST_KL: f64 = 0.01;
/// A KL is a sum of f64 terms that is zero or positive in exact arithmetic; the sum of two nearly equal distributions
/// can come out a few ulps below zero. Anything lower than this is not rounding.
pub const KL_ROUNDING: f64 = 1e-9;

/// `c * tanh(x / c)`; `c <= 0` is the identity (the engine's own rule).
pub fn softcap(x: f32, c: f32) -> f32 {
    if c > 0.0 {
        c * (x / c).tanh()
    } else {
        x
    }
}

fn capped(v: &[f32], cap: f32) -> Vec<f32> {
    v.iter().map(|&x| softcap(x, cap)).collect()
}

/// Index of the largest capped logit; the lowest index on a tie.
pub fn argmax_capped(v: &[f32], cap: f32) -> u32 {
    argmax(&capped(v, cap))
}

fn log_sum_exp(v: &[f32]) -> f64 {
    let m = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
    m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
}

/// KL(softmax(reference) || softmax(other)) over the capped logits, in nats.
pub fn kl(reference: &[f32], other: &[f32], cap: f32) -> f64 {
    assert_eq!(reference.len(), other.len(), "logit vectors of different length");
    let (r, o) = (capped(reference, cap), capped(other, cap));
    let (lr, lo) = (log_sum_exp(&r), log_sum_exp(&o));
    r.iter()
        .zip(&o)
        .map(|(&b, &a)| {
            let lp = b as f64 - lr;
            lp.exp() * (lp - (a as f64 - lo))
        })
        .sum()
}

/// One position: the two argmaxes and the KL.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PosCmp {
    pub ref_argmax: u32,
    pub other_argmax: u32,
    pub kl: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    pub per_pos: Vec<PosCmp>,
}

/// Compare `reference[i]` with `other[i]` for every position. The two must have the same number of positions.
pub fn compare(reference: &[Vec<f32>], other: &[Vec<f32>], cap: f32) -> Comparison {
    assert_eq!(reference.len(), other.len(), "runs of different length");
    let per_pos = reference
        .iter()
        .zip(other)
        .map(|(r, o)| PosCmp { ref_argmax: argmax_capped(r, cap), other_argmax: argmax_capped(o, cap), kl: kl(r, o, cap) })
        .collect();
    Comparison { per_pos }
}

impl Comparison {
    pub fn n(&self) -> usize {
        self.per_pos.len()
    }

    /// Positions where the two argmaxes are the same token.
    pub fn agree(&self) -> usize {
        self.per_pos.iter().filter(|p| p.ref_argmax == p.other_argmax).count()
    }

    pub fn kl_mean(&self) -> f64 {
        if self.per_pos.is_empty() {
            0.0
        } else {
            self.per_pos.iter().map(|p| p.kl).sum::<f64>() / self.per_pos.len() as f64
        }
    }

    /// The largest KL and the position it is at (the first one on a tie).
    pub fn kl_worst(&self) -> (f64, usize) {
        let mut best = (0.0f64, 0usize);
        for (i, p) in self.per_pos.iter().enumerate() {
            if p.kl > best.0 {
                best = (p.kl, i);
            }
        }
        best
    }

    /// Exactly the same everywhere: every argmax equal and every KL 0.
    pub fn identical(&self) -> bool {
        self.agree() == self.n() && self.per_pos.iter().all(|p| p.kl == 0.0)
    }

    /// Exactly `n` positions, and identical at every one of them: the test a harness applies to two runs that must be
    /// the same (a cold prefill done twice). A comparison of the wrong length or of nothing is not identical.
    pub fn identical_over(&self, n: usize) -> bool {
        n > 0 && self.n() == n && self.identical()
    }

    /// G1c's criterion: at most `G1C_MAX_DISAGREE` positions disagree and the worst KL is at most `G1C_MAX_WORST_KL`.
    /// It cannot pass on nothing: it needs at least one position, and every KL finite and not below zero (beyond
    /// rounding, `KL_ROUNDING`). A NaN logit makes a NaN KL, which `kl_worst` skips (`NaN > x` is false) and an
    /// argmax compare cannot see, so the check looks at every position's KL itself.
    pub fn meets_g1c(&self) -> bool {
        self.n() > 0
            && self.per_pos.iter().all(|p| p.kl.is_finite() && p.kl >= -KL_ROUNDING)
            && self.n() - self.agree() <= G1C_MAX_DISAGREE
            && self.kl_worst().0 <= G1C_MAX_WORST_KL
    }

    /// `argmax 64/64`, `KL mean ...`, `KL worst ... (at pos N)`: one line each.
    pub fn report(&self) -> String {
        let (w, at) = self.kl_worst();
        format!("argmax {}/{}\nKL mean {:.3e}\nKL worst {:.3e} (at pos {at})", self.agree(), self.n(), self.kl_mean(), w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(rows: &[&[f32]]) -> Vec<Vec<f32>> {
        rows.iter().map(|r| r.to_vec()).collect()
    }

    #[test]
    fn identical_logits_are_n_of_n_and_exactly_zero() {
        let r = run(&[&[1.0, 2.0, 3.0], &[-4.0, 0.5, 0.25], &[9.0, 9.0, 1.0]]);
        let c = compare(&r, &r.clone(), 30.0);
        assert_eq!((c.agree(), c.n()), (3, 3));
        assert_eq!(c.kl_mean(), 0.0);
        assert_eq!(c.kl_worst(), (0.0, 0));
        assert!(c.identical() && c.meets_g1c());
    }

    #[test]
    fn kl_matches_a_hand_computed_value_and_is_not_symmetric() {
        // p = (0.5, 0.5), q = (0.25, 0.75): KL(p||q) = 0.5 ln 2 + 0.5 ln(2/3)
        let (p, q) = ([0.0f32, 0.0], [0.0f32, 3f32.ln()]);
        let want = 0.5 * 2f64.ln() + 0.5 * (2.0f64 / 3.0).ln();
        assert!((kl(&p, &q, 0.0) - want).abs() < 1e-6, "{} vs {want}", kl(&p, &q, 0.0));
        assert!((kl(&q, &p, 0.0) - kl(&p, &q, 0.0)).abs() > 1e-3, "KL(B||A) is not KL(A||B)");
    }

    #[test]
    fn a_constant_shift_of_the_logits_changes_nothing() {
        let a = [0.5f32, -1.0, 2.0, 0.0];
        let b: Vec<f32> = a.iter().map(|x| x + 7.0).collect();
        assert!(kl(&a, &b, 0.0).abs() < 1e-12);
    }

    #[test]
    fn a_disagreeing_argmax_and_a_kl_are_both_seen() {
        let r = run(&[&[5.0, 0.0, 0.0], &[0.0, 5.0, 0.0]]);
        let o = run(&[&[5.0, 0.0, 0.0], &[0.0, 0.0, 5.0]]);
        let c = compare(&r, &o, 0.0);
        assert_eq!(c.agree(), 1);
        assert_eq!(c.kl_worst().1, 1);
        assert!(c.kl_worst().0 > 1.0);
        assert!(!c.identical());
        assert!(c.report().starts_with("argmax 1/2\n"), "{}", c.report());
    }

    #[test]
    fn g1c_allows_one_disagreement_and_a_small_kl_but_not_two_or_a_large_kl() {
        // `n_bad` rows flip the argmax; the others differ in the top logit by `eps`
        let mk = |n_bad: usize, eps: f32| {
            let r: Vec<Vec<f32>> = (0..64).map(|_| vec![4.0, 0.0, 0.0]).collect();
            let o: Vec<Vec<f32>> = (0..64).map(|i| if i < n_bad { vec![0.0, 4.0, 0.0] } else { vec![4.0 - eps, 0.0, 0.0] }).collect();
            compare(&r, &o, 0.0)
        };
        assert_eq!(mk(0, 0.001).agree(), 64);
        assert!(mk(0, 0.001).meets_g1c());
        assert!(!mk(0, 1.0).meets_g1c(), "worst KL over 0.01");
        assert_eq!(mk(2, 0.0).agree(), 62);
        assert!(!mk(2, 0.0).meets_g1c());
    }

    #[test]
    fn g1c_is_not_met_by_nothing_or_by_nan() {
        // no positions: 0 disagreements and a worst KL of 0, which is not evidence of anything
        let none = compare(&[], &[], 0.0);
        assert_eq!(none.n(), 0);
        assert!(!none.meets_g1c(), "an empty comparison passed");
        // a NaN in the other run: its KL is NaN, `kl_worst` skips it and the argmax may still agree
        let r: Vec<Vec<f32>> = (0..64).map(|_| vec![4.0, 0.0, 0.0]).collect();
        let mut o = r.clone();
        o[10][1] = f32::NAN;
        let c = compare(&r, &o, 0.0);
        assert!(c.per_pos[10].kl.is_nan());
        assert_eq!(c.agree(), 64, "the argmax alone does not see the NaN");
        assert!(c.kl_worst().0 <= G1C_MAX_WORST_KL, "nor does the worst-KL scan");
        assert!(!c.meets_g1c(), "NaN logits passed G1c");
        // a NaN in the reference too, and an infinity
        let mut r2 = r.clone();
        r2[3][0] = f32::NAN;
        assert!(!compare(&r2, &r, 0.0).meets_g1c());
        let mut inf = r.clone();
        inf[5][2] = f32::INFINITY;
        assert!(!compare(&r, &inf, 0.0).meets_g1c());
        // control: the same shapes without the NaN pass
        assert!(compare(&r, &r.clone(), 0.0).meets_g1c());
    }

    #[test]
    fn identical_over_needs_the_right_length_and_exact_equality() {
        let r: Vec<Vec<f32>> = (0..8).map(|i| vec![i as f32, 1.0, 0.0]).collect();
        let same = compare(&r, &r.clone(), 0.0);
        assert!(same.identical_over(8));
        assert!(!same.identical_over(7) && !same.identical_over(9), "the length is part of the claim");
        assert!(!compare(&[], &[], 0.0).identical_over(0), "nothing compared is not identical");
        let mut o = r.clone();
        o[2][1] += 1e-3; // same argmax everywhere, KL tiny but not 0
        let c = compare(&r, &o, 0.0);
        assert_eq!(c.agree(), 8);
        assert!(c.meets_g1c() && !c.identical_over(8), "G1c-passing is not the same as identical");
    }

    #[test]
    fn a_kl_below_zero_beyond_rounding_is_not_a_pass_but_rounding_is() {
        let ok = |kl: f64| Comparison { per_pos: vec![PosCmp { ref_argmax: 1, other_argmax: 1, kl }; 4] }.meets_g1c();
        assert!(ok(0.0));
        assert!(ok(-1e-12), "a few ulps below zero is rounding");
        assert!(!ok(-1e-3), "a negative KL is a bug in the sum");
        assert!(ok(G1C_MAX_WORST_KL));
        assert!(!ok(G1C_MAX_WORST_KL * 1.01));
    }

    #[test]
    fn one_near_tie_flip_is_within_g1c_and_two_are_not() {
        // a flip between two logits 0.0002 apart is a one-position disagreement with a KL near zero
        let mk = |flips: usize| {
            let r: Vec<Vec<f32>> = (0..64).map(|_| vec![1.0, 1.0002, 0.0]).collect();
            let o: Vec<Vec<f32>> = (0..64).map(|i| if i < flips { vec![1.0002, 1.0, 0.0] } else { vec![1.0, 1.0002, 0.0] }).collect();
            compare(&r, &o, 0.0)
        };
        assert_eq!((mk(1).agree(), mk(1).meets_g1c()), (63, true));
        assert_eq!((mk(2).agree(), mk(2).meets_g1c()), (62, false));
        assert!(mk(2).kl_worst().0 < G1C_MAX_WORST_KL, "the second flip fails on the count alone");
    }

    #[test]
    fn the_cap_squashes_large_logits_before_the_comparison() {
        assert_eq!(softcap(1.0, 0.0), 1.0);
        assert!((softcap(1000.0, 30.0) - 30.0).abs() < 1e-4);
        assert!((softcap(0.1, 30.0) - 0.1).abs() < 1e-4);
        // 100 and 200 are different raw logits but both sit at the cap
        assert!(kl(&[100.0, 0.0], &[200.0, 0.0], 30.0).abs() < 1e-6);
        // with no cap the same pair is not the same distribution at all
        assert!(kl(&[1.0, 0.0], &[2.0, 0.0], 0.0) > 0.0);
    }

    #[test]
    fn the_first_of_two_equal_worst_positions_is_reported() {
        let r = run(&[&[1.0, 0.0], &[1.0, 0.0], &[1.0, 0.0]]);
        let o = run(&[&[1.0, 0.0], &[0.0, 1.0], &[0.0, 1.0]]);
        assert_eq!(compare(&r, &o, 0.0).kl_worst().1, 1);
    }

    #[test]
    #[should_panic(expected = "different length")]
    fn runs_of_different_length_are_refused() {
        compare(&run(&[&[1.0, 0.0]]), &run(&[&[1.0, 0.0], &[1.0, 0.0]]), 0.0);
    }
}
