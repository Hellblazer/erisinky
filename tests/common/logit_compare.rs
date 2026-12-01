// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Position-by-position comparison of two runs' logits (gate G1c): argmax agreement and KL(reference || other), with the
//! formula `phlegethon check --ref` uses (`main.rs` `check`): the engine's raw logits go through the softcap, then a
//! log-sum-exp, summed in f64 so the number is the divergence of the runs and not rounding in the sum. The reference is
//! a cold prefill from position 0, the other the incremental prefill through the prefix cache. Identical inputs give
//! agreement n/n and KL exactly 0.

use phlegethon::openai::engine_api::argmax;

/// G1c: at most one disagreeing position in 64, worst KL at most 0.01.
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
