// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Unit tests of the G1c logit comparison (`tests/common/logit_compare.rs`, the one the G1c driver uses).

use crate::common::logit_compare::*;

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
