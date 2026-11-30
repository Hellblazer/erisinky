// SPDX-License-Identifier: GPL-3.0-or-later
//! The batch modes' `--top-k 0` (bead v1fg): "off" is the 64 candidates the GPU sampler keeps, for the kernels and for the
//! CPU sampler of each stream's first token alike (`batch.rs`, `SampleCfg::gpu_top_k`). Needs the GGUF, Metal and the M5
//! fp16 tensor path (it fails by design on an M4 until the pair-layout hgemm path lands):
//!
//!     INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> cargo test --release --locked --test batch_top_k -- --ignored
//!
//! One engine is about 16 GiB: nothing else may be running one. A top-k of 0 and one of 64 must draw the same tokens from
//! the same seed through both batch entry points (`generate_independent`, whose first tokens are sampled at the
//! prefill of each slot, and `generate_shared`, whose first tokens are sampled from the shared prefix's logits); a first
//! token that used the raw cut (everything, for 0) would differ from the 64-candidate draw for some seed. A top-k of 1
//! differs from both, so the comparison is not vacuous.

use inkling::batch::{self, BatchEngine, SampleCfg};
use inkling::engine::Engine;
use inkling::tokenizer::Tokenizer;

fn draw(eng: &Engine, tk: &Tokenizer, top_k_flag: u64, seed: u64, shared: bool) -> Vec<Vec<u32>> {
    let sample = Some(SampleCfg::from_flags(1.5, top_k_flag, 1.0, seed));
    let prompts: Vec<Vec<u32>> = ["Write one sentence about the sea.", "Name three colours and one fruit."].iter().map(|p| tk.encode(&format!("<|message_user|><|content_text|>{p}<|end_message|><|message_model|>"), true)).collect();
    let (n, b) = (12usize, 2usize);
    let max_mem = BatchEngine::safe_mem_limit(eng, None);
    let init_full = b * (prompts[0].len() + n + 64).div_ceil(batch::KV_BLK);
    let init_swa = init_full.min(b * batch::SWA_RING_BLKS);
    let mut be = BatchEngine::try_new(eng, b, 4096, init_swa, init_full, true, max_mem).expect("batch engine");
    if shared {
        be.generate_shared(&prompts[0], b, n, sample, tk.eos, false).0
    } else {
        be.generate_independent(&prompts, n, sample, tk.eos, false).0
    }
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf>, Metal and the M5 fp16 tensor path with the quad accumulator layout (fails by design on M1-M4)"]
fn top_k_zero_in_the_batch_modes_is_the_gpu_samplers_most_for_the_first_token_too() {
    let path = std::env::var("INKLING_GGUF").expect("set INKLING_GGUF");
    let eng = Engine::load_with(&path, 4096, false);
    // the batch engine needs the M5 fp16 tensor path with the quad accumulator layout (M1-M4 have the pair layout, which
    // the batch kernels do not support); on anything else this test cannot say anything, so it says so loudly instead of
    // passing (`SampleCfg::first_token_sampler`'s cut is also a unit test in batch.rs)
    assert!(eng.quad_hgemm(), "this machine has no M5 fp16 tensor path (quad layout): the batch engine cannot run here");
    let tk = Tokenizer::load(&eng.g);
    let mut differs_from_top_one = false;
    for shared in [false, true] {
        for seed in 1..=6u64 {
            let off = draw(&eng, &tk, 0, seed, shared);
            let sixty_four = draw(&eng, &tk, 64, seed, shared);
            assert_eq!(off, sixty_four, "shared={shared} seed={seed}: top_k 0 must draw as top_k 64 does");
            differs_from_top_one |= off != draw(&eng, &tk, 1, seed, shared);
        }
    }
    assert!(differs_from_top_one, "top_k 1 never differed from 64: the comparison proves nothing");
}
