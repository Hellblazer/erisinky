//! A request whose new suffix is exactly one token, on the serve path (bead und7, upstream PR #2): the logits after
//! `PrefixCache::prepare` must be the logits of a cold prefill of the same tokens, bit for bit. A one-token prefill
//! batch used to run the decode mix kernel on batch-layout jobs and gave wrong, run-to-run varying logits.
//!
//! The FakeContext-level half is in `src/openai/prefix.rs` (`a_restore_with_exactly_one_token_left_is_a_one_token_prefill`).
//! This is the real-engine half, once per prefill path: the default (the fp16 tensor path where the GPU has it: M5
//! quad layout, M1-M4 pair layout) and the fallback (`INK_NO_HGEMM`'s path, `Engine::load_opts(.., false)`). It needs
//! the GGUF and Metal, so it is ignored:
//!
//!     INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> cargo test --release --locked --test openai_one_token_suffix -- --ignored --test-threads=1
//!
//! One engine is about 16 GiB: `pgrep -fl 'inkling '` must show nothing else, and the two tests run one at a time
//! (`--test-threads=1`).

mod common;

use inkling::engine::Engine;
use inkling::openai::engine_api::{EngineContext, EngineCtx, RealSnapshot, SharedTokenizer};
use inkling::openai::testing::prepare_plain;
use inkling::openai::prefix::{LogitsSource, PrefixCache};
use inkling::tokenizer::Tokenizer;
use std::sync::{Arc, OnceLock};

const N: usize = 300;

/// The logits' bits as an FNV-1a hash, so a failure prints one number and not 200,000.
fn bits(v: &[f32]) -> (u64, usize) {
    (v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3)), v.len())
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf> and Metal"]
fn a_one_token_suffix_after_an_append_or_a_restore_gives_a_cold_prefills_logits() {
    one_token_suffix(true);
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf> and Metal"]
fn a_one_token_suffix_on_the_fallback_prefill_gives_a_cold_prefills_logits() {
    one_token_suffix(false);
}

fn one_token_suffix(allow_hgemm: bool) {
    let path = common::gguf();
    let eng = Engine::load_opts(&path, 4096, false, allow_hgemm);
    if !allow_hgemm { assert!(!eng.hgemm(), "load_opts(.., false) must leave the fp16 tensor prefill off"); }
    eprintln!("prefill path: {}", if eng.hgemm() { "fp16 tensor" } else { "fallback" });
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    let _ = tk.set(Tokenizer::load(&eng.g));
    let mut ctx = EngineCtx::new(eng, tk);
    let file = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/ref/long.tokens")).unwrap();
    let toks: Vec<u32> = file.lines().take(N).map(|l| l.trim().parse().unwrap()).collect();
    assert_eq!(toks.len(), N);

    // reference: one cold prefill of all N tokens. A repeat must reproduce it, or the reference means nothing.
    ctx.reset();
    ctx.prefill(&toks, 0).unwrap();
    let cold = bits(ctx.engine().logits());
    ctx.reset();
    ctx.prefill(&toks, 0).unwrap();
    assert_eq!(cold, bits(ctx.engine().logits()), "a cold prefill does not reproduce itself");

    // 1. append: the committed list is toks[..N-1]; the request adds one token
    ctx.reset();
    let mut cache = PrefixCache::<RealSnapshot>::new(|_| {});
    let r = prepare_plain(&mut cache, &mut ctx, "a1", &toks[..N - 1]).unwrap();
    assert_eq!(r.prefilled_tokens, N - 1);
    cache.finish(&[], N - 1).unwrap();
    let r = prepare_plain(&mut cache, &mut ctx, "a2", &toks).unwrap();
    assert_eq!((r.prefilled_tokens, r.rollback, r.logits), (1, None, LogitsSource::Live), "{r:?}");
    assert_eq!(cold, bits(ctx.engine().logits()), "one-token append differs from a cold prefill");
    assert_eq!(ctx.first_token().unwrap(), inkling::openai::engine_api::argmax(ctx.engine().logits()));

    // 2. restore: a generation diverges from the next request after the prompt checkpoint at N-1, so the cache restores
    // the checkpoint and the request has exactly one token left to prefill
    ctx.reset();
    let mut cache = PrefixCache::<RealSnapshot>::new(|_| {});
    prepare_plain(&mut cache, &mut ctx, "b1", &toks[..N - 1]).unwrap();
    let wrong = (toks[N - 1] + 1) % 1000;
    let gen = [wrong, 5, 6, 7];
    cache.finish(&[], N - 1).unwrap();
    // the client resends the "generation" as part of a longer prompt, so the engine holds it
    let longer: Vec<u32> = toks[..N - 1].iter().copied().chain(gen).collect();
    let r = prepare_plain(&mut cache, &mut ctx, "b2", &longer).unwrap();
    assert_eq!(r.prefilled_tokens, gen.len(), "{r:?}");
    cache.finish(&[], longer.len()).unwrap();
    let r = prepare_plain(&mut cache, &mut ctx, "b3", &toks).unwrap();
    assert_eq!((r.prefilled_tokens, r.rollback.is_some(), r.full_reprefill, r.logits), (1, true, false, LogitsSource::Live), "{r:?}");
    assert_eq!(cold, bits(ctx.engine().logits()), "a restore followed by a one-token prefill differs from a cold prefill");
}
