// SPDX-License-Identifier: GPL-3.0-or-later
//! `EngineCtx` against the real engine (gj36.2.16 minor 3). Needs the GGUF and Metal, so it is ignored:
//!
//!     INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> cargo test --release --locked --test openai_ctx -- --ignored
//!
//! `check_restore` is tested alone in `engine_api.rs`; this checks that `EngineCtx::restore` really calls it, and that
//! a snapshot carries logits only when the live ones are those of its position. One engine is about 16 GiB.

use inkling::engine::Engine;
use inkling::openai::engine_api::{EngineContext, EngineCtx, SharedTokenizer, SnapshotInfo};
use inkling::tokenizer::Tokenizer;
use std::sync::{Arc, OnceLock};

fn ctx() -> EngineCtx {
    let path = std::env::var("INKLING_GGUF").expect("set INKLING_GGUF");
    let eng = Engine::load_with(&path, 4096, false);
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    assert!(tk.set(Tokenizer::load(&eng.g)).is_ok());
    EngineCtx::new(eng, tk)
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf> and Metal"]
fn restore_refuses_a_snapshot_whose_buffers_changed_size_and_snapshots_carry_logits_only_at_their_position() {
    let mut c = ctx();
    let toks: Vec<u32> = (0..20).map(|i| 1000 + i).collect();
    c.prefill(&toks, 0).unwrap();
    assert_eq!(c.logits_at(), Some(20));

    // a snapshot at the position of the live logits carries them; after a truncate that no snapshot stands behind it does not
    let at20 = c.snapshot().unwrap();
    assert_eq!((at20.pos(), at20.has_logits()), (20, true));
    c.truncate(10);
    let at10 = c.snapshot().unwrap();
    assert_eq!((at10.pos(), at10.has_logits()), (10, false), "the live logits belong to 20, not 10");
    c.truncate(20);

    // the same snapshot restores while the buffers have the length it was taken with
    assert!(c.restore(&at20).is_ok());
    assert_eq!(c.logits_at(), Some(20), "restoring a snapshot with logits puts them back");
    assert!(c.restore(&at10).is_ok());
    assert_eq!(c.logits_at(), None, "a snapshot without logits leaves the context without any");

    // growing the K/V cache reallocates the window ring: the old snapshot no longer fits, and nothing is written
    c.engine().reserve(2048, false);
    let before = c.engine().snapshot();
    let e = c.restore(&at20).expect_err("a snapshot of a smaller ring must be refused");
    assert!(e.0.contains("window ring"), "{e}");
    assert_eq!(c.engine().snapshot(), before, "a refused restore writes nothing");
    assert!(c.restore(&at10).is_err());
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf> and Metal"]
fn prefill_until_feeds_a_pending_token_uncancelled_and_counts_only_the_tokens_it_was_given() {
    use inkling::sampler::Sampler;
    use inkling::session::Session;
    use std::cell::Cell;

    let path = std::env::var("INKLING_GGUF").expect("set INKLING_GGUF");
    let mut eng = Engine::load_with(&path, 4096, false);
    eng.chunk = 4;
    let tk = Tokenizer::load(&eng.g);
    let head: Vec<u32> = (0..8).map(|i| 1000 + i).collect();
    let rest: Vec<u32> = (0..10).map(|i| 2000 + i).collect();

    // no pending token: the first chunk is asked, and a cancel there feeds nothing
    let asked = Cell::new(0);
    let mut sess = Session::new(&eng, &tk);
    let r = sess.prefill_until(&rest, &|| { asked.set(asked.get() + 1); true });
    assert_eq!((r.fed, r.next, asked.get(), sess.n_past), (0, None, 1, 0));

    // a pending token (one sampled token, not yet fed) rides in the first chunk with 3 of `rest`: that chunk is not
    // asked, the next is, and `fed` leaves the pending token out
    let mut sess = Session::new(&eng, &tk);
    sess.prefill(&head);
    let mut sampler = Sampler::new(1.0, 1, 1.0, eng.softcap, 1);
    assert_eq!(sess.generate(0, 1, &mut sampler, |_| true), 1);
    assert_eq!(sess.n_past, 8, "the sampled token is pending, not fed");
    asked.set(0);
    let r = sess.prefill_until(&rest, &|| { asked.set(asked.get() + 1); true });
    assert_eq!((r.fed, r.next, asked.get(), sess.n_past), (3, None, 1, 12));

    // not cancelled: every token fed, and the greedy next token is there
    let mut sess = Session::new(&eng, &tk);
    let r = sess.prefill_until(&rest, &|| false);
    assert_eq!((r.fed, sess.n_past), (10, 10));
    assert!(r.next.is_some());
}
