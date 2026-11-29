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
