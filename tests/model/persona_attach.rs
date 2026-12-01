// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! `Engine::attach_persona` itself refuses a persona wherever the prefill would not apply its LoRA:
//! everywhere but the M5 fp16 tensor prefill with the quad accumulator layout. The hook is
//! built from two empty adapters (`PersonaAdapter::empty`), so no adapter file is needed, only the GGUF and Metal.

use crate::rig::load_engine;
use phlegethon::engine::Engine;
use phlegethon::persona::{PersonaAdapter, PersonaHook};

fn hook(eng: &Engine) -> PersonaHook {
    PersonaHook::new(eng, PersonaAdapter::empty(eng, "a"), PersonaAdapter::empty(eng, "b"))
}

#[test]
#[ignore = "needs INKLING_GGUF and Metal"]
fn attach_follows_the_default_prefill_path() {
    let eng = load_engine(4096, true);
    let r = eng.attach_persona(hook(&eng));
    if eng.quad_hgemm() {
        assert_eq!(r, Ok(()));
        assert_ne!(eng.persona_blend_key(), (0, 0, 0), "an attached persona has a blend");
    } else {
        let e = r.expect_err("a persona must be refused off the M5 quad fp16 prefill");
        assert!(e.contains(if eng.hgemm() { "M1-M4" } else { "fallback prefill" }), "{e}");
        assert_eq!(eng.persona_blend_key(), (0, 0, 0), "a refused persona must not be attached");
    }
}

#[test]
#[ignore = "needs INKLING_GGUF and Metal"]
fn attach_is_refused_on_the_fallback_prefill() {
    let eng = load_engine(4096, false);
    assert!(!eng.hgemm());
    let e = eng.attach_persona(hook(&eng)).expect_err("the fallback prefill drops a persona's LoRA, so attach must refuse");
    assert!(e.contains("fallback prefill"), "{e}");
    assert_eq!(eng.persona_blend_key(), (0, 0, 0), "a refused persona must not be attached");
}
