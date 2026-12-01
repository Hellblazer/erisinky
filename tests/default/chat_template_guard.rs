// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! The chat-template guard of `serve-openai` in the default suite: no engine, no Metal.
//!
//! * The pinned hash is checked against template T's own bytes (`tests/fixtures/g1a/chat-template-T.jinja`, extracted
//!   from `inkling-2-mini-gguf@23c938b0`) and against the hash the G1a README records, so changing either the constant
//!   or the fixture fails.
//! * The built binary is run on a GGUF with another template and must refuse before it binds a port or loads a model,
//!   so deleting the call in `run_serve_openai` fails.

use phlegethon::openai::launch::{check_template_hash, VALIDATED_TEMPLATE_SHA256};
use phlegethon::openai::sha256::sha256_hex;
use std::process::Command;

const T: &[u8] = include_bytes!("../fixtures/g1a/chat-template-T.jinja");
const G1A_README: &str = include_str!("../fixtures/g1a/README.md");

#[test]
fn the_pinned_hash_is_the_hash_of_template_t_and_of_the_g1a_readme() {
    assert_eq!(T.len(), 6868, "T is 6,868 bytes (render.rs header, G1a README)");
    assert_eq!(sha256_hex(T), VALIDATED_TEMPLATE_SHA256, "the fixture is not the template the pin names");
    assert!(
        G1A_README.contains(&format!("sha256 `{VALIDATED_TEMPLATE_SHA256}`")),
        "tests/fixtures/g1a/README.md records a different template hash than VALIDATED_TEMPLATE_SHA256"
    );
    // the guard's own check accepts T and refuses T with one byte changed
    let t = std::str::from_utf8(T).unwrap();
    assert_eq!(check_template_hash(Some(t), VALIDATED_TEMPLATE_SHA256), Ok(()));
    assert!(check_template_hash(Some(&t.replacen("message", "messagf", 1)), VALIDATED_TEMPLATE_SHA256).is_err());
}

fn gguf_with(template: Option<&str>) -> std::path::PathBuf {
    let s = |x: &str| {
        let mut v = (x.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(x.as_bytes());
        v
    };
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    let (k, v) = match template {
        Some(t) => ("tokenizer.chat_template", t),
        None => ("general.name", "x"),
    };
    b.extend_from_slice(&s(k));
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&s(v));
    let p = std::env::temp_dir().join(format!("phlegethon-guard-bin-{}-{}.gguf", std::process::id(), template.is_some()));
    std::fs::write(&p, b).unwrap();
    p
}

#[test]
fn serve_openai_refuses_a_gguf_with_another_template_before_binding_or_loading() {
    for template in [Some("{{ bos_token }}another template"), None] {
        let p = gguf_with(template);
        let out = Command::new(env!("CARGO_BIN_EXE_phlegethon"))
            .args(["serve-openai", "-m", p.to_str().unwrap(), "--port", "0"])
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&p);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "stderr: {err}");
        assert!(err.contains("[phlegethon] error:") && err.contains("template T") && err.contains("G1a validated"), "{err}");
        assert!(err.contains(VALIDATED_TEMPLATE_SHA256), "the pinned hash is named: {err}");
        if let Some(t) = template {
            assert!(err.contains(&sha256_hex(t.as_bytes())), "the GGUF's own hash is named: {err}");
        }
        assert!(!err.contains("listening") && !err.contains("loading "), "it must refuse before it binds or loads: {err}");
    }
}
