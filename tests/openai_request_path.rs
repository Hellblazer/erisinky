// SPDX-License-Identifier: GPL-3.0-or-later
//! The request path end to end: body bytes -> `parse_chat_request` -> `convert::render_input` -> `render_chat`.
//!
//! Every G1a fixture and every captured qwen-code request body must render, and the text must equal what the
//! G1a reference mapper (`common::reference_*`, no request parser) gives the renderer for the same JSON.

mod common;

use common::{body_of, g1a_direct_fixtures, g1a_fixtures, reference_input, CAPTURES};
use inkling::multistream::{parse_json, JVal};
use inkling::openai::convert::{render_input, render_prompt};
use inkling::openai::render::render_chat;
use inkling::openai::request::parse_chat_request;

/// The G1a fixtures keep only `messages`, `tools` and `reasoning_effort` (their README); a request needs a
/// `model`, so one is spliced in as the first member.
fn with_model(body: &str) -> String {
    let rest = body.trim_start().strip_prefix('{').expect("fixture is an object");
    format!("{{\"model\": \"inkling\", {rest}")
}

/// One body through both paths; returns the rendered text, or the refusal message when both refuse.
fn check_body(name: &str, body: &str) -> Result<String, String> {
    let req = parse_chat_request(body.as_bytes()).unwrap_or_else(|e| panic!("{name}: parse: {e}"));
    let d = parse_json(body).unwrap();
    let (rm, rt, re) = reference_input(&d);
    let want = render_chat(&rm, &rt, re.as_ref());
    let (msgs, tools, effort) = render_input(&req).unwrap_or_else(|e| panic!("{name}: convert: {e}"));
    let got = render_chat(&msgs, &tools, effort.as_ref());
    let prompt = render_prompt(&req);
    // the request path and the reference mapper must agree on the text, or on T's refusal and its message
    match (got, want, prompt) {
        (Ok(g), Ok(w), Ok(p)) => {
            assert_eq!(p, g, "{name}: render_prompt differs from render_input + render_chat");
            assert_eq!(g, w, "{name}: request path and reference mapper render differently");
            Ok(g)
        }
        (Err(g), Err(w), Err(p)) => {
            assert_eq!(g, w, "{name}: request path and reference mapper refuse with different messages");
            assert_eq!(p.message, g.0, "{name}");
            Err(g.0)
        }
        (g, w, _) => panic!("{name}: request path {g:?} and reference mapper {w:?} disagree on whether T refuses"),
    }
}

#[test]
fn every_g1a_fixture_renders_identically_through_the_request_path() {
    let all = g1a_fixtures();
    assert_eq!(all.len(), 129, "the G1a request set is 129 fixtures (tests/fixtures/g1a/README.md)");
    let (mut with_tools, mut with_calls, mut with_reasoning, mut with_effort, mut refused) = (0, 0, 0, 0, 0);
    let mut distinct = std::collections::HashSet::new();
    for (name, text, d) in &all {
        match check_body(name, &with_model(text)) {
            Ok(out) => {
                assert!(!name.contains("refused"), "{name}: T refuses this conversation");
                assert!(out.contains("Thinking effort level: "), "{name}");
                distinct.insert(out);
            }
            Err(msg) => {
                assert!(name.contains("refused"), "{name}: refused unexpectedly: {msg}");
                refused += 1;
            }
        }
        with_tools += d.get("tools").and_then(JVal::as_arr).is_some_and(|t| !t.is_empty()) as usize;
        with_effort += d.get("reasoning_effort").is_some_and(|e| !matches!(e, JVal::Null)) as usize;
        for m in d.get("messages").and_then(JVal::as_arr).unwrap() {
            with_calls += m.get("tool_calls").and_then(JVal::as_arr).is_some_and(|c| !c.is_empty()) as usize;
            with_reasoning += m.get("reasoning_content").is_some() as usize;
        }
    }
    // non-vacuity: the set really exercises every part of the mapping, and no two fixtures collapse together
    assert_eq!(
        (with_tools, with_effort, with_calls, with_reasoning, refused),
        (106, 21, 500, 220, 3),
        "census of tools / effort / assistant tool-call turns / reasoning turns / refusals"
    );
    assert_eq!(distinct.len(), 126, "every rendered fixture gives its own prompt");
}

#[test]
fn every_qwen_code_capture_body_renders_through_the_request_path() {
    let mut n = 0;
    let mut longest = 0;
    for (cap, jsonl) in CAPTURES {
        let mut in_cap = 0;
        for (i, line) in jsonl.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let out = check_body(&format!("{cap}#{i}"), body_of(line)).unwrap();
            // 63 tools declared once, the effort message once, the whole thing ends on a message
            assert!(out.starts_with("<|message_system|>tool_declare<|content_xml|>["), "{cap}#{i}");
            assert_eq!(out.matches("Thinking effort level: 0.9<|end_message|>").count(), 1, "{cap}#{i}");
            assert_eq!(out.matches("\"type\":\"function\"}").count(), 63, "{cap}#{i}: 63 tool declarations");
            longest = longest.max(out.len());
            n += 1;
            in_cap += 1;
        }
        assert!(in_cap > 0, "{cap}: no records examined");
    }
    assert_eq!(n, 48, "8 + 10 + 4 + 26 captured requests");
    assert_eq!(longest, 177_443, "the longest captured prompt, in bytes (the largest p0 reference text from transformers is the same size)");
}

#[test]
fn every_renderer_direct_fixture_is_one_the_request_layer_refuses() {
    // The direct set exists because no HTTP body reaches these constructs (tests/fixtures/g1a/README.md): each of
    // its 24 fixtures is a 400 at the request parser, so the harness's `direct` mode is the only thing covering it.
    let all = g1a_direct_fixtures();
    assert_eq!(all.len(), 24);
    for (name, text, _) in &all {
        let e = parse_chat_request(with_model(text).as_bytes()).err().unwrap_or_else(|| panic!("{name}: the request layer accepts it, so it belongs in the request set"));
        assert_eq!((e.status, e.error_type), (400, "invalid_request_error"), "{name}");
    }
}
