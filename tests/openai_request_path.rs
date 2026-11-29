// SPDX-License-Identifier: GPL-3.0-or-later
//! The request path end to end: body bytes -> `parse_chat_request` -> `convert::render_input` -> `render_chat`.
//!
//! Every G1a fixture and every captured qwen-code request body must render, and the text must equal what the
//! G1a reference mapper (`common::reference_*`, no request parser) gives the renderer for the same JSON.

mod common;

use common::{body_of, g1a_fixtures, reference_input, CAPTURES};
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

/// One body through both paths; returns the rendered text.
fn check_body(name: &str, body: &str) -> String {
    let req = parse_chat_request(body.as_bytes()).unwrap_or_else(|e| panic!("{name}: parse: {e}"));
    let (msgs, tools, effort) = render_input(&req).unwrap_or_else(|e| panic!("{name}: convert: {e}"));
    let got = render_chat(&msgs, &tools, effort.as_ref()).unwrap_or_else(|e| panic!("{name}: render: {e}"));
    assert_eq!(render_prompt(&req).unwrap(), got, "{name}: render_prompt differs from render_input + render_chat");

    let d = parse_json(body).unwrap();
    let (rm, rt, re) = reference_input(&d);
    let want = render_chat(&rm, &rt, re.as_ref()).unwrap_or_else(|e| panic!("{name}: reference render: {e}"));
    assert_eq!(got, want, "{name}: request path and reference mapper render differently");
    got
}

#[test]
fn every_g1a_fixture_renders_identically_through_the_request_path() {
    let all = g1a_fixtures();
    assert_eq!(all.len(), 78, "the G1a set is 78 fixtures (tests/fixtures/g1a/README.md)");
    let (mut with_tools, mut with_calls, mut with_reasoning, mut with_effort) = (0, 0, 0, 0);
    let mut distinct = std::collections::HashSet::new();
    for (name, text, d) in &all {
        let out = check_body(name, &with_model(text));
        assert!(out.contains("Thinking effort level: "), "{name}");
        distinct.insert(out);
        with_tools += d.get("tools").and_then(JVal::as_arr).is_some_and(|t| !t.is_empty()) as usize;
        with_effort += d.get("reasoning_effort").is_some() as usize;
        for m in d.get("messages").and_then(JVal::as_arr).unwrap() {
            with_calls += m.get("tool_calls").and_then(JVal::as_arr).is_some_and(|c| !c.is_empty()) as usize;
            with_reasoning += m.get("reasoning_content").is_some() as usize;
        }
    }
    // non-vacuity: the set really exercises every part of the mapping, and no two fixtures collapse together
    assert_eq!((with_tools, with_effort, with_calls, with_reasoning), (76, 10, 477, 213), "census of tools / effort / assistant tool-call turns / reasoning turns");
    assert!(distinct.len() >= 70, "only {} distinct prompts", distinct.len());
}

#[test]
fn every_qwen_code_capture_body_renders_through_the_request_path() {
    let mut n = 0;
    let mut longest = 0;
    for (cap, jsonl) in CAPTURES {
        let mut in_cap = 0;
        for (i, line) in jsonl.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let out = check_body(&format!("{cap}#{i}"), body_of(line));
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
    assert!(longest > 100_000, "the longest captured prompt is {longest} bytes; the captures were not read");
}
