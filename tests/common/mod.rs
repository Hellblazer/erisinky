// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Helpers shared by the two test binaries (`tests/default`, `tests/model`) and by the G1a examples that include this file.
//!
//! `reference_*` is the G1a reference mapper (also compiled into `examples/g1a_tokens.rs` for its `direct` mode): fixture
//! JSON straight to `render::Message`, `ToolSpec` and `Effort`, with no request parser in between. It is the oracle the
//! request path (`parse_chat_request` -> `convert::render_input`) is compared against.
#![allow(dead_code)]

pub mod logit_compare;

use phlegethon::gguf::Gguf;
use phlegethon::json::{parse_json, JVal};
use phlegethon::openai::render::{Content, Effort, Message, Part, Role, ToolCall, ToolSpec};
use phlegethon::tokenizer::Tokenizer;
use std::fs;
use std::path::PathBuf;

/// The Inkling-2-Mini GGUF an ignored test loads: `INKLING_GGUF`.
pub fn gguf() -> String {
    std::env::var("INKLING_GGUF").expect("set INKLING_GGUF to the Inkling-2-Mini Q4_K_M GGUF (see tests/model/main.rs)")
}

/// The tokenizer of `gguf()`; the model itself is not loaded.
pub fn tokenizer() -> Tokenizer {
    let p = gguf();
    let g = Gguf::open(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
    Tokenizer::load(&g)
}

/// The text the tokens `ids` stand for.
pub fn text_of(tk: &Tokenizer, ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|&i| tk.decode_bytes(i)).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// A G1a fixture body with a `model` spliced in as the first member: the fixtures keep only `messages`, `tools` and
/// `reasoning_effort`, and a request needs a `model`.
pub fn with_model(body: &str) -> String {
    let rest = body.trim_start().strip_prefix('{').expect("fixture is an object");
    format!("{{\"model\": \"inkling\", {rest}")
}

/// `key=value` of a space-separated request-log line (`openai::reqlog`).
pub fn field<'a>(line: &'a str, key: &str) -> &'a str {
    line.split(' ').find_map(|kv| kv.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("no {key} in {line}"))
}

/// `field` as a number.
pub fn num(line: &str, key: &str) -> usize {
    field(line, key).parse().unwrap_or_else(|_| panic!("{key} is not a number in {line}"))
}

fn s(v: Option<&JVal>) -> Option<String> {
    v.and_then(|v| v.as_str()).map(str::to_string)
}

fn part(p: &JVal) -> Part {
    if let Some(t) = p.as_str() {
        return Part::Text(t.into());
    }
    match s(p.get("type")).as_deref() {
        None | Some("text") | Some("input_text") => Part::Text(s(p.get("text")).unwrap_or_default()),
        Some("image") | Some("input_image") | Some("image_url") => Part::Image,
        Some("audio") | Some("input_audio") | Some("audio_url") => Part::Audio,
        Some(other) => Part::Unsupported(other.into()),
    }
}

pub fn reference_message(m: &JVal) -> Message {
    let role = match m.get("role").and_then(JVal::as_str).unwrap() {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        r => panic!("role {r}"),
    };
    let content = match m.get("content") {
        Some(JVal::Str(t)) => Content::Text(t.clone()),
        Some(JVal::Arr(ps)) => Content::Parts(ps.iter().map(part).collect()),
        _ => Content::None,
    };
    let mut out = Message::new(role, content);
    // `reasoning_content`, else the `reasoning` alias, as the request parser and the reference render do
    out.reasoning = s(m.get("reasoning_content")).or_else(|| s(m.get("reasoning")));
    out.name = s(m.get("name"));
    out.tool_call_id = s(m.get("tool_call_id"));
    for tc in m.get("tool_calls").and_then(JVal::as_arr).unwrap_or(&[]) {
        let f = tc.get("function").unwrap();
        // The request parser parses the `arguments` string (T refuses a string); a blank one is T's `{}`, as in
        // the reference render (tools/g1a_reference_render.py parses only a non-blank string).
        let arguments = match f.get("arguments") {
            Some(JVal::Str(a)) if a.trim().is_empty() => JVal::Str(a.clone()),
            Some(JVal::Str(a)) => parse_json(a).expect("arguments is JSON"),
            Some(v) => v.clone(),
            None => JVal::Null,
        };
        out.tool_calls.push(ToolCall { id: s(tc.get("id")), name: s(f.get("name")).unwrap(), arguments });
    }
    out
}

pub fn reference_tool(t: &JVal) -> ToolSpec {
    let f = t.get("function").unwrap_or(t);
    ToolSpec {
        kind: s(t.get("type")),
        name: s(f.get("name")).unwrap(),
        description: s(f.get("description")),
        parameters: f.get("parameters").cloned(),
    }
}

/// `reasoning_effort`, else (when that is absent or null) `reasoning.effort`.
pub fn reference_effort(d: &JVal) -> Option<Effort> {
    let top = d.get("reasoning_effort").filter(|v| !matches!(v, JVal::Null));
    let nested = d.get("reasoning").and_then(|r| r.get("effort"));
    match top.or(nested) {
        Some(JVal::Str(e)) => Some(Effort::Named(e.clone())),
        Some(JVal::Num(n, _)) => Some(Effort::Value(*n)),
        _ => None,
    }
}

/// `(messages, tools, effort)` of a request body, by the reference mapper.
pub fn reference_input(d: &JVal) -> (Vec<Message>, Vec<ToolSpec>, Option<Effort>) {
    let msgs = d.get("messages").and_then(JVal::as_arr).unwrap().iter().map(reference_message).collect();
    let tools = d.get("tools").and_then(JVal::as_arr).unwrap_or(&[]).iter().map(reference_tool).collect();
    (msgs, tools, reference_effort(d))
}

/// Every `tests/fixtures/g1a/*.json` (request path), sorted by name: `(name, file text, parsed)`.
pub fn g1a_fixtures() -> Vec<(String, String, JVal)> {
    fixtures_in("tests/fixtures/g1a")
}

/// Every `tests/fixtures/g1a-direct/*.json` (renderer-direct set), sorted by name.
pub fn g1a_direct_fixtures() -> Vec<(String, String, JVal)> {
    fixtures_in("tests/fixtures/g1a-direct")
}

fn fixtures_in(rel: &str) -> Vec<(String, String, JVal)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    let mut v = Vec::new();
    for e in fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().and_then(|x| x.to_str()) == Some("json") {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            let text = fs::read_to_string(&p).unwrap();
            let parsed = parse_json(&text).unwrap();
            v.push((name, text, parsed));
        }
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

pub const CAPTURES: [(&str, &str); 4] = [
    ("run-1", include_str!("../fixtures/qwen-code-0.15.6/run-1.jsonl")),
    ("run-2", include_str!("../fixtures/qwen-code-0.15.6/run-2.jsonl")),
    ("run-3", include_str!("../fixtures/qwen-code-0.15.6/run-3.jsonl")),
    ("thinking/run-1", include_str!("../fixtures/qwen-code-0.15.6/thinking/run-1.jsonl")),
];

/// The request body of one capture line: the text after the first `"body": ` up to the line's closing brace.
/// The capture writes `seq, ts, method, path` before `body`, and none of those values contains the text `"body": `.
pub fn body_of(line: &str) -> &str {
    let at = line.find(r#""body": "#).expect("capture line has a body");
    let rest = &line[at + r#""body": "#.len()..];
    rest[..rest.rfind('}').expect("closing brace")].trim_end()
}
