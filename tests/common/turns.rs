// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Assistant turns and what `OutputParser` must make of their rendered text: `CASES` are the messages, `generated` the text
//! `render_chat` writes for one, `parse_tokens` runs a token stream through the parser and `assert_turn` checks the result.
//! The default suite feeds it one-byte and few-byte tokens (`tests/default/roundtrip.rs`), the model suite the real
//! tokenizer's ids (`tests/model/tokenize.rs`).

use phlegethon::json::parse_json;
use phlegethon::openai::parse::{Delta, FinishReason, OutputParser, Specials, ToolCall as ParsedCall};
use phlegethon::openai::render::{render_chat, Content, Message, Role, ToolCall};

pub const S: Specials = Specials::INKLING;

pub struct Turn {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<ParsedCall>,
    pub reason: FinishReason,
    pub warnings: usize,
}

pub fn parse_tokens(toks: &[(u32, Vec<u8>)]) -> Turn {
    let mut p = OutputParser::new(S);
    let mut deltas = Vec::new();
    for (id, b) in toks {
        deltas.extend(p.push(*id, b));
    }
    let (rest, reason) = p.finish();
    deltas.extend(rest);
    let mut t = Turn { reasoning: String::new(), content: String::new(), calls: vec![], reason, warnings: p.warnings().len() };
    for d in deltas {
        match d {
            Delta::Reasoning(s) => t.reasoning.push_str(&s),
            Delta::Content(s) => t.content.push_str(&s),
            Delta::ToolCall(c) => t.calls.push(c),
        }
    }
    t
}

/// The assistant turn's own text: `render_chat` of `base + assistant` minus `render_chat` of `base`.
pub fn generated(base: &[Message], assistant: Message, tools: &[phlegethon::openai::render::ToolSpec]) -> String {
    let prefix = render_chat(base, tools, None).unwrap();
    let mut all = base.to_vec();
    all.push(assistant);
    let full = render_chat(&all, tools, None).unwrap();
    assert!(full.starts_with(&prefix), "adding an assistant message must only append");
    full[prefix.len()..].to_string()
}

pub struct Case {
    pub reasoning: &'static str,
    pub content: &'static str,
    /// name, arguments as the client would hold them, arguments as T renders and the parser returns them
    pub calls: &'static [(&'static str, &'static str, &'static str)],
}

pub const CASES: &[Case] = &[
    Case {
        reasoning: "I should look.",
        content: "Looking now.",
        calls: &[
            ("edit", r#"{"b": {"y": 1, "x": 2}, "a": "東京"}"#, r#"{"a":"東京","b":{"y":1,"x":2}}"#),
            ("glob", r#"{"z": 1.5, "pattern": "*.rs", "n": 3, "t": true, "u": null, "l": [3, 1, {"q": 2, "p": 1}]}"#, r#"{"l":[3,1,{"q":2,"p":1}],"n":3,"pattern":"*.rs","t":true,"u":null,"z":1.5}"#),
        ],
    },
    Case { reasoning: "", content: "", calls: &[("ls", "{}", "{}")] },
    Case { reasoning: "just thinking", content: "and an answer", calls: &[] },
    Case { reasoning: "", content: "héllo 世界 🚀 \"quoted\" \\ and\nnewline", calls: &[] },
    Case { reasoning: "plan: call it", content: "", calls: &[("run", r#"{"cmd": "echo \"é\"\n", "cwd": "/tmp"}"#, r#"{"cmd":"echo \"é\"\n","cwd":"/tmp"}"#)] },
    Case { reasoning: "", content: "", calls: &[] },
    // number lexemes survive the whole loop as text: 1.0 stays a float, a 64-bit int stays exact, 1.50 reads as 1.5
    Case {
        reasoning: "",
        content: "",
        calls: &[("calc", r#"{"x": 1.0, "id": 123456789012345678, "r": 1.50, "z": -0.0, "e": 1e2, "k": [2, 3.0]}"#, r#"{"e":100.0,"id":123456789012345678,"k":[2,3.0],"r":1.5,"x":1.0,"z":-0.0}"#)],
    },
];

pub fn assistant_of(c: &Case) -> Message {
    let mut m = Message::new(Role::Assistant, Content::Text(c.content.into()));
    m.reasoning = (!c.reasoning.is_empty()).then(|| c.reasoning.to_string());
    for (i, (name, args, _)) in c.calls.iter().enumerate() {
        m.tool_calls.push(ToolCall { id: Some(format!("seed{i}")), name: name.to_string(), arguments: parse_json(args).unwrap() });
    }
    m
}

pub fn base() -> Vec<Message> {
    vec![Message::new(Role::System, Content::Text("sys".into())), Message::new(Role::User, Content::Text("go".into()))]
}

/// What a turn must parse back to.
pub fn assert_turn(c: &Case, t: &Turn, label: &str) {
    assert_eq!(t.reasoning, c.reasoning, "{label}: reasoning");
    assert_eq!(t.content, c.content, "{label}: content");
    let got: Vec<(&str, &str)> = t.calls.iter().map(|k| (k.name.as_str(), k.arguments.as_str())).collect();
    let want: Vec<(&str, &str)> = c.calls.iter().map(|(n, _, a)| (*n, *a)).collect();
    assert_eq!(got, want, "{label}: tool calls");
    assert_eq!(t.reason, if c.calls.is_empty() { FinishReason::Stop } else { FinishReason::ToolCalls }, "{label}: finish reason");
    assert_eq!(t.warnings, 0, "{label}: warnings");
}

