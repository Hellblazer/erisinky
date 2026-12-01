// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Does the next request re-tokenize to the ids the model generated?
//!
//! `tests/fixtures/token-log/turn_*.json` are real turns captured from `phlegethon serve-openai --token-log` (greedy and
//! sampled, Inkling-2-Mini Q4_K_M): the request, the reply message exactly as the server sent it, and the ids of the
//! token log line (the end-of-sampling token is not in it). The test sends the reply back as the assistant turn of the
//! next request, the way qwen-code does, and compares the ids the renderer and tokenizer make for that turn with the
//! ids the model generated. All five turns match, the reasoning and the tool call included, so an exact retry or a next
//! turn diverges nowhere inside the generation. A sampled token that is not the canonical encoding of its text would
//! show as a mismatch here; none did in the 4,022 sampled ids, which is evidence and not proof.

use crate::common::{text_of, tokenizer};
use phlegethon::json::{parse_json, JVal};
use phlegethon::openai::convert::prompt_tokens;
use phlegethon::openai::parse::to_json_compact;
use phlegethon::openai::request::parse_chat_request;
use phlegethon::tokenizer::Tokenizer;

fn fixture(name: &str) -> JVal {
    let p = format!("{}/tests/fixtures/token-log/{name}.json", env!("CARGO_MANIFEST_DIR"));
    parse_json(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))).unwrap()
}

fn get<'a>(v: &'a JVal, k: &str) -> &'a JVal {
    v.get(k).unwrap_or_else(|| panic!("no {k}"))
}

fn ids_of(v: &JVal) -> Vec<u32> {
    match v {
        JVal::Arr(a) => a.iter().map(|x| x.as_f64().unwrap() as u32).collect(),
        _ => panic!("not an array"),
    }
}

fn obj(pairs: &[(&str, JVal)]) -> JVal {
    JVal::Obj(pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect())
}

fn s(x: &str) -> JVal {
    JVal::Str(x.to_string())
}

/// The request, then the same request with the reply appended as the assistant turn and `follow_up` after it.
fn bodies(fx: &JVal, follow_up: &[JVal]) -> (String, String) {
    let first = get(fx, "request").clone();
    let mut next = first.clone();
    if let JVal::Obj(fields) = &mut next {
        for (k, v) in fields.iter_mut() {
            if k == "messages" {
                if let JVal::Arr(m) = v {
                    m.push(get(fx, "reply_message").clone());
                    m.extend(follow_up.iter().cloned());
                }
            }
        }
    }
    (to_json_compact(&first, false), to_json_compact(&next, false))
}

/// Render the request and the request that carries the reply back, tokenize both, and check that the second request's
/// assistant turn is exactly the generated ids, followed by the follow-up message.
fn check(tk: &Tokenizer, name: &str) {
    let fx = fixture(name);
    let follow_up = follow_up(&fx);
    let gen = ids_of(get(&fx, "generated_ids"));
    let (first, next) = bodies(&fx, &follow_up);
    let ids1 = prompt_tokens(tk, &parse_chat_request(first.as_bytes()).unwrap(), None).unwrap().0;
    let ids2 = prompt_tokens(tk, &parse_chat_request(next.as_bytes()).unwrap(), None).unwrap().0;
    let usage_prompt = get(get(&fx, "usage"), "prompt_tokens").as_f64().unwrap() as usize;
    assert_eq!(ids1.len(), usage_prompt, "{name}: the fixture's prompt is what this renderer makes today");
    // the first request's prompt is a prefix of the second: the context the server holds stays valid up to there
    assert_eq!(&ids2[..ids1.len()], &ids1[..], "{name}: prompt prefix");
    let turn = &ids2[ids1.len()..];
    let k = gen.iter().zip(turn).take_while(|(a, b)| a == b).count();
    eprintln!("{name}: {} generated ids, {k} identical in the re-rendered turn, {} ids after them (the follow-up)", gen.len(), turn.len().saturating_sub(gen.len()));
    assert_eq!(
        k,
        gen.len(),
        "{name}: the re-rendered turn first differs at generated id {k}: generated {:?}, re-rendered {:?}",
        text_of(tk, &gen[k.min(gen.len())..(k + 12).min(gen.len())]),
        text_of(tk, &turn[k.min(turn.len())..(k + 12).min(turn.len())])
    );
    // after the turn comes the follow-up message, which starts with a message-header control token
    assert!(turn.len() > gen.len() && tk.is_special(turn[gen.len()]), "{name}: the follow-up starts at id {}", turn.get(gen.len()).copied().unwrap_or(0));
}

const TURNS: [&str; 5] = ["turn_plain", "turn_tool", "turn_code_sampled", "turn_unicode_sampled", "turn_plain_sampled"];

/// What a client sends after the reply: a tool result when the model called a tool, else a new user message.
fn follow_up(fx: &JVal) -> Vec<JVal> {
    match get(fx, "reply_message").get("tool_calls") {
        Some(JVal::Arr(calls)) if !calls.is_empty() => {
            let id = get(&calls[0], "id").as_str().unwrap();
            vec![obj(&[("role", s("tool")), ("tool_call_id", s(id)), ("content", s("14C, cloudy"))])]
        }
        _ => vec![obj(&[("role", s("user")), ("content", s("Another one?"))])],
    }
}

#[test]
#[ignore = "needs INKLING_GGUF"]
fn the_next_request_retokenizes_every_captured_turn_to_the_generated_ids() {
    let tk = tokenizer();
    for name in TURNS {
        check(&tk, name);
    }
}
