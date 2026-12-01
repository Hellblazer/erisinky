// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Wire format of `POST /v1/chat/completions`: the `chat.completion.chunk` frames of a stream and the
//! `chat.completion` body of a plain reply. Pure string building, no I/O, so the shapes are testable alone.
//!
//! A stream is: the HTTP head (`STREAM_HEAD`), then `: ping` comments while nothing is ready, one role chunk, one
//! chunk per delta, one chunk with `finish_reason`, a usage chunk (`choices: []`) when the request set
//! `stream_options.include_usage`, and `data: [DONE]`. Every chunk of one reply carries the same `id`, `created`
//! and `model`.
//!
//! Names: `reasoning_content` is what the parser's `Delta::Reasoning` is called on the wire (qwen-code reads it);
//! tool calls carry `index`, `id`, `type: "function"` and `function.{name, arguments}`, all in one chunk, because the
//! parser only hands out a call once its block has closed.

use super::engine_api::GenSummary;
use super::parse::{json_string, Delta, FinishReason, ToolCall};
use super::request::ApiError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Status line and headers of a stream. No `Content-Length`: the body ends when the connection closes
/// (`Connection: close`), which every HTTP/1.1 client accepts.
pub const STREAM_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\n\r\n";
/// An SSE comment. Clients ignore it; it keeps the connection and any proxy timer alive.
pub const PING: &str = ": ping\n\n";
pub const DONE: &str = "data: [DONE]\n\n";

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Fields every chunk of one reply repeats.
#[derive(Clone, Debug)]
pub struct ChunkMeta {
    pub id: String,
    pub created: u64,
    pub model: String,
}

impl ChunkMeta {
    pub fn new(model: &str) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
        ChunkMeta { id: format!("chatcmpl-{:x}{:x}", now.as_millis(), n), created: now.as_secs(), model: model.to_string() }
    }

    fn head(&self, object: &str) -> String {
        format!(r#"{{"id":{},"object":"{object}","created":{},"model":{}"#, json_string(&self.id), self.created, json_string(&self.model))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// `prompt_tokens_details.cached_tokens`: prompt tokens that were not prefilled (the context already held them).
    pub cached_tokens: usize,
}

impl From<&GenSummary> for Usage {
    fn from(s: &GenSummary) -> Usage {
        Usage { prompt_tokens: s.prompt_tokens, completion_tokens: s.completion_tokens, cached_tokens: s.cached_tokens }
    }
}

impl Usage {
    fn json(&self) -> String {
        format!(
            r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
            self.prompt_tokens,
            self.completion_tokens,
            self.prompt_tokens + self.completion_tokens,
            self.cached_tokens
        )
    }
}

fn frame(json: String) -> String {
    format!("data: {json}\n\n")
}

fn chunk(meta: &ChunkMeta, delta: &str, finish: &str) -> String {
    frame(format!(r#"{},"choices":[{{"index":0,"delta":{delta},"finish_reason":{finish}}}]}}"#, meta.head("chat.completion.chunk")))
}

/// The first chunk: `delta: {"role":"assistant","content":""}`.
pub fn role_chunk(meta: &ChunkMeta) -> String {
    chunk(meta, r#"{"role":"assistant","content":""}"#, "null")
}

fn tool_call_json(tc: &ToolCall, with_index: bool) -> String {
    let index = if with_index { format!(r#""index":{},"#, tc.index) } else { String::new() };
    format!(
        r#"{{{index}"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#,
        json_string(&tc.id),
        json_string(&tc.name),
        json_string(&tc.arguments)
    )
}

/// One chunk for one parsed delta.
pub fn delta_chunk(meta: &ChunkMeta, d: &Delta) -> String {
    let delta = match d {
        Delta::Content(t) => format!(r#"{{"content":{}}}"#, json_string(t)),
        Delta::Reasoning(t) => format!(r#"{{"reasoning_content":{}}}"#, json_string(t)),
        Delta::ToolCall(tc) => format!(r#"{{"tool_calls":[{}]}}"#, tool_call_json(tc, true)),
    };
    chunk(meta, &delta, "null")
}

/// The last chunk with a delta: an empty delta and the `finish_reason`.
pub fn finish_chunk(meta: &ChunkMeta, reason: FinishReason) -> String {
    chunk(meta, "{}", &json_string(reason.as_str()))
}

/// `choices: []` and the usage totals; sent after the finish chunk and only when the request asked for it.
pub fn usage_chunk(meta: &ChunkMeta, usage: Usage) -> String {
    frame(format!(r#"{},"choices":[],"usage":{}}}"#, meta.head("chat.completion.chunk"), usage.json()))
}

/// An error that happens after the headers went out cannot change the status, so it travels as a data frame.
pub fn error_frame(e: &ApiError) -> String {
    frame(error_json(e))
}

pub fn error_json(e: &ApiError) -> String {
    error_object(&e.message, e.error_type, e.code)
}

/// `{"error": {message, type, param: null, code}}`, the OpenAI error body; `code` is `null` when `None`.
pub fn error_object(message: &str, error_type: &str, code: Option<&str>) -> String {
    let code = code.map_or_else(|| "null".to_string(), json_string);
    format!(r#"{{"error":{{"message":{},"type":{},"param":null,"code":{code}}}}}"#, json_string(message), json_string(error_type))
}

/// What a plain (non-streaming) reply is built from: every delta of the turn, joined.
#[derive(Default, Debug)]
pub struct Accum {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl Accum {
    pub fn push(&mut self, d: Delta) {
        match d {
            Delta::Reasoning(t) => self.reasoning.push_str(&t),
            Delta::Content(t) => self.content.push_str(&t),
            Delta::ToolCall(tc) => self.tool_calls.push(tc),
        }
    }
}

/// The `chat.completion` object. `content` is `null` when the turn is only tool calls (as OpenAI sends it);
/// `reasoning_content` is present only when the model reasoned.
pub fn completion_json(meta: &ChunkMeta, acc: &Accum, reason: FinishReason, usage: Usage) -> String {
    let content = if acc.content.is_empty() && !acc.tool_calls.is_empty() { "null".to_string() } else { json_string(&acc.content) };
    let mut msg = format!(r#"{{"role":"assistant","content":{content}"#);
    if !acc.reasoning.is_empty() {
        msg.push_str(&format!(r#","reasoning_content":{}"#, json_string(&acc.reasoning)));
    }
    if !acc.tool_calls.is_empty() {
        let calls: Vec<String> = acc.tool_calls.iter().map(|tc| tool_call_json(tc, false)).collect();
        msg.push_str(&format!(r#","tool_calls":[{}]"#, calls.join(",")));
    }
    msg.push('}');
    format!(
        r#"{},"choices":[{{"index":0,"message":{msg},"finish_reason":{}}}],"usage":{}}}"#,
        meta.head("chat.completion"),
        json_string(reason.as_str()),
        usage.json()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{parse_json, JVal};

    fn meta() -> ChunkMeta {
        ChunkMeta { id: "chatcmpl-abc".into(), created: 1700000000, model: "inkling-test".into() }
    }

    fn payload(frame: &str) -> JVal {
        let body = frame.strip_prefix("data: ").and_then(|f| f.strip_suffix("\n\n")).unwrap_or_else(|| panic!("not a data frame: {frame:?}"));
        parse_json(body).unwrap_or_else(|e| panic!("{e}: {body}"))
    }

    #[test]
    fn role_chunk_is_the_openai_opening_frame() {
        assert_eq!(
            role_chunk(&meta()),
            "data: {\"id\":\"chatcmpl-abc\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"inkling-test\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n"
        );
    }

    #[test]
    fn content_and_reasoning_deltas_use_their_own_keys_and_escape() {
        let c = delta_chunk(&meta(), &Delta::Content("a \"b\"\n".into()));
        assert!(c.contains(r#""delta":{"content":"a \"b\"\n"}"#), "{c}");
        let r = delta_chunk(&meta(), &Delta::Reasoning("hm".into()));
        assert!(r.contains(r#""delta":{"reasoning_content":"hm"}"#), "{r}");
        assert!(!r.contains(r#""content""#), "{r}");
        assert_eq!(payload(&c).get("choices").unwrap().as_arr().unwrap()[0].get("delta").unwrap().get("content").unwrap().as_str(), Some("a \"b\"\n"));
    }

    #[test]
    fn a_tool_call_chunk_carries_index_id_type_name_and_arguments() {
        let tc = ToolCall { index: 1, id: "call_1_2".into(), name: "get_w".into(), arguments: r#"{"city":"Paris"}"#.into() };
        let c = delta_chunk(&meta(), &Delta::ToolCall(tc));
        let v = payload(&c);
        let call = &v.get("choices").unwrap().as_arr().unwrap()[0].get("delta").unwrap().get("tool_calls").unwrap().as_arr().unwrap()[0];
        assert_eq!(call.get("index").unwrap().as_u64(), Some(1));
        assert_eq!(call.get("id").unwrap().as_str(), Some("call_1_2"));
        assert_eq!(call.get("type").unwrap().as_str(), Some("function"));
        let f = call.get("function").unwrap();
        assert_eq!(f.get("name").unwrap().as_str(), Some("get_w"));
        assert_eq!(f.get("arguments").unwrap().as_str(), Some(r#"{"city":"Paris"}"#));
    }

    #[test]
    fn finish_chunk_has_an_empty_delta_and_the_reason() {
        for (r, s) in [(FinishReason::Stop, "stop"), (FinishReason::Length, "length"), (FinishReason::ToolCalls, "tool_calls")] {
            let c = finish_chunk(&meta(), r);
            assert!(c.contains(&format!(r#""delta":{{}},"finish_reason":"{s}""#)), "{c}");
        }
    }

    #[test]
    fn usage_chunk_has_no_choices_and_a_total() {
        let c = usage_chunk(&meta(), Usage { prompt_tokens: 12, completion_tokens: 5, cached_tokens: 0 });
        let v = payload(&c);
        assert_eq!(v.get("choices").unwrap().as_arr().unwrap().len(), 0);
        let u = v.get("usage").unwrap();
        assert_eq!(u.get("prompt_tokens").unwrap().as_u64(), Some(12));
        assert_eq!(u.get("completion_tokens").unwrap().as_u64(), Some(5));
        assert_eq!(u.get("total_tokens").unwrap().as_u64(), Some(17));
        assert_eq!(v.get("object").unwrap().as_str(), Some("chat.completion.chunk"));
    }

    #[test]
    fn every_chunk_of_a_reply_repeats_id_created_and_model() {
        let m = meta();
        for c in [role_chunk(&m), delta_chunk(&m, &Delta::Content("x".into())), finish_chunk(&m, FinishReason::Stop), usage_chunk(&m, Usage { prompt_tokens: 1, completion_tokens: 1, cached_tokens: 0 })] {
            let v = payload(&c);
            assert_eq!(v.get("id").unwrap().as_str(), Some("chatcmpl-abc"));
            assert_eq!(v.get("created").unwrap().as_u64(), Some(1700000000));
            assert_eq!(v.get("model").unwrap().as_str(), Some("inkling-test"));
        }
    }

    #[test]
    fn chunk_ids_are_unique_per_reply() {
        let a = ChunkMeta::new("m");
        let b = ChunkMeta::new("m");
        assert_ne!(a.id, b.id);
        assert!(a.id.starts_with("chatcmpl-"));
    }

    #[test]
    fn error_frame_is_a_data_frame_with_an_error_object() {
        let e = ApiError { status: 500, error_type: "server_error", code: None, message: "boom \"x\"".into() };
        let v = payload(&error_frame(&e));
        let err = v.get("error").unwrap();
        assert_eq!(err.get("message").unwrap().as_str(), Some("boom \"x\""));
        assert_eq!(err.get("type").unwrap().as_str(), Some("server_error"));
    }

    #[test]
    fn completion_json_joins_the_deltas_and_adds_reasoning_only_when_present() {
        let mut acc = Accum::default();
        acc.push(Delta::Reasoning("think ".into()));
        acc.push(Delta::Reasoning("more".into()));
        acc.push(Delta::Content("Hel".into()));
        acc.push(Delta::Content("lo".into()));
        let v = parse_json(&completion_json(&meta(), &acc, FinishReason::Stop, Usage { prompt_tokens: 3, completion_tokens: 4, cached_tokens: 0 })).unwrap();
        assert_eq!(v.get("object").unwrap().as_str(), Some("chat.completion"));
        let ch = &v.get("choices").unwrap().as_arr().unwrap()[0];
        assert_eq!(ch.get("finish_reason").unwrap().as_str(), Some("stop"));
        let m = ch.get("message").unwrap();
        assert_eq!(m.get("role").unwrap().as_str(), Some("assistant"));
        assert_eq!(m.get("content").unwrap().as_str(), Some("Hello"));
        assert_eq!(m.get("reasoning_content").unwrap().as_str(), Some("think more"));
        assert!(m.get("tool_calls").is_none());
        assert_eq!(v.get("usage").unwrap().get("total_tokens").unwrap().as_u64(), Some(7));

        let plain = Accum { content: "x".into(), ..Accum::default() };
        let v = parse_json(&completion_json(&meta(), &plain, FinishReason::Length, Usage { prompt_tokens: 0, completion_tokens: 1, cached_tokens: 0 })).unwrap();
        assert!(v.get("choices").unwrap().as_arr().unwrap()[0].get("message").unwrap().get("reasoning_content").is_none());
    }

    #[test]
    fn completion_json_tool_calls_have_null_content_and_no_index() {
        let mut acc = Accum::default();
        acc.push(Delta::ToolCall(ToolCall { index: 0, id: "call_a".into(), name: "f".into(), arguments: "{}".into() }));
        let v = parse_json(&completion_json(&meta(), &acc, FinishReason::ToolCalls, Usage { prompt_tokens: 1, completion_tokens: 1, cached_tokens: 0 })).unwrap();
        let ch = &v.get("choices").unwrap().as_arr().unwrap()[0];
        assert_eq!(ch.get("finish_reason").unwrap().as_str(), Some("tool_calls"));
        let m = ch.get("message").unwrap();
        assert!(matches!(m.get("content"), Some(JVal::Null)));
        let call = &m.get("tool_calls").unwrap().as_arr().unwrap()[0];
        assert_eq!(call.get("id").unwrap().as_str(), Some("call_a"));
        assert_eq!(call.get("function").unwrap().get("name").unwrap().as_str(), Some("f"));
        assert!(call.get("index").is_none());
    }

    #[test]
    fn stream_head_is_an_event_stream_with_no_length() {
        assert!(STREAM_HEAD.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(STREAM_HEAD.contains("Content-Type: text/event-stream\r\n"));
        assert!(!STREAM_HEAD.to_ascii_lowercase().contains("content-length"));
        assert!(STREAM_HEAD.ends_with("\r\n\r\n"));
        assert_eq!(PING, ": ping\n\n");
        assert_eq!(DONE, "data: [DONE]\n\n");
    }
}
