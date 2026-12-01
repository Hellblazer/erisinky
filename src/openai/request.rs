// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Typed form of an OpenAI `/v1/chat/completions` request body, built directly in the renderer's own types
//! (`render::Message`, `ToolSpec`).
//!
//! `parse_chat_request` is the one entry point. It checks the size first (over `MAX_BODY_BYTES` is a 413, the body is
//! never truncated), then requires strict UTF-8, then runs the crate's own `parse_json`. Only the keys named here are
//! read; every other key is ignored. A repeated key reads as its last value, as in Python. A JSON `null` counts as an
//! absent field. Each tool call's `arguments` string is parsed to an object (key order preserved), because the chat
//! template renders the object and G1a compares that rendering byte for byte.
//!
//! The request decides what a client may send: an image or audio content part is a 400 (only text parts are read), and
//! a numeric `reasoning_effort` is a 400, so `render::Part::Image` and `Effort::Value` are not reachable from HTTP. Tool
//! declarations are read as `{type, function: {name, description, parameters}}` or the bare form with those keys at
//! the top level; a malformed one is a 400.

use super::render::{Content, Message, Part, Role, ToolCall, ToolSpec};
use crate::json::{parse_json, JVal};

/// Largest request body accepted: 8 MiB, headroom for 131,072 tokens of text. A larger body is refused with 413.
pub const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Largest magnitude accepted for an integer field (`seed`, `max_tokens`, `top_k`): 2^53, the largest integer an f64
/// carries exactly. The rule is applied to the number's source text when it is an int lexeme, so `9007199254740993`
/// is refused rather than read as `9007199254740992`.
const MAX_EXACT_INT: f64 = 9_007_199_254_740_992.0;

/// An error the HTTP layer maps to a status code and an OpenAI-style error object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    /// The OpenAI `error.type` string.
    pub error_type: &'static str,
    /// The OpenAI `error.code` string, e.g. `context_length_exceeded`; `None` writes `null`.
    pub code: Option<&'static str>,
    pub message: String,
}

impl ApiError {
    pub fn invalid_request(message: impl Into<String>) -> Self {
        ApiError { status: 400, error_type: "invalid_request_error", code: None, message: message.into() }
    }
    /// The prompt plus the output budget does not fit the context (`guard::check_fit`).
    pub fn context_length_exceeded(message: impl Into<String>) -> Self {
        ApiError {
            status: 400,
            error_type: "invalid_request_error",
            code: Some("context_length_exceeded"),
            message: message.into(),
        }
    }
    pub fn payload_too_large(len: usize) -> Self {
        ApiError {
            status: 413,
            error_type: "invalid_request_error",
            code: None,
            message: format!("request body is {len} bytes; the limit is {MAX_BODY_BYTES}"),
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}: {}", self.status, self.error_type, self.message)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamOptions {
    pub include_usage: bool,
}

/// Request fields that are read but not acted on, so the server can say so once.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IgnoredFields {
    /// `stop` carries at least one sequence. The model ends its turn on its own end token; the sequences are not applied.
    pub stop: bool,
    /// A `tool_choice` other than `"auto"`: the text of a string (`none`, `required`), `function:<name>` for a forced
    /// function, `object` for anything else. Tool use is always automatic.
    pub tool_choice: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    /// The declared tools, in the order sent; empty when the request declares none.
    pub tools: Vec<ToolSpec>,
    pub stream: bool,
    pub stream_options: StreamOptions,
    /// `max_completion_tokens` when present, else `max_tokens`.
    pub max_tokens: Option<u64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u64>,
    pub seed: Option<i64>,
    /// Top-level `reasoning_effort`, else `reasoning.effort`.
    pub reasoning_effort: Option<String>,
    pub ignored: IgnoredFields,
}

/// Parse a request body. Order of checks: size (413), strict UTF-8 (400), JSON (400), then the fields (400).
pub fn parse_chat_request(body: &[u8]) -> Result<ChatRequest, ApiError> {
    if body.len() > MAX_BODY_BYTES {
        return Err(ApiError::payload_too_large(body.len()));
    }
    let text = std::str::from_utf8(body).map_err(|e| ApiError::invalid_request(format!("body is not valid UTF-8: {e}")))?;
    let root = parse_json(text).map_err(|e| ApiError::invalid_request(format!("body is not valid JSON: {e}")))?;
    if !matches!(root, JVal::Obj(_)) {
        return Err(ApiError::invalid_request("body must be a JSON object"));
    }

    let model = req_str(&root, "model", "model")?;
    let raw_msgs = match root.get("messages") {
        Some(JVal::Arr(a)) => a,
        _ => return Err(ApiError::invalid_request("messages: required array")),
    };
    if raw_msgs.is_empty() {
        return Err(ApiError::invalid_request("messages: must not be empty"));
    }
    let mut messages = Vec::with_capacity(raw_msgs.len());
    for (i, m) in raw_msgs.iter().enumerate() {
        messages.push(parse_message(m, i)?);
    }

    let raw_tools: &[JVal] = match present(&root, "tools") {
        None => &[],
        Some(JVal::Arr(a)) => {
            for (i, t) in a.iter().enumerate() {
                if !matches!(t, JVal::Obj(_)) {
                    return Err(ApiError::invalid_request(format!("tools[{i}]: must be an object")));
                }
            }
            a
        }
        Some(_) => return Err(ApiError::invalid_request("tools: must be an array")),
    };

    let stream = opt_bool(&root, "stream", "stream")?.unwrap_or(false);
    let stream_options = match present(&root, "stream_options") {
        None => StreamOptions::default(),
        Some(so @ JVal::Obj(_)) => StreamOptions {
            include_usage: opt_bool(so, "include_usage", "stream_options.include_usage")?.unwrap_or(false),
        },
        Some(_) => return Err(ApiError::invalid_request("stream_options: must be an object")),
    };

    let reasoning_effort = match opt_str(&root, "reasoning_effort", "reasoning_effort")? {
        Some(e) => Some(e),
        None => match present(&root, "reasoning") {
            None => None,
            Some(r @ JVal::Obj(_)) => opt_str(r, "effort", "reasoning.effort")?,
            Some(_) => return Err(ApiError::invalid_request("reasoning: must be an object")),
        },
    };

    let ignored = IgnoredFields {
        stop: match present(&root, "stop") {
            Some(JVal::Str(s)) => !s.is_empty(),
            Some(JVal::Arr(a)) => !a.is_empty(),
            Some(_) => true,
            None => false,
        },
        tool_choice: match present(&root, "tool_choice") {
            None => None,
            Some(JVal::Str(s)) if s == "auto" => None,
            Some(JVal::Str(s)) => Some(s.clone()),
            Some(o @ JVal::Obj(_)) => Some(match o.get("function").and_then(|f| f.get("name")).and_then(JVal::as_str) {
                Some(name) => format!("function:{name}"),
                None => "object".to_string(),
            }),
            Some(_) => Some("object".to_string()),
        },
    };

    let max_tokens = match opt_uint(&root, "max_completion_tokens")? {
        Some(n) => Some(n),
        None => opt_uint(&root, "max_tokens")?,
    };
    let (temperature, top_p, top_k, seed) = (opt_f64(&root, "temperature")?, opt_f64(&root, "top_p")?, opt_uint(&root, "top_k")?, opt_int(&root, "seed")?);
    // The shape of each declaration is checked last, so a request with a bad tool and a bad field names the field.
    let tools = raw_tools.iter().enumerate().map(|(i, t)| parse_tool(t, i)).collect::<Result<Vec<_>, _>>()?;

    Ok(ChatRequest { model, messages, tools, stream, stream_options, max_tokens, temperature, top_p, top_k, seed, reasoning_effort, ignored })
}

fn parse_message(m: &JVal, i: usize) -> Result<Message, ApiError> {
    let at = format!("messages[{i}]");
    if !matches!(m, JVal::Obj(_)) {
        return Err(ApiError::invalid_request(format!("{at}: must be an object")));
    }
    let role = match m.get("role").and_then(JVal::as_str) {
        Some("system") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        Some(other) => return Err(ApiError::invalid_request(format!("{at}.role: unsupported role {other:?}"))),
        None => return Err(ApiError::invalid_request(format!("{at}.role: required string"))),
    };

    let content = match present(m, "content") {
        None => Content::None,
        Some(JVal::Str(s)) => Content::Text(s.clone()),
        Some(JVal::Arr(parts)) => {
            let mut texts = Vec::with_capacity(parts.len());
            for (j, p) in parts.iter().enumerate() {
                let pat = format!("{at}.content[{j}]");
                if !matches!(p, JVal::Obj(_)) {
                    return Err(ApiError::invalid_request(format!("{pat}: must be an object")));
                }
                match p.get("type").and_then(JVal::as_str) {
                    Some("text") => {}
                    Some(other) => {
                        return Err(ApiError::invalid_request(format!("{pat}.type: unsupported content part {other:?}")))
                    }
                    None => return Err(ApiError::invalid_request(format!("{pat}.type: required string"))),
                }
                texts.push(Part::Text(req_str(p, "text", &format!("{pat}.text"))?));
            }
            Content::Parts(texts)
        }
        Some(_) => return Err(ApiError::invalid_request(format!("{at}.content: must be a string or an array"))),
    };

    let reasoning = match opt_str(m, "reasoning_content", &format!("{at}.reasoning_content"))? {
        Some(r) => Some(r),
        None => opt_str(m, "reasoning", &format!("{at}.reasoning"))?,
    };

    let mut tool_calls = Vec::new();
    match present(m, "tool_calls") {
        None => {}
        Some(JVal::Arr(calls)) => {
            for (j, c) in calls.iter().enumerate() {
                tool_calls.push(parse_tool_call(c, &format!("{at}.tool_calls[{j}]"))?);
            }
        }
        Some(_) => return Err(ApiError::invalid_request(format!("{at}.tool_calls: must be an array"))),
    }

    let tool_call_id = opt_str(m, "tool_call_id", &format!("{at}.tool_call_id"))?;
    let name = match role {
        Role::Assistant | Role::Tool => opt_str(m, "name", &format!("{at}.name"))?,
        Role::System | Role::User => None,
    };
    let mut out = Message::new(role, content);
    (out.reasoning, out.name, out.tool_calls, out.tool_call_id) = (reasoning, name, tool_calls, tool_call_id);
    Ok(out)
}

fn parse_tool_call(c: &JVal, at: &str) -> Result<ToolCall, ApiError> {
    if !matches!(c, JVal::Obj(_)) {
        return Err(ApiError::invalid_request(format!("{at}: must be an object")));
    }
    let id = req_str(c, "id", &format!("{at}.id"))?;
    match c.get("type") {
        None | Some(JVal::Null) => {}
        Some(JVal::Str(t)) if t == "function" => {}
        Some(_) => return Err(ApiError::invalid_request(format!("{at}.type: must be \"function\""))),
    }
    let f = match c.get("function") {
        Some(f @ JVal::Obj(_)) => f,
        _ => return Err(ApiError::invalid_request(format!("{at}.function: required object"))),
    };
    let name = req_str(f, "name", &format!("{at}.function.name"))?;
    let raw = req_str(f, "arguments", &format!("{at}.function.arguments"))?;
    // T reads an empty `arguments` string as {} (T:106: a falsy value is replaced by an empty object)
    let arguments = if raw.is_empty() {
        JVal::Obj(Vec::new())
    } else {
        parse_json(&raw).map_err(|e| ApiError::invalid_request(format!("{at}.function.arguments: not valid JSON ({e})")))?
    };
    if !matches!(arguments, JVal::Obj(_)) {
        return Err(ApiError::invalid_request(format!("{at}.function.arguments: must be a JSON object")));
    }
    Ok(ToolCall { id: Some(id), name, arguments })
}

fn parse_tool(t: &JVal, i: usize) -> Result<ToolSpec, ApiError> {
    let at = format!("tools[{i}]");
    let (f, fat) = match present(t, "function") {
        None => (t, at.clone()),
        Some(f @ JVal::Obj(_)) => (f, format!("{at}.function")),
        Some(_) => return Err(ApiError::invalid_request(format!("{at}.function: must be an object"))),
    };
    let name = match f.get("name") {
        Some(JVal::Str(s)) => s.clone(),
        _ => return Err(ApiError::invalid_request(format!("{fat}.name: required string"))),
    };
    Ok(ToolSpec {
        kind: opt_str(t, "type", &format!("{at}.type"))?,
        name,
        description: opt_str(f, "description", &format!("{fat}.description"))?,
        parameters: present(f, "parameters").cloned(),
    })
}

// ----------------------------------------------------------------------------- field readers

/// The member `key` of `obj`, with `null` treated as absent.
fn present<'a>(obj: &'a JVal, key: &str) -> Option<&'a JVal> {
    match obj.get(key) {
        None | Some(JVal::Null) => None,
        Some(v) => Some(v),
    }
}

fn req_str(obj: &JVal, key: &str, at: &str) -> Result<String, ApiError> {
    match obj.get(key) {
        Some(JVal::Str(s)) => Ok(s.clone()),
        _ => Err(ApiError::invalid_request(format!("{at}: required string"))),
    }
}

fn opt_str(obj: &JVal, key: &str, at: &str) -> Result<Option<String>, ApiError> {
    match present(obj, key) {
        None => Ok(None),
        Some(JVal::Str(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ApiError::invalid_request(format!("{at}: must be a string"))),
    }
}

fn opt_bool(obj: &JVal, key: &str, at: &str) -> Result<Option<bool>, ApiError> {
    match present(obj, key) {
        None => Ok(None),
        Some(JVal::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ApiError::invalid_request(format!("{at}: must be a boolean"))),
    }
}

fn opt_f64(obj: &JVal, key: &str) -> Result<Option<f64>, ApiError> {
    match present(obj, key) {
        None => Ok(None),
        Some(JVal::Num(n, _)) if n.is_finite() => Ok(Some(*n)),
        Some(_) => Err(ApiError::invalid_request(format!("{key}: must be a finite number"))),
    }
}

/// A number that is an integer in `[-2^53, 2^53]`. An int lexeme is checked as written; a float lexeme (`4096.0`,
/// `1e3`) must have a whole value in range.
fn opt_int(obj: &JVal, key: &str) -> Result<Option<i64>, ApiError> {
    let too_big = || ApiError::invalid_request(format!("{key}: must be an integer within +/-2^53"));
    match (opt_f64(obj, key)?, present(obj, key)) {
        (Some(_), Some(v)) if v.is_int_lexeme() => match v.as_exact_int() {
            Some(i) if i.unsigned_abs() <= MAX_EXACT_INT as u128 => Ok(Some(i as i64)),
            _ => Err(too_big()),
        },
        (Some(n), _) if n.fract() == 0.0 && n.abs() <= MAX_EXACT_INT => Ok(Some(n as i64)),
        (None, _) => Ok(None),
        _ => Err(too_big()),
    }
}

/// A number that is an integer in `[0, 2^53]`.
fn opt_uint(obj: &JVal, key: &str) -> Result<Option<u64>, ApiError> {
    match opt_int(obj, key) {
        Ok(Some(n)) if n < 0 => Err(ApiError::invalid_request(format!("{key}: must not be negative"))),
        Ok(n) => Ok(n.map(|n| n as u64)),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text of a content: the string itself, or the text parts joined with no separator.
    fn text(c: &Content) -> String {
        match c {
            Content::None => String::new(),
            Content::Text(s) => s.clone(),
            Content::Parts(ps) => ps.iter().map(|p| if let Part::Text(s) = p { s.as_str() } else { "" }).collect(),
        }
    }

    // ------------------------------------------------------------------------------------------ helpers

    fn parse(body: &str) -> Result<ChatRequest, ApiError> {
        parse_chat_request(body.as_bytes())
    }

    fn ok(body: &str) -> ChatRequest {
        parse(body).unwrap_or_else(|e| panic!("expected a parse, got {e}\nbody: {body}"))
    }

    fn bad(body: &str) -> ApiError {
        match parse(body) {
            Ok(_) => panic!("expected an error\nbody: {body}"),
            Err(e) => e,
        }
    }

    fn assert_400(e: &ApiError) {
        assert_eq!((e.status, e.error_type), (400, "invalid_request_error"), "{e}");
    }

    /// A request with one user message and `extra` spliced in as more top-level members (`"k": v, ...`).
    fn with(extra: &str) -> String {
        format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "hi"}}], {extra}}}"#)
    }

    /// A request whose single message is `msg` (a JSON object).
    fn msg(m: &str) -> String {
        format!(r#"{{"model": "m", "messages": [{m}]}}"#)
    }

    // ------------------------------------------------------------------------------------------ fixtures

    /// The body of one capture line: the text after the first `"body": ` up to the line's closing brace. The capture
    /// writes `seq, ts, method, path` before `body`, and none of those values contains the text `"body": `.
    fn body_of(line: &str) -> &str {
        let at = line.find(r#""body": "#).expect("capture line has a body");
        let rest = &line[at + r#""body": "#.len()..];
        rest[..rest.rfind('}').expect("closing brace")].trim_end()
    }

    #[derive(Default)]
    struct Census {
        requests: usize,
        messages: usize,
        by_role: [usize; 4],
        reasoning: usize,
        tool_calls: usize,
        array_content: usize,
        absent_content: usize,
    }

    fn walk(name: &str, jsonl: &str, census: &mut Census) {
        let mut n = 0;
        for (ln, line) in jsonl.lines().enumerate() {
            let raw = body_of(line);
            let req = parse_chat_request(raw.as_bytes()).unwrap_or_else(|e| panic!("{name} line {ln}: {e}"));
            // the typed message count matches the JSON's own count
            let j = parse_json(raw).unwrap();
            assert_eq!(req.messages.len(), j.get("messages").unwrap().as_arr().unwrap().len(), "{name} line {ln}");
            assert_eq!(req.tools.len(), 63, "{name} line {ln}");
            assert!(req.stream && req.stream_options.include_usage, "{name} line {ln}");
            assert_eq!(req.max_tokens, Some(16384), "{name} line {ln}");
            assert_eq!(req.messages[0].role, Role::System, "{name} line {ln}");
            census.requests += 1;
            n += 1;
            census.messages += req.messages.len();
            for m in &req.messages {
                census.by_role[m.role as usize] += 1;
                census.reasoning += m.reasoning.is_some() as usize;
                census.tool_calls += m.tool_calls.len();
                census.array_content += matches!(m.content, Content::Parts(_)) as usize;
                census.absent_content += matches!(m.content, Content::None) as usize;
                for tc in &m.tool_calls {
                    assert!(matches!(tc.arguments, JVal::Obj(_)));
                    assert!(tc.id.as_deref().is_some_and(|i| !i.is_empty()) && !tc.name.is_empty());
                }
            }
        }
        assert!(n > 0, "{name}: no records examined");
    }

    #[test]
    fn every_p0_fixture_request_parses() {
        let mut c = Census::default();
        walk("run-1", include_str!("../../tests/fixtures/qwen-code-0.15.6/run-1.jsonl"), &mut c);
        walk("run-2", include_str!("../../tests/fixtures/qwen-code-0.15.6/run-2.jsonl"), &mut c);
        walk("run-3", include_str!("../../tests/fixtures/qwen-code-0.15.6/run-3.jsonl"), &mut c);
        walk("thinking/run-1", include_str!("../../tests/fixtures/qwen-code-0.15.6/thinking/run-1.jsonl"), &mut c);
        // The census is the fixtures README's own numbers (8 + 10 + 4 + 26 requests; 188 reasoning turns); a pass over
        // fewer records than these would be a vacuous pass.
        assert_eq!(c.requests, 48);
        assert_eq!(c.messages, 452 + 430 + 96 + 48);
        assert_eq!(c.by_role, [48, 96, 452, 430]); // system, user, assistant, tool
        assert_eq!(c.reasoning, 188);
        assert_eq!(c.tool_calls, 430);
        assert_eq!(c.array_content, 96 + 430); // user context blocks and tool results
        assert_eq!(c.absent_content, 184); // assistant turns that carry only tool calls
    }

    #[test]
    fn fixture_tool_arguments_keep_the_client_key_order() {
        // run-1's last request, the first `edit` call: qwen-code writes `file_path, old_string, new_string`, which is
        // not sorted order, so a parser that sorted or reordered would show here. The expected values are literals.
        let last = include_str!("../../tests/fixtures/qwen-code-0.15.6/run-1.jsonl").lines().last().unwrap();
        let req = ok(body_of(last));
        let tc = req.messages.iter().flat_map(|m| m.tool_calls.iter()).find(|tc| tc.name == "edit").expect("an edit call");
        match &tc.arguments {
            JVal::Obj(p) => {
                assert_eq!(p.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["file_path", "old_string", "new_string"]);
                assert_eq!(p[0].1.as_str(), Some("/Volumes/data/tmp/gj36-capture-1/stats.py"));
                assert_eq!(p[1].1.as_str(), Some("def mean(xs):\n    return sum(xs) / len(xs) + 1"));
                assert_eq!(p[2].1.as_str(), Some("def mean(xs):\n    return sum(xs) / len(xs)"));
            }
            _ => panic!("arguments must be an object"),
        }
    }

    // ------------------------------------------------------------------------------------------ one test per field

    #[test]
    fn field_model() {
        assert_eq!(ok(&with(r#""x": 1"#)).model, "m");
        assert_400(&bad(r#"{"messages": [{"role": "user", "content": "hi"}]}"#));
        assert_400(&bad(r#"{"model": 7, "messages": [{"role": "user", "content": "hi"}]}"#));
    }

    #[test]
    fn field_messages() {
        let r = ok(r#"{"model": "m", "messages": [
            {"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"}, {"role": "tool", "content": "t", "tool_call_id": "c"}]}"#);
        let roles: Vec<Role> = r.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, [Role::System, Role::User, Role::Assistant, Role::Tool]);
        let texts: Vec<String> = r.messages.iter().map(|m| text(&m.content)).collect();
        assert_eq!(texts, ["s", "u", "a", "t"]);
        assert_400(&bad(r#"{"model": "m"}"#));
        assert_400(&bad(r#"{"model": "m", "messages": []}"#));
        assert_400(&bad(r#"{"model": "m", "messages": {"role": "user"}}"#));
        assert_400(&bad(r#"{"model": "m", "messages": ["hi"]}"#));
    }

    #[test]
    fn message_role_is_one_of_four() {
        assert_400(&bad(&msg(r#"{"role": "developer", "content": "x"}"#)));
        assert_400(&bad(&msg(r#"{"role": "function", "content": "x"}"#)));
        assert_400(&bad(&msg(r#"{"content": "x"}"#)));
        assert_400(&bad(&msg(r#"{"role": 3, "content": "x"}"#)));
    }

    #[test]
    fn roles_content_forms_and_ids_come_through_in_the_renderers_types() {
        let r = ok(&msg(
            r#"{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
               {"role": "assistant", "content": null, "reasoning": "why", "tool_calls": [
                   {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"k\": 1}"}}]},
               {"role": "tool", "content": "", "tool_call_id": "c1"}"#,
        ));
        let m = &r.messages;
        let roles: Vec<Role> = m.iter().map(|x| x.role).collect();
        assert_eq!(roles, [Role::System, Role::User, Role::Assistant, Role::Tool]);
        assert_eq!(m[0].content, Content::Text("s".into()));
        assert_eq!(m[1].content, Content::Parts(vec![Part::Text("a".into()), Part::Text("b".into())]));
        assert_eq!(m[2].content, Content::None);
        assert_eq!(m[2].reasoning.as_deref(), Some("why"));
        assert_eq!(m[2].tool_calls.len(), 1);
        assert_eq!((m[2].tool_calls[0].id.as_deref(), m[2].tool_calls[0].name.as_str()), (Some("c1"), "f"));
        assert!(matches!(&m[2].tool_calls[0].arguments, JVal::Obj(p) if p.len() == 1));
        assert_eq!(m[3].content, Content::Text(String::new()));
        assert_eq!(m[3].tool_call_id.as_deref(), Some("c1"));
        assert!(m.iter().all(|x| x.name.is_none()));
    }

    #[test]
    fn field_content_string_array_and_null() {
        let r = ok(&msg(r#"{"role": "user", "content": "plain é text"}"#));
        assert_eq!(r.messages[0].content, Content::Text("plain \u{e9} text".into()));

        let r = ok(&msg(r#"{"role": "user", "content": [{"type": "text", "text": "ab"}, {"type": "text", "text": "cd"}]}"#));
        assert_eq!(r.messages[0].content, Content::Parts(vec![Part::Text("ab".into()), Part::Text("cd".into())]));
        assert_eq!(text(&r.messages[0].content), "abcd");

        let r = ok(&msg(r#"{"role": "user", "content": []}"#));
        assert_eq!(r.messages[0].content, Content::Parts(vec![]));

        assert_eq!(ok(&msg(r#"{"role": "assistant", "content": null}"#)).messages[0].content, Content::None);
        assert_eq!(ok(&msg(r#"{"role": "assistant"}"#)).messages[0].content, Content::None);
        assert_eq!(text(&Content::None), "");
    }

    #[test]
    fn content_array_parts_must_be_text_parts() {
        assert_400(&bad(&msg(r#"{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}"#)));
        // a non-text part is refused on its type, even when it also carries a `text` member
        assert_400(&bad(&msg(r#"{"role": "user", "content": [{"type": "image_url", "text": "x"}]}"#)));
        assert_400(&bad(&msg(r#"{"role": "user", "content": [{"text": "no type"}]}"#)));
        assert_400(&bad(&msg(r#"{"role": "user", "content": [{"type": "text"}]}"#)));
        assert_400(&bad(&msg(r#"{"role": "user", "content": ["bare string"]}"#)));
        assert_400(&bad(&msg(r#"{"role": "user", "content": 5}"#)));
        assert_400(&bad(&msg(r#"{"role": "user", "content": {"type": "text", "text": "x"}}"#)));
    }

    #[test]
    fn stop_and_a_non_auto_tool_choice_are_noted_as_ignored() {
        let ig = |extra: &str| ok(&format!(r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}]{extra}}}"#)).ignored;
        assert_eq!(ig(""), IgnoredFields::default());
        assert_eq!(ig(r#","stop":null,"tool_choice":null"#), IgnoredFields::default());
        assert_eq!(ig(r#","stop":[],"tool_choice":"auto""#), IgnoredFields::default(), "nothing to ignore");
        assert_eq!(ig(r#","stop":"""#), IgnoredFields::default());
        assert!(ig(r#","stop":"END""#).stop);
        assert!(ig(r#","stop":["a","b"]"#).stop);
        assert_eq!(ig(r#","tool_choice":"none""#).tool_choice.as_deref(), Some("none"));
        assert_eq!(ig(r#","tool_choice":"required""#).tool_choice.as_deref(), Some("required"));
        assert_eq!(ig(r#","tool_choice":{"type":"function","function":{"name":"get_time"}}"#).tool_choice.as_deref(), Some("function:get_time"));
        assert_eq!(ig(r#","tool_choice":{"type":"x"}"#).tool_choice.as_deref(), Some("object"));
    }

    #[test]
    fn field_reasoning_content_and_reasoning_alias() {
        let r = ok(&msg(r#"{"role": "assistant", "content": "a", "reasoning_content": "thought"}"#));
        assert_eq!(r.messages[0].reasoning.as_deref(), Some("thought"));
        let r = ok(&msg(r#"{"role": "assistant", "content": "a", "reasoning": "alias"}"#));
        assert_eq!(r.messages[0].reasoning.as_deref(), Some("alias"));
        // reasoning_content wins when both are present
        let r = ok(&msg(r#"{"role": "assistant", "content": "a", "reasoning": "alias", "reasoning_content": "first"}"#));
        assert_eq!(r.messages[0].reasoning.as_deref(), Some("first"));
        // null reasoning_content falls through to reasoning
        let r = ok(&msg(r#"{"role": "assistant", "content": "a", "reasoning_content": null, "reasoning": "alias"}"#));
        assert_eq!(r.messages[0].reasoning.as_deref(), Some("alias"));
        assert_eq!(ok(&msg(r#"{"role": "assistant", "content": "a"}"#)).messages[0].reasoning, None);
        assert_400(&bad(&msg(r#"{"role": "assistant", "content": "a", "reasoning_content": 4}"#)));
    }

    #[test]
    fn field_tool_calls() {
        let r = ok(&msg(
            r#"{"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"/a\", \"n\": 2}"}},
                {"id": "call_2", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]}"#,
        ));
        let tcs = &r.messages[0].tool_calls;
        assert_eq!(tcs.len(), 2);
        assert_eq!((tcs[0].id.as_deref(), tcs[0].name.as_str()), (Some("call_1"), "read_file"));
        assert_eq!(tcs[0].arguments.get("path").and_then(JVal::as_str), Some("/a"));
        assert_eq!(tcs[0].arguments.get("n").and_then(JVal::as_u64), Some(2));
        assert_eq!((tcs[1].id.as_deref(), tcs[1].name.as_str()), (Some("call_2"), "ls"));
        assert!(matches!(&tcs[1].arguments, JVal::Obj(v) if v.is_empty()));
        // absent or null tool_calls is an empty list
        assert!(ok(&msg(r#"{"role": "assistant", "content": "a"}"#)).messages[0].tool_calls.is_empty());
        assert!(ok(&msg(r#"{"role": "assistant", "content": "a", "tool_calls": null}"#)).messages[0].tool_calls.is_empty());
        assert!(ok(&msg(r#"{"role": "assistant", "content": "a", "tool_calls": []}"#)).messages[0].tool_calls.is_empty());
    }

    #[test]
    fn tool_call_shape_errors() {
        let call = |c: &str| msg(&format!(r#"{{"role": "assistant", "content": null, "tool_calls": [{c}]}}"#));
        assert_400(&bad(&call(r#"{"type": "function", "function": {"name": "f", "arguments": "{}"}}"#))); // no id
        assert_400(&bad(&call(r#"{"id": "c", "type": "function"}"#))); // no function
        assert_400(&bad(&call(r#"{"id": "c", "type": "function", "function": {"arguments": "{}"}}"#))); // no name
        assert_400(&bad(&call(r#"{"id": "c", "type": "function", "function": {"name": "f"}}"#))); // no arguments
        assert_400(&bad(&call(r#"{"id": "c", "type": "custom", "function": {"name": "f", "arguments": "{}"}}"#)));
        assert_400(&bad(&call(r#""not an object""#)));
        assert_400(&bad(&msg(r#"{"role": "assistant", "content": null, "tool_calls": {"id": "c"}}"#)));
        // type may be omitted
        assert_eq!(ok(&call(r#"{"id": "c", "function": {"name": "f", "arguments": "{}"}}"#)).messages[0].tool_calls.len(), 1);
    }

    #[test]
    fn tool_arguments_that_are_not_a_json_object_are_a_400() {
        let call = |args: &str| {
            msg(&format!(
                r#"{{"role": "assistant", "content": null, "tool_calls": [{{"id": "c", "type": "function", "function": {{"name": "f", "arguments": {args}}}}}]}}"#
            ))
        };
        for args in [
            r#""not json""#,
            r#""{\"a\": ""#,         // truncated
            r#""{\"a\": 1} trailing""#,
            r#""[1, 2]""#,           // valid JSON, not an object
            r#""\"str\"""#,
            r#""null""#,
            r#""3""#,
        ] {
            let e = bad(&call(args));
            assert_400(&e);
            assert!(e.message.contains("arguments"), "{}", e.message);
        }
        // not a string at all: the OpenAI wire form is always a string
        assert_400(&bad(&call(r#"{"a": 1}"#)));
        assert_400(&bad(&call("null")));
    }

    #[test]
    fn an_empty_arguments_string_is_an_empty_object() {
        // T:106 replaces a falsy `arguments` with {}; only the empty string is falsy (a blank one is not, and is no JSON)
        let r = ok(&msg(r#"{"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": ""}}]}"#));
        let tc = &r.messages[0].tool_calls[0];
        assert!(matches!(&tc.arguments, JVal::Obj(p) if p.is_empty()));
        assert_400(&bad(&msg(r#"{"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": " "}}]}"#)));
    }

    #[test]
    fn tool_arguments_keep_key_order() {
        let r = ok(&msg(
            r#"{"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function",
                "function": {"name": "f", "arguments": "{ \"z\": 1,  \"a\": {\"k\": [1, 2]} }"}}]}"#,
        ));
        let tc = &r.messages[0].tool_calls[0];
        match &tc.arguments {
            JVal::Obj(p) => assert_eq!(p.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["z", "a"]),
            _ => panic!(),
        }
    }

    #[test]
    fn field_tool_call_id() {
        let r = ok(&msg(r#"{"role": "tool", "content": "out", "tool_call_id": "call_9"}"#));
        assert_eq!(r.messages[0].tool_call_id.as_deref(), Some("call_9"));
        assert_eq!(ok(&msg(r#"{"role": "tool", "content": "out"}"#)).messages[0].tool_call_id, None);
        assert_eq!(ok(&msg(r#"{"role": "tool", "content": "out", "tool_call_id": null}"#)).messages[0].tool_call_id, None);
        assert_400(&bad(&msg(r#"{"role": "tool", "content": "out", "tool_call_id": 9}"#)));
    }

    #[test]
    fn field_tools_map_from_the_nested_and_the_bare_form() {
        let r = ok(&with(
            r#""tools": [
                {"type": "function", "function": {"name": "a", "description": "da", "parameters": {"z": 1, "b": {"type": "object"}}}},
                {"name": "b", "parameters": null},
                {"type": "function", "function": {"name": "c", "description": null}}]"#,
        ));
        let tools = &r.tools;
        assert_eq!(tools.len(), 3);
        assert_eq!((tools[0].kind.as_deref(), tools[0].name.as_str(), tools[0].description.as_deref()), (Some("function"), "a", Some("da")));
        // the key order of the parameters is kept for the renderer
        match &tools[0].parameters {
            Some(JVal::Obj(p)) => assert_eq!(p.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["z", "b"]),
            other => panic!("{other:?}"),
        }
        assert_eq!((tools[1].kind.as_deref(), tools[1].name.as_str()), (None, "b"));
        assert!(tools[1].parameters.is_none() && tools[1].description.is_none());
        assert_eq!(tools[2].description, None);
        assert!(ok(&with(r#""x": 1"#)).tools.is_empty());
        assert!(ok(&with(r#""tools": null"#)).tools.is_empty());
        assert!(ok(&with(r#""tools": []"#)).tools.is_empty(), "an empty array declares nothing");
        assert_400(&bad(&with(r#""tools": {"type": "function"}"#)));
        assert_400(&bad(&with(r#""tools": ["f"]"#)));
    }

    #[test]
    fn a_malformed_tool_is_a_400_that_names_it() {
        for tools in [
            r#"[{"type": "function", "function": {"description": "no name"}}]"#,
            r#"[{"type": "function", "function": {"name": 7}}]"#,
            r#"[{"type": "function", "function": "f"}]"#,
            r#"[{"type": "function", "function": {"name": "f", "description": 3}}]"#,
            r#"[{"type": 3, "function": {"name": "f"}}]"#,
        ] {
            let e = bad(&with(&format!(r#""tools": {tools}"#)));
            assert_400(&e);
            assert!(e.message.starts_with("tools[0]"), "{}", e.message);
        }
        // a bad tool does not hide a bad field that comes with it
        assert!(bad(&with(r#""tools": [{"description": "no name"}], "temperature": "hot""#)).message.starts_with("temperature"));
    }

    #[test]
    fn field_stream() {
        assert!(!ok(&with(r#""x": 1"#)).stream);
        assert!(ok(&with(r#""stream": true"#)).stream);
        assert!(!ok(&with(r#""stream": false"#)).stream);
        assert!(!ok(&with(r#""stream": null"#)).stream);
        assert_400(&bad(&with(r#""stream": "yes""#)));
        assert_400(&bad(&with(r#""stream": 1"#)));
    }

    #[test]
    fn field_stream_options_include_usage() {
        assert!(!ok(&with(r#""x": 1"#)).stream_options.include_usage);
        assert!(ok(&with(r#""stream_options": {"include_usage": true}"#)).stream_options.include_usage);
        assert!(!ok(&with(r#""stream_options": {"include_usage": false}"#)).stream_options.include_usage);
        assert!(!ok(&with(r#""stream_options": {}"#)).stream_options.include_usage);
        assert!(!ok(&with(r#""stream_options": null"#)).stream_options.include_usage);
        // other stream_options members are ignored
        assert!(ok(&with(r#""stream_options": {"continuous_usage_stats": 1, "include_usage": true}"#)).stream_options.include_usage);
        assert_400(&bad(&with(r#""stream_options": {"include_usage": "yes"}"#)));
        assert_400(&bad(&with(r#""stream_options": true"#)));
    }

    #[test]
    fn field_max_tokens() {
        assert_eq!(ok(&with(r#""max_tokens": 16384"#)).max_tokens, Some(16384));
        assert_eq!(ok(&with(r#""max_tokens": 0"#)).max_tokens, Some(0));
        assert_eq!(ok(&with(r#""max_tokens": 4096.0"#)).max_tokens, Some(4096));
        assert_eq!(ok(&with(r#""max_tokens": null"#)).max_tokens, None);
        assert_eq!(ok(&with(r#""x": 1"#)).max_tokens, None);
        assert_400(&bad(&with(r#""max_tokens": -1"#)));
        assert_400(&bad(&with(r#""max_tokens": 1.5"#)));
        assert_400(&bad(&with(r#""max_tokens": "100""#)));
        assert_400(&bad(&with(r#""max_tokens": 1e300"#)));
    }

    #[test]
    fn max_completion_tokens_is_preferred_over_max_tokens() {
        assert_eq!(ok(&with(r#""max_completion_tokens": 7"#)).max_tokens, Some(7));
        assert_eq!(ok(&with(r#""max_completion_tokens": 7, "max_tokens": 9"#)).max_tokens, Some(7));
        assert_eq!(ok(&with(r#""max_tokens": 9, "max_completion_tokens": 7"#)).max_tokens, Some(7));
        assert_eq!(ok(&with(r#""max_completion_tokens": 0, "max_tokens": 9"#)).max_tokens, Some(0));
        // null is absent: it falls through to max_tokens
        assert_eq!(ok(&with(r#""max_completion_tokens": null, "max_tokens": 9"#)).max_tokens, Some(9));
        assert_eq!(ok(&with(r#""max_completion_tokens": null"#)).max_tokens, None);
        assert_400(&bad(&with(r#""max_completion_tokens": -1"#)));
        assert_400(&bad(&with(r#""max_completion_tokens": "7""#)));
    }

    #[test]
    fn a_repeated_top_level_key_reads_as_its_last_value_as_python_does() {
        let r = ok(r#"{"model": "first", "messages": [{"role": "user", "content": "a", "content": "b"}], "model": "last",
            "max_tokens": 1, "max_tokens": 2, "stream": true, "stream": false}"#);
        assert_eq!(r.model, "last");
        assert_eq!(text(&r.messages[0].content), "b");
        assert_eq!(r.max_tokens, Some(2));
        assert!(!r.stream);
    }

    #[test]
    fn field_temperature() {
        assert_eq!(ok(&with(r#""temperature": 0.7"#)).temperature, Some(0.7));
        assert_eq!(ok(&with(r#""temperature": 0"#)).temperature, Some(0.0));
        assert_eq!(ok(&with(r#""temperature": 1e0"#)).temperature, Some(1.0));
        assert_eq!(ok(&with(r#""temperature": null"#)).temperature, None);
        assert_eq!(ok(&with(r#""x": 1"#)).temperature, None);
        assert_400(&bad(&with(r#""temperature": "hot""#)));
        assert_400(&bad(&with(r#""temperature": 1e999"#))); // not finite
    }

    #[test]
    fn field_top_p() {
        assert_eq!(ok(&with(r#""top_p": 0.8"#)).top_p, Some(0.8));
        assert_eq!(ok(&with(r#""top_p": null"#)).top_p, None);
        assert_eq!(ok(&with(r#""x": 1"#)).top_p, None);
        assert_400(&bad(&with(r#""top_p": true"#)));
    }

    #[test]
    fn field_top_k() {
        assert_eq!(ok(&with(r#""top_k": 20"#)).top_k, Some(20));
        assert_eq!(ok(&with(r#""top_k": 0"#)).top_k, Some(0));
        assert_eq!(ok(&with(r#""top_k": null"#)).top_k, None);
        assert_eq!(ok(&with(r#""x": 1"#)).top_k, None);
        assert_400(&bad(&with(r#""top_k": -5"#)));
        assert_400(&bad(&with(r#""top_k": 2.5"#)));
        assert_400(&bad(&with(r#""top_k": "20""#)));
    }

    #[test]
    fn field_seed() {
        assert_eq!(ok(&with(r#""seed": 42"#)).seed, Some(42));
        assert_eq!(ok(&with(r#""seed": -7"#)).seed, Some(-7));
        assert_eq!(ok(&with(r#""seed": 4294967295"#)).seed, Some(4_294_967_295));
        assert_eq!(ok(&with(r#""seed": null"#)).seed, None);
        assert_eq!(ok(&with(r#""x": 1"#)).seed, None);
        assert_400(&bad(&with(r#""seed": 1.5"#)));
        assert_400(&bad(&with(r#""seed": "7""#)));
        // above 2^53 an f64 no longer names one integer: the int text is checked as written
        assert_400(&bad(&with(r#""seed": 18446744073709551615"#)));
        assert_eq!(ok(&with(r#""seed": 9007199254740992"#)).seed, Some(9_007_199_254_740_992));
        assert_400(&bad(&with(r#""seed": 9007199254740993"#))); // would round to ...992 as an f64
        assert_eq!(ok(&with(r#""seed": -9007199254740992"#)).seed, Some(-9_007_199_254_740_992));
        assert_400(&bad(&with(r#""seed": -9007199254740993"#)));
        assert_400(&bad(&with(&format!(r#""seed": {}"#, "9".repeat(60))))); // past i128
        // a float lexeme with a whole value in range is still an integer
        assert_eq!(ok(&with(r#""seed": 7.0"#)).seed, Some(7));
        assert_eq!(ok(&with(r#""seed": 1e3"#)).seed, Some(1000));
    }

    #[test]
    fn field_reasoning_effort_top_level_and_nested() {
        assert_eq!(ok(&with(r#""reasoning_effort": "high""#)).reasoning_effort.as_deref(), Some("high"));
        assert_eq!(ok(&with(r#""reasoning": {"effort": "low"}"#)).reasoning_effort.as_deref(), Some("low"));
        // top-level wins when both are present
        assert_eq!(
            ok(&with(r#""reasoning": {"effort": "low"}, "reasoning_effort": "medium""#)).reasoning_effort.as_deref(),
            Some("medium")
        );
        // a null top-level falls through to the nested one
        assert_eq!(
            ok(&with(r#""reasoning_effort": null, "reasoning": {"effort": "low"}"#)).reasoning_effort.as_deref(),
            Some("low")
        );
        assert_eq!(ok(&with(r#""x": 1"#)).reasoning_effort, None);
        assert_eq!(ok(&with(r#""reasoning": {}"#)).reasoning_effort, None);
        assert_eq!(ok(&with(r#""reasoning": null"#)).reasoning_effort, None);
        assert_400(&bad(&with(r#""reasoning_effort": 3"#)));
        assert_400(&bad(&with(r#""reasoning": {"effort": 3}"#)));
        assert_400(&bad(&with(r#""reasoning": "high""#)));
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let r = ok(
            r#"{"model": "m", "n": 3, "logprobs": true, "tool_choice": "auto", "user": "u", "metadata": {"a": [1, {"b": null}]},
                "messages": [{"role": "user", "content": "hi", "name": "bob", "cache_control": {"type": "ephemeral"}}]}"#,
        );
        assert_eq!(r.messages.len(), 1);
        assert_eq!(text(&r.messages[0].content), "hi");
        // T ignores `name` on a user or system message, so it is not read there, whatever its type
        assert_eq!(r.messages[0].name, None);
        let r = ok(r#"{"model": "m", "messages": [{"role": "system", "content": "s", "name": 7}, {"role": "user", "content": "u", "name": ["x"]}]}"#);
        assert!(r.messages.iter().all(|m| m.name.is_none()));
    }

    #[test]
    fn field_name_on_assistant_and_tool_messages() {
        let r = ok(r#"{"model": "m", "messages": [
            {"role": "assistant", "content": "a", "name": "bot"},
            {"role": "tool", "content": "t", "tool_call_id": "c", "name": "read_file"},
            {"role": "tool", "content": "t", "name": null},
            {"role": "assistant", "content": "a", "name": ""},
            {"role": "assistant", "content": "a"}]}"#);
        let names: Vec<Option<&str>> = r.messages.iter().map(|m| m.name.as_deref()).collect();
        assert_eq!(names, [Some("bot"), Some("read_file"), None, Some(""), None]);
        assert_400(&bad(&msg(r#"{"role": "assistant", "content": "a", "name": 5}"#)));
        assert_400(&bad(&msg(r#"{"role": "tool", "content": "a", "name": {"a": 1}}"#)));
    }

    #[test]
    fn a_minimal_request_has_the_documented_defaults() {
        let r = ok(&msg(r#"{"role": "user", "content": "hi"}"#));
        assert!(!r.stream && !r.stream_options.include_usage);
        assert!(r.tools.is_empty() && r.max_tokens.is_none() && r.temperature.is_none() && r.top_p.is_none());
        assert!(r.top_k.is_none() && r.seed.is_none() && r.reasoning_effort.is_none());
    }

    // ------------------------------------------------------------------------------------------ body-level errors

    #[test]
    fn malformed_bodies_are_a_400() {
        for b in ["", "   ", "not json", "{", r#"{"model": "m", "messages": [}"#, "[]", "null", r#""str""#, "42"] {
            assert_400(&bad(b));
        }
        assert_400(&bad(r#"{"model": "m", "messages": [{"role": "user", "content": "hi"}]} trailing"#));
    }

    #[test]
    fn invalid_utf8_is_a_400_not_lossy_text() {
        let mut body = br#"{"model": "m", "messages": [{"role": "user", "content": "a"#.to_vec();
        body.extend_from_slice(&[0xff, 0xfe]);
        body.extend_from_slice(br#"b"}]}"#);
        let e = parse_chat_request(&body).unwrap_err();
        assert_400(&e);
        assert!(e.message.to_lowercase().contains("utf-8"), "{}", e.message);
    }

    /// `body` padded with trailing spaces to exactly `len` bytes.
    fn padded(body: &str, len: usize) -> Vec<u8> {
        let mut v = body.as_bytes().to_vec();
        assert!(v.len() <= len);
        v.resize(len, b' ');
        v
    }

    #[test]
    fn a_body_over_8_mib_is_a_413() {
        let big = padded(&with(r#""x": 1"#), 9 * 1024 * 1024);
        let e = parse_chat_request(&big).unwrap_err();
        assert_eq!((e.status, e.error_type), (413, "invalid_request_error"), "{e}");
        assert_eq!(e, ApiError::payload_too_large(big.len()));
    }

    #[test]
    fn the_size_check_comes_before_utf8_and_json() {
        // 9 MiB of 0xff is neither UTF-8 nor JSON; the answer is still 413
        let e = parse_chat_request(&vec![0xffu8; 9 * 1024 * 1024]).unwrap_err();
        assert_eq!(e.status, 413);
    }

    #[test]
    fn a_body_of_exactly_8_mib_is_accepted_and_one_byte_more_is_not() {
        let at = padded(&with(r#""x": 1"#), MAX_BODY_BYTES);
        assert_eq!(at.len(), MAX_BODY_BYTES);
        assert_eq!(parse_chat_request(&at).unwrap().messages.len(), 1);
        let over = padded(&with(r#""x": 1"#), MAX_BODY_BYTES + 1);
        assert_eq!(parse_chat_request(&over).unwrap_err().status, 413);
    }

    #[test]
    fn api_error_displays_status_type_and_message() {
        let e = ApiError::invalid_request("boom");
        assert_eq!(e.to_string(), "400 invalid_request_error: boom");
    }
}
