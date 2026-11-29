// SPDX-License-Identifier: GPL-3.0-or-later
//! The one mapping from a parsed request (`request::ChatRequest`, gj36.2.2) onto the renderer's input
//! (`render::Message`, `ToolSpec`, `Effort`, gj36.2.3).
//!
//! The two modules were written apart. Where they disagree, the request layer decides what a client may
//! send and the renderer decides what T accepts:
//!
//! * Request layer, kept: an image or audio content part is a 400 (`request.rs` only reads text parts), so
//!   `render::Part::Image` is unreachable from HTTP for now. A numeric `reasoning_effort` is a 400 too, so
//!   `Effort::Value` is never produced; only `Effort::Named` is.
//! * Renderer, kept: an unknown effort name, and every other refusal T raises, comes back as
//!   `RenderError` from `render_chat` and is a 400 here (`render_prompt`).
//! * A message `name` is read on assistant and tool messages (`request::Message::name`) and passed through as
//!   `render::Message::name`; T uses it only for a tool or assistant header and refuses an assistant `name` that
//!   differs from one of its tool calls, which comes back as a 400 here.
//!
//! Tool declarations arrive as raw JSON (`ChatRequest::tools`); this module reads them the way the G1a
//! reference mapper does: `{type, function: {name, description, parameters}}`, or the bare form with those
//! keys at the top level.

use super::render::{self, Content, Effort, Message, Part, Role, Segment, ToolCall, ToolSpec};
use super::request::{self, ApiError, ChatRequest};
use crate::multistream::JVal;
use crate::tokenizer::Tokenizer;

/// What `render::render_chat` takes: the messages, the tool declarations and the effort.
pub type RenderInput = (Vec<Message>, Vec<ToolSpec>, Option<Effort>);

/// Map a parsed request onto the renderer's input. Fails with a 400 only on a malformed tool declaration;
/// everything else the request parser already checked.
pub fn render_input(req: &ChatRequest) -> Result<RenderInput, ApiError> {
    render_input_with(req, None)
}

/// `render_input` with a server-default effort (the `--effort` flag of `serve-openai`). The request's own effort
/// (`reasoning_effort`, else `reasoning.effort`, already folded into `ChatRequest::reasoning_effort`) always wins;
/// the default applies only when the request carries none, as `Effort::Value`. With `None` the renderer's own
/// default (`render::DEFAULT_EFFORT`) applies, as before.
pub fn render_input_with(req: &ChatRequest, default_effort: Option<f64>) -> Result<RenderInput, ApiError> {
    let messages = req.messages.iter().map(message).collect();
    let tools = match &req.tools {
        None => Vec::new(),
        Some(ts) => ts.iter().enumerate().map(|(i, t)| tool(t, i)).collect::<Result<Vec<_>, _>>()?,
    };
    let effort = effective_effort(req.reasoning_effort.as_deref(), default_effort);
    Ok((messages, tools, effort))
}

/// The precedence rule: the request's effort when it has one, else the server default, else none (the renderer's
/// default). The one place the rule lives, so the flag can never override a client.
pub fn effective_effort(request: Option<&str>, default_effort: Option<f64>) -> Option<Effort> {
    match request {
        Some(name) => Some(Effort::Named(name.to_string())),
        None => default_effort.map(Effort::Value),
    }
}

/// The value of the `--effort` flag: a named level (`render::effort_value`) or a number in `[0, 0.99]`. Strict,
/// unlike the `run` command's lenient `effort_str`: a server that starts with a typo in its default is a mistake to
/// report at launch, not to render into every prompt.
pub fn parse_effort_flag(s: &str) -> Result<f64, String> {
    let t = render::py_strip(s);
    let v = match render::effort_value(t) {
        Some(v) => v,
        None => t.parse::<f64>().map_err(|_| format!("--effort {s:?}: not a level (none|minimal|low|medium|high|xhigh|max) or a number in [0, 0.99]"))?,
    };
    if v.is_nan() || !(0.0..=0.99).contains(&v) {
        return Err(format!("--effort {s:?}: the number must be in [0, 0.99]"));
    }
    Ok(v)
}

/// The prompt of a request as segments: text T emits (control literals are control tokens) and text from the
/// messages (never parsed for control literals). A refusal from T is a 400.
pub fn render_prompt_segments(req: &ChatRequest) -> Result<Vec<Segment>, ApiError> {
    render_prompt_segments_with(req, None)
}

/// `render_prompt_segments` with a server-default effort (`render_input_with`).
pub fn render_prompt_segments_with(req: &ChatRequest, default_effort: Option<f64>) -> Result<Vec<Segment>, ApiError> {
    let (messages, tools, effort) = render_input_with(req, default_effort)?;
    render::render_segments(&messages, &tools, effort.as_ref()).map_err(|e| ApiError::invalid_request(e.0))
}

/// `render_prompt_segments_with` and the number of leading segments that are the head of the prompt (the tool
/// declaration, `render::render_segments_head`).
pub fn render_prompt_segments_head_with(req: &ChatRequest, default_effort: Option<f64>) -> Result<(Vec<Segment>, usize), ApiError> {
    let (messages, tools, effort) = render_input_with(req, default_effort)?;
    render::render_segments_head(&messages, &tools, effort.as_ref()).map_err(|e| ApiError::invalid_request(e.0))
}

/// The prompt text for a request as one string, for text comparison; `render_prompt_segments` joined.
pub fn render_prompt(req: &ChatRequest) -> Result<String, ApiError> {
    render_prompt_segments(req).map(|s| render::segments_text(&s))
}

/// The token ids the server feeds the engine for a request: template segments with control tokens parsed,
/// message bodies as plain text (`render::tokenize_segments`).
pub fn prompt_tokens(tk: &Tokenizer, req: &ChatRequest) -> Result<Vec<u32>, ApiError> {
    prompt_tokens_with(tk, req, None)
}

/// `prompt_tokens` with a server-default effort (`render_input_with`).
pub fn prompt_tokens_with(tk: &Tokenizer, req: &ChatRequest, default_effort: Option<f64>) -> Result<Vec<u32>, ApiError> {
    render_prompt_segments_with(req, default_effort).map(|s| render::tokenize_segments(tk, &s))
}

/// `prompt_tokens_with` and the length in tokens of the head of the prompt: the first `n` ids are the tool declaration
/// which every conversation of a client that sends the same tools shares (bead eza3). The ids are those of
/// `prompt_tokens_with`.
pub fn prompt_tokens_head_with(tk: &Tokenizer, req: &ChatRequest, default_effort: Option<f64>) -> Result<(Vec<u32>, usize), ApiError> {
    let (segs, head) = render_prompt_segments_head_with(req, default_effort)?;
    Ok(render::tokenize_segments_head(tk, &segs, head))
}

fn role(r: request::Role) -> Role {
    match r {
        request::Role::System => Role::System,
        request::Role::User => Role::User,
        request::Role::Assistant => Role::Assistant,
        request::Role::Tool => Role::Tool,
    }
}

fn message(m: &request::Message) -> Message {
    let content = match &m.content {
        request::Content::Absent => Content::None,
        request::Content::Text(s) => Content::Text(s.clone()),
        request::Content::Parts(ps) => Content::Parts(ps.iter().map(|p| Part::Text(p.clone())).collect()),
    };
    let mut out = Message::new(role(m.role), content);
    out.reasoning = m.reasoning.clone();
    out.name = m.name.clone();
    out.tool_call_id = m.tool_call_id.clone();
    out.tool_calls = m
        .tool_calls
        .iter()
        .map(|tc| ToolCall { id: Some(tc.id.clone()), name: tc.name.clone(), arguments: tc.arguments.clone() })
        .collect();
    out
}

/// The member `key` of `obj`, with `null` treated as absent.
fn present<'a>(obj: &'a JVal, key: &str) -> Option<&'a JVal> {
    match obj.get(key) {
        None | Some(JVal::Null) => None,
        Some(v) => Some(v),
    }
}

fn opt_string(obj: &JVal, key: &str, at: &str) -> Result<Option<String>, ApiError> {
    match present(obj, key) {
        None => Ok(None),
        Some(JVal::Str(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ApiError::invalid_request(format!("{at}.{key}: must be a string"))),
    }
}

fn tool(t: &JVal, i: usize) -> Result<ToolSpec, ApiError> {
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
        kind: opt_string(t, "type", &at)?,
        name,
        description: opt_string(f, "description", &fat)?,
        parameters: present(f, "parameters").cloned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::request::parse_chat_request;

    fn req(extra: &str) -> ChatRequest {
        let body = format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "hi"}}]{extra}}}"#);
        parse_chat_request(body.as_bytes()).unwrap_or_else(|e| panic!("{e}\n{body}"))
    }

    fn msgs(m: &str) -> ChatRequest {
        let body = format!(r#"{{"model": "m", "messages": [{m}]}}"#);
        parse_chat_request(body.as_bytes()).unwrap_or_else(|e| panic!("{e}\n{body}"))
    }

    #[test]
    fn roles_content_forms_and_ids_map_one_to_one() {
        let r = msgs(
            r#"{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
               {"role": "assistant", "content": null, "reasoning": "why", "tool_calls": [
                   {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"k\": 1}"}}]},
               {"role": "tool", "content": "", "tool_call_id": "c1"}"#,
        );
        let (m, tools, effort) = render_input(&r).unwrap();
        assert!(tools.is_empty() && effort.is_none());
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
    fn name_reaches_the_renderer_and_the_headers() {
        let r = msgs(
            r#"{"role": "assistant", "content": "hi", "name": "bot"},
               {"role": "assistant", "content": null, "name": "f", "tool_calls": [
                   {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
               {"role": "tool", "content": "out", "tool_call_id": "c1", "name": "custom"},
               {"role": "user", "content": "u", "name": "ignored"}"#,
        );
        let (m, _, _) = render_input(&r).unwrap();
        assert_eq!(
            m.iter().map(|x| x.name.as_deref()).collect::<Vec<_>>(),
            [Some("bot"), Some("f"), Some("custom"), None]
        );
        let p = render_prompt(&r).unwrap();
        assert!(p.contains("<|message_model|>bot<|content_text|>hi<|end_message|>"), "{p}");
        assert!(p.contains("<|message_model|>f<|content_invoke_tool_json|>"), "{p}");
        // an explicit tool `name` wins over the name of the call that carries the id
        assert!(p.contains("<|message_tool|>custom<|content_text|>out<|end_message|>"), "{p}");
        assert!(p.contains("<|message_user|><|content_text|>u<|end_message|>"), "{p}");
    }

    #[test]
    fn an_assistant_name_that_differs_from_its_tool_call_is_a_400() {
        let r = msgs(
            r#"{"role": "assistant", "content": null, "name": "bot", "tool_calls": [
                   {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}"#,
        );
        let e = render_prompt(&r).unwrap_err();
        assert_eq!((e.status, e.error_type), (400, "invalid_request_error"));
        assert!(e.message.contains("assistant name bot does not match its tool call f"), "{}", e.message);
    }

    #[test]
    fn tools_map_from_the_nested_and_the_bare_form() {
        let r = req(
            r#", "tools": [
                {"type": "function", "function": {"name": "a", "description": "da", "parameters": {"type": "object"}}},
                {"name": "b", "parameters": null},
                {"type": "function", "function": {"name": "c", "description": null}}]"#,
        );
        let (_, tools, _) = render_input(&r).unwrap();
        assert_eq!(tools.len(), 3);
        assert_eq!((tools[0].kind.as_deref(), tools[0].name.as_str(), tools[0].description.as_deref()), (Some("function"), "a", Some("da")));
        assert!(matches!(&tools[0].parameters, Some(JVal::Obj(_))));
        assert_eq!((tools[1].kind.as_deref(), tools[1].name.as_str()), (None, "b"));
        assert!(tools[1].parameters.is_none() && tools[1].description.is_none());
        assert_eq!(tools[2].description, None);
        // an empty `tools` array declares nothing
        assert!(render_input(&req(r#", "tools": []"#)).unwrap().1.is_empty());
    }

    #[test]
    fn a_malformed_tool_is_a_400() {
        for tools in [
            r#"[{"type": "function", "function": {"description": "no name"}}]"#,
            r#"[{"type": "function", "function": {"name": 7}}]"#,
            r#"[{"type": "function", "function": "f"}]"#,
            r#"[{"type": "function", "function": {"name": "f", "description": 3}}]"#,
            r#"[{"type": 3, "function": {"name": "f"}}]"#,
        ] {
            let e = render_input(&req(&format!(r#", "tools": {tools}"#))).unwrap_err();
            assert_eq!((e.status, e.error_type), (400, "invalid_request_error"), "{tools}");
            assert!(e.message.starts_with("tools[0]"), "{}", e.message);
        }
    }

    #[test]
    fn effort_is_always_the_named_form() {
        let eff = |extra: &str| render_input(&req(extra)).unwrap().2;
        assert_eq!(eff(""), None);
        assert_eq!(eff(r#", "reasoning_effort": "low""#), Some(Effort::Named("low".into())));
        assert_eq!(eff(r#", "reasoning": {"effort": "max"}"#), Some(Effort::Named("max".into())));
    }

    #[test]
    fn a_refusal_from_t_is_a_400_with_its_message() {
        let e = render_prompt(&req(r#", "reasoning_effort": "bogus""#)).unwrap_err();
        assert_eq!((e.status, e.error_type), (400, "invalid_request_error"));
        assert!(e.message.contains("Unknown reasoning_effort: bogus"), "{}", e.message);
        // named levels are trimmed, as T does
        let p = render_prompt(&req(r#", "reasoning_effort": " high ""#)).unwrap();
        assert!(p.contains("Thinking effort level: 0.9<|end_message|>"));
    }

    #[test]
    fn the_request_layer_refuses_what_the_renderer_would_have_accepted() {
        // image part: render::Part::Image renders a placeholder, the request layer says 400
        let body = r#"{"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}"#;
        assert_eq!(parse_chat_request(body.as_bytes()).unwrap_err().status, 400);
        // numeric effort: render::Effort::Value is valid for T, the request layer says 400
        let body = r#"{"model": "m", "messages": [{"role": "user", "content": "x"}], "reasoning_effort": 0.5}"#;
        assert_eq!(parse_chat_request(body.as_bytes()).unwrap_err().status, 400);
    }

    // ---- the server-default effort (serve-openai --effort, gj36.2.14)

    #[test]
    fn the_request_effort_wins_over_the_server_default() {
        let with = |extra: &str| render_input_with(&req(extra), Some(0.5)).unwrap().2;
        // none in the request: the flag applies, as a number
        assert_eq!(with(""), Some(Effort::Value(0.5)));
        // top-level and nested request fields both beat the flag, and the top-level one beats the nested one
        assert_eq!(with(r#", "reasoning_effort": "low""#), Some(Effort::Named("low".into())));
        assert_eq!(with(r#", "reasoning": {"effort": "max"}"#), Some(Effort::Named("max".into())));
        assert_eq!(with(r#", "reasoning": {"effort": "max"}, "reasoning_effort": "none""#), Some(Effort::Named("none".into())));
        // no default: the renderer's own (None), unchanged from render_input
        assert_eq!(render_input_with(&req(""), None).unwrap().2, None);
    }

    #[test]
    fn the_default_reaches_the_rendered_prompt_and_the_request_field_overrides_it() {
        let text = |extra: &str| render_prompt_segments_with(&req(extra), Some(0.5)).map(|s| render::segments_text(&s)).unwrap();
        assert!(text("").contains("Thinking effort level: 0.5<|end_message|>"));
        assert!(text(r#", "reasoning_effort": "low""#).contains("Thinking effort level: 0.2<|end_message|>"));
        assert!(!text(r#", "reasoning_effort": "low""#).contains("0.5"));
        // the unparameterised entry points are the no-default case
        assert!(render_prompt(&req("")).unwrap().contains("Thinking effort level: 0.9<|end_message|>"));
    }

    #[test]
    fn the_effort_flag_takes_a_level_or_a_number_and_refuses_the_rest() {
        assert_eq!(parse_effort_flag("0.9"), Ok(0.9));
        assert_eq!(parse_effort_flag("high"), Ok(0.9));
        assert_eq!(parse_effort_flag(" low "), Ok(0.2));
        assert_eq!(parse_effort_flag("max"), Ok(0.99));
        assert_eq!(parse_effort_flag("0"), Ok(0.0));
        assert_eq!(parse_effort_flag("0.35"), Ok(0.35));
        for bad in ["1.0", "-0.1", "nan", "inf", "extreme", ""] {
            assert!(parse_effort_flag(bad).is_err(), "{bad:?} must be refused");
        }
    }
}
