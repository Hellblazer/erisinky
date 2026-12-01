// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! What `render` takes from a parsed request, and the token ids the engine feeds for it.

use super::render::{self, Effort, Segment};
use super::request::{ApiError, ChatRequest};
use crate::tokenizer::Tokenizer;

/// The effort the renderer is given: the request's own (`reasoning_effort`, else `reasoning.effort`, already folded
/// into `ChatRequest::reasoning_effort`) always wins, so the flag can never override a client; with none, the server
/// default (the `--effort` flag) as `Effort::Value`; with neither, `None` and the renderer's own default.
pub fn effort(req: &ChatRequest, default_effort: Option<f64>) -> Option<Effort> {
    match &req.reasoning_effort {
        Some(name) => Some(Effort::Named(name.clone())),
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

/// The prompt as segments (text T emits, where control literals are control tokens, and text from the messages, which
/// is never parsed for them) and how many leading segments are its head, the tool declaration (`render_segments_head`).
/// A refusal from T is a 400.
pub fn render_input(req: &ChatRequest, default_effort: Option<f64>) -> Result<(Vec<Segment>, usize), ApiError> {
    render::render_segments_head(&req.messages, &req.tools, effort(req, default_effort).as_ref()).map_err(|e| ApiError::invalid_request(e.0))
}

/// The token ids the server feeds the engine for a request, and the length in tokens of the head of the prompt: the
/// first `n` ids are the tool declaration which every conversation of a client that sends the same tools shares.
pub fn prompt_tokens(tk: &Tokenizer, req: &ChatRequest, default_effort: Option<f64>) -> Result<(Vec<u32>, usize), ApiError> {
    let (segs, head) = render_input(req, default_effort)?;
    Ok(render::tokenize_segments_head(tk, &segs, head))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::request::parse_chat_request;

    fn prompt_text(req: &ChatRequest, default_effort: Option<f64>) -> Result<String, ApiError> {
        render_input(req, default_effort).map(|(segs, _)| render::segments_text(&segs))
    }

    fn req(extra: &str) -> ChatRequest {
        let body = format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "hi"}}]{extra}}}"#);
        parse_chat_request(body.as_bytes()).unwrap_or_else(|e| panic!("{e}\n{body}"))
    }

    fn msgs(m: &str) -> ChatRequest {
        let body = format!(r#"{{"model": "m", "messages": [{m}]}}"#);
        parse_chat_request(body.as_bytes()).unwrap_or_else(|e| panic!("{e}\n{body}"))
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
        assert_eq!(
            r.messages.iter().map(|x| x.name.as_deref()).collect::<Vec<_>>(),
            [Some("bot"), Some("f"), Some("custom"), None]
        );
        let p = prompt_text(&r, None).unwrap();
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
        let e = prompt_text(&r, None).unwrap_err();
        assert_eq!((e.status, e.error_type), (400, "invalid_request_error"));
        assert!(e.message.contains("assistant name bot does not match its tool call f"), "{}", e.message);
    }

    #[test]
    fn effort_is_always_the_named_form() {
        let eff = |extra: &str| effort(&req(extra), None);
        assert_eq!(eff(""), None);
        assert_eq!(eff(r#", "reasoning_effort": "low""#), Some(Effort::Named("low".into())));
        assert_eq!(eff(r#", "reasoning": {"effort": "max"}"#), Some(Effort::Named("max".into())));
    }

    #[test]
    fn a_refusal_from_t_is_a_400_with_its_message() {
        let e = prompt_text(&req(r#", "reasoning_effort": "bogus""#), None).unwrap_err();
        assert_eq!((e.status, e.error_type), (400, "invalid_request_error"));
        assert!(e.message.contains("Unknown reasoning_effort: bogus"), "{}", e.message);
        // named levels are trimmed, as T does
        let p = prompt_text(&req(r#", "reasoning_effort": " high ""#), None).unwrap();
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

    // ---- the server-default effort (serve-openai --effort)

    #[test]
    fn the_request_effort_wins_over_the_server_default() {
        let with = |extra: &str| effort(&req(extra), Some(0.5));
        // none in the request: the flag applies, as a number
        assert_eq!(with(""), Some(Effort::Value(0.5)));
        // top-level and nested request fields both beat the flag, and the top-level one beats the nested one
        assert_eq!(with(r#", "reasoning_effort": "low""#), Some(Effort::Named("low".into())));
        assert_eq!(with(r#", "reasoning": {"effort": "max"}"#), Some(Effort::Named("max".into())));
        assert_eq!(with(r#", "reasoning": {"effort": "max"}, "reasoning_effort": "none""#), Some(Effort::Named("none".into())));
        // no default: the renderer's own (None), unchanged from render_input
        assert_eq!(effort(&req(""), None), None);
    }

    #[test]
    fn the_default_reaches_the_rendered_prompt_and_the_request_field_overrides_it() {
        let text = |extra: &str| prompt_text(&req(extra), Some(0.5)).unwrap();
        assert!(text("").contains("Thinking effort level: 0.5<|end_message|>"));
        assert!(text(r#", "reasoning_effort": "low""#).contains("Thinking effort level: 0.2<|end_message|>"));
        assert!(!text(r#", "reasoning_effort": "low""#).contains("0.5"));
        // the unparameterised entry points are the no-default case
        assert!(prompt_text(&req(""), None).unwrap().contains("Thinking effort level: 0.9<|end_message|>"));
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
