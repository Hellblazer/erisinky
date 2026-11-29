// SPDX-License-Identifier: GPL-3.0-or-later
//! The context-length guard (RDR-017 item 1, bead gj36.2.12, residual ht6q S3a).
//!
//! `Session::prefill` asserts `n_past + len < max_ctx` and `Engine::reserve` asserts `n <= max_ctx`; the release
//! profile is `panic = "abort"`, so a request that does not fit would kill the server. The guard runs twice:
//!
//! 1. On the connection thread, before any response byte: the prompt is rendered and tokenized there (through
//!    `PromptTokens`, which for the real `Tokenizer` is `convert::prompt_tokens`, so the counted length is the
//!    length the engine will prefill) and `check_fit(0, prompt_len, max_tokens, n_ctx)` decides. A failure is a
//!    plain `400 context_length_exceeded`, before the `200` and the SSE headers that the queue wait needs
//!    (`server.rs`), and the job is never queued.
//! 2. On the engine thread, immediately before prefill: `check_fit(n_past, new_tokens, max_tokens, max_ctx)` with
//!    the engine's real state (the committed tokens that prefix reuse keeps, a pending sampled token, the real
//!    `max_ctx`). The engine returns the `Err` from `generate`; the server turns it into an SSE error frame (the
//!    stream is already open) or a 400 body (plain reply). The engine never reaches the assert.
//!
//! The boundary, decided here: a request fits when `n_past + new_tokens + max(max_tokens, 1) <= max_ctx`, that
//! is, the prompt plus `max_tokens` may fill the context exactly and one more token is refused. That is OpenAI's
//! rule (`prompt + max_tokens > context` is an error), and it keeps both asserts out of reach:
//! - prefill needs `n_past + new_tokens < max_ctx`, which `... + 1 <= max_ctx` implies even for `max_tokens = 0`
//!   (the prompt of such a request still gets one sampled token out of prefill, so the floor of 1 is deliberate);
//! - decoding `max_tokens` tokens writes positions up to `prompt + max_tokens - 1`, so the largest `reserve` call
//!   is `prompt + max_tokens <= max_ctx`.
//!
//! `Session::generate` also stops on its own when `ctx_left()` runs low (two or three positions before the end),
//! so a request exactly at the limit can end up to two tokens short of `max_tokens`. That is a graceful stop
//! (the engine wiring, gj36.2.14, reports it as `finish_reason: length`), not an abort.
//!
//! # The budget when the client names none
//! A request with neither `max_tokens` nor `max_completion_tokens` has no output budget of its own. Its budget is
//! `min(default_max_tokens, room)`, where `room = max_ctx - prompt` is what the context has left after the prompt,
//! so a long prompt is served with whatever room remains instead of being refused for a budget the client never
//! asked for. Only a prompt that leaves no room for even one token (`prompt + 1 > max_ctx`) is a 400. This is the
//! same as OpenAI's behaviour with `max_tokens` absent: the output is limited by the context left.
//! A `max_tokens` the client did name is never clamped: `prompt + max_tokens > max_ctx` is a 400, as above.
//!
//! The clamp is applied twice, like the check: on the connection thread (`Prompt::for_request`, against the
//! server's context) and again on the engine thread (`Prompt::fit`, against the engine's real position and
//! context). `Prompt::clamp` carries which of the two kinds of budget the job has.

use super::request::{ApiError, ChatRequest};
use crate::tokenizer::Tokenizer;

/// What a job carries to the engine thread: the prompt already tokenized on the connection thread, and the output
/// budget the guard checked it against. `max_tokens` counts thinking tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    pub ids: Vec<u32>,
    /// The request's `max_tokens` when it named one; otherwise `min(server default, room left after the prompt)`.
    pub max_tokens: usize,
    /// True when the client named no budget: the engine may lower `max_tokens` to the room it has itself (`fit`).
    /// False when the client named one: it is checked as it stands and never lowered.
    pub clamp: bool,
    /// How many of the first `ids` are the head of the prompt, the tool declaration every conversation of a client that
    /// sends the same tools shares (bead eza3); 0 when the prompt has none or the source cannot tell. The prefix cache
    /// pins a snapshot at its end.
    pub head: usize,
}

impl Prompt {
    /// The connection thread's check, against the server's context `max_ctx` (module doc, "The budget when the
    /// client names none"). `default` is `ServerConfig::default_max_tokens`.
    pub fn for_request(req: &ChatRequest, ids: Vec<u32>, default: usize, max_ctx: usize) -> Result<Prompt, ApiError> {
        let mut p = Prompt { ids, max_tokens: 0, clamp: req.max_tokens.is_none(), head: 0 };
        p.max_tokens = match req.max_tokens {
            Some(m) => usize::try_from(m).unwrap_or(usize::MAX),
            None => default,
        };
        p.max_tokens = p.fit(0, p.ids.len(), max_ctx)?;
        Ok(p)
    }

    /// The same prompt with its head length set (`PromptTokens::tokens_with_head`). A head past the prompt is cut to it.
    pub fn with_head(mut self, head: usize) -> Prompt {
        self.head = head.min(self.ids.len());
        self
    }

    /// The engine's check, right before prefill: `n_past` tokens are in the context and `new_tokens` more are about
    /// to be fed (what prefix reuse leaves to prefill, not the whole prompt; `new_tokens` may be 0). Returns the
    /// budget to generate under. A client-named budget is returned unchanged or refused (`check_fit`); a defaulted
    /// one is lowered to the room left, and refused only when there is none (`room < 1`).
    pub fn fit(&self, n_past: usize, new_tokens: usize, max_ctx: usize) -> Result<usize, ApiError> {
        if !self.clamp {
            return check_fit(n_past, new_tokens, self.max_tokens, max_ctx).map(|()| self.max_tokens);
        }
        let prompt = n_past.checked_add(new_tokens);
        match prompt {
            Some(p) if p < max_ctx => Ok(self.max_tokens.min(max_ctx - p)),
            _ => Err(ApiError::context_length_exceeded(format!(
                "This model's maximum context length is {max_ctx} tokens. However, the prompt is {} tokens, which leaves no room \
                 for a reply. Reduce the length of the messages.",
                prompt.map_or_else(|| "more than usize::MAX".to_string(), |p| p.to_string()),
            ))),
        }
    }
}

/// Renders and tokenizes a request exactly as the engine will prefill it. The server calls it from many
/// connection threads at once through an `Arc`, so an implementation is read-only.
pub trait PromptTokens: Send + Sync {
    fn tokens(&self, req: &ChatRequest) -> Result<Vec<u32>, ApiError>;

    /// `tokens`, and how many of the leading ids are the head of the prompt (`Prompt::head`). The default knows no
    /// head: 0.
    fn tokens_with_head(&self, req: &ChatRequest) -> Result<(Vec<u32>, usize), ApiError> {
        self.tokens(req).map(|ids| (ids, 0))
    }
}

/// The real tokenizer: `convert::prompt_tokens`, template segments with control tokens parsed and message bodies
/// as plain text (Decision 11).
impl PromptTokens for Tokenizer {
    fn tokens(&self, req: &ChatRequest) -> Result<Vec<u32>, ApiError> {
        super::convert::prompt_tokens(self, req)
    }

    fn tokens_with_head(&self, req: &ChatRequest) -> Result<(Vec<u32>, usize), ApiError> {
        super::convert::prompt_tokens_head_with(self, req, None)
    }
}

// `Tokenizer` is plain data (`Vec`, `HashMap`, arrays, `u32`), so one `Arc<Tokenizer>` is shared by every
// connection thread. This line fails the build if a field ever stops being `Send + Sync`.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Tokenizer>();
};

/// A stand-in for tests without a vocab: the real renderer (`convert::render_prompt`, so a refusal from T is a
/// refusal here too), then one token id per byte of the rendered text.
#[derive(Debug, Default, Clone, Copy)]
pub struct ByteTokens;

impl PromptTokens for ByteTokens {
    fn tokens(&self, req: &ChatRequest) -> Result<Vec<u32>, ApiError> {
        super::convert::render_prompt(req).map(|s| (0..s.len() as u32).collect())
    }

    fn tokens_with_head(&self, req: &ChatRequest) -> Result<(Vec<u32>, usize), ApiError> {
        let (segs, head) = super::convert::render_prompt_segments_head_with(req, None)?;
        let n = super::render::segments_text(&segs).len();
        Ok(((0..n as u32).collect(), super::render::segments_text(&segs[..head]).len()))
    }
}

/// Does `new_tokens` more prompt tokens after `n_past` committed ones, plus a budget of `max_tokens` output
/// tokens, fit in `max_ctx`? See the module doc for the boundary. `n_past` includes any pending sampled token.
pub fn check_fit(n_past: usize, new_tokens: usize, max_tokens: usize, max_ctx: usize) -> Result<(), ApiError> {
    let prompt = n_past.checked_add(new_tokens);
    let need = prompt.and_then(|p| p.checked_add(max_tokens.max(1)));
    match need {
        Some(n) if n <= max_ctx => Ok(()),
        _ => Err(ApiError::context_length_exceeded(format!(
            "This model's maximum context length is {max_ctx} tokens. However, you requested {max_tokens} output tokens and the \
             prompt is {} tokens. Reduce the length of the messages or max_tokens.",
            prompt.map_or_else(|| "more than usize::MAX".to_string(), |p| p.to_string()),
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::request::parse_chat_request;

    fn req(extra: &str) -> ChatRequest {
        let body = format!(r#"{{"model": "m", "messages": [{{"role": "user", "content": "hi"}}]{extra}}}"#);
        parse_chat_request(body.as_bytes()).unwrap()
    }

    #[test]
    fn the_prompt_and_the_budget_may_fill_the_context_exactly_and_one_more_is_refused() {
        assert!(check_fit(0, 100, 28, 128).is_ok());
        let e = check_fit(0, 100, 29, 128).unwrap_err();
        assert_eq!((e.status, e.error_type, e.code), (400, "invalid_request_error", Some("context_length_exceeded")));
        assert!(e.message.contains("maximum context length is 128"), "{}", e.message);
        assert!(e.message.contains("100") && e.message.contains("29"), "{}", e.message);
    }

    #[test]
    fn a_zero_budget_still_needs_room_for_the_one_token_prefill_returns() {
        // prefill asserts n_past + len < max_ctx: a prompt of exactly max_ctx tokens would abort even with max_tokens 0
        assert!(check_fit(0, 127, 0, 128).is_ok());
        assert!(check_fit(0, 128, 0, 128).is_err());
        assert!(check_fit(0, 128, 1, 128).is_err());
    }

    #[test]
    fn committed_tokens_count_against_the_context() {
        assert!(check_fit(30, 70, 28, 128).is_ok());
        assert!(check_fit(30, 70, 29, 128).is_err());
        assert!(check_fit(31, 70, 28, 128).is_err());
        // nothing new to prefill still has to leave room to generate
        assert!(check_fit(128, 0, 1, 128).is_err());
        assert!(check_fit(100, 0, 28, 128).is_ok());
    }

    #[test]
    fn sums_that_would_overflow_usize_are_refusals_not_wraparound() {
        assert!(check_fit(0, 10, usize::MAX, 128).is_err());
        assert!(check_fit(usize::MAX, 10, 10, 128).is_err());
        assert!(check_fit(0, usize::MAX, 0, usize::MAX).is_err());
    }

    fn prompt_of(extra: &str, len: usize, default: usize, max_ctx: usize) -> Result<Prompt, ApiError> {
        Prompt::for_request(&req(extra), vec![0; len], default, max_ctx)
    }

    #[test]
    fn a_client_named_budget_is_kept_and_checked_as_it_stands() {
        let p = prompt_of(r#", "max_tokens": 5"#, 100, 777, 128).unwrap();
        assert_eq!((p.max_tokens, p.clamp), (5, false));
        let p = prompt_of(r#", "max_tokens": 0"#, 100, 777, 128).unwrap();
        assert_eq!((p.max_tokens, p.clamp), (0, false), "an explicit zero is not 'absent'");
        let p = prompt_of(r#", "max_completion_tokens": 9, "max_tokens": 5"#, 100, 777, 128).unwrap();
        assert_eq!(p.max_tokens, 9);
        // OpenAI's rule: prompt + max_tokens over the context is an error, never a clamp
        assert!(prompt_of(r#", "max_tokens": 28"#, 100, 777, 128).is_ok());
        let e = prompt_of(r#", "max_tokens": 29"#, 100, 777, 128).unwrap_err();
        assert_eq!((e.status, e.code), (400, Some("context_length_exceeded")));
        assert!(prompt_of(r#", "max_completion_tokens": 29"#, 100, 777, 128).is_err());
        assert!(prompt_of(r#", "max_tokens": 1"#, 128, 777, 128).is_err());
    }

    #[test]
    fn with_no_budget_named_the_default_is_lowered_to_the_room_the_prompt_leaves() {
        // default fits: untouched
        let p = prompt_of("", 100, 20, 128).unwrap();
        assert_eq!((p.max_tokens, p.clamp), (20, true));
        // default is more than the room: the room (128 - 100 = 28), not a 400
        let p = prompt_of("", 100, 777, 128).unwrap();
        assert_eq!(p.max_tokens, 28);
        // the room is exactly the default: the same number
        assert_eq!(prompt_of("", 100, 28, 128).unwrap().max_tokens, 28);
        // one token of room is enough, and a null budget is no budget
        assert_eq!(prompt_of(r#", "max_tokens": null"#, 127, 777, 128).unwrap().max_tokens, 1);
    }

    #[test]
    fn with_no_budget_named_only_a_prompt_with_no_room_at_all_is_refused() {
        for len in [128, 129, 5000] {
            let e = prompt_of("", len, 777, 128).unwrap_err();
            assert_eq!((e.status, e.error_type, e.code), (400, "invalid_request_error", Some("context_length_exceeded")), "len {len}");
            assert!(e.message.contains("maximum context length is 128") && e.message.contains(&len.to_string()), "{}", e.message);
            assert!(!e.message.contains("output tokens"), "the client asked for none: {}", e.message);
        }
        assert!(prompt_of("", 127, 777, 128).is_ok());
    }

    #[test]
    fn the_engine_lowers_a_defaulted_budget_to_its_own_room_and_leaves_a_named_one_alone() {
        let defaulted = Prompt { ids: vec![], max_tokens: 50, clamp: true, head: 0 };
        assert_eq!(defaulted.fit(60, 20, 128), Ok(48), "128 - 80 = 48 left, less than the 50 the server allowed");
        assert_eq!(defaulted.fit(60, 0, 128), Ok(50), "an empty suffix still has to leave room");
        assert_eq!(defaulted.fit(100, 27, 128), Ok(1));
        assert!(defaulted.fit(100, 28, 128).is_err());
        assert!(defaulted.fit(usize::MAX, 10, 128).is_err());
        let named = Prompt { ids: vec![], max_tokens: 50, clamp: false, head: 0 };
        assert_eq!(named.fit(60, 18, 128), Ok(50));
        assert!(named.fit(60, 19, 128).is_err(), "a named budget is refused, not lowered");
        assert!(named.fit(128, 0, 128).is_err());
    }

    #[test]
    fn byte_tokens_count_the_rendered_prompt_and_pass_a_refusal_from_t_through() {
        let r = req("");
        let ids = ByteTokens.tokens(&r).unwrap();
        assert_eq!(ids.len(), super::super::convert::render_prompt(&r).unwrap().len());
        assert!(ids.len() > 2, "the template adds its own text around 'hi'");
        let e = ByteTokens.tokens(&req(r#", "reasoning_effort": "bogus""#)).unwrap_err();
        assert_eq!(e.status, 400);
    }

    #[test]
    fn a_source_that_cannot_tell_has_no_head_and_a_prompt_carries_the_head_it_is_given_cut_to_its_length() {
        struct Plain;
        impl PromptTokens for Plain {
            fn tokens(&self, _: &ChatRequest) -> Result<Vec<u32>, ApiError> {
                Ok(vec![1, 2, 3])
            }
        }
        assert_eq!(Plain.tokens_with_head(&req("")).unwrap(), (vec![1, 2, 3], 0), "the default knows no head");
        let p = prompt_of("", 3, 100, 1000).unwrap();
        assert_eq!(p.head, 0, "for_request knows no head");
        assert_eq!(p.clone().with_head(2).head, 2);
        assert_eq!(p.with_head(9).head, 3, "never past the prompt");
    }

    #[test]
    fn byte_tokens_report_the_head_as_the_bytes_of_the_tool_declaration() {
        let r = parse_chat_request(
            br#"{"model":"m","tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"messages":[{"role":"system","content":"S"},{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        let (ids, head) = ByteTokens.tokens_with_head(&r).unwrap();
        assert_eq!(ids, ByteTokens.tokens(&r).unwrap(), "the same ids as `tokens`");
        let text = super::super::convert::render_prompt(&r).unwrap();
        let head_text = &text[..head];
        assert!(head_text.starts_with("<|message_system|>tool_declare") && head_text.ends_with("}]<|end_message|>"), "{head_text}");
        assert!(text[head..].starts_with("<|message_system|><|content_text|>S<|end_message|>"), "{}", &text[head..]);
    }
}
