// SPDX-License-Identifier: GPL-3.0-or-later
//! The request log line of `serve-openai` (gj36.2.17 S3): one `key=value` line per request, on stderr as
//! `[inkling] <line>`. The P3 extractor (`scripts/erisinky/battery_metrics.py`, bead gj36.4.1) and the gates G1d
//! (rollback rate) and G2e (no full re-prefill on a switch) read it, so the field set and order are fixed.
//!
//! Every line, success or not, carries the same keys in the same order:
//!
//! ```text
//! ts=<epoch ms at completion> req=<id|-> outcome=<ok|cancelled|error|refused|skipped> status=<http status|->
//! prompt_tokens=N prefilled_tokens=N committed=N lcp=N rollback=<depth|none> restore=<exact|none>
//! full_reprefill=<yes|no> prompt_s=F decode_tokens=N decode_s=F decode_tok_s=F peak_ctx=N finish_reason=<...>
//! swapped=<yes|no> pinned=<yes|no> malformed_calls=N
//! ```
//!
//! The first 17 keys are what P3 read from the start (gj36.2.17); `swapped` was appended after them (gj36.3.1),
//! `pinned` after that (bead eza3) and `malformed_calls` last (bead qa5c).
//!
//! - `ts`: wall clock, milliseconds since the Unix epoch, taken when the request ended. P3 attributes a line to the
//!   dispatch whose `[started_at, ended_at]` window holds it.
//! - `req`: the engine's request number; `-` for a request that never reached the engine (refused, skipped).
//! - `outcome`: `ok` a reply was produced; `cancelled` the client left and generation stopped early (it may still
//!   hold decoded tokens); `error` the engine refused or failed the request (`status` is the HTTP status); `refused`
//!   the server answered before queueing (bad body, context too long, queue full, not loaded); `skipped` the client
//!   left while the job waited, so the engine never saw it.
//! - `prompt_tokens`, `prefilled_tokens`: the prompt, and the part of it the engine had to feed.
//! - `committed`, `lcp`: the tokens the context held before this request, and how many of them this request's
//!   prompt shares from the start. `lcp == committed` is an append. Otherwise the request diverged at `lcp`; with the
//!   previous request's `prompt_tokens` P3 tells a changed prompt (`lcp` below that prompt's length) from a
//!   re-tokenized generation (`lcp` at or past it).
//! - `rollback=<depth>`: a checkpoint was restored and part of the prompt was prefilled after it; the depth is
//!   `committed` minus the checkpoint's position. `restore=exact`: the request's end was a checkpoint, restored with
//!   nothing prefilled (a retry of the same prompt). It is not a rollback, so it does not count in the G1d rate.
//!   `full_reprefill=yes`: no checkpoint was usable and everything was prefilled again (counted apart, G2e).
//! - `prompt_s`, `decode_tokens`, `decode_s`, `decode_tok_s`, `peak_ctx`: time to bring the context to the prompt;
//!   the tokens sampled, the end-of-sampling token included, and the time they took (P3 pools
//!   `sum(decode_tokens) / sum(decode_s)`); the context length when generation ended. The token log (`--token-log`)
//!   holds the same sampled ids without the end-of-sampling token, in `run` and in `serve-openai`.
//! - `finish_reason`: `stop`, `length`, `tool_calls`, or `error`, `refused`, `skipped` for the outcomes without a
//!   generation.
//! - `swapped=yes`: a parked context was swapped in for this request, so `committed` and `lcp` are that context's, not
//!   the one that was live before (`prefix.rs`, "Parked contexts"). `no` otherwise, `-` where there is no prefix step.
//! - `pinned=yes`: the context was brought back to the end of the pinned head, the tool declaration another
//!   conversation left in it, and only the tokens after that were prefilled (`prefix.rs`, "The pinned head"). It is
//!   not a rollback (`rollback=none`) and not a full re-prefill. `no` otherwise, `-` where there is no prefix step.
//! - `malformed_calls=N`: how many tool-call blocks (`<|content_invoke_tool_json|>`) of this reply did not parse and
//!   were passed through as content (the parser logs a `WARN openai output: malformed tool call` for each). Zero on
//!   a healthy reply (a block cut inside its JSON by `max_tokens` counts too); `/health` `malformed_tool_calls` is the running total. `-` where there was no generation.
//!
//! A field a line cannot know is `-` (a refused request has no `lcp`; an error before generation has no
//! `decode_s`). The keys are never left out, so a parser reads one shape.

use super::engine_api::DecodeReport;
use super::prefix::PrefixReport;
use std::time::{SystemTime, UNIX_EPOCH};

/// The keys of every line, in order.
pub const KEYS: [&str; 20] = [
    "ts", "req", "outcome", "status", "prompt_tokens", "prefilled_tokens", "committed", "lcp", "rollback", "restore", "full_reprefill", "prompt_s",
    "decode_tokens", "decode_s", "decode_tok_s", "peak_ctx", "finish_reason", "swapped", "pinned", "malformed_calls",
];

/// Milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Ok,
    Cancelled,
    Error,
    Refused,
    Skipped,
}

impl Outcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Outcome::Ok => "ok",
            Outcome::Cancelled => "cancelled",
            Outcome::Error => "error",
            Outcome::Refused => "refused",
            Outcome::Skipped => "skipped",
        }
    }
}

/// One request's line. `prefix` and `gen` are what the engine knew when it ended; both are `None` for a request that
/// never got that far.
#[derive(Debug, Clone)]
pub struct RequestLine<'a> {
    pub ts_ms: u64,
    pub id: Option<&'a str>,
    pub outcome: Outcome,
    pub status: Option<u16>,
    pub prompt_tokens: Option<usize>,
    pub prefix: Option<&'a PrefixReport>,
    pub gen: Option<&'a DecodeReport>,
}

fn or_dash<T: ToString>(v: Option<T>) -> String {
    v.map_or("-".to_string(), |v| v.to_string())
}

impl RequestLine<'_> {
    pub fn render(&self) -> String {
        let (prefilled, committed, lcp, rollback, restore, full, swapped, pinned) = match self.prefix {
            Some(p) => (
                p.prefilled_tokens.to_string(),
                p.committed.to_string(),
                p.lcp.to_string(),
                p.rollback.map_or("none".to_string(), |d| d.to_string()),
                if p.restore_exact { "exact" } else { "none" }.to_string(),
                if p.full_reprefill { "yes" } else { "no" }.to_string(),
                if p.swapped { "yes" } else { "no" }.to_string(),
                if p.pin_restored { "yes" } else { "no" }.to_string(),
            ),
            None => {
                let d = || "-".to_string();
                (d(), d(), d(), d(), d(), d(), d(), d())
            }
        };
        let prompt_tokens = or_dash(self.prefix.map(|p| p.prompt_tokens).or(self.prompt_tokens));
        let (prompt_s, decode_tokens, decode_s, tok_s, peak, finish, malformed) = match self.gen {
            Some(d) => (
                format!("{:.3}", d.prompt_secs),
                d.decode_tokens.to_string(),
                format!("{:.3}", d.decode_secs),
                format!("{:.2}", if d.decode_secs > 0.0 { d.decode_tokens as f64 / d.decode_secs } else { 0.0 }),
                d.peak_ctx.to_string(),
                d.finish.as_str().to_string(),
                d.malformed_calls.to_string(),
            ),
            None => {
                let finish = match self.outcome {
                    Outcome::Skipped => "skipped",
                    Outcome::Refused => "refused",
                    _ => "error",
                };
                ("-".into(), "-".into(), "-".into(), "-".into(), "-".into(), finish.to_string(), "-".into())
            }
        };
        format!(
            "ts={} req={} outcome={} status={} prompt_tokens={prompt_tokens} prefilled_tokens={prefilled} committed={committed} lcp={lcp} \
             rollback={rollback} restore={restore} full_reprefill={full} prompt_s={prompt_s} decode_tokens={decode_tokens} decode_s={decode_s} \
             decode_tok_s={tok_s} peak_ctx={peak} finish_reason={finish} swapped={swapped} pinned={pinned} malformed_calls={malformed}",
            self.ts_ms,
            self.id.unwrap_or("-"),
            self.outcome.as_str(),
            or_dash(self.status),
        )
    }
}

/// The line for a request the server answered without queueing it, or that the engine never saw.
pub fn unserved_line(outcome: Outcome, status: Option<u16>, prompt_tokens: Option<usize>) -> String {
    RequestLine { ts_ms: now_ms(), id: None, outcome, status, prompt_tokens, prefix: None, gen: None }.render()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::parse::FinishReason;
    use crate::openai::prefix::LogitsSource;

    fn pr(prompt: usize, prefilled: usize, committed: usize, lcp: usize, rollback: Option<usize>, exact: bool, full: bool) -> PrefixReport {
        PrefixReport { prompt_tokens: prompt, prefilled_tokens: prefilled, committed, lcp, rollback, restore_exact: exact, full_reprefill: full, swapped: false, pin_restored: false, logits: LogitsSource::Live }
    }

    fn dr(p: f64, n: usize, d: f64, peak: usize, f: FinishReason) -> DecodeReport {
        DecodeReport { prompt_secs: p, decode_tokens: n, decode_secs: d, peak_ctx: peak, finish: f, malformed_calls: 0 }
    }

    fn keys(line: &str) -> Vec<String> {
        line.split(' ').map(|kv| kv.split_once('=').expect(kv).0.to_string()).collect()
    }

    #[test]
    fn a_successful_rollback_line_has_every_field_in_the_fixed_order() {
        let (p, d) = (pr(900, 40, 1500, 860, Some(640), false, false), dr(1.5, 120, 3.0, 4321, FinishReason::ToolCalls));
        let l = RequestLine { ts_ms: 1_764_400_000_123, id: Some("7"), outcome: Outcome::Ok, status: Some(200), prompt_tokens: None, prefix: Some(&p), gen: Some(&d) }.render();
        assert_eq!(
            l,
            "ts=1764400000123 req=7 outcome=ok status=200 prompt_tokens=900 prefilled_tokens=40 committed=1500 lcp=860 rollback=640 restore=none \
             full_reprefill=no prompt_s=1.500 decode_tokens=120 decode_s=3.000 decode_tok_s=40.00 peak_ctx=4321 finish_reason=tool_calls swapped=no pinned=no malformed_calls=0"
        );
        assert_eq!(keys(&l), KEYS);
    }

    #[test]
    fn a_request_that_swapped_a_parked_context_in_says_so_in_the_last_field_and_the_first_seventeen_keep_their_place() {
        let (mut p, d) = (pr(900, 40, 1500, 860, Some(32), false, false), dr(1.5, 120, 3.0, 4321, FinishReason::Stop));
        let line = |p: &PrefixReport| RequestLine { ts_ms: 1, id: Some("7"), outcome: Outcome::Ok, status: Some(200), prompt_tokens: None, prefix: Some(p), gen: Some(&d) }.render();
        let no = line(&p);
        p.swapped = true;
        let yes = line(&p);
        assert!(yes.ends_with(" swapped=yes pinned=no malformed_calls=0") && no.ends_with(" swapped=no pinned=no malformed_calls=0"), "{yes}\n{no}");
        assert_eq!(yes.strip_suffix("swapped=yes pinned=no malformed_calls=0"), no.strip_suffix("swapped=no pinned=no malformed_calls=0"), "nothing else differs");
        assert_eq!(KEYS.len(), 20);
        assert_eq!(&KEYS[..17], ["ts", "req", "outcome", "status", "prompt_tokens", "prefilled_tokens", "committed", "lcp", "rollback", "restore", "full_reprefill", "prompt_s", "decode_tokens", "decode_s", "decode_tok_s", "peak_ctx", "finish_reason"]);
        assert_eq!(KEYS[17], "swapped");
        assert_eq!(KEYS[18], "pinned");
        assert_eq!(KEYS[19], "malformed_calls");
    }

    #[test]
    fn a_request_served_from_the_pinned_head_says_so_in_the_last_field_and_nothing_else_differs() {
        let (mut p, d) = (pr(900, 40, 1500, 860, None, false, false), dr(1.5, 120, 3.0, 4321, FinishReason::Stop));
        let line = |p: &PrefixReport| RequestLine { ts_ms: 1, id: Some("7"), outcome: Outcome::Ok, status: Some(200), prompt_tokens: None, prefix: Some(p), gen: Some(&d) }.render();
        let no = line(&p);
        p.pin_restored = true;
        let yes = line(&p);
        assert!(yes.ends_with(" pinned=yes malformed_calls=0") && no.ends_with(" pinned=no malformed_calls=0"), "{yes}\n{no}");
        assert_eq!(yes.replace("pinned=yes", "pinned=no"), no, "nothing else differs");
    }

    #[test]
    fn a_reply_with_malformed_tool_calls_says_how_many_in_the_last_field_and_nothing_else_differs() {
        let (p, mut d) = (pr(900, 40, 1500, 860, None, false, false), dr(1.5, 120, 3.0, 4321, FinishReason::Stop));
        let line = |d: &DecodeReport| RequestLine { ts_ms: 1, id: Some("7"), outcome: Outcome::Ok, status: Some(200), prompt_tokens: None, prefix: Some(&p), gen: Some(d) }.render();
        let none = line(&d);
        d.malformed_calls = 2;
        let two = line(&d);
        assert!(none.ends_with(" malformed_calls=0") && two.ends_with(" malformed_calls=2"), "{none}\n{two}");
        assert_eq!(two.replace("malformed_calls=2", "malformed_calls=0"), none, "nothing else differs");
        assert_eq!(keys(&two), KEYS);
    }

    #[test]
    fn an_end_of_request_restore_is_restore_exact_and_not_a_rollback() {
        let (p, d) = (pr(6, 0, 8, 6, None, true, false), dr(0.01, 3, 0.1, 9, FinishReason::Stop));
        let l = RequestLine { ts_ms: 5, id: Some("9"), outcome: Outcome::Ok, status: Some(200), prompt_tokens: None, prefix: Some(&p), gen: Some(&d) }.render();
        assert!(l.contains("rollback=none restore=exact full_reprefill=no"), "{l}");
        assert!(l.contains("committed=8 lcp=6"), "the divergence point is logged: {l}");
    }

    #[test]
    fn a_full_reprefill_cold_start_and_a_cancelled_request_use_the_same_keys() {
        let full = pr(10, 10, 20, 3, None, false, true);
        let cold = pr(10, 10, 0, 0, None, false, false);
        let d = dr(0.0, 0, 0.0, 10, FinishReason::Length);
        for (p, o) in [(&full, Outcome::Ok), (&cold, Outcome::Cancelled)] {
            let l = RequestLine { ts_ms: 1, id: Some("1"), outcome: o, status: None, prompt_tokens: None, prefix: Some(p), gen: Some(&d) }.render();
            assert_eq!(keys(&l), KEYS, "{l}");
        }
        let l = RequestLine { ts_ms: 1, id: Some("1"), outcome: Outcome::Ok, status: Some(200), prompt_tokens: None, prefix: Some(&full), gen: Some(&d) }.render();
        assert!(l.contains("lcp=3") && l.contains("full_reprefill=yes") && l.contains("decode_tok_s=0.00"), "{l}");
        assert!(l.contains("status=200"));
    }

    #[test]
    fn refused_skipped_and_error_requests_have_the_same_keys_with_dashes_for_what_they_do_not_know() {
        let l = RequestLine { ts_ms: 42, id: None, outcome: Outcome::Refused, status: Some(400), prompt_tokens: Some(500), prefix: None, gen: None }.render();
        assert_eq!(
            l,
            "ts=42 req=- outcome=refused status=400 prompt_tokens=500 prefilled_tokens=- committed=- lcp=- rollback=- restore=- full_reprefill=- \
             prompt_s=- decode_tokens=- decode_s=- decode_tok_s=- peak_ctx=- finish_reason=refused swapped=- pinned=- malformed_calls=-"
        );
        assert_eq!(keys(&l), KEYS);
        let l = RequestLine { ts_ms: 43, id: None, outcome: Outcome::Skipped, status: None, prompt_tokens: Some(7), prefix: None, gen: None }.render();
        assert!(l.contains("outcome=skipped status=- prompt_tokens=7") && l.ends_with("finish_reason=skipped swapped=- pinned=- malformed_calls=-"), "{l}");
        let l = RequestLine { ts_ms: 44, id: Some("3"), outcome: Outcome::Error, status: Some(500), prompt_tokens: Some(9), prefix: None, gen: None }.render();
        assert!(l.contains("req=3 outcome=error status=500 prompt_tokens=9") && l.ends_with("finish_reason=error swapped=- pinned=- malformed_calls=-"), "{l}");
        assert_eq!(keys(&l), KEYS);
        let l = RequestLine { ts_ms: 1, id: None, outcome: Outcome::Refused, status: Some(503), prompt_tokens: None, prefix: None, gen: None }.render();
        assert!(l.contains("prompt_tokens=- "), "{l}");
    }

    #[test]
    fn unserved_lines_carry_a_clock_that_is_now() {
        let before = now_ms();
        let l = unserved_line(Outcome::Refused, Some(503), None);
        let ts: u64 = l.strip_prefix("ts=").unwrap().split(' ').next().unwrap().parse().unwrap();
        assert!(ts >= before && ts <= now_ms() && before > 1_700_000_000_000, "{l}");
    }
}
