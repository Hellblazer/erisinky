// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! `RealEngine` against the real model: prefix reuse, the request log and `/health`'s counters, a client that leaves,
//! malformed tool calls, and a client that leaves during a long prefill. Two tests, each with its own engine (a 4096 and
//! a 32768 context).

use crate::common::{field, num};
use crate::rig::{chat, Collect, Serve};
use phlegethon::openai::engine_api::{EngineApi, JobSink};
use phlegethon::openai::guard::Prompt;
use phlegethon::openai::parse::{Delta, FinishReason};

/// Cancels once `after` deltas have arrived.
struct Stopper {
    after: usize,
    seen: usize,
}

impl JobSink for Stopper {
    fn cancelled(&self) -> bool {
        self.seen >= self.after
    }
    fn delta(&mut self, _: Delta) {
        self.seen += 1;
    }
}

/// Cancels once it has been asked `after` times: the prefill asks before each chunk.
struct CancelAfterPolls {
    asked: std::cell::Cell<usize>,
    after: usize,
}

impl JobSink for CancelAfterPolls {
    fn cancelled(&self) -> bool {
        self.asked.set(self.asked.get() + 1);
        self.asked.get() > self.after
    }
    fn delta(&mut self, _: Delta) {}
}

#[test]
#[ignore = "needs INKLING_GGUF and Metal"]
fn the_real_engine_generates_reuses_prefixes_and_matches_a_cold_prefill() {
    let mut s = Serve::load(4096, 0, true);
    let run = |s: &mut Serve, messages: &str, extra: &str| -> (Collect, String) {
        let (c, sum, line) = s.run(&chat(messages, 48, extra));
        assert!(sum.completion_tokens >= 1 && sum.completion_tokens <= 48, "{sum:?}");
        // usage.prompt_tokens_details.cached_tokens: what was not prefilled
        assert_eq!(sum.cached_tokens, num(&line, "prompt_tokens") - num(&line, "prefilled_tokens"), "{line}");
        (c, line)
    };

    let system = r#"{"role":"system","content":"You are a terse assistant. Answer in one short sentence."}"#;
    let p1 = format!(r#"[{system},{{"role":"user","content":"Name a primary colour."}}]"#);

    // 1. cold start: everything is prefilled
    let (a1, l1) = run(&mut s, &p1, "");
    assert_eq!(num(&l1, "prefilled_tokens"), num(&l1, "prompt_tokens"), "{l1}");
    assert_eq!(field(&l1, "rollback"), "none");
    assert_eq!((num(&l1, "committed"), num(&l1, "lcp")), (0, 0), "a cold start: {l1}");
    // after a generation the live logits are those of the context's position (the next request may sample from them)
    assert_eq!(s.e.ctx().logits_at(), Some(s.e.ctx().n_past()), "logits_at after generate");
    assert!(!a1.content.is_empty() || !a1.reasoning.is_empty(), "no output: {l1}");

    // 2. the same request again: a restore of the checkpoint at the prompt's end, nothing prefilled, same greedy reply
    let (a2, l2) = run(&mut s, &p1, "");
    assert_eq!(num(&l2, "prefilled_tokens"), 0, "{l2}");
    assert_eq!((field(&l2, "restore"), field(&l2, "rollback")), ("exact", "none"), "an end-of-request restore is not a rollback: {l2}");
    assert_eq!(num(&l2, "lcp"), num(&l2, "prompt_tokens"), "{l2}");
    assert!(num(&l2, "committed") > num(&l2, "lcp"), "the generation after the checkpoint was given up: {l2}");
    assert_eq!(a2, a1, "an exact retry must reproduce the greedy reply");

    // 3. a longer conversation that shares p1 as its prefix: only the new part is prefilled
    let p2 = format!(
        r#"[{system},{{"role":"user","content":"Name a primary colour."}},{{"role":"assistant","content":"Red."}},{{"role":"user","content":"And another one?"}}]"#
    );
    let (b1, l3) = run(&mut s, &p2, "");
    assert!(num(&l3, "prefilled_tokens") < num(&l3, "prompt_tokens"), "{l3}");
    assert_eq!(field(&l3, "full_reprefill"), "no", "{l3}");

    // 4. the same request after forgetting the context: a full prefill, and the same greedy reply as the reused one
    s.e.forget();
    let (b2, l4) = run(&mut s, &p2, "");
    assert_eq!(num(&l4, "prefilled_tokens"), num(&l4, "prompt_tokens"), "{l4}");
    assert_eq!(b2, b1, "a rollback must give the reply a cold prefill gives");

    // 5. sampled mode with a seed runs and is reproducible
    let (s1, _) = run(&mut s, &p1, r#","temperature":1.0,"seed":11"#);
    let (s2, _) = run(&mut s, &p1, r#","temperature":1.0,"seed":11"#);
    assert_eq!(s1, s2, "same seed, same reply");

    // 6. a client that leaves stops generation within a token and the context stays usable
    let (req, prompt) = s.parse(&chat(&p1, 200, ""));
    let (sum, _) = s.generate(&req, &prompt, &mut Stopper { after: 2, seen: 0 });
    assert!(sum.completion_tokens < 50, "cancel was not honoured: {sum:?}");
    let (a3, _) = run(&mut s, &p1, "");
    assert_eq!(a3, a1, "after a cancel the next greedy reply is unchanged");

    // 7. a request that is exactly what the context holds (the last prompt and its reply) is served from the live
    // logits: nothing prefilled, no restore. That is only possible when `logits_at` was set after the generation.
    assert_eq!(s.e.ctx().logits_at(), Some(s.e.ctx().n_past()));
    let committed = s.e.cache().committed().to_vec();
    let (req, _) = s.parse(&chat(&p1, 8, ""));
    let same = Prompt { ids: committed.clone(), max_tokens: 8, clamp: false, head: 0 };
    let (sum, l7) = s.generate(&req, &same, &mut Collect::default());
    assert!(sum.completion_tokens >= 1, "{sum:?}");
    eprintln!("{l7}");
    assert_eq!(num(&l7, "prefilled_tokens"), 0, "{l7}");
    assert_eq!((field(&l7, "rollback"), field(&l7, "restore"), field(&l7, "full_reprefill")), ("none", "none", "no"), "{l7}");
    assert_eq!((num(&l7, "committed"), num(&l7, "lcp")), (committed.len(), committed.len()), "{l7}");

    // 8. one line per request, every one with the same keys and a clock
    let all = s.lines();
    assert_eq!(all.len(), 9, "run() x7 (cold, retry, reuse, cold again, two sampled, one after the cancel) + the cancelled one + the same-request: {all:?}");
    for l in &all {
        let keys: Vec<&str> = l.split(' ').map(|kv| kv.split_once('=').unwrap().0).collect();
        assert_eq!(keys, phlegethon::openai::reqlog::KEYS, "{l}");
        assert!(field(l, "ts").parse::<u64>().unwrap() > 1_700_000_000_000, "{l}");
    }
    // /health's counters are the same numbers the lines show
    let count = |pred: &dyn Fn(&str) -> bool| all.iter().filter(|l| pred(l)).count();
    let st = s.e.stats();
    assert_eq!(st.requests, all.len());
    assert_eq!(st.rollbacks, count(&|l| field(l, "rollback") != "none"));
    assert_eq!(st.exact_restores, count(&|l| field(l, "restore") == "exact"));
    assert_eq!(st.full_reprefills, count(&|l| field(l, "full_reprefill") == "yes"));
    assert_eq!(st.committed_tokens, s.e.cache().committed().len());
    assert!(st.exact_restores >= 2 && st.rollbacks >= 1, "{st:?}: the run has retries and a rollback");
    let outcomes: Vec<&str> = all.iter().map(|l| field(l, "outcome")).collect();
    assert_eq!(outcomes, ["ok", "ok", "ok", "ok", "ok", "ok", "cancelled", "ok", "ok"], "the request the client left is the one marked cancelled");
    assert!(all.iter().all(|l| field(l, "malformed_calls") == "0"), "no malformed tool call so far: {all:?}");
    assert_eq!(st.malformed_tool_calls, 0);

    // 9. malformed tool-call blocks are counted on the request line and in the engine's stats (/health). A greedy tool
    // call is cut by `max_tokens` inside its JSON: the block never closes, so the parser passes it through as content
    // with a WARN, and that is one malformed call. The uncut call, same prompt, is counted as none.
    let tools = r#","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;
    let tp = r#"[{"role":"system","content":"Answer only by calling a tool."},{"role":"user","content":"What is the weather in Paris?"}]"#;
    let (full, sum, line) = s.run(&chat(tp, 400, tools));
    assert_eq!((full.calls, sum.finish), (1, FinishReason::ToolCalls), "the model calls the tool: {line}");
    assert_eq!(field(&line, "malformed_calls"), "0");
    let (cut, cut_sum, cut_line) = s.run(&chat(tp, sum.completion_tokens - 6, tools));
    assert_eq!((cut.calls, cut_sum.finish), (0, FinishReason::Length), "{cut_line}");
    assert_eq!(field(&cut_line, "malformed_calls"), "1", "{cut_line}");
    assert_eq!(s.e.stats().malformed_tool_calls, 1, "the engine's total is what /health reports");
    let (_, _, again) = s.run(&chat(tp, 400, tools));
    assert_eq!(field(&again, "malformed_calls"), "0");
    assert_eq!(s.e.stats().malformed_tool_calls, 1, "a clean call adds nothing");
}

/// A client that leaves during a long prefill stops it at the next chunk (4,096 tokens), the context holds exactly
/// what was fed, and the same prompt sent again appends the rest and gives the greedy reply a cold prefill gives.
#[test]
#[ignore = "needs INKLING_GGUF and Metal"]
fn a_client_that_leaves_during_a_long_prefill_stops_at_the_next_chunk_and_a_retry_resumes_from_there() {
    let mut s = Serve::load(32768, 0, false);
    let words: String = (0..3000).map(|i| format!("item{i} zq{} ", (i * 7919) % 1000)).collect();
    let (req, prompt) = s.parse(&chat(&format!(r#"[{{"role":"user","content":"{words} Say ok."}}]"#), 24, ""));
    let n = prompt.ids.len();
    assert!(n > 14_000 && n < 30_000, "the prompt is {n} tokens: several chunks of 4,096");

    // the client leaves after two chunks
    let (sum, l1) = s.generate(&req, &prompt, &mut CancelAfterPolls { asked: Default::default(), after: 2 });
    eprintln!("{l1}");
    assert_eq!((field(&l1, "outcome"), sum.completion_tokens), ("cancelled", 0), "{l1}");
    assert_eq!(num(&l1, "prefilled_tokens"), 2 * 4096, "it stopped at a chunk boundary, not at the end of the prompt: {l1}");
    assert_eq!(s.e.cache().committed(), &prompt.ids[..2 * 4096], "the cache describes exactly what was fed");
    assert_eq!(s.e.ctx().n_past(), 2 * 4096);
    assert_eq!(s.e.ctx().logits_at(), None, "no logits: they belong to the last chunk's last token");
    assert_eq!(sum.cached_tokens, 0, "everything the context holds was fed by this request");
    let st = s.e.stats();
    assert_eq!((st.cancelled_prefills, st.rollbacks, st.full_reprefills), (1, 0, 0), "a cancelled prefill counts apart, in /health's cancelled_prefills");

    // the same prompt again: an append from where it stopped, no rollback, no re-prefill of what was fed
    let mut resumed = Collect::default();
    let (sum, l2) = s.generate(&req, &prompt, &mut resumed);
    eprintln!("{l2}");
    assert_eq!(field(&l2, "outcome"), "ok");
    assert_eq!((num(&l2, "committed"), num(&l2, "lcp"), num(&l2, "prefilled_tokens")), (2 * 4096, 2 * 4096, n - 2 * 4096), "{l2}");
    assert_eq!((field(&l2, "rollback"), field(&l2, "full_reprefill")), ("none", "no"), "{l2}");
    assert_eq!(sum.cached_tokens, 2 * 4096);

    // and the reply is the one a cold prefill of the whole prompt gives
    s.e.forget();
    let mut cold = Collect::default();
    let (_, l3) = s.generate(&req, &prompt, &mut cold);
    assert_eq!(num(&l3, "prefilled_tokens"), n, "{l3}");
    assert_eq!(resumed, cold, "resuming a cancelled prefill must not change the greedy reply");
}
