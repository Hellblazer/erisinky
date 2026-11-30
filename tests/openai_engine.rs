// SPDX-License-Identifier: GPL-3.0-or-later
//! `RealEngine` against the real model (bead gj36.2.14). Needs the GGUF and Metal, so every test is ignored:
//!
//!     INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> cargo test --release --locked --test openai_engine -- --ignored --test-threads=1
//!
//! One engine is about 16 GiB: `pgrep -fl 'inkling '` must show nothing else. There are two test functions (a 4096 and a
//! 32768 context), each loading its own engine, so the run is `--test-threads=1`: two threads would hold two engines.

mod common;

use inkling::engine::Engine;
use inkling::openai::engine_api::{EngineApi, JobSink, RealEngine, RealOptions, ServerPrompts, SharedTokenizer};
use inkling::openai::guard::{Prompt, PromptTokens};
use inkling::openai::parse::{Delta, FinishReason};
use inkling::openai::request::parse_chat_request;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

#[derive(Default)]
struct Collect {
    reasoning: String,
    content: String,
    calls: usize,
}

impl JobSink for Collect {
    fn cancelled(&self) -> bool {
        false
    }
    fn delta(&mut self, d: Delta) {
        match d {
            Delta::Reasoning(s) => self.reasoning += &s,
            Delta::Content(s) => self.content += &s,
            Delta::ToolCall(_) => self.calls += 1,
        }
    }
}

struct Stopper(usize, usize);

impl JobSink for Stopper {
    fn cancelled(&self) -> bool {
        self.1 >= self.0
    }
    fn delta(&mut self, _: Delta) {
        self.1 += 1;
    }
}

fn field(line: &str, key: &str) -> String {
    line.split(' ').find_map(|kv| kv.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("no {key} in {line}")).to_string()
}

fn num(line: &str, key: &str) -> usize {
    field(line, key).parse().unwrap()
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf> and Metal"]
fn the_real_engine_generates_reuses_prefixes_and_matches_a_cold_prefill() {
    let path = common::gguf();
    let eng = Engine::load_with(&path, 4096, false);
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    let prompts = ServerPrompts { tk: tk.clone(), default_effort: Some(0.2) };
    let lines = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = lines.clone();
    let mut e = RealEngine::new(eng, tk, RealOptions { token_log: None, seed: 7, park_bytes: 0, pin_head: true }).unwrap().with_log(move |l| sink.borrow_mut().push(l.to_string()));
    let max_ctx = 4096;

    let run = |e: &mut RealEngine, messages: &str, extra: &str| -> (Collect, String, FinishReason) {
        let body = format!(r#"{{"model":"m","messages":{messages},"temperature":0,"max_tokens":48{extra}}}"#);
        let req = parse_chat_request(body.as_bytes()).unwrap();
        let ids = prompts.tokens(&req).unwrap();
        let prompt = Prompt::for_request(&req, ids, 16384, max_ctx).unwrap();
        let mut c = Collect::default();
        let sum = e.generate(&req, &prompt, &mut c).unwrap();
        assert!(sum.completion_tokens >= 1 && sum.completion_tokens <= 48, "{sum:?}");
        let line = lines.borrow().last().cloned().unwrap();
        // usage.prompt_tokens_details.cached_tokens: what was not prefilled
        assert_eq!(sum.cached_tokens, num(&line, "prompt_tokens") - num(&line, "prefilled_tokens"), "{line}");
        eprintln!("{line}\n  -> reasoning {:?} content {:?}", c.reasoning.chars().take(60).collect::<String>(), c.content.chars().take(60).collect::<String>());
        (c, line, sum.finish)
    };

    let system = r#"{"role":"system","content":"You are a terse assistant. Answer in one short sentence."}"#;
    let p1 = format!(r#"[{system},{{"role":"user","content":"Name a primary colour."}}]"#);

    // 1. cold start: everything is prefilled
    let (a1, l1, _) = run(&mut e, &p1, "");
    assert_eq!(num(&l1, "prefilled_tokens"), num(&l1, "prompt_tokens"), "{l1}");
    assert_eq!(field(&l1, "rollback"), "none");
    assert_eq!((num(&l1, "committed"), num(&l1, "lcp")), (0, 0), "a cold start: {l1}");
    // after a generation the live logits are those of the context's position (the next request may sample from them)
    assert_eq!(e.ctx().logits_at(), Some(e.ctx().n_past()), "logits_at after generate");
    assert!(!a1.content.is_empty() || !a1.reasoning.is_empty(), "no output: {l1}");

    // 2. the same request again: a restore of the checkpoint at the prompt's end, nothing prefilled, same greedy reply
    let (a2, l2, _) = run(&mut e, &p1, "");
    assert_eq!(num(&l2, "prefilled_tokens"), 0, "{l2}");
    assert_eq!((field(&l2, "restore"), field(&l2, "rollback")), ("exact".to_string(), "none".to_string()), "an end-of-request restore is not a rollback: {l2}");
    assert_eq!(num(&l2, "lcp"), num(&l2, "prompt_tokens"), "{l2}");
    assert!(num(&l2, "committed") > num(&l2, "lcp"), "the generation after the checkpoint was given up: {l2}");
    assert_eq!((&a2.reasoning, &a2.content), (&a1.reasoning, &a1.content), "an exact retry must reproduce the greedy reply");

    // 3. a longer conversation that shares p1 as its prefix: only the new part is prefilled
    let p2 = format!(
        r#"[{system},{{"role":"user","content":"Name a primary colour."}},{{"role":"assistant","content":"Red."}},{{"role":"user","content":"And another one?"}}]"#
    );
    let (b1, l3, _) = run(&mut e, &p2, "");
    assert!(num(&l3, "prefilled_tokens") < num(&l3, "prompt_tokens"), "{l3}");
    assert_eq!(field(&l3, "full_reprefill"), "no", "{l3}");

    // 4. the same request after forgetting the context: a full prefill, and the same greedy reply as the reused one
    e.forget();
    let (b2, l4, _) = run(&mut e, &p2, "");
    assert_eq!(num(&l4, "prefilled_tokens"), num(&l4, "prompt_tokens"), "{l4}");
    assert_eq!((&b2.reasoning, &b2.content), (&b1.reasoning, &b1.content), "a rollback must give the reply a cold prefill gives");

    // 5. sampled mode with a seed runs and is reproducible
    let (s1, _, _) = run(&mut e, &p1, r#","temperature":1.0,"seed":11"#);
    let (s2, _, _) = run(&mut e, &p1, r#","temperature":1.0,"seed":11"#);
    assert_eq!((&s1.reasoning, &s1.content), (&s2.reasoning, &s2.content), "same seed, same reply");

    // 6. a client that leaves stops generation within a token and the context stays usable
    let body = format!(r#"{{"model":"m","messages":{p1},"temperature":0,"max_tokens":200}}"#);
    let req = parse_chat_request(body.as_bytes()).unwrap();
    let prompt = Prompt::for_request(&req, prompts.tokens(&req).unwrap(), 16384, max_ctx).unwrap();
    let mut gone = Stopper(2, 0);
    let sum = e.generate(&req, &prompt, &mut gone).unwrap();
    assert!(sum.completion_tokens < 50, "cancel was not honoured: {sum:?}");
    let (a3, _, _) = run(&mut e, &p1, "");
    assert_eq!((&a3.reasoning, &a3.content), (&a1.reasoning, &a1.content), "after a cancel the next greedy reply is unchanged");

    // 7. a request that is exactly what the context holds (the last prompt and its reply) is served from the live
    // logits: nothing prefilled, no restore. That is only possible when `logits_at` was set after the generation.
    assert_eq!(e.ctx().logits_at(), Some(e.ctx().n_past()));
    let committed = e.cache().committed().to_vec();
    let req = parse_chat_request(format!(r#"{{"model":"m","messages":{p1},"temperature":0,"max_tokens":8}}"#).as_bytes()).unwrap();
    let same = Prompt { ids: committed.clone(), max_tokens: 8, clamp: false, head: 0 };
    let mut c = Collect::default();
    let sum = e.generate(&req, &same, &mut c).expect("a request equal to the context is served");
    assert!(sum.completion_tokens >= 1, "{sum:?}");
    let l7 = lines.borrow().last().cloned().unwrap();
    eprintln!("{l7}");
    assert_eq!(num(&l7, "prefilled_tokens"), 0, "{l7}");
    assert_eq!((field(&l7, "rollback"), field(&l7, "restore"), field(&l7, "full_reprefill")), ("none".into(), "none".into(), "no".into()), "{l7}");
    assert_eq!((num(&l7, "committed"), num(&l7, "lcp")), (committed.len(), committed.len()), "{l7}");

    // 8. one line per request, every one with the same keys and a clock
    let all = lines.borrow().clone();
    assert_eq!(all.len(), 9, "run() x7 (cold, retry, reuse, cold again, two sampled, one after the cancel) + the cancelled one + the same-request: {all:?}");
    for l in &all {
        let keys: Vec<&str> = l.split(' ').map(|kv| kv.split_once('=').unwrap().0).collect();
        assert_eq!(keys, inkling::openai::reqlog::KEYS, "{l}");
        assert!(field(l, "ts").parse::<u64>().unwrap() > 1_700_000_000_000, "{l}");
    }
    // /health's counters are the same numbers the lines show
    let count = |pred: &dyn Fn(&str) -> bool| all.iter().filter(|l| pred(l)).count();
    let st = e.stats();
    assert_eq!(st.requests, all.len());
    assert_eq!(st.rollbacks, count(&|l| field(l, "rollback") != "none"));
    assert_eq!(st.exact_restores, count(&|l| field(l, "restore") == "exact"));
    assert_eq!(st.full_reprefills, count(&|l| field(l, "full_reprefill") == "yes"));
    assert_eq!(st.committed_tokens, e.cache().committed().len());
    assert!(st.exact_restores >= 2 && st.rollbacks >= 1, "{st:?}: the run has retries and a rollback");
    let outcomes: Vec<String> = all.iter().map(|l| field(l, "outcome")).collect();
    assert_eq!(outcomes, ["ok", "ok", "ok", "ok", "ok", "ok", "cancelled", "ok", "ok"], "the request the client left is the one marked cancelled");
    assert!(all.iter().all(|l| field(l, "malformed_calls") == "0"), "no malformed tool call so far: {all:?}");
    assert_eq!(st.malformed_tool_calls, 0);

    // 9. malformed tool-call blocks are counted (bead qa5c): on the request line and in the engine's stats (/health). A
    // greedy tool call is cut by `max_tokens` inside its JSON: the block never closes, so the parser passes it through
    // as content with a WARN, and that is one malformed call. The uncut call, same prompt, is counted as none.
    let tools = r#","tools":[{"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;
    let tp = r#"[{"role":"system","content":"Answer only by calling a tool."},{"role":"user","content":"What is the weather in Paris?"}]"#;
    let call = |e: &mut RealEngine, max: usize| {
        let body = format!(r#"{{"model":"m","messages":{tp},"temperature":0,"max_tokens":{max}{tools}}}"#);
        let req = parse_chat_request(body.as_bytes()).unwrap();
        let prompt = Prompt::for_request(&req, prompts.tokens(&req).unwrap(), 16384, max_ctx).unwrap();
        let mut c = Collect::default();
        let sum = e.generate(&req, &prompt, &mut c).unwrap();
        (c, sum, lines.borrow().last().cloned().unwrap())
    };
    let (full, sum, line) = call(&mut e, 400);
    eprintln!("{line}\n  -> calls {} finish {:?} content {:?}", full.calls, sum.finish, full.content.chars().take(80).collect::<String>());
    assert_eq!((full.calls, sum.finish), (1, FinishReason::ToolCalls), "the model calls the tool: {line}");
    assert_eq!(field(&line, "malformed_calls"), "0");
    let cut = call(&mut e, sum.completion_tokens - 6);
    eprintln!("{}\n  -> calls {} finish {:?} content {:?}", cut.2, cut.0.calls, cut.1.finish, cut.0.content);
    assert_eq!((cut.0.calls, cut.1.finish), (0, FinishReason::Length), "{}", cut.2);
    assert_eq!(field(&cut.2, "malformed_calls"), "1", "{}", cut.2);
    assert_eq!(e.stats().malformed_tool_calls, 1, "the engine's total is what /health reports");
    let again = call(&mut e, 400);
    assert_eq!(field(&again.2, "malformed_calls"), "0");
    assert_eq!(e.stats().malformed_tool_calls, 1, "a clean call adds nothing");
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

/// Bead ri8y: a client that leaves during a long prefill stops it at the next chunk (4,096 tokens), the context holds
/// exactly what was fed, and the same prompt sent again appends the rest and gives the greedy reply a cold prefill
/// gives. Loads its own engine, so `--test-threads=1` (see the module doc).
#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf> and Metal"]
fn a_client_that_leaves_during_a_long_prefill_stops_at_the_next_chunk_and_a_retry_resumes_from_there() {
    let path = common::gguf();
    let max_ctx = 32768;
    let eng = Engine::load_with(&path, max_ctx, false);
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    let prompts = ServerPrompts { tk: tk.clone(), default_effort: Some(0.2) };
    let lines = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = lines.clone();
    let mut e = RealEngine::new(eng, tk, RealOptions { token_log: None, seed: 7, park_bytes: 0, pin_head: false }).unwrap().with_log(move |l| sink.borrow_mut().push(l.to_string()));
    let words: String = (0..3000).map(|i| format!("item{i} zq{} ", (i * 7919) % 1000)).collect();
    let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{words} Say ok."}}],"temperature":0,"max_tokens":24}}"#);
    let req = parse_chat_request(body.as_bytes()).unwrap();
    let prompt = Prompt::for_request(&req, prompts.tokens(&req).unwrap(), 16384, max_ctx).unwrap();
    let n = prompt.ids.len();
    assert!(n > 14_000 && n < 30_000, "the prompt is {n} tokens: several chunks of 4,096");

    // the client leaves after two chunks
    let mut gone = CancelAfterPolls { asked: Default::default(), after: 2 };
    let sum = e.generate(&req, &prompt, &mut gone).unwrap();
    let l1 = lines.borrow().last().cloned().unwrap();
    eprintln!("{l1}");
    assert_eq!((field(&l1, "outcome"), sum.completion_tokens), ("cancelled".to_string(), 0), "{l1}");
    assert_eq!(num(&l1, "prefilled_tokens"), 2 * 4096, "it stopped at a chunk boundary, not at the end of the prompt: {l1}");
    assert_eq!(e.cache().committed(), &prompt.ids[..2 * 4096], "the cache describes exactly what was fed");
    assert_eq!(e.ctx().n_past(), 2 * 4096);
    assert_eq!(e.ctx().logits_at(), None, "no logits: they belong to the last chunk's last token");
    assert_eq!(sum.cached_tokens, 0, "everything the context holds was fed by this request");
    assert_eq!((e.stats().cancelled_prefills, e.stats().rollbacks, e.stats().full_reprefills), (1, 0, 0), "a cancelled prefill counts apart, in /health's cancelled_prefills");

    // the same prompt again: an append from where it stopped, no rollback, no re-prefill of what was fed
    let mut c = Collect::default();
    let sum = e.generate(&req, &prompt, &mut c).unwrap();
    let l2 = lines.borrow().last().cloned().unwrap();
    eprintln!("{l2}");
    assert_eq!(field(&l2, "outcome"), "ok");
    assert_eq!((num(&l2, "committed"), num(&l2, "lcp"), num(&l2, "prefilled_tokens")), (2 * 4096, 2 * 4096, n - 2 * 4096), "{l2}");
    assert_eq!((field(&l2, "rollback"), field(&l2, "full_reprefill")), ("none".into(), "no".into()), "{l2}");
    assert_eq!(sum.cached_tokens, 2 * 4096);

    // and the reply is the one a cold prefill of the whole prompt gives
    e.forget();
    let mut cold = Collect::default();
    e.generate(&req, &prompt, &mut cold).unwrap();
    let l3 = lines.borrow().last().cloned().unwrap();
    assert_eq!(num(&l3, "prefilled_tokens"), n, "{l3}");
    assert_eq!((&c.reasoning, &c.content), (&cold.reasoning, &cold.content), "resuming a cancelled prefill must not change the greedy reply");
}
