// SPDX-License-Identifier: GPL-3.0-or-later
//! Parked contexts on the real engine (bead gj36.3.1). Needs the GGUF and Metal, so the test is ignored:
//!
//!     INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> cargo test --release --locked --test openai_parked -- --ignored
//!
//! One conversation is served twice on one engine: straight through, and with another conversation in between that
//! parks it and then swaps it back. The swapped-back request must prefill exactly what the straight one did and give
//! the same greedy reply: the copy of the full-attention K/V and the snapshot restored beside it are the context.
//! One engine is about 16 GiB: nothing else may be running.

use inkling::engine::Engine;
use inkling::openai::engine_api::{EngineApi, EngineContext, JobSink, RealEngine, RealOptions, ServerPrompts, SharedTokenizer};
use inkling::openai::guard::{Prompt, PromptTokens};
use inkling::openai::parse::Delta;
use inkling::openai::request::parse_chat_request;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

#[derive(Default)]
struct Collect {
    text: String,
}

impl JobSink for Collect {
    fn cancelled(&self) -> bool {
        false
    }
    fn delta(&mut self, d: Delta) {
        match d {
            Delta::Reasoning(s) => self.text += &format!("<r>{s}"),
            Delta::Content(s) => self.text += &s,
            Delta::ToolCall(_) => {}
        }
    }
}

fn word<'a>(line: &'a str, key: &str) -> &'a str {
    line.split(' ').find_map(|kv| kv.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("no {key} in {line}"))
}

fn num(line: &str, key: &str) -> usize {
    word(line, key).parse().unwrap()
}

/// About `n` sentences of text that no other conversation shares (the number is the conversation's).
fn long_text(who: u32, n: u32) -> String {
    (0..n).map(|i| format!("Item {i} of list {who}: the quick brown fox number {} jumps over lazy dog {}. ", i * 7 + who, i * 13 + who)).collect()
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf> and Metal"]
fn a_swapped_back_context_prefills_what_a_live_one_would_and_replies_the_same() {
    let path = std::env::var("INKLING_GGUF").expect("set INKLING_GGUF");
    let max_ctx = 8192;
    let eng = Engine::load_with(&path, max_ctx, false);
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    let prompts = ServerPrompts { tk: tk.clone(), default_effort: Some(0.2) };
    let lines = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = lines.clone();
    let opts = RealOptions { token_log: None, seed: 7, park_bytes: 3 << 30, pin_head: true };
    let mut e = RealEngine::new(eng, tk, opts).unwrap().with_log(move |l| sink.borrow_mut().push(l.to_string()));

    let run = |e: &mut RealEngine, messages: &str| -> (String, String) {
        let body = format!(r#"{{"model":"m","messages":{messages},"temperature":0,"max_tokens":24}}"#);
        let req = parse_chat_request(body.as_bytes()).unwrap();
        let ids = prompts.tokens(&req).unwrap();
        let prompt = Prompt::for_request(&req, ids, 16384, max_ctx).unwrap();
        let mut c = Collect::default();
        e.generate(&req, &prompt, &mut c).unwrap();
        let line = lines.borrow().last().cloned().unwrap();
        eprintln!("{line}\n  -> {:?}", c.text.chars().take(70).collect::<String>());
        (c.text, line)
    };
    let a1_msgs = format!(r#"[{{"role":"user","content":"{}"}}]"#, long_text(1, 140));
    let b1_msgs = format!(r#"[{{"role":"user","content":"{}"}}]"#, long_text(2, 150));
    let a2_msgs = |reply: &str| {
        let reply = reply.replace("<r>", "").replace('"', "'");
        format!(r#"[{{"role":"user","content":"{}"}},{{"role":"assistant","content":"{}"}},{{"role":"user","content":"And the last item?"}}]"#, long_text(1, 140), reply.trim())
    };

    // A request that is the context's own tokens (prompt and reply) and a few more: an append, which needs the conv
    // state of the context's very end and so only works when the snapshot at the end came back with the K/V.
    let suffix = prompts.tokens(&parse_chat_request(br#"{"model":"m","messages":[{"role":"user","content":"And the last item?"}],"temperature":0,"max_tokens":24}"#).unwrap()).unwrap();
    let run_append = |e: &mut RealEngine, base: &[u32]| -> (String, String) {
        let ids: Vec<u32> = base.iter().chain(suffix.iter()).copied().collect();
        let req = parse_chat_request(br#"{"model":"m","messages":[{"role":"user","content":"x"}],"temperature":0,"max_tokens":24}"#).unwrap();
        let prompt = Prompt { ids, max_tokens: 24, clamp: false, head: 0 };
        let mut c = Collect::default();
        e.generate(&req, &prompt, &mut c).unwrap();
        let line = lines.borrow().last().cloned().unwrap();
        eprintln!("{line}\n  -> {:?}", c.text.chars().take(70).collect::<String>());
        (c.text, line)
    };

    // 1. an append: A1 then A1 + reply + suffix, straight through; then with B in between
    let (a1x, l1x) = run(&mut e, &a1_msgs);
    assert!(num(&l1x, "prompt_tokens") > 2048, "long enough to be parked: {l1x}");
    let a1_ids = e.cache().committed().to_vec();
    let (appx, lappx) = run_append(&mut e, &a1_ids);
    assert_eq!(e.cache().stats().swaps, 0);
    assert_eq!(num(&lappx, "committed"), num(&lappx, "lcp"), "an append: {lappx}");
    e.forget();
    let (a1y, l1y) = run(&mut e, &a1_msgs);
    assert_eq!(a1y, a1x, "a cold prefill of the same prompt gives the same greedy reply");
    assert_eq!(num(&l1y, "prefilled_tokens"), num(&l1y, "prompt_tokens"));
    run(&mut e, &b1_msgs);
    let st = e.cache().stats();
    assert_eq!((st.parks, st.swaps), (1, 0), "{st:?}: A was parked when B arrived");
    let parked_a = e.cache().parked_bytes();
    let (appy, lappy) = run_append(&mut e, &a1_ids);
    let st = e.cache().stats();
    assert_eq!((st.parks, st.swaps), (2, 1), "{st:?}: A swapped in, B parked");
    assert_eq!(num(&lappy, "prefilled_tokens"), suffix.len(), "{lappy}");
    assert_eq!(num(&lappy, "prefilled_tokens"), num(&lappx, "prefilled_tokens"), "{lappx}\n{lappy}");
    assert_eq!((num(&lappy, "committed"), num(&lappy, "lcp")), (num(&lappx, "committed"), num(&lappx, "lcp")), "{lappy}");
    assert_eq!(appy, appx, "the swapped-back context carries on as the live one did");
    assert!((word(&lappy, "swapped"), word(&lappx, "swapped")) == ("yes", "no"), "the request line says which request swapped:\n{lappx}\n{lappy}");
    let es = e.stats();
    assert_eq!((es.parks, es.swaps, es.evictions, es.park_skips, es.parked_entries), (2, 1, 0, 0, 1), "/health's numbers: {es:?}");
    assert_eq!(es.parked_bytes, e.cache().parked_bytes());

    // 2. a request that diverges inside the last turn (the client leaves the reasoning out of the reply it sends back):
    // a rollback to a checkpoint that came back with the context
    e.forget();
    run(&mut e, &a1_msgs);
    let (a2x, l2x) = run(&mut e, &a2_msgs(&a1x));
    e.forget();
    run(&mut e, &a1_msgs);
    run(&mut e, &b1_msgs);
    let (a2y, l2y) = run(&mut e, &a2_msgs(&a1y));
    assert_eq!(e.cache().stats().swaps, 2, "one swap in each of the two runs with B in between");
    assert!(!l2x.contains("rollback=none"), "a rollback: {l2x}");
    assert_eq!(num(&l2y, "prefilled_tokens"), num(&l2x, "prefilled_tokens"), "the swap-in leaves the same suffix as the live context had\n{l2x}\n{l2y}");
    assert!(num(&l2y, "prefilled_tokens") * 4 < num(&l2y, "prompt_tokens"), "{l2y}");
    assert_eq!(a2y, a2x, "the swapped-back context replies as the live one did");

    // sizes: the K/V is 32 KiB a token, and an entry is that plus the snapshots
    let kv_tok = e.ctx().kv_size(1);
    let snap = e.ctx().snapshot_size();
    eprintln!("kv bytes/token {kv_tok}, snapshot bytes {snap}, parked A {parked_a} (prompt {} tokens), parked B {}", num(&l1y, "prompt_tokens"), e.cache().parked_bytes());
    assert_eq!(kv_tok, 32 * 1024);
    let n_a = num(&l1y, "prompt_tokens") + 24;
    assert!(parked_a >= n_a * kv_tok && parked_a <= n_a * kv_tok + 3 * snap + 24 * kv_tok, "A's entry is its K/V plus snapshots: {parked_a}");
}
