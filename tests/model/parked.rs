// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Parked contexts on the real engine. One conversation is served twice on one engine: straight through, and with
//! another conversation in between that parks it and then swaps it back. The swapped-back request must prefill exactly
//! what the straight one did and give the same greedy reply: the copy of the full-attention K/V and the snapshot
//! restored beside it are the context.

use crate::common::{field, num};
use crate::rig::{chat, Collect, Serve};
use phlegethon::openai::engine_api::{EngineApi, EngineContext};
use phlegethon::openai::guard::Prompt;

/// About `n` sentences of text that no other conversation shares (the number is the conversation's).
fn long_text(who: u32, n: u32) -> String {
    (0..n).map(|i| format!("Item {i} of list {who}: the quick brown fox number {} jumps over lazy dog {}. ", i * 7 + who, i * 13 + who)).collect()
}

#[test]
#[ignore = "needs INKLING_GGUF and Metal"]
fn a_swapped_back_context_prefills_what_a_live_one_would_and_replies_the_same() {
    let mut s = Serve::load(8192, 3 << 30, true);
    let run = |s: &mut Serve, messages: &str| -> (Collect, String) {
        let (c, _, line) = s.run(&chat(messages, 24, ""));
        (c, line)
    };
    let a1_msgs = format!(r#"[{{"role":"user","content":"{}"}}]"#, long_text(1, 140));
    let b1_msgs = format!(r#"[{{"role":"user","content":"{}"}}]"#, long_text(2, 150));
    let a2_msgs = |reply: &Collect| {
        let reply = reply.text().replace('"', "'");
        format!(r#"[{{"role":"user","content":"{}"}},{{"role":"assistant","content":"{}"}},{{"role":"user","content":"And the last item?"}}]"#, long_text(1, 140), reply.trim())
    };

    // A request that is the context's own tokens (prompt and reply) and a few more: an append, which needs the conv
    // state of the context's very end and so only works when the snapshot at the end came back with the K/V.
    let suffix = s.ids(&chat(r#"[{"role":"user","content":"And the last item?"}]"#, 24, ""));
    let run_append = |s: &mut Serve, base: &[u32]| -> (Collect, String) {
        let ids: Vec<u32> = base.iter().chain(suffix.iter()).copied().collect();
        let (req, _) = s.parse(&chat(r#"[{"role":"user","content":"x"}]"#, 24, ""));
        let mut c = Collect::default();
        let (_, line) = s.generate(&req, &Prompt { ids, max_tokens: 24, clamp: false, head: 0 }, &mut c);
        eprintln!("{line}\n  -> {:?}", c.text().chars().take(70).collect::<String>());
        (c, line)
    };

    // 1. an append: A1 then A1 + reply + suffix, straight through; then with B in between
    let (a1x, l1x) = run(&mut s, &a1_msgs);
    assert!(num(&l1x, "prompt_tokens") > 2048, "long enough to be parked: {l1x}");
    let a1_ids = s.e.cache().committed().to_vec();
    let (appx, lappx) = run_append(&mut s, &a1_ids);
    assert_eq!(s.e.cache().stats().swaps, 0);
    assert_eq!(num(&lappx, "committed"), num(&lappx, "lcp"), "an append: {lappx}");
    s.e.forget();
    let (a1y, l1y) = run(&mut s, &a1_msgs);
    assert_eq!(a1y, a1x, "a cold prefill of the same prompt gives the same greedy reply");
    assert_eq!(num(&l1y, "prefilled_tokens"), num(&l1y, "prompt_tokens"));
    run(&mut s, &b1_msgs);
    let st = s.e.cache().stats();
    assert_eq!((st.parks, st.swaps), (1, 0), "{st:?}: A was parked when B arrived");
    let parked_a = s.e.cache().parked_bytes();
    let (appy, lappy) = run_append(&mut s, &a1_ids);
    let st = s.e.cache().stats();
    assert_eq!((st.parks, st.swaps), (2, 1), "{st:?}: A swapped in, B parked");
    assert_eq!(num(&lappy, "prefilled_tokens"), suffix.len(), "{lappy}");
    assert_eq!(num(&lappy, "prefilled_tokens"), num(&lappx, "prefilled_tokens"), "{lappx}\n{lappy}");
    assert_eq!((num(&lappy, "committed"), num(&lappy, "lcp")), (num(&lappx, "committed"), num(&lappx, "lcp")), "{lappy}");
    assert_eq!(appy, appx, "the swapped-back context carries on as the live one did");
    assert_eq!((field(&lappy, "swapped"), field(&lappx, "swapped")), ("yes", "no"), "the request line says which request swapped:\n{lappx}\n{lappy}");
    let es = s.e.stats();
    assert_eq!((es.parks, es.swaps, es.evictions, es.park_skips, es.parked_entries), (2, 1, 0, 0, 1), "/health's numbers: {es:?}");
    assert_eq!(es.parked_bytes, s.e.cache().parked_bytes());

    // 2. a request that diverges inside the last turn (the client leaves the reasoning out of the reply it sends back):
    // a rollback to a checkpoint that came back with the context
    s.e.forget();
    run(&mut s, &a1_msgs);
    let (a2x, l2x) = run(&mut s, &a2_msgs(&a1x));
    s.e.forget();
    run(&mut s, &a1_msgs);
    run(&mut s, &b1_msgs);
    let (a2y, l2y) = run(&mut s, &a2_msgs(&a1y));
    assert_eq!(s.e.cache().stats().swaps, 2, "one swap in each of the two runs with B in between");
    assert!(!l2x.contains("rollback=none"), "a rollback: {l2x}");
    assert_eq!(num(&l2y, "prefilled_tokens"), num(&l2x, "prefilled_tokens"), "the swap-in leaves the same suffix as the live context had\n{l2x}\n{l2y}");
    assert!(num(&l2y, "prefilled_tokens") * 4 < num(&l2y, "prompt_tokens"), "{l2y}");
    assert_eq!(a2y, a2x, "the swapped-back context replies as the live one did");

    // sizes: the K/V is 32 KiB a token, and an entry is that plus the snapshots
    let kv_tok = s.e.ctx().kv_size(1);
    let snap = s.e.ctx().snapshot_size();
    eprintln!("kv bytes/token {kv_tok}, snapshot bytes {snap}, parked A {parked_a} (prompt {} tokens), parked B {}", num(&l1y, "prompt_tokens"), s.e.cache().parked_bytes());
    assert_eq!(kv_tok, 32 * 1024);
    let n_a = num(&l1y, "prompt_tokens") + 24;
    assert!(parked_a >= n_a * kv_tok && parked_a <= n_a * kv_tok + 3 * snap + 24 * kv_tok, "A's entry is its K/V plus snapshots: {parked_a}");
}
