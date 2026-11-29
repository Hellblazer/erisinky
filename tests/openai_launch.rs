// SPDX-License-Identifier: GPL-3.0-or-later
//! The `serve-openai` wiring against the real model (gj36.2.17 S2). Needs the GGUF and Metal, so it is ignored:
//!
//!     INKLING_GGUF=<path to Inkling-2-Mini-Q4_K_M.gguf> cargo test --release --locked --test openai_launch -- --ignored
//!
//! `--effort 0.1` must reach the tokenized prompt, a request's own effort must win, and `--token-log` must get one
//! line per request. One engine is about 16 GiB: nothing else may be running.

use inkling::engine::Engine;
use inkling::openai::engine_api::{EngineApi, JobSink, RealEngine};
use inkling::openai::guard::{Prompt, PromptTokens};
use inkling::openai::launch::{wire, LaunchOptions};
use inkling::openai::parse::Delta;
use inkling::openai::request::parse_chat_request;

struct Quiet;

impl JobSink for Quiet {
    fn cancelled(&self) -> bool {
        false
    }
    fn delta(&mut self, _: Delta) {}
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf> and Metal"]
fn the_effort_flag_reaches_the_tokenized_prompt_and_the_token_log_gets_a_line_per_request() {
    let path = std::env::var("INKLING_GGUF").expect("set INKLING_GGUF");
    let log = std::env::temp_dir().join(format!("inkling-launch-tokenlog-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&log);
    let w = wire(&LaunchOptions {
        model: path.clone(),
        model_name: "inkling-2-mini".into(),
        ctx: 4096,
        effort: "0.1".into(),
        host: "127.0.0.1".into(),
        port: 0,
        token_log: Some(log.to_str().unwrap().to_string()),
        seed: 3,
        park_bytes: 0,
        pin_head: true,
    })
    .unwrap();
    let eng = Engine::load_with(&path, 4096, false);
    let mut real = RealEngine::new(eng, w.tk.clone(), w.real).unwrap();
    let tk = w.tk.get().expect("the engine published the tokenizer");
    let text_of = |ids: &[u32]| String::from_utf8_lossy(&ids.iter().flat_map(|&t| tk.decode_bytes(t)).collect::<Vec<u8>>()).into_owned();

    let req = |extra: &str| parse_chat_request(format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"temperature":0,"max_tokens":8{extra}}}"#).as_bytes()).unwrap();

    let r = req("");
    let ids = w.prompts.tokens(&r).unwrap();
    assert!(text_of(&ids).contains("Thinking effort level: 0.1"), "{}", text_of(&ids));

    let own = req(r#","reasoning_effort":"high""#);
    let ids_own = w.prompts.tokens(&own).unwrap();
    let t = text_of(&ids_own);
    assert!(t.contains("Thinking effort level: 0.9") && !t.contains("Thinking effort level: 0.1"), "{t}");

    for r in [&r, &own] {
        let ids = w.prompts.tokens(r).unwrap();
        let prompt = Prompt::for_request(r, ids, 16384, 4096).unwrap();
        real.generate(r, &prompt, &mut Quiet).unwrap();
    }
    let logged = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<&str> = logged.lines().collect();
    assert_eq!(lines.len(), 2, "one line per request: {logged:?}");
    for l in lines {
        assert!(l.split(' ').all(|t| t.parse::<u32>().is_ok()) && l.split(' ').count() >= 1, "{l:?}");
    }
    let _ = std::fs::remove_file(&log);
}
