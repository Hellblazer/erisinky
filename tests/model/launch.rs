//! The `serve-openai` wiring against the real model: `--effort 0.1` must reach the tokenized prompt, a request's own
//! effort must win, and `--token-log` must get one line per request.

use crate::common::{gguf, text_of};
use crate::rig::Collect;
use inkling::engine::Engine;
use inkling::openai::engine_api::{EngineApi, RealEngine};
use inkling::openai::guard::{Prompt, PromptTokens};
use inkling::openai::launch::{wire, LaunchOptions};
use inkling::openai::request::parse_chat_request;

#[test]
#[ignore = "needs INKLING_GGUF and Metal"]
fn the_effort_flag_reaches_the_tokenized_prompt_and_the_token_log_gets_a_line_per_request() {
    let path = gguf();
    let log = std::env::temp_dir().join(format!("inkling-launch-tokenlog-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&log);
    let w = wire(&LaunchOptions {
        model: path.clone(),
        model_name: "inkling-2-mini".into(),
        ctx: 4096,
        effort: 0.1,
        host: "127.0.0.1".parse().unwrap(),
        port: 0,
        token_log: Some(log.to_str().unwrap().to_string()),
        seed: 3,
        park_bytes: 0,
        pin_head: true,
    });
    let eng = Engine::load_with(&path, 4096, false);
    let mut real = RealEngine::new(eng, w.tk.clone(), w.real).unwrap();
    let tk = w.tk.get().expect("the engine published the tokenizer");

    let req = |extra: &str| parse_chat_request(format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"temperature":0,"max_tokens":8{extra}}}"#).as_bytes()).unwrap();

    let r = req("");
    let ids = w.prompts.tokens(&r).unwrap().0;
    assert!(text_of(tk, &ids).contains("Thinking effort level: 0.1"), "{}", text_of(tk, &ids));

    let own = req(r#","reasoning_effort":"high""#);
    let ids_own = w.prompts.tokens(&own).unwrap().0;
    let t = text_of(tk, &ids_own);
    assert!(t.contains("Thinking effort level: 0.9") && !t.contains("Thinking effort level: 0.1"), "{t}");

    for r in [&r, &own] {
        let ids = w.prompts.tokens(r).unwrap().0;
        let prompt = Prompt::for_request(r, ids, 16384, 4096).unwrap();
        real.generate(r, &prompt, &mut Collect::default()).unwrap();
    }
    let logged = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<&str> = logged.lines().collect();
    assert_eq!(lines.len(), 2, "one line per request: {logged:?}");
    for l in lines {
        assert!(l.split(' ').all(|t| t.parse::<u32>().is_ok()), "a line of token ids: {l:?}");
    }
    let _ = std::fs::remove_file(&log);
}
