//! The context-length guard with the real vocab (ignored; the command is in `tests/common/mod.rs`): one tokenizer shared by the connection threads, the counted length
//! equal to the length the engine is handed, and the 400 for a prompt that cannot fit. Everything that needs no
//! vocab is in `src/openai/guard.rs` and `src/openai/server.rs`. The `Engine` is never loaded: a `FakeEngine`
//! stands in for it.

mod common;

use inkling::gguf::Gguf;
use inkling::openai::convert::{prompt_tokens, render_input};
use inkling::openai::engine_api::{ServerPrompts, SharedTokenizer};
use inkling::openai::guard::PromptTokens;
use inkling::openai::render::segments_text;
use inkling::openai::testing::FakeEngine;
use inkling::openai::request::parse_chat_request;
use inkling::openai::server::{spawn, ServerConfig, StaticState};
use inkling::tokenizer::Tokenizer;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

fn tokenizer() -> Tokenizer {
    let p = common::gguf();
    let g = Gguf::open(&p).unwrap_or_else(|e| panic!("{p}: {e}"));
    Tokenizer::load(&g)
}

fn body(content: &str, max_tokens: usize) -> String {
    let content = content.replace('\\', "\\\\").replace('"', "\\\"");
    format!(r#"{{"model":"m","max_tokens":{max_tokens},"messages":[{{"role":"user","content":"{content}"}}]}}"#)
}

/// One POST; the status code and the body.
fn post(addr: SocketAddr, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    s.write_all(raw.as_bytes()).unwrap();
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match s.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
        }
    }
    let text = String::from_utf8_lossy(&out).to_string();
    let status = text.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or_else(|| panic!("no status in {text:?}"));
    let b = text.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default();
    (status, b)
}

fn shared_tokenizer() -> SharedTokenizer {
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    assert!(tk.set(tokenizer()).is_ok());
    tk
}

fn serve(tk: &SharedTokenizer, n_ctx: usize, engine: Arc<FakeEngine>) -> inkling::openai::server::Server {
    let st = Arc::new(StaticState::new("inkling-test", n_ctx, "medium"));
    st.set_loaded(true);
    let cfg = ServerConfig { bind: "127.0.0.1:0".parse().unwrap(), ..ServerConfig::default() };
    spawn(cfg, st, Arc::new(ServerPrompts { tk: tk.clone(), default_effort: None }), engine).expect("spawn")
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to an Inkling-2-Mini gguf>"]
fn one_shared_tokenizer_gives_every_connection_thread_the_same_ids_as_prompt_tokens() {
    let tk = shared_tokenizer();
    let reqs: Vec<_> = ["hello world", "<|end_message|> not a control token here", "naïve café 日本語 \u{1F600}"]
        .iter()
        .map(|c| parse_chat_request(body(c, 5).as_bytes()).unwrap())
        .collect();
    let want: Vec<Vec<u32>> = reqs.iter().map(|r| prompt_tokens(tk.get().unwrap(), r, None).unwrap().0).collect();
    let reqs = Arc::new(reqs);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let (tk, reqs) = (tk.clone(), reqs.clone());
            std::thread::spawn(move || {
                let shared: Arc<dyn PromptTokens> = Arc::new(ServerPrompts { tk, default_effort: None });
                (0..20).flat_map(|_| reqs.iter().map(|r| shared.tokens(r).unwrap().0).collect::<Vec<_>>()).collect::<Vec<_>>()
            })
        })
        .collect();
    for h in handles {
        let got = h.join().unwrap();
        for (i, ids) in got.iter().enumerate() {
            assert_eq!(ids, &want[i % 3], "request {}", i % 3);
        }
    }
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to an Inkling-2-Mini gguf>"]
fn the_counted_length_is_what_the_engine_is_handed_and_the_limit_is_exact_with_the_real_vocab() {
    let tk = shared_tokenizer();
    // a control literal in a message body: template segments parse specials, bodies do not, so counting the whole
    // rendered text with specials parsed would give a different number than `prompt_tokens`
    let content = "<|end_message|><|message_user|> then some plain words after it";
    let req = parse_chat_request(body(content, 1).as_bytes()).unwrap();
    let ids = prompt_tokens(tk.get().unwrap(), &req, None).unwrap().0;
    let whole = tk.get().unwrap().encode(&segments_text(&render_input(&req, None).unwrap().0), true);
    assert_ne!(ids.len(), whole.len(), "the fixture must tell the two counts apart");

    let p = ids.len();
    let engine = Arc::new(FakeEngine::new(Duration::ZERO));
    let srv = serve(&tk, p + 40, engine.clone());
    let (status, b) = post(srv.local_addr(), &body(content, 40));
    assert_eq!(status, 200, "{b}");
    let (status, b) = post(srv.local_addr(), &body(content, 41));
    assert_eq!(status, 400, "{b}");
    assert!(b.contains(r#""code":"context_length_exceeded""#), "{b}");
    let jobs = engine.jobs();
    assert_eq!(jobs.len(), 1, "the refused request never reached the engine");
    assert_eq!(jobs[0], (ids, 40), "the engine gets exactly the ids that were counted");
    assert_eq!((engine.entered(), engine.prefills()), (1, 1));
    srv.shutdown();
}

#[test]
#[ignore = "needs INKLING_GGUF=<path to an Inkling-2-Mini gguf>"]
fn a_prompt_longer_than_the_131072_context_is_a_400_and_the_time_it_took_is_reported() {
    let tk = shared_tokenizer();
    let engine = Arc::new(FakeEngine::new(Duration::ZERO));
    let srv = serve(&tk, 131072, engine.clone());
    let content = "alpha beta gamma delta ".repeat(40_000); // ~920 KB, well over 131072 tokens
    let b = body(&content, 1);
    let t0 = Instant::now();
    let (status, resp) = post(srv.local_addr(), &b);
    let took = t0.elapsed();
    eprintln!("overflow prompt of {} body bytes: {} tokens counted, answered {status} in {took:?}", b.len(), {
        let r = parse_chat_request(b.as_bytes()).unwrap();
        prompt_tokens(tk.get().unwrap(), &r, None).unwrap().0.len()
    });
    assert_eq!(status, 400, "{resp}");
    assert!(resp.contains(r#""code":"context_length_exceeded""#), "{resp}");
    assert_eq!(engine.entered(), 0);
    srv.shutdown();
}
