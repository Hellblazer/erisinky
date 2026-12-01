// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! What the model tests share: a `RealEngine` with the prompts and the request log of the serve path, and a sink that
//! keeps what a request streamed.

use phlegethon::engine::Engine;
use phlegethon::openai::engine_api::{EngineApi, EngineCtx, GenSummary, JobSink, RealEngine, RealOptions, ServerPrompts, SharedTokenizer};
use phlegethon::openai::guard::{Prompt, PromptTokens};
use phlegethon::openai::parse::Delta;
use phlegethon::openai::request::{parse_chat_request, ChatRequest};
use phlegethon::tokenizer::Tokenizer;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

static ENGINE: Mutex<()> = Mutex::new(());

thread_local! {
    static HELD: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
}

/// Takes the process-wide engine lock for the rest of the test's thread, unless this thread has it: an engine is about
/// 16 GiB, so no two tests may hold one at once, whatever `--test-threads` says. The lock is released when the thread
/// ends, after the test's engine is dropped. Every load in this binary goes through `load_engine` or `Serve::load`;
/// a test that starts the `phlegethon` binary (`weight_chunks`) calls this first.
pub fn one_engine() {
    HELD.with(|h| {
        let mut h = h.borrow_mut();
        if h.is_none() {
            *h = Some(ENGINE.lock().unwrap_or_else(|e| e.into_inner()));
        }
    });
}

/// The model with a `max_ctx` context, K/V in fp16. `allow_hgemm = false` keeps the fp16 tensor prefill off.
pub fn load_engine(max_ctx: usize, allow_hgemm: bool) -> Engine {
    one_engine();
    Engine::load_opts(&crate::common::gguf(), max_ctx, false, allow_hgemm)
}

/// A context over `eng`, with the tokenizer of its GGUF published.
pub fn engine_ctx(eng: Engine) -> EngineCtx {
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    assert!(tk.set(Tokenizer::load(&eng.g)).is_ok());
    EngineCtx::new(eng, tk)
}

/// What a request streamed.
#[derive(Default, Debug, PartialEq)]
pub struct Collect {
    pub reasoning: String,
    pub content: String,
    pub calls: usize,
}

impl Collect {
    /// The reasoning and the content as one text.
    pub fn text(&self) -> String {
        format!("{}{}", self.reasoning, self.content)
    }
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

/// A chat body for `messages` (a JSON array), greedy, with `extra` members (each starting with a comma) after them.
pub fn chat(messages: &str, max_tokens: usize, extra: &str) -> String {
    format!(r#"{{"model":"m","messages":{messages},"temperature":0,"max_tokens":{max_tokens}{extra}}}"#)
}

/// The real engine as `serve-openai` runs it, behind its prompts, with the one-line log of each request kept.
pub struct Serve {
    pub e: RealEngine,
    prompts: ServerPrompts,
    lines: Rc<RefCell<Vec<String>>>,
    max_ctx: usize,
}

impl Serve {
    /// Loads the model with a `max_ctx` context. Requests that send no `seed` draw from seed 7, and the default
    /// effort is 0.2.
    pub fn load(max_ctx: usize, park_bytes: usize, pin_head: bool) -> Serve {
        let eng = load_engine(max_ctx, true);
        let tk: SharedTokenizer = Arc::new(OnceLock::new());
        let prompts = ServerPrompts { tk: tk.clone(), default_effort: Some(0.2) };
        let lines = Rc::new(RefCell::new(Vec::<String>::new()));
        let sink = lines.clone();
        let e = RealEngine::new(eng, tk, RealOptions { token_log: None, seed: 7, park_bytes, pin_head }).unwrap().with_log(move |l| sink.borrow_mut().push(l.to_string()));
        Serve { e, prompts, lines, max_ctx }
    }

    /// The request and the prompt the connection thread would hand the engine.
    pub fn parse(&self, body: &str) -> (ChatRequest, Prompt) {
        let req = parse_chat_request(body.as_bytes()).unwrap();
        let ids = self.prompts.tokens(&req).unwrap().0;
        let prompt = Prompt::for_request(&req, ids, 16384, self.max_ctx).unwrap();
        (req, prompt)
    }

    /// The prompt tokens of `body` as the server counts them.
    pub fn ids(&self, body: &str) -> Vec<u32> {
        self.parse(body).1.ids
    }

    /// One request into `sink`: how it ended and its log line.
    pub fn generate(&mut self, req: &ChatRequest, prompt: &Prompt, sink: &mut dyn JobSink) -> (GenSummary, String) {
        let sum = self.e.generate(req, prompt, sink).unwrap();
        let line = self.lines.borrow().last().cloned().unwrap();
        (sum, line)
    }

    /// One request, its output, how it ended and its log line (which is printed with the start of the output).
    pub fn run(&mut self, body: &str) -> (Collect, GenSummary, String) {
        let (req, prompt) = self.parse(body);
        let mut c = Collect::default();
        let (sum, line) = self.generate(&req, &prompt, &mut c);
        eprintln!("{line}\n  -> reasoning {:?} content {:?}", c.reasoning.chars().take(60).collect::<String>(), c.content.chars().take(60).collect::<String>());
        (c, sum, line)
    }

    /// Every request's log line so far.
    pub fn lines(&self) -> Vec<String> {
        self.lines.borrow().clone()
    }
}
