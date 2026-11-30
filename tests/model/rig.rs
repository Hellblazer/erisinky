//! What the model tests share: a `RealEngine` with the prompts and the request log of the serve path, and a sink that
//! keeps what a request streamed.

use inkling::engine::Engine;
use inkling::openai::engine_api::{EngineApi, EngineCtx, GenSummary, JobSink, RealEngine, RealOptions, ServerPrompts, SharedTokenizer};
use inkling::openai::guard::{Prompt, PromptTokens};
use inkling::openai::parse::Delta;
use inkling::openai::request::{parse_chat_request, ChatRequest};
use inkling::tokenizer::Tokenizer;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

/// True when `eng` has the M5 fp16 tensor path with the quad accumulator layout, which the batch, persona and 256K
/// kernels need. Otherwise the test is skipped with a line on stderr, or fails when `INKLING_REQUIRE_M5` is set.
pub fn has_quad(eng: &Engine) -> bool {
    if eng.quad_hgemm() {
        return true;
    }
    assert!(std::env::var_os("INKLING_REQUIRE_M5").is_none(), "INKLING_REQUIRE_M5 is set and this device has no M5 fp16 tensor path");
    eprintln!("skipped: needs the M5 fp16 tensor path (quad layout), which this device lacks");
    false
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
        let eng = Engine::load_with(&crate::common::gguf(), max_ctx, false);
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
