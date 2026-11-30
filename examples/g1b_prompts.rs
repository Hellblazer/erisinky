// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-prompt G1b: writes the three generated prompts of the set (bead qwen-coprocessor-stack-rdm2).
//!
//! ```text
//! g1b_prompts -m MODEL.gguf --out DIR
//! ```
//!
//! Writes `DIR/agentic.txt`, `DIR/source.txt` and `DIR/prose.txt`, each at most `MAX_TOK` tokens (Rust tokenizer),
//! and prints each one's token count. The other two prompts of the set are files already in the repo
//! (`ref/long_prompt.txt`, `ref/g1b/readme.txt`). The rules below were fixed before any G1b run:
//!
//! * agentic: G1a fixture `tests/fixtures/g1a/p0-run1-req08.json` (the last request of
//!   `tests/fixtures/qwen-code-0.15.6/run-1.jsonl`) rendered through the server path, as G1a's request mode does
//!   (`parse_chat_request` -> `render_prompt_segments`, tokenized by `tokenize_segments`), then cut to its tail:
//!   the longest suffix that starts at a `<|message_...|>` control token and is at most `MAX_TOK` tokens. The
//!   whole request (63 tool declarations) is about 42K tokens, so the head would be tool declarations only.
//! * source: `src/tokenizer.rs` from the top, cut at the last line end that keeps it at most `MAX_TOK` tokens; raw
//!   text, no template.
//! * prose: one user message, `Summarize the following text in plain language.`, a blank line, then `LICENSE` from
//!   the top cut at the last paragraph end (blank line) that keeps the rendered chat (server path, no tools) at
//!   most `MAX_TOK` tokens.
//!
//! Only the GGUF header is read; `Engine::load` is never called.

use inkling::gguf::Gguf;
use inkling::openai::convert::render_prompt_segments;
use inkling::openai::render::{segments_text, tokenize_segments};
use inkling::openai::request::parse_chat_request;
use inkling::tokenizer::Tokenizer;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_TOK: usize = 2500;

fn text_of(tk: &Tokenizer, ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|&i| tk.decode_bytes(i)).collect();
    String::from_utf8(bytes).expect("a cut at a control token leaves whole UTF-8")
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\t' => o.push_str("\\t"),
            '\r' => o.push_str("\\r"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// The request body rendered through the server path: (prompt text, token count).
fn render(tk: &Tokenizer, body: &str) -> (String, Vec<u32>) {
    let req = parse_chat_request(body.as_bytes()).unwrap_or_else(|e| panic!("parse: {e}"));
    let segs = render_prompt_segments(&req).unwrap_or_else(|e| panic!("render: {}", e.message));
    (segments_text(&segs), tokenize_segments(tk, &segs))
}

fn agentic(tk: &Tokenizer, root: &Path) -> (String, usize) {
    let body = fs::read_to_string(root.join("tests/fixtures/g1a/p0-run1-req08.json")).unwrap();
    let rest = body.trim_start().strip_prefix('{').expect("fixture is a JSON object");
    let (_, ids) = render(tk, &format!("{{\"model\": \"inkling\", {rest}"));
    let starts = (0..ids.len()).filter(|&i| tk.is_special(ids[i]) && tk.decode_bytes(ids[i]).starts_with(b"<|message_"));
    let cut = starts.filter(|&i| ids.len() - i <= MAX_TOK).min().expect("a message start within the last MAX_TOK tokens");
    (text_of(tk, &ids[cut..]), ids.len() - cut)
}

fn source(tk: &Tokenizer, root: &Path) -> (String, usize) {
    let src = fs::read_to_string(root.join("src/tokenizer.rs")).unwrap();
    let ends: Vec<usize> = src.match_indices('\n').map(|(i, _)| i + 1).collect();
    let mut best = (String::new(), 0);
    for &e in &ends {
        let n = tk.encode(&src[..e], false).len();
        if n > MAX_TOK { break; }
        best = (src[..e].to_string(), n);
    }
    best
}

fn prose(tk: &Tokenizer, root: &Path) -> (String, usize) {
    let lic = fs::read_to_string(root.join("LICENSE")).unwrap();
    let paras: Vec<&str> = lic.split("\n\n").collect();
    let mut best = (String::new(), 0);
    for k in 1..=paras.len() {
        let content = format!("Summarize the following text in plain language.\n\n{}", paras[..k].join("\n\n"));
        let body = format!("{{\"model\": \"inkling\", \"messages\": [{{\"role\": \"user\", \"content\": {}}}]}}", json_str(&content));
        let (text, ids) = render(tk, &body);
        if ids.len() > MAX_TOK { break; }
        best = (text, ids.len());
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mut model, mut out) = (None, None);
    let mut i = 1;
    while i + 1 < args.len() {
        match args[i].as_str() {
            "-m" => model = Some(args[i + 1].clone()),
            "--out" => out = Some(PathBuf::from(&args[i + 1])),
            a => panic!("unknown argument {a}; usage: g1b_prompts -m MODEL.gguf --out DIR"),
        }
        i += 2;
    }
    let (model, out) = (model.expect("-m MODEL.gguf"), out.expect("--out DIR"));
    let g = Gguf::open(&model).unwrap_or_else(|e| panic!("{model}: {e}"));
    let tk = Tokenizer::load(&g);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    fs::create_dir_all(&out).unwrap();
    for (name, (text, n)) in [("agentic", agentic(&tk, root)), ("source", source(&tk, root)), ("prose", prose(&tk, root))] {
        assert!(n > 0 && n <= MAX_TOK, "{name}: {n} tokens");
        fs::write(out.join(format!("{name}.txt")), &text).unwrap();
        println!("{name} {n} tokens {} bytes", text.len());
    }
}
