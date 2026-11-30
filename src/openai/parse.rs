//! Output parser for the OpenAI-compatible endpoint (RDR-017 P1, bead gj36.2.4).
//!
//! Turns the generated token stream of one assistant turn into `reasoning_content`, `content` and
//! `tool_calls` deltas, one `push` per token. The block layout is the one T (the GGUF chat template)
//! renders: `<|message_model|>` opens every block, the block kind follows
//! (`<|content_thinking|>`, `<|content_text|>`, or `NAME<|content_invoke_tool_json|>`), and
//! `<|end_message|>` closes it; `<|content_model_end_sampling|>` (EOS) ends the turn.
//!
//! The JSON section at the bottom wraps `render.rs`'s serializer for tool-call arguments, so what this
//! parser hands to the client is, byte for byte, what the renderer writes back on the next request.

use crate::multistream::{parse_json, JVal};
use crate::tokenizer::Tokenizer;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

/// Ids of the protocol tokens the parser dispatches on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Specials {
    pub message_model: u32,
    pub content_thinking: u32,
    pub content_text: u32,
    pub invoke_json: u32,
    pub invoke_text: u32,
    pub end_message: u32,
    pub eos: u32,
}

impl Specials {
    /// The ids in the Inkling-2-Mini GGUF vocab, checked against the vocab by `real_vocab_matches_inkling_ids`.
    pub const INKLING: Specials = Specials {
        message_model: 200001,
        content_thinking: 200008,
        content_text: 200004,
        invoke_json: 200049,
        invoke_text: 200057,
        end_message: 200010,
        eos: 200006,
    };

    /// Resolve the ids from a loaded tokenizer. Fails when a name is not exactly one special token, or
    /// when `<|content_model_end_sampling|>` is not the tokenizer's EOS.
    pub fn from_tokenizer(tk: &Tokenizer) -> Result<Specials, String> {
        let one = |name: &str| -> Result<u32, String> {
            let ids = tk.encode(name, true);
            match ids.as_slice() {
                [id] if tk.is_special(*id) => Ok(*id),
                _ => Err(format!("{name} is not a single special token in this vocab: {ids:?}")),
            }
        };
        let s = Specials {
            message_model: one("<|message_model|>")?,
            content_thinking: one("<|content_thinking|>")?,
            content_text: one("<|content_text|>")?,
            invoke_json: one("<|content_invoke_tool_json|>")?,
            invoke_text: one("<|content_invoke_tool_text|>")?,
            end_message: one("<|end_message|>")?,
            eos: one("<|content_model_end_sampling|>")?,
        };
        if s.eos != tk.eos {
            return Err(format!("<|content_model_end_sampling|> is {} but the tokenizer EOS is {}", s.eos, tk.eos));
        }
        Ok(s)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// Position among this turn's tool calls (the `index` of a streamed `tool_calls` delta).
    pub index: usize,
    /// `call_<server start ms, hex>_<counter, hex>`, unique for the life of the process.
    pub id: String,
    pub name: String,
    /// The `args` object, key-sorted at the top level and compact, as T renders it back.
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    ToolCalls,
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Before the first block, or after `<|end_message|>`.
    Idle,
    /// After `<|message_model|>`: collects the tool name until a `<|content_*|>` token.
    Header,
    Thinking,
    Text,
    ToolJson,
    ToolText,
}

/// Incremental parser for one assistant turn. Feed every generated id, in order, with its token bytes
/// (`Tokenizer::decode_bytes`), then call `finish` once.
pub struct OutputParser {
    sp: Specials,
    mode: Mode,
    /// Undecoded tail of a UTF-8 sequence split across tokens (Thinking, Text, Idle, ToolText).
    buf: Vec<u8>,
    header: Vec<u8>,
    body: Vec<u8>,
    hint: String,
    n_calls: usize,
    eos_seen: bool,
    warnings: Vec<String>,
    /// `<|content_invoke_tool_json|>` blocks that did not parse and were passed through as content (bead qa5c).
    malformed_calls: usize,
}

impl OutputParser {
    pub fn new(sp: Specials) -> OutputParser {
        OutputParser {
            sp,
            mode: Mode::Idle,
            buf: Vec::new(),
            header: Vec::new(),
            body: Vec::new(),
            hint: String::new(),
            n_calls: 0,
            eos_seen: false,
            warnings: Vec::new(),
            malformed_calls: 0,
        }
    }

    /// True once EOS has been pushed; later tokens are ignored.
    pub fn is_done(&self) -> bool {
        self.eos_seen
    }

    /// How many tool-call blocks (`<|content_invoke_tool_json|>`) were malformed: not JSON, not an object, or no
    /// object `args`. Each was passed through as content with a WARN. A block that the token budget (`max_tokens`) or
    /// the context cut inside its JSON is counted too: the parser cannot tell a model that wrote bad JSON from one
    /// that was stopped, so a client that sets a small `max_tokens` raises the count. The server counts them (`/health`
    /// `malformed_tool_calls`) and each request line carries its own count (`malformed_calls`).
    pub fn malformed_calls(&self) -> usize {
        self.malformed_calls
    }

    /// Every WARN line this parser has logged, in order.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn push(&mut self, tok: u32, bytes: &[u8]) -> Vec<Delta> {
        let mut out = Vec::new();
        if self.eos_seen {
            return out;
        }
        let sp = self.sp;
        if tok == sp.message_model {
            self.close_block(&mut out);
            self.mode = Mode::Header;
            self.header.clear();
        } else if tok == sp.end_message {
            self.close_block(&mut out);
            self.mode = Mode::Idle;
        } else if tok == sp.eos {
            self.close_block(&mut out);
            self.mode = Mode::Idle;
            self.eos_seen = true;
        } else if tok == sp.content_thinking || tok == sp.content_text {
            self.close_unless_header(&mut out);
            self.header.clear();
            self.mode = if tok == sp.content_thinking { Mode::Thinking } else { Mode::Text };
        } else if tok == sp.invoke_json {
            self.hint = self.take_hint(&mut out);
            self.body.clear();
            self.mode = Mode::ToolJson;
        } else if tok == sp.invoke_text {
            self.hint = self.take_hint(&mut out);
            let why = if self.hint.is_empty() { String::new() } else { format!(" (tool {})", self.hint) };
            self.warn(format!("<|content_invoke_tool_text|> block{why} passed through as content"));
            self.mode = Mode::ToolText;
        } else {
            self.emit_bytes(bytes, &mut out);
        }
        out
    }

    /// End of generation. Flushes an open block. The reason is `Length` unless EOS was pushed;
    /// after EOS it is `ToolCalls` when at least one tool call parsed, else `Stop`.
    pub fn finish(&mut self) -> (Vec<Delta>, FinishReason) {
        let mut out = Vec::new();
        self.close_block(&mut out);
        self.mode = Mode::Idle;
        let reason = if !self.eos_seen {
            FinishReason::Length
        } else if self.n_calls > 0 {
            FinishReason::ToolCalls
        } else {
            FinishReason::Stop
        };
        (out, reason)
    }

    fn warn(&mut self, msg: String) {
        eprintln!("[inkling] WARN openai output: {msg}");
        self.warnings.push(msg);
    }

    /// A content marker that follows a `<|message_model|>` header keeps the header; one that does not
    /// closes whatever block was open.
    fn close_unless_header(&mut self, out: &mut Vec<Delta>) {
        if self.mode != Mode::Header {
            self.close_block(out);
        }
    }

    /// The tool name for an invoke marker: the header text when the marker follows one, else empty.
    fn take_hint(&mut self, out: &mut Vec<Delta>) -> String {
        if self.mode == Mode::Header {
            String::from_utf8_lossy(&std::mem::take(&mut self.header)).trim().to_string()
        } else {
            self.close_block(out);
            String::new()
        }
    }

    fn emit_bytes(&mut self, bytes: &[u8], out: &mut Vec<Delta>) {
        match self.mode {
            Mode::Header => self.header.extend_from_slice(bytes),
            Mode::ToolJson => self.body.extend_from_slice(bytes),
            _ => {
                self.buf.extend_from_slice(bytes);
                self.drain_utf8(false, out);
            }
        }
    }

    /// Emit the valid UTF-8 prefix of `buf`. An invalid byte becomes U+FFFD at once; an incomplete tail
    /// waits for the next token, unless `last` (block end), when it becomes U+FFFD.
    fn drain_utf8(&mut self, last: bool, out: &mut Vec<Delta>) {
        let mut text = String::new();
        let mut at = 0usize;
        loop {
            match std::str::from_utf8(&self.buf[at..]) {
                Ok(s) => {
                    text.push_str(s);
                    at = self.buf.len();
                    break;
                }
                Err(e) => {
                    let ok = e.valid_up_to();
                    text.push_str(std::str::from_utf8(&self.buf[at..at + ok]).unwrap());
                    at += ok;
                    match e.error_len() {
                        Some(n) => {
                            text.push('\u{FFFD}');
                            at += n;
                        }
                        None => {
                            if last {
                                text.push('\u{FFFD}');
                                at = self.buf.len();
                            }
                            break;
                        }
                    }
                }
            }
        }
        self.buf.drain(..at);
        if text.is_empty() {
            return;
        }
        match self.mode {
            Mode::Thinking => out.push(Delta::Reasoning(text)),
            _ => out.push(Delta::Content(text)),
        }
    }

    fn close_block(&mut self, out: &mut Vec<Delta>) {
        match self.mode {
            Mode::Idle | Mode::Thinking | Mode::Text | Mode::ToolText => self.drain_utf8(true, out),
            Mode::Header => {
                let h = String::from_utf8_lossy(&std::mem::take(&mut self.header)).into_owned();
                if !h.is_empty() {
                    out.push(Delta::Content(h));
                }
            }
            Mode::ToolJson => self.finish_tool_json(out),
        }
    }

    fn finish_tool_json(&mut self, out: &mut Vec<Delta>) {
        let body = String::from_utf8_lossy(&std::mem::take(&mut self.body)).into_owned();
        let hint = std::mem::take(&mut self.hint);
        if body.trim().is_empty() && hint.is_empty() {
            return;
        }
        match parse_tool_json(&body, &hint) {
            Ok((name, arguments)) => {
                let call = ToolCall { index: self.n_calls, id: next_tool_call_id(), name, arguments };
                self.n_calls += 1;
                out.push(Delta::ToolCall(call));
            }
            Err(why) => {
                let who = if hint.is_empty() { String::new() } else { format!(" (tool {hint})") };
                self.malformed_calls += 1;
                self.warn(format!("malformed tool call{who}: {why}; passed through as content"));
                if !body.is_empty() {
                    out.push(Delta::Content(body));
                }
            }
        }
    }
}

/// `{"name":NAME,"args":{...}}` -> (name, canonical arguments). The header text wins as the name;
/// the JSON `name` is the fallback.
fn parse_tool_json(body: &str, hint: &str) -> Result<(String, String), String> {
    let v = parse_json(body.trim())?;
    if !matches!(v, JVal::Obj(_)) {
        return Err("not a JSON object".into());
    }
    let args = match v.get("args") {
        Some(a @ JVal::Obj(_)) => a,
        Some(_) => return Err("\"args\" is not an object".into()),
        None => return Err("no \"args\" member".into()),
    };
    let name = if !hint.is_empty() {
        hint.to_string()
    } else {
        match v.get("name").and_then(|n| n.as_str()) {
            Some(n) if !n.is_empty() => n.to_string(),
            _ => return Err("no tool name".into()),
        }
    };
    Ok((name, tool_call_arguments(args)))
}

// ----------------------------------------------------------------------------- tool_call_id

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);
static START_MS: OnceLock<u128> = OnceLock::new();

fn start_ms() -> u128 {
    *START_MS.get_or_init(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0))
}

/// Pin the id prefix to now. The server calls this once at startup; otherwise the first id does.
pub fn init_tool_call_ids() {
    let _ = start_ms();
}

/// `call_<start ms, hex>_<counter, hex>`. The counter is process-wide and only moves forward,
/// so an id is never issued twice, across requests or threads.
pub fn next_tool_call_id() -> String {
    let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("call_{:x}_{:x}", start_ms(), n)
}

// ----------------------------------------------------------------------------- JSON out (as T renders it)
//
// The serializer is `render.rs`'s (`json_str`, `tojson`, `write_sorted_args`): the arguments this parser hands
// out must be byte-identical to what the renderer writes back (T:115-120), so there is one implementation.

use super::render::{json_str, tojson, write_sorted_args};

/// One JSON string as `tojson` writes it.
pub fn json_string(s: &str) -> String {
    let mut out = String::new();
    json_str(s, &mut out);
    out
}

/// Compact JSON of any value, member order kept unless `sort_keys`.
pub fn to_json_compact(v: &JVal, sort_keys: bool) -> String {
    let mut out = String::new();
    tojson(v, sort_keys, &mut out);
    out
}

/// The `args` object exactly as T renders it (T:115-120, same as render.rs `render_call`): top-level
/// keys sorted by code point, values dumped unsorted so nested objects keep the model's key order.
/// A non-object renders as `{}`.
pub fn tool_call_arguments(args: &JVal) -> String {
    let JVal::Obj(pairs) = args else { return "{}".into() };
    let mut out = String::new();
    write_sorted_args(pairs, &mut out);
    out
}

/// `tool_call_arguments` for an `arguments` string from a request. The result is a fixed point:
/// feeding it back in returns it unchanged.
pub fn canonical_arguments_str(arguments: &str) -> Result<String, String> {
    let v = parse_json(arguments)?;
    match v {
        JVal::Obj(_) => Ok(tool_call_arguments(&v)),
        _ => Err("tool call arguments must be an object".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use std::collections::HashSet;

    const S: Specials = Specials::INKLING;

    /// One piece of a hand-built token stream.
    enum P<'a> {
        Sp(u32),
        T(&'a str),
    }
    use P::*;

    fn lit(id: u32) -> &'static str {
        match id {
            200001 => "<|message_model|>",
            200008 => "<|content_thinking|>",
            200004 => "<|content_text|>",
            200049 => "<|content_invoke_tool_json|>",
            200057 => "<|content_invoke_tool_text|>",
            200010 => "<|end_message|>",
            200006 => "<|content_model_end_sampling|>",
            _ => panic!("no literal for {id}"),
        }
    }

    /// Text is cut into tokens of `chunk` bytes (ids 1000+n, arbitrary), so a chunk size of 1 splits
    /// every multibyte character; specials are one token with their literal text.
    fn stream(parts: &[P], chunk: usize) -> Vec<(u32, Vec<u8>)> {
        let mut v = Vec::new();
        let mut n = 1000u32;
        for p in parts {
            match p {
                Sp(id) => v.push((*id, lit(*id).as_bytes().to_vec())),
                T(s) => {
                    for c in s.as_bytes().chunks(chunk) {
                        v.push((n, c.to_vec()));
                        n += 1;
                    }
                }
            }
        }
        v
    }

    struct Turn {
        reasoning: String,
        content: String,
        calls: Vec<ToolCall>,
        order: Vec<char>, // R, C, T per delta
        reason: FinishReason,
        warnings: usize,
        malformed: usize,
    }

    fn run_stream(toks: &[(u32, Vec<u8>)]) -> Turn {
        let mut p = OutputParser::new(S);
        let mut t = Turn { reasoning: String::new(), content: String::new(), calls: vec![], order: vec![], reason: FinishReason::Stop, warnings: 0, malformed: 0 };
        let mut all = Vec::new();
        for (id, b) in toks {
            all.extend(p.push(*id, b));
        }
        let (rest, reason) = p.finish();
        all.extend(rest);
        for d in all {
            match d {
                Delta::Reasoning(s) => {
                    t.reasoning.push_str(&s);
                    t.order.push('R');
                }
                Delta::Content(s) => {
                    t.content.push_str(&s);
                    t.order.push('C');
                }
                Delta::ToolCall(c) => {
                    t.calls.push(c);
                    t.order.push('T');
                }
            }
        }
        t.reason = reason;
        t.warnings = p.warnings().len();
        t.malformed = p.malformed_calls();
        t
    }

    fn run(parts: &[P]) -> Turn {
        run_stream(&stream(parts, 1))
    }

    fn call(name: &str, args: &str) -> Vec<P<'static>> {
        // leaked so a test can build parts from a formatted string
        let name: &'static str = Box::leak(name.to_string().into_boxed_str());
        let body: &'static str = Box::leak(format!("{{\"name\":\"{name}\",\"args\":{args}}}").into_boxed_str());
        vec![Sp(S.message_model), T(name), Sp(S.invoke_json), T(body), Sp(S.end_message)]
    }

    #[test]
    fn thinking_then_text() {
        let t = run(&[
            Sp(S.message_model), Sp(S.content_thinking), T("Let me think."), Sp(S.end_message),
            Sp(S.message_model), Sp(S.content_text), T("Hello, world."), Sp(S.end_message),
            Sp(S.eos),
        ]);
        assert_eq!(t.reasoning, "Let me think.");
        assert_eq!(t.content, "Hello, world.");
        assert!(t.calls.is_empty());
        assert_eq!(t.reason, FinishReason::Stop);
        // reasoning deltas all precede content deltas, and the markers add nothing of their own
        let first_c = t.order.iter().position(|c| *c == 'C').unwrap();
        assert!(t.order[..first_c].iter().all(|c| *c == 'R'));
        assert!(t.order[first_c..].iter().all(|c| *c == 'C'));
        assert_eq!(t.warnings, 0);
    }

    #[test]
    fn one_tool_call() {
        let mut parts = vec![Sp(S.message_model), Sp(S.content_text), T("Reading."), Sp(S.end_message)];
        parts.extend(call("read_file", r#"{"path":"/tmp/a.txt"}"#));
        parts.push(Sp(S.eos));
        let t = run(&parts);
        assert_eq!(t.content, "Reading.");
        assert_eq!(t.calls.len(), 1);
        assert_eq!(t.calls[0].index, 0);
        assert_eq!(t.calls[0].name, "read_file");
        assert_eq!(t.calls[0].arguments, r#"{"path":"/tmp/a.txt"}"#);
        assert!(t.calls[0].id.starts_with("call_"));
        assert_eq!(t.reason, FinishReason::ToolCalls);
    }

    #[test]
    fn two_tool_calls_in_one_turn() {
        let mut parts = call("read_file", r#"{"path":"a"}"#);
        parts.extend(call("glob", r#"{"pattern":"*.rs"}"#));
        parts.push(Sp(S.eos));
        let t = run(&parts);
        assert_eq!(t.calls.len(), 2);
        assert_eq!((t.calls[0].index, t.calls[1].index), (0, 1));
        assert_eq!((t.calls[0].name.as_str(), t.calls[1].name.as_str()), ("read_file", "glob"));
        assert_ne!(t.calls[0].id, t.calls[1].id);
        assert_eq!(t.reason, FinishReason::ToolCalls);
    }

    #[test]
    fn arguments_are_key_sorted_and_compact() {
        // spaces, shuffled top-level keys, a nested object whose member order must be kept
        let mut parts = call("edit", r#"{ "new": "b", "file": "x.py", "opts": {"z": 1, "a": [1, 2, {"q":null}]}, "old": "a" }"#);
        parts.push(Sp(S.eos));
        let t = run(&parts);
        assert_eq!(t.calls[0].arguments, r#"{"file":"x.py","new":"b","old":"a","opts":{"z":1,"a":[1,2,{"q":null}]}}"#);
    }

    #[test]
    fn non_ascii_arguments_survive_split_tokens() {
        let mut parts = call("search", r#"{"q":"Zürich 東京 🚀","e":"ü"}"#);
        parts.push(Sp(S.eos));
        let t = run(&parts); // one byte per token: every multibyte character is split
        assert_eq!(t.calls[0].arguments, "{\"e\":\"ü\",\"q\":\"Zürich 東京 🚀\"}");
        let whole = run_stream(&stream(&parts, 4096));
        assert_eq!(whole.calls[0].arguments, t.calls[0].arguments);
    }

    #[test]
    fn malformed_json_is_passed_through_with_a_warning() {
        let t = run(&[
            Sp(S.message_model), T("read_file"), Sp(S.invoke_json), T(r#"{"name":"read_file","args":{"path":"#), Sp(S.end_message),
            Sp(S.eos),
        ]);
        assert!(t.calls.is_empty());
        assert_eq!(t.content, r#"{"name":"read_file","args":{"path":"#);
        assert_eq!(t.warnings, 1);
        assert_eq!(t.reason, FinishReason::Stop);
    }

    #[test]
    fn json_of_the_wrong_shape_is_malformed_too() {
        for body in [r#"[1,2]"#, r#"{"name":"f"}"#, r#"{"name":"f","args":"{}"}"#] {
            let t = run(&[Sp(S.message_model), T("f"), Sp(S.invoke_json), T(body), Sp(S.end_message), Sp(S.eos)]);
            assert!(t.calls.is_empty(), "{body}");
            assert_eq!(t.content, body);
            assert_eq!((t.warnings, t.reason), (1, FinishReason::Stop), "{body}");
        }
    }

    #[test]
    fn only_malformed_tool_json_blocks_are_counted_not_good_calls_or_other_warnings() {
        // (bead qa5c) two bad blocks among good ones, a good call alone, a plain text turn, and the text-form block,
        // which warns but is not a JSON block
        let mut parts = call("f", "{}");
        parts.extend([Sp(S.message_model), T("g"), Sp(S.invoke_json), T("{not json"), Sp(S.end_message)]);
        parts.extend(call("h", r#"{"a":1}"#));
        parts.extend([Sp(S.message_model), T("k"), Sp(S.invoke_json), T(r#"{"name":"k","args":[1]}"#), Sp(S.end_message), Sp(S.eos)]);
        let t = run(&parts);
        assert_eq!((t.calls.len(), t.malformed, t.warnings), (2, 2, 2), "{:?}", t.content);
        let mut one = call("f", "{}");
        one.push(Sp(S.eos));
        let t = run(&one);
        assert_eq!((t.calls.len(), t.malformed, t.warnings), (1, 0, 0));
        let t = run(&[Sp(S.message_model), Sp(S.content_text), T("plain"), Sp(S.end_message), Sp(S.eos)]);
        assert_eq!((t.malformed, t.warnings), (0, 0));
        let t = run(&[Sp(S.message_model), T("f"), Sp(S.invoke_text), T("f(1)"), Sp(S.end_message), Sp(S.eos)]);
        assert_eq!((t.malformed, t.warnings), (0, 1), "the text-form block warns but is not a JSON block");
        // a block cut off by the budget is malformed too, and is counted when the turn is flushed
        let t = run(&[Sp(S.message_model), T("f"), Sp(S.invoke_json), T(r#"{"name":"f","args":{"a":"#)]);
        assert_eq!((t.malformed, t.reason), (1, FinishReason::Length));
    }

    #[test]
    fn truncation_is_length() {
        // cut inside text
        let t = run(&[Sp(S.message_model), Sp(S.content_text), T("an unfinished sent")]);
        assert_eq!(t.content, "an unfinished sent");
        assert_eq!(t.reason, FinishReason::Length);
        // cut inside a tool call: the unparsable body is not lost, and length wins
        let t = run(&[Sp(S.message_model), T("f"), Sp(S.invoke_json), T(r#"{"name":"f","args":{"a":"#)]);
        assert!(t.calls.is_empty());
        assert_eq!(t.content, r#"{"name":"f","args":{"a":"#);
        assert_eq!((t.warnings, t.reason), (1, FinishReason::Length));
        // a tool call that finished before the cut is kept, but the turn still reports length
        let mut parts = call("f", "{}");
        parts.extend([Sp(S.message_model), Sp(S.content_text), T("more")]);
        let t = run(&parts);
        assert_eq!(t.calls.len(), 1);
        assert_eq!(t.reason, FinishReason::Length);
    }

    #[test]
    fn a_split_multibyte_character_at_truncation_is_not_dropped_silently() {
        let mut toks = stream(&[Sp(S.message_model), Sp(S.content_text), T("ab")], 1);
        toks.push((7, vec![0xE4, 0xB8])); // two thirds of 世
        let t = run_stream(&toks);
        assert_eq!(t.content, "ab\u{FFFD}");
        assert_eq!(t.reason, FinishReason::Length);
    }

    #[test]
    fn invalid_utf8_does_not_stall_the_stream() {
        let mut toks = stream(&[Sp(S.message_model), Sp(S.content_text)], 1);
        toks.push((7, vec![0xFF]));
        toks.extend(stream(&[T("ok")], 1));
        let t = run_stream(&toks);
        assert_eq!(t.content, "\u{FFFD}ok");
    }

    #[test]
    fn invoke_tool_text_is_content_with_exactly_one_warning() {
        let t = run(&[
            Sp(S.message_model), T("f"), Sp(S.invoke_text), T("f(a=1)"), Sp(S.end_message),
            Sp(S.message_model), Sp(S.content_text), T("after"), Sp(S.end_message),
            Sp(S.eos),
        ]);
        assert!(t.calls.is_empty());
        assert_eq!(t.content, "f(a=1)after");
        assert_eq!(t.warnings, 1);
        assert_eq!(t.reason, FinishReason::Stop);
    }

    #[test]
    fn a_block_without_message_model_still_parses() {
        let t = run(&[Sp(S.content_thinking), T("r"), Sp(S.end_message), Sp(S.content_text), T("c"), Sp(S.eos)]);
        assert_eq!((t.reasoning.as_str(), t.content.as_str()), ("r", "c"));
    }

    #[test]
    fn the_header_names_the_tool_and_the_json_name_is_the_fallback() {
        let t = run(&[Sp(S.message_model), T("from_header"), Sp(S.invoke_json), T(r#"{"name":"from_json","args":{}}"#), Sp(S.end_message), Sp(S.eos)]);
        assert_eq!(t.calls[0].name, "from_header");
        let t = run(&[Sp(S.message_model), Sp(S.invoke_json), T(r#"{"name":"from_json","args":{}}"#), Sp(S.end_message), Sp(S.eos)]);
        assert_eq!(t.calls[0].name, "from_json");
        let t = run(&[Sp(S.message_model), Sp(S.invoke_json), T(r#"{"args":{}}"#), Sp(S.end_message), Sp(S.eos)]);
        assert!(t.calls.is_empty() && t.warnings == 1);
    }

    #[test]
    fn header_text_that_never_meets_a_content_marker_is_kept_as_content() {
        let t = run(&[Sp(S.message_model), T("stray"), Sp(S.end_message), Sp(S.eos)]);
        assert_eq!(t.content, "stray");
        assert_eq!(t.reason, FinishReason::Stop);
    }

    #[test]
    fn eos_ends_the_turn_and_later_tokens_are_ignored() {
        let mut p = OutputParser::new(S);
        p.push(S.message_model, b"");
        p.push(S.content_text, b"");
        assert_eq!(p.push(1000, b"hi"), vec![Delta::Content("hi".into())]);
        assert!(!p.is_done());
        assert!(p.push(S.eos, b"").is_empty());
        assert!(p.is_done());
        assert!(p.push(1001, b"ignored").is_empty());
        assert_eq!(p.finish(), (vec![], FinishReason::Stop));
    }

    #[test]
    fn token_by_token_feeding_emits_a_tool_call_only_at_its_end_message() {
        let body = r#"{"name":"edit","args":{"b":"x","a":"y"}}"#;
        let toks = stream(&[Sp(S.message_model), T("edit"), Sp(S.invoke_json), T(body), Sp(S.end_message), Sp(S.eos)], 1);
        let mut p = OutputParser::new(S);
        let mut calls_after = Vec::new();
        for (i, (id, b)) in toks.iter().enumerate() {
            let d = p.push(*id, b);
            // nothing at all (no content leak either) while the block is open
            if i < toks.len() - 2 {
                assert!(d.is_empty(), "token {i} emitted {d:?}");
            }
            calls_after.push(d.iter().filter(|d| matches!(d, Delta::ToolCall(_))).count());
        }
        assert_eq!(calls_after[toks.len() - 2], 1, "the call comes out with <|end_message|>");
        assert_eq!(calls_after.iter().sum::<usize>(), 1);
        // every chunking gives the same call
        let reference = run_stream(&toks).calls[0].clone();
        for chunk in [2, 3, 5, 7, 1000] {
            let c = run_stream(&stream(&[Sp(S.message_model), T("edit"), Sp(S.invoke_json), T(body), Sp(S.end_message), Sp(S.eos)], chunk));
            assert_eq!((&c.calls[0].name, &c.calls[0].arguments), (&reference.name, &reference.arguments), "chunk {chunk}");
        }
        assert_eq!(reference.arguments, r#"{"a":"y","b":"x"}"#);
    }

    #[test]
    fn a_split_inside_the_tool_call_json_does_not_leak_partial_text() {
        // the cut lands in the middle of "東" inside the arguments
        let mut parts = call("f", r#"{"q":"東京"}"#);
        parts.push(Sp(S.eos));
        let toks = stream(&parts, 1);
        let mut p = OutputParser::new(S);
        let mut seen = Vec::new();
        for (id, b) in &toks {
            seen.extend(p.push(*id, b));
        }
        assert_eq!(seen.len(), 1);
        assert!(matches!(&seen[0], Delta::ToolCall(c) if c.arguments == r#"{"q":"東京"}"#));
    }

    #[test]
    fn utf8_split_across_content_tokens_is_emitted_whole() {
        let toks = stream(&[Sp(S.message_model), Sp(S.content_text), T("a世🚀z")], 1);
        let mut p = OutputParser::new(S);
        let mut pieces = Vec::new();
        for (id, b) in &toks {
            for d in p.push(*id, b) {
                if let Delta::Content(s) = d {
                    pieces.push(s);
                }
            }
        }
        assert_eq!(pieces, vec!["a", "世", "🚀", "z"]);
    }

    #[test]
    fn tool_call_ids_are_unique_across_10000_and_across_threads() {
        let mut seen = HashSet::new();
        for _ in 0..10_000 {
            assert!(seen.insert(next_tool_call_id()));
        }
        let hs: Vec<_> = (0..4).map(|_| std::thread::spawn(|| (0..2500).map(|_| next_tool_call_id()).collect::<Vec<_>>())).collect();
        for h in hs {
            for id in h.join().unwrap() {
                assert!(seen.insert(id), "reissued");
            }
        }
        assert_eq!(seen.len(), 20_000);
        // shape: call_<hex>_<hex>
        let id = next_tool_call_id();
        let parts: Vec<&str> = id.strip_prefix("call_").unwrap().split('_').collect();
        assert_eq!(parts.len(), 2);
        assert!(parts.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())));
        // the same prefix for the whole process
        assert_eq!(next_tool_call_id().split('_').nth(1), id.split('_').nth(1));
    }

    #[test]
    fn tool_calls_parsed_in_one_turn_carry_distinct_ids() {
        let mut parts = Vec::new();
        for _ in 0..50 {
            parts.extend(call("f", "{}"));
        }
        parts.push(Sp(S.eos));
        let t = run(&parts);
        let ids: HashSet<_> = t.calls.iter().map(|c| c.id.clone()).collect();
        assert_eq!(ids.len(), 50);
    }

    // ------------------------------------------------------------------- JSON out

    #[test]
    fn json_string_matches_python_ensure_ascii_false() {
        assert_eq!(json_string("a\"b\\c\n\r\t\u{8}\u{c}\u{1}\u{1f}\u{7f}é"), "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001\\u001f\u{7f}é\"");
    }

    #[test]
    fn json_numbers() {
        // What Python's json.loads then json.dumps print (checked against transformers 5.24.1 for T):
        // an int lexeme stays an int of any size, a float lexeme goes through repr(float).
        let c = |s: &str| to_json_compact(&parse_json(s).unwrap(), false);
        assert_eq!(c("[1, 1.0, -0, -0.0, 2.5, 1e3, -7]"), "[1,1.0,0,-0.0,2.5,1000.0,-7]");
        assert_eq!(c("[0.1, 123456789012]"), "[0.1,123456789012]");
        assert_eq!(c("[1e20, 1.5e-7, 0.0001, 1e-5, 12345.678, 1e16, 100.0]"), "[1e+20,1.5e-07,0.0001,1e-05,12345.678,1e+16,100.0]");
        assert_eq!(c("[123456789012345678, 100000000000000000000, -9007199254740993]"), "[123456789012345678,100000000000000000000,-9007199254740993]");
        assert_eq!(c("[1e400, -1e400]"), "[Infinity,-Infinity]");
    }

    #[test]
    fn sort_keys_flag_only_sorts_when_asked() {
        let v = parse_json(r#"{"b":{"y":1,"x":2},"a":1}"#).unwrap();
        assert_eq!(to_json_compact(&v, false), r#"{"b":{"y":1,"x":2},"a":1}"#);
        assert_eq!(to_json_compact(&v, true), r#"{"a":1,"b":{"x":2,"y":1}}"#);
    }

    #[test]
    fn top_level_sort_is_case_sensitive_code_point_order() {
        let v = parse_json(r#"{"b":1,"B":2,"a":3,"é":4,"z":5,"Z":6}"#).unwrap();
        assert_eq!(tool_call_arguments(&v), r#"{"B":2,"Z":6,"a":3,"b":1,"z":5,"é":4}"#);
    }

    #[test]
    fn duplicate_keys_keep_the_last_value() {
        let v = parse_json(r#"{"a":1,"b":2,"a":3}"#).unwrap();
        assert_eq!(tool_call_arguments(&v), r#"{"a":3,"b":2}"#);
    }

    #[test]
    fn canonical_arguments_are_a_fixed_point() {
        let once = canonical_arguments_str(r#"{ "z": [1, 2.50, "éé"], "a": {"k": true, "j": null} }"#).unwrap();
        assert_eq!(once, r#"{"a":{"k":true,"j":null},"z":[1,2.5,"éé"]}"#);
        assert_eq!(canonical_arguments_str(&once).unwrap(), once);
        assert_eq!(canonical_arguments_str("{}").unwrap(), "{}");
        assert!(canonical_arguments_str("[1]").is_err());
        assert!(canonical_arguments_str("{").is_err());
    }

    // ------------------------------------------------------------------- round trip with T
    //
    // The round trip against the real renderer (render_chat) lives in tests/openai_roundtrip.rs; this module
    // keeps only the token-stream helper the capture test below needs.

    /// Token stream for rendered text: specials by literal, the rest one byte per token.
    fn tokens_of(text: &str) -> Vec<(u32, Vec<u8>)> {
        let marks = [S.message_model, S.content_thinking, S.content_text, S.invoke_json, S.invoke_text, S.end_message, S.eos];
        let mut out = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            for m in marks {
                if let Some(r) = rest.strip_prefix(lit(m)) {
                    out.push((m, lit(m).as_bytes().to_vec()));
                    rest = r;
                    continue 'outer;
                }
            }
            let ch = rest.chars().next().unwrap();
            for b in ch.to_string().bytes() {
                out.push((1000 + b as u32, vec![b]));
            }
            rest = &rest[ch.len_utf8()..];
        }
        out
    }

    // ------------------------------------------------------------------- the thinking-run capture

    /// Every assistant turn of the last request in the real thinking capture, rebuilt as model output
    /// (top-level argument keys reversed) and parsed: the reasoning, content and arguments must come
    /// back as the capture has them.
    #[test]
    fn capture_turns_parse_to_the_captured_messages() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen-code-0.15.6/thinking/run-1.jsonl");
        let text = std::fs::read_to_string(path).unwrap();
        let last = parse_json(text.lines().filter(|l| !l.trim().is_empty()).last().unwrap()).unwrap();
        let msgs = last.get("body").unwrap().get("messages").unwrap().as_arr().unwrap();
        let (mut turns, mut with_reasoning, mut with_content, mut with_calls) = (0, 0, 0, 0);
        for m in msgs {
            if m.get("role").and_then(|r| r.as_str()) != Some("assistant") {
                continue;
            }
            let reasoning = m.get("reasoning_content").and_then(|r| r.as_str()).unwrap_or("");
            let content = m.get("content").and_then(|r| r.as_str()).unwrap_or("");
            let calls = m.get("tool_calls").and_then(|c| c.as_arr()).unwrap_or(&[]);
            let mut s = String::new();
            if !reasoning.is_empty() {
                s += &format!("<|message_model|><|content_thinking|>{reasoning}<|end_message|>");
            }
            if !content.is_empty() {
                s += &format!("<|message_model|><|content_text|>{content}<|end_message|>");
            }
            let mut want = Vec::new();
            for c in calls {
                let f = c.get("function").unwrap();
                let name = f.get("name").unwrap().as_str().unwrap();
                let args = f.get("arguments").unwrap().as_str().unwrap();
                let v = parse_json(args).unwrap();
                let JVal::Obj(pairs) = &v else { panic!("arguments not an object") };
                let reversed: Vec<String> = pairs.iter().rev().map(|(k, x)| format!("{}:{}", json_string(k), to_json_compact(x, false))).collect();
                s += &format!("<|message_model|>{name}<|content_invoke_tool_json|>{{\"name\":{},\"args\":{{{}}}}}<|end_message|>", json_string(name), reversed.join(","));
                want.push((name.to_string(), args.to_string()));
            }
            s += "<|content_model_end_sampling|>";
            let t = run_stream(&tokens_of(&s));
            assert_eq!(t.reasoning, reasoning);
            assert_eq!(t.content, content);
            let got: Vec<(String, String)> = t.calls.iter().map(|c| (c.name.clone(), c.arguments.clone())).collect();
            assert_eq!(got, want);
            assert_eq!(t.warnings, 0);
            assert_eq!(t.reason, if want.is_empty() { FinishReason::Stop } else { FinishReason::ToolCalls });
            turns += 1;
            with_reasoning += !reasoning.is_empty() as usize;
            with_content += !content.is_empty() as usize;
            with_calls += !want.is_empty() as usize;
        }
        // non-vacuity: an independent count over the capture's last request (26 assistant turns, 14 with reasoning,
        // 12 with content, 25 with tool calls) shows each shape was really parsed
        assert_eq!((turns, with_reasoning, with_content, with_calls), (26, 14, 12, 25));
    }

    // ------------------------------------------------------------------- the real vocab (run with INKLING_GGUF set)

    #[test]
    #[ignore = "needs INKLING_GGUF=<path to an Inkling-2-Mini gguf>"]
    fn real_vocab_matches_inkling_ids() {
        let p = std::env::var("INKLING_GGUF").expect("set INKLING_GGUF");
        let g = Gguf::open(&p).unwrap();
        let tk = Tokenizer::load(&g);
        assert_eq!(Specials::from_tokenizer(&tk).unwrap(), Specials::INKLING);
        assert_eq!(tk.eos, 200006);
        for id in [200001u32, 200008, 200004, 200049, 200057, 200010, 200006] {
            assert!(tk.is_special(id));
            assert_eq!(tk.decode_bytes(id), lit(id).as_bytes());
        }
    }
}
