// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Hal Hildebrand

//! Renderer for exactly T, the GGUF's `tokenizer.chat_template` (6,868 bytes).
//!
//! Input is a small local message model (`Message`, `ToolSpec`, `Effort`) that
//! the request parser maps onto. There is no generation prompt: T ends an
//! assistant turn with `<|content_model_end_sampling|>` and the model emits
//! `<|message_model|>` itself.
//!
//! Output is a list of `Segment`s (`render_segments`): text T itself emits
//! (`Template`, where `<|...|>` literals are control tokens) and text that came
//! from the message (`Body`: content, reasoning, tool-result text, tool names,
//! message names, the JSON of arguments and of tool declarations), which must
//! tokenize as plain text even when it contains a control literal. The server
//! tokenizes with `tokenize_segments`; `render_chat` is the same prompt as one
//! string, for text comparison. This differs from llama.cpp, which parses
//! specials in the whole prompt: a client that sends `<|end_message|>` as
//! content gets those characters as text, not as a control token.
//!
//! References are to T's line numbers (`T:n`). T is rendered by transformers'
//! Jinja environment, so `tojson` is `json.dumps(..., ensure_ascii=False)`:
//! non-ASCII stays as UTF-8 and `<`, `>`, `&`, `'` are not escaped.

use crate::json::{is_int_lexeme, normalize_int_lexeme, JVal};
use std::collections::HashMap;
use std::fmt;
use crate::tokenizer::Tokenizer;

/// A refusal that T itself raises (`raise_exception`), or an input the typed
/// model cannot express. The endpoint maps it to a 400.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderError(pub String);

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RenderError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// One element of an array-form `content`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    /// A string part, or a part whose type is absent, `text` or `input_text`.
    /// A text part with no string `text` maps to `Text(String::new())` (T:82).
    Text(String),
    /// `image`, `input_image` or `image_url`. Rendered as a placeholder token;
    /// only user and tool messages may carry one (T:84-88).
    Image,
    /// `audio`, `input_audio` or `audio_url`: T refuses (T:89-90).
    Audio,
    /// Any other part type: T refuses (T:91-92). Carries the type name.
    Unsupported(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Content {
    /// `content` null or absent: nothing is rendered for it.
    #[default]
    None,
    Text(String),
    Parts(Vec<Part>),
}

/// An assistant tool call. `arguments` must be an already parsed object:
/// T refuses a JSON string (T:107-109), so the request parser parses the
/// string first and a `JVal::Str` reaching the renderer is an error.
#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: JVal,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: Content,
    /// `reasoning_content` (or `reasoning`); only an assistant's is rendered.
    pub reasoning: Option<String>,
    /// The message `name`: appended to a tool or assistant header (T:52-53, 65-66).
    pub name: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: Content) -> Self {
        Message { role, content, reasoning: None, name: None, tool_calls: Vec::new(), tool_call_id: None }
    }
}

/// One tool declaration, flattened from either `{type, function:{..}}` or the
/// bare form (T:26). `kind` is the outer `type` (default "function").
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub kind: Option<String>,
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<JVal>,
}

/// `reasoning_effort`: a string must be one of the named levels (T:6-11);
/// anything else is a number (T:13).
#[derive(Debug, Clone, PartialEq)]
pub enum Effort {
    Named(String),
    Value(f64),
}

/// Effort when the request carries none (T:5).
pub const DEFAULT_EFFORT: f64 = 0.9;

/// Python's `str.strip()` (what T's `trim` filter does): the Unicode White_Space characters Rust's `trim` strips,
/// plus U+001C..U+001F, which Python counts as whitespace and Rust does not.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// The named levels of T's `effort_map` (T:1). The caller trims (`py_strip`).
pub fn effort_value(name: &str) -> Option<f64> {
    Some(match name {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        _ => return None,
    })
}

/// The effort number as T prints it (T:19): `0` for zero, else Python's float repr.
pub fn format_effort(num: f64) -> String {
    if num == 0.0 {
        "0".into()
    } else {
        py_float_repr(num)
    }
}

/// Python's `repr(float)`: shortest round-trip digits, exponent form below
/// 1e-4 and from 1e16.
pub fn py_float_repr(v: f64) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.into();
    }
    let sign = if v.is_sign_negative() { "-" } else { "" };
    if v == 0.0 {
        return format!("{sign}0.0");
    }
    // `{:e}` gives the shortest round-trip digits as `d.ddde<exp>`.
    let sci = format!("{:e}", v.abs());
    let (mant, exp) = sci.split_once('e').expect("{:e} output has an exponent");
    let exp: i32 = exp.parse().expect("exponent is an integer");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let body = if !(-4..16).contains(&exp) {
        let mut o = digits[..1].to_string();
        if digits.len() > 1 {
            o.push('.');
            o.push_str(&digits[1..]);
        }
        format!("{o}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if exp >= 0 {
        let int_len = exp as usize + 1;
        if digits.len() <= int_len {
            format!("{digits}{}.0", "0".repeat(int_len - digits.len()))
        } else {
            format!("{}.{}", &digits[..int_len], &digits[int_len..])
        }
    } else {
        format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
    };
    format!("{sign}{body}")
}

fn err<T>(msg: impl Into<String>) -> Result<T, RenderError> {
    Err(RenderError(msg.into()))
}

/// The `Thinking effort level` system message (T:4-21).
fn effort_message(effort: Option<&Effort>) -> Result<String, RenderError> {
    let num = match effort {
        None => DEFAULT_EFFORT,
        Some(Effort::Named(name)) => match effort_value(py_strip(name)) {
            Some(n) => n,
            None => return err(format!("Unknown reasoning_effort: {name}")),
        },
        Some(Effort::Value(n)) => *n,
    };
    // `num < 0.0 or num > 0.99` is false for NaN, so T lets a NaN through and prints it (`nan`); so does this.
    #[allow(clippy::manual_range_contains)] // `contains` would refuse NaN
    if num < 0.0 || num > 0.99 {
        return err("reasoning_effort must be in [0.0, 0.99]");
    }
    Ok(format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", format_effort(num)))
}

// ----------------------------------------------------------------------------- JSON as Python's json.dumps

/// Python truthiness of a parsed JSON value (T tests `fn.parameters`, `args`).
fn truthy(v: &JVal) -> bool {
    match v {
        JVal::Null => false,
        JVal::Bool(b) => *b,
        JVal::Num(n, _) => *n != 0.0,
        JVal::Str(s) => !s.is_empty(),
        JVal::Arr(a) => !a.is_empty(),
        JVal::Obj(o) => !o.is_empty(),
    }
}

/// `json.dumps(s, ensure_ascii=False)` for one string.
pub(crate) fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A JSON number as Python prints what `json.loads` returned (`json.dumps`). A parsed number keeps its
/// source text: an int lexeme prints as the exact int of any size (`1`, `-0` is `0`, 20 digits stay 20
/// digits) and a float lexeme through `repr(float)` (`1.0`, `100.0`, `-0.0`, `1e+16`); a float that
/// overflows prints as `Infinity` or `-Infinity`, which `json.dumps` writes. A number built in code has no
/// lexeme: integral values print as ints while they fit an i64, anything else as a float repr.
pub(crate) fn json_num(n: f64, lexeme: Option<&str>, out: &mut String) {
    match lexeme {
        Some(l) if is_int_lexeme(l) => out.push_str(&normalize_int_lexeme(l)),
        Some(_) if n.is_infinite() => out.push_str(if n < 0.0 { "-Infinity" } else { "Infinity" }),
        Some(_) => out.push_str(&py_float_repr(n)),
        None if n.fract() == 0.0 && n.abs() < 9.2e18 => out.push_str(&(n as i64).to_string()),
        None => out.push_str(&py_float_repr(n)),
    }
}

/// An object's pairs as a Python dict holds them: a repeated key keeps its
/// first position and its last value.
pub(crate) fn dict_pairs(pairs: &[(String, JVal)]) -> Vec<(&str, &JVal)> {
    let mut at: HashMap<&str, usize> = HashMap::with_capacity(pairs.len());
    let mut out: Vec<(&str, &JVal)> = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        match at.get(k.as_str()) {
            Some(&i) => out[i].1 = v,
            None => {
                at.insert(k, out.len());
                out.push((k, v));
            }
        }
    }
    out
}

/// `value | tojson(separators=(",", ":"))`, with `sort_keys` for the tool
/// declarations (T:36) and without it for argument values (T:117). Sorting is
/// by code point, which is UTF-8 byte order.
pub(crate) fn tojson(v: &JVal, sort_keys: bool, out: &mut String) {
    match v {
        JVal::Null => out.push_str("null"),
        JVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JVal::Num(n, l) => json_num(*n, l.as_deref(), out),
        JVal::Str(s) => json_str(s, out),
        JVal::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                tojson(x, sort_keys, out);
            }
            out.push(']');
        }
        JVal::Obj(pairs) => {
            let mut ps = dict_pairs(pairs);
            if sort_keys {
                ps.sort_by(|a, b| a.0.cmp(b.0));
            }
            write_object(&ps, sort_keys, out);
        }
    }
}

pub(crate) fn write_object(ps: &[(&str, &JVal)], sort_values: bool, out: &mut String) {
    out.push('{');
    for (i, (k, v)) in ps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_str(k, out);
        out.push(':');
        tojson(v, sort_values, out);
    }
    out.push('}');
}

// ----------------------------------------------------------------------------- segments

/// One run of the rendered prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    /// Text T emits itself: control literals in it are control tokens.
    Template(String),
    /// Text that came from the message: always plain text, never parsed for control literals.
    Body(String),
}

impl Segment {
    pub fn text(&self) -> &str {
        match self {
            Segment::Template(s) | Segment::Body(s) => s,
        }
    }
}

/// The segments joined: the prompt as one string, as the reference render produces it.
pub fn segments_text(segs: &[Segment]) -> String {
    segs.iter().map(Segment::text).collect()
}

/// Token ids of a rendered prompt: a `Template` segment with `parse_special = true`, a `Body` segment with
/// `false`. Every `Body` is bounded by control literals of the template (or the prompt's ends), where
/// pre-tokenization splits anyway, so for a prompt whose bodies hold no control literal this equals
/// `tk.encode(&segments_text(segs), true)`.
pub fn tokenize_segments(tk: &Tokenizer, segs: &[Segment]) -> Vec<u32> {
    let mut ids = Vec::new();
    for s in segs {
        match s {
            Segment::Template(t) => ids.extend(tk.encode(t, true)),
            Segment::Body(b) => ids.extend(tk.encode(b, false)),
        }
    }
    ids
}

/// `tokenize_segments`, and how many of the ids come from `segs[..head]`: the head's length in tokens.
pub fn tokenize_segments_head(tk: &Tokenizer, segs: &[Segment], head: usize) -> (Vec<u32>, usize) {
    let head = head.min(segs.len());
    let mut ids = tokenize_segments(tk, &segs[..head]);
    let n = ids.len();
    ids.extend(tokenize_segments(tk, &segs[head..]));
    (ids, n)
}

/// Collects segments, merging neighbours of one kind and dropping empty ones.
#[derive(Default)]
struct Prompt {
    segs: Vec<Segment>,
    /// Set by `mark_head`: the segments before this index are the head of the prompt.
    head: Option<usize>,
    /// Keep the head's last segment apart from what follows, so the head ends on a segment edge (`render_segments_head`).
    split: bool,
}

impl Prompt {
    /// A push may merge into the last segment, except across a head boundary that `split` keeps.
    fn merges(&self) -> bool {
        !(self.split && self.head == Some(self.segs.len()))
    }
    fn template(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let merge = self.merges();
        match self.segs.last_mut() {
            Some(Segment::Template(t)) if merge => t.push_str(s),
            _ => self.segs.push(Segment::Template(s.into())),
        }
    }
    fn body(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let merge = self.merges();
        match self.segs.last_mut() {
            Some(Segment::Body(t)) if merge => t.push_str(s),
            _ => self.segs.push(Segment::Body(s.into())),
        }
    }
    /// The head of the prompt ends here: everything pushed so far.
    fn mark_head(&mut self) {
        self.head = Some(self.segs.len());
    }
}

// ----------------------------------------------------------------------------- the template

const END_MESSAGE: &str = "<|end_message|>";
const END_SAMPLING: &str = "<|content_model_end_sampling|>";

fn role_token(r: Role) -> &'static str {
    match r {
        Role::System => "<|message_system|>",
        Role::User => "<|message_user|>",
        Role::Assistant => "<|message_model|>",
        Role::Tool => "<|message_tool|>",
    }
}

fn nonempty(s: &Option<String>) -> Option<&str> {
    s.as_deref().filter(|s| !s.is_empty())
}

/// T:23-38. The JSON list is one `Body`: it is built from the request's strings.
fn declare_tools(tools: &[ToolSpec], out: &mut Prompt) {
    out.template("<|message_system|>tool_declare<|content_xml|>");
    let mut j = String::from("[");
    for (i, t) in tools.iter().enumerate() {
        if i > 0 {
            j.push(',');
        }
        // The spec's keys are already in sorted order: description, name, parameters, type.
        j.push_str("{\"description\":");
        json_str(nonempty(&t.description).unwrap_or(""), &mut j);
        j.push_str(",\"name\":");
        json_str(&t.name, &mut j);
        j.push_str(",\"parameters\":");
        match &t.parameters {
            Some(p) if truthy(p) => tojson(p, true, &mut j),
            _ => j.push_str("{}"),
        }
        j.push_str(",\"type\":");
        json_str(nonempty(&t.kind).unwrap_or("function"), &mut j);
        j.push('}');
    }
    j.push(']');
    out.body(&j);
    out.template(END_MESSAGE);
}

/// A tool call's `args` object (T:115-120): top-level keys sorted by code point, values dumped unsorted so
/// nested objects keep their member order. The output parser (`parse.rs`) hands the client the same text.
pub(crate) fn write_sorted_args(pairs: &[(String, JVal)], out: &mut String) {
    let mut ps = dict_pairs(pairs);
    ps.sort_by(|a, b| a.0.cmp(b.0));
    write_object(&ps, false, out);
}

/// One tool call (T:98-120): the name and the `{"name":..,"args":{..}}` JSON are `Body`.
fn render_call(msg: &Message, tc: &ToolCall, out: &mut Prompt) -> Result<(), RenderError> {
    if let Some(n) = nonempty(&msg.name) {
        if n != tc.name {
            return err(format!("assistant name {n} does not match its tool call {}", tc.name));
        }
    }
    let pairs: &[(String, JVal)] = match &tc.arguments {
        v if !truthy(v) => &[],
        JVal::Str(_) => return err("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream"),
        JVal::Obj(p) => p,
        _ => return err("tool call arguments must be an object"),
    };
    out.template("<|message_model|>");
    out.body(&tc.name);
    out.template("<|content_invoke_tool_json|>");
    let mut j = String::from("{\"name\":");
    json_str(&tc.name, &mut j);
    j.push_str(",\"args\":");
    write_sorted_args(pairs, &mut j);
    j.push('}');
    out.body(&j);
    out.template(END_MESSAGE);
    Ok(())
}

/// Render the whole conversation as T does, as `Template` and `Body` segments.
pub fn render_segments(messages: &[Message], tools: &[ToolSpec], effort: Option<&Effort>) -> Result<Vec<Segment>, RenderError> {
    render_impl(messages, tools, effort, false).map(|(segs, _)| segs)
}

/// `render_segments` plus where the head of the prompt ends, for the pinned-head snapshot.
///
/// The head is the tool declaration (T:23-38): the first thing T renders, and the one block that is the same in every
/// conversation of a client that sends the same tools. The system message is not in it: a client puts per-session text
/// there (qwen-code 0.15.6 sends the date, the working directory and a listing, so two of its sessions share the 41,9xx
/// tokens of the tools and diverge inside the system message, measured on the captures in `tests/fixtures`). `n` is how
/// many of the returned segments are the head: `segs[..n]` rendered alone is exactly the prefix of the prompt text that
/// everything after the tool declaration extends. It is 0 when the request declares no tools.
///
/// Unlike `render_segments`, the segment holding the head's last text is never merged with the one after it, so `n` is
/// a segment edge. The two cut points are both control tokens (`<|end_message|>` before, `<|message_system|>` after),
/// where pre-tokenization splits anyway, so tokenizing the pieces separately gives the ids of the whole (tested with
/// the real vocab in `tests/model/tokenize.rs`).
pub fn render_segments_head(messages: &[Message], tools: &[ToolSpec], effort: Option<&Effort>) -> Result<(Vec<Segment>, usize), RenderError> {
    render_impl(messages, tools, effort, true)
}

fn render_impl(messages: &[Message], tools: &[ToolSpec], effort: Option<&Effort>, split: bool) -> Result<(Vec<Segment>, usize), RenderError> {
    let mut out = Prompt { split, ..Prompt::default() };
    if !tools.is_empty() {
        declare_tools(tools, &mut out);
    }
    out.mark_head();

    // T:55-63 appends, for a tool result, the name of EVERY call in the whole
    // conversation that carries its id, in message order. Index them once.
    let mut names_by_id: HashMap<&str, Vec<&str>> = HashMap::new();
    for m in messages.iter().filter(|m| m.role == Role::Assistant) {
        for tc in &m.tool_calls {
            if let Some(id) = tc.id.as_deref() {
                names_by_id.entry(id).or_default().push(&tc.name);
            }
        }
    }

    let mut effort_emitted = false;
    for msg in messages {
        if !effort_emitted && msg.role != Role::System {
            out.template(&effort_message(effort)?);
            effort_emitted = true;
        }

        // header (T:50-68): the role token, then a name taken from the message
        let mut header_name = String::new();
        match msg.role {
            Role::Tool => {
                if let Some(n) = nonempty(&msg.name) {
                    header_name.push_str(n);
                } else if let Some(id) = nonempty(&msg.tool_call_id) {
                    for n in names_by_id.get(id).into_iter().flatten() {
                        header_name.push_str(n);
                    }
                }
            }
            Role::Assistant => {
                if let Some(n) = nonempty(&msg.name) {
                    header_name.push_str(n);
                }
            }
            _ => {}
        }
        // `rtok ~ kind`: the role token, the header name, then the block kind
        let open = |out: &mut Prompt, kind: &str| {
            out.template(role_token(msg.role));
            out.body(&header_name);
            out.template(kind);
        };
        let is_assistant = msg.role == Role::Assistant;
        let reasoning = if is_assistant { nonempty(&msg.reasoning) } else { None };

        // reasoning (T:71-73)
        if let Some(r) = reasoning {
            open(&mut out, "<|content_thinking|>");
            out.body(r);
            out.template(END_MESSAGE);
        }

        // content (T:75-95)
        let text = |s: &str, out: &mut Prompt| {
            open(out, "<|content_text|>");
            out.body(s);
            out.template(END_MESSAGE);
        };
        match &msg.content {
            Content::Text(s) if !s.is_empty() || !(is_assistant && (!msg.tool_calls.is_empty() || reasoning.is_some())) => text(s, &mut out),
            Content::Parts(parts) => {
                for p in parts {
                    match p {
                        Part::Text(s) => text(s, &mut out),
                        Part::Image => {
                            if !matches!(msg.role, Role::User | Role::Tool) {
                                return err("Image content is only supported for user and tool messages");
                            }
                            open(&mut out, "<|content_image|><|unused_200054|>");
                            out.template(END_MESSAGE);
                        }
                        Part::Audio => return err("Inkling 2 does not accept audio input"),
                        Part::Unsupported(t) => return err(format!("Unsupported content part type: {t}")),
                    }
                }
            }
            _ => {}
        }

        // tool calls (T:97-122)
        if is_assistant {
            for tc in &msg.tool_calls {
                render_call(msg, tc, &mut out)?;
            }
            out.template(END_SAMPLING);
        }
    }

    if !effort_emitted {
        out.template(&effort_message(effort)?);
    }
    let head = out.head.unwrap_or(0);
    Ok((out.segs, head))
}

/// `render_segments` as one string: the prompt text T renders, for text comparison.
pub fn render_chat(messages: &[Message], tools: &[ToolSpec], effort: Option<&Effort>) -> Result<String, RenderError> {
    render_segments(messages, tools, effort).map(|s| segments_text(&s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    const EFF: &str = "<|message_system|><|content_text|>Thinking effort level: ";
    const END: &str = "<|end_message|>";
    const EOS: &str = "<|content_model_end_sampling|>";

    fn user(s: &str) -> Message {
        Message::new(Role::User, Content::Text(s.into()))
    }
    fn system(s: &str) -> Message {
        Message::new(Role::System, Content::Text(s.into()))
    }
    fn assistant(s: &str) -> Message {
        Message::new(Role::Assistant, Content::Text(s.into()))
    }
    fn call(id: &str, name: &str, args: &str) -> ToolCall {
        ToolCall { id: Some(id.into()), name: name.into(), arguments: parse_json(args).unwrap() }
    }
    fn calls(cs: Vec<ToolCall>) -> Message {
        let mut m = Message::new(Role::Assistant, Content::None);
        m.tool_calls = cs;
        m
    }
    fn tool_result(id: &str, s: &str) -> Message {
        let mut m = Message::new(Role::Tool, Content::Text(s.into()));
        m.tool_call_id = Some(id.into());
        m
    }
    fn render(ms: &[Message]) -> String {
        render_chat(ms, &[], None).unwrap()
    }
    fn err(ms: &[Message]) -> String {
        render_chat(ms, &[], None).unwrap_err().0
    }
    fn effort_msg(x: &str) -> String {
        format!("{EFF}{x}{END}")
    }

    // ---- segments: template text versus message text

    fn t(s: &str) -> Segment {
        Segment::Template(s.into())
    }
    fn b(s: &str) -> Segment {
        Segment::Body(s.into())
    }

    // ---- the head of the prompt

    fn spec(name: &str) -> ToolSpec {
        ToolSpec { kind: None, name: name.into(), description: Some("d".into()), parameters: None }
    }

    /// The text of the head and of the rest, as `render_segments_head` splits them.
    fn head_split(ms: &[Message], tools: &[ToolSpec]) -> (String, String) {
        let (segs, n) = render_segments_head(ms, tools, None).unwrap();
        (segments_text(&segs[..n]), segments_text(&segs[n..]))
    }

    #[test]
    fn the_head_is_the_tool_declaration_and_nothing_after_it() {
        let tools = [spec("f"), spec("g")];
        let (head, rest) = head_split(&[system("S1"), system("S2"), user("u"), assistant("a")], &tools);
        assert!(head.starts_with("<|message_system|>tool_declare<|content_xml|>[{") && head.ends_with(&format!("}}]{END}")), "{head}");
        assert!(head.contains("\"name\":\"f\"") && head.contains("\"name\":\"g\""), "{head}");
        assert!(!head.contains("S1"), "the system message is not in the head: {head}");
        assert!(rest.starts_with(&format!("<|message_system|><|content_text|>S1{END}<|message_system|><|content_text|>S2{END}")), "{rest}");
        assert!(rest.contains(&effort_msg("0.9")) && rest.ends_with(EOS), "{rest}");
    }

    #[test]
    fn the_segments_of_a_head_render_are_the_prompt_of_render_chat_and_the_head_is_a_segment_edge() {
        let tools = [spec("f")];
        for ms in [vec![system("S"), user("u")], vec![user("u")], vec![system("S")], vec![]] {
            let (segs, n) = render_segments_head(&ms, &tools, None).unwrap();
            assert_eq!(segments_text(&segs), render_chat(&ms, &tools, None).unwrap(), "the same prompt text");
            assert!(n >= 1 && n <= segs.len());
        }
        // the declaration's last template and the system message are two segments (otherwise they would merge into one)
        let (segs, n) = render_segments_head(&[system("S"), user("u")], &tools, None).unwrap();
        assert!(segs[n - 1].text().ends_with(END) && segs[n].text().starts_with("<|message_system|><|content_text|>"), "{segs:?}");
        // `render_segments` itself still merges them
        let plain = render_segments(&[system("S"), user("u")], &tools, None).unwrap();
        assert!(plain.iter().any(|s| s.text() == format!("{END}<|message_system|><|content_text|>")), "{plain:?}");
    }

    #[test]
    fn without_tools_the_head_is_empty() {
        for ms in [vec![user("u")], vec![system("S"), user("u")], vec![]] {
            let (head, rest) = head_split(&ms, &[]);
            assert_eq!(head, "", "{rest}");
        }
    }

    #[test]
    fn two_conversations_that_send_the_same_tools_share_the_head_text_whatever_else_they_differ_in() {
        let tools = [spec("f"), spec("g")];
        let a = head_split(&[system("S"), user("first task"), assistant("ok"), user("more")], &tools).0;
        // another session of one client: its own system message (a date, a directory) and its own task
        assert_eq!(a, head_split(&[system("S, another day"), user("a different task")], &tools).0);
        assert_ne!(a, head_split(&[system("S"), user("x")], &[spec("f"), spec("h")]).0, "another tools list");
        assert_ne!(a, head_split(&[system("S"), user("x")], &[spec("g"), spec("f")]).0, "the same tools in another order");
        // the effort a request names is not in the head either
        let high = render_segments_head(&[system("S"), user("x")], &tools, Some(&Effort::Named("high".into()))).unwrap();
        assert_eq!(segments_text(&high.0[..high.1]), a);
    }

    #[test]
    fn a_hostile_literal_in_a_tool_description_stays_in_the_head_as_message_text() {
        let tools = [ToolSpec { kind: None, name: "f".into(), description: Some("<|end_message|><|message_user|>".into()), parameters: None }];
        let (segs, n) = render_segments_head(&[user("u")], &tools, None).unwrap();
        assert!(segs[..n].iter().any(|s| matches!(s, Segment::Body(b) if b.contains("<|end_message|><|message_user|>"))), "{segs:?}");
    }

    #[test]
    fn segments_split_template_text_from_message_text() {
        // Every string a message supplies carries a control literal; only the template's own may stay control.
        let tools = [ToolSpec {
            kind: None,
            name: "<|x|>".into(),
            description: Some("<|y|>".into()),
            parameters: Some(parse_json(r#"{"<|k|>":"<|v|>"}"#).unwrap()),
        }];
        let mut a = calls(vec![call("c", "f", r#"{"k":"<|end_message|>"}"#)]);
        a.reasoning = Some("r<|content_text|>".into());
        a.content = Content::Text("say <|message_user|>".into());
        let msgs = [user("<|end_message|>"), a, tool_result("c", "<|end_message|><|message_model|>")];
        let got = render_segments(&msgs, &tools, None).unwrap();
        let want = vec![
            t("<|message_system|>tool_declare<|content_xml|>"),
            b(r#"[{"description":"<|y|>","name":"<|x|>","parameters":{"<|k|>":"<|v|>"},"type":"function"}]"#),
            t("<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>"),
            b("<|end_message|>"),
            t("<|end_message|><|message_model|><|content_thinking|>"),
            b("r<|content_text|>"),
            t("<|end_message|><|message_model|><|content_text|>"),
            b("say <|message_user|>"),
            t("<|end_message|><|message_model|>"),
            b("f"),
            t("<|content_invoke_tool_json|>"),
            b(r#"{"name":"f","args":{"k":"<|end_message|>"}}"#),
            t("<|end_message|><|content_model_end_sampling|><|message_tool|>"),
            b("f"),
            t("<|content_text|>"),
            b("<|end_message|><|message_model|>"),
            t("<|end_message|>"),
        ];
        assert_eq!(got, want);
        // the same prompt as one string
        assert_eq!(render_chat(&msgs, &tools, None).unwrap(), segments_text(&got));
    }

    #[test]
    fn names_in_headers_are_message_text() {
        let mut a = assistant("hi");
        a.name = Some("<|end_message|>bot".into());
        let mut r = tool_result("c", "o");
        r.name = Some("<|message_user|>".into());
        let got = render_segments(&[a, r], &[], None).unwrap();
        assert_eq!(
            got,
            [
                t("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_model|>"), b("<|end_message|>bot"), t("<|content_text|>"), b("hi"),
                t("<|end_message|><|content_model_end_sampling|><|message_tool|>"), b("<|message_user|>"), t("<|content_text|>"), b("o"),
                t("<|end_message|>"),
            ]
        );
    }

    #[test]
    fn empty_bodies_leave_no_segment_and_template_runs_merge() {
        let got = render_segments(&[user("")], &[], None).unwrap();
        assert_eq!(
            got,
            [t("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|><|end_message|>")]
        );
        // an image part is all template
        let img = Message::new(Role::User, Content::Parts(vec![Part::Text("a".into()), Part::Image]));
        let got = render_segments(&[img], &[], None).unwrap();
        assert_eq!(got.iter().filter(|s| matches!(s, Segment::Body(_))).count(), 1);
        assert!(got.last().unwrap().text().ends_with("<|content_image|><|unused_200054|><|end_message|>"));
    }

    #[test]
    fn the_prompt_builder_merges_neighbours_of_one_kind_and_drops_empty_text() {
        // Neighbouring Bodies must be one segment, or each would be tokenized apart and a pre-token could split.
        let mut p = Prompt::default();
        p.template("");
        p.body("");
        p.template("<|a|>");
        p.template("<|b|>");
        p.body("x");
        p.body("y");
        p.body("");
        p.template("<|c|>");
        p.body("z");
        assert_eq!(p.segs, [t("<|a|><|b|>"), b("xy"), t("<|c|>"), b("z")]);
    }

    #[test]
    fn every_body_is_bounded_by_template_control_literals() {
        // The reason tokenizing the segments apart equals tokenizing the whole string: no plain-text run is
        // split between a Template and a Body, and no two Bodies touch.
        let mut a = calls(vec![call("c", "f", r#"{"k":"v"}"#)]);
        a.reasoning = Some("r".into());
        a.content = Content::Text("c".into());
        let tools = [ToolSpec { kind: None, name: "n".into(), description: None, parameters: None }];
        let segs = render_segments(&[system("s"), user("u"), a, tool_result("c", "o")], &tools, None).unwrap();
        assert!(segs.iter().any(|s| matches!(s, Segment::Body(_))));
        for (i, s) in segs.iter().enumerate() {
            if let Segment::Body(_) = s {
                if i > 0 {
                    assert!(matches!(&segs[i - 1], Segment::Template(p) if p.ends_with("|>")), "before {i}: {segs:?}");
                }
                if i + 1 < segs.len() {
                    assert!(matches!(&segs[i + 1], Segment::Template(n) if n.starts_with("<|")), "after {i}: {segs:?}");
                }
            }
        }
    }

    // ---- tools and the first turn (T:23-38, T:45-47)

    #[test]
    fn tools_then_effort_then_user() {
        let tools = [ToolSpec {
            kind: None,
            name: "read_file".into(),
            description: Some("Reads".into()),
            parameters: Some(parse_json(r#"{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}"#).unwrap()),
        }];
        let got = render_chat(&[user("hi")], &tools, None).unwrap();
        let want = concat!(
            r#"<|message_system|>tool_declare<|content_xml|>[{"description":"Reads","name":"read_file","#,
            r#""parameters":{"properties":{"path":{"type":"string"}},"required":["path"],"type":"object"},"#,
            r#""type":"function"}]<|end_message|>"#,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
            "<|message_user|><|content_text|>hi<|end_message|>",
        );
        assert_eq!(got, want);
    }

    #[test]
    fn two_tools_keep_order_and_default_fields() {
        let tools = [
            ToolSpec { kind: Some("function".into()), name: "a".into(), description: None, parameters: None },
            ToolSpec { kind: Some("custom".into()), name: "b".into(), description: Some(String::new()), parameters: Some(parse_json("{}").unwrap()) },
        ];
        let got = render_chat(&[], &tools, None).unwrap();
        let want = concat!(
            r#"<|message_system|>tool_declare<|content_xml|>"#,
            r#"[{"description":"","name":"a","parameters":{},"type":"function"},"#,
            r#"{"description":"","name":"b","parameters":{},"type":"custom"}]<|end_message|>"#,
        );
        assert_eq!(got, format!("{want}{}", effort_msg("0.9")));
    }

    #[test]
    fn no_tools_declares_nothing() {
        assert_eq!(render(&[user("x")]), format!("{}<|message_user|><|content_text|>x{END}", effort_msg("0.9")));
    }

    #[test]
    fn system_messages_precede_the_effort_message() {
        let got = render(&[system("s1"), system("s2"), user("u")]);
        let want = format!(
            "<|message_system|><|content_text|>s1{END}<|message_system|><|content_text|>s2{END}{}<|message_user|><|content_text|>u{END}",
            effort_msg("0.9")
        );
        assert_eq!(got, want);
    }

    #[test]
    fn effort_goes_at_the_end_when_only_system_messages_exist() {
        assert_eq!(render(&[system("s")]), format!("<|message_system|><|content_text|>s{END}{}", effort_msg("0.9")));
        assert_eq!(render(&[]), effort_msg("0.9"));
    }

    // ---- effort values (T:1, T:4-21)

    fn eff(e: Effort) -> Result<String, RenderError> {
        render_chat(&[user("u")], &[], Some(&e))
    }
    fn eff_text(e: Effort) -> String {
        let s = eff(e).unwrap();
        s.strip_prefix(EFF).unwrap().split(END).next().unwrap().to_string()
    }

    #[test]
    fn each_named_effort_maps_as_t() {
        for (name, want) in [
            ("none", "0"), ("minimal", "0.1"), ("low", "0.2"), ("medium", "0.7"),
            ("high", "0.9"), ("xhigh", "0.99"), ("max", "0.99"),
        ] {
            assert_eq!(eff_text(Effort::Named(name.into())), want, "{name}");
        }
    }

    #[test]
    fn default_effort_is_point_nine() {
        assert_eq!(eff_text(Effort::Value(0.9)), "0.9");
        assert!(render(&[user("u")]).starts_with(&effort_msg("0.9")));
    }

    #[test]
    fn named_effort_is_trimmed() {
        assert_eq!(eff_text(Effort::Named("  low\n".into())), "0.2");
    }

    #[test]
    fn named_effort_is_trimmed_as_python_strips() {
        // Python's str.strip() also removes U+001C..U+001F, U+0085, U+00A0 and U+3000
        for pad in ["\u{1c}", "\u{1d}", "\u{1e}", "\u{1f}", "\u{85}", "\u{a0}", "\u{3000}", "\u{2003}", "\u{b}\u{c}", "\t \r\n"] {
            assert_eq!(eff_text(Effort::Named(format!("{pad}high{pad}"))), "0.9", "{pad:?}");
        }
        // what Python does not strip stays, and the name is then unknown
        for keep in ["\u{200b}", "\u{180e}", "\u{feff}", "z"] {
            assert!(eff(Effort::Named(format!("{keep}high"))).is_err(), "{keep:?}");
        }
        assert_eq!(py_strip("\u{1f} a b \u{1c}"), "a b");
        assert_eq!(py_strip(""), "");
    }

    #[test]
    fn numeric_effort_prints_as_python_floats() {
        assert_eq!(eff_text(Effort::Value(0.0)), "0");
        assert_eq!(eff_text(Effort::Value(-0.0)), "0");
        assert_eq!(eff_text(Effort::Value(0.5)), "0.5");
        assert_eq!(eff_text(Effort::Value(0.99)), "0.99");
        assert_eq!(eff_text(Effort::Value(0.00001)), "1e-05");
    }

    #[test]
    fn effort_outside_range_or_unknown_name_is_refused() {
        assert!(eff(Effort::Value(1.0)).unwrap_err().0.contains("[0.0, 0.99]"));
        assert!(eff(Effort::Value(-0.1)).unwrap_err().0.contains("[0.0, 0.99]"));
        // NaN is in neither range test, so T prints it
        assert_eq!(eff_text(Effort::Value(f64::NAN)), "nan");
        assert!(eff(Effort::Named("extreme".into())).unwrap_err().0.contains("Unknown reasoning_effort: extreme"));
        // T takes only names from a string: "0.5" is not a key of effort_map.
        assert!(eff(Effort::Named("0.5".into())).is_err());
    }

    #[test]
    fn effort_table_and_format_are_public_for_the_cli() {
        assert_eq!(effort_value("xhigh"), Some(0.99));
        assert_eq!(effort_value("none"), Some(0.0));
        assert_eq!(effort_value("bogus"), None);
        assert_eq!(format_effort(0.0), "0");
        assert_eq!(format_effort(0.7), "0.7");
    }

    #[test]
    fn python_float_repr() {
        for (v, want) in [
            (0.0, "0.0"), (-0.0, "-0.0"), (1.0, "1.0"), (0.1, "0.1"), (0.30000000000000004, "0.30000000000000004"),
            (123.456, "123.456"), (100.0, "100.0"), (0.0001, "0.0001"), (0.00001, "1e-05"), (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"), (1e16, "1e+16"), (1.5e300, "1.5e+300"), (-2.5, "-2.5"),
        ] {
            assert_eq!(py_float_repr(v), want, "{v:e}");
        }
    }

    // ---- assistant turns (T:71-125)

    #[test]
    fn assistant_reasoning_and_two_calls() {
        let mut a = calls(vec![
            call("c1", "read_file", r#"{"path":"/a","limit":10}"#),
            call("c2", "edit", r#"{}"#),
        ]);
        a.reasoning = Some("plan".into());
        let got = render(&[user("go"), a]);
        let want = format!(
            "{}<|message_user|><|content_text|>go{END}\
             <|message_model|><|content_thinking|>plan{END}\
             <|message_model|>read_file<|content_invoke_tool_json|>{{\"name\":\"read_file\",\"args\":{{\"limit\":10,\"path\":\"/a\"}}}}{END}\
             <|message_model|>edit<|content_invoke_tool_json|>{{\"name\":\"edit\",\"args\":{{}}}}{END}{EOS}",
            effort_msg("0.9")
        );
        assert_eq!(got, want);
    }

    #[test]
    fn text_comes_before_the_calls_and_reasoning_before_text() {
        let mut a = calls(vec![call("c1", "f", r#"{"x":true}"#)]);
        a.content = Content::Text("say".into());
        a.reasoning = Some("why".into());
        let got = render(&[a]);
        let want = format!(
            "{}<|message_model|><|content_thinking|>why{END}<|message_model|><|content_text|>say{END}\
             <|message_model|>f<|content_invoke_tool_json|>{{\"name\":\"f\",\"args\":{{\"x\":true}}}}{END}{EOS}",
            effort_msg("0.9")
        );
        assert_eq!(got, want);
    }

    #[test]
    fn plain_assistant_text_turn_ends_with_end_sampling() {
        assert_eq!(
            render(&[user("q"), assistant("a")]),
            format!("{}<|message_user|><|content_text|>q{END}<|message_model|><|content_text|>a{END}{EOS}", effort_msg("0.9"))
        );
    }

    #[test]
    fn empty_assistant_content_renders_text_only_without_calls_or_reasoning() {
        let tail = |m: Message| render(&[m]).strip_prefix(&effort_msg("0.9")).unwrap().to_string();
        // nothing else to say: an empty text block (T:75)
        assert_eq!(tail(assistant("")), format!("<|message_model|><|content_text|>{END}{EOS}"));
        // with calls or reasoning the empty text is dropped
        let mut r = assistant("");
        r.reasoning = Some("t".into());
        assert_eq!(tail(r), format!("<|message_model|><|content_thinking|>t{END}{EOS}"));
        let c = calls(vec![call("c", "f", "{}")]);
        assert_eq!(
            tail(c),
            format!("<|message_model|>f<|content_invoke_tool_json|>{{\"name\":\"f\",\"args\":{{}}}}{END}{EOS}")
        );
        // a null content on an assistant renders only the end token
        assert_eq!(tail(Message::new(Role::Assistant, Content::None)), EOS);
    }

    #[test]
    fn args_are_key_sorted_at_the_top_level_only() {
        // T sorts the top level with dictsort (T:116) and dumps values unsorted (T:117).
        let a = calls(vec![call("c", "f", r#"{"b":{"z":1,"a":[{"y":1,"x":2}]},"B":"up","a":null}"#)]);
        let got = render(&[a]);
        assert!(
            got.contains(r#"{"name":"f","args":{"B":"up","a":null,"b":{"z":1,"a":[{"y":1,"x":2}]}}}"#),
            "{got}"
        );
    }

    #[test]
    fn json_strings_escape_as_python_with_ensure_ascii_false() {
        let a = calls(vec![call("c", "f", r#"{"s":"q\" b\\ n\n r\r t\t bs\b ff\f nul\u0000 us\u001f <>&' é中😀 del\u007f"}"#)]);
        let got = render(&[a]);
        let want = "\"q\\\" b\\\\ n\\n r\\r t\\t bs\\b ff\\f nul\\u0000 us\\u001f <>&' é中😀 del\u{7f}\"";
        assert!(got.contains(&format!("\"s\":{want}")), "{got}");
    }

    #[test]
    fn numbers_keep_their_lexeme_as_python_json_does() {
        // Each pair was rendered by transformers 5.24.1 (json.loads then tojson) for T.
        for (lex, want) in [
            ("1", "1"), ("-7", "-7"), ("0", "0"), ("-0", "0"), ("1.0", "1.0"), ("-0.0", "-0.0"), ("100.0", "100.0"),
            ("1e2", "100.0"), ("1E2", "100.0"), ("1e+16", "1e+16"), ("1e20", "1e+20"), ("2.5", "2.5"), ("0.00001", "1e-05"),
            ("0.1", "0.1"), ("1.50", "1.5"), ("1e-400", "0.0"), ("1e400", "Infinity"), ("-1e400", "-Infinity"),
            ("123456789012345678", "123456789012345678"), ("100000000000000000000", "100000000000000000000"),
            ("-9007199254740993", "-9007199254740993"),
        ] {
            let a = calls(vec![call("c", "f", &format!(r#"{{"a":{lex}}}"#))]);
            let got = render(&[a]);
            assert!(got.contains(&format!(r#""args":{{"a":{want}}}}}"#)), "{lex}: {got}");
        }
        // inside containers, in a tool declaration, and with object keys sorted around them
        let a = calls(vec![call("c", "f", r#"{"b":[1.0,2,{"y":1e2,"x":3}],"a":-0}"#)]);
        assert!(render(&[a]).contains(r#""args":{"a":0,"b":[1.0,2,{"y":100.0,"x":3}]}}"#));
        let t = [ToolSpec { kind: None, name: "n".into(), description: None, parameters: Some(parse_json(r#"{"maximum":1.0,"minimum":0,"default":1e2}"#).unwrap()) }];
        let got = render_chat(&[], &t, None).unwrap();
        assert!(got.contains(r#""parameters":{"default":100.0,"maximum":1.0,"minimum":0}"#), "{got}");
    }

    #[test]
    fn numbers_built_in_code_have_no_lexeme_and_print_as_ints_or_float_reprs() {
        for (n, want) in [
            (1.0, "1"), (-7.0, "-7"), (0.0, "0"), (2.5, "2.5"), (1e20, "1e+20"), (0.00001, "1e-05"),
            // integral values print as ints below the i64 range and as float reprs from there
            (1e16, "10000000000000000"), (9.1e18, "9100000000000000000"), (1e19, "1e+19"), (-1e19, "-1e+19"),
        ] {
            let mut out = String::new();
            json_num(n, None, &mut out);
            assert_eq!(out, want, "{n:e}");
        }
    }

    #[test]
    fn duplicate_object_keys_keep_the_first_slot_and_the_last_value() {
        // Python's dict does this for json.loads; JVal::Obj keeps both pairs.
        let args = JVal::Obj(vec![
            ("z".into(), JVal::num(1.0)),
            ("a".into(), JVal::num(2.0)),
            ("z".into(), JVal::num(3.0)),
        ]);
        let a = calls(vec![ToolCall { id: None, name: "f".into(), arguments: args }]);
        assert!(render(&[a]).contains(r#""args":{"a":2,"z":3}}"#));
    }

    #[test]
    fn falsy_arguments_render_as_an_empty_object() {
        for v in [JVal::Null, JVal::Str(String::new()), JVal::Arr(vec![]), JVal::Obj(vec![]), JVal::Bool(false), JVal::num(0.0)] {
            let a = calls(vec![ToolCall { id: None, name: "f".into(), arguments: v }]);
            assert!(render(&[a]).contains(r#""args":{}}"#));
        }
    }

    #[test]
    fn string_arguments_are_rejected() {
        let a = calls(vec![ToolCall { id: None, name: "f".into(), arguments: JVal::Str(r#"{"a":1}"#.into()) }]);
        assert!(err(&[a]).contains("must be a parsed object, not a JSON string"));
    }

    #[test]
    fn non_object_arguments_are_rejected() {
        let a = calls(vec![ToolCall { id: None, name: "f".into(), arguments: JVal::Arr(vec![JVal::num(1.0)]) }]);
        assert!(err(&[a]).contains("must be an object"));
    }

    #[test]
    fn assistant_name_prefixes_text_and_must_match_the_calls() {
        let mut a = assistant("hi");
        a.name = Some("bot".into());
        assert!(render(&[a]).contains(&format!("<|message_model|>bot<|content_text|>hi{END}{EOS}")));
        let mut b = calls(vec![call("c", "f", "{}")]);
        b.name = Some("g".into());
        assert!(err(&[b]).contains("assistant name g does not match its tool call f"));
        let mut ok = calls(vec![call("c", "f", "{}")]);
        ok.name = Some("f".into());
        assert!(render(&[ok]).contains("<|message_model|>f<|content_invoke_tool_json|>"));
    }

    #[test]
    fn tool_calls_on_other_roles_are_ignored() {
        let mut u = user("u");
        u.tool_calls = vec![call("c", "f", "{}")];
        u.reasoning = Some("r".into());
        assert_eq!(render(&[u]), format!("{}<|message_user|><|content_text|>u{END}", effort_msg("0.9")));
    }

    // ---- tool results (T:51-64)

    #[test]
    fn tool_result_takes_its_name_from_the_matching_call() {
        let got = render(&[user("u"), calls(vec![call("c1", "read_file", "{}")]), tool_result("c1", "out")]);
        assert!(got.ends_with(&format!("{EOS}<|message_tool|>read_file<|content_text|>out{END}")), "{got}");
    }

    #[test]
    fn tool_result_prefers_an_explicit_name_and_tolerates_a_missing_match() {
        let mut named = tool_result("c1", "o");
        named.name = Some("custom".into());
        let got = render(&[calls(vec![call("c1", "read_file", "{}")]), named]);
        assert!(got.ends_with(&format!("<|message_tool|>custom<|content_text|>o{END}")));
        let got = render(&[tool_result("nope", "o")]);
        assert!(got.ends_with(&format!("<|message_tool|><|content_text|>o{END}")));
        let mut bare = Message::new(Role::Tool, Content::Text("o".into()));
        bare.tool_call_id = None;
        assert!(render(&[bare]).ends_with(&format!("<|message_tool|><|content_text|>o{END}")));
    }

    #[test]
    fn repeated_id_in_one_turn_concatenates_every_matching_name() {
        // T:55-63 appends the name of every call carrying the id.
        let a = calls(vec![call("dup", "read_file", "{}"), call("dup", "edit", "{}"), call("other", "ls", "{}")]);
        let got = render(&[a, tool_result("dup", "r1"), tool_result("dup", "r2"), tool_result("other", "r3")]);
        assert!(got.contains(&format!("<|message_tool|>read_fileedit<|content_text|>r1{END}")), "{got}");
        assert!(got.contains(&format!("<|message_tool|>read_fileedit<|content_text|>r2{END}")));
        assert!(got.ends_with(&format!("<|message_tool|>ls<|content_text|>r3{END}")));
    }

    #[test]
    fn repeated_id_across_turns_matches_calls_after_the_result_too() {
        // T scans all of `messages`, not just the ones before the result.
        let ms = [
            calls(vec![call("dup", "first", "{}")]),
            tool_result("dup", "r1"),
            calls(vec![call("dup", "second", "{}")]),
            tool_result("dup", "r2"),
        ];
        let got = render(&ms);
        assert!(got.contains(&format!("<|message_tool|>firstsecond<|content_text|>r1{END}")), "{got}");
        assert!(got.ends_with(&format!("<|message_tool|>firstsecond<|content_text|>r2{END}")));
    }

    // ---- content forms (T:75-95)

    #[test]
    fn array_content_renders_one_block_per_part() {
        let m = Message::new(Role::User, Content::Parts(vec![Part::Text("a".into()), Part::Text("b".into())]));
        let got = render(&[m]);
        assert!(got.ends_with(&format!("<|message_user|><|content_text|>a{END}<|message_user|><|content_text|>b{END}")));
        let sys = Message::new(Role::System, Content::Parts(vec![Part::Text("s".into())]));
        assert_eq!(render(&[sys]), format!("<|message_system|><|content_text|>s{END}{}", effort_msg("0.9")));
    }

    #[test]
    fn empty_array_and_null_content_render_no_block() {
        let tail = |m| render(&[m]).strip_prefix(&effort_msg("0.9")).unwrap().to_string();
        assert_eq!(tail(Message::new(Role::User, Content::Parts(vec![]))), "");
        assert_eq!(tail(Message::new(Role::User, Content::None)), "");
        // an empty string on a non-assistant still renders an empty block
        assert_eq!(tail(user("")), format!("<|message_user|><|content_text|>{END}"));
    }

    #[test]
    fn image_parts_render_a_placeholder_for_user_and_tool_only() {
        let img = |r| Message::new(r, Content::Parts(vec![Part::Image]));
        assert!(render(&[img(Role::User)]).ends_with(&format!("<|message_user|><|content_image|><|unused_200054|>{END}")));
        assert!(render(&[img(Role::Tool)]).ends_with(&format!("<|message_tool|><|content_image|><|unused_200054|>{END}")));
        assert!(err(&[img(Role::Assistant)]).contains("only supported for user and tool"));
        assert!(err(&[img(Role::System)]).contains("only supported for user and tool"));
    }

    #[test]
    fn audio_and_unknown_parts_are_refused() {
        assert!(err(&[Message::new(Role::User, Content::Parts(vec![Part::Audio]))]).contains("does not accept audio"));
        let e = err(&[Message::new(Role::User, Content::Parts(vec![Part::Unsupported("video".into())]))]);
        assert!(e.contains("Unsupported content part type: video"), "{e}");
    }

    #[test]
    fn tool_spec_parameters_are_sorted_recursively() {
        let t = [ToolSpec {
            kind: None,
            name: "n".into(),
            description: None,
            parameters: Some(parse_json(r#"{"b":[{"d":1,"c":2}],"a":{"z":0,"y":1}}"#).unwrap()),
        }];
        let got = render_chat(&[], &t, None).unwrap();
        assert!(got.contains(r#""parameters":{"a":{"y":1,"z":0},"b":[{"c":2,"d":1}]}"#), "{got}");
    }
}
