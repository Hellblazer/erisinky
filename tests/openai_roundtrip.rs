//! The real renderer against the real output parser.
//!
//! A turn is rendered by `render_chat` (what the next request sends back), its tokens go through
//! `OutputParser` (what the model's output goes through), and reasoning, content and tool calls must come
//! back, with the arguments byte for byte. The loop is then closed through the request path: the parsed turn
//! is sent back as an assistant message, and the prompt rebuilt from it must equal the one rendered first.
//!
//! Without a GGUF the token stream is built the way `parse.rs`'s tests build it (specials by literal, text one
//! byte per token, so every multibyte character is split). With `INKLING_GGUF` set, the ignored test tokenizes
//! with the real `Tokenizer` as well.

mod common;

use common::{body_of, CAPTURES};
use inkling::multistream::parse_json;
use inkling::openai::parse::{json_string, Delta, FinishReason, OutputParser, Specials, ToolCall as ParsedCall};
use inkling::openai::render::{render_chat, Content, Message, Part, Role, ToolCall};
use inkling::openai::request::parse_chat_request;

const S: Specials = Specials::INKLING;

/// Top-level members in the arguments of the 48 captured calls (counted over the four captures' last requests by a
/// script outside this crate).
const MEMBERS_IN_CAPTURE_ARGS: usize = 105;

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

/// Specials by literal, every other character as its UTF-8 bytes, `chunk` bytes per token.
fn tokens_of(text: &str, chunk: usize) -> Vec<(u32, Vec<u8>)> {
    let marks = [S.message_model, S.content_thinking, S.content_text, S.invoke_json, S.invoke_text, S.end_message, S.eos];
    let mut out = Vec::new();
    let mut plain: Vec<u8> = Vec::new();
    let flush = |plain: &mut Vec<u8>, out: &mut Vec<(u32, Vec<u8>)>| {
        for c in plain.chunks(chunk) {
            out.push((1000 + c[0] as u32, c.to_vec()));
        }
        plain.clear();
    };
    let mut rest = text;
    'outer: while !rest.is_empty() {
        for m in marks {
            if let Some(r) = rest.strip_prefix(lit(m)) {
                flush(&mut plain, &mut out);
                out.push((m, lit(m).as_bytes().to_vec()));
                rest = r;
                continue 'outer;
            }
        }
        let ch = rest.chars().next().unwrap();
        plain.extend_from_slice(ch.to_string().as_bytes());
        rest = &rest[ch.len_utf8()..];
    }
    flush(&mut plain, &mut out);
    out
}

struct Turn {
    reasoning: String,
    content: String,
    calls: Vec<ParsedCall>,
    reason: FinishReason,
    warnings: usize,
}

fn parse_tokens(toks: &[(u32, Vec<u8>)]) -> Turn {
    let mut p = OutputParser::new(S);
    let mut deltas = Vec::new();
    for (id, b) in toks {
        deltas.extend(p.push(*id, b));
    }
    let (rest, reason) = p.finish();
    deltas.extend(rest);
    let mut t = Turn { reasoning: String::new(), content: String::new(), calls: vec![], reason, warnings: p.warnings().len() };
    for d in deltas {
        match d {
            Delta::Reasoning(s) => t.reasoning.push_str(&s),
            Delta::Content(s) => t.content.push_str(&s),
            Delta::ToolCall(c) => t.calls.push(c),
        }
    }
    t
}

/// The assistant turn's own text: `render_chat` of `base + assistant` minus `render_chat` of `base`.
fn generated(base: &[Message], assistant: Message, tools: &[inkling::openai::render::ToolSpec]) -> String {
    let prefix = render_chat(base, tools, None).unwrap();
    let mut all = base.to_vec();
    all.push(assistant);
    let full = render_chat(&all, tools, None).unwrap();
    assert!(full.starts_with(&prefix), "adding an assistant message must only append");
    full[prefix.len()..].to_string()
}

struct Case {
    reasoning: &'static str,
    content: &'static str,
    /// name, arguments as the client would hold them, arguments as T renders and the parser returns them
    calls: &'static [(&'static str, &'static str, &'static str)],
}

const CASES: &[Case] = &[
    Case {
        reasoning: "I should look.",
        content: "Looking now.",
        calls: &[
            ("edit", r#"{"b": {"y": 1, "x": 2}, "a": "東京"}"#, r#"{"a":"東京","b":{"y":1,"x":2}}"#),
            ("glob", r#"{"z": 1.5, "pattern": "*.rs", "n": 3, "t": true, "u": null, "l": [3, 1, {"q": 2, "p": 1}]}"#, r#"{"l":[3,1,{"q":2,"p":1}],"n":3,"pattern":"*.rs","t":true,"u":null,"z":1.5}"#),
        ],
    },
    Case { reasoning: "", content: "", calls: &[("ls", "{}", "{}")] },
    Case { reasoning: "just thinking", content: "and an answer", calls: &[] },
    Case { reasoning: "", content: "héllo 世界 🚀 \"quoted\" \\ and\nnewline", calls: &[] },
    Case { reasoning: "plan: call it", content: "", calls: &[("run", r#"{"cmd": "echo \"é\"\n", "cwd": "/tmp"}"#, r#"{"cmd":"echo \"é\"\n","cwd":"/tmp"}"#)] },
    Case { reasoning: "", content: "", calls: &[] },
    // number lexemes survive the whole loop as text: 1.0 stays a float, a 64-bit int stays exact, 1.50 reads as 1.5
    Case {
        reasoning: "",
        content: "",
        calls: &[("calc", r#"{"x": 1.0, "id": 123456789012345678, "r": 1.50, "z": -0.0, "e": 1e2, "k": [2, 3.0]}"#, r#"{"e":100.0,"id":123456789012345678,"k":[2,3.0],"r":1.5,"x":1.0,"z":-0.0}"#)],
    },
];

fn assistant_of(c: &Case) -> Message {
    let mut m = Message::new(Role::Assistant, Content::Text(c.content.into()));
    m.reasoning = (!c.reasoning.is_empty()).then(|| c.reasoning.to_string());
    for (i, (name, args, _)) in c.calls.iter().enumerate() {
        m.tool_calls.push(ToolCall { id: Some(format!("seed{i}")), name: name.to_string(), arguments: parse_json(args).unwrap() });
    }
    m
}

fn base() -> Vec<Message> {
    vec![Message::new(Role::System, Content::Text("sys".into())), Message::new(Role::User, Content::Text("go".into()))]
}

/// What a turn must parse back to.
fn assert_turn(c: &Case, t: &Turn, label: &str) {
    assert_eq!(t.reasoning, c.reasoning, "{label}: reasoning");
    assert_eq!(t.content, c.content, "{label}: content");
    let got: Vec<(&str, &str)> = t.calls.iter().map(|k| (k.name.as_str(), k.arguments.as_str())).collect();
    let want: Vec<(&str, &str)> = c.calls.iter().map(|(n, _, a)| (*n, *a)).collect();
    assert_eq!(got, want, "{label}: tool calls");
    assert_eq!(t.reason, if c.calls.is_empty() { FinishReason::Stop } else { FinishReason::ToolCalls }, "{label}: finish reason");
    assert_eq!(t.warnings, 0, "{label}: warnings");
}

#[test]
fn a_rendered_turn_parses_back_to_its_reasoning_content_and_tool_calls() {
    for (n, c) in CASES.iter().enumerate() {
        let gen = generated(&base(), assistant_of(c), &[]);
        assert!(gen.ends_with("<|content_model_end_sampling|>"), "case {n}");
        for call in c.calls {
            // the arguments are in the rendered text exactly as the case says T writes them
            assert!(gen.contains(&format!("\"args\":{}}}<|end_message|>", call.2)), "case {n}: {gen}");
        }
        for chunk in [1, 3, 4096] {
            assert_turn(c, &parse_tokens(&tokens_of(&gen, chunk)), &format!("case {n} chunk {chunk}"));
        }
    }
}

fn tool_result(i: usize, call: &ParsedCall) -> (String, String) {
    (call.id.clone(), format!("result {i}"))
}

/// The turn the parser produced, sent back by a client: JSON body -> parse_chat_request -> render_input -> render_chat.
fn resend(t: &Turn) -> String {
    let mut msg = String::from(r#"{"role": "assistant""#);
    if !t.reasoning.is_empty() {
        msg += &format!(r#", "reasoning_content": {}"#, json_string(&t.reasoning));
    }
    if t.content.is_empty() && (!t.calls.is_empty() || !t.reasoning.is_empty()) {
        msg += r#", "content": null"#;
    } else {
        msg += &format!(r#", "content": {}"#, json_string(&t.content));
    }
    if !t.calls.is_empty() {
        let calls: Vec<String> = t
            .calls
            .iter()
            .map(|k| format!(r#"{{"id": {}, "type": "function", "function": {{"name": {}, "arguments": {}}}}}"#, json_string(&k.id), json_string(&k.name), json_string(&k.arguments)))
            .collect();
        msg += &format!(r#", "tool_calls": [{}]"#, calls.join(", "));
    }
    msg += "}";
    let mut msgs = vec![r#"{"role": "system", "content": "sys"}"#.to_string(), r#"{"role": "user", "content": "go"}"#.to_string(), msg];
    for (i, k) in t.calls.iter().enumerate() {
        let (id, text) = tool_result(i, k);
        msgs.push(format!(r#"{{"role": "tool", "tool_call_id": {}, "content": {}}}"#, json_string(&id), json_string(&text)));
    }
    format!(r#"{{"model": "m", "messages": [{}]}}"#, msgs.join(", "))
}

#[test]
fn the_parsed_turn_sent_back_renders_to_the_text_the_model_wrote() {
    let mut with_calls = 0;
    for (n, c) in CASES.iter().enumerate() {
        let gen = generated(&base(), assistant_of(c), &[]);
        let t = parse_tokens(&tokens_of(&gen, 1));
        assert_turn(c, &t, &format!("case {n}"));

        let req = parse_chat_request(resend(&t).as_bytes()).unwrap_or_else(|e| panic!("case {n}: {e}"));
        let again = render_chat(&req.messages, &req.tools, None).unwrap();

        // the assistant part of the new prompt is the generated text, byte for byte
        let prefix = render_chat(&base(), &[], None).unwrap();
        assert!(again.starts_with(&format!("{prefix}{gen}")), "case {n}:\n{again}\nvs\n{gen}");

        // and what follows is one tool message per call, headed by the name the call carried
        let mut want = format!("{prefix}{gen}");
        for (i, k) in t.calls.iter().enumerate() {
            want += &format!("<|message_tool|>{}<|content_text|>result {i}<|end_message|>", k.name);
        }
        assert_eq!(again, want, "case {n}");
        with_calls += t.calls.len();
    }
    assert_eq!(with_calls, 5, "the cases carry 5 tool calls");
}

#[test]
fn every_assistant_turn_of_every_capture_round_trips_through_the_real_renderer() {
    let (mut turns, mut calls, mut with_reasoning, mut with_content, mut exact_args, mut members) = (0, 0, 0, 0, 0, 0);
    for (cap, jsonl) in CAPTURES {
        // the last request of a capture holds the whole conversation
        let line = jsonl.lines().filter(|l| !l.trim().is_empty()).last().unwrap();
        let req = parse_chat_request(body_of(line).as_bytes()).unwrap();
        let (msgs, tools) = (&req.messages, &req.tools);
        assert!(req.reasoning_effort.is_none() && tools.len() == 63);
        // the arguments as the client wrote them, per message and call
        let body_json = parse_json(body_of(line)).unwrap();
        for (i, m) in msgs.iter().enumerate() {
            if m.role != Role::Assistant {
                continue;
            }
            let prefix = render_chat(&msgs[..i], tools, None).unwrap();
            let full = render_chat(&msgs[..=i], tools, None).unwrap();
            assert!(full.starts_with(&prefix), "{cap} message {i}");
            let gen = &full[prefix.len()..];

            let t = parse_tokens(&tokens_of(gen, 2));
            assert_eq!(t.warnings, 0, "{cap} message {i}");
            assert_eq!(t.reasoning, m.reasoning.clone().unwrap_or_default(), "{cap} message {i}: reasoning");
            assert_eq!(t.content, text_of(&m.content), "{cap} message {i}: content");
            assert_eq!(t.calls.len(), m.tool_calls.len(), "{cap} message {i}: calls");
            let raw_calls = body_json.get("messages").and_then(|a| a.as_arr()).unwrap()[i].get("tool_calls").and_then(|c| c.as_arr()).unwrap_or(&[]);
            for ((got, sent), raw) in t.calls.iter().zip(&m.tool_calls).zip(raw_calls) {
                let raw_args = raw.get("function").and_then(|f| f.get("arguments")).and_then(|a| a.as_str()).unwrap();
                assert_eq!(got.name, sent.name, "{cap} message {i}");
                // the arguments the parser returns are what the renderer writes for the client's own text
                assert!(gen.contains(&format!("\"args\":{}}}<|end_message|>", got.arguments)), "{cap} message {i}");
                // the same members as the client wrote, as raw text (no number or string passes through a value type
                // here): only the order of the top-level members may differ. qwen-code writes compact JSON, so a member's
                // text is the same on both sides.
                let (mut mg, mut ms) = (top_level_members(&got.arguments), top_level_members(raw_args));
                mg.sort();
                ms.sort();
                assert_eq!(mg, ms, "{cap} message {i}: arguments changed");
                members += mg.len();
                exact_args += (got.arguments == raw_args) as usize;
            }
            turns += 1;
            calls += t.calls.len();
            with_reasoning += !t.reasoning.is_empty() as usize;
            with_content += !t.content.is_empty() as usize;
        }
    }
    // non-vacuity: the numbers are an independent count over the four captures' last requests
    assert_eq!((turns, calls, with_reasoning, with_content), (48, 48, 14, 22), "census of the last requests: assistant turns / tool calls / reasoning turns / content turns");
    // qwen-code sends `file_path, old_string, new_string`; T writes the keys sorted, so the 5 `edit` calls whose keys
    // are not already in order (an independent count over the captures) come back reordered, the other 43 unchanged
    assert_eq!(exact_args, 43);
    assert_eq!(members, MEMBERS_IN_CAPTURE_ARGS, "members compared");
}

/// The text of a content: the string itself, or the text parts joined with no separator.
fn text_of(c: &Content) -> String {
    match c {
        Content::None => String::new(),
        Content::Text(s) => s.clone(),
        Content::Parts(ps) => ps.iter().map(|p| if let Part::Text(s) = p { s.as_str() } else { "" }).collect(),
    }
}

/// The members of a JSON object text, each as written (`"key":value`), split at the commas of the top level.
fn top_level_members(json: &str) -> Vec<String> {
    let (mut out, mut cur) = (Vec::new(), String::new());
    let (mut depth, mut in_str, mut esc) = (0usize, false, false);
    for c in json.trim().chars() {
        if in_str {
            cur.push(c);
            match (esc, c) {
                (true, _) => esc = false,
                (false, '\\') => esc = true,
                (false, '"') => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => {
                in_str = true;
                cur.push(c);
            }
            '{' | '[' => {
                depth += 1;
                if depth > 1 {
                    cur.push(c);
                }
            }
            '}' | ']' => {
                depth -= 1;
                if depth >= 1 {
                    cur.push(c);
                }
            }
            ',' if depth == 1 => out.push(std::mem::take(&mut cur).trim().to_string()),
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

#[test]
fn top_level_members_splits_at_the_top_level_only() {
    assert_eq!(top_level_members(r#"{"b":{"x":1,"y":[1,2]},"a":"p,q}","c":1.0}"#), [r#""b":{"x":1,"y":[1,2]}"#, r#""a":"p,q}""#, r#""c":1.0"#]);
    assert_eq!(top_level_members("{}"), Vec::<String>::new());
    assert_eq!(top_level_members(r#"{ "z": 1 , "a" : "q\\\"," }"#), [r#""z": 1"#, r#""a" : "q\\\",""#]);
}

#[test]
fn an_argument_the_client_wrote_unsorted_comes_back_sorted() {
    // a client that re-serializes with its own key order is rendered by T in sorted order, and the parser
    // returns the sorted form, so the second turn's text equals the first
    let c = &CASES[0];
    let gen = generated(&base(), assistant_of(c), &[]);
    let t = parse_tokens(&tokens_of(&gen, 1));
    assert_ne!(c.calls[0].1, t.calls[0].arguments, "the case holds unsorted arguments");
    assert_eq!(t.calls[0].arguments, c.calls[0].2);
}

/// The same checks with the real vocabulary: run with `INKLING_GGUF=<path to an Inkling-2-Mini gguf>`.
#[test]
#[ignore = "needs INKLING_GGUF=<path to an Inkling-2-Mini gguf>"]
fn a_rendered_turn_parses_back_with_the_real_tokenizer() {
    use inkling::gguf::Gguf;
    use inkling::tokenizer::Tokenizer;
    let p = common::gguf();
    let g = Gguf::open(&p).unwrap();
    let tk = Tokenizer::load(&g);
    assert_eq!(Specials::from_tokenizer(&tk).unwrap(), S);
    for (n, c) in CASES.iter().enumerate() {
        let gen = generated(&base(), assistant_of(c), &[]);
        let ids = tk.encode(&gen, true);
        let toks: Vec<(u32, Vec<u8>)> = ids.iter().map(|&id| (id, tk.decode_bytes(id))).collect();
        assert_turn(c, &parse_tokens(&toks), &format!("real tokenizer, case {n}"));
    }
}
