// SPDX-License-Identifier: GPL-3.0-or-later
//! Every G1a fixture goes through the renderer, with structural checks on the
//! text. Token-level parity against the reference Jinja render is G1a's own
//! harness (bead gj36.2.6); this test only shows the renderer accepts the whole
//! set and that its output has the shape T gives it.
//!
//! The mapping below (fixture JSON -> `render::Message`) is what the request
//! parser's typed structs have to reproduce.
//!
//! Set `G1A_DUMP_DIR` to also write each rendered text to `<dir>/<fixture>.txt`.

use inkling::multistream::{parse_json, JVal};
use inkling::openai::render::{render_chat, Content, Effort, Message, Part, Role, ToolCall, ToolSpec};
use std::fs;
use std::path::PathBuf;

fn s(v: Option<&JVal>) -> Option<String> {
    v.and_then(|v| v.as_str()).map(str::to_string)
}

fn part(p: &JVal) -> Part {
    if let Some(t) = p.as_str() {
        return Part::Text(t.into());
    }
    match s(p.get("type")).as_deref() {
        None | Some("text") | Some("input_text") => Part::Text(s(p.get("text")).unwrap_or_default()),
        Some("image") | Some("input_image") | Some("image_url") => Part::Image,
        Some("audio") | Some("input_audio") | Some("audio_url") => Part::Audio,
        Some(other) => Part::Unsupported(other.into()),
    }
}

fn message(m: &JVal) -> Message {
    let role = match m.get("role").and_then(JVal::as_str).unwrap() {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        r => panic!("role {r}"),
    };
    let content = match m.get("content") {
        Some(JVal::Str(t)) => Content::Text(t.clone()),
        Some(JVal::Arr(ps)) => Content::Parts(ps.iter().map(part).collect()),
        _ => Content::None,
    };
    let mut out = Message::new(role, content);
    out.reasoning = s(m.get("reasoning_content"));
    out.name = s(m.get("name"));
    out.tool_call_id = s(m.get("tool_call_id"));
    for tc in m.get("tool_calls").and_then(JVal::as_arr).unwrap_or(&[]) {
        let f = tc.get("function").unwrap();
        // The request parser parses the `arguments` string (T refuses a string).
        let arguments = match f.get("arguments") {
            Some(JVal::Str(a)) => parse_json(a).expect("arguments is JSON"),
            Some(v) => v.clone(),
            None => JVal::Null,
        };
        out.tool_calls.push(ToolCall { id: s(tc.get("id")), name: s(f.get("name")).unwrap(), arguments });
    }
    out
}

fn tool(t: &JVal) -> ToolSpec {
    let f = t.get("function").unwrap_or(t);
    ToolSpec {
        kind: s(t.get("type")),
        name: s(f.get("name")).unwrap(),
        description: s(f.get("description")),
        parameters: f.get("parameters").cloned(),
    }
}

fn effort(d: &JVal) -> Option<Effort> {
    match d.get("reasoning_effort") {
        Some(JVal::Str(e)) => Some(Effort::Named(e.clone())),
        Some(JVal::Num(n)) => Some(Effort::Value(*n)),
        _ => None,
    }
}

fn fixtures() -> Vec<(String, JVal)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/g1a");
    let mut v = Vec::new();
    for e in fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().and_then(|x| x.to_str()) == Some("json") {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            v.push((name, parse_json(&fs::read_to_string(&p).unwrap()).unwrap()));
        }
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

fn count(hay: &str, needle: &str) -> usize {
    hay.matches(needle).count()
}

#[test]
fn every_g1a_fixture_renders_with_the_shape_of_t() {
    let all = fixtures();
    // G1a needs at least 50; the committed set is larger. A vacuous pass over an
    // empty directory must fail.
    assert!(all.len() >= 50, "only {} fixtures found", all.len());
    let dump = std::env::var("G1A_DUMP_DIR").ok().map(PathBuf::from);
    let mut with_tools = 0;
    for (name, d) in &all {
        let msgs: Vec<Message> = d.get("messages").and_then(JVal::as_arr).unwrap().iter().map(message).collect();
        let tools: Vec<ToolSpec> = d.get("tools").and_then(JVal::as_arr).unwrap_or(&[]).iter().map(tool).collect();
        let eff = effort(d);
        let text = render_chat(&msgs, &tools, eff.as_ref()).unwrap_or_else(|e| panic!("{name}: {e}"));
        if let Some(dir) = &dump {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join(format!("{name}.txt")), &text).unwrap();
        }

        // tools: declared first, once, and only when there are some
        if tools.is_empty() {
            assert_eq!(count(&text, "tool_declare"), 0, "{name}");
        } else {
            with_tools += 1;
            assert!(text.starts_with("<|message_system|>tool_declare<|content_xml|>["), "{name}");
            assert_eq!(count(&text, "<|content_xml|>"), 1, "{name}");
        }
        // exactly one effort message, before the first non-system message
        assert_eq!(count(&text, "Thinking effort level: "), 1, "{name}");
        let first_non_system = msgs.iter().position(|m| m.role != Role::System).unwrap();
        let eff_at = text.find("Thinking effort level: ").unwrap();
        let before = &text[..eff_at];
        let n_sys_before = first_non_system;
        assert!(
            count(before, "<|message_system|><|content_text|>") >= n_sys_before,
            "{name}: system messages must precede the effort message"
        );
        // one end_sampling per assistant message, and the last message decides the tail
        let n_assistant = msgs.iter().filter(|m| m.role == Role::Assistant).count();
        assert_eq!(count(&text, "<|content_model_end_sampling|>"), n_assistant, "{name}");
        assert_eq!(
            text.ends_with("<|content_model_end_sampling|>"),
            msgs.last().unwrap().role == Role::Assistant,
            "{name}"
        );
        // one invocation block per call, one tool message per tool result
        let n_calls: usize = msgs.iter().map(|m| m.tool_calls.len()).sum();
        assert_eq!(count(&text, "<|content_invoke_tool_json|>"), n_calls, "{name}");
        let n_tool = msgs.iter().filter(|m| m.role == Role::Tool).count();
        assert_eq!(count(&text, "<|message_tool|>"), n_tool, "{name}");
        // no generation prompt: the text never ends with a bare model header
        assert!(!text.ends_with("<|message_model|>"), "{name}");
    }
    assert!(with_tools >= 49, "only {with_tools} fixtures declared tools");
}

#[test]
fn effort_fixtures_print_the_expected_level() {
    let want = [
        ("syn-09-effort-none-plain", "0"),
        ("syn-11-effort-low-plain", "0.2"),
        ("syn-13-effort-medium-plain", "0.7"),
        ("syn-15-effort-high-plain", "0.9"),
        ("syn-17-effort-xhigh-plain", "0.99"),
        ("p0-run1-req01", "0.9"),
    ];
    let all = fixtures();
    for (name, level) in want {
        let d = &all.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no fixture {name}")).1;
        let msgs: Vec<Message> = d.get("messages").and_then(JVal::as_arr).unwrap().iter().map(message).collect();
        let eff = effort(d);
        let text = render_chat(&msgs, &[], eff.as_ref()).unwrap();
        assert!(
            text.contains(&format!("Thinking effort level: {level}<|end_message|>")),
            "{name}: expected level {level}"
        );
    }
}

#[test]
fn repeated_id_fixtures_concatenate_tool_names() {
    // syn-07: the second call and its result take the id of the first, in one turn.
    let all = fixtures();
    let d = &all.iter().find(|(n, _)| n == "syn-07-repeated-id-same-turn").unwrap().1;
    let msgs: Vec<Message> = d.get("messages").and_then(JVal::as_arr).unwrap().iter().map(message).collect();
    let text = render_chat(&msgs, &[], None).unwrap();
    // The shared id yields two names on each of the two results that carry it.
    let headers: Vec<&str> = text
        .split("<|message_tool|>")
        .skip(1)
        .map(|p| p.split("<|content_text|>").next().unwrap())
        .collect();
    assert_eq!(headers.len(), 3);
    assert_eq!(headers[0], headers[1], "two results with one id share a header");
    assert!(headers[0].len() > headers[2].len(), "a repeated id concatenates the names of both calls: {headers:?}");
}
