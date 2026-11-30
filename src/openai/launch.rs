//! What `serve-openai` builds from its command line before the model loads (gj36.2.17 S2): the server's static
//! state, its prompt renderer with the `--effort` default, the engine options (`--token-log`, `--seed`) and the
//! listener config (`--host`, `--port`). It lives here, not in `main.rs`, so a test can check that each flag reaches
//! the part that acts on it; `main.rs` only loads the model and starts the threads.

use super::convert;
use super::engine_api::{RealOptions, ServerPrompts, SharedTokenizer};
use super::render;
use super::server::{ServerConfig, StaticState};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, OnceLock};

/// The `serve-openai` flags, already parsed and validated by `main.rs`.
#[derive(Debug, Clone)]
pub struct LaunchOptions {
    pub model: String,
    pub model_name: String,
    pub ctx: usize,
    pub effort: String,
    pub host: String,
    pub port: u16,
    pub token_log: Option<String>,
    pub seed: u64,
    /// `--park-bytes`: the parked-context cap in bytes (gj36.3.1).
    pub park_bytes: usize,
    /// `--no-pin-head` turns this off: keep the snapshot at the end of the tool declaration (bead eza3).
    pub pin_head: bool,
}

/// Everything the flags configure, ready to hand to the server and the engine factory.
pub struct Wiring {
    pub cfg: ServerConfig,
    pub state: Arc<StaticState>,
    pub prompts: Arc<ServerPrompts>,
    /// Filled by the engine factory once the model is loaded; `prompts` tokenizes through it.
    pub tk: SharedTokenizer,
    pub real: RealOptions,
    /// The `--effort` default as a number.
    pub effort: f64,
}

/// A model path that cannot be loaded is refused before the port is bound: `Engine::load` aborts the process on a bad
/// path, which left a listening server that answered 503 and then died (gj36.2.16 minor 4). Checks that the path is a
/// readable file that starts with the GGUF magic.
pub fn check_model_file(path: &str) -> Result<(), String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open model {path}: {e}"))?;
    if !f.metadata().map_err(|e| format!("cannot stat model {path}: {e}"))?.is_file() {
        return Err(format!("model {path} is not a file"));
    }
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(|e| format!("cannot read model {path}: {e}"))?;
    if &magic != b"GGUF" {
        return Err(format!("model {path} is not a GGUF file (no GGUF magic)"));
    }
    Ok(())
}

/// sha256 of T, the `tokenizer.chat_template` that `render.rs` implements and the G1a gate validated (6868 bytes, from
/// `inkling-2-mini-gguf@23c938b0`; see `tests/fixtures/g1a/README.md`).
pub const VALIDATED_TEMPLATE_SHA256: &str = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc";

/// `Ok` when `template` (the GGUF's `tokenizer.chat_template`, `None` if the key is absent or not a string) hashes to
/// `expected`. The renderer is hardcoded to T, so any other template would render prompts the model was not trained on
/// and nothing would say so (RDR-017 close critique S5).
pub fn check_template_hash(template: Option<&str>, expected: &str) -> Result<(), String> {
    let Some(t) = template else {
        return Err(format!(
            "the GGUF has no string `tokenizer.chat_template`; serve-openai renders only the chat template G1a validated (template T, sha256 {expected})"
        ));
    };
    let got = crate::sha256::sha256_hex(t.as_bytes());
    if got == expected {
        return Ok(());
    }
    Err(format!(
        "the GGUF's tokenizer.chat_template ({} bytes) has sha256 {got}, not {expected}, the template G1a validated (template T); \
         serve-openai renders only T and would build wrong prompts silently. Re-run the G1a gate on this GGUF and update render.rs before serving it",
        t.len()
    ))
}

/// Read the GGUF header of `path` and refuse unless its chat template is T. Run before the port is bound, like
/// `check_model_file` (which must already have passed: `Gguf::open` aborts on a non-GGUF file). `run` and `chat` do
/// not call this: they build their prompts from fixed special tokens in `main.rs` and never read the template.
pub fn check_chat_template(path: &str) -> Result<(), String> {
    check_chat_template_against(path, VALIDATED_TEMPLATE_SHA256)
}

/// `check_chat_template` with the expected hash given, so a test can accept a synthetic GGUF without T's text.
fn check_chat_template_against(path: &str, expected: &str) -> Result<(), String> {
    let g = crate::gguf::Gguf::open(path).map_err(|e| format!("cannot read model {path}: {e}"))?;
    let t = match g.kv.get("tokenizer.chat_template") {
        Some(crate::gguf::Value::S(s)) => Some(s.as_str()),
        _ => None,
    };
    check_template_hash(t, expected).map_err(|e| format!("model {path}: {e}"))
}

/// Build the wiring. Errors are the flag mistakes `main.rs` already reports at parse time, repeated here so the
/// function is safe on its own.
pub fn wire(o: &LaunchOptions) -> Result<Wiring, String> {
    let effort = convert::parse_effort_flag(&o.effort)?;
    let host: IpAddr = o.host.parse().map_err(|_| format!("--host {:?}: not an IP address", o.host))?;
    let tk: SharedTokenizer = Arc::new(OnceLock::new());
    let state = Arc::new(StaticState::new(&o.model_name, o.ctx, &render::format_effort(effort)));
    let prompts = Arc::new(ServerPrompts { tk: tk.clone(), default_effort: Some(effort) });
    let cfg = ServerConfig { bind: SocketAddr::new(host, o.port), ..ServerConfig::default() };
    let real = RealOptions { token_log: o.token_log.clone(), seed: o.seed, park_bytes: o.park_bytes, pin_head: o.pin_head };
    Ok(Wiring { cfg, state, prompts, tk, real, effort })
}

/// The line printed once the listener is bound. It shows the address the socket really has, so `--port 0` (a free port
/// picked by the OS) tells the caller which one.
pub fn listening_line(addr: SocketAddr, model_name: &str, effort: f64) -> String {
    format!("serve-openai listening on http://{addr} (port {}, model {model_name}, effort {})", addr.port(), render::format_effort(effort))
}

/// A warning for a `--host` that is not loopback: the server has no authentication and answers anyone who can reach it.
pub fn host_warning(ip: IpAddr) -> Option<String> {
    (!ip.is_loopback()).then(|| {
        format!("WARN serve-openai is bound to {ip}, which is not loopback: it has no authentication, so anything that can reach this address can use the model")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::request::parse_chat_request;

    fn opts() -> LaunchOptions {
        LaunchOptions {
            model: "/m.gguf".into(),
            model_name: "inkling-2-mini".into(),
            ctx: 131072,
            effort: "0.9".into(),
            host: "127.0.0.1".into(),
            port: 8765,
            token_log: None,
            seed: 5,
            park_bytes: 4 << 30,
            pin_head: true,
        }
    }

    fn req(extra: &str) -> crate::openai::request::ChatRequest {
        let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
        parse_chat_request(body.as_bytes()).unwrap()
    }

    /// The prompt text the server would tokenize for `r`, with the wiring's default effort.
    fn prompt_text(w: &Wiring, r: &crate::openai::request::ChatRequest) -> String {
        let (segs, _) = convert::render_input(r, w.prompts.default_effort).unwrap();
        render::segments_text(&segs)
    }

    #[test]
    fn the_effort_flag_is_the_default_effort_line_of_the_prompt() {
        let w = wire(&LaunchOptions { effort: "0.1".into(), ..opts() }).unwrap();
        let text = prompt_text(&w, &req(""));
        assert!(text.contains("Thinking effort level: 0.1"), "{text}");
        assert!(!text.contains("Thinking effort level: 0.9"), "{text}");
        // a named level reaches the prompt as its number
        let w = wire(&LaunchOptions { effort: "low".into(), ..opts() }).unwrap();
        assert!(prompt_text(&w, &req("")).contains("Thinking effort level: 0.2"));
        // with no flag the server default is 0.9 (main.rs)
        let w = wire(&opts()).unwrap();
        assert!(prompt_text(&w, &req("")).contains("Thinking effort level: 0.9"));
    }

    #[test]
    fn a_requests_own_effort_wins_over_the_flag() {
        let w = wire(&LaunchOptions { effort: "0.1".into(), ..opts() }).unwrap();
        let text = prompt_text(&w, &req(r#","reasoning_effort":"high""#));
        assert!(text.contains("Thinking effort level: 0.9"), "{text}");
        assert!(!text.contains("Thinking effort level: 0.1"), "{text}");
    }

    #[test]
    fn the_flags_reach_the_state_the_engine_options_and_the_listener() {
        let w = wire(&LaunchOptions { token_log: Some("/t.log".into()), host: "0.0.0.0".into(), port: 9100, model_name: "x".into(), ctx: 65024, effort: "low".into(), ..opts() }).unwrap();
        assert_eq!(w.real.token_log.as_deref(), Some("/t.log"));
        assert_eq!(w.real.seed, 5);
        assert_eq!(w.real.park_bytes, 4 << 30);
        assert!(w.real.pin_head);
        assert!(!wire(&LaunchOptions { pin_head: false, ..opts() }).unwrap().real.pin_head);
        assert_eq!(wire(&LaunchOptions { park_bytes: 0, ..opts() }).unwrap().real.park_bytes, 0, "0 is how parking is turned off");
        assert_eq!(w.cfg.bind, "0.0.0.0:9100".parse().unwrap());
        assert_eq!((w.state.model.as_str(), w.state.n_ctx, w.state.effort.as_str()), ("x", 65024, "0.2"));
        assert_eq!(w.effort, 0.2);
        assert_eq!(wire(&opts()).unwrap().real.token_log, None);
        assert!(w.tk.get().is_none(), "the tokenizer is filled by the engine factory, not by wiring");
    }

    #[test]
    fn a_bad_flag_is_an_error_not_a_panic() {
        assert!(wire(&LaunchOptions { effort: "extreme".into(), ..opts() }).err().unwrap().contains("--effort"));
        assert!(wire(&LaunchOptions { host: "localhost".into(), ..opts() }).err().unwrap().contains("--host"));
    }

    #[test]
    fn the_listening_line_names_the_bound_port_and_a_non_loopback_host_is_warned_about() {
        let l = listening_line("127.0.0.1:54321".parse().unwrap(), "inkling-2-mini", 0.9);
        assert_eq!(l, "serve-openai listening on http://127.0.0.1:54321 (port 54321, model inkling-2-mini, effort 0.9)");
        assert!(host_warning("127.0.0.1".parse().unwrap()).is_none());
        assert!(host_warning("::1".parse().unwrap()).is_none());
        for h in ["0.0.0.0", "192.168.1.5", "::"] {
            let w = host_warning(h.parse().unwrap()).unwrap_or_else(|| panic!("no warning for {h}"));
            assert!(w.starts_with("WARN") && w.contains(h) && w.contains("no authentication"), "{w}");
        }
    }

    #[test]
    fn a_model_path_that_cannot_be_loaded_is_refused_with_a_reason() {
        let dir = std::env::temp_dir().join(format!("inkling-modelcheck-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = |n: &str| dir.join(n).to_str().unwrap().to_string();
        assert!(check_model_file(&p("missing.gguf")).unwrap_err().contains("cannot open"));
        assert!(check_model_file(dir.to_str().unwrap()).unwrap_err().contains("not a file"));
        std::fs::write(p("empty.gguf"), b"").unwrap();
        assert!(check_model_file(&p("empty.gguf")).unwrap_err().contains("cannot read"));
        std::fs::write(p("text.gguf"), b"hello world").unwrap();
        assert!(check_model_file(&p("text.gguf")).unwrap_err().contains("not a GGUF"));
        std::fs::write(p("ok.gguf"), b"GGUF\x03\0\0\0").unwrap();
        assert_eq!(check_model_file(&p("ok.gguf")), Ok(()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------------------- the chat-template guard (S5)

    /// A GGUF with no tensors and the given metadata: (key, value type, raw value bytes).
    fn synthetic_gguf(name: &str, kv: &[(&str, u32, Vec<u8>)]) -> String {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, ty, v) in kv {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(v);
        }
        let p = std::env::temp_dir().join(format!("inkling-tmplguard-{}-{name}.gguf", std::process::id()));
        std::fs::write(&p, b).unwrap();
        p.to_str().unwrap().to_string()
    }

    fn str_val(s: &str) -> Vec<u8> {
        let mut v = (s.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(s.as_bytes());
        v
    }

    #[test]
    fn the_template_hash_is_checked_and_a_refusal_names_both_hashes() {
        let h = crate::sha256::sha256_hex(b"template");
        assert_eq!(check_template_hash(Some("template"), &h), Ok(()));
        let e = check_template_hash(Some("template2"), &h).unwrap_err();
        assert!(e.contains(&crate::sha256::sha256_hex(b"template2")) && e.contains(&h) && e.contains("G1a validated") && e.contains("template T"), "{e}");
        let e = check_template_hash(None, &h).unwrap_err();
        assert!(e.contains("no string `tokenizer.chat_template`") && e.contains(&h), "{e}");
        // one character off is refused
        assert!(check_template_hash(Some("templatf"), &h).is_err());
        assert!(check_template_hash(Some(""), &h).is_err());
    }

    #[test]
    fn a_gguf_whose_chat_template_is_not_t_is_refused_before_load() {
        let t = "{{ bos_token }}some template";
        let ok = synthetic_gguf("ok", &[("tokenizer.chat_template", 8, str_val(t))]);
        let want = crate::sha256::sha256_hex(t.as_bytes());
        assert_eq!(check_chat_template_against(&ok, &want), Ok(()));
        // the same file against T's real hash: refused, with both hashes in the message
        let e = check_chat_template(&ok).unwrap_err();
        assert!(e.contains(&want) && e.contains(VALIDATED_TEMPLATE_SHA256) && e.contains("G1a validated") && e.contains(&ok), "{e}");
        // a mutated template, key absent, key of the wrong type
        let mutated = synthetic_gguf("mut", &[("tokenizer.chat_template", 8, str_val("{{ bos_token }}some templatf"))]);
        assert!(check_chat_template_against(&mutated, &want).is_err());
        let absent = synthetic_gguf("absent", &[("general.name", 8, str_val("x"))]);
        assert!(check_chat_template_against(&absent, &want).unwrap_err().contains("no string"));
        let wrong_type = synthetic_gguf("int", &[("tokenizer.chat_template", 4, 7u32.to_le_bytes().to_vec())]);
        assert!(check_chat_template_against(&wrong_type, &want).unwrap_err().contains("no string"));
        for f in [ok, mutated, absent, wrong_type] {
            let _ = std::fs::remove_file(f);
        }
    }

    #[test]
    #[ignore = "needs INKLING_GGUF=<path to the Inkling-2-Mini gguf>"]
    fn the_real_gguf_template_is_t() {
        let p = std::env::var("INKLING_GGUF").expect("set INKLING_GGUF");
        assert_eq!(check_chat_template(&p), Ok(()), "G1a validated this GGUF's template; the pinned hash must match it");
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let Some(crate::gguf::Value::S(t)) = g.kv.get("tokenizer.chat_template") else { panic!("no template") };
        assert_eq!(t.len(), 6868);
        // non-vacuity: one changed character is refused against the same pin
        let mutated = format!("{t} ");
        assert!(check_template_hash(Some(&mutated), VALIDATED_TEMPLATE_SHA256).is_err());
    }

}
