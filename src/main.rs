// Modified by Hal Hildebrand and Rowan, 2026 (GPL-3.0-or-later).
use phlegethon::batch::{self, BatchEngine, SampleCfg};
use phlegethon::engine::{self, Engine};
use phlegethon::{kv256k, kv_probe, kv_share, metal, offload, persona, webui};
use phlegethon::openai::{convert, engine_api as openai_engine, launch as openai_launch, render, server as openai_server};
use phlegethon::multistream::{MsAdapter, MsEngine, MsSamplerCfg, CH_AGENT_IN, CH_USER_IN};
use phlegethon::sampler::{top_k_capped, Sampler};
use phlegethon::session::{Renderer, Session};
use phlegethon::tokenizer::Tokenizer;
use phlegethon::metal::CmdBufWait;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::VecDeque;
use std::io::{BufRead, Write};

const DEFAULT_MODEL: &str = "~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf";
const DEFAULT_ADAPTER: &str = "/Users/eris/Documents/Programming/Projects/inkling-multistream/checkpoints/native_ms_v5_selfplay_rl_best.imsa";

const USAGE: &str = "phlegethon - a hand-fused Metal inference engine for Thinking Machines Inkling 2 Mini

usage: phlegethon <command> [options]

commands:
  chat              interactive multi-turn chat (KV cache reused across turns)
  run -p TEXT       one prompt, streamed
  multistream       run 7-channel Multi-Stream inference with an .imsa adapter (-a PATH -p TEXT)
  serve             launch interactive 7-channel Multi-Stream WebUI (--adapter PATH --port 8765)
  serve-openai      OpenAI-compatible /v1/chat/completions server (-m GGUF -c 131072 --port N [--host 127.0.0.1]
                    [--effort 0.9] [--model-name inkling-2-mini] [--token-log PATH] [--seed S]); dense fp16 K/V only; --temp, --top-p,
                    --top-k, -n, --system, -p and the other run-only flags are refused (each request carries its own)
  persona-serve     launch single-stream Dual-Persona (Eris <-> Ziz) Option B LoRA Chat WebUI
  persona-check     verify Option B Dual-Persona prefill/decode parity and sample speed
  batch             high-throughput parallel batch generation (-b N, -p TEXT or --prompts FILE)
  bench             greedy prefill + decode benchmark
  bench-batch       parallel batched decode throughput sweep (-b N or -b 1,8,32,64,128,256)
  check --ref P     compare logits against a llama.cpp reference dump (tools/ref_logits)
  binv --ref P      batch invariance: prefill P.tokens split at each INK_SPLITS point (default 0,1,5,16,23,100,1001; points at or past the
                    prompt length are skipped with a note) and require identical final logits, on the fp16 tensor prefill when
                    the GPU has it and then on the fallback prefill (one engine at a time)
  check-batch --ref P  verify batched decode (independent & shared-prefix) against single-stream & ref

options:
  -m, --model PATH  GGUF file (default: LM Studio's Inkling-2-Mini Q4_K_M)
  -a, --adapter PATH  .imsa Multi-Stream adapter file (multistream/serve)
  --port N          HTTP port (serve, serve-openai; default 8765; serve-openai prints the port it bound, so 0 picks a free one)
  --host ADDR       address serve-openai binds (default 127.0.0.1; anything else warns: the server has no authentication)
  --model-name S    model id serve-openai reports in /v1/models and /props (default inkling-2-mini)
  --park-bytes N    serve-openai: bytes of host memory for parked contexts, so interleaved sessions each prefill only their new
                    suffix (default 4294967296 = 4 GiB; a 32K context takes about 1.5 GiB; 0 turns parking off)
  --no-pin-head     serve-openai: do not keep the snapshot at the end of the tool declaration (a new session that sends
                    the same tools then prefills them again; the snapshot is about 164 MiB, outside --park-bytes)
  --token-log PATH  append the generated token ids to PATH, one request per line, without the end-of-sampling token (run, serve-openai)
  --ticks N         max ticks for multistream CLI (default 96)
  --max-kv N        max non-silent KV keys for multistream/serve (default 4096)
  --silence-penalty F  logit penalty subtracted from <|silence|> (default 0.0)
  --interrupt TEXT  schedule a mid-stream user_input interrupt (multistream CLI)
  --interrupt-at T  tick to inject --interrupt (default 14)
  --peer-kv STR     auto-peer key=val list (e.g. 'code_18=831', multistream CLI)
  -p, --prompt TEXT prompt text (run/bench/batch/multistream)  -f FILE  read the prompt from a file
  --prompts FILE    file with one prompt per line (batch / bench-batch independent mode)
  -b, --batch N     batch size or comma-separated sweep (e.g. -b 256 or -b 1,16,64,128,256)
  --shared          share prompt prefix KV cache across streams (batch/bench-batch/prof-batch)
  --independent     give each stream its own independent KV cache (bench-batch/prof-batch)
  -n N              max new tokens (default 2048, bench 128)
  -c, --ctx N       context length (default 16384; serve-openai 131072)
  --effort E        reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99> (default high; serve-openai: 0.9,
                    used only for requests that name no reasoning_effort)
  --system TEXT     system prompt
  --temp T          temperature (default 1.0; 0 = greedy, fully GPU-pipelined)
  --top-p P, --top-k K, --seed S   (--top-k 0 is off, as a request's top_k 0: every token in run and chat, the most the
                    sampler keeps in the batch modes (64) and run-multistream (128))
  --greedy          same as --temp 0
  --hide-thinking   do not print the reasoning stream
  --kv-disk         (not for serve-openai) keep only half of the (exact) K/V cache in memory while generating; the older half lives in a
                    temporary file and is read back for every token (slower generation)
  --kv8             (not for serve-openai) 8-bit K/V cache: half the cache memory, NOT exact (the default fp16 cache is)
  --max-mem GB      hard cap on batch working GPU memory in GiB (default: safe auto <= 10 GiB)
  --raw             do not apply the chat template; print special tokens";

#[derive(Debug)]
struct Opts {
    model: String, prompt: String, n: usize, ctx: usize, raw: bool, effort: String, reference: String, quiet: bool, stop: usize,
    system: String, temp: f32, top_p: f32, top_k: usize, seed: u64, hide_thinking: bool, n_set: bool,
    batch: String, prompts_file: String, shared: bool, independent: bool, max_mem: Option<f64>,
    adapter: String, adapter_set: bool, port: u16, ticks: usize, max_kv: usize, silence_penalty: f32,
    interrupt: String, interrupt_at: u32, peer_kv: String, temp_set: bool,
    eris: String, ziz: String, webui: String, contexts: String, policy: String, subtest: String,
    kv_bits: u32, topk_pages: usize,
    host: String, model_name: String, token_log: Option<String>, park_bytes: usize, pin_head: bool, kv8: bool, kv_disk: bool, ctx_set: bool, ctx_arg: usize, effort_set: bool,
    /// `--effort` and `--host` as `serve-openai` validated them at parse time (`serve_openai_opts`)
    serve_effort: f64, serve_host: std::net::IpAddr,
    /// flags only `run`, `chat` and the like act on, in the order given; `serve-openai` refuses them
    run_only: Vec<String>,
}

/// the `serve-openai` defaults
const SERVE_OPENAI_CTX: usize = 131072;
const SERVE_OPENAI_EFFORT: &str = "0.9";
/// the parked-context cap: 4 GiB, which holds one parked context up to about 110K tokens and two up to
/// about 50K tokens each (32 KiB of K/V a token plus three 164 MiB snapshots)
const SERVE_OPENAI_PARK_BYTES: usize = 4 << 30;

/// What the command line asked for.
enum Parsed { Command(String, Opts), Help }

fn parse() -> (String, Opts) {
    let home = std::env::var("HOME").unwrap_or_default();
    match parse_from(std::env::args().skip(1), &home) {
        Ok(Parsed::Command(cmd, mut o)) => {
            if o.seed == 0 { o.seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64; }
            // the engine reads these two globals; serve-openai never reaches here with either set (parse_from refuses)
            if o.kv8 { engine::KV8.store(true, std::sync::atomic::Ordering::Relaxed); }
            if o.kv_disk { engine::KV_DISK.store(true, std::sync::atomic::Ordering::Relaxed); }
            (cmd, o)
        }
        Ok(Parsed::Help) => { println!("{USAGE}"); std::process::exit(0) }
        Err(e) => { eprintln!("{e}\n\n{USAGE}"); std::process::exit(2) }
    }
}

/// Parse a command line (without the program name). Pure: no globals, no clock, no exit, so it can be tested. A seed
/// of 0 means "pick one" and is resolved by `parse`.
fn parse_from(args: impl IntoIterator<Item = String>, home: &str) -> Result<Parsed, String> {
    let mut args = args.into_iter();
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let mut o = Opts { model: DEFAULT_MODEL.replace('~', home), prompt: "Write a haiku about the ocean.".into(), n: 2048, ctx: 16384,
                       raw: false, effort: "high".into(), reference: String::new(), quiet: false, stop: 1, system: String::new(),
                       temp: 1.0, top_p: 0.95, top_k: 64, seed: 0, hide_thinking: false, n_set: false,
                       batch: "64".into(), prompts_file: String::new(), shared: false, independent: false, max_mem: None,
                       adapter: DEFAULT_ADAPTER.into(), adapter_set: false, port: 8765, ticks: 96, max_kv: 4096, silence_penalty: 0.0,
                       interrupt: String::new(), interrupt_at: 14, peer_kv: String::new(), temp_set: false,
                       eris: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/runs/eris/pass3_think/adapter_final.ilora".into(),
                       ziz: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/runs/zizzyinky/run1/adapter_best.ilora".into(),
                       webui: "/Users/eris/Documents/Programming/Projects/ErisLLM/inkling2/webui/index.html".into(),
                       contexts: "/Users/eris/Documents/Programming/Projects/ErisLLM/data/dataset/contexts.json".into(),
                       policy: "sweep".into(), subtest: "all".into(), kv_bits: 4, topk_pages: 64,
                       host: "127.0.0.1".into(), model_name: "inkling-2-mini".into(), token_log: None, park_bytes: SERVE_OPENAI_PARK_BYTES, pin_head: true, kv8: false, kv_disk: false,
                       ctx_set: false, ctx_arg: 0, effort_set: false, serve_effort: 0.9, serve_host: std::net::Ipv4Addr::LOCALHOST.into(), run_only: Vec::new() };
    while let Some(a) = args.next() {
        let mut v = || args.next().ok_or_else(|| format!("missing value for {a}"));
        fn num<T: std::str::FromStr>(a: &str, s: String) -> Result<T, String> { s.parse().map_err(|_| format!("{a}: cannot read {s:?} as a number")) }
        match a.as_str() {
            "-m" | "--model" => o.model = v()?,
            "-a" | "--adapter" => { o.adapter = v()?; o.adapter_set = true; }
            "--eris" => o.eris = v()?,
            "--ziz" => o.ziz = v()?,
            "--webui" => o.webui = v()?,
            "--contexts" => o.contexts = v()?,
            "--policy" => o.policy = v()?,
            "--subtest" => o.subtest = v()?,
            "--kv-bits" => o.kv_bits = num(&a, v()?)?,
            "--topk-pages" => o.topk_pages = num(&a, v()?)?,
            "--port" => o.port = num(&a, v()?)?,
            "--host" => o.host = v()?,
            "--model-name" => o.model_name = v()?,
            "--token-log" => o.token_log = Some(v()?),
            "--park-bytes" => o.park_bytes = num(&a, v()?)?,
            "--no-pin-head" => o.pin_head = false,
            "--ticks" => o.ticks = num(&a, v()?)?,
            "--max-kv" => o.max_kv = num(&a, v()?)?,
            "--silence-penalty" => o.silence_penalty = num(&a, v()?)?,
            "--interrupt" => o.interrupt = v()?,
            "--interrupt-at" => o.interrupt_at = num(&a, v()?)?,
            "--peer-kv" => o.peer_kv = v()?,
            "-p" | "--prompt" => { o.run_only.push(a.clone()); o.prompt = v()?; }
            "-f" | "--file" => { o.run_only.push(a.clone()); let f = v()?; o.prompt = std::fs::read_to_string(&f).map_err(|e| format!("read prompt file {f}: {e}"))?; }
            "--prompts" => o.prompts_file = v()?,
            "-b" | "--batch" => o.batch = v()?,
            "--shared" => o.shared = true,
            "--independent" => o.independent = true,
            "--max-mem" => o.max_mem = Some(num(&a, v()?)?),
            "-n" => { o.run_only.push(a.clone()); o.n = num(&a, v()?)?; o.n_set = true; }
            "-c" | "--ctx" => { o.ctx_arg = num::<usize>(&a, v()?)?; o.ctx = o.ctx_arg.div_ceil(64).saturating_mul(64); o.ctx_set = true; }
            "--raw" => { o.run_only.push(a.clone()); o.raw = true; }
            "--kv8" => o.kv8 = true,
            "--kv-disk" => o.kv_disk = true,
            "--effort" => { o.effort = v()?; o.effort_set = true; }
            "--system" => { o.run_only.push(a.clone()); o.system = v()?; }
            "--temp" => { o.run_only.push(a.clone()); o.temp = num(&a, v()?)?; o.temp_set = true; }
            "--top-p" => { o.run_only.push(a.clone()); o.top_p = num(&a, v()?)?; }
            "--top-k" => { o.run_only.push(a.clone()); o.top_k = num(&a, v()?)?; }
            "--seed" => o.seed = num(&a, v()?)?,
            "--greedy" => { o.run_only.push(a.clone()); o.temp = 0.0; o.temp_set = true; }
            "--hide-thinking" => { o.run_only.push(a.clone()); o.hide_thinking = true; }
            "--ref" => o.reference = v()?,
            "-q" => { o.run_only.push(a.clone()); o.quiet = true; }
            "--stop" => o.stop = num(&a, v()?)?,
            "-h" | "--help" => return Ok(Parsed::Help),
            _ => return Err(format!("unknown option {a}")),
        }
    }
    if cmd == "serve-openai" { serve_openai_opts(&mut o)?; }
    Ok(Parsed::Command(cmd, o))
}

/// serve-openai's defaults and refusals. It serves dense fp16 K/V only: the 8-bit cache is not exact, and the disk
/// tier and the sparse pool have no snapshot or rollback behind them, so the options are refused, not ignored.
fn serve_openai_opts(o: &mut Opts) -> Result<(), String> {
    // Sampling, the output length and the system prompt come with each request; a flag for them would be silently
    // ignored, so it is refused.
    if !o.run_only.is_empty() {
        return Err(format!(
            "serve-openai: {} not accepted: they belong to `run` and `chat`. serve-openai takes temperature, top_p, top_k, max_tokens and the system prompt from each request (--seed, --effort, --ctx stay)",
            o.run_only.join(", ")
        ));
    }
    if o.kv8 { return Err("serve-openai: --kv8 is not supported (dense fp16 K/V only)".into()); }
    if o.kv_disk { return Err("serve-openai: --kv-disk is not supported (dense fp16 K/V only)".into()); }
    if !o.ctx_set { o.ctx = SERVE_OPENAI_CTX; }
    // The dense cache has 32-bit offsets: past this the engine aborts the process on the first long prompt, so a
    // context that cannot be served is refused at the command line.
    if o.ctx == 0 || o.ctx > engine::max_dense_ctx() {
        return Err(format!("serve-openai: --ctx {} is outside 64..={} (the dense fp16 K/V cache has 32-bit offsets; the value is rounded up to a multiple of 64)", o.ctx_arg, engine::max_dense_ctx()));
    }
    if !o.effort_set { o.effort = SERVE_OPENAI_EFFORT.into(); }
    o.serve_effort = convert::parse_effort_flag(&o.effort)?;
    o.serve_host = o.host.parse().map_err(|_| format!("--host {:?}: not an IP address", o.host))?;
    if o.model_name.is_empty() { return Err("--model-name must not be empty".into()); }
    Ok(())
}

/// reasoning effort as rendered by the GGUF chat template
fn effort_str(e: &str) -> String {
    // the level table and the number's text are the renderer's (src/openai/render.rs), so the two cannot drift;
    // the CLI alone also takes a bare number and falls back to the default for an unknown word
    let e = e.trim();
    let v = render::effort_value(e).unwrap_or_else(|| e.parse::<f64>().unwrap_or(0.9).clamp(0.0, 0.99));
    render::format_effort(v)
}

fn first_turn(o: &Opts, user: &str) -> String {
    let mut s = String::new();
    if !o.system.is_empty() { s += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system); }
    s += &format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", effort_str(&o.effort));
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
}

fn softcap(x: f32, c: f32) -> f32 { if c > 0.0 { c * (x / c).tanh() } else { x } }

/// The sampler of `run` and `chat`. `--top-k 0` turns the cut off, as a `top_k` of 0 does on `serve-openai`.
fn run_sampler(o: &Opts, softcap: f32) -> Sampler {
    Sampler::new(o.temp, top_k_capped(o.top_k as u64, usize::MAX), o.top_p, softcap, o.seed)
}

/// The GPU sampler's settings for the batch modes (`run-batch`, `bench-batch`, `prof-batch`). `--top-k 0` is off, which
/// there means the 64 candidates the GPU sampler keeps (`batch::GPU_TOP_K_MAX`).
fn sample_cfg(o: &Opts) -> SampleCfg {
    SampleCfg::from_flags(o.temp, o.top_k as u64, o.top_p, o.seed)
}

/// The sampler of `run-multistream`. `--top-k 0` is off, which there means the 128 candidates its sampler keeps.
fn ms_sampler(o: &Opts, temp: f32) -> MsSamplerCfg {
    MsSamplerCfg::new(temp, top_k_capped(o.top_k as u64, MsSamplerCfg::TOP_K_MAX), o.top_p, o.silence_penalty, o.seed)
}

fn run(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    if std::env::var("INK_KV_PREALLOC").is_ok() { eng.reserve(o.ctx, false); }     // dev: no cache growth (to compare against)
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = run_sampler(o, eng.softcap);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let toks = tk.encode(&text, true);
    eng.prepare(toks.len(), toks.len());       // working memory for this prompt, mapped before the prefill starts
    let first = sess.prefill(&toks);
    let mut out = std::io::stdout();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    let mut ids: Vec<u32> = Vec::new();
    sess.generate(first, o.n, &mut sampler, |t| { ids.push(t); if !o.quiet { r.push(&tk, t, &mut out); } true });
    r.end(&mut out);
    if let Some(path) = &o.token_log {
        if let Err(e) = openai_engine::append_token_log(path, &ids) { eprintln!("[phlegethon] WARN token log {path}: {e}"); }
    }
    let s = sess.stats;
    eprintln!("\n[phlegethon] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{} | {} at {} tokens",
              s.prompt_tokens, s.prompt_tokens as f64 / s.prompt_time.as_secs_f64(), s.gen_tokens, s.gen_tokens as f64 / s.gen_time.as_secs_f64(),
              if sampler.greedy() { " (greedy)" } else { "" }, kv_note(&eng, sess.n_past), sess.n_past);
}

fn chat(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = run_sampler(o, eng.softcap);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    eprintln!("[phlegethon] chat ready (effort {}, {}). empty line or Ctrl-D to quit, /reset to clear the context.",
              o.effort, if sampler.greedy() { "greedy".to_string() } else { format!("temp {}", o.temp) });
    let mut turn = 0;
    loop {
        print!("\n\x1b[1m> \x1b[0m"); out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 { break; }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        if line.trim().is_empty() { break; }
        if line.trim() == "/reset" { sess = Session::new(&eng, &tk); turn = 0; eprintln!("[context cleared]"); continue; }
        let text = if turn == 0 { first_turn(o, &line) } else { format!("<|message_user|><|content_text|>{line}<|end_message|>") };
        turn += 1;
        let before = sess.stats;
        let toks = tk.encode(&text, true);
        if sess.ctx_left() < toks.len() + 64 { eprintln!("[context full: /reset]"); continue; }
        let first = sess.prefill(&toks);
        let mut r = Renderer::new(!o.hide_thinking, o.raw);
        let max = o.n.min(sess.ctx_left().saturating_sub(4));
        sess.generate(first, max, &mut sampler, |t| { r.push(&tk, t, &mut out); true });
        r.end(&mut out);
        let s = sess.stats;
        let (pt, gt) = (s.prompt_tokens - before.prompt_tokens, s.gen_tokens - before.gen_tokens);
        eprintln!("\n\x1b[2m[{pt} prompt tok @ {:.0} tok/s · {gt} tok @ {:.1} tok/s · context {}/{} · {}]\x1b[0m",
                  pt as f64 / (s.prompt_time - before.prompt_time).as_secs_f64(), gt as f64 / (s.gen_time - before.gen_time).as_secs_f64(),
                  sess.n_past, eng.max_ctx, kv_note(&eng, sess.n_past));
    }
}

fn bench(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    if let Ok(v) = std::env::var("INK_SKIP") { eng.skip.set(v.parse().unwrap()); }
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 128 };
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let toks = tk.encode(&text, true);
    let mut sampler = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    // warm-up pass (pipelines, page mappings)
    { let mut s = Session::new(&eng, &tk); let f = s.prefill(&toks[..toks.len().min(64)]); s.generate(f, 8, &mut sampler, |_| true); }
    let mut sess = Session::new(&eng, &tk);
    eng.prepare(toks.len(), toks.len());       // as `run` does: working memory allocated and mapped before the clock starts
    let first = sess.prefill(&toks);
    sess.generate(first, n, &mut sampler, |_| true);
    let s = sess.stats;
    println!("prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
             s.prompt_tokens, s.prompt_time.as_secs_f64() * 1e3, s.prompt_tokens as f64 / s.prompt_time.as_secs_f64(),
             s.gen_tokens, s.gen_time.as_secs_f64() * 1e3, s.gen_tokens as f64 / s.gen_time.as_secs_f64());
    println!("memory besides the weights: {} at {} tokens | prefill scratch {:.0} MiB while prefilling, {:.1} MiB while generating",
             kv_note(&eng, sess.n_past), sess.n_past, s.peak_scratch as f64 / 1048576.0, eng.mem().1 as f64 / 1048576.0);
    if eng.tier_on() {
        let (rb, rt) = eng.tier_io();
        println!("K/V file: {:.0} MiB read per token, {:.1} GiB/s, {:.1} ms of each token's {:.1} ms", rb as f64 / 1048576.0 / s.gen_tokens as f64,
                 rb as f64 / 1073741824.0 / rt.as_secs_f64(), rt.as_secs_f64() * 1e3 / s.gen_tokens as f64, s.gen_time.as_secs_f64() * 1e3 / s.gen_tokens as f64);
    }
}

/// the K/V cache as it is held right now (with --kv-disk: the part in memory and the part that is only in the file)
fn kv_note(eng: &Engine, n: usize) -> String {
    let mib = |b: usize| b as f64 / 1048576.0;
    if eng.tier_on() { format!("K/V cache {:.0} MiB in memory + {:.0} MiB on disk (all in memory: {:.0} MiB)", mib(eng.mem().0), mib(eng.kv_disk_bytes(n)), mib(eng.kv_exact_bytes(n))) }
    else { format!("K/V cache {:.0} MiB", mib(eng.mem().0)) }
}

fn check(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    // the dump may hold only the last positions (trimmed references): align it to the end of the token list
    assert!(reflog.len() % nv == 0 && reflog.len() <= toks.len() * nv);
    let first_ref = toks.len() - reflog.len() / nv;
    eng.reset();
    eng.set_tokens(0, &toks);
    // --pf N: prefill the first N tokens as one batch, then decode the rest one by one
    let pf: usize = std::env::var("INK_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut agree = 0;
    let mut worst = 0f32;
    let kv_disk = engine::KV_DISK.load(std::sync::atomic::Ordering::Relaxed);
    let mut bits_hash = 0xcbf29ce484222325u64;       // over the raw bits of every logit of every checked step
    for pos in 0..toks.len() {
        if pf > 0 && pos + 1 < pf { continue; }
        let cb = eng.gpu.cmd();
        if pf > 0 && pos + 1 == pf {
            let mut p0 = 0;
            while p0 < pf {
                let t = (pf - p0).min(eng.chunk);
                let cbp = eng.gpu.cmd();
                eng.encode_prefill(&cbp, p0, t, p0 + t == pf, false);
                cbp.commit();
                cbp.wait_ok();
                p0 += t;
            }
        } else if kv_disk {
            eng.gen_reserve(pos);
            let cbs = eng.step(pos, true, false);
            eng.wait_step(&cbs);
        } else { eng.encode_step(&cb, pos, true, false); }
        cb.commit();
        cb.wait_ok();
        // dev: INK_KVQ=kbits,vbits rounds the cache as it is written, to measure what a coarser cache would cost
        if let Ok(v) = std::env::var("INK_KVQ") {
            let (kb, vb) = v.split_once(',').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap();
            if pf > 0 && pos + 1 == pf { eng.kv_quant_sim(0, pf, kb, vb); } else { eng.kv_quant_sim(pos, pos + 1, kb, vb); }
        }
        let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
        for x in eng.logits() { bits_hash = (bits_hash ^ x.to_bits() as u64).wrapping_mul(0x100000001b3); }
        if pos < first_ref { continue; }
        let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        let (a1, a2) = (am(&lg), am(r));
        let maxdiff = lg.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // KL(ref || ours)
        let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
        let (l1, l2) = (lse(&lg), lse(r));
        let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
        if a1 == a2 { agree += 1; }
        worst = worst.max(kl);
        println!("pos {pos:3} tok {:6} argmax ours {a1:6} ref {a2:6} {} maxdiff {maxdiff:.4} KL {kl:.6}", toks[pos], if a1 == a2 { "OK " } else { "XX " });
    }
    println!("argmax agreement {agree}/{} worst KL {worst:.6}", toks.len() - first_ref.max(pf.saturating_sub(1)));
    eprintln!("logit bits hash {bits_hash:016x}");
    if eng.tier_on() {
        let (n, (rb, rt)) = (toks.len(), eng.tier_io());
        eprintln!("disk tier: {:.1} MiB in memory, {:.1} MiB on disk only (all in memory: {:.1} MiB); read {:.0} MiB in {:.0} ms",
                  eng.mem().0 as f64 / 1048576.0, eng.kv_disk_bytes(n) as f64 / 1048576.0, eng.kv_exact_bytes(n) as f64 / 1048576.0, rb as f64 / 1048576.0, rt.as_secs_f64() * 1e3);
    }
}

/// binv's default split points (INK_SPLITS overrides)
const DEFAULT_SPLITS: &str = "0,1,5,16,23,100,1001";

/// The split points binv can run on a prompt of `len` tokens: `spec` is a comma-separated list. A split at k prefills
/// `toks[..k]` and then `toks[k..]`, so k must be below `len` (the second prefill needs at least one token); the others are
/// skipped, each with a note. Garbage in the list, or nothing left to run, is an error.
fn plan_splits(spec: &str, len: usize) -> Result<(Vec<usize>, Vec<String>), String> {
    let mut run = Vec::new();
    let mut notes = Vec::new();
    for v in spec.split(',') {
        let k: usize = v.trim().parse().map_err(|_| format!("INK_SPLITS={spec:?}: {v:?} is not a token count (a comma-separated list such as 0,1,5,16)"))?;
        if k < len { run.push(k); } else { notes.push(format!("split {k} skipped: the prompt has only {len} tokens, so nothing would follow the split")); }
    }
    if run.is_empty() { return Err(format!("INK_SPLITS={spec:?} leaves no split to run on a {len}-token prompt")); }
    Ok((run, notes))
}

/// dev: batch invariance. Prefill the same tokens split at different points and hash the final logits: the hashes must be
/// equal, since a split moves every later token to a different batch, tile slot and set of neighbours.
fn binv(o: &Opts) {
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap_or_else(|e| {
        eprintln!("[phlegethon] error: binv --ref P reads P.tokens (a prefix, as check does; got {:?}): {e}", o.reference); std::process::exit(2)
    }).lines().map(|l| l.trim().parse().unwrap()).collect();
    let spec = std::env::var("INK_SPLITS").unwrap_or(DEFAULT_SPLITS.into());
    let (splits, notes) = plan_splits(&spec, toks.len()).unwrap_or_else(|e| { eprintln!("[phlegethon] error: {e}"); std::process::exit(2) });
    for n in &notes { eprintln!("[phlegethon] note: {n}"); }
    // both prefill paths: the fp16 tensor path when this GPU has it, then the fallback (INK_NO_HGEMM's path) in a fresh
    // engine, so neither loses batch-invariance coverage on a machine that runs the other by default. One engine at a time.
    let kv8 = engine::KV8.load(std::sync::atomic::Ordering::Relaxed);
    let mut ok = true;
    let eng = Engine::load_opts(&o.model, o.ctx, kv8, true);
    let tensor = eng.hgemm();
    ok &= binv_arm(&eng, &toks, &splits, if tensor { "fp16 tensor prefill" } else { "fallback prefill" });
    drop(eng);
    if tensor {
        let eng = Engine::load_opts(&o.model, o.ctx, kv8, false);
        ok &= binv_arm(&eng, &toks, &splits, "fallback prefill (INK_NO_HGEMM)");
    }
    println!("{}", if ok { "batch invariant: every split gives identical logits on every prefill path" } else { "NOT batch invariant" });
    if !ok { std::process::exit(1); }
}

/// One prefill path's binv: the logits after prefilling `toks` split at each `k` must be bit-identical.
fn binv_arm(eng: &Engine, toks: &[u32], splits: &[usize], path: &str) -> bool {
    println!("{path}:");
    let tk = Tokenizer::load(&eng.g);
    let mut first = None;
    let mut base: Vec<f32> = Vec::new();
    let mut ok = true;
    for &k in splits {
        let mut sess = Session::new(eng, &tk);
        if k > 0 { sess.prefill(&toks[..k]); }
        sess.prefill(&toks[k..]);
        let mut h = 0xcbf29ce484222325u64;
        for x in eng.logits() { h = (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3); }
        let same = *first.get_or_insert(h) == h;
        if base.is_empty() { base = eng.logits().to_vec(); }
        let maxdiff = eng.logits().iter().zip(&base).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        ok &= same;
        // KL(first || this) over the soft-capped logits, as sampling sees them
        let cap = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| softcap(x, eng.softcap)).collect() };
        let (pa, pb) = (cap(&base), cap(eng.logits()));
        let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
        let (l1, l2) = (lse(&pa), lse(&pb));
        let kl: f32 = pa.iter().zip(&pb).map(|(x, y)| { let p = (x - l1).exp(); p * ((x - l1) - (y - l2)) }).sum();
        println!("split at {k:5}: logit bits hash {h:016x} {} (max logit diff {maxdiff:.6}, KL {kl:.6}, argmax {})", if same { "same" } else { "DIFFERENT" }, am(eng.logits()));
    }
    ok
}

fn stats(name: &str, v: &[f32]) {
    let n = v.len();
    let s: f64 = v.iter().map(|&x| x as f64).sum();
    println!("{name:>12} [{:9.4} {:9.4} {:9.4} ... {:9.4} {:9.4} {:9.4}] sum = {s:.6}", v[0], v[1], v[2], v[n - 3], v[n - 2], v[n - 1]);
}

fn debug(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let toks = tk.encode(&o.prompt, true);
    eng.reset();
    eng.set_tokens(0, &toks);
    for pos in 0..toks.len() {
        eng.stop.set(if pos + 1 == toks.len() { o.stop } else { usize::MAX });
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, o.stop == usize::MAX, false);
        cb.commit();
        cb.wait_ok();
    }
    let ar = eng.ar;
    stats("x0", &eng.arena(0, engine::E));
    stats("inp0", &eng.arena(ar.inp[0], engine::E));
    stats("q", &eng.arena(ar.q, 3072));
    stats("k", &eng.arena(ar.k, 1024));
    stats("v", &eng.arena(ar.v, 1024));
    stats("rel", &eng.arena(ar.rel, 384));
    stats("sink", &eng.arena(ar.sink, 24));
    stats("attn_g", &eng.arena(ar.attn_g, 3072));
    stats("ffn_inp", &eng.arena(engine::Arena::vec(eng.last_mid.get()), engine::E));
    stats("fin", &eng.arena(ar.fin, engine::E));
    stats("rlog", &eng.arena(ar.rlog, 128));
    stats("sel", &eng.arena(ar.sel, 16));
    stats("act", &eng.arena(ar.act, 8 * 1152));
    stats("l_out", &eng.arena(engine::Arena::vec(eng.last_out.get()), engine::E));
}

fn prof(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    let vary = std::env::var("INK_VARY").is_ok();
    let toks: Vec<u32> = (0..o.ctx.min(4096)).map(|i| if vary { ((i as u64 * 2654435761u64) % 150000) as u32 + 1000 } else { 1000 }).collect();
    eng.set_tokens(0, &toks);
    let pos = o.n.min(o.ctx - 64);   // profile at this context position
    let time = |skip: u32, reps: usize| -> f64 {
        eng.skip.set(skip);
        let mut ts = Vec::new();
        let cbs: Vec<_> = (0..reps).map(|r| { let cb = eng.gpu.cmd(); eng.encode_step(&cb, if vary { pos + r } else { pos }, true, false); cb.commit(); cb }).collect();
        for cb in &cbs { cb.wait_ok(); ts.push(cb.GPUEndTime() - cb.GPUStartTime()); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts[reps / 2] * 1e3
    };
    time(0, 5);
    let base = time(0, 15);
    println!("full step at pos {pos}: {base:.3} ms GPU ({:.1} tok/s)", 1e3 / base);
    let mut tot = 0.0;
    for (c, name) in engine::CLS_NAMES.iter().enumerate() {
        let t = time(1 << c, 9);
        tot += base - t;
        println!("  {name:>11}: {:7.3} ms ({:5.1}%)", base - t, (base - t) / base * 100.0);
    }
    let rest = time(u32::MAX, 9);
    println!("  everything skipped: {rest:.3} ms | sum of classes {tot:.3} ms");
}

fn prof_pf(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    eng.set_tokens(0, &(0..8192).map(|i| 1000 + (i * 7) % 5000).collect::<Vec<u32>>());
    if o.prompt.len() > 500 {
        let tk = Tokenizer::load(&eng.g);
        let pt = tk.encode(&first_turn(o, &o.prompt), true);
        println!("using prompt ({} tokens)", pt.len());
        eng.set_tokens(0, &pt);
    }
    eng.tail.set(false);      // profile full layers (the MoE classes re-use the routing of the last layer)
    let t = eng.chunk;
    let p0 = o.n.min(o.ctx - t);
    // fill the cache up to p0 so attention sees a realistic context
    let mut q = 0;
    while q < p0 { let n = (p0 - q).min(t); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, q, n, false, false); cb.commit(); cb.wait_ok(); q += n; }
    let once = |skip: u32| -> f64 {
        eng.skip.set(skip);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, p0, t, true, true);
        cb.commit(); cb.wait_ok();
        (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3
    };
    once(0); once(0);
    let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    let base = med((0..5).map(|_| once(0)).collect());
    println!("prefill chunk of {t} tokens at p0={p0}: {base:.1} ms ({:.0} tok/s)", t as f64 / base * 1e3);
    { let tl = eng.moe_tiles(); let s: u32 = tl.iter().flatten().sum();
      println!("  last-layer MoE tiles: {} of 8 simdgroups, {} of 4; assignments {s}, 16-token slots used {}", tl[0].len(), tl[1].len(),
               tl.iter().flatten().map(|&c| c.div_ceil(16)).sum::<u32>() * 16); }
    // isolation: run only one class (buffers keep realistic contents, incl. MoE routing, from the full pass)
    let mut tot = 0.0;
    for (c, name) in engine::CLS_NAMES.iter().enumerate() {
        once(0);
        let d = med((0..3).map(|_| once(!(1u32 << c) & !(1 << 21))).collect());
        let empty = med((0..3).map(|_| once(u32::MAX)).collect());
        let d = d - empty;
        tot += d;
        if d > 0.3 { println!("  {name:>11}: {d:8.2} ms ({:5.1}%)", d / base * 100.0); }
    }
    println!("  sum of isolated classes: {tot:.1} ms");
}

/// dev: greedy-generate and log tokens + per-layer expert routing of every step (for speculation analysis)
fn routes(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    let tk = Tokenizer::load(&eng.g);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let prompt = tk.encode(&text, true);
    let mut sess = Session::new(&eng, &tk);
    let mut tok = sess.prefill(&prompt);
    let mut out = String::new();
    for t in &prompt { out += &format!("P {t}\n"); }
    for _ in 0..o.n {
        let pos = sess.n_past;
        eng.set_tokens(pos, &[tok]);
        let cb = eng.gpu.cmd();
        eng.encode_step(&cb, pos, true, true);
        cb.commit(); cb.wait_ok();
        sess.n_past += 1;
        let r = eng.routes();
        out += &format!("G {tok} {}\n", r.iter().map(|x| x.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(";"));
        tok = eng.token_at(pos + 1);
        if tok == tk.eos { break; }
    }
    std::fs::write(&o.reference, out).unwrap();
}

/// dev: cost of a batched pass of T tokens vs one decode step
fn vcost(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
    eng.reset();
    eng.set_tokens(0, &(0..4096).map(|i| 1000 + (i * 7) % 5000).collect::<Vec<u32>>());
    let pos = 300usize;
    let time = |f: &dyn Fn(&metal::CmdBuf)| -> f64 {
        let mut ts = Vec::new();
        for _ in 0..12 { let cb = eng.gpu.cmd(); f(&cb); cb.commit(); cb.wait_ok(); ts.push(cb.GPUEndTime() - cb.GPUStartTime()); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap()); ts[6] * 1e3
    };
    let step = time(&|cb| eng.encode_step(cb, pos, true, true));
    println!("decode step: {step:.2} ms");
    for t in [1usize, 2, 4, 8, 16] {
        let pf = time(&|cb| eng.encode_prefill(cb, pos, t, true, true));
        println!("batched pass T={t:2}: {pf:6.2} ms = {:4.2} steps", pf / step);
    }
}

fn main() {
    let (cmd, o) = parse();
    if let Err(e) = metal::WorkingSetPolicy::from_env() { eprintln!("[phlegethon] error: {e}"); std::process::exit(2); }
    match cmd.as_str() {
        "check" => check(&o),
        "binv" => binv(&o),
        "debug" => debug(&o),
        "prof" => prof(&o),
        "routes" => routes(&o),
        "vcost" => vcost(&o),
        "prof_pf" => prof_pf(&o),
        "kmoe" => {
            let eng = Engine::load(&o.model, 4096);

            println!("k_moe_gu   (prod): {:6.1} GB/s", eng.kbench_moe("k_moe_gu", (engine::FF / 4, 8), 128));
            println!("k_moe_down (prod): {:6.1} GB/s", eng.kbench_moe("k_moe_down", (engine::E / 4, 1), 64));
        }
        "kgemm" => {
            let eng = Engine::load(&o.model, 4096);
            let t: usize = std::env::var("INK_T").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
            for (n, bm, bn) in [("kgs_64_128_8", 64, 128), ("kgs_64_64_4", 64, 64), ("kgs_64_32_4", 64, 32), ("kgs_64_96_6", 64, 96), ("kgs_64_112_7", 64, 112), ("kgs_64_192_12", 64, 192), ("kgs_64_256_16", 64, 256), ("kgb_64_128_8", 64, 128), ("kgb_64_64_4", 64, 64), ("kg_iso0_3", 64, 64), ("kg_iso2_3", 64, 64)] {
                println!("{n:>16}: {:5.1} TFLOPs", eng.kbench_gemm(n, bm, bn, t));
            }
        }
        "kmoepf" => {
            // MoE GEMM kernels alone, on the real routing of the prompt's last layer
            let eng = Engine::load(&o.model, o.ctx);
            eng.reserve(o.ctx, false); eng.ensure_batch(eng.chunk);      // dev tool: everything pre-allocated
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let t = pt.len().min(eng.chunk);
            eng.reset();
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, t, false, false); cb.commit(); cb.wait_ok();
            let tl = eng.moe_tiles();
            let (gu, dn) = eng.kbench_moe_pf(t);
            println!("T={t}: tiles {} x8sg {} x4sg | gate/up {gu:.1} TFLOPs, down {dn:.1} TFLOPs (real flops)", tl[0].len(), tl[1].len());
        }
        "ksg" => {
            // per-simdgroup tile ops: cost of a tile vs threadgroup size and number of simdgroups that have tokens
            let eng = Engine::load(&o.model, 4096);
            for (name, nsg, nact) in [("kgsg_8", 8, 8), ("kgsgf0_8", 8, 8), ("kgsgf0_8", 8, 6), ("kgsgf0_8", 8, 4), ("kgsgf0_8", 8, 2), ("kgsg_4", 4, 4),
                                      ("kgsgf0_4", 4, 4), ("kgsgf0_4", 4, 2), ("kgsgf0_4", 4, 1), ("kgsg_16", 16, 16), ("kgsgf0_16", 16, 16)] {
                let tf = eng.kbench_sgn(name, nsg, nact, 3840);
                println!("{name:>10} {nsg:2} simdgroups, {nact:2} with tokens: {tf:5.1} TFLOPs -> tile cost {:.2}", (16 * nact) as f64 / tf);
            }
        }
        "qclip" => {
            // dev: are any key dimensions unused by all three query heads of their group?
            let eng = Engine::load(&o.model, 64);
            let pb = unsafe { std::slice::from_raw_parts(eng.pb.contents().as_ptr() as *const f32, eng.pb.length() / 4) };
            for (i, l) in eng.layers.iter().enumerate() {
                let w = &pb[l.q_clip as usize / 4..l.q_clip as usize / 4 + 24 * 128];
                let mut eff: Vec<f32> = (0..8 * 128).map(|c| { let (g, d) = (c / 128, c % 128); (0..3).map(|h| w[(g * 3 + h) * 128 + d].abs()).fold(0f32, f32::max) }).collect();
                eff.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let zeros = eff.iter().filter(|&&x| x == 0.0).count();
                println!("layer {i:2} swa {}: max|qclip| over the 3 heads, per key dim: min {:.4} p5 {:.4} p25 {:.4} median {:.4} max {:.4}  exact zeros {zeros}",
                    l.swa as u8, eff[0], eff[51], eff[256], eff[512], eff[1023]);
            }
        }
        "lazytest" => {
            // dev: does a no-copy Metal buffer over anonymous memory commit pages only when they are touched, and what does
            // the GPU's first touch of a page cost?
            let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k_w(device uint * B [[buffer(0)]], constant uint2 & a [[buffer(1)]], uint gid [[thread_position_in_grid]]) { B[a.x + gid * a.y] += gid + 1; }\n";
            let gpu = metal::Gpu::new(src, &["k_w"]);
            let foot = || unsafe { let mut ri: libc::rusage_info_v4 = std::mem::zeroed(); libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, &mut ri as *mut _ as *mut libc::rusage_info_t); ri.ri_phys_footprint as f64 / 1048576.0 };
            let len = 1usize << 30;
            let f0 = foot();
            let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0) } as *mut u8;
            let buf = gpu.buffer_nocopy(ptr, len);
            println!("footprint: start {f0:.1} MiB, after wrapping 1 GiB of untouched memory {:.1} MiB", foot());
            let run = |first: u32, stride: u32, n: usize| {
                let cb = gpu.cmd(); let e = metal::Enc::new(&cb);
                e.pso(&gpu.pso("k_w")); e.buf(&buf, 0, 0); e.bytes(&[first, stride], 1);
                e.dispatch((n.div_ceil(64), 1, 1), 64); e.end();
                let t = std::time::Instant::now(); cb.commit(); cb.wait_ok(); t.elapsed().as_secs_f64() * 1e3
            };
            let mib = |m: usize| (m << 18) as u32;      // MiB -> uint index
            let rd = |m: usize| unsafe { *(ptr.add(m << 20) as *const u32) };
            let mut last = foot();
            // pages of the mapping that physically exist (the footprint ledger does not see pages only the GPU has touched)
            let resident = || { let mut v = vec![0i8; len / 16384]; unsafe { libc::mincore(ptr as *mut libc::c_void, len, v.as_mut_ptr()); } v.iter().filter(|&&x| x & 1 != 0).count() as f64 * 16384.0 / 1048576.0 };
            let mut lastr = resident();
            let mut step = |what: &str, ms: f64| { let (f, r) = (foot(), resident()); println!("{what}: {ms:.2} ms, footprint {:+.2} MiB (now {f:.1}), resident in the mapping {:+.2} MiB (now {r:.1})", f - last, r - lastr); last = f; lastr = r; };
            step("GPU writes one word at 0", run(0, 1, 1));
            step("GPU writes one word at 0 again", run(0, 1, 1));
            step("GPU writes one word at 1 MiB", run(mib(1), 1, 1));
            step("GPU writes one word at 100 MiB", run(mib(100), 1, 1));
            step("GPU writes one word at 101 MiB", run(mib(101), 1, 1));
            step("GPU writes one word at 132 MiB", run(mib(132), 1, 1));
            step("GPU writes one word at 164 MiB", run(mib(164), 1, 1));
            step("GPU writes 4 MiB dense at 200 MiB", run(mib(200), 1, 1 << 20));
            step("GPU writes 4 MiB dense at 200 MiB again", run(mib(200), 1, 1 << 20));
            step("GPU writes 32 MiB dense at 300 MiB", run(mib(300), 1, 8 << 20));
            step("GPU writes 32 MiB dense at 300 MiB again", run(mib(300), 1, 8 << 20));
            for i in 0..2048usize { unsafe { *ptr.add((400 << 20) + i * 16384) = 1; } }
            step("CPU touches 32 MiB at 400 MiB", 0.0);
            step("GPU writes 32 MiB dense at 400 MiB (CPU-touched)", run(mib(400), 1, 8 << 20));
            step("GPU writes 32 MiB dense at 400 MiB again", run(mib(400), 1, 8 << 20));
            println!("readback: {} {} {} {} (expect 2 1 1 2)", rd(0), rd(1), rd(100), rd(200));
            // one fresh page per dispatch
            let mut tf = 0.0; let mut tw = 0.0;
            for i in 0..200u32 { tf += run(mib(600) + i * 4096, 1, 64); }
            for i in 0..200u32 { tw += run(mib(600) + i * 4096, 1, 64); }
            step("200 dispatches, one fresh page each", tf);
            println!("per dispatch: fresh page {:.1} us, touched page {:.1} us", tf * 5.0, tw * 5.0);
        }
        "kvprune" => {
            // dev: what does evicting far keys of the full-attention layers cost? Prefill the prompt, decode -n tokens with the
            // whole cache (the reference), then decode the same tokens again with only a share of the far keys kept.
            let eng = Engine::load(&o.model, o.ctx);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let (n, d) = (pt.len(), if o.n_set { o.n } else { 48 });
            eng.reset(); eng.reserve(n + d + 1, false); eng.ensure_batch(n.min(eng.chunk)); eng.qcap_alloc(n);
            eng.set_tokens(0, &pt);
            let mut p0 = 0;
            while p0 < n { let t = (n - p0).min(eng.chunk); let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, p0, t, p0 + t == n, false); cb.commit(); cb.wait_ok(); p0 += t; }
            let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
            let first = am(eng.logits()) as u32;
            let snap = eng.snapshot();
            let run = |toks: Option<&[u32]>| -> (Vec<u32>, Vec<Vec<f32>>, f64) {
                eng.restore(&snap);
                let (mut tok, mut ts, mut lgs) = (first, Vec::new(), Vec::new());
                let t0 = std::time::Instant::now();
                for i in 0..d {
                    if let Some(tt) = toks { tok = tt[i]; }
                    eng.set_tokens(n + i, &[tok]);
                    let cb = eng.gpu.cmd(); eng.encode_step(&cb, n + i, true, false); cb.commit(); cb.wait_ok();
                    let lg: Vec<f32> = eng.logits().iter().map(|&x| softcap(x, eng.softcap)).collect();
                    ts.push(tok); tok = am(&lg) as u32; lgs.push(lg);
                }
                (ts, lgs, t0.elapsed().as_secs_f64() * 1e3 / d as f64)
            };
            let (toks, refl, ms0) = run(None);
            let (_, again, _) = run(Some(&toks));
            let same = refl.iter().zip(&again).all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            println!("{n} prompt tokens, {d} decode steps, {ms0:.2} ms per step with the whole cache (rerun bit-identical: {same})");
            let full_mib = |keys: usize| (8 * keys * 4096) as f64 / 1048576.0;
            let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };
            let nq: usize = std::env::var("INK_NQ").ok().and_then(|v| v.parse().ok()).unwrap_or(192);
            let keeps = std::env::var("INK_KEEP").unwrap_or("1.0,0.5,0.25,0.125,0.0".into());
            for mode in std::env::var("INK_MODE").unwrap_or("sum".into()).split(',') { for sum in [false, true] { for keep in keeps.split(',').map(|k| k.parse::<f64>().unwrap()) {
                let t0 = std::time::Instant::now();
                let (far, kept) = eng.prune_build(n, keep, sum, nq, mode);
                let tb = t0.elapsed().as_secs_f64();
                let (_, lg, ms) = run(Some(&toks));
                let (mut agree, mut worst, mut mean) = (0, 0f32, 0f32);
                for (a, r) in lg.iter().zip(&refl) {
                    let (l1, l2) = (lse(a), lse(r));
                    let kl: f32 = r.iter().zip(a).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
                    if am(a) == am(r) { agree += 1; }
                    worst = worst.max(kl); mean += kl / d as f32;
                }
                println!("score {mode:3} keep {:5.1}% of {far} far keys{}: full-attention cache {:.0} -> {:.0} MiB | argmax {agree}/{d}  KL mean {mean:.5} worst {worst:.5} | {ms:.2} ms/step (selection {tb:.1} s)",
                         keep * 100.0, if sum { " + summary key" } else { "              " }, full_mib(n + d), full_mib(kept + sum as usize + 1024 + d));
            } } }
            *eng.prune.borrow_mut() = None;
        }
        "kvscreen" => {
            let eng = Engine::load(&o.model, o.ctx);
            eng.tail.set(false);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let n = pt.len().min(eng.chunk);
            eng.reset(); eng.reserve(n + 1, false); eng.ensure_batch(n);
            eng.set_tokens(0, &pt);
            let cb = eng.gpu.cmd(); eng.encode_prefill(&cb, 0, n, false, false); cb.commit(); cb.wait_ok();
            println!("last layer, {n} keys, last 48 queries x 24 heads: share of keys within a margin of the best score");
            for (m, mean, worst) in eng.kv_screen(n, 48, &[8.0, 12.0, 17.0, 25.0]) {
                println!("  within {m:4.0} logits (weight > e^-{m:.0}): mean {:6.2}% of keys, worst head {:6.2}%", mean * 100.0, worst * 100.0);
            }
        }
        "kvdump" => {
            // dev: prefill the prompt and write the K/V payload to <ref>.swa / <ref>.full (to study its redundancy)
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let pt = tk.encode(&first_turn(&o, &o.prompt), true);
            let mut sess = Session::new(&eng, &tk);
            sess.prefill(&pt);
            let (swa, full) = eng.kv_dump(pt.len());
            std::fs::write(format!("{}.swa", o.reference), &swa).unwrap();
            std::fs::write(format!("{}.full", o.reference), &full).unwrap();
            println!("{} tokens: sliding-window payload {:.1} MiB, full-attention payload {:.1} MiB", pt.len(), swa.len() as f64 / 1048576.0, full.len() as f64 / 1048576.0);
        }
        "kpeak" => {
            let eng = Engine::load(&o.model, 4096);
            for (n, nsg) in [("kgpeak_8_0", 8), ("kgpeak_8_576", 8), ("kgpeak_8_128", 8), ("kgpeak_8_32", 8), ("kgpeak_4_0", 4), ("kgpeak_1_0", 1)] {
                println!("{n:>13}: {:5.1} TFLOPs", eng.kbench_peak(n, nsg, 1024));
            }
        }
        "kmode" => {
            let eng = Engine::load(&o.model, 4096);
            for n in ["kgmode_0_0", "kgmode_1_0", "kgmode_0_1", "kgmode_1_1"] {
                let (tf, rel, mx) = eng.kbench_mode(n, 1024);
                println!("{n}: {tf:5.1} TFLOPs   relative RMS error {rel:.2e}   max error / output RMS {mx:.2e}");
            }
        }
        "kbatch" => { let eng = Engine::load(&o.model, 4096); eng.kbench_batch_probe(); }
        "bw" => { let eng = Engine::load(&o.model, 4096); eng.bw_weights(); }
        "kbench" => {
            let eng = Engine::load(&o.model, 4096);
            if std::env::var("INK_KB_Q4").is_ok() { for (n, nr, nsg) in [("kb_dev_2_2", 2, 2), ("kb_dev_2_4", 2, 4), ("kb_dev_4_2", 4, 2),
                                 ("kb_dev_4_4", 4, 4), ("kb_dev_8_2", 8, 2), ("kb_dev_1_4", 1, 4), ("kb_blk_2_4", 2, 4), ("kb_blk_4_4", 4, 4),
                                 ("kb_blk_8_2", 8, 2), ("kb_blk_4_8", 4, 8)] {
                println!("{n:>14}: {:6.1} GB/s", eng.kbench(n, nr, nsg));
            } }
            for (n, nr, nsg) in [("k_moe_down", 2, 2), ("kd_dev_1_2", 1, 2), ("kd_dev_1_4", 1, 4), ("kd_dev_1_8", 1, 8), ("kd_dev_2_2", 2, 2),
                                 ("kd_dev_2_4", 2, 4), ("kd_dev_2_8", 2, 8), ("kd_dev_4_4", 4, 4), ("kd_tg_2_8", 2, 8)] {
                println!("{n:>14}: all {:6.1} GB/s | Q8_0 {:6.1} | Q5_0 {:6.1}", eng.kbench_down(n, nr * nsg, 32 * nsg, 0),
                         eng.kbench_down(n, nr * nsg, 32 * nsg, 8), eng.kbench_down(n, nr * nsg, 32 * nsg, 6));
            }
        }
        "run" => run(&o),
        "chat" => chat(&o),
        "multistream" => run_multistream(&o),
        "serve" => run_serve(&o),
        "serve-openai" => run_serve_openai(&o),
        "persona-serve" => persona::run_persona_serve(&o.model, &o.eris, &o.ziz, &o.webui, &o.contexts, o.port, o.ctx),
        "persona-check" => persona::run_persona_check(&o.model, &o.eris, &o.ziz, o.ctx),
        "bench" => bench(&o),
        "batch" => run_batch(&o),
        "bench-batch" => bench_batch(&o),
        "check-batch" => check_batch(&o),
        "prof-batch" => prof_batch(&o),
        "bench-offload" => {
            let eng = Engine::load(&o.model, o.ctx);
            offload::run_bench_offload(&eng, &o.policy, o.max_mem);
        }
        "kv-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let d = if o.n_set { o.n } else { 24 };
            kv_probe::run_kv_probe(&eng, &tk, &o.prompt, d, &o.subtest);
        }
        "bench-moe-opt" => {
            let eng = Engine::load(&o.model, o.ctx);
            let batches: Vec<usize> = o.batch.split(',').map(|s| s.trim().parse().expect("batch")).collect();
            kv256k::run_bench_moe_opt(&eng, &batches, o.max_mem);
        }
        "bench-256k" => {
            let ctx = o.ctx.max(262144);
            let eng = Engine::load(&o.model, ctx);
            let tk = Tokenizer::load(&eng.g);
            let n_inst: usize = o.batch.split(',').next().unwrap().parse().unwrap_or(64);
            kv256k::run_bench_256k(&eng, &tk, n_inst, ctx, o.topk_pages, o.kv_bits, o.max_mem);
        }
        "needle-10m" => {
            let eng = Engine::load(&o.model, 8192);
            let tk = Tokenizer::load(&eng.g);
            let eff: f32 = effort_str(&o.effort).parse().unwrap_or(0.0);
            kv256k::run_needle_1m_10m(&eng, &tk, o.topk_pages, eff, &o.subtest);
        }
        "kv-share-probe" => {
            let eng = Engine::load(&o.model, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            let steps = if o.n_set { o.n } else { 32 };
            kv_share::run_kv_share_probe(&eng, &tk, steps);
        }
        _ => println!("{USAGE}"),
    }
}

fn run_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let b: usize = o.batch.split(',').next().unwrap().parse().expect("batch size");
    let n = if o.n_set { o.n } else { 256 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let sample = if o.temp <= 0.0 { None } else { Some(sample_cfg(o)) };
    let need_slice = sample.is_some();
    let (results, stats) = if !o.prompts_file.is_empty() {
        let lines: Vec<String> = std::fs::read_to_string(&o.prompts_file).expect("read prompts file")
            .lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        let prompts: Vec<Vec<u32>> = lines.iter().map(|p| {
            let text = if o.raw { p.clone() } else { first_turn(o, p) };
            tk.encode(&text, true)
        }).collect();
        let max_p = prompts.iter().map(|p| p.len()).max().unwrap_or(64);
        let init_full = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK);
        let init_swa = b.min(prompts.len()) * (max_p + n).div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b.min(prompts.len()), o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
        be.generate_independent(&prompts, n, sample, tk.eos, true)
    } else {
        let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
        let toks = tk.encode(&text, true);
        let init_full = b * n.div_ceil(batch::KV_BLK);
        let init_swa = b * n.div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS);
        let mut be = BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem)
            .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
        be.generate_shared(&toks, b, n, sample, tk.eos, true)
    };
    if !o.quiet {
        let mut out = std::io::stdout();
        for (i, seq) in results.iter().enumerate() {
            println!("=== [{i}] ({} tokens) ===", seq.len());
            let mut r = Renderer::new(!o.hide_thinking, o.raw);
            for &t in seq { if t == tk.eos { break; } r.push(&tk, t, &mut out); }
            r.end(&mut out);
            println!();
        }
    }
    eprintln!(
        "[phlegethon batch] {} seqs (peak B={}) | prefill {} tok @ {:.1} tok/s ({:.1} ms) | decode {} tok in {} steps @ {:.1} tok/s ({:.2} tok/s/seq, {:.2} ms/step) | mem KV {:.0} MiB + CS {:.0} MiB + Act {:.0} MiB (cap {:.1} GiB)",
        results.len(), stats.peak_batch,
        stats.prompt_tokens, stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9), stats.prompt_time.as_secs_f64() * 1e3,
        stats.gen_tokens, stats.decode_steps,
        stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9),
        (stats.gen_tokens as f64 / stats.gen_time.as_secs_f64().max(1e-9)) / stats.peak_batch.max(1) as f64,
        stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64,
        stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0,
        max_mem as f64 / (1u64 << 30) as f64,
    );
}

fn bench_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 64 };
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let text = if o.raw { o.prompt.clone() } else { first_turn(o, &o.prompt) };
    let base_toks = tk.encode(&text, true);
    let sizes: Vec<usize> = o.batch.split(',').map(|s| s.trim().parse().expect("batch size")).collect();
    let sample = if o.temp <= 0.0 || !std::env::args().any(|a| a == "--temp") { None } else { Some(sample_cfg(o)) };
    let need_slice = sample.is_some();
    let shared_mode = !o.independent;
    println!("bench-batch: prompt {} tok, gen {} tok/stream, mode={}, kv={}, sampling={}, mem_cap={:.2} GiB",
             base_toks.len(), n,
             if shared_mode { "shared-prefix" } else { "independent" },
             if eng.kv8 { "kv8" } else { "fp16" },
             if sample.is_some() { format!("temp={}", o.temp) } else { "greedy".into() },
             max_mem as f64 / (1u64 << 30) as f64);
    for &b in &sizes {
        let p_len = base_toks.len();
        let (init_swa, init_full) = if shared_mode {
            let pf = n.div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        } else {
            let pf = (p_len + n).div_ceil(batch::KV_BLK);
            (b * pf.min(batch::SWA_RING_BLKS), b * pf)
        };
        let mut be = match BatchEngine::try_new(&eng, b, o.ctx, init_swa, init_full, need_slice, max_mem) {
            Ok(be) => be,
            Err(err) => { println!("  B={b:4} | SKIPPED ({err})"); continue; }
        };
        let (_, stats) = if shared_mode {
            be.generate_shared(&base_toks, b, n, sample, tk.eos, false)
        } else {
            // Create B slightly distinct prompts of the same length so routing diverges realistically
            let prompts: Vec<Vec<u32>> = (0..b).map(|i| {
                let mut v = base_toks.clone();
                let vl = v.len();
                if vl > 4 { v[vl - 2] = 1000 + ((i * 7919) % 50000) as u32; }
                v
            }).collect();
            be.generate_independent(&prompts, n, sample, tk.eos, false)
        };
        let agg = stats.gen_tokens as f64 / stats.gen_time.as_secs_f64();
        let per = agg / b as f64;
        let ms_step = stats.gen_time.as_secs_f64() * 1e3 / stats.decode_steps.max(1) as f64;
        let pf_tps = stats.prompt_tokens as f64 / stats.prompt_time.as_secs_f64().max(1e-9);
        println!("  B={b:4} | prefill {:6} tok @ {:7.1} tok/s ({:6.1} ms) | decode {:6} tok: {:7.1} ms ({:6.2} ms/step) -> {:7.1} tok/s ({:5.2}/seq) | KV {:5.0} + CS {:4.0} + Act {:3.0} MiB",
                 stats.prompt_tokens, pf_tps, stats.prompt_time.as_secs_f64() * 1e3,
                 stats.gen_tokens, stats.gen_time.as_secs_f64() * 1e3, ms_step, agg, per,
                 stats.kv_bytes as f64 / 1048576.0, stats.cs_bytes as f64 / 1048576.0, stats.act_bytes as f64 / 1048576.0);
        drop(be);
    }
}

fn check_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference)).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).unwrap();
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let first_ref = toks.len() - reflog.len() / nv;
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let lse = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln() };

    let b_test: usize = o.batch.split(',').next().unwrap().parse().unwrap_or(8).max(4);
    if toks.len() <= 200 {
        println!("=== check-batch Test 1: Independent paged decode (B={b_test}, checking stream 0 & stream {}) ===", b_test - 1);
        let init_p = b_test * toks.len().div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, init_p.min(b_test * batch::SWA_RING_BLKS + 16), init_p, true, max_mem).unwrap();
        let mut seqs = be.make_seq_slots(b_test, false);
        let (mut agree0, mut agree_last, mut worst_kl, mut worst_pos) = (0usize, 0usize, 0f32, 0usize);
        for pos in 0..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 || b == b_test - 1 { toks[pos] } else { 1000 + ((b * 997 + pos * 31) % 30000) as u32 };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref { continue; }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let l2 = lse(r);
            for &(si, tag) in &[(0usize, 0usize), (b_test - 1, 1usize)] {
                let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
                let (a1, a2) = (am(&lg), am(r));
                let l1 = lse(&lg);
                let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
                if tag == 0 && a1 == a2 { agree0 += 1; }
                if tag == 1 && a1 == a2 { agree_last += 1; }
                if kl > worst_kl { worst_kl = kl; worst_pos = pos; }
            }
        }
        let nchk = toks.len() - first_ref;
        println!("  stream 0 argmax {agree0}/{nchk}, stream {} argmax {agree_last}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})", b_test - 1);
    } else {
        println!("=== check-batch Test 1: skipped step-by-step ({} toks > 200); covered by Tests 2 & 3 ===", toks.len());
    }

    let p_len_t2 = if first_ref > 0 { first_ref } else { toks.len() / 2 };
    println!("=== check-batch Test 2: Shared-prefix cascade attention (prefix={p_len_t2}, B={b_test}) ===");
    {
        let rem = toks.len() - p_len_t2;
        let init_p = b_test * rem.div_ceil(batch::KV_BLK) + 16;
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, init_p.min(b_test * batch::SWA_RING_BLKS + 16), init_p, true, max_mem).unwrap();
        be.set_prefix(&toks[..p_len_t2]);
        let mut seqs = be.make_seq_slots(b_test, true);
        let (mut agree, mut worst_kl, mut worst_pos, mut nchk) = (0usize, 0f32, 0usize, 0usize);
        for pos in p_len_t2..toks.len() {
            for (b, s) in seqs.iter_mut().enumerate() {
                s.next_tok = if b == 0 { toks[pos] } else { 2000 + ((b * 733 + pos * 17) % 30000) as u32 };
            }
            let lgs = be.step_logits(&mut seqs);
            if pos < first_ref { continue; }
            let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
            let lg: Vec<f32> = lgs[0].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let (l1, l2) = (lse(&lg), lse(r));
            let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
            if a1 == a2 { agree += 1; }
            if kl > worst_kl { worst_kl = kl; worst_pos = pos; }
            nchk += 1;
        }
        println!("  shared-prefix cascade argmax {agree}/{nchk}, worst KL {worst_kl:.6} (at pos {worst_pos})");
    }

    println!("=== check-batch Test 3: Packed multi-prompt prefill + decode (B={b_test}) ===");
    {
        let p_len = (toks.len() - 1).max(1);
        let pf = toks.len().div_ceil(batch::KV_BLK);
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * pf.min(batch::SWA_RING_BLKS) + 32, b_test * pf + 32, true, max_mem).unwrap();
        let mut alt_prompts: Vec<Vec<u32>> = Vec::with_capacity(b_test);
        for b in 0..b_test {
            if b == 0 || b == b_test - 1 { alt_prompts.push(toks[..p_len].to_vec()); }
            else { alt_prompts.push((0..((p_len / 2).min(256) + b * 3).max(5)).map(|i| 1500 + ((b * 101 + i * 29) % 20000) as u32).collect()); }
        }
        let items: Vec<(usize, &[u32], usize)> = alt_prompts.iter().enumerate().map(|(i, v)| (i, v.as_slice(), 4)).collect();
        let (mut seqs, _, _) = be.prefill_packed(&items, None);
        let r_pre = &reflog[(p_len - 1 - first_ref) * nv..(p_len - first_ref) * nv];
        let ref_tok_pre = am(r_pre) as u32;
        println!("  packed prefill next_tok: stream 0 = {} (ref {}), stream {} = {} (ref {})",
                 seqs[0].next_tok, ref_tok_pre, b_test - 1, seqs[b_test - 1].next_tok, ref_tok_pre);
        seqs[0].next_tok = toks[p_len];
        seqs[b_test - 1].next_tok = toks[p_len];
        let lgs = be.step_logits(&mut seqs);
        let r = &reflog[(p_len - first_ref) * nv..(p_len + 1 - first_ref) * nv];
        let l2 = lse(r);
        for &si in &[0usize, b_test - 1] {
            let lg: Vec<f32> = lgs[si].iter().map(|&x| softcap(x, eng.softcap)).collect();
            let (a1, a2) = (am(&lg), am(r));
            let l1 = lse(&lg);
            let kl: f32 = r.iter().zip(&lg).map(|(b, a)| { let pb = (b - l2).exp(); pb * ((b - l2) - (a - l1)) }).sum();
            println!("  after packed prefill, decode step stream {si}: argmax {a1} ref {a2} {} KL {kl:.6}", if a1 == a2 { "OK" } else { "XX" });
        }
    }

    println!("=== check-batch Test 4: Fused register-argmax & GPU top-k/top-p sampler (B={b_test}) ===");
    {
        let p_len = p_len_t2.min(toks.len() - 1);
        let mut be = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * 2 + 16, b_test * 2 + 16, true, max_mem).unwrap();
        be.set_prefix(&toks[..p_len]);
        // Compare step_tokens(None) vs step_logits argmax on the exact same state
        let mut s_ref = be.make_seq_slots(b_test, true);
        for (b, s) in s_ref.iter_mut().enumerate() { s.next_tok = if b == 0 { toks[p_len] } else { 3000 + (b * 137) as u32 }; }
        let lgs = be.step_logits(&mut s_ref);
        let ref_am: Vec<u32> = lgs.iter().map(|v| am(v) as u32).collect();
        drop(be);

        let mut be2 = BatchEngine::try_new(&eng, b_test, o.ctx, b_test * 2 + 16, b_test * 2 + 16, true, max_mem).unwrap();
        be2.set_prefix(&toks[..p_len]);
        let mut s_am = be2.make_seq_slots(b_test, true);
        for (b, s) in s_am.iter_mut().enumerate() { s.next_tok = if b == 0 { toks[p_len] } else { 3000 + (b * 137) as u32 }; }
        let fused_am = be2.step_tokens(&mut s_am, None);
        let match_am = fused_am.iter().zip(&ref_am).filter(|(a, b)| a == b).count();
        println!("  fused k_lmhead_argmax exact match: {match_am}/{b_test} (stream 0: {} vs {})", fused_am[0], ref_am[0]);

        let sc = SampleCfg::from_flags(1.0, 64, 0.95, 42);
        let sampled = be2.step_tokens(&mut s_am, Some(sc));
        let in_range = sampled.iter().all(|&t| (t as usize) < nv);
        let mut uniq = sampled.clone(); uniq.sort(); uniq.dedup();
        println!("  GPU top-k/top-p sampler: all in [0..{nv}) = {in_range}, unique tokens = {}/{b_test} {:?}", uniq.len(), &sampled[..b_test.min(8)]);
    }
}

fn prof_batch(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    let b: usize = o.batch.split(',').next().unwrap().parse().expect("batch size");
    let ctx_pos = if o.n_set { o.n } else { 256 };
    let shared = o.shared || !o.independent;
    let max_mem = BatchEngine::safe_mem_limit(&eng, o.max_mem);
    let sample = if std::env::args().any(|a| a == "--temp") && o.temp > 0.0 {
        Some(sample_cfg(o))
    } else { None };
    let suf_pos = if shared { 16usize } else { ctx_pos.max(16) };
    let pages_full = b * (suf_pos + 1).div_ceil(batch::KV_BLK) + 16;
    let pages_swa = b * (suf_pos + 1).div_ceil(batch::KV_BLK).min(batch::SWA_RING_BLKS) + 16;
    let mut be = BatchEngine::try_new(&eng, b, o.ctx, pages_swa, pages_full, sample.is_some(), max_mem)
        .unwrap_or_else(|e| { eprintln!("error: {e}"); std::process::exit(1) });
    be.profile_decode(b, ctx_pos, shared, sample);
}

fn run_multistream(o: &Opts) {
    let eng = Engine::load(&o.model, 64);
    let tk = Tokenizer::load(&eng.g);
    let adapter = MsAdapter::load(&eng, &o.adapter).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let sil = adapter.silence_id;
    let eom = adapter.eom_id;
    let nf = adapter.native_framing;
    let pre = adapter.preamble.clone();
    let mut ms = MsEngine::new(&eng, adapter, o.max_kv);
    if nf && !pre.is_empty() {
        ms.warm_preamble(&tk.encode(&pre, true));
    }
    let temp = if o.temp_set { o.temp } else { 0.0 };
    let mut sampler = ms_sampler(o, temp);

    let enc_u = |s: &str| -> Vec<u32> {
        let mut v = if nf {
            tk.encode(&format!("<|message_user|><|content_text|>{s}"), true)
        } else {
            tk.encode(s, true)
        };
        v.push(eom);
        v
    };

    let mut q: [VecDeque<u32>; 3] = [VecDeque::new(), VecDeque::new(), VecDeque::new()];
    for t in enc_u(&o.prompt) { q[CH_USER_IN].push_back(t); }

    let mut int_toks: Option<Vec<u32>> = if !o.interrupt.is_empty() {
        Some(enc_u(&o.interrupt))
    } else {
        None
    };

    let mut peer_scheduled: Option<(u32, Vec<u32>)> = None;
    let mut peer_buf: Vec<u32> = Vec::new();
    let mut out_toks: [Vec<u32>; 4] = Default::default();
    let mut idle_ticks = 0usize;
    let mut total_ms = 0.0f64;
    let mut ran_ticks = 0usize;

    for tick in 0..o.ticks as u32 {
        if tick == o.interrupt_at {
            if let Some(vt) = int_toks.take() {
                for t in vt { q[CH_USER_IN].push_back(t); }
            }
        }
        if let Some((at, _)) = &peer_scheduled {
            if tick >= *at {
                let (_, vt) = peer_scheduled.take().unwrap();
                for t in vt { q[CH_AGENT_IN].push_back(t); }
            }
        }
        let inputs = [q[0].pop_front(), q[1].pop_front(), q[2].pop_front()];
        let res = ms.step_tick(inputs, &mut sampler);
        total_ms += res.elapsed_ms;
        ran_ticks += 1;

        for i in 0..4 {
            if res.emitted[i] != sil {
                out_toks[i].push(res.emitted[i]);
            }
        }
        // Optional auto-peer response for CLI testing
        if !o.peer_kv.is_empty() && res.emitted[2] != sil {
            if res.emitted[2] == eom {
                let req_bytes: Vec<u8> = peer_buf.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
                let req = String::from_utf8_lossy(&req_bytes).to_ascii_lowercase();
                let mut reply = String::new();
                for pair in o.peer_kv.split(',') {
                    if let Some((k, v)) = pair.trim().split_once('=') {
                        if req.contains(&k.trim().to_ascii_lowercase()) {
                            reply = format!("{}={}", k.trim(), v.trim());
                            break;
                        }
                    }
                }
                if reply.is_empty() { reply = o.peer_kv.split(',').next().unwrap_or("ok").trim().to_string(); }
                let mut rt = tk.encode(&reply, true);
                rt.push(eom);
                peer_scheduled = Some((tick + 6, rt));
                peer_buf.clear();
            } else {
                peer_buf.push(res.emitted[2]);
            }
        }

        let any_act = inputs.iter().any(|x| x.is_some()) || res.emitted.iter().any(|&t| t != sil);
        if any_act || q.iter().any(|x| !x.is_empty()) || int_toks.is_some() || peer_scheduled.is_some() {
            idle_ticks = 0;
        } else {
            idle_ticks += 1;
            if idle_ticks >= 8 { break; }
        }
    }

    let names = ["thinking", "user_output", "agent_msg_output", "tool_calls"];
    for i in 0..4 {
        let bytes: Vec<u8> = out_toks[i].iter().flat_map(|&t| tk.decode_bytes(t)).collect();
        let text = String::from_utf8_lossy(&bytes);
        println!("[{:16}] ({:3} tok): {}", names[i], out_toks[i].len(), text);
    }
    let avg_ms = total_ms / ran_ticks.max(1) as f64;
    eprintln!(
        "[multistream] {} ticks @ {:.1} ticks/s ({:.1} ms/tick) | non-silent KV {} | GPU working {:.1} MiB",
        ran_ticks,
        1000.0 / avg_ms.max(0.01),
        avg_ms,
        ms.kv_ticks.len(),
        ms.mem_bytes() as f64 / (1 << 20) as f64
    );
}

fn run_serve(o: &Opts) {
    let eng = Engine::load(&o.model, 64);
    let tk = Tokenizer::load(&eng.g);
    let temp = if o.temp_set { o.temp } else { 0.4 };
    let path = if std::path::Path::new(&o.adapter).exists() {
        o.adapter.as_str()
    } else {
        "/Users/eris/Documents/Programming/Projects/inkling-multistream/checkpoints/sft_adapter_v3_best.imsa"
    };
    webui::run_server(&eng, tk, path, o.port, o.max_kv, temp, o.seed);
}

/// `serve-openai`: the OpenAI-compatible server over the real engine. The HTTP side starts first so
/// `/health` answers 503 while the engine thread loads the model; the factory loads it there (Metal objects stay on the
/// thread that made them), publishes the tokenizer, and only then marks the server loaded.
fn run_serve_openai(o: &Opts) {
    use openai_engine::RealEngine;
    use openai_launch::{check_chat_template, check_model_file, wire, LaunchOptions};

    if let Err(e) = check_model_file(&o.model) { eprintln!("[phlegethon] error: {e}"); std::process::exit(1) }
    if let Err(e) = check_chat_template(&o.model) { eprintln!("[phlegethon] error: {e}"); std::process::exit(1) }
    let w = wire(&LaunchOptions {
        model: o.model.clone(), model_name: o.model_name.clone(), ctx: o.ctx, effort: o.serve_effort, host: o.serve_host,
        port: o.port, token_log: o.token_log.clone(), seed: o.seed, park_bytes: o.park_bytes, pin_head: o.pin_head,
    });
    let (model, ctx, loaded, tk, real_opts) = (o.model.clone(), o.ctx, w.state.clone(), w.tk.clone(), w.real);
    let server = openai_server::spawn_with(w.cfg, w.state, w.prompts, move || {
        let t0 = std::time::Instant::now();
        eprintln!("[phlegethon] loading {model} (context {ctx})");
        // dense fp16 K/V: the third argument is kv8, and the disk tier and the sparse pool are not built at all
        let eng = Engine::load_with(&model, ctx, false);
        let real = match RealEngine::new(eng, tk, real_opts) {
            Ok(r) => r,
            Err(e) => { eprintln!("[phlegethon] error: {e}"); std::process::exit(1) }
        };
        loaded.set_loaded(true);
        eprintln!("[phlegethon] model loaded in {:.1} s", t0.elapsed().as_secs_f64());
        Box::new(real)
    });
    let server = match server {
        Ok(s) => s,
        Err(e) => { eprintln!("[phlegethon] error: cannot listen on {}:{}: {e}", o.host, o.port); std::process::exit(1) }
    };
    if let Some(warning) = openai_launch::host_warning(server.local_addr().ip()) { eprintln!("[phlegethon] {warning}"); }
    eprintln!("[phlegethon] {}", openai_launch::listening_line(server.local_addr(), &o.model_name, w.effort));
    loop { std::thread::park(); }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_args(args: &[&str]) -> Result<(String, Opts), String> {
        match parse_from(args.iter().map(|s| s.to_string()), "/home/u")? {
            Parsed::Command(c, o) => Ok((c, o)),
            Parsed::Help => Err("help".into()),
        }
    }

    fn serve(args: &[&str]) -> Result<Opts, String> {
        let mut v = vec!["serve-openai"];
        v.extend_from_slice(args);
        parse_args(&v).map(|(c, o)| { assert_eq!(c, "serve-openai"); o })
    }

    #[test]
    fn plan_splits_skips_points_the_prompt_is_too_short_for() {
        // the default list on a 61-token prompt: 100 and 1001 are past the end
        let (run, notes) = plan_splits(DEFAULT_SPLITS, 61).unwrap();
        assert_eq!(run, vec![0, 1, 5, 16, 23]);
        assert_eq!(notes.len(), 2);
        assert!(notes[0].contains("split 100") && notes[0].contains("61 tokens"), "{notes:?}");
        // a split at exactly the length leaves an empty second prefill: skipped, one below it runs
        let (run, notes) = plan_splits("0,60,61", 61).unwrap();
        assert_eq!((run, notes.len()), (vec![0, 60], 1));
        // a long prompt skips nothing
        let (run, notes) = plan_splits(DEFAULT_SPLITS, 2403).unwrap();
        assert_eq!((run.len(), notes.len()), (7, 0));
    }

    #[test]
    fn plan_splits_reports_garbage_and_an_empty_plan_as_errors() {
        assert!(plan_splits("0,x,5", 100).unwrap_err().contains("INK_SPLITS"));
        assert!(plan_splits("", 100).is_err());
        assert!(plan_splits("-1", 100).is_err());
        assert!(plan_splits("5,6", 3).unwrap_err().contains("no split to run"));
        assert!(plan_splits("0", 0).is_err(), "an empty prompt has no split");
    }

    #[test]
    fn serve_openai_defaults() {
        let o = serve(&["-m", "/m.gguf"]).unwrap();
        assert_eq!(o.model, "/m.gguf");
        assert_eq!(o.ctx, 131072);
        assert_eq!(o.host, "127.0.0.1");
        assert_eq!(o.effort, "0.9");
        assert_eq!(o.model_name, "inkling-2-mini");
        assert_eq!(o.token_log, None);
        assert_eq!(o.park_bytes, 4 << 30, "4 GiB, the RDR's default");
        assert!(o.pin_head, "the pinned head is on unless asked off");
        assert!(!o.kv8 && !o.kv_disk);
    }

    #[test]
    fn serve_openai_takes_every_flag() {
        let o = serve(&["-m", "/m.gguf", "-c", "65000", "--port", "9100", "--host", "0.0.0.0", "--effort", "low", "--model-name", "x", "--token-log", "/t.log", "--seed", "5", "--park-bytes", "1073741824"]).unwrap();
        assert_eq!(o.park_bytes, 1 << 30);
        assert_eq!(o.ctx, 65024, "rounded up to a multiple of 64, as for the other commands");
        assert_eq!((o.port, o.host.as_str(), o.effort.as_str(), o.model_name.as_str()), (9100, "0.0.0.0", "low", "x"));
        assert_eq!(o.token_log.as_deref(), Some("/t.log"));
        assert_eq!(o.seed, 5);
    }

    #[test]
    fn an_explicit_context_survives_the_default() {
        // -c 16384 equals the generic default; it must still not be replaced by 131072
        assert_eq!(serve(&["-c", "16384"]).unwrap().ctx, 16384);
        assert_eq!(serve(&["--ctx", "262080"]).unwrap().ctx, 262080);
    }

    #[test]
    fn serve_openai_refuses_a_context_the_dense_cache_cannot_address() {
        let cap = engine::max_dense_ctx();
        assert_eq!(serve(&["-c", &cap.to_string()]).unwrap().ctx, cap, "the cap itself is served");
        for bad in [cap + 1, cap + 64, 262144, 524288, 1 << 30] {
            let e = serve(&["-c", &bad.to_string()]).unwrap_err();
            assert!(e.contains("--ctx") && e.contains(&cap.to_string()), "{bad}: {e}");
        }
        assert!(serve(&["-c", "0"]).is_err());
        // the other commands keep their own behaviour: the cap is serve-openai's
        assert_eq!(parse_args(&["run", "-c", "524288"]).unwrap().1.ctx, 524288);
    }

    #[test]
    fn serve_openai_refuses_kv8_and_kv_disk() {
        let e = serve(&["--kv8"]).unwrap_err();
        assert!(e.contains("--kv8"), "{e}");
        let e = serve(&["--kv-disk"]).unwrap_err();
        assert!(e.contains("--kv-disk"), "{e}");
        // whichever order they come in
        assert!(serve(&["--kv-disk", "-c", "4096", "--kv8"]).is_err());
    }

    #[test]
    fn serve_openai_refuses_the_flags_that_belong_to_run_instead_of_ignoring_them() {
        for args in [&["--temp", "0.5"][..], &["--top-p", "0.9"], &["--top-k", "40"], &["-n", "100"], &["--system", "be brief"], &["--greedy"], &["-p", "hi"], &["--raw"], &["--hide-thinking"], &["-q"]] {
            let e = serve(args).unwrap_err();
            assert!(e.contains(args[0]) && e.contains("not accepted"), "{args:?}: {e}");
        }
        // all of them are named, in the order given
        let e = serve(&["-n", "9", "--temp", "0", "--system", "x"]).unwrap_err();
        assert!(e.contains("-n, --temp, --system"), "{e}");
        // what serve-openai does take is untouched
        assert!(serve(&["--seed", "3", "--effort", "low", "-c", "4096", "--token-log", "/t", "--host", "0.0.0.0", "--port", "1"]).is_ok());
        // and the other commands still take them
        let (_, o) = parse_args(&["run", "--temp", "0.5", "--top-p", "0.9", "--top-k", "40", "-n", "100", "--system", "s", "-p", "hi"]).unwrap();
        assert_eq!((o.temp, o.top_p, o.top_k, o.n, o.system.as_str()), (0.5, 0.9, 40, 100, "s"));
    }

    #[test]
    fn run_and_serve_openai_read_top_k_zero_the_same_way() {
        use phlegethon::openai::engine_api::Sampling;
        let (_, o) = parse_args(&["run", "--top-k", "0"]).unwrap();
        let (_, one) = parse_args(&["run", "--top-k", "1"]).unwrap();
        let (_, dflt) = parse_args(&["run"]).unwrap();
        assert_eq!(run_sampler(&o, 0.0).top_k, usize::MAX, "run --top-k 0 is off, not top-1");
        assert_eq!(run_sampler(&one, 0.0).top_k, 1);
        assert_eq!(run_sampler(&dflt, 0.0).top_k, 64);
        // and it is the value serve-openai gives a request's top_k of 0
        let req = |extra: &str| phlegethon::openai::request::parse_chat_request(format!(r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes()).unwrap();
        assert_eq!(Sampling::for_request(&req(r#","top_k":0"#), 1, 1).top_k, run_sampler(&o, 0.0).top_k);
        assert_eq!(Sampling::for_request(&req(r#","top_k":1"#), 1, 1).top_k, run_sampler(&one, 0.0).top_k);
    }

    #[test]
    fn every_command_line_sampler_reads_top_k_zero_as_off() {
        let off = |extra: &[&str]| { let mut a = vec!["run"]; a.extend_from_slice(extra); parse_args(&a).unwrap().1 };
        let (zero, forty) = (off(&["--top-k", "0"]), off(&["--top-k", "40"]));
        // run / chat: every token
        assert_eq!(run_sampler(&zero, 0.0).top_k, usize::MAX);
        assert_eq!(run_sampler(&forty, 0.0).top_k, 40);
        // the batch modes: the GPU sampler's most (64), for the kernels and for the first token's CPU sampler alike
        assert_eq!(sample_cfg(&zero).top_k(), phlegethon::batch::GPU_TOP_K_MAX);
        assert_eq!(sample_cfg(&forty).top_k(), 40);
        assert_eq!(sample_cfg(&off(&["--top-k", "1"])).top_k(), 1);
        assert_eq!(sample_cfg(&off(&["--top-k", "500"])).top_k(), phlegethon::batch::GPU_TOP_K_MAX);
        // run-multistream: its sampler's most (128) over the whole vocabulary
        assert_eq!(ms_sampler(&zero, 1.0).cut(200_000), 128);
        assert_eq!(ms_sampler(&forty, 1.0).cut(200_000), 40);
        assert_eq!(ms_sampler(&off(&["--top-k", "1"]), 1.0).cut(200_000), 1);
    }

    #[test]
    fn a_context_near_usize_max_is_refused_by_its_own_value_and_not_as_zero() {
        let e = serve(&["-c", "18446744073709551615"]).unwrap_err();
        assert!(e.contains("--ctx 18446744073709551615 is outside"), "{e}");
        // the typed value is reported, not the saturated one
        let e = serve(&["-c", "18446744073709551600"]).unwrap_err();
        assert!(e.contains("--ctx 18446744073709551600 is outside"), "{e}");
        let e = serve(&["-c", "262081"]).unwrap_err();
        assert!(e.contains("--ctx 262081 is outside"), "rounded up to 262144, but 262081 is what was typed: {e}");
    }

    #[test]
    fn no_pin_head_turns_the_pinned_head_off() {
        assert!(!serve(&["--no-pin-head"]).unwrap().pin_head);
        assert!(serve(&[]).unwrap().pin_head);
    }

    #[test]
    fn park_bytes_takes_zero_to_turn_parking_off_and_refuses_what_is_not_a_byte_count() {
        assert_eq!(serve(&["--park-bytes", "0"]).unwrap().park_bytes, 0);
        for bad in ["4G", "-1", "1.5", ""] {
            let e = serve(&["--park-bytes", bad]).unwrap_err();
            assert!(e.contains("--park-bytes"), "{bad:?}: {e}");
        }
        assert!(serve(&["--park-bytes"]).unwrap_err().contains("missing value"));
    }

    #[test]
    fn serve_openai_keeps_8765_as_its_default_port() {
        assert_eq!(serve(&[]).unwrap().port, 8765);
        assert_eq!(serve(&["--port", "8086"]).unwrap().port, 8086, "the keepalive passes its own");
        assert_eq!(serve(&["--port", "0"]).unwrap().port, 0);
    }

    #[test]
    fn the_other_commands_still_take_kv8_and_kv_disk_and_keep_their_defaults() {
        let (c, o) = parse_args(&["run", "--kv8", "--kv-disk", "-p", "hi"]).unwrap();
        assert_eq!(c, "run");
        assert!(o.kv8 && o.kv_disk);
        assert_eq!((o.ctx, o.effort.as_str(), o.port), (16384, "high", 8765));
        assert_eq!(o.prompt, "hi");
    }

    #[test]
    fn parsing_sets_no_globals() {
        let _ = parse_args(&["run", "--kv8", "--kv-disk"]).unwrap();
        assert!(!engine::KV8.load(std::sync::atomic::Ordering::Relaxed));
        assert!(!engine::KV_DISK.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn token_log_is_a_flag_of_run_too() {
        let (_, o) = parse_args(&["run", "-p", "x", "--token-log", "/t.log"]).unwrap();
        assert_eq!(o.token_log.as_deref(), Some("/t.log"));
        let (_, o) = parse_args(&["run", "-p", "x"]).unwrap();
        assert_eq!(o.token_log, None);
    }

    #[test]
    fn bad_values_are_reported_not_panicked() {
        assert!(serve(&["--port", "http"]).unwrap_err().contains("--port"));
        assert!(serve(&["--port"]).unwrap_err().contains("missing value for --port"));
        assert!(serve(&["--bogus"]).unwrap_err().contains("unknown option --bogus"));
        assert!(serve(&["--effort", "extreme"]).unwrap_err().contains("--effort"));
        assert!(serve(&["--effort", "1.5"]).is_err());
        assert!(serve(&["--host", "localhost"]).unwrap_err().contains("--host"));
        assert!(serve(&["--model-name", ""]).is_err());
    }

    #[test]
    fn effort_flag_levels_and_numbers_both_reach_the_renderer_default() {
        // the flag value the server hands to the renderer as the default effort
        let eff = |args: &[&str]| convert::parse_effort_flag(&serve(args).unwrap().effort).unwrap();
        assert_eq!(eff(&[]), 0.9);
        assert_eq!(eff(&["--effort", "none"]), 0.0);
        assert_eq!(eff(&["--effort", "0.5"]), 0.5);
        assert_eq!(eff(&["--effort", "xhigh"]), 0.99);
    }

    #[test]
    fn help_and_no_command() {
        assert!(matches!(parse_from(["run", "-h"].map(String::from), "/h"), Ok(Parsed::Help)));
        let (c, _) = parse_args(&[]).unwrap();
        assert_eq!(c, "help");
    }
}
