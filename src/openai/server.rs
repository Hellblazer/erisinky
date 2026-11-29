//! The HTTP layer of `serve-openai`: std-only, one accept thread and one thread per connection (the shape of
//! `webui.rs`'s listener), bound to loopback by default.
//!
//! Three routes are answered on the connection thread from `StaticState` alone and never touch the engine, the job
//! queue or any lock the engine holds: `GET /health`, `GET /v1/models`, `GET /props`. The supervisor's health probe
//! (2 s timeout) and the keepalive's (`curl --max-time 5`, reap after repeated failures) therefore keep answering
//! while the engine thread is deep in a prefill. `POST /v1/chat/completions` is the one route that reaches the
//! engine; this bead gives it a minimal non-streaming answer, and the queue and SSE arrive with gj36.2.11.
//!
//! Limits, all in `ServerConfig` (defaults in parentheses, reasons on each field):
//! - a request body is decided from `Content-Length` before any of it is read (413 above `MAX_BODY_BYTES`), read
//!   with a buffer that never grows past the declared length, and never past `MAX_BODY_BYTES` plus the head;
//! - a request with no `Content-Length` is 411 and a chunked one is 501, so no client can make the server read an
//!   unbounded body by omitting or lying about the length;
//! - the head is capped at `MAX_HEAD_BYTES` and `MAX_HEADERS` (431);
//! - the head and the body each have an overall deadline, so a client sending one byte per read timeout cannot
//!   hold a thread; the per-read timeout catches the idle ones sooner;
//! - the number of connection threads is capped (`max_connections`); the accept thread answers 503 beyond it;
//! - parsing a body to `JVal` expands it many times over, so at most `max_parses` run at once.

use super::engine_api::EngineApi;
use super::parse::json_string;
use super::request::{parse_chat_request, ApiError, MAX_BODY_BYTES};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Largest request head (request line plus headers) accepted. 16 KiB holds any header set a real client sends;
/// beyond it the answer is 431.
pub const MAX_HEAD_BYTES: usize = 16 * 1024;
/// Most header lines accepted in one request.
pub const MAX_HEADERS: usize = 64;

const READ_CHUNK: usize = 64 * 1024;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// Where to listen. Loopback by default; port 0 picks a free port (read it back from `Server::local_addr`).
    pub bind: SocketAddr,
    /// Most connection threads alive at once (64). Each is a thread and, for a POST, up to one body buffer of
    /// `MAX_BODY_BYTES` (8 MiB), so the worst case is 512 MiB of raw bodies, and only if every connection really
    /// sends 8 MiB. Streams that wait in the engine queue (gj36.2.11) hold a connection each for minutes, so the
    /// cap has to sit well above the queue depth a client such as qwen-code produces (a handful). A connection
    /// beyond the cap is answered 503 with `Retry-After` by the accept thread and closed.
    pub max_connections: usize,
    /// Most `parse_chat_request` calls running at once (2). An 8 MiB body of small numbers (`1,` repeated, inside
    /// a tool's `parameters`) expands to about 4M `JVal` nodes; measured on this laptop, parsing one grew peak RSS
    /// by 384 MiB. Two at a time is about 0.8 GB at the worst; one would serialise parsing behind a slow
    /// client's body for no memory a 128 GB host needs. Beyond the cap a request queues.
    pub max_parses: usize,
    /// How long a request waits for a parse permit before 503 with `Retry-After` (5 s). A parse of the largest
    /// body takes well under a second, so 5 s is several turns of the queue and still short of any client timeout.
    pub parse_wait: Duration,
    /// Longest a single socket read may block (5 s, as `webui.rs`). An idle client is cut off after this.
    pub io_timeout: Duration,
    /// Overall deadline for the request head to arrive (10 s). Defeats a client that sends a byte per `io_timeout`.
    pub head_timeout: Duration,
    /// Overall deadline for the body to arrive after the head (30 s). 8 MiB over loopback takes milliseconds; 30 s
    /// leaves room for a slow remote client when `bind` is not loopback.
    pub body_timeout: Duration,
    /// Longest a single socket write may block (10 s), so a client that never reads cannot pin a thread.
    pub write_timeout: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            max_connections: 64,
            max_parses: 2,
            parse_wait: Duration::from_secs(5),
            io_timeout: Duration::from_secs(5),
            head_timeout: Duration::from_secs(10),
            body_timeout: Duration::from_secs(30),
            write_timeout: Duration::from_secs(10),
        }
    }
}

/// `erisinky-` plus the first 12 characters of the commit, or `erisinky-unknown` when there is none. The
/// supervisor's `expected_build` is matched against this as a substring.
pub fn build_info_from(commit: Option<&str>) -> String {
    match commit {
        Some(c) if !c.is_empty() => format!("erisinky-{}", c.chars().take(12).collect::<String>()),
        _ => "erisinky-unknown".to_string(),
    }
}

/// `build_info_from` the commit baked in at compile time (`ERISINKY_COMMIT`, set by the build, bead gj36.3 P2).
pub fn build_info() -> String {
    build_info_from(option_env!("ERISINKY_COMMIT"))
}

/// Everything the three static routes answer from. Built once; `loaded` is the only field that changes.
pub struct StaticState {
    pub model: String,
    pub n_ctx: usize,
    pub effort: String,
    pub build_info: String,
    pub loaded: AtomicBool,
}

impl StaticState {
    /// Not loaded yet; call `set_loaded(true)` once the engine can generate.
    pub fn new(model: &str, n_ctx: usize, effort: &str) -> Self {
        StaticState {
            model: model.to_string(),
            n_ctx,
            effort: effort.to_string(),
            build_info: build_info(),
            loaded: AtomicBool::new(false),
        }
    }

    pub fn set_loaded(&self, loaded: bool) {
        self.loaded.store(loaded, Ordering::SeqCst);
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::SeqCst)
    }

    fn models_json(&self) -> String {
        format!(r#"{{"object":"list","data":[{{"id":{},"object":"model"}}]}}"#, json_string(&self.model))
    }

    fn props_json(&self) -> String {
        format!(
            r#"{{"build_info":{},"n_ctx":{},"model":{},"effort":{}}}"#,
            json_string(&self.build_info),
            self.n_ctx,
            json_string(&self.model),
            json_string(&self.effort)
        )
    }
}

/// A counting semaphore. A `Permit` returns its slot when dropped.
pub struct Gate {
    free: Mutex<usize>,
    freed: Condvar,
}

pub struct Permit {
    gate: Arc<Gate>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        *self.gate.free.lock().unwrap() += 1;
        self.gate.freed.notify_one();
    }
}

impl Gate {
    pub fn new(permits: usize) -> Arc<Gate> {
        Arc::new(Gate { free: Mutex::new(permits), freed: Condvar::new() })
    }

    pub fn try_acquire(self: &Arc<Self>) -> Option<Permit> {
        let mut free = self.free.lock().unwrap();
        if *free == 0 {
            return None;
        }
        *free -= 1;
        Some(Permit { gate: self.clone() })
    }

    /// Wait up to `wait` for a permit.
    pub fn acquire_timeout(self: &Arc<Self>, wait: Duration) -> Option<Permit> {
        let deadline = Instant::now() + wait;
        let mut free = self.free.lock().unwrap();
        loop {
            if *free > 0 {
                *free -= 1;
                return Some(Permit { gate: self.clone() });
            }
            let left = deadline.checked_duration_since(Instant::now())?;
            free = self.freed.wait_timeout(free, left).unwrap().0;
        }
    }
}

struct Ctx {
    cfg: ServerConfig,
    state: Arc<StaticState>,
    engine: Arc<dyn EngineApi>,
    parse_gate: Arc<Gate>,
}

/// A running server. Dropping it stops the accept thread; `shutdown` also waits for it. Connections already
/// being served finish on their own threads.
pub struct Server {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    parse_gate: Arc<Gate>,
}

impl Server {
    /// The address actually bound (the real port when the config asked for port 0).
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// The gate that caps concurrent parses. Exposed so a test can hold a permit.
    pub fn parse_gate(&self) -> Arc<Gate> {
        self.parse_gate.clone()
    }

    fn signal_stop(&self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            // The accept thread is blocked in accept(); a connection to ourselves wakes it to see the flag.
            let wake = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), self.addr.port());
            let _ = TcpStream::connect_timeout(&wake, Duration::from_secs(1));
        }
    }

    pub fn shutdown(mut self) {
        self.signal_stop();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.signal_stop();
    }
}

/// Bind and start serving. Returns once the listener is bound, so `local_addr()` is connectable at once.
pub fn spawn(cfg: ServerConfig, state: Arc<StaticState>, engine: Arc<dyn EngineApi>) -> std::io::Result<Server> {
    let listener = TcpListener::bind(cfg.bind)?;
    let addr = listener.local_addr()?;
    let stop = Arc::new(AtomicBool::new(false));
    let conns = Gate::new(cfg.max_connections.max(1));
    let parse_gate = Gate::new(cfg.max_parses.max(1));
    let ctx = Arc::new(Ctx { cfg, state, engine, parse_gate: parse_gate.clone() });
    let stop_flag = stop.clone();
    let join = std::thread::Builder::new().name("openai-accept".into()).spawn(move || {
        for conn in listener.incoming() {
            if stop_flag.load(Ordering::SeqCst) {
                break;
            }
            let stream = match conn {
                Ok(s) => s,
                Err(_) => {
                    // e.g. EMFILE: back off instead of spinning.
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
            };
            let Some(permit) = conns.try_acquire() else {
                refuse_busy(stream);
                continue;
            };
            let ctx = ctx.clone();
            let spawned = std::thread::Builder::new().name("openai-conn".into()).spawn(move || {
                handle_connection(stream, &ctx);
                drop(permit);
            });
            // On failure the closure, with the stream and the permit, is dropped: the client sees a close.
            let _ = spawned;
        }
    })?;
    Ok(Server { addr, stop, join: Some(join), parse_gate })
}

// ------------------------------------------------------------------------------------------ responses

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn write_response(stream: &mut TcpStream, status: u16, extra: &[(&str, &str)], body: &str) {
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n",
        reason(status),
        body.len()
    );
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn error_body(error_type: &str, message: &str) -> String {
    format!(r#"{{"error":{{"message":{},"type":{},"param":null,"code":null}}}}"#, json_string(message), json_string(error_type))
}

fn write_error(stream: &mut TcpStream, status: u16, error_type: &str, message: &str, extra: &[(&str, &str)]) {
    write_response(stream, status, extra, &error_body(error_type, message));
}

fn write_api_error(stream: &mut TcpStream, e: &ApiError) {
    write_error(stream, e.status, e.error_type, &e.message, &[]);
}

/// Over the connection cap: a short 503 from the accept thread. The reply is tiny, so the write cannot block on a
/// client that never reads; the timeout is a backstop.
fn refuse_busy(mut stream: TcpStream) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
    write_error(&mut stream, 503, "server_error", "too many connections", &[("Retry-After", "1")]);
    let _ = stream.shutdown(Shutdown::Both);
}

/// Close after replying. Shutting down our write side first makes the client see the reply and EOF; the short drain
/// that follows keeps unread request bytes from turning the close into a reset that could discard the reply.
fn finish(stream: &mut TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let deadline = Instant::now() + Duration::from_millis(250);
    let mut sink = [0u8; 4096];
    let mut drained = 0usize;
    while drained < 64 * 1024 && Instant::now() < deadline {
        match stream.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
}

// ------------------------------------------------------------------------------------------ request head

struct Head {
    method: String,
    path: String,
    /// Header names lowercased.
    headers: Vec<(String, String)>,
    /// Body bytes that arrived in the same reads as the head.
    leftover: Vec<u8>,
}

impl Head {
    fn header_values<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.headers.iter().filter(move |(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

enum Refusal {
    /// Say nothing: the client sent no byte.
    Silent,
    Reply { status: u16, error_type: &'static str, message: String },
}

fn refuse(status: u16, message: &str) -> Refusal {
    let error_type = if status >= 500 { "server_error" } else { "invalid_request_error" };
    Refusal::Reply { status, error_type, message: message.to_string() }
}

fn is_timeout(e: &std::io::Error) -> bool {
    matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
}

fn read_head(stream: &mut TcpStream, cfg: &ServerConfig) -> Result<Head, Refusal> {
    let deadline = Instant::now() + cfg.head_timeout;
    let mut buf: Vec<u8> = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
    let mut scanned = 0usize; // bytes already searched for the terminator
    let end = loop {
        let from = scanned.saturating_sub(3);
        if let Some(pos) = buf[from..].windows(4).position(|w| w == b"\r\n\r\n") {
            break from + pos;
        }
        scanned = buf.len();
        if buf.len() > MAX_HEAD_BYTES {
            return Err(refuse(431, "request head is too large"));
        }
        let left = deadline.checked_duration_since(Instant::now()).unwrap_or(Duration::ZERO);
        if left.is_zero() {
            return Err(refuse(408, "timed out waiting for the request head"));
        }
        let _ = stream.set_read_timeout(Some(cfg.io_timeout.min(left)));
        match stream.read(&mut chunk) {
            Ok(0) if buf.is_empty() => return Err(Refusal::Silent),
            Ok(0) => return Err(refuse(400, "connection closed inside the request head")),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if is_timeout(&e) => return Err(refuse(408, "timed out waiting for the request head")),
            Err(_) => return Err(Refusal::Silent),
        }
    };
    if end + 4 > MAX_HEAD_BYTES {
        return Err(refuse(431, "request head is too large"));
    }
    let leftover = buf[end + 4..].to_vec();
    let text = std::str::from_utf8(&buf[..end]).map_err(|_| refuse(400, "request head is not UTF-8"))?;
    let mut lines = text.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let parts: Vec<&str> = request_line.split(' ').collect();
    if parts.len() != 3 || parts.iter().any(|p| p.is_empty()) || !parts[2].starts_with("HTTP/1.") {
        return Err(refuse(400, "malformed request line"));
    }
    let mut headers = Vec::new();
    for line in lines {
        if headers.len() >= MAX_HEADERS {
            return Err(refuse(431, "too many header fields"));
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(refuse(400, "malformed header line"));
        };
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();
    Ok(Head { method: parts[0].to_string(), path, headers, leftover })
}

/// The declared body length. `Err` carries the refusal: 411 when there is none, 501 for a transfer coding, 400 for
/// a malformed or conflicting value, 413 when it is over the bound. Nothing of the body has been read here.
fn declared_length(head: &Head) -> Result<usize, Refusal> {
    if head.header_values("transfer-encoding").next().is_some() {
        return Err(refuse(501, "Transfer-Encoding is not supported; send Content-Length"));
    }
    let mut seen: Option<u64> = None;
    let mut too_big = false;
    for v in head.header_values("content-length") {
        if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
            return Err(refuse(400, "malformed Content-Length"));
        }
        // Digits that do not fit a u64 are larger than any bound, not malformed.
        let n = v.parse::<u64>().unwrap_or(u64::MAX);
        if seen.is_some_and(|s| s != n) {
            return Err(refuse(400, "conflicting Content-Length headers"));
        }
        seen = Some(n);
        too_big |= n > MAX_BODY_BYTES as u64;
    }
    match seen {
        None => Err(refuse(411, "Content-Length is required")),
        Some(n) if too_big => Err(Refusal::Reply {
            status: 413,
            error_type: "invalid_request_error",
            message: if n == u64::MAX { format!("request body exceeds the limit of {MAX_BODY_BYTES} bytes") } else { ApiError::payload_too_large(n as usize).message },
        }),
        Some(n) => Ok(n as usize),
    }
}

/// Read exactly `len` body bytes. The buffer grows with what has arrived and never past `len`, so a client that
/// declares 8 MiB and sends nothing holds nothing; the overall deadline stops one that trickles.
fn read_body(stream: &mut TcpStream, head: &mut Head, len: usize, cfg: &ServerConfig) -> Result<Vec<u8>, Refusal> {
    let deadline = Instant::now() + cfg.body_timeout;
    let mut body = std::mem::take(&mut head.leftover);
    body.truncate(len); // bytes past the declared length are not part of this request
    let mut chunk = vec![0u8; READ_CHUNK.min(len.max(1))];
    while body.len() < len {
        let left = deadline.checked_duration_since(Instant::now()).unwrap_or(Duration::ZERO);
        if left.is_zero() {
            return Err(refuse(408, "timed out waiting for the request body"));
        }
        let _ = stream.set_read_timeout(Some(cfg.io_timeout.min(left)));
        let want = (len - body.len()).min(chunk.len());
        match stream.read(&mut chunk[..want]) {
            Ok(0) => return Err(refuse(400, "connection closed before the whole body arrived")),
            Ok(n) => {
                if body.capacity() - body.len() < n {
                    let grow = (body.capacity() * 2).max(READ_CHUNK).min(len) - body.len();
                    body.reserve_exact(grow.max(n));
                }
                body.extend_from_slice(&chunk[..n]);
            }
            Err(e) if is_timeout(&e) => return Err(refuse(408, "timed out waiting for the request body")),
            Err(_) => return Err(Refusal::Silent),
        }
    }
    Ok(body)
}

// ------------------------------------------------------------------------------------------ routing

fn allowed_method(path: &str) -> Option<&'static str> {
    match path {
        "/health" | "/v1/models" | "/props" => Some("GET"),
        "/v1/chat/completions" => Some("POST"),
        _ => None,
    }
}

fn handle_connection(mut stream: TcpStream, ctx: &Ctx) {
    let _ = stream.set_write_timeout(Some(ctx.cfg.write_timeout));
    let _ = stream.set_nodelay(true);
    serve(&mut stream, ctx);
    finish(&mut stream);
}

fn reply_refusal(stream: &mut TcpStream, r: Refusal) {
    if let Refusal::Reply { status, error_type, message } = r {
        write_error(stream, status, error_type, &message, &[]);
    }
}

fn serve(stream: &mut TcpStream, ctx: &Ctx) {
    let mut head = match read_head(stream, &ctx.cfg) {
        Ok(h) => h,
        Err(r) => return reply_refusal(stream, r),
    };
    let Some(allow) = allowed_method(&head.path) else {
        return write_error(stream, 404, "invalid_request_error", "no such route", &[]);
    };
    if head.method != allow {
        return write_error(stream, 405, "invalid_request_error", "method not allowed", &[("Allow", allow)]);
    }
    match head.path.as_str() {
        "/health" => {
            if ctx.state.is_loaded() {
                write_response(stream, 200, &[], r#"{"status":"ok"}"#)
            } else {
                write_error(stream, 503, "unavailable_error", "loading model", &[("Retry-After", "1")])
            }
        }
        "/v1/models" => {
            if ctx.state.is_loaded() {
                write_response(stream, 200, &[], &ctx.state.models_json())
            } else {
                write_error(stream, 503, "unavailable_error", "loading model", &[("Retry-After", "1")])
            }
        }
        "/props" => write_response(stream, 200, &[], &ctx.state.props_json()),
        _ => chat(stream, &mut head, ctx),
    }
}

fn chat(stream: &mut TcpStream, head: &mut Head, ctx: &Ctx) {
    let len = match declared_length(head) {
        Ok(n) => n,
        Err(r) => return reply_refusal(stream, r),
    };
    if !ctx.state.is_loaded() {
        return write_error(stream, 503, "server_error", "model is not loaded yet", &[("Retry-After", "1")]);
    }
    if head.header_values("expect").any(|v| v.eq_ignore_ascii_case("100-continue")) {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    let body = match read_body(stream, head, len, &ctx.cfg) {
        Ok(b) => b,
        Err(r) => return reply_refusal(stream, r),
    };
    // The permit covers the parse only: it is gone before the engine is called, so a long generation never holds
    // one and a queue of generations cannot starve parsing.
    let parsed = {
        let Some(_permit) = ctx.parse_gate.acquire_timeout(ctx.cfg.parse_wait) else {
            return write_error(stream, 503, "server_error", "too many requests are being parsed; retry", &[("Retry-After", "1")]);
        };
        parse_chat_request(&body)
    };
    drop(body);
    let req = match parsed {
        Ok(r) => r,
        Err(e) => return write_api_error(stream, &e),
    };
    if req.stream {
        return write_error(stream, 501, "server_error", "streaming is not implemented yet", &[]);
    }
    match ctx.engine.generate(&req) {
        Ok(reply) => {
            let body = format!(
                r#"{{"object":"chat.completion","model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{}}},"finish_reason":"stop"}}]}}"#,
                json_string(&ctx.state.model),
                json_string(&reply.text)
            );
            write_response(stream, 200, &[], &body)
        }
        Err(e) => write_api_error(stream, &e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::engine_api::FakeEngine;
    use crate::openai::request::MAX_BODY_BYTES;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::atomic::Ordering;
    use std::thread;
    use std::time::Instant;

    const VALID_BODY: &str = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;

    struct Reply {
        status: u16,
        head: String,
        body: String,
        elapsed: Duration,
    }

    fn parse_reply(raw: &[u8], elapsed: Duration) -> Reply {
        let text = String::from_utf8_lossy(raw).to_string();
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((text.as_str(), ""));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("no status line in reply: {text:?}"));
        Reply { status, head: head.to_string(), body: body.to_string(), elapsed }
    }

    /// Read until the server closes, or panic when `max_wait` passes with the connection still open.
    fn read_reply(mut s: TcpStream, start: Instant, max_wait: Duration) -> Reply {
        let mut raw = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            let left = max_wait.checked_sub(start.elapsed()).unwrap_or(Duration::ZERO);
            if left.is_zero() {
                panic!("no complete reply within {max_wait:?}; got {:?}", String::from_utf8_lossy(&raw));
            }
            let _ = s.set_read_timeout(Some(left)); // macOS answers EINVAL once the peer has shut down
            match s.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => raw.extend_from_slice(&buf[..n]),
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                    panic!("no complete reply within {max_wait:?}; got {:?}", String::from_utf8_lossy(&raw))
                }
                Err(_) if !raw.is_empty() => break, // a reset after the reply is still a reply
                Err(e) => panic!("read failed: {e}"),
            }
        }
        parse_reply(&raw, start.elapsed())
    }

    fn exchange(addr: SocketAddr, raw: &[u8], max_wait: Duration) -> Reply {
        let start = Instant::now();
        let mut s = TcpStream::connect(addr).unwrap();
        let _ = s.write_all(raw);
        read_reply(s, start, max_wait)
    }

    fn get(addr: SocketAddr, path: &str) -> Reply {
        exchange(addr, format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes(), Duration::from_secs(1))
    }

    fn post_chat_raw(body: &str) -> Vec<u8> {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn test_cfg() -> ServerConfig {
        ServerConfig { bind: "127.0.0.1:0".parse().unwrap(), ..ServerConfig::default() }
    }

    fn state(loaded: bool) -> Arc<StaticState> {
        let st = Arc::new(StaticState::new("inkling-test", 131072, "medium"));
        st.set_loaded(loaded);
        st
    }

    fn start(cfg: ServerConfig, loaded: bool, engine: Arc<FakeEngine>) -> Server {
        spawn(cfg, state(loaded), engine).expect("spawn on port 0")
    }

    fn quick_engine() -> Arc<FakeEngine> {
        Arc::new(FakeEngine::new(Duration::ZERO))
    }

    fn wait_for(what: &str, mut ok: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !ok() {
            assert!(t0.elapsed() < Duration::from_secs(3), "timed out waiting for {what}");
            thread::sleep(Duration::from_millis(10));
        }
    }

    // ---- the headline: three routes never wait for the engine ----

    #[test]
    fn static_routes_answer_within_1s_while_the_engine_is_blocked_in_generate() {
        let engine = Arc::new(FakeEngine::new(Duration::from_secs(5)));
        let srv = start(test_cfg(), true, engine.clone());
        let addr = srv.local_addr();

        let busy = thread::spawn(move || exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(10)));
        wait_for("generate to start", || engine.entered() == 1);

        for path in ["/health", "/v1/models", "/props"] {
            let r = get(addr, path);
            assert_eq!(r.status, 200, "{path}: {}", r.head);
            assert!(r.elapsed < Duration::from_secs(1), "{path} took {:?}", r.elapsed);
        }
        assert_eq!(engine.completed(), 0, "the engine must still be blocked while the routes answered");

        let r = get(addr, "/health");
        assert_eq!(r.body, r#"{"status":"ok"}"#);
        let r = get(addr, "/v1/models");
        assert_eq!(r.body, r#"{"object":"list","data":[{"id":"inkling-test","object":"model"}]}"#);
        let r = get(addr, "/props");
        assert_eq!(
            r.body,
            format!(
                r#"{{"build_info":"{}","n_ctx":131072,"model":"inkling-test","effort":"medium"}}"#,
                build_info_from(option_env!("ERISINKY_COMMIT"))
            )
        );
        assert!(r.head.contains("Content-Type: application/json"), "{}", r.head);

        engine.release();
        let done = busy.join().unwrap();
        assert_eq!(done.status, 200);
        assert!(done.body.contains("fake reply"), "{}", done.body);
        srv.shutdown();
    }

    #[test]
    fn health_and_models_are_503_until_loaded_then_200_props_always() {
        let st = state(false);
        let srv = spawn(test_cfg(), st.clone(), quick_engine()).unwrap();
        let addr = srv.local_addr();
        assert_eq!(get(addr, "/health").status, 503);
        // The supervisor falls back to /v1/models when /health fails, and keepalive's readiness probe is
        // /v1/models: a 200 here before the model is loaded would report a loading server as up.
        assert_eq!(get(addr, "/v1/models").status, 503);
        assert_eq!(get(addr, "/props").status, 200);
        assert!(!get(addr, "/health").body.contains("ok"), "keepalive greps the health body for ok");
        st.set_loaded(true);
        assert_eq!(get(addr, "/health").status, 200);
        assert_eq!(get(addr, "/v1/models").status, 200);
        srv.shutdown();
    }

    #[test]
    fn query_string_is_ignored_when_routing() {
        let srv = start(test_cfg(), true, quick_engine());
        assert_eq!(get(srv.local_addr(), "/health?x=1").status, 200);
        srv.shutdown();
    }

    // ---- 404 / 405 ----

    #[test]
    fn unknown_route_is_404_and_wrong_method_is_405_with_allow() {
        let srv = start(test_cfg(), true, quick_engine());
        let addr = srv.local_addr();
        let r = get(addr, "/nope");
        assert_eq!(r.status, 404);
        assert!(r.body.contains(r#""error""#), "{}", r.body);

        let one = |method: &str, path: &str| {
            exchange(
                addr,
                format!("{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n").as_bytes(),
                Duration::from_secs(1),
            )
        };
        for (method, path, allow) in [
            ("POST", "/health", "GET"),
            ("POST", "/v1/models", "GET"),
            ("DELETE", "/props", "GET"),
            ("GET", "/v1/chat/completions", "POST"),
        ] {
            let r = one(method, path);
            assert_eq!(r.status, 405, "{method} {path}");
            assert!(r.head.contains(&format!("Allow: {allow}")), "{method} {path}: {}", r.head);
        }
        srv.shutdown();
    }

    #[test]
    fn malformed_request_line_is_400() {
        let srv = start(test_cfg(), true, quick_engine());
        let r = exchange(srv.local_addr(), b"GARBAGE\r\n\r\n", Duration::from_secs(1));
        assert_eq!(r.status, 400);
        srv.shutdown();
    }

    // ---- body bounds ----

    #[test]
    fn oversized_content_length_is_413_from_the_headers_alone() {
        let srv = start(test_cfg(), true, quick_engine());
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        // No body is ever sent: the server must decide from Content-Length without waiting for it.
        let r = exchange(srv.local_addr(), raw.as_bytes(), Duration::from_secs(1));
        assert_eq!(r.status, 413, "{}", r.head);
        assert!(r.body.contains("invalid_request_error"), "{}", r.body);
        // A Content-Length too big for u64 is as oversized as one just over the bound.
        let raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999999999999999\r\n\r\n";
        assert_eq!(exchange(srv.local_addr(), raw.as_bytes(), Duration::from_secs(1)).status, 413);
        srv.shutdown();
    }

    #[test]
    fn body_of_exactly_the_limit_is_read_and_served() {
        let srv = start(test_cfg(), true, quick_engine());
        let mut body = String::from(VALID_BODY);
        body.push_str(&" ".repeat(MAX_BODY_BYTES - body.len()));
        assert_eq!(body.len(), MAX_BODY_BYTES);
        // Junk after the declared body must stay unread, or the 8 MiB bound would be exceeded by what follows it.
        let mut raw = post_chat_raw(&body);
        raw.extend(std::iter::repeat(b'z').take(4096));
        let r = exchange(srv.local_addr(), &raw, Duration::from_secs(10));
        assert_eq!(r.status, 200, "{}", r.head);
        srv.shutdown();
    }

    #[test]
    fn content_length_rules_for_post() {
        let srv = start(test_cfg(), true, quick_engine());
        let addr = srv.local_addr();
        let post = |headers: &str| {
            let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{headers}\r\n");
            exchange(addr, raw.as_bytes(), Duration::from_secs(1))
        };
        assert_eq!(post("").status, 411, "no Content-Length");
        assert_eq!(post("Transfer-Encoding: chunked\r\n").status, 501, "chunked is not supported");
        assert_eq!(post("Content-Length: abc\r\n").status, 400);
        assert_eq!(post("Content-Length: +5\r\n").status, 400, "a sign is not a digit");
        assert_eq!(post("Content-Length: -1\r\n").status, 400);
        assert_eq!(post("Content-Length: 5\r\nContent-Length: 6\r\n").status, 400, "conflicting lengths");
        srv.shutdown();
    }

    #[test]
    fn a_content_length_that_overstates_the_body_times_out_with_408() {
        let mut cfg = test_cfg();
        cfg.body_timeout = Duration::from_millis(300);
        let srv = start(cfg, true, quick_engine());
        // Claims 1000 bytes, sends 10, then keeps the socket open.
        let start = Instant::now();
        let mut s = TcpStream::connect(srv.local_addr()).unwrap();
        s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n0123456789").unwrap();
        let r = read_reply(s, start, Duration::from_secs(2));
        assert_eq!(r.status, 408, "{}", r.head);
        assert!(r.elapsed >= Duration::from_millis(250), "answered before the deadline: {:?}", r.elapsed);
        srv.shutdown();
    }

    #[test]
    fn a_trickling_body_hits_the_overall_deadline_not_just_the_per_read_timeout() {
        let mut cfg = test_cfg();
        cfg.body_timeout = Duration::from_millis(400);
        cfg.io_timeout = Duration::from_secs(30); // a per-read timeout alone would never fire
        let srv = start(cfg, true, quick_engine());
        let start = Instant::now();
        let mut s = TcpStream::connect(srv.local_addr()).unwrap();
        s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n").unwrap();
        let mut w = s.try_clone().unwrap();
        let feeder = thread::spawn(move || {
            for _ in 0..30 {
                if w.write_all(b"x").is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(100));
            }
        });
        let r = read_reply(s, start, Duration::from_secs(2));
        assert_eq!(r.status, 408, "{}", r.head);
        let _ = feeder.join();
        srv.shutdown();
    }

    #[test]
    fn bytes_after_the_declared_length_are_not_part_of_the_body() {
        let srv = start(test_cfg(), true, quick_engine());
        let start = Instant::now();
        let mut s = TcpStream::connect(srv.local_addr()).unwrap();
        // The head, the declared body and 1 MiB of junk go out in one write and the socket stays open. A server that
        // read to EOF would never finish; one that kept the junk would fail to parse the body.
        let mut raw = post_chat_raw(VALID_BODY);
        raw.extend(std::iter::repeat(b'z').take(1 << 20));
        let _ = s.write_all(&raw);
        let r = read_reply(s, start, Duration::from_secs(2));
        assert_eq!(r.status, 200, "{}", r.head);
        srv.shutdown();
    }

    #[test]
    fn expect_100_continue_gets_the_interim_reply_and_then_the_final_one() {
        let srv = start(test_cfg(), true, quick_engine());
        let mut s = TcpStream::connect(srv.local_addr()).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
            VALID_BODY.len()
        );
        s.write_all(head.as_bytes()).unwrap();
        let mut buf = [0u8; 64];
        let n = s.read(&mut buf).unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 100 Continue\r\n\r\n"));
        s.write_all(VALID_BODY.as_bytes()).unwrap();
        let r = read_reply(s, Instant::now(), Duration::from_secs(2));
        assert_eq!(r.status, 200, "{}", r.head);

        // An oversized request is refused with 413 and is never invited to send the body.
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        let r = exchange(srv.local_addr(), raw.as_bytes(), Duration::from_secs(1));
        assert_eq!(r.status, 413);
        assert!(!r.head.contains("100 Continue"), "{}", r.head);
        srv.shutdown();
    }

    #[test]
    fn header_section_is_bounded() {
        let srv = start(test_cfg(), true, quick_engine());
        let addr = srv.local_addr();
        let big = format!("GET /health HTTP/1.1\r\nHost: x\r\nX-Pad: {}\r\n\r\n", "a".repeat(64 * 1024));
        assert_eq!(exchange(addr, big.as_bytes(), Duration::from_secs(1)).status, 431);
        let mut many = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..200 {
            many.push_str(&format!("X-{i}: v\r\n"));
        }
        many.push_str("\r\n");
        assert_eq!(exchange(addr, many.as_bytes(), Duration::from_secs(1)).status, 431);
        // A head that never ends is cut at the bound too, before its terminator arrives.
        let mut s = TcpStream::connect(addr).unwrap();
        let start = Instant::now();
        let _ = s.write_all(format!("GET /health HTTP/1.1\r\nX-Pad: {}", "a".repeat(64 * 1024)).as_bytes());
        assert_eq!(read_reply(s, start, Duration::from_secs(1)).status, 431);
        srv.shutdown();
    }

    #[test]
    fn a_silent_client_gets_408_after_the_head_deadline() {
        let mut cfg = test_cfg();
        cfg.head_timeout = Duration::from_millis(300);
        let srv = start(cfg, true, quick_engine());
        let start = Instant::now();
        let mut s = TcpStream::connect(srv.local_addr()).unwrap();
        s.write_all(b"GET /health HT").unwrap();
        let r = read_reply(s, start, Duration::from_secs(2));
        assert_eq!(r.status, 408);
        srv.shutdown();
    }

    // ---- connection cap ----

    #[test]
    fn connections_beyond_the_cap_are_refused_with_503_and_the_slot_comes_back() {
        let mut cfg = test_cfg();
        cfg.max_connections = 2;
        let srv = start(cfg, true, quick_engine());
        let addr = srv.local_addr();
        let a = TcpStream::connect(addr).unwrap();
        let b = TcpStream::connect(addr).unwrap();
        // The accept thread counts a connection before it hands it on; give it a moment to see both.
        thread::sleep(Duration::from_millis(100));
        let r = get(addr, "/health");
        assert_eq!(r.status, 503, "{}", r.head);
        assert!(r.head.contains("Retry-After"), "{}", r.head);
        assert!(r.body.contains("server_error"), "{}", r.body);
        drop(a);
        drop(b);
        wait_for("both slots to come back", || get(addr, "/health").status == 200);
        srv.shutdown();
    }

    #[test]
    fn an_idle_connection_is_closed_by_the_server_and_frees_its_slot() {
        let mut cfg = test_cfg();
        cfg.max_connections = 1;
        cfg.head_timeout = Duration::from_millis(200);
        cfg.io_timeout = Duration::from_millis(200);
        let srv = start(cfg, true, quick_engine());
        let addr = srv.local_addr();
        let idle = TcpStream::connect(addr).unwrap();
        let r = read_reply(idle, Instant::now(), Duration::from_secs(2)); // never sends a byte
        assert_eq!(r.status, 408);
        wait_for("the slot", || get(addr, "/health").status == 200);
        srv.shutdown();
    }

    // ---- parse gate ----

    #[test]
    fn parsing_is_capped_and_the_overflow_gets_503_with_retry_after() {
        let mut cfg = test_cfg();
        cfg.max_parses = 1;
        cfg.parse_wait = Duration::from_millis(150);
        let srv = start(cfg, true, quick_engine());
        let addr = srv.local_addr();
        let held = srv.parse_gate().try_acquire().expect("the one permit is free at start");
        let r = exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(2));
        assert_eq!(r.status, 503, "{}", r.head);
        assert!(r.head.contains("Retry-After"), "{}", r.head);
        assert!(r.elapsed >= Duration::from_millis(100), "it must queue for parse_wait first: {:?}", r.elapsed);
        drop(held);
        assert_eq!(exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(2)).status, 200);
        srv.shutdown();
    }

    #[test]
    fn a_request_waits_in_the_parse_queue_for_a_permit_that_frees_in_time() {
        let mut cfg = test_cfg();
        cfg.max_parses = 1;
        cfg.parse_wait = Duration::from_secs(3);
        let srv = start(cfg, true, quick_engine());
        let addr = srv.local_addr();
        let held = srv.parse_gate().try_acquire().unwrap();
        let waiter = thread::spawn(move || exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(5)));
        thread::sleep(Duration::from_millis(200));
        drop(held);
        assert_eq!(waiter.join().unwrap().status, 200);
        srv.shutdown();
    }

    #[test]
    fn the_parse_permit_is_released_before_generate_runs() {
        let mut cfg = test_cfg();
        cfg.max_parses = 1;
        cfg.parse_wait = Duration::from_millis(200);
        let engine = Arc::new(FakeEngine::new(Duration::from_secs(5)));
        let srv = start(cfg, true, engine.clone());
        let addr = srv.local_addr();
        let a = thread::spawn(move || exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(10)));
        wait_for("first generate", || engine.entered() == 1);
        // The only permit is free again, so a second request parses and reaches the engine too.
        let b = thread::spawn(move || exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(10)));
        wait_for("second generate", || engine.entered() == 2);
        engine.release();
        assert_eq!(a.join().unwrap().status, 200);
        assert_eq!(b.join().unwrap().status, 200);
        srv.shutdown();
    }

    // ---- the chat route's own answers ----

    #[test]
    fn chat_route_answers_for_unloaded_bad_json_and_streaming() {
        let st = state(false);
        let srv = spawn(test_cfg(), st.clone(), quick_engine()).unwrap();
        let addr = srv.local_addr();
        let r = exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(1));
        assert_eq!(r.status, 503, "not loaded: {}", r.head);
        st.set_loaded(true);
        let r = exchange(addr, &post_chat_raw("{not json"), Duration::from_secs(1));
        assert_eq!(r.status, 400);
        assert!(r.body.contains("invalid_request_error"), "{}", r.body);
        let r = exchange(addr, &post_chat_raw(r#"{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}"#), Duration::from_secs(1));
        assert_eq!(r.status, 501, "streaming arrives with gj36.2.11: {}", r.head);
        let r = exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(1));
        assert_eq!(r.status, 200);
        assert_eq!(
            r.body,
            r#"{"object":"chat.completion","model":"inkling-test","choices":[{"index":0,"message":{"role":"assistant","content":"fake reply"},"finish_reason":"stop"}]}"#
        );
        srv.shutdown();
    }

    // ---- lifecycle ----

    #[test]
    fn shutdown_stops_the_accept_thread_and_frees_the_port() {
        let srv = start(test_cfg(), true, quick_engine());
        let addr = srv.local_addr();
        assert_eq!(get(addr, "/health").status, 200);
        // `shutdown` joins the accept thread; run it aside so a server that never stops fails the test instead of
        // hanging the suite.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            srv.shutdown();
            let _ = done_tx.send(());
        });
        done_rx.recv_timeout(Duration::from_secs(3)).expect("shutdown must return");
        assert!(TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_err(), "the listener must be gone");
    }

    #[test]
    fn port_zero_yields_a_real_port() {
        let srv = start(test_cfg(), true, quick_engine());
        assert_ne!(srv.local_addr().port(), 0);
        assert!(srv.local_addr().ip().is_loopback());
        srv.shutdown();
    }

    #[test]
    fn default_config_binds_loopback_only() {
        assert!(ServerConfig::default().bind.ip().is_loopback());
    }

    // ---- build_info ----

    #[test]
    fn build_info_is_erisinky_plus_twelve_chars_of_the_commit() {
        assert_eq!(build_info_from(Some("0123456789abcdef0123")), "erisinky-0123456789ab");
        assert_eq!(build_info_from(Some("abc")), "erisinky-abc");
        assert_eq!(build_info_from(Some("0123456789ab")), "erisinky-0123456789ab");
        assert_eq!(build_info_from(None), "erisinky-unknown");
        assert_eq!(build_info_from(Some("")), "erisinky-unknown");
        assert_eq!(build_info_from(Some("ééééééééééééééé")), "erisinky-éééééééééééé", "12 characters, not 12 bytes");
    }

    #[test]
    fn props_escapes_strings() {
        let st = Arc::new(StaticState::new("a\"b\\c", 8, "x\ny"));
        st.set_loaded(true);
        let srv = spawn(test_cfg(), st, quick_engine()).unwrap();
        let r = get(srv.local_addr(), "/props");
        assert!(r.body.contains(r#""model":"a\"b\\c""#), "{}", r.body);
        assert!(r.body.contains(r#""effort":"x\ny""#), "{}", r.body);
        srv.shutdown();
    }

    // ---- Gate ----

    #[test]
    fn gate_counts_permits_and_drop_returns_them() {
        let g = Gate::new(2);
        let a = g.try_acquire().unwrap();
        let _b = g.try_acquire().unwrap();
        assert!(g.try_acquire().is_none());
        drop(a);
        assert!(g.try_acquire().is_some());
    }

    #[test]
    fn gate_acquire_timeout_waits_for_a_release_and_gives_up_otherwise() {
        let g = Gate::new(1);
        let held = g.try_acquire().unwrap();
        let t0 = Instant::now();
        assert!(g.acquire_timeout(Duration::from_millis(100)).is_none());
        assert!(t0.elapsed() >= Duration::from_millis(90));
        let g2 = g.clone();
        let waiter = thread::spawn(move || g2.acquire_timeout(Duration::from_secs(3)).is_some());
        thread::sleep(Duration::from_millis(100));
        drop(held);
        assert!(waiter.join().unwrap());
    }

    #[test]
    fn loaded_flag_is_the_only_thing_set_loaded_changes() {
        let st = StaticState::new("m", 1, "e");
        assert!(!st.loaded.load(Ordering::SeqCst));
        st.set_loaded(true);
        assert!(st.loaded.load(Ordering::SeqCst));
    }
}
