//! The HTTP layer of `serve-openai`: std-only, one accept thread and one thread per connection (the shape of
//! `webui.rs`'s listener), bound to loopback by default.
//!
//! Three routes are answered on the connection thread from `StaticState` alone and never touch the engine, the job
//! queue or any lock the engine holds: `GET /health`, `GET /v1/models`, `GET /props`. The supervisor's health probe
//! (2 s timeout) and the keepalive's (`curl --max-time 5`, reap after repeated failures) therefore keep answering
//! while the engine thread is deep in a prefill. `/health` also reports the queue depth, whether the engine is busy,
//! the age of its last sign of life, the committed length and the prefix counters; all of it is read from numbers the
//! engine thread writes (`Gauges`: atomics, and the counters as one snapshot behind a mutex held for a copy), so the
//! answer never waits for the engine. The queue depth leaves out a job whose client has gone. `POST /v1/chat/completions` is the one route that reaches the
//! engine, through a FIFO queue:
//! - after a request parses, its connection thread renders and tokenizes the prompt (`PromptTokens`, one read-only
//!   `Arc<Tokenizer>` shared by every connection) and checks that prompt plus `max_tokens` fits the context
//!   (`guard.rs`; with no `max_tokens` the budget is the server default lowered to the room left, and only a prompt
//!   with no room is refused); a request that does not fit is answered `400 context_length_exceeded` there, before any `200`
//!   or SSE header, and is never queued;
//! - then it admits a `Job` (the request and its token ids) to the queue (503 with `Retry-After` when the
//!   queue is full) and then waits on the job's event channel;
//! - one engine thread, started by `spawn_with`, owns the engine and runs the jobs one at a time in arrival
//!   order (`EngineApi` explains the contract); a job whose client has already gone is skipped;
//! - a streaming request gets `200` and `text/event-stream` as soon as it is admitted, before the job reaches the
//!   head of the queue (qwen-code's 120 s timeout covers only the wait for headers), then `: ping` comments while
//!   nothing else is written, then the chunks of `sse.rs`; a plain request gets one JSON body when the job ends;
//! - a client that goes away cancels its job: a failed write sets the job's cancel flag, and so does a closed
//!   socket noticed by the periodic peek; the engine checks the flag before every prefill chunk and every token.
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
//! - parsing a body to `JVal` expands it many times over, and rendering and tokenizing it takes CPU the engine thread
//!   also wants, so at most `max_parses` of the parse-render-tokenize step run at once.

use super::engine_api::{EngineApi, EngineStats, GenSummary, JobSink};
use super::guard::{Prompt, PromptTokens};
use super::parse::{json_string, Delta};
use super::reqlog::{unserved_line, Outcome};
use super::request::{parse_chat_request, ApiError, ChatRequest, IgnoredFields, MAX_BODY_BYTES};
use super::sse::{self, Accum, ChunkMeta, Usage};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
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
    /// Quiet time on a stream before a `: ping` comment is written (10 s). It keeps the connection and any proxy
    /// timer alive while the job waits in the queue or prefills, and it makes a client that left show up as a failed
    /// write even when the periodic peek (`disconnect_poll`) cannot see it. Well under qwen-code's 120 s.
    pub ping_interval: Duration,
    /// How often a connection thread that is waiting for its job checks whether the client's socket has closed
    /// (250 ms). A peek, not a read: it costs a syscall per tick per waiting connection. A client that half-closes
    /// its send side after the request (no real HTTP client does) is treated as gone.
    pub disconnect_poll: Duration,
    /// Most jobs admitted at once, the running one included (16). A job beyond it is answered 503 with
    /// `Retry-After: 5` before any header is written. A queued stream holds its connection thread, so this must stay
    /// well under `max_connections` (64) or queued streams would crowd out `/health`: at the default, a full queue
    /// leaves 48 connections for probes and new requests. qwen-code keeps one request in flight per session, so 16 is
    /// several sessions deep.
    pub max_queue: usize,
    /// The output budget for a request that names none (16384, the battery's `max_output_tokens`; qwen-code's own
    /// default is min(model limit, 8K)). The budget such a request gets is `min(this, room left in the context after
    /// the prompt)`; only a prompt with no room at all is refused (`guard.rs`). A budget the client names is checked
    /// as it stands. The engine gets the result as `Prompt::max_tokens`, so it must also be the cap the engine
    /// generates under. It counts thinking tokens.
    pub default_max_tokens: usize,
    /// How often an idle engine thread marks itself alive (1 s), so `/health`'s `engine_heartbeat_age_ms` stays small
    /// while the engine waits for work. A running job marks it on every delta and on every cancel check (before each
    /// prefill chunk and each token); only a single chunk or token that takes this long, or a hung engine, lets the
    /// age grow.
    pub heartbeat_interval: Duration,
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
            ping_interval: Duration::from_secs(10),
            disconnect_poll: Duration::from_millis(250),
            max_queue: 16,
            default_max_tokens: 16384,
            heartbeat_interval: Duration::from_secs(1),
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
    born: Instant,
    gauges: Gauges,
    /// Bit per ignored request field already warned about (`Ignored`).
    warned: AtomicU64,
    /// Where the server's own request lines go (`reqlog`): requests it refused before queueing and jobs it skipped.
    /// The engine writes the lines of the requests it served. Stderr as `[inkling] <line>` unless replaced.
    log: Box<dyn Fn(&str) + Send + Sync>,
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
            born: Instant::now(),
            gauges: Gauges::default(),
            warned: AtomicU64::new(0),
            log: Box::new(|l| eprintln!("[inkling] {l}")),
        }
    }

    /// Send the server's request lines to `log` instead of stderr.
    pub fn with_log(mut self, log: impl Fn(&str) + Send + Sync + 'static) -> Self {
        self.log = Box::new(log);
        self
    }

    /// Say once per process, for each field, that a request carried one the server reads and does not apply. The
    /// request is served as if the field were absent; the line is for the person reading the log.
    fn warn_ignored(&self, ig: &IgnoredFields) {
        let first = |bit: u64, line: String| {
            if self.warned.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
                (self.log)(&line);
            }
        };
        if ig.stop {
            first(1, "WARN a request carries \"stop\"; it is ignored (a turn ends on the model's own end token). Said once.".to_string());
        }
        if let Some(tc) = &ig.tool_choice {
            first(2, format!("WARN a request carries tool_choice {tc:?}; it is ignored (tools are always chosen by the model, as with \"auto\"). Said once."));
        }
    }

    /// Write one request line for a request that never reached the engine (`reqlog::unserved_line`).
    fn note_unserved(&self, outcome: Outcome, status: Option<u16>, prompt_tokens: Option<usize>) {
        (self.log)(&unserved_line(outcome, status, prompt_tokens));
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

/// Numbers `/health` reports. The engine thread writes them, the connection threads read them, and nothing on that
/// path waits on the engine: the counters are one `EngineStats` snapshot behind a mutex that is held for a copy and
/// never across engine work, so a reader sees one publish and never a mix of two (bead v1fg).
#[derive(Default)]
struct Gauges {
    /// Milliseconds since `StaticState::born` at the engine thread's last sign of life.
    heartbeat_ms: AtomicU64,
    busy: AtomicBool,
    engine: Mutex<EngineStats>,
}

impl StaticState {
    fn now_ms(&self) -> u64 {
        self.born.elapsed().as_millis() as u64
    }

    /// The engine thread is alive.
    fn tick(&self) {
        self.gauges.heartbeat_ms.store(self.now_ms(), Ordering::Relaxed);
    }

    fn set_busy(&self, busy: bool) {
        self.gauges.busy.store(busy, Ordering::Relaxed);
    }

    /// Replace the counters with the engine's, all at once.
    fn publish(&self, s: EngineStats) {
        *self.gauges.engine.lock().unwrap_or_else(|e| e.into_inner()) = s;
    }

    /// The counters as of the last `publish`: one snapshot.
    fn engine_stats(&self) -> EngineStats {
        *self.gauges.engine.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The body of `GET /health` once the model is loaded. The counters come from one snapshot under a mutex that is held
    /// for a copy only, never across engine work, so this never waits on the engine. `queue_depth` is the jobs waiting behind the running one.
    /// `engine_heartbeat_age_ms` is the time since the engine thread last showed life (an idle thread every
    /// `heartbeat_interval`, a running job on every delta and cancel check): it grows when the engine hangs, and
    /// `engine_busy` says whether a job is running. The counters are the prefix cache's (`prefix::PrefixStats`), the park counters and the store's bytes and entries (gj36.3.1) among them, and the pinned head's counters, tokens and
    /// bytes (bead eza3; its bytes are outside `parked_bytes`).
    fn health_json(&self, queue_depth: usize) -> String {
        let g = &self.gauges;
        let e = self.engine_stats();
        let age = self.now_ms().saturating_sub(g.heartbeat_ms.load(Ordering::Relaxed));
        format!(
            r#"{{"status":"ok","queue_depth":{queue_depth},"engine_busy":{},"engine_heartbeat_age_ms":{age},"committed_tokens":{},"requests":{},"rollbacks":{},"exact_restores":{},"full_reprefills":{},"parks":{},"swaps":{},"evictions":{},"park_skips":{},"parked_bytes":{},"parked_entries":{},"pins":{},"pin_restores":{},"pin_tokens":{},"pin_bytes":{},"malformed_tool_calls":{},"cancelled_prefills":{}}}"#,
            g.busy.load(Ordering::Relaxed),
            e.committed_tokens,
            e.requests,
            e.rollbacks,
            e.exact_restores,
            e.full_reprefills,
            e.parks,
            e.swaps,
            e.evictions,
            e.park_skips,
            e.parked_bytes,
            e.parked_entries,
            e.pins,
            e.pin_restores,
            e.pin_tokens,
            e.pin_bytes,
            e.malformed_tool_calls,
            e.cancelled_prefills,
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
    queue: Arc<JobQueue>,
    parse_gate: Arc<Gate>,
    prompts: Arc<dyn PromptTokens>,
}

// ------------------------------------------------------------------------------------------ job queue

/// What the engine thread tells a job's connection thread.
enum Event {
    Delta(Delta),
    Done(GenSummary),
    Failed(ApiError),
}

struct Job {
    req: ChatRequest,
    /// The request's prompt as token ids, with the output budget it was checked against.
    prompt: Prompt,
    /// Set by the connection thread when the client is gone; read by the engine through `JobSink::cancelled`.
    cancel: Arc<AtomicBool>,
    /// True while the job counts in `JobQueue::waiting_n` (`/health` `queue_depth`): set by `admit`, cleared by
    /// whichever comes first of the engine taking the job and its client leaving (`JobQueue::uncount`).
    counted: Arc<AtomicBool>,
    tx: Sender<Event>,
}

#[derive(Debug, PartialEq, Eq)]
enum Refused {
    Full,
    Closed,
}

struct QueueState {
    waiting: VecDeque<Job>,
    /// Jobs admitted and not yet finished: the waiting ones plus the one running.
    active: usize,
    closed: bool,
}

/// The FIFO of jobs between the connection threads and the engine thread. `active` is counted under the same lock
/// as the deque, so the bound holds exactly even while the engine thread is between jobs.
struct JobQueue {
    state: Mutex<QueueState>,
    wake: Condvar,
    cap: usize,
    /// The waiting jobs whose client is still there, for `/health`, which must not take the queue lock. A job whose
    /// client left while it waited drops out at once (`uncount`) though it stays in `state.waiting` until the engine
    /// thread dequeues and skips it (bead v1fg).
    waiting_n: AtomicUsize,
}

impl JobQueue {
    fn new(cap: usize) -> Arc<JobQueue> {
        Arc::new(JobQueue { state: Mutex::new(QueueState { waiting: VecDeque::new(), active: 0, closed: false }), wake: Condvar::new(), cap: cap.max(1), waiting_n: AtomicUsize::new(0) })
    }

    fn admit(&self, job: Job) -> Result<(), Refused> {
        let mut st = self.state.lock().unwrap();
        if st.closed {
            return Err(Refused::Closed);
        }
        if st.active >= self.cap {
            return Err(Refused::Full);
        }
        st.active += 1;
        job.counted.store(true, Ordering::SeqCst);
        st.waiting.push_back(job);
        self.waiting_n.fetch_add(1, Ordering::Relaxed);
        drop(st);
        self.wake.notify_one();
        Ok(())
    }

    /// The oldest waiting job, blocking until there is one. `None` once the queue is closed. While it waits it calls
    /// `idle` every `interval`, which is how an idle engine thread shows it is alive.
    fn next(&self, interval: Duration, idle: &dyn Fn()) -> Option<Job> {
        let mut st = self.state.lock().unwrap();
        loop {
            if st.closed {
                return None;
            }
            if let Some(job) = st.waiting.pop_front() {
                self.uncount(&job.counted);
                return Some(job);
            }
            let (guard, res) = self.wake.wait_timeout(st, interval).unwrap();
            st = guard;
            if res.timed_out() {
                idle();
            }
        }
    }

    /// The job `next` returned is over (finished, failed or skipped): its slot comes back.
    fn finished(&self) {
        let mut st = self.state.lock().unwrap();
        st.active = st.active.saturating_sub(1);
    }

    /// Refuse new jobs and drop the waiting ones; their connection threads see the channel close and end their
    /// replies. The running job is left to finish.
    fn close(&self) {
        let dropped = {
            let mut st = self.state.lock().unwrap();
            st.closed = true;
            st.active = st.active.saturating_sub(st.waiting.len());
            std::mem::take(&mut st.waiting)
        };
        for job in &dropped {
            self.uncount(&job.counted);
        }
        self.wake.notify_all();
        drop(dropped);
    }

    /// Take a job out of `waiting_n`, once however many callers race for it.
    fn uncount(&self, counted: &AtomicBool) {
        if counted.swap(false, Ordering::SeqCst) {
            self.waiting_n.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Every job in the deque, a departed client's included.
    fn waiting(&self) -> usize {
        self.state.lock().unwrap().waiting.len()
    }

    /// The waiting jobs whose client is still there, from the atomic: no lock.
    fn waiting_hint(&self) -> usize {
        self.waiting_n.load(Ordering::Relaxed)
    }
}

/// The engine's view of one job: deltas go down the job's channel; `cancelled` reads the flag.
struct ChannelSink<'a> {
    cancel: &'a AtomicBool,
    tx: &'a Sender<Event>,
    state: &'a StaticState,
}

impl JobSink for ChannelSink<'_> {
    /// The engine asks this between prefill chunks and before each token, so it is also the heartbeat of a long prefill.
    fn cancelled(&self) -> bool {
        self.state.tick();
        self.cancel.load(Ordering::SeqCst)
    }

    fn delta(&mut self, d: Delta) {
        self.state.tick();
        // A closed channel means the connection thread is gone, whatever the flag says.
        if self.tx.send(Event::Delta(d)).is_err() {
            self.cancel.store(true, Ordering::SeqCst);
        }
    }
}

/// The engine thread: build the engine here (it may not be `Send`), then run jobs in arrival order until the queue
/// closes. A job whose client left while it waited is skipped without touching the engine.
fn engine_main(queue: Arc<JobQueue>, state: Arc<StaticState>, interval: Duration, make_engine: impl FnOnce() -> Box<dyn EngineApi>) {
    let mut engine = make_engine();
    state.tick();
    state.publish(engine.stats());
    while let Some(job) = queue.next(interval, &|| state.tick()) {
        let Job { req, prompt, cancel, tx, counted: _ } = job;
        if cancel.load(Ordering::SeqCst) {
            state.note_unserved(Outcome::Skipped, None, Some(prompt.ids.len()));
        } else {
            state.tick();
            state.set_busy(true);
            let result = engine.generate(&req, &prompt, &mut ChannelSink { cancel: &cancel, tx: &tx, state: &state });
            state.set_busy(false);
            state.tick();
            state.publish(engine.stats());
            drop((req, prompt));
            let _ = tx.send(match result {
                Ok(summary) => Event::Done(summary),
                Err(e) => Event::Failed(e),
            });
        }
        drop(tx); // the connection thread sees the channel close, and never holds a finished job's resources
        queue.finished();
    }
}

/// A running server. Dropping it stops the accept thread; `shutdown` also waits for it. Connections already
/// being served finish on their own threads.
pub struct Server {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    parse_gate: Arc<Gate>,
    queue: Arc<JobQueue>,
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

    /// Jobs waiting behind the running one.
    pub fn queued(&self) -> usize {
        self.queue.waiting()
    }

    fn signal_stop(&self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            // The accept thread is blocked in accept(); a connection to ourselves wakes it to see the flag.
            let wake = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), self.addr.port());
            let _ = TcpStream::connect_timeout(&wake, Duration::from_secs(1));
            self.queue.close();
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

/// Bind and start serving with an engine that is `Send`. See `spawn_with` for one that is not. `prompts` renders and
/// tokenizes on the connection threads; with the real model it is the one `Arc<Tokenizer>` the engine thread's
/// `Session`s borrow too.
pub fn spawn<E: EngineApi + Send + 'static>(
    cfg: ServerConfig,
    state: Arc<StaticState>,
    prompts: Arc<dyn PromptTokens>,
    engine: E,
) -> std::io::Result<Server> {
    spawn_with(cfg, state, prompts, move || Box::new(engine))
}

/// Bind and start serving. `make_engine` runs on the engine thread, which then owns what it returned for good:
/// `Engine`, `Tokenizer` and `Session` hold Metal objects, so they are built there and never cross threads. The
/// closure is the place to load the model and then call `StaticState::set_loaded(true)`; until it does, `/health`
/// answers 503 and the chat route says the model is not loaded. Returns once the listener is bound, so
/// `local_addr()` is connectable at once.
pub fn spawn_with<F>(
    cfg: ServerConfig,
    state: Arc<StaticState>,
    prompts: Arc<dyn PromptTokens>,
    make_engine: F,
) -> std::io::Result<Server>
where
    F: FnOnce() -> Box<dyn EngineApi> + Send + 'static,
{
    let listener = TcpListener::bind(cfg.bind)?;
    let addr = listener.local_addr()?;
    let stop = Arc::new(AtomicBool::new(false));
    let conns = Gate::new(cfg.max_connections.max(1));
    let parse_gate = Gate::new(cfg.max_parses.max(1));
    let queue = JobQueue::new(cfg.max_queue);
    let engine_queue = queue.clone();
    let engine_state = state.clone();
    let interval = cfg.heartbeat_interval.max(Duration::from_millis(1));
    std::thread::Builder::new().name("openai-engine".into()).spawn(move || engine_main(engine_queue, engine_state, interval, make_engine))?;
    let ctx = Arc::new(Ctx { cfg, state, queue: queue.clone(), parse_gate: parse_gate.clone(), prompts });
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
    Ok(Server { addr, stop, join: Some(join), parse_gate, queue })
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

fn write_error(stream: &mut TcpStream, status: u16, error_type: &str, message: &str, extra: &[(&str, &str)]) {
    write_response(stream, status, extra, &sse::error_object(message, error_type, None));
}

fn write_api_error(stream: &mut TcpStream, e: &ApiError) {
    write_response(stream, e.status, &[], &sse::error_json(e));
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

/// A refusal of a chat request, with its request line (a head that never arrived has no request to log).
fn refuse_with_line(stream: &mut TcpStream, ctx: &Ctx, r: Refusal) {
    if let Refusal::Reply { status, .. } = &r {
        ctx.state.note_unserved(Outcome::Refused, Some(*status), None);
    }
    reply_refusal(stream, r)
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
                write_response(stream, 200, &[], &ctx.state.health_json(ctx.queue.waiting_hint()))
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
        Err(r) => return refuse_with_line(stream, ctx, r),
    };
    if !ctx.state.is_loaded() {
        ctx.state.note_unserved(Outcome::Refused, Some(503), None);
        return write_error(stream, 503, "server_error", "model is not loaded yet", &[("Retry-After", "1")]);
    }
    if head.header_values("expect").any(|v| v.eq_ignore_ascii_case("100-continue")) {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    let body = match read_body(stream, head, len, &ctx.cfg) {
        Ok(b) => b,
        Err(r) => return refuse_with_line(stream, ctx, r),
    };
    // The permit covers parse, render and tokenize: it is gone before the engine is called, so a long generation
    // never holds one and a queue of generations cannot starve parsing. Tokenizing a full context takes real CPU
    // (the engine thread wants a core), which is why it is inside the cap and not beside it.
    let prepared = {
        let Some(_permit) = ctx.parse_gate.acquire_timeout(ctx.cfg.parse_wait) else {
            ctx.state.note_unserved(Outcome::Refused, Some(503), None);
            return write_error(stream, 503, "server_error", "too many requests are being parsed; retry", &[("Retry-After", "1")]);
        };
        parse_chat_request(&body).and_then(|req| {
            let (ids, head) = ctx.prompts.tokens_with_head(&req)?;
            Ok((req, ids, head))
        })
    };
    drop(body);
    let (req, ids, head) = match prepared {
        Ok(r) => {
            ctx.state.warn_ignored(&r.0.ignored);
            r
        }
        Err(e) => {
            ctx.state.note_unserved(Outcome::Refused, Some(e.status), None);
            return write_api_error(stream, &e);
        }
    };
    // The guard: before a single response byte, so an overflow is a 400 and not an error inside an open stream.
    let n_prompt = ids.len();
    let prompt = match Prompt::for_request(&req, ids, ctx.cfg.default_max_tokens, ctx.state.n_ctx) {
        Ok(p) => p.with_head(head),
        Err(e) => {
            ctx.state.note_unserved(Outcome::Refused, Some(e.status), Some(n_prompt));
            return write_api_error(stream, &e);
        }
    };
    let streaming = req.stream;
    let include_usage = req.stream_options.include_usage;
    let cancel = Arc::new(AtomicBool::new(false));
    let counted = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    match ctx.queue.admit(Job { req, prompt, cancel: cancel.clone(), counted: counted.clone(), tx }) {
        Ok(()) => {}
        Err(Refused::Full) => {
            ctx.state.note_unserved(Outcome::Refused, Some(503), Some(n_prompt));
            return write_error(stream, 503, "server_error", "too many requests are queued; retry later", &[("Retry-After", "5")]);
        }
        Err(Refused::Closed) => {
            ctx.state.note_unserved(Outcome::Refused, Some(503), Some(n_prompt));
            return write_error(stream, 503, "server_error", "the server is shutting down", &[]);
        }
    }
    // However this thread leaves, the job is told: a finished job ignores the flag, an unfinished one stops.
    let _cancel = CancelOnDrop { cancel, counted, queue: ctx.queue.clone() };
    if streaming {
        stream_reply(stream, ctx, &rx, include_usage)
    } else {
        plain_reply(stream, ctx, &rx)
    }
}

struct CancelOnDrop {
    cancel: Arc<AtomicBool>,
    counted: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        // a job still waiting stops counting in /health's queue_depth the moment its client leaves
        self.queue.uncount(&self.counted);
    }
}

fn gone_error() -> ApiError {
    ApiError { status: 503, error_type: "server_error", code: None, message: "the engine stopped before this request finished".into() }
}

/// Write and flush. False when the client is gone (a reset, a closed pipe, or a write that timed out).
fn put(stream: &mut TcpStream, text: &str) -> bool {
    stream.write_all(text.as_bytes()).and_then(|_| stream.flush()).is_ok()
}

/// True when the peer has closed its end (FIN seen) or the connection is dead. Peeks one byte without blocking, so
/// it consumes nothing; a pipelined byte that is still unread counts as alive.
fn peer_closed(stream: &TcpStream) -> bool {
    use std::os::fd::AsRawFd;
    let mut byte = 0u8;
    // SAFETY: `byte` is a valid one-byte buffer for the whole call and the fd belongs to `stream`.
    let n = unsafe { libc::recv(stream.as_raw_fd(), (&mut byte as *mut u8).cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
    match n {
        0 => true,
        n if n > 0 => false,
        _ => !matches!(std::io::Error::last_os_error().kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
    }
}

/// How long to wait for the next event: the poll tick, but never past the next ping.
fn wait_for_event(rx: &Receiver<Event>, wait: Duration) -> Result<Event, RecvTimeoutError> {
    rx.recv_timeout(wait.max(Duration::from_millis(1)))
}

/// A streaming reply: headers now, then whatever the job produces. Every way out of this function (a failed write,
/// a closed socket, the end of the job) returns to `chat`, whose guard sets the cancel flag.
fn stream_reply(stream: &mut TcpStream, ctx: &Ctx, rx: &Receiver<Event>, include_usage: bool) {
    if !put(stream, sse::STREAM_HEAD) {
        return;
    }
    let meta = ChunkMeta::new(&ctx.state.model);
    let mut role_sent = false;
    let mut last_write = Instant::now();
    loop {
        let until_ping = ctx.cfg.ping_interval.saturating_sub(last_write.elapsed());
        let ev = wait_for_event(rx, ctx.cfg.disconnect_poll.min(until_ping));
        let mut out = String::new();
        let mut finished = false;
        match ev {
            Ok(Event::Delta(d)) => {
                if !role_sent {
                    out.push_str(&sse::role_chunk(&meta));
                    role_sent = true;
                }
                out.push_str(&sse::delta_chunk(&meta, &d));
            }
            Ok(Event::Done(sum)) => {
                if !role_sent {
                    out.push_str(&sse::role_chunk(&meta));
                }
                out.push_str(&sse::finish_chunk(&meta, sum.finish));
                if include_usage {
                    out.push_str(&sse::usage_chunk(&meta, Usage::from(&sum)));
                }
                out.push_str(sse::DONE);
                finished = true;
            }
            Ok(Event::Failed(e)) => {
                out.push_str(&sse::error_frame(&e));
                out.push_str(sse::DONE);
                finished = true;
            }
            Err(RecvTimeoutError::Disconnected) => {
                out.push_str(&sse::error_frame(&gone_error()));
                out.push_str(sse::DONE);
                finished = true;
            }
            Err(RecvTimeoutError::Timeout) => {
                if peer_closed(stream) {
                    return;
                }
                if last_write.elapsed() >= ctx.cfg.ping_interval {
                    out.push_str(sse::PING);
                }
            }
        }
        if !out.is_empty() {
            if !put(stream, &out) {
                return;
            }
            last_write = Instant::now();
        }
        if finished {
            return;
        }
    }
}

/// A plain reply: wait for the job to end, then answer once. Nothing is written before that, so the only way to
/// learn the client left is the peek. The peek runs on a timer (`disconnect_poll`), checked after every event as well
/// as when the channel is quiet: during decode a delta arrives every few milliseconds, so a peek that waited for a
/// quiet channel would never run (gj36.2.16 C1).
fn plain_reply(stream: &mut TcpStream, ctx: &Ctx, rx: &Receiver<Event>) {
    let mut acc = Accum::default();
    let mut last_peek = Instant::now();
    loop {
        match wait_for_event(rx, ctx.cfg.disconnect_poll) {
            Ok(Event::Delta(d)) => acc.push(d),
            Ok(Event::Done(sum)) => {
                let meta = ChunkMeta::new(&ctx.state.model);
                let usage = Usage::from(&sum);
                return write_response(stream, 200, &[], &sse::completion_json(&meta, &acc, sum.finish, usage));
            }
            Ok(Event::Failed(e)) => return write_api_error(stream, &e),
            Err(RecvTimeoutError::Disconnected) => return write_api_error(stream, &gone_error()),
            Err(RecvTimeoutError::Timeout) => {}
        }
        if last_peek.elapsed() >= ctx.cfg.disconnect_poll {
            last_peek = Instant::now();
            if peer_closed(stream) {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multistream::{parse_json, JVal};
    use crate::openai::engine_api::{EngineApi, EngineStats, GenSummary, JobSink};
    use crate::openai::testing::{FakeEngine, FakeScript};
    use crate::openai::guard::ByteTokens;
    use crate::openai::parse::{Delta, FinishReason, ToolCall};
    use crate::openai::request::{ApiError, ChatRequest};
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
        spawn(cfg, state(loaded), Arc::new(ByteTokens), engine).expect("spawn on port 0")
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
        let h = parse_json(&r.body).unwrap();
        assert_eq!(h.get("status").unwrap().as_str(), Some("ok"), "the supervisor's probe needs a 2xx; the extra keys are for people: {}", r.body);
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
        let srv = spawn(test_cfg(), st.clone(), Arc::new(ByteTokens), quick_engine()).unwrap();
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
        // The only permit is free again while the engine is busy (one engine thread: a second generation cannot
        // run, but a second request still parses and queues).
        let permit = srv.parse_gate().try_acquire();
        assert!(permit.is_some(), "the parse permit must not be held across generate");
        drop(permit);
        let b = thread::spawn(move || exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(10)));
        wait_for("second request to queue", || srv.queued() == 1);
        engine.release();
        assert_eq!(a.join().unwrap().status, 200);
        assert_eq!(b.join().unwrap().status, 200);
        srv.shutdown();
    }

    // ---- the chat route's own answers ----

    #[test]
    fn chat_route_answers_for_unloaded_bad_json_and_both_reply_kinds() {
        let st = state(false);
        let srv = spawn(test_cfg(), st.clone(), Arc::new(ByteTokens), quick_engine()).unwrap();
        let addr = srv.local_addr();
        let r = exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(1));
        assert_eq!(r.status, 503, "not loaded: {}", r.head);
        st.set_loaded(true);
        let r = exchange(addr, &post_chat_raw("{not json"), Duration::from_secs(1));
        assert_eq!(r.status, 400);
        assert!(r.body.contains("invalid_request_error"), "{}", r.body);
        let r = exchange(addr, &post_chat_raw(r#"{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}"#), Duration::from_secs(2));
        assert_eq!(r.status, 200, "{}", r.head);
        assert!(r.head.contains("Content-Type: text/event-stream"), "{}", r.head);
        assert!(r.body.ends_with("data: [DONE]\n\n"), "{}", r.body);
        let r = exchange(addr, &post_chat_raw(VALID_BODY), Duration::from_secs(1));
        assert_eq!(r.status, 200);
        assert!(r.head.contains("Content-Type: application/json"), "{}", r.head);
        let v = parse_json(&r.body).unwrap();
        assert_eq!(v.get("object").unwrap().as_str(), Some("chat.completion"));
        assert_eq!(v.get("model").unwrap().as_str(), Some("inkling-test"));
        srv.shutdown();
    }

    // ---- SSE, queue and cancel (bead gj36.2.11) ----

    #[derive(Debug, PartialEq)]
    enum Frame {
        Ping,
        Data(String),
        Done,
    }

    /// A streaming client: sends the request, reads the head, then yields frames as they arrive.
    struct Sse {
        s: TcpStream,
        buf: Vec<u8>,
        status: u16,
        head: String,
        headers_after: Duration,
    }

    fn open_stream(addr: SocketAddr, body: &str, max_wait: Duration) -> Sse {
        let start = Instant::now();
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(&post_chat_raw(body)).unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let end = loop {
            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break p;
            }
            let left = max_wait.checked_sub(start.elapsed()).unwrap_or(Duration::ZERO);
            assert!(!left.is_zero(), "no response head within {max_wait:?}; got {:?}", String::from_utf8_lossy(&buf));
            let _ = s.set_read_timeout(Some(left));
            match s.read(&mut chunk) {
                Ok(0) => panic!("closed before the head: {:?}", String::from_utf8_lossy(&buf)),
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(e) => panic!("no response head within {max_wait:?}: {e}; got {:?}", String::from_utf8_lossy(&buf)),
            }
        };
        let headers_after = start.elapsed();
        let head = String::from_utf8_lossy(&buf[..end]).to_string();
        let status = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse().ok()).unwrap();
        let rest = buf[end + 4..].to_vec();
        Sse { s, buf: rest, status, head, headers_after }
    }

    impl Sse {
        /// The next frame, `None` at EOF. Panics when nothing arrives within `max_wait`.
        fn next(&mut self, max_wait: Duration) -> Option<Frame> {
            let start = Instant::now();
            loop {
                if let Some(p) = self.buf.windows(2).position(|w| w == b"\n\n") {
                    let raw: Vec<u8> = self.buf.drain(..p + 2).collect();
                    let text = String::from_utf8(raw).unwrap();
                    let text = text.trim_end_matches('\n');
                    return Some(if text == ": ping" {
                        Frame::Ping
                    } else if text == "data: [DONE]" {
                        Frame::Done
                    } else if let Some(j) = text.strip_prefix("data: ") {
                        Frame::Data(j.to_string())
                    } else {
                        panic!("unknown frame {text:?}")
                    });
                }
                let left = max_wait.checked_sub(start.elapsed()).unwrap_or(Duration::ZERO);
                assert!(!left.is_zero(), "no frame within {max_wait:?}; buffered {:?}", String::from_utf8_lossy(&self.buf));
                let _ = self.s.set_read_timeout(Some(left));
                let mut chunk = [0u8; 4096];
                match self.s.read(&mut chunk) {
                    Ok(0) => return None,
                    Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                    Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                        panic!("no frame within {max_wait:?}; buffered {:?}", String::from_utf8_lossy(&self.buf))
                    }
                    Err(_) => return None,
                }
            }
        }

        /// Every frame to EOF.
        fn all(&mut self, max_wait: Duration) -> Vec<Frame> {
            let mut v = Vec::new();
            while let Some(f) = self.next(max_wait) {
                v.push(f);
            }
            v
        }
    }

    fn stream_body(label: &str, include_usage: bool) -> String {
        let opts = if include_usage { r#","stream_options":{"include_usage":true}"# } else { "" };
        format!(r#"{{"model":"m","stream":true{opts},"messages":[{{"role":"user","content":"{label}"}}]}}"#)
    }

    fn plain_body(label: &str) -> String {
        format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{label}"}}]}}"#)
    }

    fn data_json(f: &Frame) -> JVal {
        match f {
            Frame::Data(j) => parse_json(j).unwrap_or_else(|e| panic!("{e}: {j}")),
            other => panic!("not a data frame: {other:?}"),
        }
    }

    fn delta_of(v: &JVal) -> &JVal {
        v.get("choices").unwrap().as_arr().unwrap()[0].get("delta").unwrap()
    }

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn jobs_run_one_at_a_time_in_arrival_order() {
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(2, Duration::ZERO).with_prefill(secs(1))); // A holds the engine
        let srv = start(test_cfg(), true, engine.clone());
        let addr = srv.local_addr();
        let go = move |label: &'static str| thread::spawn(move || exchange(addr, &post_chat_raw(&plain_body(label)), secs(20)));
        let a = go("A");
        wait_for("A to run", || engine.entered() == 1);
        let b = go("B");
        wait_for("B to queue", || srv.queued() == 1);
        let c = go("C");
        wait_for("C to queue", || srv.queued() == 2);
        for h in [a, b, c] {
            assert_eq!(h.join().unwrap().status, 200);
        }
        assert_eq!(engine.started_order(), ["A", "B", "C"]);
        assert_eq!(engine.ended_order(), ["A", "B", "C"]);
        assert_eq!(engine.max_concurrent(), 1, "two generations ran at once");
        srv.shutdown();
    }

    #[test]
    fn a_queued_stream_gets_headers_within_1s_and_two_pings_while_a_long_generation_runs() {
        let mut cfg = test_cfg();
        cfg.ping_interval = ms(100);
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        // 50 tokens, 50 ms apart: A holds the slot for about 2.5 s, 25 ping intervals.
        engine.push_script(FakeScript::tokens(50, ms(50)));
        let srv = start(cfg, true, engine.clone());
        let addr = srv.local_addr();
        let mut a = open_stream(addr, &stream_body("A", false), secs(2));
        wait_for("A to run", || engine.entered() == 1);

        let mut b = open_stream(addr, &stream_body("B", false), secs(5));
        assert_eq!(b.status, 200, "{}", b.head);
        assert!(b.head.contains("Content-Type: text/event-stream"), "{}", b.head);
        assert!(b.headers_after < secs(1), "headers after {:?}", b.headers_after);
        assert_eq!(engine.entered(), 1, "B must still be queued");

        let mut pings = 0;
        let first_data = loop {
            match b.next(secs(40)) {
                Some(Frame::Ping) => pings += 1,
                Some(f @ Frame::Data(_)) => break f,
                other => panic!("unexpected {other:?} after {pings} pings"),
            }
        };
        assert!(pings >= 2, "only {pings} pings before B's first data frame");
        assert_eq!(data_json(&first_data).get("object").unwrap().as_str(), Some("chat.completion.chunk"));
        assert_eq!(engine.started_order(), ["A", "B"]);
        assert_eq!(a.all(secs(10)).last(), Some(&Frame::Done));
        srv.shutdown();
    }

    #[test]
    fn pings_flow_while_the_engine_prefills() {
        let mut cfg = test_cfg();
        cfg.ping_interval = ms(100);
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(1, Duration::ZERO).with_prefill(ms(1500)));
        let srv = start(cfg, true, engine.clone());
        let mut c = open_stream(srv.local_addr(), &stream_body("A", false), secs(2));
        assert!(c.headers_after < secs(1), "headers after {:?}", c.headers_after);
        let mut pings = 0;
        loop {
            match c.next(secs(10)) {
                Some(Frame::Ping) => pings += 1,
                Some(Frame::Data(_)) => break,
                other => panic!("unexpected {other:?} after {pings} pings"),
            }
        }
        assert!(pings >= 3, "only {pings} pings during a 1.5 s prefill at 100 ms");
        srv.shutdown();
    }

    #[test]
    fn stream_chunks_are_chat_completion_chunks_ending_in_done() {
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        let tool = ToolCall { index: 0, id: "call_1_0".into(), name: "get_weather".into(), arguments: r#"{"city":"Paris"}"#.into() };
        engine.push_script(
            FakeScript::tokens(0, Duration::ZERO)
                .with_deltas(vec![Delta::Reasoning("think".into()), Delta::Content("Hel".into()), Delta::Content("lo".into()), Delta::ToolCall(tool)])
                .with_finish(FinishReason::ToolCalls),
        );
        let srv = start(test_cfg(), true, engine.clone());
        let mut c = open_stream(srv.local_addr(), &stream_body("A", false), secs(2));
        assert_eq!(c.status, 200);
        let frames = c.all(secs(5));
        assert_eq!(frames.last(), Some(&Frame::Done), "{frames:?}");
        let data: Vec<JVal> = frames[..frames.len() - 1].iter().filter(|f| **f != Frame::Ping).map(data_json).collect();
        assert_eq!(data.len(), 6, "role, 4 deltas, finish: {frames:?}");
        let id = data[0].get("id").unwrap().as_str().unwrap().to_string();
        assert!(id.starts_with("chatcmpl-"));
        for v in &data {
            assert_eq!(v.get("object").unwrap().as_str(), Some("chat.completion.chunk"));
            assert_eq!(v.get("id").unwrap().as_str(), Some(id.as_str()));
            assert_eq!(v.get("model").unwrap().as_str(), Some("inkling-test"));
            assert!(v.get("created").unwrap().as_u64().unwrap() > 1_600_000_000);
            assert!(v.get("usage").is_none(), "usage only when asked for");
            assert_eq!(v.get("choices").unwrap().as_arr().unwrap()[0].get("index").unwrap().as_u64(), Some(0));
        }
        assert_eq!(delta_of(&data[0]).get("role").unwrap().as_str(), Some("assistant"));
        assert_eq!(delta_of(&data[1]).get("reasoning_content").unwrap().as_str(), Some("think"));
        assert_eq!(delta_of(&data[2]).get("content").unwrap().as_str(), Some("Hel"));
        assert_eq!(delta_of(&data[3]).get("content").unwrap().as_str(), Some("lo"));
        let call = &delta_of(&data[4]).get("tool_calls").unwrap().as_arr().unwrap()[0];
        assert_eq!(call.get("index").unwrap().as_u64(), Some(0));
        assert_eq!(call.get("id").unwrap().as_str(), Some("call_1_0"));
        assert_eq!(call.get("type").unwrap().as_str(), Some("function"));
        assert_eq!(call.get("function").unwrap().get("name").unwrap().as_str(), Some("get_weather"));
        assert_eq!(call.get("function").unwrap().get("arguments").unwrap().as_str(), Some(r#"{"city":"Paris"}"#));
        let fin = data[5].get("choices").unwrap().as_arr().unwrap()[0].clone();
        assert_eq!(fin.get("finish_reason").unwrap().as_str(), Some("tool_calls"));
        for v in &data[..5] {
            assert!(matches!(v.get("choices").unwrap().as_arr().unwrap()[0].get("finish_reason"), Some(JVal::Null)));
        }
        srv.shutdown();
    }

    #[test]
    fn usage_chunk_comes_last_before_done_only_when_asked_for() {
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(3, Duration::ZERO));
        engine.push_script(FakeScript::tokens(3, Duration::ZERO));
        let srv = start(test_cfg(), true, engine.clone());
        let addr = srv.local_addr();

        let frames = open_stream(addr, &stream_body("A", true), secs(2)).all(secs(5));
        assert_eq!(frames.last(), Some(&Frame::Done));
        let usage = data_json(&frames[frames.len() - 2]);
        assert_eq!(usage.get("choices").unwrap().as_arr().unwrap().len(), 0, "{frames:?}");
        let u = usage.get("usage").unwrap();
        assert_eq!(u.get("prompt_tokens").unwrap().as_u64(), Some(7));
        assert_eq!(u.get("completion_tokens").unwrap().as_u64(), Some(3));
        assert_eq!(u.get("total_tokens").unwrap().as_u64(), Some(10));
        let finish = data_json(&frames[frames.len() - 3]);
        assert_eq!(finish.get("choices").unwrap().as_arr().unwrap()[0].get("finish_reason").unwrap().as_str(), Some("stop"));

        let frames = open_stream(addr, &stream_body("B", false), secs(2)).all(secs(5));
        assert_eq!(frames.last(), Some(&Frame::Done));
        let last = data_json(&frames[frames.len() - 2]);
        assert!(last.get("usage").is_none(), "{frames:?}");
        assert_eq!(last.get("choices").unwrap().as_arr().unwrap()[0].get("finish_reason").unwrap().as_str(), Some("stop"));
        srv.shutdown();
    }

    #[test]
    fn a_stream_that_is_cut_by_the_token_limit_says_length() {
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(2, Duration::ZERO).with_finish(FinishReason::Length));
        let srv = start(test_cfg(), true, engine);
        let frames = open_stream(srv.local_addr(), &stream_body("A", false), secs(2)).all(secs(5));
        let finish = data_json(&frames[frames.len() - 2]);
        assert_eq!(finish.get("choices").unwrap().as_arr().unwrap()[0].get("finish_reason").unwrap().as_str(), Some("length"));
        srv.shutdown();
    }

    #[test]
    fn closing_the_client_stops_the_engine_within_a_few_tokens_and_the_next_job_runs() {
        let mut cfg = test_cfg();
        cfg.disconnect_poll = secs(3600); // only the write error may notice this one
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(400, ms(20))); // 8 s if nobody stops it
        let srv = start(cfg, true, engine.clone());
        let addr = srv.local_addr();
        let mut c = open_stream(addr, &stream_body("A", false), secs(2));
        for _ in 0..4 {
            assert!(matches!(c.next(secs(5)), Some(Frame::Data(_))));
        }
        let at_close = engine.emitted();
        drop(c);
        wait_for("the engine to stop", || engine.completed() == 1);
        let after = engine.emitted();
        assert_eq!(engine.cancelled_jobs(), 1);
        assert!(after < 400, "the engine ran to the end ({after} tokens)");
        assert!(after - at_close <= 50, "{} tokens after the client closed", after - at_close);

        let r = exchange(addr, &post_chat_raw(&plain_body("B")), secs(3));
        assert_eq!(r.status, 200, "the next job must run: {}", r.head);
        assert_eq!(engine.started_order(), ["A", "B"]);
        srv.shutdown();
    }

    #[test]
    fn a_client_that_leaves_during_prefill_cancels_the_job_without_any_write() {
        let mut cfg = test_cfg();
        cfg.disconnect_poll = ms(50);
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(5, Duration::ZERO).with_prefill(secs(60)));
        let srv = start(cfg, true, engine.clone());
        let c = open_stream(srv.local_addr(), &stream_body("A", false), secs(2));
        wait_for("prefill to start", || engine.entered() == 1);
        drop(c);
        wait_for("the job to be cancelled", || engine.completed() == 1);
        assert_eq!(engine.cancelled_jobs(), 1);
        assert_eq!(engine.emitted(), 0);
        srv.shutdown();
    }

    #[test]
    fn a_non_streaming_client_that_leaves_cancels_the_job() {
        let mut cfg = test_cfg();
        cfg.disconnect_poll = ms(50);
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(5, Duration::ZERO).with_prefill(secs(60)));
        let srv = start(cfg, true, engine.clone());
        let mut s = TcpStream::connect(srv.local_addr()).unwrap();
        s.write_all(&post_chat_raw(&plain_body("A"))).unwrap();
        wait_for("prefill to start", || engine.entered() == 1);
        drop(s);
        wait_for("the job to be cancelled", || engine.completed() == 1);
        assert_eq!(engine.cancelled_jobs(), 1);
        srv.shutdown();
    }

    #[test]
    fn a_non_streaming_client_that_leaves_during_decode_cancels_the_job() {
        // Tokens arrive every 20 ms, faster than the 50 ms poll: a peek that runs only when the channel is quiet
        // never runs, and the job decodes to the end for a client that is gone (gj36.2.16 C1).
        let mut cfg = test_cfg();
        cfg.disconnect_poll = ms(50);
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(400, ms(20))); // 8 s if nobody stops it
        let srv = start(cfg, true, engine.clone());
        let mut s = TcpStream::connect(srv.local_addr()).unwrap();
        s.write_all(&post_chat_raw(&plain_body("A"))).unwrap();
        wait_for("3 tokens to flow", || engine.emitted() >= 3);
        let at_close = engine.emitted();
        drop(s);
        wait_for("the job to be cancelled", || engine.completed() == 1);
        assert_eq!(engine.cancelled_jobs(), 1);
        let after = engine.emitted();
        assert!(after < 400, "the engine ran to the end ({after} tokens)");
        assert!(after - at_close <= 30, "{} tokens after the client closed", after - at_close);
        srv.shutdown();
    }

    #[test]
    fn a_queued_job_whose_client_left_never_reaches_the_engine() {
        let mut cfg = test_cfg();
        cfg.disconnect_poll = ms(50);
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(1, Duration::ZERO).with_prefill(secs(1))); // A
        let srv = start(cfg, true, engine.clone());
        let addr = srv.local_addr();
        let mut a = open_stream(addr, &stream_body("A", false), secs(2));
        wait_for("A to run", || engine.entered() == 1);
        let b = open_stream(addr, &stream_body("B", false), secs(2));
        wait_for("B to queue", || srv.queued() == 1);
        let mut c = open_stream(addr, &stream_body("C", false), secs(2));
        wait_for("C to queue", || srv.queued() == 2);
        drop(b);
        assert_eq!(a.all(secs(10)).last(), Some(&Frame::Done));
        assert_eq!(c.all(secs(10)).last(), Some(&Frame::Done));
        assert_eq!(engine.started_order(), ["A", "C"], "B left the queue and must not have run");
        srv.shutdown();
    }

    #[test]
    fn a_full_queue_is_503_with_retry_after_and_the_slot_comes_back() {
        let mut cfg = test_cfg();
        cfg.max_queue = 2; // the running job and one waiting
        let engine = Arc::new(FakeEngine::new(secs(60)));
        let srv = start(cfg, true, engine.clone());
        let addr = srv.local_addr();
        let a = thread::spawn(move || exchange(addr, &post_chat_raw(&plain_body("A")), secs(20)));
        wait_for("A to run", || engine.entered() == 1);
        let mut b = open_stream(addr, &stream_body("B", false), secs(2));
        assert_eq!(b.status, 200);
        wait_for("B to queue", || srv.queued() == 1);

        let t = Instant::now();
        let r = exchange(addr, &post_chat_raw(&stream_body("C", false)), secs(2));
        assert_eq!(r.status, 503, "{}", r.head);
        assert!(r.head.contains("Retry-After"), "{}", r.head);
        assert!(r.body.contains("server_error"), "{}", r.body);
        assert!(t.elapsed() < secs(1));
        let r = exchange(addr, &post_chat_raw(&plain_body("C")), secs(2));
        assert_eq!(r.status, 503, "a plain request is bounded too: {}", r.head);
        assert_eq!(get(addr, "/health").status, 200, "the static routes do not queue");

        engine.release();
        assert_eq!(a.join().unwrap().status, 200);
        assert_eq!(b.all(secs(10)).last(), Some(&Frame::Done));
        let r = exchange(addr, &post_chat_raw(&plain_body("D")), secs(5));
        assert_eq!(r.status, 200, "the slot must come back: {}", r.head);
        srv.shutdown();
    }

    #[test]
    fn default_limits_leave_room_for_the_static_routes() {
        let d = ServerConfig::default();
        assert_eq!(d.ping_interval, secs(10));
        assert_eq!(d.max_queue, 16);
        assert!(d.max_queue * 2 <= d.max_connections, "queued streams hold a connection each");
    }

    #[test]
    fn a_plain_reply_is_one_chat_completion_with_reasoning_and_usage() {
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(
            FakeScript::tokens(0, Duration::ZERO).with_deltas(vec![Delta::Reasoning("why".into()), Delta::Content("Hel".into()), Delta::Content("lo".into())]),
        );
        let srv = start(test_cfg(), true, engine);
        let r = exchange(srv.local_addr(), &post_chat_raw(&plain_body("A")), secs(3));
        assert_eq!(r.status, 200);
        assert!(r.head.contains("Content-Type: application/json"), "{}", r.head);
        assert!(r.head.contains("Content-Length"), "{}", r.head);
        let v = parse_json(&r.body).unwrap();
        assert_eq!(v.get("object").unwrap().as_str(), Some("chat.completion"));
        assert!(v.get("id").unwrap().as_str().unwrap().starts_with("chatcmpl-"));
        let ch = &v.get("choices").unwrap().as_arr().unwrap()[0];
        assert_eq!(ch.get("finish_reason").unwrap().as_str(), Some("stop"));
        let m = ch.get("message").unwrap();
        assert_eq!(m.get("role").unwrap().as_str(), Some("assistant"));
        assert_eq!(m.get("content").unwrap().as_str(), Some("Hello"));
        assert_eq!(m.get("reasoning_content").unwrap().as_str(), Some("why"));
        let u = v.get("usage").unwrap();
        assert_eq!(u.get("prompt_tokens").unwrap().as_u64(), Some(7));
        assert_eq!(u.get("completion_tokens").unwrap().as_u64(), Some(3));
        assert_eq!(u.get("total_tokens").unwrap().as_u64(), Some(10));
        srv.shutdown();
    }

    #[test]
    fn an_engine_error_is_an_http_status_when_plain_and_an_error_frame_when_streaming() {
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        let boom = ApiError { status: 500, error_type: "server_error", code: None, message: "engine exploded".into() };
        engine.push_script(FakeScript::tokens(3, Duration::ZERO).failing_after(0, boom.clone()));
        engine.push_script(FakeScript::tokens(3, Duration::ZERO).failing_after(1, boom));
        let srv = start(test_cfg(), true, engine);
        let addr = srv.local_addr();
        let r = exchange(addr, &post_chat_raw(&plain_body("A")), secs(3));
        assert_eq!(r.status, 500, "{}", r.head);
        assert!(r.body.contains("engine exploded") && r.body.contains("server_error"), "{}", r.body);

        let mut c = open_stream(addr, &stream_body("B", false), secs(2));
        assert_eq!(c.status, 200);
        let frames = c.all(secs(5));
        assert_eq!(frames.last(), Some(&Frame::Done), "{frames:?}");
        let err = data_json(&frames[frames.len() - 2]);
        assert_eq!(err.get("error").unwrap().get("message").unwrap().as_str(), Some("engine exploded"), "{frames:?}");
        assert!(frames.iter().any(|f| matches!(f, Frame::Data(j) if j.contains("t0 "))), "the token before the failure is delivered");
        srv.shutdown();
    }

    #[test]
    fn shutdown_closes_the_queue_so_a_waiting_stream_ends_and_the_running_job_finishes() {
        let engine = Arc::new(FakeEngine::new(secs(60)));
        let srv = start(test_cfg(), true, engine.clone());
        let addr = srv.local_addr();
        let mut a = open_stream(addr, &stream_body("A", false), secs(2));
        wait_for("A to run", || engine.entered() == 1);
        let mut b = open_stream(addr, &stream_body("B", false), secs(2));
        wait_for("B to queue", || srv.queued() == 1);
        srv.shutdown();
        let frames = b.all(secs(5));
        assert_eq!(frames.last(), Some(&Frame::Done), "{frames:?}");
        assert!(frames.iter().any(|f| matches!(f, Frame::Data(j) if j.contains("\"error\""))), "{frames:?}");
        engine.release();
        let frames = a.all(secs(5));
        assert_eq!(frames.last(), Some(&Frame::Done));
        assert!(frames.iter().any(|f| matches!(f, Frame::Data(j) if j.contains("fake reply"))), "{frames:?}");
        assert_eq!(engine.started_order(), ["A"], "B must never run after shutdown");
    }

    /// An engine that is not `Send`: it holds an `Rc`. It can only exist if it is built on the engine thread.
    struct LocalEngine {
        calls: std::rc::Rc<std::cell::Cell<usize>>,
        seen: Arc<Mutex<Vec<(thread::ThreadId, Option<String>)>>>,
    }

    impl EngineApi for LocalEngine {
        fn generate(&mut self, _req: &ChatRequest, _prompt: &Prompt, sink: &mut dyn JobSink) -> Result<GenSummary, ApiError> {
            self.calls.set(self.calls.get() + 1);
            let t = thread::current();
            self.seen.lock().unwrap().push((t.id(), t.name().map(str::to_string)));
            sink.delta(Delta::Content(format!("call {}", self.calls.get())));
            Ok(GenSummary { finish: FinishReason::Stop, prompt_tokens: 1, completion_tokens: 1, cached_tokens: 0 })
        }
    }

    #[test]
    fn the_engine_is_built_and_run_on_its_own_thread_and_need_not_be_send() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let st = state(false);
        let st2 = st.clone();
        let seen2 = seen.clone();
        let srv = spawn_with(test_cfg(), st.clone(), Arc::new(ByteTokens), move || {
            let e = LocalEngine { calls: std::rc::Rc::new(std::cell::Cell::new(0)), seen: seen2 };
            st2.set_loaded(true); // the factory marks the model loaded once it is built
            Box::new(e)
        })
        .unwrap();
        let addr = srv.local_addr();
        wait_for("the factory to run", || get(addr, "/health").status == 200);
        for want in ["call 1", "call 2"] {
            let r = exchange(addr, &post_chat_raw(&plain_body("A")), secs(3));
            assert_eq!(r.status, 200, "{}", r.head);
            assert!(r.body.contains(want), "{}", r.body);
        }
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].0, seen[1].0, "every job runs on one thread");
        assert_ne!(seen[0].0, thread::current().id());
        assert_eq!(seen[0].1.as_deref(), Some("openai-engine"));
        drop(seen);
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
        let srv = spawn(test_cfg(), st, Arc::new(ByteTokens), quick_engine()).unwrap();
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

    // ---- the context-length guard (bead gj36.2.12) ----

    /// The request the guard tests send: one user message, `max_tokens` when given, streaming or not.
    fn guarded_body(stream: bool, max_tokens: Option<usize>) -> String {
        let mt = max_tokens.map(|m| format!(r#","max_tokens":{m}"#)).unwrap_or_default();
        format!(r#"{{"model":"m","stream":{stream}{mt},"messages":[{{"role":"user","content":"count me"}}]}}"#)
    }

    /// What `ByteTokens` counts for `guarded_body`: the same number whatever the stream flag or `max_tokens`.
    fn guarded_len() -> usize {
        let req = parse_chat_request(guarded_body(false, None).as_bytes()).unwrap();
        ByteTokens.tokens(&req).unwrap().len()
    }

    fn start_ctx(n_ctx: usize, cfg: ServerConfig, engine: Arc<FakeEngine>) -> Server {
        let st = Arc::new(StaticState::new("inkling-test", n_ctx, "medium"));
        st.set_loaded(true);
        spawn(cfg, st, Arc::new(ByteTokens), engine).expect("spawn on port 0")
    }

    fn assert_context_error(r: &Reply) {
        assert!(r.head.starts_with("HTTP/1.1 400 "), "{}", r.head);
        assert!(r.head.contains("Content-Type: application/json"), "{}", r.head);
        let v = parse_json(&r.body).unwrap_or_else(|e| panic!("{e}: {}", r.body));
        let e = v.get("error").expect("an error object");
        assert_eq!(e.get("code").unwrap().as_str(), Some("context_length_exceeded"), "{}", r.body);
        assert_eq!(e.get("type").unwrap().as_str(), Some("invalid_request_error"), "{}", r.body);
        assert!(e.get("message").unwrap().as_str().unwrap().contains("maximum context length"), "{}", r.body);
    }

    #[test]
    fn an_overflowing_plain_request_is_a_400_and_is_never_queued() {
        let p = guarded_len();
        let engine = quick_engine();
        let srv = start_ctx(p + 100, test_cfg(), engine.clone());
        let r = exchange(srv.local_addr(), &post_chat_raw(&guarded_body(false, Some(101))), secs(2));
        assert_context_error(&r);
        assert_eq!((engine.entered(), engine.prefills(), srv.queued()), (0, 0, 0));
        srv.shutdown();
    }

    #[test]
    fn an_overflowing_stream_gets_a_400_with_no_200_header_and_no_sse_bytes_while_the_engine_is_busy() {
        let p = guarded_len();
        let engine = Arc::new(FakeEngine::new(secs(30))); // the first job holds the engine in prefill
        let srv = start_ctx(p + 100, test_cfg(), engine.clone());
        let addr = srv.local_addr();
        let mut busy = open_stream(addr, &guarded_body(true, Some(100)), secs(2));
        assert_eq!(busy.status, 200, "{}", busy.head);
        wait_for("the first job to run", || engine.entered() == 1);
        let r = exchange(addr, &post_chat_raw(&guarded_body(true, Some(101))), secs(1));
        assert_context_error(&r);
        assert!(!r.head.contains("200") && !r.head.contains("text/event-stream"), "{}", r.head);
        assert!(!r.body.contains("data:") && !r.body.contains(": ping"), "{}", r.body);
        assert!(r.elapsed < ms(900), "the refusal must not wait behind the busy engine: {:?}", r.elapsed);
        assert_eq!((engine.entered(), engine.prefills(), srv.queued()), (1, 1, 0), "only the first job ever reached the engine");
        engine.release();
        let frames = busy.all(secs(5));
        assert_eq!(frames.last(), Some(&Frame::Done));
        srv.shutdown();
    }

    #[test]
    fn a_request_exactly_at_the_limit_is_served_and_one_token_more_is_refused() {
        let p = guarded_len();
        let n_ctx = p + 64;
        let engine = quick_engine();
        let srv = start_ctx(n_ctx, test_cfg(), engine.clone());
        let addr = srv.local_addr();
        let mut ok = open_stream(addr, &guarded_body(true, Some(64)), secs(2));
        assert_eq!((ok.status, ok.head.contains("text/event-stream")), (200, true), "{}", ok.head);
        assert_eq!(ok.all(secs(5)).last(), Some(&Frame::Done));
        let r = exchange(addr, &post_chat_raw(&guarded_body(false, Some(64))), secs(2));
        assert_eq!(r.status, 200, "{}", r.body);
        let over = exchange(addr, &post_chat_raw(&guarded_body(false, Some(65))), secs(2));
        assert_context_error(&over);
        // the two accepted jobs reached the engine with the counted ids and the budget the guard checked
        let jobs = engine.jobs();
        assert_eq!(jobs.len(), 2, "the refused one never arrived");
        assert!(jobs.iter().all(|(ids, mt)| ids.len() == p && *mt == 64), "{:?}", jobs.iter().map(|(i, m)| (i.len(), *m)).collect::<Vec<_>>());
        assert_eq!(engine.prefills(), 2);
        srv.shutdown();
    }

    #[test]
    fn a_request_without_max_tokens_gets_the_server_default_lowered_to_the_room_left() {
        let p = guarded_len();
        let cfg = ServerConfig { default_max_tokens: 50, ..test_cfg() };
        // room for the whole default: the engine is told 50
        let engine = quick_engine();
        let fits = start_ctx(p + 50, cfg.clone(), engine.clone());
        let r = exchange(fits.local_addr(), &post_chat_raw(&guarded_body(false, None)), secs(2));
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(engine.jobs().iter().map(|j| j.1).collect::<Vec<_>>(), [50], "the engine is told the cap the guard assumed");
        fits.shutdown();
        // less room than the default: served, with the room as the budget
        let engine = quick_engine();
        let tight = start_ctx(p + 49, cfg.clone(), engine.clone());
        let r = exchange(tight.local_addr(), &post_chat_raw(&guarded_body(false, None)), secs(2));
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(engine.jobs().iter().map(|j| j.1).collect::<Vec<_>>(), [49]);
        tight.shutdown();
        // one token of room is enough; streaming takes the same path
        let engine = quick_engine();
        let one = start_ctx(p + 1, cfg.clone(), engine.clone());
        let mut s = open_stream(one.local_addr(), &guarded_body(true, None), secs(2));
        assert_eq!(s.status, 200, "{}", s.head);
        s.all(secs(5));
        assert_eq!(engine.jobs().iter().map(|j| j.1).collect::<Vec<_>>(), [1]);
        one.shutdown();
        // no room at all: the prompt alone does not fit, a 400 before any header and nothing queued
        let engine = quick_engine();
        let none = start_ctx(p, cfg, engine.clone());
        let r = exchange(none.local_addr(), &post_chat_raw(&guarded_body(false, None)), secs(2));
        assert_context_error(&r);
        assert!(!r.body.contains("output tokens"), "{}", r.body);
        assert_eq!(engine.entered(), 0);
        none.shutdown();
    }

    #[test]
    fn a_named_max_tokens_that_does_not_fit_is_still_a_400_and_is_never_lowered() {
        let p = guarded_len();
        let engine = quick_engine();
        let srv = start_ctx(p + 10, test_cfg(), engine.clone());
        for (body, why) in [
            (r#","max_tokens":11"#, "max_tokens"),
            (r#","max_completion_tokens":11"#, "max_completion_tokens"),
        ] {
            let b = format!(r#"{{"model":"m","stream":false{body},"messages":[{{"role":"user","content":"count me"}}]}}"#);
            let r = exchange(srv.local_addr(), &post_chat_raw(&b), secs(2));
            assert_context_error(&r);
            assert!(r.body.contains("output tokens"), "{why}: {}", r.body);
        }
        assert_eq!(engine.entered(), 0);
        let r = exchange(srv.local_addr(), &post_chat_raw(&guarded_body(false, Some(10))), secs(2));
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(engine.jobs().iter().map(|j| j.1).collect::<Vec<_>>(), [10]);
        srv.shutdown();
    }

    #[test]
    fn a_prompt_that_fills_the_whole_context_is_refused_even_with_max_tokens_zero() {
        let p = guarded_len();
        let engine = quick_engine();
        let full = start_ctx(p, test_cfg(), engine.clone());
        let r = exchange(full.local_addr(), &post_chat_raw(&guarded_body(false, Some(0))), secs(2));
        assert_context_error(&r);
        full.shutdown();
        let one_spare = start_ctx(p + 1, test_cfg(), engine.clone());
        let r = exchange(one_spare.local_addr(), &post_chat_raw(&guarded_body(false, Some(0))), secs(2));
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(engine.entered(), 1);
        one_spare.shutdown();
    }

    #[test]
    fn a_refusal_from_the_template_is_a_400_on_the_connection_thread() {
        let engine = quick_engine();
        let srv = start_ctx(131072, test_cfg(), engine.clone());
        let body = r#"{"model":"m","stream":true,"reasoning_effort":"bogus","messages":[{"role":"user","content":"x"}]}"#;
        let r = exchange(srv.local_addr(), &post_chat_raw(body), secs(2));
        assert_eq!(r.status, 400, "{}", r.head);
        assert!(!r.head.contains("text/event-stream"), "{}", r.head);
        assert!(r.body.contains("Unknown reasoning_effort"), "{}", r.body);
        assert_eq!(engine.entered(), 0);
        srv.shutdown();
    }

    #[test]
    fn the_engine_recheck_ends_an_open_stream_with_an_error_frame_and_never_prefills() {
        let p = guarded_len();
        // The server's static context is roomy; the engine's real state is not (as after a rollback or a smaller -c).
        let engine = Arc::new(FakeEngine::new(Duration::ZERO).with_context(p + 10, 0));
        let srv = start_ctx(1 << 20, test_cfg(), engine.clone());
        let mut s = open_stream(srv.local_addr(), &guarded_body(true, Some(11)), secs(2));
        assert_eq!(s.status, 200, "the connection-thread check passed, so the stream opened: {}", s.head);
        let frames = s.all(secs(5));
        assert_eq!(frames.len(), 2, "{frames:?}");
        let v = data_json(&frames[0]);
        assert_eq!(v.get("error").unwrap().get("code").unwrap().as_str(), Some("context_length_exceeded"));
        assert_eq!(frames[1], Frame::Done);
        assert_eq!((engine.entered(), engine.prefills()), (1, 0));
        // a plain request has no header out yet, so the same failure is a 400 body
        let r = exchange(srv.local_addr(), &post_chat_raw(&guarded_body(false, Some(11))), secs(2));
        assert_context_error(&r);
        assert_eq!((engine.entered(), engine.prefills()), (2, 0));
        // and the engine still serves what fits
        let r = exchange(srv.local_addr(), &post_chat_raw(&guarded_body(false, Some(10))), secs(2));
        assert_eq!(r.status, 200, "{}", r.body);
        assert_eq!(engine.prefills(), 1);
        srv.shutdown();
    }

    #[test]
    fn the_engine_recheck_counts_the_committed_tokens() {
        let p = guarded_len();
        let engine = Arc::new(FakeEngine::new(Duration::ZERO).with_context(p + 10, 5));
        let srv = start_ctx(1 << 20, test_cfg(), engine.clone());
        // 5 committed + p new + 5 out fits exactly; 6 out does not
        let r = exchange(srv.local_addr(), &post_chat_raw(&guarded_body(false, Some(5))), secs(2));
        assert_eq!(r.status, 200, "{}", r.body);
        let r = exchange(srv.local_addr(), &post_chat_raw(&guarded_body(false, Some(6))), secs(2));
        assert_context_error(&r);
        assert_eq!(engine.prefills(), 1);
        srv.shutdown();
    }

    /// Tokenizing blocks until released, to show what holds the parse permit.
    struct SlowTokens {
        entered: std::sync::atomic::AtomicUsize,
        open: Arc<(Mutex<bool>, Condvar)>,
    }

    impl PromptTokens for SlowTokens {
        fn tokens(&self, req: &ChatRequest) -> Result<Vec<u32>, ApiError> {
            self.entered.fetch_add(1, Ordering::SeqCst);
            let (lock, cv) = &*self.open;
            let mut open = lock.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
            ByteTokens.tokens(req)
        }
    }

    #[test]
    fn the_parse_permit_is_held_while_tokenizing_and_returned_after_a_refusal() {
        let p = guarded_len();
        let open = Arc::new((Mutex::new(false), Condvar::new()));
        let toks = Arc::new(SlowTokens { entered: std::sync::atomic::AtomicUsize::new(0), open: open.clone() });
        let cfg = ServerConfig { max_parses: 1, parse_wait: ms(300), ..test_cfg() };
        let st = Arc::new(StaticState::new("inkling-test", p, "medium")); // every request overflows
        st.set_loaded(true);
        let srv = spawn(cfg, st, toks.clone(), quick_engine()).unwrap();
        let addr = srv.local_addr();
        let first = thread::spawn(move || exchange(addr, &post_chat_raw(&guarded_body(false, Some(5))), secs(10)));
        wait_for("the first request to reach the tokenizer", || toks.entered.load(Ordering::SeqCst) == 1);
        let second = exchange(addr, &post_chat_raw(&guarded_body(false, Some(5))), secs(3));
        assert_eq!(second.status, 503, "one permit, held by the tokenizing request: {}", second.head);
        assert_eq!(toks.entered.load(Ordering::SeqCst), 1);
        *open.0.lock().unwrap() = true;
        open.1.notify_all();
        assert_context_error(&first.join().unwrap());
        // the refusal returned the permit: a third request is tokenized and refused too
        let third = exchange(addr, &post_chat_raw(&guarded_body(false, Some(5))), secs(3));
        assert_context_error(&third);
        assert!(srv.parse_gate().try_acquire().is_some());
        srv.shutdown();
    }

    // ---- the request line of requests the engine never served (gj36.2.17 S3) ----

    type Lines = Arc<Mutex<Vec<String>>>;

    fn logging_state(n_ctx: usize) -> (Arc<StaticState>, Lines) {
        let lines: Lines = Arc::new(Mutex::new(Vec::new()));
        let sink = lines.clone();
        let st = Arc::new(StaticState::new("inkling-test", n_ctx, "medium").with_log(move |l| sink.lock().unwrap().push(l.to_string())));
        st.set_loaded(true);
        (st, lines)
    }

    fn line_keys(line: &str) -> Vec<&str> {
        line.split(' ').map(|kv| kv.split_once('=').unwrap_or_else(|| panic!("{kv} in {line}")).0).collect()
    }

    fn field_of<'a>(line: &'a str, key: &str) -> &'a str {
        line.split(' ').find_map(|kv| kv.strip_prefix(&format!("{key}="))).unwrap_or_else(|| panic!("no {key} in {line}"))
    }

    #[test]
    fn a_refused_chat_request_leaves_one_line_with_the_same_keys_as_a_served_one() {
        let p = guarded_len();
        let (st, lines) = logging_state(p + 100);
        let srv = spawn(test_cfg(), st, Arc::new(ByteTokens), quick_engine()).unwrap();
        let addr = srv.local_addr();
        let t0 = crate::openai::reqlog::now_ms();
        // too long for the context: 400, prompt length known
        assert_context_error(&exchange(addr, &post_chat_raw(&guarded_body(false, Some(101))), secs(2)));
        // not JSON: 400, no prompt
        assert_eq!(exchange(addr, &post_chat_raw("{"), secs(2)).status, 400);
        // no Content-Length: 411
        assert_eq!(exchange(addr, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n", secs(2)).status, 411);
        let l = lines.lock().unwrap().clone();
        assert_eq!(l.len(), 3, "{l:?}");
        for line in &l {
            assert_eq!(line_keys(line), crate::openai::reqlog::KEYS, "{line}");
            assert_eq!((field_of(line, "outcome"), field_of(line, "req"), field_of(line, "finish_reason")), ("refused", "-", "refused"), "{line}");
            assert!(field_of(line, "ts").parse::<u64>().unwrap() >= t0, "{line}");
        }
        assert_eq!((field_of(&l[0], "status"), field_of(&l[0], "prompt_tokens")), ("400", p.to_string().as_str()), "{}", l[0]);
        assert_eq!((field_of(&l[1], "status"), field_of(&l[1], "prompt_tokens")), ("400", "-"), "{}", l[1]);
        assert_eq!(field_of(&l[2], "status"), "411");
        srv.shutdown();
    }

    #[test]
    fn a_request_refused_because_the_queue_is_full_leaves_a_line_with_its_prompt_length() {
        let mut cfg = test_cfg();
        cfg.max_queue = 1;
        let (st, lines) = logging_state(131072);
        let engine = Arc::new(FakeEngine::new(secs(60)));
        let srv = spawn(cfg, st, Arc::new(ByteTokens), engine.clone()).unwrap();
        let addr = srv.local_addr();
        let _a = open_stream(addr, &stream_body("A", false), secs(2));
        wait_for("A to run", || engine.entered() == 1);
        let r = exchange(addr, &post_chat_raw(&plain_body("B")), secs(2));
        assert_eq!(r.status, 503);
        let l = lines.lock().unwrap().clone();
        assert_eq!(l.len(), 1, "{l:?}");
        assert_eq!((field_of(&l[0], "outcome"), field_of(&l[0], "status")), ("refused", "503"), "{}", l[0]);
        assert!(field_of(&l[0], "prompt_tokens").parse::<usize>().unwrap() > 0, "{}", l[0]);
        engine.release();
        srv.shutdown();
    }

    #[test]
    fn a_job_skipped_because_its_client_left_while_it_waited_leaves_a_skipped_line() {
        let mut cfg = test_cfg();
        cfg.disconnect_poll = ms(50);
        let (st, lines) = logging_state(131072);
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(1, Duration::ZERO).with_prefill(secs(1))); // A
        let srv = spawn(cfg, st, Arc::new(ByteTokens), engine.clone()).unwrap();
        let addr = srv.local_addr();
        let mut a = open_stream(addr, &stream_body("A", false), secs(2));
        wait_for("A to run", || engine.entered() == 1);
        let b = open_stream(addr, &stream_body("B", false), secs(2));
        wait_for("B to queue", || srv.queued() == 1);
        drop(b);
        assert_eq!(a.all(secs(10)).last(), Some(&Frame::Done));
        wait_for("B to be skipped", || !lines.lock().unwrap().is_empty());
        let l = lines.lock().unwrap().clone();
        assert_eq!(l.len(), 1, "{l:?}");
        assert_eq!(line_keys(&l[0]), crate::openai::reqlog::KEYS, "{}", l[0]);
        assert_eq!((field_of(&l[0], "outcome"), field_of(&l[0], "finish_reason"), field_of(&l[0], "status")), ("skipped", "skipped", "-"), "{}", l[0]);
        assert!(field_of(&l[0], "prompt_tokens").parse::<usize>().unwrap() > 0);
        assert_eq!(engine.started_order(), ["A"], "B never reached the engine");
        srv.shutdown();
    }

    // ---- /health gauges, cached_tokens, ignored fields (gj36.2.17 minor, comparison 3e and 5a) ----

    fn health_of(addr: SocketAddr) -> (u16, crate::multistream::JVal) {
        let r = get(addr, "/health");
        let v = parse_json(&r.body).unwrap_or_else(|e| panic!("{e}: {}", r.body));
        (r.status, v)
    }

    fn num_of(v: &crate::multistream::JVal, k: &str) -> u64 {
        v.get(k).unwrap_or_else(|| panic!("no {k}")).as_f64().unwrap_or_else(|| panic!("{k} is not a number")) as u64
    }

    #[test]
    fn health_reports_the_queue_the_counters_and_the_heartbeat_without_asking_the_engine() {
        let mut cfg = test_cfg();
        cfg.heartbeat_interval = ms(50);
        let engine = Arc::new(FakeEngine::new(secs(60)));
        engine.push_script(FakeScript::tokens(1, Duration::ZERO).with_prefill(secs(60)).with_silent_prefill());
        engine.set_stats(EngineStats { committed_tokens: 1234, requests: 5, rollbacks: 2, exact_restores: 3, full_reprefills: 1, parks: 4, swaps: 3, evictions: 2, park_skips: 1, parked_bytes: 1_234_567_890_123, parked_entries: 2, pins: 6, pin_restores: 7, pin_tokens: 41_937, pin_bytes: 172_573_748, malformed_tool_calls: 3, cancelled_prefills: 4 });
        let srv = start(cfg, true, engine.clone());
        let addr = srv.local_addr();
        // idle: nothing queued, the engine alive, the counters as the engine published them at start
        wait_for("the idle engine to mark itself alive", || health_of(addr).1.get("engine_heartbeat_age_ms").is_some());
        thread::sleep(ms(300));
        let (st, h) = health_of(addr);
        assert_eq!(st, 200);
        assert_eq!(h.get("status").unwrap().as_str(), Some("ok"));
        assert_eq!((num_of(&h, "queue_depth"), num_of(&h, "committed_tokens"), num_of(&h, "requests")), (0, 1234, 5), "{h:?}");
        assert_eq!((num_of(&h, "rollbacks"), num_of(&h, "exact_restores"), num_of(&h, "full_reprefills")), (2, 3, 1));
        assert_eq!((num_of(&h, "parks"), num_of(&h, "swaps"), num_of(&h, "evictions"), num_of(&h, "park_skips")), (4, 3, 2, 1), "{h:?}");
        assert_eq!((num_of(&h, "parked_bytes"), num_of(&h, "parked_entries")), (1_234_567_890_123, 2), "{h:?}");
        assert_eq!((num_of(&h, "pins"), num_of(&h, "pin_restores"), num_of(&h, "pin_tokens"), num_of(&h, "pin_bytes")), (6, 7, 41_937, 172_573_748), "{h:?}");
        assert_eq!((num_of(&h, "malformed_tool_calls"), num_of(&h, "cancelled_prefills")), (3, 4), "{h:?}");
        assert!(matches!(h.get("engine_busy"), Some(crate::multistream::JVal::Bool(false))), "{h:?}");
        assert!(num_of(&h, "engine_heartbeat_age_ms") < 250, "an idle engine ticks every 50 ms: {h:?}");

        // a job in a prefill that never checks the sink (60 s, no ticks) with two more behind it: the answer comes at once
        // and shows it
        let _a = open_stream(addr, &stream_body("A", false), secs(2));
        wait_for("A to run", || engine.entered() == 1);
        let _b = open_stream(addr, &stream_body("B", false), secs(2));
        let _c = open_stream(addr, &stream_body("C", false), secs(2));
        wait_for("B and C to queue", || srv.queued() == 2);
        thread::sleep(ms(400));
        let t = Instant::now();
        let (st, h) = health_of(addr);
        assert_eq!(st, 200);
        assert!(t.elapsed() < ms(500), "/health waited for the engine");
        assert_eq!(num_of(&h, "queue_depth"), 2, "{h:?}");
        assert!(matches!(h.get("engine_busy"), Some(crate::multistream::JVal::Bool(true))), "{h:?}");
        assert!(num_of(&h, "engine_heartbeat_age_ms") >= 300, "a prefill that never checks the sink gives no sign of life, and the age says so: {h:?}");
        engine.release();
        srv.shutdown();
    }

    #[test]
    fn a_prefill_that_checks_the_sink_between_chunks_keeps_the_heartbeat_fresh() {
        // The fake's prefill asks the sink every 10 ms, as the real one does between chunks; every ask is a tick.
        let engine = Arc::new(FakeEngine::new(secs(60)));
        let srv = start(test_cfg(), true, engine.clone());
        let addr = srv.local_addr();
        let _a = open_stream(addr, &stream_body("A", false), secs(2));
        wait_for("A to run", || engine.entered() == 1);
        thread::sleep(ms(400));
        let (_, h) = health_of(addr);
        assert!(matches!(h.get("engine_busy"), Some(crate::multistream::JVal::Bool(true))), "{h:?}");
        assert!(num_of(&h, "engine_heartbeat_age_ms") < 250, "a long prefill must not look like a hang: {h:?}");
        engine.release();
        srv.shutdown();
    }

    #[test]
    fn queue_depth_drops_a_queued_job_the_moment_its_client_leaves() {
        // A holds the engine in a 60 s prefill; B and C queue behind it; B's client closes while A still runs. The
        // engine has not dequeued B, so it is still in the deque, but /health must not count it (bead v1fg).
        let mut cfg = test_cfg();
        cfg.disconnect_poll = ms(50);
        let engine = Arc::new(FakeEngine::new(secs(60)));
        let srv = start(cfg, true, engine.clone());
        let addr = srv.local_addr();
        let _a = open_stream(addr, &stream_body("A", false), secs(2));
        wait_for("A to run", || engine.entered() == 1);
        let b = open_stream(addr, &stream_body("B", false), secs(2));
        let _c = open_stream(addr, &stream_body("C", false), secs(2));
        wait_for("B and C to queue", || srv.queued() == 2);
        assert_eq!(num_of(&health_of(addr).1, "queue_depth"), 2);
        drop(b);
        wait_for("B to stop counting", || num_of(&health_of(addr).1, "queue_depth") == 1);
        assert_eq!(srv.queued(), 2, "B is still in the deque until the engine reaches it");
        assert_eq!(engine.entered(), 1, "the engine is still on A");
        // when the engine does reach B it skips it, and the count stays right: C runs, nothing double-counted
        engine.release();
        wait_for("everything to drain", || srv.queued() == 0 && num_of(&health_of(addr).1, "queue_depth") == 0);
        srv.shutdown();
    }

    #[test]
    fn queue_depth_never_goes_below_zero_when_a_queued_client_leaves_as_the_engine_takes_it() {
        // the engine's dequeue and the connection thread's departure race for one decrement; many rounds of both
        let mut cfg = test_cfg();
        cfg.disconnect_poll = ms(5);
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        let srv = start(cfg, true, engine.clone());
        let addr = srv.local_addr();
        for i in 0..40 {
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(&post_chat_raw(&plain_body(&format!("R{i}")))).unwrap();
            if i % 2 == 0 {
                thread::sleep(ms(1));
            }
            drop(c);
        }
        wait_for("the queue to drain", || srv.queued() == 0);
        wait_for("the engine to go idle", || !matches!(health_of(addr).1.get("engine_busy"), Some(crate::multistream::JVal::Bool(true))));
        assert_eq!(num_of(&health_of(addr).1, "queue_depth"), 0, "a count that wrapped would show as a huge number");
        srv.shutdown();
    }

    #[test]
    fn health_counters_are_one_publish_never_a_mix_of_two() {
        // Two snapshots whose fields are all A and all B, published alternately while /health is rendered: every
        // rendered body has all its counters equal.
        let state = Arc::new(StaticState::new("m", 1000, "0.9"));
        let snap = |n: usize| EngineStats { committed_tokens: n, requests: n, rollbacks: n, exact_restores: n, full_reprefills: n, parks: n, swaps: n, evictions: n, park_skips: n, parked_bytes: n, parked_entries: n, pins: n, pin_restores: n, pin_tokens: n, pin_bytes: n, malformed_tool_calls: n, cancelled_prefills: n };
        state.publish(snap(1));
        let stop = Arc::new(AtomicBool::new(false));
        let writer = {
            let (state, stop) = (state.clone(), stop.clone());
            thread::spawn(move || {
                let mut n = 0;
                while !stop.load(Ordering::Relaxed) {
                    n += 1;
                    state.publish(snap(1 + n % 2 * 1_000_000));
                }
            })
        };
        let keys = ["committed_tokens", "requests", "rollbacks", "exact_restores", "full_reprefills", "parks", "swaps", "evictions", "park_skips", "parked_bytes", "parked_entries", "pins", "pin_restores", "pin_tokens", "pin_bytes", "malformed_tool_calls", "cancelled_prefills"];
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..20_000 {
            let h = parse_json(&state.health_json(0)).unwrap();
            let first = num_of(&h, keys[0]);
            seen.insert(first);
            for k in keys {
                assert_eq!(num_of(&h, k), first, "{k} came from another publish: {h:?}");
            }
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().unwrap();
        assert_eq!(seen.len(), 2, "both snapshots were observed, so the test did race the writer: {seen:?}");
    }

    #[test]
    fn health_stats_are_republished_after_every_job() {
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        let srv = start(test_cfg(), true, engine.clone());
        let addr = srv.local_addr();
        assert_eq!(num_of(&health_of(addr).1, "requests"), 0);
        engine.set_stats(EngineStats { committed_tokens: 77, requests: 1, ..Default::default() });
        assert_eq!(exchange(addr, &post_chat_raw(&plain_body("A")), secs(2)).status, 200);
        wait_for("the stats to be published", || num_of(&health_of(addr).1, "committed_tokens") == 77);
        assert_eq!(num_of(&health_of(addr).1, "requests"), 1);
        srv.shutdown();
    }

    #[test]
    fn usage_carries_prompt_tokens_details_cached_tokens_in_both_reply_shapes() {
        let engine = Arc::new(FakeEngine::new(Duration::ZERO));
        engine.push_script(FakeScript::tokens(2, Duration::ZERO).with_cached(5));
        engine.push_script(FakeScript::tokens(2, Duration::ZERO).with_cached(7));
        let srv = start(test_cfg(), true, engine.clone());
        let addr = srv.local_addr();
        let r = exchange(addr, &post_chat_raw(&plain_body("A")), secs(2));
        let v = parse_json(&r.body).unwrap();
        let usage = v.get("usage").unwrap();
        assert_eq!(num_of(usage.get("prompt_tokens_details").unwrap(), "cached_tokens"), 5, "{}", r.body);
        assert_eq!(num_of(usage, "prompt_tokens"), 7);
        let mut s = open_stream(addr, &stream_body("B", true), secs(2));
        let frames = s.all(secs(5));
        let usage_frame = frames.iter().find_map(|f| match f {
            Frame::Data(d) if d.contains("\"usage\"") => Some(d.clone()),
            _ => None,
        });
        let u = parse_json(&usage_frame.expect("a usage frame")).unwrap();
        assert_eq!(num_of(u.get("usage").unwrap().get("prompt_tokens_details").unwrap(), "cached_tokens"), 7);
        srv.shutdown();
    }

    #[test]
    fn stop_and_a_non_auto_tool_choice_are_warned_about_once_and_the_request_is_still_served() {
        let (st, lines) = logging_state(131072);
        let srv = spawn(test_cfg(), st, Arc::new(ByteTokens), quick_engine()).unwrap();
        let addr = srv.local_addr();
        let with = |extra: &str| format!(r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}]{extra}}}"#);
        for extra in [r#","stop":["END"]"#, r#","stop":"a""#, r#","tool_choice":"required""#, r#","tool_choice":{"type":"function","function":{"name":"f"}}"#, ""] {
            assert_eq!(exchange(addr, &post_chat_raw(&with(extra)), secs(2)).status, 200, "{extra}");
        }
        // auto and an empty stop say nothing
        assert_eq!(exchange(addr, &post_chat_raw(&with(r#","tool_choice":"auto","stop":[]"#)), secs(2)).status, 200);
        let warns: Vec<String> = lines.lock().unwrap().iter().filter(|l| l.starts_with("WARN")).cloned().collect();
        assert_eq!(warns.len(), 2, "one warning per field, not per request: {warns:?}");
        assert!(warns[0].contains("\"stop\"") && warns[1].contains("tool_choice") && warns[1].contains("required"), "{warns:?}");
        srv.shutdown();
    }
}
