//! The seam between the HTTP layer (`server.rs`) and the engine.
//!
//! `EngineApi` is all the server knows about generation. The real engine, behind the FIFO job queue (bead
//! gj36.2.11), implements it later; until then `FakeEngine` stands in for it in tests. The three static routes
//! (`/health`, `/v1/models`, `/props`) never reach this trait: they read `StaticState` only.

use super::request::{ApiError, ChatRequest};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// What a finished generation hands back to the HTTP layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateReply {
    pub text: String,
}

pub trait EngineApi: Send + Sync {
    /// Run one chat request to completion. Blocks the calling (connection) thread for as long as the engine takes.
    /// The server holds no lock and no parse permit while this runs.
    fn generate(&self, req: &ChatRequest) -> Result<GenerateReply, ApiError>;
}

/// A scripted engine for tests: `generate` blocks for `delay` (or until `release`), then answers `"fake reply"`.
pub struct FakeEngine {
    delay: Duration,
    released: Mutex<bool>,
    wake: Condvar,
    entered: AtomicUsize,
    completed: AtomicUsize,
}

impl FakeEngine {
    pub fn new(delay: Duration) -> Self {
        FakeEngine {
            delay,
            released: Mutex::new(false),
            wake: Condvar::new(),
            entered: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
        }
    }

    /// Wake every `generate` call that is blocked, now and later.
    pub fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.wake.notify_all();
    }

    /// How many `generate` calls have started.
    pub fn entered(&self) -> usize {
        self.entered.load(Ordering::SeqCst)
    }

    /// How many `generate` calls have returned.
    pub fn completed(&self) -> usize {
        self.completed.load(Ordering::SeqCst)
    }
}

impl EngineApi for FakeEngine {
    fn generate(&self, _req: &ChatRequest) -> Result<GenerateReply, ApiError> {
        self.entered.fetch_add(1, Ordering::SeqCst);
        let guard = self.released.lock().unwrap();
        let _ = self.wake.wait_timeout_while(guard, self.delay, |released| !*released).unwrap();
        self.completed.fetch_add(1, Ordering::SeqCst);
        Ok(GenerateReply { text: "fake reply".into() })
    }
}
