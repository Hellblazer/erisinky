// Modified by Hal Hildebrand, 2026 (GPL-3.0-or-later).
pub mod batch;
pub mod engine;
pub mod gguf;
pub mod json;
pub mod kv256k;
pub mod kv_probe;
pub mod kv_share;
#[cfg(test)]
mod lints;
pub mod metal;
pub mod multistream;
pub mod offload;
pub mod openai;
pub mod persona;
pub mod sampler;
pub mod session;
pub mod tokenizer;
pub mod unicode_tables;
pub mod wchunk;
pub mod webui;
