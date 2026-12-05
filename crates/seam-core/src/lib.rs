//! # seam-data-core
//!
//! Dataset hygiene for LLM pipelines, the glue work that sits between
//! "we have data" and "we can train, fine-tune or evaluate on it":
//!
//! * [`jsonl`]: parallel JSONL parsing with line numbers, and field paths
//!   like `messages.*.content` for chat datasets.
//! * [`validate`]: JSON Schema validation of every record, in parallel.
//! * [`dedup`]: exact duplicates (normalized hashing) and near duplicates
//!   (MinHash + LSH), with cluster ids so you can inspect what was removed.
//! * [`tokens`]: exact token counts with OpenAI's `o200k_base` /
//!   `cl100k_base` encodings (embedded, works offline) or a fast estimate.
//! * [`stats`]: per-field presence, types and length/token distributions.

pub mod dedup;
pub mod jsonl;
pub mod stats;
pub mod tokens;
pub mod validate;

/// Errors produced by seam.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid JSON schema: {0}")]
    Schema(String),
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unknown tokenizer {0:?} (expected o200k_base, cl100k_base or approx)")]
    Tokenizer(String),
    #[error("{0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, Error>;
