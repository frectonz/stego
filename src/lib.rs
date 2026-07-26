//! Hide a secret text inside a plausible cover text of the same token length
//! using a local GGUF model, and recover it exactly.
//!
//! [`Lm`] loads a llama/qwen2/qwen3/gemma3/phi2 GGUF plus its tokenizer and
//! exposes [`Lm::hide`] and [`Lm::reveal`].

mod args;
mod lm;

pub use args::*;
pub use lm::*;
