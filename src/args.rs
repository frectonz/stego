use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use color_eyre::{Result, eyre::Context};
use hf_hub::api::sync::Api as HfHub;

/// Hide a text inside another text of the same token length using a local LLM.
/// Encode and decode must use the same model.
#[derive(Parser)]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Cmd,
}

#[derive(Subcommand)]
pub enum Cmd {
    /// Hide the secret text in --input inside a plausible cover text.
    Encode(Io),
    /// Recover the hidden text from the stegotext in --input.
    Decode(Io),
}

impl Cmd {
    pub fn io(&self) -> &Io {
        match self {
            Cmd::Encode(io) | Cmd::Decode(io) => io,
        }
    }
}

#[derive(Args)]
pub struct Io {
    /// Secret prompt k: the opening of the cover text, which the model continues
    /// (a continuation seed, not an instruction — these are base models). It is
    /// the key, and must be identical on encode and decode.
    #[arg(short, long)]
    pub key: String,

    /// Optional context prompt k' placed before the secret to improve quality.
    /// Must also be identical on both sides.
    #[arg(long, default_value = "")]
    pub kprime: String,

    /// Which model to use. Its GGUF and tokenizer are fetched from Hugging Face
    /// on first use and cached under ~/.cache/huggingface. Must match on both ends.
    #[arg(long, default_value = "smollm2-1.7b")]
    model: Model,

    /// Read the input text from this file.
    #[arg(short, long)]
    input: PathBuf,

    /// Write the output text to this file.
    #[arg(short, long)]
    output: PathBuf,
}

impl Io {
    pub fn read_input(&self) -> Result<String> {
        std::fs::read_to_string(&self.input)
            .with_context(|| format!("reading {}", self.input.display()))
    }

    pub fn write_output(&self, text: &str) -> Result<()> {
        std::fs::write(&self.output, text)
            .with_context(|| format!("writing {}", self.output.display()))
    }

    pub fn fetch_model(&self) -> Result<(PathBuf, PathBuf)> {
        let source = self.model.source();
        let api = HfHub::new().context("initializing the Hugging Face client")?;

        let gguf = api
            .model(source.gguf_repo.to_string())
            .get(source.gguf_file)
            .with_context(|| {
                format!("downloading {} from {}", source.gguf_file, source.gguf_repo)
            })?;

        let tokenizer = api
            .model(source.tokenizer_repo.to_string())
            .get("tokenizer.json")
            .with_context(|| {
                format!("downloading tokenizer.json from {}", source.tokenizer_repo)
            })?;

        Ok((gguf, tokenizer))
    }
}

#[derive(Clone, Copy, ValueEnum)]
#[allow(non_camel_case_types)]
enum Model {
    /// SmolLM2 135M base — tiny and fast; covers read rougher.
    #[value(name = "smollm2-135m")]
    SmolLM2_135M,
    /// Gemma 3 1B base — small, fluent.
    #[value(name = "gemma3-1b")]
    Gemma3_1B,
    /// SmolLM2 1.7B base — a good size/quality balance.
    #[value(name = "smollm2-1.7b")]
    SmolLM2_1_7B,
    /// Phi-2 2.7B base — dense, textbook-flavored covers.
    #[value(name = "phi2")]
    Phi2,
    /// Qwen3 4B base — fluent covers.
    #[value(name = "qwen3-4b")]
    Qwen3_4B,
    /// Qwen2.5 7B base — fluent covers.
    #[value(name = "qwen2.5-7b")]
    Qwen2_5_7B,
    /// Llama 3.1 8B base — the paper's tier; the most natural covers.
    #[value(name = "llama3.1-8b")]
    Llama3_1_8B,
}

struct Source {
    gguf_repo: &'static str,
    gguf_file: &'static str,
    tokenizer_repo: &'static str,
}

impl Model {
    fn source(self) -> Source {
        match self {
            Model::SmolLM2_135M => Source {
                gguf_repo: "mradermacher/SmolLM2-135M-GGUF",
                gguf_file: "SmolLM2-135M.Q4_K_M.gguf",
                tokenizer_repo: "HuggingFaceTB/SmolLM2-135M",
            },
            Model::Gemma3_1B => Source {
                gguf_repo: "mradermacher/gemma-3-1b-pt-GGUF",
                gguf_file: "gemma-3-1b-pt.Q4_K_M.gguf",
                tokenizer_repo: "unsloth/gemma-3-1b-pt",
            },
            Model::SmolLM2_1_7B => Source {
                gguf_repo: "mradermacher/SmolLM2-1.7B-GGUF",
                gguf_file: "SmolLM2-1.7B.Q4_K_M.gguf",
                tokenizer_repo: "HuggingFaceTB/SmolLM2-1.7B",
            },
            Model::Phi2 => Source {
                gguf_repo: "TheBloke/phi-2-GGUF",
                gguf_file: "phi-2.Q4_K_M.gguf",
                tokenizer_repo: "microsoft/phi-2",
            },
            Model::Qwen3_4B => Source {
                gguf_repo: "mradermacher/Qwen3-4B-Base-GGUF",
                gguf_file: "Qwen3-4B-Base.Q4_K_M.gguf",
                tokenizer_repo: "Qwen/Qwen3-4B-Base",
            },
            Model::Qwen2_5_7B => Source {
                gguf_repo: "mradermacher/Qwen2.5-7B-GGUF",
                gguf_file: "Qwen2.5-7B.Q4_K_M.gguf",
                tokenizer_repo: "Qwen/Qwen2.5-7B",
            },
            Model::Llama3_1_8B => Source {
                gguf_repo: "mradermacher/Meta-Llama-3.1-8B-GGUF",
                gguf_file: "Meta-Llama-3.1-8B.Q4_K_M.gguf",
                tokenizer_repo: "NousResearch/Meta-Llama-3.1-8B",
            },
        }
    }
}
