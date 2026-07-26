use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand, ValueEnum};
use color_eyre::eyre::{Context, Result, bail};
use hf_hub::api::sync::Api;

use stego::Lm;

/// Hide a text inside another text of the same token length using a local LLM.
/// Encode and decode must use the same model.
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Hide the secret text in --input inside a plausible cover text.
    Encode(Io),
    /// Recover the hidden text from the stegotext in --input.
    Decode(Io),
}

impl Cmd {
    fn io(&self) -> &Io {
        match self {
            Cmd::Encode(io) | Cmd::Decode(io) => io,
        }
    }
}

#[derive(Args)]
struct Io {
    /// Secret prompt k: the opening of the cover text, which the model continues
    /// (a continuation seed, not an instruction — these are base models). It is
    /// the key, and must be identical on encode and decode.
    #[arg(short, long)]
    key: String,

    /// Optional context prompt k' placed before the secret to improve quality.
    /// Must also be identical on both sides.
    #[arg(long, default_value = "")]
    kprime: String,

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

fn read_input(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

fn write_output(path: &Path, text: &str) -> Result<()> {
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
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

fn fetch(model: Model) -> Result<(PathBuf, PathBuf)> {
    let source = model.source();
    let api = Api::new().context("initializing the Hugging Face client")?;
    let gguf = api
        .model(source.gguf_repo.to_string())
        .get(source.gguf_file)
        .with_context(|| format!("downloading {} from {}", source.gguf_file, source.gguf_repo))?;
    let tokenizer = api
        .model(source.tokenizer_repo.to_string())
        .get("tokenizer.json")
        .with_context(|| format!("downloading tokenizer.json from {}", source.tokenizer_repo))?;
    Ok((gguf, tokenizer))
}

fn main() -> Result<()> {
    color_eyre::install()?;
    let cli = Cli::parse();
    let io = cli.cmd.io();
    let (model_path, tok_path) = fetch(io.model)?;
    let mut lm = Lm::load(&model_path, &tok_path)?;

    match &cli.cmd {
        Cmd::Encode(io) => {
            let secret = read_input(&io.input)?;
            let secret = secret.trim();
            let stego = lm.hide(secret, &io.key, &io.kprime)?;

            let recovered = lm.reveal(&stego, &io.key, &io.kprime)?;
            if recovered.trim() != secret {
                bail!(
                    "self-check failed: this cover text does not re-tokenize cleanly, so it \
                     would not decode back to the secret. Try a different --key (or add a \
                     --kprime); the cover text depends on the key, and most keys work."
                );
            }
            write_output(&io.output, &stego)?;
        }
        Cmd::Decode(io) => {
            let stego = read_input(&io.input)?;
            let stego = stego.trim_end_matches('\n');
            let secret = lm.reveal(stego, &io.key, &io.kprime)?;
            write_output(&io.output, &secret)?;
        }
    }
    Ok(())
}
