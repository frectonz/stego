use clap::Parser;
use color_eyre::eyre::{Result, bail};

use stego::{Cli, Cmd, Lm};

fn main() -> Result<()> {
    color_eyre::install()?;

    let cli = Cli::parse();
    let io = cli.cmd.io();

    let (model_path, tok_path) = io.fetch_model()?;
    let mut lm = Lm::load(&model_path, &tok_path)?;

    match &cli.cmd {
        Cmd::Encode(io) => {
            let secret = io.read_input()?;
            let secret = secret.trim();
            let stego = lm.hide(secret, &io.key, &io.kprime)?;

            let recovered = lm.reveal(&stego, &io.key, &io.kprime)?;

            if recovered != secret {
                bail!("self-check failed: this cover text does not re-tokenize cleanly");
            }

            io.write_output(&stego)?;
        }
        Cmd::Decode(io) => {
            let stego = io.read_input()?;
            let stego = stego.trim_end_matches('\n');
            let secret = lm.reveal(stego, &io.key, &io.kprime)?;
            io.write_output(&secret)?;
        }
    }
    Ok(())
}
