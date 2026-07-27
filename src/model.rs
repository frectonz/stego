use std::{fs::File, io::BufReader, path::Path};

use candle_core::{Device, Tensor, quantized::gguf_file::Content as Gguf};
use candle_transformers::models::{
    quantized_gemma3, quantized_llama, quantized_phi, quantized_qwen2, quantized_qwen3,
};
use color_eyre::{Result, eyre::eyre};

use crate::TokenId;

pub struct Model {
    weights: ModelWeights,
    lead: TokenId,
    device: Device,
}

impl Model {
    pub fn load(model_path: &Path) -> Result<Self> {
        let file = File::open(model_path)
            .map_err(|e| eyre!("opening model {}: {e}", model_path.display()))?;

        let mut reader = BufReader::new(file);
        let gguf = Gguf::read(&mut reader).map_err(|e| eyre!("reading gguf: {e}"))?;

        let lead = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .ok_or_else(|| eyre!("model doesn't define a BOS token"))?
            .to_u32()?
            .into();

        let device = best_device();
        let weights = ModelWeights::load(gguf, reader, &device)?;

        Ok(Self {
            weights,
            lead,
            device,
        })
    }

    pub fn forward(&mut self, x: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        self.weights.forward(x, pos)
    }

    pub fn clear_kv_cache(&mut self) {
        self.weights.clear_kv_cache();
    }

    pub fn lead_token(&self) -> TokenId {
        self.lead.to_owned()
    }

    pub fn device(&self) -> Device {
        self.device.to_owned()
    }
}

enum ModelWeights {
    Llama(quantized_llama::ModelWeights),
    Qwen2(quantized_qwen2::ModelWeights),
    Qwen3(quantized_qwen3::ModelWeights),
    Gemma3(quantized_gemma3::ModelWeights),
    Phi2(quantized_phi::ModelWeights),
}

impl ModelWeights {
    fn load(gguf: Gguf, mut reader: BufReader<File>, device: &Device) -> Result<Self> {
        use ModelWeights::*;

        let arch = gguf
            .metadata
            .get("general.architecture")
            .ok_or_else(|| eyre!("model doesn't define architecture"))?
            .to_string()?;

        let model = match arch.as_str() {
            "llama" => Llama(
                quantized_llama::ModelWeights::from_gguf(gguf, &mut reader, device)
                    .map_err(|e| eyre!("loading llama weights: {e}"))?,
            ),
            "qwen2" => Qwen2(
                quantized_qwen2::ModelWeights::from_gguf(gguf, &mut reader, device)
                    .map_err(|e| eyre!("loading qwen2 weights: {e}"))?,
            ),
            "qwen3" => Qwen3(
                quantized_qwen3::ModelWeights::from_gguf(gguf, &mut reader, device)
                    .map_err(|e| eyre!("loading qwen3 weights: {e}"))?,
            ),
            "gemma3" => Gemma3(
                quantized_gemma3::ModelWeights::from_gguf(gguf, &mut reader, device)
                    .map_err(|e| eyre!("loading gemma3 weights: {e}"))?,
            ),
            "phi2" => Phi2(
                quantized_phi::ModelWeights::from_gguf(gguf, &mut reader, device)
                    .map_err(|e| eyre!("loading phi2 weights: {e}"))?,
            ),
            other => {
                return Err(eyre!("unsupported model architecture '{other}'"));
            }
        };

        Ok(model)
    }

    fn forward(&mut self, x: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        use ModelWeights::*;

        match self {
            Llama(m) => m.forward(x, pos),
            Qwen2(m) => m.forward(x, pos),
            Qwen3(m) => m.forward(x, pos),
            Gemma3(m) => m.forward(x, pos),
            Phi2(m) => m.forward(x, pos),
        }
    }

    fn clear_kv_cache(&mut self) {
        use ModelWeights::*;

        match self {
            Llama(m) => m.clear_kv_cache(),
            Qwen2(m) => m.clear_kv_cache(),
            Qwen3(m) => m.clear_kv_cache(),
            Gemma3(_) | Phi2(_) => {}
        }
    }
}

fn best_device() -> Device {
    #[cfg(target_os = "macos")]
    {
        if let Ok(device) = Device::new_metal(0) {
            return device;
        }
    }

    Device::Cpu
}
