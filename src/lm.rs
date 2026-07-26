use std::cmp::Ordering;
use std::path::Path;

use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::{
    quantized_gemma3, quantized_llama, quantized_phi, quantized_qwen2, quantized_qwen3,
};
use color_eyre::eyre::{Result, eyre};
use tokenizers::Tokenizer;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct TokenId(u32);

impl From<u32> for TokenId {
    fn from(id: u32) -> Self {
        TokenId(id)
    }
}

impl From<TokenId> for u32 {
    fn from(t: TokenId) -> u32 {
        t.0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Rank(u32);

// Token ids ordered by descending logit, ties broken by ascending id so the
// encoder and decoder rank identical logits the same way. Index = rank.
#[derive(Default, Debug)]
struct Logits(Vec<u32>);

impl From<Vec<f32>> for Logits {
    fn from(scores: Vec<f32>) -> Self {
        let mut ids: Vec<u32> = (0..scores.len() as u32).collect();
        ids.sort_unstable_by(|&a, &b| {
            let (la, lb) = (scores[a as usize], scores[b as usize]);
            lb.partial_cmp(&la)
                .unwrap_or(Ordering::Equal)
                .then(a.cmp(&b))
        });
        Logits(ids)
    }
}

impl Logits {
    fn rank_of(&self, token: TokenId) -> Rank {
        Rank(self.0.iter().position(|&id| id == token.0).unwrap() as u32)
    }

    fn token_at(&self, rank: Rank) -> TokenId {
        TokenId(self.0[rank.0 as usize])
    }
}

enum Model {
    Llama(quantized_llama::ModelWeights),
    Qwen2(quantized_qwen2::ModelWeights),
    Qwen3(quantized_qwen3::ModelWeights),
    Gemma3(quantized_gemma3::ModelWeights),
    Phi2(quantized_phi::ModelWeights),
}

impl Model {
    fn forward(&mut self, x: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        match self {
            Model::Llama(m) => m.forward(x, pos),
            Model::Qwen2(m) => m.forward(x, pos),
            Model::Qwen3(m) => m.forward(x, pos),
            Model::Gemma3(m) => m.forward(x, pos),
            Model::Phi2(m) => m.forward(x, pos),
        }
    }

    // Gemma3 and Phi2 expose no cache reset, but they clear their KV cache
    // internally whenever forward runs at position 0 — which every pass does.
    fn clear_kv_cache(&mut self) {
        match self {
            Model::Llama(m) => m.clear_kv_cache(),
            Model::Qwen2(m) => m.clear_kv_cache(),
            Model::Qwen3(m) => m.clear_kv_cache(),
            Model::Gemma3(_) | Model::Phi2(_) => {}
        }
    }
}

fn load_model<R: std::io::Read + std::io::Seek>(
    mut reader: R,
    device: &Device,
) -> Result<(Model, Option<u32>)> {
    let content = gguf_file::Content::read(&mut reader).map_err(|e| eyre!("reading gguf: {e}"))?;
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned()
        .unwrap_or_default();
    let bos = content
        .metadata
        .get("tokenizer.ggml.bos_token_id")
        .and_then(|v| v.to_u32().ok());
    let model = match arch.as_str() {
        "llama" => Model::Llama(
            quantized_llama::ModelWeights::from_gguf(content, &mut reader, device)
                .map_err(|e| eyre!("loading llama weights: {e}"))?,
        ),
        "qwen2" => Model::Qwen2(
            quantized_qwen2::ModelWeights::from_gguf(content, &mut reader, device)
                .map_err(|e| eyre!("loading qwen2 weights: {e}"))?,
        ),
        "qwen3" => Model::Qwen3(
            quantized_qwen3::ModelWeights::from_gguf(content, &mut reader, device)
                .map_err(|e| eyre!("loading qwen3 weights: {e}"))?,
        ),
        "gemma3" => Model::Gemma3(
            quantized_gemma3::ModelWeights::from_gguf(content, &mut reader, device)
                .map_err(|e| eyre!("loading gemma3 weights: {e}"))?,
        ),
        "phi2" => Model::Phi2(
            quantized_phi::ModelWeights::from_gguf(content, &mut reader, device)
                .map_err(|e| eyre!("loading phi2 weights: {e}"))?,
        ),
        other => {
            return Err(eyre!(
                "unsupported model architecture '{other}' \
                 (supported: llama, qwen2, qwen3, gemma3, phi2)"
            ));
        }
    };
    Ok((model, bos))
}

// Encode and decode must produce identical logits, so this must agree on both
// ends. Metal on macOS (falling back to CPU) is safe as long as both run here.
fn best_device() -> Device {
    #[cfg(target_os = "macos")]
    {
        if let Ok(device) = Device::new_metal(0) {
            return device;
        }
    }
    Device::Cpu
}

pub struct Lm {
    model: Model,
    tokenizer: Tokenizer,
    device: Device,
    lead: TokenId,
}

impl Lm {
    pub fn load(model_path: &Path, tok_path: &Path) -> Result<Self> {
        let device = best_device();
        let file = std::fs::File::open(model_path)
            .map_err(|e| eyre!("opening model {}: {e}", model_path.display()))?;
        let (model, gguf_bos) = load_model(std::io::BufReader::new(file), &device)?;
        let tokenizer = Tokenizer::from_file(tok_path)
            .map_err(|e| eyre!("loading tokenizer {}: {e}", tok_path.display()))?;
        let lead = gguf_bos.map(TokenId::from).ok_or_else(|| {
            eyre!(
                "model {} declares no tokenizer.ggml.bos_token_id in its GGUF metadata",
                model_path.display()
            )
        })?;
        Ok(Self {
            model,
            tokenizer,
            device,
            lead,
        })
    }

    fn content_tokens(&self, text: &str) -> Result<Vec<TokenId>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| eyre!("tokenize: {e}"))?;
        Ok(enc.get_ids().iter().copied().map(TokenId::from).collect())
    }

    fn detokenize(&self, tokens: Vec<TokenId>) -> Result<String> {
        let raw: Vec<u32> = tokens.into_iter().map(u32::from).collect();

        self.tokenizer
            .decode(&raw, false)
            .map_err(|e| eyre!("detokenize: {e}"))
    }

    fn prefix_lead(&self, mut tokens: Vec<TokenId>) -> Vec<TokenId> {
        tokens.insert(0, self.lead);
        tokens
    }

    fn measure_ranks(&mut self, prefix: Vec<TokenId>, tokens: Vec<TokenId>) -> Result<Vec<Rank>> {
        let mut pass = Pass::new(self, prefix)?;
        let mut ranks = Vec::with_capacity(tokens.len());

        let Some((&last, rest)) = tokens.split_last() else {
            return Ok(ranks);
        };

        for &t in rest {
            ranks.push(pass.rank_of(t));
            pass.feed_token(t)?;
        }
        ranks.push(pass.rank_of(last));

        Ok(ranks)
    }

    fn generate(&mut self, prefix: Vec<TokenId>, ranks: Vec<Rank>) -> Result<Vec<TokenId>> {
        let mut pass = Pass::new(self, prefix)?;
        let mut out = Vec::with_capacity(ranks.len());

        let Some((&last, rest)) = ranks.split_last() else {
            return Ok(out);
        };

        for &r in rest {
            let t = pass.token_at(r);
            out.push(t);
            pass.feed_token(t)?;
        }
        out.push(pass.token_at(last));

        Ok(out)
    }

    pub fn hide(&mut self, secret: &str, key: &str, kprime: &str) -> Result<String> {
        let secret_tokens = self.content_tokens(secret)?;
        let key_tokens = self.content_tokens(key)?;
        let kprime_tokens = self.content_tokens(kprime)?;

        let e_prefix = self.prefix_lead(kprime_tokens);
        let mut ranks = self.measure_ranks(e_prefix, secret_tokens)?;

        ranks.reverse();

        let s_prefix = self.prefix_lead(key_tokens);
        let stego_tokens = self.generate(s_prefix, ranks)?;

        self.detokenize(stego_tokens)
    }

    pub fn reveal(&mut self, stego: &str, key: &str, kprime: &str) -> Result<String> {
        let stego_tokens = self.content_tokens(stego)?;
        let key_tokens = self.content_tokens(key)?;
        let kprime_tokens = self.content_tokens(kprime)?;

        let s_prefix = self.prefix_lead(key_tokens);
        let mut ranks = self.measure_ranks(s_prefix, stego_tokens)?;

        ranks.reverse();

        let e_prefix = self.prefix_lead(kprime_tokens);
        let secret_tokens = self.generate(e_prefix, ranks)?;

        self.detokenize(secret_tokens)
    }
}

struct Pass<'a> {
    lm: &'a mut Lm,
    pos: usize,
    logits: Logits,
}

impl<'a> Pass<'a> {
    fn new(lm: &'a mut Lm, prefix: Vec<TokenId>) -> Result<Pass<'a>> {
        lm.model.clear_kv_cache();

        let pos = prefix.len();
        let raw: Vec<u32> = prefix.into_iter().map(u32::from).collect();

        let input = Tensor::new(raw, &lm.device)?.unsqueeze(0)?;
        let logits = lm.model.forward(&input, 0)?;

        let logits = logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into();

        Ok(Pass { lm, pos, logits })
    }

    fn feed_token(&mut self, token: TokenId) -> Result<()> {
        let token = u32::from(token);

        let input = Tensor::new(&[token], &self.lm.device)?.unsqueeze(0)?;
        let logits = self.lm.model.forward(&input, self.pos)?;

        self.logits = logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into();

        self.pos += 1;
        Ok(())
    }

    fn rank_of(&self, token: TokenId) -> Rank {
        self.logits.rank_of(token)
    }

    fn token_at(&self, rank: Rank) -> TokenId {
        self.logits.token_at(rank)
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        self.lm.model.clear_kv_cache();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_of_and_token_at_are_inverses() {
        let raw = vec![0.5f32, 2.0, 2.0, -1.0, 2.0];
        let n = raw.len() as u32;
        let logits: Logits = raw.into();
        assert_eq!(logits.token_at(Rank(0)), TokenId(1));
        assert_eq!(logits.token_at(Rank(1)), TokenId(2));
        assert_eq!(logits.token_at(Rank(2)), TokenId(4));
        assert_eq!(logits.token_at(Rank(3)), TokenId(0));
        assert_eq!(logits.token_at(Rank(4)), TokenId(3));
        assert_eq!(logits.rank_of(TokenId(1)), Rank(0));
        assert_eq!(logits.rank_of(TokenId(4)), Rank(2));
        for t in 0..n {
            let token = TokenId(t);
            assert_eq!(logits.token_at(logits.rank_of(token)), token);
        }
    }
}
