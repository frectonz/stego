use std::path::Path;

use color_eyre::eyre::{Result, eyre};
use tokenizers::Tokenizer;

use crate::{Model, Pass, Rank, TokenId};

pub struct Lm {
    model: Model,
    tokenizer: Tokenizer,
}

impl Lm {
    pub fn load(model_path: &Path, tok_path: &Path) -> Result<Self> {
        let model = Model::load(model_path)?;
        let tokenizer = Tokenizer::from_file(tok_path)
            .map_err(|e| eyre!("loading tokenizer {}: {e}", tok_path.display()))?;

        Ok(Self { model, tokenizer })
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
        tokens.insert(0, self.model.lead_token());
        tokens
    }

    fn measure_ranks(&mut self, prefix: Vec<TokenId>, tokens: Vec<TokenId>) -> Result<Vec<Rank>> {
        let mut pass = Pass::new(&mut self.model, prefix)?;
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
        let mut pass = Pass::new(&mut self.model, prefix)?;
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
