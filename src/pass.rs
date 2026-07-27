use candle_core::{DType, Tensor};
use color_eyre::Result;

use crate::{Logits, Model, Rank, TokenId};

pub struct Pass<'a> {
    model: &'a mut Model,
    pos: usize,
    logits: Logits,
}

impl<'a> Pass<'a> {
    pub fn new(model: &'a mut Model, prefix: Vec<TokenId>) -> Result<Pass<'a>> {
        model.clear_kv_cache();

        let pos = prefix.len();
        let raw: Vec<u32> = prefix.into_iter().map(u32::from).collect();

        let input = Tensor::new(raw, &model.device())?.unsqueeze(0)?;
        let logits = model.forward(&input, 0)?;

        let logits = logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into();

        Ok(Pass { model, pos, logits })
    }

    pub fn feed_token(&mut self, token: TokenId) -> Result<()> {
        let token = u32::from(token);

        let input = Tensor::new(&[token], &self.model.device())?.unsqueeze(0)?;
        let logits = self.model.forward(&input, self.pos)?;

        self.logits = logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into();

        self.pos += 1;
        Ok(())
    }

    pub fn rank_of(&self, token: TokenId) -> Rank {
        self.logits.rank_of(token)
    }

    pub fn token_at(&self, rank: Rank) -> TokenId {
        self.logits.token_at(rank)
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        self.model.clear_kv_cache();
    }
}
