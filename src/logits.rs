use std::cmp::Ordering;

use crate::{Rank, TokenId};

// Token ids ordered by descending logit, ties broken by ascending id so the
// encoder and decoder rank identical logits the same way. Index = rank.
#[derive(Default, Debug)]
pub struct Logits(Vec<TokenId>);

impl From<Vec<f32>> for Logits {
    fn from(scores: Vec<f32>) -> Self {
        let mut ids: Vec<TokenId> = (0..scores.len() as u32)
            .into_iter()
            .map(TokenId::from)
            .collect();

        ids.sort_unstable_by(|&a, &b| {
            let a = usize::from(a);
            let b = usize::from(b);

            let (la, lb): (f32, f32) = (scores[a], scores[b]);

            lb.partial_cmp(&la)
                .unwrap_or(Ordering::Equal)
                .then(a.cmp(&b))
        });
        Logits(ids)
    }
}

impl Logits {
    pub fn rank_of(&self, token: TokenId) -> Rank {
        self.0.iter().position(|&id| id == token).unwrap().into()
    }

    pub fn token_at(&self, rank: Rank) -> TokenId {
        self.0[usize::from(rank)]
    }
}
