#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub struct TokenId(u32);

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

impl From<TokenId> for usize {
    fn from(t: TokenId) -> usize {
        t.0 as usize
    }
}
