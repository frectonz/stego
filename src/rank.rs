#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rank(usize);

impl From<usize> for Rank {
    fn from(n: usize) -> Rank {
        Rank(n)
    }
}

impl From<Rank> for usize {
    fn from(n: Rank) -> usize {
        n.0
    }
}
