//! Token counting.

use std::str::FromStr;

use rayon::prelude::*;
use tiktoken_rs::CoreBPE;

use crate::Error;

/// Which tokenizer to count with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tokenizer {
    /// OpenAI `o200k_base` (GPT-4o and later). Exact.
    O200k,
    /// OpenAI `cl100k_base` (GPT-4, GPT-3.5). Exact.
    Cl100k,
    /// max(words, chars / 4). Fast and model-agnostic, roughly within
    /// 10-15% of BPE tokenizers on English prose.
    Approx,
}

impl FromStr for Tokenizer {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        match s.to_ascii_lowercase().as_str() {
            "o200k" | "o200k_base" => Ok(Tokenizer::O200k),
            "cl100k" | "cl100k_base" => Ok(Tokenizer::Cl100k),
            "approx" | "estimate" => Ok(Tokenizer::Approx),
            other => Err(Error::Tokenizer(other.to_string())),
        }
    }
}

impl Tokenizer {
    pub fn name(&self) -> &'static str {
        match self {
            Tokenizer::O200k => "o200k_base",
            Tokenizer::Cl100k => "cl100k_base",
            Tokenizer::Approx => "approx",
        }
    }

    fn bpe(&self) -> Option<&'static CoreBPE> {
        match self {
            Tokenizer::O200k => Some(tiktoken_rs::o200k_base_singleton()),
            Tokenizer::Cl100k => Some(tiktoken_rs::cl100k_base_singleton()),
            Tokenizer::Approx => None,
        }
    }

    /// Count tokens in one string.
    pub fn count(&self, text: &str) -> usize {
        match self.bpe() {
            Some(bpe) => bpe.encode_ordinary(text).len(),
            None => approx(text),
        }
    }

    /// Count tokens in many strings, in parallel.
    pub fn count_many<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<usize> {
        // Load the encoding once before fanning out.
        let _ = self.bpe();
        texts.par_iter().map(|t| self.count(t.as_ref())).collect()
    }
}

/// The fast estimate used by [`Tokenizer::Approx`].
pub fn approx(text: &str) -> usize {
    text.split_whitespace()
        .count()
        .max(text.chars().count().div_ceil(4))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_counts_match_tiktoken() {
        // Reference values from the Python tiktoken package.
        assert_eq!(Tokenizer::Cl100k.count("hello world"), 2);
        assert_eq!(Tokenizer::O200k.count("hello world"), 2);
        assert_eq!(Tokenizer::Cl100k.count(""), 0);
    }

    #[test]
    fn parse_names() {
        assert_eq!("o200k_base".parse::<Tokenizer>().unwrap(), Tokenizer::O200k);
        assert_eq!("CL100K".parse::<Tokenizer>().unwrap(), Tokenizer::Cl100k);
        assert!("gpt2".parse::<Tokenizer>().is_err());
    }

    #[test]
    fn count_many_preserves_order() {
        let counts = Tokenizer::Approx.count_many(&["a", "a b c", "abcdefgh"]);
        assert_eq!(counts, vec![1, 3, 2]);
    }
}
