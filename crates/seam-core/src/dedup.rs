//! Exact and near-duplicate detection.
//!
//! **Exact**: texts are normalized (lowercased, whitespace collapsed,
//! punctuation stripped) and hashed with XXH3; the first occurrence wins.
//!
//! **Near**: classic MinHash + locality-sensitive hashing, as used to dedupe
//! web-scale pretraining corpora.
//!
//! 1. Each text becomes a set of word n-gram *shingles* (default 5-grams).
//! 2. A MinHash signature of `num_perm` values summarises the set; the
//!    fraction of equal positions between two signatures estimates their
//!    Jaccard similarity.
//! 3. Signatures are cut into `bands x rows`; texts sharing any whole band
//!    become candidate pairs. Bands and rows are chosen to minimise false
//!    positives and negatives around your threshold.
//! 4. Candidates are confirmed by estimated Jaccard >= threshold and merged
//!    with union-find. Each cluster keeps its earliest text.

use std::collections::HashMap;

use rayon::prelude::*;
use serde::Serialize;
use xxhash_rust::xxh3::{xxh3_64, xxh3_64_with_seed};

/// Normalize text for exact-duplicate comparison.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        let cleaned: String = word
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .collect();
        if cleaned.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&cleaned);
    }
    out
}

/// Outcome of a dedup pass.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct DedupResult {
    /// `keep[i]` is false if text `i` duplicates an earlier text.
    pub keep: Vec<bool>,
    /// Cluster id for each text: the index of the earliest text in its
    /// duplicate group (equal to `i` for unique texts).
    pub cluster: Vec<usize>,
}

impl DedupResult {
    pub fn removed(&self) -> usize {
        self.keep.iter().filter(|k| !**k).count()
    }

    fn from_roots(cluster: Vec<usize>) -> Self {
        let keep = cluster.iter().enumerate().map(|(i, &c)| c == i).collect();
        DedupResult { keep, cluster }
    }
}

/// Exact duplicates after [`normalize`].
pub fn exact<S: AsRef<str> + Sync>(texts: &[S]) -> DedupResult {
    exact_from_hashes(&exact_hashes(texts))
}

/// Hash of the [`normalize`]d text, as used by [`exact`].
pub fn exact_hash(text: &str) -> u64 {
    xxh3_64(normalize(text).as_bytes())
}

/// [`exact_hash`] of every text, in parallel.
pub fn exact_hashes<S: AsRef<str> + Sync>(texts: &[S]) -> Vec<u64> {
    texts.par_iter().map(|t| exact_hash(t.as_ref())).collect()
}

/// [`exact`] from precomputed hashes, so a caller can hash a file in
/// batches and keep only 8 bytes per record.
pub fn exact_from_hashes(hashes: &[u64]) -> DedupResult {
    let mut first: HashMap<u64, usize> = HashMap::with_capacity(hashes.len());
    let cluster = hashes
        .iter()
        .enumerate()
        .map(|(i, h)| *first.entry(*h).or_insert(i))
        .collect();
    DedupResult::from_roots(cluster)
}

/// How texts are broken into shingles for MinHash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shingle {
    /// Overlapping n-grams of normalized words. Good for prose.
    Words(usize),
    /// Overlapping n-grams of characters. Good for short or code-like text.
    Chars(usize),
}

/// Near-duplicate settings.
#[derive(Debug, Clone, Copy)]
pub struct NearOptions {
    /// Estimated Jaccard similarity at or above which two texts are
    /// duplicates. 0.8 is a common choice for training data.
    pub threshold: f64,
    pub num_perm: usize,
    pub shingle: Shingle,
    pub seed: u64,
}

impl Default for NearOptions {
    fn default() -> Self {
        NearOptions {
            threshold: 0.8,
            num_perm: 128,
            shingle: Shingle::Words(5),
            seed: 1,
        }
    }
}

const MERSENNE: u64 = (1 << 61) - 1;

/// Computes MinHash signatures.
pub struct MinHasher {
    perms: Vec<(u64, u64)>,
    shingle: Shingle,
    seed: u64,
}

impl MinHasher {
    pub fn new(num_perm: usize, shingle: Shingle, seed: u64) -> Self {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            // splitmix64
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let perms = (0..num_perm.max(1))
            .map(|_| (next() % (MERSENNE - 1) + 1, next() % MERSENNE))
            .collect();
        MinHasher {
            perms,
            shingle,
            seed,
        }
    }

    fn shingles(&self, text: &str) -> Vec<u64> {
        let norm = normalize(text);
        let hash = |s: &str| xxh3_64_with_seed(s.as_bytes(), self.seed) % MERSENNE;
        match self.shingle {
            Shingle::Words(n) => {
                let words: Vec<&str> = norm.split(' ').filter(|w| !w.is_empty()).collect();
                let n = n.max(1);
                if words.len() <= n {
                    return if words.is_empty() {
                        vec![]
                    } else {
                        vec![hash(&norm)]
                    };
                }
                words.windows(n).map(|w| hash(&w.join(" "))).collect()
            }
            Shingle::Chars(n) => {
                let chars: Vec<char> = norm.chars().collect();
                let n = n.max(1);
                if chars.len() <= n {
                    return if chars.is_empty() {
                        vec![]
                    } else {
                        vec![hash(&norm)]
                    };
                }
                chars
                    .windows(n)
                    .map(|w| hash(&w.iter().collect::<String>()))
                    .collect()
            }
        }
    }

    /// The MinHash signature of a text. Empty texts get a signature of all
    /// `u64::MAX`, which only matches other empty texts.
    pub fn signature(&self, text: &str) -> Vec<u64> {
        let shingles = self.shingles(text);
        self.perms
            .iter()
            .map(|&(a, b)| {
                shingles
                    .iter()
                    .map(|&x| ((a as u128 * x as u128 + b as u128) % MERSENNE as u128) as u64)
                    .min()
                    .unwrap_or(u64::MAX)
            })
            .collect()
    }

    /// [`signature`](Self::signature) of every text, in parallel.
    pub fn signatures<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Vec<Vec<u64>> {
        texts
            .par_iter()
            .map(|t| self.signature(t.as_ref()))
            .collect()
    }
}

/// Estimated Jaccard similarity of two signatures.
pub fn similarity(a: &[u64], b: &[u64]) -> f64 {
    let equal = a.iter().zip(b).filter(|(x, y)| x == y).count();
    equal as f64 / a.len().max(1) as f64
}

/// Exact Jaccard similarity of two texts' shingle sets (for testing and
/// spot checks).
pub fn jaccard(a: &str, b: &str, shingle: Shingle) -> f64 {
    let h = MinHasher::new(1, shingle, 1);
    let sa: std::collections::HashSet<u64> = h.shingles(a).into_iter().collect();
    let sb: std::collections::HashSet<u64> = h.shingles(b).into_iter().collect();
    let union = sa.union(&sb).count();
    if union == 0 {
        return 1.0;
    }
    sa.intersection(&sb).count() as f64 / union as f64
}

/// Choose LSH (bands, rows) minimising the weighted false positive and false
/// negative probability mass around `threshold`.
pub fn optimal_bands(threshold: f64, num_perm: usize) -> (usize, usize) {
    let prob = |s: f64, b: usize, r: usize| 1.0 - (1.0 - s.powi(r as i32)).powi(b as i32);
    let integrate = |lo: f64, hi: f64, f: &dyn Fn(f64) -> f64| {
        let steps = 100;
        let dx = (hi - lo) / steps as f64;
        (0..steps)
            .map(|i| f(lo + (i as f64 + 0.5) * dx) * dx)
            .sum::<f64>()
    };
    let mut best = (1, num_perm.max(1));
    let mut best_err = f64::MAX;
    for b in 1..=num_perm {
        for r in 1..=num_perm / b {
            let fp = integrate(0.0, threshold, &|s| prob(s, b, r));
            let fneg = integrate(threshold, 1.0, &|s| 1.0 - prob(s, b, r));
            let err = 0.5 * fp + 0.5 * fneg;
            if err < best_err {
                best_err = err;
                best = (b, r);
            }
        }
    }
    best
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    /// Union keeping the smaller index as root, so roots are the earliest text.
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.0[hi] = lo;
        }
    }
}

/// Buckets with more distinct signatures than this fall back to comparing
/// each member with the first and previous one, to stay linear. Below it,
/// every pair is compared.
const ALL_PAIRS_MAX: usize = 256;

fn hash_u64s(values: &[u64]) -> u64 {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    xxh3_64(&bytes)
}

/// Candidate pairs within one LSH bucket.
///
/// Members with identical signatures are paired with the first of them.
/// The distinct signatures are then compared pairwise. Similarity isn't
/// transitive, so comparing only neighbours misses pairs: with members
/// `[a, b, a', c]` where only `b ~ c`, a first/previous scheme never
/// compares `b` with `c`.
fn bucket_pairs(members: &[usize], sig_hash: &[u64], out: &mut Vec<(usize, usize)>) {
    let mut first_with_sig: HashMap<u64, usize> = HashMap::new();
    let mut reps = Vec::new();
    for &m in members {
        match first_with_sig.entry(sig_hash[m]) {
            std::collections::hash_map::Entry::Occupied(e) => out.push((*e.get(), m)),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(m);
                reps.push(m);
            }
        }
    }
    if reps.len() <= ALL_PAIRS_MAX {
        for k in 1..reps.len() {
            for j in 0..k {
                out.push((reps[j], reps[k]));
            }
        }
    } else {
        for k in 1..reps.len() {
            out.push((reps[0], reps[k]));
            if k > 1 {
                out.push((reps[k - 1], reps[k]));
            }
        }
    }
}

/// Near-duplicate detection with MinHash + LSH.
pub fn near<S: AsRef<str> + Sync>(texts: &[S], opts: &NearOptions) -> DedupResult {
    let hasher = MinHasher::new(opts.num_perm, opts.shingle, opts.seed);
    near_from_signatures(&hasher.signatures(texts), opts)
}

/// [`near`] from precomputed signatures (from a [`MinHasher`] built with
/// the same `num_perm`, shingle and seed as `opts`), so a caller can
/// sign a file in batches and keep only the signatures in memory.
pub fn near_from_signatures(sigs: &[Vec<u64>], opts: &NearOptions) -> DedupResult {
    let (bands, rows) = optimal_bands(opts.threshold, opts.num_perm);
    let sig_hash: Vec<u64> = sigs.par_iter().map(|s| hash_u64s(s)).collect();

    // Candidate pairs from each band, computed in parallel.
    let pairs: Vec<(usize, usize)> = (0..bands)
        .into_par_iter()
        .flat_map_iter(|band| {
            let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
            for (i, sig) in sigs.iter().enumerate() {
                buckets
                    .entry(hash_u64s(&sig[band * rows..(band + 1) * rows]))
                    .or_default()
                    .push(i);
            }
            let mut out = Vec::new();
            for members in buckets.into_values().filter(|m| m.len() > 1) {
                bucket_pairs(&members, &sig_hash, &mut out);
            }
            out
        })
        .collect();

    let mut uf = UnionFind((0..sigs.len()).collect());
    for (a, b) in pairs {
        if uf.find(a) != uf.find(b) && similarity(&sigs[a], &sigs[b]) >= opts.threshold {
            uf.union(a, b);
        }
    }
    let cluster = (0..sigs.len()).map(|i| uf.find(i)).collect();
    DedupResult::from_roots(cluster)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization() {
        assert_eq!(normalize("  Hello,   WORLD!! "), "hello world");
    }

    #[test]
    fn exact_dedup_ignores_case_and_punctuation() {
        let texts = ["The cat sat.", "the  cat sat", "A dog ran.", "THE CAT SAT!"];
        let r = exact(&texts);
        assert_eq!(r.keep, vec![true, false, true, false]);
        assert_eq!(r.cluster, vec![0, 0, 2, 0]);
        assert_eq!(r.removed(), 2);
    }

    fn doc(seed: usize, words: usize) -> String {
        const VOCAB: &[&str] = &[
            "model", "data", "token", "vector", "index", "query", "latency", "batch", "cache",
            "layer", "weight", "train", "eval", "score", "graph", "node", "edge", "stream",
            "shard", "replica",
        ];
        let mut x = seed as u64 * 2654435761 + 1;
        (0..words)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                VOCAB[(x % VOCAB.len() as u64) as usize]
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn minhash_tracks_jaccard() {
        let a = doc(1, 300);
        let mut words: Vec<&str> = a.split(' ').collect();
        for w in words.iter_mut().skip(10).step_by(25) {
            *w = "changed";
        }
        let b = words.join(" ");
        let truth = jaccard(&a, &b, Shingle::Words(5));
        let h = MinHasher::new(256, Shingle::Words(5), 7);
        let est = similarity(&h.signature(&a), &h.signature(&b));
        assert!((truth - est).abs() < 0.1, "truth {truth} est {est}");
    }

    #[test]
    fn near_dedup_finds_edited_copies() {
        let mut texts: Vec<String> = (0..200).map(|i| doc(i, 200)).collect();
        // Light edits of docs 3 and 50, appended at the end.
        let edit = |t: &str| t.replacen("model", "MODEL", 1).replacen("data", "info", 1);
        texts.push(edit(&texts[3]));
        texts.push(edit(&texts[50]));
        let r = near(&texts, &NearOptions::default());
        assert_eq!(
            r.removed(),
            2,
            "clusters: {:?}",
            r.cluster
                .iter()
                .enumerate()
                .filter(|(i, c)| i != *c)
                .collect::<Vec<_>>()
        );
        assert_eq!(r.cluster[200], 3);
        assert_eq!(r.cluster[201], 50);
    }

    #[test]
    fn near_dedup_keeps_distinct_texts() {
        let texts: Vec<String> = (0..300).map(|i| doc(i, 150)).collect();
        assert_eq!(near(&texts, &NearOptions::default()).removed(), 0);
    }

    #[test]
    fn band_selection_is_sane() {
        let (b, r) = optimal_bands(0.8, 128);
        assert!(b * r <= 128);
        let t = (1.0 / b as f64).powf(1.0 / r as f64);
        assert!(
            (0.6..0.9).contains(&t),
            "bands {b} rows {r} -> threshold {t}"
        );
    }

    /// Found by proptest: the exact duplicate at index 2 sat between `b`
    /// and `c` in every shared bucket, so `b ~ c` was never compared.
    #[test]
    fn similar_pair_behind_an_exact_duplicate_is_merged() {
        let texts = [
            "on on cat dog",
            "the the a on on",
            "on on cat dog",
            "on on the a",
        ];
        let opts = NearOptions {
            threshold: 0.3,
            shingle: Shingle::Words(2),
            ..NearOptions::default()
        };
        assert_eq!(near(&texts, &opts).cluster, vec![0, 1, 0, 1]);
    }

    #[test]
    fn short_and_empty_texts() {
        let texts = ["", "", "hi", "hi there", "Hi there!"];
        let r = near(&texts, &NearOptions::default());
        assert_eq!(r.cluster, vec![0, 0, 2, 3, 3]);
    }
}
