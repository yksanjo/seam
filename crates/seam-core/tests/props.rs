//! Property tests for dedup invariants.
//!
//! Inputs come from a tiny vocabulary with case, punctuation and whitespace
//! noise, so duplicates and near-duplicates turn up constantly.

use proptest::prelude::*;
use seam_data_core::dedup::{exact, near, normalize, DedupResult, NearOptions, Shingle};

const VOCAB: &[&str] = &["cat", "dog", "sat", "mat", "ran", "the", "a", "on"];

/// One word with random case and trailing punctuation.
fn noisy_word() -> impl Strategy<Value = String> {
    (
        0..VOCAB.len(),
        any::<bool>(),
        prop::sample::select(vec!["", ".", "!", ",", "?!"]),
    )
        .prop_map(|(i, upper, punct)| {
            let w = if upper {
                VOCAB[i].to_uppercase()
            } else {
                VOCAB[i].to_string()
            };
            format!("{w}{punct}")
        })
}

/// A text of 0..max words joined by random whitespace.
fn text(max: usize) -> impl Strategy<Value = String> {
    prop::collection::vec(
        (
            noisy_word(),
            prop::sample::select(vec![" ", "  ", "\t", "\n"]),
        ),
        0..max,
    )
    .prop_map(|ws| ws.into_iter().map(|(w, sep)| w + sep).collect())
}

fn texts(max_texts: usize, max_words: usize) -> impl Strategy<Value = Vec<String>> {
    prop::collection::vec(text(max_words), 0..max_texts)
}

/// Shape every DedupResult must have, for exact and near alike.
fn assert_well_formed(r: &DedupResult, n: usize) {
    assert_eq!(r.keep.len(), n);
    assert_eq!(r.cluster.len(), n);
    for (i, &c) in r.cluster.iter().enumerate() {
        // A duplicate always points back to an earlier (or the same) text...
        assert!(c <= i, "cluster[{i}] = {c} points forward");
        // ...which is itself kept and its own root.
        assert_eq!(r.cluster[c], c, "cluster[{i}] = {c} is not a root");
        assert!(r.keep[c]);
        assert_eq!(r.keep[i], c == i);
    }
}

fn kept(texts: &[String], r: &DedupResult) -> Vec<String> {
    texts
        .iter()
        .zip(&r.keep)
        .filter(|(_, k)| **k)
        .map(|(t, _)| t.clone())
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn normalize_is_idempotent(t in text(20)) {
        let once = normalize(&t);
        prop_assert_eq!(normalize(&once), once);
    }

    #[test]
    fn exact_is_well_formed(ts in texts(40, 6)) {
        assert_well_formed(&exact(&ts), ts.len());
    }

    /// Same cluster if and only if the normalized texts are equal.
    #[test]
    fn exact_clusters_match_normalized_equality(ts in texts(40, 4)) {
        let r = exact(&ts);
        for i in 0..ts.len() {
            for j in 0..i {
                let same_text = normalize(&ts[i]) == normalize(&ts[j]);
                let same_cluster = r.cluster[i] == r.cluster[j];
                prop_assert_eq!(same_text, same_cluster, "texts {} and {}: {:?} / {:?}", j, i, ts[j], ts[i]);
            }
        }
    }

    #[test]
    fn exact_is_idempotent(ts in texts(40, 4)) {
        let once = kept(&ts, &exact(&ts));
        prop_assert_eq!(exact(&once).removed(), 0);
    }

    #[test]
    fn near_is_well_formed(ts in texts(40, 12), threshold in 0.3f64..0.95, chars in any::<bool>()) {
        let opts = NearOptions {
            threshold,
            shingle: if chars { Shingle::Chars(3) } else { Shingle::Words(2) },
            ..NearOptions::default()
        };
        assert_well_formed(&near(&ts, &opts), ts.len());
    }

    /// Texts that are exact duplicates have identical signatures, so near
    /// dedup must put them in the same cluster.
    #[test]
    fn near_merges_exact_duplicates(ts in texts(40, 8), threshold in 0.3f64..0.95) {
        let opts = NearOptions { threshold, shingle: Shingle::Words(2), ..NearOptions::default() };
        let r = near(&ts, &opts);
        for i in 0..ts.len() {
            for j in 0..i {
                if normalize(&ts[i]) == normalize(&ts[j]) {
                    prop_assert_eq!(r.cluster[i], r.cluster[j], "exact dups {} and {} split: {:?}", j, i, ts[i]);
                }
            }
        }
    }

    /// Order of the input decides who is kept, never what counts as a
    /// duplicate: a deduped set run again loses nothing.
    #[test]
    fn near_is_idempotent(ts in texts(40, 8), threshold in 0.3f64..0.95) {
        let opts = NearOptions { threshold, shingle: Shingle::Words(2), ..NearOptions::default() };
        let once = kept(&ts, &near(&ts, &opts));
        let again = near(&once, &opts);
        prop_assert_eq!(again.removed(), 0, "kept set still had duplicates: {:?}", once);
    }
}

proptest! {
    /// Reading a file in batches yields exactly what parsing it whole does,
    /// line numbers included, for any batch size.
    #[test]
    fn batched_read_matches_whole_file(
        lines in prop::collection::vec(prop::sample::select(vec!["{\"a\":1}", "", "  ", "{bad", "{\"text\":\"x y\"}", "[1,2]"]), 0..60),
        crlf in any::<bool>(),
        batch in 1usize..200,
    ) {
        let content = lines.join(if crlf { "\r\n" } else { "\n" });
        let path = std::env::temp_dir().join(format!("seam-batch-{}-{batch}.jsonl", std::process::id()));
        std::fs::write(&path, &content).unwrap();
        let mut got = Vec::new();
        seam_data_core::jsonl::for_each_batch(&path, batch, |recs| {
            got.extend(recs.into_iter().map(|r| (r.line, r.raw, r.value.is_ok())));
            Ok(())
        }).unwrap();
        let mut lines_seen = Vec::new();
        seam_data_core::jsonl::for_each_line(&path, |n, l| {
            lines_seen.push((n, l.to_string()));
            Ok(())
        }).unwrap();
        std::fs::remove_file(&path).ok();
        let want: Vec<_> = seam_data_core::jsonl::parse_str(&content)
            .into_iter()
            .map(|r| (r.line, r.raw, r.value.is_ok()))
            .collect();
        prop_assert_eq!(&got, &want);
        // for_each_line sees every line with the same numbering.
        for (line, raw, _) in &want {
            prop_assert_eq!(&lines_seen[line - 1].1, raw);
        }
    }
}
