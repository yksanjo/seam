# seam

**Dataset hygiene for LLM pipelines.** Validate, deduplicate and count tokens in JSONL datasets, at Rust speed, from the command line or Python.

Fine-tuning, eval and RAG datasets all go through the same glue work: check every record has the right shape, drop duplicates and near-duplicates so you don't train or evaluate on the same thing twice, and know how many tokens you're about to pay for. seam does those jobs in one small, fast tool.

```bash
seam validate train.jsonl -s chat.schema.json
# train.jsonl:5: /messages/0/role: "bot" is not one of "system", "user" or "assistant"
# train.jsonl:7: invalid JSON: EOF while parsing a string at line 1 column 46
# seam: 8 records · 5 valid · 2 invalid · 1 malformed JSON · 0.00s

seam dedup train.jsonl -f 'messages.*.content' --near -o clean.jsonl --removed dups.jsonl
# seam: 7 records · 2 duplicates removed (28.6%, near (threshold 0.8)) · 5 kept · ...

seam tokens clean.jsonl -f 'messages.*.content' -t o200k_base --max 4096 -o fits.jsonl
seam stats clean.jsonl -t o200k_base
```

```python
import seam

keep = seam.dedup(texts, near=True, threshold=0.8)    # indices to keep
seam.count_tokens(texts, encoding="o200k_base")        # exact, offline
seam.validate(records, schema)                         # [(index, [errors]), ...]
seam.stats("train.jsonl")                              # per-field distributions
```

## Benchmark

On a 2-core cloud VM (`python bench/bench.py`):

| task | Python tool | seam | speedup |
|---|---:|---:|---:|
| Near-dup detection, 22,000 docs x 200 words (MinHash, 128 perms, threshold 0.8) | datasketch: 7.11s | 0.92s | **7.7x** |
| JSON Schema validation, 100,000 chat records | jsonschema: 3.44s | 0.55s | **6.3x** |

Both runs find the same results: seam caught 99.9% of planted one-word-edit duplicates (datasketch removed 1,998, seam 1,997), and both validators flagged exactly the same 1,932 invalid records. The seam validation time includes `json.dumps` of every record on the Python side. More cores make the gap bigger, since seam parallelises and the Python tools don't.

**Memory.** `seam dedup` reads a file twice in 8 MB batches and keeps only a signature (near) or an 8-byte hash (exact) per record, so memory grows with the record count, not the file size. On a 251 MB file of 220,000 records (`/usr/bin/time -l`, Apple Silicon), peak RSS went from 1,186 MB to 92 MB for exact dedup and from 1,580 MB to 460 MB for near dedup, with identical output and the same speed. Piped input (`/dev/stdin`) can't be read twice, so it's still deduplicated in memory. Set `SEAM_BATCH_BYTES` to change the batch size.

## Features

**Validation**: any JSON Schema (draft 2020-12 and earlier), every line checked in parallel, errors reported as `file:line: /json/pointer: message`. Malformed JSON lines are reported, never crash the run. `seam validate` exits non-zero on failure, so it drops straight into CI.

**Deduplication**
- *Exact*: normalized text (case, whitespace, punctuation ignored), XXH3 hashing.
- *Near*: MinHash + LSH, the standard technique for deduping pretraining corpora. Word or character n-gram shingles, bands and rows chosen automatically to minimise false positives and negatives around your threshold, candidates confirmed by estimated Jaccard and merged with union-find.
- The earliest record in each cluster is kept. `--removed` writes the rest with a `_dup_of` line number so you can audit every decision. Kept lines are written byte-for-byte as they were.

**Tokens**: exact `o200k_base` (GPT-4o family) and `cl100k_base` (GPT-4) counts with the encodings embedded, so no network access is needed. There's also a fast `approx` mode. You can filter by `--max` or annotate records with their count.

**Stats**: per-field presence, JSON types, and p50/p90/p99/max of characters, tokens, numbers and array lengths.

**Field paths** work across every command: `text`, `meta.source`, `turns.0`, and `messages.*.content`, which joins every message's content in chat-format data.

## Install

```bash
pip install seam-data        # Python package, imported as `seam`
cargo install seam-data     # the `seam` CLI
```

Prebuilt `seam` binaries for Linux, macOS and Windows are attached to each [GitHub release](https://github.com/yksanjo/seam/releases). Wheels are abi3, so one wheel covers Python 3.9+.

From source (needs Rust 1.80+):

```bash
pip install maturin && maturin develop --release
cargo install --path crates/seam-cli
```

## Python API

```python
seam.count_tokens(texts, encoding="o200k_base")      # -> list[int]
seam.dedup(texts, near=False, threshold=0.8, num_perm=128, ngram=5, chars=False)  # -> list[int] kept indices
seam.clusters(texts, near=True, ...)                 # -> list[int] cluster id (earliest index) per text
seam.validate(records, schema, max_errors=3)         # -> list[(index, list[str])]
seam.validate_file(path, schema)                     # -> report dict
seam.stats(path, encoding="approx")                  # -> stats dict
```

`schema` can be a dict or a JSON string. Work runs in Rust with the GIL released.

## Rust API

```rust
use seam_data_core::{dedup, jsonl, tokens::Tokenizer, validate::Schema};

let records = jsonl::read_path("train.jsonl")?;
let report = Schema::parse(&schema_json)?.validate(&records, 3);
let result = dedup::near(&texts, &dedup::NearOptions::default());
let counts = Tokenizer::O200k.count_many(&texts);
```

## Limitations

- Files are read into memory. That's fine for the multi-GB fine-tuning sets most teams have; streaming is on the roadmap for pretraining-scale corpora.
- MinHash is probabilistic. Expect a small number of misses near the threshold. Raise `--num-perm` for more accuracy at some speed cost.
- Exact tokenizers cover OpenAI encodings. Claude, Llama and other models use different tokenizers, so treat these counts as close estimates for them.
- In `stats`, token counts for arrays and objects include every string inside them (for example role names in `messages`).

## Development

```bash
cargo test                                  # unit + CLI integration tests
maturin develop && pytest tests/python      # Python tests
python bench/bench.py                       # benchmark (pip install datasketch jsonschema)
```

## Roadmap

- Streaming mode for files larger than memory
- Hugging Face `tokenizers` support (Llama, Mistral, Qwen tokenizers)
- Semantic dedup with embeddings
- PII detection and redaction
- Train/validation/test splitting that respects duplicate clusters, so near-duplicates can't leak across splits

## License

MIT OR Apache-2.0
