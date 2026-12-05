"""Benchmark seam against the common Python tools.

    pip install seam-data datasketch jsonschema
    python bench/bench.py --docs 20000

* Near-duplicate detection: datasketch MinHash + MinHashLSH (128 perms,
  threshold 0.8, word 5-gram shingles) vs seam.dedup(near=True).
* Schema validation: jsonschema (Python) vs seam.validate.
"""

import argparse
import os
import random
import re
import time


def corpus(n_docs, words=200, dup_rate=0.1, seed=0):
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(5000)]
    docs = [" ".join(rng.choice(vocab) for _ in range(words)) for _ in range(n_docs)]
    planted = []
    for _ in range(int(n_docs * dup_rate)):
        src = rng.randrange(len(docs))
        toks = docs[src].split()
        toks[rng.randrange(len(toks))] = "edited"  # one-word edit
        planted.append((len(docs), src))
        docs.append(" ".join(toks))
    return docs, planted


def shingles(text, n=5):
    words = re.sub(r"[^\w\s]", "", text.lower()).split()
    return {" ".join(words[i : i + n]) for i in range(max(len(words) - n + 1, 1))}


def datasketch_dedup(docs, threshold=0.8, num_perm=128):
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    keep = []
    for i, d in enumerate(docs):
        m = MinHash(num_perm=num_perm)
        m.update_batch([s.encode() for s in shingles(d)])
        if not lsh.query(m):
            keep.append(i)
        lsh.insert(str(i), m)
    return keep


SCHEMA = {
    "type": "object",
    "required": ["messages"],
    "properties": {
        "messages": {
            "type": "array",
            "minItems": 2,
            "items": {
                "type": "object",
                "required": ["role", "content"],
                "properties": {
                    "role": {"enum": ["system", "user", "assistant"]},
                    "content": {"type": "string", "minLength": 1},
                },
            },
        }
    },
}


def chat_records(n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        role = "bot" if rng.random() < 0.02 else "assistant"
        out.append(
            {
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": f"Question {i} about topic {rng.randrange(100)}?"},
                    {"role": role, "content": "An answer " * rng.randrange(5, 40)},
                ]
            }
        )
    return out


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=20000)
    ap.add_argument("--records", type=int, default=100000)
    args = ap.parse_args()

    import seam

    print(f"cores: {os.cpu_count()}\n")
    docs, planted = corpus(args.docs)
    print(f"near-dup: {len(docs)} docs x 200 words, {len(planted)} planted one-word edits")
    base, t_base = timed(lambda: datasketch_dedup(docs))
    ours, t_ours = timed(lambda: seam.dedup(docs, near=True))
    kept = set(ours)
    recall = sum(1 for dup, _ in planted if dup not in kept) / len(planted)
    print(f"  datasketch : {t_base:7.2f}s  removed {len(docs) - len(base)}")
    print(f"  seam       : {t_ours:7.2f}s  removed {len(docs) - len(ours)}  (recall of planted dups {recall:.1%})")
    print(f"  speedup    : {t_base / t_ours:.1f}x\n")

    try:
        import jsonschema
    except ImportError:
        print("pip install jsonschema to run the validation benchmark")
        return
    recs = chat_records(args.records)
    print(f"validation: {len(recs)} chat records")
    validator = jsonschema.Draft202012Validator(SCHEMA)
    py_fail, t_py = timed(lambda: [i for i, r in enumerate(recs) if next(validator.iter_errors(r), None)])
    rs_fail, t_rs = timed(lambda: seam.validate(recs, SCHEMA))
    assert len(py_fail) == len(rs_fail), (len(py_fail), len(rs_fail))
    print(f"  jsonschema : {t_py:7.2f}s  {len(py_fail)} invalid")
    print(f"  seam       : {t_rs:7.2f}s  {len(rs_fail)} invalid  (includes json.dumps of every record)")
    print(f"  speedup    : {t_py / t_rs:.1f}x")


if __name__ == "__main__":
    main()
