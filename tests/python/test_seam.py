import json
from pathlib import Path

import pytest

import seam

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
SCHEMA = json.loads((FIXTURES / "chat.schema.json").read_text())


def test_count_tokens_exact_and_approx():
    assert seam.count_tokens(["hello world", ""]) == [2, 0]
    assert seam.count_tokens(["hello world"], encoding="cl100k_base") == [2]
    assert seam.count_tokens(["a b c"], encoding="approx") == [3]
    with pytest.raises(ValueError):
        seam.count_tokens(["x"], encoding="gpt2")


def test_exact_dedup():
    texts = ["The cat sat.", "the  cat sat", "A dog ran.", "THE CAT SAT!"]
    assert seam.dedup(texts) == [0, 2]


def test_near_dedup_and_clusters():
    base = " ".join(f"word{i % 37} token{i % 11}" for i in range(200))
    edited = base.replace("word5 ", "WORD5x ", 1)
    other = " ".join(f"other{i} thing{i % 7}" for i in range(200))
    texts = [base, other, edited]
    assert seam.dedup(texts, near=True) == [0, 1]
    assert seam.clusters(texts) == [0, 1, 0]


def test_validate_objects():
    good = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    bad = {"messages": [{"role": "bot", "content": "hi"}]}
    failures = seam.validate([good, bad, good], SCHEMA)
    assert [i for i, _ in failures] == [1]
    assert any("bot" in m for m in failures[0][1])


def test_validate_file_report():
    report = seam.validate_file(FIXTURES / "chat.jsonl", SCHEMA)
    assert (report["total"], report["valid"], report["invalid"], report["malformed"]) == (8, 5, 2, 1)
    assert [f["line"] for f in report["failures"]] == [5, 7, 8]


def test_bad_schema():
    with pytest.raises(seam.SeamError):
        seam.validate([{}], {"type": 12})


def test_stats():
    s = seam.stats(FIXTURES / "chat.jsonl", encoding="o200k_base")
    assert s["records"] == 8 and s["malformed"] == 1
    assert s["fields"]["messages"]["types"] == {"array": 6}
    assert s["fields"]["messages"]["tokens"]["sum"] > 0
