"""Dataset hygiene for LLM pipelines: validate, dedupe and count tokens, at Rust speed.

>>> import seam
>>> seam.count_tokens(["hello world"])
[2]
>>> keep = seam.dedup(["The cat sat.", "the cat sat", "A dog ran."])
>>> keep
[0, 2]
"""

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ._seam import SeamError, __version__
from ._seam import count_tokens as _count_tokens
from ._seam import dedup_texts as _dedup_texts
from ._seam import stats_file as _stats_file
from ._seam import validate_file as _validate_file
from ._seam import validate_json as _validate_json

__all__ = [
    "SeamError",
    "__version__",
    "clusters",
    "count_tokens",
    "dedup",
    "stats",
    "validate",
    "validate_file",
]

Schema = Union[Dict[str, Any], str]
StrPath = Union[str, "os.PathLike[str]"]


def _schema_str(schema: Schema) -> str:
    return schema if isinstance(schema, str) else json.dumps(schema)


def count_tokens(texts: Sequence[str], encoding: str = "o200k_base") -> List[int]:
    """Token count for each text. ``encoding`` is ``o200k_base``, ``cl100k_base`` or ``approx``."""
    return _count_tokens(list(texts), encoding)


def dedup(
    texts: Sequence[str],
    near: bool = False,
    threshold: float = 0.8,
    num_perm: int = 128,
    ngram: int = 5,
    chars: bool = False,
) -> List[int]:
    """Indices of texts to keep after removing duplicates.

    Exact mode compares normalized text (case, whitespace and punctuation
    ignored). ``near=True`` uses MinHash + LSH with Jaccard ``threshold`` over
    word ``ngram`` shingles (or character shingles with ``chars=True``).
    """
    keep, _ = _dedup_texts(list(texts), near, threshold, num_perm, ngram, chars)
    return [i for i, k in enumerate(keep) if k]


def clusters(
    texts: Sequence[str],
    near: bool = True,
    threshold: float = 0.8,
    num_perm: int = 128,
    ngram: int = 5,
    chars: bool = False,
) -> List[int]:
    """Cluster id for each text: the index of the earliest text in its duplicate group."""
    _, cluster = _dedup_texts(list(texts), near, threshold, num_perm, ngram, chars)
    return cluster


def validate(records: Iterable[Any], schema: Schema, max_errors: int = 3) -> List[Tuple[int, List[str]]]:
    """Validate Python objects against a JSON Schema. Returns ``[(index, messages), ...]`` for failures."""
    items = [json.dumps(r, separators=(",", ":")) for r in records]
    return _validate_json(items, _schema_str(schema), max_errors)


def validate_file(path: StrPath, schema: Schema, max_errors: int = 3) -> Dict[str, Any]:
    """Validate every line of a JSONL file. Returns the report dict."""
    return json.loads(_validate_file(os.fspath(path), _schema_str(schema), max_errors))


def stats(path: StrPath, encoding: str = "approx") -> Dict[str, Any]:
    """Per-field statistics (presence, types, char/token distributions) for a JSONL file."""
    return json.loads(_stats_file(os.fspath(path), encoding))
