//! Python bindings for seam. Heavy work runs with the GIL released.

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use seam_core::dedup::{self, NearOptions, Shingle};
use seam_core::jsonl;
use seam_core::stats;
use seam_core::tokens::Tokenizer;
use seam_core::validate::Schema;

create_exception!(
    _seam,
    SeamError,
    PyException,
    "Raised for invalid schemas, files or options."
);

fn err(e: seam_core::Error) -> PyErr {
    SeamError::new_err(e.to_string())
}

fn tokenizer(name: &str) -> PyResult<Tokenizer> {
    name.parse()
        .map_err(|e: seam_core::Error| PyValueError::new_err(e.to_string()))
}

/// Count tokens for each string, in parallel.
#[pyfunction]
#[pyo3(signature = (texts, encoding="o200k_base"))]
fn count_tokens(py: Python<'_>, texts: Vec<String>, encoding: &str) -> PyResult<Vec<usize>> {
    let t = tokenizer(encoding)?;
    Ok(py.detach(|| t.count_many(&texts)))
}

/// Duplicate detection. Returns ``(keep, cluster)`` lists: ``keep[i]`` is
/// False for duplicates of an earlier text and ``cluster[i]`` is the index of
/// the earliest text in i's group.
#[pyfunction]
#[pyo3(signature = (texts, near=false, threshold=0.8, num_perm=128, ngram=5, chars=false, seed=1))]
#[allow(clippy::too_many_arguments)]
fn dedup_texts(
    py: Python<'_>,
    texts: Vec<String>,
    near: bool,
    threshold: f64,
    num_perm: usize,
    ngram: usize,
    chars: bool,
    seed: u64,
) -> PyResult<(Vec<bool>, Vec<usize>)> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(PyValueError::new_err("threshold must be between 0 and 1"));
    }
    let result = py.detach(|| {
        if near {
            let shingle = if chars {
                Shingle::Chars(ngram)
            } else {
                Shingle::Words(ngram)
            };
            dedup::near(
                &texts,
                &NearOptions {
                    threshold,
                    num_perm,
                    shingle,
                    seed,
                },
            )
        } else {
            dedup::exact(&texts)
        }
    });
    Ok((result.keep, result.cluster))
}

/// Validate JSON strings against a JSON Schema (given as a JSON string).
/// Returns a list of ``(index, [messages])`` for failing items.
#[pyfunction]
#[pyo3(signature = (items, schema, max_errors=3))]
fn validate_json(
    py: Python<'_>,
    items: Vec<String>,
    schema: &str,
    max_errors: usize,
) -> PyResult<Vec<(usize, Vec<String>)>> {
    let schema = Schema::parse(schema).map_err(err)?;
    let content = items.join("\n");
    let report = py.detach(|| schema.validate(&jsonl::parse_str(&content), max_errors));
    // parse_str numbers lines from 1; items can't contain raw newlines
    // because they're JSON documents serialised on one line.
    Ok(report
        .failures
        .into_iter()
        .map(|f| (f.line - 1, f.errors))
        .collect())
}

/// Validate a JSONL file. Returns the report as a JSON string.
#[pyfunction]
#[pyo3(signature = (path, schema, max_errors=3))]
fn validate_file(
    py: Python<'_>,
    path: std::path::PathBuf,
    schema: &str,
    max_errors: usize,
) -> PyResult<String> {
    let schema = Schema::parse(schema).map_err(err)?;
    let report = py
        .detach(|| jsonl::read_path(&path).map(|r| schema.validate(&r, max_errors)))
        .map_err(err)?;
    serde_json::to_string(&report).map_err(|e| SeamError::new_err(e.to_string()))
}

/// Per-field statistics for a JSONL file, as a JSON string.
#[pyfunction]
#[pyo3(signature = (path, encoding="approx"))]
fn stats_file(py: Python<'_>, path: std::path::PathBuf, encoding: &str) -> PyResult<String> {
    let t = tokenizer(encoding)?;
    let s = py
        .detach(|| jsonl::read_path(&path).map(|r| stats::compute(&r, t)))
        .map_err(err)?;
    serde_json::to_string(&s).map_err(|e| SeamError::new_err(e.to_string()))
}

#[pymodule]
fn _seam(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(count_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(dedup_texts, m)?)?;
    m.add_function(wrap_pyfunction!(validate_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_file, m)?)?;
    m.add_function(wrap_pyfunction!(stats_file, m)?)?;
    m.add("SeamError", m.py().get_type::<SeamError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
