//! Per-field dataset statistics.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::Serialize;
use serde_json::Value;

use crate::jsonl::Record;
use crate::tokens::Tokenizer;

/// Summary of a numeric distribution.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Dist {
    pub min: f64,
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
    pub sum: f64,
}

impl Dist {
    pub fn from_values(mut values: Vec<f64>) -> Option<Dist> {
        if values.is_empty() {
            return None;
        }
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |p: f64| values[((values.len() - 1) as f64 * p).round() as usize];
        let sum: f64 = values.iter().sum();
        Some(Dist {
            min: values[0],
            mean: sum / values.len() as f64,
            p50: pct(0.5),
            p90: pct(0.9),
            p99: pct(0.99),
            max: values[values.len() - 1],
            sum,
        })
    }
}

/// Statistics for one top-level field.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct FieldStats {
    /// Records where the field exists (including null).
    pub present: usize,
    pub null: usize,
    /// JSON type name -> count.
    pub types: BTreeMap<String, usize>,
    /// Character lengths of string values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chars: Option<Dist>,
    /// Token counts of string values (or of all strings inside arrays and
    /// objects, e.g. a `messages` list).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Dist>,
    /// Numeric values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub numbers: Option<Dist>,
    /// Lengths of array values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub array_len: Option<Dist>,
}

/// Whole-dataset statistics.
#[derive(Debug, Clone, Serialize)]
pub struct Stats {
    pub records: usize,
    pub malformed: usize,
    pub tokenizer: String,
    pub fields: BTreeMap<String, FieldStats>,
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn all_strings<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Array(items) => items.iter().for_each(|i| all_strings(i, out)),
        Value::Object(map) => map.values().for_each(|i| all_strings(i, out)),
        _ => {}
    }
}

/// Compute statistics over parsed records. Token counts run in parallel.
pub fn compute(records: &[Record], tokenizer: Tokenizer) -> Stats {
    struct Obs<'a> {
        field: &'a str,
        value: &'a Value,
    }
    let objects: Vec<&serde_json::Map<String, Value>> = records
        .iter()
        .filter_map(|r| r.value.as_ref().ok().and_then(|v| v.as_object()))
        .collect();
    let malformed = records.iter().filter(|r| r.value.is_err()).count();

    let observations: Vec<Obs> = objects
        .iter()
        .flat_map(|m| {
            m.iter().map(|(k, v)| Obs {
                field: k.as_str(),
                value: v,
            })
        })
        .collect();

    // Token counting is the expensive part: do it in parallel up front.
    let token_counts: Vec<Option<usize>> = observations
        .par_iter()
        .map(|o| match o.value {
            Value::String(s) => Some(tokenizer.count(s)),
            Value::Array(_) | Value::Object(_) => {
                let mut strings = Vec::new();
                all_strings(o.value, &mut strings);
                (!strings.is_empty()).then(|| strings.iter().map(|s| tokenizer.count(s)).sum())
            }
            _ => None,
        })
        .collect();

    #[derive(Default)]
    struct Acc {
        present: usize,
        null: usize,
        types: BTreeMap<String, usize>,
        chars: Vec<f64>,
        tokens: Vec<f64>,
        numbers: Vec<f64>,
        array_len: Vec<f64>,
    }
    let mut acc: BTreeMap<String, Acc> = BTreeMap::new();
    for (o, tokens) in observations.iter().zip(token_counts) {
        let a = acc.entry(o.field.to_string()).or_default();
        a.present += 1;
        *a.types.entry(type_name(o.value).to_string()).or_default() += 1;
        match o.value {
            Value::Null => a.null += 1,
            Value::String(s) => a.chars.push(s.chars().count() as f64),
            Value::Number(n) => a.numbers.extend(n.as_f64()),
            Value::Array(items) => a.array_len.push(items.len() as f64),
            _ => {}
        }
        if let Some(t) = tokens {
            a.tokens.push(t as f64);
        }
    }

    let fields = acc
        .into_iter()
        .map(|(k, a)| {
            (
                k,
                FieldStats {
                    present: a.present,
                    null: a.null,
                    types: a.types,
                    chars: Dist::from_values(a.chars),
                    tokens: Dist::from_values(a.tokens),
                    numbers: Dist::from_values(a.numbers),
                    array_len: Dist::from_values(a.array_len),
                },
            )
        })
        .collect();

    Stats {
        records: records.len(),
        malformed,
        tokenizer: tokenizer.name().to_string(),
        fields,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jsonl::parse_str;

    #[test]
    fn computes_field_stats() {
        let data = concat!(
            r#"{"text":"a b c d","score":1,"tags":["x"]}"#,
            "\n",
            r#"{"text":"hello","score":3,"tags":[]}"#,
            "\n",
            r#"{"text":null,"messages":[{"content":"one two"}]}"#,
            "\n",
            "oops\n",
        );
        let s = compute(&parse_str(data), Tokenizer::Approx);
        assert_eq!(s.records, 4);
        assert_eq!(s.malformed, 1);
        let text = &s.fields["text"];
        assert_eq!((text.present, text.null), (3, 1));
        assert_eq!(text.types["string"], 2);
        assert_eq!(text.chars.as_ref().unwrap().max, 7.0);
        let score = s.fields["score"].numbers.as_ref().unwrap();
        assert_eq!((score.min, score.max, score.mean), (1.0, 3.0, 2.0));
        assert_eq!(s.fields["tags"].array_len.as_ref().unwrap().max, 1.0);
        assert_eq!(s.fields["messages"].tokens.as_ref().unwrap().sum, 2.0);
    }

    #[test]
    fn percentiles() {
        let d = Dist::from_values((1..=100).map(|v| v as f64).collect()).unwrap();
        assert_eq!((d.p50, d.p90, d.p99, d.max), (51.0, 90.0, 99.0, 100.0));
    }
}
