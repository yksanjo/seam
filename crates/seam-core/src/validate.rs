//! JSON Schema validation for every record of a dataset.

use rayon::prelude::*;
use serde::Serialize;
use serde_json::Value;

use crate::jsonl::Record;
use crate::{Error, Result};

/// Problems found on one line.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct LineErrors {
    pub line: usize,
    /// Human-readable messages, e.g. `/messages/0/role: "bot" is not one of ["user","assistant"]`.
    pub errors: Vec<String>,
}

/// Result of validating a whole dataset.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub total: usize,
    pub valid: usize,
    /// Lines that are not valid JSON.
    pub malformed: usize,
    /// Lines that are JSON but fail the schema.
    pub invalid: usize,
    /// Details for failing lines, in line order.
    pub failures: Vec<LineErrors>,
}

impl Report {
    pub fn is_ok(&self) -> bool {
        self.malformed == 0 && self.invalid == 0
    }
}

/// A compiled schema that can validate records from many threads at once.
pub struct Schema {
    validator: jsonschema::Validator,
}

impl Schema {
    pub fn new(schema: &Value) -> Result<Self> {
        let validator =
            jsonschema::validator_for(schema).map_err(|e| Error::Schema(e.to_string()))?;
        Ok(Schema { validator })
    }

    pub fn parse(schema: &str) -> Result<Self> {
        Schema::new(&serde_json::from_str(schema)?)
    }

    /// Validate one value, returning up to `max_errors` messages.
    pub fn check(&self, value: &Value, max_errors: usize) -> Vec<String> {
        self.validator
            .iter_errors(value)
            .take(max_errors)
            .map(|e| {
                let path = e.instance_path().to_string();
                if path.is_empty() {
                    e.to_string()
                } else {
                    format!("{path}: {e}")
                }
            })
            .collect()
    }

    /// Validate parsed records in parallel.
    pub fn validate(&self, records: &[Record], max_errors_per_line: usize) -> Report {
        let failures: Vec<(bool, LineErrors)> = records
            .par_iter()
            .filter_map(|r| match &r.value {
                Err(e) => Some((
                    true,
                    LineErrors {
                        line: r.line,
                        errors: vec![format!("invalid JSON: {e}")],
                    },
                )),
                Ok(v) => {
                    let errors = self.check(v, max_errors_per_line.max(1));
                    (!errors.is_empty()).then_some((
                        false,
                        LineErrors {
                            line: r.line,
                            errors,
                        },
                    ))
                }
            })
            .collect();
        let malformed = failures.iter().filter(|(m, _)| *m).count();
        let invalid = failures.len() - malformed;
        Report {
            total: records.len(),
            valid: records.len() - failures.len(),
            malformed,
            invalid,
            failures: failures.into_iter().map(|(_, f)| f).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jsonl::parse_str;

    const SCHEMA: &str = r#"{
        "type": "object",
        "required": ["messages"],
        "properties": {
            "messages": {
                "type": "array", "minItems": 1,
                "items": {
                    "type": "object", "required": ["role", "content"],
                    "properties": {"role": {"enum": ["system", "user", "assistant"]}, "content": {"type": "string"}}
                }
            }
        }
    }"#;

    #[test]
    fn reports_schema_and_json_errors() {
        let data = concat!(
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            "\n",
            r#"{"messages":[{"role":"bot","content":"hi"}]}"#,
            "\n",
            "not json\n",
            r#"{"prompt":"x"}"#,
            "\n",
        );
        let schema = Schema::parse(SCHEMA).unwrap();
        let report = schema.validate(&parse_str(data), 5);
        assert_eq!(
            (report.total, report.valid, report.invalid, report.malformed),
            (4, 1, 2, 1)
        );
        assert_eq!(
            report.failures.iter().map(|f| f.line).collect::<Vec<_>>(),
            vec![2, 3, 4]
        );
        assert!(
            report.failures[0].errors[0].starts_with("/messages/0/role"),
            "{:?}",
            report.failures[0]
        );
        assert!(report.failures[1].errors[0].starts_with("invalid JSON"));
        assert!(!report.is_ok());
    }

    #[test]
    fn bad_schema_is_an_error() {
        assert!(Schema::parse(r#"{"type": 12}"#).is_err());
    }
}
