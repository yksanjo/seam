//! JSONL reading and field access.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use rayon::prelude::*;
use serde_json::Value;

use crate::Result;

/// One parsed line of a JSONL file.
#[derive(Debug)]
pub struct Record {
    /// 1-based line number in the source file.
    pub line: usize,
    /// The raw line (without the trailing newline).
    pub raw: String,
    /// Parsed value, or the parse error message.
    pub value: std::result::Result<Value, String>,
}

/// Read a JSONL file and parse every non-blank line in parallel.
/// Blank lines are skipped; malformed lines are kept with their error so
/// callers can report them with line numbers.
pub fn read_path(path: impl AsRef<Path>) -> Result<Vec<Record>> {
    let content = std::fs::read_to_string(path)?;
    Ok(parse_str(&content))
}

/// Parse JSONL content held in memory.
pub fn parse_str(content: &str) -> Vec<Record> {
    parse_str_from(content, 1)
}

/// Parse JSONL content whose first line is line `first_line` of a larger file.
pub fn parse_str_from(content: &str, first_line: usize) -> Vec<Record> {
    let lines: Vec<(usize, &str)> = content
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| (i + first_line, l))
        .collect();
    lines
        .par_iter()
        .map(|&(line, raw)| Record {
            line,
            raw: raw.to_string(),
            value: serde_json::from_str(raw).map_err(|e| e.to_string()),
        })
        .collect()
}

/// Read a JSONL file in batches of about `batch_bytes`, calling `f` with
/// each batch's records (parsed in parallel, line numbers file-wide).
/// Memory stays at about one batch, whatever the file size.
pub fn for_each_batch<F>(path: impl AsRef<Path>, batch_bytes: usize, mut f: F) -> Result<()>
where
    F: FnMut(Vec<Record>) -> Result<()>,
{
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut buf = String::new();
    let mut first_line = 1;
    loop {
        buf.clear();
        let mut lines = 0;
        while buf.len() < batch_bytes.max(1) {
            if reader.read_line(&mut buf)? == 0 {
                break;
            }
            lines += 1;
        }
        if lines == 0 {
            return Ok(());
        }
        f(parse_str_from(&buf, first_line))?;
        first_line += lines;
    }
}

/// Call `f(line_number, line)` for every line of a file, blank ones
/// included, without the line ending. Numbering matches [`read_path`].
pub fn for_each_line<F>(path: impl AsRef<Path>, mut f: F) -> Result<()>
where
    F: FnMut(usize, &str) -> Result<()>,
{
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut buf = String::new();
    let mut line = 0;
    loop {
        buf.clear();
        if reader.read_line(&mut buf)? == 0 {
            return Ok(());
        }
        line += 1;
        let text = buf.strip_suffix('\n').unwrap_or(&buf);
        let text = text.strip_suffix('\r').unwrap_or(text);
        f(line, text)?;
    }
}

/// Look up a field by path.
///
/// * `text` - a top-level key
/// * `meta.source` - nested objects
/// * `turns.0` - array index
/// * `messages.*.content` - every element of an array; the matches are
///   joined with newlines (handy for chat-format datasets)
///
/// Non-string leaves are rendered as JSON. Returns `None` if nothing matches.
pub fn get_text(value: &Value, path: &str) -> Option<String> {
    let mut out = Vec::new();
    collect(value, &path.split('.').collect::<Vec<_>>(), &mut out);
    if out.is_empty() {
        None
    } else {
        Some(out.join("\n"))
    }
}

fn collect(value: &Value, parts: &[&str], out: &mut Vec<String>) {
    let Some((head, rest)) = parts.split_first() else {
        match value {
            Value::Null => {}
            Value::String(s) => out.push(s.clone()),
            other => out.push(other.to_string()),
        }
        return;
    };
    match value {
        Value::Object(map) => {
            if let Some(v) = map.get(*head) {
                collect(v, rest, out);
            }
        }
        Value::Array(items) => {
            if *head == "*" {
                for item in items {
                    collect(item, rest, out);
                }
            } else if let Ok(i) = head.parse::<usize>() {
                if let Some(v) = items.get(i) {
                    collect(v, rest, out);
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_with_line_numbers_and_errors() {
        let recs = parse_str("{\"a\":1}\n\n{bad}\n{\"a\":2}\n");
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[0].line, 1);
        assert!(recs[1].value.is_err());
        assert_eq!(recs[1].line, 3);
        assert_eq!(recs[2].line, 4);
    }

    #[test]
    fn field_paths() {
        let v = json!({
            "text": "hi",
            "meta": {"source": "web", "n": 3},
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        });
        assert_eq!(get_text(&v, "text").as_deref(), Some("hi"));
        assert_eq!(get_text(&v, "meta.source").as_deref(), Some("web"));
        assert_eq!(get_text(&v, "meta.n").as_deref(), Some("3"));
        assert_eq!(get_text(&v, "messages.1.content").as_deref(), Some("a"));
        assert_eq!(get_text(&v, "messages.*.content").as_deref(), Some("q\na"));
        assert_eq!(get_text(&v, "missing"), None);
    }
}
