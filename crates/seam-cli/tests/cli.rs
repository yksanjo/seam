use std::path::PathBuf;
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

fn seam(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_seam"))
        .args(args)
        .output()
        .expect("run seam");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn validate_reports_line_numbers_and_fails() {
    let data = fixture("chat.jsonl");
    let schema = fixture("chat.schema.json");
    let (code, stdout, stderr) = seam(&[
        "validate",
        data.to_str().unwrap(),
        "-s",
        schema.to_str().unwrap(),
    ]);
    assert_eq!(code, 1);
    assert!(
        stdout.contains("chat.jsonl:5: /messages/0/role"),
        "{stdout}"
    );
    assert!(stdout.contains("chat.jsonl:7: invalid JSON"), "{stdout}");
    assert!(
        stderr.contains("5 valid · 2 invalid · 1 malformed"),
        "{stderr}"
    );
}

#[test]
fn exact_dedup_writes_kept_lines_verbatim() {
    let data = fixture("chat.jsonl");
    let (code, stdout, stderr) =
        seam(&["dedup", data.to_str().unwrap(), "-f", "messages.*.content"]);
    assert_eq!(code, 0, "{stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 6);
    let original = std::fs::read_to_string(&data).unwrap();
    assert!(
        lines.iter().all(|l| original.contains(l)),
        "kept lines must be byte-identical"
    );
    assert!(!stdout.contains("how do i reverse"));
}

#[test]
fn near_dedup_records_dup_of() {
    let data = fixture("chat.jsonl");
    let removed = std::env::temp_dir().join(format!("seam-removed-{}.jsonl", std::process::id()));
    let (code, _, stderr) = seam(&[
        "dedup",
        data.to_str().unwrap(),
        "-f",
        "messages.*.content",
        "--near",
        "--threshold",
        "0.6",
        "--removed",
        removed.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}");
    let rem = std::fs::read_to_string(&removed).unwrap();
    assert_eq!(rem.lines().count(), 2);
    assert!(rem.lines().all(|l| l.contains("\"_dup_of\":1")));
    std::fs::remove_file(removed).ok();
}

#[test]
fn tokens_filter_and_annotate() {
    let data = fixture("chat.jsonl");
    let out = std::env::temp_dir().join(format!("seam-tokens-{}.jsonl", std::process::id()));
    let (code, _, stderr) = seam(&[
        "tokens",
        data.to_str().unwrap(),
        "-f",
        "messages.*.content",
        "--max",
        "20",
        "--annotate",
        "n_tokens",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{stderr}");
    let written = std::fs::read_to_string(&out).unwrap();
    for line in written.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        assert!(v["n_tokens"].as_u64().unwrap() <= 20);
    }
    assert!(stderr.contains("over 20 dropped"), "{stderr}");
    std::fs::remove_file(out).ok();
}

#[test]
fn tokens_requires_output_for_filtering() {
    let data = fixture("chat.jsonl");
    let (code, _, stderr) = seam(&["tokens", data.to_str().unwrap(), "--max", "10"]);
    assert_ne!(code, 0);
    assert!(stderr.contains("pass -o"));
}

/// Streaming dedup (a regular file, read in tiny batches) must match the
/// in-memory path (a pipe), kept and removed output alike.
#[cfg(unix)]
#[test]
fn streaming_dedup_matches_in_memory() {
    use std::io::Write;
    use std::process::Stdio;

    let dir = std::env::temp_dir().join(format!("seam-stream-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Duplicates, near-duplicates, blank lines, malformed JSON and a
    // record missing the field, spread across many batches.
    let mut data = String::new();
    for i in 0..300 {
        match i % 7 {
            0 => data.push_str(&format!(
                "{{\"text\": \"record {} alpha beta gamma delta\"}}\n",
                i / 3
            )),
            1 => data.push_str("{\"text\": \"the same text every time\"}\n"),
            2 => data.push('\n'),
            3 => data.push_str("{broken\n"),
            4 => data.push_str("{\"other\": 1}\n"),
            5 => data.push_str(&format!(
                "{{\"text\": \"Record {}, alpha beta gamma delta!\"}}\n",
                i / 5
            )),
            _ => data.push_str(&format!(
                "{{\"text\": \"unique {i} words here and there\"}}\n"
            )),
        }
    }
    let input = dir.join("in.jsonl");
    std::fs::write(&input, &data).unwrap();

    for extra in [
        &[][..],
        &["--near", "--threshold", "0.5", "--ngram", "2"][..],
    ] {
        let run = |stream: bool| -> (String, String) {
            let removed = dir.join(format!("removed-{stream}.jsonl"));
            let mut args = vec![
                "dedup".to_string(),
                if stream {
                    input.to_str().unwrap().to_string()
                } else {
                    "/dev/stdin".to_string()
                },
                "--removed".to_string(),
                removed.to_str().unwrap().to_string(),
            ];
            args.extend(extra.iter().map(|s| s.to_string()));
            let mut child = Command::new(env!("CARGO_BIN_EXE_seam"))
                .args(&args)
                .env("SEAM_BATCH_BYTES", "100")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let mut stdin = child.stdin.take().unwrap();
            if !stream {
                stdin.write_all(data.as_bytes()).unwrap();
            }
            drop(stdin);
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            (
                String::from_utf8(out.stdout).unwrap(),
                std::fs::read_to_string(removed).unwrap(),
            )
        };
        let (kept_s, removed_s) = run(true);
        let (kept_m, removed_m) = run(false);
        assert!(!removed_s.is_empty(), "test data should contain duplicates");
        assert_eq!(kept_s, kept_m, "kept output differs ({extra:?})");
        assert_eq!(removed_s, removed_m, "removed output differs ({extra:?})");
    }
    std::fs::remove_dir_all(dir).ok();
}
