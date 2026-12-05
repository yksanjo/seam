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
