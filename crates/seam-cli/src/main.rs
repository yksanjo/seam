use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use seam_core::dedup::{self, NearOptions, Shingle};
use seam_core::jsonl::{self, Record};
use seam_core::stats::{self, Dist};
use seam_core::tokens::Tokenizer;
use seam_core::validate::Schema;

#[derive(Parser)]
#[command(
    name = "seam",
    version,
    about = "Dataset hygiene for LLM pipelines: validate, dedupe and count tokens in JSONL"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Validate every line against a JSON Schema. Exits non-zero on failures.
    Validate {
        file: PathBuf,
        #[arg(short, long)]
        schema: PathBuf,
        /// Errors to report per failing line.
        #[arg(long, default_value_t = 3)]
        max_errors: usize,
        /// Failing lines to print.
        #[arg(long, default_value_t = 20)]
        show: usize,
        /// Print the full report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Remove exact (default) or near-duplicate records.
    Dedup {
        file: PathBuf,
        /// Field to compare, e.g. `text` or `messages.*.content`.
        #[arg(short, long, default_value = "text")]
        field: String,
        /// Use MinHash near-duplicate detection instead of exact matching.
        #[arg(long)]
        near: bool,
        /// Jaccard similarity threshold for --near.
        #[arg(long, default_value_t = 0.8)]
        threshold: f64,
        #[arg(long, default_value_t = 128)]
        num_perm: usize,
        /// Shingle size (words, or characters with --chars).
        #[arg(long, default_value_t = 5)]
        ngram: usize,
        /// Shingle on characters instead of words.
        #[arg(long)]
        chars: bool,
        /// Where to write kept records (defaults to stdout).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Also write removed records, each with a `_dup_of` line number.
        #[arg(long)]
        removed: Option<PathBuf>,
    },
    /// Per-field statistics: presence, types, lengths, token counts.
    Stats {
        file: PathBuf,
        /// o200k_base, cl100k_base or approx.
        #[arg(short, long, default_value = "approx")]
        tokenizer: String,
        #[arg(long)]
        json: bool,
    },
    /// Count tokens in a field; optionally filter or annotate records.
    Tokens {
        file: PathBuf,
        #[arg(short, long, default_value = "text")]
        field: String,
        #[arg(short, long, default_value = "o200k_base")]
        tokenizer: String,
        /// Keep only records with at most this many tokens (requires -o).
        #[arg(long)]
        max: Option<usize>,
        /// Add the count to each written record under this key (requires -o).
        #[arg(long)]
        annotate: Option<String>,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    reset_sigpipe();
    match Cli::parse().command {
        Command::Validate {
            file,
            schema,
            max_errors,
            show,
            json,
        } => validate(&file, &schema, max_errors, show, json),
        Command::Dedup {
            file,
            field,
            near,
            threshold,
            num_perm,
            ngram,
            chars,
            output,
            removed,
        } => {
            let shingle = if chars {
                Shingle::Chars(ngram)
            } else {
                Shingle::Words(ngram)
            };
            let opts = near.then_some(NearOptions {
                threshold,
                num_perm,
                shingle,
                seed: 1,
            });
            dedup_cmd(&file, &field, opts, output, removed)
        }
        Command::Stats {
            file,
            tokenizer,
            json,
        } => stats_cmd(&file, &tokenizer, json),
        Command::Tokens {
            file,
            field,
            tokenizer,
            max,
            annotate,
            output,
        } => tokens_cmd(&file, &field, &tokenizer, max, annotate, output),
    }
}

fn read(file: &PathBuf) -> Result<Vec<Record>> {
    jsonl::read_path(file).with_context(|| format!("reading {}", file.display()))
}

fn writer(path: &Option<PathBuf>) -> Result<Box<dyn Write>> {
    Ok(match path {
        Some(p) => Box::new(BufWriter::new(
            File::create(p).with_context(|| format!("creating {}", p.display()))?,
        )),
        None => Box::new(BufWriter::new(io::stdout().lock())),
    })
}

fn validate(
    file: &PathBuf,
    schema: &PathBuf,
    max_errors: usize,
    show: usize,
    json: bool,
) -> Result<()> {
    let schema_text =
        std::fs::read_to_string(schema).with_context(|| format!("reading {}", schema.display()))?;
    let schema = Schema::parse(&schema_text)?;
    let start = Instant::now();
    let records = read(file)?;
    let report = schema.validate(&records, max_errors);
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        for f in report.failures.iter().take(show) {
            for e in &f.errors {
                println!("{}:{}: {}", file.display(), f.line, e);
            }
        }
        if report.failures.len() > show {
            println!(
                "... and {} more failing lines (use --show or --json)",
                report.failures.len() - show
            );
        }
        eprintln!(
            "seam: {} records · {} valid · {} invalid · {} malformed JSON · {:.2}s",
            report.total,
            report.valid,
            report.invalid,
            report.malformed,
            start.elapsed().as_secs_f64()
        );
    }
    if !report.is_ok() {
        std::process::exit(1);
    }
    Ok(())
}

/// Default batch size for streaming dedup. `SEAM_BATCH_BYTES` overrides it.
const BATCH_BYTES: usize = 8 << 20;

fn batch_bytes() -> usize {
    std::env::var("SEAM_BATCH_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(BATCH_BYTES)
}

/// The text dedup compares for a record. Records missing the field get a
/// unique placeholder so they're kept.
fn dedup_text(r: &Record, field: &str) -> String {
    r.value
        .as_ref()
        .ok()
        .and_then(|v| jsonl::get_text(v, field))
        .unwrap_or_else(|| format!("\u{0}missing:{}", r.line))
}

struct DedupStats {
    usable: usize,
    removed: usize,
    missing: usize,
    malformed: usize,
}

fn dedup_cmd(
    file: &PathBuf,
    field: &str,
    near: Option<NearOptions>,
    output: Option<PathBuf>,
    removed: Option<PathBuf>,
) -> Result<()> {
    let start = Instant::now();
    let mut out = writer(&output)?;
    let mut rem = match &removed {
        Some(_) => Some(writer(&removed)?),
        None => None,
    };
    // Two passes over a regular file keep memory to one batch plus a
    // signature (or hash) per record. Pipes can't be re-read, so they're
    // deduped in memory.
    let is_file = std::fs::metadata(file)
        .map(|m| m.is_file())
        .unwrap_or(false);
    let stats = if is_file {
        dedup_streaming(file, field, near.as_ref(), &mut out, rem.as_mut())
    } else {
        dedup_in_memory(file, field, near.as_ref(), &mut out, rem.as_mut())
    }
    .with_context(|| format!("deduplicating {}", file.display()))?;
    out.flush()?;
    if let Some(mut rem) = rem {
        rem.flush()?;
    }

    let mode = match near {
        Some(o) => format!("near (threshold {})", o.threshold),
        None => "exact".to_string(),
    };
    let pct = 100.0 * stats.removed as f64 / stats.usable.max(1) as f64;
    eprintln!(
        "seam: {} records · {} duplicates removed ({:.1}%, {mode}) · {} kept · {} missing '{field}' · {} malformed skipped · {:.2}s",
        stats.usable,
        stats.removed,
        pct,
        stats.usable - stats.removed,
        stats.missing,
        stats.malformed,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Write a removed record with `_dup_of` set to the line it duplicates.
fn write_removed(rem: &mut dyn Write, raw: &str, dup_of: usize) -> Result<()> {
    let mut v: serde_json::Value = serde_json::from_str(raw).unwrap_or_default();
    if let Some(obj) = v.as_object_mut() {
        obj.insert("_dup_of".into(), dup_of.into());
    }
    writeln!(rem, "{}", serde_json::to_string(&v)?)?;
    Ok(())
}

fn dedup_streaming(
    file: &PathBuf,
    field: &str,
    near: Option<&NearOptions>,
    out: &mut dyn Write,
    mut rem: Option<&mut Box<dyn Write>>,
) -> Result<DedupStats> {
    // Pass 1: line number plus hash or signature of every usable record.
    let hasher = near.map(|o| dedup::MinHasher::new(o.num_perm, o.shingle, o.seed));
    let (mut lines, mut hashes, mut sigs) = (Vec::new(), Vec::new(), Vec::new());
    let (mut missing, mut malformed) = (0, 0);
    jsonl::for_each_batch(file, batch_bytes(), |records| {
        let usable: Vec<&Record> = records.iter().filter(|r| r.value.is_ok()).collect();
        malformed += records.len() - usable.len();
        let texts: Vec<String> = usable.iter().map(|r| dedup_text(r, field)).collect();
        missing += texts.iter().filter(|t| t.starts_with('\u{0}')).count();
        match &hasher {
            Some(h) => sigs.extend(h.signatures(&texts)),
            None => hashes.extend(dedup::exact_hashes(&texts)),
        }
        lines.extend(usable.iter().map(|r| r.line));
        Ok(())
    })?;
    let result = match near {
        Some(opts) => dedup::near_from_signatures(&sigs, opts),
        None => dedup::exact_from_hashes(&hashes),
    };
    drop(sigs);
    drop(hashes);

    // Pass 2: copy kept lines through verbatim.
    let mut next = 0;
    jsonl::for_each_line(file, |line, raw| {
        if lines.get(next) != Some(&line) {
            return Ok(());
        }
        let i = next;
        next += 1;
        let res = if result.keep[i] {
            writeln!(out, "{raw}").map_err(Into::into)
        } else if let Some(rem) = rem.as_mut() {
            write_removed(rem.as_mut(), raw, lines[result.cluster[i]])
        } else {
            Ok(())
        };
        res.map_err(|e| seam_core::Error::Invalid(e.to_string()))
    })?;
    anyhow::ensure!(
        next == lines.len(),
        "{} changed while it was being deduplicated",
        file.display()
    );
    Ok(DedupStats {
        usable: lines.len(),
        removed: result.removed(),
        missing,
        malformed,
    })
}

fn dedup_in_memory(
    file: &PathBuf,
    field: &str,
    near: Option<&NearOptions>,
    out: &mut dyn Write,
    mut rem: Option<&mut Box<dyn Write>>,
) -> Result<DedupStats> {
    let records = read(file)?;
    let malformed = records.iter().filter(|r| r.value.is_err()).count();
    let usable: Vec<&Record> = records.iter().filter(|r| r.value.is_ok()).collect();
    let texts: Vec<String> = usable.iter().map(|r| dedup_text(r, field)).collect();
    let missing = texts.iter().filter(|t| t.starts_with('\u{0}')).count();
    let result = match near {
        Some(opts) => dedup::near(&texts, opts),
        None => dedup::exact(&texts),
    };
    for (i, r) in usable.iter().enumerate() {
        if result.keep[i] {
            writeln!(out, "{}", r.raw)?;
        } else if let Some(rem) = rem.as_mut() {
            write_removed(rem.as_mut(), &r.raw, usable[result.cluster[i]].line)?;
        }
    }
    Ok(DedupStats {
        usable: usable.len(),
        removed: result.removed(),
        missing,
        malformed,
    })
}

fn fmt_dist(d: &Option<Dist>) -> String {
    match d {
        Some(d) => format!(
            "p50 {:.0} · p90 {:.0} · p99 {:.0} · max {:.0}",
            d.p50, d.p90, d.p99, d.max
        ),
        None => "-".into(),
    }
}

fn stats_cmd(file: &PathBuf, tokenizer: &str, json: bool) -> Result<()> {
    let tokenizer: Tokenizer = tokenizer.parse()?;
    let records = read(file)?;
    let s = stats::compute(&records, tokenizer);
    if json {
        println!("{}", serde_json::to_string_pretty(&s)?);
        return Ok(());
    }
    println!(
        "{} records ({} malformed) · tokenizer {}",
        s.records, s.malformed, s.tokenizer
    );
    let ok = (s.records - s.malformed).max(1);
    for (name, f) in &s.fields {
        let types: Vec<String> = f.types.iter().map(|(t, n)| format!("{t}:{n}")).collect();
        println!(
            "\n{name}  ({:.1}% present · {})",
            100.0 * f.present as f64 / ok as f64,
            types.join(" ")
        );
        if f.tokens.is_some() {
            let total = f.tokens.as_ref().map(|d| d.sum).unwrap_or(0.0);
            println!("  tokens  {} · total {:.0}", fmt_dist(&f.tokens), total);
        }
        if f.chars.is_some() {
            println!("  chars   {}", fmt_dist(&f.chars));
        }
        if let Some(n) = &f.numbers {
            println!(
                "  values  min {} · mean {:.3} · max {}",
                n.min, n.mean, n.max
            );
        }
        if f.array_len.is_some() {
            println!("  length  {}", fmt_dist(&f.array_len));
        }
    }
    Ok(())
}

fn tokens_cmd(
    file: &PathBuf,
    field: &str,
    tokenizer: &str,
    max: Option<usize>,
    annotate: Option<String>,
    output: Option<PathBuf>,
) -> Result<()> {
    let tokenizer: Tokenizer = tokenizer.parse()?;
    if (max.is_some() || annotate.is_some()) && output.is_none() {
        bail!("--max and --annotate write records; pass -o <file> (or -o /dev/stdout)");
    }
    let start = Instant::now();
    let records = read(file)?;
    let usable: Vec<&Record> = records.iter().filter(|r| r.value.is_ok()).collect();
    let texts: Vec<String> = usable
        .iter()
        .map(|r| {
            r.value
                .as_ref()
                .ok()
                .and_then(|v| jsonl::get_text(v, field))
                .unwrap_or_default()
        })
        .collect();
    let counts = tokenizer.count_many(&texts);

    let dist = Dist::from_values(counts.iter().map(|&c| c as f64).collect());
    let mut dropped = 0;
    if let Some(path) = &output {
        let mut out = writer(&Some(path.clone()))?;
        for (r, &n) in usable.iter().zip(&counts) {
            if max.map(|m| n > m).unwrap_or(false) {
                dropped += 1;
                continue;
            }
            match &annotate {
                Some(key) => {
                    let mut v = r.value.clone().unwrap_or_default();
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(key.clone(), n.into());
                    }
                    writeln!(out, "{}", serde_json::to_string(&v)?)?;
                }
                None => writeln!(out, "{}", r.raw)?,
            }
        }
        out.flush()?;
    }
    eprintln!(
        "seam: {} records · field '{field}' · {} · {} · total {:.0} tokens{} · {:.2}s",
        usable.len(),
        tokenizer.name(),
        fmt_dist(&dist),
        dist.as_ref().map(|d| d.sum).unwrap_or(0.0),
        max.map(|m| format!(" · {dropped} over {m} dropped"))
            .unwrap_or_default(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Exit quietly when stdout is closed early (for example when piped into `head`) instead of
/// panicking with "broken pipe", like standard Unix tools.
fn reset_sigpipe() {
    #[cfg(unix)]
    // SAFETY: restoring the default SIGPIPE disposition at startup, before
    // any threads are spawned.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}
