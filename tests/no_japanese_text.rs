// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The code base is written in English only: no text file of the source
//! tree (code, comments, messages, documents, tests, data in text form)
//! carries a Japanese character, so neither the crate, the wheel nor a
//! source archive built from the tree does.
//!
//! The characters are named by their Unicode blocks, not written out, so
//! this file passes its own check. Binary files are skipped: the `.gxnn`
//! model files by name, and any file that is not UTF-8 or has a NUL byte in
//! its first 8 KiB. Build output (`target`) and hidden directories are
//! skipped too.

use std::path::{Path, PathBuf};

/// The Unicode blocks that Japanese text is written in (inclusive ranges).
const JAPANESE_BLOCKS: [(&str, u32, u32); 9] = [
    ("CJK symbols and punctuation", 0x3000, 0x303F),
    ("Hiragana", 0x3040, 0x309F),
    ("Katakana", 0x30A0, 0x30FF),
    ("Katakana phonetic extensions", 0x31F0, 0x31FF),
    ("CJK unified ideographs extension A", 0x3400, 0x4DBF),
    ("CJK unified ideographs", 0x4E00, 0x9FFF),
    ("CJK compatibility ideographs", 0xF900, 0xFAFF),
    ("Halfwidth and fullwidth forms", 0xFF00, 0xFFEF),
    ("CJK unified ideographs extension B and later", 0x20000, 0x323AF),
];

fn japanese_block(c: char) -> Option<&'static str> {
    let code = u32::from(c);
    JAPANESE_BLOCKS.iter().find(|(_, lo, hi)| (*lo..=*hi).contains(&code)).map(|(name, _, _)| *name)
}

fn text_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(kind) = entry.file_type() else { continue };
        if kind.is_dir() {
            if !name.starts_with('.') && name != "target" {
                text_files(&path, out);
            }
        } else if kind.is_file() && !name.ends_with(".gxnn") {
            out.push(path);
        }
    }
}

/// `(line, column, block)` of the first Japanese character of each line
/// that has one; `None` for a binary file.
fn findings(bytes: &[u8]) -> Option<Vec<(usize, usize, &'static str)>> {
    if bytes[..bytes.len().min(8192)].contains(&0) {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    Some(
        text.lines()
            .enumerate()
            .filter_map(|(n, line)| {
                line.chars()
                    .enumerate()
                    .find_map(|(col, c)| japanese_block(c).map(|block| (n + 1, col + 1, block)))
            })
            .collect(),
    )
}

#[test]
fn no_text_file_of_the_tree_carries_a_japanese_character() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    text_files(root, &mut files);
    files.sort();
    let mut checked = 0usize;
    let mut found = Vec::new();
    for path in &files {
        let Ok(bytes) = std::fs::read(path) else { continue };
        let Some(hits) = findings(&bytes) else { continue };
        checked += 1;
        for (line, column, block) in hits {
            found.push(format!("{}:{line}:{column}: {block}", path.strip_prefix(root).unwrap_or(path).display()));
        }
    }
    // The walk must have reached the tree: the sources, the change log and
    // the Python package are all text.
    for must in ["src/lib.rs", "Cargo.toml", "README.md", "python/gxtb_rs/__init__.py"] {
        assert!(
            files.iter().any(|p| p.ends_with(must)),
            "the walk did not reach {must}; it saw {checked} text files"
        );
    }
    assert!(checked > 500, "only {checked} text files were checked");
    assert!(found.is_empty(), "Japanese characters in {} lines:\n{}", found.len(), found.join("\n"));
}

#[test]
fn every_block_is_caught_at_both_ends_and_its_neighbours_are_not() {
    for (name, lo, hi) in JAPANESE_BLOCKS {
        for code in [lo, (lo + hi) / 2, hi] {
            let c = char::from_u32(code).expect("a scalar value");
            assert_eq!(japanese_block(c), Some(name), "U+{code:04X}");
            let line = format!("let message = \"abc{c}def\";\nnext line\n");
            assert_eq!(findings(line.as_bytes()), Some(vec![(1, 19, name)]), "U+{code:04X} in a line");
        }
        for code in [lo - 1, hi + 1] {
            let Some(c) = char::from_u32(code) else { continue };
            if JAPANESE_BLOCKS.iter().any(|(_, l, h)| (*l..=*h).contains(&code)) {
                continue; // adjacent blocks
            }
            assert_eq!(japanese_block(c), None, "U+{code:04X} lies outside every block");
        }
    }
    // Text in other scripts that the sources do use is not flagged.
    for ok in ["plain ASCII", "Å bohr³ α β γ ω ∂ ≤ → ±", "Schrödinger, naïve, façade"] {
        assert_eq!(findings(ok.as_bytes()), Some(vec![]), "{ok}");
    }
    // A NUL byte marks a binary file.
    assert_eq!(findings(b"\0binary"), None);
}
