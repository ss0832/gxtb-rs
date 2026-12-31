// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! The recorded formal proofs belong to the source text as it is now.
//!
//! `validation/formal/verify.py` proves statements about functions it reads
//! from `src/` and records a hash of every function and constant it used. A
//! changed function needs a new run; comments and white space do not count.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// End of the comment, string or character literal that starts at `at`.
fn skip(text: &[u8], at: usize) -> Option<usize> {
    let rest = &text[at..];
    if rest.starts_with(b"//") {
        return Some(at + rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len()));
    }
    if rest.starts_with(b"/*") {
        let (mut depth, mut end) = (1, at + 2);
        while depth > 0 {
            if text[end..].starts_with(b"/*") {
                depth += 1;
                end += 2;
            } else if text[end..].starts_with(b"*/") {
                depth -= 1;
                end += 2;
            } else {
                end += 1;
            }
        }
        return Some(end);
    }
    let quote = match rest {
        [b'"', ..] => b'"',
        // A character literal, not a lifetime.
        [b'\'', b'\\', ..] | [b'\'', _, b'\'', ..] => b'\'',
        _ => return None,
    };
    let mut end = at + 1;
    while text[end] != quote {
        end += if text[end] == b'\\' { 2 } else { 1 };
    }
    Some(end + 1)
}

/// The position after the brace that closes the one at `open`.
fn block_end(text: &[u8], open: usize) -> usize {
    let (mut depth, mut at) = (0usize, open);
    loop {
        if let Some(end) = skip(text, at) {
            at = end;
            continue;
        }
        match text[at] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        at += 1;
        if depth == 0 {
            return at;
        }
    }
}

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Starts of `words`, separated by white space, as whole words.
fn occurrences(text: &str, words: &[&str]) -> Vec<usize> {
    let bytes = text.as_bytes();
    text.match_indices(words[0])
        .filter(|&(start, _)| {
            if start > 0 && is_word(bytes[start - 1]) {
                return false;
            }
            let mut rest = &text[start..];
            for word in words {
                rest = rest.trim_start();
                let Some(after) = rest.strip_prefix(word) else {
                    return false;
                };
                if after.bytes().next().is_some_and(is_word) {
                    return false;
                }
                rest = after;
            }
            true
        })
        .map(|(start, _)| start)
        .collect()
}

/// The source with its unit-test modules blanked out.
fn without_tests(source: &str) -> String {
    let mut text = source.to_owned();
    let marker = "#[cfg(test)]";
    let mut from = 0;
    while let Some(found) = text[from..].find(marker) {
        let start = from + found;
        let open = text[start..].find('{').map(|at| start + at);
        from = start + marker.len();
        let Some(open) = open else { break };
        let head = &text[from..open];
        let words: Vec<&str> = head.split_whitespace().collect();
        let module = matches!(words[..], ["mod", _])
            || matches!(words[..], [seen, "mod", _] if seen.starts_with("pub"));
        if module {
            let end = block_end(text.as_bytes(), open);
            let blank: String = text[start..end]
                .chars()
                .map(|c| if c == '\n' { '\n' } else { ' ' })
                .collect();
            text.replace_range(start..end, &blank);
        }
    }
    text
}

fn function<'a>(text: &'a str, name: &str, within: &str) -> Option<&'a str> {
    let bytes = text.as_bytes();
    let mut regions = vec![(0, text.len())];
    if !within.is_empty() {
        regions = text
            .match_indices(within)
            .filter_map(|(start, _)| {
                let rest = &text[start + within.len()..];
                if rest.bytes().next().is_some_and(is_word) {
                    return None;
                }
                let open = rest.find(['{', ';'])?;
                let open = start + within.len() + open;
                (bytes[open] == b'{').then(|| (start, block_end(bytes, open)))
            })
            .collect();
    }
    let mut starts: Vec<usize> = occurrences(text, &["fn", name])
        .into_iter()
        .filter(|start| {
            regions
                .iter()
                .any(|(low, high)| (low..high).contains(&start))
        })
        .collect();
    starts.dedup();
    let [start] = starts[..] else { return None };
    let open = start + text[start..].find('{')?;
    Some(&text[start..block_end(bytes, open)])
}

fn constant<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let start = ["const", "static"]
        .iter()
        .flat_map(|word| occurrences(text, &[word, name]))
        .min()?;
    let mut depth = 0;
    for (at, byte) in text.bytes().enumerate().skip(start) {
        match byte {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b';' if depth == 0 => return Some(&text[start..=at]),
            _ => {}
        }
    }
    None
}

/// FNV-1a over the text without comments and white space.
fn hash(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let mut value = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |part: &[u8]| {
        for &byte in part {
            value = (value ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    let mut at = 0;
    while at < bytes.len() {
        if let Some(end) = skip(bytes, at) {
            if bytes[at] != b'/' {
                feed(&bytes[at..end]);
            }
            at = end;
        } else {
            if !bytes[at].is_ascii_whitespace() {
                feed(&bytes[at..=at]);
            }
            at += 1;
        }
    }
    value
}

#[test]
fn recorded_proofs_match_the_current_source() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let record = fs::read_to_string(root.join("validation/formal/proved-sources.txt")).unwrap();
    let mut files = BTreeMap::new();
    let (mut checked, mut stale) = (0, Vec::new());
    for line in record.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<&str> = line.split(" | ").collect();
        let [expected, path, name, within, claims] = fields[..] else {
            panic!("unreadable line: {line}");
        };
        let text = files
            .entry(path)
            .or_insert_with(|| without_tests(&fs::read_to_string(root.join(path)).unwrap()));
        let found = match name.strip_prefix("const ") {
            Some(name) => constant(text, name),
            None => function(text, name, within),
        };
        checked += 1;
        if found.map(|text| format!("{:016x}", hash(text))).as_deref() != Some(expected) {
            stale.push(format!("{path}: {name} (used by {claims})"));
        }
    }
    assert!(checked > 100, "only {checked} items are recorded");
    assert!(
        stale.is_empty(),
        "these sources changed after the last proof run; run \
         `python3 validation/formal/verify.py --write` and read its report:\n{}",
        stale.join("\n")
    );
}
