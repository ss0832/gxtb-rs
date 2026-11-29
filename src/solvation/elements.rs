// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

/// Element symbols `Z = 1..86`, lowercase — wide enough for every element the
/// shipped solvent surfaces contain (they reach iodine).
pub(crate) const ELEMENT_SYMBOLS: [&str; 86] = [
    "h", "he", "li", "be", "b", "c", "n", "o", "f", "ne", "na", "mg", "al", "si", "p", "s", "cl",
    "ar", "k", "ca", "sc", "ti", "v", "cr", "mn", "fe", "co", "ni", "cu", "zn", "ga", "ge", "as",
    "se", "br", "kr", "rb", "sr", "y", "zr", "nb", "mo", "tc", "ru", "rh", "pd", "ag", "cd", "in",
    "sn", "sb", "te", "i", "xe", "cs", "ba", "la", "ce", "pr", "nd", "pm", "sm", "eu", "gd", "tb",
    "dy", "ho", "er", "tm", "yb", "lu", "hf", "ta", "w", "re", "os", "ir", "pt", "au", "hg", "tl",
    "pb", "bi", "po", "at", "rn",
];

pub(crate) fn element_number(symbol: &str) -> Option<u8> {
    let lower = symbol.trim().to_ascii_lowercase();
    ELEMENT_SYMBOLS
        .iter()
        .position(|candidate| *candidate == lower)
        .map(|index| (index + 1) as u8)
}
