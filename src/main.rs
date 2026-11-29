// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The `gxtb-rs` command-line binary.
//!
//! Everything lives in [`gxtb_rs::cli`] so the SAME code serves this native
//! binary and the `gxtb-rs` console script a `pip install gxtb-rs-python`
//! provides — one argument parser, one help text, one behaviour, instead of a
//! Rust CLI and a Python CLI drifting apart.

fn main() {
    std::process::exit(gxtb_rs::cli::run_cli(std::env::args().skip(1).collect()));
}
