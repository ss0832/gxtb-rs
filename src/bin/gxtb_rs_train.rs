// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `gxtb-rs-train` — train and evaluate NN-xTB parameter models.
//!
//! A thin `main` over [`gxtb_rs::nn::cli`]: the parser, the config schema and
//! every subcommand live in the LIBRARY so that the Python wheel's
//! `gxtb-rs-train` console script and this native binary share one
//! implementation, one help text and one set of error messages — the same
//! arrangement `gxtb-rs` and `gxtb_rs._cli` already have.
//!
//! ```text
//! cargo build --release -j 1 --bin gxtb-rs-train
//! ./target/release/gxtb-rs-train --help
//! ```
//!
//! Inference is NOT here: `gxtb-rs --nn model.gxnn structure.xyz` runs a
//! calculation with a trained checkpoint and stays in the calculation binary.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = gxtb_rs::nn::cli::main(&args);
    gxtb_rs::profiler::print_profile_report();
    std::process::exit(code);
}
