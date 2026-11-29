// This file is part of gxtb-rs.
// This harness includes the production optimizer and exercises only the
// subset its audit needs; the rest of the module is intentionally unused.
#![allow(dead_code)]

pub use gxtb_rs::{error, molecule, periodic};
#[path="../src/optimizer.rs"]
mod optimizer;
