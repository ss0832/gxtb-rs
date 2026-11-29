// This file is part of gxtb-rs.
// This harness includes the production SASA module and exercises only the
// subset its audit needs; the rest of the module is intentionally unused.
#![allow(dead_code)]

pub use gxtb_rs::jet;
#[path="../src/solvation/sasa.rs"]
pub(crate) mod source_sasa;
pub mod solvation {
    pub use gxtb_rs::solvation::{model,lebedev};
}
