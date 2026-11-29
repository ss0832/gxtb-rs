// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Test the retained carrier-balance implementation independently of rebuilds.
// This harness includes the production Boltzmann module and exercises only the
// subset its audit needs; the rest of the module is intentionally unused.
#![allow(dead_code)]

pub use gxtb_rs::{error,matrix,scf};
pub use gxtb_rs::dfpt::{dk_sternheimer,effective_mass};
#[path="../src/dfpt/boltzmann.rs"]
mod boltzmann;
