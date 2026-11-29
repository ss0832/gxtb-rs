// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Audit current diagnostic literals and formatted interface registrations.
// This harness includes production source modules and exercises only the
// subset its audit needs; the rest of each module is intentionally unused.
#![allow(dead_code)]

pub use gxtb_rs::*;
#[path="../src/error.rs"]
mod source_error;
#[path="../src/features.rs"]
mod source_features;
