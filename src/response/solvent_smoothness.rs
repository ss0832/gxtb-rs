// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! How far the implicit solvent models are smooth, and the warning that third
//! and fourth nuclear derivatives carry when they are not smooth that far.
//!
//! The values are not changed. ALPB grades each surface point of the
//! solvent-accessible area with a cubic switch whose first derivative
//! vanishes at both edges of the smoothing shell (`solvation::sasa`), so
//! the energy is `C¹` there. The CPCM cavity of CPCM and CPCM-X uses the
//! quintic smoothstep (`solvation::cpcm`), `C²` and no more. Away from those
//! edges every derivative is the exact derivative of the model at the
//! geometry; across them the third (ALPB: already the second) derivative
//! jumps, so a cubic or quartic tensor describes the surface only up to the
//! nearest edge, and an anharmonic expansion (VPT2) that leans on it can be
//! wrong without anything in the numbers showing it. The Hessian is not
//! warned about (a coordinator decision of 2026-12-30): harmonic
//! frequencies are read at the geometry itself, where the derivative is
//! defined.

use crate::integrals::GeneratedScfOptions;
use crate::solvation::SolvationMethod;

/// The order of a nuclear derivative that the warning speaks of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NuclearOrder {
    /// Third derivatives (cubic force constants).
    Third,
    /// Fourth derivatives (quartic force constants).
    Fourth,
}

/// The fixed, searchable start of the warning line.
pub const PREFIX: &str = "WARNING [solvation]";

/// The warning for nuclear derivatives of `order` under the solvent model of
/// `scf_options`, or `None` in the gas phase.
#[must_use]
pub fn higher_derivative_warning(
    scf_options: &GeneratedScfOptions,
    order: NuclearOrder,
) -> Option<String> {
    let request = scf_options.solvation.as_ref()?;
    let what = match order {
        NuclearOrder::Third => "third nuclear derivatives (cubic force constants)",
        NuclearOrder::Fourth => "fourth nuclear derivatives (quartic force constants)",
    };
    let (model, smooth) = if request.cpcmx.is_some() {
        ("CPCM-X", "the second")
    } else {
        match request.method {
            SolvationMethod::Alpb => ("ALPB", "the first"),
            SolvationMethod::Cpcm => ("CPCM", "the second"),
        }
    };
    Some(format!(
        "{PREFIX} {what} with {model}: the solvent cavity is smooth only to {smooth} \
         derivative, so these values are exact at this geometry but can jump where a cavity \
         point crosses a switching edge; an anharmonic result (VPT2) built on them can be \
         wrong without a sign in the numbers"
    ))
}

/// Emit the warning through the library's warning sink, once per call site.
pub fn warn_higher_derivatives(scf_options: &GeneratedScfOptions, order: NuclearOrder) {
    if let Some(line) = higher_derivative_warning(scf_options, order) {
        crate::diagnostics::warning_sink::emit(&line);
    }
}
