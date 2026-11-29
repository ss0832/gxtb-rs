// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Raw response derivatives as a library REPORT (`--response-save`, design §11c).
//!
//! Three tensors, all in the AO basis and atomic units:
//!
//! - `U^F` — the CPHF orbital-rotation amplitudes for the three field
//!   directions (occ × virt per direction, per spin channel when open shell),
//! - `dP/dF` — the total density response to a uniform field (3 × nao × nao),
//! - `dP/dR` — the density response to nuclear displacement (3N × nao × nao).
//!
//! # The two refusals, and why they are refusals rather than approximations
//!
//! `dP/dR` is skipped, with the reason stated, in two cases:
//!
//! 1. **Under an NN model.** The geometry response of the parameter shifts
//!    (`dΔp/dR`) is not in this pipeline, so a fixed-shift `dP/dR` would
//!    silently disagree with the CONSISTENT forces the same run reports.
//! 2. **Open shell.** The UCPHF geometry-response export is deferred.
//!
//! `U^F` and `dP/dF` are exact under an NN model, because the shifts do not
//! depend on the field: the fixed-shift field response IS the model's field
//! response.
//!
//! The whole entry point is molecular-only — the field coupling uses the
//! position operator, which has no well-defined matrix elements on the
//! Born-von-Kármán torus (the same reason the static polarizability refuses a
//! cell). The PERIODIC field response is a different construction and it
//! exists: the periodic electric-field response solves it through the `d/dk` operator and reports the
//! dielectric tensor, the Born effective charges and the Berry polarization
//! ([`crate::dfpt::report`]).

use std::path::{Path, PathBuf};

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::polarizability::{FieldResponse, Polarizability};

/// The response derivatives of one geometry, plus the narration explaining
/// anything that was withheld.
#[derive(Debug)]
pub struct ResponseDerivatives {
    /// The static polarizability that falls out of the same CPHF solve.
    pub polarizability: Polarizability,
    /// `U^F` and `dP/dF` (see [`FieldResponse`]).
    pub field: FieldResponse,
    /// `dP/dR`, coordinate `a = 3*atom + axis`; `None` when withheld (see the
    /// module docs — the reason is in `messages`).
    pub density_geometry: Option<Vec<Matrix>>,
    /// Files written when a save prefix was given.
    pub written: Vec<PathBuf>,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that crossed a threshold — here, the reason
    /// `density_geometry` is `None` whenever `dP/dR` was withheld.
    pub warnings: Vec<String>,
}

/// Compute `U^F`, `dP/dF` and (when available) `dP/dR`.
///
/// `save_prefix` writes the same text exports the CLI's `--response-save`
/// produces and records the paths in `written`; pass `None` to keep everything
/// in memory. `nn_shifts_active` tells the routine that a neural-network model
/// is installed on `scf_options`, which withholds `dP/dR` — the caller knows
/// this and the options struct does not carry it.
pub fn response_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    save_prefix: Option<&Path>,
    nn_shifts_active: bool,
) -> Result<ResponseDerivatives> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            // Named `--response-save`, on a library entry
            // point reached from the CLI, `gxtb_rs.response_derivatives` and
            // `GxTB.get_response_derivatives` alike — a Python caller was
            // told to fix a flag they never typed. The cause is also stated
            // in full now: the periodic field response EXISTS, it is just a
            // different object (a review).
            "the response derivatives (U^F, dP/dF, dP/dR) are molecular only: the field \
             coupling is the position-operator term -F.r, and r has no well-defined matrix \
             elements on the Born-von-Karman torus (the same reason the static \
             polarizability refuses a cell). The PERIODIC field response is the periodic electric-field response \
             d/dk construction, reported as the dielectric tensor, the Born effective \
             charges and the Berry polarization"
                .to_string(),
        ));
    }
    let mut log = ReportLog::new();
    let mut written = Vec::new();
    // Field response (U^F, dP/dF): its own SCF without derivative
    // buffers, both spin cases. Exact under --nn too — the shifts do
    // not depend on the field, so the fixed-shift field response IS
    // the model's field response.
    let mut response_options = scf_options.clone();
    response_options.include_derivative_buffers = false;
    let mut response_state = calculator.generate_scf_state(molecule, response_options.clone())?;
    let (polarizability, field_response) =
        crate::response::polarizability::static_polarizability_and_response(
            &mut response_state,
            &response_options,
        )?;
    if let Some(prefix) = save_prefix {
        for path in crate::output::response::write_field_response(prefix, &field_response)? {
            log.say(format!("response: written {}", path.display()));
            written.push(path);
        }
    }
    // dP/dR: closed-shell only, and NOT under an NN model — the geometry
    // response of the shifts (dDp/dR) is not in this pipeline, so a
    // fixed-shift dP/dR would silently disagree with the consistent
    // forces the same run reports.
    let density_geometry = if nn_shifts_active {
        // `warn`, not `say`: a WITHHELD tensor is a verdict, and the design notes 11c's
        // rule is that a verdict cannot exist on one surface and not another.
        // `ReportLog::warn` writes to BOTH lists, so the CLI line is
        // byte-identical while `warnings` — the list the README and the ASE
        // docstrings tell callers to read — finally carries the reason
        // `density_geometry` came back `None`.
        log.warn(
            "response: dP/dR skipped — under --nn it would omit the d(shift)/dR \
             chain and disagree with the consistent forces",
        );
        None
    } else if response_state.electronic_state.alpha_density.is_some() {
        log.warn(
            "response: dP/dR skipped — closed-shell only (the UCPHF geometry \
             response export is deferred)",
        );
        None
    } else {
        let dp_dr = crate::response::geometry_density::density_geometry_derivatives(
            calculator,
            molecule,
            scf_options,
        )?;
        if let Some(prefix) = save_prefix {
            let path = crate::output::response::write_density_geometry(prefix, &dp_dr)?;
            log.say(format!("response: written {}", path.display()));
            written.push(path);
        }
        Some(dp_dr)
    };
    let (messages, warnings) = log.into_parts();
    Ok(ResponseDerivatives {
        polarizability,
        field: field_response,
        density_geometry,
        written,
        messages,
        warnings,
    })
}
