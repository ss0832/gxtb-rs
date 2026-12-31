// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! SCF state reuse for periodic geometry trials. Only accepted geometries
//! supply guesses; rejected trials do not change the accepted electronic seed.
use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule};

#[derive(Clone)]
struct Seed {
    atoms: Vec<u8>,
    density: Option<Matrix>,
    spin: Option<(Matrix, Matrix)>,
}

pub struct PeriodicScfEvaluator<'a> {
    calculator: &'a GxtbCalculator,
    options: GeneratedScfOptions,
    accepted: Option<Seed>,
    latest: Option<Seed>,
    warm_start: bool,
    /// Number of SCF cycles at the most recent successful trial.
    pub last_scf_cycles: usize,
    /// Warm-start failures retried with the caller's original guess.
    pub cold_retries: usize,
}

impl<'a> PeriodicScfEvaluator<'a> {
    pub fn new(calculator: &'a GxtbCalculator, options: &GeneratedScfOptions) -> Self {
        Self {
            calculator,
            options: options.clone(),
            accepted: None,
            latest: None,
            warm_start: true,
            last_scf_cycles: 0,
            cold_retries: 0,
        }
    }

    /// Disable automatic guesses for independent comparisons. User-supplied
    /// initial densities in the original options are preserved.
    pub fn set_warm_start(&mut self, enabled: bool) {
        self.warm_start = enabled;
    }

    /// Commit only after the geometry optimizer accepts the latest point.
    pub fn accept_latest(&mut self) {
        self.accepted = self.latest.take();
    }

    pub fn evaluate(
        &mut self,
        molecule: &Molecule,
        stress: bool,
    ) -> Result<(f64, Vec<[f64; 3]>, [[f64; 3]; 3])> {
        if molecule.cell().is_none() {
            return Err(GxtbError::InvalidInput(
                "periodic SCF evaluator requires a cell".into(),
            ));
        }
        let mut options = self.options.clone();
        options.include_derivative_buffers = true;
        let use_seed = self.warm_start
            && self
                .accepted
                .as_ref()
                .is_some_and(|s| s.atoms == molecule.atomic_numbers());
        if use_seed {
            let seed = self.accepted.as_ref().unwrap();
            options.initial_density = seed.density.clone();
            options.initial_spin_density = seed.spin.clone();
        }
        let (point, generated) = match converged_trial(self.calculator, molecule, &options) {
            Ok(point) => point,
            Err(GxtbError::InvalidInput(message)) if use_seed && scf_failure(&message) => {
                self.cold_retries += 1;
                options = self.options.clone();
                options.include_derivative_buffers = true;
                converged_trial(self.calculator, molecule, &options)?
            }
            Err(error) => return Err(error),
        };
        let standalone_ofx =
            options.include_ofx && !(options.include_mfx && options.include_mfx_bocorr);
        let tensor = if !stress {
            [[0.0; 3]; 3]
        } else if standalone_ofx {
            super::periodic_stress(self.calculator, molecule, &options, 1.0e-4)?
        } else {
            super::periodic_stress::periodic_analytic_stress_from_state(
                self.calculator,
                molecule,
                &options,
                &generated,
            )?
        };
        let state = &generated.electronic_state;
        let spin = state
            .alpha_density
            .as_ref()
            .zip(state.beta_density.as_ref())
            .map(|(a, b)| (a.clone(), b.clone()));
        self.latest = Some(Seed {
            atoms: molecule.atomic_numbers(),
            density: if spin.is_none() {
                state.density.clone()
            } else {
                None
            },
            spin,
        });
        self.last_scf_cycles = generated
            .unrestricted_scf
            .as_ref()
            .map_or(generated.scf.cycles, |s| s.cycles);
        Ok((point.energy.free_energy(), point.gradient, tensor))
    }
}

fn converged_trial(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<(
    super::CalculationResult,
    crate::integrals::GeneratedScfState,
)> {
    let (point, generated) =
        calculator.calculate_with_generated_state(molecule, options.clone())?;
    let (converged, cycles, kind) = generated.unrestricted_scf.as_ref().map_or(
        (generated.scf.converged, generated.scf.cycles, "restricted"),
        |s| (s.converged, s.cycles, "unrestricted"),
    );
    if !generated.scc_converged || !converged {
        return Err(GxtbError::InvalidInput(format!(
            "generated {kind} SCF did not converge in {cycles} cycles during periodic relaxation"
        )));
    }
    Ok((point, generated))
}

fn scf_failure(message: &str) -> bool {
    message.starts_with("generated restricted SCF did not converge in ")
        || message.starts_with("generated unrestricted SCF did not converge in ")
        || message.starts_with("generated q-vSZP SCC did not converge in ")
}
