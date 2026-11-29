// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! SEMI-ANALYTIC frozen-density H0-anisotropy Hessian (step 4).
//!
//! DEPENDENCY INVENTORY (the plan's Stage-4 precondition): the anisotropy
//! operator and its first-derivative buffers are built by
//! `resolve_generated_h0_anisotropy(parameters, molecule, shell_basis,
//! qvszp_basis_coordination_derivatives, options, nao)` -- geometry-explicit
//! inputs ONLY (pair dipole scales, vdW reference distances, the q-vSZP shell
//! basis and its basis-CN response). NO density or Mulliken-charge input, so
//! at fixed P the COMPLETE frozen block is the Jacobian of the production
//! gradient row `g_a = Tr(P * dH_aniso_a)` (calculator/mod.rs contracts the
//! state buffer with the density), with the buffers rebuilt at each displaced
//! geometry: no hidden charge channel exists.
//!
//! The block is the central difference of that ANALYTIC row over the outer
//! geometry (the same semi-analytic row-FD pattern as the AES and unified
//! lambda+ri blocks); step sweep + antisymmetry are reported in the test.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// The analytic frozen-P H0-anisotropy gradient row at one geometry:
/// `row_a = Tr(P0 * dH_aniso_a)` with the buffers from the displaced state.
pub(crate) fn h0_anisotropy_frozen_gradient_row(
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<Vec<f64>> {
    let derivatives = generated
        .electronic_state
        .h0_anisotropy_derivatives
        .as_ref()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "H0-anisotropy frozen row: derivative buffers missing".to_string(),
            )
        })?;
    derivatives
        .iter()
        .map(|derivative| density.trace_product(derivative))
        .collect()
}

/// The frozen-P H0-anisotropy ENERGY at one geometry (for the FD tests):
/// `E = Tr(P0 * H_aniso(R'))`.
#[cfg(test)]
pub(crate) fn h0_anisotropy_frozen_energy(
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<f64> {
    let matrix = generated
        .electronic_state
        .h0_anisotropy
        .as_ref()
        .ok_or_else(|| {
            GxtbError::InvalidInput("H0-anisotropy frozen energy: matrix missing".to_string())
        })?;
    density.trace_product(matrix)
}

/// SEMI-ANALYTIC frozen-density H0-anisotropy Hessian: central difference of
/// the analytic frozen-P row over the outer geometry. Returns the RAW
/// (unsymmetrized) Jacobian.
#[cfg_attr(not(test), allow(dead_code))] // row-FD GATE REFERENCE (production is fully analytic)
pub(crate) fn h0_anisotropy_frozen_density_hessian_semianalytic(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    fd_step: f64,
) -> Result<Matrix> {
    let ndof = 3 * molecule.len();
    // Shared owner: the local three-liner this replaces dropped the lattice,
    // which silently differentiates the MOLECULAR branch for a periodic input.
    let displaced = |component: usize, delta: f64| -> Result<Molecule> {
        crate::hessian::frozen_row::displaced_preserving_cell(molecule, component, delta)
    };
    let mut hessian = Matrix::zeros(ndof, ndof);
    for b in 0..ndof {
        let gen_plus = calculator.generate_scf_state(&displaced(b, fd_step)?, options.clone())?;
        let gen_minus = calculator.generate_scf_state(&displaced(b, -fd_step)?, options.clone())?;
        let row_plus = h0_anisotropy_frozen_gradient_row(&gen_plus, density)?;
        let row_minus = h0_anisotropy_frozen_gradient_row(&gen_minus, density)?;
        for a in 0..ndof {
            hessian[(a, b)] = (row_plus[a] - row_minus[a]) / (2.0 * fd_step);
        }
    }
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.43, 1.06]),
                atom(1, [-0.17, -1.40, 1.05]),
            ],
            0,
        )
        .expect("water molecule")
    }

    fn calculator() -> GxtbCalculator {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(parameters)
    }

    /// Stage-4 decisive test: (a) the analytic row (Tr(P0 dH_a), the production
    /// gradient contraction) must match a central FD of Tr(P0 H_aniso(R'));
    /// (b) the semi-analytic block must match a 4-corner frozen-P energy FD for
    /// every (a,b); raw antisymmetry reported.
    #[test]
    fn h0_anisotropy_frozen_hessian_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let options = GeneratedScfOptions::default();
        assert!(
            options.include_h0_anisotropy,
            "default must include the term"
        );
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let ndof = 3 * molecule.len();

        let e0 = h0_anisotropy_frozen_energy(&generated, &density).expect("frozen energy");
        assert!(
            e0.abs() > 1.0e-8,
            "H0-anisotropy energy vacuously small ({e0:.3e})"
        );

        let displaced_gen = |displacements: &[(usize, f64)]| -> GeneratedScfState {
            let mut atoms = molecule.atoms().to_vec();
            for &(component, delta) in displacements {
                atoms[component / 3].position[component % 3] += delta;
            }
            let mol = Molecule::with_charge_and_multiplicity(
                atoms,
                molecule.total_charge(),
                molecule.spin_multiplicity(),
            )
            .expect("displaced molecule");
            calc.generate_scf_state(&mol, options.clone())
                .expect("displaced scf")
        };
        let energy = |displacements: &[(usize, f64)]| -> f64 {
            h0_anisotropy_frozen_energy(&displaced_gen(displacements), &density)
                .expect("frozen energy")
        };

        // (a) First-derivative gate.
        let row0 = h0_anisotropy_frozen_gradient_row(&generated, &density).expect("row");
        let hg = 1.0e-3;
        let mut worst_row = 0.0_f64;
        for a in 0..ndof {
            let fd = (energy(&[(a, hg)]) - energy(&[(a, -hg)])) / (2.0 * hg);
            worst_row = worst_row.max((row0[a] - fd).abs());
            assert!(
                (row0[a] - fd).abs() < 2.0e-7 + 1.0e-5 * fd.abs(),
                "H0-anisotropy frozen row [{a}]: analytic {:.8e} vs FD {fd:.8e}",
                row0[a]
            );
        }
        eprintln!("H0-anisotropy row gate: worst |analytic - FD| = {worst_row:.3e}");

        // (b) The block vs a 4-corner energy FD.
        let analytic = h0_anisotropy_frozen_density_hessian_semianalytic(
            &calc, &molecule, &options, &density, 1.0e-3,
        )
        .expect("h0 anisotropy hessian");
        let mut max_asym = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_asym = max_asym.max((analytic[(a, b)] - analytic[(b, a)]).abs());
            }
        }
        eprintln!("H0-anisotropy block antisymmetry (pre-symmetrization): {max_asym:.3e}");
        assert!(
            max_asym < 1.0e-6,
            "H0-anisotropy block antisymmetry {max_asym:.3e}"
        );

        let h = 1.5e-3;
        let mut worst = 0.0_f64;
        for a in 0..ndof {
            for b in a..ndof {
                let epp = energy(&[(a, h), (b, h)]);
                let epm = energy(&[(a, h), (b, -h)]);
                let emp = energy(&[(a, -h), (b, h)]);
                let emm = energy(&[(a, -h), (b, -h)]);
                let fd = (epp - epm - emp + emm) / (4.0 * h * h);
                let got = 0.5 * (analytic[(a, b)] + analytic[(b, a)]);
                worst = worst.max((fd - got).abs());
                assert!(
                    (fd - got).abs() < 5.0e-5 + 5.0e-3 * got.abs(),
                    "H0-anisotropy frozen Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
                );
            }
        }
        eprintln!("H0-anisotropy frozen block: worst |analytic - FD| = {worst:.3e}");
    }
}
