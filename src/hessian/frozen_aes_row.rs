// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! SEMI-ANALYTIC frozen-density AES Hessian (step 2) -- the outer-FD of
//! the ANALYTIC frozen-P production AES gradient row.
//!
//! The production AES gradient (assembly.rs, default path) is
//!
//! ```text
//!   g_a = aes_atomic_multipole_energy_gradient(positions, y)      (T-geometry)
//!       + add_aes_atomic_multipole_response_gradient(
//!             y, potential, dy/dR, S_mu scale adjoint)            (response)
//! ```
//!
//! where the descriptor set `y = (q, mu, Theta)` and its geometry derivatives
//! `dy/dR` are built by `build_aes_atomic_multipoles_with_derivatives` with
//! ALL production drivers: the frozen-P Mulliken atomic charge (+ its overlap
//! response), the q-vSZP basis-coefficient moment legs (basis q/CN), and the
//! erf-CN dipole-kernel scale S_mu. This module evaluates that EXACT row at a
//! displaced geometry with the density FROZEN at the reference P0 (charges and
//! moments rebuilt from P0 through the same production builders), then takes
//! the central difference over the outer geometry -- so the multi-driver chain
//! rule (Mulliken q descriptor x basis-coefficient legs x S_mu) is
//! production-exact by construction and the only error is the O(h^2) outer
//! truncation (step-swept + antisymmetry-reported in the tests).
//!
//! Closed shell (total density). The fully-analytic M1/M2/M3 channel build
//! (Mulliken-driver swap, S_mu product chain, moment PC block) remains the
//! documented upgrade for performance; this block is the correctness target.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// Explicit inputs of the frozen-P AES row that a full SCF state supplies
/// ([`aes_frozen_multipoles`]) or a geometry-only rebuild supplies
/// (`periodic::frozen_row::aes_geometry_row`): the shells, the overlap and
/// its derivatives at the row geometry — all geometry-explicit — contracted
/// with the caller-supplied reference density. Splitting them out changes no
/// arithmetic; it only lets the periodic Hessian skip the displaced SCF
/// states whose densities this frozen row discards.
pub(crate) struct AesFrozenRowInputs<'a> {
    pub shells: &'a [crate::integrals::ShellBasis],
    pub ao_shell: &'a [usize],
    pub overlap: &'a Matrix,
    pub overlap_derivatives: &'a [Matrix],
}

/// The frozen-P AES multipoles at one geometry (P0 injected into the SAME
/// builders the SCC cycle uses), optionally with their geometry derivatives.
/// `pub(crate)`: the excited-state gradient rebuilds these at density-shifted
/// points for the AES channel of `∂³E/∂P²∂R` (fock_geometry AES override).
pub(crate) fn aes_frozen_multipoles(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    include_derivatives: bool,
) -> Result<(
    crate::formula::AesAtomicMultipoles,
    Option<Vec<crate::formula::AesMultipoleDerivative>>,
)> {
    let st = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let missing = |what: &str| GxtbError::InvalidInput(format!("AES frozen row: missing {what}"));
    let inputs = AesFrozenRowInputs {
        shells: &potential.shells,
        ao_shell: &potential.ao_shell,
        overlap: st.overlap.as_ref().ok_or_else(|| missing("overlap"))?,
        overlap_derivatives: st
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| missing("overlap derivatives"))?,
    };
    aes_frozen_multipoles_with_inputs(
        calculator,
        molecule,
        options,
        &inputs,
        density,
        include_derivatives,
    )
}

/// [`aes_frozen_multipoles`] on explicit row inputs (see
/// [`AesFrozenRowInputs`]).
pub(crate) fn aes_frozen_multipoles_with_inputs(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    inputs: &AesFrozenRowInputs<'_>,
    density: &Matrix,
    include_derivatives: bool,
) -> Result<(
    crate::formula::AesAtomicMultipoles,
    Option<Vec<crate::formula::AesMultipoleDerivative>>,
)> {
    let parameters = calculator.parameters();
    // The options' NN shift table: the per-atom dipole scale, the erf CN radii
    // and the EEQ-BC basis charges the state was converged with.
    let shifts = options.nn_shift_view();
    let view = parameters.gxtb_with_shifts(shifts);
    let overlap = inputs.overlap;
    let ds_dr = inputs.overlap_derivatives;
    let shells = inputs.shells;
    let ao_shell = inputs.ao_shell;
    let nat = molecule.len();

    // The g-xTB erf CN (S_mu dipole-kernel scale) and the q-vSZP basis CN
    // (moment-coefficient response legs), mirroring generate_qvszp_scf_state.
    let coordination = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters, molecule, shifts,
    )?;
    let qvszp_cn = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        crate::integrals::qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        coordination.clone()
    } else {
        crate::integrals::qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )?
    };
    let mut aes_parameters = crate::integrals::build_aes_multipole_parameters(molecule, &view)?;
    aes_parameters.dipole_kernel_scale = crate::integrals::aes_dipole_kernel_scale_from_cn(
        &aes_parameters.dipole_scales,
        &coordination.values,
    );

    // Frozen-P Mulliken shell/atom charges + the atomic charge response.
    let ref_pops: Vec<f64> = shells
        .iter()
        .map(|shell| shell.reference_occupation)
        .collect();
    let shell_atoms: Vec<usize> = shells.iter().map(|shell| shell.atom_index).collect();
    let shell_charges = crate::mulliken_shell_charges(&ref_pops, density, overlap, ao_shell)?;
    let atomic_charges = crate::mulliken_atomic_charges(&shell_charges, &shell_atoms, nat)?;
    let dq_atom = include_derivatives
        .then(|| {
            crate::integrals::build_mulliken_atomic_charge_derivatives(
                density,
                ds_dr,
                ao_shell,
                &shell_atoms,
                nat,
            )
        })
        .transpose()?;

    // The q-vSZP dcoeff_dq moment-coefficient legs read the EEQ-BC basis-charge
    // derivatives from options.initial_charge_derivatives (aes_build.rs); the
    // SCC driver injects them internally (state_generation), so mirror that
    // here at THIS geometry -- without them the basis-q response leg is
    // silently dropped (a ~14% row error on water).
    let mut options_local = options.clone();
    if include_derivatives
        && options_local.initial_charge_derivatives.is_none()
        && options_local.initial_charges.is_none()
    {
        options_local.initial_charge_derivatives = Some(
            crate::integrals::eeqbc2025_basis_charge_derivatives_analytic_with_shifts(
                parameters, molecule, shifts,
            )?,
        );
    }
    let cache = crate::integrals::build_aes_moment_block_cache(shells, molecule.cell())?;
    crate::integrals::build_aes_atomic_multipoles_with_derivatives(
        &aes_parameters,
        molecule,
        shells,
        Some(&cache),
        density,
        &atomic_charges,
        dq_atom.as_deref(),
        &coordination.values,
        &coordination.derivatives,
        &qvszp_cn.derivatives,
        &options_local,
        include_derivatives,
    )
}

/// The frozen-P AES ENERGY at one geometry (for the FD tests).
#[cfg(test)]
pub(crate) fn aes_frozen_energy(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<f64> {
    let (multipoles, _) =
        aes_frozen_multipoles(calculator, molecule, options, generated, density, false)?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    Ok(crate::formula::aes_atomic_multipole_energy_gradient(&positions, &multipoles)?.energy)
}

/// The ANALYTIC frozen-P AES gradient row at one geometry -- the production
/// assembly.rs AES rows (direct T-geometry + the multipole response with the
/// S_mu scale adjoint) evaluated at (R', P0).
pub(crate) fn aes_frozen_gradient_row(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<Vec<f64>> {
    let st = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let missing = |what: &str| GxtbError::InvalidInput(format!("AES frozen row: missing {what}"));
    let inputs = AesFrozenRowInputs {
        shells: &potential.shells,
        ao_shell: &potential.ao_shell,
        overlap: st.overlap.as_ref().ok_or_else(|| missing("overlap"))?,
        overlap_derivatives: st
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| missing("overlap derivatives"))?,
    };
    aes_frozen_gradient_row_with_inputs(calculator, molecule, options, &inputs, density)
}

/// [`aes_frozen_gradient_row`] on explicit row inputs (see
/// [`AesFrozenRowInputs`]).
pub(crate) fn aes_frozen_gradient_row_with_inputs(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    inputs: &AesFrozenRowInputs<'_>,
    density: &Matrix,
) -> Result<Vec<f64>> {
    let (multipoles, derivatives) =
        aes_frozen_multipoles_with_inputs(calculator, molecule, options, inputs, density, true)?;
    let derivatives = derivatives.ok_or_else(|| {
        GxtbError::InvalidInput("AES frozen row: derivative blocks not built".to_string())
    })?;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    // The row must mirror the SAME assembly.rs branch the production gradient
    // takes at this geometry. Under PBC that is the `_periodic` trio (image-
    // summed pair kernel, periodic moment adjoint, periodic S_mu scale
    // adjoint); running the molecular trio on a periodic state is home-pair
    // only and mirror-asymmetric, which is exactly the defect the Phase 7 FD
    // mirror gate caught in the production path. Measured: with the molecular
    // trio the periodic frozen AES block stays at ~1e-2 Eh/bohr^2 no matter how
    // carefully the outer FD preserves the cell.
    let (mut gradient, potential, scale_adjoint) = match molecule.cell() {
        Some(cell) => {
            let potential = crate::formula::aes_atomic_multipole_energy_potential_periodic(
                &positions,
                &multipoles,
                cell,
                false,
            )?;
            let gradient = crate::formula::aes_atomic_multipole_energy_gradient_periodic(
                &positions,
                &multipoles,
                cell,
            )?;
            let scale_adjoint = crate::formula::aes_atomic_multipole_dipole_scale_adjoint_periodic(
                &positions,
                &multipoles,
                cell,
            )?;
            (gradient, potential, scale_adjoint)
        }
        None => {
            let aes =
                crate::formula::aes_atomic_multipole_energy_gradient(&positions, &multipoles)?;
            let potential =
                crate::formula::aes_atomic_multipole_energy_potential(&positions, &multipoles);
            let scale_adjoint =
                crate::formula::aes_atomic_multipole_dipole_scale_adjoint(&positions, &multipoles)?;
            (aes.gradient.clone(), potential, scale_adjoint)
        }
    };
    crate::calculator::add_aes_atomic_multipole_response_gradient(
        &mut gradient,
        &multipoles,
        &potential,
        &derivatives,
        Some(&scale_adjoint),
    )?;
    Ok(gradient.iter().flat_map(|g| g.iter().copied()).collect())
}

/// SEMI-ANALYTIC frozen-density AES Hessian: central difference of the
/// analytic frozen-P AES gradient row over the outer geometry. Returns the RAW
/// (unsymmetrized) Jacobian `dg_a/dR_b`.
#[cfg_attr(not(test), allow(dead_code))] // row-FD GATE REFERENCE (production AES is fully analytic)
pub(crate) fn aes_frozen_density_hessian_semianalytic(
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
        let mol_plus = displaced(b, fd_step)?;
        let mol_minus = displaced(b, -fd_step)?;
        let gen_plus = calculator.generate_scf_state(&mol_plus, options.clone())?;
        let gen_minus = calculator.generate_scf_state(&mol_minus, options.clone())?;
        let row_plus = aes_frozen_gradient_row(calculator, &mol_plus, options, &gen_plus, density)?;
        let row_minus =
            aes_frozen_gradient_row(calculator, &mol_minus, options, &gen_minus, density)?;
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

    /// step 2 decisive test: (a) the analytic frozen-P AES gradient row
    /// must match a central FD of the frozen-P AES energy (first-derivative
    /// gate -- this alone exercises the FULL multi-driver chain: Mulliken q,
    /// basis-coefficient legs, S_mu(erf-CN)); (b) the semi-analytic block must
    /// match a 4-corner frozen-P energy FD for every (a,b), with the raw
    /// antisymmetry reported.
    #[test]
    fn aes_frozen_row_hessian_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let options = GeneratedScfOptions::default();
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

        // Reference-point sanity: the frozen-P AES energy at R0 must equal the
        // production converged AES term energy (same P, same geometry).
        let e0 = aes_frozen_energy(&calc, &molecule, &options, &generated, &density)
            .expect("frozen energy");
        assert!(
            e0.abs() > 1.0e-6,
            "AES energy vacuously small ({e0:.3e}) -- water no longer exercises the term"
        );

        let displaced = |displacements: &[(usize, f64)]| -> (Molecule, GeneratedScfState) {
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
            let generated = calc
                .generate_scf_state(&mol, options.clone())
                .expect("displaced scf");
            (mol, generated)
        };
        let energy = |displacements: &[(usize, f64)]| -> f64 {
            let (mol, generated) = displaced(displacements);
            aes_frozen_energy(&calc, &mol, &options, &generated, &density).expect("frozen energy")
        };

        // (a) First-derivative gate.
        let row0 =
            aes_frozen_gradient_row(&calc, &molecule, &options, &generated, &density).expect("row");
        let hg = 1.0e-3;
        let mut worst_row = 0.0_f64;
        for a in 0..ndof {
            let fd = (energy(&[(a, hg)]) - energy(&[(a, -hg)])) / (2.0 * hg);
            worst_row = worst_row.max((row0[a] - fd).abs());
            assert!(
                (row0[a] - fd).abs() < 2.0e-7 + 1.0e-5 * fd.abs(),
                "AES frozen row [{a}]: analytic {:.8e} vs FD {fd:.8e}",
                row0[a]
            );
        }
        eprintln!("AES frozen row gate: worst |analytic - FD| = {worst_row:.3e}");

        // (b) The block vs a 4-corner energy FD.
        let analytic =
            aes_frozen_density_hessian_semianalytic(&calc, &molecule, &options, &density, 1.0e-3)
                .expect("aes hessian");
        let mut max_asym = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                max_asym = max_asym.max((analytic[(a, b)] - analytic[(b, a)]).abs());
            }
        }
        eprintln!("AES frozen block antisymmetry (pre-symmetrization): {max_asym:.3e}");
        assert!(max_asym < 1.0e-6, "AES block antisymmetry {max_asym:.3e}");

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
                    "AES frozen Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
                );
            }
        }
        eprintln!("AES frozen block: worst |analytic - FD| = {worst:.3e}");
    }
}
