// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Generic SCF occupations compared with a separable nonlinear thermal model.

use gxtb_rs::matrix::Matrix;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::scf::{
    ScfInput, ScfOptions, ScfPotential, UnrestrictedScfInput, UnrestrictedScfPotential,
    density_from_orbitals_fermi, generalized_symmetric_eigen, run_density_mixed_scf_with_potential,
    run_scf_with_potential, run_unrestricted_scf_with_potential, spin_density_from_orbitals_fermi,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const METRIC: [f64; 3] = [1.3, 0.81, 1.12];
const CORE: [f64; 3] = [-0.31, 0.12, 0.46];
const REPULSION: f64 = 0.055;

fn diagonal(values: [f64; 3]) -> Matrix {
    let mut matrix = Matrix::zeros(3, 3);
    for (i, value) in values.into_iter().enumerate() {
        matrix[(i, i)] = value;
    }
    matrix
}

struct OnSiteInteraction;

impl ScfPotential for OnSiteInteraction {
    fn energy_and_fock(&mut self, density: &Matrix, fock: &mut Matrix) -> gxtb_rs::Result<f64> {
        let mut energy = 0.0;
        for (i, metric) in METRIC.into_iter().enumerate() {
            let population = metric * density[(i, i)];
            fock[(i, i)] += metric * REPULSION * population;
            energy += 0.5 * REPULSION * population * population;
        }
        Ok(energy)
    }
}

impl UnrestrictedScfPotential for OnSiteInteraction {
    fn energy_and_focks(
        &mut self,
        alpha: &Matrix,
        beta: &Matrix,
        fa: &mut Matrix,
        fb: &mut Matrix,
    ) -> gxtb_rs::Result<f64> {
        Ok(self.energy_and_fock(alpha, fa)? + self.energy_and_fock(beta, fb)?)
    }
}

fn exact_stationary_state(
    electrons: f64,
    capacity: f64,
    kt: f64,
) -> ([f64; 3], [f64; 3], f64, f64) {
    let (occupation, entropy) = if kt == 0.0 {
        (
            core::array::from_fn(|i| (electrons - i as f64 * capacity).clamp(0.0, capacity)),
            0.0,
        )
    } else {
        let at_mu = |mu: f64| {
            CORE.map(|energy| {
                let (mut lo, mut hi) = (0.0, capacity);
                for _ in 0..72 {
                    let n = 0.5 * (lo + hi);
                    let fd = capacity / (1.0 + ((energy + REPULSION * n - mu) / kt).exp());
                    if fd > n {
                        lo = n;
                    } else {
                        hi = n;
                    }
                }
                0.5 * (lo + hi)
            })
        };
        let (mut lo, mut hi) = (-20.0, 20.0);
        for _ in 0..72 {
            let mu = 0.5 * (lo + hi);
            if at_mu(mu).iter().sum::<f64>() < electrons {
                lo = mu;
            } else {
                hi = mu;
            }
        }
        let occupied = at_mu(0.5 * (lo + hi));
        let entropy = capacity
            * kt
            * occupied
                .iter()
                .map(|n| {
                    let f = n / capacity;
                    f * f.ln() + (1.0 - f) * (-f).ln_1p()
                })
                .sum::<f64>();
        (occupied, entropy)
    };
    let spectrum = core::array::from_fn(|i| CORE[i] + REPULSION * occupation[i]);
    let internal = occupation
        .iter()
        .enumerate()
        .map(|(i, n)| (CORE[i] + 0.5 * REPULSION * n) * n)
        .sum::<f64>();
    (occupation, spectrum, internal, entropy)
}

fn verify_channel(
    density: &Matrix,
    spectrum: &[f64],
    expected: &([f64; 3], [f64; 3], f64, f64),
    electrons: f64,
    tolerance: f64,
) -> f64 {
    let mut max_difference = 0.0_f64;
    let mut total = 0.0;
    for i in 0..3 {
        let n = density[(i, i)] * METRIC[i];
        total += n;
        max_difference = max_difference.max((n - expected.0[i]).abs());
        max_difference = max_difference.max((spectrum[i] - expected.1[i]).abs());
        for j in 0..i {
            assert!(density[(i, j)].abs() <= tolerance);
        }
    }
    assert!(
        max_difference <= tolerance,
        "density or orbital spectrum error {max_difference:.8e}"
    );
    assert!((total - electrons).abs() <= tolerance);
    max_difference
}

#[test]
fn generic_scf_routes_use_unshifted_self_consistent_thermal_occupations() -> gxtb_rs::Result<()> {
    let overlap = diagonal(METRIC);
    let h_core = diagonal(core::array::from_fn(|i| METRIC[i] * CORE[i]));
    let input = ScfInput {
        h_core: h_core.clone(),
        overlap: overlap.clone(),
        electrons: 2,
        initial_density: Some(diagonal([2.0 / METRIC[0], 0.0, 0.0])),
    };
    let spin = UnrestrictedScfInput {
        h_core,
        overlap,
        alpha_electrons: 2,
        beta_electrons: 1,
        initial_alpha_density: Some(diagonal([1.0 / METRIC[0], 1.0 / METRIC[1], 0.0])),
        initial_beta_density: Some(diagonal([1.0 / METRIC[0], 0.0, 0.0])),
    };
    for kt in [0.0, 0.22] {
        let expected = exact_stationary_state(2.0, 2.0, kt);
        let alpha = exact_stationary_state(2.0, 1.0, kt);
        let beta = exact_stationary_state(1.0, 1.0, kt);
        // The documented molecular filling matches the reference Newton
        // particle tolerance; the exact oracle uses nested bisections.
        let tolerance = if kt > 0.0 { 2e-8 } else { 1e-13 };
        for level_shift in [0.0, 0.5] {
            let options = ScfOptions {
                electronic_kt: Some(kt),
                level_shift,
                energy_tolerance: 2e-13,
                density_tolerance: 1e-12,
                residual_tolerance: 1e-12,
                ..Default::default()
            };
            let fock = run_scf_with_potential(&input, &mut OnSiteInteraction, &options)?;
            let mixed =
                run_density_mixed_scf_with_potential(&input, &mut OnSiteInteraction, &options)?;
            let unrestricted =
                run_unrestricted_scf_with_potential(&spin, &mut OnSiteInteraction, &options)?;
            let mut error = 0.0_f64;
            for output in [fock, mixed] {
                assert!(output.converged);
                error = error.max(verify_channel(
                    &output.density,
                    &output.orbital_energies,
                    &expected,
                    2.0,
                    tolerance,
                ));
                assert!((output.energy_electronic - expected.2).abs() <= tolerance);
                assert!((output.electronic_entropy_term(2, kt) - expected.3).abs() <= tolerance);
            }
            assert!(unrestricted.converged);
            error = error.max(verify_channel(
                &unrestricted.alpha_density,
                &unrestricted.orbital_energies_alpha,
                &alpha,
                2.0,
                tolerance,
            ));
            error = error.max(verify_channel(
                &unrestricted.beta_density,
                &unrestricted.orbital_energies_beta,
                &beta,
                1.0,
                tolerance,
            ));
            assert!((unrestricted.energy_electronic - alpha.2 - beta.2).abs() <= tolerance);
            assert!(
                (unrestricted.electronic_entropy_term(2, 1, kt) - alpha.3 - beta.3).abs()
                    <= tolerance
            );
            println!(
                "kT={kt:.2} Eh, shift={level_shift:.2} Eh: maximum density or spectrum difference {error:.9e}"
            );
        }
    }
    Ok(())
}

#[test]
fn generated_molecular_level_shift_preserves_the_thermal_reference() -> gxtb_rs::Result<()> {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let kt = 0.11;
    for (name, number, multiplicity) in [("H2O", 8, 1), ("NH2", 7, 2)] {
        let geometry = [[0.0; 3], [1.58, 0.08, 1.12], [-1.45, 0.31, 1.14]];
        let molecule = Molecule::with_charge_and_multiplicity(
            [number, 1, 1]
                .into_iter()
                .zip(geometry)
                .map(|(atomic_number, position)| Atom {
                    atomic_number,
                    position,
                })
                .collect(),
            0,
            multiplicity,
        )?;
        for (scc_variables, strict) in [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut options = GeneratedScfOptions {
                use_scc_variable_mixer: scc_variables,
                ..Default::default()
            };
            options.scf.electronic_kt = Some(kt);
            if strict {
                options.scf.energy_tolerance = 2e-10;
                options.scf.density_tolerance = 2e-8;
                options.scf.residual_tolerance = 2e-8;
            }
            let mut metrics = Vec::new();
            for shift in [0.0, 0.5] {
                options.scf.level_shift = shift;
                let (evaluation, state) =
                    calculator.calculate_with_generated_state(&molecule, options.clone())?;
                assert!(state.scc_converged);
                let defect = |fock: &Matrix,
                              density: &Matrix,
                              count: usize,
                              spin: bool|
                 -> gxtb_rs::Result<f64> {
                    let eigen = generalized_symmetric_eigen(fock, &state.overlap)?;
                    let filled = if spin {
                        spin_density_from_orbitals_fermi(
                            &eigen.vectors,
                            &eigen.values,
                            count as f64,
                            kt,
                        )?
                    } else {
                        density_from_orbitals_fermi(&eigen.vectors, &eigen.values, count, kt)?
                    };
                    let population = density.trace_product(&state.overlap)?;
                    assert!((population - count as f64).abs() < 3e-8);
                    Ok(filled.sub(density)?.max_abs())
                };
                let error = if let Some(spin) = &state.unrestricted_scf {
                    defect(
                        &spin.alpha_fock,
                        &spin.alpha_density,
                        state.electronic_state.alpha_electron_count.unwrap(),
                        true,
                    )?
                    .max(defect(
                        &spin.beta_fock,
                        &spin.beta_density,
                        state.electronic_state.beta_electron_count.unwrap(),
                        true,
                    )?)
                } else {
                    defect(
                        &state.scf.fock,
                        &state.scf.density,
                        state.electronic_state.electron_count.unwrap(),
                        false,
                    )?
                };
                let internal = evaluation.energy.total();
                let free = evaluation.energy.free_energy();
                assert!(free < internal - 1e-4, "{name} must carry nonzero entropy");
                println!(
                    "{name}, SCC variables {scc_variables}, strict {strict}, shift {shift}: unshifted density defect {error:.9e}, E {internal:.12e}, A {free:.12e}"
                );
                assert!(error <= options.scf.density_tolerance);
                metrics.push((internal, free, state.scf.density));
            }
            if strict {
                assert!(metrics[0].2.sub(&metrics[1].2)?.max_abs() <= 8e-8);
                assert!((metrics[0].0 - metrics[1].0).abs() <= 8e-8);
                assert!((metrics[0].1 - metrics[1].1).abs() <= 8e-9);
            }
        }
    }
    Ok(())
}

#[test]
fn k_resolved_level_shift_preserves_the_thermal_reference() -> gxtb_rs::Result<()> {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let primitive = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 1,
                position: [1.55, 0.24, -0.1],
            },
        ],
        0,
    )?
    .with_cell(Lattice::new([
        [6.1, 0., 0.],
        [0.37, 12., 0.],
        [-0.25, 0.31, 13.],
    ])?);
    for (grid, reduce, kt, strict) in [
        ([1, 1, 1], false, 0.24, false),
        ([3, 1, 1], false, 0.11, false),
        ([3, 1, 1], true, 0.11, false),
        ([1, 1, 1], false, 0.24, true),
        ([3, 1, 1], false, 0.11, true),
        ([3, 1, 1], true, 0.11, true),
    ] {
        let cell = build_supercell(&primitive, grid)?;
        let mut options = GeneratedScfOptions {
            kpoint_grid: Some(grid),
            include_d4: false,
            reduce_kpoints_by_time_reversal: reduce,
            ..Default::default()
        };
        options.scf.electronic_kt = Some(kt);
        if strict {
            options.scf.energy_tolerance = 2e-10;
            options.scf.density_tolerance = 1e-8;
            options.scf.residual_tolerance = 1e-8;
        }
        let mut values = Vec::new();
        for shift in [0.0, 0.5] {
            options.scf.level_shift = shift;
            let (evaluation, state) =
                calculator.calculate_with_generated_state(&cell.molecule, options.clone())?;
            assert!(state.scc_converged);
            let bands = state.kpoint_bands.as_ref().expect("explicit k-point SCF");
            let count = state.electronic_state.electron_count.unwrap() as f64;
            let weighted_count: f64 = bands
                .kpoints
                .iter()
                .zip(&bands.occupations)
                .map(|(point, f)| 2.0 * point.weight * f.iter().sum::<f64>())
                .sum();
            assert!((weighted_count - 2.0).abs() < 3e-8);
            assert!(
                bands
                    .occupations
                    .iter()
                    .flatten()
                    .any(|&f| (0.05..0.95).contains(&f))
            );
            // Rediagonalize the full supercell Fock and conserve electron
            // number by bisection, without a Bloch phase or shared filler.
            let full = generalized_symmetric_eigen(&state.scf.fock, &state.overlap)?;
            let n = full.values.len();
            let occupied = |e: f64, mu: f64| 2.0 / (1.0 + ((e - mu) / kt).exp());
            let (mut lo, mut hi) = (full.values[0] - 40.0 * kt, full.values[n - 1] + 40.0 * kt);
            for _ in 0..80 {
                let mu = 0.5 * (lo + hi);
                if full.values.iter().map(|&e| occupied(e, mu)).sum::<f64>() < count {
                    lo = mu;
                } else {
                    hi = mu;
                }
            }
            let mu = 0.5 * (lo + hi);
            let mut expected = Matrix::zeros(n, n);
            let mut energy_minus_t_s = 0.0;
            for (orbital, &energy) in full.values.iter().enumerate() {
                let filling = occupied(energy, mu);
                let f = 0.5 * filling;
                if f > 0.0 && f < 1.0 {
                    energy_minus_t_s += 2.0 * kt * (f * f.ln() + (1.0 - f) * (-f).ln_1p());
                }
                for i in 0..n {
                    for j in 0..n {
                        expected[(i, j)] +=
                            filling * full.vectors[(i, orbital)] * full.vectors[(j, orbital)];
                    }
                }
            }
            let residual = expected.sub(&state.scf.density)?.max_abs();
            let internal = evaluation.energy.total();
            let free = evaluation.energy.free_energy();
            assert!(free < internal - 1e-4);
            let entropy_error = (evaluation.energy.electronic_entropy - energy_minus_t_s).abs();
            println!(
                "H2 {grid:?}, time reversal {reduce}, strict {strict}, shift {shift}: unshifted density defect {residual:.9e}, electrons {weighted_count:.12e}, E {internal:.12e}, A {free:.12e}, entropy error {entropy_error:.9e}"
            );
            assert!(residual < options.scf.density_tolerance + 3e-9);
            assert!((bands.fermi_level - mu).abs() < 1e-8);
            let entropy_tolerance = if reduce { 1e-12 } else { 6e-9 };
            assert!(entropy_error <= entropy_tolerance);
            values.push((internal, free, state.scf.density));
        }
        if strict {
            assert!(values[0].2.sub(&values[1].2)?.max_abs() <= 2e-8);
            assert!((values[0].0 - values[1].0).abs() <= 8e-8);
            assert!((values[0].1 - values[1].1).abs() <= 8e-9);
        }
    }
    Ok(())
}
