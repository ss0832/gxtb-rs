// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular Curie terms from frozen active-space configuration interaction.
//! The reference Fock is matched by subtracting the active HF field of the
//! restricted guide determinant before adding the active two-body Coulomb
//! operator. SOC and orbital plus spin Zeeman operators are explicit.

use super::curie::population_coefficient;
use crate::error::{GxtbError, Result};
use crate::magnetic::field::{BOHR_MAGNETON_AU, ELECTRON_G_FACTOR};
use crate::magnetic::giao::{MomentOrigin, angular_momentum_matrices};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::matrix::Matrix;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::response::dipole::ao_moment_matrices;
use crate::scf::KT_PER_KELVIN;
use crate::spin::{ZetaModel, spin_orbit_operator};
use crate::virtual_orbitals::{GuideActiveOrbitals, guide_active_orbitals};
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule};
use faer::{Mat, c64};
use std::fmt::Write;
use std::ops::Range;

#[cfg(test)]
mod tests;

/// The molecular population model used in every report.
pub const MOLECULAR_CURIE_MODEL: &str = "Frozen g-xTB guide, correlated active-space Gaussian Coulomb CI, centroid-gauge orbital and spin Zeeman";

/// Space and temperature for a molecular Faraday C calculation.
#[derive(Clone, Debug, PartialEq)]
pub struct MolecularCurieOptions {
    /// Charge of the even-electron restricted g-xTB guide.
    pub guide_charge: i32,
    /// Closed spatial orbitals frozen below the active window.
    pub frozen_orbitals: usize,
    /// Number of consecutive spatial orbitals in the window, up to six.
    pub active_orbitals: usize,
    /// Maximum number of complete excited bands.
    pub bands: usize,
    /// Positive temperature in kelvin.
    pub temperature_kelvin: f64,
}

/// Population contribution to one complete excited molecular band.
#[derive(Clone, Debug, PartialEq)]
pub struct MolecularCurieBand {
    /// Band excitation energy, in hartree.
    pub omega: f64,
    pub degeneracy: usize,
    /// Conditional ground-multiplet C along the three field axes.
    pub axis_faraday_c: [f64; 3],
    /// Isotropic C in (e bohr)^2 hartree per Gaussian magnetic atomic unit.
    pub faraday_c: f64,
    /// Conditional slope C/(k_B T), per Gaussian magnetic atomic unit.
    pub population_slope: f64,
    /// The same slope weighted by the full active-space Gibbs probability
    /// of the initial multiplet. It contributes to lines originating there.
    pub equilibrium_ground_slope: f64,
}

/// Complete ground-multiplet population calculation in the selected space.
#[derive(Clone, Debug, PartialEq)]
pub struct MolecularCurieSpectrum {
    pub guide_charge: i32,
    pub frozen_orbitals: usize,
    pub active_orbitals: usize,
    pub active_electrons: usize,
    pub determinants: usize,
    pub temperature_kelvin: f64,
    pub kbt_hartree: f64,
    pub ground_degeneracy: usize,
    pub ground_gap_hartree: f64,
    pub ground_population: f64,
    pub magnetic_origin_bohr: [f64; 3],
    pub time_reversal_residual: f64,
    pub max_scf_residual: f64,
    pub max_ci_residual_hartree: f64,
    pub zeta_provenance: String,
    pub zeta_limitation: String,
    pub states: Vec<MolecularCurieBand>,
}

impl MolecularCurieSpectrum {
    /// Export coefficients with their units and reference conditions.
    pub fn export_text(&self) -> String {
        let mut text = format!(
            "# {MOLECULAR_CURIE_MODEL}\n# {}\n# {}\n\
             # guide_charge {} frozen_orbitals {} active_orbitals {} active_electrons {} determinants {}\n\
             # temperature_K {:.15e} kBT_Eh {:.15e} ground_degeneracy {} ground_gap_Eh {:.15e} ground_population {:.15e}\n\
             # magnetic_origin_bohr {:.15e} {:.15e} {:.15e} max_scf_residual {:.15e} max_ci_residual_Eh {:.15e} time_reversal_residual {:.15e}\n\
             # omega_Eh degeneracy C C_x C_y C_z conditional_slope equilibrium_ground_slope\n\
             # C in e^2 bohr^2 Eh per Gaussian magnetic au. Slopes in e^2 bohr^2 per Gaussian magnetic au.\n",
            self.zeta_provenance,
            self.zeta_limitation,
            self.guide_charge,
            self.frozen_orbitals,
            self.active_orbitals,
            self.active_electrons,
            self.determinants,
            self.temperature_kelvin,
            self.kbt_hartree,
            self.ground_degeneracy,
            self.ground_gap_hartree,
            self.ground_population,
            self.magnetic_origin_bohr[0],
            self.magnetic_origin_bohr[1],
            self.magnetic_origin_bohr[2],
            self.max_scf_residual,
            self.max_ci_residual_hartree,
            self.time_reversal_residual,
        );
        for band in &self.states {
            writeln!(
                text,
                "{:.15e} {} {:.15e} {:.15e} {:.15e} {:.15e} {:.15e} {:.15e}",
                band.omega,
                band.degeneracy,
                band.faraday_c,
                band.axis_faraday_c[0],
                band.axis_faraday_c[1],
                band.axis_faraday_c[2],
                band.population_slope,
                band.equilibrium_ground_slope,
            )
            .expect("writing to a string cannot fail");
        }
        text
    }
}

fn invalid(reason: impl Into<String>) -> GxtbError {
    GxtbError::InvalidInput(format!("molecular Faraday C: {}", reason.into()))
}

fn project(c: &Matrix, operator: &Matrix) -> Result<Matrix> {
    c.transpose_mul(operator)?.mul(c)
}

fn lift_spatial(operator: &Matrix, phase: c64) -> Mat<c64> {
    let n = operator.nrows();
    Mat::from_fn(2 * n, 2 * n, |row, col| {
        if row / n == col / n {
            phase * operator[(row % n, col % n)]
        } else {
            c64::ZERO
        }
    })
}

fn annihilate(det: u16, orbital: usize) -> Option<(u16, f64)> {
    let bit = 1 << orbital;
    (det & bit != 0).then(|| (det ^ bit, occupation_sign(det, bit)))
}

fn create(det: u16, orbital: usize) -> Option<(u16, f64)> {
    let bit = 1 << orbital;
    (det & bit == 0).then(|| (det | bit, occupation_sign(det, bit)))
}

fn occupation_sign(det: u16, bit: u16) -> f64 {
    if (det & (bit - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

fn lift_one_body(determinants: &[u16], operator: &Mat<c64>) -> Mat<c64> {
    let mut output = Mat::zeros(determinants.len(), determinants.len());
    for (column, &det) in determinants.iter().enumerate() {
        for q in 0..operator.ncols() {
            let Some((removed, s_q)) = annihilate(det, q) else {
                continue;
            };
            for p in 0..operator.nrows() {
                let Some((created, s_p)) = create(removed, p) else {
                    continue;
                };
                let row = determinants
                    .binary_search(&created)
                    .expect("particle-conserving operator");
                output[(row, column)] += operator[(p, q)] * (s_q * s_p);
            }
        }
    }
    output
}

fn add_coulomb(ci: &mut Mat<c64>, determinants: &[u16], active: &GuideActiveOrbitals) {
    let n = active.energies.len();
    // (p q | r s) a†_p a†_r a_s a_q / 2, with separate spin conservation
    // in p/q and r/s and the fermionic sign of each operation.
    for (column, &det) in determinants.iter().enumerate() {
        for q in 0..2 * n {
            let Some((one_removed, s_q)) = annihilate(det, q) else {
                continue;
            };
            for s in 0..2 * n {
                let Some((two_removed, s_s)) = annihilate(one_removed, s) else {
                    continue;
                };
                for r in (s / n) * n..(s / n + 1) * n {
                    let Some((one_created, s_r)) = create(two_removed, r) else {
                        continue;
                    };
                    for p in (q / n) * n..(q / n + 1) * n {
                        let Some((created, s_p)) = create(one_created, p) else {
                            continue;
                        };
                        let row = determinants
                            .binary_search(&created)
                            .expect("particle-conserving Coulomb operator");
                        let integral = active.repulsion(p % n, q % n, r % n, s % n);
                        ci[(row, column)] += 0.5 * s_q * s_s * s_r * s_p * integral;
                    }
                }
            }
        }
    }
}

fn time_reversal(determinants: &[u16], orbitals: usize) -> Vec<(usize, f64)> {
    let mask = (1 << orbitals) - 1;
    determinants
        .iter()
        .map(|&det| {
            let alpha = det & mask;
            let beta = det >> orbitals;
            let reverse = (alpha << orbitals) | beta;
            let inversions = beta.count_ones() * (1 + alpha.count_ones());
            let sign = if inversions.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            (
                determinants
                    .binary_search(&reverse)
                    .expect("complete CI space"),
                sign,
            )
        })
        .collect()
}

fn time_reversal_residual(matrix: &Mat<c64>, reverse: &[(usize, f64)], parity: f64) -> f64 {
    let mut worst = 0.0_f64;
    for (i, &(r, si)) in reverse.iter().enumerate() {
        for (j, &(c, sj)) in reverse.iter().enumerate() {
            let defect = matrix[(r, c)] - (parity * si * sj) * matrix[(i, j)].conj();
            worst = worst.max(defect.norm());
        }
    }
    worst
}

fn zeeman(angular: &Matrix, axis: usize) -> Mat<c64> {
    let n = angular.nrows();
    let mut result = lift_spatial(angular, c64::new(0.0, -BOHR_MAGNETON_AU));
    let spin = 0.5 * ELECTRON_G_FACTOR * BOHR_MAGNETON_AU;
    for i in 0..n {
        match axis {
            0 => {
                result[(i, n + i)] += spin;
                result[(n + i, i)] += spin;
            }
            1 => {
                result[(i, n + i)] -= c64::new(0.0, spin);
                result[(n + i, i)] += c64::new(0.0, spin);
            }
            _ => {
                result[(i, i)] += spin;
                result[(n + i, n + i)] -= spin;
            }
        }
    }
    result
}

fn complex_matrix(matrix: &Mat<c64>) -> ComplexMatrix {
    let mut result = ComplexMatrix::zeros(matrix.nrows(), matrix.ncols());
    for row in 0..matrix.nrows() {
        for col in 0..matrix.ncols() {
            result.re[(row, col)] = matrix[(row, col)].re;
            result.im[(row, col)] = matrix[(row, col)].im;
        }
    }
    result
}

fn spectral_group(values: &[f64], start: usize, resolution: f64) -> Range<usize> {
    let end = start + values[start..].partition_point(|e| *e - values[start] <= resolution);
    start..end
}

fn circular_contrast(x: &Mat<c64>, y: &Mat<c64>, final_rows: Range<usize>) -> ComplexMatrix {
    let n = x.ncols();
    let contrast: Mat<c64> = Mat::from_fn(n, n, |a, b| {
        let difference = final_rows
            .clone()
            .map(|f| x[(f, a)].conj() * y[(f, b)] - y[(f, a)].conj() * x[(f, b)])
            .sum::<c64>();
        c64::new(0.0, 1.0) * difference
    });
    complex_matrix(&contrast)
}

struct CurieCi {
    h: Mat<c64>,
    dipoles: [Mat<c64>; 3],
    magnetic: [Mat<c64>; 3],
    active_electrons: usize,
    origin: [f64; 3],
    time_reversal_residual: f64,
    max_scf_residual: f64,
    zeta_provenance: String,
    zeta_limitation: String,
}

fn prepare_ci(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    zeta: &ZetaModel,
    options: &MolecularCurieOptions,
) -> Result<CurieCi> {
    if molecule.cell().is_some()
        || scf.resolved_electronic_kt() != 0.0
        || scf.magnetic_field.is_some()
        || scf.force_unrestricted
        || scf.scf.dc.is_some()
    {
        return Err(invalid(
            "a molecular restricted zero-magnetic-field guide with integer occupations and global orbitals is required",
        ));
    }
    let n = options.active_orbitals;
    if !(1..=6).contains(&n) || options.bands == 0 {
        return Err(invalid(
            "choose one to six active spatial orbitals and at least one excited band",
        ));
    }
    let guide = Molecule::new(molecule.atoms().to_vec(), options.guide_charge)?;
    let mut controls = scf.clone();
    controls.include_derivative_buffers = false;
    let state = calculator.generate_scf_state(&guide, controls)?;
    crate::calculator::require_converged_probe(&state, "molecular Faraday C guide")?;
    let guide_count = state
        .electronic_state
        .electron_count
        .ok_or_else(|| invalid("missing guide electron count"))?;
    let frozen_electrons = options
        .frozen_orbitals
        .checked_mul(2)
        .ok_or_else(|| invalid("invalid frozen orbital count"))?;
    let end = frozen_electrons
        .checked_add(2 * n)
        .ok_or_else(|| invalid("invalid active orbital window"))?;
    if options.frozen_orbitals >= state.ao_count {
        return Err(invalid(
            "the frozen window exhausts the guide orbital basis",
        ));
    }
    if !guide_count.is_multiple_of(2) || !(frozen_electrons..=end).contains(&guide_count) {
        return Err(invalid(
            "the even-electron guide's occupied valence space must fit within the frozen and active windows",
        ));
    }
    let target_count =
        guide_count as i64 + i64::from(options.guide_charge) - i64::from(molecule.total_charge());
    let active_electrons = target_count - frozen_electrons as i64;
    if !(1..2 * n as i64).contains(&active_electrons) {
        return Err(invalid(
            "the requested charge has no partially occupied active window",
        ));
    }
    let active_electrons = active_electrons as usize;
    let determinants: Vec<_> = (0..1_u16 << (2 * n))
        .filter(|d| d.count_ones() as usize == active_electrons)
        .collect();
    let active = guide_active_orbitals(&state, options.frozen_orbitals, n)?;
    let coefficients = &active.coefficients;
    let mut one_body = active
        .reference_fock((guide_count - frozen_electrons) / 2)
        .scaled(-1.0);
    let centre = active.energies[0];
    for (i, &energy) in active.energies.iter().enumerate() {
        one_body[(i, i)] += energy - centre;
    }
    let soc = spin_orbit_operator(&state.scc_potential, zeta)?;
    let mut h = lift_spatial(&one_body, c64::ONE);
    let s = &soc.operator;
    for (row_spin, col_spin, block) in [(0, 0, &s.aa), (0, 1, &s.ab), (1, 0, &s.ba), (1, 1, &s.bb)]
    {
        let re = project(coefficients, &block.re)?;
        let im = project(coefficients, &block.im)?;
        for i in 0..n {
            for j in 0..n {
                h[(row_spin * n + i, col_spin * n + j)] += c64::new(re[(i, j)], im[(i, j)]);
            }
        }
    }
    let mut h = lift_one_body(&determinants, &h);
    add_coulomb(&mut h, &determinants, &active);
    let origin = std::array::from_fn(|axis| {
        molecule
            .atoms()
            .iter()
            .map(|a| a.position[axis])
            .sum::<f64>()
            / molecule.len() as f64
    });
    let raw_d = ao_moment_matrices(&state.scc_potential, origin)?;
    let raw_l = angular_momentum_matrices(&state.scc_potential, MomentOrigin::Global(origin))?;
    let mut dipoles = Vec::with_capacity(3);
    let mut magnetic = Vec::with_capacity(3);
    for (axis, (d, l)) in raw_d.iter().zip(&raw_l).enumerate() {
        dipoles.push(lift_one_body(
            &determinants,
            &lift_spatial(&project(coefficients, d)?, -c64::ONE),
        ));
        magnetic.push(lift_one_body(
            &determinants,
            &zeeman(&project(coefficients, l)?, axis),
        ));
    }
    let reverse = time_reversal(&determinants, n);
    let mut tr_defect = time_reversal_residual(&h, &reverse, 1.0);
    for (d, z) in dipoles.iter().zip(&magnetic) {
        tr_defect = tr_defect.max(time_reversal_residual(d, &reverse, 1.0));
        tr_defect = tr_defect.max(time_reversal_residual(z, &reverse, -1.0));
    }
    if !tr_defect.is_finite() || tr_defect > 1e-9 {
        return Err(invalid(format!(
            "active CI time-reversal defect {tr_defect:.6e}"
        )));
    }
    Ok(CurieCi {
        h,
        dipoles: dipoles
            .try_into()
            .map_err(|_| invalid("missing electric dipole axes"))?,
        magnetic: magnetic
            .try_into()
            .map_err(|_| invalid("missing magnetic moment axes"))?,
        active_electrons,
        origin,
        time_reversal_residual: tr_defect,
        max_scf_residual: state
            .scf
            .history
            .last()
            .map_or(0.0, |cycle| cycle.residual_rms),
        zeta_provenance: soc.parameters.source().provenance(),
        zeta_limitation: soc.parameters.source().limitation(),
    })
}

/// Isotropic weak-field population contribution of the lowest molecular CI
/// multiplet. The orbitals are frozen and normalized in the physical Gaussian
/// metric. The guide's active HF field is subtracted before adding active CI
/// repulsion, so the active HF Fock at the guide filling is recovered.
/// Orbital Zeeman uses the molecular centroid. This model resolves only
/// the population term of lines from the ground multiplet.
pub fn molecular_faraday_curie(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    zeta: &ZetaModel,
    options: &MolecularCurieOptions,
) -> Result<MolecularCurieSpectrum> {
    let kbt = KT_PER_KELVIN * options.temperature_kelvin;
    if !kbt.is_finite() || kbt <= 0.0 {
        return Err(invalid("the temperature must be positive and finite"));
    }
    let ci = prepare_ci(calculator, molecule, scf, zeta, options)?;
    let n = ci.h.nrows();
    let eigen = generalized_hermitian_eigen(&ci.h, &Mat::identity(n, n))?;
    let minimum = eigen.values[0];
    let resolution = 256.0
        * f64::EPSILON
        * eigen
            .values
            .last()
            .unwrap()
            .abs()
            .max(minimum.abs())
            .max(1.0);
    let ground = spectral_group(&eigen.values, 0, resolution);
    if ground.end == n || (ci.active_electrons % 2 == 1 && ground.len() % 2 != 0) {
        return Err(invalid(
            "the CI spectrum has no isolated ground multiplet with excited bands",
        ));
    }
    let vectors = &eigen.vectors;
    let hv = &ci.h * vectors;
    let mut residual = 0.0_f64;
    for state in 0..n {
        for row in 0..n {
            residual = residual
                .max((hv[(row, state)] - vectors[(row, state)] * eigen.values[state]).norm());
        }
    }
    if !residual.is_finite() || residual > 8.0 * resolution {
        return Err(invalid(format!(
            "active CI eigenproblem residual {residual:.6e} hartree"
        )));
    }
    let ground_energy = eigen.values[ground.clone()].iter().sum::<f64>() / ground.len() as f64;
    let weight = |e: f64| (-(e - minimum) / kbt).exp();
    let partition = eigen.values.iter().copied().map(weight).sum::<f64>();
    let ground_population = eigen.values[ground.clone()]
        .iter()
        .copied()
        .map(weight)
        .sum::<f64>()
        / partition;
    let initial = Mat::from_fn(n, ground.len(), |r, c| vectors[(r, c)]);
    let d = ci
        .dipoles
        .each_ref()
        .map(|d| vectors.adjoint() * d * &initial);
    let z = ci
        .magnetic
        .each_ref()
        .map(|z| complex_matrix(&(initial.adjoint() * z * &initial)));
    let mut bands = Vec::with_capacity(options.bands.min(n - ground.end));
    let mut start = ground.end;
    while start < n && bands.len() < options.bands {
        let final_rows = spectral_group(&eigen.values, start, resolution);
        let mut axis_faraday_c = [0.0; 3];
        for a in 0..3 {
            let contrast = circular_contrast(&d[(a + 1) % 3], &d[(a + 2) % 3], final_rows.clone());
            axis_faraday_c[a] = population_coefficient(&z[a], &contrast)?;
        }
        let faraday_c = axis_faraday_c.iter().sum::<f64>() / 3.0;
        let population_slope = faraday_c / kbt;
        if !population_slope.is_finite() {
            return Err(invalid("the population slope is outside the finite range"));
        }
        bands.push(MolecularCurieBand {
            omega: eigen.values[final_rows.clone()].iter().sum::<f64>() / final_rows.len() as f64
                - ground_energy,
            degeneracy: final_rows.len(),
            axis_faraday_c,
            faraday_c,
            population_slope,
            equilibrium_ground_slope: ground_population * population_slope,
        });
        start = final_rows.end;
    }
    Ok(MolecularCurieSpectrum {
        guide_charge: options.guide_charge,
        frozen_orbitals: options.frozen_orbitals,
        active_orbitals: options.active_orbitals,
        active_electrons: ci.active_electrons,
        determinants: n,
        temperature_kelvin: options.temperature_kelvin,
        kbt_hartree: kbt,
        ground_degeneracy: ground.len(),
        ground_gap_hartree: eigen.values[ground.end] - ground_energy,
        ground_population,
        magnetic_origin_bohr: ci.origin,
        time_reversal_residual: ci.time_reversal_residual,
        max_scf_residual: ci.max_scf_residual,
        max_ci_residual_hartree: residual,
        zeta_provenance: ci.zeta_provenance,
        zeta_limitation: ci.zeta_limitation,
        states: bands,
    })
}
