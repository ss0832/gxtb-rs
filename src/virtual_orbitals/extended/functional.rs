// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite-basis Hartree–Fock energy and its first two derivatives follow
//! Roothaan, <https://doi.org/10.1103/RevModPhys.23.69>. The g-xTB potential and
//! analytic charge/spin kernel use the frozen q-vSZP parent basis throughout.

use super::{invalid, sum};
use crate::formula::CoulombShell;
use crate::hessian::cpscf::cpscf_analytic_kernel_apply;
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::integrals::GeneratedScfState;
use crate::matrix::Matrix;
use crate::scf::{
    EigenDecomposition, ScfInput, ScfOptions, ScfPotential, UnrestrictedScfInput,
    UnrestrictedScfPotential, run_scf_with_potential, run_unrestricted_scf_with_potential,
};
use crate::virtual_orbitals::{canonical_space, congruence, gaussians, symmetric_eigen};
use crate::{Molecule, Result};

pub(super) fn selection(n: usize, offset: usize, count: usize) -> Matrix {
    let mut result = Matrix::zeros(n, count);
    for i in 0..count {
        result[(offset + i, i)] = 1.0;
    }
    result
}

fn metric_power(s: &Matrix, exponent: f64) -> Result<Matrix> {
    if s.data().iter().any(|v| !v.is_finite()) {
        return Err(invalid("the parent or frozen-core metric is non-finite"));
    }
    let eigen = symmetric_eigen(s)?;
    if eigen.values[0] <= 1e-12 * eigen.values[eigen.values.len() - 1].max(1.0) {
        return Err(invalid(
            "the parent or frozen-core physical metric is rank deficient",
        ));
    }
    let mut scaled = eigen.vectors.clone();
    for j in 0..scaled.ncols() {
        let factor = eigen.values[j].powf(exponent);
        for i in 0..scaled.nrows() {
            scaled[(i, j)] *= factor;
        }
    }
    scaled.mul(&eigen.vectors.transpose())
}

fn remove(s: &Matrix, target: &mut Matrix, excluded: &Matrix) -> Result<()> {
    if excluded.ncols() == 0 {
        return Ok(());
    }
    let coefficients = excluded.transpose().mul(&s.mul(target)?)?;
    target.add_scaled_assign(&excluded.mul(&coefficients)?, -1.0)
}

fn project(matrix: &Matrix, basis: &Matrix) -> Result<Matrix> {
    basis.transpose().mul(&matrix.mul(basis)?)
}

fn lift(matrix: &Matrix, basis: &Matrix) -> Result<Matrix> {
    basis.mul(matrix)?.mul(&basis.transpose())
}

pub(super) struct HartreeFock {
    h: Matrix,
    pub one_electron: Matrix,
    pub repulsion: gaussians::PackedRepulsion,
}

pub(super) struct Functional {
    pub basis: Matrix,
    pub restricted: bool,
    pub original_count: usize,
    pub parent: GeneratedScfState,
    pub parent_map: Matrix,
    pub hf: Option<HartreeFock>,
}

pub(super) struct Ground {
    pub energy: f64,
    pub residual: f64,
    pub cycles: usize,
    pub orbitals: [EigenDecomposition; 2],
    pub densities: [Matrix; 2],
    base: [Matrix; 2],
}

impl Functional {
    pub fn new(
        molecule: &Molecule,
        shells: &[CoulombShell],
        overlap: &Matrix,
        frozen: usize,
        parent: GeneratedScfState,
        cutoff: f64,
    ) -> Result<Self> {
        let n = overlap.nrows();
        let n0 = parent.ao_count;
        let mut core = selection(n, n0, frozen);
        if frozen > 0 {
            core = core.mul(&metric_power(&congruence(overlap, &core)?, -0.5)?)?;
        }
        let mut original = selection(n, 0, n0);
        remove(overlap, &mut original, &core)?;
        original = original.mul(&metric_power(&congruence(overlap, &original)?, -0.5)?)?;
        let mut diffuse = selection(n, n0 + frozen, n - n0 - frozen);
        if diffuse.ncols() > 0 {
            remove(overlap, &mut diffuse, &core)?;
            remove(overlap, &mut diffuse, &original)?;
            let metric = congruence(overlap, &diffuse)?;
            let largest = symmetric_eigen(&metric)?.values[metric.nrows() - 1];
            let threshold = cutoff.max(f64::EPSILON * metric.nrows() as f64) * largest.max(1.0);
            if largest > threshold {
                diffuse = diffuse.mul(&canonical_space(&metric, cutoff, diffuse.ncols())?)?;
            } else {
                diffuse = Matrix::zeros(n, 0);
            }
        }
        let mut basis = Matrix::zeros(n, n0 + diffuse.ncols());
        for i in 0..n {
            for j in 0..n0 {
                basis[(i, j)] = original[(i, j)];
            }
            for j in 0..diffuse.ncols() {
                basis[(i, n0 + j)] = diffuse[(i, j)];
            }
        }
        let mut parent_map = Matrix::zeros(n0, basis.ncols());
        let parent_metric = metric_power(&parent.overlap, -0.5)?;
        for i in 0..n0 {
            for j in 0..n0 {
                parent_map[(i, j)] = parent_metric[(i, j)];
            }
        }
        let hf = if diffuse.ncols() == 0 {
            None
        } else {
            let integrals = gaussians::Integrals::build(molecule, shells, true)?;
            let repulsion = integrals.packed_repulsion()?;
            let frozen_density = core.mul(&core.transpose())?;
            let [core_jk, _] = repulsion.spin_actions(&frozen_density, &frozen_density);
            let mut h = congruence(&integrals.core, &basis)?;
            h.add_assign(&congruence(&core_jk, &basis)?)?;
            Some(HartreeFock {
                h,
                one_electron: integrals.core,
                repulsion,
            })
        };
        Ok(Self {
            basis,
            restricted: parent.unrestricted_scf.is_none(),
            parent,
            parent_map,
            hf,
            original_count: n0,
        })
    }

    pub(super) fn mask_outside_parent(&self, density: &Matrix) -> Matrix {
        let mut projected = Matrix::zeros(density.nrows(), density.ncols());
        for i in 0..self.original_count {
            for j in 0..self.original_count {
                projected[(i, j)] = density[(i, j)];
            }
        }
        projected
    }

    fn hf_difference(&self, alpha: &Matrix, beta: &Matrix) -> Result<[Matrix; 2]> {
        let Some(hf) = &self.hf else {
            let n = self.basis.ncols();
            return Ok([Matrix::zeros(n, n), Matrix::zeros(n, n)]);
        };
        let full = hf
            .repulsion
            .spin_actions(&lift(alpha, &self.basis)?, &lift(beta, &self.basis)?);
        let projected = hf.repulsion.spin_actions(
            &lift(&self.mask_outside_parent(alpha), &self.basis)?,
            &lift(&self.mask_outside_parent(beta), &self.basis)?,
        );
        let difference = |full: &Matrix, parent: &Matrix| {
            project(full, &self.basis)?
                .sub(&self.mask_outside_parent(&project(parent, &self.basis)?))
        };
        Ok([
            difference(&full[0], &projected[0])?,
            difference(&full[1], &projected[1])?,
        ])
    }

    fn hf_energy_fock(&self, alpha: &Matrix, beta: &Matrix) -> Result<(f64, [Matrix; 2])> {
        let mut fock = self.hf_difference(alpha, beta)?;
        let mut energy = 0.0;
        if let Some(hf) = &self.hf {
            let h = hf.h.sub(&self.mask_outside_parent(&hf.h))?;
            for (f, d) in fock.iter_mut().zip([alpha, beta]) {
                energy += 0.5 * f.trace_product(d)? + h.trace_product(d)?;
                f.add_assign(&h)?;
            }
        }
        Ok((energy, fock))
    }

    pub(super) fn initial(&self, density: &Matrix) -> Result<Matrix> {
        let to_orthogonal = self.parent.overlap.mul(&self.parent_map)?;
        congruence(density, &to_orthogonal)
    }

    fn parent_one_electron(&self) -> Result<Matrix> {
        let mut h = self.parent.h0.clone();
        if let Some(anisotropy) = &self.parent.electronic_state.h0_anisotropy {
            h.add_assign(anisotropy)?;
        }
        congruence(&h, &self.parent_map)
    }

    pub fn solve(
        &mut self,
        counts: [usize; 2],
        options: &ScfOptions,
        parent_energy: f64,
    ) -> Result<Ground> {
        let n = self.basis.ncols();
        let h0 = self.parent_one_electron()?;
        let restricted = self.restricted;
        let (initial_a, initial_b) = if let Some(uhf) = &self.parent.unrestricted_scf {
            (
                self.initial(&uhf.alpha_density)?,
                self.initial(&uhf.beta_density)?,
            )
        } else {
            let half = self.initial(&self.parent.scf.density)?.scaled(0.5);
            (half.clone(), half)
        };
        let overlap = Matrix::identity(n);
        let mut seed_a = h0.clone();
        let mut seed_b = h0.clone();
        let initial_total = sum(&initial_a, &initial_b)?;
        let seed_energy = h0.trace_product(&initial_total)?
            + if restricted {
                self.energy_and_fock(&initial_total, &mut seed_a)?
            } else {
                self.energy_and_focks(&initial_a, &initial_b, &mut seed_a, &mut seed_b)?
            };
        let (energy, cycles, converged, history, densities, focks) = if restricted {
            let input = ScfInput {
                h_core: h0,
                overlap,
                electrons: counts[0] + counts[1],
                initial_density: Some(initial_total),
            };
            let r = run_scf_with_potential(&input, self, options)?;
            let half = r.density.scaled(0.5);
            (
                r.energy_electronic,
                r.cycles,
                r.converged,
                r.history,
                [half.clone(), half],
                [r.fock.clone(), r.fock],
            )
        } else {
            let input = UnrestrictedScfInput {
                h_core: h0,
                overlap,
                alpha_electrons: counts[0],
                beta_electrons: counts[1],
                initial_alpha_density: Some(initial_a),
                initial_beta_density: Some(initial_b),
            };
            let r = run_unrestricted_scf_with_potential(&input, self, options)?;
            (
                r.energy_electronic,
                r.cycles,
                r.converged,
                r.history,
                [r.alpha_density, r.beta_density],
                [r.alpha_fock, r.beta_fock],
            )
        };
        let last = history
            .last()
            .ok_or_else(|| invalid("SCF produced no iteration history"))?;
        if !converged {
            return Err(invalid(format!(
                "augmented ground-state SCF failed after {cycles} cycles (energy change {:.3e} Eh, density RMS {:.3e}, residual RMS {:.3e} Eh)",
                last.energy_delta, last.density_rms, last.residual_rms
            )));
        }
        let residual = focks
            .iter()
            .zip(&densities)
            .map(|(f, p)| Ok(f.mul(p)?.sub(&p.mul(f)?)?.max_abs()))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .fold(0.0_f64, f64::max);
        let orbitals = [symmetric_eigen(&focks[0])?, symmetric_eigen(&focks[1])?];
        let base = [
            lift(&densities[0], &self.parent_map)?,
            lift(&densities[1], &self.parent_map)?,
        ];
        let total = sum(&base[0], &base[1])?;
        let variables = self
            .parent
            .scc_potential
            .scc_variables_from_density(&total)?;
        self.parent.electronic_state.charge_shell_charges = Some(variables.shell_charges);
        self.parent.electronic_state.atomic_charges = Some(variables.atomic_charges);
        self.parent.electronic_state.density = Some(total);
        if !restricted {
            self.parent.electronic_state.alpha_density = Some(base[0].clone());
            self.parent.electronic_state.beta_density = Some(base[1].clone());
        }
        Ok(Ground {
            energy: parent_energy + (energy - seed_energy),
            residual,
            cycles,
            orbitals,
            densities,
            base,
        })
    }

    pub fn kernel(
        &mut self,
        ground: &Ground,
        alpha: &Matrix,
        beta: &Matrix,
    ) -> Result<[Matrix; 2]> {
        let mut result = self.hf_difference(alpha, beta)?;
        // The standard g-xTB energy depends on the symmetric real density.
        // Its coupling in the antisymmetric sector is zero by definition.
        let mut pa = lift(alpha, &self.parent_map)?;
        let mut pb = lift(beta, &self.parent_map)?;
        pa.symmetrize();
        pb.symmetrize();
        let state = &self.parent.electronic_state;
        let potential = &mut self.parent.scc_potential;
        let options = &self.parent.scc_options;
        if self.restricted {
            let response = cpscf_analytic_kernel_apply(state, potential, options, &sum(&pa, &pb)?)?;
            let response = project(&response, &self.parent_map)?;
            result[0].add_assign(&response)?;
            result[1].add_assign(&response)?;
        } else {
            let (a, b) = ucphf_analytic_kernel_apply(
                state,
                potential,
                options,
                &ground.base[0],
                &ground.base[1],
                &pa,
                &pb,
            )?;
            result[0].add_assign(&project(&a, &self.parent_map)?)?;
            result[1].add_assign(&project(&b, &self.parent_map)?)?;
        }
        Ok(result)
    }
}

impl ScfPotential for Functional {
    fn energy_and_fock(&mut self, density: &Matrix, fock: &mut Matrix) -> Result<f64> {
        let (e, original) = self
            .parent
            .scc_potential
            .nonlinear_energy_and_fock(&lift(density, &self.parent_map)?)?;
        fock.add_assign(&congruence(&original, &self.parent_map)?)?;
        let half = density.scaled(0.5);
        let (e_hf, [hf, _]) = self.hf_energy_fock(&half, &half)?;
        fock.add_assign(&hf)?;
        Ok(e + e_hf)
    }
}

impl UnrestrictedScfPotential for Functional {
    fn energy_and_focks(
        &mut self,
        alpha: &Matrix,
        beta: &Matrix,
        alpha_fock: &mut Matrix,
        beta_fock: &mut Matrix,
    ) -> Result<f64> {
        let mut original_a = Matrix::zeros(self.original_count, self.original_count);
        let mut original_b = Matrix::zeros(self.original_count, self.original_count);
        let energy = self.parent.scc_potential.energy_and_focks(
            &lift(alpha, &self.parent_map)?,
            &lift(beta, &self.parent_map)?,
            &mut original_a,
            &mut original_b,
        )?;
        let (e_hf, [hf_a, hf_b]) = self.hf_energy_fock(alpha, beta)?;
        alpha_fock.add_assign(&congruence(&original_a, &self.parent_map)?)?;
        beta_fock.add_assign(&congruence(&original_b, &self.parent_map)?)?;
        alpha_fock.add_assign(&hf_a)?;
        beta_fock.add_assign(&hf_b)?;
        Ok(energy + e_hf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtual_orbitals::extended::{ExtendedTdOptions, Storage, basis, response};
    use crate::{Atom, GeneratedScfOptions, GxtbCalculator, ParameterStore};

    fn setup() -> (Functional, Ground, ScfOptions, [usize; 2], [Matrix; 3]) {
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.432, 0.0, 1.107],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.432, 0.0, 1.107],
                },
            ],
            0,
        )
        .unwrap();
        let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1e-13;
        scf.scf.density_tolerance = 2e-11;
        scf.scf.residual_tolerance = 2e-11;
        let options = ExtendedTdOptions {
            shells: 1,
            max_l: 1,
            ..Default::default()
        };
        let (parent, state) = calc
            .calculate_with_generated_state(&molecule, scf.clone())
            .unwrap();
        let (shells, frozen, counts) =
            basis(&calc, &molecule, &state, &options, Storage::Spectrum).unwrap();
        let [s, x, y, z] = gaussians::cross_moments(&shells, &shells, [0.0; 3]).unwrap();
        let mut model =
            Functional::new(&molecule, &shells, &s, frozen, state, options.metric_cutoff).unwrap();
        let ground = model
            .solve(counts, &scf.scf, parent.energy.total())
            .unwrap();
        (
            model,
            ground,
            scf.scf,
            counts,
            [x, y, z].map(|d| d.scaled(-1.0)),
        )
    }

    #[test]
    fn projected_energy_fock_and_kernel_are_consistent_for_every_component() {
        let (mut model, ground, _, counts, _) = setup();
        let c = &ground.orbitals[0].vectors;
        let p = crate::scf::density_from_orbitals(c, counts[0] + counts[1]).unwrap();
        let n = c.ncols();
        let mut direction = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let val = (0.39 * (1 + 3 * i + 2 * j) as f64).cos() / n as f64;
                direction[(i, j)] = val;
                direction[(j, i)] = val;
            }
        }
        let half = direction.scaled(0.5);
        let expected_kernel = model.kernel(&ground, &half, &half).unwrap()[0].clone();
        let mut f = Matrix::zeros(n, n);
        model.energy_and_fock(&p, &mut f).unwrap();
        let expected_slope = f.trace_product(&direction).unwrap();
        let eval = |model: &mut Functional, h: f64| {
            let p = sum(&p, &direction.scaled(h)).unwrap();
            let mut f = Matrix::zeros(n, n);
            let energy = model.energy_and_fock(&p, &mut f).unwrap();
            (energy, f)
        };
        let mut errors = Vec::new();
        for h in [2e-3, 1e-3, 5e-4, 2.5e-4] {
            let (ep, fp) = eval(&mut model, h);
            let (em, fm) = eval(&mut model, -h);
            let derivative = fp.sub(&fm).unwrap().scaled(0.5 / h);
            let slope_error = ((ep - em) / (2.0 * h) - expected_slope).abs();
            let kernel_error = derivative.sub(&expected_kernel).unwrap().max_abs();
            println!(
                "augmented water h={h:.3e}, energy slope error {slope_error:.3e}, kernel component error {kernel_error:.3e}"
            );
            errors.push((slope_error, kernel_error));
        }
        let (slope_error, kernel_error) = *errors.last().unwrap();
        assert!(slope_error < 1e-7, "{errors:?}");
        assert!(kernel_error < 1e-7, "{errors:?}");
        let signal = expected_kernel.max_abs();
        println!("augmented water maximum kernel action {signal:.3e} Eh");
        assert!(signal > 1e4 * kernel_error.max(f64::EPSILON));
    }

    #[test]
    fn static_rpa_polarizability_is_the_reconverged_dipole_derivative() {
        let (mut model, ground, scf, counts, dipoles) = setup();
        let n = ground.orbitals[0].vectors.ncols();
        let spectrum = response::solve_with_shapes(
            &mut model,
            &ground,
            counts,
            &dipoles,
            &ExtendedTdOptions::default(),
            false,
        )
        .unwrap();
        let rpa = spectrum.rpa.unwrap().polarizability(0.0).unwrap();
        let h0 = model.parent_one_electron().unwrap();
        let moments = dipoles.map(|d| project(&d, &model.basis).unwrap());
        let p = crate::scf::density_from_orbitals(&ground.orbitals[0].vectors, counts.iter().sum())
            .unwrap();
        let mut max_error: f64 = 0.0;
        for field in 0..3 {
            let mut evaluate = |step: f64| -> [f64; 3] {
                let h = sum(&h0, &moments[field].scaled(-step)).unwrap();
                let input = ScfInput {
                    h_core: h,
                    overlap: Matrix::identity(n),
                    electrons: counts.iter().sum(),
                    initial_density: Some(p.clone()),
                };
                let r = run_scf_with_potential(&input, &mut model, &scf).unwrap();
                assert!(r.converged, "finite-field SCF or a symmetry branch failed");
                std::array::from_fn(|d| r.density.trace_product(&moments[d]).unwrap())
            };
            let steps = [4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4];
            let odd_moments: [[f64; 3]; 5] = steps.map(|step| {
                let positive = evaluate(step);
                let negative = evaluate(-step);
                std::array::from_fn(|d| positive[d] - negative[d])
            });
            for (k, &step) in steps.iter().enumerate().skip(1) {
                let numerical: [f64; 3] = std::array::from_fn(|d| {
                    (8.0 * odd_moments[k][d] - odd_moments[k - 1][d]) / (12.0 * step)
                });
                let error: f64 = (0..3)
                    .map(|d| (rpa[d][field] - numerical[d]).abs())
                    .fold(0.0, f64::max);
                println!(
                    "augmented water field={field} h={step:.3e}, RPA static {:?}, field derivative {numerical:?}, largest error {error:.3e}",
                    rpa.map(|row| row[field])
                );
                if step == 5e-4 {
                    max_error = max_error.max(error);
                }
            }
        }
        assert!(
            max_error < 5e-6,
            "maximum all-component polarizability error {max_error:e}"
        );
    }
}
