// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Primitive-cell observables of the fixed-cell Bloch spinor calculation.

use super::{
    MolecularGksHessian, MolecularGksResult, TotalSpinAnalysis, invalid, nuclear, stationary_point,
    stationary_stress,
};
use crate::calculator::GxtbCalculator;
use crate::error::Result;
use crate::integrals::GeneratedScfOptions;
use crate::magnetic::periodic::{SpinorOrbitalMagnetization, spinor_orbital};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::spin::noncollinear::BlochPencil;
use crate::spin::{SpinRotation, ZetaModel};

/// Highest Cartesian derivative requested of the stationary spinor state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GksDerivativeOrder {
    /// Internal and free energies.
    Energy,
    /// Also the analytic gradient of the free energy.
    Gradient,
    /// Also the relaxed analytic Hessian of the free energy.
    Hessian,
}

/// Spinor solution of a finite Born–von Kármán representation and its
/// observables normalized per primitive cell.
#[derive(Clone, Debug)]
pub struct PeriodicGksResult {
    /// Declared periodic lattice axes.
    pub periodic_axes: [bool; 3],
    /// Dimensions of the full Γ-centered Brillouin mesh.
    pub grid: [usize; 3],
    /// Number of primitive cells in the BvK torus.
    pub replicas: usize,
    /// The stationary determinant or thermal density on the full torus.
    pub supercell: MolecularGksResult,
    /// Cartesian gradient per primitive cell, in Hartree per bohr.
    pub gradient: Option<Vec<[f64; 3]>>,
    /// Stress tensor `σ = (1/V) dA/dε`, in Hartree per cubic bohr.
    pub stress: Option<[[f64; 3]; 3]>,
    /// Cartesian Hessian per primitive cell, in Hartree per bohr squared.
    pub hessian: Option<Matrix>,
    /// Maximum orbital response residual of the supercell solve.
    pub response_residual: Option<f64>,
    /// Number of global spin rotations removed from the orbital response.
    pub spin_rotation_nullity: Option<usize>,
    /// Smallest physical orbital curvature at zero temperature, in Hartree.
    pub smallest_orbital_curvature: Option<f64>,
    /// Smallest positive dimensionless thermal stability eigenvalue.
    pub thermal_stability_floor: Option<f64>,
    /// Maximum pre-symmetrization Cartesian antisymmetry of the BvK Hessian.
    pub supercell_hessian_asymmetry: Option<f64>,
}

impl PeriodicGksResult {
    /// Internal energy, per primitive cell in Hartree.
    pub fn energy(&self) -> f64 {
        self.supercell.energy.total() / self.replicas as f64
    }

    /// Mermin free energy, per primitive cell in Hartree.
    pub fn free_energy(&self) -> f64 {
        self.supercell.energy.free_energy() / self.replicas as f64
    }

    /// Multiplet fractions of the full finite BvK system. A thermal
    /// calculation uses its fixed electron-number Fermi ensemble sector.
    ///
    /// # Errors
    /// A projection failure, as in [MolecularGksResult::spin_weights].
    pub fn supercell_spin_weights(&self) -> Result<TotalSpinAnalysis> {
        self.supercell.spin_weights()
    }
}

/// Run periodic spinor g-xTB on the full Γ-centered Bloch mesh.
///
/// Input atoms, optional spin directions and returned Cartesian derivatives
/// are in primitive-cell order. Fractional changes to the lattice are outside
/// the Cartesian derivative. The spin texture repeats on the declared cell.
///
/// # Errors
/// A missing periodic lattice, a mesh along a nonperiodic axis, inconsistent
/// spin or atom layouts, missing positive overlap metrics, band degeneracy
/// across a zero-temperature filling, or a failed SCF or orbital response.
pub fn periodic_gks(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    options: GeneratedScfOptions,
    order: GksDerivativeOrder,
    site_rotations: Option<&[SpinRotation]>,
    soc_model: Option<&ZetaModel>,
) -> Result<PeriodicGksResult> {
    evaluate(
        calculator,
        primitive,
        options,
        order,
        false,
        site_rotations,
        soc_model,
    )
}

/// [`periodic_gks`] with the analytic stress tensor of the free energy at
/// fixed electron count and temperature. Atoms and lattice vectors follow the
/// strain, as in the collinear stress.
///
/// # Errors
/// As [`periodic_gks`], and NN parameter shifts, which the analytic stress
/// does not read.
pub fn periodic_gks_with_stress(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    options: GeneratedScfOptions,
    order: GksDerivativeOrder,
    site_rotations: Option<&[SpinRotation]>,
    soc_model: Option<&ZetaModel>,
) -> Result<PeriodicGksResult> {
    evaluate(
        calculator,
        primitive,
        options,
        order,
        true,
        site_rotations,
        soc_model,
    )
}

fn evaluate(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    options: GeneratedScfOptions,
    order: GksDerivativeOrder,
    stress: bool,
    site_rotations: Option<&[SpinRotation]>,
    soc_model: Option<&ZetaModel>,
) -> Result<PeriodicGksResult> {
    let PeriodicInput {
        axes,
        grid,
        replicas,
        torus,
        rotations,
        mut options,
    } = periodic_input(primitive, options, site_rotations)?;
    options.need_hessian = order == GksDerivativeOrder::Hessian;
    let gradient = order != GksDerivativeOrder::Energy;
    let (reference, point) = stationary_point(
        calculator,
        &torus,
        options,
        rotations.as_deref(),
        gradient,
        soc_model,
        Some(grid),
    )?;
    let mut result = PeriodicGksResult {
        periodic_axes: axes,
        grid,
        replicas,
        supercell: reference,
        gradient: None,
        stress: stress
            .then(|| stationary_stress(calculator, &torus, &point))
            .transpose()?,
        hessian: None,
        response_residual: None,
        spin_rotation_nullity: None,
        smallest_orbital_curvature: None,
        thermal_stability_floor: None,
        supercell_hessian_asymmetry: None,
    };
    if order == GksDerivativeOrder::Hessian {
        let MolecularGksHessian {
            reference,
            matrix,
            response_residual,
            spin_rotation_nullity,
            smallest_orbital_curvature,
            thermal_stability_floor,
            asymmetry,
            ..
        } = nuclear::relax(calculator, &torus, result.supercell, point)?;
        result.supercell = reference;
        result.hessian = Some(primitive_hessian(&matrix, 3 * primitive.len(), replicas));
        result.response_residual = Some(response_residual);
        result.spin_rotation_nullity = Some(spin_rotation_nullity);
        result.smallest_orbital_curvature = smallest_orbital_curvature;
        result.thermal_stability_floor = thermal_stability_floor;
        result.supercell_hessian_asymmetry = Some(asymmetry);
    }
    result.gradient = result.supercell.gradient.as_ref().map(|gradient| {
        let mut primitive_gradient = vec![[0.0; 3]; primitive.len()];
        for cell in gradient.chunks_exact(primitive.len()) {
            for (target, value) in primitive_gradient.iter_mut().zip(cell) {
                for axis in 0..3 {
                    target[axis] += value[axis] / replicas as f64;
                }
            }
        }
        primitive_gradient
    });
    Ok(result)
}

/// Evaluate the projected orbital magnetization of a stationary complex
/// periodic GKS reference. SOC and the initial spin texture are the same
/// inputs as in [`periodic_gks`].
///
/// The result is a moment per primitive volume in atomic units. The chemical
/// potential, in Hartree, lies inside the global gap. Omitting it selects
/// the midpoint. The calculation uses the spin-independent Gaussian metric
/// and the represented spinor Fock space for the modern-theory energy term.
/// See [Ceresoli et al.](https://doi.org/10.1103/PhysRevB.74.024408).
///
/// # Errors
/// A non-bulk cell, finite electronic temperature, incomplete k mesh,
/// non-insulating occupation, invalid chemical potential or failed SCF.
pub fn periodic_gks_orbital_magnetization(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    options: GeneratedScfOptions,
    site_rotations: Option<&[SpinRotation]>,
    soc_model: Option<&ZetaModel>,
    chemical_potential: Option<f64>,
) -> Result<SpinorOrbitalMagnetization> {
    let lattice = primitive
        .cell()
        .ok_or_else(|| invalid("periodic GKS requires a lattice"))?;
    crate::periodic::reduced::require_bulk(lattice, "spinor orbital magnetization")?;
    if options.resolved_electronic_kt() != 0.0 {
        return Err(invalid(
            "spinor orbital magnetization needs zero electronic temperature",
        ));
    }
    let PeriodicInput {
        grid,
        torus,
        rotations,
        mut options,
        ..
    } = periodic_input(primitive, options, site_rotations)?;
    options.need_hessian = false;
    let (reference, point) = stationary_point(
        calculator,
        &torus,
        options,
        rotations.as_deref(),
        false,
        soc_model,
        Some(grid),
    )?;
    let generated = &point.generated;
    let pencil = BlochPencil::new(
        &torus,
        grid,
        &generated.overlap,
        &generated.scc_potential.ao_shell,
        &generated.shell_atoms,
    )?;
    spinor_orbital::orbital_magnetization_of_spinor(
        generated,
        &reference.spinor,
        &pencil,
        lattice,
        grid,
        chemical_potential,
    )
}

struct PeriodicInput {
    axes: [bool; 3],
    grid: [usize; 3],
    replicas: usize,
    torus: Molecule,
    rotations: Option<Vec<SpinRotation>>,
    options: GeneratedScfOptions,
}

fn periodic_input(
    primitive: &Molecule,
    mut options: GeneratedScfOptions,
    site_rotations: Option<&[SpinRotation]>,
) -> Result<PeriodicInput> {
    let axes = primitive
        .periodicity()
        .ok_or_else(|| invalid("periodic GKS requires a lattice"))?
        .axes();
    let grid = options.kpoint_grid.take().unwrap_or([1; 3]);
    if options.reduce_kpoints_by_time_reversal {
        return Err(invalid(
            "periodic GKS requires the full mesh because the spinor state can break time reversal",
        ));
    }
    let replicas = grid
        .into_iter()
        .try_fold(1_usize, |product, n| product.checked_mul(n))
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("invalid periodic GKS grid size"))?;
    let torus = crate::periodic::supercell(primitive, grid)?;
    let rotations = if let Some(rotations) = site_rotations {
        if rotations.len() != primitive.len() {
            return Err(invalid(
                "periodic GKS requires one initial spin rotation per primitive atom",
            ));
        }
        Some(rotations.repeat(replicas))
    } else {
        None
    };
    Ok(PeriodicInput {
        axes,
        grid,
        replicas,
        torus,
        rotations,
        options,
    })
}

fn primitive_hessian(supercell: &Matrix, n: usize, replicas: usize) -> Matrix {
    let mut matrix = Matrix::zeros(n, n);
    for left in 0..replicas {
        for right in 0..replicas {
            for i in 0..n {
                for j in 0..n {
                    matrix[(i, j)] += supercell[(left * n + i, right * n + j)] / replicas as f64;
                }
            }
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Atom, ParameterStore, periodic::Lattice};

    fn periodic_oh() -> Result<(Molecule, ZetaModel)> {
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.85],
                },
            ],
            0,
            2,
        )?
        .with_cell(Lattice::new([
            [9.0, 0.0, 0.0],
            [0.0, 9.0, 0.0],
            [0.0, 0.0, 10.0],
        ])?);
        let model = ZetaModel::Supplied {
            values: (1..=3)
                .flat_map(|l| [((1, l), 0.0), ((8, l), 0.015)])
                .collect(),
            provenance: "Controlled on-site oxygen spin–orbit coefficient in Hartree".to_owned(),
        };
        Ok((molecule, model))
    }

    #[test]
    fn hydroxy_crystal_orbital_moment_matches_independent_momentum_projectors() -> Result<()> {
        let calculator = GxtbCalculator::new(ParameterStore::standard());
        let (primitive, model) = periodic_oh()?;
        let lattice = primitive.cell().unwrap();
        let steps = [0.008, 0.004, 0.002, 0.001];
        for grid in [[1, 1, 1], [2, 1, 1]] {
            let options = GeneratedScfOptions {
                kpoint_grid: Some(grid),
                include_d4: false,
                ..Default::default()
            };
            let prepared = periodic_input(&primitive, options, None)?;
            let (state, point) = stationary_point(
                &calculator,
                &prepared.torus,
                prepared.options,
                None,
                false,
                Some(&model),
                Some(grid),
            )?;
            let generated = &point.generated;
            let pencil = BlochPencil::new(
                &prepared.torus,
                grid,
                &generated.overlap,
                &generated.scc_potential.ao_shell,
                &generated.shell_atoms,
            )?;
            let bands = state.spinor.bands.as_ref().unwrap();
            let highest = bands
                .energies
                .iter()
                .map(|e| e[6])
                .fold(f64::NEG_INFINITY, f64::max);
            let lowest = bands
                .energies
                .iter()
                .map(|e| e[7])
                .fold(f64::INFINITY, f64::min);
            let potentials = [
                0.75 * highest + 0.25 * lowest,
                0.25 * highest + 0.75 * lowest,
            ];
            let mut slopes = [[0.0; 2]; 2];
            for (side, mu) in potentials.into_iter().enumerate() {
                let analytic = spinor_orbital::orbital_magnetization_of_spinor(
                    generated,
                    &state.spinor,
                    &pencil,
                    lattice,
                    grid,
                    Some(mu),
                )?
                .orbital
                .m;
                let estimates = spinor_orbital::orbital_moment_from_projector_differences(
                    generated,
                    &state.spinor,
                    &pencil,
                    lattice,
                    grid,
                    steps,
                    Some(mu),
                )?;
                let difference = |estimate: &[f64; 3]| {
                    analytic
                        .iter()
                        .zip(estimate)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f64, f64::max)
                };
                let errors = estimates.each_ref().map(difference);
                let refined =
                    std::array::from_fn(|a| (4.0 * estimates[3][a] - estimates[2][a]) / 3.0);
                let richardson = difference(&refined);
                slopes[side] = [analytic[2], refined[2]];
                println!(
                    "Periodic OH {grid:?} at mu={mu:.8e} Eh, M={analytic:?} a.u.; finite momentum errors {errors:?}, Richardson {richardson:.9e}"
                );
                assert!(analytic[2].abs() > 1e-7);
                assert!((3.5..4.5).contains(&(errors[0] / errors[1])));
                assert!(richardson < 1e-10);
            }
            let [analytic, independent] = std::array::from_fn(|i| {
                (slopes[1][i] - slopes[0][i]) / (potentials[1] - potentials[0])
            });
            println!(
                "Periodic OH {grid:?} in-gap slope {analytic:.9e} a.u./Eh, independent {independent:.9e}"
            );
            assert!(analytic.abs() > 1e-10);
            assert!((analytic - independent).abs() < 1e-10);
        }
        Ok(())
    }

    #[test]
    fn projected_orbital_magnetization_reverses_on_a_periodic_spinor_radical() {
        use crate::response::perturbation::Provenance;

        let calculator = GxtbCalculator::new(ParameterStore::standard());
        let (primitive, model) = periodic_oh().unwrap();
        let up = [SpinRotation::identity(); 2];
        let down = [SpinRotation::about([1.0, 0.0, 0.0], std::f64::consts::PI).unwrap(); 2];
        for grid in [[1, 1, 1], [2, 1, 1]] {
            let options = GeneratedScfOptions {
                kpoint_grid: Some(grid),
                include_d4: false,
                ..GeneratedScfOptions::default()
            };
            let evaluate = |rotations, soc, mu| {
                periodic_gks_orbital_magnetization(
                    &calculator,
                    &primitive,
                    options.clone(),
                    Some(rotations),
                    soc,
                    mu,
                )
                .unwrap()
                .orbital
            };
            let first = evaluate(&up, Some(&model), None);
            let reversed = evaluate(&down, Some(&model), None);
            let control = evaluate(&up, None, None);
            assert!(first.converged && first.provenance == Provenance::Analytic);
            assert!(first.m[2].abs() > 1e-7 && first.m[0].abs().max(first.m[1].abs()) < 1e-12);
            for ((&a, &b), &zero) in first.m.iter().zip(&reversed.m).zip(&control.m) {
                assert!((a + b).abs() < 1e-12);
                assert!(zero.abs() < 1e-12);
            }
            // At the same stationary density, sample both halves of the gap.
            let reference = periodic_gks(
                &calculator,
                &primitive,
                options.clone(),
                GksDerivativeOrder::Energy,
                Some(&up),
                Some(&model),
            )
            .unwrap();
            let bands = reference.supercell.spinor.bands.unwrap();
            let occupied = bands
                .energies
                .iter()
                .map(|row| row[6])
                .fold(f64::NEG_INFINITY, f64::max);
            let empty = bands
                .energies
                .iter()
                .map(|row| row[7])
                .fold(f64::INFINITY, f64::min);
            let left = evaluate(&up, Some(&model), Some(0.75 * occupied + 0.25 * empty));
            let right = evaluate(&up, Some(&model), Some(0.25 * occupied + 0.75 * empty));
            let mu_effect = left
                .m
                .into_iter()
                .zip(right.m)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            println!(
                "Periodic OH grid {grid:?}: M={:?}, reversed={:?}, SOC-off={:?}, in-gap spread {mu_effect:.9e} a.u.",
                first.m, reversed.m, control.m
            );
            for (axis, &central) in first.m.iter().enumerate() {
                let midpoint = 0.5 * (left.m[axis] + right.m[axis]);
                assert!((central - midpoint).abs() < 1e-13);
            }
        }
    }
}
