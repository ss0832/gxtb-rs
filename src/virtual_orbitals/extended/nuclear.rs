// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Stationary ground-state gradient of the augmented difference energy.
//! The moving finite-basis terms follow Pulay,
//! <https://doi.org/10.1080/00268976900100941>.

use super::{
    ExtendedTdOptions, Storage, ao_count, basis, convergence,
    functional::{Functional, Ground, HartreeFock, selection},
    gaussians, invalid, sum, validate_reference,
};
use crate::formula::CoulombShell;
use crate::integrals::GeneratedScfState;
use crate::jet::Jet;
use crate::jet::builder::{Direction, JetDirections};
use crate::matrix::Matrix;
use crate::response::strain_frozen::FrozenContext;
use crate::virtual_orbitals::derivatives::{
    basis::shell_responses,
    fock::FockGeometry,
    ionic::{shell_owners, validated_coordinates},
    metric::{MatrixMotion, normalize_frame},
};
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule, Result};

/// Augmented ground energy and its stationary Cartesian gradient.
#[derive(Clone, Debug)]
pub struct ExtendedGroundGradient {
    pub coordinates: Vec<usize>,
    pub parent_energy_hartree: f64,
    pub ground_energy_hartree: f64,
    /// The ground energy correction relative to the g-xTB parent.
    pub correction_gradient: Vec<f64>,
    pub parent_gradient: Vec<f64>,
    /// The total augmented gradient in hartree/bohr.
    pub ground_gradient: Vec<f64>,
    pub ground_scf_residual_hartree: f64,
}

pub(super) fn first_motion(value: Matrix, derivative: Matrix) -> MatrixMotion {
    MatrixMotion {
        value,
        y: Matrix::zeros(derivative.nrows(), derivative.ncols()),
        xy: Matrix::zeros(derivative.nrows(), derivative.ncols()),
        x: derivative,
    }
}

fn remove(frame: &mut MatrixMotion, occupied: &MatrixMotion, metric: &MatrixMotion) -> Result<()> {
    let shared = occupied.transpose().mul(metric)?.mul(frame)?;
    frame.add_scaled_assign(&occupied.mul(&shared)?, -1.0)
}

pub(super) fn join_columns(a: &Matrix, b: &Matrix) -> Matrix {
    let mut frame = Matrix::zeros(a.nrows(), a.ncols() + b.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            frame[(i, j)] = a[(i, j)];
        }
        for j in 0..b.ncols() {
            frame[(i, a.ncols() + j)] = b[(i, j)];
        }
    }
    frame
}

pub(super) fn frames(
    model: &Functional,
    frozen: usize,
    metric: &MatrixMotion,
) -> Result<(MatrixMotion, MatrixMotion)> {
    let nraw = metric.value.nrows();
    let n0 = model.original_count;
    let n = model.basis.ncols();
    let core = normalize_frame(&MatrixMotion::constant(selection(nraw, n0, frozen)), metric)?;
    let mut original = MatrixMotion::constant(selection(nraw, 0, n0));
    remove(&mut original, &core, metric)?;
    let original = normalize_frame(&original, metric)?;
    let mut diffuse = MatrixMotion::constant(model.basis.mul(&selection(n, n0, n - n0))?);
    // Transport the central diffuse frame through the moving projector.
    // At full rank the resulting frame spans the same subspace as canonical
    // orthogonalization, up to rotations within the diffuse block.
    remove(&mut diffuse, &core, metric)?;
    remove(&mut diffuse, &original, metric)?;
    let diffuse = normalize_frame(&diffuse, metric)?;
    let basis = MatrixMotion {
        value: join_columns(&original.value, &diffuse.value),
        x: join_columns(&original.x, &diffuse.x),
        y: join_columns(&original.y, &diffuse.y),
        xy: join_columns(&original.xy, &diffuse.xy),
    };
    if basis.value.sub(&model.basis)?.max_abs() > 1e-8 * model.basis.max_abs().max(1.0) {
        return Err(invalid(
            "the derivative basis differs from the augmented SCF frame",
        ));
    }
    Ok((basis, core.mul(&core.transpose())?))
}

fn lift(d: &Matrix, frame: &MatrixMotion) -> Result<MatrixMotion> {
    frame
        .mul(&MatrixMotion::constant(d.clone()))?
        .mul(&frame.transpose())
}

fn hartree_fock_derivative(
    hf: &HartreeFock,
    geometry: &FockGeometry,
    spin: &[MatrixMotion; 2],
) -> Result<f64> {
    let value = hf.repulsion.spin_actions(&spin[0].value, &spin[1].value);
    let first = geometry.spin_repulsion(&spin[0].value, &spin[1].value)?;
    let mut gradient = 0.0;
    for s in 0..2 {
        gradient += spin[s]
            .x
            .trace_product(&sum(&hf.one_electron, &value[s])?)?;
        gradient += spin[s].value.trace_product(geometry.one_electron())?;
        gradient += 0.5 * spin[s].value.trace_product(&first[s])?;
    }
    Ok(gradient)
}

type First = Jet<1, 1, 2>;

fn first_density(p: &MatrixMotion) -> Vec<Vec<First>> {
    (0..p.value.nrows())
        .map(|i| {
            (0..p.value.ncols())
                .map(|j| First::from_taylor([p.value[(i, j)], p.x[(i, j)]]))
                .collect()
        })
        .collect()
}

fn gx_difference(
    context: &FrozenContext<'_>,
    direction: Direction,
    map: &MatrixMotion,
    ground: &[Matrix; 2],
    seed: &[Matrix; 2],
    restricted: bool,
) -> Result<f64> {
    let directions = JetDirections::new(vec![direction], 1)?;
    let geometry = context.seed().seed_route_a::<1, 1, 2>(&directions)?;
    let energy = |spin: &[Matrix; 2]| {
        if restricted {
            context.on_seed_with_density(
                &geometry,
                &first_density(&lift(&sum(&spin[0], &spin[1])?, map)?),
            )
        } else {
            context.on_seed_with_spin_densities(
                &geometry,
                &first_density(&lift(&spin[0], map)?),
                &first_density(&lift(&spin[1], map)?),
            )
        }
    };
    let correction = energy(ground)?.total - energy(seed)?.total;
    Ok(correction.taylor_coefficients()[1])
}

pub(super) struct NuclearReference {
    pub model: Functional,
    pub ground: Ground,
    pub shells: Vec<CoulombShell>,
    pub overlap: Matrix,
    pub frozen: usize,
    pub counts: [usize; 2],
    pub parent_energy: f64,
    pub seed: [Matrix; 2],
    pub ordinary: Option<GeneratedScfState>,
    parent_gradient: Vec<[f64; 3]>,
}

pub(super) fn prepare(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &ExtendedTdOptions,
    storage: Storage,
) -> Result<NuclearReference> {
    let need_hessian = matches!(storage, Storage::Hessian);
    validate_reference(calculator, molecule, scf)?;
    let mut scf = scf.clone();
    // Nuclear stationarity is more sensitive to a residual orbital rotation
    // than the variational energy. Refine the actual reference used for the
    // derivative and preserve any stricter thresholds supplied by the caller.
    scf.scf.energy_tolerance = scf.scf.energy_tolerance.min(1e-12);
    scf.scf.density_tolerance = scf.scf.density_tolerance.min(1e-10);
    scf.scf.residual_tolerance = scf.scf.residual_tolerance.min(1e-10);
    scf.include_derivative_buffers = true;
    scf.derivative_streaming = false;
    scf.need_hessian = need_hessian;
    let (parent, state) = calculator.calculate_with_generated_state(molecule, scf.clone())?;
    let (shells, frozen, counts) = basis(calculator, molecule, &state, options, storage)?;
    convergence(&state, counts.iter().sum())?;
    let nraw = ao_count(&shells);
    let parent_energy = parent.energy.total();
    let [overlap, ..] = gaussians::cross_moments(&shells, &shells, molecule.atoms()[0].position)?;
    let usual_total = state.scf.density.clone();
    let usual_spins = state
        .unrestricted_scf
        .as_ref()
        .map(|u| [u.alpha_density.clone(), u.beta_density.clone()]);
    let ordinary = need_hessian.then(|| state.clone());
    let mut model = Functional::new(
        molecule,
        &shells,
        &overlap,
        frozen,
        state,
        options.metric_cutoff,
    )?;
    let n = model.basis.ncols();
    if n + frozen != nraw {
        return Err(invalid(
            "nuclear derivatives require an unscreened, fixed-rank augmented metric",
        ));
    }
    let seed = match usual_spins {
        Some([a, b]) => [model.initial(&a)?, model.initial(&b)?],
        None => {
            let half = model.initial(&usual_total)?.scaled(0.5);
            [half.clone(), half]
        }
    };
    let ground = model.solve(counts, &scf.scf, parent_energy)?;
    Ok(NuclearReference {
        model,
        ground,
        shells,
        overlap,
        frozen,
        counts,
        parent_energy,
        seed,
        ordinary,
        parent_gradient: parent.gradient,
    })
}

/// Derivative of the same variational ground energy used by the extended
/// TDA and RPA. The projected parent and the physical Gaussian basis carry
/// their separate moving metrics. Coordinates are zero-based and atom-major.
pub fn extended_ground_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &ExtendedTdOptions,
    coordinates: Option<&[usize]>,
) -> Result<ExtendedGroundGradient> {
    let coordinates = validated_coordinates(molecule, coordinates)?;
    let reference = prepare(calculator, molecule, scf, options, Storage::GroundGradient)?;
    ground_gradient(calculator, molecule, &reference, coordinates)
}

pub(super) fn ground_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    reference: &NuclearReference,
    coordinates: Vec<usize>,
) -> Result<ExtendedGroundGradient> {
    let NuclearReference {
        model,
        ground,
        shells,
        overlap,
        frozen,
        parent_energy,
        seed,
        ..
    } = reference;
    let n = model.basis.ncols();
    let n0 = model.original_count;
    let parent_gradient: Vec<_> = coordinates
        .iter()
        .map(|&i| reference.parent_gradient[i / 3][i % 3])
        .collect();
    let mut correction_gradient = vec![0.0; coordinates.len()];
    if let Some(hf) = &model.hf {
        let owners = shell_owners(molecule, &shells)?;
        let aos = gaussians::functions(&shells)?;
        let metric_derivatives = model
            .parent
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| invalid("the g-xTB metric has no Cartesian derivatives"))?;
        let projected = model
            .parent
            .electronic_state
            .density
            .as_ref()
            .ok_or_else(|| invalid("the augmented SCF has no projected density"))?;
        let context = FrozenContext::gather_with_weighted(
            calculator,
            molecule,
            &model.parent.scc_options,
            &model.parent,
            projected,
            Matrix::zeros(n0, n0),
        )?;
        let parent_sector = MatrixMotion::constant(selection(n, 0, n0).transpose());
        let masked = [
            model.mask_outside_parent(&ground.densities[0]),
            model.mask_outside_parent(&ground.densities[1]),
        ];
        for (entry, &coordinate) in correction_gradient.iter_mut().zip(&coordinates) {
            let response = shell_responses(&model.parent, &shells, &owners, coordinate)?;
            let physical =
                FockGeometry::build(molecule, &shells, &aos, &response, coordinate, true)?;
            let metric = first_motion(overlap.clone(), physical.overlap.clone());
            let (frame, frozen_density) = frames(model, *frozen, &metric)?;
            let densities = |spin: &[Matrix; 2]| -> Result<_> {
                let mut a = lift(&spin[0], &frame)?;
                let mut b = lift(&spin[1], &frame)?;
                a.add_scaled_assign(&frozen_density, 1.0)?;
                b.add_scaled_assign(&frozen_density, 1.0)?;
                Ok([a, b])
            };
            let gx_metric = first_motion(
                model.parent.overlap.clone(),
                metric_derivatives[coordinate].clone(),
            );
            let map = gx_metric.inverse_sqrt()?.mul(&parent_sector)?;
            if map.value.sub(&model.parent_map)?.max_abs() > 1e-8 {
                return Err(invalid(
                    "the derivative projection differs from the g-xTB parent map",
                ));
            }
            let mut pattern = vec![[0.0; 3]; molecule.len()];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            *entry = gx_difference(
                &context,
                Direction::Cartesian(pattern),
                &map,
                &ground.densities,
                seed,
                model.restricted,
            )? + hartree_fock_derivative(hf, &physical, &densities(&ground.densities)?)?
                - hartree_fock_derivative(hf, &physical, &densities(&masked)?)?;
        }
    }
    let ground_gradient = parent_gradient
        .iter()
        .zip(&correction_gradient)
        .map(|(base, increment)| base + increment)
        .collect();
    Ok(ExtendedGroundGradient {
        coordinates,
        parent_energy_hartree: *parent_energy,
        ground_energy_hartree: ground.energy,
        correction_gradient,
        parent_gradient,
        ground_gradient,
        ground_scf_residual_hartree: ground.residual,
    })
}
