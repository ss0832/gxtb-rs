// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Stationary mixed derivative of the augmented ground energy. The second
//! occupied–virtual response cancels by stationarity. Idempotency fixes the
//! occupied–occupied and virtual–virtual second-order blocks.
//! See Pulay, <https://doi.org/10.1080/00268976900100941>, and the analytic
//! Hartree–Fock/DFT Hessian implementation at
//! <https://doi.org/10.1080/00268976.2015.1025114>.

use super::{
    ExtendedTdOptions, Storage,
    functional::{Functional, selection},
    gaussians, invalid,
    nuclear::{NuclearReference, frames, prepare},
    nuclear_excited::{GroundLeg, ground_leg},
    response::{blocks, pairs},
    sum,
};
use crate::{
    GeneratedScfOptions, GxtbCalculator, Molecule, Result,
    hessian::{analytic_hessian_report_with_solver, overlap::RawOverlapHessianContext},
    jet::{
        Jet,
        builder::{Direction, JetDirections},
    },
    matrix::Matrix,
    response::{
        ResponseSolverConfig, geometry_density::GeometryResponseColumn, perturbation::Provenance,
        strain_frozen::FrozenContext,
    },
    virtual_orbitals::derivatives::{
        basis::{shell_mixed_coefficients, shell_responses},
        fock::FockGeometry,
        ionic::{density_columns, shell_owners, validated_coordinates},
        metric::MatrixMotion,
    },
};
use rayon::prelude::*;

/// Cartesian Hessians of the stationary parent and augmented ground energies,
/// in hartree/bohr².
#[derive(Clone, Debug)]
pub struct ExtendedGroundHessian {
    atom_count: usize,
    pub coordinates: Vec<usize>,
    pub parent_energy_hartree: f64,
    pub ground_energy_hartree: f64,
    pub parent_hessian: Matrix,
    pub correction_hessian: Matrix,
    pub ground_hessian: Matrix,
    /// Maximum pre-symmetrization defect in hartree/bohr².
    pub antisymmetry: f64,
    /// Maximum relative residual of the coupled electronic response.
    pub max_response_residual: f64,
}

impl ExtendedGroundHessian {
    /// Maximum absolute translational sum in hartree/bohr² for a full matrix.
    pub fn ground_acoustic_sum_residual(&self) -> Option<f64> {
        self.acoustic_sum_residual(&self.ground_hessian)
    }

    pub(super) fn acoustic_sum_residual(&self, hessian: &Matrix) -> Option<f64> {
        let n = self.atom_count;
        if self.coordinates.len() != 3 * n
            || self.coordinates.iter().enumerate().any(|(i, &a)| i != a)
        {
            return None;
        }
        let mut max_error = 0.0_f64;
        for i in 0..hessian.nrows() {
            for axis in 0..3 {
                let sum: f64 = (0..n).map(|a| hessian[(i, 3 * a + axis)]).sum();
                max_error = max_error.max(sum.abs());
            }
        }
        Some(max_error)
    }
}
/// The trace with the mixed product rule, without forming a matrix product.
fn trace_mixed(a: &MatrixMotion, b: &MatrixMotion) -> Result<f64> {
    Ok(a.xy.trace_product(&b.value)?
        + a.x.trace_product(&b.y)?
        + a.y.trace_product(&b.x)?
        + a.value.trace_product(&b.xy)?)
}

pub(super) fn lift(a: &MatrixMotion, frame: &MatrixMotion) -> Result<MatrixMotion> {
    frame.mul(a)?.mul(&frame.transpose())
}

pub(super) fn masked(model: &Functional, d: &MatrixMotion) -> MatrixMotion {
    MatrixMotion {
        value: model.mask_outside_parent(&d.value),
        x: model.mask_outside_parent(&d.x),
        y: model.mask_outside_parent(&d.y),
        xy: model.mask_outside_parent(&d.xy),
    }
}

pub(super) fn known_density(p: &Matrix, x: &Matrix, y: &Matrix) -> Result<MatrixMotion> {
    let q = sum(&x.mul(y)?, &y.mul(x)?)?;
    let virtuals = Matrix::identity(p.nrows()).sub(p)?;
    let xy = virtuals.mul(&q.mul(&virtuals)?)?.sub(&p.mul(&q.mul(p)?)?)?;
    Ok(MatrixMotion {
        value: p.clone(),
        x: x.clone(),
        y: y.clone(),
        xy,
    })
}

pub(super) struct MixedPhysical<'a> {
    pub frame: MatrixMotion,
    pub frozen_density: MatrixMotion,
    pub h: MatrixMotion,
    value: &'a gaussians::PackedRepulsion,
    first: [&'a gaussians::PackedRepulsion; 2],
    mixed: gaussians::PackedRepulsion,
}

impl MixedPhysical<'_> {
    pub fn spin_action(&self, density: &[MatrixMotion; 2]) -> Result<[MatrixMotion; 2]> {
        let k0 = |a, b| self.value.spin_actions(a, b);
        let value = k0(&density[0].value, &density[1].value);
        let fx = self.first[0].spin_actions(&density[0].value, &density[1].value);
        let fy = self.first[1].spin_actions(&density[0].value, &density[1].value);
        let px = k0(&density[0].x, &density[1].x);
        let py = k0(&density[0].y, &density[1].y);
        let mut xy = self
            .mixed
            .spin_actions(&density[0].value, &density[1].value);
        for term in [
            self.first[0].spin_actions(&density[0].y, &density[1].y),
            self.first[1].spin_actions(&density[0].x, &density[1].x),
            k0(&density[0].xy, &density[1].xy),
        ] {
            for (sum, part) in xy.iter_mut().zip(term) {
                sum.add_assign(&part)?;
            }
        }
        let build = |s: usize| -> Result<_> {
            Ok(MatrixMotion {
                value: value[s].clone(),
                x: sum(&fx[s], &px[s])?,
                y: sum(&fy[s], &py[s])?,
                xy: xy[s].clone(),
            })
        };
        Ok([build(0)?, build(1)?])
    }

    fn energy(&self, active: &[MatrixMotion; 2]) -> Result<f64> {
        let mut spin = [
            lift(&active[0], &self.frame)?,
            lift(&active[1], &self.frame)?,
        ];
        for p in &mut spin {
            p.add_scaled_assign(&self.frozen_density, 1.0)?;
        }
        let k = self.spin_action(&spin)?;
        let mut result = 0.0;
        for s in 0..2 {
            result += trace_mixed(&spin[s], &self.h)? + 0.5 * trace_mixed(&spin[s], &k[s])?;
        }
        Ok(result)
    }
}

pub(super) fn mixed_physical<'a>(
    molecule: &Molecule,
    reference: &'a NuclearReference,
    drivers: &RawOverlapHessianContext,
    owners: &[usize],
    aos: &[Vec<gaussians::Term>],
    [a, b]: [usize; 2],
    [x, y]: [&'a GroundLeg<'a>; 2],
) -> Result<MixedPhysical<'a>> {
    let hf = reference
        .model
        .hf
        .as_ref()
        .ok_or_else(|| invalid("missing augmented HF integrals"))?;
    let (Some(x), Some(y)) = (&x.physical, &y.physical) else {
        return Err(invalid("missing first physical Gaussian gradients"));
    };
    let state = &reference.model.parent;
    let shells = &reference.shells;
    let bra = shell_responses(state, shells, owners, a)?;
    let ket = shell_responses(state, shells, owners, b)?;
    let xy = shell_mixed_coefficients(state, shells, drivers, a, b)?;
    let physical = FockGeometry::build_mixed(molecule, shells, aos, &bra, &ket, &xy, [a, b], true)?;
    let metric = MatrixMotion {
        value: reference.overlap.clone(),
        x: x.overlap_derivative.clone(),
        y: y.overlap_derivative.clone(),
        xy: physical.overlap.clone(),
    };
    let (frame, frozen_density) = frames(&reference.model, reference.frozen, &metric)?;
    Ok(MixedPhysical {
        frame,
        frozen_density,
        h: MatrixMotion {
            value: hf.one_electron.clone(),
            x: x.h.x.clone(),
            y: y.h.x.clone(),
            xy: physical.one_electron().clone(),
        },
        value: &hf.repulsion,
        first: [&x.repulsion, &y.repulsion],
        mixed: physical.packed_repulsion()?,
    })
}

type Second = Jet<2, 2, 6>;

fn second_density(p: &MatrixMotion) -> Vec<Vec<Second>> {
    let coefficient = |i, j| {
        let mut slots = [0.0; 6];
        for (powers, value) in [
            ([0, 0], p.value[(i, j)]),
            ([1, 0], p.x[(i, j)]),
            ([0, 1], p.y[(i, j)]),
            ([1, 1], p.xy[(i, j)]),
        ] {
            slots[Second::index_of(&powers).expect("mixed density jet index")] = value;
        }
        Second::from_taylor(slots)
    };
    (0..p.value.nrows())
        .map(|i| (0..p.value.ncols()).map(|j| coefficient(i, j)).collect())
        .collect()
}

fn gx_mixed_difference(
    context: &FrozenContext<'_>,
    [x, y]: [&GroundLeg<'_>; 2],
    map: &MatrixMotion,
    ground: &[MatrixMotion; 2],
    seed: &[MatrixMotion; 2],
    restricted: bool,
) -> Result<f64> {
    let directions = JetDirections::new(
        vec![
            Direction::Cartesian(x.parent.pattern.clone()),
            Direction::Cartesian(y.parent.pattern.clone()),
        ],
        2,
    )?;
    let geometry = context.seed().seed_route_a::<2, 2, 6>(&directions)?;
    let energy = |spin: &[MatrixMotion; 2]| {
        let pa = lift(&spin[0], map)?;
        let pb = lift(&spin[1], map)?;
        if restricted {
            let mut p = pa;
            p.add_scaled_assign(&pb, 1.0)?;
            context.on_seed_with_density(&geometry, &second_density(&p))
        } else {
            context.on_seed_with_spin_densities(
                &geometry,
                &second_density(&pa),
                &second_density(&pb),
            )
        }
    };
    let mixed = energy(ground)?.total - energy(seed)?.total;
    Ok(mixed.taylor_coefficients()[Second::index_of(&[1, 1]).expect("mixed energy jet index")])
}

fn ordinary_spin_column(column: &GeometryResponseColumn, spin: usize) -> Matrix {
    match &column.spin {
        Some(pair) if spin == 0 => pair.alpha.clone(),
        Some(pair) => pair.beta.clone(),
        None => column.density.scaled(0.5),
    }
}

fn ordinary_motion(
    reference: &NuclearReference,
    ordinary_density: &[Matrix; 2],
    first: [&GeometryResponseColumn; 2],
    gx_metric: &MatrixMotion,
    inverse_root: &MatrixMotion,
) -> Result<[MatrixMotion; 2]> {
    let root = gx_metric.mul(inverse_root)?;
    let columns = MatrixMotion::constant(selection(
        reference.model.basis.ncols(),
        0,
        reference.model.original_count,
    ));
    let solve = |spin: usize| -> Result<_> {
        let ao = MatrixMotion {
            value: ordinary_density[spin].clone(),
            x: ordinary_spin_column(first[0], spin),
            y: ordinary_spin_column(first[1], spin),
            xy: Matrix::zeros(root.value.nrows(), root.value.nrows()),
        };
        let orthogonal = lift(&ao, &root)?;
        let lifted = lift(&orthogonal, &columns)?;
        let value = &reference.seed[spin];
        if value.sub(&lifted.value)?.max_abs() > 1e-9 {
            return Err(invalid(
                "the analytic parent density differs from the stationary reference",
            ));
        }
        known_density(value, &lifted.x, &lifted.y)
    };
    Ok([solve(0)?, solve(1)?])
}

pub(super) fn gx_metric(
    reference: &NuclearReference,
    coords: [usize; 2],
    [x, y]: [&GroundLeg<'_>; 2],
) -> Result<MatrixMotion> {
    let original = &reference.model.parent;
    let ds = original
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| invalid("missing analytic g-xTB metric derivatives"))?;
    let zero = Matrix::zeros(original.ao_count, original.ao_count);
    let jet = if reference.model.restricted {
        x.parent
            .engine
            .fock_p_directions(&x.parent.pattern, &y.parent.pattern, &zero)?
    } else {
        x.parent
            .engine
            .fock_p_directions_unrestricted(&x.parent.pattern, &y.parent.pattern, &zero, &zero)?
            .0
    };
    Ok(MatrixMotion {
        value: original.overlap.clone(),
        x: ds[coords[0]].clone(),
        y: ds[coords[1]].clone(),
        xy: jet
            .overlap_ab
            .ok_or_else(|| invalid("missing analytic mixed g-xTB metric derivative"))?,
    })
}

fn select(full: &Matrix, coordinates: &[usize]) -> Matrix {
    let n = coordinates.len();
    let mut target = Matrix::zeros(n, n);
    for (i, &a) in coordinates.iter().enumerate() {
        for (j, &b) in coordinates.iter().enumerate() {
            target[(i, j)] = full[(a, b)];
        }
    }
    target
}

/// Exact stationary nuclear Hessian of the augmented ground energy.
pub fn extended_ground_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &ExtendedTdOptions,
    coordinates: Option<&[usize]>,
    solver: &ResponseSolverConfig,
) -> Result<ExtendedGroundHessian> {
    let coordinates = validated_coordinates(molecule, coordinates)?;
    let mut reference = prepare(calculator, molecule, scf, options, Storage::Hessian)?;
    let parent = analytic_hessian_report_with_solver(
        calculator,
        molecule,
        &reference.model.parent.scc_options,
        solver,
    )?;
    if !parent.converged || parent.provenance != Provenance::Analytic {
        return Err(invalid(
            "the augmented Hessian requires a converged analytic parent Hessian",
        ));
    }
    let parent_hessian = select(&parent.cartesian, &coordinates);
    let n = coordinates.len();
    let mut correction_hessian = Matrix::zeros(n, n);
    let mut max_response_residual = parent.max_cg_residual;
    if reference.model.hf.is_some() {
        let mut ordinary = reference
            .ordinary
            .take()
            .expect("original reference requested");
        let ordinary_half = ordinary.scf.density.scaled(0.5);
        let ordinary_density = ordinary.unrestricted_scf.as_ref().map_or_else(
            || [ordinary_half.clone(), ordinary_half.clone()],
            |u| [u.alpha_density.clone(), u.beta_density.clone()],
        );
        let (ordinary_columns, residual) =
            density_columns(calculator, molecule, &mut ordinary, &coordinates, solver)?;
        max_response_residual = max_response_residual.max(residual);
        let model = &reference.model;
        let channels = if model.restricted {
            &reference.counts[..1]
        } else {
            &reference.counts[..]
        };
        let pairs = pairs(model, channels)?;
        let (a, b) = blocks(&mut reference.model, &reference.ground, &pairs)?;
        let curvature = sum(&a, &b)?;
        let owners = shell_owners(molecule, &reference.shells)?;
        let aos = gaussians::functions(&reference.shells)?;
        let mut legs = Vec::with_capacity(n);
        for &coordinate in &coordinates {
            let first = ground_leg(
                calculator, molecule, &reference, &owners, &aos, coordinate, &pairs, &curvature,
            )?;
            max_response_residual = max_response_residual.max(first.residual);
            legs.push(first);
        }
        let model = &reference.model;
        let state = &model.parent;
        let drivers = RawOverlapHessianContext::build(
            calculator.parameters(),
            molecule,
            &state.scc_options,
            0.0,
        )?;
        let gx = state
            .electronic_state
            .density
            .as_ref()
            .ok_or_else(|| invalid("missing projected augmented density"))?;
        let n0 = model.original_count;
        let context = FrozenContext::gather_with_weighted(
            calculator,
            molecule,
            &state.scc_options,
            state,
            gx,
            Matrix::zeros(n0, n0),
        )?;
        let selector = MatrixMotion::constant(selection(model.basis.ncols(), 0, n0).transpose());
        let correction = |i: usize, j: usize, a, b| -> Result<f64> {
            let pair = [&legs[i], &legs[j]];
            let physical =
                mixed_physical(molecule, &reference, &drivers, &owners, &aos, [a, b], pair)?;
            let metric = gx_metric(&reference, [a, b], pair)?;
            let root = metric.inverse_sqrt()?;
            let map = root.mul(&selector)?;
            let seed = ordinary_motion(
                &reference,
                &ordinary_density,
                [&ordinary_columns[i], &ordinary_columns[j]],
                &metric,
                &root,
            )?;
            let density = |spin: usize| {
                known_density(
                    &reference.ground.densities[spin],
                    &pair[0].density[spin].x,
                    &pair[1].density[spin].x,
                )
            };
            let density = [density(0)?, density(1)?];
            let projected = [masked(model, &density[0]), masked(model, &density[1])];
            Ok(
                gx_mixed_difference(&context, pair, &map, &density, &seed, model.restricted)?
                    + physical.energy(&density)?
                    - physical.energy(&projected)?,
            )
        };
        let rows = coordinates
            .par_iter()
            .enumerate()
            .map(|(i, &a)| {
                coordinates
                    .iter()
                    .enumerate()
                    .map(|(j, &b)| correction(i, j, a, b))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        for (i, row) in rows.into_iter().enumerate() {
            for (j, value) in row.into_iter().enumerate() {
                correction_hessian[(i, j)] = value;
            }
        }
    }
    let antisymmetry = parent.antisymmetry.max(
        correction_hessian
            .sub(&correction_hessian.transpose())?
            .max_abs(),
    );
    correction_hessian.symmetrize();
    let ground_hessian = sum(&parent_hessian, &correction_hessian)?;
    Ok(ExtendedGroundHessian {
        atom_count: molecule.len(),
        coordinates,
        parent_energy_hartree: reference.parent_energy,
        ground_energy_hartree: reference.ground.energy,
        parent_hessian,
        correction_hessian,
        ground_hessian,
        antisymmetry,
        max_response_residual,
    })
}
