// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! First variation of the augmented TD eigenproblem, with real X and Y
//! coupled through the indefinite RPA metric of Thouless,
//! <https://doi.org/10.1016/0029-5582(61)90364-9>.

use super::{
    ExtendedTdOptions, Storage,
    functional::{Functional, Ground, selection},
    gaussians, invalid,
    nuclear::{
        ExtendedGroundGradient, NuclearReference, first_motion, frames, ground_gradient, prepare,
    },
    response::{Pair, amplitudes, blocks, pairs},
    sum,
};
use crate::matrix::Matrix;
use crate::response::kernel_jet::{FockPGeometry, FrozenKernelJet};
use crate::response::third_derivative::{
    SpinDensities, restricted_g_bilinear, unrestricted_g_bilinear,
};
use crate::virtual_orbitals::{
    derivatives::{
        basis::shell_responses,
        fock::FockGeometry,
        ionic::{shell_owners, validated_coordinates},
        metric::MatrixMotion,
    },
    symmetric_eigen,
};
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule, Result};

/// Augmented electronic ground, gap and excited-surface nuclear gradients.
#[derive(Clone, Debug)]
pub struct ExtendedExcitedGradient {
    pub ground: ExtendedGroundGradient,
    pub root: usize,
    pub excitation_energy_hartree: f64,
    pub total_energy_hartree: f64,
    /// Derivative of the gap in hartree/bohr.
    pub excitation_gradient: Vec<f64>,
    /// Derivative of the total excited-surface energy, in hartree/bohr.
    pub total_gradient: Vec<f64>,
    pub max_response_residual: f64,
}

fn spin_pair(spin: &[Matrix; 2]) -> SpinDensities<'_> {
    SpinDensities {
        alpha: &spin[0],
        beta: &spin[1],
    }
}

pub(super) fn spin_weight(restricted: bool) -> f64 {
    if restricted {
        std::f64::consts::SQRT_2
    } else {
        1.0
    }
}

fn mask(model: &Functional, value: &MatrixMotion) -> MatrixMotion {
    first_motion(
        model.mask_outside_parent(&value.value),
        model.mask_outside_parent(&value.x),
    )
}

pub(super) fn project(a: &MatrixMotion, b: &MatrixMotion) -> Result<MatrixMotion> {
    b.transpose().mul(a)?.mul(b)
}

fn lift(a: &MatrixMotion, b: &MatrixMotion) -> Result<MatrixMotion> {
    b.mul(a)?.mul(&b.transpose())
}

pub(super) struct PhysicalMotion {
    pub frame: MatrixMotion,
    pub frozen_density: MatrixMotion,
    pub h: MatrixMotion,
    pub repulsion: gaussians::PackedRepulsion,
    pub overlap_derivative: Matrix,
}

fn physical_operator(
    model: &Functional,
    movement: Option<&PhysicalMotion>,
    density: &[MatrixMotion; 2],
    include_one_electron: bool,
) -> Result<[MatrixMotion; 2]> {
    let n = model.basis.ncols();
    let (Some(hf), Some(movement)) = (&model.hf, movement) else {
        return Ok([
            MatrixMotion::constant(Matrix::zeros(n, n)),
            MatrixMotion::constant(Matrix::zeros(n, n)),
        ]);
    };
    let run = |density: &[MatrixMotion; 2]| -> Result<_> {
        let mut spin = [
            lift(&density[0], &movement.frame)?,
            lift(&density[1], &movement.frame)?,
        ];
        if include_one_electron {
            for s in &mut spin {
                s.add_scaled_assign(&movement.frozen_density, 1.0)?;
            }
        }
        let base = hf.repulsion.spin_actions(&spin[0].value, &spin[1].value);
        let induced = hf.repulsion.spin_actions(&spin[0].x, &spin[1].x);
        let first = movement
            .repulsion
            .spin_actions(&spin[0].value, &spin[1].value);
        let build = |s: usize| -> Result<_> {
            let mut f = first_motion(base[s].clone(), sum(&first[s], &induced[s])?);
            if include_one_electron {
                f.add_scaled_assign(&movement.h, 1.0)?;
            }
            project(&f, &movement.frame)
        };
        Ok([build(0)?, build(1)?])
    };
    let mut full = run(density)?;
    let parent = run(&[mask(model, &density[0]), mask(model, &density[1])])?;
    for s in 0..2 {
        full[s].add_scaled_assign(&mask(model, &parent[s]), -1.0)?;
    }
    Ok(full)
}

pub(super) struct ParentMotion<'a> {
    pub engine: FrozenKernelJet<'a>,
    pub model: &'a Functional,
    pub map: MatrixMotion,
    pub pattern: Vec<[f64; 3]>,
    zero: Vec<[f64; 3]>,
}

impl ParentMotion<'_> {
    fn lift(&self, density: &[MatrixMotion; 2]) -> Result<[MatrixMotion; 2]> {
        let mut out = [lift(&density[0], &self.map)?, lift(&density[1], &self.map)?];
        for s in &mut out {
            s.value.symmetrize();
            s.x.symmetrize();
        }
        Ok(out)
    }

    fn kernel_jet(&self, spin: [&Matrix; 2]) -> Result<[FockPGeometry; 2]> {
        if self.model.restricted {
            let total = sum(spin[0], spin[1])?;
            let jet = self
                .engine
                .fock_p_directions(&self.pattern, &self.zero, &total)?;
            Ok([jet.clone(), jet])
        } else {
            let (a, b) = self.engine.fock_p_directions_unrestricted(
                &self.pattern,
                &self.zero,
                spin[0],
                spin[1],
            )?;
            Ok([a, b])
        }
    }

    fn frozen_fock(&self, density: &[MatrixMotion; 2]) -> Result<[MatrixMotion; 2]> {
        let spin = self.lift(density)?;
        let jet = self.kernel_jet([&spin[0].x, &spin[1].x])?;
        let build = |s: usize| -> Result<_> {
            let value = jet[s].frozen_fock([0, 0])?.clone();
            let mut derivative = jet[s].frozen_fock([1, 0])?.clone();
            derivative.add_assign(kernel(&jet[s], [0, 0])?)?;
            project(&first_motion(value, derivative), &self.map)
        };
        Ok([build(0)?, build(1)?])
    }

    fn relaxed_kernel(
        &self,
        response_density: &[MatrixMotion; 2],
        ground: &[MatrixMotion; 2],
    ) -> Result<[MatrixMotion; 2]> {
        let response = self.lift(response_density)?;
        let ground = self.lift(ground)?;
        let jet = self.kernel_jet([&response[0].value, &response[1].value])?;
        let extra = self.kernel_jet([&response[0].x, &response[1].x])?;
        let parent = &self.model.parent;
        let g = if self.model.restricted {
            let g = restricted_g_bilinear(
                &parent.electronic_state,
                &parent.scc_potential,
                &parent.scc_options,
                &sum(&response[0].value, &response[1].value)?,
                &sum(&ground[0].x, &ground[1].x)?,
            )?;
            [g.clone(), g]
        } else {
            let base = [ground[0].value.clone(), ground[1].value.clone()];
            let d = [response[0].value.clone(), response[1].value.clone()];
            let p = [ground[0].x.clone(), ground[1].x.clone()];
            let (ga, gb) = unrestricted_g_bilinear(
                &parent.electronic_state,
                &parent.scc_potential,
                &parent.scc_options,
                spin_pair(&base),
                spin_pair(&d),
                spin_pair(&p),
            )?;
            [ga, gb]
        };
        let build = |s: usize| -> Result<_> {
            let value = kernel(&jet[s], [0, 0])?.clone();
            let mut derivative = kernel(&jet[s], [1, 0])?.clone();
            derivative.add_assign(kernel(&extra[s], [0, 0])?)?;
            derivative.add_assign(&g[s])?;
            project(&first_motion(value, derivative), &self.map)
        };
        Ok([build(0)?, build(1)?])
    }
}

pub(super) fn kernel(jet: &FockPGeometry, index: [u8; 2]) -> Result<&Matrix> {
    jet.derivative(index)
        .ok_or_else(|| invalid("missing analytic g-xTB kernel derivative"))
}

fn fock(
    parent: &ParentMotion<'_>,
    physical: Option<&PhysicalMotion>,
    density: &[MatrixMotion; 2],
) -> Result<[MatrixMotion; 2]> {
    let mut value = parent.frozen_fock(density)?;
    let correction = physical_operator(parent.model, physical, density, true)?;
    for s in 0..2 {
        value[s].add_scaled_assign(&correction[s], 1.0)?;
    }
    Ok(value)
}

fn coupled_first(
    model: &Functional,
    ground: &Ground,
    occupations: [usize; 2],
    pairs: &[Pair],
    curvature: &Matrix,
    explicit: &[MatrixMotion; 2],
) -> Result<([MatrixMotion; 2], [MatrixMotion; 2], f64)> {
    let weight = spin_weight(model.restricted);
    let n = model.basis.ncols();
    let rhs = Matrix::from_vec(
        pairs.len(),
        1,
        pairs
            .iter()
            .map(|p| -weight * explicit[p.spin].x[(p.virtual_, p.occupied)])
            .collect(),
    )?;
    let (u, residual) = solve_curvature(curvature, &rhs)?;
    let mut rotations = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
    for (i, p) in pairs.iter().enumerate() {
        let value = u[(i, 0)] / weight;
        rotations[p.spin][(p.virtual_, p.occupied)] = value;
        rotations[p.spin][(p.occupied, p.virtual_)] = -value;
    }
    if model.restricted {
        rotations[1] = rotations[0].clone();
    }
    let orbitals = |s: usize| -> Result<_> {
        let c = &ground.orbitals[s].vectors;
        Ok(first_motion(c.clone(), c.mul(&rotations[s])?))
    };
    let orbitals = [orbitals(0)?, orbitals(1)?];
    let density = |s: usize| -> Result<_> {
        let c = orbitals[s].mul(&MatrixMotion::constant(selection(n, 0, occupations[s])))?;
        let p = c.mul(&c.transpose())?;
        if p.value.sub(&ground.densities[s])?.max_abs() > 1e-7 {
            return Err(invalid(
                "the augmented response density differs from the converged ground state",
            ));
        }
        Ok(first_motion(ground.densities[s].clone(), p.x))
    };
    let density = [density(0)?, density(1)?];
    Ok((orbitals, density, residual))
}

pub(super) fn solve_curvature(curvature: &Matrix, rhs: &Matrix) -> Result<(Matrix, f64)> {
    let eig = symmetric_eigen(curvature)?;
    let floor = 128.0 * f64::EPSILON * eig.values.last().copied().unwrap_or(1.0).abs().max(1.0);
    if eig.values[0] <= floor {
        return Err(invalid(
            "the augmented ground-state orbital Hessian is unstable",
        ));
    }
    let mut scaled = eig.vectors.transpose().mul(rhs)?;
    for (i, &e) in eig.values.iter().enumerate() {
        scaled[(i, 0)] /= e;
    }
    let solution = eig.vectors.mul(&scaled)?;
    let residual = curvature.mul(&solution)?.sub(rhs)?.max_abs() / rhs.max_abs().max(1.0);
    Ok((solution, residual))
}

pub(super) struct GroundLeg<'a> {
    pub parent: ParentMotion<'a>,
    pub physical: Option<PhysicalMotion>,
    pub orbitals: [MatrixMotion; 2],
    pub density: [MatrixMotion; 2],
    pub residual: f64,
}

pub(super) fn unit_pattern(molecule: &Molecule, coordinate: usize) -> Vec<[f64; 3]> {
    let mut pattern = vec![[0.0; 3]; molecule.len()];
    pattern[coordinate / 3][coordinate % 3] = 1.0;
    pattern
}

pub(super) fn ground_leg<'a>(
    calculator: &'a GxtbCalculator,
    molecule: &'a Molecule,
    reference: &'a NuclearReference,
    owners: &[usize],
    aos: &[Vec<gaussians::Term>],
    coordinate: usize,
    pairs: &[Pair],
    curvature: &Matrix,
) -> Result<GroundLeg<'a>> {
    let NuclearReference {
        model,
        ground,
        shells,
        overlap,
        frozen,
        counts,
        ..
    } = reference;
    let gx = model
        .parent
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| invalid("missing projected ground density"))?;
    let ds = model
        .parent
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| invalid("missing analytic parent metric derivatives"))?;
    let sector =
        MatrixMotion::constant(selection(model.basis.ncols(), 0, model.original_count).transpose());
    let map = first_motion(model.parent.overlap.clone(), ds[coordinate].clone())
        .inverse_sqrt()?
        .mul(&sector)?;
    let parent = ParentMotion {
        engine: FrozenKernelJet::new(
            calculator,
            molecule,
            &model.parent.scc_options,
            &model.parent,
            gx,
        ),
        model,
        map,
        pattern: unit_pattern(molecule, coordinate),
        zero: vec![[0.0; 3]; molecule.len()],
    };
    let physical = model
        .hf
        .as_ref()
        .map(|hf| -> Result<_> {
            let response = shell_responses(&model.parent, shells, owners, coordinate)?;
            let integral = FockGeometry::build(molecule, shells, aos, &response, coordinate, true)?;
            let metric = first_motion(overlap.clone(), integral.overlap.clone());
            let (frame, frozen_density) = frames(model, *frozen, &metric)?;
            Ok(PhysicalMotion {
                frame,
                frozen_density,
                h: first_motion(hf.one_electron.clone(), integral.one_electron().clone()),
                repulsion: integral.packed_repulsion()?,
                overlap_derivative: integral.overlap,
            })
        })
        .transpose()?;
    let fixed = fock(
        &parent,
        physical.as_ref(),
        &ground.densities.clone().map(MatrixMotion::constant),
    )?;
    let fixed = [
        project(
            &fixed[0],
            &MatrixMotion::constant(ground.orbitals[0].vectors.clone()),
        )?,
        project(
            &fixed[1],
            &MatrixMotion::constant(ground.orbitals[1].vectors.clone()),
        )?,
    ];
    let (orbitals, density, residual) =
        coupled_first(model, ground, *counts, pairs, curvature, &fixed)?;
    Ok(GroundLeg {
        parent,
        physical,
        orbitals,
        density,
        residual,
    })
}

fn pair_density(
    pair: &Pair,
    orbitals: &[MatrixMotion; 2],
    restricted: bool,
) -> Result<[MatrixMotion; 2]> {
    let n = orbitals[0].value.nrows();
    let frame = &orbitals[pair.spin];
    let col = |i| frame.mul(&MatrixMotion::constant(selection(n, i, 1)));
    let mut density = col(pair.virtual_)?.mul(&col(pair.occupied)?.transpose())?;
    if restricted {
        let weight = spin_weight(restricted).recip();
        density.value = density.value.scaled(weight);
        density.x = density.x.scaled(weight);
        return Ok([density.clone(), density]);
    }
    let zero = MatrixMotion::constant(Matrix::zeros(n, n));
    Ok(if pair.spin == 0 {
        [density, zero]
    } else {
        [zero, density]
    })
}

pub(super) fn block_derivatives(
    parent: &ParentMotion<'_>,
    physical: Option<&PhysicalMotion>,
    orbitals: &[MatrixMotion; 2],
    density: &[MatrixMotion; 2],
    pairs: &[Pair],
) -> Result<(Matrix, Matrix)> {
    let f = fock(parent, physical, density)?;
    let f = [project(&f[0], &orbitals[0])?, project(&f[1], &orbitals[1])?];
    let weight = spin_weight(parent.model.restricted);
    let mut a = Matrix::zeros(pairs.len(), pairs.len());
    let mut b = Matrix::zeros(pairs.len(), pairs.len());
    for (j, input) in pairs.iter().enumerate() {
        let transition = pair_density(input, orbitals, parent.model.restricted)?;
        let mut k = parent.relaxed_kernel(&transition, density)?;
        let h = physical_operator(parent.model, physical, &transition, false)?;
        for s in 0..2 {
            k[s].add_scaled_assign(&h[s], 1.0)?;
        }
        let k = [project(&k[0], &orbitals[0])?, project(&k[1], &orbitals[1])?];
        for (i, output) in pairs.iter().enumerate() {
            let s = output.spin;
            a[(i, j)] = weight * k[s].x[(output.virtual_, output.occupied)];
            b[(i, j)] = weight * k[s].x[(output.occupied, output.virtual_)];
            if s == input.spin {
                if output.occupied == input.occupied {
                    a[(i, j)] += f[s].x[(output.virtual_, input.virtual_)];
                }
                if output.virtual_ == input.virtual_ {
                    a[(i, j)] -= f[s].x[(input.occupied, output.occupied)];
                }
            }
        }
    }
    for block in [&mut a, &mut b] {
        let error = block.sub(&block.transpose())?.max_abs();
        if error > 1e-8 * block.max_abs().max(1.0) {
            return Err(invalid(format!(
                "augmented response derivative lost symmetry by {error:.3e}"
            )));
        }
        block.symmetrize();
    }
    Ok((a, b))
}

pub(super) fn from_column(value: &Matrix, col: usize) -> Result<Matrix> {
    Matrix::from_vec(
        value.nrows(),
        1,
        (0..value.nrows()).map(|i| value[(i, col)]).collect(),
    )
}

/// Analytic TDA or full-RPA gradient. The augmented ground state and the
/// electronic density entering the kernel relax in every coordinate.
pub fn extended_excited_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &ExtendedTdOptions,
    root: usize,
    coordinates: Option<&[usize]>,
) -> Result<ExtendedExcitedGradient> {
    let requested = validated_coordinates(molecule, coordinates)?;
    let mut reference = prepare(calculator, molecule, scf, options, Storage::ExcitedGradient)?;
    let g = ground_gradient(calculator, molecule, &reference, requested.clone())?;
    let channels = if reference.model.restricted {
        &reference.counts[..1]
    } else {
        &reference.counts[..]
    };
    let pairs = pairs(&reference.model, channels)?;
    let (a, b) = blocks(&mut reference.model, &reference.ground, &pairs)?;
    let curvature = sum(&a, &b)?;
    let (values, x, y) = amplitudes(&a, &b, options.method)?;
    let &omega = values
        .get(root)
        .ok_or_else(|| invalid("augmented root index out of range"))?;
    if values
        .iter()
        .enumerate()
        .any(|(i, &w)| i != root && (w - omega).abs() < 1e-8)
    {
        return Err(invalid(
            "an augmented excited-state gradient requires an isolated nondegenerate root",
        ));
    }
    let x = from_column(&x, root)?;
    let y = from_column(&y, root)?;
    let owners = shell_owners(molecule, &reference.shells)?;
    let aos = gaussians::functions(&reference.shells)?;
    let mut max_response_residual = 0.0_f64;
    let mut excitation_gradient = Vec::with_capacity(requested.len());
    for &coordinate in &requested {
        let leg = ground_leg(
            calculator, molecule, &reference, &owners, &aos, coordinate, &pairs, &curvature,
        )?;
        max_response_residual = max_response_residual.max(leg.residual);
        let (da, db) = block_derivatives(
            &leg.parent,
            leg.physical.as_ref(),
            &leg.orbitals,
            &leg.density,
            &pairs,
        )?;
        excitation_gradient.push(
            x.transpose().mul(&da.mul(&x)?)?[(0, 0)]
                + y.transpose().mul(&da.mul(&y)?)?[(0, 0)]
                + 2.0 * x.transpose().mul(&db.mul(&y)?)?[(0, 0)],
        );
    }
    let total_gradient = g
        .ground_gradient
        .iter()
        .zip(&excitation_gradient)
        .map(|(e, w)| e + w)
        .collect();
    Ok(ExtendedExcitedGradient {
        total_energy_hartree: g.ground_energy_hartree + omega,
        ground: g,
        root,
        excitation_energy_hartree: omega,
        excitation_gradient,
        total_gradient,
        max_response_residual,
    })
}
