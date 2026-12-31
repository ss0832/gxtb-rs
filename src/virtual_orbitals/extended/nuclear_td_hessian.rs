// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Mixed nuclear derivative of an isolated TDA or RPA root. The RPA
//! amplitude term includes both signs of the response metric. See
//! Thouless, <https://doi.org/10.1016/0029-5582(61)90364-9>, and
//! Furche and Ahlrichs, <https://doi.org/10.1063/1.1508368>.

use super::{
    ExtendedTdOptions, Storage,
    functional::{Functional, selection},
    gaussians, invalid,
    nuclear::{NuclearReference, join_columns, prepare},
    nuclear_excited::{
        GroundLeg, block_derivatives, from_column, ground_leg, kernel, project, solve_curvature,
        spin_weight,
    },
    nuclear_hessian::{
        ExtendedGroundHessian, MixedPhysical, extended_ground_hessian, gx_metric, known_density,
        lift, masked, mixed_physical,
    },
    response::{Pair, amplitudes, blocks, pairs},
    sum,
};
use crate::{
    GeneratedScfOptions, GxtbCalculator, Molecule, Result,
    hessian::overlap::RawOverlapHessianContext,
    jet::{
        Jet,
        builder::{Direction, JetDirections},
    },
    matrix::Matrix,
    response::{
        ResponseSolverConfig, TdMethod,
        kernel_jet::FockPGeometry,
        strain_frozen::FrozenContext,
        third_derivative::{SpinDensities, restricted_g_bilinear, unrestricted_g_bilinear},
    },
    virtual_orbitals::derivatives::{
        ionic::{shell_owners, validated_coordinates},
        metric::{MatrixMotion, normalize_frame},
    },
};
use rayon::prelude::*;

/// Excited-surface and gap Cartesian Hessians in hartree/bohr².
#[derive(Clone, Debug)]
pub struct ExtendedExcitedHessian {
    pub ground: ExtendedGroundHessian,
    pub root: usize,
    pub excitation_energy_hartree: f64,
    pub total_energy_hartree: f64,
    pub excitation_hessian: Matrix,
    pub total_hessian: Matrix,
    pub antisymmetry: f64,
    pub max_response_residual: f64,
}

impl ExtendedExcitedHessian {
    /// Maximum gap-Hessian translational sum, when the complete Cartesian
    /// matrix was requested in standard order.
    pub fn excitation_acoustic_sum_residual(&self) -> Option<f64> {
        self.ground.acoustic_sum_residual(&self.excitation_hessian)
    }

    /// Maximum excited-surface translational sum for a full matrix.
    pub fn total_acoustic_sum_residual(&self) -> Option<f64> {
        self.ground.acoustic_sum_residual(&self.total_hessian)
    }
}

fn join(a: &MatrixMotion, b: &MatrixMotion) -> MatrixMotion {
    MatrixMotion {
        value: join_columns(&a.value, &b.value),
        x: join_columns(&a.x, &b.x),
        y: join_columns(&a.y, &b.y),
        xy: join_columns(&a.xy, &b.xy),
    }
}

fn gx_spin_density(d: &[MatrixMotion; 2], map: &MatrixMotion) -> Result<[MatrixMotion; 2]> {
    let mut p = [lift(&d[0], map)?, lift(&d[1], map)?];
    for spin in &mut p {
        for field in [&mut spin.value, &mut spin.x, &mut spin.y, &mut spin.xy] {
            field.symmetrize();
        }
    }
    Ok(p)
}

struct MixedGround<'a> {
    reference: &'a NuclearReference,
    first: [&'a GroundLeg<'a>; 2],
    map: MatrixMotion,
    physical: Option<MixedPhysical<'a>>,
}

impl MixedGround<'_> {
    fn gx_fock(&self, density: &[MatrixMotion; 2]) -> Result<[MatrixMotion; 2]> {
        let model = &self.reference.model;
        let parent = &model.parent;
        let [x, y] = self.first;
        let density = gx_spin_density(density, &self.map)?;
        let fock_jet = |a: &Matrix, b: &Matrix| -> Result<[FockPGeometry; 2]> {
            let pa = &x.parent.pattern;
            let pb = &y.parent.pattern;
            if model.restricted {
                let total = sum(a, b)?;
                let jet = x.parent.engine.fock_p_directions(pa, pb, &total)?;
                Ok([jet.clone(), jet])
            } else {
                let (a, b) = x
                    .parent
                    .engine
                    .fock_p_directions_unrestricted(pa, pb, a, b)?;
                Ok([a, b])
            }
        };
        let kx = fock_jet(&density[0].x, &density[1].x)?;
        let ky = fock_jet(&density[0].y, &density[1].y)?;
        let kab = fock_jet(&density[0].xy, &density[1].xy)?;
        let g = if model.restricted {
            let v = restricted_g_bilinear(
                &parent.electronic_state,
                &parent.scc_potential,
                &parent.scc_options,
                &sum(&density[0].x, &density[1].x)?,
                &sum(&density[0].y, &density[1].y)?,
            )?;
            [v.clone(), v]
        } else {
            let (a, b) = unrestricted_g_bilinear(
                &parent.electronic_state,
                &parent.scc_potential,
                &parent.scc_options,
                SpinDensities {
                    alpha: &density[0].value,
                    beta: &density[1].value,
                },
                SpinDensities {
                    alpha: &density[0].x,
                    beta: &density[1].x,
                },
                SpinDensities {
                    alpha: &density[0].y,
                    beta: &density[1].y,
                },
            )?;
            [a, b]
        };
        let build = |s: usize| -> Result<_> {
            let mut xy = kx[s].frozen_fock([1, 1])?.clone();
            for leg in [
                kernel(&kx[s], [0, 1])?,
                kernel(&ky[s], [1, 0])?,
                kernel(&kab[s], [0, 0])?,
                &g[s],
            ] {
                xy.add_assign(leg)?;
            }
            project(
                &MatrixMotion {
                    value: kx[s].frozen_fock([0, 0])?.clone(),
                    x: sum(kx[s].frozen_fock([1, 0])?, kernel(&kx[s], [0, 0])?)?,
                    y: sum(kx[s].frozen_fock([0, 1])?, kernel(&ky[s], [0, 0])?)?,
                    xy,
                },
                &self.map,
            )
        };
        Ok([build(0)?, build(1)?])
    }

    fn fock(&self, density: &[MatrixMotion; 2]) -> Result<[MatrixMotion; 2]> {
        let mut total = self.gx_fock(density)?;
        if let Some(physical) = &self.physical {
            let hf = hf_operator(&self.reference.model, physical, density, true)?;
            for s in 0..2 {
                total[s].add_scaled_assign(&hf[s], 1.0)?;
            }
        }
        Ok(total)
    }

    fn solve(
        &self,
        pairs: &[Pair],
        curvature: &Matrix,
    ) -> Result<([MatrixMotion; 2], [MatrixMotion; 2], f64)> {
        let model = &self.reference.model;
        let ground = &self.reference.ground;
        let known = |s: usize| {
            known_density(
                &ground.densities[s],
                &self.first[0].density[s].x,
                &self.first[1].density[s].x,
            )
        };
        let mut density = [known(0)?, known(1)?];
        let known_fock = self.fock(&density)?;
        let stationarity = |s: usize| -> Result<Matrix> {
            let c = &ground.orbitals[s].vectors;
            let fp = known_fock[s].mul(&density[s])?.xy;
            let pf = density[s].mul(&known_fock[s])?.xy;
            c.transpose().mul(&fp.sub(&pf)?.mul(c)?)
        };
        let known_residual = [stationarity(0)?, stationarity(1)?];
        let weight = spin_weight(model.restricted);
        let rhs = Matrix::from_vec(
            pairs.len(),
            1,
            pairs
                .iter()
                .map(|p| -weight * known_residual[p.spin][(p.virtual_, p.occupied)])
                .collect(),
        )?;
        let (response, residual) = solve_curvature(curvature, &rhs)?;
        let n = model.basis.ncols();
        let mut mixed = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
        for (k, p) in pairs.iter().enumerate() {
            let u = response[(k, 0)] / weight;
            mixed[p.spin][(p.virtual_, p.occupied)] = u;
            mixed[p.spin][(p.occupied, p.virtual_)] = u;
        }
        if model.restricted {
            mixed[1] = mixed[0].clone();
        }
        let mut orbitals = Vec::with_capacity(2);
        for s in 0..2 {
            let c = &ground.orbitals[s].vectors;
            density[s]
                .xy
                .add_assign(&c.mul(&mixed[s].mul(&c.transpose())?)?)?;
            let metric = MatrixMotion::constant(Matrix::identity(n));
            let nocc = self.reference.counts[s];
            let reference_occupied = MatrixMotion::constant(c.mul(&selection(n, 0, nocc))?);
            let reference_virtuals =
                MatrixMotion::constant(c.mul(&selection(n, nocc, n - nocc))?);
            let occ = normalize_frame(&density[s].mul(&reference_occupied)?, &metric)?;
            let mut virt = reference_virtuals.clone();
            virt.add_scaled_assign(&density[s].mul(&reference_virtuals)?, -1.0)?;
            let virt = normalize_frame(&virt, &metric)?;
            let frame = join(&occ, &virt);
            if frame.x.sub(&self.first[0].orbitals[s].x)?.max_abs() > 1e-7
                || frame.y.sub(&self.first[1].orbitals[s].x)?.max_abs() > 1e-7
            {
                return Err(invalid(
                    "mixed orbital transport differs from the first response frame",
                ));
            }
            orbitals.push(frame);
        }
        Ok(([orbitals.remove(0), orbitals.remove(0)], density, residual))
    }
}

fn hf_operator(
    model: &Functional,
    physical: &MixedPhysical<'_>,
    density: &[MatrixMotion; 2],
    with_core: bool,
) -> Result<[MatrixMotion; 2]> {
    let run = |d: &[MatrixMotion; 2]| -> Result<_> {
        let mut raw = [lift(&d[0], &physical.frame)?, lift(&d[1], &physical.frame)?];
        if with_core {
            for spin in &mut raw {
                spin.add_scaled_assign(&physical.frozen_density, 1.0)?;
            }
        }
        let mut out = physical.spin_action(&raw)?;
        for spin in &mut out {
            if with_core {
                spin.add_scaled_assign(&physical.h, 1.0)?;
            }
            *spin = project(spin, &physical.frame)?;
        }
        Ok(out)
    };
    let mut full = run(density)?;
    let reduced = run(&[masked(model, &density[0]), masked(model, &density[1])])?;
    for (f, p) in full.iter_mut().zip(reduced) {
        f.add_scaled_assign(&masked(model, &p), -1.0)?;
    }
    Ok(full)
}

type Fourth = Jet<3, 4, 35>;

fn perturbed_density(p: &MatrixMotion, d: &MatrixMotion) -> Vec<Vec<Fourth>> {
    let coefficient = |i, j| {
        let mut c = [0.0; 35];
        for ([x, y], base, varied) in [
            ([0, 0], &p.value, &d.value),
            ([1, 0], &p.x, &d.x),
            ([0, 1], &p.y, &d.y),
            ([1, 1], &p.xy, &d.xy),
        ] {
            c[Fourth::index_of(&[x, y, 0]).expect("density coefficient")] = base[(i, j)];
            c[Fourth::index_of(&[x, y, 1]).expect("transition coefficient")] = varied[(i, j)];
        }
        Fourth::from_taylor(c)
    };
    (0..p.value.nrows())
        .map(|i| (0..p.value.ncols()).map(|j| coefficient(i, j)).collect())
        .collect()
}

fn gx_coupling(
    context: &FrozenContext<'_>,
    mixed: &MixedGround<'_>,
    restricted: bool,
    density: &[MatrixMotion; 2],
    d: &[MatrixMotion; 2],
) -> Result<f64> {
    let [x, y] = mixed.first;
    let zero = vec![[0.0; 3]; x.parent.pattern.len()];
    let directions = JetDirections::new(
        vec![
            Direction::Cartesian(x.parent.pattern.clone()),
            Direction::Cartesian(y.parent.pattern.clone()),
            Direction::Cartesian(zero),
        ],
        4,
    )?;
    let geometry = context.seed().seed_route_a::<3, 4, 35>(&directions)?;
    let [pa, pb] = gx_spin_density(density, &mixed.map)?;
    let [da, db] = gx_spin_density(d, &mixed.map)?;
    let energy = if restricted {
        let mut p = pa;
        p.add_scaled_assign(&pb, 1.0)?;
        let mut d = da;
        d.add_scaled_assign(&db, 1.0)?;
        context.on_seed_with_density(&geometry, &perturbed_density(&p, &d))?
    } else {
        context.on_seed_with_spin_densities(
            &geometry,
            &perturbed_density(&pa, &da),
            &perturbed_density(&pb, &db),
        )?
    };
    Ok(2.0
        * energy.total.taylor_coefficients()
            [Fourth::index_of(&[1, 1, 2]).expect("mixed TD kernel index")])
}

fn trace_xy(a: &MatrixMotion, b: &MatrixMotion) -> Result<f64> {
    Ok(a.value.trace_product(&b.xy)?
        + a.x.trace_product(&b.y)?
        + a.y.trace_product(&b.x)?
        + a.xy.trace_product(&b.value)?)
}

fn hf_coupling(
    mixed: &MixedGround<'_>,
    x: &[MatrixMotion; 2],
    y: &[MatrixMotion; 2],
) -> Result<f64> {
    let Some(physical) = &mixed.physical else {
        return Ok(0.0);
    };
    let fx = hf_operator(&mixed.reference.model, physical, x, false)?;
    let fy = hf_operator(&mixed.reference.model, physical, y, false)?;
    let mut energy = 0.0;
    for s in 0..2 {
        energy += trace_xy(&x[s], &fx[s])?;
        energy += trace_xy(&y[s], &fy[s])?;
        energy += 2.0 * trace_xy(&x[s].transpose(), &fy[s])?;
    }
    Ok(energy)
}

struct Amplitudes {
    x: Matrix,
    y: Matrix,
    omega: f64,
    occupations: [Matrix; 2],
    transition: [[Matrix; 2]; 2],
}

impl Amplitudes {
    fn new(
        x: Matrix,
        y: Matrix,
        omega: f64,
        pairs: &[Pair],
        n: usize,
        restricted: bool,
    ) -> Result<Self> {
        let mut transition: [[Matrix; 2]; 2] =
            std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
        for (i, p) in pairs.iter().enumerate() {
            transition[0][p.spin][(p.virtual_, p.occupied)] = x[(i, 0)] / spin_weight(restricted);
            transition[1][p.spin][(p.virtual_, p.occupied)] = y[(i, 0)] / spin_weight(restricted);
        }
        if restricted {
            for d in &mut transition {
                d[1] = d[0].clone();
            }
        }
        let population = |s: usize| -> Result<Matrix> {
            let mut out = Matrix::zeros(n, n);
            for d in &transition {
                out.add_assign(&d[s].mul(&d[s].transpose())?)?;
                out.add_scaled_assign(&d[s].transpose().mul(&d[s])?, -1.0)?;
            }
            Ok(out)
        };
        Ok(Self {
            x,
            y,
            omega,
            occupations: [population(0)?, population(1)?],
            transition,
        })
    }

    fn mixed_eigenvalue(
        &self,
        mixed: &MixedGround<'_>,
        ctx: &FrozenContext<'_>,
        orbitals: &[MatrixMotion; 2],
        density: &[MatrixMotion; 2],
    ) -> Result<f64> {
        let fock = mixed.fock(density)?;
        let transition = |v: usize| -> Result<_> {
            Ok([
                lift(
                    &MatrixMotion::constant(self.transition[v][0].clone()),
                    &orbitals[0],
                )?,
                lift(
                    &MatrixMotion::constant(self.transition[v][1].clone()),
                    &orbitals[1],
                )?,
            ])
        };
        let x = transition(0)?;
        let y = transition(1)?;
        let fx = project(&fock[0], &orbitals[0])?;
        let fy = project(&fock[1], &orbitals[1])?;
        let orbital = self.occupations[0].trace_product(&fx.xy)?
            + self.occupations[1].trace_product(&fy.xy)?;
        let hf = hf_coupling(mixed, &x, &y)?;
        let [mut pa, mut pb] = x;
        pa.add_scaled_assign(&y[0], 1.0)?;
        pb.add_scaled_assign(&y[1], 1.0)?;
        let gx = gx_coupling(
            ctx,
            mixed,
            mixed.reference.model.restricted,
            density,
            &[pa, pb],
        )?;
        Ok(orbital + hf + gx)
    }

    fn spectral_leg(&self, a: &Matrix, b: &Matrix, x: &Matrix, y: &Matrix) -> Result<[Matrix; 2]> {
        let ax = sum(&a.mul(&self.x)?, &b.mul(&self.y)?)?;
        let ay = sum(&b.mul(&self.x)?, &a.mul(&self.y)?)?;
        Ok([
            sum(&x.transpose().mul(&ax)?, &y.transpose().mul(&ay)?)?,
            sum(&y.transpose().mul(&ax)?, &x.transpose().mul(&ay)?)?,
        ])
    }
}

fn amplitude_coupling(
    omega: f64,
    energies: &[f64],
    root: usize,
    method: TdMethod,
    x: &[Matrix; 2],
    y: &[Matrix; 2],
) -> f64 {
    let mut response = 0.0;
    for (i, &w) in energies.iter().enumerate() {
        if i != root {
            response += x[0][(i, 0)] * y[0][(i, 0)] / (omega - w);
        }
        if method == TdMethod::Rpa {
            response -= x[1][(i, 0)] * y[1][(i, 0)] / (omega + w);
        }
    }
    2.0 * response
}

/// Exact nuclear Hessian of an isolated augmented TDA or full-RPA root
/// and its ground-state-relative and absolute energies.
pub fn extended_excited_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &ExtendedTdOptions,
    root: usize,
    coordinates: Option<&[usize]>,
    solver: &ResponseSolverConfig,
) -> Result<ExtendedExcitedHessian> {
    let coords = validated_coordinates(molecule, coordinates)?;
    let ground_hessian =
        extended_ground_hessian(calculator, molecule, scf, options, Some(&coords), solver)?;
    let mut reference = prepare(calculator, molecule, scf, options, Storage::Hessian)?;
    let channels = if reference.model.restricted {
        &reference.counts[..1]
    } else {
        &reference.counts[..]
    };
    let pairs = pairs(&reference.model, channels)?;
    let (a, b) = blocks(&mut reference.model, &reference.ground, &pairs)?;
    let curvature = sum(&a, &b)?;
    let (energies, x, y) = amplitudes(&a, &b, options.method)?;
    let &omega = energies
        .get(root)
        .ok_or_else(|| invalid("augmented root index out of range"))?;
    if energies
        .iter()
        .enumerate()
        .any(|(i, &w)| i != root && (w - omega).abs() < 1e-8)
    {
        return Err(invalid(
            "an augmented excited-state Hessian requires an isolated nondegenerate root",
        ));
    }
    let model = &reference.model;
    let weights = Amplitudes::new(
        from_column(&x, root)?,
        from_column(&y, root)?,
        omega,
        &pairs,
        model.basis.ncols(),
        model.restricted,
    )?;
    let state = &model.parent;
    let sch = &reference.shells;
    let owners = shell_owners(molecule, sch)?;
    let aos = gaussians::functions(sch)?;
    let mut legs = Vec::with_capacity(coords.len());
    let mut spectral = Vec::with_capacity(coords.len());
    let mut residual = ground_hessian.max_response_residual;
    for &coordinate in &coords {
        let leg = ground_leg(
            calculator, molecule, &reference, &owners, &aos, coordinate, &pairs, &curvature,
        )?;
        residual = residual.max(leg.residual);
        let (a, b) = block_derivatives(
            &leg.parent,
            leg.physical.as_ref(),
            &leg.orbitals,
            &leg.density,
            &pairs,
        )?;
        spectral.push(weights.spectral_leg(&a, &b, &x, &y)?);
        legs.push(leg);
    }
    let drivers = model
        .hf
        .as_ref()
        .map(|_| {
            RawOverlapHessianContext::build(
                calculator.parameters(),
                molecule,
                &state.scc_options,
                0.0,
            )
        })
        .transpose()?;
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
    let mixed_entry = |i: usize, j: usize, a, b| -> Result<(f64, f64)> {
        let first = [&legs[i], &legs[j]];
        let map = gx_metric(&reference, [a, b], first)?
            .inverse_sqrt()?
            .mul(&selector)?;
        let physical = drivers
            .as_ref()
            .map(|drivers| {
                mixed_physical(molecule, &reference, drivers, &owners, &aos, [a, b], first)
            })
            .transpose()?;
        let mixed = MixedGround {
            reference: &reference,
            first,
            map,
            physical,
        };
        let (orbitals, density, solve_residual) = mixed.solve(&pairs, &curvature)?;
        let value = weights.mixed_eigenvalue(&mixed, &context, &orbitals, &density)?
            + amplitude_coupling(
                weights.omega,
                &energies,
                root,
                options.method,
                &spectral[i],
                &spectral[j],
            );
        Ok((value, solve_residual))
    };
    let rows = coords
        .par_iter()
        .enumerate()
        .map(|(i, &a)| {
            coords
                .iter()
                .enumerate()
                .map(|(j, &b)| mixed_entry(i, j, a, b))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut gap = Matrix::zeros(coords.len(), coords.len());
    for (i, row) in rows.into_iter().enumerate() {
        for (j, (value, solve_residual)) in row.into_iter().enumerate() {
            gap[(i, j)] = value;
            residual = residual.max(solve_residual);
        }
    }
    let antisymmetry = gap
        .sub(&gap.transpose())?
        .max_abs()
        .max(ground_hessian.antisymmetry);
    gap.symmetrize();
    Ok(ExtendedExcitedHessian {
        total_energy_hartree: ground_hessian.ground_energy_hartree + omega,
        total_hessian: sum(&ground_hessian.ground_hessian, &gap)?,
        ground: ground_hessian,
        root,
        excitation_energy_hartree: omega,
        excitation_hessian: gap,
        antisymmetry,
        max_response_residual: residual,
    })
}
