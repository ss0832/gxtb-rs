// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Directional nuclear derivatives of the frozen molecular Floquet pencil.
//! The field-free SCC reference relaxes with geometry. Its driven Fock operator stays fixed.
//! Moving-basis force terms follow Pulay (1969), DOI 10.1080/00268976900100941. The Sambe-pencil and optical-direction derivatives are derived for this model in docs/floquet-validation.md.
//! The trace of an isolated group of eigenvalues follows Kato, Perturbation Theory for Linear Operators,
//! Chapter II, DOI 10.1007/978-3-642-66282-9.

use super::{FloquetOptions, FloquetSpectrum, FrozenFloquetModel, invalid, matched_columns};
use crate::jet::builder::{
    CartesianOverlapSeed, Direction, JetDirections, MaterializeMask, MatrixKind, MomentGauge,
    materialize,
};
use crate::matrix::Matrix;
use crate::response::taylor_response::{
    TaylorResponseOptions, taylor_response_along_pattern_from_state,
};
use crate::{
    GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, Result,
    generalized_symmetric_eigen,
};

#[derive(Clone, Debug)]
pub struct FloquetGeometry {
    pub quasienergies: Vec<f64>,
    pub quasienergy_gradient: Vec<f64>,
    pub quasienergy_curvature: Vec<f64>,
    /// Field-aligned incident polarizations, xyz output, in the factorial Taylor convention.
    pub alpha_gradient: [f64; 3],
    pub beta_shg_gradient: [f64; 3],
    pub gamma_thg_gradient: [f64; 3],
    pub reference_energy_gradient: f64,
    pub reference_energy_curvature: f64,
    /// Ground-state g-xTB energy plus twice the sum of occupied frozen-orbital AC Stark shifts.
    pub frozen_surface_energy: f64,
    pub frozen_surface_gradient: f64,
    pub frozen_surface_curvature: f64,
}

struct Derivatives {
    f: [Matrix; 2],
    s: [Matrix; 2],
    w: [[Matrix; 3]; 2],
}

struct Prepared {
    model: FrozenFloquetModel,
    spectrum: FloquetSpectrum,
    modes: Matrix,
    derivatives: Derivatives,
    ground: [f64; 3],
}

/// Scalar, its first derivative, and its second derivative on a selected frozen surface.
pub struct SurfaceDirection {
    pub energies: Vec<f64>,
    pub energy: f64,
    pub gradient: f64,
    pub curvature: f64,
}

fn prepare(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &mut GeneratedScfState,
    pattern: &[[f64; 3]],
    opts: &FloquetOptions,
) -> Result<Prepared> {
    let model = FrozenFloquetModel::from_state(calc, mol, scf, state)?;
    let (spectrum, modes) = model.tracked_solution(opts)?;
    if !spectrum.converged() {
        return Err(invalid(
            "geometry derivatives require a converged photon cutoff",
        ));
    }
    if pattern.len() != mol.len() || pattern.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid(
            "supply one finite Cartesian displacement vector per atom",
        ));
    }
    let taylor = TaylorResponseOptions::default();
    let response =
        taylor_response_along_pattern_from_state(calc, mol, scf, state, pattern, 2, &taylor)?;
    let f1 = response.fock_derivative(&[1])?;
    let f2 = response.fock_derivative(&[2])?;
    let orbitals = generalized_symmetric_eigen(&state.scf.fock, &state.overlap)?.vectors;
    let ct = orbitals.transpose();
    let mo = |m: &Matrix| ct.mul(m)?.mul(&orbitals);
    let seed = CartesianOverlapSeed::build(calc.parameters(), mol, scf)?;
    let geometry = seed.seed_route_a::<1, 2, 3>(&JetDirections::new(
        vec![Direction::Cartesian(pattern.to_vec())],
        2,
    )?)?;
    let mask = MaterializeMask::up_to_degree(2)?;
    let metric = materialize(&seed.builder(&geometry, MatrixKind::RawOverlap)?, &mask)?;
    let n = orbitals.nrows();
    let mut w: [[Matrix; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
    let atom_of: Vec<_> = state
        .scc_potential
        .ao_shell_indices()
        .iter()
        .map(|&sh| state.shell_atoms[sh])
        .collect();
    let sign = if scf.use_population_sign_for_charge_potential_ao_mapping {
        -1.
    } else {
        1.
    };
    // The length-gauge Fock has the Mulliken position term plus the partitioned
    // local-gauge AES dipole moments. Differentiate both at the same adapted basis.
    for axis in 0..3 {
        let mut operators = [
            Matrix::zeros(n, n),
            Matrix::zeros(n, n),
            Matrix::zeros(n, n),
        ];
        if state.electronic_state.aes_atomic_multipoles.is_some() {
            let mut power = [0; 3];
            power[axis] = 1;
            for gauge in [MomentGauge::AesPairLeft, MomentGauge::AesPairRight] {
                let moments = materialize(
                    &seed.builder(&geometry, MatrixKind::Moment { power, gauge })?,
                    &mask,
                )?;
                for (k, op) in operators.iter_mut().enumerate() {
                    op.add_scaled_assign(moments.derivative(&[k as u8]).unwrap(), 0.5)?;
                }
            }
        }
        let ds = metric.derivative(&[1]).unwrap();
        let d2s = metric.derivative(&[2]).unwrap();
        for i in 0..n {
            for j in 0..n {
                let (a, b) = (atom_of[i], atom_of[j]);
                let r =
                    sign * 0.5 * (mol.atoms()[a].position[axis] + mol.atoms()[b].position[axis]);
                let dr = sign * 0.5 * (pattern[a][axis] + pattern[b][axis]);
                operators[0][(i, j)] += r * state.overlap[(i, j)];
                operators[1][(i, j)] += r * ds[(i, j)] + dr * state.overlap[(i, j)];
                operators[2][(i, j)] += r * d2s[(i, j)] + 2. * dr * ds[(i, j)];
            }
        }
        let check = mo(&operators[0])?.sub(&model.coupling[axis])?.max_abs();
        if check > 1e-9 {
            return Err(invalid(
                "the derivative Jet does not reproduce the configured AO electric-field operator",
            ));
        }
        w[0][axis] = mo(&operators[1])?;
        w[1][axis] = mo(&operators[2])?;
    }
    let d = Derivatives {
        f: [mo(&f1)?, mo(&f2)?],
        s: [
            mo(metric.derivative(&[1]).unwrap())?,
            mo(metric.derivative(&[2]).unwrap())?,
        ],
        w,
    };
    let ground = [
        calc.calculate(mol, &state.electronic_state)?.energy.total(),
        response.energy_derivative(&[1], &taylor.assembly)?,
        response.energy_derivative(&[2], &taylor.assembly)?,
    ];
    Ok(Prepared {
        model,
        spectrum,
        modes,
        derivatives: d,
        ground,
    })
}

impl Prepared {
    fn zero_modes(&self, opts: &FloquetOptions) -> Matrix {
        let n = self.model.energies.len();
        let mut modes = Matrix::zeros((2 * opts.cutoff + 1) * n, self.model.occupied);
        for a in 0..self.model.occupied {
            modes[(opts.cutoff * n + a, a)] = 1.;
        }
        modes
    }

    fn surface(
        &self,
        opts: &FloquetOptions,
        pencil: &Pencil,
        orbital: Option<usize>,
    ) -> Result<SurfaceDirection> {
        let occ = self.model.occupied;
        let (energy, gradient, curvature) = if let Some(a) = orbital {
            if a >= occ {
                return Err(invalid(
                    "orbital lies outside the occupied Floquet branches",
                ));
            }
            let [g, h] = pencil.group(&[a])?;
            (self.spectrum.quasienergies[a], g, h)
        } else if opts.field == 0. {
            (self.ground[0], self.ground[1], self.ground[2])
        } else {
            let zero = FloquetOptions {
                field: 0.,
                ..opts.clone()
            };
            let off = Pencil::new(
                &self.model,
                &zero,
                &self.derivatives,
                &self.zero_modes(opts),
            )?;
            let occupied = (0..occ).collect::<Vec<_>>();
            let [g, h] = pencil.group(&occupied)?;
            let [g0, h0] = off.group(&occupied)?;
            (
                self.ground[0] + 2. * self.spectrum.quasienergy_shifts.iter().sum::<f64>(),
                self.ground[1] + 2. * (g - g0),
                self.ground[2] + 2. * (h - h0),
            )
        };
        Ok(SurfaceDirection {
            energies: self.spectrum.quasienergies.clone(),
            energy,
            gradient,
            curvature,
        })
    }
}

/// Differentiate just the specified occupied orbital or the anchored many-electron energy.
/// The total-energy trace is invariant under rotations within a degenerate occupied cluster.
pub fn surface_along_pattern(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &mut GeneratedScfState,
    pattern: &[[f64; 3]],
    opts: &FloquetOptions,
    orbital: Option<usize>,
) -> Result<SurfaceDirection> {
    let p = prepare(calc, mol, scf, state, pattern, opts)?;
    let pencil = Pencil::new(&p.model, opts, &p.derivatives, &p.modes)?;
    p.surface(opts, &pencil, orbital)
}

/// Along R(t)=R0+t*pattern, return individual orbital, total and optical derivatives.
pub fn along_pattern(
    calc: &GxtbCalculator,
    mol: &Molecule,
    scf: &GeneratedScfOptions,
    state: &mut GeneratedScfState,
    pattern: &[[f64; 3]],
    opts: &FloquetOptions,
) -> Result<FloquetGeometry> {
    let p = prepare(calc, mol, scf, state, pattern, opts)?;
    let pencil = Pencil::new(&p.model, opts, &p.derivatives, &p.modes)?;
    let mut gradient = Vec::new();
    let mut curvature = Vec::new();
    for a in 0..p.model.occupied {
        let [g, h] = pencil.group(&[a])?;
        gradient.push(g);
        curvature.push(h);
    }
    let surface = p.surface(opts, &pencil, None)?;
    let [alpha_gradient, beta_shg_gradient, gamma_thg_gradient] =
        response_derivatives(&p.model, opts, &p.derivatives)?;
    Ok(FloquetGeometry {
        quasienergies: surface.energies,
        quasienergy_gradient: gradient,
        quasienergy_curvature: curvature,
        alpha_gradient,
        beta_shg_gradient,
        gamma_thg_gradient,
        reference_energy_gradient: p.ground[1],
        reference_energy_curvature: p.ground[2],
        frozen_surface_energy: surface.energy,
        frozen_surface_gradient: surface.gradient,
        frozen_surface_curvature: surface.curvature,
    })
}

fn projected(matrices: &[Matrix; 3], p: [f64; 3]) -> Result<Matrix> {
    let mut result = matrices[0].scaled(p[0]);
    result.add_scaled_assign(&matrices[1], p[1])?;
    result.add_scaled_assign(&matrices[2], p[2])?;
    Ok(result)
}

struct Pencil {
    values: Vec<f64>,
    selected: Vec<usize>,
    overlaps: Matrix,
    first: Matrix,
    diagonal_second: Vec<f64>,
}

impl Pencil {
    fn new(
        model: &FrozenFloquetModel,
        opts: &FloquetOptions,
        d: &Derivatives,
        modes: &Matrix,
    ) -> Result<Self> {
        let n = model.energies.len();
        let m = opts.cutoff;
        let dim = n * (2 * m + 1);
        let [x, y, z] = opts.polarization;
        let norm = x.hypot(y).hypot(z);
        let p = opts.polarization.map(|v| v / norm);
        let field = [
            projected(&model.coupling, p)?,
            projected(&d.w[0], p)?,
            projected(&d.w[1], p)?,
        ];
        let mut h = Matrix::zeros(dim, dim);
        let mut dh = [Matrix::zeros(dim, dim), Matrix::zeros(dim, dim)];
        let mut ds = [Matrix::zeros(dim, dim), Matrix::zeros(dim, dim)];
        for b in 0..2 * m + 1 {
            let shift = (b as f64 - m as f64) * opts.omega;
            for i in 0..n {
                for j in 0..n {
                    let row = b * n + i;
                    let col = b * n + j;
                    if i == j {
                        h[(row, col)] = model.energies[i] + shift;
                    }
                    if b > 0 {
                        h[(row, col - n)] = 0.5 * opts.field * field[0][(i, j)];
                        h[(col - n, row)] = h[(row, col - n)];
                    }
                    for k in 0..2 {
                        ds[k][(row, col)] = d.s[k][(i, j)];
                        dh[k][(row, col)] = d.f[k][(i, j)] + shift * d.s[k][(i, j)];
                        if b > 0 {
                            dh[k][(row, col - n)] = 0.5 * opts.field * field[k + 1][(i, j)];
                            dh[k][(col - n, row)] = dh[k][(row, col - n)];
                        }
                    }
                }
            }
        }
        let eigen = generalized_symmetric_eigen(&h, &Matrix::identity(dim))?;
        let ct = eigen.vectors.transpose();
        let overlaps = modes.transpose().mul(&eigen.vectors)?;
        let selected = matched_columns(&overlaps);
        let h1 = ct.mul(&dh[0])?.mul(&eigen.vectors)?;
        let s1 = ct.mul(&ds[0])?.mul(&eigen.vectors)?;
        let h2 = ct.mul(&dh[1])?.mul(&eigen.vectors)?;
        let s2 = ct.mul(&ds[1])?.mul(&eigen.vectors)?;
        let values = eigen.values;
        let mut first = h1.clone();
        let mut diagonal_second = vec![0.; dim];
        for a in 0..dim {
            diagonal_second[a] = h2[(a, a)] - values[a] * s2[(a, a)];
            for b in 0..dim {
                // Expand S(t)^(-1/2) H(t) S(t)^(-1/2) at the identity metric.
                let metric = s1[(b, a)];
                first[(b, a)] -= 0.5 * (values[a] + values[b]) * metric;
                diagonal_second[a] +=
                    (1.5 * values[a] + 0.5 * values[b]) * metric.powi(2) - 2. * metric * h1[(b, a)];
            }
        }
        Ok(Self {
            values,
            selected,
            overlaps,
            first,
            diagonal_second,
        })
    }

    fn group(&self, branches: &[usize]) -> Result<[f64; 2]> {
        let scale = self
            .values
            .iter()
            .map(|value| value.abs())
            .fold(1., f64::max);
        let resolution = 64. * f64::EPSILON * self.values.len() as f64 * scale;
        let mut active = vec![false; self.values.len()];
        for &branch in branches {
            active[self.selected[branch]] = true;
        }
        let mut gradient = 0.;
        let mut curvature = 0.;
        for &branch in branches {
            let a = self.selected[branch];
            let projection = branches
                .iter()
                .map(|&b| self.overlaps[(branch, self.selected[b])].powi(2))
                .sum::<f64>();
            if (1. - projection).abs() > 1e-7 {
                return Err(invalid(
                    "the requested quasienergy subspace is degenerate with an unselected branch",
                ));
            }
            gradient += self.first[(a, a)];
            curvature += self.diagonal_second[a];
            for (j, &other) in self.values.iter().enumerate() {
                if active[j] {
                    continue;
                }
                let gap = self.values[a] - other;
                if gap.abs() <= resolution {
                    return Err(invalid(
                        "the selected quasienergy subspace has an unresolved external degeneracy",
                    ));
                }
                curvature += 2. * self.first[(j, a)].powi(2) / gap;
            }
        }
        Ok([gradient, curvature])
    }
}

fn commutator(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    a.mul(b)?.sub(&b.mul(a)?)
}

fn response_derivatives(
    model: &FrozenFloquetModel,
    opts: &FloquetOptions,
    d: &Derivatives,
) -> Result<[[f64; 3]; 3]> {
    let n = model.energies.len();
    // Differentiate in a transported orthonormal frame; rotations inside a completely
    // filled or empty reference subspace drop out of its density projector.
    let ds = &d.s[0];
    let mut h1 = d.f[0].clone();
    for i in 0..n {
        for j in 0..n {
            h1[(i, j)] -= 0.5 * (model.energies[i] + model.energies[j]) * ds[(i, j)];
        }
    }
    let mut wp = d.w[0].clone();
    for (axis, op) in wp.iter_mut().enumerate() {
        op.add_scaled_assign(&ds.mul(&model.coupling[axis])?, -0.5)?;
        op.add_scaled_assign(&model.coupling[axis].mul(ds)?, -0.5)?;
    }
    let [x, y, z] = opts.polarization;
    let norm = x.hypot(y).hypot(z);
    let p = opts.polarization.map(|v| 0.5 * v / norm);
    let field = projected(&model.coupling, p)?;
    let field_derivative = projected(&wp, p)?;
    let mut rho = Matrix::zeros(n, n);
    for a in 0..model.occupied {
        rho[(a, a)] = 2.;
    }
    let mut rho_derivative = Matrix::zeros(n, n);
    for i in 0..model.occupied {
        for a in model.occupied..n {
            let gap = model.energies[i] - model.energies[a];
            if gap.abs() < 1e-10 {
                return Err(invalid(
                    "the reference occupied and empty spaces are not separated",
                ));
            }
            let value = 2. * h1[(a, i)] / gap;
            rho_derivative[(a, i)] = value;
            rho_derivative[(i, a)] = value;
        }
    }
    let mut response = [[0.; 3]; 3];
    for (order, out) in response.iter_mut().enumerate() {
        let mut next = commutator(&field, &rho)?;
        let mut next_derivative = commutator(&field_derivative, &rho)?;
        next_derivative.add_assign(&commutator(&field, &rho_derivative)?)?;
        for i in 0..n {
            for j in 0..n {
                let gap = model.energies[j] - model.energies[i] - (order + 1) as f64 * opts.omega;
                if gap.abs() < 1e-9 {
                    return Err(invalid(
                        "resonant denominator in weak-field susceptibility derivative",
                    ));
                }
                next[(i, j)] /= gap;
            }
        }
        next_derivative.add_assign(&commutator(&h1, &next)?)?;
        for i in 0..n {
            for j in 0..n {
                next_derivative[(i, j)] /=
                    model.energies[j] - model.energies[i] - (order + 1) as f64 * opts.omega;
            }
        }
        for (axis, value) in out.iter_mut().enumerate() {
            *value = -[2., 8., 48.][order]
                * (wp[axis].trace_product(&next)?
                    + model.coupling[axis].trace_product(&next_derivative)?);
        }
        rho = next;
        rho_derivative = next_derivative;
    }
    Ok(response)
}
