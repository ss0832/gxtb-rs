// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Electronic circular dichroism of a crystal.
//!
//! The rotatory strength of a molecule combines the electric moment of an
//! excitation with a magnetic vertex that contains the position of the
//! electron and the hole. A crystal has no such position. With the amplitudes
//! `Z_n`, `D_n` of excitation `n`, `Z_n·D_m = δ_nm`, the London vertex is
//!
//! ```text
//!   M_a(n) = −ω_n Z_n·(U_a + K_a/2c) + (ω_n/2c) Σ_bc ε_abc Z_n·R_b r_c.
//! ```
//!
//! `U_a` is the orbital rotation of a static uniform field and `K_a` a
//! product of commutators of the position with the overlap and the density.
//! Both contain bond vectors only. `R_b` multiplies an occupied–virtual
//! matrix by the mean position of its electron and hole. The excitations are
//! complete, so
//!
//! ```text
//!   Z_n·R_b r_c = Σ_m x_nm d_c(m),   x_nm = (ω_n o_nm + ω_m e_nm)/(ω_n² − ω_m²),
//!   e_nm = Z_n·[E, R_b] Z_m,   o_nm = D_n·[O, R_b] D_m,
//! ```
//!
//! with the even and odd excitation matrices `E Z = ω D`, `O D = ω Z`. The
//! term `m = n` drops out of the product with the electric moment `d(n)`.
//! The commutators are the derivatives of `E` and `O` with respect to the
//! wave vector of the excitation. They are lattice periodic: every
//! short-ranged part weighs its matrix elements with a bond vector, and the
//! Coulomb sums are differentiated without the reciprocal zero mode, the
//! macroscopic field of a longitudinal wave.
//!
//! Excitations that a wave vector splits to first order contribute the
//! derivative of the line shape, as the A terms of magnetic circular
//! dichroism do. In a molecule these terms vanish.

use rayon::prelude::*;

use super::circular::{StaticProblem, home, intrinsic_dipoles, stack, vertical_transitions};
use super::fourth::charge_derivative;
use super::star::{Bonds, hadamard};
use super::uniform_field::{Orbitals, Reference, torus_of};
use crate::dfpt::phased::Torus;
use crate::error::{GxtbError, Result};
use crate::formula::multipole::{
    AES_MOMENTS, AesAtomicMultipolePotential, AesAtomicMultipoles, aes_interaction_first_moment,
    aes_moment_potential, aes_unit_moment, coulomb_first_moment,
};
use crate::hessian::cpscf::KernelSectors;
use crate::integrals::{GeneratedScfState, charge_shell_active};
use crate::magnetic::ecd::{GiaoEcdSpectrum, GiaoEcdState};
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::magnetic::hypermagnetizability::kernel;
use crate::magnetic::scf_complex::exchange_inputs;
use crate::matrix::Matrix;
use crate::periodic::{EwaldSummation, Lattice};
use crate::response::{ResponseSolverConfig, TdMethod, TdOptions, TdSpin};
use crate::scf::generalized_symmetric_eigen;

const AXES: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn sum(terms: &[(f64, &Matrix)]) -> Result<Matrix> {
    let mut out = Matrix::zeros(terms[0].1.nrows(), terms[0].1.ncols());
    for (scale, matrix) in terms {
        out.add_scaled_assign(matrix, *scale)?;
    }
    Ok(out)
}

fn chain(factors: &[&Matrix]) -> Result<Matrix> {
    let mut out = factors[0].clone();
    for factor in &factors[1..] {
        out = out.mul(factor)?;
    }
    Ok(out)
}

/// Unit cell of the torus with the shells and atoms of its home cell.
struct Cell<'a> {
    state: &'a GeneratedScfState,
    nao: usize,
    shells: usize,
    atoms: usize,
    /// The primitive lattice and the lattice of the torus.
    lattices: Option<(Lattice, &'a Lattice)>,
}

impl<'a> Cell<'a> {
    fn new(state: &'a GeneratedScfState, torus: &Torus) -> Result<Self> {
        let potential = &state.scc_potential;
        let cells = torus.cells();
        let nao = state.ao_count / cells;
        let lattices = match potential.molecule.cell() {
            Some(cell) => Some((torus_of(state)?.0, cell)),
            None => None,
        };
        Ok(Self {
            state,
            nao,
            shells: potential
                .shells
                .partition_point(|shell| shell.ao_offset < nao),
            atoms: potential.molecule.len() / cells,
            lattices,
        })
    }

    fn position(&self, atom: usize) -> [f64; 3] {
        self.state.scc_potential.molecule.atoms()[atom].position
    }

    /// Number of moments of a transition density in the home cell: the
    /// charges and the spin populations of the shells, the exchange potential
    /// of the shell charges and the multipoles of the atoms.
    fn moments(&self) -> usize {
        3 * self.shells + AES_MOMENTS * self.atoms
    }
}

/// The interaction of the moments, summed over the lattice, and its first
/// moments `Σ_T (R_B − R_A) κ_AB` along the three axes.
struct Interaction {
    plain: Matrix,
    weighted: [Matrix; 3],
}

impl Interaction {
    fn new(cell: &Cell<'_>, base: &[Matrix]) -> Result<Self> {
        let n = cell.moments();
        let mut out = Self {
            plain: Matrix::zeros(n, n),
            weighted: [(); 3].map(|_| Matrix::zeros(n, n)),
        };
        out.add_charges(cell, base)?;
        for s in 0..cell.shells {
            let potential = 2 * cell.shells + s;
            out.plain[(s, potential)] = 1.0;
            out.plain[(potential, s)] = 1.0;
        }
        out.add_multipoles(cell)?;
        Ok(out)
    }

    /// The second derivatives of the energy with respect to the shell charges
    /// and, for two spin channels, to the shell spin populations. Unit
    /// charges on the shells of the home cell probe the pair-local kernel.
    fn add_charges(&mut self, cell: &Cell<'_>, base: &[Matrix]) -> Result<()> {
        let state = cell.state;
        let potential = &state.scc_potential;
        let overlap = &potential.overlap;
        let shells = &potential.shells;
        let all = shells.len();
        let mut options = state.scc_options.clone();
        options.include_aes = false;
        let centres: Vec<[f64; 3]> = shells.iter().map(|shell| shell.center).collect();
        let bonds = Bonds::new(
            &centres,
            &centres[..cell.shells],
            cell.lattices.as_ref().map(|(_, torus)| *torus),
        );
        let separations = AXES.map(|axis| bonds.along(axis, axis, 1).first().clone());
        let coulomb = cell
            .lattices
            .as_ref()
            .filter(|_| state.scc_options.include_second_order_charge)
            .map(|(primitive, torus)| -> Result<_> {
                Ok((
                    EwaldSummation::new(primitive, cell.atoms, 1e-10)?,
                    EwaldSummation::new(torus, potential.molecule.len(), 1e-10)?,
                ))
            })
            .transpose()?;
        let columns = (0..cell.shells)
            .into_par_iter()
            .map_init(
                || state.clone(),
                |work, t| -> Result<Vec<Vec<f64>>> {
                    let mut probe = Matrix::zeros(state.ao_count, state.ao_count);
                    let range = shells[t].ao_offset..shells[t].ao_offset + shells[t].ao_count;
                    for mu in range {
                        probe[(mu, mu)] = -1.0 / (shells[t].ao_count as f64 * overlap[(mu, mu)]);
                    }
                    let probes: &[&[f64]] = if base.len() == 1 {
                        &[&[1.0]]
                    } else {
                        &[&[0.5, 0.5], &[0.5, -0.5]]
                    };
                    probes
                        .iter()
                        .map(|scales| {
                            let deltas: Vec<Matrix> =
                                scales.iter().map(|&scale| probe.scaled(scale)).collect();
                            let image = kernel(
                                work,
                                &options,
                                base,
                                &deltas,
                                KernelSectors::PairLocalOnly,
                            )?;
                            Ok(shells
                                .iter()
                                .map(|shell| {
                                    let mu = shell.ao_offset;
                                    -image[0][(mu, mu)] / overlap[(mu, mu)]
                                })
                                .collect())
                        })
                        .collect()
                },
            )
            .collect::<Result<Vec<_>>>()?;
        for (t, probes) in columns.iter().enumerate() {
            for (kind, column) in probes.iter().enumerate() {
                let offset = kind * cell.shells;
                for s in 0..all {
                    let (row, col) = (offset + s % cell.shells, offset + t);
                    self.plain[(row, col)] += column[s];
                    let mut short = column[s];
                    let same = shells[s].atom_index == shells[t].atom_index;
                    let long = coulomb.as_ref().filter(|_| {
                        kind == 0
                            && charge_shell_active(&shells[s])
                            && charge_shell_active(&shells[t])
                    });
                    let displacement: [f64; 3] =
                        std::array::from_fn(|c| centres[s][c] - centres[t][c]);
                    if let Some((_, torus)) = long {
                        short -= torus.pair_potential(displacement, same);
                    }
                    for (matrix, separation) in self.weighted.iter_mut().zip(&separations) {
                        matrix[(row, col)] -= separation[(s, t)] * short;
                    }
                    if let Some((primitive, _)) = long.filter(|_| s < cell.shells) {
                        let moment = coulomb_first_moment(primitive, displacement, same);
                        for (matrix, value) in self.weighted.iter_mut().zip(moment) {
                            matrix[(row, col)] += value;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn add_multipoles(&mut self, cell: &Cell<'_>) -> Result<()> {
        let Some(geometry) = multipole_geometry(cell) else {
            return Ok(());
        };
        let atoms = cell.atoms;
        let positions: Vec<[f64; 3]> = (0..atoms).map(|atom| cell.position(atom)).collect();
        let lattice = cell.lattices.as_ref().map(|(primitive, _)| primitive);
        let offset = 3 * cell.shells;
        let size = AES_MOMENTS * atoms;
        let columns = (0..size)
            .into_par_iter()
            .map(|source| -> Result<AesAtomicMultipolePotential> {
                let mut moments = geometry.clone();
                aes_unit_moment(&mut moments, source / AES_MOMENTS, source % AES_MOMENTS);
                match lattice {
                    Some(lattice) => {
                        crate::formula::aes_atomic_multipole_energy_potential_periodic(
                            &positions, &moments, lattice, true,
                        )
                    }
                    None => Ok(crate::formula::aes_atomic_multipole_energy_potential_fock(
                        &positions, &moments,
                    )),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        for (source, potential) in columns.iter().enumerate() {
            for target in 0..size {
                self.plain[(offset + target, offset + source)] =
                    aes_moment_potential(potential, target / AES_MOMENTS, target % AES_MOMENTS);
            }
        }
        let weighted = aes_interaction_first_moment(&positions, &geometry, lattice)?;
        for (out, weighted) in self.weighted.iter_mut().zip(&weighted) {
            for row in 0..size {
                for col in 0..size {
                    out[(offset + row, offset + col)] = weighted[(row, col)];
                }
            }
        }
        Ok(())
    }
}

/// The damping and the radii of the home atoms, with zero moments.
fn multipole_geometry(cell: &Cell<'_>) -> Option<AesAtomicMultipoles> {
    let potential = &cell.state.scc_potential;
    if !cell.state.scc_options.include_aes || !potential.aes_enabled {
        return None;
    }
    let parameters = potential.aes_multipole_parameters.as_ref()?;
    let (atoms, all) = (cell.atoms, potential.molecule.len());
    Some(AesAtomicMultipoles {
        charges: vec![0.0; atoms],
        dipoles: vec![[0.0; 3]; atoms],
        quadrupoles: vec![[[0.0; 3]; 3]; atoms],
        damping: parameters.damping,
        radii: parameters.radii[..atoms].to_vec(),
        pair_radii: Some(
            (0..atoms)
                .flat_map(|i| parameters.pair_radii[i * all..][..atoms].to_vec())
                .collect(),
        ),
        dipole_kernel_scale: Some(parameters.dipole_kernel_scale[..atoms].to_vec()),
    })
}

/// Linear maps from a symmetric density to the moments of the home cell.
struct Moments {
    /// Pair weights of the home rows for the charge and, with multipoles, for
    /// the dipole and the second moments about the atom of the row.
    local: Vec<Matrix>,
    /// Bond vectors of the home rows.
    bonds: [Matrix; 3],
    /// By spin channel and home shell: the exchange Fock matrix per unit
    /// charge of the shell, folded into the home rows, and its first moments
    /// about the shell.
    exchange: Vec<Vec<Option<[Matrix; 4]>>>,
}

fn home_rows(matrix: &Matrix, nao: usize) -> Result<Matrix> {
    Matrix::from_vec(nao, matrix.ncols(), home(matrix, nao))
}

impl Moments {
    fn new(cell: &Cell<'_>, reference: &Reference<'_>, torus: &Torus) -> Result<Self> {
        let nao = cell.nao;
        let potential = &cell.state.scc_potential;
        let operators = &reference.operators;
        let separations = AXES.map(|axis| operators.bonds.along(axis, axis, 1).first().clone());
        let mut bonds = Vec::with_capacity(3);
        for separation in &separations {
            bonds.push(home_rows(separation, nao)?);
        }
        let bonds: [Matrix; 3] = bonds.try_into().expect("three axes");
        let mut local = vec![home_rows(operators.overlap, nao)?.scaled(-1.0)];
        if multipole_geometry(cell).is_some() {
            local.extend(multipole_weights(cell)?);
        }
        let mut exchange = vec![vec![None; cell.shells]; reference.channels.len()];
        if let Some(inputs) = exchange_inputs(potential, &cell.state.shell_charges) {
            let centres: Vec<[f64; 3]> = potential
                .shells
                .iter()
                .flat_map(|shell| std::iter::repeat_n(shell.center, shell.ao_count))
                .collect();
            let origins: Vec<[f64; 3]> = potential.shells[..cell.shells]
                .iter()
                .map(|shell| shell.center)
                .collect();
            let lattice = cell.lattices.as_ref().map(|(_, torus)| *torus);
            let offsets = Bonds::new(&centres, &origins, lattice);
            let offsets = AXES.map(|axis| offsets.along(axis, axis, 1).first().clone());
            let weights = operators.bonds.along(AXES[0], AXES[1], 1);
            let n = cell.state.ao_count;
            for (maps, channel) in exchange.iter_mut().zip(&reference.channels) {
                let density = super::star::Series::constant(channel.density.clone());
                let filled = (0..cell.shells)
                    .into_par_iter()
                    .map(|shell| -> Result<Option<[Matrix; 4]>> {
                        if inputs.kq_shell[shell] == 0.0 {
                            return Ok(None);
                        }
                        let mut charges = vec![0.0; inputs.kq_shell.len()];
                        charges[shell] = 1.0;
                        let derivative = charge_derivative(&inputs, &charges);
                        let image = operators
                            .exchange_fock_with(&derivative, &density, &weights, 0)?
                            .take(0, n);
                        let mut out = [(); 4].map(|_| Matrix::zeros(nao, n));
                        for mu in 0..n {
                            for nu in 0..n {
                                let value = image[(mu, nu)];
                                if value == 0.0 {
                                    continue;
                                }
                                let column = torus.sub(nu / nao, mu / nao) * nao + nu % nao;
                                out[0][(mu % nao, column)] += value;
                                for b in 0..3 {
                                    out[b + 1][(mu % nao, column)] += value
                                        * 0.5
                                        * (offsets[b][(mu, shell)] + offsets[b][(nu, shell)]);
                                }
                            }
                        }
                        Ok(Some(out))
                    })
                    .collect::<Result<Vec<_>>>()?;
                *maps = filled;
            }
        }
        Ok(Self {
            local,
            bonds,
            exchange,
        })
    }

    /// The moments of the home rows of a symmetric density, and their first
    /// moments along the three axes: the density is weighed with the distance
    /// of the pair centre from the site of the moment.
    fn of(&self, cell: &Cell<'_>, density: &[f64], spin: usize) -> [Vec<f64>; 4] {
        let nao = cell.nao;
        let potential = &cell.state.scc_potential;
        let mut out = [(); 4].map(|_| vec![0.0; cell.moments()]);
        let columns = density.len() / nao;
        for mu in 0..nao {
            let shell = potential.ao_shell[mu];
            let atom = potential.shell_atoms[shell];
            let row = &density[mu * columns..][..columns];
            for (k, weight) in self.local.iter().enumerate() {
                let weight = &weight.data()[mu * columns..][..columns];
                let mut sums = [0.0; 4];
                for (nu, (d, w)) in row.iter().zip(weight).enumerate() {
                    let value = d * w;
                    if value == 0.0 {
                        continue;
                    }
                    sums[0] += value;
                    for b in 0..3 {
                        sums[b + 1] -= 0.5 * self.bonds[b][(mu, nu)] * value;
                    }
                }
                for (out, sum) in out.iter_mut().zip(sums) {
                    if k == 0 {
                        out[shell] += sum;
                        out[cell.shells + shell] += if spin == 0 { sum } else { -sum };
                    }
                    if self.local.len() > 1 {
                        out[3 * cell.shells + AES_MOMENTS * atom + k] += sum;
                    }
                }
            }
        }
        for (shell, maps) in self.exchange[spin].iter().enumerate() {
            if let Some(maps) = maps {
                for (out, map) in out.iter_mut().zip(maps) {
                    out[2 * cell.shells + shell] =
                        density.iter().zip(map.data()).map(|(a, b)| a * b).sum();
                }
            }
        }
        if self.local.len() > 1 {
            // Quadrupoles `(3Θ − tr Θ)/2` of the second moments.
            for out in &mut out {
                for atom in 0..cell.atoms {
                    let second = &mut out[3 * cell.shells + AES_MOMENTS * atom + 4..][..6];
                    let trace = second[0] + second[2] + second[5];
                    for (k, value) in second.iter_mut().enumerate() {
                        *value *= 1.5;
                        if matches!(k, 0 | 2 | 5) {
                            *value -= 0.5 * trace;
                        }
                    }
                }
            }
        }
        out
    }
}

/// Weights of the dipole and the second moments of the home rows about the
/// atom of the row, with the sign of a charge.
fn multipole_weights(cell: &Cell<'_>) -> Result<Vec<Matrix>> {
    let mut potential = cell.state.scc_potential.clone();
    potential.ensure_aes_moment_block_cache()?;
    let cache = potential.aes_moment_block_cache.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("the multipole integrals of the converged state are missing".into())
    })?;
    let shells = &potential.shells;
    let mut out = vec![Matrix::zeros(cell.nao, cell.state.ao_count); 9];
    for (i, left) in shells[..cell.shells].iter().enumerate() {
        for (j, right) in shells.iter().enumerate() {
            let missing = || {
                GxtbError::InvalidInput(format!("no multipole integrals of the shells {i} and {j}"))
            };
            let blocks = cache.get(&(i.min(j), i.max(j))).ok_or_else(missing)?;
            let gauge = if i <= j || left.atom_index == right.atom_index {
                &blocks.left_gauge
            } else {
                blocks.right_gauge.as_ref().ok_or_else(missing)?
            };
            for (matrix, block) in out.iter_mut().zip(gauge) {
                for r in 0..left.ao_count {
                    for c in 0..right.ao_count {
                        let value = if i <= j { block[(r, c)] } else { block[(c, r)] };
                        matrix[(left.ao_offset + r, right.ao_offset + c)] = -value;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The excitation problem with everything that the rotatory strength needs,
/// in the basis of the transitions.
struct Problem {
    statics: StaticProblem,
    /// `[gap, R_b]`, `[E, R_b]` and `[O, R_b]`.
    gap_moment: [Matrix; 3],
    even_moment: [Matrix; 3],
    odd_moment: [Matrix; 3],
    /// Electric moments, one component per row.
    electric: Matrix,
    /// `U_a + K_a/2c`, one field axis per row.
    bond: Matrix,
}

/// Matrices of one spin channel.
struct Frame {
    /// `D = P/f` and `Q = S⁻¹ − D`.
    occupied: Matrix,
    empty: Matrix,
    /// `½(s_b S⁻¹F + FS⁻¹ s_b) − [R_b, F]`, with `s_b = [R_b, S]`.
    velocity: [Matrix; 3],
    /// `S[R_b, D]S`.
    moving: [Matrix; 3],
    electric: [Matrix; 3],
    bond: [Matrix; 3],
}

impl Frame {
    fn new(
        reference: &Reference<'_>,
        spin: usize,
        response: &[Matrix; 3],
        intrinsic: &[Matrix; 3],
        separations: &[Matrix; 3],
        commutators: &[Matrix; 3],
    ) -> Result<Self> {
        let channel = &reference.channels[spin];
        let s = reference.operators.overlap;
        let occupied = channel.density.scaled(1.0 / channel.filling);
        let c = &channel.propagator.orbital_coefficients;
        let inverse = c.mul_transpose(c)?;
        let empty = inverse.sub(&occupied)?;
        let build = |make: &dyn Fn(usize) -> Result<Matrix>| -> Result<[Matrix; 3]> {
            Ok([make(0)?, make(1)?, make(2)?])
        };
        let metric_fock = inverse.mul(channel.fock)?;
        let velocity = build(&|b| {
            let half = commutators[b].mul(&metric_fock)?.scaled(0.5);
            // `s_b` is antisymmetric, `F` symmetric.
            let mut out = half.sub(&half.transpose())?;
            out.add_scaled_assign(&hadamard(channel.fock, &separations[b]), -1.0)?;
            Ok(out)
        })?;
        // `S[R_b, D]S` and the electric operator without the intrinsic part.
        let moving = build(&|b| chain(&[s, &hadamard(&occupied, &separations[b]), s]))?;
        let transport = build(&|b| sum(&[(1.0, &moving[b]), (0.5, &commutators[b])]))?;
        let electric = build(&|b| sum(&[(1.0, &transport[b]), (1.0, &intrinsic[b])]))?;
        let part = |b: usize, c: usize| -> Result<Matrix> {
            let (sb, sc, mc) = (&commutators[b], &commutators[c], &intrinsic[c]);
            let left = sb.mul(&empty)?;
            let right = occupied.mul(sb)?;
            let hole = sum(&[(1.0, &moving[b]), (1.0, sb)])?;
            sum(&[
                (0.5, &left.mul(&transport[c])?),
                (-0.5, &transport[c].mul(&right)?),
                (-0.375, &left.mul(sc)?),
                (0.625, &sc.mul(&right)?),
                (-0.25, &left.mul(mc)?),
                (-0.5, &chain(&[&hole, &occupied, mc])?),
                (-0.5, &chain(&[mc, &empty, &moving[b]])?),
                (0.25, &mc.mul(&right)?),
            ])
        };
        let bond = build(&|a| {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            let scale = 0.5 / SPEED_OF_LIGHT_AU;
            sum(&[
                (1.0 / channel.filling, &chain(&[s, &response[a], s])?),
                (scale, &part(b, c)?),
                (-scale, &part(c, b)?),
            ])
        })?;
        Ok(Self {
            occupied,
            empty,
            velocity,
            moving,
            electric,
            bond,
        })
    }

    /// The part of the transition density of `R_b X` that differs from the
    /// mean position of the orbital pairs.
    fn displacement(&self, density: &Matrix, axis: usize, commutator: &Matrix) -> Result<Matrix> {
        let left = commutator.mul(density)?;
        let right = density.mul(commutator)?;
        let moving = &self.moving[axis];
        let hole = sum(&[(1.0, &left), (1.0, &moving.mul(density)?)])?;
        sum(&[
            (0.5, &self.occupied.mul(&hole)?),
            (0.5, &chain(&[density, moving, &self.empty])?),
            (0.25, &self.empty.mul(&left)?),
            (-0.25, &right.mul(&self.occupied)?),
        ])
    }
}

/// `A − Aᵀ`.
fn antisymmetric(matrix: &Matrix) -> Result<Matrix> {
    matrix.sub(&matrix.transpose())
}

fn problem(
    state: &GeneratedScfState,
    config: &ResponseSolverConfig,
    torus: &Torus,
) -> Result<(Problem, super::uniform_field::FirstOrder)> {
    let orbitals = Orbitals::of(state)?;
    let reference = Reference::new(state, &orbitals, config)?;
    let transitions = vertical_transitions(&reference, torus)?;
    let directions = reference.directions(state, &AXES, 1, true)?;
    let first = reference.first_order(&directions)?;
    let statics = StaticProblem::new(state, &reference, torus, &transitions, TdSpin::Singlet)?;
    let cell = Cell::new(state, torus)?;
    let operators = &reference.operators;
    let s = operators.overlap;
    let filling = reference.channels[0].filling;
    let nao = cell.nao;
    let separations = AXES.map(|axis| operators.bonds.along(axis, axis, 1).first().clone());
    let commutators = separations.each_ref().map(|d| hadamard(s, d));
    let intrinsic = intrinsic_dipoles(state, torus)?;
    let frames = (0..reference.channels.len())
        .map(|spin| {
            Frame::new(
                &reference,
                spin,
                &first.density[spin],
                &intrinsic,
                &separations,
                &commutators,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let base: Vec<Matrix> = reference
        .channels
        .iter()
        .map(|channel| channel.density.clone())
        .collect();
    let interaction = Interaction::new(&cell, &base)?;
    let maps = Moments::new(&cell, &reference, torus)?;

    struct Image {
        moments: [Vec<f64>; 4],
        velocity: [Vec<f64>; 3],
        displacement: [Vec<f64>; 3],
        even: [Vec<f64>; 3],
        odd: [Vec<f64>; 3],
    }
    let three = |make: &dyn Fn(usize) -> Result<Vec<f64>>| -> Result<[Vec<f64>; 3]> {
        Ok([make(0)?, make(1)?, make(2)?])
    };
    let images = transitions
        .par_iter()
        .map(|transition| -> Result<Image> {
            let r = &transition.matrix;
            let frame = &frames[transition.spin];
            let even = sum(&[(1.0, r), (1.0, &r.transpose())])?;
            let odd = antisymmetric(r)?;
            let rs = r.mul(s)?;
            let sr = s.mul(r)?;
            Ok(Image {
                moments: maps.of(
                    &cell,
                    &home(&even.scaled((0.5 * filling).sqrt()), nao),
                    transition.spin,
                ),
                velocity: three(&|b| {
                    let v = &frame.velocity[b];
                    Ok(home(&sum(&[(0.5, &v.mul(&rs)?), (0.5, &sr.mul(v)?)])?, nao))
                })?,
                displacement: three(&|b| {
                    Ok(home(&frame.displacement(r, b, &commutators[b])?, nao))
                })?,
                even: three(&|b| {
                    let image = operators.exchange_first_moment(&even, false, &commutators[b])?;
                    Ok(home(&image.scaled(filling), nao))
                })?,
                odd: three(&|b| {
                    let image = operators.exchange_first_moment(&odd, true, &commutators[b])?;
                    Ok(home(&image.scaled(filling), nao))
                })?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let cells = torus.cells() as f64;
    let rows = |part: &dyn Fn(&Image) -> &Vec<f64>| -> Vec<Vec<f64>> {
        images.iter().map(|image| part(image).clone()).collect()
    };
    let densities = &statics.densities;
    let moments = stack(rows(&|x| &x.moments[0]))?;
    let potentials = moments.mul(&interaction.plain)?;
    let mut gap_moment = Vec::with_capacity(3);
    let mut even_moment = Vec::with_capacity(3);
    let mut odd_moment = Vec::with_capacity(3);
    for b in 0..3 {
        let gap = statics.contract(densities, rows(&|x| &x.velocity[b]), true)?;
        let displaced = stack(rows(&|x| &x.displacement[b]))?;
        // `⟨δρ[X], K ρ[Y]⟩` for the channel of `X`.
        let even_change = statics.contract_kernel(&displaced, |channel| {
            statics
                .images
                .iter()
                .map(|image| image.even[channel].clone())
                .collect()
        })?;
        let odd_change = statics.contract(
            &displaced,
            statics
                .images
                .iter()
                .map(|image| image.odd.clone())
                .collect(),
            true,
        )?;
        let mut even = statics.contract(densities, rows(&|x| &x.even[b]), true)?;
        even.add_assign(&gap)?;
        even.add_scaled_assign(&antisymmetric(&even_change)?, -1.0)?;
        let coupling = potentials.mul_transpose(&stack(rows(&|x| &x.moments[b + 1]))?)?;
        even.add_scaled_assign(&antisymmetric(&coupling)?, cells)?;
        let spread = moments
            .mul(&interaction.weighted[b])?
            .mul_transpose(&moments)?;
        even.add_scaled_assign(&spread, cells)?;
        let mut odd = statics.contract(densities, rows(&|x| &x.odd[b]), true)?;
        odd.add_assign(&gap)?;
        odd.add_scaled_assign(&antisymmetric(&odd_change)?, -1.0)?;
        gap_moment.push(gap);
        even_moment.push(even);
        odd_moment.push(odd);
    }
    let n = transitions.len();
    let mut electric = Matrix::zeros(3, n);
    let mut bond = Matrix::zeros(3, n);
    for (p, transition) in transitions.iter().enumerate() {
        let frame = &frames[transition.spin];
        let density = &densities.data()[p * densities.ncols()..][..densities.ncols()];
        let project = |matrix: &Matrix| -> f64 {
            cells
                * density
                    .iter()
                    .zip(matrix.data())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
        };
        for a in 0..3 {
            electric[(a, p)] = project(&frame.electric[a]);
            bond[(a, p)] = project(&frame.bond[a]);
        }
    }
    let array = |parts: Vec<Matrix>| <[Matrix; 3]>::try_from(parts).expect("three axes");
    Ok((
        Problem {
            statics,
            gap_moment: array(gap_moment),
            even_moment: array(even_moment),
            odd_moment: array(odd_moment),
            electric,
            bond,
        },
        first,
    ))
}

/// `ε_abc x_a y_b z_c` over `a` and `c`, by `b`: `z × x`.
fn cross(z: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|b| {
        let (c, a) = ((b + 1) % 3, (b + 2) % 3);
        z[c] * x[a] - z[a] * x[c]
    })
}

/// Excitations with their amplitudes `Z`, `D`, normalized to `Z·D = 1`.
struct Roots {
    energy: Vec<f64>,
    /// `Z` in columns.
    amplitudes: Matrix,
    /// `e_nm` and `o_nm` along the three axes.
    even_moment: [Matrix; 3],
    odd_moment: [Matrix; 3],
    residual: f64,
}

impl Problem {
    fn random_phase(&self) -> Result<Roots> {
        let (even, odd) = (&self.statics.even, &self.statics.odd);
        let n = even.nrows();
        let identity = Matrix::identity(n);
        let stability = generalized_symmetric_eigen(odd, &identity)?;
        if stability.values[0] <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "London ECD odd-sector matrix must be positive, got lowest eigenvalue {:.6e}",
                stability.values[0]
            )));
        }
        let mut scaled = stability.vectors.clone();
        for row in 0..n {
            for (col, value) in stability.values.iter().enumerate() {
                scaled[(row, col)] *= value.sqrt();
            }
        }
        let root = scaled.mul_transpose(&stability.vectors)?;
        let solution = generalized_symmetric_eigen(&chain(&[&root, even, &root])?, &identity)?;
        if solution.values[0] <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "London ECD RPA instability: smallest omega² = {:.6e}",
                solution.values[0]
            )));
        }
        let energy: Vec<f64> = solution.values.iter().map(|value| value.sqrt()).collect();
        let mut z = root.mul(&solution.vectors)?;
        for row in 0..n {
            for (col, omega) in energy.iter().enumerate() {
                z[(row, col)] /= omega.sqrt();
            }
        }
        let mut d = even.mul(&z)?;
        for row in 0..n {
            for (col, omega) in energy.iter().enumerate() {
                d[(row, col)] /= omega;
            }
        }
        let image = odd.mul(&d)?;
        let mut residual = 0.0_f64;
        for (col, omega) in energy.iter().enumerate() {
            let (mut defect, mut norm) = (0.0, 0.0);
            for row in 0..n {
                defect += (image[(row, col)] - omega * z[(row, col)]).powi(2);
                norm += z[(row, col)].powi(2) + d[(row, col)].powi(2);
            }
            residual = residual.max((defect / norm).sqrt());
        }
        let project = |amplitudes: &Matrix, moment: &[Matrix; 3]| -> Result<[Matrix; 3]> {
            let left = amplitudes.transpose();
            Ok([
                chain(&[&left, &moment[0], amplitudes])?,
                chain(&[&left, &moment[1], amplitudes])?,
                chain(&[&left, &moment[2], amplitudes])?,
            ])
        };
        Ok(Roots {
            even_moment: project(&z, &self.even_moment)?,
            odd_moment: project(&d, &self.odd_moment)?,
            energy,
            amplitudes: z,
            residual,
        })
    }

    /// The Tamm–Dancoff matrix is the mean of the two sectors, of the even
    /// one and the orbital part without the antisymmetric exchange.
    fn tamm_dancoff(&self, antisymmetric_exchange: bool) -> Result<Roots> {
        let (other, moment) = if antisymmetric_exchange {
            (&self.statics.odd, &self.odd_moment)
        } else {
            (&self.statics.gaps, &self.gap_moment)
        };
        let matrix = sum(&[(0.5, &self.statics.even), (0.5, other)])?;
        let solution = generalized_symmetric_eigen(&matrix, &Matrix::identity(matrix.nrows()))?;
        if solution.values[0] <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "London ECD TDA instability: lowest excitation = {:.6e}",
                solution.values[0]
            )));
        }
        let x = solution.vectors;
        let image = matrix.mul(&x)?;
        let mut residual = 0.0_f64;
        for (col, omega) in solution.values.iter().enumerate() {
            let defect: f64 = (0..x.nrows())
                .map(|row| (image[(row, col)] - omega * x[(row, col)]).powi(2))
                .sum();
            residual = residual.max(defect.sqrt());
        }
        let left = x.transpose();
        let mean = |b: usize| -> Result<Matrix> {
            chain(&[
                &left,
                &sum(&[(0.5, &self.even_moment[b]), (0.5, &moment[b])])?,
                &x,
            ])
        };
        let moment = [mean(0)?, mean(1)?, mean(2)?];
        Ok(Roots {
            energy: solution.values,
            even_moment: moment.clone(),
            odd_moment: moment,
            amplitudes: x,
            residual,
        })
    }

    /// The lowest lines, for one cell of `cells`.
    fn lines(&self, roots: &Roots, filling: f64, cells: usize, count: usize) -> Vec<GiaoEcdState> {
        let n = roots.energy.len();
        // Moments per square root of the number of cells.
        let scale = (filling / cells as f64).sqrt();
        let project = |matrix: &Matrix, root: usize| -> [f64; 3] {
            std::array::from_fn(|a| {
                scale
                    * (0..n)
                        .map(|p| matrix[(a, p)] * roots.amplitudes[(p, root)])
                        .sum::<f64>()
            })
        };
        let dipoles: Vec<[f64; 3]> = (0..n).map(|root| project(&self.electric, root)).collect();
        let half = 0.5 / SPEED_OF_LIGHT_AU;
        // Roots of one level agree to rounding.
        let level = 128.0 * f64::EPSILON * n as f64 * roots.energy[n - 1].max(1.0);
        (0..count.min(n))
            .map(|line| {
                let omega = roots.energy[line];
                let mut vertex = project(&self.bond, line).map(|value| -omega * value);
                let mut derivative = 0.0;
                for (other, &energy) in roots.energy.iter().enumerate() {
                    if other == line {
                        continue;
                    }
                    let even: [f64; 3] =
                        std::array::from_fn(|b| roots.even_moment[b][(line, other)]);
                    let odd: [f64; 3] = std::array::from_fn(|b| roots.odd_moment[b][(line, other)]);
                    let weight: [f64; 3] = if (energy - omega).abs() <= level {
                        // The pair shares the finite part; the rest is the
                        // derivative of the line shape.
                        let mixed = cross(dipoles[other], dipoles[line]);
                        for b in 0..3 {
                            derivative += 0.25 * half * omega * mixed[b] * (even[b] + odd[b]);
                        }
                        odd.map(|value| 0.5 * value)
                    } else {
                        let gap = (omega - energy) * (omega + energy);
                        std::array::from_fn(|b| omega * (omega * odd[b] + energy * even[b]) / gap)
                    };
                    // `Σ_bc ε_abc weight_b d_c`.
                    for a in 0..3 {
                        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                        vertex[a] +=
                            half * (weight[b] * dipoles[other][c] - weight[c] * dipoles[other][b]);
                    }
                }
                let mut state = GiaoEcdState::new(omega, dipoles[line], vertex);
                state.rotatory_derivative = derivative;
                state
            })
            .collect()
    }
}

/// Rotatory strengths of the whole torus or of a molecule.
fn spectrum(
    state: &GeneratedScfState,
    td: &TdOptions,
    config: &ResponseSolverConfig,
    torus: &Torus,
) -> Result<GiaoEcdSpectrum> {
    if td.spin == TdSpin::Triplet {
        return triplets(state, td, config, torus);
    }
    let (problem, first) = problem(state, config, torus)?;
    let roots = match td.method {
        TdMethod::Rpa => problem.random_phase()?,
        TdMethod::Tda => problem.tamm_dancoff(td.include_antisym_exchange)?,
    };
    let filling = if state.unrestricted_scf.is_some() {
        1.0
    } else {
        2.0
    };
    let max_residual = first.residual.max(roots.residual);
    Ok(GiaoEcdSpectrum {
        reference: if state.unrestricted_scf.is_some() {
            "collinear spin-conserving"
        } else {
            "singlet"
        },
        method: td.method,
        phase_model: "pair-midpoint",
        states: problem.lines(&roots, filling, torus.cells(), td.n_states),
        converged: first.converged && roots.residual <= td.tolerance,
        max_residual,
        excitation_space_dim: roots.energy.len(),
        warnings: first.warnings,
    })
}

/// Triplet roots of a closed shell. Neither the position nor the orbital
/// field acts on spin, so every moment vanishes.
fn triplets(
    state: &GeneratedScfState,
    td: &TdOptions,
    config: &ResponseSolverConfig,
    torus: &Torus,
) -> Result<GiaoEcdSpectrum> {
    let orbitals = Orbitals::of(state)?;
    let reference = Reference::new(state, &orbitals, config)?;
    let transitions = vertical_transitions(&reference, torus)?;
    let statics = StaticProblem::new(state, &reference, torus, &transitions, TdSpin::Triplet)?;
    let n = transitions.len();
    let zeros = || [(); 3].map(|_| Matrix::zeros(n, n));
    let problem = Problem {
        statics,
        gap_moment: zeros(),
        even_moment: zeros(),
        odd_moment: zeros(),
        electric: Matrix::zeros(3, n),
        bond: Matrix::zeros(3, n),
    };
    let roots = match td.method {
        TdMethod::Rpa => problem.random_phase()?,
        TdMethod::Tda => problem.tamm_dancoff(td.include_antisym_exchange)?,
    };
    Ok(GiaoEcdSpectrum {
        reference: "triplet",
        method: td.method,
        phase_model: "pair-midpoint",
        states: problem.lines(&roots, 2.0, torus.cells(), td.n_states),
        converged: roots.residual <= td.tolerance,
        max_residual: roots.residual,
        excitation_space_dim: n,
        warnings: vec![
            "MODEL [london-ecd] triplet roots: r and L do not act on spin, so every moment and \
             rotatory strength is an exact spin-selection zero"
                .into(),
        ],
    })
}

/// Rotatory strengths of the vertical excitations of a periodic insulator,
/// per primitive cell and averaged over the orientations of the crystal. The
/// excitations are those of the SCF mesh at zero crystal momentum, without
/// the macroscopic electric field of a longitudinal wave.
pub(in crate::magnetic) fn cell_rotatory_strengths(
    state: &GeneratedScfState,
    td: &TdOptions,
) -> Result<GiaoEcdSpectrum> {
    let (_, torus) = torus_of(state)?;
    let config = ResponseSolverConfig {
        tolerance: td.tolerance.min(ResponseSolverConfig::default().tolerance),
        ..ResponseSolverConfig::default()
    };
    let mut out = spectrum(state, td, &config, &torus)?;
    out.warnings.insert(
        0,
        format!(
            "MODEL [london-ecd] vertical excitations of a periodic insulator on the SCF mesh, \
             with the pair-midpoint London phase in bond vectors. {}. Strengths are orientational \
             averages per primitive cell. The magnetic vertex is that of an excitation centred at \
             the origin. Converge the spectrum with the k mesh. [experimental]",
            crate::magnetic::giao::MagneticModel::LondonPhasePlusTmag.declaration()
        ),
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::{GxtbCalculator, ParameterStore};

    fn state(rows: &[(u8, [f64; 3])], multiplicity: u8) -> GeneratedScfState {
        let atoms = rows
            .iter()
            .map(|&(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect();
        let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity).unwrap();
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1e-13;
        options.scf.density_tolerance = 1e-11;
        options.scf.residual_tolerance = 1e-11;
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
            .generate_scf_state(&molecule, options)
            .unwrap()
    }

    const PEROXIDE: [(u8, [f64; 3]); 4] = [
        (8, [0.02, 1.38, -0.11]),
        (8, [-0.03, -1.37, -0.09]),
        (1, [1.62, 1.71, 0.72]),
        (1, [-1.35, -1.72, 1.05]),
    ];

    const AMINYL: [(u8, [f64; 3]); 4] = [
        (7, [0.0, 0.05, 0.1]),
        (8, [2.6, -0.1, 0.2]),
        (1, [-0.8, 1.6, 0.7]),
        (1, [3.3, 0.9, -1.3]),
    ];

    /// The commutators with the mean position, written with bond vectors,
    /// against explicit products with the position matrix of a molecule.
    #[test]
    fn the_bond_form_equals_the_position_commutators_of_a_molecule() {
        let mut worst = 0.0_f64;
        for (name, rows, multiplicity) in [("H2O2", &PEROXIDE, 1), ("HNOH", &AMINYL, 2)] {
            let state = state(rows, multiplicity);
            let torus = Torus::new([1; 3]).unwrap();
            let config = ResponseSolverConfig {
                tolerance: 1e-11,
                ..ResponseSolverConfig::default()
            };
            let orbitals = Orbitals::of(&state).unwrap();
            let reference = Reference::new(&state, &orbitals, &config).unwrap();
            let transitions = vertical_transitions(&reference, &torus).unwrap();
            let (problem, _) = problem(&state, &config, &torus).unwrap();
            let s = reference.operators.overlap;
            for b in 0..3 {
                let centres: Vec<f64> = state
                    .scc_potential
                    .shells
                    .iter()
                    .flat_map(|shell| std::iter::repeat_n(shell.center[b], shell.ao_count))
                    .collect();
                let mut position = s.clone();
                for i in 0..centres.len() {
                    for j in 0..centres.len() {
                        position[(i, j)] *= 0.5 * (centres[i] + centres[j]);
                    }
                }
                let images = transitions
                    .iter()
                    .map(|transition| {
                        let r = &transition.matrix;
                        sum(&[
                            (0.5, &chain(&[&position, r, s]).unwrap()),
                            (0.5, &chain(&[s, r, &position]).unwrap()),
                        ])
                        .unwrap()
                        .data()
                        .to_vec()
                    })
                    .collect();
                let statics = &problem.statics;
                let mean = statics.contract(&statics.densities, images, true).unwrap();
                for (label, matrix, moment) in [
                    ("gap", &statics.gaps, &problem.gap_moment[b]),
                    ("even", &statics.even, &problem.even_moment[b]),
                    ("odd", &statics.odd, &problem.odd_moment[b]),
                ] {
                    let explicit = matrix
                        .mul(&mean)
                        .unwrap()
                        .sub(&mean.mul(matrix).unwrap())
                        .unwrap();
                    let error = explicit.sub(moment).unwrap().max_abs();
                    println!(
                        "{name} axis {b} {label}: {error:.2e} of {:.2e}",
                        explicit.max_abs()
                    );
                    worst = worst.max(error);
                }
            }
        }
        assert!(worst < 1e-9);
    }

    /// The moments and their interaction reproduce the symmetric kernel, and
    /// each part of its commutator with the mean position.
    #[test]
    fn the_moments_reproduce_the_symmetric_kernel() {
        for (name, rows, multiplicity) in [("H2O2", &PEROXIDE, 1), ("HNOH", &AMINYL, 2)] {
            let state = state(rows, multiplicity);
            let torus = Torus::new([1; 3]).unwrap();
            let config = ResponseSolverConfig::default();
            let orbitals = Orbitals::of(&state).unwrap();
            let reference = Reference::new(&state, &orbitals, &config).unwrap();
            let operators = &reference.operators;
            let transitions = vertical_transitions(&reference, &torus).unwrap();
            let statics =
                StaticProblem::new(&state, &reference, &torus, &transitions, TdSpin::Singlet)
                    .unwrap();
            let cell = Cell::new(&state, &torus).unwrap();
            let base: Vec<Matrix> = reference
                .channels
                .iter()
                .map(|channel| channel.density.clone())
                .collect();
            let interaction = Interaction::new(&cell, &base).unwrap();
            let maps = Moments::new(&cell, &reference, &torus).unwrap();
            let filling = reference.channels[0].filling;
            let scale = (0.5 * filling).sqrt();
            let symmetric = |r: &Matrix| sum(&[(1.0, r), (1.0, &r.transpose())]).unwrap();
            let moments: Vec<[Vec<f64>; 4]> = transitions
                .iter()
                .map(|t| maps.of(&cell, symmetric(&t.matrix).scaled(scale).data(), t.spin))
                .collect();
            let plain = stack(moments.iter().map(|m| m[0].clone()).collect()).unwrap();
            let exchange = transitions
                .iter()
                .map(|t| {
                    let density =
                        super::super::star::Series::constant(symmetric(&t.matrix).scaled(filling));
                    let w = operators.bonds.along(AXES[0], AXES[1], 1);
                    let mut image = operators.exchange_fock(&density, &w, 0).unwrap().unwrap();
                    image.take(0, state.ao_count).data().to_vec()
                })
                .collect();
            let mut rebuilt = statics
                .contract(&statics.densities, exchange, true)
                .unwrap();
            rebuilt.add_assign(&statics.gaps).unwrap();
            let pairs = plain
                .mul(&interaction.plain)
                .unwrap()
                .mul_transpose(&plain)
                .unwrap();
            rebuilt.add_assign(&pairs).unwrap();
            let error = rebuilt.sub(&statics.even).unwrap().max_abs();
            println!("{name}: symmetric kernel {error:.2e}");

            let s = operators.overlap;
            let blocks = [
                ("charge", 0, cell.shells),
                ("spin", cell.shells, 2 * cell.shells),
                ("exchange", 0, 3 * cell.shells),
                ("multipole", 3 * cell.shells, cell.moments()),
            ];
            let separations = AXES.map(|axis| operators.bonds.along(axis, axis, 1).first().clone());
            let commutators = separations.each_ref().map(|d| hadamard(s, d));
            let nothing = [(); 3].map(|_| Matrix::zeros(state.ao_count, state.ao_count));
            let frames: Vec<Frame> = (0..reference.channels.len())
                .map(|spin| {
                    Frame::new(
                        &reference,
                        spin,
                        &nothing,
                        &nothing,
                        &separations,
                        &commutators,
                    )
                    .unwrap()
                })
                .collect();
            let mut worst = error;
            for b in 0..3 {
                let position = {
                    let centres: Vec<f64> = state
                        .scc_potential
                        .shells
                        .iter()
                        .flat_map(|shell| std::iter::repeat_n(shell.center[b], shell.ao_count))
                        .collect();
                    let mut out = s.clone();
                    for i in 0..centres.len() {
                        for j in 0..centres.len() {
                            out[(i, j)] *= 0.5 * (centres[i] + centres[j]);
                        }
                    }
                    out
                };
                let images = transitions
                    .iter()
                    .map(|t| {
                        sum(&[
                            (0.5, &chain(&[&position, &t.matrix, s]).unwrap()),
                            (0.5, &chain(&[s, &t.matrix, &position]).unwrap()),
                        ])
                        .unwrap()
                        .data()
                        .to_vec()
                    })
                    .collect();
                let mean = statics.contract(&statics.densities, images, true).unwrap();
                let first = stack(moments.iter().map(|m| m[b + 1].clone()).collect()).unwrap();
                let displaced = stack(
                    transitions
                        .iter()
                        .map(|t| {
                            let change = frames[t.spin]
                                .displacement(&t.matrix, b, &commutators[b])
                                .unwrap();
                            maps.of(&cell, symmetric(&change).scaled(scale).data(), t.spin)[0]
                                .clone()
                        })
                        .collect(),
                )
                .unwrap();
                for (label, from, to) in blocks {
                    let cut = |matrix: &Matrix| {
                        let mut out = Matrix::zeros(matrix.nrows(), matrix.ncols());
                        for i in from..to {
                            for j in from..to {
                                let charges = i < cell.shells && j < cell.shells;
                                if label != "exchange" || !charges {
                                    out[(i, j)] = matrix[(i, j)];
                                }
                            }
                        }
                        out
                    };
                    let (k0, k1) = (cut(&interaction.plain), cut(&interaction.weighted[b]));
                    let left = plain.mul(&k0).unwrap();
                    let block = left.mul_transpose(&plain).unwrap();
                    let explicit = sum(&[
                        (1.0, &block.mul(&mean).unwrap()),
                        (-1.0, &mean.mul(&block).unwrap()),
                    ])
                    .unwrap();
                    let moving = sum(&[(1.0, &first), (1.0, &displaced)]).unwrap();
                    let mut bond = antisymmetric(&left.mul_transpose(&moving).unwrap()).unwrap();
                    bond.add_assign(&plain.mul(&k1).unwrap().mul_transpose(&plain).unwrap())
                        .unwrap();
                    let error = explicit.sub(&bond).unwrap().max_abs();
                    println!(
                        "{name} axis {b} {label}: {error:.2e} of {:.2e}",
                        explicit.max_abs()
                    );
                    worst = worst.max(error);
                }
            }
            assert!(worst < 1e-9);
        }
    }

    /// Bond vectors of a molecule are additive, so the periodic formulation
    /// must reproduce its rotatory strengths.
    #[test]
    fn a_molecule_reproduces_the_london_rotatory_strengths() {
        for (name, rows, multiplicity) in [("H2O2", &PEROXIDE, 1), ("HNOH", &AMINYL, 2)] {
            let mut state = state(rows, multiplicity);
            for (method, include_antisym_exchange) in [
                (TdMethod::Rpa, false),
                (TdMethod::Tda, false),
                (TdMethod::Tda, true),
            ] {
                let td = TdOptions {
                    n_states: 8,
                    method,
                    include_antisym_exchange,
                    tolerance: 1e-9,
                    ..TdOptions::default()
                };
                let config = ResponseSolverConfig {
                    tolerance: 1e-11,
                    ..ResponseSolverConfig::default()
                };
                let star = spectrum(&state, &td, &config, &Torus::new([1; 3]).unwrap()).unwrap();
                let london = crate::magnetic::ecd::td_ecd_giao_from_state(&mut state, &td).unwrap();
                let mut errors = [0.0_f64; 3];
                let mut scale = 0.0_f64;
                for (a, b) in star.states.iter().zip(&london.states) {
                    println!(
                        "{name} {method:?} {:.6} {:.6e} {:.6e}",
                        b.omega, a.rotatory_length_giao, b.rotatory_length_giao
                    );
                    errors[0] = errors[0].max((a.omega - b.omega).abs());
                    errors[1] =
                        errors[1].max((a.oscillator_strength - b.oscillator_strength).abs());
                    errors[2] =
                        errors[2].max((a.rotatory_length_giao - b.rotatory_length_giao).abs());
                    scale = scale.max(b.rotatory_length_giao.abs());
                }
                println!("{name} {method:?} {include_antisym_exchange}: {errors:?} of {scale:.3e}");
                assert!(errors[0] < 1e-10 && errors[1] < 1e-9 && errors[2] < 1e-8 * scale);
            }
        }
    }
}
