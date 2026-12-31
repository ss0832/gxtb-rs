// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Magnetic circular dichroism of a crystal.
//!
//! A vertical excitation of a crystal has a transition density that repeats
//! with the lattice. Written in the bond gauge of [`super::star`], it is an
//! element of the star algebra. For a constant matrix `Z = C_v X C_o†`, with
//! `D = P/f`,
//!
//! ```text
//!   ρ[X] = (1 − D⋆S) ⋆ Z ⋆ (S⋆D)
//! ```
//!
//! lies in the occupied–virtual space of the field-dependent reference at
//! every field. The excitation matrices are
//!
//! ```text
//!   A[X,Y] = Tr ρ[X]† ⋆ (F⋆ρ[Y]⋆S − S⋆ρ[Y]⋆F + K[f ρ[Y]])
//!   B[X,Y] = Tr ρ[X]† ⋆ K[f ρ[Y]†]
//!   N[X,Y] = Tr ρ[X]† ⋆ S ⋆ ρ[Y] ⋆ S.
//! ```
//!
//! Their first field derivatives, orthonormalized with `N`, are those of a
//! molecule in every algebraic step, so the band coefficients follow from the
//! molecular expressions.
//!
//! The position operator enters through commutators only. With
//! `[r, O]_μν = (R_μ − R_ν) O_μν` and the intrinsic dipole `m` of an orbital
//! pair about its midpoint,
//!
//! ```text
//!   ⟨X|r|0⟩ = Tr ρ[X]† ⋆ ( ½[r, S⋆D]⋆S + ½ S⋆[r, D]⋆S + m ).
//! ```

use faer::{Mat, c64};
use rayon::prelude::*;

use super::fourth::charge_derivative;
use super::gaussian_moment::GaussianMomentImages;
use super::star::{PlaneWeights, Series, hadamard, star};
use super::uniform_field::{Orbitals, Reference, torus_of};
use crate::dfpt::phased::Torus;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::KernelSectors;
use crate::integrals::{GeneratedScfState, periodic_band_cutoff};
use crate::magnetic::giao::MagneticModel;
use crate::magnetic::hypermagnetizability::kernel;
use crate::magnetic::mcd::McdSpectrum;
use crate::magnetic::mcd::london_tda::dark_lines;
use crate::magnetic::mcd::london_tda::rpa::{ParityMatrices, bands, rpa_roots};
use crate::magnetic::scf_complex::exchange_inputs;
use crate::matrix::Matrix;
use crate::periodic::complex::{generalized_hermitian_eigen, unit_phase};
use crate::response::kernel::apply_triplet_kernel;
use crate::response::{ResponseSolverConfig, TdMethod, TdOptions, TdSpin};
use crate::scf::generalized_symmetric_eigen;

const AXES: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// One real, normalized, lattice-periodic occupied–virtual matrix `Z`.
pub(super) struct Transition {
    pub(super) spin: usize,
    pub(super) matrix: Matrix,
}

/// The block of a lattice-periodic matrix that starts in the home cell, as a
/// row vector.
pub(super) fn home(matrix: &Matrix, nao: usize) -> Vec<f64> {
    matrix.data()[..nao * matrix.ncols()].to_vec()
}

pub(super) fn stack(rows: Vec<Vec<f64>>) -> Result<Matrix> {
    let columns = rows.first().map_or(0, Vec::len);
    Matrix::from_vec(rows.len(), columns, rows.concat())
}

/// The vertical transitions of the torus: `(k, v, c)` pairs at one momentum,
/// combined with their time-reversed partners into real matrices.
pub(super) fn vertical_transitions(
    reference: &Reference<'_>,
    torus: &Torus,
) -> Result<Vec<Transition>> {
    let overlap = reference.operators.overlap;
    let cells = torus.cells();
    let nao = overlap.nrows() / cells;
    let n = overlap.nrows();
    let factors = torus.factors();
    let phase = |momentum: usize, cell: usize| {
        let (k, t) = (torus.indices(momentum), torus.indices(cell));
        // Exact integers keep the phases of equal cells identical.
        let turns: f64 = (0..3)
            .map(|a| ((k[a] * t[a]) % factors[a]) as f64 / factors[a] as f64)
            .sum();
        unit_phase(std::f64::consts::TAU * turns.fract())
    };
    let fold = |matrix: &Matrix, momentum: usize| {
        let mut out = Mat::<c64>::zeros(nao, nao);
        for cell in 0..cells {
            let factor = phase(momentum, cell);
            for i in 0..nao {
                for j in 0..nao {
                    out[(i, j)] += factor * matrix[(i, cell * nao + j)];
                }
            }
        }
        out
    };
    let mut transitions = Vec::new();
    for (spin, channel) in reference.channels.iter().enumerate() {
        let electrons = channel.propagator.occupied_indices().len();
        if electrons % cells != 0 {
            return Err(GxtbError::InvalidInput(
                "the vertical excitations of a crystal need the same number of occupied bands at \
                 every momentum"
                    .into(),
            ));
        }
        let bands = electrons / cells;
        let (mut top, mut bottom) = (f64::NEG_INFINITY, f64::INFINITY);
        for momentum in 0..cells {
            let partner = torus.negate(momentum);
            if partner < momentum {
                continue;
            }
            let hamiltonian = fold(channel.fock, momentum);
            let metric = fold(overlap, momentum);
            let (values, vectors) = if partner == momentum {
                let real = |m: &Mat<c64>| {
                    let mut out = Matrix::zeros(nao, nao);
                    for i in 0..nao {
                        for j in 0..nao {
                            out[(i, j)] = 0.5 * (m[(i, j)].re + m[(j, i)].re);
                        }
                    }
                    out
                };
                let eigen = generalized_symmetric_eigen(&real(&hamiltonian), &real(&metric))?;
                let vectors = Mat::from_fn(nao, nao, |i, j| c64::new(eigen.vectors[(i, j)], 0.0));
                (eigen.values, vectors)
            } else {
                let eigen = generalized_hermitian_eigen(&hamiltonian, &metric)?;
                (eigen.values, eigen.vectors)
            };
            if bands > 0 {
                top = top.max(values[bands - 1]);
            }
            if bands < nao {
                bottom = bottom.min(values[bands]);
            }
            for i in 0..bands {
                for a in bands..nao {
                    let element = |mu: usize, nu: usize| {
                        let cell = torus.sub(nu / nao, mu / nao);
                        vectors[(mu % nao, a)]
                            * vectors[(nu % nao, i)].conj()
                            * phase(momentum, cell).conj()
                            / cells as f64
                    };
                    let mut push = |scale: f64, imaginary: bool| {
                        let mut matrix = Matrix::zeros(n, n);
                        for mu in 0..n {
                            for nu in 0..n {
                                let value = element(mu, nu);
                                matrix[(mu, nu)] =
                                    scale * if imaginary { value.im } else { value.re };
                            }
                        }
                        transitions.push(Transition { spin, matrix });
                    };
                    if partner == momentum {
                        push(1.0, false);
                    } else {
                        push(std::f64::consts::SQRT_2, false);
                        push(std::f64::consts::SQRT_2, true);
                    }
                }
            }
        }
        if bottom - top <= ResponseSolverConfig::default().min_denominator {
            return Err(GxtbError::InvalidInput(format!(
                "the excitation spectrum needs a resolved gap; found {:.6e} hartree",
                bottom - top
            )));
        }
    }
    if transitions.is_empty() {
        return Err(GxtbError::InvalidInput(
            "the excitation spectrum needs occupied and empty orbitals".into(),
        ));
    }
    Ok(transitions)
}

/// The dipoles of the orbital pairs about their midpoints, on the torus.
pub(super) fn intrinsic_dipoles(state: &GeneratedScfState, torus: &Torus) -> Result<[Matrix; 3]> {
    let shells = &state.scc_potential.shells;
    let nao = state.ao_count / torus.cells();
    let home = &shells[..shells.partition_point(|shell| shell.ao_offset < nao)];
    let images: Vec<([i32; 3], [f64; 3])> = if state.scc_potential.molecule.cell().is_some() {
        let (lattice, _) = torus_of(state)?;
        let centres: Vec<[f64; 3]> = home.iter().map(|shell| shell.center).collect();
        crate::periodic::lattice_translations_within(
            &lattice,
            periodic_band_cutoff(home),
            crate::periodic::neighbors::pair_margin_positions(&lattice, &centres),
        )?
        .iter()
        .map(|image| (image.n, image.translation))
        .collect()
    } else {
        vec![([0; 3], [0.0; 3])]
    };
    let translations: Vec<[f64; 3]> = images.iter().map(|image| image.1).collect();
    let no_overlap = vec![Matrix::zeros(nao, nao); images.len()];
    let moments = GaussianMomentImages::from_unfolded_metric(home, &translations, &no_overlap)?;
    let factors = torus.factors();
    let mut out = [(); 3].map(|_| Matrix::zeros(state.ao_count, state.ao_count));
    for (matrix, blocks) in out.iter_mut().zip(&moments.position) {
        for ((index, _), block) in images.iter().zip(blocks) {
            let cell = torus.index(std::array::from_fn(|axis| {
                i64::from(index[axis]).rem_euclid(factors[axis] as i64) as usize
            }));
            for left in 0..torus.cells() {
                let right = torus.add(left, cell);
                for i in 0..nao {
                    for j in 0..nao {
                        matrix[(left * nao + i, right * nao + j)] += block[(i, j)];
                    }
                }
            }
        }
    }
    Ok(out)
}

/// What one field direction contributes, by spin channel.
struct Field<'a> {
    weights: &'a PlaneWeights,
    density: Vec<Series>,
    fock: Vec<Series>,
    /// `D⋆S` and `S⋆D`.
    occupied: Vec<[Series; 2]>,
}

/// First-order home blocks that belong to one transition.
struct Images {
    /// `ρ₁`.
    density: Vec<f64>,
    /// `(F⋆ρ⋆S − S⋆ρ⋆F)₁` in the channel of the transition.
    fock: Vec<f64>,
    /// `(S⋆ρ⋆S)₁`.
    metric: Vec<f64>,
    /// The first-order exchange image, by responding channel.
    exchange: Vec<Vec<f64>>,
}

fn product(a: &Series, b: &Series, c: &Series, w: &PlaneWeights) -> Result<Series> {
    star(&star(a, w, b, w, 1)?, w, c, w, 1)
}

/// The images of one transition density without a field, home blocks.
pub(super) struct StaticImage {
    /// `FρS − SρF` in the channel of the transition.
    orbital: Vec<f64>,
    /// `K[f(ρ + ρ†)]` by responding channel.
    pub(super) even: Vec<Vec<f64>>,
    /// `K[f(ρ − ρ†)]`.
    pub(super) odd: Vec<f64>,
    /// `SρS`.
    metric: Vec<f64>,
}

/// The field-free excitation problem of a set of transitions.
pub(super) struct StaticProblem {
    cells: usize,
    channels: usize,
    pub(super) spins: Vec<usize>,
    /// Home blocks of the transition densities, one per row.
    pub(super) densities: Matrix,
    pub(super) images: Vec<StaticImage>,
    /// The orbital part of either parity.
    pub(super) gaps: Matrix,
    pub(super) even: Matrix,
    pub(super) odd: Matrix,
}

impl StaticProblem {
    pub(super) fn new(
        state: &GeneratedScfState,
        reference: &Reference<'_>,
        torus: &Torus,
        transitions: &[Transition],
        spin: TdSpin,
    ) -> Result<Self> {
        let operators = &reference.operators;
        let channels = &reference.channels;
        let nao = state.ao_count / torus.cells();
        let ao = state.ao_count;
        let filling = channels[0].filling;
        let base: Vec<Matrix> = channels
            .iter()
            .map(|channel| channel.density.clone())
            .collect();
        let zero = Matrix::zeros(ao, ao);
        // No phase acts on a product of one first-order term.
        let weights = operators.bonds.along(AXES[0], AXES[1], 1);
        let images = transitions
            .par_iter()
            .map_init(
                || state.clone(),
                |work, transition| -> Result<StaticImage> {
                    let r = &transition.matrix;
                    let channel = &channels[transition.spin];
                    let s = operators.overlap;
                    let mut orbital = channel.fock.mul(r)?.mul(s)?;
                    orbital.add_scaled_assign(&s.mul(r)?.mul(channel.fock)?, -1.0)?;
                    let mut even = r.scaled(filling);
                    even.add_scaled_assign(&r.transpose(), filling)?;
                    let mut deltas = vec![zero.clone(); channels.len()];
                    deltas[transition.spin] = even;
                    let options = work.scc_options.clone();
                    let symmetric = match spin {
                        TdSpin::Singlet => {
                            kernel(work, &options, &base, &deltas, KernelSectors::All)?
                        }
                        TdSpin::Triplet => vec![
                            apply_triplet_kernel(
                                &work.electronic_state,
                                &work.scc_potential,
                                &deltas[0],
                            )?
                            .scaled(0.5),
                        ],
                    };
                    let mut odd = r.clone();
                    odd.add_scaled_assign(&r.transpose(), -1.0)?;
                    let mut series = Series::default();
                    series.terms[1] = Some(odd.scaled(filling));
                    let antisymmetric = match operators.exchange_fock(&series, &weights, 1)? {
                        Some(mut image) => image.take(1, ao),
                        None => zero.clone(),
                    };
                    Ok(StaticImage {
                        orbital: home(&orbital, nao),
                        even: symmetric.iter().map(|image| home(image, nao)).collect(),
                        odd: home(&antisymmetric, nao),
                        metric: home(&s.mul(r)?.mul(s)?, nao),
                    })
                },
            )
            .collect::<Result<Vec<_>>>()?;
        let n = transitions.len();
        let mut problem = Self {
            cells: torus.cells(),
            channels: channels.len(),
            spins: transitions.iter().map(|t| t.spin).collect(),
            densities: stack(
                transitions
                    .iter()
                    .map(|transition| home(&transition.matrix, nao))
                    .collect(),
            )?,
            images,
            gaps: Matrix::zeros(n, n),
            even: Matrix::zeros(n, n),
            odd: Matrix::zeros(n, n),
        };
        problem.gaps = problem.contract(&problem.densities, problem.rows(|x| &x.orbital), true)?;
        let mut even = problem.contract_kernel(&problem.densities, |channel| {
            problem.rows(|x| &x.even[channel])
        })?;
        even.add_assign(&problem.gaps)?;
        let mut odd = problem.contract(&problem.densities, problem.rows(|x| &x.odd), true)?;
        odd.add_assign(&problem.gaps)?;
        for (label, matrix) in [("even", &mut even), ("odd", &mut odd)] {
            let asymmetry = matrix.sub(&matrix.transpose())?.max_abs();
            if !asymmetry.is_finite() || asymmetry > 1e-9 * matrix.max_abs().max(1.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "the {label} sector of the periodic excitation problem has the Hermiticity \
                     defect {asymmetry:.6e}"
                )));
            }
            matrix.symmetrize();
        }
        problem.even = even;
        problem.odd = odd;
        Ok(problem)
    }

    fn rows(&self, part: impl Fn(&StaticImage) -> &Vec<f64>) -> Vec<Vec<f64>> {
        self.images
            .iter()
            .map(|image| part(image).clone())
            .collect()
    }

    /// `Σ ρ[X] ∘ image[Y]` over the torus. `same` keeps one spin channel.
    pub(super) fn contract(
        &self,
        left: &Matrix,
        right: Vec<Vec<f64>>,
        same: bool,
    ) -> Result<Matrix> {
        let mut out = left
            .mul_transpose(&stack(right)?)?
            .scaled(self.cells as f64);
        if same {
            for (p, a) in self.spins.iter().enumerate() {
                for (q, b) in self.spins.iter().enumerate() {
                    if a != b {
                        out[(p, q)] = 0.0;
                    }
                }
            }
        }
        Ok(out)
    }

    /// [`Self::contract`] with images that depend on the channel of the row.
    pub(super) fn contract_kernel(
        &self,
        left: &Matrix,
        images: impl Fn(usize) -> Vec<Vec<f64>>,
    ) -> Result<Matrix> {
        let n = self.spins.len();
        let mut out = Matrix::zeros(n, n);
        for channel in 0..self.channels {
            let block = self.contract(left, images(channel), false)?;
            for (p, &spin) in self.spins.iter().enumerate() {
                if spin == channel {
                    for q in 0..n {
                        out[(p, q)] = block[(p, q)];
                    }
                }
            }
        }
        Ok(out)
    }
}

/// The excitation problem of the transitions and its first field derivatives.
struct Problem {
    parity: ParityMatrices,
    /// The orbital part of either parity.
    gaps: Matrix,
    /// The field derivative of the resonant matrix with the symmetric kernel
    /// alone, the default Tamm–Dancoff model of a closed shell.
    symmetric: [Matrix; 3],
    electric: Matrix,
    electric_derivative: [Matrix; 3],
}

fn problem(
    state: &GeneratedScfState,
    reference: &Reference<'_>,
    torus: &Torus,
    transitions: &[Transition],
    fields: &[Field<'_>],
    spin: TdSpin,
) -> Result<Problem> {
    let operators = &reference.operators;
    let channels = &reference.channels;
    let cells = torus.cells();
    let nao = state.ao_count / cells;
    let ao = state.ao_count;
    let filling = channels[0].filling;
    let metric = Series::constant(operators.overlap.clone());
    let coefficients = exchange_inputs(&state.scc_potential, &state.shell_charges);
    let zero = Matrix::zeros(ao, ao);
    let statics = StaticProblem::new(state, reference, torus, transitions, spin)?;
    let densities = &statics.densities;

    let n = transitions.len();
    let mut electric = Matrix::zeros(3, n);
    let mut electric_derivative = [(); 3].map(|_| Matrix::zeros(3, n));
    let mut field_mixing = [(); 3].map(|_| Matrix::zeros(n, n));
    let mut symmetric = [(); 3].map(|_| Matrix::zeros(n, n));
    // Neither the dipole nor the orbital field acts on spin.
    let active = match spin {
        TdSpin::Singlet => fields,
        TdSpin::Triplet => &[],
    };
    let intrinsic = intrinsic_dipoles(state, torus)?;
    let separations: Vec<Matrix> = AXES
        .iter()
        .map(|&axis| operators.bonds.along(axis, axis, 1).first().clone())
        .collect();
    let displaced = |series: &Series, axis: usize| Series {
        terms: std::array::from_fn(|order| {
            series.terms[order]
                .as_ref()
                .map(|term| hadamard(term, &separations[axis]))
        }),
    };

    let root = filling.sqrt();
    for (axis, field) in active.iter().enumerate() {
        let w = field.weights;
        let images = transitions
            .par_iter()
            .map(|transition| -> Result<Images> {
                let spin = transition.spin;
                let [ds, sd] = &field.occupied[spin];
                let right = star(&Series::constant(transition.matrix.clone()), w, sd, w, 1)?;
                let density = Series::default()
                    .add(&right, 1.0)?
                    .add(&star(ds, w, &right, w, 1)?, -1.0)?;
                let fock = &field.fock[spin];
                let mut orbital = product(fock, &density, &metric, w)?
                    .add(&product(&metric, &density, fock, w)?, -1.0)?;
                let mut weight = product(&metric, &density, &metric, w)?;
                // `f(ρ + ρ†)`.
                let mut delta = Series::default()
                    .add(&density, filling)?
                    .add(&density.adjoint(), filling)?;
                let mut exchange = vec![zero.clone(); channels.len()];
                if let Some(mut image) = operators.exchange_fock(&delta, w, 1)? {
                    exchange[spin].add_assign(&image.take(1, ao))?;
                }
                if let Some(inputs) = &coefficients {
                    let charges = crate::scf::mulliken_shell_charges(
                        &vec![0.0; inputs.kq_shell.len()],
                        &delta.take(0, ao),
                        operators.overlap,
                        operators.ao_shell,
                    )?;
                    let inputs = charge_derivative(inputs, &charges);
                    for (image, density) in exchange.iter_mut().zip(&field.density) {
                        let mut term = operators.exchange_fock_with(&inputs, density, w, 1)?;
                        image.add_assign(&term.take(1, ao))?;
                    }
                }
                let mut density = density;
                Ok(Images {
                    density: home(&density.take(1, ao), nao),
                    fock: home(&orbital.take(1, ao), nao),
                    metric: home(&weight.take(1, ao), nao),
                    exchange: exchange.iter().map(|image| home(image, nao)).collect(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let first = stack(images.iter().map(|x| x.density.clone()).collect())?;
        // Terms of order one of `Tr ρ[X]† ⋆ Y`: the adjoint of the stored
        // `ρ₁` has the opposite sign.
        let bilinear = |zeroth: Vec<Vec<f64>>, linear: Vec<Vec<f64>>| -> Result<Matrix> {
            statics
                .contract(densities, linear, true)?
                .sub(&statics.contract(&first, zeroth, true)?)
        };
        let orbital = bilinear(
            statics.rows(|x| &x.orbital),
            images.iter().map(|x| x.fock.clone()).collect(),
        )?;
        let connection = bilinear(
            statics.rows(|x| &x.metric),
            images.iter().map(|x| x.metric.clone()).collect(),
        )?;
        let moving =
            statics.contract_kernel(&first, |channel| statics.rows(|x| &x.even[channel]))?;
        let mut mixing = orbital.sub(&moving)?;
        mixing.add_assign(&statics.contract_kernel(densities, |channel| {
            images.iter().map(|x| x.exchange[channel].clone()).collect()
        })?)?;
        mixing.add_scaled_assign(&connection.mul(&statics.even)?, -0.5)?;
        mixing.add_scaled_assign(&statics.odd.mul(&connection)?, -0.5)?;
        field_mixing[axis] = mixing;

        // `A₀ = gap + ½K` with the symmetric kernel image alone.
        let mut resonant = statics.even.clone();
        resonant.add_assign(&statics.gaps)?;
        let resonant = resonant.scaled(0.5);
        let mut derivative = orbital;
        derivative.add_scaled_assign(&moving.transpose(), 0.5)?;
        derivative.add_scaled_assign(&moving, -0.5)?;
        derivative.add_scaled_assign(&connection.mul(&resonant)?, -0.5)?;
        derivative.add_scaled_assign(&resonant.mul(&connection)?, -0.5)?;
        symmetric[axis] = derivative;

        for (component, intrinsic) in intrinsic.iter().enumerate() {
            let mut zeroth = Vec::with_capacity(channels.len());
            let mut linear = Vec::with_capacity(channels.len());
            for (density, [_, sd]) in field.density.iter().zip(&field.occupied) {
                let reduced = Series::default().add(density, 1.0 / filling)?;
                let left = star(&displaced(sd, component), w, &metric, w, 1)?;
                let inner = product(&metric, &displaced(&reduced, component), &metric, w)?;
                let mut operator = Series::constant(intrinsic.clone())
                    .add(&left, 0.5)?
                    .add(&inner, 0.5)?;
                zeroth.push(home(&operator.take(0, ao), nao));
                linear.push(home(&operator.take(1, ao), nao));
            }
            let inner = |a: &[f64], b: &[f64]| -> f64 {
                cells as f64 * a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>()
            };
            let columns = densities.ncols();
            let row = |matrix: &Matrix, p: usize| matrix.data()[p * columns..][..columns].to_vec();
            let mut plain = vec![0.0; n];
            let mut trend = vec![0.0; n];
            for (p, &spin) in statics.spins.iter().enumerate() {
                let density = row(densities, p);
                plain[p] = inner(&density, &zeroth[spin]);
                trend[p] = inner(&density, &linear[spin]) - inner(&row(&first, p), &zeroth[spin]);
            }
            for p in 0..n {
                let transport: f64 = (0..n).map(|q| connection[(p, q)] * plain[q]).sum();
                electric[(component, p)] = root * plain[p];
                // The spectrum uses the derivative of `⟨0|r|X⟩`.
                electric_derivative[axis][(component, p)] = -root * (trend[p] - 0.5 * transport);
            }
        }
    }
    Ok(Problem {
        gaps: statics.gaps,
        parity: ParityMatrices {
            even: statics.even,
            odd: statics.odd,
            field_mixing,
        },
        symmetric,
        electric,
        electric_derivative,
    })
}

/// Faraday coefficients of the vertical excitations of the whole torus or of
/// a molecule.
fn spectrum(
    state: &GeneratedScfState,
    td: &TdOptions,
    config: &ResponseSolverConfig,
) -> Result<McdSpectrum> {
    let orbitals = Orbitals::of(state)?;
    let reference = Reference::new(state, &orbitals, config)?;
    let torus = match state.scc_potential.molecule.cell() {
        Some(_) => torus_of(state)?.1,
        None => Torus::new([1; 3])?,
    };
    let transitions = vertical_transitions(&reference, &torus)?;
    let directions = reference.directions(state, &AXES, 1, true)?;
    let first = reference.first_order(&directions)?;
    let operators = &reference.operators;
    let metric = Series::constant(operators.overlap.clone());
    let n = state.ao_count;
    let fields = directions
        .iter()
        .enumerate()
        .map(|(axis, direction)| -> Result<Field<'_>> {
            let w = &direction.weights;
            let mut field = Field {
                weights: w,
                density: Vec::new(),
                fock: Vec::new(),
                occupied: Vec::new(),
            };
            for (channel, response) in reference.channels.iter().zip(&first.density) {
                let mut density = Series::constant(channel.density.clone());
                density.terms[1] = Some(response[axis].clone());
                let mut fock = Series::constant(channel.fock.clone());
                fock.terms[1].clone_from(&direction.core.terms[1]);
                if let Some(mut exchange) = operators.exchange_fock(&density, w, 1)? {
                    fock.accumulate(1, exchange.take(1, n), 1.0)?;
                }
                let reduced = Series::default().add(&density, 1.0 / channel.filling)?;
                field.occupied.push([
                    star(&reduced, w, &metric, w, 1)?,
                    star(&metric, w, &reduced, w, 1)?,
                ]);
                field.density.push(density);
                field.fock.push(fock);
            }
            Ok(field)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut problem = problem(state, &reference, &torus, &transitions, &fields, td.spin)?;
    if state.unrestricted_scf.is_none()
        && td.method == TdMethod::Tda
        && !td.include_antisym_exchange
    {
        // The resonant block of `bands` is the parity average, here of the
        // symmetric kernel alone.
        problem.parity.odd = problem.gaps.clone();
        problem.parity.field_mixing = problem.symmetric.clone();
    }
    let (states, pole_residual) = match td.spin {
        TdSpin::Singlet => bands(
            td.method,
            &problem.parity,
            &problem.electric,
            &problem.electric_derivative,
            td.n_states,
        )?,
        TdSpin::Triplet => {
            let (roots, residual) = roots(&problem.parity, td.method)?;
            (dark_lines(&roots, td.n_states), residual)
        }
    };
    Ok(McdSpectrum {
        states,
        converged: first.converged && pole_residual <= config.tolerance,
        max_residual: first.residual.max(pole_residual),
        warnings: first.warnings,
    })
}

fn roots(parity: &ParityMatrices, method: TdMethod) -> Result<(Vec<f64>, f64)> {
    match method {
        TdMethod::Rpa => {
            let roots = rpa_roots(&parity.even, &parity.odd)?;
            Ok((roots.energy, roots.max_residual))
        }
        TdMethod::Tda => {
            let mut resonant = parity.even.clone();
            resonant.add_assign(&parity.odd)?;
            let resonant = resonant.scaled(0.5);
            let eigen =
                generalized_symmetric_eigen(&resonant, &Matrix::identity(resonant.nrows()))?;
            Ok((eigen.values, 0.0))
        }
    }
}

/// Faraday coefficients of the vertical excitations of a periodic insulator,
/// per primitive cell. The excitations are those of the SCF mesh at zero
/// crystal momentum, without the macroscopic electric field of a longitudinal
/// wave.
pub(in crate::magnetic) fn cell_circular_dichroism(
    state: &GeneratedScfState,
    td: &TdOptions,
    config: &ResponseSolverConfig,
) -> Result<McdSpectrum> {
    let (_, torus) = torus_of(state)?;
    if td.spin == TdSpin::Triplet && state.unrestricted_scf.is_some() {
        return Err(GxtbError::InvalidInput(
            "MCD triplet roots need a restricted closed-shell reference".into(),
        ));
    }
    let mut result = spectrum(state, td, config)?;
    let cells = torus.cells() as f64;
    for line in &mut result.states {
        line.faraday_a = line.faraday_a.map(|value| value / cells);
        line.faraday_b /= cells;
    }
    let mut warnings = vec![format!(
        "MODEL [mcd] vertical excitations of a periodic insulator on the SCF mesh, {} with the \
         pair-midpoint London phase in the star-product form. {}. Faraday A and B are isotropic \
         circular dipole-strength coefficients per primitive cell and field in Gaussian atomic \
         units. Converge them with the k mesh. [experimental]",
        match td.method {
            TdMethod::Rpa => "RPA",
            TdMethod::Tda => "TDA",
        },
        MagneticModel::LondonPhasePlusTmag.declaration(),
    )];
    warnings.append(&mut result.warnings);
    result.warnings = warnings;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedScfOptions;
    use crate::magnetic::mcd::faraday_terms_from_state;
    use crate::molecule::{Atom, Molecule};
    use crate::{GxtbCalculator, ParameterStore};

    /// Bond vectors of a molecule are additive, so the periodic formulation
    /// must reproduce the molecular Faraday coefficients of every model.
    #[test]
    fn a_molecule_reproduces_the_london_faraday_terms() {
        let config = ResponseSolverConfig {
            tolerance: 1e-11,
            ..ResponseSolverConfig::default()
        };
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        for (name, first, multiplicity) in [("H2O", 8, 1), ("NH2", 7, 2)] {
            let atoms = [
                (first, [0.18, -0.04, 0.12]),
                (1, [1.96, 0.17, 0.51]),
                (1, [-0.25, 1.71, 0.34]),
            ]
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            });
            let molecule =
                Molecule::with_charge_and_multiplicity(atoms.to_vec(), 0, multiplicity).unwrap();
            let mut options = GeneratedScfOptions::default();
            options.scf.energy_tolerance = 1e-13;
            options.scf.density_tolerance = 1e-11;
            options.scf.residual_tolerance = 1e-11;
            let mut state = calculator.generate_scf_state(&molecule, options).unwrap();
            for (method, include_antisym_exchange, spin) in [
                (TdMethod::Tda, false, TdSpin::Singlet),
                (TdMethod::Tda, true, TdSpin::Singlet),
                (TdMethod::Rpa, false, TdSpin::Singlet),
                (TdMethod::Tda, false, TdSpin::Triplet),
                (TdMethod::Rpa, false, TdSpin::Triplet),
            ] {
                if spin == TdSpin::Triplet && multiplicity > 1 {
                    continue;
                }
                let td = TdOptions {
                    n_states: 6,
                    method,
                    spin,
                    include_antisym_exchange,
                    tolerance: 1e-11,
                    ..TdOptions::default()
                };
                let star = spectrum(&state, &td, &config).unwrap();
                let london = faraday_terms_from_state(&mut state, &td).unwrap();
                assert_eq!(star.states.len(), london.states.len());
                let scale = london
                    .states
                    .iter()
                    .fold(1e-12, |m: f64, line| m.max(line.faraday_b.abs()));
                let mut errors = [0.0_f64; 2];
                for (a, b) in star.states.iter().zip(&london.states) {
                    errors[0] = errors[0].max((a.omega - b.omega).abs());
                    errors[1] = errors[1].max((a.faraday_b - b.faraday_b).abs() / scale);
                }
                println!(
                    "{name} {method:?} {spin:?} antisymmetric {include_antisym_exchange}: ω \
                     {:.2e}, B {:.2e} of {scale:.3e}",
                    errors[0], errors[1]
                );
                assert!(errors[0] < 1e-10 && errors[1] < 1e-6);
            }
        }
    }
}
