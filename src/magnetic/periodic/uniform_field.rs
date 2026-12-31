// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Response of an insulating crystal to a uniform magnetic field.
//!
//! In the magnetic-translation gauge every two-centre operator is
//! `A_μν(B) = exp[iB·(R_μ×R_ν)/2c] Ã_μν(B)` with `Ã` lattice periodic. The
//! product of two operators keeps this form when the matrix product is
//! replaced by
//!
//! ```text
//!   (Ã ⋆ C̃)_μν = Σ_λ Ã_μλ C̃_λν exp[(i/2c) B·(d_μλ × d_λν)],   d_μν = R_μ − R_ν,
//! ```
//!
//! the phase of the triangle that the two bonds enclose. Only bond vectors
//! enter, so the expansion in `B` stays lattice periodic at every order.
//! Energy terms that pair `P̃_μν` with `h̃_νμ` enclose no area and carry no
//! phase; the idempotency condition `P̃⋆S⋆P̃ = P̃`, the exchange chains
//! `S⋆P̃⋆S` and the projector chains `A†⋆W⋆A` do.
//! See [Essin et al. (2010)](https://doi.org/10.1103/PhysRevB.81.205104) and
//! [Gonze and Zwanziger (2011)](https://doi.org/10.1103/PhysRevB.84.064445).
//!
//! The energy to second order needs the first-order density only. With
//! `P₁` solved from the coupled occupied–virtual equations and `P₂` replaced
//! by its idempotency part, the order-two energy is exact. All matrices are
//! kept real: a term of order `n` is stored without its factor `iⁿ`.
//!
//! The crystal is represented on the Born–von Kármán torus of the SCF mesh.
//! Bond vectors are the minimum images there, with equal shares for tied
//! images, so the error is that of the density at the torus boundary and
//! vanishes exponentially with the mesh. The same code with the plain bond
//! vectors of a molecule gives the molecular London response.

use rayon::prelude::*;

use super::converse::fold_source_on_torus;
use super::star::{Bonds, PHASE, PlaneWeights, Series, star, transverse_frame};
use super::{ConverseNmrOptions, periodic_nuclear_dipole_operators};
use crate::dfpt::phased::Torus;
use crate::error::{GxtbError, Result};
use crate::formula::spherical_shell_size;
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::hessian::cpscf_uhf::UcphfSystem;
use crate::integrals::{
    GeneratedScfState, UnifiedExchangeKernelInputs, active_acp_projectors, periodic_band_cutoff,
};
use crate::magnetic::commensurate::GaussianKineticTensors;
use crate::magnetic::giao::{MagneticModel, SPEED_OF_LIGHT_AU};
use crate::magnetic::scf_complex::exchange_pass;
use crate::magnetic::susceptibility::{
    ExchangeAntisym, ImaginarySector, Magnetizability, MagnetizabilityReference,
    UnrestrictedImaginarySector,
};
use crate::matrix::Matrix;
use crate::periodic::Lattice;
use crate::response::ResponseSolverConfig;
use crate::response::assembly_2np1::unrestricted_system;
use crate::response::perturbation::Provenance;

/// One spin channel of the reference.
pub(super) struct Channel<'a> {
    pub(super) density: Matrix,
    pub(super) fock: &'a Matrix,
    pub(super) propagator: &'a OccVirtResponsePropagator,
    /// Electrons per orbital, two or one.
    pub(super) filling: f64,
}

/// The separable ACP operator `A† W A` through its projector overlaps.
pub(super) struct Projectors<'a> {
    pub(super) overlap: &'a Matrix,
    pub(super) weights: &'a [f64],
    pub(super) bonds: Bonds,
}

/// The field-free operators of the torus.
pub(super) struct Operators<'a> {
    pub(super) overlap: &'a Matrix,
    pub(super) exchange: Option<UnifiedExchangeKernelInputs>,
    /// Weight of `½ Tr P K[P]` per channel.
    pub(super) exchange_weight: f64,
    pub(super) ao_shell: &'a [usize],
    pub(super) bonds: Bonds,
    pub(super) projectors: Option<Projectors<'a>>,
}

/// Everything that depends on one field direction and not on the density.
pub(super) struct Direction {
    pub(super) weights: PlaneWeights,
    pub(super) core: Series,
}

/// The coupled equations of either reference.
enum Sector<'a> {
    Restricted(ImaginarySector<'a>),
    Unrestricted(UnrestrictedImaginarySector<'a>),
}

/// The first-order density of the three Cartesian field directions for the
/// whole torus.
pub(super) struct FirstOrder {
    /// `∂P/∂B_a = i·density[channel][a]`, antisymmetric.
    pub(super) density: Vec<[Matrix; 3]>,
    pub(super) converged: bool,
    pub(super) residual: f64,
    pub(super) iterations: usize,
    pub(super) warnings: Vec<String>,
    /// Largest violation of the occupied–virtual idempotency identity. It is
    /// zero for additive bond vectors and so measures the torus truncation.
    pub(super) torus_defect: f64,
}

impl Operators<'_> {
    /// `K[P]`, the Fock operator of `½ Tr P K`, through `order`.
    pub(super) fn exchange_fock(
        &self,
        density: &Series,
        w: &PlaneWeights,
        order: usize,
    ) -> Result<Option<Series>> {
        self.exchange
            .as_ref()
            .map(|inputs| self.exchange_fock_with(inputs, density, w, order))
            .transpose()
    }

    /// [`Self::exchange_fock`] with other coefficients.
    pub(super) fn exchange_fock_with(
        &self,
        inputs: &UnifiedExchangeKernelInputs,
        density: &Series,
        w: &PlaneWeights,
        order: usize,
    ) -> Result<Series> {
        let pass = |series: &Series, atoms: bool| Series {
            terms: std::array::from_fn(|order| {
                series.terms[order]
                    .as_ref()
                    .map(|x| exchange_pass(x, atoms, inputs, self.ao_shell))
            }),
        };
        let metric = Series::constant(self.overlap.clone());
        let sp = star(&metric, w, density, w, order)?;
        let half_sps = Series::default().add(&star(&sp, w, &metric, w, order)?, 0.5)?;
        let outer = star(&metric, w, &pass(density, false), w, order)?;
        let inner = pass(&sp, true).add(&outer, 0.5)?;
        let stage = pass(&half_sps, false).add(&star(&inner, w, &metric, w, order)?, 1.0)?;
        let scale = -0.125 * self.exchange_weight;
        Series::default()
            .add(&stage, scale)?
            .add(&stage.adjoint(), scale)
    }

    /// `K[½{R_b, X}] − ½{R_b, K[X]}` of a symmetric or an antisymmetric
    /// matrix at zero field, with `commutator = [R_b, S]`. The local factors
    /// of the exchange chains commute with the mean position of an orbital
    /// pair, so each overlap contributes its own commutator.
    pub(super) fn exchange_first_moment(
        &self,
        x: &Matrix,
        antisymmetric: bool,
        commutator: &Matrix,
    ) -> Result<Matrix> {
        let n = x.nrows();
        let Some(inputs) = &self.exchange else {
            return Ok(Matrix::zeros(n, n));
        };
        let pass = |x: &Matrix, atoms: bool| exchange_pass(x, atoms, inputs, self.ao_shell);
        let s = self.overlap;
        let (left, right) = (commutator.scaled(0.5), commutator.scaled(-0.5));
        let mut both = left.mul(x)?.mul(s)?;
        both.add_assign(&s.mul(x)?.mul(&right)?)?;
        let local = pass(x, false);
        let mut inner = pass(&left.mul(x)?, true);
        inner.add_scaled_assign(&left.mul(&local)?, 0.5)?;
        let mut outer = pass(&s.mul(x)?, true);
        outer.add_scaled_assign(&s.mul(&local)?, 0.5)?;
        let mut stage = pass(&both.scaled(0.5), false);
        stage.add_assign(&inner.mul(s)?)?;
        stage.add_assign(&outer.mul(&right)?)?;
        let adjoint = stage
            .transpose()
            .scaled(if antisymmetric { -1.0 } else { 1.0 });
        stage.add_assign(&adjoint)?;
        Ok(stage.scaled(0.125 * self.exchange_weight))
    }

    /// The bond weights and the explicit one-electron terms of a field along
    /// `normal`. `kinetic` holds the pair-midpoint angular and transverse
    /// second moments.
    fn direction(
        &self,
        normal: [f64; 3],
        kinetic: &[Matrix; 2],
        order: usize,
    ) -> Result<Direction> {
        let [u, v] = transverse_frame(normal);
        let mut core = Series::default();
        // `h = (B/2c)(−iL) + (B/2c)² T`; order two is stored as `−T`.
        core.accumulate(1, kinetic[0].clone(), -PHASE)?;
        core.accumulate(2, kinetic[1].clone(), -PHASE * PHASE)?;
        if let Some(projectors) = &self.projectors {
            let w = projectors.bonds.along(u, v, order);
            let mut weighted = projectors.overlap.clone();
            for i in 0..weighted.nrows() {
                for j in 0..weighted.ncols() {
                    weighted[(i, j)] *= projectors.weights[i];
                }
            }
            let mut acp = star(
                &Series::constant(projectors.overlap.transpose()),
                &w.reversed(),
                &Series::constant(weighted),
                &w,
                order,
            )?;
            // Order zero is part of the converged Fock operator.
            acp.terms[0] = None;
            core = core.add(&acp, 1.0)?;
        }
        Ok(Direction {
            weights: self.bonds.along(u, v, order),
            core,
        })
    }
}

impl Channel<'_> {
    /// `Cᵀ S X S C` of a density-like matrix.
    pub(super) fn density_to_mo(&self, overlap: &Matrix, x: &Matrix) -> Result<Matrix> {
        let sc = overlap.mul(&self.propagator.orbital_coefficients)?;
        sc.transpose().mul(x)?.mul(&sc)
    }

    pub(super) fn from_mo(&self, x: &Matrix) -> Result<Matrix> {
        let c = &self.propagator.orbital_coefficients;
        c.mul(x)?.mul(&c.transpose())
    }

    pub(super) fn occupied(&self) -> Vec<bool> {
        let mut flags = vec![false; self.propagator.num_orbitals()];
        for i in self.propagator.occupied_indices() {
            flags[i] = true;
        }
        flags
    }

    /// `P⋆S⋆P / f` through `order`.
    pub(super) fn square(
        &self,
        overlap: &Matrix,
        density: &Series,
        w: &PlaneWeights,
        order: usize,
    ) -> Result<Series> {
        let ps = star(density, w, &Series::constant(overlap.clone()), w, order)?;
        Series::default().add(&star(&ps, w, density, w, order)?, 1.0 / self.filling)
    }

    /// The occupied–occupied and virtual–virtual blocks of the density term
    /// whose idempotency remainder is `remainder`, in the orbital basis, and
    /// the largest mixed element of that remainder.
    pub(super) fn idempotent_blocks(
        &self,
        overlap: &Matrix,
        remainder: &Matrix,
    ) -> Result<(Matrix, f64)> {
        let mut mo = self.density_to_mo(overlap, remainder)?;
        let occupied = self.occupied();
        let mut mixed = 0.0_f64;
        for i in 0..mo.nrows() {
            for j in 0..mo.ncols() {
                match (occupied[i], occupied[j]) {
                    (true, true) => mo[(i, j)] = -mo[(i, j)],
                    (false, false) => {}
                    _ => {
                        mixed = mixed.max(mo[(i, j)].abs());
                        mo[(i, j)] = 0.0;
                    }
                }
            }
        }
        Ok((mo, mixed))
    }
}

/// The antisymmetric part, for terms that are antisymmetric up to rounding.
fn antisymmetrized(matrix: &Matrix) -> Matrix {
    let mut out = matrix.clone();
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            out[(i, j)] = 0.5 * (matrix[(i, j)] - matrix[(j, i)]);
        }
    }
    out
}

/// Pair-midpoint kinetic moments of the given field directions on the torus.
/// The images are those of the primitive cell; the torus repeats them.
fn folded_kinetic(state: &GeneratedScfState, normals: &[[f64; 3]]) -> Result<Vec<[Matrix; 2]>> {
    let shells = &state.scc_potential.shells;
    let Some(_) = state.scc_potential.molecule.cell() else {
        let tensors = GaussianKineticTensors::build(shells, &[[0.0; 3]], state.ao_count)?;
        return normals
            .iter()
            .map(|&normal| tensors.folded(normal, 1, |_| 0, |_, _| 0))
            .collect();
    };
    let (lattice, torus) = torus_of(state)?;
    let factors = torus.factors();
    let nao = state.ao_count / torus.cells();
    let home = &shells[..shells.partition_point(|shell| shell.ao_offset < nao)];
    let centres: Vec<[f64; 3]> = home.iter().map(|shell| shell.center).collect();
    let images = crate::periodic::lattice_translations_within(
        &lattice,
        periodic_band_cutoff(home),
        crate::periodic::neighbors::pair_margin_positions(&lattice, &centres),
    )?;
    let translations: Vec<[f64; 3]> = images.iter().map(|image| image.translation).collect();
    let tensors = GaussianKineticTensors::build(home, &translations, nao)?;
    let place = |image: usize| {
        torus.index(std::array::from_fn(|axis| {
            i64::from(images[image].n[axis]).rem_euclid(factors[axis] as i64) as usize
        }))
    };
    normals
        .iter()
        .map(|&normal| {
            tensors.folded(normal, torus.cells(), place, |left, cell| {
                torus.add(left, cell)
            })
        })
        .collect()
}

fn projectors(state: &GeneratedScfState, columns: &[[f64; 3]]) -> Result<Option<(Bonds, usize)>> {
    let potential = &state.scc_potential;
    let Some(overlap) = &potential.acp_projector_overlap else {
        return Ok(None);
    };
    let molecule = &potential.molecule;
    let rows: Vec<[f64; 3]> =
        active_acp_projectors(&potential.parameters.gxtb(), molecule, &state.scc_options)
            .iter()
            .flat_map(|spec| {
                std::iter::repeat_n(
                    molecule.atoms()[spec.atom_index].position,
                    spherical_shell_size(spec.angular),
                )
            })
            .collect();
    if rows.len() != overlap.nrows() {
        return Err(GxtbError::InvalidInput(
            "the ACP projectors do not match the rows of the converged projector overlap".into(),
        ));
    }
    let count = rows.len();
    Ok(Some((Bonds::new(&rows, columns, molecule.cell()), count)))
}

/// The orbitals of a reference.
pub(super) enum Orbitals {
    Restricted(Box<OccVirtResponsePropagator>),
    Unrestricted(Box<UcphfSystem>),
}

impl Orbitals {
    /// # Errors
    /// [`GxtbError::InvalidInput`] for an unconverged, smeared or
    /// finite-field state.
    pub(super) fn of(state: &GeneratedScfState) -> Result<Self> {
        crate::calculator::require_converged_probe(state, "uniform magnetic response")?;
        crate::hessian::cpscf::refuse_smeared_reference(
            &state.electronic_state,
            "uniform magnetic response",
        )?;
        if state.magnetic_field.is_some() {
            return Err(GxtbError::InvalidInput(
                "the uniform magnetic response needs a zero-field reference".into(),
            ));
        }
        if state.unrestricted_scf.is_some() {
            return Ok(Self::Unrestricted(Box::new(unrestricted_system(state)?)));
        }
        let (Some(fock), Some(electrons)) = (
            &state.electronic_state.fock,
            state.electronic_state.electron_count,
        ) else {
            return Err(incomplete());
        };
        Ok(Self::Restricted(Box::new(
            OccVirtResponsePropagator::from_converged_restricted(
                fock,
                &state.scc_potential.overlap,
                electrons,
            )?,
        )))
    }
}

fn incomplete() -> GxtbError {
    GxtbError::InvalidInput("the converged state lacks its Fock matrix or electron count".into())
}

/// A converged, integer-filled state prepared for a uniform field. A molecule
/// and a periodic torus are treated alike.
pub(super) struct Reference<'a> {
    pub(super) channels: Vec<Channel<'a>>,
    pub(super) operators: Operators<'a>,
    sector: Sector<'a>,
}

impl<'a> Reference<'a> {
    pub(super) fn new(
        state: &'a GeneratedScfState,
        orbitals: &'a Orbitals,
        config: &ResponseSolverConfig,
    ) -> Result<Self> {
        let potential = &state.scc_potential;
        let charges = &state.shell_charges;
        let centres: Vec<[f64; 3]> = potential
            .shells
            .iter()
            .flat_map(|shell| std::iter::repeat_n(shell.center, shell.ao_count))
            .collect();
        let projectors = match (
            projectors(state, &centres)?,
            &potential.acp_projector_overlap,
            &potential.acp_projector_weights,
        ) {
            (Some((bonds, count)), Some(overlap), Some(weights)) if weights.len() == count => {
                Some(Projectors {
                    overlap,
                    weights,
                    bonds,
                })
            }
            (None, _, _) => None,
            _ => {
                return Err(GxtbError::InvalidInput(
                    "the converged state lacks its ACP projector weights".into(),
                ));
            }
        };
        let (channels, sector, exchange_weight) = match (orbitals, &state.unrestricted_scf) {
            (Orbitals::Unrestricted(system), Some(scf)) => {
                let sector =
                    UnrestrictedImaginarySector::new(state, system, charges.clone(), *config)?;
                let weight = sector.exchange_scale();
                let channels = vec![
                    Channel {
                        density: scf.alpha_density.clone(),
                        fock: &scf.alpha_fock,
                        propagator: &system.alpha,
                        filling: 1.0,
                    },
                    Channel {
                        density: scf.beta_density.clone(),
                        fock: &scf.beta_fock,
                        propagator: &system.beta,
                        filling: 1.0,
                    },
                ];
                (channels, Sector::Unrestricted(sector), weight)
            }
            (Orbitals::Restricted(propagator), None) => {
                let channel = Channel {
                    density: state.scf.density.clone(),
                    fock: state
                        .electronic_state
                        .fock
                        .as_ref()
                        .ok_or_else(incomplete)?,
                    propagator,
                    filling: 2.0,
                };
                let sector = ImaginarySector::new(state, charges.clone(), *config)?;
                (vec![channel], Sector::Restricted(sector), 1.0)
            }
            _ => return Err(incomplete()),
        };
        Ok(Self {
            channels,
            operators: Operators {
                overlap: &potential.overlap,
                exchange: potential.unified_exchange_kernel_inputs(charges),
                exchange_weight,
                ao_shell: &potential.ao_shell,
                bonds: Bonds::new(&centres, &centres, potential.molecule.cell()),
                projectors,
            },
            sector,
        })
    }

    /// The operators of the given field directions through `order`, with or
    /// without the Gaussian magnetic kinetic energy.
    pub(super) fn directions(
        &self,
        state: &GeneratedScfState,
        normals: &[[f64; 3]],
        order: usize,
        kinetic: bool,
    ) -> Result<Vec<Direction>> {
        let moments = if kinetic {
            folded_kinetic(state, normals)?
        } else {
            let n = state.ao_count;
            vec![[Matrix::zeros(n, n), Matrix::zeros(n, n)]; normals.len()]
        };
        normals
            .par_iter()
            .zip(&moments)
            .map(|(&normal, moments)| self.operators.direction(normal, moments, order))
            .collect()
    }

    /// The coupled first-order density of the three Cartesian directions, the
    /// first three entries of `directions`.
    pub(super) fn first_order(&self, directions: &[Direction]) -> Result<FirstOrder> {
        let (channels, operators) = (&self.channels, &self.operators);
        let n = operators.overlap.nrows();
        let mut density: Vec<[Matrix; 3]> = channels
            .iter()
            .map(|_| std::array::from_fn(|_| Matrix::zeros(n, n)))
            .collect();
        let mut converged = true;
        let mut residual = 0.0_f64;
        let mut iterations = 0;
        let mut warnings = Vec::new();
        let mut torus_defect = 0.0_f64;
        for axis in 0..3 {
            let direction = &directions[axis];
            let w = &direction.weights;
            // The part of P₁ fixed by the idempotency condition, and the
            // right-hand side of the occupied–virtual equations.
            let mut fixed = Vec::with_capacity(channels.len());
            let mut sides = Vec::with_capacity(channels.len());
            for channel in channels {
                let zeroth = Series::constant(channel.density.clone());
                let mut square = channel.square(operators.overlap, &zeroth, w, 1)?;
                let remainder = antisymmetrized(&square.take(1, n));
                let (blocks, mixed) = channel.idempotent_blocks(operators.overlap, &remainder)?;
                torus_defect = torus_defect.max(mixed);
                let first = channel.from_mo(&blocks)?;
                let mut series = zeroth;
                series.terms[1] = Some(first.clone());
                let mut fock = Series::constant(channel.fock.clone());
                fock.terms[1].clone_from(&direction.core.terms[1]);
                if let Some(mut exchange) = operators.exchange_fock(&series, w, 1)? {
                    fock.accumulate(1, exchange.take(1, n), 1.0)?;
                }
                // `F⋆P⋆S − S⋆P⋆F` of first order; the second product is the
                // adjoint of the first.
                let metric = Series::constant(operators.overlap.clone());
                let mut product = star(&star(&fock, w, &series, w, 1)?, w, &metric, w, 1)?;
                let product = product.take(1, n);
                let mut commutator = product.clone();
                commutator.add_assign(&product.transpose())?;
                let mo = channel.propagator.fock_to_mo(&commutator)?;
                let occupied = channel.occupied();
                let mut side = Matrix::zeros(mo.nrows(), mo.ncols());
                for a in 0..mo.nrows() {
                    for i in 0..mo.ncols() {
                        if !occupied[a] && occupied[i] {
                            side[(a, i)] = -mo[(a, i)] / channel.filling;
                        }
                    }
                }
                fixed.push(first);
                sides.push(side);
            }
            let label = format!("uniform magnetic field axis {axis}");
            let (blocks, report) = match &self.sector {
                Sector::Restricted(sector) => {
                    let solution = sector.solve_ov_rhs(&sides[0], &label)?;
                    (
                        vec![solution.ov],
                        (
                            solution.converged,
                            solution.residual,
                            solution.iterations,
                            solution.warnings,
                        ),
                    )
                }
                Sector::Unrestricted(sector) => {
                    let solution = sector.solve_ov_rhs([&sides[0], &sides[1]], &label)?;
                    (
                        solution.ov.into(),
                        (
                            solution.converged,
                            solution.residual,
                            solution.iterations,
                            solution.warnings,
                        ),
                    )
                }
            };
            converged &= report.0;
            residual = residual.max(report.1);
            iterations += report.2;
            warnings.extend(report.3);
            for (((channel, fixed), ov), out) in
                channels.iter().zip(fixed).zip(&blocks).zip(&mut density)
            {
                let occupied = channel.occupied();
                let mut mo = Matrix::zeros(ov.nrows(), ov.ncols());
                for a in 0..ov.nrows() {
                    for i in 0..ov.ncols() {
                        if !occupied[a] && occupied[i] {
                            mo[(a, i)] = channel.filling * ov[(a, i)];
                            mo[(i, a)] = -channel.filling * ov[(a, i)];
                        }
                    }
                }
                out[axis] = channel.from_mo(&mo)?;
                out[axis].add_assign(&fixed)?;
            }
        }

        Ok(FirstOrder {
            density,
            converged,
            residual,
            iterations,
            warnings,
            torus_defect,
        })
    }
}

/// The susceptibility tensor of the whole torus and the first-order response
/// behind it.
fn uniform_field_response(
    state: &GeneratedScfState,
    config: &ResponseSolverConfig,
    kinetic: bool,
) -> Result<([[f64; 3]; 3], FirstOrder)> {
    let orbitals = Orbitals::of(state)?;
    let reference = Reference::new(state, &orbitals, config)?;
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let normals = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [half, half, 0.0],
        [0.0, half, half],
        [half, 0.0, half],
    ];
    let directions = reference.directions(state, &normals, 2, kinetic)?;
    let response = reference.first_order(&directions)?;
    let (channels, operators, density) =
        (&reference.channels, &reference.operators, &response.density);
    let n = state.ao_count;
    let energies = directions
        .par_iter()
        .zip(&normals)
        .map(|(direction, normal)| -> Result<f64> {
            let w = &direction.weights;
            let mut energy = 0.0;
            for (channel, response) in channels.iter().zip(density) {
                let mut first = Matrix::zeros(n, n);
                for a in 0..3 {
                    first.add_scaled_assign(&response[a], normal[a])?;
                }
                let mut series = Series::constant(channel.density.clone());
                series.terms[1] = Some(first.clone());
                let mut square = channel.square(operators.overlap, &series, w, 2)?;
                let (second, _) =
                    channel.idempotent_blocks(operators.overlap, &square.take(2, n))?;
                // Second-order products of the stored real terms carry −1.
                let mut stored = 0.0;
                for (i, energy) in channel.propagator.orbital_energies.iter().enumerate() {
                    stored += energy * second[(i, i)];
                }
                let [_, h1, h2, ..] = &direction.core.terms;
                if let Some(h1) = h1 {
                    stored -= h1.trace_product(&first)?;
                }
                if let Some(h2) = h2 {
                    stored += h2.trace_product(&channel.density)?;
                }
                if let Some(mut exchange) = operators.exchange_fock(&series, w, 2)? {
                    stored -= 0.5 * exchange.take(1, n).trace_product(&first)?;
                    stored += 0.5 * exchange.take(2, n).trace_product(&channel.density)?;
                }
                energy -= stored;
            }
            Ok(energy)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut chi = [[0.0; 3]; 3];
    for a in 0..3 {
        chi[a][a] = -2.0 * energies[a];
    }
    for (pair, (a, b)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
        let value = -2.0 * energies[3 + pair] - 0.5 * (chi[a][a] + chi[b][b]);
        chi[a][b] = value;
        chi[b][a] = value;
    }
    Ok((chi, response))
}

/// Controls of [`periodic_susceptibility_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UniformFieldOptions {
    /// Controls of the coupled orbital response.
    pub solver: ResponseSolverConfig,
}

/// Magnetic susceptibility of an insulating crystal.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicSusceptibility {
    /// `χ_ab = −∂²E/∂B_a∂B_b` per primitive cell in atomic units, the
    /// convention of [`crate::magnetic::susceptibility::magnetizability`].
    pub chi: [[f64; 3]; 3],
    /// Volume of the primitive cell in bohr³; `None` without a bulk cell.
    pub cell_volume: Option<f64>,
    /// Whether the three field responses converged.
    pub converged: bool,
    /// Largest relative residual of the three solves.
    pub residual: f64,
    /// Number of response operator applications.
    pub iterations: usize,
    /// Largest violation of the density idempotency by the folded bond
    /// vectors, in density units per atomic unit of field. It decreases with
    /// the SCF mesh together with the mesh error of `chi`.
    pub torus_defect: f64,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

/// Direct periodic shielding `σ_ab = ∂²E/∂B_a∂m_b`.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicShielding {
    /// Orbital shielding in ppm per nucleus of the primitive cell, field
    /// component first.
    pub sigma_ppm: Vec<[[f64; 3]; 3]>,
    /// Volume of the primitive cell, one nuclear moment of each kind per
    /// cell, in bohr³.
    pub cell_volume: f64,
    /// Whether the three field responses converged.
    pub converged: bool,
    /// Largest relative residual of the three solves.
    pub residual: f64,
    /// Number of response operator applications.
    pub iterations: usize,
    /// See [`PeriodicSusceptibility::torus_defect`].
    pub torus_defect: f64,
    /// Warnings, propagated verbatim.
    pub warnings: Vec<String>,
    /// Where the derivative came from.
    pub provenance: Provenance,
}

pub(super) fn provenance(response: &FirstOrder) -> Provenance {
    if response.converged {
        Provenance::Analytic
    } else {
        Provenance::Unconverged {
            residual: response.residual,
            iterations: response.iterations,
        }
    }
}

/// The primitive cell and the torus of a periodic state.
pub(super) fn torus_of(state: &GeneratedScfState) -> Result<(Lattice, Torus)> {
    let lattice = state.scc_potential.molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the periodic magnetic response needs a periodic cell; use the molecular \
             magnetizability or shielding for a molecule"
                .into(),
        )
    })?;
    let replication = state.scc_options.kpoint_grid.unwrap_or([1; 3]);
    let torus = Torus::new(replication)?;
    if state.ao_count % torus.cells() != 0 {
        return Err(GxtbError::InvalidInput(
            "the SCF mesh does not tile the orbital space of the state".into(),
        ));
    }
    let vectors = std::array::from_fn(|a| lattice.vectors()[a].map(|x| x / replication[a] as f64));
    Ok((
        Lattice::with_periodicity(vectors, lattice.periodicity())?,
        torus,
    ))
}

/// [`periodic_susceptibility_with_options`] with the default solver.
///
/// # Errors
/// As [`periodic_susceptibility_with_options`].
pub fn periodic_susceptibility(state: &GeneratedScfState) -> Result<PeriodicSusceptibility> {
    periodic_susceptibility_with_options(state, &UniformFieldOptions::default())
}

/// The molecular magnetizability report for a periodic state, in either model.
pub(in crate::magnetic) fn cell_magnetizability(
    state: &GeneratedScfState,
    model: MagneticModel,
    exchange_antisym: ExchangeAntisym,
    solver: &ResponseSolverConfig,
) -> Result<Magnetizability> {
    let (_, torus) = torus_of(state)?;
    let kinetic = model == MagneticModel::LondonPhasePlusTmag;
    let (chi, response) = uniform_field_response(state, solver, kinetic)?;
    let cells = torus.cells() as f64;
    let mut warnings = vec![model.declaration().into(), per_cell_note("magnetizability")];
    warnings.extend(response.warnings.iter().cloned());
    Ok(Magnetizability {
        chi: chi.map(|row| row.map(|value| value / cells)),
        model,
        exchange_antisym,
        reference: cell_reference(state, torus.cells()),
        gauge_origin: [0.0; 3],
        converged: response.converged,
        max_residual: response.residual,
        warnings,
        provenance: provenance(&response),
    })
}

/// The electrons of the primitive cell behind a periodic report.
pub(super) fn cell_reference(state: &GeneratedScfState, cells: usize) -> MagnetizabilityReference {
    state
        .unrestricted_scf
        .as_ref()
        .map_or(MagnetizabilityReference::Restricted, |_| {
            let electronic = &state.electronic_state;
            let count = |electrons: Option<usize>| electrons.unwrap_or(0) / cells;
            MagnetizabilityReference::Unrestricted {
                alpha_electrons: count(electronic.alpha_electron_count),
                beta_electrons: count(electronic.beta_electron_count),
            }
        })
}

pub(super) fn per_cell_note(what: &str) -> String {
    format!(
        "The periodic {what} is per primitive cell and comes from the star-product response to a \
         uniform field; it is independent of the gauge origin. Converge it with the k mesh."
    )
}

/// Magnetic susceptibility of a periodic insulator from the coupled response
/// to a uniform field, for a closed shell or a collinear open shell at fixed
/// spin populations (orbital part).
///
/// The model is the pair-midpoint London phase with the Gaussian magnetic
/// kinetic energy, the model of [`crate::magnetic::commensurate`] and of the
/// molecular magnetizability. The result converges exponentially with the
/// SCF mesh.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for a molecule, an unconverged, smeared or
/// finite-field reference, or a reference without a gap.
pub fn periodic_susceptibility_with_options(
    state: &GeneratedScfState,
    options: &UniformFieldOptions,
) -> Result<PeriodicSusceptibility> {
    let (lattice, torus) = torus_of(state)?;
    let (chi, response) = uniform_field_response(state, &options.solver, true)?;
    let cells = torus.cells() as f64;
    Ok(PeriodicSusceptibility {
        chi: chi.map(|row| row.map(|value| value / cells)),
        cell_volume: (lattice.periodicity().axes() == [true; 3]).then(|| lattice.volume()),
        converged: response.converged,
        residual: response.residual,
        iterations: response.iterations,
        torus_defect: response.torus_defect,
        provenance: provenance(&response),
        warnings: response.warnings,
    })
}

/// [`direct_nmr_shieldings_with_options`] with the default cutoffs.
///
/// # Errors
/// As [`direct_nmr_shieldings_with_options`].
pub fn direct_nmr_shieldings(state: &GeneratedScfState) -> Result<PeriodicShielding> {
    direct_nmr_shieldings_with_options(state, &ConverseNmrOptions::default())
}

/// Orbital shielding of the nuclei of a bulk crystal from the response to a
/// uniform field.
///
/// Three field responses serve every nucleus. The nuclear moments repeat in
/// every primitive cell and their average field is left out. A dilute
/// crystal approaches the London shielding of the molecule with the inverse
/// volume. [`super::converse_nmr_shieldings_with_options`] keeps the matrix
/// elements of the position within the orbital basis instead and belongs to a
/// different model of the minimal basis, so the two do not agree at a dense
/// mesh. The core electrons are not part of the model; compare shifts
/// between sites, not absolute values.
///
/// # Errors
/// As [`periodic_susceptibility_with_options`], and for a cell that is not
/// periodic in three dimensions.
pub fn direct_nmr_shieldings_with_options(
    state: &GeneratedScfState,
    options: &ConverseNmrOptions,
) -> Result<PeriodicShielding> {
    let (lattice, torus) = torus_of(state)?;
    if lattice.periodicity().axes() != [true; 3] {
        return Err(GxtbError::InvalidInput(
            "direct periodic NMR needs a three-dimensional bulk lattice".into(),
        ));
    }
    let (_, response) = uniform_field_response(state, &options.solver, true)?;
    let potential = &state.scc_potential;
    let cells = torus.cells();
    let nao = state.ao_count / cells;
    let home = potential
        .shells
        .partition_point(|shell| shell.ao_offset < nao);
    let shells = crate::formula::coulomb::coulomb_basis_from_shells(&potential.shells[..home])?;
    let atoms = &potential.molecule.atoms()[..potential.molecule.len() / cells];
    let density = match &state.unrestricted_scf {
        Some(scf) => {
            let mut total = scf.alpha_density.clone();
            total.add_assign(&scf.beta_density)?;
            total
        }
        None => state.scf.density.clone(),
    };
    let factors = torus.factors();
    let mut sigma_ppm = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let images = periodic_nuclear_dipole_operators(
            &lattice,
            &shells,
            atom.position,
            options.real_cutoff,
            options.reciprocal_cutoff,
        )?;
        let source = fold_source_on_torus(torus, nao, &images)?;
        let mut tensor = [[0.0; 3]; 3];
        for channel in &response.density {
            for (row, first) in tensor.iter_mut().zip(channel) {
                for (value, source) in row.iter_mut().zip(&source) {
                    // Both matrices are imaginary antisymmetric, so their
                    // trace is the plain sum of element products.
                    *value += first.trace_product(source)? / cells as f64;
                }
            }
        }
        // The mixed diamagnetic term pairs the home row of the density.
        for image in &images {
            let cell = torus.index(std::array::from_fn(|axis| {
                i64::from(image.image[axis]).rem_euclid(factors[axis] as i64) as usize
            }));
            for (row, blocks) in tensor.iter_mut().zip(&image.dso_midpoint) {
                for (value, block) in row.iter_mut().zip(blocks) {
                    for mu in 0..nao {
                        for nu in 0..nao {
                            *value += 0.5 / (SPEED_OF_LIGHT_AU * SPEED_OF_LIGHT_AU)
                                * density[(mu, cell * nao + nu)]
                                * block[(mu, nu)];
                        }
                    }
                }
            }
        }
        sigma_ppm.push(tensor.map(|row| row.map(|value| 1.0e6 * value)));
    }
    Ok(PeriodicShielding {
        sigma_ppm,
        cell_volume: lattice.volume(),
        converged: response.converged,
        residual: response.residual,
        iterations: response.iterations,
        torus_defect: response.torus_defect,
        provenance: provenance(&response),
        warnings: response.warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedScfOptions;
    use crate::magnetic::susceptibility::magnetizability_with_config;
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

    /// Without a torus the bond vectors are exactly additive and the star
    /// products reproduce the London magnetizability of the molecule, which
    /// is assembled from globally phased matrices.
    #[test]
    fn a_molecule_reproduces_the_london_magnetizability() {
        let config = ResponseSolverConfig {
            tolerance: 1e-11,
            ..ResponseSolverConfig::default()
        };
        let cases: [(&str, &[(u8, [f64; 3])], u8); 3] = [
            (
                "H2O",
                &[
                    (8, [0.18, -0.04, 0.12]),
                    (1, [1.96, 0.17, 0.51]),
                    (1, [-0.29, 1.70, 0.34]),
                ],
                1,
            ),
            (
                "NH2",
                &[
                    (7, [0.18, -0.04, 0.12]),
                    (1, [1.96, 0.17, 0.51]),
                    (1, [-0.19, 1.70, 0.34]),
                ],
                2,
            ),
            (
                "HSCl",
                &[
                    (16, [0.0, 0.1, 0.05]),
                    (17, [3.75, -0.3, 0.6]),
                    (1, [-0.9, 2.3, -0.5]),
                ],
                1,
            ),
        ];
        for (name, rows, multiplicity) in cases {
            let state = state(rows, multiplicity);
            let (chi, star) = uniform_field_response(&state, &config, true).unwrap();
            assert!(star.converged);
            let london = magnetizability_with_config(
                &state,
                &state.scc_options,
                MagneticModel::LondonPhasePlusTmag,
                ExchangeAntisym::production(),
                &config,
            )
            .unwrap();
            let mut error = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    error = error.max((chi[a][b] - london.chi[a][b]).abs());
                }
            }
            println!(
                "{name}: star {:?}\n  London {:?}\n  error {error:e}, idempotency {:e}",
                chi, london.chi, star.torus_defect
            );
            assert!(
                error < 1e-9 * london.isotropic().abs().max(1e-3),
                "{name}: {error:e}"
            );
            assert!(star.torus_defect < 1e-10);
        }
    }
}
