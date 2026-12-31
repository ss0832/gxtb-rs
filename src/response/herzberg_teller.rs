// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Herzberg–Teller: the geometry derivative of an excited state's transition
//! dipole, for every root of every molecular TD track.
//!
//! The spectrum's transition dipole is the contraction of the root's property
//! vector `V₊` (`X` for TDA, `X+Y` for RPA) with the AO dipole integrals in
//! the ov block,
//!
//! ```text
//!   μ_{0I} = s Σ_σ ⟨V₊^σ, μ_MO^σ⟩,   μ_MO^σ = C^{σᵀ} μ_AO C^σ,
//! ```
//!
//! with `s = √2` on one closed-shell singlet block and `s = 1` over the two
//! spins of an open shell. In the parallel-transport gauge of the
//! excited-state Hessian
//!
//! ```text
//!   dμ_{0I}/dR_b = s Σ_σ [ ⟨V₊^b, μ_MO⟩ + ⟨V₊, U^{bᵀ}μ_MO + μ_MO U^b + Cᵀ μ_AO^{(b)} C⟩ ],
//! ```
//!
//! where `V₊^b` is the amplitude response of [`super::td_response`] (projected
//! CG on the lowest TDA root, MINRES above it and for every RPA root), `U^b`
//! the completed CPHF leg, and `μ_AO^{(b)}` the derivative of the AO dipole
//! integrals from the Jet matrix builder, whose value slot is checked against
//! the production integrals. A closed-shell triplet has no spin-free
//! transition dipole at any geometry, so its derivatives are exact zeros.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, refuse_smeared_reference};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::builder::{
    CartesianOverlapSeed, JetDirections, MaterializeMask, MatrixKind, MomentGauge, materialize,
};
use crate::jet::seed::Direction;
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::assembly_2np1::{nuclear_first_order_legs, nuclear_first_order_legs_unrestricted};
use super::excited_hessian::{
    UnrestrictedOrbitals, frobenius, isolated_td_root, normalized_root, read_slot,
    restricted_orbitals, td_spectrum_with_neighbors, td1_scope, unrestricted_orbitals,
};
use super::kernel_jet::{FrozenKernelJet, KernelDirection};
use super::quartic_force::{
    FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR, frozen_parallel_concurrency, ordered_parallel_map,
};
use super::solver::ResponseSystem;
use super::solver_config::ResponseSolverConfig;
use super::td_response::{
    CompletedLeg, amplitude_geometry_response, amplitude_geometry_response_minres, complete_leg,
    rpa_amplitude_geometry_response, symmetric_transition_density, uhf_amplitude_geometry_response,
    uhf_rpa_amplitude_geometry_response,
};
use super::tda::OvSpace;
use super::{TdMethod, TdOptions, TdSpin};

/// The Herzberg–Teller derivatives of one root. The root's sign is arbitrary:
/// `dipole_gradient` carries the sign of the reported transition dipole, and
/// the phase-free `d|μ_{0I}|²/dR` and `df/dR = ⅔(ω^b |μ|² + ω d|μ|²/dR)` are
/// returned beside it.
#[derive(Clone, Debug)]
pub struct TransitionDipoleDerivatives {
    /// The root's excitation energy (Eh).
    pub omega: f64,
    /// The transition dipole `μ_{0I}` (a.u.), reassembled from the root's
    /// amplitude and checked against the spectrum's.
    pub transition_dipole: [f64; 3],
    /// `ω^b` per Cartesian coordinate (Eh/bohr), by the `U^b` route.
    pub omega_gradient: Vec<f64>,
    /// `dμ_{0I,α}/dR_b` per coordinate `b` (a.u./bohr).
    pub dipole_gradient: Vec<[f64; 3]>,
    /// `d|μ_{0I}|²/dR_b` per coordinate (phase-free).
    pub square_gradient: Vec<f64>,
    /// `df/dR_b` of the length-gauge oscillator strength `f = ⅔ ω |μ|²`.
    pub oscillator_strength_gradient: Vec<f64>,
    /// The worst orthogonality defect over the amplitude responses.
    pub amplitude_orthogonality: f64,
    /// Every response solve converged (design §2.2).
    pub converged: bool,
    /// The largest relative residual over those solves.
    pub max_residual: f64,
    /// Every `WARNING [cpscf]` line of every solve.
    pub warnings: Vec<String>,
}

/// The solver report shared by the CPHF legs and the amplitude responses.
struct Solves {
    converged: bool,
    max_residual: f64,
    orthogonality: f64,
    warnings: Vec<String>,
}

impl Solves {
    fn absorb(&mut self, converged: bool, residual: f64, orthogonality: f64, warnings: &[String]) {
        self.converged &= converged;
        self.max_residual = self.max_residual.max(residual);
        self.orthogonality = self.orthogonality.max(orthogonality);
        self.warnings.extend(warnings.iter().cloned());
    }
}

/// One spin block of the transition: its orbitals, property vector and
/// completed CPHF legs, with the property vector's response per coordinate.
struct TransitionBlock {
    orbitals: Matrix,
    vplus: Matrix,
    legs: Vec<CompletedLeg>,
    vplus_rate: Vec<Matrix>,
}

/// The spin blocks of a transition, the factor `s` of the module docs, and
/// `ω^b`.
struct Transition {
    blocks: Vec<TransitionBlock>,
    factor: f64,
    omega_gradient: Vec<f64>,
}

/// The Herzberg–Teller derivatives of root `state_index` (module docs):
/// closed-shell TDA and RPA, singlet and triplet, and open-shell UHF-TDA and
/// UHF-RPA, every isolated root of a molecule.
///
/// # Errors
/// A periodic cell (the length-gauge transition dipole itself is undefined
/// there), the antisym-exchange research flag, a Fermi-smeared reference, a
/// root that is not isolated; a transition dipole that does not reassemble to
/// the spectrum's; a moment-builder value slot that does not reproduce the
/// production dipole integrals; the solver and Jet errors.
pub fn transition_dipole_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
    state_index: usize,
    config: &ResponseSolverConfig,
) -> Result<TransitionDipoleDerivatives> {
    scf_options.refuse_moving_shifts("the geometry derivative of a transition dipole")?;
    const WHAT: &str = "the Herzberg–Teller transition-dipole derivative";
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(format!(
            "{WHAT}: the length-gauge transition dipole ⟨0|r|I⟩ is not defined in a periodic \
             cell, so it has no geometry derivative; a cell's spectrum reports velocity-gauge \
             strengths only"
        )));
    }
    td1_scope(WHAT, td, config)?;
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    refuse_smeared_reference(&generated.electronic_state, WHAT)?;
    let spectrum = td_spectrum_with_neighbors(&mut generated, &options, td, state_index)?;
    let root = isolated_td_root(&spectrum, state_index, WHAT)?;
    let omega = root.omega;
    let ndof = 3 * molecule.len();
    let mut solves = Solves {
        converged: true,
        max_residual: spectrum.max_residual,
        orthogonality: 0.0,
        warnings: Vec::new(),
    };
    if !spectrum.unrestricted && td.spin == TdSpin::Triplet {
        let (_, gradient) =
            super::excited_state_gradient(calculator, molecule, scf_options, td, state_index)?;
        return Ok(TransitionDipoleDerivatives {
            omega,
            transition_dipole: [0.0; 3],
            omega_gradient: gradient.excitation_gradient.into_iter().flatten().collect(),
            dipole_gradient: vec![[0.0; 3]; ndof],
            square_gradient: vec![0.0; ndof],
            oscillator_strength_gradient: vec![0.0; ndof],
            amplitude_orthogonality: 0.0,
            converged: gradient.converged,
            max_residual: solves.max_residual,
            warnings: gradient.warnings,
        });
    }
    let target = Target {
        calculator,
        molecule,
        options: &options,
        method: td.method,
        state_index,
        omega,
        amplitudes: &root.amplitudes,
        config,
    };
    let transition = if spectrum.unrestricted {
        target.unrestricted(&mut generated, &mut solves)?
    } else {
        target.restricted(&mut generated, &mut solves)?
    };

    // The transition dipole reassembled from the amplitude — checked against
    // the spectrum's (the same object through two code paths).
    let dipole_ao = super::dipole::ao_dipole_matrices(&generated.scc_potential)?;
    let mut dipole_mo: Vec<Vec<Matrix>> = Vec::with_capacity(transition.blocks.len());
    let mut transition_dipole = [0.0_f64; 3];
    for block in &transition.blocks {
        let c = &block.orbitals;
        let operators: Vec<Matrix> = dipole_ao
            .iter()
            .map(|operator| c.transpose().mul(operator)?.mul(c))
            .collect::<Result<_>>()?;
        for (axis, operator) in operators.iter().enumerate() {
            transition_dipole[axis] += transition.factor * frobenius(&block.vplus, operator)?;
        }
        dipole_mo.push(operators);
    }
    let reported = root.transition_dipole;
    let dipole_scale = reported.iter().fold(1.0e-8_f64, |m, v| m.max(v.abs()));
    // The RPA pair is renormalized onto V₋ = ωΔ⁻¹V₊, which moves V₊ by the
    // eigensolver residual.
    let tolerance = 1.0e-10 * dipole_scale + 10.0 * spectrum.max_residual;
    if transition_dipole
        .iter()
        .zip(&reported)
        .any(|(a, b)| !((a - b).abs() <= tolerance))
    {
        return Err(GxtbError::InvalidInput(format!(
            "transition_dipole_derivatives: the transition dipole reassembled from the root's \
             amplitude ({transition_dipole:?}) differs from the spectrum's ({reported:?})"
        )));
    }

    let geometry = DipoleGeometry::new(calculator, molecule, &options, &generated, &dipole_ao)?;
    let mut dipole_gradient = vec![[0.0_f64; 3]; ndof];
    for b in 0..ndof {
        let mu_geo = geometry.derivative(b)?;
        for (block, operators) in transition.blocks.iter().zip(&dipole_mo) {
            let u = &block.legs[b].rotation;
            let c = &block.orbitals;
            for axis in 0..3 {
                // dμ_MO/dR_b = U^{bᵀ} μ_MO + μ_MO U^b + Cᵀ μ_AO^{(b)} C.
                let mut rate = u.transpose().mul(&operators[axis])?;
                rate.add_assign(&operators[axis].mul(u)?)?;
                rate.add_assign(&c.transpose().mul(&mu_geo[axis])?.mul(c)?)?;
                dipole_gradient[b][axis] += transition.factor
                    * (frobenius(&block.vplus_rate[b], &operators[axis])?
                        + frobenius(&block.vplus, &rate)?);
            }
        }
    }
    let mu2: f64 = transition_dipole.iter().map(|v| v * v).sum();
    let square_gradient: Vec<f64> = dipole_gradient
        .iter()
        .map(|rate| {
            2.0 * transition_dipole
                .iter()
                .zip(rate)
                .map(|(a, b)| a * b)
                .sum::<f64>()
        })
        .collect();
    let oscillator_strength_gradient = transition
        .omega_gradient
        .iter()
        .zip(&square_gradient)
        .map(|(omega_b, square_b)| 2.0 / 3.0 * (omega_b * mu2 + omega * square_b))
        .collect();
    Ok(TransitionDipoleDerivatives {
        omega,
        transition_dipole,
        omega_gradient: transition.omega_gradient,
        dipole_gradient,
        square_gradient,
        oscillator_strength_gradient,
        amplitude_orthogonality: solves.orthogonality,
        converged: solves.converged,
        max_residual: solves.max_residual,
        warnings: solves.warnings,
    })
}

/// The root whose amplitude response is solved.
struct Target<'a> {
    calculator: &'a GxtbCalculator,
    molecule: &'a Molecule,
    options: &'a GeneratedScfOptions,
    method: TdMethod,
    state_index: usize,
    omega: f64,
    amplitudes: &'a [f64],
    config: &'a ResponseSolverConfig,
}

impl Target<'_> {
    fn complete(
        propagator: &OccVirtResponsePropagator,
        raw: &[super::FirstOrderLeg],
    ) -> Result<Vec<CompletedLeg>> {
        raw.iter()
            .enumerate()
            .map(|(b, leg)| complete_leg(propagator, leg, b))
            .collect()
    }

    /// The closed-shell singlet transition.
    fn restricted(
        &self,
        generated: &mut GeneratedScfState,
        solves: &mut Solves,
    ) -> Result<Transition> {
        let (propagator, density) = restricted_orbitals(generated)?;
        let space = OvSpace::from_propagator(&propagator);
        let flat = normalized_root(self.method, &space.gaps, self.omega, self.amplitudes)?;
        let vplus = space.unflatten(&flat, propagator.num_orbitals());
        let d_sym = symmetric_transition_density(&propagator, &vplus)?;
        let system = ResponseSystem::molecular_restricted(&propagator)?;
        let (raw, status) = nuclear_first_order_legs(
            self.calculator,
            self.molecule,
            self.options,
            generated,
            &propagator,
            &system,
            self.config,
        )?;
        solves.absorb(status.converged, status.max_residual, 0.0, &[]);
        let legs = Self::complete(&propagator, &raw)?;
        let coordinates: Vec<usize> = (0..legs.len()).collect();
        let kernel_geometry = {
            let engine = FrozenKernelJet::new(
                self.calculator,
                self.molecule,
                self.options,
                generated,
                &density,
            );
            ordered_parallel_map(
                &coordinates,
                frozen_parallel_concurrency(density.nrows(), FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR),
                |&b| {
                    let mut unit = vec![[0.0; 3]; self.molecule.len()];
                    unit[b / 3][b % 3] = 1.0;
                    Ok(engine
                        .kernel_first_order(&unit, KernelDirection::Closed(&d_sym))?
                        .swap_remove(0))
                },
            )?
        };
        let mut omega_gradient = Vec::with_capacity(legs.len());
        let mut vplus_rate = Vec::with_capacity(legs.len());
        for (leg, k_geo) in legs.iter().zip(&kernel_geometry) {
            let (rate, omega_b) = match self.method {
                TdMethod::Rpa => {
                    let r = rpa_amplitude_geometry_response(
                        generated,
                        self.options,
                        &propagator,
                        &space,
                        TdSpin::Singlet,
                        leg,
                        &vplus,
                        self.omega,
                        k_geo,
                        self.config,
                    )?;
                    solves.absorb(r.converged, r.residual, r.orthogonality, &r.warnings);
                    (r.vplus, r.omega_derivative)
                }
                TdMethod::Tda => {
                    let r = if self.state_index == 0 {
                        amplitude_geometry_response(
                            generated,
                            self.options,
                            &propagator,
                            &space,
                            TdSpin::Singlet,
                            leg,
                            &vplus,
                            self.omega,
                            k_geo,
                            self.config,
                        )?
                    } else {
                        amplitude_geometry_response_minres(
                            generated,
                            self.options,
                            &propagator,
                            &space,
                            TdSpin::Singlet,
                            leg,
                            &vplus,
                            self.omega,
                            k_geo,
                            self.config,
                        )?
                    };
                    solves.absorb(r.converged, r.residual, r.orthogonality, &r.warnings);
                    (r.amplitude, r.omega_derivative)
                }
            };
            vplus_rate.push(rate);
            omega_gradient.push(omega_b);
        }
        Ok(Transition {
            blocks: vec![TransitionBlock {
                orbitals: propagator.orbital_coefficients.clone(),
                vplus,
                legs,
                vplus_rate,
            }],
            factor: std::f64::consts::SQRT_2,
            omega_gradient,
        })
    }

    /// The open-shell transition, `α` then `β`.
    fn unrestricted(
        &self,
        generated: &mut GeneratedScfState,
        solves: &mut Solves,
    ) -> Result<Transition> {
        let UnrestrictedOrbitals {
            system,
            spaces: [alpha_space, beta_space],
            densities: [pa, pb],
            ..
        } = unrestricted_orbitals(generated)?;
        let gaps: Vec<f64> = alpha_space
            .gaps
            .iter()
            .chain(&beta_space.gaps)
            .copied()
            .collect();
        let flat = normalized_root(self.method, &gaps, self.omega, self.amplitudes)?;
        let (alpha_flat, beta_flat) = flat.split_at(alpha_space.dim());
        let vplus = [
            alpha_space.unflatten(alpha_flat, system.alpha.num_orbitals()),
            beta_space.unflatten(beta_flat, system.beta.num_orbitals()),
        ];
        let d_sym = [
            symmetric_transition_density(&system.alpha, &vplus[0])?,
            symmetric_transition_density(&system.beta, &vplus[1])?,
        ];
        let response_system = ResponseSystem::molecular_unrestricted(&system)?;
        let (raw, status) = nuclear_first_order_legs_unrestricted(
            self.calculator,
            self.molecule,
            self.options,
            generated,
            &system,
            &response_system,
            self.config,
        )?;
        solves.absorb(status.converged, status.max_residual, 0.0, &[]);
        let legs = [
            Self::complete(&system.alpha, &raw[0])?,
            Self::complete(&system.beta, &raw[1])?,
        ];
        let ndof = legs[0].len();
        let coordinates: Vec<usize> = (0..ndof).collect();
        let mut density = pa.clone();
        density.add_assign(&pb)?;
        let kernel_geometry = {
            let engine = FrozenKernelJet::new(
                self.calculator,
                self.molecule,
                self.options,
                generated,
                &density,
            );
            ordered_parallel_map(
                &coordinates,
                frozen_parallel_concurrency(
                    density.nrows(),
                    2 * FROZEN_PAIR_WORK_BYTES_PER_AO_PAIR,
                ),
                |&b| {
                    let mut unit = vec![[0.0; 3]; ndof / 3];
                    unit[b / 3][b % 3] = 1.0;
                    engine.kernel_first_order(
                        &unit,
                        KernelDirection::Spin(&d_sym[0], &d_sym[1]),
                    )
                },
            )?
        };
        let mut omega_gradient = Vec::with_capacity(ndof);
        let mut rates: [Vec<Matrix>; 2] = [Vec::with_capacity(ndof), Vec::with_capacity(ndof)];
        for (b, k_geo) in kernel_geometry.iter().enumerate() {
            let leg_pair = [&legs[0][b], &legs[1][b]];
            let roots = [&vplus[0], &vplus[1]];
            let k_geo = [&k_geo[0], &k_geo[1]];
            let ([alpha, beta], omega_b) = match self.method {
                TdMethod::Rpa => {
                    let r = uhf_rpa_amplitude_geometry_response(
                        generated,
                        self.options,
                        &system,
                        &alpha_space,
                        &beta_space,
                        leg_pair,
                        roots,
                        self.omega,
                        k_geo,
                        &pa,
                        &pb,
                        self.config,
                    )?;
                    solves.absorb(r.converged, r.residual, r.orthogonality, &r.warnings);
                    (r.vplus, r.omega_derivative)
                }
                TdMethod::Tda => {
                    let r = uhf_amplitude_geometry_response(
                        generated,
                        self.options,
                        &system,
                        &alpha_space,
                        &beta_space,
                        leg_pair,
                        roots,
                        self.omega,
                        self.state_index == 0,
                        k_geo,
                        &pa,
                        &pb,
                        self.config,
                    )?;
                    solves.absorb(r.converged, r.residual, r.orthogonality, &r.warnings);
                    (r.amplitudes, r.omega_derivative)
                }
            };
            rates[0].push(alpha);
            rates[1].push(beta);
            omega_gradient.push(omega_b);
        }
        let blocks = [&system.alpha, &system.beta]
            .into_iter()
            .zip(vplus)
            .zip(legs)
            .zip(rates)
            .map(
                |(((propagator, vplus), legs), vplus_rate)| TransitionBlock {
                    orbitals: propagator.orbital_coefficients.clone(),
                    vplus,
                    legs,
                    vplus_rate,
                },
            )
            .collect();
        Ok(Transition {
            blocks,
            factor: 1.0,
            omega_gradient,
        })
    }
}

/// The derivative of the production AO dipole integrals along one Cartesian
/// coordinate, from the Jet builder's fixed-origin moment kind.
struct DipoleGeometry<'a> {
    seed: CartesianOverlapSeed,
    dipole_ao: &'a [Matrix; 3],
    /// Centre and atom of each AO: the metric's diagonal regularizer sits
    /// there, so its first moment moves with the atom.
    ao_centers: Vec<([f64; 3], usize)>,
    diagonal_shift: f64,
    atoms: usize,
}

impl<'a> DipoleGeometry<'a> {
    fn new(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &GeneratedScfState,
        dipole_ao: &'a [Matrix; 3],
    ) -> Result<Self> {
        let mut ao_centers = vec![([0.0; 3], 0); dipole_ao[0].nrows()];
        for shell in &generated.scc_potential.shells {
            ao_centers[shell.ao_offset..shell.ao_offset + shell.ao_count]
                .fill((shell.center, shell.atom_index));
        }
        Ok(Self {
            seed: CartesianOverlapSeed::build(&calculator.parameters, molecule, options)?,
            dipole_ao,
            ao_centers,
            diagonal_shift: options.overlap_diagonal_shift,
            atoms: molecule.len(),
        })
    }

    fn derivative(&self, b: usize) -> Result<[Matrix; 3]> {
        let mut pattern = vec![[0.0; 3]; self.atoms];
        pattern[b / 3][b % 3] = 1.0;
        let dirs = JetDirections::new(vec![Direction::Cartesian(pattern)], 1)?;
        let geometry = self.seed.seed::<1, 1, 2>(&dirs)?;
        let mut out: Vec<Matrix> = Vec::with_capacity(3);
        for axis in 0..3 {
            let mut power = [0usize; 3];
            power[axis] = 1;
            let builder = self.seed.builder(
                &geometry,
                MatrixKind::Moment {
                    power,
                    gauge: MomentGauge::Origin,
                },
            )?;
            let set = materialize(&builder, &MaterializeMask::<1>::exactly(vec![[0], [1]])?)?;
            let value = read_slot(&set.derivative(&[0]), "the AO dipole integrals")?;
            let reference = &self.dipole_ao[axis];
            let mut defect = 0.0_f64;
            for i in 0..value.nrows() {
                for j in 0..value.ncols() {
                    let regularizer = if i == j {
                        self.diagonal_shift * self.ao_centers[i].0[axis]
                    } else {
                        0.0
                    };
                    defect = defect.max((value[(i, j)] + regularizer - reference[(i, j)]).abs());
                }
            }
            if !(defect <= 1.0e-10 * reference.max_abs().max(1.0e-8)) {
                return Err(GxtbError::InvalidInput(format!(
                    "the Jet moment builder's value slot differs from the production AO dipole \
                     integrals by {defect:.3e} (axis {axis})"
                )));
            }
            let mut derivative = read_slot(&set.derivative(&[1]), "the AO dipole derivative")?;
            if axis == b % 3 {
                for (i, (_, atom)) in self.ao_centers.iter().enumerate() {
                    if *atom == b / 3 {
                        derivative[(i, i)] += self.diagonal_shift;
                    }
                }
            }
            out.push(derivative);
        }
        Ok([out.remove(0), out.remove(0), out.remove(0)])
    }
}
