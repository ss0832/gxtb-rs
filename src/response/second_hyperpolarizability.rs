// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Static SECOND hyperpolarizability `γ = −∂⁴E/∂F⁴` by the analytic `2n+2`
//! assembly — analytic γ (design §5 (the 2n+1/2n+2 assembly), §13 row 2; theory §6).
//!
//! ```text
//!   γ_{αβγδ} = −∂⁴E/∂F_α∂F_β∂F_γ∂F_δ = ∂β_{βγδ}/∂F_α = ∂²α_{γδ}/∂F_α∂F_β
//! ```
//!
//! # Cost: nine response solves for the WHOLE tensor
//!
//! `2n+2` with `n = 1` means the fourth derivative needs the response only to
//! SECOND order: three `U^{F}` and six `U^{(F F')}`. All 81 components come
//! out of the same nine solves — [`GAMMA`]`.solve_count(_) = 9`, independent
//! of the molecule — and the six `P^{(F_αF_β)}_UU` blocks, the nine
//! `g[P^{F_k},P^{F_l}]`, the ten distinct `h[P^{F_b},P^{F_c},P^{F_d}]` and the
//! six kernel images are hoisted out of the component loop.
//!
//! # Sign
//!
//! `β = −∂³E/∂F³` ([`crate::response::hyperpolarizability`]) and
//! `α_{λκ} = −∂²E/∂F_λ∂F_κ` ([`crate::response::polarizability`]) — the same
//! sign convention carries one order up, so `γ = −E⁽⁴⁾` and `γ = ∂β/∂F`
//! without an extra sign. That relation is the first cross gate.
//!
//! # Applicability
//!
//! A supplied static electric field sets the reference for the fourth
//! derivative. The density responds self-consistently to the total field.
//! Each external field operator is independent of that bias. The analytic
//! calculation and its model-specific requirements are checked in
//! [`analytic_second_hyperpolarizability_applies`].
//!
//! # Gates (design §13 row γ, theory §6.4)
//!
//! | gate | tolerance | what it pins |
//! |---|---|---|
//! | `γ` vs the field difference of the ANALYTIC `β` | rel ≤1e-3 | the whole `2n+2` chain against a `2n+1` chain one order lower, with the step halved and the ratio reported |
//! | `γ_αααα` vs the 4th central energy difference (Richardson, ratio in `[3.5,4.5]`) | rel ≤5e-2 | the absolute scale, with no response machinery at all in the reference |
//! | Kleinman symmetry | rel ≤1e-8 | 81 components from a NON-symmetric assembly |
//! | `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` | rel ≤1e-8 | the pairing term is the symmetric form `−δx·L_xx x^{(cd)}` |
//! | `U_vv := 0` invariance | rel ≤1e-12 | only occupied columns enter |
//! | `h` vs `∂g/∂P`, the registry channel set | see `fourth_kernel` | the new fourth-order kernel |

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::assembly_2np1::{
    AssemblyOptions, SecondOrderPairObjects, SolveStatus, field_first_order_legs,
    restricted_system, second_order_pair_objects,
};
use crate::response::assembly_2np2::{
    FourthOrderFrozen, PAIRINGS, SLOT_PAIRS, UuBlock, VariationObjects, fourth_derivative,
    pairing_term,
};
use crate::response::fourth_kernel::restricted_h_trilinear;
use crate::response::observables::GAMMA;
use crate::response::perturbation::Provenance;
use crate::response::second_order::{
    FieldSecondOrder, FirstOrderLeg, frozen_pair_objects, second_order_field_responses_from_state,
};
use crate::response::solver::ResponseSystem;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::restricted_g_bilinear;

/// The six unordered Cartesian field pairs, in the order
/// [`crate::response::second_order::FieldSecondOrder::pairs`] produces them.
const AXIS_PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Position of the unordered axis pair `{a, b}` in [`AXIS_PAIRS`].
fn axis_pair_index(a: usize, b: usize) -> Result<usize> {
    let key = if a <= b { (a, b) } else { (b, a) };
    AXIS_PAIRS
        .iter()
        .position(|pair| *pair == key)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "second hyperpolarizability: ({a}, {b}) is not a Cartesian field pair"
            ))
        })
}

/// Controls of [`static_second_hyperpolarizability_with_options`].
#[derive(Clone, Debug, Default)]
pub struct GammaOptions {
    /// Response-solver controls of the three first-order and six second-order
    /// field solves.
    pub solver: ResponseSolverConfig,
    /// The assembly's convergence policy (design §2.2).
    pub assembly: AssemblyOptions,
}

/// Static second hyperpolarizability.
#[derive(Clone, Debug)]
pub struct SecondHyperpolarizability {
    /// `tensor[α][β][γ][δ]` in atomic units (`e⁴a₀⁴Eh⁻³`).
    pub tensor: [[[[f64; 3]; 3]; 3]; 3],
    /// Every response solve behind the tensor converged (design §2.2).
    pub converged: bool,
    /// Worst relative CG residual over every solve involved.
    pub max_cg_residual: f64,
    /// Every `WARNING [cpscf]` line, verbatim (nothing swallowed).
    pub warnings: Vec<String>,
    /// Response solves spent: `3` first-order + `6` second-order = `9`, for
    /// the whole tensor and independently of the atom count.
    pub solve_count: usize,
    /// [`Provenance::Analytic`] when every solve converged, the
    /// [`Provenance::Unconverged`] of the worst one otherwise (design §2.2,
    /// §15(h)).
    pub provenance: Provenance,
    /// Worst RELATIVE violation of `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})`
    /// over all 21 unordered pairs of field pairs (theory §6.1).
    ///
    /// Reported rather than assumed: the identity holds because both sides
    /// equal `−x^{(ab)}·L_xx x^{(cd)}`, and the two ARE computed from
    /// different arithmetic (different variation, different legs), so the
    /// residual is a genuine error bar on the second-order responses.
    pub pairing_asymmetry: f64,
}

impl SecondHyperpolarizability {
    /// `|γ|` over all 81 components — the scale any tolerance is read against.
    pub fn max_abs(&self) -> f64 {
        let mut worst = 0.0f64;
        for cube in &self.tensor {
            for plane in cube {
                for row in plane {
                    for value in row {
                        worst = worst.max(value.abs());
                    }
                }
            }
        }
        worst
    }

    /// Worst violation of FULL index symmetry, relative to the largest
    /// component.
    ///
    /// `γ` is a fourth derivative of a smooth function, so in the STATIC
    /// limit it is symmetric under every permutation of `αβγδ` — Kleinman
    /// symmetry. The assembly is written non-symmetrically
    /// ([`crate::response::assembly_2np2`]: slot 0 is the trace slot of `h`,
    /// each pairing puts its first pair in the `K` trace and uses it as the
    /// variation), so the 24 permutations come from genuinely different
    /// arithmetic and this is a measurement, not an identity.
    pub fn permutation_asymmetry(&self) -> f64 {
        let scale = self.max_abs();
        if scale <= 0.0 {
            return 0.0;
        }
        let mut worst = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let reference = self.tensor[a][b][c][d];
                        // The four indices as a multiset determine the value;
                        // compare against every rearrangement of THESE four.
                        for permuted in permutations([a, b, c, d]) {
                            let other =
                                self.tensor[permuted[0]][permuted[1]][permuted[2]][permuted[3]];
                            worst = worst.max((reference - other).abs());
                        }
                    }
                }
            }
        }
        worst / scale
    }

    /// The conventional isotropic (parallel) average
    ///
    /// ```text
    ///   γ_∥ = (1/15) Σ_{α,β} ( γ_ααββ + γ_αβαβ + γ_αββα )
    /// ```
    ///
    /// — the scalar an EFISH / third-harmonic experiment reports for a freely
    /// rotating molecule, in atomic units. **Convention**: this is the
    /// `1/15` "gamma parallel" form; a fully index-symmetric `γ` makes the
    /// three orderings equal, so it reduces to `(1/5) Σ_{αβ} γ_ααββ`, but the
    /// three-term form is written out because the assembly does NOT impose
    /// index symmetry (see [`Self::permutation_asymmetry`]) and averaging over
    /// the three orderings is what the definition says.
    pub fn isotropic_average(&self) -> f64 {
        let mut sum = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                sum += self.tensor[a][a][b][b] + self.tensor[a][b][a][b] + self.tensor[a][b][b][a];
            }
        }
        sum / 15.0
    }
}

/// The 24 permutations of four indices.
fn permutations(indices: [usize; 4]) -> Vec<[usize; 4]> {
    let mut out = Vec::with_capacity(24);
    for i in 0..4 {
        for j in 0..4 {
            if j == i {
                continue;
            }
            for k in 0..4 {
                if k == i || k == j {
                    continue;
                }
                let l = 6 - i - j - k;
                out.push([indices[i], indices[j], indices[k], indices[l]]);
            }
        }
    }
    out
}

/// Check whether this molecular reference supports analytic gamma.
pub fn analytic_second_hyperpolarizability_applies(
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<()> {
    analytic_second_hyperpolarizability_scope(molecule, scf_options)
}

/// Common model scope of static and frequency-dependent second hyperpolarizabilities.
/// The frequency-resolved entry points also check their frequency arguments.
pub fn analytic_second_hyperpolarizability_scope(
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            // "the position operator is ill-defined in a cell" is the
            // PRE-the periodic electric-field response reason, and the periodic electric-field response removed it: `dfpt::dk_sternheimer`
            // builds the periodic field operator Omega(k) = C^H X(k) C + i U^k
            // and `dfpt::field` delivers eps_infinity and Z* from it. What is
            // missing for gamma is the HIGHER-ORDER field machinery, which
            // design §6 lists explicitly (a review).
            feature: "the static second hyperpolarizability under PBC. The periodic field \
                      operator EXISTS (the d/dk Omega(k) of dfpt::dk_sternheimer, the periodic electric-field response, \
                      which already gives eps_infinity, Z* and the Berry polarization); what \
                      is missing is the higher-order field machinery gamma needs — pair \
                      solves of U^(FF) on the k stack, the field derivative of Omega itself \
                      (a d_k U^F Sternheimer), supercell-folded third- and fourth-order \
                      kernels, and a periodic 2n+2 assembly"
                .to_string(),
            stage: "the periodic electric-field response (design §6)".to_string(),
        });
    }
    let class = scf_options.reference_class_for(molecule);
    if !(class.is_restricted() || class.is_unrestricted()) {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "second hyperpolarizability of the {} reference",
                class.label()
            ),
            stage: "collinear electric response".into(),
        });
    }
    super::hyperpolarizability::require_fixed_basis_for_nonlinear_response(
        scf_options.iterate_qvszp_basis_charges,
        "second hyperpolarizability",
        "third",
    )?;
    // At fixed geometry the electric dipole couples linearly to the field.
    // All higher pure-field derivatives of the bare coupling vanish at any
    // bias. The Fock, orbitals and relaxed responses here are those of the
    // biased self-consistent state.
    // The network predicts parameters at fixed nuclear geometry; its field
    // derivatives vanish. The SCF and all kernels use the shifted potential.
    // ALPB and bare CPCM contribute the linear charge kernel. The variational
    // CPCM-X state also contributes its nonlinear restoring density kernels.
    // The post-SCF restoration instead differentiates an additive energy on
    // the conductor density.
    if crate::solvation::cpcmx_post::requested(scf_options) {
        crate::solvation::cpcmx_post::electric::require_static_reference(molecule, scf_options, 4)?;
    }
    Ok(())
}

/// The fully-analytic static `γ` with the default solver and the default
/// (refusing) convergence policy. The 2n+2 route has nine response solves.
/// Post-SCF CPCM-X adds conductor Taylor solves through fourth order.
///
/// # Errors
/// The typed scope refusals of
/// [`analytic_second_hyperpolarizability_applies`], any SCF / response
/// failure, or an unconverged solve under the default policy.
pub fn static_second_hyperpolarizability(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
) -> Result<SecondHyperpolarizability> {
    static_second_hyperpolarizability_with_options(
        calculator,
        molecule,
        scf_options,
        &GammaOptions::default(),
    )
}

/// [`static_second_hyperpolarizability`] with explicit solver and assembly
/// controls.
///
/// # Errors
/// See [`static_second_hyperpolarizability`].
pub fn static_second_hyperpolarizability_with_options(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    gamma_options: &GammaOptions,
) -> Result<SecondHyperpolarizability> {
    analytic_second_hyperpolarizability_applies(molecule, options)?;
    let options = &crate::nn::path::fitted(options, molecule)?;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    crate::response::degenerate_shell::warn_derivatives(&generated, "second hyperpolarizability");
    static_gamma_from_state(&mut generated, options, gamma_options)
}

pub(super) fn static_gamma_from_state(
    generated: &mut crate::GeneratedScfState,
    options: &GeneratedScfOptions,
    gamma_options: &GammaOptions,
) -> Result<SecondHyperpolarizability> {
    super::hyperpolarizability::require_fixed_basis_for_nonlinear_response(
        super::polarizability::has_iterated_basis(generated, options),
        "second hyperpolarizability",
        "third",
    )?;
    if crate::solvation::cpcmx_post::requested(options) {
        use crate::solvation::cpcmx_post::electric;
        let restoration = electric::static_correction(
            generated,
            options,
            4,
            &gamma_options.solver,
            &gamma_options.assembly,
        )?;
        let conductor = electric::conductor_options(options);
        let mut gamma = static_gamma_from_state(generated, &conductor, gamma_options)?;
        for (a, cube) in gamma.tensor.iter_mut().enumerate() {
            for (b, plane) in cube.iter_mut().enumerate() {
                for (c, row) in plane.iter_mut().enumerate() {
                    for (d, value) in row.iter_mut().enumerate() {
                        *value += restoration.dipole_derivative([a, b, c, d]);
                    }
                }
            }
        }
        gamma.converged &= restoration.report.converged;
        gamma.max_cg_residual = gamma.max_cg_residual.max(restoration.report.max_residual);
        gamma.solve_count += restoration.solve_count;
        if !gamma.converged {
            let conductor_iterations = match gamma.provenance {
                Provenance::Unconverged { iterations, .. } => iterations,
                _ => 0,
            };
            gamma.provenance = Provenance::Unconverged {
                residual: gamma.max_cg_residual,
                iterations: conductor_iterations + restoration.report.iterations,
            };
        }
        gamma.warnings.extend(restoration.report.warnings);
        gamma.warnings.push(
            "MODEL [CPCM-X post-SCF] The static gamma includes Taylor restoration on the conductor density. The pairing diagnostic measures the conductor response.".into(),
        );
        return Ok(gamma);
    }
    if generated
        .electronic_state
        .electronic_kt
        .is_some_and(|kt| kt > 0.0)
    {
        use super::dynamic_beta::damped;
        let (response, warnings) =
            damped::equilibrium::tensor(generated, options, 3, &gamma_options.solver)?;
        response
            .status
            .check("static thermal gamma", &gamma_options.assembly)?;
        return Ok(SecondHyperpolarizability {
            tensor: std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    std::array::from_fn(|c| {
                        std::array::from_fn(|d| response.values[27 * a + 9 * b + 3 * c + d].re)
                    })
                })
            }),
            converged: response.status.converged,
            max_cg_residual: response.status.max_residual,
            solve_count: response.count,
            warnings,
            provenance: response.status.provenance(),
            pairing_asymmetry: damped::symmetry(&response.values, &[0.0; 4]).overall,
        });
    }
    if generated.reference_class().is_unrestricted() {
        use super::dynamic_hyperpolarizability::{
            DynamicGammaOptions, FrequencyPlan, GammaFrequencies,
        };
        let plan = FrequencyPlan::new(&GammaFrequencies::static_limit());
        let controls = DynamicGammaOptions {
            solver: gamma_options.solver,
            assembly: gamma_options.assembly,
            ..DynamicGammaOptions::default()
        };
        let result = super::dynamic_open_shell::gamma_tensor_open_shell(
            generated, options, &controls, &plan,
        )?;
        return Ok(SecondHyperpolarizability {
            tensor: result.tensor,
            converged: result.converged,
            max_cg_residual: result.max_residual,
            solve_count: result.solve_count,
            warnings: result.warnings,
            provenance: if result.converged {
                Provenance::Analytic
            } else {
                Provenance::Unconverged {
                    residual: result.max_residual,
                    iterations: 0,
                }
            },
            pairing_asymmetry: result.static_pairing_asymmetry.ok_or_else(|| {
                GxtbError::InvalidInput("Missing static gamma pairing diagnostic".into())
            })?,
        });
    }
    let solve_count = GAMMA.solve_count(generated.scc_potential.molecule.len());
    let finished =
        second_order_field_responses_from_state(generated, options, &gamma_options.solver)?;
    let (propagator, system) = restricted_system(generated)?;
    let legs = field_first_order_legs(generated, options, &propagator, &finished)?;
    assemble_gamma(
        generated,
        options,
        gamma_options,
        &finished,
        &propagator,
        &system,
        &legs,
        solve_count,
    )
}

/// The assembly proper, split out so the `U_vv := 0` gauge gate can re-run the
/// WHOLE chain (pair objects, variations, `2n+2` assembly) on legs whose
/// virtual columns were filled with noise.
#[allow(clippy::too_many_arguments)]
fn assemble_gamma(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    gamma_options: &GammaOptions,
    finished: &FieldSecondOrder,
    propagator: &OccVirtResponsePropagator,
    system: &ResponseSystem<f64>,
    legs: &[FirstOrderLeg],
    solve_count: usize,
) -> Result<SecondHyperpolarizability> {
    if legs.len() < 3 {
        return Err(GxtbError::DimensionMismatch {
            context: "second hyperpolarizability: first-order field legs".to_string(),
            expected: "3 Cartesian axes".to_string(),
            actual: format!("{} legs", legs.len()),
        });
    }
    let frozen = FourthOrderFrozen::field_quadruple()?;

    // --- the six second-order pairs, completed (U^{(ab)}, P^{(ab)}, ε^{(ab)}_o)
    let mut status = SolveStatus {
        converged: finished.converged,
        max_residual: finished.max_cg_residual,
        iterations: finished.polarizability.iterations,
    };
    let mut pairs: Vec<SecondOrderPairObjects> = Vec::with_capacity(6);
    for (alpha, beta) in AXIS_PAIRS {
        let response = finished
            .pairs
            .iter()
            .find(|pair| pair.axes == (alpha, beta))
            .ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "second hyperpolarizability: the second-order field pair ({alpha}, {beta}) is \
                     missing from the response"
                ))
            })?;
        let frozen_pair = frozen_pair_objects(
            None,
            legs[alpha].id,
            legs[beta].id,
            &legs[alpha].density,
            &legs[beta].density,
        )?;
        let objects = second_order_pair_objects(
            generated,
            options,
            propagator,
            system,
            &legs[alpha],
            &legs[beta],
            &frozen_pair,
            &response.response,
        )?;
        status = status.and(objects.status);
        pairs.push(objects);
    }

    // --- everything that needs the MUTABLE potential (the response kernel) ---
    let (uu_blocks, variations) = {
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let mut kernel = |dp: &Matrix| -> Result<Matrix> {
            cpscf_analytic_kernel_apply(state, potential, options, dp)
        };
        let mut uu_blocks = Vec::with_capacity(6);
        let mut variations = Vec::with_capacity(6);
        for (index, (alpha, beta)) in AXIS_PAIRS.into_iter().enumerate() {
            uu_blocks.push(UuBlock::new(
                propagator,
                &legs[alpha],
                &legs[beta],
                &mut kernel,
            )?);
            variations.push(VariationObjects::new(
                propagator,
                &pairs[index],
                &mut kernel,
            )?);
        }
        (uu_blocks, variations)
    };

    // --- the hoisted kernels (shared borrows only from here on) --------------
    let state = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let mut g_table: Vec<Vec<Matrix>> = Vec::with_capacity(3);
    for k in 0..3 {
        let mut row = Vec::with_capacity(3);
        for l in 0..3 {
            row.push(restricted_g_bilinear(
                state,
                potential,
                options,
                &legs[k].density,
                &legs[l].density,
            )?);
        }
        g_table.push(row);
    }
    // `h` is totally symmetric, so only the 10 sorted triples are built.
    let mut h_values: Vec<Matrix> = Vec::with_capacity(10);
    let mut h_index = [[[usize::MAX; 3]; 3]; 3];
    for b in 0..3 {
        for c in b..3 {
            for d in c..3 {
                let slot = h_values.len();
                h_values.push(restricted_h_trilinear(
                    state,
                    potential,
                    options,
                    &legs[b].density,
                    &legs[c].density,
                    &legs[d].density,
                )?);
                for permuted in [
                    [b, c, d],
                    [b, d, c],
                    [c, b, d],
                    [c, d, b],
                    [d, b, c],
                    [d, c, b],
                ] {
                    h_index[permuted[0]][permuted[1]][permuted[2]] = slot;
                }
            }
        }
    }

    // The hoisted tables are looked up by the IDENTITY of the leg density the
    // assembly hands in — the same discipline `analytic_hyperpolarizability`
    // uses for its hoisted `g`. An unrecognised matrix is a contract
    // violation and a typed error, never a silently wrong kernel.
    let axis_of = |m: &Matrix| (0..3).find(|&axis| std::ptr::eq(m, &legs[axis].density));
    let mut g = |x: &Matrix, y: &Matrix| -> Result<Matrix> {
        match (axis_of(x), axis_of(y)) {
            (Some(k), Some(l)) => Ok(g_table[k][l].clone()),
            _ => Err(GxtbError::InvalidInput(
                "second hyperpolarizability: the 2n+2 assembly asked g[·,·] for a density that is \
                 not one of the three first-order field legs; the hoisted table does not answer \
                 that question"
                    .to_string(),
            )),
        }
    };
    let mut h = |x: &Matrix, y: &Matrix, z: &Matrix| -> Result<Matrix> {
        match (axis_of(x), axis_of(y), axis_of(z)) {
            (Some(b), Some(c), Some(d)) => Ok(h_values[h_index[b][c][d]].clone()),
            _ => Err(GxtbError::InvalidInput(
                "second hyperpolarizability: the 2n+2 assembly asked h[·,·,·] for a density that \
                 is not one of the three first-order field legs"
                    .to_string(),
            )),
        }
    };

    // --- the pairing identity, measured over all 21 unordered pair-pairs ----
    let mut pairing_worst = 0.0f64;
    let mut pairing_scale = 0.0f64;
    for p in 0..6 {
        for q in p..6 {
            let (a, b) = AXIS_PAIRS[p];
            let (c, d) = AXIS_PAIRS[q];
            let left = pairing_term(propagator, &variations[p], &legs[c], &legs[d], &mut g)?;
            let right = pairing_term(propagator, &variations[q], &legs[a], &legs[b], &mut g)?;
            pairing_worst = pairing_worst.max((left - right).abs());
            pairing_scale = pairing_scale.max(left.abs()).max(right.abs());
        }
    }
    let pairing_asymmetry = if pairing_scale > 0.0 {
        pairing_worst / pairing_scale
    } else {
        0.0
    };

    // --- the 81 components ---------------------------------------------------
    let mut tensor = [[[[0.0f64; 3]; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 0..3 {
                    let axes = [a, b, c, d];
                    let mut uu_slot = [0usize; 6];
                    for (n, (pair, _)) in SLOT_PAIRS.iter().enumerate() {
                        uu_slot[n] = axis_pair_index(axes[pair.0], axes[pair.1])?;
                    }
                    let uu = [
                        &uu_blocks[uu_slot[0]],
                        &uu_blocks[uu_slot[1]],
                        &uu_blocks[uu_slot[2]],
                        &uu_blocks[uu_slot[3]],
                        &uu_blocks[uu_slot[4]],
                        &uu_blocks[uu_slot[5]],
                    ];
                    let mut variation_slot = [0usize; 3];
                    for (n, pairing) in PAIRINGS.iter().enumerate() {
                        let (i, j) = pairing[0];
                        variation_slot[n] = axis_pair_index(axes[i], axes[j])?;
                    }
                    let variation_refs = [
                        &variations[variation_slot[0]],
                        &variations[variation_slot[1]],
                        &variations[variation_slot[2]],
                    ];
                    let e4 = fourth_derivative(
                        propagator,
                        [&legs[a], &legs[b], &legs[c], &legs[d]],
                        uu,
                        variation_refs,
                        &frozen,
                        &mut g,
                        &mut h,
                        status,
                        &gamma_options.assembly,
                    )?;
                    // γ = −∂⁴E/∂F⁴ (module docs).
                    tensor[a][b][c][d] = -e4;
                }
            }
        }
    }
    for (a, cube) in tensor.iter().enumerate() {
        for plane in cube {
            for row in plane {
                for value in row {
                    if !value.is_finite() {
                        return Err(GxtbError::InvalidInput(format!(
                            "non-finite analytic γ component in block {a}"
                        )));
                    }
                }
            }
        }
    }

    Ok(SecondHyperpolarizability {
        tensor,
        converged: status.converged,
        max_cg_residual: status.max_residual,
        warnings: finished.warnings.clone(),
        solve_count,
        provenance: status.provenance(),
        pairing_asymmetry,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::assembly_2np1::ThirdOrderFrozen;
    use crate::response::assembly_2np1::third_derivative;
    use crate::response::polarizability::{
        field_coupling_operators, static_polarizability_and_response_with_config,
    };
    use crate::response::second_order::field_first_order_legs_from_parts;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water molecule")
    }

    /// Hydrogen sulfide (bohr), bent — a heavier centre with d-type shells,
    /// the second molecule of every the 2n+1 assembly gate.
    fn hydrogen_sulfide() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 16,
                    position: [0.02, 0.0, -0.19],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.83, 1.62],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.05, -1.80, 1.66],
                },
            ],
            0,
        )
        .expect("H2S")
    }

    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        options
    }

    fn gamma(molecule: &Molecule) -> SecondHyperpolarizability {
        static_second_hyperpolarizability(&calculator(), molecule, &tight_options())
            .expect("analytic γ")
    }

    /// The ANALYTIC `β` (symmetric `2n+1`, three solves) at an arbitrary base
    /// field — the reference of the `γ = ∂β/∂F` gate.
    ///
    /// This repeats the body of
    /// `crate::response::hyperpolarizability::analytic_hyperpolarizability_with_options`
    /// WITHOUT its `analytic_beta_applies` guard, which refuses a finite
    /// applied field. The field coupling operator `h^{F_γ}` is `P`- and
    /// `F`-independent (`GeneratedSccPotential::field_coupling_fock` reads
    /// only geometry), and every `(F,F,F)` frozen object stays a proven zero
    /// at a finite base field, so the same assembly is the right one there.
    /// It lives in the test module precisely because that extension is a
    /// GATE, not a production claim.
    fn analytic_beta_at_field(molecule: &Molecule, field: [f64; 3]) -> [[[f64; 3]; 3]; 3] {
        let mut options = tight_options();
        options.electric_field = Some(field);
        let mut generated = calculator()
            .generate_scf_state(molecule, options.clone())
            .expect("finite-field SCF");
        let solver = ResponseSolverConfig::default();
        let (polarizability, first_order) =
            static_polarizability_and_response_with_config(&mut generated, &options, &solver)
                .expect("field response");
        assert!(polarizability.converged, "β reference: CPHF");
        let (propagator, _system) = restricted_system(&generated).expect("system");
        let density_total = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let field_operators =
            field_coupling_operators(&mut generated.scc_potential, &density_total)
                .expect("field operators");
        let amplitudes = first_order
            .u_restricted
            .clone()
            .expect("restricted amplitudes");
        let legs = field_first_order_legs_from_parts(
            &mut generated,
            &options,
            &propagator,
            &field_operators,
            &first_order.dp_dfield,
            &amplitudes,
        )
        .expect("field legs");
        let frozen = ThirdOrderFrozen::field_triple().expect("field triple");
        let mut beta = [[[0.0f64; 3]; 3]; 3];
        for b in 0..3 {
            for c in 0..3 {
                let g_bc = restricted_g_bilinear(
                    &generated.electronic_state,
                    &generated.scc_potential,
                    &options,
                    &legs[b].density,
                    &legs[c].density,
                )
                .expect("g[P^b, P^c]");
                let mut g = |_: &Matrix, _: &Matrix| -> Result<Matrix> { Ok(g_bc.clone()) };
                for a in 0..3 {
                    let e3 = third_derivative(
                        &propagator,
                        [&legs[a], &legs[b], &legs[c]],
                        &frozen,
                        &mut g,
                        SolveStatus::clean(),
                        &AssemblyOptions::default(),
                    )
                    .expect("E^(3)");
                    beta[a][b][c] = -e3;
                }
            }
        }
        beta
    }

    fn tensor_max(t: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
        let mut worst = 0.0f64;
        for cube in t {
            for plane in cube {
                for row in plane {
                    for v in row {
                        worst = worst.max(v.abs());
                    }
                }
            }
        }
        worst
    }

    // -- gate (a): γ vs the field difference of the ANALYTIC β ----------------

    /// design §13 row γ, gate 1: `γ_{αβγδ} = ∂β_{βγδ}/∂F_α` to `1e-3` relative.
    /// The step is HALVED and the ratio reported, so the residual is shown to
    /// be the difference route's own `O(h²)` truncation and not a defect of
    /// the `2n+2` assembly.
    #[test]
    fn gamma_matches_the_field_difference_of_the_analytic_beta() {
        for (label, molecule) in [("water", water()), ("H2S", hydrogen_sulfide())] {
            let analytic = gamma(&molecule);
            assert!(analytic.converged, "{label}: nine solves");
            assert_eq!(analytic.solve_count, 9, "{label}: solve count");
            let scale = analytic.max_abs();
            assert!(scale > 1.0, "{label}: |γ|max = {scale:.3e} (vacuous)");
            eprintln!(
                "analytic γ {label}: |γ|max = {scale:.6e}, γ_zzzz = {:+.6e}, γ_xxxx = {:+.6e}, \
                 γ_zzxx = {:+.6e}, γ_∥ = {:+.6e}, Kleinman {:.3e}, pairing {:.3e}",
                analytic.tensor[2][2][2][2],
                analytic.tensor[0][0][0][0],
                analytic.tensor[2][2][0][0],
                analytic.isotropic_average(),
                analytic.permutation_asymmetry(),
                analytic.pairing_asymmetry,
            );

            let mut previous: Option<f64> = None;
            let mut best = f64::INFINITY;
            for step in [4.0e-3, 2.0e-3] {
                let mut worst = 0.0f64;
                for alpha in 0..3 {
                    let mut plus_field = [0.0; 3];
                    plus_field[alpha] = step;
                    let mut minus_field = [0.0; 3];
                    minus_field[alpha] = -step;
                    let plus = analytic_beta_at_field(&molecule, plus_field);
                    let minus = analytic_beta_at_field(&molecule, minus_field);
                    for b in 0..3 {
                        for c in 0..3 {
                            for d in 0..3 {
                                let difference = (plus[b][c][d] - minus[b][c][d]) / (2.0 * step);
                                worst =
                                    worst.max((analytic.tensor[alpha][b][c][d] - difference).abs());
                            }
                        }
                    }
                }
                let relative = worst / scale;
                match previous {
                    Some(previous) => eprintln!(
                        "analytic γ gate(a) {label}: step {step:.1e} rel {relative:.3e} \
                         (halving ratio {:.2})",
                        previous / relative
                    ),
                    None => {
                        eprintln!("analytic γ gate(a) {label}: step {step:.1e} rel {relative:.3e}")
                    }
                }
                previous = Some(relative);
                best = best.min(relative);
            }
            assert!(best <= 1.0e-3, "{label}: γ vs dβ/dF is {best:.3e} relative");
        }
    }

    // -- gate (b): γ_αααα vs the fourth energy difference ----------------------

    /// The total energy at a uniform applied field (the field term is part of
    /// the assembled energy, `calculator/assembly.rs`).
    fn energy_at_field(molecule: &Molecule, field: [f64; 3]) -> f64 {
        let mut options = tight_options();
        options.electric_field = if field == [0.0; 3] { None } else { Some(field) };
        calculator()
            .calculate_with_generated_scf(molecule, options)
            .expect("finite-field SCF")
            .energy
            .total()
    }

    /// design §13 row γ, gate 2: the DIAGONAL component against the five-point
    /// fourth central energy difference
    ///
    /// ```text
    ///   ∂⁴E/∂F⁴ ≈ [E(2h) − 4E(h) + 6E(0) − 4E(−h) + E(−2h)] / h⁴   (error O(h²))
    /// ```
    ///
    /// with `γ_αααα = −∂⁴E/∂F_α⁴`. Richardson-ARBITRATED: the three steps
    /// `h, h/2, h/4` must show the `O(h²)` ratio `[3.5, 4.5]`, otherwise the
    /// stencil is round-off- or kink-dominated and the comparison would be
    /// meaningless. The tolerance is `5e-2` because this stencil is noisy —
    /// a fourth difference of an energy divided by `h⁴`.
    #[test]
    fn gamma_matches_the_fourth_energy_difference() {
        for (label, molecule, axis) in [
            ("water", water(), 2usize),
            ("H2S", hydrogen_sulfide(), 2usize),
        ] {
            let analytic = gamma(&molecule);
            let reference = analytic.tensor[axis][axis][axis][axis];
            assert!(
                reference.abs() > 1.0,
                "{label}: γ_αααα = {reference:.3e} (vacuous)"
            );
            let base = energy_at_field(&molecule, [0.0; 3]);
            let energy = |t: f64| {
                let mut field = [0.0; 3];
                field[axis] = t;
                energy_at_field(&molecule, field)
            };
            let fourth = |h: f64| {
                (energy(2.0 * h) - 4.0 * energy(h) + 6.0 * base - 4.0 * energy(-h)
                    + energy(-2.0 * h))
                    / h.powi(4)
            };
            let h = 2.0e-2;
            let (d_h, d_h2, d_h4) = (fourth(h), fourth(0.5 * h), fourth(0.25 * h));
            let ratio = (d_h - d_h2) / (d_h2 - d_h4);
            let richardson = (4.0 * d_h2 - d_h) / 3.0;
            let gamma_fd = -richardson;
            let relative = (reference - gamma_fd).abs() / reference.abs();
            eprintln!(
                "analytic γ gate(b) {label}: γ_{axis}{axis}{axis}{axis} analytic {reference:+.6e} vs \
                 4th-E-FD {gamma_fd:+.6e} (rel {relative:.3e}); D4(h) {:+.6e} D4(h/2) {:+.6e} \
                 D4(h/4) {:+.6e} ratio {ratio:.3}",
                -d_h, -d_h2, -d_h4
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "{label}: the fourth-difference stencil is not in its O(h²) regime \
                 (ratio {ratio:.3}); the comparison would be meaningless"
            );
            assert!(
                relative <= 5.0e-2,
                "{label}: γ vs the fourth energy difference is {relative:.3e} relative"
            );
        }
    }

    // -- gate (c): Kleinman symmetry and the pairing identity ------------------

    /// `γ` is fully index-symmetric in the static limit, and the assembly does
    /// NOT impose it (module docs). Both the permutation asymmetry and the
    /// pairing identity `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})` are asserted
    /// here as the tensor's own error bars.
    #[test]
    fn the_gamma_tensor_is_kleinman_symmetric_and_the_pairing_identity_holds() {
        for (label, molecule) in [("water", water()), ("H2S", hydrogen_sulfide())] {
            let analytic = gamma(&molecule);
            let scale = analytic.max_abs();
            let kleinman = analytic.permutation_asymmetry();
            eprintln!(
                "analytic γ gate(c) {label}: |γ|max {scale:.6e}, Kleinman asymmetry {kleinman:.3e}, \
                 pairing asymmetry {:.3e}",
                analytic.pairing_asymmetry
            );
            assert!(scale > 1.0, "{label}: vacuous");
            assert!(kleinman <= 1.0e-8, "{label}: Kleinman {kleinman:.3e}");
            assert!(
                analytic.pairing_asymmetry <= 1.0e-8,
                "{label}: pairing identity violated by {:.3e}",
                analytic.pairing_asymmetry
            );
        }
    }

    // -- gate (d): U_vv := 0 invariance ---------------------------------------

    fn random_matrix(n: usize, seed: u64, scale: f64) -> Matrix {
        let mut state = seed.max(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        };
        let mut m = Matrix::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                m[(r, c)] = scale * next();
            }
        }
        m
    }

    /// theory §6: only the OCCUPIED columns of every rotation enter, so the
    /// `vv` and `ov` gauge is irrelevant. The whole chain — pair objects,
    /// second-order multipliers, variations, assembly — is re-run on legs
    /// whose `vv`/`ov` blocks were filled with noise.
    #[test]
    fn the_assembly_ignores_the_virtual_columns() {
        let options = tight_options();
        let mut generated = calculator()
            .generate_scf_state(&water(), options.clone())
            .expect("SCF");
        let solver = ResponseSolverConfig::default();
        let finished = second_order_field_responses_from_state(&mut generated, &options, &solver)
            .expect("field response");
        let (propagator, system) = restricted_system(&generated).expect("system");
        let legs =
            field_first_order_legs(&mut generated, &options, &propagator, &finished).expect("legs");
        let gamma_options = GammaOptions::default();
        let reference = assemble_gamma(
            &mut generated,
            &options,
            &gamma_options,
            &finished,
            &propagator,
            &system,
            &legs,
            9,
        )
        .expect("reference γ");

        let n = propagator.num_orbitals();
        let occupied = propagator.occupied_indices();
        let virtuals = propagator.virtual_indices();
        let mut gauged = legs.clone();
        for (axis, leg) in gauged.iter_mut().enumerate() {
            let noise = random_matrix(n, 0xC7C7 + axis as u64, 0.5);
            for &p in &virtuals {
                for &q in &virtuals {
                    leg.rotation[(p, q)] = noise[(p, q)];
                }
                for &i in &occupied {
                    leg.rotation[(i, p)] = noise[(i, p)];
                }
            }
        }
        // NON-VACUITY: the noise really did land on the legs the assembly is
        // about to consume. Without this a gate that reported an exact 0.0
        // could not be told apart from one whose perturbation never arrived.
        let mut gauge_change = 0.0f64;
        for (leg, original) in gauged.iter().zip(legs.iter()) {
            for r in 0..n {
                for c in 0..n {
                    gauge_change =
                        gauge_change.max((leg.rotation[(r, c)] - original.rotation[(r, c)]).abs());
                }
            }
        }
        assert!(
            gauge_change > 1.0e-2,
            "the vv/ov noise never reached the legs ({gauge_change:.3e}) — vacuous gauge gate"
        );
        let gauged_gamma = assemble_gamma(
            &mut generated,
            &options,
            &gamma_options,
            &finished,
            &propagator,
            &system,
            &gauged,
            9,
        )
        .expect("gauged γ");

        let scale = tensor_max(&reference.tensor);
        let mut worst = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        worst = worst.max(
                            (reference.tensor[a][b][c][d] - gauged_gamma.tensor[a][b][c][d]).abs(),
                        );
                    }
                }
            }
        }
        eprintln!(
            "analytic γ gate(d) U_vv/U_ov gauge invariance: {:.3e} (|γ|max = {scale:.3e})",
            worst / scale
        );
        assert!(scale > 1.0, "vacuous");
        assert!(
            worst / scale <= 1.0e-12,
            "gauge dependence {:.3e}",
            worst / scale
        );
    }

    // -- the pairing term against the 2n+1 assembly code path -----------------------------

    /// `assembly_2np2::pairing_term` is the theory §4 third-derivative formula
    /// with the third index replaced by the variation `δx`, so routing the
    /// SAME quantity through the 2n+1 assembly `assembly_2np1::third_derivative` — with a
    /// leg whose rotation is `U^{(ab)}_{·o}`, whose Fock is `K[P^δ]`, whose
    /// multiplier is `ε^{(ab)}_o` and whose metric response is zero — must
    /// give the same number. This is what pins the local MO helpers of
    /// `assembly_2np2` against the private originals in `assembly_2np1`.
    #[test]
    fn the_pairing_term_matches_the_2np1_third_derivative_on_a_variation_leg() {
        let options = tight_options();
        let mut generated = calculator()
            .generate_scf_state(&water(), options.clone())
            .expect("SCF");
        let solver = ResponseSolverConfig::default();
        let finished = second_order_field_responses_from_state(&mut generated, &options, &solver)
            .expect("field response");
        let (propagator, system) = restricted_system(&generated).expect("system");
        let legs =
            field_first_order_legs(&mut generated, &options, &propagator, &finished).expect("legs");

        let mut pairs = Vec::with_capacity(6);
        for (alpha, beta) in AXIS_PAIRS {
            let response = finished
                .pairs
                .iter()
                .find(|pair| pair.axes == (alpha, beta))
                .expect("pair");
            let frozen_pair = frozen_pair_objects(
                None,
                legs[alpha].id,
                legs[beta].id,
                &legs[alpha].density,
                &legs[beta].density,
            )
            .expect("frozen pair");
            pairs.push(
                second_order_pair_objects(
                    &mut generated,
                    &options,
                    &propagator,
                    &system,
                    &legs[alpha],
                    &legs[beta],
                    &frozen_pair,
                    &response.response,
                )
                .expect("pair objects"),
            );
        }
        let variations = {
            let state = &generated.electronic_state;
            let potential = &mut generated.scc_potential;
            let mut kernel = |dp: &Matrix| -> Result<Matrix> {
                cpscf_analytic_kernel_apply(state, potential, &options, dp)
            };
            pairs
                .iter()
                .map(|pair| {
                    VariationObjects::new(&propagator, pair, &mut kernel).expect("variation")
                })
                .collect::<Vec<_>>()
        };

        let frozen = ThirdOrderFrozen::field_triple().expect("field triple");
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for (p, (alpha, beta)) in AXIS_PAIRS.into_iter().enumerate() {
            for c in 0..3 {
                for d in 0..3 {
                    let g_cd = restricted_g_bilinear(
                        &generated.electronic_state,
                        &generated.scc_potential,
                        &options,
                        &legs[c].density,
                        &legs[d].density,
                    )
                    .expect("g");
                    let mut g = |_: &Matrix, _: &Matrix| -> Result<Matrix> { Ok(g_cd.clone()) };
                    let native =
                        pairing_term(&propagator, &variations[p], &legs[c], &legs[d], &mut g)
                            .expect("ρ native");
                    // The same ρ through the 2n+1 assembly: slot 0 is the
                    // variation, carried as a leg whose explicit-λ objects are
                    // all zero (the field label is what makes the frozen
                    // triple's proven zeros the right ones — the variation's
                    // frozen objects are zero for the SAME reason).
                    let variation_leg = FirstOrderLeg {
                        id: legs[alpha].id,
                        rotation: variations[p].rotation.clone(),
                        fock_mo: variations[p].fock_mo.clone(),
                        overlap_mo: Matrix::zeros(
                            propagator.num_orbitals(),
                            propagator.num_orbitals(),
                        ),
                        multiplier_mo: variations[p].multiplier_mo.clone(),
                        density: variations[p].density.clone(),
                    };
                    let routed = third_derivative(
                        &propagator,
                        [&variation_leg, &legs[c], &legs[d]],
                        &frozen,
                        &mut g,
                        SolveStatus::clean(),
                        &AssemblyOptions::default(),
                    )
                    .expect("ρ via 2n+1");
                    worst = worst.max((native - routed).abs());
                    scale = scale.max(native.abs());
                    let _ = beta;
                }
            }
        }
        eprintln!(
            "analytic γ ρ native vs assembly_2np1::third_derivative: {worst:.3e} (scale {scale:.3e})"
        );
        assert!(scale > 1.0e-6, "ρ ~ zero (vacuous)");
        assert!(
            worst <= 1.0e-12 * scale,
            "the local MO helpers drifted from assembly_2np1: {worst:.3e}"
        );
    }

    // -- the hoisting contract -------------------------------------------------

    /// The hoisted `P^{(ij)}_UU` blocks and their kernel images are the ones a
    /// fresh build produces, BIT FOR BIT — the check that makes the
    /// out-of-loop hoist legitimate (the same discipline the 2n+1 assembly applies to its
    /// carried `g[P^a,P^b]`).
    #[test]
    fn the_hoisted_uu_blocks_are_bit_identical_to_fresh_builds() {
        let options = tight_options();
        let mut generated = calculator()
            .generate_scf_state(&water(), options.clone())
            .expect("SCF");
        let solver = ResponseSolverConfig::default();
        let finished = second_order_field_responses_from_state(&mut generated, &options, &solver)
            .expect("field response");
        let (propagator, _system) = restricted_system(&generated).expect("system");
        let legs =
            field_first_order_legs(&mut generated, &options, &propagator, &finished).expect("legs");
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let mut kernel = |dp: &Matrix| -> Result<Matrix> {
            cpscf_analytic_kernel_apply(state, potential, &options, dp)
        };
        for (alpha, beta) in AXIS_PAIRS {
            let first = UuBlock::new(&propagator, &legs[alpha], &legs[beta], &mut kernel)
                .expect("hoisted block");
            let second = UuBlock::new(&propagator, &legs[alpha], &legs[beta], &mut kernel)
                .expect("fresh block");
            assert!(
                first.density.max_abs() > 0.0,
                "P^({alpha}{beta})_UU is identically zero (vacuous)"
            );
            for (a, b) in [
                (&first.density, &second.density),
                (&first.kernel, &second.kernel),
            ] {
                for r in 0..a.nrows() {
                    for c in 0..a.ncols() {
                        assert_eq!(
                            a[(r, c)].to_bits(),
                            b[(r, c)].to_bits(),
                            "pair ({alpha}, {beta}) element ({r}, {c})"
                        );
                    }
                }
            }
        }
    }

    // -- policy ---------------------------------------------------------------

    /// Every inapplicable configuration is a TYPED stage refusal naming what
    /// is missing — never a silent zero and never a finite-difference
    /// substitute (there is none at fourth order).
    #[test]
    fn inapplicable_configurations_are_typed_stage_refusals() {
        let base = tight_options();
        let mut with_field = base.clone();
        with_field.electric_field = Some([0.0, 0.0, 1.0e-3]);
        analytic_second_hyperpolarizability_applies(&water(), &with_field)
            .expect("biased molecular response");
        let mut with_solvation = base.clone();
        with_solvation.solvation = Some(
            crate::solvation::SolvationRequest::from_solvent_name("data/parameters", "water")
                .expect("water solvation parameters"),
        );
        analytic_second_hyperpolarizability_applies(&water(), &with_solvation)
            .expect("quadratic ALPB solvent response");
        let mut restoring = base.clone();
        restoring.solvation = Some(
            crate::solvation::SolvationRequest::cpcmx_from_solvent_name(
                "data/parameters",
                "water",
                crate::solvation::cpcmx::CpcmxMode::SelfConsistent,
            )
            .unwrap(),
        );
        analytic_second_hyperpolarizability_applies(&water(), &restoring)
            .expect("self-consistent CPCM-X supports fixed-geometry electric response");
        let mut post_scf = restoring.clone();
        let restoring_options = post_scf.solvation.as_mut().unwrap().cpcmx.as_mut().unwrap();
        std::sync::Arc::make_mut(restoring_options).mode =
            crate::solvation::cpcmx::CpcmxMode::PostScf;
        analytic_second_hyperpolarizability_applies(&water(), &post_scf)
            .expect("post-SCF CPCM-X supports closed-shell static electric response");
        // The applicable configuration really is applicable (non-vacuity: a
        // predicate that refused everything would pass the loop above).
        analytic_second_hyperpolarizability_applies(&water(), &base)
            .expect("water at zero field is applicable");
        let radical = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [0., 0., 1.83],
                },
            ],
            0,
            2,
        )
        .expect("OH doublet");
        analytic_second_hyperpolarizability_applies(&radical, &base)
            .expect("collinear open shell is applicable");
        analytic_second_hyperpolarizability_applies(&radical, &post_scf)
            .expect("post-SCF CPCM-X supports collinear open-shell static electric response");
        post_scf.iterate_qvszp_basis_charges = true;
        let error = analytic_second_hyperpolarizability_applies(&radical, &post_scf)
            .expect_err("the third-order basis-charge relaxation is unavailable");
        assert!(matches!(
            error,
            GxtbError::NotImplemented { stage, .. }
                if stage == "nonlinear response of the basis-charge fixed point"
        ));
    }

    /// design §2.2: an unconverged response is REFUSED by default and returned
    /// (flagged, with the warnings kept) under `allow_unconverged`.
    #[test]
    fn an_unconverged_response_is_refused_unless_allowed() {
        let mut capped = ResponseSolverConfig::default();
        capped.max_iterations = 1;
        let refusing = GammaOptions {
            solver: capped,
            assembly: AssemblyOptions::default(),
        };
        let error = static_second_hyperpolarizability_with_options(
            &calculator(),
            &water(),
            &tight_options(),
            &refusing,
        )
        .expect_err("unconverged γ is refused");
        let message = error.to_string();
        eprintln!("analytic γ convergence refusal: {message}");
        assert!(message.contains("UNCONVERGED"), "{message}");
        assert!(message.contains("allow_unconverged"), "{message}");

        let allowing = GammaOptions {
            solver: capped,
            assembly: AssemblyOptions {
                allow_unconverged: true,
            },
        };
        let result = static_second_hyperpolarizability_with_options(
            &calculator(),
            &water(),
            &tight_options(),
            &allowing,
        )
        .expect("allowed");
        assert!(!result.converged);
        assert!(matches!(result.provenance, Provenance::Unconverged { .. }));
        assert!(
            !result.warnings.is_empty(),
            "the solver warnings were swallowed"
        );
        assert!(result.max_abs().is_finite());
    }

    /// The isotropic average is the `1/15` convention of the doc, checked on a
    /// hand-built fully symmetric tensor where the answer is known in closed
    /// form (`(1/5) Σ_{αβ} γ_ααββ`).
    #[test]
    fn the_isotropic_average_follows_the_stated_convention() {
        let mut tensor = [[[[0.0f64; 3]; 3]; 3]; 3];
        // A symmetric tensor built from an outer product of a vector, so every
        // permutation gives the same number by construction.
        let v = [0.3, -1.1, 2.0];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        tensor[a][b][c][d] = v[a] * v[b] * v[c] * v[d];
                    }
                }
            }
        }
        let result = SecondHyperpolarizability {
            tensor,
            converged: true,
            max_cg_residual: 0.0,
            warnings: Vec::new(),
            solve_count: 9,
            provenance: Provenance::Analytic,
            pairing_asymmetry: 0.0,
        };
        let closed_form: f64 = {
            let square: f64 = v.iter().map(|x| x * x).sum();
            square * square / 5.0
        };
        assert!(
            (result.isotropic_average() - closed_form).abs() <= 1.0e-12 * closed_form.abs(),
            "γ_∥ = {} vs {closed_form}",
            result.isotropic_average()
        );
        assert!(result.permutation_asymmetry() <= 1.0e-15);
    }
}
