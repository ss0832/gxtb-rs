// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §12 (NN-xTB performance) step 1: the mechanism-B/C slopes (`qvszp_exponent_scale`,
//! `cn_covalent_radius`, `eeqbc_chi`, `acp_projector_exponent`) by ADJOINT
//! CONTRACTION, from the adjoints a streamed gradient already traced.
//!
//! # Why a second route
//!
//! [`super::adjoint_jet`] differentiates the frozen Lagrangian
//! `L[P, W; p] = E[P; p] − Tr[W (S(p) − 1)]` along one parameter direction per
//! slot: a Route-A seed (an EEQ-BC Jet solve, the CN sums, every contraction
//! coefficient) and the whole frozen functional, per slot. Measured on caffeine
//! (a recorded run, design §12 (NN-xTB performance)): 110 such evaluations, 8.35 s of a 9.36 s NN-xTB
//! energy + gradient whose g-xTB part is 0.44 s.
//!
//! The same derivative is a CONTRACTION. The streamed gradient holds
//! `∂L/∂M` for every matrix `M` it traces (`CapturedAdjoints`: `∂S` with the
//! `W` Pulay leg and the folded Mulliken-charge potentials, `∂S̃`, the
//! anisotropy, the ACP projector overlap, `γ₂`, `τ₃`, MFX, BOCORR) and the
//! per-atom trace `Σ_M Tr(∂L/∂M · ∂M/∂q_A)` of the q-vSZP basis-charge
//! response. A parameter that moves a matrix, or a per-atom driver, therefore
//! needs `∂M/∂p` on the entries it moves and nothing else:
//!
//! | class | what it moves | contraction |
//! |---|---|---|
//! | `qvszp_exponent_scale` (atom, shell) | the H0-exponent basis of one shell in `S̃` and, when enabled by `ACP_H0BASIS`, the ACP overlap `B` | contract both adjoints with their pair blocks using the scaled exponents and re-normalized H0 contraction |
//! | `acp_projector_exponent` (atom) | the projector rows of that atom | `Tr(A_B ∂B/∂ln ζ)` over those rows |
//! | `eeqbc_chi` (atom) | every q-vSZP basis charge | `λᵀ ∂q/∂χ_B` with one EEQ-BC solve (`crate::formula::eeqbc::eeqbc2025_chi_adjoint`); `λ_A = ∂L/∂q_A` = the matrix chain traces plus the AES moments' own coefficient response (`crate::integrals::aes_moment_basis_driver_adjoint`) |
//! | `cn_covalent_radius` (atom) | the g-xTB erf CN of every neighbour | `r_B Σ_A μ_A ∂CN_A/∂r_B` with `μ_A = ∂L/∂CN_A` assembled from the CN's five consumers below |
//!
//! `μ_A` — the H0 CN is read by the H0 shell levels (`ε_s = ε⁰ + k(CN − CN⁰)`,
//! adjoint from `eht_energy_gradient_components`), the effective hardness
//! `η_s(CN)` inside `γ₂` and `τ₃` (`super::kernel_hubbard::charge_hardness_adjoint`
//! on the traced kernel adjoints), the first-order IPEA potential
//! `μ_s^{IPEA}(CN)`, the repulsion `α(CN)` and the AES dipole-kernel scale
//! `S_μ(CN)`. These are exactly the `cn_h0` reads of the frozen functional
//! (`response::strain_frozen` and the builder's H0 level and `S_μ` chains).
//! Under the GLOBAL q-vSZP basis-CN form (the basis CN is then this CN) the
//! basis-CN chain traces and the AES moments' CN response join `μ`; under the
//! default MCTC-erf form the basis CN reads element radii and no NN class.
//!
//! Every slot is `dL/dt · B'(x)` as in [`super::adjoint_jet`] (`t` the log
//! direction of a multiplicative class, the parameter itself for the additive
//! `eeqbc_chi`), so the two routes produce the same object.
//!
//! # Scope
//!
//! Exactly the streamed gradient's (a closed-shell molecule, the unified
//! exchange) intersected with the Jet route's (no solvent, no external field,
//! no probe override, the cold EEQ-BC basis charges), and no `term_scales`
//! (the traced adjoints carry none). `contracted_route_refusal` states the
//! first failing condition; the Jet route stays the answer there.
//!
//! # Gate
//!
//! `tests::the_contracted_slopes_are_the_jet_functional_slopes`: every slot of
//! the four classes on water and caffeine at a shifted point against
//! [`super::adjoint_jet::jet_energy_gradient`].

use rayon::prelude::*;

use crate::calculator::{CapturedAdjoints, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::integrals::{DerivativeFamily, GeneratedScfOptions, GeneratedScfState, ShellBasis};
use crate::jet::Jet;
use crate::jet::builder::{
    AcpProjectors, JetElementBuilder, MatrixKind, ParameterSeeds, SeededGeometry, ShellCoefficients,
};
use crate::jet::seed::{
    PARAM_ACP_PROJECTOR_EXPONENT, PARAM_CN_COVALENT_RADIUS, PARAM_EEQBC_CHI,
    PARAM_QVSZP_EXPONENT_SCALE,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::nn::bound::bounded_shift_derivative;
use crate::nn::registry::class;
use crate::nn::shifts::NnParameterShifts;

use super::ShiftView;

/// One Jet variable, first order: the parameter direction `t` of one slot.
type J1 = Jet<1, 1, 2>;

/// Two first-order Jet variables: the H0-exponent scale of a pair's left
/// shell (`t0`) and of its right shell (`t1`).
type J2 = Jet<2, 1, 3>;

/// The classes this route produces — the same four as the Jet route.
pub const CONTRACTED_CLASSES: &[&str] = super::adjoint_jet::JET_ADJOINT_CLASSES;

/// Why the contracted route cannot serve `options` for `molecule`, or `None`
/// when it can. The streamed gradient's own screens come first (the adjoints
/// are its), then the Jet route's, then the ones specific to reading traced
/// adjoints.
pub(crate) fn contracted_route_refusal(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Option<String> {
    if molecule.cell().is_some() {
        return Some(
            "the contracted NN slopes are molecular: the EEQ-BC χ and CN radius derivatives \
             are not built over the image sums"
                .to_string(),
        );
    }
    if let Some(reason) = crate::calculator::streaming_refusal(molecule, options) {
        return Some(reason);
    }
    if !calculator.options().term_scales.is_empty() {
        return Some(
            "the contracted NN slopes read the streamed gradient's adjoints, which carry no \
             term scale"
                .to_string(),
        );
    }
    if options.solvation.is_some() {
        return Some("the contracted NN slopes take no implicit solvent".to_string());
    }
    if options.electric_field.is_some() {
        return Some("the contracted NN slopes take no external field".to_string());
    }
    if options.initial_charges.is_some()
        || options.basis_qeff_override.is_some()
        || options.h0_shell_coordination_override.is_some()
    {
        return Some(
            "the contracted NN slopes differentiate the cold EEQ-BC basis charges and the \
             production H0 CN; an override replaces that chain"
                .to_string(),
        );
    }
    if !options.use_mctc_erf_coordination_for_qvszp_basis_cn
        && !options.use_global_coordination_for_qvszp_basis_cn
    {
        return Some(
            "the contracted NN slopes do not take the LOGISTIC q-vSZP basis CN (the Jet \
             reference refuses it too)"
                .to_string(),
        );
    }
    None
}

/// `∂E/∂(raw output)` for the four classes of [`CONTRACTED_CLASSES`], from a
/// streamed gradient's state and [`CapturedAdjoints`] (every other class's
/// column is left at zero).
///
/// # Errors
/// A state converged with a different (or no) shift table; any
/// [`contracted_route_refusal`]; a traced adjoint of the wrong shape, or one
/// that is missing while its term is on.
pub(crate) fn contracted_energy_gradient_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
    captured: &CapturedAdjoints,
    shifts: &NnParameterShifts,
) -> Result<NnParameterShifts> {
    match state.electronic_state.nn_shifts.as_deref() {
        Some(installed) if installed == shifts => {}
        _ => {
            return Err(GxtbError::InvalidInput(
                "the contracted NN adjoint needs the state converged with the SAME shift table \
                 it is asked for (the slopes are taken where the density was converged)"
                    .to_string(),
            ));
        }
    }
    let options = &state.scc_options;
    if let Some(reason) = contracted_route_refusal(calculator, molecule, options) {
        return Err(GxtbError::InvalidInput(reason));
    }
    let _profile = crate::profiler::profile_scope("nn.adjoint_contracted");
    let slopes = ContractedSlopes::new(calculator, molecule, state, captured, shifts)?;
    let mut gradient = NnParameterShifts::zeros(shifts.atom_count(), shifts.shells_per_atom());
    for id in CONTRACTED_CLASSES {
        let Some(values) = shifts.raw(id) else {
            continue;
        };
        let entry = class(id)?;
        let dl_dt = match *id {
            PARAM_QVSZP_EXPONENT_SCALE => slopes.qvszp_exponent_scale(values.len())?,
            PARAM_ACP_PROJECTOR_EXPONENT => slopes.acp_projector_exponent(values.len())?,
            PARAM_EEQBC_CHI => slopes.eeqbc_chi(values.len())?,
            PARAM_CN_COVALENT_RADIUS => slopes.cn_covalent_radius(values.len())?,
            other => {
                return Err(GxtbError::InvalidInput(format!(
                    "the contracted NN adjoint has no route for class '{other}'"
                )));
            }
        };
        let derivatives = values
            .iter()
            .zip(dl_dt.iter())
            .map(|(&x, &slope)| slope * bounded_shift_derivative(x, entry.bound))
            .collect();
        gradient.set(entry.id, derivatives)?;
    }
    Ok(gradient)
}

/// Everything the four slopes read, gathered once.
struct ContractedSlopes<'a> {
    calculator: &'a GxtbCalculator,
    molecule: &'a Molecule,
    state: &'a GeneratedScfState,
    captured: &'a CapturedAdjoints,
    shifts: &'a NnParameterShifts,
    shells: &'a [ShellBasis],
    density: &'a Matrix,
    positions: Vec<[f64; 3]>,
}

impl<'a> ContractedSlopes<'a> {
    fn new(
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        state: &'a GeneratedScfState,
        captured: &'a CapturedAdjoints,
        shifts: &'a NnParameterShifts,
    ) -> Result<Self> {
        let density = state.electronic_state.density.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("the converged state carries no density".to_string())
        })?;
        let shells = state.scc_potential.shells.as_slice();
        if captured.basis_charge.len() != molecule.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "contracted NN adjoint: the captured basis-charge traces".to_string(),
                expected: format!("{} atoms", molecule.len()),
                actual: format!("{} entries", captured.basis_charge.len()),
            });
        }
        Ok(Self {
            calculator,
            molecule,
            state,
            captured,
            shifts,
            shells,
            density,
            positions: molecule.atoms().iter().map(|atom| atom.position).collect(),
        })
    }

    fn shift_view(&self) -> ShiftView<'a> {
        ShiftView::new(self.shifts)
    }

    fn adjoint(&self, family: DerivativeFamily, rows: usize, cols: usize) -> Result<&'a Matrix> {
        let adjoint = self.captured.adjoint(family).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "the streamed gradient traced no {family:?} adjoint, which the contracted NN \
                 slope needs"
            ))
        })?;
        if adjoint.nrows() != rows || adjoint.ncols() != cols {
            return Err(GxtbError::DimensionMismatch {
                context: format!("contracted NN adjoint: the {family:?} adjoint"),
                expected: format!("{rows}x{cols}"),
                actual: format!("{}x{}", adjoint.nrows(), adjoint.ncols()),
            });
        }
        Ok(adjoint)
    }

    fn nao(&self) -> usize {
        self.shells
            .last()
            .map(|shell| shell.ao_offset + shell.ao_count)
            .unwrap_or(0)
    }

    /// The seeded geometry with every leg CONSTANT at the converged state's
    /// values: the base the two exponent classes put their one direction on.
    /// Only the coefficients, the exponent scales and the positions are read
    /// by the two kinds used here; the descriptors are filled for coherence.
    fn base_geometry(&self, projectors: usize) -> SeededGeometry<J1> {
        let constant = |values: &[f64]| values.iter().map(|&v| J1::constant(v)).collect::<Vec<_>>();
        SeededGeometry {
            positions: self
                .positions
                .iter()
                .map(|p| [J1::constant(p[0]), J1::constant(p[1]), J1::constant(p[2])])
                .collect(),
            lattice: None,
            cell: None,
            images: vec![[0, 0, 0]],
            cn_basis: constant(&self.state.basis_cn_input),
            cn_h0: constant(&self.state.coordination.values),
            q_eeq: constant(&self.state.basis_q_input),
            coefficients: self
                .shells
                .iter()
                .map(|shell| ShellCoefficients {
                    raw: constant(&shell.response.coeff),
                    h0: constant(&shell.h0_response.coeff),
                })
                .collect(),
            h0_exponent_scale: vec![J1::constant(1.0); self.shells.len()],
            acp_exponent_scale: vec![J1::constant(1.0); projectors],
            driver_order: 1,
            parameters: ParameterSeeds::default(),
            field: None,
        }
    }

    /// `dL/dt` of every `qvszp_exponent_scale` slot: `Σ_b Tr(A_S̃ ∂S̃_{sb}/∂t_s)`,
    /// `t_s` the log direction of shell `s`'s H0-basis exponent scale (its
    /// contraction re-normalized over the Jet metric of the scaled exponents,
    /// as the Jet seed does). Every shell pair `(a ≤ b)` is evaluated ONCE on
    /// a two-variable Jet — `t0` scales `a`, `t1` scales `b` (both sides of a
    /// diagonal pair ride `t0`) — so a pair's block serves both of its shells'
    /// slots, and no seeded geometry is built per slot. The pair block is the
    /// builder's molecular `S̃` body (`JetElementBuilder`'s scaled image
    /// block, home image), term for term.
    fn qvszp_exponent_scale(&self, slots: usize) -> Result<Vec<f64>> {
        let _scope = crate::profiler::profile_scope("nn.contracted.qvszp");
        let nao = self.nao();
        let adjoint = self.adjoint(DerivativeFamily::ScaledOverlap, nao, nao)?;
        let scales = self.state.scc_options.diatomic_scales;
        let shells = self.shells;
        // Per shell: its scaled H0 exponents and re-normalized contraction
        // with the scale on variable 0 and on variable 1.
        type Seeded = (Vec<J2>, Vec<J2>);
        let seeded: Vec<[Seeded; 2]> = shells
            .par_iter()
            .map(|shell| -> Result<[Seeded; 2]> {
                let make = |variable: usize| -> Result<Seeded> {
                    let scale = J2::constant(1.0) + J2::variable(0.0, variable);
                    let exponents: Vec<J2> = shell
                        .h0_exponents
                        .iter()
                        .map(|&e| J2::constant(e) * scale)
                        .collect();
                    let metric = crate::jet::builder::primitive_metric_jet(
                        &exponents,
                        shell.angular_momentum,
                        shell.center,
                    )?;
                    let raw: Vec<J2> = shell
                        .h0_response
                        .raw
                        .iter()
                        .map(|&value| J2::constant(value))
                        .collect();
                    let coefficients =
                        crate::formula::qvszp::normalize_with_jet_metric(&raw, &metric)?;
                    Ok((exponents, coefficients))
                };
                Ok([make(0)?, make(1)?])
            })
            .collect::<Result<_>>()?;
        let center = |shell: &ShellBasis| {
            [
                J2::constant(shell.center[0]),
                J2::constant(shell.center[1]),
                J2::constant(shell.center[2]),
            ]
        };
        let partials: Vec<Vec<(usize, f64, f64)>> = (0..shells.len())
            .into_par_iter()
            .map(|a| -> Result<Vec<(usize, f64, f64)>> {
                let left = &shells[a];
                let (left_exponents, left_coefficients) = &seeded[a][0];
                let left_center = center(left);
                let mut out = Vec::with_capacity(shells.len() - a);
                for (b, right) in shells.iter().enumerate().skip(a) {
                    let (right_exponents, right_coefficients) =
                        if a == b { &seeded[b][0] } else { &seeded[b][1] };
                    let right_center = center(right);
                    let (la, lb) = (left.angular_momentum, right.angular_momentum);
                    let cart = crate::formula::overlap::overlap_block_shells(
                        &crate::formula::overlap::ShellFunctions {
                            angular_momentum: la,
                            center: left_center,
                            exponents: left_exponents,
                            coefficients: left_coefficients,
                        },
                        &crate::formula::overlap::ShellFunctions {
                            angular_momentum: lb,
                            center: right_center,
                            exponents: right_exponents,
                            coefficients: right_coefficients,
                        },
                    )?;
                    let spherical = crate::jet::builder::spherical_block(&cart, la, lb)?;
                    let block = if left.atom_index == right.atom_index && coincident(left, right) {
                        spherical
                    } else {
                        let pair_scales = crate::integrals::pair_diatomic_scales(left, right, scales);
                        if pair_scales.is_unit() {
                            spherical
                        } else {
                            let bond = [
                                left_center[0] - right_center[0],
                                left_center[1] - right_center[1],
                                left_center[2] - right_center[2],
                            ];
                            crate::hessian::scaled_overlap_analytic::scaled_block_value_projector_form(
                                &spherical,
                                la,
                                lb,
                                bond,
                                pair_scales,
                            )
                        }
                    };
                    let (row0, col0) = (left.ao_offset, right.ao_offset);
                    let mirror = row0 != col0;
                    let (mut left_trace, mut right_trace) = (0.0, 0.0);
                    for (i, row) in block.iter().enumerate() {
                        for (j, entry) in row.iter().enumerate() {
                            let (mu, nu) = (row0 + i, col0 + j);
                            let weight = if mirror {
                                adjoint[(mu, nu)] + adjoint[(nu, mu)]
                            } else {
                                adjoint[(mu, nu)]
                            };
                            let missing = || {
                                GxtbError::InvalidInput(
                                    "contracted NN adjoint: a pair block carries no first derivative"
                                        .to_string(),
                                )
                            };
                            left_trace += weight * entry.derivative(&[1, 0]).ok_or_else(missing)?;
                            right_trace += weight * entry.derivative(&[0, 1]).ok_or_else(missing)?;
                        }
                    }
                    out.push((b, left_trace, right_trace));
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        // Summed per shell in pair order (deterministic).
        let mut per_shell = vec![0.0; shells.len()];
        for (a, row) in partials.iter().enumerate() {
            for &(b, left_trace, right_trace) in row {
                per_shell[a] += left_trace;
                if b != a {
                    per_shell[b] += right_trace;
                }
            }
        }
        if crate::diagnostics::env_flag("ACP_H0BASIS")
            && self.state.electronic_state.acp_projector_overlap.is_some()
        {
            let projectors = AcpProjectors::enumerate(
                self.calculator.parameters(),
                self.molecule,
                &self.state.scc_options,
            );
            let adjoint = self.adjoint(DerivativeFamily::AcpProjector, projectors.rows(), nao)?;
            per_shell
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(index, slope)| -> Result<()> {
                    let shell = &shells[index];
                    let (exponents, coefficients) = &seeded[index][0];
                    for projector in &projectors.specs {
                        let projector_center =
                            self.positions[projector.atom_index].map(J2::constant);
                        let block = crate::jet::builder::acp_projector_block(
                            projector.angular,
                            J2::constant(projector.exponent),
                            projector_center,
                            shell.angular_momentum,
                            center(shell),
                            exponents,
                            coefficients,
                        )?;
                        for (i, row) in block.iter().enumerate() {
                            for (j, entry) in row.iter().enumerate() {
                                let derivative = entry.derivative(&[1, 0]).ok_or_else(|| {
                                    GxtbError::InvalidInput(
                                        "contracted ACP overlap lacks a shell exponent derivative"
                                            .to_string(),
                                    )
                                })?;
                                *slope += adjoint[(projector.row_offset + i, shell.ao_offset + j)]
                                    * derivative;
                            }
                        }
                    }
                    Ok(())
                })?;
        }
        let width = self.shifts.shells_per_atom();
        let mut out = vec![0.0; slots];
        for (index, shell) in shells.iter().enumerate() {
            let slot = shell.atom_index * width + shell.shell0;
            if shell.shell0 < width && slot < slots {
                out[slot] = per_shell[index];
            }
        }
        Ok(out)
    }

    /// The per-slot reference of [`Self::qvszp_exponent_scale`]: one seeded
    /// geometry and the builder's own pair blocks per slot (the route the Jet
    /// frozen functional's seed shares). Test-only: it gates the pair route.
    #[cfg(test)]
    fn qvszp_exponent_scale_per_slot(&self, slots: usize) -> Result<Vec<f64>> {
        let nao = self.nao();
        let adjoint = self.adjoint(DerivativeFamily::ScaledOverlap, nao, nao)?;
        let projectors = AcpProjectors::enumerate(
            self.calculator.parameters(),
            self.molecule,
            &self.state.scc_options,
        );
        let acp_adjoint = (crate::diagnostics::env_flag("ACP_H0BASIS")
            && self.state.electronic_state.acp_projector_overlap.is_some())
        .then(|| self.adjoint(DerivativeFamily::AcpProjector, projectors.rows(), nao))
        .transpose()?;
        let base = self.base_geometry(projectors.specs.len());
        let scales = self.state.scc_options.diatomic_scales;
        let width = self.shifts.shells_per_atom();
        let shells = self.shells;
        (0..slots)
            .into_par_iter()
            .map(|slot| -> Result<f64> {
                let (atom, shell0) = (slot / width, slot % width);
                let Some(seeded) = shells
                    .iter()
                    .position(|shell| shell.atom_index == atom && shell.shell0 == shell0)
                else {
                    // The basis does not carry this shell: an exact zero.
                    return Ok(0.0);
                };
                let shell = &shells[seeded];
                let mut geometry = base.clone();
                let scale = J1::constant(1.0) + J1::variable(0.0, 0);
                geometry.h0_exponent_scale[seeded] = scale;
                let exponents: Vec<J1> = shell
                    .h0_exponents
                    .iter()
                    .map(|&exponent| J1::constant(exponent) * scale)
                    .collect();
                let metric = crate::jet::builder::primitive_metric_jet(
                    &exponents,
                    shell.angular_momentum,
                    shell.center,
                )?;
                let raw: Vec<J1> = shell
                    .h0_response
                    .raw
                    .iter()
                    .map(|&value| J1::constant(value))
                    .collect();
                geometry.coefficients[seeded].h0 =
                    crate::formula::qvszp::normalize_with_jet_metric(&raw, &metric)?;
                let builder = JetElementBuilder::new(
                    shells,
                    &geometry,
                    MatrixKind::ScaledOverlap,
                    scales,
                    projectors.clone(),
                    None,
                )?;
                let mut trace = 0.0;
                for other in 0..shells.len() {
                    let (left, right) = (seeded.min(other), seeded.max(other));
                    let block = builder.per_pair_block(left, right)?;
                    let row0 = shells[left].ao_offset;
                    let col0 = shells[right].ao_offset;
                    trace += square_block_trace(adjoint, row0, col0, row0 != col0, &block)?;
                }
                if let Some(acp_adjoint) = acp_adjoint {
                    let builder = JetElementBuilder::new(
                        shells,
                        &geometry,
                        MatrixKind::AcpProjectorOverlap,
                        scales,
                        projectors.clone(),
                        None,
                    )?;
                    for (projector, spec) in projectors.specs.iter().enumerate() {
                        let block = builder.per_pair_block(projector, seeded)?;
                        trace += square_block_trace(
                            acp_adjoint,
                            spec.row_offset,
                            shell.ao_offset,
                            false,
                            &block,
                        )?;
                    }
                }
                Ok(trace)
            })
            .collect()
    }

    /// `dL/dt` of every `acp_projector_exponent` slot: `Tr(A_B ∂B/∂t)` over the
    /// projector rows of the slot's atom, `t` the log direction shared by all
    /// of that atom's projector exponents.
    fn acp_projector_exponent(&self, slots: usize) -> Result<Vec<f64>> {
        let _scope = crate::profiler::profile_scope("nn.contracted.acp");
        let projectors = AcpProjectors::enumerate(
            self.calculator.parameters(),
            self.molecule,
            &self.state.scc_options,
        );
        if projectors.specs.is_empty() {
            return Ok(vec![0.0; slots]);
        }
        let nao = self.nao();
        let adjoint = self.adjoint(DerivativeFamily::AcpProjector, projectors.rows(), nao)?;
        let base = self.base_geometry(projectors.specs.len());
        let scales = self.state.scc_options.diatomic_scales;
        let shells = self.shells;
        (0..slots)
            .into_par_iter()
            .map(|atom| -> Result<f64> {
                let owned: Vec<usize> = projectors
                    .specs
                    .iter()
                    .enumerate()
                    .filter(|(_, spec)| spec.atom_index == atom)
                    .map(|(index, _)| index)
                    .collect();
                if owned.is_empty() {
                    return Ok(0.0);
                }
                let mut geometry = base.clone();
                let scale = J1::constant(1.0) + J1::variable(0.0, 0);
                for &projector in &owned {
                    geometry.acp_exponent_scale[projector] = scale;
                }
                let builder = JetElementBuilder::new(
                    shells,
                    &geometry,
                    MatrixKind::AcpProjectorOverlap,
                    scales,
                    projectors.clone(),
                    None,
                )?;
                let mut trace = 0.0;
                for &projector in &owned {
                    let row0 = projectors.specs[projector].row_offset;
                    for (index, shell) in shells.iter().enumerate() {
                        let block = builder.per_pair_block(projector, index)?;
                        trace += square_block_trace(adjoint, row0, shell.ao_offset, false, &block)?;
                    }
                }
                Ok(trace)
            })
            .collect()
    }

    /// `(∂L/∂q_A, ∂L/∂CN^{basis}_A)` of the q-vSZP basis drivers: the matrix
    /// chain traces plus the AES moments' coefficient response.
    fn basis_driver_adjoints(&self) -> Result<(Vec<f64>, Vec<f64>)> {
        let _scope = crate::profiler::profile_scope("nn.contracted.basis_drivers");
        let mut charge = self.captured.basis_charge.clone();
        let mut coordination = self.captured.basis_coordination.clone();
        if let Some(multipoles) = &self.state.electronic_state.aes_atomic_multipoles {
            let potential =
                crate::formula::aes_atomic_multipole_energy_potential(&self.positions, multipoles);
            // The response aggregated while the state's AES derivative blocks
            // were built; re-evaluated only when a state does not carry it.
            let (dq, dcn) = match &self.state.electronic_state.aes_basis_response {
                Some(response) => response.contract(
                    self.molecule.len(),
                    &potential.dipole_potential,
                    &potential.quadrupole_potential,
                )?,
                None => crate::integrals::aes_moment_basis_driver_adjoint(
                    self.molecule,
                    self.shells,
                    self.density,
                    &potential.dipole_potential,
                    &potential.quadrupole_potential,
                )?,
            };
            for (slot, value) in charge.iter_mut().zip(&dq) {
                *slot += value;
            }
            for (slot, value) in coordination.iter_mut().zip(&dcn) {
                *slot += value;
            }
        }
        Ok((charge, coordination))
    }

    /// `dL/dχ_B = λᵀ ∂q/∂χ_B` (additive direction).
    fn eeqbc_chi(&self, slots: usize) -> Result<Vec<f64>> {
        let _scope = crate::profiler::profile_scope("nn.contracted.eeqbc_chi");
        let (lambda, _) = self.basis_driver_adjoints()?;
        let input = crate::integrals::eeqbc2025_basis_input_with_shifts(
            self.calculator.parameters(),
            self.molecule,
            self.shift_view(),
        )?;
        let slope = crate::formula::eeqbc::eeqbc2025_chi_adjoint(&input, &lambda)?;
        let mut out = vec![0.0; slots];
        for (slot, value) in out.iter_mut().zip(slope) {
            *slot = value;
        }
        Ok(out)
    }

    /// `μ_A = ∂L/∂CN^{H0}_A` over the five consumers (module docs), plus the
    /// basis-CN legs when the basis CN IS this CN.
    fn h0_coordination_adjoint(&self) -> Result<Vec<f64>> {
        let _scope = crate::profiler::profile_scope("nn.contracted.cn_adjoint");
        let nat = self.molecule.len();
        let shells = self.shells;
        let electronic = &self.state.electronic_state;
        let options = &self.state.scc_options;
        let cn = &self.state.coordination.values;
        let view = self
            .calculator
            .parameters()
            .gxtb_with_shifts(self.shift_view());
        let mut mu = vec![0.0; nat];

        // (1) the H0 shell levels, `dε_s/dCN = shell_level_derivative_factor`.
        if let Some(h0_shells) = electronic.h0_shells.as_deref() {
            if h0_shells.len() != shells.len()
                || h0_shells
                    .iter()
                    .zip(shells.iter())
                    .any(|(h0, shell)| h0.atom != shell.atom_index)
            {
                return Err(GxtbError::InvalidInput(
                    "contracted NN adjoint: the state's H0 shells are not the SCC basis shells"
                        .to_string(),
                ));
            }
            let level =
                super::adjoint_analytic::h0_shell_level_adjoint(self.molecule, shells, self.state)?
                    .ok_or_else(|| {
                        GxtbError::InvalidInput(
                    "contracted NN adjoint: the state carries H0 shells but no H0 level adjoint \
                     inputs (scaled overlap, distances)"
                        .to_string(),
                )
                    })?;
            for (index, shell) in shells.iter().enumerate() {
                mu[shell.atom_index] += level.adjoint[index] * shell.shell_level_derivative_factor;
            }
        }

        // (2) the effective hardness η(CN) inside γ₂ and τ₃.
        let gamma2 = self.captured.adjoint(DerivativeFamily::ChargeGamma2);
        let tau3 = self.captured.adjoint(DerivativeFamily::ChargeTau3);
        if gamma2.is_some() || tau3.is_some() {
            let (eta, d_eta_dcn, gexp) = crate::integrals::charge_second_order_hardness_inputs(
                &view,
                shells,
                cn,
                options.include_second_order_hubbard_cn_scaling,
            )?;
            let active: Vec<bool> = shells
                .iter()
                .map(crate::integrals::charge_shell_active)
                .collect();
            let hardness = super::kernel_hubbard::charge_hardness_adjoint(
                shells, &eta, &active, gexp, gamma2, tau3,
            )?;
            for (index, shell) in shells.iter().enumerate() {
                mu[shell.atom_index] += hardness[index] * d_eta_dcn[index];
            }
        }

        // (3) the first-order IPEA potential μ_s(CN):
        //     E₁ = Σ_s μ_s(CN_A)·switch(Q_A)·q_s.
        if let (Some(_), Some(q_shell), Some(shell_atoms), Some(kdis), Some(kx), Some(ks)) = (
            electronic.charge_first_order_mu.as_deref(),
            electronic.charge_shell_charges.as_deref(),
            electronic.charge_shell_atoms.as_deref(),
            electronic.charge_first_order_kdis,
            electronic.charge_first_order_kx,
            electronic.charge_first_order_ks,
        ) {
            let atom_charges = electronic.atomic_charges.as_deref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "contracted NN adjoint: the first-order term is on but the state carries no \
                     atomic charges"
                        .to_string(),
                )
            })?;
            for (index, shell) in shells.iter().enumerate() {
                if !crate::integrals::charge_shell_active(shell) {
                    continue;
                }
                let atom = shell_atoms[index];
                let dmu_dcn = if options.include_first_order_ipea_legacy_cn_scaling {
                    view.shell_ipea_legacy_cn_derivative(
                        shell.atomic_number,
                        shell.shell0,
                        cn[atom],
                    )?
                } else {
                    view.shell_ipea_cn_derivative(shell.atomic_number, shell.shell0, cn[atom])?
                };
                let switch = crate::formula::first_order_switch(atom_charges[atom], kdis, kx, ks);
                mu[atom] += switch * q_shell[index] * dmu_dcn;
            }
        }

        // (4) the repulsion α(CN).
        if self.calculator.options().include_repulsion {
            let repulsion = super::adjoint_analytic::repulsion_parameter_adjoint(
                self.calculator,
                self.molecule,
                self.state,
            )?;
            for (atom, entry) in self.molecule.atoms().iter().enumerate() {
                let element =
                    crate::formula::RepulsionElement::from_view(&view, entry.atomic_number, atom)?;
                let dalpha_dcn =
                    crate::formula::repulsion_scaled_alpha(element, cn[atom]).dalpha_dcn;
                mu[atom] += repulsion.denergy_dalpha[atom] * dalpha_dcn;
            }
        }

        // (5) the AES dipole-kernel scale S_μ = 1 + s(√(CN + 1e-12) − 1e-6).
        if let Some(multipoles) = &electronic.aes_atomic_multipoles
            && multipoles.dipole_kernel_scale.is_some()
            && !crate::diagnostics::flag("DIAG_AES_NO_SMU")
        {
            let adjoint = crate::formula::aes_atomic_multipole_dipole_scale_adjoint(
                &self.positions,
                multipoles,
            )?;
            let parameters =
                crate::integrals::build_aes_multipole_parameters(self.molecule, &view)?;
            for atom in 0..nat {
                let dsmu_dcn = 0.5 * parameters.dipole_scales[atom] / (cn[atom] + 1.0e-12).sqrt();
                mu[atom] += adjoint[atom] * dsmu_dcn;
            }
        }

        // The basis CN is this CN only under the GLOBAL form.
        if !options.use_mctc_erf_coordination_for_qvszp_basis_cn
            && options.use_global_coordination_for_qvszp_basis_cn
        {
            let (_, basis_coordination) = self.basis_driver_adjoints()?;
            for (slot, value) in mu.iter_mut().zip(&basis_coordination) {
                *slot += value;
            }
        }
        Ok(mu)
    }

    /// `dL/dt_B = r_B Σ_A μ_A ∂CN_A/∂r_B` (log direction of `r_cov,B`).
    fn cn_covalent_radius(&self, slots: usize) -> Result<Vec<f64>> {
        let _scope = crate::profiler::profile_scope("nn.contracted.cn_radius");
        let mu = self.h0_coordination_adjoint()?;
        let table = crate::coordination::gxtb_erf_coordination_rcov_derivatives_with_shifts(
            self.calculator.parameters(),
            self.molecule,
            self.shift_view(),
        )?;
        let view = self
            .calculator
            .parameters()
            .gxtb_with_shifts(self.shift_view());
        let mut out = vec![0.0; slots];
        for (atom, (slot, row)) in out.iter_mut().zip(table.iter()).enumerate() {
            let radius = view.cn_rcov_for_atom(self.molecule.atoms()[atom].atomic_number, atom)?;
            let contracted: f64 = row.iter().zip(&mu).map(|(d, m)| d * m).sum();
            *slot = radius * contracted;
        }
        Ok(out)
    }
}

/// The production coincidence test of the scaled overlap (the builder's own):
/// both shell centres within 1e-10 bohr, decided on the `f64` geometry.
fn coincident(left: &ShellBasis, right: &ShellBasis) -> bool {
    let dx = left.center[0] - right.center[0];
    let dy = left.center[1] - right.center[1];
    let dz = left.center[2] - right.center[2];
    dx * dx + dy * dy + dz * dz < 1.0e-20
}

/// `Σ_ij A_(row0+i, col0+j) · ∂block_ij/∂t`, reading the mirrored entry too
/// when the block is scattered symmetrically (the builder's own `contract`
/// convention).
fn square_block_trace(
    adjoint: &Matrix,
    row0: usize,
    col0: usize,
    mirror: bool,
    block: &[Vec<J1>],
) -> Result<f64> {
    let mut trace = 0.0;
    for (i, row) in block.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            let derivative = entry.derivative(&[1]).ok_or_else(|| {
                GxtbError::InvalidInput(
                    "contracted NN adjoint: the pair block carries no first derivative".to_string(),
                )
            })?;
            let (mu, nu) = (row0 + i, col0 + j);
            let weight = if mirror {
                adjoint[(mu, nu)] + adjoint[(nu, mu)]
            } else {
                adjoint[(mu, nu)]
            };
            trace += weight * derivative;
        }
    }
    Ok(trace)
}

#[cfg(test)]
mod tests;
