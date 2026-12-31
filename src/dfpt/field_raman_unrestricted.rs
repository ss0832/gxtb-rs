// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! periodic Raman, collinear open shell: the periodic Raman tensor of theory §30
//! written PER SPIN CHANNEL on the periodic open-shell response two-spin `k` stack (theory §30.7).
//!
//! The closed-shell assembly ([`super::field_raman`]) changes in the three
//! places §4.1 / §23.9 name and nowhere else:
//!
//! 1. every per-`k` object is the channel's own with `f = 1` — the Bloch
//!    spectrum, `C^σ(k)`, `U^{k,σ}`, the legs `U^{b,σ}`, `∂_kU^{b,σ}`, the pair
//!    responses `U^{(ab),σ}` and the multiplier `ε^{(ab),σ}_o` — and every
//!    trace of (30.6)–(30.9) is summed over `σ`; the displacement `F_R^σ`
//!    columns are the per-spin production set
//!    ([`super::field_unrestricted::SpinDisplacementColumns`]);
//! 2. the kernels couple the channels: the pair solves (23.12) run on the
//!    two-spin system with the coupled UCPHF kernel, the known second-order
//!    Fock carries `g_σ[P^a, P^b]` with both channels' leg densities inside,
//!    and the kernel-geometry term is
//!    `Σ_σ Tr(P^{a,σ} F^{(u)}_P[P^{b,α}, P^{b,β}]^σ) / N_cells` from the
//!    open-shell frozen-kernel Jet;
//! 3. the AES field channel is spin-free and couples to the TOTAL leg
//!    density.
//!
//! The closed-shell limit (a `force_unrestricted` singlet through this engine
//! against the restricted one) is the gate that pins all three.

use faer::c64;
use faer::mat::Mat;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::complex::bloch_matrix;
use crate::response::ResponseSolverConfig;
use crate::response::kernel_jet::FrozenKernelJet;
use crate::response::solver::{self, AmpBlock, Amplitude, Density, ResponseReport};
use crate::response::third_derivative::{SpinDensities, unrestricted_g_bilinear};

use super::dk_sternheimer::mo_project;
use super::field::{RepresentativeShift, primitive_ao_atoms};
use super::field_beta::{PAIRS, PairResponses, add_scaled, block, cadj, cmul, trace_product};
use super::field_beta_unrestricted::{SolvedLegsUnrestricted, SpinStackData, solve_legs};
use super::field_raman::{
    AesFieldGeometry, Assembly, ChannelView, FinishInputs, PeriodicRamanTensor,
    SecondOrderMatrices, StackGeometry, assemble_coordinate, coordinate_terms, displacement_cells,
    finish, pattern, require_finite_pieces, require_one_connection,
};
use super::field_unrestricted::SpinDisplacementColumns;

type CMat = Mat<c64>;

const AXES: [&str; 3] = ["x", "y", "z"];

/// The six second-order pair solves (23.12) on the two-spin `k` stack, per
/// channel, with the full second-order Fock `oo` block (theory (30.9)).
/// Returns the two channels' [`PairResponses`] (their own `report` fields
/// empty) and the ONE report of the six coupled solves.
fn solve_pair_responses_unrestricted(
    legs: &SolvedLegsUnrestricted,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    imaginary: &mut f64,
) -> Result<([PairResponses; 2], ResponseReport)> {
    let stack = &legs.stack;
    let weight = stack.weight;
    let occupancy = 1.0;
    let sign = stack.sign;
    let one = c64::new(1.0, 0.0);
    let mut report = ResponseReport::new();
    let mut vo: [Vec<Vec<CMat>>; 2] = Default::default();
    let mut oo: [Vec<Vec<CMat>>; 2] = Default::default();
    let mut fock: [Vec<Vec<CMat>>; 2] = Default::default();
    for &(b, c) in PAIRS.iter() {
        // g_σ[P^b, P^c], both channels' leg densities inside.
        let (g_alpha, g_beta) = unrestricted_g_bilinear(
            &generated.electronic_state,
            &generated.scc_potential,
            options,
            SpinDensities {
                alpha: &stack.base_alpha,
                beta: &stack.base_beta,
            },
            SpinDensities {
                alpha: &legs.densities[0][b],
                beta: &legs.densities[1][b],
            },
            SpinDensities {
                alpha: &legs.densities[0][c],
                beta: &legs.densities[1][c],
            },
        )?;
        let mut g_k: Vec<Vec<CMat>> = Vec::with_capacity(2);
        for image in [&g_alpha, &g_beta] {
            let blocks = stack.working_image_blocks(image)?;
            let mut per_k = Vec::with_capacity(stack.kpoints_cartesian.len());
            for k in stack.kpoints_cartesian.iter() {
                per_k.push(bloch_matrix(&blocks, &stack.cell_translations, *k)?);
            }
            g_k.push(per_k);
        }
        // The known second-order density per spin per k (theory (23.12), f = 1).
        let mut known: Vec<Vec<CMat>> = Vec::with_capacity(2);
        let mut oo_pair: [Vec<CMat>; 2] = Default::default();
        for (spin, data) in legs.spins.iter().enumerate() {
            let channel = &stack.channels[spin];
            let mut per_k = Vec::with_capacity(data.contexts.len());
            for (index, context) in data.contexts.iter().enumerate() {
                let ub = &data.amplitudes[b][index];
                let uc = &data.amplitudes[c][index];
                let mut oo_block = cmul(&cadj(ub), uc)?;
                add_scaled(&mut oo_block, &cmul(&cadj(uc), ub)?, one);
                for i in 0..oo_block.nrows() {
                    for j in 0..oo_block.ncols() {
                        oo_block[(i, j)] *= -0.5;
                    }
                }
                let bands = context.energies.len();
                let mut core = CMat::zeros(bands, bands);
                for (r, &i) in context.occupied.iter().enumerate() {
                    for (s, &j) in context.occupied.iter().enumerate() {
                        core[(i, j)] += (oo_block[(r, s)] + oo_block[(s, r)].conj()) * occupancy;
                    }
                }
                let mut vv = cmul(ub, &cadj(uc))?;
                add_scaled(&mut vv, &cmul(uc, &cadj(ub))?, one);
                for (r, &m) in context.virtuals.iter().enumerate() {
                    for (s, &n) in context.virtuals.iter().enumerate() {
                        core[(m, n)] += vv[(r, s)] * occupancy;
                    }
                }
                let coefficients = &channel.derivatives[index].coefficients;
                let mut ao = cmul(&cmul(coefficients, &core)?, &cadj(coefficients))?;
                for i in 0..ao.nrows() {
                    for j in 0..ao.ncols() {
                        ao[(i, j)] *= weight;
                    }
                }
                per_k.push(ao);
                oo_pair[spin].push(oo_block);
            }
            known.push(per_k);
        }
        let known_fock = stack.apply_kernel(
            generated,
            options,
            &Density { spin: known },
            imaginary,
            "the open-shell periodic second-order known density",
        )?;
        let mut rhs_blocks: Vec<Vec<AmpBlock<c64>>> = Vec::with_capacity(2);
        for (spin, data) in legs.spins.iter().enumerate() {
            let channel = &stack.channels[spin];
            let known_spin = known_fock.k_blocks(spin)?;
            let mut blocks = Vec::with_capacity(data.contexts.len());
            for (index, context) in data.contexts.iter().enumerate() {
                let (v, o) = (&context.virtuals, &context.occupied);
                let coefficients = &channel.derivatives[index].coefficients;
                let mut known_ao = g_k[spin][index].clone();
                add_scaled(&mut known_ao, &known_spin[index], one);
                let mut r = block(&mo_project(coefficients, &known_ao)?, v, o);
                for (first, second) in [(b, c), (c, b)] {
                    let fock_first = context.first_order_fock(first);
                    let f_vv = block(&fock_first, v, v);
                    let f_oo = block(&fock_first, o, o);
                    let u_second = &data.amplitudes[second][index];
                    add_scaled(&mut r, &cmul(&f_vv, u_second)?, one);
                    add_scaled(&mut r, &cmul(u_second, &f_oo)?, c64::new(-1.0, 0.0));
                    add_scaled(
                        &mut r,
                        &data.derivatives[index][first][second],
                        c64::new(0.0, sign),
                    );
                }
                for i in 0..r.nrows() {
                    for j in 0..r.ncols() {
                        r[(i, j)] = -r[(i, j)];
                    }
                }
                blocks.push(AmpBlock {
                    resonant: r,
                    antiresonant: None,
                });
            }
            rhs_blocks.push(blocks);
        }
        let rhs = Amplitude { blocks: rhs_blocks };
        let solution = {
            let probe = &mut *imaginary;
            let mut kernel = |density: &Density<c64>| -> Result<Density<c64>> {
                stack.apply_kernel(
                    generated,
                    options,
                    density,
                    probe,
                    "the open-shell periodic Raman pair solve",
                )
            };
            let label = format!("F({}{}) [PBC d/dk, UHF, second order]", AXES[b], AXES[c]);
            solver::solve(&stack.system, &mut kernel, &rhs, &label, config)?
        };
        report.absorb(&solution);
        // 𝔉^{(bc),σ}_oo with the solved block inside (theory (30.9)).
        let solved_density = solver::delta_density(&stack.system, &solution.amplitudes)?;
        let solved_fock = stack.apply_kernel(
            generated,
            options,
            &solved_density,
            imaginary,
            "the open-shell periodic second-order solved density",
        )?;
        for (spin, data) in legs.spins.iter().enumerate() {
            let channel = &stack.channels[spin];
            let known_spin = known_fock.k_blocks(spin)?;
            let solved_spin = solved_fock.k_blocks(spin)?;
            let mut per_k = Vec::with_capacity(data.contexts.len());
            for (index, context) in data.contexts.iter().enumerate() {
                let coefficients = &channel.derivatives[index].coefficients;
                let mut total = g_k[spin][index].clone();
                add_scaled(&mut total, &known_spin[index], one);
                add_scaled(&mut total, &solved_spin[index], one);
                let mo = mo_project(coefficients, &total)?;
                per_k.push(block(&mo, &context.occupied, &context.occupied));
            }
            fock[spin].push(per_k);
            let spin_blocks = solution.amplitudes.blocks.get(spin).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "open-shell periodic Raman: a pair solution without spin channel {spin}"
                ))
            })?;
            vo[spin].push(spin_blocks.iter().map(|b| b.resonant.clone()).collect());
        }
        let [oo_alpha, oo_beta] = oo_pair;
        oo[0].push(oo_alpha);
        oo[1].push(oo_beta);
    }
    let [vo_alpha, vo_beta] = vo;
    let [oo_alpha, oo_beta] = oo;
    let [fock_alpha, fock_beta] = fock;
    Ok((
        [
            PairResponses {
                vo: vo_alpha,
                oo: oo_alpha,
                fock_oo: Some(fock_alpha),
                report: ResponseReport::new(),
            },
            PairResponses {
                vo: vo_beta,
                oo: oo_beta,
                fock_oo: Some(fock_beta),
                report: ResponseReport::new(),
            },
        ],
        report,
    ))
}

/// The field legs' interchange residue (theory (23.15)) summed over the two
/// channels with `f = 1` (the `β^cell` open-shell assembly's form).
fn interchange_residue_channels(sign: f64, weight: f64, spins: &[SpinStackData; 2]) -> f64 {
    let mut worst = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let mut total = 0.0f64;
                for data in spins.iter() {
                    for index in 0..data.contexts.len() {
                        let u = &data.amplitudes;
                        let du = &data.derivatives[index];
                        let g_b = trace_product(&cadj(&u[a][index]), &du[b][c]).conj()
                            + trace_product(&cadj(&u[c][index]), &du[b][a]);
                        let g_c = trace_product(&cadj(&u[a][index]), &du[c][b]).conj()
                            + trace_product(&cadj(&u[b][index]), &du[c][a]);
                        total += sign * weight * (g_b + g_c).im;
                    }
                }
                worst = worst.max(total.abs());
            }
        }
    }
    worst
}

/// `Σ_σ Tr(P^{a,σ} F^{(u)}_P[P^{b,α}, P^{b,β}]^σ) / N_cells` per primitive
/// coordinate, from the open-shell frozen-kernel Jet along two patterns per
/// evaluation. Indexed `[coordinate][a][b]`.
#[allow(clippy::too_many_arguments)]
fn kernel_geometry_open(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density_total: &Matrix,
    legs: &[Vec<Matrix>; 2],
    primitive_atoms: usize,
    cells: usize,
) -> Result<Vec<[[f64; 3]; 3]>> {
    let nat = molecule.len();
    let ndof = 3 * primitive_atoms;
    let engine = FrozenKernelJet::new(calculator, molecule, options, generated, density_total);
    let mut out = vec![[[0.0f64; 3]; 3]; ndof];
    let zero = vec![[0.0f64; 3]; nat];
    let mut first = 0;
    while first < ndof {
        let second = first + 1;
        let dir_a = pattern(nat, primitive_atoms, first / 3, first % 3);
        let dir_b = if second < ndof {
            pattern(nat, primitive_atoms, second / 3, second % 3)
        } else {
            zero.clone()
        };
        for b in 0..3 {
            let (out_alpha, out_beta) =
                engine.fock_p_directions_unrestricted(&dir_a, &dir_b, &legs[0][b], &legs[1][b])?;
            out_alpha
                .provenance
                .require_analytic("the open-shell periodic Raman kernel-geometry term")?;
            out_beta
                .provenance
                .require_analytic("the open-shell periodic Raman kernel-geometry term")?;
            for (slot, target) in [([1u8, 0u8], first), ([0u8, 1u8], second)] {
                if target >= ndof {
                    continue;
                }
                let missing = || {
                    GxtbError::InvalidInput(
                        "open-shell periodic Raman: the frozen-kernel Jet has no [1,0] / [0,1] \
                         slot"
                            .to_string(),
                    )
                };
                let partner_alpha = out_alpha.derivative(slot).ok_or_else(missing)?;
                let partner_beta = out_beta.derivative(slot).ok_or_else(missing)?;
                for a in 0..3 {
                    out[target][a][b] = (legs[0][a].trace_product(partner_alpha)?
                        + legs[1][a].trace_product(partner_beta)?)
                        / cells as f64;
                }
            }
        }
        first += 2;
    }
    Ok(out)
}

/// The OPEN-SHELL periodic Raman tensor (theory §30.7) of a converged
/// collinear open-shell BvK supercell state carrying its derivative buffers.
///
/// # Errors
/// Every refusal of the periodic open-shell response stack (a closed-shell state — use
/// [`super::field_raman::restricted_periodic_raman_tensor`], or
/// `force_unrestricted` for the containment gate — a smeared filling, a
/// reduced grid, a boundary mismatch), a metallic `k` point in either
/// channel, a missing derivative buffer, any solver, kernel or Jet failure.
/// An unconverged solve is NOT an error (design §2.2).
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_periodic_raman_tensor(
    calculator: &GxtbCalculator,
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<PeriodicRamanTensor> {
    options.refuse_moving_shifts("the Raman tensor of a cell")?;
    let _profile = crate::profiler::profile_scope("dfpt.periodic_raman_unrestricted");
    let columns = SpinDisplacementColumns::build(calculator, generated, molecule, options)?;
    let legs = solve_legs(generated, molecule, replication, options, config, shift)?;
    for spin in 0..2 {
        require_one_connection(
            &legs.spins[spin].contexts,
            &legs.stack.channels[spin].operators.rotation,
        )?;
    }
    let mut imaginary = legs.real_space_imaginary;
    let (pairs, pair_report) =
        solve_pair_responses_unrestricted(&legs, generated, options, config, &mut imaginary)?;
    let stack = &legs.stack;
    let cells = stack.cells;
    if !molecule.len().is_multiple_of(cells) {
        return Err(GxtbError::InvalidInput(format!(
            "{} supercell atoms do not divide over {cells} cells",
            molecule.len()
        )));
    }
    let primitive_atoms = molecule.len() / cells;
    let ao_atom = primitive_ao_atoms(generated, stack.nao_primitive)?;
    let geometry = StackGeometry {
        weight: stack.weight,
        sign: stack.sign,
        cells,
        nao_primitive: stack.nao_primitive,
        primitive_atoms,
        cell_translations: &stack.cell_translations,
        kpoints_cartesian: &stack.kpoints_cartesian,
        ao_position: &stack.ao_position,
        ao_atom: &ao_atom,
        reciprocal: *stack.channels[0].working.reciprocal(),
        torus: stack.torus(),
        cell_shift: stack.shifted.then_some(stack.cell_shift.as_slice()),
    };
    let channels: Vec<ChannelView> = (0..2)
        .map(|spin| ChannelView {
            occupancy: 1.0,
            images: &stack.channels[spin].images,
            derivatives: &stack.channels[spin].derivatives,
            contexts: &legs.spins[spin].contexts,
            amplitudes: &legs.spins[spin].amplitudes,
            leg_derivatives: &legs.spins[spin].derivatives,
            pairs: &pairs[spin],
        })
        .collect();
    let seconds: Vec<SecondOrderMatrices> = channels
        .iter()
        .map(SecondOrderMatrices::build)
        .collect::<Result<_>>()?;
    let multiplier_antihermiticity = seconds
        .iter()
        .fold(0.0f64, |m, s| m.max(s.multiplier_antihermiticity));

    let density_total = generated.electronic_state.density.clone().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the open-shell periodic Raman tensor needs the converged total density".into(),
        )
    })?;
    let kernel_geometry = kernel_geometry_open(
        calculator,
        molecule,
        options,
        generated,
        &density_total,
        &legs.densities,
        primitive_atoms,
        cells,
    )?;
    let aes = AesFieldGeometry::build(calculator, molecule, options, generated)?;
    let total_legs: Vec<Matrix> = (0..3)
        .map(|axis| -> Result<Matrix> {
            let mut total = legs.densities[0][axis].clone();
            total.add_assign(&legs.densities[1][axis])?;
            Ok(total)
        })
        .collect::<Result<_>>()?;

    let ndof = 3 * primitive_atoms;
    let mut assembly = Assembly::new(ndof);
    for coordinate in 0..ndof {
        let (atom, axis) = (coordinate / 3, coordinate % 3);
        let mut terms = Vec::with_capacity(2);
        for (spin, fock_columns) in [&columns.alpha, &columns.beta].into_iter().enumerate() {
            let (fock_cells, overlap_cells) =
                displacement_cells(&geometry, fock_columns, &columns.overlap, atom, axis)?;
            terms.push(coordinate_terms(
                &geometry,
                &channels[spin],
                &seconds[spin],
                &fock_cells,
                &overlap_cells,
                atom,
                axis,
            )?);
        }
        let mut aes_term = [[0.0f64; 3]; 3];
        if let Some(aes) = aes.as_ref() {
            let derivative = aes.displacement_derivative(
                generated,
                molecule,
                primitive_atoms,
                cells,
                atom,
                axis,
            )?;
            for a in 0..3 {
                for b in 0..3 {
                    aes_term[a][b] = total_legs[b].trace_product(&derivative[a])? / cells as f64;
                }
            }
        }
        require_finite_pieces(coordinate, &terms, &aes_term, &kernel_geometry[coordinate])?;
        let assembled = assemble_coordinate(
            geometry.sign,
            &terms,
            &aes_term,
            &kernel_geometry[coordinate],
        );
        assembly.absorb(coordinate, assembled);
    }
    let mut report = ResponseReport::new();
    for summary in &legs.report.solves {
        report.absorb_summary(summary.clone(), &[]);
    }
    report.warnings.extend(legs.report.warnings.iter().cloned());
    for summary in &pair_report.solves {
        report.absorb_summary(summary.clone(), &[]);
    }
    report.warnings.extend(pair_report.warnings.iter().cloned());
    // The legs' lines were emitted by `solve_legs`; only the pair solves'
    // are new here.
    pair_report.emit();
    let metric = stack.system.metric();
    let mut polarizability = [[0.0f64; 3]; 3];
    for a in 0..3 {
        let operator = stack.operator_amplitude(a, 1.0)?;
        for b in 0..3 {
            polarizability[a][b] = -2.0 * metric.inner(&operator, &legs.amplitudes[b])?;
        }
    }
    finish(
        assembly,
        multiplier_antihermiticity,
        FinishInputs {
            polarizability,
            volume: stack.volume,
            boundary: stack.boundary,
            replication,
            primitive_atoms,
            interchange_residue: interchange_residue_channels(
                stack.sign,
                stack.weight,
                &legs.spins,
            ),
            real_space_imaginary: imaginary,
            operator_hermiticity: stack.operator_hermiticity(),
            interpolant_defect: legs.spins[0]
                .interpolant_defect
                .max(legs.spins[1].interpolant_defect),
            open_shell: true,
            columns_provenance: columns.provenance,
        },
        report,
    )
}

#[cfg(test)]
pub(crate) mod test_support;

#[cfg(test)]
mod tests;
