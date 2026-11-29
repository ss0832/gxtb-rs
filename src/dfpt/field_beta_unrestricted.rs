// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! open-shell periodic β: the PERIODIC first hyperpolarizability `β^cell` of a
//! COLLINEAR OPEN-SHELL cell — the symmetric 2n+1 form of theory §23 written
//! PER SPIN CHANNEL on the periodic open-shell response `k` stack (`super::field_unrestricted`),
//! with the coupled UCPHF kernel between the channels.
//!
//! # What changes against the closed-shell assembly, and what does not
//!
//! The closed-shell assembly (`super::field_beta`) is restricted-specific in
//! exactly three places, the same three the molecular open-shell `β`
//! (`response::hyperpolarizability`, the open-shell frozen-kernel engine) and the open-shell
//! Cotton–Mouton assembly (theory §33.5) found:
//!
//! 1. **Every per-`k` object is the channel's own with `f = 1`.** The Bloch
//!    spectrum, `C^σ(k)`, the parallel-transport rotation `U^{k,σ}`, the
//!    field operator `Ω^σ(k)`, the amplitudes `U^{c,σ}`, the `k·p` derivative
//!    `∂_kU^{c,σ}` of theory (23.9)–(23.10) and the per-`k` context
//!    (`super::field_beta::KContext`) are built per channel from that
//!    channel's minimum-image family. The occupancy factor `f` in (23.5) and
//!    (23.7) is `1` per channel and the two channels are SUMMED — which is
//!    bitwise the total weight the restricted route gets from `f = 2` on one
//!    channel when the channels coincide.
//! 2. **The kernels COUPLE the channels.** The first-order legs are solved on
//!    the two-spin system with `ucphf_analytic_kernel_apply`
//!    (`δP_α + δP_β` in the charge family, per-spin exchange, the spin sector
//!    on the difference), so the response Fock `K^{c,σ}(T)` that enters the
//!    channel's first-order Fock `𝔉^{c,σ}` is the coupled image, not a
//!    per-channel one. The third kernel is `unrestricted_g_bilinear`
//!    (`g_σ[P^b, P^c]` with both channels' densities inside), contracted per
//!    channel: `⟨P^a, g[P^b,P^c]⟩ = Σ_σ Tr(P^{a,σ} g_σ[P^b, P^c]) / N_cells`.
//! 3. **Nothing else.** The covariant leg (23.7), the multiplier term with
//!    `𝔉^{a,σ}_oo`, the interchange residue (23.15) and the polarizability
//!    `α^cell = −2⟨Ω, U⟩_g` (the two-spin metric with `g = 1` each) keep
//!    their closed-shell form per channel.
//!
//! Every field frozen object is still a proven zero (the field is linear
//! and `P`-independent for BOTH spin Focks and moves no metric), so the only
//! frozen contribution is the `g` term, as in the closed-shell case.
//!
//! # Gates (in this module)
//!
//! 1. **Closed-shell containment**: distorted NaCl converged
//!    `force_unrestricted` (`N_α = N_β`) through THIS assembly against
//!    `super::field_beta::periodic_hyperpolarizability` on the restricted
//!    state — two code paths that share no assembly — component by component,
//!    plus the covariant leg and the interchange residue.
//! 2. **Big-box limit on a genuine radical**: the H₃ doublet in a growing
//!    cubic box against the molecular open-shell analytic 2n+1 `β`
//!    (`response::hyperpolarizability::analytic_hyperpolarizability`), the
//!    deviation shrinking with the box.
//! 3. **A genuine open-shell crystal**: the H₃ doublet chain (periodic along
//!    `x`), non-vacuous, Kleinman symmetric to machine precision, the
//!    interchange residue reported.

use faer::c64;
use faer::mat::Mat;

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;
use crate::response::solver::{self, Amplitude, ResponseReport};
use crate::response::third_derivative::{SpinDensities, unrestricted_g_bilinear};

use super::field::RepresentativeShift;
use super::field_beta::{
    FirstOrderFamilies, KContext, PeriodicHyperpolarizability, add_scaled, block, cadj, cmul,
    kleinman, position_families_of, trace_product,
};
use super::field_unrestricted::UnrestrictedFieldStack;

type CMat = Mat<c64>;

const AXES: [&str; 3] = ["x", "y", "z"];

/// One channel's per-`k` data: the contexts, the solved amplitudes per axis
/// and `∂_aU^c` (indexed `[a][c]`).
pub(super) struct SpinStackData {
    pub(super) contexts: Vec<KContext>,
    pub(super) amplitudes: [Vec<CMat>; 3],
    pub(super) derivatives: Vec<[[CMat; 3]; 3]>,
    pub(super) interpolant_defect: f64,
    /// The real-space first-order Fock families the contexts were built
    /// from — what the leg interpolant at an off-grid `k` needs (the periodic
    /// Raman grid-residue gate, theory §30.6; test builds only, nothing in
    /// production reads it).
    #[cfg(test)]
    pub(super) families: FirstOrderFamilies,
}

/// The three field legs of both channels and everything the assembly reads
/// off them.
pub(super) struct SolvedLegsUnrestricted {
    pub(super) stack: UnrestrictedFieldStack,
    pub(super) amplitudes: Vec<Amplitude<c64>>,
    pub(super) spins: [SpinStackData; 2],
    /// Per spin, per axis: the real supercell density image of the leg.
    pub(super) densities: [Vec<Matrix>; 2],
    pub(super) report: ResponseReport,
    pub(super) real_space_imaginary: f64,
}

fn empty33() -> [[CMat; 3]; 3] {
    std::array::from_fn(|_| std::array::from_fn(|_| CMat::zeros(0, 0)))
}

pub(super) fn solve_legs(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<SolvedLegsUnrestricted> {
    let stack = UnrestrictedFieldStack::prepare(generated, molecule, replication, options, shift)?;
    let rhs: Vec<Amplitude<c64>> = (0..3)
        .map(|axis| stack.operator_amplitude(axis, -1.0))
        .collect::<Result<_>>()?;
    let mut worst_imaginary = 0.0f64;
    let mut report = ResponseReport::new();
    let mut amplitudes = Vec::with_capacity(3);
    {
        let probe = &mut worst_imaginary;
        let mut kernel = |density: &solver::Density<c64>| -> Result<solver::Density<c64>> {
            stack.apply_kernel(
                generated,
                options,
                density,
                probe,
                "the open-shell periodic β field legs",
            )
        };
        for axis in 0..3 {
            let label = format!("F({}) [PBC d/dk, UHF, β]", AXES[axis]);
            let solution = solver::solve(&stack.system, &mut kernel, &rhs[axis], &label, config)?;
            report.absorb(&solution);
            amplitudes.push(solution.amplitudes);
        }
    }
    report.emit();
    // The per-spin supercell density images of each leg, and the COUPLED
    // response Fock of both channels as a real-space family per channel (one
    // more kernel application per axis, on the converged amplitudes).
    let mut densities: [Vec<Matrix>; 2] = [Vec::with_capacity(3), Vec::with_capacity(3)];
    let mut kernel_families: [[Vec<Matrix>; 3]; 2] = Default::default();
    for axis in 0..3 {
        let density = solver::delta_density(&stack.system, &amplitudes[axis])?;
        let alpha_super = stack.supercell_density(
            &density,
            0,
            &mut worst_imaginary,
            "the open-shell periodic β density image",
        )?;
        let beta_super = stack.supercell_density(
            &density,
            1,
            &mut worst_imaginary,
            "the open-shell periodic β density image",
        )?;
        let (image_alpha, image_beta) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &stack.base_alpha,
            &stack.base_beta,
            &alpha_super,
            &beta_super,
        )?;
        for (spin, image) in [image_alpha, image_beta].iter().enumerate() {
            let blocks = stack.working_image_blocks(image)?;
            kernel_families[spin][axis] = stack.channels[spin].images.relabel(&blocks)?;
        }
        densities[0].push(alpha_super);
        densities[1].push(beta_super);
    }
    let mut spins: Vec<SpinStackData> = Vec::with_capacity(2);
    for (spin, families) in kernel_families.into_iter().enumerate() {
        let channel = &stack.channels[spin];
        let aes = [
            channel.images.relabel(&stack.aes_blocks[0])?,
            channel.images.relabel(&stack.aes_blocks[1])?,
            channel.images.relabel(&stack.aes_blocks[2])?,
        ];
        let families = FirstOrderFamilies {
            position: position_families_of(&channel.images, &stack.ao_position)?,
            aes,
            kernel: families,
        };
        let amplitude_blocks: Vec<Vec<CMat>> = amplitudes
            .iter()
            .map(|amplitude| {
                amplitude
                    .blocks
                    .get(spin)
                    .map(|spin_blocks| spin_blocks.iter().map(|b| b.resonant.clone()).collect())
                    .ok_or_else(|| {
                        GxtbError::InvalidInput(format!(
                            "open-shell periodic β: an amplitude without spin channel {spin}"
                        ))
                    })
            })
            .collect::<Result<_>>()?;
        let mut contexts = Vec::with_capacity(channel.derivatives.len());
        let mut derivatives = Vec::with_capacity(channel.derivatives.len());
        let mut gap = 0.0f64;
        let mut scale = 0.0f64;
        for (index, derivative) in channel.derivatives.iter().enumerate() {
            let context = KContext::build(
                &channel.images,
                derivative,
                channel.occupied,
                &families,
                stack.sign,
            )?;
            for axis in 0..3 {
                let interpolated = context.interpolated_amplitude(axis)?;
                let solved = &amplitude_blocks[axis][index];
                for r in 0..solved.nrows() {
                    for col in 0..solved.ncols() {
                        let d = solved[(r, col)] - interpolated[(r, col)];
                        let z = solved[(r, col)];
                        gap = gap.max((d.re * d.re + d.im * d.im).sqrt());
                        scale = scale.max((z.re * z.re + z.im * z.im).sqrt());
                    }
                }
            }
            let mut du = empty33();
            for a in 0..3 {
                for c in 0..3 {
                    du[a][c] = context.amplitude_derivative(a, c, &amplitude_blocks[c][index])?;
                }
            }
            contexts.push(context);
            derivatives.push(du);
        }
        let mut iter = amplitude_blocks.into_iter();
        let per_axis = [
            iter.next().expect("x leg"),
            iter.next().expect("y leg"),
            iter.next().expect("z leg"),
        ];
        spins.push(SpinStackData {
            contexts,
            amplitudes: per_axis,
            derivatives,
            interpolant_defect: gap / scale.max(f64::MIN_POSITIVE),
            #[cfg(test)]
            families,
        });
    }
    let mut iter = spins.into_iter();
    let alpha = iter.next().expect("alpha channel");
    let beta = iter.next().expect("beta channel");
    Ok(SolvedLegsUnrestricted {
        stack,
        amplitudes,
        spins: [alpha, beta],
        densities,
        report,
        real_space_imaginary: worst_imaginary,
    })
}

/// The symmetric 2n+1 tensor (23.5) and its covariant leg (23.7) summed over
/// the two channels with `f = 1` each, and the interchange residue (23.15)
/// summed the same way.
fn assemble(
    legs: &SolvedLegsUnrestricted,
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<(
    [[[f64; 3]; 3]; 3],
    [[[f64; 3]; 3]; 3],
    f64,
    [[[f64; 3]; 3]; 3],
)> {
    let stack = &legs.stack;
    let weight = stack.weight;
    let occupancy = 1.0;
    let sign = stack.sign;
    let mut uu = [[[0.0f64; 3]; 3]; 3];
    let mut cov = [[[c64::new(0.0, 0.0); 3]; 3]; 3];
    let mut eps = [[[0.0f64; 3]; 3]; 3];
    let mut residue = [[[0.0f64; 3]; 3]; 3];
    for data in legs.spins.iter() {
        for (index, context) in data.contexts.iter().enumerate() {
            let u: [&CMat; 3] = [
                &data.amplitudes[0][index],
                &data.amplitudes[1][index],
                &data.amplitudes[2][index],
            ];
            let du = &data.derivatives[index];
            let (v, o) = (&context.virtuals, &context.occupied);
            for i in 0..3 {
                let fock = context.first_order_fock(i);
                let f_vv = block(&fock, v, v);
                let f_oo = block(&fock, o, o);
                for j in 0..3 {
                    for k in j..3 {
                        let t_uu = trace_product(&cadj(u[k]), &cmul(&f_vv, u[j])?)
                            + trace_product(&cadj(u[j]), &cmul(&f_vv, u[k])?);
                        let t_cov = (trace_product(&cadj(u[j]), &du[i][k])
                            + trace_product(&cadj(u[k]), &du[i][j]))
                            * c64::new(0.0, sign);
                        let mut cross = cmul(&cadj(u[j]), u[k])?;
                        add_scaled(&mut cross, &cmul(&cadj(u[k]), u[j])?, c64::new(1.0, 0.0));
                        let t_eps = trace_product(&f_oo, &cross);
                        uu[i][j][k] += weight * occupancy * t_uu.re;
                        cov[i][j][k] += t_cov * (weight * occupancy);
                        eps[i][j][k] += weight * occupancy * t_eps.re;
                    }
                }
            }
            // The interchange residue (23.15), per channel with f = 1.
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        let g_b = trace_product(&cadj(u[a]), &du[b][c]).conj()
                            + trace_product(&cadj(u[c]), &du[b][a]);
                        let g_c = trace_product(&cadj(u[a]), &du[c][b]).conj()
                            + trace_product(&cadj(u[b]), &du[c][a]);
                        residue[a][b][c] += sign * occupancy * weight * (g_b + g_c).im;
                    }
                }
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..j {
                uu[i][j][k] = uu[i][k][j];
                cov[i][j][k] = cov[i][k][j];
                eps[i][j][k] = eps[i][k][j];
            }
        }
    }
    // The third kernel, coupled: g_σ[P^b, P^c] with BOTH channels' densities
    // inside, contracted with P^{a,σ} and summed over σ.
    let base = SpinDensities {
        alpha: &stack.base_alpha,
        beta: &stack.base_beta,
    };
    let mut g_term = [[[0.0f64; 3]; 3]; 3];
    for b in 0..3 {
        for c in b..3 {
            let (g_alpha, g_beta) = unrestricted_g_bilinear(
                &generated.electronic_state,
                &generated.scc_potential,
                options,
                base,
                SpinDensities {
                    alpha: &legs.densities[0][b],
                    beta: &legs.densities[1][b],
                },
                SpinDensities {
                    alpha: &legs.densities[0][c],
                    beta: &legs.densities[1][c],
                },
            )?;
            for a in 0..3 {
                let value = (legs.densities[0][a].trace_product(&g_alpha)?
                    + legs.densities[1][a].trace_product(&g_beta)?)
                    / stack.cells as f64;
                g_term[a][b][c] = value;
                g_term[a][c][b] = value;
            }
        }
    }
    let mut tensor = [[[0.0f64; 3]; 3]; 3];
    let mut covariant_tensor = [[[0.0f64; 3]; 3]; 3];
    let mut imaginary = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let attach = |t: &[[[f64; 3]; 3]; 3]| t[a][b][c] + t[b][a][c] + t[c][a][b];
                let cov_sum = cov[a][b][c] + cov[b][a][c] + cov[c][a][b];
                let energy = attach(&uu) + cov_sum.re - attach(&eps) + g_term[a][b][c];
                tensor[a][b][c] = -energy;
                covariant_tensor[a][b][c] = -cov_sum.re;
                imaginary = imaginary.max(cov_sum.im.abs());
            }
        }
    }
    Ok((tensor, covariant_tensor, imaginary, residue))
}

fn max_abs(t: &[[[f64; 3]; 3]; 3]) -> f64 {
    t.iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// The periodic first hyperpolarizability of a collinear OPEN-SHELL BvK
/// supercell state (module docs): three coupled field solves on the two-spin
/// `k` stack (shared with the open-shell `ε∞`), three coupled kernel images,
/// six coupled third-kernel evaluations on the supercell, the covariant leg
/// per channel in closed form. Returns the SAME
/// [`PeriodicHyperpolarizability`] the closed-shell route returns, so every
/// surface is unchanged and no flag selects a reference.
///
/// # Errors
/// Every refusal of [`UnrestrictedFieldStack::prepare`] (a closed-shell
/// state — use the restricted route, or `force_unrestricted` for the
/// containment gate — a smeared filling, a reduced grid, a boundary
/// mismatch), a metallic `k` point in either channel, any solver or kernel
/// failure. An unconverged solve is NOT an error: the result carries
/// `converged = false` and the `Unconverged` provenance (design §2.2).
pub fn periodic_hyperpolarizability_unrestricted(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    shift: Option<&RepresentativeShift>,
) -> Result<PeriodicHyperpolarizability> {
    let legs = solve_legs(generated, molecule, replication, options, config, shift)?;
    let (tensor, covariant, covariant_imaginary_abs, residue) =
        assemble(&legs, generated, options)?;
    for value in tensor.iter().flatten().flatten() {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(
                "the open-shell periodic first hyperpolarizability is not finite".to_string(),
            ));
        }
    }
    let stack = &legs.stack;
    let covariant_scale = max_abs(&covariant);
    let metric = stack.system.metric();
    let mut polarizability = [[0.0f64; 3]; 3];
    for a in 0..3 {
        let operator = stack.operator_amplitude(a, 1.0)?;
        for b in 0..3 {
            polarizability[a][b] = -2.0 * metric.inner(&operator, &legs.amplitudes[b])?;
        }
    }
    Ok(PeriodicHyperpolarizability {
        kleinman_asymmetry: kleinman(&tensor),
        tensor,
        covariant,
        polarizability,
        volume: stack.volume,
        boundary: stack.boundary,
        covariant_imaginary: if covariant_scale > 0.0 {
            covariant_imaginary_abs / covariant_scale
        } else {
            covariant_imaginary_abs
        },
        interchange_residue: max_abs(&residue),
        real_space_imaginary: legs.real_space_imaginary,
        operator_hermiticity: stack.operator_hermiticity(),
        interpolant_defect: legs.spins[0]
            .interpolant_defect
            .max(legs.spins[1].interpolant_defect),
        converged: legs.report.converged,
        residual: legs.report.max_residual,
        iterations: legs.report.iterations,
        warnings: legs.report.warnings.clone(),
        provenance: legs.report.provenance(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// Rock salt with Cl off its inversion centre (`field_beta`'s fixture).
    fn distorted_nacl() -> Molecule {
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.55, h - 0.21, h + 0.13],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
    }

    /// The H₃ doublet chain of `tests/pbc_field_unrestricted.rs`: a bound H₂
    /// plus a radical H, neutral, periodic along `x` with vacuum along `y`
    /// and `z` — polar along the chain, so `β` is not a symmetry zero.
    fn hydrogen_trimer_atoms() -> Vec<Atom> {
        [0.0_f64, 1.45, 4.35]
            .iter()
            .map(|&x| Atom {
                atomic_number: 1,
                position: [x, 0.0, 0.0],
            })
            .collect()
    }

    fn hydrogen_trimer_chain() -> Molecule {
        let a = 8.7_f64;
        let vacuum = 16.0_f64;
        Molecule::with_charge_and_multiplicity(hydrogen_trimer_atoms(), 0, 2)
            .expect("H3 chain")
            .with_cell(
                Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
                    .expect("orthorhombic"),
            )
    }

    fn options(force_unrestricted: bool) -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.force_unrestricted = force_unrestricted;
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        options
    }

    fn state(
        primitive: &Molecule,
        replication: [usize; 3],
        options: GeneratedScfOptions,
    ) -> (GeneratedScfState, Molecule) {
        let supercell =
            crate::phonon::supercell::build_supercell(primitive, replication).expect("supercell");
        let generated = calculator()
            .generate_scf_state(&supercell.molecule, options)
            .expect("supercell SCF");
        (generated, supercell.molecule)
    }

    fn tight_solver() -> ResponseSolverConfig {
        ResponseSolverConfig {
            tolerance: 1.0e-12,
            ..ResponseSolverConfig::default()
        }
    }

    fn worst_gap(a: &[[[f64; 3]; 3]; 3], b: &[[[f64; 3]; 3]; 3]) -> f64 {
        let mut worst = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    worst = worst.max((a[i][j][k] - b[i][j][k]).abs());
                }
            }
        }
        worst
    }

    /// GATE 1: the closed-shell limit. Two code paths that share no
    /// assembly must agree component by component when the channels
    /// coincide.
    #[test]
    fn the_closed_shell_limit_reproduces_the_restricted_periodic_beta() {
        let primitive = distorted_nacl();
        let replication = [2, 2, 2];
        let config = tight_solver();
        let restricted_options = options(false);
        let (mut restricted, supercell) =
            state(&primitive, replication, restricted_options.clone());
        let reference = super::super::field_beta::periodic_hyperpolarizability(
            &mut restricted,
            &supercell,
            replication,
            &restricted_options,
            &config,
            None,
        )
        .expect("restricted β");
        let forced_options = options(true);
        let (mut forced, supercell) = state(&primitive, replication, forced_options.clone());
        assert!(
            forced.electronic_state.alpha_density.is_some(),
            "force_unrestricted did not produce a spin-resolved state"
        );
        let split = periodic_hyperpolarizability_unrestricted(
            &mut forced,
            &supercell,
            replication,
            &forced_options,
            &config,
            None,
        )
        .expect("per-spin β on the split closed shell");
        let scale = reference.max_abs();
        let gap = worst_gap(&split.tensor, &reference.tensor);
        let cov_gap = worst_gap(&split.covariant, &reference.covariant);
        eprintln!(
            "[open-shell periodic β, closed-shell limit {replication:?}] |β| {scale:.6e}; per-spin \
             vs restricted {gap:.3e} ({:.3e} rel); covariant leg {cov_gap:.3e} on {:.3e}; \
             interchange residue {:.6e} vs {:.6e}; Kleinman {:.3e}; α^cell_xx {:.10e} vs {:.10e}",
            gap / scale,
            reference.covariant_max_abs(),
            split.interchange_residue,
            reference.interchange_residue,
            split.kleinman_asymmetry,
            split.polarizability[0][0],
            reference.polarizability[0][0]
        );
        assert!(scale > 1.0e-2, "vacuous: |β| {scale:.3e}");
        assert!(
            gap <= 1.0e-8 * scale,
            "closed-shell limit: {gap:.3e} on {scale:.3e}"
        );
        assert!(
            cov_gap <= 1.0e-8 * scale.max(reference.covariant_max_abs()),
            "covariant leg in the closed-shell limit: {cov_gap:.3e}"
        );
        assert!(
            (split.interchange_residue - reference.interchange_residue).abs()
                <= 1.0e-8 * scale.max(reference.interchange_residue),
            "interchange residue in the closed-shell limit: {:.3e} vs {:.3e}",
            split.interchange_residue,
            reference.interchange_residue
        );
        assert!(
            (split.polarizability[0][0] - reference.polarizability[0][0]).abs()
                <= 1.0e-9 * reference.polarizability[0][0].abs(),
            "α^cell in the closed-shell limit"
        );
        assert!(split.kleinman_asymmetry <= 1.0e-10 * scale);
    }

    /// GATE 2: the big-box limit on a genuine radical against the molecular
    /// open-shell analytic `β`; GATE 3 rides along (non-vacuity, Kleinman).
    #[test]
    fn the_big_box_limit_reproduces_the_molecular_open_shell_hyperpolarizability() {
        let calc = calculator();
        let isolated =
            Molecule::with_charge_and_multiplicity(hydrogen_trimer_atoms(), 0, 2).expect("H3");
        let molecular = crate::response::hyperpolarizability::analytic_hyperpolarizability(
            &calc,
            &isolated,
            &GeneratedScfOptions::default(),
        )
        .expect("molecular open-shell β");
        let reference = max_abs(&molecular.tensor);
        assert!(reference > 1.0, "vacuous: molecular |β| {reference:.3e}");
        let sides = [20.0_f64, 30.0];
        let mut deviations = Vec::new();
        for side in sides {
            let boxed = Molecule::with_charge_and_multiplicity(hydrogen_trimer_atoms(), 0, 2)
                .expect("H3")
                .with_cell(
                    Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]])
                        .expect("box"),
                );
            let replication = [1, 1, 1];
            let opts = options(false);
            let (mut generated, supercell) = state(&boxed, replication, opts.clone());
            assert!(
                generated.electronic_state.alpha_density.is_some(),
                "not open shell"
            );
            let beta = periodic_hyperpolarizability_unrestricted(
                &mut generated,
                &supercell,
                replication,
                &opts,
                &ResponseSolverConfig::default(),
                None,
            )
            .expect("open-shell periodic β");
            beta.require_converged().expect("converged");
            let worst = worst_gap(&beta.tensor, &molecular.tensor);
            eprintln!(
                "[open-shell periodic β, big box L = {side}] worst element deviation {:.3e} \
                 relative to |β_mol| {reference:.3e}; covariant leg {:.3e}; Kleinman {:.3e}; \
                 interchange residue {:.3e}; interpolant defect {:.3e}; β_xxx cell {:.6} vs mol \
                 {:.6}",
                worst / reference,
                beta.covariant_max_abs(),
                beta.kleinman_asymmetry,
                beta.interchange_residue,
                beta.interpolant_defect,
                beta.tensor[0][0][0],
                molecular.tensor[0][0][0]
            );
            assert!(
                beta.kleinman_asymmetry <= 1.0e-8 * beta.max_abs(),
                "Kleinman asymmetry {:.3e}",
                beta.kleinman_asymmetry
            );
            deviations.push(worst / reference);
        }
        assert!(
            deviations[1] < deviations[0],
            "the deviation does not shrink with the box: {deviations:?}"
        );
        assert!(
            deviations[1] <= 1.0e-2,
            "the 30-bohr box is not the molecular limit: {:.3e}",
            deviations[1]
        );
    }

    /// GATE 3: a genuine open-shell crystal — the H₃ doublet chain — is
    /// non-vacuous, Kleinman symmetric, and reports its interchange residue.
    #[test]
    fn the_open_shell_chain_is_non_vacuous_and_kleinman_symmetric() {
        let replication = [3, 1, 1];
        let opts = options(false);
        let (mut generated, supercell) = state(&hydrogen_trimer_chain(), replication, opts.clone());
        assert!(
            generated.electronic_state.alpha_density.is_some(),
            "not open shell"
        );
        let beta = periodic_hyperpolarizability_unrestricted(
            &mut generated,
            &supercell,
            replication,
            &opts,
            &tight_solver(),
            None,
        )
        .expect("open-shell periodic β");
        beta.require_converged().expect("converged");
        let scale = beta.max_abs();
        eprintln!(
            "[open-shell periodic β, H3 chain {replication:?}] |β| {scale:.6e}; β_xxx {:+.6e}; \
             covariant leg {:.3e}; Kleinman {:.3e}; interchange residue {:.3e} ({:.3e} rel); \
             interpolant defect {:.3e}; α^cell_xx {:.6e}",
            beta.tensor[0][0][0],
            beta.covariant_max_abs(),
            beta.kleinman_asymmetry,
            beta.interchange_residue,
            beta.interchange_residue / scale,
            beta.interpolant_defect,
            beta.polarizability[0][0]
        );
        assert!(scale > 1.0e-1, "vacuous: |β| {scale:.3e}");
        assert!(
            beta.covariant_max_abs() > 1.0e-6 * scale,
            "the covariant leg is vacuous on a chain: {:.3e}",
            beta.covariant_max_abs()
        );
        assert!(
            beta.kleinman_asymmetry <= 1.0e-10 * scale,
            "Kleinman asymmetry {:.3e}",
            beta.kleinman_asymmetry
        );
        assert!(
            beta.interpolant_defect <= 1.0e-8,
            "{:.3e}",
            beta.interpolant_defect
        );
    }
}
