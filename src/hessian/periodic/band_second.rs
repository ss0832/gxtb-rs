// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic (Γ) H0 frozen-density Hessian — the image-resolved EHT product
//! rule (the periodic Γ Hessian work `band_second`).
//!
//! # Why this cannot reuse the molecular assembler
//!
//! Molecularly the H0 energy factorizes as `Σ_ij f_ij · (P ⊙ S̃)_ij` with ONE
//! shell-pair prefactor matrix `f`, so its Hessian splits into four terms that
//! each contract a single `nshell × nshell` object
//! (`h0_molecular_frozen_density_hessian`). Under periodicity
//!
//! ```text
//!     H0_Γ = Σ_T f(r_T) ⊙ S̃(T)
//! ```
//!
//! is a PER-IMAGE product: the prefactor is evaluated at that image's pair
//! distance, so no single `f` can be pulled out of the fold. This module
//! therefore walks (shell pair × image) and accumulates the product rule
//! image by image:
//!
//! ```text
//!  d²E_H0/dR_a dR_b = Σ_{pairs,T} [ (d²f_T) m_T
//!                                 + (df_T)_a (n_T)_b + (df_T)_b (n_T)_a
//!                                 + f_T (d²m̃_T)_ab ]
//!                   + Σ_μ P_μμ d²level_{s(μ)}/dR_a dR_b        (home diagonal)
//! ```
//!
//! with the per-pair-per-image scalars
//! `m_T = Σ_{μ∈l,ν∈r} P_μν S̃_μν(T)`, `n_T[b] = Σ P_μν ∂S̃_μν(T)/∂R_b`, and
//! `d²m̃_T = Σ P_μν ∂²S̃_μν(T)/∂R_a∂R_b`. The last term is the folded scaled
//! overlap Hessian weighted by `f_T` INSIDE the image loop — supplied by
//! [`crate::hessian::overlap::overlap_scaled_second_derivative_contract_scaled_images`].
//!
//! # Descriptor chain
//!
//! `f` depends on the pair distance `r_T` and on the two shells' EHT levels,
//! which are CN-linear. Using the shared primitive
//! [`crate::formula::h0::eht_prefactor_second_derivatives`] in the descriptor
//! variables `(r, CN_a, CN_b)`, the Cartesian chain is
//!
//! ```text
//!   (df)_a  = Σ_v g_v v_a
//!   (d²f)_ab = Σ_vw H_vw v_a w_b + Σ_v g_v v_ab
//! ```
//!
//! with `v ∈ {r_T, CN_A(l), CN_A(r)}`. ★ SAME-ATOM images (`A(l) == A(r)`,
//! any `T`) have `r_T = |T|` INDEPENDENT of the positions, so `r_a = r_ab = 0`
//! there and only the CN legs survive — the exact periodic analogue of the
//! molecular "same-atom pairs contribute no distance channel" rule, and the
//! reason the value builder skips their direct derivative too.

use crate::error::{GxtbError, Result};
use crate::formula::h0::{
    eht_prefactor, eht_prefactor_second_derivatives, hamiltonian_pair_scale, wolfsberg_pair,
};
use crate::hessian::overlap::{
    RawOverlapHessianContext, for_each_band_pair_image,
    overlap_scaled_second_derivative_contract_scaled_images,
};
use crate::integrals::{
    GeneratedScfOptions, ShellBasis, scaled_spherical_block, scaled_spherical_block_derivs_wrt_a,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

/// Per-atom CN first and second derivatives for one CN flavour.
///
/// The CN VALUES were carried here too, for a frozen-assembly consumer that
/// never arrived: no build read them, so they are gone and the two producers
/// (`gxtb_erf` here, the literal in `frozen_total`) no longer copy the vector.
/// Every consumer of this type differentiates -- the shell levels move with
/// `dCN`, not with `CN` -- and `coordination::gxtb_erf_coordination_numbers`
/// is one call away for anything that needs the values back.
pub(crate) struct CoordinationDerivatives {
    /// `first[atom][dof]`.
    pub(crate) first: Vec<Vec<f64>>,
    /// `second[atom]` is `3N × 3N`.
    pub(crate) second: Vec<Matrix>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl CoordinationDerivatives {
    /// The g-xTB erf CN (the flavour that drives the H0 shell levels), with its
    /// periodic-aware first and second derivatives.
    pub(crate) fn gxtb_erf(parameters: &ParameterStore, molecule: &Molecule) -> Result<Self> {
        let nat = molecule.len();
        let ndof = 3 * nat;
        let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)?;
        let first: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| cn.derivatives[i][a / 3][a % 3]).collect())
            .collect();
        let mut second = Vec::with_capacity(nat);
        for atom in 0..nat {
            let mut hessian = Matrix::zeros(ndof, ndof);
            crate::hessian::analytic::coordination_number_atom_hessian(
                molecule,
                parameters,
                atom,
                &mut hessian,
            )?;
            second.push(hessian);
        }
        Ok(Self { first, second })
    }
}

/// `Σ_{μ∈l,ν∈r} P_μν B_{μν}` over one shell pair's AO sub-block, symmetrized
/// in `P` (the folded `S̃_Γ` block is mirrored onto `(r,l)` by the band
/// assembler, so an off-diagonal shell pair contributes twice).
#[inline]
fn pair_contract(density: &Matrix, left: &ShellBasis, right: &ShellBasis, block: &Matrix) -> f64 {
    let (ol, or) = (left.ao_offset, right.ao_offset);
    let mut sum = 0.0;
    for p in 0..left.ao_count {
        for q in 0..right.ao_count {
            let w = 0.5 * (density[(ol + p, or + q)] + density[(or + q, ol + p)]);
            sum += w * block[(p, q)];
        }
    }
    sum
}

/// The PERIODIC H0 frozen-density Hessian `d²(Σ P H0_Γ)/dR dR` at fixed
/// density (the Γ analogue of `h0_molecular_frozen_density_hessian`).
///
/// `context` supplies the folded `d²S̃_Γ` channels (its image set and geometry
/// drivers are already periodic); `cn` supplies the g-xTB erf CN chain that
/// moves the shell levels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn h0_periodic_frozen_density_hessian(
    molecule: &Molecule,
    shells: &[ShellBasis],
    options: &GeneratedScfOptions,
    context: &RawOverlapHessianContext,
    cn: &CoordinationDerivatives,
    density: &Matrix,
    ao_shell: &[usize],
    pp_step: f64,
) -> Result<Matrix> {
    {
        let _scope = crate::profiler::profile_scope("hessian.frozen.h0_kernels");
        if let Some(hessian) = super::h0_second::h0_hessian(context, cn, options, density)? {
            return Ok(hessian);
        }
    }
    let nat = molecule.len();
    let ndof = 3 * nat;
    let images = context.pair_images();

    // `scaled_basis_pair_response_blocks` only BUILDS its `dq` blocks when the
    // options carry `initial_charge_derivatives` — the production gate for
    // "does the basis charge move with geometry". Here the dq chain-rule
    // scalars come from the context's (periodic, exact) `dq/dR` drivers, so we
    // enable block construction with a placeholder exactly the way the
    // periodic STRAIN builders do (`periodic_band.rs`); the placeholder values
    // are never read — only the blocks are.
    let response_options: GeneratedScfOptions = {
        let mut local = options.clone();
        if local.initial_charge_derivatives.is_none() {
            local.initial_charge_derivatives = Some(vec![vec![[0.0; 3]; nat]; nat]);
        }
        local
    };

    // Attribution section for the Hessian profile (the H0 base term had no
    // scope); the explicit drop closes the section.
    let h0_base_scope = crate::profiler::profile_scope("hessian.frozen.h0_base");
    // --- Term4: Σ_T f_T · Σ P d²S̃(T), folded with the per-image prefactor. ---
    // ★ The HOME SAME-SHELL block is excluded for structural fidelity: the
    // band builder overrides its AO diagonal with the BARE shell level (not
    // `f·S̃`), so that block is outside the `f·S̃` product rule. MEASURED as a
    // numerical no-op (an A/B on the FD gate moved max dev by <1e-15): the
    // self-overlap `S̃_μμ` is coefficient-normalized to a constant and its AO
    // off-diagonal vanishes identically by angular symmetry, so every
    // derivative of that block is zero anyway. Kept so the correspondence to
    // the value builder is explicit rather than accidental.
    let mut hessian = overlap_scaled_second_derivative_contract_scaled_images(
        context,
        density,
        pp_step,
        &|left: &ShellBasis, right: &ShellBasis, distance: f64| {
            if left.ao_offset == right.ao_offset && distance <= 1.0e-12 {
                return 0.0;
            }
            periodic_pair_prefactor(left, right, distance)
        },
    )?;

    // --- Terms 1-3 over (shell pair × image). ---
    // Descriptor derivative buffers reused per pair/image.
    // Ordered parallel integral precompute: the value block, its
    // center-derivative blocks and the coefficient-response blocks per image
    // are built in parallel in item order; every contraction and the
    // descriptor chain stay serial in item order below, so the result is
    // bit-identical to the former serial fold. No lock, no shared mutable
    // state.
    struct H0ImageData {
        block: Matrix,
        derivs: Option<[Matrix; 3]>,
        responses: crate::integrals::BasisPairResponseBlocks,
    }
    use rayon::prelude::*;
    let mut df = vec![0.0f64; ndof];
    let mut dn = vec![0.0f64; ndof];
    let mut radial_cn_mixed = vec![0.0; ndof];
    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let (atom_l, atom_r) = (left.atom_index, right.atom_index);
            let same_atom = atom_l == atom_r;
            let same_shell = left_index == right_index;
            // The band fold mirrors an off-diagonal shell pair onto (r,l); the
            // AO contraction below already symmetrizes P, so the mirrored half
            // is accounted for by this factor.
            let pair_factor = if same_shell { 1.0 } else { 2.0 };
            let a_shell = left.h0_shell;
            let b_shell = right.h0_shell;
            let rcov = a_shell.covalent_radius + b_shell.covalent_radius;
            let wolfsberg = wolfsberg_pair(a_shell, b_shell);
            let pair_scale = hamiltonian_pair_scale(a_shell, b_shell);
            let cn_shift_a = -left.shell_level_derivative_factor;
            let cn_shift_b = -right.shell_level_derivative_factor;

            // The home same-shell block carries the BARE level on its AO
            // diagonal (handled separately below) and a zero-distance
            // prefactor block elsewhere; skip it in the enumeration — its
            // off-diagonal AO elements of S̃ vanish for a self-overlap.
            let mut shifted_images = Vec::new();
            for_each_band_pair_image(left, right, images, |shifted, distance| {
                if same_shell && distance <= 1.0e-12 {
                    return Ok(());
                }
                shifted_images.push((shifted.clone(), distance));
                Ok(())
            })?;
            let image_data = shifted_images
                .par_iter()
                .map(|(shifted, _)| -> Result<H0ImageData> {
                    Ok(H0ImageData {
                        block: scaled_spherical_block(left, shifted, options.diatomic_scales)?,
                        derivs: (!same_atom)
                            .then(|| {
                                scaled_spherical_block_derivs_wrt_a(
                                    left,
                                    shifted,
                                    options.diatomic_scales,
                                )
                                .map(|(_, derivs)| derivs)
                            })
                            .transpose()?,
                        responses: crate::integrals::scaled_basis_pair_response_blocks(
                            left,
                            shifted,
                            &response_options,
                        )?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            for ((shifted, distance), data) in shifted_images.iter().zip(&image_data) {
                let distance = *distance;
                let poly_a = crate::formula::shell_polynomial(
                    a_shell.shpoly_element,
                    a_shell.shpoly_shell,
                    distance,
                    rcov,
                );
                let poly_b = crate::formula::shell_polynomial(
                    b_shell.shpoly_element,
                    b_shell.shpoly_shell,
                    distance,
                    rcov,
                );
                let dpoly_a = crate::formula::shell_polynomial_deriv_r(
                    a_shell.shpoly_element,
                    a_shell.shpoly_shell,
                    distance,
                    rcov,
                );
                let dpoly_b = crate::formula::shell_polynomial_deriv_r(
                    b_shell.shpoly_element,
                    b_shell.shpoly_shell,
                    distance,
                    rcov,
                );
                let d2poly_a = crate::formula::shell_polynomial_deriv2_r(
                    a_shell.shpoly_element,
                    a_shell.shpoly_shell,
                    rcov,
                );
                let d2poly_b = crate::formula::shell_polynomial_deriv2_r(
                    b_shell.shpoly_element,
                    b_shell.shpoly_shell,
                    rcov,
                );
                let pref = eht_prefactor_second_derivatives(
                    wolfsberg * pair_scale,
                    a_shell.level,
                    b_shell.level,
                    cn_shift_a,
                    cn_shift_b,
                    poly_a,
                    dpoly_a,
                    d2poly_a,
                    poly_b,
                    dpoly_b,
                    d2poly_b,
                );

                // m_T = Σ P S̃(T) (scalar) and n_T[b] = Σ P dS̃(T)/dR_b.
                let block = &data.block;
                let m_t = pair_factor * pair_contract(density, left, right, block);

                // n_T: direct center leg (different atoms only — a same-atom
                // image pair moves rigidly) + the q-vSZP coefficient legs.
                dn.iter_mut().for_each(|v| *v = 0.0);
                if !same_atom {
                    let dblocks = data.derivs.as_ref().ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "H0 periodic precompute inconsistent: deriv blocks missing for a \
                             different-atom pair"
                                .to_string(),
                        )
                    })?;
                    for axis in 0..3 {
                        let s = pair_factor * pair_contract(density, left, right, &dblocks[axis]);
                        dn[3 * atom_l + axis] += s;
                        dn[3 * atom_r + axis] -= s;
                    }
                }
                // Coefficient-response legs: the SAME four blocks the band
                // derivative builder folds, contracted with `P` and scattered
                // through the context's (periodic) `dq/dR` / `dCN/dR` drivers.
                let responses = &data.responses;
                let mut scatter = |block: &Option<Matrix>, atom: usize, charge_leg: bool| {
                    let Some(block) = block else {
                        return;
                    };
                    let s = pair_factor * pair_contract(density, left, right, block);
                    if s == 0.0 {
                        return;
                    }
                    let driver = if charge_leg {
                        context.dq_dr_row(atom)
                    } else {
                        context.dcn_dr_row(atom)
                    };
                    for (b, slot) in dn.iter_mut().enumerate() {
                        *slot += s * driver[b];
                    }
                };
                scatter(&responses.left_dq, atom_l, true);
                scatter(&responses.left_dcn, atom_l, false);
                scatter(&responses.right_dq, atom_r, true);
                scatter(&responses.right_dcn, atom_r, false);

                // Descriptor chain for f(r, CN_l, CN_r). The CN first
                // derivatives can span the entire cell. The radius gradient
                // and radius Hessian touch only the two moved centres.
                let cn_l = &cn.first[atom_l];
                let cn_r = &cn.first[atom_r];
                let [d_radius, d_cn_l, d_cn_r] = pref.gradient;
                let radial = !same_atom && distance > 1.0e-12;
                for a in 0..ndof {
                    df[a] = d_cn_l * cn_l[a] + d_cn_r * cn_r[a];
                }
                let unit = if radial {
                    std::array::from_fn(|axis| (left.center[axis] - shifted.center[axis]) / distance)
                } else {
                    [0.0; 3]
                };
                if radial {
                    for (axis, &u) in unit.iter().enumerate() {
                        df[3 * atom_l + axis] += d_radius * u;
                        df[3 * atom_r + axis] -= d_radius * u;
                    }
                }

                // The dense CN block of m_T d²f, and df ⊗ dn + dn ⊗ df.
                let d_cn_l = m_t * d_cn_l;
                let d_cn_r = m_t * d_cn_r;
                let h_cn_ll = m_t * pref.hessian[1][1];
                let h_cn_lr = m_t * pref.hessian[1][2];
                let h_cn_rr = m_t * pref.hessian[2][2];
                let d2_cn_l = cn.second[atom_l].data();
                let d2_cn_r = cn.second[atom_r].data();
                for (a, row) in hessian.data_mut().chunks_exact_mut(ndof).enumerate() {
                    let l = h_cn_ll * cn_l[a] + h_cn_lr * cn_r[a];
                    let r = h_cn_lr * cn_l[a] + h_cn_rr * cn_r[a];
                    let first = a * ndof;
                    let d2_l = &d2_cn_l[first..first + ndof];
                    let d2_r = &d2_cn_r[first..first + ndof];
                    let df_a = df[a];
                    let dn_a = dn[a];
                    for b in 0..ndof {
                        row[b] += l * cn_l[b] + r * cn_r[b]
                            + d_cn_l * d2_l[b] + d_cn_r * d2_r[b]
                            + df_a * dn[b] + dn_a * df[b];
                    }
                }

                if radial {
                    let h_radius_l = m_t * pref.hessian[0][1];
                    let h_radius_r = m_t * pref.hessian[0][2];
                    for b in 0..ndof {
                        radial_cn_mixed[b] = h_radius_l * cn_l[b] + h_radius_r * cn_r[b];
                    }
                    let centres = [(atom_l, 1.0), (atom_r, -1.0)];
                    let h_radius_radius = m_t * pref.hessian[0][0];
                    let distance_curvature = m_t * d_radius / distance;
                    // Radius-CN mixed outer products and the local 6 × 6
                    // radius block, including the transverse curvature of r.
                    for (atom_a, sign_a) in centres {
                        for (axis_a, &u_a) in unit.iter().enumerate() {
                            let a = 3 * atom_a + axis_a;
                            for (b, &mixed) in radial_cn_mixed.iter().enumerate() {
                                let term = (sign_a * u_a) * mixed;
                                hessian[(a, b)] += term;
                                hessian[(b, a)] += term;
                            }
                            for (atom_b, sign_b) in centres {
                                for (axis_b, &u_b) in unit.iter().enumerate() {
                                    let b = 3 * atom_b + axis_b;
                                    let uu = u_a * u_b;
                                    let kronecker = if axis_a == axis_b { 1.0 } else { 0.0 };
                                    hessian[(a, b)] += (sign_a * sign_b)
                                        * (h_radius_radius * uu + distance_curvature * (kronecker - uu));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // --- Home AO-diagonal bare level: Σ_μ P_μμ d²level_{s(μ)}. ---
    for (mu, &shell_index) in ao_shell.iter().enumerate() {
        let shell = &shells[shell_index];
        let factor = density[(mu, mu)] * shell.shell_level_derivative_factor;
        if factor == 0.0 {
            continue;
        }
        let atom = shell.atom_index;
        for a in 0..ndof {
            for b in 0..ndof {
                hessian[(a, b)] += factor * cn.second[atom][(a, b)];
            }
        }
    }

    drop(h0_base_scope);
    Ok(hessian)
}

/// The per-image EHT prefactor `f(r_T)` for one shell pair — the SAME formula
/// the band value builder applies to each image's scaled block.
#[inline]
pub(crate) fn periodic_pair_prefactor(left: &ShellBasis, right: &ShellBasis, distance: f64) -> f64 {
    let a_shell = left.h0_shell;
    let b_shell = right.h0_shell;
    let rcov = a_shell.covalent_radius + b_shell.covalent_radius;
    let poly_a = crate::formula::shell_polynomial(
        a_shell.shpoly_element,
        a_shell.shpoly_shell,
        distance,
        rcov,
    );
    let poly_b = crate::formula::shell_polynomial(
        b_shell.shpoly_element,
        b_shell.shpoly_shell,
        distance,
        rcov,
    );
    eht_prefactor(
        a_shell.level,
        b_shell.level,
        wolfsberg_pair(a_shell, b_shell),
        poly_a,
        poly_b,
    ) * hamiltonian_pair_scale(a_shell, b_shell)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::{
        build_periodic_band_matrices, build_shell_basis, eeqbc2025_basis_charges,
        periodic_band_cutoff, qvszp_mctc_erf_coordination_numbers,
    };
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    /// the periodic Γ Hessian band_second gate (H0 sector): the image-resolved EHT product rule at
    /// FROZEN density vs a 4-corner FD of `tr(P·H0_Γ)` rebuilt through the
    /// PRODUCTION band fold at each displaced geometry (cell preserved, CN /
    /// basis charges / levels all re-derived — the full chain the analytic
    /// terms model: per-image prefactor distance channel, the CN level chain,
    /// the folded `d²S̃_Γ`, and the home-diagonal bare level).
    #[test]
    fn periodic_h0_frozen_density_hessian_matches_production_finite_difference() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.43, 0.0, 1.11],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.43, 0.0, 1.11],
                },
            ],
            0,
        )
        .expect("molecule")
        .with_cell(cell.clone());
        let nat = molecule.len();
        let options = GeneratedScfOptions::default();

        let mut value_opts = options.clone();
        value_opts.include_derivative_buffers = false;
        let build_shells = |mol: &Molecule| {
            let bcn = qvszp_mctc_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let h0cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values;
            let ch = eeqbc2025_basis_charges(&parameters, mol).unwrap();
            build_shell_basis(&parameters, mol, &bcn, &h0cn, &ch, &value_opts).unwrap()
        };

        let base_shells = build_shells(&molecule);
        let cutoff = periodic_band_cutoff(&base_shells);
        let nao = base_shells
            .last()
            .map(|s| s.ao_offset + s.ao_count)
            .unwrap_or(0);
        let mut ao_shell = vec![0usize; nao];
        for (index, shell) in base_shells.iter().enumerate() {
            for p in 0..shell.ao_count {
                ao_shell[shell.ao_offset + p] = index;
            }
        }

        // A fixed synthetic FROZEN density (the Hessian term is linear in P;
        // a deterministic dense P exercises every AO pair including the
        // home diagonal).
        let f = |i: usize| 0.2 + 0.06 * i as f64;
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = f(i) * f(j) + if i == j { 0.5 } else { 0.0 };
            }
        }

        let context =
            RawOverlapHessianContext::build(&parameters, &molecule, &options, 1.0e-3).unwrap();
        let cn = CoordinationDerivatives::gxtb_erf(&parameters, &molecule).unwrap();
        let analytic = h0_periodic_frozen_density_hessian(
            &molecule,
            context.shells(),
            &options,
            &context,
            &cn,
            &density,
            &ao_shell,
            1.0e-3,
        )
        .unwrap();

        let energy_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(atom_index, axis, delta) in shifts {
                atoms[atom_index].position[axis] += delta;
            }
            let displaced = Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone());
            let shells = build_shells(&displaced);
            let band = build_periodic_band_matrices(
                &displaced,
                &cell,
                &shells,
                &[],
                &[],
                &value_opts,
                cutoff,
            )
            .unwrap();
            density.trace_product(&band.h0).unwrap()
        };

        let h = 1.0e-3;
        let mut max_dev = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for a in 0..3 * nat {
            for b in a..3 * nat {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| energy_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                max_dev = max_dev.max((analytic[(a, b)] - fd).abs());
                max_ref = max_ref.max(fd.abs());
            }
        }
        eprintln!("PERIODIC_H0_D2 max dev = {max_dev:.3e}, max |H_fd| = {max_ref:.3e}");
        assert!(
            max_ref > 1.0e-2,
            "periodic H0 Hessian gate vacuous: max |H_fd| = {max_ref:.3e}"
        );
        assert!(
            max_dev < 5.0e-3,
            "periodic H0 frozen Hessian vs FD: max dev = {max_dev:.3e}"
        );
    }
}
