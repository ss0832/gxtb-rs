// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Tier-1 frozen-density (explicit `L_ab`) energy-Hessian assembler.
//!
//! The analytic Hessian of a g-xTB energy term splits into a **frozen-density**
//! part (the explicit second derivative at a fixed density `P`) and a **density
//! relaxation** part (the CPSCF `dP/dR` response, a separate follow-on). This
//! module builds the frozen-density part term by term, reusing the FD-validated
//! descriptor second-derivative kernels (`crate::formula`) and the generic
//! chain-rule/geometry-kernel assemblers (`crate::hessian::terms`,
//! `crate::hessian::energy_response`). Each per-term assembler is
//! **descriptor-agnostic**: it takes the term's descriptor geometry derivatives
//! (`dq/dR`, `d²q/dR²`, `dCN/dR`, `d²CN/dR²`, …) as inputs, so it is independent of
//! WHERE those come from (production Mulliken charges / coordination numbers) and
//! is validated in isolation against a finite difference of the term's own energy.
//!
//! ## The classical two-body terms (repulsion, D4 two-body)
//!
//! Both are a pair sum `E = Σ_{i<j} E_pair(r_ij, q_i, q_j, CN_i, CN_j)` whose pair
//! energy has an FD-validated `∂E/∂v` / `∂²E/∂v²` in the five descriptors
//! `v = (r, q_i, q_j, CN_i, CN_j)` ([`crate::formula::repulsion_pair_energy_second_derivatives`],
//! [`crate::formula::d4_two_body_pair_energy_second_derivatives`]). The frozen-density
//! Cartesian Hessian is the multivariate chain rule
//! `H_ab = Σ_k g_k v_{k,ab} + Σ_{kl} h_kl v_{k,a} v_{l,b}` — including the `r–q`,
//! `r–CN`, `q–CN` **mixed** blocks — assembled per pair by
//! [`accumulate_pair_rqcn_hessian`] (a thin, shared wrapper over the validated
//! [`add_scalar_chain_rule_hessian`]). The distance descriptor `r_ij` has the
//! closed-form geometry derivatives supplied by [`distance_descriptor_derivatives`];
//! the charge / coordination descriptors come from the frozen-density Mulliken
//! second derivatives ([`crate::hessian::overlap`]) and the coordination-number
//! Hessian ([`crate::hessian::analytic`]).

use crate::error::{GxtbError, Result};
use crate::formula::{
    AesAtomicMultipoles, D4PolarizabilityDerivatives, D4SRevParameters, RepulsionElement,
    RepulsionPair, d2switch_first_order_dq, d4_c6_second_derivatives,
    d4_two_body_pair_energy_second_derivatives, dswitch_first_order_dq, first_order_switch,
    fourth_order_charge_energy_potential, mfx_energy_fock_overlap, onsite_ofx_energy_fock_adjoint,
    repulsion_pair_energy_second_derivatives, symmetric_dual_density,
    third_order_onsite_shell_energy_potential, xtb_screened_atm_triple_geometry_hessian,
};
use crate::hessian::energy_response::{add_descriptor_kernel_hessian, add_geometry_kernel_hessian};
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::hessian::terms::{
    SiteCurvature, add_chain_rule_first_parts, add_chain_rule_second, add_scalar_chain_rule_hessian,
};
use crate::matrix::Matrix;

/// Closed-form geometry derivatives of the internuclear distance descriptor
/// `r_ij = |R_i − R_j|`, packed into a full `3N` first-derivative vector and a
/// `3N×3N` second-derivative matrix (only the `i`/`j` Cartesian blocks are
/// nonzero). With `u = (R_i − R_j)/r`:
/// `∂r/∂R_i = u`, `∂r/∂R_j = −u`; and `∂²r/∂R_i∂R_i = (I − u⊗u)/r`,
/// `∂²r/∂R_i∂R_j = −(I − u⊗u)/r`, `∂²r/∂R_j∂R_j = (I − u⊗u)/r`. Returns
/// `(r, dr, d2r)`; `r ≤ 0` yields zero derivatives (caller skips the pair).
pub fn distance_descriptor_derivatives(
    positions: &[[f64; 3]],
    i: usize,
    j: usize,
) -> (f64, Vec<f64>, Matrix) {
    distance_descriptor_derivatives_image(positions, i, j, [0.0; 3])
}

/// Image-aware [`distance_descriptor_derivatives`] (the periodic Γ Hessian work): the descriptor is
/// `r = |R_i − R_j + T|` for the lattice translation `T`. ★ A SELF-pair
/// (`i == j`) at `T ≠ 0` has `r = |T|` INDEPENDENT of every position — both
/// copies move together — so its first AND second derivatives vanish
/// identically; the routine returns the value with zero derivative buffers,
/// which is exactly what the pair terms need (the self-image still contributes
/// to the ENERGY, and its charge / coordination descriptor legs are still
/// live, but it carries no distance channel).
pub fn distance_descriptor_derivatives_image(
    positions: &[[f64; 3]],
    i: usize,
    j: usize,
    translation: [f64; 3],
) -> (f64, Vec<f64>, Matrix) {
    let nat = positions.len();
    let ndof = 3 * nat;
    let rvec = [
        positions[i][0] - positions[j][0] + translation[0],
        positions[i][1] - positions[j][1] + translation[1],
        positions[i][2] - positions[j][2] + translation[2],
    ];
    let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
    if i == j {
        return (r, vec![0.0; ndof], Matrix::zeros(ndof, ndof));
    }
    distance_descriptor_derivatives_from_vector(nat, i, j, rvec, r)
}

fn distance_descriptor_derivatives_from_vector(
    nat: usize,
    i: usize,
    j: usize,
    rvec: [f64; 3],
    r: f64,
) -> (f64, Vec<f64>, Matrix) {
    let ndof = 3 * nat;
    let mut dr = vec![0.0; ndof];
    let mut d2r = Matrix::zeros(ndof, ndof);
    if r <= 1.0e-14 {
        return (r, dr, d2r);
    }
    let u = [rvec[0] / r, rvec[1] / r, rvec[2] / r];
    for axis in 0..3 {
        dr[3 * i + axis] = u[axis];
        dr[3 * j + axis] = -u[axis];
    }
    let mut proj = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            proj[a][b] = ((if a == b { 1.0 } else { 0.0 }) - u[a] * u[b]) / r;
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            let p = proj[a][b];
            d2r[(3 * i + a, 3 * i + b)] += p;
            d2r[(3 * j + a, 3 * j + b)] += p;
            d2r[(3 * i + a, 3 * j + b)] -= p;
            d2r[(3 * j + a, 3 * i + b)] -= p;
        }
    }
    (r, dr, d2r)
}

/// Accumulates one pair's five-descriptor `(r, q_i, q_j, CN_i, CN_j)` frozen-density
/// Hessian into `hessian` via the validated chain rule
/// [`add_scalar_chain_rule_hessian`]. `grad5`/`hess5` are the pair energy's
/// `∂E/∂v` / `∂²E/∂v²` (e.g. from
/// [`crate::formula::repulsion_pair_energy_second_derivatives`] or
/// [`crate::formula::d4_two_body_pair_energy_second_derivatives`]); the distance
/// descriptor's geometry derivatives are formed internally from `positions`, and
/// the charge/coordination descriptors are read from the per-atom slices
/// (`dq_dr[a]`/`d2q_dr[a]` = `∂q_a/∂R` / `∂²q_a/∂R²`, likewise for `CN`). This is
/// the shared backbone of the classical two-body term Hessians; it wires the five
/// descriptors to their geometry derivatives, so an error in the mixed `r–q`,
/// `r–CN`, or `q–CN` coupling is caught by the per-term energy finite difference.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_pair_rqcn_hessian(
    hessian: &mut Matrix,
    positions: &[[f64; 3]],
    i: usize,
    j: usize,
    grad5: [f64; 5],
    hess5: [[f64; 5]; 5],
    dq_dr: &[Vec<f64>],
    d2q_dr: &[Matrix],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
) -> Result<()> {
    accumulate_pair_rqcn_hessian_image(
        hessian, positions, i, j, [0.0; 3], grad5, hess5, dq_dr, d2q_dr, dcn_dr, d2cn_dr,
    )
}

/// Image-aware [`accumulate_pair_rqcn_hessian`] (the periodic Γ Hessian work): the pair's distance
/// descriptor is taken at the lattice translation `translation`, so a periodic
/// term is the SAME call inside an image loop. The charge / coordination
/// descriptors are per-ATOM and image-independent, so their legs are unchanged
/// — which is exactly why a SELF-image pair (`i == j`, `T ≠ 0`) still matters:
/// its distance channel is derivative-null but its `q`/`CN` legs are live.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_pair_rqcn_hessian_image(
    hessian: &mut Matrix,
    positions: &[[f64; 3]],
    i: usize,
    j: usize,
    translation: [f64; 3],
    grad5: [f64; 5],
    hess5: [[f64; 5]; 5],
    dq_dr: &[Vec<f64>],
    d2q_dr: &[Matrix],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
) -> Result<()> {
    accumulate_pair_rqcn_hessian_image_with_curvature(
        hessian,
        positions,
        i,
        j,
        translation,
        grad5,
        hess5,
        dq_dr,
        &mut SiteCurvature::Dense(d2q_dr),
        dcn_dr,
        d2cn_dr,
    )
}

/// [`accumulate_pair_rqcn_hessian_image`] with the charge legs' `g·d²q` routed
/// through `charge`: added from the materialized `d²q`, or deferred to the one
/// overlap-Hessian contraction of every term. The distance and coordination
/// legs are added in place either way, in the chain rule's descriptor order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_pair_rqcn_hessian_image_with_curvature(
    hessian: &mut Matrix,
    positions: &[[f64; 3]],
    i: usize,
    j: usize,
    translation: [f64; 3],
    grad5: [f64; 5],
    hess5: [[f64; 5]; 5],
    dq_dr: &[Vec<f64>],
    charge: &mut SiteCurvature<'_>,
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
) -> Result<()> {
    let ndof = hessian.nrows();
    let (_r, dr, d2r) = distance_descriptor_derivatives_image(positions, i, j, translation);
    // Descriptor order v = (r, q_i, q_j, CN_i, CN_j).
    let variable_first: [&[f64]; 5] = [&dr, &dq_dr[i], &dq_dr[j], &dcn_dr[i], &dcn_dr[j]];
    for v in &variable_first {
        if v.len() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: "pair descriptor first derivative".to_string(),
                expected: format!("{ndof} coordinates"),
                actual: format!("{} coordinates", v.len()),
            });
        }
    }
    // Σ_k g_k·d²v_k in descriptor order, then Σ_kl h_kl·dv_k⊗dv_l.
    add_chain_rule_second(hessian, grad5[0], &d2r, 0)?;
    charge.add(hessian, i, grad5[1])?;
    charge.add(hessian, j, grad5[2])?;
    add_chain_rule_second(hessian, grad5[3], &d2cn_dr[i], 3)?;
    add_chain_rule_second(hessian, grad5[4], &d2cn_dr[j], 4)?;
    let value_hessian = Matrix::from_vec(5, 5, hess5.iter().flatten().copied().collect())?;
    add_chain_rule_first_parts(hessian, &value_hessian, &variable_first)
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **repulsion** energy at
/// a fixed density. The repulsion energy is
/// `E = Σ_{i<j} Z_eff(q_i,CN_i) Z_eff(q_j,CN_j) K(r_ij, α(CN_i), α(CN_j))`
/// (`crate::formula::repulsion_energy_potential_gradient`); its pair second
/// derivatives in `(r, q_i, q_j, CN_i, CN_j)` come from
/// [`repulsion_pair_energy_second_derivatives`] and are wired to geometry by
/// [`accumulate_pair_rqcn_hessian`].
///
/// The charges `charges` are the frozen-density **Mulliken** atomic charges
/// (matching production, `cycle_build.rs`); the caller supplies their geometry
/// derivatives `dq_dr`/`d2q_dr` (`= −Σ P dS/dR` / `= −Σ P d²S/dR²`, from
/// [`crate::hessian::overlap`]) and the coordination-number derivatives
/// `dcn_dr`/`d2cn_dr`. Each per-atom slice has length `nat`; each inner vector /
/// matrix is `3N` / `3N×3N`. Only pairs within `cutoff` contribute.
#[allow(clippy::too_many_arguments)]
pub fn repulsion_frozen_density_hessian(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    charges: &[f64],
    coordination_numbers: &[f64],
    dq_dr: &[Vec<f64>],
    d2q_dr: &[Matrix],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    pair: &RepulsionPair,
    cutoff: f64,
) -> Result<Matrix> {
    repulsion_frozen_density_hessian_with_curvature(
        positions,
        elements,
        charges,
        coordination_numbers,
        dq_dr,
        SiteCurvature::Dense(d2q_dr),
        dcn_dr,
        d2cn_dr,
        pair,
        cutoff,
    )
}

/// [`repulsion_frozen_density_hessian`] with the charge curvature routed
/// through `charge` (see [`accumulate_pair_rqcn_hessian_image_with_curvature`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn repulsion_frozen_density_hessian_with_curvature(
    positions: &[[f64; 3]],
    elements: &[RepulsionElement],
    charges: &[f64],
    coordination_numbers: &[f64],
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    pair: &RepulsionPair,
    cutoff: f64,
) -> Result<Matrix> {
    let nat = positions.len();
    let ndof = 3 * nat;
    for (name, len) in [
        ("elements", elements.len()),
        ("charges", charges.len()),
        ("coordination_numbers", coordination_numbers.len()),
        ("dq_dr", dq_dr.len()),
        ("d2q_dr", charge.sites()),
        ("dcn_dr", dcn_dr.len()),
        ("d2cn_dr", d2cn_dr.len()),
    ] {
        if len != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("repulsion frozen-density Hessian {name}"),
                expected: format!("{nat} atom entries"),
                actual: format!("{len} entries"),
            });
        }
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    for i in 0..nat {
        for j in (i + 1)..nat {
            let rvec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
            if r <= 1.0e-14 || r > cutoff {
                continue;
            }
            let pair_hess = repulsion_pair_energy_second_derivatives(
                r,
                elements[i],
                elements[j],
                charges[i],
                charges[j],
                coordination_numbers[i],
                coordination_numbers[j],
                pair,
            );
            accumulate_pair_rqcn_hessian_image_with_curvature(
                &mut hessian,
                positions,
                i,
                j,
                [0.0; 3],
                pair_hess.gradient,
                pair_hess.hessian,
                dq_dr,
                &mut charge,
                dcn_dr,
                d2cn_dr,
            )?;
        }
    }
    Ok(hessian)
}

/// Per-pair inputs for the D4 two-body frozen-density Hessian. `c6` is the pair
/// dispersion coefficient with its `(q_i, q_j, CN_i, CN_j)` first (`dc6`) and
/// second (`d2c6`) derivatives — supplied by the descriptor model
/// ([`crate::formula::d4_update_atom_model_second`] → per-atom
/// [`crate::formula::D4PolarizabilityDerivatives`] →
/// [`crate::formula::d4_c6_second_derivatives`]). `kappa = 3·r4r2_i·r4r2_j` is the
/// element-CONSTANT `c8 = κ·c6` factor and `rdamp = √(3·r4r2_i·r4r2_j)` the
/// element-constant rational-damping critical radius; neither carries a
/// descriptor response, so the two-body energy is LINEAR in `c6` and the only
/// descriptor channel is `c6` itself.
#[derive(Clone, Copy, Debug)]
pub struct D4TwoBodyPairHessianInput {
    pub atom_i: usize,
    pub atom_j: usize,
    pub c6: f64,
    /// `∂c6/∂(q_i, q_j, CN_i, CN_j)`.
    pub dc6: [f64; 4],
    /// `∂²c6/∂(q_i, q_j, CN_i, CN_j)²`, symmetric.
    pub d2c6: [[f64; 4]; 4],
    pub kappa: f64,
    pub rdamp: f64,
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **D4 two-body**
/// (Becke-Johnson rational) dispersion at a fixed density. The pair energy
/// `E = −c6·G(r)` is linear in `c6`, so its second derivatives in
/// `(r, q_i, q_j, CN_i, CN_j)` ([`d4_two_body_pair_energy_second_derivatives`])
/// carry `−c6·G''` (r–r), the `−G'·dc6` r–c6 cross, and `−G·d2c6` (no `c6_a c6_b`
/// term). Each pair is wired to geometry by the shared
/// [`accumulate_pair_rqcn_hessian`] using the atomic charge/coordination geometry
/// derivatives; `s6`/`s8`/`a1`/`a2` are the global damping parameters. The
/// per-pair descriptor model (`c6`, `dc6`, `d2c6`, `kappa`, `rdamp`) is passed in
/// via [`D4TwoBodyPairHessianInput`] so this assembler is independent of the D4
/// reference-table plumbing.
#[allow(clippy::too_many_arguments)]
pub fn d4_two_body_frozen_density_hessian(
    positions: &[[f64; 3]],
    pairs: &[D4TwoBodyPairHessianInput],
    s6: f64,
    s8: f64,
    a1: f64,
    a2: f64,
    dq_dr: &[Vec<f64>],
    d2q_dr: &[Matrix],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
) -> Result<Matrix> {
    let nat = positions.len();
    let ndof = 3 * nat;
    let mut hessian = Matrix::zeros(ndof, ndof);
    for pair in pairs {
        let (i, j) = (pair.atom_i, pair.atom_j);
        let rvec = [
            positions[i][0] - positions[j][0],
            positions[i][1] - positions[j][1],
            positions[i][2] - positions[j][2],
        ];
        let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
        if r <= 1.0e-14 {
            continue;
        }
        let pair_hess = d4_two_body_pair_energy_second_derivatives(
            r, pair.c6, pair.dc6, pair.d2c6, s6, s8, pair.kappa, pair.rdamp, a1, a2,
        );
        accumulate_pair_rqcn_hessian(
            &mut hessian,
            positions,
            i,
            j,
            pair_hess.gradient,
            pair_hess.hessian,
            dq_dr,
            d2q_dr,
            dcn_dr,
            d2cn_dr,
        )?;
    }
    Ok(hessian)
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **D4 two-body** dispersion
/// wired END-TO-END through the real bilinear `nuclear frozen-Fock derivatives = I(α_A, α_B)` model (the
/// Casimir-Polder integral of the weighted atomic polarizabilities), rather than
/// taking `dc6`/`d2c6` pre-computed. For each pair it composes
/// [`d4_c6_second_derivatives`] (which turns the per-atom polarizability derivatives
/// [`D4PolarizabilityDerivatives`] into `∂nuclear frozen-Fock derivatives/∂v` and `∂²nuclear frozen-Fock derivatives/∂v²`,
/// `v = (q_i, q_j, CN_i, CN_j)`) with
/// [`d4_two_body_pair_energy_second_derivatives`], then wires it to geometry via
/// [`accumulate_pair_rqcn_hessian`].
///
/// Because `E = −nuclear frozen-Fock derivatives·G(r)` is LINEAR in nuclear frozen-Fock derivatives, the pair Hessian carries exactly:
/// - the **`r–nuclear frozen-Fock derivatives` cross** `∂²E/∂r∂v_k = −G'(r)·∂nuclear frozen-Fock derivatives/∂v_k` (radial × descriptor), and
/// - the **`C6A–C6B` cross-atom coupling** inside `∂²nuclear frozen-Fock derivatives/∂v_k∂v_l`: the bilinearity of
///   `I(α_A, α_B)` makes the same-atom blocks `I(d²α_A, α_B)` and the mixed atom-A/atom-B
///   blocks (`q_i q_j`, `q_i CN_j`, `CN_i CN_j`, …) `I(dα_A, dα_B)` — the latter are the
///   `C6_A`–`C6_B` polarizability-response couplings. There is NO `C6_a C6_b` term
///   (linearity in nuclear frozen-Fock derivatives).
///
/// `atom_models[A]` is atom `A`'s [`D4PolarizabilityDerivatives`] at its `(q_A, CN_A)`;
/// `r4r2[A]` its element expectation value (`κ = 3 r4r2_i r4r2_j`,
/// `rdamp = √κ`, both element-constant); `frequencies` the Casimir-Polder grid.
#[allow(clippy::too_many_arguments)]
pub fn d4_two_body_frozen_density_hessian_from_model(
    positions: &[[f64; 3]],
    atom_models: &[D4PolarizabilityDerivatives],
    frequencies: &[f64],
    r4r2: &[f64],
    s6: f64,
    s8: f64,
    a1: f64,
    a2: f64,
    dq_dr: &[Vec<f64>],
    d2q_dr: &[Matrix],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    cutoff: f64,
) -> Result<Matrix> {
    let nat = positions.len();
    let ndof = 3 * nat;
    if atom_models.len() != nat || r4r2.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 two-body model Hessian atom arrays".to_string(),
            expected: format!("{nat} atom entries"),
            actual: format!("{} models / {} r4r2", atom_models.len(), r4r2.len()),
        });
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    for i in 0..nat {
        for j in (i + 1)..nat {
            let rvec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
            if r <= 1.0e-14 || r > cutoff {
                continue;
            }
            // Real bilinear nuclear frozen-Fock derivatives model: value + (q_i,q_j,CN_i,CN_j) grad/Hessian, the
            // latter carrying the C6_A–C6_B cross-atom polarizability couplings.
            let c6 = d4_c6_second_derivatives(frequencies, &atom_models[i], &atom_models[j])?;
            let kappa = 3.0 * r4r2[i] * r4r2[j];
            let rdamp = kappa.sqrt();
            let pair_hess = d4_two_body_pair_energy_second_derivatives(
                r,
                c6.value,
                c6.gradient,
                c6.hessian,
                s6,
                s8,
                kappa,
                rdamp,
                a1,
                a2,
            );
            accumulate_pair_rqcn_hessian(
                &mut hessian,
                positions,
                i,
                j,
                pair_hess.gradient,
                pair_hess.hessian,
                dq_dr,
                d2q_dr,
                dcn_dr,
                d2cn_dr,
            )?;
        }
    }
    Ok(hessian)
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **second-order charge**
/// (isotropic electrostatic) energy `E = ½ q_shellᵀ γ(R) q_shell` at a fixed
/// density (`crate::formula::second_order_charge_energy_potential`). This is the
/// canonical geometry-dependent-kernel quadratic form, so its full second
/// derivative is the sum of THREE pieces (verified below to match the exact
/// `E = ½ yᵀ K(R) y` expansion `d²E = v·y_ab + y_aᵀ K y_b + y_aᵀ K_b y +
/// y_bᵀ K_a y + ½ yᵀ K_ab y`, `v = K y`):
///
/// 1. `v·q_ab` — the shell-charge second derivatives contracted with the SCC
///    potential `v = γ q` (the caller supplies `d2q_shell[s]` = `∂²q_s/∂R²`, from
///    the shell-masked frozen-density overlap Hessian);
/// 2. `q_aᵀ γ q_b` — the fixed-kernel descriptor contraction
///    ([`add_descriptor_kernel_hessian`]);
/// 3. `q_aᵀ γ_b q + q_bᵀ γ_a q + ½ qᵀ γ_ab q` — the moving-kernel geometry part
///    ([`add_geometry_kernel_hessian`]; `γ_a`/`γ_ab` are the shell-pair Coulomb
///    kernel's first/second geometry derivatives).
///
/// The `½` bookkeeping is the easily-mistaken part (the `v·y_ab` and `y_aᵀK y_b`
/// pieces carry NO `½`, only the pure-kernel `qᵀγ_ab q` does); the per-term energy
/// finite-difference test catches any factor error. `dq_dr[a]` is the length-`nshell`
/// vector `∂q_shell/∂R_a`; `dgamma[a]`/`d2gamma[a][b]` are `nshell×nshell`.
#[allow(clippy::too_many_arguments)]
pub fn second_order_charge_frozen_density_hessian(
    q_shell: &[f64],
    dq_dr: &[Vec<f64>],
    d2q_shell: &[Matrix],
    gamma: &Matrix,
    dgamma: &[Matrix],
    d2gamma: &[Vec<Matrix>],
) -> Result<Matrix> {
    let nshell = q_shell.len();
    let ndof = dq_dr.len();
    if d2q_shell.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "second-order charge shell second derivatives".to_string(),
            expected: format!("{nshell} shell second-derivative matrices"),
            actual: format!("{} matrices", d2q_shell.len()),
        });
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    // (1) v·q_ab, v = γ q (the SCC potential).
    let potential = gamma.mul_vec(q_shell)?;
    for (s, d2) in d2q_shell.iter().enumerate() {
        if d2.nrows() != ndof || d2.ncols() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("second-order charge shell {s} second derivative"),
                expected: format!("{ndof}x{ndof}"),
                actual: format!("{}x{}", d2.nrows(), d2.ncols()),
            });
        }
        let vs = potential[s];
        if vs == 0.0 {
            continue;
        }
        for a in 0..ndof {
            for b in 0..ndof {
                hessian[(a, b)] += vs * d2[(a, b)];
            }
        }
    }
    // (2) q_aᵀ γ q_b (fixed kernel).
    add_descriptor_kernel_hessian(&mut hessian, dq_dr, gamma)?;
    // (3) q_aᵀ γ_b q + q_bᵀ γ_a q + ½ qᵀ γ_ab q (moving kernel).
    add_geometry_kernel_hessian(&mut hessian, q_shell, dq_dr, dgamma, d2gamma)?;
    Ok(hessian)
}

/// Frozen-density Hessian (`3N×3N`) of the OFFSITE reference-coupled charge
/// energy family
///
/// ```text
///   E = sign · Σ_{i,j: atom(i)≠atom(j)} q_i · c_j · γ_(j,i)
/// ```
///
/// with `c` a geometry-CONSTANT reference vector (production
/// `charge_first_order_delta_reference`): the first-order OFFSITE term uses
/// `sign = −1` and the second-order REFERENCE term (`assembly.rs`
/// "second-order reference charge gradient", ON by default) uses `sign = +1` —
/// mirroring `first_order_offsite_energy_potential_gradient_with_atoms` /
/// `reference_offsite_energy_potential_gradient_with_atoms` exactly, including
/// the `γ_(j,i)` index order and the same-atom pair exclusion.
///
/// The energy is LINEAR in the (frozen-P Mulliken) shell charge `q`, so there
/// is no `q_a q_b` curvature; the three channels are `v·q_ab`
/// (`v_i = sign·Σ'_j c_j γ_(j,i)`, the production shell potential), the
/// charge–kernel crosses `dq_a·(sign·c·dγ_b) + dq_b·(sign·c·dγ_a)`, and the
/// moving-kernel piece `sign·Σ' q_i c_j d²γ_ab(j,i)`.
#[allow(clippy::too_many_arguments)]
pub fn offsite_reference_charge_frozen_density_hessian(
    q_shell: &[f64],
    dq_dr: &[Vec<f64>],
    d2q_shell: &[Matrix],
    constant_shell: &[f64],
    shell_atom: &[usize],
    sign: f64,
    gamma: &Matrix,
    dgamma: &[Matrix],
    d2gamma: &[Vec<Matrix>],
) -> Result<Matrix> {
    let nshell = q_shell.len();
    let ndof = dq_dr.len();
    if constant_shell.len() != nshell
        || shell_atom.len() != nshell
        || d2q_shell.len() != nshell
        || gamma.nrows() != nshell
        || gamma.ncols() != nshell
        || dgamma.len() != ndof
        || d2gamma.len() != ndof
    {
        return Err(GxtbError::DimensionMismatch {
            context: "offsite reference-coupled charge Hessian".to_string(),
            expected: format!("{nshell} shells and {ndof} Cartesian components"),
            actual: format!(
                "{} reference values, {} shell atoms, {} d2q, {}x{} gamma, {} dgamma, {} d2gamma",
                constant_shell.len(),
                shell_atom.len(),
                d2q_shell.len(),
                gamma.nrows(),
                gamma.ncols(),
                dgamma.len(),
                d2gamma.len()
            ),
        });
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    // v_i = sign · Σ'_j c_j γ_(j,i)  (the production shell potential).
    let mut potential = vec![0.0; nshell];
    for i in 0..nshell {
        for j in 0..nshell {
            if shell_atom[i] == shell_atom[j] {
                continue;
            }
            potential[i] += sign * constant_shell[j] * gamma[(j, i)];
        }
    }
    // (1) v · q_ab.
    for (s, d2) in d2q_shell.iter().enumerate() {
        if d2.nrows() != ndof || d2.ncols() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("offsite reference charge shell {s} second derivative"),
                expected: format!("{ndof}x{ndof}"),
                actual: format!("{}x{}", d2.nrows(), d2.ncols()),
            });
        }
        let vs = potential[s];
        if vs == 0.0 {
            continue;
        }
        for a in 0..ndof {
            for b in 0..ndof {
                hessian[(a, b)] += vs * d2[(a, b)];
            }
        }
    }
    // Per-DOF kernel-derivative contraction u_a[i] = sign · Σ'_j c_j dγ_a(j,i).
    let mut u = vec![vec![0.0; nshell]; ndof];
    for (a, dg) in dgamma.iter().enumerate() {
        for i in 0..nshell {
            let mut acc = 0.0;
            for j in 0..nshell {
                if shell_atom[i] == shell_atom[j] {
                    continue;
                }
                acc += constant_shell[j] * dg[(j, i)];
            }
            u[a][i] = sign * acc;
        }
    }
    for a in 0..ndof {
        for b in 0..ndof {
            // (2) dq_a·u_b + dq_b·u_a (charge–kernel crosses).
            let mut value = 0.0;
            for i in 0..nshell {
                value += dq_dr[a][i] * u[b][i] + dq_dr[b][i] * u[a][i];
            }
            // (3) sign · Σ' q_i c_j d²γ_ab(j,i) (moving kernel).
            let kab = &d2gamma[a][b];
            let mut kernel = 0.0;
            for i in 0..nshell {
                for j in 0..nshell {
                    if shell_atom[i] == shell_atom[j] {
                        continue;
                    }
                    kernel += q_shell[i] * constant_shell[j] * kab[(j, i)];
                }
            }
            hessian[(a, b)] += value + sign * kernel;
        }
    }
    Ok(hessian)
}

/// STREAMED variant of [`second_order_charge_frozen_density_hessian`]: the
/// moving-kernel `½ qᵀ γ_ab q` piece arrives PRECONTRACTED as a `3N×3N` matrix
/// (from `charge_gamma2_second_derivative_contractions` with the adjoint
/// `W = ½ q⊗q`), so the O(N⁴) materialized `d2gamma` tensor is never built --
/// the large-system memory fix. All other pieces are identical to the
/// materialized path.
pub fn second_order_charge_frozen_density_hessian_streamed(
    q_shell: &[f64],
    dq_dr: &[Vec<f64>],
    d2q_shell: &[Matrix],
    gamma: &Matrix,
    dgamma: &[Matrix],
    kernel_d2_contracted: &Matrix,
) -> Result<Matrix> {
    second_order_charge_frozen_density_hessian_streamed_with_curvature(
        q_shell,
        dq_dr,
        SiteCurvature::Dense(d2q_shell),
        gamma,
        dgamma,
        kernel_d2_contracted,
    )
}

/// [`second_order_charge_frozen_density_hessian_streamed`] with the `v·q_ab`
/// piece routed through `charge` (materialized, or deferred to the one
/// overlap-Hessian contraction of every term).
pub(crate) fn second_order_charge_frozen_density_hessian_streamed_with_curvature(
    q_shell: &[f64],
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
    gamma: &Matrix,
    dgamma: &[Matrix],
    kernel_d2_contracted: &Matrix,
) -> Result<Matrix> {
    let nshell = q_shell.len();
    let ndof = dq_dr.len();
    if charge.sites() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "second-order charge shell second derivatives (streamed)".to_string(),
            expected: format!("{nshell} shell second-derivative matrices"),
            actual: format!("{} matrices", charge.sites()),
        });
    }
    if kernel_d2_contracted.nrows() != ndof || kernel_d2_contracted.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "second-order charge precontracted kernel Hessian".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!(
                "{}x{}",
                kernel_d2_contracted.nrows(),
                kernel_d2_contracted.ncols()
            ),
        });
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    // (1) v·q_ab, v = γ q (the SCC potential).
    let potential = gamma.mul_vec(q_shell)?;
    for (s, &vs) in potential.iter().enumerate() {
        charge.add(&mut hessian, s, vs)?;
    }
    // (2) q_aᵀ γ q_b (fixed kernel).
    add_descriptor_kernel_hessian(&mut hessian, dq_dr, gamma)?;
    // (3a) q_aᵀ γ_b q + q_bᵀ γ_a q (moving-kernel crosses).
    crate::hessian::energy_response::add_geometry_kernel_crosses(
        &mut hessian,
        q_shell,
        dq_dr,
        dgamma,
    )?;
    // (3b) ½ qᵀ γ_ab q, precontracted (adjoint carries the ½).
    for a in 0..ndof {
        for b in 0..ndof {
            hessian[(a, b)] += kernel_d2_contracted[(a, b)];
        }
    }
    Ok(hessian)
}

/// STREAMED variant of [`offsite_reference_charge_frozen_density_hessian`]:
/// the moving-kernel `sign·Σ' q_i c_j γ_ab(j,i)` piece arrives PRECONTRACTED
/// (the adjoint `W[(j,i)] = sign·q_i·c_j` masked off-atom carries BOTH the
/// mask and the sign), so the O(N⁴) `d2gamma` tensor is never built. The
/// potential and cross channels are identical to the materialized path.
#[allow(clippy::too_many_arguments)]
pub fn offsite_reference_charge_frozen_density_hessian_streamed(
    q_shell: &[f64],
    dq_dr: &[Vec<f64>],
    d2q_shell: &[Matrix],
    constant_shell: &[f64],
    shell_atom: &[usize],
    sign: f64,
    gamma: &Matrix,
    dgamma: &[Matrix],
    kernel_d2_contracted: &Matrix,
) -> Result<Matrix> {
    offsite_reference_charge_frozen_density_hessian_streamed_with_curvature(
        q_shell,
        dq_dr,
        SiteCurvature::Dense(d2q_shell),
        constant_shell,
        shell_atom,
        sign,
        gamma,
        dgamma,
        kernel_d2_contracted,
    )
}

/// [`offsite_reference_charge_frozen_density_hessian_streamed`] with the
/// `v·q_ab` piece routed through `charge`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn offsite_reference_charge_frozen_density_hessian_streamed_with_curvature(
    q_shell: &[f64],
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
    constant_shell: &[f64],
    shell_atom: &[usize],
    sign: f64,
    gamma: &Matrix,
    dgamma: &[Matrix],
    kernel_d2_contracted: &Matrix,
) -> Result<Matrix> {
    let nshell = q_shell.len();
    let ndof = dq_dr.len();
    if constant_shell.len() != nshell
        || shell_atom.len() != nshell
        || charge.sites() != nshell
        || gamma.nrows() != nshell
        || gamma.ncols() != nshell
        || dgamma.len() != ndof
        || kernel_d2_contracted.nrows() != ndof
        || kernel_d2_contracted.ncols() != ndof
    {
        return Err(GxtbError::DimensionMismatch {
            context: "offsite reference-coupled charge Hessian (streamed)".to_string(),
            expected: format!("{nshell} shells and {ndof} Cartesian components"),
            actual: format!(
                "{} reference values, {} shell atoms, {} d2q, {}x{} gamma, {} dgamma, \
                 {}x{} precontracted",
                constant_shell.len(),
                shell_atom.len(),
                charge.sites(),
                gamma.nrows(),
                gamma.ncols(),
                dgamma.len(),
                kernel_d2_contracted.nrows(),
                kernel_d2_contracted.ncols()
            ),
        });
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    // v_i = sign · Σ'_j c_j γ_(j,i)  (the production shell potential).
    let mut potential = vec![0.0; nshell];
    for i in 0..nshell {
        for j in 0..nshell {
            if shell_atom[i] == shell_atom[j] {
                continue;
            }
            potential[i] += sign * constant_shell[j] * gamma[(j, i)];
        }
    }
    // (1) v · q_ab.
    for (s, &vs) in potential.iter().enumerate() {
        charge.add(&mut hessian, s, vs)?;
    }
    // Per-DOF kernel-derivative contraction u_a[i] = sign · Σ'_j c_j dγ_a(j,i).
    let mut u = vec![vec![0.0; nshell]; ndof];
    for (a, dg) in dgamma.iter().enumerate() {
        for i in 0..nshell {
            let mut acc = 0.0;
            for j in 0..nshell {
                if shell_atom[i] == shell_atom[j] {
                    continue;
                }
                acc += constant_shell[j] * dg[(j, i)];
            }
            u[a][i] = sign * acc;
        }
    }
    for a in 0..ndof {
        for b in 0..ndof {
            // (2) dq_a·u_b + dq_b·u_a (charge–kernel crosses).
            let mut value = 0.0;
            for i in 0..nshell {
                value += dq_dr[a][i] * u[b][i] + dq_dr[b][i] * u[a][i];
            }
            // (3) the precontracted moving-kernel piece (mask + sign inside).
            hessian[(a, b)] += value + kernel_d2_contracted[(a, b)];
        }
    }
    Ok(hessian)
}

/// Frozen-density Hessian (`3N×3N`) of an ONSITE single-charge nonlinear energy
/// `E = Σ_site f(q_site)` whose per-site coefficient is geometry-INDEPENDENT (the
/// g-xTB onsite Hubbard-derivative terms — third- and fourth-order — use
/// per-element constants). Given the per-site potential `v_site = ∂E/∂q_site` and
/// curvature `h_site = ∂²E/∂q_site²`, plus the charge geometry derivatives
/// (`dq_dr[site]` = `∂q_site/∂R`, `d2q[site]` = `∂²q_site/∂R²`), the Cartesian
/// Hessian is the one-descriptor chain rule accumulated per site:
/// `H_ab = Σ_site [v_site · q_{site,ab} + h_site · q_{site,a} q_{site,b}]`.
///
/// If a term's coefficient is instead CN-dependent, the caller must add the
/// coefficient chain rule (`∂E/∂γ · γ_ab + …`) separately — this helper carries
/// only the charge channel. `dq_dr`/`d2q` are indexed by site; each inner vector /
/// matrix is `3N` / `3N×3N`.
pub fn onsite_scalar_charge_frozen_density_hessian(
    potential: &[f64],
    curvature: &[f64],
    dq_dr: &[Vec<f64>],
    d2q: &[Matrix],
) -> Result<Matrix> {
    onsite_scalar_charge_frozen_density_hessian_with_curvature(
        potential,
        curvature,
        dq_dr,
        SiteCurvature::Dense(d2q),
    )
}

/// [`onsite_scalar_charge_frozen_density_hessian`] with the `v·q_ab` piece
/// routed through `charge` (a deferred site keeps only `h·q_a q_b` here).
pub(crate) fn onsite_scalar_charge_frozen_density_hessian_with_curvature(
    potential: &[f64],
    curvature: &[f64],
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
) -> Result<Matrix> {
    let nsite = potential.len();
    if curvature.len() != nsite || dq_dr.len() != nsite || charge.sites() != nsite {
        return Err(GxtbError::DimensionMismatch {
            context: "onsite scalar-charge Hessian site arrays".to_string(),
            expected: format!("{nsite} site entries"),
            actual: format!(
                "{} curvatures, {} dq, {} d2q",
                curvature.len(),
                dq_dr.len(),
                charge.sites()
            ),
        });
    }
    let ndof = if nsite == 0 { 0 } else { dq_dr[0].len() };
    let mut hessian = Matrix::zeros(ndof, ndof);
    for site in 0..nsite {
        let v = potential[site];
        let h = curvature[site];
        let dq = &dq_dr[site];
        match &mut charge {
            SiteCurvature::Dense(second) => {
                let d2 = &second[site];
                if dq.len() != ndof || d2.nrows() != ndof || d2.ncols() != ndof {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!("onsite scalar-charge site {site} derivatives"),
                        expected: format!("{ndof} coordinates"),
                        actual: format!("{} dq / {}x{} d2q", dq.len(), d2.nrows(), d2.ncols()),
                    });
                }
                for a in 0..ndof {
                    for b in 0..ndof {
                        hessian[(a, b)] += v * d2[(a, b)] + h * dq[a] * dq[b];
                    }
                }
            }
            SiteCurvature::Deferred(coefficients) => {
                if dq.len() != ndof {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!("onsite scalar-charge site {site} derivatives"),
                        expected: format!("{ndof} coordinates"),
                        actual: format!("{} dq", dq.len()),
                    });
                }
                coefficients[site] += v;
                for a in 0..ndof {
                    for b in 0..ndof {
                        hessian[(a, b)] += h * dq[a] * dq[b];
                    }
                }
            }
        }
    }
    Ok(hessian)
}

/// Frozen-density Cartesian Hessian of the g-xTB **fourth-order charge** energy
/// `E = Σ_A e_fourth(q_A, γ4_A)` (per-atom, `crate::formula::fourth_order_charge_energy_potential`),
/// with the fourth-order Hubbard parameter `γ4` a per-element constant. Uses the
/// production potential (`v_fourth = ∂E/∂q`) and diagonal curvature
/// (`h_fourth = ∂²E/∂q²`) with the atomic charge geometry derivatives via
/// [`onsite_scalar_charge_frozen_density_hessian`].
pub fn fourth_order_charge_frozen_density_hessian(
    q_atom: &[f64],
    gamma4_atom: &[f64],
    dq_dr: &[Vec<f64>],
    d2q_atom: &[Matrix],
) -> Result<Matrix> {
    fourth_order_charge_frozen_density_hessian_with_curvature(
        q_atom,
        gamma4_atom,
        dq_dr,
        SiteCurvature::Dense(d2q_atom),
    )
}

/// [`fourth_order_charge_frozen_density_hessian`] with the `v·q_ab` piece
/// routed through `charge`.
pub(crate) fn fourth_order_charge_frozen_density_hessian_with_curvature(
    q_atom: &[f64],
    gamma4_atom: &[f64],
    dq_dr: &[Vec<f64>],
    charge: SiteCurvature<'_>,
) -> Result<Matrix> {
    let result = fourth_order_charge_energy_potential(q_atom, gamma4_atom)?;
    onsite_scalar_charge_frozen_density_hessian_with_curvature(
        &result.atom_potential,
        &result.atom_hessian_diag,
        dq_dr,
        charge,
    )
}

/// Frozen-density Cartesian Hessian of the g-xTB **third-order onsite** charge
/// energy `E = Σ_s (γ_s/3) q_s³` (per-shell,
/// `crate::formula::third_order_onsite_shell_energy_potential`), with `γ_s` the
/// per-shell onsite third-order coefficient treated as geometry-independent. The
/// potential is `v_s = γ_s q_s²` (the production shell potential) and the curvature
/// `h_s = ∂²E/∂q_s² = 2 γ_s q_s`; both are wired to the shell charge geometry
/// derivatives via [`onsite_scalar_charge_frozen_density_hessian`].
pub fn third_order_onsite_charge_frozen_density_hessian(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma_deriv: &[f64],
    dq_dr: &[Vec<f64>],
    d2q_shell: &[Matrix],
) -> Result<Matrix> {
    third_order_onsite_charge_frozen_density_hessian_with_curvature(
        q_shell,
        q_atom,
        shell_atom,
        gamma_deriv,
        dq_dr,
        SiteCurvature::Dense(d2q_shell),
    )
}

/// [`third_order_onsite_charge_frozen_density_hessian`] with the `v·q_ab`
/// piece routed through `charge`.
pub(crate) fn third_order_onsite_charge_frozen_density_hessian_with_curvature(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma_deriv: &[f64],
    dq_dr: &[Vec<f64>],
    charge: SiteCurvature<'_>,
) -> Result<Matrix> {
    let result =
        third_order_onsite_shell_energy_potential(q_shell, q_atom, shell_atom, gamma_deriv)?;
    let curvature: Vec<f64> = (0..q_shell.len())
        .map(|s| 2.0 * gamma_deriv[s] * q_shell[s])
        .collect();
    onsite_scalar_charge_frozen_density_hessian_with_curvature(
        &result.shell_potential,
        &curvature,
        dq_dr,
        charge,
    )
}

/// Frozen-density Cartesian Hessian of the g-xTB **first-order onsite** charge
/// energy `E = Σ_s μ_s · S(q_A(s)) · q_s` (per-shell,
/// `crate::formula::first_order_onsite_energy_potential`), where `μ_s` is the shell
/// chemical potential (CN/geometry-dependent), `q_s` the shell charge, `q_A` the
/// owning atom's charge, and `S` the onsite switch [`first_order_switch`]. Unlike
/// the higher orders this term is a THREE-descriptor per-shell function
/// `f(q_s, q_A, μ_s)` — nonlinear in the atom charge through `S` — so its full
/// second derivative carries the `q_s–q_A`, `q_s–μ`, and `q_A–μ` mixed blocks. The
/// per-shell descriptor gradient / Hessian
/// (`g = (μS, μ q_s S', S q_s)`,
/// `h = [[0, μS', S], [μS', μ q_s S'', q_s S'], [S, q_s S', 0]]`,
/// `S' =` [`dswitch_first_order_dq`], `S'' =` [`d2switch_first_order_dq`]) is wired
/// to geometry via the validated [`add_scalar_chain_rule_hessian`] using each
/// descriptor's first/second geometry derivatives. All caller-supplied per-site
/// derivative slices are indexed by shell (`_shell`) or atom (`_atom`); inner
/// vectors / matrices are `3N` / `3N×3N`.
#[allow(clippy::too_many_arguments)]
pub fn first_order_onsite_frozen_density_hessian(
    q_shell: &[f64],
    atom_charge: &[f64],
    shell_atom: &[usize],
    mu_shell: &[f64],
    kdis: f64,
    kx: f64,
    ks: f64,
    dq_shell_dr: &[Vec<f64>],
    d2q_shell: &[Matrix],
    dq_atom_dr: &[Vec<f64>],
    d2q_atom: &[Matrix],
    dmu_dr: &[Vec<f64>],
    d2mu: &[Matrix],
) -> Result<Matrix> {
    first_order_onsite_frozen_density_hessian_with_curvature(
        q_shell,
        atom_charge,
        shell_atom,
        mu_shell,
        kdis,
        kx,
        ks,
        dq_shell_dr,
        SiteCurvature::Dense(d2q_shell),
        dq_atom_dr,
        SiteCurvature::Dense(d2q_atom),
        dmu_dr,
        d2mu,
    )
}

/// [`first_order_onsite_frozen_density_hessian`] with the two charge legs'
/// `g·d²q` routed through `shell_charge` (`q_s`) and `atom_charge_curvature`
/// (`q_A`); the `μ_s` leg and the `h·dv⊗dv` part are added in place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_order_onsite_frozen_density_hessian_with_curvature(
    q_shell: &[f64],
    atom_charge: &[f64],
    shell_atom: &[usize],
    mu_shell: &[f64],
    kdis: f64,
    kx: f64,
    ks: f64,
    dq_shell_dr: &[Vec<f64>],
    mut shell_charge: SiteCurvature<'_>,
    dq_atom_dr: &[Vec<f64>],
    mut atom_charge_curvature: SiteCurvature<'_>,
    dmu_dr: &[Vec<f64>],
    d2mu: &[Matrix],
) -> Result<Matrix> {
    let nshell = q_shell.len();
    let ndof = if nshell == 0 { 0 } else { dq_shell_dr[0].len() };
    let mut hessian = Matrix::zeros(ndof, ndof);
    for s in 0..nshell {
        let atom = shell_atom[s];
        if atom >= atom_charge.len() {
            return Err(GxtbError::InvalidInput(format!(
                "first-order onsite shell {s} references atom {atom}, but only {} atoms provided",
                atom_charge.len()
            )));
        }
        let q = q_shell[s];
        let qa = atom_charge[atom];
        let mu = mu_shell[s];
        let sw = first_order_switch(qa, kdis, kx, ks);
        let dsw = dswitch_first_order_dq(qa, kdis, kx, ks);
        let d2sw = d2switch_first_order_dq(qa, kdis, kx, ks);
        // Descriptor order v = (q_s, q_A, μ_s).
        let g = [mu * sw, mu * q * dsw, sw * q];
        #[rustfmt::skip]
        let h = Matrix::from_vec(3, 3, vec![
            0.0,        mu * dsw,       sw,
            mu * dsw,   mu * q * d2sw,  q * dsw,
            sw,         q * dsw,        0.0,
        ])?;
        // Σ_k g_k·d²v_k in descriptor order, then Σ_kl h_kl·dv_k⊗dv_l.
        shell_charge.add(&mut hessian, s, g[0])?;
        atom_charge_curvature.add(&mut hessian, atom, g[1])?;
        add_chain_rule_second(&mut hessian, g[2], &d2mu[s], 2)?;
        let first: [&[f64]; 3] = [&dq_shell_dr[s], &dq_atom_dr[atom], &dmu_dr[s]];
        add_chain_rule_first_parts(&mut hessian, &h, &first)?;
    }
    Ok(hessian)
}

/// Per-triple input for the D4 ATM (three-body) frozen-density Hessian: the three
/// atom indices, the triple dispersion coefficient `c9`, and the element-constant
/// edge critical radii `c_ij, c_jk, c_ik` (from `d4_atm_edge_radius`). The `c9`
/// descriptor's geometry derivatives are passed separately (see
/// [`d4_atm_frozen_density_hessian`]).
#[derive(Clone, Copy, Debug)]
pub struct AtmTripleHessianInput {
    pub atom_i: usize,
    pub atom_j: usize,
    pub atom_k: usize,
    pub c9: f64,
    pub c_ij: f64,
    pub c_jk: f64,
    pub c_ik: f64,
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **D4 ATM** (Axilrod-
/// Teller-Muto three-body dispersion) energy. Each screened-ATM triple energy is
/// LINEAR in its coefficient, `E = c9 · h(R)` with `h` the pure geometry factor, so
/// the full second derivative is
/// `d²E = c9·h_ab + c9_a·h_b + c9_b·h_a + c9_ab·h`
/// (no `c9_a·c9_b` term). The moment-frozen geometry pieces come from
/// [`xtb_screened_atm_triple_geometry_hessian`]: `c9·h_ab` is its `hessian` (the
/// 9×9 block over the triple's atoms, held at fixed descriptor parameters but with
/// `f_damp(r)` recomputed), `h = c9_adjoint`, and `h_a = c9_adjoint_gradient` (the
/// 9-vector geometry gradient of the factor). The `c9` descriptor derivatives
/// `c9_a = ∂c9/∂R` (`dc9_dr`) and `c9_ab = ∂²c9/∂R²` (`d2c9_dr`) — which flow from
/// the periodic open-shell response(CN, q)` model composed with the coordination/charge geometry response —
/// are supplied per triple, keeping this assembler independent of the D4 model
/// plumbing. `step` is the geometry-Hessian central-difference step.
pub fn d4_atm_frozen_density_hessian(
    positions: &[[f64; 3]],
    triples: &[AtmTripleHessianInput],
    params: D4SRevParameters,
    step: f64,
    dc9_dr: &[Vec<f64>],
    d2c9_dr: &[Matrix],
) -> Result<Matrix> {
    let nat = positions.len();
    let ndof = 3 * nat;
    if dc9_dr.len() != triples.len() || d2c9_dr.len() != triples.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 ATM frozen-density c9 derivative count".to_string(),
            expected: format!("{} triples", triples.len()),
            actual: format!("{} dc9 / {} d2c9", dc9_dr.len(), d2c9_dr.len()),
        });
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    for (t, triple) in triples.iter().enumerate() {
        let atoms = [triple.atom_i, triple.atom_j, triple.atom_k];
        let geom = xtb_screened_atm_triple_geometry_hessian(
            positions[atoms[0]],
            positions[atoms[1]],
            positions[atoms[2]],
            triple.c9,
            triple.c_ij,
            triple.c_jk,
            triple.c_ik,
            params,
            step,
        );
        // Map the 9×9 fixed-descriptor geometry Hessian (c9·h_ab) and the 9-vector
        // factor gradient (h_a) onto the global 3N coordinate slots of the triple.
        let global = |local: usize| 3 * atoms[local / 3] + (local % 3);
        let mut h_grad_full = vec![0.0f64; ndof];
        for la in 0..9 {
            h_grad_full[global(la)] += geom.c9_adjoint_gradient[la];
            for lb in 0..9 {
                hessian[(global(la), global(lb))] += geom.hessian[la][lb];
            }
        }
        // the periodic open-shell response chain: c9_a·h_b + c9_b·h_a + c9_ab·h  (c9_a dense; h_grad local).
        let dc9 = &dc9_dr[t];
        let d2c9 = &d2c9_dr[t];
        if dc9.len() != ndof || d2c9.nrows() != ndof || d2c9.ncols() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("D4 ATM triple {t} c9 derivatives"),
                expected: format!("{ndof} coordinates"),
                actual: format!("{} dc9 / {}x{} d2c9", dc9.len(), d2c9.nrows(), d2c9.ncols()),
            });
        }
        let h = geom.c9_adjoint;
        for a in 0..ndof {
            for b in 0..ndof {
                hessian[(a, b)] +=
                    dc9[a] * h_grad_full[b] + dc9[b] * h_grad_full[a] + h * d2c9[(a, b)];
            }
        }
    }
    Ok(hessian)
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the **external electric field**
/// CHARGE interaction `E = −Σ_A q_A(R) · (field · R_A)` at a fixed density. The
/// per-atom potential `v_A = −(field · R_A)` is geometry-dependent through the
/// EXPLICIT nuclear position `R_A`, so besides the usual `v·q_ab` term the Hessian
/// carries a cross term between the Mulliken charge response `∂q_A/∂R` and that
/// explicit position dependence:
/// `H_ab = Σ_A v_A · q_{A,ab} − ∂q_{atom(b)}/∂R_a · field_{axis(b)}
///                            − ∂q_{atom(a)}/∂R_b · field_{axis(a)}`
/// (`E` is linear in `q`, so there is no `q_a q_b` kernel term). `dq_dr[A]` /
/// `d2q_dr[A]` are the atomic Mulliken charge geometry derivatives (`3N` / `3N×3N`).
///
/// This is the charge–field channel; the full external-field term additionally has
/// the dipole–field contribution `−Σ_A field·μ_A`, whose Hessian is the moment
/// second-derivative contraction `−Σ_A field·μ_{A,ab}` (the AES `v·μ_ab` pattern,
/// assembled with the atomic-dipole geometry derivatives).
pub fn external_field_charge_frozen_density_hessian(
    field: [f64; 3],
    positions: &[[f64; 3]],
    dq_dr: &[Vec<f64>],
    d2q_dr: &[Matrix],
) -> Result<Matrix> {
    external_field_charge_frozen_density_hessian_with_curvature(
        field,
        positions,
        dq_dr,
        SiteCurvature::Dense(d2q_dr),
    )
}

/// [`external_field_charge_frozen_density_hessian`] with the `v·q_ab` piece
/// routed through `charge`.
pub(crate) fn external_field_charge_frozen_density_hessian_with_curvature(
    field: [f64; 3],
    positions: &[[f64; 3]],
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
) -> Result<Matrix> {
    let nat = positions.len();
    let ndof = 3 * nat;
    if dq_dr.len() != nat || charge.sites() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "external-field charge Hessian atom arrays".to_string(),
            expected: format!("{nat} atom entries"),
            actual: format!("{} dq / {} d2q", dq_dr.len(), charge.sites()),
        });
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    // v·q_ab with v_A = −(field·R_A).
    for atom in 0..nat {
        let v = -(field[0] * positions[atom][0]
            + field[1] * positions[atom][1]
            + field[2] * positions[atom][2]);
        charge.add(&mut hessian, atom, v)?;
    }
    // Cross between the charge response and the explicit R_A dependence of v_A.
    for a in 0..ndof {
        let (atom_a, axis_a) = (a / 3, a % 3);
        for b in 0..ndof {
            let (atom_b, axis_b) = (b / 3, b % 3);
            hessian[(a, b)] += -dq_dr[atom_b][a] * field[axis_b] - dq_dr[atom_a][b] * field[axis_a];
        }
    }
    Ok(hessian)
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the **external electric field**
/// DIPOLE interaction `E = −Σ_A field · μ_A(R)` at a fixed density. The atomic
/// dipole `μ_A` moves with geometry (via the density × moment integrals) while the
/// applied field is a fixed constant, so the energy is LINEAR in each dipole and the
/// Hessian is purely the moment second-derivative contraction with the constant
/// dipole potential `v = −field`:
/// `H_ab = −Σ_A Σ_{c∈{x,y,z}} field_c · μ_{A,c,ab}`.
/// `dipole_second[A][c]` is `∂²μ_{A,c}/∂R²` (`3N×3N`; from the AES atomic-moment
/// second derivatives). Together with
/// [`external_field_charge_frozen_density_hessian`] this is the complete
/// external-field term (`E = −Σ_A q_A(field·R_A) − Σ_A field·μ_A`).
pub fn external_field_dipole_frozen_density_hessian(
    field: [f64; 3],
    dipole_second: &[Vec<Matrix>],
) -> Result<Matrix> {
    let nat = dipole_second.len();
    let ndof = if nat == 0 {
        0
    } else {
        dipole_second[0][0].nrows()
    };
    let mut hessian = Matrix::zeros(ndof, ndof);
    for (atom, comps) in dipole_second.iter().enumerate() {
        if comps.len() != 3 {
            return Err(GxtbError::DimensionMismatch {
                context: format!("external-field dipole atom {atom} components"),
                expected: "3 dipole components".to_string(),
                actual: format!("{} components", comps.len()),
            });
        }
        for (c, d2) in comps.iter().enumerate() {
            if d2.nrows() != ndof || d2.ncols() != ndof {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("external-field dipole atom {atom} component {c}"),
                    expected: format!("{ndof}x{ndof}"),
                    actual: format!("{}x{}", d2.nrows(), d2.ncols()),
                });
            }
            let v = -field[c];
            if v == 0.0 {
                continue;
            }
            for a in 0..ndof {
                for b in 0..ndof {
                    hessian[(a, b)] += v * d2[(a, b)];
                }
            }
        }
    }
    Ok(hessian)
}

/// Number of AES multipole components per atom in the packed descriptor vector
/// `[q, μx, μy, μz, Θxx, Θxy, Θyy, Θxz, Θyz, Θzz]` (the quadrupole's symmetric
/// upper triangle). This packing makes the quadrupole symmetry AUTOMATIC — a single
/// component perturbation re-expands to both off-diagonal entries via
/// [`aes_unpack_moments`], so the finite difference is uniform over all components.
const AES_NCOMP: usize = 10;

pub(crate) fn aes_unpack_moments(c: &[f64]) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    (
        c[0],
        [c[1], c[2], c[3]],
        [[c[4], c[5], c[7]], [c[5], c[6], c[8]], [c[7], c[8], c[9]]],
    )
}

fn aes_pack_moments(q: f64, mu: [f64; 3], theta: [[f64; 3]; 3]) -> [f64; AES_NCOMP] {
    [
        q,
        mu[0],
        mu[1],
        mu[2],
        theta[0][0],
        theta[0][1],
        theta[1][1],
        theta[0][2],
        theta[1][2],
        theta[2][2],
    ]
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **AES** (anisotropic
/// electrostatics) atomic-multipole energy `E = Σ_{i<j} E_pair(rvec_ij, y_i, y_j)`,
/// where `y = (q, μ, Θ)` are the atomic multipoles. Each pair energy is treated as a
/// function of the **23 variables** `(rvec[3], y_i[10], y_j[10])`; because `rvec` is
/// LINEAR in the nuclear positions (`∂²rvec/∂R² = 0`) a single
/// [`add_scalar_chain_rule_hessian`] call per pair captures ALL of the AES energy
/// Hessian's four pieces uniformly:
/// - the moments-frozen **geometry** block (`rvec–rvec` × the ±unit position channels),
/// - the **mixed** geometry–moment block (`rvec–y`),
/// - the **kernel** block (`y–y`, the damped multipole interaction tensor), and
/// - the **`v·y_ab`** term (`∂E/∂y · d²y`, moment second derivatives × potential).
///
/// The per-pair 23-variable gradient and Hessian are ANALYTIC (the historical
/// finite difference is retired: it differentiated a local pair-energy scalar
/// that lost its last caller when this route became exact, so that scalar is
/// gone too and `crate::formula::aes_pair_energy_rvec_derivatives` is the only
/// pair kernel left; the `step` parameter is kept for interface stability and
/// marked unused), with
/// every damping channel (q–μ, μ–μ, q–Θ, μ–Θ, Θ–Θ) and the `S_mu` dipole
/// scale included with no re-derivation. The caller supplies the
/// atomic-moment geometry derivatives: `moment_first[atom][k]` = `∂y_{atom,k}/∂R`
/// (length `3N`) and `moment_second[atom][k]` = `∂²y_{atom,k}/∂R²` (`3N×3N`), in the
/// `aes_pack_moments` component order.
pub fn aes_frozen_density_hessian(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    moment_first: &[Vec<Vec<f64>>],
    moment_second: &[Vec<Matrix>],
    step: f64,
) -> Result<Matrix> {
    let _ = step;
    let nat = positions.len();
    if moment_second.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES frozen-density Hessian moment_second".to_string(),
            expected: format!("{nat} atom entries"),
            actual: format!("{} entries", moment_second.len()),
        });
    }
    // O(N^3) geometry / mixed / kernel channels + the moment potential adjoint.
    let (mut hessian, adjoint) = aes_pair_channels_and_kernel(positions, multipoles, moment_first)?;
    // v·y_ab: the moment-2nd-derivative contraction with the (already summed)
    // per-atom potential adjoint. Materialized `moment_second` here; the
    // production path streams these per atom (see the analytic wrapper).
    for atom in 0..nat {
        for (k, second) in moment_second[atom].iter().enumerate() {
            let v = adjoint[atom][k];
            if v != 0.0 {
                hessian.add_scaled_assign(second, v)?;
            }
        }
    }
    Ok(hessian)
}

/// The O(N^3) AES frozen-density Hessian channels that need only the moment
/// FIRST derivatives (`moment_first`), plus the per-atom moment potential adjoint
/// `v_{I,k} = Σ_pairs ∂E_pair/∂y_{I,k}` used for the remaining `v·y_ab` term.
///
/// The AES pair energy is BILINEAR in `(y_i, y_j)` at fixed `rvec`, so per pair the
/// 23-variable (`rvec`, `y_i`, `y_j`) forward-mode Hessian factors cleanly:
///
/// * **geometry (`rvec-rvec`) + mixed (`rvec-y`)** — assembled per pair through the
///   generic chain rule with the sparse `rvec` first derivatives (O(N) per pair);
/// * **kernel (`y_i-y_j`)** — the dense moment⊗moment outer products are NOT formed
///   per pair (that is the O(N^4) trap). Instead each pair's `10×10` coupling block
///   `K_ij[ci][cj] = ∂²E/∂y_{i,ci}∂y_{j,cj}` is scattered into a symmetric global
///   descriptor kernel `G` (`(nat·10)²`), and the whole `y-y` Hessian is the single
///   triple product `Dᵀ G D` with `D[(atom·10+c)][a] = ∂y_{atom,c}/∂R_a`
///   (`moment_first`). This is exactly `Σ_{i<j} Σ_{ci,cj} K_ij[ci][cj]·(dy_i⊗dy_j +
///   dy_j⊗dy_i)` but in O(nat²·ndof + nat·ndof²) rather than O(nat²·ndof²).
///
/// Returns `(H_partial, adjoint)`; the caller adds the `v·y_ab` term with either a
/// materialized or a streamed `moment_second`.
pub(crate) fn aes_pair_channels_and_kernel(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    moment_first: &[Vec<Vec<f64>>],
) -> Result<(Matrix, Vec<[f64; AES_NCOMP]>)> {
    let nat = positions.len();
    let ndof = 3 * nat;
    for (name, len) in [
        ("charges", multipoles.charges.len()),
        ("moment_first", moment_first.len()),
    ] {
        if len != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("AES frozen-density Hessian {name}"),
                expected: format!("{nat} atom entries"),
                actual: format!("{len} entries"),
            });
        }
    }
    let s_mu = |a: usize| -> f64 {
        multipoles
            .dipole_kernel_scale
            .as_ref()
            .and_then(|v| v.get(a).copied())
            .unwrap_or(1.0)
    };

    let nvar = 3 + 2 * AES_NCOMP;
    let ndesc = nat * AES_NCOMP;
    let mut hessian = Matrix::zeros(ndof, ndof);
    let mut adjoint = vec![[0.0f64; AES_NCOMP]; nat];
    let mut kernel = Matrix::zeros(ndesc, ndesc);
    // Shared zeros so the reduced chain rule does ONLY rvec-rvec + rvec-y (the
    // zero gradient suppresses every v·y_ab loop; the zeroed moment-moment
    // `pair_hess` block suppresses the O(N^4) y-y kernel — handled by `Dᵀ G D`).
    let zero_gradient = vec![0.0f64; nvar];
    let zero_seconds: Vec<Matrix> = (0..nvar).map(|_| Matrix::zeros(ndof, ndof)).collect();

    for i in 0..nat {
        for j in (i + 1)..nat {
            let rvec = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
            if r <= 1.0e-14 {
                continue;
            }
            let r0 = multipoles
                .pair_radii
                .as_ref()
                .and_then(|radii| radii.get(i * nat + j).copied())
                .unwrap_or_else(|| multipoles.radii[i] + multipoles.radii[j]);
            let comp_i = aes_pack_moments(
                multipoles.charges[i],
                multipoles.dipoles[i],
                multipoles.quadrupoles[i],
            );
            let comp_j = aes_pack_moments(
                multipoles.charges[j],
                multipoles.dipoles[j],
                multipoles.quadrupoles[j],
            );
            let (si, sj) = (s_mu(i), s_mu(j));
            let trio = |ci: &[f64], cj: &[f64]| {
                let (qi, mui, ti) = aes_unpack_moments(ci);
                let (qj, muj, tj) = aes_unpack_moments(cj);
                crate::formula::aes_pair_energy_rvec_derivatives(
                    rvec,
                    qi,
                    mui,
                    ti,
                    qj,
                    muj,
                    tj,
                    &multipoles.damping,
                    r0,
                    si,
                    sj,
                )
            };
            let base = trio(&comp_i, &comp_j);
            let mut grad = vec![0.0f64; nvar];
            let mut pair_hess = Matrix::zeros(nvar, nvar);
            grad[0..3].copy_from_slice(&base.d_rvec);
            for a in 0..3 {
                for b in 0..3 {
                    pair_hess[(a, b)] = base.d2_rvec[a][b];
                }
            }
            let mut unit_i = [0.0f64; AES_NCOMP];
            let mut unit_j = [0.0f64; AES_NCOMP];
            for c in 0..AES_NCOMP {
                unit_i[c] = 1.0;
                let ui = trio(&unit_i, &comp_j);
                grad[3 + c] = ui.energy;
                for a in 0..3 {
                    pair_hess[(a, 3 + c)] = ui.d_rvec[a];
                    pair_hess[(3 + c, a)] = ui.d_rvec[a];
                }
                unit_j[c] = 1.0;
                let uj = trio(&comp_i, &unit_j);
                grad[3 + AES_NCOMP + c] = uj.energy;
                for a in 0..3 {
                    pair_hess[(a, 3 + AES_NCOMP + c)] = uj.d_rvec[a];
                    pair_hess[(3 + AES_NCOMP + c, a)] = uj.d_rvec[a];
                }
                unit_i[c] = 0.0;
                unit_j[c] = 0.0;
            }
            // Moment potential adjoint (bilinear gradient) + the descriptor kernel
            // block; extracted BEFORE the pair_hess moment-moment block is zeroed.
            for c in 0..AES_NCOMP {
                adjoint[i][c] += grad[3 + c];
                adjoint[j][c] += grad[3 + AES_NCOMP + c];
            }
            for ci in 0..AES_NCOMP {
                unit_i[ci] = 1.0;
                for cj in 0..AES_NCOMP {
                    unit_j[cj] = 1.0;
                    let value = trio(&unit_i, &unit_j).energy;
                    if value != 0.0 {
                        kernel[(i * AES_NCOMP + ci, j * AES_NCOMP + cj)] += value;
                        kernel[(j * AES_NCOMP + cj, i * AES_NCOMP + ci)] += value;
                    }
                    unit_j[cj] = 0.0;
                }
                unit_i[ci] = 0.0;
            }

            // Reduced chain rule: rvec-rvec + rvec-y ONLY. Zeroing the
            // moment-moment `pair_hess` block drops the y-y kernel (via Dᵀ G D
            // below) and the zero gradient drops all v·y_ab loops.
            for ci in 0..AES_NCOMP {
                for cj in 0..AES_NCOMP {
                    pair_hess[(3 + ci, 3 + AES_NCOMP + cj)] = 0.0;
                    pair_hess[(3 + AES_NCOMP + cj, 3 + ci)] = 0.0;
                }
            }
            let mut variable_first: Vec<Vec<f64>> = Vec::with_capacity(nvar);
            for c in 0..3 {
                let mut first = vec![0.0f64; ndof];
                first[3 * i + c] = 1.0;
                first[3 * j + c] = -1.0;
                variable_first.push(first);
            }
            for atom in [i, j] {
                for k in 0..AES_NCOMP {
                    variable_first.push(moment_first[atom][k].clone());
                }
            }
            add_scalar_chain_rule_hessian(
                &mut hessian,
                &zero_gradient,
                &pair_hess,
                &variable_first,
                &zero_seconds,
            )?;
        }
    }

    // y-y kernel as one triple product `Dᵀ G D` (D = moment_first descriptor
    // derivatives). Replaces the per-pair dense moment⊗moment outer products.
    let mut descriptor = Matrix::zeros(ndesc, ndof);
    for atom in 0..nat {
        for c in 0..AES_NCOMP {
            let row = atom * AES_NCOMP + c;
            for (a, value) in moment_first[atom][c].iter().enumerate() {
                descriptor[(row, a)] = *value;
            }
        }
    }
    let kernel_descriptor = kernel.mul(&descriptor)?;
    let yy = descriptor.transpose().mul(&kernel_descriptor)?;
    hessian.add_assign(&yy)?;

    Ok((hessian, adjoint))
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the open-shell **spin-polarization**
/// energy `E = ½ mᵀ W_spin m`, where `m` is the shell magnetization
/// (`= Σ (Pα−Pβ)_{μ∈shell,ν} S_μν`) and `W_spin` is the CONSTANT (geometry-independent)
/// spin-coupling kernel. Because `W_spin` does not move with geometry, the Hessian is
/// just the two `E = ½ yᵀ K y` pieces with a fixed kernel:
/// `H_ab = Σ_l v_l · m_{l,ab} + m_aᵀ W_spin m_b`, `v = W_spin m` (the spin potential).
/// There is NO moving-kernel geometry term. `dm_dr[a]` is the length-`nshell` vector
/// `∂m/∂R_a`; `d2m[l]` is `∂²m_l/∂R²`. (This is the frozen-density part; the spin
/// channel also couples into the unrestricted CPSCF density relaxation — Tier 2.)
pub fn spin_polarization_frozen_density_hessian(
    magnetization: &[f64],
    spin_coupling: &Matrix,
    dm_dr: &[Vec<f64>],
    d2m: &[Matrix],
) -> Result<Matrix> {
    let nshell = magnetization.len();
    if spin_coupling.nrows() != nshell || spin_coupling.ncols() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "spin-polarization coupling kernel".to_string(),
            expected: format!("{nshell}x{nshell}"),
            actual: format!("{}x{}", spin_coupling.nrows(), spin_coupling.ncols()),
        });
    }
    if d2m.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "spin-polarization magnetization second derivatives".to_string(),
            expected: format!("{nshell} shell second-derivative matrices"),
            actual: format!("{} matrices", d2m.len()),
        });
    }
    let ndof = dm_dr.len();
    let mut hessian = Matrix::zeros(ndof, ndof);
    // v·m_ab with v = W_spin m (the spin potential).
    let potential = spin_coupling.mul_vec(magnetization)?;
    for (l, d2) in d2m.iter().enumerate() {
        if d2.nrows() != ndof || d2.ncols() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("spin-polarization shell {l} second derivative"),
                expected: format!("{ndof}x{ndof}"),
                actual: format!("{}x{}", d2.nrows(), d2.ncols()),
            });
        }
        let vl = potential[l];
        if vl == 0.0 {
            continue;
        }
        for a in 0..ndof {
            for b in 0..ndof {
                hessian[(a, b)] += vl * d2[(a, b)];
            }
        }
    }
    // m_aᵀ W_spin m_b (constant kernel).
    add_descriptor_kernel_hessian(&mut hessian, dm_dr, spin_coupling)?;
    Ok(hessian)
}

/// `Σ_p w_p Σ_μν a_{pμ} P_μν b_{pν}` — the per-projector, density-weighted trace
/// `Tr(a P bᵀ)` scaled by the projector weights `w`. Backbone of the ACP bilinear
/// Hessian contraction below.
fn acp_weighted_trace(a: &Matrix, density: &Matrix, b: &Matrix, weights: &[f64]) -> f64 {
    let mut sum = 0.0;
    for proj in 0..a.nrows() {
        let w = weights[proj];
        if w == 0.0 {
            continue;
        }
        for mu in 0..a.ncols() {
            let amu = a[(proj, mu)];
            if amu == 0.0 {
                continue;
            }
            let mut inner = 0.0;
            for nu in 0..b.ncols() {
                inner += density[(mu, nu)] * b[(proj, nu)];
            }
            sum += w * amu * inner;
        }
    }
    sum
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **ACP** (atom-centred
/// correction potential) core energy `E = Tr(P · H)`, `H = S_pvᵀ diag(w) S_pv`, i.e.
/// `E = Σ_p w_p s_pᵀ P s_p` with `S_pv` (`nproj × nao`) the projector–basis overlap,
/// `s_p` its row `p`, and `w_p` the (geometry-frozen) projector weights. Since `E` is
/// BILINEAR in `S_pv`, the second derivative is the projector-summed bilinear chain
/// rule (`v·S_ab` + `S_a·S_b` cross):
/// `H_ab = Σ_p w_p [ s_{p,ab}ᵀ P s_p + s_pᵀ P s_{p,ab}
///                  + s_{p,a}ᵀ P s_{p,b} + s_{p,b}ᵀ P s_{p,a} ]`
/// (the `2 s_aᵀ P s_b` collapse holds only for `a=b`). The caller supplies the
/// projector-overlap geometry derivatives `ds_dr[a]` (`= ∂S_pv/∂R_a`) and
/// `d2s[a][b]` (`= ∂²S_pv/∂R_a∂R_b`), each an `nproj × nao` matrix — these carry the
/// q-vSZP basis coefficient response as well as the projector/AO position channels.
///
/// `w` is treated as geometry-independent (`K=∂F/∂P=0`; ACP is a density-independent
/// one-electron operator). If the ACP coefficient is CN-dependent, that chain rule
/// is a separate additive contribution.
pub fn acp_frozen_density_hessian(
    projector_overlap: &Matrix,
    projector_weights: &[f64],
    density: &Matrix,
    ds_dr: &[Matrix],
    d2s: &[Vec<Matrix>],
) -> Result<Matrix> {
    let nproj = projector_overlap.nrows();
    if projector_weights.len() != nproj {
        return Err(GxtbError::DimensionMismatch {
            context: "ACP projector weights".to_string(),
            expected: format!("{nproj} projector weights"),
            actual: format!("{} weights", projector_weights.len()),
        });
    }
    let ndof = ds_dr.len();
    if d2s.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "ACP projector-overlap second derivatives".to_string(),
            expected: format!("{ndof} coordinate rows"),
            actual: format!("{} rows", d2s.len()),
        });
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    for a in 0..ndof {
        for b in 0..ndof {
            // v·S_ab (S enters twice) + S_a·S_b first-derivative cross.
            let mut value =
                acp_weighted_trace(&d2s[a][b], density, projector_overlap, projector_weights);
            value += acp_weighted_trace(projector_overlap, density, &d2s[a][b], projector_weights);
            value += acp_weighted_trace(&ds_dr[a], density, &ds_dr[b], projector_weights);
            value += acp_weighted_trace(&ds_dr[b], density, &ds_dr[a], projector_weights);
            hessian[(a, b)] += value;
        }
    }
    Ok(hessian)
}

/// `Σ_μν P_μν x_μν y_μν` — the density-weighted Hadamard (element-wise) contraction
/// of two AO matrices. Backbone of the H0 `f ⊙ S̃` product-rule Hessian below.
fn hadamard_density_contract(density: &Matrix, x: &Matrix, y: &Matrix) -> f64 {
    let mut sum = 0.0;
    for mu in 0..density.nrows() {
        for nu in 0..density.ncols() {
            sum += density[(mu, nu)] * x[(mu, nu)] * y[(mu, nu)];
        }
    }
    sum
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **H0 (EHT core
/// Hamiltonian)** energy `E = Tr(P · H0)`, `H0_μν = f_μν · S̃_μν` — the element-wise
/// (Hadamard) product of the EHT prefactor `f` (Wolfsberg × shell levels × shell
/// polynomial, depending on `(r, CN)` only — NOT on the SCF charge) and the scaled
/// (diatomic-frame) overlap `S̃`. Since `E` is linear in `H0` (fixed `P`), the
/// Hessian is the per-element product rule contracted with the density:
/// `H_ab = Σ_μν P_μν [ f_{μν,ab} S̃_μν + f_{μν,a} S̃_{μν,b}
///                   + f_{μν,b} S̃_{μν,a} + f_μν S̃_{μν,ab} ]`.
/// The easily-dropped piece is the `f_a S̃_b + f_b S̃_a` cross (prefactor response ×
/// overlap response); a naive sum of separate `f`- and `S̃`-responses misses it.
///
/// The caller supplies the two matrix fields and their geometry derivatives (each
/// `nao × nao`): `prefactor`/`df_dr[a]`/`d2f[a][b]` for `f`, and
/// `scaled_overlap`/`ds_dr[a]`/`d2s[a][b]` for `S̃`. `f`'s derivatives come from
/// [`crate::formula::eht_prefactor_second_derivatives`] composed with the CN
/// geometry chain; `S̃`'s from the scaled-overlap (diatomic `TᵀST`) Hessian. The H0
/// anisotropy (dipole-field) contribution is a separate additive term.
#[allow(clippy::too_many_arguments)]
pub fn h0_frozen_density_hessian(
    prefactor: &Matrix,
    scaled_overlap: &Matrix,
    density: &Matrix,
    df_dr: &[Matrix],
    d2f: &[Vec<Matrix>],
    ds_dr: &[Matrix],
    d2s: &[Vec<Matrix>],
) -> Result<Matrix> {
    let ndof = df_dr.len();
    for (name, len) in [
        ("d2f", d2f.len()),
        ("ds_dr", ds_dr.len()),
        ("d2s", d2s.len()),
    ] {
        if len != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("H0 frozen-density Hessian {name}"),
                expected: format!("{ndof} coordinate rows"),
                actual: format!("{len} rows"),
            });
        }
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    for a in 0..ndof {
        for b in 0..ndof {
            let value = hadamard_density_contract(density, &d2f[a][b], scaled_overlap)
                + hadamard_density_contract(density, &df_dr[a], &ds_dr[b])
                + hadamard_density_contract(density, &df_dr[b], &ds_dr[a])
                + hadamard_density_contract(density, prefactor, &d2s[a][b]);
            hessian[(a, b)] += value;
        }
    }
    Ok(hessian)
}

/// Frobenius inner product `Σ_μν A_μν B_μν = Tr(A Bᵀ)`. Used to contract the MFX
/// overlap adjoint `∂E/∂S` with an overlap derivative below.
fn frobenius_contract(a: &Matrix, b: &Matrix) -> f64 {
    // Both operands are the same (row-major) shape, so the Frobenius inner
    // product `Σ_μν a_μν b_μν` is the flat dot of their backing slices — SIMD
    // auto-vectorizable and free of the per-element bounds checks the `[(μ,ν)]`
    // indexing incurred (this sits in the O(ndof²) MFX/OFX cross-term loops).
    let (a, b) = (a.data(), b.data());
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    let mut sum = 0.0;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **MFX** (Mulliken-
/// approximated Fock exchange) energy `E = −1/16 Σ_{ijlk} P_ij S_il P_lk S_kj
/// (γ_ik+γ_ij+γ_lk+γ_lj)` at a fixed density `P`. `E` is QUADRATIC in the overlap `S`
/// and LINEAR in the exchange kernel `γ`, so its second derivative has four pieces:
/// `H_ab = v_S : S_ab + v_γ : γ_ab           (first-derivative adjoints × d²descriptor)`
/// `     + S_aᵀ (M S_b)                        (S–S kernel cross; M = ∂²E/∂S²)`
/// `     + (M_{γ,b}) : S_a + (M_{γ,a}) : S_b   (S–γ cross)`,
/// where the exchange kernel action is obtained by RE-USING the production MFX
/// evaluator ([`crate::formula::mfx_energy_fock_overlap`]) — its `overlap_adjoint`
/// IS `∂E/∂S = M·S` evaluated at whatever overlap is passed, so
/// `M S_b = overlap_adjoint[mfx(P, S_b, γ)]` and `M_{γ,x} = overlap_adjoint[mfx(P, S, γ_x)]`.
/// No new four-index exchange kernel is needed; the `γ` channel contributes only the
/// `v_γ·γ_ab` and the `S–γ` cross (`∂²E/∂γ² = 0`). The caller supplies the overlap
/// and kernel geometry derivatives `ds_dr`/`d2s` (`= S_a`/`S_ab`) and
/// `dgamma_dr`/`d2gamma` (`= γ_a`/`γ_ab`), each `nao × nao`.
#[allow(clippy::too_many_arguments)]
pub fn mfx_frozen_density_hessian(
    density: &Matrix,
    overlap: &Matrix,
    gamma: &Matrix,
    ds_dr: &[Matrix],
    d2s: &[Vec<Matrix>],
    dgamma_dr: &[Matrix],
    d2gamma: &[Vec<Matrix>],
) -> Result<Matrix> {
    // Attribution section for the Hessian profile (the MFX term had no
    // scope); the explicit drop closes the section.
    let mfx_scope = crate::profiler::profile_scope("hessian.frozen.mfx");
    let ndof = ds_dr.len();
    for (name, len) in [
        ("d2s", d2s.len()),
        ("dgamma_dr", dgamma_dr.len()),
        ("d2gamma", d2gamma.len()),
    ] {
        if len != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("MFX frozen-density Hessian {name}"),
                expected: format!("{ndof} coordinate rows"),
                actual: format!("{len} rows"),
            });
        }
    }
    // Reference adjoints: v_S = ∂E/∂S, v_γ = ∂E/∂γ at (S, γ).
    let reference = mfx_energy_fock_overlap(density, overlap, gamma)?;
    // Per-coordinate kernel actions, reusing the MFX evaluator:
    //   adj_ss[b]  = M S_b   = ∂E/∂S evaluated at overlap S_b (the S–S kernel action),
    //   adj_sg[b]  = M_{γ,b} = ∂E/∂S evaluated at kernel γ_b   (the S–γ mixed action).
    let mut adj_ss = Vec::with_capacity(ndof);
    let mut adj_sg = Vec::with_capacity(ndof);
    for b in 0..ndof {
        adj_ss.push(mfx_energy_fock_overlap(density, &ds_dr[b], gamma)?.overlap_adjoint);
        adj_sg.push(mfx_energy_fock_overlap(density, overlap, &dgamma_dr[b])?.overlap_adjoint);
    }

    let mut hessian = Matrix::zeros(ndof, ndof);
    for a in 0..ndof {
        for b in 0..ndof {
            let value = frobenius_contract(&reference.overlap_adjoint, &d2s[a][b])
                + frobenius_contract(&reference.gamma_adjoint, &d2gamma[a][b])
                + frobenius_contract(&ds_dr[a], &adj_ss[b])
                + frobenius_contract(&adj_sg[b], &ds_dr[a])
                + frobenius_contract(&adj_sg[a], &ds_dr[b]);
            hessian[(a, b)] += value;
        }
    }
    drop(mfx_scope);
    Ok(hessian)
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **onsite OFX** exchange
/// energy `E = E_OFX(P̃, λ)` (SI Eq. 43/155), where `P̃ = ½(P·S + S·P)` is the
/// symmetric dual density and `λ` the onsite exchange coupling. `E` is QUADRATIC in
/// `P̃` (the dual fock `∂E/∂P̃` is linear) and LINEAR in `λ`; since `P̃` is linear in
/// `S` (fixed `P`), `E` is quadratic in `S` — structurally identical to the MFX term,
/// so the same adjoint-reuse contraction applies through the dual-density chain
/// `D(X) = ½(P·X + X·P) =` [`crate::formula::symmetric_dual_density`]`(P, X)`:
/// - `∂E/∂S = D(V)`, `V = ∂E/∂P̃ =` [`crate::formula::onsite_ofx_energy_fock_adjoint`]`(l_of, P̃, λ).dual_fock`;
/// - `∂²E/∂S² · S_b = D( Λ · D(S_b) )`, `Λ·Z = onsite_ofx_energy_fock_adjoint(l_of, Z, λ).dual_fock`;
/// - the `S–λ` cross re-runs the dual adjoint with the `λ` derivative in place of `λ`.
///
/// `H_ab = D(V):S_ab + λ_adjoint:λ_ab + S_aᵀ(M_SS S_b)
///         + D(V_{λ,b}):S_a + D(V_{λ,a}):S_b`, with `∂²E/∂λ² = 0`. No new four-index
/// exchange kernel is materialized. `ds_dr`/`d2s` are `S_a`/`S_ab`;
/// `dlambda_dr`/`d2lambda` are `λ_a`/`λ_ab` (`λ` IS geometry-dependent — its channel
/// is carried); `l_of` is the per-AO angular momentum.
#[allow(clippy::too_many_arguments)]
pub fn ofx_frozen_density_hessian(
    density: &Matrix,
    overlap: &Matrix,
    lambda: &Matrix,
    l_of: &[usize],
    ds_dr: &[Matrix],
    d2s: &[Vec<Matrix>],
    dlambda_dr: &[Matrix],
    d2lambda: &[Vec<Matrix>],
) -> Result<Matrix> {
    let ndof = ds_dr.len();
    for (name, len) in [
        ("d2s", d2s.len()),
        ("dlambda_dr", dlambda_dr.len()),
        ("d2lambda", d2lambda.len()),
    ] {
        if len != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("OFX frozen-density Hessian {name}"),
                expected: format!("{ndof} coordinate rows"),
                actual: format!("{len} rows"),
            });
        }
    }
    let dual = symmetric_dual_density(density, overlap)?;
    let reference = onsite_ofx_energy_fock_adjoint(l_of, &dual, lambda)?;
    // v_S = ∂E/∂S = D(∂E/∂P̃); v_λ = ∂E/∂λ (linear channel).
    let v_s = symmetric_dual_density(density, &reference.dual_fock)?;
    let v_lambda = reference.lambda_adjoint;
    // Per-coordinate kernel actions via the dual chain, reusing the OFX evaluator:
    //   m_ss[b]     = ∂²E/∂S² · S_b   = D( Λ · D(S_b) ),
    //   adj_slam[b] = D( ∂E/∂P̃ |_{λ=λ_b} ) for the S–λ mixed action.
    let mut m_ss = Vec::with_capacity(ndof);
    let mut adj_slam = Vec::with_capacity(ndof);
    for b in 0..ndof {
        let dual_sb = symmetric_dual_density(density, &ds_dr[b])?;
        let kernel_action = onsite_ofx_energy_fock_adjoint(l_of, &dual_sb, lambda)?.dual_fock;
        m_ss.push(symmetric_dual_density(density, &kernel_action)?);
        let mixed = onsite_ofx_energy_fock_adjoint(l_of, &dual, &dlambda_dr[b])?.dual_fock;
        adj_slam.push(symmetric_dual_density(density, &mixed)?);
    }

    let mut hessian = Matrix::zeros(ndof, ndof);
    for a in 0..ndof {
        for b in 0..ndof {
            let value = frobenius_contract(&v_s, &d2s[a][b])
                + frobenius_contract(&v_lambda, &d2lambda[a][b])
                + frobenius_contract(&ds_dr[a], &m_ss[b])
                + frobenius_contract(&ds_dr[a], &adj_slam[b])
                + frobenius_contract(&ds_dr[b], &adj_slam[a]);
            hessian[(a, b)] += value;
        }
    }
    Ok(hessian)
}

/// Combine per-density exchange Hessians into the **unrestricted (open-shell)**
/// exchange Hessian `H = 2(H[Pα] + H[Pβ]) − H[Pα+Pβ]`. The g-xTB exchange energy
/// (MFX + OFX) is evaluated as `2(E_x[Pα] + E_x[Pβ]) − E_x[P_total]` for open shell
/// (`scf_drivers.rs`, the same-spin exchange convention) and as `E_x[P_total]` for
/// closed shell. Because each `E_x[·]` is quadratic in its density and the
/// frozen-density Hessian is linear in the energy contribution, the open-shell
/// Hessian is the identical linear combination of the three per-density Hessians —
/// so a restricted term simply passes the total density to the base assembler, and
/// an unrestricted term routes its three per-density Hessians through this helper.
fn combine_unrestricted_exchange(alpha: Matrix, beta: Matrix, total: Matrix) -> Result<Matrix> {
    let mut out = alpha;
    out.add_assign(&beta)?;
    let mut result = out.scaled(2.0);
    result.add_scaled_assign(&total, -1.0)?;
    Ok(result)
}

/// Unrestricted (open-shell) **MFX** frozen-density Hessian:
/// `2(H_MFX[Pα] + H_MFX[Pβ]) − H_MFX[Pα+Pβ]` (see [`mfx_frozen_density_hessian`] for
/// the per-density term and `combine_unrestricted_exchange` for the open-shell
/// convention). For closed shell, call [`mfx_frozen_density_hessian`] with the total
/// density directly instead.
#[allow(clippy::too_many_arguments)]
pub fn mfx_frozen_density_hessian_unrestricted(
    alpha_density: &Matrix,
    beta_density: &Matrix,
    overlap: &Matrix,
    gamma: &Matrix,
    ds_dr: &[Matrix],
    d2s: &[Vec<Matrix>],
    dgamma_dr: &[Matrix],
    d2gamma: &[Vec<Matrix>],
) -> Result<Matrix> {
    let mut total = alpha_density.clone();
    total.add_assign(beta_density)?;
    let alpha = mfx_frozen_density_hessian(
        alpha_density,
        overlap,
        gamma,
        ds_dr,
        d2s,
        dgamma_dr,
        d2gamma,
    )?;
    let beta =
        mfx_frozen_density_hessian(beta_density, overlap, gamma, ds_dr, d2s, dgamma_dr, d2gamma)?;
    let total = mfx_frozen_density_hessian(&total, overlap, gamma, ds_dr, d2s, dgamma_dr, d2gamma)?;
    combine_unrestricted_exchange(alpha, beta, total)
}

/// `Sigma_{mu in s, nu in t} A_mu,nu` -- sum of the `A` entries in each shell
/// block, reducing an `nao x nao` matrix to `nshell x nshell` given the AO->shell
/// map `ao_shell`. Used to push the AO-space MFX gamma adjoint `dE/dgamma` (which
/// the production evaluator returns broadcast over AOs) back into the shell space
/// the MFX gamma second derivative `mfx_gamma_second_derivatives` lives in. This is
/// the exact adjoint of the shell->AO broadcast `gamma_ao[mu,nu] =
/// gamma_shell[s(mu),t(nu)]`: since each shell-gamma entry is copied into its whole
/// AO block, its energy derivative is the sum of the AO derivatives over that block.
fn reduce_ao_to_shell_sum(a: &Matrix, ao_shell: &[usize], nshell: usize) -> Matrix {
    let nao = a.nrows();
    let mut out = Matrix::zeros(nshell, nshell);
    for mu in 0..nao {
        let sm = ao_shell[mu];
        for nu in 0..nao {
            out[(sm, ao_shell[nu])] += a[(mu, nu)];
        }
    }
    out
}

/// Molecular **MFX** (Mulliken-approximated Fock exchange) frozen-density Cartesian
/// Hessian (`3N x 3N`) -- a single-call, EFFICIENT-contract-path wrapper over the
/// per-term MFX math of [`mfx_frozen_density_hessian`], so the top-level assembler
/// can wire MFX with one call while never materializing the `[3N][3N]` tensor of
/// `nao x nao` overlap second derivatives `d2S`.
///
/// The MFX energy `E = -1/16 sum_{ijlk} P_ij S_il P_lk S_kj (gamma_ik + gamma_ij +
/// gamma_lk + gamma_lj)` (`crate::formula::mfx_energy_fock_overlap`) is QUADRATIC in
/// the overlap `S` and LINEAR in the exchange kernel `gamma`, so at fixed density
/// `P` the second derivative has exactly four pieces, each mapped onto a production
/// MFX adjoint:
///
/// - `v_S : d2S` -- `v_S = dE/dS = mfx_energy_fock_overlap(P, S, gamma).overlap_adjoint`
///   contracted with the RAW overlap second derivative. This is the only piece that
///   needs `d2S`, and it is folded into ONE call to
///   [`RawOverlapHessianContext::contract`], which returns `sum_mu,nu v_S_mu,nu
///   d2S_mu,nu / dR_a dR_b` (`3N x 3N`) WITHOUT materializing `d2S` (identical trick
///   to the H0 `f*S_tilde_ab` term). `v_S` is symmetric, and `contract` symmetrizes
///   its weight (`0.5 (W + W^T)`), so the result equals `frobenius(v_S, d2S[a][b])`.
/// - `S_a . (M S_b)` (the S-S kernel cross; `M = d2E/dS2` is the exchange kernel) --
///   reuse of the evaluator's LINEARITY in the overlap: `overlap_adjoint` of
///   `mfx_energy_fock_overlap(P, S_b, gamma)` IS `M S_b` (the kernel action at the
///   overlap-derivative `S_b`). `H[a][b] += frobenius(S_a, M S_b)`. `M` is symmetric,
///   so `frobenius(S_a, M S_b) == frobenius(S_b, M S_a)`.
/// - `v_gamma : d2gamma` -- `v_gamma = dE/dgamma =
///   mfx_energy_fock_overlap(P, S, gamma).gamma_adjoint` (AO x AO), reduced to the
///   shell space (via [`reduce_ao_to_shell_sum`]) that the CN-INDEPENDENT
///   `crate::integrals::mfx_gamma_second_derivatives` returns, then Frobenius-
///   contracted with the shell `d2gamma[a][b]`. (`d2E/dgamma2 = 0`, so gamma adds
///   only this and the S-gamma cross.)
/// - `S-gamma cross` -- `M_{gamma,x} =
///   mfx_energy_fock_overlap(P, S, gamma_x).overlap_adjoint` with `gamma_x = gamma_a`
///   the AO gamma derivative; `H[a][b] += frobenius(M_{gamma,b}, S_a) +
///   frobenius(M_{gamma,a}, S_b)`.
///
/// The signs / coefficients (`-1/16`, the four-gamma sum) are NOT re-derived: every
/// adjoint comes from the production `mfx_energy_fock_overlap`, so this is bit-for-bit
/// the same kernel as the SCF exchange. The per-`(a,b)` cost is `O(nshell^2)` (the
/// gamma Frobenius) on top of the `3N` evaluator adjoint solves (`O(3N * nao^3)`) and
/// the single `context.contract`; total `O(3N * nao^3 + (3N)^2 * nshell^2)`, with the
/// `3N` stacks of `nao x nao` adjoints (`adj_ss`, `adj_sg`) the memory peak. This is
/// far below the `(3N)^2 * nao^2` a materialized `d2S` would cost.
///
/// Inputs (all straight from the converged state and the shared context):
/// - `context`: the raw-overlap Hessian context (same `scf_options` that produced the
///   state), giving both `context.contract` (the `d2S` provider) and the shell / AO
///   ordering (`context.shells()`, `context.ao_shell()`) the MFX gamma lives in;
/// - `density` = frozen `P`, `overlap` = `S` (`state.overlap`), `gamma` = the AO-
///   broadcast MFX gamma (`state.mfx_gamma`), each `nao x nao`;
/// - `ds_dr` = `S_a` (`state.overlap_derivatives`), `dgamma_dr` = `gamma_a`
///   (`state.mfx_gamma_derivatives`), each a `Vec` of `nao x nao`, length `3N`;
/// - `d2gamma_shell` = the `[3N][3N]` `nshell x nshell` MFX gamma second derivative
///   from `crate::integrals::mfx_gamma_second_derivatives(view, context.shells(),
///   context.nat())`, built once by the caller (kept out of the signature-internal
///   parameter plumbing so the helper needs no `ParameterView`).
///
/// **CPSCF reuse.** MFX is a density-DEPENDENT exchange Fock term (`K = dF/dP != 0`,
/// LINEAR in the density through the same `overlap_adjoint = M X` action used here for
/// the S-S cross). The self-contained kernel-action closure below (`M X =
/// mfx_energy_fock_overlap(P, X, gamma).overlap_adjoint`) is exactly the CPSCF MFX
/// exchange kernel `K` applied to a trial matrix `X`, and the shell `d2gamma` /
/// AO `gamma_a` here are the same kernel geometry derivatives the CPSCF right-hand
/// side `b = dF/dR|_P` consumes; a future `cpscf` module reuses both unchanged.
///
/// **Restriction.** Closed shell only: `density` is the TOTAL `P`, matching
/// `mfx_energy_fock_overlap(P_total, ...)`. The open-shell exchange combination
/// `2(E[Palpha] + E[Pbeta]) - E[Ptotal]` is DEFERRED here; assemble it by calling this
/// helper three times (alpha, beta, total) and combining, exactly as
/// [`mfx_frozen_density_hessian_unrestricted`] does for the array path. This wrapper
/// also covers only the `mfx_energy_fock_overlap` exchange term; the separate BOCORR
/// energy and any MFX overlap post-scaling are NOT included.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mfx_molecular_frozen_density_hessian(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    overlap: &Matrix,
    gamma: &Matrix,
    ds_dr: &[Matrix],
    dgamma_dr: &[Matrix],
    view: &crate::parameters::GxtbParameterView<'_>,
    cell: Option<&crate::periodic::Lattice>,
) -> Result<Matrix> {
    use rayon::prelude::*;
    let ndof = ds_dr.len();
    let nao = density.nrows();
    let ao_shell = context.ao_shell();
    let nshell = context.shells().len();
    if ao_shell.len() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "MFX molecular frozen-density Hessian AO->shell map".to_string(),
            expected: format!("{nao} AO shell indices"),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }
    if dgamma_dr.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "MFX molecular frozen-density Hessian dgamma_dr".to_string(),
            expected: format!("{ndof} coordinate rows"),
            actual: format!("{} rows", dgamma_dr.len()),
        });
    }

    // Attribution section for the Hessian profile (the MFX term had no
    // scope); the explicit drop closes the section.
    let mfx_scope = crate::profiler::profile_scope("hessian.frozen.mfx");
    // Reference adjoints at (S, gamma): v_S = dE/dS, v_gamma = dE/dgamma.
    let reference = mfx_energy_fock_overlap(density, overlap, gamma)?;
    // v_gamma is AO x AO; reduce it to the shell space the gamma d2 lives in
    // (exact adjoint of the shell->AO gamma broadcast).
    let v_gamma_shell = reduce_ao_to_shell_sum(&reference.gamma_adjoint, &ao_shell, nshell);
    // gamma d2 term, STREAMED: `sum_ij v[i,j] d2gamma_ij` as a ndof x ndof matrix
    // directly (O(nshell^2), no [3N][3N] nshell^2 materialization -> no OOM).
    let gamma_hessian = crate::integrals::mfx_gamma_second_derivative_contraction(
        view,
        context.shells(),
        context.nat(),
        &v_gamma_shell,
        cell,
    )?;

    // Kernel-action closure M X = dE/dS evaluated at overlap X (the exchange kernel
    // applied to X). This IS the CPSCF MFX K action; reused for the S-S cross
    // (X = S_b) and the S-gamma cross (kernel gamma_b in place of gamma).
    // adj_ss[b]  = M S_b     (S-S kernel cross action),
    // adj_sg[b]  = M_{gamma,b} = dE/dS at kernel gamma_b (S-gamma mixed action).
    // Independent per-coordinate exchange-kernel solves -> rayon.
    let adj_ss: Vec<Matrix> = ds_dr
        .par_iter()
        .map(|ds| Ok(mfx_energy_fock_overlap(density, ds, gamma)?.overlap_adjoint))
        .collect::<Result<_>>()?;
    let adj_sg: Vec<Matrix> = dgamma_dr
        .par_iter()
        .map(|dg| Ok(mfx_energy_fock_overlap(density, overlap, dg)?.overlap_adjoint))
        .collect::<Result<_>>()?;

    // Term v_S : d2S -- the ONLY d2S piece, via the efficient raw-overlap contract
    // (no materialized [3N][3N] nao x nao d2S). v_S is symmetric; contract symmetrizes.
    let mut hessian = context.contract(&reference.overlap_adjoint)?;

    // Remaining three terms: the S-S cross `frobenius(S_a, M S_b)`, the streamed
    // v_gamma : d2gamma (gamma_hessian), and the two S-gamma crosses. Assemble the
    // S-S and S-gamma Gram matrices once each; the third cross
    // `frobenius(M_{γ,a}, S_b) = frobenius(S_b, M_{γ,a}) = m2[b][a]` is just the
    // transpose of the S-gamma Gram, so it costs a lookup, not a third frobenius
    // pass (2·ndof² frobenius instead of 3). Each entry is the fast slice-dot
    // frobenius; rows are independent -> rayon.
    let m1: Vec<Vec<f64>> = (0..ndof)
        .into_par_iter()
        .map(|a| {
            (0..ndof)
                .map(|b| frobenius_contract(&ds_dr[a], &adj_ss[b]))
                .collect()
        })
        .collect();
    let m2: Vec<Vec<f64>> = (0..ndof)
        .into_par_iter()
        .map(|a| {
            (0..ndof)
                .map(|b| frobenius_contract(&ds_dr[a], &adj_sg[b]))
                .collect()
        })
        .collect();
    for a in 0..ndof {
        for b in 0..ndof {
            hessian[(a, b)] += m1[a][b] + gamma_hessian[(a, b)] + m2[a][b] + m2[b][a];
        }
    }
    drop(mfx_scope);
    Ok(hessian)
}

/// Unrestricted (open-shell) **OFX** frozen-density Hessian:
/// `2(H_OFX[Pα] + H_OFX[Pβ]) − H_OFX[Pα+Pβ]` (see [`ofx_frozen_density_hessian`]).
/// The symmetric dual density `P̃ = ½(PS+SP)` is rebuilt per spin inside the base
/// assembler. For closed shell, call [`ofx_frozen_density_hessian`] with the total
/// density directly.
#[allow(clippy::too_many_arguments)]
pub fn ofx_frozen_density_hessian_unrestricted(
    alpha_density: &Matrix,
    beta_density: &Matrix,
    overlap: &Matrix,
    lambda: &Matrix,
    l_of: &[usize],
    ds_dr: &[Matrix],
    d2s: &[Vec<Matrix>],
    dlambda_dr: &[Matrix],
    d2lambda: &[Vec<Matrix>],
) -> Result<Matrix> {
    let mut total = alpha_density.clone();
    total.add_assign(beta_density)?;
    let alpha = ofx_frozen_density_hessian(
        alpha_density,
        overlap,
        lambda,
        l_of,
        ds_dr,
        d2s,
        dlambda_dr,
        d2lambda,
    )?;
    let beta = ofx_frozen_density_hessian(
        beta_density,
        overlap,
        lambda,
        l_of,
        ds_dr,
        d2s,
        dlambda_dr,
        d2lambda,
    )?;
    let total = ofx_frozen_density_hessian(
        &total, overlap, lambda, l_of, ds_dr, d2s, dlambda_dr, d2lambda,
    )?;
    combine_unrestricted_exchange(alpha, beta, total)
}

/// Frozen-density Cartesian Hessian (`3N×3N`) of the g-xTB **onsite OFX level-shift**
/// (`onsite_vsh`) energy `E = −½ popᵀ M pop`, where `pop_sh = Σ_{μ∈sh}(S·P)_μμ` is the
/// shell Mulliken population and `M` the (geometry-constant, atom-block-diagonal) VSH
/// coupling `M_{sh,sh'} = K_vsh · c(sh,sh') · λ_base(sh,sh')`
/// (`integrals::onsite_vsh_shell_potential`; `λ_base` = one-center exchange, `c` the
/// calibrated degeneracy factor). Because `pop` is LINEAR in `S` (fixed `P`) and `M`
/// is a constant symmetric kernel, this is the constant-kernel quadratic form (like
/// the spin term): with the level-shift potential `v = M pop`,
/// `H_ab = −Σ_s v_s · pop_{s,ab} − pop_aᵀ M pop_b`. No moving-kernel term.
///
/// The caller supplies the shell populations and their geometry derivatives
/// (`dpop_dr[a]` = `∂pop/∂R_a`, length `nshell`; `d2pop[s]` = `∂²pop_s/∂R²`, `3N×3N`),
/// from `S`'s derivatives contracted with the fixed density and masked to shells
/// (`pop_{s,a} = Σ_{μ∈sh}(S_a·P)_μμ`). For open shell the populations use the total
/// density `P = Pα+Pβ` (VSH is a shared exchange level-shift), so one call suffices.
pub fn onsite_vsh_frozen_density_hessian(
    populations: &[f64],
    coupling: &Matrix,
    dpop_dr: &[Vec<f64>],
    d2pop: &[Matrix],
) -> Result<Matrix> {
    let nshell = populations.len();
    if coupling.nrows() != nshell || coupling.ncols() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "onsite VSH coupling kernel".to_string(),
            expected: format!("{nshell}x{nshell}"),
            actual: format!("{}x{}", coupling.nrows(), coupling.ncols()),
        });
    }
    if d2pop.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "onsite VSH population second derivatives".to_string(),
            expected: format!("{nshell} shell second-derivative matrices"),
            actual: format!("{} matrices", d2pop.len()),
        });
    }
    let ndof = dpop_dr.len();
    let mut hessian = Matrix::zeros(ndof, ndof);
    // v·pop_ab with the level-shift potential v = −M pop (E = −½ popᵀ M pop).
    let potential = coupling.mul_vec(populations)?;
    for (s, d2) in d2pop.iter().enumerate() {
        if d2.nrows() != ndof || d2.ncols() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("onsite VSH shell {s} second derivative"),
                expected: format!("{ndof}x{ndof}"),
                actual: format!("{}x{}", d2.nrows(), d2.ncols()),
            });
        }
        let v = -potential[s];
        if v == 0.0 {
            continue;
        }
        for a in 0..ndof {
            for b in 0..ndof {
                hessian[(a, b)] += v * d2[(a, b)];
            }
        }
    }
    // pop_aᵀ(−M)pop_b (constant kernel; ∂²E/∂pop² = −M).
    let negative_coupling = coupling.scaled(-1.0);
    add_descriptor_kernel_hessian(&mut hessian, dpop_dr, &negative_coupling)?;
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::{
        D4ElementReferenceTable, D4ReferenceState, D4TanhParameters, MultipoleDamping,
        aes_atomic_multipole_energy, d4_dynamic_polarizability_integral,
        d4_two_body_rational_energy, d4_update_atom_model_second,
        first_order_onsite_energy_potential, repulsion_energy_potential_gradient,
    };
    use crate::parameters::ParameterStore;

    /// A synthetic-but-exact descriptor field: each atomic charge and coordination
    /// number is a quadratic function of ALL Cartesian coordinates, so its first
    /// and second geometry derivatives are known in closed form. This lets the
    /// per-term Hessian be finite-difference validated against the term's OWN
    /// energy `E(r(R), q(R), CN(R))` (with `r` the true distance and `q`/`CN` the
    /// synthetic fields) — a self-contained test that catches any error in the
    /// descriptor-to-geometry wiring (including the mixed `r–q`, `r–CN`, `q–CN`
    /// coupling) without needing a converged SCF density.
    struct QuadraticField {
        base: Vec<f64>,        // value at R=R0, per atom
        linear: Vec<Vec<f64>>, // [atom][3N]
        quad: Vec<Matrix>,     // [atom] (3N×3N, symmetric)
    }

    impl QuadraticField {
        fn value_at(&self, disp: &[f64]) -> Vec<f64> {
            let nat = self.base.len();
            let ndof = disp.len();
            (0..nat)
                .map(|a| {
                    let mut v = self.base[a];
                    for c in 0..ndof {
                        v += self.linear[a][c] * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * self.quad[a][(c, cp)] * disp[c] * disp[cp];
                        }
                    }
                    v
                })
                .collect()
        }
    }

    #[test]
    fn repulsion_frozen_density_hessian_matches_energy_finite_difference() {
        // Assemble the repulsion frozen-density Hessian from the pair (r,q,CN)
        // second derivatives + synthetic exact charge/CN geometry fields, and
        // compare to a 4-corner FD of the repulsion energy evaluated with those
        // same descriptor fields. Any mis-wiring of a descriptor's first/second
        // derivative (or a dropped mixed block) fails this test.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let pair = RepulsionPair::from_store_required(&parameters).expect("repulsion pair");
        let positions = vec![[0.0f64, 0.0, 0.0], [1.82, 0.10, -0.05], [-0.40, 1.65, 0.12]];
        let znum = [8u8, 1, 1];
        let elements: Vec<_> = znum
            .iter()
            .map(|&z| RepulsionElement::from_store(&parameters, z).unwrap())
            .collect();
        let nat = positions.len();
        let ndof = 3 * nat;

        // Synthetic charge and CN fields (distinct coefficients so the mixed
        // q–CN, r–q, r–CN blocks are all exercised and non-degenerate).
        let mk_field = |seed: f64| -> QuadraticField {
            let base: Vec<f64> = (0..nat).map(|a| 0.15 * seed + 0.05 * a as f64).collect();
            let linear: Vec<Vec<f64>> = (0..nat)
                .map(|a| {
                    (0..ndof)
                        .map(|c| 0.02 * (seed + 1.0) * ((a + c) as f64 * 0.31).sin())
                        .collect()
                })
                .collect();
            let quad: Vec<Matrix> = (0..nat)
                .map(|a| {
                    let mut m = Matrix::zeros(ndof, ndof);
                    for c in 0..ndof {
                        for cp in 0..ndof {
                            let v = 0.006
                                * (seed + 2.0)
                                * ((a + 1) as f64 * (c + cp + 1) as f64 * 0.17).cos();
                            m[(c, cp)] = v;
                        }
                    }
                    m.symmetrize();
                    m
                })
                .collect();
            QuadraticField { base, linear, quad }
        };
        let q_field = mk_field(1.0);
        let cn_field = mk_field(2.0);

        let zero = vec![0.0; ndof];
        let charges = q_field.value_at(&zero);
        let cn = cn_field.value_at(&zero);
        let dq_dr: Vec<Vec<f64>> = q_field.linear.clone();
        let dcn_dr: Vec<Vec<f64>> = cn_field.linear.clone();
        let d2q_dr: Vec<Matrix> = q_field.quad.clone();
        let d2cn_dr: Vec<Matrix> = cn_field.quad.clone();

        let cutoff = 1.0e3;
        let analytic = repulsion_frozen_density_hessian(
            &positions, &elements, &charges, &cn, &dq_dr, &d2q_dr, &dcn_dr, &d2cn_dr, &pair, cutoff,
        )
        .unwrap();

        // Repulsion energy with the descriptor fields as functions of the
        // displacement (positions move; q/CN follow the synthetic fields). The
        // CN derivative argument is unused by the energy value, so pass zeros.
        let no_cn_deriv: Vec<Vec<[f64; 3]>> = vec![vec![[0.0; 3]; nat]; nat];
        let energy = |disp: &[f64]| -> f64 {
            let mut pos = positions.clone();
            for a in 0..nat {
                for axis in 0..3 {
                    pos[a][axis] += disp[3 * a + axis];
                }
            }
            let q = q_field.value_at(disp);
            let c = cn_field.value_at(disp);
            repulsion_energy_potential_gradient(
                &pos,
                &elements,
                &q,
                &c,
                &no_cn_deriv,
                &pair,
                cutoff,
            )
            .unwrap()
            .energy
        };

        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-5,
                    "repulsion frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn d4_two_body_frozen_density_hessian_matches_energy_finite_difference() {
        // Assemble the D4 two-body frozen-density Hessian from the pair (r,q,CN)
        // second derivatives (with each pair's c6/dc6/d2c6 model) + synthetic exact
        // charge/CN geometry fields, and compare to a 4-corner FD of the D4
        // two-body energy E = Σ −c6(desc(R))·G(r(R)). This catches a mis-mapping of
        // the c6 descriptor order (q_i,q_j,CN_i,CN_j) or a wrong pair atom index.
        let positions = vec![[0.0f64, 0.0, 0.0], [2.05, 0.12, -0.07], [-0.55, 2.30, 0.20]];
        let nat = positions.len();
        let ndof = 3 * nat;
        let (s6, s8, a1, a2) = (1.0f64, 0.9, 0.4, 4.6);

        // Synthetic charge / CN fields (quadratic in all coordinates).
        let mk_field = |seed: f64| -> QuadraticField {
            let base: Vec<f64> = (0..nat).map(|a| 0.10 * seed + 0.04 * a as f64).collect();
            let linear: Vec<Vec<f64>> = (0..nat)
                .map(|a| {
                    (0..ndof)
                        .map(|c| 0.018 * (seed + 1.0) * ((a + c + 1) as f64 * 0.27).sin())
                        .collect()
                })
                .collect();
            let quad: Vec<Matrix> = (0..nat)
                .map(|a| {
                    let mut m = Matrix::zeros(ndof, ndof);
                    for c in 0..ndof {
                        for cp in 0..ndof {
                            m[(c, cp)] = 0.005
                                * (seed + 2.0)
                                * ((a + 1) as f64 * (c + cp + 2) as f64 * 0.13).cos();
                        }
                    }
                    m.symmetrize();
                    m
                })
                .collect();
            QuadraticField { base, linear, quad }
        };
        let q_field = mk_field(1.0);
        let cn_field = mk_field(2.0);
        let zero = vec![0.0; ndof];
        let q0 = q_field.value_at(&zero);
        let cn0 = cn_field.value_at(&zero);

        // Per-pair c6 model: c6_0 + a quadratic form in (q_i,q_j,CN_i,CN_j).
        let dc6 = [0.7f64, -0.5, 1.3, -0.9];
        let d2c6 = [
            [0.22f64, 0.06, -0.04, 0.03],
            [0.06, -0.12, 0.05, -0.02],
            [-0.04, 0.05, 0.17, 0.07],
            [0.03, -0.02, 0.07, -0.09],
        ];
        let pairs = vec![
            D4TwoBodyPairHessianInput {
                atom_i: 0,
                atom_j: 1,
                c6: 20.0,
                dc6,
                d2c6,
                kappa: 8.0,
                rdamp: 2.4,
            },
            D4TwoBodyPairHessianInput {
                atom_i: 0,
                atom_j: 2,
                c6: 16.0,
                dc6,
                d2c6,
                kappa: 7.0,
                rdamp: 2.2,
            },
            D4TwoBodyPairHessianInput {
                atom_i: 1,
                atom_j: 2,
                c6: 12.0,
                dc6,
                d2c6,
                kappa: 6.0,
                rdamp: 2.0,
            },
        ];

        let analytic = d4_two_body_frozen_density_hessian(
            &positions,
            &pairs,
            s6,
            s8,
            a1,
            a2,
            &q_field.linear,
            &q_field.quad,
            &cn_field.linear,
            &cn_field.quad,
        )
        .unwrap();

        // c6(desc) quadratic model evaluated at the displaced descriptors.
        let c6_at = |pair: &D4TwoBodyPairHessianInput, q: &[f64], c: &[f64]| -> f64 {
            let d = [
                q[pair.atom_i] - q0[pair.atom_i],
                q[pair.atom_j] - q0[pair.atom_j],
                c[pair.atom_i] - cn0[pair.atom_i],
                c[pair.atom_j] - cn0[pair.atom_j],
            ];
            let mut c6 = pair.c6;
            for k in 0..4 {
                c6 += pair.dc6[k] * d[k];
                for l in 0..4 {
                    c6 += 0.5 * pair.d2c6[k][l] * d[k] * d[l];
                }
            }
            c6
        };
        let energy = |disp: &[f64]| -> f64 {
            let mut pos = positions.clone();
            for a in 0..nat {
                for axis in 0..3 {
                    pos[a][axis] += disp[3 * a + axis];
                }
            }
            let q = q_field.value_at(disp);
            let c = cn_field.value_at(disp);
            let mut e = 0.0;
            for pair in &pairs {
                let rvec = [
                    pos[pair.atom_i][0] - pos[pair.atom_j][0],
                    pos[pair.atom_i][1] - pos[pair.atom_j][1],
                    pos[pair.atom_i][2] - pos[pair.atom_j][2],
                ];
                let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                let c6 = c6_at(pair, &q, &c);
                e +=
                    d4_two_body_rational_energy(r, c6, pair.kappa * c6, pair.rdamp, s6, s8, a1, a2)
                        .energy;
            }
            e
        };

        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-5,
                    "d4 two-body frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn second_order_charge_frozen_density_hessian_matches_energy_finite_difference() {
        // The second-order charge energy E = ½ q(R)ᵀ γ(R) q(R) with BOTH the shell
        // charges AND the Coulomb kernel moving with geometry (synthetic quadratic
        // fields with known derivatives). The assembled Hessian (v·q_ab + q_aᵀγq_b +
        // moving-kernel) must match a 4-corner FD of the energy. This is the decisive
        // check of the ½-factor bookkeeping between the three pieces — the classic
        // place a geometry-dependent-kernel Hessian goes wrong.
        let nshell = 3usize;
        let ndof = 6usize; // 2 "atoms" worth of coordinates (arbitrary for the field).

        // Synthetic shell-charge field q_s(disp) = quadratic in all coordinates.
        let q_base: Vec<f64> = (0..nshell).map(|s| 0.12 - 0.05 * s as f64).collect();
        let q_lin: Vec<Vec<f64>> = (0..nshell)
            .map(|s| {
                (0..ndof)
                    .map(|c| 0.03 * ((s + c + 1) as f64 * 0.41).sin())
                    .collect()
            })
            .collect();
        let q_quad: Vec<Vec<Vec<f64>>> = (0..nshell)
            .map(|s| {
                (0..ndof)
                    .map(|c| {
                        (0..ndof)
                            .map(|cp| 0.008 * ((s + 1) as f64 * (c + cp + 1) as f64 * 0.19).cos())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let q_at = |disp: &[f64]| -> Vec<f64> {
            (0..nshell)
                .map(|s| {
                    let mut v = q_base[s];
                    for c in 0..ndof {
                        v += q_lin[s][c] * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * q_quad[s][c][cp] * disp[c] * disp[cp];
                        }
                    }
                    v
                })
                .collect()
        };

        // Synthetic SYMMETRIC-in-(s,s') kernel field γ_ss'(disp), quadratic in disp.
        let g_base = |s: usize, t: usize| -> f64 {
            let (lo, hi) = (s.min(t), s.max(t));
            0.6 / (1.0 + (hi - lo) as f64) + 0.05 * (lo + 1) as f64
        };
        let g_lin = |s: usize, t: usize, c: usize| -> f64 {
            let (lo, hi) = (s.min(t), s.max(t));
            0.015 * ((lo + hi + c + 1) as f64 * 0.23).sin()
        };
        let g_quad = |s: usize, t: usize, c: usize, cp: usize| -> f64 {
            let (lo, hi) = (s.min(t), s.max(t));
            0.004 * ((lo + 1) as f64 * (hi + 1) as f64 * (c + cp + 1) as f64 * 0.11).cos()
        };
        let gamma_at = |disp: &[f64]| -> Matrix {
            let mut m = Matrix::zeros(nshell, nshell);
            for s in 0..nshell {
                for t in 0..nshell {
                    let mut v = g_base(s, t);
                    for c in 0..ndof {
                        v += g_lin(s, t, c) * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * g_quad(s, t, c, cp) * disp[c] * disp[cp];
                        }
                    }
                    m[(s, t)] = v;
                }
            }
            m
        };

        let zero = vec![0.0; ndof];
        let q0 = q_at(&zero);
        let gamma0 = gamma_at(&zero);
        // Descriptor derivatives in the layouts the assembler expects.
        let dq_dr: Vec<Vec<f64>> = (0..ndof)
            .map(|a| (0..nshell).map(|s| q_lin[s][a]).collect())
            .collect();
        let d2q_shell: Vec<Matrix> = (0..nshell)
            .map(|s| {
                let mut m = Matrix::zeros(ndof, ndof);
                for c in 0..ndof {
                    for cp in 0..ndof {
                        m[(c, cp)] = q_quad[s][c][cp];
                    }
                }
                m
            })
            .collect();
        let dgamma: Vec<Matrix> = (0..ndof)
            .map(|a| {
                let mut m = Matrix::zeros(nshell, nshell);
                for s in 0..nshell {
                    for t in 0..nshell {
                        m[(s, t)] = g_lin(s, t, a);
                    }
                }
                m
            })
            .collect();
        let d2gamma: Vec<Vec<Matrix>> = (0..ndof)
            .map(|a| {
                (0..ndof)
                    .map(|b| {
                        let mut m = Matrix::zeros(nshell, nshell);
                        for s in 0..nshell {
                            for t in 0..nshell {
                                m[(s, t)] = g_quad(s, t, a, b);
                            }
                        }
                        m
                    })
                    .collect()
            })
            .collect();

        let analytic = second_order_charge_frozen_density_hessian(
            &q0, &dq_dr, &d2q_shell, &gamma0, &dgamma, &d2gamma,
        )
        .unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let q = q_at(disp);
            let g = gamma_at(disp);
            let gq = g.mul_vec(&q).unwrap();
            0.5 * q.iter().zip(gq.iter()).map(|(a, b)| a * b).sum::<f64>()
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "2nd-order charge frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    /// A synthetic per-site charge field (each site's charge is a quadratic
    /// function of all coordinates) with closed-form first/second derivatives, for
    /// the onsite charge-term Hessian tests. `linear[site]`/`quad[site]` are exactly
    /// the `dq_dr`/`d2q` layouts the onsite assembler consumes.
    fn onsite_charge_field(
        nsite: usize,
        ndof: usize,
        seed: f64,
    ) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Matrix>) {
        let base: Vec<f64> = (0..nsite).map(|s| 0.20 * seed - 0.06 * s as f64).collect();
        let linear: Vec<Vec<f64>> = (0..nsite)
            .map(|s| {
                (0..ndof)
                    .map(|c| 0.025 * (seed + 1.0) * ((s + c + 1) as f64 * 0.37).sin())
                    .collect()
            })
            .collect();
        let quad: Vec<Matrix> = (0..nsite)
            .map(|s| {
                let mut m = Matrix::zeros(ndof, ndof);
                for c in 0..ndof {
                    for cp in 0..ndof {
                        m[(c, cp)] = 0.007
                            * (seed + 2.0)
                            * ((s + 1) as f64 * (c + cp + 1) as f64 * 0.21).cos();
                    }
                }
                m.symmetrize();
                m
            })
            .collect();
        (base, linear, quad)
    }

    fn charge_value_at(
        base: &[f64],
        linear: &[Vec<f64>],
        quad: &[Matrix],
        disp: &[f64],
    ) -> Vec<f64> {
        let ndof = disp.len();
        (0..base.len())
            .map(|s| {
                let mut v = base[s];
                for c in 0..ndof {
                    v += linear[s][c] * disp[c];
                    for cp in 0..ndof {
                        v += 0.5 * quad[s][(c, cp)] * disp[c] * disp[cp];
                    }
                }
                v
            })
            .collect()
    }

    #[test]
    fn fourth_order_charge_frozen_density_hessian_matches_energy_finite_difference() {
        // E = Σ_A e_fourth(q_A(R), γ4_A) with γ4 constant (per-element) and q_A a
        // synthetic geometry field. The assembled Hessian (v_fourth·d²q +
        // h_fourth·dq⊗dq) must match a 4-corner FD of the real fourth-order energy —
        // catching any error in the nonlinear q-channel bookkeeping.
        let nat = 3usize;
        let ndof = 3 * nat;
        let (base, linear, quad) = onsite_charge_field(nat, ndof, 1.0);
        let gamma4: Vec<f64> = (0..nat).map(|a| 0.9 + 0.15 * a as f64).collect();
        let zero = vec![0.0; ndof];
        let q0 = charge_value_at(&base, &linear, &quad, &zero);

        let analytic =
            fourth_order_charge_frozen_density_hessian(&q0, &gamma4, &linear, &quad).unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let q = charge_value_at(&base, &linear, &quad, disp);
            fourth_order_charge_energy_potential(&q, &gamma4)
                .unwrap()
                .energy
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-6,
                    "4th-order charge frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn third_order_onsite_charge_frozen_density_hessian_matches_energy_finite_difference() {
        // E = Σ_s (γ_s/3) q_s³(R) with γ constant and q_s a synthetic geometry
        // field. The assembled Hessian (γq²·d²q + 2γq·dq⊗dq) must match a 4-corner
        // FD of the real third-order onsite energy — catching the cubic curvature
        // (2γq) bookkeeping.
        let nshell = 4usize;
        let nat = 2usize;
        let ndof = 3 * nat;
        let shell_atom = vec![0usize, 0, 1, 1];
        let (base, linear, quad) = onsite_charge_field(nshell, ndof, 1.5);
        let gamma: Vec<f64> = (0..nshell).map(|s| 0.4 + 0.1 * s as f64).collect();
        let zero = vec![0.0; ndof];
        let q0 = charge_value_at(&base, &linear, &quad, &zero);
        // q_atom is only used for shell→atom validation; supply consistent values.
        let q_atom = vec![0.05, -0.05];

        let analytic = third_order_onsite_charge_frozen_density_hessian(
            &q0,
            &q_atom,
            &shell_atom,
            &gamma,
            &linear,
            &quad,
        )
        .unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let q = charge_value_at(&base, &linear, &quad, disp);
            third_order_onsite_shell_energy_potential(&q, &q_atom, &shell_atom, &gamma)
                .unwrap()
                .energy
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-6,
                    "3rd-order onsite frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn first_order_onsite_frozen_density_hessian_matches_energy_finite_difference() {
        // E = Σ_s μ_s(R)·S(q_A(R))·q_s(R) — three geometry-dependent descriptors, the
        // atom-charge one entering nonlinearly through the switch S. The assembled
        // Hessian must match a 4-corner FD of the real first-order onsite energy;
        // this exercises the q_s–q_A, q_s–μ, q_A–μ mixed blocks AND the switch
        // second derivative S'' (catching a wrong d2switch or a dropped cross term).
        let nshell = 4usize;
        let nat = 2usize;
        let ndof = 3 * nat;
        let shell_atom = vec![0usize, 0, 1, 1];
        let (kdis, kx, ks) = (0.4f64, 1.2, 0.8);

        let (qs_base, qs_lin, qs_quad) = onsite_charge_field(nshell, ndof, 1.0);
        let (qa_base, qa_lin, qa_quad) = onsite_charge_field(nat, ndof, 2.0);
        let (mu_base, mu_lin, mu_quad) = onsite_charge_field(nshell, ndof, 3.0);
        let zero = vec![0.0; ndof];
        let qs0 = charge_value_at(&qs_base, &qs_lin, &qs_quad, &zero);
        let qa0 = charge_value_at(&qa_base, &qa_lin, &qa_quad, &zero);
        let mu0 = charge_value_at(&mu_base, &mu_lin, &mu_quad, &zero);

        let analytic = first_order_onsite_frozen_density_hessian(
            &qs0,
            &qa0,
            &shell_atom,
            &mu0,
            kdis,
            kx,
            ks,
            &qs_lin,
            &qs_quad,
            &qa_lin,
            &qa_quad,
            &mu_lin,
            &mu_quad,
        )
        .unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let qs = charge_value_at(&qs_base, &qs_lin, &qs_quad, disp);
            let qa = charge_value_at(&qa_base, &qa_lin, &qa_quad, disp);
            let mu = charge_value_at(&mu_base, &mu_lin, &mu_quad, disp);
            first_order_onsite_energy_potential(&qs, &qa, &shell_atom, &mu, kdis, kx, ks)
                .unwrap()
                .energy
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-6,
                    "1st-order onsite frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn d4_atm_frozen_density_hessian_matches_energy_finite_difference() {
        // One screened-ATM triple with c9 a synthetic scalar geometry field. The
        // assembled Hessian (c9·h_ab geometry block + the periodic open-shell response chain c9_a·h_b +
        // c9_b·h_a + c9_ab·h) must match a 4-corner FD of the ATM energy evaluated
        // with the displaced geometry AND the displaced c9. This checks the 9→3N
        // mapping of the geometry Hessian/factor-gradient and the linear-in-c9
        // chain-rule wiring.
        let params = crate::formula::D4SRevParameters::default();
        let positions = vec![[0.0f64, 0.0, 0.0], [3.2, 0.0, 0.0], [0.8, 2.9, 0.0]];
        let nat = positions.len();
        let ndof = 3 * nat;
        let (c9_0, c_ij, c_jk, c_ik) = (-6.0f64, 5.2f64, 4.7f64, 5.9f64);
        let step = 1.0e-4;

        // Synthetic c9 scalar field: c9(disp) = c9_0 + dc9·disp + ½ dispᵀ d2c9 disp.
        let dc9: Vec<f64> = (0..ndof)
            .map(|c| 0.08 * ((c + 1) as f64 * 0.29).sin())
            .collect();
        let mut d2c9 = Matrix::zeros(ndof, ndof);
        for a in 0..ndof {
            for b in 0..ndof {
                d2c9[(a, b)] = 0.01 * ((a + b + 1) as f64 * 0.17).cos();
            }
        }
        d2c9.symmetrize();

        let triple = AtmTripleHessianInput {
            atom_i: 0,
            atom_j: 1,
            atom_k: 2,
            c9: c9_0,
            c_ij,
            c_jk,
            c_ik,
        };
        let analytic = d4_atm_frozen_density_hessian(
            &positions,
            &[triple],
            params,
            step,
            std::slice::from_ref(&dc9),
            std::slice::from_ref(&d2c9),
        )
        .unwrap();

        let c9_at = |disp: &[f64]| -> f64 {
            let mut c9 = c9_0;
            for a in 0..ndof {
                c9 += dc9[a] * disp[a];
                for b in 0..ndof {
                    c9 += 0.5 * d2c9[(a, b)] * disp[a] * disp[b];
                }
            }
            c9
        };
        let energy = |disp: &[f64]| -> f64 {
            let mut pos = [[0.0f64; 3]; 3];
            for a in 0..nat {
                for axis in 0..3 {
                    pos[a][axis] = positions[a][axis] + disp[3 * a + axis];
                }
            }
            xtb_screened_atm_triple_geometry_hessian(
                pos[0],
                pos[1],
                pos[2],
                c9_at(disp),
                c_ij,
                c_jk,
                c_ik,
                params,
                step,
            )
            .energy
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-4,
                    "D4 ATM frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn external_field_charge_frozen_density_hessian_matches_energy_finite_difference() {
        // E = −Σ_A q_A(R)·(field·R_A), with q_A a synthetic geometry field and R_A
        // the EXPLICIT (moving) nuclear position. The assembled Hessian (v·q_ab +
        // the charge-response/position cross term) must match a 4-corner FD — this
        // catches a sign or a dropped cross term in the field–charge coupling.
        let field = [0.015f64, -0.008, 0.02];
        let positions = vec![[0.0f64, 0.0, 0.0], [2.1, 0.3, -0.2], [-0.4, 1.9, 0.5]];
        let nat = positions.len();
        let ndof = 3 * nat;
        let (base, linear, quad) = onsite_charge_field(nat, ndof, 1.0);

        let analytic =
            external_field_charge_frozen_density_hessian(field, &positions, &linear, &quad)
                .unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let q = charge_value_at(&base, &linear, &quad, disp);
            let mut e = 0.0;
            for atom in 0..nat {
                let r = [
                    positions[atom][0] + disp[3 * atom],
                    positions[atom][1] + disp[3 * atom + 1],
                    positions[atom][2] + disp[3 * atom + 2],
                ];
                let phi = -(field[0] * r[0] + field[1] * r[1] + field[2] * r[2]);
                e += q[atom] * phi;
            }
            e
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-6,
                    "external-field charge frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn aes_frozen_density_hessian_matches_energy_finite_difference() {
        // The full AES atomic-multipole energy with BOTH the geometry (rvec) AND all
        // 10 multipole components per atom moving with geometry (synthetic quadratic
        // fields). The per-pair 23-variable chain-rule assembly must match a 4-corner
        // FD of the real aes_atomic_multipole_energy — a single test covering the
        // geometry, mixed geometry–moment, kernel, and v·d²y pieces together (and
        // every damping channel q–μ, μ–μ, q–Θ, μ–Θ, Θ–Θ).
        let positions = vec![[0.0f64, 0.0, 0.0], [2.3, 0.4, -0.3]];
        let nat = positions.len();
        let ndof = 3 * nat;
        let damping = MultipoleDamping {
            amplitude: [0.340591, 0.169131, 0.074034, -0.02],
            beta: [0.5, 1.0, 1.0, 1.0],
        };
        let r0 = 2.2f64;
        let s_mu = vec![1.3f64, 1.8];

        // Synthetic 10-component moment field per atom (quadratic in all coords).
        let fields: Vec<(Vec<f64>, Vec<Vec<f64>>, Vec<Matrix>)> = (0..nat)
            .map(|a| onsite_charge_field(AES_NCOMP, ndof, 1.0 + a as f64))
            .collect();
        let zero = vec![0.0; ndof];
        let build_mp = |disp: &[f64]| -> AesAtomicMultipoles {
            let mut charges = Vec::with_capacity(nat);
            let mut dipoles = Vec::with_capacity(nat);
            let mut quadrupoles = Vec::with_capacity(nat);
            for (base, linear, quad) in &fields {
                let c = charge_value_at(base, linear, quad, disp);
                let (q, mu, th) = aes_unpack_moments(&c);
                charges.push(q);
                dipoles.push(mu);
                quadrupoles.push(th);
            }
            AesAtomicMultipoles {
                charges,
                dipoles,
                quadrupoles,
                damping,
                radii: vec![0.0; nat],
                pair_radii: Some(vec![0.0, r0, r0, 0.0]),
                dipole_kernel_scale: Some(s_mu.clone()),
            }
        };

        let multipoles0 = build_mp(&zero);
        let moment_first: Vec<Vec<Vec<f64>>> = fields.iter().map(|(_, l, _)| l.clone()).collect();
        let moment_second: Vec<Vec<Matrix>> = fields.iter().map(|(_, _, q)| q.clone()).collect();
        let step = 1.0e-4;
        let analytic = aes_frozen_density_hessian(
            &positions,
            &multipoles0,
            &moment_first,
            &moment_second,
            step,
        )
        .unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let mp = build_mp(disp);
            let mut pos = positions.clone();
            for a in 0..nat {
                for axis in 0..3 {
                    pos[a][axis] += disp[3 * a + axis];
                }
            }
            aes_atomic_multipole_energy(&pos, &mp)
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-5,
                    "AES frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn spin_polarization_frozen_density_hessian_matches_energy_finite_difference() {
        // E = ½ m(R)ᵀ W_spin m(R) with a CONSTANT symmetric coupling W_spin and a
        // synthetic shell-magnetization field m(R). The assembled Hessian (v·m_ab +
        // m_aᵀ W_spin m_b) must match a 4-corner FD of the spin energy — a fixed-kernel
        // check (no moving-kernel term because W_spin is geometry-independent).
        let nshell = 3usize;
        let ndof = 6usize;
        let (base, linear, quad) = onsite_charge_field(nshell, ndof, 1.0);
        let zero = vec![0.0; ndof];
        let m0 = charge_value_at(&base, &linear, &quad, &zero);
        // Constant symmetric spin-coupling kernel.
        let mut w = Matrix::zeros(nshell, nshell);
        for s in 0..nshell {
            for t in 0..nshell {
                let (lo, hi) = (s.min(t), s.max(t));
                w[(s, t)] = -0.35 / (1.0 + (hi - lo) as f64) - 0.02 * (lo + 1) as f64;
            }
        }

        // dm_dr is [3N][nshell] (coordinate-indexed) — transpose the [nshell][3N] field.
        let dm_dr: Vec<Vec<f64>> = (0..ndof)
            .map(|a| (0..nshell).map(|s| linear[s][a]).collect())
            .collect();
        let analytic = spin_polarization_frozen_density_hessian(&m0, &w, &dm_dr, &quad).unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let m = charge_value_at(&base, &linear, &quad, disp);
            let wm = w.mul_vec(&m).unwrap();
            0.5 * m.iter().zip(wm.iter()).map(|(a, b)| a * b).sum::<f64>()
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "spin frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn external_field_dipole_frozen_density_hessian_matches_energy_finite_difference() {
        // E = −Σ_A field·μ_A(R) with the atomic dipoles moving with geometry
        // (synthetic 3-component fields). The Hessian is the pure moment
        // second-derivative contraction −Σ_A field·μ_{A,ab}; it must match a 4-corner
        // FD of the (exactly quadratic) energy to near machine precision.
        let field = [0.012f64, -0.02, 0.008];
        let nat = 2usize;
        let ndof = 3 * nat;
        let fields: Vec<(Vec<f64>, Vec<Vec<f64>>, Vec<Matrix>)> = (0..nat)
            .map(|a| onsite_charge_field(3, ndof, 1.0 + a as f64))
            .collect();
        let dipole_second: Vec<Vec<Matrix>> = fields.iter().map(|(_, _, q)| q.clone()).collect();

        let analytic = external_field_dipole_frozen_density_hessian(field, &dipole_second).unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let mut e = 0.0;
            for (base, linear, quad) in &fields {
                let mu = charge_value_at(base, linear, quad, disp);
                e -= field[0] * mu[0] + field[1] * mu[1] + field[2] * mu[2];
            }
            e
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-7,
                    "external-field dipole frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn d4_two_body_from_model_matches_energy_finite_difference() {
        // END-TO-END D4 two-body through the real bilinear nuclear frozen-Fock derivatives = I(α_A, α_B) model.
        // Synthetic reference table + synthetic (q, CN) geometry fields; the assembled
        // Hessian (which computes ∂nuclear frozen-Fock derivatives/∂v and ∂²nuclear frozen-Fock derivatives/∂v² via d4_c6_second_derivatives —
        // carrying the r–nuclear frozen-Fock derivatives cross AND the C6_A–C6_B cross-atom polarizability coupling)
        // must match a 4-corner FD of the D4 two-body energy rebuilt from the SAME
        // model (α at displaced (q,CN) → Casimir-Polder integral → −nuclear frozen-Fock derivatives·G(r)).
        let freqs = vec![0.0f64, 0.4, 1.0, 1.8];
        let mk_state = |cn: f64, charge: f64, pol: Vec<f64>| D4ReferenceState {
            cn,
            charge,
            polarizability: pol,
            r4r2: 3.1,
            weight: D4TanhParameters {
                cn_width: 3.0,
                a0: 1.0,
                a1: 0.55,
                x0: -0.1,
                k: 1.7,
            },
            gaussian_count: 1,
        };
        let table = D4ElementReferenceTable {
            atomic_number: 6,
            effective_charge: 4.0,
            hardness: 0.5,
            pair_weight_factors: [0.0; 118],
            states: vec![
                mk_state(0.6, 0.10, vec![1.3, 0.8, 0.35, 0.12]),
                mk_state(2.4, -0.20, vec![1.0, 0.6, 0.25, 0.08]),
            ],
        };
        let positions = vec![[0.0f64, 0.0, 0.0], [3.0, 0.2, -0.1]];
        let nat = positions.len();
        let ndof = 3 * nat;
        let (s6, s8, a1, a2) = (1.0f64, 0.9, 0.4, 4.6);
        let r4r2 = vec![3.1f64, 3.1];
        let cutoff = 1.0e3;

        // Synthetic q and CN fields; CN shifted up (base) into the reference range.
        let (qb, ql, qq) = onsite_charge_field(nat, ndof, 1.0);
        let (mut cb, cl, cq) = onsite_charge_field(nat, ndof, 2.0);
        for v in &mut cb {
            *v += 1.3; // center CN near ~1.5 (between the two reference states)
        }
        let zero = vec![0.0; ndof];
        let q0 = charge_value_at(&qb, &ql, &qq, &zero);
        let cn0 = charge_value_at(&cb, &cl, &cq, &zero);

        let atom_models: Vec<_> = (0..nat)
            .map(|a| d4_update_atom_model_second(6, cn0[a], q0[a], &freqs, &table).unwrap())
            .collect();
        let analytic = d4_two_body_frozen_density_hessian_from_model(
            &positions,
            &atom_models,
            &freqs,
            &r4r2,
            s6,
            s8,
            a1,
            a2,
            &ql,
            &qq,
            &cl,
            &cq,
            cutoff,
        )
        .unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let q = charge_value_at(&qb, &ql, &qq, disp);
            let cn = charge_value_at(&cb, &cl, &cq, disp);
            let mut pos = positions.clone();
            for a in 0..nat {
                for axis in 0..3 {
                    pos[a][axis] += disp[3 * a + axis];
                }
            }
            let models: Vec<_> = (0..nat)
                .map(|a| d4_update_atom_model_second(6, cn[a], q[a], &freqs, &table).unwrap())
                .collect();
            let mut e = 0.0;
            for i in 0..nat {
                for j in (i + 1)..nat {
                    let rvec = [
                        pos[i][0] - pos[j][0],
                        pos[i][1] - pos[j][1],
                        pos[i][2] - pos[j][2],
                    ];
                    let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                    let c6 = d4_dynamic_polarizability_integral(
                        &freqs,
                        &models[i].alpha,
                        &models[j].alpha,
                    )
                    .unwrap();
                    let kappa = 3.0 * r4r2[i] * r4r2[j];
                    let rdamp = kappa.sqrt();
                    e += d4_two_body_rational_energy(r, c6, kappa * c6, rdamp, s6, s8, a1, a2)
                        .energy;
                }
            }
            e
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-5,
                    "D4 two-body model frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn acp_frozen_density_hessian_matches_energy_finite_difference() {
        // E = Σ_p w_p s_p(R)ᵀ P s_p(R) with a synthetic projector-overlap field
        // S_pv(R) (each nproj×nao element quadratic in geometry) and a fixed density
        // P. The bilinear assembly (v·S_ab + S_a·S_b cross) must match a 4-corner FD
        // of the ACP energy — catching a dropped cross term or a wrong projector-weight
        // contraction.
        let nproj = 2usize;
        let nao = 3usize;
        let ndof = 6usize;
        let weights = vec![0.7f64, 1.1];
        // Fixed symmetric density stand-in (the identity holds for any P).
        let f = |i: usize| 0.2 + 0.05 * i as f64;
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = f(i) * f(j) + if i == j { 0.3 } else { 0.0 };
            }
        }
        // Synthetic S_pv(disp): base + linear + ½ quadratic per (proj, ao) element.
        let base = |p: usize, mu: usize| 0.3 + 0.1 * p as f64 - 0.05 * mu as f64;
        let lin = |p: usize, mu: usize, c: usize| 0.02 * ((p + mu + c + 1) as f64 * 0.3).sin();
        let quad = |p: usize, mu: usize, c: usize, cp: usize| {
            0.005 * ((p + 1) as f64 * (mu + 1) as f64 * (c + cp + 1) as f64 * 0.15).cos()
        };
        let s_at = |disp: &[f64]| -> Matrix {
            let mut s = Matrix::zeros(nproj, nao);
            for p in 0..nproj {
                for mu in 0..nao {
                    let mut v = base(p, mu);
                    for c in 0..ndof {
                        v += lin(p, mu, c) * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * quad(p, mu, c, cp) * disp[c] * disp[cp];
                        }
                    }
                    s[(p, mu)] = v;
                }
            }
            s
        };
        let zero = vec![0.0; ndof];
        let s0 = s_at(&zero);
        let ds_dr: Vec<Matrix> = (0..ndof)
            .map(|a| {
                let mut m = Matrix::zeros(nproj, nao);
                for p in 0..nproj {
                    for mu in 0..nao {
                        m[(p, mu)] = lin(p, mu, a);
                    }
                }
                m
            })
            .collect();
        let d2s: Vec<Vec<Matrix>> = (0..ndof)
            .map(|a| {
                (0..ndof)
                    .map(|b| {
                        let mut m = Matrix::zeros(nproj, nao);
                        for p in 0..nproj {
                            for mu in 0..nao {
                                m[(p, mu)] = quad(p, mu, a, b);
                            }
                        }
                        m
                    })
                    .collect()
            })
            .collect();

        let analytic = acp_frozen_density_hessian(&s0, &weights, &density, &ds_dr, &d2s).unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let s = s_at(disp);
            let mut e = 0.0;
            for p in 0..nproj {
                for mu in 0..nao {
                    for nu in 0..nao {
                        e += weights[p] * s[(p, mu)] * density[(mu, nu)] * s[(p, nu)];
                    }
                }
            }
            e
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "ACP frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn h0_frozen_density_hessian_matches_energy_finite_difference() {
        // E = Σ_μν P_μν f(R)_μν S̃(R)_μν with BOTH the prefactor f and the scaled
        // overlap S̃ moving with geometry (distinct synthetic quadratic matrix
        // fields). The Hadamard product-rule assembly (incl. the f_a·S̃_b + f_b·S̃_a
        // cross) must match a 4-corner FD of the H0 energy — catching a dropped cross
        // term (the classic failure of a naive separate-response sum).
        let nao = 3usize;
        let ndof = 6usize;
        let f = |i: usize| 0.2 + 0.05 * i as f64;
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = f(i) * f(j) + if i == j { 0.3 } else { 0.0 };
            }
        }
        // Two synthetic AO matrix fields (seed 1 = prefactor f, seed 2 = overlap S̃),
        // quadratic in all coordinates; the quad coefficient is symmetric in (c, c').
        let base =
            |seed: f64, mu: usize, nu: usize| 0.4 * seed + 0.1 * mu as f64 - 0.05 * nu as f64;
        let lin = |seed: f64, mu: usize, nu: usize, c: usize| {
            0.02 * (seed + 1.0) * ((mu + nu + c + 1) as f64 * 0.3).sin()
        };
        let quad = |seed: f64, mu: usize, nu: usize, c: usize, cp: usize| {
            0.005 * (seed + 2.0) * (((mu + 1) * (nu + 1) * (c + cp + 1)) as f64 * 0.15).cos()
        };
        let value_at = |seed: f64, disp: &[f64]| -> Matrix {
            let mut m = Matrix::zeros(nao, nao);
            for mu in 0..nao {
                for nu in 0..nao {
                    let mut v = base(seed, mu, nu);
                    for c in 0..ndof {
                        v += lin(seed, mu, nu, c) * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * quad(seed, mu, nu, c, cp) * disp[c] * disp[cp];
                        }
                    }
                    m[(mu, nu)] = v;
                }
            }
            m
        };
        let first = |seed: f64| -> Vec<Matrix> {
            (0..ndof)
                .map(|a| {
                    let mut m = Matrix::zeros(nao, nao);
                    for mu in 0..nao {
                        for nu in 0..nao {
                            m[(mu, nu)] = lin(seed, mu, nu, a);
                        }
                    }
                    m
                })
                .collect()
        };
        let second = |seed: f64| -> Vec<Vec<Matrix>> {
            (0..ndof)
                .map(|a| {
                    (0..ndof)
                        .map(|b| {
                            let mut m = Matrix::zeros(nao, nao);
                            for mu in 0..nao {
                                for nu in 0..nao {
                                    m[(mu, nu)] = quad(seed, mu, nu, a, b);
                                }
                            }
                            m
                        })
                        .collect()
                })
                .collect()
        };
        let zero = vec![0.0; ndof];
        let f0 = value_at(1.0, &zero);
        let s0 = value_at(2.0, &zero);
        let df = first(1.0);
        let d2f = second(1.0);
        let ds = first(2.0);
        let d2s = second(2.0);
        let analytic = h0_frozen_density_hessian(&f0, &s0, &density, &df, &d2f, &ds, &d2s).unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let fm = value_at(1.0, disp);
            let sm = value_at(2.0, disp);
            let mut e = 0.0;
            for mu in 0..nao {
                for nu in 0..nao {
                    e += density[(mu, nu)] * fm[(mu, nu)] * sm[(mu, nu)];
                }
            }
            e
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "H0 frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn mfx_frozen_density_hessian_matches_energy_finite_difference() {
        // E = −1/16 Σ P_ij S_il P_lk S_kj (γ_ik+γ_ij+γ_lk+γ_lj), quadratic in S and
        // linear in γ, both moving with geometry (SYMMETRIC synthetic quadratic
        // fields). The assembled Hessian (v_S·S_ab + v_γ·γ_ab + S–S kernel cross +
        // S–γ cross, all via the production MFX adjoints) must match a 4-corner FD of
        // the real mfx_energy_fock_overlap energy — validating both the two-S-factor
        // cross and the S–γ coupling.
        let nao = 2usize;
        let ndof = 3usize;
        let density = Matrix::from_vec(nao, nao, vec![1.1, 0.2, 0.2, 0.7]).unwrap();

        // Symmetric-in-(μ,ν) matrix fields, seed 1 = overlap S, seed 2 = kernel γ.
        let base = |seed: f64, mu: usize, nu: usize| {
            if mu == nu {
                1.0 + 0.1 * seed
            } else {
                0.3 - 0.05 * seed
            }
        };
        let lin = |seed: f64, mu: usize, nu: usize, c: usize| {
            0.03 * (seed + 1.0) * ((mu + nu + c + 1) as f64 * 0.3).sin()
        };
        let quad = |seed: f64, mu: usize, nu: usize, c: usize, cp: usize| {
            0.008 * (seed + 2.0) * (((mu + nu + 1) * (c + cp + 1)) as f64 * 0.15).cos()
        };
        let value_at = |seed: f64, disp: &[f64]| -> Matrix {
            let mut m = Matrix::zeros(nao, nao);
            for mu in 0..nao {
                for nu in 0..nao {
                    let mut v = base(seed, mu, nu);
                    for c in 0..ndof {
                        v += lin(seed, mu, nu, c) * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * quad(seed, mu, nu, c, cp) * disp[c] * disp[cp];
                        }
                    }
                    m[(mu, nu)] = v;
                }
            }
            m
        };
        let first = |seed: f64| -> Vec<Matrix> {
            (0..ndof)
                .map(|a| {
                    let mut m = Matrix::zeros(nao, nao);
                    for mu in 0..nao {
                        for nu in 0..nao {
                            m[(mu, nu)] = lin(seed, mu, nu, a);
                        }
                    }
                    m
                })
                .collect()
        };
        let second = |seed: f64| -> Vec<Vec<Matrix>> {
            (0..ndof)
                .map(|a| {
                    (0..ndof)
                        .map(|b| {
                            let mut m = Matrix::zeros(nao, nao);
                            for mu in 0..nao {
                                for nu in 0..nao {
                                    m[(mu, nu)] = quad(seed, mu, nu, a, b);
                                }
                            }
                            m
                        })
                        .collect()
                })
                .collect()
        };
        let zero = vec![0.0; ndof];
        let s0 = value_at(1.0, &zero);
        let g0 = value_at(2.0, &zero);
        let ds = first(1.0);
        let d2s = second(1.0);
        let dg = first(2.0);
        let d2g = second(2.0);
        let analytic =
            mfx_frozen_density_hessian(&density, &s0, &g0, &ds, &d2s, &dg, &d2g).unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let s = value_at(1.0, disp);
            let g = value_at(2.0, disp);
            mfx_energy_fock_overlap(&density, &s, &g).unwrap().energy
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "MFX frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn ofx_frozen_density_hessian_matches_energy_finite_difference() {
        // E = E_OFX(P̃, λ), P̃ = ½(PS+SP) — quadratic in S, linear in λ, both moving
        // with geometry (symmetric synthetic fields). The dual-chain adjoint-reuse
        // assembly must match a 4-corner FD of onsite_ofx_energy_fock_adjoint's energy
        // (l_of = three same-l p AOs so both the off-diagonal and rotational OFX terms
        // are active), covering the S–S kernel cross and the S–λ coupling.
        use crate::formula::{onsite_ofx_energy_fock_adjoint, symmetric_dual_density};
        let nao = 3usize;
        let ndof = 3usize;
        let l_of = vec![1usize, 1, 1];
        let density = Matrix::from_vec(
            nao,
            nao,
            vec![1.1, 0.15, 0.05, 0.15, 0.8, 0.1, 0.05, 0.1, 0.6],
        )
        .unwrap();

        let base = |seed: f64, mu: usize, nu: usize| {
            if mu == nu {
                0.8 + 0.1 * seed
            } else {
                0.2 - 0.03 * seed
            }
        };
        let lin = |seed: f64, mu: usize, nu: usize, c: usize| {
            0.03 * (seed + 1.0) * ((mu + nu + c + 1) as f64 * 0.3).sin()
        };
        let quad = |seed: f64, mu: usize, nu: usize, c: usize, cp: usize| {
            0.008 * (seed + 2.0) * (((mu + nu + 1) * (c + cp + 1)) as f64 * 0.15).cos()
        };
        let value_at = |seed: f64, disp: &[f64]| -> Matrix {
            let mut m = Matrix::zeros(nao, nao);
            for mu in 0..nao {
                for nu in 0..nao {
                    let mut v = base(seed, mu, nu);
                    for c in 0..ndof {
                        v += lin(seed, mu, nu, c) * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * quad(seed, mu, nu, c, cp) * disp[c] * disp[cp];
                        }
                    }
                    m[(mu, nu)] = v;
                }
            }
            m
        };
        let first = |seed: f64| -> Vec<Matrix> {
            (0..ndof)
                .map(|a| {
                    let mut m = Matrix::zeros(nao, nao);
                    for mu in 0..nao {
                        for nu in 0..nao {
                            m[(mu, nu)] = lin(seed, mu, nu, a);
                        }
                    }
                    m
                })
                .collect()
        };
        let second = |seed: f64| -> Vec<Vec<Matrix>> {
            (0..ndof)
                .map(|a| {
                    (0..ndof)
                        .map(|b| {
                            let mut m = Matrix::zeros(nao, nao);
                            for mu in 0..nao {
                                for nu in 0..nao {
                                    m[(mu, nu)] = quad(seed, mu, nu, a, b);
                                }
                            }
                            m
                        })
                        .collect()
                })
                .collect()
        };
        let zero = vec![0.0; ndof];
        let s0 = value_at(1.0, &zero);
        let lambda0 = value_at(2.0, &zero);
        let ds = first(1.0);
        let d2s = second(1.0);
        let dlam = first(2.0);
        let d2lam = second(2.0);
        let analytic =
            ofx_frozen_density_hessian(&density, &s0, &lambda0, &l_of, &ds, &d2s, &dlam, &d2lam)
                .unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let s = value_at(1.0, disp);
            let lam = value_at(2.0, disp);
            let dual = symmetric_dual_density(&density, &s).unwrap();
            onsite_ofx_energy_fock_adjoint(&l_of, &dual, &lam)
                .unwrap()
                .energy
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "OFX frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    /// Symmetric-in-(μ,ν) quadratic matrix field for the exchange tests, returning
    /// the value at a displacement plus its first/second geometry derivatives.
    fn symmetric_matrix_field(
        nao: usize,
        ndof: usize,
        seed: f64,
    ) -> (impl Fn(&[f64]) -> Matrix, Vec<Matrix>, Vec<Vec<Matrix>>) {
        let lin = move |mu: usize, nu: usize, c: usize| {
            0.03 * (seed + 1.0) * ((mu + nu + c + 1) as f64 * 0.3).sin()
        };
        let quad = move |mu: usize, nu: usize, c: usize, cp: usize| {
            0.008 * (seed + 2.0) * (((mu + nu + 1) * (c + cp + 1)) as f64 * 0.15).cos()
        };
        let value_at = move |disp: &[f64]| -> Matrix {
            let mut m = Matrix::zeros(nao, nao);
            for mu in 0..nao {
                for nu in 0..nao {
                    let mut v = if mu == nu {
                        0.8 + 0.1 * seed
                    } else {
                        0.2 - 0.03 * seed
                    };
                    for c in 0..ndof {
                        v += lin(mu, nu, c) * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * quad(mu, nu, c, cp) * disp[c] * disp[cp];
                        }
                    }
                    m[(mu, nu)] = v;
                }
            }
            m
        };
        let first: Vec<Matrix> = (0..ndof)
            .map(|a| {
                let mut m = Matrix::zeros(nao, nao);
                for mu in 0..nao {
                    for nu in 0..nao {
                        m[(mu, nu)] = lin(mu, nu, a);
                    }
                }
                m
            })
            .collect();
        let second: Vec<Vec<Matrix>> = (0..ndof)
            .map(|a| {
                (0..ndof)
                    .map(|b| {
                        let mut m = Matrix::zeros(nao, nao);
                        for mu in 0..nao {
                            for nu in 0..nao {
                                m[(mu, nu)] = quad(mu, nu, a, b);
                            }
                        }
                        m
                    })
                    .collect()
            })
            .collect();
        (value_at, first, second)
    }

    #[test]
    fn mfx_unrestricted_hessian_matches_uhf_exchange_energy_finite_difference() {
        // Open-shell MFX: H = 2(H[Pα]+H[Pβ]) − H[Pα+Pβ] must match a 4-corner FD of
        // the UHF exchange energy 2(E[Pα]+E[Pβ]) − E[P_total] (the same-spin
        // convention in scf_drivers.rs), with distinct α/β densities.
        let nao = 2usize;
        let ndof = 3usize;
        let alpha = Matrix::from_vec(nao, nao, vec![0.6, 0.1, 0.1, 0.4]).unwrap();
        let beta = Matrix::from_vec(nao, nao, vec![0.5, 0.05, 0.05, 0.3]).unwrap();
        let mut total = alpha.clone();
        total.add_assign(&beta).unwrap();
        let (s_at, ds, d2s) = symmetric_matrix_field(nao, ndof, 1.0);
        let (g_at, dg, d2g) = symmetric_matrix_field(nao, ndof, 2.0);
        let zero = vec![0.0; ndof];
        let analytic = mfx_frozen_density_hessian_unrestricted(
            &alpha,
            &beta,
            &s_at(&zero),
            &g_at(&zero),
            &ds,
            &d2s,
            &dg,
            &d2g,
        )
        .unwrap();
        let energy = |disp: &[f64]| -> f64 {
            let s = s_at(disp);
            let g = g_at(disp);
            let ea = mfx_energy_fock_overlap(&alpha, &s, &g).unwrap().energy;
            let eb = mfx_energy_fock_overlap(&beta, &s, &g).unwrap().energy;
            let et = mfx_energy_fock_overlap(&total, &s, &g).unwrap().energy;
            2.0 * (ea + eb) - et
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "MFX unrestricted H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn ofx_unrestricted_hessian_matches_uhf_exchange_energy_finite_difference() {
        // Open-shell OFX: H = 2(H[Pα]+H[Pβ]) − H[Pα+Pβ] vs a 4-corner FD of the UHF
        // OFX exchange energy 2(E[Pα]+E[Pβ]) − E[P_total].
        use crate::formula::{onsite_ofx_energy_fock_adjoint, symmetric_dual_density};
        let nao = 3usize;
        let ndof = 3usize;
        let l_of = vec![1usize, 1, 1];
        let alpha = Matrix::from_vec(
            nao,
            nao,
            vec![0.6, 0.08, 0.03, 0.08, 0.45, 0.05, 0.03, 0.05, 0.35],
        )
        .unwrap();
        let beta = Matrix::from_vec(
            nao,
            nao,
            vec![0.5, 0.06, 0.02, 0.06, 0.35, 0.04, 0.02, 0.04, 0.25],
        )
        .unwrap();
        let mut total = alpha.clone();
        total.add_assign(&beta).unwrap();
        let (s_at, ds, d2s) = symmetric_matrix_field(nao, ndof, 1.0);
        let (lam_at, dlam, d2lam) = symmetric_matrix_field(nao, ndof, 2.0);
        let zero = vec![0.0; ndof];
        let analytic = ofx_frozen_density_hessian_unrestricted(
            &alpha,
            &beta,
            &s_at(&zero),
            &lam_at(&zero),
            &l_of,
            &ds,
            &d2s,
            &dlam,
            &d2lam,
        )
        .unwrap();
        let ofx_energy = |p: &Matrix, s: &Matrix, lam: &Matrix| -> f64 {
            let dual = symmetric_dual_density(p, s).unwrap();
            onsite_ofx_energy_fock_adjoint(&l_of, &dual, lam)
                .unwrap()
                .energy
        };
        let energy = |disp: &[f64]| -> f64 {
            let s = s_at(disp);
            let lam = lam_at(disp);
            2.0 * (ofx_energy(&alpha, &s, &lam) + ofx_energy(&beta, &s, &lam))
                - ofx_energy(&total, &s, &lam)
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "OFX unrestricted H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn onsite_vsh_frozen_density_hessian_matches_energy_finite_difference() {
        // E = −½ pop(R)ᵀ M pop(R) with a CONSTANT symmetric coupling M and a
        // synthetic shell-population field pop(R). The assembled Hessian
        // (−v·pop_ab − pop_aᵀ M pop_b) must match a 4-corner FD of the level-shift
        // energy — a fixed-kernel check like spin, with the −½ sign.
        let nshell = 3usize;
        let ndof = 6usize;
        let (base, linear, quad) = onsite_charge_field(nshell, ndof, 1.0);
        let zero = vec![0.0; ndof];
        let pop0 = charge_value_at(&base, &linear, &quad, &zero);
        // Constant symmetric VSH coupling.
        let mut m = Matrix::zeros(nshell, nshell);
        for s in 0..nshell {
            for t in 0..nshell {
                let (lo, hi) = (s.min(t), s.max(t));
                m[(s, t)] = 0.25 / (1.0 + (hi - lo) as f64) + 0.03 * (lo + 1) as f64;
            }
        }
        // dpop_dr is [3N][nshell] — transpose the [nshell][3N] field.
        let dpop_dr: Vec<Vec<f64>> = (0..ndof)
            .map(|a| (0..nshell).map(|s| linear[s][a]).collect())
            .collect();

        let analytic = onsite_vsh_frozen_density_hessian(&pop0, &m, &dpop_dr, &quad).unwrap();

        let energy = |disp: &[f64]| -> f64 {
            let pop = charge_value_at(&base, &linear, &quad, disp);
            let mp = m.mul_vec(&pop).unwrap();
            -0.5 * pop.iter().zip(mp.iter()).map(|(a, b)| a * b).sum::<f64>()
        };
        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 1.0e-6,
                    "onsite VSH frozen H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    /// End-to-end validation of the MOLECULAR MFX frozen-density Hessian helper
    /// [`mfx_molecular_frozen_density_hessian`] against a 4-corner finite difference
    /// of the REAL production MFX energy `mfx_energy_fock_overlap(P, S(R'),
    /// gamma(R'))` at a frozen density `P`. At each displaced geometry the overlap
    /// `S(R')` and the MFX gamma `gamma(R')` are rebuilt through the production path
    /// (`generate_scf_state`), while `P` stays frozen at the reference. This exercises
    /// all four helper terms with REAL derivatives: the `v_S : d2S` piece through the
    /// raw-overlap `context.contract`, the S-S kernel cross, the shell-space
    /// `v_gamma : d2gamma` (via `mfx_gamma_second_derivatives`), and the S-gamma
    /// cross. Because the helper reuses the exact production `mfx_energy_fock_overlap`
    /// adjoints, this is the decisive check that the molecular / contract-path wiring
    /// (AO<->shell reduction, the raw-overlap `d2S` provider, the derivative stacks)
    /// is threaded correctly.
    #[test]
    fn mfx_molecular_frozen_density_hessian_matches_energy_finite_difference() {
        use crate::calculator::GxtbCalculator;
        use crate::hessian::overlap::RawOverlapHessianContext;
        use crate::integrals::GeneratedScfOptions;
        use crate::molecule::{Atom, Molecule};

        let parameters = ParameterStore::from_path("data/parameters")
            .expect("parameters: a test that returns early when they are missing asserts nothing");
        let calc = GxtbCalculator::new(parameters);
        // Slightly distorted water (bohr): no symmetry stationary point, so every
        // mixed block is exercised.
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water molecule");
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        // Everything the helper consumes comes straight off the converged state.
        let density = state.density.as_ref().expect("density").clone();
        let overlap = state.overlap.as_ref().expect("overlap");
        let gamma = state.mfx_gamma.as_ref().expect("mfx gamma");
        let ds_dr = state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives");
        let dgamma_dr = state
            .mfx_gamma_derivatives
            .as_ref()
            .expect("mfx gamma derivatives");

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("raw-overlap context");
        let view = calc.parameters().gxtb();
        let analytic = mfx_molecular_frozen_density_hessian(
            &context, &density, overlap, gamma, ds_dr, dgamma_dr, &view, None,
        )
        .expect("mfx molecular hessian");

        // Frozen-density MFX energy at a displaced geometry: rebuild S and the MFX
        // gamma through production; P stays frozen at the reference.
        let frozen_energy = |displacements: &[(usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(component, delta) in displacements {
                atoms[component / 3].position[component % 3] += delta;
            }
            let displaced = Molecule::with_charge_and_multiplicity(
                atoms,
                molecule.total_charge(),
                molecule.spin_multiplicity(),
            )
            .expect("displaced molecule");
            let gen2 = calc
                .generate_scf_state(&displaced, scf_options.clone())
                .expect("displaced scf");
            let overlap2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let gamma2 = gen2
                .electronic_state
                .mfx_gamma
                .as_ref()
                .expect("mfx gamma2");
            mfx_energy_fock_overlap(&density, overlap2, gamma2)
                .expect("mfx energy")
                .energy
        };

        // Diagonal, same-atom cross, and inter-atom cross (like the repulsion FD test).
        let h = 2.0e-3;
        for &(a, b) in &[(0usize, 0usize), (2usize, 8usize), (3usize, 7usize)] {
            let epp = frozen_energy(&[(a, h), (b, h)]);
            let epm = frozen_energy(&[(a, h), (b, -h)]);
            let emp = frozen_energy(&[(a, -h), (b, h)]);
            let emm = frozen_energy(&[(a, -h), (b, -h)]);
            let fd = (epp - epm - emp + emm) / (4.0 * h * h);
            let got = analytic[(a, b)];
            assert!(
                (got - fd).abs() < 5.0e-4 * (1.0 + got.abs()),
                "MFX molecular frozen-density Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
            );
            // Symmetry of the assembled Hessian.
            assert!(
                (analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-9,
                "MFX molecular Hessian not symmetric at [{a},{b}]"
            );
        }
    }
}
