// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! AES atomic-multipole (moment-integral) Hessian channels.
//!
//! The second derivative of a moment block `⟨μ|(r−O)^p|ν⟩` has the same PP/PC/CC
//! structure as the overlap Hessian — the moment block is BILINEAR in the two
//! q-vSZP coefficient vectors — plus one extra channel the overlap lacks: the
//! moment **origin** `O` (for the AES atomic multipoles, `O` is the atom's own
//! position, so it moves with geometry).
//!
//! - **PP** (position, frozen coefficients): the six `∂²/∂{A,B,O}²` blocks, built
//!   spherically by `crate::integrals::raw_spherical_moment_block_deriv2`.
//! - **CC** (both coefficient, frozen position): this module —
//!   `moment_cc_second_derivative_contract`, the direct moment analog of
//!   `crate::hessian::overlap::overlap_cc_second_derivative_contract` with the
//!   spherical moment block (`crate::integrals::raw_spherical_moment_block`) in
//!   place of the overlap block, for a fixed moment `origin`/`power`.
//!
//! The drivers (`dq_basis/dR`, `dCN/dR` and their second derivatives) are the SAME
//! q-vSZP basis charge/CN derivatives as the overlap channels; only the block
//! builder differs. The `PC` (position×coefficient) channel — which additionally
//! carries the origin-position leg — and the atomic `P`-contraction that assembles
//! the full `d²μ`/`d²Θ` are the remaining follow-ons.

use rayon::prelude::*;

use crate::error::{GxtbError, Result};
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::formula::{AesAtomicMultipoles, AesMultipoleDerivative};
use crate::integrals::pair_curvature::{CoefficientDrivers, moment_second_derivatives};
use crate::integrals::{
    ShellBasis, cartesian_moment_block, raw_spherical_moment_block_deriv2,
    spherical_moment_block_derivs,
};
use crate::matrix::Matrix;

/// Number of AES atomic-multipole components per atom in the packed descriptor
/// (`aes_pack_moments` layout consumed by `aes_frozen_density_hessian`):
/// `[q, mu_x, mu_y, mu_z, Theta_xx, Theta_xy, Theta_yy, Theta_xz, Theta_yz, Theta_zz]`
/// = 1 monopole + 3 dipole + 6 (symmetric upper-triangle) traceless quadrupole.
pub(crate) const AES_MOMENT_COMPONENTS: usize = 10;

/// Cartesian moment powers of the 6 traceless-quadrupole components, in the packed
/// order above. Index `k` here is the `(3 + k)`-th packed component. The (row, col)
/// of the symmetric second-moment tensor each one carries is `AES_QUAD_ROWCOL`
/// (matches the production `build_aes_atomic_multipoles` accumulation order).
const AES_QUAD_POWERS: [[usize; 3]; 6] = [
    [2, 0, 0], // Theta_xx (row 0, col 0)
    [1, 1, 0], // Theta_xy (row 0, col 1)
    [0, 2, 0], // Theta_yy (row 1, col 1)
    [1, 0, 1], // Theta_xz (row 0, col 2)
    [0, 1, 1], // Theta_yz (row 1, col 2)
    [0, 0, 2], // Theta_zz (row 2, col 2)
];

/// `(row, col)` on the symmetric second-moment tensor of the 6 quadrupole powers
/// above (diagonal entries carry the `-1/2 trace` traceless correction).
const AES_QUAD_ROWCOL: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];

/// Full RAW moment-block second-derivative contract `Σ_μν W_μν ∂²⟨μ|(r−O)^p|ν⟩`
/// (`3N x 3N`) = PP + PC + CC, for a fixed moment `power` and an origin `O` that is
/// the position of `origin_atom` (so its derivatives scatter to that atom). This
/// is the moment analog of the raw overlap Hessian
/// ([`crate::hessian::overlap::overlap_second_derivative_contract_raw`]) with the
/// extra origin-position channel: the position 2nd derivatives (PP) scatter over
/// the three centers `A→atom i`, `B→atom j`, `O→origin_atom`, and the mixed
/// position×coefficient (PC) channel carries the `A`,`B` and `O` legs.
///
/// Convention: every ORDERED shell pair `(L,R)` is visited and contracted with `W`
/// directly (no `W̄`/factor-of-2), which tiles the full AO matrix exactly once and
/// keeps the three-center scatter free of double-count subtleties. Requires
/// `need_hessian` shells; drivers are the q-vSZP basis charge/CN derivatives.
// The per-power route below is the gate reference of
// `aes_moment_second_contracted`; production reads the contracted pass, so a
// non-test build has no caller: that is what `not(test)` records.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moment_second_derivative_contract_raw(
    shells: &[ShellBasis],
    nat: usize,
    origin_atom: usize,
    origin: [f64; 3],
    power: [usize; 3],
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
) -> Result<Matrix> {
    let ndof = 3 * nat;
    let o = origin_atom;
    let nao = weight.nrows();
    // A shell pair `(L, R)` contributes only if `W` has a nonzero entry in L's AO
    // ROWS (every channel here contracts `W` against blocks over L's rows -- so
    // an all-zero left-row block makes the whole pair vanish). For the AES atomic
    // multipole use the weight is the density ROW-MASKED to a single atom, so
    // this skips ALL left shells not on that atom -- turning the redundant
    // O(nat * nshell^2) integral work into O(nshell^2). General + value-preserving
    // (the skipped pairs contract to exactly zero for any `weight`).
    let left_active: Vec<bool> = shells
        .iter()
        .map(|left| {
            (0..left.ao_count).any(|p| {
                let row = left.ao_offset + p;
                (0..nao).any(|col| weight[(row, col)] != 0.0)
            })
        })
        .collect();
    let mut hessian = Matrix::zeros(ndof, ndof);
    for left_index in 0..shells.len() {
        if !left_active[left_index] {
            continue;
        }
        for right_index in 0..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let (i, j) = (left.atom_index, right.atom_index);
            let (ol, or, nl, nr) = (
                left.ao_offset,
                right.ao_offset,
                left.ao_count,
                right.ao_count,
            );
            // Contract a spherical [nl×nr] block with W over this pair's AO block.
            let contract = |blk: &Matrix| -> f64 {
                let mut s = 0.0;
                for p in 0..nl {
                    for q in 0..nr {
                        s += weight[(ol + p, or + q)] * blk[(p, q)];
                    }
                }
                s
            };

            // ---- PP: six position blocks, scatter over (A→i, B→j, O→o) ----
            let [h_aa, h_ab, h_ao, h_bb, h_bo, h_oo] =
                raw_spherical_moment_block_deriv2(left, right, origin, power)?;
            let cc_scalars = |blocks: &[Matrix]| -> [[f64; 3]; 3] {
                let mut m = [[0.0f64; 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        m[a][b] = contract(&blocks[3 * a + b]);
                    }
                }
                m
            };
            let c_aa = cc_scalars(&h_aa);
            let c_ab = cc_scalars(&h_ab);
            let c_ao = cc_scalars(&h_ao);
            let c_bb = cc_scalars(&h_bb);
            let c_bo = cc_scalars(&h_bo);
            let c_oo = cc_scalars(&h_oo);
            // Scatter c_XY[a][b] to H[3*atomX+a][3*atomY+b]; transposes use [b][a]
            // (c_YX[a][b] = c_XY[b][a]).
            for a in 0..3 {
                for b in 0..3 {
                    hessian[(3 * i + a, 3 * i + b)] += c_aa[a][b];
                    hessian[(3 * j + a, 3 * j + b)] += c_bb[a][b];
                    hessian[(3 * o + a, 3 * o + b)] += c_oo[a][b];
                    hessian[(3 * i + a, 3 * j + b)] += c_ab[a][b];
                    hessian[(3 * j + a, 3 * i + b)] += c_ab[b][a];
                    hessian[(3 * i + a, 3 * o + b)] += c_ao[a][b];
                    hessian[(3 * o + a, 3 * i + b)] += c_ao[b][a];
                    hessian[(3 * j + a, 3 * o + b)] += c_bo[a][b];
                    hessian[(3 * o + a, 3 * j + b)] += c_bo[b][a];
                }
            }

            // ---- PC: position (A/B/O legs) × coefficient ----
            let (rl, rr) = (&left.response, &right.response);
            // Per coefficient-response block: contracted (dA, dB, dO) scalars and
            // the driver (atom, per-coordinate σ-array).
            let mut pc_block =
                |cl: &[f64], cr: &[f64], driver_atom: usize, driver: &[Vec<f64>]| -> Result<()> {
                    let (d_a, d_b, d_o) =
                        spherical_moment_block_derivs(left, cl, right, cr, origin, power)?;
                    let ca: [f64; 3] = [contract(&d_a[0]), contract(&d_a[1]), contract(&d_a[2])];
                    let cb: [f64; 3] = [contract(&d_b[0]), contract(&d_b[1]), contract(&d_b[2])];
                    let co: [f64; 3] = [contract(&d_o[0]), contract(&d_o[1]), contract(&d_o[2])];
                    // G[a][b] = (position-a leg) · σ(b); add to (a,b) and (b,a).
                    for (leg_atom, leg) in [(i, &ca), (j, &cb), (o, &co)] {
                        for (axis, &leg_scalar) in leg.iter().enumerate() {
                            if leg_scalar == 0.0 {
                                continue;
                            }
                            let a = 3 * leg_atom + axis;
                            for b in 0..ndof {
                                let g = leg_scalar * driver[driver_atom][b];
                                if g != 0.0 {
                                    hessian[(a, b)] += g;
                                    hessian[(b, a)] += g;
                                }
                            }
                        }
                    }
                    Ok(())
                };
            pc_block(&rl.dcoeff_dq, &rr.coeff, i, dq_dr)?;
            pc_block(&rl.dcoeff_dcn, &rr.coeff, i, dcn_dr)?;
            pc_block(&rl.coeff, &rr.dcoeff_dq, j, dq_dr)?;
            pc_block(&rl.coeff, &rr.dcoeff_dcn, j, dcn_dr)?;

            // ---- CC: both coefficient, frozen position ----
            let need = || {
                GxtbError::InvalidInput(
                    "moment Hessian requires shells built with need_hessian".to_string(),
                )
            };
            let sl = left.second_response.as_ref().ok_or_else(need)?;
            let sr = right.second_response.as_ref().ok_or_else(need)?;
            let base = |cl: &[f64], cr: &[f64]| -> Result<Matrix> {
                let cart = cartesian_moment_block(
                    &left.cartesian_functions(cl),
                    &right.cartesian_functions(cr),
                    origin,
                    power,
                )?;
                spherical_overlap_from_cartesian(
                    &cart,
                    left.angular_momentum,
                    right.angular_momentum,
                )
            };
            let sc = |cl: &[f64], cr: &[f64]| -> Result<f64> { Ok(contract(&base(cl, cr)?)) };
            let w_lqq = sc(&sl.d2coeff_dq2, &rr.coeff)?;
            let w_lqcn = sc(&sl.d2coeff_dqdcn, &rr.coeff)?;
            let w_lcncn = sc(&sl.d2coeff_dcn2, &rr.coeff)?;
            let w_rqq = sc(&rl.coeff, &sr.d2coeff_dq2)?;
            let w_rqcn = sc(&rl.coeff, &sr.d2coeff_dqdcn)?;
            let w_rcncn = sc(&rl.coeff, &sr.d2coeff_dcn2)?;
            let w_dql = sc(&rl.dcoeff_dq, &rr.coeff)?;
            let w_dcnl = sc(&rl.dcoeff_dcn, &rr.coeff)?;
            let w_dqr = sc(&rl.coeff, &rr.dcoeff_dq)?;
            let w_dcnr = sc(&rl.coeff, &rr.dcoeff_dcn)?;
            let w_ll = sc(&rl.dcoeff_dq, &rr.dcoeff_dq)?;
            let w_lc = sc(&rl.dcoeff_dq, &rr.dcoeff_dcn)?;
            let w_cl = sc(&rl.dcoeff_dcn, &rr.dcoeff_dq)?;
            let w_cc = sc(&rl.dcoeff_dcn, &rr.dcoeff_dcn)?;
            for a in 0..ndof {
                let (qia, cia, qja, cja) = (dq_dr[i][a], dcn_dr[i][a], dq_dr[j][a], dcn_dr[j][a]);
                for b in 0..ndof {
                    let (qib, cib, qjb, cjb) =
                        (dq_dr[i][b], dcn_dr[i][b], dq_dr[j][b], dcn_dr[j][b]);
                    let value = w_lqq * qia * qib
                        + w_lqcn * (qia * cib + cia * qib)
                        + w_lcncn * cia * cib
                        + w_rqq * qja * qjb
                        + w_rqcn * (qja * cjb + cja * qjb)
                        + w_rcncn * cja * cjb
                        + w_dql * d2q_dr[i][a][b]
                        + w_dcnl * d2cn_dr[i][a][b]
                        + w_dqr * d2q_dr[j][a][b]
                        + w_dcnr * d2cn_dr[j][a][b]
                        + w_ll * (qia * qjb + qib * qja)
                        + w_lc * (qia * cjb + qib * cja)
                        + w_cl * (cia * qjb + cib * qja)
                        + w_cc * (cia * cjb + cib * cja);
                    hessian[(a, b)] += value;
                }
            }
        }
    }
    Ok(hessian)
}

/// Frozen-density AES atomic-multipole component second derivatives
/// `d²μ_{I,c}/dR_a dR_b = Σ_{μ∈I,ν} P_μν ∂²⟨μ|(r−R_I)^p|ν⟩/∂R_a∂R_b` (`3N x 3N`)
/// for the atom `origin_atom = I` (multipole centered at its position
/// `origin = R_I`) and the Cartesian moment `power` of component `c` (dipole
/// `[1,0,0]`…, quadrupole `[2,0,0]`/`[1,1,0]`…). It is [`moment_second_derivative_contract_raw`]
/// contracted with the density **row-masked to atom `I`** (`W_μν = P_μν` for
/// `μ∈I`, else 0) — the moment analog of the frozen-density Mulliken charge second
/// derivative. Summed over `I` and the components with the AES multipole potential
/// as the adjoint, this is the `v·y_ab` part of the AES energy Hessian.
// The per-power route below is the gate reference of
// `aes_moment_second_contracted`; production reads the contracted pass, so a
// non-test build has no caller: that is what `not(test)` records.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_atomic_moment_second_derivatives(
    shells: &[ShellBasis],
    nat: usize,
    origin_atom: usize,
    origin: [f64; 3],
    power: [usize; 3],
    density: &Matrix,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
) -> Result<Matrix> {
    let nao = shells.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
    if density.nrows() != nao || density.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "AES moment Hessian density".to_string(),
            expected: format!("{nao}x{nao}"),
            actual: format!("{}x{}", density.nrows(), density.ncols()),
        });
    }
    // Row-mask the density to atom `origin_atom` (the multipole's bra rows).
    let mut masked = Matrix::zeros(nao, nao);
    for shell in shells {
        if shell.atom_index == origin_atom {
            for p in 0..shell.ao_count {
                let mu = shell.ao_offset + p;
                for nu in 0..nao {
                    masked[(mu, nu)] = density[(mu, nu)];
                }
            }
        }
    }
    moment_second_derivative_contract_raw(
        shells,
        nat,
        origin_atom,
        origin,
        power,
        dq_dr,
        dcn_dr,
        d2q_dr,
        d2cn_dr,
        &masked,
    )
}

/// Gather the per-atom AES atomic-multipole 1st and 2nd geometry derivatives for a
/// whole molecule, in the exact packed layout the AES frozen-density Hessian
/// assembler [`crate::hessian::frozen::aes_frozen_density_hessian`] consumes:
/// `(moment_first, moment_second)` with
/// - `moment_first[atom][component]`  = the length-`3N` vector `d y_{atom,component}/dR`,
/// - `moment_second[atom][component]` = the `3N x 3N` matrix `d2 y_{atom,component}/dR2`,
///
/// where `component` runs over the 10 packed descriptors in `aes_pack_moments` order
/// `[q, mu_x, mu_y, mu_z, Theta_xx, Theta_xy, Theta_yy, Theta_xz, Theta_yz, Theta_zz]`
/// (see [`AES_MOMENT_COMPONENTS`]). Each atom's multipoles are taken about that atom's
/// OWN position (the AES origin/gauge convention: the origin moves with `origin_atom`,
/// exactly as [`aes_atomic_moment_second_derivatives`] centers its contract on
/// `origin = atom_position`).
///
/// The second derivatives are built analytically from the frozen-density masked raw
/// moment contract [`aes_atomic_moment_second_derivatives`]. Let
/// `D2(p) = aes_atomic_moment_second_derivatives(.., power = p, ..)` be the `3N x 3N`
/// second derivative of `sum_{mu in atom, nu} P_{mu nu} <mu|(r - R_atom)^p|nu>`.
/// The production atomic multipoles (`build_aes_atomic_multipoles`) are:
/// - monopole  `q      = Z - population`, i.e. `-1 x` the `p = [0,0,0]` (overlap) sum,
/// - dipole    `mu_a   = -1 x` the `p = e_a` moment sum (`signed_weight = -partition`),
/// - quadrupole `Theta = 1.5 * M2 - 1/2 * trace(M2) * I` on the second-moment tensor
///   `M2_{rc} = -1 x` the `p = (r,c)` moment sum.
///
/// So EVERY component carries the same overall `-1` on its raw moment part, and the
/// traceless quadrupole is the linear combination
/// `Theta_second[r][c] = -( 1.5 * D2(p_rc) - 1/2 * delta_rc * (D2(x2) + D2(y2) + D2(z2)) )`.
/// This makes `moment_second` a self-contained descriptor 2nd-derivative gatherer.
///
/// The first derivatives are reshaped from the production AES first-derivative buffer
/// `moment_derivative_buffers` -- the EXACT `state.aes_atomic_multipole_derivatives`
/// (`Vec<AesMultipoleDerivative>` of length `3N`, indexed by Cartesian DOF; entry `dof`
/// holds `d y_{atom}/dR_dof` for every atom, already signed and made traceless by
/// `build_aes_atomic_multipoles_with_derivatives`). We transpose it from DOF-major to
/// the `[atom][component]` packed layout with `aes_pack_moments`. Using the converged
/// buffer keeps `moment_first` bit-consistent with production (no re-derivation).
///
/// CPSCF note: the SAME first-derivative descriptors reshaped here (`moment_first`) are
/// the inputs the AES CPSCF `K` needs for its `<= 2nd-order` q-mu / mu-mu / q-Theta
/// block -- this gatherer is the shared descriptor source for both the frozen-density
/// Hessian (`moment_second` here) and the density-response coupling (`moment_first`).
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_molecular_moment_derivatives(
    shells: &[ShellBasis],
    nat: usize,
    positions: &[[f64; 3]],
    density: &Matrix,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    moment_derivative_buffers: &[AesMultipoleDerivative],
) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Vec<Matrix>>)> {
    let ndof = 3 * nat;
    if positions.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES molecular moment derivatives positions".to_string(),
            expected: format!("{nat} atom positions"),
            actual: format!("{} atom positions", positions.len()),
        });
    }
    if moment_derivative_buffers.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "AES molecular moment derivatives first-derivative buffer".to_string(),
            expected: format!("{ndof} DOF-indexed derivative buffers"),
            actual: format!("{} derivative buffers", moment_derivative_buffers.len()),
        });
    }

    // ---- moment_first: reshape the production DOF-major buffer to [atom][component]. ----
    // moment_first[atom][component][dof] = pack(buffer[dof])[atom][component].
    let mut moment_first: Vec<Vec<Vec<f64>>> =
        vec![vec![vec![0.0; ndof]; AES_MOMENT_COMPONENTS]; nat];
    for (dof, buffer) in moment_derivative_buffers.iter().enumerate() {
        for (name, len) in [
            ("charges", buffer.charges.len()),
            ("dipoles", buffer.dipoles.len()),
            ("quadrupoles", buffer.quadrupoles.len()),
        ] {
            if len != nat {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("AES first-derivative buffer {name} at dof {dof}"),
                    expected: format!("{nat} atom entries"),
                    actual: format!("{len} entries"),
                });
            }
        }
        for atom in 0..nat {
            let packed = aes_pack_component_vector(
                buffer.charges[atom],
                buffer.dipoles[atom],
                buffer.quadrupoles[atom],
            );
            for (component, value) in packed.iter().enumerate() {
                moment_first[atom][component][dof] = *value;
            }
        }
    }

    // ---- moment_second: analytic frozen-density masked raw-moment contract. ----
    let d2 = |atom: usize, origin: [f64; 3], power: [usize; 3]| -> Result<Matrix> {
        aes_atomic_moment_second_derivatives(
            shells, nat, atom, origin, power, density, dq_dr, dcn_dr, d2q_dr, d2cn_dr,
        )
    };
    let mut moment_second: Vec<Vec<Matrix>> = Vec::with_capacity(nat);
    for atom in 0..nat {
        let origin = positions[atom];
        let mut per_atom: Vec<Matrix> = Vec::with_capacity(AES_MOMENT_COMPONENTS);

        // Component 0: monopole q = Z - population = -1 x D2([0,0,0]).
        per_atom.push(d2(atom, origin, [0, 0, 0])?.scaled(-1.0));

        // Components 1..=3: dipole mu_a = -1 x D2(e_a).
        for axis in 0..3 {
            let mut power = [0usize; 3];
            power[axis] = 1;
            per_atom.push(d2(atom, origin, power)?.scaled(-1.0));
        }

        // Components 4..=9: traceless quadrupole
        // Theta[r][c] = -( 1.5 D2(p_rc) - 1/2 delta_rc (D2(x2)+D2(y2)+D2(z2)) ).
        // The three diagonal powers are evaluated once and reused for both the
        // trace and their theta: same deterministic inputs, same matrices, so
        // this deletes a third of the pair-integral work bit for bit.
        let diagonal = [
            d2(atom, origin, [2, 0, 0])?,
            d2(atom, origin, [0, 2, 0])?,
            d2(atom, origin, [0, 0, 2])?,
        ];
        let trace_second = {
            let mut acc = Matrix::zeros(ndof, ndof);
            for block in &diagonal {
                acc.add_scaled_assign(block, 1.0)?;
            }
            acc
        };
        for (k, power) in AES_QUAD_POWERS.iter().enumerate() {
            let (row, col) = AES_QUAD_ROWCOL[k];
            let mut theta = if row == col {
                diagonal[row].scaled(1.5)
            } else {
                d2(atom, origin, *power)?.scaled(1.5)
            };
            if row == col {
                theta = theta.sub(&trace_second.scaled(0.5))?;
            }
            per_atom.push(theta.scaled(-1.0));
        }

        moment_second.push(per_atom);
    }

    Ok((moment_first, moment_second))
}

/// Pack one atom's `(q, mu, Theta)` into the 10-component AES descriptor vector in the
/// order [`crate::hessian::frozen::aes_frozen_density_hessian`] (`aes_pack_moments`)
/// consumes: `[q, mu_x, mu_y, mu_z, Theta_xx, Theta_xy, Theta_yy, Theta_xz, Theta_yz,
/// Theta_zz]` -- the symmetric quadrupole upper triangle. Kept local to this module so
/// the gatherer stays self-contained; it mirrors the assembler's packing exactly (the
/// finite-difference test guards the order against a wrong permutation).
fn aes_pack_component_vector(
    q: f64,
    mu: [f64; 3],
    theta: [[f64; 3]; 3],
) -> [f64; AES_MOMENT_COMPONENTS] {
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

/// One-call **AES atomic-multipole frozen-density Hessian** (`3N x 3N`): gathers the
/// molecular moment 1st/2nd geometry derivatives and feeds them, together with the
/// converged atomic multipoles, straight into the AES frozen-density assembler
/// [`crate::hessian::frozen::aes_frozen_density_hessian`]. This is the single entry
/// point the top-level `frozen_density_hessian` (src/hessian/frozen_total.rs) can wire
/// with one call. Its arguments map to that call site as follows:
/// - `shells` / `nat`: `context.shells()` / `context.nat()` of the shared
///   `RawOverlapHessianContext` (built with `need_hessian`, so the moment CC channel's
///   `second_response` is present);
/// - `positions`: `molecule.atoms().map(|a| a.position)`;
/// - `density`: the converged total density `state.density`;
/// - `dq_dr` / `dcn_dr` / `d2q_dr` / `d2cn_dr`: the **q-vSZP basis** charge/CN geometry
///   derivatives (`[atom][3N]` first, `[atom][3N][3N]` second), CONSISTENT with the
///   basis `shells` were built from -- i.e. the SAME drivers `RawOverlapHessianContext`
///   uses internally (`eeqbc2025_basis_charge_derivatives` /
///   `eeqbc2025_basis_charge_second_derivatives_analytic_with_shifts` for the charge;
///   the q-vSZP
///   basis-CN first derivative + `qvszp_basis_coordination_atom_hessian` for the CN).
///   NOTE: these are the basis-coefficient-response drivers the AES moment integrals
///   need (`shell.response.dcoeff_dq/dcoeff_dcn`), NOT the Mulliken-atomic-charge / erf-CN
///   drivers `gather_frozen_density_derivatives` returns for the classical terms. The
///   caller must build/pass the basis drivers (the overlap context keeps them private).
/// - `multipoles` / `moment_derivative_buffers`: `state.aes_atomic_multipoles` and
///   `state.aes_atomic_multipole_derivatives`, passed as `Option` and guarded here.
///
/// Missing-buffer policy (mirrors the other terms in `frozen_total`): if either AES
/// state buffer is absent (AES not included, or derivative buffers not requested), the
/// AES contribution is zero -- this returns a `3N x 3N` zero matrix rather than erroring,
/// so the caller can add it unconditionally and simply record AES as "not wired".
///
/// Memory: the moment 2nd derivatives are materialized as `nat * 10` matrices of
/// `3N x 3N` = **O(nat^3)** before assembly (see [`aes_molecular_moment_derivatives`]).
/// For large systems prefer [`aes_molecular_frozen_density_hessian_streaming`], which
/// holds only one atom's 10 matrices at a time.
///
/// CPSCF note: `moment_derivative_buffers` are the same first-derivative descriptors the
/// AES CPSCF `K` block consumes; this frozen-density path and the density-response path
/// share that one gathered source.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_molecular_frozen_density_hessian(
    shells: &[ShellBasis],
    nat: usize,
    positions: &[[f64; 3]],
    density: &Matrix,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    multipoles: Option<&AesAtomicMultipoles>,
    moment_derivative_buffers: Option<&[AesMultipoleDerivative]>,
    step: f64,
) -> Result<Matrix> {
    let ndof = 3 * nat;
    // Guard the AES state buffers: absent => zero AES contribution (skip like the
    // other frozen_total terms do for missing state buffers).
    let (multipoles, buffers) = match (multipoles, moment_derivative_buffers) {
        (Some(multipoles), Some(buffers)) => (multipoles, buffers),
        _ => return Ok(Matrix::zeros(ndof, ndof)),
    };

    let (moment_first, moment_second) = aes_molecular_moment_derivatives(
        shells, nat, positions, density, dq_dr, dcn_dr, d2q_dr, d2cn_dr, buffers,
    )?;

    crate::hessian::frozen::aes_frozen_density_hessian(
        positions,
        multipoles,
        &moment_first,
        &moment_second,
        step,
    )
}

/// Streaming AES atomic-multipole frozen-density Hessian (`3N x 3N`): identical result
/// to [`aes_molecular_frozen_density_hessian`] but **without materializing all
/// `nat * 10`** moment 2nd-derivative matrices at once. The AES pair energy is
/// separable per atom pair, so the `v * d2y` (moment-2nd-derivative) part of the
/// Hessian is a per-atom-component contraction: for each atom `I` we build only its
/// 10 component matrices `d2 y_{I,k}` (via [`aes_atomic_moment_second_derivatives`]),
/// contract them with the AES potential adjoint `v_{I,k} = dE/dy_{I,k}`, and drop them
/// before moving to the next atom. Peak extra memory is thus **10** `3N x 3N` matrices
/// (O(nat^2) each) instead of `nat * 10` (O(nat^3) total).
///
/// The remaining three AES Hessian pieces (the moments-frozen geometry `rvec-rvec`
/// block, the mixed geometry-moment `rvec-y` block, and the kernel `y-y` block) do NOT
/// involve any `d2y` -- they only need the multipoles and the moment FIRST derivatives
/// `moment_first` (O(nat^2) total) -- so they are delegated to the existing assembler
/// with a **zeroed** `moment_second` (its `v * d2y` contribution then vanishes and is
/// supplied here by the streamed per-atom contraction instead). This keeps a single
/// source of truth for the pair kernels while bounding memory.
///
/// The potential adjoint `v_{I,k}` is obtained the same way the assembler forms its own
/// `d2y` gradient: a central finite difference of the TOTAL AES energy in the packed
/// component `y_{I,k}` (reusing the exact production pair energy through
/// [`crate::formula::aes_atomic_multipole_energy`]). Because the AES energy is a pure sum
/// of pair energies, `dE_total/dy_{I,k} = sum over pairs touching I of dE_pair/dy_{I,k}`,
/// which is exactly what the assembler accumulates against the (shared) `d2 y_{I,k}` --
/// so this reproduces the assembler's `v*d2y` term with every damping channel included
/// and no re-derivation. Arguments and the missing-buffer policy match
/// [`aes_molecular_frozen_density_hessian`].
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_molecular_frozen_density_hessian_streaming(
    shells: &[ShellBasis],
    nat: usize,
    positions: &[[f64; 3]],
    density: &Matrix,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    multipoles: Option<&AesAtomicMultipoles>,
    moment_derivative_buffers: Option<&[AesMultipoleDerivative]>,
    step: f64,
) -> Result<Matrix> {
    let ndof = 3 * nat;
    let (multipoles, buffers) = match (multipoles, moment_derivative_buffers) {
        (Some(multipoles), Some(buffers)) => (multipoles, buffers),
        _ => return Ok(Matrix::zeros(ndof, ndof)),
    };
    if positions.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "AES streaming frozen-density Hessian positions".to_string(),
            expected: format!("{nat} atom positions"),
            actual: format!("{} atom positions", positions.len()),
        });
    }
    if buffers.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "AES streaming frozen-density Hessian first-derivative buffer".to_string(),
            expected: format!("{ndof} DOF-indexed derivative buffers"),
            actual: format!("{} derivative buffers", buffers.len()),
        });
    }

    // moment_first only (the non-d2y pieces); moment_second is streamed below.
    let (moment_first, _discard) = aes_molecular_moment_derivatives(
        shells, nat, positions, density, dq_dr, dcn_dr, d2q_dr, d2cn_dr, buffers,
    )?;

    // Piece 1-3 (geometry, mixed, kernel): reuse the assembler with a zeroed
    // moment_second so ONLY its v*d2y term is suppressed here.
    let zero_second: Vec<Vec<Matrix>> = (0..nat)
        .map(|_| {
            (0..AES_MOMENT_COMPONENTS)
                .map(|_| Matrix::zeros(ndof, ndof))
                .collect()
        })
        .collect();
    let mut hessian = crate::hessian::frozen::aes_frozen_density_hessian(
        positions,
        multipoles,
        &moment_first,
        &zero_second,
        step,
    )?;

    // Piece 4 (v*d2y): per atom, build ONLY its 10 component 2nd-derivative matrices
    // and contract with the AES potential adjoint v_{I,k}. Peak extra memory = 10
    // matrices at a time (plus the trace-term buffer), never nat*10.
    let adjoint = aes_component_potential_adjoint(positions, multipoles, step)?;
    for atom in 0..nat {
        let origin = positions[atom];
        let components = aes_atom_component_second_derivatives(
            shells, nat, atom, origin, density, dq_dr, dcn_dr, d2q_dr, d2cn_dr,
        )?;
        for (k, second) in components.iter().enumerate() {
            let v = adjoint[atom][k];
            if v == 0.0 {
                continue;
            }
            hessian.add_scaled_assign(second, v)?;
        }
    }
    hessian.symmetrize();
    Ok(hessian)
}

/// Build the 10 packed AES component 2nd-derivative matrices `d2 y_{atom,k}/dR2` for a
/// SINGLE atom (the per-atom slice of [`aes_molecular_moment_derivatives`]'s
/// `moment_second`): monopole `-D2([0,0,0])`, dipole `-D2(e_a)`, and the traceless
/// quadrupole `-( 1.5 D2(p_rc) - 1/2 delta_rc (D2(x2)+D2(y2)+D2(z2)) )`. Returned in the
/// `aes_pack_moments` component order. Used by the streaming assembler so only one
/// atom's 10 matrices exist at a time. Drivers are the q-vSZP basis charge/CN
/// derivatives (same convention as [`aes_atomic_moment_second_derivatives`]).
// The per-power route below is the gate reference of
// `aes_moment_second_contracted`; production reads the contracted pass, so a
// non-test build has no caller: that is what `not(test)` records.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_atom_component_second_derivatives(
    shells: &[ShellBasis],
    nat: usize,
    atom: usize,
    origin: [f64; 3],
    density: &Matrix,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
) -> Result<Vec<Matrix>> {
    let ndof = 3 * nat;
    let d2 = |power: [usize; 3]| -> Result<Matrix> {
        aes_atomic_moment_second_derivatives(
            shells, nat, atom, origin, power, density, dq_dr, dcn_dr, d2q_dr, d2cn_dr,
        )
    };
    let mut out: Vec<Matrix> = Vec::with_capacity(AES_MOMENT_COMPONENTS);
    out.push(d2([0, 0, 0])?.scaled(-1.0));
    for axis in 0..3 {
        let mut power = [0usize; 3];
        power[axis] = 1;
        out.push(d2(power)?.scaled(-1.0));
    }
    // The three diagonal powers are evaluated once and reused for both the
    // trace and their theta (same deterministic inputs, same matrices).
    let diagonal = [d2([2, 0, 0])?, d2([0, 2, 0])?, d2([0, 0, 2])?];
    let trace_second = {
        let mut acc = Matrix::zeros(ndof, ndof);
        for block in &diagonal {
            acc.add_scaled_assign(block, 1.0)?;
        }
        acc
    };
    for (k, power) in AES_QUAD_POWERS.iter().enumerate() {
        let (row, col) = AES_QUAD_ROWCOL[k];
        let mut theta = if row == col {
            diagonal[row].scaled(1.5)
        } else {
            d2(*power)?.scaled(1.5)
        };
        if row == col {
            theta = theta.sub(&trace_second.scaled(0.5))?;
        }
        out.push(theta.scaled(-1.0));
    }
    Ok(out)
}

/// The Cartesian moment powers that carry `Σ_k v_k d²y_{I,k}` for one atom's
/// potential adjoint `v`: [`aes_atom_component_second_derivatives`] builds
/// the monopole as `−D2(0)`, the dipole as `−D2(e_a)` and the traceless
/// quadrupole as `−(1.5 D2(p_rc) − ½ δ_rc Σ_d D2(p_dd))`, so the contraction is
/// `Σ_p w_p D2(p)` over the ten powers with `w_0 = −v_0`, `w_{e_a} = −v_{1+a}`,
/// `w_{p_rc} = −1.5 v_rc` off the diagonal and `−1.5 v_dd + ½ Σ_d v_dd` on it.
pub(crate) fn aes_component_power_weights(
    adjoint: &[f64; AES_MOMENT_COMPONENTS],
) -> [([usize; 3], f64); AES_MOMENT_COMPONENTS] {
    let diagonal_sum: f64 = AES_QUAD_ROWCOL
        .iter()
        .enumerate()
        .filter(|(_, (row, col))| row == col)
        .map(|(k, _)| adjoint[4 + k])
        .sum();
    let mut weights = [([0usize; 3], 0.0f64); AES_MOMENT_COMPONENTS];
    weights[0] = ([0, 0, 0], -adjoint[0]);
    for axis in 0..3 {
        let mut power = [0usize; 3];
        power[axis] = 1;
        weights[1 + axis] = (power, -adjoint[1 + axis]);
    }
    for (k, power) in AES_QUAD_POWERS.iter().enumerate() {
        let (row, col) = AES_QUAD_ROWCOL[k];
        let trace = if row == col { 0.5 * diagonal_sum } else { 0.0 };
        weights[4 + k] = (*power, -1.5 * adjoint[4 + k] + trace);
    }
    weights
}

/// One atom's share of [`aes_moment_second_contracted`], as sparse updates
/// folded in atom order afterwards (so the result does not depend on how the
/// atoms were scheduled).
#[derive(Default)]
struct MomentSecondTerms {
    /// `(j, c)`: the position block `c = Σ W ∂²⟨μ|Ω|ν⟩/∂B∂B` of a pair on
    /// atoms `(i, j)`, entering `(i,i)`, `(j,j)` with `+` and `(i,j)`, `(j,i)`
    /// with `−`.
    position: Vec<(usize, [[f64; 3]; 3])>,
    /// `(dof, driver, value)`: position × driver-coefficient updates of `K`.
    mixed: Vec<(usize, usize, f64)>,
    /// `(m, n, value)`: updates of the driver quadratic form `G`.
    quadratic: Vec<(usize, usize, f64)>,
    /// `(atom, value)`: the weights of `d²q_atom` and `d²CN_atom`.
    charge_second: Vec<(usize, f64)>,
    cn_second: Vec<(usize, f64)>,
}

/// The `v·y_ab` term of the analytic frozen AES Hessian — every atom and all
/// ten packed components — in ONE pass per shell pair: `Σ_I Σ_k v_{I,k}
/// d²y_{I,k}` equals the contraction of the density rows of atom `I` with the
/// second derivative of `⟨μ|Ω_I|ν⟩`, `Ω_I = Σ_p w_{I,p} (r − R_I)^p`
/// ([`aes_component_power_weights`]). The same three channels as
/// [`moment_second_derivative_contract_raw`], restructured:
///
/// * The origin sits on the bra atom, so a pair's integral depends on
///   `R_j − R_I` only: its position second derivatives are `±∂²/∂B∂B` and
///   its position legs `±∂/∂B`, and a same-atom pair has none
///   ([`crate::formula::overlap::left_origin_moment_contractions`]).
/// * The coefficient (CC) channel is a quadratic form in the drivers
///   `U = [dq_basis/dR; dCN_basis/dR]` plus the driver second derivatives, so
///   the pairs only accumulate its `2nat × 2nat` matrix `G` and the weights of
///   `d²q`, `d²CN`; the `3N × 3N` result is `Uᵀ G U + Σ β d²` once, instead of a
///   dense `3N × 3N` update per shell pair. The position × coefficient (PC)
///   channel likewise accumulates `K` (`3N × 2nat`) and adds `K U + (K U)ᵀ`.
///
/// The value equals the per-component route up to summation order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_moment_second_contracted(
    shells: &[ShellBasis],
    positions: &[[f64; 3]],
    density: &Matrix,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    adjoint: &[[f64; AES_MOMENT_COMPONENTS]],
) -> Result<Matrix> {
    let nat = positions.len();
    let ndof = 3 * nat;
    if adjoint.len() != nat || dq_dr.len() != nat || dcn_dr.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "contracted AES moment second derivatives".to_string(),
            expected: format!("{nat} atoms in the adjoint and the drivers"),
            actual: format!(
                "adjoint {}, dq_dr {}, dcn_dr {}",
                adjoint.len(),
                dq_dr.len(),
                dcn_dr.len()
            ),
        });
    }
    let centred = |shell: &ShellBasis| shell.center == positions[shell.atom_index];
    if !crate::integrals::image_folds::general_route_requested() && shells.iter().all(centred) {
        let operators: Vec<_> = adjoint
            .iter()
            .map(|adjoint| aes_component_power_weights(adjoint).to_vec())
            .collect();
        let drivers = CoefficientDrivers {
            charge: dq_dr,
            coordination: dcn_dr,
            charge_second: d2q_dr,
            coordination_second: d2cn_dr,
        };
        let home = |left: &ShellBasis, right: &ShellBasis| {
            vec![std::array::from_fn(|axis| left.center[axis] - right.center[axis])]
        };
        if let Some(hessian) =
            moment_second_derivatives(shells, nat, density, &operators, drivers, home)?
        {
            return Ok(hessian);
        }
    }
    let max_l = shells.iter().map(|s| s.angular_momentum).max().unwrap_or(0);
    let transforms = (0..=max_l)
        .map(crate::formula::diatomic::cartesian_to_spherical_transform)
        .collect::<Result<Vec<Matrix>>>()?;
    let need = || {
        GxtbError::InvalidInput(
            "moment Hessian requires shells built with need_hessian".to_string(),
        )
    };
    let terms = (0..nat)
        .into_par_iter()
        .map(|atom| -> Result<MomentSecondTerms> {
            let mut terms = MomentSecondTerms::default();
            if adjoint[atom].iter().all(|&v| v == 0.0) {
                return Ok(terms);
            }
            let powers = aes_component_power_weights(&adjoint[atom]);
            for left in shells.iter().filter(|shell| shell.atom_index == atom) {
                if left.center != positions[atom] {
                    return Err(GxtbError::InvalidInput(format!(
                        "contracted AES moment second derivatives: a shell of atom {atom} is \
                         not centred on the atom (origin-on-bra identity would not hold)"
                    )));
                }
                let sl = left.second_response.as_ref().ok_or_else(need)?;
                let rl = &left.response;
                let t_left = &transforms[left.angular_momentum];
                for right in shells {
                    let (i, j) = (atom, right.atom_index);
                    let mut w_sph = Matrix::zeros(left.ao_count, right.ao_count);
                    let mut any = false;
                    for p in 0..left.ao_count {
                        for q in 0..right.ao_count {
                            let value = density[(left.ao_offset + p, right.ao_offset + q)];
                            w_sph[(p, q)] = value;
                            any |= value != 0.0;
                        }
                    }
                    if !any {
                        continue;
                    }
                    // Σ W_sph ∘ (Tᴸᵀ C Tᴿ) = Σ (Tᴸ W_sph Tᴿᵀ) ∘ C.
                    let t_right = &transforms[right.angular_momentum];
                    let w_cart = t_left.mul(&w_sph)?.mul(&t_right.transpose())?;
                    let sr = right.second_response.as_ref().ok_or_else(need)?;
                    let rr = &right.response;
                    let value_sets: [(&[f64], &[f64]); 14] = [
                        (&sl.d2coeff_dq2, &rr.coeff),
                        (&sl.d2coeff_dqdcn, &rr.coeff),
                        (&sl.d2coeff_dcn2, &rr.coeff),
                        (&rl.coeff, &sr.d2coeff_dq2),
                        (&rl.coeff, &sr.d2coeff_dqdcn),
                        (&rl.coeff, &sr.d2coeff_dcn2),
                        (&rl.dcoeff_dq, &rr.coeff),
                        (&rl.dcoeff_dcn, &rr.coeff),
                        (&rl.coeff, &rr.dcoeff_dq),
                        (&rl.coeff, &rr.dcoeff_dcn),
                        (&rl.dcoeff_dq, &rr.dcoeff_dq),
                        (&rl.dcoeff_dq, &rr.dcoeff_dcn),
                        (&rl.dcoeff_dcn, &rr.dcoeff_dq),
                        (&rl.dcoeff_dcn, &rr.dcoeff_dcn),
                    ];
                    // (set, driver atom, driver column: 0 = q, 1 = CN).
                    let gradient_sets: [(&[f64], &[f64]); 4] = [
                        (&rl.dcoeff_dq, &rr.coeff),
                        (&rl.dcoeff_dcn, &rr.coeff),
                        (&rl.coeff, &rr.dcoeff_dq),
                        (&rl.coeff, &rr.dcoeff_dcn),
                    ];
                    let gradient_drivers = [(i, 0usize), (i, 1), (j, 0), (j, 1)];
                    let moving = i != j;
                    let contraction = crate::formula::overlap::left_origin_moment_contractions(
                        (left.angular_momentum, left.center, &left.exponents),
                        (right.angular_momentum, right.center, &right.exponents),
                        &powers,
                        w_cart.data(),
                        &value_sets,
                        if moving { &gradient_sets[..] } else { &[] },
                        (&left.coefficients, &right.coefficients),
                    )?;
                    if moving {
                        terms.position.push((j, contraction.hessian));
                        for (gradient, &(driver_atom, column)) in
                            contraction.gradients.iter().zip(&gradient_drivers)
                        {
                            let driver = 2 * driver_atom + column;
                            for axis in 0..3 {
                                terms.mixed.push((3 * i + axis, driver, -gradient[axis]));
                                terms.mixed.push((3 * j + axis, driver, gradient[axis]));
                            }
                        }
                    }
                    let [
                        w_lqq,
                        w_lqcn,
                        w_lcncn,
                        w_rqq,
                        w_rqcn,
                        w_rcncn,
                        w_dql,
                        w_dcnl,
                        w_dqr,
                        w_dcnr,
                        w_ll,
                        w_lc,
                        w_cl,
                        w_cc,
                    ]: [f64; 14] = contraction.values.as_slice().try_into().map_err(|_| {
                        GxtbError::InvalidInput(
                            "contracted AES moment second derivatives: fourteen value sets expected"
                                .to_string(),
                        )
                    })?;
                    let (iq, ic, jq, jc) = (2 * i, 2 * i + 1, 2 * j, 2 * j + 1);
                    let quadratic = &mut terms.quadratic;
                    quadratic.push((iq, iq, w_lqq));
                    quadratic.push((iq, ic, w_lqcn));
                    quadratic.push((ic, iq, w_lqcn));
                    quadratic.push((ic, ic, w_lcncn));
                    quadratic.push((jq, jq, w_rqq));
                    quadratic.push((jq, jc, w_rqcn));
                    quadratic.push((jc, jq, w_rqcn));
                    quadratic.push((jc, jc, w_rcncn));
                    for (m, n, value) in [
                        (iq, jq, w_ll),
                        (iq, jc, w_lc),
                        (ic, jq, w_cl),
                        (ic, jc, w_cc),
                    ] {
                        quadratic.push((m, n, value));
                        quadratic.push((n, m, value));
                    }
                    terms.charge_second.push((i, w_dql));
                    terms.cn_second.push((i, w_dcnl));
                    terms.charge_second.push((j, w_dqr));
                    terms.cn_second.push((j, w_dcnr));
                }
            }
            Ok(terms)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut hessian = Matrix::zeros(ndof, ndof);
    let mut mixed = Matrix::zeros(ndof, 2 * nat);
    let mut quadratic = Matrix::zeros(2 * nat, 2 * nat);
    let mut charge_second = vec![0.0f64; nat];
    let mut cn_second = vec![0.0f64; nat];
    for (atom, terms) in terms.iter().enumerate() {
        for &(j, block) in &terms.position {
            for a in 0..3 {
                for b in 0..3 {
                    let c = block[a][b];
                    hessian[(3 * atom + a, 3 * atom + b)] += c;
                    hessian[(3 * j + a, 3 * j + b)] += c;
                    hessian[(3 * atom + a, 3 * j + b)] -= c;
                    hessian[(3 * j + b, 3 * atom + a)] -= c;
                }
            }
        }
        for &(row, column, value) in &terms.mixed {
            mixed[(row, column)] += value;
        }
        for &(m, n, value) in &terms.quadratic {
            quadratic[(m, n)] += value;
        }
        for &(a, value) in &terms.charge_second {
            charge_second[a] += value;
        }
        for &(a, value) in &terms.cn_second {
            cn_second[a] += value;
        }
    }
    let mut drivers = Matrix::zeros(2 * nat, ndof);
    for atom in 0..nat {
        for dof in 0..ndof {
            drivers[(2 * atom, dof)] = dq_dr[atom][dof];
            drivers[(2 * atom + 1, dof)] = dcn_dr[atom][dof];
        }
    }
    let position_coefficient = mixed.mul(&drivers)?;
    hessian.add_assign(&position_coefficient)?;
    hessian.add_assign(&position_coefficient.transpose())?;
    hessian.add_assign(&drivers.transpose().mul(&quadratic.mul(&drivers)?)?)?;
    for atom in 0..nat {
        for (weight, second) in [
            (charge_second[atom], &d2q_dr[atom]),
            (cn_second[atom], &d2cn_dr[atom]),
        ] {
            if weight == 0.0 {
                continue;
            }
            for (a, row) in second.iter().enumerate() {
                for (b, value) in row.iter().enumerate() {
                    hessian[(a, b)] += weight * value;
                }
            }
        }
    }
    Ok(hessian)
}

/// The AES potential adjoint `v_{I,k} = dE/dy_{I,k}` for every atom `I` and packed
/// component `k` (length `10` per atom, `[atom][10]`), by central finite difference of
/// the total AES energy [`crate::formula::aes_atomic_multipole_energy`] in each packed
/// component. This is exactly the gradient the assembler forms internally for its
/// `v*d2y` term, exposed so the streaming path can contract it against per-atom 2nd
/// derivatives without materializing all `nat*10` matrices.
fn aes_component_potential_adjoint(
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    step: f64,
) -> Result<Vec<[f64; AES_MOMENT_COMPONENTS]>> {
    let nat = positions.len();
    // Pack the base multipoles into per-atom component vectors we can perturb.
    let mut base: Vec<[f64; AES_MOMENT_COMPONENTS]> = Vec::with_capacity(nat);
    for atom in 0..nat {
        base.push(aes_pack_component_vector(
            multipoles.charges[atom],
            multipoles.dipoles[atom],
            multipoles.quadrupoles[atom],
        ));
    }
    // Evaluate the total AES energy with atom I's component vectors replaced by `comp`.
    let energy_with = |atom: usize, comp: &[f64; AES_MOMENT_COMPONENTS]| -> f64 {
        let mut charges = multipoles.charges.clone();
        let mut dipoles = multipoles.dipoles.clone();
        let mut quadrupoles = multipoles.quadrupoles.clone();
        charges[atom] = comp[0];
        dipoles[atom] = [comp[1], comp[2], comp[3]];
        quadrupoles[atom] = [
            [comp[4], comp[5], comp[7]],
            [comp[5], comp[6], comp[8]],
            [comp[7], comp[8], comp[9]],
        ];
        let perturbed = AesAtomicMultipoles {
            charges,
            dipoles,
            quadrupoles,
            damping: multipoles.damping,
            radii: multipoles.radii.clone(),
            pair_radii: multipoles.pair_radii.clone(),
            dipole_kernel_scale: multipoles.dipole_kernel_scale.clone(),
        };
        crate::formula::aes_atomic_multipole_energy(positions, &perturbed)
    };
    let mut adjoint = vec![[0.0f64; AES_MOMENT_COMPONENTS]; nat];
    for atom in 0..nat {
        for k in 0..AES_MOMENT_COMPONENTS {
            let mut plus = base[atom];
            plus[k] += step;
            let mut minus = base[atom];
            minus[k] -= step;
            adjoint[atom][k] =
                (energy_with(atom, &plus) - energy_with(atom, &minus)) / (2.0 * step);
        }
    }
    Ok(adjoint)
}

/// Contracts the CC (both-coefficient, frozen-position) channel of the moment-block
/// second derivative with an adjoint `W`, returning the `3N x 3N`
/// `H_ab = Σ_μν W̄_μν (∂²⟨μ|(r−O)^p|ν⟩/∂R_a∂R_b)_CC` (`W̄ = ½(W+Wᵀ)`), for a fixed
/// moment `origin` and `power`. Uses the same response-linearity factoring as the
/// overlap CC channel: per pair, 14 fixed contracted scalars (`W̄`-weighted moment
/// blocks with substituted coefficient vectors), and each coordinate pair `(a,b)`
/// is a scalar combination of the drivers `σq/σcn` and their second derivatives.
/// Requires shells built with `need_hessian` (so `second_response` is present).
// The full AES atomic-multipole Hessian assembly in this module is built, but it
// is itself gate-only, so nothing in a non-test build reaches this channel: its
// readers are this file's gates, which is what `not(test)` records.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moment_cc_second_derivative_contract(
    shells: &[ShellBasis],
    nat: usize,
    origin: [f64; 3],
    power: [usize; 3],
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
    weight: &Matrix,
) -> Result<Matrix> {
    let ndof = 3 * nat;
    let mut hessian = Matrix::zeros(ndof, ndof);
    // Spherical moment block for substituted coefficient vectors (fixed O, power).
    let spherical =
        |left: &ShellBasis, cl: &[f64], right: &ShellBasis, cr: &[f64]| -> Result<Matrix> {
            let cart = cartesian_moment_block(
                &left.cartesian_functions(cl),
                &right.cartesian_functions(cr),
                origin,
                power,
            )?;
            spherical_overlap_from_cartesian(&cart, left.angular_momentum, right.angular_momentum)
        };
    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            let (i, j) = (left.atom_index, right.atom_index);
            let need = || {
                GxtbError::InvalidInput(
                    "moment CC Hessian requires shells built with need_hessian".to_string(),
                )
            };
            let sl = left.second_response.as_ref().ok_or_else(need)?;
            let sr = right.second_response.as_ref().ok_or_else(need)?;
            let (rl, rr) = (&left.response, &right.response);
            let (ol, or, nl, nr) = (
                left.ao_offset,
                right.ao_offset,
                left.ao_count,
                right.ao_count,
            );
            let contract = |blk: &Matrix| -> f64 {
                let mut s = 0.0;
                for p in 0..nl {
                    for q in 0..nr {
                        let w = 0.5 * (weight[(ol + p, or + q)] + weight[(or + q, ol + p)]);
                        s += w * blk[(p, q)];
                    }
                }
                s
            };
            let factor = if left_index == right_index { 1.0 } else { 2.0 };
            let sc = |cl: &[f64], cr: &[f64]| -> Result<f64> {
                Ok(factor * contract(&spherical(left, cl, right, cr)?))
            };
            let w_lqq = sc(&sl.d2coeff_dq2, &rr.coeff)?;
            let w_lqcn = sc(&sl.d2coeff_dqdcn, &rr.coeff)?;
            let w_lcncn = sc(&sl.d2coeff_dcn2, &rr.coeff)?;
            let w_rqq = sc(&rl.coeff, &sr.d2coeff_dq2)?;
            let w_rqcn = sc(&rl.coeff, &sr.d2coeff_dqdcn)?;
            let w_rcncn = sc(&rl.coeff, &sr.d2coeff_dcn2)?;
            let w_dql = sc(&rl.dcoeff_dq, &rr.coeff)?;
            let w_dcnl = sc(&rl.dcoeff_dcn, &rr.coeff)?;
            let w_dqr = sc(&rl.coeff, &rr.dcoeff_dq)?;
            let w_dcnr = sc(&rl.coeff, &rr.dcoeff_dcn)?;
            let w_ll = sc(&rl.dcoeff_dq, &rr.dcoeff_dq)?;
            let w_lc = sc(&rl.dcoeff_dq, &rr.dcoeff_dcn)?;
            let w_cl = sc(&rl.dcoeff_dcn, &rr.dcoeff_dq)?;
            let w_cc = sc(&rl.dcoeff_dcn, &rr.dcoeff_dcn)?;
            for a in 0..ndof {
                let (qia, cia, qja, cja) = (dq_dr[i][a], dcn_dr[i][a], dq_dr[j][a], dcn_dr[j][a]);
                for b in 0..ndof {
                    let (qib, cib, qjb, cjb) =
                        (dq_dr[i][b], dcn_dr[i][b], dq_dr[j][b], dcn_dr[j][b]);
                    let value = w_lqq * qia * qib
                        + w_lqcn * (qia * cib + cia * qib)
                        + w_lcncn * cia * cib
                        + w_rqq * qja * qjb
                        + w_rqcn * (qja * cjb + cja * qjb)
                        + w_rcncn * cja * cjb
                        + w_dql * d2q_dr[i][a][b]
                        + w_dcnl * d2cn_dr[i][a][b]
                        + w_dqr * d2q_dr[j][a][b]
                        + w_dcnr * d2cn_dr[j][a][b]
                        + w_ll * (qia * qjb + qib * qja)
                        + w_lc * (qia * cjb + qib * cja)
                        + w_cl * (cia * qjb + cib * qja)
                        + w_cc * (cia * cjb + cib * cja);
                    hessian[(a, b)] += value;
                }
            }
        }
    }
    Ok(hessian)
}

/// **FULLY-ANALYTIC frozen-density AES Hessian** -- the production replacement
/// for the row-FD block (`frozen_aes_row`, kept as the gate reference):
///
/// 1. moment FIRST derivatives from the PRODUCTION state buffer
///    (`state.aes_atomic_multipole_derivatives` -- every channel, including
///    the frozen-P Mulliken charge response; this sidesteps the historical
///    basis-vs-Mulliken q-driver conflation entirely);
/// 2. moment SECOND derivatives from the moment machinery (all 10 packed
///    components; the k = 0 charge component is the masked-overlap Mulliken
///    `d2q` -- the basis-q/CN drivers ARE the `d2S` channels);
/// 3. the exact per-pair 23-variable kernel (Trio2 + bilinearity,
///    [`crate::hessian::frozen::aes_frozen_density_hessian`], no FD);
/// 4. the `S_mu`(erf-CN) dipole-leg scale channels: the pair energy is AFFINE
///    in each scale, so every `S_mu` derivative is an exact difference of
///    Trio2 evaluations at the `s in {0, 1}` corners, chained with
///    `ds = k dCN / (2 sqrt(CN + 1e-12))` and the exact `d2CN` atom Hessian.
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_frozen_density_hessian_analytic(
    context: &crate::hessian::overlap::RawOverlapHessianContext,
    parameters: &crate::parameters::ParameterStore,
    shifts: crate::nn::ShiftView<'_>,
    molecule: &crate::molecule::Molecule,
    density: &Matrix,
    multipoles: &AesAtomicMultipoles,
    moment_derivative_buffers: &[AesMultipoleDerivative],
) -> Result<Matrix> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    if moment_derivative_buffers.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "analytic AES Hessian moment derivative buffers".to_string(),
            expected: format!("{ndof} DOF-indexed buffers"),
            actual: format!("{} buffers", moment_derivative_buffers.len()),
        });
    }

    // (1) Production moment first derivatives, packed per atom/component.
    let mut moment_first: Vec<Vec<Vec<f64>>> =
        vec![vec![vec![0.0; ndof]; AES_MOMENT_COMPONENTS]; nat];
    for (dof, buffer) in moment_derivative_buffers.iter().enumerate() {
        for atom in 0..nat {
            moment_first[atom][0][dof] = buffer.charges[atom];
            for axis in 0..3 {
                moment_first[atom][1 + axis][dof] = buffer.dipoles[atom][axis];
            }
            for (k, (row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                moment_first[atom][4 + k][dof] = buffer.quadrupoles[atom][*row][*col];
            }
        }
    }

    // (2) O(N^3) geometry / mixed / kernel channels + the per-atom moment
    // potential adjoint (needs only moment_first -- no O(nat^3) `moment_second`).
    let (mut hessian, adjoint) = {
        let _scope = crate::profiler::profile_scope("hessian.frozen.aes.pair_channels");
        crate::hessian::frozen::aes_pair_channels_and_kernel(&positions, multipoles, &moment_first)?
    };

    // (3) The `v·y_ab` moment-2nd-derivative term, STREAMED per atom: each atom
    // builds ONLY its 10 component matrices, contracts with its adjoint, and drops
    // them -- peak extra memory is 10 `3N x 3N` matrices per thread, never `nat*10`.
    let dq_dr = context.basis_charge_derivatives();
    let dcn_dr = context.basis_cn_derivatives();
    let d2q_dr = context.basis_charge_second_derivatives();
    let d2cn_dr = context.basis_cn_second_derivatives();
    let moment_second_scope = crate::profiler::profile_scope("hessian.frozen.aes.moment_second");
    hessian.add_assign(&aes_moment_second_contracted(
        context.shells(),
        &positions,
        density,
        dq_dr,
        dcn_dr,
        d2q_dr,
        d2cn_dr,
        &adjoint,
    )?)?;
    drop(moment_second_scope);

    // (4) The S_mu(erf-CN) scale channels.
    let _smu_scope = crate::profiler::profile_scope("hessian.frozen.aes.smu_channels");
    add_aes_smu_channels(
        &mut hessian,
        parameters,
        shifts,
        molecule,
        &positions,
        multipoles,
        &moment_first,
    )?;
    Ok(hessian)
}

/// The `S_mu` dipole-leg scale channels of the frozen AES Hessian (see
/// [`aes_frozen_density_hessian_analytic`]): with `s_A(CN_A)` the per-atom
/// scale and the pair energy AFFINE in each of `(s_i, s_j)`,
///
/// ```text
///   dE/ds            (value differences at s in {0,1})   x  d2s
///   d2E/ds_i ds_j    (corner differences)                x  ds_i (x) ds_j
///   d2E/drvec ds     (Trio2 gradient differences)        x  pos (x) ds
///   d2E/dy ds        (unit-moment value differences)     x  dy (x) ds
/// ```
///
/// all exact; `ds/dR = k dCN/(2 sqrt(CN+1e-12))`, `d2s` adds the exact `d2CN`
/// atom Hessian (g-xTB erf CN).
fn add_aes_smu_channels(
    hessian: &mut Matrix,
    parameters: &crate::parameters::ParameterStore,
    shifts: crate::nn::ShiftView<'_>,
    molecule: &crate::molecule::Molecule,
    positions: &[[f64; 3]],
    multipoles: &AesAtomicMultipoles,
    moment_first: &[Vec<Vec<f64>>],
) -> Result<()> {
    use crate::hessian::frozen::aes_unpack_moments;

    let nat = positions.len();
    let ndof = 3 * nat;
    let Some(s_values) = multipoles.dipole_kernel_scale.as_ref() else {
        return Ok(());
    };
    // The per-atom dipole scale (`aes_dipole_scale` shift) and the erf CN
    // (`cn_covalent_radius` shift) at the state's shift table — the `S_mu`
    // the multipoles were built with.
    let view = parameters.gxtb_with_shifts(shifts);
    let aes_params = crate::integrals::build_aes_multipole_parameters(molecule, &view)?;
    let scale_k = &aes_params.dipole_scales;
    let cn = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters, molecule, shifts,
    )?;

    // ds/dR and d2s/dR2 per atom (None when the element scale is zero).
    let mut ds: Vec<Vec<f64>> = vec![vec![0.0; ndof]; nat];
    let mut d2s: Vec<Option<Matrix>> = Vec::with_capacity(nat);
    for atom in 0..nat {
        let k = scale_k[atom];
        if k == 0.0 {
            d2s.push(None);
            continue;
        }
        let root = (cn.values[atom] + 1.0e-12).sqrt();
        for dof in 0..ndof {
            ds[atom][dof] = k * cn.derivatives[atom][dof / 3][dof % 3] / (2.0 * root);
        }
        let mut cn_hess = Matrix::zeros(ndof, ndof);
        crate::hessian::analytic::coordination_number_atom_hessian_with_shifts(
            molecule,
            parameters,
            shifts,
            atom,
            &mut cn_hess,
        )?;
        let mut m = Matrix::zeros(ndof, ndof);
        for a in 0..ndof {
            let da = cn.derivatives[atom][a / 3][a % 3];
            for b in 0..ndof {
                let db = cn.derivatives[atom][b / 3][b % 3];
                m[(a, b)] =
                    k * (cn_hess[(a, b)] / (2.0 * root) - da * db / (4.0 * root * root * root));
            }
        }
        d2s.push(Some(m));
    }

    // O(N^3) accumulators: the s-s / y-s couplings are assembled as triple matrix
    // products AFTER the pair loop instead of per-pair dense outer products (the
    // O(N^4) trap). `smu_adjoint[atom]` groups the `dE/ds` channel over pairs;
    // `coef_ss` is the symmetric scale-scale kernel `C`; `coupling_b` is the
    // descriptor-scale kernel `B`.
    let mut smu_adjoint = vec![0.0f64; nat];
    let mut coef_ss = Matrix::zeros(nat, nat);
    let mut coupling_b = Matrix::zeros(nat * AES_MOMENT_COMPONENTS, nat);

    for i in 0..nat {
        for j in (i + 1)..nat {
            if scale_k[i] == 0.0 && scale_k[j] == 0.0 {
                continue;
            }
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
            let comp_i = [
                multipoles.charges[i],
                multipoles.dipoles[i][0],
                multipoles.dipoles[i][1],
                multipoles.dipoles[i][2],
                multipoles.quadrupoles[i][0][0],
                multipoles.quadrupoles[i][0][1],
                multipoles.quadrupoles[i][1][1],
                multipoles.quadrupoles[i][0][2],
                multipoles.quadrupoles[i][1][2],
                multipoles.quadrupoles[i][2][2],
            ];
            let comp_j = [
                multipoles.charges[j],
                multipoles.dipoles[j][0],
                multipoles.dipoles[j][1],
                multipoles.dipoles[j][2],
                multipoles.quadrupoles[j][0][0],
                multipoles.quadrupoles[j][0][1],
                multipoles.quadrupoles[j][1][1],
                multipoles.quadrupoles[j][0][2],
                multipoles.quadrupoles[j][1][2],
                multipoles.quadrupoles[j][2][2],
            ];
            let (si, sj) = (s_values[i], s_values[j]);
            let eval = |ci: &[f64], cj: &[f64], fsi: f64, fsj: f64| {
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
                    fsi,
                    fsj,
                )
            };

            // dE/ds (values + rvec gradients) and the s_i-s_j cross.
            let t_i1 = eval(&comp_i, &comp_j, 1.0, sj);
            let t_i0 = eval(&comp_i, &comp_j, 0.0, sj);
            let t_j1 = eval(&comp_i, &comp_j, si, 1.0);
            let t_j0 = eval(&comp_i, &comp_j, si, 0.0);
            let de_dsi = t_i1.energy - t_i0.energy;
            let de_dsj = t_j1.energy - t_j0.energy;
            let de_drvec_dsi = [
                t_i1.d_rvec[0] - t_i0.d_rvec[0],
                t_i1.d_rvec[1] - t_i0.d_rvec[1],
                t_i1.d_rvec[2] - t_i0.d_rvec[2],
            ];
            let de_drvec_dsj = [
                t_j1.d_rvec[0] - t_j0.d_rvec[0],
                t_j1.d_rvec[1] - t_j0.d_rvec[1],
                t_j1.d_rvec[2] - t_j0.d_rvec[2],
            ];
            let d2e_dsi_dsj = eval(&comp_i, &comp_j, 1.0, 1.0).energy
                - eval(&comp_i, &comp_j, 1.0, 0.0).energy
                - eval(&comp_i, &comp_j, 0.0, 1.0).energy
                + eval(&comp_i, &comp_j, 0.0, 0.0).energy;

            // y-s crosses via unit-moment value differences.
            let mut unit = [0.0f64; AES_MOMENT_COMPONENTS];
            let mut d2e_dyi_dsi = [0.0f64; AES_MOMENT_COMPONENTS];
            let mut d2e_dyi_dsj = [0.0f64; AES_MOMENT_COMPONENTS];
            let mut d2e_dyj_dsi = [0.0f64; AES_MOMENT_COMPONENTS];
            let mut d2e_dyj_dsj = [0.0f64; AES_MOMENT_COMPONENTS];
            for c in 0..AES_MOMENT_COMPONENTS {
                unit[c] = 1.0;
                d2e_dyi_dsi[c] =
                    eval(&unit, &comp_j, 1.0, sj).energy - eval(&unit, &comp_j, 0.0, sj).energy;
                d2e_dyi_dsj[c] =
                    eval(&unit, &comp_j, si, 1.0).energy - eval(&unit, &comp_j, si, 0.0).energy;
                d2e_dyj_dsi[c] =
                    eval(&comp_i, &unit, 1.0, sj).energy - eval(&comp_i, &unit, 0.0, sj).energy;
                d2e_dyj_dsj[c] =
                    eval(&comp_i, &unit, si, 1.0).energy - eval(&comp_i, &unit, si, 0.0).energy;
                unit[c] = 0.0;
            }

            // (a) dE/ds x d2s: group over pairs into the per-atom scale adjoint.
            smu_adjoint[i] += de_dsi;
            smu_adjoint[j] += de_dsj;
            // (b) d2E/ds_i ds_j: symmetric scale-scale kernel (assembled as the
            // triple product DSᵀ C DS after the loop).
            coef_ss[(i, j)] += d2e_dsi_dsj;
            coef_ss[(j, i)] += d2e_dsi_dsj;
            // (c) d2E/drvec ds: position channel (+R_i, -R_j) x ds, both orders.
            for (grad, s_atom) in [(de_drvec_dsi, i), (de_drvec_dsj, j)] {
                for axis in 0..3 {
                    let value = grad[axis];
                    if value == 0.0 {
                        continue;
                    }
                    for b in 0..ndof {
                        let w = value * ds[s_atom][b];
                        if w == 0.0 {
                            continue;
                        }
                        hessian[(3 * i + axis, b)] += w;
                        hessian[(b, 3 * i + axis)] += w;
                        hessian[(3 * j + axis, b)] -= w;
                        hessian[(b, 3 * j + axis)] -= w;
                    }
                }
            }
            // (d) d2E/dy ds: descriptor-scale kernel (assembled as MFᵀ B DS +
            // transpose after the loop).
            for (cross, y_atom, s_atom) in [
                (&d2e_dyi_dsi, i, i),
                (&d2e_dyi_dsj, i, j),
                (&d2e_dyj_dsi, j, i),
                (&d2e_dyj_dsj, j, j),
            ] {
                for c in 0..AES_MOMENT_COMPONENTS {
                    coupling_b[(y_atom * AES_MOMENT_COMPONENTS + c, s_atom)] += cross[c];
                }
            }
        }
    }

    // (a) per-atom scale adjoint x scale 2nd derivative (grouped `dE/ds x d2s`).
    for atom in 0..nat {
        let v = smu_adjoint[atom];
        if v != 0.0
            && let Some(m) = &d2s[atom]
        {
            hessian.add_scaled_assign(m, v)?;
        }
    }

    // Scale-derivative matrix `DS` (nat x ndof) shared by the (b)/(d) products.
    let mut ds_matrix = Matrix::zeros(nat, ndof);
    for atom in 0..nat {
        for (a, value) in ds[atom].iter().enumerate() {
            ds_matrix[(atom, a)] = *value;
        }
    }
    // (b) DSᵀ C DS = Σ_{i<j} d2e_dsi_dsj·(ds_i⊗ds_j + ds_j⊗ds_i).
    let c_ds = coef_ss.mul(&ds_matrix)?;
    hessian.add_assign(&ds_matrix.transpose().mul(&c_ds)?)?;
    // (d) MFᵀ B DS + transpose = Σ value·(dy⊗ds + ds⊗dy).
    let mut mf_matrix = Matrix::zeros(nat * AES_MOMENT_COMPONENTS, ndof);
    for atom in 0..nat {
        for c in 0..AES_MOMENT_COMPONENTS {
            let row = atom * AES_MOMENT_COMPONENTS + c;
            for (a, value) in moment_first[atom][c].iter().enumerate() {
                mf_matrix[(row, a)] = *value;
            }
        }
    }
    let b_ds = coupling_b.mul(&ds_matrix)?;
    let dd = mf_matrix.transpose().mul(&b_ds)?;
    hessian.add_assign(&dd.transpose())?;
    hessian.add_assign(&dd)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DECISIVE gate: the FULL-ANALYTIC AES frozen Hessian (production
    /// first-derivative buffers + analytic moment second derivatives + exact
    /// Trio2 pair kernel + the S_mu erf-CN channels) vs the semi-analytic
    /// row-FD reference block on water. Agreement is limited only by the
    /// reference's own central-difference truncation.
    #[test]
    fn aes_frozen_density_hessian_analytic_matches_row_fd() {
        use crate::molecule::{Atom, Molecule};
        use crate::parameters::ParameterStore;
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calc = crate::calculator::GxtbCalculator::new(parameters);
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
        .expect("water");
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density").clone();
        let multipoles = state
            .aes_atomic_multipoles
            .as_ref()
            .expect("AES multipoles");
        let buffers = state
            .aes_atomic_multipole_derivatives
            .as_ref()
            .expect("AES multipole derivatives");
        let context = crate::hessian::overlap::RawOverlapHessianContext::build(
            calc.parameters(),
            &molecule,
            &options,
            1.0e-3,
        )
        .expect("overlap context");
        let analytic = aes_frozen_density_hessian_analytic(
            &context,
            calc.parameters(),
            crate::nn::ShiftView::none(),
            &molecule,
            &density,
            multipoles,
            buffers,
        )
        .expect("analytic AES Hessian");
        let reference = crate::hessian::frozen_aes_row::aes_frozen_density_hessian_semianalytic(
            &calc, &molecule, &options, &density, 1.0e-3,
        )
        .expect("row-FD reference");
        let ndof = analytic.nrows();
        let mut worst = 0.0_f64;
        for a in 0..ndof {
            for b in 0..ndof {
                worst = worst.max((analytic[(a, b)] - reference[(a, b)]).abs());
            }
        }
        eprintln!("AES analytic vs row-FD reference: {worst:.3e}");
        assert!(worst < 5.0e-6, "AES analytic mismatch {worst:.3e}");
    }

    /// The contracted `v·y_ab` pass is the per-component route: for a generic
    /// nonzero adjoint on every atom and component, `aes_moment_second_contracted`
    /// against `Σ_I Σ_k v_{I,k} d²y_{I,k}` from
    /// `aes_atom_component_second_derivatives`, on water (s/p), cisplatin and
    /// ferrocene (d shells). Bar, set before the run: 1e-12 of the largest
    /// entry (summation order only); the reference must be nonzero.
    #[test]
    fn the_contracted_moment_second_is_the_per_component_route() {
        use crate::molecule::{Atom, CoordinateUnit, Molecule};
        use crate::parameters::ParameterStore;
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let water = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.02, -0.03, 0.01],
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
        .expect("water");
        let from =
            |path: &str| Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect(path);
        let cases = [
            ("water", water),
            (
                "cisplatin",
                from("validation/oracle/parity_cases/cisplatin.xyz"),
            ),
            (
                "ferrocene",
                from("validation/oracle/parity_cases/ferrocene.xyz"),
            ),
        ];
        for (label, molecule) in cases {
            let options = crate::integrals::GeneratedScfOptions::default();
            let generated = calc
                .generate_scf_state(&molecule, options.clone())
                .expect("scf");
            let density = generated.electronic_state.density.clone().expect("density");
            let context = crate::hessian::overlap::RawOverlapHessianContext::build(
                calc.parameters(),
                &molecule,
                &options,
                1.0e-3,
            )
            .expect("overlap context");
            let nat = molecule.len();
            let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
            let adjoint: Vec<[f64; AES_MOMENT_COMPONENTS]> = (0..nat)
                .map(|atom| {
                    std::array::from_fn(|k| 0.1 * (0.7 * (atom * 10 + k) as f64 + 0.3).sin())
                })
                .collect();
            let (dq, dcn) = (
                context.basis_charge_derivatives(),
                context.basis_cn_derivatives(),
            );
            let (d2q, d2cn) = (
                context.basis_charge_second_derivatives(),
                context.basis_cn_second_derivatives(),
            );
            let mut reference = Matrix::zeros(3 * nat, 3 * nat);
            for atom in 0..nat {
                let components = aes_atom_component_second_derivatives(
                    context.shells(),
                    nat,
                    atom,
                    positions[atom],
                    &density,
                    dq,
                    dcn,
                    d2q,
                    d2cn,
                )
                .expect("per-component route");
                for (k, second) in components.iter().enumerate() {
                    reference
                        .add_scaled_assign(second, adjoint[atom][k])
                        .expect("sum");
                }
            }
            let contracted = aes_moment_second_contracted(
                context.shells(),
                &positions,
                &density,
                dq,
                dcn,
                d2q,
                d2cn,
                &adjoint,
            )
            .expect("contracted route");
            let scale = reference.max_abs();
            let mut worst = 0.0f64;
            for a in 0..3 * nat {
                for b in 0..3 * nat {
                    worst = worst.max((contracted[(a, b)] - reference[(a, b)]).abs());
                }
            }
            eprintln!(
                "[{label}] contracted AES moment second vs per-component: max |ref| {scale:.3e}, \
                 worst scaled {:.2e}",
                worst / scale
            );
            assert!(scale > 1.0e-6, "[{label}] vacuous reference {scale:.3e}");
            assert!(
                worst <= 1.0e-12 * scale,
                "[{label}] mismatch {:.3e}",
                worst / scale
            );
        }
    }
    use crate::hessian::analytic::coordination_number_atom_hessian;
    use crate::integrals::{
        GeneratedScfOptions, build_shell_basis, eeqbc2025_basis_charge_derivatives,
        eeqbc2025_basis_charge_second_derivatives, eeqbc2025_basis_charges,
        raw_spherical_moment_block, raw_spherical_moment_block_deriv2,
    };
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.12, 1.43, 1.02]),
                atom(1, [-0.2, -1.38, 1.1]),
            ],
            0,
        )
        .expect("molecule")
    }

    fn assemble_moment(
        shells: &[ShellBasis],
        nao: usize,
        origin: [f64; 3],
        power: [usize; 3],
    ) -> Matrix {
        let mut m = Matrix::zeros(nao, nao);
        for li in 0..shells.len() {
            for ri in li..shells.len() {
                let block =
                    raw_spherical_moment_block(&shells[li], &shells[ri], origin, power).unwrap();
                let (left, right) = (&shells[li], &shells[ri]);
                for p in 0..left.ao_count {
                    for q in 0..right.ao_count {
                        let (mu, nu) = (left.ao_offset + p, right.ao_offset + q);
                        m[(mu, nu)] = block[(p, q)];
                        m[(nu, mu)] = block[(p, q)];
                    }
                }
            }
        }
        m
    }

    #[test]
    fn spherical_moment_block_pp_translational_identities_and_finite_difference() {
        // The spherical PP moment blocks satisfy the exact translational-invariance
        // identities (H_AA+H_AB+H_AO=0 etc.), and a spot-check of H_AA / H_AO / H_OO
        // matches a 4-corner FD of the frozen-coefficient spherical moment block.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let options = GeneratedScfOptions::default();
        let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule)
            .expect("cn")
            .values;
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let shells = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let (left, right) = (&shells[1], &shells[2]); // O s-shell pair (l=0), non-trivial via origin
        let origin = [0.05, 0.1, -0.07];
        let power = [1usize, 1, 0];
        let [h_aa, h_ab, h_ao, _h_bb, h_bo, h_oo] =
            raw_spherical_moment_block_deriv2(left, right, origin, power).unwrap();

        let (rows, cols) = (h_aa[0].nrows(), h_aa[0].ncols());
        for k in 0..9 {
            for p in 0..rows {
                for q in 0..cols {
                    assert!(
                        (h_aa[k][(p, q)] + h_ab[k][(p, q)] + h_ao[k][(p, q)]).abs() < 1.0e-9,
                        "H_AA+H_AB+H_AO != 0 at axis {k} ({p},{q})"
                    );
                }
            }
        }

        // 4-corner FD spot checks of a few (a,b) blocks (frozen coefficients:
        // displace the shell center / origin only).
        let h = 1.0e-4;
        let block_at = |da: [f64; 3], db: [f64; 3], do_: [f64; 3]| -> Matrix {
            let mut l = left.clone();
            let mut r = right.clone();
            for axis in 0..3 {
                l.center[axis] += da[axis];
                r.center[axis] += db[axis];
            }
            let o = [origin[0] + do_[0], origin[1] + do_[1], origin[2] + do_[2]];
            raw_spherical_moment_block(&l, &r, o, power).unwrap()
        };
        let unit = |axis: usize, s: f64| {
            let mut v = [0.0; 3];
            v[axis] = s * h;
            v
        };
        let zero = [0.0; 3];
        for (a, b) in [(0usize, 0usize), (1, 2)] {
            // H_AA[a][b]: 4-corner FD displacing A in axes a and b.
            let corner_aa = |sa: f64, sb: f64| block_at(add(unit(a, sa), unit(b, sb)), zero, zero);
            let d2_aa = corner_aa(1.0, 1.0)
                .sub(&corner_aa(1.0, -1.0))
                .unwrap()
                .sub(&corner_aa(-1.0, 1.0).sub(&corner_aa(-1.0, -1.0)).unwrap())
                .unwrap()
                .scaled(1.0 / (4.0 * h * h));
            // H_OO[a][b]
            let corner_oo = |sa: f64, sb: f64| block_at(zero, zero, add(unit(a, sa), unit(b, sb)));
            let d2_oo = corner_oo(1.0, 1.0)
                .sub(&corner_oo(1.0, -1.0))
                .unwrap()
                .sub(&corner_oo(-1.0, 1.0).sub(&corner_oo(-1.0, -1.0)).unwrap())
                .unwrap()
                .scaled(1.0 / (4.0 * h * h));
            // H_AO[a][b] = displace A in a, O in b
            let corner_ao = |sa: f64, sb: f64| block_at(unit(a, sa), zero, unit(b, sb));
            let d2_ao = corner_ao(1.0, 1.0)
                .sub(&corner_ao(1.0, -1.0))
                .unwrap()
                .sub(&corner_ao(-1.0, 1.0).sub(&corner_ao(-1.0, -1.0)).unwrap())
                .unwrap()
                .scaled(1.0 / (4.0 * h * h));
            for p in 0..rows {
                for q in 0..cols {
                    assert!((h_aa[3 * a + b][(p, q)] - d2_aa[(p, q)]).abs() < 2.0e-4);
                    assert!((h_oo[3 * a + b][(p, q)] - d2_oo[(p, q)]).abs() < 2.0e-4);
                    assert!((h_ao[3 * a + b][(p, q)] - d2_ao[(p, q)]).abs() < 2.0e-4);
                    let _ = &h_bo;
                }
            }
        }
    }

    fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }

    #[test]
    fn moment_cc_contract_matches_frozen_position_finite_difference() {
        // The CC coefficient channel vs a 4-corner FD of the frozen-position,
        // dynamic-coefficient spherical moment "matrix" contracted with a fixed W.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let options = GeneratedScfOptions {
            need_hessian: true,
            ..Default::default()
        };
        let step = 1.0e-3;
        let origin = [0.05, 0.1, -0.07];
        let power = [1usize, 0, 0];

        let cn_res =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
        let cn = cn_res.values.clone();
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let base = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let nao = base.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);

        let dq_full = eeqbc2025_basis_charge_derivatives(&parameters, &molecule, step).unwrap();
        let dq_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| dq_full[i][a / 3][a % 3]).collect())
            .collect();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| cn_res.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        let d2q_dr =
            eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step).unwrap();
        let d2cn_dr: Vec<Vec<Vec<f64>>> = (0..nat)
            .map(|i| {
                let mut m = Matrix::zeros(ndof, ndof);
                coordination_number_atom_hessian(&molecule, &parameters, i, &mut m).unwrap();
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect()
            })
            .collect();

        let f = |i: usize| 0.3 + 0.1 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.5 } else { 0.0 };
            }
        }

        let analytic = moment_cc_second_derivative_contract(
            &base, nat, origin, power, &dq_dr, &dcn_dr, &d2q_dr, &d2cn_dr, &weight,
        )
        .unwrap();

        // FD: rebuild coefficients at the displaced geometry, RESET centers to base
        // (frozen position), assemble the moment matrix (fixed origin), contract W.
        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(a, ax, d) in shifts {
                atoms[a].position[ax] += d;
            }
            let displaced = Molecule::new(atoms, 0).unwrap();
            let dcn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let dch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let mut shells =
                build_shell_basis(&parameters, &displaced, &dcn, &dcn, &dch, &options).unwrap();
            for (k, shell) in shells.iter_mut().enumerate() {
                shell.center = base[k].center;
            }
            let m = assemble_moment(&shells, nao, origin, power);
            weight.trace_product(&m).unwrap()
        };

        let h = 1.0e-3;
        for a in 0..ndof {
            for b in a..ndof {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 5.0e-4,
                    "moment CC H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
                assert!((analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn moment_full_raw_second_derivative_matches_production_finite_difference() {
        // The decisive test: the full raw moment contract (PP+PC+CC, three-center
        // scatter) vs a 4-corner FD of the FULL production moment matrix M(R) —
        // centers displaced, dynamic coefficients rebuilt, AND the origin moving
        // with `origin_atom`.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let options = GeneratedScfOptions {
            need_hessian: true,
            ..Default::default()
        };
        let step = 1.0e-3;
        let origin_atom = 0usize;
        let origin0 = molecule.atoms()[origin_atom].position;
        let power = [1usize, 0, 0];

        let cn_res =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
        let cn = cn_res.values.clone();
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let base = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let nao = base.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);

        let dq_full = eeqbc2025_basis_charge_derivatives(&parameters, &molecule, step).unwrap();
        let dq_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| dq_full[i][a / 3][a % 3]).collect())
            .collect();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| cn_res.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        let d2q_dr =
            eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step).unwrap();
        let d2cn_dr: Vec<Vec<Vec<f64>>> = (0..nat)
            .map(|i| {
                let mut m = Matrix::zeros(ndof, ndof);
                coordination_number_atom_hessian(&molecule, &parameters, i, &mut m).unwrap();
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect()
            })
            .collect();

        let f = |i: usize| 0.25 + 0.08 * i as f64;
        let mut weight = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                weight[(i, j)] = f(i) * f(j) + if i == j { 0.4 } else { 0.0 };
            }
        }

        let analytic = moment_second_derivative_contract_raw(
            &base,
            nat,
            origin_atom,
            origin0,
            power,
            &dq_dr,
            &dcn_dr,
            &d2q_dr,
            &d2cn_dr,
            &weight,
        )
        .unwrap();

        let contract_at = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            let mut origin = origin0;
            for &(a, ax, d) in shifts {
                atoms[a].position[ax] += d;
                if a == origin_atom {
                    origin[ax] += d;
                }
            }
            let displaced = Molecule::new(atoms, 0).unwrap();
            let dcn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let dch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let shells =
                build_shell_basis(&parameters, &displaced, &dcn, &dcn, &dch, &options).unwrap();
            let m = assemble_moment(&shells, nao, origin, power);
            weight.trace_product(&m).unwrap()
        };

        let h = 1.0e-3;
        for a in 0..ndof {
            for b in a..ndof {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| contract_at(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 2.0e-3,
                    "moment full raw H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
                assert!((analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-8);
            }
        }
    }

    #[test]
    fn aes_atomic_moment_second_derivatives_match_finite_difference() {
        // d²μ_{I,c} = Σ_{μ∈I,ν} P_μν d²M_μν (row-masked-P raw moment contract) vs a
        // 4-corner FD of the masked moment sum (centers+coeffs move; origin with I).
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let options = GeneratedScfOptions {
            need_hessian: true,
            ..Default::default()
        };
        let step = 1.0e-3;
        let origin_atom = 0usize;
        let origin0 = molecule.atoms()[origin_atom].position;
        let power = [1usize, 0, 0];

        let cn_res =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
        let cn = cn_res.values.clone();
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let base = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let nao = base.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
        let mut atom_of_ao = vec![0usize; nao];
        for s in &base {
            for p in 0..s.ao_count {
                atom_of_ao[s.ao_offset + p] = s.atom_index;
            }
        }

        let dq_full = eeqbc2025_basis_charge_derivatives(&parameters, &molecule, step).unwrap();
        let dq_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| dq_full[i][a / 3][a % 3]).collect())
            .collect();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| cn_res.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        let d2q_dr =
            eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step).unwrap();
        let d2cn_dr: Vec<Vec<Vec<f64>>> = (0..nat)
            .map(|i| {
                let mut m = Matrix::zeros(ndof, ndof);
                coordination_number_atom_hessian(&molecule, &parameters, i, &mut m).unwrap();
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect()
            })
            .collect();

        // Fixed symmetric density stand-in (the identity holds for any P).
        let g = |i: usize| 0.2 + 0.05 * i as f64;
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = g(i) * g(j) + if i == j { 0.3 } else { 0.0 };
            }
        }

        let analytic = aes_atomic_moment_second_derivatives(
            &base,
            nat,
            origin_atom,
            origin0,
            power,
            &density,
            &dq_dr,
            &dcn_dr,
            &d2q_dr,
            &d2cn_dr,
        )
        .unwrap();

        // Masked moment sum Σ_{μ∈I,ν} P_μν M_μν at a displaced geometry.
        let masked_sum = |shifts: &[(usize, usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            let mut origin = origin0;
            for &(a, ax, d) in shifts {
                atoms[a].position[ax] += d;
                if a == origin_atom {
                    origin[ax] += d;
                }
            }
            let displaced = Molecule::new(atoms, 0).unwrap();
            let dcn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let dch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let shells =
                build_shell_basis(&parameters, &displaced, &dcn, &dcn, &dch, &options).unwrap();
            let m = assemble_moment(&shells, nao, origin, power);
            let mut s = 0.0;
            for mu in 0..nao {
                if atom_of_ao[mu] == origin_atom {
                    for nu in 0..nao {
                        s += density[(mu, nu)] * m[(mu, nu)];
                    }
                }
            }
            s
        };

        let h = 1.0e-3;
        for a in 0..ndof {
            for b in a..ndof {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let corner = |sa: f64, sb: f64| masked_sum(&[(aa, ax, sa * h), (ba, bx, sb * h)]);
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (analytic[(a, b)] - fd).abs() < 2.0e-3,
                    "d²μ H[{a}][{b}] = {} vs fd {fd}",
                    analytic[(a, b)]
                );
            }
        }
    }

    #[test]
    fn aes_molecular_moment_derivatives_layout_and_finite_difference() {
        // The molecular gatherer produces (moment_first, moment_second) in the exact
        // packed layout aes_frozen_density_hessian consumes. We PIN the packing/sign by
        // comparing moment_second[atom][component] to a 4-corner FD of the SAME packed
        // production atomic-multipole descriptor (masked raw-moment sum + traceless
        // transform + the -1 sign), and moment_first to a central FD of it. A wrong
        // component order or a sign slip shows up immediately as a large FD mismatch.
        use crate::formula::{AesAtomicMultipoles, MultipoleDamping};
        use crate::hessian::frozen::aes_frozen_density_hessian;

        // Local inverse of `aes_pack_component_vector` (the assembler's packed order),
        // used to split a packed derivative/value vector back into (mu, Theta).
        let unpack = |c: &[f64; AES_MOMENT_COMPONENTS]| -> (f64, [f64; 3], [[f64; 3]; 3]) {
            (
                c[0],
                [c[1], c[2], c[3]],
                [[c[4], c[5], c[7]], [c[5], c[6], c[8]], [c[7], c[8], c[9]]],
            )
        };

        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let options = GeneratedScfOptions {
            need_hessian: true,
            ..Default::default()
        };
        let step = 1.0e-3;

        let cn_res =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
        let cn = cn_res.values.clone();
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let base = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let nao = base.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
        let mut atom_of_ao = vec![0usize; nao];
        for s in &base {
            for p in 0..s.ao_count {
                atom_of_ao[s.ao_offset + p] = s.atom_index;
            }
        }

        // q/CN geometry drivers, exactly as the sibling contract tests build them.
        let dq_full = eeqbc2025_basis_charge_derivatives(&parameters, &molecule, step).unwrap();
        let dq_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| dq_full[i][a / 3][a % 3]).collect())
            .collect();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| cn_res.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        let d2q_dr =
            eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step).unwrap();
        let d2cn_dr: Vec<Vec<Vec<f64>>> = (0..nat)
            .map(|i| {
                let mut m = Matrix::zeros(ndof, ndof);
                coordination_number_atom_hessian(&molecule, &parameters, i, &mut m).unwrap();
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect()
            })
            .collect();

        // Fixed symmetric density stand-in (the moment identity holds for any P).
        let g = |i: usize| 0.2 + 0.05 * i as f64;
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = g(i) * g(j) + if i == j { 0.3 } else { 0.0 };
            }
        }

        // Reference: the packed 10-component descriptor per atom at a displaced
        // geometry, computed straight from the production spec (build_aes_atomic_
        // multipoles): masked raw-moment sum -> -1 sign -> 1.5*M2 - 0.5*trace traceless
        // quadrupole. Frozen density; each atom's origin moves with that atom. The
        // constant Z in q = Z - pop drops out of every derivative, so -pop is used.
        let packed_at = |shifts: &[(usize, usize, f64)]| -> Vec<[f64; AES_MOMENT_COMPONENTS]> {
            let mut atoms = molecule.atoms().to_vec();
            for &(a, ax, d) in shifts {
                atoms[a].position[ax] += d;
            }
            let displaced = Molecule::new(atoms.clone(), 0).unwrap();
            let dcn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let dch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let shells =
                build_shell_basis(&parameters, &displaced, &dcn, &dcn, &dch, &options).unwrap();
            let masked_sum = |origin: [f64; 3], power: [usize; 3], target: usize| -> f64 {
                let m = assemble_moment(&shells, nao, origin, power);
                let mut s = 0.0;
                for mu in 0..nao {
                    if atom_of_ao[mu] == target {
                        for nu in 0..nao {
                            s += density[(mu, nu)] * m[(mu, nu)];
                        }
                    }
                }
                s
            };
            (0..nat)
                .map(|atom| {
                    let origin = atoms[atom].position;
                    let q = -masked_sum(origin, [0, 0, 0], atom);
                    let mu = [
                        -masked_sum(origin, [1, 0, 0], atom),
                        -masked_sum(origin, [0, 1, 0], atom),
                        -masked_sum(origin, [0, 0, 1], atom),
                    ];
                    let mut m2 = [[0.0f64; 3]; 3];
                    for (k, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                        let value = -masked_sum(origin, AES_QUAD_POWERS[k], atom);
                        m2[row][col] = value;
                        m2[col][row] = value;
                    }
                    let trace = m2[0][0] + m2[1][1] + m2[2][2];
                    let mut theta = [[0.0f64; 3]; 3];
                    for row in 0..3 {
                        for col in 0..3 {
                            theta[row][col] = 1.5 * m2[row][col];
                            if row == col {
                                theta[row][col] -= 0.5 * trace;
                            }
                        }
                    }
                    aes_pack_component_vector(q, mu, theta)
                })
                .collect()
        };

        // Central-FD first-derivative buffer in the PRODUCTION layout
        // (Vec<AesMultipoleDerivative> length 3N, DOF-indexed): buffer[dof] holds
        // d y_atom / dR_dof for every atom. This is the moment_first source argument.
        let h = 1.0e-3;
        let mut buffers: Vec<AesMultipoleDerivative> = Vec::with_capacity(ndof);
        for dof in 0..ndof {
            let (a, ax) = (dof / 3, dof % 3);
            let plus = packed_at(&[(a, ax, h)]);
            let minus = packed_at(&[(a, ax, -h)]);
            let mut charges = vec![0.0; nat];
            let mut dipoles = vec![[0.0; 3]; nat];
            let mut quadrupoles = vec![[[0.0; 3]; 3]; nat];
            for atom in 0..nat {
                let mut deriv = [0.0f64; AES_MOMENT_COMPONENTS];
                for c in 0..AES_MOMENT_COMPONENTS {
                    deriv[c] = (plus[atom][c] - minus[atom][c]) / (2.0 * h);
                }
                let (q, mu, th) = unpack(&deriv);
                charges[atom] = q;
                dipoles[atom] = mu;
                quadrupoles[atom] = th;
            }
            buffers.push(AesMultipoleDerivative {
                charges,
                dipoles,
                quadrupoles,
                dipole_kernel_scale: None,
            });
        }

        let (moment_first, moment_second) = aes_molecular_moment_derivatives(
            &base, nat, &positions, &density, &dq_dr, &dcn_dr, &d2q_dr, &d2cn_dr, &buffers,
        )
        .unwrap();

        // Shapes: [atom][component] with 10 components; first is 3N, second is 3N x 3N.
        assert_eq!(moment_first.len(), nat);
        assert_eq!(moment_second.len(), nat);
        for atom in 0..nat {
            assert_eq!(moment_first[atom].len(), AES_MOMENT_COMPONENTS);
            assert_eq!(moment_second[atom].len(), AES_MOMENT_COMPONENTS);
            for c in 0..AES_MOMENT_COMPONENTS {
                assert_eq!(moment_first[atom][c].len(), ndof);
                assert_eq!(moment_second[atom][c].nrows(), ndof);
                assert_eq!(moment_second[atom][c].ncols(), ndof);
            }
        }

        // moment_first reshape must round-trip the DOF-major buffer exactly.
        for dof in 0..ndof {
            for atom in 0..nat {
                let packed = aes_pack_component_vector(
                    buffers[dof].charges[atom],
                    buffers[dof].dipoles[atom],
                    buffers[dof].quadrupoles[atom],
                );
                for c in 0..AES_MOMENT_COMPONENTS {
                    assert!((moment_first[atom][c][dof] - packed[c]).abs() < 1.0e-14);
                }
            }
        }

        // DECISIVE: moment_second[atom][component] vs a 4-corner FD of the packed
        // production descriptor. Covers monopole (0), all dipole (1,2,3), a diagonal
        // quadrupole (4 = Theta_xx, carries the -1/2 trace) and an off-diagonal one
        // (5 = Theta_xy). A wrong component<->power mapping fails loudly here.
        let corner = |atom: usize, c: usize, a: usize, b: usize, sa: f64, sb: f64| -> f64 {
            let (aa, ax) = (a / 3, a % 3);
            let (ba, bx) = (b / 3, b % 3);
            packed_at(&[(aa, ax, sa * h), (ba, bx, sb * h)])[atom][c]
        };
        let mut max_err = 0.0f64;
        for atom in 0..nat {
            for c in [0usize, 1, 2, 3, 4, 5] {
                for a in 0..ndof {
                    for b in a..ndof {
                        let fd = (corner(atom, c, a, b, 1.0, 1.0)
                            - corner(atom, c, a, b, 1.0, -1.0)
                            - corner(atom, c, a, b, -1.0, 1.0)
                            + corner(atom, c, a, b, -1.0, -1.0))
                            / (4.0 * h * h);
                        let got = moment_second[atom][c][(a, b)];
                        max_err = max_err.max((got - fd).abs());
                        assert!(
                            (got - fd).abs() < 2.0e-3,
                            "moment_second[{atom}][{c}][{a}][{b}] = {got} vs fd {fd}"
                        );
                        // Symmetry of each component Hessian.
                        assert!(
                            (moment_second[atom][c][(a, b)] - moment_second[atom][c][(b, a)]).abs()
                                < 1.0e-9
                        );
                    }
                }
            }
        }
        assert!(max_err < 2.0e-3, "max moment_second FD error {max_err}");

        // The assembler must accept (moment_first, moment_second) and return a
        // symmetric 3N x 3N. Multipoles at base geometry from the same descriptor.
        let base_packed = packed_at(&[]);
        let mut mp_charges = vec![0.0; nat];
        let mut mp_dipoles = vec![[0.0; 3]; nat];
        let mut mp_quadrupoles = vec![[[0.0; 3]; 3]; nat];
        for atom in 0..nat {
            let (q, mu, th) = unpack(&base_packed[atom]);
            mp_charges[atom] = q;
            mp_dipoles[atom] = mu;
            mp_quadrupoles[atom] = th;
        }
        let r0 = 2.2f64;
        let mut pair_radii = vec![0.0; nat * nat];
        for i in 0..nat {
            for j in 0..nat {
                if i != j {
                    pair_radii[i * nat + j] = r0;
                }
            }
        }
        let multipoles = AesAtomicMultipoles {
            charges: mp_charges,
            dipoles: mp_dipoles,
            quadrupoles: mp_quadrupoles,
            damping: MultipoleDamping {
                amplitude: [0.340591, 0.169131, 0.074034, -0.02],
                beta: [0.5, 1.0, 1.0, 1.0],
            },
            radii: vec![0.0; nat],
            pair_radii: Some(pair_radii),
            dipole_kernel_scale: Some(vec![1.0; nat]),
        };
        let hessian = aes_frozen_density_hessian(
            &positions,
            &multipoles,
            &moment_first,
            &moment_second,
            1.0e-4,
        )
        .unwrap();
        assert_eq!(hessian.nrows(), ndof);
        assert_eq!(hessian.ncols(), ndof);
        for a in 0..ndof {
            for b in 0..ndof {
                assert!(
                    (hessian[(a, b)] - hessian[(b, a)]).abs() < 1.0e-8,
                    "AES frozen Hessian asymmetric at [{a}][{b}]"
                );
            }
        }
    }

    #[test]
    fn aes_molecular_frozen_density_hessian_one_call_and_streaming() {
        // The one-call AES frozen-density Hessian must (a) return a finite, symmetric
        // 3N x 3N; (b) agree with the memory-bounded streaming variant to near machine
        // precision (validates the per-atom v*d2y decomposition); (c) return zeros when
        // the AES state buffers are absent (missing-buffer guard).
        use crate::formula::{AesAtomicMultipoles, MultipoleDamping};

        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = water();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let options = GeneratedScfOptions {
            need_hessian: true,
            ..Default::default()
        };
        let step = 1.0e-3;

        let cn_res =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
        let cn = cn_res.values.clone();
        let charges = eeqbc2025_basis_charges(&parameters, &molecule).expect("charges");
        let base = build_shell_basis(&parameters, &molecule, &cn, &cn, &charges, &options)
            .expect("shells");
        let nao = base.last().map(|s| s.ao_offset + s.ao_count).unwrap_or(0);
        let mut atom_of_ao = vec![0usize; nao];
        for s in &base {
            for p in 0..s.ao_count {
                atom_of_ao[s.ao_offset + p] = s.atom_index;
            }
        }

        // q-vSZP basis charge/CN drivers, consistent with the basis `base` (built from
        // the erf CN here), in the nested layout the moment contract consumes.
        let dq_full = eeqbc2025_basis_charge_derivatives(&parameters, &molecule, step).unwrap();
        let dq_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| (0..ndof).map(|a| dq_full[i][a / 3][a % 3]).collect())
            .collect();
        let dcn_dr: Vec<Vec<f64>> = (0..nat)
            .map(|i| {
                (0..ndof)
                    .map(|a| cn_res.derivatives[i][a / 3][a % 3])
                    .collect()
            })
            .collect();
        let d2q_dr =
            eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step).unwrap();
        let d2cn_dr: Vec<Vec<Vec<f64>>> = (0..nat)
            .map(|i| {
                let mut m = Matrix::zeros(ndof, ndof);
                coordination_number_atom_hessian(&molecule, &parameters, i, &mut m).unwrap();
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                    .collect()
            })
            .collect();

        // Fixed symmetric density stand-in.
        let g = |i: usize| 0.2 + 0.05 * i as f64;
        let mut density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                density[(i, j)] = g(i) * g(j) + if i == j { 0.3 } else { 0.0 };
            }
        }

        // Packed 10-component descriptor per atom at a displaced geometry (production
        // spec: masked raw-moment sum -> -1 sign -> traceless quadrupole), frozen
        // density, each atom's origin moving with it. Reused to build the base
        // multipoles AND the DOF-indexed first-derivative buffer by central FD.
        let packed_at = |shifts: &[(usize, usize, f64)]| -> Vec<[f64; AES_MOMENT_COMPONENTS]> {
            let mut atoms = molecule.atoms().to_vec();
            for &(a, ax, d) in shifts {
                atoms[a].position[ax] += d;
            }
            let displaced = Molecule::new(atoms.clone(), 0).unwrap();
            let dcn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, &displaced)
                .unwrap()
                .values;
            let dch = eeqbc2025_basis_charges(&parameters, &displaced).unwrap();
            let shells =
                build_shell_basis(&parameters, &displaced, &dcn, &dcn, &dch, &options).unwrap();
            let masked_sum = |origin: [f64; 3], power: [usize; 3], target: usize| -> f64 {
                let m = assemble_moment(&shells, nao, origin, power);
                let mut s = 0.0;
                for mu in 0..nao {
                    if atom_of_ao[mu] == target {
                        for nu in 0..nao {
                            s += density[(mu, nu)] * m[(mu, nu)];
                        }
                    }
                }
                s
            };
            (0..nat)
                .map(|atom| {
                    let origin = atoms[atom].position;
                    let q = -masked_sum(origin, [0, 0, 0], atom);
                    let mu = [
                        -masked_sum(origin, [1, 0, 0], atom),
                        -masked_sum(origin, [0, 1, 0], atom),
                        -masked_sum(origin, [0, 0, 1], atom),
                    ];
                    let mut m2 = [[0.0f64; 3]; 3];
                    for (k, &(row, col)) in AES_QUAD_ROWCOL.iter().enumerate() {
                        let value = -masked_sum(origin, AES_QUAD_POWERS[k], atom);
                        m2[row][col] = value;
                        m2[col][row] = value;
                    }
                    let trace = m2[0][0] + m2[1][1] + m2[2][2];
                    let mut theta = [[0.0f64; 3]; 3];
                    for row in 0..3 {
                        for col in 0..3 {
                            theta[row][col] = 1.5 * m2[row][col];
                            if row == col {
                                theta[row][col] -= 0.5 * trace;
                            }
                        }
                    }
                    aes_pack_component_vector(q, mu, theta)
                })
                .collect()
        };
        let unpack = |c: &[f64; AES_MOMENT_COMPONENTS]| -> (f64, [f64; 3], [[f64; 3]; 3]) {
            (
                c[0],
                [c[1], c[2], c[3]],
                [[c[4], c[5], c[7]], [c[5], c[6], c[8]], [c[7], c[8], c[9]]],
            )
        };

        // Central-FD DOF-indexed first-derivative buffer (production layout).
        let h = 1.0e-3;
        let mut buffers: Vec<AesMultipoleDerivative> = Vec::with_capacity(ndof);
        for dof in 0..ndof {
            let (a, ax) = (dof / 3, dof % 3);
            let plus = packed_at(&[(a, ax, h)]);
            let minus = packed_at(&[(a, ax, -h)]);
            let mut charges = vec![0.0; nat];
            let mut dipoles = vec![[0.0; 3]; nat];
            let mut quadrupoles = vec![[[0.0; 3]; 3]; nat];
            for atom in 0..nat {
                let mut deriv = [0.0f64; AES_MOMENT_COMPONENTS];
                for c in 0..AES_MOMENT_COMPONENTS {
                    deriv[c] = (plus[atom][c] - minus[atom][c]) / (2.0 * h);
                }
                let (q, mu, th) = unpack(&deriv);
                charges[atom] = q;
                dipoles[atom] = mu;
                quadrupoles[atom] = th;
            }
            buffers.push(AesMultipoleDerivative {
                charges,
                dipoles,
                quadrupoles,
                dipole_kernel_scale: None,
            });
        }

        // Base multipoles (real AesAtomicMultipoles) from the same descriptor + a
        // nontrivial damping / pair radii so every AES channel contributes.
        let base_packed = packed_at(&[]);
        let mut mp_charges = vec![0.0; nat];
        let mut mp_dipoles = vec![[0.0; 3]; nat];
        let mut mp_quadrupoles = vec![[[0.0; 3]; 3]; nat];
        for atom in 0..nat {
            let (q, mu, th) = unpack(&base_packed[atom]);
            mp_charges[atom] = q;
            mp_dipoles[atom] = mu;
            mp_quadrupoles[atom] = th;
        }
        let r0 = 2.2f64;
        let mut pair_radii = vec![0.0; nat * nat];
        for i in 0..nat {
            for j in 0..nat {
                if i != j {
                    pair_radii[i * nat + j] = r0;
                }
            }
        }
        let multipoles = AesAtomicMultipoles {
            charges: mp_charges,
            dipoles: mp_dipoles,
            quadrupoles: mp_quadrupoles,
            damping: MultipoleDamping {
                amplitude: [0.340591, 0.169131, 0.074034, -0.02],
                beta: [0.5, 1.0, 1.0, 1.0],
            },
            radii: vec![0.0; nat],
            pair_radii: Some(pair_radii),
            dipole_kernel_scale: Some(vec![1.0; nat]),
        };

        // (a) One-call assembler: finite + symmetric 3N x 3N.
        let hessian = aes_molecular_frozen_density_hessian(
            &base,
            nat,
            &positions,
            &density,
            &dq_dr,
            &dcn_dr,
            &d2q_dr,
            &d2cn_dr,
            Some(&multipoles),
            Some(&buffers),
            1.0e-4,
        )
        .unwrap();
        assert_eq!(hessian.nrows(), ndof);
        assert_eq!(hessian.ncols(), ndof);
        for a in 0..ndof {
            for b in 0..ndof {
                assert!(hessian[(a, b)].is_finite());
                assert!(
                    (hessian[(a, b)] - hessian[(b, a)]).abs() < 1.0e-8,
                    "AES one-call Hessian asymmetric at [{a}][{b}]"
                );
            }
        }

        // (b) Streaming variant must match the one-call result.
        let streaming = aes_molecular_frozen_density_hessian_streaming(
            &base,
            nat,
            &positions,
            &density,
            &dq_dr,
            &dcn_dr,
            &d2q_dr,
            &d2cn_dr,
            Some(&multipoles),
            Some(&buffers),
            1.0e-4,
        )
        .unwrap();
        assert_eq!(streaming.nrows(), ndof);
        for a in 0..ndof {
            for b in 0..ndof {
                assert!(
                    (streaming[(a, b)] - hessian[(a, b)]).abs() < 1.0e-7,
                    "streaming vs one-call H[{a}][{b}]: {} vs {}",
                    streaming[(a, b)],
                    hessian[(a, b)]
                );
            }
        }

        // (c) Missing-buffer guard: absent AES buffers -> zero 3N x 3N.
        let zero = aes_molecular_frozen_density_hessian(
            &base, nat, &positions, &density, &dq_dr, &dcn_dr, &d2q_dr, &d2cn_dr, None, None,
            1.0e-4,
        )
        .unwrap();
        assert_eq!(zero.nrows(), ndof);
        assert_eq!(zero.ncols(), ndof);
        assert!(zero.max_abs() == 0.0);
        let zero_stream = aes_molecular_frozen_density_hessian_streaming(
            &base,
            nat,
            &positions,
            &density,
            &dq_dr,
            &dcn_dr,
            &d2q_dr,
            &d2cn_dr,
            Some(&multipoles),
            None,
            1.0e-4,
        )
        .unwrap();
        assert!(zero_stream.max_abs() == 0.0);
    }
}
