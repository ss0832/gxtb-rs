// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! FULLY-ANALYTIC frozen-density H0-anisotropy (dipole-field) Hessian -- the
//! closed-form replacement for the row-FD block (`frozen_h0aniso_molecular`,
//! kept as the gate reference).
//!
//! Per shell pair (left L on atom A, right R on atom B; symmetric-add
//! convention of the production builder) the energy contribution is a product
//! of SCALAR carriers:
//!
//! ```text
//!   onsite  (A == B == C): e = -sum_ax F_C[ax] * m_dip[ax]
//!   offsite (A != B):      e = -1/2 sum_ax [ F_A[ax] * m_dip[ax]
//!                                  + F_B[ax] * (m_dip[ax] + m_ov * shift[ax]) ]
//! ```
//!
//! with `m_p = w * Tr(P (x) B_p)` the density-contracted moment scalars
//! (`B_p` = the overlap / dipole moment blocks about origin = the LEFT center,
//! production shift operator `shifted_dipole = dipole + overlap * shift`,
//! `shift = center_L - center_R`, `w` the symmetric-add weight), and `F` the
//! classical per-atom dipole fields.
//!
//! Every carrier's first AND second geometry derivatives are exact:
//! - `m_p`: position channels via the per-pair moment derivative machinery
//!   (`spherical_moment_block_derivs` / `raw_spherical_moment_block_deriv2`,
//!   with the origin riding the LEFT atom), coefficient channels via the
//!   q-vSZP response / second-response substituted value blocks with the
//!   analytic EEQ / basis-CN drivers (the overlap-Hessian CC pattern);
//! - `F`: per (center, source) pair via the [`Trio2`] forward mode on the
//!   production damping formula (`1/2 (1 + erf(-alpha (r - ref))) * k * disp`);
//! - `shift`: linear in the positions (`d2shift = 0`).
//!
//! The pair energy is then differentiated by the exact product rule over the
//! carriers -- no finite difference anywhere.

use crate::error::{GxtbError, Result};
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::formula::forward2::Trio2;
use crate::hessian::overlap::RawOverlapHessianContext;
use crate::integrals::image_folds::{general_route_requested, image_displacements};
use crate::integrals::pair_curvature::{atomic_dipole_derivatives, moment_second_derivatives};
use crate::integrals::{
    GeneratedScfOptions, ShellBasis, build_h0_anisotropy_atom_field_derivatives,
    build_h0_anisotropy_atom_fields, build_h0_anisotropy_pair_parameters, cartesian_moment_block,
    raw_spherical_moment_block_deriv2, spherical_moment_block_derivs,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

/// Moment powers of the four scalar carriers: overlap + dipole x/y/z.
const POWERS: [[usize; 3]; 4] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// Weighted block trace `w * sum_ij P[L_i, R_j] * B[i][j]` with the
/// production symmetric-add convention (`w = 2` for distinct shells, `1` for
/// the same shell -- `add_symmetric_block` adds the transpose to the mirror
/// block unless the offsets coincide).
fn block_trace(density: &Matrix, left: &ShellBasis, right: &ShellBasis, block: &Matrix) -> f64 {
    let w = if left.ao_offset == right.ao_offset {
        1.0
    } else {
        2.0
    };
    let mut acc = 0.0;
    for i in 0..left.ao_count {
        for j in 0..right.ao_count {
            acc += density[(left.ao_offset + i, right.ao_offset + j)] * block[(i, j)];
        }
    }
    w * acc
}

/// Spherical moment value block with substituted contraction coefficients.
fn moment_value_block(
    left: &ShellBasis,
    left_coeff: &[f64],
    right: &ShellBasis,
    right_coeff: &[f64],
    origin: [f64; 3],
    power: [usize; 3],
) -> Result<Matrix> {
    let cart = cartesian_moment_block(
        &left.cartesian_functions(left_coeff),
        &right.cartesian_functions(right_coeff),
        origin,
        power,
    )?;
    spherical_overlap_from_cartesian(&cart, left.angular_momentum, right.angular_momentum)
}

/// The exact first + second geometry derivatives of ONE pair's four moment
/// scalars `m_p` (overlap + dipole x/y/z about origin = the left center).
struct PairMomentScalars {
    m: [f64; 4],
    dm: [Vec<f64>; 4],
    d2m: [Matrix; 4],
}

#[allow(clippy::too_many_arguments)]
fn pair_moment_scalars(
    left: &ShellBasis,
    right: &ShellBasis,
    density: &Matrix,
    nat: usize,
    dq_dr: &[Vec<f64>],
    dcn_dr: &[Vec<f64>],
    d2q_dr: &[Vec<Vec<f64>>],
    d2cn_dr: &[Vec<Vec<f64>>],
) -> Result<PairMomentScalars> {
    let ndof = 3 * nat;
    let origin = left.center;
    let atom_a = left.atom_index;
    let atom_b = right.atom_index;
    let mut m = [0.0f64; 4];
    let mut dm: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; ndof]);
    let mut d2m: [Matrix; 4] = std::array::from_fn(|_| Matrix::zeros(ndof, ndof));

    // Coefficient-response drivers of the two shell atoms.
    let sq_l = &dq_dr[atom_a];
    let scn_l = &dcn_dr[atom_a];
    let sq_r = &dq_dr[atom_b];
    let scn_r = &dcn_dr[atom_b];
    let second_left = left
        .second_response
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("need_hessian shells required".to_string()))?;
    let second_right = right
        .second_response
        .as_ref()
        .ok_or_else(|| GxtbError::InvalidInput("need_hessian shells required".to_string()))?;

    for (p, power) in POWERS.iter().enumerate() {
        // Base value.
        let base = moment_value_block(
            left,
            &left.coefficients,
            right,
            &right.coefficients,
            origin,
            *power,
        )?;
        m[p] = block_trace(density, left, right, &base);

        // ---- position channels (translation-invariant for a same-atom pair:
        // centers A, B and the origin all ride the one atom, so they vanish).
        if atom_a != atom_b {
            let (d_a, d_b, d_o) = spherical_moment_block_derivs(
                left,
                &left.coefficients,
                right,
                &right.coefficients,
                origin,
                *power,
            )?;
            let mut ta = [0.0f64; 3]; // d/d(atom A) = dA + dO (origin rides A)
            let mut tb = [0.0f64; 3];
            for ax in 0..3 {
                ta[ax] = block_trace(density, left, right, &d_a[ax])
                    + block_trace(density, left, right, &d_o[ax]);
                tb[ax] = block_trace(density, left, right, &d_b[ax]);
                dm[p][3 * atom_a + ax] += ta[ax];
                dm[p][3 * atom_b + ax] += tb[ax];
            }
            // Position second derivatives: fold the six center/origin families
            // into the two effective atoms (A_tot = A + O, B).
            let [h_aa, h_ab, h_ao, h_bb, h_bo, h_oo] =
                raw_spherical_moment_block_deriv2(left, right, origin, *power)?;
            let tr9 = |family: &Vec<Matrix>, a: usize, b: usize| -> f64 {
                block_trace(density, left, right, &family[3 * a + b])
            };
            for a in 0..3 {
                for b in 0..3 {
                    // (A_tot, A_tot) = AA + AO + OA + OO.
                    let aa =
                        tr9(&h_aa, a, b) + tr9(&h_ao, a, b) + tr9(&h_ao, b, a) + tr9(&h_oo, a, b);
                    d2m[p][(3 * atom_a + a, 3 * atom_a + b)] += aa;
                    // (A_tot, B) = AB + OB (OB = the (B, O) family transposed).
                    let ab = tr9(&h_ab, a, b) + tr9(&h_bo, b, a);
                    d2m[p][(3 * atom_a + a, 3 * atom_b + b)] += ab;
                    d2m[p][(3 * atom_b + b, 3 * atom_a + a)] += ab;
                    // (B, B).
                    d2m[p][(3 * atom_b + a, 3 * atom_b + b)] += tr9(&h_bb, a, b);
                }
            }
        }

        // ---- coefficient-response channels (dense in the drivers).
        // First-response value blocks (dm) + PC (position x coefficient) +
        // driver-second contributions; then the CC second-response blocks.
        let mut resp_sets: Vec<(&[f64], &[f64], &[f64], &[Vec<f64>], usize)> = Vec::new();
        // (left substituted, right substituted, sigma-first, d2 driver, driver atom)
        if left.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
            resp_sets.push((
                &left.response.dcoeff_dq,
                &right.coefficients,
                sq_l,
                &d2q_dr[atom_a],
                atom_a,
            ));
        }
        if left.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
            resp_sets.push((
                &left.response.dcoeff_dcn,
                &right.coefficients,
                scn_l,
                &d2cn_dr[atom_a],
                atom_a,
            ));
        }
        if right.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
            resp_sets.push((
                &left.coefficients,
                &right.response.dcoeff_dq,
                sq_r,
                &d2q_dr[atom_b],
                atom_b,
            ));
        }
        if right.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
            resp_sets.push((
                &left.coefficients,
                &right.response.dcoeff_dcn,
                scn_r,
                &d2cn_dr[atom_b],
                atom_b,
            ));
        }
        for (cl, cr, sigma, d2sigma, _atom) in &resp_sets {
            let value = block_trace(
                density,
                left,
                right,
                &moment_value_block(left, cl, right, cr, origin, *power)?,
            );
            // dm and the driver-second contribution to d2m.
            for a in 0..ndof {
                if sigma[a] != 0.0 {
                    dm[p][a] += value * sigma[a];
                }
                for b in 0..ndof {
                    let d2 = d2sigma[a][b];
                    if d2 != 0.0 {
                        d2m[p][(a, b)] += value * d2;
                    }
                }
            }
            // PC channel: the position derivative of the response block, both
            // orderings (vanishes for a same-atom pair by translation
            // invariance, as above).
            if atom_a != atom_b {
                let (d_a, d_b, d_o) =
                    spherical_moment_block_derivs(left, cl, right, cr, origin, *power)?;
                for ax in 0..3 {
                    let ta = block_trace(density, left, right, &d_a[ax])
                        + block_trace(density, left, right, &d_o[ax]);
                    let tb = block_trace(density, left, right, &d_b[ax]);
                    for b in 0..ndof {
                        let s = sigma[b];
                        if s == 0.0 {
                            continue;
                        }
                        d2m[p][(3 * atom_a + ax, b)] += ta * s;
                        d2m[p][(b, 3 * atom_a + ax)] += ta * s;
                        d2m[p][(3 * atom_b + ax, b)] += tb * s;
                        d2m[p][(b, 3 * atom_b + ax)] += tb * s;
                    }
                }
            }
        }
        // CC: coefficient second-response value blocks (per side) + the
        // left x right bilinear first-response cross blocks.
        let cc_value = |cl: &[f64], cr: &[f64]| -> Result<f64> {
            Ok(block_trace(
                density,
                left,
                right,
                &moment_value_block(left, cl, right, cr, origin, *power)?,
            ))
        };
        let add_outer = |value: f64, u: &[f64], v: &[f64], d2m_p: &mut Matrix| {
            if value == 0.0 {
                return;
            }
            for a in 0..ndof {
                if u[a] == 0.0 && v[a] == 0.0 {
                    continue;
                }
                for b in 0..ndof {
                    d2m_p[(a, b)] += value * (u[a] * v[b] + v[a] * u[b]);
                }
            }
        };
        // Same-side second responses: value * (sigma_x (x) sigma_y symmetrized;
        // for the pure terms the symmetrized outer double-counts, so halve).
        let l_q2 = cc_value(&second_left.d2coeff_dq2, &right.coefficients)?;
        let l_qcn = cc_value(&second_left.d2coeff_dqdcn, &right.coefficients)?;
        let l_cn2 = cc_value(&second_left.d2coeff_dcn2, &right.coefficients)?;
        add_outer(0.5 * l_q2, sq_l, sq_l, &mut d2m[p]);
        add_outer(l_qcn, sq_l, scn_l, &mut d2m[p]);
        add_outer(0.5 * l_cn2, scn_l, scn_l, &mut d2m[p]);
        let r_q2 = cc_value(&left.coefficients, &second_right.d2coeff_dq2)?;
        let r_qcn = cc_value(&left.coefficients, &second_right.d2coeff_dqdcn)?;
        let r_cn2 = cc_value(&left.coefficients, &second_right.d2coeff_dcn2)?;
        add_outer(0.5 * r_q2, sq_r, sq_r, &mut d2m[p]);
        add_outer(r_qcn, sq_r, scn_r, &mut d2m[p]);
        add_outer(0.5 * r_cn2, scn_r, scn_r, &mut d2m[p]);
        // Bilinear left x right first responses.
        let b_qq = cc_value(&left.response.dcoeff_dq, &right.response.dcoeff_dq)?;
        let b_qcn = cc_value(&left.response.dcoeff_dq, &right.response.dcoeff_dcn)?;
        let b_cnq = cc_value(&left.response.dcoeff_dcn, &right.response.dcoeff_dq)?;
        let b_cncn = cc_value(&left.response.dcoeff_dcn, &right.response.dcoeff_dcn)?;
        add_outer(b_qq, sq_l, sq_r, &mut d2m[p]);
        add_outer(b_qcn, sq_l, scn_r, &mut d2m[p]);
        add_outer(b_cnq, scn_l, sq_r, &mut d2m[p]);
        add_outer(b_cncn, scn_l, scn_r, &mut d2m[p]);
    }

    Ok(PairMomentScalars { m, dm, d2m })
}

/// The classical per-atom dipole fields with exact dense first AND second
/// geometry derivatives ([`Trio2`] on the production damping formula per
/// (center, source) pair; the first derivatives mirror
/// [`build_h0_anisotropy_atom_field_derivatives`] exactly).
struct AtomFieldDerivatives {
    value: Vec<[f64; 3]>,
    /// `d[atom][axis][dof]`.
    d: Vec<[Vec<f64>; 3]>,
    /// `d2[atom][axis]` as `3N x 3N`.
    d2: Vec<[Matrix; 3]>,
}

fn atom_field_derivatives(
    parameters: &ParameterStore,
    molecule: &Molecule,
) -> Result<AtomFieldDerivatives> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    let mut d2: Vec<[Matrix; 3]> = (0..nat)
        .map(|_| std::array::from_fn(|_| Matrix::zeros(ndof, ndof)))
        .collect();
    let (value, d) = for_each_field_curvature(parameters, molecule, |center, source, axis, h| {
        add_pair_curvature(&mut d2[center][axis], center, source, h, 1.0);
    })?;
    Ok(AtomFieldDerivatives { value, d, d2 })
}

/// Adds `factor · h`, the second derivative by `R_center − R_source`.
fn add_pair_curvature(
    target: &mut Matrix,
    center: usize,
    source: usize,
    h: &[[f64; 3]; 3],
    factor: f64,
) {
    for u in 0..3 {
        for v in 0..3 {
            let h = factor * h[u][v];
            if h == 0.0 {
                continue;
            }
            target[(3 * center + u, 3 * center + v)] += h;
            target[(3 * center + u, 3 * source + v)] -= h;
            target[(3 * source + u, 3 * center + v)] -= h;
            target[(3 * source + u, 3 * source + v)] += h;
        }
    }
}

/// The dipole fields and their first derivatives; the second derivative of
/// every component of the field at `center` from an image of `source` goes to
/// `curvature(center, source, axis, ∂²)`.
#[allow(clippy::type_complexity)]
fn for_each_field_curvature(
    parameters: &ParameterStore,
    molecule: &Molecule,
    mut curvature: impl FnMut(usize, usize, usize, &[[f64; 3]; 3]),
) -> Result<(Vec<[f64; 3]>, Vec<[Vec<f64>; 3]>)> {
    let view = parameters.gxtb();
    let pair_parameters = build_h0_anisotropy_pair_parameters(molecule, &view)?;
    let nat = molecule.len();
    let ndof = 3 * nat;
    let value = build_h0_anisotropy_atom_fields(molecule, &pair_parameters)?;
    let d_raw = build_h0_anisotropy_atom_field_derivatives(molecule, &pair_parameters)?;
    let mut d: Vec<[Vec<f64>; 3]> = (0..nat)
        .map(|_| std::array::from_fn(|_| vec![0.0; ndof]))
        .collect();
    for (component, per_atom) in d_raw.iter().enumerate() {
        for (atom, field) in per_atom.iter().enumerate() {
            for axis in 0..3 {
                d[atom][axis][component] = field[axis];
            }
        }
    }
    let field_translations = match molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            crate::integrals::H0_ANISOTROPY_FIELD_CUTOFF,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?
        .into_iter()
        .map(|image| Some(image.translation))
        .collect::<Vec<_>>(),
        None => vec![None],
    };
    for translation in &field_translations {
        for center in 0..nat {
            for source in 0..nat {
                if center == source {
                    continue;
                }
                let base = molecule.displacement(center, source);
                let disp = match translation {
                    Some(t) => std::array::from_fn(|axis| base[axis] + t[axis]),
                    None => base,
                };
                if translation.is_some() {
                    let r2: f64 = disp.iter().map(|v| v * v).sum();
                    if r2 <= 1e-24 || r2.sqrt() > crate::integrals::H0_ANISOTROPY_FIELD_CUTOFF {
                        continue;
                    }
                }
                let k = pair_parameters.dipole_scales[(center, source)];
                let reference = pair_parameters.reference_distances[(center, source)];
                let alpha = pair_parameters.alpha;
                // f_ax(disp) = k * damping(r) * disp[ax];
                // damping = 1/2 (1 + erf(-alpha (r - ref))).
                let dv = [
                    Trio2::variable(disp[0], 0),
                    Trio2::variable(disp[1], 1),
                    Trio2::variable(disp[2], 2),
                ];
                let r2 = dv[0].mul(dv[0]).add(dv[1].mul(dv[1])).add(dv[2].mul(dv[2]));
                if r2.v <= 1.0e-28 {
                    continue;
                }
                let r = r2.sqrt();
                let damping = r
                    .sub(Trio2::constant(reference))
                    .scale(-alpha)
                    .erf()
                    .add(Trio2::constant(1.0))
                    .scale(0.5);
                for axis in 0..3 {
                    // Production accumulates fields[center] -= field.
                    let f = damping.mul(dv[axis]).scale(-k);
                    // Chain to Cartesian: d(disp)/d(center) = +1, /d(source) = -1
                    // (the convention the production first derivatives use).
                    curvature(center, source, axis, &f.h);
                }
            }
        }
    }
    Ok((value, d))
}

/// FULLY-ANALYTIC frozen-density H0-anisotropy Hessian (`3N x 3N`).
pub(crate) fn h0_anisotropy_frozen_density_hessian_analytic(
    context: &RawOverlapHessianContext,
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
) -> Result<Matrix> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    // Attribution section for the Hessian profile (the H0-anisotropy term
    // had no scope); the explicit drop closes the section.
    let h0_aniso_scope = crate::profiler::profile_scope("hessian.frozen.h0_aniso");
    // A literal AO-matrix override with zero coordinate derivatives is a
    // constant operator, whose frozen-density Cartesian Hessian is zero.
    if let Some(input) = options.h0_anisotropy.as_ref() {
        if input
            .derivatives
            .iter()
            .all(|m| m.data().iter().all(|&x| x == 0.0))
        {
            return Ok(Matrix::zeros(ndof, ndof));
        }
    }
    if let Some(hessian) = kernel_hessian(context, parameters, molecule, density)? {
        return Ok(hessian);
    }
    let shells = context.shells();
    let dq_dr = context.basis_charge_derivatives();
    let dcn_dr = context.basis_cn_derivatives();
    let d2q_dr = context.basis_charge_second_derivatives();
    let d2cn_dr = context.basis_cn_second_derivatives();
    let fields = atom_field_derivatives(parameters, molecule)?;
    let mut hessian = Matrix::zeros(ndof, ndof);

    // c * F[ax] * m: the exact product-rule accumulation.
    let add_product = |hessian: &mut Matrix,
                       c: f64,
                       f: f64,
                       df: &[f64],
                       d2f: &Matrix,
                       m: f64,
                       dm: &[f64],
                       d2m: &Matrix| {
        for a in 0..ndof {
            for b in 0..ndof {
                hessian[(a, b)] +=
                    c * (f * d2m[(a, b)] + d2f[(a, b)] * m + df[a] * dm[b] + dm[a] * df[b]);
            }
        }
    };

    // Independent shell pairs (upper triangle) -> one accumulator per FIXED
    // chunk of the pair list, then a sequential sum in chunk order.
    // `pair_moment_scalars` (the per-pair moment block builds) is the cost;
    // `add_product` writes only into the chunk-local `acc`.
    //
    // The partition is fixed ON PURPOSE. `f64` addition is not associative, so
    // the value of this block depends on how the pair list is grouped between
    // accumulators, and `rayon`'s own `fold`/`reduce` does not fix that
    // grouping: its splitter starts at `current_num_threads()` and splits
    // FURTHER every time a job is stolen, so the group boundaries move with the
    // pool size and with whatever contention the machine is under. The block
    // was measured to move 1144 of a 12-atom fixture's 1296 elements between a
    // 1-thread and a 2-thread pool (worst 1.7e-18 on a scale of 1.1e-3), which
    // made the whole frozen Hessian — and every `to_bits` gate downstream of
    // it, `response::geometry_density`'s cached-vs-uncached comparison of two
    // pipeline runs above all — non-reproducible run to run. `par_chunks` plus
    // an order-preserving `collect` gives the same grouping at every thread
    // count, and the earlier claim that "the reduce is an exact matrix sum
    // (value-preserving)" is only true of THIS form. Gated by
    // `the_pair_reduction_is_bit_identical_at_every_thread_count`.
    //
    // Peak extra memory is `REDUCTION_CHUNKS` dense `3N x 3N` matrices, the
    // same order as the per-leaf accumulators the old fold allocated.
    use rayon::prelude::*;
    const REDUCTION_CHUNKS: usize = 32;
    let nshell = shells.len();
    let pair_images = match molecule.cell() {
        Some(cell) => Some(crate::periodic::lattice_translations_within(
            cell,
            crate::integrals::H0_ANISOTROPY_IMAGE_CUTOFF,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?),
        None => None,
    };
    let mut pairs = Vec::new();
    for left_index in 0..nshell {
        for right_index in left_index..nshell {
            if let Some(images) = &pair_images {
                for image in images {
                    let left = &shells[left_index];
                    let right = &shells[right_index];
                    let onsite = image.is_home() && left.atom_index == right.atom_index;
                    let distance = (0..3)
                        .map(|axis| {
                            (left.center[axis] - (right.center[axis] + image.translation[axis]))
                                .powi(2)
                        })
                        .sum::<f64>()
                        .sqrt();
                    if onsite || distance <= crate::integrals::H0_ANISOTROPY_IMAGE_CUTOFF {
                        pairs.push((left_index, right_index, Some(image.translation), onsite));
                    }
                }
            } else {
                pairs.push((
                    left_index,
                    right_index,
                    None,
                    shells[left_index].atom_index == shells[right_index].atom_index,
                ));
            }
        }
    }
    let chunk_len = pairs.len().div_ceil(REDUCTION_CHUNKS).max(1);
    let partials = pairs
        .par_chunks(chunk_len)
        .map(|chunk| -> Result<Matrix> {
            let mut acc = Matrix::zeros(ndof, ndof);
            for &(left_index, right_index, translation, onsite) in chunk {
                let left = &shells[left_index];
                let shifted;
                let right = if let Some(t) = translation {
                    let mut image = shells[right_index].clone();
                    image.center = std::array::from_fn(|axis| image.center[axis] + t[axis]);
                    shifted = image;
                    &shifted
                } else {
                    &shells[right_index]
                };
                let atom_a = left.atom_index;
                let atom_b = right.atom_index;
                let scalars =
                    pair_moment_scalars(left, right, density, nat, dq_dr, dcn_dr, d2q_dr, d2cn_dr)?;
                if onsite {
                    // onsite: e = -sum_ax F_C[ax] * m_dip[ax].
                    for ax in 0..3 {
                        add_product(
                            &mut acc,
                            -1.0,
                            fields.value[atom_a][ax],
                            &fields.d[atom_a][ax],
                            &fields.d2[atom_a][ax],
                            scalars.m[1 + ax],
                            &scalars.dm[1 + ax],
                            &scalars.d2m[1 + ax],
                        );
                    }
                } else {
                    let shift = [
                        left.center[0] - right.center[0],
                        left.center[1] - right.center[1],
                        left.center[2] - right.center[2],
                    ];
                    for ax in 0..3 {
                        // -1/2 F_A[ax] m_dip[ax]  and  -1/2 F_B[ax] m_dip[ax].
                        for atom_f in [atom_a, atom_b] {
                            add_product(
                                &mut acc,
                                -0.5,
                                fields.value[atom_f][ax],
                                &fields.d[atom_f][ax],
                                &fields.d2[atom_f][ax],
                                scalars.m[1 + ax],
                                &scalars.dm[1 + ax],
                                &scalars.d2m[1 + ax],
                            );
                        }
                        // -1/2 F_B[ax] * shift[ax] * m_ov (triple product; shift is
                        // LINEAR: dshift = +1 on A, -1 on B, d2shift = 0).
                        let f = fields.value[atom_b][ax];
                        let df = &fields.d[atom_b][ax];
                        let d2f = &fields.d2[atom_b][ax];
                        let s = shift[ax];
                        let m = scalars.m[0];
                        let dm = &scalars.dm[0];
                        let d2m = &scalars.d2m[0];
                        let c = -0.5;
                        // Terms with the shift held fixed.
                        add_product(&mut acc, c * s, f, df, d2f, m, dm, d2m);
                        // Terms with one shift derivative: (F dm + dF m) (x) dshift
                        // + dshift (x) (F dm + dF m).
                        let col_a = 3 * atom_a + ax;
                        let col_b = 3 * atom_b + ax;
                        for a in 0..ndof {
                            let g = c * (f * dm[a] + df[a] * m);
                            if g == 0.0 {
                                continue;
                            }
                            acc[(a, col_a)] += g;
                            acc[(col_a, a)] += g;
                            acc[(a, col_b)] -= g;
                            acc[(col_b, a)] -= g;
                        }
                    }
                }
            }
            Ok(acc)
        })
        .collect::<Result<Vec<Matrix>>>()?;
    for partial in &partials {
        hessian.add_assign(partial)?;
    }
    drop(h0_aniso_scope);
    Ok(hessian)
}

/// The same Hessian by atoms instead of shell pairs: the energy is
/// `−Σ_I F_I · D_I` with the dipole `D_I` of the functions of atom `I` about
/// that atom, so
///
/// ```text
///   ∂²E = −Σ_I [ F_I · ∂²D_I + D_I · ∂²F_I + ∂F_Iᵀ ∂D_I + ∂D_Iᵀ ∂F_I ].
/// ```
///
/// `None` where the image kernels do not apply.
fn kernel_hessian(
    context: &RawOverlapHessianContext,
    parameters: &ParameterStore,
    molecule: &Molecule,
    density: &Matrix,
) -> Result<Option<Matrix>> {
    if general_route_requested() {
        return Ok(None);
    }
    let (nat, ndof) = (molecule.len(), 3 * molecule.len());
    let cutoff = crate::integrals::H0_ANISOTROPY_IMAGE_CUTOFF;
    let images = match molecule.cell() {
        Some(cell) => crate::periodic::lattice_translations_within(
            cell,
            cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?,
        None => crate::periodic::HOME_IMAGE.to_vec(),
    };
    let displacements = |left: &ShellBasis, right: &ShellBasis| -> Vec<[f64; 3]> {
        image_displacements(left.center, right.center, &images)
            .filter(|(image, _, r2)| {
                let onsite = image.is_home() && left.atom_index == right.atom_index;
                onsite || molecule.cell().is_none() || r2.sqrt() <= cutoff
            })
            .map(|(_, displacement, _)| displacement)
            .collect()
    };
    let (shells, drivers) = (context.shells(), context.drivers());
    let Some((dipoles, slopes)) =
        atomic_dipole_derivatives(shells, nat, density, drivers, displacements)?
    else {
        return Ok(None);
    };
    let mut hessian = Matrix::zeros(ndof, ndof);
    let (fields, field_slopes) =
        for_each_field_curvature(parameters, molecule, |center, source, axis, h| {
            add_pair_curvature(&mut hessian, center, source, h, -dipoles[center][axis]);
        })?;
    let operators: Vec<Vec<([usize; 3], f64)>> = fields
        .iter()
        .map(|field| POWERS[1..].iter().zip(field).map(|(&power, f)| (power, -f)).collect())
        .collect();
    let Some(integrals) =
        moment_second_derivatives(shells, nat, density, &operators, drivers, displacements)?
    else {
        return Ok(None);
    };
    hessian.add_assign(&integrals)?;
    let mut rows = Matrix::zeros(ndof, ndof);
    for (atom, field) in field_slopes.iter().enumerate() {
        for (axis, row) in field.iter().enumerate() {
            for (dof, value) in row.iter().enumerate() {
                rows[(3 * atom + axis, dof)] = -value;
            }
        }
    }
    let cross = rows.transpose().mul(&slopes)?;
    hessian.add_assign(&cross)?;
    hessian.add_assign(&cross.transpose())?;
    Ok(Some(hessian))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;

    /// DECISIVE gate: the fully-analytic H0-anisotropy frozen Hessian vs the
    /// semi-analytic row-FD reference on water. Agreement is limited only by
    /// the reference's central-difference truncation.
    #[test]
    fn h0_anisotropy_analytic_matches_row_fd() {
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
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        assert!(options.include_h0_anisotropy, "H0 anisotropy default on");
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &options, 1.0e-3)
                .expect("overlap context");
        let analytic = h0_anisotropy_frozen_density_hessian_analytic(
            &context,
            calc.parameters(),
            &molecule,
            &options,
            &density,
        )
        .expect("analytic H0-aniso Hessian");
        let reference =
            super::super::frozen_h0aniso_molecular::h0_anisotropy_frozen_density_hessian_semianalytic(
                &calc, &molecule, &options, &density, 1.0e-3,
            )
            .expect("row-FD reference");
        let mut worst = 0.0_f64;
        for a in 0..analytic.nrows() {
            for b in 0..analytic.ncols() {
                worst = worst.max((analytic[(a, b)] - reference[(a, b)]).abs());
            }
        }
        eprintln!("H0-aniso analytic vs row-FD reference: {worst:.3e}");
        assert!(worst < 5.0e-6, "H0-aniso analytic mismatch {worst:.3e}");
    }

    /// A cluster of rigid, well-separated water monomers: enough shell pairs
    /// that the pair loop below is split more than once by any pool size.
    fn water_cluster(monomers: usize) -> Molecule {
        let reference = [
            (8_u8, [0.0, 0.0, 0.0]),
            (1_u8, [0.13, 1.43, 1.06]),
            (1_u8, [-0.17, -1.40, 1.05]),
        ];
        let spacing = 12.0_f64;
        let mut atoms = Vec::with_capacity(3 * monomers);
        for index in 0..monomers {
            let shift = [
                spacing * (index % 2) as f64,
                spacing * ((index / 2) % 2) as f64,
                spacing * (index / 4) as f64,
            ];
            for (atomic_number, position) in reference {
                atoms.push(Atom {
                    atomic_number,
                    position: [
                        position[0] + shift[0],
                        position[1] + shift[1],
                        position[2] + shift[2],
                    ],
                });
            }
        }
        Molecule::new(atoms, 0).expect("water cluster")
    }

    /// REGRESSION GATE for the pair-loop reduction: the block must be the same
    /// `f64` BIT FOR BIT at every rayon pool size.
    ///
    /// The pair loop sums one dense `3N x 3N` contribution per shell pair, and
    /// `f64` addition is not associative, so the value depends on HOW the pair
    /// list is partitioned between accumulators. The reduction therefore has to
    /// partition it in a way that no runtime decision can move. `rayon`'s own
    /// `fold`/`reduce` does not: its splitter starts at `current_num_threads()`
    /// and splits FURTHER whenever a job is stolen, so the groupings — and with
    /// them the last bits of the Hessian — depend on the pool size and on
    /// whatever contention the machine happens to be under.
    ///
    /// Running the identical input under several pool sizes turns that into a
    /// deterministic falsifier: with the old `par_iter().try_fold(..)
    /// .try_reduce(..)` this test fails on the very first differing size, and
    /// with the fixed chunking it cannot fail at all. The moved bits are tiny
    /// in value, but the frozen Hessian feeds `response::geometry_density`'s
    /// `to_bits` cache gates, which compare two whole pipeline runs and cannot
    /// absorb a single moved bit.
    #[test]
    fn the_pair_reduction_is_bit_identical_at_every_thread_count() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calc = crate::calculator::GxtbCalculator::new(parameters);
        let molecule = water_cluster(4);
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &options, 1.0e-3)
                .expect("overlap context");
        let block = |threads: usize| -> Matrix {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("rayon pool")
                .install(|| {
                    h0_anisotropy_frozen_density_hessian_analytic(
                        &context,
                        calc.parameters(),
                        &molecule,
                        &options,
                        &density,
                    )
                    .expect("analytic H0-aniso Hessian")
                })
        };

        let reference = block(1);
        // NON-VACUITY: an identically-zero block would make every comparison
        // below agree trivially.
        let scale = reference
            .data()
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        assert!(
            scale > 1.0e-6,
            "the H0-anisotropy block collapsed ({scale:e}) — the bit gate would be vacuous"
        );

        for threads in [2usize, 3, 5, 8, 16] {
            let other = block(threads);
            let mut moved = 0usize;
            let mut worst = 0.0_f64;
            for (a, b) in reference.data().iter().zip(other.data().iter()) {
                if a.to_bits() != b.to_bits() {
                    moved += 1;
                    worst = worst.max((a - b).abs());
                }
            }
            assert_eq!(
                moved,
                0,
                "H0-anisotropy frozen Hessian: {moved} of {} elements moved between a 1-thread \
                 and a {threads}-thread pool (worst {worst:e} on a scale of {scale:e}) — the pair \
                 reduction is not order-deterministic",
                reference.data().len()
            );
        }
    }
}
