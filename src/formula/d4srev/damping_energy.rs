// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! BJ/screened/zero dampings and the two-body + ATM three-body energy/gradient kernels.

use super::*;
use crate::jet::{LhsOps, Scalar};

pub fn d4_pair_coefficients(c6: f64, r4r2_a: f64, r4r2_b: f64) -> D4PairCoefficients {
    let c8 = 3.0 * c6 * r4r2_a * r4r2_b;
    let rdamp = (3.0 * r4r2_a * r4r2_b).sqrt();
    let drdamp_dr4r2_a = if r4r2_a.abs() <= 1.0e-30 {
        0.0
    } else {
        0.5 * rdamp / r4r2_a
    };
    let drdamp_dr4r2_b = if r4r2_b.abs() <= 1.0e-30 {
        0.0
    } else {
        0.5 * rdamp / r4r2_b
    };
    D4PairCoefficients {
        c8,
        rdamp,
        dc8_dc6: 3.0 * r4r2_a * r4r2_b,
        dc8_dr4r2_a: 3.0 * c6 * r4r2_b,
        dc8_dr4r2_b: 3.0 * c6 * r4r2_a,
        drdamp_dr4r2_a,
        drdamp_dr4r2_b,
    }
}

pub fn d4_three_body_rational_damping(
    r_ab: f64,
    r_ac: f64,
    r_bc: f64,
    rdamp_ab: f64,
    rdamp_ac: f64,
    rdamp_bc: f64,
    a1: f64,
    a2: f64,
) -> (f64, [f64; 3]) {
    let (f_ab, df_ab) = d4_three_body_pair_damping(r_ab, rdamp_ab, a1, a2);
    let (f_ac, df_ac) = d4_three_body_pair_damping(r_ac, rdamp_ac, a1, a2);
    let (f_bc, df_bc) = d4_three_body_pair_damping(r_bc, rdamp_bc, a1, a2);
    (
        f_ab * f_ac * f_bc,
        [
            df_ab * f_ac * f_bc,
            f_ab * df_ac * f_bc,
            f_ab * f_ac * df_bc,
        ],
    )
}

pub fn d4_three_body_pair_damping(r: f64, rdamp: f64, a1: f64, a2: f64) -> (f64, f64) {
    let r0 = a1 * rdamp + a2;
    let r3 = r.powi(3);
    let r0_3 = r0.powi(3);
    let denominator = r3 + r0_3;
    if denominator.abs() <= 1.0e-30 {
        return (0.0, 0.0);
    }
    let value = r3 / denominator;
    let derivative = 3.0 * r.powi(2) * r0_3 / denominator.powi(2);
    (value, derivative)
}

/// The ATM three-body `C9 = −√(C6_ab·C6_ac·C6_bc)` coefficient and its
/// gradient/Hessian in the three pair coefficients `(C6_ab, C6_ac, C6_bc)` — the
/// descriptor-coupling part of the ATM three-body Hessian (each `C6` is itself a
/// function of a pair's `(q, CN)` via [`d4_c6_second_derivatives`]). Since
/// `C9 = −√(∏ C6)`, `∂C9/∂C6_ab = ½ C9/C6_ab`, `∂²C9/∂C6_ab² = −¼ C9/C6_ab²`, and
/// the mixed `∂²C9/∂C6_ab∂C6_ac = ¼ C9/(C6_ab C6_ac)`. Degenerate (`C6 ≤ 0`) pair
/// coefficients zero the corresponding derivatives (matching [`d4_three_body_c9`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4ThreeBodyC9SecondDerivatives {
    pub value: f64,
    /// `∂C9/∂C6`, order `(C6_ab, C6_ac, C6_bc)`.
    pub gradient: [f64; 3],
    /// `∂²C9/∂C6²`, symmetric.
    pub hessian: [[f64; 3]; 3],
}

pub fn d4_three_body_c9_second_derivatives(
    c6_ab: f64,
    c6_ac: f64,
    c6_bc: f64,
) -> D4ThreeBodyC9SecondDerivatives {
    let c9 = -(c6_ab * c6_ac * c6_bc).abs().sqrt();
    let c6 = [c6_ab, c6_ac, c6_bc];
    let mut gradient = [0.0f64; 3];
    let mut hessian = [[0.0f64; 3]; 3];
    for a in 0..3 {
        if c6[a].abs() <= 1.0e-30 {
            continue;
        }
        gradient[a] = 0.5 * c9 / c6[a];
        for b in 0..3 {
            if c6[b].abs() <= 1.0e-30 {
                continue;
            }
            hessian[a][b] = if a == b {
                -0.25 * c9 / (c6[a] * c6[a])
            } else {
                0.25 * c9 / (c6[a] * c6[b])
            };
        }
    }
    D4ThreeBodyC9SecondDerivatives {
        value: c9,
        gradient,
        hessian,
    }
}

pub fn d4_three_body_c9(c6_ab: f64, c6_ac: f64, c6_bc: f64) -> D4ThreeBodyCoefficient {
    let product = c6_ab * c6_ac * c6_bc;
    let c9 = -product.abs().sqrt();
    D4ThreeBodyCoefficient {
        c9,
        dc9_dc6_ab: dc9_dc6(c9, c6_ab),
        dc9_dc6_ac: dc9_dc6(c9, c6_ac),
        dc9_dc6_bc: dc9_dc6(c9, c6_bc),
    }
}

pub(crate) fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

pub fn d4_two_body_rational_energy(
    r: f64,
    c6: f64,
    c8: f64,
    rdamp: f64,
    s6: f64,
    s8: f64,
    a1: f64,
    a2: f64,
) -> D4TwoBodyEnergy {
    let r0 = a1 * rdamp + a2;
    let r6 = r.powi(6);
    let r8 = r.powi(8);
    let d6 = r6 + r0.powi(6);
    let d8 = r8 + r0.powi(8);
    let e6 = -s6 * c6 / d6;
    let e8 = -s8 * c8 / d8;
    let d_r = s6 * c6 * 6.0 * r.powi(5) / d6.powi(2) + s8 * c8 * 8.0 * r.powi(7) / d8.powi(2);
    let d_r0 = s6 * c6 * 6.0 * r0.powi(5) / d6.powi(2) + s8 * c8 * 8.0 * r0.powi(7) / d8.powi(2);
    D4TwoBodyEnergy {
        energy: e6 + e8,
        d_r,
        d_c6: -s6 / d6,
        d_c8: -s8 / d8,
        d_rdamp: d_r0 * a1,
    }
}

/// Radial curvature of the D4 two-body **rational** (Becke-Johnson) dispersion.
/// The pair energy is LINEAR in `c6` (with `c8 = κ c6`, `κ = 3 r4r2_i r4r2_j`
/// element-constant, and `rdamp` geometry-independent): `E = −c6 · G(r)`,
/// `G(r) = s6/d6 + s8 κ/d8`, `d6 = r⁶ + r0⁶`, `d8 = r⁸ + r0⁸`, `r0 = a1·rdamp+a2`.
/// This returns `G, G', G''` — everything the analytic Hessian needs on the
/// distance channel (the `c6` channel is handled by the composition below).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4TwoBodyRationalRadial {
    /// `G(r)` such that `E = −c6·G` (`= −∂E/∂c6`).
    pub g: f64,
    pub dg_dr: f64,
    pub d2g_dr2: f64,
}

pub fn d4_two_body_rational_radial_second_derivatives(
    r: f64,
    s6: f64,
    s8: f64,
    kappa: f64,
    rdamp: f64,
    a1: f64,
    a2: f64,
) -> D4TwoBodyRationalRadial {
    let r0 = a1 * rdamp + a2;
    let d6 = r.powi(6) + r0.powi(6);
    let d8 = r.powi(8) + r0.powi(8);
    let d6p = 6.0 * r.powi(5);
    let d6pp = 30.0 * r.powi(4);
    let d8p = 8.0 * r.powi(7);
    let d8pp = 56.0 * r.powi(6);
    let g = s6 / d6 + s8 * kappa / d8;
    let dg_dr = -s6 * d6p / (d6 * d6) - s8 * kappa * d8p / (d8 * d8);
    let d2g_dr2 = -s6 * (d6pp / (d6 * d6) - 2.0 * d6p * d6p / d6.powi(3))
        - s8 * kappa * (d8pp / (d8 * d8) - 2.0 * d8p * d8p / d8.powi(3));
    D4TwoBodyRationalRadial { g, dg_dr, d2g_dr2 }
}

/// Frozen-density D4 two-body **rational** pair energy Hessian in the five
/// variables `(r, q_i, q_j, CN_i, CN_j)`. Since `E = −c6·G(r)` is linear in `c6`
/// (so `∂²E/∂c6² = 0`), the descriptor channel is carried entirely by the scalar
/// `c6`'s own derivatives: pass its gradient `dc6` and Hessian `d2c6` in the
/// four-descriptor order `(q_i, q_j, CN_i, CN_j)` (the D4 atom model supplies
/// them from the reference-weight/charge-scaling response — `dc6` already exists
/// as `D4TwoBodyPair::dc6_dq/dc6_dcn`; the Gaussian-weight and charge-zeta second
/// derivatives for `d2c6` are [`crate::formula::d4_d2weight_cn_dcn2`],
/// [`crate::formula::d4_d2zeta_tanh_dx2`], [`crate::formula::d4srev_d2charge_zeta_dq2`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4TwoBodyPairEnergyHessian {
    /// `∂E/∂v`, `v = (r, q_i, q_j, CN_i, CN_j)`.
    pub gradient: [f64; 5],
    /// `∂²E/∂v²`, symmetric.
    pub hessian: [[f64; 5]; 5],
}

#[allow(clippy::too_many_arguments)]
pub fn d4_two_body_pair_energy_second_derivatives(
    r: f64,
    c6: f64,
    dc6: [f64; 4],
    d2c6: [[f64; 4]; 4],
    s6: f64,
    s8: f64,
    kappa: f64,
    rdamp: f64,
    a1: f64,
    a2: f64,
) -> D4TwoBodyPairEnergyHessian {
    let rad = d4_two_body_rational_radial_second_derivatives(r, s6, s8, kappa, rdamp, a1, a2);
    let (g, gp, gpp) = (rad.g, rad.dg_dr, rad.d2g_dr2);
    let mut gradient = [0.0f64; 5];
    gradient[0] = -c6 * gp;
    for k in 0..4 {
        gradient[1 + k] = -g * dc6[k];
    }
    let mut hessian = [[0.0f64; 5]; 5];
    hessian[0][0] = -c6 * gpp;
    for k in 0..4 {
        hessian[0][1 + k] = -gp * dc6[k];
        hessian[1 + k][0] = hessian[0][1 + k];
    }
    for k in 0..4 {
        for l in 0..4 {
            hessian[1 + k][1 + l] = -g * d2c6[k][l];
        }
    }
    D4TwoBodyPairEnergyHessian { gradient, hessian }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct D4ScreenedDamping {
    pub(crate) inv_reff: f64,
    pub(crate) inv_reff6: f64,
    pub(crate) inv_reff8: f64,
    pub(crate) dreff_dr: f64,
    pub(crate) dreff_drdamp: f64,
}

/// `a1·rdamp + a2`, the screened-damping critical radius, hoisted out of the
/// generic bodies below: inside a body carrying `where f64: LhsOps<T>` an
/// `f64 ∘ f64` expression resolves against the where-clause candidate
/// `f64: Op<T>` and fails to compile (design §1.2, `LhsOps` pitfall).
#[inline(always)]
fn screened_critical_radius(rdamp: f64, params: D4SRevParameters) -> f64 {
    params.base.a1 * rdamp + params.base.a2
}

/// `a4·rdamp`, the screening-argument offset, hoisted for the same reason as
/// [`screened_critical_radius`].
#[inline(always)]
fn screened_argument_offset(rdamp: f64, params: D4SRevParameters) -> f64 {
    params.a4 * rdamp
}

/// The screened effective radius `r_eff = r + r0·½(1 + erf(−a3(r − a4 rdamp)))`
/// of the D4-SRev two-body damping, generic over [`Scalar`] (the generic charge value paths). Value
/// path of `d4_screened_damping`'s `reff`; bit-identical at `T = f64` (gated
/// against the live routine in `crate::jet::charge_slice`). The hand-written
/// `dreff_dr` / `dreff_drdamp` there stay `f64` gate references.
/// No guards, no kinks.
pub fn d4_screened_effective_radius<T: Scalar>(r: T, rdamp: f64, params: D4SRevParameters) -> T
where
    f64: LhsOps<T>,
{
    let r0 = screened_critical_radius(rdamp, params);
    let argument = -params.a3 * (r - screened_argument_offset(rdamp, params));
    let screen = 0.5 * (1.0 + argument.erf());
    r + r0 * screen
}

/// `1/r_eff` with `d4_screened_damping`'s degenerate guard, generic over
/// [`Scalar`] (the generic charge value paths).
///
/// # Kink audit (design §1.2 items 3 and 5)
/// `reff.value().abs() <= 1e-30` is a NUMERICAL guard: it reads the value, so
/// the branch taken is the one the `f64` path takes, and it returns a CONSTANT
/// (derivative zero in every order) — the same piecewise definition the
/// existing finite-difference gates see. Gate fixtures keep `r_eff` far from
/// zero (it is bounded below by `r` for a positive screen).
pub fn d4_screened_inverse_radius<T: Scalar>(r: T, rdamp: f64, params: D4SRevParameters) -> T
where
    f64: LhsOps<T>,
{
    let reff = d4_screened_effective_radius(r, rdamp, params);
    if reff.value().abs() <= 1.0e-30 {
        T::from_f64(0.0)
    } else {
        1.0 / reff
    }
}

pub(crate) fn d4_screened_damping(
    r: f64,
    rdamp: f64,
    params: D4SRevParameters,
) -> D4ScreenedDamping {
    let r0 = params.base.a1 * rdamp + params.base.a2;
    let argument = -params.a3 * (r - params.a4 * rdamp);
    let screen = 0.5 * (1.0 + erf(argument));
    let dscreen_darg = (-argument * argument).exp() / std::f64::consts::PI.sqrt();
    let dscreen_dr = -params.a3 * dscreen_darg;
    let dscreen_drdamp = params.a3 * params.a4 * dscreen_darg;
    let reff = r + r0 * screen;
    let inv_reff = if reff.abs() <= 1.0e-30 {
        0.0
    } else {
        1.0 / reff
    };
    D4ScreenedDamping {
        inv_reff,
        inv_reff6: inv_reff.powi(6),
        inv_reff8: inv_reff.powi(8),
        dreff_dr: 1.0 + r0 * dscreen_dr,
        dreff_drdamp: params.base.a1 * screen + r0 * dscreen_drdamp,
    }
}

pub fn d4_two_body_screened_energy(
    r: f64,
    c6: f64,
    c8: f64,
    rdamp: f64,
    params: D4SRevParameters,
) -> D4TwoBodyEnergy {
    let damp = d4_screened_damping(r, rdamp, params);
    let e6 = -params.base.s6 * c6 * damp.inv_reff6;
    let e8 = -params.base.s8 * c8 * damp.inv_reff8;
    let d_reff = 6.0 * params.base.s6 * c6 * damp.inv_reff6 * damp.inv_reff
        + 8.0 * params.base.s8 * c8 * damp.inv_reff8 * damp.inv_reff;
    D4TwoBodyEnergy {
        energy: e6 + e8,
        d_r: d_reff * damp.dreff_dr,
        d_c6: -params.base.s6 * damp.inv_reff6,
        d_c8: -params.base.s8 * damp.inv_reff8,
        d_rdamp: d_reff * damp.dreff_drdamp,
    }
}

pub fn d4_atm_energy(
    r_ab: f64,
    r_ac: f64,
    r_bc: f64,
    cos_a: f64,
    cos_b: f64,
    cos_c: f64,
    c9: f64,
    scale: f64,
    damping: f64,
) -> f64 {
    let angular = 1.0 + 3.0 * cos_a * cos_b * cos_c;
    scale * damping * c9 * angular / (r_ab.powi(3) * r_ac.powi(3) * r_bc.powi(3))
}

pub fn d4_two_body_energy_potential_gradient(
    positions: &[[f64; 3]],
    pairs: &[D4TwoBodyPair],
    dcn_dxyz: &[Vec<[f64; 3]>],
    params: D4RevParameters,
) -> Result<D4TwoBodyGradientResult> {
    validate_cn_derivatives(positions.len(), dcn_dxyz)?;
    let nat = positions.len();
    let mut energy = 0.0;
    let mut charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    let mut gradient = vec![[0.0; 3]; nat];

    for pair in pairs {
        validate_atom_index(pair.atom_i, nat, "D4 two-body atom_i")?;
        validate_atom_index(pair.atom_j, nat, "D4 two-body atom_j")?;
        if pair.atom_i == pair.atom_j {
            return Err(GxtbError::InvalidInput(
                "D4 two-body pair uses the same atom twice".to_string(),
            ));
        }

        let rij = [
            positions[pair.atom_i][0] - positions[pair.atom_j][0],
            positions[pair.atom_i][1] - positions[pair.atom_j][1],
            positions[pair.atom_i][2] - positions[pair.atom_j][2],
        ];
        let r = norm(rij);
        if r <= 1.0e-14 {
            continue;
        }
        let pair_energy = d4_two_body_rational_energy(
            r, pair.c6, pair.c8, pair.rdamp, params.s6, params.s8, params.a1, params.a2,
        );
        energy += pair_energy.energy;
        let unit = scale(rij, 1.0 / r);
        add_scaled(&mut gradient[pair.atom_i], unit, pair_energy.d_r);
        add_scaled(&mut gradient[pair.atom_j], unit, -pair_energy.d_r);

        let atoms = [pair.atom_i, pair.atom_j];
        for local in 0..2 {
            let atom = atoms[local];
            charge_potential[atom] += pair_energy.d_c6 * pair.dc6_dq[local]
                + pair_energy.d_c8 * pair.dc8_dq[local]
                + pair_energy.d_rdamp * pair.drdamp_dq[local];
            cn_adjoint[atom] += pair_energy.d_c6 * pair.dc6_dcn[local]
                + pair_energy.d_c8 * pair.dc8_dcn[local]
                + pair_energy.d_rdamp * pair.drdamp_dcn[local];
        }
    }

    add_cn_backprop(&mut gradient, &cn_adjoint, dcn_dxyz)?;

    Ok(D4TwoBodyGradientResult {
        energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

pub fn d4_two_body_screened_energy_potential_gradient(
    positions: &[[f64; 3]],
    pairs: &[D4TwoBodyPair],
    dcn_dxyz: &[Vec<[f64; 3]>],
    params: D4SRevParameters,
) -> Result<D4TwoBodyGradientResult> {
    validate_cn_derivatives(positions.len(), dcn_dxyz)?;
    let nat = positions.len();
    let mut energy = 0.0;
    let mut charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    let mut gradient = vec![[0.0; 3]; nat];

    for pair in pairs {
        validate_atom_index(pair.atom_i, nat, "D4 two-body atom_i")?;
        validate_atom_index(pair.atom_j, nat, "D4 two-body atom_j")?;
        if pair.atom_i == pair.atom_j {
            return Err(GxtbError::InvalidInput(
                "D4 two-body pair uses the same atom twice".to_string(),
            ));
        }

        let rij = [
            positions[pair.atom_i][0] - positions[pair.atom_j][0],
            positions[pair.atom_i][1] - positions[pair.atom_j][1],
            positions[pair.atom_i][2] - positions[pair.atom_j][2],
        ];
        let r = norm(rij);
        if r <= 1.0e-14 {
            continue;
        }
        let pair_energy = d4_two_body_screened_energy(r, pair.c6, pair.c8, pair.rdamp, params);
        energy += pair_energy.energy;
        let unit = scale(rij, 1.0 / r);
        add_scaled(&mut gradient[pair.atom_i], unit, pair_energy.d_r);
        add_scaled(&mut gradient[pair.atom_j], unit, -pair_energy.d_r);

        let atoms = [pair.atom_i, pair.atom_j];
        for local in 0..2 {
            let atom = atoms[local];
            charge_potential[atom] += pair_energy.d_c6 * pair.dc6_dq[local]
                + pair_energy.d_c8 * pair.dc8_dq[local]
                + pair_energy.d_rdamp * pair.drdamp_dq[local];
            cn_adjoint[atom] += pair_energy.d_c6 * pair.dc6_dcn[local]
                + pair_energy.d_c8 * pair.dc8_dcn[local]
                + pair_energy.d_rdamp * pair.drdamp_dcn[local];
        }
    }

    add_cn_backprop(&mut gradient, &cn_adjoint, dcn_dxyz)?;

    Ok(D4TwoBodyGradientResult {
        energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

pub fn d4_three_body_atm_energy_gradient(
    positions: &[[f64; 3]],
    triples: &[D4ThreeBodyTriple],
    dcn_dxyz: &[Vec<[f64; 3]>],
    scale_factor: f64,
) -> Result<D4ThreeBodyGradientResult> {
    validate_cn_derivatives(positions.len(), dcn_dxyz)?;
    let nat = positions.len();
    let mut energy = 0.0;
    let mut charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    let mut gradient = vec![[0.0; 3]; nat];

    for triple in triples {
        validate_atom_index(triple.atom_i, nat, "D4 three-body atom_i")?;
        validate_atom_index(triple.atom_j, nat, "D4 three-body atom_j")?;
        validate_atom_index(triple.atom_k, nat, "D4 three-body atom_k")?;
        if triple.atom_i == triple.atom_j
            || triple.atom_i == triple.atom_k
            || triple.atom_j == triple.atom_k
        {
            return Err(GxtbError::InvalidInput(
                "D4 three-body triple contains duplicate atoms".to_string(),
            ));
        }

        let local = atm_energy_dual(
            positions[triple.atom_i],
            positions[triple.atom_j],
            positions[triple.atom_k],
            triple.c9,
            scale_factor,
            triple.damping,
            triple.ddamping_dr,
        );
        energy += local.energy;
        let atoms = [triple.atom_i, triple.atom_j, triple.atom_k];
        for local_atom in 0..3 {
            for axis in 0..3 {
                gradient[atoms[local_atom]][axis] += local.gradient[local_atom][axis];
            }
        }
        let c9_adjoint = local.c9_adjoint;
        for local_atom in 0..3 {
            charge_potential[atoms[local_atom]] += c9_adjoint * triple.dc9_dq[local_atom];
            cn_adjoint[atoms[local_atom]] += c9_adjoint * triple.dc9_dcn[local_atom];
        }
    }

    add_cn_backprop(&mut gradient, &cn_adjoint, dcn_dxyz)?;

    Ok(D4ThreeBodyGradientResult {
        energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

pub fn d4_xtb_atm_energy_gradient(
    positions: &[[f64; 3]],
    update: &D4ModelUpdate,
    dcn_dxyz: &[Vec<[f64; 3]>],
    params: D4SRevParameters,
) -> Result<D4ThreeBodyGradientResult> {
    validate_d4srev_parameters(params)?;
    validate_cn_derivatives(positions.len(), dcn_dxyz)?;
    let nat = positions.len();
    if update.atom_models.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 ATM atom models".to_string(),
            expected: format!("{nat} atom models"),
            actual: format!("{} atom models", update.atom_models.len()),
        });
    }

    let mut energy = 0.0;
    let mut charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    let mut gradient = vec![[0.0; 3]; nat];

    for triple in &update.three_body_triples {
        validate_atom_index(triple.atom_i, nat, "D4 xtb ATM atom_i")?;
        validate_atom_index(triple.atom_j, nat, "D4 xtb ATM atom_j")?;
        validate_atom_index(triple.atom_k, nat, "D4 xtb ATM atom_k")?;
        if triple.atom_i == triple.atom_j
            || triple.atom_i == triple.atom_k
            || triple.atom_j == triple.atom_k
        {
            return Err(GxtbError::InvalidInput(
                "D4 xtb ATM triple contains duplicate atoms".to_string(),
            ));
        }

        let atoms = [triple.atom_i, triple.atom_j, triple.atom_k];
        let c_ij = d4_atm_edge_radius(
            update.atom_models[atoms[0]].r4r2,
            update.atom_models[atoms[1]].r4r2,
        );
        let c_jk = d4_atm_edge_radius(
            update.atom_models[atoms[1]].r4r2,
            update.atom_models[atoms[2]].r4r2,
        );
        let c_ik = d4_atm_edge_radius(
            update.atom_models[atoms[0]].r4r2,
            update.atom_models[atoms[2]].r4r2,
        );
        let local = xtb_screened_atm_energy_dual(
            positions[atoms[0]],
            positions[atoms[1]],
            positions[atoms[2]],
            triple.c9,
            c_ij,
            c_jk,
            c_ik,
            params,
        );
        energy += local.energy;
        for local_atom in 0..3 {
            for axis in 0..3 {
                gradient[atoms[local_atom]][axis] += local.gradient[local_atom][axis];
            }
            charge_potential[atoms[local_atom]] += local.c9_adjoint * triple.dc9_dq[local_atom];
            cn_adjoint[atoms[local_atom]] += local.c9_adjoint * triple.dc9_dcn[local_atom];
        }
    }

    add_cn_backprop(&mut gradient, &cn_adjoint, dcn_dxyz)?;

    Ok(D4ThreeBodyGradientResult {
        energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

/// Periodic sibling of [`d4_xtb_atm_energy_gradient`]: the ATM lattice sum
/// `E_cell = (1/6) Σ_{i,j,k ∈ cell} Σ_{T2,T3}' e(i@0, j@T2, k@T3)` — ordered
/// vertices with the home-anchored first vertex, coincident-vertex exclusion,
/// and the 1/6 per-cell attribution (each physical triple appears exactly 6
/// ordered times among its home-anchored representatives; reduces to the
/// molecular `i<j<k` sum in the big-box limit). Repeated ATOM indices with
/// distinct images (self-triples) are physical and included. Per-triple
/// coefficients `c9(c6_ij, c6_ik, c6_jk)` come from the FULL pairwise-weight
/// matrices ([`super::model::d4srev_pairwise_c6_matrices`], the production
/// neutral-dispersion path — charge derivatives are zero there) and are
/// geometry-independent, so they hoist out of the image loops. Each edge is
/// gated by `triple_cutoff` (production 25 bohr).
#[allow(clippy::too_many_arguments)]
pub fn d4_xtb_atm_energy_gradient_images(
    positions: &[[f64; 3]],
    r4r2: &[f64],
    c6: &[Vec<f64>],
    dc6_dcn: &[Vec<[f64; 2]>],
    dcn_dxyz: &[Vec<[f64; 3]>],
    params: D4SRevParameters,
    images: &[crate::periodic::LatticeImage],
    triple_cutoff: f64,
) -> Result<D4ThreeBodyGradientResult> {
    validate_d4srev_parameters(params)?;
    validate_cn_derivatives(positions.len(), dcn_dxyz)?;
    if !(triple_cutoff.is_finite() && triple_cutoff > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "periodic ATM triple cutoff must be positive and finite, got {triple_cutoff}"
        )));
    }
    let nat = positions.len();
    if r4r2.len() != nat || c6.len() != nat || dc6_dcn.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic ATM coefficient arrays".to_string(),
            expected: format!("{nat} r4r2 values and {nat}x{nat} C6 matrices"),
            actual: format!(
                "{} r4r2, {}x C6 rows, {}x dC6 rows",
                r4r2.len(),
                c6.len(),
                dc6_dcn.len()
            ),
        });
    }

    const WEIGHT: f64 = 1.0 / 6.0;
    let mut energy = 0.0;
    let charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    let mut gradient = vec![[0.0; 3]; nat];
    let cutoff2 = triple_cutoff * triple_cutoff;

    // Neighbour list: for each ordered pair (i, j), the images whose i→j
    // displacement lies within the cutoff, stored in image (t_index) order.
    // The original O(N³·n_img²) loop rescanned every image for every (i,j,k)
    // triple and built the hoisted c9/edge-radii even for triples that never
    // fell in range. Iterating only in-range images — and skipping (i,j)/(i,k)
    // pairs with NO in-range image — preserves the EXACT triple set AND the
    // image-ascending summation order, so energy/gradient stay bit-identical;
    // it only removes wasted iterations. Periodic-only path (molecular ATM is
    // a separate function), so molecular results are untouched.
    let mut pair_images: Vec<Vec<(usize, [f64; 3])>> = vec![Vec::new(); nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            let rij_home = [
                positions[j][0] - positions[i][0],
                positions[j][1] - positions[i][1],
                positions[j][2] - positions[i][2],
            ];
            let slot = &mut pair_images[i * nat + j];
            for (t_index, image) in images.iter().enumerate() {
                if j == i && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let dij = [rij_home[0] + t[0], rij_home[1] + t[1], rij_home[2] + t[2]];
                let r2 = dij[0] * dij[0] + dij[1] * dij[1] + dij[2] * dij[2];
                if r2 <= 1.0e-28 || r2 > cutoff2 {
                    continue;
                }
                slot.push((t_index, dij));
            }
        }
    }

    // The vertex-i triple sum is embarrassingly parallel: each i owns an
    // independent partial (energy, per-atom gradient, per-atom cn_adjoint).
    // Running it across cores and reducing the partials in ASCENDING i order
    // keeps the result deterministic (run-to-run identical); the sum differs
    // from the old serial running-sum only at FP-rounding level (~1e-14, well
    // under the periodic FD/energy gates). Periodic-only path — molecular ATM
    // is a separate function and is untouched.
    use rayon::prelude::*;
    let partials: Vec<(f64, Vec<[f64; 3]>, Vec<f64>)> = (0..nat)
        .into_par_iter()
        .map(|i| {
            let mut energy_i = 0.0;
            let mut gradient_i = vec![[0.0; 3]; nat];
            let mut cn_adjoint_i = vec![0.0; nat];
            for j in 0..nat {
                let ij_list = &pair_images[i * nat + j];
                if ij_list.is_empty() {
                    continue;
                }
                for k in 0..nat {
                    let c6_ij = c6[i][j];
                    let c6_ik = c6[i][k];
                    let c6_jk = c6[j][k];
                    if c6_ij == 0.0 || c6_ik == 0.0 || c6_jk == 0.0 {
                        continue;
                    }
                    let ik_list = &pair_images[i * nat + k];
                    if ik_list.is_empty() {
                        continue;
                    }
                    // Geometry-independent triple coefficients (hoisted).
                    let c9 = d4_three_body_c9(c6_ij, c6_ik, c6_jk);
                    // Vertex CN chains: mirrors the molecular builder's dc9_dcn
                    // assembly (dq is zero on the neutral pairwise path).
                    let dc9_dcn = [
                        c9.dc9_dc6_ab * dc6_dcn[i][j][0] + c9.dc9_dc6_ac * dc6_dcn[i][k][0],
                        c9.dc9_dc6_ab * dc6_dcn[i][j][1] + c9.dc9_dc6_bc * dc6_dcn[j][k][0],
                        c9.dc9_dc6_ac * dc6_dcn[i][k][1] + c9.dc9_dc6_bc * dc6_dcn[j][k][1],
                    ];
                    let c_ij = d4_atm_edge_radius(r4r2[i], r4r2[j]);
                    let c_jk = d4_atm_edge_radius(r4r2[j], r4r2[k]);
                    let c_ik = d4_atm_edge_radius(r4r2[i], r4r2[k]);

                    for &(t2_index, dij) in ij_list.iter() {
                        let t2 = images[t2_index].translation;
                        let rj = [
                            positions[j][0] + t2[0],
                            positions[j][1] + t2[1],
                            positions[j][2] + t2[2],
                        ];
                        for &(t3_index, dik) in ik_list.iter() {
                            if k == j && t3_index == t2_index {
                                continue;
                            }
                            let djk = [dik[0] - dij[0], dik[1] - dij[1], dik[2] - dij[2]];
                            let r_jk2 = djk[0] * djk[0] + djk[1] * djk[1] + djk[2] * djk[2];
                            if r_jk2 <= 1.0e-28 || r_jk2 > cutoff2 {
                                continue;
                            }
                            let t3 = images[t3_index].translation;
                            let rk = [
                                positions[k][0] + t3[0],
                                positions[k][1] + t3[1],
                                positions[k][2] + t3[2],
                            ];
                            let local = xtb_screened_atm_energy_dual(
                                positions[i],
                                rj,
                                rk,
                                c9.c9,
                                c_ij,
                                c_jk,
                                c_ik,
                                params,
                            );
                            energy_i += WEIGHT * local.energy;
                            let atoms = [i, j, k];
                            for vertex in 0..3 {
                                for axis in 0..3 {
                                    gradient_i[atoms[vertex]][axis] +=
                                        WEIGHT * local.gradient[vertex][axis];
                                }
                                cn_adjoint_i[atoms[vertex]] +=
                                    WEIGHT * local.c9_adjoint * dc9_dcn[vertex];
                            }
                        }
                    }
                }
            }
            (energy_i, gradient_i, cn_adjoint_i)
        })
        .collect();
    for (energy_i, gradient_i, cn_adjoint_i) in partials {
        energy += energy_i;
        for atom in 0..nat {
            gradient[atom][0] += gradient_i[atom][0];
            gradient[atom][1] += gradient_i[atom][1];
            gradient[atom][2] += gradient_i[atom][2];
            cn_adjoint[atom] += cn_adjoint_i[atom];
        }
    }

    add_cn_backprop(&mut gradient, &cn_adjoint, dcn_dxyz)?;

    Ok(D4ThreeBodyGradientResult {
        energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

/// Strain virial of the periodic ATM three-body dispersion — the strain sibling
/// of [`d4_xtb_atm_energy_gradient_images`], sharing its EXACT ordered-triple
/// lattice sum (home-anchored first vertex, `1/6` weight, neighbour list, edge
/// cutoff) so the two stay bit-consistent. Each triple's per-vertex Cartesian
/// gradient (`xtb_screened_atm_energy_dual`) contracts into the virial through
/// the vertex-position form `W_αβ = Σ_v (∂E/∂r_v)_α (r_v)_β` (`r_v` the actual
/// image-shifted vertex position); translation invariance `Σ_v ∂E/∂r_v = 0`
/// makes this origin-independent and equal to the pair-vector virial. The `c9`
/// (→`c6`→`CN`) chain rides the SAME `dc9_dcn` per-vertex adjoint as the
/// gradient, accumulated into a per-atom `cn_adjoint` and contracted with the
/// strain response `dCN_i/dε` (`cn_strain_derivatives`) instead of `dCN/dR`. The
/// charge channel stays variational (zero on the neutral pairwise path, as in
/// the gradient). Caller forms `σ = W/V`.
#[allow(clippy::too_many_arguments)]
pub fn d4_xtb_atm_stress_images(
    positions: &[[f64; 3]],
    r4r2: &[f64],
    c6: &[Vec<f64>],
    dc6_dcn: &[Vec<[f64; 2]>],
    cn_strain_derivatives: &[[[f64; 3]; 3]],
    params: D4SRevParameters,
    images: &[crate::periodic::LatticeImage],
    triple_cutoff: f64,
) -> Result<[[f64; 3]; 3]> {
    validate_d4srev_parameters(params)?;
    if !(triple_cutoff.is_finite() && triple_cutoff > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "periodic ATM triple cutoff must be positive and finite, got {triple_cutoff}"
        )));
    }
    let nat = positions.len();
    if r4r2.len() != nat
        || c6.len() != nat
        || dc6_dcn.len() != nat
        || cn_strain_derivatives.len() != nat
    {
        return Err(GxtbError::DimensionMismatch {
            context: "periodic ATM stress coefficient arrays".to_string(),
            expected: format!("{nat} r4r2/CN-strain and {nat}x{nat} C6 matrices"),
            actual: format!(
                "{} r4r2, {} C6 rows, {} dC6 rows, {} CN-strain rows",
                r4r2.len(),
                c6.len(),
                dc6_dcn.len(),
                cn_strain_derivatives.len()
            ),
        });
    }

    const WEIGHT: f64 = 1.0 / 6.0;
    let mut cn_adjoint = vec![0.0; nat];
    let cutoff2 = triple_cutoff * triple_cutoff;

    // Neighbour list identical to the gradient builder (image-ascending order).
    let mut pair_images: Vec<Vec<(usize, [f64; 3])>> = vec![Vec::new(); nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            let rij_home = [
                positions[j][0] - positions[i][0],
                positions[j][1] - positions[i][1],
                positions[j][2] - positions[i][2],
            ];
            let slot = &mut pair_images[i * nat + j];
            for (t_index, image) in images.iter().enumerate() {
                if j == i && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let dij = [rij_home[0] + t[0], rij_home[1] + t[1], rij_home[2] + t[2]];
                let r2 = dij[0] * dij[0] + dij[1] * dij[1] + dij[2] * dij[2];
                if r2 <= 1.0e-28 || r2 > cutoff2 {
                    continue;
                }
                slot.push((t_index, dij));
            }
        }
    }

    use rayon::prelude::*;
    let partials: Vec<([[f64; 3]; 3], Vec<f64>)> = (0..nat)
        .into_par_iter()
        .map(|i| {
            let mut virial_i = [[0.0; 3]; 3];
            let mut cn_adjoint_i = vec![0.0; nat];
            for j in 0..nat {
                let ij_list = &pair_images[i * nat + j];
                if ij_list.is_empty() {
                    continue;
                }
                for k in 0..nat {
                    let c6_ij = c6[i][j];
                    let c6_ik = c6[i][k];
                    let c6_jk = c6[j][k];
                    if c6_ij == 0.0 || c6_ik == 0.0 || c6_jk == 0.0 {
                        continue;
                    }
                    let ik_list = &pair_images[i * nat + k];
                    if ik_list.is_empty() {
                        continue;
                    }
                    let c9 = d4_three_body_c9(c6_ij, c6_ik, c6_jk);
                    let dc9_dcn = [
                        c9.dc9_dc6_ab * dc6_dcn[i][j][0] + c9.dc9_dc6_ac * dc6_dcn[i][k][0],
                        c9.dc9_dc6_ab * dc6_dcn[i][j][1] + c9.dc9_dc6_bc * dc6_dcn[j][k][0],
                        c9.dc9_dc6_ac * dc6_dcn[i][k][1] + c9.dc9_dc6_bc * dc6_dcn[j][k][1],
                    ];
                    let c_ij = d4_atm_edge_radius(r4r2[i], r4r2[j]);
                    let c_jk = d4_atm_edge_radius(r4r2[j], r4r2[k]);
                    let c_ik = d4_atm_edge_radius(r4r2[i], r4r2[k]);

                    for &(t2_index, dij) in ij_list.iter() {
                        let t2 = images[t2_index].translation;
                        let rj = [
                            positions[j][0] + t2[0],
                            positions[j][1] + t2[1],
                            positions[j][2] + t2[2],
                        ];
                        for &(t3_index, dik) in ik_list.iter() {
                            if k == j && t3_index == t2_index {
                                continue;
                            }
                            let djk = [dik[0] - dij[0], dik[1] - dij[1], dik[2] - dij[2]];
                            let r_jk2 = djk[0] * djk[0] + djk[1] * djk[1] + djk[2] * djk[2];
                            if r_jk2 <= 1.0e-28 || r_jk2 > cutoff2 {
                                continue;
                            }
                            let t3 = images[t3_index].translation;
                            let rk = [
                                positions[k][0] + t3[0],
                                positions[k][1] + t3[1],
                                positions[k][2] + t3[2],
                            ];
                            let local = xtb_screened_atm_energy_dual(
                                positions[i],
                                rj,
                                rk,
                                c9.c9,
                                c_ij,
                                c_jk,
                                c_ik,
                                params,
                            );
                            // Direct virial: Σ_v (∂E/∂r_v)_α (r_v)_β.
                            let verts = [positions[i], rj, rk];
                            for (vertex, rv) in verts.iter().enumerate() {
                                for alpha in 0..3 {
                                    let g = WEIGHT * local.gradient[vertex][alpha];
                                    for beta in 0..3 {
                                        virial_i[alpha][beta] += g * rv[beta];
                                    }
                                }
                            }
                            // c9(CN) chain: same per-vertex adjoint as the gradient.
                            let atoms = [i, j, k];
                            for vertex in 0..3 {
                                cn_adjoint_i[atoms[vertex]] +=
                                    WEIGHT * local.c9_adjoint * dc9_dcn[vertex];
                            }
                        }
                    }
                }
            }
            (virial_i, cn_adjoint_i)
        })
        .collect();

    let mut virial = [[0.0; 3]; 3];
    for (virial_i, cn_adjoint_i) in partials {
        for alpha in 0..3 {
            for beta in 0..3 {
                virial[alpha][beta] += virial_i[alpha][beta];
            }
        }
        for atom in 0..nat {
            cn_adjoint[atom] += cn_adjoint_i[atom];
        }
    }

    // CN chain: Σ_i (∂E/∂CN_i) dCN_i/dε.
    for (atom, &adjoint) in cn_adjoint.iter().enumerate() {
        for alpha in 0..3 {
            for beta in 0..3 {
                virial[alpha][beta] += adjoint * cn_strain_derivatives[atom][alpha][beta];
            }
        }
    }
    Ok(virial)
}

pub(crate) fn d4_atm_edge_radius(r4r2_a: f64, r4r2_b: f64) -> f64 {
    (3.0 * r4r2_a * r4r2_b).sqrt()
}

pub fn d4_xtb_zero_damped_atm_energy_gradient(
    positions: &[[f64; 3]],
    update: &D4ModelUpdate,
    dcn_dxyz: &[Vec<[f64; 3]>],
    params: D4SRevParameters,
) -> Result<D4ThreeBodyGradientResult> {
    validate_d4srev_parameters(params)?;
    validate_cn_derivatives(positions.len(), dcn_dxyz)?;
    let nat = positions.len();
    if update.atom_models.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 zero-damped ATM atom models".to_string(),
            expected: format!("{nat} atom models"),
            actual: format!("{} atom models", update.atom_models.len()),
        });
    }

    let mut energy = 0.0;
    let charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    let mut gradient = vec![[0.0; 3]; nat];

    for triple in &update.three_body_triples {
        validate_atom_index(triple.atom_i, nat, "D4 zero-damped ATM atom_i")?;
        validate_atom_index(triple.atom_j, nat, "D4 zero-damped ATM atom_j")?;
        validate_atom_index(triple.atom_k, nat, "D4 zero-damped ATM atom_k")?;
        if triple.atom_i == triple.atom_j
            || triple.atom_i == triple.atom_k
            || triple.atom_j == triple.atom_k
        {
            return Err(GxtbError::InvalidInput(
                "D4 zero-damped ATM triple contains duplicate atoms".to_string(),
            ));
        }

        let atoms = [triple.atom_i, triple.atom_j, triple.atom_k];
        let c_ij = params.base.a1
            * d4_atm_edge_radius(
                update.atom_models[atoms[0]].r4r2,
                update.atom_models[atoms[1]].r4r2,
            )
            + params.base.a2;
        let c_jk = params.base.a1
            * d4_atm_edge_radius(
                update.atom_models[atoms[1]].r4r2,
                update.atom_models[atoms[2]].r4r2,
            )
            + params.base.a2;
        let c_ik = params.base.a1
            * d4_atm_edge_radius(
                update.atom_models[atoms[0]].r4r2,
                update.atom_models[atoms[2]].r4r2,
            )
            + params.base.a2;
        let local = xtb_zero_damped_atm_energy(
            positions[atoms[0]],
            positions[atoms[1]],
            positions[atoms[2]],
            triple.c9,
            c_ij,
            c_jk,
            c_ik,
            params.base.s9,
            16,
        );
        energy += local.0;
        for local_atom in 0..3 {
            cn_adjoint[atoms[local_atom]] += local.1 * triple.dc9_dcn[local_atom];
        }
    }

    add_cn_backprop(&mut gradient, &cn_adjoint, dcn_dxyz)?;

    Ok(D4ThreeBodyGradientResult {
        energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

pub fn d4_revd4_energy_potential_gradient(
    positions: &[[f64; 3]],
    pairs: &[D4TwoBodyPair],
    triples: &[D4ThreeBodyTriple],
    dcn_dxyz: &[Vec<[f64; 3]>],
    params: D4RevParameters,
) -> Result<D4RevGradientResult> {
    let two_body = d4_two_body_energy_potential_gradient(positions, pairs, dcn_dxyz, params)?;
    let three_body = d4_three_body_atm_energy_gradient(positions, triples, dcn_dxyz, params.s9)?;
    let nat = positions.len();
    let mut gradient = vec![[0.0; 3]; nat];
    let mut charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    for atom in 0..nat {
        for axis in 0..3 {
            gradient[atom][axis] = two_body.gradient[atom][axis] + three_body.gradient[atom][axis];
        }
        charge_potential[atom] =
            two_body.charge_potential[atom] + three_body.charge_potential[atom];
        cn_adjoint[atom] = two_body.cn_adjoint[atom] + three_body.cn_adjoint[atom];
    }

    Ok(D4RevGradientResult {
        energy: two_body.energy + three_body.energy,
        two_body_energy: two_body.energy,
        three_body_energy: three_body.energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

pub fn d4srev_energy_potential_gradient(
    positions: &[[f64; 3]],
    pairs: &[D4TwoBodyPair],
    triples: &[D4ThreeBodyTriple],
    dcn_dxyz: &[Vec<[f64; 3]>],
    params: D4SRevParameters,
) -> Result<D4RevGradientResult> {
    validate_d4srev_parameters(params)?;
    let two_body =
        d4_two_body_screened_energy_potential_gradient(positions, pairs, dcn_dxyz, params)?;
    let three_body =
        d4_three_body_atm_energy_gradient(positions, triples, dcn_dxyz, params.base.s9)?;
    let nat = positions.len();
    let mut gradient = vec![[0.0; 3]; nat];
    let mut charge_potential = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    for atom in 0..nat {
        for axis in 0..3 {
            gradient[atom][axis] = two_body.gradient[atom][axis] + three_body.gradient[atom][axis];
        }
        charge_potential[atom] =
            two_body.charge_potential[atom] + three_body.charge_potential[atom];
        cn_adjoint[atom] = two_body.cn_adjoint[atom] + three_body.cn_adjoint[atom];
    }

    Ok(D4RevGradientResult {
        energy: two_body.energy + three_body.energy,
        two_body_energy: two_body.energy,
        three_body_energy: three_body.energy,
        charge_potential,
        cn_adjoint,
        gradient,
    })
}

pub(crate) fn validate_d4srev_parameters(params: D4SRevParameters) -> Result<()> {
    let fields = [
        ("s6", params.base.s6),
        ("s8", params.base.s8),
        ("s9", params.base.s9),
        ("a1", params.base.a1),
        ("a2", params.base.a2),
        ("a3", params.a3),
        ("a4", params.a4),
        ("kcn", params.kcn),
        ("ncoord_cutoff", params.ncoord_cutoff),
    ];
    for (name, value) in fields {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "D4SRev parameter {name} must be finite"
            )));
        }
    }
    if params.ncoord_cutoff <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "D4SRev ncoord_cutoff must be positive".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn dc9_dc6(c9: f64, c6: f64) -> f64 {
    if c6.abs() <= 1.0e-30 {
        0.0
    } else {
        0.5 * c9 / c6
    }
}

pub(crate) fn validate_atom_index(atom: usize, nat: usize, context: &str) -> Result<()> {
    if atom >= nat {
        return Err(GxtbError::InvalidInput(format!(
            "{context} references atom {atom}, but only {nat} atoms were provided"
        )));
    }
    Ok(())
}

pub(crate) fn validate_cn_derivatives(nat: usize, dcn_dxyz: &[Vec<[f64; 3]>]) -> Result<()> {
    if dcn_dxyz.is_empty() {
        return Ok(());
    }
    if dcn_dxyz.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 CN derivative rows".to_string(),
            expected: format!("{nat} CN derivative rows"),
            actual: format!("{} CN derivative rows", dcn_dxyz.len()),
        });
    }
    for row in dcn_dxyz {
        if row.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "D4 CN derivative row".to_string(),
                expected: format!("{nat} Cartesian derivative rows"),
                actual: format!("{} Cartesian derivative rows", row.len()),
            });
        }
    }
    Ok(())
}

pub(crate) fn add_cn_backprop(
    gradient: &mut [[f64; 3]],
    cn_adjoint: &[f64],
    dcn_dxyz: &[Vec<[f64; 3]>],
) -> Result<()> {
    if dcn_dxyz.is_empty() {
        return Ok(());
    }
    for cn_atom in 0..cn_adjoint.len() {
        for coord_atom in 0..gradient.len() {
            for axis in 0..3 {
                gradient[coord_atom][axis] +=
                    cn_adjoint[cn_atom] * dcn_dxyz[cn_atom][coord_atom][axis];
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AtmDualResult {
    pub(crate) energy: f64,
    pub(crate) c9_adjoint: f64,
    pub(crate) gradient: [[f64; 3]; 3],
}

pub(crate) fn atm_energy_dual(
    pos_i: [f64; 3],
    pos_j: [f64; 3],
    pos_k: [f64; 3],
    c9: f64,
    scale_factor: f64,
    damping: f64,
    ddamping_dr: [f64; 3],
) -> AtmDualResult {
    let coords = [pos_i, pos_j, pos_k];
    let variables = dual_positions(coords);
    let r_ab_vec = dual_vec_sub(variables[0], variables[1]);
    let r_ac_vec = dual_vec_sub(variables[0], variables[2]);
    let r_bc_vec = dual_vec_sub(variables[1], variables[2]);
    let r_ab = dual_norm(r_ab_vec);
    let r_ac = dual_norm(r_ac_vec);
    let r_bc = dual_norm(r_bc_vec);

    let cos_abc = dual_dot(dual_vec_neg(r_ab_vec), r_bc_vec) / (r_ab * r_bc);
    let cos_bca = dual_dot(dual_vec_neg(r_bc_vec), dual_vec_neg(r_ac_vec)) / (r_bc * r_ac);
    let cos_cab = dual_dot(r_ac_vec, r_ab_vec) / (r_ac * r_ab);
    let angular = Dual9::constant(1.0) + Dual9::constant(3.0) * cos_abc * cos_bca * cos_cab;
    let inv_product = (r_ab * r_ac * r_bc).powi(-3);
    let c9_scale = scale_factor * c9;
    let base = Dual9::constant(c9_scale) * angular * inv_product;
    let energy = base * Dual9::constant(damping);

    let mut deriv = energy.deriv;
    for edge in 0..3 {
        let distance_deriv = match edge {
            0 => r_ab.deriv,
            1 => r_ac.deriv,
            _ => r_bc.deriv,
        };
        for idx in 0..9 {
            deriv[idx] += base.value * ddamping_dr[edge] * distance_deriv[idx];
        }
    }

    let mut gradient = [[0.0; 3]; 3];
    for atom in 0..3 {
        for axis in 0..3 {
            gradient[atom][axis] = deriv[3 * atom + axis];
        }
    }
    let c9_adjoint = scale_factor * damping * angular.value * inv_product.value;

    AtmDualResult {
        energy: energy.value,
        c9_adjoint,
        gradient,
    }
}

pub(crate) fn xtb_screened_atm_energy_dual(
    pos_i: [f64; 3],
    pos_j: [f64; 3],
    pos_k: [f64; 3],
    c9: f64,
    c_ij: f64,
    c_jk: f64,
    c_ik: f64,
    params: D4SRevParameters,
) -> AtmDualResult {
    let coords = [pos_i, pos_j, pos_k];
    let variables = dual_positions(coords);
    let r_ij_vec = dual_vec_sub(variables[1], variables[0]);
    let r_ik_vec = dual_vec_sub(variables[2], variables[0]);
    let r_jk_vec = dual_vec_sub(variables[2], variables[1]);
    let r2_ij = dual_dot(r_ij_vec, r_ij_vec);
    let r2_ik = dual_dot(r_ik_vec, r_ik_vec);
    let r2_jk = dual_dot(r_jk_vec, r_jk_vec);

    let rrr2 = r2_ij * r2_jk * r2_ik;
    let rrr1 = rrr2.sqrt();
    let rrr3 = rrr1 * rrr2;
    let ang_fact = Dual9::constant(0.375) / (rrr2 * rrr3);
    let angular =
        ang_fact * (r2_ij + r2_jk - r2_ik) * (r2_ij - r2_jk + r2_ik) * (-r2_ij + r2_jk + r2_ik)
            + Dual9::constant(1.0) / rrr3;
    let fdmp = Dual9::constant(params.base.s9)
        * xtb_screened_edge_damping(r2_ij.sqrt(), c_ij, params)
        * xtb_screened_edge_damping(r2_jk.sqrt(), c_jk, params)
        * xtb_screened_edge_damping(r2_ik.sqrt(), c_ik, params);
    let energy = Dual9::constant(-c9) * fdmp * angular;

    let mut gradient = [[0.0; 3]; 3];
    for atom in 0..3 {
        for axis in 0..3 {
            gradient[atom][axis] = energy.deriv[3 * atom + axis];
        }
    }
    let c9_adjoint = -fdmp.value * angular.value;

    AtmDualResult {
        energy: energy.value,
        c9_adjoint,
        gradient,
    }
}

/// The 9×9 Cartesian **geometry** Hessian of a single screened-ATM triple energy
/// (atoms `i,j,k` × `xyz`, flattened as `3·atom + axis`), holding ALL
/// descriptor-derived parameters FIXED — the triple dispersion coefficient `c9`
/// and the element-constant edge critical radii `c_ij, c_jk, c_ik` — while the
/// radial screening `f_damp(r)` IS recomputed at the displaced distances (its
/// `∂f_damp/∂r`, `∂²f_damp/∂r²` are genuine parts of the geometry Hessian; freezing
/// `f_damp` itself would drop them). Obtained by central-differencing the analytic
/// `Dual9` 9-vector gradient of `xtb_screened_atm_energy_dual` — a
/// semi-analytic Hessian (analytic first derivatives + one FD level), consistent
/// with the EEQ / scaled-overlap FD convention used across the analytic-Hessian
/// parts. The returned [`AtmTripleGeometryHessian::hessian`] is symmetrized.
///
/// The `C9(CN, q)` descriptor response is deliberately NOT folded in here
/// (double-count discipline). The screened-ATM energy is LINEAR in `c9`
/// (`E = c9·h(R)`, with `h = ∂E/∂c9 = c9_adjoint` the pure geometry factor), so the
/// molecular Hessian layer completes each triple as
/// `d²E/dR_a dR_b = c9·h_ab + h_a·C9_b + h_b·C9_a + h·C9_ab`, where `c9·h_ab` is
/// [`hessian`](AtmTripleGeometryHessian::hessian), `h_a` is
/// [`c9_adjoint_gradient`](AtmTripleGeometryHessian::c9_adjoint_gradient), `h`
/// is [`c9_adjoint`](AtmTripleGeometryHessian::c9_adjoint), and the
/// `C9_a`/`C9_ab` come from the model chain ([`d4_three_body_c9_second_derivatives`]
/// composed with the CN/charge geometry derivatives). Because `∂²E/∂c9² = 0`, there
/// is no `C9_a·C9_b` term.
#[derive(Clone, Copy, Debug)]
pub struct AtmTripleGeometryHessian {
    pub energy: f64,
    /// Fixed-descriptor energy gradient (9-vector, `= c9·∂h/∂R`).
    pub gradient: [f64; 9],
    /// Fixed-descriptor energy Hessian `∂²E/∂R_a∂R_b` (symmetrized).
    pub hessian: [[f64; 9]; 9],
    /// `h = ∂E/∂c9` (the geometry factor `= c9_adjoint`) at the reference geometry.
    pub c9_adjoint: f64,
    /// `∂h/∂R` (9-vector) — geometry gradient of the `c9` factor for the C9 chain.
    pub c9_adjoint_gradient: [f64; 9],
}

use crate::formula::forward2::Trio2;

/// The screened edge damping `(r / (r + r0*screen))^3` in [`Trio2`] form --
/// the exact mirror of [`xtb_screened_edge_damping`].
fn xtb_screened_edge_damping_trio(r: Trio2, rdamp: f64, params: D4SRevParameters) -> Trio2 {
    let r0 = params.base.a1 * rdamp + params.base.a2;
    let arg = Trio2::constant(-params.a3).mul(r.sub(Trio2::constant(params.a4 * rdamp)));
    let screen = Trio2::constant(0.5).mul(Trio2::constant(1.0).add(arg.erf()));
    let reff = r.add(Trio2::constant(r0).mul(screen));
    r.div(reff).powi3()
}

#[allow(clippy::too_many_arguments)]
pub fn xtb_screened_atm_triple_geometry_hessian(
    pos_i: [f64; 3],
    pos_j: [f64; 3],
    pos_k: [f64; 3],
    c9: f64,
    c_ij: f64,
    c_jk: f64,
    c_ik: f64,
    params: D4SRevParameters,
    step: f64,
) -> AtmTripleGeometryHessian {
    // FULLY ANALYTIC (no finite difference; `step` retained for signature
    // compatibility -- the FD reference is
    // [`xtb_screened_atm_triple_geometry_hessian_fd`]). The screened-ATM
    // geometry factor is a function of the THREE SQUARED distances alone
    // (`h(u)`, `u = (r2_ij, r2_jk, r2_ik)` -- the exact expression the
    // [`Dual9`] energy evaluates), so `h`'s exact 3x3 gradient/Hessian from
    // the [`Trio2`] forward mode chains to the Cartesian 9x9 through the
    // QUADRATIC maps `u_k(R)`:
    //
    //   H[a][b] = sum_k h_k d2u_k[a][b] + sum_kl h_kl du_k[a] du_l[b]
    //
    // with `du_k` linear and `d2u_k` constant.
    let _ = step;
    let d_ij = [
        pos_j[0] - pos_i[0],
        pos_j[1] - pos_i[1],
        pos_j[2] - pos_i[2],
    ];
    let d_jk = [
        pos_k[0] - pos_j[0],
        pos_k[1] - pos_j[1],
        pos_k[2] - pos_j[2],
    ];
    let d_ik = [
        pos_k[0] - pos_i[0],
        pos_k[1] - pos_i[1],
        pos_k[2] - pos_i[2],
    ];
    let sq = |d: [f64; 3]| d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let r2_ij = Trio2::variable(sq(d_ij), 0);
    let r2_jk = Trio2::variable(sq(d_jk), 1);
    let r2_ik = Trio2::variable(sq(d_ik), 2);

    // Geometry factor h = fdmp * angular (E = -c9 * h), mirroring
    // xtb_screened_atm_energy_dual exactly.
    let rrr2 = r2_ij.mul(r2_jk).mul(r2_ik);
    let rrr1 = rrr2.sqrt();
    let rrr3 = rrr1.mul(rrr2);
    let ang_fact = Trio2::constant(0.375).div(rrr2.mul(rrr3));
    let angular = ang_fact
        .mul(r2_ij.add(r2_jk).sub(r2_ik))
        .mul(r2_ij.sub(r2_jk).add(r2_ik))
        .mul(r2_ik.add(r2_jk).sub(r2_ij))
        .add(Trio2::constant(1.0).div(rrr3));
    let fdmp = Trio2::constant(params.base.s9)
        .mul(xtb_screened_edge_damping_trio(r2_ij.sqrt(), c_ij, params))
        .mul(xtb_screened_edge_damping_trio(r2_jk.sqrt(), c_jk, params))
        .mul(xtb_screened_edge_damping_trio(r2_ik.sqrt(), c_ik, params));
    let h_factor = fdmp.mul(angular);

    // Quadratic maps u_k(R): first derivatives (9-vectors) and constant
    // second derivatives. u = |x_p - x_q|^2 with (p, q) per distance:
    // r2_ij -> (j, i), r2_jk -> (k, j), r2_ik -> (k, i).
    let pairs: [(usize, usize, [f64; 3]); 3] = [(1, 0, d_ij), (2, 1, d_jk), (2, 0, d_ik)];
    let mut du = [[0.0f64; 9]; 3];
    for (k, &(p, q, d)) in pairs.iter().enumerate() {
        for axis in 0..3 {
            du[k][3 * p + axis] += 2.0 * d[axis];
            du[k][3 * q + axis] -= 2.0 * d[axis];
        }
    }
    let d2u = |k: usize, a: usize, b: usize| -> f64 {
        let (p, q, _) = pairs[k];
        let (atom_a, axis_a) = (a / 3, a % 3);
        let (atom_b, axis_b) = (b / 3, b % 3);
        if axis_a != axis_b {
            return 0.0;
        }
        let sign_a = if atom_a == p {
            1.0
        } else if atom_a == q {
            -1.0
        } else {
            return 0.0;
        };
        let sign_b = if atom_b == p {
            1.0
        } else if atom_b == q {
            -1.0
        } else {
            return 0.0;
        };
        2.0 * sign_a * sign_b
    };

    let mut gradient = [0.0f64; 9];
    let mut hessian = [[0.0f64; 9]; 9];
    let mut c9_adjoint_gradient = [0.0f64; 9];
    for a in 0..9 {
        let mut g = 0.0;
        for k in 0..3 {
            g += h_factor.g[k] * du[k][a];
        }
        gradient[a] = -c9 * g;
        c9_adjoint_gradient[a] = -g;
        for b in 0..9 {
            let mut value = 0.0;
            for k in 0..3 {
                value += h_factor.g[k] * d2u(k, a, b);
                for l in 0..3 {
                    value += h_factor.h[k][l] * du[k][a] * du[l][b];
                }
            }
            hessian[a][b] = -c9 * value;
        }
    }

    AtmTripleGeometryHessian {
        energy: -c9 * h_factor.v,
        gradient,
        hessian,
        c9_adjoint: -h_factor.v,
        c9_adjoint_gradient,
    }
}

/// The original SEMI-ANALYTIC version (central difference of the [`Dual9`]
/// analytic gradient) -- retained as the TEST REFERENCE for the closed-form
/// [`xtb_screened_atm_triple_geometry_hessian`].
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn xtb_screened_atm_triple_geometry_hessian_fd(
    pos_i: [f64; 3],
    pos_j: [f64; 3],
    pos_k: [f64; 3],
    c9: f64,
    c_ij: f64,
    c_jk: f64,
    c_ik: f64,
    params: D4SRevParameters,
    step: f64,
) -> AtmTripleGeometryHessian {
    let ref_coords = [pos_i, pos_j, pos_k];
    let eval = |coords: [[f64; 3]; 3]| {
        xtb_screened_atm_energy_dual(
            coords[0], coords[1], coords[2], c9, c_ij, c_jk, c_ik, params,
        )
    };
    let flatten = |r: &AtmDualResult| {
        let mut g = [0.0f64; 9];
        for atom in 0..3 {
            for axis in 0..3 {
                g[3 * atom + axis] = r.gradient[atom][axis];
            }
        }
        g
    };
    let base = eval(ref_coords);
    let base_grad = flatten(&base);

    let mut raw = [[0.0f64; 9]; 9];
    let mut c9_adjoint_gradient = [0.0f64; 9];
    for b in 0..9 {
        let (atom, axis) = (b / 3, b % 3);
        let mut plus = ref_coords;
        plus[atom][axis] += step;
        let mut minus = ref_coords;
        minus[atom][axis] -= step;
        let rp = eval(plus);
        let rm = eval(minus);
        let gp = flatten(&rp);
        let gm = flatten(&rm);
        for a in 0..9 {
            raw[a][b] = (gp[a] - gm[a]) / (2.0 * step);
        }
        c9_adjoint_gradient[b] = (rp.c9_adjoint - rm.c9_adjoint) / (2.0 * step);
    }
    // Symmetrize the coordinate Hessian (the true energy Hessian is symmetric; the
    // per-column central difference of the analytic gradient is only symmetric up
    // to the FD truncation error).
    let mut hessian = [[0.0f64; 9]; 9];
    for a in 0..9 {
        for b in 0..9 {
            hessian[a][b] = 0.5 * (raw[a][b] + raw[b][a]);
        }
    }

    AtmTripleGeometryHessian {
        energy: base.energy,
        gradient: base_grad,
        hessian,
        c9_adjoint: base.c9_adjoint,
        c9_adjoint_gradient,
    }
}

/// The screened ATM edge damping `(r/(r + r0·screen))³`, generic over
/// [`Scalar`] (the generic charge value paths) — the [`Scalar`] mirror of the `Dual9` routine
/// `xtb_screened_edge_damping` below, in its exact operation sequence, so
/// the `f64` instantiation reproduces the Dual9 `value` bit for bit. The
/// Dual9 route stays untouched: it is the production ATM gradient path and the
/// gate reference (`crate::jet::charge_slice`). No guards, no kinks.
pub fn xtb_screened_edge_damping_value<T: Scalar>(r: T, rdamp: f64, params: D4SRevParameters) -> T
where
    f64: LhsOps<T>,
{
    let r0 = screened_critical_radius(rdamp, params);
    let arg = -params.a3 * (r - screened_argument_offset(rdamp, params));
    let screen = 0.5 * (1.0 + arg.erf());
    let reff = r + r0 * screen;
    let ratio = r / reff;
    ratio.powi(3)
}

/// The screened ATM triple energy `E = −c9·f_damp(R)·angular(R)`, generic over
/// [`Scalar`] in the NINE Cartesian vertex coordinates (the generic charge value paths, design §1.3
/// (the generic charge value paths)). Seeding the nine coordinates of a [`Jet`](crate::jet::Jet) gives
/// every mixed geometry derivative up to order 4; the `Dual9` route
/// `xtb_screened_atm_energy_dual` (exact first derivatives) and the
/// `Trio2` route `xtb_screened_atm_triple_geometry_hessian` (exact 9×9
/// Hessian) are untouched and are the gate references.
///
/// The operation sequence mirrors `xtb_screened_atm_energy_dual` literally
/// (same pair-vector orientation `j − i`, `k − i`, `k − j`, same squared
/// distances, same `rrr2 → rrr1 → rrr3` chain, same `0.375/(rrr2·rrr3)`
/// prefactor and the same triple product), so at `T = f64` it reproduces that
/// routine's `energy` field bit for bit. No guards, no kinks: the
/// coincident-vertex refusal lives in the callers' neighbour lists.
#[allow(clippy::too_many_arguments)]
pub fn xtb_screened_atm_energy_value<T: Scalar>(
    pos_i: [T; 3],
    pos_j: [T; 3],
    pos_k: [T; 3],
    c9: f64,
    c_ij: f64,
    c_jk: f64,
    c_ik: f64,
    params: D4SRevParameters,
) -> T
where
    f64: LhsOps<T>,
{
    let sub = |lhs: [T; 3], rhs: [T; 3]| [lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]];
    let dot = |lhs: [T; 3], rhs: [T; 3]| lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
    let r_ij_vec = sub(pos_j, pos_i);
    let r_ik_vec = sub(pos_k, pos_i);
    let r_jk_vec = sub(pos_k, pos_j);
    let r2_ij = dot(r_ij_vec, r_ij_vec);
    let r2_ik = dot(r_ik_vec, r_ik_vec);
    let r2_jk = dot(r_jk_vec, r_jk_vec);

    let rrr2 = r2_ij * r2_jk * r2_ik;
    let rrr1 = rrr2.sqrt();
    let rrr3 = rrr1 * rrr2;
    let ang_fact = 0.375 / (rrr2 * rrr3);
    let angular =
        ang_fact * (r2_ij + r2_jk - r2_ik) * (r2_ij - r2_jk + r2_ik) * (-r2_ij + r2_jk + r2_ik)
            + 1.0 / rrr3;
    let fdmp = params.base.s9
        * xtb_screened_edge_damping_value(r2_ij.sqrt(), c_ij, params)
        * xtb_screened_edge_damping_value(r2_jk.sqrt(), c_jk, params)
        * xtb_screened_edge_damping_value(r2_ik.sqrt(), c_ik, params);
    -c9 * fdmp * angular
}

pub(crate) fn xtb_screened_edge_damping(r: Dual9, rdamp: f64, params: D4SRevParameters) -> Dual9 {
    let r0 = params.base.a1 * rdamp + params.base.a2;
    let arg = Dual9::constant(-params.a3) * (r - Dual9::constant(params.a4 * rdamp));
    let screen = Dual9::constant(0.5) * (Dual9::constant(1.0) + arg.erf());
    let reff = r + Dual9::constant(r0) * screen;
    let ratio = r / reff;
    ratio.powi(3)
}

pub(crate) fn xtb_zero_damped_atm_energy(
    pos_i: [f64; 3],
    pos_j: [f64; 3],
    pos_k: [f64; 3],
    c9: f64,
    c_ij: f64,
    c_jk: f64,
    c_ik: f64,
    scale_factor: f64,
    alp: i32,
) -> (f64, f64) {
    let r_ij = [
        pos_j[0] - pos_i[0],
        pos_j[1] - pos_i[1],
        pos_j[2] - pos_i[2],
    ];
    let r_ik = [
        pos_k[0] - pos_i[0],
        pos_k[1] - pos_i[1],
        pos_k[2] - pos_i[2],
    ];
    let r_jk = [
        pos_k[0] - pos_j[0],
        pos_k[1] - pos_j[1],
        pos_k[2] - pos_j[2],
    ];
    let r2_ij = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    let r2_ik = r_ik[0] * r_ik[0] + r_ik[1] * r_ik[1] + r_ik[2] * r_ik[2];
    let r2_jk = r_jk[0] * r_jk[0] + r_jk[1] * r_jk[1] + r_jk[2] * r_jk[2];
    if r2_ij <= 1.0e-28 || r2_ik <= 1.0e-28 || r2_jk <= 1.0e-28 {
        return (0.0, 0.0);
    }

    let rrr2 = r2_ij * r2_jk * r2_ik;
    let rrr1 = rrr2.sqrt();
    let rrr3 = rrr1 * rrr2;
    let ang_fact = 0.375 / (rrr2 * rrr3);
    let angular =
        ang_fact * (r2_ij + r2_jk - r2_ik) * (r2_ij - r2_jk + r2_ik) * (-r2_ij + r2_jk + r2_ik)
            + 1.0 / rrr3;
    let cralp = ((c_ij * c_jk * c_ik) / rrr1).powf(alp as f64 / 3.0);
    let fdmp = 1.0 / (1.0 + 6.0 * cralp);
    let c9_adjoint = -scale_factor * fdmp * angular;
    (c9_adjoint * c9, c9_adjoint)
}

#[cfg(test)]
mod atm_hessian_tests {
    use super::*;

    #[test]
    fn rational_pair_curvatures_match_the_short_and_long_range_limits() {
        let (c6, s6, s8, kappa, rdamp, a1, a2) = (2.0, 1.0, 0.5, 3.0, 2.0, 0.4, 1.0);
        let r0: f64 = 1.8;
        let mut relative_error = 0.0_f64;
        let mut translation_error = 0.0_f64;
        for x in [2.0_f64.powi(-12), 2.0_f64.powi(-6), 1.0, 64.0] {
            let r = r0 * x;
            let mut reference = [0.0; 3];
            for (order, coefficient) in [(6, s6), (8, s8 * kappa)] {
                let n = f64::from(order);
                let power = x.powi(order);
                let inverse = (1.0 + power).recip();
                let strength = c6 * coefficient / r0.powi(order);
                reference[0] -= strength * inverse;
                let slope = strength * inverse.powi(2) * n * x.powi(order - 1) / r0;
                reference[1] += slope;
                reference[2] += slope * ((n - 1.0) - 2.0 * n * power * inverse) / r;
            }
            let radial =
                d4_two_body_rational_radial_second_derivatives(r, s6, s8, kappa, rdamp, a1, a2);
            let pair = d4_two_body_pair_energy_second_derivatives(
                r,
                c6,
                [0.0; 4],
                [[0.0; 4]; 4],
                s6,
                s8,
                kappa,
                rdamp,
                a1,
                a2,
            );
            for (actual, expected) in [-c6 * radial.g, pair.gradient[0], pair.hessian[0][0]]
                .into_iter()
                .zip(reference)
            {
                relative_error = relative_error.max((actual / expected - 1.0).abs());
            }
            assert!(pair.gradient[1..].iter().all(|&v| v == 0.0));
            for direction in [
                [1.0, 0.0, 0.0],
                [
                    1.0 / 6.0_f64.sqrt(),
                    2.0 / 6.0_f64.sqrt(),
                    -1.0 / 6.0_f64.sqrt(),
                ],
            ] {
                let transverse = pair.gradient[0] / r;
                let relative_hessian = |i: usize, j: usize| {
                    f64::from(i == j) * transverse
                        + (pair.hessian[0][0] - transverse) * direction[i] * direction[j]
                };
                let cartesian = |i: usize, j: usize| {
                    let sign = if (i / 3) == (j / 3) { 1.0 } else { -1.0 };
                    sign * relative_hessian(i % 3, j % 3)
                };
                for i in 0..6 {
                    for axis in 0..3 {
                        translation_error = translation_error
                            .max((cartesian(i, axis) + cartesian(i, 3 + axis)).abs());
                    }
                }
                let eigen_radial = (0..3)
                    .flat_map(|i| {
                        (0..3).map(move |j| direction[i] * direction[j] * relative_hessian(i, j))
                    })
                    .sum::<f64>();
                let eigen_transverse =
                    ((0..3).map(|i| relative_hessian(i, i)).sum::<f64>() - eigen_radial) / 2.0;
                relative_error = relative_error.max((eigen_radial / reference[2] - 1.0).abs());
                relative_error =
                    relative_error.max((eigen_transverse * r / reference[1] - 1.0).abs());
            }
            if x < 1.0 {
                let slope = pair.gradient[0] / r.powi(5);
                let curvature = pair.hessian[0][0] / r.powi(4);
                assert!(slope > 0.0 && curvature > 0.0);
                relative_error =
                    relative_error.max((slope / (reference[1] / r.powi(5)) - 1.0).abs());
                relative_error =
                    relative_error.max((curvature / (reference[2] / r.powi(4)) - 1.0).abs());
            }
        }
        let contact =
            d4_two_body_rational_radial_second_derivatives(0.0, s6, s8, kappa, rdamp, a1, a2);
        assert!(contact.g.is_finite() && contact.g > 0.0);
        assert_eq!((contact.dg_dr, contact.d2g_dr2), (0.0, 0.0));
        assert!(relative_error < 1.0e-11 && translation_error == 0.0);
        eprintln!("D4 radial/transverse maximum relative error {relative_error:.3e}");
    }

    #[test]
    fn screened_atm_near_collinearity_matches_direct_cartesian_differentiation() {
        type J = crate::jet::Jet<9, 2, 55>;
        let mut params = D4SRevParameters::default();
        params.base.s9 = 1.0;
        params.base.a1 = 0.4;
        params.base.a2 = 1.0;
        params.a3 = 1.0;
        params.a4 = 1.0;
        let damping = [[0.0, 2.0, 4.0], [2.0, 0.0, 3.0], [4.0, 3.0, 0.0]];
        let c9 = 1.7;
        let independent = |positions: [[f64; 3]; 3]| {
            let p: [[J; 3]; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|k| J::variable(positions[i][k], 3 * i + k))
            });
            let dot =
                |x: [J; 3], y: [J; 3]| (0..3).fold(J::constant(0.0), |sum, k| sum + x[k] * y[k]);
            let difference = |i: usize, j: usize| std::array::from_fn(|k| p[i][k] - p[j][k]);
            let erf_series = |x: J| {
                let mut term = x;
                let mut sum = term;
                for n in 1..28 {
                    term *= -x * x / f64::from(n);
                    sum += term / f64::from(2 * n + 1);
                }
                std::f64::consts::FRAC_2_SQRT_PI * sum
            };
            let mut angular = J::constant(1.0);
            let mut radial = J::constant(1.0);
            for i in 0..3 {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                let left = difference(j, i);
                let right = difference(k, i);
                let distance = dot(left, left).sqrt();
                let other = dot(right, right).sqrt();
                angular *= dot(left, right) / (distance * other);
                let cutoff = damping[i][j];
                let screen = 0.5 * (1.0 + erf_series(cutoff - distance));
                radial /= (distance + (0.4 * cutoff + 1.0) * screen).powi(3);
            }
            -c9 * radial * (1.0 + 3.0 * angular)
        };
        let rotate = [[0.48, -0.64, 0.6], [0.8, 0.6, 0.0], [-0.36, 0.48, 0.8]];
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut oracle_error = [0.0_f64; 3];
        let mut covariance_error = 0.0_f64;
        let mut translation_error = 0.0_f64;
        let mut torque_error = 0.0_f64;
        for delta in [
            0.0,
            2.0_f64.powi(-10),
            -2.0_f64.powi(-10),
            2.0_f64.powi(-20),
            -2.0_f64.powi(-20),
        ] {
            let positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, delta, 0.0]];
            let reference = independent(positions);
            let g = reference.gradient();
            let h = reference.hessian();
            let scale = reference.value().abs();
            assert!(scale > 1.0e-7);
            let base = xtb_screened_atm_triple_geometry_hessian(
                positions[0],
                positions[1],
                positions[2],
                c9,
                2.0,
                3.0,
                4.0,
                params,
                0.0,
            );
            oracle_error[0] = oracle_error[0].max((base.energy - reference.value()).abs() / scale);
            for a in 0..9 {
                oracle_error[1] = oracle_error[1].max((base.gradient[a] - g[a]).abs() / scale);
                for b in 0..9 {
                    oracle_error[2] =
                        oracle_error[2].max((base.hessian[a][b] - h[a][b]).abs() / scale);
                }
            }
            for rotation in [identity, rotate] {
                for order in [
                    [0, 1, 2],
                    [0, 2, 1],
                    [1, 0, 2],
                    [1, 2, 0],
                    [2, 0, 1],
                    [2, 1, 0],
                ] {
                    let mapped = order.map(|atom| {
                        rotation.map(|row| (0..3).map(|k| row[k] * positions[atom][k]).sum())
                    });
                    let edges = [
                        damping[order[0]][order[1]],
                        damping[order[1]][order[2]],
                        damping[order[0]][order[2]],
                    ];
                    let actual = xtb_screened_atm_triple_geometry_hessian(
                        mapped[0], mapped[1], mapped[2], c9, edges[0], edges[1], edges[2], params,
                        0.0,
                    );
                    assert!((actual.energy - base.energy).abs() < scale * 1e-11);
                    for a in 0..9 {
                        let ga = (0..3)
                            .map(|i| rotation[a % 3][i] * base.gradient[3 * order[a / 3] + i])
                            .sum::<f64>();
                        covariance_error =
                            covariance_error.max((actual.gradient[a] - ga).abs() / scale);
                        for b in 0..9 {
                            let hab = (0..3)
                                .flat_map(|i| {
                                    (0..3).map(move |j| {
                                        rotation[a % 3][i]
                                            * base.hessian[3 * order[a / 3] + i]
                                                [3 * order[b / 3] + j]
                                            * rotation[b % 3][j]
                                    })
                                })
                                .sum::<f64>();
                            covariance_error =
                                covariance_error.max((actual.hessian[a][b] - hab).abs() / scale);
                        }
                        for axis in 0..3 {
                            let sum = (0..3)
                                .map(|atom| actual.hessian[a][3 * atom + axis])
                                .sum::<f64>();
                            translation_error = translation_error.max(sum.abs() / scale);
                        }
                    }
                    for axis in 0..3 {
                        let force = (0..3)
                            .map(|atom| actual.gradient[3 * atom + axis])
                            .sum::<f64>();
                        translation_error = translation_error.max(force.abs() / scale);
                        let j = (axis + 1) % 3;
                        let k = (axis + 2) % 3;
                        let torque = (0..3)
                            .map(|atom| {
                                mapped[atom][j] * actual.gradient[3 * atom + k]
                                    - mapped[atom][k] * actual.gradient[3 * atom + j]
                            })
                            .sum::<f64>();
                        torque_error = torque_error.max(torque.abs() / scale);
                    }
                }
            }
        }
        assert!(oracle_error[0] < 1e-11 && oracle_error[1..].iter().all(|&v| v < 1e-8));
        assert!(covariance_error < 1e-10 && translation_error < 1e-10 && torque_error < 1e-10);
        eprintln!(
            "ATM normalized energy, gradient and Hessian errors {oracle_error:?}; covariance {covariance_error:.3e}, translation {translation_error:.3e}, torque {torque_error:.3e}"
        );
    }

    /// The CLOSED-FORM ATM triple Hessian (Trio2 forward mode over the squared
    /// distances) vs the semi-analytic FD-of-Dual9-gradient reference, on an
    /// asymmetric triangle with default screened parameters -- every output
    /// field (energy, gradient, Hessian, c9 adjoint + its gradient).
    #[test]
    fn atm_triple_geometry_hessian_analytic_matches_fd_reference() {
        let params = D4SRevParameters::default();
        let pos_i = [0.10, -0.20, 0.05];
        let pos_j = [2.30, 0.40, -0.30];
        let pos_k = [-0.70, 2.10, 1.20];
        let (c9, c_ij, c_jk, c_ik) = (14.7, 5.2, 4.1, 6.3);
        let analytic = xtb_screened_atm_triple_geometry_hessian(
            pos_i, pos_j, pos_k, c9, c_ij, c_jk, c_ik, params, 1.0e-4,
        );
        let fd = xtb_screened_atm_triple_geometry_hessian_fd(
            pos_i, pos_j, pos_k, c9, c_ij, c_jk, c_ik, params, 1.0e-4,
        );
        assert!((analytic.energy - fd.energy).abs() < 1.0e-12);
        assert!((analytic.c9_adjoint - fd.c9_adjoint).abs() < 1.0e-12);
        let mut worst_grad = 0.0_f64;
        let mut worst_adj = 0.0_f64;
        let mut worst_hess = 0.0_f64;
        for a in 0..9 {
            worst_grad = worst_grad.max((analytic.gradient[a] - fd.gradient[a]).abs());
            worst_adj =
                worst_adj.max((analytic.c9_adjoint_gradient[a] - fd.c9_adjoint_gradient[a]).abs());
            for b in 0..9 {
                worst_hess = worst_hess.max((analytic.hessian[a][b] - fd.hessian[a][b]).abs());
            }
        }
        eprintln!(
            "ATM analytic vs FD reference: grad {worst_grad:.3e}, c9-adj grad {worst_adj:.3e}, \
             hessian {worst_hess:.3e}"
        );
        assert!(worst_grad < 1.0e-12, "gradient mismatch {worst_grad:.3e}");
        assert!(
            worst_adj < 1.0e-8,
            "c9 adjoint gradient mismatch {worst_adj:.3e}"
        );
        assert!(worst_hess < 1.0e-8, "hessian mismatch {worst_hess:.3e}");
    }
}

/// the generic charge value paths bit-identity references (design §1.6(b)). Nothing in this file was
/// genericized IN PLACE, so there are no frozen copies: each extracted value
/// path is compared, on a fixed 1000-point grid, against the LIVE production
/// routine it was extracted from — `d4_screened_damping` (`f64`),
/// `xtb_screened_edge_damping` and `xtb_screened_atm_energy_dual` (both
/// `Dual9`) — which is strictly stronger than a frozen copy because it also
/// catches drift in the reference. Delete in retiring the legacy dual numbers together with the Dual9 route.
#[cfg(test)]
mod legacy {
    use super::*;

    const GRID: usize = 1000;

    fn unit(i: usize) -> (f64, f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        let w = (u * 0.414_213_562_373_095 * 53.0).fract();
        (u, v, w)
    }

    fn assert_bits(what: &str, i: usize, new: f64, old: f64) {
        assert_eq!(
            new.to_bits(),
            old.to_bits(),
            "{what}: bit drift at grid point {i}: generic {new:e} vs reference {old:e}"
        );
    }

    /// The three lines of `d4_screened_damping` that build `reff`, VERBATIM.
    ///
    /// The production struct only exposes `1/reff`, and `x -> 1/x` is NOT
    /// injective on bit patterns, so comparing reciprocals can round a 1-ulp
    /// drift in `reff` itself away. Compare the radius directly against these
    /// lines, and keep the reciprocal comparison beside it (an audit
    /// a review finding).
    fn screened_effective_radius(r: f64, rdamp: f64, params: D4SRevParameters) -> f64 {
        let r0 = params.base.a1 * rdamp + params.base.a2;
        let argument = -params.a3 * (r - params.a4 * rdamp);
        let screen = 0.5 * (1.0 + erf(argument));
        r + r0 * screen
    }

    fn params_at(i: usize) -> D4SRevParameters {
        let (u, v, w) = unit(i);
        let mut params = D4SRevParameters::default();
        // Sweep the damping parameters too: a1 (the rdamp slope) is 0 in the
        // shipped set, so vary it to exercise `r0 = a1·rdamp + a2` fully.
        params.base.a1 = 0.2 * u;
        params.base.a2 = 6.0 + 4.0 * v;
        params.a3 = 0.2 + 0.8 * w;
        params.a4 = 0.4 + 0.5 * u;
        params
    }

    /// `r ∈ [0.8, 15]` bohr, `rdamp ∈ [1, 9]` bohr — the physical domain of the
    /// screened two-body damping and the screened ATM edge damping.
    #[test]
    fn screened_damping_value_paths_are_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, _) = unit(i);
            let r = 0.8 + 14.2 * u;
            let rdamp = 1.0 + 8.0 * v;
            let params = params_at(i);

            let reference = d4_screened_damping(r, rdamp, params);
            assert_bits(
                "d4_screened_inverse_radius",
                i,
                d4_screened_inverse_radius(r, rdamp, params),
                reference.inv_reff,
            );
            // reff itself, compared DIRECTLY against the verbatim legacy
            // lines: routing it through 1/reff would let a 1-ulp drift in the
            // radius round away. The reciprocal
            // comparison stays as the second, weaker check.
            let reff = d4_screened_effective_radius::<f64>(r, rdamp, params);
            assert!(reff > 0.0, "reff must stay positive on the gate grid");
            assert_bits(
                "d4_screened_effective_radius",
                i,
                reff,
                screened_effective_radius(r, rdamp, params),
            );
            assert_bits(
                "d4_screened_effective_radius (reciprocal)",
                i,
                1.0 / reff,
                reference.inv_reff,
            );

            assert_bits(
                "xtb_screened_edge_damping_value",
                i,
                xtb_screened_edge_damping_value::<f64>(r, rdamp, params),
                xtb_screened_edge_damping(Dual9::constant(r), rdamp, params).value,
            );
        }
    }

    /// A generic (scalene, non-degenerate) triangle swept over 1000 points,
    /// against the production [`Dual9`] ATM triple energy.
    #[test]
    fn screened_atm_triple_energy_is_bit_identical_at_f64() {
        let mut nontrivial = 0usize;
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let pos_i = [0.0, 0.0, 0.0];
            let pos_j = [3.0 + 4.0 * u, 0.4 * v, -0.3 * w];
            let pos_k = [1.1 - 0.7 * w, 3.4 + 3.0 * v, 0.9 + 1.4 * u];
            let params = params_at(i);
            let (c9, c_ij, c_jk, c_ik) = (-2.5 - 3.0 * v, 3.0 + u, 3.4 + w, 2.8 + v);

            let reference =
                xtb_screened_atm_energy_dual(pos_i, pos_j, pos_k, c9, c_ij, c_jk, c_ik, params);
            let generic = xtb_screened_atm_energy_value::<f64>(
                pos_i, pos_j, pos_k, c9, c_ij, c_jk, c_ik, params,
            );
            assert_bits(
                "xtb_screened_atm_energy_value",
                i,
                generic,
                reference.energy,
            );
            if reference.energy.abs() > 1.0e-12 {
                nontrivial += 1;
            }
        }
        assert!(
            nontrivial >= 900,
            "only {nontrivial} of the 1000 triangles carried a non-trivial energy"
        );
    }
}
