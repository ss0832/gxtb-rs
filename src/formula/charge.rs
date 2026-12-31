// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use super::special::{SQRT_PI, erf};
use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;

pub fn e_increment(numbers: &[u8], pa_increment: &[f64]) -> f64 {
    numbers
        .iter()
        .filter_map(|&z| z.checked_sub(1))
        .filter_map(|z0| pa_increment.get(usize::from(z0)))
        .sum()
}

/// [`e_increment`] resolved PER ATOM, so the NN-xTB `increment` shift applies.
///
/// The element-indexed form above sums one table entry per atom, which cannot
/// express two carbons with different increments — the whole premise of the
/// model. With no model installed the per-atom lookup returns the same table
/// entry, so this is bit-identical to `e_increment` on the default path; the
/// gate for that is the bit-parity fixture set.
pub fn e_increment_per_atom(
    numbers: &[u8],
    view: &crate::parameters::GxtbParameterView<'_>,
) -> crate::error::Result<f64> {
    let mut total = 0.0;
    for (atom, &z) in numbers.iter().enumerate() {
        total += view.increment_for_atom(z, atom)?;
    }
    Ok(total)
}

#[derive(Clone, Debug, PartialEq)]
pub struct IncrementResult {
    pub energy: f64,
    pub gradient: Vec<[f64; 3]>,
}

pub fn e_increment_gradient(numbers: &[u8], pa_increment: &[f64]) -> IncrementResult {
    IncrementResult {
        energy: e_increment(numbers, pa_increment),
        gradient: vec![[0.0; 3]; numbers.len()],
    }
}

pub fn scaled_rep_alpha(alpha0: f64, kcn: f64, cn: f64) -> f64 {
    alpha0 * (1.0 + kcn * ((cn + 1.0e-12).sqrt() - 1.0e-6))
}

pub fn d_scaled_rep_alpha_dcn(alpha0: f64, kcn: f64, cn: f64) -> f64 {
    alpha0 * kcn / (2.0 * (cn + 1.0e-12).sqrt())
}

pub fn scaled_zeff(zeff0: f64, qscale: f64, q_eeqbc: f64) -> f64 {
    zeff0 * (1.0 - qscale * q_eeqbc)
}

pub fn d_scaled_zeff_dq(zeff0: f64, qscale: f64) -> f64 {
    -zeff0 * qscale
}

pub fn e_spin(m: &[f64], w: &[f64], nshell: usize) -> f64 {
    assert_eq!(m.len(), nshell);
    assert_eq!(w.len(), nshell * nshell);
    let mut energy = 0.0;
    for l in 0..nshell {
        for lp in 0..nshell {
            energy += 0.5 * m[l] * w[l * nshell + lp] * m[lp];
        }
    }
    energy
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpinGradientResult {
    pub energy: f64,
    pub magnetization_potential: Vec<f64>,
    pub alpha_shell_potential: Vec<f64>,
    pub beta_shell_potential: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

pub fn spin_potential(m: &[f64], w: &[f64], nshell: usize) -> Vec<f64> {
    assert_eq!(m.len(), nshell);
    assert_eq!(w.len(), nshell * nshell);
    let mut potential = vec![0.0; nshell];
    for l in 0..nshell {
        for lp in 0..nshell {
            potential[l] += w[l * nshell + lp] * m[lp];
        }
    }
    potential
}

pub fn spin_energy_potential_gradient(
    magnetization: &[f64],
    coupling: &[f64],
    natoms: usize,
    dmagnetization_dxyz: Option<&[Vec<[f64; 3]>]>,
) -> Result<SpinGradientResult> {
    let nshell = magnetization.len();
    if coupling.len() != nshell * nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "spin coupling matrix".to_string(),
            expected: format!("{} coupling entries", nshell * nshell),
            actual: format!("{} coupling entries", coupling.len()),
        });
    }
    if let Some(derivatives) = dmagnetization_dxyz
        && derivatives.len() != nshell
    {
        return Err(GxtbError::DimensionMismatch {
            context: "spin magnetization derivative rows".to_string(),
            expected: format!("{nshell} shell derivative rows"),
            actual: format!("{} shell derivative rows", derivatives.len()),
        });
    }

    let energy = e_spin(magnetization, coupling, nshell);
    let magnetization_potential = spin_potential(magnetization, coupling, nshell);
    let alpha_shell_potential = magnetization_potential.clone();
    let beta_shell_potential = magnetization_potential
        .iter()
        .map(|value| -*value)
        .collect::<Vec<_>>();
    let mut gradient = vec![[0.0; 3]; natoms];

    if let Some(derivatives) = dmagnetization_dxyz {
        for shell in 0..nshell {
            if derivatives[shell].len() != natoms {
                return Err(GxtbError::DimensionMismatch {
                    context: "spin magnetization derivative row".to_string(),
                    expected: format!("{natoms} Cartesian derivative rows"),
                    actual: format!("{} Cartesian derivative rows", derivatives[shell].len()),
                });
            }
            for atom in 0..natoms {
                for axis in 0..3 {
                    gradient[atom][axis] +=
                        magnetization_potential[shell] * derivatives[shell][atom][axis];
                }
            }
        }
    }

    Ok(SpinGradientResult {
        energy,
        magnetization_potential,
        alpha_shell_potential,
        beta_shell_potential,
        gradient,
    })
}

/// `0.5 * c` hoisted out of the generic bodies below (design §1.2 `LhsOps`
/// pitfall): inside a body carrying `where f64: LhsOps<T>` rustc resolves an
/// `f64 * f64` product against the where-clause candidate `f64: Mul<T>`, so
/// parameter-only arithmetic must live in a non-generic helper. The `f64`
/// instantiation therefore keeps the original `0.5 * c * …` association bit
/// for bit.
#[inline(always)]
fn half(c: f64) -> f64 {
    0.5 * c
}

/// Fourth-order onsite charge energy `γ₄ q⁴/24`. Value path genericized over
/// [`Scalar`] (the generic charge value paths); bit-identical at `T = f64` (see the `legacy` test
/// module). No guards, no kinks.
pub fn e_fourth<T: Scalar>(q: T, gamma4: f64) -> T
where
    f64: LhsOps<T>,
{
    gamma4 * q.powi(4) / 24.0
}

/// Fourth-order onsite charge potential `γ₄ q³/6` (the generic charge value paths, see [`e_fourth`]).
pub fn v_fourth<T: Scalar>(q: T, gamma4: f64) -> T
where
    f64: LhsOps<T>,
{
    gamma4 * q.powi(3) / 6.0
}

/// Fourth-order onsite charge curvature `½ γ₄ q²` (the generic charge value paths, see [`e_fourth`]).
pub fn h_fourth<T: Scalar>(q: T, gamma4: f64) -> T
where
    f64: LhsOps<T>,
{
    half(gamma4) * q * q
}

pub fn qvszp_qeff(q: f64, cn: f64, k0: f64, k1: f64, k2: f64, k3: f64) -> f64 {
    crate::formula::qvszp_qeff_value(q, cn, k0, k1, k2, k3)
}

pub fn dqeff_dq(q: f64, cn: f64, k0: f64, k1: f64, k3: f64) -> f64 {
    crate::formula::qvszp_dqeff_dq(q, cn, k0, k1, k3)
}

pub fn dqeff_dcn(q: f64, cn: f64, k2: f64, k3: f64) -> f64 {
    crate::formula::qvszp_dqeff_dcn(q, cn, k2, k3)
}

/// `0.5 √(A B)`, the EEQ-BC pair-capacitance prefactor, hoisted out of the
/// generic body (see [`half`] for why).
#[inline(always)]
fn eeqbc_cpair_prefactor(cap_a: f64, cap_b: f64) -> f64 {
    0.5 * (cap_a * cap_b).sqrt()
}

/// EEQ-BC pair capacitance `½√(C_A C_B)·erfc(s(r−r0)/r0)`. Value path
/// genericized over [`Scalar`] (the generic charge value paths); bit-identical at `T = f64` (see the
/// `legacy` test module). No guards, no kinks.
pub fn eeqbc_cpair<T: Scalar>(r: T, r0: f64, scale: f64, cap_a: f64, cap_b: f64) -> T
where
    f64: LhsOps<T>,
{
    let x = scale * (r - r0) / r0;
    eeqbc_cpair_prefactor(cap_a, cap_b) * x.erfc()
}

pub fn eeqbc_dcpair_dr(r: f64, r0: f64, scale: f64, cap_a: f64, cap_b: f64) -> f64 {
    let x = scale * (r - r0) / r0;
    -(cap_a * cap_b).sqrt() * scale / (SQRT_PI * r0) * (-x * x).exp()
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChargeSolveResult {
    pub charges: Vec<f64>,
    pub lagrange_multiplier: f64,
    pub energy: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChargeResponseResult {
    pub dcharges: Vec<f64>,
    pub d_lagrange_multiplier: f64,
    pub energy_derivative: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EnChargesResult {
    pub charges: Vec<f64>,
    pub lagrange_multiplier: f64,
    pub charge_derivatives: Vec<Vec<[f64; 3]>>,
}

// EEQ 2019 coefficients for Z = 1-86 (doi:10.1063/1.5090222). The four arrays are
// bit-identical to the tables in xtb 6.7.1 (src/disp/encharges.f90,
// LGPL-3.0-or-later) and multicharge 0.6.0 (src/multicharge/param/eeq2019.f90,
// Apache-2.0). Array names and the form of the CN term match xtb. The import
// route was not recorded; see PARAMETER_NOTICES.md.
const D4_EN_MAX_ELEMENT: u8 = 86;

const D4_EN_CHI: [f64; 86] = [
    1.23695041, 1.26590957, 0.54341808, 0.99666991, 1.26691604, 1.40028282, 1.55819364, 1.56866440,
    1.57540015, 1.15056627, 0.55936220, 0.72373742, 1.12910844, 1.12306840, 1.52672442, 1.40768172,
    1.48154584, 1.31062963, 0.40374140, 0.75442607, 0.76482096, 0.98457281, 0.96702598, 1.05266584,
    0.93274875, 1.04025281, 0.92738624, 1.07419210, 1.07900668, 1.04712861, 1.15018618, 1.15388455,
    1.36313743, 1.36485106, 1.39801837, 1.18695346, 0.36273870, 0.58797255, 0.71961946, 0.96158233,
    0.89585296, 0.81360499, 1.00794665, 0.92613682, 1.09152285, 1.14907070, 1.13508911, 1.08853785,
    1.11005982, 1.12452195, 1.21642129, 1.36507125, 1.40340000, 1.16653482, 0.34125098, 0.58884173,
    0.68441115, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999,
    0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.56999999, 0.87936784,
    1.02761808, 0.93297476, 1.10172128, 0.97350071, 1.16695666, 1.23997927, 1.18464453, 1.14191734,
    1.12334192, 1.01485321, 1.12950808, 1.30804834, 1.33689961, 1.27465977,
];

const D4_EN_GAM: [f64; 86] = [
    -0.35015861,
    1.04121227,
    0.09281243,
    0.09412380,
    0.26629137,
    0.19408787,
    0.05317918,
    0.03151644,
    0.32275132,
    1.30996037,
    0.24206510,
    0.04147733,
    0.11634126,
    0.13155266,
    0.15350650,
    0.15250997,
    0.17523529,
    0.28774450,
    0.42937314,
    0.01896455,
    0.07179178,
    -0.01121381,
    -0.03093370,
    0.02716319,
    -0.01843812,
    -0.15270393,
    -0.09192645,
    -0.13418723,
    -0.09861139,
    0.18338109,
    0.08299615,
    0.11370033,
    0.19005278,
    0.10980677,
    0.12327841,
    0.25345554,
    0.58615231,
    0.16093861,
    0.04548530,
    -0.02478645,
    0.01909943,
    0.01402541,
    -0.03595279,
    0.01137752,
    -0.03697213,
    0.08009416,
    0.02274892,
    0.12801822,
    -0.02078702,
    0.05284319,
    0.07581190,
    0.09663758,
    0.09547417,
    0.07803344,
    0.64913257,
    0.15348654,
    0.05054344,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    0.11000000,
    -0.02786741,
    0.01057858,
    -0.03892226,
    -0.04574364,
    -0.03874080,
    -0.03782372,
    -0.07046855,
    0.09546597,
    0.21953269,
    0.02522348,
    0.15263050,
    0.08042611,
    0.01878626,
    0.08715453,
    0.10500484,
];

const D4_EN_KCN: [f64; 86] = [
    0.04916110,
    0.10937243,
    -0.12349591,
    -0.02665108,
    -0.02631658,
    0.06005196,
    0.09279548,
    0.11689703,
    0.15704746,
    0.07987901,
    -0.10002962,
    -0.07712863,
    -0.02170561,
    -0.04964052,
    0.14250599,
    0.07126660,
    0.13682750,
    0.14877121,
    -0.10219289,
    -0.08979338,
    -0.08273597,
    -0.01754829,
    -0.02765460,
    -0.02558926,
    -0.08010286,
    -0.04163215,
    -0.09369631,
    -0.03774117,
    -0.05759708,
    0.02431998,
    -0.01056270,
    -0.02692862,
    0.07657769,
    0.06561608,
    0.08006749,
    0.14139200,
    -0.05351029,
    -0.06701705,
    -0.07377246,
    -0.02927768,
    -0.03867291,
    -0.06929825,
    -0.04485293,
    -0.04800824,
    -0.01484022,
    0.07917502,
    0.06619243,
    0.02434095,
    -0.01505548,
    -0.03030768,
    0.01418235,
    0.08953411,
    0.08967527,
    0.07277771,
    -0.02129476,
    -0.06188828,
    -0.06568203,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.11000000,
    -0.03585873,
    -0.03132400,
    -0.05902379,
    -0.02827592,
    -0.07606260,
    -0.02123839,
    0.03814822,
    0.02146834,
    0.01580538,
    -0.00894298,
    -0.05864876,
    -0.01817842,
    0.07721851,
    0.07936083,
    0.05849285,
];

const D4_EN_ALP: [f64; 86] = [
    0.55159092, 0.66205886, 0.90529132, 1.51710827, 2.86070364, 1.88862966, 1.32250290, 1.23166285,
    1.77503721, 1.11955204, 1.28263182, 1.22344336, 1.70936266, 1.54075036, 1.38200579, 2.18849322,
    1.36779065, 1.27039703, 1.64466502, 1.58859404, 1.65357953, 1.50021521, 1.30104175, 1.46301827,
    1.32928147, 1.02766713, 1.02291377, 0.94343886, 1.14881311, 1.47080755, 1.76901636, 1.98724061,
    2.41244711, 2.26739524, 2.95378999, 1.20807752, 1.65941046, 1.62733880, 1.61344972, 1.63220728,
    1.60899928, 1.43501286, 1.54559205, 1.32663678, 1.37644152, 1.36051851, 1.23395526, 1.65734544,
    1.53895240, 1.97542736, 1.97636542, 2.05432381, 3.80138135, 1.43893803, 1.75505957, 1.59815118,
    1.76401732, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999,
    1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.63999999, 1.47055223,
    1.81127084, 1.40189963, 1.54015481, 1.33721475, 1.57165422, 1.04815857, 1.78342098, 2.79106396,
    1.78160840, 2.47588882, 2.37670734, 1.76613217, 2.66172302, 2.82773085,
];

pub fn d4_encharges_supported(atomic_numbers: &[u8]) -> bool {
    atomic_numbers
        .iter()
        .all(|&atomic_number| (1..=D4_EN_MAX_ELEMENT).contains(&atomic_number))
}

pub fn solve_d4_en_charges(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    coordination_numbers: &[f64],
    coordination_derivatives: &[Vec<[f64; 3]>],
    total_charge: f64,
    include_derivatives: bool,
) -> Result<EnChargesResult> {
    let n = atomic_numbers.len();
    if positions.len() != n || coordination_numbers.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 EN charge atom arrays".to_string(),
            expected: format!("{n} atom values"),
            actual: format!(
                "{} positions and {} CN values",
                positions.len(),
                coordination_numbers.len()
            ),
        });
    }
    if include_derivatives {
        validate_d4_en_charge_derivatives(n, coordination_derivatives)?;
    }
    if !d4_encharges_supported(atomic_numbers) {
        let unsupported = atomic_numbers
            .iter()
            .copied()
            .find(|&atomic_number| !(1..=D4_EN_MAX_ELEMENT).contains(&atomic_number))
            .unwrap_or(0);
        return Err(GxtbError::MissingParameter(format!(
            "D4 EN charge parameters for Z={unsupported}"
        )));
    }

    let mut system = vec![vec![0.0; n + 1]; n + 1];
    let mut rhs = vec![0.0; n + 1];
    let mut dxdcn = vec![0.0; n];
    for i in 0..n {
        let zi = d4_en_index(atomic_numbers[i])?;
        for j in 0..i {
            let zj = d4_en_index(atomic_numbers[j])?;
            let value =
                d4_en_gaussian_coulomb(positions[i], positions[j], D4_EN_ALP[zi], D4_EN_ALP[zj])?;
            system[i][j] = value;
            system[j][i] = value;
        }
        let cn = coordination_numbers[i].clamp(0.0, 8.0);
        let sqrt_cn = cn.sqrt();
        let tmp = D4_EN_KCN[zi] / (sqrt_cn + 1.0e-14);
        rhs[i] = -D4_EN_CHI[zi] + tmp * cn;
        dxdcn[i] = if coordination_numbers[i] < 8.0 {
            0.5 * tmp
        } else {
            0.0
        };
        system[i][i] = (2.0_f64 / std::f64::consts::PI).sqrt() / D4_EN_ALP[zi] + D4_EN_GAM[zi];
        system[i][n] = 1.0;
        system[n][i] = 1.0;
    }
    rhs[n] = total_charge;

    let solution = solve_dense_system(system.clone(), rhs)
        .ok_or_else(|| GxtbError::InvalidInput("D4 EN charge system is singular".to_string()))?;
    let charges = solution[..n].to_vec();
    let lagrange_multiplier = solution[n];
    let mut charge_derivatives = vec![vec![[0.0; 3]; n]; n];

    if include_derivatives {
        for moved_atom in 0..n {
            for axis in 0..3 {
                let mut response_rhs = vec![0.0; n + 1];
                for source_atom in 0..n {
                    response_rhs[source_atom] += dxdcn[source_atom]
                        * coordination_derivatives[source_atom][moved_atom][axis];
                }
                for i in 0..n {
                    let zi = d4_en_index(atomic_numbers[i])?;
                    for j in 0..i {
                        let zj = d4_en_index(atomic_numbers[j])?;
                        let dji = d4_en_gaussian_coulomb_derivative_axis(
                            positions[i],
                            positions[j],
                            D4_EN_ALP[zi],
                            D4_EN_ALP[zj],
                            moved_atom,
                            i,
                            j,
                            axis,
                        )?;
                        if dji != 0.0 {
                            response_rhs[i] -= dji * charges[j];
                            response_rhs[j] -= dji * charges[i];
                        }
                    }
                }
                let response =
                    solve_dense_system(system.clone(), response_rhs).ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "D4 EN charge response system is singular".to_string(),
                        )
                    })?;
                for atom in 0..n {
                    charge_derivatives[atom][moved_atom][axis] = response[atom];
                }
            }
        }
    }

    Ok(EnChargesResult {
        charges,
        lagrange_multiplier,
        charge_derivatives,
    })
}

pub fn eeqbc_charge_energy(charges: &[f64], xvec: &[f64], kernel: &Matrix) -> Result<f64> {
    validate_charge_inputs(charges, xvec, kernel, "EEQ-BC charge energy")?;
    let kq = kernel.mul_vec(charges)?;
    let quadratic: f64 = charges.iter().zip(kq.iter()).map(|(q, kq)| q * kq).sum();
    let linear: f64 = charges.iter().zip(xvec.iter()).map(|(q, x)| q * x).sum();
    Ok(0.5 * quadratic + linear)
}

pub fn eeqbc_charge_potential(charges: &[f64], xvec: &[f64], kernel: &Matrix) -> Result<Vec<f64>> {
    validate_charge_inputs(charges, xvec, kernel, "EEQ-BC charge potential")?;
    let mut potential = kernel.mul_vec(charges)?;
    for (value, x) in potential.iter_mut().zip(xvec.iter()) {
        *value += x;
    }
    Ok(potential)
}

pub fn solve_eeqbc_charges(
    xvec: &[f64],
    kernel: &Matrix,
    total_charge: f64,
) -> Result<ChargeSolveResult> {
    let n = xvec.len();
    if kernel.nrows() != n || kernel.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "EEQ-BC constrained solve".to_string(),
            expected: format!("{n}x{n} kernel"),
            actual: format!("{}x{} kernel", kernel.nrows(), kernel.ncols()),
        });
    }

    let mut system = vec![vec![0.0; n + 1]; n + 1];
    let mut rhs = vec![0.0; n + 1];
    for row in 0..n {
        for col in 0..n {
            system[row][col] = kernel[(row, col)];
        }
        system[row][n] = 1.0;
        system[n][row] = 1.0;
        rhs[row] = -xvec[row];
    }
    rhs[n] = total_charge;

    let solution = solve_dense_system(system, rhs).ok_or_else(|| {
        GxtbError::InvalidInput("EEQ-BC constrained charge system is singular".to_string())
    })?;
    let charges = solution[..n].to_vec();
    let lagrange_multiplier = solution[n];
    let energy = eeqbc_charge_energy(&charges, xvec, kernel)?;
    Ok(ChargeSolveResult {
        charges,
        lagrange_multiplier,
        energy,
    })
}

pub fn eeqbc_charge_response(
    charges: &[f64],
    lagrange_multiplier: f64,
    kernel: &Matrix,
    dxvec: &[f64],
    dkernel: &Matrix,
    dtotal_charge: f64,
) -> Result<ChargeResponseResult> {
    let n = charges.len();
    if dxvec.len() != n
        || kernel.nrows() != n
        || kernel.ncols() != n
        || dkernel.nrows() != n
        || dkernel.ncols() != n
    {
        return Err(GxtbError::DimensionMismatch {
            context: "EEQ-BC charge response".to_string(),
            expected: format!("{n} charges, x-vector derivatives, and {n}x{n} kernels"),
            actual: format!(
                "{} dx values, kernel {}x{}, dkernel {}x{}",
                dxvec.len(),
                kernel.nrows(),
                kernel.ncols(),
                dkernel.nrows(),
                dkernel.ncols()
            ),
        });
    }

    let dkernel_q = dkernel.mul_vec(charges)?;
    let mut system = vec![vec![0.0; n + 1]; n + 1];
    let mut rhs = vec![0.0; n + 1];
    for row in 0..n {
        for col in 0..n {
            system[row][col] = kernel[(row, col)];
        }
        system[row][n] = 1.0;
        system[n][row] = 1.0;
        rhs[row] = -(dxvec[row] + dkernel_q[row]);
    }
    rhs[n] = dtotal_charge;

    let solution = solve_dense_system(system, rhs).ok_or_else(|| {
        GxtbError::InvalidInput("EEQ-BC charge-response system is singular".to_string())
    })?;
    let dcharges = solution[..n].to_vec();
    let d_lagrange_multiplier = solution[n];
    let q_dk_q = charges
        .iter()
        .zip(dkernel_q.iter())
        .map(|(q, dkq)| q * dkq)
        .sum::<f64>();
    let q_dx = charges
        .iter()
        .zip(dxvec.iter())
        .map(|(q, dx)| q * dx)
        .sum::<f64>();
    let energy_derivative = q_dx + 0.5 * q_dk_q - lagrange_multiplier * dtotal_charge;
    Ok(ChargeResponseResult {
        dcharges,
        d_lagrange_multiplier,
        energy_derivative,
    })
}

/// AES error-function damping `½ k (1 + erf(s(r−r0)))`. Value path genericized
/// over [`Scalar`] (the generic charge value paths); bit-identical at `T = f64` (see the `legacy`
/// test module). No guards, no kinks.
pub fn aes_damping<T: Scalar>(r: T, r0: f64, k: f64, s: f64) -> T
where
    f64: LhsOps<T>,
{
    let x = s * (r - r0);
    half(k) * (1.0 + x.erf())
}

pub fn aes_damping_deriv_r(r: f64, r0: f64, k: f64, s: f64) -> f64 {
    let x = s * (r - r0);
    k * s / SQRT_PI * (-x * x).exp()
}

/// Second radial derivative of the AES error-function damping
/// `f = ½ k (1 + erf(s(r−r0)))`: with `x = s(r−r0)`, `f' = k s/√π · e^{−x²}` and
/// `f'' = −2 k s² x/√π · e^{−x²}`. A building block of the AES multipole
/// interaction-tensor geometry kernel `K_a/K_ab`.
pub fn aes_damping_deriv2_r(r: f64, r0: f64, k: f64, s: f64) -> f64 {
    let x = s * (r - r0);
    -2.0 * k * s * s * x / SQRT_PI * (-x * x).exp()
}

/// D4 Gaussian coordination-number weight `exp(−a(CN−CN_ref)²)`. Value path
/// genericized over [`Scalar`] (the generic charge value paths); bit-identical at `T = f64` (see the
/// `legacy` test module). No guards, no kinks.
pub fn d4_weight_cn<T: Scalar>(cn: T, cnref: f64, a: f64) -> T
where
    f64: LhsOps<T>,
{
    (-a * (cn - cnref).powi(2)).exp()
}

/// The reference-state denominator `a0 + a1 tanh(x0 + k x_ref)` of
/// [`d4_zeta_tanh`], hoisted out of the generic body (see [`half`] for why:
/// every factor here is a parameter, so the whole expression is `f64 ∘ f64`).
#[inline(always)]
fn d4_zeta_tanh_denominator(xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> f64 {
    a0 + a1 * (x0 + k * xref).tanh()
}

/// D4 tanh charge scaling `ζ = (a0 + a1 tanh(x0+kx))/(a0 + a1 tanh(x0+k x_ref))`.
/// Value path genericized over the [`Scalar`] type of the charge `x` (the generic charge value paths;
/// `x_ref` is a reference-state parameter and stays `f64`); bit-identical at
/// `T = f64` (see the `legacy` test module). No guards, no kinks.
pub fn d4_zeta_tanh<T: Scalar>(x: T, xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> T
where
    f64: LhsOps<T>,
{
    (a0 + a1 * (x0 + k * x).tanh()) / d4_zeta_tanh_denominator(xref, a0, a1, x0, k)
}

pub fn d4_dzeta_tanh_dx(x: f64, xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> f64 {
    let t = (x0 + k * x).tanh();
    let denom = a0 + a1 * (x0 + k * xref).tanh();
    a1 * k * (1.0 - t * t) / denom
}

/// First-order onsite charge switch (the generic charge value paths, generic over
/// [`Scalar`]); bit-identical at `T = f64` (see the `legacy` test module).
pub fn first_order_switch<T: Scalar>(q: T, kdis: f64, kx: f64, ks: f64) -> T
where
    f64: LhsOps<T>,
{
    // First-order onsite charge switch for the g-xTB Coulomb model. Energy and
    // potential use `2.0 + kdis*(erf(kx*(q-ks)) + erf(kx*(q+ks)))` and scale the
    // IPEA/CN shell factor by 0.5 before applying it to the shell charge. Keep
    // the half-amplitude here so energy, potential, and derivative paths share
    // the same scalar.
    first_order_switch_core(q, kdis, kx, ks)
}

/// The switch itself, `1 + ½ k_dis (erf(k_x(q−k_s)) + erf(k_x(q+k_s)))`. Value
/// path genericized over [`Scalar`] (the generic charge value paths); the hand-written
/// [`dswitch_first_order_core_dq`], [`d2switch_first_order_dq`] and
/// [`d3switch_first_order_dq`] stay `f64` and are the gate references. No
/// guards, no kinks.
pub fn first_order_switch_core<T: Scalar>(q: T, kdis: f64, kx: f64, ks: f64) -> T
where
    f64: LhsOps<T>,
{
    // SI Eq. 83b form `1 + k_dis*(erf+erf)`, but rust's TSV k_dis is 2x the SI's,
    // so the 0.5 factor here reproduces the SI/reference amplitude (verified: the
    // full-amplitude variant over-polarizes water O -0.690 vs the reference -0.655).
    1.0 + half(kdis) * ((kx * (q - ks)).erf() + (kx * (q + ks)).erf())
}

pub fn dswitch_first_order_dq(q: f64, kdis: f64, kx: f64, ks: f64) -> f64 {
    dswitch_first_order_core_dq(q, kdis, kx, ks)
}

pub fn dswitch_first_order_core_dq(q: f64, kdis: f64, kx: f64, ks: f64) -> f64 {
    0.5 * kdis * kx * 2.0 / SQRT_PI
        * ((-(kx * (q - ks)).powi(2)).exp() + (-(kx * (q + ks)).powi(2)).exp())
}

/// Second derivative `∂²/∂q²` of the first-order onsite charge switch
/// [`first_order_switch`], for the analytic-Hessian charge channel. With the switch
/// `1 + ½ k_dis (erf(k_x(q−k_s)) + erf(k_x(q+k_s)))`, differentiating the Gaussian
/// first derivative gives
/// `−½ k_dis k_x (2/√π) · 2 k_x² [ (q−k_s) e^{−(k_x(q−k_s))²} + (q+k_s) e^{−(k_x(q+k_s))²} ]`.
/// Purely additive (used only by the analytic Hessian; the energy/potential/gradient
/// paths are unchanged).
pub fn d2switch_first_order_dq(q: f64, kdis: f64, kx: f64, ks: f64) -> f64 {
    let minus = kx * (q - ks);
    let plus = kx * (q + ks);
    0.5 * kdis * kx * 2.0 / SQRT_PI
        * (-2.0 * kx * kx)
        * ((q - ks) * (-minus * minus).exp() + (q + ks) * (-plus * plus).exp())
}

/// Third derivative `∂³/∂q³` of the first-order onsite charge switch
/// [`first_order_switch`], for the TD third-derivative (`g[D,D]`) charge
/// channel. Differentiating [`d2switch_first_order_dq`] once more with
/// `d/dq[(q∓k_s) e^{−(k_x(q∓k_s))²}] = (1 − 2k_x²(q∓k_s)²) e^{−(k_x(q∓k_s))²}`.
/// Purely additive (response-module only); the energy/potential/gradient and
/// Hessian paths are unchanged.
pub fn d3switch_first_order_dq(q: f64, kdis: f64, kx: f64, ks: f64) -> f64 {
    let xm = q - ks;
    let xp = q + ks;
    let minus = kx * xm;
    let plus = kx * xp;
    0.5 * kdis * kx * 2.0 / SQRT_PI
        * (-2.0 * kx * kx)
        * ((1.0 - 2.0 * kx * kx * xm * xm) * (-minus * minus).exp()
            + (1.0 - 2.0 * kx * kx * xp * xp) * (-plus * plus).exp())
}

#[derive(Clone, Debug, PartialEq)]
pub struct FirstOrderOnsiteResult {
    pub energy: f64,
    pub shell_potential: Vec<f64>,
    pub atom_charge_adjoint: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FirstOrderOnsiteGradientResult {
    pub energy: f64,
    pub shell_potential: Vec<f64>,
    pub atom_charge_adjoint: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FirstOrderOffsiteResult {
    pub energy: f64,
    pub shell_potential: Vec<f64>,
    pub gradient_components: Vec<f64>,
}

pub fn first_order_onsite_energy_potential(
    q_shell: &[f64],
    atom_charge: &[f64],
    shell_atom: &[usize],
    mu_shell: &[f64],
    kdis: f64,
    kx: f64,
    ks: f64,
) -> Result<FirstOrderOnsiteResult> {
    if q_shell.len() != shell_atom.len() || q_shell.len() != mu_shell.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "first-order onsite charge arrays".to_string(),
            expected: format!("{} shell values", q_shell.len()),
            actual: format!(
                "{} shell atoms and {} chemical potentials",
                shell_atom.len(),
                mu_shell.len()
            ),
        });
    }

    let mut energy = 0.0;
    let mut shell_potential = vec![0.0; q_shell.len()];
    let mut atom_charge_adjoint = vec![0.0; atom_charge.len()];
    for shell in 0..q_shell.len() {
        let atom = shell_atom[shell];
        if atom >= atom_charge.len() {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} references atom {atom}, but only {} atoms were provided",
                atom_charge.len()
            )));
        }
        let switch = first_order_switch(atom_charge[atom], kdis, kx, ks);
        let dswitch = dswitch_first_order_dq(atom_charge[atom], kdis, kx, ks);
        energy += mu_shell[shell] * switch * q_shell[shell];
        shell_potential[shell] += mu_shell[shell] * switch;
        atom_charge_adjoint[atom] += mu_shell[shell] * q_shell[shell] * dswitch;
    }

    Ok(FirstOrderOnsiteResult {
        energy,
        shell_potential,
        atom_charge_adjoint,
    })
}

pub fn first_order_onsite_energy_potential_gradient_with_mu_derivatives(
    q_shell: &[f64],
    atom_charge: &[f64],
    shell_atom: &[usize],
    mu_shell: &[f64],
    dmu_derivatives: &[Vec<f64>],
    kdis: f64,
    kx: f64,
    ks: f64,
) -> Result<FirstOrderOnsiteGradientResult> {
    let base = first_order_onsite_energy_potential(
        q_shell,
        atom_charge,
        shell_atom,
        mu_shell,
        kdis,
        kx,
        ks,
    )?;
    let nshell = q_shell.len();
    let nat = atom_charge.len();
    let mut gradient = vec![[0.0; 3]; nat];
    for (component, dmu) in dmu_derivatives.iter().enumerate() {
        if dmu.len() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "first-order onsite mu derivative row".to_string(),
                expected: format!("{nshell} shell derivatives"),
                actual: format!("{} shell derivatives", dmu.len()),
            });
        }
        let mut value = 0.0;
        for shell in 0..nshell {
            let atom = shell_atom[shell];
            if atom >= nat {
                return Err(GxtbError::InvalidInput(format!(
                    "shell {shell} references atom {atom}, but only {nat} atoms were provided"
                )));
            }
            value +=
                q_shell[shell] * first_order_switch(atom_charge[atom], kdis, kx, ks) * dmu[shell];
        }
        if component >= 3 * nat {
            return Err(GxtbError::DimensionMismatch {
                context: "first-order onsite mu derivative component count".to_string(),
                expected: format!("{} Cartesian components", 3 * nat),
                actual: format!("at least {} components", component + 1),
            });
        }
        gradient[component / 3][component % 3] += value;
    }
    Ok(FirstOrderOnsiteGradientResult {
        energy: base.energy,
        shell_potential: base.shell_potential,
        atom_charge_adjoint: base.atom_charge_adjoint,
        gradient,
    })
}

pub fn first_order_onsite_potential_gradient_with_mu_derivatives(
    atom_charge: &[f64],
    shell_atom: &[usize],
    mu_shell: &[f64],
    potential_adjoint: &[f64],
    dmu_derivatives: &[Vec<f64>],
    kdis: f64,
    kx: f64,
    ks: f64,
) -> Result<Vec<f64>> {
    let nshell = shell_atom.len();
    if mu_shell.len() != nshell || potential_adjoint.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "first-order onsite potential-gradient arrays".to_string(),
            expected: format!("{nshell} shell values"),
            actual: format!(
                "{} mu values and {} adjoints",
                mu_shell.len(),
                potential_adjoint.len()
            ),
        });
    }
    let mut gradient_components = Vec::with_capacity(dmu_derivatives.len());
    for dmu in dmu_derivatives {
        if dmu.len() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "first-order onsite potential-gradient mu derivative".to_string(),
                expected: format!("{nshell} shell derivatives"),
                actual: format!("{} shell derivatives", dmu.len()),
            });
        }
        let mut component = 0.0;
        for shell in 0..nshell {
            let atom = shell_atom[shell];
            if atom >= atom_charge.len() {
                return Err(GxtbError::InvalidInput(format!(
                    "shell {shell} references atom {atom}, but only {} atoms were provided",
                    atom_charge.len()
                )));
            }
            component += potential_adjoint[shell]
                * first_order_switch(atom_charge[atom], kdis, kx, ks)
                * dmu[shell];
        }
        gradient_components.push(component);
    }
    Ok(gradient_components)
}

pub fn first_order_onsite_cn_energy_potential_gradient(
    q_shell: &[f64],
    atom_charge: &[f64],
    shell_atom: &[usize],
    mu0_shell: &[f64],
    k_mu_cn_atom: &[f64],
    cn_atom: &[f64],
    dcn_dxyz: &[Vec<[f64; 3]>],
    kdis: f64,
    kx: f64,
    ks: f64,
) -> Result<FirstOrderOnsiteGradientResult> {
    if q_shell.len() != shell_atom.len() || q_shell.len() != mu0_shell.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "first-order CN-scaled onsite arrays".to_string(),
            expected: format!("{} shell values", q_shell.len()),
            actual: format!(
                "{} shell atoms and {} base chemical potentials",
                shell_atom.len(),
                mu0_shell.len()
            ),
        });
    }
    if atom_charge.len() != cn_atom.len()
        || atom_charge.len() != k_mu_cn_atom.len()
        || atom_charge.len() != dcn_dxyz.len()
    {
        return Err(GxtbError::DimensionMismatch {
            context: "first-order atom CN arrays".to_string(),
            expected: format!("{} atom values", atom_charge.len()),
            actual: format!(
                "{} CN values, {} CN-scale values, {} CN derivative rows",
                cn_atom.len(),
                k_mu_cn_atom.len(),
                dcn_dxyz.len()
            ),
        });
    }
    let nat = atom_charge.len();
    let mut energy = 0.0;
    let mut shell_potential = vec![0.0; q_shell.len()];
    let mut atom_charge_adjoint = vec![0.0; nat];
    let mut cn_adjoint = vec![0.0; nat];
    for shell in 0..q_shell.len() {
        let atom = shell_atom[shell];
        if atom >= nat {
            return Err(GxtbError::InvalidInput(format!(
                "shell {shell} references atom {atom}, but only {nat} atoms were provided"
            )));
        }
        let switch = first_order_switch(atom_charge[atom], kdis, kx, ks);
        let dswitch = dswitch_first_order_dq(atom_charge[atom], kdis, kx, ks);
        let mu = mu0_shell[shell] * (1.0 + k_mu_cn_atom[atom] * cn_atom[atom]);
        let dmu_dcn = mu0_shell[shell] * k_mu_cn_atom[atom];
        energy += mu * switch * q_shell[shell];
        shell_potential[shell] += mu * switch;
        atom_charge_adjoint[atom] += mu * q_shell[shell] * dswitch;
        cn_adjoint[atom] += dmu_dcn * switch * q_shell[shell];
    }

    let mut gradient = vec![[0.0; 3]; nat];
    for atom in 0..nat {
        if dcn_dxyz[atom].len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "first-order CN derivative rows".to_string(),
                expected: format!("{nat} Cartesian derivative rows"),
                actual: format!("{} Cartesian derivative rows", dcn_dxyz[atom].len()),
            });
        }
        for coord_atom in 0..nat {
            for axis in 0..3 {
                gradient[coord_atom][axis] += cn_adjoint[atom] * dcn_dxyz[atom][coord_atom][axis];
            }
        }
    }

    Ok(FirstOrderOnsiteGradientResult {
        energy,
        shell_potential,
        atom_charge_adjoint,
        gradient,
    })
}

pub fn first_order_offsite_energy_potential_gradient(
    q_shell: &[f64],
    delta_reference_density: &[f64],
    gamma: &Matrix,
    dgamma_derivatives: &[Matrix],
) -> Result<FirstOrderOffsiteResult> {
    first_order_offsite_energy_potential_gradient_impl(
        q_shell,
        None,
        delta_reference_density,
        gamma,
        dgamma_derivatives,
    )
}

pub fn first_order_offsite_energy_potential_gradient_with_atoms(
    q_shell: &[f64],
    shell_atom: &[usize],
    delta_reference_density: &[f64],
    gamma: &Matrix,
    dgamma_derivatives: &[Matrix],
) -> Result<FirstOrderOffsiteResult> {
    first_order_offsite_energy_potential_gradient_impl(
        q_shell,
        Some(shell_atom),
        delta_reference_density,
        gamma,
        dgamma_derivatives,
    )
}

fn first_order_offsite_energy_potential_gradient_impl(
    q_shell: &[f64],
    shell_atom: Option<&[usize]>,
    delta_reference_density: &[f64],
    gamma: &Matrix,
    dgamma_derivatives: &[Matrix],
) -> Result<FirstOrderOffsiteResult> {
    let nshell = q_shell.len();
    if delta_reference_density.len() != nshell || gamma.nrows() != nshell || gamma.ncols() != nshell
    {
        return Err(GxtbError::DimensionMismatch {
            context: "first-order offsite gamma term".to_string(),
            expected: format!("{nshell} shell values and {nshell}x{nshell} gamma"),
            actual: format!(
                "{} reference values and {}x{} gamma",
                delta_reference_density.len(),
                gamma.nrows(),
                gamma.ncols()
            ),
        });
    }
    if let Some(shell_atom) = shell_atom
        && shell_atom.len() != nshell
    {
        return Err(GxtbError::DimensionMismatch {
            context: "first-order offsite shell atoms".to_string(),
            expected: format!("{nshell} shell atom entries"),
            actual: format!("{} shell atom entries", shell_atom.len()),
        });
    }

    let mut energy = 0.0;
    let mut shell_potential = vec![0.0; nshell];
    for i in 0..nshell {
        for j in 0..nshell {
            if shell_atom.is_some_and(|atoms| atoms[i] == atoms[j]) {
                continue;
            }
            energy -= q_shell[i] * delta_reference_density[j] * gamma[(j, i)];
            shell_potential[i] -= delta_reference_density[j] * gamma[(j, i)];
        }
    }

    let mut gradient_components = Vec::with_capacity(dgamma_derivatives.len());
    for derivative in dgamma_derivatives {
        if derivative.nrows() != nshell || derivative.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "first-order offsite gamma derivative".to_string(),
                expected: format!("{nshell}x{nshell} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        let mut component = 0.0;
        for i in 0..nshell {
            for j in 0..nshell {
                if shell_atom.is_some_and(|atoms| atoms[i] == atoms[j]) {
                    continue;
                }
                component -= q_shell[i] * delta_reference_density[j] * derivative[(j, i)];
            }
        }
        gradient_components.push(component);
    }

    Ok(FirstOrderOffsiteResult {
        energy,
        shell_potential,
        gradient_components,
    })
}

pub fn first_order_offsite_potential_gradient_with_atoms(
    potential_adjoint: &[f64],
    shell_atom: &[usize],
    delta_reference_density: &[f64],
    dgamma_derivatives: &[Matrix],
) -> Result<Vec<f64>> {
    let nshell = potential_adjoint.len();
    if shell_atom.len() != nshell || delta_reference_density.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "first-order offsite potential-gradient arrays".to_string(),
            expected: format!("{nshell} shell values"),
            actual: format!(
                "{} shell atoms and {} reference values",
                shell_atom.len(),
                delta_reference_density.len()
            ),
        });
    }
    let mut gradient_components = Vec::with_capacity(dgamma_derivatives.len());
    for derivative in dgamma_derivatives {
        if derivative.nrows() != nshell || derivative.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "first-order offsite potential-gradient gamma derivative".to_string(),
                expected: format!("{nshell}x{nshell} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        let mut component = 0.0;
        for i in 0..nshell {
            for j in 0..nshell {
                if shell_atom[i] == shell_atom[j] {
                    continue;
                }
                component -= potential_adjoint[i] * delta_reference_density[j] * derivative[(j, i)];
            }
        }
        gradient_components.push(component);
    }
    Ok(gradient_components)
}

/// Reference-shell-charge branch of the g-xTB effective-Coulomb potential.
///
/// The effective-Coulomb operator carries a reference-shell-charge term. The
/// charge-type potential first adds `A*q`, then, when the reference term is
/// present, adds `A*q_ref` and subtracts the same-atom block. This yields an
/// inter-atomic reference correction with positive sign; it is separate from the
/// `first_order_offsite_*` helpers above.
pub fn reference_offsite_energy_potential_gradient_with_atoms(
    q_shell: &[f64],
    shell_atom: &[usize],
    reference_shell_charge: &[f64],
    gamma: &Matrix,
    dgamma_derivatives: &[Matrix],
) -> Result<FirstOrderOffsiteResult> {
    reference_offsite_energy_potential_gradient_impl(
        q_shell,
        shell_atom,
        reference_shell_charge,
        gamma,
        dgamma_derivatives,
    )
}

fn reference_offsite_energy_potential_gradient_impl(
    q_shell: &[f64],
    shell_atom: &[usize],
    reference_shell_charge: &[f64],
    gamma: &Matrix,
    dgamma_derivatives: &[Matrix],
) -> Result<FirstOrderOffsiteResult> {
    let nshell = q_shell.len();
    if shell_atom.len() != nshell
        || reference_shell_charge.len() != nshell
        || gamma.nrows() != nshell
        || gamma.ncols() != nshell
    {
        return Err(GxtbError::DimensionMismatch {
            context: "effective Coulomb reference offsite term".to_string(),
            expected: format!("{nshell} shell values and {nshell}x{nshell} gamma"),
            actual: format!(
                "{} shell atoms, {} reference values and {}x{} gamma",
                shell_atom.len(),
                reference_shell_charge.len(),
                gamma.nrows(),
                gamma.ncols()
            ),
        });
    }

    // The reference second-order energy uses the OFFSITE reference coupling only
    // (same-atom pairs excluded). reference analysis check (V166g): applying the full shell gamma
    // to the reference vector matches the reference implementation's es2 *potential* dsymv but breaks
    // the *energy* badly (water +1.9e-2), so the offsite energy form here is the
    // calibrated/correct one.
    let mut energy = 0.0;
    let mut shell_potential = vec![0.0; nshell];
    for i in 0..nshell {
        for j in 0..nshell {
            if shell_atom[i] == shell_atom[j] {
                continue;
            }
            energy += q_shell[i] * reference_shell_charge[j] * gamma[(j, i)];
            shell_potential[i] += reference_shell_charge[j] * gamma[(j, i)];
        }
    }

    let mut gradient_components = Vec::with_capacity(dgamma_derivatives.len());
    for derivative in dgamma_derivatives {
        if derivative.nrows() != nshell || derivative.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "effective Coulomb reference offsite derivative".to_string(),
                expected: format!("{nshell}x{nshell} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        let mut component = 0.0;
        for i in 0..nshell {
            for j in 0..nshell {
                if shell_atom[i] == shell_atom[j] {
                    continue;
                }
                component += q_shell[i] * reference_shell_charge[j] * derivative[(j, i)];
            }
        }
        gradient_components.push(component);
    }

    Ok(FirstOrderOffsiteResult {
        energy,
        shell_potential,
        gradient_components,
    })
}

pub fn reference_offsite_potential_gradient_with_atoms(
    potential_adjoint: &[f64],
    shell_atom: &[usize],
    reference_shell_charge: &[f64],
    dgamma_derivatives: &[Matrix],
) -> Result<Vec<f64>> {
    let nshell = potential_adjoint.len();
    if shell_atom.len() != nshell || reference_shell_charge.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "effective Coulomb reference offsite potential-gradient arrays".to_string(),
            expected: format!("{nshell} shell values"),
            actual: format!(
                "{} shell atoms and {} reference values",
                shell_atom.len(),
                reference_shell_charge.len()
            ),
        });
    }
    let mut gradient_components = Vec::with_capacity(dgamma_derivatives.len());
    for derivative in dgamma_derivatives {
        if derivative.nrows() != nshell || derivative.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "effective Coulomb reference offsite potential derivative".to_string(),
                expected: format!("{nshell}x{nshell} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        let mut component = 0.0;
        for i in 0..nshell {
            for j in 0..nshell {
                if shell_atom[i] == shell_atom[j] {
                    continue;
                }
                component += potential_adjoint[i] * reference_shell_charge[j] * derivative[(j, i)];
            }
        }
        gradient_components.push(component);
    }
    Ok(gradient_components)
}

/// Harmonic mean `2 η_i η_j / (η_i + η_j)` of two shell hardnesses. Value
/// path genericized over [`Scalar`] (the first Jet slice); bit-identical at `T = f64`
/// (see the `legacy` test module). No guards, no kinks.
pub fn harmonic_hubbard_average<T: Scalar>(eta_i: T, eta_j: T) -> T
where
    f64: LhsOps<T>,
{
    2.0 * eta_i * eta_j / (eta_i + eta_j)
}

pub fn harmonic_hubbard_average_deriv_eta_i(eta_i: f64, eta_j: f64) -> f64 {
    let den = eta_i + eta_j;
    2.0 * eta_j * eta_j / (den * den)
}

/// Paper-form charge kernel `γ = (r^g + ā^{−g})^{−1/g}` with `ā` the harmonic
/// hardness average. Value path genericized over [`Scalar`] (the first Jet slice);
/// bit-identical at `T = f64` (see the `legacy` test module). No kinks;
/// `powf` at `r = 0` is a base-point singularity of the derivative tables
/// only for non-integer `g` and a seeded `r` (the on-site `r = 0` calls pass a
/// constant `r`).
pub fn effective_charge_gamma<T: Scalar>(r: T, eta_i: T, eta_j: T, gexp: f64) -> T
where
    f64: LhsOps<T>,
{
    let average = harmonic_hubbard_average(eta_i, eta_j);
    let kernel = r.powf(gexp) + average.powf(-gexp);
    kernel.powf(negative_inverse_exponent(gexp))
}

/// `-1.0 / gexp` exactly as the original wrote it, hoisted out of the generic
/// bodies: inside a body carrying `where f64: LhsOps<T>` rustc resolves every
/// `f64 op f64` against the where-clause candidate `f64: Op<T>` (selected
/// before the right operand's type is known), so parameter-only arithmetic
/// must live in non-generic helpers.
#[inline(always)]
fn negative_inverse_exponent(gexp: f64) -> f64 {
    -1.0 / gexp
}

pub fn effective_charge_gamma_deriv_r(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
    if r <= 0.0 {
        return if (gexp - 1.0).abs() <= 1.0e-14 {
            -effective_charge_gamma(r, eta_i, eta_j, gexp).powi(2)
        } else {
            0.0
        };
    }
    let average = harmonic_hubbard_average(eta_i, eta_j);
    let kernel = r.powf(gexp) + average.powf(-gexp);
    -r.powf(gexp - 1.0) * kernel.powf(-1.0 / gexp - 1.0)
}

pub fn effective_charge_gamma_deriv_eta_i(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
    let average = harmonic_hubbard_average(eta_i, eta_j);
    let kernel = r.powf(gexp) + average.powf(-gexp);
    kernel.powf(-1.0 / gexp - 1.0)
        * average.powf(-gexp - 1.0)
        * harmonic_hubbard_average_deriv_eta_i(eta_i, eta_j)
}

// g-xTB effective-Coulomb operator constants: the damping uses
// omega = 0.294621155, and the matrix builder evaluates exp(-omega * r) before
// the screened-Coulomb kernel with a harmonic average.
// Keep this separate from the paper helper above; the production g-xTB path
// follows this effective-Coulomb operator.
pub const GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA: f64 = 0.294_621_155;
pub const GXTB_EFFECTIVE_COULOMB_HARDNESS_EPS: f64 = 1.0e-12;
pub const GXTB_EFFECTIVE_COULOMB_RADIUS_EPS: f64 = 1.0e-6;

/// Shell-resolved effective-Coulomb hardness.
///
/// `eta = U_shell * (1 + k_cn * (sqrt(CN + 1e-12) - 1e-6))` with
/// `U_shell = pa_hubbard_parameter(Z) * ps_tb2_shell_hubbard(Z, l)`,
/// `k_cn = pa_tb2_hubbard_cn(Z)`, and `CN` the general g-xTB erf coordination
/// number (`kcn = 2.068`, `rc = pa_cn_rcov` sums) of the shell's atom. The
/// diagonal of the second-order gamma matrix equals this eta; the same-atom
/// off-diagonal entries are the harmonic mean of the two shell etas.
///
/// Value path genericized over the [`Scalar`] type of `CN` (the first Jet slice); the
/// hardness and its CN scale are parameters and stay `f64`. Bit-identical at
/// `T = f64` (see the `legacy` test module). No guards, no kinks (`CN + ε > 0`).
pub fn gxtb_effective_coulomb_eta<T: Scalar>(shell_hardness: f64, hubbard_cn_scale: f64, cn: T) -> T
where
    f64: LhsOps<T>,
{
    shell_hardness
        * (1.0
            + hubbard_cn_scale
                * ((cn + GXTB_EFFECTIVE_COULOMB_HARDNESS_EPS).sqrt()
                    - GXTB_EFFECTIVE_COULOMB_RADIUS_EPS))
}

/// Derivative of [`gxtb_effective_coulomb_eta`] with respect to the
/// coordination number.
pub fn gxtb_effective_coulomb_eta_deriv_cn(
    shell_hardness: f64,
    hubbard_cn_scale: f64,
    cn: f64,
) -> f64 {
    shell_hardness * hubbard_cn_scale * 0.5 / (cn + GXTB_EFFECTIVE_COULOMB_HARDNESS_EPS).sqrt()
}

/// Second derivative `d²η/dCN²` of the shell-resolved effective-Coulomb hardness
/// (`η = U(1 + k_cn(√(CN+ε) − δ))`): `−¼ U k_cn (CN+ε)^{-3/2}`.
pub fn gxtb_effective_coulomb_eta_deriv2_cn(
    shell_hardness: f64,
    hubbard_cn_scale: f64,
    cn: f64,
) -> f64 {
    let arg = cn + GXTB_EFFECTIVE_COULOMB_HARDNESS_EPS;
    -0.25 * shell_hardness * hubbard_cn_scale / (arg * arg.sqrt())
}

/// g-xTB effective-Coulomb kernel `γ = (r^g + (ā e^{ωr})^{−g})^{−1/g}` with
/// `ā` the harmonic hardness average and `ω` the damping constant. Value
/// path genericized over [`Scalar`] (the first Jet slice); bit-identical at `T = f64`
/// (see the `legacy` test module). No guards, no kinks (see
/// [`effective_charge_gamma`] for the `powf` note).
pub fn gxtb_effective_coulomb_gamma<T: Scalar>(r: T, eta_i: T, eta_j: T, gexp: f64) -> T
where
    f64: LhsOps<T>,
{
    let average = harmonic_hubbard_average(eta_i, eta_j);
    let damping = (-GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * r).exp();
    let screened_average = average / damping;
    let kernel = r.powf(gexp) + screened_average.powf(-gexp);
    kernel.powf(negative_inverse_exponent(gexp))
}

/// the first Jet slice/the generic charge value paths bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of every value function genericized in this file, moved here
/// VERBATIM, plus the 1000-point `to_bits` comparisons against the generic
/// bodies instantiated at `T = f64`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use super::super::special::{erf, erfc};
    use super::{
        GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA, GXTB_EFFECTIVE_COULOMB_HARDNESS_EPS,
        GXTB_EFFECTIVE_COULOMB_RADIUS_EPS,
    };

    // ---------------------------------------------------------------- the generic charge value paths

    pub(super) fn e_fourth(q: f64, gamma4: f64) -> f64 {
        gamma4 * q.powi(4) / 24.0
    }

    pub(super) fn v_fourth(q: f64, gamma4: f64) -> f64 {
        gamma4 * q.powi(3) / 6.0
    }

    pub(super) fn h_fourth(q: f64, gamma4: f64) -> f64 {
        0.5 * gamma4 * q * q
    }

    pub(super) fn eeqbc_cpair(r: f64, r0: f64, scale: f64, cap_a: f64, cap_b: f64) -> f64 {
        let x = scale * (r - r0) / r0;
        0.5 * (cap_a * cap_b).sqrt() * erfc(x)
    }

    pub(super) fn aes_damping(r: f64, r0: f64, k: f64, s: f64) -> f64 {
        let x = s * (r - r0);
        0.5 * k * (1.0 + erf(x))
    }

    pub(super) fn d4_weight_cn(cn: f64, cnref: f64, a: f64) -> f64 {
        (-a * (cn - cnref).powi(2)).exp()
    }

    pub(super) fn d4_zeta_tanh(x: f64, xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> f64 {
        (a0 + a1 * (x0 + k * x).tanh()) / (a0 + a1 * (x0 + k * xref).tanh())
    }

    pub(super) fn first_order_switch_core(q: f64, kdis: f64, kx: f64, ks: f64) -> f64 {
        1.0 + 0.5 * kdis * (erf(kx * (q - ks)) + erf(kx * (q + ks)))
    }

    // ---------------------------------------------------------------- the first Jet slice

    pub(super) fn harmonic_hubbard_average(eta_i: f64, eta_j: f64) -> f64 {
        2.0 * eta_i * eta_j / (eta_i + eta_j)
    }

    pub(super) fn effective_charge_gamma(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
        let average = harmonic_hubbard_average(eta_i, eta_j);
        let kernel = r.powf(gexp) + average.powf(-gexp);
        kernel.powf(-1.0 / gexp)
    }

    pub(super) fn gxtb_effective_coulomb_eta(
        shell_hardness: f64,
        hubbard_cn_scale: f64,
        cn: f64,
    ) -> f64 {
        shell_hardness
            * (1.0
                + hubbard_cn_scale
                    * ((cn + GXTB_EFFECTIVE_COULOMB_HARDNESS_EPS).sqrt()
                        - GXTB_EFFECTIVE_COULOMB_RADIUS_EPS))
    }

    pub(super) fn gxtb_effective_coulomb_gamma(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
        let average = harmonic_hubbard_average(eta_i, eta_j);
        let damping = (-GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * r).exp();
        let screened_average = average / damping;
        let kernel = r.powf(gexp) + screened_average.powf(-gexp);
        kernel.powf(-1.0 / gexp)
    }

    const GRID: usize = 1000;

    /// `i/999` on the fixed grid, and two decorrelated companions.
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
            "{what}: bit drift at grid point {i}: generic {new:e} vs legacy {old:e}"
        );
    }

    /// the generic charge value paths grid: 1000 points spanning the physical domain of every
    /// argument of the six value kernels genericized in the generic charge value paths — charges
    /// `q ∈ [−2, 2]`, distances `r ∈ [0.2, 14]` bohr, coordination numbers
    /// `CN ∈ [0, 12]` — against the verbatim pre-the generic charge value paths bodies above.
    #[test]
    fn charge_value_kernels_are_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let q = -2.0 + 4.0 * u;
            let r = 0.2 + 13.8 * v;
            let cn = 12.0 * w;
            let gamma4 = 0.02 + 0.9 * v;
            assert_bits(
                "e_fourth",
                i,
                super::e_fourth(q, gamma4),
                e_fourth(q, gamma4),
            );
            assert_bits(
                "v_fourth",
                i,
                super::v_fourth(q, gamma4),
                v_fourth(q, gamma4),
            );
            assert_bits(
                "h_fourth",
                i,
                super::h_fourth(q, gamma4),
                h_fourth(q, gamma4),
            );

            let (r0, scale, cap_a, cap_b) =
                (2.0 + 3.0 * w, 0.5 + 2.5 * u, 0.3 + 2.0 * v, 0.3 + 2.0 * w);
            assert_bits(
                "eeqbc_cpair",
                i,
                super::eeqbc_cpair(r, r0, scale, cap_a, cap_b),
                eeqbc_cpair(r, r0, scale, cap_a, cap_b),
            );

            let (k, s) = (0.4 + 1.6 * v, 0.3 + 2.0 * w);
            assert_bits(
                "aes_damping",
                i,
                super::aes_damping(r, r0, k, s),
                aes_damping(r, r0, k, s),
            );

            let (cnref, width) = (0.5 + 6.0 * v, 1.0 + 20.0 * w);
            assert_bits(
                "d4_weight_cn",
                i,
                super::d4_weight_cn(cn, cnref, width),
                d4_weight_cn(cn, cnref, width),
            );

            let (xref, a0, a1, x0, kz) = (-1.0 + 2.0 * w, 3.0, 2.0, 0.5 + u, 0.5 + 2.0 * v);
            assert_bits(
                "d4_zeta_tanh",
                i,
                super::d4_zeta_tanh(q, xref, a0, a1, x0, kz),
                d4_zeta_tanh(q, xref, a0, a1, x0, kz),
            );

            let (kdis, kx, ks) = (0.1 + 2.0 * v, 0.2 + 3.0 * w, 0.05 + 1.5 * u);
            assert_bits(
                "first_order_switch_core",
                i,
                super::first_order_switch_core(q, kdis, kx, ks),
                first_order_switch_core(q, kdis, kx, ks),
            );
            assert_bits(
                "first_order_switch",
                i,
                super::first_order_switch(q, kdis, kx, ks),
                first_order_switch_core(q, kdis, kx, ks),
            );
        }
    }

    #[test]
    fn harmonic_hubbard_average_is_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, _) = unit(i);
            let eta_i = 0.05 + 1.2 * u;
            let eta_j = 0.05 + 1.2 * v;
            assert_bits(
                "harmonic_hubbard_average",
                i,
                super::harmonic_hubbard_average(eta_i, eta_j),
                harmonic_hubbard_average(eta_i, eta_j),
            );
        }
    }

    #[test]
    fn gxtb_effective_coulomb_eta_is_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let hardness = 0.1 + 0.9 * v;
            let scale = -0.3 + 1.6 * w;
            let cn = 12.0 * u;
            assert_bits(
                "gxtb_effective_coulomb_eta",
                i,
                super::gxtb_effective_coulomb_eta(hardness, scale, cn),
                gxtb_effective_coulomb_eta(hardness, scale, cn),
            );
        }
    }

    #[test]
    fn coulomb_gammas_are_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            // r = 0 (the on-site diagonal) is on the grid at i = 0.
            let r = 16.0 * u;
            let eta_i = 0.05 + 1.2 * v;
            let eta_j = 0.05 + 1.2 * w;
            let gexp = match i % 3 {
                0 => 1.0,
                1 => 2.0,
                _ => 1.5,
            };
            assert_bits(
                "gxtb_effective_coulomb_gamma",
                i,
                super::gxtb_effective_coulomb_gamma(r, eta_i, eta_j, gexp),
                gxtb_effective_coulomb_gamma(r, eta_i, eta_j, gexp),
            );
            assert_bits(
                "effective_charge_gamma",
                i,
                super::effective_charge_gamma(r, eta_i, eta_j, gexp),
                effective_charge_gamma(r, eta_i, eta_j, gexp),
            );
        }
    }
}

pub fn gxtb_effective_coulomb_gamma_deriv_r(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
    if r <= 0.0 {
        return 0.0;
    }
    let average = harmonic_hubbard_average(eta_i, eta_j);
    let damping = (-GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * r).exp();
    let screened_average = average / damping;
    let kernel = r.powf(gexp) + screened_average.powf(-gexp);
    let damping_term = GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * screened_average.powf(-gexp);
    -kernel.powf(-1.0 / gexp - 1.0) * (r.powf(gexp - 1.0) - damping_term)
}

/// Second radial derivative `∂²γ/∂r²` of the g-xTB effective Coulomb kernel — the
/// geometry-kernel `K_ab` (`γ''`) piece of the 2nd-order charge energy Hessian.
/// With `γ = K^{-1/p}`, `K = r^p + s^{-p}`, `s = a·e^{ωr}` (`a` = harmonic Hubbard
/// average, constant in `r`), `K' = pB`, `K'' = pB'`,
/// `B = r^{p-1} − ω s^{-p}`, `B' = (p−1)r^{p-2} + p ω² s^{-p}`, giving
/// `γ'' = (1+p) K^{-1/p-2} B² − K^{-1/p-1} B'`.
pub fn gxtb_effective_coulomb_gamma_deriv2_r(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
    if r <= 0.0 {
        return 0.0;
    }
    let p = gexp;
    let average = harmonic_hubbard_average(eta_i, eta_j);
    let damping = (-GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * r).exp();
    let screened_average = average / damping;
    let s_mp = screened_average.powf(-p);
    let kernel = r.powf(p) + s_mp;
    let b = r.powf(p - 1.0) - GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * s_mp;
    let b_prime = (p - 1.0) * r.powf(p - 2.0)
        + p * GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * s_mp;
    (1.0 + p) * kernel.powf(-1.0 / p - 2.0) * b * b - kernel.powf(-1.0 / p - 1.0) * b_prime
}

/// The full second-derivative set of the g-xTB effective Coulomb kernel `γ` in
/// the three variables `(r, η_i, η_j)` — the geometry kernel `K_ab` of the
/// 2nd-order charge energy (`η_i,η_j` enter only through the harmonic average
/// `a`, so the `η` second derivatives compose `γ`'s `(r,a)` curvature with
/// `∂²a/∂η²`). Combine with `dη/dCN`, `d²η/dCN²`
/// ([`gxtb_effective_coulomb_eta_deriv_cn`], [`gxtb_effective_coulomb_eta_deriv2_cn`])
/// and the coordination-number Hessian to build the SCC-Coulomb Hessian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GxtbCoulombGammaSecondDerivatives {
    pub d2_dr2: f64,
    pub d2_dr_deta_i: f64,
    pub d2_dr_deta_j: f64,
    pub d2_deta_i2: f64,
    pub d2_deta_i_deta_j: f64,
    pub d2_deta_j2: f64,
}

pub fn gxtb_effective_coulomb_gamma_second_derivatives(
    r: f64,
    eta_i: f64,
    eta_j: f64,
    gexp: f64,
) -> GxtbCoulombGammaSecondDerivatives {
    if r <= 0.0 {
        return GxtbCoulombGammaSecondDerivatives {
            d2_dr2: 0.0,
            d2_dr_deta_i: 0.0,
            d2_dr_deta_j: 0.0,
            d2_deta_i2: 0.0,
            d2_deta_i_deta_j: 0.0,
            d2_deta_j2: 0.0,
        };
    }
    let p = gexp;
    let a = harmonic_hubbard_average(eta_i, eta_j);
    let damping = (-GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * r).exp();
    let screened_average = a / damping;
    let big_s = screened_average.powf(-p); // S = a^{-p} e^{-p ω r}
    let kernel = r.powf(p) + big_s;

    // Kernel K derivatives in (r, a).
    let omega = GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA;
    let k_a = -p * big_s / a;
    let k_aa = p * (1.0 + p) * big_s / (a * a);
    let k_r = p * (r.powf(p - 1.0) - omega * big_s);
    let k_rr = p * ((p - 1.0) * r.powf(p - 2.0) + p * omega * omega * big_s);
    let k_ra = p * p * omega * big_s / a;

    // γ = K^{-1/p}; its (r, a) second derivatives.
    let inv = -1.0 / p;
    let km1 = kernel.powf(inv - 1.0);
    let km2 = kernel.powf(inv - 2.0);
    let g_a = inv * km1 * k_a;
    let g_rr = inv * ((inv - 1.0) * km2 * k_r * k_r + km1 * k_rr);
    let g_aa = inv * ((inv - 1.0) * km2 * k_a * k_a + km1 * k_aa);
    let g_ra = inv * ((inv - 1.0) * km2 * k_r * k_a + km1 * k_ra);

    // a = 2 η_i η_j/(η_i+η_j); its (η_i, η_j) derivatives.
    let sden = eta_i + eta_j;
    let s2 = sden * sden;
    let s3 = s2 * sden;
    let a_i = 2.0 * eta_j * eta_j / s2;
    let a_j = 2.0 * eta_i * eta_i / s2;
    let a_ii = -4.0 * eta_j * eta_j / s3;
    let a_jj = -4.0 * eta_i * eta_i / s3;
    let a_ij = 4.0 * eta_i * eta_j / s3;

    GxtbCoulombGammaSecondDerivatives {
        d2_dr2: g_rr,
        d2_dr_deta_i: g_ra * a_i,
        d2_dr_deta_j: g_ra * a_j,
        d2_deta_i2: g_aa * a_i * a_i + g_a * a_ii,
        d2_deta_i_deta_j: g_aa * a_i * a_j + g_a * a_ij,
        d2_deta_j2: g_aa * a_j * a_j + g_a * a_jj,
    }
}

pub fn gxtb_effective_coulomb_gamma_deriv_eta_i(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
    let average = harmonic_hubbard_average(eta_i, eta_j);
    let damping = (-GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA * r).exp();
    let screened_average = average / damping;
    let kernel = r.powf(gexp) + screened_average.powf(-gexp);
    kernel.powf(-1.0 / gexp - 1.0)
        * damping.powf(gexp)
        * average.powf(-gexp - 1.0)
        * harmonic_hubbard_average_deriv_eta_i(eta_i, eta_j)
}

pub fn gamma2_paper(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
    effective_charge_gamma(r, eta_i, eta_j, gexp)
}

pub fn gamma2_paper_deriv_r(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
    effective_charge_gamma_deriv_r(r, eta_i, eta_j, gexp)
}

pub fn gamma2_paper_deriv_eta_i(r: f64, eta_i: f64, eta_j: f64, gexp: f64) -> f64 {
    effective_charge_gamma_deriv_eta_i(r, eta_i, eta_j, gexp)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SecondOrderChargeResult {
    pub energy: f64,
    pub shell_potential: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SecondOrderChargeGradientResult {
    pub energy: f64,
    pub shell_potential: Vec<f64>,
    pub gradient_components: Vec<f64>,
}

pub fn second_order_charge_energy_potential(
    q_shell: &[f64],
    gamma: &Matrix,
) -> Result<SecondOrderChargeResult> {
    if gamma.nrows() != q_shell.len() || gamma.ncols() != q_shell.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "second-order charge kernel".to_string(),
            expected: format!("{}x{} gamma matrix", q_shell.len(), q_shell.len()),
            actual: format!("{}x{} gamma matrix", gamma.nrows(), gamma.ncols()),
        });
    }
    let shell_potential = gamma.mul_vec(q_shell)?;
    let energy = 0.5
        * q_shell
            .iter()
            .zip(shell_potential.iter())
            .map(|(q, v)| q * v)
            .sum::<f64>();
    Ok(SecondOrderChargeResult {
        energy,
        shell_potential,
    })
}

pub fn second_order_charge_energy_potential_gradient(
    q_shell: &[f64],
    gamma: &Matrix,
    dgamma_derivatives: &[Matrix],
) -> Result<SecondOrderChargeGradientResult> {
    let base = second_order_charge_energy_potential(q_shell, gamma)?;
    let nshell = q_shell.len();
    let mut gradient_components = Vec::with_capacity(dgamma_derivatives.len());
    for derivative in dgamma_derivatives {
        if derivative.nrows() != nshell || derivative.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "second-order gamma derivative".to_string(),
                expected: format!("{nshell}x{nshell} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        let dq = derivative.mul_vec(q_shell)?;
        let component = 0.5
            * q_shell
                .iter()
                .zip(dq.iter())
                .map(|(q, dq)| q * dq)
                .sum::<f64>();
        gradient_components.push(component);
    }
    Ok(SecondOrderChargeGradientResult {
        energy: base.energy,
        shell_potential: base.shell_potential,
        gradient_components,
    })
}

pub fn second_order_charge_potential_gradient(
    q_shell: &[f64],
    potential_adjoint: &[f64],
    dgamma_derivatives: &[Matrix],
) -> Result<Vec<f64>> {
    let nshell = q_shell.len();
    if potential_adjoint.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "second-order potential-gradient adjoint".to_string(),
            expected: format!("{nshell} potential adjoints"),
            actual: format!("{} potential adjoints", potential_adjoint.len()),
        });
    }
    let mut gradient_components = Vec::with_capacity(dgamma_derivatives.len());
    for derivative in dgamma_derivatives {
        if derivative.nrows() != nshell || derivative.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "second-order potential-gradient derivative".to_string(),
                expected: format!("{nshell}x{nshell} derivative"),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        let dv = derivative.mul_vec(q_shell)?;
        gradient_components.push(
            potential_adjoint
                .iter()
                .zip(dv.iter())
                .map(|(adjoint, value)| adjoint * value)
                .sum(),
        );
    }
    Ok(gradient_components)
}

#[derive(Clone, Debug, PartialEq)]
pub struct FourthOrderChargeResult {
    pub energy: f64,
    pub atom_potential: Vec<f64>,
    pub atom_hessian_diag: Vec<f64>,
}

pub fn fourth_order_charge_energy_potential(
    q_atom: &[f64],
    gamma4_atom: &[f64],
) -> Result<FourthOrderChargeResult> {
    if q_atom.len() != gamma4_atom.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "fourth-order atom arrays".to_string(),
            expected: format!("{} gamma4 values", q_atom.len()),
            actual: format!("{} gamma4 values", gamma4_atom.len()),
        });
    }
    let mut energy = 0.0;
    let mut atom_potential = vec![0.0; q_atom.len()];
    let mut atom_hessian_diag = vec![0.0; q_atom.len()];
    for atom in 0..q_atom.len() {
        energy += e_fourth(q_atom[atom], gamma4_atom[atom]);
        atom_potential[atom] = v_fourth(q_atom[atom], gamma4_atom[atom]);
        atom_hessian_diag[atom] = h_fourth(q_atom[atom], gamma4_atom[atom]);
    }
    Ok(FourthOrderChargeResult {
        energy,
        atom_potential,
        atom_hessian_diag,
    })
}

pub fn fourth_order_charge_response_gradient(
    q_atom: &[f64],
    gamma4_atom: &[f64],
    dq_dxyz: &[Vec<[f64; 3]>],
) -> Result<Vec<[f64; 3]>> {
    let result = fourth_order_charge_energy_potential(q_atom, gamma4_atom)?;
    contract_fourth_order_atom_response(
        &result.atom_potential,
        dq_dxyz,
        q_atom.len(),
        "fourth-order charge response derivatives",
        "fourth-order charge response derivative row",
    )
}

pub fn fourth_order_charge_potential_gradient(
    q_atom: &[f64],
    gamma4_atom: &[f64],
    potential_adjoint: &[f64],
    dq_dxyz: &[Vec<[f64; 3]>],
) -> Result<Vec<[f64; 3]>> {
    let result = fourth_order_charge_energy_potential(q_atom, gamma4_atom)?;
    if potential_adjoint.len() != q_atom.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "fourth-order potential-gradient adjoint".to_string(),
            expected: format!("{} atom-potential adjoints", q_atom.len()),
            actual: format!("{} atom-potential adjoints", potential_adjoint.len()),
        });
    }
    let contracted: Vec<_> = potential_adjoint
        .iter()
        .zip(result.atom_hessian_diag.iter())
        .map(|(adjoint, hessian)| adjoint * hessian)
        .collect();
    contract_fourth_order_atom_response(
        &contracted,
        dq_dxyz,
        q_atom.len(),
        "fourth-order potential response derivatives",
        "fourth-order potential response derivative row",
    )
}

fn contract_fourth_order_atom_response(
    atom_weights: &[f64],
    dq_dxyz: &[Vec<[f64; 3]>],
    nat: usize,
    context: &str,
    row_context: &str,
) -> Result<Vec<[f64; 3]>> {
    if atom_weights.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{nat} atom weights"),
            actual: format!("{} atom weights", atom_weights.len()),
        });
    }
    if dq_dxyz.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!("{nat} atom-charge derivative rows"),
            actual: format!("{} atom-charge derivative rows", dq_dxyz.len()),
        });
    }
    let mut gradient = vec![[0.0; 3]; nat];
    for atom in 0..nat {
        if dq_dxyz[atom].len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: row_context.to_string(),
                expected: format!("{nat} Cartesian derivative rows"),
                actual: format!("{} Cartesian derivative rows", dq_dxyz[atom].len()),
            });
        }
        for coord_atom in 0..nat {
            for axis in 0..3 {
                gradient[coord_atom][axis] += atom_weights[atom] * dq_dxyz[atom][coord_atom][axis];
            }
        }
    }
    Ok(gradient)
}

fn validate_charge_inputs(
    charges: &[f64],
    xvec: &[f64],
    kernel: &Matrix,
    context: &str,
) -> Result<()> {
    if charges.len() != xvec.len()
        || kernel.nrows() != charges.len()
        || kernel.ncols() != charges.len()
    {
        return Err(GxtbError::DimensionMismatch {
            context: context.to_string(),
            expected: format!(
                "{} charges, x-vector values, and square kernel",
                charges.len()
            ),
            actual: format!(
                "{} x-vector values and {}x{} kernel",
                xvec.len(),
                kernel.nrows(),
                kernel.ncols()
            ),
        });
    }
    Ok(())
}

fn validate_d4_en_charge_derivatives(nat: usize, derivatives: &[Vec<[f64; 3]>]) -> Result<()> {
    if derivatives.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 EN charge CN derivative rows".to_string(),
            expected: format!("{nat} CN derivative rows"),
            actual: format!("{} rows", derivatives.len()),
        });
    }
    for (row, values) in derivatives.iter().enumerate() {
        if values.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "D4 EN charge CN derivative columns".to_string(),
                expected: format!("{nat} Cartesian derivative rows"),
                actual: format!("row {row} has {} entries", values.len()),
            });
        }
    }
    Ok(())
}

fn d4_en_index(atomic_number: u8) -> Result<usize> {
    if (1..=D4_EN_MAX_ELEMENT).contains(&atomic_number) {
        Ok(usize::from(atomic_number - 1))
    } else {
        Err(GxtbError::MissingParameter(format!(
            "D4 EN charge parameters for Z={atomic_number}"
        )))
    }
}

fn d4_en_gaussian_coulomb(
    position_i: [f64; 3],
    position_j: [f64; 3],
    alpha_i: f64,
    alpha_j: f64,
) -> Result<f64> {
    let rij = [
        position_i[0] - position_j[0],
        position_i[1] - position_j[1],
        position_i[2] - position_j[2],
    ];
    let r2 = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
    let r = r2.sqrt();
    if r <= 1.0e-14 {
        return Err(GxtbError::InvalidInput(
            "D4 EN charge atoms are overlapping".to_string(),
        ));
    }
    let width = (alpha_i * alpha_i + alpha_j * alpha_j).sqrt();
    Ok(erf(r / width) / r)
}

fn d4_en_gaussian_coulomb_derivative_axis(
    position_i: [f64; 3],
    position_j: [f64; 3],
    alpha_i: f64,
    alpha_j: f64,
    moved_atom: usize,
    atom_i: usize,
    atom_j: usize,
    axis: usize,
) -> Result<f64> {
    if moved_atom != atom_i && moved_atom != atom_j {
        return Ok(0.0);
    }
    let rij = [
        position_i[0] - position_j[0],
        position_i[1] - position_j[1],
        position_i[2] - position_j[2],
    ];
    let r2 = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
    let r = r2.sqrt();
    if r <= 1.0e-14 {
        return Err(GxtbError::InvalidInput(
            "D4 EN charge atoms are overlapping".to_string(),
        ));
    }
    let width = (alpha_i * alpha_i + alpha_j * alpha_j).sqrt();
    let scaled = r / width;
    let df_dr = ((2.0 / SQRT_PI) * (-scaled * scaled).exp() * r / width - erf(scaled)) / r2;
    let sign = if moved_atom == atom_i { 1.0 } else { -1.0 };
    Ok(sign * df_dr * rij[axis] / r)
}

fn solve_dense_system(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Option<Vec<f64>> {
    let n = rhs.len();
    for col in 0..n {
        let mut pivot = col;
        let mut pivot_abs = matrix[col][col].abs();
        for (row, values) in matrix.iter().enumerate().skip(col + 1) {
            let value = values[col].abs();
            if value > pivot_abs {
                pivot = row;
                pivot_abs = value;
            }
        }
        if pivot_abs < 1.0e-14 {
            return None;
        }
        if pivot != col {
            matrix.swap(pivot, col);
            rhs.swap(pivot, col);
        }
        let diagonal = matrix[col][col];
        for value in matrix[col].iter_mut().skip(col) {
            *value /= diagonal;
        }
        rhs[col] /= diagonal;
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = matrix[row][col];
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                matrix[row][k] -= factor * matrix[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    Some(rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_matches_reference_open_shell_water_fixture() {
        // reference fixture (V147 (open-shell water, get_potential_.a spin object). Shell order
        // [O_s, O_p, H1_s, H2_s]. W is block-local (same-atom only, no off-atom spin coupling):
        //   W_O = [[-0.112537477040175, -0.019794163740664],[-0.019794163740664, -0.046245262429283]]
        //   W_H = [[+0.016284223889940]]
        let w = vec![
            -0.112537477040175,
            -0.019794163740664,
            0.0,
            0.0,
            -0.019794163740664,
            -0.046245262429283,
            0.0,
            0.0,
            0.0,
            0.0,
            0.016284223889940,
            0.0,
            0.0,
            0.0,
            0.0,
            0.016284223889940,
        ];
        // Reference shell magnetization m = n_alpha - n_beta (solved from -W m = dVSH_magnet; ~2e0 total).
        let m = [-0.0185, 1.3048, 0.35685, 0.35685];

        // E_spin = 1/2 m^T W m ; reference atomwise sum = -0.036833165286 Eh.
        let e = e_spin(&m, &w, 4);
        assert!((e - (-0.036833165286)).abs() < 1.0e-4, "E_spin = {e}");

        // v_m = W m. The reference implementation SCC container stores the magnet-channel increment as -W m:
        //   dVSH_magnet = [+0.023743736302, +0.059975273469, -0.005811001864, -0.005811001864]
        let vm = spin_potential(&m, &w, 4);
        let reference_dvsh_magnet = [
            0.023743736302,
            0.059975273469,
            -0.005811001864,
            -0.005811001864,
        ];
        for i in 0..4 {
            assert!(
                (-vm[i] - reference_dvsh_magnet[i]).abs() < 1.0e-4,
                "-(W m)[{i}] = {} vs the reference dVSH_magnet {}",
                -vm[i],
                reference_dvsh_magnet[i]
            );
        }
        // Channel convention: rust alpha/beta shell Fock = +W m / -W m (m = alpha - beta);
        // the reference implementation's raw magnet-channel column stores -W m, so direct column compare must
        // account for the total/magnet storage convention.
    }

    #[test]
    fn qvszp_charge_formula_matches_basis_response_formula() {
        let q = -0.17;
        let cn = 2.4;
        let k0 = 0.8;
        let k1 = -0.3;
        let k2 = 0.12;
        let k3 = 0.05;
        assert!(
            (qvszp_qeff(q, cn, k0, k1, k2, k3)
                - crate::formula::qvszp_qeff_value(q, cn, k0, k1, k2, k3))
            .abs()
                < 1.0e-14
        );
        assert!(
            (dqeff_dq(q, cn, k0, k1, k3) - crate::formula::qvszp_dqeff_dq(q, cn, k0, k1, k3)).abs()
                < 1.0e-14
        );
        assert!(
            (dqeff_dcn(q, cn, k2, k3) - crate::formula::qvszp_dqeff_dcn(q, cn, k2, k3)).abs()
                < 1.0e-14
        );
    }

    #[test]
    fn gxtb_effective_coulomb_kernel_matches_reference_kernel() {
        // Pins the effective second-order Coulomb operator against the
        // converged reference water gamma matrix (4 shells: O s, O p, H1 s,
        // H2 s):
        //   * eta = U_shell * (1 + k_cn*(sqrt(CN + 1e-12) - 1e-6)) with the
        //     general erf CN (kcn = 2.068, rc = pa_cn_rcov sums),
        //   * same-atom off-diagonal = harmonic mean of the shell etas,
        //   * different-atom gamma(r) = (r^g + (avg/exp(-omega r))^-g)^(-1/g)
        //     with omega = 0.294621155 and g = 1.
        assert_eq!(GXTB_EFFECTIVE_COULOMB_DAMPING_OMEGA, 0.294_621_155);
        assert_eq!(GXTB_EFFECTIVE_COULOMB_HARDNESS_EPS, 1.0e-12);
        assert_eq!(GXTB_EFFECTIVE_COULOMB_RADIUS_EPS, 1.0e-6);

        // Water geometry (bohr): O at origin, H at (+-1.4335500175893, 0,
        // 0.95295864902809).
        let r_oh = (1.4335500175893_f64.powi(2) + 0.95295864902809_f64.powi(2)).sqrt();
        let r_hh = 2.0 * 1.4335500175893_f64;

        // General g-xTB erf CN with kcn = 2.068, rc = pa_cn_rcov(O) + pa_cn_rcov(H).
        let rc = 0.8398755159 + 0.48233654155;
        let pair = 0.5 * (1.0 + erf(-2.068 * (r_oh - rc) / rc));
        let cn_o = 2.0 * pair;
        let cn_h = pair;

        // U_shell = pa_hubbard_parameter * ps_tb2_shell_hubbard.
        let u_os = 0.58691863 * 1.1369464012;
        let u_op = 0.58691863 * 0.7918709113;
        let u_h = 0.47259288 * 0.9464169217;
        let eta_os = gxtb_effective_coulomb_eta(u_os, 0.0736673324, cn_o);
        let eta_op = gxtb_effective_coulomb_eta(u_op, 0.0736673324, cn_o);
        let eta_h = gxtb_effective_coulomb_eta(u_h, 1.0227655971, cn_h);

        // Reference converged gamma matrix values for water.
        let tol = 5.0e-8;
        assert!((eta_os - 0.697488644973).abs() < tol, "eta_os {eta_os}");
        assert!((eta_op - 0.485793321772).abs() < tol, "eta_op {eta_op}");
        assert!((eta_h - 0.645949309086).abs() < tol, "eta_h {eta_h}");

        let gexp = 1.0;
        let onsite_sp = harmonic_hubbard_average(eta_os, eta_op);
        assert!(
            (onsite_sp - 0.572704283953).abs() < tol,
            "O s-p {onsite_sp}"
        );

        let gamma_os_h = gxtb_effective_coulomb_gamma(r_oh, eta_os, eta_h, gexp);
        assert!(
            (gamma_os_h - 0.381792053813).abs() < tol,
            "O s-H {gamma_os_h}"
        );
        let gamma_op_h = gxtb_effective_coulomb_gamma(r_oh, eta_op, eta_h, gexp);
        assert!(
            (gamma_op_h - 0.356208140641).abs() < tol,
            "O p-H {gamma_op_h}"
        );
        let gamma_hh = gxtb_effective_coulomb_gamma(r_hh, eta_h, eta_h, gexp);
        assert!((gamma_hh - 0.283102007924).abs() < tol, "H-H {gamma_hh}");

        // gamma(0) collapses to the harmonic average (diagonal = eta).
        let diag = gxtb_effective_coulomb_gamma(0.0, eta_os, eta_os, gexp);
        assert!((diag - eta_os).abs() < 1.0e-12);
    }

    #[test]
    fn increment_energy_has_zero_gradient_and_reports_values() {
        let numbers = [1, 8, 1];
        let increments = [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.2];
        let result = e_increment_gradient(&numbers, &increments);
        let h = 1.0e-6;
        let e_plus = e_increment_gradient(&numbers, &increments).energy;
        let e_minus = e_increment_gradient(&numbers, &increments).energy;
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "increment_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy, result.gradient[0][0], finite_difference
        );
        assert!((result.energy + 0.4).abs() < 1.0e-12);
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-12);
    }

    #[test]
    fn spin_response_gradient_matches_finite_difference_and_reports_values() {
        let magnetization = [0.2, -0.1];
        let coupling = [1.4, 0.2, 0.2, 0.8];
        let mut derivatives = vec![vec![[0.0; 3]; 2]; 2];
        derivatives[0][0][0] = 0.3;
        derivatives[1][0][0] = -0.2;
        let result =
            spin_energy_potential_gradient(&magnetization, &coupling, 2, Some(&derivatives))
                .unwrap();
        let h = 1.0e-6;
        let plus = [
            magnetization[0] + h * derivatives[0][0][0],
            magnetization[1] + h * derivatives[1][0][0],
        ];
        let minus = [
            magnetization[0] - h * derivatives[0][0][0],
            magnetization[1] - h * derivatives[1][0][0],
        ];
        let e_plus = e_spin(&plus, &coupling, 2);
        let e_minus = e_spin(&minus, &coupling, 2);
        let finite_difference = (e_plus - e_minus) / (2.0 * h);
        println!(
            "spin_test energy={:.12} grad_atom0_x={:.12} fd_atom0_x={:.12}",
            result.energy, result.gradient[0][0], finite_difference
        );
        assert!((finite_difference - result.gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn spin_explicit_gradient_is_zero_without_magnetization_derivatives() {
        let magnetization = [0.2, -0.1];
        let coupling = [1.4, 0.2, 0.2, 0.8];
        let result = spin_energy_potential_gradient(&magnetization, &coupling, 2, None).unwrap();
        assert_eq!(result.gradient, vec![[0.0; 3]; 2]);
        assert_eq!(
            result.alpha_shell_potential[0],
            -result.beta_shell_potential[0]
        );
    }

    #[test]
    fn fourth_order_derivatives_match_finite_difference() {
        let q = 0.31;
        let gamma = 1.7;
        let h = 1.0e-6;
        let fd = (e_fourth(q + h, gamma) - e_fourth(q - h, gamma)) / (2.0 * h);
        assert!((fd - v_fourth(q, gamma)).abs() < 1.0e-10);
    }

    #[test]
    fn eeqbc_derivative_matches_finite_difference() {
        let r = 2.4;
        let h = 1.0e-6;
        let fd = (eeqbc_cpair(r + h, 1.8, 3.0, 0.8, 1.2) - eeqbc_cpair(r - h, 1.8, 3.0, 0.8, 1.2))
            / (2.0 * h);
        assert!((fd - eeqbc_dcpair_dr(r, 1.8, 3.0, 0.8, 1.2)).abs() < 1.0e-6);
    }

    #[test]
    fn eeqbc_constrained_solve_satisfies_stationarity() {
        let kernel = Matrix::from_vec(2, 2, vec![2.0, 0.2, 0.2, 1.5]).unwrap();
        let xvec = [0.3, -0.1];
        let result = solve_eeqbc_charges(&xvec, &kernel, 0.0).unwrap();
        assert!(result.charges.iter().sum::<f64>().abs() < 1.0e-12);
        let potential = eeqbc_charge_potential(&result.charges, &xvec, &kernel).unwrap();
        assert!((potential[0] + result.lagrange_multiplier).abs() < 1.0e-12);
        assert!((potential[1] + result.lagrange_multiplier).abs() < 1.0e-12);
    }

    #[test]
    fn eeqbc_charge_response_matches_finite_difference() {
        let kernel = Matrix::from_vec(2, 2, vec![2.0, 0.2, 0.2, 1.5]).unwrap();
        let dkernel = Matrix::from_vec(2, 2, vec![0.1, -0.03, -0.03, 0.2]).unwrap();
        let xvec = [0.3, -0.1];
        let dxvec = [0.05, -0.02];
        let base = solve_eeqbc_charges(&xvec, &kernel, 0.0).unwrap();
        let response = eeqbc_charge_response(
            &base.charges,
            base.lagrange_multiplier,
            &kernel,
            &dxvec,
            &dkernel,
            0.0,
        )
        .unwrap();
        let h = 1.0e-6;
        let x_plus = [xvec[0] + h * dxvec[0], xvec[1] + h * dxvec[1]];
        let x_minus = [xvec[0] - h * dxvec[0], xvec[1] - h * dxvec[1]];
        let k_plus = Matrix::from_vec(
            2,
            2,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k + h * dk)
                .collect(),
        )
        .unwrap();
        let k_minus = Matrix::from_vec(
            2,
            2,
            kernel
                .data()
                .iter()
                .zip(dkernel.data().iter())
                .map(|(k, dk)| k - h * dk)
                .collect(),
        )
        .unwrap();
        let plus = solve_eeqbc_charges(&x_plus, &k_plus, 0.0).unwrap();
        let minus = solve_eeqbc_charges(&x_minus, &k_minus, 0.0).unwrap();
        for i in 0..2 {
            let fd = (plus.charges[i] - minus.charges[i]) / (2.0 * h);
            assert!((fd - response.dcharges[i]).abs() < 1.0e-7);
        }
        let e_fd = (plus.energy - minus.energy) / (2.0 * h);
        assert!((e_fd - response.energy_derivative).abs() < 1.0e-7);
    }

    #[test]
    fn first_order_onsite_shell_potential_matches_finite_difference() {
        let q_shell = [0.2, -0.1];
        let atom_charge = [0.1];
        let shell_atom = [0, 0];
        let mu = [0.4, 0.7];
        let result = first_order_onsite_energy_potential(
            &q_shell,
            &atom_charge,
            &shell_atom,
            &mu,
            0.2,
            1.3,
            0.05,
        )
        .unwrap();
        let h = 1.0e-6;
        let mut plus = q_shell;
        let mut minus = q_shell;
        plus[0] += h;
        minus[0] -= h;
        let e_plus = first_order_onsite_energy_potential(
            &plus,
            &atom_charge,
            &shell_atom,
            &mu,
            0.2,
            1.3,
            0.05,
        )
        .unwrap()
        .energy;
        let e_minus = first_order_onsite_energy_potential(
            &minus,
            &atom_charge,
            &shell_atom,
            &mu,
            0.2,
            1.3,
            0.05,
        )
        .unwrap()
        .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.shell_potential[0]).abs() < 1.0e-10);
    }

    #[test]
    fn first_order_onsite_cn_gradient_matches_finite_difference() {
        let q_shell = [0.2, -0.1];
        let atom_charge = [0.1];
        let shell_atom = [0, 0];
        let mu0 = [0.4, 0.7];
        let k_mu = [0.3];
        let cn = [1.2];
        let mut dcn = vec![vec![[0.0; 3]; 1]; 1];
        dcn[0][0][0] = 0.25;
        let result = first_order_onsite_cn_energy_potential_gradient(
            &q_shell,
            &atom_charge,
            &shell_atom,
            &mu0,
            &k_mu,
            &cn,
            &dcn,
            0.2,
            1.3,
            0.05,
        )
        .unwrap();
        let h = 1.0e-6;
        let plus_cn = [cn[0] + h * dcn[0][0][0]];
        let minus_cn = [cn[0] - h * dcn[0][0][0]];
        let e_plus = first_order_onsite_cn_energy_potential_gradient(
            &q_shell,
            &atom_charge,
            &shell_atom,
            &mu0,
            &k_mu,
            &plus_cn,
            &dcn,
            0.2,
            1.3,
            0.05,
        )
        .unwrap()
        .energy;
        let e_minus = first_order_onsite_cn_energy_potential_gradient(
            &q_shell,
            &atom_charge,
            &shell_atom,
            &mu0,
            &k_mu,
            &minus_cn,
            &dcn,
            0.2,
            1.3,
            0.05,
        )
        .unwrap()
        .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn first_order_offsite_gradient_matches_finite_difference() {
        let q = [0.2, -0.1];
        let delta = [0.4, 0.3];
        let gamma = Matrix::from_vec(2, 2, vec![0.0, 0.5, 0.5, 0.0]).unwrap();
        let dgamma = Matrix::from_vec(2, 2, vec![0.0, 0.2, 0.2, 0.0]).unwrap();
        let result = first_order_offsite_energy_potential_gradient(
            &q,
            &delta,
            &gamma,
            std::slice::from_ref(&dgamma),
        )
        .unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            gamma
                .data()
                .iter()
                .zip(dgamma.data().iter())
                .map(|(g, dg)| g + h * dg)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            gamma
                .data()
                .iter()
                .zip(dgamma.data().iter())
                .map(|(g, dg)| g - h * dg)
                .collect(),
        )
        .unwrap();
        let e_plus = first_order_offsite_energy_potential_gradient(&q, &delta, &plus, &[])
            .unwrap()
            .energy;
        let e_minus = first_order_offsite_energy_potential_gradient(&q, &delta, &minus, &[])
            .unwrap()
            .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.gradient_components[0]).abs() < 1.0e-10);
    }

    #[test]
    fn second_order_potential_matches_finite_difference() {
        let q = [0.2, -0.1];
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 0.8]).unwrap();
        let result = second_order_charge_energy_potential(&q, &gamma).unwrap();
        let h = 1.0e-6;
        let mut plus = q;
        let mut minus = q;
        plus[1] += h;
        minus[1] -= h;
        let e_plus = second_order_charge_energy_potential(&plus, &gamma)
            .unwrap()
            .energy;
        let e_minus = second_order_charge_energy_potential(&minus, &gamma)
            .unwrap()
            .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.shell_potential[1]).abs() < 1.0e-10);
    }

    #[test]
    fn second_order_gradient_matches_finite_difference() {
        let q = [0.2, -0.1];
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 0.8]).unwrap();
        let dgamma = Matrix::from_vec(2, 2, vec![0.2, -0.1, -0.1, 0.05]).unwrap();
        let result = second_order_charge_energy_potential_gradient(
            &q,
            &gamma,
            std::slice::from_ref(&dgamma),
        )
        .unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            gamma
                .data()
                .iter()
                .zip(dgamma.data().iter())
                .map(|(g, dg)| g + h * dg)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            gamma
                .data()
                .iter()
                .zip(dgamma.data().iter())
                .map(|(g, dg)| g - h * dg)
                .collect(),
        )
        .unwrap();
        let e_plus = second_order_charge_energy_potential(&q, &plus)
            .unwrap()
            .energy;
        let e_minus = second_order_charge_energy_potential(&q, &minus)
            .unwrap()
            .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.gradient_components[0]).abs() < 1.0e-10);
    }

    #[test]
    fn effective_charge_gamma_matches_gexp_one_kernel() {
        let r = 2.4;
        let eta_i = 0.52;
        let eta_j = 0.84;
        let average = harmonic_hubbard_average(eta_i, eta_j);
        let expected = 1.0 / (r + 1.0 / average);
        assert!((effective_charge_gamma(r, eta_i, eta_j, 1.0) - expected).abs() < 1.0e-14);
        assert!((effective_charge_gamma(0.0, eta_i, eta_i, 1.0) - eta_i).abs() < 1.0e-14);
    }

    #[test]
    fn effective_charge_gamma_derivatives_match_finite_difference() {
        let r = 1.7;
        let eta_i = 0.63;
        let eta_j = 0.91;
        let h = 1.0e-6;
        let fd_r = (effective_charge_gamma(r + h, eta_i, eta_j, 1.0)
            - effective_charge_gamma(r - h, eta_i, eta_j, 1.0))
            / (2.0 * h);
        let fd_eta = (effective_charge_gamma(r, eta_i + h, eta_j, 1.0)
            - effective_charge_gamma(r, eta_i - h, eta_j, 1.0))
            / (2.0 * h);
        assert!((fd_r - effective_charge_gamma_deriv_r(r, eta_i, eta_j, 1.0)).abs() < 1.0e-10);
        assert!(
            (fd_eta - effective_charge_gamma_deriv_eta_i(r, eta_i, eta_j, 1.0)).abs() < 1.0e-10
        );
    }

    #[test]
    fn gxtb_effective_coulomb_gamma_second_radial_derivative_matches_finite_difference() {
        // γ'' vs a central difference of the analytic γ' at several distances and
        // exponents (the SCC 2nd-order geometry kernel K_ab).
        let h = 1.0e-6;
        for &(r, eta_i, eta_j, gexp) in &[
            (1.7f64, 0.63f64, 0.91f64, 1.0f64),
            (2.4, 0.5, 0.5, 1.0),
            (3.1, 0.72, 0.4, 2.0),
            (0.9, 0.8, 0.6, 1.5),
        ] {
            let fd = (gxtb_effective_coulomb_gamma_deriv_r(r + h, eta_i, eta_j, gexp)
                - gxtb_effective_coulomb_gamma_deriv_r(r - h, eta_i, eta_j, gexp))
                / (2.0 * h);
            let analytic = gxtb_effective_coulomb_gamma_deriv2_r(r, eta_i, eta_j, gexp);
            assert!(
                (fd - analytic).abs() < 1.0e-6,
                "γ''({r},{eta_i},{eta_j},{gexp}) = {analytic} vs fd {fd}"
            );
        }
    }

    #[test]
    fn gxtb_effective_coulomb_gamma_full_second_derivatives_match_finite_difference() {
        // The full γ Hessian in (r, η_i, η_j) vs a 4-corner FD of γ (SCC 2nd-order
        // geometry kernel including the η/CN channel).
        let h = 1.0e-5;
        for &(r, eta_i, eta_j, gexp) in &[
            (1.7f64, 0.63f64, 0.91f64, 1.0f64),
            (2.4, 0.5, 0.7, 1.0),
            (3.1, 0.72, 0.4, 2.0),
        ] {
            let d2 = gxtb_effective_coulomb_gamma_second_derivatives(r, eta_i, eta_j, gexp);
            let g = |r: f64, ei: f64, ej: f64| gxtb_effective_coulomb_gamma(r, ei, ej, gexp);
            let corner = |v0: [f64; 3], a: usize, b: usize, sa: f64, sb: f64| {
                let mut v = v0;
                v[a] += sa * h;
                v[b] += sb * h;
                g(v[0], v[1], v[2])
            };
            let v0 = [r, eta_i, eta_j];
            let fd = |a: usize, b: usize| {
                (corner(v0, a, b, 1.0, 1.0)
                    - corner(v0, a, b, 1.0, -1.0)
                    - corner(v0, a, b, -1.0, 1.0)
                    + corner(v0, a, b, -1.0, -1.0))
                    / (4.0 * h * h)
            };
            for (name, analytic, num) in [
                ("rr", d2.d2_dr2, fd(0, 0)),
                ("r_ei", d2.d2_dr_deta_i, fd(0, 1)),
                ("r_ej", d2.d2_dr_deta_j, fd(0, 2)),
                ("ei_ei", d2.d2_deta_i2, fd(1, 1)),
                ("ei_ej", d2.d2_deta_i_deta_j, fd(1, 2)),
                ("ej_ej", d2.d2_deta_j2, fd(2, 2)),
            ] {
                assert!(
                    (analytic - num).abs() < 1.0e-5,
                    "γ_{name}({r},{eta_i},{eta_j},{gexp}) = {analytic} vs fd {num}"
                );
            }
        }
    }

    #[test]
    fn fourth_order_charge_kernels_match_derivatives() {
        // v_fourth = ∂e_fourth/∂q (adjoint) and h_fourth = ∂²e_fourth/∂q² (the SCC
        // 4th-order onsite Hessian kernel).
        let (q, g4, h) = (0.18f64, 1.1f64, 1.0e-6f64);
        let fd_v = (e_fourth(q + h, g4) - e_fourth(q - h, g4)) / (2.0 * h);
        assert!((fd_v - v_fourth(q, g4)).abs() < 1.0e-9);
        let fd_h = (v_fourth(q + h, g4) - v_fourth(q - h, g4)) / (2.0 * h);
        assert!((fd_h - h_fourth(q, g4)).abs() < 1.0e-9);
    }

    #[test]
    fn aes_damping_second_radial_derivative_matches_finite_difference() {
        let h = 1.0e-6;
        for &(r, r0, k, s) in &[(3.0f64, 2.5f64, 1.0f64, 0.8f64), (1.8, 2.2, 0.9, 1.3)] {
            let fd = (aes_damping_deriv_r(r + h, r0, k, s) - aes_damping_deriv_r(r - h, r0, k, s))
                / (2.0 * h);
            let analytic = aes_damping_deriv2_r(r, r0, k, s);
            assert!(
                (fd - analytic).abs() < 1.0e-6,
                "aes f''({r}) = {analytic} vs fd {fd}"
            );
        }
    }

    #[test]
    fn gxtb_effective_coulomb_eta_second_cn_derivative_matches_finite_difference() {
        let h = 1.0e-6;
        for &(u, kcn, cn) in &[(0.5f64, 0.3f64, 1.7f64), (0.8, 0.15, 3.2), (0.4, 0.5, 0.6)] {
            let fd = (gxtb_effective_coulomb_eta_deriv_cn(u, kcn, cn + h)
                - gxtb_effective_coulomb_eta_deriv_cn(u, kcn, cn - h))
                / (2.0 * h);
            let analytic = gxtb_effective_coulomb_eta_deriv2_cn(u, kcn, cn);
            assert!(
                (fd - analytic).abs() < 1.0e-6,
                "η''({u},{kcn},{cn}) = {analytic} vs fd {fd}"
            );
        }
    }

    #[test]
    fn second_order_potential_gradient_matches_finite_difference() {
        let q = [0.2, -0.1];
        let adjoint = [0.3, -0.4];
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.3, 0.3, 0.8]).unwrap();
        let dgamma = Matrix::from_vec(2, 2, vec![0.2, -0.1, -0.1, 0.05]).unwrap();
        let gradient =
            second_order_charge_potential_gradient(&q, &adjoint, std::slice::from_ref(&dgamma))
                .unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            gamma
                .data()
                .iter()
                .zip(dgamma.data().iter())
                .map(|(g, dg)| g + h * dg)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            gamma
                .data()
                .iter()
                .zip(dgamma.data().iter())
                .map(|(g, dg)| g - h * dg)
                .collect(),
        )
        .unwrap();
        let v_plus = second_order_charge_energy_potential(&q, &plus)
            .unwrap()
            .shell_potential;
        let v_minus = second_order_charge_energy_potential(&q, &minus)
            .unwrap()
            .shell_potential;
        let l_plus = adjoint
            .iter()
            .zip(v_plus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        let l_minus = adjoint
            .iter()
            .zip(v_minus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        assert!(((l_plus - l_minus) / (2.0 * h) - gradient[0]).abs() < 1.0e-10);
    }

    #[test]
    fn fourth_order_potential_gradient_matches_finite_difference() {
        let q = [0.2, -0.1];
        let gamma4 = [1.5, 0.8];
        let adjoint = [0.7, -0.2];
        let mut dq = vec![vec![[0.0; 3]; 2]; 2];
        dq[0][0][0] = 0.3;
        dq[1][0][0] = -0.2;
        let gradient = fourth_order_charge_potential_gradient(&q, &gamma4, &adjoint, &dq).unwrap();
        let h = 1.0e-6;
        let q_plus = [q[0] + h * 0.3, q[1] - h * 0.2];
        let q_minus = [q[0] - h * 0.3, q[1] + h * 0.2];
        let v_plus = fourth_order_charge_energy_potential(&q_plus, &gamma4)
            .unwrap()
            .atom_potential;
        let v_minus = fourth_order_charge_energy_potential(&q_minus, &gamma4)
            .unwrap()
            .atom_potential;
        let l_plus = adjoint
            .iter()
            .zip(v_plus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        let l_minus = adjoint
            .iter()
            .zip(v_minus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        assert!(((l_plus - l_minus) / (2.0 * h) - gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn fourth_order_response_gradient_matches_finite_difference() {
        let q = [0.2, -0.1];
        let gamma4 = [1.5, 0.8];
        let mut dq = vec![vec![[0.0; 3]; 2]; 2];
        dq[0][0][0] = 0.3;
        dq[1][0][0] = -0.2;
        let gradient = fourth_order_charge_response_gradient(&q, &gamma4, &dq).unwrap();
        let h = 1.0e-6;
        let q_plus = [q[0] + h * 0.3, q[1] - h * 0.2];
        let q_minus = [q[0] - h * 0.3, q[1] + h * 0.2];
        let e_plus = fourth_order_charge_energy_potential(&q_plus, &gamma4)
            .unwrap()
            .energy;
        let e_minus = fourth_order_charge_energy_potential(&q_minus, &gamma4)
            .unwrap()
            .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn first_order_onsite_mu_derivative_gradient_matches_finite_difference() {
        let q_shell = [0.3, -0.2];
        let q_atom = [0.1, -0.4];
        let shell_atom = [0usize, 1usize];
        let mu = [0.7, -0.5];
        let dmu = vec![vec![0.11, -0.07]];
        let kdis = 0.4;
        let kx = 1.2;
        let ks = 0.3;
        let result = first_order_onsite_energy_potential_gradient_with_mu_derivatives(
            &q_shell,
            &q_atom,
            &shell_atom,
            &mu,
            &dmu,
            kdis,
            kx,
            ks,
        )
        .unwrap();
        let h = 1.0e-6;
        let mu_plus = [mu[0] + h * dmu[0][0], mu[1] + h * dmu[0][1]];
        let mu_minus = [mu[0] - h * dmu[0][0], mu[1] - h * dmu[0][1]];
        let e_plus = first_order_onsite_energy_potential(
            &q_shell,
            &q_atom,
            &shell_atom,
            &mu_plus,
            kdis,
            kx,
            ks,
        )
        .unwrap()
        .energy;
        let e_minus = first_order_onsite_energy_potential(
            &q_shell,
            &q_atom,
            &shell_atom,
            &mu_minus,
            kdis,
            kx,
            ks,
        )
        .unwrap()
        .energy;
        assert!(((e_plus - e_minus) / (2.0 * h) - result.gradient[0][0]).abs() < 1.0e-10);
    }

    #[test]
    fn first_order_onsite_potential_gradient_matches_finite_difference() {
        let q_atom = [0.1, -0.4];
        let shell_atom = [0usize, 1usize];
        let mu = [0.7, -0.5];
        let dmu = vec![vec![0.11, -0.07]];
        let adjoint = [0.2, -0.3];
        let kdis = 0.4;
        let kx = 1.2;
        let ks = 0.3;
        let grad = first_order_onsite_potential_gradient_with_mu_derivatives(
            &q_atom,
            &shell_atom,
            &mu,
            &adjoint,
            &dmu,
            kdis,
            kx,
            ks,
        )
        .unwrap();
        let h = 1.0e-6;
        let mu_plus = [mu[0] + h * dmu[0][0], mu[1] + h * dmu[0][1]];
        let mu_minus = [mu[0] - h * dmu[0][0], mu[1] - h * dmu[0][1]];
        let q_shell = [0.0, 0.0];
        let v_plus = first_order_onsite_energy_potential(
            &q_shell,
            &q_atom,
            &shell_atom,
            &mu_plus,
            kdis,
            kx,
            ks,
        )
        .unwrap()
        .shell_potential;
        let v_minus = first_order_onsite_energy_potential(
            &q_shell,
            &q_atom,
            &shell_atom,
            &mu_minus,
            kdis,
            kx,
            ks,
        )
        .unwrap()
        .shell_potential;
        let l_plus = adjoint
            .iter()
            .zip(v_plus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        let l_minus = adjoint
            .iter()
            .zip(v_minus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        assert!(((l_plus - l_minus) / (2.0 * h) - grad[0]).abs() < 1.0e-10);
    }

    #[test]
    fn first_order_offsite_potential_gradient_matches_finite_difference() {
        let shell_atom = [0usize, 1usize];
        let delta = [0.4, -0.1];
        let adjoint = [0.2, -0.3];
        let gamma = Matrix::from_vec(2, 2, vec![1.0, 0.25, 0.35, 0.8]).unwrap();
        let dgamma = Matrix::from_vec(2, 2, vec![0.0, 0.04, -0.06, 0.0]).unwrap();
        let grad = first_order_offsite_potential_gradient_with_atoms(
            &adjoint,
            &shell_atom,
            &delta,
            std::slice::from_ref(&dgamma),
        )
        .unwrap();
        let h = 1.0e-6;
        let plus = Matrix::from_vec(
            2,
            2,
            gamma
                .data()
                .iter()
                .zip(dgamma.data())
                .map(|(g, dg)| g + h * dg)
                .collect(),
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            gamma
                .data()
                .iter()
                .zip(dgamma.data())
                .map(|(g, dg)| g - h * dg)
                .collect(),
        )
        .unwrap();
        let q_shell = [0.0, 0.0];
        let v_plus = first_order_offsite_energy_potential_gradient_with_atoms(
            &q_shell,
            &shell_atom,
            &delta,
            &plus,
            &[],
        )
        .unwrap()
        .shell_potential;
        let v_minus = first_order_offsite_energy_potential_gradient_with_atoms(
            &q_shell,
            &shell_atom,
            &delta,
            &minus,
            &[],
        )
        .unwrap()
        .shell_potential;
        let l_plus = adjoint
            .iter()
            .zip(v_plus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        let l_minus = adjoint
            .iter()
            .zip(v_minus.iter())
            .map(|(a, v)| a * v)
            .sum::<f64>();
        assert!(((l_plus - l_minus) / (2.0 * h) - grad[0]).abs() < 1.0e-10);
    }
}
