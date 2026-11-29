// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Dynamic q-vSZP basis: nuclear second derivatives of the contraction
//! coefficients.
//!
//! The distinctive g-xTB feature is that the AO contraction coefficients change
//! with the driver charge `q` (the EEQ-BC 2025 basis charge, an explicit
//! geometry function) and the coordination number `CN`. This module composes the
//! per-primitive `d²coeff/dR_a dR_b` from
//!
//! - the coefficient second derivatives with respect to the drivers
//!   ([`QvszpCoefficientResponse`] first order, [`QvszpCoefficientSecondResponse`]
//!   second order — [`crate::formula::qvszp`]), and
//! - the geometry derivatives of the drivers themselves: `dq/dR`, `dCN/dR`
//!   (first order) and `d²q/dR²`, `d²CN/dR²` (second order — the EEQ-BC charge
//!   Hessian and the per-atom coordination-number Hessian).
//!
//! Chain rule (`q ≡ q_input_I`, `cn ≡ CN_I` for the shell's atom `I`):
//! ```text
//! d²coeff_i/dR_a dR_b = c_qq·q_a q_b + c_{q,cn}·(q_a cn_b + cn_a q_b)
//!                     + c_{cn,cn}·cn_a cn_b + c_q·q_ab + c_cn·cn_ab
//! ```
//! The driver derivatives are dense in the coordinate pair (the EEQ charge is a
//! global linear solve), so [`shell_coefficient_second_derivatives_full`] (a
//! full `[prim][a][b]` tensor) is for validation/small systems; production
//! consumers stream one coordinate pair at a time with
//! [`shell_coefficient_second_derivative_component`].

use crate::formula::qvszp::{QvszpCoefficientResponse, QvszpCoefficientSecondResponse};

/// One coordinate-pair `(a, b)` of the per-primitive coefficient second
/// derivative `d²coeff/dR_a dR_b`, written into `out` (length = primitives).
/// `q_a`/`cn_a` are the driver first derivatives `dq_input_I/dR_a` /
/// `dCN_I/dR_a`; `q_ab`/`cn_ab` the driver second derivatives at `(a, b)`.
#[allow(clippy::too_many_arguments)]
pub fn shell_coefficient_second_derivative_component(
    first: &QvszpCoefficientResponse,
    second: &QvszpCoefficientSecondResponse,
    q_a: f64,
    cn_a: f64,
    q_b: f64,
    cn_b: f64,
    q_ab: f64,
    cn_ab: f64,
    out: &mut [f64],
) {
    for (i, value) in out.iter_mut().enumerate() {
        *value = second.d2coeff_dq2[i] * q_a * q_b
            + second.d2coeff_dqdcn[i] * (q_a * cn_b + cn_a * q_b)
            + second.d2coeff_dcn2[i] * cn_a * cn_b
            + first.dcoeff_dq[i] * q_ab
            + first.dcoeff_dcn[i] * cn_ab;
    }
}

/// Full `[prim][a][b]` tensor of `d²coeff/dR_a dR_b` for one shell. `dq_dr` /
/// `dcn_dr` are the length-`3N` driver first derivatives for the shell's atom;
/// `d2q_dr2` / `d2cn_dr2` are the `3N x 3N` driver second derivatives. For
/// validation / small systems (dense); production streams the component form.
pub fn shell_coefficient_second_derivatives_full(
    first: &QvszpCoefficientResponse,
    second: &QvszpCoefficientSecondResponse,
    dq_dr: &[f64],
    dcn_dr: &[f64],
    d2q_dr2: &[Vec<f64>],
    d2cn_dr2: &[Vec<f64>],
) -> Vec<Vec<Vec<f64>>> {
    let ndof = dq_dr.len();
    let nprim = first.coeff.len();
    let mut tensor = vec![vec![vec![0.0; ndof]; ndof]; nprim];
    let mut scratch = vec![0.0; nprim];
    for a in 0..ndof {
        for b in 0..ndof {
            shell_coefficient_second_derivative_component(
                first,
                second,
                dq_dr[a],
                dcn_dr[a],
                dq_dr[b],
                dcn_dr[b],
                d2q_dr2[a][b],
                d2cn_dr2[a][b],
                &mut scratch,
            );
            for (i, prim) in tensor.iter_mut().enumerate() {
                prim[a][b] = scratch[i];
            }
        }
    }
    tensor
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::qvszp::{qvszp_dynamic_coefficients, qvszp_dynamic_coefficients_second};
    use crate::hessian::analytic::coordination_number_atom_hessian;
    use crate::integrals::{
        eeqbc2025_basis_charge_derivatives, eeqbc2025_basis_charge_second_derivatives,
        eeqbc2025_basis_charges,
    };
    use crate::matrix::Matrix;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(z: u8, pos: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position: pos,
        }
    }

    fn test_molecule() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.1, 1.45, 1.05]),
                atom(1, [-0.2, -1.4, 1.1]),
                atom(6, [0.15, 0.05, -2.55]),
            ],
            0,
        )
        .unwrap()
    }

    #[test]
    fn eeqbc_charge_second_derivatives_conserve_and_cross_check() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = test_molecule();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let step = 2.0e-3;
        let hess = eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step)
            .expect("eeqbc 2nd derivs");

        // (1) Total-charge conservation: sum_i d2q_i/dR_a dR_b = 0 for all a,b.
        for a in 0..ndof {
            for b in 0..ndof {
                let sum: f64 = (0..nat).map(|i| hess[i][a][b]).sum();
                assert!(sum.abs() < 1.0e-7, "conservation a={a} b={b}: {sum}");
                // symmetry (built in, but assert to be explicit)
                for i in 0..nat {
                    assert!((hess[i][a][b] - hess[i][b][a]).abs() < 1.0e-12);
                }
            }
        }

        // (2) Cross-check a few entries against an independent FD of the
        // first-derivative routine at a different step.
        let outer = 1.5e-3;
        let inner = 1.0e-3;
        for &(a, b) in &[(0usize, 0usize), (0, 4), (2, 7), (5, 11)] {
            let (ba, bx) = (b / 3, b % 3);
            let mut plus = molecule.atoms().to_vec();
            plus[ba].position[bx] += outer;
            let mut minus = molecule.atoms().to_vec();
            minus[ba].position[bx] -= outer;
            let dqa_plus = eeqbc2025_basis_charge_derivatives(
                &parameters,
                &Molecule::new(plus, 0).unwrap(),
                inner,
            )
            .unwrap();
            let dqa_minus = eeqbc2025_basis_charge_derivatives(
                &parameters,
                &Molecule::new(minus, 0).unwrap(),
                inner,
            )
            .unwrap();
            let (aa, ax) = (a / 3, a % 3);
            for i in 0..nat {
                let fd = (dqa_plus[i][aa][ax] - dqa_minus[i][aa][ax]) / (2.0 * outer);
                assert!(
                    (hess[i][a][b] - fd).abs() < 2.0e-4,
                    "eeqbc d2q[{i}][{a}][{b}] {} vs fd {fd}",
                    hess[i][a][b]
                );
            }
        }
    }

    #[test]
    fn shell_coefficient_second_derivatives_match_finite_difference() {
        // End-to-end: the analytic d²coeff/dR² composition (Phases 1+2+3) vs a
        // second finite difference of coeff(q_input(R), CN(R)) with the REAL
        // EEQ-BC and coordination-number drivers. Representative fixed shell
        // parameters (c0, c1, metric, k) exercise the dynamic-coefficient chain.
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule = test_molecule();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let target = 0usize; // oxygen

        let c0 = [1.0, 0.35, 0.12];
        let c1 = [0.18, -0.07, 0.05];
        let metric =
            Matrix::from_vec(3, 3, vec![1.0, 0.2, 0.1, 0.2, 1.0, 0.3, 0.1, 0.3, 1.0]).unwrap();
        let (k0, k1, k2, k3) = (0.9, 0.15, 0.12, 0.06);

        let drivers = |mol: &Molecule| -> (f64, f64) {
            let q = eeqbc2025_basis_charges(&parameters, mol).unwrap()[target];
            let cn = crate::coordination::gxtb_erf_coordination_numbers(&parameters, mol)
                .unwrap()
                .values[target];
            (q, cn)
        };
        let coeff_at = |mol: &Molecule| -> Vec<f64> {
            let (q, cn) = drivers(mol);
            qvszp_dynamic_coefficients(&c0, &c1, &metric, q, cn, k0, k1, k2, k3)
                .unwrap()
                .coeff
        };

        // Analytic composition at the base geometry.
        let step = 1.0e-3;
        let (q0, cn0) = drivers(&molecule);
        let first = qvszp_dynamic_coefficients(&c0, &c1, &metric, q0, cn0, k0, k1, k2, k3).unwrap();
        let second =
            qvszp_dynamic_coefficients_second(&c0, &c1, &metric, q0, cn0, k0, k1, k2, k3).unwrap();
        let dq_full = eeqbc2025_basis_charge_derivatives(&parameters, &molecule, step).unwrap();
        let cn_res =
            crate::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).unwrap();
        let d2q_full =
            eeqbc2025_basis_charge_second_derivatives(&parameters, &molecule, step).unwrap();
        let mut d2cn = Matrix::zeros(ndof, ndof);
        coordination_number_atom_hessian(&molecule, &parameters, target, &mut d2cn).unwrap();

        let dq_dr: Vec<f64> = (0..ndof).map(|a| dq_full[target][a / 3][a % 3]).collect();
        let dcn_dr: Vec<f64> = (0..ndof)
            .map(|a| cn_res.derivatives[target][a / 3][a % 3])
            .collect();
        let d2cn_dr2: Vec<Vec<f64>> = (0..ndof)
            .map(|a| (0..ndof).map(|b| d2cn[(a, b)]).collect())
            .collect();
        let analytic = shell_coefficient_second_derivatives_full(
            &first,
            &second,
            &dq_dr,
            &dcn_dr,
            &d2q_full[target],
            &d2cn_dr2,
        );

        // Finite-difference coeff(R) (4-corner), compare per primitive.
        let h = 1.0e-3;
        for a in 0..ndof {
            for b in a..ndof {
                let (aa, ax) = (a / 3, a % 3);
                let (ba, bx) = (b / 3, b % 3);
                let displaced = |sa: f64, sb: f64| -> Vec<f64> {
                    let mut atoms = molecule.atoms().to_vec();
                    atoms[aa].position[ax] += sa * h;
                    atoms[ba].position[bx] += sb * h;
                    coeff_at(&Molecule::new(atoms, 0).unwrap())
                };
                let pp = displaced(1.0, 1.0);
                let pm = displaced(1.0, -1.0);
                let mp = displaced(-1.0, 1.0);
                let mm = displaced(-1.0, -1.0);
                for i in 0..c0.len() {
                    let fd = (pp[i] - pm[i] - mp[i] + mm[i]) / (4.0 * h * h);
                    assert!(
                        (analytic[i][a][b] - fd).abs() < 2.0e-4,
                        "d2coeff[{i}][{a}][{b}] {} vs fd {fd}",
                        analytic[i][a][b]
                    );
                }
            }
        }
    }
}
