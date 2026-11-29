// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spin-aware energy-Hessian response building blocks (Phase 6).
//!
//! The g-xTB gradient is variational: the electronic terms enter the force
//! through the Pulay term `Tr(W · dS/dR)`, where `W` is the energy-weighted
//! density. The Hessian's Pulay contribution is `Σ_μν W_μν d²S_μν/dR` — the same
//! `W` contracted with the overlap *second* derivatives (the Phase-5 `d²S`
//! contract API). This module provides that `W`, spin-resolved.
//!
//! Open/closed-shell split: restricted uses a single `W = Σ_i n_i ε_i C_i C_iᵀ`
//! (occupation 2); unrestricted uses `Wα + Wβ` with each spin at occupation 1.

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::scf::{
    energy_weighted_density, fermi_energy_weighted_density, spin_energy_weighted_density,
    spin_fermi_energy_weighted_density,
};

/// Spin-resolved energy-weighted density `W` for the overlap-Hessian Pulay term
/// (and the gradient's variational overlap response). Restricted: a single
/// `energy_weighted_density`; unrestricted: `Wα + Wβ` from the spin-resolved
/// Focks. Returns `None` when the state lacks the Fock/electron-count needed
/// (e.g. a state built without the SCF matrices); errors only if a Fock is
/// present but the overlap is missing (the Pulay term is then ill-defined).
///
/// # The occupations follow the state's electronic temperature
///
/// `W` must be built from the occupation vector `P` was built from. At
/// `ElectronicState::electronic_kt > 0` the SCF filled `P` with
/// `fermi_occupations`, so `W` is the Fermi-weighted
/// `Σ_p f_max f_p ε_p c_p c_pᵀ` ([`crate::scf::fermi_energy_weighted_density`],
/// and per spin at `f_max = 1` for the unrestricted branch). Rebuilding `W` by
/// the aufbau filler at `kT > 0` — which is what this function did before
/// metallic DFPT's gate 5 measured it — pairs a smeared density with an
/// integer-filled `W`, and the Pulay force `−Tr(W ∂S/∂R)` is then the
/// derivative of no functional at all: on a dimerized Li chain supercell at
/// `kT = 5e-3 Eh` the analytic force missed the central difference of the
/// Mermin free energy `A = E − T·S_el` by 7.0e-3 Eh/bohr on a 7.4e-3 Eh/bohr
/// force. `kt = None` and `kt = Some(0.0)` both take the aufbau branch, whose
/// arithmetic is untouched.
pub fn hessian_energy_weighted_density(state: &ElectronicState) -> Result<Option<Matrix>> {
    // A supplied `W` wins over rebuilding one: see the field's documentation.
    // The check comes FIRST so that a DC state, which also carries a `fock` and
    // an `electron_count`, cannot silently fall through to the molecular route
    // and return the energy-weighted density of a different calculation.
    if let Some(supplied) = &state.energy_weighted_density_override {
        return Ok(Some(supplied.clone()));
    }
    let kt = state.electronic_kt.unwrap_or(0.0);
    let smeared = kt.is_finite() && kt > 0.0;
    if let (Some(alpha_fock), Some(beta_fock), Some(alpha_electrons), Some(beta_electrons)) = (
        &state.alpha_fock,
        &state.beta_fock,
        state.alpha_electron_count,
        state.beta_electron_count,
    ) {
        let overlap = state.overlap.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "spin energy-weighted density requires the SCF overlap matrix".to_string(),
            )
        })?;
        // Per spin at occupation 1 — the fill each channel's density came from
        // (`spin_density_from_orbitals_fermi` at `kT > 0`, integer otherwise).
        let spin_weighted = |fock: &Matrix, electrons: usize| -> Result<Matrix> {
            if smeared {
                spin_fermi_energy_weighted_density(fock, overlap, electrons as f64, kt)
            } else {
                spin_energy_weighted_density(fock, overlap, electrons)
            }
        };
        let mut weighted = spin_weighted(alpha_fock, alpha_electrons)?;
        weighted.add_assign(&spin_weighted(beta_fock, beta_electrons)?)?;
        Ok(Some(weighted))
    } else if let (Some(fock), Some(electrons)) = (&state.fock, state.electron_count) {
        let overlap = state.overlap.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "energy-weighted density requires the SCF overlap matrix".to_string(),
            )
        })?;
        Ok(Some(if smeared {
            fermi_energy_weighted_density(fock, overlap, electrons, kt)?
        } else {
            energy_weighted_density(fock, overlap, electrons)?
        }))
    } else {
        Ok(None)
    }
}

/// Adds the spin-polarization energy Hessian (open-shell only) to `hessian`
/// (`3N x 3N`). With `E_spin = ½ mᵀ W_spin m`,
/// `d²E_spin/dR_a dR_b = Σ_ll' (dm_l/dR_a) W_spin[ll'] (dm_l'/dR_b)
///                     + Σ_l (W_spin·m)_l · d²m_l/dR_a dR_b`.
/// The first (moment-response) term uses only the frozen-density magnetization
/// derivatives `dm/dR` (`spin_moment_derivatives`, gradient_response.rs) and is
/// available without `d²S`; the second uses `d²m/dR²` (from the Phase-5 `d²S`
/// contract with the `Pα−Pβ` shell mask) — pass `None` to omit it.
///
/// `W_spin` is symmetrized internally (`½(W+Wᵀ)`; it should already be symmetric)
/// so the contribution is a symmetric Hessian block.
///
/// - `magnetization`: `m_l`, length `nshell`.
/// - `magnetization_derivatives`: `dm_l/dR`, shape `[shell][atom][axis]`.
/// - `magnetization_second_derivatives`: `d²m_l/dR_a dR_b`, shape `[shell][3N][3N]`.
/// - `spin_coupling`: `W_spin` flat row-major, length `nshell*nshell`.
pub fn add_spin_polarization_hessian(
    hessian: &mut Matrix,
    magnetization: &[f64],
    magnetization_derivatives: &[Vec<[f64; 3]>],
    magnetization_second_derivatives: Option<&[Vec<Vec<f64>>]>,
    spin_coupling: &[f64],
    nat: usize,
) -> Result<()> {
    let nshell = magnetization.len();
    let ndof = 3 * nat;
    if spin_coupling.len() != nshell * nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "spin-polarization Hessian coupling".to_string(),
            expected: format!("{} coupling entries", nshell * nshell),
            actual: format!("{} coupling entries", spin_coupling.len()),
        });
    }
    if magnetization_derivatives.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "spin-polarization Hessian magnetization derivatives".to_string(),
            expected: format!("{nshell} shell rows"),
            actual: format!("{} shell rows", magnetization_derivatives.len()),
        });
    }
    if hessian.nrows() != ndof || hessian.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "spin-polarization Hessian matrix".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    // Symmetrized coupling access and the frozen `dm/dR` accessor.
    let w = |l: usize, lp: usize| {
        0.5 * (spin_coupling[l * nshell + lp] + spin_coupling[lp * nshell + l])
    };
    let dm = |l: usize, c: usize| magnetization_derivatives[l][c / 3][c % 3];

    // Term 2 potential: (W_spin · m)_l.
    let potential: Vec<f64> = (0..nshell)
        .map(|l| (0..nshell).map(|lp| w(l, lp) * magnetization[lp]).sum())
        .collect();

    for b in 0..ndof {
        // (W_spin · u_b)_l with u_b = dm/dR_b.
        let w_ub: Vec<f64> = (0..nshell)
            .map(|l| (0..nshell).map(|lp| w(l, lp) * dm(lp, b)).sum())
            .collect();
        for a in 0..ndof {
            let mut value: f64 = (0..nshell).map(|l| dm(l, a) * w_ub[l]).sum();
            if let Some(d2m) = magnetization_second_derivatives {
                value += (0..nshell)
                    .map(|l| potential[l] * d2m[l][a][b])
                    .sum::<f64>();
            }
            hessian[(a, b)] += value;
        }
    }
    Ok(())
}

/// Adds the descriptor-kernel Hessian term `H_ab += Σ_pq (dy_p/dR_a) K_pq (dy_q/dR_b)`
/// to `hessian` (`3N x 3N`) — the first-derivative kernel piece of any energy
/// `E(y)` whose Hessian is `E_ab = v·y_ab + y_aᵀ K y_b` (this routine handles the
/// second term; the `v·y_ab` term is supplied separately from the Phase-5 `d²S`
/// contract). `y` is a native density-derived descriptor vector (Mulliken shell
/// charges for the 1st–4th-order charge terms with `K` = the gamma2/gamma3/gamma4
/// curvature; charges+dipoles+quadrupoles for AES). This part is `dS/dR`-only and
/// is testable before the overlap Hessian lands.
///
/// - `descriptor_derivatives`: `dy/dR`, shape `[3N][n_descriptor]` (the descriptor
///   gradient vector for each Cartesian coordinate).
/// - `kernel`: `K = ∂²E/∂y²`, `n_descriptor × n_descriptor` (symmetric).
pub fn add_descriptor_kernel_hessian(
    hessian: &mut Matrix,
    descriptor_derivatives: &[Vec<f64>],
    kernel: &Matrix,
) -> Result<()> {
    let ndof = descriptor_derivatives.len();
    let ndesc = kernel.nrows();
    if kernel.ncols() != ndesc {
        return Err(GxtbError::DimensionMismatch {
            context: "descriptor kernel".to_string(),
            expected: format!("{ndesc}x{ndesc} square kernel"),
            actual: format!("{}x{}", kernel.nrows(), kernel.ncols()),
        });
    }
    if hessian.nrows() != ndof || hessian.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "descriptor kernel Hessian matrix".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    for (b, dy_b) in descriptor_derivatives.iter().enumerate() {
        if dy_b.len() != ndesc {
            return Err(GxtbError::DimensionMismatch {
                context: "descriptor derivative row".to_string(),
                expected: format!("{ndesc} descriptors"),
                actual: format!("{} descriptors", dy_b.len()),
            });
        }
        let kyb = kernel.mul_vec(dy_b)?;
        for (a, dy_a) in descriptor_derivatives.iter().enumerate() {
            let value: f64 = dy_a.iter().zip(kyb.iter()).map(|(x, y)| x * y).sum();
            hessian[(a, b)] += value;
        }
    }
    Ok(())
}

/// Adds the GEOMETRY-DEPENDENT-KERNEL part of the Hessian of an energy
/// `E = ½ y(R)ᵀ K(R) y(R)` whose kernel `K` *itself* moves with geometry
/// (2nd-order Coulomb `γ(r)`, AES multipole interaction tensors, …):
/// `H_ab += y_aᵀ K_b y + y_bᵀ K_a y + ½ yᵀ K_ab y`.
///
/// This is the contribution BEYOND the two fixed-`K` pieces — the descriptor
/// kernel `y_aᵀ K y_b` ([`add_descriptor_kernel_hessian`]) and the `v·y_ab` term
/// (the `d²S` contract with `v = K·y`). The full second derivative of a
/// quadratic-in-`y` energy with a moving kernel is exactly the sum of the three:
/// `E_ab = y_abᵀ K y + y_aᵀ K y_b + (y_aᵀ K_b y + y_bᵀ K_a y + ½ yᵀ K_ab y)`.
/// The easily-dropped `y_a·K_b·y` cross term (prefactor response × descriptor
/// response) lives here — the fixed-`K` terms do not produce it.
///
/// - `y`: descriptor vector, length `ndesc`.
/// - `descriptor_derivatives`: `dy/dR`, shape `[3N][ndesc]`.
/// - `kernel_derivatives`: `K_a = ∂K/∂R_a`, `3N` symmetric `ndesc×ndesc` matrices.
/// - `kernel_second_derivatives`: `K_ab = ∂²K/∂R_a∂R_b`, `[3N][3N]` symmetric.
///
/// The CROSS part of [`add_geometry_kernel_hessian`] alone:
/// `y_aᵀ K_b y + y_bᵀ K_a y` (NO `½ yᵀ K_ab y`). Used by the STREAMED kernel
/// path where the `K_ab` piece arrives as a precontracted `3N x 3N` matrix
/// (`charge_gamma2_second_derivative_contractions`) instead of the O(N^4)
/// materialized `kernel_second_derivatives`.
pub fn add_geometry_kernel_crosses(
    hessian: &mut Matrix,
    y: &[f64],
    descriptor_derivatives: &[Vec<f64>],
    kernel_derivatives: &[Matrix],
) -> Result<()> {
    let ndof = descriptor_derivatives.len();
    let ndesc = y.len();
    if hessian.nrows() != ndof || hessian.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "geometry-kernel cross Hessian matrix".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    if kernel_derivatives.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "geometry-kernel cross derivative count".to_string(),
            expected: format!("{ndof} Cartesian components"),
            actual: format!("{} first derivatives", kernel_derivatives.len()),
        });
    }
    let kay: Vec<Vec<f64>> = kernel_derivatives
        .iter()
        .map(|k| {
            if k.nrows() != ndesc || k.ncols() != ndesc {
                return Err(GxtbError::DimensionMismatch {
                    context: "geometry-kernel cross first derivative".to_string(),
                    expected: format!("{ndesc}x{ndesc}"),
                    actual: format!("{}x{}", k.nrows(), k.ncols()),
                });
            }
            k.mul_vec(y)
        })
        .collect::<Result<_>>()?;
    let dot = |u: &[f64], v: &[f64]| -> f64 { u.iter().zip(v).map(|(x, z)| x * z).sum() };
    for a in 0..ndof {
        for b in 0..ndof {
            hessian[(a, b)] +=
                dot(&descriptor_derivatives[a], &kay[b]) + dot(&descriptor_derivatives[b], &kay[a]);
        }
    }
    Ok(())
}

pub fn add_geometry_kernel_hessian(
    hessian: &mut Matrix,
    y: &[f64],
    descriptor_derivatives: &[Vec<f64>],
    kernel_derivatives: &[Matrix],
    kernel_second_derivatives: &[Vec<Matrix>],
) -> Result<()> {
    let ndof = descriptor_derivatives.len();
    let ndesc = y.len();
    if hessian.nrows() != ndof || hessian.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "geometry-kernel Hessian matrix".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    if kernel_derivatives.len() != ndof || kernel_second_derivatives.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "geometry-kernel derivative count".to_string(),
            expected: format!("{ndof} Cartesian components"),
            actual: format!(
                "{} first / {} second",
                kernel_derivatives.len(),
                kernel_second_derivatives.len()
            ),
        });
    }
    // K_a · y for each coordinate.
    let kay: Vec<Vec<f64>> = kernel_derivatives
        .iter()
        .map(|k| {
            if k.nrows() != ndesc || k.ncols() != ndesc {
                return Err(GxtbError::DimensionMismatch {
                    context: "geometry-kernel first derivative".to_string(),
                    expected: format!("{ndesc}x{ndesc}"),
                    actual: format!("{}x{}", k.nrows(), k.ncols()),
                });
            }
            k.mul_vec(y)
        })
        .collect::<Result<_>>()?;
    let dot = |u: &[f64], v: &[f64]| -> f64 { u.iter().zip(v).map(|(x, z)| x * z).sum() };
    for a in 0..ndof {
        for b in 0..ndof {
            // y_aᵀ K_b y + y_bᵀ K_a y
            let mut value =
                dot(&descriptor_derivatives[a], &kay[b]) + dot(&descriptor_derivatives[b], &kay[a]);
            // ½ yᵀ K_ab y
            let kab = &kernel_second_derivatives[a][b];
            if kab.nrows() != ndesc || kab.ncols() != ndesc {
                return Err(GxtbError::DimensionMismatch {
                    context: "geometry-kernel second derivative".to_string(),
                    expected: format!("{ndesc}x{ndesc}"),
                    actual: format!("{}x{}", kab.nrows(), kab.ncols()),
                });
            }
            value += 0.5 * dot(y, &kab.mul_vec(y)?);
            hessian[(a, b)] += value;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        add_descriptor_kernel_hessian, add_geometry_kernel_hessian, add_spin_polarization_hessian,
    };
    use crate::matrix::Matrix;
    use crate::scf::{energy_weighted_density, generalized_symmetric_eigen};

    #[test]
    fn energy_weighted_density_trace_convention() {
        // Convention check (definition-dependent, not a pure invariant): for
        // W = Σ_i n_i ε_i C_i C_iᵀ with C the generalized eigenvectors of
        // (F, S), Tr(W·S) = Σ_occ n_i ε_i. This pins the sign/occupation
        // convention the overlap-Hessian Pulay term relies on.
        let overlap =
            Matrix::from_vec(3, 3, vec![1.0, 0.2, 0.1, 0.2, 1.0, 0.25, 0.1, 0.25, 1.0]).unwrap();
        let fock = Matrix::from_vec(
            3,
            3,
            vec![-0.9, 0.15, 0.05, 0.15, -0.4, 0.2, 0.05, 0.2, 0.3],
        )
        .unwrap();
        let electrons = 4usize; // two doubly-occupied orbitals

        let eigen = generalized_symmetric_eigen(&fock, &overlap).unwrap();
        let expected: f64 = 2.0 * eigen.values[0] + 2.0 * eigen.values[1];

        let weighted = energy_weighted_density(&fock, &overlap, electrons).unwrap();
        let trace = weighted.trace_product(&overlap).unwrap();
        assert!(
            (trace - expected).abs() < 1.0e-10,
            "Tr(W S) = {trace} vs Σ n_i ε_i = {expected}"
        );
    }

    #[test]
    fn spin_polarization_hessian_matches_finite_difference() {
        // Synthetic quadratic magnetization m_l(R) = m0 + A·R + ½ Rᵀ B R gives
        // exact dm/dR = A and d²m/dR² = B at R=0; verify the assembled spin
        // Hessian (both the dmᵀW dm and (Wm)·d²m terms) against a 4-corner FD of
        // E_spin(R) = ½ m(R)ᵀ W m(R).
        let nshell = 2usize;
        let nat = 1usize;
        let ndof = 3usize;
        let m0 = [0.3f64, -0.2];
        let a_mat = [[0.5f64, -0.1, 0.2], [0.05, 0.3, -0.15]]; // A[l][c]
        let b0 = [
            // B[l][c][c'] symmetric in (c,c')
            [
                [0.2f64, 0.05, -0.03],
                [0.05, -0.1, 0.02],
                [-0.03, 0.02, 0.15],
            ],
            [
                [-0.05f64, 0.01, 0.0],
                [0.01, 0.08, -0.04],
                [0.0, -0.04, 0.03],
            ],
        ];
        let w = [0.4f64, 0.1, 0.1, 0.25]; // symmetric 2x2, flat

        let m_at = |r: [f64; 3]| -> [f64; 2] {
            let mut m = m0;
            for (l, ml) in m.iter_mut().enumerate() {
                for c in 0..3 {
                    *ml += a_mat[l][c] * r[c];
                    for cp in 0..3 {
                        *ml += 0.5 * b0[l][c][cp] * r[c] * r[cp];
                    }
                }
            }
            m
        };
        let e_spin = |r: [f64; 3]| -> f64 {
            let m = m_at(r);
            let mut e = 0.0;
            for l in 0..nshell {
                for lp in 0..nshell {
                    e += 0.5 * m[l] * w[l * nshell + lp] * m[lp];
                }
            }
            e
        };

        let mag_derivs: Vec<Vec<[f64; 3]>> = (0..nshell)
            .map(|l| vec![[a_mat[l][0], a_mat[l][1], a_mat[l][2]]])
            .collect();
        let d2m: Vec<Vec<Vec<f64>>> = (0..nshell)
            .map(|l| {
                (0..ndof)
                    .map(|a| (0..ndof).map(|b| b0[l][a][b]).collect())
                    .collect()
            })
            .collect();

        let mut hessian = Matrix::zeros(ndof, ndof);
        add_spin_polarization_hessian(&mut hessian, &m0, &mag_derivs, Some(&d2m), &w, nat).unwrap();

        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut r = [0.0; 3];
                    r[a] += sa * h;
                    r[b] += sb * h;
                    e_spin(r)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(a, b)] - fd).abs() < 1.0e-6,
                    "spin H[{a}][{b}] = {} vs fd {fd}",
                    hessian[(a, b)]
                );
            }
        }
    }

    #[test]
    fn descriptor_kernel_hessian_matches_finite_difference() {
        // E(y) = ½ yᵀ K y with y linear in R (so y_ab = 0): the Hessian is
        // exactly the kernel term Σ_pq (dy_p/dR_a) K_pq (dy_q/dR_b).
        let ndesc = 3usize;
        let ndof = 4usize;
        let y0 = [0.2f64, -0.3, 0.5];
        // G[c][p] = dy_p/dR_c.
        let g = [
            [0.4f64, -0.1, 0.2],
            [0.05, 0.3, -0.2],
            [-0.15, 0.25, 0.1],
            [0.2, -0.05, 0.3],
        ];
        let kernel =
            Matrix::from_vec(3, 3, vec![0.5, 0.1, 0.05, 0.1, 0.4, 0.2, 0.05, 0.2, 0.3]).unwrap();
        let y_at = |r: [f64; 4]| -> [f64; 3] {
            let mut y = y0;
            for (p, yp) in y.iter_mut().enumerate() {
                for c in 0..ndof {
                    *yp += g[c][p] * r[c];
                }
            }
            y
        };
        let energy = |r: [f64; 4]| -> f64 {
            let y = y_at(r);
            let mut e = 0.0;
            for p in 0..ndesc {
                for q in 0..ndesc {
                    e += 0.5 * y[p] * kernel[(p, q)] * y[q];
                }
            }
            e
        };
        let dy: Vec<Vec<f64>> = (0..ndof).map(|c| g[c].to_vec()).collect();
        let mut hessian = Matrix::zeros(ndof, ndof);
        add_descriptor_kernel_hessian(&mut hessian, &dy, &kernel).unwrap();

        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut r = [0.0; 4];
                    r[a] += sa * h;
                    r[b] += sb * h;
                    energy(r)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(a, b)] - fd).abs() < 1.0e-6,
                    "kernel H[{a}][{b}] = {} vs fd {fd}",
                    hessian[(a, b)]
                );
            }
        }
    }

    #[test]
    fn geometry_kernel_hessian_matches_finite_difference() {
        // E(R) = ½ y(R)ᵀ K(R) y(R) with y LINEAR in R (so y_ab = 0) and K
        // QUADRATIC in R (so K_a, K_ab are non-trivial). The full Hessian is the
        // fixed-K descriptor term y_aᵀ K0 y_b PLUS the geometry-kernel part
        // y_aᵀ K_b y + y_bᵀ K_a y + ½ yᵀ K_ab y; validate the sum against a
        // 4-corner FD of E.
        let ndesc = 2usize;
        let ndof = 3usize;
        let y0 = [0.4f64, -0.2];
        // dy_p/dR_c.
        let g = [[0.3f64, -0.1], [0.2, 0.15], [-0.05, 0.25]];
        let k0 = [[0.6f64, 0.1], [0.1, 0.4]];
        // K_a = ∂K/∂R_a at R=0 (symmetric in p,q).
        let a_mats = [
            [[0.2f64, 0.05], [0.05, -0.1]],
            [[-0.1f64, 0.03], [0.03, 0.08]],
            [[0.05f64, -0.02], [-0.02, 0.12]],
        ];
        // K_ab[p][q] = c[a][b] · s[p][q], symmetric in (a,b) and (p,q).
        let c = [[0.1f64, 0.02, 0.0], [0.02, 0.05, -0.03], [0.0, -0.03, 0.08]];
        let s = [[0.3f64, 0.05], [0.05, 0.2]];

        let y_at = |r: [f64; 3]| -> [f64; 2] {
            let mut y = y0;
            for (p, yp) in y.iter_mut().enumerate() {
                for (c_idx, gc) in g.iter().enumerate() {
                    *yp += gc[p] * r[c_idx];
                }
            }
            y
        };
        let k_at = |r: [f64; 3]| -> [[f64; 2]; 2] {
            let mut k = k0;
            for (p, kp) in k.iter_mut().enumerate() {
                for (q, kpq) in kp.iter_mut().enumerate() {
                    for (ci, ac) in a_mats.iter().enumerate() {
                        *kpq += ac[p][q] * r[ci];
                    }
                    for a in 0..ndof {
                        for b in 0..ndof {
                            *kpq += 0.5 * c[a][b] * s[p][q] * r[a] * r[b];
                        }
                    }
                }
            }
            k
        };
        let energy = |r: [f64; 3]| -> f64 {
            let y = y_at(r);
            let k = k_at(r);
            let mut e = 0.0;
            for p in 0..ndesc {
                for q in 0..ndesc {
                    e += 0.5 * y[p] * k[p][q] * y[q];
                }
            }
            e
        };

        let dy: Vec<Vec<f64>> = (0..ndof).map(|c_idx| g[c_idx].to_vec()).collect();
        let kernel0 = Matrix::from_vec(2, 2, vec![k0[0][0], k0[0][1], k0[1][0], k0[1][1]]).unwrap();
        let dk: Vec<Matrix> = a_mats
            .iter()
            .map(|m| Matrix::from_vec(2, 2, vec![m[0][0], m[0][1], m[1][0], m[1][1]]).unwrap())
            .collect();
        let d2k: Vec<Vec<Matrix>> = (0..ndof)
            .map(|a| {
                (0..ndof)
                    .map(|b| {
                        Matrix::from_vec(
                            2,
                            2,
                            vec![
                                c[a][b] * s[0][0],
                                c[a][b] * s[0][1],
                                c[a][b] * s[1][0],
                                c[a][b] * s[1][1],
                            ],
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .collect();

        let mut hessian = Matrix::zeros(ndof, ndof);
        add_descriptor_kernel_hessian(&mut hessian, &dy, &kernel0).unwrap();
        add_geometry_kernel_hessian(&mut hessian, &y0, &dy, &dk, &d2k).unwrap();

        let h = 1.0e-4;
        for a in 0..ndof {
            for b in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut r = [0.0; 3];
                    r[a] += sa * h;
                    r[b] += sb * h;
                    energy(r)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(a, b)] - fd).abs() < 1.0e-6,
                    "geom-kernel H[{a}][{b}] = {} vs fd {fd}",
                    hessian[(a, b)]
                );
            }
        }
    }
}
