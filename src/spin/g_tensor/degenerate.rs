// This file is part of gxtb-rs.
//! Magnetic response in an orbitally degenerate doublet active space.
//!
//! The one-electron spin-free, supplied SOC and Gaussian-unit Zeeman
//! operators are projected onto a frontier orbital manifold. A one-electron
//! or one-hole determinant basis retains fermionic signs. Diagonalizing SOC
//! before projecting the magnetic moment avoids occupied/virtual division by
//! a zero gap. For an isolated lowest Kramers pair, `G_ab = 2 Tr(M_a M_b)/mu_B²`
//! defines the invariant squared g tensor. The returned g is its positive
//! symmetric square root; its spin index is an effective pseudospin index.
//! For the spin Hamiltonian, see [Abragam and Pryce](https://doi.org/10.1098/rspa.1951.0022).
//!
//! This is a frozen active-space model. It omits polarization of remote
//! orbitals, relativistic mass/gauge corrections, and many-electron active
//! spaces beyond one electron or one hole. It is not a correlated QDPT model.

use super::{GTensor, ZetaModel, spin_orbit_operator};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::field::{BOHR_MAGNETON_AU, ELECTRON_G_FACTOR};
use crate::magnetic::giao::MagneticModel;
use crate::magnetic::susceptibility::{MagneticOperators, ReferenceDensities};
use crate::matrix::Matrix;
use crate::periodic::complex::generalized_hermitian_eigen;
use faer::{Mat, c64};

fn project(c: &Matrix, a: &Matrix) -> Result<Matrix> {
    c.transpose().mul(a)?.mul(c)
}

/// Lift a one-body operator into the fixed-electron determinant basis.
fn lift(operator: &Mat<c64>, determinants: &[u64]) -> Mat<c64> {
    let mut result = Mat::<c64>::zeros(determinants.len(), determinants.len());
    for (col, &det) in determinants.iter().enumerate() {
        for q in 0..operator.ncols() {
            if det & (1 << q) == 0 {
                continue;
            }
            let removed = det ^ (1 << q);
            let annihilate = (det & ((1 << q) - 1)).count_ones();
            for p in 0..operator.nrows() {
                if removed & (1 << p) != 0 {
                    continue;
                }
                let created = removed | (1 << p);
                if let Some(row) = determinants.iter().position(|&d| d == created) {
                    let create = (removed & ((1 << p) - 1)).count_ones();
                    let sign = if (annihilate + create) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    result[(row, col)] += operator[(p, q)] * sign;
                }
            }
        }
    }
    result
}

fn identity(n: usize) -> Mat<c64> {
    let mut result = Mat::<c64>::zeros(n, n);
    for i in 0..n {
        result[(i, i)] = c64::new(1.0, 0.0);
    }
    result
}

fn projected_doublet(
    h: &Mat<c64>,
    moment: &[Mat<c64>; 3],
) -> Result<([[f64; 3]; 3], [f64; 3], f64)> {
    // A scalar shift leaves the eigenspaces and all level separations
    // invariant. Remove it before diagonalization and base the isolation
    // tolerance on the spectral width.
    let offset = h[(0, 0)].re;
    let mut centered = h.clone();
    for i in 0..h.nrows() {
        centered[(i, i)].re -= offset;
    }
    let eigen = generalized_hermitian_eigen(&centered, &identity(h.nrows()))?;
    let width = eigen.values[h.nrows() - 1] - eigen.values[0];
    let pair_tolerance = (width * 1.0e-7).max(1.0e-12);
    if (eigen.values[1] - eigen.values[0]).abs() > pair_tolerance {
        return Err(GxtbError::InvalidInput(
            "degenerate g: the active-space ground states do not form a Kramers pair".into(),
        ));
    }
    let gap = if h.nrows() > 2 {
        eigen.values[2] - eigen.values[1]
    } else {
        f64::INFINITY
    };
    if gap <= pair_tolerance {
        return Err(GxtbError::InvalidInput(
            "degenerate g: the lowest manifold has more than two states; a single effective spin-1/2 g tensor is not defined without specifying a doublet".into()));
    }
    let mut projected: [Mat<c64>; 3] = std::array::from_fn(|_| Mat::zeros(2, 2));
    for axis in 0..3 {
        for a in 0..2 {
            for b in 0..2 {
                let mut value = c64::new(0.0, 0.0);
                for i in 0..h.nrows() {
                    for j in 0..h.ncols() {
                        value += eigen.vectors[(i, a)].conj()
                            * moment[axis][(i, j)]
                            * eigen.vectors[(j, b)];
                    }
                }
                projected[axis][(a, b)] = value;
            }
        }
        // A scalar shift does not split the doublet.
        let trace = (projected[axis][(0, 0)] + projected[axis][(1, 1)]) * 0.5;
        projected[axis][(0, 0)] -= trace;
        projected[axis][(1, 1)] -= trace;
    }
    let mut squared = Matrix::zeros(3, 3);
    for a in 0..3 {
        for b in 0..3 {
            let mut trace = c64::new(0.0, 0.0);
            for i in 0..2 {
                for j in 0..2 {
                    trace += projected[a][(i, j)] * projected[b][(j, i)];
                }
            }
            squared[(a, b)] = 2.0 * trace.re / BOHR_MAGNETON_AU.powi(2);
        }
    }
    let eig = crate::scf::generalized_symmetric_eigen(&squared, &Matrix::identity(3))?;
    let mut g = [[0.0; 3]; 3];
    let mut principal = [0.0; 3];
    for k in 0..3 {
        // G is a Gram matrix. Small negative eigenvalues are roundoff.
        if eig.values[k] < -1.0e-10 * squared.data().iter().fold(1.0_f64, |v, x| v.max(x.abs())) {
            return Err(GxtbError::InvalidInput(
                "degenerate g: squared moment tensor is not positive semidefinite".into(),
            ));
        }
        principal[k] = eig.values[k].max(0.0).sqrt();
        for a in 0..3 {
            for b in 0..3 {
                g[a][b] += eig.vectors[(a, k)] * principal[k] * eig.vectors[(b, k)];
            }
        }
    }
    Ok((g, principal, gap))
}

pub(super) fn g_tensor(
    state: &GeneratedScfState,
    options: &GeneratedScfOptions,
    zeta: &ZetaModel,
    model: MagneticModel,
    channel: usize,
    frontier: usize,
    tolerance: f64,
) -> Result<GTensor> {
    if state.scc_potential.molecule.cell().is_some() || options.resolved_electronic_kt() != 0.0 {
        return Err(GxtbError::InvalidInput(
            "degenerate active-space g currently requires a molecular integer-filled reference"
                .into(),
        ));
    }
    let electronic = &state.electronic_state;
    let alpha_count = electronic.alpha_electron_count.expect("checked UHF");
    let beta_count = electronic.beta_electron_count.expect("checked UHF");
    if alpha_count.abs_diff(beta_count) != 1 {
        return Err(GxtbError::InvalidInput("degenerate active-space g requires a doublet reference; higher-spin manifolds need a multistate spin Hamiltonian".into()));
    }
    let analysis = electronic.orbital_analysis()?;
    let orbitals = if channel == 0 {
        analysis.alpha.as_ref()
    } else {
        analysis.beta.as_ref()
    }
    .ok_or_else(|| GxtbError::InvalidInput("degenerate g: missing channel orbitals".into()))?;
    let centre = orbitals.energies[frontier];
    let start = orbitals
        .energies
        .iter()
        .position(|e| *e >= centre - tolerance)
        .unwrap_or(0);
    let end = orbitals
        .energies
        .iter()
        .rposition(|e| *e <= centre + tolerance)
        .unwrap_or(frontier)
        + 1;
    let d = end - start;
    let electrons =
        alpha_count.saturating_sub(start).min(d) + beta_count.saturating_sub(start).min(d);
    if d < 2 || d > 6 || !(electrons == 1 || electrons == 2 * d - 1) {
        return Err(GxtbError::InvalidInput(format!(
            "degenerate g: active manifold has {d} orbitals and {electrons} electrons; this route supports one electron or one hole in 2..6 orbitals"
        )));
    }
    let mut c = Matrix::zeros(orbitals.coefficients.nrows(), d);
    for i in 0..c.nrows() {
        for j in 0..d {
            c[(i, j)] = orbitals.coefficients[(i, start + j)];
        }
    }
    let uhf = state.unrestricted_scf.as_ref().expect("checked UHF");
    // Use the selected channel as the common spin-free active operator.
    // A uniformly filled pi partner retains the spatial degeneracy that
    // averaging it with the broken-symmetry channel would spuriously split.
    // This spectator-channel construction is part of the frozen-space model.
    let f = if channel == 0 {
        &uhf.alpha_fock
    } else {
        &uhf.beta_fock
    };
    let h0 = project(&c, f)?;
    let operator = spin_orbit_operator(&state.scc_potential, zeta)?;
    let blocks = &operator.operator;
    let mut h = Mat::<c64>::zeros(2 * d, 2 * d);
    for (a, b, block) in [
        (0, 0, &blocks.aa),
        (0, 1, &blocks.ab),
        (1, 0, &blocks.ba),
        (1, 1, &blocks.bb),
    ] {
        let re = project(&c, &block.re)?;
        let im = project(&c, &block.im)?;
        for i in 0..d {
            for j in 0..d {
                h[(a * d + i, b * d + j)] = c64::new(
                    re[(i, j)]
                        + if a == b {
                            h0[(i, j)] - if i == j { centre } else { 0.0 }
                        } else {
                            0.0
                        },
                    im[(i, j)],
                );
            }
        }
    }
    let magnetic = MagneticOperators::build(
        state,
        options,
        model,
        &ReferenceDensities::Unrestricted {
            alpha: &uhf.alpha_density,
            beta: &uhf.beta_density,
        },
    )?;
    let mut moment: [Mat<c64>; 3] = std::array::from_fn(|_| Mat::zeros(2 * d, 2 * d));
    for axis in 0..3 {
        let mut orbital = project(&c, &magnetic.phi[channel][axis])?;
        let sigma = project(&c, &magnetic.sigma[axis])?;
        let mut metric = sigma.mul(&h0)?;
        metric.add_assign(&h0.mul(&sigma)?)?;
        orbital.add_assign(&metric.scaled(-0.5))?;
        for spin in 0..2 {
            for i in 0..d {
                for j in 0..d {
                    moment[axis][(spin * d + i, spin * d + j)] = c64::new(0.0, orbital[(i, j)]);
                }
            }
        }
        let spin_moment = 0.5 * ELECTRON_G_FACTOR * BOHR_MAGNETON_AU;
        for i in 0..d {
            match axis {
                0 => {
                    moment[axis][(i, d + i)] += spin_moment;
                    moment[axis][(d + i, i)] += spin_moment;
                }
                1 => {
                    moment[axis][(i, d + i)] += c64::new(0.0, -spin_moment);
                    moment[axis][(d + i, i)] += c64::new(0.0, spin_moment);
                }
                _ => {
                    moment[axis][(i, i)] += spin_moment;
                    moment[axis][(d + i, d + i)] -= spin_moment;
                }
            }
        }
    }
    let all = (1_u64 << (2 * d)) - 1;
    let determinants: Vec<u64> = (0..2 * d)
        .map(|i| {
            if electrons == 1 {
                1 << i
            } else {
                all ^ (1 << i)
            }
        })
        .collect();
    let lifted_h = lift(&h, &determinants);
    let lifted_moment = moment.map(|m| lift(&m, &determinants));
    let (g, principal, gap) = projected_doublet(&lifted_h, &lifted_moment)?;
    let mut delta_g = g;
    for i in 0..3 {
        delta_g[i][i] -= ELECTRON_G_FACTOR;
    }
    Ok(GTensor {
        g, delta_g, delta_g_isotropic: (delta_g[0][0] + delta_g[1][1] + delta_g[2][2]) / 3.0,
        principal, asymmetry: 0.0, spin: 0.5, alpha_electrons: alpha_count,
        beta_electrons: beta_count, operator, magnetic_model: model,
        magnetizability: [[f64::NAN; 3]; 3], converged: true,
        method: "degenerate-active-space-kramers", manifold_dimension: 2 * d,
        manifold_gap: Some(gap),
        warnings: vec![
            format!("MODEL [g-tensor] degenerate-active-space-kramers: {d} spatial orbitals, {electrons} active electrons; SOC diagonalized before Zeeman projection; lowest doublet gap {gap:.6e} Eh. g is the symmetric positive Zeeman-splitting tensor, with effective pseudospin S=1/2."),
            "MODEL [g-tensor] frozen active space: the selected spin-channel Fock is used as a common active operator; remote-orbital response, self-consistent manifold relaxation, correlation and relativistic mass/gauge corrections are omitted; supplied zeta is not fitted here. Collinear magnetizability is unavailable (NaN).".into(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pi_model(hole: bool) -> (Mat<c64>, [Mat<c64>; 3]) {
        let d = 2;
        let mut h = Mat::<c64>::zeros(4, 4);
        let mut m: [Mat<c64>; 3] = std::array::from_fn(|_| Mat::zeros(4, 4));
        // Two orbital states with L_z = +/-1, zeta L_z S_z.
        for orbital in 0..d {
            for spin in 0..2 {
                let l = if orbital == 0 { -1.0 } else { 1.0 };
                let s = if spin == 0 { 0.5 } else { -0.5 };
                let i = spin * d + orbital;
                h[(i, i)] = c64::new(0.01 * l * s, 0.0);
                m[2][(i, i)] = c64::new(BOHR_MAGNETON_AU * (l + ELECTRON_G_FACTOR * s), 0.0);
            }
        }
        for orbital in 0..d {
            let v = BOHR_MAGNETON_AU * ELECTRON_G_FACTOR * 0.5;
            m[0][(orbital, d + orbital)] = c64::new(v, 0.0);
            m[0][(d + orbital, orbital)] = c64::new(v, 0.0);
            m[1][(orbital, d + orbital)] = c64::new(0.0, -v);
            m[1][(d + orbital, orbital)] = c64::new(0.0, v);
        }
        let determinants: Vec<u64> = (0..4)
            .map(|i| if hole { 15 ^ (1 << i) } else { 1 << i })
            .collect();
        (lift(&h, &determinants), m.map(|x| lift(&x, &determinants)))
    }

    #[test]
    fn six_orbital_one_hole_lift_matches_the_exterior_power_dual() {
        let diagonal = [-0.3,-0.1,0.05,0.15,0.4,0.7];
        let mut h = Mat::<c64>::zeros(6,6);
        for (i, value) in diagonal.into_iter().enumerate() { h[(i,i)].re = value; }
        for (i,j,re,im) in [(0,1,0.02,0.03),(0,4,-0.04,0.01),(1,3,0.05,-0.02),
                            (2,5,0.07,0.06),(3,4,-0.08,0.025)] {
            h[(i,j)] = c64::new(re,im);
            h[(j,i)] = h[(i,j)].conj();
        }
        let electron = [1,2,4,8,16,32];
        let hole = [62,61,59,55,47,31];
        let total: f64 = diagonal.into_iter().sum();
        let energies = generalized_hermitian_eigen(&h, &identity(6)).unwrap().values;
        let mut entry_error = 0.0_f64;
        let mut spectral_error = 0.0_f64;
        for order in [[0,1,2,3,4,5],[2,5,1,4,0,3]] {
            let operator = Mat::from_fn(6,6,|r,c| h[(order[r],order[c])]);
            let dual = lift(&operator,&hole);
            let direct = lift(&operator,&electron);
            for r in 0..6 {
                for c in 0..6 {
                    let sign = if (r+c)%2==0 {1.0} else {-1.0};
                    let baseline = c64::new(if r==c {total} else {0.0},0.0);
                    let oracle = sign*(baseline-operator[(c,r)]);
                    entry_error=entry_error.max((dual[(r,c)]-oracle).norm());
                    assert_eq!(dual[(r,c)],dual[(c,r)].conj());
                    assert_eq!(direct[(r,c)],operator[(r,c)]);
                }
            }
            assert!((0..6).any(|r| (0..6).any(|c| dual[(r,c)].im != 0.0)));
            let dual_levels=generalized_hermitian_eigen(&dual,&identity(6)).unwrap().values;
            for (actual, eps) in dual_levels.into_iter().zip(energies.iter().rev()) {
                spectral_error=spectral_error.max((actual-(total-eps)).abs());
            }
        }
        assert!(entry_error<3.0e-14 && spectral_error<2.0e-12);
        println!("one-hole dual entry error {entry_error:.3e}, spectral error {spectral_error:.3e} Eh");
    }

    #[test]
    fn scalar_energy_offsets_preserve_the_isolated_doublet_and_its_g_tensor() {
        for hole in [false, true] {
            let (model, moments) = pi_model(hole);
            let (reference, reference_values, reference_gap) =
                projected_doublet(&model, &moments).unwrap();
            for offset in [-1.0e6, 1.0e6] {
                let mut shifted = model.clone();
                for i in 0..4 {
                    shifted[(i, i)].re += offset;
                }
                let (g, principal, gap) = projected_doublet(&shifted, &moments).unwrap();
                for (actual, expected) in g.iter().flatten().zip(reference.iter().flatten()) {
                    assert!((actual - expected).abs() < 1.0e-12);
                }
                for (actual, expected) in principal.iter().zip(reference_values) {
                    assert!((actual - expected).abs() < 1.0e-12);
                }
                assert!((gap - reference_gap).abs() < 2.0e-10);
                let fourfold = Mat::<c64>::from_fn(4, 4, |i, j| {
                    c64::new(if i == j { offset } else { 0.0 }, 0.0)
                });
                let error = projected_doublet(&fourfold, &moments).unwrap_err();
                assert!(error.to_string().contains("more than two states"), "{error}");
                println!("offset {offset:+e} Eh, Kramers isolation gap {gap:.15e} Eh");
            }
        }
    }

    #[test]
    fn nearly_isotropic_kramers_g_is_invariant_under_a_complex_basis_rotation() {
        let h = Mat::<c64>::from_fn(4, 4, |i, j| {
            c64::new(if i == j && i >= 2 { 0.05 } else { 0.0 }, 0.0)
        });
        let g_axes = [2.0, 2.0, 2.0 + 2.0e-7];
        let mut moments: [Mat<c64>; 3] = std::array::from_fn(|_| Mat::zeros(4, 4));
        let weights = g_axes.map(|g| 0.5 * BOHR_MAGNETON_AU * g);
        moments[0][(0, 1)] = c64::new(weights[0], 0.0);
        moments[0][(1, 0)] = c64::new(weights[0], 0.0);
        moments[1][(0, 1)] = c64::new(0.0, -weights[1]);
        moments[1][(1, 0)] = c64::new(0.0, weights[1]);
        moments[2][(0, 0)] = c64::new(weights[2], 0.0);
        moments[2][(1, 1)] = c64::new(-weights[2], 0.0);
        let (s, c) = 0.61_f64.sin_cos();
        let a = c64::new(c, 0.0);
        let b = c64::new(s * 0.84_f64.cos(), s * 0.84_f64.sin());
        let u = [[a, -b.conj()], [b, a]];
        let rotated = std::array::from_fn(|axis| {
            Mat::from_fn(4, 4, |i, j| {
                if i >= 2 || j >= 2 {
                    return c64::new(0.0, 0.0);
                }
                let mut value = c64::new(0.0, 0.0);
                for m in 0..2 {
                    for n in 0..2 {
                        value += u[m][i].conj() * moments[axis][(m, n)] * u[n][j];
                    }
                }
                value
            })
        });
        let mut max_gram_error = 0.0_f64;
        let mut max_split_error = 0.0_f64;
        for operators in [&moments, &rotated] {
            let (g, principal, _) = projected_doublet(&h, operators).unwrap();
            for (actual, expected) in principal.iter().zip(g_axes) {
                assert!((actual - expected).abs() < 2.0e-12);
            }
            for i in 0..3 {
                for j in 0..3 {
                    let gram: f64 = (0..3).map(|k| g[i][k] * g[j][k]).sum();
                    let expected = if i == j { g_axes[i].powi(2) } else { 0.0 };
                    max_gram_error = max_gram_error.max((gram - expected).abs());
                }
            }
            for direction in [[1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.36, 0.48, 0.8]] {
                let field = 0.01;
                let finite = Mat::from_fn(4, 4, |i, j| {
                    let mut value = h[(i, j)];
                    for axis in 0..3 {
                        value += operators[axis][(i, j)] * (field * direction[axis]);
                    }
                    value
                });
                let levels = generalized_hermitian_eigen(&finite, &identity(4)).unwrap().values;
                let splitting = (levels[1] - levels[0]) / (field * BOHR_MAGNETON_AU);
                let expected = (0..3).map(|i| (g_axes[i] * direction[i]).powi(2)).sum::<f64>().sqrt();
                max_split_error = max_split_error.max((splitting - expected).abs());
            }
        }
        assert!(max_gram_error < 1.0e-12, "Gram error {max_gram_error:e}");
        assert!(max_split_error < 1.0e-12, "Zeeman splitting error {max_split_error:e}");
        println!("Kramers g Gram error {max_gram_error:.3e}; finite-field error {max_split_error:.3e}");
    }

    #[test]
    fn electron_and_hole_pi_doublets_match_angular_momentum_and_finite_field_splittings() {
        for hole in [false, true] {
            let (h, moments) = pi_model(hole);
            let (g, principal, gap) = projected_doublet(&h, &moments).expect("isolated pair");
            let expected = if hole {
                ELECTRON_G_FACTOR + 2.0
            } else {
                ELECTRON_G_FACTOR - 2.0
            };
            assert!((principal[2] - expected).abs() < 1.0e-10);
            assert!(principal[0].abs() < 1.0e-10 && principal[1].abs() < 1.0e-10);
            assert!((gap - 0.01).abs() < 1.0e-12);
            for axis in 0..3 {
                let b = 1.0e-5;
                let mut field_h = h.clone();
                for i in 0..h.nrows() {
                    for j in 0..h.ncols() {
                        field_h[(i, j)] += moments[axis][(i, j)] * b;
                    }
                }
                let eig = generalized_hermitian_eigen(&field_h, &identity(h.nrows()))
                    .expect("finite field");
                let finite = (eig.values[1] - eig.values[0]) / (BOHR_MAGNETON_AU * b);
                let predicted = g[axis].iter().map(|v| v * v).sum::<f64>().sqrt();
                assert!(
                    (finite - predicted).abs() < 1.0e-7,
                    "hole={hole} axis={axis}: {finite} vs {predicted}"
                );
            }
        }
    }
}
