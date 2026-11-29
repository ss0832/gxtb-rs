// This file is part of gxtb-rs.
//! Geometry derivatives of the length-gauge property integrals about a FIXED
//! origin — `∂⟨μ|(r−O)^p|ν⟩/∂R`, `∂⟨μ|(r−O)_b(r−O)_c|ν⟩/∂R` and
//! `∂L_b/∂R` — as explicit AO matrices per Cartesian coordinate, with the
//! q-vSZP coefficient response folded in (theory §27.3).
//!
//! Two channels per shell pair, exactly as every other integral derivative
//! of the crate carries them:
//!
//! * the POSITION channels of the two centres (`d_center_a`, `d_center_b` of
//!   [`crate::formula::moment_grad_cgto_multi`] for a moment;
//!   `h_ab`, `h_bb` of [`crate::formula::overlap::moment_block_second_derivatives`]
//!   for the angular momentum, whose integrand already carries one `∂/∂B`);
//!   the ORIGIN channel is never read, because `O` is a fixed point;
//! * the COEFFICIENT channels: the four `(side, dq | dcn)` substituted
//!   blocks scaled by `crate::integrals::response_scalar_dq` /
//!   `crate::integrals::response_scalar_dcn`, dense over the coordinates
//!   (an EEQ charge and a coordination number move with every atom).
//!
//! The angular momentum follows [`crate::magnetic::giao::moment_velocity_matrices`]
//! sign for sign: `⟨μ|(r−O)_β ∂_γ|ν⟩ = −∂⟨μ|(r−O)_β|ν⟩/∂B_γ`, so
//! `∂L_α/∂A_a = −ε_αβγ h_ab^{(β)}[a][γ]` and `∂L_α/∂B_a = −ε_αβγ h_bb^{(β)}[a][γ]`.
//!
//! Gated by Richardson-arbitrated central differences of the base matrices
//! (`crate::response::dipole::ao_moment_matrices`,
//! `second_moment_matrices`, [`crate::magnetic::giao::angular_momentum_matrices`])
//! along a nuclear coordinate on water, every matrix element.

use crate::error::Result;
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::formula::overlap::moment_block_second_derivatives;
use crate::formula::{moment_cgto_multi, moment_grad_cgto_multi};
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, ShellBasis};
use crate::magnetic::giao::{DIPOLE_POWERS, SECOND_POWERS, levi_civita};
use crate::matrix::Matrix;

fn ao_count(shells: &[ShellBasis]) -> usize {
    shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0)
}

fn scatter_add(
    target: &mut Matrix,
    block: &Matrix,
    row_offset: usize,
    col_offset: usize,
    scale: f64,
) {
    for r in 0..block.nrows() {
        for c in 0..block.ncols() {
            target[(row_offset + r, col_offset + c)] += scale * block[(r, c)];
        }
    }
}

/// The four q-vSZP coefficient substitutions of one shell pair that are
/// non-zero: `(left coefficients, right coefficients, side, is_dq)`.
fn coefficient_substitutions<'s>(
    left: &'s ShellBasis,
    right: &'s ShellBasis,
    options: &GeneratedScfOptions,
) -> Vec<(&'s [f64], &'s [f64], &'s ShellBasis, bool)> {
    let have_dq = options.initial_charge_derivatives.is_some();
    let mut sets = Vec::with_capacity(4);
    if have_dq && left.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        sets.push((
            &left.response.dcoeff_dq[..],
            &right.coefficients[..],
            left,
            true,
        ));
    }
    if left.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        sets.push((
            &left.response.dcoeff_dcn[..],
            &right.coefficients[..],
            left,
            false,
        ));
    }
    if have_dq && right.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        sets.push((
            &left.coefficients[..],
            &right.response.dcoeff_dq[..],
            right,
            true,
        ));
    }
    if right.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        sets.push((
            &left.coefficients[..],
            &right.response.dcoeff_dcn[..],
            right,
            false,
        ));
    }
    sets
}

/// `s_{moved,axis}` of one substitution: the EEQ-charge or basis-CN driver.
fn substitution_scalar(
    shell: &ShellBasis,
    is_dq: bool,
    moved: usize,
    axis: usize,
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
) -> f64 {
    if is_dq {
        crate::integrals::response_scalar_dq(shell, moved, axis, options)
    } else {
        crate::integrals::response_scalar_dcn(shell, moved, axis, basis_cn_derivatives)
    }
}

/// Ket-only AO overlap derivative `<chi_mu | d chi_nu/dR>`, including
/// centre motion and the q-vSZP charge/CN coefficient chains. Its transpose
/// is the bra derivative; their sum is the full overlap derivative.
/// The half derivative is essential to the VCD wavefunction connection:
/// replacing it with half the symmetric overlap derivative loses its
/// antisymmetric part, even though both give the same normalization.
pub(crate) fn overlap_ket_geometry_derivatives(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
) -> Result<Vec<Matrix>> {
    let shells = &potential.shells;
    let nat = potential.molecule.len();
    let nao = ao_count(shells);
    let mut out = vec![Matrix::zeros(nao, nao); 3 * nat];
    let powers = [[0, 0, 0]];
    for left in shells {
        let lf = left.cartesian_functions(&left.coefficients);
        for right in shells {
            let rf = right.cartesian_functions(&right.coefficients);
            let mut blocks = vec![Matrix::zeros(lf.len(), rf.len()); 3];
            for (row, l) in lf.iter().enumerate() {
                for (col, r) in rf.iter().enumerate() {
                    let batch = moment_grad_cgto_multi(l, r, [0.0; 3], &powers)?;
                    for axis in 0..3 {
                        blocks[axis][(row, col)] = batch.d_center_b[0][axis];
                    }
                }
            }
            for axis in 0..3 {
                let block = spherical_overlap_from_cartesian(
                    &blocks[axis],
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                scatter_add(
                    &mut out[3 * right.atom_index + axis],
                    &block,
                    left.ao_offset,
                    right.ao_offset,
                    1.0,
                );
            }
            for is_dq in [true, false] {
                if is_dq && options.initial_charge_derivatives.is_none() {
                    continue;
                }
                let coeff = if is_dq {
                    &right.response.dcoeff_dq
                } else {
                    &right.response.dcoeff_dcn
                };
                if coeff.iter().all(|v| *v == 0.0) {
                    continue;
                }
                let sub = right.cartesian_functions(coeff);
                let mut cart = Matrix::zeros(lf.len(), rf.len());
                for (row, l) in lf.iter().enumerate() {
                    for (col, r) in sub.iter().enumerate() {
                        let mut value = [0.0];
                        moment_cgto_multi(l, r, [0.0; 3], &powers, &mut value)?;
                        cart[(row, col)] = value[0];
                    }
                }
                let block = spherical_overlap_from_cartesian(
                    &cart,
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                for moved in 0..nat {
                    for axis in 0..3 {
                        let scale = substitution_scalar(
                            right,
                            is_dq,
                            moved,
                            axis,
                            options,
                            basis_cn_derivatives,
                        );
                        scatter_add(
                            &mut out[3 * moved + axis],
                            &block,
                            left.ao_offset,
                            right.ao_offset,
                            scale,
                        );
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `⟨μ|(r−O)_b (r−O)_c|ν⟩` about the GLOBAL origin `O`, indexed `[b][c]`
/// (symmetric in `b ↔ c` and in `μ ↔ ν`). The Cartesian second moments the
/// traceless quadrupole `q_bc = ½(3 M_bc − δ_bc Σ_d M_dd)` is built from.
///
/// # Errors
/// A primitive the moment formulas refuse.
pub(crate) fn second_moment_matrices(
    potential: &GeneratedSccPotential,
    origin: [f64; 3],
) -> Result<[[Matrix; 3]; 3]> {
    let shells = &potential.shells;
    let n = ao_count(shells);
    let mut out: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
    let mut values = vec![0.0; SECOND_POWERS.len()];
    for left in shells {
        let left_functions = left.cartesian_functions(&left.coefficients);
        for right in shells {
            let right_functions = right.cartesian_functions(&right.coefficients);
            let mut cartesian: Vec<Matrix> = (0..SECOND_POWERS.len())
                .map(|_| Matrix::zeros(left_functions.len(), right_functions.len()))
                .collect();
            for (row, lf) in left_functions.iter().enumerate() {
                for (col, rf) in right_functions.iter().enumerate() {
                    moment_cgto_multi(lf, rf, origin, &SECOND_POWERS, &mut values)?;
                    for (index, &value) in values.iter().enumerate() {
                        cartesian[index][(row, col)] = value;
                    }
                }
            }
            for (index, &(b, c)) in SECOND_POWER_AXES.iter().enumerate() {
                let spherical = spherical_overlap_from_cartesian(
                    &cartesian[index],
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                scatter_add(
                    &mut out[b][c],
                    &spherical,
                    left.ao_offset,
                    right.ao_offset,
                    1.0,
                );
                if b != c {
                    scatter_add(
                        &mut out[c][b],
                        &spherical,
                        left.ao_offset,
                        right.ao_offset,
                        1.0,
                    );
                }
            }
        }
    }
    Ok(out)
}

/// The traceless quadrupole operator `q_bc = ½(3 M_bc − δ_bc Σ_d M_dd)` about
/// the GLOBAL origin `O`, indexed `[b][c]` — `−Θ_bc` per electron in
/// Barron's convention (`μ = −r`), so that `A_{a,bc} = −4 Σ_ai (q_bc)_ai Z_a,ai`
/// (theory §27.1). Built from [`second_moment_matrices`].
///
/// # Errors
/// As [`second_moment_matrices`].
pub(crate) fn traceless_quadrupole_matrices(
    potential: &GeneratedSccPotential,
    origin: [f64; 3],
) -> Result<[[Matrix; 3]; 3]> {
    let m = second_moment_matrices(potential, origin)?;
    traceless_from_second_moments(&m)
}

/// `q_bc = ½(3 M_bc − δ_bc Σ_d M_dd)` from second-moment matrices (or their
/// derivatives — the map is linear).
///
/// # Errors
/// A shape mismatch between the six blocks.
pub(crate) fn traceless_from_second_moments(m: &[[Matrix; 3]; 3]) -> Result<[[Matrix; 3]; 3]> {
    let mut trace = m[0][0].clone();
    trace.add_assign(&m[1][1])?;
    trace.add_assign(&m[2][2])?;
    let mut out: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(0, 0)));
    for b in 0..3 {
        for c in 0..3 {
            let mut q = m[b][c].scaled(1.5);
            if b == c {
                q.add_scaled_assign(&trace, -0.5)?;
            }
            out[b][c] = q;
        }
    }
    Ok(out)
}

/// The six derivative blocks of [`moment_geometry_derivatives`] with the
/// `SECOND_POWERS` family, re-indexed `[b][c]` (both orders filled).
pub(crate) fn second_moment_blocks_from_powers(blocks: &[Matrix]) -> [[Matrix; 3]; 3] {
    let n = blocks.first().map(|m| m.nrows()).unwrap_or(0);
    let mut out: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
    for (index, &(b, c)) in SECOND_POWER_AXES.iter().enumerate() {
        out[b][c] = blocks[index].clone();
        if b != c {
            out[c][b] = blocks[index].clone();
        }
    }
    out
}

/// The `(b, c)` axes of each [`SECOND_POWERS`] entry `e_b + e_c`, in its
/// order `(xx, xy, xz, yy, yz, zz)` — a table, so that no power outside the
/// family can reach a read-out (the former decoder guarded that with a
/// `debug_assert` only, i.e. not at all in a release build);
/// `the_second_power_axes_are_the_powers` pins the two tables together.
pub(crate) const SECOND_POWER_AXES: [(usize, usize); 6] =
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// `∂⟨μ|(r−O)^{p}|ν⟩/∂R_κ` for every Cartesian coordinate `κ = 3·atom + axis`
/// and every power `p` of `powers`, about the FIXED origin `O`, WITH the
/// q-vSZP coefficient response. Indexed `[coordinate][power]`.
///
/// `options` must carry `initial_charge_derivatives` and
/// `basis_cn_derivatives` the basis-CN drivers — both from
/// [`crate::hessian::fock_geometry::qvszp_moment_response_drivers`].
///
/// # Errors
/// A primitive the moment formulas refuse; a Cartesian block the spherical
/// transform refuses.
pub(crate) fn moment_geometry_derivatives(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
    origin: [f64; 3],
    powers: &[[usize; 3]],
) -> Result<Vec<Vec<Matrix>>> {
    let shells = &potential.shells;
    let nat = potential.molecule.len();
    let nao = ao_count(shells);
    let np = powers.len();
    let mut out: Vec<Vec<Matrix>> = (0..3 * nat)
        .map(|_| (0..np).map(|_| Matrix::zeros(nao, nao)).collect())
        .collect();
    let mut values = vec![0.0; np];
    for left in shells {
        let left_functions = left.cartesian_functions(&left.coefficients);
        for right in shells {
            let right_functions = right.cartesian_functions(&right.coefficients);
            let (rows, cols) = (left_functions.len(), right_functions.len());
            // Position channels: [axis][power] for centre A and centre B.
            let mut cart_a: Vec<Vec<Matrix>> = (0..3)
                .map(|_| (0..np).map(|_| Matrix::zeros(rows, cols)).collect())
                .collect();
            let mut cart_b = cart_a.clone();
            for (row, lf) in left_functions.iter().enumerate() {
                for (col, rf) in right_functions.iter().enumerate() {
                    let batch = moment_grad_cgto_multi(lf, rf, origin, powers)?;
                    for p in 0..np {
                        for axis in 0..3 {
                            cart_a[axis][p][(row, col)] = batch.d_center_a[p][axis];
                            cart_b[axis][p][(row, col)] = batch.d_center_b[p][axis];
                        }
                    }
                }
            }
            for axis in 0..3 {
                for p in 0..np {
                    let block_a = spherical_overlap_from_cartesian(
                        &cart_a[axis][p],
                        left.angular_momentum,
                        right.angular_momentum,
                    )?;
                    scatter_add(
                        &mut out[3 * left.atom_index + axis][p],
                        &block_a,
                        left.ao_offset,
                        right.ao_offset,
                        1.0,
                    );
                    let block_b = spherical_overlap_from_cartesian(
                        &cart_b[axis][p],
                        left.angular_momentum,
                        right.angular_momentum,
                    )?;
                    scatter_add(
                        &mut out[3 * right.atom_index + axis][p],
                        &block_b,
                        left.ao_offset,
                        right.ao_offset,
                        1.0,
                    );
                }
            }
            // Coefficient channels.
            for (left_coefficients, right_coefficients, shell, is_dq) in
                coefficient_substitutions(left, right, options)
            {
                let lf_sub = left.cartesian_functions(left_coefficients);
                let rf_sub = right.cartesian_functions(right_coefficients);
                let mut cart: Vec<Matrix> = (0..np).map(|_| Matrix::zeros(rows, cols)).collect();
                for (row, lf) in lf_sub.iter().enumerate() {
                    for (col, rf) in rf_sub.iter().enumerate() {
                        moment_cgto_multi(lf, rf, origin, powers, &mut values)?;
                        for (p, &value) in values.iter().enumerate() {
                            cart[p][(row, col)] = value;
                        }
                    }
                }
                let spherical: Vec<Matrix> = cart
                    .iter()
                    .map(|block| {
                        spherical_overlap_from_cartesian(
                            block,
                            left.angular_momentum,
                            right.angular_momentum,
                        )
                    })
                    .collect::<Result<_>>()?;
                for moved in 0..nat {
                    for axis in 0..3 {
                        let scale = substitution_scalar(
                            shell,
                            is_dq,
                            moved,
                            axis,
                            options,
                            basis_cn_derivatives,
                        );
                        if scale == 0.0 {
                            continue;
                        }
                        for p in 0..np {
                            scatter_add(
                                &mut out[3 * moved + axis][p],
                                &spherical[p],
                                left.ao_offset,
                                right.ao_offset,
                                scale,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `∂L_α/∂R_κ` for every Cartesian coordinate, `L_α = ε_αβγ ⟨μ|(r−O)_β ∂_γ|ν⟩`
/// about the FIXED origin `O` in the real antisymmetric convention of
/// [`crate::magnetic::giao::angular_momentum_matrices`], WITH the q-vSZP
/// coefficient response. Indexed `[coordinate][α]`.
///
/// # Errors
/// As [`moment_geometry_derivatives`].
pub(crate) fn angular_momentum_geometry_derivatives(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
    origin: [f64; 3],
) -> Result<Vec<[Matrix; 3]>> {
    let shells = &potential.shells;
    let nat = potential.molecule.len();
    let nao = ao_count(shells);
    let mut out: Vec<[Matrix; 3]> = (0..3 * nat)
        .map(|_| std::array::from_fn(|_| Matrix::zeros(nao, nao)))
        .collect();
    for left in shells {
        let left_functions = left.cartesian_functions(&left.coefficients);
        for right in shells {
            let right_functions = right.cartesian_functions(&right.coefficients);
            let (rows, cols) = (left_functions.len(), right_functions.len());
            // Position channels: [axis][alpha].
            let mut cart_a: [[Matrix; 3]; 3] =
                std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(rows, cols)));
            let mut cart_b: [[Matrix; 3]; 3] =
                std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(rows, cols)));
            for (row, lf) in left_functions.iter().enumerate() {
                for (col, rf) in right_functions.iter().enumerate() {
                    for (beta, power) in DIPOLE_POWERS.iter().enumerate() {
                        let second = moment_block_second_derivatives(lf, rf, origin, *power)?;
                        for alpha in 0..3 {
                            for gamma in 0..3 {
                                let eps = levi_civita(alpha, beta, gamma);
                                if eps == 0.0 {
                                    continue;
                                }
                                for axis in 0..3 {
                                    cart_a[axis][alpha][(row, col)] -=
                                        eps * second.h_ab[axis][gamma];
                                    cart_b[axis][alpha][(row, col)] -=
                                        eps * second.h_bb[axis][gamma];
                                }
                            }
                        }
                    }
                }
            }
            for axis in 0..3 {
                for alpha in 0..3 {
                    let block_a = spherical_overlap_from_cartesian(
                        &cart_a[axis][alpha],
                        left.angular_momentum,
                        right.angular_momentum,
                    )?;
                    scatter_add(
                        &mut out[3 * left.atom_index + axis][alpha],
                        &block_a,
                        left.ao_offset,
                        right.ao_offset,
                        1.0,
                    );
                    let block_b = spherical_overlap_from_cartesian(
                        &cart_b[axis][alpha],
                        left.angular_momentum,
                        right.angular_momentum,
                    )?;
                    scatter_add(
                        &mut out[3 * right.atom_index + axis][alpha],
                        &block_b,
                        left.ao_offset,
                        right.ao_offset,
                        1.0,
                    );
                }
            }
            // Coefficient channels: the substituted L block itself.
            for (left_coefficients, right_coefficients, shell, is_dq) in
                coefficient_substitutions(left, right, options)
            {
                let lf_sub = left.cartesian_functions(left_coefficients);
                let rf_sub = right.cartesian_functions(right_coefficients);
                let mut cart: [Matrix; 3] = std::array::from_fn(|_| Matrix::zeros(rows, cols));
                for (row, lf) in lf_sub.iter().enumerate() {
                    for (col, rf) in rf_sub.iter().enumerate() {
                        let batch = moment_grad_cgto_multi(lf, rf, origin, &DIPOLE_POWERS)?;
                        for alpha in 0..3 {
                            let mut value = 0.0;
                            for beta in 0..3 {
                                for gamma in 0..3 {
                                    let eps = levi_civita(alpha, beta, gamma);
                                    if eps != 0.0 {
                                        value -= eps * batch.d_center_b[beta][gamma];
                                    }
                                }
                            }
                            cart[alpha][(row, col)] = value;
                        }
                    }
                }
                let spherical: Vec<Matrix> = cart
                    .iter()
                    .map(|block| {
                        spherical_overlap_from_cartesian(
                            block,
                            left.angular_momentum,
                            right.angular_momentum,
                        )
                    })
                    .collect::<Result<_>>()?;
                for moved in 0..nat {
                    for axis in 0..3 {
                        let scale = substitution_scalar(
                            shell,
                            is_dq,
                            moved,
                            axis,
                            options,
                            basis_cn_derivatives,
                        );
                        if scale == 0.0 {
                            continue;
                        }
                        for alpha in 0..3 {
                            scatter_add(
                                &mut out[3 * moved + axis][alpha],
                                &spherical[alpha],
                                left.ao_offset,
                                right.ao_offset,
                                scale,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::magnetic::giao::{MomentOrigin, angular_momentum_matrices};
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::response::dipole::ao_moment_matrices;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// The axis table IS the power table, entry for entry: `e_b + e_c`
    /// reproduces every [`SECOND_POWERS`] entry in order, `b ≤ c`.
    #[test]
    fn the_second_power_axes_are_the_powers() {
        assert_eq!(SECOND_POWER_AXES.len(), SECOND_POWERS.len());
        for (index, &(b, c)) in SECOND_POWER_AXES.iter().enumerate() {
            let mut power = [0usize; 3];
            power[b] += 1;
            power[c] += 1;
            assert_eq!(power, SECOND_POWERS[index], "entry {index}");
            assert!(b <= c, "entry {index}: ({b}, {c}) is not ordered");
        }
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.2217],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.4309, -0.8867],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.4309, -0.8867],
                },
            ],
            0,
        )
        .expect("water")
    }

    fn displaced(molecule: &Molecule, coordinate: usize, step: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += step;
        Molecule::new(atoms, molecule.total_charge()).expect("displaced")
    }

    /// One Richardson gate: every element of `analytic` against the central
    /// differences of `f(step)` (the base matrix at the displaced geometry),
    /// per element, with the ratio window on the elements above the floor.
    fn gate_matrix(name: &str, analytic: &Matrix, f: &dyn Fn(f64) -> Matrix, h: f64) {
        let scale = (0..analytic.nrows())
            .flat_map(|r| (0..analytic.ncols()).map(move |c| (r, c)))
            .fold(0.0_f64, |m, (r, c)| m.max(analytic[(r, c)].abs()));
        assert!(
            scale > 1e-6,
            "{name}: vacuous derivative (scale {scale:.3e})"
        );
        let mut worst = 0.0_f64;
        let mut windowed = 0usize;
        // The six displaced matrices, shared by every element.
        let steps = [h, -h, 0.5 * h, -0.5 * h, 0.25 * h, -0.25 * h];
        let samples: Vec<Matrix> = steps.iter().map(|&s| f(s)).collect();
        for r in 0..analytic.nrows() {
            for c in 0..analytic.ncols() {
                let t: Vec<f64> = samples.iter().map(|m| m[(r, c)]).collect();
                let d_h = (t[0] - t[1]) / (2.0 * h);
                let d_h2 = (t[2] - t[3]) / h;
                let d_h4 = (t[4] - t[5]) / (0.5 * h);
                let richardson = (4.0 * d_h2 - d_h) / 3.0;
                let ratio = (d_h - d_h2) / (d_h2 - d_h4);
                assert!(
                    richardson.is_finite(),
                    "{name} ({r},{c}): non-finite difference"
                );
                let gap = (richardson - analytic[(r, c)]).abs();
                worst = worst.max(gap);
                // The ratio is arbitrated where the h^2 term is RESOLVED: an
                // element linear in the coordinate (a diagonal moment of the
                // moved atom) has d_h = d_h2 = d_h4 and a 0/0 ratio, and one whose
                // curvature sits at the SCF noise has a random one; both are gated
                // on their gap alone.
                // At h = 1e-2 bohr the h^2 term of a smooth element is ~3e-6 |f''' |
                // while the differences carry ~1e-8 |f| of SCF noise: an element
                // with |f'''/f| >= 0.1 has a ratio resolved to better than 10 %.
                let resolvable = (d_h2 - d_h4).abs() >= 3e-7 * analytic[(r, c)].abs();
                if analytic[(r, c)].abs() > 1e-2 * scale && resolvable {
                    windowed += 1;
                    assert!(
                        (3.5..=4.5).contains(&ratio),
                        "{name} ({r},{c}): Richardson ratio {ratio:.3} outside [3.5, 4.5] \
                         (analytic {:+.6e}, FD {richardson:+.6e})",
                        analytic[(r, c)]
                    );
                }
                assert!(
                    gap <= 1e-7 * scale,
                    "{name} ({r},{c}): analytic {:+.10e} vs Richardson {richardson:+.10e} (gap \
                     {gap:.3e}, scale {scale:.3e})",
                    analytic[(r, c)]
                );
            }
        }
        assert!(windowed > 0, "{name}: no element above the window floor");
        println!("{name}: worst gap {worst:.3e} on scale {scale:.3e}, {windowed} windowed");
    }

    /// GATE: the three derivative families against Richardson differences of
    /// the base matrices along one nuclear coordinate of water (an H moves
    /// along y: it moves the H centre, the O–H overlap, the EEQ charges and
    /// the coordination numbers of all three atoms — every channel), at a
    /// fixed off-centre origin so the origin channel would show if it were
    /// (wrongly) read.
    #[test]
    fn the_integral_derivatives_match_richardson_differences_of_the_base_matrices() {
        let calc = calculator();
        let molecule = water();
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-13;
        options.scf.density_tolerance = 1.0e-11;
        let origin = [0.3, -0.2, 0.5];
        let coordinate = 4; // atom 1 (H), y
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let (options_local, cn) = crate::hessian::fock_geometry::qvszp_moment_response_drivers(
            &calc, &molecule, &options,
        )
        .expect("drivers");
        let potential = &generated.scc_potential;
        let dmom =
            moment_geometry_derivatives(potential, &options_local, &cn, origin, &DIPOLE_POWERS)
                .expect("moments");
        let dsec =
            moment_geometry_derivatives(potential, &options_local, &cn, origin, &SECOND_POWERS)
                .expect("second moments");
        let dang = angular_momentum_geometry_derivatives(potential, &options_local, &cn, origin)
            .expect("angular momentum");
        let h = 1.0e-2;
        let base_moment = |step: f64, b: usize| -> Matrix {
            let state = calc
                .generate_scf_state(&displaced(&molecule, coordinate, step), options.clone())
                .expect("SCF");
            let m = ao_moment_matrices(&state.scc_potential, origin).expect("moments");
            m[b].clone()
        };
        for b in 0..3 {
            gate_matrix(
                &format!("d r_{b}"),
                &dmom[coordinate][b],
                &|s| base_moment(s, b),
                h,
            );
        }
        let base_second = |step: f64, index: usize| -> Matrix {
            let state = calc
                .generate_scf_state(&displaced(&molecule, coordinate, step), options.clone())
                .expect("SCF");
            let m = second_moment_matrices(&state.scc_potential, origin).expect("second");
            let (b, c) = SECOND_POWER_AXES[index];
            m[b][c].clone()
        };
        for index in 0..SECOND_POWERS.len() {
            gate_matrix(
                &format!("d M_{:?}", SECOND_POWERS[index]),
                &dsec[coordinate][index],
                &|s| base_second(s, index),
                h,
            );
        }
        let base_angular = |step: f64, alpha: usize| -> Matrix {
            let state = calc
                .generate_scf_state(&displaced(&molecule, coordinate, step), options.clone())
                .expect("SCF");
            let l = angular_momentum_matrices(&state.scc_potential, MomentOrigin::Global(origin))
                .expect("L");
            l[alpha].clone()
        };
        for alpha in 0..3 {
            gate_matrix(
                &format!("d L_{alpha}"),
                &dang[coordinate][alpha],
                &|s| base_angular(s, alpha),
                h,
            );
        }
        // The base second moments are symmetric in b <-> c and in mu <-> nu,
        // and their derivatives inherit both.
        for index in 0..SECOND_POWERS.len() {
            let m = &dsec[coordinate][index];
            for r in 0..m.nrows() {
                for c in 0..m.ncols() {
                    assert!(
                        (m[(r, c)] - m[(c, r)]).abs() <= 1e-12,
                        "second-moment derivative not symmetric"
                    );
                }
            }
        }
        // The angular-momentum derivative stays antisymmetric.
        for alpha in 0..3 {
            let l = &dang[coordinate][alpha];
            for r in 0..l.nrows() {
                for c in 0..l.ncols() {
                    assert!(
                        (l[(r, c)] + l[(c, r)]).abs() <= 1e-12,
                        "L derivative not antisymmetric"
                    );
                }
            }
        }
    }
}
