// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::error::{GxtbError, Result};
use crate::formula::special::SQRT_PI;
use crate::jet::{LhsOps, Scalar};
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

#[derive(Clone, Debug, PartialEq)]
pub struct CoordinationResult {
    pub values: Vec<f64>,
    pub derivatives: Vec<Vec<[f64; 3]>>,
}

/// Ordered-pair lattice-image sum shared by the periodic branches of every
/// CN builder: `cn_i = Σ_j Σ_T' kernel_ij(|r_i − r_j + T|)` (T' skips the
/// home-cell i=j term; self-images i=j, T≠0 contribute to the VALUE but their
/// position derivative cancels exactly, as it must — both image copies move
/// together). Derivative layout matches the molecular loops:
/// `derivatives[whose_cn][moved_atom][axis]`.
/// `pub(crate)`: also drives the q-vSZP basis CN periodic branch
/// (`integrals::state_generation`).
pub(crate) fn periodic_coordination_sum(
    lattice: &crate::periodic::Lattice,
    molecule: &Molecule,
    cutoff: f64,
    pair_kernel: impl FnMut(usize, usize, f64) -> (f64, f64),
) -> Result<CoordinationResult> {
    periodic_coordination_sum_impl::<true>(lattice, molecule, cutoff, pair_kernel)
}

fn periodic_coordination_sum_impl<const DERIVATIVES: bool>(
    lattice: &crate::periodic::Lattice,
    molecule: &Molecule,
    cutoff: f64,
    mut pair_kernel: impl FnMut(usize, usize, f64) -> (f64, f64),
) -> Result<CoordinationResult> {
    if !cutoff.is_finite() {
        return Err(GxtbError::InvalidInput(
            "periodic coordination numbers require a finite cutoff".to_string(),
        ));
    }
    let images = crate::periodic::lattice_translations_iter(
        lattice,
        cutoff,
        crate::periodic::pair_margin(lattice, molecule.atoms()),
    )?;
    let nat = molecule.len();
    let mut values = vec![0.0; nat];
    let mut derivatives = if DERIVATIVES {
        vec![vec![[0.0; 3]; nat]; nat]
    } else {
        Vec::new()
    };
    for image in images.clone() {
        let t = image.translation;
        for i in 0..nat {
            for j in 0..nat {
                if image.is_home() && i == j {
                    continue;
                }
                let base = molecule.displacement(i, j);
                let delta = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                let (value, dvalue_dr) = pair_kernel(i, j, r);
                values[i] += value;
                if DERIVATIVES {
                    for axis in 0..3 {
                        let component = dvalue_dr * delta[axis] / r;
                        derivatives[i][i][axis] += component;
                        derivatives[i][j][axis] -= component;
                    }
                }
            }
        }
    }
    Ok(CoordinationResult {
        values,
        derivatives,
    })
}

/// Strain derivative `dCN_i/dε_αβ = Σ_{j,T} k′(r) · s_α s_β / r` of the
/// periodic coordination sum — the virial (strain-space) sibling of the
/// geometric `dCN_i/dR` computed in [`periodic_coordination_sum`], and the
/// foundation of the analytic-stress CN chain for every CN-coupled term
/// (repulsion `α(CN)`, D4, EEQ). Returns one symmetric 3×3 tensor per atom.
/// Self-images (`i==j`, `T≠0`) contribute (`s⊗s` is even in `T`), exactly as
/// they do to the CN value. `pair_kernel` is the SAME `(count, dcount/dr)`
/// closure passed to [`periodic_coordination_sum`].
// Building block for the incremental analytic periodic stress (validated by
// `periodic_coordination_strain_derivative_matches_finite_difference`); wired
// into the calculator stress assembly alongside the remaining term virials.
pub(crate) fn periodic_coordination_strain_derivatives(
    lattice: &crate::periodic::Lattice,
    molecule: &Molecule,
    cutoff: f64,
    mut pair_kernel: impl FnMut(usize, usize, f64) -> (f64, f64),
) -> Result<Vec<[[f64; 3]; 3]>> {
    if !cutoff.is_finite() {
        return Err(GxtbError::InvalidInput(
            "periodic coordination strain derivatives require a finite cutoff".to_string(),
        ));
    }
    let images = crate::periodic::lattice_translations_iter(
        lattice,
        cutoff,
        crate::periodic::pair_margin(lattice, molecule.atoms()),
    )?;
    let nat = molecule.len();
    let mut strain = vec![[[0.0; 3]; 3]; nat];
    for image in images.clone() {
        let t = image.translation;
        for i in 0..nat {
            for j in 0..nat {
                if image.is_home() && i == j {
                    continue;
                }
                let base = molecule.displacement(i, j);
                let delta = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                let (_value, dvalue_dr) = pair_kernel(i, j, r);
                let scale = dvalue_dr / r;
                for (a, row) in strain[i].iter_mut().enumerate() {
                    for (b, cell) in row.iter_mut().enumerate() {
                        *cell += scale * delta[a] * delta[b];
                    }
                }
            }
        }
    }
    Ok(strain)
}

/// SECOND strain derivative `d²CN_i/dε_αβ dε_γδ` of the periodic coordination
/// sum (parameter-direction frozen-Fock derivatives) — the order-2 sibling of
/// [`periodic_coordination_strain_derivatives`], and one of the two tables
/// that make a periodic strain Jet seed exact to order 2 rather than order 1
/// (`jet::builder::SeededGeometry::driver_order`).
///
/// Under an affine deformation BOTH the positions and the lattice
/// translations scale, so a pair's separation is `s(ε) = (1 + ε) δ` with `δ`
/// the base separation `r_i − r_j − T` — the linear parts of
/// [`crate::elastic::strained_molecule`] and
/// [`crate::periodic::Lattice::apply_strain`]. From
/// `∂s_α/∂ε_αβ = δ_{αa} δ_b` and `r = |s|`,
///
/// ```text
///   ∂r/∂ε_ab           = δ_a δ_b / r
///   ∂²r/∂ε_ab ∂ε_cd    = δ_ac δ_b δ_d / r − δ_a δ_b δ_c δ_d / r³
///   ∂²CN/∂ε_ab ∂ε_cd   = k″(r) (δ_a δ_b / r)(δ_c δ_d / r)
///                      + k′(r) (δ_ac δ_b δ_d / r − δ_a δ_b δ_c δ_d / r³)
/// ```
///
/// (`δ_ac` the Kronecker symbol, `δ_a` the base separation's `a` component).
/// The image set, the home self-pair skip and the distance window are the
/// value walker's; self-images (`i == j`, `T ≠ 0`) contribute here for the
/// same reason they do at first order. `pair_kernel` returns
/// `(dcount/dr, d²count/dr²)` of the SAME counting function.
///
/// Returns one `[3][3][3][3]` block per atom, indexed `[α][β][γ][δ]`;
/// symmetric under `α↔γ, β↔δ` (the pair swap) by construction.
///
/// # Errors
/// A non-finite cutoff; a failing image enumeration.
pub(crate) fn periodic_coordination_strain_second_derivatives(
    lattice: &crate::periodic::Lattice,
    molecule: &Molecule,
    cutoff: f64,
    mut pair_kernel: impl FnMut(usize, usize, f64) -> (f64, f64),
) -> Result<Vec<[[[[f64; 3]; 3]; 3]; 3]>> {
    if !cutoff.is_finite() {
        return Err(GxtbError::InvalidInput(
            "periodic coordination strain second derivatives require a finite cutoff".to_string(),
        ));
    }
    let images = crate::periodic::lattice_translations_iter(
        lattice,
        cutoff,
        crate::periodic::pair_margin(lattice, molecule.atoms()),
    )?;
    let nat = molecule.len();
    let mut second = vec![[[[[0.0f64; 3]; 3]; 3]; 3]; nat];
    for image in images.clone() {
        let t = image.translation;
        for i in 0..nat {
            for j in 0..nat {
                if image.is_home() && i == j {
                    continue;
                }
                let base = molecule.displacement(i, j);
                let delta = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                let (dvalue_dr, d2value_dr2) = pair_kernel(i, j, r);
                let curvature = d2value_dr2 / (r * r);
                let slope = dvalue_dr / r;
                let cubic = dvalue_dr / (r * r * r);
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            for d in 0..3 {
                                let mut value =
                                    curvature * delta[a] * delta[b] * delta[c] * delta[d];
                                if a == c {
                                    value += slope * delta[b] * delta[d];
                                }
                                value -= cubic * delta[a] * delta[b] * delta[c] * delta[d];
                                second[i][a][b][c][d] += value;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(second)
}

/// MIXED `(R, ε)` cross derivative `∂²CN_i/∂R_{kγ} ∂ε_{αβ}` of the periodic
/// coordination sum (mixed strain-displacement descriptor derivatives) — the third table of the descriptor-leg
/// family, and the one that lifts a MIXED Jet seed's
/// `jet::builder::SeededGeometry::driver_order` from 1 to 2.
///
/// The frame is `jet::seed`'s
/// [`MixedDerivativeFrame::PostStrainCartesian`](crate::response::strain_frame::MixedDerivativeFrame)
/// — `r_k(ε, u) = (1 + ε) r_k⁰ + u_k` with `T(ε) = (1 + ε) T⁰` — so a pair's
/// separation is
///
/// ```text
///   s(ε, u) = (1 + ε) d + (u_i − u_j),      d = r_i⁰ − r_j⁰ + T⁰
/// ```
///
/// which is EXACTLY bilinear in the two amplitudes: `∂²s/∂ε∂u = 0`, and the
/// whole cross derivative comes from the curvature of `r = |s|`:
///
/// ```text
///   ∂r/∂ε_αβ          = s_α d_β / r                    → d_α d_β / r
///   ∂r/∂u_{kγ}        = (δ_{ki} − δ_{kj}) s_γ / r      → (δ_{ki} − δ_{kj}) d_γ / r
///   ∂²r/∂ε_αβ ∂u_{kγ} = (δ_{ki} − δ_{kj}) d_β (δ_{αγ}/r − s_α s_γ / r³)
///   ∂²CN/∂ε_αβ ∂u_{kγ}
///        = Σ_{j,T} (δ_{ki} − δ_{kj}) [ k″(r) d_α d_β d_γ / r²
///                                    + k′(r) d_β (δ_{αγ}/r − d_α d_γ / r³) ]
/// ```
///
/// Note `d_β` and NOT `s_β`: the strain tangent is `∂s_α/∂ε_αβ = δ_{α·} d_β`
/// with the BASE separation's `β` component, a constant of the pair — reading
/// `s_β` there is the standard slip and would leave the table wrong only at
/// second order, where no first-order gate sees it.
///
/// The `(δ_{ki} − δ_{kj})` factor is the same `+i / −j` accumulation
/// [`periodic_coordination_sum`] uses for the Cartesian first derivative, so
/// SELF-IMAGE pairs (`i == j`, `T ≠ 0`) contribute exactly ZERO here — both
/// endpoints of a self-image move together under a Cartesian displacement —
/// while they DO contribute to the value, to `∂CN/∂ε` and to `∂²CN/∂ε∂ε`.
/// That asymmetry between the strain and Cartesian legs is the physics of a
/// periodic descriptor, not an omission.
///
/// Image set, home self-pair skip and distance window are the value walker's.
/// `pair_kernel` returns `(dcount/dr, d²count/dr²)` of the SAME counting
/// function — the signature of
/// [`periodic_coordination_strain_second_derivatives`], not of the value
/// walker.
///
/// Returns `[atom][3·nat][α][β]` (the Cartesian index flattened as
/// `3·moved + axis`, the Hessian row order).
///
/// # Errors
/// A non-finite cutoff; a failing image enumeration.
pub(crate) fn periodic_coordination_mixed_strain_derivatives(
    lattice: &crate::periodic::Lattice,
    molecule: &Molecule,
    cutoff: f64,
    mut pair_kernel: impl FnMut(usize, usize, f64) -> (f64, f64),
) -> Result<Vec<Vec<[[f64; 3]; 3]>>> {
    if !cutoff.is_finite() {
        return Err(GxtbError::InvalidInput(
            "periodic coordination mixed strain derivatives require a finite cutoff".to_string(),
        ));
    }
    let images = crate::periodic::lattice_translations_iter(
        lattice,
        cutoff,
        crate::periodic::pair_margin(lattice, molecule.atoms()),
    )?;
    let nat = molecule.len();
    let mut cross = vec![vec![[[0.0f64; 3]; 3]; 3 * nat]; nat];
    for image in images.clone() {
        let t = image.translation;
        for i in 0..nat {
            for j in 0..nat {
                if image.is_home() && i == j {
                    continue;
                }
                let base = molecule.displacement(i, j);
                let delta = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
                let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                if r <= 1.0e-12 || r > cutoff {
                    continue;
                }
                let (dvalue_dr, d2value_dr2) = pair_kernel(i, j, r);
                let curvature = d2value_dr2 / (r * r);
                let slope = dvalue_dr / r;
                let cubic = dvalue_dr / (r * r * r);
                for alpha in 0..3 {
                    for beta in 0..3 {
                        for gamma in 0..3 {
                            let mut value = curvature * delta[alpha] * delta[beta] * delta[gamma];
                            if alpha == gamma {
                                value += slope * delta[beta];
                            }
                            value -= cubic * delta[alpha] * delta[beta] * delta[gamma];
                            cross[i][3 * i + gamma][alpha][beta] += value;
                            cross[i][3 * j + gamma][alpha][beta] -= value;
                        }
                    }
                }
            }
        }
    }
    Ok(cross)
}

/// Cartesian SECOND derivative `d²CN_atom/dR_a dR_b` of one atom's periodic
/// coordination number — the Hessian sibling of [`periodic_coordination_sum`]
/// for a single target atom (the periodic Γ Hessian `cn_second` foundation). Walks the SAME image
/// set / home-skip / distance-window convention as the value walker; only the
/// `i == atom` rows of the ordered-pair sum carry `CN_atom`. SELF-IMAGE pairs
/// (`j == atom`, `T ≠ 0`) contribute to the CN VALUE but both endpoints move
/// together, so their first AND second position derivatives vanish — they are
/// skipped here, exactly as their first derivative cancels in
/// [`periodic_coordination_sum`]. Each surviving `(atom, j, T)` image pair
/// adds the standard radial pair block via the SHARED molecular helpers
/// (`crate::hessian::analytic::{pair_hessian_block, add_pair_hessian}`) with
/// the image-shifted `delta`. `pair_kernel(j, r) -> (dcount/dr, d²count/dr²)`
/// supplies the radial derivatives of the SAME counting function the value
/// walker uses.
pub(crate) fn periodic_coordination_atom_hessian_sum(
    lattice: &crate::periodic::Lattice,
    molecule: &Molecule,
    cutoff: f64,
    atom: usize,
    mut pair_kernel: impl FnMut(usize, f64) -> (f64, f64),
    hessian: &mut crate::matrix::Matrix,
) -> Result<()> {
    if !cutoff.is_finite() {
        return Err(GxtbError::InvalidInput(
            "periodic coordination atom Hessians require a finite cutoff".to_string(),
        ));
    }
    let images = crate::periodic::lattice_translations_iter(
        lattice,
        cutoff,
        crate::periodic::pair_margin(lattice, molecule.atoms()),
    )?;
    let nat = molecule.len();
    for image in images.clone() {
        let t = image.translation;
        for j in 0..nat {
            // Self-pairs: home is outside the value sum; non-home self-images
            // are derivative-null (see the doc above).
            if j == atom {
                continue;
            }
            let base = molecule.displacement(atom, j);
            let delta = [base[0] + t[0], base[1] + t[1], base[2] + t[2]];
            let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            if r <= 1.0e-12 || r > cutoff {
                continue;
            }
            let (de_dr, d2e_dr2) = pair_kernel(j, r);
            // The pair block is identical for every image T because
            // d(delta)/dR_atom = +1 and d(delta)/dR_j = −1 independent of T.
            let block = crate::hessian::analytic::pair_hessian_block(delta, de_dr, d2e_dr2);
            crate::hessian::analytic::add_pair_hessian(hessian, atom, j, block);
        }
    }
    Ok(())
}

pub fn coordination_numbers(
    parameters: &ParameterStore,
    molecule: &Molecule,
    steepness: f64,
) -> Result<CoordinationResult> {
    coordination_numbers_with_cutoff(parameters, molecule, steepness, f64::INFINITY)
}

pub fn coordination_numbers_with_cutoff(
    parameters: &ParameterStore,
    molecule: &Molecule,
    steepness: f64,
    cutoff: f64,
) -> Result<CoordinationResult> {
    let nat = molecule.len();
    let view = parameters.gxtb();

    if let Some(cell) = molecule.cell() {
        let mut rcov = Vec::with_capacity(nat);
        for atom in molecule.atoms() {
            let z = atom.atomic_number;
            rcov.push(required_positive_radius(z, view.cn_rcov(z)?)?);
        }
        return periodic_coordination_sum(cell, molecule, cutoff, |i, j, r| {
            let threshold = coordination_threshold(rcov[i], rcov[j]);
            (
                logistic_coordination(r, threshold, steepness),
                logistic_coordination_radial_derivative(r, threshold, steepness),
            )
        });
    }

    let mut values = vec![0.0; nat];
    let mut derivatives = vec![vec![[0.0; 3]; nat]; nat];

    for i in 0..nat {
        for j in (i + 1)..nat {
            let zi = molecule.atoms()[i].atomic_number;
            let zj = molecule.atoms()[j].atomic_number;
            let rcov_i = required_positive_radius(zi, view.cn_rcov(zi)?)?;
            let rcov_j = required_positive_radius(zj, view.cn_rcov(zj)?)?;
            let threshold = coordination_threshold(rcov_i, rcov_j);
            let delta = molecule.displacement(i, j);
            let r2 = delta.iter().map(|value| value * value).sum::<f64>();
            let r = r2.sqrt();
            if r <= 1.0e-12 {
                continue;
            }
            if cutoff.is_finite() && r > cutoff {
                continue;
            }

            let contribution = logistic_coordination(r, threshold, steepness);
            values[i] += contribution;
            values[j] += contribution;

            let dcn_dr = logistic_coordination_radial_derivative(r, threshold, steepness);
            for axis in 0..3 {
                let value = dcn_dr * delta[axis] / r;
                derivatives[i][i][axis] += value;
                derivatives[i][j][axis] -= value;
                derivatives[j][i][axis] += value;
                derivatives[j][j][axis] -= value;
            }
        }
    }

    Ok(CoordinationResult {
        values,
        derivatives,
    })
}

/// Steepness of the general g-xTB erf coordination number used by the H0
/// self-energy CN shift and the second-order effective-Coulomb hardness.
pub const GXTB_ERF_CN_KCN: f64 = 2.068;
/// Real-space cutoff of the general g-xTB erf coordination number.
pub const GXTB_ERF_CN_CUTOFF: f64 = 25.0;

/// General g-xTB coordination number.
///
/// `cn_i = sum_j 0.5 * (1 + erf(-kcn * (r_ij - rc_ij) / rc_ij))` with
/// `rc_ij = pa_cn_rcov_i + pa_cn_rcov_j` and `kcn = 2.068`. This is the CN
/// consumed by the H0 shell self-energy CN shift and by the CN-dependent
/// second-order hardness; the q-vSZP basis CN (`kcn = 3.75`) and the EEQ-BC,
/// D4 coordination counts use their own parameterizations.
pub fn gxtb_erf_coordination_numbers(
    parameters: &ParameterStore,
    molecule: &Molecule,
) -> Result<CoordinationResult> {
    gxtb_erf_coordination_numbers_with_shifts(parameters, molecule, crate::nn::ShiftView::none())
}

/// [`gxtb_erf_coordination_numbers`] with NN-xTB per-atom covalent-radius
/// shifts.
///
/// The radii are resolved PER ATOM up front (`rc_ij = rcov_i + rcov_j`), which
/// is both what the shift needs — two carbons may carry different radii — and
/// what keeps the derivative machinery untouched: the radii are
/// position-independent, so `dCN/dR` flows through the same pair kernel with
/// the shifted `rc_ij` and nothing else changes.
pub fn gxtb_erf_coordination_numbers_with_shifts(
    parameters: &ParameterStore,
    molecule: &Molecule,
    shifts: crate::nn::ShiftView<'_>,
) -> Result<CoordinationResult> {
    let nat = molecule.len();
    let view = parameters.gxtb_with_shifts(shifts);

    if let Some(cell) = molecule.cell() {
        let mut rcov = Vec::with_capacity(nat);
        for (atom_index, atom) in molecule.atoms().iter().enumerate() {
            let z = atom.atomic_number;
            rcov.push(required_positive_radius(
                z,
                view.cn_rcov_for_atom(z, atom_index)?,
            )?);
        }
        return periodic_coordination_sum(cell, molecule, GXTB_ERF_CN_CUTOFF, |i, j, r| {
            let rcov_sum = rcov[i] + rcov[j];
            (
                d4_erf_count(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0),
                d4_erf_count_radial_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0),
            )
        });
    }

    let mut values = vec![0.0; nat];
    let mut derivatives = vec![vec![[0.0; 3]; nat]; nat];

    let mut rcov = Vec::with_capacity(nat);
    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        let z = atom.atomic_number;
        rcov.push(required_positive_radius(
            z,
            view.cn_rcov_for_atom(z, atom_index)?,
        )?);
    }
    for i in 0..nat {
        for j in (i + 1)..nat {
            let rcov_sum = rcov[i] + rcov[j];
            let delta = molecule.displacement(i, j);
            let r2 = delta.iter().map(|value| value * value).sum::<f64>();
            let r = r2.sqrt();
            if r <= 1.0e-12 || r > GXTB_ERF_CN_CUTOFF {
                continue;
            }

            let contribution = d4_erf_count(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
            values[i] += contribution;
            values[j] += contribution;

            let dcn_dr = d4_erf_count_radial_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
            for axis in 0..3 {
                let value = dcn_dr * delta[axis] / r;
                derivatives[i][i][axis] += value;
                derivatives[i][j][axis] -= value;
                derivatives[j][i][axis] += value;
                derivatives[j][j][axis] -= value;
            }
        }
    }

    Ok(CoordinationResult {
        values,
        derivatives,
    })
}

pub fn d4_erf_coordination_numbers(
    parameters: &ParameterStore,
    molecule: &Molecule,
    steepness: f64,
    cutoff: f64,
) -> Result<CoordinationResult> {
    d4_erf_coordination_numbers_with_en_scaling(parameters, molecule, steepness, cutoff, false)
}

pub fn d4_covariant_coordination_numbers(
    parameters: &ParameterStore,
    molecule: &Molecule,
    steepness: f64,
    cutoff: f64,
) -> Result<CoordinationResult> {
    d4_erf_coordination_numbers_with_en_scaling(parameters, molecule, steepness, cutoff, true)
}

pub fn d4_erf_coordination_numbers_with_en_scaling(
    parameters: &ParameterStore,
    molecule: &Molecule,
    steepness: f64,
    cutoff: f64,
    use_en_factor: bool,
) -> Result<CoordinationResult> {
    d4_erf_coordination_impl::<true>(parameters, molecule, steepness, cutoff, use_en_factor)
}

/// D4 coordination values for the SCC energy and Fock build.
pub(crate) fn d4_erf_coordination_values(
    parameters: &ParameterStore,
    molecule: &Molecule,
    steepness: f64,
    cutoff: f64,
) -> Result<Vec<f64>> {
    Ok(d4_erf_coordination_impl::<false>(parameters, molecule, steepness, cutoff, false)?.values)
}

fn d4_erf_coordination_impl<const DERIVATIVES: bool>(
    parameters: &ParameterStore,
    molecule: &Molecule,
    steepness: f64,
    cutoff: f64,
    use_en_factor: bool,
) -> Result<CoordinationResult> {
    validate_positive_finite("D4 erf coordination steepness", steepness)?;
    let nat = molecule.len();
    let view = parameters.gxtb();
    let denominator_exponent = view.d4_erf_denominator_exponent()?;
    validate_positive_finite(
        "D4 erf coordination denominator exponent",
        denominator_exponent,
    )?;
    let use_en_factor = use_en_factor || crate::diagnostics::flag("DIAG_D4_USE_EN_CN");
    let en_shift = view.d4_erf_en_shift()?;
    validate_finite("D4 erf Pauling electronegativity shift", en_shift)?;
    let en_denominator = view.d4_erf_en_denominator()?;
    validate_positive_finite(
        "D4 erf Pauling electronegativity denominator",
        en_denominator,
    )?;
    let en_scale = view.d4_erf_en_scale()?;
    validate_finite("D4 erf Pauling electronegativity scale", en_scale)?;

    if let Some(cell) = molecule.cell() {
        let mut rcov = Vec::with_capacity(nat);
        let mut en = Vec::with_capacity(nat);
        for atom in molecule.atoms() {
            let z = atom.atomic_number;
            rcov.push(required_positive_radius(z, view.d4_erf_cov_radius(z)?)?);
            if use_en_factor {
                let en_z = view.d4_erf_pauling_en(z)?;
                validate_finite("D4 erf Pauling electronegativity", en_z)?;
                en.push(en_z);
            }
        }
        return periodic_coordination_sum_impl::<DERIVATIVES>(cell, molecule, cutoff, |i, j, r| {
            let rcov_sum = rcov[i] + rcov[j];
            let en_factor = if use_en_factor {
                d4_erf_en_factor(en[i], en[j], en_shift, en_denominator, en_scale)
            } else {
                1.0
            };
            (
                en_factor * d4_erf_count(r, rcov_sum, steepness, denominator_exponent),
                if DERIVATIVES {
                    en_factor * d4_erf_count_radial_derivative(r, rcov_sum, steepness, denominator_exponent)
                } else {
                    0.0
                },
            )
        });
    }

    let mut values = vec![0.0; nat];
    let mut derivatives = if DERIVATIVES {
        vec![vec![[0.0; 3]; nat]; nat]
    } else {
        Vec::new()
    };

    for i in 0..nat {
        for j in (i + 1)..nat {
            let zi = molecule.atoms()[i].atomic_number;
            let zj = molecule.atoms()[j].atomic_number;
            let rcov_i = required_positive_radius(zi, view.d4_erf_cov_radius(zi)?)?;
            let rcov_j = required_positive_radius(zj, view.d4_erf_cov_radius(zj)?)?;
            let rcov_sum = rcov_i + rcov_j;
            let en_factor = if use_en_factor {
                let en_i = view.d4_erf_pauling_en(zi)?;
                let en_j = view.d4_erf_pauling_en(zj)?;
                validate_finite("D4 erf Pauling electronegativity", en_i)?;
                validate_finite("D4 erf Pauling electronegativity", en_j)?;
                d4_erf_en_factor(en_i, en_j, en_shift, en_denominator, en_scale)
            } else {
                1.0
            };

            let delta = molecule.displacement(i, j);
            let r2 = delta.iter().map(|value| value * value).sum::<f64>();
            let r = r2.sqrt();
            if r <= 1.0e-12 {
                continue;
            }
            if cutoff.is_finite() && r > cutoff {
                continue;
            }

            let contribution =
                en_factor * d4_erf_count(r, rcov_sum, steepness, denominator_exponent);
            values[i] += contribution;
            values[j] += contribution;

            if DERIVATIVES {
                let dcn_dr = en_factor
                    * d4_erf_count_radial_derivative(r, rcov_sum, steepness, denominator_exponent);
                for axis in 0..3 {
                    let value = dcn_dr * delta[axis] / r;
                    derivatives[i][i][axis] += value;
                    derivatives[i][j][axis] -= value;
                    derivatives[j][i][axis] += value;
                    derivatives[j][j][axis] -= value;
                }
            }
        }
    }

    Ok(CoordinationResult {
        values,
        derivatives,
    })
}

pub fn cut_coordination_result(
    coordination: &CoordinationResult,
    cutoff: f64,
) -> Result<CoordinationResult> {
    validate_positive_finite("coordination cutoff", cutoff)?;
    let nat = coordination.values.len();
    if !coordination.derivatives.is_empty() && coordination.derivatives.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "coordination cutoff derivative rows".to_string(),
            expected: format!("{nat} CN derivative rows"),
            actual: format!("{} rows", coordination.derivatives.len()),
        });
    }

    let values = coordination
        .values
        .iter()
        .map(|&cn| cut_coordination_number(cn, cutoff))
        .collect::<Vec<_>>();
    let mut derivatives = coordination.derivatives.clone();
    for (source_atom, row) in derivatives.iter_mut().enumerate() {
        let factor = dcut_coordination_number_dcn(coordination.values[source_atom], cutoff);
        for moved_atom in row {
            for value in moved_atom {
                *value *= factor;
            }
        }
    }

    Ok(CoordinationResult {
        values,
        derivatives,
    })
}

/// Soft cutoff `cut(CN) = log1pexp(c) − log1pexp(c − CN)` of a coordination
/// number. Value path genericized over [`Scalar`] (the first Jet slice); bit-identical
/// at `T = f64` (see the `legacy` test module). `cutoff` is a parameter and
/// stays `f64` (its `log1pexp` instantiates at `f64`).
pub fn cut_coordination_number<T: Scalar>(cn: T, cutoff: f64) -> T
where
    f64: LhsOps<T>,
{
    // The turbofish pins the parameter-only call at `f64` (without it the
    // expected return type `T` would win the where-clause candidate race).
    log1pexp::<f64>(cutoff) - log1pexp(cutoff - cn)
}

pub fn dcut_coordination_number_dcn(cn: f64, cutoff: f64) -> f64 {
    1.0 / (1.0 + (cn - cutoff).exp())
}

fn required_positive_radius(atomic_number: u8, value: f64) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(GxtbError::InvalidInput(format!(
            "coordination covalent radius for Z={atomic_number} must be positive and finite, got {value}"
        )))
    }
}

fn validate_finite(context: &str, value: f64) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(GxtbError::InvalidInput(format!(
            "{context} must be finite, got {value}"
        )))
    }
}

fn validate_positive_finite(context: &str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(GxtbError::InvalidInput(format!(
            "{context} must be positive and finite, got {value}"
        )))
    }
}

pub fn coordination_threshold(rcov_i: f64, rcov_j: f64) -> f64 {
    4.0 / 3.0 * (rcov_i + rcov_j)
}

/// Logistic pair count `1/(1 + e^{k(r − r_c)})`, clamped to `0`/`1` for
/// `|k(r − r_c)| > 50`. Value path genericized over [`Scalar`] (the first Jet slice);
/// bit-identical at `T = f64` (see the `legacy` test module).
///
/// Kink audit (design §1.2): the two clamp branches are the model-derived
/// logistic-tail kink — compared on the VALUE, they return constants with
/// zero derivative where the exact tail is `O(e^{-50})`; gate fixtures keep
/// their pairs a margin away from `|x| = 50`.
pub fn logistic_coordination<T: Scalar>(r: T, threshold: f64, steepness: f64) -> T
where
    f64: LhsOps<T>,
{
    let x = steepness * (r - threshold);
    if x.value() > 50.0 {
        T::from_f64(0.0)
    } else if x.value() < -50.0 {
        T::from_f64(1.0)
    } else {
        1.0 / (1.0 + x.exp())
    }
}

pub fn logistic_coordination_radial_derivative(r: f64, threshold: f64, steepness: f64) -> f64 {
    let value = logistic_coordination(r, threshold, steepness);
    -steepness * value * (1.0 - value)
}

/// Second radial derivative of the logistic coordination count. With
/// `v = logistic(r)`, `v' = −k·v(1−v)`, so `v'' = k²·(1−2v)·v(1−v)`.
/// The companion of [`logistic_coordination_radial_derivative`] for the
/// analytic-Hessian q-vSZP basis coordination-number second derivative.
pub fn logistic_coordination_radial_second_derivative(
    r: f64,
    threshold: f64,
    steepness: f64,
) -> f64 {
    let value = logistic_coordination(r, threshold, steepness);
    steepness * steepness * (1.0 - 2.0 * value) * value * (1.0 - value)
}

/// erf pair count `½(1 + erf(−k(r − r_c)/r_c^p))`. Value path genericized
/// over [`Scalar`] (the first Jet slice); the `erf` goes through [`Scalar::erf`], whose
/// `f64` implementation forwards to the same [`crate::formula::special::erf`]
/// the original called, so `T = f64` is bit-identical (see the `legacy` test
/// module). No kinks: `erf` is entire.
pub fn d4_erf_count<T: Scalar>(r: T, rcov_sum: f64, steepness: f64, denominator_exponent: f64) -> T
where
    f64: LhsOps<T>,
{
    let denominator = rcov_sum.powf(denominator_exponent);
    let scaled = steepness * (r - rcov_sum) / denominator;
    0.5 * (1.0 + (-scaled).erf())
}

/// [`d4_erf_count`] with a [`Scalar`]-valued RADIUS SUM (design §1.4(b) Route
/// A: the `cn_covalent_radius` parameter direction makes `r_cov` a Jet, so
/// the count must be generic in it too). The operation sequence is the one
/// of [`d4_erf_count`] — `powf`, `steepness·(r − rs)`, one division, one
/// `erf` — so with a constant `rcov_sum` it is bit-identical to it (gated).
/// No kinks: `erf` is entire and `powf` is on a positive radius.
pub fn d4_erf_count_with_radius<T: Scalar>(
    r: T,
    rcov_sum: T,
    steepness: f64,
    denominator_exponent: f64,
) -> T
where
    f64: LhsOps<T>,
{
    let denominator = rcov_sum.powf(denominator_exponent);
    let scaled = steepness * (r - rcov_sum) / denominator;
    0.5 * (1.0 + (-scaled).erf())
}

pub fn d4_erf_count_radial_derivative(
    r: f64,
    rcov_sum: f64,
    steepness: f64,
    denominator_exponent: f64,
) -> f64 {
    let denominator = rcov_sum.powf(denominator_exponent);
    let scaled = steepness * (r - rcov_sum) / denominator;
    -steepness * (-scaled * scaled).exp() / (denominator * SQRT_PI)
}

/// `∂count/∂(rcov_sum)` of the erf coordination-number counting function at
/// fixed `r`: with `s = steepness·(r − rs)/rs^p`, `count = ½(1 + erf(−s))`,
/// `∂s/∂rs = −steepness·(rs^p + p·(r − rs)·rs^{p−1})/rs^{2p}` and
/// `∂count/∂s = −exp(−s²)/√π`, so
/// `∂count/∂rs = steepness·(rs + p·(r − rs))·exp(−s²)/(√π·rs^{p+1})`.
/// The `cn_covalent_radius` parameter direction (design §1.3 (the parameter-direction Jet seed) step 3)
/// is this per pair, summed over the pairs the atom belongs to.
pub fn d4_erf_count_rcov_derivative(
    r: f64,
    rcov_sum: f64,
    steepness: f64,
    denominator_exponent: f64,
) -> f64 {
    let denominator = rcov_sum.powf(denominator_exponent);
    let scaled = steepness * (r - rcov_sum) / denominator;
    let ds_drs = -steepness
        * (denominator
            + denominator_exponent * (r - rcov_sum) * rcov_sum.powf(denominator_exponent - 1.0))
        / (denominator * denominator);
    -(-scaled * scaled).exp() / SQRT_PI * ds_drs
}

/// `∂CN_i/∂r_cov,B` of the general g-xTB erf coordination numbers for every
/// atom `B` (`table[B][i]`), with the NN-xTB covalent-radius shifts applied —
/// the same pair loop and cutoff as [`gxtb_erf_coordination_numbers_with_shifts`].
///
/// # Errors
/// A periodic cell (the image-summed form is not built here — typed, never a
/// zero table), or a non-positive covalent radius.
pub fn gxtb_erf_coordination_rcov_derivatives_with_shifts(
    parameters: &ParameterStore,
    molecule: &Molecule,
    shifts: crate::nn::ShiftView<'_>,
) -> Result<Vec<Vec<f64>>> {
    if molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "∂CN/∂r_cov of the general erf coordination number on a periodic cell \
                      (the image-summed pair loop is not differentiated with respect to the \
                      radii here)"
                .to_string(),
            stage: "the parameter-direction Jet seed (design §1.3)".to_string(),
        });
    }
    let nat = molecule.len();
    let view = parameters.gxtb_with_shifts(shifts);
    let mut rcov = Vec::with_capacity(nat);
    for (atom_index, atom) in molecule.atoms().iter().enumerate() {
        let z = atom.atomic_number;
        rcov.push(required_positive_radius(
            z,
            view.cn_rcov_for_atom(z, atom_index)?,
        )?);
    }
    let mut table = vec![vec![0.0; nat]; nat];
    for i in 0..nat {
        for j in (i + 1)..nat {
            let rcov_sum = rcov[i] + rcov[j];
            let delta = molecule.displacement(i, j);
            let r2 = delta.iter().map(|value| value * value).sum::<f64>();
            let r = r2.sqrt();
            if r <= 1.0e-12 || r > GXTB_ERF_CN_CUTOFF {
                continue;
            }
            let dcount = d4_erf_count_rcov_derivative(r, rcov_sum, GXTB_ERF_CN_KCN, 1.0);
            // `rcov_sum = rcov_i + rcov_j`: the pair contributes to both
            // atoms' CN and depends on both radii with unit weight.
            for b in [i, j] {
                table[b][i] += dcount;
                table[b][j] += dcount;
            }
        }
    }
    Ok(table)
}

/// Second radial derivative `d^2(count)/dr^2` of the erf coordination-number
/// counting function. With `s = steepness*(r - rcov_sum)/denom` and
/// `denom = rcov_sum^p`, `count = 0.5*(1 + erf(-s))`, so
/// `count'  = -steepness * exp(-s^2) / (denom * sqrt(pi))` and
/// `count'' =  2 * steepness^2 * s * exp(-s^2) / (denom^2 * sqrt(pi))`.
/// This is the exact companion needed by the analytic-Hessian coordination
/// term (see [`crate::hessian::analytic`]).
pub fn d4_erf_count_radial_second_derivative(
    r: f64,
    rcov_sum: f64,
    steepness: f64,
    denominator_exponent: f64,
) -> f64 {
    let denominator = rcov_sum.powf(denominator_exponent);
    let scaled = steepness * (r - rcov_sum) / denominator;
    2.0 * steepness * steepness * scaled * (-scaled * scaled).exp()
        / (denominator * denominator * SQRT_PI)
}

pub fn d4_erf_en_factor(en_i: f64, en_j: f64, shift: f64, denominator: f64, scale: f64) -> f64 {
    let shifted = (en_i - en_j).abs() + shift;
    scale * (-(shifted * shifted) / denominator).exp()
}

/// Numerically stable softplus `ln(1 + e^x)`. Value path genericized over
/// [`Scalar`] (the first Jet slice); bit-identical at `T = f64` (see the `legacy` test
/// module).
///
/// Kink audit (design §1.2): the `x > 0` branch is compared on the VALUE, but
/// both branches are the SAME analytic function (`x + ln(1 + e^{−x}) =
/// ln(1 + e^{x})`) written for stability — there is no kink, only two
/// rounding paths.
pub(crate) fn log1pexp<T: Scalar>(x: T) -> T
where
    f64: LhsOps<T>,
{
    if x.value() > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// the first Jet slice bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of every value function genericized in this file, moved here
/// VERBATIM, plus the 1000-point `to_bits` comparisons against the generic
/// bodies instantiated at `T = f64`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use crate::formula::special::erf;

    pub(super) fn cut_coordination_number(cn: f64, cutoff: f64) -> f64 {
        log1pexp(cutoff) - log1pexp(cutoff - cn)
    }

    pub(super) fn logistic_coordination(r: f64, threshold: f64, steepness: f64) -> f64 {
        let x = steepness * (r - threshold);
        if x > 50.0 {
            0.0
        } else if x < -50.0 {
            1.0
        } else {
            1.0 / (1.0 + x.exp())
        }
    }

    pub(super) fn d4_erf_count(
        r: f64,
        rcov_sum: f64,
        steepness: f64,
        denominator_exponent: f64,
    ) -> f64 {
        let denominator = rcov_sum.powf(denominator_exponent);
        let scaled = steepness * (r - rcov_sum) / denominator;
        0.5 * (1.0 + erf(-scaled))
    }

    pub(super) fn log1pexp(x: f64) -> f64 {
        if x > 0.0 {
            x + (-x).exp().ln_1p()
        } else {
            x.exp().ln_1p()
        }
    }

    const GRID: usize = 1000;

    /// `i/999` on the fixed grid, and a decorrelated second coordinate.
    fn unit(i: usize) -> (f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        (u, v)
    }

    fn assert_bits(what: &str, i: usize, new: f64, old: f64) {
        assert_eq!(
            new.to_bits(),
            old.to_bits(),
            "{what}: bit drift at grid point {i}: generic {new:e} vs legacy {old:e}"
        );
    }

    #[test]
    fn logistic_coordination_is_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v) = unit(i);
            // r spans both clamp tails (|x| > 50 at steepness 16 ⇒ |r − rc| > 3.125).
            let r = 0.05 + 12.0 * u;
            let threshold = 2.0 + 4.0 * v;
            let steepness = if i % 2 == 0 { 16.0 } else { 3.75 };
            assert_bits(
                "logistic_coordination",
                i,
                super::logistic_coordination(r, threshold, steepness),
                logistic_coordination(r, threshold, steepness),
            );
        }
    }

    #[test]
    fn d4_erf_count_is_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v) = unit(i);
            let r = 0.05 + 12.0 * u;
            let rcov_sum = 1.5 + 4.0 * v;
            let (steepness, exponent) = match i % 3 {
                0 => (super::GXTB_ERF_CN_KCN, 1.0),
                1 => (7.5, 1.0),
                _ => (16.0, 0.85),
            };
            assert_bits(
                "d4_erf_count",
                i,
                super::d4_erf_count(r, rcov_sum, steepness, exponent),
                d4_erf_count(r, rcov_sum, steepness, exponent),
            );
        }
    }

    #[test]
    fn cut_coordination_number_and_log1pexp_are_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v) = unit(i);
            let cn = -2.0 + 14.0 * u;
            let cutoff = 2.0 + 8.0 * v;
            assert_bits(
                "cut_coordination_number",
                i,
                super::cut_coordination_number(cn, cutoff),
                cut_coordination_number(cn, cutoff),
            );
            let x = -40.0 + 80.0 * u;
            assert_bits("log1pexp", i, super::log1pexp(x), log1pexp(x));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::periodic::{Lattice, supercell};

    /// design §1.3 (the parameter-direction Jet seed) step 3, part gate: `∂count/∂r_cov` of the erf
    /// counting function at FIXED `r`, against a Richardson-arbitrated
    /// central difference in `rcov_sum` (design §15(b): the FD error must fall
    /// as O(h²), ratio in [3.5, 4.5], before the extrapolated value is
    /// compared). Both the g-xTB exponent `p = 1` and a fractional `p` (the
    /// D4 form) are covered — the `p·(r − rs)·rs^{p−1}` term is invisible at
    /// `p = 1` only in the sense that it collapses to `(r − rs)`, and a
    /// fractional exponent is what proves the general chain.
    #[test]
    fn d4_erf_count_rcov_derivative_matches_a_richardson_central_difference() {
        for &(r, rs, k, p) in &[
            (2.0, 2.5, GXTB_ERF_CN_KCN, 1.0),
            (3.2, 2.5, GXTB_ERF_CN_KCN, 1.0),
            (1.6, 3.1, GXTB_ERF_CN_KCN, 1.0),
            (2.7, 2.2, 7.5, 1.5),
            (4.1, 3.3, 7.5, 0.75),
        ] {
            let analytic = d4_erf_count_rcov_derivative(r, rs, k, p);
            let fd = |h: f64| {
                (d4_erf_count(r, rs + h, k, p) - d4_erf_count(r, rs - h, k, p)) / (2.0 * h)
            };
            // Steps of 1e-2·rs and below: at 4e-2 the O(h⁴) remainder of the
            // extrapolation sat at the 1e-7 bound (the count's fourth radial
            // derivative is O(k⁴/rs⁴)); 4× smaller steps leave 256× margin.
            let (h1, h2, h3) = (1.0e-2, 5.0e-3, 2.5e-3);
            let (d1, d2, d3) = (fd(h1), fd(h2), fd(h3));
            let ratio = (d1 - d2) / (d2 - d3);
            let richardson = (4.0 * d3 - d2) / 3.0;
            eprintln!(
                "∂count/∂rs at r={r}, rs={rs}, p={p}: analytic {analytic:.12e}, Richardson \
                 ratio {ratio:.3}, extrapolated FD {richardson:.12e} (relative \
                 {:.3e})",
                ((analytic - richardson) / analytic).abs()
            );
            assert!(
                analytic.abs() > 1.0e-3,
                "vacuous ∂count/∂rs at r={r}, rs={rs}: {analytic:.3e}"
            );
            assert!(
                (3.5..=4.5).contains(&ratio),
                "∂count/∂rs at r={r}, rs={rs}, p={p}: Richardson ratio {ratio:.3}"
            );
            assert!(
                (analytic - richardson).abs() <= 1.0e-7 * analytic.abs(),
                "∂count/∂rs at r={r}, rs={rs}, p={p}: {analytic:.12e} vs extrapolated FD \
                 {richardson:.12e}"
            );
        }
    }

    /// design §1.3 (the parameter-direction Jet seed) step 3: `r_cov,B·∂CN_i/∂r_cov,B` from
    /// [`gxtb_erf_coordination_rcov_derivatives_with_shifts`] is the
    /// derivative of the PRODUCTION shifted count with respect to the raw
    /// `cn_covalent_radius` shift of atom `B`, through the multiplicative
    /// chain `dp/dx = r_cov·B'(0)` (the same chain the NN adjoint uses),
    /// Richardson-arbitrated over the finite-difference adjoint's raw step.
    /// Every atom of water is the shifted one in turn, so the table's row
    /// AND column structure (a pair moves both its atoms' counts) is gated.
    #[test]
    fn gxtb_erf_coordination_rcov_derivatives_follow_the_shifted_production_count() {
        let parameters =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", crate::molecule::CoordinateUnit::Angstrom)
                .expect("water");
        let nat = molecule.len();
        let class = crate::nn::registry::class("cn_covalent_radius").expect("class");
        assert_eq!(
            class.parameterization,
            crate::nn::Parameterization::Multiplicative
        );
        let table = gxtb_erf_coordination_rcov_derivatives_with_shifts(
            &parameters,
            &molecule,
            crate::nn::ShiftView::none(),
        )
        .expect("∂CN/∂r_cov table");
        let view = parameters.gxtb();
        let count_under = |atom: usize, x: f64| -> Vec<f64> {
            let mut shifts =
                crate::nn::NnParameterShifts::zeros(nat, crate::parameters::G_XTB_MAX_SHELLS);
            shifts.raw_mut("cn_covalent_radius").expect("slots")[atom] = x;
            gxtb_erf_coordination_numbers_with_shifts(
                &parameters,
                &molecule,
                crate::nn::ShiftView::new(&shifts),
            )
            .expect("shifted CN")
            .values
        };
        let step = 0.05 * class.bound / crate::nn::bound::INNER_SCALE;
        let mut largest = 0.0_f64;
        for atom in 0..nat {
            let z = molecule.atoms()[atom].atomic_number;
            let rcov = view.cn_rcov_for_atom(z, atom).expect("radius");
            let chain = crate::nn::apply_derivative(rcov, 0.0, class.bound, class.parameterization);
            let fd = |h: f64| -> Vec<f64> {
                let plus = count_under(atom, h);
                let minus = count_under(atom, -h);
                (0..nat).map(|i| (plus[i] - minus[i]) / (2.0 * h)).collect()
            };
            let (d1, d2, d3) = (fd(step), fd(0.5 * step), fd(0.25 * step));
            for i in 0..nat {
                let analytic = table[atom][i] * chain;
                largest = largest.max(analytic.abs());
                let richardson = (4.0 * d3[i] - d2[i]) / 3.0;
                let e1 = (analytic - d1[i]).abs();
                let e2 = (analytic - d2[i]).abs();
                if e1 > 1.0e-12 * analytic.abs().max(1.0e-300) {
                    let ratio = e1 / e2;
                    assert!(
                        (3.5..=4.5).contains(&ratio),
                        "∂CN_{i}/∂x_{atom}: Richardson ratio {ratio:.3} (errors {e1:.3e}, {e2:.3e})"
                    );
                }
                assert!(
                    (analytic - richardson).abs() <= 1.0e-7 * analytic.abs().max(1.0e-12),
                    "∂CN_{i}/∂x_{atom}: {analytic:.12e} vs extrapolated FD {richardson:.12e}"
                );
            }
        }
        eprintln!(
            "the parameter-direction Jet seed step 3 ∂CN/∂x(cn_covalent_radius): max |dCN/dx| {largest:.3e}"
        );
        // Per unit raw shift the chain is O(INNER_SCALE·r_cov); the resolvable
        // size is the per-log-unit derivative.
        let per_log_unit = largest / crate::nn::bound::INNER_SCALE;
        assert!(
            per_log_unit > 1.0e-2,
            "vacuous CN gate: {per_log_unit:.3e} per unit ln r_cov"
        );
    }

    /// Route A (design §1.4(b)): the radius-generic count reproduces
    /// [`d4_erf_count`] bit for bit at `f64` over a grid of distances, radius
    /// sums and both exponent forms — the same operation sequence.
    #[test]
    fn d4_erf_count_with_radius_is_bit_identical_to_the_constant_radius_form() {
        let mut compared = 0usize;
        for ir in 0..40 {
            let r = 0.3 + 0.25 * ir as f64;
            for irs in 0..25 {
                let rs = 1.0 + 0.2 * irs as f64;
                for &(k, p) in &[(GXTB_ERF_CN_KCN, 1.0), (3.75, 1.0), (7.5, 1.5), (7.5, 0.75)] {
                    let a = d4_erf_count(r, rs, k, p);
                    let b = d4_erf_count_with_radius(r, rs, k, p);
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "r={r} rs={rs} k={k} p={p}: {a:e} vs {b:e}"
                    );
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, 40 * 25 * 4);
    }

    /// A cell is a typed refusal naming the stage (the image-summed form is
    /// not built here).
    #[test]
    fn gxtb_erf_coordination_rcov_derivatives_refuse_a_cell() {
        let parameters =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let error = gxtb_erf_coordination_rcov_derivatives_with_shifts(
            &parameters,
            &nacl_cscl_cell(),
            crate::nn::ShiftView::none(),
        )
        .expect_err("a cell is refused");
        assert!(
            matches!(&error, GxtbError::NotImplemented { stage, .. } if stage.starts_with("the parameter-direction Jet seed")),
            "{error}"
        );
    }

    /// CsCl-structure 2-atom cubic cell (NaCl composition), a = 6.2 bohr.
    fn nacl_cscl_cell() -> Molecule {
        let a = 6.2;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [0.5 * a, 0.5 * a, 0.5 * a],
                },
            ],
            0,
        )
        .expect("cell atoms")
        .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("lattice"))
    }

    /// Gate 3 (THEORY.md §9): periodic CN values are identical on every
    /// replica of a supercell, and gate: Σ_j dCN_i/dR_j = 0 (translation
    /// invariance of the image sum).
    #[test]
    fn periodic_cn_supercell_invariance() {
        let parameters =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let cell = nacl_cscl_cell();
        let super_cell = supercell(&cell, [2, 1, 1]).expect("supercell");

        for (label, unit, replicated) in [
            (
                "gxtb_erf",
                gxtb_erf_coordination_numbers(&parameters, &cell).expect("cn"),
                gxtb_erf_coordination_numbers(&parameters, &super_cell).expect("cn super"),
            ),
            (
                "d4_erf",
                d4_erf_coordination_numbers(&parameters, &cell, 7.5, 40.0).expect("cn"),
                d4_erf_coordination_numbers(&parameters, &super_cell, 7.5, 40.0).expect("cn super"),
            ),
        ] {
            let nat = cell.len();
            for (index, value) in replicated.values.iter().enumerate() {
                let home = unit.values[index % nat];
                assert!(
                    (value - home).abs() < 1.0e-10,
                    "{label}: supercell CN mismatch at atom {index}: {value} vs {home}"
                );
            }
            for i in 0..nat {
                for axis in 0..3 {
                    let translation_sum: f64 = (0..nat).map(|j| unit.derivatives[i][j][axis]).sum();
                    assert!(
                        translation_sum.abs() < 1.0e-12,
                        "{label}: CN translation sum rule violated"
                    );
                }
            }
        }
    }

    /// Gate 4 (molecular limit): a huge box reduces the image sum to T=0 and
    /// must reproduce the molecular CN exactly.
    #[test]
    fn periodic_cn_molecular_limit() {
        let parameters =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        let atoms = vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [4.5, 0.4, -0.3],
            },
        ];
        let molecular = Molecule::new(atoms.clone(), 0).expect("molecular");
        let big_box = Molecule::new(atoms, 0).expect("boxed").with_cell(
            Lattice::new([[200.0, 0.0, 0.0], [0.0, 200.0, 0.0], [0.0, 0.0, 200.0]]).expect("box"),
        );
        let reference = gxtb_erf_coordination_numbers(&parameters, &molecular).expect("cn");
        let periodic = gxtb_erf_coordination_numbers(&parameters, &big_box).expect("cn periodic");
        for (a, b) in reference.values.iter().zip(periodic.values.iter()) {
            assert!((a - b).abs() < 1.0e-13, "molecular limit CN: {a} vs {b}");
        }
        for i in 0..2 {
            for j in 0..2 {
                for axis in 0..3 {
                    let delta = (reference.derivatives[i][j][axis]
                        - periodic.derivatives[i][j][axis])
                        .abs();
                    assert!(delta < 1.0e-13, "molecular limit CN derivative: {delta}");
                }
            }
        }
    }

    /// Overflow safety: the CN counting/cut functions use exp/erf and must stay
    /// finite (no NaN, no inf) at pathological geometries — fused atoms (r -> 0),
    /// enormous separations, and absurdly large CN values. The implementations
    /// rely on the clamped logistic, the stable softplus (log1pexp), and the
    /// IEEE 1/(1+inf) = 0 limit; this test locks those guarantees in.
    #[test]
    fn coordination_counting_functions_are_finite_at_extremes() {
        for &r in &[0.0, 1.0e-12, 1.0e6, 1.0e9] {
            let logistic = logistic_coordination(r, 2.9, 16.0);
            assert!(logistic.is_finite(), "logistic({r}) = {logistic}");
            let dlogistic = logistic_coordination_radial_derivative(r, 2.9, 16.0);
            assert!(dlogistic.is_finite(), "dlogistic({r}) = {dlogistic}");
            let erf_count = d4_erf_count(r, 2.0, 7.5, 1.0);
            assert!(erf_count.is_finite(), "erf_count({r}) = {erf_count}");
            let derf = d4_erf_count_radial_derivative(r, 2.0, 7.5, 1.0);
            assert!(derf.is_finite(), "derf({r}) = {derf}");
        }
        for &cn in &[0.0, 1.0e3, 1.0e6, 1.0e12] {
            let cut = cut_coordination_number(cn, 4.0);
            assert!(cut.is_finite(), "cut({cn}) = {cut}");
            assert!(cut <= 4.1, "cut({cn}) = {cut} must saturate at the cutoff");
            let dcut = dcut_coordination_number_dcn(cn, 4.0);
            assert!(dcut.is_finite(), "dcut({cn}) = {dcut}");
        }
    }

    #[test]
    fn logistic_coordination_derivative_matches_finite_difference() {
        let r = 2.3;
        let threshold = 2.9;
        let steepness = 16.0;
        let h = 1.0e-6;
        let fd = (logistic_coordination(r + h, threshold, steepness)
            - logistic_coordination(r - h, threshold, steepness))
            / (2.0 * h);
        assert!(
            (fd - logistic_coordination_radial_derivative(r, threshold, steepness)).abs() < 1.0e-8
        );
    }

    #[test]
    fn pair_coordination_uses_four_thirds_radius_threshold() {
        let mut parameters = ParameterStore::new();
        parameters.insert_float_array("pa_cn_rcov", vec![1.0, 1.0]);
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [8.0 / 3.0, 0.0, 0.0],
                },
            ],
            0,
        )
        .unwrap();
        let result = coordination_numbers(&parameters, &molecule, 16.0).unwrap();
        assert!((result.values[0] - 0.5).abs() < 1.0e-12);
        assert!((result.values[1] - 0.5).abs() < 1.0e-12);
    }

    #[test]
    fn d4_erf_count_derivative_matches_finite_difference() {
        let r = 2.3;
        let rcov_sum = 2.393653091185891;
        let steepness = 16.0;
        let denominator_exponent = 1.0;
        let h = 1.0e-6;
        let fd = (d4_erf_count(r + h, rcov_sum, steepness, denominator_exponent)
            - d4_erf_count(r - h, rcov_sum, steepness, denominator_exponent))
            / (2.0 * h);
        assert!(
            (fd - d4_erf_count_radial_derivative(r, rcov_sum, steepness, denominator_exponent))
                .abs()
                < 1.0e-8
        );
    }

    /// Analytic-stress foundation gate: the periodic CN strain derivative
    /// `dCN_i/dε_αβ` matches central FD of the CN value under a single-component
    /// strain (positions AND lattice deform affinely). Toy kernel that decays
    /// to ~0 well before the cutoff, so the hard image cutoff adds no FD kink.
    #[test]
    fn periodic_coordination_strain_derivative_matches_finite_difference() {
        fn kernel(_i: usize, _j: usize, r: f64) -> (f64, f64) {
            let v = (-1.5 * r).exp();
            (v, -1.5 * v)
        }
        let cutoff = 25.0;
        let base_positions = [[0.0, 0.0, 0.0], [2.1, 1.4, 0.7]];
        let base_rows = [[6.0, 0.0, 0.0], [0.3, 6.0, 0.0], [-0.2, 0.4, 6.0]];
        let strain_vec = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let cn_values = |eps: [[f64; 3]; 3]| -> Vec<f64> {
            let atoms: Vec<Atom> = base_positions
                .iter()
                .map(|&p| Atom {
                    atomic_number: 6,
                    position: strain_vec(eps, p),
                })
                .collect();
            let lattice = Lattice::new([
                strain_vec(eps, base_rows[0]),
                strain_vec(eps, base_rows[1]),
                strain_vec(eps, base_rows[2]),
            ])
            .unwrap();
            let mol = Molecule::new(atoms, 0).unwrap();
            periodic_coordination_sum(&lattice, &mol, cutoff, kernel)
                .unwrap()
                .values
        };
        let atoms0: Vec<Atom> = base_positions
            .iter()
            .map(|&p| Atom {
                atomic_number: 6,
                position: p,
            })
            .collect();
        let lattice0 = Lattice::new(base_rows).unwrap();
        let mol0 = Molecule::new(atoms0, 0).unwrap();
        let strain =
            periodic_coordination_strain_derivatives(&lattice0, &mol0, cutoff, kernel).unwrap();
        let h = 1.0e-6;
        for i in 0..2 {
            for a_ax in 0..3 {
                for b_ax in 0..3 {
                    let mut ep = [[0.0; 3]; 3];
                    let mut em = [[0.0; 3]; 3];
                    ep[a_ax][b_ax] = h;
                    em[a_ax][b_ax] = -h;
                    let fd = (cn_values(ep)[i] - cn_values(em)[i]) / (2.0 * h);
                    let analytic = strain[i][a_ax][b_ax];
                    assert!(
                        (analytic - fd).abs() < 1.0e-7,
                        "CN strain derivative mismatch atom {i} ({a_ax},{b_ax}): \
                         analytic {analytic} vs FD {fd}"
                    );
                }
            }
        }
    }

    /// **The parameter-direction frozen-Fock derivatives CN gate.** `d²CN/dε²` contracted with `ε ⊗ ε` against the
    /// Richardson-extrapolated SECOND central difference of the CN VALUE along
    /// that strain — `h(t) = CN((1 + tε) x⁰)`, evaluated by applying the strain
    /// to the positions AND the lattice rows exactly as
    /// `elastic::strained_molecule` / `Lattice::apply_strain` do, so the
    /// reference knows nothing about the analytic formula.
    ///
    /// Four directions: two pure axial, one shear, and one ASYMMETRIC mixed
    /// tensor whose `ε ⊗ ε` contraction touches every off-diagonal pair
    /// `[α][β][γ][δ]` — a table that only got the diagonal `(ab) = (cd)` right
    /// would pass the first three and fail the fourth.
    #[test]
    fn periodic_coordination_strain_second_derivative_matches_finite_differences() {
        fn kernel_value(_i: usize, _j: usize, r: f64) -> (f64, f64) {
            let v = (-1.5 * r).exp();
            (v, -1.5 * v)
        }
        fn kernel_second(_i: usize, _j: usize, r: f64) -> (f64, f64) {
            let v = (-1.5 * r).exp();
            (-1.5 * v, 2.25 * v)
        }
        let cutoff = 25.0;
        let base_positions = [[0.0, 0.0, 0.0], [2.1, 1.4, 0.7]];
        let base_rows = [[6.0, 0.0, 0.0], [0.3, 6.0, 0.0], [-0.2, 0.4, 6.0]];
        let strain_vec = |eps: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
            let mut o = v;
            for (aa, oi) in o.iter_mut().enumerate() {
                for (bb, &vb) in v.iter().enumerate() {
                    *oi += eps[aa][bb] * vb;
                }
            }
            o
        };
        let cn_values = |eps: [[f64; 3]; 3]| -> Vec<f64> {
            let atoms: Vec<Atom> = base_positions
                .iter()
                .map(|&p| Atom {
                    atomic_number: 6,
                    position: strain_vec(eps, p),
                })
                .collect();
            let lattice = Lattice::new([
                strain_vec(eps, base_rows[0]),
                strain_vec(eps, base_rows[1]),
                strain_vec(eps, base_rows[2]),
            ])
            .unwrap();
            let mol = Molecule::new(atoms, 0).unwrap();
            periodic_coordination_sum(&lattice, &mol, cutoff, kernel_value)
                .unwrap()
                .values
        };
        let atoms0: Vec<Atom> = base_positions
            .iter()
            .map(|&p| Atom {
                atomic_number: 6,
                position: p,
            })
            .collect();
        let lattice0 = Lattice::new(base_rows).unwrap();
        let mol0 = Molecule::new(atoms0, 0).unwrap();
        let second = periodic_coordination_strain_second_derivatives(
            &lattice0,
            &mol0,
            cutoff,
            kernel_second,
        )
        .unwrap();
        let base = cn_values([[0.0; 3]; 3]);

        let directions: [[[f64; 3]; 3]; 4] = [
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.3, -0.7, 0.2], [0.4, 0.1, -0.5], [-0.6, 0.25, 0.35]],
        ];
        let mut worst = 0.0_f64;
        let mut worst_ratio = 0.0_f64;
        for (index, direction) in directions.iter().enumerate() {
            let mut analytic = vec![0.0; base.len()];
            for (atom, value) in analytic.iter_mut().enumerate() {
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..3 {
                            for d in 0..3 {
                                *value +=
                                    direction[a][b] * direction[c][d] * second[atom][a][b][c][d];
                            }
                        }
                    }
                }
            }
            let curvature = |h: f64| -> Vec<f64> {
                let plus = cn_values(direction.map(|row| row.map(|v| h * v)));
                let minus = cn_values(direction.map(|row| row.map(|v| -h * v)));
                (0..base.len())
                    .map(|i| (plus[i] - 2.0 * base[i] + minus[i]) / (h * h))
                    .collect()
            };
            let steps = [4.0e-3, 2.0e-3, 1.0e-3];
            let d = [
                curvature(steps[0]),
                curvature(steps[1]),
                curvature(steps[2]),
            ];
            for atom in 0..base.len() {
                let richardson = (4.0 * d[1][atom] - d[0][atom]) / 3.0;
                let ratio = (d[0][atom] - d[1][atom]) / (d[1][atom] - d[2][atom]);
                if (d[1][atom] - d[2][atom]).abs() > 1.0e-9 {
                    use crate::jet::gates::{RATIO_MAX, RATIO_MIN};
                    worst_ratio = worst_ratio.max((ratio - 4.0).abs());
                    assert!(
                        (RATIO_MIN..=RATIO_MAX).contains(&ratio),
                        "direction {index} atom {atom}: Richardson ratio {ratio:.3} outside \
                         [{RATIO_MIN}, {RATIO_MAX}]"
                    );
                }
                worst = worst.max((analytic[atom] - richardson).abs());
            }
        }
        eprintln!(
            "parameter-direction frozen-Fock derivatives CN gate: d²CN/dε² vs second-difference Richardson, worst {worst:.3e} \
             (worst |ratio − 4| = {worst_ratio:.3})"
        );
        assert!(
            worst <= 1.0e-8,
            "d²CN/dε² deviates from the FD curvature by {worst:.3e}"
        );
    }

    #[test]
    fn d4_erf_en_factor_matches_reference_constants() {
        let factor = d4_erf_en_factor(2.2, 3.44, 19.08857, 254.55531485519995, 4.10451);
        assert!((factor - 0.8095021368698906).abs() < 1.0e-14);
    }

    #[test]
    fn d4_scc_descriptor_values_match_the_full_derivative_path() {
        let store = ParameterStore::from_path("data/parameters").unwrap();
        let water = Molecule::from_xyz_file("data/water.xyz", crate::molecule::CoordinateUnit::Angstrom)
            .unwrap();
        let skew = crate::periodic::Lattice::new(
            [[7.2, 0.0, 0.0], [1.2, 8.3, 0.0], [0.7, 0.5, 9.1]],
        )
        .unwrap();
        for molecule in [water.clone(), water.with_cell(skew)] {
            for use_en_factor in [false, true] {
                let old = d4_erf_coordination_impl::<true>(&store, &molecule, 7.5, 40.0, use_en_factor)
                    .unwrap();
                let result = d4_erf_coordination_impl::<false>(&store, &molecule, 7.5, 40.0, use_en_factor)
                    .unwrap();
                assert!(old.values.iter().any(|cn| *cn > 0.1));
                assert!(old.derivatives.iter().flatten().flatten().any(|d| d.abs() > 1e-8));
                assert!(result.derivatives.is_empty());
                assert_eq!(old.values.len(), result.values.len());
                for (a, b) in old.values.into_iter().zip(result.values) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn d4_erf_coordination_derivative_matches_finite_difference() {
        let mut parameters = ParameterStore::new();
        parameters.insert_float_array(
            "mctc_covrad_d3",
            vec![
                0.8062831465047213,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.5873699446811698,
            ],
        );
        parameters.insert_float_array(
            "mctc_pauling_en",
            vec![2.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.44],
        );
        parameters.insert_float_array("d4_erf_denominator_exponent", vec![1.0]);
        parameters.insert_float_array("d4_erf_en_shift", vec![19.08857]);
        parameters.insert_float_array("d4_erf_en_denominator", vec![254.55531485519995]);
        parameters.insert_float_array("d4_erf_en_scale", vec![4.10451]);

        let make_molecule = |atom0_x| {
            Molecule::new(
                vec![
                    Atom {
                        atomic_number: 1,
                        position: [atom0_x, 0.0, 0.0],
                    },
                    Atom {
                        atomic_number: 8,
                        position: [1.8, 0.0, 0.0],
                    },
                ],
                0,
            )
            .unwrap()
        };

        let h = 1.0e-6;
        let molecule = make_molecule(0.0);
        let result = d4_erf_coordination_numbers(&parameters, &molecule, 16.0, 7.5).unwrap();
        let plus = d4_erf_coordination_numbers(&parameters, &make_molecule(h), 16.0, 7.5)
            .unwrap()
            .values[0];
        let minus = d4_erf_coordination_numbers(&parameters, &make_molecule(-h), 16.0, 7.5)
            .unwrap()
            .values[0];
        let fd = (plus - minus) / (2.0 * h);
        assert!((fd - result.derivatives[0][0][0]).abs() < 1.0e-8);
        assert!((result.values[0] - result.values[1]).abs() < 1.0e-14);
    }
}
