// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The FULL OPERATOR-VALUED London phase of the finite-`B` Hamiltonian
//! ([`super::field::LondonPhaseModel::FullOperator`], design §8.1 (molecular GIAO conventions)).
//!
//! # What changes, structurally
//!
//! The shipped pair-midpoint (Peierls) evaluation makes the phase a SCALAR per
//! AO pair, `Θ_μν`, and that scalar is what lets every parametrised g-xTB
//! block be evaluated as production's own real code at
//! `P_eff = Re(P ∘ Θ̄)` (the `P_eff` theorem of [`super::field`]).
//!
//! With the phase taken INSIDE the integral the factorisation of the phase
//! survives — [`super::london`] proves `u·P = u·R_mid` exactly, so
//!
//! ```text
//!   ⟨μ| X̂ e^{i u·r} |ν⟩ = Θ_μν · W^X_μν ,   W^X_μν := ⟨μ| X̂ e^{i u·(r−R_mid)} |ν⟩
//! ```
//!
//! — but the FACTOR `W^X` is now complex HERMITIAN instead of the production
//! real symmetric block, and THAT is what breaks the `P_eff` theorem. The
//! replacement is exact and is the organising identity of this module:
//!
//! ```text
//!   tr( P · (Θ ∘ W) ) = tr( P_eff · Re W ) + tr( P_eff′ · Im W ) ,
//!   P_eff  := Re(P ∘ Θ̄)   (real SYMMETRIC),
//!   P_eff′ := Im(P ∘ Θ̄)   (real ANTISYMMETRIC).
//! ```
//!
//! (`Re W` symmetric, `Im W` antisymmetric; the two cross terms drop by
//! symmetry, which is also why the result is real.) So a block that used ONE
//! real contraction now needs TWO, and the production real code is called
//! twice — once at `(P_eff, Re W)` and once at `(P_eff′, Im W)`.
//!
//! ## Which blocks can still use `P_eff` alone, and which cannot
//!
//! | family | Peierls | FullOperator |
//! |---|---|---|
//! | `H0` and dipole-field anisotropy | `P_eff` | **two contractions** with the scaled overlap and both anisotropy moment origins |
//! | Mulliken shell/atom populations | `P_eff` | **two contractions** (`Im W^S`) |
//! | 1st–4th-order charge, `λ(q)`, D4, repulsion, solvation, external `E` | `P_eff` | still functions of the POPULATIONS only — but of the two-contraction populations, so production is entered at a `GeneratedSccVariables` this module assembles, never at a single `P_eff` |
//! | AES multipoles and their Fock | `P_eff` | **two contractions** through the real and imaginary atom-centred moments |
//! | shell-potential channels (`vsh`, the OFX `λ` response) | `P_eff` | **two contractions** (they map through the metric) |
//! | unified exchange (`S·P·S`) | genuinely complex | genuinely complex, with `S(B) = Θ ∘ W^S` |
//! | ACP projector | genuinely complex | genuinely complex, with `V(B) = Θ_{Pμ} ∘ W^V` |
//! | `T^mag` | `Θ ∘ (t⁽¹⁾+t⁽²⁾)` | UNCHANGED — see below |
//!
//! So the honest answer to "which blocks can still use `P_eff`" is **none of
//! them on their own**: every row that used to be a single production call is
//! now two, and the shared `P_eff` route is gone. What survives is that
//! production's NONLINEAR charge functional is still entered unchanged — at
//! variables this module assembles from the two contractions — so no g-xTB
//! term is re-derived here either.
//!
//! ## `T^mag` keeps its declared form, stated rather than assumed
//!
//! `T^mag` is a MODEL EXTENSION (design §8.1), and theory §14 DEFINES it as
//! `Θ ∘ (t⁽¹⁾ + t⁽²⁾)` with both cores referred to the pair midpoint. It is
//! not a London-phased g-xTB block whose operator phase this module could take
//! "more exactly": it is an added operator whose own definition fixes the pair
//! phase. It is therefore identical under both phase models, and that is a
//! declared convention, not an omission. (It is also already genuinely
//! complex, so it never used `P_eff`.)
//!
//! The H0 anisotropy uses the production q-vSZP contractions and dipole
//! fields. Each offsite shell pair has two dipole origins. Both complex
//! contributions pass through the same dipole-field map as the real H0.
//! A supplied AO anisotropy matrix has no associated operator integrals.
//!
//! ## AES atomic multipoles
//!
//! Offsite elements of the imaginary moment channel require a transposed
//! minus sign in both the multipole contraction and its AO Fock adjoint.
//! The real and imaginary moment caches use the same site gauge origins, and
//! the SCC energy and Fock depend on the sum of their contracted moments.

use crate::error::{GxtbError, Result};
use crate::formula::diatomic::{
    DiatomicChannelScales, spherical_overlap_from_cartesian, spherical_shell_size,
};
use crate::formula::diatomic_projectors::channel_projectors;
use crate::integrals::{
    AesMomentBlockCache, GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState,
    apply_acp_projector_spherical_scale, pair_diatomic_scales, projector_cartesian_functions,
};
use crate::magnetic::london::{
    OVERLAP_POWERS, london_cartesian_delta_blocks, london_cartesian_first_moments, pair_wave_vector,
};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::matrix::Matrix;

mod aes;
mod anisotropy;
mod first_order;
mod geometry;
pub(in crate::magnetic) use anisotropy::h0_anisotropy_first;
pub(in crate::magnetic) use geometry::{OperatorFactorAdjoints, operator_factor_gradient};
pub(in crate::magnetic) use first_order::{FullOperatorFirstOrder, full_operator_first_order};

/// The MEASURED size of the Full-minus-Peierls gap, per block family.
///
/// Every entry is `max_{μν} |Δ|` of that family's midpoint-referred operator
/// factor, next to `max_{μν}` of the family's own production block, so a
/// caller can say how large the correction is RELATIVE to the thing it
/// corrects instead of reading an absolute number with no scale.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FullOperatorDefect {
    /// `max |Im W^S|` (the dropped part of the metric) and `max |S|`.
    pub overlap_imaginary: f64,
    /// `max |Re W^S − S|` — the second-order (Gaussian-damping) part.
    pub overlap_real: f64,
    /// `max |S|`, the scale the two above are read against.
    pub overlap_scale: f64,
    /// `max |Im W^{S̃}|`, `max |Re W^{S̃} − S̃|`, `max |S̃|`.
    pub scaled_overlap_imaginary: f64,
    /// See [`Self::scaled_overlap_imaginary`].
    pub scaled_overlap_real: f64,
    /// See [`Self::scaled_overlap_imaginary`].
    pub scaled_overlap_scale: f64,
    /// `max |Im W^V|` for the ACP projector rows.
    pub acp_imaginary: f64,
}

/// The midpoint-referred operator factors `W = (production block) + Δ` of every
/// block family the finite-`B` Hamiltonian needs.
///
/// Held as `W`, not as the phased block: the scalar phase `Θ` factors out
/// exactly ([`super::london`]) and is applied once, by the Fock builder, so
/// the two evaluations share one phase table.
#[derive(Clone, Debug)]
pub struct FullOperatorBlocks {
    /// `W^S` — the metric factor. `Θ ∘ overlap` is the exact `S(B)`.
    pub overlap: ComplexMatrix,
    /// `W^{H0}` — `H0 = prefactor ∘ S̃` with the prefactor `B`-independent, so
    /// this is `H0 + prefactor ∘ ΔS̃`.
    pub h_core: ComplexMatrix,
    /// `ΔS̃`, the H0 scaled-overlap correction before the EHT prefactor. The
    /// geometry gradient differentiates the prefactor and `S̃` separately.
    pub(crate) scaled_delta: ComplexMatrix,
    /// `W^V` — the ACP projector rows.
    pub acp_rows: Option<ComplexMatrix>,
    /// Real and imaginary midpoint-referred AES operator factors.
    pub(crate) aes: Option<[AesMomentBlockCache; 2]>,
    /// The measured Full-minus-Peierls gap of each family.
    pub defect: FullOperatorDefect,
}

/// Scatter a spherical shell-pair block into a full AO matrix.
fn scatter(target: &mut Matrix, block: &Matrix, row_offset: usize, col_offset: usize) {
    for r in 0..block.nrows() {
        for c in 0..block.ncols() {
            target[(row_offset + r, col_offset + c)] += block[(r, c)];
        }
    }
}

/// `Δ` of the AO overlap, in the production q-vSZP basis.
fn overlap_delta(potential: &GeneratedSccPotential, field: [f64; 3]) -> Result<ComplexMatrix> {
    let shells = &potential.shells;
    let n = potential.overlap.nrows();
    let mut out = ComplexMatrix::zeros(n, n);
    let functions: Vec<_> = shells
        .iter()
        .map(|shell| shell.cartesian_functions(&shell.coefficients))
        .collect();
    for (left_index, left) in shells.iter().enumerate() {
        for (right_index, right) in shells.iter().enumerate() {
            let (wave, midpoint) = pair_wave_vector(field, left.center, right.center);
            if wave == [0.0; 3] {
                continue;
            }
            let blocks = london_cartesian_delta_blocks(
                &functions[left_index],
                &functions[right_index],
                midpoint,
                wave,
                &OVERLAP_POWERS,
            )?;
            let real = spherical_overlap_from_cartesian(
                &blocks[0].0,
                left.angular_momentum,
                right.angular_momentum,
            )?;
            let imaginary = spherical_overlap_from_cartesian(
                &blocks[0].1,
                left.angular_momentum,
                right.angular_momentum,
            )?;
            scatter(&mut out.re, &real, left.ao_offset, right.ao_offset);
            scatter(&mut out.im, &imaginary, left.ao_offset, right.ao_offset);
        }
    }
    Ok(out)
}

/// The per-channel diatomic scaling `X + Σ_c (k_c − 1) P_c X P_c` of one
/// spherical pair block, with the σ, π and δ projectors of the bond.
///
/// On an axially symmetric block this is production's scaled overlap. The
/// operator phase is not axially symmetric: at second order in the field
/// `(u·r)²` couples the two partners of a π or δ channel. Scaling only the
/// diagonal elements in one bond frame would then depend on the azimuth of
/// that frame, and the energy would change when molecule and field are
/// rotated together. The projector form has no azimuth.
fn channel_scaled_block(
    spherical: &Matrix,
    left: &crate::integrals::ShellBasis,
    right: &crate::integrals::ShellBasis,
    scales: DiatomicChannelScales,
) -> Result<Matrix> {
    let scales = pair_diatomic_scales(left, right, scales);
    let bond = std::array::from_fn(|axis| left.center[axis] - right.center[axis]);
    let mut out = spherical.clone();
    if let (false, Some(a), Some(b)) = (
        scales.is_unit(),
        channel_projectors(left.angular_momentum, bond),
        channel_projectors(right.angular_momentum, bond),
    ) {
        for (channel, k) in [scales.sigma, scales.pi, scales.delta].into_iter().enumerate() {
            let term = a[channel].value.mul(spherical)?.mul(&b[channel].value)?;
            out.add_scaled_assign(&term, k - 1.0)?;
        }
    }
    Ok(out)
}

/// `Δ` of the H0 SCALED overlap `S̃`, through the diatomic channel scaling.
///
/// The scaling ([`channel_scaled_block`]) is a REAL LINEAR map on the block,
/// so it applies to the real and imaginary channels independently — which is
/// why no complex version of it is needed. Onsite (coincident-centre) pairs are skipped because their
/// wave vector is identically zero.
fn scaled_overlap_delta(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    field: [f64; 3],
) -> Result<ComplexMatrix> {
    let shells = &potential.shells;
    let n = potential.overlap.nrows();
    let mut out = ComplexMatrix::zeros(n, n);
    // The production basis choice of `integrals::scaled_spherical_block`: the
    // H0-scaled exponents with the H0 coefficient response.
    let functions: Vec<_> = shells
        .iter()
        .map(|shell| shell.h0_cartesian_functions(&shell.h0_response.coeff))
        .collect();
    for (left_index, left) in shells.iter().enumerate() {
        for (right_index, right) in shells.iter().enumerate() {
            let (wave, midpoint) = pair_wave_vector(field, left.center, right.center);
            if wave == [0.0; 3] {
                continue;
            }
            let blocks = london_cartesian_delta_blocks(
                &functions[left_index],
                &functions[right_index],
                midpoint,
                wave,
                &OVERLAP_POWERS,
            )?;
            for (channel, cartesian) in [&blocks[0].0, &blocks[0].1].into_iter().enumerate() {
                let spherical = spherical_overlap_from_cartesian(
                    cartesian,
                    left.angular_momentum,
                    right.angular_momentum,
                )?;
                let scaled =
                    channel_scaled_block(&spherical, left, right, options.diatomic_scales)?;
                let target = if channel == 0 {
                    &mut out.re
                } else {
                    &mut out.im
                };
                scatter(target, &scaled, left.ao_offset, right.ao_offset);
            }
        }
    }
    Ok(out)
}

/// The EHT pair PREFACTOR `H0_μν / S̃_μν` (off-diagonal), read out of
/// production's own assembly rather than divided out of `H0`.
///
/// [`crate::formula::eht_overlap_adjoint`] returns `density ∘ prefactor` with
/// the diagonal left at zero, so feeding it a matrix of ones returns the
/// prefactor itself. The diagonal of `H0` is the shell LEVEL — `B`-independent
/// and, having `R_μν = 0`, unphased — so it needs no prefactor.
pub(crate) fn eht_prefactor_matrix(state: &GeneratedScfState) -> Result<Matrix> {
    let distances = state
        .electronic_state
        .h0_interatomic_distances
        .as_ref()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the FullOperator London phase needs the state's H0 interatomic-distance matrix \
                 (electronic_state.h0_interatomic_distances) to read out the EHT pair prefactor; \
                 this state does not carry it"
                    .to_string(),
            )
        })?;
    let potential = &state.scc_potential;
    let n = potential.overlap.nrows();
    let eht_shells: Vec<_> = potential
        .shells
        .iter()
        .map(|shell| shell.h0_shell)
        .collect();
    let mut ones = Matrix::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            ones[(row, col)] = 1.0;
        }
    }
    crate::formula::eht_overlap_adjoint(&ones, &potential.ao_shell, &eht_shells, distances)
}

/// Visit every active ACP projector shell as `(atom, l, exponent, first row)`
/// in the production row order, and return the total row count.
fn for_each_acp_projector_shell(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    mut visit: impl FnMut(usize, usize, f64, usize) -> Result<()>,
) -> Result<usize> {
    let view = potential.parameters.gxtb();
    let mut row_offset = 0usize;
    for (atom_index, atom) in potential.molecule.atoms().iter().enumerate() {
        for projector0 in 0..crate::parameters::G_XTB_MAX_SHELLS {
            let Ok(projector) =
                view.acp_projector_for_atom(atom.atomic_number, projector0, atom_index)
            else {
                continue;
            };
            let Ok(angular) = usize::try_from(projector.angular_momentum) else {
                continue;
            };
            if angular > options.max_angular_momentum
                || projector.exponent <= 0.0
                || !projector.exponent.is_finite()
                || !projector.level.is_finite()
                || projector.level.abs() <= 1.0e-14
            {
                continue;
            }
            visit(atom_index, angular, projector.exponent, row_offset)?;
            row_offset += spherical_shell_size(angular);
        }
    }
    Ok(row_offset)
}

/// The ACP projector-row factors `W^V = V + ΔV`.
///
/// Mirrors `super::field::acp_projector_centers`'s enumeration (atom-major,
/// then projector shell) and the row build of
/// `integrals::build_acp_projector_overlap` — the same active-projector filter,
/// the same `spherical_overlap_from_cartesian` + projector spherical scale, and
/// the same row layout. The stored projector overlap's row count is asserted
/// against the reconstruction, so a drift in either enumeration is an error
/// rather than a silently mis-phased block.
fn acp_projector_factors(
    potential: &GeneratedSccPotential,
    options: &GeneratedScfOptions,
    stored: &Matrix,
    field: [f64; 3],
    first_order: bool,
) -> Result<(ComplexMatrix, f64)> {
    let mut rows = ComplexMatrix::from_real(stored.clone());
    let mut worst = 0.0_f64;
    let row_offset = for_each_acp_projector_shell(
        potential,
        options,
        |atom_index, angular, exponent, row_offset| {
            let position = potential.molecule.atoms()[atom_index].position;
            let row_count = spherical_shell_size(angular);
            let projector_functions =
                projector_cartesian_functions(position, angular, exponent, 1.0);
            for shell in &potential.shells {
                let (wave, midpoint) = pair_wave_vector(field, position, shell.center);
                if wave == [0.0; 3] {
                    continue;
                }
                let shell_functions = shell.cartesian_functions(&shell.coefficients);
                let blocks = if first_order {
                    let mut moments = london_cartesian_first_moments(
                        &projector_functions,
                        &shell_functions,
                        midpoint,
                        midpoint,
                        wave,
                        &OVERLAP_POWERS,
                    )?;
                    let imaginary = moments.remove(0);
                    vec![(
                        Matrix::zeros(imaginary.nrows(), imaginary.ncols()),
                        imaginary,
                    )]
                } else {
                    london_cartesian_delta_blocks(
                        &projector_functions,
                        &shell_functions,
                        midpoint,
                        wave,
                        &OVERLAP_POWERS,
                    )?
                };
                for (channel, cartesian) in [&blocks[0].0, &blocks[0].1].into_iter().enumerate() {
                    let mut spherical = spherical_overlap_from_cartesian(
                        cartesian,
                        angular,
                        shell.angular_momentum,
                    )?;
                    apply_acp_projector_spherical_scale(&mut spherical, angular)?;
                    let target = if channel == 0 {
                        &mut rows.re
                    } else {
                        &mut rows.im
                    };
                    for row in 0..row_count {
                        for col in 0..shell.ao_count {
                            let value = spherical[(row, col)];
                            target[(row_offset + row, shell.ao_offset + col)] += value;
                            if channel == 1 {
                                worst = worst.max(value.abs());
                            }
                        }
                    }
                }
            }
            Ok(())
        },
    )?;
    if row_offset != stored.nrows() {
        return Err(GxtbError::InvalidInput(format!(
            "the FullOperator ACP row mirror produced {row_offset} rows but the stored projector \
             overlap has {}; the ACP projector enumeration in integrals::aux_build has drifted \
             from this mirror and the projector rows would be phased against the wrong centres",
            stored.nrows()
        )));
    }
    Ok((rows, worst))
}

impl FullOperatorBlocks {
    /// Build every operator factor for one field.
    ///
    /// # Errors
    ///
    /// Requires molecular H0 anisotropy integrals when the anisotropy is
    /// enabled.
    pub fn build(
        state: &GeneratedScfState,
        options: &GeneratedScfOptions,
        field: [f64; 3],
    ) -> Result<Self> {
        let potential = &state.scc_potential;
        let mut defect = FullOperatorDefect {
            overlap_scale: potential.overlap.max_abs(),
            scaled_overlap_scale: state.scaled_overlap.max_abs(),
            ..FullOperatorDefect::default()
        };

        let overlap_delta = overlap_delta(potential, field)?;
        defect.overlap_real = overlap_delta.re.max_abs();
        defect.overlap_imaginary = overlap_delta.im.max_abs();
        let mut overlap = ComplexMatrix::from_real(potential.overlap.clone());
        overlap.add_assign(&overlap_delta)?;

        let scaled_delta = scaled_overlap_delta(potential, options, field)?;
        defect.scaled_overlap_real = scaled_delta.re.max_abs();
        defect.scaled_overlap_imaginary = scaled_delta.im.max_abs();
        let prefactor = eht_prefactor_matrix(state)?;
        let mut h_core = ComplexMatrix::from_real(state.h0.clone());
        for row in 0..h_core.nrows() {
            for col in 0..h_core.ncols() {
                h_core.re[(row, col)] += prefactor[(row, col)] * scaled_delta.re[(row, col)];
                h_core.im[(row, col)] = prefactor[(row, col)] * scaled_delta.im[(row, col)];
            }
        }
        if let Some(anisotropy) = state.electronic_state.h0_anisotropy.as_ref() {
            h_core.re.add_assign(anisotropy)?;
            h_core.add_assign(&anisotropy::h0_anisotropy_delta(state, field)?)?;
        }

        let acp_rows = match potential.acp_projector_overlap.as_ref() {
            Some(stored) => {
                let (rows, worst) =
                    acp_projector_factors(potential, options, stored, field, false)?;
                defect.acp_imaginary = worst;
                Some(rows)
            }
            None => None,
        };

        Ok(Self {
            overlap,
            h_core,
            scaled_delta,
            acp_rows,
            aes: aes::cache(potential, field)?,
            defect,
        })
    }
}
