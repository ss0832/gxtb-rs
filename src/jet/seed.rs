// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Directional seeding of atomic positions (and the lattice) into [`Jet`]
//! values — the geometry entry point of the frozen-derivative engine (plan
//! design §1.4(e)/(f), the first Jet slice; the Jet matrix builder generalizes the direction set
//! to fields and parameters).
//!
//! A [`Direction`] is one Jet variable: a Cartesian displacement pattern
//! (one 3-vector per atom) or a strain tensor. Seeding `D` directions gives
//! positions `r_i(t) = r_i⁰ + Σ_d t_d s_{d,i}` and lattice rows
//! `A_k(t) = A_k⁰ + Σ_d t_d S_{d,k}` with the tangents
//!
//! ```text
//! Cartesian(v):  s_{d,i} = v_i,        S_{d,k} = 0
//! Strain(ε):     s_{d,i} = ε r_i⁰,      S_{d,k} = A_k⁰ εᵀ
//! ```
//!
//! i.e. exactly `r_i(ε) = (1 + ε) r_i⁰`, `A(ε) = A⁰ (1 + ε)ᵀ` of design §1.4(e) —
//! the affine deformation with fixed fractional coordinates that
//! [`crate::periodic::Lattice::apply_strain`] and
//! [`crate::elastic::strained_molecule`] apply, and that the analytic periodic
//! stress differentiates (`∂E/∂ε_αβ` is the virial). The seeds are written
//! into the Jets verbatim ([`Jet::seeded`] does no arithmetic), and a lattice
//! translation `T(ε) = n·A(ε)` is Jet-valued under a strain seed and constant
//! otherwise ([`SeededPositions::translation`], §1.4(f)).
//!
//! # Mixed Cartesian + strain seeds: the frame
//! With both kinds of direction present the seeded geometry is
//! `r = (1 + ε) r⁰ + u` — the POST-strain Cartesian frame
//! ([`crate::response::strain_frame::MixedDerivativeFrame::PostStrainCartesian`]):
//! a linear seed has no `ε·u` cross term, so the Cartesian displacement is
//! not carried along by the strain. Mixed `(R, ε)` coefficients read out of
//! such a Jet are post-strain derivatives; the pre-strain affine frame is
//! reached through the `MixedDerivativeFrame` rule, never by re-seeding.
//!
//! # Pair distances
//! [`pair_distance`] is the ONLY place this slice exercises the radial chain
//! of design §1.4(a) on production code: `|r_i − r_j + T|` as the `sqrt` of the
//! Jet dot product, in the exact operation order of the hand-written `f64`
//! pair loops (`displacement`, then `+ T`, then `norm`). The closed-form
//! `ρ_αβγδ` tensor of §1.4(a) is a test reference for it, not production.

use super::{Jet, LhsOps, Scalar};
use crate::error::{GxtbError, Result};

/// One Jet variable of a seeded geometry (design §1.5).
///
/// # Geometry-moving and geometry-inert directions
/// [`Direction::Cartesian`] and [`Direction::Strain`] move the nuclei (and,
/// for strain, the lattice); [`Direction::Field`] does not — its tangent on
/// the GEOMETRY is identically zero, and it acts on the matrix elements
/// through another seeded quantity (the field enters the SCC potential).
/// Seeding it here rather than in a separate enum is what lets a single `Jet`
/// carry a MIXED `(R, F)` derivative: every leg of the chain is one Jet
/// variable, and the mixed coefficient is read off the same object.
///
/// [`Direction::Param`], [`Direction::Magnetic`] and [`Direction::Spin`] are
/// typed seams: they are listed so the direction set is complete and a caller
/// gets a refusal naming the owning stage rather than a silently missing leg.
///
/// # Why `Param` is a REFUSAL and `Field` is a zero
/// Both leave every nucleus where it is, so both have a zero GEOMETRY tangent.
/// The difference is what happens next. The overlap, the scaled overlap and
/// the moments genuinely do not depend on the field, so a zero field leg is a
/// finished statement of physics — `dS/dF ≡ 0`, which is why
/// [`crate::jet::builder`]'s exits may report it as a proven zero. A parameter
/// shift, by contrast, DOES move those matrices (design §1.3 (the parameter-direction Jet seed): the
/// exponents, the contraction coefficients and the level tables are all
/// functions of the parameter vector), and the `ParameterJetSeed` overlay that
/// would carry that dependence into the element builder has not landed. A
/// zero tangent there is not physics, it is a missing leg that
/// `materialize`/`contract` would hand back as an exact `0.0` for every
/// `Param`-containing multi-index — indistinguishable from a converged answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Direction {
    /// A Cartesian displacement pattern: one 3-vector per atom (Bohr per
    /// unit of the Jet variable). A single-atom, single-axis move is a
    /// pattern with one non-zero entry.
    Cartesian(Vec<[f64; 3]>),
    /// A (not necessarily symmetric) strain tensor `ε_αβ`; the variable
    /// scales it, `r → (1 + t ε) r⁰`, `A → A⁰ (1 + t ε)ᵀ`.
    Strain([[f64; 3]; 3]),
    /// A uniform electric field direction (a.u.). The nuclei do not move, so
    /// the geometry tangent is zero; the field reaches the matrix elements
    /// through the SCC potential (`crate::response::perturbation`).
    Field([f64; 3]),
    /// A shift of one model parameter (design §1.3 (the parameter-direction Jet seed)) — a typed seam. The
    /// geometry tangent is zero, but the shift DOES reach the matrix elements,
    /// through the parameter tables that the (unlanded) `ParameterJetSeed`
    /// overlay would seed into the element builder; see the enum docs.
    Param {
        /// Parameter class name (`crate::nn` class identifier).
        class: &'static str,
        /// Index within the class.
        index: usize,
    },
    /// A uniform magnetic field direction (GIAO, design §8) — a typed seam.
    Magnetic([f64; 3]),
    /// A local spin field on one atom (design §9.1) — a typed seam.
    Spin {
        /// Atom index carrying the spin field.
        atom: usize,
    },
}

/// The tangents of one [`Direction`] at a base geometry: `s_{d,i}` per atom
/// and the lattice-row tangents `S_{d,k}` (all zero for a Cartesian direction,
/// and for a strain direction without a lattice).
#[derive(Clone, Debug, PartialEq)]
pub struct Tangent {
    /// `∂r_i/∂t_d` for every atom.
    pub positions: Vec<[f64; 3]>,
    /// `∂A_k/∂t_d` for the three lattice rows.
    pub lattice: [[f64; 3]; 3],
}

/// The NN parameter class whose shift scales the H0-exponent basis
/// (`ps_h0_qvszp_exp_scal`, per atom-shell, multiplicative).
pub const PARAM_QVSZP_EXPONENT_SCALE: &str = "qvszp_exponent_scale";
/// The NN parameter class whose shift scales every ACP projector exponent of
/// an atom (`ps_acp_exp`, per atom, multiplicative).
pub const PARAM_ACP_PROJECTOR_EXPONENT: &str = "acp_projector_exponent";
/// The NN parameter class whose shift moves the EEQ-BC electronegativity
/// (`eeqbc_chi`, per atom, additive) — it reaches the matrix elements through
/// the basis charges (`∂q_EEQ/∂χ`).
pub const PARAM_EEQBC_CHI: &str = "eeqbc_chi";
/// The NN parameter class whose shift scales the covalent radius of the
/// general erf coordination number (`pa_cn_rcov`, per atom, multiplicative)
/// — it reaches the H0 shell levels through `CN^{H0}` (`∂CN/∂r_cov`).
pub const PARAM_CN_COVALENT_RADIUS: &str = "cn_covalent_radius";

/// The H0 shell self-energy (`pa_h0_selfenergy`, additive): the shell level
/// `ε_l(CN) = selfenergy − cn_shift·CN` of the matrix builder's `H0` kind.
pub const PARAM_H0_SELFENERGY: &str = "h0_selfenergy";

/// The CN slope of the H0 shell level (`pa_h0_selfenergy_cn`, additive): the
/// `cn_shift` of the same expression.
pub const PARAM_H0_SELFENERGY_CN: &str = "h0_selfenergy_cn";

/// The per-shell charge hardness scale (`ps_tb2_shell_hubbard`,
/// multiplicative): the `U_s` of `η_s(CN)`.
pub const PARAM_SHELL_HUBBARD: &str = "shell_hubbard";

/// The repulsion exponent (`pa_rep_alpha`, multiplicative): `α₀` of
/// `α(CN) = α₀(1 + k_CN(√CN − √ε))`.
pub const PARAM_REPULSION_ALPHA: &str = "repulsion_alpha";

/// The repulsion effective charge (`pa_rep_zeff`, multiplicative): `Z₀` of
/// `Z(q) = Z₀(1 − k_q q)`.
pub const PARAM_REPULSION_ZEFF: &str = "repulsion_zeff";

/// The bond-order-correction coefficient scale (`pa_fock_cscale`, per atom,
/// multiplicative): the `c_A` of the BOCORR pair prefactor
/// `coeff_AB = ½(c_A + c_B)`.
///
/// Placeable at ONE read site because the BOCORR kernel
/// `½·coeff·erfc(s(r−r0)/d)` is EXACTLY LINEAR in `coeff`
/// (`formula::fock::ofx_bocorr::gbocorr_kernel`), and `coeff` is an average
/// of two per-atom table entries — so the seeded kernel is the unit-`coeff`
/// kernel times the Jet-valued `½(c_A·t_A + c_B·t_B)`, with no geometry in
/// the parameter factor at all.
pub const PARAM_FOCK_CSCALE: &str = "fock_cscale";

/// Per atom, ADDITIVE on the AES dipole-kernel scale table entry
/// `s_A = pa_aes_dip_scale(Z_A)`.
///
/// ADDITIVE because `crate::nn::registry` declares this class
/// `Parameterization::Additive` ("sign is not fixed" — `pa_aes_dip_scale` is
/// negative for oxygen and several other elements). The seed convention is
/// per class: `force_adjoint_jet` applies a `dp/dx` chain that assumes an
/// additive class's seed carries THE PARAMETER ITSELF and a multiplicative
/// class's carries the log direction, so copying a multiplicative sibling
/// here scales the whole column by `s_A`.
///
/// The consumer is the `S_mu(CN)` chain inside
/// [`crate::jet::builder::aes_interaction`]:
/// `S_mu(A) = 1 + s_A·(√(CN_A + 1e-12) − 1e-6)`, which is AFFINE in `s_A`, so
/// a seed placed on the table entry is EXACT at every Jet order rather than a
/// truncation — there is no second-order-in-`s_A` term to lose. The chain on
/// `CN_A` is already carried (the builder rebuilds `S_mu` as a Jet from
/// `SeededGeometry::cn_h0`); this direction adds the parameter leg beside it,
/// so a mixed `(Δp, R)` seed gives `∂²E/∂s_A∂R` with both legs analytic.
pub const PARAM_AES_DIPOLE_SCALE: &str = "aes_dipole_scale";

/// Per atom, MULTIPLICATIVE on the atomic Hubbard parameter
/// `U_A = pa_hubbard_parameter(Z_A)`.
///
/// `hubbard` is the one class with TWO read sites, and the seed goes in both
/// or neither — a column carrying only one of them would be wrong with every
/// shape intact:
///
/// 1. the CHARGE hardness, `η_s = U_A·S_{A,l}·(1 + k_cn(√CN − δ))`
///    (`response::strain_frozen::shell_eta_jet`), which is homogeneous of
///    degree one in `U_A`;
/// 2. the MFX EXCHANGE hardness, `U^x_s = U_A·ps_fock_shell_hubbard(Z_A, l)`
///    (`response::strain_frozen::exchange_kernels_jet`), which is the same
///    product.
///
/// Both are exactly multiplicative in `U_A`, so scaling the assembled
/// quantity IS scaling the parameter, at every Jet order — no Taylor
/// truncation, unlike the `avg_mfx_hardness_deriv_first` shortcut, which is
/// exact only for the mixed `(1,1)` term and silently wrong at second order
/// on this SHARED seed.
///
/// The one place `U_A` does NOT appear is under `DIAG_MFX_U_DIRECT`, where
/// `shell_hardness_exchange_for_atom` returns `ps_fock_shell_hubbard` alone;
/// the exchange seed is inert there, so the analytic route keeps agreeing
/// with the model that actually ran.
pub const PARAM_HUBBARD: &str = "hubbard";

/// Per atom, ADDITIVE on the shell spin-coupling scale
/// `scale_A = pa_wll_scale(Z_A)`.
///
/// ADDITIVE because `crate::nn::registry` declares it so — see the note above
/// on reading the declaration rather than a sibling. `E_spin = ½ mᵀ W m` is
/// LINEAR in the coupling, and `W_{ll'} = base_{ll'}·scale_{atom(l)}` on
/// same-atom shell pairs, so the seeded coupling is `W + t_A·(W/scale_A)` on
/// atom `A`'s own block and the placement is exact at every Jet order.
///
/// The seed reaches the energy ONLY through the shell magnetization
/// `m_l = pop_l(P^α) − pop_l(P^β)`, which is identically zero on a closed
/// shell. A closed-shell column of this class is therefore an exact
/// structural zero, and a gate on it would be matching zero against zero —
/// which is why this class is gated on an OPEN-SHELL reference.
pub const PARAM_SPIN_SCALE: &str = "spin_scale";

/// GLOBAL, MULTIPLICATIVE on the H0 shell-pair (Wolfsberg) entry
/// `K_l = pg_h0_kshell[l]`, one value per structure read by every shell with
/// `shell0 == l`.
///
/// The consumer is the H0 prefactor `W_ab·½(ε_a + ε_b)·Π_a Π_b` of the
/// element builder, with `W_ab = c_ab·½(K_a + K_b)` (`c_ab = 1.5` for d–f,
/// else 1): LINEAR in each entry, so the seeded prefactor — the base one times
/// `(K_a s_a + K_b s_b)/(K_a + K_b)` — is exact at every Jet order.
pub const PARAM_H0_KSHELL: &str = "h0_kshell";

/// GLOBAL, MULTIPLICATIVE on the third-order shell factor
/// `K_l = pg_tb3_kshell[l]` of `γ3_s = Γ_A · K_{shell0(s)}`.
///
/// Placed on the per-shell `γ3` increment the frozen functional and the
/// kernel Jet already read (`ParameterSeeds::shell_gamma3_shift`), TOGETHER
/// with the per-atom `hubbard_derivs` increment of `Γ_A`: the product is
/// formed once, so a seed carrying both keeps the mixed term. The third-order
/// energy is linear in `γ3`, and `γ3` is bilinear in the two factors.
pub const PARAM_TB3_KSHELL: &str = "tb3_kshell";

/// # The parameterization is DECLARED — read the declaration
///
/// Every class in [`SEEDED_PARAM_CLASSES`] is placed either MULTIPLICATIVELY
/// (base `1`, the log direction) or ADDITIVELY (base `0`, the parameter
/// itself), and **which one is a fact declared in `crate::nn::registry` as
/// `Parameterization`, not a property of whichever class sits nearest in this
/// file.** `crate::nn::force_adjoint_jet` applies a `dp/dx` chain that assumes
/// the declared convention, so placing a class the other way produces a column
/// of the right shape scaled by the parameter value — a confident wrong
/// answer, and one no shape check can see.
///
/// This is not hypothetical. the AES-dipole-scale force adjoint seeded `aes_dipole_scale`
/// multiplicatively by copying `fock_cscale`, which is `Multiplicative`, while
/// the registry declares `aes_dipole_scale` `Additive` ("sign is not fixed").
/// Every one of its 27 components came out scaled by `s_A` — measured at
/// exactly `-0.669722779`, which IS `pa_aes_dip_scale` for oxygen, sign
/// included. **A sibling class is not evidence.** Read the registry entry.
///
/// Every NN parameter class the Route-A seed PLACES as a Jet variable, in
/// registry order — the single source of truth for "does a parameter
/// direction of this class exist".
///
/// [`Direction::tangent`] and the Route-A placement in
/// `crate::jet::builder` both dispatch on it, and so does the NN force
/// adjoint when it decides which column is analytic and which falls back to
/// the finite difference (`crate::nn::force_adjoint`): a class that is in
/// this list but not placed, or placed but not listed, is a routing bug the
/// `seeded_param_classes_are_exactly_the_accepted_ones` test fails on.
/// (Named `…_placed_ones` here; no such test existed.)
pub const SEEDED_PARAM_CLASSES: &[&str] = &[
    PARAM_H0_SELFENERGY,
    PARAM_H0_SELFENERGY_CN,
    PARAM_SHELL_HUBBARD,
    PARAM_REPULSION_ALPHA,
    PARAM_REPULSION_ZEFF,
    PARAM_QVSZP_EXPONENT_SCALE,
    PARAM_CN_COVALENT_RADIUS,
    PARAM_EEQBC_CHI,
    PARAM_ACP_PROJECTOR_EXPONENT,
    PARAM_FOCK_CSCALE,
    PARAM_AES_DIPOLE_SCALE,
    PARAM_HUBBARD,
    PARAM_SPIN_SCALE,
    PARAM_H0_KSHELL,
    PARAM_TB3_KSHELL,
];

impl Direction {
    /// The tangents of this direction at `positions` / `lattice` (see the
    /// module documentation for the two formulas).
    ///
    /// # Errors
    /// A Cartesian pattern whose length differs from the atom count, or any
    /// non-finite entry, is refused.
    pub fn tangent(
        &self,
        positions: &[[f64; 3]],
        lattice: Option<&[[f64; 3]; 3]>,
    ) -> Result<Tangent> {
        match self {
            Self::Cartesian(pattern) => {
                if pattern.len() != positions.len() {
                    return Err(GxtbError::DimensionMismatch {
                        context: "Cartesian Jet direction".to_string(),
                        expected: format!("{} atom vectors", positions.len()),
                        actual: format!("{} atom vectors", pattern.len()),
                    });
                }
                if pattern.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(GxtbError::InvalidInput(
                        "Cartesian Jet direction must be finite".to_string(),
                    ));
                }
                Ok(Tangent {
                    positions: pattern.clone(),
                    lattice: [[0.0; 3]; 3],
                })
            }
            Self::Strain(strain) => {
                if strain.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(GxtbError::InvalidInput(
                        "strain Jet direction must be finite".to_string(),
                    ));
                }
                // s_i = ε r_i⁰ — the linear part of `strained_molecule`'s
                // `r[α] + row[0] r[0] + row[1] r[1] + row[2] r[2]`.
                let positions = positions
                    .iter()
                    .map(|r| {
                        std::array::from_fn(|alpha| {
                            let row = strain[alpha];
                            row[0] * r[0] + row[1] * r[1] + row[2] * r[2]
                        })
                    })
                    .collect();
                // S_k = A_k⁰ εᵀ — the linear part of `Lattice::apply_strain`'s
                // `row[α] + Σ_β row[β] ε[α][β]`.
                let lattice = match lattice {
                    Some(rows) => std::array::from_fn(|k| {
                        std::array::from_fn(|alpha| {
                            let row = rows[k];
                            let mut value = 0.0;
                            for beta in 0..3 {
                                value += row[beta] * strain[alpha][beta];
                            }
                            value
                        })
                    }),
                    None => [[0.0; 3]; 3],
                };
                Ok(Tangent { positions, lattice })
            }
            // The field leaves every nucleus and the lattice where they are:
            // its geometry tangent is EXACTLY zero (not "small", not
            // deferred), so a mixed `(R, F)` seed differentiates the geometry
            // along the geometry legs only, and the matrix kinds this engine
            // builds have no other field dependence at all.
            Self::Field(field) => {
                if field.iter().any(|v| !v.is_finite()) {
                    return Err(GxtbError::InvalidInput(
                        "electric-field Jet direction must be finite".to_string(),
                    ));
                }
                Ok(Tangent {
                    positions: vec![[0.0; 3]; positions.len()],
                    lattice: [[0.0; 3]; 3],
                })
            }
            // The two EXPONENT classes are seeded by the element builder
            // itself (`SeededGeometry::{h0_exponent_scale, acp_exponent_scale}`,
            // design §1.3 (the parameter-direction Jet seed) step 1): no nucleus moves, the parameter reaches
            // the matrix elements through the Gaussian exponents and the
            // re-normalized contraction, so the GEOMETRY tangent is genuinely
            // zero. The DESCRIPTOR classes (covalent radius → CN, EEQ-BC χ →
            // basis charge) still need their driver tables and stay refused.
            // The five MECHANISM-A classes below (the analytic force-loss adjoint) move a
            // PARAMETER TABLE, never an atom, so their geometry tangent is
            // zero for the same reason the exponent classes' is: the seed
            // places them on the table the reader consults
            // (`SeededGeometry::parameters`), not on the positions.
            Self::Param { class, index } => match *class {
                PARAM_QVSZP_EXPONENT_SCALE
                | PARAM_ACP_PROJECTOR_EXPONENT
                | PARAM_EEQBC_CHI
                | PARAM_CN_COVALENT_RADIUS
                | PARAM_H0_SELFENERGY
                | PARAM_H0_SELFENERGY_CN
                | PARAM_SHELL_HUBBARD
                | PARAM_REPULSION_ALPHA
                | PARAM_REPULSION_ZEFF
                | PARAM_FOCK_CSCALE
                | PARAM_AES_DIPOLE_SCALE
                | PARAM_HUBBARD
                | PARAM_SPIN_SCALE
                | PARAM_H0_KSHELL
                | PARAM_TB3_KSHELL => Ok(Tangent {
                    positions: vec![[0.0; 3]; positions.len()],
                    lattice: [[0.0; 3]; 3],
                }),
                _ => Err(GxtbError::NotImplemented {
                    feature: format!(
                        "the parameter Jet direction ({class}[{index}]): not an NN parameter \
                         class the Jet builder seeds (the exponent classes go through the \
                         Gaussian exponents, the EEQ-BC χ and covalent-radius classes \
                         through the descriptor driver tables, the shell level, the shell \
                         hardness and the two repulsion scales through their own parameter \
                         tables, the BOCORR coefficient scale through the exchange kernel, \
                         the AES dipole-kernel scale through the `S_mu(CN)` chain, the atomic \
                         Hubbard parameter through BOTH its charge and MFX hardness sites, \
                         the spin-coupling scale through the open-shell spin sector; the \
                         REMAINING mechanism-A classes (`increment`, `hubbard_derivs`) reach \
                         the energy without a Jet seed at all and are closed by other routes)"
                    ),
                    stage: "the parameter-direction Jet seed (design §1.3)".to_string(),
                }),
            },
            Self::Magnetic(_) => Err(GxtbError::NotImplemented {
                feature: "the magnetic-field Jet direction (GIAO: the AO basis acquires a \
                          field-dependent phase, so the geometry seed is not the whole seed)"
                    .to_string(),
                stage: "the imaginary response and magnetizability (design §8.1 (magnetic-field response): the GIAO integral layer)".to_string(),
            }),
            Self::Spin { .. } => Err(GxtbError::NotImplemented {
                feature: "the spin-field Jet direction (the collinear/non-collinear spin \
                          perturbation seeds the density, not the geometry)"
                    .to_string(),
                stage: "periodic open-shell response (design §9)".to_string(),
            }),
        }
    }

    /// `true` when this direction moves the nuclei or the lattice — i.e. when
    /// [`Direction::tangent`] can be non-zero.
    ///
    /// The element builder branches on this to decide whether a shell pair's
    /// GEOMETRY legs are live at all; a purely `Field` seed leaves every
    /// integral's position dependence constant. This is a classification of
    /// the GEOMETRY leg only — `Param` answers `false` here and is still a
    /// typed refusal in [`Direction::tangent`], because its non-geometry leg
    /// is the one that has not landed.
    pub fn moves_geometry(&self) -> bool {
        matches!(self, Self::Cartesian(_) | Self::Strain(_))
    }
}

/// Jet-valued (or, generically, [`Scalar`]-valued) positions and lattice rows
/// produced by [`seed`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeededPositions<J> {
    /// `r_i(t)` for every atom.
    pub positions: Vec<[J; 3]>,
    /// `A_k(t)` for the three lattice rows, `None` for a molecule.
    pub lattice: Option<[[J; 3]; 3]>,
}

impl<J: Scalar> SeededPositions<J>
where
    f64: LhsOps<J>,
{
    /// Number of atoms.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// `true` when there are no atoms.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The lattice translation `T = Σ_k n_k A_k(t)` in the operation order
    /// of [`crate::periodic::Lattice::translation`] (`r = 0`, then
    /// `r += n_k · A_k` row by row), so the value equals the `f64` translation
    /// bit for bit and the derivative coefficients carry `n·S_d` under a
    /// strain seed (zero under Cartesian seeds).
    ///
    /// # Errors
    /// A non-home translation without a seeded lattice is refused; the home
    /// translation `n = 0` is the zero vector for a molecule too, so a
    /// molecular pair loop can run over the single home image.
    pub fn translation(&self, n: [i32; 3]) -> Result<[J; 3]> {
        lattice_translation(self.lattice.as_ref(), n)
    }
}

/// `T = Σ_k n_k A_k(t)` in the operation order of
/// [`crate::periodic::Lattice::translation`], for any seeded lattice.
///
/// Shared by [`SeededPositions::translation`] and
/// [`crate::jet::builder::SeededGeometry::translation`] so the image-sum
/// convention is written once (design §1.4(f)).
///
/// # Errors
/// A non-home translation without a lattice; the home translation of a
/// molecule is the exact zero vector.
pub fn lattice_translation<J: Scalar>(lattice: Option<&[[J; 3]; 3]>, n: [i32; 3]) -> Result<[J; 3]>
where
    f64: LhsOps<J>,
{
    let Some(lattice) = lattice else {
        if n == [0, 0, 0] {
            return Ok([J::from_f64(0.0); 3]);
        }
        return Err(GxtbError::InvalidInput(format!(
            "lattice translation {n:?} requested from a seeded geometry without a lattice"
        )));
    };
    let mut r = [J::from_f64(0.0); 3];
    for (f, row) in n.iter().zip(lattice.iter()) {
        let f = f64::from(*f);
        for axis in 0..3 {
            r[axis] += f * row[axis];
        }
    }
    Ok(r)
}

/// Seed `positions` (and `lattice`, if any) with one Jet variable per
/// direction: `r_i = r_i⁰ + Σ_d t_d s_{d,i}`, `A_k = A_k⁰ + Σ_d t_d S_{d,k}`
/// with the tangents of [`Direction::tangent`]. The coefficient of
/// `Π_d t_d^{α_d}` in any function of the result is its mixed directional
/// derivative divided by `α!` ([`Jet::derivative`] undoes the factorial).
///
/// # Errors
/// `dirs.len()` must equal `D`; every direction must pass
/// [`Direction::tangent`]; the base geometry must be finite.
pub fn seed<const D: usize, const ORDER: usize, const N: usize>(
    positions: &[[f64; 3]],
    lattice: Option<[[f64; 3]; 3]>,
    dirs: &[Direction],
) -> Result<SeededPositions<Jet<D, ORDER, N>>> {
    if dirs.len() != D {
        return Err(GxtbError::DimensionMismatch {
            context: "Jet direction seed".to_string(),
            expected: format!("{D} directions (one per Jet variable)"),
            actual: format!("{} directions", dirs.len()),
        });
    }
    if positions.iter().flatten().any(|v| !v.is_finite())
        || lattice
            .as_ref()
            .is_some_and(|rows| rows.iter().flatten().any(|v| !v.is_finite()))
    {
        return Err(GxtbError::InvalidInput(
            "Jet direction seed needs a finite base geometry".to_string(),
        ));
    }
    let tangents = dirs
        .iter()
        .map(|dir| dir.tangent(positions, lattice.as_ref()))
        .collect::<Result<Vec<Tangent>>>()?;
    let seeded_positions = positions
        .iter()
        .enumerate()
        .map(|(i, r)| {
            std::array::from_fn(|axis| {
                let s: [f64; D] = std::array::from_fn(|d| tangents[d].positions[i][axis]);
                Jet::<D, ORDER, N>::seeded(r[axis], &s)
            })
        })
        .collect();
    let seeded_lattice = lattice.map(|rows| {
        std::array::from_fn(|k| {
            std::array::from_fn(|axis| {
                let s: [f64; D] = std::array::from_fn(|d| tangents[d].lattice[k][axis]);
                Jet::<D, ORDER, N>::seeded(rows[k][axis], &s)
            })
        })
    });
    Ok(SeededPositions {
        positions: seeded_positions,
        lattice: seeded_lattice,
    })
}

/// The pair vector `r_i − r_j + T` in the operation order of the hand-written
/// pair loops (`displacement(i, j)` first, then `+ T` componentwise).
#[inline]
pub fn pair_vector<T: Scalar>(ri: &[T; 3], rj: &[T; 3], translation: &[T; 3]) -> [T; 3]
where
    f64: LhsOps<T>,
{
    let rij = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
    [
        rij[0] + translation[0],
        rij[1] + translation[1],
        rij[2] + translation[2],
    ]
}

/// `|v| = sqrt(v_0 v_0 + v_1 v_1 + v_2 v_2)` in the hand-written order — the
/// radial chain of design §1.4(a) as the `sqrt` of the Jet dot product.
#[inline]
pub fn norm<T: Scalar>(v: &[T; 3]) -> T
where
    f64: LhsOps<T>,
{
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// `|r_i − r_j + T|` ([`pair_vector`] followed by [`norm`]); at `T = f64`
/// this is bit-identical to the `norm(shifted)` of the production pair loops.
#[inline]
pub fn pair_distance<T: Scalar>(ri: &[T; 3], rj: &[T; 3], translation: &[T; 3]) -> T
where
    f64: LhsOps<T>,
{
    norm(&pair_vector(ri, rj, translation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jet::{Jet2x4, Jet4x4};
    use crate::molecule::{Atom, Molecule};
    use crate::periodic::Lattice;

    fn base() -> (Vec<[f64; 3]>, [[f64; 3]; 3]) {
        (
            vec![[0.1, -0.2, 0.3], [2.4, 1.3, 0.8]],
            [[6.5, 0.0, 0.0], [0.2, 6.5, 0.0], [-0.1, 0.3, 6.5]],
        )
    }

    /// Cartesian and strain tangents equal the linear parts of
    /// `strained_molecule` / `Lattice::apply_strain`, and the seeded Jets carry
    /// exactly the base value and the tangents (no arithmetic on the seed).
    #[test]
    fn seeds_are_exact_and_match_the_strain_convention() {
        let (positions, rows) = base();
        let strain = [
            [0.02, 0.01, -0.03],
            [0.004, -0.015, 0.02],
            [0.03, -0.01, 0.005],
        ];
        let dirs = [
            Direction::Cartesian(vec![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            Direction::Strain(strain),
        ];
        let seeded = seed::<2, 4, 15>(&positions, Some(rows), &dirs).expect("seed");
        // The strain tangent must equal (strained − base)/t for the crate's
        // affine deformation at any t (it is exactly linear).
        let lattice = Lattice::new(rows).expect("lattice");
        let molecule = Molecule::new(
            positions
                .iter()
                .map(|&position| Atom {
                    atomic_number: 6,
                    position,
                })
                .collect(),
            0,
        )
        .expect("molecule")
        .with_cell(lattice);
        let t = 0.5;
        let scaled = strain.map(|row| row.map(|v| t * v));
        let strained = crate::elastic::strained_molecule(&molecule, &scaled).expect("strained");
        let strained_rows = strained.cell().expect("cell").vectors();
        for (i, atom) in strained.atoms().iter().enumerate() {
            for axis in 0..3 {
                let jet = seeded.positions[i][axis];
                assert_eq!(jet.value().to_bits(), positions[i][axis].to_bits());
                let cart: f64 = if i == 0 && axis == 0 { 1.0 } else { 0.0 };
                assert_eq!(jet.derivative(&[1, 0]).unwrap().to_bits(), cart.to_bits());
                let expected = (atom.position[axis] - positions[i][axis]) / t;
                let err = (jet.derivative(&[0, 1]).unwrap() - expected).abs();
                assert!(err <= 1e-14, "position strain tangent: err {err:e} > 1e-14");
                assert_eq!(jet.derivative(&[0, 2]), Some(0.0));
            }
        }
        let seeded_rows = seeded.lattice.expect("seeded lattice");
        for k in 0..3 {
            for axis in 0..3 {
                let jet = seeded_rows[k][axis];
                assert_eq!(jet.value().to_bits(), rows[k][axis].to_bits());
                assert_eq!(jet.derivative(&[1, 0]), Some(0.0));
                let expected = (strained_rows[k][axis] - rows[k][axis]) / t;
                let err = (jet.derivative(&[0, 1]).unwrap() - expected).abs();
                assert!(err <= 1e-13, "lattice strain tangent: err {err:e} > 1e-13");
            }
        }
    }

    /// `T(ε) = n·A(ε)`: value bit-identical to `Lattice::translation`, strain
    /// tangent equal to `n·S`, Cartesian tangent zero; a molecule still has a
    /// zero home translation and refuses any other.
    #[test]
    fn translations_follow_the_lattice_seed() {
        let (positions, rows) = base();
        let strain = [[0.01, 0.0, 0.0], [0.0, 0.0, 0.0], [0.02, 0.0, -0.01]];
        let dirs = [
            Direction::Cartesian(vec![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            Direction::Strain(strain),
        ];
        let seeded = seed::<2, 4, 15>(&positions, Some(rows), &dirs).expect("seed");
        let lattice = Lattice::new(rows).expect("lattice");
        let n = [2, -1, 3];
        let translation = seeded.translation(n).expect("translation");
        let reference = lattice.translation(n);
        let tangent = Direction::Strain(strain)
            .tangent(&positions, Some(&rows))
            .expect("tangent")
            .lattice;
        for axis in 0..3 {
            assert_eq!(
                translation[axis].value().to_bits(),
                reference[axis].to_bits()
            );
            assert_eq!(translation[axis].derivative(&[1, 0]), Some(0.0));
            let expected = n
                .iter()
                .zip(tangent.iter())
                .fold(0.0, |acc, (nk, row)| acc + f64::from(*nk) * row[axis]);
            let err = (translation[axis].derivative(&[0, 1]).unwrap() - expected).abs();
            assert!(err <= 1e-14, "translation strain tangent: err {err:e}");
        }
        let molecular: SeededPositions<Jet2x4> =
            seed::<2, 4, 15>(&positions, None, &dirs).expect("molecular seed");
        assert_eq!(molecular.lattice, None);
        let home = molecular.translation([0, 0, 0]).expect("home");
        assert!(home.iter().all(|c| c.value() == 0.0));
        assert!(molecular.translation([1, 0, 0]).is_err());
    }

    /// Argument validation: wrong direction count, wrong pattern length,
    /// non-finite entries.
    #[test]
    fn seed_refuses_malformed_directions() {
        let (positions, rows) = base();
        let cart = Direction::Cartesian(vec![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        assert!(seed::<4, 4, 70>(&positions, Some(rows), std::slice::from_ref(&cart)).is_err());
        let short = Direction::Cartesian(vec![[1.0, 0.0, 0.0]]);
        assert!(seed::<1, 4, 5>(&positions, Some(rows), &[short]).is_err());
        let nan = Direction::Strain([[f64::NAN, 0.0, 0.0], [0.0; 3], [0.0; 3]]);
        assert!(seed::<1, 4, 5>(&positions, Some(rows), &[nan]).is_err());
        let four: Vec<Direction> = (0..4).map(|_| cart.clone()).collect();
        let ok: SeededPositions<Jet4x4> =
            seed::<4, 4, 70>(&positions, Some(rows), &four).expect("four directions");
        assert_eq!(ok.len(), 2);
        assert!(!ok.is_empty());
    }

    /// `pair_distance` at `f64` is the production `norm(rij + T)` bit for bit.
    #[test]
    fn pair_distance_is_the_production_norm_at_f64() {
        let (positions, rows) = base();
        let lattice = Lattice::new(rows).expect("lattice");
        let t = lattice.translation([1, -2, 0]);
        let rij = [
            positions[0][0] - positions[1][0],
            positions[0][1] - positions[1][1],
            positions[0][2] - positions[1][2],
        ];
        let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
        let production =
            (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2]).sqrt();
        let generic = pair_distance(&positions[0], &positions[1], &t);
        assert_eq!(generic.to_bits(), production.to_bits());
    }
    /// [`SEEDED_PARAM_CLASSES`] IS the set of classes whose parameter
    /// direction the seed accepts — asserted in both directions against the
    /// registry, so a class added to one and not the other fails the build
    /// rather than silently taking the finite-difference route for ever.
    ///
    /// The tangent is the cheap half of the seed (no basis, no builder), and
    /// it is the half that decides acceptance, so it is what this test asks.
    #[test]
    fn seeded_param_classes_are_exactly_the_accepted_ones() {
        let positions = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
        let accepted = |class: &'static str| -> bool {
            Direction::Param { class, index: 0 }
                .tangent(&positions, None)
                .is_ok()
        };
        for class in SEEDED_PARAM_CLASSES {
            assert!(
                accepted(class),
                "{class} is listed as seeded but its parameter direction is refused"
            );
        }
        let mut refused = 0usize;
        for entry in crate::nn::registry::implemented_classes() {
            if SEEDED_PARAM_CLASSES.contains(&entry.id) {
                continue;
            }
            assert!(
                !accepted(entry.id),
                "{} is accepted by the seed but missing from SEEDED_PARAM_CLASSES",
                entry.id
            );
            refused += 1;
        }
        // Non-vacuity: the crate still HAS unseeded classes, so the second
        // half of the assertion is doing work. The set has SHRUNK as the
        // stages landed — the analytic force-loss adjoint left `hubbard`, `fock_cscale`,
        // `aes_dipole_scale`, `spin_scale`, `increment` and `hubbard_derivs`
        // unplaced, and the remaining force-adjoint classes/4b/4c/4d placed the first four. What remains is
        // the two classes that reach the energy without ANY Jet seed and are
        // closed by other routes: `increment` (no geometry dependence at all)
        // and `hubbard_derivs` (the production third-order `dtau` family).
        // Those two are structural, so this bound should not move again;
        // lower it only alongside the class that retires.
        assert!(
            refused >= 2,
            "only {refused} classes are refused by the seed"
        );
    }
}
