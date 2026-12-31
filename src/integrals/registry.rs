// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The single energy-term registry.
//!
//! Before v0.4.0 the crate carried four hand-synchronized term lists: the
//! `record_energy!` labels inside the SCC Fock build, the
//! [`crate::calculator::EnergyBreakdown`] fields, the `--scale-term` keys of
//! the assembly-side `TermScaler`, and the CPSCF kernel-membership map in
//! `hessian::cpscf`. Adding or renaming a term meant editing all four in
//! lockstep with nothing checking the sync.
//!
//! This module declares every term ONCE, with its route through each of the
//! four surfaces, and the `#[cfg(test)]` suite at the bottom asserts the
//! sync against the actual sources (the SCF labels and scaler keys are
//! extracted from the compiled-in source text, so a drifted label fails
//! `cargo test`, not a code review).
//!
//! Since the response-framework foundation (the design) each term also carries its RESPONSE classification
//! (design §5.2 and §2.1 the registry-derived kernel classes): the polynomial degree of its energy in the
//! density matrix ([`TermDescriptor::density_polynomial_degree`]) and HOW the
//! density enters ([`PDependence`]). Both are derived properties the response
//! machinery reads instead of hand-written lists — which terms contribute to
//! the third-order kernel `g = ∂²F/∂P²` (`{degree ≥ 3} ∪ {non-polynomial}`,
//! asserted below against `response::third_derivative::third_order_kernel_channels`
//! AND against the channel markers scraped out of that module's source text,
//! so the CODE branches — not just a second hand list — have to agree), and
//! which vanish on the anti-Hermitian sector.
//!
//! The registry is data, not dispatch: the evaluation order remains the
//! explicit sequence in `charge_stage.rs` / `potential.rs` (bit-parity).

/// Where a term couples in the SCC Fock build — the DC-SCC router key
/// (the divide-and-conquer track): `ChargePotential`/`AnisotropicPotential` terms are
/// evaluated once globally per cycle from the mixed SCC variables,
/// `DensityLocal` terms are rebuilt per subsystem from local densities,
/// `FixedOperator` terms are geometry-fixed one-electron operators, and
/// `Classical` terms never touch the electronic problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermLocality {
    /// Isotropic charge-family potential: `v_sh` from the SCC variables,
    /// mapped through the shared shell→AO route.
    ChargePotential,
    /// Anisotropic multipole potential (AES moment blocks).
    AnisotropicPotential,
    /// Contracts the density matrix directly (exchange family, ACP energy).
    DensityLocal,
    /// Fixed one-electron operator (H0, ACP Fock, anisotropy).
    FixedOperator,
    /// Classical geometry-only energy (no Fock).
    Classical,
}

/// HOW the density matrix `P` enters a term's energy (design §2.1, the density-dependence classes).
///
/// This is the property the response theory reads off the registry instead
/// of a hand list: (i) which terms vanish on the ANTI-Hermitian sector
/// (design §2.2, §8.1), (ii) the phase rule of the q-phased kernel (design §3
/// Route A: onsite = no phase, pair kernel = column-cell phase,
/// `DensityBilinear` = `(0,T)`-block local), (iii) together with
/// [`TermDescriptor::density_polynomial_degree`], the nonzero sets of the
/// higher kernels `g`/`h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PDependence {
    /// The density enters the energy ONLY through traces with real symmetric
    /// weight matrices — `Tr(P·W)` with `W` = the overlap `S` (Mulliken
    /// shell/atomic populations), the AES moment matrices `D`/`Q`
    /// (atomic dipoles/quadrupoles), ACP projector products — i.e. through
    /// symmetric dual populations. Consequence, read directly off the
    /// definition: for an antisymmetric `δP` every such trace is zero
    /// (`Tr(A·W) = 0` for `A` antisymmetric, `W` symmetric), so the FIRST-ORDER
    /// response of every `SymmetricDualPopulation` term to the imaginary
    /// perturbations `δP = iA` vanishes — the anti-Hermitian sector sees only
    /// the direct exchange (design §2.2, §8.1). The whole charge family, AES,
    /// ALPB, the external field, the charge-coupled repulsion and the D4 SCF
    /// charge channel are here.
    SymmetricDualPopulation,
    /// Enters through the diagonal Mulliken occupations of the SPIN density
    /// `P^α − P^β` (the shell magnetizations); like the symmetric dual
    /// populations it vanishes on an antisymmetric `δP`.
    SpinPopulation,
    /// Bilinear/polynomial in `P` itself (`⟨P, K[P]⟩` forms: the exchange
    /// family). Does NOT vanish on the anti-Hermitian sector — this is the
    /// `K_anti` of design §2.2.
    DensityBilinear,
    /// The term's OPERATOR is density-independent: classical geometry terms,
    /// and the fixed one-electron operators (`H0`, its anisotropy, ACP),
    /// whose energies `Tr(P·H)` are linear in `P` through an operator that
    /// does not itself depend on `P` (`dF/dP = 0`; they are RHS-only in the
    /// CPSCF). `eht_h0` is therefore `None`, not `SymmetricDualPopulation`:
    /// the classification is about the term's own density dependence, and
    /// `H0` has none.
    None,
}

/// One term's route through every user-facing and solver-facing surface.
#[derive(Clone, Copy, Debug)]
pub struct TermDescriptor {
    /// Stable identifier (doc/reporting key).
    pub id: &'static str,
    /// `record_energy!` label inside the SCC Fock build (`None` for terms
    /// that only exist at assembly level: increment, classical repulsion,
    /// H0, neutral dispersion, spin).
    pub scf_label: Option<&'static str>,
    /// The [`crate::calculator::EnergyBreakdown`] component this term's
    /// energy is reported under.
    pub breakdown: &'static str,
    /// The `--scale-term` key group that scales this term (`None` for the
    /// SCF-internal exchange sublabels folded into the unified build).
    pub scaler: Option<&'static str>,
    /// Prefix of the matching `hessian::cpscf::scf_fock_kernel_membership`
    /// entry name (`None` for pure-reporting rows).
    pub kernel_membership_prefix: Option<&'static str>,
    /// DC-SCC routing class.
    pub locality: TermLocality,
    /// Polynomial degree of the term's ENERGY in the density matrix `P`
    /// (design §5.2): `Some(0)` density-independent, `Some(1)` linear through a
    /// fixed operator or a fixed coupling (constant Fock, `dF/dP = 0`),
    /// `Some(n)` for the charge orders (`q(P)` linear ⇒ `q^n` is degree `n`)
    /// and the exchange family, `None` = NOT polynomial (the first-order
    /// onsite switch `S(q)`, the D4 SCF `ζ(q)` weights). The third-order
    /// kernel `g = ∂²F/∂P²` is nonzero exactly on `{degree ≥ 3} ∪ {None}`
    /// and the fourth-order `h` on `{degree ≥ 4} ∪ {None}`.
    pub density_polynomial_degree: Option<u8>,
    /// How `P` enters the energy ([`PDependence`]).
    pub p_dependence: PDependence,
}

/// Every energy term of the g-xTB model, in report order.
pub fn term_registry() -> &'static [TermDescriptor] {
    use TermLocality::*;
    &[
        TermDescriptor {
            id: "increment",
            scf_label: None,
            breakdown: "increment",
            scaler: Some("increment"),
            kernel_membership_prefix: None,
            locality: Classical,
            density_polynomial_degree: Some(0),
            p_dependence: PDependence::None,
        },
        TermDescriptor {
            id: "repulsion.classical",
            scf_label: None,
            breakdown: "repulsion",
            scaler: Some("repulsion"),
            kernel_membership_prefix: Some("repulsion (classical"),
            locality: Classical,
            density_polynomial_degree: Some(0),
            p_dependence: PDependence::None,
        },
        // `zeff_A(q_A)` is LINEAR in the Mulliken atomic charge, so the
        // charge-coupled repulsion energy is quadratic in P (third
        // P-derivative zero — `third_derivative.rs` channel map).
        TermDescriptor {
            id: "repulsion.charge",
            scf_label: Some("charge.repulsion"),
            breakdown: "repulsion",
            scaler: Some("repulsion"),
            kernel_membership_prefix: Some("charge.repulsion"),
            locality: ChargePotential,
            density_polynomial_degree: Some(2),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        TermDescriptor {
            id: "eht_h0",
            scf_label: None,
            breakdown: "eht_h0",
            scaler: Some("eht_h0"),
            kernel_membership_prefix: Some("H0 (EHT"),
            locality: FixedOperator,
            density_polynomial_degree: Some(1),
            p_dependence: PDependence::None,
        },
        TermDescriptor {
            id: "eht_h0.anisotropy",
            scf_label: None,
            breakdown: "eht_h0",
            scaler: Some("eht_h0"),
            kernel_membership_prefix: Some("H0 anisotropy"),
            locality: FixedOperator,
            density_polynomial_degree: Some(1),
            p_dependence: PDependence::None,
        },
        TermDescriptor {
            id: "acp",
            scf_label: Some("acp"),
            breakdown: "acp",
            scaler: Some("acp"),
            kernel_membership_prefix: Some("acp ("),
            locality: FixedOperator,
            density_polynomial_degree: Some(1),
            p_dependence: PDependence::None,
        },
        // `E = Σ_s μ_s S(q_A) q_s` with the onsite switch `S` a smooth
        // non-polynomial function of the atomic charge ⇒ NOT polynomial in P;
        // present in every higher kernel (`d2switch`/`d3switch` chains).
        TermDescriptor {
            id: "charge.first_onsite",
            scf_label: Some("charge.first_onsite"),
            breakdown: "first_order_charge",
            scaler: Some("charge"),
            kernel_membership_prefix: Some("charge.first_onsite"),
            locality: ChargePotential,
            density_polynomial_degree: None,
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        // AUDITED against the Fock builder (the response-framework foundation): the energy is
        // `−Σ_{i,j: A(i)≠A(j)} q_i Δρ^ref_j γ2_ji`
        // (`formula::charge::first_order_offsite_energy_potential_gradient_impl`,
        // called from `charge_stage.rs` with the Mulliken shell charges and
        // `first_order_delta_reference`, a FIXED reference-population vector).
        // `q_i` is linear in P and `Δρ^ref` does not depend on P, so the
        // energy is LINEAR in P and its shell potential
        // `v_i = −Σ_j Δρ^ref_j γ2_ji` is a constant — degree 1, not the
        // provisional 2 of design §5.2. Its `scf_fock_kernel_membership` row
        // stays `KernelDensityDependent` only in the sense that the FD kernel
        // action differentiates the summed `G[P]` it is part of; the
        // contribution is identically zero.
        TermDescriptor {
            id: "charge.first_offsite",
            scf_label: Some("charge.first_offsite"),
            breakdown: "first_order_charge",
            scaler: Some("charge"),
            kernel_membership_prefix: Some("charge.first_offsite"),
            locality: ChargePotential,
            density_polynomial_degree: Some(1),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        TermDescriptor {
            id: "charge.second",
            scf_label: Some("charge.second"),
            breakdown: "second_order_charge",
            scaler: Some("charge"),
            kernel_membership_prefix: Some("charge.second ("),
            locality: ChargePotential,
            density_polynomial_degree: Some(2),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        TermDescriptor {
            id: "charge.second_reference",
            scf_label: Some("charge.second_reference"),
            breakdown: "second_order_charge",
            scaler: Some("charge"),
            kernel_membership_prefix: Some("charge.second_reference"),
            locality: ChargePotential,
            density_polynomial_degree: Some(2),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        TermDescriptor {
            id: "charge.third_onsite",
            scf_label: Some("charge.third_onsite"),
            breakdown: "third_order_charge",
            scaler: Some("charge"),
            kernel_membership_prefix: Some("charge.third_onsite"),
            locality: ChargePotential,
            density_polynomial_degree: Some(3),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        TermDescriptor {
            id: "charge.third_twobody",
            scf_label: Some("charge.third_twobody"),
            breakdown: "third_order_charge",
            scaler: Some("charge"),
            kernel_membership_prefix: Some("charge.third_twobody"),
            locality: ChargePotential,
            density_polynomial_degree: Some(3),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        TermDescriptor {
            id: "charge.fourth",
            scf_label: Some("charge.fourth"),
            breakdown: "fourth_order_charge",
            scaler: Some("charge"),
            kernel_membership_prefix: Some("charge.fourth"),
            locality: ChargePotential,
            density_polynomial_degree: Some(4),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        // VERDICT on the design §5.2 "awaiting a registry decision" question (the response-framework foundation audit of
        // `integrals::aes_build` + `formula::multipole`): the atomic
        // multipoles are linear contractions of P (`build_aes_atomic_multipoles`:
        // Mulliken charge, `Tr(P·D_A)`, `Tr(P·Q_A)`), the pair energy is
        // bilinear in the moments (`q·μ`, `μ·μ`, `q·Θ` legs), and the damping
        // `f_n(r; r0_AB)` with its radii (`aes_multipole_pair_radius`, the
        // CN-only dipole-leg scale `S_μ(A)`) is density-INDEPENDENT ⇒ the AES
        // energy is exactly QUADRATIC in P: degree 2, linear kernel, third
        // P-derivative zero. AES is therefore NOT a third-order kernel
        // channel — consistent with `third_derivative.rs` and asserted by the
        // registry/`third_order_kernel_channels` sync test below. The earlier plan
        // "q-dependent damping" candidate does not exist in this code.
        TermDescriptor {
            id: "aes",
            scf_label: Some("aes"),
            breakdown: "aes_multipole",
            scaler: Some("aes_multipole"),
            kernel_membership_prefix: Some("aes ("),
            locality: AnisotropicPotential,
            density_polynomial_degree: Some(2),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        // `E = ½ Σ_s W_s m_s²` with the shell magnetization
        // `m_s(P^α − P^β)` linear in the spin density.
        TermDescriptor {
            id: "spin",
            scf_label: None,
            breakdown: "spin",
            scaler: Some("spin"),
            kernel_membership_prefix: Some("spin polarization"),
            locality: ChargePotential,
            density_polynomial_degree: Some(2),
            p_dependence: PDependence::SpinPopulation,
        },
        // `−F·(Σ_A q_A(P) R_A + Σ_A μ_A(P))`: linear in P through the Mulliken
        // charges and AES dipoles, constant Fock per unit field.
        TermDescriptor {
            id: "external_field",
            scf_label: Some("external_field"),
            breakdown: "external_field",
            scaler: Some("external_field"),
            kernel_membership_prefix: Some("external_field"),
            locality: ChargePotential,
            density_polynomial_degree: Some(1),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        // `E_Z = shift·(N_α − N_β)` with `shift = −(g_e μ_B/2)|B|`, i.e. the
        // spin population contracted with a FIXED operator that is a multiple
        // of the (phased) metric — degree 1 with a constant Fock, exactly like
        // `external_field`. It exists only inside the finite-`B` OPEN-SHELL
        // Hamiltonian (`magnetic::field`), which is why `scf_label` is `None`:
        // the term is not one of `charge_stage`/`potential`'s `record_energy!`
        // rows.
        //
        // `scaler: None` and `kernel_membership_prefix: None` are both
        // STRUCTURAL, not gaps. There is no `--scale-term` key because the
        // coupling is switched with `MagneticFieldOptions::include_spin_zeeman`
        // (a different Hamiltonian, not a scaled term), and there is no CPSCF
        // kernel row because `∂F/∂P = 0` for a constant operator AND because
        // the finite-`B` complex Hamiltonian has no CPSCF at all — claiming a
        // membership prefix no kernel implements is the silent gap the sync
        // test exists to prevent.
        // The ORBITAL magnetic model extension `T^mag =
        // <mu_B|(p + A/c)^2/2|nu_B> - <mu|p^2/2|nu>` (design §8.1), the
        // London-phased kinetic block of a finite-`B` run. It has its own
        // breakdown slot beside `spin_zeeman` because the two are different
        // physical terms, and it is present at `N_α = N_β` where the Zeeman
        // term is a structural zero — which is exactly why its
        // `p_dependence` is a SymmetricDualPopulation and not a
        // SpinPopulation.
        //
        // `scf_label`, `scaler` and `kernel_membership_prefix` are `None` for
        // the same three structural reasons `spin_zeeman`'s are: the term
        // exists only inside `magnetic::field`'s Hamiltonian rather than in
        // `charge_stage`/`potential`'s `record_energy!` rows; it is switched
        // by choosing that Hamiltonian, not by scaling a term; and the
        // finite-`B` complex Hamiltonian has no CPSCF, so a membership prefix
        // would name a kernel that does not exist.
        //
        // Added: the slot had been an `EnergyBreakdown` component
        // with NO registry row since the `T^mag` extension landed, which kept
        // `registry_matches_energy_breakdown_components` red at HEAD until the
        // first full `cargo test --lib` of this change ran it.
        TermDescriptor {
            id: "magnetic_orbital",
            scf_label: None,
            breakdown: "magnetic_orbital",
            scaler: None,
            kernel_membership_prefix: None,
            locality: FixedOperator,
            density_polynomial_degree: Some(1),
            // `PDependence::None`, NOT `SymmetricDualPopulation`. The
            // classification is about the TERM'S OWN density dependence, and
            // `T^mag` has none: it is a fixed one-electron operator whose
            // energy `Tr(P·T^mag)` is linear in `P` with `dF/dP = 0`, exactly
            // the distinction the enum's own docs draw for `eht_h0`. The first
            // draft of this row said `SymmetricDualPopulation` and
            // `population_terms_are_at_least_quadratic_or_non_polynomial`
            // caught it: a degree-1 POPULATION coupling has to be one of the
            // three audited ones, and this is not a population coupling at all.
            p_dependence: PDependence::None,
        },
        TermDescriptor {
            id: "spin_zeeman",
            scf_label: None,
            breakdown: "spin_zeeman",
            scaler: None,
            kernel_membership_prefix: None,
            locality: FixedOperator,
            density_polynomial_degree: Some(1),
            p_dependence: PDependence::SpinPopulation,
        },
        TermDescriptor {
            id: "solvation.alpb",
            scf_label: Some("solvation"),
            breakdown: "solvation",
            scaler: Some("solvation"),
            // No CPSCF kernel row yet: the ALPB Hessian is its own step, and
            // claiming a membership prefix that no kernel implements would let
            // a periodic-style silent gap through the very sync test that
            // exists to prevent it.
            kernel_membership_prefix: None,
            locality: ChargePotential,
            density_polynomial_degree: Some(2),
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        // A smooth bounded function of the Mulliken charges and moments, not a
        // polynomial (`nn::density`).
        TermDescriptor {
            id: "nn_density",
            scf_label: Some("nn_density"),
            breakdown: "nn_density",
            scaler: None,
            kernel_membership_prefix: None,
            locality: ChargePotential,
            density_polynomial_degree: None,
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        // Exchange: `E = ½⟨P, K_{λ(q(P))}[P]⟩` with λ affine in the shell
        // charges ⇒ cubic in P (the `restricted_g_matrix` unified-exchange
        // channel); the MFX/BOCORR/OFX sublabels are parts of that one build.
        TermDescriptor {
            id: "exchange.unified",
            scf_label: Some("unified_kfock"),
            breakdown: "fock_mfx",
            scaler: Some("exchange"),
            kernel_membership_prefix: Some("mfx ("),
            locality: DensityLocal,
            density_polynomial_degree: Some(3),
            p_dependence: PDependence::DensityBilinear,
        },
        TermDescriptor {
            id: "exchange.mfx",
            scf_label: Some("mfx"),
            breakdown: "fock_mfx",
            scaler: Some("exchange"),
            kernel_membership_prefix: Some("mfx ("),
            locality: DensityLocal,
            density_polynomial_degree: Some(3),
            p_dependence: PDependence::DensityBilinear,
        },
        TermDescriptor {
            id: "exchange.bocorr",
            scf_label: Some("bocorr"),
            breakdown: "fock_mfx",
            scaler: Some("exchange"),
            kernel_membership_prefix: Some("mfx ("),
            locality: DensityLocal,
            density_polynomial_degree: Some(3),
            p_dependence: PDependence::DensityBilinear,
        },
        TermDescriptor {
            id: "exchange.ofx",
            scf_label: Some("ofx"),
            breakdown: "onsite_ofx",
            scaler: Some("exchange"),
            kernel_membership_prefix: Some("ofx ("),
            locality: DensityLocal,
            density_polynomial_degree: Some(3),
            p_dependence: PDependence::DensityBilinear,
        },
        // Pure quadratic in P (constant level-shift kernel): cancels in the
        // affine-λ difference of the third-order exchange channel.
        TermDescriptor {
            id: "exchange.vsh",
            scf_label: Some("ofx_vsh_exchange"),
            breakdown: "onsite_vsh",
            scaler: Some("exchange"),
            kernel_membership_prefix: Some("vsh ("),
            locality: DensityLocal,
            density_polynomial_degree: Some(2),
            p_dependence: PDependence::DensityBilinear,
        },
        // Charge-dependent reference weights `ζ(q_A)` (tanh/exp form) ⇒ NOT
        // polynomial in P (CN frozen under a density perturbation).
        TermDescriptor {
            id: "dispersion.d4_scf",
            scf_label: Some("charge.d4"),
            breakdown: "d4srev",
            scaler: Some("dispersion"),
            kernel_membership_prefix: Some("charge.d4"),
            locality: ChargePotential,
            density_polynomial_degree: None,
            p_dependence: PDependence::SymmetricDualPopulation,
        },
        TermDescriptor {
            id: "dispersion.geometry",
            scf_label: None,
            breakdown: "dispersion",
            scaler: Some("dispersion"),
            kernel_membership_prefix: Some("d4 two-body"),
            locality: Classical,
            density_polynomial_degree: Some(0),
            p_dependence: PDependence::None,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::cpscf::ScfFockKernelClass;
    use std::collections::BTreeSet;

    /// Labels actually recorded by the SCC Fock build, extracted from the
    /// compiled-in sources so a drifted call site fails the test.
    fn source_scf_labels() -> BTreeSet<String> {
        let sources = [
            include_str!("charge_stage.rs"),
            include_str!("potential.rs"),
        ];
        let mut labels = BTreeSet::new();
        for source in sources {
            for chunk in source.split("record_energy!(").skip(1) {
                // record_energy!("label", value) — take the first string literal.
                if let Some(open) = chunk.find('"') {
                    let rest = &chunk[open + 1..];
                    if let Some(close) = rest.find('"') {
                        labels.insert(rest[..close].to_string());
                    }
                }
            }
        }
        labels
    }

    /// Every `GCHANNEL` marker in the third-derivative kernel source, as
    /// `(registry id, byte offset)` in file order. The markers sit on the code
    /// branches that actually implement each third-order channel
    /// (`charge_d2v_vectors` for the charge family and D4,
    /// `restricted_g_matrix` for the unified exchange build), so this scrape —
    /// unlike a second hand-written list — cannot silently drift from the
    /// kernel it describes.
    fn source_g_channel_markers() -> Vec<(String, usize)> {
        const MARKER: &str = "GCHANNEL:";
        let source = include_str!("../response/third_derivative.rs");
        let mut markers = Vec::new();
        let mut cursor = 0usize;
        while let Some(hit) = source[cursor..].find(MARKER) {
            let start = cursor + hit;
            let rest = &source[start + MARKER.len()..];
            // The id is the remainder of the marker's own line.
            let id = rest.lines().next().unwrap_or("").trim();
            assert!(
                !id.is_empty()
                    && id.chars().all(|c| {
                        c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '_'
                    }),
                "malformed channel marker id {id:?} at byte {start} of \
                 response/third_derivative.rs — write it as \
                 `// <marker>: <registry id>` on its own line"
            );
            markers.push((id.to_string(), start));
            cursor = start + MARKER.len();
        }
        markers
    }

    /// The deduplicated, sorted channel ids scraped from the kernel source.
    fn source_g_channels() -> BTreeSet<String> {
        source_g_channel_markers()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// Every `HCHANNEL` marker in the FOURTH-derivative kernel source, as
    /// `(registry id, byte offset)` in file order — the analytic γ sibling of
    /// [`source_g_channel_markers`]. The markers sit on the branches of
    /// `charge_d3v_trilinear` that implement each fourth-order channel.
    fn source_h_channel_markers() -> Vec<(String, usize)> {
        const MARKER: &str = "HCHANNEL:";
        let source = include_str!("../response/fourth_kernel.rs");
        let mut markers = Vec::new();
        let mut cursor = 0usize;
        while let Some(hit) = source[cursor..].find(MARKER) {
            let start = cursor + hit;
            let rest = &source[start + MARKER.len()..];
            let id = rest.lines().next().unwrap_or("").trim();
            assert!(
                !id.is_empty()
                    && id.chars().all(|c| {
                        c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '_'
                    }),
                "malformed channel marker id {id:?} at byte {start} of \
                 response/fourth_kernel.rs — write it as `// <marker>: <registry id>` on its \
                 own line"
            );
            markers.push((id.to_string(), start));
            cursor = start + MARKER.len();
        }
        markers
    }

    /// The deduplicated, sorted channel ids scraped from the fourth-order
    /// kernel source.
    fn source_h_channels() -> BTreeSet<String> {
        source_h_channel_markers()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// `only in left` / `only in right` for an assertion message.
    fn symmetric_difference(left: &BTreeSet<String>, right: &BTreeSet<String>) -> String {
        let only_left: Vec<&str> = left.difference(right).map(String::as_str).collect();
        let only_right: Vec<&str> = right.difference(left).map(String::as_str).collect();
        format!("only in left: {only_left:?}; only in right: {only_right:?}")
    }

    fn source_scaler_keys() -> BTreeSet<String> {
        let source = include_str!("../calculator/assembly.rs");
        let mut keys = BTreeSet::new();
        for chunk in source.split("scaler.apply(").skip(1) {
            if let Some(open) = chunk.find('"') {
                let rest = &chunk[open + 1..];
                if let Some(close) = rest.find('"') {
                    keys.insert(rest[..close].to_string());
                }
            }
        }
        keys
    }

    #[test]
    fn registry_matches_scf_record_energy_labels() {
        let registry: BTreeSet<String> = term_registry()
            .iter()
            .filter_map(|term| term.scf_label.map(str::to_string))
            .collect();
        let source = source_scf_labels();
        assert_eq!(
            registry, source,
            "registry scf_label set != record_energy! labels in \
             charge_stage.rs/potential.rs — register the term (left: registry, \
             right: source)"
        );
    }

    #[test]
    fn registry_matches_energy_breakdown_components() {
        // The one component that is listed only when it is not zero.
        let breakdown = crate::calculator::EnergyBreakdown {
            nn_density: 1.0,
            ..Default::default()
        };
        let components: BTreeSet<String> = breakdown
            .components()
            .iter()
            .map(|(name, _)| name.to_string())
            .collect();
        let registry: BTreeSet<String> = term_registry()
            .iter()
            .map(|term| term.breakdown.to_string())
            .collect();
        assert_eq!(
            registry, components,
            "registry breakdown set != EnergyBreakdown::components() labels"
        );
        // total() must sum exactly the components() fields; components() is
        // the single source for the per-term reports, so pin its arity too.
        // 17 → 18 with `spin_zeeman`, the finite-`B` OPEN-SHELL
        // Zeeman coupling. It gets its OWN slot rather than sharing
        // `external_field` with the declared `T^mag` extension: two different
        // physical terms summed into one number is the quiet hybrid the
        // magnetic track refuses elsewhere by name.
        // 18 → 19: `magnetic_orbital` was an
        // `EnergyBreakdown` component with no registry row from the day the
        // `T^mag` extension landed. Its sibling `spin_zeeman` got both a row
        // and this pin; the orbital term got neither, which
        // left this test red at HEAD until the first full `cargo test --lib`
        // ran it.
        // 19 → 20: `nn_density`, a model with a density head.
        assert_eq!(breakdown.components().len(), 20);
    }

    /// THE CLI'S PER-TERM REPORT PRINTS EVERY COMPONENT.
    ///
    /// `cli.rs`'s energy report is a HAND-WRITTEN list of `println!` lines, not
    /// a loop over [`crate::calculator::EnergyBreakdown::components`] — the
    /// formats differ per term (`solvation` carries a kcal/mol restatement,
    /// `electronic_entropy` is conditional), and the printed text is an API
    /// (design §11c), so it is not free to reorder. That makes it the one surface
    /// where a new component can be added to `total()` and NOT printed, leaving
    /// a per-term list that does not sum to the total it sits under — a report
    /// nobody can check.
    ///
    /// That is not hypothetical: adding `spin_zeeman` did exactly
    /// this, and the CH3 radical at `|B| = 1.23` a.u. printed terms summing to
    /// 4.503606801e-3 Eh less than its own `total` line. A source-text scan
    /// (the [`crate::features`] idiom) is what catches it.
    #[test]
    fn the_cli_energy_report_prints_every_breakdown_component() {
        let source = include_str!("../cli.rs");
        let breakdown = crate::calculator::EnergyBreakdown {
            nn_density: 1.0,
            ..Default::default()
        };
        let mut missing = Vec::new();
        for (label, _) in breakdown.components() {
            // Every line has the shape `println!("<label> = {…", …)`; matching
            // the opening brace of the format spec keeps `spin` from matching
            // `spin_zeeman`'s line and vice versa.
            if !source.contains(&format!("\"{label} = {{")) {
                missing.push(label);
            }
        }
        assert!(
            missing.is_empty(),
            "these EnergyBreakdown components are summed into total() but never printed by \
             cli.rs's energy report, so its per-term list does not add up: {missing:?}"
        );
        // NON-VACUITY of the scan itself: a label that is NOT a component must
        // not be found, or the `contains` test would be satisfied by anything.
        assert!(
            !source.contains("\"not_an_energy_term = {"),
            "the scanner's shape no longer discriminates"
        );
    }

    #[test]
    fn registry_matches_term_scaler_keys() {
        let registry: BTreeSet<String> = term_registry()
            .iter()
            .filter_map(|term| term.scaler.map(str::to_string))
            .collect();
        let source = source_scaler_keys();
        assert_eq!(
            registry, source,
            "registry scaler set != scaler.apply(\"...\") keys in assembly.rs"
        );
    }

    #[test]
    fn registry_matches_kernel_membership_map() {
        let membership = crate::hessian::cpscf::scf_fock_kernel_membership();
        // Every registry prefix resolves to at least one membership row.
        for term in term_registry() {
            if let Some(prefix) = term.kernel_membership_prefix {
                assert!(
                    membership
                        .iter()
                        .any(|entry| entry.name.starts_with(prefix)),
                    "registry term {} points at kernel-membership prefix {prefix:?} \
                     which matches no scf_fock_kernel_membership entry",
                    term.id
                );
            }
        }
        // Every membership row is claimed by some registry term.
        for entry in &membership {
            let claimed = term_registry().iter().any(|term| {
                term.kernel_membership_prefix
                    .is_some_and(|prefix| entry.name.starts_with(prefix))
            });
            assert!(
                claimed,
                "scf_fock_kernel_membership entry {:?} is not claimed by any \
                 registry term — register it",
                entry.name
            );
        }
    }

    // ----- Response classification (design §5.2, §2.1 the registry-derived kernel classes) -------------------

    /// Registry ids that are polynomial in P or not; the third-order kernel
    /// set is `{degree ≥ 3} ∪ {None}`.
    fn registry_third_order_set() -> BTreeSet<String> {
        term_registry()
            .iter()
            // The NN density head is no shell-charge channel: both kernels
            // take it from `density_head_multilinear`.
            .filter(|term| term.id != "nn_density")
            .filter(|term| {
                term.density_polynomial_degree
                    .is_none_or(|degree| degree >= 3)
            })
            .map(|term| term.id.to_string())
            .collect()
    }

    /// (a) The channels `restricted_g_matrix` realizes (a literal list in
    /// `third_derivative.rs`) are EXACTLY the registry's third-order set. A
    /// new channel in the kernel, or a raised degree in the registry, fails
    /// here; so would putting AES (degree 2) into the kernel.
    #[test]
    fn third_order_kernel_channels_equal_registry_degree_set() {
        let kernel: BTreeSet<String> =
            crate::response::third_derivative::third_order_kernel_channels()
                .iter()
                .map(|id| id.to_string())
                .collect();
        let registry = registry_third_order_set();
        // NON-VACUITY: two empty sets compare equal. Both sides are literal
        // lists, so an accidental emptying (a filter typo, a gutted channel
        // list) must fail here rather than pass as a green no-op.
        assert!(kernel.len() >= 9, "channel list collapsed to {kernel:?}");
        assert!(
            registry.len() >= 9,
            "registry third-order set collapsed to {registry:?}"
        );
        assert_eq!(
            kernel, registry,
            "restricted_g_matrix channel list (left) != registry \
             {{degree ≥ 3}} ∪ {{non-polynomial}} (right)"
        );
        // Every channel id names a registry row (typo guard).
        let ids: BTreeSet<&str> = term_registry().iter().map(|term| term.id).collect();
        for channel in kernel.iter() {
            assert!(
                ids.contains(channel.as_str()),
                "unknown channel id {channel:?}"
            );
        }
        // The AES verdict, stated as an assertion rather than a doc line.
        let aes = term_registry()
            .iter()
            .find(|term| term.id == "aes")
            .expect("aes row");
        assert_eq!(aes.density_polynomial_degree, Some(2));
        assert!(!kernel.contains("aes"));
    }

    /// (a′) The SOURCE-DERIVED form of the sync above (design §5.2). The test
    /// above compares two HAND-WRITTEN literals, so adding a channel branch
    /// inside `restricted_g_matrix` / `charge_d2v_vectors` without editing the
    /// literal list passes green. Here the channel set is SCRAPED from the
    /// marker comments on the implementing branches themselves and asserted
    /// against both the literal and the registry, all three pairwise: a new
    /// branch without a marker, a marker without a registry row, and a raised
    /// `density_polynomial_degree` all fail here.
    #[test]
    fn source_g_channels_match_kernel_list_and_registry() {
        let markers = source_g_channel_markers();
        let scraped = source_g_channels();
        let kernel: BTreeSet<String> =
            crate::response::third_derivative::third_order_kernel_channels()
                .iter()
                .map(|id| id.to_string())
                .collect();
        let registry = registry_third_order_set();

        // NON-VACUITY: empty sets compare equal, so a renamed
        // marker, a broken splitter or a gutted list must fail here rather
        // than pass as a green no-op.
        assert!(
            !markers.is_empty(),
            "no channel markers found in response/third_derivative.rs — the \
             scraper's marker token no longer matches the source"
        );
        assert!(
            scraped.len() >= 9,
            "scraped channel set collapsed to {scraped:?}"
        );
        assert!(kernel.len() >= 9, "channel list collapsed to {kernel:?}");
        assert!(
            registry.len() >= 9,
            "registry third-order set collapsed to {registry:?}"
        );

        assert_eq!(
            scraped,
            kernel,
            "channel markers in response/third_derivative.rs (left) != \
             third_order_kernel_channels() literal (right) — {}",
            symmetric_difference(&scraped, &kernel)
        );
        assert_eq!(
            scraped,
            registry,
            "channel markers in response/third_derivative.rs (left) != registry \
             {{degree ≥ 3}} ∪ {{non-polynomial}} (right) — {}",
            symmetric_difference(&scraped, &registry)
        );
        assert_eq!(
            kernel,
            registry,
            "third_order_kernel_channels() literal (left) != registry \
             {{degree ≥ 3}} ∪ {{non-polynomial}} (right) — {}",
            symmetric_difference(&kernel, &registry)
        );

        // NEGATIVE CONTROL on marker PLACEMENT: a marker must sit on a code
        // branch, not in the module header that merely DESCRIBES the channel
        // map — otherwise the scrape would stay green while the implementing
        // branch was deleted. `charge_d2v_vectors` is the first marked
        // function in the file, so every marker offset lies past its
        // definition; the exchange group lives in `restricted_g_matrix`.
        let source = include_str!("../response/third_derivative.rs");
        let charge_fn = source
            .find("pub(crate) fn charge_d2v_vectors(")
            .expect("charge_d2v_vectors definition");
        let g_fn = source
            .find("pub(crate) fn restricted_g_matrix(")
            .expect("restricted_g_matrix definition");
        // The header check alone only rules out markers ABOVE
        // `charge_d2v_vectors`. Bound every marker on BOTH sides — past the
        // first marked function and before the test module — so a marker that
        // drifts into a doc comment or the test module cannot keep the scrape
        // green while the branch it claims to mark is gone.
        // The charge/D4 family is NOT confined to `charge_d2v_vectors` alone:
        // Second-order response's `charge_d2v_bilinear` (the native bilinear arm) carries the same
        // ids and sits after `restricted_g_matrix`, so the upper bound for that
        // family is the test module, not `restricted_g_matrix`.
        let tests_mod = source
            .find("\n#[cfg(test)]\nmod tests {")
            .expect("third_derivative.rs test module");
        let (first_id, first_offset) = markers.first().expect("at least one marker");
        assert!(
            *first_offset > charge_fn,
            "channel marker {first_id:?} at byte {first_offset} precedes the \
             charge_d2v_vectors definition at byte {charge_fn} — markers in the \
             module header do not mark any code"
        );
        for (id, offset) in &markers {
            assert!(
                *offset > charge_fn && *offset < tests_mod,
                "channel marker {id:?} at byte {offset} lies outside the \
                 implementing functions (bytes {charge_fn}..{tests_mod}) — a \
                 marker in the header or the test module marks no code"
            );
            if id.starts_with("exchange.") {
                assert!(
                    *offset > g_fn,
                    "exchange marker {id:?} at byte {offset} is outside \
                     restricted_g_matrix (definition at byte {g_fn}), which is \
                     where the unified exchange channel is built"
                );
            }
        }
        assert!(
            markers.iter().any(|(_, offset)| *offset > g_fn),
            "no channel marker lies inside restricted_g_matrix"
        );
    }

    /// Registry ids whose FOURTH `P`-derivative can be non-zero: degree ≥ 4 or
    /// non-polynomial (design §5.2 (analytic γ)).
    fn registry_fourth_order_set() -> BTreeSet<String> {
        term_registry()
            .iter()
            // The NN density head is no shell-charge channel: both kernels
            // take it from `density_head_multilinear`.
            .filter(|term| term.id != "nn_density")
            .filter(|term| {
                term.density_polynomial_degree
                    .is_none_or(|degree| degree >= 4)
            })
            .map(|term| term.id.to_string())
            .collect()
    }

    /// (a″) The analytic γ sibling of the third-order sync tests: the channels
    /// `fourth_kernel::restricted_h_trilinear` realizes — the literal list AND
    /// the `HCHANNEL` markers SCRAPED from the implementing branches — are
    /// EXACTLY the registry set `{degree ≥ 4} ∪ {non-polynomial}`.
    ///
    /// All three pairwise, so a new branch without a marker, a marker without
    /// a registry row, and a raised `density_polynomial_degree` all fail here
    /// rather than in a code review. In particular the degree-3 channels
    /// (γ3, τ3, the whole exchange family) must NOT appear: their fourth
    /// density derivative is zero by the degree argument, which is exactly
    /// what makes their absence from the kernel legitimate.
    #[test]
    fn source_h_channels_match_kernel_list_and_registry() {
        let markers = source_h_channel_markers();
        let scraped = source_h_channels();
        let kernel: BTreeSet<String> =
            crate::response::fourth_kernel::fourth_order_kernel_channels()
                .iter()
                .map(|id| id.to_string())
                .collect();
        let registry = registry_fourth_order_set();

        // NON-VACUITY: empty sets compare equal.
        assert!(
            !markers.is_empty(),
            "no channel markers found in response/fourth_kernel.rs — the scraper's marker token \
             no longer matches the source"
        );
        assert!(
            scraped.len() >= 3,
            "scraped channel set collapsed to {scraped:?}"
        );
        assert!(kernel.len() >= 3, "channel list collapsed to {kernel:?}");
        assert!(
            registry.len() >= 3,
            "registry fourth-order set collapsed to {registry:?}"
        );

        assert_eq!(
            scraped,
            kernel,
            "channel markers in response/fourth_kernel.rs (left) != \
             fourth_order_kernel_channels() literal (right) — {}",
            symmetric_difference(&scraped, &kernel)
        );
        assert_eq!(
            scraped,
            registry,
            "channel markers in response/fourth_kernel.rs (left) != registry \
             {{degree ≥ 4}} ∪ {{non-polynomial}} (right) — {}",
            symmetric_difference(&scraped, &registry)
        );
        assert_eq!(
            kernel,
            registry,
            "fourth_order_kernel_channels() literal (left) != registry \
             {{degree ≥ 4}} ∪ {{non-polynomial}} (right) — {}",
            symmetric_difference(&kernel, &registry)
        );

        // Every id names a registry row (typo guard).
        let ids: BTreeSet<&str> = term_registry().iter().map(|term| term.id).collect();
        for channel in kernel.iter() {
            assert!(
                ids.contains(channel.as_str()),
                "unknown channel id {channel:?}"
            );
        }
        // The degree-3 verdicts, as assertions rather than doc lines: `g` sees
        // them, `h` must not.
        let third_order = registry_third_order_set();
        for degree_three in [
            "charge.third_onsite",
            "charge.third_twobody",
            "exchange.unified",
        ] {
            assert!(third_order.contains(degree_three), "{degree_three} left g");
            assert!(
                !kernel.contains(degree_three),
                "{degree_three} is degree 3 and must not appear in the fourth-order kernel"
            );
        }
        assert!(
            registry.is_subset(&third_order),
            "every h channel is also a g channel"
        );

        // Marker PLACEMENT: a marker must sit on a code branch inside
        // `charge_d3v_trilinear`, not in the module header that merely
        // DESCRIBES the channel table (otherwise the scrape would stay green
        // while the implementing branch was deleted).
        let source = include_str!("../response/fourth_kernel.rs");
        let (charge_fn, end_of_charge_fn) = charge_d3v_trilinear_window(source);
        for (id, offset) in &markers {
            assert!(
                *offset > charge_fn && *offset < end_of_charge_fn,
                "channel marker {id:?} at byte {offset} lies outside charge_d3v_trilinear \
                 (bytes {charge_fn}..{end_of_charge_fn}) — a marker in the header, in a \
                 sibling function, in the doc comment between them, or in the test module \
                 marks no channel branch"
            );
        }
    }

    /// The byte window of `charge_d3v_trilinear`'s BODY in
    /// `response/fourth_kernel.rs`: its definition, and its own closing brace.
    ///
    /// The upper bound used to be the offset of the NEXT function's
    /// signature (`pub(crate) fn restricted_h_trilinear(`), which puts the
    /// twelve-line doc comment that precedes it INSIDE the accepted window —
    /// so an `HCHANNEL` marker moved into that doc comment kept the scrape
    /// green while the branch it claimed to mark was gone (a compliance review
    /// M12). The honest bound is the closing brace: a top-level `fn` is the
    /// only thing in this file that ends with `}` at column zero, so the first
    /// `"\n}\n"` after the definition IS its end.
    fn charge_d3v_trilinear_window(source: &str) -> (usize, usize) {
        const DEFINITION: &str = "pub(crate) fn charge_d3v_trilinear(";
        let charge_fn = source
            .find(DEFINITION)
            .expect("charge_d3v_trilinear definition");
        let end = charge_fn
            + source[charge_fn..]
                .find("\n}\n")
                .expect("charge_d3v_trilinear closing brace at column zero")
            + 1;
        (charge_fn, end)
    }

    /// NEGATIVE CONTROL for [`charge_d3v_trilinear_window`] (compliance
    /// 12 M12), the h-channel counterpart of the g-channel's exchange-marker
    /// placement assert.
    ///
    /// Run the real bound over a SYNTHETIC source whose marker sits exactly
    /// where the old bound accepted it — in the doc comment between
    /// `charge_d3v_trilinear`'s closing brace and the next function — and
    /// require it to fall OUTSIDE. The partner half runs the same bound over a
    /// marker inside the body and requires it INSIDE, so the fixture cannot
    /// pass by rejecting everything.
    ///
    /// A fixture rather than a mutation of the real file: this asserts the
    /// RULE, and does so without needing a source edit that the real scrape
    /// would then also see.
    #[test]
    fn the_h_channel_window_excludes_the_doc_comment_between_functions() {
        const FIXTURE: &str = "\
pub(crate) fn charge_d3v_trilinear(a: usize) -> usize {
    // HCHANNEL: charge.fourth
    let inner = 1;
    if a > 0 {
        return inner;
    }
    inner
}

/// A doc comment that merely DESCRIBES the table:
/// HCHANNEL: charge.first_onsite
pub(crate) fn restricted_h_trilinear(b: usize) -> usize {
    // HCHANNEL: dispersion.d4_scf
    b
}
";
        let (start, end) = charge_d3v_trilinear_window(FIXTURE);
        let inside = FIXTURE
            .find("HCHANNEL: charge.fourth")
            .expect("the in-body marker");
        let in_doc = FIXTURE
            .find("HCHANNEL: charge.first_onsite")
            .expect("the doc-comment marker");
        let in_sibling = FIXTURE
            .find("HCHANNEL: dispersion.d4_scf")
            .expect("the sibling-function marker");
        assert!(
            start < inside && inside < end,
            "a marker on a real branch of charge_d3v_trilinear must be INSIDE the window \
             ({start}..{end}, marker at {inside}) — the bound rejects everything and the \
             placement assert is vacuous"
        );
        assert!(
            in_doc > end,
            "a marker in the doc comment between the two functions must be OUTSIDE the \
             window ({start}..{end}, marker at {in_doc}): that is exactly the position the \
             old `find(\"pub(crate) fn restricted_h_trilinear(\")` bound accepted"
        );
        assert!(
            in_sibling > end,
            "a marker inside restricted_h_trilinear must be OUTSIDE the window \
             ({start}..{end}, marker at {in_sibling})"
        );
        // And the same rule, applied to the REAL file, still admits every real
        // marker — otherwise this fixture would be testing a bound the
        // production scrape does not use.
        let source = include_str!("../response/fourth_kernel.rs");
        let (start, end) = charge_d3v_trilinear_window(source);
        let markers = source_h_channel_markers();
        assert!(!markers.is_empty(), "no HCHANNEL markers found");
        for (id, offset) in &markers {
            assert!(
                start < *offset && *offset < end,
                "real marker {id:?} at {offset} is outside the closing-brace window \
                 ({start}..{end})"
            );
        }
    }

    /// (b) The CPSCF kernel-membership classes and `p_dependence` agree:
    /// every `KernelDensityDependent` row is density dependent in SOME way,
    /// every `NonElectronicClassical` and `RhsOnlyDensityIndependent` row
    /// has a density-independent operator, and the classical locality rows
    /// are degree 0.
    #[test]
    fn kernel_membership_classes_agree_with_p_dependence() {
        let membership = crate::hessian::cpscf::scf_fock_kernel_membership();
        for entry in &membership {
            let terms: Vec<&TermDescriptor> = term_registry()
                .iter()
                .filter(|term| {
                    term.kernel_membership_prefix
                        .is_some_and(|prefix| entry.name.starts_with(prefix))
                })
                .collect();
            assert!(
                !terms.is_empty(),
                "unclaimed membership row {:?}",
                entry.name
            );
            for term in terms {
                match entry.class {
                    ScfFockKernelClass::KernelDensityDependent => assert_ne!(
                        term.p_dependence,
                        PDependence::None,
                        "{} is in the CPSCF kernel but declares no density dependence",
                        term.id
                    ),
                    ScfFockKernelClass::NonElectronicClassical
                    | ScfFockKernelClass::RhsOnlyDensityIndependent => assert_eq!(
                        term.p_dependence,
                        PDependence::None,
                        "{} has a density-independent operator but declares {:?}",
                        term.id,
                        term.p_dependence
                    ),
                }
            }
        }
        for term in term_registry() {
            if term.locality == TermLocality::Classical {
                assert_eq!(term.density_polynomial_degree, Some(0), "{}", term.id);
                assert_eq!(term.p_dependence, PDependence::None, "{}", term.id);
            }
            if term.p_dependence == PDependence::None {
                assert!(
                    matches!(term.density_polynomial_degree, Some(0) | Some(1)),
                    "{}: a density-independent operator is degree 0 or 1, got {:?}",
                    term.id,
                    term.density_polynomial_degree
                );
            }
            if term.p_dependence == PDependence::DensityBilinear {
                assert!(
                    term.density_polynomial_degree
                        .is_some_and(|degree| degree >= 2),
                    "{}: a bilinear-in-P term is at least quadratic",
                    term.id
                );
            }
        }
    }

    /// The population-coupled rows whose energy is LINEAR in P: a fixed
    /// operator contracted with the Mulliken/AES populations (constant Fock,
    /// zero kernel). Explicit so a new linear row is a conscious addition.
    const LINEAR_POPULATION_COUPLINGS: &[&str] =
        &["charge.first_offsite", "external_field", "spin_zeeman"];

    /// (c) Population terms are never linear in P except through the fixed
    /// couplings above: every `SymmetricDualPopulation`/`SpinPopulation` row
    /// is at least quadratic or non-polynomial, and the degree-1 exceptions
    /// are exactly the audited list.
    #[test]
    fn population_terms_are_at_least_quadratic_or_non_polynomial() {
        let mut linear = BTreeSet::new();
        for term in term_registry() {
            if !matches!(
                term.p_dependence,
                PDependence::SymmetricDualPopulation | PDependence::SpinPopulation
            ) {
                continue;
            }
            match term.density_polynomial_degree {
                None | Some(2) | Some(3) | Some(4) => {}
                Some(1) => {
                    linear.insert(term.id);
                }
                other => panic!("{}: population term with degree {other:?}", term.id),
            }
        }
        let expected: BTreeSet<&str> = LINEAR_POPULATION_COUPLINGS.iter().copied().collect();
        assert_eq!(
            linear, expected,
            "degree-1 population couplings (left) != the audited list (right)"
        );
    }
}
