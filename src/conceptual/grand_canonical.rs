// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Route 1 of finite-temperature conceptual-DFT descriptors: the GRAND-CANONICAL (finite-temperature) conceptual-DFT
//! descriptors — the analytic route, and the one theory §17 made possible.
//!
//! # The physics, in the form this module implements it
//!
//! At `kT > 0` the electron count is a continuous variable and the chemical
//! potential is the Lagrange multiplier of the particle constraint on the
//! converged SCF spectrum (theory §17.1, (17.2)). Every `N`-derivative is
//! then a `μ`-derivative divided by the density of states:
//!
//! ```text
//!     μ  = ε_F                                                        (51)
//!     N(μ) = Σ_n f(ε_n; μ),   D_F := ∂N/∂μ = Σ_n Θ_n,   Θ_n := −∂f/∂ε|_{ε_n}
//!     ∂/∂N = (1/D_F) ∂/∂μ                                             (17.8)
//!     η = ∂μ/∂N = 1/D_F,   S = 1/η = D_F                              (53, 54)
//! ```
//!
//! and, because `∂f(ε_n)/∂μ = Θ_n`, the density response to one added
//! electron is the `Θ`-weighted band density:
//!
//! ```text
//!     f(r) = ∂ρ/∂N = (1/D_F) Σ_n Θ_n |ψ_n(r)|²
//!     f_A  = (1/D_F) Σ_n Θ_n q_A^{(n)},   q_A^{(n)} = Mulliken pop. of band n on A.
//! ```
//!
//! `Σ_A q_A^{(n)} = [CᵀSC]_nn = 1` exactly in the SCF's own metric, so
//! `Σ_A f_A = 1` is exact and is MEASURED rather than imposed.
//!
//! # The one-sided split, and why `f⁺` and `f⁻` exist at all here
//!
//! At `kT > 0` the density is a SMOOTH function of `N`, so `∂ρ/∂N` is single
//! valued and there is no left/right derivative to distinguish. The
//! conventional `f⁺` and `f⁻` are recovered by splitting the SAME weight at
//! the Fermi level:
//!
//! ```text
//!     f⁺_A = (1/D_F⁺) Σ_{ε_n > μ} Θ_n q_A^{(n)},   D_F⁺ = Σ_{ε_n > μ} Θ_n
//!     f⁻_A = (1/D_F⁻) Σ_{ε_n < μ} Θ_n q_A^{(n)},   D_F⁻ = Σ_{ε_n < μ} Θ_n
//! ```
//!
//! A band sitting exactly AT `μ` accepts and donates equally and is given
//! weight `½` to each side, so `D_F⁺ + D_F⁻ = D_F` with no defect to
//! explain away; the defect is measured anyway.
//!
//! This split is the reason the route joins the frozen-orbital one in the
//! cold limit. `Θ_n` decays like `e^{−|ε_n−μ|/kT}/kT`, so as `kT → 0` on a
//! gapped state the sum above `μ` is dominated by the LUMO and the sum below
//! by the HOMO: `f⁺ → q^{(LUMO)}` and `f⁻ → q^{(HOMO)}`, exponentially in
//! `1/kT`. That is a LIMIT, not an equality at finite `kT`, and the gate
//! measures the approach instead of asserting agreement.
//!
//! [`super::CondensedFukui::total`] carries the honest `∂ρ/∂N`, which is the
//! `D_F`-WEIGHTED mean of the two halves and NOT their arithmetic mean `f⁰`.
//!
//! # `Θ` comes from the crate, not from a second derivation
//!
//! [`FermiDiracSmearing::diagonal_ratio`] is written so that
//! `Θ = f_max σ(y)σ(−y)/kT` never forms `1 − σ` by subtraction (theory §17.9's
//! addendum: `1.0 - sigma` keeps three digits in the deep-occupied tail, and
//! the crossover gate measured a 2.2e-3 relative jump from exactly that) and
//! so that the degenerate limit of the PAIR ratio is reached bitwise. A second
//! copy of `σ(1−σ)/kT` here would drift from it, so there is none.
//!
//! # The hard case this route must not paper over
//!
//! On a gapped molecule at small `kT`, `D_F → 0` and `η = 1/D_F → ∞`, while
//! the Fukui numerator `Σ Θ_n q^{(n)}` vanishes on the same scale: BOTH sides
//! of every quotient go to zero. Theory §17.4's convention for that state is
//! that the constraint is vacuous and there is nothing to determine; the
//! implementation's marker for it is
//! [`crate::response::solver::FERMI_DOS_FLOOR`]. This route therefore REFUSES
//! below that floor, naming the measured `D_F` and the routes that do work
//! there ([`super::frozen_orbital`] and [`super::finite_difference`]), rather
//! than dividing two vanishing numbers and returning the ratio of their
//! rounding errors.
//!
//! Nothing about the arithmetic would complain if it did not. Measured on
//! water (gap `7.906390e-1 Eh`): `D_F = 9.815e-10 1/Eh` at
//! `kT = 1.5e-2 Eh` (accepted, `η = 1.019e9 Eh`), `2.728e-15` at
//! `kT = 1.0e-2` and `8.152e-178` at 300 K — every one of them a finite,
//! well-formed `f64` that divides without a NaN.
//!
//! # `D_F` is summed over EVERY band, not over the partial ones
//!
//! `∂N/∂μ = Σ_n Θ_n` runs over the whole spectrum.
//! [`MolecularSmearedState::partial`] — the bands that are neither full nor
//! empty at [`crate::response::solver::OCCUPATION_RESOLUTION`] — is the
//! response solver's set of DIAGONAL UNKNOWNS, and restricting the sum to it
//! is right for that problem and wrong for this one: on water at
//! `kT = 1.5e-2 Eh` the partial set is EMPTY while `D_F = 9.815e-10`, so the
//! restricted sum would be exactly zero and this route would refuse a state
//! whose descriptors are perfectly well defined. The `kT → 0` gate lives
//! entirely inside that window, so the distinction is what makes the limit
//! measurable at all. The route reports both (`fermi_dos` and
//! `partial_bands`) so a caller can see which regime it is in.

use crate::error::{GxtbError, Result};
use crate::hessian::metallic::MolecularSmearedState;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::response::perturbation::Provenance;
use crate::response::solver::{FERMI_DOS_FLOOR, FermiDiracSmearing};

use super::{
    AtomPartition, ConceptualDftReport, ConceptualRoute, RouteOutput, finish, refuse_periodic,
    scf_convergence, weighted_band_density,
};

/// Route 1: the grand-canonical conceptual-DFT descriptors of a converged,
/// Fermi-smeared, closed-shell state.
///
/// `options` must be the options `generated` was produced with: the
/// electronic temperature is read from them, and evaluating `Θ` at a
/// different `kT` than the SCF filled at would describe a different state
/// while looking identical.
///
/// # Errors
/// * [`GxtbError::NotImplemented`] with open-shell metallic DFPT for an unrestricted
///   state, and with finite-temperature conceptual-DFT descriptors for a periodic one. The open-shell case is
///   a chemical potential PER SPIN under TWO separately conserved particle
///   numbers — two constraints, two multipliers, never a shared `δμ`, which
///   would let spin flow between the channels at first order (theory §17).
///   What is refused here is this route's OWN observable: the Parr–Pearson `η`
///   of the charge routes is `∂²A/∂N_α²`, which coincides with `∂²A/∂N²|_M`
///   only on a closed shell. The open-shell quantities live in
///   [`crate::conceptual::spin::spin_conceptual_report`], which solves that
///   2×2 system and returns them as their own result type rather than as
///   extra fields here.
/// * [`GxtbError::InvalidInput`] when `kT = 0` (that is the integer path,
///   which has no Fermi-level density of states — use
///   [`super::frozen_orbital::frozen_orbital_descriptors`]), when the state
///   carries no Fock/overlap/electron count, and when the measured `D_F` (or
///   either of its halves) is at or below
///   [`crate::response::solver::FERMI_DOS_FLOOR`].
pub fn grand_canonical_descriptors(
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<ConceptualDftReport> {
    refuse_periodic(&generated.scc_potential.molecule, "grand-canonical")?;
    if generated.unrestricted_scf.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the grand-canonical conceptual-DFT descriptors for an UNRESTRICTED state: \
                      the open-shell case carries one chemical potential PER SPIN under TWO \
                      separately conserved particle numbers (two constraints, two multipliers, \
                      never a shared delta-mu, which would let spin flow between the channels at \
                      first order), so `μ`, `D_F` and the Fukui function split into charge and \
                      spin channels that the restricted formulas do not express. Those \
                      open-shell quantities ARE implemented: use \
                      `conceptual::spin::spin_conceptual_report`, which solves that 2x2 system \
                      and returns them as their own result type"
                .to_string(),
            stage: "open-shell metallic DFPT (theory §17, design §3)".to_string(),
        });
    }

    let kt = options.resolved_electronic_kt();
    if !(kt.is_finite() && kt > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the grand-canonical conceptual-DFT route needs a strictly positive electronic \
             temperature, got kT = {kt} Eh. At kT = 0 the filling is integer, D_F = ∂N/∂μ is \
             identically zero and μ is not determined by the state; the frozen-orbital route \
             (Koopmans) and the finite-difference route over N both work there"
        )));
    }

    let state = &generated.electronic_state;
    let fock = state.fock.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "grand-canonical descriptors: the state carries no converged Fock".to_string(),
        )
    })?;
    let overlap = state.overlap.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "grand-canonical descriptors: the state carries no overlap".to_string(),
        )
    })?;
    let electrons = state.electron_count.ok_or_else(|| {
        GxtbError::InvalidInput(
            "grand-canonical descriptors: the state carries no electron count".to_string(),
        )
    })?;

    // The derivative divides by the Fermi DOS. Resolve the carrier balance
    // on the converged spectrum even when the compatible SCF filling already
    // satisfies its absolute particle-number tolerance.
    let smeared = MolecularSmearedState::from_exact_filling(fock, overlap, electrons, 2.0, kt)?;
    let smearing: FermiDiracSmearing = smeared.smearing();
    let mu = smearing.fermi_level();
    let energies = smeared.energies();

    // Θ_n = −∂f/∂ε, through the crate's own evaluation (never a second copy
    // of σ(1−σ)/kT — theory §17.9).
    let theta: Vec<f64> = energies
        .iter()
        .map(|&eps| smearing.diagonal_ratio(eps))
        .collect();
    let fermi_dos: f64 = theta.iter().sum();

    // The split at μ: a band exactly at the Fermi level is shared, so the two
    // halves add back to D_F with no defect to explain.
    let mut weight_above = vec![0.0_f64; theta.len()];
    let mut weight_below = vec![0.0_f64; theta.len()];
    for (band, &value) in theta.iter().enumerate() {
        let eps = energies[band];
        if eps > mu {
            weight_above[band] = value;
        } else if eps < mu {
            weight_below[band] = value;
        } else {
            weight_above[band] = 0.5 * value;
            weight_below[band] = 0.5 * value;
        }
    }
    let dos_above: f64 = weight_above.iter().sum();
    let dos_below: f64 = weight_below.iter().sum();

    refuse_vanishing_dos("D_F", fermi_dos, mu, kt, &smeared)?;
    refuse_vanishing_dos("D_F+ (the states above μ)", dos_above, mu, kt, &smeared)?;
    refuse_vanishing_dos("D_F- (the states below μ)", dos_below, mu, kt, &smeared)?;

    let partition = AtomPartition::from_state(generated)?;
    let coefficients = smeared.coefficients();

    // Every condensed vector is a SEPARATE density, assembled from the band
    // weights and condensed once. `f⁰` and `Δf` therefore do not read `f⁺`
    // or `f⁻` at all, which is what makes the identity residuals in the
    // report a check on the condensation rather than a restatement of it.
    let normalise = |weights: &[f64], scale: f64| -> Vec<f64> {
        weights.iter().map(|value| value / scale).collect()
    };
    let above = normalise(&weight_above, dos_above);
    let below = normalise(&weight_below, dos_below);
    let mean: Vec<f64> = above
        .iter()
        .zip(below.iter())
        .map(|(up, down)| 0.5 * (up + down))
        .collect();
    let difference: Vec<f64> = above
        .iter()
        .zip(below.iter())
        .map(|(up, down)| up - down)
        .collect();
    let all = normalise(&theta, fermi_dos);

    let f_plus = partition.condense(&weighted_band_density(coefficients, &above)?)?;
    let f_minus = partition.condense(&weighted_band_density(coefficients, &below)?)?;
    let f_zero = partition.condense(&weighted_band_density(coefficients, &mean)?)?;
    let dual = partition.condense(&weighted_band_density(coefficients, &difference)?)?;
    let total = partition.condense(&weighted_band_density(coefficients, &all)?)?;

    let (converged, residual, iterations) = scf_convergence(generated);
    let mut warnings = Vec::new();
    if !converged {
        warnings.push(format!(
            "the SCF behind the grand-canonical descriptors did not converge (residual \
             {residual:.3e} after {iterations} cycles); μ is the Fermi level of the LAST \
             iterate, not of a stationary state"
        ));
    }
    // MEASURED, not assumed: the split must add back up.
    let split_defect = (dos_above + dos_below - fermi_dos).abs();
    if !(split_defect <= 1.0e-12 * fermi_dos.max(1.0)) {
        warnings.push(format!(
            "the Fermi-level DOS split does not close: D_F+ + D_F- − D_F = {split_defect:.3e} \
             against D_F = {fermi_dos:.6e} 1/Eh"
        ));
    }

    finish(RouteOutput {
        route: ConceptualRoute::GrandCanonical {
            electronic_kt: kt,
            fermi_dos,
            fermi_dos_above: dos_above,
            fermi_dos_below: dos_below,
            partial_bands: smeared.partial().len(),
        },
        // μ IS the Fermi level; η = 1/D_F (theory (17.8)).
        chemical_potential: mu,
        hardness: 1.0 / fermi_dos,
        // Deliberately absent: this route never forms an integer-electron
        // energy difference, so it computed no vertical IP or EA.
        ionisation_potential: None,
        electron_affinity: None,
        f_plus,
        f_minus,
        f_zero,
        dual,
        total: Some(total),
        electron_count: electrons as f64,
        converged,
        provenance: Provenance::from_convergence(converged, residual, iterations),
        warnings,
    })
}

/// Refuse a density of states at or below [`FERMI_DOS_FLOOR`], naming the
/// measurement and the routes that do work there.
///
/// This is an [`GxtbError::InvalidInput`] and not a `NotImplemented`
/// deliberately (design §15(h2)): it is a statement about the REFERENCE STATE —
/// a gapped molecule at this temperature has no Fermi surface — and the two
/// alternative routes in this module produce descriptors for exactly that
/// state. Writing "unimplemented" would be false about the crate.
fn refuse_vanishing_dos(
    label: &str,
    value: f64,
    mu: f64,
    kt: f64,
    smeared: &MolecularSmearedState,
) -> Result<()> {
    if value > FERMI_DOS_FLOOR {
        return Ok(());
    }
    let occupied = smeared
        .energies()
        .iter()
        .filter(|&&eps| eps < mu)
        .fold(f64::NEG_INFINITY, |acc, &eps| acc.max(eps));
    let empty = smeared
        .energies()
        .iter()
        .filter(|&&eps| eps > mu)
        .fold(f64::INFINITY, |acc, &eps| acc.min(eps));
    let gap = empty - occupied;
    Err(GxtbError::InvalidInput(format!(
        "grand-canonical conceptual descriptors: {label} = {value:.6e} 1/Eh is at or below the \
         Fermi-DOS floor {FERMI_DOS_FLOOR:.1e}. The state is GAPPED at this temperature (μ = \
         {mu:.6} Eh, kT = {kt:.4e} Eh, frontier gap {gap:.6} Eh = {:.1} kT, {} partially \
         occupied band(s)), so η = 1/D_F diverges while the Fukui numerator vanishes on the same \
         scale — both sides of every quotient go to zero and their ratio would be the ratio of \
         two rounding errors (theory §17.4). Raise the electronic temperature, or use the \
         frozen-orbital or the finite-difference route, which are defined here",
        gap / kt,
        smeared.partial().len()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn water() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    fn smeared_options(kelvin: f64) -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.electronic_kt = Some(kelvin * crate::scf::KT_PER_KELVIN);
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
        options
    }

    /// **The trap gate.** A gapped molecule at room temperature has
    /// `D_F → 0`, so `η = 1/D_F → ∞` AND the Fukui numerator vanishes; the
    /// route must REFUSE rather than divide.
    ///
    /// Measured on water at 300 K (`kT = 9.5004e-4 Eh`): zero
    /// partially occupied bands, frontier gap `0.790639 Eh = 832.2 kT`, and
    /// `D_F = 8.152495e-178 1/Eh` — finite, so it would have DIVIDED rather
    /// than produced a NaN, giving `η = 1.2e177 Eh` and a Fukui vector formed
    /// from the ratio of two numbers at `1e-178`. That is exactly the failure
    /// mode the floor exists for: nothing about the arithmetic complains. The
    /// message carries the gap in units of `kT`, which is the number that
    /// says WHY.
    ///
    /// What would still pass if the implementation returned nothing: nothing —
    /// this gate requires a specific error variant with specific text, and a
    /// route that returned `Ok` with an infinite hardness fails it.
    #[test]
    fn a_gapped_molecule_at_room_temperature_is_refused_rather_than_divided() {
        let calculator = calculator();
        let options = smeared_options(300.0);
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("smeared SCF");
        let error = grand_canonical_descriptors(&generated, &options)
            .expect_err("must refuse a gapped state");
        let text = error.to_string();
        eprintln!("finite-temperature conceptual-DFT descriptors route 1 trap: {text}");
        assert!(
            matches!(error, GxtbError::InvalidInput(_)),
            "a gapped reference state is a statement about the INPUT (design §15(h2)), and the \
             other two routes work there: {error:?}"
        );
        assert!(
            text.contains("Fermi-DOS floor"),
            "the refusal must name the floor it fired on: {text}"
        );
    }

    /// `kT = 0` is the integer path and has no `∂N/∂μ` at all.
    #[test]
    fn the_integer_path_is_refused_by_name() {
        let calculator = calculator();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        options.scf.electronic_kt = Some(0.0);
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("cold SCF");
        let error = grand_canonical_descriptors(&generated, &options)
            .expect_err("kT = 0 has no grand-canonical route");
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error:?}");
        assert!(error.to_string().contains("strictly positive"), "{error}");
    }
}
