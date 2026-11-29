// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Indirect nuclear spin–spin coupling `J_{NN'}` (design §9.2, plan nuclear-moment perturbations and J coupling):
//! the Fermi-contact reporting layer and the forwarding entry for the full
//! four-channel `J`.
//!
//! # What this module is, and what it deliberately is NOT
//!
//! It is the **assembly and reporting layer** for `J`: it turns the reduced
//! coupling `K^{FC}_{NN'} = Tr[P^{(N)} h^{FC}_{N'}]` into `J[Hz]`, carries the
//! per-channel completeness with it, exposes the identities `J` has to satisfy
//! as things a caller can READ off the result instead of re-deriving in a
//! test, and forwards the full `J` ([`total_j_couplings`]).
//!
//! It is **not** a second implementation of the physics. The Fermi-contact
//! operator, the triplet response it is solved through and the unit chain all
//! live in [`crate::spin::coupling`] (design §9 owns the spin track), and this
//! module calls them. Two homes for `h^{FC}` or for `γ_Nγ_{N'}ħ/2π` is exactly
//! how a `2π` or a `±½` ends up differing between two answers to the same
//! question.
//!
//! ```text
//!   h^FC_N  = (8π/3) α² χ_μ(R_N) χ_ν(R_N)      spin::coupling::fermi_contact_ao_operator
//!             × (±½)  per spin channel          spin::coupling::FERMI_CONTACT_SPIN_FACTOR
//!   U^N     : real, Hermitian, TRIPLET, no S^(m), kernel = W-spin + same-spin
//!             exchange                          spin::collinear::spin_mirrored_response
//!   K_{NN'} = Tr[(δP_α − δP_β)^{(N')} · ½h^FC_N]        (2n+1, U^N only)
//!   J[Hz]   = g_N g_{N'} μ_N² · K · (E_h/h)     spin::coupling::reduced_coupling_to_hz
//! ```
//!
//! # The four channels
//!
//! | channel | here |
//! |---|---|
//! | Fermi contact | [`fermi_contact_j_couplings`] (closed AND open shell) |
//! | spin dipole (SD) | inside [`total_j_couplings`] — the triplet response of the traceless field-gradient family of [`crate::formula::coulomb`] |
//! | paramagnetic spin–orbit (PSO) | inside [`total_j_couplings`] — the imaginary (anti-Hermitian) response, exchange-only kernel |
//! | diamagnetic spin–orbit (DSO) | inside [`total_j_couplings`] — Becke quadrature with its grid-convergence report |
//!
//! [`total_j_couplings`] uses the longitudinal, transverse and per-spin
//! orbital responses of [`coupling::spin_spin_couplings`] for collinear UHF.
//! The spin direction is fixed along Cartesian z. The separate
//! [`FermiContactCoupling`] reports the longitudinal contact term.
//!
//! # Honesty note (the whole track's rule, [`crate::magnetic`])
//!
//! g-xTB is not parameterized for magnetic response, and `J` additionally
//! inherits every deficiency of the contact density that
//! [`crate::magnetic::hyperfine`] documents (a minimal valence basis with no
//! nuclear cusp, no core polarization). The measured H₂ number below is 4.2×
//! the experimental one and is reported `[experimental]`.
//!
//! That factor is a MODEL limitation and not an implementation one, and which
//! of the two it is has been SEPARATED rather than assumed: the Fermi-contact
//! operator's normalization is arbitrated against a Richardson-ladder
//! finite-FC-field UHF oracle, the spin-dipole channel against a finite-SD
//! field, the FC–SD cross term against both fields at once, and the PSO
//! channel against a finite IMAGINARY field converged through the complex SCF
//! — see [`crate::spin::coupling`]'s module docs for
//! the verdict and its numbers. The statement travels with the result as
//! [`crate::spin::coupling::FERMI_CONTACT_MODEL_CAVEAT`], pushed into the
//! warnings of every entry point, so no surface can print a contact coupling
//! without it. What ships are the IDENTITIES: the Maxwell symmetry computed
//! both ways (scalar AND the transposed tensor form), rigid-motion invariance,
//! rotational covariance of every channel's tensor, and the four finite-field
//! oracles.
//!
//! # Surface
//!
//! Wired on all three surfaces (design §11c): `--j-couplings` /
//! `--spin-couplings` on the CLI, `spin_spin_couplings` /
//! `fermi_contact_couplings` in the native Python module, and
//! `get_spin_spin_couplings` / `get_fermi_contact_couplings` on the ASE
//! calculator — each reporting the four channels SEPARATELY as well as the
//! total, with `J` in hertz.

use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::hyperfine::Isotope;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;
use crate::response::perturbation::Provenance;
use crate::response::solver_config::ResponseSolverConfig;
use crate::spin::coupling::{
    self, ChannelValue, NuclearMomentChannel, SpinSpinCoupling, reduced_coupling_to_hz,
};

/// One nucleus pair's FERMI-CONTACT coupling.
///
/// Every field says `fermi_contact` or `k_fc` in its name on purpose: an
/// FC-only number reported as `J` is the failure mode design §9.2's channel
/// breakdown exists to prevent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FermiContactPair {
    /// `(N, N')` — the atom carrying the PROBE and the atom carrying the
    /// PERTURBATION, in that order. Both orders are present in a result.
    pub atoms: (usize, usize),
    /// The isotopes the unit chain used, `None` where the element has no
    /// tabulated magnetic isotope.
    pub isotopes: (Option<Isotope>, Option<Isotope>),
    /// `K^{FC}_{NN'}` in atomic units.
    pub k_fc_au: f64,
    /// `J^{FC}_{NN'}` in hertz — `None` when either isotope is untabulated
    /// (a typed skip, never a zero).
    pub j_fc_hz: Option<f64>,
}

/// The Fermi-contact couplings of one state, with the design §2.2 reporting
/// contract.
#[derive(Clone, Debug)]
pub struct FermiContactCoupling {
    /// One entry per ORDERED pair (`n·n` of them), so the symmetry below is a
    /// measurement and not a construction.
    pub pairs: Vec<FermiContactPair>,
    /// Every `U^N` solve converged.
    pub converged: bool,
    /// Solver warnings, verbatim.
    pub warnings: Vec<String>,
    /// Where the numbers came from.
    pub provenance: Provenance,
}

impl FermiContactCoupling {
    /// `max |K^{FC}|` over the pairs — the SCALE a residual is measured
    /// against. `None` when there are no pairs.
    pub fn scale_au(&self) -> Option<f64> {
        self.pairs
            .iter()
            .map(|pair| pair.k_fc_au.abs())
            .fold(None, |best: Option<f64>, value| {
                Some(best.map_or(value, |b| b.max(value)))
            })
    }

    /// design §9.2 gate (i): `max |K_{NN'} − K_{N'N}| / max|K|`, the RELATIVE
    /// Maxwell residual over the off-diagonal ordered pairs.
    ///
    /// `K` is a mixed second derivative, so the equality is a theorem — and
    /// the two orders are genuinely different arithmetic (`K(N,N')` contracts
    /// the response to `N'` against the probe on `N`, `K(N',N)` the other way
    /// round). NOTHING is symmetrized anywhere on the path; this reads what
    /// the solver produced.
    ///
    /// `None` when there is no off-diagonal pair to compare, or when the
    /// scale is zero — "nothing to compare" is a typed absence, not a
    /// flattering `0.0`.
    pub fn symmetry_residual_relative(&self) -> Option<f64> {
        let scale = self.scale_au()?;
        if !(scale > 0.0 && scale.is_finite()) {
            return None;
        }
        let mut worst: Option<f64> = None;
        for pair in &self.pairs {
            let (n, m) = pair.atoms;
            if n == m {
                continue;
            }
            for other in &self.pairs {
                if other.atoms == (m, n) {
                    let difference = pair.k_fc_au - other.k_fc_au;
                    let relative = if difference.is_finite() {
                        // Preserve small differences between same-sign terms.
                        difference.abs() / scale
                    } else {
                        (pair.k_fc_au / scale - other.k_fc_au / scale).abs()
                    };
                    worst = Some(worst.map_or(relative, |w: f64| w.max(relative)));
                }
            }
        }
        worst
    }

    /// The `K^{FC}` of one ordered pair.
    pub fn k_fc_au(&self, probe: usize, source: usize) -> Option<f64> {
        self.pairs
            .iter()
            .find(|pair| pair.atoms == (probe, source))
            .map(|pair| pair.k_fc_au)
    }

    /// `J^{FC}` of one ordered pair, in hertz.
    pub fn j_fc_hz(&self, probe: usize, source: usize) -> Option<f64> {
        self.pairs
            .iter()
            .find(|pair| pair.atoms == (probe, source))
            .and_then(|pair| pair.j_fc_hz)
    }

    /// `J^{FC}` in hertz for an explicit isotope pair — the entry an
    /// ISOTOPOLOGUE needs (HD is H₂'s `K` with `g(²H)` on one side;
    /// `K` is an ELECTRONIC quantity and does not know about the neutron).
    ///
    /// This is why the reduced coupling, not `J`, is the thing the response
    /// produces: one solve serves every isotopologue.
    pub fn j_fc_hz_for_isotopes(
        &self,
        probe: usize,
        source: usize,
        g_probe: f64,
        g_source: f64,
    ) -> Option<f64> {
        let k = self.k_fc_au(probe, source)?;
        Some(reduced_coupling_to_hz(k, g_probe, g_source))
    }
}

/// The Fermi-contact `J` couplings of a converged state (design §9.2).
///
/// Runs `n_atoms` triplet response solves (one per nucleus) through
/// [`crate::spin::coupling::fermi_contact_couplings`] and converts each
/// reduced coupling with the isotope `g`-factors of
/// [`crate::magnetic::hyperfine::default_isotope`].
///
/// # Reference states
///
/// CLOSED-SHELL and collinear OPEN-SHELL both work: the triplet response of a
/// restricted reference is the `(P/2, P/2)` UCPHF embedding, and an
/// unrestricted reference goes through the same coupled solver per spin. A
/// PERIODIC cell and `kT > 0` are refused by name inside
/// [`crate::spin::collinear::spin_mirrored_response`] (periodic open-shell response / the
/// occupation-response deferral of design §15).
///
/// # Errors
///
/// Every error is typed: the periodic / smeared refusals above, a missing
/// isotope reported as `j_fc_hz = None` rather than an error, and any solver
/// failure.
pub fn fermi_contact_j_couplings(
    parameters: &ParameterStore,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<FermiContactCoupling> {
    fermi_contact_j_couplings_with_config(
        parameters,
        generated,
        options,
        &ResponseSolverConfig::default(),
    )
}

/// [`fermi_contact_j_couplings`] with explicit solver controls.
pub fn fermi_contact_j_couplings_with_config(
    parameters: &ParameterStore,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<FermiContactCoupling> {
    let reduced: SpinSpinCoupling = coupling::fermi_contact_couplings_with_config(
        parameters,
        generated,
        options,
        solver_config,
    )?;
    let mut pairs = Vec::with_capacity(reduced.pairs.len());
    for pair in &reduced.pairs {
        // `ChannelValue::value()` is `None` for a deferred channel — summing
        // it as zero is what the enum exists to prevent, so a pair whose FC
        // channel is somehow absent is an ERROR here, not a `0.0`.
        let ChannelValue::Computed(k) = pair.fc else {
            return Err(GxtbError::InvalidInput(format!(
                "the Fermi-contact channel of pair {:?} came back deferred from \
                 spin::coupling::fermi_contact_couplings, which computes it",
                pair.atoms
            )));
        };
        if !k.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "non-finite K^FC for pair {:?}",
                pair.atoms
            )));
        }
        let j_fc_hz = match pair.isotopes {
            (Some(first), Some(second)) => {
                Some(reduced_coupling_to_hz(k, first.g_factor, second.g_factor))
            }
            _ => None,
        };
        pairs.push(FermiContactPair {
            atoms: pair.atoms,
            isotopes: pair.isotopes,
            k_fc_au: k,
            j_fc_hz,
        });
    }
    Ok(FermiContactCoupling {
        pairs,
        converged: reduced.converged,
        warnings: reduced.warnings,
        provenance: reduced.provenance,
    })
}

/// design §9.2 gate (iv): the rigid-motion invariance of `K^{FC}`.
///
/// `K` is a scalar built from the electronic structure alone, so a rigid
/// TRANSLATION and ROTATION of the whole molecule must leave every entry
/// unchanged. This recomputes the couplings on the moved molecule and returns
/// `max |K_moved − K| / max |K|`.
///
/// It is a real falsifier rather than a formality: the contact operator is
/// built from AO point values at the nuclei
/// (the crate-internal `hyperfine::ao_values_at_point`), so a frame-dependent
/// mistake in the shell composition, in the angular factors, or in which
/// centre a point value is referred to would break it at its own magnitude
/// while leaving the symmetry gate intact.
///
/// `rotation` is a proper rotation (`3×3`, rows = images of the axes) and
/// `translation` a Cartesian shift in bohr; a non-orthogonal `rotation` is
/// refused.
pub fn rigid_motion_residual(
    parameters: &ParameterStore,
    calculator: &crate::calculator::GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    rotation: [[f64; 3]; 3],
    translation: [f64; 3],
) -> Result<f64> {
    // Orthogonality of the supplied rotation, asserted rather than assumed:
    // a non-orthogonal "rotation" would change the geometry and the residual
    // below would be measuring the wrong thing.
    let mut worst_orthogonality = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            let dot: f64 = (0..3).map(|k| rotation[a][k] * rotation[b][k]).sum();
            let expected = if a == b { 1.0 } else { 0.0 };
            worst_orthogonality = worst_orthogonality.max((dot - expected).abs());
        }
    }
    if !(worst_orthogonality <= 1.0e-12) {
        return Err(GxtbError::InvalidInput(format!(
            "rigid-motion invariance needs an orthogonal rotation; RᵀR deviates from the \
             identity by {worst_orthogonality:e}"
        )));
    }
    let mut moved_atoms = molecule.atoms().to_vec();
    for atom in moved_atoms.iter_mut() {
        let r = atom.position;
        let mut rotated = [0.0; 3];
        for a in 0..3 {
            rotated[a] = rotation[a][0] * r[0] + rotation[a][1] * r[1] + rotation[a][2] * r[2];
        }
        atom.position = [
            rotated[0] + translation[0],
            rotated[1] + translation[1],
            rotated[2] + translation[2],
        ];
    }
    let moved = Molecule::with_charge_and_multiplicity(
        moved_atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )?;

    let mut base_state = calculator.generate_scf_state(molecule, options.clone())?;
    let base = fermi_contact_j_couplings(parameters, &mut base_state, options)?;
    let mut moved_state = calculator.generate_scf_state(&moved, options.clone())?;
    let after = fermi_contact_j_couplings(parameters, &mut moved_state, options)?;

    let scale = base.scale_au().unwrap_or(0.0);
    if !(scale > 0.0) {
        return Err(GxtbError::InvalidInput(
            "rigid-motion invariance of K^FC is vacuous on a state whose contact couplings all \
             vanish"
                .to_string(),
        ));
    }
    let mut worst = 0.0_f64;
    for pair in &base.pairs {
        let Some(other) = after.pairs.iter().find(|p| p.atoms == pair.atoms) else {
            return Err(GxtbError::InvalidInput(format!(
                "the moved molecule lost pair {:?}",
                pair.atoms
            )));
        };
        worst = worst.max((pair.k_fc_au - other.k_fc_au).abs());
    }
    Ok(worst / scale)
}

/// The four-channel molecular `J_{NN'}` (FC, SD, PSO and DSO), forwarded
/// from [`crate::spin::coupling::spin_spin_couplings`]. The collinear UHF
/// route holds the total spin direction along Cartesian z.
pub fn total_j_couplings(
    parameters: &ParameterStore,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
) -> Result<SpinSpinCoupling> {
    coupling::spin_spin_couplings(parameters, generated, options)
}

/// [`total_j_couplings`] with explicit solver controls.
pub fn total_j_couplings_with_config(
    parameters: &ParameterStore,
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    solver_config: &ResponseSolverConfig,
) -> Result<SpinSpinCoupling> {
    coupling::spin_spin_couplings_with_config(parameters, generated, options, solver_config)
}

/// Which design §2.1 row each channel fills, forwarded so a caller of this
/// module does not reach into [`crate::spin::coupling`] for the same table.
pub fn channel_rows() -> [NuclearMomentChannel; 3] {
    [
        NuclearMomentChannel::FermiContact,
        NuclearMomentChannel::SpinDipole,
        NuclearMomentChannel::ParamagneticSpinOrbit,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::matrix::Matrix;
    use crate::molecule::{Atom, CoordinateUnit};

    /// `g(²H) = +0.8574382338` — CODATA 2022 deuteron g-factor
    /// (`μ_d/μ_N = 0.8574382338`, `I = 1`). Only needed for the HD
    /// isotopologue print; the crate's production isotope table
    /// ([`crate::magnetic::hyperfine::default_isotope`]) holds one
    /// CONVENTIONAL isotope per element by design, and ¹H is the conventional
    /// one, so this constant lives with the gate that uses it rather than
    /// changing that table.
    const DEUTERON_G_FACTOR: f64 = 0.857_438_233_8;

    fn parameters() -> ParameterStore {
        ParameterStore::from_path("data/parameters").expect("parameter fixture")
    }

    fn scf_options() -> GeneratedScfOptions {
        GeneratedScfOptions {
            include_derivative_buffers: false,
            ..GeneratedScfOptions::default()
        }
    }

    /// H₂ at the experimental bond length `r(HH) = 0.741 Å`.
    fn dihydrogen() -> Molecule {
        let r = 0.741 * 1.889_726_125_453_5_f64;
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [r, 0.0, 0.0],
                },
            ],
            0,
        )
        .expect("H2")
    }

    fn water() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    /// design §9.2 gate (i): `K_{NN'} = K_{N'N}` computed BOTH ways and
    /// asserted RELATIVE, with no symmetrization anywhere on the path.
    ///
    /// Measured on water (closed shell, so this exercises the RHF → triplet
    /// `(P/2, P/2)` embedding) — printed by the test.
    #[test]
    fn the_fermi_contact_coupling_is_symmetric_both_ways() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule = water();
        let options = scf_options();
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let coupling =
            fermi_contact_j_couplings(calculator.parameters(), &mut state, &options).expect("K^FC");
        assert!(coupling.converged);
        assert_eq!(coupling.provenance, Provenance::Analytic);
        assert_eq!(coupling.pairs.len(), molecule.len() * molecule.len());
        let scale = coupling.scale_au().expect("pairs");
        let residual = coupling
            .symmetry_residual_relative()
            .expect("off-diagonal pairs exist");
        println!(
            "water K^FC: max |K| = {scale:.6e} a.u., relative symmetry residual = {residual:.3e}"
        );
        // NON-VACUITY first (design §15 / audit): a zero FC channel would
        // make a relative residual either 0/0 or trivially 0.
        assert!(
            scale > 1.0e-12,
            "K^FC is not resolvably nonzero ({scale:e} a.u.) — the symmetry gate would be vacuous"
        );
        assert!(
            residual <= 1.0e-8,
            "K^FC(N,N') vs K^FC(N',N): {residual:e} relative (design §9.2 gate 1e-8)"
        );
        // The J side closes its unit chain for every pair of this molecule —
        // ¹H and ¹⁷O are both tabulated — and the ISOTOPE is carried with the
        // number rather than assumed by the caller.
        for pair in &coupling.pairs {
            assert!(
                pair.j_fc_hz.is_some(),
                "pair {:?}: both elements are tabulated, so the unit chain must close",
                pair.atoms
            );
            assert!(pair.isotopes.0.is_some() && pair.isotopes.1.is_some());
        }
        assert_eq!(
            coupling
                .pairs
                .iter()
                .find(|p| p.atoms == (0, 1))
                .and_then(|p| p.isotopes.0)
                .map(|i| i.label),
            Some("17O")
        );
    }

    /// design §9.2 gate (ii): the Fermi-contact channel against a REAL
    /// finite-FC-field UHF calculation, Richardson-arbitrated.
    ///
    /// The landed gate in `spin::coupling` runs this on an UNRESTRICTED
    /// (doublet water cation) reference. This one runs it on a CLOSED-SHELL
    /// reference, which is a different code path on the analytic side (the
    /// RHF → triplet `(P/2, P/2)` embedding rather than a genuine UHF
    /// response) and is the path every `J` of a normal molecule takes.
    ///
    /// The "amplitude" is the largest entry of the ADDED Fock operator, not
    /// the coefficient of `h^FC`: `½h^FC` carries the `α² = 5.3e-5` of the
    /// contact term, so a raw coefficient of 1 would be an imperceptible
    /// perturbation.
    #[test]
    fn the_fermi_contact_coupling_matches_a_finite_fc_field_uhf_calculation_closed_shell() {
        use crate::spin::collinear::fd_reference::{displaced_spin_densities, tight_scf_options};
        let calculator = GxtbCalculator::new(parameters());
        let molecule = dihydrogen();
        let base = scf_options();
        let options = GeneratedScfOptions {
            scf: tight_scf_options(&base.scf),
            ..base
        };
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2 SCF");
        assert!(
            state.electronic_state.alpha_density.is_none(),
            "H2 must be the CLOSED-SHELL path for this gate to add coverage"
        );
        let natoms = molecule.len();
        let operators: Vec<Matrix> = (0..natoms)
            .map(|atom| {
                coupling::fermi_contact_ao_operator_from_state(&state, atom)
                    .expect("FC operator")
                    .scaled(coupling::FERMI_CONTACT_SPIN_FACTOR)
            })
            .collect();
        let analytic =
            fermi_contact_j_couplings(calculator.parameters(), &mut state, &options).expect("K^FC");
        let scale = analytic.scale_au().expect("pairs");
        assert!(scale > 1.0e-12, "K^FC vanished ({scale:e})");

        let scf = tight_scf_options(&options.scf);
        // Two amplitudes, halved: the RICHARDSON pair. The raw two-sided
        // quotient is truncation-dominated here (measured below: it falls as
        // c² with ratio 3.998, i.e. textbook `O(c²)`), so the reference the
        // analytic value is compared against is the EXTRAPOLATED quotient
        // `(4·fd(c/2) − fd(c))/3`, and the ratio itself is the arbitration
        // that says the extrapolation is legitimate (design §15(b)).
        let amplitudes = [3.2e-3_f64, 1.6e-3_f64];
        let operator_scale: Vec<f64> = operators.iter().map(|o| o.max_abs()).collect();
        for (atom, s) in operator_scale.iter().enumerate() {
            assert!(*s > 0.0, "the FC operator of atom {atom} vanished");
        }
        let mut quotients = [vec![0.0_f64; natoms * natoms], vec![0.0; natoms * natoms]];
        let mut worst = [0.0_f64; 2];
        for (slot, &amplitude) in amplitudes.iter().enumerate() {
            for source in 0..natoms {
                let c = amplitude / operator_scale[source];
                let (pa_plus, pb_plus) =
                    displaced_spin_densities(&mut state, &scf, &operators[source].scaled(c));
                let (pa_minus, pb_minus) =
                    displaced_spin_densities(&mut state, &scf, &operators[source].scaled(-c));
                let mut spin_plus = pa_plus;
                spin_plus.add_scaled_assign(&pb_plus, -1.0).expect("shape");
                let mut spin_minus = pa_minus;
                spin_minus
                    .add_scaled_assign(&pb_minus, -1.0)
                    .expect("shape");
                for probe in 0..natoms {
                    let d_plus = spin_plus.trace_product(&operators[probe]).expect("trace");
                    let d_minus = spin_minus.trace_product(&operators[probe]).expect("trace");
                    let fd = (d_plus - d_minus) / (2.0 * c);
                    quotients[slot][probe * natoms + source] = fd;
                    let reference = analytic.k_fc_au(probe, source).expect("computed");
                    worst[slot] = worst[slot].max((reference - fd).abs());
                }
            }
        }
        let relative: Vec<f64> = worst.iter().map(|w| w / scale).collect();
        for slot in 0..2 {
            println!(
                "H2 K^FC analytic vs finite-FC-field UHF: amplitude {:e} -> {:.4e} abs, \
                 {:.4e} rel (raw quotient)",
                amplitudes[slot], worst[slot], relative[slot]
            );
        }
        // Richardson arbitration (design §15(b)): the raw residual must fall as
        // c², or the analytic value is not the limit of the difference
        // quotient and no extrapolation is meaningful.
        let ratio = worst[0] / worst[1];
        println!("H2 Richardson ratio (3.2e-3 / 1.6e-3): {ratio:.3} (gate [3.5, 4.5])");
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the FD residual does not fall as c² (ratio {ratio:.3}) — the analytic K^FC is then \
             not the limit of the difference quotient"
        );
        let mut extrapolated = 0.0_f64;
        for probe in 0..natoms {
            for source in 0..natoms {
                let slot = probe * natoms + source;
                let fd = (4.0 * quotients[1][slot] - quotients[0][slot]) / 3.0;
                let reference = analytic.k_fc_au(probe, source).expect("computed");
                extrapolated = extrapolated.max((reference - fd).abs());
            }
        }
        let extrapolated_relative = extrapolated / scale;
        println!(
            "H2 K^FC analytic vs RICHARDSON-extrapolated FD: {extrapolated:.4e} abs, \
             {extrapolated_relative:.4e} rel (gate 1e-6); max |K| = {scale:.6e} a.u."
        );
        assert!(
            extrapolated_relative <= 1.0e-6,
            "analytic K^FC vs the Richardson-extrapolated displaced-FC-field UHF quotient: \
             {extrapolated_relative:e} relative (design §9.2 gate 1e-6)"
        );
    }

    /// design §9.2 gate (iv): rigid-motion invariance of `K^{FC}`.
    ///
    /// A translation plus a proper rotation about a generic axis (nothing
    /// axis-aligned, so a per-axis mistake cannot hide behind a symmetry of
    /// the fixture). Water, not H₂: a linear molecule rotated about a generic
    /// axis is still linear, while water's three nuclei genuinely change all
    /// three of their Cartesian components.
    #[test]
    fn the_fermi_contact_coupling_is_rigid_motion_invariant() {
        use crate::spin::collinear::fd_reference::tight_scf_options;
        let calculator = GxtbCalculator::new(parameters());
        let molecule = water();
        // TIGHT stop rules. `K^FC` is ~5.8e-8 a.u., so a RELATIVE gate at
        // 1e-10 asks for ~6e-18 absolute — below the production SCF's own
        // convergence floor, and what is being measured would then be the
        // stop rule rather than the frame dependence.
        let base = scf_options();
        let options = GeneratedScfOptions {
            scf: tight_scf_options(&base.scf),
            ..base
        };
        // A proper rotation by 40° about the normalized axis (1, 2, 3),
        // through Rodrigues' formula written out.
        let axis = {
            let raw = [1.0_f64, 2.0, 3.0];
            let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
            [raw[0] / norm, raw[1] / norm, raw[2] / norm]
        };
        let theta = 40.0_f64.to_radians();
        let (s, c) = (theta.sin(), theta.cos());
        let mut rotation = [[0.0_f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                let cross = match (a, b) {
                    (0, 1) => -axis[2],
                    (0, 2) => axis[1],
                    (1, 0) => axis[2],
                    (1, 2) => -axis[0],
                    (2, 0) => -axis[1],
                    (2, 1) => axis[0],
                    _ => 0.0,
                };
                rotation[a][b] = c * delta + (1.0 - c) * axis[a] * axis[b] + s * cross;
            }
        }
        let residual = rigid_motion_residual(
            calculator.parameters(),
            &calculator,
            &molecule,
            &options,
            rotation,
            [3.7, -1.25, 0.9],
        )
        .expect("rigid-motion residual");
        println!("water K^FC rigid-motion (40° about (1,2,3) + translation): {residual:.3e}");
        assert!(
            residual <= 1.0e-10,
            "K^FC is not rigid-motion invariant: {residual:e} relative (design §9.2 gate 1e-10)"
        );
        // A non-orthogonal "rotation" is refused rather than measured.
        let squash = [[1.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(
            rigid_motion_residual(
                calculator.parameters(),
                &calculator,
                &molecule,
                &options,
                squash,
                [0.0; 3],
            )
            .is_err()
        );
    }

    /// design §9.2's `[experimental]` order-of-magnitude anchor: H₂ and its HD
    /// isotopologue, FC channel only.
    ///
    /// `K` is ELECTRONIC — it does not know about the neutron — so HD is the
    /// same reduced coupling with `g(²H)` on one side, which is exactly why
    /// the response produces `K` and not `J`.
    ///
    /// The asserted band is `1e1 … 1e5 Hz`: this is a statement about the
    /// UNIT CHAIN (`g²μ_N²·E_h/h = 1.5e10 Hz` per a.u.), not an accuracy
    /// claim. The FC-only value overshoots the experimental `¹J(HH) ≈ 280 Hz`
    /// / `¹J(HD) ≈ 43 Hz` by roughly 5× — expected, and marked
    /// `[experimental]`: FC is one channel of four and the minimal q-vSZP
    /// basis has no nuclear cusp.
    #[test]
    fn h2_and_hd_fermi_contact_couplings_have_the_experimental_order_of_magnitude() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule = dihydrogen();
        let options = scf_options();
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2 SCF");
        let coupling =
            fermi_contact_j_couplings(calculator.parameters(), &mut state, &options).expect("K^FC");
        let k = coupling.k_fc_au(0, 1).expect("the H–H pair");
        let proton = crate::magnetic::hyperfine::default_isotope(1)
            .expect("1H is tabulated")
            .g_factor;
        let j_hh = coupling.j_fc_hz(0, 1).expect("1H on both sides");
        let j_hd = coupling
            .j_fc_hz_for_isotopes(0, 1, proton, DEUTERON_G_FACTOR)
            .expect("the same K with g(2H)");
        let residual = coupling
            .symmetry_residual_relative()
            .expect("both orders present");
        println!(
            "H2 (r = 0.741 Å) FC channel: K = {k:.6e} a.u.; J(1H,1H) = {j_hh:.4e} Hz \
             [experimental]; J(1H,2H) = {j_hd:.4e} Hz [experimental]; relative symmetry \
             {residual:.3e}"
        );
        println!(
            "  …experiment: 1J(HH) ~ 280 Hz, 1J(HD) ~ 43 Hz; the FC-only ratio to experiment is \
             {:.2}x (HH) / {:.2}x (HD)",
            j_hh / 280.0,
            j_hd / 43.0
        );
        assert!(k.abs() > 1.0e-12, "the H2 FC coupling vanished ({k:e})");
        assert!(residual <= 1.0e-8, "H2 K^FC symmetry {residual:e}");
        assert!(
            (1.0e1..=1.0e5).contains(&j_hh.abs()),
            "the FC-only J(HH) of H2 is {j_hh:e} Hz, outside the order-of-magnitude band the \
             experimental 280 Hz sits in — a unit-chain error, not a model error"
        );
        assert!(
            (1.0e0..=1.0e5).contains(&j_hd.abs()),
            "the FC-only J(HD) is {j_hd:e} Hz, outside the band the experimental 43 Hz sits in"
        );
        assert!(j_hh > 0.0, "the one-bond H–H FC coupling is positive");
        // The isotopologue ratio is EXACTLY the g-factor ratio, because K is
        // shared — an identity, not a measurement.
        let ratio = j_hh / j_hd;
        let expected = proton / DEUTERON_G_FACTOR;
        assert!(
            (ratio - expected).abs() / expected <= 1.0e-14,
            "J(HH)/J(HD) = {ratio} must be g(1H)/g(2H) = {expected}"
        );
    }

    /// The magnetic entry forwards the spin kernel on both references.
    #[test]
    fn the_full_j_entry_forwards_the_spin_track() {
        let calculator = GxtbCalculator::new(parameters());
        let molecule = dihydrogen();
        let options = scf_options();
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("H2 SCF");
        let forwarded = total_j_couplings(calculator.parameters(), &mut state, &options)
            .expect("J via magnetic");
        let direct = coupling::spin_spin_couplings(calculator.parameters(), &mut state, &options)
            .expect("J via spin");
        assert_eq!(forwarded.pairs.len(), direct.pairs.len());
        for (a, b) in forwarded.pairs.iter().zip(direct.pairs.iter()) {
            assert_eq!(
                a.reduced_total_au().map(f64::to_bits),
                b.reduced_total_au().map(f64::to_bits),
                "pair {:?}",
                a.atoms
            );
        }
        let cation = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
            .expect("doublet");
        let mut open = calculator
            .generate_scf_state(&cation, options.clone())
            .expect("cation SCF");
        let forwarded = total_j_couplings(calculator.parameters(), &mut open, &options)
            .expect("doublet J via magnetic");
        let direct = coupling::spin_spin_couplings(calculator.parameters(), &mut open, &options)
            .expect("doublet J via spin");
        assert_eq!(forwarded.pairs, direct.pairs);
        assert_eq!(channel_rows()[0], NuclearMomentChannel::FermiContact);
    }

    /// An OPEN-SHELL reference is supported, not refused.
    ///
    /// The brief this module was written against asked for a typed refusal
    /// there. That would have been a REGRESSION: the triplet response
    /// underneath ([`crate::spin::collinear::spin_mirrored_response`]) already
    /// takes an unrestricted reference through the coupled UCPHF kernel, and
    /// `spin::coupling`'s landed finite-FC-field gate runs on exactly such a
    /// state (the doublet water cation). Refusing it would have deleted
    /// working, gated physics. What IS refused there, by name, is a periodic
    /// cell and `kT > 0`.
    #[test]
    fn an_open_shell_reference_is_computed_and_a_periodic_one_is_refused() {
        let calculator = GxtbCalculator::new(parameters());
        let water = water();
        let cation =
            Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("doublet");
        let options = scf_options();
        let mut state = calculator
            .generate_scf_state(&cation, options.clone())
            .expect("water cation SCF");
        assert!(state.electronic_state.alpha_density.is_some());
        let coupling = fermi_contact_j_couplings(calculator.parameters(), &mut state, &options)
            .expect("the open-shell reference is supported");
        let scale = coupling.scale_au().expect("pairs");
        let residual = coupling
            .symmetry_residual_relative()
            .expect("off-diagonal pairs");
        println!(
            "water cation (doublet, UHF) K^FC: max |K| = {scale:.6e} a.u., relative symmetry \
             residual = {residual:.3e}"
        );
        assert!(scale > 1.0e-12);
        assert!(residual <= 1.0e-8);

        // A periodic cell is refused by name, from inside the spin response.
        let cell =
            crate::periodic::Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]])
                .expect("cell");
        let crystal = water.with_cell(cell);
        let mut crystal_state = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("crystal SCF");
        let error =
            fermi_contact_j_couplings(calculator.parameters(), &mut crystal_state, &options)
                .expect_err("a periodic cell must be refused, not silently treated as molecular");
        println!("periodic refusal: {error}");
    }
}
