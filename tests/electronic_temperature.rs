// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Electronic temperature and the Mermin free energy.
//!
//! `kt` was reachable only through `DIAG_ELECTRONIC_KT`, and `electronic_entropy`
//! — though implemented and exported — had ZERO callers, so a smeared run
//! reported the internal energy `E` while its variational quantity was the free
//! energy `A = E − T·S_el`. These gates pin the fixed behaviour:
//!
//!  - `kt = 0` (the default) is untouched: entropy exactly zero, `free_energy()`
//!    bit-identical to `total()`;
//!  - a finite `kt` produces a strictly negative entropy term on a system with
//!    a small enough gap to actually smear, and `A < E`;
//!  - the option is the single source: setting it must move the answer, and the
//!    environment override must not be consulted when it is set.

use gxtb_rs::hessian::numerical::numerical_hessian_report;
use gxtb_rs::hessian::{HessianMethod, HessianOptions, analytic_hessian_report};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

/// Kelvin → Hartree, the tblite conversion (`xtb_src` tblite/calculator.F90).
const KT_PER_KELVIN: f64 = 3.166_808_578_545_117e-06;

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
}

/// The DEFAULT path must be numerically untouched by the new field.
///
/// Not a formality: the whole design (entropy outside `total()`, `None`
/// deferring to the environment resolver) exists to make this true, and it is
/// the property the bit-parity fixtures would otherwise have to catch after the
/// fact.
#[test]
fn default_electronic_temperature_leaves_the_energy_untouched() {
    let calc = calculator();
    let result = calc
        .calculate_with_generated_scf(&water(), GeneratedScfOptions::default())
        .expect("water at the default kt");
    assert_eq!(
        result.energy.electronic_entropy, 0.0,
        "kt = 0 must give an entropy term of exactly zero, not merely a small one"
    );
    assert_eq!(
        result.energy.free_energy(),
        result.energy.total(),
        "at kt = 0 the free energy must be bit-identical to the total energy"
    );
}

/// A finite electronic temperature must (a) be honoured through the OPTION, not
/// just the environment, and (b) produce a Mermin free energy strictly below the
/// internal energy.
///
/// `A ≤ E` is not a convention — the entropy term `kT Σ[f ln f + (1−f)ln(1−f)]`
/// is non-positive term by term because `f ∈ (0,1)`. The strictness is what
/// makes this a real test: it fails if the occupations came back integer, which
/// is exactly what happens if the option is dropped somewhere in the plumbing
/// and the SCF silently fills at kt = 0.
#[test]
fn finite_electronic_temperature_smears_and_lowers_the_free_energy() {
    let calc = calculator();
    let molecule = water();

    let cold = calc
        .calculate_with_generated_scf(&molecule, GeneratedScfOptions::default())
        .expect("water at kt = 0");

    // 10 000 K: water's gap is large, so a room-temperature smear would leave
    // integer occupations and the test would be vacuous. The point here is the
    // plumbing and the sign, so the fixture is chosen hot enough to smear.
    let mut hot_options = GeneratedScfOptions::default();
    hot_options.scf.electronic_kt = Some(10_000.0 * KT_PER_KELVIN);
    let hot = calc
        .calculate_with_generated_scf(&molecule, hot_options)
        .expect("water at kt > 0");

    assert!(
        hot.energy.electronic_entropy < 0.0,
        "a smeared run must carry a strictly negative entropy term, got {:.6e} Eh \
         (integer occupations mean the option never reached the filling site)",
        hot.energy.electronic_entropy
    );
    assert!(
        hot.energy.free_energy() < hot.energy.total(),
        "Mermin free energy must lie below the internal energy: A = {:.9} vs E = {:.9}",
        hot.energy.free_energy(),
        hot.energy.total()
    );
    assert_eq!(
        cold.energy.electronic_entropy, 0.0,
        "the cold run in the same process must be unaffected"
    );
    // The entropy is a real contribution at this temperature, not round-off.
    assert!(
        hot.energy.electronic_entropy.abs() > 1.0e-6,
        "entropy term {:.3e} Eh is too small for the fixture to be testing anything",
        hot.energy.electronic_entropy
    );
}

/// The entropy sum must survive occupations that have underflowed to exactly
/// 0 or 1 — the `0 · ln 0` trap. Deep levels do exactly this at any practical
/// temperature, so an unguarded implementation returns NaN rather than a wrong
/// number, and every energy downstream becomes NaN.
#[test]
fn entropy_is_finite_when_deep_levels_saturate() {
    let calc = calculator();
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(300.0 * KT_PER_KELVIN);
    let result = calc
        .calculate_with_generated_scf(&water(), options)
        .expect("water at 300 K");
    assert!(
        result.energy.electronic_entropy.is_finite(),
        "entropy term must be finite, got {}",
        result.energy.electronic_entropy
    );
    assert!(
        result.energy.free_energy().is_finite(),
        "free energy must be finite"
    );
    assert!(
        result.energy.electronic_entropy <= 0.0,
        "entropy term must be non-positive, got {:.6e}",
        result.energy.electronic_entropy
    );
}

/// **The metallic Hessian's permutational symmetry, MEASURED before it is
/// imposed**.
///
/// At `kT > 0` the relaxed analytic Hessian takes a DIFFERENT branch: it
/// writes theory (17.16) directly — `Tr(F^(a)_frozen P^b) − Tr(S^(a) W^b)`
/// with the full first derivatives, `δf` legs included — where the integer
/// branch writes the Scheme-A reorganisation `⟨R^a, U^b⟩ + metric`. The two
/// are the same number and neither gets `H_ab = H_ba` from its own
/// arithmetic: symmetry holds because both are the second derivative of ONE
/// variational functional (the Mermin free energy `A`), so it FAILS the moment
/// a leg of (17.16) is wired asymmetrically — a `δf` term folded into the
/// column but not the row, `F^(a)` and `S^(a)` taken at different
/// coordinates, a projector applied on one side only.
///
/// `relaxed_total` then calls `Matrix::symmetrize()`, which is right (`½(H +
/// Hᵀ)` is the better estimator of a quantity known to be symmetric) and which
/// destroys exactly that evidence. This crate's standing rule is "assert, do
/// not symmetrize"; where symmetrizing is correct the rule becomes "symmetrize
/// but REPORT what was removed", and `HessianReport::antisymmetry` is that
/// report. Before this gate the number was computed in `relaxed_total` and
/// never left the crate-internal struct, so the metallic assembly — the newest
/// one — was the only assembly with no symmetry check at all.
///
/// # Both spin channels, and why the open-shell fixture is Li₃ and not OH
///
/// The two are different assemblies again: `MolecularSmearedState` (one `μ`)
/// and `UnrestrictedSmearedState` (one `μ` PER SPIN, two constraints, two
/// multipliers). A gate on the closed-shell one says nothing about the
/// open-shell fold, whose column contracts FOUR per-spin AO responses against
/// two `F_R^σ` and one `S^{(a)}` — four more chances to attach a leg to the
/// column but not the row.
///
/// The open-shell fixture is the equally spaced Li₃ doublet at 3000 K, which
/// is `hessian::metallic`'s own open-shell metallic DFPT fixture (10 partial α bands and 8 β,
/// `μ_α ≠ μ_β`) — i.e. a fixture that is genuinely metallic rather than merely
/// run at `kT > 0`. A hot OH radical was tried first and REJECTED on
/// measurement: on a diatomic even the NUMERICAL engine's Hessian came out
/// symmetric to `5.0e-14`, so the contrast leg below — the thing that proves
/// `antisymmetry` is taken before `symmetrize()` and not after — had nothing
/// to stand on. A fixture whose symmetry makes the defect vanish cannot test
/// for the defect (development record §5, the inversion-symmetry trap).
#[test]
fn the_smeared_hessian_reports_the_antisymmetry_its_symmetrization_removes() {
    let calc = calculator();
    let hot_options = |kelvin: f64| {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.scf.electronic_kt = Some(kelvin * KT_PER_KELVIN);
        options
    };
    // Li₃, equally spaced, doublet — `hessian::metallic`'s open-shell metallic DFPT
    // fixture, at the temperature `tests/metallic_gradient.rs` validated the
    // open-shell `−dA/dR` force at (so the FD reference below is differencing
    // the function it means to, on one SCF branch).
    let lithium = Molecule::with_charge_and_multiplicity(
        [0.0, 5.0, 10.0]
            .into_iter()
            .map(|x| Atom {
                atomic_number: 3,
                position: [x, 0.0, 0.0],
            })
            .collect(),
        0,
        2,
    )
    .expect("Li3 doublet");

    // The scale floor is per fixture and taken from the fixture, not carried
    // over: the Li chain is SOFT and its force constants sit well below
    // water's, so one floor for both would either be vacuous on water or
    // wrong on Li₃ (the same reasoning `hessian::metallic`'s own gate records
    // for its row scale).
    for (label, molecule, options, scale_floor) in [
        ("closed shell", water(), hot_options(20_000.0), 1.0e-2),
        ("open shell", lithium, hot_options(3_000.0), 1.0e-3),
    ] {
        let hot = analytic_hessian_report(&calc, &molecule, &options)
            .unwrap_or_else(|error| panic!("{label}: the metallic branch refused: {error}"));
        assert!(hot.converged, "{label}: {:?}", hot.warnings);

        // NON-VACUITY, first: `|H_ab − H_ba| <= tol` is satisfied by the zero
        // matrix, so the scale the bound is read against is asserted before
        // the bound is.
        let scale = hot
            .cartesian
            .data()
            .iter()
            .fold(0.0f64, |worst, value| worst.max(value.abs()));
        println!(
            "metallic DFPT smeared {label}: raw d^2A/dR^2 antisymmetry {:.3e} Eh/bohr^2, |H|_max \
             {scale:.3e} Eh/bohr^2, relative {:.3e}",
            hot.antisymmetry,
            hot.antisymmetry / scale
        );
        assert!(
            scale > scale_floor,
            "{label}: |H|_max is {scale:.3e} Eh/bohr^2, below this fixture's floor \
             {scale_floor:.1e} — too small for an antisymmetry bound to mean anything"
        );
        assert!(
            hot.antisymmetry.is_finite(),
            "{label}: antisymmetry {} is not finite",
            hot.antisymmetry
        );
        // THE BOUND, and where it comes from. It is RELATIVE because both the
        // floor and the ceiling below are: an asymmetrically wired leg of
        // (17.16) contributes a fraction of its own term, not an absolute
        // number.
        //
        //  * floor — measured 2.573e-10 RELATIVE on water (8.004e-11 Eh/bohr^2
        //    against |H|_max 3.111e-1) and 3.531e-13 on Li₃ (1.082e-15 against
        //    3.063e-3). Water's is NOT round-off (that would be ~1e-16): it is
        //    `ResponseSolverConfig::tolerance = 1e-10`, the CG's own relative
        //    residual, propagating into the assembly at its own order. A bound
        //    tighter than the solver's tolerance would be a gate on the CG
        //    stopping rule wearing a symmetry costume;
        //  * ceiling — the smallest STRUCTURAL defect this can see. Dropping
        //    the `δf` leg (the falsifier switch of theory §17.6) moves the
        //    Hessian by more than 1e-4 Eh/bohr^2 on water (>3e-4 relative);
        //    `hessian::metallic`'s own Li₃ gate measures 1.27e-4 Eh/bohr^2
        //    against a row of scale 3.06e-3, i.e. >4e-2 relative.
        //
        // 1e-8 is one bound for both: 39x above water's floor (room for a libm
        // difference between Windows and WSL) and four decades below the
        // tighter of the two ceilings.
        assert!(
            hot.antisymmetry <= 1.0e-8 * scale,
            "{label}: the raw metallic Hessian is not symmetric before the symmetrization: max \
             |H_ab − H_ba| = {:.3e} Eh/bohr^2 against |H|_max {scale:.3e} (relative {:.3e}, bound \
             1e-8). d^2A/dR^2 of the Mermin free energy IS symmetric, so this is an \
             asymmetrically wired leg of the theory (17.16) assembly that `Matrix::symmetrize` \
             would otherwise have averaged away",
            hot.antisymmetry,
            hot.antisymmetry / scale
        );

        // CONTRAST, which is what makes the bound above a real bound rather
        // than a restatement of `symmetrize()`: the numerical engine assembles
        // the same matrix from `6N` INDEPENDENT displaced gradients, so its
        // pre-symmetrization asymmetry is the O(h^2) truncation of two
        // different central differences and is orders of magnitude larger. If
        // the analytic number were being produced by the symmetrization rather
        // than measured before it, both would read zero and this leg would
        // fail.
        let numerical = numerical_hessian_report(
            &calc,
            &molecule,
            &options,
            &HessianOptions {
                step_bohr: 5.0e-3,
                method: HessianMethod::Numerical,
            },
        )
        .unwrap_or_else(|error| panic!("{label}: numerical reference at kT > 0: {error}"));
        println!(
            "metallic DFPT smeared {label}: numerical-engine antisymmetry {:.3e} Eh/bohr^2 (O(h^2) \
             truncation of 6N independent displaced gradients)",
            numerical.antisymmetry
        );
        assert!(
            numerical.antisymmetry > 100.0 * hot.antisymmetry.max(f64::MIN_POSITIVE),
            "{label}: the FD engine's pre-symmetrization asymmetry ({:.3e}) is not resolvably \
             above the analytic engine's ({:.3e}), so `antisymmetry` is not measuring what it \
             claims to",
            numerical.antisymmetry,
            hot.antisymmetry
        );
    }
}
