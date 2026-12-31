// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! End-to-end gates for the PBC-specific derived properties of design §18:
//! the harmonic phonon thermodynamics with its density of states (route
//! Phonon thermodynamics) and the derived elastic / acoustic quantities (route derived elastic quantities).
//!
//! The algebra of both routes is gated exhaustively against closed forms in
//! the unit tests of `phonon::thermo` and `elastic::moduli`. What is gated
//! HERE is the report path — that a real SCF-derived spectrum and a real
//! elastic tensor reach the tables, and that the two decisions those tables
//! are allowed to make (excluding modes, withholding moduli) actually fire
//! and are visible in the warnings.

use gxtb_rs::elastic::{ElasticOptions, moduli};
use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::thermo::{
    DosOptions, ImaginaryModePolicy, ThermoOptions, phonon_thermodynamics_report,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// H2 in a 3.2 Å cubic box: the smallest cell with optical branches.
fn hydrogen_cell() -> Molecule {
    let cell = 3.2 * ANGSTROM;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.90 * ANGSTROM],
            },
        ],
        0,
    )
    .expect("H2")
    .with_cell(Lattice::new([[cell, 0.0, 0.0], [0.0, cell, 0.0], [0.0, 0.0, cell]]).expect("box"))
}

/// Γ-only fcc NaCl, the fixture of `tests/elastic.rs`.
fn nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

/// The thermodynamic table from a real spectrum, gated by the MONOTONICITIES
/// the harmonic model guarantees rather than by any value:
/// `F` strictly decreasing, `S` and `C_v` strictly increasing, and both
/// positive. These hold for every positive spectrum, so they cannot be
/// satisfied by a plausible-looking wrong formula — a sign slip in the Bose
/// factor or a missing `k_B` breaks at least one of them.
///
/// The policy is `Exclude` on purpose: an H2 molecule in a box at a bond
/// length that is not the model's own minimum has librational branches that
/// need not be stationary, and a periodic cell projects only the three
/// TRANSLATIONS. The test therefore reports what was excluded rather than
/// stating that the fixture is a relaxed crystal — and the exclusion path is
/// itself one of the two decisions this file exists to gate.
#[test]
fn the_phonon_thermodynamics_report_obeys_the_harmonic_monotonicities() {
    let calculator = calculator();
    let molecule = hydrogen_cell();
    let scf = GeneratedScfOptions::default();
    let options = ThermoOptions {
        temperatures: vec![0.0, 50.0, 100.0, 200.0, 298.15, 400.0, 600.0],
        imaginary: ImaginaryModePolicy::Exclude,
        ..ThermoOptions::default()
    };
    let report = phonon_thermodynamics_report(
        &calculator,
        &molecule,
        &scf,
        [2, 1, 1],
        &options,
        Some(DosOptions::default()),
    )
    .expect("thermodynamics report");

    let thermo = &report.thermodynamics;
    eprintln!(
        "phonon thermodynamics H2 [2,1,1]: {} of {} modes used, {} acoustic excluded, {} imaginary excluded \
         ({:?} cm^-1), ZPE = {:.9} Eh",
        thermo.modes_used,
        thermo.modes_total,
        thermo.acoustic_excluded,
        thermo.imaginary_excluded.len(),
        thermo.imaginary_excluded,
        thermo.zero_point_energy
    );
    for (index, temperature) in thermo.temperatures.iter().enumerate() {
        eprintln!(
            "phonon thermodynamics   T = {temperature:7.2} K  F = {:.9}  U = {:.9}  S = {:.4e}  C_v = {:.4e}",
            thermo.free_energy[index],
            thermo.internal_energy[index],
            thermo.entropy[index],
            thermo.heat_capacity[index]
        );
    }

    assert!(
        thermo.modes_used > 0,
        "every mode was excluded; the fixture cannot gate anything"
    );
    assert!(
        thermo.zero_point_energy > 0.0,
        "a real spectrum has a positive zero-point energy"
    );
    // F(0) = ZPE exactly, from the report path and not just the primitive.
    assert_eq!(thermo.free_energy[0], thermo.zero_point_energy);
    assert_eq!(thermo.entropy[0], 0.0);

    for index in 1..thermo.temperatures.len() {
        let (previous, current) = (index - 1, index);
        assert!(
            thermo.free_energy[current] < thermo.free_energy[previous],
            "F must decrease with T: {:.9e} at {} K vs {:.9e} at {} K",
            thermo.free_energy[current],
            thermo.temperatures[current],
            thermo.free_energy[previous],
            thermo.temperatures[previous]
        );
        assert!(
            thermo.entropy[current] > thermo.entropy[previous],
            "S must increase with T at {} K",
            thermo.temperatures[current]
        );
        assert!(
            thermo.heat_capacity[current] > thermo.heat_capacity[previous],
            "C_v must increase with T at {} K (harmonic)",
            thermo.temperatures[current]
        );
    }
    // Non-vacuity: the entropy has to actually leave zero over this range, or
    // the monotonicity asserts above would be satisfied by numerical dust.
    let classical = thermo.classical_heat_capacity(report.q_points.len());
    assert!(
        thermo.heat_capacity.last().copied().unwrap_or(0.0) > 1.0e-3 * classical,
        "the fixture is too stiff for this temperature range to say anything: C_v(600 K) = \
         {:.3e} vs 3Nk_B = {classical:.3e}",
        thermo.heat_capacity.last().copied().unwrap_or(0.0)
    );

    // The Γ acoustic branches are exact zeros after the ASR projection, so
    // they MUST have been excluded — and the report must say so.
    assert!(
        thermo.acoustic_excluded >= 3,
        "the three Gamma acoustic branches must be excluded, got {}",
        thermo.acoustic_excluded
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|line| line.contains("acoustic / rigid-body")),
        "the exclusion must reach the report warnings: {:?}",
        report.warnings
    );

    let dos = report.dos.as_ref().expect("a DOS was requested");
    assert!(
        (dos.integral - dos.branches).abs() < 1.0e-3 * dos.branches,
        "the DOS integrates to {} instead of {} branches",
        dos.integral,
        dos.branches
    );
    assert!(
        (dos.branches - 3.0 * molecule.len() as f64).abs() < 1.0e-9,
        "the branch count must be 3N per cell"
    );
}

/// The Born stability gate on a REAL tensor, and it fires.
///
/// The Γ-only two-atom NaCl cell at `a = 5.6 Å` is known to give `periodic third-order response > the periodic electric-field response
/// (the ~0.1 Eh Brillouin-zone sampling error of that cell, recorded in
/// `tests/elastic.rs`). That is exactly the situation route derived elastic quantities exists to
/// catch: the Voigt/Reuss algebra would happily return a finite bulk modulus
/// for it. The gate asserts the criteria FAIL, that the moduli are withheld
/// rather than printed, and that the reason reaches the warnings.
///
/// **Which `C` this is, matters, and it is the ANALYTIC one.**
/// `elastic_moduli_report` used to call the finite-difference cross gate
/// unconditionally; it now takes the same analytic `2n+1` route `--elastic`
/// takes unless asked otherwise. On THIS fixture the verdict is unchanged but
/// the spectrum is not: the analytic tensor has `C11/C12/C44 =
/// 58.463/99.404/+1.198` GPa (Born eigenvalues `−40.941 ×2`, `+1.198 ×3`,
/// `+257.271`), the finite-difference one `58.534/124.851/−11.542` GPa
/// (`−66.317 ×2`, `−11.542 ×3`, `+308.235`) — so `C44 < 0` is a property of
/// the FD tensor at this stressed reference and NOT of the energy Hessian.
/// `Periodic third-order response > the periodic electric-field response is what fails the criteria on both.
///
/// This is a statement about the fixture's sampling, not about the machinery
/// — which is why the assert is on the WITHHOLDING and not on any number.
#[test]
fn the_gamma_nacl_tensor_fails_born_stability_and_the_moduli_are_withheld() {
    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();
    let report =
        moduli::elastic_moduli_report(&calculator, &crystal, &scf, &ElasticOptions::default())
            .expect("derived elastic report");

    for line in &report.messages {
        eprintln!("derived elastic quantities {line}");
    }
    let smallest = report.derived.stability_eigenvalues[0];
    eprintln!(
        "derived elastic quantities NaCl Gamma-only: smallest Voigt eigenvalue {:.6e} Eh/bohr^3 ({:.3} GPa), C \
         asymmetry {:.3e}",
        smallest,
        smallest * gxtb_rs::elastic::EH_PER_BOHR3_TO_GPA,
        report.constants.symmetry_deviation()
    );

    assert!(
        !report.derived.stable,
        "the Gamma-only NaCl tensor is known to have C44 < 0; if this now passes the Born \
         criteria the fixture or the tensor changed, and the change — not this assert — is \
         what needs explaining"
    );
    assert!(
        report.derived.moduli.is_none(),
        "an unstable tensor must not produce averages"
    );
    assert!(
        report.acoustic.is_none(),
        "no moduli means no sound velocities"
    );
    // Non-vacuity: the instability has to be far outside the tensor's own
    // interchange asymmetry, or "unstable" would just mean "noisy". On the
    // analytic route that asymmetry is round-off (~1e-19 Eh/bohr^3), so this
    // is a much stronger statement than it was on the FD route (~1e-13).
    assert!(
        smallest < -10.0 * report.constants.symmetry_deviation().max(1.0e-12),
        "the negative eigenvalue {smallest:.3e} is within the FD asymmetry {:.3e}: this \
         fixture cannot distinguish an instability from noise",
        report.constants.symmetry_deviation()
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|line| line.contains("Born stability criteria FAIL")),
        "the refusal must reach the warnings: {:?}",
        report.warnings
    );
}

/// **Measured**: the Γ-only two-atom NaCl cell has an OPTICAL mode
/// at **−265.571 cm⁻¹**, and the static-dielectric route refuses it.
///
/// This is the phonon counterpart of the Born-stability failure the gate
/// above records on the same fixture: the `[1,1,1]` torus is too small for
/// rock salt, and both the elastic tensor and the Γ spectrum say so
/// independently. The refusal is the correct behaviour — `ε⁰` sums `S/ω²`
/// over the optical branches, so an imaginary mode means the structure has no
/// static dielectric constant, and any finite number would be an artefact of
/// wherever the soft-mode floor happened to sit.
///
/// It is recorded as a test rather than a comment because the alternative —
/// discovering it again from a plausible-looking `ε⁰` — is exactly what the
/// refusal exists to prevent.
///
/// **The end-to-end Lyddane–Sachs–Teller cross-check therefore needs a larger
/// torus** and is not written against this fixture. The identity itself is
/// gated in `phonon::dielectric`'s unit tests, where both sides are closed
/// forms; what a bigger torus would add is that the crate's OWN `Z*` reaches
/// the same answer through `dd_split`'s reciprocal-space kernel as through
/// the oscillator-strength sum. That is worth having and is left calibrated
/// rather than guessed.
#[test]
#[ignore = "runtime: one analytic supercell Hessian plus the model Born charges (~5 min)"]
fn the_gamma_only_nacl_cell_has_an_imaginary_optical_mode() {
    use gxtb_rs::phonon::dielectric::static_dielectric_tensor;

    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();
    let (grid, _fc) =
        gxtb_rs::phonon::band::phonon_grid_report(&calculator, &crystal, &scf, [1, 1, 1])
            .expect("phonon grid");
    assert_eq!(grid.q_points[0], [0.0; 3], "the first grid point is Gamma");

    let masses: Vec<f64> = crystal
        .atoms()
        .iter()
        .map(|atom| gxtb_rs::hessian::atomic_mass(atom.atomic_number).expect("mass"))
        .collect();
    let (acoustic, captured) =
        gxtb_rs::phonon::thermo::gamma_acoustic_modes(&grid.eigenvectors[0], &masses)
            .expect("acoustic identification");
    eprintln!(
        "static dielectric response and crystal IR NaCl[1,1,1] Gamma spectrum: {:?} cm^-1; acoustic modes {acoustic:?} holding \
         {captured:.6} of 3.0",
        grid.frequencies_cm[0]
    );
    let optical: Vec<f64> = (0..grid.frequencies_cm[0].len())
        .filter(|index| !acoustic.contains(index))
        .map(|index| grid.frequencies_cm[0][index])
        .collect();
    let lowest = optical.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        lowest < -1.0,
        "this fixture is expected to carry an IMAGINARY optical mode (measured -265.571 \
         cm^-1). If it no longer does, the torus, the fixture or the Hessian changed, and \
         THAT change is what needs explaining — the dielectric route would then be gateable \
         here after all"
    );

    let model = gxtb_rs::phonon::nac::model_born_charges(&calculator, &crystal, [1, 1, 1], &scf)
        .expect("model Born charges");
    let mut epsilon = [[0.0f64; 3]; 3];
    for axis in 0..3 {
        epsilon[axis][axis] = 2.4;
    }
    let error = static_dielectric_tensor(
        &grid.frequencies_cm[0],
        &grid.eigenvectors[0],
        &masses,
        model.born.tensors(),
        epsilon,
        crystal.cell().expect("cell").volume(),
    )
    .expect_err("an imaginary optical mode has no static dielectric constant");
    eprintln!("static dielectric response and crystal IR refusal: {error}");
    assert!(
        error.to_string().contains("soft-mode floor"),
        "the refusal must name the reason: {error}"
    );
}

/// **The equation of state's defining gate** (design §18.2; a review, H4): the bulk
/// modulus by two routes that share nothing but the energy functional.
///
/// - `--elastic`'s `B = (C₁₁ + 2C₁₂)/3` is a SECOND STRAIN DERIVATIVE OF THE
///   STRESS — six Voigt probes of the analytic stress, differenced.
/// - The equation of state's `B₀ = V·d²E/dV²` is a SECOND VOLUME DERIVATIVE
///   OF THE ENERGY — seven single points on an isotropic scan, fitted.
///
/// A transposition in the Voigt map, a wrong `1/V` in the stress, a missing
/// strain leg in the analytic stress, or a wrong `η`-basis in the fit moves
/// one side and not the other. The spread between the two EOS forms is the
/// fit's own error bar and is asserted to be small relative to the
/// disagreement being tested, so the comparison cannot pass on a fit that
/// merely happened to land near.
///
/// Γ-only NaCl is Born-unstable (`C₄₄ < 0`), which does not touch this gate:
/// the Voigt bulk modulus reads only `C₁₁` and `C₁₂`, and on a cubic cell
/// those are the isotropic-compression curvature the EOS measures too. Both
/// routes carry the same BvK-sampling error, which is exactly why they must
/// agree — that error is a property of the cell, not of either derivative.
#[test]
#[ignore = "runtime: 13 stress SCFs plus 7 single points on NaCl (~4 min); the equation of state calibration"]
fn the_equation_of_state_and_the_elastic_tensor_agree_on_the_bulk_modulus() {
    use gxtb_rs::elastic::{EH_PER_BOHR3_TO_GPA, ElasticOptions, elastic_constants, eos};

    let calculator = calculator();
    let crystal = nacl();
    let scf = GeneratedScfOptions::default();

    let constants = elastic_constants(&calculator, &crystal, &scf, &ElasticOptions::default())
        .expect("elastic constants");
    let equation = eos::equation_of_state(&calculator, &crystal, &scf, &eos::EosOptions::default())
        .expect("equation of state");
    for line in &equation.messages {
        eprintln!("the equation of state {line}");
    }

    let elastic_b = constants.bulk_modulus;
    let eos_b = equation.birch_murnaghan.b0;
    let spread = equation.bulk_modulus_spread();
    let deviation = (eos_b - elastic_b).abs();
    eprintln!(
        "the equation of state NaCl: B(elastic, Voigt) = {:.4} GPa, B0(BM3) = {:.4} GPa, B0(Vinet) = {:.4} \
         GPa; |EOS − elastic| = {:.4} GPa, two-form spread = {:.4} GPa",
        elastic_b * EH_PER_BOHR3_TO_GPA,
        eos_b * EH_PER_BOHR3_TO_GPA,
        equation.vinet.b0 * EH_PER_BOHR3_TO_GPA,
        deviation * EH_PER_BOHR3_TO_GPA,
        spread * EH_PER_BOHR3_TO_GPA
    );

    assert!(equation.vinet.converged, "the Vinet fit did not converge");
    assert!(
        equation
            .warnings
            .iter()
            .all(|line| !line.contains("OUTSIDE the sampled window")),
        "the fitted V0 left the scan window; recentre before comparing: {:?}",
        equation.warnings
    );
    // Non-vacuity: the two routes have to be resolving a real curvature.
    assert!(
        elastic_b.abs() > 1.0e-4,
        "the elastic bulk modulus is {elastic_b:.3e} Eh/bohr^3 — too small for this gate to \
         distinguish agreement from zero"
    );
    // The fit's own uncertainty must be far below what is being tested,
    // or "agreement" would be within the noise of one side.
    assert!(
        spread < 0.02 * elastic_b.abs(),
        "the two EOS forms disagree by {:.3e} on B0 = {:.3e}: the scan does not determine B0 \
         well enough to test it against the elastic route",
        spread,
        eos_b
    );
    // Second strain derivative of the stress vs second volume derivative of
    // the energy. The FD strain step (1e-3) and the EOS scan (±3 % linear)
    // both carry O(h²) truncation on a cell whose E(V) is far from
    // quadratic over ±9 % in volume; 5 % is the level at which a wrong
    // convention (factor 3 from the isotropic-strain map, factor 2 from a
    // shear slip) is still an order of magnitude outside the bound.
    assert!(
        deviation < 0.05 * elastic_b.abs(),
        "the equation of state and the elastic tensor disagree on the bulk modulus: EOS \
         {:.4} vs elastic {:.4} GPa ({:.1} %)",
        eos_b * EH_PER_BOHR3_TO_GPA,
        elastic_b * EH_PER_BOHR3_TO_GPA,
        100.0 * deviation / elastic_b.abs()
    );
}
