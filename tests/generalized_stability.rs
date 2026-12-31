// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Instabilities of a collinear reference toward spin-mixed and complex
//! orbitals, checked against the energy of the finite rotation, against the
//! restricted channels at a closed shell, and against the spinor solutions
//! they lead to.

use gxtb_rs::integrals::GeneratedScfState;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::stability::{
    StabilityAnalysis, StabilityChannel, StabilityOptions, StabilityReport, StabilizeOptions,
    stability_channel, stability_from_state, stabilize,
};
use gxtb_rs::response::{follow_external_instability, rotated_spinor_density};
use gxtb_rs::spin::noncollinear::{
    NoncollinearExchangeRoute, SpinBlockDensity, extract_core_hamiltonian,
    noncollinear_energy_and_focks,
};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const ROUTE: NoncollinearExchangeRoute = NoncollinearExchangeRoute::AddSubtractInUhfOperationOrder;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-10;
    options.scf.max_cycles = 1000;
    options
}

fn unrestricted_options() -> GeneratedScfOptions {
    let mut options = scf_options();
    options.force_unrestricted = true;
    options
}

fn options(n_roots: usize) -> StabilityOptions {
    StabilityOptions {
        n_roots,
        tolerance: 1.0e-8,
        ..StabilityOptions::default()
    }
}

fn molecule(atoms: &[(u8, [f64; 3])], charge: i32, multiplicity: u8) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity).expect("molecule")
}

fn water(charge: i32, multiplicity: u8) -> Molecule {
    molecule(
        &[
            (8, [0.0, 0.0, 0.12]),
            (1, [0.0, 1.45, -0.95]),
            (1, [0.0, -1.38, -1.02]),
        ],
        charge,
        multiplicity,
    )
}

/// Three hydrogen atoms on an equilateral triangle of side `side` (bohr), the
/// smallest frustrated antiferromagnet.
fn triangle(side: f64) -> Molecule {
    let radius = side / 3.0_f64.sqrt();
    let corner = |k: f64| {
        let angle = k * std::f64::consts::TAU / 3.0;
        (1, [radius * angle.cos(), radius * angle.sin(), 0.0])
    };
    molecule(&[corner(0.0), corner(1.0), corner(2.0)], 0, 2)
}

/// A bent NH2 radical in its own cell (bohr), at the Γ point.
fn amino_crystal() -> Molecule {
    molecule(
        &[
            (7, [0.021_7, -0.042_3, 0.053_1]),
            (1, [1.523_9, 1.161_3, -0.112_7]),
            (1, [-1.491_9, 1.232_1, 0.141_3]),
        ],
        0,
        2,
    )
    .with_cell(Lattice::new([[6.6, 0.0, 0.0], [0.4, 6.3, 0.0], [-0.3, 0.2, 6.0]]).expect("cell"))
}

fn oxygen(multiplicity: u8) -> Molecule {
    molecule(
        &[(8, [0.0, 0.0, -1.14]), (8, [0.0, 0.0, 1.14])],
        0,
        multiplicity,
    )
}

fn state(molecule: &Molecule, options: &GeneratedScfOptions) -> GeneratedScfState {
    calculator()
        .generate_scf_state(molecule, options.clone())
        .expect("SCF")
}

fn energy(generated: &mut GeneratedScfState, density: &SpinBlockDensity) -> f64 {
    let core = extract_core_hamiltonian(generated, ROUTE).expect("core Hamiltonian");
    let terms = noncollinear_energy_and_focks(&mut generated.scc_potential, density, ROUTE)
        .expect("spinor energy");
    terms.energy
        + density
            .charge_density()
            .expect("charge density")
            .trace_product(&core)
            .expect("core energy")
}

/// `E(θ) + E(−θ) − 2E(0) = 2 f λ θ² + O(θ⁴)` with the exact rotation.
fn rotated_energy_gate(label: &str, generated: &mut GeneratedScfState, report: &StabilityReport) {
    let occupation = if generated.electronic_state.alpha_density.is_some() {
        1.0
    } else {
        2.0
    };
    let mut at = |theta: f64| {
        let density = rotated_spinor_density(generated, report.channel, &report.eigenvector, theta)
            .expect("rotated density");
        energy(generated, &density)
    };
    let origin = at(0.0);
    let mut quotient =
        |theta: f64| (at(theta) + at(-theta) - 2.0 * origin) / (2.0 * occupation * theta * theta);
    let quotients = [0.04, 0.02, 0.01].map(&mut quotient);
    let extrapolated = [
        (4.0 * quotients[1] - quotients[0]) / 3.0,
        (4.0 * quotients[2] - quotients[1]) / 3.0,
    ];
    let limit = (16.0 * extrapolated[1] - extrapolated[0]) / 15.0;
    let error = (limit - report.lowest).abs();
    let truncation = (quotients[1] - report.lowest) / (quotients[2] - report.lowest);
    eprintln!(
        "{label} {}: λ = {:+.8e}, rotated energy {limit:+.8e}, |Δ| = {error:.1e}, step ratio \
         {truncation:.3}, rotation residual {:?}",
        report.channel.id(),
        report.lowest,
        report.rotation_residual
    );
    assert!(report.converged, "{label}: the Davidson did not converge");
    assert!(
        error < 1.0e-7,
        "{label}: eigenvalue {} against {limit} from the energy of the rotation",
        report.lowest
    );
}

fn reports(generated: &mut GeneratedScfState, scf: &GeneratedScfOptions) -> StabilityAnalysis {
    stability_from_state(generated, scf, &options(3)).expect("stability")
}

/// Every external curvature is the second derivative of the spinor energy
/// along the finite rotation that its eigenvector names.
#[test]
fn the_external_curvatures_are_those_of_the_spinor_energy() {
    for (label, molecule, scf) in [
        ("H2O", water(0, 1), scf_options()),
        ("H2O+", water(1, 2), scf_options()),
        ("O2 triplet", oxygen(3), scf_options()),
        ("H3 triangle", triangle(3.5), scf_options()),
        ("NH2 cell", amino_crystal(), scf_options()),
    ] {
        let mut generated = state(&molecule, &scf);
        let analysis = reports(&mut generated, &scf);
        for report in &analysis.reports {
            eprintln!("{label}: {} {:?}", report.summary(), report.eigenvalues);
            if !report.channel.is_internal() {
                rotated_energy_gate(label, &mut generated, report);
            }
        }
    }
}

/// Planar cyclobutadiene on a square, whose two degenerate frontier orbitals
/// hold one electron pair between them.
fn cyclobutadiene() -> Molecule {
    let mut atoms = Vec::new();
    for corner in 0..4 {
        let angle = f64::from(corner) * std::f64::consts::FRAC_PI_2;
        for (atomic_number, radius) in [(6, 1.93), (1, 3.95)] {
            atoms.push((
                atomic_number,
                [radius * angle.cos(), radius * angle.sin(), 0.0],
            ));
        }
    }
    molecule(&atoms, 0, 1)
}

/// Three antiferromagnetically coupled spins on a triangle cannot all be
/// antiparallel: the collinear doublet is unstable toward a spin flip, and
/// following it gives three equal in-plane moments at 120 degrees.
#[test]
fn the_frustrated_triangle_relaxes_to_a_120_degree_structure() {
    let mut scf = scf_options();
    scf.scf.energy_tolerance = 1.0e-9;
    scf.scf.density_tolerance = 1.0e-8;
    scf.scf.residual_tolerance = 1.0e-8;
    let follow = StabilizeOptions {
        analysis: options(3),
        follow_external: true,
        ..StabilizeOptions::default()
    };
    let (report, _) =
        stabilize(&calculator(), &triangle(3.5), &scf, &follow).expect("stabilization");
    let solution = report.generalized.expect("an external instability");
    assert_eq!(solution.channel, StabilityChannel::ExternalGeneralized);
    assert!(solution.converged, "{:?}", solution.spinor.warnings);
    assert!(solution.eigenvalue < -1.0e-2, "{:.3e}", solution.eigenvalue);
    assert!(
        solution.energy_change() < -3.0e-3,
        "{:.6e}",
        solution.energy_change()
    );
    let length = |m: &[f64; 3]| m.iter().map(|v| v * v).sum::<f64>().sqrt();
    let moments = &solution.atomic_moments;
    assert_eq!(moments.len(), 3);
    for (a, b) in [(0, 1), (1, 2), (2, 0)] {
        let dot: f64 = (0..3).map(|k| moments[a][k] * moments[b][k]).sum();
        let cosine = dot / (length(&moments[a]) * length(&moments[b]));
        eprintln!(
            "H3 moments {a},{b}: |m| {:.6} {:.6}, cos {cosine:.8}",
            length(&moments[a]),
            length(&moments[b])
        );
        assert!((length(&moments[a]) - length(&moments[b])).abs() < 1.0e-5);
        assert!((cosine + 0.5).abs() < 1.0e-5, "{cosine}");
    }
}

/// Square cyclobutadiene: stable among real closed shells, unstable toward
/// complex orbitals. The spinor SCF started along that rotation ends below
/// both the reference and the rotated state; it is free to polarize the spin
/// on the way and does, because the square is a diradical.
#[test]
fn square_cyclobutadiene_is_unstable_toward_complex_orbitals() {
    let mut scf = scf_options();
    scf.scf.energy_tolerance = 1.0e-9;
    scf.scf.density_tolerance = 1.0e-7;
    scf.scf.residual_tolerance = 1.0e-7;
    let mut generated = state(&cyclobutadiene(), &scf);
    let analysis = reports(&mut generated, &scf);
    let of = |channel| {
        analysis
            .reports
            .iter()
            .find(|report| report.channel == channel)
            .expect("channel")
    };
    assert!(!of(StabilityChannel::InternalReal).verdict.is_unstable());
    let complex = of(StabilityChannel::ExternalComplex);
    assert!(complex.verdict.is_unstable(), "{}", complex.summary());
    rotated_energy_gate("C4H4", &mut generated, complex);

    let theta = 0.3;
    let rotated = rotated_spinor_density(&generated, complex.channel, &complex.eigenvector, theta)
        .expect("rotated density");
    assert!(
        rotated.aa.im.max_abs() > 1.0e-2,
        "the rotation carries a complex density"
    );
    let (origin, turned) = (
        rotated_spinor_density(&generated, complex.channel, &complex.eigenvector, 0.0)
            .expect("reference density"),
        rotated,
    );
    let descent = energy(&mut generated, &turned) - energy(&mut generated, &origin);
    assert!(descent < -1.0e-4, "{descent:.3e}");
    let solution =
        follow_external_instability(&mut generated, &scf, complex, theta).expect("follow");
    eprintln!(
        "C4H4: λ {:.6e}, rotated {descent:.6e}, ΔE {:.6e}, ⟨S²⟩ {:.4}, Im P {:.2e}, {} cycles",
        solution.eigenvalue,
        solution.energy_change(),
        solution.spin_squared,
        solution.imaginary_density_max_abs,
        solution.spinor.cycles
    );
    assert!(solution.converged, "{:?}", solution.spinor.warnings);
    assert!(solution.energy_change() < descent);
}

/// At a closed shell a spin flip is a triplet rotation or an imaginary one,
/// so the spin-flip spectrum of the forced-unrestricted determinant is the
/// union of the two restricted external spectra.
#[test]
fn a_closed_shell_splits_the_spin_flip_spectrum_into_the_restricted_channels() {
    let molecule = water(0, 1);
    let scf = scf_options();
    let mut restricted = state(&molecule, &scf);
    let mut expected = Vec::new();
    for channel in [
        StabilityChannel::ExternalSpin,
        StabilityChannel::ExternalComplex,
    ] {
        let report = stability_channel(&mut restricted, &scf, channel, &options(5))
            .expect("restricted channel");
        assert!(report.converged);
        expected.extend(report.eigenvalues);
    }
    expected.sort_by(f64::total_cmp);

    let scf = unrestricted_options();
    let mut unrestricted = state(&molecule, &scf);
    let report = stability_channel(
        &mut unrestricted,
        &scf,
        StabilityChannel::ExternalGeneralized,
        &options(5),
    )
    .expect("spin-flip channel");
    assert!(report.converged);
    assert!(report.rotation_residual.is_none());
    eprintln!(
        "spin flip {:?}\nrestricted {expected:?}",
        report.eigenvalues
    );
    for (flip, expected) in report.eigenvalues.iter().zip(&expected) {
        assert!(
            (flip - expected).abs() < 1.0e-7,
            "{flip} against {expected}"
        );
    }
}
