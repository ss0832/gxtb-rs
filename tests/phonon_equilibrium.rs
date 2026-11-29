// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The phonon suite's ATTRIBUTION PROBE: where each fixture sits relative to
//! the model's own stationary point, and the site-symmetry identities that can
//! be checked without paying for a Hessian.
//!
//! # Why this runs before the Hessians
//!
//! The suite's rule on an imaginary mode is that it must be attributed to
//! exactly one of {the `Γ` cutoff margin, the BvK torus / k mesh, a genuine
//! soft mode} — never merely listed. A fourth possibility is easy to forget
//! and cheap to eliminate: the FIXTURE GEOMETRY. Every crystal here is built
//! from experimental lattice constants and Wyckoff parameters, and g-xTB is a
//! semi-empirical model whose own equilibrium geometry is somewhere else. A
//! structure held away from the model's minimum can have a genuinely imaginary
//! branch that says nothing whatever about the phonon implementation.
//!
//! One SCF, one gradient and one analytic stress per fixture measure exactly
//! that, at a fraction of a Hessian's cost, and the numbers they produce are
//! quoted by the attribution paragraphs in the structure files.
//!
//! # And two identities that come free with the probe
//!
//! Site symmetry fixes some force components to be EXACTLY zero — an atom on
//! an inversion centre, or at the intersection of mirror planes, cannot feel a
//! force along a direction the site symmetry reverses. Likewise a cubic
//! crystal's stress tensor must be `p·I`. Both hold for any parameterization,
//! both are HARD GATES here, and both are the cheapest symmetry checks in the
//! whole suite — they catch a broken image sum or a mis-assembled gradient
//! before a single supercell Hessian is paid for.

mod phonon_suite;

use gxtb_rs::{GeneratedScfOptions, Molecule};
use phonon_suite::fixtures;

/// GPa per atomic unit of pressure (Eh/bohr³).
const GIGAPASCAL: f64 = 29_421.015_697_1;

struct Probe {
    energy: f64,
    forces: Vec<[f64; 3]>,
    stress: Option<[[f64; 3]; 3]>,
}

fn probe(label: &str, molecule: &Molecule) -> Probe {
    let calc = phonon_suite::calculator();
    let options = GeneratedScfOptions::default();
    let started = std::time::Instant::now();
    let result = calc
        .calculate_with_generated_scf(molecule, options.clone())
        .unwrap_or_else(|error| panic!("{label}: SCF/gradient failed: {error}"));
    // The reported quantity is the FORCE (−gradient); the sign matters for the
    // reader, not for the magnitudes gated below.
    let forces: Vec<[f64; 3]> = result
        .gradient
        .iter()
        .map(|g| [-g[0], -g[1], -g[2]])
        .collect();
    let stress = if molecule.cell().is_some() {
        Some(
            gxtb_rs::periodic_analytic_stress(&calc, molecule, &options)
                .unwrap_or_else(|error| panic!("{label}: analytic stress failed: {error}")),
        )
    } else {
        None
    };
    let max_force = forces
        .iter()
        .flat_map(|f| f.iter())
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let pressure = stress
        .map(|s| -(s[0][0] + s[1][1] + s[2][2]) / 3.0 * GIGAPASCAL)
        .unwrap_or(f64::NAN);
    eprintln!(
        "EQUILIBRIUM {label}: E = {:.8} Eh, max|F| = {max_force:.3e} Eh/bohr, pressure = \
         {pressure:.2} GPa, probe {:.1} s",
        result.energy.total(),
        started.elapsed().as_secs_f64()
    );
    if let Some(s) = stress {
        eprintln!("EQUILIBRIUM {label}: stress (Eh/bohr³) {s:?}");
    }
    Probe {
        energy: result.energy.total(),
        forces,
        stress,
    }
}

/// Worst force component on every atom of species `z`, and worst component
/// along the axes listed in `must_vanish`.
fn force_summary(molecule: &Molecule, probe: &Probe, z: u8, must_vanish: &[usize]) -> (f64, f64) {
    let mut worst = 0.0f64;
    let mut worst_forbidden = 0.0f64;
    for (index, atom) in molecule.atoms().iter().enumerate() {
        if atom.atomic_number != z {
            continue;
        }
        for axis in 0..3 {
            let value = probe.forces[index][axis].abs();
            worst = worst.max(value);
            if must_vanish.contains(&axis) {
                worst_forbidden = worst_forbidden.max(value);
            }
        }
    }
    (worst, worst_forbidden)
}

/// A cubic crystal's stress tensor is `p·I`: the off-diagonal entries vanish
/// and the three diagonal entries are equal. Returns `(worst off-diagonal,
/// worst diagonal spread)`.
fn cubic_stress_defect(stress: &[[f64; 3]; 3]) -> (f64, f64) {
    let mut off = 0.0f64;
    for row in 0..3 {
        for column in 0..3 {
            if row != column {
                off = off.max(stress[row][column].abs());
            }
        }
    }
    let diagonal = [stress[0][0], stress[1][1], stress[2][2]];
    let mean = diagonal.iter().sum::<f64>() / 3.0;
    let spread = diagonal
        .iter()
        .fold(0.0f64, |acc, value| acc.max((value - mean).abs()));
    (off, spread)
}

/// HARD GATE: on a site whose symmetry contains an inversion centre or a full
/// cubic point group, the force is EXACTLY zero — the symmetry operation maps
/// the crystal to itself and the force vector to its negative.
///
/// Every atom of rocksalt, zincblende, fluorite and perovskite is on such a
/// site, so a non-zero force there is an assembly defect: a broken image sum,
/// a mis-indexed gradient block, a lost Pulay term. This is the cheapest
/// symmetry gate in the suite and it runs before any Hessian is paid for.
///
/// The stress isotropy of the same four crystals is gated alongside for the
/// same reason and at no extra cost.
#[test]
#[ignore = "runtime: four SCF + gradient + analytic-stress probes on 2-5 atom cells; \
            measured 188 s total (NaCl 21 s, ZnS 19 s, CaF2 35 s, SrTiO3 114 s; WSL \
            release, machine shared with three other phonon runs — an earlier, more heavily \
            contended run of the same test measured 351 s)"]
fn cubic_fixtures_have_zero_force_and_isotropic_stress_by_symmetry() {
    for (label, molecule) in [
        ("rocksalt NaCl", fixtures::rocksalt_nacl()),
        ("zincblende ZnS", fixtures::zincblende_zns()),
        ("fluorite CaF2", fixtures::fluorite_caf2()),
        ("perovskite SrTiO3", fixtures::perovskite_srtio3()),
    ] {
        let measured = probe(label, &molecule);
        let max_force = measured
            .forces
            .iter()
            .flat_map(|f| f.iter())
            .fold(0.0f64, |acc, value| acc.max(value.abs()));
        assert!(
            max_force < 1.0e-6,
            "{label}: max|F| = {max_force:.3e} Eh/bohr. EVERY atom of this structure sits \
             on a site whose symmetry reverses any force vector, so the force is exactly \
             zero for any parameterization — a non-zero value is an assembly defect, not \
             a geometry that happens to be off the minimum"
        );
        let stress = measured.stress.expect("periodic fixture");
        let (off, spread) = cubic_stress_defect(&stress);
        let pressure = -(stress[0][0] + stress[1][1] + stress[2][2]) / 3.0 * GIGAPASCAL;
        eprintln!(
            "EQUILIBRIUM {label}: cubic stress defect — worst off-diagonal {off:.3e}, \
             worst diagonal spread {spread:.3e} Eh/bohr³; pressure {pressure:.2} GPa"
        );
        let scale = stress[0][0].abs().max(1.0e-8);
        assert!(
            off <= 1.0e-7 * scale.max(1.0e-3) && spread <= 1.0e-7 * scale.max(1.0e-3),
            "{label}: the stress tensor is not isotropic (off-diagonal {off:.3e}, \
             diagonal spread {spread:.3e} against a diagonal of {:.3e} Eh/bohr³). A cubic \
             crystal's stress is p·I by symmetry",
            stress[0][0]
        );

        // REPORTED: how far the fixture is from the model's own equilibrium.
        // This is the number the imaginary-mode attribution in the structure
        // files quotes — an experimental lattice constant is not g-xTB's.
        eprintln!(
            "EQUILIBRIUM {label}: residual pressure {pressure:.2} GPa at the EXPERIMENTAL \
             lattice constant. A large value means the fixture is held off the model's \
             minimum, which is a fourth candidate for an imaginary branch alongside the Γ \
             margin, the k mesh and a genuine soft mode (REPORTED, not gated — the suite \
             deliberately uses experimental geometries so the identity gates are checked \
             on the structures that were asked for)"
        );
    }
}

/// HARD GATE: the anisotropic fixtures have SOME free internal coordinates and
/// some that symmetry fixes, and the fixed ones must show exactly zero force.
///
/// - Wurtzite `P6₃mc`: both sites are `3m` with the three-fold along `c`, so
///   the in-plane force components vanish and only `F_z` survives (that is the
///   free `u` parameter).
/// - Rutile `P4₂/mnm`: Ti sits on a centrosymmetric site, so its force is
///   entirely zero; O sits on a mirror with its free direction in the `xy`
///   plane, so `F_z` vanishes.
/// - Layered `R-3m`: Li and Co are on `-3m` sites (force exactly zero); O is on
///   `3m` with the three-fold along the hexagonal `c`, so only `F_z` survives.
/// - Spinel `Fd-3m`: Mg is `-43m` and Al is `.-3m`, both force-free; O is `.3m`
///   with its free direction along a body diagonal.
///
/// Each of those is a statement about the site symmetry alone. A violated one
/// means the gradient assembly does not respect the crystal's own symmetry,
/// which would corrupt every force constant built from it.
#[test]
#[ignore = "runtime: four SCF + gradient + analytic-stress probes on 4-14 atom cells; \
            measured 595 s total (ZnO 30 s, rutile 171 s, LiCoO2 125 s, spinel 269 s; WSL \
            release, machine shared with three other phonon runs — an earlier, more heavily \
            contended run of the same test measured 801 s)"]
fn anisotropic_fixtures_respect_their_site_symmetry() {
    // --- wurtzite ZnO: only F_z survives on either sublattice ---------------
    let zno = fixtures::wurtzite_zno();
    let measured = probe("wurtzite ZnO", &zno);
    for z in [30u8, 8] {
        let (worst, forbidden) = force_summary(&zno, &measured, z, &[0, 1]);
        eprintln!(
            "EQUILIBRIUM wurtzite ZnO: Z={z} worst |F| {worst:.3e}, worst in-plane \
             component {forbidden:.3e} Eh/bohr"
        );
        assert!(
            forbidden < 1.0e-6,
            "wurtzite ZnO, Z={z}: an in-plane force component of {forbidden:.3e} Eh/bohr. \
             The site symmetry is 3m with the three-fold along c, which forbids any \
             in-plane force for every parameterization"
        );
    }
    let stress = measured.stress.expect("periodic");
    eprintln!(
        "EQUILIBRIUM wurtzite ZnO: σ_xx {:.3e}, σ_yy {:.3e}, σ_zz {:.3e} Eh/bohr³ — \
         hexagonal symmetry requires σ_xx = σ_yy ≠ σ_zz",
        stress[0][0], stress[1][1], stress[2][2]
    );
    assert!(
        (stress[0][0] - stress[1][1]).abs() <= 1.0e-7 * stress[0][0].abs().max(1.0e-3),
        "wurtzite ZnO: σ_xx and σ_yy differ by {:.3e} Eh/bohr³ — the six-fold axis along \
         c makes the basal plane isotropic",
        (stress[0][0] - stress[1][1]).abs()
    );

    // --- rutile TiO₂: Ti force-free, O free only in the basal plane ---------
    let tio2 = fixtures::rutile_tio2();
    let measured = probe("rutile TiO2", &tio2);
    let (titanium, _) = force_summary(&tio2, &measured, 22, &[0, 1, 2]);
    eprintln!("EQUILIBRIUM rutile TiO2: worst |F| on Ti {titanium:.3e} Eh/bohr");
    assert!(
        titanium < 1.0e-6,
        "rutile TiO2: a force of {titanium:.3e} Eh/bohr on titanium, which sits on a \
         centrosymmetric site where the force vanishes identically"
    );
    let (oxygen, forbidden) = force_summary(&tio2, &measured, 8, &[2]);
    eprintln!(
        "EQUILIBRIUM rutile TiO2: worst |F| on O {oxygen:.3e}, worst F_z on O \
         {forbidden:.3e} Eh/bohr"
    );
    assert!(
        forbidden < 1.0e-6,
        "rutile TiO2: an out-of-plane force of {forbidden:.3e} Eh/bohr on oxygen, whose \
         free direction lies in the basal plane by site symmetry"
    );
    let stress = measured.stress.expect("periodic");
    assert!(
        (stress[0][0] - stress[1][1]).abs() <= 1.0e-7 * stress[0][0].abs().max(1.0e-3),
        "rutile TiO2: σ_xx and σ_yy differ by {:.3e} Eh/bohr³ — the four-fold axis along \
         c makes them equal",
        (stress[0][0] - stress[1][1]).abs()
    );

    // --- layered LiCoO₂: Li and Co force-free, O free along c ---------------
    let licoo2 = fixtures::layered_rocksalt_licoo2();
    let measured = probe("layered LiCoO2", &licoo2);
    for z in [3u8, 27] {
        let (worst, _) = force_summary(&licoo2, &measured, z, &[0, 1, 2]);
        eprintln!("EQUILIBRIUM layered LiCoO2: worst |F| on Z={z} is {worst:.3e} Eh/bohr");
        assert!(
            worst < 1.0e-6,
            "layered LiCoO2, Z={z}: a force of {worst:.3e} Eh/bohr on an atom sitting at a \
             -3m site, where every force component is forbidden by symmetry"
        );
    }
    let (oxygen, forbidden) = force_summary(&licoo2, &measured, 8, &[0, 1]);
    eprintln!(
        "EQUILIBRIUM layered LiCoO2: worst |F| on O {oxygen:.3e}, worst in-plane component \
         {forbidden:.3e} Eh/bohr (the free z(O) parameter is the surviving direction)"
    );
    assert!(
        forbidden < 1.0e-6,
        "layered LiCoO2: an in-plane force of {forbidden:.3e} Eh/bohr on oxygen, which \
         sits on the three-fold axis"
    );

    // --- spinel MgAl₂O₄: Mg and Al force-free ------------------------------
    let spinel = fixtures::spinel_mgal2o4();
    let measured = probe("spinel MgAl2O4", &spinel);
    for (z, site) in [(12u8, "-43m"), (13, ".-3m")] {
        let (worst, _) = force_summary(&spinel, &measured, z, &[0, 1, 2]);
        eprintln!("EQUILIBRIUM spinel MgAl2O4: worst |F| on Z={z} ({site}) is {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "spinel MgAl2O4, Z={z}: a force of {worst:.3e} Eh/bohr on a {site} site, where \
             symmetry forbids one. With fourteen atoms this is the cheapest available \
             check that the image enumeration and the gradient bookkeeping are right"
        );
    }
    let (oxygen, _) = force_summary(&spinel, &measured, 8, &[]);
    eprintln!(
        "EQUILIBRIUM spinel MgAl2O4: worst |F| on O {oxygen:.3e} Eh/bohr — the free u \
         parameter, REPORTED (the experimental u = 0.2624 is not the model's)"
    );
    let stress = measured.stress.expect("periodic");
    let (off, spread) = cubic_stress_defect(&stress);
    assert!(
        off <= 1.0e-7 * stress[0][0].abs().max(1.0e-3)
            && spread <= 1.0e-7 * stress[0][0].abs().max(1.0e-3),
        "spinel MgAl2O4: the stress tensor is not isotropic (off-diagonal {off:.3e}, \
         diagonal spread {spread:.3e}) — Fd-3m is cubic"
    );
}

/// The organometallic entry's probe: the isolated molecule and the crystal.
///
/// A MOLECULE has no site symmetry to lean on, so the only free identity is
/// the one every molecular gradient must satisfy — `Σ_A F_A = 0`. It is worth
/// asserting anyway: the ferrocene fixture is where the suite first uses a
/// transition-metal centre, and a broken translational invariance in the
/// gradient would corrupt the Eckart projection that structure 9 depends on.
///
/// The rest is REPORTED: an idealized `D5h` geometry and an idealized packing
/// are both off the model's stationary point by construction, and how far off
/// is exactly what the crystal's soft-mode attribution needs to know.
#[test]
#[ignore = "runtime: one 21-atom molecular SCF + gradient and one 42-atom periodic \
            SCF + gradient + analytic stress; measured 236 s total (molecule 3 s, \
            crystal 232 s; WSL release, machine shared with three other phonon runs — an \
            earlier, more heavily contended run of the same test measured 661 s)"]
fn ferrocene_probes_report_how_far_the_idealized_geometries_are_from_equilibrium() {
    let molecule = fixtures::ferrocene_molecule();
    let measured = probe("ferrocene molecule", &molecule);
    let mut net = [0.0f64; 3];
    for force in &measured.forces {
        for axis in 0..3 {
            net[axis] += force[axis];
        }
    }
    let worst_net = net.iter().fold(0.0f64, |acc, value| acc.max(value.abs()));
    let max_force = measured
        .forces
        .iter()
        .flat_map(|f| f.iter())
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    eprintln!(
        "EQUILIBRIUM ferrocene molecule: Σ_A F_A = {net:?} (worst {worst_net:.3e}), \
         max|F| = {max_force:.3e} Eh/bohr"
    );
    assert!(
        worst_net < 1.0e-8,
        "the ferrocene gradient does not sum to zero ({worst_net:.3e} Eh/bohr). \
         Translational invariance is an identity, and the Eckart projection structure 9 \
         depends on is built on it"
    );
    eprintln!(
        "EQUILIBRIUM ferrocene molecule: max|F| {max_force:.3e} Eh/bohr on an IDEALIZED \
         D5h geometry (Fe–ring 1.66 Å, C–C 1.43 Å, C–H 1.08 Å) — REPORTED. This is the \
         number that attributes any soft or imaginary skeletal mode in the molecular \
         spectrum to the fixture rather than to the implementation."
    );

    let crystal = fixtures::ferrocene_crystal();
    let measured = probe("ferrocene crystal", &crystal);
    let max_force = measured
        .forces
        .iter()
        .flat_map(|f| f.iter())
        .fold(0.0f64, |acc, value| acc.max(value.abs()));
    let stress = measured.stress.expect("periodic");
    let pressure = -(stress[0][0] + stress[1][1] + stress[2][2]) / 3.0 * GIGAPASCAL;
    eprintln!(
        "EQUILIBRIUM ferrocene crystal: max|F| {max_force:.3e} Eh/bohr, pressure \
         {pressure:.2} GPa, energy {:.8} Eh — REPORTED. The packing places rigid D5h \
         molecules by the 2₁ screw and is never relaxed, so both numbers are expected to \
         be large; the librational band's soft modes in \
         `ferrocene_crystal_identities_and_the_librational_band` are attributed against \
         them.",
        measured.energy
    );
}
