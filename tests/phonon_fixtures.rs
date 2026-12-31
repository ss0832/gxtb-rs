// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Fixture integrity for the phonon validation suite — NO SCF, milliseconds.
//!
//! A phonon identity gate on a mistyped crystal shows nothing, and the error is
//! invisible: a wrong internal coordinate or a wrong Wyckoff orbit still
//! produces a periodic solid that runs, converges and yields plausible
//! frequencies. The gates here are the fixtures' own falsifiers, and they are
//! cheap enough to run on every suite invocation:
//!
//! - the conventional-to-primitive reduction produces exactly the atom count
//!   the structure type requires (asserted inside `CrystalSpec`), and
//! - every site has the SPECIES-RESOLVED nearest-neighbour coordination that
//!   defines the structure type (`Mg` tetrahedral by four oxygens is spinel;
//!   `Mg` with four neighbours is nothing).
//!
//! The shell tables are printed as well as asserted, so a future change to a
//! lattice constant shows what moved rather than only that something did.

mod phonon_suite;

use phonon_suite::fixtures;
use phonon_suite::{ANGSTROM, neighbour_shells, shortest_contact, species_coordination};

/// Print the first few neighbour shells of one representative atom per species.
fn report_shells(label: &str, molecule: &gxtb_rs::Molecule, hi_angstrom: f64) {
    let mut seen: Vec<u8> = Vec::new();
    for (index, atom) in molecule.atoms().iter().enumerate() {
        if seen.contains(&atom.atomic_number) {
            continue;
        }
        seen.push(atom.atomic_number);
        let shells = neighbour_shells(molecule, index, hi_angstrom * ANGSTROM);
        let rendered: Vec<String> = shells
            .iter()
            .take(4)
            .map(|(distance, number, count)| {
                format!("{count}x Z={number} @ {:.3} A", distance / ANGSTROM)
            })
            .collect();
        eprintln!(
            "FIXTURE {label}: atom {index} (Z={}) shells: {}",
            atom.atomic_number,
            rendered.join(" | ")
        );
    }
}

fn assert_coordination(
    label: &str,
    molecule: &gxtb_rs::Molecule,
    from: u8,
    to: u8,
    lo_angstrom: f64,
    hi_angstrom: f64,
    expected: usize,
) {
    let counts = species_coordination(
        molecule,
        from,
        to,
        lo_angstrom * ANGSTROM,
        hi_angstrom * ANGSTROM,
    );
    assert!(
        !counts.is_empty(),
        "{label}: no atom of Z={from} in the fixture"
    );
    eprintln!(
        "FIXTURE {label}: Z={from} -> Z={to} in [{lo_angstrom}, {hi_angstrom}] A: {counts:?} \
         (expected {expected} each)"
    );
    for (index, count) in counts.iter().enumerate() {
        assert_eq!(
            *count, expected,
            "{label}: site {index} of Z={from} has {count} Z={to} neighbours in \
             [{lo_angstrom}, {hi_angstrom}] A, not {expected} — the fixture is not the \
             structure it claims to be"
        );
    }
}

#[test]
fn the_cubic_binary_fixtures_have_their_defining_coordination() {
    // 1. Rocksalt: octahedral, 6 unlike neighbours at a/2 = 2.800 A.
    let nacl = fixtures::rocksalt_nacl();
    report_shells("rocksalt NaCl", &nacl, 4.5);
    assert_eq!(nacl.len(), 2);
    assert_coordination("rocksalt NaCl", &nacl, 11, 17, 2.5, 3.1, 6);
    assert_coordination("rocksalt NaCl", &nacl, 17, 11, 2.5, 3.1, 6);
    // Second shell: 12 like neighbours at a/sqrt(2) = 3.960 A — this is what
    // distinguishes rocksalt from a random 1:1 arrangement at the same density.
    assert_coordination("rocksalt NaCl", &nacl, 11, 11, 3.7, 4.2, 12);

    // The distorted partner must be the SAME crystal, only with Cl off its
    // inversion centre: if the shift were large enough to change coordination
    // it would no longer be a controlled comparison.
    let distorted = fixtures::rocksalt_nacl_distorted(0.20);
    report_shells("rocksalt NaCl (distorted)", &distorted, 4.5);
    assert_coordination("rocksalt NaCl (distorted)", &distorted, 11, 17, 2.4, 3.2, 6);
    let shift = shortest_contact(&distorted) - shortest_contact(&nacl);
    eprintln!(
        "FIXTURE rocksalt NaCl: shortest contact {:.4} A ideal, {:.4} A distorted \
         (change {:.4} A)",
        shortest_contact(&nacl) / ANGSTROM,
        shortest_contact(&distorted) / ANGSTROM,
        shift / ANGSTROM
    );
    // NON-VACUITY: the distortion has to actually be there.
    assert!(
        shift.abs() > 0.1,
        "the 'distorted' rocksalt fixture is indistinguishable from the ideal one \
         ({shift:.3e} bohr) — the inversion-centre falsifier would be vacuous"
    );

    // 2. Zincblende: tetrahedral, 4 unlike neighbours at a*sqrt(3)/4 = 2.343 A.
    let zns = fixtures::zincblende_zns();
    report_shells("zincblende ZnS", &zns, 4.5);
    assert_eq!(zns.len(), 2);
    assert_coordination("zincblende ZnS", &zns, 30, 16, 2.1, 2.6, 4);
    assert_coordination("zincblende ZnS", &zns, 16, 30, 2.1, 2.6, 4);
    assert_coordination("zincblende ZnS", &zns, 30, 30, 3.6, 4.0, 12);

    // 3. Fluorite: Ca is 8-coordinate by F, F is 4-coordinate by Ca — the 1:2
    // stoichiometry written as a coordination statement.
    let caf2 = fixtures::fluorite_caf2();
    report_shells("fluorite CaF2", &caf2, 4.5);
    assert_eq!(caf2.len(), 3);
    assert_coordination("fluorite CaF2", &caf2, 20, 9, 2.1, 2.6, 8);
    assert_coordination("fluorite CaF2", &caf2, 9, 20, 2.1, 2.6, 4);
    // F-F at a/2 = 2.732 A, six of them (the simple-cubic F sublattice).
    assert_coordination("fluorite CaF2", &caf2, 9, 9, 2.6, 2.9, 6);
}

#[test]
fn the_anisotropic_fixtures_have_their_defining_coordination() {
    // 4. Wurtzite: tetrahedral like zincblende, but one bond along c is
    // inequivalent to the other three — the anisotropy this fixture is for.
    let zno = fixtures::wurtzite_zno();
    report_shells("wurtzite ZnO", &zno, 3.6);
    assert_eq!(zno.len(), 4);
    assert_coordination("wurtzite ZnO", &zno, 30, 8, 1.85, 2.10, 4);
    assert_coordination("wurtzite ZnO", &zno, 8, 30, 1.85, 2.10, 4);

    // 5. Rutile: Ti octahedral by 6 O (2 apical + 4 equatorial), O trigonal by
    // 3 Ti. The 2+4 split is the tetragonal signature.
    let tio2 = fixtures::rutile_tio2();
    report_shells("rutile TiO2", &tio2, 3.4);
    assert_eq!(tio2.len(), 6);
    assert_coordination("rutile TiO2", &tio2, 22, 8, 1.85, 2.10, 6);
    assert_coordination("rutile TiO2", &tio2, 8, 22, 1.85, 2.10, 3);

    // 6. Perovskite: Ti octahedral by 6 O at a/2, Sr cuboctahedral by 12 O at
    // a/sqrt(2), O linear by 2 Ti. All three distinguish perovskite from any
    // other ABO3 packing at the same density.
    let srtio3 = fixtures::perovskite_srtio3();
    report_shells("perovskite SrTiO3", &srtio3, 3.2);
    assert_eq!(srtio3.len(), 5);
    assert_coordination("perovskite SrTiO3", &srtio3, 22, 8, 1.85, 2.05, 6);
    assert_coordination("perovskite SrTiO3", &srtio3, 8, 22, 1.85, 2.05, 2);
    assert_coordination("perovskite SrTiO3", &srtio3, 38, 8, 2.6, 2.9, 12);

    // 7. Layered rocksalt: Co and Li are BOTH octahedral by 6 O, and the
    // layering shows up as the Co-Co distance (in-plane a = 2.816 A, six of
    // them) being far shorter than any interlayer contact.
    let licoo2 = fixtures::layered_rocksalt_licoo2();
    report_shells("layered LiCoO2", &licoo2, 3.4);
    assert_eq!(licoo2.len(), 4);
    assert_coordination("layered LiCoO2", &licoo2, 27, 8, 1.75, 2.05, 6);
    assert_coordination("layered LiCoO2", &licoo2, 3, 8, 1.95, 2.25, 6);
    assert_coordination("layered LiCoO2", &licoo2, 27, 27, 2.7, 2.95, 6);
}

#[test]
fn the_large_fixtures_have_their_defining_coordination() {
    // 8. Spinel: Mg TETRAHEDRAL by 4 O, Al OCTAHEDRAL by 6 O, every O bonded
    // to exactly 1 Mg and 3 Al. The mixed coordination is the whole reason
    // this structure is in the list, so it is asserted from both sides.
    let spinel = fixtures::spinel_mgal2o4();
    report_shells("spinel MgAl2O4", &spinel, 3.2);
    assert_eq!(spinel.len(), 14);
    assert_coordination("spinel MgAl2O4", &spinel, 12, 8, 1.75, 2.10, 4);
    assert_coordination("spinel MgAl2O4", &spinel, 13, 8, 1.75, 2.10, 6);
    assert_coordination("spinel MgAl2O4", &spinel, 8, 12, 1.75, 2.10, 1);
    assert_coordination("spinel MgAl2O4", &spinel, 8, 13, 1.75, 2.10, 3);

    // 9. Ferrocene: the molecule first. Fe is eta-5 bonded to BOTH rings (10
    // carbons), each carbon has 2 ring neighbours and exactly 1 hydrogen.
    let ferrocene = fixtures::ferrocene_molecule();
    report_shells("ferrocene molecule", &ferrocene, 2.6);
    assert_eq!(ferrocene.len(), 21);
    assert_coordination("ferrocene molecule", &ferrocene, 26, 6, 1.9, 2.2, 10);
    assert_coordination("ferrocene molecule", &ferrocene, 6, 6, 1.3, 1.5, 2);
    assert_coordination("ferrocene molecule", &ferrocene, 6, 1, 1.0, 1.15, 1);

    // The crystal packs two of those molecules without touching either one:
    // intramolecular coordination must survive verbatim, and the closest
    // INTERmolecular contact must be a van der Waals distance, not a bond.
    let crystal = fixtures::ferrocene_crystal();
    assert_eq!(crystal.len(), 42);
    assert_coordination("ferrocene crystal", &crystal, 26, 6, 1.9, 2.2, 10);
    assert_coordination("ferrocene crystal", &crystal, 6, 1, 1.0, 1.15, 1);
    // The number that matters for a molecular crystal is the NON-BONDED
    // contact: every intermolecular pair AND every pair related by a lattice
    // translation, because a molecule can collide with its own image.
    // `shortest_contact` cannot say this — it returns the C–H bond length and
    // looks healthy however badly the packing overlaps, which is how the first
    // version of this fixture passed with a 1.70 Å intermolecular contact.
    let intramolecular = shortest_contact(&crystal) / ANGSTROM;
    let nonbonded = phonon_suite::shortest_nonbonded_contact(&crystal, 21) / ANGSTROM;
    eprintln!(
        "FIXTURE ferrocene crystal: shortest contact overall {intramolecular:.3} A (a C–H \
         bond), shortest NON-BONDED contact {nonbonded:.3} A"
    );
    assert!(
        nonbonded > 2.0,
        "the ferrocene packing has a {nonbonded:.3} A non-bonded contact. That is a \
         collision, not a van der Waals crystal: the low-frequency librational band this \
         fixture exists to probe would be an artefact of the overlap rather than a \
         property of the crystal"
    );
}
