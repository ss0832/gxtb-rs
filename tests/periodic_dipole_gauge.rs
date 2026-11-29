// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! A cell has no `Σ_A q_A r_A`, and the ground-state report must not print one.
//!
//! History. [`gxtb_rs::calculator::CalculationResult::dipole`]
//! was filled unconditionally with the home-cell sum
//! `Σ_A q_A r_A + Σ_A μ_A`, printed as `dipole_au = …` in atomic units AND in
//! Debye directly under the energy, returned as `result["dipole"]` on the
//! native surface and converted into ASE's `results["dipole"]`, which is what
//! `atoms.get_dipole_moment()` reads. Under PBC the position operator is
//! `i ∂/∂k`, not a multiplication by `r`: translating ONE basis atom by a
//! lattice vector maps the crystal onto itself and changes that sum, so the
//! number is a fact about how the cell was written down.
//!
//! MEASURED, and this file re-measures it: rock-salt NaCl at `a = 5.6 Å` with
//! Cl at `a/2·(1,1,1)` gave `|μ| = 8.460008` a.u. (21.503196 D); the same
//! crystal with Cl translated by `−a₁` gave `|μ| = 4.884388` a.u.
//! (12.414876 D) — a factor `√3` — while the total energy agreed to all twelve
//! printed digits (`−622.499456566967` Eh) and the pressure to every digit of
//! `25.480301` GPa.
//!
//! The rest of the crate already took the other position:
//! `gxtb_rs::response` zeroes the length-gauge transition moments under PBC
//! and reports the velocity gauge, `--multipole-gradient` refuses a cell by
//! name, and `gxtb_rs::magnetic::ecd` refuses one because "a rotatory strength
//! built on a zeroed moment would be a silent zero". This field was the one
//! place that still filled it with home-cell garbage.
//!
//! What is gated: (a) a molecule still gets its dipole, unchanged; (b) a cell
//! gets `None`; (c) the physics is gauge invariant where the sum was not, so
//! the fixture is non-vacuous — if the two lattice gauges did not differ in
//! the raw sum, the test would not be testing anything, and that raw sum is
//! recomputed here from the reported charges to keep the statement measurable
//! after the field stopped carrying it.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_2;

fn calculator() -> GxtbCalculator {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

/// Rock-salt NaCl, fcc primitive at `a = 5.6 Å`, with the Cl basis atom put
/// at `offset` — `[h, h, h]` is the conventional choice and `[2h, 0, 0]` is
/// the SAME crystal (`[h,h,h] − a₁` with `a₁ = [0, h, h]`).
fn nacl(offset: [f64; 3]) -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: offset,
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(
        Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc primitive lattice"),
    )
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143_2 * ANGSTROM],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.487_5 * ANGSTROM, 1.135_6 * ANGSTROM],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.487_5 * ANGSTROM, 1.135_6 * ANGSTROM],
            },
        ],
        0,
    )
    .expect("water")
}

#[test]
fn a_molecule_still_reports_its_dipole() {
    let calculator = calculator();
    let options = GeneratedScfOptions::default();
    let result = calculator
        .calculate_with_generated_scf(&water(), options)
        .expect("molecular single point");
    let dipole = result
        .dipole
        .expect("a molecule has a position operator and must still report a dipole");
    let norm = (dipole[0] * dipole[0] + dipole[1] * dipole[1] + dipole[2] * dipole[2]).sqrt();
    assert!(
        norm > 0.1,
        "water's dipole came back as {norm:.3e} a.u.; the molecular route is broken, not the \
         periodic guard"
    );
}

#[test]
fn a_cell_reports_no_length_gauge_dipole_and_the_physics_is_gauge_invariant() {
    let calculator = calculator();
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;

    let h = 5.6 * ANGSTROM / 2.0;
    let conventional = nacl([h, h, h]);
    // The same crystal: Cl translated by −a₁ = −[0, h, h].
    let translated = nacl([h, 0.0, 0.0]);

    let a = calculator
        .calculate_with_generated_scf(&conventional, options.clone())
        .expect("NaCl single point");
    let b = calculator
        .calculate_with_generated_scf(&translated, options.clone())
        .expect("NaCl single point, Cl translated by a lattice vector");

    assert!(
        a.dipole.is_none() && b.dipole.is_none(),
        "a cell reported a length-gauge dipole: {:?} / {:?}. Sum q_A r_A is the position \
         operator, which under PBC is i d/dk",
        a.dipole,
        b.dipole
    );

    // The physics is the SAME crystal, so it must not move. The image
    // enumeration is reordered by the translation, so this is a tolerance and
    // not a bit comparison — it sits far below anything the sum below does.
    let energy_shift = (a.energy.total() - b.energy.total()).abs();
    eprintln!("lattice-gauge energy shift = {energy_shift:.3e} Eh per cell");
    assert!(
        energy_shift <= 1.0e-9,
        "translating a basis atom by a lattice vector moved the energy by {energy_shift:.3e} Eh \
         — that is a periodicity defect, not a reporting one"
    );

    // Non-vacuity: the raw home-cell sum that USED to be reported does move,
    // and by a lot. Rebuilt here from the Mulliken charges so the measurement
    // survives the field no longer carrying it.
    let raw = |molecule: &Molecule, charges: &[f64]| {
        let mut sum = [0.0f64; 3];
        for (atom, charge) in charges.iter().enumerate() {
            for axis in 0..3 {
                sum[axis] += charge * molecule.atoms()[atom].position[axis];
            }
        }
        (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt()
    };
    let charges_a = calculator
        .generate_scf_state(&conventional, options.clone())
        .expect("state")
        .electronic_state
        .atomic_charges
        .expect("Mulliken charges");
    let charges_b = calculator
        .generate_scf_state(&translated, options.clone())
        .expect("state")
        .electronic_state
        .atomic_charges
        .expect("Mulliken charges");
    let raw_a = raw(&conventional, &charges_a);
    let raw_b = raw(&translated, &charges_b);
    eprintln!(
        "raw home-cell |Sum q_A r_A|: {raw_a:.6} a.u. (Cl at a/2(1,1,1)) vs {raw_b:.6} a.u. \
         (Cl translated by -a1) — the same crystal"
    );
    assert!(
        (raw_a - raw_b).abs() >= 0.1 * raw_a.max(raw_b).max(1.0e-12),
        "the two lattice gauges give the same home-cell sum ({raw_a:.6} vs {raw_b:.6}); this \
         fixture no longer demonstrates why the field is None"
    );
}
