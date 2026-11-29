// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! spin-orbit coupling in the spinor Fock: the spin–orbit operator IN THE FOCK MATRIX
//! (`gxtb_rs::spin::spin_orbit_scf`), gated on the PRODUCTION spinor SCF.
//!
//! the angular spin-orbit operator gated `L⃗·S⃗` on an isolated shell. Every gate here runs the whole
//! machine — the operator built from the real shells of a converged SCC
//! potential, added to the spinor Fock, converged — and asks questions whose
//! answers are closed forms or exact identities:
//!
//! 1. the operator is Hermitian and shell-local on the production basis;
//! 2. a FULL shell is inert (the self-consistent energy does not move) while
//!    its six `p` spinor levels split by the Landé rule `4 × (+ζ/2)`, `2 × (−ζ)`;
//! 3. the energy of a real (collinear) reference is SECOND order in `ζ`: the
//!    first-order term is exactly zero, the shift quadruples when `ζ` doubles,
//!    and the relaxed expectation value is twice the shift;
//! 4. `ζ ≡ 0` is the zero-field spinor SCF bit for bit, and a missing `ζ`
//!    refuses per element;
//! 5. a rigid rotation of the molecule leaves `E(ζ)` invariant.
//!
//! The `ζ` values are hand-entered worked examples with a provenance string
//! that says so — every identity here holds for ANY `ζ`, which is the point
//! of gating the operator apart from the borrowed number.

use std::collections::BTreeMap;

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::{GeneratedScfOptions, GeneratedScfState};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::spin::{
    SpinOrbitScf, SpinOrbitScfOptions, ZetaModel, spin_orbit_operator, spin_orbit_scf,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A table with the SAME `ζ` on every `l ≥ 1` shell of the elements named —
/// extra entries are ignored by `resolve`, missing ones refuse. The `(1, 0.0)`
/// entries are of the ignored kind: hydrogen carries only an `s` shell in this
/// basis (MEASURED by the operator gate: HCl has 10 AOs and its two `l ≥ 1`
/// shells are both on chlorine), and listing it documents that fact rather
/// than supplying anything. Hydrogen
/// carries an (empty) `p` polarization shell in this basis, so every
/// hydrogen-bearing fixture lists `(1, 0.0)`: the shell exists and needs an
/// entry, and zero keeps it inert. Hydrogen
/// carries an (empty) `p` polarization shell in this basis, so every
/// hydrogen-bearing fixture lists `(1, 0.0)`: the shell exists and needs an
/// entry, and zero keeps it inert.
fn table(entries: &[(usize, f64)]) -> ZetaModel {
    let mut values = BTreeMap::new();
    for &(z, zeta) in entries {
        for l in 1..=3usize {
            values.insert((z, l), zeta);
        }
    }
    ZetaModel::Supplied {
        values,
        provenance: "spin-orbit coupling in the spinor Fock gate: a hand-entered worked example, not a fitted table".to_string(),
    }
}

/// H–Cl along `axis`, 2.41 bohr.
fn hydrogen_chloride(axis: [f64; 3]) -> Molecule {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let unit = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let atoms = vec![
        Atom {
            atomic_number: 17,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [2.41 * unit[0], 2.41 * unit[1], 2.41 * unit[2]],
        },
    ];
    Molecule::new(atoms, 0).expect("HCl")
}

fn state_of(molecule: &Molecule) -> GeneratedScfState {
    calculator()
        .generate_scf_state(molecule, GeneratedScfOptions::default())
        .expect("SCF")
}

fn soc(molecule: &Molecule, model: &ZetaModel) -> SpinOrbitScf {
    let mut state = state_of(molecule);
    spin_orbit_scf(&mut state, model, &SpinOrbitScfOptions::default()).expect("spin-orbit SCF")
}

#[test]
fn the_spin_orbit_operator_is_hermitian_and_shell_local() {
    let state = state_of(&hydrogen_chloride([0.0, 0.0, 1.0]));
    let operator =
        spin_orbit_operator(&state.scc_potential, &table(&[(17, 3.0e-3), (1, 0.0)])).expect("H_SO");
    let n = operator.nao();
    let momenta = state.scc_potential.ao_angular_momenta();
    let shells = state.scc_potential.ao_shell_indices();
    println!(
        "[spin-orbit coupling in the spinor Fock OPERATOR] nao {n}, {} shell(s) with l >= 1, max |H_SO| {:.6e} Eh, \
         Hermiticity residual {:.3e}",
        operator.shells.len(),
        operator.max_abs,
        operator.hermiticity_residual
    );
    assert!(
        !operator.shells.is_empty() && operator.max_abs > 1.0e-4,
        "vacuous: no l >= 1 shell found, or the operator is empty"
    );
    assert!(
        operator.hermiticity_residual <= 1.0e-15,
        "H_SO is not Hermitian: residual {:.3e}",
        operator.hermiticity_residual
    );
    let blocks = [
        &operator.operator.aa,
        &operator.operator.ab,
        &operator.operator.ba,
        &operator.operator.bb,
    ];
    let mut off_shell = 0.0f64;
    let mut on_s = 0.0f64;
    for block in blocks {
        for r in 0..n {
            for c in 0..n {
                let value = block.re[(r, c)].abs().max(block.im[(r, c)].abs());
                if shells[r] != shells[c] {
                    off_shell = off_shell.max(value);
                }
                if momenta[r] == 0 || momenta[c] == 0 {
                    on_s = on_s.max(value);
                }
            }
        }
    }
    println!(
        "[spin-orbit coupling in the spinor Fock OPERATOR] worst inter-shell entry {off_shell:.3e}, worst s-row entry {on_s:.3e}"
    );
    assert_eq!(off_shell, 0.0, "H_SO must be exactly shell-local");
    assert_eq!(on_s, 0.0, "L.S vanishes on an s shell, exactly");
    // The diagonal spin blocks are ½ζ L_z: purely imaginary and antisymmetric.
    assert_eq!(
        operator.operator.aa.re.max_abs(),
        0.0,
        "L_z is imaginary in real harmonics"
    );
    assert_eq!(
        operator.operator.bb.re.max_abs(),
        0.0,
        "L_z is imaginary in real harmonics"
    );
    // The spin trace of every shell block vanishes (Tr L_z = 0 and αα = −ββ).
    for shell in &operator.shells {
        let m = 2 * shell.l + 1;
        let mut trace = 0.0;
        for k in 0..m {
            let i = shell.ao_offset + k;
            trace += operator.operator.aa.im[(i, i)] + operator.operator.bb.im[(i, i)];
        }
        assert!(
            trace.abs() <= 1.0e-16,
            "the spin trace of the l = {} shell on atom {} is {trace:.3e}",
            shell.l,
            shell.atom
        );
    }
}

#[test]
fn a_full_shell_is_inert_and_its_levels_obey_the_lande_rule() {
    let zeta = 2.0e-3;
    let neon = Molecule::new(
        vec![Atom {
            atomic_number: 10,
            position: [0.0, 0.0, 0.0],
        }],
        0,
    )
    .expect("Ne");
    let report = soc(&neon, &table(&[(10, zeta)]));
    assert!(report.converged, "both spinor SCFs must converge");
    println!(
        "[spin-orbit coupling in the spinor Fock NEON] E(0) {:.12}, E(zeta) {:.12}, shift {:+.3e} Eh, first order {:+.3e}, \
         <H_SO> {:+.3e}",
        report.reference.energy_electronic,
        report.result.energy_electronic,
        report.energy_shift,
        report.first_order,
        report.expectation
    );
    // The p⁶ density is invariant under any unitary inside the shell ⊗ spin,
    // so the self-consistent energy cannot move.
    assert!(
        report.energy_shift.abs() <= 1.0e-9,
        "a full shell must be inert; the energy moved by {:+.3e} Eh",
        report.energy_shift
    );
    assert!(
        report.expectation.abs() <= 1.0e-9,
        "<H_SO> over a full shell is Tr(L.S) = 0; got {:+.3e}",
        report.expectation
    );
    // The reference p level: the 6 highest OCCUPIED spinor levels (2s² 2p⁶ →
    // 8 valence electrons, levels ascending).
    let reference = &report.reference.orbital_energies;
    let with = &report.result.orbital_energies;
    let p_reference: Vec<f64> = reference[2..8].to_vec();
    let spread = p_reference
        .iter()
        .fold(0.0f64, |acc, e| acc.max((e - p_reference[0]).abs()));
    assert!(
        spread <= 1.0e-9,
        "the reference p level is not degenerate: spread {spread:.3e}"
    );
    let e_p = p_reference[0];
    let mut lower = 0usize;
    let mut upper = 0usize;
    let mut worst = 0.0f64;
    for level in &with[2..8] {
        let to_lower = (level - (e_p - zeta)).abs();
        let to_upper = (level - (e_p + 0.5 * zeta)).abs();
        if to_lower < to_upper {
            lower += 1;
            worst = worst.max(to_lower);
        } else {
            upper += 1;
            worst = worst.max(to_upper);
        }
    }
    println!(
        "[spin-orbit coupling in the spinor Fock NEON] p level {e_p:.9}: {lower} spinor(s) at -zeta, {upper} at +zeta/2, worst \
         deviation from the Lande rule {worst:.3e} Eh (zeta = {zeta:.1e})"
    );
    assert_eq!(
        (lower, upper),
        (2, 4),
        "the Lande degeneracies are 2 (j = 1/2) and 4 (j = 3/2)"
    );
    assert!(
        worst <= 1.0e-9,
        "the p spinor levels do not split by the Lande rule: worst deviation {worst:.3e}"
    );
}

#[test]
fn the_spin_orbit_energy_of_a_real_reference_is_second_order() {
    let molecule = hydrogen_chloride([0.0, 0.0, 1.0]);
    let small = soc(&molecule, &table(&[(17, 4.0e-3), (1, 0.0)]));
    let large = soc(&molecule, &table(&[(17, 8.0e-3), (1, 0.0)]));
    for (label, report) in [("zeta", &small), ("2 zeta", &large)] {
        assert!(report.converged, "{label}: both spinor SCFs must converge");
        println!(
            "[spin-orbit coupling in the spinor Fock HCL] {label}: shift {:+.6e} Eh, first order {:+.3e}, <H_SO> {:+.6e}, \
             relaxation {:+.6e}, cycles {} / {}",
            report.energy_shift,
            report.first_order,
            report.expectation,
            report.relaxation,
            report.reference.cycles,
            report.result.cycles
        );
        // A real collinear reference has NO first-order spin-orbit energy:
        // L_z is imaginary against a real density and the transverse blocks
        // are zero. Exactly, not approximately.
        assert_eq!(
            report.first_order, 0.0,
            "{label}: the first-order term of a real reference must vanish exactly"
        );
        assert!(
            report.energy_shift < 0.0,
            "{label}: the second-order shift of a non-degenerate ground state is negative"
        );
    }
    let ratio = large.energy_shift / small.energy_shift;
    let relaxed = small.expectation / small.energy_shift;
    println!(
        "[spin-orbit coupling in the spinor Fock HCL] shift ratio on doubling zeta {ratio:.4} (4 expected); <H_SO>/shift {relaxed:.4} (2 expected)"
    );
    assert!(
        small.energy_shift.abs() > 1.0e-7,
        "vacuous: the shift {:.3e} is at the SCF floor",
        small.energy_shift
    );
    assert!(
        (3.9..=4.1).contains(&ratio),
        "the spin-orbit energy of a real reference is second order in zeta: ratio {ratio:.4}"
    );
    assert!(
        (1.9..=2.1).contains(&relaxed),
        "the relaxed expectation value of a second-order perturbation is twice the shift: {relaxed:.4}"
    );
}

#[test]
fn zeta_zero_is_the_zero_field_spinor_scf_bit_for_bit() {
    let report = soc(
        &hydrogen_chloride([0.0, 0.0, 1.0]),
        &table(&[(17, 0.0), (1, 0.0)]),
    );
    println!(
        "[spin-orbit coupling in the spinor Fock ZERO] E(0) {:.15}, E(zeta = 0) {:.15}, cycles {} / {}",
        report.reference.energy_electronic,
        report.result.energy_electronic,
        report.reference.cycles,
        report.result.cycles
    );
    assert_eq!(report.operator.max_abs, 0.0);
    assert_eq!(
        report.result.energy_electronic.to_bits(),
        report.reference.energy_electronic.to_bits(),
        "a zero operator must reproduce the zero-field spinor SCF bit for bit"
    );
    assert_eq!(report.energy_shift, 0.0);
    assert_eq!(report.result.cycles, report.reference.cycles);
}

#[test]
fn a_missing_zeta_refuses_per_element_before_the_scf() {
    let atoms = vec![
        Atom {
            atomic_number: 35,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 2.67],
        },
    ];
    let molecule = Molecule::new(atoms, 0).expect("HBr");
    let mut state = state_of(&molecule);
    let error = spin_orbit_scf(
        &mut state,
        &table(&[(17, 3.0e-3), (1, 0.0)]),
        &SpinOrbitScfOptions::default(),
    )
    .expect_err("bromine has no zeta in a chlorine-only table");
    let (feature, stage) = match &error {
        gxtb_rs::GxtbError::NotImplemented { feature, stage } => (feature.clone(), stage.clone()),
        other => panic!("expected the per-element deferral, got {other:?}"),
    };
    println!("[spin-orbit coupling in the spinor Fock REFUSAL] {stage}: {feature}");
    assert!(
        stage.starts_with("the angular spin-orbit operator"),
        "the stage must be named: {stage}"
    );
    assert!(
        feature.contains("Z = 35"),
        "the refusal must name bromine: {feature}"
    );
}

#[test]
fn the_spin_orbit_energy_is_invariant_under_a_rigid_rotation() {
    let model = table(&[(17, 6.0e-3), (1, 0.0)]);
    let along_z = soc(&hydrogen_chloride([0.0, 0.0, 1.0]), &model);
    let tilted = soc(&hydrogen_chloride([0.3, -0.8, 0.55]), &model);
    println!(
        "[spin-orbit coupling in the spinor Fock ROTATION] along z: E(0) {:.12}, shift {:+.9e}; tilted: E(0) {:.12}, shift {:+.9e}",
        along_z.reference.energy_electronic,
        along_z.energy_shift,
        tilted.reference.energy_electronic,
        tilted.energy_shift
    );
    assert!(along_z.converged && tilted.converged);
    let reference_gap =
        (along_z.reference.energy_electronic - tilted.reference.energy_electronic).abs();
    let total_gap = (along_z.result.energy_electronic - tilted.result.energy_electronic).abs();
    let shift_gap = (along_z.energy_shift - tilted.energy_shift).abs();
    println!(
        "[spin-orbit coupling in the spinor Fock ROTATION] |dE(0)| {reference_gap:.3e}, |dE(zeta)| {total_gap:.3e}, |d shift| {shift_gap:.3e}"
    );
    assert!(
        along_z.energy_shift.abs() > 1.0e-7,
        "vacuous: the shift is at the SCF floor"
    );
    assert!(
        total_gap <= 1.0e-8,
        "E(zeta) must be invariant under a rigid rotation of the molecule: |dE| = {total_gap:.3e}"
    );
    assert!(
        shift_gap <= 1.0e-9,
        "the spin-orbit shift must be rotation invariant: |d shift| = {shift_gap:.3e}"
    );
}
