// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The PRODUCTION gradient at a finite electronic temperature is `-dA/dR`.
//!
//! At `kT > 0` the SCF fills the density with `fermi_occupations`, but
//! `hessian::hessian_energy_weighted_density` rebuilt the energy-weighted
//! density `W` with the aufbau filler — the lowest `N/2` orbitals at `f = 2` —
//! at every temperature. `W` and `P` then carried different occupation
//! vectors, and the Pulay term `-Tr(W dS/dR)` that closes the variational
//! gradient was the derivative of no functional at all. metallic DFPT's gate 5
//! measured it on the dimerized lithium chain: a `7.0e-3 Eh/bohr` miss on a
//! `7.4e-3 Eh/bohr` force. The same `W` feeds the frozen-`(P, W)` Hessian and
//! the periodic stress, so the defect was never confined to the force.
//!
//! These gates pin the fix from the OUTSIDE — through `calculate`, with no
//! access to `W` — by differencing the two energies the run itself reports:
//!
//!  * the analytic gradient must reproduce the central difference of the
//!    Mermin free energy `A = E - T*S_el`, and
//!  * differencing the internal energy `E` instead must MISS, by far more than
//!    the finite-difference floor.
//!
//! The second half is what makes the first non-vacuous: a fixture where `A`
//! and `E` have the same derivative cannot tell a correct `W` from the aufbau
//! one. The entropy and the force magnitude are asserted for the same reason.
//!
//! Three fixtures, because the code has three branches: a molecular lithium
//! chain (restricted), the same chain as a periodic cell (restricted, PBC —
//! the geometry metallic DFPT measured the defect on), and a lithium trimer
//! doublet (unrestricted, where `W = Wa + Wb` is built per spin at occupation
//! one). Displacements run along the chain axis only: these chains are
//! effectively one-dimensional, so the transverse forces vanish by symmetry
//! and differencing them would assert nothing.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

/// Central-difference displacement (bohr). Small enough that the `h^2 A'''/6`
/// truncation sits below the gate, large enough that the SCF's own convergence
/// noise divided by `2h` does not dominate it.
const FD_STEP: f64 = 1.0e-3;

/// The electronic temperature of these gates (`0.005 Eh ~ 0.14 eV`) — the one
/// metallic DFPT measured the defect at.
const KT: f64 = 0.005;

/// Hartree per electronvolt, for the printed diagnostics only.
const EV: f64 = 0.036_749_322_175_655_2;

/// How far the analytic force may sit from `-dA/dR` (Eh/bohr). Calibrated
/// against the worst value the three fixtures print, not chosen in advance:
/// the central difference carries an `h^2 A'''/6` truncation plus the SCF
/// residual divided by `2h`.
const FREE_ENERGY_TOLERANCE: f64 = 1.0e-7;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Four lithium atoms at `0 / 4.6 / 10.0 / 14.6` bohr along `x` — the
/// `[2, 1, 1]` supercell of the dimerized chain (alternating `4.6` and `5.4`
/// bohr bonds), whose small gap is what actually smears at this temperature.
fn lithium_chain_atoms() -> Vec<Atom> {
    [0.0, 4.6, 10.0, 14.6]
        .into_iter()
        .map(|x| Atom {
            atomic_number: 3,
            position: [x, 0.0, 0.0],
        })
        .collect()
}

fn molecular_chain() -> Molecule {
    Molecule::new(lithium_chain_atoms(), 0).expect("Li4 chain")
}

fn periodic_chain() -> Molecule {
    Molecule::new(lithium_chain_atoms(), 0)
        .expect("Li4 chain")
        .with_cell(
            Lattice::new([[20.0, 0.0, 0.0], [0.0, 16.0, 0.0], [0.0, 0.0, 16.0]]).expect("cell"),
        )
}

/// A lithium trimer doublet — an odd electron count, so the SCF takes the
/// unrestricted branch and `W` is assembled per spin.
fn lithium_trimer_doublet() -> Molecule {
    let atoms = [0.0, 5.0, 10.0]
        .into_iter()
        .map(|x| Atom {
            atomic_number: 3,
            position: [x, 0.0, 0.0],
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("Li3 doublet")
}

/// The SCF options of these gates: the requested temperature at the tolerances
/// the finite differences need. A central difference over `2h = 2e-3` bohr
/// amplifies residual energy noise by `500`, so the default `1e-10` energy
/// tolerance would sit right at the gate.
fn options(kt: f64) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(kt);
    options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-11);
    options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-9);
    options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-9);
    options
}

/// `(A, E)` at a displaced geometry. Rebuilt through the `Molecule`
/// constructor, which DROPS the lattice, so the cell is reattached explicitly
/// — the trap the periodic Hessian stage fell into three times.
fn displaced_energies(
    calc: &GxtbCalculator,
    reference: &Molecule,
    atom: usize,
    axis: usize,
    delta: f64,
    opts: &GeneratedScfOptions,
) -> (f64, f64) {
    let mut atoms = reference.atoms().to_vec();
    atoms[atom].position[axis] += delta;
    let mut molecule = Molecule::with_charge_and_multiplicity(
        atoms,
        reference.total_charge(),
        reference.spin_multiplicity(),
    )
    .expect("displaced molecule");
    if let Some(cell) = reference.cell() {
        molecule = molecule.with_cell(cell.clone());
    }
    let point = calc
        .calculate_with_generated_scf(&molecule, opts.clone())
        .expect("displaced SCF");
    (point.energy.free_energy(), point.energy.total())
}

#[test]
fn the_production_gradient_at_finite_temperature_is_the_free_energy_derivative() {
    let calc = calculator();
    let fixtures: [(&str, Molecule); 3] = [
        ("molecular Li4 (restricted)", molecular_chain()),
        ("periodic Li4, 20x16x16 bohr (restricted)", periodic_chain()),
        (
            "molecular Li3 doublet (unrestricted)",
            lithium_trimer_doublet(),
        ),
    ];
    for (label, molecule) in fixtures {
        let opts = options(KT);
        let reference = calc
            .calculate_with_generated_scf(&molecule, opts.clone())
            .expect("reference SCF");
        let entropy = reference.energy.free_energy() - reference.energy.total();
        let mut worst_free = 0.0f64;
        let mut worst_energy = 0.0f64;
        let mut worst_force = 0.0f64;
        let axis = 0usize;
        for atom in 0..molecule.len() {
            let (a_plus, e_plus) = displaced_energies(&calc, &molecule, atom, axis, FD_STEP, &opts);
            let (a_minus, e_minus) =
                displaced_energies(&calc, &molecule, atom, axis, -FD_STEP, &opts);
            let force_free = -(a_plus - a_minus) / (2.0 * FD_STEP);
            let force_energy = -(e_plus - e_minus) / (2.0 * FD_STEP);
            let analytic = -reference.gradient[atom][axis];
            worst_free = worst_free.max((analytic - force_free).abs());
            worst_energy = worst_energy.max((analytic - force_energy).abs());
            worst_force = worst_force.max(analytic.abs());
        }
        println!(
            "kT = {KT:.4} Eh ({:.3} eV), {label}: -T*S_el = {entropy:.6e} Eh, max |F| = \
             {worst_force:.4e} Eh/bohr | analytic vs -dA/dR: {worst_free:.3e} | analytic vs \
             -dE/dR: {worst_energy:.3e} Eh/bohr",
            KT / EV
        );
        assert!(
            worst_force > 1.0e2 * FREE_ENERGY_TOLERANCE,
            "NON-VACUITY ({label}): the largest force is {worst_force:.3e} Eh/bohr, only {:.0}x \
             the tolerance {FREE_ENERGY_TOLERANCE:.1e} — at a stationary geometry every finite \
             difference agrees and the gate proves nothing",
            worst_force / FREE_ENERGY_TOLERANCE
        );
        assert!(
            entropy < -1.0e-4,
            "NON-VACUITY ({label}): the entropy term is {entropy:.3e} Eh — the state is not \
             smeared, so the aufbau and Fermi fills coincide and the gate proves nothing"
        );
        assert!(
            worst_free <= FREE_ENERGY_TOLERANCE,
            "{label}: the analytic gradient is not -dA/dR — it misses the central difference of \
             the FREE ENERGY by {worst_free:.3e} Eh/bohr (tolerance \
             {FREE_ENERGY_TOLERANCE:.1e}). The energy-weighted density W must carry the SAME \
             occupations the density does"
        );
        assert!(
            worst_energy > 20.0 * worst_free.max(1.0e-12),
            "NON-VACUITY ({label}): differencing E instead of A must MISS. It agrees to \
             {worst_energy:.3e} against {worst_free:.3e}, so this fixture cannot tell A from E"
        );
    }
}

/// The two Fermi-weighted `W` builders in the crate must not drift apart.
///
/// `dfpt::dynmat_q::fermi_energy_weighted_density` was written first, for the
/// `D(q)` frozen leg, and installs itself as
/// `ElectronicState::energy_weighted_density_override`;
/// `scf::fermi_energy_weighted_density` is the one the production gradient now
/// uses. They implement one formula and are assembled differently — the `D(q)`
/// copy scales the whole coefficient block, the `scf` one filters the empty
/// orbitals out first and reuses `occupied_outer_product` — so they agree to
/// rounding rather than bit for bit, and nothing but this gate would notice if
/// one of them were edited alone.
#[test]
fn the_two_fermi_weighted_energy_densities_agree() {
    let calc = calculator();
    let molecule = periodic_chain();
    let (_, state) = calc
        .calculate_with_generated_state(&molecule, options(KT))
        .expect("metallic SCF");
    let electronic = &state.electronic_state;
    let fock = electronic.fock.as_ref().expect("Fock");
    let overlap = electronic.overlap.as_ref().expect("overlap");
    let electrons = electronic.electron_count.expect("electron count");
    let from_scf = gxtb_rs::scf::fermi_energy_weighted_density(fock, overlap, electrons, KT)
        .expect("scf Fermi W");
    let from_dfpt =
        gxtb_rs::dfpt::dynmat_q::fermi_energy_weighted_density(fock, overlap, electrons, KT)
            .expect("dfpt Fermi W");
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for mu in 0..from_scf.nrows() {
        for nu in 0..from_scf.ncols() {
            worst = worst.max((from_scf[(mu, nu)] - from_dfpt[(mu, nu)]).abs());
            scale = scale.max(from_scf[(mu, nu)].abs());
        }
    }
    println!("scf vs dfpt Fermi W: worst |dW| = {worst:.3e} on a scale of {scale:.3e}");
    assert!(
        scale > 1.0e-3,
        "NON-VACUITY: the energy-weighted density is {scale:.3e}, essentially zero"
    );
    assert!(
        worst <= 1.0e-12 * scale.max(1.0),
        "the two Fermi-weighted W builders disagree by {worst:.3e} on a scale of {scale:.3e}"
    );
}

/// `kT = 0` must not reach the smeared builders at all.
///
/// The point of branching on the temperature, rather than routing everything
/// through `fermi_occupations` (which does reduce to the aufbau fill at
/// `kT = 0`), is that the integer path keeps its exact arithmetic — the
/// bit-parity fixtures run there. The smeared builders therefore REFUSE a
/// non-positive temperature instead of quietly returning the same numbers by a
/// different accumulation order.
#[test]
fn the_smeared_builders_refuse_a_zero_temperature() {
    let calc = calculator();
    let molecule = molecular_chain();
    let (_, state) = calc
        .calculate_with_generated_state(&molecule, GeneratedScfOptions::default())
        .expect("cold SCF");
    let electronic = &state.electronic_state;
    assert_eq!(
        electronic.electronic_kt,
        Some(0.0),
        "the default run must RECORD kT = 0 on the state, not leave it unknown"
    );
    let fock = electronic.fock.as_ref().expect("Fock");
    let overlap = electronic.overlap.as_ref().expect("overlap");
    let electrons = electronic.electron_count.expect("electron count");
    gxtb_rs::scf::fermi_energy_weighted_density(fock, overlap, electrons, 0.0)
        .expect_err("kT = 0 must be refused by the smeared builder");
    gxtb_rs::scf::spin_fermi_energy_weighted_density(fock, overlap, electrons as f64 / 2.0, -1.0)
        .expect_err("a negative kT must be refused by the smeared spin builder");
}
