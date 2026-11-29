// This file is part of gxtb-rs.
//! The Berry curvature dipole (the Berry curvature dipole): the gates that decide whether
//! the pseudotensor the crate reports IS the Berry curvature dipole.
//!
//! The fixture is a DIATOMIC IN A CUBIC BOX, hole-doped so the Fermi level
//! sits inside its lowest (σ-bonding) band: that band is ISOLATED from every
//! other by the molecular σ/σ* gap, so its abelian curvature is smooth and a
//! mesh can resolve it. `H₂` centred in the box is centrosymmetric (`D_4h`);
//! `LiH` along `z` is polar `C_4v`; `LiH` along a generic axis is chiral
//! `C_1`. (The first fixture tried — the transport gate's H₆ octahedron,
//! whose `T_1u` triplet straddles the Fermi level — has bands degenerate
//! along the fourfold axes; a plaquette pierced by such a nodal line carries a
//! flux of order `π` whatever the mesh, MEASURED at 0.75–2.99 π on 6–24
//! meshes, and the centrosymmetric `D` came out `7e-3` instead of zero. That
//! measurement is what the library now warns with.)
//!
//! 1. INVERSION: `H₂` in the box is centrosymmetric, so `D ≡ 0` with states
//!    inside the window (the zero is symmetry, not an empty integral).
//! 2. SELECTION RULE: in polar `C_4v` the only allowed pseudotensor
//!    components are the antisymmetric pair `D_xy = −D_yx`; every other
//!    component is a structural zero and the pair is non-zero.
//! 3. COVARIANCE: the same crystal rotated rigidly by 90° about `x` gives
//!    `D' = R D Rᵀ` (a proper rotation, so the pseudotensor transforms as a
//!    tensor) — the non-zero pair moves from `xy` to `xz`.
//! 4. CONVERGENCE and the TRACE: on the chiral fixture the mesh ladder
//!    6 → 12 → 24 halves its own error, and the pseudoscalar `Tr D`, which no
//!    symmetry forbids there, is small against `max |D|` — the Fermi-sea
//!    identity `∫ f ∇·Ω = 0` in the converged limit.
//! 5. REFUSALS: a molecule, a zero temperature and a two-division mesh are
//!    typed refusals before any SCF or solve; the report path computes the
//!    same numbers as the channel path.

use gxtb_rs::dfpt::berry_dipole::{
    BerryCurvatureDipole, BerryDipoleChannel, BerryDipoleRequest, berry_curvature_dipole,
    berry_dipole_report,
};
use gxtb_rs::dfpt::dk_sternheimer::BlochImages;
use gxtb_rs::dfpt::field::primitive_ao_positions;
use gxtb_rs::dfpt::ground_state::BlochGroundState;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

/// A 10-bohr box keeps the lithium `2s`/`2p` bands narrow enough that the σ
/// band is ISOLATED (in a 7-bohr box the lithium bands are 0.5 Eh wide and
/// overlap it: the group `[0..5]` leaked across every link, MEASURED), and the
/// `[2, 2, 2]` family of a 10-bohr box is closed.
const REPLICATION: [usize; 3] = [2, 2, 2];
/// `kT = 9.5e-4 Eh`, comparable to the width of the narrow σ band.
const KELVIN: f64 = 300.0;
/// 1.5 of the σ band's 2 electrons: the Fermi level sits INSIDE the isolated
/// lowest band.
const DOPING: f64 = -0.5;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// A diatomic `first–second` of bond length `bond` (bohr) along `axis`,
/// centred in a 10-bohr cubic cell.
fn diatomic(first: u8, second: u8, bond: f64, axis: [f64; 3]) -> Molecule {
    let side = 10.0;
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let unit = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let half = 0.5 * bond;
    let atoms = vec![
        Atom {
            atomic_number: first,
            position: [-half * unit[0], -half * unit[1], -half * unit[2]],
        },
        Atom {
            atomic_number: second,
            position: [half * unit[0], half * unit[1], half * unit[2]],
        },
    ];
    Molecule::new(atoms, 0).expect("diatomic").with_cell(
        Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("cubic"),
    )
}

/// `H₂` along `z`: centrosymmetric (`D_4h`).
fn dihydrogen() -> Molecule {
    diatomic(1, 1, 1.4, [0.0, 0.0, 1.0])
}

/// `LiH` (3.0 bohr) along `axis`: polar `C_4v` on `z`, chiral `C_1` on a
/// generic axis.
fn lithium_hydride(axis: [f64; 3]) -> Molecule {
    diatomic(3, 1, 3.0, axis)
}

/// The same crystal rotated rigidly: positions and lattice rows through `r`.
fn rotated(molecule: &Molecule, r: [[f64; 3]; 3]) -> Molecule {
    let apply = |v: [f64; 3]| -> [f64; 3] {
        let mut out = [0.0f64; 3];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2];
        }
        out
    };
    let atoms = molecule
        .atoms()
        .iter()
        .map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: apply(atom.position),
        })
        .collect();
    let rows = molecule.cell().expect("cell").vectors();
    Molecule::new(atoms, 0)
        .expect("rotated")
        .with_cell(Lattice::new([apply(rows[0]), apply(rows[1]), apply(rows[2])]).expect("rotated"))
}

/// ONE supercell SCF per fixture: the minimum-image family, the AO centres,
/// the filling and the electron count.
struct Channel {
    images: BlochImages,
    ao_position: Vec<[f64; 3]>,
    degeneracy: f64,
    electrons: f64,
}

fn channel_of(primitive: &Molecule) -> Channel {
    let supercell = gxtb_rs::phonon::supercell::build_supercell(primitive, REPLICATION)
        .expect("supercell")
        .molecule;
    let state = calculator()
        .generate_scf_state(&supercell, options())
        .expect("supercell SCF");
    let ground = BlochGroundState::from_supercell_state(&state, &supercell, REPLICATION)
        .expect("Bloch ground state");
    let ao_position =
        primitive_ao_positions(&state, &supercell, ground.nao_primitive).expect("AO centres");
    let images = BlochImages::of_unaliased_metric(&ground, &ao_position, &state, &supercell)
        .expect("unaliased off-grid family, matching the report driver");
    Channel {
        images,
        ao_position,
        degeneracy: ground.f_max(),
        electrons: ground.electrons_per_cell as f64,
    }
}

fn request(mesh: usize) -> BerryDipoleRequest {
    BerryDipoleRequest {
        mesh: [mesh, mesh, mesh],
        temperature_kelvin: KELVIN,
        chemical_potential: None,
        doping_per_cell: DOPING,
        shifted: true,
    }
}

fn dipole_of(channel: &Channel, mesh: usize) -> BerryCurvatureDipole {
    let channels = [BerryDipoleChannel {
        images: &channel.images,
        ao_position: &channel.ao_position,
        degeneracy: channel.degeneracy,
        electrons_per_cell: channel.electrons,
    }];
    berry_curvature_dipole(&channels, &request(mesh)).expect("the Berry curvature dipole")
}

fn print(label: &str, d: &BerryCurvatureDipole) {
    println!(
        "[the Berry curvature dipole {label}] mesh {:?} mu {:+.6e} N {:.6} active {} groups {:?} deficit {:.3e} phase \
         {:.3e} pi",
        d.mesh,
        d.chemical_potential,
        d.carriers_per_cell,
        d.active_states,
        d.groups,
        d.worst_link_deficit,
        d.worst_plaquette_phase_over_pi
    );
    for row in &d.dipole {
        println!(
            "[the Berry curvature dipole {label}]   {:+.9e} {:+.9e} {:+.9e}",
            row[0], row[1], row[2]
        );
    }
    println!(
        "[the Berry curvature dipole {label}]   trace {:+.3e}, polar vector {:?}",
        d.trace, d.antisymmetric_vector
    );
    for line in &d.warnings {
        println!("[the Berry curvature dipole {label}]   {line}");
    }
}

/// The window is RESOLVED: no plaquette the window used carries a flux
/// anywhere near `pi` (a nodal line inside the window would), and the band
/// under the window is alone in its group.
fn assert_resolved(label: &str, d: &BerryCurvatureDipole) {
    assert!(
        d.worst_plaquette_phase_over_pi < 0.25,
        "{label}: a plaquette flux of {:.3} pi means the window sits on a band crossing",
        d.worst_plaquette_phase_over_pi
    );
    assert!(
        d.groups[0].iter().any(|g| g.len() == 1 && g[0] == 0),
        "{label}: the lowest band is not alone in its group: {:?}",
        d.groups
    );
}

/// GATE 1: inversion symmetry makes every component a structural zero, with
/// states inside the window so the zero is not an empty integral.
#[test]
fn a_centrosymmetric_crystal_has_no_berry_curvature_dipole() {
    let d = dipole_of(&channel_of(&dihydrogen()), 6);
    print("D4h", &d);
    assert_resolved("D4h", &d);
    assert!(
        d.active_states > 0,
        "the window is empty; the zero would be vacuous"
    );
    assert!(
        d.carrier_residual <= 1.0e-9,
        "mu did not close: {:.3e}",
        d.carrier_residual
    );
    assert!(
        d.max_abs() <= 1.0e-10,
        "a centrosymmetric crystal carries a dipole of {:.3e}",
        d.max_abs()
    );
}

/// GATE 2: the polar `C_4v` selection rule — only `D_xy = −D_yx` survives,
/// and it is not zero.
#[test]
fn a_polar_c4v_crystal_keeps_only_the_antisymmetric_pair_dual_to_its_axis() {
    let d = dipole_of(&channel_of(&lithium_hydride([0.0, 0.0, 1.0])), 8);
    print("C4v", &d);
    assert_resolved("C4v", &d);
    assert!(d.active_states > 0);
    let scale = d.dipole[0][1].abs();
    assert!(
        scale > 1.0e-9,
        "the polar crystal carries no dipole ({scale:.3e}): vacuous"
    );
    assert!(
        (d.dipole[0][1] + d.dipole[1][0]).abs() <= 1.0e-8 * scale,
        "D_xy = {:+.6e} and D_yx = {:+.6e} are not antisymmetric",
        d.dipole[0][1],
        d.dipole[1][0]
    );
    for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 2), (2, 0), (1, 2), (2, 1)] {
        assert!(
            d.dipole[a][b].abs() <= 1.0e-6 * scale,
            "D[{a}][{b}] = {:+.6e} is forbidden in C_4v (scale {scale:.3e})",
            d.dipole[a][b]
        );
    }
    assert!(
        d.trace.abs() <= 1.0e-6 * scale,
        "a mirror forbids the trace: {:+.3e}",
        d.trace
    );
    assert!(d.antisymmetric_vector[2].abs() > 1.0e-9);
}

/// GATE 3: a rigid rotation carries the dipole with it, `D' = R D Rᵀ`.
#[test]
fn the_dipole_is_covariant_under_a_rigid_rotation() {
    let crystal = lithium_hydride([0.0, 0.0, 1.0]);
    let r = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let d = dipole_of(&channel_of(&crystal), 6);
    let d_rotated = dipole_of(&channel_of(&rotated(&crystal, r)), 6);
    print("C4v", &d);
    print("C4v rotated", &d_rotated);
    assert_resolved("C4v", &d);
    let scale = d.max_abs();
    assert!(scale > 1.0e-9);
    let mut worst = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            let mut expected = 0.0;
            for c in 0..3 {
                for e in 0..3 {
                    expected += r[a][c] * d.dipole[c][e] * r[b][e];
                }
            }
            worst = worst.max((d_rotated.dipole[a][b] - expected).abs());
        }
    }
    println!(
        "[the Berry curvature dipole covariance] worst |D_rotated - R D R^T| = {worst:.3e} (scale {scale:.3e})"
    );
    assert!(
        worst <= 1.0e-8 * scale,
        "the dipole is not covariant: {worst:.3e}"
    );
    assert!((d_rotated.dipole[0][2] - d.dipole[0][1]).abs() <= 1.0e-8 * scale);
}

/// GATE 4: the mesh ladder converges and the pseudoscalar trace, which no
/// symmetry forbids on a chiral fixture, is small against the tensor.
#[test]
fn the_dipole_converges_with_the_mesh_and_its_trace_is_small_on_a_chiral_crystal() {
    let channel = channel_of(&lithium_hydride([0.3, 0.2, 1.0]));
    let ladder: Vec<BerryCurvatureDipole> = [6usize, 12, 24]
        .iter()
        .map(|&m| dipole_of(&channel, m))
        .collect();
    for d in &ladder {
        print("the perturbation abstraction", d);
        assert_resolved("the perturbation abstraction", d);
    }
    let scale = ladder[2].max_abs();
    assert!(scale > 1.0e-9, "vacuous: {scale:.3e}");
    let gap = |x: &BerryCurvatureDipole, y: &BerryCurvatureDipole| -> f64 {
        let mut worst = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((x.dipole[a][b] - y.dipole[a][b]).abs());
            }
        }
        worst
    };
    let coarse = gap(&ladder[0], &ladder[1]);
    let fine = gap(&ladder[1], &ladder[2]);
    println!(
        "[the Berry curvature dipole convergence] |D(6) - D(12)| = {coarse:.3e}, |D(12) - D(24)| = {fine:.3e}, ratio \
         {:.3}, trace at 24: {:+.3e} (scale {scale:.3e})",
        coarse / fine.max(1.0e-300),
        ladder[2].trace
    );
    assert!(
        fine <= 0.5 * coarse,
        "the mesh ladder does not converge: {coarse:.3e} -> {fine:.3e}"
    );
    assert!(
        ladder[2].trace.abs() <= 0.2 * scale,
        "the trace {:+.3e} is not small against the tensor {scale:.3e}",
        ladder[2].trace
    );
}

/// GATE 5: typed refusals before any work, and the report path (the one the
/// surfaces call) agrees with the channel path bit for bit.
#[test]
fn the_report_refuses_a_molecule_a_zero_temperature_and_a_two_division_mesh_and_matches() {
    let calc = calculator();
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.4, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("H2");
    let error = berry_dipole_report(&calc, &molecule, &options(), [1, 1, 1], &request(4))
        .expect_err("a molecule has no cell");
    assert!(error.to_string().contains("cell"), "{error}");
    let crystal = dihydrogen();
    let mut cold = request(4);
    cold.temperature_kelvin = 0.0;
    let error = berry_dipole_report(&calc, &crystal, &options(), REPLICATION, &cold)
        .expect_err("kT = 0 has no window");
    assert!(error.to_string().contains("temperature"), "{error}");
    let error = berry_dipole_report(&calc, &crystal, &options(), REPLICATION, &request(2))
        .expect_err("two divisions cannot host a plaquette");
    assert!(error.to_string().contains("3 divisions"), "{error}");
    let polar = lithium_hydride([0.0, 0.0, 1.0]);
    let report = berry_dipole_report(&calc, &polar, &options(), REPLICATION, &request(6))
        .expect("the report");
    let direct = dipole_of(&channel_of(&polar), 6);
    for a in 0..3 {
        for b in 0..3 {
            assert_eq!(
                report.result.dipole[a][b].to_bits(),
                direct.dipole[a][b].to_bits(),
                "the report and the channel path disagree at [{a}][{b}]"
            );
        }
    }
    assert!(!report.messages.is_empty());
    assert!(
        report
            .messages
            .iter()
            .any(|line| line.contains("the Berry curvature dipole"))
    );
}
