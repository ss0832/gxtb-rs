// This file is part of gxtb-rs.
//! electronic Boltzmann transport — ELECTRONIC Boltzmann transport in the constant
//! relaxation time approximation.
//!
//! Not the PHONON Boltzmann solver, which design §18.1 (quasi-harmonic expansion and thermal transport) puts out of scope
//! by name. This is the closed-form transport integral over the band
//! velocities band-derived quantities produces analytically.
//!
//! The gates, in the order they matter:
//!
//! 1. **Wiedemann–Franz.** The Lorenz number of a metal approaches `π²/3`
//!    (in `(k_B/e)²`) as `T` falls. It is the strongest available check,
//!    because it ties `M⁰` and `M²` together through a constant that depends
//!    on NOTHING in the crystal — no fitted parameter can make a wrong
//!    integral land on `π²/3`.
//! 2. **The Mott/Sommerfeld thermopower.** `S → −(π²/3) kT d ln σ/dμ`, with
//!    the `μ` derivative taken as a RICHARDSON-ARBITRATED central difference,
//!    so the gate rejects itself if that difference is not in its `O(h²)`
//!    regime.
//! 3. **An insulator's conductivity is ACTIVATED**, with the measured
//!    activation energy against the measured `min(E_c − μ, μ − E_v)`.
//! 4. Identities: carrier conservation, Onsager symmetry (MEASURED, never
//!    imposed), the range identity that the higher moments live where `σ`
//!    does, and cubic isotropy of `σ` in an `O_h` cell.
//!
//! # The mesh is the real constraint, and the tests say so
//!
//! The Fermi window is `1/(4kT cosh²)`, about `10 kT` wide. On a band of width
//! `W` that is a fraction `≈ 10kT/W` of the zone, so a mesh of `n` divisions
//! puts about `10 n kT / W` points inside it. Below a handful of points the
//! integrals are sampling noise, and every low-temperature statement here is
//! an asymptotic one — so each ladder REPORTS its point count and the tests
//! choose `n` from it rather than from habit.

use gxtb_rs::dfpt::boltzmann::{
    SOMMERFELD_LORENZ, TransportChannel, TransportRequest, boltzmann_transport,
};
use gxtb_rs::dfpt::dk_sternheimer::BlochImages;
use gxtb_rs::dfpt::field::primitive_ao_positions;
use gxtb_rs::dfpt::ground_state::BlochGroundState;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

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

/// An EVENLY spaced hydrogen chain: one atom and ONE electron per cell, so the
/// single band is HALF FILLED and the crystal is a metal. That is what the
/// Wiedemann–Franz and Mott gates need — both are statements about a Fermi
/// surface, and neither says anything about a gapped crystal.
fn hydrogen_metal(spacing: f64) -> Molecule {
    let vacuum = 16.0_f64;
    Molecule::new(
        vec![Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.0],
        }],
        0,
    )
    .expect("hydrogen chain")
    .with_cell(
        Lattice::new([[spacing, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
            .expect("orthorhombic"),
    )
}

/// A DIMERIZED hydrogen chain: two atoms and two electrons per cell, gapped.
fn hydrogen_insulator(intra: f64, inter: f64) -> Molecule {
    let a = intra + inter;
    let vacuum = 16.0_f64;
    Molecule::new(
        [0.0f64, intra]
            .iter()
            .map(|&x| Atom {
                atomic_number: 1,
                position: [x, 0.0, 0.0],
            })
            .collect(),
        0,
    )
    .expect("dimerized chain")
    .with_cell(
        Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
            .expect("orthorhombic"),
    )
}

/// Six hydrogens at `±d` along each Cartesian axis in a CUBIC cell: `O_h`,
/// and metallic at `Γ` (the `T_1u` triplet straddles the Fermi level).
fn hydrogen_octahedron(side: f64, d: f64) -> Molecule {
    let mut atoms = Vec::with_capacity(6);
    for axis in 0..3 {
        for sign in [1.0f64, -1.0] {
            let mut position = [0.0f64; 3];
            position[axis] = sign * d;
            atoms.push(Atom {
                atomic_number: 1,
                position,
            });
        }
    }
    Molecule::new(atoms, 0)
        .expect("hydrogen octahedron")
        .with_cell(
            Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("cubic"),
        )
}

/// The converged BvK state's minimum-image family, its electron count and its
/// band filling. `occupied_bands()` is deliberately NOT called: it refuses an
/// odd electron count by name, and an odd electron count is exactly the METAL
/// these gates are about.
fn channel_of(primitive: &Molecule, replication: [usize; 3]) -> (BlochImages, f64, f64) {
    let calc = calculator();
    let supercell = gxtb_rs::phonon::supercell::build_supercell(primitive, replication)
        .expect("supercell")
        .molecule;
    let state = calc
        .generate_scf_state(&supercell, options())
        .expect("supercell SCF");
    let ground = BlochGroundState::from_supercell_state(&state, &supercell, replication)
        .expect("Bloch ground state");
    let ao_position =
        primitive_ao_positions(&state, &supercell, ground.nao_primitive).expect("AO centres");
    let electrons = ground.electrons_per_cell as f64;
    let filling = ground.f_max();
    (
        BlochImages::of(&ground, &ao_position).expect("minimum-image family"),
        filling,
        electrons,
    )
}

fn request(mesh: [usize; 3], kelvin: f64) -> TransportRequest {
    TransportRequest {
        mesh,
        temperature_kelvin: kelvin,
        chemical_potential: None,
        doping_per_cell: 0.0,
        degeneracy_tolerance: None,
    }
}

/// How many mesh points land inside the Fermi window — the number that says
/// whether a low-temperature statement is physics or sampling noise.
fn window_occupancy(images: &BlochImages, mesh: [usize; 3], kelvin: f64, mu: f64) -> usize {
    let kt = kelvin * 3.166_808_578_545_117e-6;
    let divisions = mesh[0];
    (0..divisions)
        .filter(|&i| {
            let k = [i as f64 / divisions as f64, 0.0, 0.0];
            images
                .solve_at(k)
                .expect("eigen")
                .values
                .iter()
                .any(|e| ((e - mu) / kt).abs() < 5.0)
        })
        .count()
}

#[test]
#[ignore = "expensive: a [6,1,1] metallic-chain SCF plus a 4-temperature ladder over a 2000-point k mesh"]
fn the_lorenz_number_of_a_metal_approaches_the_sommerfeld_value() {
    let (images, filling, electrons) = channel_of(&hydrogen_metal(1.9), [6, 1, 1]);
    let channels = [TransportChannel {
        images: &images,
        degeneracy: filling,
        electrons_per_cell: electrons,
    }];
    let mesh = [2000usize, 1, 1];
    let mut ladder = Vec::new();
    for kelvin in [4000.0f64, 2000.0, 1000.0, 500.0] {
        let result = boltzmann_transport(&channels, &request(mesh, kelvin)).expect("transport");
        let lorenz = result.lorenz_average().expect("a metal conducts");
        let points = window_occupancy(&images, mesh, kelvin, result.chemical_potential);
        eprintln!(
            "electronic Boltzmann transport WIEDEMANN-FRANZ [H metal chain, {mesh:?}]: T = {kelvin:.0} K, mu = \
             {:.9} Eh, carriers {:.12}/cell (residual {:.3e}), sigma_xx/tau = {:.6e}, \
             L = {lorenz:.6} (k_B/e)^2 vs pi^2/3 = {SOMMERFELD_LORENZ:.6}; |L - pi^2/3| = \
             {:.3e}; {points} mesh points inside the Fermi window; conducting directions \
             {}; Onsager defect {:.3e}; range defect {:.3e}",
            result.chemical_potential,
            result.carriers_per_cell,
            result.carrier_residual,
            result.sigma_over_tau[0][0],
            (lorenz - SOMMERFELD_LORENZ).abs(),
            result.conducting_directions,
            result.onsager_defect,
            result.range_defect,
        );
        assert!(
            result.carrier_residual <= 1.0e-12,
            "the chemical potential does not reproduce the carrier count: residual {:.3e}",
            result.carrier_residual
        );
        assert_eq!(
            result.onsager_defect, 0.0,
            "sigma is built from the v_a v_b outer product and is symmetric by \
             construction; a non-zero defect is an assembly fault, not a tolerance"
        );
        assert!(
            points >= 8,
            "only {points} mesh points lie inside the Fermi window at {kelvin:.0} K; below a \
             handful the integrals are sampling noise and the gate would be measuring the \
             mesh"
        );
        ladder.push((kelvin, lorenz));
    }
    // Wiedemann-Franz is a T -> 0 statement, so what is asserted is the
    // APPROACH and then the endpoint — not a single value that could be hit
    // by accident at one temperature.
    for window in ladder.windows(2) {
        let (hot, cold) = (window[0], window[1]);
        assert!(
            (cold.1 - SOMMERFELD_LORENZ).abs() < (hot.1 - SOMMERFELD_LORENZ).abs(),
            "cooling from {:.0} K to {:.0} K moved the Lorenz number AWAY from pi^2/3: \
             {:.6} -> {:.6}",
            hot.0,
            cold.0,
            hot.1,
            cold.1
        );
    }
    let coldest = ladder.last().expect("ladder").1;
    assert!(
        (coldest - SOMMERFELD_LORENZ).abs() <= 0.02 * SOMMERFELD_LORENZ,
        "the coldest Lorenz number is {coldest:.6} against pi^2/3 = {SOMMERFELD_LORENZ:.6}, \
         a relative miss of {:.3e}",
        (coldest - SOMMERFELD_LORENZ).abs() / SOMMERFELD_LORENZ
    );
}

#[test]
#[ignore = "expensive: a [6,1,1] metallic-chain SCF plus a 3-temperature Mott ladder, each with a 3-step mu difference"]
fn the_thermopower_approaches_its_mott_sommerfeld_limit() {
    let (images, filling, electrons) = channel_of(&hydrogen_metal(1.9), [6, 1, 1]);
    let channels = [TransportChannel {
        images: &images,
        degeneracy: filling,
        electrons_per_cell: electrons,
    }];
    let mesh = [2000usize, 1, 1];
    let mut ratios = Vec::new();
    for kelvin in [4000.0f64, 2000.0, 1000.0] {
        let result = boltzmann_transport(&channels, &request(mesh, kelvin)).expect("transport");
        let mu = result.chemical_potential;
        let kt = result.kt;
        // `d ln sigma / d mu` as a RICHARDSON-ARBITRATED central difference.
        // The step is in units of kT, so the ladder is the same shape at
        // every temperature.
        let sigma_at = |shift: f64| -> f64 {
            let mut probe = request(mesh, kelvin);
            probe.chemical_potential = Some(mu + shift);
            boltzmann_transport(&channels, &probe)
                .expect("transport")
                .sigma_over_tau[0][0]
        };
        let derivative = |h: f64| -> f64 { (sigma_at(h).ln() - sigma_at(-h).ln()) / (2.0 * h) };
        let base = 0.4 * kt;
        let (coarse, medium, fine) = (
            derivative(base),
            derivative(0.5 * base),
            derivative(0.25 * base),
        );
        let step_ratio = (coarse - medium).abs() / (medium - fine).abs();
        let log_derivative = (4.0 * fine - medium) / 3.0;
        let mott = -SOMMERFELD_LORENZ * kt * log_derivative;
        let measured = result.seebeck[0][0];
        let ratio = measured / mott;
        eprintln!(
            "electronic Boltzmann transport MOTT [H metal chain, {mesh:?}]: T = {kelvin:.0} K, kT = {kt:.6e} Eh, \
             d ln sigma/d mu = {log_derivative:.6} 1/Eh (step ratio {step_ratio:.4}), Mott S \
             = {mott:.6e} k_B/e, measured S = {measured:.6e} k_B/e ({:.4} uV/K), ratio \
             {ratio:.6}",
            result.seebeck_microvolt_per_kelvin()[0][0]
        );
        assert!(
            (3.5..=4.5).contains(&step_ratio),
            "the d ln sigma/d mu central difference is NOT in its O(h^2) regime (ratio \
             {step_ratio:.4}); the Mott comparison is rejected rather than passed loosely"
        );
        assert!(
            measured.abs() > 1.0e-6,
            "the fixture's thermopower is {measured:.3e}; the gate would pass on 0 = 0"
        );
        ratios.push((kelvin, ratio));
    }
    // The Mott formula is the LEADING term of a Sommerfeld expansion in
    // `(kT)^2`, so the ratio must approach 1 from below as T falls. Asserting
    // the APPROACH is what makes this a test of the expansion rather than of
    // one temperature.
    for window in ratios.windows(2) {
        let (hot, cold) = (window[0], window[1]);
        assert!(
            (cold.1 - 1.0).abs() < (hot.1 - 1.0).abs(),
            "cooling from {:.0} K to {:.0} K moved S/S_Mott AWAY from 1: {:.6} -> {:.6}",
            hot.0,
            cold.0,
            hot.1,
            cold.1
        );
    }
    let coldest = ratios.last().expect("ladder").1;
    assert!(
        (coldest - 1.0).abs() <= 0.05,
        "the coldest S/S_Mott is {coldest:.6}; the Sommerfeld leading term should be within \
         a few percent there"
    );
}

#[test]
#[ignore = "expensive: a [4,1,1] dimerized-chain SCF plus a 3-temperature activation ladder"]
fn an_insulators_conductivity_is_thermally_activated() {
    let (images, filling, electrons) = channel_of(&hydrogen_insulator(1.45, 2.9), [4, 1, 1]);
    let channels = [TransportChannel {
        images: &images,
        degeneracy: filling,
        electrons_per_cell: electrons,
    }];
    let mesh = [400usize, 1, 1];
    // The band edges and the solved mu, MEASURED on the same mesh the
    // integrals use — the activation energy is `min(E_c - mu, mu - E_v)` and
    // guessing either edge would be guessing the answer.
    let mut valence = f64::NEG_INFINITY;
    let mut conduction = f64::INFINITY;
    for index in 0..mesh[0] {
        let k = [index as f64 / mesh[0] as f64, 0.0, 0.0];
        let values = images.solve_at(k).expect("eigen").values;
        let occupied = (electrons / filling).round() as usize;
        valence = valence.max(values[occupied - 1]);
        conduction = conduction.min(values[occupied]);
    }

    let mut ladder = Vec::new();
    for kelvin in [16000.0f64, 12000.0, 8000.0] {
        let result = boltzmann_transport(&channels, &request(mesh, kelvin)).expect("transport");
        ladder.push((
            result.kt,
            result.sigma_over_tau[0][0],
            result.chemical_potential,
        ));
    }
    let mu = ladder[ladder.len() - 1].2;
    let barrier = (conduction - mu).min(mu - valence);
    let mut activations = Vec::new();
    for window in ladder.windows(2) {
        let (hot, cold) = (window[0], window[1]);
        assert!(
            cold.1 < hot.1,
            "cooling a gapped crystal must REDUCE sigma: {:.6e} at kT {:.3e} became {:.6e} \
             at kT {:.3e}",
            hot.1,
            hot.0,
            cold.1,
            cold.0
        );
        // ln sigma = const - Delta/kT  =>  Delta = -(ln s2 - ln s1)/(1/kT2 - 1/kT1)
        let slope = (cold.1.ln() - hot.1.ln()) / (1.0 / cold.0 - 1.0 / hot.0);
        activations.push(-slope);
    }
    let last = *activations.last().expect("ladder");
    eprintln!(
        "electronic Boltzmann transport ACTIVATION [H2 dimerized chain, {mesh:?}]: E_v = {valence:.9}, mu = \
         {mu:.9}, E_c = {conduction:.9} Eh; gap {:.9} Eh, barrier min(E_c - mu, mu - E_v) = \
         {barrier:.9} Eh; measured activation energies {activations:?} Eh; coldest pair \
         {last:.9} Eh, relative miss {:.3e}",
        conduction - valence,
        (last - barrier).abs() / barrier
    );
    assert!(
        barrier > 0.0,
        "the fixture is not gapped: mu = {mu:.9} sits outside [{valence:.9}, {conduction:.9}]"
    );
    // `sigma ~ exp(-Delta/kT)` is the LEADING behaviour; the prefactor carries
    // its own (algebraic) T dependence, so the measured slope approaches the
    // barrier from above rather than landing on it. What is asserted is that
    // it is the barrier and not, say, the FULL gap -- the classic off-by-two.
    assert!(
        (last - barrier).abs() <= 0.15 * barrier,
        "the measured activation energy {last:.9} Eh misses min(E_c - mu, mu - E_v) = \
         {barrier:.9} Eh by {:.1}%. The full gap is {:.9} Eh; landing near THAT instead \
         would be the off-by-two this gate exists to catch",
        100.0 * (last - barrier).abs() / barrier,
        conduction - valence
    );
}

#[test]
#[ignore = "expensive: a [3,3,3] octahedral-cell SCF (162 atoms) plus a 3D transport mesh"]
fn a_cubic_cell_conducts_isotropically() {
    let (images, filling, electrons) = channel_of(&hydrogen_octahedron(7.0, 1.5), [3, 3, 3]);
    let channels = [TransportChannel {
        images: &images,
        degeneracy: filling,
        electrons_per_cell: electrons,
    }];
    let result = boltzmann_transport(&channels, &request([10, 10, 10], 3000.0)).expect("transport");
    let principal = result.sigma_principal;
    let scale = principal.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    let anisotropy = principal[2] - principal[0];
    let mut off_diagonal = 0.0f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            if alpha != beta {
                off_diagonal = off_diagonal.max(result.sigma_over_tau[alpha][beta].abs());
            }
        }
    }
    eprintln!(
        "electronic Boltzmann transport CUBIC ISOTROPY [H6 octahedron, 10x10x10 mesh, 3000 K]: mu = {:.9} Eh, \
         carriers {:.12}/cell, sigma/tau principal [{:.9e}, {:.9e}, {:.9e}] (anisotropy \
         {anisotropy:.3e} on a scale of {scale:.3e}), worst off-diagonal \
         {off_diagonal:.3e}, L = {:?}, conducting directions {}, degenerate fraction of \
         tr(sigma) {:.3e}",
        result.chemical_potential,
        result.carriers_per_cell,
        principal[0],
        principal[1],
        principal[2],
        result.lorenz_average(),
        result.conducting_directions,
        result.degenerate_fraction,
    );
    // Non-vacuity: this gate can only test the MULTIPLET velocity trace if
    // degenerate multiplets actually carry some of the current. The
    // band-diagonal form gave a 0.9% anisotropy here, so they do — and the
    // number below is what keeps saying so if the fixture ever drifts.
    assert!(
        result.degenerate_fraction > 1.0e-3,
        "only {:.3e} of tr(sigma) comes from the off-diagonal block of the multiplet \
         velocity trace, so this fixture cannot tell the trace apart from the band-diagonal \
         product and the isotropy gate proves nothing about it",
        result.degenerate_fraction
    );
    assert!(
        scale > 1.0e-10,
        "the fixture does not conduct (largest sigma eigenvalue {scale:.3e}); an isotropy \
         gate on an insulator is vacuous"
    );
    assert_eq!(
        result.conducting_directions, 3,
        "a cubic metal conducts in three directions"
    );
    // `O_h` admits no symmetric rank-2 invariant other than a multiple of the
    // identity. An IDENTITY of the point group, asserted rather than imposed.
    assert!(
        anisotropy <= 1.0e-10 * scale,
        "a cubic cell must conduct isotropically; the principal spread is \
         {anisotropy:.3e} on a scale of {scale:.3e}"
    );
    assert!(
        off_diagonal <= 1.0e-10 * scale,
        "the cubic conductivity tensor carries an off-diagonal element {off_diagonal:.3e}"
    );
}

#[test]
#[ignore = "expensive: a [4,1,1] dimerized-chain SCF"]
fn the_vacuum_directions_of_a_chain_carry_no_thermopower() {
    let (images, filling, electrons) = channel_of(&hydrogen_insulator(1.45, 2.9), [4, 1, 1]);
    let channels = [TransportChannel {
        images: &images,
        degeneracy: filling,
        electrons_per_cell: electrons,
    }];
    let result = boltzmann_transport(&channels, &request([200, 1, 1], 16000.0)).expect("transport");
    eprintln!(
        "electronic Boltzmann transport NULL DIRECTIONS [H2 chain in vacuum]: sigma/tau principal \
         [{:.6e}, {:.6e}, {:.6e}], conducting directions {}, S diag \
         [{:.6e}, {:.6e}, {:.6e}] k_B/e, range defect {:.3e}",
        result.sigma_principal[0],
        result.sigma_principal[1],
        result.sigma_principal[2],
        result.conducting_directions,
        result.seebeck[0][0],
        result.seebeck[1][1],
        result.seebeck[2][2],
        result.range_defect,
    );
    // A chain in vacuum conducts along ONE direction. The other two are
    // EXACTLY null, and the pseudo-inverse must leave them at zero rather
    // than manufacture a thermopower by flooring a division.
    assert_eq!(
        result.conducting_directions, 1,
        "a chain in vacuum conducts along exactly one direction; the principal \
         conductivities are {:?}",
        result.sigma_principal
    );
    assert_eq!(
        result.seebeck[1][1], 0.0,
        "the y direction carries no current, so it has no thermopower at all"
    );
    assert_eq!(
        result.seebeck[2][2], 0.0,
        "the z direction carries no current, so it has no thermopower at all"
    );
    assert!(
        result.seebeck[0][0].abs() > 0.0,
        "the CONDUCTING direction must still have a thermopower; it came back exactly zero, \
         which would mean the projector dropped everything"
    );
    // The higher moments are built from the same `v_a v_b` outer products as
    // sigma, so they cannot reach outside its range. An identity, measured.
    let scale = result.sigma_principal[2].abs();
    assert!(
        result.range_defect <= 1.0e-12 * scale.max(1.0),
        "the first moment has a component outside sigma's range: {:.3e}",
        result.range_defect
    );
}

#[test]
#[ignore = "expensive: a [2,1,1] chain SCF"]
fn the_unphysical_requests_are_refused_by_name() {
    let (images, filling, electrons) = channel_of(&hydrogen_insulator(1.45, 2.9), [2, 1, 1]);
    let channels = [TransportChannel {
        images: &images,
        degeneracy: filling,
        electrons_per_cell: electrons,
    }];
    let cases: [(TransportRequest, &str); 4] = [
        (request([0, 1, 1], 300.0), "positive in every direction"),
        (request([10, 1, 1], 0.0), "finite and positive"),
        (request([10, 1, 1], -300.0), "finite and positive"),
        (
            TransportRequest {
                mesh: [10, 1, 1],
                temperature_kelvin: 300.0,
                chemical_potential: None,
                doping_per_cell: 1.0e6,
                degeneracy_tolerance: None,
            },
            "outside the band capacity",
        ),
    ];
    for (probe, needle) in cases {
        let error = boltzmann_transport(&channels, &probe)
            .expect_err("an unphysical request must be refused");
        assert!(matches!(&error,gxtb_rs::GxtbError::InvalidInput(_)),"{error}");
        let text = error.to_string();
        assert!(
            text.contains(needle),
            "the refusal does not name {needle:?}: {text}"
        );
    }
    let empty: [TransportChannel<'_>; 0] = [];
    let error = boltzmann_transport(&empty, &request([10, 1, 1], 300.0))
        .expect_err("no channel must be refused");
    assert!(
        error.to_string().contains("no reference channel"),
        "the empty-channel refusal does not say so: {error}"
    );
}

#[test]
fn resolved_flat_bands_have_no_interband_dc_conductivity() {
    use gxtb_rs::matrix::Matrix;
    let delta = 2.5e-7;
    let hop=Matrix::from_vec(2,2,vec![delta/2.0,-delta/2.0,delta/2.0,-delta/2.0]).unwrap();
    let back=Matrix::from_vec(2,2,vec![delta/2.0,delta/2.0,-delta/2.0,-delta/2.0]).unwrap();
    let zero=Matrix::zeros(2,2);
    let lattice=Lattice::new([[10.,0.,0.],[0.,10.,0.],[0.,0.,10.]]).unwrap();
    let images=BlochImages::minimum_image(&[zero.clone(),hop,back], &[Matrix::identity(2),zero.clone(),zero],
        [3,1,1], *lattice.vectors(),*lattice.reciprocal(), &[[0.;3],[1./3.,0.,0.],[2./3.,0.,0.]], &[[0.;3];2]).unwrap();
    let report=boltzmann_transport(&[TransportChannel { images:&images,degeneracy:1.0,electrons_per_cell:1.0 }],
        &TransportRequest { mesh:[9,1,1],temperature_kelvin:0.001,chemical_potential:Some(0.0),doping_per_cell:0.0,degeneracy_tolerance:None }).unwrap();
    for row in report.sigma_over_tau {
        for value in row { assert!(value.abs()<1e-30, "flat-band conductivity {value}"); }
    }
}

#[test]
fn sub_ulp_doping_moves_the_shared_transport_and_berry_potential() {
    use gxtb_rs::dfpt::berry_dipole::{
        BerryDipoleChannel, BerryDipoleRequest, berry_curvature_dipole,
    };
    use gxtb_rs::matrix::Matrix;

    let lattice = Lattice::new([[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]]).unwrap();
    let centers = [[0.0; 3]; 2];
    let bands = Matrix::from_vec(2, 2, vec![-0.5, 0.0, 0.0, 0.5]).unwrap();
    let images = BlochImages::minimum_image(
        &[bands],
        &[Matrix::identity(2)],
        [1, 1, 1],
        *lattice.vectors(),
        *lattice.reciprocal(),
        &[[0.0; 3]],
        &centers,
    )
    .unwrap();
    let transport_channels = [TransportChannel {
        images: &images,
        degeneracy: 1.0,
        electrons_per_cell: 1.0,
    }];
    let berry_channels = [BerryDipoleChannel {
        images: &images,
        ao_position: &centers,
        degeneracy: 1.0,
        electrons_per_cell: 1.0,
    }];
    let kt = 1.0e-3;
    let temperature_kelvin = kt / gxtb_rs::scf::KT_PER_KELVIN;
    let mut max_error = 0.0_f64;
    let mut max_residual: f64 = 0.0;
    for magnitude in [0.0, 2.0_f64.powi(-50), 2.0_f64.powi(-60)] {
        for sign in [-1.0, 1.0] {
            let doping = sign * magnitude;
            let mut transport_request = request([3, 1, 1], temperature_kelvin);
            transport_request.doping_per_cell = doping;
            let transport = boltzmann_transport(&transport_channels, &transport_request).unwrap();
            let berry_request = BerryDipoleRequest {
                mesh: [3; 3],
                temperature_kelvin,
                doping_per_cell: doping,
                chemical_potential: None,
                shifted: true,
            };
            let berry = berry_curvature_dipole(&berry_channels, &berry_request).unwrap();
            // The opposite spinless level contributes less than exp(-900)
            // at these doped roots. Inverting one logistic is an independent
            // reference. At neutral filling symmetry places the root at zero.
            let expected = if magnitude == 0.0 {
                0.0
            } else {
                sign * (0.5 + kt * (magnitude / (1.0 - magnitude)).ln())
            };
            for (mu, residual) in [
                (transport.chemical_potential, transport.carrier_residual),
                (berry.chemical_potential, berry.carrier_residual),
            ] {
                max_error = max_error.max((mu - expected).abs());
                assert!((mu - expected).abs() <= 3.0e-16, "doping {doping:e}, mu {mu}, expected {expected}");
                if magnitude != 0.0 {
                    max_residual = max_residual.max(residual / magnitude);
                    assert!(residual < 1.0e-12 * magnitude, "relative residual {}", residual / magnitude);
                }
            }
            eprintln!(
                "doping {doping:+.4e} e/cell: transport mu {:+.15e}, Berry mu {:+.15e} Eh",
                transport.chemical_potential, berry.chemical_potential,
            );
        }
    }
    eprintln!("maximum mu error {max_error:.3e} Eh, relative carrier residual {max_residual:.3e}");
}
