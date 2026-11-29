// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Edge-case robustness tests for the release build: a single atom, monatomic
//! ions (cation / anion / open-shell radical), and a linear molecule. These
//! exercise the degenerate geometries where the pair loops, the CPHF occ/virt
//! split, and the acoustic sum rule are most likely to misbehave. They assert
//! only robust, geometry-independent invariants (no re-convergence to a
//! reference), so they double as a smoke test for the public API surface.

use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore, analytic_hessian,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn atom(z: u8, position: [f64; 3]) -> Atom {
    Atom {
        atomic_number: z,
        position,
    }
}

fn energy_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

/// A single closed-shell atom (neon) must converge to a finite energy, a
/// (near-)zero gradient, and a zero dipole -- and its analytic Hessian must be
/// the exact 3x3 zero matrix (a lone atom has no restoring force: moving it is
/// a pure translation, so every second derivative vanishes by the acoustic sum
/// rule).
#[test]
fn single_closed_shell_atom() {
    let calc = calculator();
    let molecule = Molecule::new(vec![atom(10, [0.0, 0.0, 0.0])], 0).expect("neon atom");

    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let result = calc
        .calculate_with_generated_scf(&molecule, options.clone())
        .expect("neon single point");
    assert!(
        result.energy.total().is_finite(),
        "neon energy not finite: {}",
        result.energy.total()
    );
    for (a, g) in result.gradient.iter().enumerate() {
        for (axis, &value) in g.iter().enumerate() {
            assert!(
                value.abs() < 1.0e-7,
                "neon gradient[{a}][{axis}] = {value} (should vanish)"
            );
        }
    }
    let dipole = result
        .dipole
        .expect("neon is molecular, so it has a length-gauge dipole");
    for (axis, &value) in dipole.iter().enumerate() {
        assert!(value.abs() < 1.0e-8, "neon dipole[{axis}] = {value}");
    }

    let hessian = analytic_hessian(&calc, &molecule, &options).expect("neon analytic hessian");
    assert_eq!(hessian.nrows(), 3);
    assert_eq!(hessian.ncols(), 3);
    let mut worst = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            worst = worst.max(hessian[(a, b)].abs());
        }
    }
    assert!(
        worst < 1.0e-6,
        "single-atom Hessian not zero: worst {worst:.3e}"
    );
}

/// A monatomic ION converges and stays charge-consistent: the single Mulliken
/// atomic charge equals the total molecular charge (cation Na+ and anion F-).
fn monatomic_ion_charge_consistent(z: u8, charge: i32, label: &str) {
    let calc = calculator();
    let molecule =
        Molecule::with_charge_and_multiplicity(vec![atom(z, [0.0, 0.0, 0.0])], charge, 1)
            .unwrap_or_else(|err| panic!("{label} construction: {err}"));
    let generated = calc
        .generate_scf_state(&molecule, energy_options())
        .unwrap_or_else(|err| panic!("{label} SCF: {err}"));
    let result = calc
        .calculate(&molecule, &generated.electronic_state)
        .unwrap_or_else(|err| panic!("{label} calculate: {err}"));
    assert!(
        result.energy.total().is_finite(),
        "{label} energy not finite"
    );
    let charges = generated
        .electronic_state
        .atomic_charges
        .as_ref()
        .unwrap_or_else(|| panic!("{label} has no Mulliken charges"));
    let total: f64 = charges.iter().sum();
    assert!(
        (total - charge as f64).abs() < 1.0e-6,
        "{label} Mulliken charge sum {total} != {charge}"
    );
}

#[test]
fn monatomic_cation() {
    monatomic_ion_charge_consistent(11, 1, "Na+");
}

#[test]
fn monatomic_anion() {
    monatomic_ion_charge_consistent(9, -1, "F-");
}

/// An open-shell radical atom (H, doublet) converges through the UHF path and
/// its analytic (UCPHF) Hessian is the 3x3 zero matrix.
#[test]
fn single_open_shell_atom() {
    let calc = calculator();
    let molecule = Molecule::with_charge_and_multiplicity(vec![atom(1, [0.0, 0.0, 0.0])], 0, 2)
        .expect("hydrogen radical");
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let result = calc
        .calculate_with_generated_scf(&molecule, options.clone())
        .expect("H radical single point");
    assert!(result.energy.total().is_finite());

    let hessian = analytic_hessian(&calc, &molecule, &options).expect("H analytic hessian");
    let mut worst = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            worst = worst.max(hessian[(a, b)].abs());
        }
    }
    assert!(
        worst < 1.0e-6,
        "single open-shell atom Hessian not zero: worst {worst:.3e}"
    );
}

/// A LINEAR molecule (CO2 along z): the analytic Hessian obeys the acoustic sum
/// rule (each 3x3 column-atom block sum vanishes => the three rigid
/// translations are exact zero modes at ANY geometry), and the matrix is
/// symmetric. This is the invariant most sensitive to a missing cross term in
/// the linear-geometry diatomic frame.
#[test]
fn linear_molecule_acoustic_sum() {
    let calc = calculator();
    // Roughly-linear CO2 along z (Bohr); not optimized, so only the three
    // translational modes are guaranteed zero (rotations need a stationary
    // point) -- the acoustic sum rule holds regardless.
    let molecule = Molecule::new(
        vec![
            atom(6, [0.0, 0.0, 0.0]),
            atom(8, [0.0, 0.0, 2.2]),
            atom(8, [0.0, 0.0, -2.2]),
        ],
        0,
    )
    .expect("CO2");
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let hessian = analytic_hessian(&calc, &molecule, &options).expect("CO2 analytic hessian");
    let ndof = 3 * molecule.len();
    assert_eq!(hessian.nrows(), ndof);

    // Symmetry.
    let mut asym = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            asym = asym.max((hessian[(a, b)] - hessian[(b, a)]).abs());
        }
    }
    assert!(asym < 1.0e-6, "CO2 Hessian antisymmetry {asym:.3e}");

    // Acoustic sum: sum over the moved atom of each 3x3 block vanishes.
    let nat = molecule.len();
    let mut worst = 0.0_f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            for j in 0..nat {
                let mut sum = 0.0;
                for i in 0..nat {
                    sum += hessian[(3 * i + alpha, 3 * j + beta)];
                }
                worst = worst.max(sum.abs());
            }
        }
    }
    assert!(
        worst < 1.0e-5,
        "CO2 acoustic sum rule violated: worst block-column sum {worst:.3e}"
    );
}

/// The reported TOTAL energy must not depend on whether the gradient
/// derivative buffers were built (the symmetric BOCORR dual regression: the BOCORR block of the
/// buffers-ON assembly used the S·P·S sandwich dual while the SCF and the
/// buffers-OFF report used the symmetric Mulliken dual ½(PS+SP), so the two
/// modes reported different exchange energies — and the analytic gradient
/// differentiated a functional the SCF never converged). Molecular AND
/// periodic (compact water crystal) probes.
#[test]
fn energy_is_derivative_buffer_mode_invariant() {
    use gxtb_rs::periodic::Lattice;
    let calculator = calculator();
    let water = Molecule::new(
        vec![
            atom(8, [0.0, 0.0, -0.143225]),
            atom(1, [0.0, 1.489554, 1.136548]),
            atom(1, [0.0, -1.489554, 1.136548]),
        ],
        0,
    )
    .expect("water");
    let crystal = water.clone().with_cell(
        Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).expect("cell"),
    );
    for molecule in [water, crystal] {
        let mut with_buffers = GeneratedScfOptions::default();
        with_buffers.include_derivative_buffers = true;
        let mut without_buffers = GeneratedScfOptions::default();
        without_buffers.include_derivative_buffers = false;
        let on = calculator
            .calculate_with_generated_scf(&molecule, with_buffers)
            .expect("buffers-on")
            .energy
            .total();
        let off = calculator
            .calculate_with_generated_scf(&molecule, without_buffers)
            .expect("buffers-off")
            .energy
            .total();
        assert!(
            (on - off).abs() < 1.0e-10,
            "total energy must be buffer-mode invariant: on = {on:.14e}, off = {off:.14e}"
        );
    }
}

/// Generated-state energy requests must expose no partial derivative.
#[test]
fn bufferless_single_points_omit_the_gradient_in_molecules_and_cells() {
    use gxtb_rs::periodic::Lattice;

    let calculator = calculator();
    let hydrogen = Molecule::new(vec![atom(1, [0.0; 3]), atom(1, [1.26, 0.28, 0.53])], 0).unwrap();
    let cell = Lattice::new([[11.0, 0.0, 0.0], [0.8, 12.0, 0.0], [0.3, 0.5, 13.0]]).unwrap();
    let periodic = hydrogen.clone().with_cell(cell);
    let mut gradient_options = GeneratedScfOptions::default();
    gradient_options.scf.energy_tolerance = 1e-12;
    gradient_options.scf.density_tolerance = 1e-11;
    gradient_options.scf.residual_tolerance = 1e-10;
    let mut energy_options = gradient_options.clone();
    energy_options.include_derivative_buffers = false;

    for (label, molecule) in [("molecule", hydrogen), ("Gamma cell", periodic)] {
        let (energy_only, state) = calculator
            .calculate_with_generated_state(&molecule, energy_options.clone())
            .unwrap();
        assert!(state.scf.converged && state.scc_converged);
        assert!(
            energy_only.gradient.is_empty(),
            "{label}: leaked a partial gradient"
        );
        assert!(energy_only.cartesian_gradient().is_none());
        let explicit = calculator
            .calculate(&molecule, &state.electronic_state)
            .unwrap();
        assert!(explicit.cartesian_gradient().is_none());
        assert_eq!(
            energy_only.energy.total().to_bits(),
            explicit.energy.total().to_bits()
        );
        let wrapper = calculator
            .calculate_with_generated_scf(&molecule, energy_options.clone())
            .unwrap();
        assert!(wrapper.cartesian_gradient().is_none());
        assert_eq!(
            energy_only.energy.total().to_bits(),
            wrapper.energy.total().to_bits()
        );

        let gradient_point = calculator
            .calculate_with_generated_scf(&molecule, gradient_options.clone())
            .unwrap();
        let gradient = gradient_point
            .cartesian_gradient()
            .expect("requested gradient");
        assert_eq!(gradient.len(), molecule.len());
        assert!((gradient_point.energy.total() - energy_only.energy.total()).abs() < 1e-11);
        assert!(gradient.iter().flatten().any(|g| g.abs() > 1e-4));

        let displaced_energy = |coordinate: usize, delta: f64| {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += delta;
            let mut shifted = Molecule::new(atoms, molecule.total_charge()).unwrap();
            if let Some(cell) = molecule.cell() {
                shifted = shifted.with_cell(cell.clone());
            }
            let (point, state) = calculator
                .calculate_with_generated_state(&shifted, energy_options.clone())
                .unwrap();
            assert!(state.scf.converged && state.scc_converged);
            point.energy.total()
        };
        let mut max_error = 0.0_f64;
        for (coordinate, &analytic) in gradient.iter().flatten().enumerate() {
            let centered = [0.004, 0.002, 0.001, 0.0005].map(|step| {
                (displaced_energy(coordinate, step) - displaced_energy(coordinate, -step))
                    / (2.0 * step)
            });
            let reference = (4.0 * centered[3] - centered[2]) / 3.0;
            let error = (analytic - reference).abs();
            let [coarse, middle, fine, finest] = centered;
            eprintln!(
                "{label}\t{coordinate}\t{analytic:.17e}\t{coarse:.17e}\t{middle:.17e}\t\
                 {fine:.17e}\t{finest:.17e}\t{reference:.17e}\t{error:.9e}"
            );
            assert!(
                error < 1e-7,
                "{label} coordinate {coordinate}: analytic {analytic:.10e}, differences {centered:?}"
            );
            max_error = max_error.max(error);
        }
        eprintln!(
            "{label}: all six gradients vs re-converged energy, max error {max_error:.9e} Eh/bohr"
        );
    }
}

#[test]
fn frozen_phonons_request_gradients_with_energy_only_scf_settings() {
    use gxtb_rs::periodic::Lattice;
    use gxtb_rs::phonon::frozen_phonon::frozen_phonon_force_constants;

    let calculator = calculator();
    let cell = Lattice::new([[18.0, 0.0, 0.0], [0.8, 19.0, 0.0], [0.3, 0.5, 20.0]]).unwrap();
    let hydrogen = |distance| {
        Molecule::new(vec![atom(1, [0.0; 3]), atom(1, [distance, 0.0, 0.0])], 0)
            .unwrap()
            .with_cell(cell.clone())
    };
    let mut settings = GeneratedScfOptions {
        include_derivative_buffers: false,
        ..Default::default()
    };
    settings.scf.energy_tolerance = 1e-12;
    settings.scf.density_tolerance = 1e-11;
    settings.scf.residual_tolerance = 1e-10;
    let distance = 1.4;
    let (constants, _) =
        frozen_phonon_force_constants(&calculator, &hydrogen(distance), [1; 3], &settings, 0.001)
            .unwrap();
    assert!(constants.converged, "{:?}", constants.warnings);
    assert_eq!(constants.blocks.len(), 1);
    assert!(constants.blocks[0].data().iter().all(|x| x.is_finite()));
    let actual = constants.blocks[0][(3, 3)];

    let energy = |distance| {
        let (point, state) = calculator
            .calculate_with_generated_state(&hydrogen(distance), settings.clone())
            .unwrap();
        assert!(state.scf.converged && state.scc_converged);
        assert!(point.cartesian_gradient().is_none());
        point.energy.total()
    };
    let center = energy(distance);
    let second = |h| (energy(distance + h) - 2.0 * center + energy(distance - h)) / (h * h);
    let reference = (4.0 * second(0.001) - second(0.002)) / 3.0;
    assert!(
        reference.abs() > 0.1,
        "reference force constant {reference:e}"
    );
    let error = (actual - reference).abs();
    assert!(error < 1e-5, "force constant {actual:e} vs {reference:e}");
    eprintln!("Gamma H2 frozen phonon vs energy differences: {error:.9e} Eh/bohr^2");
}


#[test]
fn almost_linear_rigid_body_rank_and_projector_survive_a_change_of_frame() {
    use gxtb_rs::hessian::rigid_body::rigid_body_subspace;
    use gxtb_rs::matrix::Matrix;

    // Three equal masses at z=-1,0,1 with the middle atom bent along y.
    // With the center of mass removed, I_z/I_max is b²/(3 + b²).
    let relative_cut = 11.0 * f64::EPSILON;
    let bend_at_cut = (3.0 * relative_cut / (1.0 - relative_cut)).sqrt();
    let (s, c) = 0.57_f64.sin_cos();
    let (t, d) = (-0.84_f64).sin_cos();
    let r = [[c, -s * d, s * t], [s, c * d, -c * t], [0.0, t, d]];
    let rotate = |p: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| r[i][j] * p[j]).sum())
    };
    let shift = [0.31, -0.18, 0.22];
    let projector = |vectors: &[Vec<f64>]| {
        let mut result = Matrix::zeros(9, 9);
        for vector in vectors {
            for i in 0..9 {
                for j in 0..9 {
                    result[(i, j)] += vector[i] * vector[j];
                }
            }
        }
        result
    };
    for (factor, rank) in [(0.97, 5), (1.03, 6)] {
        let points = [[0.0, 0.0, -1.0], [0.0, factor * bend_at_cut, 0.0], [0.0, 0.0, 1.0]];
        let original = Molecule::new(points.map(|p| atom(1, p)).to_vec(), 0).unwrap();
        let moved = Molecule::new(points.map(|p| {
            let q = rotate(p);
            atom(1, std::array::from_fn(|i| q[i] + shift[i]))
        }).to_vec(), 0).unwrap();
        let left = rigid_body_subspace(&original).unwrap();
        let right = rigid_body_subspace(&moved).unwrap();
        assert_eq!(left.rank, rank, "initial moments {:?}", left.principal_moments);
        assert_eq!(right.rank, rank, "rotated moments {:?}", right.principal_moments);
        let rotated: Vec<Vec<f64>> = left.vectors.iter().map(|v| {
            v.chunks_exact(3).flat_map(|x| rotate([x[0], x[1], x[2]])).collect()
        }).collect();
        let residual = projector(&rotated).sub(&projector(&right.vectors)).unwrap().max_abs();
        assert!(residual < 2.0e-8, "rank {rank}, projector residual {residual:e}");
        println!("relative bend {factor}, rigid-body rank {rank}, projector covariance {residual:.3e}");
    }
}
