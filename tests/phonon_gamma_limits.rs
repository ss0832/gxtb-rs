// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::path::Path;

use gxtb_rs::hessian::FREQUENCY_AU_TO_CM;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::band::{
    BornChargeSource, PhononBandOptions, parse_born_charge_file, phonon_band_report,
};
use gxtb_rs::phonon::dd_split::DipoleDipoleSplit;
use gxtb_rs::phonon::dynmat::ForceConstants;
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn joint_acoustic_projection_is_the_nearest_symmetric_translational_matrix() {
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::phonon::dynmat::{
        apply_acoustic_sum_rule_reported, apply_projected_acoustic_sum_rule,
    };

    const LOCAL: usize = 6;
    for cells in [1, 3] {
        let mut home = Matrix::zeros(LOCAL, LOCAL);
        for i in 0..LOCAL {
            home[(i, i)] = (i + 1) as f64;
        }
        home[(0, 4)] = 0.1;
        home[(4, 0)] = 0.1;
        let mut raw = vec![Matrix::zeros(LOCAL, LOCAL); cells];
        raw[0] = home;
        if cells == 3 {
            raw[1][(2, 5)] = 0.25;
            raw[2][(5, 2)] = -0.04;
            raw[2][(1, 4)] = 0.19;
        }
        let model = |blocks| ForceConstants {
            replication: [cells, 1, 1],
            primitive_atoms: 2,
            blocks,
            translation_invariance: None,
            symmetrization_residual: None,
            converged: true,
            warnings: vec![],
        };
        let dof = LOCAL * cells;
        let expand = |blocks: &[Matrix]| {
            let mut total = Matrix::zeros(dof, dof);
            for i in 0..dof {
                for j in 0..dof {
                    let delta = (j / LOCAL + cells - i / LOCAL) % cells;
                    total[(i, j)] = blocks[delta][(i % LOCAL, j % LOCAL)];
                }
            }
            total
        };
        let mut p = Matrix::identity(dof);
        let norm = (2 * cells) as f64;
        for axis in 0..3 {
            for i in (axis..dof).step_by(3) {
                for j in (axis..dof).step_by(3) {
                    p[(i, j)] -= 1.0 / norm;
                }
            }
        }
        let initial = expand(&raw);
        let mut symmetric = Matrix::zeros(dof, dof);
        for i in 0..dof {
            for j in 0..dof {
                symmetric[(i, j)] = 0.5 * (initial[(i, j)] + initial[(j, i)]);
            }
        }
        let exact = p.mul(&symmetric).unwrap().mul(&p).unwrap();

        let legacy = apply_acoustic_sum_rule_reported(&mut model(raw.clone()));
        assert!(legacy.residual_after > 0.04);
        let mut forces = model(raw);
        let report = apply_projected_acoustic_sum_rule(&mut forces);
        let actual = expand(&forces.blocks);
        let difference = actual.sub(&exact).unwrap().max_abs();
        assert!(difference < 5.0e-13 && report.residual_after < 5.0e-13);
        assert_eq!(actual.sub(&actual.transpose()).unwrap().max_abs(), 0.0);
        assert!((report.symmetrization_removed - if cells == 1 { 0.0 } else { 0.29 }).abs() < 1e-14);
        assert_eq!(report.residual_before, legacy.residual_before);
        let again = apply_projected_acoustic_sum_rule(&mut forces);
        let idempotence = expand(&forces.blocks).sub(&actual).unwrap().max_abs();
        assert!(idempotence < 5.0e-13 && again.residual_after < 5.0e-13);

        let removed = initial.sub(&actual).unwrap();
        let mut feasible_probe = Matrix::zeros(dof, dof);
        for i in 0..dof {
            feasible_probe[(i, i)] = [2.0, -1.0, 3.0, -2.0, 4.0, 1.0][i % LOCAL];
        }
        let feasible = p.mul(&feasible_probe).unwrap().mul(&p).unwrap();
        let orthogonality = removed.data().iter().zip(feasible.data())
            .map(|(a, b)| a * b).sum::<f64>().abs();
        assert!(orthogonality < 5.0e-13);
        for axis in 0..3 {
            let mut optical = vec![0.0; dof];
            optical[axis] = 1.0 / 2.0_f64.sqrt();
            optical[axis + 3] = -optical[axis];
            let contraction = optical.iter().zip(removed.mul_vec(&optical).unwrap())
                .map(|(a, b)| a * b).sum::<f64>();
            assert!(contraction.abs() < 5.0e-13);
        }

        // For three cells the correction, summed against a nontrivial
        // discrete Fourier character, must leave the pre-projected optical
        // and acoustic dispersion at that commensurate q unchanged.
        if cells == 3 {
            let correction = symmetric.sub(&actual).unwrap();
            for row in 0..LOCAL {
                for col in 0..LOCAL {
                    let [mut real, mut imag] = [0.0, 0.0];
                    for cell in 0..cells {
                        let phase = std::f64::consts::TAU * cell as f64 / cells as f64;
                        let change = correction[(row, LOCAL * cell + col)];
                        real += phase.cos() * change;
                        imag += phase.sin() * change;
                    }
                    assert!(real.hypot(imag) < 5.0e-13);
                }
            }
        }
        println!(
            "{cells} cells: legacy ASR {:.3e}, joint {:.3e}, P H P error {difference:.3e},              idempotence {idempotence:.3e}, orthogonality {orthogonality:.3e}",
            legacy.residual_after, report.residual_after,
        );
    }
}

#[test]
fn interpolated_acoustic_stiffness_resolves_long_wavelength_squares() {
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::phonon::dd_split::{BornCharges, split_force_constants};

    let lattice = Lattice::new([[3.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]).unwrap();
    let molecule = Molecule::from_xyz_str("1\nchain cell\nH 0 0 0\n", CoordinateUnit::Bohr)
        .unwrap().with_cell(lattice.clone());
    let s = 0.125;
    let mass = gxtb_rs::hessian::atomic_mass(1).unwrap();
    let build = |extra| {
        let mut blocks = vec![Matrix::zeros(3, 3); 3];
        blocks[0][(0, 0)] = 2.0 * s + extra;
        blocks[1][(0, 0)] = -s;
        blocks[2][(0, 0)] = -s;
        let constants = ForceConstants {
            replication: [3, 1, 1],
            primitive_atoms: 1,
            blocks,
            translation_invariance: None,
            symmetrization_residual: None,
            converged: true,
            warnings: vec![],
        };
        let dd = DipoleDipoleSplit::new(
            &lattice, vec![[0.0; 3]], BornCharges::isotropic(&[0.0]).unwrap(),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.5, 1.0e-12,
        ).unwrap();
        split_force_constants(&constants, dd).unwrap()
    };
    let forces = build(0.0);
    let mut worst_relative = 0.0_f64;
    let mut minimum_stiffness = f64::INFINITY;
    for power in [10, 20, 30] {
        let q = 2.0_f64.powi(-power);
        // Alternating sine series with all omitted terms smaller than
        // 6e-22 at the largest argument of this fixture.
        let x = std::f64::consts::PI * q;
        let x2 = x * x;
        let sin = x * (1.0 - x2 / 6.0 + x2 * x2 / 120.0);
        let exact = 4.0 * s * sin * sin / mass;
        for k in [q, -q, 1.0 + q] {
            let computed = forces.dynamical_matrix(&molecule, [k, 0.0, 0.0]).unwrap();
            let stiffness = computed.real[(0, 0)];
            let error = (stiffness / exact - 1.0).abs();
            println!("q=2^-{power}, xx={stiffness:.12e}, relative error={error:.3e}");
            minimum_stiffness = minimum_stiffness.min(stiffness);
            worst_relative = worst_relative.max(error);
            assert!(computed.real.data()[1..].iter().all(|&v| v == 0.0));
            assert!(computed.imag.max_abs() < 1.0e-14 * s / mass);
        }
    }
    assert!(minimum_stiffness > 0.0 && worst_relative < 3.0e-11);
    let zero = forces.dynamical_matrix(&molecule, [0.0; 3]).unwrap();
    assert_eq!(zero.real.max_abs(), 0.0);
    let offset = 2.0_f64.powi(-16);
    let with_residual = build(offset);
    let gamma = with_residual.dynamical_matrix(&molecule, [0.0; 3]).unwrap();
    assert!((gamma.real[(0, 0)] - offset / mass).abs() < 1.0e-15);
}

#[test]
fn skew_cell_interpolation_uses_the_shortest_pair_outside_the_neighbour_cube() {
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::phonon::dd_split::{BornCharges, split_force_constants};

    let p = [2.009, 0.098, 0.0];
    let shortest_sq = (p[0] - 2.0_f64).powi(2) + p[1] * p[1];
    assert!((shortest_sq - 0.009685).abs() < 1.0e-13);
    // For nonzero n_y the separation along y alone is at least 0.102.
    // For nonzero n_z the separation along z is at least 3.
    assert!(shortest_sq.sqrt() < 0.102);
    let mut home = Matrix::zeros(6, 6);
    home[(0, 3)] = 0.125;
    home[(3, 0)] = 0.125;
    let fc = ForceConstants {
        replication: [1, 1, 1],
        primitive_atoms: 2,
        blocks: vec![home],
        translation_invariance: None,
        symmetrization_residual: None,
        converged: true,
        warnings: vec![],
    };
    let expected_scale = 0.125 / gxtb_rs::hessian::atomic_mass(1).unwrap();
    let expected_angle = -4.0 * std::f64::consts::PI * 0.13;
    let mut worst_error = 0.0_f64;
    for (shear, q_y) in [(4.1, 0.07), (0.1, -0.45)] {
        let lattice = Lattice::new([[1.0, 0.0, 0.0], [shear, 0.2, 0.0], [0.0, 0.0, 3.0]]).unwrap();
        let molecule = Molecule::from_xyz_str("2\nsame Cartesian pair\nH 0 0 0\nH 2.009 0.098 0\n", CoordinateUnit::Bohr)
            .unwrap().with_cell(lattice.clone());
        let dd = DipoleDipoleSplit::new(
            &lattice, vec![[0.0; 3], p], BornCharges::isotropic(&[0.0; 2]).unwrap(),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.5, 1.0e-12,
        ).unwrap();
        let model = split_force_constants(&fc, dd).unwrap();
        let matrix = model.dynamical_matrix(&molecule, [0.13, q_y, 0.0]).unwrap();
        for (i, j, sign) in [(0, 3, 1.0), (3, 0, -1.0)] {
            worst_error = worst_error.max((matrix.real[(i, j)] / expected_scale - expected_angle.cos()).abs());
            worst_error = worst_error.max((matrix.imag[(i, j)] / expected_scale - sign * expected_angle.sin()).abs());
        }
    }
    assert!(worst_error < 1.0e-12);
    println!("skew cell: unique closest distance squared {shortest_sq:.9}, phase error {worst_error:.3e}");
}

#[test]
fn anisotropic_nonanalytic_limits_are_independent_of_direction_scale() {
    use gxtb_rs::phonon::dd_split::BornCharges;

    let lattice = Lattice::new([[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let z = [[1.0, 0.2, 0.0], [-0.1, 0.7, 0.3], [0.4, 0.0, 1.2]];
    let opposite = z.map(|row| row.map(|x| -x));
    let epsilon = [[3.0, 0.4, 0.2], [0.4, 5.0, -0.3], [0.2, -0.3, 4.0]];
    let model = DipoleDipoleSplit::new(
        &lattice, vec![[0.0; 3], [1.0; 3]], BornCharges::new(vec![z, opposite]).unwrap(),
        epsilon, 0.5, 1.0e-12,
    ).unwrap();
    // Independent contractions of (1, 2, -1) with the explicit matrices.
    let direction = [1.0, 2.0, -1.0];
    let u = [0.4_f64, 1.6, -0.6, -0.4, -1.6, 0.6];
    let prefactor = 4.0 * std::f64::consts::PI / (120.0 * 29.4);
    let mut worst = 0.0_f64;
    for scale in [2.0_f64.powi(-520), 1.0, 2.0_f64.powi(520), -2.0_f64.powi(520)] {
        let matrix = model.nonanalytic_gamma_matrix(direction.map(|x| x * scale)).unwrap();
        assert!(matrix.max_abs() > 0.001);
        for i in 0..6 {
            for j in 0..6 {
                worst = worst.max((matrix[(i, j)] - prefactor * u[i] * u[j]).abs());
            }
            for axis in 0..3 {
                assert!((matrix[(i, axis)] + matrix[(i, axis + 3)]).abs() < 1.0e-15);
            }
        }
    }
    assert!(worst < 1.0e-14);
    assert!(model.nonanalytic_gamma_matrix([0.0; 3]).is_err());
    println!("anisotropic nonanalytic matrix: maximum outer-product error {worst:.3e}");
}


#[test]
fn positive_soft_phonons_have_finite_thermodynamics_at_extreme_ratios() {
    use gxtb_rs::anharmonic::vpt2::HARTREE_TO_CM;
    use gxtb_rs::phonon::thermo::{ImaginaryModePolicy, ThermoOptions, phonon_thermodynamics};
    use gxtb_rs::scf::KT_PER_KELVIN;
    let temperature = 300.0;
    let kt = temperature * KT_PER_KELVIN;
    for x in [2.0_f64.powi(-55), 1.0e-8, 0.01, 600.0] {
        let options = ThermoOptions {
            temperatures: vec![0.0, temperature],
            acoustic_floor_cm: 0.0,
            imaginary: ImaginaryModePolicy::Refuse,
        };
        let frequency = x * kt * HARTREE_TO_CM;
        let result = phonon_thermodynamics(&[vec![frequency]], Some(&[1.0]), &options).unwrap();
        assert_eq!(result.modes_used, 1);
        assert_eq!(result.free_energy[0], result.zero_point_energy);
        assert_eq!(result.internal_energy[0], result.zero_point_energy);
        assert_eq!(result.entropy[0], 0.0);
        assert_eq!(result.heat_capacity[0], 0.0);
        let [free, internal, entropy, capacity] = if x < 1.0 {
            // Bernoulli expansions around the classical limit.
            let x2 = x * x;
            let log = x.ln() + x2 / 24.0 - x2 * x2 / 2880.0;
            let u = 1.0 + x2 / 12.0 - x2 * x2 / 720.0;
            [log, u, u - log, 1.0 - x2 / 12.0 + x2 * x2 / 240.0]
        } else {
            // At x=600 the leading Boltzmann tail is sufficient.
            let tail = (-x).exp();
            [0.5 * x - tail, 0.5 * x + x * tail, (1.0 + x) * tail, x * x * tail]
        };
        let errors = [
            (result.free_energy[1] / kt - free).abs(),
            (result.internal_energy[1] / kt - internal).abs(),
            (result.entropy[1] / KT_PER_KELVIN - entropy).abs(),
            (result.heat_capacity[1] / KT_PER_KELVIN - capacity).abs(),
        ];
        assert!(errors.iter().all(|&error| error < 3.0e-12), "{errors:?}");
        let free_from_identity = result.internal_energy[1] - temperature * result.entropy[1];
        assert!((result.free_energy[1] - free_from_identity).abs() < 3.0e-12 * kt);
        println!("x={x:.9e}: scaled F={free:.9e}, U={internal:.9e}, S={entropy:.9e}, Cv={capacity:.9e}, errors {errors:?}");
    }

    // The ratio can be order one while both unit-converted inputs round to zero.
    let tiny = f64::from_bits(64);
    let options = ThermoOptions {
        temperatures: vec![tiny],
        acoustic_floor_cm: 0.0,
        imaginary: ImaginaryModePolicy::Refuse,
    };
    let result = phonon_thermodynamics(&[vec![tiny]], Some(&[1.0]), &options).unwrap();
    assert!(result.free_energy[0].is_finite() && result.internal_energy[0].is_finite());
    let x = 1.0 / (KT_PER_KELVIN * HARTREE_TO_CM);
    let s = x / x.exp_m1() - (1.0 - (-x).exp()).ln();
    let c = (x / (2.0 * (0.5 * x).sinh())).powi(2);
    assert!((result.entropy[0] / KT_PER_KELVIN - s).abs() < 3.0e-12);
    assert!((result.heat_capacity[0] / KT_PER_KELVIN - c).abs() < 3.0e-12);
    println!("subnormal inputs: x={x:.9}, S/k={s:.9}, Cv/k={c:.9}");
}

#[test]
fn external_born_tensors_define_gamma_limits_even_with_a_negative_fit() {
    let molecule = Molecule::from_xyz_str("2\ncell\nH 0 0 0\nH 2 0 0\n", CoordinateUnit::Bohr)
        .unwrap()
        .with_cell(Lattice::new([[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]]).unwrap());
    let cell = molecule.cell().unwrap();
    let file = Path::new("tests/fixtures/anisotropic-born.dat");
    let (born, epsilon, _) = parse_born_charge_file(file, 2).unwrap();
    let kernel = DipoleDipoleSplit::new(
        cell,
        molecule.atoms().iter().map(|atom| atom.position).collect(),
        born,
        epsilon,
        DipoleDipoleSplit::default_damping(cell),
        1e-12,
    )
    .unwrap();
    let (gamma, _) = kernel.force_constant_matrix([0.; 3]).unwrap();
    let (boundary, _) = kernel.force_constant_matrix([0.5, 0., 0.]).unwrap();

    // The inverse two-point transform of the negative model, plus an
    // intracell spring, makes the off-site diagnostic fit exactly -1.
    let mut home = gamma.scaled(-0.5);
    home.add_scaled_assign(&boundary, -0.5).unwrap();
    let mut translated = gamma.scaled(-0.5);
    translated.add_scaled_assign(&boundary, 0.5).unwrap();
    for axis in 0..3 {
        home[(axis, axis)] += 1.;
        home[(axis + 3, axis + 3)] += 1.;
        home[(axis, axis + 3)] -= 1.;
        home[(axis + 3, axis)] -= 1.;
    }
    let mass = 1.008;
    let frequency_scale = FREQUENCY_AU_TO_CM.powi(2);
    let transverse_trace = (0..6)
        .map(|i| home[(i, i)] + translated[(i, i)])
        .sum::<f64>()
        * frequency_scale
        / mass;
    let constants = ForceConstants {
        replication: [2, 1, 1],
        primitive_atoms: 2,
        blocks: vec![home, translated],
        translation_invariance: None,
        symmetrization_residual: None,
        converged: true,
        warnings: vec![],
    };
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let options = PhononBandOptions {
        path: vec![[0.25, 0., 0.], [0.; 3], [0., 0.25, 0.]],
        points_per_segment: 1,
        source: BornChargeSource::Replace(file.into()),
        epsilon: None,
    };
    let report = phonon_band_report(
        &calculator,
        &molecule,
        &GeneratedScfOptions::default(),
        &constants,
        &options,
    )
    .unwrap();
    assert!((report.diagnostics.fitted_amplitude + 1.).abs() < 1e-11);
    assert!(report.diagnostics.nonanalytic_added);
    assert_eq!(report.path_breaks, [2]);
    assert_eq!(report.gamma_points, [false, true, true, false]);
    assert_eq!(report.q_points[1..3], [[0.; 3]; 2]);
    assert_eq!(report.distances[1], report.distances[2]);
    assert_eq!(report.table.matches("\n\n").count(), 1);
    assert!(
        report
            .warnings
            .iter()
            .all(|line| !line.contains("WITHHELD"))
    );

    // The independent rank-one trace is 4 pi / V times
    // sum_k |Z_k^T qhat|^2 / M_k for epsilon = I. The given Born
    // tensors are +/- diag(2, 1, 1), so the two sums are 8/M and 2/M.
    let factor = 4. * std::f64::consts::PI / (1000. * mass) * frequency_scale;
    for (index, multiplicity) in [(1, 8.), (2, 2.)] {
        let observed = report.frequencies_cm[index]
            .iter()
            .map(|frequency| frequency * frequency.abs())
            .sum::<f64>()
            - transverse_trace;
        let expected = factor * multiplicity;
        assert!((observed / expected - 1.).abs() < 2e-10);
        println!("Gamma row {index}: trace shift {observed:.9}, expected {expected:.9} cm^-2");
    }
}


#[test]
fn moving_a_basis_atom_changes_only_the_phonon_bloch_gauge() {
    use faer::c64;
    use gxtb_rs::hessian::atomic_mass;
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::phonon::dynmat::{PhononMode, dynamical_matrix, modes};

    let cell = Lattice::new([[3.0,0.0,0.0],[0.0,8.0,0.0],[0.0,0.0,8.0]]).unwrap();
    let molecule = |fluorine| Molecule::from_xyz_str(
        &format!("2\nDiatomic spring chain\nH 0 0 0\nF {fluorine} 0 0\n"),
        CoordinateUnit::Bohr,
    ).unwrap().with_cell(cell.clone());
    let reference = molecule(1.5);
    let moved = molecule(4.5);
    let assemble = |blocks| ForceConstants {
        replication: [3,1,1], primitive_atoms: 2, blocks, converged: true,
        warnings: vec![], translation_invariance: None, symmetrization_residual: None,
    };
    let mut blocks = vec![Matrix::zeros(6,6); 3];
    blocks[0][(0,0)] = 0.3;
    blocks[0][(3,3)] = 0.3;
    blocks[0][(0,3)] = -0.2;
    blocks[0][(3,0)] = -0.2;
    blocks[1][(3,0)] = -0.1;
    blocks[2][(0,3)] = -0.1;
    let mut reindexed = vec![Matrix::zeros(6,6);3];
    for (r, block) in reindexed.iter_mut().enumerate() {
        for a in 0..6 {
            for b in 0..6 {
                let departure = (r + 3 + b/3 - a/3)%3;
                block[(a,b)] = blocks[departure][(a,b)];
            }
        }
    }
    let original = assemble(blocks);
    let shifted = assemble(reindexed);
    let [mh,mf] = [atomic_mass(1).unwrap(),atomic_mass(9).unwrap()];
    let mut matrix_error = 0.0_f64;
    let mut frequency_error = 0.0_f64;
    let mut projector_error = 0.0_f64;
    let mut acoustic_error = 0.0_f64;
    let square = |mode: &PhononMode| {
        let scaled = mode.frequency_cm/FREQUENCY_AU_TO_CM;
        scaled * scaled.abs()
    };
    let projector = |basis: &[PhononMode], i: usize, j: usize| {
        basis.iter().map(|mode| {
            let [ai,bi] = mode.eigenvector[i];
            let [aj,bj] = mode.eigenvector[j];
            c64::new(ai,bi) * c64::new(aj,bj).conj()
        }).sum::<c64>()
    };
    for (i, q) in [0.0,1.0/3.0,2.0/3.0].into_iter().enumerate() {
        let d = dynamical_matrix(&original, &reference, [q,0.0,0.0]).unwrap();
        let moved_d = dynamical_matrix(&shifted, &moved, [q,0.0,0.0]).unwrap();
        let phase = std::f64::consts::TAU*q;
        let gauge = c64::new(phase.cos(),phase.sin());
        let u = |row| if row < 3 { c64::new(1.0,0.0) } else { gauge };
        let value = |r,c| c64::new(d.real[(r,c)],d.imag[(r,c)]);
        let moved_value = |r,c| c64::new(moved_d.real[(r,c)],moved_d.imag[(r,c)]);
        let off_diagonal = (-0.2 - 0.1*gauge.conj()) / (mh*mf).sqrt();
        for r in 0..6 {
            for c in 0..6 {
                let exact = match (r,c) {
                    (0,0) => c64::new(0.3/mh,0.0), (3,3) => c64::new(0.3/mf,0.0),
                    (0,3) => off_diagonal, (3,0) => off_diagonal.conj(), _ => c64::new(0.0,0.0),
                };
                matrix_error = matrix_error.max((value(r,c)-exact).norm());
                matrix_error = matrix_error.max((moved_value(r,c)-u(r)*exact*u(c).conj()).norm());
                assert!((moved_value(r,c)-moved_value(c,r).conj()).norm() < 2.0e-12);
            }
        }
        let v0 = modes(&d).unwrap();
        let v1 = modes(&moved_d).unwrap();
        let zero_count = if i == 0 {5} else {4};
        assert!(v0[..zero_count].iter().chain(&v1[..zero_count]).all(|mode| square(mode).abs() < 2.0e-12));
        assert!(v0[zero_count..].iter().chain(&v1[zero_count..]).all(|mode| square(mode) > 1.0e-3));
        for (a,b) in v0.iter().zip(&v1) {
            frequency_error = frequency_error.max((square(a)-square(b)).abs());
        }
        let groups = std::iter::once(0..zero_count).chain((zero_count..6).map(|n| n..n+1));
        for group in groups {
            for r in 0..6 {
                for c in 0..6 {
                    let exact = u(r)*projector(&v0[group.clone()],r,c)*u(c).conj();
                    projector_error = projector_error.max((projector(&v1[group.clone()],r,c)-exact).norm());
                }
            }
        }
        if i == 0 {
            let (sh,sf) = ((mh/(mh+mf)).sqrt(),(mf/(mh+mf)).sqrt());
            for axis in 0..3 {
                for r in 0..6 {
                    let translation = if r==axis {sh} else if r==axis+3 {sf} else {0.0};
                    let projected = sh*projector(&v1[..zero_count],r,axis)
                        + sf*projector(&v1[..zero_count],r,axis+3);
                    acoustic_error = acoustic_error.max((projected-translation).norm());
                }
            }
        }
    }
    assert!(matrix_error < 2.0e-12 && frequency_error < 5.0e-11);
    assert!(projector_error < 2.0e-12 && acoustic_error < 2.0e-12);
    println!("phonon cell gauge matrix {matrix_error:.3e}, eigenvalues {frequency_error:.3e}, projectors {projector_error:.3e}, translations {acoustic_error:.3e}");
}
