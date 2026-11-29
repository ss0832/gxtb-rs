// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spin-resolved nuclear vertices from independently converged periodic Focks.

use faer::{Mat, c64};
use gxtb_rs::dfpt::dynmat_q::DynmatQInputs;
use gxtb_rs::dfpt::elph::{
    ElectronPhononOptions, cartesian_collinear_vertices_from_state, electron_phonon_report,
};
use gxtb_rs::dfpt::ground_state::{BlochGroundState, ReferenceChannel};
use gxtb_rs::error::Result;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::dot;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const REPLICATION: [usize; 3] = [3, 1, 1];
const PLUS_Q: [f64; 3] = [1.0 / 3.0, 0.0, 0.0];
const MINUS_Q: [f64; 3] = [-1.0 / 3.0, 0.0, 0.0];

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}

fn exchange_chain(numbers: &[u8], positions: &[[f64; 3]], multiplicity: u8) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        numbers
            .iter()
            .zip(positions)
            .map(|(&atomic_number, &position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
        0,
        multiplicity,
    )
    .unwrap()
    .with_cell(Lattice::new([[7.2, 0.0, 0.0], [0.52, 15.5, 0.0], [-0.36, 0.81, 17.2]]).unwrap())
}

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions {
        include_d4: false,
        ..Default::default()
    };
    options.scf.electronic_kt = Some(0.035);
    options.scf.energy_tolerance = 2e-13;
    options.scf.density_tolerance = 2e-11;
    options.scf.residual_tolerance = 2e-11;
    options
}

#[test]
fn degenerate_fractional_bands_respond_as_a_full_density_matrix() -> gxtb_rs::Result<()> {
    use gxtb_rs::hessian::metallic::MolecularSmearedState;

    let kt = 0.12;
    let overlap = Matrix::identity(2);
    let fock = overlap.scaled(-0.27);
    let fock_derivative = Matrix::from_vec(2, 2, vec![0.051, 0.079, 0.079, -0.032])?;
    let overlap_derivative = Matrix::from_vec(2, 2, vec![0.022, 0.031, 0.031, -0.017])?;
    let state = MolecularSmearedState::from_converged_spin(&fock, &overlap, 1, kt)?;
    let result = state.solve(
        &fock_derivative,
        &overlap_derivative,
        &mut |_| Ok(Matrix::zeros(2, 2)),
        "degenerate thermal pair",
        &ResponseSolverConfig {
            tolerance: 1e-12,
            ..Default::default()
        },
    )?;
    assert!(result.converged && result.density[(0, 1)].abs() > 0.1);
    let exact_fill = |step: f64| -> gxtb_rs::Result<(Matrix, Matrix)> {
        let mut s = overlap.clone();
        s.add_scaled_assign(&overlap_derivative, step)?;
        let mut f = fock.clone();
        f.add_scaled_assign(&fock_derivative, step)?;
        let eigen = gxtb_rs::scf::generalized_symmetric_eigen(&f, &s)?;
        let occupation = gxtb_rs::scf::fermi_occupations_with_level(&eigen.values, 1.0, kt).0;
        let mut density = Matrix::zeros(2, 2);
        let mut energy_weighted = Matrix::zeros(2, 2);
        for row in 0..2 {
            for col in 0..2 {
                for (orbital, &weight) in occupation.iter().enumerate() {
                    let projection =
                        eigen.vectors[(row, orbital)] * eigen.vectors[(col, orbital)] * weight;
                    density[(row, col)] += projection;
                    energy_weighted[(row, col)] += eigen.values[orbital] * projection;
                }
            }
        }
        Ok((density, energy_weighted))
    };
    let mut errors = [0.0_f64; 4];
    let mut previous = [Matrix::zeros(2, 2), Matrix::zeros(2, 2)];
    for (step, h) in [0.016, 0.008, 0.004, 0.002].into_iter().enumerate() {
        let (p_plus, w_plus) = exact_fill(h)?;
        let (p_minus, w_minus) = exact_fill(-h)?;
        let derivative = [
            p_plus.sub(&p_minus)?.scaled(0.5 / h),
            w_plus.sub(&w_minus)?.scaled(0.5 / h),
        ];
        for (index, analytic) in [&result.density, &result.energy_weighted]
            .into_iter()
            .enumerate()
        {
            errors[step] = errors[step].max(analytic.sub(&derivative[index])?.max_abs());
            if step == 3 {
                let refined = derivative[index]
                    .scaled(4.0)
                    .sub(&previous[index])?
                    .scaled(1.0 / 3.0);
                assert!(analytic.sub(&refined)?.max_abs() < 1.0e-10);
            }
        }
        previous = derivative;
    }
    eprintln!("finite-temperature degenerate pair: 4 central errors {errors:?}");
    assert!((3.8..4.2).contains(&(errors[0] / errors[1])));
    Ok(())
}

fn converged_focks(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    coordinate: usize,
    displacements: &[f64],
    options: &GeneratedScfOptions,
) -> [Matrix; 3] {
    let mut atoms = molecule.atoms().to_vec();
    let nat = molecule.len() / displacements.len();
    for (cell, displacement) in displacements.iter().enumerate() {
        atoms[cell * nat + coordinate / 3].position[coordinate % 3] += displacement;
    }
    let displaced = Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .unwrap()
    .with_cell(molecule.cell().unwrap().clone());
    let generated = calculator
        .generate_scf_state(&displaced, options.clone())
        .unwrap();
    let spin = generated.unrestricted_scf.unwrap();
    assert!(generated.scc_converged && spin.converged);
    [spin.alpha_fock, spin.beta_fock, generated.overlap]
}

// AO phase projection over every supercell element, rather than the
// production route's modulated home rows plus a one-dimensional fold.
fn differentiate_bloch(
    real: &Matrix,
    imaginary: &Matrix,
    translations: &[[f64; 3]],
    left_k: [f64; 3],
    right_k: [f64; 3],
    nao: usize,
) -> Mat<c64> {
    Mat::from_fn(nao, nao, |i, j| {
        let mut element = c64::new(0.0, 0.0);
        for (left, &t) in translations.iter().enumerate() {
            for (right, &u) in translations.iter().enumerate() {
                let phase = dot(right_k, u) - dot(left_k, t);
                let row = left * nao + i;
                let col = right * nao + j;
                element += c64::new(phase.cos(), phase.sin())
                    * c64::new(real[(row, col)], imaginary[(row, col)]);
            }
        }
        element / translations.len() as f64
    })
}

#[test]
fn thermal_collinear_vertices_match_four_reconverged_wavevector_intervals() {
    let primitive = exchange_chain(
        &[1, 1, 1],
        &[[0.0, 0.0, 0.0], [1.6, 0.17, 0.32], [0.31, 2.14, -0.26]],
        2,
    );
    let calculator = calculator();
    let supercell = build_supercell(&primitive, REPLICATION).unwrap();
    let mut options = scf_options();
    options.include_derivative_buffers = true;
    let mut state = calculator
        .generate_scf_state(&supercell.molecule, options.clone())
        .unwrap();
    let config = ResponseSolverConfig {
        tolerance: 1e-12,
        ..Default::default()
    };
    let plus_q = cartesian_collinear_vertices_from_state(
        &calculator,
        &supercell.molecule,
        &mut state,
        REPLICATION,
        PLUS_Q,
        &config,
    )
    .unwrap();
    let minus_q = cartesian_collinear_vertices_from_state(
        &calculator,
        &supercell.molecule,
        &mut state,
        REPLICATION,
        MINUS_Q,
        &config,
    )
    .unwrap();
    let alpha = BlochGroundState::from_supercell_state_for_spin(
        &state,
        &supercell.molecule,
        REPLICATION,
        ReferenceChannel::Alpha,
    )
    .unwrap();
    let beta = BlochGroundState::from_supercell_state_for_spin(
        &state,
        &supercell.molecule,
        REPLICATION,
        ReferenceChannel::Beta,
    )
    .unwrap();
    let q_cart = alpha.cartesian_q(PLUS_Q);
    let translations = &supercell.translations;
    let displacements: [Vec<_>; 2] = [
        translations.iter().map(|&t| dot(q_cart, t).cos()).collect(),
        translations.iter().map(|&t| dot(q_cart, t).sin()).collect(),
    ];
    options.include_derivative_buffers = false;
    let spin = state.unrestricted_scf.as_ref().unwrap();
    options.initial_spin_density = Some((spin.alpha_density.clone(), spin.beta_density.clone()));
    let mut worst = [0.0_f64; 4];
    let mut richardson = 0.0_f64;
    let mut adjoint_defect = 0.0_f64;
    let mut imaginary_max = 0.0_f64;
    let mut spin_difference = 0.0_f64;
    assert!(
        plus_q
            .iter()
            .all(|s| s.data.converged && s.data.residual <= 1e-12)
    );
    assert!(minus_q.iter().all(|s| s.data.converged));
    assert_eq!(plus_q[0].channel, ReferenceChannel::Alpha);
    assert_eq!(plus_q[1].channel, ReferenceChannel::Beta);
    for coordinate in 0..3 * primitive.len() {
        let estimates = [0.008, 0.004, 0.002, 0.001].map(|step| {
            displacements.each_ref().map(|wave| {
                let plus: Vec<_> = wave.iter().map(|value| step * value).collect();
                let minus: Vec<_> = plus.iter().map(|value| -value).collect();
                let a = converged_focks(
                    &calculator,
                    &supercell.molecule,
                    coordinate,
                    &plus,
                    &options,
                );
                let b = converged_focks(
                    &calculator,
                    &supercell.molecule,
                    coordinate,
                    &minus,
                    &options,
                );
                std::array::from_fn::<_, 3, _>(|i| a[i].sub(&b[i]).unwrap().scaled(0.5 / step))
            })
        });
        for (channel, ground) in [&alpha, &beta].into_iter().enumerate() {
            let nao = ground.nao_primitive;
            for (k, &fractional) in ground.kpoints().iter().enumerate() {
                let kq = ground.k_plus_q_index(k, PLUS_Q).unwrap();
                let left = ground.eigen_at(kq).unwrap();
                let right = ground.eigen_at(k).unwrap();
                let left_k = ground.cartesian_q(ground.kpoints()[kq]);
                let right_k = ground.cartesian_q(fractional);
                let blocks = estimates.each_ref().map(|[real, imaginary]| {
                    let fock = differentiate_bloch(
                        &real[channel],
                        &imaginary[channel],
                        translations,
                        left_k,
                        right_k,
                        nao,
                    );
                    let overlap = differentiate_bloch(
                        &real[2],
                        &imaginary[2],
                        translations,
                        left_k,
                        right_k,
                        nao,
                    );
                    Mat::from_fn(nao, nao, |m, n| {
                        let mut value = c64::new(0.0, 0.0);
                        for i in 0..nao {
                            for j in 0..nao {
                                value += left.vectors[(i, m)].conj()
                                    * (fock[(i, j)]
                                        - (0.5 * (left.values[m] + right.values[n]))
                                            * overlap[(i, j)])
                                    * right.vectors[(j, n)];
                            }
                        }
                        value
                    })
                });
                let analytic = &plus_q[channel].data.vertex[coordinate][k];
                let adjoint = &minus_q[channel].data.vertex[coordinate][kq];
                let other = &plus_q[1 - channel].data.vertex[coordinate][k];
                for m in 0..nao {
                    for n in 0..nao {
                        let value = analytic[(m, n)];
                        adjoint_defect =
                            adjoint_defect.max((value - adjoint[(n, m)].conj()).norm());
                        imaginary_max = imaginary_max.max(value.im.abs());
                        spin_difference =
                            spin_difference.max((value.norm() - other[(m, n)].norm()).abs());
                        for (error, step) in worst.iter_mut().zip(&blocks) {
                            *error = error.max((value - step[(m, n)]).norm());
                        }
                        let estimate = (4.0 * blocks[3][(m, n)] - blocks[2][(m, n)]) / 3.0;
                        richardson = richardson.max((value - estimate).norm());
                    }
                }
            }
        }
        eprintln!(
            "H3 finite-q electron-phonon coordinate {coordinate}: cumulative Richardson error {richardson:.6e} Hartree/bohr"
        );
    }
    println!(
        "spin vertex errors {worst:?}, Richardson {richardson:.9e} Eh/bohr, q reciprocity {adjoint_defect:.9e}, largest Im {imaginary_max:.9e}, spin contrast {spin_difference:.9e}"
    );
    assert!(imaginary_max > 1e-4 && spin_difference > 1e-4);
    assert!(adjoint_defect < 1e-8);
    assert!((3.6..4.4).contains(&(worst[0] / worst[1])));
    assert!(richardson < 5e-7);
}

#[test]
fn spin_degenerate_limit_has_the_restricted_eliashberg_normalization() -> Result<()> {
    let primitive = exchange_chain(&[3, 3], &[[0.0; 3], [2.6, 0.22, 0.08]], 1);
    let calculator = calculator();
    let settings = ElectronPhononOptions {
        replication: [1; 3],
        q_mesh: [1; 3],
        fermi_smearing: 0.04,
        phonon_smearing: 2e-4,
        smearing_ladder: vec![0.03, 0.05],
        mu_star: 0.12,
        frequency_points: 129,
        acoustic_cutoff_cm: 10.0,
        solver: ResponseSolverConfig::default(),
    };
    let restricted_options = scf_options();
    let mut restricted =
        DynmatQInputs::build(&calculator, &primitive, [1; 3], &restricted_options)?;
    let unrestricted_options =
        GeneratedScfOptions {
            force_unrestricted: true,
            initial_spin_density: restricted.state.electronic_state.density.as_ref().map(
                |density| {
                    let half = density.scaled(0.5);
                    (half.clone(), half)
                },
            ),
            ..restricted_options
        };
    let mut collinear =
        DynmatQInputs::build(&calculator, &primitive, [1; 3], &unrestricted_options)?;
    let restricted = electron_phonon_report(&mut restricted, &primitive, &settings)?;
    let collinear = electron_phonon_report(&mut collinear, &primitive, &settings)?;
    assert!(
        restricted.converged && collinear.converged,
        "{:?} {:?}",
        restricted.blocked,
        collinear.blocked
    );
    let one = restricted.spectrum.as_ref().expect("restricted spectrum");
    let two = collinear
        .spectrum
        .as_ref()
        .expect("spin-degenerate spectrum");
    assert!(one.lambda > 1e-7);
    assert!(collinear.tc.is_none());
    assert_eq!(collinear.channels.len(), 2);
    assert!((two.fermi_dos - 2.0 * one.fermi_dos).abs() < 1e-7);
    assert!((two.lambda - one.lambda).abs() < 1e-7 * one.lambda);
    for (point, value) in one.alpha2f.iter().zip(&two.alpha2f) {
        assert!((point - value).abs() < 1e-7 * point.abs().max(1.0));
    }
    for channel in collinear.channels {
        assert!((channel.fermi_dos - one.fermi_dos).abs() < 1e-7);
        assert!((channel.spectrum.unwrap().lambda - one.lambda).abs() < 1e-7 * one.lambda);
    }
    println!(
        "restricted lambda {:.9e}, unrestricted lambda {:.9e}, DOS {:.9e} versus {:.9e} Eh^-1",
        one.lambda, two.lambda, one.fermi_dos, two.fermi_dos
    );
    Ok(())
}
