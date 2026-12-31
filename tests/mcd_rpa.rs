// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Complete restricted RPA and TDA Faraday bands checked against complex
//! finite-field SCF and the corresponding finite-field excitation matrices.

use faer::{Mat, c64};
use gxtb_rs::magnetic::faraday_terms_from_state;
use gxtb_rs::magnetic::field::{
    LondonPhase, MagneticFieldOptions, magnetic_energy_and_fock, magnetic_field_scf,
};
use gxtb_rs::magnetic::scf_complex::ComplexMatrix;
use gxtb_rs::molecule::CoordinateUnit;
use gxtb_rs::periodic::complex::generalized_hermitian_eigen;
use gxtb_rs::response::dipole::ao_dipole_matrices;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, ParameterStore,
    TdMethod, TdOptions,
};

fn from_faer(input: &Mat<c64>) -> ComplexMatrix {
    let n = input.nrows();
    let mut output = ComplexMatrix::zeros(n, n);
    for col in 0..n {
        for row in 0..n {
            output.re[(row, col)] = input[(row, col)].re;
            output.im[(row, col)] = input[(row, col)].im;
        }
    }
    output
}

fn finite_lines(
    state: &GeneratedScfState,
    axis: usize,
    field: f64,
    method: TdMethod,
) -> (Vec<f64>, Vec<f64>) {
    let mut b = [0.0; 3];
    b[axis] = field;
    let mut config = MagneticFieldOptions::default();
    config.include_zero_field_reference = false;
    config.scf.energy_tolerance = 1e-14;
    config.scf.residual_tolerance = 1e-12;
    let scf = magnetic_field_scf(state, &state.scc_options, b, &config).unwrap();
    assert!(scf.converged, "finite-field SCF residual {}", scf.residual);
    let potential = &state.scc_potential;
    let london = LondonPhase::new(potential, b, config.phase_model).unwrap();
    let metric = london
        .apply(state.electronic_state.overlap.as_ref().unwrap())
        .to_faer();
    let mos = generalized_hermitian_eigen(&scf.fock.to_faer(), &metric).unwrap();
    let nao = metric.nrows();
    let occupied = state.electronic_state.electron_count.unwrap() / 2;
    let pairs: Vec<_> = (0..occupied)
        .flat_map(|i| (occupied..nao).map(move |a| (a, i)))
        .collect();
    let n = pairs.len();
    let imaginary_unit = c64::new(0.0, 1.0);
    let mut hessian = Mat::zeros(2 * n, 2 * n);
    let derivative = |direction: &Mat<c64>| {
        let direction = from_faer(direction);
        let difference = |h: f64| {
            let at = |step| {
                let mut density = scf.density.clone();
                density.add_assign(&direction.scaled(step)).unwrap();
                magnetic_energy_and_fock(state, &state.scc_options, b, &config, &density)
                    .unwrap()
                    .1
            };
            let mut plus = at(h);
            plus.add_assign(&at(-h).scaled(-1.0)).unwrap();
            plus.scaled(0.5 / h)
        };
        let mut image = difference(1e-4).scaled(4.0 / 3.0);
        image
            .add_assign(&difference(2e-4).scaled(-1.0 / 3.0))
            .unwrap();
        mos.vectors.adjoint() * image.to_faer() * &mos.vectors
    };
    for (q, &(a, i)) in pairs.iter().enumerate() {
        let position = Mat::from_fn(nao, nao, |row, col| {
            let ai = mos.vectors[(row, a)] * mos.vectors[(col, i)].conj();
            let ia = mos.vectors[(row, i)] * mos.vectors[(col, a)].conj();
            ai + ia
        });
        let momentum = Mat::from_fn(nao, nao, |row, col| {
            let ai = mos.vectors[(row, a)] * mos.vectors[(col, i)].conj();
            let ia = mos.vectors[(row, i)] * mos.vectors[(col, a)].conj();
            imaginary_unit * (ai - ia)
        });
        let dp = derivative(&position);
        let dm = derivative(&momentum);
        for (p, &(orbital, occ)) in pairs.iter().enumerate() {
            // The two Hermitian probes reconstruct the gradient on a
            // forward and backward transition. The factor of two for
            // restricted spin makes it cancel the half in that conversion.
            let gap = if p == q {
                mos.values[a] - mos.values[i]
            } else {
                0.0
            };
            let a = c64::new(gap, 0.0) + dp[(orbital, occ)] - imaginary_unit * dm[(orbital, occ)];
            let b = dp[(orbital, occ)] + imaginary_unit * dm[(orbital, occ)];
            hessian[(p, q)] = a;
            hessian[(p, n + q)] = b;
            hessian[(n + p, q)] = b.conj();
            hessian[(n + p, n + q)] = a.conj();
        }
    }
    let hermiticity = (0..2 * n)
        .flat_map(|r| (0..r).map(move |c| (r, c)))
        .map(|(r, c)| (hessian[(r, c)] - hessian[(c, r)].conj()).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        hermiticity < 1e-7,
        "finite-B RPA Hessian defect {hermiticity:.6e}"
    );
    let dipoles = ao_dipole_matrices(potential)
        .unwrap()
        .map(|ao| mos.vectors.adjoint() * london.apply(&ao).to_faer() * &mos.vectors);
    let circular = |moments: &dyn Fn(usize, usize) -> c64| -> Vec<f64> {
        (0..n)
            .map(|root| {
                let x = moments((axis + 1) % 3, root);
                let iy = imaginary_unit * moments((axis + 2) % 3, root);
                ((x + iy).norm_sqr() - (x - iy).norm_sqr()) * 0.5
            })
            .collect()
    };
    if method == TdMethod::Tda {
        // The resonant block alone.
        let block = Mat::from_fn(n, n, |row, col| hessian[(row, col)]);
        let roots = generalized_hermitian_eigen(&block, &Mat::identity(n, n)).unwrap();
        let strengths = circular(&|polarization, root| {
            pairs
                .iter()
                .enumerate()
                .map(|(p, &(a, i))| {
                    dipoles[polarization][(i, a)]
                        * roots.vectors[(p, root)]
                        * std::f64::consts::SQRT_2
                })
                .sum::<c64>()
        });
        return (roots.values, strengths);
    }
    let identity = Mat::<c64>::identity(2 * n, 2 * n);
    let stable = generalized_hermitian_eigen(&hessian, &identity).unwrap();
    assert!(stable.values[0] > 0.0, "finite-B RPA stability");
    let root_columns = Mat::from_fn(2 * n, 2 * n, |row, col| {
        stable.vectors[(row, col)] * c64::new(stable.values[col].sqrt(), 0.0)
    });
    let square_root = &root_columns * stable.vectors.adjoint();
    let sign = |i| {
        if i < n {
            c64::new(1.0, 0.0)
        } else {
            c64::new(-1.0, 0.0)
        }
    };
    let j_root = Mat::from_fn(2 * n, 2 * n, |row, col| sign(row) * square_root[(row, col)]);
    let transformed = &square_root * &j_root;
    let result = generalized_hermitian_eigen(&transformed, &identity).unwrap();
    let response = j_root * &result.vectors;
    let energy = result.values[n..].to_vec();
    assert!(energy[0] > 0.0 && result.values[n - 1] < 0.0);
    let moments = |polarization: usize, root: usize| {
        let operator = &dipoles[polarization];
        let q = n + root;
        let scale = c64::new((2.0 / energy[root]).sqrt(), 0.0);
        pairs
            .iter()
            .enumerate()
            .map(|(p, &(a, i))| {
                scale
                    * (operator[(i, a)] * response[(p, q)]
                        + operator[(a, i)] * response[(n + p, q)])
            })
            .sum::<c64>()
    };
    let strengths = circular(&moments);
    (energy, strengths)
}

fn centred(molecule: Molecule) -> Molecule {
    let centroid: [f64; 3] = std::array::from_fn(|axis| {
        molecule
            .atoms()
            .iter()
            .map(|atom| atom.position[axis])
            .sum::<f64>()
            / molecule.len() as f64
    });
    let mut atoms = molecule.atoms().to_vec();
    for atom in &mut atoms {
        for (coord, shift) in atom.position.iter_mut().zip(centroid) {
            *coord -= shift;
        }
    }
    Molecule::new(atoms, 0).unwrap()
}

fn assert_spectrum(molecule: Molecule, label: &str, method: TdMethod) {
    let molecule = centred(molecule);
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1e-14;
    options.scf.density_tolerance = 1e-12;
    options.scf.residual_tolerance = 1e-12;
    let mut state = calculator
        .generate_scf_state(&molecule, options.clone())
        .unwrap();
    let td = TdOptions {
        n_states: 5,
        method,
        include_antisym_exchange: method == TdMethod::Tda,
        tolerance: 1e-11,
        ..Default::default()
    };
    let analytic = faraday_terms_from_state(&mut state, &td).unwrap();
    assert!(analytic.converged, "{:?}", analytic.warnings);
    let mut moved = molecule.atoms().to_vec();
    for atom in &mut moved {
        for (position, shift) in atom.position.iter_mut().zip([0.37, -1.21, 0.83]) {
            *position += shift;
        }
    }
    let moved = Molecule::new(moved, 0).unwrap();
    let mut moved = calculator.generate_scf_state(&moved, options).unwrap();
    let moved = faraday_terms_from_state(&mut moved, &td).unwrap();
    assert!(moved.converged);
    assert_eq!(moved.states.len(), analytic.states.len());
    for (original, translated) in analytic.states.iter().zip(&moved.states) {
        assert_eq!(original.degeneracy, translated.degeneracy);
        assert!((original.omega - translated.omega).abs() < 1e-9);
        assert!(
            (original.faraday_a.unwrap_or_default() - translated.faraday_a.unwrap_or_default())
                .abs()
                < 1e-9
        );
        assert!((original.faraday_b - translated.faraday_b).abs() < 1e-9);
    }
    let (base, _) = finite_lines(&state, 0, 0.0, method);
    let mut start = 0;
    let bands: Vec<_> = analytic
        .states
        .iter()
        .map(|band| {
            assert_eq!(band.faraday_c, 0.0);
            let stop = start + band.degeneracy;
            assert!(
                base[start..stop]
                    .iter()
                    .all(|e| (e - band.omega).abs() < 1e-8)
            );
            let group = start..stop;
            start = stop;
            group
        })
        .collect();
    let expected: Vec<_> = analytic
        .states
        .iter()
        .flat_map(|band| [band.faraday_a.unwrap_or_default(), band.faraday_b])
        .collect();
    let steps = [0.24, 0.12, 0.06, 0.03];
    let estimates = steps.map(|h| {
        let mut values = vec![0.0; expected.len()];
        for axis in 0..3 {
            let (up, up_strength) = finite_lines(&state, axis, h, method);
            let (down, down_strength) = finite_lines(&state, axis, -h, method);
            for (line, band) in bands.iter().enumerate() {
                let omega = analytic.states[line].omega;
                for root in band.clone() {
                    values[2 * line] += (up_strength[root] * (up[root] - omega)
                        - down_strength[root] * (down[root] - omega))
                        / (6.0 * h);
                    values[2 * line + 1] += (up_strength[root] - down_strength[root]) / (6.0 * h);
                }
            }
        }
        values
    });
    for (term, coefficient) in ["A", "B"].into_iter().enumerate() {
        let indices = (term..expected.len()).step_by(2);
        let scale = indices
            .clone()
            .map(|i| expected[i].abs())
            .fold(0.0_f64, f64::max);
        let raw = estimates.each_ref().map(|estimate| {
            indices
                .clone()
                .map(|i| (expected[i] - estimate[i]).abs())
                .fold(0.0_f64, f64::max)
        });
        let error = indices
            .map(|i| (expected[i] - (4.0 * estimates[3][i] - estimates[2][i]) / 3.0).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "{label} {method:?} {coefficient} scale {scale:.9e}, raw errors {raw:?}, Richardson {error:.9e}"
        );
        if (label, coefficient) == ("CO", "A") || (label, coefficient) == ("H2O", "B") {
            assert!(scale > 1e-5);
            assert!((3.5..=4.5).contains(&(raw[0] / raw[1])));
        }
        assert!(error < (1e-5 * scale).max(1e-9));
    }
}

fn carbon_monoxide() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, -1.066],
            },
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 1.066],
            },
        ],
        0,
    )
    .unwrap()
}

fn water() -> Molecule {
    Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap()
}

#[test]
fn carbon_monoxide_rpa_has_a_faraday_a_term() {
    assert_spectrum(carbon_monoxide(), "CO", TdMethod::Rpa);
}

#[test]
fn water_rpa_has_a_faraday_b_term() {
    assert_spectrum(water(), "H2O", TdMethod::Rpa);
}

#[test]
fn carbon_monoxide_tda_with_antisymmetric_exchange() {
    assert_spectrum(carbon_monoxide(), "CO", TdMethod::Tda);
}

#[test]
fn water_tda_with_antisymmetric_exchange() {
    assert_spectrum(water(), "H2O", TdMethod::Tda);
}
