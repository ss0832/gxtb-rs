// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent complex finite-field tests of the two collinear TD kernels.

use crate::magnetic::faraday_terms_from_state;
use crate::magnetic::field::imaginary_fd_reference::unrestricted_fock_evaluator;
use crate::magnetic::field::{LondonPhase, MagneticFieldOptions, magnetic_field_scf};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::response::dipole::ao_dipole_matrices;
use crate::{
    Atom, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Molecule, ParameterStore,
    TdMethod, TdOptions,
};
use faer::{Mat, c64};

type PoleList = (Vec<f64>, Vec<f64>);

fn finite_lines(state: &GeneratedScfState, axis: usize, field: f64) -> [PoleList; 2] {
    let mut b = [0.0; 3];
    b[axis] = field;
    let mut config = MagneticFieldOptions::default();
    config.include_zero_field_reference = false;
    config.include_spin_zeeman = false;
    config.scf.energy_tolerance = 1e-14;
    config.scf.residual_tolerance = 1e-12;
    let scf = magnetic_field_scf(state, &state.scc_options, b, &config).unwrap();
    assert!(
        scf.converged,
        "finite-B spin SCF residual {:.6e}",
        scf.residual
    );
    let spin = scf.spin.unwrap();
    let occupations = [spin.alpha_electrons, spin.beta_electrons];
    let densities = [spin.alpha_density, spin.beta_density];
    let potential = &state.scc_potential;
    let london = LondonPhase::new(potential, b, config.phase_model).unwrap();
    let metric = london
        .apply(state.electronic_state.overlap.as_ref().unwrap())
        .to_faer();
    let mut evaluate = unrestricted_fock_evaluator(state, b, &config).unwrap();
    let orbitals = evaluate(&densities)
        .unwrap()
        .map(|fock| generalized_hermitian_eigen(&fock.to_faer(), &metric).unwrap());
    let nao = metric.nrows();
    let pairs: Vec<_> = occupations
        .into_iter()
        .enumerate()
        .flat_map(|(spin, occupied)| {
            (0..occupied).flat_map(move |i| (occupied..nao).map(move |a| (spin, a, i)))
        })
        .collect();
    let n = pairs.len();
    let imaginary = c64::new(0.0, 1.0);
    let mut resonant = Mat::zeros(n, n);
    let mut hessian = Mat::zeros(2 * n, 2 * n);
    for (column, &(spin, a, i)) in pairs.iter().enumerate() {
        let c = &orbitals[spin].vectors;
        let mut probe = |odd: bool| {
            let mut direction = ComplexMatrix::zeros(nao, nao);
            for row in 0..nao {
                for col in 0..nao {
                    let ai = c[(row, a)] * c[(col, i)].conj();
                    let ia = c[(row, i)] * c[(col, a)].conj();
                    let v = if odd { imaginary * (ai - ia) } else { ai + ia };
                    direction.re[(row, col)] = v.re;
                    direction.im[(row, col)] = v.im;
                }
            }
            let mut central = |h: f64| {
                let mut at = |step| {
                    let mut displaced = densities.clone();
                    displaced[spin].add_assign(&direction.scaled(step)).unwrap();
                    evaluate(&displaced).unwrap()
                };
                let plus = at(h);
                let minus = at(-h);
                std::array::from_fn::<_, 2, _>(|target| {
                    let mut image = plus[target].clone();
                    image.add_assign(&minus[target].scaled(-1.0)).unwrap();
                    image.scaled(0.5 / h)
                })
            };
            let fine = central(1e-4);
            let coarse = central(2e-4);
            std::array::from_fn::<_, 2, _>(|target| {
                let mut image = fine[target].scaled(4.0 / 3.0);
                image
                    .add_assign(&coarse[target].scaled(-1.0 / 3.0))
                    .unwrap();
                let coeff = &orbitals[target].vectors;
                coeff.adjoint() * image.to_faer() * coeff
            })
        };
        let q = probe(false);
        let p = probe(true);
        for (row, &(target, av, io)) in pairs.iter().enumerate() {
            let gap = if column == row {
                orbitals[spin].values[a] - orbitals[spin].values[i]
            } else {
                0.0
            };
            let dq = q[target][(av, io)];
            let dp = imaginary * p[target][(av, io)];
            // A spin orbital has one electron per unit occupation. The
            // Hermitian probes give the forward/backward Fock blocks by halves.
            let g = c64::new(gap, 0.0) + (dq - dp) * 0.5;
            let k = (dq + dp) * 0.5;
            resonant[(row, column)] = g;
            hessian[(row, column)] = g;
            hessian[(row, n + column)] = k;
            hessian[(n + row, column)] = k.conj();
            hessian[(n + row, n + column)] = g.conj();
        }
    }
    let defect = (0..2 * n)
        .flat_map(|r| (0..r).map(move |c| (r, c)))
        .map(|(r, c)| (hessian[(r, c)] - hessian[(c, r)].conj()).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    assert!(defect < 1e-7, "finite-B RPA Hessian defect {defect:.6e}");
    let tda = generalized_hermitian_eigen(&resonant, &Mat::identity(n, n)).unwrap();
    let identity = Mat::<c64>::identity(2 * n, 2 * n);
    let stable = generalized_hermitian_eigen(&hessian, &identity).unwrap();
    assert!(stable.values[0] > 0.0, "finite-B RPA must be stable");
    let root_columns = Mat::from_fn(2 * n, 2 * n, |row, col| {
        stable.vectors[(row, col)] * stable.values[col].sqrt()
    });
    let square_root = &root_columns * stable.vectors.adjoint();
    let j_root = Mat::from_fn(2 * n, 2 * n, |row, col| {
        if row < n {
            square_root[(row, col)]
        } else {
            -square_root[(row, col)]
        }
    });
    let rpa = generalized_hermitian_eigen(&(&square_root * &j_root), &identity).unwrap();
    assert!(rpa.values[n - 1] < 0.0 && rpa.values[n] > 0.0);
    let response = j_root * &rpa.vectors;
    let dipoles = ao_dipole_matrices(potential).unwrap().map(|ao| {
        let ao = london.apply(&ao).to_faer();
        orbitals
            .each_ref()
            .map(|o| o.vectors.adjoint() * &ao * &o.vectors)
    });
    let make_strengths = |backward: bool| {
        (0..n)
            .map(|root| {
                let moment = |polarization: usize| {
                    pairs
                        .iter()
                        .enumerate()
                        .map(|(row, &(spin, a, i))| {
                            let d = &dipoles[polarization][spin];
                            if backward {
                                let pole = n + root;
                                (d[(i, a)] * response[(row, pole)]
                                    + d[(a, i)] * response[(n + row, pole)])
                                    / rpa.values[pole].sqrt()
                            } else {
                                d[(i, a)] * tda.vectors[(row, root)]
                            }
                        })
                        .sum::<c64>()
                };
                let x = moment((axis + 1) % 3);
                let iy = imaginary * moment((axis + 2) % 3);
                0.5 * ((x + iy).norm_sqr() - (x - iy).norm_sqr())
            })
            .collect()
    };
    [
        (tda.values.clone(), make_strengths(false)),
        (rpa.values[n..].to_vec(), make_strengths(true)),
    ]
}

#[test]
fn amidogen_tda_and_rpa_match_reconverged_finite_fields() {
    let nm = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 7,
                position: [0.0, 0.0, -0.8],
            },
            Atom {
                atomic_number: 1,
                position: [1.6, 0.0, 0.4],
            },
            Atom {
                atomic_number: 1,
                position: [-1.6, 0.0, 0.4],
            },
        ],
        0,
        2,
    )
    .unwrap();
    let source = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options.scf.energy_tolerance = 1e-14;
    options.scf.density_tolerance = 1e-12;
    options.scf.residual_tolerance = 1e-12;
    let mut state = source.generate_scf_state(&nm, options.clone()).unwrap();
    let mut atoms = nm.atoms().to_vec();
    for atom in &mut atoms {
        for (coord, shift) in atom.position.iter_mut().zip([0.37, -1.21, 0.83]) {
            *coord += shift;
        }
    }
    let displaced = Molecule::with_charge_and_multiplicity(atoms, 0, 2).unwrap();
    let mut displaced = source.generate_scf_state(&displaced, options).unwrap();
    let analytic = [TdMethod::Tda, TdMethod::Rpa].map(|method| {
        let td = TdOptions {
            n_states: 6,
            method,
            tolerance: 1e-11,
            ..Default::default()
        };
        let found = faraday_terms_from_state(&mut state, &td).unwrap();
        assert!(found.converged, "{:?}", found.warnings);
        let translated = faraday_terms_from_state(&mut displaced, &td).unwrap();
        assert!(translated.converged);
        assert_eq!(found.states.len(), translated.states.len());
        for (original, moved) in found.states.iter().zip(&translated.states) {
            assert_eq!(original.degeneracy, moved.degeneracy);
            assert!((original.omega - moved.omega).abs() < 1e-9);
            assert!((original.faraday_b - moved.faraday_b).abs() < 1e-9);
            assert_eq!(original.faraday_c, 0.0);
        }
        found
    });
    let zero = finite_lines(&state, 0, 0.0);
    let bands = std::array::from_fn::<_, 2, _>(|method| {
        let mut begin = 0;
        analytic[method]
            .states
            .iter()
            .map(|band| {
                let end = begin + band.degeneracy;
                assert!(
                    zero[method].0[begin..end]
                        .iter()
                        .all(|w| (w - band.omega).abs() < 1e-8)
                );
                let range = begin..end;
                begin = end;
                range
            })
            .collect::<Vec<_>>()
    });
    let steps = [0.24, 0.12, 0.06, 0.03];
    let results = steps.map(|h| {
        let mut result = bands.each_ref().map(|groups| vec![[0.0; 2]; groups.len()]);
        for axis in 0..3 {
            let up = finite_lines(&state, axis, h);
            let down = finite_lines(&state, axis, -h);
            for method in 0..2 {
                for (band, group) in bands[method].iter().enumerate() {
                    let omega = analytic[method].states[band].omega;
                    for root in group.clone() {
                        let moment_up = up[method].1[root] * (up[method].0[root] - omega);
                        let moment_down = down[method].1[root] * (down[method].0[root] - omega);
                        result[method][band][0] += (moment_up - moment_down) / (6.0 * h);
                        result[method][band][1] +=
                            (up[method].1[root] - down[method].1[root]) / (6.0 * h);
                    }
                }
            }
        }
        result
    });
    for method in 0..2 {
        for term in 0..2 {
            let values: Vec<_> = analytic[method]
                .states
                .iter()
                .map(|v| {
                    if term == 0 {
                        v.faraday_a.unwrap_or_default()
                    } else {
                        v.faraday_b
                    }
                })
                .collect();
            let max = values.iter().copied().map(f64::abs).fold(0.0, f64::max);
            let raw = results.each_ref().map(|level| {
                values
                    .iter()
                    .zip(&level[method])
                    .map(|(&v, estimate)| (v - estimate[term]).abs())
                    .fold(0.0, f64::max)
            });
            let error = values
                .iter()
                .enumerate()
                .map(|(band, &v)| {
                    (v - (4.0 * results[3][method][band][term] - results[2][method][band][term])
                        / 3.0)
                        .abs()
                })
                .fold(0.0, f64::max);
            println!(
                "NH2 method {method} Faraday term {term}: {max:.9e}, {raw:?}, Richardson {error:.9e}"
            );
            if term == 1 {
                assert!(max > 1e-5);
                assert!((3.5..=4.5).contains(&(raw[0] / raw[1])));
            }
            assert!(error < (1e-5 * max).max(1e-9));
        }
    }
}
