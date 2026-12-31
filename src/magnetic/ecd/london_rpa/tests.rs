// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Finite complex Fock and overlap reference for collinear London residues.

use super::*;
use crate::magnetic::field::imaginary_fd_reference::unrestricted_fock_evaluator;
use crate::magnetic::field::{LondonPhase, MagneticFieldOptions};
use crate::magnetic::full_phase::FullOperatorBlocks;
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::magnetic::td_ecd_giao_with_phase;
use crate::periodic::complex::generalized_hermitian_eigen;
use crate::response::dipole::ao_dipole_matrices;
use crate::scf::generalized_symmetric_eigen;
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore, TdMethod, TdOptions};
use faer::{Mat, c64};

fn finite_density_image(
    evaluate: &mut impl FnMut(&[ComplexMatrix; 2]) -> Result<[ComplexMatrix; 2]>,
    reference: &[ComplexMatrix; 2],
    spin: usize,
    direction: &ComplexMatrix,
) -> [ComplexMatrix; 2] {
    let mut difference = |step: f64| {
        let mut at = |h: f64| {
            let mut density = reference.clone();
            density[spin].add_assign(&direction.scaled(h)).unwrap();
            evaluate(&density).unwrap()
        };
        let plus = at(step);
        let minus = at(-step);
        std::array::from_fn::<_, 2, _>(|i| {
            let mut image = plus[i].clone();
            image.add_assign(&minus[i].scaled(-1.0)).unwrap();
            image.scaled(0.5 / step)
        })
    };
    let lower = difference(1e-4);
    let upper = difference(2e-4);
    std::array::from_fn(|i| {
        let mut image = lower[i].scaled(4.0 / 3.0);
        image.add_assign(&upper[i].scaled(-1.0 / 3.0)).unwrap();
        image
    })
}

fn differences(
    state: &GeneratedScfState,
    roots: usize,
    phase_model: LondonPhaseModel,
    method: TdMethod,
) -> Vec<Vec<[f64; 3]>> {
    let mut config = MagneticFieldOptions::default();
    config.include_spin_zeeman = false;
    config.phase_model = phase_model;
    let electronic = &state.electronic_state;
    let base = [
        electronic.alpha_density.as_ref().unwrap(),
        electronic.beta_density.as_ref().unwrap(),
    ]
    .map(|p| ComplexMatrix::from_real(p.clone()));
    let counts = [
        electronic.alpha_electron_count.unwrap(),
        electronic.beta_electron_count.unwrap(),
    ];
    let potential = &state.scc_potential;
    let overlap = electronic.overlap.as_ref().unwrap();
    let nao = overlap.nrows();
    let mut evaluate = unrestricted_fock_evaluator(state, [0.0; 3], &config).unwrap();
    let mo = evaluate(&base).unwrap().map(|f| {
        assert!(f.im.data().iter().all(|x| x.abs() < 1e-13));
        let eigen = generalized_symmetric_eigen(&f.re, overlap).unwrap();
        crate::periodic::complex::ComplexEigenDecomposition {
            values: eigen.values,
            vectors: ComplexMatrix::from_real(eigen.vectors).to_faer(),
        }
    });
    let pairs: Vec<_> = counts
        .iter()
        .enumerate()
        .flat_map(|(spin, &count)| {
            (0..count).flat_map(move |i| (count..nao).map(move |a| (spin, a, i)))
        })
        .collect();
    let n = pairs.len();
    let mut h = Mat::<c64>::zeros(2 * n, 2 * n);
    let mut odd_block = Mat::<f64>::zeros(n, n);
    let imaginary = c64::new(0.0, 1.0);
    for (column, &(spin, a, i)) in pairs.iter().enumerate() {
        let c = &mo[spin].vectors;
        let mut q = ComplexMatrix::zeros(nao, nao);
        let mut p = ComplexMatrix::zeros(nao, nao);
        for r in 0..nao {
            for k in 0..nao {
                let ia = c[(r, a)] * c[(k, i)].conj();
                let ai = c[(r, i)] * c[(k, a)].conj();
                q.re[(r, k)] = (ia + ai).re;
                q.im[(r, k)] = (ia + ai).im;
                p.re[(r, k)] = (imaginary * (ia - ai)).re;
                p.im[(r, k)] = (imaginary * (ia - ai)).im;
            }
        }
        let q = finite_density_image(&mut evaluate, &base, spin, &q);
        let p = finite_density_image(&mut evaluate, &base, spin, &p);
        let images = std::array::from_fn::<_, 2, _>(|index| {
            let c = &mo[index].vectors;
            (
                c.adjoint() * q[index].to_faer() * c,
                c.adjoint() * p[index].to_faer() * c,
            )
        });
        for (row, &(target, ar, ir)) in pairs.iter().enumerate() {
            let (q, p) = &images[target];
            let even = q[(ar, ir)];
            let odd = imaginary * p[(ar, ir)];
            let gap = if column == row {
                mo[spin].values[a] - mo[spin].values[i]
            } else {
                0.0
            };
            // The Tamm-Dancoff kernel acts on the symmetric transition density.
            let (a, b) = match method {
                TdMethod::Rpa => ((even - odd) / 2.0 + gap, (even + odd) / 2.0),
                TdMethod::Tda => (even / 2.0 + gap, c64::ZERO),
            };
            odd_block[(row, column)] = (gap - odd).re;
            h[(row, column)] = a;
            h[(row, n + column)] = b;
            h[(n + row, column)] = b.conj();
            h[(n + row, n + column)] = a.conj();
        }
    }
    let dim = n * 2;
    let id = Mat::<c64>::identity(dim, dim);
    let k = generalized_hermitian_eigen(&h, &id).unwrap();
    assert!(k.values[0] > 0.0);
    let scaled = Mat::from_fn(dim, dim, |r, c| k.vectors[(r, c)] * k.values[c].sqrt());
    let root_h = scaled * k.vectors.adjoint();
    let signed_root = Mat::from_fn(dim, dim, |r, c| {
        if r < n {
            root_h[(r, c)]
        } else {
            -root_h[(r, c)]
        }
    });
    let poles = generalized_hermitian_eigen(&(&root_h * &signed_root), &id).unwrap();
    let amplitudes = signed_root * &poles.vectors;
    let centres = LondonPhase::new(potential, [0.0; 3], config.phase_model)
        .unwrap()
        .ao_center;
    let mut d = ao_dipole_matrices(potential).unwrap();
    for (mu, centre) in centres.iter().enumerate() {
        for axis in 0..3 {
            d[axis][(mu, mu)] += state.scc_options.overlap_diagonal_shift * centre[axis];
        }
    }
    let operate = |d: &Matrix| {
        let d = ComplexMatrix::from_real(d.clone()).to_faer();
        mo.each_ref().map(|o| o.vectors.adjoint() * &d * &o.vectors)
    };
    let dipoles = d.each_ref().map(operate);
    [0.16, 0.08, 0.04, 0.02]
        .into_iter()
        .map(|step| {
            let mut magnetic = [(); 3].map(|_| Vec::new());
            let mut connection = [(); 3].map(|_| Vec::new());
            for axis in 0..3 {
                let fixed_field = |sign: f64| {
                    let mut field = [0.0; 3];
                    field[axis] = sign * step;
                    let phase = LondonPhase::new(potential, field, config.phase_model).unwrap();
                    let fock =
                        unrestricted_fock_evaluator(state, field, &config).unwrap()(&base).unwrap();
                    let im_overlap = match phase_model {
                        LondonPhaseModel::PairMidpoint => phase.apply(overlap).im,
                        LondonPhaseModel::FullOperator => {
                            let blocks =
                                FullOperatorBlocks::build(state, &state.scc_options, field)
                                    .unwrap();
                            phase.apply_complex(&blocks.overlap).im
                        }
                    };
                    (im_overlap, fock.map(|h| h.im))
                };
                let (plus, f_plus) = fixed_field(1.0);
                let (minus, f_minus) = fixed_field(-1.0);
                let sigma = plus.sub(&minus).unwrap().scaled(0.5 / step);
                let sc = operate(&sigma);
                let a = (axis + 1) % 3;
                let b = (axis + 2) % 3;
                let mut tau = sigma.scaled(0.5);
                for r in 0..nao {
                    for c in 0..nao {
                        let cross = (centres[r][a] + centres[c][a]) * d[b][(r, c)]
                            - (centres[r][b] + centres[c][b]) * d[a][(r, c)];
                        tau[(r, c)] -= cross / (4.0 * SPEED_OF_LIGHT_AU);
                    }
                }
                let connection_mo = operate(&tau);
                for (spin, (plus, minus)) in f_plus.iter().zip(&f_minus).enumerate() {
                    let c = &mo[spin].vectors;
                    let occ = counts[spin];
                    let density_imag = Mat::from_fn(nao, nao, |r, k| {
                        -(0..occ)
                            .flat_map(|i| (0..occ).map(move |j| (i, j)))
                            .map(|(i, j)| (c[(r, i)] * sc[spin][(i, j)] * c[(k, j)].conj()).re)
                            .sum::<f64>()
                    });
                    let mut metric_density = ComplexMatrix::zeros(nao, nao);
                    for r in 0..nao {
                        for k in 0..nao {
                            metric_density.im[(r, k)] = density_imag[(r, k)];
                        }
                    }
                    let response =
                        finite_density_image(&mut evaluate, &base, spin, &metric_density);
                    let mut drive = plus.sub(minus).unwrap().scaled(0.5 / step);
                    drive.add_assign(&response[spin].im).unwrap();
                    let drive_mo = &operate(&drive)[spin];
                    for &(_, a, i) in pairs.iter().filter(|(s, _, _)| *s == spin) {
                        magnetic[axis]
                            .push((drive_mo[(a, i)] - mo[spin].values[i] * sc[spin][(a, i)]).re);
                        connection[axis].push(connection_mo[spin][(a, i)].re);
                    }
                }
            }
            let rotation = magnetic.each_ref().map(|drive| {
                use faer::linalg::solvers::Solve;
                let rhs = Mat::from_fn(n, 1, |p, _| -drive[p]);
                odd_block.partial_piv_lu().solve(&rhs)
            });
            (0..roots)
                .map(|root| {
                    let index = n + root;
                    let omega = poles.values[index];
                    let mut square = 0.0;
                    let mut rotatory = 0.0;
                    for axis in 0..3 {
                        let mut dipole = c64::ZERO;
                        let mut moment = c64::ZERO;
                        for (p, &(spin, a, i)) in pairs.iter().enumerate() {
                            let x = amplitudes[(p, index)];
                            let y = amplitudes[(n + p, index)];
                            let z = (x + y) / omega.sqrt();
                            let d = (x - y) / omega.sqrt();
                            dipole += dipoles[axis][spin][(i, a)] * z;
                            moment += match method {
                                TdMethod::Rpa => {
                                    magnetic[axis][p] * d - omega * connection[axis][p] * z
                                }
                                TdMethod::Tda => {
                                    -omega * (rotation[axis][(p, 0)] + connection[axis][p]) * z
                                }
                            };
                        }
                        rotatory += (dipole.conj() * moment).re;
                        square += dipole.norm_sqr();
                    }
                    [omega, 2.0 / 3.0 * omega * square, rotatory]
                })
                .collect()
        })
        .collect()
}

#[test]
fn peroxide_cation_matches_complex_fock_london_ecd_and_spatial_parity() {
    check_cation(LondonPhaseModel::PairMidpoint, TdMethod::Rpa, &|_| {});
}

#[test]
fn peroxide_cation_matches_full_operator_london_ecd_and_spatial_parity() {
    check_cation(LondonPhaseModel::FullOperator, TdMethod::Rpa, &|_| {});
}

#[test]
fn peroxide_cation_tda_matches_the_complex_fock_reference() {
    check_cation(LondonPhaseModel::PairMidpoint, TdMethod::Tda, &|_| {});
    check_cation(LondonPhaseModel::FullOperator, TdMethod::Tda, &|_| {});
}

/// The field shifts the reference and leaves the kernel alone. A charged
/// molecule in a field changes its energy when it moves, not its spectrum.
#[test]
fn peroxide_cation_in_an_electric_field_matches_the_complex_fock_reference() {
    let edit = |options: &mut GeneratedScfOptions| {
        options.electric_field = Some([0.006, -0.004, 0.005]);
    };
    // A mirror image needs the mirrored field.
    let mirror = |options: &mut GeneratedScfOptions| {
        options.electric_field = Some([0.006, 0.004, 0.005]);
    };
    check(
        LondonPhaseModel::PairMidpoint,
        TdMethod::Rpa,
        &edit,
        &mirror,
    );
    check(
        LondonPhaseModel::FullOperator,
        TdMethod::Rpa,
        &edit,
        &mirror,
    );
}

#[test]
fn peroxide_cation_in_a_solvent_matches_the_complex_fock_reference() {
    let edit = |options: &mut GeneratedScfOptions| {
        options.solvation = Some(
            crate::solvation::SolvationRequest::from_solvent_name("data/parameters", "water")
                .unwrap(),
        );
    };
    check_cation(LondonPhaseModel::PairMidpoint, TdMethod::Rpa, &edit);
    check_cation(LondonPhaseModel::FullOperator, TdMethod::Rpa, &edit);
}

fn check_cation(
    phase: LondonPhaseModel,
    method: TdMethod,
    edit: &dyn Fn(&mut GeneratedScfOptions),
) {
    check(phase, method, edit, edit);
}

fn check(
    phase: LondonPhaseModel,
    method: TdMethod,
    edit: &dyn Fn(&mut GeneratedScfOptions),
    mirrored: &dyn Fn(&mut GeneratedScfOptions),
) {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let model = super::super::tests::hydrogen_peroxide_90();
    let shifted = |offset: [f64; 3], mirror: bool| {
        let mut atoms = model.atoms().to_vec();
        for (value, shift) in atoms[3].position.iter_mut().zip([0.32, 0.16, 0.08]) {
            *value += shift;
        }
        for atom in &mut atoms {
            if mirror {
                atom.position[1] = -atom.position[1];
            }
            for (value, step) in atom.position.iter_mut().zip(offset) {
                *value += step;
            }
        }
        Molecule::with_charge_and_multiplicity(atoms, 1, 2).unwrap()
    };
    let mut scf = GeneratedScfOptions::default();
    scf.include_derivative_buffers = false;
    scf.scf.energy_tolerance = 1e-13;
    scf.scf.density_tolerance = 1e-11;
    scf.scf.residual_tolerance = 1e-11;
    let mut mirror_scf = scf.clone();
    edit(&mut scf);
    mirrored(&mut mirror_scf);
    let td = TdOptions {
        n_states: 4,
        method,
        tolerance: 1e-11,
        ..Default::default()
    };
    let geometry = shifted([0.0; 3], false);
    let report = td_ecd_giao_with_phase(&calc, &geometry, &scf, &td, phase).unwrap();
    assert!(report.converged);
    let expected = |data: &crate::magnetic::GiaoEcdState| {
        [
            data.omega,
            data.oscillator_strength,
            data.rotatory_length_giao,
        ]
    };
    let max_signal = report
        .states
        .iter()
        .map(|s| s.rotatory_length_giao.abs())
        .fold(0.0_f64, f64::max);
    assert!(max_signal > 1e-6);
    let mut oracle_scf = scf.clone();
    oracle_scf.scf.mixer = Some(crate::accel::MixerKind::Cdiis);
    let state = calc.generate_scf_state(&geometry, oracle_scf).unwrap();
    let oracle = differences(&state, td.n_states, phase, method);
    let mut discrepancy = [0.0_f64; 3];
    let mut raw_rotatory_errors = [0.0_f64; 4];
    for (i, line) in report.states.iter().enumerate() {
        for (k, analytic) in expected(line).into_iter().enumerate() {
            let value = (4.0 * oracle[3][i][k] - oracle[2][i][k]) / 3.0;
            discrepancy[k] = discrepancy[k].max((value - analytic).abs());
        }
        for (error, estimate) in raw_rotatory_errors.iter_mut().zip(&oracle) {
            *error = error.max((estimate[i][2] - line.rotatory_length_giao).abs());
        }
    }
    println!(
        "H2O2+ independent {phase:?} {method:?} London ECD: max |R| {max_signal:.9e}, raw errors {raw_rotatory_errors:?}, maximum extrapolated omega/f/R errors {discrepancy:?}"
    );
    assert!(discrepancy[0] < 1e-8 && discrepancy[1] < 1e-9 && discrepancy[2] < 1e-10);
    for (offset, mirror) in [
        ([0.73, -1.17, 0.42], false),
        ([-1.59, 0.83, 1.21], false),
        ([0.0; 3], true),
    ] {
        let transformed = td_ecd_giao_with_phase(
            &calc,
            &shifted(offset, mirror),
            if mirror { &mirror_scf } else { &scf },
            &td,
            phase,
        )
        .unwrap();
        assert!(transformed.converged);
        for (line, other) in report.states.iter().zip(&transformed.states) {
            assert!((line.omega - other.omega).abs() < 1e-9);
            assert!((line.oscillator_strength - other.oscillator_strength).abs() < 1e-9);
            let factor = if mirror { -1.0 } else { 1.0 };
            let defect = (line.rotatory_length_giao - factor * other.rotatory_length_giao).abs();
            assert!(defect < 1e-7 * max_signal, "{defect:e} of {max_signal:e}");
        }
    }
}
