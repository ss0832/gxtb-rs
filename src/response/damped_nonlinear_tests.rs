// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Dense, ordered-index oracle using the finite-density differences of the SCF Fock.

use super::*;
use crate::calculator::GxtbCalculator;
use crate::hessian::cpscf_uhf::frozen_density_spin_focks_at;
use crate::molecule::{Atom, Molecule};
use crate::parameters::ParameterStore;
use crate::response::dynamic_beta::{BetaFrequencies, DynamicBetaOptions, dynamic_beta_from_state};
use crate::response::dynamic_hyperpolarizability::{
    DynamicGammaOptions, GammaFrequencies, dynamic_gamma_from_state,
};

fn evaluate(generated: &mut GeneratedScfState, density: &[Matrix]) -> Result<Vec<Matrix>> {
    match density {
        [restricted] => Ok(vec![
            generated
                .scc_potential
                .nonlinear_energy_and_fock(restricted)?
                .1,
        ]),
        [alpha, beta] => {
            let (fa, fb) = frozen_density_spin_focks_at(generated, alpha, beta)?;
            Ok(vec![fa, fb])
        }
        _ => unreachable!("collinear test reference"),
    }
}

struct Oracle<'a> {
    generated: &'a mut GeneratedScfState,
    props: Vec<OccVirtResponsePropagator>,
    fields: Vec<[Matrix; 3]>,
    base: Vec<Matrix>,
    ordered: Vec<(usize, usize, usize)>,
    kernel: ComplexMatrix,
    steps: f64,
    width: f64,
    factors: HashMap<(u64, u64), PartialPivLu<c64>>,
    cache: HashMap<Vec<Leg>, Rc<(Blocks, Blocks)>>,
}

impl<'a> Oracle<'a> {
    fn new(generated: &'a mut GeneratedScfState, steps: f64, width: f64) -> Result<Self> {
        let props =
            thermal_propagators(generated, generated.electronic_state.electronic_kt.unwrap())?;
        let electronic = &generated.electronic_state;
        let base = if props.len() == 2 {
            vec![
                electronic.alpha_density.clone().unwrap(),
                electronic.beta_density.clone().unwrap(),
            ]
        } else {
            vec![electronic.density.clone().unwrap()]
        };
        let total = electronic.density.clone().unwrap();
        let bias = generated.scc_potential.electric_field.unwrap();
        let mut ao_fields = Vec::new();
        for axis in 0..3 {
            let mut field = bias;
            field[axis] += 0.001;
            generated.scc_potential.electric_field = Some(field);
            let plus = generated.scc_potential.nonlinear_energy_and_fock(&total)?.1;
            field[axis] -= 0.002;
            generated.scc_potential.electric_field = Some(field);
            let minus = generated.scc_potential.nonlinear_energy_and_fock(&total)?.1;
            ao_fields.push(plus.sub(&minus)?.scaled(500.0));
        }
        generated.scc_potential.electric_field = Some(bias);
        let mut fields = Vec::new();
        let mut ordered = Vec::new();
        for (s, p) in props.iter().enumerate() {
            fields.push([
                p.fock_to_mo(&ao_fields[0])?,
                p.fock_to_mo(&ao_fields[1])?,
                p.fock_to_mo(&ao_fields[2])?,
            ]);
            for i in 0..p.num_orbitals() {
                for j in 0..p.num_orbitals() {
                    ordered.push((s, i, j));
                }
            }
        }
        let dimension = ordered.len();
        let mut oracle = Self {
            generated,
            props,
            fields,
            base,
            ordered,
            kernel: Mat::zeros(dimension, dimension),
            steps,
            width,
            factors: HashMap::new(),
            cache: HashMap::new(),
        };
        for col in 0..dimension {
            let (s, i, j) = oracle.ordered[col];
            let mut delta = zeros(&oracle.props);
            delta[s][(i, j)] = c64::ONE;
            let fock = oracle.derivative(&[&delta])?;
            for (row, &(s, i, j)) in oracle.ordered.iter().enumerate() {
                oracle.kernel[(row, col)] = fock[s][(i, j)];
            }
        }
        Ok(oracle)
    }

    fn derivative(&mut self, directions: &[&Blocks]) -> Result<Blocks> {
        // Extend the real G and H as complex multilinear maps. Each signed
        // Fock sample is evaluated by the ordinary SCF potential.
        let ao = directions
            .iter()
            .map(|d| ao_components(&self.props, d))
            .collect::<Result<Vec<_>>>()?;
        let mut result = zeros(&self.props);
        let combinations = 1 << directions.len();
        for mode in 0usize..combinations {
            let components = ao
                .iter()
                .enumerate()
                .map(|(k, parts)| &parts[mode >> k & 1])
                .collect::<Vec<_>>();
            let norms = components
                .iter()
                .map(|p| p.iter().map(Matrix::rms).fold(0.0, f64::max))
                .collect::<Vec<_>>();
            if norms.contains(&0.0) {
                continue;
            }
            let phase = [c64::ONE, c64::I, -c64::ONE, -c64::I][mode.count_ones() as usize];
            let denominator = norms
                .iter()
                .map(|n| n / (2.0 * self.steps))
                .product::<f64>();
            for vertex in 0usize..combinations {
                let mut displaced = self.base.clone();
                for (k, (property, &norm)) in components.iter().zip(&norms).enumerate() {
                    let sign = if vertex >> k & 1 == 0 { 1.0 } else { -1.0 };
                    for (p, d) in displaced.iter_mut().zip(property.iter()) {
                        p.add_scaled_assign(d, sign * self.steps / norm)?;
                    }
                }
                let sign = if vertex.count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                for ((out, prop), fock) in result
                    .iter_mut()
                    .zip(&self.props)
                    .zip(evaluate(self.generated, &displaced)?)
                {
                    let fock = prop.fock_to_mo(&fock)?;
                    for i in 0..out.nrows() {
                        for j in 0..out.ncols() {
                            out[(i, j)] += phase * sign * denominator * fock[(i, j)];
                        }
                    }
                }
            }
        }
        Ok(result)
    }

    fn direction(&mut self, legs: &[Leg]) -> Result<Rc<(Blocks, Blocks)>> {
        let mut key = legs.to_vec();
        key.sort_unstable();
        if let Some(hit) = self.cache.get(&key) {
            return Ok(Rc::clone(hit));
        }
        let mut explicit = zeros(&self.props);
        let mut source = zeros(&self.props);
        let mut add_commutator = |fp: &Blocks, pq: &Blocks| {
            for ((block, f), p) in source.iter_mut().zip(fp).zip(pq) {
                *block += f * p - p * f;
            }
        };
        match key.as_slice() {
            [a] => {
                for (matrix, field) in explicit.iter_mut().zip(&self.fields) {
                    let f = &field[a.axis];
                    *matrix = Mat::from_fn(f.nrows(), f.ncols(), |i, j| c64::new(f[(i, j)], 0.0));
                }
            }
            [a, b] => {
                let ua = self.direction(&[*a])?;
                let ub = self.direction(&[*b])?;
                add_commutator(&ua.1, &ub.0);
                add_commutator(&ub.1, &ua.0);
                explicit = self.derivative(&[&ua.0, &ub.0])?;
            }
            [a, b, c] => {
                let ua = self.direction(&[*a])?;
                let ub = self.direction(&[*b])?;
                let uc = self.direction(&[*c])?;
                explicit = self.derivative(&[&ua.0, &ub.0, &uc.0])?;
                for (u, pair) in [(&ua, [*b, *c]), (&ub, [*a, *c]), (&uc, [*a, *b])] {
                    let v = self.direction(&pair)?;
                    add_commutator(&u.1, &v.0);
                    add_commutator(&v.1, &u.0);
                    for (target, mix) in explicit.iter_mut().zip(self.derivative(&[&u.0, &v.0])?) {
                        *target += mix;
                    }
                }
            }
            _ => unreachable!("oracle models response through rank four"),
        }
        let z = c64::new(
            key.iter().map(|l| l.omega()).sum(),
            key.len() as f64 * self.width,
        );
        let dimension = self.ordered.len();
        let delta_f = |s: usize, i, j| self.props[s].occupations[j] - self.props[s].occupations[i];
        let rhs = Mat::from_fn(dimension, 1, |row, _| {
            let (s, i, j) = self.ordered[row];
            source[s][(i, j)] + delta_f(s, i, j) * explicit[s][(i, j)]
        });
        let factor = self
            .factors
            .entry((z.re.to_bits(), z.im.to_bits()))
            .or_insert_with(|| {
                let full = Mat::from_fn(dimension, dimension, |row, col| {
                    let (s, i, j) = self.ordered[row];
                    let coupling = -delta_f(s, i, j) * self.kernel[(row, col)];
                    if row == col {
                        coupling + z
                            - (self.props[s].orbital_energies[i]
                                - self.props[s].orbital_energies[j])
                    } else {
                        coupling
                    }
                });
                full.partial_piv_lu()
            });
        let solved = factor.solve(&rhs);
        let linear = &self.kernel * &solved;
        let mut density = zeros(&self.props);
        for (index, &(s, i, j)) in self.ordered.iter().enumerate() {
            density[s][(i, j)] = solved[(index, 0)];
            explicit[s][(i, j)] += linear[(index, 0)];
        }
        let result = Rc::new((density, explicit));
        self.cache.insert(key, Rc::clone(&result));
        Ok(result)
    }

    fn tensor(&mut self, frequencies: &[f64]) -> Result<Vec<c64>> {
        let count = 3usize.pow(frequencies.len() as u32);
        let mut tensor = vec![c64::ZERO; 3 * count];
        for index in 0..count {
            let mut indices = index;
            let legs = frequencies
                .iter()
                .rev()
                .map(|&omega| {
                    let leg = Leg::new(indices % 3, omega);
                    indices /= 3;
                    leg
                })
                .collect::<Vec<_>>();
            let directions = self.direction(&legs)?;
            for (prop, p) in self.props.iter().zip(&directions.0) {
                let trace = (0..prop.num_orbitals()).map(|i| p[(i, i)]).sum::<c64>();
                assert!(
                    trace.norm() < 1e-8,
                    "the dense causal reference lost electrons: {trace:?}"
                );
            }
            for axis in 0..3 {
                tensor[axis * count + index] = self
                    .ordered
                    .iter()
                    .map(|&(s, i, j)| -self.fields[s][axis][(j, i)] * directions.0[s][(i, j)])
                    .sum();
            }
        }
        Ok(tensor)
    }
}

#[test]
fn real_fractional_beta_and_gamma_match_dense_finite_density_fock_response() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions {
        electric_field: Some([0.002, -0.001, 0.004]),
        ..Default::default()
    };
    options.scf.electronic_kt = Some(20_000.0 * crate::scf::KT_PER_KELVIN);
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    let frequency = 0.031;
    let width = 0.0082;
    let beta_request = BetaFrequencies::optical_rectification(frequency);
    let gamma_request = GammaFrequencies::optical_kerr(frequency);
    for (label, element, spin) in [("H2O", 8, 1), ("NH2", 7, 2)] {
        let molecule = Molecule::with_charge_and_multiplicity(
            [
                (element, [0.0, 0.0, 0.0]),
                (1, [1.46, 1.08, 0.0]),
                (1, [-1.43, 1.12, 0.03]),
            ]
            .into_iter()
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
            0,
            spin,
        )
        .unwrap();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .unwrap();
        assert!(generated.scc_converged);
        let beta = dynamic_beta_from_state(
            &mut generated,
            &options,
            &beta_request,
            &DynamicBetaOptions {
                damping: Some(width),
                ..Default::default()
            },
        )
        .unwrap();
        let gamma = dynamic_gamma_from_state(
            &mut generated,
            &options,
            &gamma_request,
            &DynamicGammaOptions {
                damping: Some(width),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(beta.converged && gamma.converged);
        let refs = [0.008, 0.004, 0.002].map(|step| {
            let mut oracle = Oracle::new(&mut generated, step, width).unwrap();
            [
                oracle.tensor(&beta_request.input).unwrap(),
                oracle.tensor(&gamma_request.input).unwrap(),
            ]
        });
        let alpha = beta.tensor_imaginary.unwrap();
        let measured_beta = beta
            .tensor
            .iter()
            .flatten()
            .flatten()
            .zip(alpha.iter().flatten().flatten())
            .map(|(&re, &im)| c64::new(re, im))
            .collect::<Vec<_>>();
        let imaginary_gamma = gamma.tensor_imaginary.unwrap();
        let measured_gamma = gamma
            .tensor
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .zip(imaginary_gamma.iter().flatten().flatten().flatten())
            .map(|(&re, &im)| c64::new(re, im))
            .collect::<Vec<_>>();
        for (kind, measured) in [&measured_beta, &measured_gamma].into_iter().enumerate() {
            let maximum = |reference: &[c64]| {
                measured
                    .iter()
                    .zip(reference)
                    .map(|(u, v)| (*u - *v).norm())
                    .fold(0.0, f64::max)
            };
            let extrapolated = refs[2][kind]
                .iter()
                .zip(&refs[1][kind])
                .map(|(&fine, &coarse)| (4.0 * fine - coarse) / 3.0)
                .collect::<Vec<_>>();
            let raw = refs.each_ref().map(|reference| maximum(&reference[kind]));
            let error = maximum(&extrapolated);
            let norm = measured.iter().map(|v| v.norm()).fold(0.0, f64::max);
            let imaginary = measured.iter().map(|v| v.im.abs()).fold(0.0, f64::max);
            println!(
                "{label} rank {} ordered Fock FD max errors {raw:?}, Richardson {error:.8e}, max magnitude {norm:.8e}, max imaginary {imaginary:.8e}",
                kind + 3
            );
            assert!(norm > 1.0 && imaginary > 1e-5 && error < 5e-5 * norm);
        }
    }
}

#[test]
fn undamped_fractional_harmonics_match_the_full_ordered_response() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions {
        electric_field: Some([0.002, -0.001, 0.004]),
        ..Default::default()
    };
    let kt = 20_000.0 * crate::scf::KT_PER_KELVIN;
    options.scf.electronic_kt = Some(kt);
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    let frequency = 0.006;
    let beta_request = BetaFrequencies::second_harmonic(frequency);
    let gamma_request = GammaFrequencies::third_harmonic(frequency);
    for (label, element, spin) in [("H2O", 8, 1), ("NH2", 7, 2)] {
        let atoms = [
            (element, [0.0; 3]),
            (1, [1.46, 1.08, 0.0]),
            (1, [-1.43, 1.12, 0.03]),
        ]
        .into_iter()
        .map(|(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
        let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, spin).unwrap();
        let mut state = calculator
            .generate_scf_state(&molecule, options.clone())
            .unwrap();
        assert!(state.scc_converged);
        assert!(thermal_propagators(&state, kt).unwrap().iter().any(|spin| {
            spin.occupations
                .iter()
                .any(|&occupation| (1e-4..0.99).contains(&occupation))
        }));
        let beta = dynamic_beta_from_state(
            &mut state,
            &options,
            &beta_request,
            &DynamicBetaOptions::default(),
        )
        .unwrap();
        let gamma = dynamic_gamma_from_state(
            &mut state,
            &options,
            &gamma_request,
            &DynamicGammaOptions::default(),
        )
        .unwrap();
        assert!(beta.converged && gamma.converged);
        assert!(beta.damping.is_none() && gamma.damping.is_none());
        assert!(beta.tensor_imaginary.is_none() && gamma.tensor_imaginary.is_none());
        assert!(beta.resonance_margin.unwrap() > 1e-2 && gamma.resonance_margin.unwrap() > 1e-2);
        let calculated = [
            beta.tensor
                .into_iter()
                .flatten()
                .flatten()
                .collect::<Vec<_>>(),
            gamma
                .tensor
                .into_iter()
                .flatten()
                .flatten()
                .flatten()
                .collect(),
        ];
        let references = [0.008, 0.004, 0.002, 0.001].map(|step| {
            let mut oracle = Oracle::new(&mut state, step, 0.0).unwrap();
            [
                oracle.tensor(&beta_request.input).unwrap(),
                oracle.tensor(&gamma_request.input).unwrap(),
            ]
        });
        for (index, actual) in calculated.iter().enumerate() {
            let max_error = |expected: &[c64]| {
                actual
                    .iter()
                    .zip(expected)
                    .map(|(&x, y)| (x - *y).norm())
                    .fold(0.0, f64::max)
            };
            let samples = references
                .each_ref()
                .map(|sample| max_error(&sample[index]));
            let extrapolated = references[3][index]
                .iter()
                .zip(&references[2][index])
                .map(|(&fine, &coarse)| (4.0 * fine - coarse) / 3.0)
                .collect::<Vec<_>>();
            let max_value = actual.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let error = max_error(&extrapolated);
            println!(
                "{label} undamped rank {}: max |tensor| {max_value:.8e}, FD {samples:?}, Richardson {error:.8e}",
                index + 3,
            );
            assert!(max_value > 1.0 && samples[3] < samples[0] && error < 5e-5 * max_value);
        }
        let equilibrium = dynamic_beta_from_state(
            &mut state,
            &options,
            &BetaFrequencies::static_limit(),
            &DynamicBetaOptions::default(),
        )
        .unwrap();
        assert!(equilibrium.converged && equilibrium.tensor_imaginary.is_none());
        assert_eq!(equilibrium.solve_count, 9);
        let rectification = dynamic_beta_from_state(
            &mut state,
            &options,
            &BetaFrequencies::optical_rectification(frequency),
            &DynamicBetaOptions::default(),
        )
        .unwrap();
        assert!(rectification.converged && rectification.tensor_imaginary.is_none());
        assert!(rectification.max_abs() > 1e-3);
        let kerr = dynamic_gamma_from_state(
            &mut state,
            &options,
            &GammaFrequencies::optical_kerr(frequency),
            &DynamicGammaOptions::default(),
        )
        .unwrap();
        assert!(kerr.converged && kerr.tensor_imaginary.is_none() && kerr.max_abs() > 1e-3);
    }
}
