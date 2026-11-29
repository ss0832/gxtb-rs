// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Atomic fine structure from the Stuttgart spin-orbit ECPs for Fr, Ra and Lr.
//! Lim et al., <https://doi.org/10.1063/1.1856451> and
//! <https://doi.org/10.1063/1.2148945>, give the Fr and Ra potentials.
//! The 60-electron Lr core comes from Küchle et al., <https://doi.org/10.1063/1.466847>,
//! with the later basis work of Cao and Dolg, <https://doi.org/10.1016/j.theochem.2003.12.015>.
//! A spherical, closed frozen ion and one active spin-1/2 electron make
//! each j channel an independent radial variational problem.

use super::{
    IonicVirtualOptions, IonicVirtualOrbitals, canonical_space, congruence, ecp, gaussians,
    invalid, ionic_virtual_orbitals, symmetric_eigen,
};
use crate::formula::CoulombShell;
use crate::matrix::Matrix;
use crate::{GeneratedScfOptions, GxtbCalculator, Molecule, Result};
use std::fmt::Write;

/// A complete final multiplet from an equally populated initial j level.
#[derive(Clone, Debug)]
pub struct SpinOrbitLine {
    pub angular_momentum: usize,
    pub twice_total_angular_momentum: usize,
    pub multiplicity: usize,
    pub final_orbital_energy_hartree: f64,
    pub excitation_energy_hartree: f64,
    pub oscillator_strength: f64,
    /// Cartesian line-strength tensor summed over final substates and
    /// averaged over initial substates, in (e bohr)^2.
    pub line_strength_e2_bohr2: [[f64; 3]; 3],
}

#[derive(Clone, Debug)]
pub struct SpinOrbitExcitations {
    pub initial_orbital_energy_hartree: f64,
    pub initial_angular_momentum: usize,
    pub initial_twice_total_angular_momentum: usize,
    pub lines: Vec<SpinOrbitLine>,
    pub max_scf_residual: f64,
}

impl SpinOrbitExcitations {
    pub fn export_text(&self) -> String {
        let mut out = format!(
            "# Atomic spin-orbit ECP absorption from a frozen ionic core\n# initial_Eh {:.15} l {} 2j {}\n# l 2j multiplicity orbital_Eh excitation_Eh f Sxx_e2a02\n",
            self.initial_orbital_energy_hartree,
            self.initial_angular_momentum,
            self.initial_twice_total_angular_momentum,
        );
        for line in &self.lines {
            writeln!(
                &mut out,
                "{} {} {} {:.15} {:.15} {:.15} {:.15}",
                line.angular_momentum,
                line.twice_total_angular_momentum,
                line.multiplicity,
                line.final_orbital_energy_hartree,
                line.excitation_energy_hartree,
                line.oscillator_strength,
                line.line_strength_e2_bohr2[0][0],
            )
            .unwrap();
        }
        out
    }
}

struct Term {
    power: usize,
    exponent: f64,
    coefficient: f64,
}

fn terms(z: u8, l: usize) -> Vec<Term> {
    include_str!("../../data/ionic_core/spin_orbit.tsv")
        .lines()
        .filter(|s| !s.starts_with('#') && !s.is_empty())
        .filter_map(|line| {
            let mut c = line.split_ascii_whitespace();
            let atomic_number: u8 = c.next().unwrap().parse().unwrap();
            let angular: usize = c.next().unwrap().parse().unwrap();
            (atomic_number == z && angular == l).then(|| Term {
                power: c.next().unwrap().parse().unwrap(),
                exponent: c.next().unwrap().parse().unwrap(),
                coefficient: c.next().unwrap().parse().unwrap(),
            })
        })
        .collect()
}

fn radial_matrix(shells: &[CoulombShell], l: usize, terms: &[Term], n: usize) -> Matrix {
    let angular: Vec<_> = shells.iter().filter(|s| s.angular_momentum == l).collect();
    let mut radial = Matrix::zeros(n, n);
    for (i, a) in angular.iter().enumerate() {
        for b in &angular[..=i] {
            let mut value = 0.0;
            for (&alpha, &ca) in a.exponents.iter().zip(&a.coefficients) {
                for (&beta, &cb) in b.exponents.iter().zip(&b.coefficients) {
                    let scale = ca * cb * (2.0 * (alpha * beta).sqrt()).powf(l as f64 + 1.5)
                        / ecp::half_gamma(2 * l + 3);
                    for term in terms {
                        let k = 2 * l + term.power + 1;
                        value += scale * term.coefficient * ecp::half_gamma(k)
                            / (alpha + beta + term.exponent).powf(k as f64 * 0.5);
                    }
                }
            }
            for m in 0..=2 * l {
                radial[(a.ao_offset + m, b.ao_offset + m)] = value;
                radial[(b.ao_offset + m, a.ao_offset + m)] = value;
            }
        }
    }
    radial
}

pub(crate) struct Level {
    pub(crate) l: usize,
    pub(crate) j2: usize,
    pub(crate) energy: f64,
    representative: Vec<f64>,
}

pub(crate) struct SpinOrbitTransitions {
    pub(crate) initial: Level,
    pub(crate) final_levels: Vec<(Level, f64)>,
    pub(crate) max_scf_residual: f64,
}

fn radial_dipole(initial: &Level, final_: &Level, shells: &[CoulombShell]) -> f64 {
    let radial = |l: usize, exponent: f64| {
        (2.0 * (2.0 * exponent).powf(l as f64 + 1.5) / ecp::half_gamma(2 * l + 3)).sqrt()
    };
    let k = initial.l + final_.l + 4;
    let mut moment = 0.0;
    for a in shells.iter().filter(|s| s.angular_momentum == initial.l) {
        for b in shells.iter().filter(|s| s.angular_momentum == final_.l) {
            let ci = initial.representative[a.ao_offset];
            let cf = final_.representative[b.ao_offset];
            for (&alpha, &ca) in a.exponents.iter().zip(&a.coefficients) {
                for (&beta, &cb) in b.exponents.iter().zip(&b.coefficients) {
                    moment += ci
                        * cf
                        * ca
                        * cb
                        * radial(initial.l, alpha)
                        * radial(final_.l, beta)
                        * 0.5
                        * ecp::half_gamma(k)
                        / (alpha + beta).powf(0.5 * k as f64);
                }
            }
        }
    }
    moment
}

/// Spin-1/2 Clebsch–Gordan coefficients in the convention of Condon and
/// Shortley, *The Theory of Atomic Spectra*, Cambridge University Press (1935).
/// Reference: Condon and Shortley, The Theory of Atomic Spectra (1935),
/// chapter III, addition of angular momenta.
pub(crate) fn coupled_spin(l: i32, j2: i32, m: i32, spin2: i32) -> f64 {
    if m.abs() > l {
        return 0.0;
    }
    let denominator = f64::from(2 * l + 1);
    if j2 > 2 * l {
        (f64::from(l + 1 + m * spin2) / denominator).sqrt()
    } else {
        -f64::from(spin2) * (f64::from(l - m * spin2) / denominator).sqrt()
    }
}

fn upward_dipole(l: i32, m: i32, q: i32) -> f64 {
    if m.abs() > l {
        return 0.0;
    }
    let denominator = f64::from((2 * l + 1) * (2 * l + 3));
    match q {
        0 => (f64::from((l + 1).pow(2) - m * m) / denominator).sqrt(),
        _ => (f64::from((l + q * m + 1) * (l + q * m + 2)) / (2.0 * denominator)).sqrt(),
    }
}

pub(crate) fn angular_dipole(initial: &Level, final_: &Level, mi2: i32, q: i32) -> f64 {
    let li = initial.l as i32;
    let lf = final_.l as i32;
    let ji = initial.j2 as i32;
    let jf = final_.j2 as i32;
    let mf2 = mi2 + 2 * q;
    if mf2.abs() > jf || li.abs_diff(lf) != 1 {
        return 0.0;
    }
    let mut moment = 0.0;
    for spin2 in [-1, 1] {
        let mi = (mi2 - spin2) / 2;
        let mf = (mf2 - spin2) / 2;
        let dipole = if lf > li {
            upward_dipole(li, mi, q)
        } else {
            upward_dipole(lf, mf, -q) * if q == 0 { 1.0 } else { -1.0 }
        };
        moment += coupled_spin(li, ji, mi, spin2) * coupled_spin(lf, jf, mf, spin2) * dipole;
    }
    moment
}

fn angular_line_trace(initial: &Level, final_: &Level) -> f64 {
    let ji = initial.j2 as i32;
    let mut strength = 0.0;
    for mi2 in (-ji..=ji).step_by(2) {
        for q in -1..=1 {
            let moment = angular_dipole(initial, final_, mi2, q);
            strength += moment * moment;
        }
    }
    strength / f64::from(ji + 1)
}

fn spin_orbit_levels(
    z: u8,
    orbitals: &IonicVirtualOrbitals,
    overlap: &Matrix,
) -> Result<Vec<Level>> {
    let c = &orbitals.coefficients;
    let cts = c.transpose().mul(overlap)?;
    let shells = &orbitals.basis;
    let max_l = shells.iter().map(|s| s.angular_momentum).max().unwrap_or(0);
    let mut energies = Matrix::zeros(c.ncols(), c.ncols());
    for (i, &e) in orbitals.orbital_energies_hartree.iter().enumerate() {
        energies[(i, i)] = e;
    }
    let mut levels = Vec::new();
    let mut recovered = 0;
    for l in 0..=max_l {
        // Project one angular component per radial AO into the retained
        // scalar space. Its copies in the other m components have the
        // same radial operator by rotational invariance.
        let offsets: Vec<_> = shells
            .iter()
            .filter(|s| s.angular_momentum == l)
            .map(|s| s.ao_offset)
            .collect();
        if offsets.is_empty() {
            continue;
        }
        let mut embedding = Matrix::zeros(c.ncols(), offsets.len());
        for i in 0..embedding.nrows() {
            for (j, &ao) in offsets.iter().enumerate() {
                embedding[(i, j)] = cts[(i, ao)];
            }
        }
        let metric = embedding.transpose().mul(&embedding)?;
        if metric.max_abs() <= 1e-12 {
            continue;
        }
        let retained = embedding.mul(&canonical_space(&metric, 1e-12, offsets.len())?)?;
        let spatial = c.mul(&retained)?;
        recovered += (2 * l + 1) * spatial.ncols();
        let scalar = congruence(&energies, &retained)?;
        let radial = congruence(&radial_matrix(shells, l, &terms(z, l), c.nrows()), &spatial)?;
        // Eigenvalues of L·S are +l/2 and −(l+1)/2 for the two j channels.
        let angular = [
            (2 * l + 1, 0.5 * l as f64),
            ((2 * l).saturating_sub(1), -0.5 * (l + 1) as f64),
        ];
        for &(j2, ls) in &angular[..if l == 0 { 1 } else { 2 }] {
            let mut h = scalar.clone();
            h.add_scaled_assign(&radial, ls)?;
            let roots = symmetric_eigen(&h)?;
            let vectors = spatial.mul(&roots.vectors)?;
            for (i, &energy) in roots.values.iter().enumerate() {
                levels.push(Level {
                    l,
                    j2,
                    energy,
                    representative: (0..vectors.nrows()).map(|j| vectors[(j, i)]).collect(),
                });
            }
        }
    }
    if recovered != c.ncols() {
        return Err(invalid(
            "the retained scalar space does not resolve into complete atomic multiplets",
        ));
    }
    levels.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    Ok(levels)
}

pub(crate) fn spin_orbit_transitions(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    n_multiplets: usize,
) -> Result<SpinOrbitTransitions> {
    if molecule.len() != 1 || n_multiplets == 0 {
        return Err(invalid(
            "atomic spin–orbit absorption requires one atom and a positive multiplet count",
        ));
    }
    let atom = &molecule.atoms()[0];
    let z = atom.atomic_number;
    if !matches!(z, 87 | 88 | 103)
        || molecule.total_charge() != i32::from(z) - 87
        || molecule.spin_multiplicity() != 2
        || options.ion_multiplicity.is_some_and(|m| m != 1)
    {
        return Err(invalid(
            "the tabulated frozen-ion spin–orbit ECP supports Fr, Ra+ and Lr16+ with one active electron",
        ));
    }
    let orbitals = ionic_virtual_orbitals(calculator, molecule, scf, options)?;
    let [overlap, ..] = gaussians::cross_moments(&orbitals.basis, &orbitals.basis, atom.position)?;
    let mut levels = spin_orbit_levels(z, &orbitals, &overlap)?.into_iter();
    let Some(initial) = levels.next() else {
        return Err(invalid("no spin–orbit levels in the requested basis"));
    };
    if initial.energy >= 0.0
        || levels
            .as_slice()
            .first()
            .is_none_or(|level| level.energy - initial.energy < 1e-10)
    {
        return Err(invalid(
            "spin–orbit absorption requires a bound initial multiplet with a distinct final level",
        ));
    }
    let final_levels = levels
        .take(n_multiplets)
        .map(|level| {
            let radial = if initial.l.abs_diff(level.l) == 1 {
                radial_dipole(&initial, &level, &orbitals.basis)
            } else {
                0.0
            };
            (level, radial)
        })
        .collect();
    Ok(SpinOrbitTransitions {
        initial,
        final_levels,
        max_scf_residual: orbitals.parent_scf_residual.max(orbitals.ion_scf_residual),
    })
}

/// Frozen-ion attachment absorption with semilocal spin–orbit ECPs.
///
/// Currently supported for Fr, Ra+ and Lr16+ with one active electron. Use
/// `n_multiplets` to select the number of complete final levels.
pub fn ionic_spin_orbit_excitations(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    n_multiplets: usize,
) -> Result<SpinOrbitExcitations> {
    let transitions = spin_orbit_transitions(calculator, molecule, scf, options, n_multiplets)?;
    let initial = &transitions.initial;
    let mut lines = Vec::with_capacity(transitions.final_levels.len());
    for (level, radial) in &transitions.final_levels {
        let gap = level.energy - initial.energy;
        let multiplicity = level.j2 + 1;
        let strength = radial.powi(2) * angular_line_trace(initial, level);
        let mut tensor = [[0.0; 3]; 3];
        for (i, row) in tensor.iter_mut().enumerate() {
            row[i] = strength / 3.0;
        }
        lines.push(SpinOrbitLine {
            angular_momentum: level.l,
            twice_total_angular_momentum: level.j2,
            multiplicity,
            final_orbital_energy_hartree: level.energy,
            excitation_energy_hartree: gap,
            oscillator_strength: (2.0 / 3.0) * gap * strength,
            line_strength_e2_bohr2: tensor,
        });
    }
    Ok(SpinOrbitExcitations {
        initial_orbital_energy_hartree: initial.energy,
        initial_angular_momentum: initial.l,
        initial_twice_total_angular_momentum: initial.j2,
        lines,
        max_scf_residual: transitions.max_scf_residual,
    })
}
