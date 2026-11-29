// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Faraday C from Boltzmann populations of a degenerate atomic ground level.
//! See Stephens, <https://doi.org/10.1063/1.1673514>, and Neese and Solomon,
//! <https://doi.org/10.1021/ic981264d>.

use crate::magnetic::field::{BOHR_MAGNETON_AU, ELECTRON_G_FACTOR};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::matrix::Matrix;
use crate::scf::KT_PER_KELVIN;
use crate::virtual_orbitals::IonicVirtualOptions;
use crate::virtual_orbitals::spin_orbit::{
    Level, angular_dipole, coupled_spin, spin_orbit_transitions,
};
use crate::{GeneratedScfOptions, GxtbCalculator, GxtbError, Molecule, Result};
use std::fmt::Write;

/// Frozen-ion approximation used for the atomic C-term population response.
pub const CURIE_MODEL: &str =
    "Frozen ionic-core spin-orbit absorption with ground-multiplet populations";

/// Population contribution of one complete final atomic multiplet.
#[derive(Clone, Debug, PartialEq)]
pub struct McdCurieState {
    /// Zero-field excitation energy, in hartree.
    pub omega: f64,
    pub angular_momentum: usize,
    pub twice_total_angular_momentum: usize,
    pub degeneracy: usize,
    /// C in (e bohr)^2 hartree per Gaussian magnetic atomic unit.
    pub faraday_c: f64,
    /// C/(k_B T), the circular line-strength derivative per Gaussian magnetic atomic unit.
    pub population_slope: f64,
}

/// Weak-field Faraday C spectrum of an isolated atomic ground multiplet.
#[derive(Clone, Debug, PartialEq)]
pub struct McdCurieSpectrum {
    pub temperature_kelvin: f64,
    pub kbt_hartree: f64,
    pub initial_orbital_energy_hartree: f64,
    pub initial_angular_momentum: usize,
    pub initial_twice_total_angular_momentum: usize,
    pub states: Vec<McdCurieState>,
    pub max_scf_residual: f64,
}

impl McdCurieSpectrum {
    /// Export energies and coefficients with explicit units and line order.
    pub fn export_text(&self) -> String {
        let mut output = format!(
            "# {CURIE_MODEL}\n# temperature_K {:.15} kBT_Eh {:.15e}\n# initial_Eh {:.15} l {} 2j {}\n# converged true max_scf_residual {:.12e}\n# l 2j degeneracy omega_Eh C_e2_bohr2_Eh_per_gaussian_field population_slope_e2_bohr2_per_gaussian_field\n",
            self.temperature_kelvin,
            self.kbt_hartree,
            self.initial_orbital_energy_hartree,
            self.initial_angular_momentum,
            self.initial_twice_total_angular_momentum,
            self.max_scf_residual,
        );
        for state in &self.states {
            writeln!(
                output,
                "{} {} {} {:.15} {:.15e} {:.15e}",
                state.angular_momentum,
                state.twice_total_angular_momentum,
                state.degeneracy,
                state.omega,
                state.faraday_c,
                state.population_slope,
            )
            .expect("writing a string cannot fail");
        }
        output
    }
}

// For H(B) = E_g I + B Z, the derivative of the normalized Gibbs density at
// zero field is −(Z − I tr(Z)/d)/(d k_B T). The right-minus-left strength
// operator is R = D_+† P_f D_+ − D_-† P_f D_-. Their trace excludes the
// field derivatives of the transition operator and line positions (B and A).
pub(super) fn population_coefficient(
    zeeman: &ComplexMatrix,
    contrast: &ComplexMatrix,
) -> Result<f64> {
    let n = zeeman.nrows();
    let mut centered = zeeman.clone();
    let origin = zeeman.re[(0, 0)];
    let mean = (0..n).map(|i| zeeman.re[(i, i)] - origin).sum::<f64>() / n as f64;
    for i in 0..n {
        centered.re[(i, i)] = (zeeman.re[(i, i)] - origin) - mean;
    }
    Ok(-centered.trace_product_real(contrast)? / n as f64)
}

fn diagonal_operator(values: impl ExactSizeIterator<Item = f64>) -> ComplexMatrix {
    let mut matrix = Matrix::zeros(values.len(), values.len());
    for (i, value) in values.enumerate() {
        matrix[(i, i)] = value;
    }
    ComplexMatrix::from_real(matrix)
}

fn zeeman_derivative(level: &Level) -> ComplexMatrix {
    let l = level.l as i32;
    let j2 = level.j2 as i32;
    diagonal_operator((0..level.j2 + 1).map(|index| {
        let m2 = 2 * index as i32 - j2;
        // The electron moment is −μ_B (L + g_e S), so dH/dB has the positive sign.
        let moment = [-1, 1]
            .into_iter()
            .map(|spin2| {
                let orbital_m = (m2 - spin2) / 2;
                coupled_spin(l, j2, orbital_m, spin2).powi(2)
                    * (f64::from(orbital_m) + 0.5 * ELECTRON_G_FACTOR * f64::from(spin2))
            })
            .sum::<f64>();
        BOHR_MAGNETON_AU * moment
    }))
}

fn circular_contrast(initial: &Level, final_level: &Level, radial: f64) -> ComplexMatrix {
    let j2 = initial.j2 as i32;
    diagonal_operator((0..initial.j2 + 1).map(|index| {
        let m2 = 2 * index as i32 - j2;
        // Each q selects one m_f = m_i + q, so D_q† P_f D_q is diagonal.
        // The conventional spherical-tensor phase on q = +1 cancels in the strength.
        let plus = radial * angular_dipole(initial, final_level, m2, 1);
        let minus = radial * angular_dipole(initial, final_level, m2, -1);
        plus.powi(2) - minus.powi(2)
    }))
}

/// Calculate the weak-field population contribution for atomic Fr, Ra+ or
/// Lr16+ in the frozen ionic-core, one-active-electron spin-orbit model.
///
/// `temperature_kelvin` sets the Boltzmann population derivative in the
/// degenerate initial multiplet. The model assumes the next atomic level is
/// thermally inaccessible and that the Zeeman energy is small compared with
/// k_B T. The circular convention is D± = (D_x ± i D_y)/sqrt(2), I+ minus I−,
/// with the field along the light propagation axis. Spherical symmetry
/// makes the result independent of the choice of Cartesian axis.
pub fn faraday_curie_with_options(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    options: &IonicVirtualOptions,
    n_multiplets: usize,
    temperature_kelvin: f64,
) -> Result<McdCurieSpectrum> {
    let kbt_hartree = temperature_kelvin * KT_PER_KELVIN;
    if !kbt_hartree.is_finite() || kbt_hartree <= 0.0 {
        return Err(GxtbError::InvalidInput(
            "Faraday C needs a positive finite ground-multiplet temperature".into(),
        ));
    }
    let transitions = spin_orbit_transitions(calculator, molecule, scf, options, n_multiplets)?;
    let initial = &transitions.initial;
    let zeeman = zeeman_derivative(initial);
    let mut states = Vec::with_capacity(transitions.final_levels.len());
    for (level, radial) in &transitions.final_levels {
        let contrast = circular_contrast(initial, level, *radial);
        let faraday_c = population_coefficient(&zeeman, &contrast)?;
        let population_slope = faraday_c / kbt_hartree;
        if !population_slope.is_finite() {
            return Err(GxtbError::InvalidInput(
                "Faraday C population slope exceeds the finite range at this temperature".into(),
            ));
        }
        states.push(McdCurieState {
            omega: level.energy - initial.energy,
            angular_momentum: level.l,
            twice_total_angular_momentum: level.j2,
            degeneracy: level.j2 + 1,
            faraday_c,
            population_slope,
        });
    }
    Ok(McdCurieSpectrum {
        temperature_kelvin,
        kbt_hartree,
        initial_orbital_energy_hartree: initial.energy,
        initial_angular_momentum: initial.l,
        initial_twice_total_angular_momentum: initial.j2,
        states,
        max_scf_residual: transitions.max_scf_residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curie_population_uses_the_complete_degenerate_space() {
        let zeeman = diagonal_operator([-0.23, 0.23].into_iter());
        let contrast = diagonal_operator([0.91, -0.31].into_iter());
        let expected = 0.23 * (0.91 + 0.31) / 2.0;
        let phase = 0.41_f64;
        let unitary = ComplexMatrix {
            re: Matrix::identity(2).scaled(phase.cos()),
            im: Matrix::from_vec(2, 2, vec![0.0, phase.sin(), phase.sin(), 0.0]).unwrap(),
        };
        let rotate = |matrix: &ComplexMatrix| {
            unitary
                .adjoint()
                .mul(matrix)
                .unwrap()
                .mul(&unitary)
                .unwrap()
        };
        let mut rotated_zeeman = rotate(&zeeman);
        for i in 0..2 {
            rotated_zeeman.re[(i, i)] += 1.3;
        }
        let rotated_contrast = rotate(&contrast);
        assert!(rotated_zeeman.im.max_abs() > 0.1);
        assert!(rotated_contrast.im.max_abs() > 0.2);
        let coefficient = population_coefficient(&rotated_zeeman, &rotated_contrast).unwrap();
        assert!((coefficient - expected).abs() < 2e-16);
        let spin_independent = diagonal_operator([0.91, 0.91].into_iter());
        assert_eq!(
            population_coefficient(&zeeman, &spin_independent).unwrap(),
            0.0
        );
        // A nondegenerate subspace also has a field-independent normalized population.
        assert_eq!(
            population_coefficient(
                &diagonal_operator([0.23].into_iter()),
                &diagonal_operator([0.91].into_iter())
            )
            .unwrap(),
            0.0
        );
    }
}
