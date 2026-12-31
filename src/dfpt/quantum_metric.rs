// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The quantum metric of the occupied bands of an insulator and the optical
//! sum rule that measures it.
//!
//! With the position matrix elements of the periodic field response,
//! `Ω^a_cv(k) = i⟨u_ck|∂_a u_vk⟩` ([`super::field`]), the metric of the
//! occupied manifold is
//!
//! ```text
//! g_ab(k) = Re Σ_{v occupied, c empty} Ω^a_cv(k)* Ω^b_cv(k)
//! ```
//!
//! and its average over the Brillouin zone is the spread of the electrons:
//! `f Σ_k w_k g_ab(k) = N ⟨δr_a δr_b⟩` per cell, finite in an insulator. For
//! independent particles absorption between the same bands obeys
//!
//! ```text
//! ∫₀^∞ dω Re σ_ab(ω)/ω = (π/V) f Σ_k w_k g_ab(k)        (e = ħ = 1)
//! ```
//!
//! (Souza, Wilkens and Martin, Phys. Rev. B 62, 1666 (2000)). The matrix
//! elements carry g-xTB's atomic dipoles as well, the same operator a uniform
//! field couples to; [`QuantumMetric::covariant`] is the part of the Bloch
//! functions and their atomic positions alone.
//!
//! The sum rule holds for transitions between the given bands. The coupled
//! response, whose excitations mix them, has its own first inverse moment and
//! does not integrate to the metric of the mean-field state.

use faer::c64;
use faer::mat::Mat;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;

use super::field::{FieldStack, RepresentativeShift};
use super::field_unrestricted::UnrestrictedFieldStack;

/// A direct gap below this (Eh) is not an insulator's.
const SMALLEST_GAP: f64 = 1.0e-6;

/// The metric at one `k` point.
#[derive(Clone, Debug)]
pub struct MetricAtK {
    /// Fractional coordinates.
    pub k: [f64; 3],
    /// `f Σ_σ g_ab(k)` (bohr²).
    pub metric: [[f64; 3]; 3],
    /// The Berry curvature `f Σ_σ Ω_c(k) = −2 f Σ_σ Im Σ Ω^a_cv* Ω^b_cv`
    /// with `(a, b, c)` cyclic (bohr²). It vanishes with time reversal and
    /// inversion together, and its zone average with time reversal alone.
    pub curvature: [f64; 3],
    /// The smallest direct gap (Eh).
    pub gap: f64,
}

/// One interband transition.
#[derive(Clone, Copy, Debug)]
struct Transition {
    energy: f64,
    /// `f w_k Re Ω^a* Ω^b`.
    strength: [[f64; 3]; 3],
}

/// The zone-averaged quantum metric of an insulator with the interband
/// transitions it consists of.
#[derive(Clone, Debug)]
pub struct QuantumMetric {
    /// `f Σ_σ Σ_k w_k g_ab(k)` per primitive cell (bohr²).
    pub metric: [[f64; 3]; 3],
    /// The same without the atomic dipoles.
    pub covariant: [[f64; 3]; 3],
    /// `⟨δr_a δr_b⟩ = metric / N` with `N` valence electrons (bohr²).
    pub spread: [[f64; 3]; 3],
    /// Every `k` point of the grid.
    pub points: Vec<MetricAtK>,
    /// Valence electrons per cell.
    pub electrons: f64,
    /// Primitive cell volume (bohr³).
    pub volume: f64,
    /// The smallest direct gap over the grid (Eh).
    pub direct_gap: f64,
    /// `max |Ω − Ω†|`.
    pub operator_hermiticity: f64,
    transitions: Vec<Transition>,
}

impl QuantumMetric {
    /// The right-hand side of the sum rule, `π metric / V` (atomic units).
    pub fn conductivity_moment(&self) -> [[f64; 3]; 3] {
        let scale = std::f64::consts::PI / self.volume;
        self.metric.map(|row| row.map(|value| scale * value))
    }

    /// `Re σ_ab(ω)` of independent particles with every transition broadened
    /// to the half width `gamma` (Eh), in atomic units: the absorptive part
    /// of `ω α(ω + iγ)/V` with `α(z) = Σ 2 ω_cv s_cv/(ω_cv² − z²)`. Its
    /// integral over `Re σ/ω` approaches [`Self::conductivity_moment`] as
    /// `gamma` goes to zero.
    pub fn conductivity(&self, omega: f64, gamma: f64) -> [[f64; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for transition in &self.transitions {
            let e = transition.energy;
            let lorentz = |x: f64| gamma / (x * x + gamma * gamma);
            let factor = omega * (lorentz(e - omega) - lorentz(e + omega)) / self.volume;
            for (out, strength) in out
                .iter_mut()
                .flatten()
                .zip(transition.strength.iter().flatten())
            {
                *out += factor * strength;
            }
        }
        out
    }
}

/// What one spin channel contributes.
struct Channel<'a> {
    /// `Ω_a(k)` including the sign of the field coupling.
    omega: &'a [Vec<Mat<c64>>],
    derivatives: &'a [super::dk_sternheimer::KDerivative],
    /// `C†F^{AES}C` per axis and `k`.
    atomic: Vec<Vec<Mat<c64>>>,
    occupied: usize,
    /// Electrons per band.
    filling: f64,
}

fn collect(
    channels: &[Channel<'_>],
    kpoints: &[[f64; 3]],
    volume: f64,
    hermiticity: f64,
) -> Result<QuantumMetric> {
    let weight = 1.0 / kpoints.len() as f64;
    let mut out = QuantumMetric {
        metric: [[0.0; 3]; 3],
        covariant: [[0.0; 3]; 3],
        spread: [[0.0; 3]; 3],
        points: Vec::with_capacity(kpoints.len()),
        electrons: 0.0,
        volume,
        direct_gap: f64::INFINITY,
        operator_hermiticity: hermiticity,
        transitions: Vec::new(),
    };
    for channel in channels {
        out.electrons += channel.filling * channel.occupied as f64;
    }
    for (index, &k) in kpoints.iter().enumerate() {
        let mut point = MetricAtK {
            k,
            metric: [[0.0; 3]; 3],
            curvature: [0.0; 3],
            gap: f64::INFINITY,
        };
        for channel in channels {
            let energies = &channel.derivatives[index].energies;
            for v in 0..channel.occupied {
                for c in channel.occupied..energies.len() {
                    let energy = energies[c] - energies[v];
                    point.gap = point.gap.min(energy);
                    let full: [c64; 3] = std::array::from_fn(|a| channel.omega[a][index][(c, v)]);
                    let bare: [c64; 3] =
                        std::array::from_fn(|a| full[a] - channel.atomic[a][index][(c, v)]);
                    let mut strength = [[0.0; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            strength[a][b] = channel.filling * (full[a].conj() * full[b]).re;
                            point.metric[a][b] += strength[a][b];
                            strength[a][b] *= weight;
                            out.covariant[a][b] +=
                                channel.filling * weight * (bare[a].conj() * bare[b]).re;
                        }
                        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                        point.curvature[a] -= 2.0 * channel.filling * (full[b].conj() * full[c]).im;
                    }
                    out.transitions.push(Transition { energy, strength });
                }
            }
        }
        if !(point.gap > SMALLEST_GAP) {
            return Err(GxtbError::InvalidInput(format!(
                "the quantum metric of the occupied bands needs an insulator; the direct gap at \
                 k = {k:?} is {:.3e} Eh",
                point.gap
            )));
        }
        out.direct_gap = out.direct_gap.min(point.gap);
        for (total, value) in out
            .metric
            .iter_mut()
            .flatten()
            .zip(point.metric.iter().flatten())
        {
            *total += weight * value;
        }
        out.points.push(point);
    }
    out.spread = out.metric.map(|row| row.map(|value| value / out.electrons));
    Ok(out)
}

/// `C†(k) F(k) C(k)` of the atomic-dipole channel, per axis and `k`.
fn atomic_elements(
    blocks: &[Vec<crate::matrix::Matrix>; 3],
    translations: &[[f64; 3]],
    derivatives: &[super::dk_sternheimer::KDerivative],
) -> Result<Vec<Vec<Mat<c64>>>> {
    blocks
        .iter()
        .map(|axis| {
            derivatives
                .iter()
                .map(|state| {
                    let operator = crate::periodic::complex::bloch_matrix(
                        axis,
                        translations,
                        state.k_cartesian,
                    )?;
                    super::dk_sternheimer::mo_project(&state.coefficients, &operator)
                })
                .collect()
        })
        .collect()
}

/// The quantum metric of a converged supercell state. `replication` is the
/// `k` grid; `shift` relabels the atoms' representative cells, which changes
/// nothing.
///
/// # Errors
/// A metal, smeared occupations, a cell the periodic field response refuses.
pub fn quantum_metric(
    generated: &mut GeneratedScfState,
    molecule: &Molecule,
    replication: [usize; 3],
    options: &GeneratedScfOptions,
    shift: Option<&RepresentativeShift>,
) -> Result<QuantumMetric> {
    if generated.electronic_state.alpha_density.is_some() {
        let stack =
            UnrestrictedFieldStack::prepare(generated, molecule, replication, options, shift)?;
        let channels = stack
            .channels
            .iter()
            .map(|channel| {
                Ok(Channel {
                    omega: &channel.operators.omega,
                    derivatives: &channel.derivatives,
                    atomic: atomic_elements(
                        &stack.aes_blocks,
                        &stack.cell_translations,
                        &channel.derivatives,
                    )?,
                    occupied: channel.occupied,
                    filling: 1.0,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let hermiticity = stack
            .channels
            .iter()
            .map(|channel| channel.operators.hermiticity)
            .fold(0.0, f64::max);
        return collect(
            &channels,
            stack.channels[0].working.kpoints(),
            stack.volume,
            hermiticity,
        );
    }
    let stack = FieldStack::prepare(generated, molecule, replication, options, shift)?;
    let channel = Channel {
        omega: &stack.operators.omega,
        derivatives: &stack.derivatives,
        atomic: atomic_elements(
            &stack.aes_blocks,
            &stack.cell_translations,
            &stack.derivatives,
        )?,
        occupied: stack.occupied,
        filling: 2.0,
    };
    collect(
        &[channel],
        stack.working.kpoints(),
        stack.volume,
        stack.operators.hermiticity,
    )
}

/// [`quantum_metric`] of a primitive cell with the lines the command line
/// prints.
#[derive(Clone, Debug)]
pub struct QuantumMetricReport {
    /// The metric.
    pub result: QuantumMetric,
    /// The `k` grid. The metric converges to its dense-grid limit in this.
    pub replication: [usize; 3],
    /// The lines of the report.
    pub messages: Vec<String>,
    /// Those of them that are warnings.
    pub warnings: Vec<String>,
}

/// Converge the supercell of `replication` and evaluate its quantum metric.
///
/// # Errors
/// Those of [`quantum_metric`], a molecule or a slab, and an SCF failure.
pub fn quantum_metric_report(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    replication: [usize; 3],
) -> Result<QuantumMetricReport> {
    let (supercell, mut state, options) = super::report::supercell_state(
        calculator,
        primitive,
        replication,
        scf_options,
        "the quantum metric",
    )?;
    let result = quantum_metric(&mut state, &supercell.molecule, replication, &options, None)?;
    let mut log = ReportLog::new();
    let line = |tensor: &[[f64; 3]; 3]| -> String {
        [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
            .map(|(a, b)| format!("{:>12.6}", tensor[a][b]))
            .concat()
    };
    log.say(String::new());
    log.say(format!(
        "Quantum metric of the occupied bands on a {}x{}x{} k grid, {} electrons per cell",
        replication[0], replication[1], replication[2], result.electrons
    ));
    log.say("                                xx          yy          zz          yz          xz          xy".to_string());
    log.say(format!("  metric (bohr^2)     {}", line(&result.metric)));
    log.say(format!("  without at. dipoles {}", line(&result.covariant)));
    log.say(format!("  spread per electron {}", line(&result.spread)));
    log.say(format!(
        "  int Re sigma/w dw   {}   (a.u., independent particles)",
        line(&result.conductivity_moment())
    ));
    log.say(format!(
        "  smallest direct gap {:.6} Eh, |Omega - Omega^H| {:.3e}",
        result.direct_gap, result.operator_hermiticity
    ));
    if !state.scc_converged {
        log.warn(format!(
            "WARNING [scf] the SCC fixed point was not reached in {} cycles",
            state.scc_cycles
        ));
    }
    let (messages, warnings) = log.into_parts();
    Ok(QuantumMetricReport {
        result,
        replication,
        messages,
        warnings,
    })
}
