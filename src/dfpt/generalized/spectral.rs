// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spectral density propagator for generalized DFPT one-particle sources.
//!
//! In an orthonormal eigenbasis, for H -> H + J V and exp(-i omega t),
//! delta rho_mn = (f_n-f_m) V_mn / [z-(epsilon_m-epsilon_n)].
//!
//! At a FINITE momentum transfer q the two indices live in different band
//! spaces -- row m at k+q, column n at k -- so the same expression reads
//! delta rho_mn(k+q,k) = [f_n(k)-f_m(k+q)] V_mn / [z-(epsilon_m(k+q)
//! -epsilon_n(k))]. `thermal_pair` / `integer_pair` build that propagator and
//! carry the q they were built for; `thermal` / `integer` are the q=0 case of
//! the same arithmetic, operand for operand.
//! The isothermal static limit uses the Fermi divided difference, including
//! degenerate pairs and diagonal occupations. It is NOT the omega -> 0 limit
//! of collisionless response. Matrices may be scalar, Pauli or Dirac spinor
//! eigenstate matrices; constructing a relativistic reference is the caller's
//! responsibility. A Nambu density needs additional particle-hole constraints
//! and double-counting conventions and is not supplied by this module.
//!
//! This is the bare propagator. `operator_action` exposes the interacting
//! equation (I - chi0 K) delta rho = chi0 V without choosing a solver or
//! differentiating the solver's iterations. Contact/diamagnetic terms in an
//! observable must be added by its source implementation.

use super::Frequency;
use crate::response::solver::FermiDiracSmearing;
use crate::{GxtbError, Result};
use faer::{Mat, c64};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleConstraint {
    FixedNumber,
    FixedChemicalPotential,
}

/// One side of a response matrix: the bands of a single crystal momentum.
///
/// The rows of `delta rho` live at `k+q` and the columns at `k`. At `q = 0`
/// those are the same space, which is why one spectrum sufficed for as long as
/// the adapter only did `q = 0`.
#[derive(Clone, Debug, PartialEq)]
struct BandSpace {
    energies: Vec<f64>,
    occupations: Vec<f64>,
}

impl BandSpace {
    fn len(&self) -> usize {
        self.energies.len()
    }
}

#[derive(Clone, Debug)]
pub struct SpectralPropagator {
    /// Rows: the bands at `k+q`.
    bra: BandSpace,
    /// Columns: the bands at `k`.
    ket: BandSpace,
    thermal: Option<FermiDiracSmearing>,
    /// The momentum transfer this propagator was built for, in FRACTIONAL
    /// reciprocal coordinates. `[0, 0, 0]` for the uniform constructors.
    transfer: [f64; 3],
    /// `q == 0` AND the two spaces equal. Decided by the CONTENT, not by which
    /// constructor was called, so a pair built at zero transfer behaves
    /// exactly like a uniform propagator.
    uniform: bool,
}

impl SpectralPropagator {
    /// Finite-temperature Fermi reference. Spinor states carry f_max=1;
    /// f_max=2 is for an explicitly spin-degenerate scalar reference.
    pub fn thermal(energies: Vec<f64>, kt: f64, mu: f64, f_max: f64) -> Result<Self> {
        validate_energies(&energies)?;
        let thermal = FermiDiracSmearing::new(kt, mu, f_max)?;
        let occupations = energies.iter().map(|&e| thermal.occupation(e)).collect();
        let space = BandSpace {
            energies,
            occupations,
        };
        Ok(Self {
            bra: space.clone(),
            ket: space,
            thermal: Some(thermal),
            transfer: [0.0; 3],
            uniform: true,
        })
    }

    /// Zero-temperature integer filling. Unequal occupations in a degenerate
    /// subspace are not differentiable and are refused by the static apply.
    pub fn integer(energies: Vec<f64>, occupations: Vec<f64>, f_max: f64) -> Result<Self> {
        validate_energies(&energies)?;
        validate_integer(&energies, &occupations, f_max)?;
        let space = BandSpace {
            energies,
            occupations,
        };
        Ok(Self {
            bra: space.clone(),
            ket: space,
            thermal: None,
            transfer: [0.0; 3],
            uniform: true,
        })
    }

    /// Finite-temperature response at a FINITE momentum transfer `q`.
    ///
    /// `bra_energies` are the bands at `k+q` (the rows of the response) and
    /// `ket_energies` the bands at `k` (its columns). The two spaces share one
    /// reservoir: the SAME `kt` and `mu`, because a single crystal cannot hold
    /// two chemical potentials. They may differ in length -- a caller that
    /// truncates the two k points to different band windows is describing a
    /// rectangular response, and the solver carries that shape through.
    ///
    /// The response at finite `q` is NOT Hermitian and is not made so here:
    /// `delta rho_{mn}(k+q, k)` and `delta rho_{nm}(k, k+q)` are elements of
    /// two different blocks, related by `q -> -q`, and symmetrizing them would
    /// average two different physical quantities.
    pub fn thermal_pair(
        bra_energies: Vec<f64>,
        ket_energies: Vec<f64>,
        kt: f64,
        mu: f64,
        f_max: f64,
        transfer: [f64; 3],
    ) -> Result<Self> {
        validate_energies(&bra_energies)?;
        validate_energies(&ket_energies)?;
        validate_transfer(&transfer)?;
        let thermal = FermiDiracSmearing::new(kt, mu, f_max)?;
        let bra = BandSpace {
            occupations: bra_energies
                .iter()
                .map(|&e| thermal.occupation(e))
                .collect(),
            energies: bra_energies,
        };
        let ket = BandSpace {
            occupations: ket_energies
                .iter()
                .map(|&e| thermal.occupation(e))
                .collect(),
            energies: ket_energies,
        };
        let uniform = zero_transfer(&transfer) && bra == ket;
        Ok(Self {
            bra,
            ket,
            thermal: Some(thermal),
            transfer,
            uniform,
        })
    }

    /// Integer-filling response at a FINITE momentum transfer `q`. The
    /// occupations of the two k points are supplied separately because a band
    /// that is filled at `k` may be empty at `k+q` -- which is exactly the
    /// pair that carries the finite-q response.
    pub fn integer_pair(
        bra_energies: Vec<f64>,
        bra_occupations: Vec<f64>,
        ket_energies: Vec<f64>,
        ket_occupations: Vec<f64>,
        f_max: f64,
        transfer: [f64; 3],
    ) -> Result<Self> {
        validate_energies(&bra_energies)?;
        validate_energies(&ket_energies)?;
        validate_transfer(&transfer)?;
        validate_integer(&bra_energies, &bra_occupations, f_max)?;
        validate_integer(&ket_energies, &ket_occupations, f_max)?;
        let bra = BandSpace {
            energies: bra_energies,
            occupations: bra_occupations,
        };
        let ket = BandSpace {
            energies: ket_energies,
            occupations: ket_occupations,
        };
        let uniform = zero_transfer(&transfer) && bra == ket;
        Ok(Self {
            bra,
            ket,
            thermal: None,
            transfer,
            uniform,
        })
    }

    /// Rows of the response: the number of bands at `k+q`.
    pub fn rows(&self) -> usize {
        self.bra.len()
    }

    /// Columns of the response: the number of bands at `k`.
    pub fn cols(&self) -> usize {
        self.ket.len()
    }

    /// The momentum transfer this propagator was built for, in fractional
    /// reciprocal coordinates. A caller assembling a hierarchy must match it.
    pub fn transfer(&self) -> [f64; 3] {
        self.transfer
    }

    /// `true` when the two band spaces coincide at zero transfer, which is the
    /// only case in which the particle-number correction is nonzero.
    pub fn is_uniform(&self) -> bool {
        self.uniform
    }

    /// Density response to an arbitrary complex MO source (including a
    /// non-Hermitian Fourier component). The number constraint is relevant
    /// only to equilibrium/static and Matsubara-zero-frequency responses.
    pub fn apply(
        &self,
        source: &Mat<c64>,
        frequency: Frequency,
        constraint: ParticleConstraint,
    ) -> Result<Mat<c64>> {
        self.validate_matrix(source)?;
        frequency.validate()?;
        if let Frequency::Matsubara { kt, .. } = frequency {
            if self.thermal.is_none_or(|s| s.kt() != kt) {
                return Err(error(
                    "Matsubara sources must use the reference temperature",
                ));
            }
        }
        let is_static = matches!(
            frequency,
            Frequency::Static | Frequency::Matsubara { index: 0, .. }
        );
        let z = frequency.complex_energy()?;
        let z = c64::new(z[0], z[1]);
        let mut out = Mat::zeros(self.rows(), self.cols());
        for m in 0..self.rows() {
            for n in 0..self.cols() {
                // Row m is a band at k+q, column n a band at k. At q = 0 the
                // two spaces are the same object and this is the old formula
                // operand for operand.
                let gap = self.bra.energies[m] - self.ket.energies[n];
                if !gap.is_finite() {
                    return Err(error("energy-gap overflow"));
                }
                let weight = if is_static {
                    let factor = match self.thermal {
                        Some(s) => -s.ratio(
                            self.bra.energies[m],
                            self.bra.occupations[m],
                            self.ket.energies[n],
                            self.ket.occupations[n],
                        ),
                        None if gap != 0.0 => {
                            (self.bra.occupations[m] - self.ket.occupations[n]) / gap
                        }
                        None if self.bra.occupations[m] == self.ket.occupations[n] => 0.0,
                        None => {
                            return Err(error(
                                "zero-temperature degeneracy straddles the occupied subspace",
                            ));
                        }
                    };
                    c64::new(factor, 0.0)
                } else {
                    let numerator = self.ket.occupations[n] - self.bra.occupations[m];
                    if numerator == 0.0 {
                        c64::new(0.0, 0.0)
                    } else {
                        c64::new(numerator, 0.0) / (z - c64::new(gap, 0.0))
                    }
                };
                out[(m, n)] = weight * source[(m, n)];
            }
        }
        // The number constraint shifts ONE chemical potential, which couples to
        // the q = 0 component of the density alone: at finite q the induced
        // density integrates to zero over the cell, so this term is
        // identically zero rather than merely small. It is therefore skipped
        // for a paired propagator BECAUSE it vanishes, and `uniform` is
        // decided by the content, so a pair built at zero transfer keeps it.
        if is_static
            && constraint == ParticleConstraint::FixedNumber
            && !self.uniform
            && zero_transfer(&self.transfer)
        {
            // q = 0 mod G with band spaces that are NOT equal. The skip below
            // rests on "the induced density at q != 0 integrates to zero over
            // the cell", which does not apply here; and the correction itself
            // sums over a DIAGONAL, which two different band spaces do not
            // share. Neither zero nor computable, so it is refused by name
            // rather than silently dropped (a review, finding 2).
            return Err(error(
                "a FixedNumber constraint at zero momentum transfer with UNEQUAL bra and ket \
                 band spaces: the chemical-potential correction is not zero (that argument \
                 needs q != 0) and has no diagonal to sum over (the two spaces differ). Supply \
                 the two k points with the same band window, or ask for \
                 FixedChemicalPotential and say so",
            ));
        }
        if is_static && constraint == ParticleConstraint::FixedNumber && self.uniform {
            if let Some(s) = self.thermal {
                let slopes: Vec<_> = self
                    .ket
                    .energies
                    .iter()
                    .map(|&e| s.diagonal_ratio(e))
                    .collect();
                let dos: f64 = slopes.iter().sum();
                if !dos.is_finite() {
                    return Err(error("thermal density-of-states overflow"));
                }
                if dos > 0.0 {
                    let dmu = (0..self.cols()).fold(c64::new(0.0, 0.0), |sum, n| {
                        sum + source[(n, n)] * (slopes[n] / dos)
                    });
                    for n in 0..self.cols() {
                        out[(n, n)] += dmu * slopes[n];
                    }
                }
            }
        }
        self.validate_matrix(&out)?;
        Ok(out)
    }

    /// Matrix-free action for a screened/self-consistent response. The kernel
    /// must be the derivative of the reference Hamiltonian in this SAME MO
    /// basis, including its spin and complex sectors. It is not inferred from
    /// a source label or approximated by a density difference.
    pub fn operator_action(
        &self,
        density: &Mat<c64>,
        frequency: Frequency,
        constraint: ParticleConstraint,
        kernel: &mut dyn FnMut(&Mat<c64>) -> Result<Mat<c64>>,
    ) -> Result<Mat<c64>> {
        self.validate_matrix(density)?;
        let induced = kernel(density)?;
        let response = self.apply(&induced, frequency, constraint)?;
        let mut out = density.clone();
        for m in 0..self.rows() {
            for n in 0..self.cols() {
                out[(m, n)] -= response[(m, n)];
            }
        }
        self.validate_matrix(&out)?;
        Ok(out)
    }

    pub(super) fn validate_matrix(&self, matrix: &Mat<c64>) -> Result<()> {
        if matrix.nrows() != self.rows() || matrix.ncols() != self.cols() {
            return Err(error(
                "MO matrix shape does not match the reference band pair",
            ));
        }
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                let v = matrix[(i, j)];
                if !v.re.is_finite() || !v.im.is_finite() {
                    return Err(error("non-finite response matrix"));
                }
            }
        }
        Ok(())
    }
}

/// Is this transfer a RECIPROCAL-LATTICE VECTOR, i.e. physically `q = 0`?
///
/// The transfer is a FRACTIONAL reciprocal coordinate, so an integer triple is
/// a reciprocal-lattice vector `G` and `eps(k+G) = eps(k)`: an Umklapp
/// transfer is the uniform response wearing a different label. Comparing
/// against `[0, 0, 0]` instead — which this module did until an audit measured
/// it — treats `q = G` as finite-q and drops the
/// particle-number correction, which silently answers a FixedNumber request in
/// the GRAND-CANONICAL ensemble. The `|c - c.round()| <= tol` idiom is the
/// crate's own (`phonon::dielectric`).
fn zero_transfer(transfer: &[f64; 3]) -> bool {
    transfer
        .iter()
        .all(|component| (component - component.round()).abs() <= Q_ZERO_TOLERANCE)
}

/// How close a fractional component must be to an integer to BE one. Sums of
/// source momenta are assembled by addition, so exact equality would fail on a
/// sum that is mathematically but not numerically integral.
const Q_ZERO_TOLERANCE: f64 = 1.0e-12;

/// A transfer is a fractional reciprocal coordinate: finite, and nothing more
/// is assumed. Commensurability with a mesh is the backend's business.
fn validate_transfer(transfer: &[f64; 3]) -> Result<()> {
    if transfer.iter().any(|v| !v.is_finite()) {
        Err(error("momentum transfer must be finite"))
    } else {
        Ok(())
    }
}

fn validate_integer(energies: &[f64], occupations: &[f64], f_max: f64) -> Result<()> {
    if !f_max.is_finite()
        || f_max <= 0.0
        || occupations.len() != energies.len()
        || occupations.iter().any(|&f| f != 0.0 && f != f_max)
    {
        return Err(error("invalid integer occupations"));
    }
    Ok(())
}

fn validate_energies(energies: &[f64]) -> Result<()> {
    if energies.is_empty() || energies.iter().any(|v| !v.is_finite()) {
        Err(error("reference spectrum must be nonempty and finite"))
    } else {
        Ok(())
    }
}

fn error(message: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("spectral response: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An UMKLAPP transfer is the uniform response, not a finite-q one.
    ///
    /// `q` is a FRACTIONAL reciprocal coordinate, so an integer triple is a
    /// reciprocal-lattice vector `G` with `eps(k+G) = eps(k)`. Before
    /// the propagator compared against `[0, 0, 0]` and so treated
    /// `q = G` as finite-q, dropping the particle-number correction: a
    /// `FixedNumber` request came back bit-identical to
    /// `FixedChemicalPotential`, which is a different ensemble. An audit
    /// measured the whole term missing (100% of it).
    #[test]
    fn an_umklapp_transfer_is_the_uniform_response() {
        let energies = vec![-0.42, -0.08, 0.11, 0.57];
        let source = Mat::from_fn(4, 4, |i, j| {
            c64::new(0.1 * (i as f64 + 1.0), -0.03 * (j as f64 + 2.0))
        });
        let uniform = SpectralPropagator::thermal(energies.clone(), 0.02, 0.0, 2.0).unwrap();
        for transfer in [[1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [3.0, 1.0, -1.0]] {
            let pair = SpectralPropagator::thermal_pair(
                energies.clone(),
                energies.clone(),
                0.02,
                0.0,
                2.0,
                transfer,
            )
            .expect("pair");
            assert!(
                pair.is_uniform(),
                "q = {transfer:?} is a reciprocal-lattice vector, so it IS the uniform response"
            );
            let a = uniform
                .apply(&source, Frequency::Static, ParticleConstraint::FixedNumber)
                .expect("uniform");
            let b = pair
                .apply(&source, Frequency::Static, ParticleConstraint::FixedNumber)
                .expect("pair");
            for m in 0..4 {
                for n in 0..4 {
                    assert_eq!(a[(m, n)].re.to_bits(), b[(m, n)].re.to_bits());
                    assert_eq!(a[(m, n)].im.to_bits(), b[(m, n)].im.to_bits());
                }
            }
        }
        // And the correction is NOT vacuous on this fixture: the two
        // constraints must differ, or the gate above would pass with the term
        // missing from both sides.
        let grand = uniform
            .apply(
                &source,
                Frequency::Static,
                ParticleConstraint::FixedChemicalPotential,
            )
            .expect("grand canonical");
        let canonical = uniform
            .apply(&source, Frequency::Static, ParticleConstraint::FixedNumber)
            .expect("canonical");
        let gap = (0..4)
            .map(|n| (canonical[(n, n)] - grand[(n, n)]).norm())
            .fold(0.0_f64, f64::max);
        eprintln!("particle-number correction on this fixture: {gap:.6e}");
        assert!(
            gap > 1.0e-3,
            "the two ensembles must differ here, or the bit-identity above proves nothing"
        );
    }

    /// `q = 0 mod G` with UNEQUAL band spaces refuses a FixedNumber request.
    ///
    /// The skip at finite `q` rests on "the induced density integrates to zero
    /// over the cell", which is false at `q = 0`; and the correction sums over
    /// a DIAGONAL, which two different band windows do not share. Neither zero
    /// nor computable, so it must be refused rather than dropped.
    #[test]
    fn zero_transfer_with_unequal_band_spaces_refuses_a_number_constraint() {
        let bra: Vec<f64> = vec![-0.42, -0.08, 0.11, 0.57];
        // One ulp apart: the old bitwise `bra == ket` test called this
        // "finite-q" and silently changed ensemble.
        let mut ket = bra.clone();
        ket[2] = f64::from_bits(ket[2].to_bits() + 1);
        let pair =
            SpectralPropagator::thermal_pair(bra, ket, 0.02, 0.0, 2.0, [0.0; 3]).expect("pair");
        assert!(!pair.is_uniform());
        let source = Mat::from_fn(4, 4, |_, _| c64::new(0.1, 0.0));
        let refused = pair.apply(&source, Frequency::Static, ParticleConstraint::FixedNumber);
        let Err(crate::GxtbError::InvalidInput(message)) = &refused else {
            panic!("must refuse, got {refused:?}");
        };
        assert!(
            message.contains("UNEQUAL bra and ket"),
            "the refusal must name what is unequal: {message}"
        );
        // The grand-canonical request is well posed and must still work.
        pair.apply(
            &source,
            Frequency::Static,
            ParticleConstraint::FixedChemicalPotential,
        )
        .expect("FixedChemicalPotential is well posed here");
    }

    /// The q = 0 pair must BE the uniform propagator, not merely agree with it.
    ///
    /// `f64` addition and division are not associative and `ratio` is a
    /// branchy divided difference, so "the same formula" is not evidence: the
    /// only check that catches a reordered operand is bit equality.
    #[test]
    fn a_zero_transfer_pair_reproduces_the_uniform_propagator_bit_for_bit() {
        let energies = vec![-0.42, -0.08, 0.11, 0.57];
        let source = Mat::from_fn(4, 4, |i, j| {
            c64::new(0.1 * (i as f64 + 1.0), -0.03 * (j as f64 + 2.0))
        });
        for constraint in [
            ParticleConstraint::FixedNumber,
            ParticleConstraint::FixedChemicalPotential,
        ] {
            for frequency in [
                Frequency::Static,
                Frequency::Retarded {
                    omega: 0.3,
                    eta: 0.01,
                },
            ] {
                let uniform =
                    SpectralPropagator::thermal(energies.clone(), 0.02, 0.0, 2.0).expect("uniform");
                let paired = SpectralPropagator::thermal_pair(
                    energies.clone(),
                    energies.clone(),
                    0.02,
                    0.0,
                    2.0,
                    [0.0; 3],
                )
                .expect("paired");
                assert!(paired.is_uniform(), "a zero-transfer equal pair IS uniform");
                let a = uniform
                    .apply(&source, frequency, constraint)
                    .expect("uniform");
                let b = paired
                    .apply(&source, frequency, constraint)
                    .expect("paired");
                for m in 0..4 {
                    for n in 0..4 {
                        assert_eq!(
                            a[(m, n)].re.to_bits(),
                            b[(m, n)].re.to_bits(),
                            "re({m},{n}) moved"
                        );
                        assert_eq!(
                            a[(m, n)].im.to_bits(),
                            b[(m, n)].im.to_bits(),
                            "im({m},{n}) moved"
                        );
                    }
                }
            }
        }
    }

    /// The finite-q static response of a one-dimensional tight-binding chain,
    /// against the Lindhard sum written out independently in this test.
    ///
    /// `epsilon(k) = -2 t cos k`, half filling, one band, so each k contributes
    /// a 1x1 block and `chi_0(q) = (1/N) sum_k [f(k) - f(k+q)] /
    /// [epsilon(k+q) - epsilon(k)]`. The propagator is asked for exactly those
    /// blocks; the reference sum is built from the band structure alone.
    #[test]
    fn the_finite_q_chain_response_matches_the_lindhard_sum() {
        let t = 0.25_f64;
        let kt = 0.01_f64;
        let mu = 0.0_f64;
        let points = 64usize;
        let band = |k: f64| -2.0 * t * k.cos();
        let fermi = |e: f64| 1.0 / (1.0 + ((e - mu) / kt).exp());
        for fraction in [0.125_f64, 0.25, 0.5] {
            let q = 2.0 * std::f64::consts::PI * fraction;
            let mut mine = 0.0_f64;
            let mut reference = 0.0_f64;
            for index in 0..points {
                let k = 2.0 * std::f64::consts::PI * index as f64 / points as f64;
                let (ek, ekq) = (band(k), band(k + q));
                let propagator = SpectralPropagator::thermal_pair(
                    vec![ekq],
                    vec![ek],
                    kt,
                    mu,
                    1.0,
                    [fraction, 0.0, 0.0],
                )
                .expect("pair");
                assert!(!propagator.is_uniform(), "a finite transfer is not uniform");
                let unit = Mat::from_fn(1, 1, |_, _| c64::new(1.0, 0.0));
                let response = propagator
                    .apply(&unit, Frequency::Static, ParticleConstraint::FixedNumber)
                    .expect("apply");
                mine += response[(0, 0)].re / points as f64;
                // (f_bra - f_ket) / (e_bra - e_ket): the divided difference of
                // the OCCUPATION over the BAND ENERGY, written out here from
                // the band structure alone. Its sign is the physics — for an
                // occupied k and an empty k+q it is (0-1)/(+gap) < 0, which is
                // why a metal's static density response is negative — and the
                // first draft of this gate had it inverted, which is exactly
                // what a hand-written reference is for.
                let gap = ekq - ek;
                reference += if gap.abs() > 1.0e-12 {
                    (fermi(ekq) - fermi(ek)) / gap / points as f64
                } else {
                    let x = (ek - mu) / kt;
                    -(1.0 / kt) * x.exp() / (1.0 + x.exp()).powi(2) / points as f64
                };
            }
            let error = (mine - reference).abs() / reference.abs().max(1.0e-30);
            eprintln!(
                "chain chi0(q = {fraction} x 2pi): propagator {mine:.12e}, Lindhard sum \
                 {reference:.12e}, relative {error:.3e}"
            );
            assert!(
                error < 1.0e-12,
                "finite-q response disagrees with the Lindhard sum: {error:.3e}"
            );
            assert!(
                mine < 0.0,
                "the static density response of a metal is negative, got {mine:.6e}"
            );
        }
    }

    /// A finite-q response is NOT Hermitian, and nothing here makes it so.
    ///
    /// `delta rho_{mn}(k+q, k)` and `delta rho_{nm}(k+q, k)` are built from
    /// different band pairs; only at q = 0 with a Hermitian source do they
    /// conjugate into each other. Asserted rather than symmetrized.
    #[test]
    fn a_finite_q_response_is_not_hermitian() {
        let propagator = SpectralPropagator::thermal_pair(
            vec![-0.30, 0.20],
            vec![-0.45, 0.05],
            0.02,
            0.0,
            1.0,
            [0.5, 0.0, 0.0],
        )
        .expect("pair");
        let hermitian_source = Mat::from_fn(2, 2, |i, j| {
            if i == j {
                c64::new(0.2, 0.0)
            } else if i < j {
                c64::new(0.1, 0.05)
            } else {
                c64::new(0.1, -0.05)
            }
        });
        let out = propagator
            .apply(
                &hermitian_source,
                Frequency::Static,
                ParticleConstraint::FixedNumber,
            )
            .expect("apply");
        let asymmetry = (out[(0, 1)] - out[(1, 0)].conj()).norm();
        eprintln!("finite-q anti-Hermitian part: {asymmetry:.6e}");
        assert!(
            asymmetry > 1.0e-6,
            "a finite-q response came back Hermitian ({asymmetry:.3e}): the two off-diagonal \
             elements were built from the same band pair, which they are not"
        );
    }

    /// Rectangular band windows survive the propagator.
    #[test]
    fn the_two_k_points_may_carry_different_band_counts() {
        let propagator = SpectralPropagator::integer_pair(
            vec![-0.4, 0.1, 0.6],
            vec![1.0, 0.0, 0.0],
            vec![-0.5, 0.2],
            vec![1.0, 0.0],
            1.0,
            [0.25, 0.0, 0.0],
        )
        .expect("pair");
        assert_eq!(propagator.rows(), 3);
        assert_eq!(propagator.cols(), 2);
        let source = Mat::from_fn(3, 2, |_, _| c64::new(0.1, 0.0));
        let out = propagator
            .apply(&source, Frequency::Static, ParticleConstraint::FixedNumber)
            .expect("apply");
        assert_eq!(out.nrows(), 3);
        assert_eq!(out.ncols(), 2);
        // A square source is the wrong shape for this pair and must be refused.
        assert!(
            propagator
                .apply(
                    &Mat::zeros(3, 3),
                    Frequency::Static,
                    ParticleConstraint::FixedNumber
                )
                .is_err()
        );
    }

    #[test]
    fn incompatible_references_and_invalid_sources_are_refused() {
        let v = Mat::from_fn(2, 2, |_, _| c64::new(1.0, 0.0));
        let p = SpectralPropagator::integer(vec![0.0, 0.0], vec![1.0, 0.0], 1.0).unwrap();
        assert!(
            p.apply(&v, Frequency::Static, ParticleConstraint::FixedNumber)
                .is_err()
        );
        assert!(
            p.apply(
                &v,
                Frequency::Matsubara { index: 1, kt: 0.01 },
                ParticleConstraint::FixedNumber
            )
            .is_err()
        );
        let p = SpectralPropagator::thermal(vec![-0.1, 0.1], 0.02, 0.0, 1.0).unwrap();
        assert!(
            p.apply(
                &v,
                Frequency::Matsubara { index: 1, kt: 0.01 },
                ParticleConstraint::FixedNumber
            )
            .is_err()
        );
        assert!(
            p.apply(
                &Mat::zeros(1, 1),
                Frequency::Static,
                ParticleConstraint::FixedNumber
            )
            .is_err()
        );
    }

    #[test]
    fn two_level_retarded_poles_and_imaginary_axis_agree() {
        let p = SpectralPropagator::thermal(vec![-0.5, 0.5], 0.01, 0.0, 1.0).unwrap();
        let v = Mat::from_fn(2, 2, |i, j| c64::new(if i != j { 1.0 } else { 0.0 }, 0.0));
        let z = c64::new(0.3, 0.02);
        let rho = p
            .apply(
                &v,
                Frequency::Retarded {
                    omega: z.re,
                    eta: z.im,
                },
                ParticleConstraint::FixedNumber,
            )
            .unwrap();
        let chi = rho[(0, 1)] + rho[(1, 0)];
        let expected = c64::new(2.0, 0.0) / (z * z - c64::new(1.0, 0.0));
        assert!((chi - expected).norm() < 1e-13);
        assert!(chi.im < 0.0); // H'=+J V; susceptibility, not -d^2E/dF^2.
        let mats = p
            .apply(
                &v,
                Frequency::Matsubara { index: 2, kt: 0.01 },
                ParticleConstraint::FixedNumber,
            )
            .unwrap();
        let ret = p
            .apply(
                &v,
                Frequency::Retarded {
                    omega: 0.0,
                    eta: std::f64::consts::TAU * 2.0 * 0.01,
                },
                ParticleConstraint::FixedNumber,
            )
            .unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((mats[(i, j)] - ret[(i, j)]).norm() < 1e-14);
            }
        }
    }

    #[test]
    fn equilibrium_degeneracy_and_collisionless_limit_are_distinct() {
        let p = SpectralPropagator::thermal(vec![0.0, 0.0], 0.1, 0.0, 1.0).unwrap();
        let v = Mat::from_fn(2, 2, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0));
        let canonical = p
            .apply(&v, Frequency::Static, ParticleConstraint::FixedNumber)
            .unwrap();
        let grand = p
            .apply(
                &v,
                Frequency::Static,
                ParticleConstraint::FixedChemicalPotential,
            )
            .unwrap();
        let dynamic = p
            .apply(
                &v,
                Frequency::Retarded {
                    omega: 0.0,
                    eta: 1e-9,
                },
                ParticleConstraint::FixedChemicalPotential,
            )
            .unwrap();
        assert_eq!(canonical[(0, 0)], c64::new(0.0, 0.0));
        assert_eq!(grand[(0, 0)], c64::new(-2.5, 0.0));
        assert_eq!(dynamic[(0, 0)], c64::new(0.0, 0.0));
        let transverse = Mat::from_fn(2, 2, |i, j| {
            c64::new(
                0.0,
                if i == j {
                    0.0
                } else if i < j {
                    -1.0
                } else {
                    1.0
                },
            )
        });
        let spin = p
            .apply(
                &transverse,
                Frequency::Static,
                ParticleConstraint::FixedNumber,
            )
            .unwrap();
        assert_eq!(spin[(0, 1)], c64::new(0.0, 2.5));
        assert_eq!(spin[(1, 0)], c64::new(0.0, -2.5));
    }

    #[test]
    fn static_divided_difference_matches_a_rotated_thermal_density() {
        // H(t)=R(t) diag(e) R(t)^T: differentiate its density independently
        // of the response implementation, at a partially occupied reference.
        let energies = vec![-0.04, 0.07];
        let p = SpectralPropagator::thermal(energies.clone(), 0.03, 0.005, 1.0).unwrap();
        let v = Mat::from_fn(2, 2, |i, j| {
            c64::new(
                if i != j {
                    energies[0] - energies[1]
                } else {
                    0.0
                },
                0.0,
            )
        });
        let rho = p
            .apply(
                &v,
                Frequency::Static,
                ParticleConstraint::FixedChemicalPotential,
            )
            .unwrap();
        let f = FermiDiracSmearing::new(0.03, 0.005, 1.0).unwrap();
        let rotated_offdiagonal =
            |t: f64| t.sin() * t.cos() * (f.occupation(energies[0]) - f.occupation(energies[1]));
        let h = 1e-5;
        let fd = (rotated_offdiagonal(h) - rotated_offdiagonal(-h)) / (2.0 * h);
        assert!((rho[(0, 1)].re - fd).abs() < 1e-10);
        assert!((rho[(1, 0)].re - fd).abs() < 1e-10);
    }

    #[test]
    fn screened_operator_matches_a_solvable_two_level_model() {
        let p = SpectralPropagator::integer(vec![-0.5, 0.5], vec![1.0, 0.0], 1.0).unwrap();
        let v = Mat::from_fn(2, 2, |i, j| c64::new(if i != j { 1.0 } else { 0.0 }, 0.0));
        let rho = Mat::from_fn(2, 2, |i, j| {
            c64::new(if i != j { -1.0 / 1.3 } else { 0.0 }, 0.0)
        });
        let mut kernel = |d: &Mat<c64>| Ok(Mat::from_fn(2, 2, |i, j| d[(i, j)] * 0.3));
        let lhs = p
            .operator_action(
                &rho,
                Frequency::Static,
                ParticleConstraint::FixedNumber,
                &mut kernel,
            )
            .unwrap();
        let rhs = p
            .apply(&v, Frequency::Static, ParticleConstraint::FixedNumber)
            .unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((lhs[(i, j)] - rhs[(i, j)]).norm() < 1e-14);
            }
        }
    }
}
