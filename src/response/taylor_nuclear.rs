// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Arbitrary-order response NUCLEAR directions (design §4b): the geometry-aware Taylor source of
//! the arbitrary-order CPSCF recursion of [`mod@crate::response::taylor_response`].
//!
//! For a uniform field the SCC Fock functional does not depend on the
//! perturbation parameter itself, so the recursion splits `F(λ)` into a
//! frozen part and the fixed-geometry density functional
//! ([`crate::response::taylor_fock::TaylorFunctional`]). Along a nuclear
//! pattern `R(t) = R₀ + t·p` every SCC kernel moves with the geometry, and the
//! split is replaced by ONE object: the Fock, the metric and the energy of
//! the mixed `(t, P)` Jet,
//!
//! ```text
//!   F(t) = F[P(t); R(t)] = Σ_k t^k F_k,   P(t) = Σ_k t^k P_k,
//!   S(t) = Σ_k t^k S_k,                    E(t) = E[P(t); R(t)] = Σ_k t^k E_k,
//! ```
//!
//! evaluated by the const-generic frozen-kernel engine
//! ([`FrozenKernelJet::fock_taylor_along`]: every channel on `Jet<1, 4, 5>`
//! over the Route-A seed of the pattern, the operator terms `H0`, ACP and
//! the H0 anisotropy in the same Jets) and by the density-Jet frozen
//! functional (`FrozenContext::on_seed_with_density` on the same seed,
//! with the Pulay sector `−Tr[W S(t)]` EXCLUDED: the density is exactly
//! normalized order by order through `U_{k,oo}`, so the constraint term of
//! the Lagrangian vanishes and the energy is the functional itself).
//!
//! The order-`k` equation keeps its form. With `P_0 … P_{k−1}` complete and
//! `P_k^known` (`U_{k,vo} := 0`),
//!
//! ```text
//!   F_k^known = [ F[P^known(t); R(t)] ]_k      replaces   F_frozen,k + K[P_k^known] + N_k,
//!   F_k       = F_k^known + K[P_k − P_k^known]   after the solve,
//! ```
//!
//! where `K` is the base kernel (the geometry derivatives of `K` enter only
//! through the lower coefficients, which the engine carries), and `E_k` is
//! read off the functional on the COMPLETE coefficients. One engine and one
//! functional evaluation per order; the seed is built once and shared.
//!
//! The uniform electric field may move along the same line,
//! `F(t) = F₀ + t·f`. Its operator `−F·μ[P; R]` is linear in the density and
//! moves with the geometry, so it enters the Fock and the energy of the same
//! Jet, and polarizing lines through both variables yields every mixed
//! nuclear and field derivative.
//!
//! What is measured (the tests of this module, distorted water, tight SCF):
//! order 1 against the production gradient and the geometry density response
//! `dP/dR`, order 2 against the analytic Hessian, order 3 against the
//! analytic (2n+1) cubic force constants and order 4 against the analytic
//! (2n+2) quartic force constants — design §4b (iii): the 2n+1 / 2n+2 theorems
//! themselves as numerical gates, the direct Taylor recursion on one side and
//! the stationary assemblies on the other.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::Jet;
use crate::jet::builder::{CartesianOverlapSeed, Direction, JetDirections};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::kernel_jet::{FockTaylor, FrozenKernelJet, SpinFockTaylor, field_along_line};
use crate::response::strain_frozen::{FrozenContext, FrozenEnergy};

/// The single-direction working Jet of the nuclear source (`Jet<1, 4, 5>`:
/// the coefficient position of `t^k` is `k`).
type Line = Jet<1, 4, 5>;

/// The pattern-direction Taylor source: one nuclear pattern, one order.
pub(crate) struct NuclearTaylorSource<'a> {
    calculator: &'a GxtbCalculator,
    molecule: &'a Molecule,
    options: &'a GeneratedScfOptions,
    pattern: Vec<[f64; 3]>,
    /// `dF/dt` of the uniform field along the same line.
    field: [f64; 3],
    order: usize,
    /// The Jet matrix builder seed, built once and cloned into every engine.
    seed: CartesianOverlapSeed,
    /// `S_k`, Taylor-normalized, `k = 0..=order`.
    overlap: Vec<Matrix>,
}

impl<'a> NuclearTaylorSource<'a> {
    fn prepare(
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        options: &'a GeneratedScfOptions,
        pattern: &[[f64; 3]],
        field: [f64; 3],
        order: usize,
    ) -> Result<Self> {
        if pattern.len() != molecule.len() || pattern.iter().flatten().chain(&field).any(|x| !x.is_finite()) {
            return Err(GxtbError::InvalidInput(
                "nuclear Taylor response requires one finite displacement vector per atom".into(),
            ));
        }
        Ok(Self {
            calculator,
            molecule,
            options,
            pattern: pattern.to_vec(),
            field,
            order,
            seed: CartesianOverlapSeed::build(calculator.parameters(), molecule, options)?,
            overlap: Vec::new(),
        })
    }

    /// Build the source over a converged closed-shell molecular state: the
    /// seed, and the metric coefficients `S_k` from a first engine
    /// evaluation on the converged density alone — whose `F_0` must be the
    /// state's Fock (checked to `1e-11` of its scale: the engine rebuilds
    /// every channel on the Jet, and a channel drift here would be a wrong
    /// Fock at every order).
    ///
    /// # Errors
    /// The engine's typed refusals (a cell, an open shell, solvation, NN
    /// shifts, a finite external field), a pattern of the wrong length, an
    /// order outside `1..=4`, a missing converged density or Fock, or a
    /// rebuilt `F_0` that is not the state's Fock.
    pub(crate) fn new(
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        options: &'a GeneratedScfOptions,
        generated: &GeneratedScfState,
        pattern: &[[f64; 3]],
        field: [f64; 3],
        order: usize,
    ) -> Result<Self> {
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .ok_or_else(|| missing("converged density"))?;
        let fock = generated
            .electronic_state
            .fock
            .as_ref()
            .ok_or_else(|| missing("converged Fock"))?;
        let mut this = Self::prepare(calculator, molecule, options, pattern, field, order)?;
        let taylor = this.fock_taylor_full(generated, std::slice::from_ref(density))?;
        let scale = fock.max_abs().max(f64::MIN_POSITIVE);
        let mut worst = 0.0_f64;
        for i in 0..fock.nrows() {
            for j in 0..fock.ncols() {
                worst = worst.max((taylor.fock[0][(i, j)] - fock[(i, j)]).abs());
            }
        }
        if !(worst <= 1.0e-11 * scale) {
            return Err(GxtbError::InvalidInput(format!(
                "arbitrary-order response nuclear source: the frozen-kernel Jet's F_0 differs from the converged \
                 Fock by {worst:.3e} (scale {scale:.3e}); a channel of the engine does not \
                 reproduce the production Fock on this state"
            )));
        }
        this.overlap = taylor.overlap;
        Ok(this)
    }

    pub(super) fn new_unrestricted(
        calculator: &'a GxtbCalculator,
        molecule: &'a Molecule,
        options: &'a GeneratedScfOptions,
        generated: &GeneratedScfState,
        pattern: &[[f64; 3]],
        field: [f64; 3],
        order: usize,
        density: &[Matrix; 2],
    ) -> Result<Self> {
        let mut source = Self::prepare(calculator, molecule, options, pattern, field, order)?;
        let rebuilt = source.spin_fock_taylor_full(generated, std::slice::from_ref(density))?;
        let state = &generated.electronic_state;
        let reference_focks = [
            state.alpha_fock.as_ref().ok_or_else(|| missing("alpha Fock"))?,
            state.beta_fock.as_ref().ok_or_else(|| missing("beta Fock"))?,
        ];
        for ((spin, reference), calculated) in ["alpha", "beta"]
            .into_iter()
            .zip(reference_focks)
            .zip(&rebuilt.fock[0])
        {
            let difference = reference.data().iter().zip(calculated.data())
                .map(|(reference, value)| (reference - value).abs()).fold(0.0, f64::max);
            let scale = reference.max_abs().max(f64::MIN_POSITIVE);
            if !(difference <= 1e-11 * scale) {
                return Err(GxtbError::InvalidInput(format!(
                    "open-shell nuclear Taylor response: the rebuilt {spin} Fock differs from the SCF Fock by {difference:.3e} (scale {scale:.3e})"
                )));
            }
        }
        source.overlap = rebuilt.overlap;
        Ok(source)
    }

    /// `S_k` (AO, Taylor-normalized), `k = 0..=order`.
    pub(crate) fn overlap(&self, k: usize) -> Option<&Matrix> {
        self.overlap.get(k)
    }

    pub(super) fn overlap_coefficients(&self) -> &[Matrix] {
        &self.overlap
    }

    /// An engine over `generated` with the shared seed installed.
    fn engine<'g>(
        &'g self,
        generated: &'g GeneratedScfState,
        density: &'g Matrix,
    ) -> FrozenKernelJet<'g> {
        FrozenKernelJet::new(
            self.calculator,
            self.molecule,
            self.options,
            generated,
            density,
        )
        .with_seed(&self.seed)
        .with_field_line(self.field)
    }

    fn fock_taylor_full(
        &self,
        generated: &GeneratedScfState,
        densities: &[Matrix],
    ) -> Result<FockTaylor> {
        self.engine(generated, &densities[0]).fock_taylor_along(
            &self.pattern,
            self.order,
            densities,
        )
    }

    /// `F_k` (AO, Taylor-normalized), `k = 0..=order`, of `F[P(t); R(t)]`
    /// with `P(t) = Σ_k t^k densities[k]` (the list may stop early; the
    /// missing coefficients are zero).
    ///
    /// # Errors
    /// The engine's refusals; `densities[0]` not the converged density.
    pub(crate) fn fock_taylor(
        &self,
        generated: &GeneratedScfState,
        densities: &[Matrix],
    ) -> Result<Vec<Matrix>> {
        Ok(self.fock_taylor_full(generated, densities)?.fock)
    }

    fn spin_fock_taylor_full(
        &self,
        generated: &GeneratedScfState,
        densities: &[[Matrix; 2]],
    ) -> Result<SpinFockTaylor> {
        let total = generated.electronic_state.density.as_ref()
            .ok_or_else(|| missing("total open-shell density"))?;
        self.engine(generated, total).spin_fock_taylor_along(&self.pattern, self.order, densities)
    }

    pub(super) fn spin_fock_taylor(
        &self,
        generated: &GeneratedScfState,
        densities: &[[Matrix; 2]],
    ) -> Result<Vec<[Matrix; 2]>> {
        Ok(self.spin_fock_taylor_full(generated, densities)?.fock)
    }

    pub(super) fn spin_energy_taylor(
        &self,
        generated: &GeneratedScfState,
        densities: &[[Matrix; 2]],
    ) -> Result<Vec<f64>> {
        let base = generated.electronic_state.density.as_ref()
            .ok_or_else(|| missing("total open-shell density"))?;
        let context = FrozenContext::gather(
            self.calculator, self.molecule, self.options, generated, base,
        )?;
        let dirs =
            JetDirections::new(vec![Direction::Cartesian(self.pattern.clone())], self.order)?;
        let mut geometry = context.seed().seed_route_a::<1, 4, 5>(&dirs)?;
        geometry.field = field_along_line(self.field);
        let alpha = density_polynomial(base.nrows(), densities.iter().map(|pair| &pair[0]));
        let beta = density_polynomial(base.nrows(), densities.iter().map(|pair| &pair[1]));
        let frozen = context.on_seed_with_spin_densities(&geometry, &alpha, &beta)?;
        Ok(energy_coefficients(frozen, self.order))
    }

    /// `E_k` (Taylor-normalized), `k = 0..=order`, of `E[P(t); R(t)]` with
    /// `P(t) = Σ_k t^k densities[k]` — the density-Jet frozen functional on
    /// the Route-A seed of the pattern, every sector but the Pulay one
    /// (`E_0` is the converged energy's functional value).
    ///
    /// # Errors
    /// The functional's refusals (an open shell here would carry per-spin
    /// densities; solvation; a non-unified exchange), a shape mismatch.
    pub(crate) fn energy_taylor(
        &self,
        generated: &GeneratedScfState,
        densities: &[Matrix],
    ) -> Result<Vec<f64>> {
        let base = densities
            .first()
            .ok_or_else(|| missing("the density coefficient list"))?;
        let context = FrozenContext::gather(
            self.calculator,
            self.molecule,
            self.options,
            generated,
            base,
        )?;
        let dirs =
            JetDirections::new(vec![Direction::Cartesian(self.pattern.clone())], self.order)?;
        let mut geometry = context.seed().seed_route_a::<1, 4, 5>(&dirs)?;
        geometry.field = field_along_line(self.field);
        let nao = base.nrows();
        for (k, m) in densities.iter().enumerate() {
            if m.nrows() != nao || m.ncols() != nao || k > self.order {
                return Err(GxtbError::InvalidInput(format!(
                    "arbitrary-order response nuclear source: density coefficient {k} is {}x{} (need {nao}x{nao}, \
                     at most order {})",
                    m.nrows(),
                    m.ncols(),
                    self.order
                )));
            }
        }
        let density = density_polynomial(nao, densities.iter());
        let frozen = context.on_seed_with_density(&geometry, &density)?;
        Ok(energy_coefficients(frozen, self.order))
    }
}

fn density_polynomial<'a>(nao: usize, densities: impl Iterator<Item = &'a Matrix> + Clone) -> Vec<Vec<Line>> {
    (0..nao).map(|i| {
        (0..nao).map(|j| {
            let mut coefficients = [0.0; 5];
            for (value, density) in coefficients.iter_mut().zip(densities.clone()) {
                *value = density[(i, j)];
            }
            Line::from_taylor(coefficients)
        }).collect()
    }).collect()
}

fn energy_coefficients(frozen: FrozenEnergy<Line>, order: usize) -> Vec<f64> {
    let pulay = frozen.sectors.iter().find(|sector| sector.name == "overlap.pulay")
        .map(|sector| sector.energy).unwrap_or_else(|| Line::constant(0.0));
    let energy = frozen.total - pulay;
    energy.taylor_coefficients()[..=order].to_vec()
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "arbitrary-order response nuclear source: {what} is missing"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::analytic_hessian;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::response::assembly_2np1::AssemblyOptions;
    use crate::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants};
    use crate::response::geometry_density::density_geometry_derivatives;
    use crate::response::perturbation::PerturbationId;
    use crate::response::quartic_force::{
        AnalyticQuarticOptions, analytic_quartic_force_constants_along,
    };
    use crate::response::taylor_response::{
        TaylorResponseOptions, taylor_response, taylor_response_along_pattern,
    };

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    /// Distorted water (bohr): no symmetry.
    fn distorted_water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.214, 1.611, 1.052],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.148, -1.372, 1.219],
                },
            ],
            0,
        )
        .expect("distorted water")
    }

    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-12);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-10);
        options.scf.residual_tolerance = options.scf.residual_tolerance.min(1.0e-10);
        options
    }

    /// A fixed pattern with no symmetry and O(1) entries (bohr per unit of
    /// the Jet variable).
    fn pattern() -> Vec<[f64; 3]> {
        vec![
            [0.31, -0.22, 0.47],
            [-0.13, 0.41, 0.19],
            [0.58, 0.12, -0.35],
        ]
    }

    fn contract1(pattern: &[[f64; 3]], v: &[[f64; 3]]) -> f64 {
        pattern
            .iter()
            .zip(v.iter())
            .map(|(p, g)| p[0] * g[0] + p[1] * g[1] + p[2] * g[2])
            .sum()
    }

    fn flat(pattern: &[[f64; 3]]) -> Vec<f64> {
        pattern.iter().flat_map(|p| p.iter().copied()).collect()
    }

    /// Orders 1 and 2: `∂E/∂t` is the production gradient along the
    /// pattern, `∂P/∂t` the geometry density response along it, and
    /// `∂²E/∂t²` the analytic Hessian's quadratic form — three independent
    /// production routes, none of them Taylor-mode.
    #[test]
    fn nuclear_taylor_orders_one_and_two_are_the_gradient_the_density_response_and_the_hessian() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = tight_options();
        let pattern = pattern();
        let response = taylor_response_along_pattern(
            &calculator,
            &molecule,
            &options,
            &pattern,
            2,
            &TaylorResponseOptions::default(),
        )
        .expect("arbitrary-order response along a nuclear pattern");
        assert!(response.converged, "{:?}", response.warnings);
        assert_eq!(response.solve_count, 2);
        let assembly = AssemblyOptions::default();

        // Order 1: the gradient.
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let result = calculator
            .calculate(&molecule, &generated.electronic_state)
            .expect("gradient");
        let gradient = contract1(&pattern, &result.gradient);
        let e1 = response.energy_derivative(&[1], &assembly).expect("E1");
        let defect1 = response.orders[1].stationarity_defect.abs();
        eprintln!(
            "arbitrary-order response nuclear order 1: dE/dt {e1:+.12e} vs the gradient {gradient:+.12e} \
             (|Δ| {:.3e}); stationarity defect {defect1:.3e}",
            (e1 - gradient).abs()
        );
        assert!(
            gradient.abs() > 1.0e-3,
            "vacuous gradient along the pattern"
        );
        assert!((e1 - gradient).abs() <= 1.0e-9 * gradient.abs());
        assert!(defect1 <= 1.0e-9 * gradient.abs());

        // Order 1: the density response.
        let columns =
            density_geometry_derivatives(&calculator, &molecule, &options).expect("dP/dR");
        let nao = columns[0].nrows();
        let weights = flat(&pattern);
        let mut reference = Matrix::zeros(nao, nao);
        for (column, weight) in columns.iter().zip(weights.iter()) {
            reference.add_scaled_assign(column, *weight).expect("shape");
        }
        let p1 = response.density_derivative(&[1]).expect("P1");
        let scale = reference.max_abs();
        let mut worst = 0.0_f64;
        for i in 0..nao {
            for j in 0..nao {
                worst = worst.max((p1[(i, j)] - reference[(i, j)]).abs());
            }
        }
        eprintln!(
            "arbitrary-order response nuclear order 1: dP/dt vs the geometry density response {worst:.3e} on scale {scale:.3e}"
        );
        assert!(scale > 1.0e-3);
        assert!(worst <= 1.0e-8 * scale);

        // Order 2: the Hessian.
        let hessian = analytic_hessian(&calculator, &molecule, &options).expect("Hessian");
        let mut quadratic = 0.0;
        for (a, wa) in weights.iter().enumerate() {
            for (b, wb) in weights.iter().enumerate() {
                quadratic += wa * hessian[(a, b)] * wb;
            }
        }
        let e2 = response.energy_derivative(&[2], &assembly).expect("E2");
        eprintln!(
            "arbitrary-order response nuclear order 2: d²E/dt² {e2:+.12e} vs pᵀHp {quadratic:+.12e} (|Δ| {:.3e}); \
             stationarity defect {:.3e}, normalization energy {:+.6e}",
            (e2 - quadratic).abs(),
            response.orders[2].stationarity_defect,
            response.orders[2].normalization_energy
        );
        assert!(quadratic.abs() > 1.0e-2);
        assert!((e2 - quadratic).abs() <= 1.0e-8 * quadratic.abs());
    }

    /// Order 3 against the 2n+1 cubic force constants: the direct Taylor
    /// recursion (U to third order) and the stationary 2n+1 assembly (U to
    /// first order) must agree — the 2n+1 theorem as a numerical gate (the design notes
    /// §4b (iii)).
    #[test]
    fn nuclear_taylor_third_order_is_the_2n1_cubic_force_constant() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = tight_options();
        let pattern = pattern();
        let response = taylor_response_along_pattern(
            &calculator,
            &molecule,
            &options,
            &pattern,
            3,
            &TaylorResponseOptions::default(),
        )
        .expect("arbitrary-order response along a nuclear pattern");
        assert!(response.converged, "{:?}", response.warnings);
        let e3 = response
            .energy_derivative(&[3], &AssemblyOptions::default())
            .expect("E3");
        let cubic = analytic_cubic_force_constants(
            &calculator,
            &molecule,
            &options,
            &AnalyticCubicOptions::default(),
        )
        .expect("cubic force constants");
        let weights = flat(&pattern);
        let mut reference = 0.0;
        for (a, wa) in weights.iter().enumerate() {
            for (b, wb) in weights.iter().enumerate() {
                for (c, wc) in weights.iter().enumerate() {
                    reference += wa * wb * wc * cubic.cartesian[a][b][c];
                }
            }
        }
        eprintln!(
            "arbitrary-order response nuclear order 3: d³E/dt³ {e3:+.12e} vs the 2n+1 cubic contraction \
             {reference:+.12e} (|Δ| {:.3e}, {:.3e} relative)",
            (e3 - reference).abs(),
            (e3 - reference).abs() / reference.abs()
        );
        assert!(reference.abs() > 1.0e-3, "vacuous cubic contraction");
        assert!((e3 - reference).abs() <= 1.0e-7 * reference.abs());
    }

    /// Order 4 against the 2n+2 quartic force constant along the pattern —
    /// the 2n+2 theorem as a numerical gate (design §4b (iii)).
    #[test]
    fn nuclear_taylor_fourth_order_is_the_2n2_quartic_force_constant() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = tight_options();
        let pattern = pattern();
        let response = taylor_response_along_pattern(
            &calculator,
            &molecule,
            &options,
            &pattern,
            4,
            &TaylorResponseOptions::default(),
        )
        .expect("arbitrary-order response along a nuclear pattern");
        assert!(response.converged, "{:?}", response.warnings);
        let e4 = response
            .energy_derivative(&[4], &AssemblyOptions::default())
            .expect("E4");
        let quartic = analytic_quartic_force_constants_along(
            &calculator,
            &molecule,
            &options,
            &AnalyticQuarticOptions::default(),
            std::slice::from_ref(&pattern),
            &[[0, 0, 0, 0]],
        )
        .expect("quartic force constant along the pattern");
        let reference = quartic.values[0];
        eprintln!(
            "arbitrary-order response nuclear order 4: d⁴E/dt⁴ {e4:+.12e} vs the 2n+2 quartic constant \
             {reference:+.12e} (|Δ| {:.3e}, {:.3e} relative); {} leg and {} pair solves on the \
             2n+2 side, {} solves on the Taylor side",
            (e4 - reference).abs(),
            (e4 - reference).abs() / reference.abs(),
            quartic.leg_solves,
            quartic.pair_solves,
            response.solve_count
        );
        assert!(reference.abs() > 1.0e-3, "vacuous quartic constant");
        assert!((e4 - reference).abs() <= 1.0e-6 * reference.abs());
    }

    /// The periodic frozen-kernel Jet: a q = 0 nuclear pattern on a closed-shell Γ cell (the distorted
    /// NaCl of the periodic cubic gate). Order 2 is the periodic analytic
    /// Hessian's quadratic form, order 3 the periodic analytic 2n+1 cubic
    /// contraction — independent routes (the CPHF legs and the density-Jet
    /// frozen functional) against the Taylor recursion on the periodic
    /// frozen-kernel Jet. The order-2 reference carries ledger FD rows (the
    /// Hessian's the periodic finite-difference rows blocks), which set its bar; the cubic's legs are
    /// analytic since the periodic AES F_R closed.
    #[test]
    #[ignore = "runtime: periodic arbitrary-order response to order 3 plus the periodic analytic Hessian and cubic tensor, twice; run explicitly"]
    fn periodic_nuclear_taylor_orders_two_and_three_are_the_periodic_hessian_and_cubic() {
        let calculator = calculator();
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let crystal = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.55, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            crate::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"),
        );
        let pattern = vec![[0.31, -0.22, 0.47], [-0.13, 0.41, 0.19]];
        let weights = flat(&pattern);
        for aes in [false, true] {
            let mut options = tight_options();
            options.include_aes = aes;
            let response = taylor_response_along_pattern(
                &calculator,
                &crystal,
                &options,
                &pattern,
                3,
                &TaylorResponseOptions::default(),
            )
            .expect("periodic arbitrary-order response along a nuclear pattern");
            assert!(response.converged, "{:?}", response.warnings);
            let assembly = AssemblyOptions::default();
            let e2 = response.energy_derivative(&[2], &assembly).expect("E2");
            let e3 = response.energy_derivative(&[3], &assembly).expect("E3");
            let hessian = analytic_hessian(&calculator, &crystal, &options).expect("Hessian");
            let mut quadratic = 0.0;
            for (a, wa) in weights.iter().enumerate() {
                for (b, wb) in weights.iter().enumerate() {
                    quadratic += wa * hessian[(a, b)] * wb;
                }
            }
            let cubic = analytic_cubic_force_constants(
                &calculator,
                &crystal,
                &options,
                &AnalyticCubicOptions::default(),
            )
            .expect("periodic cubic force constants");
            let mut contraction = 0.0;
            for (a, wa) in weights.iter().enumerate() {
                for (b, wb) in weights.iter().enumerate() {
                    for (c, wc) in weights.iter().enumerate() {
                        contraction += wa * wb * wc * cubic.cartesian[a][b][c];
                    }
                }
            }
            eprintln!(
                "the periodic frozen-kernel Jet arbitrary-order response NaCl Γ (AES {aes}): d²E/dt² {e2:+.12e} vs pᵀHp {quadratic:+.12e} \
                 (relative {:.3e}); d³E/dt³ {e3:+.12e} vs the 2n+1 cubic {contraction:+.12e} \
                 (relative {:.3e}); cubic provenance {:?}",
                (e2 - quadratic).abs() / quadratic.abs(),
                (e3 - contraction).abs() / contraction.abs(),
                cubic.provenance
            );
            assert!(quadratic.abs() > 1.0e-2, "vacuous quadratic form");
            assert!(contraction.abs() > 1.0e-3, "vacuous cubic contraction");
            // The periodic analytic Hessian carries the ledger FdRow blocks
            // the periodic finite-difference rows (H0 anisotropy, AES, ACP) whatever the AES switch, so the
            // order-2 bar is those rows' truncation; the cubic's frozen part is
            // exact and its legs read the periodic AES F_R AES rows only with AES on, so the
            // order-3 bar is the molecular one without AES.
            let (bar2, bar3) = if aes {
                (1.0e-5, 1.0e-5)
            } else {
                (1.0e-5, 1.0e-7)
            };
            assert!((e2 - quadratic).abs() <= bar2 * quadratic.abs());
            assert!((e3 - contraction).abs() <= bar3 * contraction.abs());
        }
    }

    /// The typed refusals: an open shell, an order outside
    /// `1..=4`, a pattern of the wrong length, several nuclear directions or a
    /// mixed list through `taylor_response`. (A closed-shell Γ cell is NOT a
    /// refusal since the periodic frozen-kernel Jet: `periodic_nuclear_taylor_orders_two_and_three_are_the_periodic_hessian_and_cubic`.)
    #[test]
    fn nuclear_taylor_refusals_are_typed() {
        let calculator = calculator();
        let molecule = distorted_water();
        let options = tight_options();
        let pattern = pattern();
        let taylor = TaylorResponseOptions::default();
        let radical = Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 7,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.9, 0.0, 0.1],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.6, 1.8, -0.1],
                },
            ],
            0,
            2,
        )
        .expect("NH2");
        let error = match taylor_response_along_pattern(
            &calculator,
            &radical,
            &options,
            &pattern,
            2,
            &taylor,
        ) {
            Ok(_) => panic!("an open shell must be refused"),
            Err(error) => error,
        };
        assert!(matches!(error, GxtbError::NotImplemented { .. }), "{error}");
        let mut field_options = options.clone();
        field_options.electric_field = Some([0.0, 0.0, 2.0e-3]);
        let biased = taylor_response_along_pattern(
            &calculator,
            &molecule,
            &field_options,
            &pattern,
            2,
            &taylor,
        )
        .expect("closed-shell nuclear response at a static bias");
        assert!(biased.converged, "{:?}", biased.warnings);
        let field_state = calculator
            .generate_scf_state(&molecule, field_options)
            .expect("biased SCF");
        let gradient = calculator
            .calculate(&molecule, &field_state.electronic_state)
            .expect("biased Cartesian gradient");
        let projected = contract1(&pattern, &gradient.gradient);
        let first = biased
            .energy_derivative(&[1], &AssemblyOptions::default())
            .expect("biased Taylor derivative");
        assert!(projected.abs() > 1.0e-3);
        assert!((first - projected).abs() <= 1.0e-9 * projected.abs());
        for order in [0usize, 5] {
            let error = match taylor_response_along_pattern(
                &calculator,
                &molecule,
                &options,
                &pattern,
                order,
                &taylor,
            ) {
                Ok(_) => panic!("order {order} must be refused"),
                Err(error) => error,
            };
            assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
        }
        let error = match taylor_response_along_pattern(
            &calculator,
            &molecule,
            &options,
            &pattern[..2],
            2,
            &taylor,
        ) {
            Ok(_) => panic!("a short pattern must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(error, GxtbError::DimensionMismatch { .. }),
            "{error}"
        );
        let two = [
            PerturbationId::NuclearDisplacement {
                atom: 0,
                axis: 0,
                q: [0.0; 3],
            },
            PerturbationId::NuclearDisplacement {
                atom: 1,
                axis: 2,
                q: [0.0; 3],
            },
        ];
        let error = match taylor_response(&calculator, &molecule, &options, &two, 2, &taylor) {
            Ok(_) => panic!("two nuclear directions must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(error, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("mixed-direction arbitrary-order response")),
            "{error}"
        );
        let mixed = [
            PerturbationId::NuclearDisplacement {
                atom: 0,
                axis: 0,
                q: [0.0; 3],
            },
            PerturbationId::ElectricField { axis: 2 },
        ];
        let error = match taylor_response(&calculator, &molecule, &options, &mixed, 2, &taylor) {
            Ok(_) => panic!("a mixed list must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(error, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("mixed-direction arbitrary-order response")),
            "{error}"
        );
        // A single nuclear displacement through `taylor_response` IS admitted
        // and is the unit pattern of that coordinate.
        let one = [PerturbationId::NuclearDisplacement {
            atom: 1,
            axis: 2,
            q: [0.0; 3],
        }];
        let response = taylor_response(&calculator, &molecule, &options, &one, 1, &taylor)
            .expect("one nuclear displacement");
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("SCF");
        let gradient = calculator
            .calculate(&molecule, &generated.electronic_state)
            .expect("gradient")
            .gradient[1][2];
        let e1 = response
            .energy_derivative(&[1], &AssemblyOptions::default())
            .expect("E1");
        eprintln!(
            "arbitrary-order response nuclear unit direction (atom 1, z): dE/dR {e1:+.12e} vs the gradient {gradient:+.12e}"
        );
        assert!(gradient.abs() > 1.0e-3);
        assert!((e1 - gradient).abs() <= 1.0e-9 * gradient.abs());
        assert_eq!(response.directions, one.to_vec());
    }
}
