// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Order-independent implicit-response orchestration.
//!
//! The coefficient of G(X,J)=0 at order alpha has the form
//! A_sector X_alpha = b_alpha(X_lower,J). Explicit integral differentiation
//! belongs to the backend's forcing builder; this module never differentiates
//! an iterative solver. Operators are cached by the backend's complete sector
//! key, not by derivative order. All coefficients are Taylor-normalized.
//!
//! This is infrastructure, not an implementation of Dirac, Keldysh, Nambu or
//! finite-q magnetic physics. A backend must supply and validate those models.
//! The concrete CPSCF adapter below covers the existing static molecular/Gamma
//! response operator and retains its convergence and provenance reporting.

use crate::response::perturbation::{KCoupling, OperatorParity, Provenance};
use crate::response::solver::{self, Amplitude, DenseField, Density, ResponseSystem};
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::taylor_fock::MultiIndexTable;
use crate::{GxtbError, Result};

pub mod coverage;
#[cfg(test)]
mod equivalence;
pub mod screened;
pub mod spectral;
pub mod spinor;

/// Frequency convention of an input source. Energies are in Hartree (hbar=1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Frequency {
    /// Equilibrium derivative, including occupation constraints when needed.
    Static,
    /// Retarded frequency z=omega+i*eta, eta>0. This is not an isothermal
    /// derivative even when omega=0.
    Retarded { omega: f64, eta: f64 },
    /// Bosonic source frequency i*2*pi*n*kT. Fermionic propagator frequencies
    /// are deliberately a different object and cannot be passed here.
    Matsubara { index: i64, kt: f64 },
}

impl Frequency {
    pub fn validate(self) -> Result<()> {
        let valid = match self {
            Self::Static => true,
            Self::Retarded { omega, eta } => omega.is_finite() && eta.is_finite() && eta > 0.0,
            Self::Matsubara { index, kt } => {
                kt.is_finite()
                    && kt > 0.0
                    && (std::f64::consts::TAU * index as f64 * kt).is_finite()
            }
        };
        if valid {
            Ok(())
        } else {
            Err(invalid("invalid frequency or temperature"))
        }
    }

    /// Complex frequency as [real, imaginary]; validation is performed first.
    pub fn complex_energy(self) -> Result<[f64; 2]> {
        self.validate()?;
        Ok(match self {
            Self::Static => [0.0, 0.0],
            Self::Retarded { omega, eta } => [omega, eta],
            Self::Matsubara { index, kt } => [0.0, std::f64::consts::TAU * index as f64 * kt],
        })
    }
}

/// A source descriptor. Its operator is supplied by the backend: a name is
/// not evidence that a physical source has been implemented.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceKind {
    ScalarPotential,
    ElectricField {
        axis: usize,
    },
    VectorPotential {
        axis: usize,
    },
    SpinField {
        axis: usize,
    },
    NuclearCoordinate {
        atom: usize,
        axis: usize,
    },
    DisplacementPattern {
        index: usize,
    },
    Strain {
        first: usize,
        second: usize,
    },
    Metric {
        first: usize,
        second: usize,
    },
    /// Real or imaginary quadrature of a pair-field source; its antisymmetric
    /// orbital/spin matrix is supplied by the Nambu backend.
    PairField {
        imaginary: bool,
    },
    Temperature,
    ChemicalPotential,
    /// Luttinger source; a temperature derivative is a different source.
    ThermalPotential,
    CustomOneBody,
}

impl SourceKind {
    fn validate(&self) -> Result<()> {
        let valid = match self {
            Self::ElectricField { axis }
            | Self::VectorPotential { axis }
            | Self::SpinField { axis }
            | Self::NuclearCoordinate { axis, .. } => *axis < 3,
            Self::Strain { first, second } | Self::Metric { first, second } => {
                *first < 3 && *second < 3
            }
            _ => true,
        };
        if valid {
            Ok(())
        } else {
            Err(invalid("Cartesian source axis must be 0, 1 or 2"))
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    pub name: String,
    pub kind: SourceKind,
    /// Cartesian wavevector in inverse bohr; no implicit reciprocal folding.
    pub q: [f64; 3],
    pub frequency: Frequency,
}

/// Momentum and frequency carried by a product of input sources. Spin,
/// particle-hole and internal-space channels are resolved by the backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transfer {
    pub q: [f64; 3],
    pub frequency: Frequency,
}

pub fn product_transfer(sources: &[Source], alpha: &[u8]) -> Result<Transfer> {
    if sources.len() != alpha.len() {
        return Err(invalid("source/multi-index shape mismatch"));
    }
    let mut q = [0.0; 3];
    let mut frequency = Frequency::Static;
    for (source, &power) in sources.iter().zip(alpha) {
        source.kind.validate()?;
        source.frequency.validate()?;
        if source.name.is_empty() || source.q.iter().any(|v| !v.is_finite()) {
            return Err(invalid("source names must be nonempty and momenta finite"));
        }
        if power == 0 {
            continue;
        }
        for axis in 0..3 {
            q[axis] += source.q[axis] * f64::from(power);
        }
        frequency = match (frequency, source.frequency) {
            (a, Frequency::Static) => a,
            (Frequency::Static, Frequency::Retarded { omega, eta }) => Frequency::Retarded {
                omega: omega * f64::from(power),
                eta: eta * f64::from(power),
            },
            (Frequency::Retarded { omega: a, eta: b }, Frequency::Retarded { omega, eta }) => {
                Frequency::Retarded {
                    omega: a + omega * f64::from(power),
                    eta: b + eta * f64::from(power),
                }
            }
            (Frequency::Static, Frequency::Matsubara { index, kt }) => Frequency::Matsubara {
                index: index
                    .checked_mul(i64::from(power))
                    .ok_or_else(|| invalid("Matsubara index overflow"))?,
                kt,
            },
            (Frequency::Matsubara { index: a, kt: t }, Frequency::Matsubara { index, kt })
                if t == kt =>
            {
                Frequency::Matsubara {
                    index: index
                        .checked_mul(i64::from(power))
                        .and_then(|i| a.checked_add(i))
                        .ok_or_else(|| invalid("Matsubara index overflow"))?,
                    kt,
                }
            }
            _ => {
                return Err(invalid(
                    "mixing real-time and Matsubara sources or different temperatures requires an explicit contour/continuation backend",
                ));
            }
        };
    }
    frequency.validate()?;
    if q.iter().any(|v| !v.is_finite()) {
        return Err(invalid("wavevector sum overflow"));
    }
    Ok(Transfer { q, frequency })
}

#[derive(Clone, Debug)]
pub struct Coefficient<C> {
    pub alpha: Vec<u8>,
    /// Taylor coefficient X_alpha; the physical derivative is alpha!*X_alpha.
    pub value: C,
    pub residual: f64,
    pub iterations: usize,
    pub provenance: Provenance,
    pub warnings: Vec<String>,
}

/// Physics seam for G(X,J)=0. `Key` MUST distinguish every feature that changes
/// A: momentum, frequency, spin/internal block, ensemble and boundary condition.
/// Reference geometry and Hamiltonian remain fixed throughout one hierarchy.
pub trait ImplicitResponse {
    type Value;
    type Key: PartialEq;
    type Operator;
    fn reference(&self) -> Result<Self::Value>;
    fn sector(&self, sources: &[Source], alpha: &[u8]) -> Result<Self::Key>;
    fn build_operator(&mut self, key: &Self::Key) -> Result<Self::Operator>;
    /// Return b_alpha, including its minus sign, in Taylor normalization.
    /// Only strictly lower TOTAL orders are visible to prevent same-order
    /// accidental dependencies on the enumeration of mixed derivatives.
    fn forcing(
        &mut self,
        table: &MultiIndexTable,
        index: usize,
        lower: &[Coefficient<Self::Value>],
    ) -> Result<Self::Value>;
    fn solve(
        &mut self,
        operator: &mut Self::Operator,
        rhs: &Self::Value,
        label: &str,
        config: &ResponseSolverConfig,
    ) -> Result<Coefficient<Self::Value>>;
}

#[derive(Clone, Debug)]
pub struct Hierarchy<C> {
    pub table: MultiIndexTable,
    pub coefficients: Vec<Coefficient<C>>,
    pub operators_built: usize,
}

/// Solve all mixed coefficients through `order` using the existing bounded
/// multi-index table. An unconverged coefficient is refused before it can
/// contaminate the next order. No finite-difference input is accepted.
pub fn response_hierarchy<P: ImplicitResponse>(
    problem: &mut P,
    sources: &[Source],
    order: usize,
    config: &ResponseSolverConfig,
) -> Result<Hierarchy<P::Value>> {
    config.validate()?;
    let table = MultiIndexTable::new(sources.len(), order)?;
    product_transfer(sources, &vec![0; sources.len()])?;
    let mut coefficients = vec![Coefficient {
        alpha: vec![0; sources.len()],
        value: problem.reference()?,
        residual: 0.0,
        iterations: 0,
        provenance: Provenance::Analytic,
        warnings: Vec::new(),
    }];
    let mut operators: Vec<(P::Key, P::Operator)> = Vec::new();
    for degree in 1..=order {
        let lower_end = coefficients.len();
        for index in table.degree_range(degree) {
            let alpha = table.multi_index(index);
            let key = problem.sector(sources, alpha)?;
            let slot = match operators.iter().position(|(k, _)| *k == key) {
                Some(i) => i,
                None => {
                    let operator = problem.build_operator(&key)?;
                    operators.push((key, operator));
                    operators.len() - 1
                }
            };
            let rhs = problem.forcing(&table, index, &coefficients[..lower_end])?;
            let label = format!("generalized response {alpha:?}");
            let mut coefficient = problem.solve(&mut operators[slot].1, &rhs, &label, config)?;
            coefficient.provenance.require_analytic(&label)?;
            if !coefficient.residual.is_finite()
                || coefficient.residual < 0.0
                || coefficient.residual > config.accept_residual
            {
                return Err(invalid(&format!(
                    "{label}: invalid or unconverged residual {}",
                    coefficient.residual
                )));
            }
            coefficient.alpha = alpha.to_vec();
            coefficients.push(coefficient);
        }
    }
    Ok(Hierarchy {
        table,
        coefficients,
        operators_built: operators.len(),
    })
}

/// Adapter for a single existing static molecular/Gamma CPSCF sector.
/// The caller supplies the physically complete higher-order forcing builder.
/// Dynamic, finite-q and different spin/parity sectors need their own adapter.
pub struct StaticCpscfHierarchy<'a, S: DenseField, F> {
    pub system: &'a ResponseSystem<S>,
    pub kernel: &'a mut dyn FnMut(&Density<S>) -> Result<Density<S>>,
    pub reference: Amplitude<S>,
    pub forcing: F,
}

impl<S: DenseField, F> ImplicitResponse for StaticCpscfHierarchy<'_, S, F>
where
    F: FnMut(&MultiIndexTable, usize, &[Coefficient<Amplitude<S>>]) -> Result<Amplitude<S>>,
{
    type Value = Amplitude<S>;
    type Key = ();
    type Operator = ();
    fn reference(&self) -> Result<Self::Value> {
        Ok(self.reference.clone())
    }
    fn sector(&self, sources: &[Source], alpha: &[u8]) -> Result<()> {
        let transfer = product_transfer(sources, alpha)?;
        if transfer.frequency != Frequency::Static
            || transfer.q != [0.0; 3]
            || self.system.coupling != KCoupling::Molecular
            || self.system.parity != OperatorParity::Hermitian
        {
            return Err(invalid(
                "static CPSCF adapter requires the molecular/Gamma Hermitian sector",
            ));
        }
        Ok(())
    }
    fn build_operator(&mut self, _: &()) -> Result<()> {
        Ok(())
    }
    fn forcing(
        &mut self,
        table: &MultiIndexTable,
        index: usize,
        lower: &[Coefficient<Self::Value>],
    ) -> Result<Self::Value> {
        (self.forcing)(table, index, lower)
    }
    fn solve(
        &mut self,
        _: &mut (),
        rhs: &Self::Value,
        label: &str,
        config: &ResponseSolverConfig,
    ) -> Result<Coefficient<Self::Value>> {
        let solution = solver::solve(self.system, self.kernel, rhs, label, config)?;
        let provenance = solution.provenance();
        Ok(Coefficient {
            alpha: Vec::new(),
            value: solution.amplitudes,
            residual: solution.residual,
            iterations: solution.iterations,
            provenance,
            warnings: solution.warnings,
        })
    }
}

fn invalid(message: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("generalized response: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;
    use crate::response::solver::{BandBlock, KPair, SolverPolicy, SpinLayout};

    fn source(name: &str, frequency: Frequency) -> Source {
        Source {
            name: name.into(),
            kind: SourceKind::CustomOneBody,
            q: [0.0; 3],
            frequency,
        }
    }

    struct Quadratic {
        bad_residual: bool,
    }
    impl ImplicitResponse for Quadratic {
        type Value = f64;
        type Key = Transfer;
        type Operator = f64;
        fn reference(&self) -> Result<f64> {
            Ok(0.0)
        }
        fn sector(&self, sources: &[Source], alpha: &[u8]) -> Result<Transfer> {
            product_transfer(sources, alpha)
        }
        fn build_operator(&mut self, _: &Transfer) -> Result<f64> {
            Ok(1.0)
        }
        fn forcing(
            &mut self,
            table: &MultiIndexTable,
            index: usize,
            lower: &[Coefficient<f64>],
        ) -> Result<f64> {
            let alpha = table.multi_index(index);
            assert!(
                lower
                    .iter()
                    .all(|c| c.alpha.iter().map(|&v| usize::from(v)).sum::<usize>()
                        < table.degree(index))
            );
            let drive = if table.degree(index) == 1 {
                if alpha[0] == 1 { 1.0 } else { 2.0 }
            } else {
                0.0
            };
            let mut square = 0.0;
            for a in 1..lower.len() {
                for b in 1..lower.len() {
                    if table.sum(a, b) == Some(index) {
                        square += lower[a].value * lower[b].value;
                    }
                }
            }
            Ok(drive - 0.3 * square)
        }
        fn solve(
            &mut self,
            operator: &mut f64,
            rhs: &f64,
            _: &str,
            _: &ResponseSolverConfig,
        ) -> Result<Coefficient<f64>> {
            Ok(Coefficient {
                alpha: vec![],
                value: rhs / *operator,
                residual: if self.bad_residual { f64::NAN } else { 0.0 },
                iterations: 1,
                provenance: Provenance::Analytic,
                warnings: vec![],
            })
        }
    }

    #[test]
    fn mixed_sixth_order_uses_one_stationarity_operator() {
        let sources = [
            source("nuclear", Frequency::Static),
            source("electric", Frequency::Static),
        ];
        let result = response_hierarchy(
            &mut Quadratic {
                bad_residual: false,
            },
            &sources,
            6,
            &ResponseSolverConfig::default(),
        )
        .unwrap();
        assert_eq!(result.operators_built, 1);
        assert_eq!(result.coefficients.len(), 28);
        // Closed-form inverse x = (sqrt(1+1.2*(u+2v))-1)/0.6.
        // Catalan coefficients verify repeated and mixed factorial conventions.
        let catalan = [1.0, 1.0, 2.0, 5.0, 14.0, 42.0];
        for c in result.coefficients.iter().skip(1) {
            let a = usize::from(c.alpha[0]);
            let b = usize::from(c.alpha[1]);
            let n = a + b;
            let choose = (0..b).fold(1.0, |v, i| v * (n - i) as f64 / (i + 1) as f64);
            let expected =
                catalan[n - 1] * (-0.3_f64).powi((n - 1) as i32) * choose * 2.0_f64.powi(b as i32);
            assert!((c.value - expected).abs() < 1e-12 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn transfer_arithmetic_preserves_time_conventions() {
        let mut a = source("a", Frequency::Matsubara { index: 2, kt: 0.01 });
        a.q = [0.2, -0.1, 0.0];
        let b = source(
            "b",
            Frequency::Matsubara {
                index: -1,
                kt: 0.01,
            },
        );
        let transfer = product_transfer(&[a.clone(), b], &[2, 1]).unwrap();
        assert_eq!(transfer.q, [0.4, -0.2, 0.0]);
        assert_eq!(
            transfer.frequency,
            Frequency::Matsubara { index: 3, kt: 0.01 }
        );
        let b = source(
            "retarded",
            Frequency::Retarded {
                omega: 0.3,
                eta: 0.01,
            },
        );
        assert!(product_transfer(&[a.clone(), b], &[1, 1]).is_err());
        assert!(
            product_transfer(
                &[
                    a,
                    source("hot", Frequency::Matsubara { index: 0, kt: 0.02 })
                ],
                &[1, 1]
            )
            .is_err()
        );
        assert!(
            Frequency::Retarded {
                omega: 0.0,
                eta: -0.01
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn different_frequency_sectors_do_not_share_an_operator() {
        let sources = [
            source(
                "a",
                Frequency::Retarded {
                    omega: 0.2,
                    eta: 0.01,
                },
            ),
            source(
                "b",
                Frequency::Retarded {
                    omega: 0.2,
                    eta: 0.01,
                },
            ),
        ];
        let result = response_hierarchy(
            &mut Quadratic {
                bad_residual: false,
            },
            &sources,
            3,
            &ResponseSolverConfig::default(),
        )
        .unwrap();
        assert_eq!(result.operators_built, 3);
        assert!(
            response_hierarchy(
                &mut Quadratic { bad_residual: true },
                &sources,
                2,
                &ResponseSolverConfig::default()
            )
            .is_err()
        );
    }

    #[test]
    fn static_adapter_reuses_the_production_cpscf_solver() {
        let band =
            BandBlock::new(Matrix::identity(2), vec![-0.4, 0.2], vec![2.0, 0.0], 2.0).unwrap();
        let system: ResponseSystem<f64> = ResponseSystem::new(
            vec![vec![KPair::gamma(band)]],
            SpinLayout::Restricted,
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap();
        let mut kernel = |_: &Density<f64>| Ok(Density::restricted(Matrix::zeros(2, 2)));
        let forcing = |table: &MultiIndexTable, index: usize, _: &[Coefficient<Amplitude<f64>>]| {
            let mut rhs = Amplitude::zeros(&system);
            if table.degree(index) == 1 {
                rhs.blocks[0][0].resonant[(0, 0)] = 0.3;
            }
            Ok(rhs)
        };
        let mut problem = StaticCpscfHierarchy {
            system: &system,
            kernel: &mut kernel,
            reference: Amplitude::zeros(&system),
            forcing,
        };
        let sources = [source("electric", Frequency::Static)];
        let result =
            response_hierarchy(&mut problem, &sources, 4, &ResponseSolverConfig::default())
                .unwrap();
        assert_eq!(result.operators_built, 1);
        assert!((result.coefficients[1].value.blocks[0][0].resonant[(0, 0)] - 0.5).abs() < 1e-14);
        assert!(
            result.coefficients[2..]
                .iter()
                .all(|c| c.value.blocks[0][0].resonant[(0, 0)] == 0.0)
        );
    }
}
