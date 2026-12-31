// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Conductor surface Jets whose geometry depends on a few of the variables.
//!
//! The joint functionals seed fields, density responses and nuclear
//! coordinates in one Jet, while the cavity operator `A` and the
//! surface–nucleus matrix `B` depend on the nuclear variables `x` alone. The
//! surface charge is linear in the atomic charges, so with the remaining
//! variables `y` and `q(x, y) = Σ_m y^m q_m(x)`
//!
//! ```text
//! A(x) σ_m(x) = −f B(x) q_m(x),        σ(x, y) = Σ_m y^m σ_m(x)
//! ```
//!
//! holds without approximation. `A` and `B` are therefore built in the Jet of
//! `x`, and the monomials `m` become the columns of one right-hand side per
//! degree in `x`. Every coefficient of the full Jet belongs to exactly one
//! pair of an `x` index and a monomial, so the merge adds nothing up.
use super::{
    CavityPointT, build_cavity, cavity_operator, cavity_radii, dense_cavity_operator,
    segment_area, surface_nucleus_matrix, zeta_constant,
};
use crate::error::{GxtbError, Result};
use crate::jet::Jet;
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Accum, Mat, Par, Side};

/// The widest geometry Jet with an instantiation below.
const MAX_ACTIVE: usize = 4;

/// The inputs shared by the two entry points of the parent module.
pub(super) struct Surface<'a, const D: usize, const O: usize, const N: usize> {
    pub model: &'a crate::solvation::AlpbModel,
    pub positions: &'a [[Jet<D, O, N>; 3]],
    pub atomic_numbers: &'a [u8],
    pub charges: &'a [Jet<D, O, N>],
    pub grid_size: usize,
    /// Dielectric factor `f`.
    pub factor: f64,
}

/// The solved surface in the variables of the caller.
pub(super) struct Solved<const D: usize, const O: usize, const N: usize> {
    pub owners: Vec<usize>,
    pub positions: Vec<[Jet<D, O, N>; 3]>,
    pub areas: Vec<Jet<D, O, N>>,
    /// `σ` per segment.
    pub charges: Vec<Jet<D, O, N>>,
    /// `Bq` per segment.
    pub segment_potentials: Vec<Jet<D, O, N>>,
    /// `Bᵀσ` per atom.
    pub atomic_potentials: Vec<Jet<D, O, N>>,
}

/// The variables that some position depends on, in increasing order.
fn active<const D: usize, const O: usize, const N: usize>(
    positions: &[[Jet<D, O, N>; 3]],
) -> Vec<usize> {
    let mut seen = [false; D];
    for value in positions.iter().flatten() {
        for (alpha, &c) in Jet::<D, O, N>::MULTI_INDEX.iter().zip(value.taylor_coefficients()) {
            // A NaN is a dependence too: it has to reach the finiteness check.
            if c != 0.0 {
                for (flag, &power) in seen.iter_mut().zip(alpha) {
                    *flag |= power > 0;
                }
            }
        }
    }
    (0..D).filter(|&d| seen[d]).collect()
}

impl<const D: usize, const O: usize, const N: usize> Surface<'_, D, O, N> {
    /// `None` when the geometry depends on all variables or on more than
    /// [`MAX_ACTIVE`]: the direct solve in the full Jet is then the route.
    pub(super) fn solve(&self) -> Result<Option<Solved<D, O, N>>> {
        let mut active = active(self.positions);
        if active.len() >= D || active.len() > MAX_ACTIVE {
            return Ok(None);
        }
        if active.is_empty() {
            // A Jet has at least one variable; an unused one costs nothing.
            active.push(0);
            if D == 1 {
                return Ok(None);
            }
        }
        let active = active.as_slice();
        match (active.len(), O) {
            (1, 1) => self.solve_in::<1, 1, 2>(active),
            (1, 2) => self.solve_in::<1, 2, 3>(active),
            (1, 3) => self.solve_in::<1, 3, 4>(active),
            (1, 4) => self.solve_in::<1, 4, 5>(active),
            (2, 1) => self.solve_in::<2, 1, 3>(active),
            (2, 2) => self.solve_in::<2, 2, 6>(active),
            (2, 3) => self.solve_in::<2, 3, 10>(active),
            (2, 4) => self.solve_in::<2, 4, 15>(active),
            (3, 1) => self.solve_in::<3, 1, 4>(active),
            (3, 2) => self.solve_in::<3, 2, 10>(active),
            (3, 3) => self.solve_in::<3, 3, 20>(active),
            (3, 4) => self.solve_in::<3, 4, 35>(active),
            (4, 1) => self.solve_in::<4, 1, 5>(active),
            (4, 2) => self.solve_in::<4, 2, 15>(active),
            (4, 3) => self.solve_in::<4, 3, 35>(active),
            (4, 4) => self.solve_in::<4, 4, 70>(active),
            _ => return Ok(None),
        }
        .map(Some)
    }

    /// The solve with the geometry in `Jet<G, P, M>`, `P == O`.
    fn solve_in<const G: usize, const P: usize, const M: usize>(
        &self,
        active: &[usize],
    ) -> Result<Solved<D, O, N>> {
        let _scope = crate::profiler::profile_scope("solvation.cpcm.active_variable_surface");
        let nat = self.positions.len();
        if self.charges.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: "CPCM surface-charge Jet".to_string(),
                expected: format!("{nat} charges"),
                actual: format!("{} charges", self.charges.len()),
            });
        }
        let map = VariableMap::<D, O, N>::new::<G, P, M>(active);
        let positions: Vec<[Jet<G, P, M>; 3]> =
            self.positions.iter().map(|row| row.map(|value| map.restrict(&value, 0))).collect();
        let radii = cavity_radii(self.model, self.atomic_numbers)?;
        let points = build_cavity(&positions, &radii, self.grid_size)?;
        let n = points.len();
        let b = surface_nucleus_matrix(&points, &positions);

        // B q_m per monomial that carries a charge.
        let monomials: Vec<usize> = (0..map.monomials.len())
            .filter(|&m| {
                map.index[m].iter().flatten().any(|&i| {
                    self.charges.iter().any(|charge| charge.taylor_coefficients()[i] != 0.0)
                })
            })
            .collect();
        let mut segment_potentials = vec![Jet::constant(0.0); n];
        let mut coefficients: Vec<Mat<f64>> =
            (0..M).map(|_| Mat::zeros(n, monomials.len())).collect();
        for (column, &m) in monomials.iter().enumerate() {
            let charges: Vec<Jet<G, P, M>> =
                self.charges.iter().map(|charge| map.restrict(charge, m)).collect();
            for (k, row) in b.iter().enumerate() {
                let mut potential = Jet::<G, P, M>::constant(0.0);
                for (element, charge) in row.iter().zip(&charges) {
                    potential += *element * *charge;
                }
                map.insert(&potential, m, &mut segment_potentials[k]);
                for (part, value) in coefficients.iter_mut().zip(potential.taylor_coefficients()) {
                    part[(k, column)] = -self.factor * value;
                }
            }
        }
        solve_by_degree::<G, P, M>(&points, &mut coefficients)?;

        let mut charges = vec![Jet::constant(0.0); n];
        let mut atomic_potentials = vec![Jet::constant(0.0); nat];
        for (column, &m) in monomials.iter().enumerate() {
            let sigma: Vec<Jet<G, P, M>> = (0..n)
                .map(|k| Jet::from_taylor(std::array::from_fn(|i| coefficients[i][(k, column)])))
                .collect();
            for (value, slot) in sigma.iter().zip(&mut charges) {
                map.insert(value, m, slot);
            }
            for (atom, slot) in atomic_potentials.iter_mut().enumerate() {
                let mut potential = Jet::<G, P, M>::constant(0.0);
                for (row, value) in b.iter().zip(&sigma) {
                    potential += row[atom] * *value;
                }
                map.insert(&potential, m, slot);
            }
        }
        let finite = |list: &[Jet<D, O, N>]| {
            list.iter().all(|jet| jet.taylor_coefficients().iter().all(|value| value.is_finite()))
        };
        if !finite(&charges) || !finite(&segment_potentials) || !finite(&atomic_potentials) {
            return Err(GxtbError::InvalidInput(
                "CPCM surface-charge Jet: a Taylor coefficient is not finite".to_string(),
            ));
        }
        let zeta = zeta_constant(self.grid_size)?;
        let widen = |value: Jet<G, P, M>| {
            let mut wide = Jet::constant(0.0);
            map.insert(&value, 0, &mut wide);
            wide
        };
        Ok(Solved {
            owners: points.iter().map(|point| point.owner).collect(),
            positions: points.iter().map(|point| point.position.map(widen)).collect(),
            areas: points.iter().map(|point| widen(segment_area(point, zeta, &radii))).collect(),
            charges,
            segment_potentials,
            atomic_potentials,
        })
    }
}

/// Where the coefficient of a geometry index and a monomial of the other
/// variables sits in the full Jet.
struct VariableMap<const D: usize, const O: usize, const N: usize> {
    /// Exponents of the monomials, zero in every geometry variable. The first
    /// one is the constant.
    monomials: Vec<[u8; D]>,
    /// `index[m][i]`: `None` above the truncation order.
    index: Vec<Vec<Option<usize>>>,
}

impl<const D: usize, const O: usize, const N: usize> VariableMap<D, O, N> {
    fn new<const G: usize, const P: usize, const M: usize>(active: &[usize]) -> Self {
        let monomials: Vec<[u8; D]> = Jet::<D, O, N>::MULTI_INDEX
            .iter()
            .filter(|alpha| active.iter().all(|&d| alpha[d] == 0))
            .copied()
            .collect();
        let index = monomials
            .iter()
            .map(|monomial| {
                Jet::<G, P, M>::MULTI_INDEX
                    .iter()
                    .map(|beta| {
                        let mut alpha = *monomial;
                        for (&d, &power) in active.iter().zip(beta) {
                            alpha[d] = power;
                        }
                        Jet::<D, O, N>::index_of(&alpha)
                    })
                    .collect()
            })
            .collect();
        Self { monomials, index }
    }

    fn restrict<const G: usize, const P: usize, const M: usize>(
        &self,
        value: &Jet<D, O, N>,
        monomial: usize,
    ) -> Jet<G, P, M> {
        let full = value.taylor_coefficients();
        Jet::from_taylor(std::array::from_fn(|i| {
            self.index[monomial][i].map_or(0.0, |index| full[index])
        }))
    }

    fn insert<const G: usize, const P: usize, const M: usize>(
        &self,
        value: &Jet<G, P, M>,
        monomial: usize,
        full: &mut Jet<D, O, N>,
    ) {
        let mut coefficients = *full.taylor_coefficients();
        for (index, &c) in self.index[monomial].iter().zip(value.taylor_coefficients()) {
            if let Some(index) = *index {
                coefficients[index] = c;
            }
        }
        *full = Jet::from_taylor(coefficients);
    }
}

/// `A σ = rhs` in place, one matrix of columns per Taylor coefficient:
/// `A_0 σ_β = rhs_β − Σ_(0<γ≤β) A_γ σ_(β−γ)` in increasing degree, against
/// one Cholesky factor of the value operator.
fn solve_by_degree<const G: usize, const P: usize, const M: usize>(
    points: &[CavityPointT<Jet<G, P, M>>],
    columns: &mut [Mat<f64>],
) -> Result<()> {
    let n = points.len();
    let base: Vec<CavityPointT<f64>> = points
        .iter()
        .map(|point| CavityPointT {
            owner: point.owner,
            position: point.position.map(|value| value.value()),
            zeta: point.zeta,
            switch: point.switch.value(),
        })
        .collect();
    let llt = dense_cavity_operator(&base).llt(Side::Lower).map_err(|err| {
        GxtbError::InvalidInput(format!(
            "CPCM surface-charge Jet: cavity operator not SPD ({err:?})"
        ))
    })?;
    // The nonzero derivative blocks of `A`.
    let operator = cavity_operator(points);
    let blocks: Vec<Option<Mat<f64>>> = (0..M)
        .map(|i| {
            let part = |k: usize, l: usize| operator[k][l].taylor_coefficients()[i];
            (i > 0 && (0..n).any(|k| (0..n).any(|l| part(k, l) != 0.0)))
                .then(|| Mat::from_fn(n, n, part))
        })
        .collect();
    drop(operator);
    let indices = Jet::<G, P, M>::MULTI_INDEX;
    // The graded order visits every lower degree first.
    for (target, beta) in indices.iter().enumerate() {
        let (known, rest) = columns.split_at_mut(target);
        let rhs = &mut rest[0];
        for (gamma, block) in indices.iter().zip(&blocks) {
            let Some(block) = block else { continue };
            if gamma.iter().zip(beta).any(|(low, high)| low > high) {
                continue;
            }
            let remainder: [u8; G] = std::array::from_fn(|d| beta[d] - gamma[d]);
            let source = Jet::<G, P, M>::index_of(&remainder).expect("a lower degree is listed");
            matmul(rhs.as_mut(), Accum::Add, block.as_ref(), known[source].as_ref(), -1.0, Par::rayon(0));
        }
        solve_lower_triangular_in_place(llt.L(), rhs.as_mut(), Par::rayon(0));
        solve_upper_triangular_in_place(llt.L().transpose(), rhs.as_mut(), Par::rayon(0));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{conductor_surface_jet, surface_charge_jet_at_factor_cached};
    use super::*;

    const NUMBERS: [u8; 3] = [8, 1, 1];
    const POSITIONS: [[f64; 3]; 3] = [[0.03, 0.07, -0.143], [0.08, 1.489, 1.136], [-0.04, -1.43, 1.10]];
    const CHARGES: [f64; 3] = [-0.62, 0.35, 0.27];
    const GRID: usize = 110;

    fn model() -> std::sync::Arc<crate::solvation::AlpbModel> {
        crate::solvation::SolvationRequest::cpcm_from_solvent_name("data/parameters", "water")
            .expect("CPCM")
            .model
    }

    /// Positions that depend on `active` only, nonlinearly, and charges with
    /// a coefficient at every multi-index.
    fn seeded<const D: usize, const O: usize, const N: usize>(
        active: &[usize],
    ) -> (Vec<[Jet<D, O, N>; 3]>, Vec<Jet<D, O, N>>) {
        let positions = POSITIONS
            .iter()
            .enumerate()
            .map(|(atom, row)| {
                std::array::from_fn(|axis| {
                    let mut value = Jet::constant(row[axis]);
                    for (slot, &d) in active.iter().enumerate() {
                        let x = Jet::<D, O, N>::variable(0.0, d);
                        let c = 0.3 + 0.2 * ((3 * atom + axis + 5 * slot) as f64).sin();
                        value += x * c + x * x * (0.1 * c);
                    }
                    value
                })
            })
            .collect();
        let charges = CHARGES
            .iter()
            .enumerate()
            .map(|(atom, &q)| {
                Jet::from_taylor(std::array::from_fn(|i| {
                    if i == 0 { q } else { 0.2 * ((7 * i + atom) as f64).cos() }
                }))
            })
            .collect();
        (positions, charges)
    }

    fn compare<const D: usize, const O: usize, const N: usize>(active: &[usize]) {
        let model = model();
        let (positions, charges) = seeded::<D, O, N>(active);
        let factor = 0.97;
        let solved = Surface {
            model: &model,
            positions: &positions,
            atomic_numbers: &NUMBERS,
            charges: &charges,
            grid_size: GRID,
            factor,
        }
        .solve()
        .expect("reduced solve")
        .expect("the reduced route applies");
        // The direct route solves in the full Jet.
        let (sigma, potential) = surface_charge_jet_at_factor_cached(
            &model, &positions, &NUMBERS, &charges, GRID, factor, None, None,
        )
        .expect("direct solve");
        for (label, left, right) in [
            ("sigma", &solved.charges, &sigma),
            ("potential", &solved.atomic_potentials, &potential),
        ] {
            assert_eq!(left.len(), right.len());
            // Coefficients of one degree share a scale, so a high degree
            // cannot hide a low one.
            for (i, alpha) in Jet::<D, O, N>::MULTI_INDEX.iter().enumerate() {
                let size = right.iter().fold(0.0_f64, |m, v| m.max(v.taylor_coefficients()[i].abs()));
                let error = left.iter().zip(right.iter()).fold(0.0_f64, |m, (a, b)| {
                    m.max((a.taylor_coefficients()[i] - b.taylor_coefficients()[i]).abs())
                });
                assert!(size > 0.0, "{label} {alpha:?}: no signal");
                assert!(error <= 1.0e-10 * size, "{label} {alpha:?}: {error:e} of {size:e}");
            }
        }
    }

    #[test]
    fn the_reduced_solve_reproduces_the_full_jet() {
        compare::<3, 1, 4>(&[1]);
        compare::<3, 2, 10>(&[2]);
        compare::<4, 3, 35>(&[0]);
        compare::<2, 4, 15>(&[1]);
        compare::<3, 2, 10>(&[0, 2]);
        compare::<4, 3, 35>(&[1, 3]);
        compare::<4, 4, 70>(&[1, 2]);
        compare::<4, 2, 15>(&[0, 1, 3]);
        compare::<4, 4, 70>(&[0, 2, 3]);
        compare::<6, 2, 28>(&[0, 1, 4, 5]);
    }

    /// The upper bound of the reduced route: five variables fall back.
    #[test]
    fn a_geometry_in_every_variable_or_in_too_many_takes_the_direct_solve() {
        let model = model();
        let applies = |solved: Result<bool>| solved.expect("solve");
        fn run<const D: usize, const O: usize, const N: usize>(
            model: &crate::solvation::AlpbModel,
            active: &[usize],
        ) -> Result<bool> {
            let (positions, charges) = seeded::<D, O, N>(active);
            Surface {
                model,
                positions: &positions,
                atomic_numbers: &NUMBERS,
                charges: &charges,
                grid_size: GRID,
                factor: 1.0,
            }
            .solve()
            .map(|solved| solved.is_some())
        }
        assert!(!applies(run::<1, 1, 2>(&model, &[0])));
        assert!(!applies(run::<1, 1, 2>(&model, &[])));
        assert!(!applies(run::<2, 1, 3>(&model, &[0, 1])));
        assert!(applies(run::<2, 1, 3>(&model, &[])));
        assert!(applies(run::<2, 1, 3>(&model, &[1])));
        assert!(applies(run::<6, 1, 7>(&model, &[0, 1, 2, 3])));
        assert!(!applies(run::<6, 1, 7>(&model, &[0, 1, 2, 3, 4])));
    }

    /// Segment data of a fixed geometry: positions and areas are constants,
    /// the charges follow the seeded atomic charges linearly.
    #[test]
    fn a_fixed_geometry_carries_constants_and_a_linear_charge() {
        let model = model();
        let (positions, _) = seeded::<2, 2, 6>(&[]);
        let charges: Vec<Jet<2, 2, 6>> = CHARGES
            .iter()
            .enumerate()
            .map(|(atom, &q)| Jet::variable(q, atom % 2))
            .collect();
        let surface = conductor_surface_jet(&model, &positions, &NUMBERS, &charges, GRID)
            .expect("surface");
        let unit = |weights: [f64; 3]| {
            super::super::conductor_surface_charges(&model, &POSITIONS, &NUMBERS, &weights, GRID)
                .expect("surface charges")
                .0
        };
        let columns = [unit(CHARGES), unit([1.0, 0.0, 1.0]), unit([0.0, 1.0, 0.0])];
        for (k, charge) in surface.charges.iter().enumerate() {
            let taylor = charge.taylor_coefficients();
            for (i, column) in columns.iter().enumerate() {
                assert!((taylor[i] - column[k]).abs() < 1.0e-12);
            }
            assert!(taylor[3..].iter().all(|&value| value == 0.0));
            assert!(surface.areas[k].taylor_coefficients()[1..].iter().all(|&value| value == 0.0));
        }
    }

    #[test]
    fn a_non_finite_seed_or_a_wrong_charge_count_is_refused() {
        let model = model();
        let (positions, charges) = seeded::<3, 2, 10>(&[1]);
        let run = |positions: &[[Jet<3, 2, 10>; 3]], charges: &[Jet<3, 2, 10>]| {
            Surface {
                model: &model,
                positions,
                atomic_numbers: &NUMBERS,
                charges,
                grid_size: GRID,
                factor: 1.0,
            }
            .solve()
            .is_err()
        };
        assert!(!run(&positions, &charges));
        assert!(run(&positions, &charges[..2]));
        for bad in [f64::NAN, f64::INFINITY] {
            // One case in the value, one in a derivative of each input.
            for i in [0, 2] {
                let mut coefficients = [0.0; 10];
                coefficients[i] = bad;
                let mut moved = positions.clone();
                moved[1][0] += Jet::from_taylor(coefficients);
                assert!(run(&moved, &charges), "position coefficient {i} = {bad}");
                let mut charged = charges.clone();
                charged[2] += Jet::from_taylor(coefficients);
                assert!(run(&positions, &charged), "charge coefficient {i} = {bad}");
            }
        }
    }
}
