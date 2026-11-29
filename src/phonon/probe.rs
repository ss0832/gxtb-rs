// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Displacement PROBES for the anharmonic force constants: the machinery that
//! lets `Φ⁽³⁾` and `Φ⁽⁴⁾` be asked for a BLOCK or for an ARBITRARY DIRECTION
//! instead of only for the whole tensor.
//!
//! # Why this exists
//!
//! The full tensors are expensive and, for most consumers, mostly waste.
//! `Φ⁽³⁾` costs `2 × 3·N_primitive` analytic supercell Hessians and `Φ⁽⁴⁾`
//! costs `1 + 2·n + 4·binom(n,2)` of them; a three-phonon or four-phonon
//! solver, on the other hand, almost never wants the Cartesian tensor. It
//! wants the derivative of the dynamical matrix along ONE displacement
//! pattern — a phonon eigenvector, a symmetry mode, a soft-mode direction —
//! and that object costs TWO Hessians whatever the cell size:
//!
//! ```text
//!     Φ⁽³⁾[v; i, j] = Σ_c v_c ∂³E/∂u_c ∂u_i ∂u_j = ∂/∂v ( H_ij )
//! ```
//!
//! The saving is exact, not an approximation: the directional derivative of
//! the analytic Hessian IS the contraction of the third derivative with `v`,
//! so one probe replaces the whole `Σ_c v_c (…)` sum over columns that were
//! each computed separately and then thrown away.
//!
//! Blocks are the same idea one step weaker: each first-index column is an
//! independent pair of displaced Hessians, so a caller who needs three atoms'
//! columns pays for three, not for all of them. Restricting the block is
//! EXACT for the entries it returns.
//!
//! # What a restricted request costs in DIAGNOSTICS, said out loud
//!
//! The full tensor's integrability residual compares `Φ(c; c′, j)` against
//! `Φ(c′; c, j)`, which needs BOTH first-index columns. A block that contains
//! only one of a pair cannot check it, and a direction probe cannot check it
//! at all unless the caller supplied a second probe that reaches the same
//! slot. So every restricted result reports HOW MANY index pairs its residual
//! actually covered, and a coverage of zero is said in a warning rather than
//! reported as a residual of `0.0` — an unchecked quantity and a quantity
//! that checked out are not the same thing, and `0.0` reads like the second.
//!
//! The QUARTIC route carries the same measurement one index further:
//! `Φ⁽⁴⁾(c, c′; c″, j) = Φ⁽⁴⁾(c, c″; c′, j)` is computable whenever a request
//! contains the two pairs `(c, c′)` and `(c, c″)`, and
//! [`quartic_integrability_coverage`] runs it with the same coverage
//! bookkeeping. Before the block route reported no coverage marker
//! at all, so a `Φ⁽⁴⁾` request that had checked nothing was indistinguishable
//! from one that had checked out — the failure this type exists to prevent,
//! reintroduced by omission rather than by a wrong number.
//!
//! The acoustic sum rule needs no pairing (it is a row sum over the third
//! index) and is therefore available on every request, full or restricted.
//!
//! # Amplitude convention
//!
//! A probe direction carries an arbitrary amplitude. The finite difference is
//! taken along the NORMALISED direction at the requested step `h` — so `h` is
//! always a displacement in bohr, whatever the caller's normalisation — and
//! the result is then scaled by `‖v‖`, which is the chain rule for
//! `∂/∂v = ‖v‖ ∂/∂v̂`. A caller who passes a unit vector therefore gets the
//! derivative per bohr of displacement along it, and a caller who passes a
//! mass-weighted eigenvector gets the derivative per unit of ITS amplitude.
//! Both are honest; the convention is stated here so neither is a surprise.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::Lattice;

/// Which displacement pattern an anharmonic force constant is differentiated
/// along.
#[derive(Clone, Debug, PartialEq)]
pub enum DisplacementProbe {
    /// One HOME-cell Cartesian coordinate `3κ+β`. Reproduces exactly the row
    /// the full tensor stores at that index (the home cell is the first block
    /// of the supercell layout, so this is the unit vector `e_{3κ+β}`).
    Coordinate(usize),
    /// An arbitrary displacement pattern over the WHOLE supercell, length
    /// `3·N_super`. This is the mode-resolved probe: pass a phonon
    /// eigenvector and the result is that mode's anharmonic coupling matrix.
    Direction(Vec<f64>),
}

impl DisplacementProbe {
    /// The probe as a supercell displacement vector, together with its norm.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] when a coordinate is outside the home
    /// block, when a direction has the wrong length or a non-finite entry, or
    /// when a direction is the zero vector (which has no direction and would
    /// silently return the zero matrix). Also when the two SIZES are
    /// inconsistent (`home_coordinates > supercell_dof`), which no in-crate
    /// caller produces but which this `pub fn` must not answer with a panic —
    /// the home block is a SUBSET of the supercell DOF by construction, so a
    /// caller that says otherwise has a broken supercell, and writing
    /// `direction[coordinate]` on the strength of the home bound alone would
    /// index out of range (a review, L6).
    pub fn resolve(
        &self,
        home_coordinates: usize,
        supercell_dof: usize,
    ) -> Result<(Vec<f64>, f64)> {
        if home_coordinates > supercell_dof {
            return Err(GxtbError::DimensionMismatch {
                context: "displacement probe: home block against supercell".to_string(),
                expected: format!("at most {supercell_dof} supercell coordinates"),
                actual: format!("{home_coordinates} home coordinates"),
            });
        }
        match self {
            Self::Coordinate(coordinate) => {
                if *coordinate >= home_coordinates {
                    return Err(GxtbError::InvalidInput(format!(
                        "displacement probe: home coordinate {coordinate} is outside the \
                         primitive cell's {home_coordinates} coordinates. Lattice translation \
                         makes every other column a relabeling of a home one, which is why the \
                         first index runs over the home cell only"
                    )));
                }
                let mut direction = vec![0.0; supercell_dof];
                direction[*coordinate] = 1.0;
                Ok((direction, 1.0))
            }
            Self::Direction(values) => {
                if values.len() != supercell_dof {
                    return Err(GxtbError::DimensionMismatch {
                        context: "displacement probe direction".to_string(),
                        expected: format!("{supercell_dof} supercell coordinates"),
                        actual: format!("{} components", values.len()),
                    });
                }
                if let Some((index, value)) =
                    values.iter().enumerate().find(|(_, v)| !v.is_finite())
                {
                    return Err(GxtbError::InvalidInput(format!(
                        "displacement probe: non-finite component {value} at index {index}"
                    )));
                }
                let norm = values.iter().fold(0.0_f64, |norm, value| norm.hypot(*value));
                if !norm.is_finite() {
                    return Err(GxtbError::InvalidInput(
                        "displacement probe norm exceeds the finite range".into(),
                    ));
                }
                if norm == 0.0 {
                    return Err(GxtbError::InvalidInput(
                        "displacement probe: the zero vector has no direction; a derivative \
                         along it would be reported as an identically zero matrix, which is \
                         indistinguishable from a correct answer"
                            .to_string(),
                    ));
                }
                Ok((values.clone(), norm))
            }
        }
    }

    /// A short label for reports and exports.
    pub fn label(&self) -> String {
        match self {
            Self::Coordinate(coordinate) => {
                format!(
                    "coordinate {coordinate} (atom {}, axis {})",
                    coordinate / 3,
                    coordinate % 3
                )
            }
            Self::Direction(values) => {
                let norm = values.iter().fold(0.0_f64, |norm, value| norm.hypot(*value));
                format!("direction of {} components, norm {norm:.6e}", values.len())
            }
        }
    }
}

/// The BvK supercell together with the displaced-Hessian evaluator every
/// anharmonic probe route shares.
///
/// Built once per run, so the supercell construction, the tightened SCF
/// options and the cell validation are not repeated per probe — and so that
/// the design §2.2 convergence verdict of every displaced Hessian is folded in
/// ONE place rather than being dropped in each caller.
pub struct SupercellDisplacements<'a> {
    calculator: &'a GxtbCalculator,
    molecule: Molecule,
    cell: Lattice,
    options: GeneratedScfOptions,
    home_coordinates: usize,
    supercell_dof: usize,
    /// Every displaced Hessian's response solve converged.
    converged: bool,
    /// The solver's own `WARNING [cpscf]` lines, deduplicated.
    warnings: Vec<String>,
    /// How many analytic supercell Hessians have been evaluated.
    evaluations: usize,
    #[cfg(test)]
    hessian_provider: Option<fn(&Molecule, &Molecule) -> Result<Matrix>>,
}

impl<'a> SupercellDisplacements<'a> {
    /// Build the supercell and validate the request.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for molecular input (the molecular
    /// anharmonic route is `--anharm`), for a step outside `0 < h < 0.1`
    /// bohr, or when the built supercell has lost its cell.
    pub fn new(
        calculator: &'a GxtbCalculator,
        primitive: &Molecule,
        replication: [usize; 3],
        scf_options: &GeneratedScfOptions,
        step: f64,
    ) -> Result<Self> {
        if primitive.cell().is_none() {
            return Err(GxtbError::InvalidInput(
                "periodic anharmonic force constants need periodic input (a cell); the \
                 molecular route is --anharm"
                    .to_string(),
            ));
        }
        if !(step.is_finite() && step > 0.0 && step < 0.1) {
            return Err(GxtbError::InvalidInput(format!(
                "anharmonic displacement step must satisfy 0 < h < 0.1 bohr, got {step}"
            )));
        }
        let supercell = crate::phonon::supercell::build_supercell(primitive, replication)?;
        let molecule = supercell.molecule;
        let cell = molecule
            .cell()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the BvK supercell lost its cell; anharmonic force constants are \
                     periodic-only"
                        .to_string(),
                )
            })?
            .clone();
        let supercell_dof = 3 * molecule.len();
        Ok(Self {
            calculator,
            molecule,
            cell,
            options: crate::phonon::dynmat::tightened_scf(scf_options),
            home_coordinates: 3 * primitive.len(),
            supercell_dof,
            converged: true,
            warnings: Vec::new(),
            evaluations: 0,
            #[cfg(test)]
            hessian_provider: None,
        })
    }

    #[cfg(test)]
    pub(super) fn with_hessian_provider(
        mut self,
        provider: fn(&Molecule, &Molecule) -> Result<Matrix>,
    ) -> Self {
        self.hessian_provider = Some(provider);
        self
    }

    /// Coordinates of the primitive cell — the range a
    /// [`DisplacementProbe::Coordinate`] may name.
    pub fn home_coordinates(&self) -> usize {
        self.home_coordinates
    }
    /// Supercell degrees of freedom — the length a
    /// [`DisplacementProbe::Direction`] must have.
    pub fn supercell_dof(&self) -> usize {
        self.supercell_dof
    }
    /// Analytic supercell Hessians evaluated so far.
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }
    /// Whether every displaced Hessian's response solve converged (design §2.2).
    pub fn converged(&self) -> bool {
        self.converged
    }
    /// The solver's warning lines, deduplicated.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// One analytic supercell Hessian at `Σ_p offsets[p] · direction[p]`.
    ///
    /// The displacements are summed, so a mixed stencil corner is one call.
    /// The design §2.2 verdict is folded into the builder rather than returned,
    /// because a caller that had to remember to fold it is a caller that will
    /// eventually forget.
    pub fn hessian_at(&mut self, shifts: &[(&[f64], f64)]) -> Result<Matrix> {
        let mut atoms = self.molecule.atoms().to_vec();
        for (direction, amount) in shifts {
            if direction.len() != self.supercell_dof {
                return Err(GxtbError::DimensionMismatch {
                    context: "displaced supercell shift".to_string(),
                    expected: format!("{} supercell coordinates", self.supercell_dof),
                    actual: format!("{} components", direction.len()),
                });
            }
            for (coordinate, value) in direction.iter().enumerate() {
                // Skip the exactly-zero components. This is a VALUE test, which
                // the crate forbids inside `Scalar`-generic bodies (it would
                // erase a Jet coefficient); here the operands are plain f64
                // POSITIONS, and the point is the opposite one — `x + 0.0`
                // turns `-0.0` into `+0.0`, so skipping is what keeps a unit
                // probe bit-identical to the single-coordinate stencil.
                if *value == 0.0 {
                    continue;
                }
                atoms[coordinate / 3].position[coordinate % 3] += amount * value;
            }
        }
        let shifted = Molecule::with_charge_and_multiplicity(
            atoms,
            self.molecule.total_charge(),
            self.molecule.spin_multiplicity(),
        )?
        .with_cell(self.cell.clone());
        #[cfg(test)]
        if let Some(provider) = self.hessian_provider {
            let hessian = provider(&self.molecule, &shifted)?;
            self.evaluations += 1;
            return Ok(hessian);
        }
        let report =
            crate::hessian::analytic_hessian_report(self.calculator, &shifted, &self.options)?;
        self.evaluations += 1;
        self.converged &= report.converged;
        for line in report.warnings {
            if !self.warnings.contains(&line) {
                self.warnings.push(line);
            }
        }
        Ok(report.cartesian)
    }
}

/// Worst acoustic-sum-rule residual of a differentiated Hessian: the row sums
/// over each Cartesian sub-axis of the LAST index, which a rigid translation
/// must leave invariant.
///
/// Available on every request, full or restricted, because it needs no index
/// pairing.
pub fn acoustic_residual(blocks: &[Matrix]) -> f64 {
    let mut worst = 0.0f64;
    for block in blocks {
        let dof = block.ncols();
        for i in 0..block.nrows() {
            for beta in 0..3 {
                let mut sum = 0.0;
                let mut column = beta;
                while column < dof {
                    sum += block[(i, column)];
                    column += 3;
                }
                if !(sum.abs() <= worst) {
                    worst = sum.abs();
                }
            }
        }
    }
    worst
}

/// How much of an integrability (mixed-partial) check a restricted request was
/// able to perform.
///
/// `checked = 0` means the residual is UNDEFINED, not zero — the distinction
/// this type exists to preserve. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegrabilityCoverage {
    /// Worst measured deviation over the pairs that could be checked.
    pub residual: f64,
    /// How many index pairs were compared.
    pub checked: usize,
}

impl IntegrabilityCoverage {
    /// `None` when nothing could be checked, so a caller cannot mistake an
    /// unchecked request for a clean one.
    pub fn value(&self) -> Option<f64> {
        (self.checked > 0).then_some(self.residual)
    }
}

/// The mixed-partial residual over whichever first-index pairs the request
/// actually contains: `|Φ(c; c′, j) − Φ(c′; c, j)|` for every pair of probes
/// that are BOTH plain home coordinates.
///
/// A direction probe is skipped: its first index is a linear combination, so
/// the transposed slot it would have to be compared against is not one of the
/// stored columns unless the caller happened to supply it, and pretending
/// otherwise would compare two different objects.
///
/// # Only UNORDERED pairs of DISTINCT coordinates are counted
///
/// The pair `(c, c)` — a probe against itself, which the naive double loop
/// reaches whenever the request contains any coordinate probe at all —
/// compares `blocks[p][(c, j)]` with the SAME entry of the SAME block and is
/// therefore exactly zero by construction. Counting it made a request of ONE
/// coordinate probe report `checked = 3·N_super` and `residual = 0.0`, i.e.
/// [`IntegrabilityCoverage::value`] returned `Some(0.0)` — a clean verdict on
/// a request where nothing was cross-checked, which is precisely the
/// confusion this type exists to prevent (a review). The ordered pair
/// `(c′, c)` is the same comparison as `(c, c′)` up to the sign inside the
/// absolute value, so it adds no information either and only inflates
/// `checked`. Hence `p < q` and `c ≠ c′`.
pub fn integrability_coverage(
    probes: &[DisplacementProbe],
    blocks: &[Matrix],
) -> IntegrabilityCoverage {
    let mut residual = 0.0f64;
    let mut checked = 0usize;
    for (p, (left, left_block)) in probes.iter().zip(blocks.iter()).enumerate() {
        let DisplacementProbe::Coordinate(c) = left else {
            continue;
        };
        for (right, right_block) in probes.iter().zip(blocks.iter()).skip(p + 1) {
            let DisplacementProbe::Coordinate(c_prime) = right else {
                continue;
            };
            if c_prime == c {
                continue;
            }
            // A mis-shaped block cannot be compared. Both functions are `pub`,
            // so the row index is bounds-checked rather than trusted; skipping
            // leaves `checked` at zero, which reads as UNCHECKED — the safe
            // reading — instead of panicking out of a library call.
            if *c_prime >= left_block.nrows() || *c >= right_block.nrows() {
                continue;
            }
            for j in 0..left_block.ncols() {
                let deviation = (left_block[(*c_prime, j)] - right_block[(*c, j)]).abs();
                if !(deviation <= residual) {
                    residual = deviation;
                }
                checked += 1;
            }
        }
    }
    IntegrabilityCoverage { residual, checked }
}

/// The QUARTIC mixed-partial residual over whichever FIRST-INDEX PAIRS a
/// restricted `Φ⁽⁴⁾` request actually contains.
///
/// The full tensor measures
///
/// ```text
///     Φ⁽⁴⁾(c, c′; c″, j)  ==  Φ⁽⁴⁾(c, c″; c′, j)
/// ```
///
/// and that comparison is the whole point of having one: `c′` is an index the
/// FINITE DIFFERENCE produced and `c″` one the ANALYTIC HESSIAN produced, so
/// exchanging them asks whether the two routes describe the same fourth
/// derivative. The `(c, c′)` symmetry, by contrast, is built into the stencil
/// and would be satisfied by an arbitrarily wrong Hessian.
///
/// A BLOCK request can run exactly that comparison whenever it contains the
/// two pairs `(c, c′)` and `(c, c″)` — one shared first coordinate and two
/// different partners. `blocks[p]` is then the left-hand side at row `c″` and
/// `blocks[q]` the right-hand side at row `c′`. A request that contains no such
/// two entries checks NOTHING, and [`IntegrabilityCoverage::value`] returns
/// `None` there rather than `0.0`.
///
/// # What is deliberately NOT counted
///
/// - **A pair containing a direction probe.** Its first index is a linear
///   combination, so the transposed slot it would have to be compared against
///   is not one of the stored rows unless the caller happened to supply it.
/// - **Two entries naming the SAME unordered pair** (`(c, c′)` twice, or
///   `(c, c′)` and `(c′, c)`, which the symmetric stencil makes the same
///   object). There `c′ == c″`, so both sides of the identity are the same
///   entry of the same-valued block and the comparison is exactly zero by
///   construction. Counting that shape is precisely the bug an audit found in
///   the cubic sibling — a lone probe reported
///   `checked = 3·N_super, residual = 0.0`, i.e. a PASSING identity that was
///   never evaluated. A self-pair is not a check, and neither is the same
///   ordered comparison counted twice, which is why the entry loop is `p < q`.
///
/// A DIAGONAL entry `(c, c)` is not excluded: paired with `(c, c″)` it gives
/// the genuine comparison `Φ(c, c; c″, j) == Φ(c, c″; c, j)`, whose two sides
/// come from two different stencils (three-point and four-corner).
pub fn quartic_integrability_coverage(
    pairs: &[(DisplacementProbe, DisplacementProbe)],
    blocks: &[Matrix],
) -> IntegrabilityCoverage {
    // The first-index pair each entry names, or `None` when either probe is a
    // direction (no nameable first index).
    let named: Vec<Option<(usize, usize)>> = pairs
        .iter()
        .map(|(left, right)| match (left, right) {
            (DisplacementProbe::Coordinate(a), DisplacementProbe::Coordinate(b)) => Some((*a, *b)),
            _ => None,
        })
        .collect();

    let entries = pairs.len().min(blocks.len());
    let mut residual = 0.0f64;
    let mut checked = 0usize;
    for p in 0..entries {
        let Some((a, b)) = named[p] else { continue };
        for q in (p + 1)..entries {
            let Some((d, e)) = named[q] else { continue };
            // Find a shared first coordinate `c` whose two partners DIFFER.
            // When the two entries name the same unordered pair every choice
            // of `c` gives equal partners, so `find_map` yields `None` and the
            // pair contributes nothing — the self-pair exclusion, stated as a
            // property of the indices rather than as a special case.
            let Some((c_prime, c_second)) =
                [(a, b), (b, a)].into_iter().find_map(|(c, partner)| {
                    let other = if d == c {
                        e
                    } else if e == c {
                        d
                    } else {
                        return None;
                    };
                    (other != partner).then_some((partner, other))
                })
            else {
                continue;
            };
            let (left_block, right_block) = (&blocks[p], &blocks[q]);
            if c_second >= left_block.nrows() || c_prime >= right_block.nrows() {
                continue;
            }
            for j in 0..left_block.ncols() {
                let deviation = (left_block[(c_second, j)] - right_block[(c_prime, j)]).abs();
                if !(deviation <= residual) {
                    residual = deviation;
                }
                checked += 1;
            }
        }
    }
    IntegrabilityCoverage { residual, checked }
}

#[cfg(test)]
mod coverage_tests {
    use super::*;

    /// A request that cannot cross-check anything must report `checked = 0`,
    /// so [`IntegrabilityCoverage::value`] is `None` and an UNCHECKED residual
    /// cannot read as a clean one.
    ///
    /// The lone-coordinate case is the one that regressed: the self-pair
    /// `(c, c)` compares an entry with itself, so before this was excluded the
    /// coverage came back as `Some(0.0)` — the exact reading the module docs
    /// promise is impossible.
    #[test]
    fn a_request_that_pairs_with_nothing_checks_nothing() {
        let mut block = Matrix::zeros(6, 6);
        for i in 0..6 {
            for j in 0..6 {
                block[(i, j)] = (i * 6 + j) as f64;
            }
        }
        for probes in [
            vec![DisplacementProbe::Coordinate(0)],
            vec![DisplacementProbe::Direction(vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ])],
            // The same home coordinate twice is still one column, so the pair
            // it forms is the trivial one.
            vec![
                DisplacementProbe::Coordinate(2),
                DisplacementProbe::Coordinate(2),
            ],
        ] {
            let blocks: Vec<Matrix> = probes.iter().map(|_| block.clone()).collect();
            let coverage = integrability_coverage(&probes, &blocks);
            assert_eq!(
                coverage.checked, 0,
                "{probes:?} cross-checks nothing, so its coverage must be zero"
            );
            assert!(
                coverage.value().is_none(),
                "an unchecked integrability residual must not read as a clean one"
            );
        }
    }

    /// Two DISTINCT coordinate probes do form one unordered pair, and the
    /// residual it measures is a real number: a deliberately broken pair of
    /// blocks must come back non-zero, or the check would be decoration.
    #[test]
    fn two_distinct_coordinates_form_one_pair_and_measure_it() {
        let dof = 6usize;
        let mut left = Matrix::zeros(dof, dof);
        let mut right = Matrix::zeros(dof, dof);
        // Consistent columns: left[(1, j)] == right[(0, j)] for every j.
        for j in 0..dof {
            left[(1, j)] = 0.5 * j as f64;
            right[(0, j)] = 0.5 * j as f64;
        }
        let probes = vec![
            DisplacementProbe::Coordinate(0),
            DisplacementProbe::Coordinate(1),
        ];
        let clean = integrability_coverage(&probes, &[left.clone(), right.clone()]);
        assert_eq!(clean.checked, dof, "one unordered pair, one column each");
        assert_eq!(clean.value(), Some(0.0));

        // Break exactly one entry: the residual must see it.
        right[(0, 3)] += 0.25;
        let broken = integrability_coverage(&probes, &[left, right]);
        assert_eq!(broken.checked, dof);
        assert_eq!(
            broken.value(),
            Some(0.25),
            "the coverage does not measure the mismatch it exists to find"
        );
    }

    /// The QUARTIC coverage, on every shape that must report `checked = 0`.
    ///
    /// The last two are the ones the cubic sibling's audited bug would have
    /// mishandled: the same unordered pair asked for twice, in either order,
    /// is ONE object, so the identity it would form compares an entry with
    /// itself and is zero by construction.
    #[test]
    fn a_quartic_request_that_pairs_with_nothing_checks_nothing() {
        let mut block = Matrix::zeros(6, 6);
        for i in 0..6 {
            for j in 0..6 {
                block[(i, j)] = (i * 6 + j) as f64;
            }
        }
        let axis = |c: usize| {
            let mut v = vec![0.0; 6];
            v[c] = 1.0;
            DisplacementProbe::Direction(v)
        };
        for pairs in [
            // One pair: nothing to exchange with.
            vec![(
                DisplacementProbe::Coordinate(0),
                DisplacementProbe::Coordinate(1),
            )],
            // Two pairs with NO shared first coordinate.
            vec![
                (
                    DisplacementProbe::Coordinate(0),
                    DisplacementProbe::Coordinate(1),
                ),
                (
                    DisplacementProbe::Coordinate(2),
                    DisplacementProbe::Coordinate(3),
                ),
            ],
            // Directions carry no nameable first index, even when they are
            // numerically the unit vectors of coordinates that would pair.
            vec![(axis(0), axis(1)), (axis(0), axis(2))],
            // The SAME unordered pair twice.
            vec![
                (
                    DisplacementProbe::Coordinate(0),
                    DisplacementProbe::Coordinate(1),
                ),
                (
                    DisplacementProbe::Coordinate(0),
                    DisplacementProbe::Coordinate(1),
                ),
            ],
            // ... and the same pair with its two probes swapped, which the
            // symmetric stencil makes the same object.
            vec![
                (
                    DisplacementProbe::Coordinate(0),
                    DisplacementProbe::Coordinate(1),
                ),
                (
                    DisplacementProbe::Coordinate(1),
                    DisplacementProbe::Coordinate(0),
                ),
            ],
            // A diagonal pair asked for twice.
            vec![
                (
                    DisplacementProbe::Coordinate(2),
                    DisplacementProbe::Coordinate(2),
                ),
                (
                    DisplacementProbe::Coordinate(2),
                    DisplacementProbe::Coordinate(2),
                ),
            ],
        ] {
            let blocks: Vec<Matrix> = pairs.iter().map(|_| block.clone()).collect();
            let coverage = quartic_integrability_coverage(&pairs, &blocks);
            assert_eq!(
                coverage.checked, 0,
                "{pairs:?} cross-checks nothing, so its coverage must be zero"
            );
            assert!(
                coverage.value().is_none(),
                "an unchecked quartic integrability residual must not read as a clean one"
            );
        }
    }

    /// Two pairs sharing ONE first coordinate do form the exchange, and the
    /// residual measures it: a deliberately broken entry must come back at its
    /// own size, or the check would be decoration.
    #[test]
    fn a_shared_first_coordinate_forms_the_quartic_exchange_and_measures_it() {
        let dof = 6usize;
        // Entries (0, 1) and (0, 2): the identity is
        // Phi(0,1; 2, j) == Phi(0,2; 1, j).
        let mut first = Matrix::zeros(dof, dof);
        let mut second = Matrix::zeros(dof, dof);
        for j in 0..dof {
            first[(2, j)] = 0.25 * j as f64;
            second[(1, j)] = 0.25 * j as f64;
        }
        let pairs = vec![
            (
                DisplacementProbe::Coordinate(0),
                DisplacementProbe::Coordinate(1),
            ),
            (
                DisplacementProbe::Coordinate(0),
                DisplacementProbe::Coordinate(2),
            ),
        ];
        let clean = quartic_integrability_coverage(&pairs, &[first.clone(), second.clone()]);
        assert_eq!(clean.checked, dof, "one exchange, one column each");
        assert_eq!(clean.value(), Some(0.0));

        second[(1, 4)] += 0.125;
        let broken = quartic_integrability_coverage(&pairs, &[first, second]);
        assert_eq!(broken.checked, dof);
        assert_eq!(
            broken.value(),
            Some(0.125),
            "the quartic coverage does not measure the mismatch it exists to find"
        );
    }

    /// A DIAGONAL pair against an off-diagonal one sharing its coordinate is a
    /// real exchange — and the one that spans two DIFFERENT stencils (the
    /// three-point second difference against the four-corner one), which is
    /// the strongest form this check takes.
    #[test]
    fn a_diagonal_pair_still_forms_an_exchange_with_a_partner() {
        let dof = 6usize;
        // Entries (1, 1) and (1, 4): Phi(1,1; 4, j) == Phi(1,4; 1, j).
        let mut diagonal = Matrix::zeros(dof, dof);
        let mut mixed = Matrix::zeros(dof, dof);
        for j in 0..dof {
            diagonal[(4, j)] = 1.5 - 0.1 * j as f64;
            mixed[(1, j)] = 1.5 - 0.1 * j as f64;
        }
        let pairs = vec![
            (
                DisplacementProbe::Coordinate(1),
                DisplacementProbe::Coordinate(1),
            ),
            (
                DisplacementProbe::Coordinate(1),
                DisplacementProbe::Coordinate(4),
            ),
        ];
        let coverage = quartic_integrability_coverage(&pairs, &[diagonal.clone(), mixed.clone()]);
        assert_eq!(coverage.checked, dof);
        assert_eq!(coverage.value(), Some(0.0));

        mixed[(1, 0)] = 0.0;
        let broken = quartic_integrability_coverage(&pairs, &[diagonal, mixed]);
        assert_eq!(broken.value(), Some(1.5));
    }

    /// A `pub fn` may not panic on an inconsistent request: a home block larger
    /// than the supercell it is supposed to sit inside is a typed refusal, not
    /// an out-of-range write into `direction` (a review, L6).
    #[test]
    fn resolving_against_an_impossible_supercell_is_a_typed_refusal() {
        let probe = DisplacementProbe::Coordinate(5);
        let error = probe
            .resolve(9, 6)
            .expect_err("a home block cannot be larger than the supercell");
        assert!(
            matches!(error, GxtbError::DimensionMismatch { .. }),
            "expected a dimension refusal, got {error}"
        );
        // The consistent request still answers, so the guard is not a blanket
        // refusal.
        let (direction, norm) = probe
            .resolve(6, 12)
            .expect("a home coordinate of a real request");
        assert_eq!(direction.len(), 12);
        assert_eq!(norm, 1.0);
        assert_eq!(direction[5], 1.0);
    }
}
