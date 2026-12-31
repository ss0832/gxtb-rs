// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Numerical Cartesian Hessian: central finite differences of the analytic
//! gradient. This is the finite-difference reference/fallback provider;
//! the default analytic route is assembled in `relaxed_total`.

use super::{HessianOptions, HessianReport};
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;

/// One displaced-geometry evaluation behind the numerical Hessian: the
/// gradient the central difference consumes, plus the RETURNED (never
/// sink-captured -- these run on rayon workers) verdict of the SCF it came
/// from.
struct DisplacedEvaluation {
    gradient: Vec<[f64; 3]>,
    /// The inner SCF's own convergence flag
    /// ([`crate::scf::ScfResult::converged`] / [`crate::scf::UnrestrictedScfResult::converged`]),
    /// NOT the outer q-vSZP self-consistent-charge loop's `scc_converged`
    /// (which `generate_qvszp_scf_state` already turns into a hard `Err` on
    /// non-convergence, rather than a value to check here).
    converged: bool,
    /// The last SCF cycle's `residual_rms` -- the only iterative-solve
    /// residual this route has to report (there is no CPHF solve).
    residual: f64,
    cycles: usize,
}

/// Numerical Cartesian Hessian TOGETHER WITH the convergence verdict of the
/// `6N` displaced SCFs it differentiates (design §2.2): this is a finite
/// difference of the analytic GRADIENT, so `converged` here answers "did
/// every displaced SCF behind this matrix converge", not any CPHF question --
/// this route runs no response solve at all. Every displaced SCF's verdict is
/// read from its RETURNED [`crate::integrals::GeneratedScfState`], never from
/// the warning sink: the `6N` evaluations run on rayon workers, and the
/// sink's thread-local capture would collect nothing while a real failure
/// still happened -- precisely the hole that once let a fallback route report
/// `converged = true` with `6N` unconverged solves behind it.
///
/// This is the real production entry point where a caller wants the verdict;
/// [`numerical_hessian`] is a thin wrapper that drops it.
pub fn numerical_hessian_report(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &HessianOptions,
) -> Result<HessianReport> {
    use rayon::prelude::*;
    if !(options.step_bohr.is_finite() && options.step_bohr > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "Hessian displacement step must be positive and finite, got {}",
            options.step_bohr
        )));
    }
    let nat = molecule.len();
    let n = 3 * nat;
    let step = options.step_bohr;

    // ★ This routine differentiates the ANALYTIC GRADIENT, so the displaced
    // states MUST carry the derivative buffers — without them
    // `calculate_with_generated_state` returns a gradient missing every
    // derivative-buffer channel, and the resulting "numerical Hessian" is
    // silently wrong rather than merely imprecise (measured: the largest
    // element off by 28% on a water cell, which is enough to make a correct
    // analytic Hessian look broken). The flag is therefore FORCED here instead
    // of trusted from the caller.
    //
    // Note the asymmetry with the FD FORCE/STRESS helpers
    // (`periodic_numerical_forces`, `periodic_numerical_stress`): those
    // differentiate the ENERGY, so they deliberately switch the buffers OFF as
    // an optimization. Same-looking API, opposite requirement — which is
    // exactly the trap this override closes.
    let scf_options = &{
        let mut forced = scf_options.clone();
        forced.include_derivative_buffers = true;
        forced
    };

    let displaced = |component: usize, sign: f64| -> Result<DisplacedEvaluation> {
        let atom = component / 3;
        let axis = component % 3;
        let mut atoms = molecule.atoms().to_vec();
        atoms[atom].position[axis] += sign * step;
        let mut shifted = Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )?;
        // The displacement probes the fixed-cell PES: without the lattice the
        // displaced gradients silently fall back to the molecular code path.
        if let Some(cell) = molecule.cell() {
            shifted.set_cell(Some(cell.clone()));
        }
        // `calculate_with_generated_state` (not `..._generated_scf`): the
        // latter builds this exact `GeneratedScfState` and immediately drops
        // it, which is how the per-displacement SCF verdict was unreachable
        // before. Holding onto it costs nothing extra -- it already existed.
        let (result, generated) =
            calculator.calculate_with_generated_state(&shifted, scf_options.clone())?;
        let (converged, residual, cycles) = match &generated.unrestricted_scf {
            Some(unrestricted) => (
                unrestricted.converged,
                unrestricted.history.last().map_or(0.0, |c| c.residual_rms),
                unrestricted.cycles,
            ),
            None => (
                generated.scf.converged,
                generated.scf.history.last().map_or(0.0, |c| c.residual_rms),
                generated.scf.cycles,
            ),
        };
        Ok(DisplacedEvaluation {
            gradient: result.gradient,
            converged,
            residual,
            cycles,
        })
    };

    let coordinate_label = |component: usize| -> String {
        let atom = component / 3;
        let axis = ["x", "y", "z"][component % 3];
        format!("R(atom {atom}, {axis})")
    };

    struct ColumnReport {
        column: Vec<f64>,
        converged: bool,
        residual: f64,
        /// The larger of the two displaced SCFs' cycle counts — the "how long
        /// did the worst solve behind this column run" partner of `residual`.
        cycles: usize,
        warnings: Vec<String>,
    }
    let columns = (0..n)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|&component| -> Result<ColumnReport> {
            let plus = displaced(component, 1.0)?;
            let minus = displaced(component, -1.0)?;
            let mut column = Vec::with_capacity(n);
            for atom in 0..nat {
                for axis in 0..3 {
                    column.push(
                        (plus.gradient[atom][axis] - minus.gradient[atom][axis]) / (2.0 * step),
                    );
                }
            }
            let mut warnings = Vec::new();
            for (side, evaluation) in [("+h", &plus), ("-h", &minus)] {
                if !evaluation.converged {
                    warnings.push(format!(
                        "WARNING [scf]: displaced SCF at {} ({side}) did not converge in {} \
                         cycles (numerical Hessian reference)",
                        coordinate_label(component),
                        evaluation.cycles
                    ));
                }
            }
            Ok(ColumnReport {
                column,
                converged: plus.converged && minus.converged,
                // `total_cmp`, not `f64::max`, which returns the other
                // argument when one side is NaN: the worst displaced-SCF
                // residual must carry through rather than report the finite side.
                residual: if plus.residual.total_cmp(&minus.residual).is_gt() {
                    plus.residual
                } else {
                    minus.residual
                },
                cycles: plus.cycles.max(minus.cycles),
                warnings,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut hessian = Matrix::zeros(n, n);
    let mut converged = true;
    let mut max_residual = 0.0_f64;
    let mut max_cycles = 0usize;
    let mut warnings = Vec::new();
    for (col, report) in columns.into_iter().enumerate() {
        for (row, &value) in report.column.iter().enumerate() {
            hessian[(row, col)] = value;
        }
        converged &= report.converged;
        if report.residual.total_cmp(&max_residual).is_gt() {
            max_residual = report.residual;
        }
        max_cycles = max_cycles.max(report.cycles);
        warnings.extend(report.warnings);
    }
    // MEASURED BEFORE the symmetrization, because the symmetrization destroys
    // it: the `3N` columns are independent central differences, so
    // `H_ab − H_ba` is the `O(h²)` truncation of two different differences of
    // the analytic gradient and is a real diagnostic of the step size — not a
    // defect of an assembly, which is what the same number means on the
    // analytic path (see `HessianReport::antisymmetry`).
    let mut antisymmetry = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            antisymmetry = antisymmetry.max((hessian[(a, b)] - hessian[(b, a)]).abs());
        }
    }
    hessian.symmetrize();
    // Convergence-report policy: emitted here (not sink-captured on a rayon
    // worker and re-emitted) so a caller reading stdout sees the same lines
    // the returned report carries -- nothing is swallowed. Silent when every
    // displaced SCF converged, which is every existing gate's geometry, so
    // this adds no output there.
    for line in &warnings {
        crate::diagnostics::warning_sink::emit(line);
    }
    // The iteration count is the WORST displaced SCF's cycle count, the partner
    // of `max_residual` (which is that same worst-case aggregate over the `6N`
    // solves). It used to be a hard-coded `0`, which
    // `Provenance::Unconverged`'s own docs read as "the producing path reports
    // convergence without an iteration count" -- untrue here, since every
    // displaced evaluation returns its `cycles`.
    let provenance = Provenance::from_convergence_with(
        Provenance::FiniteDifference { step },
        converged,
        max_residual,
        max_cycles,
    );
    Ok(HessianReport {
        cartesian: hessian,
        converged,
        warnings,
        max_cg_residual: max_residual,
        antisymmetry,
        provenance,
    })
}

/// [`numerical_hessian_report`] with the convergence verdict DROPPED, keeping
/// the historical bare-`Matrix` signature for existing callers (the CLI, the
/// Python bindings, `hessian::frozen_alpb_molecular`'s and
/// `hessian::relaxed_total`'s own reference legs, `hessian::periodic`). Every
/// one of those either only ever runs at geometries where the underlying SCFs
/// converge (a reference/cross-gate leg) or belongs to a file outside this
/// task's ownership; prefer [`numerical_hessian_report`] in new code.
pub fn numerical_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &HessianOptions,
) -> Result<Matrix> {
    Ok(numerical_hessian_report(calculator, molecule, scf_options, options)?.cartesian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    /// The FD Hessian must NOT depend on the caller's
    /// `include_derivative_buffers` flag: it differentiates the analytic
    /// gradient, so the buffers are forced on internally. Before that override
    /// a caller passing `false` got a silently WRONG matrix (largest element
    /// ~28% off), which is how a correct periodic analytic Hessian was made to
    /// look broken. Both spellings must now return the SAME matrix.
    #[test]
    fn numerical_hessian_ignores_the_callers_derivative_buffer_flag() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water");
        let hessian_options = HessianOptions {
            step_bohr: 5.0e-3,
            ..Default::default()
        };

        let mut with_buffers = GeneratedScfOptions::default();
        with_buffers.include_derivative_buffers = true;
        let mut without_buffers = with_buffers.clone();
        without_buffers.include_derivative_buffers = false;

        let a = numerical_hessian(&calculator, &molecule, &with_buffers, &hessian_options)
            .expect("hessian with buffers");
        let b = numerical_hessian(&calculator, &molecule, &without_buffers, &hessian_options)
            .expect("hessian without buffers");

        let mut max_dev = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                max_dev = max_dev.max((a[(i, j)] - b[(i, j)]).abs());
                max_ref = max_ref.max(a[(i, j)].abs());
            }
        }
        assert!(max_ref > 0.1, "reference Hessian vacuous: {max_ref:.3e}");
        assert!(
            max_dev == 0.0,
            "numerical Hessian depends on the caller's derivative-buffer flag: max dev \
             {max_dev:.3e} (max |H| {max_ref:.3e})"
        );
    }

    /// design §2.2 on the numerical engine: at a normal (converging) geometry
    /// `numerical_hessian_report` must report `converged = true` and
    /// `Provenance::FiniteDifference`, and the bare-`Matrix` wrapper must
    /// still return EXACTLY the report's matrix (a thin delegate, not a
    /// second computation). The `converged = false` branch this is the control
    /// for is
    /// [`the_numerical_report_reports_an_unconverged_displaced_scf`] below.
    #[test]
    fn numerical_hessian_report_converges_cleanly_and_matches_the_bare_wrapper() {
        use crate::response::perturbation::Provenance;
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water");
        let scf_options = GeneratedScfOptions::default();
        let hessian_options = HessianOptions {
            step_bohr: 5.0e-3,
            ..Default::default()
        };
        let report =
            numerical_hessian_report(&calculator, &molecule, &scf_options, &hessian_options)
                .expect("numerical hessian report");
        assert!(report.converged, "expected every displaced SCF to converge");
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert!(
            matches!(report.provenance, Provenance::FiniteDifference { step } if step == 5.0e-3),
            "{:?}",
            report.provenance
        );
        assert!(report.cartesian.data().iter().all(|v| v.is_finite()));

        let bare = numerical_hessian(&calculator, &molecule, &scf_options, &hessian_options)
            .expect("bare matrix");
        for (a, b) in bare.data().iter().zip(report.cartesian.data().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// NEGATIVE CONTROL: `converged = false` is
    /// REACHABLE, carries the warning lines, and hands `Provenance` the REAL
    /// cycle count.
    ///
    /// The gate above only ever exercised `converged = true`, so every
    /// assertion on this route would still have passed if the flag were
    /// hard-wired — and it nearly was: on the production path an unconverged
    /// displaced SCF is a hard `Err` inside `build_generated_cycle`, so the
    /// `false` branch could not be produced at all. The one opt-in that lets
    /// the state come back anyway is `permit_unconverged_scf`, and the recipe
    /// is:
    ///
    /// * `scf.max_cycles = 1` — the inner SCF cannot reach tolerance, so
    ///   `ScfResult::converged` is false and a real `cycles` count exists;
    /// * `permit_unconverged_scf = true` — the state is RETURNED instead of
    ///   becoming an error, which is what makes the branch reachable;
    /// * `iterate_qvszp_basis_charges = false` — the OUTER q-vSZP SCC loop
    ///   exits after one pass instead of failing its own `scc_max_cycles`
    ///   guard, which would abort the run before the flag could be read.
    ///
    /// The assertions that make it non-vacuous: the matrix is still finite and
    /// RETURNED (the policy forbids a silent wrong answer, not a flagged one),
    /// there is one warning line per displaced side that failed, and the
    /// provenance's `iterations` is NON-ZERO — the hard-coded `0` this test
    /// was written for would pass every other assertion here.
    #[test]
    fn the_numerical_report_reports_an_unconverged_displaced_scf() {
        use crate::response::perturbation::Provenance;
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let calculator = GxtbCalculator::new(parameters);
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.13, 1.43, 1.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [-0.17, -1.40, 1.05],
                },
            ],
            0,
        )
        .expect("water");
        let mut scf_options = GeneratedScfOptions::default();
        scf_options.scf.max_cycles = 1;
        scf_options.permit_unconverged_scf = true;
        scf_options.iterate_qvszp_basis_charges = false;
        let hessian_options = HessianOptions {
            step_bohr: 5.0e-3,
            ..Default::default()
        };

        let report =
            numerical_hessian_report(&calculator, &molecule, &scf_options, &hessian_options)
                .expect("a capped displaced SCF is reported, not refused");
        assert!(
            !report.converged,
            "a one-cycle displaced SCF was reported as converged"
        );
        assert!(
            report.cartesian.data().iter().all(|v| v.is_finite()),
            "the flagged matrix must still be finite and returned"
        );
        assert!(
            !report.warnings.is_empty(),
            "an unconverged displaced SCF produced no warning line"
        );
        for line in &report.warnings {
            assert!(
                line.starts_with("WARNING [scf]") && line.contains("did not converge"),
                "unexpected warning wording: {line}"
            );
        }
        match report.provenance {
            Provenance::Unconverged {
                residual,
                iterations,
            } => {
                assert!(residual.is_finite(), "residual {residual:?}");
                assert!(
                    iterations > 0,
                    "Provenance::Unconverged reports {iterations} iterations although every \
                     displaced evaluation returns its SCF cycle count"
                );
            }
            other => panic!("expected Provenance::Unconverged, got {other:?}"),
        }
    }
}
