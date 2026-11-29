// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::io::{self, Write};

use gxtb_rs::error::{GxtbError, Result};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::phonon::cubic::{CubicForceConstants, CubicRoute};
use gxtb_rs::phonon::quartic::{QuarticForceConstants, QuarticRoute};
use gxtb_rs::response::cubic_force::AnalyticCubicForceConstants;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::AnalyticQuarticTensor;

struct LimitedWriter(usize);

impl Write for LimitedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.0 == 0 {
            return Err(io::Error::other("test output limit"));
        }
        let written = bytes.len().min(self.0);
        self.0 -= written;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn assert_export(
    export: impl Fn(f64) -> Result<String>,
    write: impl Fn(&mut dyn Write, f64) -> Result<()>,
    cubic: bool,
) {
    for threshold in [0.0, 0.2] {
        let mut bytes = Vec::new();
        write(&mut bytes, threshold).unwrap();
        let text = export(threshold).unwrap();
        assert_eq!(text.as_bytes(), bytes);
        let boundary = if cubic { "0 0 1" } else { "0 0 0 1" };
        let negative = if cubic { "0 1 2" } else { "0 0 1 2" };
        let tail = if cubic { "1 0 0" } else { "0 1 0 0" };
        let expected = [
            (boundary, "2.000000000000e-1"),
            (negative, "-3.000000000000e-1"),
            (tail, "4.000000000000e-1"),
        ];
        let lines: Vec<_> = text.lines().filter(|line| !line.starts_with('#')).collect();
        let first = if threshold > 0.0 { 1 } else { 0 };
        let expected: Vec<_> = expected[first..]
            .iter()
            .map(|(entry, value)| format!("{entry} {value}"))
            .collect();
        assert_eq!(lines, expected);
    }
    let mut bytes = Vec::new();
    assert!(matches!(
        write(&mut bytes, f64::NAN),
        Err(GxtbError::InvalidInput(_))
    ));
    assert!(bytes.is_empty());

    let text = export(0.0).unwrap();
    let body = text.find("\n0 0").unwrap() + 1;
    assert!(matches!(
        write(&mut LimitedWriter(body + 1), 0.0),
        Err(GxtbError::Io(error)) if error.to_string() == "test output limit"
    ));
}

#[test]
fn all_four_force_constant_exports_stream_with_original_order_and_precision() {
    let mut cubic_values = vec![vec![vec![0.0; 3]; 3]; 3];
    cubic_values[0][0][1] = 0.2;
    cubic_values[0][1][2] = -0.3;
    cubic_values[1][0][0] = 0.4;
    let mut periodic_cubic_values = vec![Matrix::zeros(3, 3); 3];
    periodic_cubic_values[0][(0, 1)] = 0.2;
    periodic_cubic_values[0][(1, 2)] = -0.3;
    periodic_cubic_values[1][(0, 0)] = 0.4;
    let cubic = AnalyticCubicForceConstants {
        cartesian: cubic_values,
        permutation_asymmetry: 0.0,
        translation_residual: 0.0,
        evaluations: 3,
        solve_count: 3,
        converged: true,
        warnings: Vec::new(),
        provenance: Provenance::Analytic,
        overlap_cache: Default::default(),
    };
    let periodic_cubic = CubicForceConstants {
        constants: periodic_cubic_values,
        primitive_atoms: 1,
        replication: [1, 1, 1],
        permutation_residual: 0.0,
        converged: true,
        warnings: Vec::new(),
        acoustic_residual: 0.0,
        route: CubicRoute::Analytic,
        provenance: Provenance::Analytic,
    };
    let mut quartic_values = vec![0.0; 81];
    quartic_values[1] = 0.2;
    quartic_values[5] = -0.3;
    quartic_values[9] = 0.4;
    let mut periodic_quartic_values = vec![vec![Matrix::zeros(3, 3); 3]; 3];
    periodic_quartic_values[0][0][(0, 1)] = 0.2;
    periodic_quartic_values[0][0][(1, 2)] = -0.3;
    periodic_quartic_values[0][1][(0, 0)] = 0.4;
    let quartic = AnalyticQuarticTensor {
        ndof: 3,
        values: quartic_values,
        evaluations: 3,
        leg_solves: 3,
        pair_solves: 6,
        converged: true,
        max_residual: 0.0,
        provenance: Provenance::Analytic,
        permutation_samples: 0,
        permutation_asymmetry: 0.0,
        translation_residual: 0.0,
        warnings: Vec::new(),
    };
    let periodic_quartic = QuarticForceConstants {
        constants: periodic_quartic_values,
        primitive_atoms: 1,
        replication: [1, 1, 1],
        route: QuarticRoute::Analytic,
        provenance: Provenance::Analytic,
        permutation_residual: 0.0,
        acoustic_residual: 0.0,
        hessian_evaluations: 0,
        quadruple_evaluations: 3,
        converged: true,
        warnings: Vec::new(),
    };
    assert_export(
        |t| cubic.export_text(t),
        |w, t| cubic.write_text(w, t),
        true,
    );
    assert_export(
        |t| periodic_cubic.export_text(t),
        |w, t| periodic_cubic.write_text(w, t),
        true,
    );
    assert_export(
        |t| quartic.export_text(t),
        |w, t| quartic.write_text(w, t),
        false,
    );
    assert_export(
        |t| periodic_quartic.export_text(t),
        |w, t| periodic_quartic.write_text(w, t),
        false,
    );
}
