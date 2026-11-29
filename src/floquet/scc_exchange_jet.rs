// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Exact mixed derivative of the time-odd exchange energy at zero magnetic field.
//! The evaluated stage is homogeneous quadratic in each of S and Im(P), and linear in its kernel tables.
//! The field-free exchange functional is from Froitzheim et al. (2025), DOI 10.26434/chemrxiv-2025-bjxvt. Polarizing its complex-density extension is a project derivation documented in docs/floquet-validation.md.

use crate::Result;
use crate::jet::Jet;
use crate::magnetic::scf_complex::{ComplexMatrix, complex_unified_exchange};
use crate::matrix::Matrix;
use crate::response::strain_frozen::{JetMat, SpinFlipJetFrame, StageTables};

type J = Jet<2, 2, 6>;
const POWERS: [[u8; 2]; 4] = [[0, 0], [1, 0], [0, 1], [1, 1]];

fn polarize(a: &Matrix, b: &Matrix, same: bool) -> Result<Vec<(Matrix, f64)>> {
    if same {
        return Ok(vec![(a.clone(), 1.)]);
    }
    let mut plus = a.clone();
    plus.add_scaled_assign(b, 1.)?;
    let mut minus = a.clone();
    minus.add_scaled_assign(b, -1.)?;
    Ok(vec![(plus, 0.25), (minus, -0.25)])
}

fn term(
    slots: [usize; 5],
    s: &[StageTables],
    p: &[Matrix],
    shells: &[usize],
    atoms: &[usize],
) -> Result<f64> {
    let [s1, s2, p1, p2, k] = slots;
    if p[p1].max_abs() == 0.
        || p[p2].max_abs() == 0.
        || s[s1].overlap.max_abs() == 0.
        || s[s2].overlap.max_abs() == 0.
    {
        return Ok(0.);
    }
    let t = &s[k];
    if k != 0
        && t.g_shell.max_abs() == 0.
        && t.k_atom.max_abs() == 0.
        && t.lambda.max_abs() == 0.
        && t.ri.iter().all(|v| *v == 0.)
    {
        return Ok(0.);
    }
    let mut value = 0.;
    let densities = polarize(&p[p1], &p[p2], p1 == p2)?;
    let zero = Matrix::zeros(p[0].nrows(), p[0].ncols());
    for (metric, ws) in polarize(&s[s1].overlap, &s[s2].overlap, s1 == s2)? {
        let overlap = ComplexMatrix::from_real(metric);
        for (imag, wp) in &densities {
            let density = ComplexMatrix {
                re: zero.clone(),
                im: imag.clone(),
            };
            value += ws
                * wp
                * complex_unified_exchange(
                    &density, &overlap, &t.g_shell, &t.k_atom, &t.lambda, &t.ri, shells, atoms,
                )?
                .energy;
        }
    }
    Ok(value)
}

/// Return the coefficient of x*y. Polarization identities differentiate the exchange polynomial at its exact inputs.
pub(super) fn mixed(
    frame: &SpinFlipJetFrame<'_, 2, 2, 6>,
    imag: &JetMat<J>,
    shells: &[usize],
    need_first: bool,
) -> Result<(f64, f64)> {
    let Some(atoms) = frame.ao_atom() else {
        return Ok((0., 0.));
    };
    let mut tables = Vec::new();
    let mut p = Vec::new();
    for power in POWERS {
        tables.push(frame.tables(&power)?);
        let mut slot = Matrix::zeros(imag.len(), imag.len());
        for i in 0..imag.len() {
            for j in 0..imag.len() {
                slot[(i, j)] = imag[i][j].derivative(&power).unwrap();
            }
        }
        p.push(slot);
    }
    let mut value = 0.;
    // Assign the x and y derivatives to five separately linear factors, with both on the same factor when i==j.
    for i in 0..5 {
        for j in 0..5 {
            let mut slots = [0; 5];
            slots[i] += 1;
            slots[j] += 2;
            value += term(slots, &tables, &p, shells, atoms)?;
        }
    }
    let mut first = 0.;
    if need_first {
        for i in 0..5 {
            let mut slots = [0; 5];
            slots[i] = 1;
            first += term(slots, &tables, &p, shells, atoms)?;
        }
    }
    Ok((value, first))
}
