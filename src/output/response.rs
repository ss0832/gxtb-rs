// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `--response-save`: first-order response quantities as `numpy.loadtxt`-able
//! text files with self-describing `#` headers.
//!
//! Three files, `<prefix>` from the CLI:
//! - `<prefix>.uf.txt`    — `U^{F_κ}` amplitudes per field axis (and per spin
//!   for open shells). Stored as FULL `norb × norb` matrices with the
//!   occ-virt block filled at `U[(a, i)]`, `a ∈ virt, i ∈ occ` (row = orbital
//!   a, column = orbital i) — the solver's native layout, exported verbatim.
//! - `<prefix>.dpdf.txt`  — `dP_total/dF_κ`, three `nao × nao` AO matrices.
//! - `<prefix>.dpdr.txt`  — `dP/dR_a`, `3N` AO matrices, `a = 3·atom + axis`
//!   (closed shell only; the caller reports the skip otherwise).
//!
//! `numpy.loadtxt(path).reshape(shape)` restores each array; the shape line in
//! the header states it exactly.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;
use crate::response::polarizability::FieldResponse;

const AXES: [&str; 3] = ["Fx", "Fy", "Fz"];

/// Write the field response files; returns the paths written.
pub fn write_field_response(prefix: &Path, response: &FieldResponse) -> Result<Vec<PathBuf>> {
    let mut written = Vec::new();

    let uf_path = with_suffix(prefix, "uf.txt");
    let mut uf = String::new();
    match (&response.u_restricted, &response.u_alpha, &response.u_beta) {
        (Some(u), _, _) => {
            let norb = u.first().map(|m| m.nrows()).unwrap_or(0);
            header(
                &mut uf,
                "U^F occ-virt amplitudes (restricted channel)",
                &format!("3 x {norb} x {norb} (field axis major)"),
                "U[(a, i)] nonzero for a in virt, i in occ; row = orbital a, col = orbital i",
            );
            for (axis, matrix) in AXES.iter().zip(u.iter()) {
                uf.push_str(&format!("# axis {axis}\n"));
                push_matrix(&mut uf, matrix)?;
            }
        }
        (None, Some(alpha), Some(beta)) => {
            let norb = alpha.first().map(|m| m.nrows()).unwrap_or(0);
            header(
                &mut uf,
                "U^F occ-virt amplitudes (unrestricted, alpha then beta)",
                &format!("2 x 3 x {norb} x {norb} (spin, then field axis major)"),
                "U[(a, i)] nonzero for a in virt, i in occ; row = orbital a, col = orbital i",
            );
            for (spin, set) in [("alpha", alpha), ("beta", beta)] {
                for (axis, matrix) in AXES.iter().zip(set.iter()) {
                    uf.push_str(&format!("# spin {spin}, axis {axis}\n"));
                    push_matrix(&mut uf, matrix)?;
                }
            }
        }
        _ => {
            return Err(GxtbError::InvalidInput(
                "field response carries neither a restricted nor a full per-spin \
                 amplitude set"
                    .to_string(),
            ));
        }
    }
    write_file(&uf_path, &uf)?;
    written.push(uf_path);

    let dpdf_path = with_suffix(prefix, "dpdf.txt");
    let mut dpdf = String::new();
    let nao = response.dp_dfield.first().map(|m| m.nrows()).unwrap_or(0);
    header(
        &mut dpdf,
        "dP_total/dF (AO density derivative per unit field; total = alpha+beta)",
        &format!("3 x {nao} x {nao} (field axis major)"),
        "AO order = shells in order, m = -l..+l ascending within a shell",
    );
    for (axis, matrix) in AXES.iter().zip(response.dp_dfield.iter()) {
        dpdf.push_str(&format!("# axis {axis}\n"));
        push_matrix(&mut dpdf, matrix)?;
    }
    write_file(&dpdf_path, &dpdf)?;
    written.push(dpdf_path);

    Ok(written)
}

/// Write the `dP/dR` file; returns the path written.
pub fn write_density_geometry(prefix: &Path, responses: &[Matrix]) -> Result<PathBuf> {
    let path = with_suffix(prefix, "dpdr.txt");
    let nao = responses.first().map(|m| m.nrows()).unwrap_or(0);
    let mut text = String::new();
    header(
        &mut text,
        "dP/dR (relaxed AO density geometry derivative, closed shell)",
        &format!(
            "{} x {nao} x {nao} (coordinate major, a = 3*atom + axis)",
            responses.len()
        ),
        "AO order = shells in order, m = -l..+l ascending within a shell; \
         includes the occ-occ metric term (full derivative of the converged P)",
    );
    for (coordinate, matrix) in responses.iter().enumerate() {
        text.push_str(&format!(
            "# coordinate {coordinate} (atom {}, axis {})\n",
            coordinate / 3,
            coordinate % 3
        ));
        push_matrix(&mut text, matrix)?;
    }
    write_file(&path, &text)?;
    Ok(path)
}

fn header(out: &mut String, what: &str, shape: &str, convention: &str) {
    out.push_str(&format!("# gxtb-rs response export: {what}\n"));
    out.push_str(&format!("# shape: {shape}\n"));
    out.push_str(&format!("# convention: {convention}\n"));
    out.push_str("# load with: numpy.loadtxt(path).reshape(shape)\n");
}

fn push_matrix(out: &mut String, matrix: &Matrix) -> Result<()> {
    for row in 0..matrix.nrows() {
        for column in 0..matrix.ncols() {
            let value = matrix[(row, column)];
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "response export hit a non-finite value ({value}); refusing to write"
                )));
            }
            if column > 0 {
                out.push(' ');
            }
            out.push_str(&format!("{value:?}"));
        }
        out.push('\n');
    }
    Ok(())
}

fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut name = prefix.file_name().unwrap_or_default().to_os_string();
    if name.is_empty() {
        name = std::ffi::OsString::from("response");
    }
    name.push(".");
    name.push(suffix);
    prefix.with_file_name(name)
}

fn write_file(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    file.write_all(text.as_bytes())?;
    file.flush()?;
    Ok(())
}
