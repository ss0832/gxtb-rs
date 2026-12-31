// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `--molden`: the converged wavefunction in Molden format (spherical basis).
//!
//! # What the conversion actually is
//!
//! The internal AO basis is metric-normalized real pure-spherical q-vSZP:
//! contraction coefficients over NORMALIZED cartesian primitives (that is what
//! `formula::overlap::primitive_overlap` multiplies in), combined by the
//! metric-normalized cartesian→spherical transform, m ascending `-l..+l`
//! within a shell. Molden's `[5D]/[7F]/[9G]` spherical convention uses the
//! SAME standard real harmonics (our polynomial table is the standard one),
//! contraction coefficients over normalized primitives, and the m order
//! `0, +1, -1, +2, -2, …` — except p shells, which Molden fixes as `x, y, z`.
//! Both sides normalize each contracted AO to unit self-overlap, so the whole
//! conversion is:
//!
//! 1. write the contraction scaled to unit radial norm (`d_i / nrm`, `nrm²` =
//!    the contracted self-overlap our own integrals report), and
//! 2. permute each shell's MO coefficient rows from internal m order to the
//!    Molden order. No scaling of the coefficients is needed — the AOs are the
//!    same functions.
//!
//! # WHICH basis gets written — the one hazard that has no self-consistent tell
//!
//! q-vSZP contraction coefficients are NOT table entries. They are
//! `coeff = (c0 + c1·q_eff(q, CN)) / √(rawᵀ M raw)` — functions of the atomic
//! charge and coordination number, so they differ per molecule and, when the
//! outer q-vSZP loop iterates (`iterate_qvszp_basis_charges`), between the
//! first cycle and the converged one. A file that writes the STATIC
//! parameter-table contraction while the `[MO]` columns came from the DYNAMIC
//! one describes a wavefunction that was never computed, and every internal
//! round trip stays green because both halves of the round trip share the
//! mistake.
//!
//! The drivers the production SCF actually built the basis from are carried on
//! the converged state (`GeneratedScfState::basis_q_input` /
//! `::basis_cn_input`), so [`write_molden_wavefunction_from_state`] is the
//! entry point that CANNOT get this wrong: it rebuilds the shells from those
//! two vectors and then proves the result by re-contracting the primitives it
//! just wrote, building `S` from THEM and comparing entrywise against the
//! production overlap of the same state. [`write_molden_wavefunction`] keeps
//! working without a state, but it has to reconstruct the drivers from
//! `parameters + molecule + options` and is therefore only exact when the
//! options determine them; it runs the `CᵀSC = I` half of the same proof and
//! REFUSES rather than writing a basis the coefficients do not belong to.
//! Because the proof reads what was emitted, a refused file necessarily exists
//! for a moment; both entry points DELETE it on refusal, so nothing a viewer
//! could open survives a rejection.
//!
//! # WHICH occupations — the second thing nothing in the file cross-checks
//!
//! A `[MO]` record is `Ene` + `Occup` + one coefficient column, and the format
//! ties them together by position alone. `orbital_analysis` fills AUFBAU
//! because it sees no run options, so under `--etemp` its `Occup` column is not
//! the Fermi filling the SCF's density step used — same electron count, same
//! (correct) coefficient columns, same `CᵀSC = I`, different density on screen.
//! With a state the writer catches this by rebuilding the density; without one
//! it rebuilds the filling from `options.resolved_electronic_kt()`. Either way
//! it refuses, and points at [`crate::output::orbitals::orbital_report`], whose
//! `analysis` carries the SCF's own filling.
//!
//! The self-consistency gates re-read the written file and rebuild `S`,
//! Mulliken populations and the dipole from NOTHING but the file (plus this
//! crate's integral routines), then compare against the production state.
//! HONEST LIMIT (plan R-10): such a roundtrip cannot detect a symmetric
//! mistake in the m order or a sign convention that our reader and writer
//! share; an external-viewer smoke test remains the recommended manual check.
//! What DOES pin the m order without a shared convention is
//! `the_written_spherical_order_matches_the_analytic_harmonics`: it contracts
//! each written AO against the literal solid-harmonic polynomial Molden's
//! `[5D]`/`[7F]`/`[9G]` sequence names, so a swapped m or a flipped sign shows
//! up as an off-diagonal or a negative overlap even though no norm moves.
//!
//! KNOWN 1e-8-LEVEL DEVIATION for external readers: the SCF conditions its
//! overlap as `S + 1e-8·I` (`overlap_diagonal_shift`), and the exported MOs
//! are orthonormal with respect to that matrix. A reader that rebuilds the
//! bare `S` from the `[GTO]` section therefore sees `CᵀSC = I − 1e-8·CᵀC` —
//! far below anything a viewer or population analysis resolves, and stated
//! here so nobody chases it as a conversion bug.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::calculator::{OrbitalAnalysis, OrbitalSet};
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState, ShellBasis};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::parameters::ParameterStore;

/// Entrywise tolerance on the overlap rebuilt from the written `[GTO]` block
/// against the production overlap of the same SCF state.
///
/// The dynamic basis reproduces it to round-off (both sides run the same
/// contraction through the same integral core, differing only by the unit-norm
/// rescale the writer compensates on the coefficients). A static
/// parameter-table basis misses by `O(1e-2)`; a first-guess-charge basis under
/// an iterating outer loop by `O(1e-4)`. There is no grey zone in between, so
/// the tolerance is set at round-off and not padded.
pub const MOLDEN_OVERLAP_TOLERANCE: f64 = 1.0e-10;

/// Tolerance on `max |CᵀSC − I|` with `S` rebuilt from the written `[GTO]`
/// block and `C` the written coefficient columns. This is the only basis proof
/// available when no [`GeneratedScfState`] is supplied.
pub const MOLDEN_ORTHONORMALITY_TOLERANCE: f64 = 1.0e-9;

/// Tolerance on `Σ Occup` over the written MOs against the state's electron
/// count.
pub const MOLDEN_ELECTRON_TOLERANCE: f64 = 1.0e-8;

/// Tolerance on the density implied by the written `Occup` + coefficient
/// columns against the SCF's own converged density.
///
/// Loose enough for the SCF convergence residual (the exported orbitals come
/// from re-diagonalizing the stored converged Fock, which differs from the
/// SCF's mixed density at the `1e-9` level under the default `1e-8` density
/// tolerance), tight enough that an aufbau occupation list attached to a
/// Fermi-smeared density — the failure a count check cannot see — is caught.
pub const MOLDEN_DENSITY_TOLERANCE: f64 = 1.0e-6;

/// Tolerance on the written `Occup` column against the Fermi filling the run's
/// own electronic temperature produces.
///
/// This is the fallback occupation check for the routes that carry no converged
/// density (see [`MOLDEN_DENSITY_TOLERANCE`] for the stronger one). Both lists
/// come out of the same [`crate::scf::fermi_occupations`] call, so agreement is
/// at the Newton solve's residual; an aufbau list on a smeared SCF misses by
/// `O(1e-3)` or worse.
pub const MOLDEN_OCCUPATION_TOLERANCE: f64 = 1.0e-8;

/// Molden AO positions for one shell: `molden_to_internal[k]` is the internal
/// AO offset (m ascending from `-l`) that Molden position `k` reads from.
pub(crate) fn molden_to_internal(l: usize) -> Result<Vec<usize>> {
    match l {
        0 => Ok(vec![0]),
        // Molden p order is x, y, z = internal m = +1, -1, 0.
        1 => Ok(vec![2, 0, 1]),
        // d/f/g spherical order 0, +1, -1, +2, -2, …; internal offset = l + m.
        2..=4 => {
            let mut map = vec![l];
            for m in 1..=l {
                map.push(l + m);
                map.push(l - m);
            }
            Ok(map)
        }
        _ => Err(GxtbError::InvalidInput(format!(
            "Molden export supports l <= 4 (s..g); got l = {l}"
        ))),
    }
}

const SHELL_LETTERS: [&str; 5] = ["s", "p", "d", "f", "g"];

/// Per-shell radial norm `√⟨χ|χ⟩` of the INTERNAL (dynamic) contraction.
///
/// The q-vSZP normalization is metric-based (`cᵀMc = 1` with `M` the average
/// same-center primitive overlap), which coincides with `⟨χ|χ⟩ = 1` up to
/// round-off; this measures the actual value rather than assuming it, because
/// the writer emits `d_i / nrm` and compensates with `c · nrm` on the MO
/// coefficients. Any deviation of `nrm` from 1 therefore cancels exactly
/// instead of quietly rescaling the orbitals.
fn shell_radial_norms(shells: &[ShellBasis]) -> Result<Vec<f64>> {
    shells
        .iter()
        .map(|shell| -> Result<f64> {
            if shell.angular_momentum >= SHELL_LETTERS.len() {
                return Err(GxtbError::InvalidInput(format!(
                    "Molden export supports l <= 4 (s..g); shell has l = {}",
                    shell.angular_momentum
                )));
            }
            let functions = shell.cartesian_functions(&shell.coefficients);
            let self_overlap = crate::formula::overlap::overlap_cgto(&functions[0], &functions[0])?;
            if !(self_overlap > 0.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "shell on atom {} has non-positive radial norm {self_overlap}",
                    shell.atom_index
                )));
            }
            Ok(self_overlap.sqrt())
        })
        .collect()
}

/// The overlap matrix of the contraction the writer EMITS (`d_i / nrm`), in
/// MOLDEN AO order — the left-hand side of the basis proof.
///
/// Nothing here reads `shell.coefficients` except through the same `/nrm`
/// scaling the `[GTO]` block prints, so a disagreement with the production
/// overlap is a disagreement about the basis, not about the arithmetic.
fn written_overlap_molden_order(shells: &[ShellBasis], norms: &[f64]) -> Result<Matrix> {
    if shells.len() != norms.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "Molden written-overlap rebuild".to_string(),
            expected: format!("{} shell norms", shells.len()),
            actual: format!("{} shell norms", norms.len()),
        });
    }
    let sizes: Vec<usize> = shells
        .iter()
        .map(|shell| 2 * shell.angular_momentum + 1)
        .collect();
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut running = 0usize;
    for size in &sizes {
        offsets.push(running);
        running += size;
    }
    let nao = running;
    let emitted: Vec<Vec<f64>> = shells
        .iter()
        .zip(norms.iter())
        .map(|(shell, nrm)| shell.coefficients.iter().map(|c| c / nrm).collect())
        .collect();
    let maps: Vec<Vec<usize>> = shells
        .iter()
        .map(|shell| molden_to_internal(shell.angular_momentum))
        .collect::<Result<_>>()?;

    let mut overlap = Matrix::zeros(nao, nao);
    for (i, left) in shells.iter().enumerate() {
        let left_functions = crate::integrals::contracted_functions(
            left.angular_momentum,
            left.center,
            &left.exponents,
            &emitted[i],
        );
        for (j, right) in shells.iter().enumerate().skip(i) {
            let right_functions = crate::integrals::contracted_functions(
                right.angular_momentum,
                right.center,
                &right.exponents,
                &emitted[j],
            );
            let cartesian =
                crate::integrals::cartesian_overlap_block(&left_functions, &right_functions)?;
            let spherical = crate::formula::diatomic::spherical_overlap_from_cartesian(
                &cartesian,
                left.angular_momentum,
                right.angular_momentum,
            )?;
            for (mi, &ii) in maps[i].iter().enumerate() {
                for (mj, &jj) in maps[j].iter().enumerate() {
                    let value = spherical[(ii, jj)];
                    overlap[(offsets[i] + mi, offsets[j] + mj)] = value;
                    overlap[(offsets[j] + mj, offsets[i] + mi)] = value;
                }
            }
        }
    }
    Ok(overlap)
}

/// The per-Molden-AO compensating scale `nrm`: `χ' = χ/nrm ⇒ c' = c·nrm`.
fn molden_ao_scales(shells: &[ShellBasis], norms: &[f64]) -> Vec<f64> {
    shells
        .iter()
        .zip(norms.iter())
        .flat_map(|(shell, &nrm)| std::iter::repeat_n(nrm, 2 * shell.angular_momentum + 1))
        .collect()
}

/// Write the converged wavefunction as a Molden file.
///
/// `shells` must be the SAME converged q-vSZP basis the coefficients refer to
/// (rebuilt via the production recipe); `analysis` supplies energies,
/// occupations and MO coefficients for every spin channel present.
pub(crate) fn write_molden(
    path: &Path,
    molecule: &Molecule,
    shells: &[ShellBasis],
    analysis: &OrbitalAnalysis,
) -> Result<()> {
    let mut out = String::new();
    out.push_str("[Molden Format]\n");
    out.push_str("[Title]\n gxtb-rs converged wavefunction (q-vSZP dynamic basis)\n");
    out.push_str("[Atoms] AU\n");
    for (index, atom) in molecule.atoms().iter().enumerate() {
        let symbol = crate::molecule::element_symbol(atom.atomic_number).unwrap_or("X");
        out.push_str(&format!(
            "{symbol:<3} {:>4} {:>4} {:>18.12} {:>18.12} {:>18.12}\n",
            index + 1,
            atom.atomic_number,
            atom.position[0],
            atom.position[1],
            atom.position[2],
        ));
    }
    out.push_str("[GTO]\n");
    // Per-shell radial norms of the INTERNAL contraction. The q-vSZP dynamic
    // contraction is NOT exactly unit-norm (measured ~1e-5 off on water), so
    // writing the basis at unit norm requires the compensating factor on the
    // MO coefficients: χ' = χ/nrm  ⇒  c' = c·nrm keeps ψ identical.
    let norms = shell_radial_norms(shells)?;
    for atom_index in 0..molecule.len() {
        out.push_str(&format!("{:>4} 0\n", atom_index + 1));
        for (shell, nrm) in shells.iter().zip(norms.iter()) {
            if shell.atom_index != atom_index {
                continue;
            }
            out.push_str(&format!(
                "{} {:>4} 1.00\n",
                SHELL_LETTERS[shell.angular_momentum],
                shell.exponents.len()
            ));
            for (exponent, coefficient) in shell.exponents.iter().zip(shell.coefficients.iter()) {
                out.push_str(&format!(
                    " {:>24.16e} {:>24.16e}\n",
                    exponent,
                    coefficient / nrm
                ));
            }
        }
        out.push('\n');
    }
    out.push_str("[5D]\n[7F]\n[9G]\n");
    out.push_str("[MO]\n");
    if let Some(set) = &analysis.restricted {
        push_mo_channel(&mut out, shells, &norms, set, "Alpha")?;
    }
    if let Some(set) = &analysis.alpha {
        push_mo_channel(&mut out, shells, &norms, set, "Alpha")?;
    }
    if let Some(set) = &analysis.beta {
        push_mo_channel(&mut out, shells, &norms, set, "Beta")?;
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    file.write_all(out.as_bytes())?;
    file.flush()?;
    Ok(())
}

/// The AO permutation for the whole basis: `map[molden_ao] = internal_ao`.
pub(crate) fn ao_permutation(shells: &[ShellBasis]) -> Result<Vec<usize>> {
    let mut map = Vec::new();
    for shell in shells {
        for offset in molden_to_internal(shell.angular_momentum)? {
            map.push(shell.ao_offset + offset);
        }
    }
    Ok(map)
}

fn push_mo_channel(
    out: &mut String,
    shells: &[ShellBasis],
    norms: &[f64],
    set: &OrbitalSet,
    spin: &str,
) -> Result<()> {
    let map = ao_permutation(shells)?;
    // The compensating scale per Molden AO (see the norm comment above).
    let scales = molden_ao_scales(shells, norms);
    if map.len() != set.coefficients.nrows() {
        return Err(GxtbError::DimensionMismatch {
            context: "Molden MO export".to_string(),
            expected: format!("{} AOs from the shell list", map.len()),
            actual: format!("{} coefficient rows", set.coefficients.nrows()),
        });
    }
    // `energies[mo]` / `occupations[mo]` below are indexed by the COEFFICIENT
    // COLUMN. `OrbitalSet`'s fields are public and this writer is reached from
    // the public `write_molden_wavefunction(.., analysis)`, so a caller-supplied
    // analysis with shorter lists would panic on an out-of-bounds index instead
    // of being refused -- the row check above already sets the convention.
    let nmo = set.coefficients.ncols();
    if set.energies.len() < nmo || set.occupations.len() < nmo {
        return Err(GxtbError::DimensionMismatch {
            context: "Molden MO export".to_string(),
            expected: format!("{nmo} orbital energies and {nmo} occupations"),
            actual: format!(
                "{} energies, {} occupations",
                set.energies.len(),
                set.occupations.len()
            ),
        });
    }
    for mo in 0..nmo {
        out.push_str(" Sym= A\n");
        out.push_str(&format!(" Ene= {:.12e}\n", set.energies[mo]));
        out.push_str(&format!(" Spin= {spin}\n"));
        out.push_str(&format!(" Occup= {:.8}\n", set.occupations[mo]));
        for (molden_ao, &internal_ao) in map.iter().enumerate() {
            out.push_str(&format!(
                "{:>5} {:>24.16e}\n",
                molden_ao + 1,
                set.coefficients[(internal_ao, mo)] * scales[molden_ao]
            ));
        }
    }
    Ok(())
}

/// Build the q-vSZP shells from EXPLICIT drivers — the one place the export
/// turns `(q, CN_basis, CN_H0)` into a contraction.
///
/// `basis_charges` and `basis_coordination` are the two vectors the dynamic
/// contraction is a function of; passing the SCF state's own
/// `basis_q_input` / `basis_cn_input` is what makes the exported `[GTO]` block
/// the basis the MO coefficients belong to. `h0_coordination` only drives the
/// H0 self-energy level (never written to a Molden file), and is threaded for
/// exactness rather than for the contraction.
pub(crate) fn shells_from_drivers(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    basis_charges: &[f64],
    basis_coordination: &[f64],
    h0_coordination: &[f64],
) -> Result<Vec<ShellBasis>> {
    let nat = molecule.len();
    for (what, values) in [
        ("basis charges", basis_charges),
        ("basis coordination numbers", basis_coordination),
        ("H0 coordination numbers", h0_coordination),
    ] {
        if values.len() != nat {
            return Err(GxtbError::DimensionMismatch {
                context: format!("Molden export {what}"),
                expected: format!("{nat} atoms"),
                actual: format!("{} entries", values.len()),
            });
        }
    }
    crate::integrals::build_shell_basis(
        parameters,
        molecule,
        basis_coordination,
        h0_coordination,
        basis_charges,
        options,
    )
}

/// The q-vSZP basis coordination number production would build for `options`.
///
/// The selector must mirror `state_generation` EXACTLY: the wrong form
/// silently builds a slightly different basis, and the roundtrip gate measured
/// that as an ~1e-5 overlap discrepancy.
fn basis_coordination_for(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Vec<f64>> {
    let result = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        crate::integrals::qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            parameters,
            molecule,
            options.nn_shift_view(),
        )?
    } else {
        crate::integrals::qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )?
    };
    Ok(result.values)
}

/// Rebuild the converged production basis for the writer — the SAME recipe
/// every frozen-Hessian consumer uses (basis CN + H0 CN + EEQ-BC charges →
/// `build_shell_basis`).
///
/// This is a RECONSTRUCTION: it reproduces the SCF's basis only when the
/// options determine the drivers (no outer q-vSZP charge iteration, no
/// `DIAG_FORCE_BASIS_CHARGES`). [`shells_from_drivers`] fed with a converged
/// state's own vectors is the exact route; the callers here (hyperfine's
/// frozen density, the no-state Molden entry point) prove the reconstruction
/// downstream rather than trusting it.
pub(crate) fn production_shells(
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<Vec<ShellBasis>> {
    let basis_cn = basis_coordination_for(parameters, molecule, options)?;
    // NN-shift aware on BOTH legs: production reads the H0 CN and the EEQ-BC
    // charges through `options.nn_shift_view()`, so a reconstruction that used
    // the baseline radii/electronegativities would build a different basis
    // under a loaded model without any other symptom.
    let h0_cn = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters,
        molecule,
        options.nn_shift_view(),
    )?
    .values;
    let charges = match &options.initial_charges {
        Some(charges) => charges.clone(),
        None => crate::integrals::eeqbc2025_basis_charges_with_shifts(
            parameters,
            molecule,
            options.nn_shift_view(),
        )?,
    };
    shells_from_drivers(parameters, molecule, options, &charges, &basis_cn, &h0_cn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::overlap::{ContractedGaussian, moment_cgto, overlap_cgto};
    use crate::integrals::GeneratedScfOptions;
    use crate::matrix::Matrix;
    use crate::molecule::CoordinateUnit;
    use crate::parameters::ParameterStore;

    struct ParsedShell {
        atom: usize,
        l: usize,
        exponents: Vec<f64>,
        coefficients: Vec<f64>,
    }

    struct ParsedMolden {
        positions: Vec<[f64; 3]>,
        shells: Vec<ParsedShell>,
        /// (energy, occupation, coefficients in FILE AO order) per MO.
        orbitals: Vec<(f64, f64, Vec<f64>)>,
    }

    /// A deliberately strict reader for OUR writer's output — the roundtrip
    /// gate's other half. It is not a general Molden parser.
    fn parse_molden(text: &str) -> ParsedMolden {
        let mut positions = Vec::new();
        let mut shells = Vec::new();
        let mut orbitals: Vec<(f64, f64, Vec<f64>)> = Vec::new();
        let mut lines = text.lines().peekable();
        while let Some(line) = lines.next() {
            let trimmed = line.trim();
            if trimmed.starts_with("[Atoms]") {
                while let Some(peek) = lines.peek() {
                    if peek.trim().starts_with('[') {
                        break;
                    }
                    let fields: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
                    if fields.len() == 6 {
                        positions.push([
                            fields[3].parse().unwrap(),
                            fields[4].parse().unwrap(),
                            fields[5].parse().unwrap(),
                        ]);
                    }
                }
            } else if trimmed == "[GTO]" {
                let mut atom = 0usize;
                while let Some(peek) = lines.peek() {
                    let peek = peek.trim();
                    if peek.starts_with('[') {
                        break;
                    }
                    let line = lines.next().unwrap().trim().to_string();
                    if line.is_empty() {
                        continue;
                    }
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() == 2 && fields[1] == "0" {
                        atom = fields[0].parse::<usize>().unwrap() - 1;
                    } else if fields.len() == 3 {
                        let l = SHELL_LETTERS
                            .iter()
                            .position(|s| *s == fields[0])
                            .expect("shell letter");
                        let nprim: usize = fields[1].parse().unwrap();
                        let mut exponents = Vec::with_capacity(nprim);
                        let mut coefficients = Vec::with_capacity(nprim);
                        for _ in 0..nprim {
                            let prim: Vec<f64> = lines
                                .next()
                                .unwrap()
                                .split_whitespace()
                                .map(|v| v.parse().unwrap())
                                .collect();
                            exponents.push(prim[0]);
                            coefficients.push(prim[1]);
                        }
                        shells.push(ParsedShell {
                            atom,
                            l,
                            exponents,
                            coefficients,
                        });
                    }
                }
            } else if trimmed.starts_with("Sym=") || trimmed.starts_with(" Sym=") {
                // handled through [MO] loop below
            } else if trimmed == "[MO]" {
                let mut energy = 0.0;
                let mut occupation = 0.0;
                let mut coefficients: Vec<(usize, f64)> = Vec::new();
                let mut flush =
                    |energy: f64, occupation: f64, coefficients: &mut Vec<(usize, f64)>| {
                        if !coefficients.is_empty() {
                            let mut dense = vec![0.0; coefficients.len()];
                            for &(index, value) in coefficients.iter() {
                                dense[index - 1] = value;
                            }
                            orbitals.push((energy, occupation, dense));
                            coefficients.clear();
                        }
                    };
                for line in lines.by_ref() {
                    let trimmed = line.trim();
                    if let Some(value) = trimmed.strip_prefix("Ene=") {
                        flush(energy, occupation, &mut coefficients);
                        energy = value.trim().parse().unwrap();
                    } else if let Some(value) = trimmed.strip_prefix("Occup=") {
                        occupation = value.trim().parse().unwrap();
                    } else if trimmed.starts_with("Sym=") || trimmed.starts_with("Spin=") {
                        // metadata
                    } else if !trimmed.is_empty() {
                        let fields: Vec<&str> = trimmed.split_whitespace().collect();
                        coefficients.push((fields[0].parse().unwrap(), fields[1].parse().unwrap()));
                    }
                }
                flush(energy, occupation, &mut coefficients);
            }
        }
        ParsedMolden {
            positions,
            shells,
            orbitals,
        }
    }

    fn cartesian_functions(shell: &ParsedShell, center: [f64; 3]) -> Vec<ContractedGaussian> {
        crate::integrals::contracted_functions(
            shell.l,
            center,
            &shell.exponents,
            &shell.coefficients,
        )
    }

    /// Water, converged under `options`, with its orbital analysis.
    fn water_state(
        options: &GeneratedScfOptions,
    ) -> (
        crate::calculator::GxtbCalculator,
        Molecule,
        crate::integrals::GeneratedScfState,
        OrbitalAnalysis,
    ) {
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let analysis = generated
            .electronic_state
            .orbital_analysis()
            .expect("orbitals");
        (calc, molecule, generated, analysis)
    }

    /// THE decisive number: `max |S(written basis) − S(production)|`, with the
    /// writer's unit-norm rescale undone so the two are the same quantity.
    ///
    /// Unlike every self-consistency round trip this does NOT read the MO
    /// coefficients, so it cannot be satisfied by a basis that merely agrees
    /// with itself.
    fn basis_overlap_deviation(shells: &[ShellBasis], production: &Matrix, shift: f64) -> f64 {
        let norms = shell_radial_norms(shells).expect("radial norms");
        let overlap = written_overlap_molden_order(shells, &norms).expect("written overlap");
        let scales = molden_ao_scales(shells, &norms);
        let map = ao_permutation(shells).expect("permutation");
        let nao = overlap.nrows();
        let mut worst = 0.0f64;
        for a in 0..nao {
            for b in 0..nao {
                let rebuilt = overlap[(a, b)] * scales[a] * scales[b];
                let mut target = production[(map[a], map[b])];
                if a == b {
                    target -= shift;
                }
                worst = worst.max((rebuilt - target).abs());
            }
        }
        worst
    }

    fn h0_coordination(
        calc: &crate::calculator::GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Vec<f64> {
        crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            calc.parameters(),
            molecule,
            options.nn_shift_view(),
        )
        .expect("H0 CN")
        .values
    }

    /// The `[GTO]` block must carry the DYNAMIC q-vSZP contraction, and the
    /// gate that says so must be decisive: the same gate run against the
    /// STATIC parameter-table basis (`q_eff = 0`, i.e. `coeff = c0` normalized)
    /// has to fail by a wide margin, and the writer has to refuse it.
    ///
    /// The existing round trips (CᵀSC, Mulliken, dipole) are internally
    /// consistent with EITHER basis, which is exactly why this test rebuilds
    /// `S` from the emitted primitives and compares it against production
    /// instead.
    #[test]
    fn the_written_gto_block_carries_the_dynamic_basis_and_a_static_one_is_rejected() {
        let options = GeneratedScfOptions::default();
        let (calc, molecule, generated, analysis) = water_state(&options);
        let directory = std::env::temp_dir().join("gxtb_molden_dynamic_basis");
        std::fs::create_dir_all(&directory).expect("scratch");
        let path = directory.join("water.molden");

        let report = write_molden_wavefunction_from_state(
            &path,
            calc.parameters(),
            &molecule,
            &options,
            &generated,
            &analysis,
        )
        .expect("dynamic-basis export");
        let dynamic = report
            .overlap_max_deviation
            .expect("the state path measures the overlap deviation");

        // The deliberately-wrong basis: freeze q_eff at zero so the
        // contraction is the parameter table's `c0`, metric-normalized. This
        // is what "write the static basis" means for q-vSZP.
        let mut static_options = options.clone();
        static_options.basis_qeff_override = Some(vec![0.0; molecule.len()]);
        let static_shells = production_shells(calc.parameters(), &molecule, &static_options)
            .expect("static table shells");
        let static_deviation = basis_overlap_deviation(
            &static_shells,
            &generated.overlap,
            options.overlap_diagonal_shift,
        );

        eprintln!(
            "MOLDEN BASIS GATE (water): dynamic max|dS| = {dynamic:.3e}, \
             static parameter-table max|dS| = {static_deviation:.3e}, \
             worst |nrm-1| = {:.3e}, max|CtSC-I| = {:.3e}, max|dP| = {:?}",
            report.radial_norm_max_deviation,
            report.orthonormality_max_deviation,
            report.density_max_deviation
        );
        assert!(
            dynamic < MOLDEN_OVERLAP_TOLERANCE,
            "the dynamic basis must reproduce the production overlap: {dynamic:.3e}"
        );
        assert!(
            static_deviation > 1.0e-3,
            "the static parameter-table basis must be visibly different, else the gate \
             proves nothing: {static_deviation:.3e}"
        );
        // ... and the writer must refuse to hand that file to a user.
        let refusal = verify_export(
            &path,
            &options,
            &static_shells,
            &analysis,
            Some(StateReference {
                overlap: &generated.overlap,
                density: generated.electronic_state.density.as_ref(),
                electrons: expected_electron_count(&generated),
                converged: true,
            }),
            MoldenBasisSource::ScfState,
        );
        assert!(
            refusal.is_err(),
            "a static [GTO] block must be refused, not written with a caveat"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// The failure mode the OLD writer actually had: with the outer q-vSZP
    /// charge loop iterating, the basis is built from the CONVERGED charges,
    /// while a rebuild from `parameters + options` reproduces only the EEQ-BC
    /// FIRST GUESS. Both bases are perfectly self-consistent; only the
    /// production-overlap comparison tells them apart.
    #[test]
    fn the_first_guess_basis_fails_the_gate_when_the_outer_qvszp_loop_iterates() {
        let options = GeneratedScfOptions {
            iterate_qvszp_basis_charges: true,
            ..GeneratedScfOptions::default()
        };
        let (calc, molecule, generated, analysis) = water_state(&options);
        let shift = options.overlap_diagonal_shift;

        // What the reconstruction produces: EEQ-BC first-guess charges.
        let first_guess =
            production_shells(calc.parameters(), &molecule, &options).expect("first-guess shells");
        let first_guess_deviation =
            basis_overlap_deviation(&first_guess, &generated.overlap, shift);

        // What the state carries: the converged drivers.
        let h0_cn = h0_coordination(&calc, &molecule, &options);
        let state_shells = shells_from_drivers(
            calc.parameters(),
            &molecule,
            &options,
            &generated.basis_q_input,
            &generated.basis_cn_input,
            &h0_cn,
        )
        .expect("state shells");
        let state_deviation = basis_overlap_deviation(&state_shells, &generated.overlap, shift);

        let charge_shift: f64 = generated
            .basis_q_input
            .iter()
            .zip(
                crate::integrals::eeqbc2025_basis_charges(calc.parameters(), &molecule)
                    .expect("eeq charges")
                    .iter(),
            )
            .map(|(converged, guess)| (converged - guess).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "MOLDEN ITERATED-BASIS GATE (water, {} outer cycles): converged-vs-guess max|dq| = \
             {charge_shift:.3e}, state-driver max|dS| = {state_deviation:.3e}, \
             EEQ-BC first-guess max|dS| = {first_guess_deviation:.3e}",
            generated.scc_cycles
        );
        assert!(
            state_deviation < MOLDEN_OVERLAP_TOLERANCE,
            "the state's own drivers must reproduce production: {state_deviation:.3e}"
        );
        assert!(
            first_guess_deviation > 1.0e3 * MOLDEN_OVERLAP_TOLERANCE,
            "the first-guess basis must be measurably wrong, else this run does not \
             exercise the hazard: {first_guess_deviation:.3e}"
        );

        // The stateless entry point must refuse rather than write it.
        let directory = std::env::temp_dir().join("gxtb_molden_iterated");
        std::fs::create_dir_all(&directory).expect("scratch");
        let path = directory.join("water.molden");
        let refusal = write_molden_wavefunction_checked(
            &path,
            calc.parameters(),
            &molecule,
            &options,
            &analysis,
        );
        assert!(
            refusal.is_err(),
            "without the state the reconstruction is wrong here and must be refused"
        );
        // A refusal that leaves the file on disk is not a refusal: the whole
        // hazard is that a wrong-basis Molden file looks entirely ordinary in a
        // viewer, so the writer has to take it back.
        assert!(
            !path.exists(),
            "a refused export must not leave the wrong-basis file behind"
        );
        // With the state it succeeds.
        let report = write_molden_wavefunction_from_state(
            &path,
            calc.parameters(),
            &molecule,
            &options,
            &generated,
            &analysis,
        )
        .expect("state export");
        assert_eq!(report.basis_source, MoldenBasisSource::ScfState);
        let _ = std::fs::remove_file(&path);
    }

    /// The written spherical order and SIGNS, against the analytic solid
    /// harmonics — the one check a norm-preserving round trip cannot make.
    ///
    /// For each `l`, Molden's documented sequence is `m = 0, +1, −1, +2, −2, …`
    /// (p is the exception: `x, y, z`). The target polynomials below are
    /// transcribed from that spec, NOT read from this crate's tables, and the
    /// contraction `⟨χ_file,k | P_j(r − R) | s⟩` is diagonal-and-positive iff
    /// the writer's permutation and the internal harmonics agree with it.
    /// Swap two m values or flip a sign and this matrix stops being diagonal
    /// or picks up a negative entry, while every norm in the file is unmoved.
    #[test]
    fn the_written_spherical_order_matches_the_analytic_harmonics() {
        // Molden's own order, as literal solid-harmonic polynomials in
        // (x, y, z) powers. Positions are FILE positions.
        let targets: [(usize, Vec<Vec<([usize; 3], f64)>>); 4] = [
            (
                1,
                vec![
                    vec![([1, 0, 0], 1.0)], // x
                    vec![([0, 1, 0], 1.0)], // y
                    vec![([0, 0, 1], 1.0)], // z
                ],
            ),
            (
                2,
                vec![
                    // D 0 = 2z^2 - x^2 - y^2
                    vec![([0, 0, 2], 2.0), ([2, 0, 0], -1.0), ([0, 2, 0], -1.0)],
                    vec![([1, 0, 1], 1.0)],                    // D+1 = xz
                    vec![([0, 1, 1], 1.0)],                    // D-1 = yz
                    vec![([2, 0, 0], 1.0), ([0, 2, 0], -1.0)], // D+2 = x^2 - y^2
                    vec![([1, 1, 0], 1.0)],                    // D-2 = xy
                ],
            ),
            (
                3,
                vec![
                    // F 0 = z(2z^2 - 3x^2 - 3y^2)
                    vec![([0, 0, 3], 2.0), ([2, 0, 1], -3.0), ([0, 2, 1], -3.0)],
                    // F+1 = x(4z^2 - x^2 - y^2)
                    vec![([1, 0, 2], 4.0), ([3, 0, 0], -1.0), ([1, 2, 0], -1.0)],
                    // F-1 = y(4z^2 - x^2 - y^2)
                    vec![([0, 1, 2], 4.0), ([2, 1, 0], -1.0), ([0, 3, 0], -1.0)],
                    // F+2 = z(x^2 - y^2)
                    vec![([2, 0, 1], 1.0), ([0, 2, 1], -1.0)],
                    vec![([1, 1, 1], 1.0)], // F-2 = xyz
                    // F+3 = x(x^2 - 3y^2)
                    vec![([3, 0, 0], 1.0), ([1, 2, 0], -3.0)],
                    // F-3 = y(3x^2 - y^2)
                    vec![([2, 1, 0], 3.0), ([0, 3, 0], -1.0)],
                ],
            ),
            (
                4,
                vec![
                    // G 0 = 35z^4 - 30z^2 r^2 + 3r^4
                    vec![
                        ([0, 0, 4], 8.0),
                        ([2, 0, 2], -24.0),
                        ([0, 2, 2], -24.0),
                        ([4, 0, 0], 3.0),
                        ([0, 4, 0], 3.0),
                        ([2, 2, 0], 6.0),
                    ],
                    // G+1 = xz(4z^2 - 3x^2 - 3y^2)
                    vec![([1, 0, 3], 4.0), ([3, 0, 1], -3.0), ([1, 2, 1], -3.0)],
                    // The g-tensor = yz(4z^2 - 3x^2 - 3y^2)
                    vec![([0, 1, 3], 4.0), ([2, 1, 1], -3.0), ([0, 3, 1], -3.0)],
                    // G+2 = (x^2 - y^2)(6z^2 - x^2 - y^2)
                    vec![
                        ([2, 0, 2], 6.0),
                        ([0, 2, 2], -6.0),
                        ([4, 0, 0], -1.0),
                        ([0, 4, 0], 1.0),
                    ],
                    // G-2 = xy(6z^2 - x^2 - y^2)
                    vec![([1, 1, 2], 6.0), ([3, 1, 0], -1.0), ([1, 3, 0], -1.0)],
                    // G+3 = xz(x^2 - 3y^2)
                    vec![([3, 0, 1], 1.0), ([1, 2, 1], -3.0)],
                    // G-3 = yz(3x^2 - y^2)
                    vec![([2, 1, 1], 3.0), ([0, 3, 1], -1.0)],
                    // G+4 = x^4 - 6x^2 y^2 + y^4
                    vec![([4, 0, 0], 1.0), ([2, 2, 0], -6.0), ([0, 4, 0], 1.0)],
                    // G-4 = xy(x^2 - y^2)
                    vec![([3, 1, 0], 1.0), ([1, 3, 0], -1.0)],
                ],
            ),
        ];

        let center = [0.0, 0.0, 0.0];
        let exponents = [3.1, 0.72, 0.19];
        let coefficients = [0.31, 0.55, 0.24];
        let s_function =
            crate::integrals::contracted_functions(0, center, &exponents, &coefficients);

        for (l, polynomials) in &targets {
            let l = *l;
            assert_eq!(polynomials.len(), 2 * l + 1);
            let functions =
                crate::integrals::contracted_functions(l, center, &exponents, &coefficients);
            let transform =
                crate::formula::diatomic::cartesian_to_spherical_transform(l).expect("transform");
            let map = molden_to_internal(l).expect("map");

            for (target_index, polynomial) in polynomials.iter().enumerate() {
                // <cartesian_a | P(r) | s>, then rotated into the spherical basis.
                let mut cartesian = vec![0.0f64; functions.len()];
                for (a, function) in functions.iter().enumerate() {
                    for (powers, weight) in polynomial {
                        cartesian[a] += weight
                            * moment_cgto(function, &s_function[0], center, *powers)
                                .expect("moment");
                    }
                }
                let mut spherical = vec![0.0f64; 2 * l + 1];
                for (m, value) in spherical.iter_mut().enumerate() {
                    for (a, entry) in cartesian.iter().enumerate() {
                        *value += transform[(a, m)] * entry;
                    }
                }
                let scale = spherical
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0f64, f64::max);
                assert!(scale > 0.0, "l={l} target {target_index} vanished entirely");
                for (file_index, &internal) in map.iter().enumerate() {
                    let value = spherical[internal] / scale;
                    if file_index == target_index {
                        assert!(
                            value > 0.5,
                            "l={l}: Molden position {file_index} must BE the harmonic the \
                             [5D]/[7F]/[9G] order names there, with a positive sign; got \
                             {value:.6} (normalized)"
                        );
                    } else {
                        assert!(
                            value.abs() < 1.0e-10,
                            "l={l}: Molden position {file_index} overlaps the harmonic at \
                             position {target_index} by {value:.3e} — the m order or a sign \
                             is wrong"
                        );
                    }
                }
            }
        }
    }

    /// The `Ene` / `Occup` / coefficient-column correspondence, read back OUT
    /// of the file and checked against the production Fock rather than assumed
    /// from the writer's loop order.
    ///
    /// For each written MO the Rayleigh quotient `cᵀFc / cᵀSc` of the FILE's
    /// own coefficient column must equal the `Ene` printed above it; the
    /// occupations must be non-increasing, sum to the electron count, and be
    /// non-zero exactly on the lowest `nocc` columns.
    #[test]
    fn the_written_energies_and_occupations_belong_to_their_coefficient_columns() {
        let options = GeneratedScfOptions::default();
        let (calc, molecule, generated, analysis) = water_state(&options);
        let directory = std::env::temp_dir().join("gxtb_molden_correspondence");
        std::fs::create_dir_all(&directory).expect("scratch");
        let path = directory.join("water.molden");
        write_molden_wavefunction_from_state(
            &path,
            calc.parameters(),
            &molecule,
            &options,
            &generated,
            &analysis,
        )
        .expect("export");
        let text = std::fs::read_to_string(&path).expect("read back");
        let parsed = parse_molden(&text);

        let shells = shells_from_drivers(
            calc.parameters(),
            &molecule,
            &options,
            &generated.basis_q_input,
            &generated.basis_cn_input,
            &h0_coordination(&calc, &molecule, &options),
        )
        .expect("shells");
        let norms = shell_radial_norms(&shells).expect("norms");
        let scales = molden_ao_scales(&shells, &norms);
        let map = ao_permutation(&shells).expect("permutation");
        let overlap = &generated.overlap;
        let fock = generated
            .electronic_state
            .fock
            .as_ref()
            .expect("restricted Fock");
        let nao = overlap.nrows();

        let mut worst_energy = 0.0f64;
        let mut electrons = 0.0f64;
        let mut previous_occupation = f64::INFINITY;
        let mut previous_energy = f64::NEG_INFINITY;
        for (index, (energy, occupation, file_coefficients)) in parsed.orbitals.iter().enumerate() {
            // Undo the permutation and the unit-norm rescale: back to internal AOs.
            let mut internal = vec![0.0f64; nao];
            for (a, &row) in map.iter().enumerate() {
                internal[row] = file_coefficients[a] / scales[a];
            }
            let quadratic = |matrix: &Matrix| -> f64 {
                let mut total = 0.0;
                for a in 0..nao {
                    let mut inner = 0.0;
                    for b in 0..nao {
                        inner += matrix[(a, b)] * internal[b];
                    }
                    total += internal[a] * inner;
                }
                total
            };
            let rayleigh = quadratic(fock) / quadratic(overlap);
            worst_energy = worst_energy.max((rayleigh - energy).abs());
            electrons += occupation;
            assert!(
                *occupation <= previous_occupation + 1.0e-12,
                "MO {index}: occupations must be non-increasing down the file"
            );
            assert!(
                *energy >= previous_energy - 1.0e-12,
                "MO {index}: energies must ascend down the file"
            );
            previous_occupation = *occupation;
            previous_energy = *energy;
        }
        let expected = expected_electron_count(&generated).expect("electron count");
        eprintln!(
            "MOLDEN CORRESPONDENCE GATE (water): worst |Ene - cFc/cSc| = {worst_energy:.3e} Eh, \
             sum(Occup) = {electrons} vs {expected} electrons"
        );
        assert!(
            worst_energy < 1.0e-9,
            "the Ene above a column must be that column's eigenvalue: {worst_energy:.3e}"
        );
        assert!((electrons - expected).abs() < MOLDEN_ELECTRON_TOLERANCE);

        // Occupied block: exactly the lowest nocc columns carry electrons.
        let set = analysis.restricted.as_ref().expect("closed shell");
        let occupied = set.homo.map(|homo| homo + 1).unwrap_or(0);
        for (index, (_, occupation, _)) in parsed.orbitals.iter().enumerate() {
            let expected_occupation = if index < occupied { 2.0 } else { 0.0 };
            assert!(
                (occupation - expected_occupation).abs() < 1.0e-12,
                "MO {index}: Occup {occupation} does not match the aufbau filling the SCF used"
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    /// The overlap matrix of the PARSED basis, in FILE (Molden) AO order —
    /// built from nothing but the parsed primitives and the crate's cartesian
    /// integral core.
    fn parsed_overlap(parsed: &ParsedMolden) -> Matrix {
        let sizes: Vec<usize> = parsed.shells.iter().map(|s| 2 * s.l + 1).collect();
        let offsets: Vec<usize> = sizes
            .iter()
            .scan(0usize, |acc, size| {
                let start = *acc;
                *acc += size;
                Some(start)
            })
            .collect();
        let nao: usize = sizes.iter().sum();
        let mut overlap = Matrix::zeros(nao, nao);
        for (i, left) in parsed.shells.iter().enumerate() {
            let left_functions = cartesian_functions(left, parsed.positions[left.atom]);
            let left_map = molden_to_internal(left.l).expect("map");
            for (j, right) in parsed.shells.iter().enumerate() {
                let right_functions = cartesian_functions(right, parsed.positions[right.atom]);
                let right_map = molden_to_internal(right.l).expect("map");
                let mut cart = Matrix::zeros(left_functions.len(), right_functions.len());
                for (a, fa) in left_functions.iter().enumerate() {
                    for (b, fb) in right_functions.iter().enumerate() {
                        cart[(a, b)] = overlap_cgto(fa, fb).expect("overlap");
                    }
                }
                let sph = crate::formula::diatomic::spherical_overlap_from_cartesian(
                    &cart, left.l, right.l,
                )
                .expect("spherical");
                for (mi, &ii) in left_map.iter().enumerate() {
                    for (mj, &jj) in right_map.iter().enumerate() {
                        overlap[(offsets[i] + mi, offsets[j] + mj)] = sph[(ii, jj)];
                    }
                }
            }
        }
        overlap
    }

    /// THE roundtrip gate: write water's wavefunction, re-read it, and from
    /// the FILE alone rebuild (a) CᵀSC = I, (b) per-atom Mulliken populations,
    /// (c) the molecular dipole — all against production values.
    #[test]
    fn the_molden_roundtrip_reproduces_the_production_wavefunction() {
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let analysis = generated
            .electronic_state
            .orbital_analysis()
            .expect("orbitals");
        let shells = production_shells(calc.parameters(), &molecule, &options).expect("shells");
        let directory = std::env::temp_dir().join("gxtb_molden_roundtrip");
        std::fs::create_dir_all(&directory).expect("scratch");
        let path = directory.join("water.molden");
        write_molden(&path, &molecule, &shells, &analysis).expect("write");
        let text = std::fs::read_to_string(&path).expect("read back");
        let parsed = parse_molden(&text);

        // (a) Orthonormality on the parsed basis: CᵀSC = I to 1e-10.
        //
        // One production artifact must be reproduced: the SCF adds a
        // conditioning shift to the overlap diagonal (S ← S + 1e-8·I,
        // `overlap_diagonal_shift`), and the MOs are orthonormal with respect
        // to THAT matrix. An external reader that rebuilds the bare S sees
        // CᵀSC = I − shift·CᵀC instead — a ~1e-8-level, documented deviation,
        // not a writer bug.
        let mut overlap = parsed_overlap(&parsed);
        for i in 0..overlap.nrows() {
            overlap[(i, i)] += options.overlap_diagonal_shift;
        }
        let nao = overlap.nrows();
        assert_eq!(parsed.orbitals.len(), nao, "one MO per AO for water RHF");
        let mut worst = 0.0f64;
        let mut worst_pair = (0usize, 0usize);
        for (i, (_, _, ci)) in parsed.orbitals.iter().enumerate() {
            for (j, (_, _, cj)) in parsed.orbitals.iter().enumerate() {
                let mut value = 0.0;
                for a in 0..nao {
                    for b in 0..nao {
                        value += ci[a] * overlap[(a, b)] * cj[b];
                    }
                }
                let target = if i == j { 1.0 } else { 0.0 };
                if (value - target).abs() > worst {
                    worst = (value - target).abs();
                    worst_pair = (i, j);
                }
            }
        }
        // Localization aid on failure: compare the rebuilt S against the
        // production S mapped through the SAME permutation.
        if worst >= 1.0e-10 {
            let production_overlap = generated
                .electronic_state
                .overlap
                .as_ref()
                .expect("production overlap");
            let map = ao_permutation(&shells).expect("permutation");
            let mut worst_s = 0.0f64;
            let mut worst_entry = (0usize, 0usize, 0.0f64, 0.0f64);
            for a in 0..nao {
                for b in 0..nao {
                    let production = production_overlap[(map[a], map[b])];
                    let delta = (overlap[(a, b)] - production).abs();
                    if delta > worst_s {
                        worst_s = delta;
                        worst_entry = (a, b, overlap[(a, b)], production);
                    }
                }
            }
            panic!(
                "CᵀSC deviates from identity by {worst:.3e} at MO pair {worst_pair:?}; \
                 rebuilt-vs-production S worst |Δ| = {worst_s:.3e} at AO ({}, {}): \
                 rebuilt {:.10} vs production {:.10}",
                worst_entry.0, worst_entry.1, worst_entry.2, worst_entry.3
            );
        }

        // Density in file AO order from the parsed occupations.
        let mut density = Matrix::zeros(nao, nao);
        for (_, occupation, coefficients) in &parsed.orbitals {
            for a in 0..nao {
                for b in 0..nao {
                    density[(a, b)] += occupation * coefficients[a] * coefficients[b];
                }
            }
        }

        // (b) Per-atom Mulliken populations against the production state.
        let ao_atom: Vec<usize> = parsed
            .shells
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.atom, 2 * s.l + 1))
            .collect();
        let mut populations_file = vec![0.0f64; molecule.len()];
        for a in 0..nao {
            let mut value = 0.0;
            for b in 0..nao {
                value += density[(a, b)] * overlap[(b, a)];
            }
            populations_file[ao_atom[a]] += value;
        }
        let state = &generated.electronic_state;
        let production_overlap = state.overlap.as_ref().expect("overlap");
        // The reference density is rebuilt from the SAME OrbitalSet the file
        // exports — NOT `state.density`. The analysis orbitals come from
        // re-diagonalizing the stored converged Fock, which differs from the
        // SCF's own density by the convergence residual (~1e-9 here); the
        // roundtrip gate must measure export fidelity, not that residual.
        let set = analysis.restricted.as_ref().expect("closed shell");
        let mut production_density = Matrix::zeros(nao, nao);
        for mo in 0..set.coefficients.ncols() {
            let occupation = set.occupations[mo];
            if occupation == 0.0 {
                continue;
            }
            for a in 0..nao {
                for b in 0..nao {
                    production_density[(a, b)] +=
                        occupation * set.coefficients[(a, mo)] * set.coefficients[(b, mo)];
                }
            }
        }
        let production_density = &production_density;
        let ao_populations =
            crate::scf::mulliken_ao_populations(production_density, production_overlap)
                .expect("populations");
        let mut populations_production = vec![0.0f64; molecule.len()];
        for shell in &shells {
            for p in 0..shell.ao_count {
                populations_production[shell.atom_index] += ao_populations[shell.ao_offset + p];
            }
        }
        for atom in 0..molecule.len() {
            if (populations_file[atom] - populations_production[atom]).abs() >= 1.0e-9 {
                // Localize: rebuilt S vs production S (through the
                // permutation) and rebuilt P vs production P.
                let map = ao_permutation(&shells).expect("permutation");
                let mut worst_s = (0.0f64, 0usize, 0usize);
                let mut worst_p = (0.0f64, 0usize, 0usize);
                for a in 0..nao {
                    for b in 0..nao {
                        let ds = (overlap[(a, b)] - production_overlap[(map[a], map[b])]).abs();
                        if ds > worst_s.0 {
                            worst_s = (ds, a, b);
                        }
                        let dp = (density[(a, b)] - production_density[(map[a], map[b])]).abs();
                        if dp > worst_p.0 {
                            worst_p = (dp, a, b);
                        }
                    }
                }
                panic!(
                    "atom {atom}: population from the file {:.12} vs production {:.12}; \
                     worst |dS| = {:.3e} at ({}, {}), worst |dP| = {:.3e} at ({}, {})",
                    populations_file[atom],
                    populations_production[atom],
                    worst_s.0,
                    worst_s.1,
                    worst_s.2,
                    worst_p.0,
                    worst_p.1,
                    worst_p.2
                );
            }
        }

        // (c) Dipole: production charges + FILE-rebuilt cumulative atomic
        // dipoles (the production convention, assembly.rs).
        let result = calc
            .calculate(&molecule, &generated.electronic_state)
            .expect("result");
        let charges = generated
            .electronic_state
            .atomic_charges
            .as_ref()
            .expect("charges");
        let mut dipole = [0.0f64; 3];
        for (atom, charge) in charges.iter().enumerate() {
            for axis in 0..3 {
                dipole[axis] += charge * molecule.atoms()[atom].position[axis];
            }
        }
        for axis in 0..3 {
            let power = {
                let mut p = [0usize; 3];
                p[axis] = 1;
                p
            };
            // mu_A = - sum_{mu in A, nu} P_{mu nu} <mu|(r - R_A)^e_axis|nu>,
            // origin at the bra atom (the AES gauge convention).
            for (i, left) in parsed.shells.iter().enumerate() {
                let origin = parsed.positions[left.atom];
                let left_functions = cartesian_functions(left, parsed.positions[left.atom]);
                let left_map = molden_to_internal(left.l).expect("map");
                let offset_i: usize = parsed.shells[..i].iter().map(|s| 2 * s.l + 1).sum();
                for (j, right) in parsed.shells.iter().enumerate() {
                    let right_functions = cartesian_functions(right, parsed.positions[right.atom]);
                    let right_map = molden_to_internal(right.l).expect("map");
                    let offset_j: usize = parsed.shells[..j].iter().map(|s| 2 * s.l + 1).sum();
                    let mut cart = Matrix::zeros(left_functions.len(), right_functions.len());
                    for (a, fa) in left_functions.iter().enumerate() {
                        for (b, fb) in right_functions.iter().enumerate() {
                            cart[(a, b)] = moment_cgto(fa, fb, origin, power).expect("moment");
                        }
                    }
                    let sph = crate::formula::diatomic::spherical_overlap_from_cartesian(
                        &cart, left.l, right.l,
                    )
                    .expect("spherical");
                    for (mi, &ii) in left_map.iter().enumerate() {
                        for (mj, &jj) in right_map.iter().enumerate() {
                            dipole[axis] -= density[(offset_i + mi, offset_j + mj)] * sph[(ii, jj)];
                        }
                    }
                }
            }
        }
        // 1e-7, not tighter: `result.dipole` is built from the SCF's own
        // density, while the file carries the re-diagonalized analysis
        // orbitals — the two differ by the SCF convergence residual (~1e-9 in
        // the density), which the moment contraction amplifies to ~1e-8.
        let production = result
            .dipole
            .expect("this fixture is molecular, so it has a length-gauge dipole");
        for axis in 0..3 {
            assert!(
                (dipole[axis] - production[axis]).abs() < 1.0e-7,
                "axis {axis}: dipole from the file {:.10} vs production {:.10}",
                dipole[axis],
                production[axis]
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    /// UHF export smoke: both spin channels land in the file, labelled, and
    /// the re-read file carries 2·nao orbitals. The full numeric roundtrip is
    /// the restricted test's job — the machinery is spin-blind past the
    /// channel loop, so this gate only pins that the loop emits both channels.
    #[test]
    fn the_uhf_export_writes_both_spin_channels() {
        let calc = crate::calculator::GxtbCalculator::new(
            ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let hydroxyl = Molecule::with_charge_and_multiplicity(
            vec![
                crate::molecule::Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, 0.0],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [0.0, 0.0, 1.83],
                },
            ],
            0,
            2,
        )
        .expect("OH radical");
        let options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&hydroxyl, options.clone())
            .expect("scf");
        let analysis = generated
            .electronic_state
            .orbital_analysis()
            .expect("orbitals");
        assert!(analysis.alpha.is_some() && analysis.beta.is_some());
        let shells = production_shells(calc.parameters(), &hydroxyl, &options).expect("shells");
        let directory = std::env::temp_dir().join("gxtb_molden_uhf");
        std::fs::create_dir_all(&directory).expect("scratch");
        let path = directory.join("oh.molden");
        write_molden(&path, &hydroxyl, &shells, &analysis).expect("write");
        let text = std::fs::read_to_string(&path).expect("read back");
        assert!(text.contains(" Spin= Alpha") && text.contains(" Spin= Beta"));
        let parsed = parse_molden(&text);
        let nao: usize = shells.iter().map(|s| 2 * s.angular_momentum + 1).sum();
        assert_eq!(
            parsed.orbitals.len(),
            2 * nao,
            "alpha + beta channels must both be present"
        );
        let _ = std::fs::remove_file(&path);
    }
}

// ---------------------------------------------------------------------------
// Public entry point (design §11c (the surface-wiring backlog)).
//
// `write_molden` and `production_shells` stay `pub(crate)` because their
// `ShellBasis` argument is an internal basis representation whose layout is not
// a stable public contract. The composed call below IS the library API: it
// takes only public types, so Python, ASE and the CLI reach the writer the same
// way.
// ---------------------------------------------------------------------------

/// Where the `[GTO]` block's contraction came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoldenBasisSource {
    /// The converged SCF state's own q-vSZP drivers (`basis_q_input` /
    /// `basis_cn_input`) — by construction the basis the `[MO]` coefficients
    /// belong to, and checked entrywise against the state's overlap.
    ScfState,
    /// Rebuilt from `parameters + molecule + options` because no state was
    /// supplied. Exact only when the options determine the drivers; proved by
    /// `CᵀSC = I` rather than assumed.
    OptionsReconstruction,
}

impl MoldenBasisSource {
    /// A one-line label for a CLI/Python report.
    pub fn label(self) -> &'static str {
        match self {
            Self::ScfState => "dynamic q-vSZP from the converged SCF state",
            Self::OptionsReconstruction => "dynamic q-vSZP rebuilt from parameters + options",
        }
    }
}

/// What a Molden export actually wrote, with the numbers that prove it.
///
/// Per design §2.2 `converged` and `warnings` are derived from the RETURNED
/// measurements below — never from a captured log — so a parallel caller reads
/// its own result and not another thread's sink.
#[derive(Clone, Debug)]
pub struct MoldenExport {
    /// The file written.
    pub path: PathBuf,
    /// Which basis the `[GTO]` block carries.
    pub basis_source: MoldenBasisSource,
    /// AOs per spin channel (= rows of each `[MO]` column).
    pub ao_count: usize,
    /// Total `[MO]` records written across all spin channels.
    pub orbital_count: usize,
    /// Per-shell radial norm of the internal contraction, worst `|nrm − 1|`.
    /// The writer divides the printed coefficients by `nrm` and multiplies the
    /// MO coefficients by it, so this cancels exactly; it is reported because
    /// a large value would mean the metric normalization had drifted.
    pub radial_norm_max_deviation: f64,
    /// `max |S_written − S_production|` over all AO pairs, with `S_written`
    /// re-contracted from the primitives in the `[GTO]` block. `None` when no
    /// production overlap was available (the no-state entry point).
    ///
    /// THIS is the number that separates the dynamic basis from a static one:
    /// self-consistency round trips are green either way.
    pub overlap_max_deviation: Option<f64>,
    /// `max |CᵀSC − I|` from the written contraction and the written columns.
    pub orthonormality_max_deviation: f64,
    /// `max |P_file − P_scf|`, with `P_file` rebuilt from the written `Occup`
    /// column and coefficient columns. `None` without a state.
    ///
    /// This is what separates an occupation list that merely has the right SUM
    /// from one that is the filling the SCF actually used.
    pub density_max_deviation: Option<f64>,
    /// `Σ Occup` over every written MO.
    pub written_electrons: f64,
    /// The state's electron count, when one was available to check against.
    pub expected_electrons: Option<f64>,
    /// Every measurement is inside its tolerance.
    pub converged: bool,
    /// Non-fatal observations (an unavailable cross-check, a state whose SCF
    /// did not itself converge). Fatal disagreements are errors, not warnings.
    pub warnings: Vec<String>,
}

fn reject_periodic(molecule: &Molecule) -> Result<()> {
    if molecule.cell().is_some() {
        return Err(GxtbError::InvalidInput(
            "the Molden export is molecular only (the format has no periodic Bloch \
             wavefunction section this writer supports); a cell is refused rather than \
             approximated"
                .to_string(),
        ));
    }
    Ok(())
}

/// Every `[MO]` channel in the order the writer emits them, paired with the
/// occupancy one fully-filled MO carries there (2 restricted, 1 per spin) —
/// the factor a Fermi filling is scaled by.
fn channels_with_occupancy(analysis: &OrbitalAnalysis) -> Vec<(&OrbitalSet, f64)> {
    analysis
        .restricted
        .iter()
        .map(|set| (set, 2.0))
        .chain(analysis.alpha.iter().map(|set| (set, 1.0)))
        .chain(analysis.beta.iter().map(|set| (set, 1.0)))
        .collect()
}

/// Every `[MO]` channel in the order the writer emits them.
fn channels(analysis: &OrbitalAnalysis) -> Vec<&OrbitalSet> {
    channels_with_occupancy(analysis)
        .into_iter()
        .map(|(set, _)| set)
        .collect()
}

/// The `Occup` column against the filling the run's OWN electronic temperature
/// produces — the occupation check for the routes that have no converged
/// density to compare against.
///
/// [`OrbitalAnalysis`] fills AUFBAU because it sees no run options, so at
/// `kt > 0` it is not the filling the SCF's density step used. That list is
/// attached to the correct coefficient columns, carries the correct electron
/// COUNT and leaves `CᵀSC = I` untouched, so it survives every other check in
/// this file — while a viewer draws a density the calculation never produced.
/// Rebuild the filling with the SCF's own routine and refuse a column that is
/// not it.
fn verify_occupations_against_temperature(
    options: &GeneratedScfOptions,
    analysis: &OrbitalAnalysis,
) -> Result<()> {
    let kt = options.resolved_electronic_kt();
    if !(kt > 0.0) {
        return Ok(());
    }
    for (set, occupancy) in channels_with_occupancy(analysis) {
        // The channel's own electron count, taken from the column being
        // checked: whichever filling it is, both lists distribute the same
        // number — which is exactly why a count check cannot separate them.
        let electrons = set.occupations.iter().sum::<f64>() / occupancy;
        let expected = crate::scf::fermi_occupations(&set.energies, electrons, kt);
        let mut worst = 0.0f64;
        let mut worst_index = 0usize;
        for (index, (written, target)) in set.occupations.iter().zip(expected.iter()).enumerate() {
            let delta = (written - occupancy * target).abs();
            // `total_cmp`: `delta > worst` is FALSE for a NaN delta, which
            // would drop the offending MO instead of naming it.
            if delta.total_cmp(&worst).is_gt() {
                worst = delta;
                worst_index = index;
            }
        }
        // Negated form: `worst >= tol` is FALSE for NaN, so the positive form
        // lets a non-finite Occup column through the refusal.
        if !(worst < MOLDEN_OCCUPATION_TOLERANCE) {
            return Err(GxtbError::InvalidInput(format!(
                "Molden export refused: the Occup column is not the filling this run's \
                 electronic temperature (kt = {kt} Eh) produces — MO {worst_index} is off by \
                 {worst:.3e} (tolerance {MOLDEN_OCCUPATION_TOLERANCE:.1e}). \
                 `ElectronicState::orbital_analysis` fills AUFBAU whatever the temperature, \
                 and an aufbau Occup column on a Fermi-smeared SCF carries the right electron \
                 count while describing a different density. Build the analysis with \
                 `output::orbitals::orbital_report(state, options.resolved_electronic_kt())` \
                 and export `&report.analysis`"
            )));
        }
    }
    Ok(())
}

/// What a converged state can be checked against.
struct StateReference<'a> {
    /// The SCF's CONDITIONED overlap `S + shift·I`.
    overlap: &'a Matrix,
    /// The SCF's own total AO density — the reference for the `Occup` column.
    density: Option<&'a Matrix>,
    /// Electrons the `Occup` column must sum to.
    electrons: Option<f64>,
    /// Whether the SCF itself converged.
    converged: bool,
}

/// Prove the file: re-contract what was written, build `S` from it, and check
/// it against the production overlap (when there is one) and against the
/// written coefficient columns.
///
/// The state's overlap is the CONDITIONED one; the shift is removed before the
/// entrywise basis comparison and re-added before the orthonormality check,
/// because the exported MOs are orthonormal with respect to the conditioned
/// matrix.
fn verify_export(
    path: &Path,
    options: &GeneratedScfOptions,
    shells: &[ShellBasis],
    analysis: &OrbitalAnalysis,
    reference: Option<StateReference<'_>>,
    basis_source: MoldenBasisSource,
) -> Result<MoldenExport> {
    let production_overlap = reference.as_ref().map(|state| state.overlap);
    let expected_electrons = reference.as_ref().and_then(|state| state.electrons);
    let scf_converged = reference.as_ref().map(|state| state.converged);
    let norms = shell_radial_norms(shells)?;
    // `total_cmp`, not `f64::max`: `f64::max` RETURNS THE OTHER ARGUMENT
    // when one side is NaN, so a non-finite radial norm would be swallowed and
    // reported as a clean `0.0`. Same convention as `hessian::rigid_body` and
    // `phonon::dynmat::acoustic_sum_rule_residual`.
    let radial_norm_max_deviation =
        norms
            .iter()
            .map(|nrm| (nrm - 1.0).abs())
            .fold(0.0f64, |worst, value| {
                if value.total_cmp(&worst).is_gt() {
                    value
                } else {
                    worst
                }
            });
    let overlap = written_overlap_molden_order(shells, &norms)?;
    let scales = molden_ao_scales(shells, &norms);
    let map = ao_permutation(shells)?;
    let nao = overlap.nrows();
    let mut warnings = Vec::new();

    // (1) The basis itself, entrywise against production. The written AO is
    // `chi/nrm`, so its overlap is `S/(nrm_a nrm_b)`: scale back before
    // comparing rather than comparing a rescaled matrix.
    let overlap_max_deviation = match production_overlap {
        Some(production) => {
            if production.nrows() != nao || production.ncols() != nao {
                return Err(GxtbError::DimensionMismatch {
                    context: "Molden basis proof against the production overlap".to_string(),
                    expected: format!("{nao}x{nao} production overlap"),
                    actual: format!("{}x{}", production.nrows(), production.ncols()),
                });
            }
            let mut worst = 0.0f64;
            let mut worst_entry = (0usize, 0usize, 0.0f64, 0.0f64);
            for a in 0..nao {
                for b in 0..nao {
                    let rebuilt = overlap[(a, b)] * scales[a] * scales[b];
                    let mut target = production[(map[a], map[b])];
                    if a == b {
                        target -= options.overlap_diagonal_shift;
                    }
                    let delta = (rebuilt - target).abs();
                    // `total_cmp`, see the occupation check above.
                    if delta.total_cmp(&worst).is_gt() {
                        worst = delta;
                        worst_entry = (a, b, rebuilt, target);
                    }
                }
            }
            if !(worst < MOLDEN_OVERLAP_TOLERANCE) {
                return Err(GxtbError::InvalidInput(format!(
                    "Molden export refused: the overlap rebuilt from the [GTO] block this \
                     writer just emitted differs from the production overlap of the same SCF \
                     state by {worst:.3e} (tolerance {MOLDEN_OVERLAP_TOLERANCE:.1e}), worst at \
                     Molden AO ({}, {}): rebuilt {:.12} vs production {:.12}. The q-vSZP \
                     contraction is a function of the converged charges and coordination \
                     numbers, so this means the emitted basis is NOT the one the MO \
                     coefficients belong to",
                    worst_entry.0, worst_entry.1, worst_entry.2, worst_entry.3
                )));
            }
            Some(worst)
        }
        None => {
            warnings.push(
                "no SCF state supplied: the [GTO] block is a reconstruction from the run \
                 options and was proved only by CᵀSC = I, not against the production overlap"
                    .to_string(),
            );
            None
        }
    };

    // (2) The written columns against the written basis. Conditioned to match
    // what the SCF diagonalized (`S + shift·I`).
    let mut orthonormality_max_deviation = 0.0f64;
    let mut orbital_count = 0usize;
    let mut written_electrons = 0.0f64;
    // The density the Occup column + coefficient columns actually describe, in
    // INTERNAL AO order so it can be compared against the SCF's own density.
    let mut file_density = Matrix::zeros(nao, nao);
    for set in channels(analysis) {
        if set.coefficients.nrows() != map.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "Molden MO export".to_string(),
                expected: format!("{} AOs from the shell list", map.len()),
                actual: format!("{} coefficient rows", set.coefficients.nrows()),
            });
        }
        orbital_count += set.coefficients.ncols();
        written_electrons += set.occupations.iter().sum::<f64>();
        // Columns as written: internal row `map[a]`, scaled by `nrm`.
        let nmo = set.coefficients.ncols();
        let mut written = Matrix::zeros(nao, nmo);
        for mo in 0..nmo {
            for a in 0..nao {
                written[(a, mo)] = set.coefficients[(map[a], mo)] * scales[a];
            }
        }
        // (S + shift·I) C, then Cᵀ(...) — O(nao^2 nmo), not a triple loop over
        // the full quartet.
        let mut sc = Matrix::zeros(nao, nmo);
        for a in 0..nao {
            for mo in 0..nmo {
                let mut value = options.overlap_diagonal_shift * written[(a, mo)];
                for b in 0..nao {
                    value += overlap[(a, b)] * written[(b, mo)];
                }
                sc[(a, mo)] = value;
            }
        }
        for i in 0..nmo {
            for j in 0..nmo {
                let mut value = 0.0;
                for a in 0..nao {
                    value += written[(a, i)] * sc[(a, j)];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                // `total_cmp`, not `f64::max`: a NaN coefficient must carry through to
                // `CᵀSC − I` rather than leave it reading as orthonormal.
                let deviation = (value - target).abs();
                if deviation.total_cmp(&orthonormality_max_deviation).is_gt() {
                    orthonormality_max_deviation = deviation;
                }
            }
        }
        for (mo, &occupation) in set.occupations.iter().enumerate().take(nmo) {
            if occupation == 0.0 {
                continue;
            }
            for a in 0..nao {
                let left = occupation * set.coefficients[(a, mo)];
                for b in 0..nao {
                    file_density[(a, b)] += left * set.coefficients[(b, mo)];
                }
            }
        }
    }
    if !(orthonormality_max_deviation < MOLDEN_ORTHONORMALITY_TOLERANCE) {
        return Err(GxtbError::InvalidInput(format!(
            "Molden export refused: the coefficient columns are not orthonormal in the basis \
             the [GTO] block describes (max |CᵀSC − I| = {orthonormality_max_deviation:.3e}, \
             tolerance {MOLDEN_ORTHONORMALITY_TOLERANCE:.1e}). The MOs were converged in the \
             DYNAMIC q-vSZP basis; a [GTO] block built from different charges or coordination \
             numbers describes a different wavefunction"
        )));
    }

    // (3) Occupations against the electron count they claim to distribute.
    if let Some(expected) = expected_electrons
        && !((written_electrons - expected).abs() < MOLDEN_ELECTRON_TOLERANCE)
    {
        return Err(GxtbError::InvalidInput(format!(
            "Molden export refused: the written Occup numbers sum to {written_electrons} but \
             the converged state carries {expected} electrons. The occupation column and the \
             coefficient columns would describe different densities"
        )));
    }
    // (4) The Occup column against the density the SCF actually converged.
    //
    // A count check alone cannot see the failure this catches: the analysis
    // fills aufbau (2/0), while the SCF density is built with the run's
    // electronic temperature. Both distribute the same NUMBER of electrons, so
    // only the density tells them apart — and a Molden viewer draws the
    // density, not the count.
    let density_max_deviation = match reference.as_ref().and_then(|state| state.density) {
        Some(production) if production.nrows() == nao && production.ncols() == nao => {
            let mut worst = 0.0f64;
            let mut worst_entry = (0usize, 0usize);
            for a in 0..nao {
                for b in 0..nao {
                    let delta = (file_density[(a, b)] - production[(a, b)]).abs();
                    // `total_cmp`, see the occupation check above.
                    if delta.total_cmp(&worst).is_gt() {
                        worst = delta;
                        worst_entry = (a, b);
                    }
                }
            }
            // The floor is scaled to the run's own SCF density tolerance for the
            // same reason as `orbitals::orbital_report_for_run`: the written
            // orbitals are eigenvectors of the stored Fock and differ from the
            // SCF's mixed density by its residual, which tracks the tolerance
            // requested.
            let density_tolerance = if options.scf.density_tolerance.is_finite()
                && options.scf.density_tolerance > 0.0
            {
                MOLDEN_DENSITY_TOLERANCE.max(options.scf.density_tolerance)
            } else {
                MOLDEN_DENSITY_TOLERANCE
            };
            // Negated form, see the occupation check above.
            if !(worst < density_tolerance) {
                return Err(GxtbError::InvalidInput(format!(
                    "Molden export refused: the density implied by the written Occup column \
                     and coefficient columns differs from the SCF's converged density by \
                     {worst:.3e} at internal AO {worst_entry:?} (tolerance \
                     {density_tolerance:.1e}). The occupations and the orbitals they \
                     label do not describe the same wavefunction. Likely causes, most \
                     common first: (1) the SCF was converged loosely and its residual \
                     exceeds even the scaled tolerance -- tighten --scf-density-tol; \
                     (2) an aufbau occupation list attached to a Fermi-smeared SCF (a \
                     non-zero electronic temperature)"
                )));
            }
            Some(worst)
        }
        Some(_) => {
            warnings.push(
                "the state's density has a different AO dimension than the exported basis; \
                 the Occup column could not be checked against it"
                    .to_string(),
            );
            None
        }
        None => None,
    };
    // No density to compare against (no state, or a state that carries none):
    // fall back to rebuilding the filling from the run's own temperature. This
    // is the only occupation check the no-state route — the one the CLI and
    // Python use — has.
    if density_max_deviation.is_none() {
        verify_occupations_against_temperature(options, analysis)?;
    }
    if let Some(false) = scf_converged {
        warnings.push(
            "the SCF state this wavefunction came from is not flagged converged; the file is \
             a faithful export of an unconverged state"
                .to_string(),
        );
    }

    Ok(MoldenExport {
        path: path.to_path_buf(),
        basis_source,
        ao_count: nao,
        orbital_count,
        radial_norm_max_deviation,
        overlap_max_deviation,
        orthonormality_max_deviation,
        density_max_deviation,
        written_electrons,
        expected_electrons,
        // The export's own checks all refuse rather than warn, so the only
        // verdict this flag can carry is the SCF's (a compliance review: it
        // was hard-coded `true` while an unconverged SCF only warned).
        converged: scf_converged.unwrap_or(true),
        warnings,
    })
}

/// Delete the file a refusal just rejected, so no wrong-basis export survives
/// on disk for a viewer to pick up.
///
/// The proof has to READ what the writer emitted, so the file necessarily
/// exists by the time [`verify_export`] can refuse it. Leaving it there would
/// defeat the whole point of refusing: a Molden file whose `[GTO]` block is not
/// the basis its `[MO]` columns belong to looks perfectly ordinary in a viewer.
/// A failed removal is folded into the refusal rather than replacing it.
fn discard_refused(path: &Path, refusal: GxtbError) -> GxtbError {
    match std::fs::remove_file(path) {
        Ok(()) => refusal,
        Err(error) => GxtbError::InvalidInput(format!(
            "{refusal}. The refused file {} could NOT be removed ({error}); delete it by hand \
             before opening anything in a viewer",
            path.display()
        )),
    }
}

/// The electron count the `Occup` column must sum to, from the converged state.
fn expected_electron_count(state: &GeneratedScfState) -> Option<f64> {
    let electronic = &state.electronic_state;
    match (
        electronic.alpha_electron_count,
        electronic.beta_electron_count,
    ) {
        (Some(alpha), Some(beta)) => Some(alpha as f64 + beta as f64),
        _ => electronic.electron_count.map(|count| count as f64),
    }
}

/// Write a Molden wavefunction file from a CONVERGED SCF state — the exact
/// route, and the one to prefer.
///
/// The `[GTO]` block is rebuilt from the state's own q-vSZP drivers
/// (`basis_q_input`, `basis_cn_input`), so the contraction it prints is the
/// dynamic one the MO coefficients were converged in even when the outer
/// q-vSZP charge loop iterated, an explicit `initial_charges` was supplied, or
/// a `basis_qeff_override` was in force — none of which
/// [`write_molden_wavefunction`] can recover from options alone.
///
/// The returned [`MoldenExport`] carries the measured proof: the overlap
/// rebuilt from the emitted primitives against the state's production overlap,
/// `CᵀSC = I` from the written columns, and `Σ Occup` against the electron
/// count. Any of them outside tolerance is an error, not a warning.
///
/// Refuses a periodic cell: the format has no periodic Bloch wavefunction
/// section this writer supports.
pub fn write_molden_wavefunction_from_state(
    path: &Path,
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &GeneratedScfState,
    analysis: &OrbitalAnalysis,
) -> Result<MoldenExport> {
    reject_periodic(molecule)?;
    // The H0 CN is not a contraction driver (it only sets the H0 self-energy
    // level, which no Molden section carries), and the state does not store
    // it; rebuilding it with the run's own shift view is exact for every
    // quantity this file does write.
    let h0_cn = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters,
        molecule,
        options.nn_shift_view(),
    )?
    .values;
    let shells = shells_from_drivers(
        parameters,
        molecule,
        options,
        &state.basis_q_input,
        &state.basis_cn_input,
        &h0_cn,
    )?;
    write_molden(path, molecule, &shells, analysis)?;
    verify_export(
        path,
        options,
        &shells,
        analysis,
        Some(StateReference {
            overlap: &state.overlap,
            density: state.electronic_state.density.as_ref(),
            electrons: expected_electron_count(state),
            converged: state.scc_converged && state.scf.converged,
        }),
        MoldenBasisSource::ScfState,
    )
    .map_err(|refusal| discard_refused(path, refusal))
}

/// Write a Molden wavefunction file for a converged molecular calculation.
///
/// `analysis` is the orbital analysis of the SAME state (`ElectronicState::
/// orbital_analysis`); the basis is rebuilt from the parameters and options so
/// callers never handle the internal shell representation.
///
/// The reconstruction is exact whenever the options determine the q-vSZP
/// drivers, which is the default. When they do not — an iterating outer
/// q-vSZP charge loop, a forced basis charge — this call REFUSES instead of
/// writing a contraction the coefficients do not belong to; pass the converged
/// state to [`write_molden_wavefunction_from_state`] to export those runs.
///
/// Kept returning `()` for callers that only want the file; the measured proof
/// is available from [`write_molden_wavefunction_checked`].
///
/// Refuses a periodic cell: the format has no periodic Bloch wavefunction
/// section this writer supports.
pub fn write_molden_wavefunction(
    path: &Path,
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    analysis: &OrbitalAnalysis,
) -> Result<()> {
    write_molden_wavefunction_checked(path, parameters, molecule, options, analysis).map(|_| ())
}

/// [`write_molden_wavefunction`] returning the measured export report.
///
/// Without a state there is no production overlap to compare against, so the
/// basis is proved by `CᵀSC = I` alone — decisive for a wrong contraction, but
/// blind to a mistake shared by the writer and the reader (see the module
/// docs' honest limit). There is no converged density either, so the `Occup`
/// column is instead rebuilt from the run's own electronic temperature: at
/// `kt > 0` an aufbau list is refused, because the analysis a caller gets from
/// [`crate::calculator::ElectronicState::orbital_analysis`] is not the filling
/// such a run converged. Build it with
/// [`crate::output::orbitals::orbital_report`] and pass `&report.analysis`.
pub fn write_molden_wavefunction_checked(
    path: &Path,
    parameters: &ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    analysis: &OrbitalAnalysis,
) -> Result<MoldenExport> {
    reject_periodic(molecule)?;
    let shells = production_shells(parameters, molecule, options)?;
    write_molden(path, molecule, &shells, analysis)?;
    verify_export(
        path,
        options,
        &shells,
        analysis,
        None,
        MoldenBasisSource::OptionsReconstruction,
    )
    .map_err(|refusal| discard_refused(path, refusal))
}
