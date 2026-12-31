// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Band structure and density of states from a converged periodic state.
//!
//! DOS uses the SCF grid energies. Paths Fourier-interpolate S^-1/2 F S^-1/2
//! and reconstruct the AO Fock with the unfolded Gaussian metric. Both
//! matrices agree with the original SCF grid; no additional SCF is performed.
//! Path density resolves this interpolant and does not establish k convergence.
//! An indirect gap is computed over sampled band edges without clamping.
//! DOS broadening below sampled level spacings reveals those discrete levels.
//! The returned messages describe sampling and numerical diagnostics.
//! An open-shell state is reported per spin channel, each with its own Fermi
//! level: the alpha channel in the report itself, the beta one in
//! [`BandsDosReport::beta`], one state per band in each density of states.

use std::path::Path;

use crate::dfpt::ground_state::{BlochGroundState, ReferenceChannel};
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::{GeneratedScfState, KscfBands};
use crate::molecule::Molecule;
use crate::periodic::{DensityOfStates, Lattice};

/// Hartree → eV, for the report's parenthetical eV columns.
const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// Number of electronic path samples per segment, including both endpoints.
pub const DEFAULT_BAND_PATH_POINTS: usize = 41;

/// What to compute, and where to save it.
///
/// Deliberately NOT `Default`: `points_per_segment = 0` and
/// `dos_broadening_ev = 0.0` are both invalid, and a derived `Default` would
/// hand a caller a struct that looks usable and divides by zero. Every field
/// is named at every construction site.
#[derive(Clone, Debug)]
pub struct BandsDosOptions<'a> {
    /// `--bands the design notes` (see [`crate::periodic::parse_k_path`]); `None` skips
    /// the band path.
    pub band_path: Option<&'a str>,
    /// Samples per path segment, including both endpoints. A shared vertex appears once.
    pub points_per_segment: usize,
    /// Where to write the band table, if anywhere.
    pub bands_save: Option<&'a Path>,
    /// Whether to compute the density of states.
    pub dos: bool,
    /// Gaussian broadening of the DOS, in eV.
    pub dos_broadening_ev: f64,
    /// Number of DOS energy grid points.
    pub dos_points: usize,
    /// Where to write the DOS table, if anywhere.
    pub dos_save: Option<&'a Path>,
}

/// The interpolated band path.
#[derive(Clone, Debug)]
pub struct BandPathData {
    /// The `--bands` spec that produced it.
    pub spec: String,
    /// Path coordinate of each sample (bohr⁻¹).
    pub distances: Vec<f64>,
    /// Cartesian k of each sample (bohr⁻¹).
    pub kpoints_cartesian: Vec<[f64; 3]>,
    /// Fractional k of each sample.
    pub kpoints_fractional: Vec<[f64; 3]>,
    /// `energies[point][band]`, Hartree.
    pub energies: Vec<Vec<f64>>,
    /// `(sample index, label)` for the path vertices.
    pub ticks: Vec<(usize, String)>,
}

/// Band structure and/or DOS of a converged k-point run, with the narration.
/// Of an open-shell run the fields are those of the alpha channel, and
/// [`Self::beta`] holds the same report for the beta channel.
#[derive(Clone, Debug)]
pub struct BandsDosReport {
    /// The k grid that was sampled.
    pub kpoint_grid: [usize; 3],
    /// Fermi level of the SCF run (Hartree).
    pub fermi_level: f64,
    /// Sampled excitation gap (Hartree), zero for overlapping bands.
    pub band_gap: Option<f64>,
    /// Signed CBM minus VBM (Hartree), negative for overlapping bands.
    pub signed_indirect_gap: Option<f64>,
    pub band_character: crate::integrals::BandCharacter,
    /// Zero-based band indices of the sampled extrema.
    pub valence_band_index: Option<usize>,
    pub conduction_band_index: Option<usize>,
    /// The DIRECT gap: the smallest `CBM(k) − VBM(k)` at a SINGLE sampled `k`,
    /// with that k point's index. Available when integer filling selects two adjacent bands.
    ///
    /// The direct gap is what an optical measurement sees, and it is never
    /// smaller than the indirect one — a relation this module ASSERTS rather
    /// than assumes, since violating it means the two searches disagree about
    /// which states are occupied.
    pub direct_band_gap: Option<(usize, f64)>,
    /// The k index where the valence band maximum sits, and its energy (Eh).
    pub valence_band_maximum: Option<(usize, f64)>,
    /// The k index where the conduction band minimum sits, and its energy.
    pub conduction_band_minimum: Option<(usize, f64)>,
    /// Fractional coordinates of the SCF k points.
    pub kpoints_fractional: Vec<[f64; 3]>,
    /// Their integration weights.
    pub kpoint_weights: Vec<f64>,
    /// `scf_band_energies[k][band]`, Hartree.
    pub scf_band_energies: Vec<Vec<f64>>,
    /// The interpolated path, when one was requested.
    pub band_path: Option<BandPathData>,
    /// The broadened density of states, when requested.
    pub dos: Option<DensityOfStates>,
    /// The beta channel of an open-shell run; `None` for a closed shell. Its
    /// `messages` and `warnings` are empty: the lines of both channels are in
    /// this report's.
    pub beta: Option<Box<BandsDosReport>>,
    /// Every line the CLI prints for this report, in order.
    pub messages: Vec<String>,
    /// The subset of `messages` that crossed a threshold.
    pub warnings: Vec<String>,
}

/// Band structure along a k path and/or the density of states, from a
/// converged k-point run.
///
/// Refuses a run without `--kpoints`: at Γ alone there is exactly one k point,
/// so a "band structure" would be a single column and a "density of states" a
/// single set of delta functions — neither is what the name promises.
///
/// The save paths are part of the OPTIONS rather than the caller's job because
/// the CLI's line order interleaves the "written to" lines with the narration;
/// keeping the writes here is what lets every surface see the same sequence.
pub fn bands_and_dos(
    generated: &GeneratedScfState,
    molecule: &Molecule,
    primitive_cell: Option<&Lattice>,
    kpoint_grid: Option<[usize; 3]>,
    options: &BandsDosOptions<'_>,
) -> Result<BandsDosReport> {
    if options.bands_save.is_some() && options.band_path.is_none() {
        return Err(GxtbError::InvalidInput("saving bands requires an electronic band path".into()));
    }
    let Some(grid) = kpoint_grid else {
        return Err(GxtbError::InvalidInput(
            "the band structure and the density of states need a k-point sampling: give a \
             grid (--kpoints N1 N2 N3 on the CLI, kpoints=/kpts= on the Python and ASE \
             surfaces). At Γ alone there is one k point, so there is no band dispersion to \
             plot and no Brillouin zone to integrate"
                .to_string(),
        ));
    };
    let Some(bands) = generated.kpoint_bands.as_ref() else {
        return Err(GxtbError::InvalidInput(
            "bands/DOS: the run produced no k-resolved bands".to_string(),
        ));
    };

    let mut log = ReportLog::new();
    log.say(String::new());
    let mut channel = |bands: &KscfBands, channel: ReferenceChannel| {
        channel_report(generated, molecule, primitive_cell, grid, options, bands, channel, &mut log)
    };
    let mut report = match generated.kpoint_bands_beta.as_ref() {
        None => channel(bands, ReferenceChannel::Restricted)?,
        Some(beta) => {
            let mut alpha = channel(bands, ReferenceChannel::Alpha)?;
            alpha.beta = Some(Box::new(channel(beta, ReferenceChannel::Beta)?));
            alpha
        }
    };
    (report.messages, report.warnings) = log.into_parts();
    Ok(report)
}

/// Write one channel's table; the beta table follows the alpha one in the same
/// file, two blank lines apart.
fn save_table(destination: &Path, channel: ReferenceChannel, text: &str) -> Result<()> {
    use std::io::Write;
    match channel {
        ReferenceChannel::Restricted => std::fs::write(destination, text)?,
        ReferenceChannel::Alpha => std::fs::write(destination, format!("# spin alpha\n{text}"))?,
        ReferenceChannel::Beta => std::fs::OpenOptions::new()
            .append(true)
            .open(destination)?
            .write_all(format!("\n\n# spin beta\n{text}").as_bytes())?,
    }
    Ok(())
}

/// The report of one spin channel (or of a closed shell); its lines go to
/// `log`.
#[allow(clippy::too_many_arguments)]
fn channel_report(
    generated: &GeneratedScfState,
    molecule: &Molecule,
    primitive_cell: Option<&Lattice>,
    grid: [usize; 3],
    options: &BandsDosOptions<'_>,
    bands: &KscfBands,
    channel: ReferenceChannel,
    log: &mut ReportLog,
) -> Result<BandsDosReport> {
    if channel != ReferenceChannel::Restricted {
        log.say(format!("spin channel: {}", channel.label()));
    }
    log.say(format!(
        "k sampling: {}x{}x{} ({} points), E_F = {:.6} Eh ({:.4} eV)",
        grid[0],
        grid[1],
        grid[2],
        bands.kpoints.len(),
        bands.fermi_level,
        bands.fermi_level * HARTREE_TO_EV
    ));
    let edges = bands.spectral_edges();
    let band_gap = edges.excitation_gap();
    let signed_indirect_gap = edges.indirect_gap;
    let valence_band_maximum = edges.valence.map(|(k, _, e)| (k, e));
    let conduction_band_minimum = edges.conduction.map(|(k, _, e)| (k, e));
    let direct_band_gap = edges.direct_gap;
    if edges.character != crate::integrals::BandCharacter::Insulator {
        log.say(format!("sampled band character: {}", edges.character.as_str()));
    }
    if let Some(gap) = band_gap {
        log.say(format!(
            "excitation band gap on the sampled grid = {:.6} Eh ({:.4} eV)",
            gap, gap * HARTREE_TO_EV
        ));
    }
    if let Some(gap) = signed_indirect_gap {
        log.say(format!("indirect band gap on the sampled grid = {:.6} Eh ({:.4} eV) [signed CBM - VBM]", gap, gap * HARTREE_TO_EV));
    }
    if let (Some((index, direct)), Some(indirect)) = (direct_band_gap, band_gap) {
        let k = bands.kpoints[index].fractional;
        log.say(format!(
            "direct band gap = {:.6} Eh ({:.4} eV) at k = ({:.4}, {:.4}, {:.4})",
            direct,
            direct * HARTREE_TO_EV,
            k[0],
            k[1],
            k[2]
        ));
        // Never smaller than the indirect gap, by construction: the indirect
        // search minimises over k PAIRS and the direct one over the diagonal
        // of that same set. A violation means the two searches disagreed about
        // which states are occupied, which is a defect and not a property of
        // the material.
        if direct < indirect - 1.0e-12 {
            log.warn(format!(
                "WARNING [bands] the direct gap {direct:.6} Eh is SMALLER than the indirect \
                 gap {indirect:.6} Eh, which is impossible: the two searches disagree about \
                 the occupied set"
            ));
        }
        if let (Some((vbm_k, _)), Some((cbm_k, _))) =
            (valence_band_maximum, conduction_band_minimum)
        {
            log.say(if vbm_k == cbm_k {
                format!("band edges: both at k index {vbm_k} (direct-gap material)")
            } else {
                format!(
                    "band edges: VBM at k index {vbm_k}, CBM at k index {cbm_k} \
                     (indirect-gap material on this sampling)"
                )
            });
        }
    }

    let mut band_path = None;
    if let Some(spec) = options.band_path {
        let cell = primitive_cell.ok_or_else(|| {
            GxtbError::InvalidInput(
                "a band PATH needs the primitive cell, and none was recorded for this run"
                    .to_string(),
            )
        })?;
        let vertices = crate::periodic::parse_k_path(spec)?;
        let path = crate::periodic::sample_k_path(cell, &vertices, options.points_per_segment)?;
        let ground = if channel == ReferenceChannel::Restricted {
            BlochGroundState::from_supercell_state(generated, molecule, grid)?
        } else {
            BlochGroundState::from_supercell_state_for_spin(generated, molecule, grid, channel)?
        };
        let centres =
            crate::dfpt::field::primitive_ao_positions(generated, molecule, ground.nao_primitive)?;
        let images = crate::dfpt::dk_sternheimer::BlochImages::of_unaliased_metric(
            &ground, &centres, generated, molecule,
        )?;
        let structure = super::bandstructure::interpolate_bands_matched_metric(
            &images,
            &path,
            bands.fermi_level,
        )?;
        log.say("band-path interpolation: matched orthogonal Hamiltonian with unfolded Gaussian metric; SCF-grid equivalence checked");
        log.say(format!(
            "bands: {} points along '{spec}' — FOURIER INTERPOLATION on the {}x{}x{} torus, so \
             its resolution is the k GRID's, not the path's; a denser path smooths the curve \
             without adding information (use a larger --kpoints for that)",
            structure.energies.len(),
            grid[0],
            grid[1],
            grid[2]
        ));
        for (index, label) in &path.ticks {
            log.say(format!(
                "  tick {label} at path coordinate {:.6}",
                path.distances[*index]
            ));
        }
        if let Some(destination) = options.bands_save {
            let mut text = String::new();
            text.push_str(
                "# k-path band structure (Eh). Columns: distance(bohr^-1) kx ky kz e1 e2 ...\n",
            );
            text.push_str(&format!("# fermi_level_Eh {}\n", bands.fermi_level));
            for (index, label) in &path.ticks {
                text.push_str(&format!("# tick {} {}\n", path.distances[*index], label));
            }
            for (point, energies) in structure.energies.iter().enumerate() {
                let k = path.kpoints_cartesian[point];
                text.push_str(&format!(
                    "{:.10} {:.10} {:.10} {:.10}",
                    path.distances[point], k[0], k[1], k[2]
                ));
                for energy in energies {
                    text.push_str(&format!(" {energy:.10}"));
                }
                text.push('\n');
            }
            save_table(destination, channel, &text)?;
            log.say(format!(
                "band structure written to {}",
                destination.display()
            ));
        }
        band_path = Some(BandPathData {
            spec: spec.to_string(),
            distances: path.distances.clone(),
            kpoints_cartesian: path.kpoints_cartesian.clone(),
            kpoints_fractional: path.kpoints_fractional.clone(),
            energies: structure.energies,
            ticks: path.ticks,
        });
    }

    let mut density_of_states = None;
    if options.dos {
        let weights: Vec<f64> = bands.kpoints.iter().map(|k| k.weight).collect();
        let broadening = options.dos_broadening_ev / HARTREE_TO_EV;
        let dos = crate::periodic::density_of_states(
            &bands.band_energies,
            &weights,
            channel.f_max(),
            bands.fermi_level,
            options.dos_points,
            broadening,
            10.0 * broadening,
        )?;
        log.say(format!(
            "dos: {} energy points, Gaussian sigma {} eV, states/Eh per \
             primitive cell — broadened from the {} SCF k points only, so a sigma below the \
             level spacing resolves the SAMPLED LEVELS, not the true band structure",
            dos.energies.len(),
            options.dos_broadening_ev,
            bands.kpoints.len()
        ));
        if let Some(destination) = options.dos_save {
            let mut text = String::new();
            text.push_str("# density of states. Columns: energy(Eh) dos(states/Eh/cell)\n");
            text.push_str(&format!("# fermi_level_Eh {}\n", bands.fermi_level));
            for (energy, value) in dos.energies.iter().zip(dos.values.iter()) {
                text.push_str(&format!("{energy:.10} {value:.10}\n"));
            }
            save_table(destination, channel, &text)?;
            log.say(format!(
                "density of states written to {}",
                destination.display()
            ));
        }
        density_of_states = Some(dos);
    }

    Ok(BandsDosReport {
        kpoint_grid: grid,
        fermi_level: bands.fermi_level,
        band_gap,
        signed_indirect_gap,
        band_character: edges.character,
        valence_band_index: edges.valence.map(|(_, n, _)| n),
        conduction_band_index: edges.conduction.map(|(_, n, _)| n),
        direct_band_gap,
        valence_band_maximum,
        conduction_band_minimum,
        kpoints_fractional: bands.kpoints.iter().map(|k| k.fractional).collect(),
        kpoint_weights: bands.kpoints.iter().map(|k| k.weight).collect(),
        scf_band_energies: bands.band_energies.clone(),
        band_path,
        dos: density_of_states,
        beta: None,
        messages: Vec::new(),
        warnings: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    /// The Python `bands` / `dos` entry points generate their state WITHOUT
    /// the geometry-derivative buffers (0.4.1): the report reads F(T), S(T)
    /// and the band energies only, and building the `3N`-matrix families
    /// took NaCl on a 4x4x4 grid past 9 GiB.
    ///
    /// The two states are the SAME functional but NOT bit-identical: building
    /// the buffers reorders setup arithmetic (the `materialize_families`
    /// path) at round-off, which moves the SCF's stopping iteration, so at
    /// the default tolerances the Fermi level differed by 4.9e-8 Eh (NaCl
    /// 2x2x2, measured; the first form of this gate asserted bit
    /// identity and failed). The gate is therefore agreement at TIGHT SCF
    /// tolerances, bounds registered before the run: SCF bands, Fermi level
    /// and the interpolated path within 1e-8 Eh, the DOS within 1e-6 of its
    /// maximum. The default-tolerance differences are printed beside them.
    #[test]
    fn the_bands_do_not_depend_on_the_derivative_buffers() {
        let calc =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let a = 5.64 * 1.889_726_124_625_770_2;
        let h = a / 2.0;
        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        let grid = [2, 2, 2];
        let supercell = crate::periodic::supercell(&primitive, grid).expect("supercell");
        let options = BandsDosOptions {
            band_path: Some("G:0.5,0,0.5:0.5,0.5,0.5:G"),
            points_per_segment: 8,
            bands_save: None,
            dos: true,
            dos_broadening_ev: 0.1,
            dos_points: 401,
            dos_save: None,
        };
        let run = |buffers: bool, tight: bool| {
            let mut scf = crate::integrals::GeneratedScfOptions::default();
            if tight {
                scf.scf.energy_tolerance = 1.0e-11;
                scf.scf.density_tolerance = 1.0e-9;
                scf.scf.residual_tolerance = 1.0e-9;
            }
            scf.kpoint_grid = Some(grid);
            scf.include_derivative_buffers = buffers;
            let state = calc.generate_scf_state(&supercell, scf).expect("SCF");
            let report = bands_and_dos(&state, &supercell, primitive.cell(), Some(grid), &options)
                .expect("report");
            let buffer_count = state
                .electronic_state
                .overlap_derivatives
                .as_ref()
                .map_or(0, Vec::len);
            (report, buffer_count)
        };
        let differences = |with: &BandsDosReport, without: &BandsDosReport| -> [f64; 4] {
            let worst = |a: &[Vec<f64>], b: &[Vec<f64>]| {
                a.iter()
                    .zip(b)
                    .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
                    .fold(0.0_f64, f64::max)
            };
            let path_with = &with.band_path.as_ref().expect("path").energies;
            let path_without = &without.band_path.as_ref().expect("path").energies;
            let dos_with = &with.dos.as_ref().expect("dos").values;
            let dos_without = &without.dos.as_ref().expect("dos").values;
            let dos_scale = dos_with.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let dos_worst = dos_with
                .iter()
                .zip(dos_without)
                .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()));
            [
                (with.fermi_level - without.fermi_level).abs(),
                worst(&with.scf_band_energies, &without.scf_band_energies),
                worst(path_with, path_without),
                dos_worst / dos_scale,
            ]
        };
        let (loose_with, with_count) = run(true, false);
        let (loose_without, without_count) = run(false, false);
        // Non-vacuity: the two runs really differ in what they built.
        assert_eq!(
            with_count,
            3 * supercell.len(),
            "the buffered run built no buffers"
        );
        assert_eq!(without_count, 0, "the unbuffered run still built buffers");
        let loose = differences(&loose_with, &loose_without);
        let (tight_with, _) = run(true, true);
        let (tight_without, _) = run(false, true);
        let tight = differences(&tight_with, &tight_without);
        let show = |values: [f64; 4]| {
            values
                .iter()
                .map(|v| format!("{v:.3e}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        eprintln!(
            "BANDS buffers NaCl 2x2x2: |dE_F|, |d SCF bands|, |d path|, |d DOS|/max = \
             default tolerances [{}]; tight [{}]",
            show(loose),
            show(tight)
        );
        assert!(tight[0] <= 1.0e-8, "Fermi level {:.3e}", tight[0]);
        assert!(tight[1] <= 1.0e-8, "SCF bands {:.3e}", tight[1]);
        assert!(tight[2] <= 1.0e-8, "interpolated path {:.3e}", tight[2]);
        assert!(tight[3] <= 1.0e-6, "DOS {:.3e}", tight[3]);
        // And the report is not trivially empty.
        let path = &tight_with.band_path.as_ref().expect("path").energies;
        assert!(path.len() > 10 && !path[0].is_empty());
        assert!(
            tight_with
                .dos
                .as_ref()
                .expect("dos")
                .values
                .iter()
                .any(|v| *v > 0.0)
        );
    }

    /// Gate (0.4.1): the minimum-image Fourier interpolation on NaCl with the
    /// 4x4x4 grid of docs/guide.md, the case the raw torus offsets broke
    /// (`S(k)` between grid points not positive definite, eig down to −0.99):
    /// - on the folding grid it IS the SCF: every grid point's interpolated
    ///   bands equal the SCF band energies (≤ 1e-9 Eh);
    /// - between grid points `F(k)` and `S(k)` are Hermitian (≤ 1e-12) and
    ///   `S(k)` is positive definite along the whole documented path (the
    ///   interpolation runs; its smallest eigenvalue is reported);
    /// - the raw-offset fold on the same path is NOT (non-vacuity: this gate
    ///   fails on 0.4.0).
    #[test]
    fn the_minimum_image_interpolation_is_the_scf_on_the_grid_and_positive_between() {
        let calc =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let a = 5.64 * 1.889_726_124_625_770_2;
        let h = a / 2.0;
        let primitive = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        let grid = [4, 4, 4];
        let supercell = crate::periodic::supercell(&primitive, grid).expect("supercell");
        let mut scf = crate::integrals::GeneratedScfOptions::default();
        scf.kpoint_grid = Some(grid);
        scf.include_derivative_buffers = false;
        let state = calc.generate_scf_state(&supercell, scf).expect("SCF");
        let bands = state.kpoint_bands.as_ref().expect("k-resolved bands");
        let (fock_blocks, overlap_blocks, translations) =
            crate::integrals::kpoint_realspace_blocks(&state, &supercell, grid).expect("blocks");
        let nao = fock_blocks[0].nrows();
        let ao_atoms: Vec<usize> = (0..nao)
            .map(|mu| state.shell_atoms[state.scc_potential.ao_shell[mu]])
            .collect();
        let home: Vec<[f64; 3]> = supercell.atoms()[..2]
            .iter()
            .map(|atom| atom.position)
            .collect();
        let images = crate::periodic::MinimumImageBlocks::new(
            &translations,
            supercell.cell().expect("cell").vectors(),
            &home,
        )
        .expect("images");

        // On the grid: the SCF's own bands.
        let on_grid = crate::periodic::KPath {
            kpoints_cartesian: bands.kpoints.iter().map(|k| k.cartesian).collect(),
            kpoints_fractional: bands.kpoints.iter().map(|k| k.fractional).collect(),
            distances: vec![0.0; bands.kpoints.len()],
            ticks: Vec::new(),
        };
        let grid_bands = crate::periodic::interpolate_bands_minimum_image(
            &fock_blocks,
            &overlap_blocks,
            &images,
            &ao_atoms,
            &on_grid,
            bands.fermi_level,
        )
        .expect("interpolation on the grid");
        let mut worst_grid = 0.0_f64;
        for (interpolated, scf_bands) in grid_bands.energies.iter().zip(&bands.band_energies) {
            for (x, y) in interpolated.iter().zip(scf_bands) {
                worst_grid = worst_grid.max((x - y).abs());
            }
        }

        // Between the grid points: the documented path.
        let path = crate::periodic::sample_k_path(
            primitive.cell().expect("cell"),
            &crate::periodic::parse_k_path("G:0.5,0,0.5:0.5,0.5,0.5:G").expect("path"),
            20,
        )
        .expect("path");
        let mut worst_hermitian = 0.0_f64;
        let mut smallest = f64::INFINITY;
        let mut raw_smallest = f64::INFINITY;
        for &k in &path.kpoints_cartesian {
            for blocks in [&fock_blocks, &overlap_blocks] {
                let m = images.bloch_matrix(blocks, &ao_atoms, k).expect("fold");
                for i in 0..nao {
                    for j in 0..nao {
                        let d = m[(i, j)] - m[(j, i)].conj();
                        worst_hermitian = worst_hermitian.max(d.re.abs().max(d.im.abs()));
                    }
                }
            }
            let lowest = |m: &faer::Mat<faer::c64>| -> f64 {
                let eigen = m.self_adjoint_eigen(faer::Side::Lower).expect("eigen");
                (0..nao)
                    .map(|i| eigen.S()[i].re)
                    .fold(f64::INFINITY, f64::min)
            };
            smallest = smallest.min(lowest(
                &images
                    .bloch_matrix(&overlap_blocks, &ao_atoms, k)
                    .expect("fold"),
            ));
            raw_smallest = raw_smallest.min(lowest(
                &crate::periodic::bloch_matrix(&overlap_blocks, &translations, k)
                    .expect("raw fold"),
            ));
        }
        let along = crate::periodic::interpolate_bands_minimum_image(
            &fock_blocks,
            &overlap_blocks,
            &images,
            &ao_atoms,
            &path,
            bands.fermi_level,
        );
        eprintln!(
            "BANDS NaCl 4x4x4: grid reproduction {worst_grid:.3e} Eh over {} k; path Hermiticity \
             {worst_hermitian:.3e}; smallest eig S(k) on the path {smallest:.3e} (raw torus \
             offsets: {raw_smallest:.3e}); interpolation ran: {}",
            bands.kpoints.len(),
            along.is_ok()
        );
        assert!(worst_grid <= 1.0e-9, "grid reproduction {worst_grid:.3e}");
        assert!(
            worst_hermitian <= 1.0e-12,
            "Hermiticity {worst_hermitian:.3e}"
        );
        assert!(
            smallest > 0.0,
            "S(k) not positive definite on the path: {smallest:.3e}"
        );
        along.expect("the interpolation along the documented path");
        assert!(
            raw_smallest < 0.0,
            "vacuous: the raw-offset fold is positive definite here ({raw_smallest:.3e})"
        );
    }
}
