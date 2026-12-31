// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `[experimental]` The SMD-style **CDS** (cavitation–dispersion–solvent
//! structure) term of CPCM-X: atomic surface tensions times the
//! solvent-accessible surface area.
//!
//! # Provenance — CPCM-X constants and separate numsa inputs
//!
//! The driver is `reference/cpcmx/src/cpcmx/smd.f90` (grimme-lab/CPCM-X
//! v1.1.0, LGPL-3.0-or-later) and the fitted tensions are
//! `reference/cpcmx/DB/{gtb,xtb}/smd_h2o`, of which the `xtb` file is
//! byte-identical to `internaldb.f90`'s `xtb_water_smd` (41 lines). As with the
//! COSMO-RS half: the `xtb` set is fitted to **GFN2-xTB**, and the `gtb` set to
//! a TURBOMOLE COSMO surface seeded by a P-gTB density — **neither to this
//! crate**. `load_param` (`initialize.f90:322`) knows the method `"xtb"` alone.
//! The refit route is [`crate::param_fit`]; see `docs/solvation.md`.
//!
//! **`smd.f90` is a driver, not the model.** The SMD arithmetic (`init_smd`,
//! `calc_surft`, `calc_cds`), the intrinsic Coulomb radii and the Minnesota
//! solvent descriptors live in **grimme-lab/numsa v0.2.0**, which CPCM-X
//! declares as a meson wrap. The tables ship as `smd_radii.tsv` and
//! `smd_descriptors.tsv`, and the arithmetic is `super::smd_complete`. This
//! module holds the parameter container, the water set and the report entry
//! points, all of which evaluate that one body.
//!
//! # The model
//!
//! ```text
//!   G_CDS   = Σ_k (σ_k + σ^[M]) A_k^SASA
//!   σ_H     = σ_Z + σ_HC Σ T(H,C) + σ_HO Σ T(H,O)
//!   σ_C     = σ_Z + σ_CC Σ T(C,C) + σ_CN [Σ T(C,N)]²
//!   σ_N     = σ_Z + σ_NC [Σ_C T(N,C) (Σ_k T(C,k))²]^1.3 + σ_NC3 Σ_C T₃(N,C)
//!   σ_O     = σ_Z + Σ_{Z' = C,N,O,P} σ_OZ' Σ T(O,Z')
//!   T(k,k') = exp[ Δr_{ZZ'} / (R_{kk'} − r_{ZZ'} − Δr_{ZZ'}) ]   R < r + Δr
//!           = 0                                                  otherwise
//! ```
//!
//! `σ^[M]`, the molecular surface tension, is identically zero for the water
//! sets shipped here (their parameter files carry no `#Solvent` block).
//!
//! `T` is the SMD cut-off ("COT") switching function: it reaches zero at
//! `R = r + Δr` together with every derivative, so `G_CDS` is `C^∞` in the
//! geometry wherever the SASA is. The shipped (O, P) entry has `Δr = 0`. Its
//! switch is the unit step of the reference: flat on both sides of 2.10 Å,
//! and refused by name only on the step itself.
//!
//! # Derivatives
//!
//! **Energy and analytic gradient.** One first-order Jet per atom runs through
//! the energy body itself, so the tension and the SASA legs are both present
//! and the force belongs to the energy by construction.

use std::collections::HashMap;

use crate::error::{GxtbError, Result};
use crate::jet::Jet;
use crate::solvation::cosmors::ParameterProvenance;
use crate::solvation::sigma_profile::BOHR_TO_ANGSTROM;
use crate::solvation::smd_complete::{SmdModel, atomic_energies};

/// The 10 elements the `#rzkk` / `#drzkk` matrices are indexed by.
///
/// Pinned by the values themselves, not assumed: the carbon row of `#rzkk`
/// reads `1.55 1.84 1.84 1.84 1.84 2.20 2.20 2.10 2.30 2.60`, which is the
/// published SMD `r_{C,Z'}` row against H, C, N, O, F, P, S, Cl, Br, I in that
/// order, and the oxygen row's `1.33 / 1.50 / 1.80 / 2.10` land on
/// O–C, O–N, O–O, O–P under the same order.
pub const PAIR_ELEMENTS: [&str; 10] = ["h", "c", "n", "o", "f", "p", "s", "cl", "br", "i"];

/// The fitted SMD/CDS parameters of one solvent class.
#[derive(Clone, Debug, Default)]
pub struct SmdParameters {
    /// Single-atom surface tensions `σ_Z`, cal/(mol·Å²), keyed by symbol.
    pub atomic: HashMap<String, f64>,
    /// Pair tensions `σ_{Z Z'}`, cal/(mol·Å²). ORDERED: the first key is the
    /// atom whose tension is modified, the second the neighbour.
    pub pair: HashMap<(String, String), f64>,
    /// Cut-off distances `r_{Z Z'}` (Å), same ordering.
    pub cutoff: HashMap<(String, String), f64>,
    /// Cut-off widths `Δr_{Z Z'}` (Å), same ordering.
    pub width: HashMap<(String, String), f64>,
    /// The `N(C)₃` tension, cal/(mol·Å²). Zero for the non-aqueous set.
    pub nc3: f64,
    /// `N(C)₃` cut-off distance (Å).
    pub nc3_cutoff: f64,
    /// `N(C)₃` cut-off width (Å).
    pub nc3_width: f64,
    /// Molecular surface tension `σ^[M]`, cal/(mol·Å²). Zero for the water
    /// sets, which carry no solvent-descriptor block.
    pub molecular: f64,
}

impl SmdParameters {
    /// Pair tensions whose cut-off WIDTH is zero or absent.
    ///
    /// `Δr = 0` turns the switching function into a unit step. The reference
    /// evaluates it as one inside `r_zz` and zero outside, and so does this
    /// crate. A pair on the step itself has no derivative and is refused. Both
    /// shipped water sets contain exactly one such pair: `(O, P)`, which
    /// carries `r_zz = 2.10` from the `#rzkk` matrix while the `#drzkk`
    /// matrix's O/P cell is `00.00`.
    #[must_use]
    pub fn discontinuous_pairs(&self) -> Vec<(String, String)> {
        let mut pairs: Vec<(String, String)> = self
            .pair
            .iter()
            .filter(|(key, tension)| {
                **tension != 0.0 && self.width.get(*key).copied().unwrap_or(0.0) <= 0.0
            })
            .map(|(key, _)| key.clone())
            .collect();
        pairs.sort();
        pairs
    }
}

impl SmdParameters {
    /// Load the water set of a provenance from
    /// `data/parameters/solvation/cosmors/smd_{provenance}_water.tsv`.
    pub fn load_water(
        directory: impl Into<crate::parameters::ParameterSource>,
        provenance: ParameterProvenance,
    ) -> Result<Self> {
        let asset = directory
            .into()
            .join(format!("smd_{}_water.tsv", provenance_tag(provenance)));
        let path = asset.path();
        let text = asset.read_text().map_err(|error| {
            GxtbError::InvalidInput(format!(
                "CPCM-X/SMD: cannot read '{}': {error}",
                path.display()
            ))
        })?;
        let mut parameters = Self::default();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim_end();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            let bad = |what: &str| {
                GxtbError::InvalidInput(format!(
                    "CPCM-X/SMD: '{}' line {}: {what}",
                    path.display(),
                    number + 1
                ))
            };
            let number_at = |index: usize| -> Result<f64> {
                fields
                    .get(index)
                    .and_then(|field| field.trim().parse::<f64>().ok())
                    .ok_or_else(|| bad("malformed numeric field"))
            };
            match fields[0] {
                "sigma_z" => {
                    parameters.atomic.insert(
                        fields
                            .get(1)
                            .ok_or_else(|| bad("missing element"))?
                            .to_string(),
                        number_at(2)?,
                    );
                }
                "sigma_zz" | "r_zz" | "dr_zz" => {
                    let key = (
                        fields
                            .get(1)
                            .ok_or_else(|| bad("missing element"))?
                            .to_string(),
                        fields
                            .get(2)
                            .ok_or_else(|| bad("missing element"))?
                            .to_string(),
                    );
                    let value = number_at(3)?;
                    match fields[0] {
                        "sigma_zz" => parameters.pair.insert(key, value),
                        "r_zz" => parameters.cutoff.insert(key, value),
                        _ => parameters.width.insert(key, value),
                    };
                }
                "sigma_nc3" => parameters.nc3 = number_at(1)?,
                "r_nc3" => parameters.nc3_cutoff = number_at(1)?,
                "dr_nc3" => parameters.nc3_width = number_at(1)?,
                "sigma_m" => parameters.molecular = number_at(1)?,
                other => return Err(bad(&format!("unknown record '{other}'"))),
            }
        }
        if parameters.atomic.is_empty() {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X/SMD: '{}' defines no atomic surface tensions",
                path.display()
            )));
        }
        Ok(parameters)
    }
}

fn provenance_tag(provenance: ParameterProvenance) -> &'static str {
    match provenance {
        ParameterProvenance::Gtb => "gtb",
        ParameterProvenance::Xtb => "xtb",
    }
}

/// The SMD cut-off ("COT") switching function and its derivative with respect
/// to the interatomic distance.
///
/// ```text
///   T(R) = exp[ Δr / (R − r − Δr) ]   for R < r + Δr,   0 otherwise
///   T'(R) = −T(R) · Δr / (R − r − Δr)²
/// ```
///
/// At `R → (r + Δr)⁻` the exponent goes to `−∞`, so `T` and every derivative go
/// to zero: the switch is `C^∞` at its own cut-off, which is why it can carry
/// an analytic gradient without an edge-margin rule.
#[must_use]
pub fn cutoff_switching(distance: f64, cutoff: f64, width: f64) -> (f64, f64) {
    let denominator = distance - cutoff - width;
    if denominator >= 0.0 {
        return (0.0, 0.0);
    }
    let value = (width / denominator).exp();
    let derivative = -value * width / (denominator * denominator);
    (value, derivative)
}

/// Symbol for an atomic number, lowercase, for the parameter tables.
pub(crate) fn symbol(atomic_number: u8) -> Option<&'static str> {
    crate::solvation::cosmors::ELEMENT_SYMBOLS
        .get(usize::from(atomic_number).wrapping_sub(1))
        .copied()
}

/// The CDS energy and its analytic gradient, given an explicit SMD radius
/// table.
///
/// * `atomic_numbers`, `positions_bohr` — the solute.
/// * `smd_radii_angstrom` — the SMD intrinsic Coulomb radii, per atom.
/// * `probe_radius_angstrom` — the SMD probe, in ÅNGSTRÖM. Note that CPCM-X's
///   own `config%probe = 0.4` (`reference/cpcmx/app/main.f90:607`) is in BOHR:
///   numsa's `new_surface_integrator` takes `rad` in bohr
///   (`reference/numsa/src/numsa/data.f90:146`, `surface.f90:121`) and CPCM-X
///   passes the 0.4 unconverted. To reproduce CPCM-X, pass
///   `smd_complete::SMD_PROBE_RADIUS_BOHR * BOHR_TO_ANGSTROM`, not `0.4`.
///
/// Returns `(energy in Hartree, gradient in Eh/bohr)`.
///
/// # Errors
///
/// Arrays of different lengths, an unavailable quadrature size, and an (O, P)
/// pair exactly on its zero-width switch.
pub fn cds_energy_with_radii(
    parameters: &SmdParameters,
    atomic_numbers: &[u8],
    positions_bohr: &[[f64; 3]],
    smd_radii_angstrom: &[f64],
    probe_radius_angstrom: f64,
    grid_size: usize,
) -> Result<(f64, Vec<[f64; 3]>)> {
    let radii = sasa_radii(
        atomic_numbers,
        positions_bohr,
        smd_radii_angstrom,
        probe_radius_angstrom,
    )?;
    energy_and_gradient(positions_bohr, |positions| {
        let atoms = atomic_energies(parameters, positions, atomic_numbers, &radii, grid_size)?;
        Ok(atoms
            .into_iter()
            .fold(Jet::constant(0.0), |sum, value| sum + value))
    })
}

/// Intrinsic radius plus probe, in bohr.
fn sasa_radii(
    atomic_numbers: &[u8],
    positions_bohr: &[[f64; 3]],
    smd_radii_angstrom: &[f64],
    probe_radius_angstrom: f64,
) -> Result<Vec<f64>> {
    let count = atomic_numbers.len();
    if positions_bohr.len() != count || smd_radii_angstrom.len() != count {
        return Err(GxtbError::InvalidInput(
            "CPCM-X/SMD: the atom arrays disagree in length".to_string(),
        ));
    }
    Ok(smd_radii_angstrom
        .iter()
        .map(|radius| (radius + probe_radius_angstrom) / BOHR_TO_ANGSTROM)
        .collect())
}

type FirstOrder = Jet<3, 1, 4>;

/// Value and gradient of an energy body, one seeded atom per evaluation.
fn energy_and_gradient(
    positions_bohr: &[[f64; 3]],
    energy: impl Fn(&[[FirstOrder; 3]]) -> Result<FirstOrder>,
) -> Result<(f64, Vec<[f64; 3]>)> {
    let mut seeded: Vec<[FirstOrder; 3]> = positions_bohr
        .iter()
        .map(|row| row.map(FirstOrder::constant))
        .collect();
    let mut value = 0.0;
    let mut gradient = Vec::with_capacity(positions_bohr.len());
    for (atom, row) in positions_bohr.iter().enumerate() {
        seeded[atom] = std::array::from_fn(|axis| FirstOrder::variable(row[axis], axis));
        let result = energy(&seeded)?;
        seeded[atom] = row.map(FirstOrder::constant);
        value = result.value();
        gradient.push(result.gradient());
    }
    Ok((value, gradient))
}

/// Per-atom CDS energies, for the additivity gate (Hartree).
///
/// `Σ_k` of this is exactly [`cds_energy_with_radii`]'s energy, which is the
/// identity the gate asserts: the CDS term is a sum over atoms and nothing
/// else.
pub fn cds_energy_by_atom(
    parameters: &SmdParameters,
    atomic_numbers: &[u8],
    positions_bohr: &[[f64; 3]],
    smd_radii_angstrom: &[f64],
    probe_radius_angstrom: f64,
    grid_size: usize,
) -> Result<Vec<f64>> {
    let radii = sasa_radii(
        atomic_numbers,
        positions_bohr,
        smd_radii_angstrom,
        probe_radius_angstrom,
    )?;
    atomic_energies::<f64>(parameters, positions_bohr, atomic_numbers, &radii, grid_size)
}

/// The CDS entry point of the report, for water and every solvent with
/// shipped Minnesota descriptors.
///
/// It evaluates the model that enters the CPCM-X total energy, including the
/// acidity increment of the oxygen radius.
///
/// # Errors
///
/// An unknown solvent, or a parameter directory without its SMD tables.
pub fn cds_energy(
    directory: impl Into<crate::parameters::ParameterSource>,
    provenance: ParameterProvenance,
    solvent: &str,
    atomic_numbers: &[u8],
    positions_bohr: &[[f64; 3]],
    probe_radius_angstrom: f64,
    grid_size: usize,
) -> Result<(f64, Vec<[f64; 3]>)> {
    let directory = directory.into();
    if positions_bohr.len() != atomic_numbers.len() {
        return Err(GxtbError::InvalidInput(
            "CPCM-X/SMD: the atom arrays disagree in length".to_string(),
        ));
    }
    let catalogue = crate::solvation::cosmors::SolventCatalogue::load(&directory)?;
    let (name, _, _) = catalogue.resolve(solvent)?;
    let model = SmdModel::load(directory, provenance, name)?;
    energy_and_gradient(positions_bohr, |positions| {
        model.energy_with_probe(
            positions,
            atomic_numbers,
            probe_radius_angstrom / BOHR_TO_ANGSTROM,
            grid_size,
        )
    })
}

/// Read the SMD intrinsic Coulomb radii.
pub(crate) fn load_smd_radii(directory: impl Into<crate::parameters::ParameterSource>, atomic_numbers: &[u8]) -> Result<Vec<f64>> {
    let asset = directory.into().join("smd_radii.tsv");
    let path = asset.path();
    let Ok(text) = asset.read_text() else {
        return Err(GxtbError::InvalidInput(format!(
            "CPCM-X/SMD: cannot read the intrinsic Coulomb radii '{}' (one 'symbol<TAB>radius/A' \
             per line, numsa's `get_vdw_rad_smd`; the $coord_rad column of the .cosmo files is \
             the COSMO radius set and is not the same table)",
            path.display()
        )));
    };
    let mut table: HashMap<String, f64> = HashMap::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let (Some(name), Some(value)) = (fields.next(), fields.next()) else {
            return Err(GxtbError::InvalidInput(format!(
                "CPCM-X/SMD: '{}' line {}: expected 'symbol radius'",
                path.display(),
                number + 1
            )));
        };
        let radius: f64 = value.parse().map_err(|_| {
            GxtbError::InvalidInput(format!(
                "CPCM-X/SMD: '{}' line {}: '{value}' is not a number",
                path.display(),
                number + 1
            ))
        })?;
        table.insert(name.to_ascii_lowercase(), radius);
    }
    atomic_numbers
        .iter()
        .map(|&z| {
            let name = symbol(z).ok_or_else(|| {
                GxtbError::InvalidInput(format!("CPCM-X/SMD: no element symbol for Z = {z}"))
            })?;
            table.get(name).copied().ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "CPCM-X/SMD: '{}' has no radius for '{name}'",
                    path.display()
                ))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvation::smd_complete::surface_tension;
    use std::path::PathBuf;

    fn directory() -> PathBuf {
        PathBuf::from("data/parameters/solvation/cosmors")
    }

    fn water_parameters() -> SmdParameters {
        SmdParameters::load_water(directory(), ParameterProvenance::Gtb).unwrap()
    }

    /// Both shipped water sets load, and they are DIFFERENT numbers — a gate
    /// against shipping one file twice, which would make the provenance
    /// statement incorrect.
    #[test]
    fn both_shipped_smd_sets_load_and_differ() {
        let gtb = SmdParameters::load_water(directory(), ParameterProvenance::Gtb).unwrap();
        let xtb = SmdParameters::load_water(directory(), ParameterProvenance::Xtb).unwrap();
        assert!(!gtb.atomic.is_empty() && !xtb.atomic.is_empty());
        let gtb_h = gtb.atomic["h"];
        let xtb_h = xtb.atomic["h"];
        assert!(
            (gtb_h - xtb_h).abs() > 1.0,
            "sigma_H: gtb {gtb_h} vs xtb {xtb_h}"
        );
    }

    /// Every pair tension has a matching cut-off DISTANCE — the transcription
    /// check that a `#Zkk` entry never rides on a missing `#rzkk` row.
    #[test]
    fn every_pair_tension_has_a_cutoff() {
        for provenance in [ParameterProvenance::Gtb, ParameterProvenance::Xtb] {
            let parameters = SmdParameters::load_water(directory(), provenance).unwrap();
            for key in parameters.pair.keys() {
                assert!(
                    parameters.cutoff.contains_key(key),
                    "{:?}: no r_zz for {key:?}",
                    provenance
                );
            }
        }
    }

    /// The shipped water sets carry exactly one pair tension with a ZERO
    /// cut-off width, `(O, P)` — a step function in disguise. Pinned as a
    /// known data defect, so that a future parameter update that adds another
    /// one is visible instead of silently producing a discontinuous energy.
    #[test]
    fn the_only_zero_width_pair_tension_is_oxygen_phosphorus() {
        for provenance in [ParameterProvenance::Gtb, ParameterProvenance::Xtb] {
            let parameters = SmdParameters::load_water(directory(), provenance).unwrap();
            assert_eq!(
                parameters.discontinuous_pairs(),
                vec![("o".to_string(), "p".to_string())],
                "{provenance:?}"
            );
        }
    }

    /// Inside its zero-width switch the (O, P) tension is the constant of the
    /// reference, `exp(0) = 1`, and outside it is absent. The step itself is
    /// refused, because no derivative exists there.
    #[test]
    fn the_zero_width_pair_is_a_flat_step_with_a_refused_edge() {
        let parameters = water_parameters();
        let tension = |angstrom: f64| {
            surface_tension::<f64>(
                &parameters,
                &[[0.0; 3], [angstrom / BOHR_TO_ANGSTROM, 0.0, 0.0]],
                &[8, 15],
                0,
            )
        };
        let atomic = parameters.atomic["o"];
        let pair = parameters.pair[&("o".to_string(), "p".to_string())];
        assert!(pair != 0.0);
        for inside in [1.48, 1.62, 2.09] {
            assert_eq!(tension(inside).unwrap(), atomic + pair);
        }
        assert_eq!(tension(2.11).unwrap(), atomic);
        let message = tension(2.10).unwrap_err().to_string();
        assert!(message.contains("zero-width"), "{message}");
    }

    /// The tensions equal an independent transcription of numsa's
    /// `calc_surft` (`src/smd/sigma.f90`), evaluated outside this crate on the
    /// same shipped tables. The fixture exercises every branch: the squared
    /// C–N coordination, the 1.3 power, `N(C)₃`, O–P and an element without
    /// pair terms.
    #[test]
    fn the_tensions_reproduce_the_reference_formulas() {
        let numbers = [6, 7, 6, 15, 8, 8, 1, 1, 1, 1, 1, 16, 6];
        let angstrom: [[f64; 3]; 13] = [
            [0.25, 0.05, 0.0],
            [1.42, 0.12, -0.05],
            [2.05, 1.38, 0.2],
            [-0.8, -1.45, 0.55],
            [-0.3, -2.0, 1.85],
            [-2.3, -1.2, 0.6],
            [-0.4, 0.85, 0.55],
            [-0.25, 0.2, -1.04],
            [1.95, -0.65, -0.5],
            [1.7, 1.8, 1.15],
            [3.12, 1.25, 0.25],
            [1.65, 2.6, -1.1],
            [-3.0, -0.1, 0.1],
        ];
        let positions = angstrom.map(|row| row.map(|value| value / BOHR_TO_ANGSTROM));
        let references = [
            ("water", [
                -44.329211250000,
                -215.194045036508,
                -44.329211250000,
                0.000000000000,
                -38.469643100000,
                -37.840916896999,
                -21.306665630313,
                -21.223243046520,
                -56.308696432519,
                -20.088589096554,
                -19.821787181729,
                -18.136994340000,
                -44.329211250000,
            ]),
            ("acetonitrile", [
                -18.281510926664,
                -3.854850639333,
                -15.846395741415,
                -41.922069380906,
                23.107265708710,
                20.884077933986,
                -12.829352798237,
                -12.845181447861,
                -7.540997675068,
                -13.056535508260,
                -13.105184692841,
                -21.309371773976,
                -6.225953076644,
            ]),
        ];
        for (solvent, expected) in references {
            let model =
                SmdModel::load(directory(), ParameterProvenance::Xtb, solvent).unwrap();
            for (atom, reference) in expected.into_iter().enumerate() {
                let value =
                    surface_tension::<f64>(&model.parameters, &positions, &numbers, atom).unwrap();
                assert!(
                    (value - reference).abs() <= 1.0e-9,
                    "{solvent} atom {atom}: {value} against {reference}"
                );
            }
        }
    }

    fn methanol() -> (Vec<u8>, Vec<[f64; 3]>, Vec<f64>) {
        // Å → bohr. A fixture with C, O and H so the pair tensions fire.
        let angstrom: Vec<[f64; 3]> = vec![
            [0.000, 0.000, 0.000],
            [1.430, 0.000, 0.000],
            [-0.380, 1.030, 0.000],
            [-0.380, -0.510, 0.890],
            [-0.380, -0.510, -0.890],
            [1.760, 0.890, 0.000],
        ];
        let positions = angstrom
            .iter()
            .map(|row| {
                [
                    row[0] / BOHR_TO_ANGSTROM,
                    row[1] / BOHR_TO_ANGSTROM,
                    row[2] / BOHR_TO_ANGSTROM,
                ]
            })
            .collect();
        // Placeholder radii for the IDENTITY gates only: the identities
        // (additivity, gradient consistency) hold for any radius set, so this
        // fixture never needs the real SMD table and does not stand for it.
        let radii = vec![1.85, 1.52, 1.20, 1.20, 1.20, 1.20];
        (vec![6, 8, 1, 1, 1, 1], positions, radii)
    }

    /// HARD gate: the CDS energy is EXACTLY additive over atoms.
    #[test]
    fn the_cds_energy_is_exactly_additive_over_atoms() {
        let parameters = water_parameters();
        let (numbers, positions, radii) = methanol();
        let (total, _) =
            cds_energy_with_radii(&parameters, &numbers, &positions, &radii, 0.4, 110).unwrap();
        let per_atom =
            cds_energy_by_atom(&parameters, &numbers, &positions, &radii, 0.4, 110).unwrap();
        let sum: f64 = per_atom.iter().sum();
        let error = (sum - total).abs() / total.abs().max(1.0e-30);
        assert!(error <= 1.0e-14, "CDS additivity: {error:e}");
        assert!(
            total.abs() > 1.0e-6,
            "the CDS fixture is vacuous: {total:e}"
        );
        assert_eq!(per_atom.len(), numbers.len());
    }

    /// HARD gate: the analytic CDS gradient matches a Richardson-arbitrated
    /// central difference of the CDS energy. Both legs (`dσ/dR` and the SASA
    /// derivative) are in the analytic side, so this also catches a dropped
    /// term — which is the failure the brief for this work named explicitly.
    #[test]
    fn the_cds_gradient_matches_a_central_difference() {
        let parameters = water_parameters();
        let (numbers, positions, radii) = methanol();
        let (_, analytic) =
            cds_energy_with_radii(&parameters, &numbers, &positions, &radii, 0.4, 302).unwrap();
        let energy = |geometry: &[[f64; 3]]| {
            cds_energy_with_radii(&parameters, &numbers, geometry, &radii, 0.4, 302)
                .unwrap()
                .0
        };
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for atom in 0..numbers.len() {
            for axis in 0..3 {
                let mut differences = [0.0f64; 2];
                for (index, step) in [2.0e-3f64, 1.0e-3].iter().enumerate() {
                    let mut plus = positions.clone();
                    let mut minus = positions.clone();
                    plus[atom][axis] += step;
                    minus[atom][axis] -= step;
                    differences[index] = (energy(&plus) - energy(&minus)) / (2.0 * step);
                }
                // Richardson: the O(h²) error cancels in (4 f(h/2) − f(h))/3.
                let reference = (4.0 * differences[1] - differences[0]) / 3.0;
                worst = worst.max((analytic[atom][axis] - reference).abs());
                scale = scale.max(reference.abs());
            }
        }
        assert!(scale > 1.0e-8, "the gradient fixture is vacuous: {scale:e}");
        assert!(
            worst <= 1.0e-8,
            "CDS gradient vs Richardson central difference: {worst:e} Eh/bohr (scale {scale:e})"
        );
    }

    /// The pair-tension leg of the gradient is NON-VACUOUS: switching the pair
    /// tensions off changes the gradient. Without this the gradient gate could
    /// pass on the SASA leg alone.
    #[test]
    fn the_pair_tension_leg_moves_the_gradient() {
        let parameters = water_parameters();
        let mut without = parameters.clone();
        without.pair.clear();
        let (numbers, positions, radii) = methanol();
        let (_, with) =
            cds_energy_with_radii(&parameters, &numbers, &positions, &radii, 0.4, 110).unwrap();
        let (_, bare) =
            cds_energy_with_radii(&without, &numbers, &positions, &radii, 0.4, 110).unwrap();
        let difference = with
            .iter()
            .zip(bare.iter())
            .map(|(a, b)| {
                (0..3)
                    .map(|axis| (a[axis] - b[axis]).abs())
                    .fold(0.0f64, f64::max)
            })
            .fold(0.0f64, f64::max);
        assert!(
            difference > 1.0e-7,
            "the pair tensions do not reach the gradient: {difference:e}"
        );
    }

    /// A directory without the radius table is an input error that names the
    /// missing file.
    #[test]
    fn a_missing_radius_table_is_named() {
        let message = load_smd_radii(std::env::temp_dir().join("no-smd-tables"), &[8])
            .unwrap_err()
            .to_string();
        assert!(message.contains("smd_radii.tsv"), "{message}");
    }

    /// The entry point serves non-aqueous solvents, nitrogen and phosphates,
    /// agrees with the energy body of the full model, and its gradient is the
    /// derivative of its energy.
    #[test]
    fn the_entry_point_covers_every_solvent_class() {
        // Methyl phosphoramidate-like fragment with C, N, O, P and H.
        let numbers = [15u8, 8, 8, 7, 6, 1, 1, 1, 1, 1];
        let angstrom = [
            [0.00, 0.05, 0.02],
            [1.43, 0.35, -0.18],
            [-0.75, 1.27, 0.61],
            [-0.55, -1.32, 0.95],
            [-1.92, -1.75, 0.71],
            [-0.41, -0.42, -1.31],
            [-0.02, -2.03, 1.37],
            [-2.61, -0.98, 1.02],
            [-2.07, -1.96, -0.35],
            [-2.11, -2.64, 1.31],
        ];
        let positions: Vec<[f64; 3]> = angstrom
            .iter()
            .map(|row| row.map(|value| value / BOHR_TO_ANGSTROM))
            .collect();
        let probe = crate::solvation::smd_complete::SMD_PROBE_RADIUS_BOHR * BOHR_TO_ANGSTROM;
        for solvent in ["h2o", "acetonitrile", "DMSO"] {
            let evaluate = |geometry: &[[f64; 3]]| {
                cds_energy(
                    directory(),
                    ParameterProvenance::Gtb,
                    solvent,
                    &numbers,
                    geometry,
                    probe,
                    110,
                )
                .unwrap()
            };
            let (energy, gradient) = evaluate(&positions);
            let name = if solvent == "h2o" { "water" } else { solvent };
            let model = SmdModel::load(directory(), ParameterProvenance::Gtb, name).unwrap();
            let full = model.energy::<f64>(&positions, &numbers, 110).unwrap();
            assert!((energy - full).abs() <= 1.0e-15, "{solvent}: {energy} {full}");
            for (atom, axis) in [(0, 0), (3, 1), (4, 2), (7, 0)] {
                let difference = |step: f64| {
                    let mut geometry = positions.clone();
                    geometry[atom][axis] += step;
                    let plus = evaluate(&geometry).0;
                    geometry[atom][axis] -= 2.0 * step;
                    (plus - evaluate(&geometry).0) / (2.0 * step)
                };
                let reference = (4.0 * difference(5.0e-4) - difference(1.0e-3)) / 3.0;
                let error = (gradient[atom][axis] - reference).abs();
                assert!(error <= 2.0e-9, "{solvent} {atom} {axis}: {error:e}");
            }
        }
    }
}
