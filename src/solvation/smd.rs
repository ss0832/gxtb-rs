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
//! **`smd.f90` is a driver, not the model.** The actual SMD arithmetic
//! (`init_smd`, `calc_surft`, `calc_cds`) and three of its inputs live in
//! **grimme-lab/numsa v0.2.0**, which `reference/cpcmx` declares as a meson
//! wrap (`subprojects/numsa.wrap`) and does **not** vendor. The three inputs
//! that require that separate source, rather than the CPCM-X checkout alone, are:
//!
//! 1. `get_vdw_rad_smd` — the SMD intrinsic Coulomb radii. The `.cosmo` files'
//!    `$coord_rad` column is the COSMO radius set (`get_vdw_rad_cosmo`), a
//!    different table, so it cannot stand in.
//! 2. The Minnesota solvent descriptors `n, α, β, γ, φ², ψ²`, which the
//!    non-water parameter file (`smd_ot`) multiplies through its `#Zk2`,
//!    `#Zk3`, `#Zkk2`, `#Zkk3` and `#Solvent` blocks. `data.f90` carries only
//!    `density`, `AtomicMass`, `solvent_name` and `minnesota_eps`.
//! 3. The functional form of the `N(C)₃` term, whose three numbers
//!    (`#NC3`) are in the file but whose contraction is in numsa.
//!
//! The current distribution includes the numsa radius and descriptor tables.
//! [`cds_energy`] loads the supplied radius table, while
//! [`cds_energy_with_radii`] accepts it as an explicit argument. The complete
//! non-aqueous path is implemented in `super::smd_complete`. Missing required
//! data still produces a typed error. The 0.4.10 source review records the
//! comparison against the supplied numsa and CPCM-X archives.
//!
//! # The model
//!
//! ```text
//!   G_CDS   = Σ_k σ_k A_k^SASA  +  σ^[M] Σ_k A_k^SASA
//!   σ_k     = σ_{Z_k} + Σ_{k'≠k} σ_{Z_k Z_{k'}} T(k, k')
//!   T(k,k') = exp[ Δr_{ZZ'} / (R_{kk'} − r_{ZZ'} − Δr_{ZZ'}) ]   R < r + Δr
//!           = 0                                                  otherwise
//! ```
//!
//! `σ^[M]`, the molecular surface tension, is identically zero for the water
//! sets shipped here (their parameter files carry no `#Solvent` block).
//!
//! `T` is the SMD cut-off ("COT") switching function: it reaches zero at
//! `R = r + Δr` together with every derivative, so `G_CDS` is `C^∞` in the
//! geometry wherever the SASA is.
//!
//! # Derivatives
//!
//! **Energy and analytic gradient.** The SASA derivative is this crate's
//! existing `solvation::sasa` one (already gated against finite differences by
//! the ALPB suite), and `dT/dR` is elementary; both legs are present, so the
//! force is consistent with the energy. Nothing is silently dropped.

use std::collections::HashMap;

use crate::error::{GxtbError, Result};
use crate::solvation::cosmors::{HARTREE_TO_KCAL, ParameterProvenance};
use crate::solvation::sigma_profile::BOHR_TO_ANGSTROM;

/// cal/mol → kcal/mol (`reference/cpcmx/src/cpcmx/smd.f90:109`, the `/1000`).
const CAL_TO_KCAL: f64 = 1.0e-3;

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
    /// `Δr = 0` turns the switching function into a step — a discontinuous
    /// energy whose derivative is a delta — so such a pair cannot be evaluated
    /// and [`cds_energy_with_radii`] refuses it by name when it actually
    /// occurs. Both shipped water sets contain exactly one: `(O, P)`, which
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

/// One atom's SMD surface tension and its derivative with respect to every
/// atom's position (cal/(mol·Å²) and cal/(mol·Å³)).
struct AtomicTension {
    value: f64,
    /// `∂σ_k/∂R_j`, indexed by `j`.
    gradient: Vec<[f64; 3]>,
}

/// `σ_k = σ_{Z_k} + Σ_{k'≠k} σ_{Z_k Z_{k'}} T(R_{kk'})`, with its geometry
/// derivative (`reference/cpcmx/src/cpcmx/smd.f90:106` calls numsa's
/// `calc_surft` for this; the form is the published SMD one and the tables that
/// feed it are transcribed).
fn atomic_tensions(
    parameters: &SmdParameters,
    atomic_numbers: &[u8],
    positions_angstrom: &[[f64; 3]],
) -> Result<Vec<AtomicTension>> {
    let count = atomic_numbers.len();
    let symbols: Vec<&str> = atomic_numbers
        .iter()
        .map(|&z| {
            symbol(z).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "CPCM-X/SMD: no element symbol for Z = {z}; the shipped tension tables \
                     cover H..Rn"
                ))
            })
        })
        .collect::<Result<_>>()?;
    let mut tensions = Vec::with_capacity(count);
    for atom in 0..count {
        let mut value = parameters.atomic.get(symbols[atom]).copied().unwrap_or(0.0);
        let mut gradient = vec![[0.0f64; 3]; count];
        for other in 0..count {
            if other == atom {
                continue;
            }
            let key = (symbols[atom].to_string(), symbols[other].to_string());
            let Some(&tension) = parameters.pair.get(&key) else {
                continue;
            };
            let Some(&cutoff) = parameters.cutoff.get(&key) else {
                return Err(GxtbError::InvalidInput(format!(
                    "CPCM-X/SMD: sigma_zz[{}][{}] has no matching r_zz entry",
                    key.0, key.1
                )));
            };
            // Delta_r = 0 is not a narrow switch, it is a STEP: T(R) = 1 below
            // the cut-off and 0 above it, with a delta-function derivative. The
            // shipped water sets contain exactly one such entry -- sigma_zz
            // (O, P) carries r_zz = 2.10 while the #drzkk matrix's O/P cell is
            // 00.00 -- and running it would give a discontinuous energy under a
            // smooth-looking gradient, which is the "silently dropped term"
            // failure. Refused by name instead. See `discontinuous_pairs`.
            let width = parameters.width.get(&key).copied().unwrap_or(0.0);
            if width <= 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "CPCM-X/SMD: the pair tension sigma_zz[{}][{}] = {tension} has a cut-off \
                     WIDTH of {width} in the shipped parameter file, which makes its switching \
                     function a step (discontinuous energy, delta-function gradient). This is a \
                     defect in the transcribed data, not in the model; the term is refused \
                     rather than evaluated. Remove the sigma_zz entry or supply a positive \
                     dr_zz to proceed.",
                    key.0, key.1
                )));
            }
            let delta = [
                positions_angstrom[atom][0] - positions_angstrom[other][0],
                positions_angstrom[atom][1] - positions_angstrom[other][1],
                positions_angstrom[atom][2] - positions_angstrom[other][2],
            ];
            let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            let (switch, derivative) = cutoff_switching(distance, cutoff, width);
            value += tension * switch;
            if derivative != 0.0 && distance > 0.0 {
                for axis in 0..3 {
                    let component = tension * derivative * delta[axis] / distance;
                    gradient[atom][axis] += component;
                    gradient[other][axis] -= component;
                }
            }
        }
        tensions.push(AtomicTension { value, gradient });
    }
    Ok(tensions)
}

/// The CDS energy and its analytic gradient, given an explicit SMD radius
/// table.
///
/// * `atomic_numbers`, `positions_bohr` — the solute.
/// * `smd_radii_angstrom` — the SMD intrinsic Coulomb radii, per atom. This is
///   the input `reference/cpcmx` does not contain (see the module docs); it is
///   an argument rather than a shipped table so that nothing here is a
///   remembered number.
/// * `probe_radius_angstrom` — the SMD probe, in ÅNGSTRÖM. Note that CPCM-X's
///   own `config%probe = 0.4` (`reference/cpcmx/app/main.f90:607`) is in BOHR:
///   numsa's `new_surface_integrator` takes `rad` in bohr
///   (`reference/numsa/src/numsa/data.f90:146`, `surface.f90:121`) and CPCM-X
///   passes the 0.4 unconverted. To reproduce CPCM-X, pass
///   `smd_complete::SMD_PROBE_RADIUS_BOHR * BOHR_TO_ANGSTROM`, not `0.4`.
///
/// Returns `(energy in Hartree, gradient in Eh/bohr)`.
///
/// # Refusals
///
/// The `N(C)₃` leg is a typed deferral whenever it could contribute (a
/// nitrogen present AND a non-zero `σ_{N,C₃}`), because its contraction lives
/// in numsa. Silently dropping it would make the energy wrong by a term the
/// parameter file plainly carries.
pub fn cds_energy_with_radii(
    parameters: &SmdParameters,
    atomic_numbers: &[u8],
    positions_bohr: &[[f64; 3]],
    smd_radii_angstrom: &[f64],
    probe_radius_angstrom: f64,
    grid_size: usize,
) -> Result<(f64, Vec<[f64; 3]>)> {
    let count = atomic_numbers.len();
    if positions_bohr.len() != count || smd_radii_angstrom.len() != count {
        return Err(GxtbError::InvalidInput(
            "CPCM-X/SMD: the atom arrays disagree in length".to_string(),
        ));
    }
    if parameters.nc3 != 0.0 && atomic_numbers.contains(&7) {
        return Err(GxtbError::NotImplemented {
            feature: "the SMD N(C)3 surface-tension term (its three constants are transcribed \
                      from reference/cpcmx/DB/*/smd_h2o, but its contraction lives in \
                      grimme-lab/numsa, which reference/cpcmx does not vendor)"
                .to_string(),
            stage: "the CPCM-X restoration term (design §11b (vi))".to_string(),
        });
    }

    let positions_angstrom: Vec<[f64; 3]> = positions_bohr
        .iter()
        .map(|position| {
            [
                position[0] * BOHR_TO_ANGSTROM,
                position[1] * BOHR_TO_ANGSTROM,
                position[2] * BOHR_TO_ANGSTROM,
            ]
        })
        .collect();
    let tensions = atomic_tensions(parameters, atomic_numbers, &positions_angstrom)?;

    // This crate's SASA: `area` is A/4π in bohr², `darea[i][j] = ∂(A_i/4π)/∂R_j`.
    let sasa_radii_bohr: Vec<f64> = smd_radii_angstrom
        .iter()
        .map(|radius| (radius + probe_radius_angstrom) / BOHR_TO_ANGSTROM)
        .collect();
    let areas = crate::solvation::sasa::surface_areas(positions_bohr, &sasa_radii_bohr, grid_size)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "CPCM-X/SMD: no Lebedev grid of {grid_size} points; available sizes are {:?}",
                crate::solvation::lebedev::AVAILABLE_GRID_SIZES
            ))
        })?;
    let bohr2_to_angstrom2 = BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
    let scale = 4.0 * std::f64::consts::PI * bohr2_to_angstrom2;
    let area_angstrom2: Vec<f64> = areas.area.iter().map(|value| value * scale).collect();

    // E = Σ_k (σ_k + σ^[M]) A_k, in cal/mol.
    let mut energy_cal = 0.0f64;
    for atom in 0..count {
        energy_cal += (tensions[atom].value + parameters.molecular) * area_angstrom2[atom];
    }

    // dE/dR_j = Σ_k [ (∂σ_k/∂R_j) A_k + (σ_k + σ^[M]) ∂A_k/∂R_j ], in
    // cal/(mol·Å). Both legs are present: dropping either would make the force
    // inconsistent with the energy.
    let mut gradient_cal_per_angstrom = vec![[0.0f64; 3]; count];
    for atom in 0..count {
        let tension = tensions[atom].value + parameters.molecular;
        areas.add_area_gradient(atom, tension * scale / BOHR_TO_ANGSTROM, &mut gradient_cal_per_angstrom);
        for other in 0..count {
            for axis in 0..3 {
                gradient_cal_per_angstrom[other][axis] += tensions[atom].gradient[other][axis] * area_angstrom2[atom];
            }
        }
    }

    let to_hartree = CAL_TO_KCAL / HARTREE_TO_KCAL;
    let energy = energy_cal * to_hartree;
    let gradient = gradient_cal_per_angstrom
        .iter()
        .map(|row| {
            [
                row[0] * to_hartree * BOHR_TO_ANGSTROM,
                row[1] * to_hartree * BOHR_TO_ANGSTROM,
                row[2] * to_hartree * BOHR_TO_ANGSTROM,
            ]
        })
        .collect();
    Ok((energy, gradient))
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
    let positions_angstrom: Vec<[f64; 3]> = positions_bohr
        .iter()
        .map(|position| {
            [
                position[0] * BOHR_TO_ANGSTROM,
                position[1] * BOHR_TO_ANGSTROM,
                position[2] * BOHR_TO_ANGSTROM,
            ]
        })
        .collect();
    let tensions = atomic_tensions(parameters, atomic_numbers, &positions_angstrom)?;
    let sasa_radii_bohr: Vec<f64> = smd_radii_angstrom
        .iter()
        .map(|radius| (radius + probe_radius_angstrom) / BOHR_TO_ANGSTROM)
        .collect();
    let areas = crate::solvation::sasa::surface_areas(positions_bohr, &sasa_radii_bohr, grid_size)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!("CPCM-X/SMD: no Lebedev grid of {grid_size} points"))
        })?;
    let scale = 4.0 * std::f64::consts::PI * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
    let to_hartree = CAL_TO_KCAL / HARTREE_TO_KCAL;
    Ok((0..atomic_numbers.len())
        .map(|atom| {
            (tensions[atom].value + parameters.molecular) * areas.area[atom] * scale * to_hartree
        })
        .collect())
}

/// The production CDS entry point.
///
/// Refuses unless an `smd_radii.tsv` is present in the CPCM-X data directory,
/// because the SMD intrinsic Coulomb radii cannot be transcribed from
/// `reference/cpcmx` — see the module docs. The refusal names the file and its
/// source so it is actionable rather than a dead end.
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
    if !solvent.eq_ignore_ascii_case("water") && !solvent.eq_ignore_ascii_case("h2o") {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the SMD CDS term for '{solvent}' (the non-aqueous parameter file multiplies \
                 its #Zk2/#Zk3/#Zkk2/#Zkk3/#Solvent blocks by the Minnesota solvent \
                 descriptors n, alpha, beta, gamma, phi^2, psi^2, which live in \
                 grimme-lab/numsa and are not in reference/cpcmx)"
            ),
            stage: "the CPCM-X restoration term (design §11b (vi))".to_string(),
        });
    }
    let radii = load_smd_radii(&directory, atomic_numbers)?;
    let parameters = SmdParameters::load_water(directory, provenance)?;
    cds_energy_with_radii(
        &parameters,
        atomic_numbers,
        positions_bohr,
        &radii,
        probe_radius_angstrom,
        grid_size,
    )
}

/// Read the SMD intrinsic Coulomb radii, if the user supplied them.
pub(crate) fn load_smd_radii(directory: impl Into<crate::parameters::ParameterSource>, atomic_numbers: &[u8]) -> Result<Vec<f64>> {
    let asset = directory.into().join("smd_radii.tsv");
    let path = asset.path();
    let Ok(text) = asset.read_text() else {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the SMD CDS term's intrinsic Coulomb radii (supply them as '{}', one \
                 'symbol<TAB>radius/A' per line; they are grimme-lab/numsa's \
                 `get_vdw_rad_smd`, which reference/cpcmx declares as a meson wrap and does \
                 not vendor -- the .cosmo files' $coord_rad column is the COSMO radius set \
                 and is NOT the same table)",
                path.display()
            ),
            stage: "the CPCM-X restoration term (design §11b (vi))".to_string(),
        });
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
    use std::path::PathBuf;

    fn directory() -> PathBuf {
        PathBuf::from("data/parameters/solvation/cosmors")
    }

    fn water_parameters() -> SmdParameters {
        SmdParameters::load_water(directory(), ParameterProvenance::Gtb).unwrap()
    }

    /// Both shipped water sets load, and they are DIFFERENT numbers — a gate
    /// against shipping one file twice, which would make the provenance
    /// statement a lie.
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

    /// And such a pair is REFUSED when it actually occurs, rather than
    /// evaluated as a step with a zero gradient.
    #[test]
    fn a_zero_width_pair_tension_is_refused_when_it_occurs() {
        let parameters = water_parameters();
        let outcome = cds_energy_with_radii(
            &parameters,
            &[8, 15],
            &[[0.0; 3], [3.0, 0.0, 0.0]],
            &[1.52, 2.12],
            0.4,
            110,
        );
        match outcome {
            Err(GxtbError::InvalidInput(message)) => {
                assert!(message.contains("WIDTH"), "{message}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// The COT switch is exactly zero at and beyond its cut-off, and it is
    /// continuous there — the property that lets the gradient be analytic
    /// without an edge-margin rule.
    #[test]
    fn the_cutoff_switch_closes_smoothly() {
        let (cutoff, width) = (1.84, 0.30);
        let (value, derivative) = cutoff_switching(cutoff + width, cutoff, width);
        assert!(value == 0.0 && derivative == 0.0);
        let (just_inside, slope) = cutoff_switching(cutoff + width - 1.0e-6, cutoff, width);
        assert!(
            (0.0..1.0e-100).contains(&just_inside),
            "T just inside the cut-off is {just_inside:e}"
        );
        assert!(slope <= 0.0, "T must decrease towards the cut-off");
        // And it is non-vacuous well inside.
        let (inside, _) = cutoff_switching(1.1, cutoff, width);
        assert!(inside > 1.0e-2, "T(1.1 Å) = {inside:e}");
    }

    /// The switch's derivative matches a central difference — the one place in
    /// this module where a closed form could be mistyped.
    #[test]
    fn the_cutoff_derivative_matches_a_central_difference() {
        let (cutoff, width) = (1.55, 0.30);
        let step = 1.0e-6;
        for distance in [1.0, 1.3, 1.6, 1.8] {
            let (_, analytic) = cutoff_switching(distance, cutoff, width);
            let plus = cutoff_switching(distance + step, cutoff, width).0;
            let minus = cutoff_switching(distance - step, cutoff, width).0;
            let numeric = (plus - minus) / (2.0 * step);
            let error = (analytic - numeric).abs() / analytic.abs().max(1.0e-12);
            assert!(error <= 1.0e-6, "d = {distance}: {error:e}");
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
        // fixture never needs the real SMD table and never pretends to be it.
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

    /// The production entry point refuses rather than inventing radii, and the
    /// refusal names the file it wants.
    ///
    /// The shipped directory carries `smd_radii.tsv` so the
    /// refusal is exercised on a copy of the water parameter file in a
    /// directory WITHOUT the table.
    #[test]
    fn the_production_entry_point_refuses_without_the_radius_table() {
        let scratch =
            std::env::temp_dir().join(format!("gxtb-smd-no-radii-{}", std::process::id()));
        std::fs::create_dir_all(&scratch).expect("scratch directory");
        for name in ["smd_gtb_water.tsv", "smd_xtb_water.tsv"] {
            let source = directory().join(name);
            if source.exists() {
                std::fs::copy(&source, scratch.join(name)).expect("copy the water set");
            }
        }
        let outcome = cds_energy(
            &scratch,
            ParameterProvenance::Gtb,
            "water",
            &[8, 1, 1],
            &[[0.0; 3], [1.8, 0.0, 0.0], [-0.4, 1.7, 0.0]],
            0.4,
            110,
        );
        let _ = std::fs::remove_dir_all(&scratch);
        match outcome {
            Err(GxtbError::NotImplemented { feature, stage }) => {
                assert!(feature.contains("smd_radii.tsv"), "{feature}");
                assert!(stage.contains("the CPCM-X restoration term"), "{stage}");
            }
            other => panic!("expected a typed deferral, got {other:?}"),
        }
    }

    /// A non-aqueous solvent is refused by name, with the missing descriptors
    /// spelled out.
    #[test]
    fn a_non_aqueous_solvent_is_refused_by_name() {
        let outcome = cds_energy(
            directory(),
            ParameterProvenance::Gtb,
            "benzene",
            &[8, 1, 1],
            &[[0.0; 3], [1.8, 0.0, 0.0], [-0.4, 1.7, 0.0]],
            0.4,
            110,
        );
        match outcome {
            Err(GxtbError::NotImplemented { feature, .. }) => {
                assert!(feature.contains("descriptors"), "{feature}");
            }
            other => panic!("expected a typed deferral, got {other:?}"),
        }
    }

    /// The `N(C)₃` leg is refused rather than dropped when it could
    /// contribute — a nitrogen plus a non-zero `σ_{N,C₃}`.
    #[test]
    fn the_nc3_leg_is_refused_rather_than_dropped() {
        let parameters = water_parameters();
        assert!(parameters.nc3 != 0.0, "the water set has no N(C)3 tension");
        let outcome = cds_energy_with_radii(
            &parameters,
            &[7, 1, 1, 1],
            &[
                [0.0; 3],
                [1.9, 0.0, 0.0],
                [-0.6, 1.8, 0.0],
                [-0.6, -0.9, 1.6],
            ],
            &[1.89, 1.2, 1.2, 1.2],
            0.4,
            110,
        );
        assert!(matches!(outcome, Err(GxtbError::NotImplemented { .. })));
    }
}
