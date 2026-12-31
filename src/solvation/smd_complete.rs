// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `[experimental]` The complete SMD/CDS surface-tension model of numsa
//! v0.2.0 on the crate's smooth SASA, for every solvent CPCM-X ships
//! descriptors for.
//!
//! # Provenance — transferred, not fitted
//!
//! Source: grimme-lab/numsa `3145b756c05883cec9698142b436c057546e2ac7`,
//! `src/smd/{init,sigma}.f90` (LGPL-3.0-or-later), which CPCM-X declares as a
//! meson wrap and drives from `reference/cpcmx/src/cpcmx/smd.f90`. The tables
//! under `data/parameters/solvation/cosmors/` were written by
//! `tools/import_numsa_smd.py` without touching any number:
//!
//! * `smd_descriptors.tsv` — the Minnesota solvent descriptors
//!   `n, α, β, γ, φ², ψ²` from the `init_smd_ot` calls of `init.f90`;
//! * `smd_radii.tsv` — `vdw_rad_smd` from numsa `data.f90` (Ångström);
//! * `smd_{gtb,xtb}_other.dat` — verbatim parameter sections from CPCM-X
//!   `DB/{gtb,xtb}/smd_ot`, with local provenance comments added,
//!   the non-aqueous surface tensions of the two shipped parameter sets.
//!
//! Water keeps its own path ([`SmdParameters::load_water`]). **None of these
//! constants was fitted to g-xTB**; `gtb` is CPCM-X's TURBOMOLE-COSMO fit on
//! a P-gTB density, `xtb` its GFN2-xTB fit. `docs/development.md` §5 records
//! the transfer.
//!
//! # Conventions copied from the reference DRIVER, stated because two of them
//! look like unit slips and are not
//!
//! `reference/cpcmx/src/cpcmx/smd.f90:95-104`:
//!
//! ```text
//!   rad = get_vdw_rad_smd(symbols)                      ! bohr (aatoau * table)
//!   if (param%alpha .lt. 0.43) then
//!      where (to_number(symbols) == 8) rad = rad + 1.8*(0.43-param%alpha)
//!   end if
//!   call new_surface_integrator(sasa, species, rad, probe, grid_size(8))
//! ```
//!
//! * the α-dependent oxygen increment `1.8·(0.43 − α)` is added to a radius
//!   that is already in BOHR — the SMD paper writes it in Ångström, the
//!   reference does not convert, and this crate follows the reference;
//! * the probe `probe = 0.4` (`app/main.f90:607`) is documented in `smd.f90:49`
//!   as "Probe radius for surface area integration in Bohr" and added to the
//!   bohr radii unconverted — [`SMD_PROBE_RADIUS_BOHR`];
//! * the SASA grid is numsa's `grid_size(8)`, 110 points, independent of the
//!   cavity grid ([`crate::solvation::cpcmx::SMD_LEBEDEV_GRID`]).
//!
//! The switching function is numsa's `exp(Δr/(r − R − Δr))` for `r < R + Δr`
//! and zero beyond — `C^∞` including at the cut-off — and the nitrogen term
//! carries numsa's `[Σ_C T(N,C)(Σ_k T(C,k))²]^{1.3}` and the `N(C)₃` leg.

use std::collections::HashMap;

use super::cosmors::{HARTREE_TO_KCAL, ParameterProvenance};
use super::sigma_profile::BOHR_TO_ANGSTROM;
use super::smd::SmdParameters;
use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};

/// The SMD probe radius CPCM-X adds to the intrinsic Coulomb radii — in BOHR,
/// as the reference driver passes it (see the module documentation).
pub(crate) const SMD_PROBE_RADIUS_BOHR: f64 = 0.4;

/// The threshold below which the oxygen radius grows with the solvent's
/// hydrogen-bond acidity (`smd.f90:99`).
const OXYGEN_ACIDITY_THRESHOLD: f64 = 0.43;

/// The slope of that growth, applied in bohr as the reference does.
const OXYGEN_RADIUS_SLOPE: f64 = 1.8;

/// Distance (Å) from a zero-width switch inside which no tension is returned.
const STEP_EDGE_MARGIN: f64 = 1.0e-9;

/// The SMD surface tensions of one solvent, resolved through the descriptors.
#[derive(Clone, Debug)]
pub(crate) struct SmdModel {
    pub(super) parameters: SmdParameters,
    /// The solvent's hydrogen-bond acidity `α`, kept for the oxygen radius.
    alpha: f64,
    directory: crate::parameters::ParameterSource,
}

fn invalid(message: impl Into<String>) -> GxtbError {
    GxtbError::InvalidInput(format!("CPCM-X/SMD: {}", message.into()))
}

impl SmdModel {
    /// Load the tensions of `solvent`: the water set as shipped, or the
    /// non-aqueous set contracted with the solvent's six descriptors.
    pub(crate) fn load(
        directory: impl Into<crate::parameters::ParameterSource>,
        provenance: ParameterProvenance,
        solvent: &str,
    ) -> Result<Self> {
        let source = directory.into();
        let directory = &source;
        if solvent == "water" {
            return Ok(Self {
                parameters: SmdParameters::load_water(directory, provenance)?,
                alpha: 0.82,
                directory: directory.into(),
            });
        }
        let text = directory.join("smd_descriptors.tsv").read_text()?;
        let fields = text
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| line.split_whitespace().collect::<Vec<_>>())
            .find(|fields| fields.first() == Some(&solvent))
            .ok_or_else(|| invalid(format!("no solvent descriptors for {solvent}")))?;
        let values: Vec<f64> = fields[1..]
            .iter()
            .map(|field| field.parse().map_err(|_| invalid("invalid descriptor")))
            .collect::<Result<_>>()?;
        if values.len() != 6 || values.iter().any(|value| !value.is_finite()) {
            return Err(invalid("expected six finite solvent descriptors"));
        }

        let raw =
            directory.join(format!("smd_{}_other.dat", provenance.tag())).read_text()?;
        let mut sections: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        let mut section = String::new();
        for line in raw.lines().map(str::trim).filter(|line| !line.is_empty()) {
            if line.starts_with('#') {
                section = line.to_string();
            } else {
                sections.entry(section.clone()).or_default().push(
                    line.split_whitespace()
                        .map(str::to_ascii_lowercase)
                        .collect(),
                );
            }
        }
        let mut parameters = SmdParameters::default();
        let number = |field: &str| {
            field
                .parse::<f64>()
                .map_err(|_| invalid(format!("invalid parameter {field}")))
        };
        // `σ_k = Σ_i zk_i·d_i` over the descriptor columns `n, α, β`
        // (`init.f90:644-646`): blocks `#Zk`, `#Zk2`, `#Zk3` and the matching
        // pair-tension matrices.
        for (index, suffix) in ["", "2", "3"].iter().enumerate() {
            let rows = sections
                .get(&format!("#Zk{suffix}"))
                .ok_or_else(|| invalid("missing atomic tension block"))?;
            for row in rows {
                if row.len() != 2 {
                    return Err(invalid("malformed atomic tension"));
                }
                *parameters.atomic.entry(row[0].clone()).or_default() +=
                    number(&row[1])? * values[index];
            }
            let rows = sections
                .get(&format!("#Zkk{suffix} Matrix"))
                .ok_or_else(|| invalid("missing pair tension block"))?;
            for row in rows {
                if row.len() != rows.len() + 1 {
                    return Err(invalid("malformed pair tension matrix"));
                }
                for (column, other) in rows.iter().enumerate() {
                    *parameters
                        .pair
                        .entry((row[0].clone(), other[0].clone()))
                        .or_default() += number(&row[column + 1])? * values[index];
                }
            }
        }
        for (key, target) in [
            ("#rzkk Matrix", &mut parameters.cutoff),
            ("#drzkk Matrix", &mut parameters.width),
        ] {
            let rows = sections
                .get(key)
                .ok_or_else(|| invalid("missing cutoff matrix"))?;
            for row in rows {
                if row.len() != rows.len() + 1 {
                    return Err(invalid("malformed cutoff matrix"));
                }
                for (column, other) in rows.iter().enumerate() {
                    target.insert(
                        (row[0].clone(), other[0].clone()),
                        number(&row[column + 1])?,
                    );
                }
            }
        }
        let nc = sections
            .get("#NC3")
            .ok_or_else(|| invalid("missing NC3 block"))?;
        if nc.len() != 3 || nc.iter().any(|row| row.len() != 1) {
            return Err(invalid("malformed NC3 block"));
        }
        parameters.nc3 = number(&nc[0][0])?;
        parameters.nc3_cutoff = number(&nc[1][0])?;
        parameters.nc3_width = number(&nc[2][0])?;
        // `σ^[M] = sm_γ·γ + sm_φ²·φ² + sm_ψ²·ψ² + sm_β²·β²` (`init.f90`, the
        // `#Solvent` block in the order the file lists it).
        let molecular = sections
            .get("#Solvent")
            .ok_or_else(|| invalid("missing molecular tension block"))?;
        if molecular.len() != 4 || molecular.iter().any(|row| row.len() != 1) {
            return Err(invalid("malformed molecular tension block"));
        }
        parameters.molecular = number(&molecular[0][0])? * values[3]
            + number(&molecular[1][0])? * values[4].powi(2)
            + number(&molecular[2][0])? * values[5].powi(2)
            + number(&molecular[3][0])? * values[2].powi(2);
        Ok(Self {
            parameters,
            alpha: values[1],
            directory: directory.into(),
        })
    }

    /// `G_CDS` (Eh) — atomic and molecular surface tensions times the smooth
    /// SASA, generic over the scalar so the same body serves the energy and
    /// every geometry derivative.
    pub(crate) fn energy<T: Scalar>(
        &self,
        positions: &[[T; 3]],
        numbers: &[u8],
        grid: usize,
    ) -> Result<T>
    where
        f64: LhsOps<T>,
    {
        self.energy_with_probe(positions, numbers, SMD_PROBE_RADIUS_BOHR, grid)
    }

    /// [`Self::energy`] with an explicit probe radius (bohr).
    pub(super) fn energy_with_probe<T: Scalar>(
        &self,
        positions: &[[T; 3]],
        numbers: &[u8],
        probe_bohr: f64,
        grid: usize,
    ) -> Result<T>
    where
        f64: LhsOps<T>,
    {
        let radii = self.radii_with_probe(numbers, probe_bohr)?;
        let atoms = atomic_energies(&self.parameters, positions, numbers, &radii, grid)?;
        Ok(atoms
            .into_iter()
            .fold(T::from_f64(0.0), |sum, value| sum + value))
    }

    /// The SASA radii in bohr: the intrinsic Coulomb radius, the oxygen
    /// acidity increment and the probe, all in the reference's units.
    fn radii(&self, numbers: &[u8]) -> Result<Vec<f64>> {
        self.radii_with_probe(numbers, SMD_PROBE_RADIUS_BOHR)
    }

    fn radii_with_probe(&self, numbers: &[u8], probe_bohr: f64) -> Result<Vec<f64>> {
        let mut radii = super::smd::load_smd_radii(&self.directory, numbers)?;
        for (radius, &z) in radii.iter_mut().zip(numbers) {
            *radius /= BOHR_TO_ANGSTROM;
            if z == 8 && self.alpha < OXYGEN_ACIDITY_THRESHOLD {
                *radius += OXYGEN_RADIUS_SLOPE * (OXYGEN_ACIDITY_THRESHOLD - self.alpha);
            }
            *radius += probe_bohr;
        }
        Ok(radii)
    }

    /// The cubic SASA switch is differentiable once at either shell edge.
    /// Reject an exposed quadrature point on such an edge before forming a
    /// high-order nuclear tensor, which requires a regular local energy.
    pub(super) fn require_regular_nuclear_geometry(
        &self,
        positions: &[[f64; 3]],
        numbers: &[u8],
    ) -> Result<()> {
        use super::sasa::SHELL_WIDTH;
        let radii = self.radii(numbers)?;
        let (points, _) = super::lebedev::lebedev_grid(super::cpcmx::SMD_LEBEDEV_GRID)
            .ok_or_else(|| invalid("unsupported SASA grid"))?;
        for (owner, center) in positions.iter().enumerate() {
            for (point, direction) in points.iter().enumerate() {
                let probe: [f64; 3] =
                    std::array::from_fn(|axis| center[axis] + radii[owner] * direction[axis]);
                let mut edge = None;
                let mut buried = false;
                for (other, neighbor) in positions.iter().enumerate() {
                    if other == owner {
                        continue;
                    }
                    let distance_sq: f64 = probe.iter().zip(neighbor)
                        .map(|(a, b)| (a - b).powi(2)).sum();
                    let inner_sq = (radii[other] - SHELL_WIDTH).powi(2);
                    let outer_sq = (radii[other] + SHELL_WIDTH).powi(2);
                    let rounding = 32.0 * f64::EPSILON * outer_sq.max(distance_sq).max(1.0);
                    if distance_sq < inner_sq - rounding {
                        buried = true;
                        break;
                    }
                    if (distance_sq - inner_sq).abs() <= rounding
                        || (distance_sq - outer_sq).abs() <= rounding
                    {
                        edge = Some(other);
                    }
                }
                if let Some(neighbor) = edge && !buried {
                    return Err(invalid(format!(
                        "nuclear force constants are undefined at the SMD surface switching edge (atom {}, point {}, neighbor {}); the area switch has discontinuous second derivatives",
                        owner + 1, point + 1, neighbor + 1,
                    )));
                }
            }
        }
        Ok(())
    }
}

/// The atomic CDS energies `(σ_k + σ^[M]) A_k` (Eh) for explicit parameters
/// and SASA radii (bohr, probe included). Their sum is `G_CDS`.
pub(super) fn atomic_energies<T: Scalar>(
    parameters: &SmdParameters,
    positions: &[[T; 3]],
    numbers: &[u8],
    radii_bohr: &[f64],
    grid: usize,
) -> Result<Vec<T>>
where
    f64: LhsOps<T>,
{
    let area = super::sasa::surface_areas_value(positions, radii_bohr, grid)
        .ok_or_else(|| {
            invalid(format!(
                "no Lebedev grid of {grid} points; available sizes are {:?}",
                super::lebedev::AVAILABLE_GRID_SIZES
            ))
        })?;
    (0..numbers.len())
        .map(|atom| {
            let tension = surface_tension(parameters, positions, numbers, atom)?;
            Ok((tension + parameters.molecular) * area[atom] * area_energy_scale())
        })
        .collect()
}

/// numsa's `calc_surft` for one atom: `σ_k` in cal/(mol Å²), without the
/// molecular tension `σ^[M]`.
///
/// The element dispatch, the squared nitrogen coordination of carbon, the
/// `[Σ_C T(N,C) (Σ_k T(C,k))²]^1.3` term and the `N(C)₃` term are the ones of
/// `src/smd/sigma.f90`. Pairs that it does not visit carry no tension even
/// when a table holds a value for them.
pub(super) fn surface_tension<T: Scalar>(
    parameters: &SmdParameters,
    positions: &[[T; 3]],
    numbers: &[u8],
    i: usize,
) -> Result<T>
where
    f64: LhsOps<T>,
{
    let mut tension = T::from_f64(
        parameters
            .atomic
            .get(symbol(numbers[i]))
            .copied()
            .unwrap_or(0.0),
    );
    // `Σ_{j≠i, Z_j = z} T(i, j)` with the (a, b) pair cut-off.
    let sum = |z: u8, a: u8, b: u8| -> Result<T> {
        let mut value = T::from_f64(0.0);
        for j in 0..numbers.len() {
            if j != i && numbers[j] == z {
                value += pair_switch(parameters, positions, i, j, a, b)?;
            }
        }
        Ok(value)
    };
    let pair = |a: u8, b: u8| pair_tension(parameters, a, b);
    match numbers[i] {
        1 => {
            tension += sum(6, 1, 6)? * pair(1, 6) + sum(8, 1, 8)? * pair(1, 8);
        }
        6 => {
            let nitrogen = sum(7, 6, 7)?;
            tension += sum(6, 6, 6)? * pair(6, 6) + nitrogen * nitrogen * pair(6, 7);
        }
        7 => {
            let mut carbon = T::from_f64(0.0);
            let mut nc3 = T::from_f64(0.0);
            for j in 0..numbers.len() {
                if numbers[j] == 6 {
                    let mut neighbours = T::from_f64(0.0);
                    for k in 0..numbers.len() {
                        if k != i && k != j {
                            neighbours +=
                                pair_switch(parameters, positions, j, k, 6, numbers[k])?;
                        }
                    }
                    carbon += pair_switch(parameters, positions, i, j, 6, 6)?
                        * neighbours
                        * neighbours;
                    nc3 += switching(
                        distance(positions, i, j),
                        parameters.nc3_cutoff,
                        parameters.nc3_width,
                    )?;
                }
            }
            // `carbon^1.3` through `exp(1.3 ln)`; at exactly zero every
            // switch vanishes locally and the term (and its derivative,
            // the exponent being > 1) is zero, so the branch is a
            // value guard rather than a kink.
            if carbon.value() > 0.0 {
                tension += (carbon.ln() * 1.3).exp() * pair(7, 6);
            }
            tension += nc3 * parameters.nc3;
        }
        8 => {
            for z in [6, 7, 8, 15] {
                if pair(8, z) != 0.0 {
                    tension += sum(z, 8, z)? * pair(8, z);
                }
            }
        }
        _ => {}
    }
    Ok(tension)
}

fn pair_tension(parameters: &SmdParameters, a: u8, b: u8) -> f64 {
    parameters
        .pair
        .get(&(symbol(a).into(), symbol(b).into()))
        .copied()
        .unwrap_or(0.0)
}

fn pair_switch<T: Scalar>(
    parameters: &SmdParameters,
    x: &[[T; 3]],
    i: usize,
    j: usize,
    a: u8,
    b: u8,
) -> Result<T>
where
    f64: LhsOps<T>,
{
    let key = (symbol(a).into(), symbol(b).into());
    switching(
        distance(x, i, j),
        parameters.cutoff.get(&key).copied().unwrap_or(0.0),
        parameters.width.get(&key).copied().unwrap_or(0.0),
    )
}

/// Lowercase element symbol for the parameter tables; an element outside the
/// table gets a symbol no table row matches, so it carries no tension.
fn symbol(z: u8) -> &'static str {
    super::smd::symbol(z).unwrap_or("?")
}

/// `A/4π` in bohr² (what the SASA returns) times a tension in cal/(mol Å²)
/// into Hartree.
fn area_energy_scale() -> f64 {
    4.0 * std::f64::consts::PI * BOHR_TO_ANGSTROM.powi(2) * 1e-3 / HARTREE_TO_KCAL
}

/// Interatomic distance in Ångström (the cut-offs are tabulated in Å).
fn distance<T: Scalar>(x: &[[T; 3]], i: usize, j: usize) -> T
where
    f64: LhsOps<T>,
{
    let d = std::array::from_fn::<_, 3, _>(|axis| x[i][axis] - x[j][axis]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * BOHR_TO_ANGSTROM
}

/// numsa's switching function `exp(Δr/(r − R − Δr))` for `r < R + Δr`, zero
/// beyond.
///
/// CPCM-X ships `Δr = 0` for the (O, P) pair with `R = 2.10 Å`. The function
/// is then the unit step `exp(0) = 1` inside `R`, which is what the reference
/// evaluates for every P–O bond, and it is flat on either side. Only the jump
/// itself has no derivative, so a pair on the edge is refused by name.
fn switching<T: Scalar>(r: T, cutoff: f64, width: f64) -> Result<T>
where
    f64: LhsOps<T>,
{
    let end = cutoff_end(cutoff, width);
    if width <= 0.0 && on_step(r.value(), end) {
        return Err(invalid(format!(
            "an atom pair sits on the zero-width SMD switch at {end} Å, where the surface \
             tension jumps and has no derivative"
        )));
    }
    if r.value() >= end {
        return Ok(T::from_f64(0.0));
    }
    if width <= 0.0 {
        return Ok(T::from_f64(1.0));
    }
    Ok((T::from_f64(width) / (r - end)).exp())
}

/// Whether a distance lies on the jump of a zero-width switch.
fn on_step(distance: f64, end: f64) -> bool {
    end > 0.0 && (distance - end).abs() <= STEP_EDGE_MARGIN
}

fn cutoff_end(cutoff: f64, width: f64) -> f64 {
    cutoff + width
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvation::cosmors::data_directory;
    use crate::solvation::cpcmx::SMD_LEBEDEV_GRID;

    #[test]
    fn non_aqueous_models_load_the_shipped_nc3_block() {
        let directory = data_directory("data/parameters");
        for provenance in [ParameterProvenance::Gtb, ParameterProvenance::Xtb] {
            let model = SmdModel::load(&directory, provenance, "benzene")
                .unwrap_or_else(|error| panic!("benzene SMD set {provenance:?}: {error}"));
            // Literal #NC3 entries in both shipped smd_{gtb,xtb}_other.dat files.
            // The nonzero cutoff and width distinguish a parsed block from defaults.
            assert_eq!(
                (
                    model.parameters.nc3,
                    model.parameters.nc3_cutoff,
                    model.parameters.nc3_width,
                ),
                (0.0, 1.225, 0.065),
                "NC3 parameters for {provenance:?} must match the shipped table"
            );
        }
    }

    /// Water at its experimental geometry, in bohr.
    fn water() -> (Vec<u8>, Vec<[f64; 3]>) {
        let angstrom = [
            [0.000_000, 0.000_000, 0.117_300],
            [0.000_000, 0.757_200, -0.469_100],
            [0.000_000, -0.757_200, -0.469_100],
        ];
        let bohr = angstrom
            .iter()
            .map(|row| row.map(|value| value / BOHR_TO_ANGSTROM))
            .collect();
        (vec![8, 1, 1], bohr)
    }

    /// The switch closes smoothly at its own cut-off.
    #[test]
    fn the_cutoff_switch_closes_smoothly() {
        use crate::jet::Jet;
        type J = Jet<1, 1, 2>;
        let (cutoff, width) = (1.84, 0.30);
        let at = |r: f64| switching(J::variable(r, 0), cutoff, width).unwrap();
        let end = at(cutoff + width);
        assert!(end.value() == 0.0 && end.gradient() == [0.0]);
        let edge = at(cutoff + width - 1.0e-6);
        assert!((0.0..1.0e-100).contains(&edge.value()));
        assert!(edge.gradient()[0] <= 0.0);
        assert!(at(1.1).value() > 1.0e-2);
        // The Jet carries the closed value and slope on both sides of the end.
        for step in 0..60 {
            let r = 0.8 + 0.025 * f64::from(step);
            let (value, slope) = super::super::smd::cutoff_switching(r, cutoff, width);
            assert!((at(r).value() - value).abs() <= 1.0e-15);
            assert!((at(r).gradient()[0] - slope).abs() <= 1.0e-14 * slope.abs().max(1.0));
        }
    }

    /// Water through the report entry point and through the full model.
    #[test]
    fn the_report_entry_point_reproduces_the_full_model() {
        let directory = data_directory("data/parameters");
        let (numbers, positions) = water();
        let model = SmdModel::load(&directory, ParameterProvenance::Gtb, "water").unwrap();
        let full = model
            .energy::<f64>(&positions, &numbers, SMD_LEBEDEV_GRID)
            .unwrap();
        let radii = super::super::smd::load_smd_radii(&directory, &numbers).unwrap();
        let (report, _) = super::super::smd::cds_energy_with_radii(
            &model.parameters,
            &numbers,
            &positions,
            &radii,
            SMD_PROBE_RADIUS_BOHR * BOHR_TO_ANGSTROM,
            SMD_LEBEDEV_GRID,
        )
        .unwrap();
        assert!(report.abs() > 1.0e-6);
        assert!((full - report).abs() <= 1.0e-12 * report.abs());
    }
}
