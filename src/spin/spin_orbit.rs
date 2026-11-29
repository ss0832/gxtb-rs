// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! SPIN–ORBIT COUPLING: the operator, and `ζ` as a REQUIRED INPUT
//! (the angular spin-orbit operator).
//!
//! # The split, and why it is where it is
//!
//! `H_SO = Σ_A Σ_l ζ_{A,l} L⃗_{A,l}·S⃗` has two halves with completely different
//! standing:
//!
//! * the ANGULAR half is fixed algebra. It is built and gated in
//!   [`super::angular`] WITHOUT any `ζ` — Landé eigenvalues and degeneracies,
//!   the level-spacing ratios, `[L⃗·S⃗, J²] = [L⃗·S⃗, J_z] = 0`, the `su(2)`
//!   algebra, and the rotation-generator gate that ties `L⃗` to this crate's
//!   own real-harmonic convention against the production overlap integrals;
//! * the RADIAL constant `ζ_{A,l}` is a NUMBER, and g-xTB does not carry one.
//!   The 153 parameter keys in `data/parameters` contain no spin–orbit
//!   constant, and `magnetic::periodic` records the same fact from the other
//!   side (the crystal block is real, no spin–orbit coupling).
//!
//! **There is no default `ζ` here and there will not be one.** A table this
//! project cannot derive and will not recite is supplied BY THE CALLER, with
//! the caller's own provenance string, and that string travels with the values
//! and is printed on every surface that reports a number derived from them.
//! That is the same obligation the transplanted CPCM-X constants carry.
//!
//! # The one model that IS offered, and only on request
//!
//! [`ZetaModel::UnscreenedHydrogenic`] computes `ζ_{nl} = α² Z⁴/[2n³l(l+½)(l+1)]`
//! from the bare nuclear charge. It has to be asked for by name, and it prints
//! its own statement that the MAGNITUDES ARE BADLY TOO LARGE — no screening at
//! all — and that only the ordering between elements is meaningful. Chosen
//! deliberately it is a defensible scaffold for a symmetry study; supplied
//! silently it would be a wrong number with a good story.
//!
//! # A model that was tried and REJECTED, with the measurement
//!
//! The obvious derivable alternative — screened hydrogenic with `Z_eff` from
//! Slater's rules — was implemented, gated, and **measured to fail**:
//!
//! ```text
//!   F  (Z = 9)  valence p:  zeta = 22.073 meV
//!   Cl (Z = 17) valence p:  zeta = 12.385 meV     <-- DECREASING
//! ```
//!
//! where the real trend rises steeply down a group. The reason is physical and
//! is worth stating so nobody rediscovers it: **Slater's `Z_eff` is a
//! VALENCE-region screening, while `ζ ∝ ⟨1/r³⟩` is dominated by the CORE
//! region.** `Z_eff` therefore grows slowly (5.20, 6.10, 7.60 for F, Cl, Br)
//! while `n³` grows fast (8, 27, 64), and the ratio flattens and then falls.
//! That is exactly why published effective-charge SOC parameters are a
//! SEPARATELY FITTED table and not a screening rule.
//!
//! The Slater route is kept in [`super::slater`] as a REJECTED model, reachable
//! only through [`super::slater::rejected_slater_zeta`], and
//! `tests/spin_orbit_angular.rs` carries a falsifier that FAILS if anyone
//! reintroduces it as a default.

use std::collections::BTreeMap;

use crate::error::{GxtbError, Result};

/// Where a `ζ` table came from. Travels with the values and is PRINTED.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZetaSource {
    /// Supplied by the caller, carrying the caller's own provenance.
    Supplied {
        /// The caller's statement of source, method and basis. Printed
        /// verbatim on every surface that reports an SOC-derived number.
        provenance: String,
    },
    /// The unscreened hydrogenic model, selected deliberately by name.
    UnscreenedHydrogenic,
}

impl ZetaSource {
    /// The provenance line this source must have printed beside every number.
    #[must_use]
    pub fn provenance(&self) -> String {
        match self {
            Self::Supplied { provenance } => format!(
                "zeta SUPPLIED BY THE CALLER (g-xTB carries no spin-orbit parameter, and this \
                 project does not fabricate one). Caller's provenance: {provenance}"
            ),
            Self::UnscreenedHydrogenic => {
                "zeta from the UNSCREENED HYDROGENIC model, selected by name: \
                 zeta_{nl} = alpha^2 Z^4 / [2 n^3 l(l+1/2)(l+1)] with the BARE nuclear charge \
                 and NO screening, n taken from the element's period"
                    .to_string()
            }
        }
    }

    /// The limitation that must be printed in the same breath as the numbers.
    #[must_use]
    pub fn limitation(&self) -> String {
        match self {
            Self::Supplied { .. } => {
                "ACCURACY: these values are the caller's, not g-xTB's. g-xTB was not \
                 parameterized with a spin-orbit term, and its minimal VALENCE basis carries \
                 no core density where this operator is largest, so a table fitted for a \
                 different Hamiltonian and basis will not transfer exactly. Splittings \
                 computed from it are the supplied table's, not the method's"
                    .to_string()
            }
            Self::UnscreenedHydrogenic => {
                "ACCURACY: the MAGNITUDES ARE BADLY TOO LARGE. This model applies no screening \
                 at all, so zeta scales as the bare Z^4 and overshoots any real constant by \
                 orders of magnitude. ONLY THE ORDERING between elements is meaningful. It is \
                 a scaffold for symmetry and sign studies -- where the answer is qualitative, \
                 such as whether a Dzyaloshinskii-Moriya vector vanishes -- and it is NOT a \
                 magnitude anyone should report"
                    .to_string()
            }
        }
    }
}

/// Which `ζ` a caller wants. There is no `Default`: choosing one silently is
/// the failure mode this whole module is shaped around.
#[derive(Clone, Debug, PartialEq)]
pub enum ZetaModel {
    /// An explicit table, `((atomic number, l) -> ζ in Hartree)`, with the
    /// caller's provenance.
    Supplied {
        /// `ζ_{Z,l}` in Hartree.
        values: BTreeMap<(usize, usize), f64>,
        /// The caller's statement of source, method and basis.
        provenance: String,
    },
    /// The unscreened hydrogenic model, chosen by name. See
    /// [`ZetaSource::limitation`] for what it does and does not claim.
    UnscreenedHydrogenic,
}

/// A resolved `ζ` table with its source attached.
#[derive(Clone, Debug)]
pub struct SpinOrbitParameters {
    values: BTreeMap<(usize, usize), f64>,
    source: ZetaSource,
}

impl SpinOrbitParameters {
    /// Resolve a [`ZetaModel`] over the `(atomic number, l)` pairs a structure
    /// actually needs.
    ///
    /// `shells` is the set of `(Z, l, reference occupation)` the basis carries;
    /// the reference occupation is used ONLY by the unscreened hydrogenic
    /// model, to place the principal quantum number.
    ///
    /// # Errors
    /// [`GxtbError::InvalidInput`] for a non-finite or negative `ζ`;
    /// [`GxtbError::NotImplemented`] naming the ELEMENT AND SHELL for which a
    /// supplied table has no entry, or which the unscreened model cannot place.
    pub fn resolve(model: &ZetaModel, shells: &[(usize, usize, f64)]) -> Result<Self> {
        let mut values = BTreeMap::new();
        let source = match model {
            ZetaModel::Supplied {
                values: supplied,
                provenance,
            } => {
                if provenance.trim().is_empty() {
                    return Err(GxtbError::InvalidInput(
                        "a supplied zeta table must carry a PROVENANCE string: the source, the \
                         method it was fitted for and the basis it belongs to. It is printed \
                         beside every number derived from it, and an empty one would put an \
                         unattributable constant on every surface"
                            .to_string(),
                    ));
                }
                for (z, l, _) in shells {
                    if *l == 0 {
                        // `L.S` vanishes on an s shell; no zeta is needed.
                        continue;
                    }
                    let Some(zeta) = supplied.get(&(*z, *l)) else {
                        return Err(GxtbError::NotImplemented {
                            feature: format!(
                                "a spin-orbit constant for element Z = {z}, l = {l}. The \
                                 supplied table has no entry for it, and this project does \
                                 not invent one: g-xTB carries no spin-orbit parameter, and \
                                 a fabricated zeta would put an unattributable number under \
                                 every splitting derived from it. Add the entry with its \
                                 provenance, or select ZetaModel::UnscreenedHydrogenic \
                                 deliberately and read its limitation. This is a PER-ELEMENT \
                                 refusal: the elements the table does cover are computed"
                            ),
                            stage: "the angular spin-orbit operator (design section 9.3: the radial half of spin-orbit \
                                    coupling)"
                                .to_string(),
                        });
                    };
                    if !zeta.is_finite() || *zeta < 0.0 {
                        return Err(GxtbError::InvalidInput(format!(
                            "the supplied zeta for Z = {z}, l = {l} is {zeta}, which is not a \
                             finite non-negative energy"
                        )));
                    }
                    values.insert((*z, *l), *zeta);
                }
                ZetaSource::Supplied {
                    provenance: provenance.clone(),
                }
            }
            ZetaModel::UnscreenedHydrogenic => {
                for (z, l, occupation) in shells {
                    if *l == 0 {
                        continue;
                    }
                    let n = super::slater::valence_principal_number(*z, *l, *occupation)?;
                    let alpha = crate::magnetic::giao::FINE_STRUCTURE_CONSTANT;
                    let lf = *l as f64;
                    let zeta = alpha * alpha * (*z as f64).powi(4)
                        / (2.0 * (n as f64).powi(3) * lf * (lf + 0.5) * (lf + 1.0));
                    values.insert((*z, *l), zeta);
                }
                ZetaSource::UnscreenedHydrogenic
            }
        };
        Ok(Self { values, source })
    }

    /// `ζ_{Z,l}` in Hartree; exactly `0` for an `s` shell.
    ///
    /// # Errors
    /// [`GxtbError::NotImplemented`] naming the element and shell when the
    /// table has no entry.
    pub fn zeta(&self, z: usize, l: usize) -> Result<f64> {
        if l == 0 {
            return Ok(0.0);
        }
        self.values.get(&(z, l)).copied().ok_or_else(|| {
            GxtbError::NotImplemented {
                feature: format!(
                    "a spin-orbit constant for element Z = {z}, l = {l}: it is not in the \
                     resolved table. Per-element refusal, never a silent zero -- a zero here \
                     would report 'no spin-orbit coupling on this element' as a RESULT"
                ),
                stage: "the angular spin-orbit operator (design section 9.3: the radial half of spin-orbit coupling)"
                    .to_string(),
            }
        })
    }

    /// Where these numbers came from.
    #[must_use]
    pub fn source(&self) -> &ZetaSource {
        &self.source
    }

    /// The provenance line, to print beside every derived number.
    #[must_use]
    pub fn provenance(&self) -> String {
        self.source.provenance()
    }

    /// The limitation line, to print in the same breath.
    #[must_use]
    pub fn limitation(&self) -> String {
        self.source.limitation()
    }

    /// The `(Z, l)` pairs resolved, for a report to enumerate.
    #[must_use]
    pub fn entries(&self) -> Vec<((usize, usize), f64)> {
        self.values.iter().map(|(k, v)| (*k, *v)).collect()
    }
}

/// Parse a `ζ` table from text: one `Z l zeta` row per line (whitespace
/// separated; `Z` a nuclear charge or an element symbol, `l` a number or one
/// of `s p d f`, `zeta` in Hartree), `#` comments, and a REQUIRED
/// `# provenance: …` line — the caller's statement of source, method and
/// basis, which travels with the values and is printed beside every number
/// derived from them.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for a malformed row, an unknown element or
/// shell letter, a non-finite or negative `ζ`, a duplicated `(Z, l)`, an empty
/// table, or a missing / empty provenance line.
pub fn parse_zeta_table(text: &str) -> Result<ZetaModel> {
    let mut values: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut provenance: Option<String> = None;
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            let comment = comment.trim();
            if let Some(rest) = comment.strip_prefix("provenance:") {
                let rest = rest.trim();
                if rest.is_empty() {
                    return Err(GxtbError::InvalidInput(format!(
                        "zeta table line {}: the provenance line is empty; state the source, \
                         the method it was fitted for and the basis it belongs to",
                        index + 1
                    )));
                }
                provenance = Some(rest.to_string());
            }
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 3 {
            return Err(GxtbError::InvalidInput(format!(
                "zeta table line {}: expected `Z l zeta` (three fields), got {line:?}",
                index + 1
            )));
        }
        let z = parse_element_token(fields[0]).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "zeta table line {}: {:?} is neither a nuclear charge nor an element symbol",
                index + 1,
                fields[0]
            ))
        })?;
        let l = match fields[1] {
            "s" | "S" | "0" => 0,
            "p" | "P" | "1" => 1,
            "d" | "D" | "2" => 2,
            "f" | "F" | "3" => 3,
            other => {
                return Err(GxtbError::InvalidInput(format!(
                    "zeta table line {}: the shell {other:?} is not one of s p d f (or 0..3)",
                    index + 1
                )));
            }
        };
        let zeta: f64 = fields[2].parse().map_err(|_| {
            GxtbError::InvalidInput(format!(
                "zeta table line {}: {:?} is not a number (Hartree)",
                index + 1,
                fields[2]
            ))
        })?;
        if !zeta.is_finite() || zeta < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "zeta table line {}: zeta = {zeta} is not a finite non-negative energy",
                index + 1
            )));
        }
        if values.insert((z, l), zeta).is_some() {
            return Err(GxtbError::InvalidInput(format!(
                "zeta table line {}: (Z = {z}, l = {l}) is listed twice",
                index + 1
            )));
        }
    }
    let provenance = provenance.ok_or_else(|| {
        GxtbError::InvalidInput(
            "zeta table: no `# provenance: …` line. A spin-orbit table is a borrowed number \
             and travels with its source; an unattributed table is refused rather than \
             printed under every splitting derived from it"
                .to_string(),
        )
    })?;
    if values.is_empty() {
        return Err(GxtbError::InvalidInput(
            "zeta table: no `Z l zeta` rows".to_string(),
        ));
    }
    Ok(ZetaModel::Supplied { values, provenance })
}

/// The `ζ` model a surface names in one word.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for any name but `unscreened-hydrogenic` (the
/// rejected Slater route is deliberately NOT selectable here — see
/// [`super::slater::SLATER_ZETA_REJECTION`]).
pub fn zeta_model_by_name(name: &str) -> Result<ZetaModel> {
    match name.trim().to_ascii_lowercase().as_str() {
        "unscreened-hydrogenic" | "unscreened_hydrogenic" | "hydrogenic" => {
            Ok(ZetaModel::UnscreenedHydrogenic)
        }
        "slater" | "screened-hydrogenic" | "screened_hydrogenic" => Err(GxtbError::InvalidInput(
            "the screened-hydrogenic (Slater) zeta model is REJECTED and not selectable: it \
             was measured to DECREASE down a group (F 22.073 meV against Cl 12.385 meV) \
             because Slater's Z_eff screens the valence region while zeta is core-dominated. \
             Supply a table with a provenance, or select unscreened-hydrogenic by name and \
             read its limitation"
                .to_string(),
        )),
        other => Err(GxtbError::InvalidInput(format!(
            "unknown zeta model {other:?}: the one model offered is unscreened-hydrogenic \
             (selected by name because its magnitudes are badly too large and only the \
             ordering is meaningful); otherwise supply a table with a provenance line"
        ))),
    }
}

/// A nuclear charge from `"17"` or `"Cl"` (case-insensitive).
fn parse_element_token(token: &str) -> Option<usize> {
    if let Ok(z) = token.parse::<usize>() {
        return (1..=118).contains(&z).then_some(z);
    }
    (1..=118u8)
        .find(|&z| {
            crate::molecule::element_symbol(z)
                .is_some_and(|symbol| symbol.eq_ignore_ascii_case(token))
        })
        .map(usize::from)
}
