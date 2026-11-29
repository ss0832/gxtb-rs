// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Effective nuclear charges by **SLATER'S RULES**, and the screened-hydrogenic
//! spin–orbit constant they feed (the angular spin-orbit operator, part 2).
//!
//! # Provenance, in full
//!
//! Every number this module returns is DERIVED, by a stated algorithm, from
//! the atomic number and the crate's own reference shell occupations. Nothing
//! here is fitted, measured, or copied from a table.
//!
//! | ingredient | source |
//! |---|---|
//! | operator form | one-electron `H_SO = Σ_A Σ_l ζ_{A,l} L⃗_{A,l}·S⃗` (the effective-charge approximation) |
//! | `ζ` formula | screened hydrogenic, `ζ_{nl} = α² Z_eff⁴ / [2 n³ l(l+½)(l+1)]` Eh |
//! | `α` | [`crate::magnetic::giao::FINE_STRUCTURE_CONSTANT`], the crate's one value |
//! | `Z_eff` | **Slater's rules** — J. C. Slater, *Atomic Shielding Constants*, Phys. Rev. **36**, 57 (1930) — implemented as the published ALGORITHM, not transcribed from a table of results |
//! | configuration | the Madelung (aufbau) filling order, WITHOUT the d/f-block anomalies (Cr, Cu, Pd, …) |
//! | principal quantum number `n` | the element's period, with `n − 1` for a `d` shell that g-xTB's OWN reference occupation places electrons in (a transition `d`) and `n` for one it leaves empty (a polarization `d`) |
//!
//! # THE `ζ` ROUTE HERE IS REJECTED, AND THIS IS THE MEASUREMENT
//!
//! The screened-hydrogenic `ζ` below was built, gated, and **measured to
//! fail**. It is kept, correctly implemented, as the RECORD of why — not as a
//! model anyone should select.
//!
//! The claim under test was that `Z_eff⁴/n³` reproduces the strong growth of
//! `ζ` down a group, which is the only property that would make it useful for
//! a qualitative study. It does not:
//!
//! ```text
//!   F  (Z = 9)  valence p:  zeta = 22.073 meV
//!   Cl (Z = 17) valence p:  zeta = 12.385 meV     <-- DECREASING
//! ```
//!
//! where the true trend rises steeply. **The reason is physical.** Slater's
//! `Z_eff` is a VALENCE-region screening, while `ζ ∝ ⟨1/r³⟩` is dominated by
//! the CORE region, where the effective charge is far larger. So `Z_eff` grows
//! slowly — `5.20, 6.10, 7.60` for F, Cl, Br — while `n³` grows fast —
//! `8, 27, 64` — and the ratio flattens and then falls.
//!
//! That is exactly why published effective-charge SOC parameters are a
//! SEPARATELY FITTED table rather than a screening rule, and writing it down
//! here is meant to stop the next person spending a day rediscovering it.
//!
//! `tests/spin_orbit_angular.rs` carries a FALSIFIER that asserts the decrease:
//! it FAILS if anyone reintroduces this as a default, which is the only way a
//! rejection stays rejected.
//!
//! What IS sound here is [`slater_effective_charge`] — a correct
//! implementation of a published algorithm, gated against the rule's own
//! arithmetic, and useful wherever a valence-region `Z_eff` is the right
//! object. It simply is not the right object for `ζ`.
//!
//! # Refusals are PER ELEMENT
//!
//! Where the model does not apply the element is refused BY NAME rather than
//! extrapolated silently: see [`slater_effective_charge`] and
//! [`rejected_slater_zeta`].

use crate::error::{GxtbError, Result};

/// Why the screened-hydrogenic `ζ` below is REJECTED, with the measurement.
///
/// Printed by the falsifier so the rejection is visible in test output rather
/// than only in a doc comment.
pub const SLATER_ZETA_REJECTION: &str = "REJECTED AS A ZETA MODEL, by measurement: \
    screened-hydrogenic zeta with Slater's Z_eff gives F 22.073 meV against Cl 12.385 meV (and Br 12.589, i.e. flat thereafter) -- \
    DECREASING down a group where the real trend rises steeply. The reason is physical: \
    Slater's Z_eff is a VALENCE-region screening while zeta ~ <1/r^3> is CORE-dominated, so \
    Z_eff grows slowly (5.20, 6.10, 7.60 for F, Cl, Br) while n^3 grows fast (8, 27, 64) and \
    the ratio falls. This is why published effective-charge SOC parameters are a separately \
    FITTED table and not a screening rule. zeta is a REQUIRED INPUT in this crate \
    (spin::spin_orbit::ZetaModel); there is no default";

/// Capacity of a shell of angular momentum `l`.
const fn capacity(l: usize) -> usize {
    2 * (2 * l + 1)
}

/// The Madelung (aufbau) filling order as `(n, l)` pairs, to `7p`.
const AUFBAU: [(usize, usize); 19] = [
    (1, 0),
    (2, 0),
    (2, 1),
    (3, 0),
    (3, 1),
    (4, 0),
    (3, 2),
    (4, 1),
    (5, 0),
    (4, 2),
    (5, 1),
    (6, 0),
    (4, 3),
    (5, 2),
    (6, 1),
    (7, 0),
    (5, 3),
    (6, 2),
    (7, 1),
];

/// The neutral-atom configuration of element `z`: occupancy per `(n, l)`.
///
/// The Madelung order WITHOUT the d/f-block anomalies — Cr is `3d⁴4s²` here
/// and not `3d⁵4s¹`. That is part of the provenance, not an oversight: the
/// anomalies are a table of exceptions, and reciting one would be the same
/// fabrication this module exists to avoid.
fn aufbau_configuration(z: usize) -> Vec<((usize, usize), usize)> {
    let mut remaining = z;
    let mut out = Vec::new();
    for (n, l) in AUFBAU {
        if remaining == 0 {
            break;
        }
        let fill = remaining.min(capacity(l));
        out.push(((n, l), fill));
        remaining -= fill;
    }
    out
}

/// Slater's GROUP index of a shell: `[1s] [2s2p] [3s3p] [3d] [4s4p] [4d] [4f] …`
///
/// `s` and `p` of one `n` share a group; `d` and `f` each get their own, placed
/// immediately after the `(n s,p)` group of the same `n`. The ordering is what
/// "to the left of" means in rule (b) below.
fn slater_group(n: usize, l: usize) -> (usize, usize) {
    // (primary key = n, secondary = 0 for s/p, 1 for d, 2 for f), which
    // reproduces Slater's printed ordering exactly.
    // s and p share group 0; d is 1 and f is 2, i.e. `l - 1` floored at 0.
    (n, l.saturating_sub(1))
}

/// `Z_eff` for the `(n, l)` shell of element `z` by Slater's rules.
///
/// The rules, verbatim in structure:
///
/// * for an electron in an `(ns, np)` group: `0.35` from each OTHER electron in
///   the same group (`0.30` in `1s`), `0.85` from each electron with principal
///   quantum number `n − 1`, `1.00` from each with `n − 2` or lower;
/// * for an electron in an `(nd)` or `(nf)` group: `0.35` from each other
///   electron in the same group, and `1.00` from EVERY electron in a group to
///   the left.
///
/// # Errors
/// [`GxtbError::InvalidInput`] for `z = 0`; [`GxtbError::NotImplemented`] with
/// the ELEMENT NAMED when the shell is not occupied in the neutral atom's
/// aufbau configuration (so the rules have nothing to screen) or when the
/// result is not positive.
pub fn slater_effective_charge(z: usize, n: usize, l: usize) -> Result<f64> {
    if z == 0 {
        return Err(GxtbError::InvalidInput(
            "Slater's rules need a positive atomic number".to_string(),
        ));
    }
    let configuration = aufbau_configuration(z);
    let target = slater_group(n, l);
    let occupancy = configuration
        .iter()
        .filter(|((sn, sl), _)| slater_group(*sn, *sl) == target)
        .map(|(_, count)| *count)
        .sum::<usize>();
    if occupancy == 0 {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the effective nuclear charge of the n = {n}, l = {l} shell of element Z = {z}. \
                 Slater's rules screen an electron IN a shell, and the neutral atom's aufbau \
                 configuration places none there, so there is no electron for the rules to \
                 apply to. This is a per-element refusal, not a blanket one: elements whose \
                 shells the rules do cover are computed"
            ),
            stage: "the angular spin-orbit operator (design section 9.3: the radial half of spin-orbit coupling)".to_string(),
        });
    }
    // Aggregate by GROUP before screening. `(ns, np)` is ONE Slater group
    // spread over two shells, and "each OTHER electron in the same group"
    // subtracts one from the GROUP total, not one from each shell — doing it
    // per shell costs 0.35 per extra shell and is what the C 2p gate caught.
    let mut groups: Vec<((usize, usize), usize, usize)> = Vec::new();
    for ((shell_n, shell_l), count) in &configuration {
        let key = slater_group(*shell_n, *shell_l);
        match groups.iter_mut().find(|(existing, _, _)| *existing == key) {
            Some((_, _, electrons)) => *electrons += count,
            None => groups.push((key, *shell_n, *count)),
        }
    }
    let mut screening = 0.0f64;
    for (group, group_n, count) in &groups {
        let electrons = *count as f64;
        if *group == target {
            let others = electrons - 1.0;
            screening += others * if n == 1 && l == 0 { 0.30 } else { 0.35 };
        } else if l <= 1 {
            // `sn + 1 == n` rather than `sn == n - 1`, which underflows at
            // n = 1.
            if *group_n + 1 == n {
                screening += 0.85 * electrons;
            } else if *group_n + 1 < n {
                screening += electrons;
            }
            // Groups with `group_n > n`, and the d/f of the same `n`, lie to
            // the RIGHT and screen nothing.
        } else if *group < target {
            // d and f: everything to the left screens fully.
            screening += electrons;
        }
    }
    let effective = z as f64 - screening;
    if !(effective > 0.0) {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "the effective nuclear charge of the n = {n}, l = {l} shell of element Z = {z}: \
                 Slater's rules give Z_eff = {effective:.4}, which is not positive. The \
                 screening model has broken down for this element and shell, and a floored or \
                 extrapolated value would be a number with no derivation behind it. Refused by \
                 element rather than by policy"
            ),
            stage: "the angular spin-orbit operator (design section 9.3: the radial half of spin-orbit coupling)".to_string(),
        });
    }
    Ok(effective)
}

/// The element's period, `1..=7`.
///
/// # Errors
/// [`GxtbError::NotImplemented`] naming the element above `Z = 118`.
pub fn period(z: usize) -> Result<usize> {
    let period = match z {
        1..=2 => 1,
        3..=10 => 2,
        11..=18 => 3,
        19..=36 => 4,
        37..=54 => 5,
        55..=86 => 6,
        87..=118 => 7,
        other => {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the period of element Z = {other}. The periodic table this module knows \
                     ends at Z = 118, and guessing beyond it would put a fabricated principal \
                     quantum number into every zeta derived from it"
                ),
                stage: "the angular spin-orbit operator (design section 9.3: the radial half of spin-orbit coupling)"
                    .to_string(),
            });
        }
    };
    Ok(period)
}

/// The principal quantum number of a VALENCE shell of angular momentum `l` on
/// element `z`, given whether g-xTB's own reference occupation fills it.
///
/// * `l = 0, 1` → the element's period;
/// * `l = 2` → `period − 1` when the reference occupation is non-zero (a
///   transition `d`, so `3d` on Zn and `4d` on Cd) and the period itself when
///   it is zero (a polarization `d`, so `3d` on S and `4d` on Ga);
/// * `l = 3` → `period − 2` when occupied, refused otherwise.
///
/// Using the crate's OWN reference occupation is what makes this a reading of
/// g-xTB's basis rather than a second guess at it.
///
/// # Errors
/// [`GxtbError::NotImplemented`] naming the element and shell when the
/// assignment would be ambiguous or out of range.
pub fn valence_principal_number(z: usize, l: usize, reference_occupation: f64) -> Result<usize> {
    let period = period(z)?;
    let occupied = reference_occupation > 0.0;
    let n = match l {
        0 | 1 => period,
        2 => {
            if occupied {
                period.saturating_sub(1)
            } else {
                period
            }
        }
        3 => {
            if !occupied {
                return Err(GxtbError::NotImplemented {
                    feature: format!(
                        "the principal quantum number of an EMPTY f shell on element Z = {z}. \
                         An occupied f shell is the period minus two; an empty one could be \
                         that or the next, and choosing between them without evidence would \
                         put a guess into zeta. Refused for this element and shell"
                    ),
                    stage: "the angular spin-orbit operator (design section 9.3: the radial half of spin-orbit coupling)"
                        .to_string(),
                });
            }
            period.saturating_sub(2)
        }
        other => {
            return Err(GxtbError::NotImplemented {
                feature: format!(
                    "the principal quantum number of an l = {other} shell on element Z = {z}: \
                     this module assigns s, p, d and f only"
                ),
                stage: "the angular spin-orbit operator (design section 9.3: the radial half of spin-orbit coupling)"
                    .to_string(),
            });
        }
    };
    if n < l + 1 {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "element Z = {z} would take n = {n} for its l = {l} valence shell, which is \
                 not a legal shell (n must exceed l). The period-based assignment does not \
                 apply to this element, and it is refused rather than clamped"
            ),
            stage: "the angular spin-orbit operator (design section 9.3: the radial half of spin-orbit coupling)".to_string(),
        });
    }
    Ok(n)
}

/// The screened-hydrogenic spin–orbit constant, Hartree:
/// `ζ_{nl} = α² Z_eff⁴ / [2 n³ l(l+½)(l+1)]` with `Z_eff` from Slater's rules.
///
/// # **REJECTED. Do not use this as a `ζ`.**
///
/// It is kept, and kept correct, as the RECORD of a measured failure — see
/// [`SLATER_ZETA_REJECTION`] and the module docs. `ζ` in this crate is a
/// REQUIRED INPUT ([`super::spin_orbit::ZetaModel`]) and has no default. The
/// name says `rejected` so that no call site can read as an endorsement.
///
/// Zero for `l = 0` — `L⃗·S⃗` vanishes on an `s` shell, so there is nothing for
/// `ζ` to multiply and the formula's pole there is not reached.
///
/// # Errors
/// Anything [`slater_effective_charge`] or [`valence_principal_number`]
/// refuses, each naming the element.
pub fn rejected_slater_zeta(z: usize, l: usize, reference_occupation: f64) -> Result<f64> {
    if l == 0 {
        return Ok(0.0);
    }
    let n = valence_principal_number(z, l, reference_occupation)?;
    let effective = slater_effective_charge(z, n, l)?;
    // The constant ITSELF, not 1/c: `SPEED_OF_LIGHT_AU` is defined as
    // `1/FINE_STRUCTURE_CONSTANT`, so going through it and back is a
    // needless round trip through a reciprocal.
    let alpha = crate::magnetic::giao::FINE_STRUCTURE_CONSTANT;
    let lf = l as f64;
    let denominator = 2.0 * (n as f64).powi(3) * lf * (lf + 0.5) * (lf + 1.0);
    Ok(alpha * alpha * effective.powi(4) / denominator)
}
