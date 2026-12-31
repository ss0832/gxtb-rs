// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The text form of a mixed-derivative slot, shared by the CLI
//! (`--mixed-derivatives`) and the Python `analytic_mixed_derivatives`, and the
//! one entry both call ([`mixed_derivatives`]): a tuple of three slots goes to
//! the mixed analytic third derivatives, four to the fourth derivatives.
//!
//! A slot is written `c<i>` (Cartesian coordinate `3·atom + axis`, the unit
//! pattern), `p<i>` (row `i` of a caller pattern table), `e<v>` (engineering
//! Voigt strain `v ∈ 0..6`, `xx yy zz yz xz xy`, CONV-VOIGT) or `f<a>` (unit
//! electric field along axis `a ∈ 0..3`). `c` and `p` cannot be mixed in one
//! request, because the pattern table is either the unit Cartesian one or the
//! caller's.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::response::cubic_force::{AnalyticCubicOptions, analytic_third_derivatives_along};
use crate::response::perturbation::Provenance;
use crate::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
};

/// The parsed request: the pattern table and the slot tuples (all of one
/// length, 3 or 4).
#[derive(Clone, Debug, PartialEq)]
pub struct MixedRequest {
    /// The pattern table the `Pattern` slots index.
    pub patterns: Vec<Vec<[f64; 3]>>,
    /// The tuples, each of three or four slots.
    pub tuples: Vec<Vec<Slot>>,
}

/// What the request returned, for either order.
#[derive(Clone, Debug)]
pub struct MixedDerivatives {
    /// The tuples in request order.
    pub tuples: Vec<Vec<Slot>>,
    /// One value per tuple (Eh per unit of each slot variable).
    pub values: Vec<f64>,
    /// First-order leg solves.
    pub leg_solves: usize,
    /// Second-order pair solves (fourth derivatives only; zero at third order).
    pub pair_solves: usize,
    /// Every solve converged.
    pub converged: bool,
    /// The worst relative residual.
    pub max_residual: f64,
    /// Analytic, unless a solve did not converge or a row was differenced.
    pub provenance: Provenance,
    /// The engines' warnings, verbatim.
    pub warnings: Vec<String>,
}

/// Parse one slot token (see the module docs).
///
/// # Errors
/// An empty or unknown token, a non-integer index, an index outside its range
/// (`e` 0..6, `f` 0..3, `c`/`p` 0..`n_patterns`).
pub fn parse_slot(token: &str, n_patterns: usize) -> Result<Slot> {
    let token = token.trim();
    let mut chars = token.chars();
    let kind = chars.next().ok_or_else(|| invalid("an empty slot"))?;
    let index: usize = chars.as_str().parse().map_err(|_| {
        invalid(&format!(
            "slot {token:?}: the index after {kind:?} is not an integer"
        ))
    })?;
    let bounded = |limit: usize, what: &str| -> Result<usize> {
        if index < limit {
            Ok(index)
        } else {
            Err(invalid(&format!(
                "slot {token:?}: {what} index {index} outside 0..{limit}"
            )))
        }
    };
    match kind {
        'c' | 'p' => Ok(Slot::Pattern(bounded(n_patterns, "pattern")?)),
        'e' => Ok(Slot::Strain(bounded(6, "Voigt")?)),
        'f' => Ok(Slot::Field(bounded(3, "field axis")?)),
        other => Err(invalid(&format!(
            "slot {token:?}: unknown kind {other:?} (c = Cartesian coordinate, p = pattern row, \
             e = engineering Voigt strain, f = field axis)"
        ))),
    }
}

/// Parse `"c3,c3,e1,e0;c1,c4,e0"`-style text: tuples separated by `;`,
/// slots by `,`. With `patterns = None` the table is the unit Cartesian one
/// (`3·nat` rows) and only `c`/`e`/`f` tokens are allowed; with a caller table
/// only `p`/`e`/`f`.
///
/// # Errors
/// What [`parse_slot`] refuses; an empty request; tuples of different
/// lengths or of a length other than 3 or 4; `c` with a caller table or `p`
/// without one.
pub fn parse_request(
    text: &str,
    nat: usize,
    patterns: Option<Vec<Vec<[f64; 3]>>>,
) -> Result<MixedRequest> {
    let caller = patterns.is_some();
    let table = patterns.unwrap_or_else(|| {
        (0..3 * nat)
            .map(|c| {
                let mut p = vec![[0.0; 3]; nat];
                p[c / 3][c % 3] = 1.0;
                p
            })
            .collect()
    });
    let mut tuples = Vec::new();
    for raw in text.split(';').map(str::trim).filter(|t| !t.is_empty()) {
        let mut tuple = Vec::new();
        for token in raw.split(',') {
            let token = token.trim();
            match (token.chars().next(), caller) {
                (Some('c'), true) => {
                    return Err(invalid(&format!(
                        "slot {token:?}: a caller pattern table is given, so write p<i>, not c<i>"
                    )));
                }
                (Some('p'), false) => {
                    return Err(invalid(&format!(
                        "slot {token:?}: no pattern table is given, so write c<i> (Cartesian coordinate)"
                    )));
                }
                _ => {}
            }
            tuple.push(parse_slot(token, table.len())?);
        }
        tuples.push(tuple);
    }
    validate_tuples(&tuples)?;
    Ok(MixedRequest {
        patterns: table,
        tuples,
    })
}

fn validate_tuples(tuples: &[Vec<Slot>]) -> Result<usize> {
    let first = tuples
        .first()
        .ok_or_else(|| invalid("no tuple requested"))?
        .len();
    if first != 3 && first != 4 {
        return Err(invalid(&format!(
            "a tuple has {first} slots; the mixed derivatives take 3 or 4"
        )));
    }
    if let Some(bad) = tuples.iter().find(|t| t.len() != first) {
        return Err(invalid(&format!(
            "the tuples mix orders ({first} and {} slots); request one order per call",
            bad.len()
        )));
    }
    Ok(first)
}

/// Run the request on the mixed engine of its order: three slots →
/// `cubic_force::analytic_third_derivatives_along`, four →
/// `quartic_force::analytic_fourth_derivatives_along`. The engines' own
/// screens (reference class, cell, field on a cell, slot counts on an open
/// shell, configuration) apply unchanged.
///
/// # Errors
/// What [`parse_request`]'s validation refuses for a hand-built request;
/// everything the engines refuse.
pub fn mixed_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf: &GeneratedScfOptions,
    cubic: &AnalyticCubicOptions,
    quartic: &AnalyticQuarticOptions,
    request: &MixedRequest,
) -> Result<MixedDerivatives> {
    match validate_tuples(&request.tuples)? {
        3 => {
            let triples: Vec<[Slot; 3]> =
                request.tuples.iter().map(|t| [t[0], t[1], t[2]]).collect();
            let r = analytic_third_derivatives_along(
                calculator,
                molecule,
                scf,
                cubic,
                &request.patterns,
                &triples,
            )?;
            Ok(MixedDerivatives {
                tuples: r.triples.iter().map(|t| t.to_vec()).collect(),
                values: r.values,
                leg_solves: r.leg_solves,
                pair_solves: 0,
                converged: r.converged,
                max_residual: r.max_residual,
                provenance: r.provenance,
                warnings: r.warnings,
            })
        }
        _ => {
            let quadruples: Vec<[Slot; 4]> = request
                .tuples
                .iter()
                .map(|t| [t[0], t[1], t[2], t[3]])
                .collect();
            let r = analytic_fourth_derivatives_along(
                calculator,
                molecule,
                scf,
                quartic,
                &request.patterns,
                &quadruples,
            )?;
            Ok(MixedDerivatives {
                tuples: r.quadruples.iter().map(|t| t.to_vec()).collect(),
                values: r.values,
                leg_solves: r.leg_solves,
                pair_solves: r.pair_solves,
                converged: r.converged,
                max_residual: r.max_residual,
                provenance: r.provenance,
                warnings: r.warnings,
            })
        }
    }
}

/// The token form of a slot (`c`/`p` by `pattern_kind`, `e`, `f`).
pub fn slot_token(slot: Slot, pattern_kind: char) -> String {
    match slot {
        Slot::Pattern(i) => format!("{pattern_kind}{i}"),
        Slot::Strain(v) => format!("e{v}"),
        Slot::Field(a) => format!("f{a}"),
    }
}

fn invalid(message: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("mixed derivatives: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every token kind, its range edges, the c/p exclusivity, mixed orders,
    /// wrong lengths, empty input and garbage are decided by the parser before
    /// any SCF; the round trip through `slot_token` is the identity.
    #[test]
    fn the_slot_text_is_parsed_and_its_edges_refused() {
        let request = parse_request("c0, c5 ,e5; c8,f2,e0", 3, None).expect("valid");
        assert_eq!(request.patterns.len(), 9);
        assert_eq!(
            request.tuples,
            vec![
                vec![Slot::Pattern(0), Slot::Pattern(5), Slot::Strain(5)],
                vec![Slot::Pattern(8), Slot::Field(2), Slot::Strain(0)],
            ]
        );
        for tuple in &request.tuples {
            let text: Vec<String> = tuple.iter().map(|s| slot_token(*s, 'c')).collect();
            let again = parse_request(&text.join(","), 3, None).expect("round trip");
            assert_eq!(&again.tuples[0], tuple);
        }
        let table = vec![vec![[1.0, 0.0, 0.0]; 2]; 2];
        let caller = parse_request("p1,p0,e3,e4", 2, Some(table.clone())).expect("caller table");
        assert_eq!(caller.patterns, table);
        for bad in [
            "c9,c0,e0",       // pattern index at its limit
            "c0,c0,e6",       // Voigt index at its limit
            "c0,c0,f3",       // field axis at its limit
            "c0,c0",          // two slots
            "c0,c0,c0,c0,c0", // five slots
            "c0,c0,e0;c0,c0,e0,e1",
            "",
            " ; ",
            "x0,c0,e0",
            "c-1,c0,e0",
            "c,c0,e0",
            "c0.5,c0,e0",
            "p0,c0,e0", // p without a table
        ] {
            assert!(
                matches!(parse_request(bad, 3, None), Err(GxtbError::InvalidInput(_))),
                "{bad:?} was accepted"
            );
        }
        assert!(matches!(
            parse_request("c0,p0,e0", 2, Some(table)),
            Err(GxtbError::InvalidInput(_))
        ));
    }
}
