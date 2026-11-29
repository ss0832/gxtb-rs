// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::fmt::{Display, Formatter};

pub type Result<T> = std::result::Result<T, GxtbError>;

#[derive(Debug)]
pub enum GxtbError {
    Io(std::io::Error),
    Parse {
        source: String,
        line: Option<usize>,
    },
    MissingParameter(String),
    AmbiguousParameter {
        requested: String,
        matches: Vec<String>,
    },
    DimensionMismatch {
        context: String,
        expected: String,
        actual: String,
    },
    InvalidInput(String),
    /// Each unstable non-translational mode as (q index, mode index, frequency in cm⁻¹).
    ImaginaryPhononModes(Vec<(usize, usize, f64)>),
    /// A DELIBERATE deferral: the seam exists, is classified and is wired,
    /// but the roadmap stage that owns its implementation has not landed.
    ///
    /// Distinct from [`GxtbError::InvalidInput`] on purpose (design §15,
    /// a compliance review): an `InvalidInput` says the CALLER asked for
    /// something inadmissible, whereas this says the caller asked for
    /// something admissible that the CRATE cannot do yet. Only the second
    /// kind belongs in the deferral ledger, and only the second kind is
    /// expected to disappear as stages land, so the two must be separable by
    /// type rather than by grepping message text.
    ///
    /// A refusal that merely routes to a WORKING alternative (an
    /// applicability predicate such as
    /// `crate::response::raman::analytic_raman_applies`, whose caller falls
    /// back to the geometry-difference route) is NOT this variant: the
    /// observable is produced, just by another path.
    NotImplemented {
        /// What was asked for, as a noun phrase ("the anti-Hermitian
        /// response sector").
        feature: String,
        /// The roadmap item that owns it, as a descriptive label
        /// ("the periodic electric-field response (design §6)").
        stage: String,
    },
}

impl Display for GxtbError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Parse { source, line } => match line {
                Some(line) => write!(f, "parse error at line {line}: {source}"),
                None => write!(f, "parse error: {source}"),
            },
            Self::MissingParameter(name) => write!(f, "missing parameter array: {name}"),
            Self::AmbiguousParameter { requested, matches } => {
                write!(
                    f,
                    "ambiguous parameter name '{requested}': {}",
                    matches.join(", ")
                )
            }
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Self::ImaginaryPhononModes(modes) => {
                write!(f, "the spectrum has no harmonic free energy due to imaginary modes")?;
                for (q, branch, frequency) in modes {
                    write!(f, " [{frequency:.3} cm⁻¹ at q index {q}, mode {branch}]")?;
                }
                Ok(())
            }
            Self::NotImplemented { feature, stage } => {
                write!(
                    f,
                    "{feature} is not implemented yet (roadmap item: {stage})"
                )
            }
        }
    }
}

impl std::error::Error for GxtbError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for GxtbError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// design §14/§15(h2) deferral-ledger audit: every [`GxtbError::NotImplemented`]
/// in the crate must name the roadmap item that owns it with a descriptive
/// label — not empty, not a placeholder ("todo", "later") and not a bare
/// internal code — because `stage` is what makes the deferral ledger a TYPE QUERY instead of a
/// grep over refusal messages. This is a
/// **source-text scan**, in the style of [`crate::jet::kink_audit`]'s
/// `SOURCES` idiom: it `include_str!`s every module that constructs
/// [`GxtbError::NotImplemented`] and re-derives the stage literals, rather
/// than trying to execute every refusal path (many need deep, module-specific
/// setup that does not belong here).
///
/// # Scanner shapes (three, because the crate uses three constructions)
///
/// 1. The common struct literal `GxtbError::NotImplemented { .., stage:
///    "..." }` — [`direct_stage_literals`].
/// 2. [`crate::response::perturbation`]'s `not_implemented(what, stage)`
///    helper, called with the stage as its last (always bare-literal)
///    argument — [`call_stage_literals`].
/// 3. [`crate::jet::builder`]'s one indirect site, whose `stage:
///    stage.to_string()` field reads a local `let stage = match self { ..
///    => "...", .. };` — [`match_arm_stage_literals`].
///
/// # Deliberate bias (same call as `kink_audit`'s own doc: "generously, on
/// purpose")
///
/// The scanner can OVER-count (a doc comment that happens to quote a
/// `stage: "second-order frozen Jet Fock"` example reads as a hit) but must never UNDER-count a real
/// construction site. A stray doc-comment hit is harmless here because the
/// assertion is "every found literal is well-formed", not "there are exactly
/// N of them" — an extra well-formed literal changes nothing.
///
/// # `SOURCES` is no longer a hand-kept list
///
/// It used to be, with the same hole `kink_audit::SOURCES` had: a module that
/// grew a `NotImplemented` and was not added simply escaped the audit, and the
/// CHANGELOG's claim that a free-form stage "cannot be added without failing
/// the build" was false — `response/strain_response.rs` had been constructing
/// two of them, unlisted, the whole time.
/// [`every_not_implemented_source_is_scanned`] now walks `src/` and fails on
/// any file that CONSTRUCTS a typed deferral without being listed, so the list
/// is checked rather than trusted.
#[cfg(test)]
mod not_implemented_stage_audit {
    /// Every module with at least one `GxtbError::NotImplemented`
    /// construction, as `(label, source)` — update this list when a new
    /// module starts refusing with a typed deferral.
    const SOURCES: &[(&str, &str)] = &[
        // PRE-EXISTING STALE ENTRIES, removed. `anharmonic/mod.rs`
        // constructs only `InvalidInput` (its `analytic_force_field_applies`
        // is a ROUTING predicate, not a deferral — its own doc says so), and
        // `magnetic/j_coupling.rs` only PATTERN-MATCHES `NotImplemented` in a
        // test while the construction lives in `spin/coupling.rs`, which is
        // listed. Both were in this list with no stage literal to find, so
        // `every_not_implemented_stage_is_known_and_well_formed` was RED on
        // its own "in SOURCES but the scanner found no stage literal" arm
        // before this change touched anything. `constructs_not_implemented`
        // agrees neither file needs listing, so removing them is the fix
        // rather than a fourth scanner shape.
        ("cli.rs", include_str!("cli.rs")),
        (
            "anharmonic/intensities.rs",
            include_str!("anharmonic/intensities.rs"),
        ),
        ("coordination.rs", include_str!("coordination.rs")),
        ("formula/eeqbc.rs", include_str!("formula/eeqbc.rs")),
        ("conceptual/mod.rs", include_str!("conceptual/mod.rs")),
        (
            "conceptual/frozen_orbital.rs",
            include_str!("conceptual/frozen_orbital.rs"),
        ),
        (
            "conceptual/grand_canonical.rs",
            include_str!("conceptual/grand_canonical.rs"),
        ),
        // `elastic/third_order.rs` was listed here for the (6,6,6,6) cost
        // refusal of the analytic FOEC; that refusal is gone (the tensor is
        // computed), the file constructs no typed deferral any more, and a
        // listed file with no stage literal fails the audit below
        // (with `magnetic/cotton_mouton.rs`).
        ("elastic/eos.rs", include_str!("elastic/eos.rs")),
        // Four of these were found missing by the audit and by the NN
        // branch independently: each landed a typed refusal in an earlier
        // wave without registering here, so its stage literals went
        // unaudited until the full lib suite was run again. They are
        // registered once each -- the two sides of this merge each added
        // them at a different position in this list, which is how a
        // clean-looking merge duplicates an entry.
        ("elastic/mod.rs", include_str!("elastic/mod.rs")),
        (
            "elastic/piezo_higher.rs",
            include_str!("elastic/piezo_higher.rs"),
        ),
        ("dfpt/dynmat_q.rs", include_str!("dfpt/dynmat_q.rs")),
        ("dfpt/elph.rs", include_str!("dfpt/elph.rs")),
        (
            "dfpt/electrostriction.rs",
            include_str!("dfpt/electrostriction.rs"),
        ),
        ("dfpt/field.rs", include_str!("dfpt/field.rs")),
        (
            "dfpt/field_unrestricted.rs",
            include_str!("dfpt/field_unrestricted.rs"),
        ),
        ("dfpt/ground_state.rs", include_str!("dfpt/ground_state.rs")),
        ("dfpt/kernel_q.rs", include_str!("dfpt/kernel_q.rs")),
        ("dfpt/solve_q.rs", include_str!("dfpt/solve_q.rs")),
        (
            "integrals/cycle_build.rs",
            include_str!("integrals/cycle_build.rs"),
        ),
        (
            "integrals/state_generation.rs",
            include_str!("integrals/state_generation.rs"),
        ),
        // MRSF-g-xTB (theory §31),: the ROKS reference and the
        // MRSF stages refuse cells, divide and conquer, smearing, quintets,
        // solvation and NN shifts by stage name.
        ("integrals/roks.rs", include_str!("integrals/roks.rs")),
        ("response/mrsf/tda.rs", include_str!("response/mrsf/tda.rs")),
        (
            "response/mrsf/gradient.rs",
            include_str!("response/mrsf/gradient.rs"),
        ),
        (
            "response/mrsf/hessian.rs",
            include_str!("response/mrsf/hessian.rs"),
        ),
        ("jet/builder.rs", include_str!("jet/builder.rs")),
        ("jet/seed.rs", include_str!("jet/seed.rs")),
        (
            "magnetic/commensurate.rs",
            include_str!("magnetic/commensurate.rs"),
        ),
        ("magnetic/field.rs", include_str!("magnetic/field.rs")),
        ("magnetic/ecd.rs", include_str!("magnetic/ecd.rs")),
        (
            "magnetic/hypermagnetizability.rs",
            include_str!("magnetic/hypermagnetizability.rs"),
        ),
        ("magnetic/mcd.rs", include_str!("magnetic/mcd.rs")),
        ("magnetic/periodic.rs", include_str!("magnetic/periodic.rs")),
        (
            "magnetic/shielding.rs",
            include_str!("magnetic/shielding.rs"),
        ),
        (
            "magnetic/susceptibility.rs",
            include_str!("magnetic/susceptibility.rs"),
        ),
        (
            "magnetic/synthetic_tb.rs",
            include_str!("magnetic/synthetic_tb.rs"),
        ),
        ("multipole.rs", include_str!("multipole.rs")),
        ("xafs.rs", include_str!("xafs.rs")),
        ("nn/adjoint_jet.rs", include_str!("nn/adjoint_jet.rs")),
        ("nn/force_training.rs", include_str!("nn/force_training.rs")),
        ("nn/hessian.rs", include_str!("nn/hessian.rs")),
        ("nn/model/tangent.rs", include_str!("nn/model/tangent.rs")),
        ("nn/train.rs", include_str!("nn/train.rs")),
        ("optimizer.rs", include_str!("optimizer.rs")),
        ("periodic/reduced.rs", include_str!("periodic/reduced.rs")),
        // The Python surface constructs one refusal itself (`magnon` on a cell,
        // before any SCF), so its stage literal is audited like every other.
        ("python.rs", include_str!("python.rs")),
        (
            "response/assembly_2np2.rs",
            include_str!("response/assembly_2np2.rs"),
        ),
        (
            "response/cubic_force.rs",
            include_str!("response/cubic_force.rs"),
        ),
        (
            "magnetic/commensurate/self_consistent.rs",
            include_str!("magnetic/commensurate/self_consistent.rs"),
        ),
        (
            "response/diagnostic_magnetic.rs",
            include_str!("response/diagnostic_magnetic.rs"),
        ),
        (
            "response/dynamic_beta.rs",
            include_str!("response/dynamic_beta.rs"),
        ),
        (
            "response/dynamic_hyperpolarizability.rs",
            include_str!("response/dynamic_hyperpolarizability.rs"),
        ),
        (
            "response/dynamic_polarizability.rs",
            include_str!("response/dynamic_polarizability.rs"),
        ),
        (
            "response/excited_optimize.rs",
            include_str!("response/excited_optimize.rs"),
        ),
        (
            "response/excited_hessian.rs",
            include_str!("response/excited_hessian.rs"),
        ),
        ("response/gradient.rs", include_str!("response/gradient.rs")),
        (
            "response/polarizability.rs",
            include_str!("response/polarizability.rs"),
        ),
        (
            "response/spinor_polarizability.rs",
            include_str!("response/spinor_polarizability.rs"),
        ),
        (
            "response/strain_frozen/path_hessian.rs",
            include_str!("response/strain_frozen/path_hessian.rs"),
        ),
        // Recovered from a contributor worktree whose merge had taken
        // its two siblings and left this file behind. Its k-stack refusal is
        // a typed `NotImplemented`, so the ledger audit must see the file or
        // the stage literal goes unchecked.
        ("response/pauli.rs", include_str!("response/pauli.rs")),
        (
            "response/kernel_jet.rs",
            include_str!("response/kernel_jet.rs"),
        ),
        // The periodic refusal of the kernel-geometry entry points (the excited-state Hessian),
        // added by the previous audit round without registering here.
        (
            "response/kernel_geometry.rs",
            include_str!("response/kernel_geometry.rs"),
        ),
        ("hessian/cpscf.rs", include_str!("hessian/cpscf.rs")),
        // Added with the periodic streaming refusal: the
        // streamed F_R contraction refuses a cell by name (stage
        // Periodic F_R streaming), so this file constructs a typed deferral and has to
        // be scanned like every other file that does.
        (
            "hessian/fock_geometry.rs",
            include_str!("hessian/fock_geometry.rs"),
        ),
        (
            "response/orbital_response.rs",
            include_str!("response/orbital_response.rs"),
        ),
        (
            "response/hyperpolarizability.rs",
            include_str!("response/hyperpolarizability.rs"),
        ),
        (
            "response/perturbation.rs",
            include_str!("response/perturbation.rs"),
        ),
        (
            "response/quartic_force.rs",
            include_str!("response/quartic_force.rs"),
        ),
        (
            "response/second_hyperpolarizability.rs",
            include_str!("response/second_hyperpolarizability.rs"),
        ),
        (
            "response/second_order.rs",
            include_str!("response/second_order.rs"),
        ),
        ("response/solver.rs", include_str!("response/solver.rs")),
        (
            "response/stability.rs",
            include_str!("response/stability.rs"),
        ),
        (
            "response/strain_frozen.rs",
            include_str!("response/strain_frozen.rs"),
        ),
        (
            "response/strain_response.rs",
            include_str!("response/strain_response.rs"),
        ),
        (
            "response/taylor_response.rs",
            include_str!("response/taylor_response.rs"),
        ),
        (
            "response/td_response.rs",
            include_str!("response/td_response.rs"),
        ),
        // PRE-EXISTING GAP, closed: these three construct typed
        // deferrals (the CPCM-X restoration term, the open-shell frozen-kernel engine) and were never listed, so
        // `every_not_implemented_source_is_scanned` — the walk that exists
        // precisely because a hand-kept list rots — was red on them before
        // this change touched anything.
        ("solvation/cosmors.rs", include_str!("solvation/cosmors.rs")),
        (
            "solvation/cpcmx_post.rs",
            include_str!("solvation/cpcmx_post.rs"),
        ),
        (
            "solvation/cpcmx_post_electric.rs",
            include_str!("solvation/cpcmx_post_electric.rs"),
        ),
        (
            "dfpt/field_q/unrestricted.rs",
            include_str!("dfpt/field_q/unrestricted.rs"),
        ),
        ("hessian/overlap.rs", include_str!("hessian/overlap.rs")),
        (
            "magnetic/full_phase/anisotropy.rs",
            include_str!("magnetic/full_phase/anisotropy.rs"),
        ),
        ("nexafs.rs", include_str!("nexafs.rs")),
        (
            "response/basis_charge_response.rs",
            include_str!("response/basis_charge_response.rs"),
        ),
        (
            "response/geometry_density.rs",
            include_str!("response/geometry_density.rs"),
        ),
        (
            "solvation/quadratic_jet.rs",
            include_str!("solvation/quadratic_jet.rs"),
        ),
        (
            "virtual_orbitals/derivatives/basis.rs",
            include_str!("virtual_orbitals/derivatives/basis.rs"),
        ),
        (
            "virtual_orbitals/derivatives/ionic.rs",
            include_str!("virtual_orbitals/derivatives/ionic.rs"),
        ),
        ("solvation/smd.rs", include_str!("solvation/smd.rs")),
        ("spin/collinear.rs", include_str!("spin/collinear.rs")),
        ("spin/angular.rs", include_str!("spin/angular.rs")),
        ("spin/slater.rs", include_str!("spin/slater.rs")),
        ("spin/coupling.rs", include_str!("spin/coupling.rs")),
        ("spin/spin_orbit.rs", include_str!("spin/spin_orbit.rs")),
        (
            "spin/spin_orbit_scf.rs",
            include_str!("spin/spin_orbit_scf.rs"),
        ),
        ("spin/g_tensor.rs", include_str!("spin/g_tensor.rs")),
        ("spin/magnon.rs", include_str!("spin/magnon.rs")),
        (
            "spin/magneto_optical.rs",
            include_str!("spin/magneto_optical.rs"),
        ),
        (
            "spin/magnetoelectric.rs",
            include_str!("spin/magnetoelectric.rs"),
        ),
        // periodic broken-symmetry exchange (the broken-symmetry exchange of a periodic cell),
        // an earlier change.
        (
            "spin/broken_symmetry.rs",
            include_str!("spin/broken_symmetry.rs"),
        ),
        ("spin/noncollinear.rs", include_str!("spin/noncollinear.rs")),
    ];

    /// Shape 1: a literal stage field, with optional whitespace after `:`.
    fn direct_stage_literals(source: &str) -> Vec<&str> {
        let marker = "stage:";
        let mut out = Vec::new();
        let mut from = 0;
        while let Some(rel) = source[from..].find(marker) {
            let after = from + rel + marker.len();
            let tail = source[after..].trim_start();
            if !tail.starts_with('"') {
                from = after;
                continue;
            }
            let start = source.len() - tail.len() + 1;
            match source[start..].find('"') {
                Some(end_rel) => {
                    out.push(&source[start..start + end_rel]);
                    from = start + end_rel + 1;
                }
                None => break,
            }
        }
        out
    }

    #[test]
    fn direct_stage_scanner_accepts_formatted_literal_fields() {
        for whitespace in ["", " ", "\n    ", "\t"] {
            let source = format!("stage:{whitespace}\"periodic relaxation\".to_string()");
            assert_eq!(direct_stage_literals(&source),vec!["periodic relaxation"]);
        }
        assert!(direct_stage_literals("stage: variable").is_empty());
    }

    /// The last quoted literal inside `span` (no nested-quote handling beyond
    /// a minimal backslash check — no stage/feature literal in this crate
    /// currently embeds an escaped quote).
    fn last_quoted_literal(span: &str) -> Option<&str> {
        let bytes = span.as_bytes();
        let mut last = None;
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                let start = i + 1;
                let mut j = start;
                while j < bytes.len() && !(bytes[j] == b'"' && bytes[j - 1] != b'\\') {
                    j += 1;
                }
                if j < bytes.len() {
                    last = Some((start, j));
                    i = j + 1;
                    continue;
                }
                break;
            }
            i += 1;
        }
        last.map(|(s, e)| &span[s..e])
    }

    /// The byte offset at which the identifier whose `(` sits at `paren`
    /// begins.
    fn identifier_start(source: &str, paren: usize) -> usize {
        let bytes = source.as_bytes();
        let mut i = paren;
        while i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
            i -= 1;
        }
        i
    }

    /// True when byte offset `at` sits after a `//` on its own line — inside
    /// a line comment, doc comments included.
    fn in_line_comment(source: &str, at: usize) -> bool {
        let line_start = source[..at].rfind('\n').map_or(0, |i| i + 1);
        source[line_start..at].contains("//")
    }

    /// True when the identifier starting at `ident_start` is being DEFINED
    /// (`fn name(`) rather than called. `fn` must be a whole token: a helper
    /// named `…fn` is a call like any other.
    fn is_fn_definition(source: &str, ident_start: usize) -> bool {
        let before = source[..ident_start].trim_end();
        before.ends_with("fn")
            && before[..before.len() - 2]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_alphanumeric() && c != '_')
    }

    /// Shape 2: for every `call_prefix(..)` call in `source` (balanced on
    /// parentheses, so a `format!(..)` first argument does not confuse it),
    /// the LAST quoted literal in the call — every current call passes its
    /// stage as the final bare-literal argument.
    fn call_stage_literals<'a>(source: &'a str, call_prefix: &str) -> Vec<&'a str> {
        let bytes = source.as_bytes();
        let mut out = Vec::new();
        let mut from = 0;
        while let Some(rel) = source[from..].find(call_prefix) {
            let start = from + rel + call_prefix.len(); // just after the '('
            // CALL sites only. The same text also occurs in prose and in a
            // helper's own signature: `response/strain_response.rs` documents
            // this very shape in a doc comment and defines
            // `fn sector_not_implemented(sector, why, stage)`. Walking the
            // parenthesis balance from either one runs off the end of the
            // sentence and reports whatever literal it lands on — a bare
            // `"{:?}"` from an unrelated `format!` — as a malformed stage.
            let ident_start = identifier_start(source, start - 1);
            if in_line_comment(source, ident_start) || is_fn_definition(source, ident_start) {
                from = start;
                continue;
            }
            let mut depth = 1i32;
            let mut in_string = false;
            let mut i = start;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'"' if !in_string => in_string = true,
                    b'"' if in_string && (i == 0 || bytes[i - 1] != b'\\') => in_string = false,
                    b'(' if !in_string => depth += 1,
                    b')' if !in_string => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            let end = i; // just after the matching ')'
            if end > start + 1 {
                let span = &source[start..end - 1];
                if let Some(lit) = last_quoted_literal(span) {
                    out.push(lit);
                }
            }
            from = end.max(start + 1);
        }
        out
    }

    /// Shape 3: `let stage = match .. { .. => "literal", .. };` blocks —
    /// every match-arm literal (only one executes per call, but the audit
    /// wants every possible stage the source can produce).
    fn match_arm_stage_literals(source: &str) -> Vec<&str> {
        let marker = "let stage = match";
        let bytes = source.as_bytes();
        let mut out = Vec::new();
        let mut from = 0;
        while let Some(rel) = source[from..].find(marker) {
            let after = from + rel + marker.len();
            let Some(brace_rel) = source[after..].find('{') else {
                break;
            };
            let block_start = after + brace_rel + 1;
            let mut depth = 1i32;
            let mut i = block_start;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            let block_end = i.saturating_sub(1);
            let block = &source[block_start..block_end];
            let arrow = "=> \"";
            let mut j = 0;
            while let Some(arrow_rel) = block[j..].find(arrow) {
                let lit_start = j + arrow_rel + arrow.len();
                match block[lit_start..].find('"') {
                    Some(end_rel) => {
                        out.push(&block[lit_start..lit_start + end_rel]);
                        j = lit_start + end_rel + 1;
                    }
                    None => break,
                }
            }
            from = block_end + 1;
        }
        out
    }

    /// Placeholders that say "someone will do this" without naming what.
    const PLACEHOLDERS: &[&str] = &["todo", "later", "tbd", "not yet", "n/a", "none", "unknown"];

    /// True when `word` has the shape of a bare internal tracking code: one
    /// to six uppercase ASCII letters, an optional `-`, then a digit ("C3",
    /// "S7p", "TD-4", "P-11"). A deferral names its owner in words; such a
    /// code means nothing to a reader of the error and is rejected wherever
    /// it appears in the label.
    fn is_tracking_code(word: &str) -> bool {
        let bytes = word.as_bytes();
        let letters = bytes.iter().take_while(|b| b.is_ascii_uppercase()).count();
        if !(1..=6).contains(&letters) {
            return false;
        }
        let rest = &bytes[letters..];
        let rest = rest.strip_prefix(b"-").unwrap_or(rest);
        rest.first().is_some_and(u8::is_ascii_digit)
    }

    /// True when `stage` is a descriptive label: trimmed, non-empty, its
    /// head (the text before any parenthesised citation) starts with a
    /// letter and is not a placeholder, and no word of it is a bare tracking
    /// code. What follows the head (a `(design §..)` citation, " / " to a
    /// second item, free prose) is otherwise unconstrained — the invariant
    /// this test protects is "names the owning item", not "follows one exact
    /// citation format".
    fn stage_is_descriptive_label(stage: &str) -> bool {
        if stage.is_empty() || stage.trim() != stage {
            return false;
        }
        let head = stage.split('(').next().unwrap_or("").trim();
        if !head.chars().next().is_some_and(char::is_alphabetic) {
            return false;
        }
        if PLACEHOLDERS.contains(&head.to_lowercase().as_str()) {
            return false;
        }
        stage
            .split(|c: char| c.is_whitespace() || c == '/')
            .map(|word| word.trim_matches(|c: char| "(),;:'".contains(c)))
            .all(|word| !is_tracking_code(word))
    }

    #[test]
    fn stage_label_examples() {
        for good in [
            "the generic solvation value paths",
            "the excited-state Hessian",
            "analytic NN parameter adjoints",
            "the open-shell frozen-kernel engine",
            "second-order frozen Jet Fock",
            "strain response (design §7)",
            "parameter-direction frozen-Fock derivatives (design §1.4(b)/(c))",
            "noncollinear g-xTB",
            "the commensurate-flux magnetic supercell (design §8.8)",
            "a finite electric field under PBC",
            "metallic DFPT (design §6 (the periodic electric-field response) / design §15 metals)",
            "MRSF-TDA (n_O = 2 only)",
            "RO-g-xTB (theory §31.2a)",
            "mixed-direction arbitrary-order response (design §4b, D > 1)",
        ] {
            assert!(
                stage_is_descriptive_label(good),
                "{good:?} should be accepted"
            );
        }
        for bad in [
            "",
            " strain response",
            "strain response ",
            "todo",
            "Later",
            "tbd",
            "not yet",
            "(design §7)",
            "-1",
            "12S",
            "C3",
            "S7p (design §1)",
            "TD-4-UHF",
            "P-11",
            "strain response / C12",
            "NN Hessian (design §12 H1)",
        ] {
            assert!(
                !stage_is_descriptive_label(bad),
                "{bad:?} should be rejected"
            );
        }
    }

    /// The call scanner reads CALL sites, not prose and not `fn` signatures.
    ///
    /// Both shapes are real: `response/strain_response.rs` names the audit's
    /// `not_implemented(` shape in a doc comment AND defines its own
    /// `sector_not_implemented` helper whose parameter list contains no
    /// literal at all. Scanning either one walked the balance past the end of
    /// the construct.
    #[test]
    fn the_call_scanner_reads_call_sites_only() {
        let source = "\
/// Named so the `not_implemented(` shape of the audit sees it (the LAST one).
fn sector_not_implemented(sector: &str, why: &str, stage: &str) -> GxtbError {
    GxtbError::NotImplemented {
        feature: format!(\"{sector}: {why} {:?}\", frame),
        stage: stage.to_string(),
    }
}
fn caller() -> GxtbError {
    sector_not_implemented(\"AES\", \"not derived\", \"retiring the periodic finite-difference rows (design §1.3)\")
}
";
        assert_eq!(
            call_stage_literals(source, "not_implemented("),
            vec!["retiring the periodic finite-difference rows (design §1.3)"],
            "the prose and the definition must be skipped, the call read"
        );
    }

    /// The audit proper: every `NotImplemented` stage literal the scanner
    /// finds, across every listed source, is a descriptive label.
    #[test]
    fn every_not_implemented_stage_is_known_and_well_formed() {
        let mut total = 0usize;
        for &(label, source) in SOURCES {
            let mut stages = direct_stage_literals(source);
            stages.extend(match_arm_stage_literals(source));
            // `call_stage_literals` reads the first string literal of a
            // `not_implemented(...)` call as the STAGE, which is right for the
            // crate-level helper. A module may instead define its own
            // `fn not_implemented(feature: String)` that supplies one fixed
            // stage for the whole file — `periodic::reduced` does — and there
            // the first literal is the FEATURE, so scanning the call sites
            // reports a paragraph of prose as a malformed stage. The stage of
            // such a module lives in the helper's own struct literal, which
            // `direct_stage_literals` has already collected, so the call sites
            // must be skipped rather than mis-read.
            if !source.contains("fn not_implemented(") {
                stages.extend(call_stage_literals(source, "not_implemented("));
            }
            assert!(
                !stages.is_empty(),
                "{label} is in SOURCES but the scanner found no NotImplemented stage literal \
                 in it — either the file no longer refuses anything (remove it from SOURCES) \
                 or its construction shape changed (extend the scanner, do not just add a \
                 fourth shape silently)"
            );
            for stage in stages {
                total += 1;
                assert!(
                    !stage.is_empty(),
                    "{label}: found an EMPTY NotImplemented stage"
                );
                assert!(
                    stage_is_descriptive_label(stage),
                    "{label}: NotImplemented stage {stage:?} is not a descriptive label \
                     (design §14/§15(h2)) — a deferral must name the item that owns it in \
                     words, not with a placeholder or a bare tracking code"
                );
            }
        }
        // A floor, not a pin: catches the scanner regressing to "matches
        // nothing" without demanding an exact count every source edit.
        assert!(
            total >= 20,
            "expected at least 20 NotImplemented stage literals across SOURCES, found {total} \
             — a construction shape likely stopped matching"
        );
    }

    /// The text of one `{ … }` group, given everything AFTER its opening
    /// brace (brace-balanced, so a `{:.3e}` inside a `format!` string does not
    /// end it early).
    fn brace_group(after_open: &str) -> &str {
        let bytes = after_open.as_bytes();
        let mut depth = 1i32;
        let mut i = 0;
        while i < bytes.len() && depth > 0 {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => depth -= 1,
                _ => {}
            }
            i += 1;
        }
        &after_open[..i.saturating_sub(1)]
    }

    /// True when `source` CONSTRUCTS a [`GxtbError::NotImplemented`], as
    /// opposed to merely matching on one.
    ///
    /// The discriminator is what is INSIDE the brace group: `feature` and
    /// `stage` are `String`s, so a construction always builds them
    /// (`"…".to_string()`, `"…".into()`, `format!(…)`) while a pattern only binds names
    /// (`{ stage, .. }`, `{ stage: got, .. }`). A field-init colon alone will
    /// NOT do — `{ stage: got, .. }` has one. Without this discriminator every
    /// test module that destructures a refusal would be dragged into
    /// [`SOURCES`], where the scanner would find nothing and the
    /// non-empty-per-file assert would fail.
    ///
    /// Bias, like the scanner's: it may over-count (harmless — the file merely
    /// has to be listed) but a construction that fills the fields from
    /// pre-built `String` variables would slip past both this and the scanner.
    /// That is one shape, and adding it means extending BOTH, deliberately.
    fn constructs_not_implemented(source: &str) -> bool {
        if source.contains("not_implemented(") {
            return true;
        }
        source.split("NotImplemented {").skip(1).any(|chunk| {
            let group = brace_group(chunk);
            group.contains(".to_string()") || group.contains(".into()") || group.contains("format!(")
        })
    }

    #[test]
    fn constructor_scan_includes_string_conversions() {
        assert!(constructs_not_implemented(
            r#"GxtbError::NotImplemented { feature: "the response".into(), stage: "the reference".into() }"#
        ));
        assert!(!constructs_not_implemented(
            "GxtbError::NotImplemented { stage: label, .. }"
        ));
    }

    /// Every non-test crate file that CONSTRUCTS a typed deferral must be in
    /// [`SOURCES`] (a compliance review, the shape of
    /// [`crate::jet::kink_audit`]'s `every_genericized_module_is_scanned`).
    ///
    /// [`SOURCES`] was a hand-kept 11-entry list, and it had already gone
    /// stale: `response/strain_response.rs` constructed two `NotImplemented`s
    /// that no test looked at, which made the CHANGELOG's "a free-form stage
    /// cannot be added without failing the build" untrue. Walking `src/` turns
    /// the list from a promise into a check.
    ///
    /// `src/error.rs` itself is exempt — it DEFINES the variant and formats
    /// it, and constructs none — and the exemption is derived from the source
    /// (the file carrying `pub enum GxtbError`) rather than hard-coded, so a
    /// moved definition breaks the rule loudly instead of silently widening
    /// it.
    #[test]
    fn every_not_implemented_source_is_scanned() {
        fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("read src/") {
                let path = entry.expect("directory entry").path();
                if path.is_dir() {
                    rust_files(&path, out);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    out.push(path);
                }
            }
        }

        let mut files = Vec::new();
        rust_files(std::path::Path::new("src"), &mut files);
        files.sort();
        assert!(
            files.len() > 50,
            "only {} source files found — is the test running from the crate root?",
            files.len()
        );

        // The DERIVED exemption: the file that defines the variant.
        let definers: Vec<String> = files
            .iter()
            .filter(|path| {
                std::fs::read_to_string(path)
                    .expect("read source")
                    .contains("pub enum GxtbError")
            })
            .map(|path| {
                path.strip_prefix("src")
                    .expect("under src/")
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        assert_eq!(
            definers,
            vec!["error.rs".to_string()],
            "the exemption rule stopped working: exactly one file must define \
             `pub enum GxtbError`, found {definers:?}. Until that is fixed this test would \
             either demand that the definition site be audited or silently exempt a real \
             construction site"
        );

        // NON-VACUITY of the discriminator itself, on literals that cannot
        // drift with the source: a construction is caught, and the two pattern
        // shapes this crate's tests actually use are not — including the
        // renaming one, `{ stage: got, .. }`, which a naive "has a field-init
        // colon" rule would have swept in.
        assert!(constructs_not_implemented(
            "Err(GxtbError::NotImplemented { feature: \"x\".to_string(), \
             stage: \"x\".to_string() })"
        ));
        assert!(constructs_not_implemented(
            "GxtbError::NotImplemented { feature: format!(\"{x:?}\"), stage: s.to_string() }"
        ));
        assert!(!constructs_not_implemented(
            "let GxtbError::NotImplemented { stage, .. } = &error else { panic!() };"
        ));
        assert!(!constructs_not_implemented(
            "let GxtbError::NotImplemented { stage: got, .. } = &error else { \
             panic!(\"{}\", format!(\"nope\")) };"
        ));

        let mut missing = Vec::new();
        let mut scanned = Vec::new();
        for path in &files {
            let label = path
                .strip_prefix("src")
                .expect("under src/")
                .to_string_lossy()
                .replace('\\', "/");
            if definers.contains(&label) {
                continue;
            }
            let source = std::fs::read_to_string(path).expect("read source");
            if !constructs_not_implemented(&source) {
                continue;
            }
            if SOURCES.iter().any(|(file, _)| *file == label) {
                scanned.push(label);
            } else {
                missing.push(label);
            }
        }
        assert!(
            missing.is_empty(),
            "these files CONSTRUCT a GxtbError::NotImplemented but are not in `SOURCES` of \
             src/error.rs, so their stage literals are never audited and a free-form stage \
             could ship — add them:\n{}",
            missing.join("\n")
        );
        assert_eq!(
            scanned.len(),
            SOURCES.len(),
            "`SOURCES` lists {} files but only {} of them still construct a typed deferral — \
             drop the stale entries (listed: {:?}, live: {scanned:?})",
            SOURCES.len(),
            scanned.len(),
            SOURCES.iter().map(|(file, _)| *file).collect::<Vec<_>>()
        );
        println!(
            "NotImplemented audit: {} construction sites scanned, 1 definition site exempt",
            scanned.len()
        );
    }
}
