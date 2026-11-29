// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The NN-xTB parameter-class registry.
//!
//! A CLASS is one g-xTB parameter array that the network is allowed to shift,
//! together with everything the rest of the system needs to know about it: which
//! TSV array it names, whether it is per-atom or per-atom-shell, how the shift
//! applies, how far it may move, and which adjoint route its training gradient
//! takes.
//!
//! Everything else enumerates this table. The network's output head sizes itself
//! from it, the checkpoint serializes by it, the injection layer walks it, and
//! the training loop reads it to decide what it is optimizing. Adding a
//! parameter to the model is therefore a row here plus an application site — not
//! an edit in six places that a future reader has to discover by grepping.
//!
//! # Mechanisms
//!
//! The `mechanism` field is not documentation; it says what the training
//! gradient has to do, and the three answers are genuinely different:
//!
//!  * **A — Fock/classical level, basis-independent.** The parameter enters the
//!    energy through the Fock matrix or a classical term, and the basis
//!    functions do not depend on it. `∂E/∂p` at the converged density is then a
//!    plain Hellmann–Feynman expectation value: no orbital response, no Pulay
//!    term.
//!  * **B — basis-affecting.** The parameter changes `S`, `S̃` or `H0` through
//!    the q-vSZP contraction, so `∂E/∂p` needs the parameter-differentiated
//!    integral buffers AND a Pulay term `−Tr(W ∂S/∂p)`. Structurally the same
//!    shape as a geometry gradient, with `∂/∂R` replaced by `∂/∂p`.
//!  * **C — integral-operator parameter.** The parameter is inside an integral
//!    (a projector exponent), so it needs a new `∂(integral)/∂p` kernel; after
//!    that it rejoins mechanism A.
//!
//! All three mechanisms are INJECTED in v0.4.0 (each class's parameter lookup
//! is wired per-atom), and all three are TRAINABLE, because the training
//! gradient is a central difference of the fully re-converged SCF energy —
//! a total derivative that includes every basis and Pulay effect by
//! construction. The mechanism tag still matters for the FAST adjoint route:
//! only classes with a closed-form `∂E/∂p|_P` in
//! [`crate::nn::adjoint_analytic`] ([`NnParameterClass::analytic_adjoint`])
//! take it; the rest use the (exact, slower) full-SCF difference. A
//! mechanism-B class must NEVER be given a frozen-density fast path — the
//! basis moves with the parameter and the missing Pulay term would train the
//! loss downhill to the wrong parameters. Every mechanism-A class now has a
//! closed form: the last three (`hubbard`, `shell_hubbard`, `fock_cscale`)
//! reach the energy through the second-order `γ2`, third-order `τ`, MFX
//! exchange `γ` and BOCORR `κ` kernels, and design §11 (analytic NN parameter adjoints) closed them by
//! contracting the SAME `∂E/∂(kernel)` adjoints the geometry gradient uses
//! against `∂(kernel)/∂(parameter)` ([`crate::nn::kernel_hubbard`]).
//!
//! # Excluded
//!
//! Every DFT-D4S parameter is excluded by , including the
//! element reference tables and the `s6`/`s8`/`s9` globals. There is deliberately
//! no injection hook on the dispersion side at all, so the exclusion cannot be
//! defeated by adding a registry row.
//!
//! # GLOBAL classes, and what they cost
//!
//! The reference paper predicts three scopes of parameters (Methods, "Physics
//! module and connection"; Supplementary Table II): atom-wise, atom-wise
//! shell-resolved, and GLOBAL — one value per geometry, from a separate
//! three-layer head fed by the SUM-pooled final scalar features
//! `z = Σ_a z_a` and the total charge and spin multiplicity `(Q, M)`
//! (Eqs. 17, 21). This registry carries the
//! global scope too, as [`Layout::Global`]: the g-xTB counterparts of the
//! paper's shell-combination hopping scalings `k_ss, k_sp, k_pp, …`
//! (class `h0_kshell` on `pg_h0_kshell`) and of its global third-order shell
//! factors `K_l` in `Γ_{A,l} = K_l Γ_A` (class `tb3_kshell` on
//! `pg_tb3_kshell`).
//!
//! The cost is SIZE CONSISTENCY, stated rather than hidden: for two
//! non-interacting fragments `A` and `B` the pooled descriptor is
//! `z_A + z_B`, so the global parameter of `A + B` is neither `A`'s nor `B`'s
//! and `E(A+B) ≠ E(A) + E(B)` in general. The per-atom and per-atom-shell
//! classes stay additively separable by construction; only the global heads
//! give that up, exactly as in the paper. The global heads are INACTIVE (zero
//! output, baseline parameter) under a periodic cell — a sum over the unit
//! cell is not invariant under the choice of supercell — and whenever the
//! structure holds an element the model does not cover (the pooled descriptor
//! would include an atom the model has no basis for). The D4S globals
//! (`s6`, `s8`, `s9`, `a1`, `a2`) stay excluded by .

use std::sync::OnceLock;

use crate::error::{GxtbError, Result};

use super::bound::Parameterization;

/// How a class's shift vector is indexed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One value per ATOM. The underlying TSV array is per-element (`pa_*`,
    /// 103 entries); the shift resolves it per atom, which is the entire point
    /// — two carbons in different environments get different parameters.
    Atom,
    /// One value per (atom, shell). The underlying array is `ps_*` (412 = 103
    /// elements × 4 shells).
    AtomShell,
    /// `n` values for the WHOLE structure (paper Eqs. 9 and 21): a global
    /// parameter, predicted once per geometry from the pooled descriptor and
    /// `(Q, M)`. The underlying array is a `pg_*` table of `n` entries indexed
    /// by `shell0`, and the value of slot `k` applies to every shell with
    /// `shell0 == k` on every atom. See the module docs for what a global
    /// class costs.
    Global(usize),
}

impl Layout {
    /// Number of shift values this layout needs for a molecule.
    pub fn width(self, atom_count: usize, shells_per_atom: usize) -> usize {
        match self {
            Layout::Atom => atom_count,
            Layout::AtomShell => atom_count * shells_per_atom,
            Layout::Global(n) => n,
        }
    }

    /// Whether the class is one value per structure rather than per atom.
    pub fn is_global(self) -> bool {
        matches!(self, Layout::Global(_))
    }
}

/// Which adjoint route a class's training gradient takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mechanism {
    /// Hellmann–Feynman at the converged density.
    FockLevel,
    /// Needs parameter-differentiated integral buffers and a Pulay term.
    BasisAffecting,
    /// Needs a new `∂(integral)/∂p` kernel.
    IntegralOperator,
}

/// One shiftable parameter class.
#[derive(Clone, Copy, Debug)]
pub struct NnParameterClass {
    /// Stable identifier: the checkpoint key and the config key. Renaming one
    /// invalidates every checkpoint that used it, so these do not change.
    pub id: &'static str,
    /// The TSV array this class shifts.
    pub array: &'static str,
    /// Per-atom or per-(atom, shell) indexing.
    pub layout: Layout,
    /// Which adjoint route the training gradient takes.
    pub mechanism: Mechanism,
    /// Additive or multiplicative application of the bounded shift.
    pub parameterization: Parameterization,
    /// The bound `s`. Additive classes: the parameter's own physical units.
    /// Multiplicative classes: a dimensionless log-space bound, so `0.15` is
    /// about ±16%. See [`super::bound`].
    pub bound: f64,
    /// Why this bound, in physical terms. A bound table without reasons is a
    /// table nobody can revise safely.
    pub bound_rationale: &'static str,
    /// Whether the class's parameter lookup is wired for per-atom injection.
    /// A `false` class is declared (so the registry maps the intended model)
    /// and refused at injection rather than silently ignored.
    pub implemented: bool,
    /// Whether [`crate::nn::adjoint_analytic`] has a CLOSED-FORM `∂E/∂p|_P`
    /// for this class. Kept in step with that module's `ANALYTIC_CLASSES` by a
    /// test, so the flag cannot claim a route that does not exist; everything
    /// else takes the exact full-SCF finite difference of [`super::adjoint`].
    pub analytic_adjoint: bool,
}

/// The registry.
///
/// Mechanism A only in v0.4.0. The bounds are set from what the parameter
/// physically is, not from a uniform fraction: a uniform relative bound is too
/// permissive on large parameters and, on parameters whose sign is fixed by the
/// physics, permits a sign flip.
pub const NN_PARAMETER_CLASSES: &[NnParameterClass] = &[
    NnParameterClass {
        id: "h0_selfenergy",
        array: "ps_h0_selfenergy",
        layout: Layout::AtomShell,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Additive,
        // Shell self-energies are orbital energies in Hartree; ±0.02 Eh is
        // about ±0.5 eV, the scale on which level positions are genuinely
        // uncertain between parameterizations.
        bound: 0.02,
        bound_rationale: "shell level, ±0.02 Eh ≈ ±0.5 eV",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "h0_selfenergy_cn",
        array: "ps_h0_selfenergy_cn",
        layout: Layout::AtomShell,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Additive,
        bound: 0.02,
        bound_rationale: "CN slope of the shell level, same units as the level itself",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "hubbard",
        array: "pa_hubbard_parameter",
        layout: Layout::Atom,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Multiplicative,
        // MUST stay positive: a negative Hubbard parameter destroys the SCC
        // energy's convexity, and the SCF then converges to a charge-separated
        // solution that looks like a result.
        bound: 0.15,
        bound_rationale: "atomic hardness, ±16% in log space; positivity is structural",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "shell_hubbard",
        array: "ps_tb2_shell_hubbard",
        layout: Layout::AtomShell,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Multiplicative,
        bound: 0.15,
        bound_rationale: "per-shell hardness scale, ±16% in log space",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "hubbard_derivs",
        array: "pa_tb3_hubbard_derivs",
        layout: Layout::Atom,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Additive,
        // Third-order derivative; its SIGN is not fixed by the physics, so the
        // additive form is correct here even though `hubbard` is multiplicative.
        bound: 0.05,
        bound_rationale: "third-order hardness derivative; sign is not fixed, so additive",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "repulsion_alpha",
        array: "pa_rep_alpha",
        layout: Layout::Atom,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Multiplicative,
        // MUST stay positive: α ≤ 0 turns the repulsive wall into an attractive
        // one and atoms collapse onto each other.
        bound: 0.15,
        bound_rationale: "repulsion exponent, ±16%; positivity is structural",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "repulsion_zeff",
        array: "pa_rep_zeff",
        layout: Layout::Atom,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Multiplicative,
        bound: 0.10,
        bound_rationale: "effective nuclear charge in the repulsion, ±10%",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "increment",
        array: "pa_increment",
        layout: Layout::Atom,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Additive,
        bound: 0.02,
        bound_rationale: "atomic energy increment in Eh; a pure per-atom offset",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "fock_cscale",
        array: "pa_fock_cscale",
        layout: Layout::Atom,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Multiplicative,
        bound: 0.10,
        bound_rationale: "exchange charge-scaling, ±10%",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "aes_dipole_scale",
        array: "pa_aes_dip_scale",
        layout: Layout::Atom,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Additive,
        bound: 0.05,
        bound_rationale: "anisotropic-electrostatics dipole scale; sign is not fixed",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "spin_scale",
        array: "pa_wll_scale",
        layout: Layout::Atom,
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Additive,
        bound: 0.05,
        bound_rationale: "spin-coupling scale; open-shell only, zero effect on closed shells",
        implemented: true,
        analytic_adjoint: true,
    },
    // --- GLOBAL classes (paper Eqs. 9 and 21, Supplementary Table II): one
    // value per structure, from the pooled descriptor and (Q, M) -----------
    NnParameterClass {
        id: "h0_kshell",
        array: "pg_h0_kshell",
        layout: Layout::Global(4),
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Multiplicative,
        // The paper's shell-combination hopping scalings `k_ss, k_sp, k_pp, …`.
        // g-xTB's l-pair factor is the mean of two per-shell values
        // (`formula::h0::wolfsberg_pair`, ×1.5 for d–f), so the per-shell
        // entry is what the network moves; the off-diagonal H0 is LINEAR in
        // it and the basis does not read it (mechanism A).
        bound: 0.10,
        bound_rationale: "global H0 shell-pair (Wolfsberg) factor, ±10% in log space; \
                          positivity is structural",
        implemented: true,
        analytic_adjoint: true,
    },
    NnParameterClass {
        id: "tb3_kshell",
        array: "pg_tb3_kshell",
        layout: Layout::Global(4),
        mechanism: Mechanism::FockLevel,
        parameterization: Parameterization::Multiplicative,
        // The paper's global `K_l` of `Γ_{A,l} = K_l Γ_A` (its `K_s, K_p, K_d`):
        // g-xTB's third-order shell parameter is `γ3_s = Γ_A · k_{shell0(s)}`,
        // and the third-order energy is linear in `γ3`.
        bound: 0.10,
        bound_rationale: "global third-order shell factor K_l of γ3 = Γ_A·K_l, ±10% in log space",
        implemented: true,
        analytic_adjoint: true,
    },
    // --- mechanism B/C: injected per-atom; TRAINED only through the
    // full-SCF finite difference (no frozen-density shortcut exists for a
    // basis-affecting parameter) ------------------------------------------
    NnParameterClass {
        id: "qvszp_exponent_scale",
        array: "ps_h0_qvszp_exp_scal",
        layout: Layout::AtomShell,
        mechanism: Mechanism::BasisAffecting,
        parameterization: Parameterization::Multiplicative,
        bound: 0.10,
        bound_rationale: "basis exponent scale, ±10%; positivity is structural",
        implemented: true,
        analytic_adjoint: false,
    },
    NnParameterClass {
        id: "cn_covalent_radius",
        array: "pa_cn_rcov",
        layout: Layout::Atom,
        mechanism: Mechanism::BasisAffecting,
        parameterization: Parameterization::Multiplicative,
        bound: 0.08,
        bound_rationale: "covalent radius driving CN, ±8%; positivity is structural",
        implemented: true,
        analytic_adjoint: false,
    },
    NnParameterClass {
        id: "eeqbc_chi",
        array: "eeqbc_chi",
        layout: Layout::Atom,
        mechanism: Mechanism::BasisAffecting,
        parameterization: Parameterization::Additive,
        bound: 0.05,
        bound_rationale: "EEQ-BC electronegativity; feeds the basis charges, so mechanism B",
        implemented: true,
        analytic_adjoint: false,
    },
    NnParameterClass {
        id: "acp_projector_exponent",
        array: "ps_acp_exp",
        layout: Layout::Atom,
        mechanism: Mechanism::IntegralOperator,
        parameterization: Parameterization::Multiplicative,
        bound: 0.10,
        bound_rationale: "ACP Gaussian projector exponent, ±10%; positivity is structural",
        implemented: true,
        analytic_adjoint: false,
    },
];

/// The class table this PROCESS is using: the shipped one, unless a run
/// installed bound overrides at start-up.
///
/// Every consumer in the crate reaches a class through [`class`] or
/// [`implemented_classes`] and reads `entry.bound` off what it gets back, so
/// routing both of them through here is what makes a configured bound reach
/// the parameter lookups AND every design §11 adjoint at once. An override
/// applied at the lookup sites alone would leave the adjoints differentiating
/// a `tanh` of a different width than the energy used — a gradient that is
/// wrong by a constant factor per class, which does not stop training.
static ACTIVE_CLASSES: OnceLock<Vec<NnParameterClass>> = OnceLock::new();

fn active_classes() -> &'static [NnParameterClass] {
    ACTIVE_CLASSES
        .get()
        .map_or(NN_PARAMETER_CLASSES, |table| table.as_slice())
}

/// One configured bound override, for the start-up echo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundOverride {
    /// Class id.
    pub id: &'static str,
    /// The registry's shipped bound.
    pub default: f64,
    /// The bound the run asked for.
    pub configured: f64,
}

/// Build a class table with `overrides` applied, without touching the process.
///
/// Pure, so the validation can be tested without poisoning a test binary's
/// global state.
///
/// # Errors
/// An unknown class id; a bound that is not finite and strictly positive (a
/// zero bound silently disables the class while it still consumes a network
/// head, and a negative one is not a width).
pub fn table_with_bound_overrides(
    overrides: &[(String, f64)],
) -> Result<(Vec<NnParameterClass>, Vec<BoundOverride>)> {
    let mut table: Vec<NnParameterClass> = NN_PARAMETER_CLASSES.to_vec();
    let mut echo = Vec::with_capacity(overrides.len());
    for (id, bound) in overrides {
        let entry = class(id)?;
        if !(*bound > 0.0) || !bound.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "[train.bounds] {id} = {bound}: a bound is the half-width `s` of \
                 B(x) = s*tanh(c*x/s) and must be finite and strictly positive. Zero would \
                 disable the class while its network head kept consuming parameters"
            )));
        }
        let slot = table
            .iter_mut()
            .find(|candidate| candidate.id == entry.id)
            .expect("the id resolved above");
        echo.push(BoundOverride {
            id: entry.id,
            default: slot.bound,
            configured: *bound,
        });
        slot.bound = *bound;
    }
    Ok((table, echo))
}

/// Install bound overrides for the rest of this process.
///
/// # The trade-off, stated
///
/// Widening a bound lets the network move a parameter further from the shipped
/// value. It does NOT make the map less smooth — `B` is `C^∞` at every width —
/// but it does two things worth knowing about: the same raw output `x` now
/// produces a proportionally larger shift (`B'(0) = c` regardless of `s`, so
/// the head has to travel further to saturate), and the physical guard the
/// shipped bound encodes is weakened. `hubbard`'s `0.15` is "±16% in log
/// space, positivity is structural"; at `1.5` the hardness may move by a factor
/// of four and the SCC energy's convexity is no longer something the bound
/// protects. The rationale of every shipped bound is in
/// [`NnParameterClass::bound_rationale`] and the start-up echo prints both
/// numbers.
///
/// # Errors
/// Whatever [`table_with_bound_overrides`] refuses, plus a second call: the
/// table is read by every adjoint through a `&'static`, so changing it
/// mid-process would leave objects built under the old bounds in flight.
pub fn install_bound_overrides(overrides: &[(String, f64)]) -> Result<Vec<BoundOverride>> {
    let (table, echo) = table_with_bound_overrides(overrides)?;
    if echo.is_empty() {
        return Ok(echo);
    }
    ACTIVE_CLASSES.set(table).map_err(|_| {
        GxtbError::InvalidInput(
            "NN parameter bound overrides are installed once per process, before any \
             calculation; a second install would leave shifts and adjoints built under two \
             different tables in flight"
                .to_string(),
        )
    })?;
    Ok(echo)
}

/// Look a class up by id.
pub fn class(id: &str) -> Result<&'static NnParameterClass> {
    active_classes()
        .iter()
        .find(|entry| entry.id == id)
        .ok_or_else(|| {
            let known: Vec<&str> = active_classes().iter().map(|c| c.id).collect();
            GxtbError::InvalidInput(format!(
                "unknown NN parameter class '{id}'; known classes are {}",
                known.join(", ")
            ))
        })
}

/// The classes v0.4.0 can actually apply, in registry order.
pub fn implemented_classes() -> impl Iterator<Item = &'static NnParameterClass> {
    active_classes().iter().filter(|entry| entry.implemented)
}

/// The DFT-D4S arrays that are excluded from injection by the user's
/// instruction.
///
/// Kept as an explicit list so the exclusion is testable: a registry row naming
/// any of these is a build-time failure, not a review oversight.
pub const EXCLUDED_ARRAY_PREFIXES: &[&str] = &["d4srev_", "dispersion_", "pa_d4_", "pg_d4_"];

#[cfg(test)]
mod tests {
    use super::*;

    /// Class ids and arrays are unique.
    ///
    /// Two rows shifting the same array would both write it, and the second
    /// would win — silently halving the model's expressiveness while the
    /// checkpoint still reported both heads.
    #[test]
    fn class_ids_and_arrays_are_unique() {
        let mut ids: Vec<&str> = NN_PARAMETER_CLASSES.iter().map(|c| c.id).collect();
        let count = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), count, "duplicate class id in the registry");

        let mut arrays: Vec<&str> = NN_PARAMETER_CLASSES.iter().map(|c| c.array).collect();
        arrays.sort_unstable();
        arrays.dedup();
        assert_eq!(
            arrays.len(),
            count,
            "two classes shift the same array; the second would silently overwrite the first"
        );
    }

    /// No D4S parameter may be reachable through the registry.
    ///
    /// The exclusion was a direct instruction, and it is the kind that gets
    /// undone by someone adding a plausible-looking row months later. Checking
    /// the prefix list makes that a failing build.
    #[test]
    fn no_dispersion_parameter_is_injectable() {
        for entry in NN_PARAMETER_CLASSES {
            for prefix in EXCLUDED_ARRAY_PREFIXES {
                assert!(
                    !entry.array.starts_with(prefix),
                    "class '{}' shifts '{}', which is a DFT-D4S parameter — the D4S set is \
                     excluded from NN injection",
                    entry.id,
                    entry.array
                );
            }
        }
    }

    /// Every parameter whose sign is fixed by the physics uses the
    /// multiplicative form.
    ///
    /// The additive form can cross zero whenever the bound exceeds the
    /// baseline, and a Hubbard `η ≤ 0` or a repulsion `α ≤ 0` produces a
    /// converged calculation with an unphysical answer rather than an error.
    /// This test names them explicitly instead of inferring, because the
    /// registry cannot know which parameters are sign-constrained.
    #[test]
    fn sign_constrained_classes_are_multiplicative() {
        const MUST_BE_POSITIVE: &[&str] = &[
            "hubbard",
            "shell_hubbard",
            "repulsion_alpha",
            "repulsion_zeff",
            "fock_cscale",
            "qvszp_exponent_scale",
            "cn_covalent_radius",
            "acp_projector_exponent",
            "h0_kshell",
            "tb3_kshell",
        ];
        for id in MUST_BE_POSITIVE {
            let entry = class(id).expect("registered");
            assert_eq!(
                entry.parameterization,
                Parameterization::Multiplicative,
                "class '{id}' must stay positive, so it must use the multiplicative \
                 parameterization; the additive form can cross zero"
            );
        }
    }

    /// Every class carries a positive bound and a rationale.
    ///
    /// A zero bound would disable the class while it still consumed a network
    /// head, and an unexplained bound is one nobody can revise.
    #[test]
    fn every_class_has_a_usable_bound_and_a_reason() {
        for entry in NN_PARAMETER_CLASSES {
            assert!(
                entry.bound > 0.0 && entry.bound.is_finite(),
                "class '{}' has bound {}, which disables it",
                entry.id,
                entry.bound
            );
            assert!(
                entry.bound_rationale.len() > 10,
                "class '{}' has no usable rationale for its bound",
                entry.id
            );
        }
    }

    /// The analytic-adjoint flag says exactly what
    /// [`crate::nn::adjoint_analytic`] actually implements — no more, no less.
    ///
    /// This used to be a hand-written list (`["increment"]`), which was the
    /// right guard while the closed form was one line of arithmetic. Since
    /// design §11 (analytic NN parameter adjoints) the flag has a REAL definition — "this class has a
    /// closed-form `∂E/∂p` in `adjoint_analytic`" — so the test asserts against
    /// the implementation's own list rather than a second copy of it. A class
    /// added to `ANALYTIC_CLASSES` without its registry row (or the reverse) is
    /// a failing build, and the row can no longer claim a route that does not
    /// exist.
    ///
    /// The mechanism check stays: granting the flag to a basis-affecting class
    /// would drop the Pulay term `−Tr(W ∂S/∂p)` outright, and the loss would
    /// still descend — to the wrong parameters, which no loss curve shows.
    #[test]
    fn the_analytic_adjoint_flag_matches_the_implemented_closed_forms() {
        use crate::nn::adjoint_analytic::ANALYTIC_CLASSES;
        for entry in NN_PARAMETER_CLASSES {
            let allowed = ANALYTIC_CLASSES.contains(&entry.id);
            assert_eq!(
                entry.analytic_adjoint, allowed,
                "class '{}': analytic_adjoint = {}, but adjoint_analytic's closed-form set is \
                 {ANALYTIC_CLASSES:?}",
                entry.id, entry.analytic_adjoint
            );
            if entry.analytic_adjoint {
                assert_eq!(
                    entry.mechanism,
                    Mechanism::FockLevel,
                    "a closed-form adjoint on a basis-affecting class would be missing its \
                     Pulay term"
                );
            }
        }
        // design §11 (analytic NN parameter adjoints)'s completion condition, stated as a property rather
        // than as a list: EVERY mechanism-A class has a closed form, and no
        // mechanism-B or -C class has one. Written this way so a future
        // mechanism-A row added without an `adjoint_analytic` chain fails here
        // instead of quietly falling back to `2·slots` SCF solves per step.
        for entry in NN_PARAMETER_CLASSES {
            if !entry.implemented {
                continue;
            }
            assert_eq!(
                entry.analytic_adjoint,
                entry.mechanism == Mechanism::FockLevel,
                "class '{}' is mechanism {:?} but analytic_adjoint = {}; every Fock-level class \
                 has a closed form since analytic NN parameter adjoints, and no basis-affecting class may have one",
                entry.id,
                entry.mechanism,
                entry.analytic_adjoint
            );
        }
        // The three classes analytic NN parameter adjoints closed last, named rather than merely
        // covered by the property above: they are the ones whose chain goes
        // through a KERNEL (`nn::kernel_hubbard`) instead of a matrix element.
        for id in ["hubbard", "shell_hubbard", "fock_cscale"] {
            let entry = class(id).expect("registered");
            assert_eq!(entry.mechanism, Mechanism::FockLevel);
            assert!(
                entry.analytic_adjoint,
                "class '{id}' lost the closed-form adjoint design §11 (analytic NN parameter adjoints) gave it"
            );
        }
        assert!(
            implemented_classes().count() >= 14,
            "the implemented set has shrunk; every registered class is wired in v0.4.0"
        );
    }

    /// Every registered array must exist in the shipped parameter set.
    ///
    /// A typo in an array name would otherwise surface as a class that silently
    /// shifts nothing — the network would allocate a head for it, the optimizer
    /// would update it, and the energy would never move.
    #[test]
    fn every_registered_array_exists_in_the_parameter_set() {
        let store = crate::parameters::ParameterStore::from_path("data/parameters")
            .expect("shipped parameters");
        for entry in NN_PARAMETER_CLASSES {
            let array = store.get(entry.array).unwrap_or_else(|_| {
                panic!(
                    "class '{}' names array '{}', which is not in data/parameters",
                    entry.id, entry.array
                )
            });
            let length = array.len();
            match entry.layout {
                Layout::Atom => assert!(
                    length >= 100,
                    "class '{}' declares a per-atom layout but '{}' has {length} entries, \
                     which is not a per-element table",
                    entry.id,
                    entry.array
                ),
                Layout::AtomShell => assert!(
                    length >= 400,
                    "class '{}' declares a per-atom-shell layout but '{}' has {length} \
                     entries, which is not a per-element-shell table",
                    entry.id,
                    entry.array
                ),
                Layout::Global(n) => assert_eq!(
                    length, n,
                    "class '{}' declares a global layout of {n} slots but '{}' has {length} \
                     entries",
                    entry.id, entry.array
                ),
            }
        }
    }
}
