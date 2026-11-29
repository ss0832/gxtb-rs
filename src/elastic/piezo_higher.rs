// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Higher-order piezoelectricity (design §13 row "piezoelectric e /
//! electrostriction"): the two third derivatives that sit above the proper
//! first-order tensor `e` of [`super::piezo`].
//!
//! ```text
//!   (F, ε, ε):  ∂e_{α,I}/∂v_J  = −(1/V₀) ∂³E/∂F_α ∂v_I ∂v_J              (H.1)
//!   (F, F, ε):  ∂e^{proper}_{α,I}/∂F_β = M_{αβ,I} + χ_{αβ} tr(ε^I) − (ε^I χ)_{αβ}   (H.2)
//! ```
//!
//! The field derivative uses the strain derivative of the Cartesian
//! susceptibility from [`crate::dfpt::electrostriction`]. At fixed
//! Cartesian field, the material-frame polarization under deformation
//! `L = I + v_I ε^I` is `det(L) L⁻¹ P(L,F)`. Differentiating its field
//! derivative gives (H.2), with `χ = (ε∞ − I)/(4π)` and
//! `M_{αβ,I} = ∂χ_{αβ}/∂v_I`. The volume and vector-transport terms
//! follow from the derivatives of the determinant and of the inverse.
//! See [Vanderbilt (2000)](https://doi.org/10.1016/S0022-3697(99)00273-5).
//!
//! The electrostriction module's cell-polarizability convention gives
//! `M_{αβ,I} + χ_{αβ} tr(ε^I)`. Subtract the transported polarization
//! leg before reporting the proper field derivative:
//!
//! ```text
//!   ∂e^{proper}_{α,I}/∂F_β = (1/V₀) ∂α^cell_{αβ}/∂v_I − (ε^I χ)_{αβ}.       (H.3)
//! ```
//!
//! [`PiezoFieldDerivative::convention_residual`] measures reconstruction
//! from the reported susceptibility derivative and the two geometric terms.
//! The field leg inherits the electrostriction provenance.
//!
//! # (H.1): two genuinely independent assemblies, and a Maxwell relation
//!
//! `∂e/∂v_J` is a central difference of the ANALYTIC-in-everything-else `e`
//! over the Voigt direction `J`, Richardson-arbitrated per component on the
//! design §15(b) window `[3.5, 4.5]` through the one classifier
//! `dfpt::electrostriction::classify_step_halving` (named rather than linked:
//! it is `pub(crate)`). Two things make
//! it more than a difference:
//!
//! * **Two routes at every corner.** [`super::piezo`] computes the proper
//!   tensor directly (19.6) AND as `improper − convective` (19.3), and
//!   already measures their first-order deviation. Differencing BOTH gives
//!   two independent assemblies of (H.1); [`PiezoStrainDerivative::route_deviation`]
//!   is their disagreement at the new order. They are NOT bit-identical and
//!   are not asserted to be: the two routes sum different products (a phase
//!   derivative against a Cartesian polarization times a strain matrix), so
//!   the floating-point orderings differ and the agreement is the physics, not
//!   the arithmetic.
//! * **A Maxwell relation — on the RIGHT object, which is not `∂e/∂v`.** The
//!   naive statement `∂e_{α,I}/∂v_J = ∂e_{α,J}/∂v_I` is FALSE, and this
//!   module measured it failing by 31 % before the algebra was redone. The
//!   symmetric object is the mixed third derivative of the energy, and `e`
//!   is not it: `e` carries a `1/V` that is re-evaluated at every corner.
//!   With `V e_{α,I} = −∂²E/∂F_α∂v_I`,
//!
//!   ```text
//!     ∂(V e_{α,I})/∂v_J = −∂³E/∂F_α∂v_I∂v_J  is symmetric in I ↔ J,
//!     ∂V/∂v_J = V tr(ε^{(J)}) ,   so
//!     s_{α,IJ} := ∂e_{α,I}/∂v_J + e_{α,I} tr(ε^{(J)})                   (H.4)
//!   ```
//!
//!   is what must satisfy `s_{α,IJ} = s_{α,JI}`, and
//!   [`PiezoStrainDerivative::maxwell_residual`] is measured on `s` (which
//!   [`PiezoStrainDerivative::symmetric`] reports) and NEVER on the raw
//!   `∂e/∂v`. The two orderings are still assembled from DIFFERENT geometries
//!   — the first differences the `I` column over `J`, the second the `J`
//!   column over `I` — so the residual is physics, not arithmetic, and it is
//!   reported against the scale it sits on. **Only normal (commuting) strain
//!   pairs are compared:** for two shears the affine parameterizations do not
//!   commute, `(1+ε_I)(1+ε_J) ≠ (1+ε_J)(1+ε_I)`, and the second-order
//!   frame-composition term is not part of (H.4).
//!
//! # Clamped and relaxed ion are REPORTED SEPARATELY
//!
//! The relaxed-ion value is the measurable one; the clamped-ion value is what
//! a calculation that forgets the internal relaxation returns. They are never
//! added, never averaged, and never reported under one name. The relaxed-ion
//! route additionally RELAXES THE POSITIONS AT FIXED CELL at every strained
//! corner before the tensor is taken there, through the same
//! `elastic::relax_positions` the relaxed-ion elastic constants use (named
//! rather than linked: it is `pub(crate)`) — because
//! `∂u/∂v = −Φ⁺Λ` is an equilibrium identity and a strained corner is not at
//! equilibrium until it has been relaxed. That is what the relaxed-ion
//! derivative MEANS, and it is also most of the cost.
//!
//! # Conventions, stated because each one is a way to be wrong
//!
//! * **Strain**: the affine `A → A(1+ε)ᵀ` with FRACTIONAL coordinates fixed
//!   ([`super::strained_molecule`]), the same deformation `C`, `Λ`, `e` and
//!   the electrostriction tensor use.
//! * **Voigt**: `CONV-VOIGT` ([`StrainBasis`]) — the ENGINEERING factor of two
//!   on the shear columns `yz`, `xz`, `xy`, seeded from the crate's single
//!   amplitude registry so a second hand-written map cannot introduce a
//!   factor of two here.
//! * **Which dielectric function**: `ε∞`, the CLAMPED-ION high-frequency
//!   tensor — never `ε⁰`. (H.2) inherits that from the electrostriction
//!   module and echoes it.
//! * **Clamped vs relaxed ion**: separate fields, separate labels, never
//!   summed.
//! * **Proper vs improper**: `e` and its derivatives here are the PROPER
//!   (current-defined) tensor; the improper one is carried beside it as the
//!   second route, not as an alternative answer.
//! * **Units**: `∂e/∂v` in `e/bohr²` per unit Voigt amplitude (the amplitude
//!   is dimensionless, so this is the unit of `e` itself); `∂e/∂F` in
//!   `e/bohr²` per `Eh/(e·bohr)` of field.

use crate::calculator::GxtbCalculator;
use crate::dfpt::electrostriction::{
    ColumnDifference, DifferenceStatus, Electrostriction, VOIGT_NAMES, classify_step_halving,
};
use crate::error::{GxtbError, Result};
use crate::features::ReportLog;
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;
use crate::response::strain_frame::StrainBasis;

use super::piezo::{PiezoOptions, PiezoelectricTensor, piezoelectric_tensor};
use super::{ElasticOptions, relax_positions, strained_molecule, voigt_strain_in};

/// Which assembly [`piezo_strain_derivative`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HighOrderPiezoRoute {
    /// The production route: central differences of the proper tensor `e`
    /// over the Voigt direction, arbitrated per component.
    #[default]
    StrainDifferences,
    /// The `2n+1` assembly of the `(F, ε, ε)` tuple — a TYPED REFUSAL
    /// ([`analytic_route_refusal`]) naming what is missing, never a silent
    /// fall-back.
    Analytic,
}

impl HighOrderPiezoRoute {
    /// The flag/keyword spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StrainDifferences => "strain-differences",
            Self::Analytic => "analytic",
        }
    }

    /// Parse the surface spelling.
    ///
    /// # Errors
    /// Any other word, named.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "strain-differences" => Ok(Self::StrainDifferences),
            "analytic" => Ok(Self::Analytic),
            other => Err(GxtbError::InvalidInput(format!(
                "invalid higher-order piezoelectric route '{other}' (expected \
                 strain-differences or analytic)"
            ))),
        }
    }
}

/// The analytic `(F, ε, ε)` assembly does not exist, and this names what is
/// missing rather than falling back to the difference route.
///
/// It is blocked by the SAME obstruction as the analytic electrostriction
/// ([`crate::dfpt::electrostriction::analytic_route_refusal`]) plus one more:
/// the tuple carries TWO strain slots, so beyond the periodic field leg it
/// needs the second-order strain response `U^{(εε)}` that design §13's row
/// lists for the `(ε,ε,F,F)` entry — the same object
/// `response::quartic_force::strain_slot_refusal` names as absent at fourth
/// order.
pub fn analytic_route_refusal() -> GxtbError {
    GxtbError::NotImplemented {
        feature: "the ANALYTIC (F, eps, eps) assembly of d e / d eps. It is blocked twice \
                  over: (i) by the periodic field leg, exactly as the analytic \
                  electrostriction is -- the analytic field slot is molecular-only because \
                  under PBC the uniform field is a d/dk perturbation, while the strain slot \
                  requires a cell; and (ii) by the SECOND strain slot, which needs the mixed \
                  second-order strain response U^(eps eps) and the second-order frozen strain \
                  objects F^(eps_I eps_J)_frozen and S^(eps_I eps_J) that \
                  response::quartic_force::strain_slot_refusal already names as absent (the \
                  frozen-kernel Jet builds them for CARTESIAN directions only). Use \
                  --piezo-higher-route strain-differences, which differences the PROPER \
                  piezoelectric tensor and is labelled FiniteDifference"
            .to_string(),
        stage: "analytic higher-order piezoelectricity (design §7 strain at third order with a field slot; the periodic field \
                leg is the periodic electric-field response)"
            .to_string(),
    }
}

/// Options of [`piezo_strain_derivative`].
#[derive(Clone, Debug)]
pub struct PiezoHigherOptions {
    /// Which assembly to run.
    pub route: HighOrderPiezoRoute,
    /// The BvK torus every Berry string runs on — held FIXED across every
    /// corner, because the reduced k points do not move under strain.
    pub replication: [usize; 3],
    /// The strain step INSIDE each piezoelectric tensor (the first-order
    /// difference of the reduced phase). Default `1e-3`, the `PiezoOptions`
    /// default.
    pub inner_step: f64,
    /// The COARSEST OUTER strain amplitude, differentiated. The arbitration
    /// also evaluates `h/2` and `h/4`, so one direction costs SIX
    /// piezoelectric tensors.
    ///
    /// **Default `6.4e-2`, which is an order of magnitude COARSER than every
    /// other strain step in this crate, and the reason is measured.** This
    /// stencil differences a quantity that is ITSELF a central difference, so
    /// `e` carries a numerical floor (about `1e-8` in `e/bohr²` on the LiH
    /// chain) that the outer difference divides by `2h`. Sweeping both steps
    /// on that fixture (`tests/electrostriction_cost_probe.rs`,
    /// `which_side_the_piezo_strain_rejection_belongs_to`) gives, for
    /// `∂e_x/∂v_xx` at `inner = 1e-3`:
    ///
    /// ```text
    ///   outer 8.0e-3   ratio −0.4463   UNARBITRATED
    ///   outer 1.6e-2   ratio −1.9099   UNARBITRATED
    ///   outer 3.2e-2   ratio +5.4339   UNARBITRATED
    ///   outer 6.4e-2   ratio +3.7700   ARBITRATED, value −2.0494e-4
    /// ```
    ///
    /// The ratio degrades as `h` SHRINKS, which is the signature of a noise
    /// floor reached from above and not of a kink: at `inner = 4e-3` the same
    /// sweep arbitrates at `outer 6.4e-2` with ratio `+3.9808` and value
    /// `−2.0509e-4`, agreeing with the `inner = 1e-3` value to `7e-4`
    /// relative across a fourfold change of the inner step. So the rejection
    /// at small `h` belongs to the OUTER stencil's step, not to the inner
    /// tensor and not to a discontinuity.
    pub outer_step: f64,
    /// `CONV-VOIGT`, shared with `C`, `Λ`, `e` and the electrostriction
    /// tensor.
    pub basis: StrainBasis,
    /// Which Voigt columns `I` of `e` to carry (the inner probe set).
    pub columns: [bool; 6],
    /// Which Voigt directions `J` to differentiate along (the outer probe
    /// set). A direction left out costs nothing and stays zero.
    pub directions: [bool; 6],
    /// Also compute the RELAXED-ION derivative. Each corner is first relaxed
    /// at FIXED CELL (module docs), which is most of the cost.
    pub relax_ions: bool,
    /// The relative floor below which a component's step-halving increment
    /// counts as CONVERGED rather than unarbitrated. Default `1e-5`, the
    /// electrostriction default, since it is the same classifier.
    pub resolution_floor: f64,
    /// Thresholds of the fixed-cell relaxation at each corner (relaxed-ion
    /// route only).
    pub relax: ElasticOptions,
    /// The `PiezoOptions` every corner is evaluated with; its `replication`,
    /// `strain_step`, `basis`, `columns` and `relax_ions` are OVERRIDDEN by
    /// the fields above so the corners cannot disagree with the driver.
    pub piezo: PiezoOptions,
}

impl Default for PiezoHigherOptions {
    fn default() -> Self {
        Self {
            route: HighOrderPiezoRoute::StrainDifferences,
            replication: [3, 1, 1],
            inner_step: 1.0e-3,
            outer_step: 6.4e-2,
            basis: StrainBasis::Engineering,
            columns: [true; 6],
            directions: [true; 6],
            relax_ions: false,
            resolution_floor: 1.0e-5,
            relax: ElasticOptions::default(),
            piezo: PiezoOptions::default(),
        }
    }
}

/// Proper `∂e/∂F` with respect to a Cartesian electric field.
#[derive(Clone, Debug)]
pub struct PiezoFieldDerivative {
    /// `∂e_{α,I}/∂F_β` in `e/bohr²` per unit field, indexed `[α][β][I]`.
    pub tensor: [[[f64; 6]; 3]; 3],
    /// `M_{αβ,I} = (1/4π) ∂ε∞_{αβ}/∂v_I` as the electrostriction route
    /// reported it, carried so the two can be read side by side.
    pub electrostriction_voigt: [[[f64; 6]; 3]; 3],
    /// The trace term of (H.3), `χ_{αβ} tr(ε^{(I)})`, rebuilt here from the
    /// reported `ε∞` and the Voigt amplitude map.
    pub volume_term: [[[f64; 6]; 3]; 3],
    /// The signed polarization transport correction `−ε^I χ`.
    pub transport_term: [[[f64; 6]; 3]; 3],
    /// Maximum difference between the reported result and the sum of the
    /// electrostriction, volume and polarization transport terms.
    pub convention_residual: f64,
    /// `ε∞` of the unstrained cell used for both geometric terms.
    pub reference_epsilon: [[f64; 3]; 3],
    /// Which Voigt columns the electrostriction route actually probed.
    pub probed: [bool; 6],
    /// The provenance the electrostriction tensor carried.
    pub provenance: Provenance,
}

/// The relaxed-ion half of [`PiezoStrainDerivative`], reported SEPARATELY.
#[derive(Clone, Debug)]
pub struct RelaxedPiezoStrainDerivative {
    /// `∂e^rel_{α,I}/∂v_J`, `[α][I][J]`.
    pub tensor: [[[f64; 6]; 6]; 3],
    /// The step-halving record behind every entry.
    pub differences: [[[Option<ColumnDifference>; 6]; 6]; 3],
    /// `max |s^rel_{α,IJ} − s^rel_{α,JI}|` over the commuting pairs (H.4),
    /// measured.
    pub maxwell_residual: f64,
    /// Largest `|∂e^rel/∂v|` over the probed entries — the scale the residual
    /// sits on.
    pub max_abs: f64,
    /// How many corners were relaxed at fixed cell before their tensor was
    /// taken.
    pub relaxed_corners: usize,
    /// `max |r_relaxed − r_strained|` over those corners, bohr — the number
    /// that says whether the internal relaxation mattered at all. A value at
    /// round-off means the clamped and relaxed derivatives describe the same
    /// geometry and their difference is not evidence of internal strain.
    pub worst_relaxation_displacement: f64,
}

/// `∂e/∂v` and `∂e/∂F` of one primitive cell.
#[derive(Clone, Debug)]
pub struct PiezoStrainDerivative {
    /// `∂e^clamped_{α,I}/∂v_J` in `e/bohr²`, indexed `[α][I][J]`.
    pub clamped: [[[f64; 6]; 6]; 3],
    /// The SECOND assembly of the same object: the strain derivative of
    /// `improper − convective` (19.3) rather than of the proper tensor
    /// (19.6).
    pub improper_route: [[[f64; 6]; 6]; 3],
    /// `max |clamped − improper_route|` — the two assemblies' disagreement at
    /// this order. NOT asserted bitwise: they sum different products in
    /// different orders (module docs).
    pub route_deviation: f64,
    /// `s_{α,IJ} = ∂e_{α,I}/∂v_J + e_{α,I} tr(ε^{(J)})` — the object that is
    /// actually symmetric in `I ↔ J` (H.4). The raw `∂e/∂v` is NOT, because
    /// `e` carries a `1/V` re-evaluated at every corner.
    pub symmetric: [[[f64; 6]; 6]; 3],
    /// `max |s_{α,IJ} − s_{α,JI}|` over the COMMUTING (normal-strain) pairs:
    /// the Maxwell relation of (H.4), MEASURED on independently assembled
    /// orderings and never imposed by symmetrizing.
    pub maxwell_residual: f64,
    /// The same residual on the RAW `∂e/∂v`, i.e. before the volume term of
    /// (H.4) is restored. Carried because it is the number that showed the
    /// naive statement to be false: on a polar tetragonal cell it is 3.81e-3
    /// against a `max |∂e/∂v|` of 1.22e-2, and `e_{xx} − e_{yy}` on that
    /// fixture accounts for it.
    pub naive_maxwell_residual: f64,
    /// The full step-halving record behind every clamped entry.
    pub differences: [[[Option<ColumnDifference>; 6]; 6]; 3],
    /// The relaxed-ion derivative, when requested — a SEPARATE field with a
    /// separate label, never summed into [`Self::clamped`].
    pub relaxed: Option<RelaxedPiezoStrainDerivative>,
    /// `∂e/∂F` (H.2), present when an electrostriction tensor was supplied.
    pub field_derivative: Option<PiezoFieldDerivative>,
    /// `e` itself at the reference geometry — the centre of every stencil,
    /// and BIT-IDENTICAL to a standalone [`piezoelectric_tensor`] call with
    /// the same options, which the gate asserts with `==`.
    pub reference: PiezoelectricTensor,
    /// Largest `|∂e/∂v|` over the probed entries.
    pub max_abs: f64,
    /// Which Voigt columns `I` were carried.
    pub columns: [bool; 6],
    /// Which Voigt directions `J` were differentiated.
    pub directions: [bool; 6],
    /// Which assembly produced this — echoed so it cannot be quoted without.
    pub route: HighOrderPiezoRoute,
    /// The BvK torus every corner ran on.
    pub replication: [usize; 3],
    /// The inner (first-order) strain step.
    pub inner_step: f64,
    /// The coarsest outer strain step.
    pub outer_step: f64,
    /// `CONV-VOIGT` of every amplitude.
    pub basis: StrainBasis,
    /// Primitive cell volume of the UNSTRAINED cell (bohr³).
    pub volume: f64,
    /// Every SCF, Berry string, relaxation and response solve converged.
    pub converged: bool,
    /// Every `WARNING [...]` line of the ingredients, verbatim.
    pub warnings: Vec<String>,
    /// [`Provenance::FiniteDifference`] with [`Self::outer_step`] when
    /// converged; [`Provenance::Unconverged`] otherwise.
    pub provenance: Provenance,
    /// Every line a report surface prints, in order.
    pub messages: Vec<String>,
}

impl PiezoStrainDerivative {
    /// The step-halving ratio window over the ARBITRATED components of one
    /// outer direction, as `(min, max)`; [`None`] when the direction was not
    /// probed or carried no arbitrated component.
    pub fn direction_ratio_window(&self, direction: usize) -> Option<(f64, f64)> {
        let mut window: Option<(f64, f64)> = None;
        for alpha in 0..3 {
            for column in 0..6 {
                let Some(entry) = self.differences[alpha][column].get(direction)? else {
                    continue;
                };
                if entry.status != DifferenceStatus::Arbitrated {
                    continue;
                }
                let Some(ratio) = entry.ratio else { continue };
                window = Some(match window {
                    None => (ratio, ratio),
                    Some((lo, hi)) => (lo.min(ratio), hi.max(ratio)),
                });
            }
        }
        window
    }

    /// How many components landed in each [`DifferenceStatus`], as
    /// `(arbitrated, converged, unarbitrated)`.
    pub fn status_census(&self) -> (usize, usize, usize) {
        let mut census = (0usize, 0usize, 0usize);
        for alpha in 0..3 {
            for column in 0..6 {
                for direction in 0..6 {
                    match self.differences[alpha][column][direction].map(|e| e.status) {
                        Some(DifferenceStatus::Arbitrated) => census.0 += 1,
                        Some(DifferenceStatus::Converged) => census.1 += 1,
                        Some(DifferenceStatus::Unarbitrated) => census.2 += 1,
                        None => {}
                    }
                }
            }
        }
        census
    }
}

/// Proper `∂e/∂F` at fixed Cartesian field, from electrostriction and
/// the volume and polarization transport terms in (H.2) and (H.3).
///
/// # Errors
/// A strain-basis mismatch between the electrostriction and piezoelectric
/// requests, which would change the deformation used for both corrections.
pub fn piezo_field_derivative(
    electrostriction: &Electrostriction,
    basis: StrainBasis,
) -> Result<PiezoFieldDerivative> {
    if electrostriction.basis != basis {
        return Err(GxtbError::InvalidInput(format!(
            "the electrostriction tensor was measured in {:?} but d e / d F was asked for in \
             {basis:?}: both geometric corrections require the same Voigt strain basis",
            electrostriction.basis
        )));
    }
    let four_pi = 4.0 * std::f64::consts::PI;
    let susceptibility: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            (electrostriction.reference_epsilon[a][b] - f64::from(a == b)) / four_pi
        })
    });
    let polarizability = electrostriction.polarizability_convention();
    let mut tensor = [[[0.0_f64; 6]; 3]; 3];
    let mut volume_term = [[[0.0_f64; 6]; 3]; 3];
    let mut transport_term = [[[0.0_f64; 6]; 3]; 3];
    let mut residual = 0.0_f64;
    for column in 0..6 {
        if !electrostriction.probed[column] {
            continue;
        }
        let deformation = voigt_strain_in(basis, column, 1.0)?;
        let trace = deformation[0][0] + deformation[1][1] + deformation[2][2];
        for alpha in 0..3 {
            for beta in 0..3 {
                let transport = -(0..3)
                    .map(|j| deformation[alpha][j] * susceptibility[j][beta])
                    .sum::<f64>();
                let mut cell_polarizability = 0.0;
                for k in 0..3 {
                    for l in 0..3 {
                        cell_polarizability += polarizability[alpha][beta][k][l] * deformation[k][l];
                    }
                }
                let value = cell_polarizability + transport;
                let volume = susceptibility[alpha][beta] * trace;
                tensor[alpha][beta][column] = value;
                volume_term[alpha][beta][column] = volume;
                transport_term[alpha][beta][column] = transport;
                let reassembled = electrostriction.voigt[alpha][beta][column] + volume + transport;
                residual = residual.max((value - reassembled).abs());
            }
        }
    }
    Ok(PiezoFieldDerivative {
        tensor,
        electrostriction_voigt: electrostriction.voigt,
        volume_term,
        transport_term,
        convention_residual: residual,
        reference_epsilon: electrostriction.reference_epsilon,
        probed: electrostriction.probed,
        provenance: electrostriction.provenance,
    })
}

/// One corner of the outer stencil: the piezoelectric tensor at Voigt
/// amplitude `t` along direction `J`, with the positions relaxed at fixed
/// cell first when the relaxed-ion route asked for it.
struct Corner {
    tensor: PiezoelectricTensor,
    relaxed_here: bool,
    /// `max |r_relaxed - r_strained|` in bohr: how far the internal
    /// relaxation actually moved the ions at this corner. Reported instead of
    /// a residual force because a force would cost one extra SCF per corner,
    /// and the displacement is the quantity that says whether the relaxed-ion
    /// derivative differs from the clamped-ion one at all.
    relaxation_displacement: f64,
}

/// `∂e/∂v` over the requested Voigt directions, and — when an
/// electrostriction tensor is supplied — `∂e/∂F` beside it.
///
/// # Cost, MEASURED
/// One piezoelectric tensor on the LiH chain at `[3,1,1]` with three columns
/// is **1.21 s** clamped; one outer direction is SIX of them (three step
/// sizes, two signs), so the clamped derivative over three directions is
/// ≈ 22 s. The relaxed-ion route adds one fixed-cell relaxation per corner.
/// Registered in design §12 (the heavy-gate backlog).
///
/// # Errors
/// [`HighOrderPiezoRoute::Analytic`] (a typed refusal naming what is
/// missing); molecular input; a non-positive or out-of-regime step; anything
/// [`piezoelectric_tensor`] or the corner relaxation refuses.
pub fn piezo_strain_derivative(
    calculator: &GxtbCalculator,
    primitive: &Molecule,
    scf_options: &GeneratedScfOptions,
    options: &PiezoHigherOptions,
    electrostriction: Option<&Electrostriction>,
) -> Result<PiezoStrainDerivative> {
    if options.route == HighOrderPiezoRoute::Analytic {
        return Err(analytic_route_refusal());
    }
    let cell = primitive.cell().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the higher-order piezoelectric tensors require periodic input (a cell): they are \
             strain derivatives of the crystal polarization, and a molecule has no cell to \
             strain"
                .to_string(),
        )
    })?;
    let h = options.outer_step;
    if !(h.is_finite() && h > 0.0 && h < 0.1) {
        return Err(GxtbError::InvalidInput(format!(
            "the OUTER strain step must satisfy 0 < h < 0.1 (linear-response FD regime), got {h}"
        )));
    }
    if !(options.inner_step.is_finite() && options.inner_step > 0.0 && options.inner_step < 0.1) {
        return Err(GxtbError::InvalidInput(format!(
            "the INNER strain step must satisfy 0 < h < 0.1, got {}",
            options.inner_step
        )));
    }
    // The outer stencil differences a quantity that is itself a central
    // difference of width `inner_step`. Its FINEST probe sits at `h/4`, so an
    // outer step below `4 x inner` puts the outer probes inside the inner
    // stencil's own reach, where the two truncations are not separable and no
    // h^2 regime exists to arbitrate. Refused rather than reported as a
    // failed arbitration, because the diagnosis would then be buried in a
    // dozen per-component warnings.
    if h < 4.0 * options.inner_step {
        return Err(GxtbError::InvalidInput(format!(
            "the OUTER strain step {h:e} is below 4x the INNER step {:e}: the outer stencil differences the piezoelectric tensor, which is itself a central difference of width inner_step, so its finest probe at h/4 = {:e} would sit inside the inner stencil's own reach and the two truncations could not be separated. Use a coarser outer step (the default 6.4e-2 is MEASURED to be in the h^2 regime on the LiH chain) or a finer inner one",
            options.inner_step,
            0.25 * h
        )));
    }
    if !options.directions.iter().any(|flag| *flag) {
        return Err(GxtbError::InvalidInput(
            "no Voigt direction was selected to differentiate along: d e / d v of nothing is \
             not a smaller tensor, it is no tensor"
                .to_string(),
        ));
    }
    let volume = cell.volume();

    let mut log = ReportLog::new();
    let mut converged = true;
    let mut worst_displacement = 0.0_f64;
    let mut relaxed_corners = 0usize;

    // The corner evaluator. `relax` decides whether the positions are brought
    // to internal equilibrium at fixed (strained) cell first: that is what
    // makes the RELAXED-ION derivative the relaxed-ion derivative, and it is
    // refused rather than skipped when it does not converge.
    let corner = |deformation: &[[f64; 3]; 3], relax: bool, label: &str| -> Result<Corner> {
        let strained = strained_molecule(primitive, deformation)?;
        let mut displacement = 0.0_f64;
        let (geometry, relaxed_here) = if relax {
            let relaxed =
                relax_positions(calculator, &strained, scf_options, &options.relax, label)?;
            for (before, after) in strained.atoms().iter().zip(relaxed.atoms().iter()) {
                for axis in 0..3 {
                    displacement =
                        displacement.max((after.position[axis] - before.position[axis]).abs());
                }
            }
            (relaxed, true)
        } else {
            (strained, false)
        };
        let piezo = PiezoOptions {
            replication: options.replication,
            strain_step: options.inner_step,
            basis: options.basis,
            columns: options.columns,
            relax_ions: relax,
            ..options.piezo.clone()
        };
        let tensor = piezoelectric_tensor(calculator, &geometry, scf_options, &piezo)?;
        Ok(Corner {
            tensor,
            relaxed_here,
            relaxation_displacement: displacement,
        })
    };

    // The reference tensor: the centre of every stencil, evaluated ONCE and
    // through the SAME `corner` closure, so a gate can assert it is bitwise a
    // standalone call.
    let reference_corner = corner(&[[0.0; 3]; 3], false, "the unstrained reference")?;
    converged &= reference_corner.tensor.converged;
    for line in &reference_corner.tensor.warnings {
        log.warn(line.clone());
    }

    let steps = [h, 0.5 * h, 0.25 * h];
    let mut clamped = [[[0.0_f64; 6]; 6]; 3];
    let mut improper_route = [[[0.0_f64; 6]; 6]; 3];
    let mut differences: [[[Option<ColumnDifference>; 6]; 6]; 3] = Default::default();
    let mut relaxed_tensor = [[[0.0_f64; 6]; 6]; 3];
    let mut relaxed_differences: [[[Option<ColumnDifference>; 6]; 6]; 3] = Default::default();

    for direction in 0..6 {
        if !options.directions[direction] {
            continue;
        }
        // The cache is keyed by the amplitude's BITS, so the arbitration's own
        // `f(t)` lookups hit it exactly rather than by a tolerance.
        let mut proper: std::collections::HashMap<u64, [[f64; 6]; 3]> =
            std::collections::HashMap::new();
        let mut improper: std::collections::HashMap<u64, [[f64; 6]; 3]> =
            std::collections::HashMap::new();
        let mut relaxed_samples: std::collections::HashMap<u64, [[f64; 6]; 3]> =
            std::collections::HashMap::new();
        for step in steps {
            for t in [step, -step] {
                let deformation = voigt_strain_in(options.basis, direction, t)?;
                let label = format!(
                    "direction {} ({}) t={t:+.3e}",
                    direction + 1,
                    VOIGT_NAMES[direction]
                );
                let evaluated = corner(&deformation, false, &label)?;
                converged &= evaluated.tensor.converged;
                for line in &evaluated.tensor.warnings {
                    log.warn(format!("[{label}] {line}"));
                }
                proper.insert(t.to_bits(), evaluated.tensor.clamped);
                let mut second = [[0.0_f64; 6]; 3];
                for alpha in 0..3 {
                    for column in 0..6 {
                        second[alpha][column] = evaluated.tensor.improper[alpha][column]
                            - evaluated.tensor.convective[alpha][column];
                    }
                }
                improper.insert(t.to_bits(), second);
                if options.relax_ions {
                    let relaxed = corner(&deformation, true, &label)?;
                    converged &= relaxed.tensor.converged;
                    for line in &relaxed.tensor.warnings {
                        log.warn(format!("[{label} relaxed] {line}"));
                    }
                    if relaxed.relaxed_here {
                        relaxed_corners += 1;
                        worst_displacement =
                            worst_displacement.max(relaxed.relaxation_displacement);
                    }
                    let rows = relaxed
                        .tensor
                        .relaxed
                        .as_ref()
                        .map(|entry| entry.tensor)
                        .ok_or_else(|| {
                            GxtbError::InvalidInput(format!(
                                "the relaxed-ion piezoelectric tensor at {label} came back \
                                 without its relaxed part; the relaxed-ion derivative has \
                                 nothing to difference and is refused rather than filled from \
                                 the clamped one"
                            ))
                        })?;
                    relaxed_samples.insert(t.to_bits(), rows);
                }
            }
        }

        // Two passes, as the electrostriction route does: measure first so the
        // classification can be against the DIRECTION's own scale.
        let raw = |cache: &std::collections::HashMap<u64, [[f64; 6]; 3]>| {
            let mut out = [[[0.0_f64; 6]; 3]; 3];
            for (slot, step) in steps.iter().enumerate() {
                for alpha in 0..3 {
                    for column in 0..6 {
                        let plus = cache
                            .get(&step.to_bits())
                            .map_or(f64::NAN, |rows| rows[alpha][column]);
                        let minus = cache
                            .get(&(-step).to_bits())
                            .map_or(f64::NAN, |rows| rows[alpha][column]);
                        out[slot][alpha][column] = (plus - minus) / (2.0 * step);
                    }
                }
            }
            out
        };
        let raw_proper = raw(&proper);
        // Hoisted: the second assembly's stencil and the relaxed one are
        // formed ONCE per direction, not once per component.
        let raw_second = raw(&improper);
        let raw_relaxed = raw(&relaxed_samples);
        let relaxed_scale = raw_relaxed[2]
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        let scale = raw_proper[2]
            .iter()
            .flatten()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        for alpha in 0..3 {
            for column in 0..6 {
                if !options.columns[column] {
                    continue;
                }
                let sample = |t: f64| -> f64 {
                    proper
                        .get(&t.to_bits())
                        .map_or(f64::NAN, |rows| rows[alpha][column])
                };
                let record = classify_step_halving(
                    sample,
                    steps[0],
                    [
                        raw_proper[0][alpha][column],
                        raw_proper[1][alpha][column],
                        raw_proper[2][alpha][column],
                    ],
                    options.resolution_floor,
                    scale,
                    "piezo-higher",
                    &format!(
                        "d e[{alpha}][{}] / d v[{}]",
                        VOIGT_NAMES[column], VOIGT_NAMES[direction]
                    ),
                    "the proper piezoelectric tensor",
                    &mut log,
                )?;
                clamped[alpha][column][direction] = record.value;
                differences[alpha][column][direction] = Some(record);
                // The SECOND assembly, on the same stencil: no arbitration
                // record of its own, because its purpose is to be compared
                // with the first and not to be quoted.
                improper_route[alpha][column][direction] = {
                    let (d_h, d_h2) = (raw_second[0][alpha][column], raw_second[1][alpha][column]);
                    (4.0 * d_h2 - d_h) / 3.0
                };
                if options.relax_ions {
                    let relaxed_sample = |t: f64| -> f64 {
                        relaxed_samples
                            .get(&t.to_bits())
                            .map_or(f64::NAN, |rows| rows[alpha][column])
                    };
                    let relaxed_record = classify_step_halving(
                        relaxed_sample,
                        steps[0],
                        [
                            raw_relaxed[0][alpha][column],
                            raw_relaxed[1][alpha][column],
                            raw_relaxed[2][alpha][column],
                        ],
                        options.resolution_floor,
                        relaxed_scale,
                        "piezo-higher relaxed",
                        &format!(
                            "d e_rel[{alpha}][{}] / d v[{}]",
                            VOIGT_NAMES[column], VOIGT_NAMES[direction]
                        ),
                        "the relaxed-ion piezoelectric tensor",
                        &mut log,
                    )?;
                    relaxed_tensor[alpha][column][direction] = relaxed_record.value;
                    relaxed_differences[alpha][column][direction] = Some(relaxed_record);
                }
            }
        }
    }

    // ---- The measured identities ---------------------------------------
    let mut route_deviation = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for alpha in 0..3 {
        for column in 0..6 {
            for direction in 0..6 {
                if differences[alpha][column][direction].is_none() {
                    continue;
                }
                max_abs = max_abs.max(clamped[alpha][column][direction].abs());
                route_deviation = route_deviation.max(
                    (clamped[alpha][column][direction] - improper_route[alpha][column][direction])
                        .abs(),
                );
            }
        }
    }
    // (H.4): restore the volume term that `e`'s own `1/V` removed, and ONLY
    // then compare the two orderings. The traces come from the one amplitude
    // registry, so the shear weight cannot enter twice.
    let mut traces = [0.0_f64; 6];
    for (column, trace) in traces.iter_mut().enumerate() {
        let deformation = voigt_strain_in(options.basis, column, 1.0)?;
        *trace = deformation[0][0] + deformation[1][1] + deformation[2][2];
    }
    let symmetrize =
        |tensor: &[[[f64; 6]; 6]; 3], reference: &[[f64; 6]; 3]| -> [[[f64; 6]; 6]; 3] {
            let mut out = [[[0.0_f64; 6]; 6]; 3];
            for alpha in 0..3 {
                for i in 0..6 {
                    for j in 0..6 {
                        out[alpha][i][j] = tensor[alpha][i][j] + reference[alpha][i] * traces[j];
                    }
                }
            }
            out
        };
    let maxwell =
        |tensor: &[[[f64; 6]; 6]; 3], records: &[[[Option<ColumnDifference>; 6]; 6]; 3]| -> f64 {
            let mut worst = 0.0_f64;
            for alpha in 0..3 {
                for i in 0..6 {
                    for j in 0..6 {
                        // Both orderings must have been MEASURED for the relation
                        // to be a comparison rather than a comparison with zero.
                        if records[alpha][i][j].is_none() || records[alpha][j][i].is_none() {
                            continue;
                        }
                        // COMMUTING pairs only: for two shears the affine
                        // parameterizations do not commute and (H.4) is not the
                        // whole relation. A normal strain is diagonal, and two
                        // diagonal matrices commute.
                        if i >= 3 || j >= 3 {
                            continue;
                        }
                        worst = worst.max((tensor[alpha][i][j] - tensor[alpha][j][i]).abs());
                    }
                }
            }
            worst
        };
    let symmetric = symmetrize(&clamped, &reference_corner.tensor.clamped);
    let maxwell_residual = maxwell(&symmetric, &differences);
    let naive_maxwell_residual = maxwell(&clamped, &differences);

    let relaxed = options.relax_ions.then(|| {
        let mut relaxed_max = 0.0_f64;
        for alpha in 0..3 {
            for column in 0..6 {
                for direction in 0..6 {
                    if relaxed_differences[alpha][column][direction].is_some() {
                        relaxed_max =
                            relaxed_max.max(relaxed_tensor[alpha][column][direction].abs());
                    }
                }
            }
        }
        let relaxed_reference = reference_corner
            .tensor
            .relaxed
            .as_ref()
            .map(|entry| entry.tensor)
            .unwrap_or(reference_corner.tensor.clamped);
        RelaxedPiezoStrainDerivative {
            tensor: relaxed_tensor,
            differences: relaxed_differences,
            maxwell_residual: maxwell(
                &symmetrize(&relaxed_tensor, &relaxed_reference),
                &relaxed_differences,
            ),
            max_abs: relaxed_max,
            relaxed_corners,
            worst_relaxation_displacement: worst_displacement,
        }
    });

    let field_derivative = match electrostriction {
        Some(tensor) => {
            converged &= tensor.converged;
            for warning in &tensor.warnings {
                log.warn(warning.clone());
            }
            Some(piezo_field_derivative(tensor, options.basis)?)
        }
        None => None,
    };
    let (residual, iterations) = match field_derivative.as_ref().map(|field| field.provenance) {
        Some(Provenance::Unconverged {
            residual,
            iterations,
        }) => (residual, iterations),
        _ => (0.0, 0),
    };
    let provenance = Provenance::from_convergence_with(
        Provenance::FiniteDifference { step: h },
        converged,
        residual,
        iterations,
    );
    let mut report = PiezoStrainDerivative {
        clamped,
        improper_route,
        route_deviation,
        symmetric,
        maxwell_residual,
        naive_maxwell_residual,
        differences,
        relaxed,
        field_derivative,
        reference: reference_corner.tensor,
        max_abs,
        columns: options.columns,
        directions: options.directions,
        route: options.route,
        replication: options.replication,
        inner_step: options.inner_step,
        outer_step: h,
        basis: options.basis,
        volume,
        converged,
        warnings: log.warnings().to_vec(),
        provenance,
        messages: Vec::new(),
    };
    report.messages = report_lines(&report, &mut log);
    Ok(report)
}

/// The report every surface prints, written once.
fn report_lines(report: &PiezoStrainDerivative, log: &mut ReportLog) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!(
        "piezo-higher: route {}, BvK {:?}, V0 {:.6} bohr^3, inner step {:.3e}, outer step \
         {:.3e}, {:?}",
        report.route.as_str(),
        report.replication,
        report.volume,
        report.inner_step,
        report.outer_step,
        report.basis
    ));
    out.push(
        "piezo-higher: conventions -- affine strain A -> A(1+eps)^T with FRACTIONAL \
         coordinates fixed; CONV-VOIGT engineering shears; the PROPER (current-defined) \
         tensor; eps_inf (clamped-ion) wherever a dielectric function enters; clamped and \
         relaxed ion are SEPARATE and are never summed"
            .to_string(),
    );
    let (arbitrated, converged_count, unarbitrated) = report.status_census();
    out.push(format!(
        "piezo-higher: {arbitrated} component(s) Richardson-arbitrated in [3.5, 4.5], \
         {converged_count} already converged below the resolution floor, {unarbitrated} \
         RESOLVABLE but unarbitrated (each one is a warning above, and its value is the \
         finest central difference D_h/4)"
    ));
    for direction in 0..6 {
        if !report.directions[direction] {
            continue;
        }
        match report.direction_ratio_window(direction) {
            Some((lo, hi)) => out.push(format!(
                "piezo-higher: d/dv[{}] step-halving ratios in [{lo:.4}, {hi:.4}]",
                VOIGT_NAMES[direction]
            )),
            None => out.push(format!(
                "piezo-higher: d/dv[{}] carried no arbitrated component (every entry was \
                 converged below the floor or was not probed)",
                VOIGT_NAMES[direction]
            )),
        }
    }
    out.push(format!(
        "piezo-higher: max |d e_clamped / d v| = {:.6e} e/bohr^2",
        report.max_abs
    ));
    out.push(format!(
        "piezo-higher: the two assemblies (proper directly, vs improper - convective) differ \
         by {:.3e} on a scale of {:.3e} -- MEASURED, not asserted bitwise: they sum different \
         products in different orders",
        report.route_deviation, report.max_abs
    ));
    out.push(format!(
        "piezo-higher: Maxwell relation on s[a][I][J] = d e[a][I]/d v[J] + e[a][I] tr(eps^J) \
         (H.4): residual {:.3e} on a scale of {:.3e}, over COMMUTING (normal-strain) pairs \
         only -- MEASURED on independently assembled orderings, never imposed by symmetrizing",
        report.maxwell_residual, report.max_abs
    ));
    out.push(format!(
        "piezo-higher: the NAIVE statement d e[a][I]/d v[J] = d e[a][J]/d v[I] is FALSE and its \
         residual is {:.3e} -- e carries a 1/V re-evaluated at every corner, and restoring \
         that volume term is what (H.4) does. The number is carried so the correction is \
         visible rather than assumed",
        report.naive_maxwell_residual
    ));
    match &report.relaxed {
        Some(relaxed) => {
            out.push(format!(
                "piezo-higher: RELAXED ION max |d e_rel / d v| = {:.6e} e/bohr^2, Maxwell \
                 residual {:.3e}; {} corner(s) were relaxed at fixed cell first (worst \
                 relaxation displacement {:.3e} bohr)",
                relaxed.max_abs,
                relaxed.maxwell_residual,
                relaxed.relaxed_corners,
                relaxed.worst_relaxation_displacement
            ));
            out.push(
                "piezo-higher: the RELAXED-ION value is the measurable one; the clamped-ion \
                 value above is what a calculation that forgets the internal relaxation \
                 returns. They are reported separately and are never added"
                    .to_string(),
            );
        }
        None => out.push(
            "piezo-higher: CLAMPED ION only (relax_ions was not requested). The clamped-ion \
             value is NOT the measurable one -- the relaxed-ion derivative adds the internal \
             relaxation at every strained corner"
                .to_string(),
        ),
    }
    match &report.field_derivative {
        Some(field) => {
            out.push(format!(
                "piezo-higher: proper d e / d F at fixed Cartesian field includes volume and \
                 polarization transport corrections; convention residual {:.3e}",
                field.convention_residual
            ));
            out.push(format!(
                "piezo-higher: that tensor carries {:?} from the electrostriction route",
                field.provenance
            ));
            let voigt = ["xx", "yy", "zz", "yz", "xz", "xy"];
            for (column, name) in voigt.iter().enumerate() {
                if field.probed[column] {
                    out.push(format!("  d e[:, {name}]/d F (rows polarization, columns field; atomic units)"));
                    for row in &field.tensor {
                        out.push(format!("    {:+.12e}  {:+.12e}  {:+.12e}",
                            row[0][column], row[1][column], row[2][column]));
                    }
                }
            }
        }
        None => out.push(
            "piezo-higher: supply electrostriction to compute the proper field derivative"
                .to_string(),
        ),
    }
    out.push(format!(
        "piezo-higher: provenance {:?} -- the outer strain derivative is a central difference \
         of an otherwise analytic tensor, labelled as such",
        report.provenance
    ));
    for line in log.warnings() {
        out.push(line.clone());
    }
    out
}
