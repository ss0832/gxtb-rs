// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The MACE network that predicts the per-atom parameter shifts of NN-xTB.
//!
//! NN-xTB (Xia, Thie, Soon and Barca, *Nat. Commun.* **17**, 7302 (2026))
//! learns its shifts with MACE (Batatia, Kovács, Simm, Ortner and Csányi,
//! *NeurIPS* 2022). This module is that architecture, written out with its
//! reverse passes by hand.
//!
//! # Shape
//!
//! Node features are `h[atom][component][channel]`, `component` running over
//! the `(l, m)` slots of [`super::spherical`] (`l = 0` is slot 0, `l = 1` slots
//! 1–3, …). A rotation acts on the component axis only, block by block in `l`,
//! and never on the channel axis.
//!
//! One interaction layer `t` (the MACE paper's equation numbers):
//!
//! ```text
//! h̃_j   = W_up,l · h_j                                         (per degree, channel mixing)
//! A_i    = (1/n̄) Σ_{j∈N(i)} Σ_paths R_path,k(r_ij) · (h̃_j,l1 ⊗ Y_l2(r̂_ij))_l3     (Eq. 8)
//! Â_i    = W_A,l · A_i                                          (per degree)
//! m_i    = Σ_{ν,η} W_{z_i,ν,L,η,k} · B^{ν,L}_η(Â_i,k)          (Eqs. 10–11, symmetric contraction)
//! h_i'   = W_m,L · m_i + W_{z_i,L}^skip · h_i                   (Eq. 12, residual block)
//! z_i    = h_i^(T),scalars
//! x_i,p  = MLP_p(z_i)                                         (independent final heads)
//! x_g    = MLP_g(Q, M, Σ_i z_i)                               (global heads, paper Eq. 21)
//! ```
//!
//! `B^{ν,L}` are the generalized Clebsch–Gordan polynomials of
//! [`super::symmetric`] — polynomials of degree `ν` in the A-features, so one
//! layer carries `(ν + 1)`-body features. The element dependence of the
//! contraction and skip weights is MACE's: an atom's weights are the row of
//! its SPECIES (the model's element list, plus one shared row for any other
//! element, which only an atom without neighbours and without output reads:
//! `NnModel::build_edges` leaves elements outside the training out of the
//! graph). Every layer is a residual block (mace-torch's
//! `RealAgnosticResidualInteractionBlock`): in the first one the skip carries
//! the species embedding into the scalars, so an atom's own element reaches
//! the readout directly and not only through its neighbours' messages.
//!
//! The radial weights `R_path,k(r)` come from an MLP on enveloped Bessel
//! features, so the distance dependence is learned while the angular one is
//! fixed by the coupling algebra — flexible in `r`, exactly equivariant in
//! direction. There is no pointwise nonlinearity on an `l > 0` feature
//! anywhere (the only nonlinearities are the radial MLP and the last
//! readout's MLP, both on invariants); the products of the contraction are
//! the model's nonlinearity, as in MACE.
//!
//! # Parity
//!
//! Every coupling respects inversion: the edge harmonics have parity `(−1)^l`,
//! the edge coupling keeps only `l1 + l2 + l3` even (the triple-product
//! table), and the contraction basis is equivariant under the inversion by
//! construction. So every feature has natural parity and the readout reads
//! TRUE scalars: mirror images (enantiomers) get identical shifts
//! (`tests::the_model_is_invariant_under_rotation_and_reflection`).
//!
//! # Readout
//!
//! Each atom/shell parameter has its own three-linear-layer MLP
//! (`channels -> readout_hidden -> readout_hidden -> 1`, SiLU between
//! layers), reading only the final scalar features. There are no intermediate
//! readouts. The final linear maps start at zero, so initial shifts are zero.
//! `LegacyLayerSum` is retained exclusively to preserve the semantics of
//! v003 checkpoints (intermediate linear maps plus one shared final MLP).
//!
//! # Global heads (paper Eqs. 17, 21)
//!
//! With [`Architecture::global_heads`] every slot of every GLOBAL class
//! ([`Layout::Global`]) has its own three-linear-layer head of the same shape,
//! fed by the total charge and spin multiplicity and the SUM of the final
//! scalar features, `(Q, M, z = Σ_i z_i)` — the reference paper's pooled
//! descriptor and its `(Q, M)` conditioning, in that order so that growing the
//! channel count appends columns rather than moving them. The last layer
//! starts at zero, like every other head. The heads are inactive (exact zero
//! output, no cotangent) under a periodic cell and whenever an atom's element
//! is not covered: see `nn::registry` for why, and for the size-consistency
//! cost of a pooled descriptor.
//!
//! # Normalization and initialization
//!
//! MACE keeps every feature `O(1)` through the network by e3nn's conventions,
//! and so does this module: the edge harmonics enter in COMPONENT
//! normalization (`√(4π) Y`, so `Y_00 = 1`), every edge-coupling path is scaled
//! to unit gain (`√((2l₃+1) / Σ C²)` over its coefficients, so unit-variance
//! inputs give unit-variance outputs), the radial MLP layers after a SiLU
//! carry e3nn's second-moment gain `1.679`, and every weight matrix is drawn
//! from `N(0, 1/fan_in)` of its OWN fan-in (the embedding from `N(0, 1)`, the
//! contraction weights from `N(0, 1/N_basis)`, whose basis polynomials have
//! unit norm). A wider or deeper model therefore starts at the same activation
//! scale as a narrow one — the capacity knobs (`channels`, `layers`, `lmax`,
//! `hidden_lmax`, `correlation`) can be turned independently. With the
//! orthonormal harmonics and the raw triple-product coefficients instead,
//! `A` came out `~1/(4π)` of that and the products of the contraction smaller
//! still, so the features shrank from layer to layer.
//!
//! # Periodic systems (design §11 (periodic NN-xTB))
//!
//! With a cell the neighbour graph enumerates EVERY lattice image of every
//! atom within `rc` — including the atom's own images — and carries the image
//! translation on the edge (no minimum-image convention; `rc` routinely
//! exceeds half a cell edge). The reverse pass differentiates
//! `Δ = r_source + T − r_target` with `T` constant, so a force on an image
//! lands on its home atom and a self-image edge contributes exactly zero.
//! What this does NOT give is `∂Δp/∂ε` (the strain derivative of the graph).
//!
//! # Presets, and growing along them
//!
//! `lite` ⊂ `medium` ⊂ `mace` is a NESTED ladder (same layers, radial depth
//! and cutoff; every other knob only grows), so a trained model can be grown
//! from one rung to the next with its predictions preserved
//! ([`NnModel::grow`]) and trained further — the size hierarchy is
//! systematically improvable, not a set of unrelated models. `lite` is small
//! and fast and its accuracy figures do not transfer. `mace` is the MACE
//! encoder-size preset (2 layers, 128 channels, `lmax = 3`, correlation 3,
//! hidden `l <= 1`), with this crate's independent parameter heads.
//! `unified` uses the reference paper's 4 layers, 256 channels and lmax=3;
//! `benchmark` uses 4, 150 and 2. Both use head width 128. `faithful` is a
//! historical alias for `benchmark`, not a claim of full paper reproduction:
//! this code uses g-xTB and smooth class-specific bounds, and its global
//! classes are the g-xTB counterparts of a subset of the paper's. Every preset
//! has global heads.

mod coordinate;
pub use coordinate::NuclearOutputDerivatives;
mod tangent;
mod taylor;
pub use tangent::{ContractedHessian, OutputTangents};
pub(crate) use taylor::{TaylorNetwork, compose_multilinear};
pub use taylor::{MAX_NETWORK_ORDER, NetworkDirection};

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{GxtbError, Result};
use crate::molecule::Molecule;

use super::clebsch::CgTable;
use super::density::{self, DensityFunctional, DensityReverse, Neighbour};
use rayon::prelude::*;

use super::layers::{Linear, Mlp, MlpRowsCache, SplitMix64};
use super::radial::BesselBasis;
use super::registry::{Layout, implemented_classes};
use super::shifts::NnParameterShifts;
use super::spherical::{MAX_DEGREE, component_count, degree_offset, spherical_harmonics};
use super::symmetric::{MAX_CORRELATION, ProductBasis, ProductPlan};

/// Ångström → Bohr. Configs speak Ångström; everything inside is Bohr.
pub const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.52917726;

/// Highest atomic number an atom may have.
pub const MAX_ELEMENT: usize = 103;

/// Largest width (channels, radial functions, hidden units) of a network.
pub const MAX_WIDTH: usize = 1 << 16;

/// Largest number of interaction layers, and of radial hidden layers.
pub const MAX_DEPTH: usize = 64;

/// Shells per atom in the `AtomShell` layout, matching the `ps_*` tables
/// (412 = 103 × 4).
pub const SHELLS_PER_ATOM: usize = 4;

/// e3nn's second-moment normalization of SiLU: `1 / √E[silu(x)²]` for
/// `x ~ N(0, 1)`, so a SiLU layer keeps unit second moment.
const SILU_GAIN: f64 = 1.679;

/// The global heads' conditioning inputs ahead of the pooled features: the
/// total charge `Q` and the spin multiplicity `M` (paper Eq. 21).
const GLOBAL_CONTEXT: usize = 2;

/// Readout semantics are part of the checkpoint architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadoutMode {
    /// v003: sum intermediate linear readouts and a shared final MLP.
    LegacyLayerSum,
    /// Final scalar features -> independent three-linear-layer SiLU heads.
    FinalIndependent,
}

/// Architecture hyperparameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Architecture {
    /// Interaction layers.
    pub layers: usize,
    /// Highest degree of the edge harmonics and of the A-features.
    pub lmax: usize,
    /// Highest degree of the features passed BETWEEN layers (MACE's hidden
    /// irreps `k×0e + k×1o` is `hidden_lmax = 1`). The last layer outputs
    /// scalars only.
    pub hidden_lmax: usize,
    /// Correlation order `ν` of the symmetric contraction (body order `ν + 1`).
    pub correlation: usize,
    /// Channels `k`.
    pub channels: usize,
    /// Bessel radial basis functions.
    pub radial_basis: usize,
    /// Neighbour cutoff, in BOHR.
    pub cutoff: f64,
    /// Width of the radial MLP's hidden layers.
    pub radial_hidden: usize,
    /// Number of hidden layers of the radial MLP.
    pub radial_depth: usize,
    /// Readout architecture; legacy models retain their original semantics.
    pub readout_mode: ReadoutMode,
    /// Hidden width of each parameter head (two hidden layers).
    pub readout_hidden: usize,
    /// The neighbour-sum normalization `n̄` (MACE's `avg_num_neighbors`).
    pub avg_neighbors: f64,
    /// Whether the model carries the GLOBAL heads (paper Eq. 21): one
    /// three-layer head per slot of every [`Layout::Global`] class, fed by
    /// `(Q, M, Σ_i z_i)`. On in every preset; `false` is the v004 layout.
    pub global_heads: bool,
    /// The head that reads the SCF's atomic charges and spin moments
    /// ([`super::density`]).
    pub density_head: bool,
}

impl Architecture {
    /// The default. Fast, and smaller than any configuration the reference
    /// work benchmarks — its accuracy figures do not transfer here.
    pub fn lite() -> Self {
        Self {
            layers: 2,
            lmax: 2,
            hidden_lmax: 1,
            correlation: 3,
            channels: 32,
            radial_basis: 8,
            cutoff: 5.0 * ANGSTROM_TO_BOHR,
            radial_hidden: 32,
            radial_depth: 3,
            readout_hidden: 16,
            readout_mode: ReadoutMode::FinalIndependent,
            avg_neighbors: 10.0,
            global_heads: true,
            density_head: false,
        }
    }

    /// Between `lite` and `mace` on the nested ladder (64 channels,
    /// `lmax = 3`).
    pub fn medium() -> Self {
        Self {
            lmax: 3,
            channels: 64,
            radial_hidden: 64,
            ..Self::lite()
        }
    }

    /// MACE-sized encoder with independent final parameter heads.
    pub fn mace() -> Self {
        Self {
            layers: 2,
            lmax: 3,
            hidden_lmax: 1,
            correlation: 3,
            channels: 128,
            radial_basis: 8,
            cutoff: 5.0 * ANGSTROM_TO_BOHR,
            radial_hidden: 64,
            radial_depth: 3,
            readout_hidden: 16,
            readout_mode: ReadoutMode::FinalIndependent,
            avg_neighbors: 10.0,
            global_heads: true,
            density_head: false,
        }
    }

    /// Encoder size of the unified NN-xTB model (Methods, p. 10), with
    /// atom/shell heads and the global heads of Eq. 21.
    pub fn unified() -> Self {
        Self {
            layers: 4,
            channels: 256,
            hidden_lmax: 3,
            readout_hidden: 128,
            ..Self::mace()
        }
    }

    /// Encoder size used for the paper's force benchmarks (Methods, p. 10).
    pub fn benchmark() -> Self {
        Self {
            layers: 4,
            channels: 150,
            lmax: 2,
            hidden_lmax: 2,
            readout_hidden: 128,
            ..Self::mace()
        }
    }

    /// Historical config alias. The name does not imply paper reproduction.
    pub fn faithful() -> Self {
        Self::benchmark()
    }

    /// Look a preset up by its CLI/config name.
    pub fn named(name: &str) -> Result<Self> {
        match name {
            "lite" => Ok(Self::lite()),
            "medium" => Ok(Self::medium()),
            "mace" => Ok(Self::mace()),
            "faithful" | "benchmark" => Ok(Self::benchmark()),
            "unified" => Ok(Self::unified()),
            other => Err(GxtbError::InvalidInput(format!(
                "unknown NN preset '{other}'; expected 'lite', 'medium', 'mace', 'unified', 'benchmark' or 'faithful'"
            ))),
        }
    }

    /// Reject hyperparameters outside the compiled family before any
    /// allocation happens.
    pub fn validate(&self) -> Result<()> {
        if self.lmax > MAX_DEGREE {
            return Err(GxtbError::InvalidInput(format!(
                "lmax {} exceeds the compiled maximum {MAX_DEGREE}",
                self.lmax
            )));
        }
        if self.hidden_lmax > self.lmax {
            return Err(GxtbError::InvalidInput(format!(
                "hidden_lmax {} exceeds lmax {}: a hidden feature of degree above the edge \
                 harmonics' is never produced",
                self.hidden_lmax, self.lmax
            )));
        }
        if !(1..=MAX_CORRELATION).contains(&self.correlation) {
            return Err(GxtbError::InvalidInput(format!(
                "correlation must be in 1..={MAX_CORRELATION}, got {}",
                self.correlation
            )));
        }
        if self.layers == 0 {
            return Err(GxtbError::InvalidInput(format!(
                "layers must be non-zero, got {}",
                self.layers
            )));
        }
        for (name, value) in [
            ("channels", self.channels),
            ("radial_basis", self.radial_basis),
            ("radial_hidden", self.radial_hidden),
            ("radial_depth", self.radial_depth),
            ("readout_hidden", self.readout_hidden),
        ] {
            if value == 0 {
                return Err(GxtbError::InvalidInput(format!("{name} must be non-zero")));
            }
            // Far above any usable network, and low enough that the weight
            // count of the largest architecture still fits a `usize`.
            if value > MAX_WIDTH {
                return Err(GxtbError::InvalidInput(format!(
                    "{name} must be at most {MAX_WIDTH}, got {value}"
                )));
            }
        }
        for (name, value) in [("layers", self.layers), ("radial_depth", self.radial_depth)] {
            if value > MAX_DEPTH {
                return Err(GxtbError::InvalidInput(format!(
                    "{name} must be at most {MAX_DEPTH}, got {value}"
                )));
            }
        }
        if !(self.cutoff > 0.0) || !self.cutoff.is_finite() {
            return Err(GxtbError::InvalidInput(
                "the neighbour cutoff must be positive".to_string(),
            ));
        }
        if !(self.avg_neighbors > 0.0) || !self.avg_neighbors.is_finite() {
            return Err(GxtbError::InvalidInput(
                "avg_neighbors must be a positive number".to_string(),
            ));
        }
        if self.global_heads && self.readout_mode == ReadoutMode::LegacyLayerSum {
            return Err(GxtbError::InvalidInput(
                "global heads need the independent final heads; the legacy layer-sum readout \
                 (v003) has none"
                    .to_string(),
            ));
        }
        if self.density_head && self.readout_mode == ReadoutMode::LegacyLayerSum {
            return Err(GxtbError::InvalidInput(
                "the density head needs the independent final heads".into(),
            ));
        }
        Ok(())
    }

    /// Number of `(l, m)` slots of the A-features and edge harmonics.
    pub fn components(&self) -> usize {
        component_count(self.lmax)
    }

    /// Degree of layer `t`'s input features.
    fn input_lmax(&self, layer: usize) -> usize {
        if layer == 0 { 0 } else { self.hidden_lmax }
    }

    /// Degree of layer `t`'s output features.
    fn output_lmax(&self, layer: usize) -> usize {
        if layer + 1 == self.layers {
            0
        } else {
            self.hidden_lmax
        }
    }
}

/// New models read only the final layer; legacy models retain their maps.
#[derive(Clone, Debug, PartialEq)]
enum Readout {
    None,
    Linear(Linear),
    Mlp(Mlp),
    /// One head for every scalar output, including each shell slot.
    Heads(Vec<Mlp>),
}

/// One interaction layer's parameter layout.
#[derive(Clone, Debug, PartialEq)]
struct InteractionLayer {
    input_lmax: usize,
    output_lmax: usize,
    /// `W_up`, one per input degree.
    up: Vec<Linear>,
    /// The edge-coupling paths used (indices into the CG table): `l1 ≤
    /// input_lmax`.
    paths: Vec<usize>,
    /// Per used path: `√(4π)` (component-normalized harmonics) times the
    /// unit-gain factor `√((2l₃+1) / Σ C²)` of its coefficients, over `n̄`.
    path_scales: Vec<f64>,
    /// Bessel features → one weight per (path, channel).
    radial: Mlp,
    /// `W_A`, one per A degree.
    a_linear: Vec<Linear>,
    /// The generalized CG polynomials of this layer.
    product: Arc<ProductBasis>,
    /// The monomials its entries read, each formed once per atom
    /// ([`ProductPlan`]).
    plan: Arc<ProductPlan>,
    /// `[slot][basis][channel]` contraction weights.
    product_offset: usize,
    /// Start of each contraction's basis block within a slot's row.
    product_bases: Vec<usize>,
    /// `W_m`, one per output degree.
    m_linear: Vec<Linear>,
    /// `[slot][degree ≤ min(input, output)][k][k]` skip weights.
    skip: Option<(usize, usize)>,
    /// This layer's readout.
    readout: Readout,
}

/// Where the density head's weights stand in the parameter vector.
#[derive(Clone, Debug, PartialEq)]
struct DensityHead {
    /// `[species][q, μ][radial function]`.
    source_offset: usize,
    head: Mlp,
}

/// The network.
#[derive(Clone, Debug, PartialEq)]
pub struct NnModel {
    pub architecture: Architecture,
    /// Flat parameter vector: everything the optimizer touches.
    pub parameters: Vec<f64>,
    /// The model's element list, ascending: each has its own row of the
    /// embedding, contraction and skip weights; every other element shares
    /// one further row.
    species: Vec<u8>,
    /// `[slot][channel]`, `species.len() + 1` slots.
    embedding_offset: usize,
    interactions: Vec<InteractionLayer>,
    /// `(class id, layout, width per atom)` of the per-atom classes, in
    /// registry order.
    outputs: Vec<(&'static str, Layout, usize)>,
    /// `(class id, slots)` of the GLOBAL classes, in registry order; empty
    /// without [`Architecture::global_heads`].
    global_outputs: Vec<(&'static str, usize)>,
    /// One head per global slot, in `global_outputs` order.
    global_heads: Vec<Mlp>,
    density_head: Option<DensityHead>,
    /// Elements the checkpoint may speak for. Atoms outside get zero shift.
    pub covered_elements: Vec<u8>,
    cg: CgTable,
}

/// One named tensor inside the model's flat parameter vector.
///
/// The optimizer sees one contiguous `Vec<f64>`; a person reading an exported
/// checkpoint needs to know which slice is which layer and what shape it has.
/// This is that map, derived from the SAME offsets the constructor allocates,
/// so it cannot drift from the layout it describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    /// A stable dotted name: `embedding`, `interaction.0.radial.0.weight`,
    /// `readout.1.bias`, and so on.
    pub name: String,
    /// Row-major dimensions. A weight matrix is `[out, in]`, a bias `[out]`.
    pub shape: Vec<usize>,
    /// First index in [`NnModel::parameters`].
    pub offset: usize,
    /// Number of values — the product of `shape`.
    pub len: usize,
}

/// Where each initialization rule applies, in allocation order.
enum InitRule {
    /// `N(0, scale²)`.
    Normal(f64),
    /// Exactly zero.
    Zero,
}

impl NnModel {
    /// Every named tensor of the flat parameter vector, in allocation order.
    ///
    /// The specs TILE the vector exactly: offsets ascend from zero with no gap
    /// and no overlap, and the last one ends at `parameters.len()`.
    pub fn tensor_layout(&self) -> Vec<TensorSpec> {
        self.layout_with_rules()
            .into_iter()
            .map(|(spec, _)| spec)
            .collect()
    }

    /// The layout together with each tensor's initialization rule.
    fn layout_with_rules(&self) -> Vec<(TensorSpec, InitRule)> {
        let k = self.architecture.channels;
        let slots = self.slot_count();
        let mut specs = Vec::new();
        let linear =
            |specs: &mut Vec<(TensorSpec, InitRule)>, name: &str, layer: &Linear, zero: bool| {
                let rule = if zero {
                    InitRule::Zero
                } else {
                    InitRule::Normal(1.0 / (layer.in_features as f64).sqrt())
                };
                specs.push((
                    TensorSpec {
                        name: format!("{name}.weight"),
                        shape: vec![layer.out_features, layer.in_features],
                        offset: layer.offset,
                        len: layer.out_features * layer.in_features,
                    },
                    rule,
                ));
                if layer.use_bias {
                    specs.push((
                        TensorSpec {
                            name: format!("{name}.bias"),
                            shape: vec![layer.out_features],
                            offset: layer.offset + layer.out_features * layer.in_features,
                            len: layer.out_features,
                        },
                        InitRule::Zero,
                    ));
                }
            };
        specs.push((
            TensorSpec {
                name: "embedding".to_string(),
                shape: vec![slots, k],
                offset: self.embedding_offset,
                len: slots * k,
            },
            InitRule::Normal(1.0),
        ));
        for (t, layer) in self.interactions.iter().enumerate() {
            for (l, up) in layer.up.iter().enumerate() {
                linear(&mut specs, &format!("interaction.{t}.up.l{l}"), up, false);
            }
            for (n, radial) in layer.radial.layers.iter().enumerate() {
                let name = format!("interaction.{t}.radial.{n}");
                if n == 0 {
                    linear(&mut specs, &name, radial, false);
                } else {
                    // After a SiLU: e3nn's second-moment gain.
                    let start = specs.len();
                    linear(&mut specs, &name, radial, false);
                    if let (_, InitRule::Normal(scale)) = &mut specs[start] {
                        *scale *= SILU_GAIN;
                    }
                }
            }
            for (l, a) in layer.a_linear.iter().enumerate() {
                linear(
                    &mut specs,
                    &format!("interaction.{t}.a_linear.l{l}"),
                    a,
                    false,
                );
            }
            let basis = layer.product.basis_count();
            specs.push((
                TensorSpec {
                    name: format!("interaction.{t}.product"),
                    shape: vec![slots, basis, k],
                    offset: layer.product_offset,
                    len: slots * basis * k,
                },
                InitRule::Normal(1.0 / (basis.max(1) as f64).sqrt()),
            ));
            for (l, m) in layer.m_linear.iter().enumerate() {
                linear(
                    &mut specs,
                    &format!("interaction.{t}.m_linear.l{l}"),
                    m,
                    false,
                );
            }
            if let Some((offset, degrees)) = layer.skip {
                specs.push((
                    TensorSpec {
                        name: format!("interaction.{t}.skip"),
                        shape: vec![slots, degrees, k, k],
                        offset,
                        len: slots * degrees * k * k,
                    },
                    InitRule::Normal(1.0 / (k as f64).sqrt()),
                ));
            }
            match &layer.readout {
                Readout::None => {}
                Readout::Heads(heads) => {
                    let mut head = 0;
                    for (id, _, width) in &self.outputs {
                        for shell in 0..*width {
                            for (n, map) in heads[head].layers.iter().enumerate() {
                                linear(
                                    &mut specs,
                                    &format!("readout.{t}.{id}.{shell}.{n}"),
                                    map,
                                    n == 2,
                                );
                            }
                            head += 1;
                        }
                    }
                }
                Readout::Linear(readout) => {
                    linear(&mut specs, &format!("readout.{t}"), readout, true);
                }
                Readout::Mlp(mlp) => {
                    let last = mlp.layers.len() - 1;
                    for (n, readout) in mlp.layers.iter().enumerate() {
                        linear(&mut specs, &format!("readout.{t}.{n}"), readout, n == last);
                    }
                }
            }
        }
        let mut head = 0;
        for (id, width) in &self.global_outputs {
            for slot in 0..*width {
                for (n, map) in self.global_heads[head].layers.iter().enumerate() {
                    linear(&mut specs, &format!("global.{id}.{slot}.{n}"), map, n == 2);
                }
                head += 1;
            }
        }
        if let Some(density) = &self.density_head {
            let basis = self.architecture.radial_basis;
            specs.push((
                TensorSpec {
                    name: "density.source".to_string(),
                    shape: vec![self.species.len(), 2, basis],
                    offset: density.source_offset,
                    len: self.species.len() * 2 * basis,
                },
                InitRule::Normal(1.0),
            ));
            for (n, map) in density.head.layers.iter().enumerate() {
                linear(&mut specs, &format!("density.{n}"), map, n == 2);
            }
        }
        specs
    }

    /// A model over EVERY element (one species row per element).
    pub fn new(architecture: Architecture, seed: u64) -> Result<Self> {
        let species: Vec<u8> = (1..=MAX_ELEMENT as u8).collect();
        Self::with_species(architecture, &species, seed)
    }

    /// A model whose element-dependent weights have one row per element of
    /// `species` (plus one row shared by every other element), initialized so
    /// the output is EXACTLY zero.
    pub fn with_species(architecture: Architecture, species: &[u8], seed: u64) -> Result<Self> {
        Self::build_with_species(architecture, species, Some(seed), None)
    }

    /// A checkpoint overwrites every parameter. Build and validate the same
    /// layout without drawing millions of normal variates to discard them.
    ///
    /// `parameters` is the number of weights the file declares: a layout that
    /// needs another number is refused before its weights are allocated.
    pub(crate) fn for_checkpoint(
        architecture: Architecture,
        species: &[u8],
        parameters: usize,
    ) -> Result<Self> {
        Self::build_with_species(architecture, species, None, Some(parameters))
    }

    fn build_with_species(
        architecture: Architecture,
        species: &[u8],
        seed: Option<u64>,
        declared: Option<usize>,
    ) -> Result<Self> {
        architecture.validate()?;
        let mut species: Vec<u8> = species.to_vec();
        species.sort_unstable();
        species.dedup();
        if species.is_empty() || species.iter().any(|&z| z == 0 || z as usize > MAX_ELEMENT) {
            return Err(GxtbError::InvalidInput(format!(
                "the NN species list must hold atomic numbers in 1..={MAX_ELEMENT}, got {species:?}"
            )));
        }
        let k = architecture.channels;
        let slots = species.len() + 1;
        let cg = CgTable::new(architecture.lmax);

        let mut cursor = 0usize;
        let embedding_offset = cursor;
        cursor += slots * k;

        let mut outputs = Vec::new();
        let mut global_outputs = Vec::new();
        let mut readout_width = 0usize;
        for entry in implemented_classes() {
            let width = match entry.layout {
                Layout::Atom => 1,
                Layout::AtomShell => SHELLS_PER_ATOM,
                Layout::Global(slots) => {
                    if architecture.global_heads {
                        global_outputs.push((entry.id, slots));
                    }
                    continue;
                }
            };
            outputs.push((entry.id, entry.layout, width));
            readout_width += width;
        }

        let mut interactions = Vec::with_capacity(architecture.layers);
        for t in 0..architecture.layers {
            let input_lmax = architecture.input_lmax(t);
            let output_lmax = architecture.output_lmax(t);
            let mut up = Vec::new();
            for _ in 0..=input_lmax {
                let layer = Linear::without_bias(k, k, cursor);
                cursor += layer.parameter_count();
                up.push(layer);
            }
            let paths: Vec<usize> = cg
                .paths()
                .iter()
                .enumerate()
                .filter(|(_, path)| path.l1 <= input_lmax)
                .map(|(index, _)| index)
                .collect();
            let path_scales: Vec<f64> = paths
                .iter()
                .map(|&index| {
                    let path = &cg.paths()[index];
                    let norm2: f64 = path.entries.iter().map(|e| e.value * e.value).sum();
                    (4.0 * std::f64::consts::PI).sqrt() * ((2 * path.l3 + 1) as f64 / norm2).sqrt()
                        / architecture.avg_neighbors
                })
                .collect();
            let mut widths = vec![architecture.radial_basis];
            widths.extend(std::iter::repeat_n(
                architecture.radial_hidden,
                architecture.radial_depth,
            ));
            widths.push(paths.len() * k);
            let (radial, next) = Mlp::new(&widths, cursor);
            cursor = next;
            let mut a_linear = Vec::new();
            for _ in 0..=architecture.lmax {
                let layer = Linear::without_bias(k, k, cursor);
                cursor += layer.parameter_count();
                a_linear.push(layer);
            }
            let product =
                ProductBasis::shared(architecture.lmax, output_lmax, architecture.correlation);
            let mut product_bases = Vec::with_capacity(product.contractions.len());
            let mut basis_total = 0usize;
            for contraction in &product.contractions {
                product_bases.push(basis_total);
                basis_total += contraction.basis_count;
            }
            let plan = Arc::new(ProductPlan::new(&product));
            let product_offset = cursor;
            cursor += slots * basis_total * k;
            let mut m_linear = Vec::new();
            for _ in 0..=output_lmax {
                let layer = Linear::without_bias(k, k, cursor);
                cursor += layer.parameter_count();
                m_linear.push(layer);
            }
            let skip = {
                let degrees = input_lmax.min(output_lmax) + 1;
                let offset = cursor;
                cursor += slots * degrees * k * k;
                Some((offset, degrees))
            };
            let readout = if architecture.readout_mode == ReadoutMode::FinalIndependent {
                if t + 1 == architecture.layers {
                    let mut heads = Vec::with_capacity(readout_width);
                    for _ in 0..readout_width {
                        let h = architecture.readout_hidden;
                        let (head, next) = Mlp::new(&[k, h, h, 1], cursor);
                        cursor = next;
                        heads.push(head);
                    }
                    Readout::Heads(heads)
                } else {
                    Readout::None
                }
            } else if t + 1 == architecture.layers {
                let (mlp, next) =
                    Mlp::new(&[k, architecture.readout_hidden, readout_width], cursor);
                cursor = next;
                Readout::Mlp(mlp)
            } else {
                let layer = Linear::without_bias(k, readout_width, cursor);
                cursor += layer.parameter_count();
                Readout::Linear(layer)
            };
            interactions.push(InteractionLayer {
                input_lmax,
                output_lmax,
                up,
                paths,
                path_scales,
                radial,
                a_linear,
                product,
                plan,
                product_offset,
                product_bases,
                m_linear,
                skip,
                readout,
            });
        }
        // The global heads come after the encoder and the atom heads, so a
        // model without them is a PREFIX of the same model with them.
        let mut global_heads = Vec::new();
        for (_, slots) in &global_outputs {
            for _ in 0..*slots {
                let h = architecture.readout_hidden;
                let (head, next) = Mlp::new(&[GLOBAL_CONTEXT + k, h, h, 1], cursor);
                cursor = next;
                global_heads.push(head);
            }
        }

        // Last, so that a model without it is a prefix of one with it.
        let density_head = architecture.density_head.then(|| {
            let basis = architecture.radial_basis;
            let source_offset = cursor;
            cursor += species.len() * 2 * basis;
            let h = architecture.readout_hidden;
            let inputs = density::head_inputs(k, basis);
            let (head, next) = Mlp::new(&[inputs, h, h, 1], cursor);
            cursor = next;
            DensityHead {
                source_offset,
                head,
            }
        });
        if let Some(declared) = declared.filter(|&count| count != cursor) {
            return Err(GxtbError::DimensionMismatch {
                context: "GXNN checkpoint".to_string(),
                expected: format!("{cursor} parameters for this architecture"),
                actual: format!("{declared} parameters"),
            });
        }

        let mut model = Self {
            density_head,
            architecture,
            parameters: vec![0.0; cursor],
            covered_elements: species.clone(),
            species,
            embedding_offset,
            interactions,
            outputs,
            global_outputs,
            global_heads,
            cg,
        };
        if let Some(seed) = seed {
            let mut rng = SplitMix64::new(seed);
            for (spec, rule) in model.layout_with_rules() {
                for slot in &mut model.parameters[spec.offset..spec.offset + spec.len] {
                    *slot = match rule {
                        InitRule::Zero => 0.0,
                        InitRule::Normal(scale) => scale * rng.next_normal(),
                    };
                }
            }
        }
        Ok(model)
    }

    /// Total number of trainable parameters (the flat vector's length).
    pub fn parameter_count(&self) -> usize {
        self.parameters.len()
    }

    /// The model's element list (each with its own weight row).
    pub fn species(&self) -> &[u8] {
        &self.species
    }

    /// Species rows: one per listed element plus the shared row.
    fn slot_count(&self) -> usize {
        self.species.len() + 1
    }

    /// The weight row of atomic number `z`.
    fn slot_of(&self, z: u8) -> usize {
        self.species.binary_search(&z).unwrap_or(self.species.len())
    }

    /// Raw outputs per atom, in readout order.
    fn readout_width(&self) -> usize {
        self.outputs.iter().map(|(_, _, width)| width).sum()
    }

    /// Whether this model predicts class `id` (a per-atom class, or a global
    /// one when the model carries global heads).
    pub fn predicts(&self, id: &str) -> bool {
        self.outputs.iter().any(|(output, _, _)| *output == id)
            || self.global_outputs.iter().any(|(output, _)| *output == id)
    }

    /// Whether class `id` cannot move when an atom does: every head of the
    /// class has an all-zero last weight matrix, so its output is the same
    /// constant at every geometry (a head that was never trained is exactly
    /// zero). The derivative chain of such a class is an exact zero, which
    /// spares a caller the slope `∂E/∂x` it would be contracted with.
    ///
    /// Always `false` for the legacy layer-sum readout, whose classes share
    /// their weights.
    pub fn class_is_rigid(&self, id: &str) -> bool {
        let rigid = |head: &Mlp| {
            head.layers.last().is_some_and(|last| {
                last.weights(&self.parameters)
                    .iter()
                    .all(|&weight| weight == 0.0)
            })
        };
        let mut cursor = 0;
        for (output, _, width) in &self.outputs {
            if *output == id {
                return self.interactions.iter().all(|layer| match &layer.readout {
                    Readout::None => true,
                    Readout::Heads(heads) => heads[cursor..cursor + width].iter().all(rigid),
                    Readout::Linear(_) | Readout::Mlp(_) => false,
                });
            }
            cursor += width;
        }
        let mut cursor = 0;
        for (output, width) in &self.global_outputs {
            if *output == id {
                return self
                    .global_heads
                    .get(cursor..cursor + width)
                    .is_none_or(|heads| heads.iter().all(rigid));
            }
            cursor += width;
        }
        true
    }

    /// Whether the model carries global heads at all.
    pub fn has_global_heads(&self) -> bool {
        !self.global_heads.is_empty()
    }

    /// Whether the global heads speak for this structure: the model has them,
    /// there is no cell (a unit-cell sum is not invariant under the choice of
    /// supercell), and every atom's element is covered (the pooled descriptor
    /// would otherwise include an atom the model has no basis for).
    pub fn global_heads_active(&self, molecule: &Molecule) -> bool {
        self.has_global_heads()
            && molecule.cell().is_none()
            && self.uncovered_atoms(molecule).is_empty()
    }

    /// The global heads' input `(Q, M, Σ_i z_i)` from the final scalars
    /// `[atom][channel]`.
    fn global_input(&self, molecule: &Molecule, scalars: &[f64]) -> Vec<f64> {
        let k = self.architecture.channels;
        let mut input = vec![0.0f64; GLOBAL_CONTEXT + k];
        input[0] = f64::from(molecule.total_charge());
        input[1] = f64::from(molecule.spin_multiplicity());
        for atom in scalars.chunks_exact(k) {
            for (slot, value) in input[GLOBAL_CONTEXT..].iter_mut().zip(atom) {
                *slot += value;
            }
        }
        input
    }

    /// Predict parameter shifts for a molecule.
    pub fn predict(&self, molecule: &Molecule) -> Result<NnParameterShifts> {
        let (shifts, _) = self.forward(molecule, false)?;
        Ok(shifts)
    }

    /// Forward pass. When `keep_cache` the intermediates needed by
    /// [`Self::backward`] are retained.
    pub fn forward(
        &self,
        molecule: &Molecule,
        keep_cache: bool,
    ) -> Result<(NnParameterShifts, ForwardCache)> {
        let _scope = crate::profiler::profile_scope("nn.forward");
        let atoms = molecule.len();
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let basis = BesselBasis::new(self.architecture.radial_basis, self.architecture.cutoff);
        let slots: Vec<usize> = molecule
            .atoms()
            .iter()
            .map(|atom| self.slot_of(atom.atomic_number))
            .collect();

        // Layer-0 input: the species embedding, scalars only.
        let mut features = vec![0.0f64; atoms * k];
        for (atom, &slot) in slots.iter().enumerate() {
            let row = self.embedding_offset + slot * k;
            features[atom * k..(atom + 1) * k].copy_from_slice(&self.parameters[row..row + k]);
        }

        let edges = {
            let _scope = crate::profiler::profile_scope("nn.forward.build_edges");
            self.build_edges(molecule, &basis)?
        };
        crate::profiler::record_batch("nn.forward.edge", edges.len() as u64, Duration::ZERO);
        let mut cache = ForwardCache::default();
        let mut raw = vec![0.0f64; atoms * self.readout_width()];

        // design §12 (NN-xTB performance) step 3: every dense map is a row-stacked product over
        // atoms (or edges) and every per-atom / per-edge sweep runs in
        // parallel, with each atom's sums accumulated in the serial order —
        // the edges are built target-major, so a target's edges are one
        // contiguous range in build order.
        let target_ranges = edge_ranges_by_target(&edges, atoms)?;
        let timed = crate::profiler::profile_enabled();
        let radial_input: Vec<f64> = edges
            .iter()
            .flat_map(|e| e.radial.iter().copied())
            .collect();
        for layer in &self.interactions {
            let input_components = component_count(layer.input_lmax);
            let output_components = component_count(layer.output_lmax);

            // h̃ = W_up h, per degree.
            let lifted = mix_channels(
                &layer.up,
                &self.parameters,
                &features,
                atoms,
                input_components,
                k,
            );

            // R(r) for every edge at once. Wide widths stop at the last hidden
            // activation: the wide last layer (`paths × k` outputs per edge)
            // is applied per target atom inside the message sweep below, into
            // a reused per-thread block, so the `edges × paths × k` weights
            // are never materialized.
            let fused = self.fused_edges();
            let start = timed.then(Instant::now);
            let (radial_flat, mut radial_cache, radial_hidden) = if fused {
                let (hidden, cache) =
                    layer
                        .radial
                        .forward_rows_hidden(&self.parameters, &radial_input, keep_cache);
                (Vec::new(), cache, hidden)
            } else {
                let (flat, cache) =
                    layer
                        .radial
                        .forward_rows(&self.parameters, &radial_input, keep_cache);
                (flat, cache, Vec::new())
            };
            crate::profiler::record_batch(
                "nn.forward.radial",
                edges.len() as u64,
                start.map_or(Duration::ZERO, |s| s.elapsed()),
            );

            // A = (1/n̄) Σ_j R(r) (h̃_j ⊗ Y(r̂)), one target atom per task.
            let paths_k = layer.radial.out_features();
            let last = &layer.radial.layers[layer.radial.layers.len() - 1];
            let hidden_width = last.in_features;
            // The entries sorted by output slot: a run of one slot's entries
            // accumulates its A block in registers (wide, fused sweep).
            let (message_entries, message_keys) = if fused {
                self.sorted_entries(layer, |entry| entry.3)
            } else {
                (Vec::new(), Vec::new())
            };
            let start = timed.then(Instant::now);
            let mut a_features = vec![0.0f64; atoms * components * k];
            if fused {
                // Consecutive target atoms grouped to at least `EDGE_GROUP`
                // edges per task: one radial last-layer product per group
                // (the edges are target-major, so a group's rows are one
                // contiguous range), then each atom's edges swept into its
                // own block in edge order.
                let groups = atom_groups(target_ranges.iter().map(|range| range.len()), EDGE_GROUP);
                let blocks = split_atom_rows(&mut a_features, &groups, components * k);
                blocks
                    .into_par_iter()
                    .zip(groups.par_iter())
                    .for_each(|(block, group)| {
                        let rows =
                            target_ranges[group.start].start..target_ranges[group.end - 1].end;
                        with_scratch(rows.len() * paths_k, |weights| {
                            let gemm =
                                crate::profiler::profile_scope("nn.forward.message.radial_last");
                            last.forward_rows_seq(
                                &self.parameters,
                                &radial_hidden[rows.start * hidden_width..rows.end * hidden_width],
                                weights,
                            );
                            drop(gemm);
                            let _sweep = crate::profiler::profile_scope("nn.forward.message.sweep");
                            let mut coefficients = vec![0.0f64; message_entries.len()];
                            let width = input_components * k;
                            for (offset, atom) in group.clone().enumerate() {
                                let target = &mut block
                                    [offset * components * k..(offset + 1) * components * k];
                                for edge_index in target_ranges[atom].clone() {
                                    let edge = &edges[edge_index];
                                    let row = edge_index - rows.start;
                                    for (coefficient, entry) in
                                        coefficients.iter_mut().zip(&message_entries)
                                    {
                                        *coefficient = entry.4 * edge.harmonics[entry.2];
                                    }
                                    super::simd::edge_message(
                                        &message_keys,
                                        &coefficients,
                                        &weights[row * paths_k..(row + 1) * paths_k],
                                        &lifted[edge.source * width..(edge.source + 1) * width],
                                        k,
                                        target,
                                    );
                                }
                            }
                        });
                    });
            } else {
                a_features
                    .par_chunks_mut(components * k)
                    .zip(target_ranges.par_iter())
                    .for_each(|(target, range)| {
                        for edge_index in range.clone() {
                            self.accumulate_edge(
                                layer,
                                &edges[edge_index],
                                &lifted,
                                input_components,
                                &radial_flat[edge_index * paths_k..(edge_index + 1) * paths_k],
                                target,
                            );
                        }
                    });
            }
            crate::profiler::record_batch(
                "nn.forward.message",
                edges.len() as u64,
                start.map_or(Duration::ZERO, |s| s.elapsed()),
            );
            if fused && keep_cache {
                // The last layer's input, as `forward_rows` would have kept it.
                radial_cache.inputs.push(radial_hidden);
            }

            // Â = W_A A, per degree.
            let mixed = mix_channels(
                &layer.a_linear,
                &self.parameters,
                &a_features,
                atoms,
                components,
                k,
            );

            // m = Σ W_{z,ν,L,η} B^{ν,L}_η(Â), one atom per task.
            let product_scope = crate::profiler::profile_scope("nn.forward.product");
            let mut messages = vec![0.0f64; atoms * output_components * k];
            messages
                .par_chunks_mut(output_components * k)
                .zip(mixed.par_chunks(components * k))
                .zip(slots.par_iter())
                .for_each(|((out, atom_mixed), &slot)| {
                    self.contract(layer, slot, atom_mixed, out);
                });
            drop(product_scope);

            // h' = W_m m + W_skip h.
            let mut next = mix_channels(
                &layer.m_linear,
                &self.parameters,
                &messages,
                atoms,
                output_components,
                k,
            );
            if let Some((offset, degrees)) = layer.skip {
                let block = SkipBlock {
                    parameters: &self.parameters,
                    offset,
                    degrees,
                    slots: &slots,
                    input_components,
                    output_components,
                    k,
                };
                skip_forward(block, &features, &mut next);
            }

            // x += R_t(scalars of h').
            let readout_scope = crate::profiler::profile_scope("nn.forward.readout");
            let mut readout_caches = Vec::new();
            let mut head_caches = Vec::new();
            let width = self.readout_width();
            match &layer.readout {
                Readout::None => {}
                Readout::Heads(heads) => {
                    // Every head over every atom's scalars at once, the heads
                    // in parallel (independent MLPs), placed in head order.
                    let scalars = gather_scalars(&next, atoms, output_components, k);
                    let evaluated: Vec<(Vec<f64>, MlpRowsCache)> = heads
                        .par_iter()
                        .take(width)
                        .map(|head| head.forward_rows(&self.parameters, &scalars, keep_cache))
                        .collect();
                    for (h, (values, head_cache)) in evaluated.into_iter().enumerate() {
                        for (atom, value) in values.iter().enumerate() {
                            raw[atom * width + h] = *value;
                        }
                        if keep_cache {
                            head_caches.push(head_cache);
                        }
                    }
                }
                Readout::Linear(readout) => {
                    for atom in 0..atoms {
                        let scalars = &next[atom * output_components * k..][..k];
                        let mut value = vec![0.0; width];
                        readout.forward(&self.parameters, scalars, &mut value);
                        for (slot, v) in raw[atom * width..(atom + 1) * width].iter_mut().zip(value)
                        {
                            *slot += v;
                        }
                    }
                }
                Readout::Mlp(mlp) => {
                    for atom in 0..atoms {
                        let scalars = &next[atom * output_components * k..][..k];
                        let mut mlp_cache = Vec::new();
                        let value = mlp.forward_maybe_cached(
                            &self.parameters,
                            scalars,
                            &mut mlp_cache,
                            keep_cache,
                        );
                        for (slot, v) in raw[atom * width..(atom + 1) * width].iter_mut().zip(value)
                        {
                            *slot += v;
                        }
                        if keep_cache {
                            readout_caches.push(mlp_cache);
                        }
                    }
                }
            }

            drop(readout_scope);
            if keep_cache {
                cache.layers.push(LayerCache {
                    input: features.clone(),
                    lifted,
                    a_features,
                    mixed,
                    messages,
                    output: next.clone(),
                    radial_cache,
                    radial_weights: radial_flat,
                    head_caches,
                    readout_caches,
                });
            }
            features = next;
        }
        let density = self.density_functional(molecule, &features, &edges);
        if keep_cache {
            cache.edges = edges;
        }

        // The global heads read the final scalars summed over the structure.
        let mut global_values: Vec<Vec<f64>> = Vec::new();
        if self.global_heads_active(molecule) {
            let input = self.global_input(molecule, &features);
            let mut head = 0;
            for (_, slots) in &self.global_outputs {
                let mut values = Vec::with_capacity(*slots);
                for _ in 0..*slots {
                    let mut head_cache = Vec::new();
                    values.push(
                        self.global_heads[head].forward_maybe_cached(
                            &self.parameters,
                            &input,
                            &mut head_cache,
                            keep_cache,
                        )[0],
                    );
                    if keep_cache {
                        cache.global.push(head_cache);
                    }
                    head += 1;
                }
                global_values.push(values);
            }
        }

        let mut shifts = NnParameterShifts::zeros(atoms, SHELLS_PER_ATOM);
        let width = self.readout_width();
        let mut per_class: Vec<Vec<f64>> = self
            .outputs
            .iter()
            .map(|(_, layout, _)| vec![0.0; layout.width(atoms, SHELLS_PER_ATOM)])
            .collect();
        for atom in 0..atoms {
            let mut cursor = 0usize;
            for (index, (_, _, class_width)) in self.outputs.iter().enumerate() {
                // `outputs` holds the per-atom classes only: `class_width` is
                // 1 (per atom) or SHELLS_PER_ATOM (per atom-shell).
                for offset in 0..*class_width {
                    let slot = atom * class_width + offset;
                    per_class[index][slot] = raw[atom * width + cursor + offset];
                }
                cursor += class_width;
            }
        }
        for ((id, _, _), values) in self.outputs.iter().zip(per_class) {
            shifts.set(id, values)?;
        }
        for ((id, _), values) in self.global_outputs.iter().zip(global_values) {
            shifts.set(id, values)?;
        }
        shifts.set_density(density.map(Arc::new))?;
        // Elements the model does not speak for fall back to baseline g-xTB
        // rather than extrapolating a descriptor there is no basis for.
        let uncovered = self.uncovered_atoms(molecule);
        if !uncovered.is_empty() {
            shifts.zero_atoms(&uncovered);
        }
        Ok((shifts, cache))
    }

    /// Whether the model has the head that reads charges and spin moments.
    pub fn has_density_head(&self) -> bool {
        self.density_head.is_some()
    }

    /// The element row of every atom; `None` outside the training set.
    fn covered_slots(&self, molecule: &Molecule) -> Vec<Option<usize>> {
        molecule
            .atoms()
            .iter()
            .map(|atom| {
                self.covered_elements
                    .contains(&atom.atomic_number)
                    .then(|| self.slot_of(atom.atomic_number))
            })
            .collect()
    }

    /// The neighbours the density head sums over among the edges
    /// `(target, source)`, each with the offset of its element's weights.
    fn density_neighbours(
        &self,
        density: &DensityHead,
        slots: &[Option<usize>],
        edges: &[(usize, usize)],
    ) -> Vec<(Neighbour, usize)> {
        let row = 2 * self.architecture.radial_basis;
        edges
            .iter()
            .enumerate()
            .filter_map(|(edge, &(target, source))| {
                slots[target]?;
                let offset = density.source_offset + slots[source]? * row;
                Some((
                    Neighbour {
                        target,
                        source,
                        edge,
                    },
                    offset,
                ))
            })
            .collect()
    }

    /// The density head at the geometry whose final features are given.
    fn density_functional(
        &self,
        molecule: &Molecule,
        features: &[f64],
        edges: &[Edge],
    ) -> Option<DensityFunctional> {
        let density = self.density_head.as_ref()?;
        let (k, basis) = (self.architecture.channels, self.architecture.radial_basis);
        let atoms = molecule.len();
        let slot = self.covered_slots(molecule);
        let ends: Vec<(usize, usize)> = edges.iter().map(|e| (e.target, e.source)).collect();
        let (neighbours, offsets): (Vec<_>, Vec<_>) = self
            .density_neighbours(density, &slot, &ends)
            .into_iter()
            .unzip();
        let mut rows = Vec::with_capacity(neighbours.len() * 2 * basis);
        for (neighbour, offset) in neighbours.iter().zip(offsets) {
            let (weights, radial) = (&self.parameters[offset..], &edges[neighbour.edge].radial);
            rows.extend((0..2 * basis).map(|i| weights[i] * radial[i % basis]));
        }
        let widths: Vec<usize> = std::iter::once(density.head.in_features())
            .chain(density.head.layers.iter().map(|layer| layer.out_features))
            .collect();
        let start = density.head.layers[0].offset;
        let (head, len) = Mlp::new(&widths, 0);
        Some(DensityFunctional {
            active: slot.iter().map(Option::is_some).collect(),
            scalars: gather_scalars(features, atoms, features.len() / (atoms * k), k),
            channels: k,
            basis,
            neighbours,
            rows,
            weights: self.parameters[start..start + len].to_vec(),
            head,
        })
    }

    fn uncovered_atoms(&self, molecule: &Molecule) -> Vec<usize> {
        (0..molecule.len())
            .filter(|&atom| {
                !self
                    .covered_elements
                    .contains(&molecule.atoms()[atom].atomic_number)
            })
            .collect()
    }

    /// One edge's contribution to the A-features of its target; `a_target` is
    /// the target atom's own `[component][k]` block.
    fn accumulate_edge(
        &self,
        layer: &InteractionLayer,
        edge: &Edge,
        lifted: &[f64],
        input_components: usize,
        weights: &[f64],
        a_target: &mut [f64],
    ) {
        let k = self.architecture.channels;
        for (p, &path_index) in layer.paths.iter().enumerate() {
            let path = &self.cg.paths()[path_index];
            let scale = layer.path_scales[p];
            let w = &weights[p * k..(p + 1) * k];
            for entry in &path.entries {
                let harmonic = edge.harmonics[degree_offset(path.l2) + entry.m2];
                if harmonic == 0.0 {
                    continue;
                }
                let coefficient = scale * entry.value * harmonic;
                let source =
                    (edge.source * input_components + degree_offset(path.l1) + entry.m1) * k;
                let target = (degree_offset(path.l3) + entry.m3) * k;
                if k >= NARROW_CHANNELS {
                    super::simd::scaled_triple_axpy(
                        coefficient,
                        w,
                        &lifted[source..source + k],
                        &mut a_target[target..target + k],
                    );
                    continue;
                }
                for channel in 0..k {
                    a_target[target + channel] +=
                        coefficient * w[channel] * lifted[source + channel];
                }
            }
        }
    }

    /// The symmetric contraction of ONE atom: `mixed` is `[component][k]`,
    /// `messages` `[output component][k]`.
    fn contract(&self, layer: &InteractionLayer, slot: usize, mixed: &[f64], messages: &mut [f64]) {
        let k = self.architecture.channels;
        let basis_total = layer.product.basis_count();
        let row = layer.product_offset + slot * basis_total * k;
        if k >= NARROW_CHANNELS {
            // Wide: the planned monomials (each read monomial formed once,
            // bit-identically), one channel block at a time so the block's
            // monomials stay in cache; every entry then adds the same terms
            // in the same order as the per-contraction loop below.
            let plan = &layer.plan;
            let block = PRODUCT_BLOCK.min(k);
            with_scratch(plan.monomials.len() * block, |values| {
                for start in (0..k).step_by(block) {
                    let width = block.min(k - start);
                    let values = &mut values[..plan.monomials.len() * width];
                    plan_values(plan, mixed, k, start, width, values);
                    let rows = product_rows(layer, |degree, m, eta, index| {
                        (
                            (degree + m) * k + start,
                            row + eta * k + start,
                            index * width,
                        )
                    });
                    super::simd::triple_rows(&rows, &self.parameters, values, messages, width);
                }
            });
            return;
        }
        let mut monomials = Vec::new();
        for (contraction, &base) in layer.product.contractions.iter().zip(&layer.product_bases) {
            monomial_values(contraction, mixed, k, &mut monomials);
            let out = degree_offset(contraction.degree);
            for entry in &contraction.entries {
                let weights = &self.parameters[row + (base + entry.eta) * k..][..k];
                let values = &monomials[entry.monomial * k..][..k];
                let target = &mut messages[(out + entry.m) * k..][..k];
                for channel in 0..k {
                    target[channel] += entry.value * weights[channel] * values[channel];
                }
            }
        }
    }

    /// The neighbour graph: one directed edge per (target, source, image)
    /// within the cutoff.
    ///
    /// Under a cell the graph runs over EVERY lattice image of every atom
    /// within `rc`, including the atom's own images, with the translation
    /// carried on the edge (see [`Edge::shift`]). Without a cell the image
    /// list is absent and the displacement is `r_source − r_target` verbatim.
    ///
    /// An atom outside [`Self::covered_elements`] has no edge: its species row
    /// holds no training, so a neighbour that read it would get shifts that
    /// depend on the initial weights. The covered atoms are predicted as if it
    /// were absent. A listed element without coverage ([`Self::grow`]) counts
    /// as outside, because its row starts as the shared one.
    fn build_edges(&self, molecule: &Molecule, basis: &BesselBasis) -> Result<Vec<Edge>> {
        let atoms = molecule.len();
        let mut edges = Vec::new();
        let components = self.architecture.components();
        let images = match molecule.cell() {
            Some(cell) => Some(crate::periodic::lattice_translations_within(
                cell,
                self.architecture.cutoff,
                crate::periodic::pair_margin(cell, molecule.atoms()),
            )?),
            None => None,
        };
        let covered: Vec<bool> = self
            .covered_slots(molecule)
            .iter()
            .map(Option::is_some)
            .collect();
        for i in 0..atoms {
            for j in 0..atoms {
                if !(covered[i] && covered[j]) {
                    continue;
                }
                let a = molecule.atoms()[i].position;
                let b = molecule.atoms()[j].position;
                match &images {
                    None => {
                        if i == j {
                            continue;
                        }
                        let delta = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                        if let Some(edge) =
                            self.edge_from_delta(i, j, None, delta, basis, components)?
                        {
                            edges.push(edge);
                        }
                    }
                    Some(images) => {
                        for image in images {
                            // The atom's own HOME image is not a neighbour of
                            // itself; every OTHER image of it is.
                            if i == j && image.is_home() {
                                continue;
                            }
                            let t = image.translation;
                            let delta =
                                [b[0] + t[0] - a[0], b[1] + t[1] - a[1], b[2] + t[2] - a[2]];
                            if let Some(edge) =
                                self.edge_from_delta(i, j, Some(t), delta, basis, components)?
                            {
                                edges.push(edge);
                            }
                        }
                    }
                }
            }
        }
        Ok(edges)
    }

    /// One edge's radial and angular features, or `None` when the pair is
    /// outside the cutoff.
    fn edge_from_delta(
        &self,
        target: usize,
        source: usize,
        shift: Option<[f64; 3]>,
        delta: [f64; 3],
        basis: &BesselBasis,
        components: usize,
    ) -> Result<Option<Edge>> {
        let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if distance >= self.architecture.cutoff {
            return Ok(None);
        }
        // EXACTLY coincident atoms have no direction to evaluate Y_lm(r̂) on:
        // the unit vector would be 0/0 = NaN and flow silently into every
        // shift. Refuse the geometry instead.
        if distance == 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "NN-xTB: atoms {target} and {source} are exactly coincident (image \
                 {shift:?}), so the edge direction between them is undefined"
            )));
        }
        let mut radial = vec![0.0; self.architecture.radial_basis];
        basis.evaluate(distance, &mut radial);
        let unit = [
            delta[0] / distance,
            delta[1] / distance,
            delta[2] / distance,
        ];
        let mut harmonics = vec![0.0; components];
        spherical_harmonics(unit, self.architecture.lmax, &mut harmonics);
        let (gate, _) = basis.message_gate(distance);
        for harmonic in &mut harmonics {
            *harmonic *= gate;
        }
        Ok(Some(Edge {
            target,
            source,
            shift,
            radial,
            harmonics,
        }))
    }
}

impl NnModel {
    /// Grow this model into the larger architecture `target` WITHOUT changing
    /// what it predicts: the MACE hierarchy made systematically improvable.
    ///
    /// Every knob MACE improves along is nested — `channels`, `lmax`,
    /// `hidden_lmax`, `correlation`, `radial_basis`, `radial_hidden`,
    /// `readout_hidden` and the species list may only grow — so the smaller
    /// model is exactly a sub-model of the larger one: its weights are copied
    /// into their places, every weight that would carry a NEW component
    /// (channel, degree, basis polynomial, hidden unit, radial input, edge
    /// path) into an OLD one is set to zero, and the rest keep their fresh
    /// initialization. At the moment of growth the predictions are the
    /// small model's (to the round-off of the recomputed product basis,
    /// `tests::growing_preserves_every_prediction`); zero connecting weights can delay upstream gradients until later
    /// steps. Growth preserves the initial function; optimization is not
    /// guaranteed to improve either the training or validation error. Contraction
    /// weights are matched by each basis polynomial's degree multiset and
    /// index (`symmetric::Contraction::eta_keys`), which do not depend on
    /// the size. A new element's rows start as the small model's shared row,
    /// which is what atoms of that element used before.
    ///
    /// Not nested, so refused by name: a different number of layers (the
    /// last layer's MLP readout has no linear-readout equivalent), a different
    /// radial MLP depth (SiLU has no identity), a different cutoff, and a
    /// smaller value of any growing knob. `avg_neighbors` is the source's: it
    /// is a normalization of the trained weights, not a capacity.
    pub fn grow(&self, target: &Architecture, species: &[u8], seed: u64) -> Result<NnModel> {
        let source = &self.architecture;
        if target.readout_mode != source.readout_mode {
            return Err(GxtbError::InvalidInput(
                "cannot grow across readout modes".into(),
            ));
        }
        if source.global_heads && !target.global_heads {
            return Err(GxtbError::InvalidInput(
                "cannot grow the NN model: 'global_heads' would be dropped, and a model without \
                 the global heads does not contain the source as a sub-model"
                    .into(),
            ));
        }
        let mut target = target.clone();
        target.avg_neighbors = source.avg_neighbors;
        if source.density_head && !target.density_head {
            return Err(GxtbError::InvalidInput(
                "cannot grow the NN model: 'density_head' would be dropped".into(),
            ));
        }
        for (name, same) in [
            ("layers", source.layers == target.layers),
            ("radial_depth", source.radial_depth == target.radial_depth),
            ("cutoff", source.cutoff.to_bits() == target.cutoff.to_bits()),
        ] {
            if !same {
                return Err(GxtbError::InvalidInput(format!(
                    "cannot grow the NN model: '{name}' differs between the source and the \
                     target, and a model with a different {name} does not contain the source \
                     as a sub-model. Grow along channels, lmax, hidden_lmax, correlation, \
                     radial_basis, radial_hidden and readout_hidden"
                )));
            }
        }
        for (name, from, to) in [
            ("lmax", source.lmax, target.lmax),
            ("hidden_lmax", source.hidden_lmax, target.hidden_lmax),
            ("correlation", source.correlation, target.correlation),
            ("channels", source.channels, target.channels),
            ("radial_basis", source.radial_basis, target.radial_basis),
            ("radial_hidden", source.radial_hidden, target.radial_hidden),
            (
                "readout_hidden",
                source.readout_hidden,
                target.readout_hidden,
            ),
        ] {
            if to < from {
                return Err(GxtbError::InvalidInput(format!(
                    "cannot grow the NN model: '{name}' would shrink from {from} to {to}"
                )));
            }
        }
        if source.density_head
            && (source.channels, source.radial_basis) != (target.channels, target.radial_basis)
        {
            return Err(GxtbError::InvalidInput(
                "cannot grow the NN model: 'density_head' reads the channels and radial \
                 functions, which must stay the same"
                    .into(),
            ));
        }
        let mut all_species: Vec<u8> = species.to_vec();
        all_species.extend(self.species.iter().copied());
        let mut grown = NnModel::with_species(target, &all_species, seed)?;
        // Allocating a species row is not evidence of training coverage.
        // Enabling a previously masked output would change the prediction.
        grown.covered_elements = self.covered_elements.clone();

        let (ko, kn) = (source.channels, grown.architecture.channels);
        // The source row each target species row starts from.
        let slot_source: Vec<usize> = (0..grown.slot_count())
            .map(|slot| match grown.species.get(slot) {
                Some(z) => self.slot_of(*z),
                None => self.species.len(),
            })
            .collect();
        let old = &self.parameters;
        let mut new = std::mem::take(&mut grown.parameters);

        for (slot, &from) in slot_source.iter().enumerate() {
            for c in 0..ko {
                new[grown.embedding_offset + slot * kn + c] =
                    old[self.embedding_offset + from * ko + c];
            }
        }
        // `[k, k]` channel mixing: copy the old block, cut new -> old.
        let square = |new: &mut [f64], from: &Linear, to: &Linear| {
            for row in 0..ko {
                for col in 0..kn {
                    new[to.offset + row * kn + col] = if col < ko {
                        old[from.offset + row * ko + col]
                    } else {
                        0.0
                    };
                }
            }
        };
        // A dense layer whose first `rows_old` outputs and `cols_old` inputs
        // are the source's: copy that block and its biases, cut new -> old.
        let dense = |new: &mut [f64], from: &Linear, to: &Linear, rows_old: usize| {
            let (cols_old, cols_new) = (from.in_features, to.in_features);
            for row in 0..rows_old {
                for col in 0..cols_new {
                    new[to.offset + row * cols_new + col] = if col < cols_old {
                        old[from.offset + row * cols_old + col]
                    } else {
                        0.0
                    };
                }
                if from.use_bias && to.use_bias {
                    new[to.offset + to.out_features * cols_new + row] =
                        old[from.offset + from.out_features * cols_old + row];
                }
            }
        };

        for (t, (lo, ln)) in self
            .interactions
            .iter()
            .zip(&grown.interactions)
            .enumerate()
        {
            for (l, from) in lo.up.iter().enumerate() {
                square(&mut new, from, &ln.up[l]);
            }
            // The radial MLP: hidden layers widen; the output rows are
            // (path, channel), matched by the path's (l1, l2, l3).
            let depth = lo.radial.layers.len();
            for n in 0..depth - 1 {
                dense(
                    &mut new,
                    &lo.radial.layers[n],
                    &ln.radial.layers[n],
                    lo.radial.layers[n].out_features,
                );
            }
            let (from, to) = (&lo.radial.layers[depth - 1], &ln.radial.layers[depth - 1]);
            let (hidden_old, hidden_new) = (from.in_features, to.in_features);
            for (p_new, &path_new) in ln.paths.iter().enumerate() {
                let key = {
                    let path = &grown.cg.paths()[path_new];
                    (path.l1, path.l2, path.l3)
                };
                let p_old = lo.paths.iter().position(|&index| {
                    let path = &self.cg.paths()[index];
                    (path.l1, path.l2, path.l3) == key
                });
                for c in 0..kn {
                    let row = p_new * kn + c;
                    let bias = to.offset + to.out_features * hidden_new + row;
                    match p_old {
                        // A new path must not reach the old A-features.
                        None if c < ko => {
                            new[to.offset + row * hidden_new..to.offset + (row + 1) * hidden_new]
                                .fill(0.0);
                            new[bias] = 0.0;
                        }
                        Some(p_old) if c < ko => {
                            let source_row = p_old * ko + c;
                            for col in 0..hidden_new {
                                new[to.offset + row * hidden_new + col] = if col < hidden_old {
                                    old[from.offset + source_row * hidden_old + col]
                                } else {
                                    0.0
                                };
                            }
                            new[bias] =
                                old[from.offset + from.out_features * hidden_old + source_row];
                        }
                        _ => {}
                    }
                }
            }
            for (l, from) in lo.a_linear.iter().enumerate() {
                square(&mut new, from, &ln.a_linear[l]);
            }
            // The contraction, matched by (ν, L, degree multiset, index).
            let mut old_eta = std::collections::HashMap::new();
            for (contraction, &base) in lo.product.contractions.iter().zip(&lo.product_bases) {
                for (eta, key) in contraction.eta_keys.iter().enumerate() {
                    old_eta.insert(
                        (contraction.order, contraction.degree, key.clone()),
                        base + eta,
                    );
                }
            }
            let (basis_old, basis_new) = (lo.product.basis_count(), ln.product.basis_count());
            for (contraction, &base) in ln.product.contractions.iter().zip(&ln.product_bases) {
                for (eta, key) in contraction.eta_keys.iter().enumerate() {
                    let mapped = old_eta.get(&(contraction.order, contraction.degree, key.clone()));
                    for (slot, &from_slot) in slot_source.iter().enumerate() {
                        let target_row = ln.product_offset + (slot * basis_new + base + eta) * kn;
                        for c in 0..ko {
                            new[target_row + c] = match mapped {
                                Some(&eta_old) => {
                                    old[lo.product_offset
                                        + (from_slot * basis_old + eta_old) * ko
                                        + c]
                                }
                                None => 0.0,
                            };
                        }
                    }
                }
            }
            for (l, from) in lo.m_linear.iter().enumerate() {
                square(&mut new, from, &ln.m_linear[l]);
            }
            if let (Some((from, degrees_old)), Some((to, degrees_new))) = (lo.skip, ln.skip) {
                for (slot, &from_slot) in slot_source.iter().enumerate() {
                    for l in 0..degrees_old {
                        let target = to + ((slot * degrees_new + l) * kn) * kn;
                        let source_block = from + ((from_slot * degrees_old + l) * ko) * ko;
                        for row in 0..ko {
                            for col in 0..kn {
                                new[target + row * kn + col] = if col < ko {
                                    old[source_block + row * ko + col]
                                } else {
                                    0.0
                                };
                            }
                        }
                    }
                }
            }
            match (&lo.readout, &ln.readout) {
                (Readout::None, Readout::None) => {}
                (Readout::Heads(from), Readout::Heads(to)) => {
                    for (a, b) in from.iter().zip(to) {
                        for (la, lb) in a.layers.iter().zip(&b.layers) {
                            dense(&mut new, la, lb, la.out_features);
                        }
                    }
                }
                (Readout::Linear(from), Readout::Linear(to)) => {
                    dense(&mut new, from, to, from.out_features);
                }
                (Readout::Mlp(from), Readout::Mlp(to)) => {
                    dense(
                        &mut new,
                        &from.layers[0],
                        &to.layers[0],
                        from.layers[0].out_features,
                    );
                    dense(
                        &mut new,
                        &from.layers[1],
                        &to.layers[1],
                        from.layers[1].out_features,
                    );
                }
                _ => {
                    return Err(GxtbError::InvalidInput(format!(
                        "cannot grow the NN model: layer {t}'s readout changes kind"
                    )));
                }
            }
        }
        // The global heads: `(Q, M)` lead the input, so the old pooled
        // channels keep their columns and the new ones start cut. A source
        // without global heads leaves the target's fresh heads, whose zero
        // last layer predicts exactly zero — the source's baseline.
        if !self.global_heads.is_empty() {
            for (from, to) in self.global_heads.iter().zip(&grown.global_heads) {
                for (la, lb) in from.layers.iter().zip(&to.layers) {
                    dense(&mut new, la, lb, la.out_features);
                }
            }
        }
        if let (Some(from), Some(to)) = (&self.density_head, &grown.density_head) {
            let row = 2 * source.radial_basis;
            for (slot, z) in grown.species.iter().enumerate() {
                if let Ok(old_slot) = self.species.binary_search(z) {
                    new[to.source_offset + slot * row..][..row]
                        .copy_from_slice(&old[from.source_offset + old_slot * row..][..row]);
                }
            }
            for (la, lb) in from.head.layers.iter().zip(&to.head.layers) {
                dense(&mut new, la, lb, la.out_features);
            }
        }
        grown.parameters = new;
        Ok(grown)
    }
}

/// The degree of flat component `c`.
fn degree_of(component: usize) -> usize {
    let mut l = 0;
    while (l + 1) * (l + 1) <= component {
        l += 1;
    }
    l
}

/// Every entry of a layer's product as `(out, x, y, value)` row offsets for
/// [`super::simd::triple_rows`], in contraction and entry order: `offsets`
/// maps `(output degree offset, M, basis row η + block base, plan index)`.
fn product_rows(
    layer: &InteractionLayer,
    offsets: impl Fn(usize, usize, usize, usize) -> (usize, usize, usize),
) -> Vec<(usize, usize, usize, f64)> {
    let mut rows = Vec::new();
    for ((contraction, &base), planned) in layer
        .product
        .contractions
        .iter()
        .zip(&layer.product_bases)
        .zip(&layer.plan.entry_monomials)
    {
        let degree = degree_offset(contraction.degree);
        for (entry, &index) in contraction.entries.iter().zip(planned) {
            let (o, a, b) = offsets(degree, entry.m, base + entry.eta, index);
            rows.push((o, a, b, entry.value));
        }
    }
    rows
}

/// Channels per block of the planned products: a block's monomials
/// (`≤ 952 × 64` values at the unified shape) stay in L2.
const PRODUCT_BLOCK: usize = 64;

/// The planned monomials of channels `start..start + width`, `[monomial][width]`
/// (`mixed` is one atom's `[component][k]`): a copy at order 1, then prefix
/// times last factor — the per-contraction multiplication order, so each value
/// is bit-identical to [`monomial_values`]'.
fn plan_values(
    plan: &ProductPlan,
    mixed: &[f64],
    k: usize,
    start: usize,
    width: usize,
    values: &mut [f64],
) {
    for (index, monomial) in plan.monomials.iter().enumerate() {
        let (done, rest) = values.split_at_mut(index * width);
        let target = &mut rest[..width];
        let factor = &mixed[monomial.last * k + start..][..width];
        match monomial.prefix {
            None => target.copy_from_slice(factor),
            Some(prefix) => {
                target.copy_from_slice(&done[prefix * width..(prefix + 1) * width]);
                super::simd::mul_assign(target, factor);
            }
        }
    }
}

/// Every monomial of `contraction` per channel, `[monomial][k]`.
fn monomial_values(
    contraction: &super::symmetric::Contraction,
    mixed: &[f64],
    k: usize,
    out: &mut Vec<f64>,
) {
    out.clear();
    out.resize(contraction.monomials.len() * k, 1.0);
    for (index, monomial) in contraction.monomials.iter().enumerate() {
        let target = &mut out[index * k..(index + 1) * k];
        for &a in &monomial[..contraction.order] {
            let factor = &mixed[a * k..(a + 1) * k];
            for (value, f) in target.iter_mut().zip(factor) {
                *value *= f;
            }
        }
    }
}

/// One directed edge, with its precomputed radial and angular features.
#[derive(Clone, Debug, Default)]
pub struct Edge {
    /// Atom receiving the message.
    pub target: usize,
    /// Atom the message comes from.
    pub source: usize,
    /// The lattice translation applied to the SOURCE atom, or `None` on a
    /// molecular graph (which selects the molecular displacement expression
    /// verbatim). Under a cell the displacement is `r_source + T − r_target`
    /// with `T` constant, so a force on an image is a force on its home atom.
    pub shift: Option<[f64; 3]>,
    /// Enveloped Bessel features of the edge length.
    pub radial: Vec<f64>,
    /// Real spherical harmonics weighted by the cutoff of the complete message.
    pub harmonics: Vec<f64>,
}

impl Edge {
    /// `Δ = r_source (+ T) − r_target`, from the atoms the edge connects —
    /// the one expression both the forward build and the position VJP use.
    pub fn displacement(&self, molecule: &Molecule) -> [f64; 3] {
        let a = molecule.atoms()[self.target].position;
        let b = molecule.atoms()[self.source].position;
        match self.shift {
            None => [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            Some(t) => [b[0] + t[0] - a[0], b[1] + t[1] - a[1], b[2] + t[2] - a[2]],
        }
    }
}

/// Where a reverse sweep puts the geometry's cotangents.
struct GeometryCotangent<'a> {
    positions: &'a mut [[f64; 3]],
    /// `∂L/∂ε` of a homogeneous strain, when asked for.
    virial: Option<&'a mut [[f64; 3]; 3]>,
}

impl GeometryCotangent<'_> {
    /// Add one step `∂L/∂Δ` per edge, in edge order. `Δ = r_source + T −
    /// r_target` with `T` a lattice translation: a force on an image lands on
    /// its home atom, and a self-image edge cancels in the forces but not in
    /// the virial.
    fn apply(&mut self, molecule: &Molecule, edges: &[Edge], steps: &[[f64; 3]]) {
        for (edge, step) in edges.iter().zip(steps) {
            for axis in 0..3 {
                self.positions[edge.source][axis] += step[axis];
                self.positions[edge.target][axis] -= step[axis];
            }
        }
        if let Some(virial) = &mut self.virial {
            for (edge, step) in edges.iter().zip(steps) {
                let delta = edge.displacement(molecule);
                for (row, s) in virial.iter_mut().zip(step) {
                    for (slot, d) in row.iter_mut().zip(delta) {
                        *slot += s * d;
                    }
                }
            }
        }
    }
}

/// One layer's intermediates, retained for the reverse passes.
#[derive(Clone, Debug, Default)]
pub struct LayerCache {
    /// The layer's input features `h`, `[atom][input component][k]`.
    pub input: Vec<f64>,
    /// `h̃ = W_up h`.
    pub lifted: Vec<f64>,
    /// `A` before `W_A`.
    pub a_features: Vec<f64>,
    /// `Â = W_A A`.
    pub mixed: Vec<f64>,
    /// The contraction output `m` before `W_m`.
    pub messages: Vec<f64>,
    /// The layer's output `h'`.
    pub output: Vec<f64>,
    /// The radial MLP's row-stacked (one row per edge) layer inputs and
    /// hidden pre-activations.
    pub(crate) radial_cache: MlpRowsCache,
    /// The radial weights, `[edge][path · k]`; EMPTY for the wide channel
    /// counts, whose sweeps apply the radial MLP's last layer per atom
    /// (forward: per target, reverse: re-applied per source) instead.
    pub radial_weights: Vec<f64>,
    /// Independent heads: one row-stacked (one row per atom) cache per head.
    pub(crate) head_caches: Vec<MlpRowsCache>,
    /// The legacy shared readout MLP: `[atom][MLP layer][input]`.
    pub readout_caches: Vec<Vec<Vec<f64>>>,
}

/// Where a reverse pass of a model with a density head is taken.
#[derive(Clone, Copy, Debug)]
pub struct DensityPoint<'a> {
    /// The head at this geometry ([`NnParameterShifts::density`]).
    pub functional: &'a DensityFunctional,
    /// Atomic charges.
    pub charges: &'a [f64],
    /// Atomic spin moments, `α − β` electrons.
    pub moments: &'a [f64],
    /// `∂L/∂E_A` of the correction of every atom; `None` for the gradient of
    /// the correction itself.
    pub factors: Option<&'a [f64]>,
}

/// Intermediates retained for the backward passes.
#[derive(Clone, Debug, Default)]
pub struct ForwardCache {
    pub edges: Vec<Edge>,
    pub layers: Vec<LayerCache>,
    /// The global heads' layer inputs, one per head; EMPTY when the heads
    /// were inactive for this structure (so they send no cotangent).
    pub global: Vec<Vec<Vec<f64>>>,
}

impl NnModel {
    /// Backward pass: given `∂L/∂(raw outputs)` laid out exactly as
    /// [`NnParameterShifts`], accumulate `∂L/∂θ` into `grad_parameters`.
    ///
    /// This is the TRAINING VJP; [`Self::backward_positions`] is the force
    /// chain. They are separate entry points over one reverse sweep: the sweep
    /// accumulates the weight cotangent into the buffer it is given and the
    /// position cotangent only when asked, so the force chain cannot end up
    /// differentiating the weights.
    ///
    /// The cotangent of an atom the model does not speak for is ignored: its
    /// output is replaced by zero after the forward pass, so nothing upstream
    /// of that replacement reaches the loss through it.
    pub fn backward(
        &self,
        molecule: &Molecule,
        cache: &ForwardCache,
        grad_shifts: &NnParameterShifts,
        grad_parameters: &mut [f64],
    ) -> Result<()> {
        let _scope = crate::profiler::profile_scope("nn.backward");
        self.needs_populations()?;
        self.backward_at(molecule, cache, grad_shifts, None, grad_parameters)
    }

    /// [`Self::backward`] for a model with a density head: `density` gives the
    /// head's functional, the populations and `∂L/∂E_A`.
    pub fn backward_at(
        &self,
        molecule: &Molecule,
        cache: &ForwardCache,
        grad_shifts: &NnParameterShifts,
        density: Option<DensityPoint<'_>>,
        grad_parameters: &mut [f64],
    ) -> Result<()> {
        debug_assert_eq!(grad_parameters.len(), self.parameters.len());
        self.reverse::<true>(molecule, cache, grad_shifts, density, grad_parameters, None)
    }

    /// The passes without populations would leave the density head out.
    fn needs_populations(&self) -> Result<()> {
        if self.has_density_head() {
            return Err(GxtbError::InvalidInput(
                "this model reads the charges and spins of the SCF: its derivative needs the \
                 converged populations"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The POSITION VJP: given `∂L/∂(raw outputs)`, accumulate `∂L/∂R` — the
    /// derivative of the network's outputs with respect to the ATOM POSITIONS
    /// at fixed weights. With `∂E/∂Δp` as the cotangent this is the
    /// `(∂E/∂Δp)(dΔp/dR)` half of the consistent force. Geometry enters only
    /// through the edges (Bessel features through the distance, harmonics
    /// through the direction).
    pub fn backward_positions(
        &self,
        molecule: &Molecule,
        cache: &ForwardCache,
        grad_shifts: &NnParameterShifts,
        grad_positions: &mut [[f64; 3]],
    ) -> Result<()> {
        let _scope = crate::profiler::profile_scope("nn.backward_positions");
        debug_assert_eq!(grad_positions.len(), molecule.len());
        self.needs_populations()?;
        // Inference needs only feature and position cotangents. Specialize the
        // sweep to omit every weight derivative, without allocating a model-sized buffer.
        self.reverse::<false>(
            molecule,
            cache,
            grad_shifts,
            None,
            &mut [],
            Some(GeometryCotangent {
                positions: grad_positions,
                virial: None,
            }),
        )
    }

    /// [`Self::backward_positions`] and, from the same sweep, the STRAIN VJP:
    /// `virial[a][b]` accumulates `∂L/∂ε_ab` under `r → (1 + ε) r` applied to
    /// the atoms and the cell alike. Every edge vector strains with them, so
    /// it is `Σ_edges (∂L/∂Δ)_a Δ_b`.
    pub fn backward_geometry(
        &self,
        molecule: &Molecule,
        cache: &ForwardCache,
        grad_shifts: &NnParameterShifts,
        grad_positions: &mut [[f64; 3]],
        virial: &mut [[f64; 3]; 3],
    ) -> Result<()> {
        self.needs_populations()?;
        self.backward_geometry_at(molecule, cache, grad_shifts, None, grad_positions, virial)
    }

    /// [`Self::backward_geometry`] for a model with a density head: the
    /// populations are held fixed, as in the gradient of any term of the SCF
    /// functional.
    pub fn backward_geometry_at(
        &self,
        molecule: &Molecule,
        cache: &ForwardCache,
        grad_shifts: &NnParameterShifts,
        density: Option<DensityPoint<'_>>,
        grad_positions: &mut [[f64; 3]],
        virial: &mut [[f64; 3]; 3],
    ) -> Result<()> {
        let _scope = crate::profiler::profile_scope("nn.backward_positions");
        debug_assert_eq!(grad_positions.len(), molecule.len());
        self.reverse::<false>(
            molecule,
            cache,
            grad_shifts,
            density,
            &mut [],
            Some(GeometryCotangent {
                positions: grad_positions,
                virial: Some(virial),
            }),
        )
    }

    /// The density head's part of the reverse sweep: its weights and the edge
    /// lengths it reads directly. Returns the cotangent of the final scalars.
    fn reverse_density<const WEIGHTS: bool>(
        &self,
        molecule: &Molecule,
        cache: &ForwardCache,
        point: DensityPoint<'_>,
        grad_parameters: &mut [f64],
        grad_positions: Option<&mut GeometryCotangent<'_>>,
    ) -> Result<Vec<f64>> {
        let own = self.density_head.as_ref().expect("checked by the caller");
        let functional = point.functional;
        let basis = self.architecture.radial_basis;
        let start = own.head.layers[0].offset;
        let head_gradient = WEIGHTS
            .then(|| &mut grad_parameters[start..start + functional.weights.len()]);
        let DensityReverse { scalars, rows } =
            functional.reverse(point.charges, point.moments, point.factors, head_gradient)?;
        // A row entry is `w_n(Z_B) R_n(r)`.
        let source_row = |source: usize| {
            own.source_offset
                + self.slot_of(molecule.atoms()[source].atomic_number) * 2 * basis
        };
        if WEIGHTS {
            for (n, g) in functional.neighbours.iter().zip(rows.chunks_exact(2 * basis)) {
                let radial = &cache.edges[n.edge].radial;
                let target = &mut grad_parameters[source_row(n.source)..][..2 * basis];
                for (i, slot) in target.iter_mut().enumerate() {
                    *slot += g[i] * radial[i % basis];
                }
            }
        }
        if let Some(positions) = grad_positions {
            let bessel = BesselBasis::new(basis, self.architecture.cutoff);
            let (mut value, mut slope) = (vec![0.0; basis], vec![0.0; basis]);
            let mut steps = vec![[0.0; 3]; cache.edges.len()];
            for (n, g) in functional.neighbours.iter().zip(rows.chunks_exact(2 * basis)) {
                let delta = cache.edges[n.edge].displacement(molecule);
                let r = delta.iter().map(|d| d * d).sum::<f64>().sqrt();
                bessel.evaluate_with_derivative(r, &mut value, &mut slope);
                let weights = &self.parameters[source_row(n.source)..][..2 * basis];
                let radial: f64 = (0..2 * basis)
                    .map(|i| g[i] * weights[i] * slope[i % basis])
                    .sum();
                for (step, d) in steps[n.edge].iter_mut().zip(delta) {
                    *step = radial * d / r;
                }
            }
            positions.apply(molecule, &cache.edges, &steps);
        }
        Ok(scalars)
    }

    /// The reverse sweep shared by the two VJPs.
    fn reverse<const WEIGHTS: bool>(
        &self,
        molecule: &Molecule,
        cache: &ForwardCache,
        grad_shifts: &NnParameterShifts,
        density: Option<DensityPoint<'_>>,
        grad_parameters: &mut [f64],
        mut grad_positions: Option<GeometryCotangent<'_>>,
    ) -> Result<()> {
        let density = match (density, &self.density_head) {
            (Some(point), Some(_)) => {
                Some(self.reverse_density::<WEIGHTS>(
                    molecule,
                    cache,
                    point,
                    grad_parameters,
                    grad_positions.as_mut(),
                )?)
            }
            _ => None,
        };
        let atoms = molecule.len();
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let width = self.readout_width();
        let basis = BesselBasis::new(self.architecture.radial_basis, self.architecture.cutoff);
        let slots: Vec<usize> = molecule
            .atoms()
            .iter()
            .map(|atom| self.slot_of(atom.atomic_number))
            .collect();

        // ∂L/∂(raw readout sum), masked on the atoms whose output was zeroed.
        let mut grad_raw = vec![0.0f64; atoms * width];
        for atom in 0..atoms {
            let mut cursor = 0usize;
            for (id, _, class_width) in &self.outputs {
                if let Some(values) = grad_shifts.raw(id) {
                    for offset in 0..*class_width {
                        let slot = atom * class_width + offset;
                        grad_raw[atom * width + cursor + offset] = values[slot];
                    }
                }
                cursor += class_width;
            }
        }
        for atom in self.uncovered_atoms(molecule) {
            grad_raw[atom * width..(atom + 1) * width].fill(0.0);
        }

        // design §12 (NN-xTB performance) step 3: the same row-stacked products and per-atom /
        // per-edge parallel sweeps as the forward pass. The input and position
        // cotangents are computed by the same code whether or not `WEIGHTS`
        // asks for the weight cotangent, and every per-atom sum (a target's
        // messages, a source's lifted cotangent, a position) is accumulated in
        // edge order, so neither the thread count nor the sweep changes a bit.
        let sources = edge_lists_by_source(&cache.edges, atoms);
        let lmax = self.architecture.lmax;
        let n_edges = cache.edges.len();
        let mut grad_output: Vec<f64> = Vec::new();
        for (t, layer) in self.interactions.iter().enumerate().rev() {
            let layer_cache = &cache.layers[t];
            let input_components = component_count(layer.input_lmax);
            let output_components = component_count(layer.output_lmax);
            if grad_output.is_empty() {
                grad_output = vec![0.0f64; atoms * output_components * k];
            }

            // Readout.
            let readout_scope = crate::profiler::profile_scope("nn.backward.readout");
            match &layer.readout {
                Readout::None => {}
                Readout::Heads(heads) if !WEIGHTS => {
                    // Inference sweep: no weight cotangent, so the heads run
                    // in parallel; their input cotangents are summed in head
                    // order, as the serial sweep below sums them.
                    let grads: Vec<Vec<f64>> = heads
                        .par_iter()
                        .enumerate()
                        .take(width)
                        .map(|(h, head)| {
                            let upstream: Vec<f64> =
                                (0..atoms).map(|atom| grad_raw[atom * width + h]).collect();
                            head.backward_rows::<false>(
                                &self.parameters,
                                &layer_cache.head_caches[h],
                                &upstream,
                                &mut [],
                            )
                        })
                        .collect();
                    for grad_in in &grads {
                        for atom in 0..atoms {
                            let target = &mut grad_output[atom * output_components * k..][..k];
                            for (slot, g) in
                                target.iter_mut().zip(&grad_in[atom * k..(atom + 1) * k])
                            {
                                *slot += g;
                            }
                        }
                    }
                }
                Readout::Heads(heads) => {
                    for (h, head) in heads.iter().enumerate().take(width) {
                        let upstream: Vec<f64> =
                            (0..atoms).map(|atom| grad_raw[atom * width + h]).collect();
                        let grad_in = head.backward_rows::<WEIGHTS>(
                            &self.parameters,
                            &layer_cache.head_caches[h],
                            &upstream,
                            grad_parameters,
                        );
                        for atom in 0..atoms {
                            let target = &mut grad_output[atom * output_components * k..][..k];
                            for (slot, g) in
                                target.iter_mut().zip(&grad_in[atom * k..(atom + 1) * k])
                            {
                                *slot += g;
                            }
                        }
                    }
                }
                Readout::Linear(readout) => {
                    for atom in 0..atoms {
                        let upstream = &grad_raw[atom * width..(atom + 1) * width];
                        let scalars = &layer_cache.output[atom * output_components * k..][..k];
                        let mut grad_in = vec![0.0; k];
                        readout.backward_impl::<WEIGHTS>(
                            &self.parameters,
                            scalars,
                            upstream,
                            grad_parameters,
                            &mut grad_in,
                        );
                        let target = &mut grad_output[atom * output_components * k..][..k];
                        for (slot, g) in target.iter_mut().zip(grad_in) {
                            *slot += g;
                        }
                    }
                }
                Readout::Mlp(mlp) => {
                    for atom in 0..atoms {
                        let upstream = &grad_raw[atom * width..(atom + 1) * width];
                        let grad_in = mlp.backward_impl::<WEIGHTS>(
                            &self.parameters,
                            &layer_cache.readout_caches[atom],
                            upstream,
                            grad_parameters,
                        );
                        let target = &mut grad_output[atom * output_components * k..][..k];
                        for (slot, g) in target.iter_mut().zip(grad_in) {
                            *slot += g;
                        }
                    }
                }
            }
            drop(readout_scope);
            if let Some(scalars) = density.as_ref().filter(|_| t + 1 == self.interactions.len()) {
                for (atom, g) in scalars.chunks_exact(k).enumerate() {
                    let target = &mut grad_output[atom * output_components * k..][..k];
                    for (slot, g) in target.iter_mut().zip(g) {
                        *slot += g;
                    }
                }
            }
            // The global heads read `Σ_i z_i` of the LAST layer's scalars, so
            // their input cotangent reaches every atom's scalars unchanged.
            if t + 1 == self.interactions.len() && !cache.global.is_empty() {
                let mut grad_input = vec![0.0f64; GLOBAL_CONTEXT + k];
                let mut head = 0;
                for (id, slots) in &self.global_outputs {
                    let values = grad_shifts.raw(id);
                    for slot in 0..*slots {
                        let upstream = values.and_then(|v| v.get(slot)).copied().unwrap_or(0.0);
                        let grad_in = self.global_heads[head].backward_impl::<WEIGHTS>(
                            &self.parameters,
                            &cache.global[head],
                            &[upstream],
                            grad_parameters,
                        );
                        for (total, g) in grad_input.iter_mut().zip(grad_in) {
                            *total += g;
                        }
                        head += 1;
                    }
                }
                for atom in 0..atoms {
                    let target = &mut grad_output[atom * output_components * k..][..k];
                    for (slot, g) in target.iter_mut().zip(&grad_input[GLOBAL_CONTEXT..]) {
                        *slot += g;
                    }
                }
            }

            // h' = W_m m + W_skip h.
            let mut grad_input = vec![0.0f64; atoms * input_components * k];
            let mut grad_messages = vec![0.0f64; atoms * output_components * k];
            let output_shape = BlockShape {
                atoms,
                components: output_components,
                k,
            };
            mix_channels_backward::<WEIGHTS>(
                &layer.m_linear,
                &self.parameters,
                output_shape,
                &layer_cache.messages,
                &grad_output,
                grad_parameters,
                &mut grad_messages,
            );
            if let Some((offset, degrees)) = layer.skip {
                let block = SkipBlock {
                    parameters: &self.parameters,
                    offset,
                    degrees,
                    slots: &slots,
                    input_components,
                    output_components,
                    k,
                };
                skip_backward::<WEIGHTS>(
                    block,
                    &layer_cache.input,
                    &grad_output,
                    grad_parameters,
                    &mut grad_input,
                );
            }

            // m = Σ W B(Â), one atom per task; the product-weight cotangent of
            // each atom is kept apart and summed in atom order.
            let product_scope = crate::profiler::profile_scope("nn.backward.product");
            let basis_total = layer.product.basis_count();
            let weight_block = basis_total * k;
            let mut grad_mixed = vec![0.0f64; atoms * components * k];
            let local_weights: Vec<Vec<f64>> = grad_mixed
                .par_chunks_mut(components * k)
                .enumerate()
                .map(|(atom, grad_atom)| {
                    let mut local = if WEIGHTS {
                        vec![0.0; weight_block]
                    } else {
                        Vec::new()
                    };
                    self.contract_backward(
                        layer,
                        slots[atom],
                        &layer_cache.mixed[atom * components * k..(atom + 1) * components * k],
                        &grad_messages
                            [atom * output_components * k..(atom + 1) * output_components * k],
                        if WEIGHTS {
                            Some(local.as_mut_slice())
                        } else {
                            None
                        },
                        grad_atom,
                    );
                    local
                })
                .collect();
            if WEIGHTS {
                for (atom, local) in local_weights.iter().enumerate() {
                    let row = layer.product_offset + slots[atom] * weight_block;
                    for (slot, value) in grad_parameters[row..row + weight_block]
                        .iter_mut()
                        .zip(local)
                    {
                        *slot += value;
                    }
                }
            }

            drop(product_scope);
            // Â = W_A A.
            let mut grad_a = vec![0.0f64; atoms * components * k];
            mix_channels_backward::<WEIGHTS>(
                &layer.a_linear,
                &self.parameters,
                BlockShape {
                    atoms,
                    components,
                    k,
                },
                &layer_cache.a_features,
                &grad_mixed,
                grad_parameters,
                &mut grad_a,
            );

            // A = (1/n̄) Σ_edges R(r) (h̃ ⊗ Y). Wide widths: the fused sweep,
            // one SOURCE atom per task (`reverse_edges_fused`). Narrow widths:
            // per edge in parallel, the radial-weight and harmonic cotangents
            // and the edge's share of its source's lifted cotangent; the
            // shares are then summed per source in edge order.
            let edge_start = crate::profiler::profile_enabled().then(Instant::now);
            let paths_k = layer.radial.out_features();
            let lifted_width = input_components * k;
            let mut grad_lifted = vec![0.0f64; atoms * lifted_width];
            if self.fused_edges() {
                self.reverse_edges_fused::<WEIGHTS>(
                    EdgeReverse {
                        molecule,
                        layer,
                        layer_cache,
                        edges: &cache.edges,
                        sources: &sources,
                        grad_a: &grad_a,
                        input_components,
                    },
                    grad_parameters,
                    grad_positions.as_mut(),
                    &mut grad_lifted,
                )?;
            } else {
                if layer_cache.radial_weights.len() != n_edges * paths_k {
                    return Err(GxtbError::InvalidInput(
                        "NN reverse: the forward pass kept no radial weights (it fused the wide \
                         last radial layer into its sweep)"
                            .to_string(),
                    ));
                }
                let sweep_scope = crate::profiler::profile_scope("nn.backward.edges.sweep");
                let mut grad_weights = vec![0.0f64; n_edges * paths_k];
                let mut grad_harmonics = vec![0.0f64; n_edges * components];
                let mut lifted_shares = vec![0.0f64; n_edges * lifted_width];
                grad_weights
                    .par_chunks_mut(paths_k.max(1))
                    .zip(grad_harmonics.par_chunks_mut(components))
                    .zip(lifted_shares.par_chunks_mut(lifted_width.max(1)))
                    .enumerate()
                    .for_each(|(edge_index, ((grad_w, grad_h), share))| {
                        let edge = &cache.edges[edge_index];
                        let weights = &layer_cache.radial_weights
                            [edge_index * paths_k..(edge_index + 1) * paths_k];
                        for (p, &path_index) in layer.paths.iter().enumerate() {
                            let path = &self.cg.paths()[path_index];
                            let scale = layer.path_scales[p];
                            let w_row = &weights[p * k..(p + 1) * k];
                            for entry in &path.entries {
                                let harmonic_slot = degree_offset(path.l2) + entry.m2;
                                let coefficient = scale * entry.value;
                                let with_harmonic = coefficient * edge.harmonics[harmonic_slot];
                                let local = (degree_offset(path.l1) + entry.m1) * k;
                                let source = edge.source * lifted_width + local;
                                let target =
                                    (edge.target * components + degree_offset(path.l3) + entry.m3)
                                        * k;
                                let upstream = &grad_a[target..target + k];
                                let lifted = &layer_cache.lifted[source..source + k];
                                if k < NARROW_CHANNELS {
                                    // Narrow (legacy) widths keep the original
                                    // per-channel expression and summation order,
                                    // which the v003 checkpoint's pinned position
                                    // cotangent bits were produced by.
                                    let harmonic = edge.harmonics[harmonic_slot];
                                    let mut harmonic_sum = 0.0;
                                    for channel in 0..k {
                                        let u = upstream[channel];
                                        if u == 0.0 {
                                            continue;
                                        }
                                        let w = w_row[channel];
                                        let l = lifted[channel];
                                        grad_w[p * k + channel] +=
                                            scale * u * entry.value * harmonic * l;
                                        share[local + channel] +=
                                            scale * u * entry.value * harmonic * w;
                                        harmonic_sum += scale * u * entry.value * w * l;
                                    }
                                    grad_h[harmonic_slot] += harmonic_sum;
                                    continue;
                                }
                                // Branch-free channel sweeps (they vectorize); the
                                // harmonic cotangent is a dot product over the
                                // channels, summed in eight fixed partial sums so
                                // it is not one serial addition chain — the
                                // association is fixed, so the bits depend on
                                // neither the thread count nor the sweep.
                                grad_h[harmonic_slot] += coefficient
                                    * super::simd::fused_edge_sweep(
                                        with_harmonic,
                                        upstream,
                                        w_row,
                                        lifted,
                                        &mut grad_w[p * k..(p + 1) * k],
                                        &mut share[local..local + k],
                                    );
                            }
                        }
                    });
                drop(sweep_scope);
                let lifted_scope = crate::profiler::profile_scope("nn.backward.edges.lifted");
                grad_lifted
                    .par_chunks_mut(lifted_width.max(1))
                    .zip(sources.par_iter())
                    .for_each(|(grad_atom, list)| {
                        for &edge_index in list {
                            let share = &lifted_shares
                                [edge_index * lifted_width..(edge_index + 1) * lifted_width];
                            for (slot, value) in grad_atom.iter_mut().zip(share) {
                                *slot += value;
                            }
                        }
                    });
                drop(lifted_scope);
                let radial_scope = crate::profiler::profile_scope("nn.backward.edges.radial");
                let grad_radial_input = layer.radial.backward_rows::<WEIGHTS>(
                    &self.parameters,
                    &layer_cache.radial_cache,
                    &grad_weights,
                    grad_parameters,
                );
                drop(radial_scope);
                let steps_scope = crate::profiler::profile_scope("nn.backward.edges.steps");
                if let Some(geometry) = grad_positions.as_mut() {
                    let n_basis = basis.n_basis;
                    let steps: Vec<[f64; 3]> = (0..n_edges)
                        .into_par_iter()
                        .map(|edge_index| {
                            edge_position_step(
                                molecule,
                                &cache.edges[edge_index],
                                &basis,
                                lmax,
                                &grad_radial_input
                                    [edge_index * n_basis..(edge_index + 1) * n_basis],
                                &grad_harmonics
                                    [edge_index * components..(edge_index + 1) * components],
                            )
                        })
                        .collect();
                    // `Δ = r_source + T − r_target` with `T` constant: a force on an
                    // image lands on its home atom, and a self-image edge cancels.
                    geometry.apply(molecule, &cache.edges, &steps);
                }
                drop(steps_scope);
            }
            if let Some(edge_start) = edge_start {
                crate::profiler::record_batch(
                    "nn.backward.edges",
                    n_edges as u64,
                    edge_start.elapsed(),
                );
            }

            // h̃ = W_up h.
            mix_channels_backward::<WEIGHTS>(
                &layer.up,
                &self.parameters,
                BlockShape {
                    atoms,
                    components: input_components,
                    k,
                },
                &layer_cache.input,
                &grad_lifted,
                grad_parameters,
                &mut grad_input,
            );
            grad_output = grad_input;
        }

        // The species embedding: position-independent.
        for (atom, &slot) in slots.iter().enumerate() {
            let row = self.embedding_offset + slot * k;
            for channel in 0..k {
                if WEIGHTS {
                    grad_parameters[row + channel] += grad_output[atom * k + channel];
                }
            }
        }
        Ok(())
    }

    /// Reverse of [`Self::contract`] for one atom. `weight_grad`, when given,
    /// is this atom's `[basis][k]` block of the product-weight cotangent (its
    /// species row, summed over atoms by the caller).
    fn contract_backward(
        &self,
        layer: &InteractionLayer,
        slot: usize,
        mixed: &[f64],
        grad_messages: &[f64],
        mut weight_grad: Option<&mut [f64]>,
        grad_mixed: &mut [f64],
    ) {
        let k = self.architecture.channels;
        let basis_total = layer.product.basis_count();
        let row = layer.product_offset + slot * basis_total * k;
        if k >= NARROW_CHANNELS {
            // Wide: the planned monomials and their cotangents, one channel
            // block at a time. Every entry adds its terms to the cotangent of
            // the monomial it reads; the plan's product DAG is then reversed
            // from the highest order down (a monomial's consumers all come
            // after it), `∂/∂prefix += g · last`, `∂/∂last += g · prefix` —
            // one multiply-add pair per read monomial instead of the product
            // of the other factors per factor per contraction.
            let plan = &layer.plan;
            let n = plan.monomials.len();
            let block = PRODUCT_BLOCK.min(k);
            with_scratch(2 * n * block, |scratch| {
                let (values, grads) = scratch.split_at_mut(n * block);
                for start in (0..k).step_by(block) {
                    let width = block.min(k - start);
                    let values = &mut values[..n * width];
                    let grads = &mut grads[..n * width];
                    plan_values(plan, mixed, k, start, width, values);
                    grads.fill(0.0);
                    if let Some(weight_grad) = weight_grad.as_deref_mut() {
                        let rows = product_rows(layer, |degree, m, eta, index| {
                            (eta * k + start, (degree + m) * k + start, index * width)
                        });
                        super::simd::triple_rows(&rows, grad_messages, values, weight_grad, width);
                    }
                    let rows = product_rows(layer, |degree, m, eta, index| {
                        (
                            index * width,
                            (degree + m) * k + start,
                            row + eta * k + start,
                        )
                    });
                    super::simd::triple_rows(&rows, grad_messages, &self.parameters, grads, width);
                    for (index, monomial) in plan.monomials.iter().enumerate().rev() {
                        let (lower, rest) = grads.split_at_mut(index * width);
                        let upstream = &rest[..width];
                        let last = &mut grad_mixed[monomial.last * k + start..][..width];
                        match monomial.prefix {
                            None => {
                                for (slot, &g) in last.iter_mut().zip(upstream) {
                                    *slot += g;
                                }
                            }
                            Some(prefix) => {
                                super::simd::scaled_triple_axpy(
                                    1.0,
                                    upstream,
                                    &values[prefix * width..(prefix + 1) * width],
                                    last,
                                );
                                super::simd::scaled_triple_axpy(
                                    1.0,
                                    upstream,
                                    &mixed[monomial.last * k + start..][..width],
                                    &mut lower[prefix * width..(prefix + 1) * width],
                                );
                            }
                        }
                    }
                }
            });
            return;
        }
        let mut monomials = Vec::new();
        let mut grad_monomials = Vec::new();
        let mut others: Vec<f64> = Vec::new();
        for (contraction, &base) in layer.product.contractions.iter().zip(&layer.product_bases) {
            if weight_grad.is_some() {
                monomial_values(contraction, mixed, k, &mut monomials);
            }
            grad_monomials.clear();
            grad_monomials.resize(contraction.monomials.len() * k, 0.0);
            let out = degree_offset(contraction.degree);
            // Narrow (legacy) widths: the original scalar order.
            for entry in &contraction.entries {
                let local_start = (base + entry.eta) * k;
                let weight_start = row + local_start;
                let upstream = &grad_messages[(out + entry.m) * k..][..k];
                if let Some(weight_grad) = weight_grad.as_deref_mut() {
                    let values = &monomials[entry.monomial * k..][..k];
                    for ((g, &u), &m) in weight_grad[local_start..local_start + k]
                        .iter_mut()
                        .zip(upstream)
                        .zip(values)
                    {
                        *g += u * entry.value * m;
                    }
                }
                let weights = &self.parameters[weight_start..weight_start + k];
                for ((g, &u), &w) in grad_monomials[entry.monomial * k..][..k]
                    .iter_mut()
                    .zip(upstream)
                    .zip(weights)
                {
                    *g += u * entry.value * w;
                }
            }
            // Product rule over each monomial's factors: the product of the
            // OTHER factors, per channel, in factor order.
            others.resize(k, 1.0);
            for (index, monomial) in contraction.monomials.iter().enumerate() {
                let factors = &monomial[..contraction.order];
                let upstream = &grad_monomials[index * k..(index + 1) * k];
                for (xi, &a) in factors.iter().enumerate() {
                    others.fill(1.0);
                    for (xj, &b) in factors.iter().enumerate() {
                        if xj != xi {
                            for (o, &x) in others.iter_mut().zip(&mixed[b * k..(b + 1) * k]) {
                                *o *= x;
                            }
                        }
                    }
                    for ((g, &u), &o) in grad_mixed[a * k..(a + 1) * k]
                        .iter_mut()
                        .zip(upstream)
                        .zip(others.iter())
                    {
                        *g += u * o;
                    }
                }
            }
        }
    }
}

/// Channel widths below this keep the original scalar summation order in the
/// reverse edge sweep (the same threshold as the narrow dense maps of
/// `layers::rows_times_weights_t`).
const NARROW_CHANNELS: usize = 32;

/// Batch atoms and m-components sharing a degree's channel matrix.
fn mix_channels(
    maps: &[Linear],
    parameters: &[f64],
    input: &[f64],
    atoms: usize,
    components: usize,
    k: usize,
) -> Vec<f64> {
    let _scope = crate::profiler::profile_scope("nn.forward.mix");
    let mut output = vec![0.0; input.len()];
    // One task per degree (each with its own row chunks): a small molecule's
    // `l = 0` block alone is a single chunk, so the degrees are the
    // parallelism. Each degree's rows are computed exactly as before and
    // written to disjoint components.
    let results: Vec<Vec<f64>> = maps
        .par_iter()
        .enumerate()
        .map(|(l, map)| {
            let start = degree_offset(l);
            let width = 2 * l + 1;
            let mut batch = Vec::with_capacity(atoms * width * k);
            for atom in 0..atoms {
                batch.extend_from_slice(
                    &input
                        [(atom * components + start) * k..(atom * components + start + width) * k],
                );
            }
            let mut result = vec![0.0; atoms * width * map.out_features];
            map.forward_rows(parameters, &batch, &mut result);
            result
        })
        .collect();
    for (l, result) in results.iter().enumerate() {
        let start = degree_offset(l);
        let width = 2 * l + 1;
        for atom in 0..atoms {
            output[(atom * components + start) * k..(atom * components + start + width) * k]
                .copy_from_slice(&result[atom * width * k..(atom + 1) * width * k]);
        }
    }
    output
}

/// The shape of a `[atom][component][k]` feature block.
#[derive(Clone, Copy, Debug)]
struct BlockShape {
    atoms: usize,
    components: usize,
    k: usize,
}

/// The reverse of [`mix_channels`]: per degree, the row-stacked input
/// cotangent `grad_input += g W` and — when `WEIGHTS` — the weight cotangent
/// `gᵀ x` of the cached input rows.
fn mix_channels_backward<const WEIGHTS: bool>(
    maps: &[Linear],
    parameters: &[f64],
    shape: BlockShape,
    input: &[f64],
    grad_output: &[f64],
    grad_parameters: &mut [f64],
    grad_input: &mut [f64],
) {
    let _scope = crate::profiler::profile_scope("nn.backward.mix");
    let BlockShape {
        atoms,
        components,
        k,
    } = shape;
    let gather = |source: &[f64], l: usize| {
        let start = degree_offset(l);
        let width = 2 * l + 1;
        let mut rows = Vec::with_capacity(atoms * width * k);
        for atom in 0..atoms {
            rows.extend_from_slice(
                &source[(atom * components + start) * k..(atom * components + start + width) * k],
            );
        }
        rows
    };
    if !WEIGHTS {
        // Inference sweep: no weight cotangent, so the degrees (disjoint
        // components of `grad_input`) run in parallel, each exactly as below.
        let results: Vec<Vec<f64>> = maps
            .par_iter()
            .enumerate()
            .map(|(l, map)| {
                let rows_grad = gather(grad_output, l);
                let mut rows_grad_in = gather(grad_input, l);
                map.backward_rows::<false>(parameters, &[], &rows_grad, &mut [], &mut rows_grad_in);
                rows_grad_in
            })
            .collect();
        for (l, rows_grad_in) in results.iter().enumerate() {
            let start = degree_offset(l);
            let width = 2 * l + 1;
            for atom in 0..atoms {
                let target = &mut grad_input
                    [(atom * components + start) * k..(atom * components + start + width) * k];
                target.copy_from_slice(&rows_grad_in[atom * width * k..(atom + 1) * width * k]);
            }
        }
        return;
    }
    for (l, map) in maps.iter().enumerate() {
        let start = degree_offset(l);
        let width = 2 * l + 1;
        let rows_in = gather(input, l);
        let rows_grad = gather(grad_output, l);
        // Include residual cotangents before accumulating this map. Summing
        // a new zero-based block and adding it afterwards reassociates the
        // scalar legacy VJP (and used to change the v003 fixture by one ULP).
        let mut rows_grad_in = gather(grad_input, l);
        map.backward_rows::<WEIGHTS>(
            parameters,
            &rows_in,
            &rows_grad,
            grad_parameters,
            &mut rows_grad_in,
        );
        for atom in 0..atoms {
            let target = &mut grad_input
                [(atom * components + start) * k..(atom * components + start + width) * k];
            target.copy_from_slice(&rows_grad_in[atom * width * k..(atom + 1) * width * k]);
        }
    }
}

/// The rows of one (species slot, degree) skip block: every atom of that slot,
/// each with its `2l + 1` components, in atom order.
fn skip_rows(slots: &[usize], slot: usize, l: usize) -> Vec<(usize, usize)> {
    let mut rows = Vec::new();
    for (atom, &atom_slot) in slots.iter().enumerate() {
        if atom_slot == slot {
            for m in 0..2 * l + 1 {
                rows.push((atom, degree_offset(l) + m));
            }
        }
    }
    rows
}

/// One layer's skip connection `[slot][degree < degrees][k][k]` and the
/// block shapes it maps between.
#[derive(Clone, Copy, Debug)]
struct SkipBlock<'a> {
    parameters: &'a [f64],
    offset: usize,
    degrees: usize,
    slots: &'a [usize],
    input_components: usize,
    output_components: usize,
    k: usize,
}

/// `h' += W_skip[slot, l] h` for every degree below `degrees`, one row-stacked
/// product per (species slot, degree).
fn skip_forward(block: SkipBlock<'_>, features: &[f64], next: &mut [f64]) {
    let SkipBlock {
        parameters,
        offset,
        degrees,
        slots,
        input_components,
        output_components,
        k,
    } = block;
    // One task per (degree, species slot) group, scattered in group order.
    let groups = skip_groups(slots, degrees);
    let outputs: Vec<Vec<f64>> = groups
        .par_iter()
        .map(|(l, slot, rows)| {
            let mut input = Vec::with_capacity(rows.len() * k);
            for &(atom, c) in rows {
                input.extend_from_slice(&features[(atom * input_components + c) * k..][..k]);
            }
            let matrix = offset + ((slot * degrees + l) * k) * k;
            let mut output = vec![0.0; rows.len() * k];
            super::layers::rows_times_weights_t(
                &parameters[matrix..matrix + k * k],
                k,
                k,
                &input,
                &mut output,
                false,
            );
            output
        })
        .collect();
    for ((_, _, rows), output) in groups.iter().zip(&outputs) {
        for (row, &(atom, c)) in rows.iter().enumerate() {
            let target = &mut next[(atom * output_components + c) * k..][..k];
            for (slot_value, value) in target.iter_mut().zip(&output[row * k..(row + 1) * k]) {
                *slot_value += value;
            }
        }
    }
}

/// The non-empty skip groups `(degree, species slot, rows)`, degree-major —
/// the order the serial loop visited them in.
fn skip_groups(slots: &[usize], degrees: usize) -> Vec<(usize, usize, Vec<(usize, usize)>)> {
    let slot_count = slots.iter().copied().max().map_or(0, |max| max + 1);
    let mut groups = Vec::new();
    for l in 0..degrees {
        for slot in 0..slot_count {
            let rows = skip_rows(slots, slot, l);
            if !rows.is_empty() {
                groups.push((l, slot, rows));
            }
        }
    }
    groups
}

/// The reverse of [`skip_forward`].
fn skip_backward<const WEIGHTS: bool>(
    block: SkipBlock<'_>,
    input: &[f64],
    grad_output: &[f64],
    grad_parameters: &mut [f64],
    grad_input: &mut [f64],
) {
    let SkipBlock {
        parameters,
        offset,
        degrees,
        slots,
        input_components,
        output_components,
        k,
    } = block;
    // One task per (degree, species slot) group: its input cotangent rows
    // and — when `WEIGHTS` — its own `k × k` weight block (each group owns a
    // distinct matrix), then both written back in group order.
    let groups = skip_groups(slots, degrees);
    let results: Vec<(Vec<f64>, Vec<f64>)> = groups
        .par_iter()
        .map(|(l, slot, rows)| {
            let mut upstream = Vec::with_capacity(rows.len() * k);
            for &(atom, c) in rows {
                upstream.extend_from_slice(&grad_output[(atom * output_components + c) * k..][..k]);
            }
            let matrix = offset + ((slot * degrees + l) * k) * k;
            let mut grad_rows = vec![0.0; rows.len() * k];
            super::layers::rows_times_weights(
                &parameters[matrix..matrix + k * k],
                k,
                k,
                &upstream,
                &mut grad_rows,
            );
            let mut weight_block = Vec::new();
            if WEIGHTS {
                let mut features = Vec::with_capacity(rows.len() * k);
                for &(atom, c) in rows {
                    features.extend_from_slice(&input[(atom * input_components + c) * k..][..k]);
                }
                weight_block = vec![0.0; k * k];
                super::layers::weight_gradient(&upstream, &features, k, k, &mut weight_block);
            }
            (grad_rows, weight_block)
        })
        .collect();
    for ((l, slot, rows), (grad_rows, weight_block)) in groups.iter().zip(&results) {
        if WEIGHTS {
            let matrix = offset + ((slot * degrees + l) * k) * k;
            for (target, value) in grad_parameters[matrix..matrix + k * k]
                .iter_mut()
                .zip(weight_block)
            {
                *target += value;
            }
        }
        for (row, &(atom, c)) in rows.iter().enumerate() {
            let target = &mut grad_input[(atom * input_components + c) * k..][..k];
            for (slot_value, value) in target.iter_mut().zip(&grad_rows[row * k..(row + 1) * k]) {
                *slot_value += value;
            }
        }
    }
}

/// The scalars (`l = 0` block) of every atom, row-stacked `atoms × k`.
fn gather_scalars(features: &[f64], atoms: usize, components: usize, k: usize) -> Vec<f64> {
    let mut rows = Vec::with_capacity(atoms * k);
    for atom in 0..atoms {
        rows.extend_from_slice(&features[atom * components * k..][..k]);
    }
    rows
}

thread_local! {
    /// Per-thread scratch of the fused edge sweeps and the per-atom products,
    /// grown and never shrunk: one atom's radial weights (and, in reverse,
    /// their cotangent), or one channel block of its planned monomials.
    /// Reused across atoms, layers and calls, so a sweep touches no fresh
    /// pages — materializing the `edges × paths × k` blocks instead
    /// first-touched ~100 MB per layer at the unified width.
    static EDGE_SCRATCH: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` on `len` scratch values of this thread (their contents are
/// unspecified: `f` initializes what it reads). A nested use on the same
/// thread gets a fresh buffer instead of a panic.
fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    EDGE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut buffer) => {
            if buffer.len() < len {
                buffer.resize(len, 0.0);
            }
            f(&mut buffer[..len])
        }
        Err(_) => f(&mut vec![0.0; len]),
    })
}

#[cfg(test)]
thread_local! {
    /// Test switch: route a wide model through the materialized edge sweeps,
    /// so a gate can compare the two on one model. Read on the calling
    /// thread, before any task is spawned.
    static MATERIALIZED_EDGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Edges per task of the fused edge sweeps (at least; a group closes at the
/// first atom that reaches it). One radial last-layer product per group
/// instead of per atom: `faer` packs the `64 × paths·k` weight matrix once per
/// product, and a single atom's ~20 edges amortize that poorly.
const EDGE_GROUP: usize = 64;

/// Consecutive atoms grouped until each group holds at least `target` edges
/// (`counts` per atom; the last group may hold fewer). Depends on the
/// molecule only, never on the pool.
fn atom_groups(counts: impl Iterator<Item = usize>, target: usize) -> Vec<std::ops::Range<usize>> {
    let mut groups = Vec::new();
    let (mut start, mut sum, mut atom) = (0, 0, 0);
    for count in counts {
        sum += count;
        atom += 1;
        if sum >= target {
            groups.push(start..atom);
            start = atom;
            sum = 0;
        }
    }
    if start < atom {
        groups.push(start..atom);
    }
    groups
}

/// `data` (`[atom][width]`) split into one mutable block per atom group.
fn split_atom_rows<'a>(
    mut data: &'a mut [f64],
    groups: &[std::ops::Range<usize>],
    width: usize,
) -> Vec<&'a mut [f64]> {
    let mut blocks = Vec::with_capacity(groups.len());
    for group in groups {
        let (block, rest) = std::mem::take(&mut data).split_at_mut(group.len() * width);
        blocks.push(block);
        data = rest;
    }
    blocks
}

/// Test helper: run `f` with the wide models routed through the
/// materialized edge sweeps (and hence the atom-pair Hessian route) on this
/// thread.
#[cfg(test)]
pub(crate) fn with_materialized_edges<R>(f: impl FnOnce() -> R) -> R {
    MATERIALIZED_EDGES.with(|flag| flag.set(true));
    let result = f();
    MATERIALIZED_EDGES.with(|flag| flag.set(false));
    result
}

/// What the fused reverse edge sweep of one layer reads.
struct EdgeReverse<'a> {
    molecule: &'a Molecule,
    layer: &'a InteractionLayer,
    layer_cache: &'a LayerCache,
    edges: &'a [Edge],
    /// Each atom's outgoing edges, in edge order.
    sources: &'a [Vec<usize>],
    /// `∂L/∂A`, `[atom][component][k]`.
    grad_a: &'a [f64],
    input_components: usize,
}

/// One CG entry of a layer, flattened: `(path, l1 slot, l2 slot, l3 slot,
/// path scale · Gaunt value)`.
type FlatEntry = (usize, usize, usize, usize, f64);

impl NnModel {
    /// A layer's CG entries flattened ([`FlatEntry`], CG order), STABLY
    /// sorted by `key`, with the `(path, l1 slot, l3 slot)` keys the blocked
    /// edge kernels read.
    fn sorted_entries(
        &self,
        layer: &InteractionLayer,
        key: impl Fn(&FlatEntry) -> usize,
    ) -> (Vec<FlatEntry>, Vec<[u32; 3]>) {
        let mut entries: Vec<FlatEntry> = layer
            .paths
            .iter()
            .enumerate()
            .flat_map(|(p, &path_index)| {
                let path = &self.cg.paths()[path_index];
                let scale = layer.path_scales[p];
                path.entries.iter().map(move |entry| {
                    (
                        p,
                        degree_offset(path.l1) + entry.m1,
                        degree_offset(path.l2) + entry.m2,
                        degree_offset(path.l3) + entry.m3,
                        scale * entry.value,
                    )
                })
            })
            .collect();
        entries.sort_by_key(key);
        let keys = entries
            .iter()
            .map(|&(p, m1, _, m3, _)| [p as u32, m1 as u32, m3 as u32])
            .collect();
        (entries, keys)
    }

    /// Whether the edge sweeps are FUSED with the radial MLP's last layer:
    /// the wide channel counts. The narrow (legacy) widths keep the
    /// materialized weights and their pinned summation order.
    fn fused_edges(&self) -> bool {
        #[cfg(test)]
        if MATERIALIZED_EDGES.with(|flag| flag.get()) {
            return false;
        }
        self.architecture.channels >= NARROW_CHANNELS
    }

    /// The reverse of one layer's edge messages, fused, one SOURCE atom per
    /// task: re-apply the radial MLP's last layer to the source's edge rows
    /// (into this thread's scratch), sweep its edges' CG entries — the
    /// radial-weight cotangent into scratch, the harmonic cotangent per edge,
    /// and the lifted cotangent straight into the source's own block (no
    /// per-edge shares) — then, for the position chain, the radial MLP's
    /// input cotangent of those rows and each edge's position step. Steps are
    /// applied in edge order. The weight sweep (`WEIGHTS`) instead scatters
    /// the radial-weight cotangent rows to edge order and runs the
    /// materialized radial reverse, so every radial weight cotangent is the
    /// same per-edge rows through the same code as before.
    ///
    /// Every sum has a fixed association (entries in CG order within an
    /// edge, a source's edges in edge order, one sequential product per
    /// atom), so no bit depends on the thread count.
    fn reverse_edges_fused<const WEIGHTS: bool>(
        &self,
        sweep: EdgeReverse<'_>,
        grad_parameters: &mut [f64],
        grad_positions: Option<&mut GeometryCotangent<'_>>,
        grad_lifted: &mut [f64],
    ) -> Result<()> {
        let EdgeReverse {
            molecule,
            layer,
            layer_cache,
            edges,
            sources,
            grad_a,
            input_components,
        } = sweep;
        let _scope = crate::profiler::profile_scope("nn.backward.edges.fused");
        let positions_requested = grad_positions.is_some();
        let k = self.architecture.channels;
        let components = self.architecture.components();
        let lmax = self.architecture.lmax;
        let basis = BesselBasis::new(self.architecture.radial_basis, self.architecture.cutoff);
        let n_basis = basis.n_basis;
        let paths_k = layer.radial.out_features();
        let lifted_width = input_components * k;
        let last = &layer.radial.layers[layer.radial.layers.len() - 1];
        let hidden_width = last.in_features;
        let hidden = layer_cache
            .radial_cache
            .inputs
            .last()
            .filter(|block| block.len() == edges.len() * hidden_width)
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "NN reverse: the forward cache holds no radial activations".to_string(),
                )
            })?;
        // The entries sorted by path: a run of one path's entries accumulates
        // its radial-weight cotangent block in registers.
        let (entries, keys) = self.sorted_entries(layer, |entry| entry.0);
        // Per source: (radial-weight cotangent rows when `WEIGHTS`, else the
        // edges' position steps), in the source's edge order.
        type SourceResult = (Vec<f64>, Vec<[f64; 3]>);
        // Consecutive source atoms grouped to at least `EDGE_GROUP` edges per
        // task: one recomputed radial last layer and one radial input
        // cotangent per group (its sources' edges, source-major, each
        // source's in edge order); each source's lifted cotangent is its own
        // block of the group's rows.
        let groups = atom_groups(sources.iter().map(Vec::len), EDGE_GROUP);
        let blocks = split_atom_rows(grad_lifted, &groups, lifted_width);
        let grouped: Vec<Vec<SourceResult>> = blocks
            .into_par_iter()
            .zip(groups.par_iter())
            .map(|(block, group)| {
                let list: Vec<usize> = group
                    .clone()
                    .flat_map(|source| sources[source].iter().copied())
                    .collect();
                let n = list.len();
                if n == 0 {
                    return group.clone().map(|_| (Vec::new(), Vec::new())).collect();
                }
                let mut rows_in = Vec::with_capacity(n * hidden_width);
                for &edge_index in &list {
                    rows_in.extend_from_slice(
                        &hidden[edge_index * hidden_width..(edge_index + 1) * hidden_width],
                    );
                }
                with_scratch(2 * n * paths_k, |scratch| {
                    let (weights, grad_w) = scratch.split_at_mut(n * paths_k);
                    let recompute = crate::profiler::profile_scope("nn.backward.edges.recompute");
                    last.forward_rows_seq(&self.parameters, &rows_in, weights);
                    drop(recompute);
                    let sweep = crate::profiler::profile_scope("nn.backward.edges.sweep");
                    grad_w.fill(0.0);
                    let mut grad_h = vec![0.0f64; n * components];
                    let mut edge_weights = vec![0.0f64; entries.len()];
                    let mut dots = vec![0.0f64; entries.len()];
                    let mut row = 0;
                    for (offset, source) in group.clone().enumerate() {
                        let grad_atom =
                            &mut block[offset * lifted_width..(offset + 1) * lifted_width];
                        let lifted =
                            &layer_cache.lifted[source * lifted_width..(source + 1) * lifted_width];
                        for &edge_index in &sources[source] {
                            let edge = &edges[edge_index];
                            let w_row = &weights[row * paths_k..(row + 1) * paths_k];
                            let g_row = &mut grad_w[row * paths_k..(row + 1) * paths_k];
                            let h_row = &mut grad_h[row * components..(row + 1) * components];
                            let upstream = &grad_a
                                [edge.target * components * k..(edge.target + 1) * components * k];
                            for (weight, entry) in edge_weights.iter_mut().zip(&entries) {
                                *weight = entry.4 * edge.harmonics[entry.2];
                            }
                            super::simd::edge_message_reverse(
                                &keys,
                                &edge_weights,
                                super::simd::EdgeRows {
                                    u: upstream,
                                    w: w_row,
                                    l: lifted,
                                },
                                k,
                                g_row,
                                grad_atom,
                                &mut dots,
                            );
                            for (entry, &dot) in entries.iter().zip(&dots) {
                                h_row[entry.2] += entry.4 * dot;
                            }
                            row += 1;
                        }
                    }
                    drop(sweep);
                    let steps: Vec<[f64; 3]> = if positions_requested {
                        let cotangent =
                            crate::profiler::profile_scope("nn.backward.edges.radial_cotangent");
                        let grad_radial = layer.radial.input_cotangent_rows_seq(
                            &self.parameters,
                            &layer_cache.radial_cache,
                            &list,
                            grad_w,
                        );
                        drop(cotangent);
                        let _steps = crate::profiler::profile_scope("nn.backward.edges.steps");
                        list.iter()
                            .enumerate()
                            .map(|(row, &edge_index)| {
                                edge_position_step(
                                    molecule,
                                    &edges[edge_index],
                                    &basis,
                                    lmax,
                                    &grad_radial[row * n_basis..(row + 1) * n_basis],
                                    &grad_h[row * components..(row + 1) * components],
                                )
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    // Back to one result per source, in source order.
                    let mut out = Vec::with_capacity(group.len());
                    let mut row = 0;
                    for source in group.clone() {
                        let count = sources[source].len();
                        let rows = if WEIGHTS {
                            grad_w[row * paths_k..(row + count) * paths_k].to_vec()
                        } else {
                            Vec::new()
                        };
                        let edge_steps = if positions_requested {
                            steps[row..row + count].to_vec()
                        } else {
                            Vec::new()
                        };
                        out.push((rows, edge_steps));
                        row += count;
                    }
                    out
                })
            })
            .collect();
        let results: Vec<SourceResult> = grouped.into_iter().flatten().collect();
        if WEIGHTS {
            let mut grad_weights = vec![0.0f64; edges.len() * paths_k];
            for (list, (rows, _)) in sources.iter().zip(&results) {
                for (row, &edge_index) in list.iter().enumerate() {
                    grad_weights[edge_index * paths_k..(edge_index + 1) * paths_k]
                        .copy_from_slice(&rows[row * paths_k..(row + 1) * paths_k]);
                }
            }
            layer.radial.backward_rows::<true>(
                &self.parameters,
                &layer_cache.radial_cache,
                &grad_weights,
                grad_parameters,
            );
        }
        if let Some(geometry) = grad_positions {
            let mut steps = vec![[0.0f64; 3]; edges.len()];
            for (list, (_, group)) in sources.iter().zip(&results) {
                for (&edge_index, step) in list.iter().zip(group) {
                    steps[edge_index] = *step;
                }
            }
            // `Δ = r_source + T − r_target` with `T` constant: a force on an
            // image lands on its home atom, and a self-image edge cancels.
            geometry.apply(molecule, edges, &steps);
        }
        Ok(())
    }
}

/// Each atom's edge range, for a target-major edge list (how
/// [`NnModel::build_edges`] builds it). A list in any other order is refused:
/// the per-target parallel sweep would silently drop edges.
fn edge_ranges_by_target(edges: &[Edge], atoms: usize) -> Result<Vec<std::ops::Range<usize>>> {
    let mut ranges = vec![0..0; atoms];
    let mut index = 0;
    for (atom, range) in ranges.iter_mut().enumerate() {
        let start = index;
        while index < edges.len() && edges[index].target == atom {
            index += 1;
        }
        *range = start..index;
    }
    if index != edges.len() {
        return Err(GxtbError::InvalidInput(
            "NN forward: the edge list is not grouped by target atom".to_string(),
        ));
    }
    Ok(ranges)
}

/// Each atom's outgoing edges (as SOURCE), in edge order.
fn edge_lists_by_source(edges: &[Edge], atoms: usize) -> Vec<Vec<usize>> {
    let mut lists = vec![Vec::new(); atoms];
    for (index, edge) in edges.iter().enumerate() {
        lists[edge.source].push(index);
    }
    lists
}

/// `∂L/∂Δ` of one edge (`Δ = r_source (+ T) − r_target`) from the cotangents of
/// its radial-MLP input and of its harmonics; the caller adds it to the source
/// and subtracts it from the target.
fn edge_position_step(
    molecule: &Molecule,
    edge: &Edge,
    basis: &BesselBasis,
    lmax: usize,
    grad_radial_input: &[f64],
    grad_harmonics: &[f64],
) -> [f64; 3] {
    let delta = edge.displacement(molecule);
    let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let unit = [
        delta[0] / distance,
        delta[1] / distance,
        delta[2] / distance,
    ];
    let mut harmonic_values = vec![0.0; component_count(lmax)];
    let mut harmonic_gradients = vec![[0.0f64; 3]; harmonic_values.len()];
    basis.message_harmonics_with_gradient(
        delta,
        distance,
        lmax,
        &mut harmonic_values,
        &mut harmonic_gradients,
    );
    let mut radial_values = vec![0.0; basis.n_basis];
    let mut radial_derivatives = vec![0.0; basis.n_basis];
    basis.evaluate_with_derivative(distance, &mut radial_values, &mut radial_derivatives);
    let d_distance: f64 = grad_radial_input
        .iter()
        .zip(&radial_derivatives)
        .map(|(g, d)| g * d)
        .sum();
    let mut d_delta = [0.0f64; 3];
    for (slot, upstream) in grad_harmonics.iter().enumerate() {
        if *upstream == 0.0 {
            continue;
        }
        for axis in 0..3 {
            d_delta[axis] += upstream * harmonic_gradients[slot][axis];
        }
    }
    let mut step = [0.0f64; 3];
    for axis in 0..3 {
        step[axis] = d_distance * unit[axis] + d_delta[axis];
    }
    step
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};

    fn positions_only(positions: &mut [[f64; 3]]) -> GeometryCotangent<'_> {
        GeometryCotangent {
            positions,
            virial: None,
        }
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water")
    }

    /// A chiral fixture: four different neighbours around a carbon.
    fn chiral() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.2, 1.1, 0.9],
                },
                Atom {
                    atomic_number: 9,
                    position: [-1.4, 1.3, -1.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [-1.1, -1.8, 1.6],
                },
                Atom {
                    atomic_number: 8,
                    position: [1.6, -1.2, -1.5],
                },
            ],
            0,
        )
        .expect("chiral")
    }

    #[test]
    fn final_heads_are_independent_and_have_three_linear_layers() {
        let mut model = tiny_model(31);
        assert!(
            model.interactions[..model.interactions.len() - 1]
                .iter()
                .all(|layer| matches!(layer.readout, Readout::None))
        );
        let Readout::Heads(heads) = &model.interactions.last().unwrap().readout else {
            panic!("independent heads missing");
        };
        assert_eq!(heads.len(), model.readout_width());
        for head in heads {
            assert_eq!(head.layers.len(), 3);
            assert_eq!(head.layers[0].in_features, model.architecture.channels);
            assert_eq!(
                head.layers[0].out_features,
                model.architecture.readout_hidden
            );
            assert_eq!(
                head.layers[1].out_features,
                model.architecture.readout_hidden
            );
            assert_eq!(head.layers[2].out_features, 1);
            assert!(
                head.layers[2]
                    .weights(&model.parameters)
                    .iter()
                    .all(|v| *v == 0.0)
            );
        }
        randomize(&mut model, 921, 0.4);
        let mol = water();
        let base = model.predict(&mol).unwrap();
        let specs = model.tensor_layout();
        // Perturb one shell head; other shells and other parameter types
        // must stay bit-identical, not merely close.
        let chosen = specs
            .iter()
            .find(|s| s.name.ends_with("h0_selfenergy.1.2.bias"))
            .unwrap();
        let mut probe = model.clone();
        probe.parameters[chosen.offset] += 0.25;
        let moved = probe.predict(&mol).unwrap();
        for id in base.class_ids() {
            for (slot, (&a, &b)) in base
                .raw(id)
                .unwrap()
                .iter()
                .zip(moved.raw(id).unwrap())
                .enumerate()
            {
                if id == "h0_selfenergy" && slot % SHELLS_PER_ATOM == 1 {
                    assert!((b - a - 0.25).abs() < 1e-14);
                } else {
                    assert_eq!(a.to_bits(), b.to_bits(), "{id}[{slot}]");
                }
            }
        }
        let mut cotangent = NnParameterShifts::zeros(mol.len(), SHELLS_PER_ATOM);
        let mut column = vec![0.0; mol.len() * SHELLS_PER_ATOM];
        column[1] = 1.0;
        cotangent.set("h0_selfenergy", column).unwrap();
        let (_, cache) = model.forward(&mol, true).unwrap();
        let mut grad = vec![0.0; model.parameter_count()];
        model.backward(&mol, &cache, &cotangent, &mut grad).unwrap();
        for spec in &specs {
            if (spec.name.starts_with("readout.") && !spec.name.contains(".h0_selfenergy.1."))
                || spec.name.starts_with("global.")
            {
                assert!(
                    grad[spec.offset..spec.offset + spec.len]
                        .iter()
                        .all(|g| *g == 0.0),
                    "{}",
                    spec.name
                );
            }
        }
        assert!(
            specs
                .iter()
                .filter(|s| s.name.starts_with("interaction."))
                .any(|s| grad[s.offset..s.offset + s.len].iter().any(|g| *g != 0.0)),
            "shared encoder must receive the head's gradient"
        );
    }

    #[test]
    fn inference_sweeps_preserve_bits_without_weight_cotangents_or_caches() {
        let mut model = tiny_model(991);
        randomize(&mut model, 77, 0.7);
        let molecule = water();
        let (cached, cache) = model.forward(&molecule, true).unwrap();
        assert_eq!(cached, model.predict(&molecule).unwrap());
        let cot = random_cotangent(molecule.len(), 54);
        let mut weights = vec![0.0; model.parameter_count()];
        let mut reference = vec![[0.0; 3]; molecule.len()];
        model
            .reverse::<true>(
                &molecule,
                &cache,
                &cot,
                None,
                &mut weights,
                Some(positions_only(&mut reference)),
            )
            .unwrap();
        let mut inference = vec![[0.0; 3]; molecule.len()];
        model
            .backward_positions(&molecule, &cache, &cot, &mut inference)
            .unwrap();
        for (a, b) in reference.iter().flatten().zip(inference.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(inference.iter().flatten().any(|v| v.abs() > 1e-8));
    }

    #[test]
    fn fused_edges_preserve_joint_weight_and_position_reverse() {
        let architecture = Architecture {
            channels: 32,
            readout_hidden: 32,
            ..Architecture::unified()
        };
        let mut model = NnModel::with_species(architecture, &[1, 8], 741).unwrap();
        let mut rng = SplitMix64::new(92);
        for tensor in model.tensor_layout() {
            if (tensor.name.starts_with("readout.") || tensor.name.starts_with("global."))
                && tensor.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *w = 0.02 * rng.next_symmetric();
                }
            }
        }
        let molecule = water();
        let cot = random_cotangent(molecule.len(), 891);
        let (values, cache) = model.forward(&molecule, true).unwrap();
        let mut joint_w = vec![0.0; model.parameter_count()];
        let mut joint_r = vec![[0.0; 3]; molecule.len()];
        model
            .reverse::<true>(
                &molecule,
                &cache,
                &cot,
                None,
                &mut joint_w,
                Some(positions_only(&mut joint_r)),
            )
            .unwrap();
        let mut separate_r = vec![[0.0; 3]; molecule.len()];
        model
            .backward_positions(&molecule, &cache, &cot, &mut separate_r)
            .unwrap();
        let mut separate_w = vec![0.0; model.parameter_count()];
        model
            .backward(&molecule, &cache, &cot, &mut separate_w)
            .unwrap();
        assert_eq!(
            joint_r, separate_r,
            "joint reverse must include the edge position path"
        );
        assert_eq!(joint_w, separate_w);
        assert!(joint_r.iter().flatten().any(|x| x.abs() > 1e-7));

        // Restore the switch even if the reference panics; it is thread-local.
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                MATERIALIZED_EDGES.with(|flag| flag.set(false));
            }
        }
        let (reference_values, reference_w, reference_r) = {
            let _restore = Restore;
            MATERIALIZED_EDGES.with(|flag| flag.set(true));
            let (v, c) = model.forward(&molecule, true).unwrap();
            let mut w = vec![0.0; model.parameter_count()];
            let mut r = vec![[0.0; 3]; molecule.len()];
            model
                .reverse::<true>(&molecule, &c, &cot, None, &mut w, Some(positions_only(&mut r)))
                .unwrap();
            (v, w, r)
        };
        // Preregistered round-off tolerance; no model/SCF accuracy is relaxed.
        let close =
            |a: f64, b: f64| assert!((a - b).abs() <= 2e-12 * (1.0 + b.abs()), "{a} != {b}");
        for id in values.class_ids() {
            for (&a, &b) in values
                .raw(id)
                .unwrap()
                .iter()
                .zip(reference_values.raw(id).unwrap())
            {
                close(a, b);
            }
        }
        for (&a, &b) in joint_w.iter().zip(&reference_w) {
            close(a, b);
        }
        for (&a, &b) in joint_r.iter().flatten().zip(reference_r.iter().flatten()) {
            close(a, b);
        }
        let h = 1e-4;
        for coordinate in 0..9 {
            let mut plus = molecule.atoms().to_vec();
            let mut minus = plus.clone();
            plus[coordinate / 3].position[coordinate % 3] += h;
            minus[coordinate / 3].position[coordinate % 3] -= h;
            let plus = Molecule::new(plus, 0).unwrap();
            let minus = Molecule::new(minus, 0).unwrap();
            let fd = (pair_loss(&model.predict(&plus).unwrap(), &cot)
                - pair_loss(&model.predict(&minus).unwrap(), &cot))
                / (2.0 * h);
            assert!(
                (fd - joint_r[coordinate / 3][coordinate % 3]).abs() <= 2e-8 * (1.0 + fd.abs())
            );
        }
    }

    #[test]
    fn wide_network_hessian_matches_position_vjp_and_thread_count() {
        let architecture = Architecture {
            channels: 64,
            readout_hidden: 64,
            ..Architecture::unified()
        };
        let mut model = NnModel::with_species(architecture, &[1, 8], 741).unwrap();
        let mut rng = SplitMix64::new(92);
        for tensor in model.tensor_layout() {
            if (tensor.name.starts_with("readout.") || tensor.name.starts_with("global."))
                && tensor.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[tensor.offset..tensor.offset + tensor.len] {
                    *w = 0.02 * rng.next_symmetric();
                }
            }
        }
        let molecule = water();
        let cot = random_cotangent(molecule.len(), 891);
        let evaluate = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| model.nuclear_derivatives(&molecule).unwrap())
        };
        let d = evaluate(1);
        let parallel = evaluate(4);
        for id in d.values.class_ids() {
            assert_eq!(d.jacobians[id], parallel.jacobians[id]);
            assert_eq!(d.hessians[id], parallel.hessians[id]);
        }
        let mut magnitude = 0.0f64;
        for a in 0..9 {
            let h = 1e-4;
            let mut sides = Vec::new();
            for sign in [1.0, -1.0] {
                let mut atoms = molecule.atoms().to_vec();
                atoms[a / 3].position[a % 3] += sign * h;
                let probe = Molecule::new(atoms, 0).unwrap();
                let (_, cache) = model.forward(&probe, true).unwrap();
                let mut g = vec![[0.0; 3]; 3];
                model
                    .backward_positions(&probe, &cache, &cot, &mut g)
                    .unwrap();
                sides.push(g);
            }
            for b in 0..9 {
                let mut exact = 0.0;
                for id in d.values.class_ids() {
                    for (slot, weight) in cot.raw(id).unwrap().iter().enumerate() {
                        exact += weight * d.hessians[id][slot][(a, b)];
                    }
                }
                let fd = (sides[0][b / 3][b % 3] - sides[1][b / 3][b % 3]) / (2.0 * h);
                magnitude = magnitude.max(exact.abs());
                assert!(
                    (exact - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                    "{a},{b}: {exact} vs {fd}"
                );
            }
        }
        assert!(magnitude > 1e-8, "vacuous {magnitude}");
    }

    fn tiny() -> Architecture {
        Architecture {
            layers: 2,
            lmax: 2,
            hidden_lmax: 1,
            correlation: 3,
            channels: 3,
            radial_basis: 4,
            cutoff: 8.0,
            radial_hidden: 5,
            radial_depth: 1,
            readout_hidden: 4,
            readout_mode: ReadoutMode::FinalIndependent,
            avg_neighbors: 2.0,
            global_heads: true,
            density_head: false,
        }
    }

    /// Every output slot, not just one contracted Hessian-vector product.
    #[test]
    fn all_output_nuclear_hessians_match_reverse_vjp_differences() {
        let mut model = tiny_model(17);
        randomize(&mut model, 991, 0.8);
        let molecule = water();
        let derivatives = model.nuclear_derivatives(&molecule).unwrap();
        let bounded = derivatives.bounded().unwrap();
        let ndof = 3 * molecule.len();
        let step = 2e-4;
        let (_, cache) = model.forward(&molecule, true).unwrap();
        let mut nonzero = 0.0f64;
        for id in derivatives.values.class_ids() {
            for slot in 0..derivatives.values.raw(id).unwrap().len() {
                let mut cot = NnParameterShifts::zeros(molecule.len(), SHELLS_PER_ATOM);
                let mut v = vec![0.0; derivatives.values.raw(id).unwrap().len()];
                v[slot] = 1.0;
                cot.set(id, v).unwrap();
                let mut analytic = vec![[0.0; 3]; molecule.len()];
                model
                    .backward_positions(&molecule, &cache, &cot, &mut analytic)
                    .unwrap();
                for a in 0..ndof {
                    assert!(
                        (analytic[a / 3][a % 3] - derivatives.jacobians[id][(slot, a)]).abs()
                            < 1e-10
                    );
                    let mut estimates = Vec::new();
                    let mut bounded_estimates = Vec::new();
                    for h in [step, step / 2.0] {
                        let mut sides = Vec::new();
                        let mut bsides = Vec::new();
                        for sign in [1.0, -1.0] {
                            let mut atoms = molecule.atoms().to_vec();
                            atoms[a / 3].position[a % 3] += sign * h;
                            let probe = Molecule::new(atoms, 0).unwrap();
                            let (values, pcache) = model.forward(&probe, true).unwrap();
                            let mut g = vec![[0.0; 3]; molecule.len()];
                            model
                                .backward_positions(&probe, &pcache, &cot, &mut g)
                                .unwrap();
                            let bprime = crate::nn::bound::bounded_shift_derivative(
                                values.raw(id).unwrap()[slot],
                                crate::nn::registry::class(id).unwrap().bound,
                            );
                            bsides.push(g.iter().flatten().map(|v| v * bprime).collect::<Vec<_>>());
                            sides.push(g.into_iter().flatten().collect::<Vec<_>>());
                        }
                        estimates.push(
                            (0..ndof)
                                .map(|b| (sides[0][b] - sides[1][b]) / (2.0 * h))
                                .collect::<Vec<_>>(),
                        );
                        bounded_estimates.push(
                            (0..ndof)
                                .map(|b| (bsides[0][b] - bsides[1][b]) / (2.0 * h))
                                .collect::<Vec<_>>(),
                        );
                    }
                    for b in 0..ndof {
                        let exact = derivatives.hessians[id][slot][(a, b)];
                        nonzero = nonzero.max(exact.abs());
                        let fd = (4.0 * estimates[1][b] - estimates[0][b]) / 3.0;
                        assert!(
                            (exact - fd).abs() < 2e-8 * (1.0 + fd.abs()),
                            "{id}[{slot}] ({a},{b}): {exact} vs {fd}"
                        );
                        let bfd = (4.0 * bounded_estimates[1][b] - bounded_estimates[0][b]) / 3.0;
                        assert!(
                            (bounded.hessians[id][slot][(a, b)] - bfd).abs()
                                < 2e-8 * (1.0 + bfd.abs())
                        );
                    }
                    for axis in 0..3 {
                        let sum: f64 = (0..molecule.len())
                            .map(|atom| derivatives.hessians[id][slot][(a, 3 * atom + axis)])
                            .sum();
                        assert!(sum.abs() < 1e-10, "translation sum {id} {sum}");
                    }
                }
            }
        }
        assert!(nonzero > 1e-5, "vacuous Hessian: {nonzero}");
    }

    #[test]
    fn biased_radial_edges_vanish_with_their_force_and_curvature() {
        let architecture = Architecture {
            layers: 1,
            lmax: 0,
            hidden_lmax: 0,
            channels: 1,
            correlation: 1,
            radial_basis: 1,
            radial_hidden: 1,
            radial_depth: 1,
            readout_hidden: 1,
            global_heads: false,
            density_head: false,
            ..tiny()
        };
        let cutoff = architecture.cutoff;
        let mut model = NnModel::with_species(architecture, &[1], 17).unwrap();
        model.parameters.fill(1.0);
        for layer in &model.interactions[0].radial.layers {
            let start = layer.offset;
            let stop = start + layer.in_features * layer.out_features;
            model.parameters[start..stop].fill(0.0);
        }
        // Isolate the fitted atomic energy head, leaving a fully connected
        // finite message and zero shifts for every other physical parameter.
        for spec in model.tensor_layout() {
            if spec.name.starts_with("readout.") && !spec.name.contains(".increment.") {
                model.parameters[spec.offset..spec.offset + spec.len].fill(0.0);
            }
        }
        let hydrogen = |r| {
            Molecule::new(
                vec![
                    Atom {
                        atomic_number: 1,
                        position: [0.0; 3],
                    },
                    Atom {
                        atomic_number: 1,
                        position: [r, 0.0, 0.0],
                    },
                ],
                0,
            )
            .unwrap()
        };
        let energy = |r| {
            let (shifts, _) = model.forward(&hydrogen(r), false).unwrap();
            shifts
                .raw("increment")
                .unwrap()
                .iter()
                .map(|&raw| crate::nn::bound::bounded_shift(raw, 0.02))
                .sum::<f64>()
        };
        let baseline = energy(cutoff);
        assert_eq!(baseline, energy(cutoff + 0.1));
        let mut previous: Option<[f64; 3]> = None;
        for gap in [0.4, 0.2, 0.1, 0.05] {
            let r = cutoff - gap;
            let d = model
                .nuclear_derivatives(&hydrogen(r))
                .unwrap()
                .bounded()
                .unwrap();
            let gradient: f64 = (0..2).map(|s| d.jacobians["increment"][(s, 3)]).sum();
            let curvature: f64 = (0..2).map(|s| d.hessians["increment"][s][(3, 3)]).sum();
            let change = energy(r) - baseline;
            let h = 0.0001;
            let lo = energy(r - h);
            let hi = energy(r + h);
            let fd_gradient = (hi - lo) / (2.0 * h);
            let fd_curvature = (hi - 2.0 * energy(r) + lo) / (h * h);
            assert!(
                (gradient - fd_gradient).abs() < 1e-10,
                "{gradient} vs {fd_gradient}"
            );
            assert!(
                (curvature - fd_curvature).abs() < 2e-10,
                "{curvature} vs {fd_curvature}"
            );
            let values = [change.abs(), gradient.abs(), curvature.abs()];
            if let Some(p) = previous {
                for ((current, old), max_ratio) in values.iter().zip(p).zip([0.2, 0.35, 0.65]) {
                    assert!(*current < old * max_ratio, "{r}: {values:?} vs {p:?}");
                }
            } else {
                assert!(
                    values.iter().all(|&v| v > 1e-10),
                    "inactive energy path: {values:?}"
                );
            }
            eprintln!(
                "H2 radial gap {gap:.3} bohr: energy change {change:e}, gradient {gradient:e}, curvature {curvature:e}"
            );
            previous = Some(values);
        }
        for r in [cutoff, cutoff + 0.05] {
            let d = model
                .nuclear_derivatives(&hydrogen(r))
                .unwrap()
                .bounded()
                .unwrap();
            for slot in 0..2 {
                assert_eq!(d.jacobians["increment"][(slot, 3)], 0.0);
                assert_eq!(d.hessians["increment"][slot][(3, 3)], 0.0);
            }
        }

        // Put the same cutoff inside the molecular bonding region for a
        // direct test through the SCF energy and its full force adjoint.
        model.architecture.cutoff = 2.0;
        let mut uncorrected = model.clone();
        uncorrected.parameters.fill(0.0);
        let calculator = crate::GxtbCalculator::new(crate::ParameterStore::standard());
        for r in [1.9, 1.99, 2.0, 2.01] {
            let molecule = hydrogen(r);
            let opts = crate::GeneratedScfOptions::default();
            let (result, _, _, _) =
                crate::nn::consistent_calculate(&calculator, &model, &molecule, opts.clone())
                    .unwrap();
            let (reference, _, _, _) =
                crate::nn::consistent_calculate(&calculator, &uncorrected, &molecule, opts)
                    .unwrap();
            let d = model
                .nuclear_derivatives(&molecule)
                .unwrap()
                .bounded()
                .unwrap();
            let energy_change = result.energy.total() - reference.energy.total();
            let predicted: f64 = d.values.raw("increment").unwrap().iter().sum();
            assert!(
                (energy_change - predicted).abs() < 1e-12,
                "{r}: {energy_change} vs {predicted}"
            );
            for atom in 0..2 {
                for axis in 0..3 {
                    let expected: f64 = (0..2)
                        .map(|slot| d.jacobians["increment"][(slot, 3 * atom + axis)])
                        .sum();
                    let delta = result.gradient[atom][axis] - reference.gradient[atom][axis];
                    assert!(
                        (delta - expected).abs() < 1e-10,
                        "{r} {atom} {axis}: {delta} vs {expected}"
                    );
                }
            }
            eprintln!(
                "H2 at {r} bohr: SCF energy increment {energy_change:e} Eh, force increment {:e} Eh/bohr",
                reference.gradient[1][0] - result.gradient[1][0]
            );
        }
    }

    fn tiny_model(seed: u64) -> NnModel {
        NnModel::with_species(tiny(), &[1, 6, 8, 9, 17], seed).expect("model")
    }

    fn randomize(model: &mut NnModel, seed: u64, scale: f64) {
        let mut rng = SplitMix64::new(seed);
        for slot in model.parameters.iter_mut() {
            *slot = scale * rng.next_symmetric();
        }
    }

    fn random_cotangent(atoms: usize, seed: u64) -> NnParameterShifts {
        let mut rng = SplitMix64::new(seed);
        let mut cotangent = NnParameterShifts::zeros(atoms, SHELLS_PER_ATOM);
        for entry in implemented_classes() {
            let width = entry.layout.width(atoms, SHELLS_PER_ATOM);
            let values: Vec<f64> = (0..width).map(|_| rng.next_symmetric()).collect();
            cotangent.set(entry.id, values).expect("cotangent");
        }
        cotangent
    }

    fn pair_loss(shifts: &NnParameterShifts, cotangent: &NnParameterShifts) -> f64 {
        let mut total = 0.0;
        for entry in implemented_classes() {
            let a = shifts.raw(entry.id).expect("class");
            let b = cotangent.raw(entry.id).expect("class");
            total += a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>();
        }
        total
    }

    fn transformed(molecule: &Molecule, matrix: [[f64; 3]; 3], shift: [f64; 3]) -> Molecule {
        Molecule::new(
            molecule
                .atoms()
                .iter()
                .map(|atom| {
                    let p = atom.position;
                    let mut r = [0.0; 3];
                    for (row, value) in r.iter_mut().enumerate() {
                        *value = matrix[row][0] * p[0]
                            + matrix[row][1] * p[1]
                            + matrix[row][2] * p[2]
                            + shift[row];
                    }
                    Atom {
                        atomic_number: atom.atomic_number,
                        position: r,
                    }
                })
                .collect(),
            0,
        )
        .expect("moved")
    }

    /// An untrained model predicts EXACTLY zero: every readout starts at
    /// zero, so the bounded shift is zero and the calculation is baseline
    /// g-xTB bit for bit.
    #[test]
    fn an_untrained_model_predicts_exactly_zero() {
        for model in [
            tiny_model(1234),
            NnModel::new(Architecture::lite(), 7).expect("lite"),
        ] {
            let shifts = model.predict(&water()).expect("predict");
            assert!(!shifts.is_empty());
            assert_eq!(
                shifts.max_abs(),
                0.0,
                "an untrained model must predict exactly zero"
            );
        }
    }

    /// The predictions are invariant under rotation, translation AND
    /// reflection. The last is the parity statement: every coupling keeps
    /// natural parity, so the readout reads true scalars and an enantiomer
    /// gets the same shifts as its mirror image. The fixture is chiral, so a
    /// pseudoscalar leaking into the readout would show.
    #[test]
    fn the_model_is_invariant_under_rotation_and_reflection() {
        let mut model = tiny_model(99);
        randomize(&mut model, 4242, 0.5);
        let molecule = chiral();
        let reference = model.predict(&molecule).expect("predict");
        assert!(
            reference.max_abs() > 1.0e-6,
            "vacuous: {:.3e}",
            reference.max_abs()
        );
        let mut rng = SplitMix64::new(5);
        let rotation = super::super::symmetric::random_rotation(&mut rng);
        let mirror = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
        for (label, matrix) in [("rotation", rotation), ("mirror", mirror)] {
            let after = model
                .predict(&transformed(&molecule, matrix, [3.5, -1.25, 0.75]))
                .expect("predict");
            for id in reference.class_ids() {
                let before = reference.raw(id).expect("class");
                let later = after.raw(id).expect("class");
                for (index, (a, b)) in before.iter().zip(later.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < 1.0e-10 * (1.0 + a.abs()),
                        "{label}: class '{id}' slot {index}: {a:.15} vs {b:.15}"
                    );
                }
            }
        }
    }

    /// Relabelling atoms permutes the predictions rather than changing them.
    #[test]
    fn the_model_is_permutation_equivariant() {
        let mut model = tiny_model(7);
        randomize(&mut model, 31337, 0.5);
        let molecule = water();
        let reference = model.predict(&molecule).expect("predict");
        let mut swapped_atoms = molecule.atoms().to_vec();
        swapped_atoms.swap(1, 2);
        let swapped = Molecule::new(swapped_atoms, 0).expect("swapped");
        let after = model.predict(&swapped).expect("predict");
        for id in reference.class_ids() {
            let entry = super::super::registry::class(id).expect("registered");
            let before = reference.raw(id).expect("class");
            let later = after.raw(id).expect("class");
            let width = match entry.layout {
                Layout::Atom => 1,
                Layout::AtomShell => SHELLS_PER_ATOM,
                // A pooled output is INVARIANT under relabelling.
                Layout::Global(_) => {
                    for (a, b) in before.iter().zip(later) {
                        assert!((a - b).abs() < 1.0e-12, "'{id}': {a} vs {b}");
                    }
                    continue;
                }
            };
            for offset in 0..width {
                assert!((before[width + offset] - later[2 * width + offset]).abs() < 1.0e-12);
            }
        }
    }

    /// Two molecules further apart than the cutoff share no edges, so each
    /// atom's shift equals the one it has alone (size consistency of the
    /// per-atom and per-atom-shell outputs). The GLOBAL outputs are not
    /// separable by construction — their input is the pooled sum — and are
    /// gated separately (`the_global_heads_read_the_pooled_sum_and_q_m`).
    #[test]
    fn distant_fragments_are_exactly_separable() {
        let mut model = tiny_model(5);
        randomize(&mut model, 555, 0.5);
        let single = water();
        let alone = model.predict(&single).expect("predict");
        let mut atoms = single.atoms().to_vec();
        atoms.extend(single.atoms().iter().map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: [atom.position[0] + 40.0, atom.position[1], atom.position[2]],
        }));
        let together = model
            .predict(&Molecule::new(atoms, 0).expect("pair"))
            .expect("predict");
        for id in alone.class_ids() {
            let entry = super::super::registry::class(id).expect("registered");
            let width = match entry.layout {
                Layout::Atom => 1,
                Layout::AtomShell => SHELLS_PER_ATOM,
                Layout::Global(_) => continue,
            };
            let solo = alone.raw(id).expect("class");
            let joint = together.raw(id).expect("class");
            for index in 0..solo.len() {
                assert_eq!(
                    solo[index].to_bits(),
                    joint[index].to_bits(),
                    "'{id}' {index}"
                );
                assert_eq!(solo[index].to_bits(), joint[index + 3 * width].to_bits());
            }
        }
    }

    /// The global heads read `(Q, M, Σ_i z_i)`: the pooled input of two
    /// distant copies is twice the single copy's, the charge and the
    /// multiplicity reach the output, and the heads are exactly inactive under
    /// a cell and on a structure with an uncovered element.
    #[test]
    fn the_global_heads_read_the_pooled_sum_and_q_m() {
        let mut model = tiny_model(41);
        randomize(&mut model, 4141, 0.5);
        let single = water();
        let k = model.architecture.channels;
        let scalars = |molecule: &Molecule| -> Vec<f64> {
            let (_, cache) = model.forward(molecule, true).expect("forward");
            cache.global[0][0].clone()
        };
        let mut atoms = single.atoms().to_vec();
        atoms.extend(single.atoms().iter().map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: [atom.position[0] + 40.0, atom.position[1], atom.position[2]],
        }));
        let pair = Molecule::new(atoms, 0).expect("pair");
        let (one, two) = (scalars(&single), scalars(&pair));
        assert_eq!(one.len(), GLOBAL_CONTEXT + k);
        assert_eq!(
            (one[0], one[1]),
            (0.0, 1.0),
            "(Q, M) of neutral singlet water"
        );
        for c in 0..k {
            let (a, b) = (one[GLOBAL_CONTEXT + c], two[GLOBAL_CONTEXT + c]);
            assert!(
                (b - 2.0 * a).abs() <= 1.0e-12 * (1.0 + a.abs()),
                "channel {c}: {b} vs 2×{a}"
            );
        }
        let neutral = model.predict(&single).expect("neutral");
        let cation = model
            .predict(
                &Molecule::with_charge_and_multiplicity(single.atoms().to_vec(), 1, 2)
                    .expect("cation"),
            )
            .expect("cation");
        let moved = |id: &str| -> f64 {
            neutral
                .raw(id)
                .unwrap()
                .iter()
                .zip(cation.raw(id).unwrap())
                .fold(0.0f64, |acc, (a, b)| acc.max((a - b).abs()))
        };
        assert!(
            moved("h0_kshell") > 1.0e-6,
            "(Q, M) did not reach the global output"
        );
        assert_eq!(moved("increment"), 0.0, "(Q, M) reached a per-atom head");
        let mut covered = model.clone();
        covered.covered_elements = vec![8];
        let masked = covered.predict(&single).expect("masked");
        assert_eq!(
            masked.raw("h0_kshell").unwrap(),
            &[0.0; 4],
            "an uncovered atom must switch the global heads off"
        );
        let (_, cache) = covered.forward(&single, true).expect("forward");
        assert!(
            cache.global.is_empty(),
            "inactive heads must send no cotangent"
        );
    }

    /// The contraction weights are ELEMENT-dependent: two atoms that differ
    /// only in their species row get different shifts, and an element outside
    /// the species list uses the shared row.
    #[test]
    fn the_contraction_weights_are_element_dependent() {
        let mut model = tiny_model(3);
        randomize(&mut model, 77, 0.5);
        let base = model.predict(&water()).expect("predict");
        let mut other = model.clone();
        // Perturb only oxygen's contraction row of layer 0.
        let layer = &other.interactions[0];
        let basis = layer.product.basis_count();
        let k = other.architecture.channels;
        let row = layer.product_offset + other.slot_of(8) * basis * k;
        for slot in &mut other.parameters[row..row + basis * k] {
            *slot += 0.1;
        }
        let changed = other.predict(&water()).expect("predict");
        assert!(
            (base.raw("increment").unwrap()[0] - changed.raw("increment").unwrap()[0]).abs() > 1e-9,
            "oxygen's own row did not reach oxygen"
        );
        assert_eq!(
            model.slot_of(92),
            model.species().len(),
            "uranium takes the shared row"
        );
    }

    /// The training VJP matches a central difference of the forward pass for
    /// EVERY parameter (random cotangent: a VJP can be right on the diagonal
    /// and transposed off it). Parameters of species rows the fixture does not
    /// use must get exactly zero.
    #[test]
    fn the_training_vjp_matches_a_finite_difference() {
        let mut model = tiny_model(3);
        randomize(&mut model, 20260828, 0.4);
        let molecule = water();
        let cotangent = random_cotangent(molecule.len(), 1);
        let (_, cache) = model.forward(&molecule, true).expect("forward");
        let mut grad = vec![0.0; model.parameter_count()];
        model
            .backward(&molecule, &cache, &cotangent, &mut grad)
            .expect("backward");
        let step = 1.0e-6;
        let mut probe = model.clone();
        let mut worst = 0.0f64;
        for index in 0..model.parameter_count() {
            let original = model.parameters[index];
            probe.parameters[index] = original + step;
            let plus = pair_loss(&probe.predict(&molecule).unwrap(), &cotangent);
            probe.parameters[index] = original - step;
            let minus = pair_loss(&probe.predict(&molecule).unwrap(), &cotangent);
            probe.parameters[index] = original;
            let numerical = (plus - minus) / (2.0 * step);
            let error = (grad[index] - numerical).abs() / (1.0 + numerical.abs());
            worst = worst.max((grad[index] - numerical).abs());
            assert!(
                error < 1.0e-6,
                "dL/dθ[{index}] = {:.12e} vs FD {numerical:.12e}",
                grad[index]
            );
        }
        assert!(grad.iter().any(|g| g.abs() > 1.0e-6), "vacuous");
        let _ = worst;
    }

    /// The POSITION VJP matches a central difference of the forward pass for
    /// every atom and axis — this derivative IS the NN half of the force.
    #[test]
    fn the_position_vjp_matches_a_finite_difference() {
        let mut model = tiny_model(13);
        randomize(&mut model, 999, 0.8);
        let molecule = chiral();
        let cotangent = random_cotangent(molecule.len(), 3);
        let (_, cache) = model.forward(&molecule, true).expect("forward");
        let mut analytic = vec![[0.0f64; 3]; molecule.len()];
        model
            .backward_positions(&molecule, &cache, &cotangent, &mut analytic)
            .expect("backward_positions");
        let step = 1.0e-6;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                let mut plus = molecule.atoms().to_vec();
                plus[atom].position[axis] += step;
                let mut minus = molecule.atoms().to_vec();
                minus[atom].position[axis] -= step;
                let lp = pair_loss(
                    &model.predict(&Molecule::new(plus, 0).unwrap()).unwrap(),
                    &cotangent,
                );
                let lm = pair_loss(
                    &model.predict(&Molecule::new(minus, 0).unwrap()).unwrap(),
                    &cotangent,
                );
                let numerical = (lp - lm) / (2.0 * step);
                worst = worst.max((analytic[atom][axis] - numerical).abs());
                scale = scale.max(numerical.abs());
            }
        }
        assert!(scale > 1.0e-4, "vacuous: {scale:.3e}");
        assert!(
            worst <= 1.0e-6 * (1.0 + scale),
            "position VJP vs FD: {worst:.3e} (scale {scale:.3e})"
        );
    }

    /// An atom the model does not cover gets a zero shift AND sends no
    /// cotangent upstream.
    #[test]
    fn an_uncovered_atom_is_masked_both_ways() {
        let mut model = tiny_model(21);
        randomize(&mut model, 8, 0.5);
        model.covered_elements = vec![8];
        let molecule = water();
        let shifts = model.predict(&molecule).expect("predict");
        let increment = shifts.raw("increment").expect("increment");
        assert_eq!(increment[1], 0.0);
        assert_eq!(increment[2], 0.0);
        let mut only_hydrogen = NnParameterShifts::zeros(3, SHELLS_PER_ATOM);
        only_hydrogen
            .set("increment", vec![0.0, 1.0, 1.0])
            .expect("set");
        let (_, cache) = model.forward(&molecule, true).expect("forward");
        let mut grad = vec![0.0; model.parameter_count()];
        model
            .backward(&molecule, &cache, &only_hydrogen, &mut grad)
            .expect("backward");
        assert!(
            grad.iter().all(|g| *g == 0.0),
            "a masked output leaked a gradient"
        );
        // Nor does the covered oxygen read the hydrogens beside it.
        let mut oxygen = NnParameterShifts::zeros(3, SHELLS_PER_ATOM);
        oxygen.set("increment", vec![1.0, 0.0, 0.0]).expect("set");
        model
            .backward(&molecule, &cache, &oxygen, &mut grad)
            .expect("backward");
        assert!(grad.iter().any(|g| *g != 0.0), "oxygen itself learns");
        let k = model.architecture.channels;
        let row = model.embedding_offset + model.slot_of(1) * k;
        assert!(
            grad[row..row + k].iter().all(|g| *g == 0.0),
            "an element outside the training got a gradient through its neighbour"
        );
        assert!(cache.edges.is_empty());
        let alone = Molecule::new(molecule.atoms()[..1].to_vec(), 0).expect("oxygen");
        assert_eq!(
            increment[0].to_bits(),
            model
                .predict(&alone)
                .expect("alone")
                .raw("increment")
                .expect("increment")[0]
                .to_bits()
        );
    }

    /// Growing a trained model along every nested knob at once — channels,
    /// `lmax`, `hidden_lmax`, correlation, radial basis and width, readout
    /// width, and a new element — leaves its predictions unchanged (to the
    /// round-off of the recomputed product basis; bar 1e-10 of the output
    /// scale, set before the run), and every kind of new weight receives a
    /// nonzero gradient, so training continues from the small model's
    /// optimum. The chiral fixture carries C, F and Cl: the source covers
    /// only H, O, F and Cl, so its carbon uses the shared row, and the grown
    /// model's new carbon row must start as that shared row.
    #[test]
    fn growing_preserves_every_prediction() {
        let small = Architecture {
            layers: 2,
            lmax: 1,
            hidden_lmax: 0,
            correlation: 2,
            channels: 3,
            radial_basis: 4,
            cutoff: 8.0,
            radial_hidden: 4,
            radial_depth: 2,
            readout_hidden: 3,
            readout_mode: ReadoutMode::FinalIndependent,
            avg_neighbors: 2.0,
            global_heads: true,
            density_head: false,
        };
        let mut model = NnModel::with_species(small.clone(), &[1, 8, 9, 17], 3).expect("small");
        randomize(&mut model, 2718, 0.4);
        let large = Architecture {
            lmax: 2,
            hidden_lmax: 1,
            correlation: 3,
            channels: 5,
            radial_basis: 6,
            radial_hidden: 7,
            readout_hidden: 5,
            readout_mode: ReadoutMode::FinalIndependent,
            avg_neighbors: 99.0,
            ..small.clone()
        };
        let grown = model.grow(&large, &[6], 17).expect("grow");
        assert_eq!(
            grown.architecture.avg_neighbors, 2.0,
            "avg_neighbors is the source's"
        );
        assert!(grown.parameter_count() > 2 * model.parameter_count());
        let molecule = chiral();
        let before = model.predict(&molecule).expect("before");
        let after = grown.predict(&molecule).expect("after");
        let scale = before.max_abs();
        assert!(scale > 1.0e-3, "vacuous: {scale:.3e}");
        for id in before.class_ids() {
            let (a, b) = (before.raw(id).unwrap(), after.raw(id).unwrap());
            // Coverage, including carbon's masked output, must be unchanged.
            for (index, (x, y)) in a.iter().zip(b).enumerate() {
                assert!(
                    (x - y).abs() <= 1.0e-10 * scale,
                    "'{id}' slot {index}: {x:.15e} before growth, {y:.15e} after"
                );
            }
        }
        // Every kind of new weight learns from the first step.
        let cotangent = random_cotangent(molecule.len(), 5);
        let (_, cache) = grown.forward(&molecule, true).expect("forward");
        let mut grad = vec![0.0; grown.parameter_count()];
        grown
            .backward(&molecule, &cache, &cotangent, &mut grad)
            .expect("backward");
        assert!(grad.iter().any(|g| *g != 0.0));
        // Function-preserving zero connections delay upstream gradients.
        // New angular features must nevertheless become trainable after the
        // connecting weights move; they must not be permanently dead.
        let mut trained = grown.clone();
        for _ in 0..3 {
            for (weight, g) in trained.parameters.iter_mut().zip(&grad) {
                *weight -= 0.1 * g;
            }
            let (_, cache) = trained.forward(&molecule, true).expect("forward");
            grad.fill(0.0);
            trained
                .backward(&molecule, &cache, &cotangent, &mut grad)
                .expect("backward");
        }
        let angular = trained
            .tensor_layout()
            .into_iter()
            .find(|s| s.name == "interaction.0.a_linear.l2.weight")
            .expect("new angular block");
        assert!(
            grad[angular.offset..angular.offset + angular.len]
                .iter()
                .any(|g| *g != 0.0),
            "new angular block stayed disconnected"
        );

        // A model WITHOUT global heads grows into one with them: the per-atom
        // predictions are kept and the fresh global heads start at zero.
        let bare = Architecture {
            global_heads: false,
            density_head: false,
            ..small.clone()
        };
        let mut plain = NnModel::with_species(bare, &[1, 8, 9, 17], 3).expect("plain");
        randomize(&mut plain, 2719, 0.4);
        let with_heads = plain.grow(&small, &[], 5).expect("grow the global heads");
        let (before, after) = (
            plain.predict(&molecule).unwrap(),
            with_heads.predict(&molecule).unwrap(),
        );
        for id in before.class_ids() {
            for (x, y) in before.raw(id).unwrap().iter().zip(after.raw(id).unwrap()) {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "'{id}' moved when the global heads were added"
                );
            }
        }
    }

    /// A target that does not contain the source as a sub-model is refused
    /// by name rather than grown into something that predicts differently.
    #[test]
    fn growth_refuses_a_non_nested_target() {
        let model = tiny_model(1);
        for (name, target) in [
            (
                "layers",
                Architecture {
                    layers: 3,
                    ..tiny()
                },
            ),
            (
                "radial_depth",
                Architecture {
                    radial_depth: 2,
                    ..tiny()
                },
            ),
            (
                "cutoff",
                Architecture {
                    cutoff: 9.0,
                    ..tiny()
                },
            ),
            (
                "channels",
                Architecture {
                    channels: 2,
                    ..tiny()
                },
            ),
            (
                "correlation",
                Architecture {
                    correlation: 2,
                    ..tiny()
                },
            ),
            (
                "global_heads",
                Architecture {
                    global_heads: false,
            density_head: false,
                    ..tiny()
                },
            ),
        ] {
            let error = model.grow(&target, &[], 0).expect_err(name).to_string();
            assert!(error.contains(name), "{name}: {error}");
        }
    }

    /// The presets form the nested ladder the documentation promises.
    #[test]
    fn the_presets_are_a_nested_ladder() {
        let lite = NnModel::with_species(Architecture::lite(), &[1, 6], 0).expect("lite");
        let medium = lite
            .grow(&Architecture::medium(), &[], 0)
            .expect("lite -> medium");
        medium
            .grow(&Architecture::mace(), &[], 0)
            .expect("medium -> mace");
        // The two encoder sizes of the NN-xTB paper are nested as well.
        let benchmark =
            NnModel::with_species(Architecture::benchmark(), &[1, 6], 0).expect("benchmark");
        benchmark
            .grow(&Architecture::unified(), &[], 0)
            .expect("benchmark -> unified");
    }

    /// COST PROBE (ignored): wall time of the network's own passes for the
    /// `unified` preset (4 layers, 256 channels, `lmax = 3`) and `lite`, on
    /// caffeine and imatinib: the forward pass with its cache, the training
    /// VJP, the position VJP, and the nuclear second derivatives on water
    /// (per atom pair, the unit `nuclear_derivatives` repeats `nat(nat+1)/2`
    /// times). Weights are randomized small so every path carries numbers.
    #[test]
    #[ignore]
    fn probe_network_cost() {
        use crate::molecule::CoordinateUnit;
        let molecules = [
            ("water", "data/water.xyz"),
            ("caffeine", "validation/oracle/parity_cases/caffeine.xyz"),
            (
                "imatinib",
                "validation/oracle/official-v2.0.1/drug/dr47_imatinib.optimized.xyz",
            ),
        ];
        for (preset, architecture) in [
            ("lite", Architecture::lite()),
            ("unified", Architecture::unified()),
        ] {
            let mut model = NnModel::with_species(architecture, &[1, 6, 7, 8], 5).expect("model");
            randomize(&mut model, 99, 0.02);
            println!("[{preset}] {} parameters", model.parameter_count());
            for (name, path) in molecules {
                let molecule =
                    Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("xyz");
                let started = Instant::now();
                let (shifts, cache) = model.forward(&molecule, true).expect("forward");
                let forward = started.elapsed().as_secs_f64();
                let cotangent = random_cotangent(molecule.len(), 3);
                let mut grad = vec![0.0; model.parameter_count()];
                let started = Instant::now();
                model
                    .backward(&molecule, &cache, &cotangent, &mut grad)
                    .expect("backward");
                let backward = started.elapsed().as_secs_f64();
                let mut positions = vec![[0.0f64; 3]; molecule.len()];
                let started = Instant::now();
                model
                    .backward_positions(&molecule, &cache, &cotangent, &mut positions)
                    .expect("backward_positions");
                let position_vjp = started.elapsed().as_secs_f64();
                println!(
                    "[{preset}] {name} ({} atoms, {} edges): forward {forward:.4} s, training \
                     VJP {backward:.4} s, position VJP {position_vjp:.4} s; max |x| {:.3e}",
                    molecule.len(),
                    cache.edges.len(),
                    shifts.max_abs()
                );
                if name == "water" {
                    let started = Instant::now();
                    let derivatives = model.nuclear_derivatives(&molecule).expect("nuclear");
                    let elapsed = started.elapsed().as_secs_f64();
                    let pairs = molecule.len() * (molecule.len() + 1) / 2;
                    println!(
                        "[{preset}] water nuclear second derivatives: {elapsed:.3} s for {pairs} \
                         atom pairs ({:.4} s per pair); {} classes",
                        elapsed / pairs as f64,
                        derivatives.hessians.len()
                    );
                }
            }
        }
    }

    /// STATIC COST MODEL (ignored; design §12 (NN-xTB performance), the `static first` rule):
    /// the multiply-add count of every component of one `unified` forward
    /// pass, per layer, from the architecture alone plus the molecule's edge
    /// count. Printed next to nothing measured — the measured per-component
    /// times of `nn_cost_probe` divide into these to give the achieved rate.
    #[test]
    #[ignore]
    fn unified_cost_model() {
        use crate::molecule::CoordinateUnit;
        let model =
            NnModel::with_species(Architecture::unified(), &[1, 6, 7, 8], 5).expect("model");
        let k = model.architecture.channels as f64;
        for (name, path) in [
            ("caffeine", "validation/oracle/parity_cases/caffeine.xyz"),
            (
                "imatinib",
                "validation/oracle/official-v2.0.1/drug/dr47_imatinib.optimized.xyz",
            ),
        ] {
            let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("xyz");
            let basis =
                BesselBasis::new(model.architecture.radial_basis, model.architecture.cutoff);
            let edges = model.build_edges(&molecule, &basis).expect("edges").len() as f64;
            let atoms = molecule.len() as f64;
            let mut total = [0.0f64; 6];
            for (index, layer) in model.interactions.iter().enumerate() {
                let ic = component_count(layer.input_lmax) as f64;
                let oc = component_count(layer.output_lmax) as f64;
                let c = model.architecture.components() as f64;
                let radial: f64 = layer
                    .radial
                    .layers
                    .iter()
                    .map(|l| (l.in_features * l.out_features) as f64)
                    .sum::<f64>()
                    * edges;
                let entries: usize = layer
                    .paths
                    .iter()
                    .map(|&p| model.cg.paths()[p].entries.len())
                    .sum();
                let pairs: usize = layer
                    .paths
                    .iter()
                    .map(|&p| {
                        let path = &model.cg.paths()[p];
                        let mut seen = std::collections::BTreeSet::new();
                        for entry in &path.entries {
                            seen.insert((entry.m1, entry.m3));
                        }
                        seen.len()
                    })
                    .sum();
                println!(
                    "[{name}] layer {index}: {entries} CG entries vs {pairs} distinct (m1, m3) pairs"
                );
                let message = edges * entries as f64 * k * 2.0;
                let mixes = atoms * (ic + c + oc) * k * k;
                let skip = if layer.skip.is_some() {
                    atoms * ic.min(oc) * k * k
                } else {
                    0.0
                };
                let product: f64 = layer
                    .product
                    .contractions
                    .iter()
                    .map(|contraction| {
                        (contraction.monomials.len() * contraction.order
                            + contraction.entries.len() * 2) as f64
                    })
                    .sum::<f64>()
                    * atoms
                    * k;
                println!(
                    "[{name}] layer {index}: {} paths, {entries} CG entries, radial out {}, product \
                     basis {}; MACs: radial {:.3e}, message {:.3e}, mixes {:.3e}, skip {:.3e}, \
                     product {:.3e}",
                    layer.paths.len(),
                    layer.radial.out_features(),
                    layer.product.basis_count(),
                    radial,
                    message,
                    mixes,
                    skip,
                    product
                );
                for (slot, value) in total
                    .iter_mut()
                    .zip([radial, message, mixes, skip, product, 0.0])
                {
                    *slot += value;
                }
            }
            let sum: f64 = total.iter().sum();
            println!(
                "[{name}] {atoms} atoms, {edges} edges: forward MACs radial {:.3e}, message {:.3e}, \
                 mixes {:.3e}, skip {:.3e}, product {:.3e}; total {:.3e} ({:.2} GFLOP)",
                total[0],
                total[1],
                total[2],
                total[3],
                total[4],
                sum,
                2.0 * sum / 1.0e9
            );
        }
    }

    /// The layout tiles the parameter vector and no equivariant (`l ≥ 1`)
    /// channel mixing carries a bias.
    #[test]
    fn the_layout_tiles_the_vector_and_equivariant_maps_have_no_bias() {
        let model = tiny_model(1);
        let layout = model.tensor_layout();
        let mut cursor = 0usize;
        for spec in &layout {
            assert_eq!(spec.offset, cursor, "{}", spec.name);
            assert_eq!(
                spec.len,
                spec.shape.iter().product::<usize>(),
                "{}",
                spec.name
            );
            cursor += spec.len;
            let equivariant = spec.name.contains(".up.")
                || spec.name.contains(".a_linear.")
                || spec.name.contains(".m_linear.");
            assert!(
                !(equivariant && spec.name.ends_with(".bias")),
                "{}",
                spec.name
            );
        }
        assert_eq!(cursor, model.parameter_count());
    }
}
