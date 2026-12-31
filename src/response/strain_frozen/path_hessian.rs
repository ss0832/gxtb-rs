// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The FROZEN part of the NN-xTB path Hessian, `∂²L/∂c_a∂c_b|_{P,W}`, by
//! local second-order adjoints (design §12 (NN-xTB performance), item H1).
//!
//! # The object
//!
//! Along the network's path `c_a` the nucleus coordinate `R_a` moves and
//! every parameter slot `k` follows with the seed increment
//! `u_k(t) = Σ_a J_ka t_a + ½ Σ_ab C_k,ab t_a t_b` (a MULTIPLICATIVE class
//! carries `exp(·) − 1` of that, `crate::nn::hessian`). The frozen functional
//! `L[P, W; R, u]` ([`super::FrozenContext`]) is a sum of LOCAL terms: a
//! shell-pair integral block contracted with `P` or `W`, a shell-pair or
//! atom-pair kernel element, a per-shell or per-atom function. Each term reads
//! a handful of variables: the positions of its atoms (through their
//! difference vector), the parameter slots of its shells and atoms, the
//! per-atom DRIVERS (`q_EEQ`, `CN^basis`, `CN^H0`) and, for the outer
//! sectors, the small intermediates (Mulliken shell charges, AES moments,
//! anisotropy fields).
//!
//! With `V` that variable set and `W = dV/dc` (`|V| × 3N`), the chain rule
//! for the path Hessian is
//!
//! ```text
//! ∂²L/∂c_a∂c_b = [Wᵀ G W]_ab + Σ_d β_d ∂²d/∂c_a∂c_b + Σ_k β_k ∂²u_k/∂c_a∂c_b
//! ```
//!
//! with `G = Σ_terms (weight · ∇²term)` the local Hessians scattered into
//! `V`, `β = Σ_terms weight · ∇term` the adjoints, `d` the drivers (their own
//! second derivatives: the EEQ-BC charge node below, the coordination numbers
//! as pair terms of `G`) and `∂²u_k = C_k (+ J_k J_kᵀ` for a multiplicative
//! class). Every local Hessian is ONE small second-order Jet over the term's
//! own variables, so the cost is `O(terms)` Jet evaluations plus the dense
//! `WᵀGW` — instead of `nat(nat+1)/2` evaluations of the WHOLE functional on
//! atom-pair seeds.
//!
//! # The EEQ-BC charge node
//!
//! `x = A(R)⁻¹ C(R) x̃(R, χ)` (the augmented KKT system of
//! `formula::eeqbc`). `A` and `C` do not read `χ` and `x̃` is affine in it,
//! so with `λ = A⁻¹β` and `δx_b = −A⁻¹ C J_χ,b`
//!
//! ```text
//! βᵀ ∂²x/∂c_a∂c_b = βᵀ ∂²x/∂R_a∂R_b − λᵀ(∂_aA)δx_b − λᵀ(∂_aC)J_χ,b + (a ↔ b)
//!                   − (Cλ)·C_χ,ab
//! ```
//!
//! — the production `R`–`R` table of the raw-overlap Hessian context, the
//! first nuclear derivatives of `A` and `C`, and the χ adjoint `−Cλ` in the
//! slot-curvature term.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::error::{GxtbError, Result};
use crate::jet::builder::{
    AcpProjectors, JetDirections, JetElementBuilder, MatrixKind, ParameterSeeds, SeededGeometry,
    ShellCoefficients,
};
use crate::jet::seed::Direction;
use crate::jet::{Jet, Scalar};
use crate::matrix::Matrix;

use super::FrozenContext;

/// One parameter slot on the path, in the seed's convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PathParameter {
    /// The registry class id.
    pub(crate) class: &'static str,
    /// The slot within the class layout.
    pub(crate) slot: usize,
    /// Whether the seed carries `exp(Δ) − 1` (a multiplicative class).
    pub(crate) multiplicative: bool,
}

/// The second-order path coefficient `C_k` of every slot's increment BEFORE
/// the multiplicative `exp − 1` map.
pub(crate) enum SlotCurvature {
    /// `C_k,ab = second_k · raw_ka · raw_kb` (the contracted route: the
    /// bounded map's own curvature; the network's is added elsewhere).
    RankOne { second: Vec<f64>, raw: Matrix },
    /// One `3N × 3N` matrix per slot (the atom-pair route).
    Dense(Vec<Matrix>),
}

/// The network's path through the parameter tables.
pub(crate) struct ParameterPath {
    /// The slots that move, in row order of `rates`.
    pub(crate) parameters: Vec<PathParameter>,
    /// `rates[(k, a)] = ∂u_k/∂c_a` (`nslot × 3N`).
    pub(crate) rates: Matrix,
    /// The second-order coefficients.
    pub(crate) curvature: SlotCurvature,
    /// `∂f/∂c` of the features the density head reads (`nfeature × 3N`), for a
    /// model that has one. Their own second derivatives are the caller's.
    pub(crate) features: Option<Matrix>,
}

impl ParameterPath {
    /// `C_k,ab` as the seed carries it (before `exp − 1`): the atom-pair
    /// reference of the gate.
    #[cfg(test)]
    pub(crate) fn raw_curvature(&self, k: usize, a: usize, b: usize) -> f64 {
        match &self.curvature {
            SlotCurvature::RankOne { second, raw } => second[k] * raw[(k, a)] * raw[(k, b)],
            SlotCurvature::Dense(matrices) => matrices[k][(a, b)],
        }
    }

    /// `Σ_k β_k ∂²u_k/∂c∂c` — the slot-curvature term of the path Hessian.
    fn curvature_term(&self, adjoint: &[f64], ndof: usize) -> Matrix {
        let mut out = Matrix::zeros(ndof, ndof);
        for (k, parameter) in self.parameters.iter().enumerate() {
            let beta = adjoint[k];
            if beta == 0.0 {
                continue;
            }
            match &self.curvature {
                SlotCurvature::RankOne { second, raw } => {
                    let factor = beta * second[k];
                    if factor != 0.0 {
                        for a in 0..ndof {
                            let ra = factor * raw[(k, a)];
                            if ra == 0.0 {
                                continue;
                            }
                            for b in 0..ndof {
                                out[(a, b)] += ra * raw[(k, b)];
                            }
                        }
                    }
                }
                SlotCurvature::Dense(matrices) => {
                    for a in 0..ndof {
                        for b in 0..ndof {
                            out[(a, b)] += beta * matrices[k][(a, b)];
                        }
                    }
                }
            }
            if parameter.multiplicative {
                for a in 0..ndof {
                    let ra = beta * self.rates[(k, a)];
                    if ra == 0.0 {
                        continue;
                    }
                    for b in 0..ndof {
                        out[(a, b)] += ra * self.rates[(k, b)];
                    }
                }
            }
        }
        out
    }
}

/// Which sectors of the frozen functional the path Hessian assembles (the
/// `SectorEnergy` names); `None` is every sector this route implements.
pub(crate) type SectorSelection<'s> = Option<&'s [&'s str]>;

/// The sectors this route assembles.
pub(crate) const PATH_SECTORS: &[&str] = &[
    "h0",
    "overlap.pulay",
    "charge.first_onsite",
    "charge.first_offsite",
    "charge.second",
    "charge.third_onsite",
    "charge.third_twobody",
    "charge.fourth",
    "charge.repulsion",
    "charge.d4",
    "dispersion.atm",
    "acp",
    "aes_mult",
    "h0_anisotropy",
    "exchange.direct",
];

/// The sectors that read the Mulliken charges.
const MULLIKEN_SECTORS: &[&str] = &[
    "charge.first_onsite",
    "charge.first_offsite",
    "charge.second",
    "charge.third_onsite",
    "charge.third_twobody",
    "charge.fourth",
    "charge.repulsion",
    "charge.d4",
    "aes_mult",
    "exchange.direct",
];

fn wanted(selection: SectorSelection<'_>, name: &str) -> bool {
    match selection {
        None => PATH_SECTORS.contains(&name),
        Some(names) => names.contains(&name),
    }
}

// ---------------------------------------------------------------------------
// The variable space
// ---------------------------------------------------------------------------

/// Row offsets of the variable space `V`.
struct Space {
    nat: usize,
    ndof: usize,
    param0: usize,
    q_eeq0: usize,
    cn_basis0: usize,
    cn_h00: usize,
    cn_d40: usize,
    q_shell0: usize,
    dipole0: usize,
    quadrupole0: usize,
    field0: usize,
    size: usize,
    params: HashMap<(&'static str, usize), usize>,
    /// The shells of every atom (its Mulliken charge is their sum).
    atom_shells: Vec<Vec<usize>>,
}

impl Space {
    fn new(nat: usize, shell_atoms: &[usize], path: &ParameterPath, basis_cn_is_h0: bool) -> Self {
        let ndof = 3 * nat;
        let param0 = ndof;
        let nparam = path.parameters.len();
        let q_eeq0 = param0 + nparam;
        let cn_h00 = q_eeq0 + nat;
        let (cn_basis0, cn_d40) = if basis_cn_is_h0 {
            (cn_h00, cn_h00 + nat)
        } else {
            (cn_h00 + nat, cn_h00 + 2 * nat)
        };
        let q_shell0 = cn_d40 + nat;
        let dipole0 = q_shell0 + shell_atoms.len();
        let quadrupole0 = dipole0 + 3 * nat;
        let field0 = quadrupole0 + 6 * nat;
        let size = field0 + 3 * nat;
        let params = path
            .parameters
            .iter()
            .enumerate()
            .map(|(k, p)| ((p.class, p.slot), param0 + k))
            .collect();
        let mut atom_shells = vec![Vec::new(); nat];
        for (shell, &atom) in shell_atoms.iter().enumerate() {
            atom_shells[atom].push(shell);
        }
        Self {
            nat,
            ndof,
            param0,
            q_eeq0,
            cn_basis0,
            cn_h00,
            cn_d40,
            q_shell0,
            dipole0,
            quadrupole0,
            field0,
            size,
            params,
            atom_shells,
        }
    }

    fn position(&self, atom: usize, axis: usize) -> usize {
        3 * atom + axis
    }

    fn param(&self, class: &'static str, slot: usize) -> Option<usize> {
        self.params.get(&(class, slot)).copied()
    }

    fn q_eeq(&self, atom: usize) -> usize {
        self.q_eeq0 + atom
    }

    fn cn_basis(&self, atom: usize) -> usize {
        self.cn_basis0 + atom
    }

    fn cn_h0(&self, atom: usize) -> usize {
        self.cn_h00 + atom
    }

    fn cn_d4(&self, atom: usize) -> usize {
        self.cn_d40 + atom
    }

    fn q_shell(&self, shell: usize) -> usize {
        self.q_shell0 + shell
    }

    /// The AES dipole component `axis` of `atom`.
    fn dipole(&self, atom: usize, axis: usize) -> usize {
        self.dipole0 + 3 * atom + axis
    }

    /// The AES symmetric quadrupole component `k` (`AES_QUAD_ROWCOL`).
    fn quadrupole(&self, atom: usize, k: usize) -> usize {
        self.quadrupole0 + 6 * atom + k
    }

    /// The H0-anisotropy field component `axis` of `atom`.
    fn field(&self, atom: usize, axis: usize) -> usize {
        self.field0 + 3 * atom + axis
    }

    /// The Mulliken atom charge: the sum of its shells' rows.
    fn q_atom(&self, atom: usize) -> LocalVar {
        let mut v = LocalVar::default();
        for &shell in &self.atom_shells[atom] {
            v.rows[v.len as usize] = (self.q_shell(shell), 1.0);
            v.len += 1;
        }
        v
    }
}

/// A local Jet variable as a linear combination of at most four `V` rows.
#[derive(Clone, Copy, Debug, Default)]
struct LocalVar {
    rows: [(usize, f64); 4],
    len: u8,
}

impl LocalVar {
    fn none() -> Self {
        Self::default()
    }

    fn one(row: usize) -> Self {
        let mut v = Self::default();
        v.rows[0] = (row, 1.0);
        v.len = 1;
        v
    }

    fn maybe(row: Option<usize>) -> Self {
        row.map_or_else(Self::none, Self::one)
    }

    /// `x_plus − x_minus` (a difference-vector component).
    fn difference(plus: usize, minus: usize) -> Self {
        let mut v = Self::default();
        v.rows[0] = (plus, 1.0);
        v.rows[1] = (minus, -1.0);
        v.len = 2;
        v
    }

    fn is_live(&self) -> bool {
        self.len > 0
    }

    fn rows(&self) -> &[(usize, f64)] {
        &self.rows[..self.len as usize]
    }
}

/// One term's weighted local gradient and Hessian, ready to scatter, and the
/// first-order local gradients of the intermediates the term defines.
struct Local {
    vars: Vec<LocalVar>,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
    /// `(V row of an intermediate, ∂(this term's share of it)/∂local vars,
    /// the share's value)`.
    outputs: Vec<(usize, Vec<f64>, f64)>,
}

impl Local {
    fn from_jet<const K: usize, const NC: usize>(
        jet: &Jet<K, 2, NC>,
        vars: &[LocalVar; K],
        weight: f64,
    ) -> Self {
        let gradient = jet.gradient();
        let hessian = jet.hessian();
        let mut out = Self {
            vars: vars.to_vec(),
            gradient: vec![0.0; K],
            hessian: vec![0.0; K * K],
            outputs: Vec::new(),
        };
        for i in 0..K {
            if !vars[i].is_live() {
                continue;
            }
            out.gradient[i] = weight * gradient[i];
            for j in 0..K {
                if vars[j].is_live() {
                    out.hessian[i * K + j] = weight * hessian[i][j];
                }
            }
        }
        out
    }

    /// Record `jet` as this term's share of the intermediate on `row`.
    fn output<const K: usize, const NC: usize>(&mut self, row: usize, jet: &Jet<K, 2, NC>) {
        let gradient = jet.gradient();
        let masked = (0..K)
            .map(|i| {
                if self.vars[i].is_live() {
                    gradient[i]
                } else {
                    0.0
                }
            })
            .collect();
        self.outputs.push((row, masked, jet.value()));
    }
}

/// The intermediates' rows of `W` from the terms that define them: every
/// output's local gradient through the rows of its (non-intermediate)
/// variables.
fn fill_intermediate_rows(w: &mut Matrix, locals: &[Local]) {
    let ndof = w.ncols();
    for local in locals {
        for (row, gradient, _) in &local.outputs {
            for (i, &g) in gradient.iter().enumerate() {
                if g == 0.0 {
                    continue;
                }
                for &(source, c) in local.vars[i].rows() {
                    let factor = g * c;
                    for a in 0..ndof {
                        let value = w[(source, a)];
                        w[(*row, a)] += factor * value;
                    }
                }
            }
        }
    }
}

/// `G` and the adjoints `β` over `V`.
struct Accumulator {
    g: Matrix,
    adjoint: Vec<f64>,
}

impl Accumulator {
    fn new(size: usize) -> Self {
        Self {
            g: Matrix::zeros(size, size),
            adjoint: vec![0.0; size],
        }
    }

    fn absorb(&mut self, local: &Local) {
        let k = local.vars.len();
        for i in 0..k {
            let gi = local.gradient[i];
            for &(row_i, ci) in local.vars[i].rows() {
                self.adjoint[row_i] += ci * gi;
                for j in 0..k {
                    let h = local.hessian[i * k + j];
                    if h == 0.0 {
                        continue;
                    }
                    for &(row_j, cj) in local.vars[j].rows() {
                        self.g[(row_i, row_j)] += ci * cj * h;
                    }
                }
            }
        }
    }

    fn absorb_all(&mut self, locals: Vec<Local>) {
        for local in &locals {
            self.absorb(local);
        }
    }
}

/// `Jet::variable(value, index)` when the local variable moves, the constant
/// otherwise (its Taylor coefficients then stay exactly zero).
fn leaf<const K: usize, const NC: usize>(
    value: f64,
    index: usize,
    var: &LocalVar,
) -> Jet<K, 2, NC> {
    if var.is_live() {
        Jet::<K, 2, NC>::variable(value, index)
    } else {
        Jet::<K, 2, NC>::constant(value)
    }
}

// ---------------------------------------------------------------------------
// The first-order rows of `W`: positions, slots and drivers
// ---------------------------------------------------------------------------

/// Base values and `W`.
struct Frame {
    space: Space,
    /// `W = dV/dc` over the frame's COLUMNS: the directions `c` along which
    /// the positions move (one Cartesian pattern per column) while the slots
    /// follow at `path.rates`.
    w: Matrix,
    /// Number of columns of `W` (`3N` unit coordinates for the path Hessian).
    ncols: usize,
    q_eeq: Vec<f64>,
    cn_basis: Vec<f64>,
    cn_h0: Vec<f64>,
    cn_d4: Vec<f64>,
    q_shell: Vec<f64>,
    q_atom: Vec<f64>,
    /// The base AES multipoles `(q, μ, θ)` per atom when the sector is on.
    multipoles: Option<Vec<[f64; MULTIPOLE_COMPONENTS]>>,
    /// The base H0-anisotropy fields per atom when the sector is on.
    fields: Option<Vec<[f64; 3]>>,
    positions: Vec<[f64; 3]>,
}

/// The H0-anisotropy atomic fields exactly as the frozen functional forms them.
fn field_values(context: &FrozenContext<'_>) -> Result<Option<Vec<[f64; 3]>>> {
    let Some(inputs) = context.aniso.as_ref() else {
        return Ok(None);
    };
    let dirs = JetDirections::new(vec![Direction::Cartesian(vec![[0.0; 3]; context.nat])], 1)?;
    let geometry = context.seed().seed_route_a::<1, 1, 2>(&dirs)?;
    let fields = super::aniso_fields_jet(inputs, &geometry)?;
    Ok(Some(
        fields
            .iter()
            .map(|f| [f[0].value(), f[1].value(), f[2].value()])
            .collect(),
    ))
}

/// The AES atomic multipoles exactly as the frozen functional forms them.
fn multipole_values(
    context: &FrozenContext<'_>,
    q_atom: &[f64],
) -> Result<Option<Vec<[f64; MULTIPOLE_COMPONENTS]>>> {
    type Value = Jet<1, 1, 2>;
    let Some(inputs) = context.aes.as_ref() else {
        return Ok(None);
    };
    let dirs = JetDirections::new(vec![Direction::Cartesian(vec![[0.0; 3]; context.nat])], 1)?;
    let geometry = context.seed().seed_route_a::<1, 1, 2>(&dirs)?;
    let density = super::jet_constant_matrix::<1, 1, 2>(context.density);
    let charges: Vec<Value> = q_atom.iter().map(|&q| Value::constant(q)).collect();
    let moments = super::aes_moments_jet(context.seed(), inputs, &geometry, &density, &charges, None)?;
    Ok(Some(
        (0..context.nat)
            .map(|atom| {
                let mut m = [0.0; MULTIPOLE_COMPONENTS];
                m[0] = moments.charges[atom].value();
                for axis in 0..3 {
                    m[1 + axis] = moments.dipoles[atom][axis].value();
                }
                for (k, &(r, c)) in crate::integrals::AES_QUAD_ROWCOL.iter().enumerate() {
                    m[4 + k] = moments.quadrupoles[atom][r][c].value();
                }
                m
            })
            .collect(),
    ))
}

/// The Mulliken shell charges exactly as the frozen functional forms them
/// (the Jet raw overlap plus the constant diagonal shift).
fn mulliken_shell_values(context: &FrozenContext<'_>) -> Result<Vec<f64>> {
    type Value = Jet<1, 1, 2>;
    let dirs = JetDirections::new(vec![Direction::Cartesian(vec![[0.0; 3]; context.nat])], 1)?;
    let geometry = context.seed().seed_route_a::<1, 1, 2>(&dirs)?;
    let mut overlap = super::jet_square_matrix(
        context.seed(),
        &geometry,
        MatrixKind::RawOverlap,
        context.nao,
    )?;
    if context.overlap_shift != 0.0 {
        let shift = Value::constant(context.overlap_shift);
        for (i, row) in overlap.iter_mut().enumerate() {
            row[i] += shift;
        }
    }
    let density = super::jet_constant_matrix::<1, 1, 2>(context.density);
    let charges = super::mulliken_shell_charges_jet(
        &overlap,
        &density,
        &context.potential.ao_shell,
        &context.potential.reference_shell_populations,
    );
    Ok(charges.iter().map(|q| q.value()).collect())
}

/// The Mulliken atom charges: the sums of [`mulliken_shell_values`].
pub(super) fn mulliken_atom_charges(context: &FrozenContext<'_>) -> Result<Vec<f64>> {
    let mut charges = vec![0.0; context.nat];
    for (value, &atom) in mulliken_shell_values(context)?
        .into_iter()
        .zip(&context.potential.shell_atoms)
    {
        charges[atom] += value;
    }
    Ok(charges)
}

type DriverColumn = (usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// The `3N` unit coordinate patterns: the columns of the path Hessian.
fn unit_columns(nat: usize) -> Vec<Vec<[f64; 3]>> {
    (0..3 * nat)
        .map(|c| {
            let mut pattern = vec![[0.0f64; 3]; nat];
            pattern[c / 3][c % 3] = 1.0;
            pattern
        })
        .collect()
}

fn build_frame(
    context: &FrozenContext<'_>,
    path: &ParameterPath,
    columns: &[Vec<[f64; 3]>],
) -> Result<Frame> {
    let seed = context.seed();
    let nat = context.nat;
    let ncols = columns.len();
    let basis_cn_is_h0 = seed.basis_cn_is_h0();
    let space = Space::new(nat, &context.potential.shell_atoms, path, basis_cn_is_h0);
    if path.rates.ncols() != ncols || columns.iter().any(|pattern| pattern.len() != nat) {
        return Err(GxtbError::DimensionMismatch {
            context: "path frame columns".to_string(),
            expected: format!("{ncols} columns of {nat} atoms"),
            actual: format!("{} slot-rate columns", path.rates.ncols()),
        });
    }
    let mut w = Matrix::zeros(space.size, ncols);
    for (c, pattern) in columns.iter().enumerate() {
        for (atom, row) in pattern.iter().enumerate() {
            for (axis, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    w[(space.position(atom, axis), c)] = value;
                }
            }
        }
    }
    for k in 0..path.parameters.len() {
        for c in 0..ncols {
            w[(space.param0 + k, c)] = path.rates[(k, c)];
        }
    }
    // The drivers' first derivatives along the columns: Route-A seeds of six
    // columns each, the slots riding on the same Jet variables.
    const P: usize = 6;
    type Dual = Jet<P, 1, 7>;
    let coordinates: Vec<usize> = (0..ncols).collect();
    let chunks: Vec<Vec<usize>> = coordinates.chunks(P).map(|chunk| chunk.to_vec()).collect();
    let d4_values = std::sync::Mutex::new(vec![0.0; nat]);
    let columns: Vec<Vec<DriverColumn>> = chunks
        .par_iter()
        .enumerate()
        .map(|(chunk_index, chunk)| -> Result<Vec<DriverColumn>> {
            let dirs: Vec<Direction> = (0..P)
                .map(|d| Direction::Cartesian(columns[chunk[d.min(chunk.len() - 1)]].clone()))
                .collect();
            let extra: Vec<(&'static str, usize, Dual)> = path
                .parameters
                .iter()
                .enumerate()
                .filter_map(|(k, p)| {
                    let mut delta = Dual::constant(0.0);
                    let mut any = false;
                    for d in 0..P {
                        let rate = path.rates[(k, chunk[d.min(chunk.len() - 1)])];
                        if rate != 0.0 {
                            delta += Dual::variable(0.0, d) * rate;
                            any = true;
                        }
                    }
                    any.then_some((p.class, p.slot, delta))
                })
                .collect();
            let geometry = seed
                .seed_route_a_with_parameters::<P, 1, 7>(&JetDirections::new(dirs, 1)?, &extra)?;
            let cn_d4 = match context.d4.as_ref() {
                Some(inputs) => super::d4_coordination_jet(inputs, &geometry)?,
                None => vec![Dual::constant(0.0); nat],
            };
            if chunk_index == 0 {
                let mut values = d4_values.lock().expect("the D4 CN value lock");
                for (slot, cn) in values.iter_mut().zip(&cn_d4) {
                    *slot = cn.value();
                }
            }
            Ok(chunk
                .iter()
                .enumerate()
                .map(|(d, &c)| {
                    let read = |values: &[Dual]| -> Vec<f64> {
                        values.iter().map(|v| v.gradient()[d]).collect()
                    };
                    (
                        c,
                        read(&geometry.q_eeq),
                        read(&geometry.cn_basis),
                        read(&geometry.cn_h0),
                        read(&cn_d4),
                    )
                })
                .collect())
        })
        .collect::<Result<_>>()?;
    for chunk in columns {
        for (c, q, cnb, cnh, cnd) in chunk {
            for atom in 0..nat {
                w[(space.q_eeq(atom), c)] = q[atom];
                w[(space.cn_h0(atom), c)] = cnh[atom];
                w[(space.cn_d4(atom), c)] = cnd[atom];
                if !basis_cn_is_h0 {
                    w[(space.cn_basis(atom), c)] = cnb[atom];
                }
            }
        }
    }
    let positions: Vec<[f64; 3]> = context
        .potential
        .molecule
        .atoms()
        .iter()
        .map(|atom| atom.position)
        .collect();
    let q_shell = mulliken_shell_values(context)?;
    let mut q_atom = vec![0.0; nat];
    for (shell, &atom) in context.potential.shell_atoms.iter().enumerate() {
        q_atom[atom] += q_shell[shell];
    }
    let multipoles = multipole_values(context, &q_atom)?;
    Ok(Frame {
        space,
        w,
        ncols,
        q_eeq: seed.base_q_eeq().to_vec(),
        cn_basis: seed.base_cn_basis().to_vec(),
        cn_h0: seed.base_cn_h0().to_vec(),
        cn_d4: d4_values.into_inner().expect("the D4 CN value lock"),
        q_shell,
        q_atom,
        multipoles,
        fields: field_values(context)?,
        positions,
    })
}

// ---------------------------------------------------------------------------
// Shell-pair integral blocks on a two-atom local seed
// ---------------------------------------------------------------------------

/// The per-shell slot lookups of the local seeds.
struct ShellSlots {
    /// `qvszp_exponent_scale` (multiplicative on the H0 exponents).
    exponent: Option<usize>,
    /// `h0_selfenergy` (additive on the level).
    level: Option<usize>,
    /// `h0_selfenergy_cn` (additive on the CN slope).
    level_cn: Option<usize>,
    /// `h0_kshell` (global, multiplicative on the shell's Wolfsberg entry).
    kshell: Option<usize>,
}

fn shell_slots(frame: &Frame, context: &FrozenContext<'_>, shell_index: usize) -> ShellSlots {
    use crate::jet::seed::{
        PARAM_H0_KSHELL, PARAM_H0_SELFENERGY, PARAM_H0_SELFENERGY_CN, PARAM_QVSZP_EXPONENT_SCALE,
    };
    let shell = &context.seed().shells()[shell_index];
    let index = shell.atom_index * crate::parameters::G_XTB_MAX_SHELLS + shell.shell0;
    let space = &frame.space;
    ShellSlots {
        exponent: space.param(PARAM_QVSZP_EXPONENT_SCALE, index),
        level: space.param(PARAM_H0_SELFENERGY, index),
        level_cn: space.param(PARAM_H0_SELFENERGY_CN, index),
        kshell: space.param(PARAM_H0_KSHELL, shell.shell0),
    }
}

/// A two-shell geometry for the element builder: the shells re-indexed onto
/// local atoms `0` (left) and `1` (right, absent for a same-atom pair).
fn local_shells(
    context: &FrozenContext<'_>,
    left: usize,
    right: usize,
) -> Vec<crate::integrals::ShellBasis> {
    let shells = context.seed().shells();
    let same_atom = shells[left].atom_index == shells[right].atom_index;
    let mut l = shells[left].clone();
    l.atom_index = 0;
    if left == right {
        return vec![l];
    }
    let mut r = shells[right].clone();
    r.atom_index = if same_atom { 0 } else { 1 };
    vec![l, r]
}

/// `Σ_ij w_ij block_ij` with the placement weights of a symmetric AO matrix
/// (`jet_square_matrix`): `M_μν + M_νμ` for two different shells.
fn contract_symmetric_block<const K: usize, const NC: usize>(
    context: &FrozenContext<'_>,
    left: usize,
    right: usize,
    weight: &Matrix,
    block: &[Vec<Jet<K, 2, NC>>],
) -> Jet<K, 2, NC> {
    let shells = context.seed().shells();
    let (row0, col0) = (shells[left].ao_offset, shells[right].ao_offset);
    let mut value = Jet::<K, 2, NC>::constant(0.0);
    for (i, row) in block.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            let mut w = weight[(row0 + i, col0 + j)];
            if left != right {
                w += weight[(col0 + j, row0 + i)];
            }
            if w != 0.0 {
                value += *entry * w;
            }
        }
    }
    value
}

/// Variables of an S / H0 block on shells `(left, right)`:
/// `0..3` the difference `R_right − R_left`, `3, 4` `(q, CN^basis)` of the
/// left atom, `5, 6` of the right atom, `7, 8` the two exponent scales,
/// `9, 10` the two `CN^H0`, `11..15` the two levels and CN slopes, `15, 16`
/// the two Wolfsberg entries.
const BLOCK_VARS: usize = 17;
type BlockJet = Jet<BLOCK_VARS, 2, 171>;

type LocalBlock = ([LocalVar; BLOCK_VARS], Vec<Vec<BlockJet>>);

/// One shell pair's block of an AO matrix kind on a two-atom local seed
/// whose variables are those of [`BLOCK_VARS`].
fn local_block(
    context: &FrozenContext<'_>,
    frame: &Frame,
    kind: MatrixKind,
    left: usize,
    right: usize,
) -> Result<LocalBlock> {
    let seed = context.seed();
    let shells = seed.shells();
    let space = &frame.space;
    let (a, b) = (shells[left].atom_index, shells[right].atom_index);
    let same_atom = a == b;
    let same_shell = left == right;
    let h0 = kind == MatrixKind::H0;
    let scaled = h0 || kind == MatrixKind::ScaledOverlap;
    let mut vars = [LocalVar::none(); BLOCK_VARS];
    if !same_atom {
        for axis in 0..3 {
            vars[axis] = LocalVar::difference(space.position(b, axis), space.position(a, axis));
        }
        vars[5] = LocalVar::one(space.q_eeq(b));
        vars[6] = LocalVar::one(space.cn_basis(b));
        if h0 {
            vars[10] = LocalVar::one(space.cn_h0(b));
        }
    }
    vars[3] = LocalVar::one(space.q_eeq(a));
    vars[4] = LocalVar::one(space.cn_basis(a));
    if h0 {
        vars[9] = LocalVar::one(space.cn_h0(a));
    }
    let slots_left = shell_slots(frame, context, left);
    let slots_right = shell_slots(frame, context, right);
    if scaled {
        vars[7] = LocalVar::maybe(slots_left.exponent);
        if !same_shell {
            vars[8] = LocalVar::maybe(slots_right.exponent);
        }
    }
    if h0 {
        vars[11] = LocalVar::maybe(slots_left.level);
        vars[13] = LocalVar::maybe(slots_left.level_cn);
        vars[15] = LocalVar::maybe(slots_left.kshell);
        if !same_shell {
            vars[12] = LocalVar::maybe(slots_right.level);
            vars[14] = LocalVar::maybe(slots_right.level_cn);
            vars[16] = LocalVar::maybe(slots_right.kshell);
        }
    }
    let x = |k: usize, value: f64| leaf::<BLOCK_VARS, 171>(value, k, &vars[k]);

    let view = seed.view();
    let q_left = x(3, frame.q_eeq[a]);
    let cn_left = x(4, frame.cn_basis[a]);
    let (q_right, cn_right) = if same_atom {
        (q_left, cn_left)
    } else {
        (x(5, frame.q_eeq[b]), x(6, frame.cn_basis[b]))
    };
    let scale_of = |k: usize| vars[k].is_live().then(|| x(k, 0.0) + 1.0);
    let scale_left = scale_of(7);
    let scale_right = if same_shell { scale_left } else { scale_of(8) };
    let coefficients_left: ShellCoefficients<BlockJet> =
        seed.shell_coefficients(&view, left, q_left, cn_left, scale_left)?;
    let mut coefficients = vec![coefficients_left];
    if !same_shell {
        coefficients.push(seed.shell_coefficients(&view, right, q_right, cn_right, scale_right)?);
    }
    let one = BlockJet::constant(1.0);
    let mut h0_scale = vec![scale_left.unwrap_or(one)];
    if !same_shell {
        h0_scale.push(scale_right.unwrap_or(one));
    }
    let r_left = frame.positions[a].map(BlockJet::constant);
    let mut positions = vec![r_left];
    let mut cn_h0 = vec![x(9, frame.cn_h0[a])];
    if !same_atom {
        let rb = frame.positions[b];
        positions.push([
            BlockJet::constant(rb[0]) + x(0, 0.0),
            BlockJet::constant(rb[1]) + x(1, 0.0),
            BlockJet::constant(rb[2]) + x(2, 0.0),
        ]);
        cn_h0.push(x(10, frame.cn_h0[b]));
    }
    let mut parameters = ParameterSeeds::<BlockJet>::default();
    if h0 {
        let pick = |kl: usize, kr: usize| -> Option<Vec<BlockJet>> {
            let live = vars[kl].is_live() || vars[kr].is_live();
            live.then(|| {
                let mut v = vec![x(kl, 0.0)];
                if !same_shell {
                    v.push(x(kr, 0.0));
                }
                v
            })
        };
        parameters.shell_level_shift = pick(11, 12);
        parameters.shell_level_cn_shift = pick(13, 14);
        parameters.shell_kshell_scale =
            pick(15, 16).map(|v| v.into_iter().map(|j| j + 1.0).collect());
    }
    let nlocal = positions.len();
    let geometry = SeededGeometry {
        positions,
        lattice: None,
        cell: None,
        images: vec![[0, 0, 0]],
        cn_basis: vec![BlockJet::constant(0.0); nlocal],
        cn_h0,
        q_eeq: vec![BlockJet::constant(0.0); nlocal],
        coefficients,
        h0_exponent_scale: h0_scale,
        acp_exponent_scale: Vec::new(),
        driver_order: 2,
        parameters,
        field: None,
    };
    let local = local_shells(context, left, right);
    let builder = JetElementBuilder::new(
        &local,
        &geometry,
        kind,
        seed.scales(),
        AcpProjectors::default(),
        None,
    )?;
    let block = builder.per_pair_block(0, if same_shell { 0 } else { 1 })?;
    Ok((vars, block))
}

fn shell_pairs(context: &FrozenContext<'_>) -> Vec<(usize, usize)> {
    let nshell = context.seed().shells().len();
    (0..nshell)
        .flat_map(|l| (l..nshell).map(move |r| (l, r)))
        .collect()
}

/// `Tr(P H0)` over the shell-pair blocks (`density` is `P`, or a density
/// response for the row's density leg).
fn h0_terms(context: &FrozenContext<'_>, frame: &Frame, density: &Matrix) -> Result<Vec<Local>> {
    shell_pairs(context)
        .par_iter()
        .map(|&(l, r)| {
            let (vars, block) = local_block(context, frame, MatrixKind::H0, l, r)?;
            let value = contract_symmetric_block(context, l, r, density, &block);
            Ok(Local::from_jet(&value, &vars, 1.0))
        })
        .collect()
}

/// The overlap blocks contracted with the total `S` adjoint (the Pulay `−W`
/// and the Mulliken `−β_q P`), each recording its share of the Mulliken
/// shell charges `q_sh = q_ref,sh − Σ_{μ∈sh} Σ_ν P_μν S_μν` for their rows
/// of `W`.
fn overlap_terms(
    context: &FrozenContext<'_>,
    frame: &Frame,
    adjoint: &Matrix,
    density: &Matrix,
    dense: bool,
) -> Result<(Vec<Local>, Option<Vec<Matrix>>)> {
    let shells = context.seed().shells();
    let space = &frame.space;
    let ndof = frame.ncols;
    let nao = context.nao;
    let built: Vec<(Local, Vec<FirstOrderEntry>)> = shell_pairs(context)
        .par_iter()
        .map(|&(l, r)| -> Result<(Local, Vec<FirstOrderEntry>)> {
            let (vars, block) = local_block(context, frame, MatrixKind::RawOverlap, l, r)?;
            let value = contract_symmetric_block(context, l, r, adjoint, &block);
            let mut local = Local::from_jet(&value, &vars, 1.0);
            let (row0, col0) = (shells[l].ao_offset, shells[r].ao_offset);
            let mut left = BlockJet::constant(0.0);
            let mut right = BlockJet::constant(0.0);
            for (i, row) in block.iter().enumerate() {
                for (j, entry) in row.iter().enumerate() {
                    left -= *entry * density[(row0 + i, col0 + j)];
                    if l != r {
                        right -= *entry * density[(col0 + j, row0 + i)];
                    }
                }
            }
            local.output(space.q_shell(l), &left);
            if l != r {
                local.output(space.q_shell(r), &right);
            }
            let mut entries = Vec::new();
            if dense {
                for (i, row) in block.iter().enumerate() {
                    for (j, entry) in row.iter().enumerate() {
                        let gradient = entry.gradient();
                        let mut column = vec![0.0; ndof];
                        for (k, var) in vars.iter().enumerate() {
                            if gradient[k] == 0.0 {
                                continue;
                            }
                            for &(source, c) in var.rows() {
                                for (a, slot) in column.iter_mut().enumerate() {
                                    *slot += gradient[k] * c * frame.w[(source, a)];
                                }
                            }
                        }
                        entries.push((row0 + i, col0 + j, column));
                    }
                }
            }
            Ok((local, entries))
        })
        .collect::<Result<_>>()?;
    let mut locals = Vec::with_capacity(built.len());
    let mut first = dense.then(|| vec![Matrix::zeros(nao, nao); ndof]);
    for (local, entries) in built {
        locals.push(local);
        if let Some(first) = first.as_mut() {
            for (mu, nu, column) in entries {
                for (a, value) in column.into_iter().enumerate() {
                    first[a][(mu, nu)] = value;
                    first[a][(nu, mu)] = value;
                }
            }
        }
    }
    Ok((locals, first))
}

// ---------------------------------------------------------------------------
// The drivers' own second derivatives
// ---------------------------------------------------------------------------

/// `Σ_i β_i ∂²CN_i` of the g-xTB erf `CN^H0` (with its covalent-radius
/// slots) and of the q-vSZP basis CN, as pair terms of `G`.
fn coordination_terms(
    context: &FrozenContext<'_>,
    frame: &Frame,
    adjoint: &[f64],
) -> Result<Vec<Local>> {
    use crate::jet::seed::PARAM_CN_COVALENT_RADIUS;
    type CnJet = Jet<5, 2, 21>;
    let seed = context.seed();
    let view = seed.view();
    let space = &frame.space;
    let nat = frame.space.nat;
    let atoms = context.potential.molecule.atoms();
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| ((i + 1)..nat).map(move |j| (i, j)))
        .collect();
    let rcov_h0: Vec<f64> = atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| view.cn_rcov_for_atom(atom.atomic_number, i))
        .collect::<Result<_>>()?;
    let rcov_basis: Vec<f64> = atoms
        .iter()
        .map(|atom| view.qvszp_cov_radius(atom.atomic_number))
        .collect::<Result<_>>()?;
    let basis_separate = !seed.basis_cn_is_h0();
    let d4 = context.d4.as_ref();
    let out: Vec<Vec<Local>> = pairs
        .par_iter()
        .map(|&(i, j)| -> Vec<Local> {
            let mut vars = [LocalVar::none(); 5];
            for axis in 0..3 {
                vars[axis] = LocalVar::difference(space.position(j, axis), space.position(i, axis));
            }
            let d: [CnJet; 3] = std::array::from_fn(|axis| {
                CnJet::constant(frame.positions[j][axis] - frame.positions[i][axis])
                    + CnJet::variable(0.0, axis)
            });
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let mut locals = Vec::new();
            let w_h0 = adjoint[space.cn_h0(i)] + adjoint[space.cn_h0(j)];
            if w_h0 != 0.0
                && r.value() > 1.0e-12
                && r.value() <= crate::coordination::GXTB_ERF_CN_CUTOFF
            {
                let mut v = vars;
                v[3] = LocalVar::maybe(space.param(PARAM_CN_COVALENT_RADIUS, i));
                v[4] = LocalVar::maybe(space.param(PARAM_CN_COVALENT_RADIUS, j));
                let rc_i = leaf::<5, 21>(0.0, 3, &v[3]) * rcov_h0[i] + rcov_h0[i];
                let rc_j = leaf::<5, 21>(0.0, 4, &v[4]) * rcov_h0[j] + rcov_h0[j];
                let count = crate::coordination::d4_erf_count_with_radius(
                    r,
                    rc_i + rc_j,
                    crate::coordination::GXTB_ERF_CN_KCN,
                    1.0,
                );
                locals.push(Local::from_jet(&count, &v, w_h0));
            }
            if basis_separate {
                let w_basis = adjoint[space.cn_basis(i)] + adjoint[space.cn_basis(j)];
                if w_basis != 0.0 && r.value() > 1.0e-12 {
                    let count = crate::coordination::d4_erf_count(
                        r,
                        rcov_basis[i] + rcov_basis[j],
                        crate::integrals::QVSZP_BASIS_CN_KCN,
                        crate::integrals::QVSZP_BASIS_CN_NORM_EXP,
                    );
                    locals.push(Local::from_jet(&count, &vars, w_basis));
                }
            }
            if let Some(inputs) = d4 {
                let w_d4 = adjoint[space.cn_d4(i)] + adjoint[space.cn_d4(j)];
                if w_d4 != 0.0 && r.value() > 1.0e-12 && r.value() <= inputs.cn_cutoff {
                    let count = crate::coordination::d4_erf_count(
                        r,
                        inputs.rcov[i] + inputs.rcov[j],
                        7.5,
                        inputs.denominator_exponent,
                    );
                    locals.push(Local::from_jet(&count, &vars, w_d4));
                }
            }
            locals
        })
        .collect();
    Ok(out.into_iter().flatten().collect())
}

/// `Σ_i β_i ∂²q_EEQ,i/∂c∂c` (module docs) and the χ adjoints `−Cλ`.
fn eeq_second_order(
    context: &FrozenContext<'_>,
    frame: &Frame,
    adjoint: &[f64],
    slot_adjoint: &mut [f64],
) -> Result<Matrix> {
    use crate::formula::eeqbc::{
        assemble_eeqbc_system, eeqbc_capacitance, eeqbc_cn_qloc, lu_factor, lu_solve,
    };
    use crate::jet::seed::PARAM_EEQBC_CHI;
    let seed = context.seed();
    let space = &frame.space;
    let nat = space.nat;
    let ndof = frame.ncols;
    let beta: Vec<f64> = (0..nat).map(|i| adjoint[space.q_eeq(i)]).collect();
    let mut out = Matrix::zeros(ndof, ndof);
    // The production R–R table, contracted with the columns' patterns
    // (`W`'s position rows; the unit coordinates for the path Hessian).
    let position_rows: Vec<Vec<(usize, f64)>> = (0..ndof)
        .map(|c| {
            (0..space.ndof)
                .filter_map(|a| {
                    let value = frame.w[(a, c)];
                    (value != 0.0).then_some((a, value))
                })
                .collect()
        })
        .collect();
    let second = seed.context().basis_charge_second_derivatives();
    for (atom, table) in second.iter().enumerate() {
        let b = beta[atom];
        if b == 0.0 {
            continue;
        }
        for (p, rows_p) in position_rows.iter().enumerate() {
            for (q, rows_q) in position_rows.iter().enumerate() {
                let mut sum = 0.0;
                for &(a, wa) in rows_p {
                    for &(c, wc) in rows_q {
                        sum += wa * table[a][c] * wc;
                    }
                }
                out[(p, q)] += b * sum;
            }
        }
    }
    // The χ channel.
    let chi_rows: Vec<Option<usize>> = (0..nat).map(|i| space.param(PARAM_EEQBC_CHI, i)).collect();
    if chi_rows.iter().all(Option::is_none) || beta.iter().all(|&b| b == 0.0) {
        return Ok(out);
    }
    let input = seed.eeq_input()?;
    let positions = &frame.positions;
    let (cn, qloc) = eeqbc_cn_qloc::<f64>(&input, positions);
    let (amat, _) = assemble_eeqbc_system::<f64>(&input, positions, &cn, &qloc);
    let cmat = eeqbc_capacitance::<f64>(&input, positions);
    let (lu, piv) = lu_factor(amat).ok_or_else(|| {
        GxtbError::InvalidInput("the EEQ-BC path channel: a singular KKT matrix".to_string())
    })?;
    let mut beta_ext = beta.clone();
    beta_ext.push(0.0);
    // A is symmetric, so Aᵀλ = β is the same solve.
    let lambda = lu_solve(&lu, &piv, &beta_ext);
    // J_χ padded with the total-charge row, and δx_b = −A⁻¹ C J_χ,b.
    let chi_rate = |j: usize, b: usize| -> f64 { chi_rows[j].map_or(0.0, |row| frame.w[(row, b)]) };
    let delta: Vec<Vec<f64>> = (0..ndof)
        .map(|b| {
            let rhs: Vec<f64> = (0..=nat)
                .map(|i| {
                    let mut s = 0.0;
                    for j in 0..nat {
                        s -= cmat[i][j] * chi_rate(j, b);
                    }
                    s
                })
                .collect();
            lu_solve(&lu, &piv, &rhs)
        })
        .collect();
    // λᵀ∂_aA and λᵀ∂_aC from first-order coordinate Jets of the assembly.
    const P: usize = 6;
    type Dual = Jet<P, 1, 7>;
    let coordinates: Vec<usize> = (0..ndof).collect();
    let rows: Vec<Vec<(usize, Vec<f64>, Vec<f64>)>> = coordinates
        .chunks(P)
        .map(|c| c.to_vec())
        .collect::<Vec<_>>()
        .par_iter()
        .map(|chunk| {
            let jet_positions: Vec<[Dual; 3]> = positions
                .iter()
                .enumerate()
                .map(|(atom, r)| {
                    std::array::from_fn(|axis| {
                        let mut value = Dual::constant(r[axis]);
                        for (d, &c) in chunk.iter().enumerate() {
                            let rate = frame.w[(space.position(atom, axis), c)];
                            if rate == 1.0 {
                                value += Dual::variable(0.0, d);
                            } else if rate != 0.0 {
                                value += Dual::variable(0.0, d) * rate;
                            }
                        }
                        value
                    })
                })
                .collect();
            let (cn, qloc) = eeqbc_cn_qloc::<Dual>(&input, &jet_positions);
            let (amat, _) = assemble_eeqbc_system::<Dual>(&input, &jet_positions, &cn, &qloc);
            let cmat = eeqbc_capacitance::<Dual>(&input, &jet_positions);
            chunk
                .iter()
                .enumerate()
                .map(|(d, &c)| {
                    let project = |m: &[Vec<Dual>]| -> Vec<f64> {
                        (0..=nat)
                            .map(|j| (0..=nat).map(|i| lambda[i] * m[i][j].gradient()[d]).sum())
                            .collect()
                    };
                    (c, project(&amat), project(&cmat))
                })
                .collect()
        })
        .collect();
    let mut lambda_a = vec![vec![0.0; nat + 1]; ndof];
    let mut lambda_c = vec![vec![0.0; nat + 1]; ndof];
    for chunk in rows {
        for (c, la, lc) in chunk {
            lambda_a[c] = la;
            lambda_c[c] = lc;
        }
    }
    for a in 0..ndof {
        for b in 0..ndof {
            let mut t = 0.0;
            for j in 0..=nat {
                t -= lambda_a[a][j] * delta[b][j];
            }
            for j in 0..nat {
                t -= lambda_c[a][j] * chi_rate(j, b);
            }
            out[(a, b)] += t;
            out[(b, a)] += t;
        }
    }
    // The χ adjoint −(Cλ)_k joins the slot-curvature term.
    for (k, row) in chi_rows.iter().enumerate() {
        if let Some(row) = row {
            let mut s = 0.0;
            for i in 0..=nat {
                s += cmat[k][i] * lambda[i];
            }
            slot_adjoint[row - space.param0] -= s;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The charge family, repulsion and D4 as local terms in the Mulliken charges
// ---------------------------------------------------------------------------

/// Variables of a charge-family term on shells `(i, j)` (a per-shell term
/// uses the `i` side and slot `1` for its atom charge): `0, 1` the two shell
/// charges, `2..5` the difference `R_B − R_A`, `5, 6` the two `CN^H0`, `7, 8`
/// the two `shell_hubbard` scales, `9, 10` the two `hubbard` scales, `11, 12`
/// the two `hubbard_derivs` increments, `13, 14` the two `tb3_kshell` slots.
const CHARGE_VARS: usize = 15;
type ChargeJet = Jet<CHARGE_VARS, 2, 136>;

/// The charge-family sectors as per-shell and per-shell-pair terms
/// (`charge_family_jet`, term for term).
fn charge_terms(
    context: &FrozenContext<'_>,
    frame: &Frame,
    want: &dyn Fn(&str) -> bool,
) -> Result<Vec<Local>> {
    use crate::jet::seed::{PARAM_HUBBARD, PARAM_SHELL_HUBBARD, PARAM_TB3_KSHELL};
    let Some(inputs) = context.charge.as_ref() else {
        return Ok(Vec::new());
    };
    let seed = context.seed();
    let shells = seed.shells();
    let view = seed.view();
    let space = &frame.space;
    let nshell = shells.len();
    let first_onsite = inputs.ipea.is_some() && want("charge.first_onsite");
    let second = inputs.include_second && want("charge.second");
    let reference = second && inputs.include_reference;
    let first_offsite = inputs.include_first_offsite && want("charge.first_offsite");
    let third_onsite = inputs.third_onsite && want("charge.third_onsite");
    let twobody = inputs.include_third_twobody && want("charge.third_twobody");
    let fourth = inputs.gamma4.is_some() && want("charge.fourth");
    if !(first_onsite || second || first_offsite || third_onsite || twobody || fourth) {
        return Ok(Vec::new());
    }
    let gamma3_factors: Vec<(f64, f64)> = shells
        .iter()
        .map(|shell| {
            Ok((
                view.hubbard_derivs_atom(shell.atomic_number, shell.atom_index)?,
                view.tb3_kshell(shell.shell0)?,
            ))
        })
        .collect::<Result<_>>()?;
    let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
    let hardness_slot = |s: usize| {
        space.param(
            PARAM_SHELL_HUBBARD,
            shells[s].atom_index * per_atom + shells[s].shell0,
        )
    };
    let hubbard_slot = |atom: usize| space.param(PARAM_HUBBARD, atom);
    let gamma3_slot = |atom: usize| space.param("hubbard_derivs", atom);
    let kshell3_slot = |s: usize| space.param(PARAM_TB3_KSHELL, shells[s].shell0);
    let third = third_onsite || twobody;
    // η_s(CN, scales) and γ3_s(increments), the seed's placements.
    let eta = |s: usize, cn: ChargeJet, hardness: Option<ChargeJet>, hubbard: Option<ChargeJet>| {
        if !inputs.active[s] {
            return ChargeJet::constant(0.0);
        }
        let mut value = crate::formula::gxtb_effective_coulomb_eta(
            inputs.hardness_base[s],
            inputs.hubbard_cn_scale[s],
            cn,
        );
        if let Some(scale) = hardness {
            value *= scale;
        }
        if let Some(scale) = hubbard {
            value *= scale;
        }
        value
    };
    let gamma3 = |s: usize, gamma_delta: Option<ChargeJet>, kshell_delta: Option<ChargeJet>| {
        let base = ChargeJet::constant(inputs.gamma3[s]);
        if gamma_delta.is_none() && kshell_delta.is_none() {
            return base;
        }
        let zero = ChargeJet::constant(0.0);
        let (gamma, kshell) = gamma3_factors[s];
        let d_gamma = gamma_delta.unwrap_or(zero);
        let d_kshell = kshell_delta.unwrap_or(zero);
        base + (d_gamma * kshell * (d_kshell + 1.0) + d_kshell * (gamma * kshell))
    };
    let tau =
        |same_atom: bool, r: ChargeJet, eta_i: ChargeJet, eta_j: ChargeJet| -> Option<ChargeJet> {
            let sum = eta_i + eta_j;
            if sum.value() <= 1.0e-12 {
                return None;
            }
            let h = 2.0 * eta_i * eta_j / sum;
            if same_atom {
                return Some(-super::TAU3_ONSITE_COEFF * h * h);
            }
            if !(1.0e-12..=inputs.sr_cutoff).contains(&r.value()) {
                return Some(ChargeJet::constant(0.0));
            }
            let u = r / h;
            let x = super::TAU3_OFFSITE_DECAY * u;
            Some(super::TAU3_OFFSITE_PREF * u * (-x).exp() * (1.0 - 0.5 * x))
        };

    // Per shell: the onsite pieces and the diagonal of the pair sums.
    let shell_term = |s: usize| -> Local {
        let atom = shells[s].atom_index;
        let mut vars = [LocalVar::none(); CHARGE_VARS];
        vars[0] = LocalVar::one(space.q_shell(s));
        if first_onsite {
            vars[1] = space.q_atom(atom);
        }
        vars[5] = LocalVar::one(space.cn_h0(atom));
        vars[7] = LocalVar::maybe(hardness_slot(s));
        vars[9] = LocalVar::maybe(hubbard_slot(atom));
        if third {
            vars[11] = LocalVar::maybe(gamma3_slot(atom));
            vars[13] = LocalVar::maybe(kshell3_slot(s));
        }
        let x = |k: usize, value: f64| leaf::<CHARGE_VARS, 136>(value, k, &vars[k]);
        let scale = |k: usize| vars[k].is_live().then(|| x(k, 0.0) + 1.0);
        let increment = |k: usize| vars[k].is_live().then(|| x(k, 0.0));
        let q = x(0, frame.q_shell[s]);
        let cn = x(5, frame.cn_h0[atom]);
        let mut energy = ChargeJet::constant(0.0);
        if first_onsite && let Some(ipea) = inputs.ipea.as_ref() {
            let (kdis, kx, ks) = inputs.switch;
            let mu = super::shell_ipea_jet(ipea[s].0, ipea[s].1, cn, inputs.ipea_legacy);
            let switch = crate::formula::first_order_switch(x(1, frame.q_atom[atom]), kdis, kx, ks);
            energy += mu * switch * q;
        }
        let eta_s = eta(s, cn, scale(7), scale(9));
        if second && inputs.active[s] {
            let gamma = crate::formula::gxtb_effective_coulomb_gamma(
                ChargeJet::constant(0.0),
                eta_s,
                eta_s,
                inputs.gexp,
            );
            energy += gamma * q * q * 0.5;
        }
        if third {
            let g3 = gamma3(s, increment(11), increment(13));
            if third_onsite {
                energy += q * q * q * (g3 / 3.0);
            }
            if twobody
                && inputs.active[s]
                && let Some(t) = tau(true, ChargeJet::constant(0.0), eta_s, eta_s)
            {
                energy += q * q * t * q * (g3 / 3.0);
            }
        }
        if fourth && let Some(gamma4) = inputs.gamma4.as_ref() {
            energy += crate::formula::e_fourth(q, gamma4[s]);
        }
        Local::from_jet(&energy, &vars, 1.0)
    };

    // Per shell pair i < j.
    let pair_term = |i: usize, j: usize| -> Option<Local> {
        if !(inputs.active[i] && inputs.active[j]) || !(second || first_offsite || twobody) {
            return None;
        }
        let (a, b) = (shells[i].atom_index, shells[j].atom_index);
        let same_atom = a == b;
        let mut vars = [LocalVar::none(); CHARGE_VARS];
        vars[0] = LocalVar::one(space.q_shell(i));
        vars[1] = LocalVar::one(space.q_shell(j));
        vars[5] = LocalVar::one(space.cn_h0(a));
        vars[7] = LocalVar::maybe(hardness_slot(i));
        vars[8] = LocalVar::maybe(hardness_slot(j));
        vars[9] = LocalVar::maybe(hubbard_slot(a));
        if twobody {
            vars[11] = LocalVar::maybe(gamma3_slot(a));
            vars[13] = LocalVar::maybe(kshell3_slot(i));
            vars[14] = LocalVar::maybe(kshell3_slot(j));
        }
        if !same_atom {
            for axis in 0..3 {
                vars[2 + axis] =
                    LocalVar::difference(space.position(b, axis), space.position(a, axis));
            }
            vars[6] = LocalVar::one(space.cn_h0(b));
            vars[10] = LocalVar::maybe(hubbard_slot(b));
            if twobody {
                vars[12] = LocalVar::maybe(gamma3_slot(b));
            }
        }
        let x = |k: usize, value: f64| leaf::<CHARGE_VARS, 136>(value, k, &vars[k]);
        let scale = |k: usize| vars[k].is_live().then(|| x(k, 0.0) + 1.0);
        let increment = |k: usize| vars[k].is_live().then(|| x(k, 0.0));
        let q_i = x(0, frame.q_shell[i]);
        let q_j = x(1, frame.q_shell[j]);
        let cn_a = x(5, frame.cn_h0[a]);
        let (cn_b, hub_b) = if same_atom {
            (cn_a, scale(9))
        } else {
            (x(6, frame.cn_h0[b]), scale(10))
        };
        let eta_i = eta(i, cn_a, scale(7), scale(9));
        let eta_j = eta(j, cn_b, scale(8), hub_b);
        let r = if same_atom {
            ChargeJet::constant(0.0)
        } else {
            let d: [ChargeJet; 3] = std::array::from_fn(|axis| {
                x(
                    2 + axis,
                    frame.positions[b][axis] - frame.positions[a][axis],
                )
            });
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        };
        let mut energy = ChargeJet::constant(0.0);
        if second || first_offsite {
            let gamma = crate::formula::gxtb_effective_coulomb_gamma(r, eta_i, eta_j, inputs.gexp);
            if second {
                energy += q_i * gamma * q_j;
            }
            if !same_atom {
                let coupled =
                    (q_i * inputs.delta_reference[j] + q_j * inputs.delta_reference[i]) * gamma;
                if reference {
                    energy += coupled;
                }
                if first_offsite {
                    energy -= coupled;
                }
            }
        }
        if twobody && let Some(t) = tau(same_atom, r, eta_i, eta_j) {
            let g3_i = gamma3(i, increment(11), increment(13));
            let g3_j = gamma3(
                j,
                if same_atom {
                    increment(11)
                } else {
                    increment(12)
                },
                increment(14),
            );
            energy += q_i * q_i * t * q_j * (g3_i / 3.0) + q_j * q_j * t * q_i * (g3_j / 3.0);
        }
        Some(Local::from_jet(&energy, &vars, 1.0))
    };

    let mut locals: Vec<Local> = (0..nshell).into_par_iter().map(shell_term).collect();
    let pairs: Vec<(usize, usize)> = (0..nshell)
        .flat_map(|i| ((i + 1)..nshell).map(move |j| (i, j)))
        .collect();
    locals.extend(
        pairs
            .par_iter()
            .filter_map(|&(i, j)| pair_term(i, j))
            .collect::<Vec<_>>(),
    );
    Ok(locals)
}

/// `½ z(Q)ᵀ M z(Q)` as atom-pair terms (`repulsion_energy_jet`): `0, 1` the
/// two Mulliken atom charges, `2..5` the difference, `5, 6` the two `CN^H0`,
/// `7, 8` the two `repulsion_alpha` scales, `9, 10` the two `repulsion_zeff`.
fn repulsion_terms(context: &FrozenContext<'_>, frame: &Frame) -> Result<Vec<Local>> {
    use crate::jet::seed::{PARAM_REPULSION_ALPHA, PARAM_REPULSION_ZEFF};
    type RepJet = Jet<11, 2, 78>;
    let Some(inputs) = context.repulsion.as_ref() else {
        return Ok(Vec::new());
    };
    let space = &frame.space;
    let nat = space.nat;
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| ((i + 1)..nat).map(move |j| (i, j)))
        .collect();
    Ok(pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let distance: f64 = (0..3)
                .map(|axis| (frame.positions[j][axis] - frame.positions[i][axis]).powi(2))
                .sum::<f64>()
                .sqrt();
            if distance <= 1.0e-14 || distance > inputs.cutoff {
                return None;
            }
            let mut vars = [LocalVar::none(); 11];
            vars[0] = space.q_atom(i);
            vars[1] = space.q_atom(j);
            for axis in 0..3 {
                vars[2 + axis] =
                    LocalVar::difference(space.position(j, axis), space.position(i, axis));
            }
            vars[5] = LocalVar::one(space.cn_h0(i));
            vars[6] = LocalVar::one(space.cn_h0(j));
            vars[7] = LocalVar::maybe(space.param(PARAM_REPULSION_ALPHA, i));
            vars[8] = LocalVar::maybe(space.param(PARAM_REPULSION_ALPHA, j));
            vars[9] = LocalVar::maybe(space.param(PARAM_REPULSION_ZEFF, i));
            vars[10] = LocalVar::maybe(space.param(PARAM_REPULSION_ZEFF, j));
            let x = |k: usize, value: f64| leaf::<11, 78>(value, k, &vars[k]);
            let scaled = |value: RepJet, k: usize| {
                if vars[k].is_live() {
                    value * (x(k, 0.0) + 1.0)
                } else {
                    value
                }
            };
            let alpha = |atom: usize, cn: RepJet, k: usize| {
                scaled(
                    crate::formula::repulsion_scaled_alpha(inputs.elements[atom], cn).alpha,
                    k,
                )
            };
            let zeff = |atom: usize, q: RepJet, k: usize| {
                scaled(
                    crate::formula::repulsion_scaled_zeff(inputs.elements[atom], q).zeff,
                    k,
                )
            };
            let alpha_i = alpha(i, x(5, frame.cn_h0[i]), 7);
            let alpha_j = alpha(j, x(6, frame.cn_h0[j]), 8);
            let z_i = zeff(i, x(0, frame.q_atom[i]), 9);
            let z_j = zeff(j, x(1, frame.q_atom[j]), 10);
            let d: [RepJet; 3] = std::array::from_fn(|axis| {
                x(
                    2 + axis,
                    frame.positions[j][axis] - frame.positions[i][axis],
                )
            });
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let kernel = crate::formula::repulsion::pair_kernel_value(
                r,
                crate::formula::repulsion::alpha_pair(alpha_i, alpha_j),
                inputs.elements[i],
                inputs.elements[j],
                &inputs.pair,
            );
            Some(Local::from_jet(&(z_i * kernel * z_j), &vars, 1.0))
        })
        .collect())
}

/// The D4 SCF pairwise piece as atom-pair terms (`0..3` the difference,
/// `3, 4` the two D4 CNs, `5, 6` the two Mulliken atom charges) and the ATM
/// triple sum as atom-triple terms (`0..3`, `3..6` the differences `R_j − R_i`
/// and `R_k − R_i`, `6..9` the three D4 CNs) — `d4_energy_jet`, term for term.
fn d4_terms(
    context: &FrozenContext<'_>,
    frame: &Frame,
    want: &dyn Fn(&str) -> bool,
) -> Result<Vec<Local>> {
    use crate::formula::d4srev::{
        d4_screened_inverse_radius, d4srev_pairwise_reference_weight_values,
        xtb_screened_atm_energy_value,
    };
    const GWCUT: f64 = 1.0e-7;
    type PairJet = Jet<7, 2, 36>;
    type TripleJet = Jet<9, 2, 55>;
    let Some(inputs) = context.d4.as_ref() else {
        return Ok(Vec::new());
    };
    let space = &frame.space;
    let nat = space.nat;
    let params = inputs.params;
    let mut locals = Vec::new();
    let distance = |i: usize, j: usize| -> f64 {
        (0..3)
            .map(|axis| (frame.positions[j][axis] - frame.positions[i][axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    if want("charge.d4") {
        let pairs: Vec<(usize, usize)> = (0..nat)
            .flat_map(|i| ((i + 1)..nat).map(move |j| (i, j)))
            .collect();
        locals.extend(
            pairs
                .par_iter()
                .filter_map(|&(i, j)| {
                    let rij = distance(i, j);
                    if rij <= 1.0e-14 || rij > inputs.scf_cutoff {
                        return None;
                    }
                    let mut vars = [LocalVar::none(); 7];
                    for axis in 0..3 {
                        vars[axis] =
                            LocalVar::difference(space.position(j, axis), space.position(i, axis));
                    }
                    vars[3] = LocalVar::one(space.cn_d4(i));
                    vars[4] = LocalVar::one(space.cn_d4(j));
                    vars[5] = space.q_atom(i);
                    vars[6] = space.q_atom(j);
                    let x = |k: usize, value: f64| leaf::<7, 36>(value, k, &vars[k]);
                    let cn = [x(3, frame.cn_d4[i]), x(4, frame.cn_d4[j])];
                    let q = [x(5, frame.q_atom[i]), x(6, frame.q_atom[j])];
                    let atoms = [i, j];
                    let r4r2 = |atom: usize| {
                        inputs.scf_tables[atom]
                            .states
                            .first()
                            .map(|s| s.r4r2)
                            .unwrap_or(0.0)
                    };
                    let rdamp = (3.0 * r4r2(i) * r4r2(j)).sqrt();
                    let d: [PairJet; 3] = std::array::from_fn(|axis| {
                        x(axis, frame.positions[j][axis] - frame.positions[i][axis])
                    });
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    let inv = d4_screened_inverse_radius(r, rdamp, params);
                    let dispersion = -(params.base.s6 * inv.powi(6) + params.base.s8 * inv.powi(8));
                    let mut energy = PairJet::constant(0.0);
                    // Both orders of the functional's (iat, jat) loop.
                    for (first, second) in [(0usize, 1usize), (1, 0)] {
                        let (iat, jat) = (atoms[first], atoms[second]);
                        let weights_i = d4srev_pairwise_reference_weight_values(
                            cn[first],
                            q[first],
                            &inputs.scf_tables[iat],
                            inputs.atomic_numbers[jat],
                            true,
                        );
                        let weights_j = d4srev_pairwise_reference_weight_values(
                            cn[second],
                            q[second],
                            &inputs.scf_tables[jat],
                            inputs.atomic_numbers[iat],
                            true,
                        );
                        let mut c6 = PairJet::constant(0.0);
                        let mut any = false;
                        for (iref, wi) in weights_i.iter().enumerate() {
                            for (jref, wj) in weights_j.iter().enumerate() {
                                if wi.value().abs() * wj.value().abs() < GWCUT {
                                    continue;
                                }
                                any = true;
                                c6 += *wi * *wj * inputs.scf_ref_c6[iat][jat][iref][jref];
                            }
                        }
                        if any {
                            energy += dispersion * c6 * 0.5;
                        }
                    }
                    Some(Local::from_jet(&energy, &vars, 1.0))
                })
                .collect::<Vec<_>>(),
        );
    }
    if want("dispersion.atm") {
        let cutoff2 = inputs.atm_cutoff * inputs.atm_cutoff;
        let triples: Vec<(usize, usize, usize)> = (0..nat)
            .flat_map(|i| ((i + 1)..nat).flat_map(move |j| ((j + 1)..nat).map(move |k| (i, j, k))))
            .collect();
        let zero = TripleJet::constant(0.0);
        locals.extend(
            triples
                .par_iter()
                .filter_map(|&(i, j, k)| {
                    let mut vars = [LocalVar::none(); 9];
                    for axis in 0..3 {
                        vars[axis] =
                            LocalVar::difference(space.position(j, axis), space.position(i, axis));
                        vars[3 + axis] =
                            LocalVar::difference(space.position(k, axis), space.position(i, axis));
                    }
                    vars[6] = LocalVar::one(space.cn_d4(i));
                    vars[7] = LocalVar::one(space.cn_d4(j));
                    vars[8] = LocalVar::one(space.cn_d4(k));
                    let x = |kk: usize, value: f64| leaf::<9, 55>(value, kk, &vars[kk]);
                    let atoms = [i, j, k];
                    let cn = [
                        x(6, frame.cn_d4[i]),
                        x(7, frame.cn_d4[j]),
                        x(8, frame.cn_d4[k]),
                    ];
                    let position = |slot: usize| -> [TripleJet; 3] {
                        let atom = atoms[slot];
                        std::array::from_fn(|axis| match slot {
                            0 => TripleJet::constant(frame.positions[atom][axis]),
                            1 => TripleJet::constant(frame.positions[atom][axis]) + x(axis, 0.0),
                            _ => {
                                TripleJet::constant(frame.positions[atom][axis]) + x(3 + axis, 0.0)
                            }
                        })
                    };
                    let jet_positions = [position(0), position(1), position(2)];
                    // `c6` of the functional's `i ≤ j` table (charge-neutral
                    // weights), read symmetrically.
                    let c6 = |s: usize, t: usize| -> TripleJet {
                        let (s, t) = if atoms[s] <= atoms[t] { (s, t) } else { (t, s) };
                        let (a, b) = (atoms[s], atoms[t]);
                        let weights_a = d4srev_pairwise_reference_weight_values(
                            cn[s],
                            zero,
                            &inputs.atm_tables[a],
                            inputs.atomic_numbers[b],
                            true,
                        );
                        let weights_b = d4srev_pairwise_reference_weight_values(
                            cn[t],
                            zero,
                            &inputs.atm_tables[b],
                            inputs.atomic_numbers[a],
                            true,
                        );
                        let mut value = TripleJet::constant(0.0);
                        for (iref, wa) in weights_a.iter().enumerate() {
                            for (jref, wb) in weights_b.iter().enumerate() {
                                value += *wa * *wb * inputs.atm_ref_c6[a][b][iref][jref];
                            }
                        }
                        value
                    };
                    let within = |s: usize, t: usize| -> bool {
                        let r2 = distance(atoms[s], atoms[t]).powi(2);
                        r2 > 1.0e-28 && r2 <= cutoff2
                    };
                    let mut energy = TripleJet::constant(0.0);
                    let mut any = false;
                    for (p, q, r) in [
                        (0, 1, 2),
                        (0, 2, 1),
                        (1, 0, 2),
                        (1, 2, 0),
                        (2, 0, 1),
                        (2, 1, 0),
                    ] {
                        if !(within(p, q) && within(p, r) && within(q, r)) {
                            continue;
                        }
                        let (c6_pq, c6_pr, c6_qr) = (c6(p, q), c6(p, r), c6(q, r));
                        if c6_pq.value() == 0.0 || c6_pr.value() == 0.0 || c6_qr.value() == 0.0 {
                            continue;
                        }
                        let c9 = -((c6_pq * c6_pr * c6_qr).abs().sqrt());
                        let (ap, aq, ar) = (atoms[p], atoms[q], atoms[r]);
                        let c_pq = (3.0 * inputs.r4r2[ap] * inputs.r4r2[aq]).sqrt();
                        let c_qr = (3.0 * inputs.r4r2[aq] * inputs.r4r2[ar]).sqrt();
                        let c_pr = (3.0 * inputs.r4r2[ap] * inputs.r4r2[ar]).sqrt();
                        let unit = xtb_screened_atm_energy_value(
                            jet_positions[p],
                            jet_positions[q],
                            jet_positions[r],
                            1.0,
                            c_pq,
                            c_qr,
                            c_pr,
                            params,
                        );
                        energy += c9 * unit * (1.0 / 6.0);
                        any = true;
                    }
                    any.then(|| Local::from_jet(&energy, &vars, 1.0))
                })
                .collect::<Vec<_>>(),
        );
    }
    Ok(locals)
}

// ---------------------------------------------------------------------------
// ACP: bilinear in the projector overlap
// ---------------------------------------------------------------------------

/// One projector–shell block `B` on a local seed: `0..3` the difference
/// `R_shell − R_projector`, `3, 4` `(q, CN^basis)` of the shell's atom, `5`
/// the projector atom's exponent scale, and `6` the H0 shell exponent scale
/// when the ACP uses that basis.
const ACP_VARS: usize = 7;
const ACP_COEFFICIENTS: usize = 36;
type AcpJet = Jet<ACP_VARS, 2, ACP_COEFFICIENTS>;

/// A dense first-order table entry: `(row, column, ∂/∂c_a for every a)`.
type FirstOrderEntry = (usize, usize, Vec<f64>);

type AcpPass = (Vec<Local>, Matrix, Vec<Matrix>, Vec<Vec<f64>>);

/// `E = Σ_r w_r b_rᵀ P b_r` (`acp_energy_jet`): the projector–shell blocks
/// as local terms weighted by the adjoint `2 w_r P b_r` (or
/// `adjoint_override`: the row's bilinear and leg parts), the outer part
/// `Σ_r 2 w_r (∂b_r)ᵀ P (∂b_r)` over the columns, the first orders `∂b_r`
/// (`nao × ncols` per projector row) and the base rows `b_r`.
fn acp_terms(
    context: &FrozenContext<'_>,
    frame: &Frame,
    adjoint_override: Option<&Matrix>,
) -> Result<AcpPass> {
    use crate::jet::seed::PARAM_ACP_PROJECTOR_EXPONENT;
    let space = &frame.space;
    let ndof = frame.ncols;
    let Some(acp) = context.acp.as_ref() else {
        return Ok((
            Vec::new(),
            Matrix::zeros(ndof, ndof),
            Vec::new(),
            Vec::new(),
        ));
    };
    let seed = context.seed();
    let shells = seed.shells();
    let view = seed.view();
    let projectors = seed.projectors();
    let nrows = projectors.rows();
    let nao = context.nao;
    let density = context.density;
    let h0_basis = crate::diagnostics::env_flag("ACP_H0BASIS");
    // The base projector overlap, exactly as the functional builds it.
    let b0 = {
        let dirs = JetDirections::new(vec![Direction::Cartesian(vec![[0.0; 3]; context.nat])], 1)?;
        let geometry = seed.seed_route_a::<1, 1, 2>(&dirs)?;
        super::jet_projector_matrix(seed, &geometry, nao)?
    };
    let weight = |row: usize| acp.weights.as_ref().map_or(1.0, |w| w[row]);
    // adjoint[r][μ] = 2 w_r Σ_ν P_μν B_rν.
    let adjoint = match adjoint_override {
        Some(adjoint) => adjoint.clone(),
        None => {
            let mut adjoint = Matrix::zeros(nrows, nao);
            for r in 0..nrows {
                let w = 2.0 * weight(r);
                for mu in 0..nao {
                    let mut s = 0.0;
                    for nu in 0..nao {
                        s += density[(mu, nu)] * b0[r][nu].value();
                    }
                    adjoint[(r, mu)] = w * s;
                }
            }
            adjoint
        }
    };
    let pairs: Vec<(usize, usize)> = (0..projectors.specs.len())
        .flat_map(|p| (0..shells.len()).map(move |s| (p, s)))
        .collect();
    let built: Vec<(Local, Vec<FirstOrderEntry>)> = pairs
        .par_iter()
        .map(|&(p, s)| -> Result<(Local, Vec<FirstOrderEntry>)> {
            let projector = &projectors.specs[p];
            let shell = &shells[s];
            let (c, a) = (projector.atom_index, shell.atom_index);
            let mut vars = [LocalVar::none(); ACP_VARS];
            if a != c {
                for axis in 0..3 {
                    vars[axis] =
                        LocalVar::difference(space.position(a, axis), space.position(c, axis));
                }
            }
            vars[3] = LocalVar::one(space.q_eeq(a));
            vars[4] = LocalVar::one(space.cn_basis(a));
            vars[5] = LocalVar::maybe(space.param(PARAM_ACP_PROJECTOR_EXPONENT, c));
            if h0_basis {
                vars[6] = LocalVar::maybe(shell_slots(frame, context, s).exponent);
            }
            let x = |k: usize, value: f64| leaf::<ACP_VARS, ACP_COEFFICIENTS>(value, k, &vars[k]);
            let center_projector = frame.positions[c].map(AcpJet::constant);
            let center_shell: [AcpJet; 3] = if a == c {
                center_projector
            } else {
                std::array::from_fn(|axis| x(axis, frame.positions[a][axis]))
            };
            let h0_scale = vars[6].is_live().then(|| x(6, 1.0));
            let coefficients: ShellCoefficients<AcpJet> = seed.shell_coefficients(
                &view,
                s,
                x(3, frame.q_eeq[a]),
                x(4, frame.cn_basis[a]),
                h0_scale,
            )?;
            let (exponents, coefficients) = if h0_basis {
                let scale = h0_scale.unwrap_or_else(|| AcpJet::constant(1.0));
                let exponents = shell
                    .h0_exponents
                    .iter()
                    .map(|&exponent| scale * exponent)
                    .collect::<Vec<_>>();
                (exponents, coefficients.h0)
            } else {
                (
                    crate::jet::builder::constant_exponents(&shell.exponents),
                    coefficients.raw,
                )
            };
            let scale = x(5, 0.0) + 1.0;
            let block = crate::jet::builder::acp_projector_block(
                projector.angular,
                AcpJet::constant(projector.exponent) * scale,
                center_projector,
                shell.angular_momentum,
                center_shell,
                &exponents,
                &coefficients,
            )?;
            let mut value = AcpJet::constant(0.0);
            let mut entries = Vec::new();
            for (i, row) in block.iter().enumerate() {
                for (j, entry) in row.iter().enumerate() {
                    let (r, mu) = (projector.row_offset + i, shell.ao_offset + j);
                    let w = adjoint[(r, mu)];
                    if w != 0.0 {
                        value += *entry * w;
                    }
                    let gradient = entry.gradient();
                    let mut column = vec![0.0; ndof];
                    for (k, var) in vars.iter().enumerate() {
                        if gradient[k] == 0.0 {
                            continue;
                        }
                        for &(source, coefficient) in var.rows() {
                            let factor = gradient[k] * coefficient;
                            for (slot, target) in column.iter_mut().enumerate() {
                                *target += factor * frame.w[(source, slot)];
                            }
                        }
                    }
                    entries.push((r, mu, column));
                }
            }
            Ok((Local::from_jet(&value, &vars, 1.0), entries))
        })
        .collect::<Result<_>>()?;
    // Σ_r 2 w_r (∂b_r)ᵀ P (∂b_r) from the dense first orders.
    let mut first = vec![Matrix::zeros(nao, ndof); nrows];
    let mut locals = Vec::with_capacity(built.len());
    for (local, entries) in built {
        locals.push(local);
        for (r, mu, column) in entries {
            for (a, value) in column.into_iter().enumerate() {
                first[r][(mu, a)] += value;
            }
        }
    }
    let mut outer = Matrix::zeros(ndof, ndof);
    for (r, table) in first.iter().enumerate() {
        let w = 2.0 * weight(r);
        if w == 0.0 {
            continue;
        }
        let projected = density.mul(table)?;
        let block = table.transpose().mul(&projected)?;
        outer.add_scaled_assign(&block, w)?;
    }
    let base = b0
        .iter()
        .map(|row| row.iter().map(|entry| entry.value()).collect())
        .collect();
    Ok((locals, outer, first, base))
}

// ---------------------------------------------------------------------------
// AES: atomic multipoles and their pair interaction
// ---------------------------------------------------------------------------

/// Multipole components of one atom in the AES pair terms: `0` the charge,
/// `1..4` the dipole, `4..10` the symmetric quadrupole (`AES_QUAD_ROWCOL`).
const MULTIPOLE_COMPONENTS: usize = 10;

fn multipole_vars(space: &Space, atom: usize) -> [LocalVar; MULTIPOLE_COMPONENTS] {
    let mut vars = [LocalVar::none(); MULTIPOLE_COMPONENTS];
    vars[0] = space.q_atom(atom);
    for axis in 0..3 {
        vars[1 + axis] = LocalVar::one(space.dipole(atom, axis));
    }
    for k in 0..6 {
        vars[4 + k] = LocalVar::one(space.quadrupole(atom, k));
    }
    vars
}

/// A two-atom multipole set for the seeded pair kernel.
fn pair_multipoles(
    base: &crate::formula::AesAtomicMultipoles,
    atoms: [usize; 2],
    moments: [[f64; MULTIPOLE_COMPONENTS]; 2],
    scales: [f64; 2],
) -> crate::formula::AesAtomicMultipoles {
    let nat = base.charges.len();
    let quadrupole = |m: &[f64; MULTIPOLE_COMPONENTS]| {
        let mut q = [[0.0; 3]; 3];
        for (k, &(r, c)) in crate::integrals::AES_QUAD_ROWCOL.iter().enumerate() {
            q[r][c] = m[4 + k];
            q[c][r] = m[4 + k];
        }
        q
    };
    crate::formula::AesAtomicMultipoles {
        charges: vec![moments[0][0], moments[1][0]],
        dipoles: moments.iter().map(|m| [m[1], m[2], m[3]]).collect(),
        quadrupoles: moments.iter().map(quadrupole).collect(),
        damping: base.damping,
        radii: atoms.iter().map(|&a| base.radii[a]).collect(),
        pair_radii: base.pair_radii.as_ref().map(|radii| {
            let [a, b] = atoms;
            vec![
                radii[a * nat + a],
                radii[a * nat + b],
                radii[b * nat + a],
                radii[b * nat + b],
            ]
        }),
        dipole_kernel_scale: Some(scales.to_vec()),
    }
}

/// `∂E/∂m` of one atom from the pair kernel's potentials, in the symmetric
/// component order (`∂/∂θ_rc = V_rc + V_cr` off the diagonal).
fn potential_components<T: Copy + std::ops::Add<Output = T>>(
    charge: T,
    dipole: [T; 3],
    quadrupole: [[T; 3]; 3],
) -> [T; MULTIPOLE_COMPONENTS] {
    let mut out = [charge; MULTIPOLE_COMPONENTS];
    out[1..4].copy_from_slice(&dipole);
    for (k, &(r, c)) in crate::integrals::AES_QUAD_ROWCOL.iter().enumerate() {
        out[4 + k] = if r == c {
            quadrupole[r][r]
        } else {
            quadrupole[r][c] + quadrupole[c][r]
        };
    }
    out
}

/// The AES pair interaction `E_AB(m_A, m_B; z)` as one local term over
/// `(m_A, m_B, z)`, `z = (R_B − R_A, CN^H0_A, CN^H0_B, s_A, s_B)`: bilinear in
/// the moments, so its Hessian is `T_AB` between the two moment sets, the
/// potentials' `z` derivatives against `z`, and the `z` Hessian at the base
/// moments (`aes_atomic_multipole_energy_potential_seeded` on the pair).
fn aes_terms(context: &FrozenContext<'_>, frame: &Frame) -> Result<Vec<Local>> {
    use crate::jet::seed::PARAM_AES_DIPOLE_SCALE;
    const Z: usize = 7;
    type ZJet = Jet<Z, 2, 36>;
    let Some(inputs) = context.aes.as_ref() else {
        return Ok(Vec::new());
    };
    let space = &frame.space;
    let nat = space.nat;
    let moments = frame.multipoles.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("the AES path terms need the base moments".into())
    })?;
    let no_smu = crate::diagnostics::flag("DIAG_AES_NO_SMU");
    let scale_value = |atom: usize| {
        if no_smu {
            1.0
        } else {
            1.0 + inputs.dipole_scales[atom] * ((frame.cn_h0[atom] + 1.0e-12).sqrt() - 1.0e-6)
        }
    };
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|a| ((a + 1)..nat).map(move |b| (a, b)))
        .collect();
    pairs
        .par_iter()
        .map(|&(a, b)| -> Result<Local> {
            let mut zvars = [LocalVar::none(); Z];
            for axis in 0..3 {
                zvars[axis] =
                    LocalVar::difference(space.position(b, axis), space.position(a, axis));
            }
            zvars[3] = LocalVar::one(space.cn_h0(a));
            zvars[4] = LocalVar::one(space.cn_h0(b));
            if !no_smu {
                zvars[5] = LocalVar::maybe(space.param(PARAM_AES_DIPOLE_SCALE, a));
                zvars[6] = LocalVar::maybe(space.param(PARAM_AES_DIPOLE_SCALE, b));
            }
            let x = |k: usize, value: f64| leaf::<Z, 36>(value, k, &zvars[k]);
            let positions = [
                frame.positions[a].map(ZJet::constant),
                std::array::from_fn(|axis| x(axis, frame.positions[b][axis])),
            ];
            let scale = |atom: usize, cn: ZJet, k: usize| -> ZJet {
                if no_smu {
                    ZJet::constant(1.0)
                } else if zvars[k].is_live() {
                    (x(k, 0.0) + inputs.dipole_scales[atom]) * ((cn + 1.0e-12).sqrt() - 1.0e-6)
                        + 1.0
                } else {
                    1.0 + inputs.dipole_scales[atom] * ((cn + 1.0e-12).sqrt() - 1.0e-6)
                }
            };
            let scales = [
                scale(a, x(3, frame.cn_h0[a]), 5),
                scale(b, x(4, frame.cn_h0[b]), 6),
            ];
            let base_scales = [scale_value(a), scale_value(b)];
            let m = [moments[a], moments[b]];
            let set = pair_multipoles(&inputs.base, [a, b], m, base_scales);
            let potential = crate::formula::multipole::aes_atomic_multipole_energy_potential_seeded(
                &positions, &set, &scales, false,
            );
            let v: [[ZJet; MULTIPOLE_COMPONENTS]; 2] = std::array::from_fn(|t| {
                potential_components(
                    potential.charge_potential[t],
                    potential.dipole_potential[t],
                    potential.quadrupole_potential[t],
                )
            });
            // T_AB: the potential on A of a unit component on B.
            let positions_f64 = [frame.positions[a], frame.positions[b]];
            let mut coupling = [[0.0; MULTIPOLE_COMPONENTS]; MULTIPOLE_COMPONENTS];
            for l in 0..MULTIPOLE_COMPONENTS {
                let mut unit = [0.0; MULTIPOLE_COMPONENTS];
                unit[l] = 1.0;
                let set = pair_multipoles(
                    &inputs.base,
                    [a, b],
                    [[0.0; MULTIPOLE_COMPONENTS], unit],
                    base_scales,
                );
                let p = crate::formula::multipole::aes_atomic_multipole_energy_potential_seeded(
                    &positions_f64,
                    &set,
                    &base_scales,
                    false,
                );
                let column = potential_components(
                    p.charge_potential[0],
                    p.dipole_potential[0],
                    p.quadrupole_potential[0],
                );
                for k in 0..MULTIPOLE_COMPONENTS {
                    coupling[k][l] = column[k];
                }
            }
            // Assemble the (m_A, m_B, z) local term.
            let ma = multipole_vars(space, a);
            let mb = multipole_vars(space, b);
            let mut vars: Vec<LocalVar> = Vec::with_capacity(2 * MULTIPOLE_COMPONENTS + Z);
            vars.extend_from_slice(&ma);
            vars.extend_from_slice(&mb);
            vars.extend_from_slice(&zvars);
            let k_total = vars.len();
            let mut gradient = vec![0.0; k_total];
            let mut hessian = vec![0.0; k_total * k_total];
            let zoff = 2 * MULTIPOLE_COMPONENTS;
            let energy_gradient = potential.energy.gradient();
            let energy_hessian = potential.energy.hessian();
            for i in 0..Z {
                if !zvars[i].is_live() {
                    continue;
                }
                gradient[zoff + i] = energy_gradient[i];
                for j in 0..Z {
                    if zvars[j].is_live() {
                        hessian[(zoff + i) * k_total + zoff + j] = energy_hessian[i][j];
                    }
                }
            }
            for t in 0..2 {
                let off = t * MULTIPOLE_COMPONENTS;
                for k in 0..MULTIPOLE_COMPONENTS {
                    gradient[off + k] = v[t][k].value();
                    let g = v[t][k].gradient();
                    for i in 0..Z {
                        if !zvars[i].is_live() {
                            continue;
                        }
                        hessian[(off + k) * k_total + zoff + i] = g[i];
                        hessian[(zoff + i) * k_total + off + k] = g[i];
                    }
                }
            }
            for k in 0..MULTIPOLE_COMPONENTS {
                for l in 0..MULTIPOLE_COMPONENTS {
                    hessian[k * k_total + MULTIPOLE_COMPONENTS + l] = coupling[k][l];
                    hessian[(MULTIPOLE_COMPONENTS + l) * k_total + k] = coupling[k][l];
                }
            }
            Ok(Local {
                vars,
                gradient,
                hessian,
                outputs: Vec::new(),
            })
        })
        .collect()
}

/// The AES moment blocks of every shell pair on a local seed (`d`, and
/// `(q, CN^basis)` of the two atoms), contracted into the atomic multipoles
/// exactly as `aes_moments_jet` accumulates them: their curvature weighted
/// by the multipole adjoints, and their shares of the multipole rows of `W`.
fn moment_terms(
    context: &FrozenContext<'_>,
    frame: &Frame,
    adjoint: &[f64],
    density: &Matrix,
) -> Result<Vec<Local>> {
    use crate::formula::overlap::ShellFunctions;
    const M: usize = 7;
    type MomentJet = Jet<M, 2, 36>;
    let Some(inputs) = context.aes.as_ref() else {
        return Ok(Vec::new());
    };
    let seed = context.seed();
    let shells = seed.shells();
    let view = seed.view();
    let space = &frame.space;
    shell_pairs(context)
        .par_iter()
        .map(|&(l, r)| -> Result<Local> {
            let (left, right) = (&shells[l], &shells[r]);
            let (a, b) = (left.atom_index, right.atom_index);
            let same_atom = a == b;
            let mut vars = [LocalVar::none(); M];
            vars[3] = LocalVar::one(space.q_eeq(a));
            vars[4] = LocalVar::one(space.cn_basis(a));
            if !same_atom {
                for axis in 0..3 {
                    vars[axis] =
                        LocalVar::difference(space.position(b, axis), space.position(a, axis));
                }
                vars[5] = LocalVar::one(space.q_eeq(b));
                vars[6] = LocalVar::one(space.cn_basis(b));
            }
            let x = |k: usize, value: f64| leaf::<M, 36>(value, k, &vars[k]);
            let q_a = x(3, frame.q_eeq[a]);
            let cn_a = x(4, frame.cn_basis[a]);
            let (q_b, cn_b) = if same_atom {
                (q_a, cn_a)
            } else {
                (x(5, frame.q_eeq[b]), x(6, frame.cn_basis[b]))
            };
            let coefficients_left = seed.shell_coefficients(&view, l, q_a, cn_a, None)?;
            let coefficients_right = seed.shell_coefficients(&view, r, q_b, cn_b, None)?;
            let center_left = frame.positions[a].map(MomentJet::constant);
            let center_right: [MomentJet; 3] = if same_atom {
                center_left
            } else {
                std::array::from_fn(|axis| x(axis, frame.positions[b][axis]))
            };
            let left_exponents = crate::jet::builder::constant_exponents(&left.exponents);
            let left_functions = ShellFunctions {
                angular_momentum: left.angular_momentum,
                center: center_left,
                exponents: &left_exponents,
                coefficients: &coefficients_left.raw,
            };
            let left_gauge = super::aes_moment_blocks_jet(
                left,
                right,
                &left_functions,
                center_right,
                &coefficients_right.raw,
                center_left,
            )?;
            let right_gauge = super::aes_moment_blocks_jet(
                left,
                right,
                &left_functions,
                center_right,
                &coefficients_right.raw,
                center_right,
            )?;
            let same_shell = l == r;
            let contract = |block: &[Vec<MomentJet>]| -> MomentJet {
                let mut value = MomentJet::constant(0.0);
                for (i, row) in block.iter().enumerate() {
                    for (j, entry) in row.iter().enumerate() {
                        let (mu, nu) = (left.ao_offset + i, right.ao_offset + j);
                        let w = if same_shell {
                            density[(mu, nu)]
                        } else {
                            density[(mu, nu)] + density[(nu, mu)]
                        };
                        value += *entry * w;
                    }
                }
                value
            };
            // (target atom, blocks, partition weight)
            let mut shares: Vec<(usize, Vec<MomentJet>)> = Vec::new();
            let mut accumulate = |target: usize, blocks: Vec<MomentJet>, weight: f64| {
                let dip_scale = if inputs.moment_dip_scale_flag {
                    inputs.dipole_scales[target]
                } else {
                    1.0
                };
                let signed = -weight;
                let mut out = vec![MomentJet::constant(0.0); 9];
                for axis in 0..3 {
                    out[axis] = blocks[axis] * (signed * dip_scale);
                }
                // second moments → the traceless quadrupole
                let second: Vec<MomentJet> = (0..6).map(|k| blocks[3 + k] * signed).collect();
                let trace = second[0] + second[2] + second[5];
                for (k, &(row, col)) in crate::integrals::AES_QUAD_ROWCOL.iter().enumerate() {
                    let mut value = second[k] * 1.5;
                    if row == col {
                        value -= trace * 0.5;
                    }
                    out[3 + k] = value;
                }
                shares.push((target, out));
            };
            if same_atom {
                let averaged: Vec<MomentJet> = left_gauge
                    .iter()
                    .zip(right_gauge.iter())
                    .map(|(lb, rb)| {
                        let mut sum = contract(lb) + contract(rb);
                        sum *= 0.5;
                        sum
                    })
                    .collect();
                accumulate(a, averaged, 1.0);
            } else {
                accumulate(
                    a,
                    left_gauge.iter().map(|block| contract(block)).collect(),
                    0.5,
                );
                accumulate(
                    b,
                    right_gauge.iter().map(|block| contract(block)).collect(),
                    0.5,
                );
            }
            let mut weighted = MomentJet::constant(0.0);
            let mut rows: Vec<(usize, MomentJet)> = Vec::new();
            for (target, out) in shares {
                for (k, value) in out.into_iter().enumerate() {
                    let row = if k < 3 {
                        space.dipole(target, k)
                    } else {
                        space.quadrupole(target, k - 3)
                    };
                    let beta = adjoint[row];
                    if beta != 0.0 {
                        weighted += value * beta;
                    }
                    rows.push((row, value));
                }
            }
            let mut local = Local::from_jet(&weighted, &vars, 1.0);
            for (row, value) in &rows {
                local.output(*row, value);
            }
            Ok(local)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// H0 anisotropy: the atomic fields times the dipole blocks
// ---------------------------------------------------------------------------

/// Variables of an anisotropy block: `0..3` the difference `R_B − R_A`,
/// `3, 4` `(q, CN^basis)` of the left atom, `5, 6` of the right atom, `7..10`
/// the left atom's field, `10..13` the right atom's.
const ANISO_VARS: usize = 13;
type AnisoJet = Jet<ANISO_VARS, 2, 105>;

/// `Tr[P H_aniso]` per shell pair (`aniso_matrix_jet`, molecular home
/// image), with the atomic fields as variables.
fn aniso_terms(context: &FrozenContext<'_>, frame: &Frame, density: &Matrix) -> Result<Vec<Local>> {
    use crate::formula::overlap::{ShellFunctions, moment_blocks_shells};
    let Some(fields) = frame.fields.as_ref() else {
        return Ok(Vec::new());
    };
    let seed = context.seed();
    let shells = seed.shells();
    let view = seed.view();
    let space = &frame.space;
    let powers = &crate::formula::H0_MULTIPOLE_POWERS;
    let pairs = shell_pairs(context);
    let built: Vec<Option<Local>> = pairs
        .par_iter()
        .map(|&(l, r)| -> Result<Option<Local>> {
            let (left, right) = (&shells[l], &shells[r]);
            let (a, b) = (left.atom_index, right.atom_index);
            let same_atom = a == b;
            if !same_atom {
                let separation: f64 = (0..3)
                    .map(|axis| (left.center[axis] - right.center[axis]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if separation > super::H0_ANISOTROPY_IMAGE_CUTOFF {
                    return Ok(None);
                }
            }
            let mut vars = [LocalVar::none(); ANISO_VARS];
            vars[3] = LocalVar::one(space.q_eeq(a));
            vars[4] = LocalVar::one(space.cn_basis(a));
            for axis in 0..3 {
                vars[7 + axis] = LocalVar::one(space.field(a, axis));
            }
            if !same_atom {
                for axis in 0..3 {
                    vars[axis] =
                        LocalVar::difference(space.position(b, axis), space.position(a, axis));
                    vars[10 + axis] = LocalVar::one(space.field(b, axis));
                }
                vars[5] = LocalVar::one(space.q_eeq(b));
                vars[6] = LocalVar::one(space.cn_basis(b));
            }
            let x = |k: usize, value: f64| leaf::<ANISO_VARS, 105>(value, k, &vars[k]);
            let q_a = x(3, frame.q_eeq[a]);
            let cn_a = x(4, frame.cn_basis[a]);
            let (q_b, cn_b) = if same_atom {
                (q_a, cn_a)
            } else {
                (x(5, frame.q_eeq[b]), x(6, frame.cn_basis[b]))
            };
            let coefficients_left = seed.shell_coefficients(&view, l, q_a, cn_a, None)?;
            let coefficients_right = seed.shell_coefficients(&view, r, q_b, cn_b, None)?;
            let origin = frame.positions[a].map(AnisoJet::constant);
            let right_center: [AnisoJet; 3] = if same_atom {
                origin
            } else {
                std::array::from_fn(|axis| x(axis, frame.positions[b][axis]))
            };
            let left_exponents = crate::jet::builder::constant_exponents(&left.exponents);
            let right_exponents = crate::jet::builder::constant_exponents(&right.exponents);
            let left_functions = ShellFunctions {
                angular_momentum: left.angular_momentum,
                center: origin,
                exponents: &left_exponents,
                coefficients: &coefficients_left.raw,
            };
            let right_functions = ShellFunctions {
                angular_momentum: right.angular_momentum,
                center: right_center,
                exponents: &right_exponents,
                coefficients: &coefficients_right.raw,
            };
            let field_a: [AnisoJet; 3] = std::array::from_fn(|axis| x(7 + axis, fields[a][axis]));
            let (la, lb) = (left.angular_momentum, right.angular_momentum);
            let block: Vec<Vec<AnisoJet>> = if same_atom {
                let carts =
                    moment_blocks_shells(&left_functions, &right_functions, origin, &powers[1..4])?;
                let mut block = vec![vec![AnisoJet::constant(0.0); right.ao_count]; left.ao_count];
                for (axis, cart) in carts.iter().enumerate() {
                    let dipole = crate::jet::builder::spherical_block(cart, la, lb)?;
                    for (b_row, d_row) in block.iter_mut().zip(dipole.iter()) {
                        for (slot, value) in b_row.iter_mut().zip(d_row.iter()) {
                            *slot += *value * (-field_a[axis]);
                        }
                    }
                }
                block
            } else {
                let field_b: [AnisoJet; 3] =
                    std::array::from_fn(|axis| x(10 + axis, fields[b][axis]));
                let carts =
                    moment_blocks_shells(&left_functions, &right_functions, origin, &powers[0..4])?;
                let overlap = crate::jet::builder::spherical_block(&carts[0], la, lb)?;
                let dipole: Vec<Vec<Vec<AnisoJet>>> = carts[1..4]
                    .iter()
                    .map(|cart| crate::jet::builder::spherical_block(cart, la, lb))
                    .collect::<Result<_>>()?;
                let shift: [AnisoJet; 3] =
                    std::array::from_fn(|axis| origin[axis] - right_center[axis]);
                let mut block = vec![vec![AnisoJet::constant(0.0); right.ao_count]; left.ao_count];
                for i in 0..left.ao_count {
                    for j in 0..right.ao_count {
                        let mut value = AnisoJet::constant(0.0);
                        for axis in 0..3 {
                            let shifted = dipole[axis][i][j] + overlap[i][j] * shift[axis];
                            value += field_b[axis] * shifted + field_a[axis] * dipole[axis][i][j];
                        }
                        block[i][j] = value * -0.5;
                    }
                }
                block
            };
            let energy = contract_symmetric_block(context, l, r, density, &block);
            Ok(Some(Local::from_jet(&energy, &vars, 1.0)))
        })
        .collect::<Result<_>>()?;
    Ok(built.into_iter().flatten().collect())
}

/// The atomic anisotropy fields `F_c = −Σ_s damp(|R_cs|)·scale_cs·R_cs`
/// (`aniso_fields_jet`, molecular) as atom-pair terms: their curvature
/// weighted by the field adjoints and their shares of the field rows of `W`.
fn field_terms(context: &FrozenContext<'_>, frame: &Frame, adjoint: &[f64]) -> Result<Vec<Local>> {
    type FieldJet = Jet<3, 2, 10>;
    let Some(inputs) = context.aniso.as_ref() else {
        return Ok(Vec::new());
    };
    let space = &frame.space;
    let nat = space.nat;
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|a| ((a + 1)..nat).map(move |b| (a, b)))
        .collect();
    Ok(pairs
        .par_iter()
        .filter_map(|&(a, b)| {
            let mut vars = [LocalVar::none(); 3];
            for axis in 0..3 {
                vars[axis] = LocalVar::difference(space.position(b, axis), space.position(a, axis));
            }
            // d = R_b − R_a; the displacement of centre a from source b is −d.
            let d: [FieldJet; 3] = std::array::from_fn(|axis| {
                FieldJet::variable(frame.positions[b][axis] - frame.positions[a][axis], axis)
            });
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2.value() <= 1.0e-24 || r2.value().sqrt() > inputs.field_cutoff {
                return None;
            }
            let distance = r2.sqrt();
            let prefactor = |center: usize, source: usize| {
                let argument =
                    (distance - inputs.reference_distances[(center, source)]) * -inputs.alpha;
                (argument.erf() + 1.0) * 0.5 * inputs.dipole_scales[(center, source)]
            };
            let pre_a = prefactor(a, b);
            let pre_b = prefactor(b, a);
            let mut shares: Vec<(usize, FieldJet)> = Vec::with_capacity(6);
            for axis in 0..3 {
                // F_a −= pre_ab · (R_a − R_b) = pre_ab · d; F_b −= pre_ba · (R_b − R_a).
                shares.push((space.field(a, axis), pre_a * d[axis]));
                shares.push((space.field(b, axis), -(pre_b * d[axis])));
            }
            let mut weighted = FieldJet::constant(0.0);
            for (row, value) in &shares {
                let beta = adjoint[*row];
                if beta != 0.0 {
                    weighted += *value * beta;
                }
            }
            let mut local = Local::from_jet(&weighted, &vars, 1.0);
            for (row, value) in &shares {
                local.output(*row, value);
            }
            Some(local)
        })
        .collect())
}

// ---------------------------------------------------------------------------
// The unified exchange: homogeneous quadratic in S, linear in the kernels
// ---------------------------------------------------------------------------

/// The exchange reference point: `S`, the kernel tuple and every adjoint of
/// `½ Tr[P K(P; S, κ)]` there (`kfock_unified_with_adjoint`).
struct ExchangeReference {
    overlap: Matrix,
    gamma: Matrix,
    bocorr: Matrix,
    lambda: Matrix,
    ri: Vec<f64>,
    adjoint: crate::formula::fock::KfockUnifiedResult,
}

fn exchange_reference(context: &FrozenContext<'_>) -> Result<Option<ExchangeReference>> {
    type Value = Jet<1, 1, 2>;
    let Some(inputs) = context.exchange.as_ref() else {
        return Ok(None);
    };
    let dirs = JetDirections::new(vec![Direction::Cartesian(vec![[0.0; 3]; context.nat])], 1)?;
    let geometry = context.seed().seed_route_a::<1, 1, 2>(&dirs)?;
    let mut overlap = super::jet_square_matrix(
        context.seed(),
        &geometry,
        MatrixKind::RawOverlap,
        context.nao,
    )?;
    if context.overlap_shift != 0.0 {
        let shift = Value::constant(context.overlap_shift);
        for (i, row) in overlap.iter_mut().enumerate() {
            row[i] += shift;
        }
    }
    let density = super::jet_constant_matrix::<1, 1, 2>(context.density);
    let q_shell = super::mulliken_shell_charges_jet(
        &overlap,
        &density,
        &context.potential.ao_shell,
        &context.potential.reference_shell_populations,
    );
    let kernels = super::exchange_kernels_jet(context, inputs, &geometry, &q_shell)?;
    let values = |m: &[Vec<Value>]| -> Result<Matrix> {
        let n = m.len();
        Matrix::from_vec(
            n,
            n,
            m.iter()
                .flat_map(|row| row.iter().map(|j| j.value()))
                .collect(),
        )
    };
    let overlap = values(&overlap)?;
    let gamma = values(&kernels.g_shell)?;
    let bocorr = values(&kernels.k_atom)?;
    let lambda = values(&kernels.lambda)?;
    let ri: Vec<f64> = kernels.ri.iter().map(|j| j.value()).collect();
    let adjoint = crate::formula::kfock_unified_with_adjoint(
        context.density,
        &overlap,
        &gamma,
        &bocorr,
        &lambda,
        &ri,
        &context.potential.ao_shell,
        &inputs.ao_atom,
    )?;
    Ok(Some(ExchangeReference {
        overlap,
        gamma,
        bocorr,
        lambda,
        ri,
        adjoint,
    }))
}

/// `∂E_x/∂q_k` through `λ_ij = (1 − ½(q_i kq_i + q_j kq_j)) λ⁰_ij` and
/// `ri_l = λ_ll / (2(2l + 1))`.
fn exchange_charge_adjoint(
    inputs: &super::ExchangeInputs,
    adjoint: &crate::formula::fock::KfockUnifiedResult,
) -> Vec<f64> {
    let nsh = inputs.kq_shell.len();
    let e_lambda = &adjoint.lambda_adjoint;
    let e_ri = &adjoint.ri_adjoint;
    let base = &inputs.base_lambda;
    (0..nsh)
        .map(|k| {
            let kq = inputs.kq_shell[k];
            let mut sum = 0.0;
            for j in 0..nsh {
                sum += e_lambda[(k, j)] * base[(k, j)] + e_lambda[(j, k)] * base[(j, k)];
            }
            let l = inputs.shell_l[k] as f64;
            -0.5 * kq * sum - e_ri[k] * kq * base[(k, k)] / (2.0 * (2.0 * l + 1.0))
        })
        .collect()
}

/// The exchange kernel elements `γ_ij(R, U)` and `κ_AB(R, c)` as local terms
/// weighted by their adjoints, and their first orders along the paths
/// (`(Dγ, Dκ)`, one matrix per path) for the mixed `S`–kernel part.
fn exchange_kernel_terms(
    context: &FrozenContext<'_>,
    frame: &Frame,
    adjoints: &crate::formula::fock::KfockUnifiedResult,
) -> Result<(Vec<Local>, Vec<Matrix>, Vec<Matrix>)> {
    use crate::jet::seed::{PARAM_FOCK_CSCALE, PARAM_HUBBARD};
    type KernelJet = Jet<5, 2, 21>;
    let inputs = context
        .exchange
        .as_ref()
        .expect("the exchange sector is on");
    let seed = context.seed();
    let shells = seed.shells();
    let space = &frame.space;
    let ndof = frame.ncols;
    let nsh = shells.len();
    let nat = space.nat;
    let direct = crate::diagnostics::flag("DIAG_MFX_U_DIRECT");
    // (kind, i, j): kind 0 the shell kernel γ, kind 1 the atom kernel κ.
    let mut items: Vec<(u8, usize, usize)> = Vec::new();
    for i in 0..nsh {
        for j in i..nsh {
            items.push((0, i, j));
        }
    }
    for i in 0..nat {
        for j in (i + 1)..nat {
            items.push((1, i, j));
        }
    }
    let first_order = |local_gradient: &[f64], vars: &[LocalVar]| -> Vec<f64> {
        let mut column = vec![0.0; ndof];
        for (k, var) in vars.iter().enumerate() {
            let g = local_gradient[k];
            if g == 0.0 {
                continue;
            }
            for &(source, c) in var.rows() {
                for (a, slot) in column.iter_mut().enumerate() {
                    *slot += g * c * frame.w[(source, a)];
                }
            }
        }
        column
    };
    let built: Vec<Option<(u8, usize, usize, Local, Vec<f64>)>> = items
        .par_iter()
        .map(
            |&(kind, i, j)| -> Option<(u8, usize, usize, Local, Vec<f64>)> {
                let mut vars = [LocalVar::none(); 5];
                let value: KernelJet;
                let weight: f64;
                if kind == 0 {
                    let (a, b) = (shells[i].atom_index, shells[j].atom_index);
                    if !direct {
                        vars[3] = LocalVar::maybe(space.param(PARAM_HUBBARD, a));
                        if a != b {
                            vars[4] = LocalVar::maybe(space.param(PARAM_HUBBARD, b));
                        }
                    }
                    if a != b {
                        for axis in 0..3 {
                            vars[axis] = LocalVar::difference(
                                space.position(b, axis),
                                space.position(a, axis),
                            );
                        }
                    }
                    let x = |k: usize, v: f64| leaf::<5, 21>(v, k, &vars[k]);
                    let seeded = vars[3].is_live() || vars[4].is_live();
                    let hardness = |s: usize, k: usize| -> KernelJet {
                        let base = KernelJet::constant(inputs.hardness[s]);
                        if vars[k].is_live() {
                            (x(k, 0.0) + 1.0) * inputs.hardness[s]
                        } else {
                            base
                        }
                    };
                    let u_i = hardness(i, 3);
                    let u_j = if a == b {
                        hardness(j, 3)
                    } else {
                        hardness(j, 4)
                    };
                    if i == j {
                        value = if seeded {
                            u_i * (inputs.alpha * inputs.c_diag)
                        } else {
                            KernelJet::constant(inputs.alpha * inputs.c_diag * inputs.hardness[i])
                        };
                        weight = adjoints.gamma_adjoint[(i, i)];
                    } else {
                        let xi = inputs.avg_exp[i].max(inputs.avg_exp[j]);
                        let w = crate::formula::mfx_shell_weight(
                            inputs.hardness[i],
                            inputs.hardness[j],
                            inputs.offdiag[i],
                            inputs.offdiag[j],
                            xi,
                        );
                        let w_seed = seeded.then(|| {
                            crate::formula::mfx_shell_weight(
                                u_i,
                                u_j,
                                inputs.offdiag[i],
                                inputs.offdiag[j],
                                xi,
                            )
                        });
                        value = match inputs.mfx_r0[i][j] {
                            None => {
                                if inputs.zero_onsite {
                                    KernelJet::constant(0.0)
                                } else {
                                    match w_seed {
                                        None => KernelJet::constant(inputs.alpha * w),
                                        Some(ws) => ws * inputs.alpha,
                                    }
                                }
                            }
                            Some(r0) => {
                                let d: [KernelJet; 3] = std::array::from_fn(|axis| {
                                    x(axis, frame.positions[b][axis] - frame.positions[a][axis])
                                });
                                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                                super::mfx_offsite_gamma_jet(
                                    r,
                                    w,
                                    w_seed,
                                    r0,
                                    inputs.alpha,
                                    inputs.omega,
                                    inputs.k0,
                                    inputs.k1,
                                )
                            }
                        };
                        weight = adjoints.gamma_adjoint[(i, j)] + adjoints.gamma_adjoint[(j, i)];
                    }
                } else {
                    for axis in 0..3 {
                        vars[axis] =
                            LocalVar::difference(space.position(j, axis), space.position(i, axis));
                    }
                    vars[3] = LocalVar::maybe(space.param(PARAM_FOCK_CSCALE, i));
                    vars[4] = LocalVar::maybe(space.param(PARAM_FOCK_CSCALE, j));
                    let x = |k: usize, v: f64| leaf::<5, 21>(v, k, &vars[k]);
                    let (r0, reference_distance, coeff) = inputs.bocorr_pairs[i][j];
                    let seeded = vars[3].is_live() || vars[4].is_live();
                    let d: [KernelJet; 3] = std::array::from_fn(|axis| {
                        x(axis, frame.positions[j][axis] - frame.positions[i][axis])
                    });
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    let kernel = crate::formula::gbocorr_kernel(
                        r,
                        r0,
                        reference_distance,
                        if seeded { 1.0 } else { coeff },
                        inputs.damping_scale,
                    );
                    value = if seeded {
                        kernel
                            * ((x(3, 0.0) + 1.0) * (0.5 * inputs.bocorr_atom_scale[i])
                                + (x(4, 0.0) + 1.0) * (0.5 * inputs.bocorr_atom_scale[j]))
                    } else {
                        kernel
                    };
                    weight = adjoints.bocorr_adjoint[(i, j)] + adjoints.bocorr_adjoint[(j, i)];
                }
                let local = Local::from_jet(&value, &vars, weight);
                let column = first_order(&value.gradient(), &vars);
                Some((kind, i, j, local, column))
            },
        )
        .collect();
    let mut locals = Vec::with_capacity(built.len());
    let mut d_gamma = vec![Matrix::zeros(nsh, nsh); ndof];
    let mut d_bocorr = vec![Matrix::zeros(nat, nat); ndof];
    for (kind, i, j, local, column) in built.into_iter().flatten() {
        locals.push(local);
        let target = if kind == 0 {
            &mut d_gamma
        } else {
            &mut d_bocorr
        };
        for (a, value) in column.into_iter().enumerate() {
            target[a][(i, j)] = value;
            target[a][(j, i)] = value;
        }
    }
    Ok((locals, d_gamma, d_bocorr))
}

/// The bilinear exchange part along the paths:
/// `E_SS[DS_a, DS_b] + E_Sκ[DS_a, Dκ_b] + E_Sκ[DS_b, Dκ_a]`, each from the
/// `S` adjoint of the exchange with `S` or the kernel tuple replaced by a path
/// derivative (the energy is homogeneous quadratic in `S` and linear in the
/// kernels, so both adjoints are linear in what replaced them).
#[allow(clippy::too_many_arguments)]
fn exchange_outer(
    context: &FrozenContext<'_>,
    frame: &Frame,
    reference: &ExchangeReference,
    d_overlap: &[Matrix],
    d_gamma: &[Matrix],
    d_bocorr: &[Matrix],
) -> Result<Matrix> {
    let inputs = context
        .exchange
        .as_ref()
        .expect("the exchange sector is on");
    let space = &frame.space;
    let ndof = frame.ncols;
    let nsh = inputs.kq_shell.len();
    let ao_shell = &context.potential.ao_shell;
    let columns: Vec<(Matrix, Matrix)> = (0..ndof)
        .into_par_iter()
        .map(|b| -> Result<(Matrix, Matrix)> {
            let quadratic = crate::formula::kfock_unified_with_adjoint(
                context.density,
                &d_overlap[b],
                &reference.gamma,
                &reference.bocorr,
                &reference.lambda,
                &reference.ri,
                ao_shell,
                &inputs.ao_atom,
            )?
            .overlap_adjoint;
            // Dλ_b and Dri_b through the Mulliken rows.
            let dq: Vec<f64> = (0..nsh).map(|s| frame.w[(space.q_shell(s), b)]).collect();
            let mut d_lambda = Matrix::zeros(nsh, nsh);
            for i in 0..nsh {
                for j in 0..nsh {
                    d_lambda[(i, j)] = -0.5
                        * (dq[i] * inputs.kq_shell[i] + dq[j] * inputs.kq_shell[j])
                        * inputs.base_lambda[(i, j)];
                }
            }
            let d_ri: Vec<f64> = (0..nsh)
                .map(|l| {
                    let lang = inputs.shell_l[l] as f64;
                    d_lambda[(l, l)] / (2.0 * (2.0 * lang + 1.0))
                })
                .collect();
            let mixed = crate::formula::kfock_unified_with_adjoint(
                context.density,
                &reference.overlap,
                &d_gamma[b],
                &d_bocorr[b],
                &d_lambda,
                &d_ri,
                ao_shell,
                &inputs.ao_atom,
            )?
            .overlap_adjoint;
            Ok((quadratic, mixed))
        })
        .collect::<Result<_>>()?;
    let mut out = Matrix::zeros(ndof, ndof);
    for (b, (quadratic, mixed)) in columns.iter().enumerate() {
        for a in 0..ndof {
            // `Tr(M·DS_a)`: `DS_a` is symmetric.
            let t1 = quadratic.trace_product(&d_overlap[a])?;
            let t2 = mixed.trace_product(&d_overlap[a])?;
            out[(a, b)] += t1 + t2;
            out[(b, a)] += t2;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// One row against the slots: the deployed-force training gradient
// ---------------------------------------------------------------------------

/// The SCF responses along a row's direction: the relaxed energy's legs.
pub(crate) struct DensityLegs<'a> {
    /// `P^(u)`.
    pub(crate) density: &'a Matrix,
    /// `W^(u)`.
    pub(crate) weighted: &'a Matrix,
}

/// Every term's weighted gradient into `z` (its Hessian is not read).
fn absorb_gradient(z: &mut [f64], locals: &[Local]) {
    for local in locals {
        for (i, var) in local.vars.iter().enumerate() {
            let g = local.gradient[i];
            if g == 0.0 {
                continue;
            }
            for &(row, c) in var.rows() {
                z[row] += c * g;
            }
        }
    }
}

/// The values of the intermediates the terms define, into `w`.
fn add_output_values(w: &mut [f64], locals: &[Local]) {
    for local in locals {
        for (row, _, value) in &local.outputs {
            w[*row] += value;
        }
    }
}

/// `a − b − c` over the adjoints of the unified exchange: the polarization of
/// a quadratic form, i.e. the MIXED second derivative from three evaluations.
fn exchange_polarization(
    a: &crate::formula::fock::KfockUnifiedResult,
    b: &crate::formula::fock::KfockUnifiedResult,
    c: &crate::formula::fock::KfockUnifiedResult,
) -> Result<crate::formula::fock::KfockUnifiedResult> {
    let combine = |x: &Matrix, y: &Matrix, z: &Matrix| -> Result<Matrix> {
        let mut out = x.clone();
        out.add_scaled_assign(y, -1.0)?;
        out.add_scaled_assign(z, -1.0)?;
        Ok(out)
    };
    Ok(crate::formula::fock::KfockUnifiedResult {
        energy: a.energy - b.energy - c.energy,
        fock: combine(&a.fock, &b.fock, &c.fock)?,
        overlap_adjoint: combine(&a.overlap_adjoint, &b.overlap_adjoint, &c.overlap_adjoint)?,
        gamma_adjoint: combine(&a.gamma_adjoint, &b.gamma_adjoint, &c.gamma_adjoint)?,
        bocorr_adjoint: combine(&a.bocorr_adjoint, &b.bocorr_adjoint, &c.bocorr_adjoint)?,
        lambda_adjoint: combine(&a.lambda_adjoint, &b.lambda_adjoint, &c.lambda_adjoint)?,
        ri_adjoint: a
            .ri_adjoint
            .iter()
            .zip(&b.ri_adjoint)
            .zip(&c.ri_adjoint)
            .map(|((x, y), z)| x - y - z)
            .collect(),
    })
}

/// `a += b` over the kernel adjoints (`γ`, `κ`, `λ`, `ri`) only.
fn add_kernel_adjoints(
    a: &mut crate::formula::fock::KfockUnifiedResult,
    b: &crate::formula::fock::KfockUnifiedResult,
) -> Result<()> {
    a.gamma_adjoint.add_assign(&b.gamma_adjoint)?;
    a.bocorr_adjoint.add_assign(&b.bocorr_adjoint)?;
    a.lambda_adjoint.add_assign(&b.lambda_adjoint)?;
    for (x, y) in a.ri_adjoint.iter_mut().zip(&b.ri_adjoint) {
        *x += y;
    }
    Ok(())
}

/// The metric the Mulliken charges read (the raw overlap plus the constant
/// diagonal shift), as values.
fn mulliken_overlap(context: &FrozenContext<'_>) -> Result<Matrix> {
    let dirs = JetDirections::new(vec![Direction::Cartesian(vec![[0.0; 3]; context.nat])], 1)?;
    let geometry = context.seed().seed_route_a::<1, 1, 2>(&dirs)?;
    let overlap = super::jet_square_matrix(
        context.seed(),
        &geometry,
        MatrixKind::RawOverlap,
        context.nao,
    )?;
    let n = overlap.len();
    let mut out = Matrix::from_vec(
        n,
        n,
        overlap
            .iter()
            .flat_map(|row| row.iter().map(|entry| entry.value()))
            .collect(),
    )?;
    for i in 0..n {
        out[(i, i)] += context.overlap_shift;
    }
    Ok(out)
}

/// The EEQ-BC node's mixed `(u, χ_k)` term of the row (module docs):
/// `λᵀ(∂_uA)A⁻¹C e_k − (λᵀ∂_uC)_k` — the `χ` columns do not move `A` or `C`,
/// so the swapped half vanishes. Also returns `λ_y = A⁻¹ y_q`'s pull-back
/// `−(Cᵀλ_y)_k` of the row's own `q_EEQ` gradient and the first-order χ
/// adjoint `−(Cᵀλ)_k`.
fn eeq_row(
    context: &FrozenContext<'_>,
    frame: &Frame,
    adjoint: &[f64],
    y: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    use crate::formula::eeqbc::{
        assemble_eeqbc_system, eeqbc_capacitance, eeqbc_cn_qloc, lu_factor, lu_solve,
    };
    type Dual = Jet<1, 1, 2>;
    let seed = context.seed();
    let space = &frame.space;
    let nat = space.nat;
    let input = seed.eeq_input()?;
    let positions = &frame.positions;
    let (cn, qloc) = eeqbc_cn_qloc::<f64>(&input, positions);
    let (amat, _) = assemble_eeqbc_system::<f64>(&input, positions, &cn, &qloc);
    let cmat = eeqbc_capacitance::<f64>(&input, positions);
    let (lu, piv) = lu_factor(amat).ok_or_else(|| {
        GxtbError::InvalidInput("the EEQ-BC path row: a singular KKT matrix".to_string())
    })?;
    let solve = |v: Vec<f64>| lu_solve(&lu, &piv, &v);
    let mut beta: Vec<f64> = (0..nat).map(|i| adjoint[space.q_eeq(i)]).collect();
    beta.push(0.0);
    let lambda = solve(beta);
    let mut y_q: Vec<f64> = (0..nat).map(|i| y[space.q_eeq(i)]).collect();
    y_q.push(0.0);
    let lambda_y = solve(y_q);
    // `λᵀ∂_uA` and `λᵀ∂_uC` from one first-order Jet along the row's positions.
    let jet_positions: Vec<[Dual; 3]> = positions
        .iter()
        .enumerate()
        .map(|(atom, r)| {
            std::array::from_fn(|axis| {
                let rate = frame.w[(space.position(atom, axis), 0)];
                Dual::constant(r[axis]) + Dual::variable(0.0, 0) * rate
            })
        })
        .collect();
    let (jet_cn, jet_qloc) = eeqbc_cn_qloc::<Dual>(&input, &jet_positions);
    let (jet_a, _) = assemble_eeqbc_system::<Dual>(&input, &jet_positions, &jet_cn, &jet_qloc);
    let jet_c = eeqbc_capacitance::<Dual>(&input, &jet_positions);
    let project = |m: &[Vec<Dual>]| -> Vec<f64> {
        (0..=nat)
            .map(|j| (0..=nat).map(|i| lambda[i] * m[i][j].gradient()[0]).sum())
            .collect()
    };
    let (ell_a, ell_c) = (project(&jet_a), project(&jet_c));
    let a_inv_ell = solve(ell_a);
    let mixed = (0..nat)
        .map(|k| {
            let mut t = -ell_c[k];
            for (i, value) in a_inv_ell.iter().enumerate() {
                t += value * cmat[i][k];
            }
            t
        })
        .collect();
    let pull_back = |weights: &[f64]| -> Vec<f64> {
        (0..nat)
            .map(|k| {
                let mut t = 0.0;
                for (i, value) in weights.iter().enumerate() {
                    t -= value * cmat[i][k];
                }
                t
            })
            .collect()
    };
    Ok((mixed, pull_back(&lambda_y), pull_back(&lambda)))
}

/// Per-spin density responses and their summed energy-weighted response.
pub(crate) struct SpinDensityLegs<'a> {
    pub(crate) alpha: &'a Matrix,
    pub(crate) beta: &'a Matrix,
    pub(crate) weighted: &'a Matrix,
}

/// An unrestricted mixed path row, evaluated analytically with second-order
/// Taylor seeds. The density response moves only along the path variable:
/// this adds `Tr(P_alpha' F_alpha,k) + Tr(P_beta' F_beta,k)` without taking
/// a second SCF response. The remaining metric leg is `-Tr(W' S_k)`.
/// Each slot is independent; the parallel pass retains only scalar results.
pub(crate) fn frozen_spin_path_row(
    context: &FrozenContext<'_>,
    path: &ParameterPath,
    direction: &[[f64; 3]],
    legs: SpinDensityLegs<'_>,
) -> Result<Vec<f64>> {
    frozen_spin_path_row_impl(context, path, direction, legs, true)
}

/// Full Taylor reference retained for an independent optimization gate.
#[cfg(test)]
pub(crate) fn frozen_spin_path_row_reference(
    context: &FrozenContext<'_>,
    path: &ParameterPath,
    direction: &[[f64; 3]],
    legs: SpinDensityLegs<'_>,
) -> Result<Vec<f64>> {
    frozen_spin_path_row_impl(context, path, direction, legs, false)
}

fn frozen_spin_path_row_impl(
    context: &FrozenContext<'_>,
    path: &ParameterPath,
    direction: &[[f64; 3]],
    legs: SpinDensityLegs<'_>,
    select_sectors: bool,
) -> Result<Vec<f64>> {
    let _scope = crate::profiler::profile_scope("nn.force.spin_path_row");
    if !context.is_molecular() || context.spin.is_none() {
        return Err(GxtbError::InvalidInput(
            "the spin path row needs an unrestricted molecular reference".into(),
        ));
    }
    if direction.len() != context.nat
        || path.rates.nrows() != path.parameters.len()
        || path.rates.ncols() != 1
        || legs.weighted.nrows() != context.nao
        || legs.weighted.ncols() != context.nao
    {
        return Err(GxtbError::InvalidInput(
            "inconsistent spin path row dimensions".into(),
        ));
    }
    type Mixed = Jet<2, 2, 6>;
    let dirs = JetDirections::new(
        vec![
            Direction::Cartesian(direction.to_vec()),
            Direction::Cartesian(vec![[0.0; 3]; context.nat]),
        ],
        2,
    )?;
    let (alpha, beta) = context.spin_density_jets::<2, 2, 6>(&[(0, legs.alpha, legs.beta)])?;
    path.parameters
        .par_iter()
        .enumerate()
        .map(|(slot, parameter)| {
            let extra: Vec<_> = path
                .parameters
                .iter()
                .enumerate()
                .filter_map(|(k, parameter)| {
                    let rate = path.rates[(k, 0)];
                    if rate == 0.0 && k != slot {
                        return None;
                    }
                    let mut delta = Mixed::variable(0.0, 0) * rate;
                    if k == slot {
                        delta += Mixed::variable(0.0, 1);
                    }
                    // The seed takes a fractional increment, while the NN
                    // multiplicative parameter coordinate is its logarithm.
                    let delta = if parameter.multiplicative {
                        delta.exp() - 1.0
                    } else {
                        delta
                    };
                    Some((parameter.class, parameter.slot, delta))
                })
                .collect();
            let geometry = context
                .seed()
                .seed_route_a_with_parameters::<2, 2, 6>(&dirs, &extra)?;
            let energy = context
                .on_seed_with_spin_densities_for_parameter(
                    &geometry,
                    &alpha,
                    &beta,
                    select_sectors.then_some(parameter.class),
                )?
                .total;
            let mut metric_leg = 0.0;
            // Only these basis/descriptor seeds can change S. Keep the
            // complete metric leg on the reference and on unknown classes.
            let metric_is_zero = matches!(
                parameter.class,
                "h0_selfenergy"
                    | "h0_selfenergy_cn"
                    | "h0_kshell"
                    | "repulsion_alpha"
                    | "repulsion_zeff"
                    | "acp_projector_exponent"
                    | "hubbard"
                    | "shell_hubbard"
                    | "hubbard_derivs"
                    | "tb3_kshell"
                    | "fock_cscale"
                    | "spin_scale"
                    | "aes_dipole_scale"
            );
            if !select_sectors || !metric_is_zero {
                let overlap = super::jet_square_matrix(
                    context.seed(),
                    &geometry,
                    MatrixKind::RawOverlap,
                    context.nao,
                )?;
                for i in 0..context.nao {
                    for j in 0..context.nao {
                        metric_leg += legs.weighted[(i, j)]
                            * overlap[j][i]
                                .derivative(&[0, 1])
                                .expect("order-one metric leg");
                    }
                }
            }
            Ok(energy
                .derivative(&[1, 1])
                .expect("mixed order-two energy leg")
                - metric_leg)
        })
        .collect()
}

/// One ROW of the path Hessian against every slot of `path`:
///
/// ```text
/// μ_k = ∂²L/∂u_k∂t|_{P,W} + Tr(P^{(t)} F^{(u_k)}) − Tr(W^{(t)} S^{(u_k)})
/// ```
///
/// along the direction `t` in which the positions move by `direction` and
/// slot `k` by `path.rates[(k, 0)]`, with the density legs `P^{(t)}`,
/// `W^{(t)}` (the non-stationary 2n+1 form, response on `t`). `u_k` is the
/// seed variable of the slot (the log direction `s` of `δ = e^s − 1` for a
/// multiplicative class); `path.rates` has ONE column, the slots' rates
/// along `t` in the same variables.
///
/// Forward over reverse on the local terms of [`frozen_path_hessian`]: `W`
/// carries ONE column, `y = G w_t + z` is the gradient over `V` of the
/// directional derivative — `z` collecting the legs and the bilinear parts
/// (ACP, the exchange `S`–`S` and `S`–kernel pairs), each the SAME term
/// builders re-weighted — and `y` is pulled back to the slots through the
/// intermediates and the drivers. No slot column is ever formed.
///
/// # Errors
/// As [`frozen_path_hessian`].
pub(crate) fn frozen_path_row(
    context: &FrozenContext<'_>,
    path: &ParameterPath,
    direction: &[[f64; 3]],
    legs: Option<DensityLegs<'_>>,
) -> Result<Vec<f64>> {
    let _scope = crate::profiler::profile_scope("nn.force.path_row");
    if !context.is_molecular() || context.spin.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the path row of a cell or an open-shell reference".to_string(),
            stage: "NN force training (design §11)".to_string(),
        });
    }
    if context.solvation.is_some() || context.base_field.iter().any(|&f| f != 0.0) {
        return Err(GxtbError::NotImplemented {
            feature: "the path row with implicit solvation or an external field".to_string(),
            stage: "NN force training (design §11)".to_string(),
        });
    }
    let all = |name: &str| PATH_SECTORS.contains(&name);
    let mut frame = build_frame(context, path, &[direction.to_vec()])?;
    let mut acc = Accumulator::new(frame.space.size);
    // The terms that DEFINE intermediates, kept for the pull-back.
    let mut definitions: Vec<Local> = Vec::new();
    let keep = |acc: &mut Accumulator, definitions: &mut Vec<Local>, locals: Vec<Local>| {
        for local in locals {
            acc.absorb(&local);
            if !local.outputs.is_empty() {
                definitions.push(local);
            }
        }
    };
    acc.absorb_all(h0_terms(context, &frame, context.density)?);
    acc.absorb_all(charge_terms(context, &frame, &all)?);
    acc.absorb_all(repulsion_terms(context, &frame)?);
    acc.absorb_all(d4_terms(context, &frame, &all)?);
    let aes = context.aes.is_some();
    if aes {
        acc.absorb_all(aes_terms(context, &frame)?);
    }
    let (acp_locals, _, acp_first, acp_base) = acp_terms(context, &frame, None)?;
    acc.absorb_all(acp_locals);
    let aniso = context.aniso.is_some();
    if aniso {
        acc.absorb_all(aniso_terms(context, &frame, context.density)?);
        let adjoint = acc.adjoint.clone();
        let locals = field_terms(context, &frame, &adjoint)?;
        fill_intermediate_rows(&mut frame.w, &locals);
        keep(&mut acc, &mut definitions, locals);
    }
    let exchange = exchange_reference(context)?;
    let mut kernels_along = None;
    if let (Some(reference), Some(inputs)) = (exchange.as_ref(), context.exchange.as_ref()) {
        let charge = exchange_charge_adjoint(inputs, &reference.adjoint);
        for (s, value) in charge.iter().enumerate() {
            acc.adjoint[frame.space.q_shell(s)] += value;
        }
        let (locals, d_gamma, d_bocorr) =
            exchange_kernel_terms(context, &frame, &reference.adjoint)?;
        acc.absorb_all(locals);
        kernels_along = Some((d_gamma, d_bocorr));
    }
    if aes {
        let adjoint = acc.adjoint.clone();
        let locals = moment_terms(context, &frame, &adjoint, context.density)?;
        fill_intermediate_rows(&mut frame.w, &locals);
        keep(&mut acc, &mut definitions, locals);
    }
    let nao = context.nao;
    let ao_shell = &context.potential.ao_shell;
    let density = context.density;
    let mut adjoint_s = context.weighted.scaled(-1.0);
    if let Some(reference) = exchange.as_ref() {
        adjoint_s.add_assign(&reference.adjoint.overlap_adjoint)?;
    }
    for mu in 0..nao {
        let beta = acc.adjoint[frame.space.q_shell(ao_shell[mu])];
        if beta == 0.0 {
            continue;
        }
        for nu in 0..nao {
            adjoint_s[(mu, nu)] -= beta * density[(mu, nu)];
        }
    }
    let (locals, overlap_along) =
        overlap_terms(context, &frame, &adjoint_s, density, exchange.is_some())?;
    fill_intermediate_rows(&mut frame.w, &locals);
    keep(&mut acc, &mut definitions, locals);
    let cn_adjoint = acc.adjoint.clone();
    acc.absorb_all(coordination_terms(context, &frame, &cn_adjoint)?);

    // --- the row: w_t (with the legs' intermediates), z, y = G w_t + z ------
    let space = &frame.space;
    let size = space.size;
    let mut w_t: Vec<f64> = (0..size).map(|v| frame.w[(v, 0)]).collect();
    let mut z = vec![0.0f64; size];
    let mut overlap_extra = Matrix::zeros(nao, nao);
    let leg_density = legs.as_ref().map(|legs| legs.density);
    if let Some(legs) = legs.as_ref() {
        let p1 = legs.density;
        absorb_gradient(&mut z, &h0_terms(context, &frame, p1)?);
        if aniso {
            absorb_gradient(&mut z, &aniso_terms(context, &frame, p1)?);
        }
        if aes {
            let locals = moment_terms(context, &frame, &acc.adjoint, p1)?;
            absorb_gradient(&mut z, &locals);
            add_output_values(&mut w_t, &locals);
        }
        // The Pulay leg and the Mulliken charges' curvature on P^(t).
        overlap_extra.add_scaled_assign(legs.weighted, -1.0)?;
        for mu in 0..nao {
            let beta = acc.adjoint[space.q_shell(ao_shell[mu])];
            if beta == 0.0 {
                continue;
            }
            for nu in 0..nao {
                overlap_extra[(mu, nu)] -= beta * p1[(mu, nu)];
            }
        }
        // The Mulliken charges of P^(t) join the direction.
        let metric = mulliken_overlap(context)?;
        for mu in 0..nao {
            let row = space.q_shell(ao_shell[mu]);
            let mut sum = 0.0;
            for nu in 0..nao {
                sum += p1[(mu, nu)] * metric[(nu, mu)];
            }
            w_t[row] -= sum;
        }
    }
    if let (Some(reference), Some(inputs), Some((d_gamma, d_bocorr)), Some(d_overlap)) = (
        exchange.as_ref(),
        context.exchange.as_ref(),
        kernels_along.as_ref(),
        overlap_along.as_ref(),
    ) {
        let call = |p: &Matrix,
                    overlap: &Matrix,
                    gamma: &Matrix,
                    bocorr: &Matrix,
                    lambda: &Matrix,
                    ri: &[f64]| {
            crate::formula::kfock_unified_with_adjoint(
                p,
                overlap,
                gamma,
                bocorr,
                lambda,
                ri,
                ao_shell,
                &inputs.ao_atom,
            )
        };
        let (gamma, bocorr, lambda, ri) = (
            &reference.gamma,
            &reference.bocorr,
            &reference.lambda,
            &reference.ri,
        );
        let s_t = &d_overlap[0];
        // E_SS[S_t, ·] and, through the polarization in S, E_Sκ[S_t, ·].
        let quadratic = call(density, s_t, gamma, bocorr, lambda, ri)?;
        overlap_extra.add_assign(&quadratic.overlap_adjoint)?;
        let mut s_plus = reference.overlap.clone();
        s_plus.add_assign(s_t)?;
        let plus = call(density, &s_plus, gamma, bocorr, lambda, ri)?;
        let mut kernel_extra = exchange_polarization(&plus, &reference.adjoint, &quadratic)?;
        kernel_extra.overlap_adjoint = Matrix::zeros(nao, nao);
        // E_Sκ[·, κ_t]: the kernels (and λ, ri through the Mulliken rows) along t.
        let nsh = inputs.kq_shell.len();
        let dq: Vec<f64> = (0..nsh).map(|s| w_t[space.q_shell(s)]).collect();
        let mut d_lambda = Matrix::zeros(nsh, nsh);
        for i in 0..nsh {
            for j in 0..nsh {
                d_lambda[(i, j)] = -0.5
                    * (dq[i] * inputs.kq_shell[i] + dq[j] * inputs.kq_shell[j])
                    * inputs.base_lambda[(i, j)];
            }
        }
        let d_ri: Vec<f64> = (0..nsh)
            .map(|l| d_lambda[(l, l)] / (2.0 * (2.0 * inputs.shell_l[l] as f64 + 1.0)))
            .collect();
        let mixed = call(
            density,
            &reference.overlap,
            &d_gamma[0],
            &d_bocorr[0],
            &d_lambda,
            &d_ri,
        )?;
        overlap_extra.add_assign(&mixed.overlap_adjoint)?;
        // The density leg: the exchange is quadratic in P.
        if let Some(p1) = leg_density {
            let mut p_plus = density.clone();
            p_plus.add_assign(p1)?;
            let plus = call(&p_plus, &reference.overlap, gamma, bocorr, lambda, ri)?;
            let only = call(p1, &reference.overlap, gamma, bocorr, lambda, ri)?;
            let leg = exchange_polarization(&plus, &reference.adjoint, &only)?;
            overlap_extra.add_assign(&leg.overlap_adjoint)?;
            add_kernel_adjoints(&mut kernel_extra, &leg)?;
        }
        let (locals, _, _) = exchange_kernel_terms(context, &frame, &kernel_extra)?;
        absorb_gradient(&mut z, &locals);
        for (s, value) in exchange_charge_adjoint(inputs, &kernel_extra)
            .iter()
            .enumerate()
        {
            z[space.q_shell(s)] += value;
        }
    }
    if let Some(acp) = context.acp.as_ref()
        && !acp_first.is_empty()
    {
        // `Σ_r 2 w_r (P ∂_t b_r + P^(t) b_r)` as the projector adjoint.
        let nrows = acp_first.len();
        let mut adjoint = Matrix::zeros(nrows, nao);
        for r in 0..nrows {
            let w2 = 2.0 * acp.weights.as_ref().map_or(1.0, |w| w[r]);
            for mu in 0..nao {
                let mut sum = 0.0;
                for nu in 0..nao {
                    sum += density[(mu, nu)] * acp_first[r][(nu, 0)];
                    if let Some(p1) = leg_density {
                        sum += p1[(mu, nu)] * acp_base[r][nu];
                    }
                }
                adjoint[(r, mu)] = w2 * sum;
            }
        }
        let (locals, _, _, _) = acp_terms(context, &frame, Some(&adjoint))?;
        absorb_gradient(&mut z, &locals);
    }
    if overlap_extra.max_abs() > 0.0 {
        let none = Matrix::zeros(nao, nao);
        let (locals, _) = overlap_terms(context, &frame, &overlap_extra, &none, false)?;
        absorb_gradient(&mut z, &locals);
    }
    let mut y = z;
    for (i, target) in y.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (j, &wj) in w_t.iter().enumerate() {
            if wj != 0.0 {
                sum += acc.g[(i, j)] * wj;
            }
        }
        *target += sum;
    }

    // --- the pull-back: intermediates → their sources → the slots -----------
    for local in &definitions {
        for (row, gradient, _) in &local.outputs {
            let upstream = y[*row];
            if upstream == 0.0 {
                continue;
            }
            for (i, &g) in gradient.iter().enumerate() {
                if g == 0.0 {
                    continue;
                }
                for &(source, c) in local.vars[i].rows() {
                    y[source] += g * c * upstream;
                }
            }
        }
    }
    let nslot = path.parameters.len();
    let mut row: Vec<f64> = (0..nslot).map(|k| y[space.param0 + k]).collect();
    // q_EEQ → χ, and the node's own mixed (t, χ) term.
    let (mixed, pull, chi_adjoint) = eeq_row(context, &frame, &acc.adjoint, &y)?;
    let mut slot_adjoint: Vec<f64> = acc.adjoint[space.param0..space.param0 + nslot].to_vec();
    for atom in 0..space.nat {
        if let Some(index) = space.param(crate::jet::seed::PARAM_EEQBC_CHI, atom) {
            row[index - space.param0] += mixed[atom] + pull[atom];
            slot_adjoint[index - space.param0] += chi_adjoint[atom];
        }
    }
    // The log direction of a multiplicative slot: `∂²δ/∂s∂s = 1` for
    // `δ = e^s − 1`, the row's share of the path Hessian's `J_k J_kᵀ`.
    for (k, parameter) in path.parameters.iter().enumerate() {
        if parameter.multiplicative {
            row[k] += slot_adjoint[k] * path.rates[(k, 0)];
        }
    }
    // CN^H0 → the covalent-radius slots (the log direction rc·(1 + u)).
    {
        use crate::jet::seed::PARAM_CN_COVALENT_RADIUS;
        type RadiusJet = Jet<1, 1, 2>;
        let view = context.seed().view();
        let atoms = context.potential.molecule.atoms();
        let nat = space.nat;
        let rcov: Vec<f64> = atoms
            .iter()
            .enumerate()
            .map(|(i, atom)| view.cn_rcov_for_atom(atom.atomic_number, i))
            .collect::<Result<_>>()?;
        for i in 0..nat {
            for j in (i + 1)..nat {
                let (ri, rj) = (
                    space.param(PARAM_CN_COVALENT_RADIUS, i),
                    space.param(PARAM_CN_COVALENT_RADIUS, j),
                );
                if ri.is_none() && rj.is_none() {
                    continue;
                }
                let upstream = y[space.cn_h0(i)] + y[space.cn_h0(j)];
                if upstream == 0.0 {
                    continue;
                }
                let d: [f64; 3] =
                    std::array::from_fn(|axis| frame.positions[j][axis] - frame.positions[i][axis]);
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if r <= 1.0e-12 || r > crate::coordination::GXTB_ERF_CN_CUTOFF {
                    continue;
                }
                let count = crate::coordination::d4_erf_count_with_radius(
                    RadiusJet::constant(r),
                    RadiusJet::variable(rcov[i] + rcov[j], 0),
                    crate::coordination::GXTB_ERF_CN_KCN,
                    1.0,
                );
                let slope = upstream * count.gradient()[0];
                if let Some(index) = ri {
                    row[index - space.param0] += slope * rcov[i];
                }
                if let Some(index) = rj {
                    row[index - space.param0] += slope * rcov[j];
                }
            }
        }
    }
    Ok(row)
}

// ---------------------------------------------------------------------------
// The assembly
// ---------------------------------------------------------------------------

/// `∂²L/∂c_a∂c_b|_{P,W}` of the selected sectors along `path` (module docs).
///
/// # Errors
/// A cell or an open-shell context (the path route is molecular and closed
/// shell); any kernel failure.
pub(crate) fn frozen_path_hessian(
    context: &FrozenContext<'_>,
    path: &ParameterPath,
    sectors: SectorSelection<'_>,
) -> Result<Matrix> {
    let _scope = crate::profiler::profile_scope("nn.hessian.frozen_path");
    if !context.is_molecular() || context.spin.is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the frozen path Hessian of a cell or an open-shell reference".to_string(),
            stage: "NN Hessian (design §12, NN-xTB performance)".to_string(),
        });
    }
    // Every sector the functional can carry for this context is assembled
    // below except these two, which are refused rather than dropped.
    if context.solvation.is_some() || context.base_field.iter().any(|&f| f != 0.0) {
        return Err(GxtbError::NotImplemented {
            feature: "the frozen path Hessian with implicit solvation or an external field"
                .to_string(),
            stage: "NN Hessian (design §12, NN-xTB performance)".to_string(),
        });
    }
    let want = |name: &str| wanted(sectors, name);
    let mut frame = build_frame(context, path, &unit_columns(context.nat))?;
    let mut acc = Accumulator::new(frame.space.size);
    // The energy terms: positions, slots, drivers and Mulliken charges.
    if want("h0") {
        acc.absorb_all(h0_terms(context, &frame, context.density)?);
    }
    acc.absorb_all(charge_terms(context, &frame, &want)?);
    if want("charge.repulsion") {
        acc.absorb_all(repulsion_terms(context, &frame)?);
    }
    acc.absorb_all(d4_terms(context, &frame, &want)?);
    let aes = want("aes_mult") && context.aes.is_some();
    if aes {
        acc.absorb_all(aes_terms(context, &frame)?);
    }
    let acp_outer = if want("acp") {
        let (locals, outer, _, _) = acp_terms(context, &frame, None)?;
        acc.absorb_all(locals);
        Some(outer)
    } else {
        None
    };
    let aniso = want("h0_anisotropy") && context.aniso.is_some();
    if aniso {
        acc.absorb_all(aniso_terms(context, &frame, context.density)?);
        let adjoint = acc.adjoint.clone();
        let locals = field_terms(context, &frame, &adjoint)?;
        fill_intermediate_rows(&mut frame.w, &locals);
        acc.absorb_all(locals);
    }
    let exchange = if want("exchange.direct") {
        exchange_reference(context)?
    } else {
        None
    };
    let mut exchange_kernels = None;
    if let (Some(reference), Some(inputs)) = (exchange.as_ref(), context.exchange.as_ref()) {
        let charge = exchange_charge_adjoint(inputs, &reference.adjoint);
        for (s, value) in charge.iter().enumerate() {
            acc.adjoint[frame.space.q_shell(s)] += value;
        }
        let (locals, d_gamma, d_bocorr) =
            exchange_kernel_terms(context, &frame, &reference.adjoint)?;
        acc.absorb_all(locals);
        exchange_kernels = Some((d_gamma, d_bocorr));
    }
    // The AES moment blocks: the multipole adjoints' curvature and the
    // multipole rows of W.
    if aes {
        let adjoint = acc.adjoint.clone();
        let locals = moment_terms(context, &frame, &adjoint, context.density)?;
        fill_intermediate_rows(&mut frame.w, &locals);
        acc.absorb_all(locals);
    }
    // The density head: its charge potential joins the Mulliken adjoint here,
    // its curvature needs the finished Mulliken rows of W below.
    let head = context
        .potential
        .density_head
        .as_ref()
        .filter(|_| sectors.is_none_or(|names| names.contains(&"nn_density")));
    if let Some(head) = head {
        let slopes = head.evaluate(&frame.q_atom, &vec![0.0; context.nat])?;
        for (shell, &atom) in context.potential.shell_atoms.iter().enumerate() {
            acc.adjoint[frame.space.q_shell(shell)] += slopes.charge_potential[atom];
        }
    }
    // The overlap blocks: the Pulay weight and the Mulliken adjoint, and the
    // Mulliken rows of W.
    let pulay = want("overlap.pulay");
    let mut d_overlap: Option<Vec<Matrix>> = None;
    let mulliken = head.is_some() || MULLIKEN_SECTORS.iter().any(|name| want(name));
    if pulay || mulliken {
        let nao = context.nao;
        let mut adjoint_s = if pulay {
            context.weighted.scaled(-1.0)
        } else {
            Matrix::zeros(nao, nao)
        };
        if let Some(reference) = exchange.as_ref() {
            adjoint_s.add_assign(&reference.adjoint.overlap_adjoint)?;
        }
        let ao_shell = &context.potential.ao_shell;
        for mu in 0..nao {
            let beta = acc.adjoint[frame.space.q_shell(ao_shell[mu])];
            if beta == 0.0 {
                continue;
            }
            for nu in 0..nao {
                adjoint_s[(mu, nu)] -= beta * context.density[(mu, nu)];
            }
        }
        let (locals, first) = overlap_terms(
            context,
            &frame,
            &adjoint_s,
            context.density,
            exchange.is_some(),
        )?;
        fill_intermediate_rows(&mut frame.w, &locals);
        acc.absorb_all(locals);
        d_overlap = first;
    }
    let exchange_part = match (
        exchange.as_ref(),
        exchange_kernels.as_ref(),
        d_overlap.as_ref(),
    ) {
        (Some(reference), Some((d_gamma, d_bocorr)), Some(d_overlap)) => Some(exchange_outer(
            context, &frame, reference, d_overlap, d_gamma, d_bocorr,
        )?),
        _ => None,
    };
    let space = &frame.space;
    // The coordination numbers' own curvature (pair terms of G; their
    // covalent-radius slots collect adjoints for the curvature term).
    let cn_adjoint = acc.adjoint.clone();
    acc.absorb_all(coordination_terms(context, &frame, &cn_adjoint)?);
    let mut slot_adjoint: Vec<f64> =
        acc.adjoint[space.param0..space.param0 + path.parameters.len()].to_vec();
    let eeq = eeq_second_order(context, &frame, &acc.adjoint, &mut slot_adjoint)?;
    let gw = acc.g.mul(&frame.w)?;
    let mut hessian = frame.w.transpose().mul(&gw)?;
    hessian.add_assign(&eeq)?;
    hessian.add_assign(&path.curvature_term(&slot_adjoint, frame.ncols))?;
    if let Some(outer) = acp_outer {
        hessian.add_assign(&outer)?;
    }
    if let Some(outer) = exchange_part {
        hessian.add_assign(&outer)?;
    }
    if let Some(head) = head {
        let mut charges = Matrix::zeros(context.nat, frame.ncols);
        for (shell, &atom) in context.potential.shell_atoms.iter().enumerate() {
            for c in 0..frame.ncols {
                charges[(atom, c)] += frame.w[(space.q_shell(shell), c)];
            }
        }
        let still = Matrix::zeros(head.feature_count(), frame.ncols);
        hessian.add_assign(&head.closed_shell_curvature(
            &frame.q_atom,
            &charges,
            path.features.as_ref().unwrap_or(&still),
        )?)?;
    }
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::nn::bound::Parameterization;
    use crate::parameters::ParameterStore;

    fn calculator() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn tight() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options.derivative_streaming = false;
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        options
    }

    /// Every placeable slot of every path class moves, with first-order
    /// rates and dense symmetric curvatures of a deterministic pattern.
    fn synthetic_path(context: &FrozenContext<'_>, nat: usize) -> ParameterPath {
        let seed = context.seed();
        let ndof = 3 * nat;
        let mut classes: Vec<&'static str> = crate::jet::seed::SEEDED_PARAM_CLASSES.to_vec();
        classes.push("hubbard_derivs");
        let mut parameters = Vec::new();
        for (class_index, id) in classes.into_iter().enumerate() {
            let entry = crate::nn::registry::class(id).expect("class");
            let width = entry.layout.width(nat, crate::nn::model::SHELLS_PER_ATOM);
            for slot in 0..width {
                if !crate::nn::adjoint_jet::slot_is_seeded(seed, seed.shells(), entry, slot, nat) {
                    continue;
                }
                let _ = class_index;
                parameters.push(PathParameter {
                    class: entry.id,
                    slot,
                    multiplicative: entry.parameterization == Parameterization::Multiplicative,
                });
            }
        }
        let n = parameters.len();
        let mut rates = Matrix::zeros(n, ndof);
        let mut dense = Vec::with_capacity(n);
        for k in 0..n {
            let phase = 1.3 * k as f64;
            for a in 0..ndof {
                rates[(k, a)] = 0.02 * (phase + 0.9 * a as f64).sin();
            }
            let mut c = Matrix::zeros(ndof, ndof);
            for a in 0..ndof {
                for b in 0..ndof {
                    c[(a, b)] = 0.01 * (phase + 0.4 * (a + b) as f64).cos();
                }
            }
            dense.push(c);
        }
        ParameterPath {
            parameters,
            rates,
            curvature: SlotCurvature::Dense(dense),
            features: None,
        }
    }

    /// The atom-pair Route-A seeds (`nn::hessian`'s frozen loop), one
    /// Hessian per sector in `sectors`.
    fn pair_route(
        context: &FrozenContext<'_>,
        path: &ParameterPath,
        sectors: &[&str],
    ) -> Vec<Matrix> {
        type PairJet = Jet<6, 2, 28>;
        let nat = context.nat;
        let ndof = 3 * nat;
        let mut hessians = vec![Matrix::zeros(ndof, ndof); sectors.len()];
        for atom_a in 0..nat {
            for atom_b in atom_a..nat {
                let diagonal = atom_a == atom_b;
                let coordinate = |d: usize| -> Option<usize> {
                    match (d < 3, diagonal) {
                        (true, _) => Some(3 * atom_a + d),
                        (false, false) => Some(3 * atom_b + d - 3),
                        (false, true) => None,
                    }
                };
                let directions: Vec<Direction> = (0..6)
                    .map(|d| {
                        let mut tangent = vec![[0.0f64; 3]; nat];
                        if let Some(c) = coordinate(d) {
                            tangent[c / 3][c % 3] = 1.0;
                        }
                        Direction::Cartesian(tangent)
                    })
                    .collect();
                let variables: Vec<PairJet> = (0..6).map(|d| PairJet::variable(0.0, d)).collect();
                let mut increments = Vec::new();
                for (k, p) in path.parameters.iter().enumerate() {
                    let mut delta = PairJet::constant(0.0);
                    for d in 0..6 {
                        let Some(cd) = coordinate(d) else { continue };
                        delta += variables[d] * path.rates[(k, cd)];
                        for e in 0..6 {
                            let Some(ce) = coordinate(e) else { continue };
                            delta +=
                                variables[d] * variables[e] * (0.5 * path.raw_curvature(k, cd, ce));
                        }
                    }
                    let delta = if p.multiplicative {
                        delta.exp() - 1.0
                    } else {
                        delta
                    };
                    increments.push((p.class, p.slot, delta));
                }
                let geometry = context
                    .seed()
                    .seed_route_a_with_parameters::<6, 2, 28>(
                        &JetDirections::new(directions, 2).expect("dirs"),
                        &increments,
                    )
                    .expect("seed");
                let energy = context.on_seed(&geometry).expect("frozen functional");
                for (hessian, name) in hessians.iter_mut().zip(sectors) {
                    let mut total = PairJet::constant(0.0);
                    for sector in &energy.sectors {
                        if sector.name == *name {
                            total += sector.energy;
                        }
                    }
                    let span_b = if diagonal { 0..3 } else { 3..6 };
                    for x in 0..3 {
                        for y in span_b.clone() {
                            let mut alpha = [0u8; 6];
                            alpha[x] += 1;
                            alpha[y] += 1;
                            let value = total.derivative(&alpha).expect("second order");
                            let (a, b) = (coordinate(x).unwrap(), coordinate(y).unwrap());
                            hessian[(a, b)] = value;
                            hessian[(b, a)] = value;
                        }
                    }
                }
            }
        }
        hessians
    }

    fn gate(label: &str, molecule: &Molecule, sectors: &[&str]) {
        let calculator = calculator();
        let options = tight();
        let state = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("scf");
        let density = state.electronic_state.density.clone().expect("density");
        let context = FrozenContext::gather(&calculator, molecule, &options, &state, &density)
            .expect("frozen context");
        let path = synthetic_path(&context, molecule.len());
        let present: Vec<&str> = context.sector_names();
        let references = pair_route(&context, &path, sectors);
        for (&sector, reference) in sectors.iter().zip(&references) {
            if !present.contains(&sector) {
                eprintln!("[{label}] {sector}: not in this functional");
            }
            let analytic =
                frozen_path_hessian(&context, &path, Some(&[sector])).expect("path Hessian");
            let scale = reference.max_abs().max(1.0e-12);
            let mut worst = 0.0f64;
            for a in 0..reference.nrows() {
                for b in 0..reference.ncols() {
                    worst = worst.max((analytic[(a, b)] - reference[(a, b)]).abs());
                }
            }
            eprintln!(
                "[{label}] {sector}: {} slots, max|H| {scale:.3e}, worst {worst:.3e}, scaled {:.2e}",
                path.parameters.len(),
                worst / scale
            );
            assert!(
                worst <= 1.0e-10 * scale,
                "[{label}] {sector}: {worst:.3e} of {scale:.3e}"
            );
        }
    }

    /// The synthetic path's slots with one rate column along `t`.
    fn row_path(context: &FrozenContext<'_>, nat: usize) -> ParameterPath {
        let full = synthetic_path(context, nat);
        let n = full.parameters.len();
        let mut rates = Matrix::zeros(n, 1);
        for k in 0..n {
            rates[(k, 0)] = 0.03 * (0.7 * k as f64 + 0.4).sin();
        }
        ParameterPath {
            parameters: full.parameters,
            rates,
            curvature: SlotCurvature::RankOne {
                second: vec![0.0; n],
                raw: Matrix::zeros(n, 1),
            },
            features: None,
        }
    }

    fn row_direction(nat: usize) -> Vec<[f64; 3]> {
        (0..nat)
            .map(|i| {
                std::array::from_fn(|axis| 0.1 * (1.7 * i as f64 + 0.9 * axis as f64 + 0.3).cos())
            })
            .collect()
    }

    /// `∂²/∂t∂s_k` (`mixed`) or `∂/∂s_k` of the WHOLE frozen functional on
    /// Route-A seeds: variable 0 is `t`, variables 1..6 five slots.
    fn seeded_slot_derivatives(
        context: &FrozenContext<'_>,
        path: &ParameterPath,
        direction: &[[f64; 3]],
        mixed: bool,
    ) -> Vec<f64> {
        type RowJet = Jet<6, 2, 28>;
        let nat = context.nat;
        let nslot = path.parameters.len();
        let mut out = vec![0.0; nslot];
        let mut outside = std::collections::BTreeSet::new();
        for start in (0..nslot).step_by(5) {
            let chunk: Vec<usize> = (start..(start + 5).min(nslot)).collect();
            let directions: Vec<Direction> = (0..6)
                .map(|d| {
                    Direction::Cartesian(if d == 0 {
                        direction.to_vec()
                    } else {
                        vec![[0.0; 3]; nat]
                    })
                })
                .collect();
            let t = RowJet::variable(0.0, 0);
            let increments: Vec<_> = path
                .parameters
                .iter()
                .enumerate()
                .map(|(k, p)| {
                    let mut delta = t * path.rates[(k, 0)];
                    if let Some(i) = chunk.iter().position(|&c| c == k) {
                        delta += RowJet::variable(0.0, i + 1);
                    }
                    let delta = if p.multiplicative {
                        delta.exp() - 1.0
                    } else {
                        delta
                    };
                    (p.class, p.slot, delta)
                })
                .collect();
            let geometry = context
                .seed()
                .seed_route_a_with_parameters::<6, 2, 28>(
                    &JetDirections::new(directions, 2).expect("dirs"),
                    &increments,
                )
                .expect("seed");
            let energy = context.on_seed(&geometry).expect("frozen functional");
            let mut total = RowJet::constant(0.0);
            for sector in &energy.sectors {
                if !PATH_SECTORS.contains(&sector.name) {
                    outside.insert(sector.name.to_string());
                }
                total += sector.energy;
            }
            for (i, &k) in chunk.iter().enumerate() {
                let mut alpha = [0u8; 6];
                alpha[i + 1] = 1;
                if mixed {
                    alpha[0] = 1;
                }
                out[k] = total.derivative(&alpha).expect("slot derivative");
            }
        }
        assert!(
            outside.is_empty(),
            "sectors the path route does not assemble: {outside:?}"
        );
        out
    }

    fn worst_of(analytic: &[f64], reference: &[f64]) -> (f64, f64) {
        let scale = reference
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()))
            .max(1.0e-12);
        let worst = analytic
            .iter()
            .zip(reference)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        (worst, scale)
    }

    fn row_gate(label: &str, molecule: &Molecule) {
        let calculator = calculator();
        let options = tight();
        let state = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("scf");
        let density = state.electronic_state.density.clone().expect("density");
        let context = FrozenContext::gather(&calculator, molecule, &options, &state, &density)
            .expect("frozen context");
        let nat = molecule.len();
        let path = row_path(&context, nat);
        let direction = row_direction(nat);
        let started = std::time::Instant::now();
        let row = frozen_path_row(&context, &path, &direction, None).expect("path row");
        let row_seconds = started.elapsed().as_secs_f64();
        let reference = seeded_slot_derivatives(&context, &path, &direction, true);
        let (worst, scale) = worst_of(&row, &reference);
        eprintln!(
            "[{label}] frozen row: {} slots, max|μ| {scale:.3e}, worst {worst:.3e}, scaled {:.2e}, \
             {row_seconds:.3} s",
            path.parameters.len(),
            worst / scale
        );
        // The legs `Tr(P¹F^(s_k)) − Tr(W¹S^(s_k))`: a Richardson central
        // difference of `∂L/∂s_k` over `(P + εP¹, W + εW¹)`.
        let nao = density.nrows();
        let pattern = |phase: f64| {
            let mut m = Matrix::zeros(nao, nao);
            for i in 0..nao {
                for j in 0..=i {
                    let v = 0.01 * (phase + 0.7 * i as f64 + 1.1 * j as f64).sin();
                    m[(i, j)] = v;
                    m[(j, i)] = v;
                }
            }
            m
        };
        let (p1, w1) = (pattern(0.2), pattern(1.9));
        let legs = DensityLegs {
            density: &p1,
            weighted: &w1,
        };
        let with_legs =
            frozen_path_row(&context, &path, &direction, Some(legs)).expect("path row with legs");
        let leg: Vec<f64> = with_legs.iter().zip(&row).map(|(a, b)| a - b).collect();
        let weighted = crate::hessian::hessian_energy_weighted_density(&state.electronic_state)
            .expect("W")
            .expect("W");
        let at = |eps: f64| -> Vec<f64> {
            let mut p = density.clone();
            p.add_scaled_assign(&p1, eps).expect("P");
            let mut w = weighted.clone();
            w.add_scaled_assign(&w1, eps).expect("W");
            let shifted =
                FrozenContext::gather_with_weighted(&calculator, molecule, &options, &state, &p, w)
                    .expect("shifted context");
            seeded_slot_derivatives(&shifted, &path, &direction, false)
        };
        let central = |eps: f64| -> Vec<f64> {
            at(eps)
                .iter()
                .zip(at(-eps))
                .map(|(a, b)| (a - b) / (2.0 * eps))
                .collect()
        };
        let (coarse, fine) = (central(1.0e-3), central(5.0e-4));
        let leg_reference: Vec<f64> = fine
            .iter()
            .zip(&coarse)
            .map(|(f, c)| (4.0 * f - c) / 3.0)
            .collect();
        let (leg_worst, leg_scale) = worst_of(&leg, &leg_reference);
        eprintln!(
            "[{label}] legs: max|leg| {leg_scale:.3e}, worst {leg_worst:.3e}, scaled {:.2e}",
            leg_worst / leg_scale
        );
        let started = std::time::Instant::now();
        let columns = frozen_path_hessian(&context, &synthetic_path(&context, nat), None)
            .expect("path Hessian");
        eprintln!(
            "[{label}] timing: row {row_seconds:.3} s, full 3N x 3N path Hessian {:.3} s ({} columns)",
            started.elapsed().as_secs_f64(),
            columns.ncols()
        );
        assert!(
            worst <= 1.0e-10 * scale,
            "[{label}] frozen row: {worst:.3e} of {scale:.3e}"
        );
        assert!(
            leg_worst <= 1.0e-8 * leg_scale,
            "[{label}] legs: {leg_worst:.3e} of {leg_scale:.3e}"
        );
    }

    /// The row IS the whole functional's `∂²/∂t∂s_k` (exact Jets), and its
    /// legs ARE the `(P, W)` derivative of `∂L/∂s_k` (Richardson). Bars, set
    /// before the run: 1e-10 of max|μ| (the column gate's bar); 1e-8 of
    /// max|leg| (the difference's `O(ε⁴)` and rounding).
    #[test]
    fn the_path_row_is_the_seeded_mixed_derivative() {
        let from =
            |path: &str| Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect(path);
        row_gate("water", &from("data/water.xyz"));
        row_gate("ethane", &from("validation/oracle/parity_cases/ethane.xyz"));
        row_gate(
            "cisplatin",
            &from("validation/oracle/parity_cases/cisplatin.xyz"),
        );
    }

    /// The path route IS the atom-pair route, sector by sector: every slot
    /// of every path class moves with dense curvatures. Bar, set before the
    /// run: 1e-10 of the sector's largest entry.
    #[test]
    fn the_path_route_is_the_pair_route_sector_by_sector() {
        let from =
            |path: &str| Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect(path);
        let sectors = PATH_SECTORS;
        gate("water", &from("data/water.xyz"), sectors);
        gate(
            "ethane",
            &from("validation/oracle/parity_cases/ethane.xyz"),
            sectors,
        );
        gate(
            "cisplatin",
            &from("validation/oracle/parity_cases/cisplatin.xyz"),
            sectors,
        );
    }
}
