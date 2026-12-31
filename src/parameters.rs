// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

mod embedded;
pub use embedded::ParameterSource;
use std::path::{Path, PathBuf};

use crate::error::{GxtbError, Result};
use crate::formula::{D4RevParameters, D4SRevParameters, MultipoleDamping};

pub const G_XTB_MAX_SHELLS: usize = 4;
const H0_DIATOMIC_CHANNELS: usize = 3;
pub const QVSZP_MAX_PRIMITIVES: usize = 12;

#[derive(Clone, Debug, PartialEq)]
pub enum ParameterArray {
    Float64(Vec<f64>),
    Int32(Vec<i32>),
}

impl ParameterArray {
    pub fn len(&self) -> usize {
        match self {
            Self::Float64(values) => values.len(),
            Self::Int32(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, Default)]
pub struct ParameterStore {
    arrays: Arc<BTreeMap<String, ParameterArray>>,
}

impl ParameterStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn has_same_arrays(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.arrays, &other.arrays) || self.arrays == other.arrays
    }

    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            Self::from_tsv_dir(path)
        } else {
            Self::from_tsv_file(path)
        }
    }

    pub fn from_tsv_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)?;
        Self::from_tsv_str(&text).map_err(|e| parameter_file_error(path, e))
    }

    pub fn from_tsv_dir(path: impl AsRef<Path>) -> Result<Self> {
        let mut files = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("tsv") {
                files.push(path);
            }
        }
        files.sort();
        Self::from_tsv_files(files)
    }

    pub fn from_tsv_files(files: impl IntoIterator<Item = PathBuf>) -> Result<Self> {
        use rayon::prelude::*;
        let files: Vec<PathBuf> = files.into_iter().collect();
        // Read + parse each file in parallel (the parameter set is several MB
        // of TSV and parse-bound); per-file builders are merged in FILE ORDER,
        // so indexed entries override exactly as the sequential loader did.
        let parsed = files
            .par_iter()
            .map(|path| -> Result<BTreeMap<String, ArrayBuilder>> {
                let text = fs::read_to_string(path)?;
                let mut builders = BTreeMap::new();
                load_tsv_str_into_builders(&text, &mut builders)
                    .map_err(|e| parameter_file_error(path, e))?;
                Ok(builders)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut builders: BTreeMap<String, ArrayBuilder> = BTreeMap::new();
        for file_builders in parsed {
            for (symbol, builder) in file_builders {
                match builders.entry(symbol) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(builder);
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        slot.get_mut().merge(builder)?;
                    }
                }
            }
        }
        Self::from_builders(builders)
    }

    pub fn from_tsv_str(text: &str) -> Result<Self> {
        let mut builders: BTreeMap<String, ArrayBuilder> = BTreeMap::new();
        load_tsv_str_into_builders(text, &mut builders)?;
        Self::from_builders(builders)
    }

    fn from_builders(builders: BTreeMap<String, ArrayBuilder>) -> Result<Self> {
        let mut arrays = BTreeMap::new();
        for (symbol, builder) in builders {
            arrays.insert(symbol, builder.finish()?);
        }

        Ok(Self { arrays: Arc::new(arrays) })
    }

    pub fn insert_float_array(&mut self, name: impl Into<String>, values: Vec<f64>) {
        Arc::make_mut(&mut self.arrays)
            .insert(name.into(), ParameterArray::Float64(values));
    }

    pub fn insert_int_array(&mut self, name: impl Into<String>, values: Vec<i32>) {
        Arc::make_mut(&mut self.arrays)
            .insert(name.into(), ParameterArray::Int32(values));
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.arrays.keys().map(String::as_str)
    }

    pub fn gxtb(&self) -> GxtbParameterView<'_> {
        GxtbParameterView {
            store: self,
            shifts: crate::nn::ShiftView::none(),
        }
    }

    /// A view whose per-atom accessors apply NN-xTB parameter shifts.
    ///
    /// Only the `*_for_atom` accessors consult the shifts; the element- and
    /// shell-indexed ones cannot, because a per-element slot has nowhere to put
    /// two different carbons. That asymmetry is deliberate and is what
    /// [`crate::nn`]'s injection-coverage test checks: a shiftable class read
    /// through a non-atom accessor is a class the model silently does not
    /// affect.
    pub fn gxtb_with_shifts<'a>(
        &'a self,
        shifts: crate::nn::ShiftView<'a>,
    ) -> GxtbParameterView<'a> {
        GxtbParameterView {
            store: self,
            shifts,
        }
    }

    pub fn get(&self, name: &str) -> Result<&ParameterArray> {
        let resolved = self.resolve_name(name)?;
        self.arrays
            .get(resolved)
            .ok_or_else(|| GxtbError::MissingParameter(name.to_string()))
    }

    pub fn get_optional(&self, name: &str) -> Option<&ParameterArray> {
        self.resolve_name(name)
            .ok()
            .and_then(|resolved| self.arrays.get(resolved))
    }

    pub fn float_array(&self, name: &str) -> Result<&[f64]> {
        match self.get(name)? {
            ParameterArray::Float64(values) => Ok(values),
            ParameterArray::Int32(_) => Err(GxtbError::InvalidInput(format!(
                "parameter '{name}' is not a float64 array"
            ))),
        }
    }

    pub fn int_array(&self, name: &str) -> Result<&[i32]> {
        match self.get(name)? {
            ParameterArray::Int32(values) => Ok(values),
            ParameterArray::Float64(_) => Err(GxtbError::InvalidInput(format!(
                "parameter '{name}' is not an int32 array"
            ))),
        }
    }

    pub fn float_at(&self, name: &str, index0: usize) -> Result<f64> {
        let values = self.float_array(name)?;
        values
            .get(index0)
            .copied()
            .ok_or_else(|| GxtbError::InvalidInput(format!("{name}[{index0}] is out of range")))
    }

    /// Overwrite one float entry (parameter fitting / `--set-param` overrides).
    /// The name goes through the same alias resolution as the readers.
    pub fn set_float_at(&mut self, name: &str, index0: usize, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "parameter override {name}[{index0}] must be finite, got {value}"
            )));
        }
        let resolved = self.resolve_name(name)?.to_string();
        match Arc::make_mut(&mut self.arrays).get_mut(&resolved) {
            Some(ParameterArray::Float64(values)) => {
                let slot = values.get_mut(index0).ok_or_else(|| {
                    GxtbError::InvalidInput(format!("{name}[{index0}] is out of range"))
                })?;
                *slot = value;
                Ok(())
            }
            Some(ParameterArray::Int32(_)) => Err(GxtbError::InvalidInput(format!(
                "parameter '{name}' is not a float64 array"
            ))),
            None => Err(GxtbError::MissingParameter(name.to_string())),
        }
    }

    /// Names of every stored array (parameter-fitting enumeration).
    pub fn array_names(&self) -> impl Iterator<Item = &str> {
        self.arrays.keys().map(String::as_str)
    }

    pub fn int_at(&self, name: &str, index0: usize) -> Result<i32> {
        let values = self.int_array(name)?;
        values
            .get(index0)
            .copied()
            .ok_or_else(|| GxtbError::InvalidInput(format!("{name}[{index0}] is out of range")))
    }

    pub fn float_element(&self, name: &str, atomic_number: u8) -> Result<f64> {
        let index0 = element_index(atomic_number)?;
        self.float_at(name, index0)
    }

    pub fn int_element(&self, name: &str, atomic_number: u8) -> Result<i32> {
        let index0 = element_index(atomic_number)?;
        self.int_at(name, index0)
    }

    pub(crate) fn resolve_name(&self, requested: &str) -> Result<&str> {
        if self.arrays.contains_key(requested) {
            return Ok(self.arrays.get_key_value(requested).unwrap().0.as_str());
        }

        let requested_trimmed = requested.trim_end_matches('_');
        let mut matches = Vec::new();
        for name in self.arrays.keys() {
            if alias(name) == requested_trimmed
                || name.trim_end_matches('_') == requested_trimmed
                || name.ends_with(&format!("_mp_{requested_trimmed}_"))
            {
                matches.push(name.clone());
            }
        }

        match matches.len() {
            0 => Err(GxtbError::MissingParameter(requested.to_string())),
            1 => Ok(self.arrays.get_key_value(&matches[0]).unwrap().0.as_str()),
            _ => Err(GxtbError::AmbiguousParameter {
                requested: requested.to_string(),
                matches,
            }),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GxtbParameterView<'a> {
    store: &'a ParameterStore,
    /// NN-xTB per-atom shifts. `ShiftView::none()` — the default from
    /// [`ParameterStore::gxtb`] — resolves every lookup to the baseline f64
    /// untouched, so the ordinary path is bit-identical.
    shifts: crate::nn::ShiftView<'a>,
}

impl<'a> GxtbParameterView<'a> {
    pub fn store(&self) -> &'a ParameterStore {
        self.store
    }

    /// Whether an NN model is installed on this view.
    pub fn has_nn_shifts(&self) -> bool {
        self.shifts.is_active()
    }

    /// Apply a per-atom class's shift to a baseline value.
    ///
    /// The lookup is by class id rather than by array name so that the registry
    /// stays the single place where "which array does this class shift" is
    /// answered.
    fn shift_atom(&self, class_id: &str, baseline: f64, atom: usize) -> f64 {
        match crate::nn::class(class_id) {
            Ok(entry) => self.shifts.atom(entry, baseline, atom),
            Err(_) => baseline,
        }
    }

    /// Apply a per-(atom, shell) class's shift.
    fn shift_atom_shell(&self, class_id: &str, baseline: f64, atom: usize, shell: usize) -> f64 {
        match crate::nn::class(class_id) {
            Ok(entry) => self.shifts.atom_shell(entry, baseline, atom, shell),
            Err(_) => baseline,
        }
    }

    /// Apply slot `index` of a GLOBAL class's shift (one value per structure).
    fn shift_global(&self, class_id: &str, baseline: f64, index: usize) -> f64 {
        match crate::nn::class(class_id) {
            Ok(entry) => self.shifts.global(entry, baseline, index),
            Err(_) => baseline,
        }
    }

    /// The H0 shell-pair (Wolfsberg) factor `pg_h0_kshell[shell0]` with the
    /// global `h0_kshell` shift — what [`Self::h0_shell_for_atom`] hands the
    /// H0 builders. Bit-identical to the table entry with no model installed.
    pub fn h0_kshell(&self, shell0: usize) -> Result<f64> {
        let baseline = self.global_shell_f64("pg_h0_kshell", shell0)?;
        Ok(self.shift_global("h0_kshell", baseline, shell0))
    }

    /// The third-order shell factor `pg_tb3_kshell[shell0]` with the global
    /// `tb3_kshell` shift: `γ3_s = Γ_A · k_{shell0(s)}` reads this, and so does
    /// every derivative of `γ3` with respect to `Γ_A`.
    pub fn tb3_kshell(&self, shell0: usize) -> Result<f64> {
        let baseline = self.global_shell_f64("pg_tb3_kshell", shell0)?;
        Ok(self.shift_global("tb3_kshell", baseline, shell0))
    }

    pub fn element_f64(&self, name: &str, atomic_number: u8) -> Result<f64> {
        self.store.float_element(name, atomic_number)
    }

    pub fn element_i32(&self, name: &str, atomic_number: u8) -> Result<i32> {
        self.store.int_element(name, atomic_number)
    }

    pub fn shell_f64(&self, name: &str, atomic_number: u8, shell0: usize) -> Result<f64> {
        self.store
            .float_at(name, shell_index(atomic_number, shell0)?)
    }

    pub fn shell_i32(&self, name: &str, atomic_number: u8, shell0: usize) -> Result<i32> {
        self.store.int_at(name, shell_index(atomic_number, shell0)?)
    }

    pub fn global_shell_f64(&self, name: &str, shell0: usize) -> Result<f64> {
        if shell0 >= G_XTB_MAX_SHELLS {
            return Err(GxtbError::InvalidInput(format!(
                "shell index {shell0} is outside 0..{}",
                G_XTB_MAX_SHELLS - 1
            )));
        }
        self.store.float_at(name, shell0)
    }

    pub fn nshell(&self, atomic_number: u8) -> Result<usize> {
        let value = self.element_i32("pa_nshell", atomic_number)?;
        usize::try_from(value).map_err(|_| {
            GxtbError::InvalidInput(format!(
                "pa_nshell for Z={atomic_number} is negative: {value}"
            ))
        })
    }

    pub fn increment(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("pa_increment", atomic_number)
    }

    pub fn cn_rcov(&self, atomic_number: u8) -> Result<f64> {
        let base = self.element_f64("pa_cn_rcov", atomic_number)?;
        // DIAG_CN_RCOV_SCALE: test-only multiplier on the CN covalent radius for
        // heavy elements (Z>=37), to probe whether a too-small rcov is breaking
        // the coordination number (and hence the q-vSZP contraction) for d/f.
        if atomic_number >= 37
            && let Some(s) = crate::diagnostics::env_value("DIAG_CN_RCOV_SCALE")
            && let Ok(f) = s.parse::<f64>()
        {
            return Ok(base * f);
        }
        Ok(base)
    }

    /// EEQ-BC element-wise average coordination number (the `CNavg_A`
    /// reference used by the ACP coefficient CN-dependence, Eq 23).
    pub fn eeqbc_avg_cn(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_avg_cn", atomic_number)
    }

    pub fn rvdw_scale(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("pa_rvdw_scale", atomic_number)
    }

    pub fn qvszp_scaling(&self, atomic_number: u8) -> Result<QvszpScaling> {
        let mut exp_scale = [0.0; G_XTB_MAX_SHELLS];
        for (shell0, value) in exp_scale.iter_mut().enumerate() {
            *value = self.shell_f64("ps_h0_qvszp_exp_scal", atomic_number, shell0)?;
        }
        Ok(QvszpScaling {
            exp_scale,
            k0: self.element_f64("pa_h0_qvszp_k0_scal", atomic_number)?,
            k2: self.element_f64("pa_h0_qvszp_k2_scal", atomic_number)?,
            k3: self.element_f64("pa_h0_qvszp_k3_scal", atomic_number)?,
        })
    }

    pub fn acp_projector(&self, atomic_number: u8, projector0: usize) -> Result<AcpProjector> {
        Ok(AcpProjector {
            angular_momentum: self.shell_i32("pa_l_acp", atomic_number, projector0)?,
            exponent: self.shell_f64("ps_acp_exp", atomic_number, projector0)?,
            level: self.shell_f64("ps_acp_level", atomic_number, projector0)?,
        })
    }

    pub fn h0_shell(&self, atomic_number: u8, shell0: usize) -> Result<H0ShellParameters> {
        Ok(H0ShellParameters {
            selfenergy: self.shell_f64("ps_h0_selfenergy", atomic_number, shell0)?,
            cn_shift: self.shell_f64("ps_h0_selfenergy_cn", atomic_number, shell0)?,
            kshell: self.global_shell_f64("pg_h0_kshell", shell0)?,
            shpoly2_element: self.element_f64("pa_h0_shpoly2", atomic_number)?,
            shpoly2_shell: self.global_shell_f64("pg_h0_shpoly2", shell0)?,
        })
    }

    // --- NN-xTB per-atom accessors -------------------------------------
    //
    // Each is the element-indexed accessor above with a shift applied for the
    // atom in question. With no model installed the shift resolves to the
    // baseline f64 UNTOUCHED, so these are bit-identical to their element-wise
    // counterparts on the default path — which is what lets the call sites be
    // converted unconditionally instead of branching.

    /// [`Self::h0_shell`] with the `h0_selfenergy` and `h0_selfenergy_cn`
    /// shifts for `atom` and the GLOBAL `h0_kshell` shift of the shell-pair
    /// factor.
    pub fn h0_shell_for_atom(
        &self,
        atomic_number: u8,
        shell0: usize,
        atom: usize,
    ) -> Result<H0ShellParameters> {
        let mut parameters = self.h0_shell(atomic_number, shell0)?;
        parameters.selfenergy =
            self.shift_atom_shell("h0_selfenergy", parameters.selfenergy, atom, shell0);
        parameters.cn_shift =
            self.shift_atom_shell("h0_selfenergy_cn", parameters.cn_shift, atom, shell0);
        parameters.kshell = self.shift_global("h0_kshell", parameters.kshell, shell0);
        Ok(parameters)
    }

    /// The atomic Hubbard parameter with its shift.
    pub fn hubbard_parameter_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.element_f64("pa_hubbard_parameter", atomic_number)?;
        Ok(self.shift_atom("hubbard", baseline, atom))
    }

    /// The per-shell Hubbard scale with its shift.
    pub fn shell_hubbard_for_atom(
        &self,
        atomic_number: u8,
        shell0: usize,
        atom: usize,
    ) -> Result<f64> {
        let baseline = self.shell_f64("ps_tb2_shell_hubbard", atomic_number, shell0)?;
        Ok(self.shift_atom_shell("shell_hubbard", baseline, atom, shell0))
    }

    /// [`Self::shell_hardness`] with both Hubbard shifts.
    pub fn shell_hardness_for_atom(
        &self,
        atomic_number: u8,
        shell0: usize,
        cn: f64,
        atom: usize,
    ) -> Result<f64> {
        let base = self.hubbard_parameter_for_atom(atomic_number, atom)?
            * self.shell_hubbard_for_atom(atomic_number, shell0, atom)?;
        let scale = self.element_f64("pa_tb2_hubbard_cn", atomic_number)?;
        Ok(base * (1.0 + scale * sqrt_coordination_shift(cn)?))
    }

    /// [`Self::shell_hardness_cn_derivative`] with both Hubbard shifts.
    pub fn shell_hardness_cn_derivative_for_atom(
        &self,
        atomic_number: u8,
        shell0: usize,
        cn: f64,
        atom: usize,
    ) -> Result<f64> {
        let base = self.hubbard_parameter_for_atom(atomic_number, atom)?
            * self.shell_hubbard_for_atom(atomic_number, shell0, atom)?;
        let scale = self.element_f64("pa_tb2_hubbard_cn", atomic_number)?;
        Ok(base * scale * sqrt_coordination_shift_derivative(cn)?)
    }

    /// [`Self::hubbard_deriv`] with the per-atom `hubbard_derivs` shift and the
    /// GLOBAL `tb3_kshell` shift.
    pub fn hubbard_deriv_for_atom(
        &self,
        atomic_number: u8,
        shell0: usize,
        atom: usize,
    ) -> Result<f64> {
        Ok(self.hubbard_derivs_atom(atomic_number, atom)? * self.tb3_kshell(shell0)?)
    }

    /// The atomic third-order factor `Γ_A = pa_tb3_hubbard_derivs(Z_A)` with
    /// its per-atom shift — the `Γ_A` of `γ3_s = Γ_A · k_{shell0(s)}`.
    pub fn hubbard_derivs_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.element_f64("pa_tb3_hubbard_derivs", atomic_number)?;
        Ok(self.shift_atom("hubbard_derivs", baseline, atom))
    }

    /// [`Self::shell_hardness_exchange`] with the Hubbard shift.
    pub fn shell_hardness_exchange_for_atom(
        &self,
        atomic_number: u8,
        shell0: usize,
        atom: usize,
    ) -> Result<f64> {
        let shell = self.shell_f64("ps_fock_shell_hubbard", atomic_number, shell0)?;
        if crate::diagnostics::flag("DIAG_MFX_U_DIRECT") {
            return Ok(shell);
        }
        Ok(self.hubbard_parameter_for_atom(atomic_number, atom)? * shell)
    }

    /// [`Self::increment`] with its shift.
    pub fn increment_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.increment(atomic_number)?;
        Ok(self.shift_atom("increment", baseline, atom))
    }

    /// [`Self::fock_cscale`] with its shift.
    pub fn fock_cscale_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.fock_cscale(atomic_number)?;
        Ok(self.shift_atom("fock_cscale", baseline, atom))
    }

    /// [`Self::aes_dip_scale`] with its shift.
    pub fn aes_dip_scale_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.aes_dip_scale(atomic_number)?;
        Ok(self.shift_atom("aes_dipole_scale", baseline, atom))
    }

    /// [`Self::spin_scale`] with its shift.
    pub fn spin_scale_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.spin_scale(atomic_number)?;
        Ok(self.shift_atom("spin_scale", baseline, atom))
    }

    /// The repulsion exponent with its shift.
    pub fn repulsion_alpha_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.element_f64("pa_rep_alpha", atomic_number)?;
        Ok(self.shift_atom("repulsion_alpha", baseline, atom))
    }

    /// The repulsion effective charge with its shift.
    pub fn repulsion_zeff_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.element_f64("pa_rep_zeff", atomic_number)?;
        Ok(self.shift_atom("repulsion_zeff", baseline, atom))
    }

    // --- mechanism B/C accessors ---------------------------------------
    //
    // These parameters shape the BASIS or an integral operator, so shifting
    // them changes S/scaled-S/H0 or the projector integrals themselves.
    // Injection is still just a per-atom lookup; the derivative subtleties
    // live entirely on the TRAINING side, where these classes are restricted
    // to the full-SCF finite difference (see `nn::adjoint`).

    /// The EEQ-BC electronegativity with its shift.
    pub fn eeqbc_chi_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.eeqbc_chi(atomic_number)?;
        Ok(self.shift_atom("eeqbc_chi", baseline, atom))
    }

    /// The general-CN covalent radius with its shift.
    pub fn cn_rcov_for_atom(&self, atomic_number: u8, atom: usize) -> Result<f64> {
        let baseline = self.cn_rcov(atomic_number)?;
        Ok(self.shift_atom("cn_covalent_radius", baseline, atom))
    }

    /// The H0-basis q-vSZP exponent scale for one shell, with its shift.
    pub fn qvszp_exp_scale_for_atom(
        &self,
        atomic_number: u8,
        shell0: usize,
        atom: usize,
    ) -> Result<f64> {
        let baseline = self.shell_f64("ps_h0_qvszp_exp_scal", atomic_number, shell0)?;
        Ok(self.shift_atom_shell("qvszp_exponent_scale", baseline, atom, shell0))
    }

    /// [`Self::acp_projector`] with the Gaussian-exponent shift for `atom`.
    ///
    /// Only the EXPONENT shifts; the angular momentum is an integer table and
    /// the level is a linear weight that stays element-wise.
    pub fn acp_projector_for_atom(
        &self,
        atomic_number: u8,
        projector0: usize,
        atom: usize,
    ) -> Result<AcpProjector> {
        let mut projector = self.acp_projector(atomic_number, projector0)?;
        projector.exponent = self.shift_atom_shell(
            "acp_projector_exponent",
            projector.exponent,
            atom,
            projector0,
        );
        Ok(projector)
    }

    pub fn h0_dipole_scale(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("pa_h0_dip_scale", atomic_number)
    }

    pub fn h0_diatomic_scale(&self, atomic_number: u8, angular_momentum: usize) -> Result<f64> {
        self.store.float_at(
            "ps_h0_diat_scale",
            h0_diatomic_channel_index(atomic_number, angular_momentum.min(2))?,
        )
    }

    /// Hamiltonian-only diatomic scale for the g-xTB H0 model.
    ///
    /// `ps_h0_diat_scale` is a three-channel element table, indexed by
    /// `(Z - 1) * 3 + min(l, 2)`.  The overlap path reads the same table via
    /// `h0_diatomic_scale`; the Hamiltonian pair prefactor uses sigma only.
    pub fn h0_hamiltonian_diatomic_scale(
        &self,
        atomic_number: u8,
        angular_momentum: usize,
    ) -> Result<f64> {
        // The atom-pair prefactor scale in H_EHT is per-ATOM (the sigma/l=0
        // channel); the per-shell sigma/pi/delta scaling already lives entirely
        // in the diatomic-frame scaled overlap S~sc.  Using the shell's own l to
        // pick the channel double-counts the pi-scaling and made the p-shell
        // off-diagonals ~6% too deep (reference cross-check on water).
        //
        // SI Eq. 64 has NO extra prefactor beyond the kdiat already in S~sc; this
        // sigma prefactor is a calibration the reference implementation's params depend on for s/p
        // AND the d-block (verified: removing it for l>=2 leaves ferrocene's Fe-Cp
        // d-manifold non-converging — the d params were fit to the double-scaling).
        // SI Eq. 38 makes ONLY f-orbitals unscaled, so the f-shell (l>=3) takes NO
        // extra prefactor (fixes UF6 f over-covalency without breaking the d-block).
        // DIAG_H0_HAM_SCALE_DF restores the legacy f prefactor.
        let df_threshold: usize = crate::diagnostics::env_parse_or("DIAG_H0_HAM_SCALE_LMIN", 2);
        if angular_momentum >= df_threshold && !crate::diagnostics::env_flag("DIAG_H0_HAM_SCALE_DF")
        {
            return Ok(1.0);
        }
        let channel0 = 0;
        self.store.float_at(
            "ps_h0_diat_scale",
            h0_diatomic_channel_index(atomic_number, channel0)?,
        )
    }

    /// H0 anisotropy damping exponent for the g-xTB model.
    ///
    /// This is the scalar literal `1.5`; the bundled TSV stores it as
    /// `pa_h0_anisotropy_alpha[0]`.
    pub fn h0_anisotropy_alpha(&self) -> Result<f64> {
        self.store.float_at("pa_h0_anisotropy_alpha", 0)
    }

    /// Element radius used by the H0 anisotropy damping.
    ///
    /// There is no separate pair `r0` table; the element radius vector is built
    /// from the MCTC covalent radii with fixed scaling and H/F/Ne overrides, and
    /// those element radii are stored in the TSV.
    pub fn h0_anisotropy_radius(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("pa_h0_anisotropy_radius", atomic_number)
    }

    /// Pair `r0` reference distance for H0 anisotropy damping.
    ///
    /// The reference implementation reads the same packed vdW pair-radius path used by the AES
    /// multipole damping here (water: O-H = 2.263872, H-H = 2.182300).  The
    /// element-wise `pa_h0_anisotropy_radius` table is used by the H0
    /// shell-polynomial path, not by this anisotropy damping.
    pub fn h0_anisotropy_reference_distance(
        &self,
        atomic_number_a: u8,
        atomic_number_b: u8,
    ) -> Result<f64> {
        self.aes_multipole_pair_radius(atomic_number_a, atomic_number_b)
    }

    /// Pair dipole scale used by the H0 anisotropy.
    ///
    /// The pair matrix is the arithmetic average of `pa_h0_dip_scale(Z_A)` and
    /// `pa_h0_dip_scale(Z_B)`.
    pub fn h0_anisotropy_dipole_scale_pair(
        &self,
        atomic_number_a: u8,
        atomic_number_b: u8,
    ) -> Result<f64> {
        Ok(0.5
            * (self.h0_dipole_scale(atomic_number_a)? + self.h0_dipole_scale(atomic_number_b)?))
    }

    pub fn reference_occ(&self, atomic_number: u8, shell0: usize) -> Result<f64> {
        self.shell_f64("ps_reference_occ", atomic_number, shell0)
    }

    pub fn reference_shell_charge(&self, atomic_number: u8, shell0: usize) -> Result<f64> {
        // The g-xTB reference shell charge subtracts the effective shell charge
        // from the tabulated reference occupation: ps_reference_occ -
        // ps_tb1_zeffsh.  The first-order offsite kernel applies its own
        // coupling sign when this reference delta is used.
        Ok(self.shell_f64("ps_reference_occ", atomic_number, shell0)?
            - self.shell_f64("ps_tb1_zeffsh", atomic_number, shell0)?)
    }

    pub fn shell_ipea_raw(&self, atomic_number: u8, shell0: usize) -> Result<f64> {
        self.shell_f64("ps_tb1_ipea", atomic_number, shell0)
    }

    pub fn shell_ipea(&self, atomic_number: u8, shell0: usize, cn: f64) -> Result<f64> {
        let base = self.shell_ipea_raw(atomic_number, shell0)?;
        let slope = self.element_f64("pa_tb1_ipea_cn", atomic_number)?;
        Ok(base * (1.0 + slope * first_order_coordination_shift(cn)?))
    }

    pub fn shell_ipea_cn_derivative(
        &self,
        atomic_number: u8,
        shell0: usize,
        cn: f64,
    ) -> Result<f64> {
        let base = self.shell_ipea_raw(atomic_number, shell0)?;
        let slope = self.element_f64("pa_tb1_ipea_cn", atomic_number)?;
        Ok(base * slope * first_order_coordination_shift_derivative(cn)?)
    }

    /// Analytic SECOND derivative `d2(shell_ipea)/dCN2` of the CN-dependent
    /// IPEA level (default `first_order` sqrt form). Closed form (replaces the
    /// former CN central difference in the frozen-density Hessian): valid for
    /// any physical `cn >= 0` and never steps outside the sqrt domain.
    pub fn shell_ipea_cn_second_derivative(
        &self,
        atomic_number: u8,
        shell0: usize,
        cn: f64,
    ) -> Result<f64> {
        let base = self.shell_ipea_raw(atomic_number, shell0)?;
        let slope = self.element_f64("pa_tb1_ipea_cn", atomic_number)?;
        Ok(base * slope * first_order_coordination_shift_second_derivative(cn)?)
    }

    pub fn shell_ipea_legacy_cn(&self, atomic_number: u8, shell0: usize, cn: f64) -> Result<f64> {
        let base = self.shell_ipea_raw(atomic_number, shell0)?;
        let slope = self.element_f64("pa_tb1_ipea_cn", atomic_number)?;
        Ok(base * (1.0 + slope * sqrt_coordination_shift(cn)?))
    }

    pub fn shell_ipea_legacy_cn_derivative(
        &self,
        atomic_number: u8,
        shell0: usize,
        cn: f64,
    ) -> Result<f64> {
        let base = self.shell_ipea_raw(atomic_number, shell0)?;
        let slope = self.element_f64("pa_tb1_ipea_cn", atomic_number)?;
        Ok(base * slope * sqrt_coordination_shift_derivative(cn)?)
    }

    /// Analytic SECOND derivative `d2(shell_ipea)/dCN2` of the CN-dependent
    /// IPEA level (legacy `sqrt(1+cn)` form). Closed form; matches
    /// [`Self::shell_ipea_legacy_cn_derivative`]'s curvature exactly.
    pub fn shell_ipea_legacy_cn_second_derivative(
        &self,
        atomic_number: u8,
        shell0: usize,
        cn: f64,
    ) -> Result<f64> {
        let base = self.shell_ipea_raw(atomic_number, shell0)?;
        let slope = self.element_f64("pa_tb1_ipea_cn", atomic_number)?;
        Ok(base * slope * sqrt_coordination_shift_second_derivative(cn)?)
    }

    pub fn shell_hardness(&self, atomic_number: u8, shell0: usize, cn: f64) -> Result<f64> {
        let base = self.element_f64("pa_hubbard_parameter", atomic_number)?
            * self.shell_f64("ps_tb2_shell_hubbard", atomic_number, shell0)?;
        let scale = self.element_f64("pa_tb2_hubbard_cn", atomic_number)?;
        Ok(base * (1.0 + scale * sqrt_coordination_shift(cn)?))
    }

    pub fn shell_hardness_cn_derivative(
        &self,
        atomic_number: u8,
        shell0: usize,
        cn: f64,
    ) -> Result<f64> {
        let base = self.element_f64("pa_hubbard_parameter", atomic_number)?
            * self.shell_f64("ps_tb2_shell_hubbard", atomic_number, shell0)?;
        let scale = self.element_f64("pa_tb2_hubbard_cn", atomic_number)?;
        Ok(base * scale * sqrt_coordination_shift_derivative(cn)?)
    }

    pub fn hubbard_deriv(&self, atomic_number: u8, shell0: usize) -> Result<f64> {
        Ok(self.element_f64("pa_tb3_hubbard_derivs", atomic_number)?
            * self.global_shell_f64("pg_tb3_kshell", shell0)?)
    }

    pub fn hubbard_second_deriv(&self, shell0: usize) -> Result<f64> {
        self.global_shell_f64("pg_tb4_kshell", shell0)
    }

    /// Shell-resolved fourth-order charge coefficient.
    ///
    /// `gamma4_sh = pg_tb4_scale * pg_tb4_kshell(l)`; the fourth-order energy
    /// is `E4 = sum_sh gamma4_sh * q_sh^4 / 24` over shell charges (water
    /// reference: hrd4 = [O: 0.036, 0.0414; H: 0.036]).
    pub fn fourth_order_shell_gamma(&self, angular_momentum: usize) -> Result<f64> {
        Ok(self.store.float_at("pg_tb4_scale", 0)?
            * self.global_shell_f64("pg_tb4_kshell", angular_momentum)?)
    }

    pub fn shell_hardness_exchange(&self, atomic_number: u8, shell0: usize) -> Result<f64> {
        let shell = self.shell_f64("ps_fock_shell_hubbard", atomic_number, shell0)?;
        // SI Eq 149: U_MFX_lA is ONE shell-wise param. DIAG_MFX_U_DIRECT tests using
        // ps_fock_shell_hubbard directly vs the legacy pa_hubbard * ps product.
        if crate::diagnostics::flag("DIAG_MFX_U_DIRECT") {
            return Ok(shell);
        }
        Ok(self.element_f64("pa_hubbard_parameter", atomic_number)? * shell)
    }

    pub fn exchange_averaging_exponent(&self, atomic_number: u8, shell0: usize) -> Result<f64> {
        self.shell_f64("ps_fock_avg_exp", atomic_number, shell0)
    }

    pub fn offdiagonal_exchange_scaling(&self, angular_momentum: usize) -> Result<f64> {
        self.global_shell_f64("pg_fock_offdiag_l", angular_momentum)
    }

    pub fn charge_exchange_fraction_scaling(&self, angular_momentum: usize) -> Result<f64> {
        self.global_shell_f64("pg_fock_kq", angular_momentum)
    }

    /// Element-wise exchange amplitude parameter.
    ///
    /// Reference comparison shows this vector is needed in the MFX working-overlap
    /// scaling.  It is also passed alongside `pa_fock_crad` to the exchange
    /// container used by the BOCORR path.
    pub fn fock_cscale(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("pa_fock_cscale", atomic_number)
    }

    /// Element-wise radius/width parameter for the separate exchange bond-order correction.
    ///
    /// This is not the reference distance in the MFX denominator.  The MFX
    /// `hubbard_exp_r0` path uses the scaled VDW pair-radius table instead.
    pub fn fock_crad(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("pa_fock_crad", atomic_number)
    }

    pub fn aes_dip_scale(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("pa_aes_dip_scale", atomic_number)
    }

    pub fn aes_multipole_damping(&self) -> Result<MultipoleDamping> {
        let amplitude = self.store.float_array("aes_multipole_damping_amplitude")?;
        let exponent = self.store.float_array("aes_multipole_damping_exponent")?;
        if amplitude.len() != 4 {
            return Err(GxtbError::DimensionMismatch {
                context: "g-xTB AES multipole damping amplitudes".to_string(),
                expected: "4 amplitude entries".to_string(),
                actual: format!("{} amplitude entries", amplitude.len()),
            });
        }
        if exponent.len() != 4 {
            return Err(GxtbError::DimensionMismatch {
                context: "g-xTB AES multipole damping exponents".to_string(),
                expected: "4 exponent entries".to_string(),
                actual: format!("{} exponent entries", exponent.len()),
            });
        }
        if crate::diagnostics::flag("DIAG_DUMP_DAMP") {
            eprintln!(
                "DAMP_AMP [{:.6},{:.6},{:.6},{:.6}]",
                amplitude[0], amplitude[1], amplitude[2], amplitude[3]
            );
            eprintln!(
                "DAMP_EXP [{:.6},{:.6},{:.6},{:.6}]",
                exponent[0], exponent[1], exponent[2], exponent[3]
            );
            if let Ok(r) = self.aes_multipole_pair_radius(1, 8) {
                eprintln!("DAMP_R0_OH {:.6}", r);
            }
        }
        Ok(MultipoleDamping {
            amplitude: [amplitude[0], amplitude[1], amplitude[2], amplitude[3]],
            beta: [exponent[0], exponent[1], exponent[2], exponent[3]],
        })
    }

    pub fn aes_multipole_pair_radius(&self, zi: u8, zj: u8) -> Result<f64> {
        let values = self.store.float_array("vdw_pair_radii_packed")?;
        let zi0 = element_index(zi)?;
        let zj0 = element_index(zj)?;
        let hi = zi0.max(zj0);
        let lo = zi0.min(zj0);
        let packed = hi * (hi + 1) / 2 + lo;
        let radius = values.get(packed).copied().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "vdw_pair_radii_packed missing Z={zi}, Z={zj} at packed index {packed}"
            ))
        })?;
        let scale_i = self.rvdw_scale(zi)?;
        let scale_j = self.rvdw_scale(zj)?;
        Ok(0.5 * (scale_i + scale_j) * radius)
    }

    /// Reference distance used by the exchange BOCORR damping denominator.
    ///
    /// The reference implementation passes the packed VDW pair-radius matrix into
    /// `get_gbocorr_0d` separately from the geometric `pa_fock_crad` center.
    /// Both the interatomic distance and this denominator are in bohr.
    pub fn fock_vdw_pair_reference_distance(&self, zi: u8, zj: u8) -> Result<f64> {
        Ok(self.aes_multipole_pair_radius(zi, zj)? * crate::molecule::BOHR_PER_ANGSTROM)
    }

    /// Reference distance used by the MFX `hubbard_exp_r0` damping path.
    ///
    /// Built from the same packed VDW pair-radius table and averaged
    /// `pa_rvdw_scale` as the AES damping radius, but expressed in **bohr**:
    /// the exchange kernel exponent `a = k0 + k1 * r0` consumes the pair
    /// radius on the same length scale as the interatomic distance (water
    /// O-H reference value: r0 = 4.278098).  A named accessor avoids reusing
    /// `pa_fock_crad`, which belongs to BOCORR.
    pub fn mfx_hubbard_exp_reference_distance(&self, zi: u8, zj: u8) -> Result<f64> {
        // GBIN-confirmed (debug_dumps/gbin.txt): the reference implementation's MFX off-site gamma (e.g.
        // GBIN(0,2)=O s-H = 0.0313) matches r0 in BOHR = aes_multipole_pair_radius *
        // BOHR_PER_ANGSTROM (the fock.rs reference r0(O,H)=4.278). The "shared R0_AB in
        // angstrom" reading was WRONG vs the reference implementation's reference kernel. The AES uses the
        // angstrom value in ITS own erf damping; the MFX exponent a=k0+k1*r0 consumes bohr.
        // DIAG_MFX_R0_ANGSTROM uses the raw angstrom value for A/B testing.
        let r0 = if crate::diagnostics::flag("DIAG_MFX_R0_ANGSTROM") {
            self.aes_multipole_pair_radius(zi, zj)?
        } else {
            self.fock_vdw_pair_reference_distance(zi, zj)?
        };
        if let Some(s) = crate::diagnostics::env_value("DIAG_MFX_R0_SCALE")
            && let Ok(f) = s.parse::<f64>()
        {
            return Ok(r0 * f);
        }
        Ok(r0)
    }

    pub fn validate_aes_integral_tables(&self) -> Result<()> {
        validate_int_table(self.store, "integral_multipole_lx", 252)?;
        validate_int_table(self.store, "integral_multipole_lmap", 7)?;
        validate_int_table(self.store, "integral_multipole_smap", 7)?;
        validate_int_table(self.store, "integral_multipole_sdim", 7)?;
        validate_int_table(self.store, "integral_multipole_mlao", 7)?;
        validate_int_table(self.store, "integral_multipole_msao", 7)?;
        validate_float_table(self.store, "integral_multipole_dfactorial", 8)?;
        validate_float_table(self.store, "vdw_pair_radii_packed", 5356)?;
        validate_float_table(self.store, "aes_multipole_damping_amplitude", 4)?;
        validate_float_table(self.store, "aes_multipole_damping_exponent", 4)?;
        Ok(())
    }

    pub fn exchange_globals(&self) -> Result<ExchangeGlobalParameters> {
        let globals = ExchangeGlobalParameters {
            alpha: self.store.float_at("exchange_alpha", 0)?,
            omega: self.store.float_at("exchange_omega", 0)?,
            one_minus_alpha: self.store.float_at("exchange_one_minus_alpha", 0)?,
            mfx_scalar_1: self.store.float_at("exchange_mfx_scalar_1", 0)?,
            mfx_scalar_2: self.store.float_at("exchange_mfx_scalar_2", 0)?,
            literal_3: self.store.float_at("exchange_literal_3", 0)?,
            literal_4: self.store.float_at("exchange_literal_4", 0)?,
            literal_5: self.store.float_at("exchange_literal_5", 0)?,
        };
        if (globals.alpha + globals.one_minus_alpha - 1.0).abs() > 1.0e-12 {
            return Err(GxtbError::InvalidInput(format!(
                "exchange alpha pair must sum to 1.0, got alpha={} and one_minus_alpha={}",
                globals.alpha, globals.one_minus_alpha
            )));
        }
        Ok(globals)
    }

    pub fn exchange_omega(&self) -> Result<f64> {
        self.store.float_at("exchange_omega", 0)
    }

    pub fn d4srev_parameters(&self) -> Result<D4SRevParameters> {
        let selector = self.store.int_at("d4srev_selector_default", 0)?;
        if selector != 2 {
            return Err(GxtbError::InvalidInput(format!(
                "g-xTB D4S-rev selector must be 2, got {selector}"
            )));
        }
        let scalars = self.store.float_array("d4srev_scalar_pack")?;
        if scalars.len() != 7 {
            return Err(GxtbError::DimensionMismatch {
                context: "g-xTB D4S-rev constructor scalar pack".to_string(),
                expected: "7 scalar entries".to_string(),
                actual: format!("{} scalar entries", scalars.len()),
            });
        }
        Ok(D4SRevParameters {
            selector,
            base: D4RevParameters {
                s6: self.store.float_at("d4srev_s6", 0)?,
                s8: self.store.float_at("d4srev_s8", 0)?,
                s9: self.store.float_at("d4srev_s9", 0)?,
                a1: self.store.float_at("d4srev_a1", 0)?,
                a2: self.store.float_at("d4srev_a2", 0)?,
            },
            a3: self.store.float_at("d4srev_a3", 0)?,
            a4: self.store.float_at("d4srev_a4", 0)?,
            kcn: self.store.float_at("d4srev_kcn", 0)?,
            ncoord_cutoff: self.store.float_at("d4srev_ncoord_cutoff", 0)?,
            periodic: false,
        })
    }

    pub fn d4_erf_cov_radius(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("mctc_covrad_d3", atomic_number)
    }

    pub fn d4_erf_pauling_en(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("mctc_pauling_en", atomic_number)
    }

    pub fn d4_erf_denominator_exponent(&self) -> Result<f64> {
        self.store.float_at("d4_erf_denominator_exponent", 0)
    }

    pub fn d4_erf_en_shift(&self) -> Result<f64> {
        self.store.float_at("d4_erf_en_shift", 0)
    }

    pub fn d4_erf_en_denominator(&self) -> Result<f64> {
        self.store.float_at("d4_erf_en_denominator", 0)
    }

    pub fn d4_erf_en_scale(&self) -> Result<f64> {
        self.store.float_at("d4_erf_en_scale", 0)
    }

    pub fn one_center_exchange_integral(
        &self,
        atomic_number: u8,
        angular_mu: usize,
        angular_nu: usize,
    ) -> Result<f64> {
        const ONECX_MAX_L: usize = 4;
        // 10 distinct one-center shell-pair blocks per element (s-s, s-p, s-d,
        // s-f, p-p', p-d, p-f, d-d', d-f, f-f'), 103 elements (H-Lr) = 1030 (+2
        // pad). The previous stride 12 mis-indexed every element beyond the first
        // (O read sp=0.059/pp=0 instead of the real 0.163/0.040 at idx 71/74).
        const ONECX_STRIDE: usize = 10;

        if angular_mu >= ONECX_MAX_L || angular_nu >= ONECX_MAX_L {
            return Err(GxtbError::InvalidInput(format!(
                "one-center exchange integral only supports angular momenta 0..{}; got l={angular_mu}, l={angular_nu}",
                ONECX_MAX_L - 1
            )));
        }

        let lidx = self.store.int_array("onecx_lidx")?;
        if lidx.len() != ONECX_MAX_L * ONECX_MAX_L {
            return Err(GxtbError::DimensionMismatch {
                context: "one-center exchange angular index table".to_string(),
                expected: format!("{} entries", ONECX_MAX_L * ONECX_MAX_L),
                actual: format!("{} entries", lidx.len()),
            });
        }
        let block1 = lidx[angular_mu * ONECX_MAX_L + angular_nu];
        if block1 <= 0 {
            return Err(GxtbError::InvalidInput(format!(
                "onecx_lidx for l={angular_mu}, l={angular_nu} must be positive, got {block1}"
            )));
        }
        let block0 = usize::try_from(block1 - 1).map_err(|_| {
            GxtbError::InvalidInput(format!(
                "onecx_lidx for l={angular_mu}, l={angular_nu} is out of range: {block1}"
            ))
        })?;
        if block0 >= ONECX_STRIDE {
            return Err(GxtbError::InvalidInput(format!(
                "onecx_lidx for l={angular_mu}, l={angular_nu} selects block {block1}, but stride is {ONECX_STRIDE}"
            )));
        }

        let element0 = element_index(atomic_number)?;
        let values = self.store.float_array("onecxints")?;
        let offset = element0 * ONECX_STRIDE + block0;
        values.get(offset).copied().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "onecxints missing Z={atomic_number}, l={angular_mu}, l={angular_nu} at offset {offset}"
            ))
        })
    }

    pub fn spin_scale(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("pa_wll_scale", atomic_number)
    }

    pub fn spin_coupling_value(
        &self,
        atomic_number: u8,
        angular_mu: usize,
        angular_nu: usize,
    ) -> Result<f64> {
        const SPIN_MAX_L: usize = 4;
        const SPIN_BLOCKS_PER_ELEMENT: usize = 10;

        if angular_mu >= SPIN_MAX_L || angular_nu >= SPIN_MAX_L {
            return Err(GxtbError::InvalidInput(format!(
                "spin Wll only supports angular momenta 0..{}; got l={angular_mu}, l={angular_nu}",
                SPIN_MAX_L - 1
            )));
        }

        let lidx = self.store.int_array("spin_lidx")?;
        if lidx.len() != SPIN_MAX_L * SPIN_MAX_L {
            return Err(GxtbError::DimensionMismatch {
                context: "spin Wll angular index table".to_string(),
                expected: format!("{} entries", SPIN_MAX_L * SPIN_MAX_L),
                actual: format!("{} entries", lidx.len()),
            });
        }
        let block1 = lidx[angular_mu * SPIN_MAX_L + angular_nu];
        if block1 <= 0 {
            return Err(GxtbError::InvalidInput(format!(
                "spin_lidx for l={angular_mu}, l={angular_nu} must be positive, got {block1}"
            )));
        }
        let block0 = usize::try_from(block1 - 1).map_err(|_| {
            GxtbError::InvalidInput(format!(
                "spin_lidx for l={angular_mu}, l={angular_nu} is out of range: {block1}"
            ))
        })?;
        if block0 >= SPIN_BLOCKS_PER_ELEMENT {
            return Err(GxtbError::InvalidInput(format!(
                "spin_lidx for l={angular_mu}, l={angular_nu} selects block {block1}, but stride is {SPIN_BLOCKS_PER_ELEMENT}"
            )));
        }

        let values = self.store.float_array("spin_constants_wb97mv")?;
        let offset = element_index(atomic_number)? * SPIN_BLOCKS_PER_ELEMENT + block0;
        let base = values.get(offset).copied().ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "spin_constants_wb97mv missing Z={atomic_number}, l={angular_mu}, l={angular_nu} at offset {offset}"
            ))
        })?;
        Ok(self.spin_scale(atomic_number)? * base)
    }

    /// [`Self::spin_coupling_value`] with the `spin_scale` shift for `atom`.
    pub fn spin_coupling_value_for_atom(
        &self,
        atomic_number: u8,
        angular_mu: usize,
        angular_nu: usize,
        atom: usize,
    ) -> Result<f64> {
        let baseline = self.spin_coupling_value(atomic_number, angular_mu, angular_nu)?;
        let unscaled = self.spin_scale(atomic_number)?;
        if unscaled == 0.0 {
            // The shift is multiplicative on the SCALE, so a zero baseline
            // scale leaves the coupling at zero either way; dividing to recover
            // the unscaled constant would be a division by zero.
            return Ok(baseline);
        }
        let shifted_scale = self.spin_scale_for_atom(atomic_number, atom)?;
        Ok(baseline / unscaled * shifted_scale)
    }

    pub fn validate_spin_tables(&self) -> Result<()> {
        validate_int_table(self.store, "spin_lidx", 16)?;
        validate_float_table(self.store, "spin_constants_wb97mv", 1030)?;
        validate_float_table(self.store, "pa_wll_scale", 103)?;
        Ok(())
    }

    pub fn qvszp_nshell(&self, atomic_number: u8) -> Result<usize> {
        let value = self.element_i32("nshell", atomic_number)?;
        usize::try_from(value).map_err(|_| {
            GxtbError::InvalidInput(format!(
                "q-vSZP nshell for Z={atomic_number} is negative: {value}"
            ))
        })
    }

    pub fn qvszp_n_prim(&self, atomic_number: u8, shell0: usize) -> Result<usize> {
        let value = self
            .store
            .int_at("n_prim", qvszp_shell_index(atomic_number, shell0)?)?;
        usize::try_from(value).map_err(|_| {
            GxtbError::InvalidInput(format!(
                "q-vSZP n_prim for Z={atomic_number}, shell {shell0} is negative: {value}"
            ))
        })
    }

    pub fn qvszp_ang_shell(&self, atomic_number: u8, shell0: usize) -> Result<i32> {
        self.store
            .int_at("ang_shell", qvszp_shell_index(atomic_number, shell0)?)
    }

    pub fn qvszp_principal_quantum_number(&self, atomic_number: u8, shell0: usize) -> Result<i32> {
        self.store.int_at(
            "principal_quantum_number",
            qvszp_shell_index(atomic_number, shell0)?,
        )
    }

    pub fn qvszp_exponent(
        &self,
        atomic_number: u8,
        shell0: usize,
        primitive0: usize,
    ) -> Result<f64> {
        self.store.float_at(
            "exponents",
            qvszp_primitive_index(atomic_number, shell0, primitive0)?,
        )
    }

    pub fn qvszp_coefficient(
        &self,
        atomic_number: u8,
        shell0: usize,
        primitive0: usize,
    ) -> Result<f64> {
        self.store.float_at(
            "coefficients",
            qvszp_primitive_index(atomic_number, shell0, primitive0)?,
        )
    }

    pub fn qvszp_coefficient_env(
        &self,
        atomic_number: u8,
        shell0: usize,
        primitive0: usize,
    ) -> Result<f64> {
        self.store.float_at(
            "coefficients_env",
            qvszp_primitive_index(atomic_number, shell0, primitive0)?,
        )
    }

    pub fn qvszp_p_k0(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("p_k0", atomic_number)
    }

    pub fn qvszp_p_k1(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("p_k1", atomic_number)
    }

    pub fn qvszp_p_k2(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("p_k2", atomic_number)
    }

    pub fn qvszp_p_k3(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("p_k3", atomic_number)
    }

    pub fn qvszp_cov_radius(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("qvszp_cov_radii", atomic_number)
    }

    pub fn eeqbc_cap(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_cap", atomic_number)
    }

    pub fn eeqbc_chi(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_chi", atomic_number)
    }

    pub fn eeqbc_eta(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_eta", atomic_number)
    }

    pub fn eeqbc_cov_radius(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_cov_radii", atomic_number)
    }

    pub fn eeqbc_average_cn(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_avg_cn", atomic_number)
    }

    pub fn eeqbc_kcn_chi(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_kcnchi", atomic_number)
    }

    pub fn eeqbc_kq_chi(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_kqchi", atomic_number)
    }

    pub fn eeqbc_radial_scale(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_rad", atomic_number)
    }

    pub fn eeqbc_rvdw_scale(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("eeqbc_rvdw_scale", atomic_number)
    }

    pub fn d4_r4r2(&self, atomic_number: u8) -> Result<f64> {
        self.element_f64("r4r2", atomic_number)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QvszpScaling {
    pub exp_scale: [f64; G_XTB_MAX_SHELLS],
    pub k0: f64,
    pub k2: f64,
    pub k3: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExchangeGlobalParameters {
    pub alpha: f64,
    pub omega: f64,
    pub one_minus_alpha: f64,
    pub mfx_scalar_1: f64,
    pub mfx_scalar_2: f64,
    pub literal_3: f64,
    pub literal_4: f64,
    pub literal_5: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcpProjector {
    pub angular_momentum: i32,
    pub exponent: f64,
    pub level: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H0ShellParameters {
    pub selfenergy: f64,
    pub cn_shift: f64,
    pub kshell: f64,
    pub shpoly2_element: f64,
    pub shpoly2_shell: f64,
}

fn shell_index(atomic_number: u8, shell0: usize) -> Result<usize> {
    if shell0 >= G_XTB_MAX_SHELLS {
        return Err(GxtbError::InvalidInput(format!(
            "shell index {shell0} is outside 0..{}",
            G_XTB_MAX_SHELLS - 1
        )));
    }
    Ok(element_index(atomic_number)? * G_XTB_MAX_SHELLS + shell0)
}

fn h0_diatomic_channel_index(atomic_number: u8, channel0: usize) -> Result<usize> {
    if channel0 >= H0_DIATOMIC_CHANNELS {
        return Err(GxtbError::InvalidInput(format!(
            "H0 diatomic channel index {channel0} is outside 0..{}",
            H0_DIATOMIC_CHANNELS - 1
        )));
    }
    Ok(element_index(atomic_number)? * H0_DIATOMIC_CHANNELS + channel0)
}

fn qvszp_shell_index(atomic_number: u8, shell0: usize) -> Result<usize> {
    if shell0 >= G_XTB_MAX_SHELLS {
        return Err(GxtbError::InvalidInput(format!(
            "q-vSZP shell index {shell0} is outside 0..{}",
            G_XTB_MAX_SHELLS - 1
        )));
    }
    Ok(element_index(atomic_number)? * G_XTB_MAX_SHELLS + shell0)
}

fn qvszp_primitive_index(atomic_number: u8, shell0: usize, primitive0: usize) -> Result<usize> {
    if primitive0 >= QVSZP_MAX_PRIMITIVES {
        return Err(GxtbError::InvalidInput(format!(
            "q-vSZP primitive index {primitive0} is outside 0..{}",
            QVSZP_MAX_PRIMITIVES - 1
        )));
    }
    Ok(qvszp_shell_index(atomic_number, shell0)? * QVSZP_MAX_PRIMITIVES + primitive0)
}

fn element_index(atomic_number: u8) -> Result<usize> {
    if atomic_number == 0 {
        return Err(GxtbError::InvalidInput(
            "atomic number must be one-based".to_string(),
        ));
    }
    Ok(usize::from(atomic_number) - 1)
}

const GXTB_FIRST_ORDER_CN_EPS: f64 = 1.0e-12;
const GXTB_FIRST_ORDER_CN_OFFSET: f64 = 1.0e-6;

fn first_order_coordination_shift(cn: f64) -> Result<f64> {
    let root = sqrt_first_order_coordination(cn)?;
    Ok(root - GXTB_FIRST_ORDER_CN_OFFSET)
}

fn first_order_coordination_shift_derivative(cn: f64) -> Result<f64> {
    let root = sqrt_first_order_coordination(cn)?;
    Ok(0.5 / root)
}

/// Analytic SECOND derivative of the first-order CN shift
/// `shift(cn) = sqrt(cn + eps) - offset`: `shift'' = -0.25 (cn + eps)^(-3/2)`.
/// Evaluated at `cn` directly (never at a displaced `cn`), so it stays in the
/// sqrt domain for any physical `cn >= 0` -- the basis of the fully-analytic
/// first-order onsite CN-curvature in the frozen-density Hessian.
fn first_order_coordination_shift_second_derivative(cn: f64) -> Result<f64> {
    let root = sqrt_first_order_coordination(cn)?;
    Ok(-0.25 / (root * root * root))
}

fn sqrt_first_order_coordination(cn: f64) -> Result<f64> {
    if !cn.is_finite() {
        return Err(GxtbError::InvalidInput(
            "coordination number must be finite".to_string(),
        ));
    }
    let shifted = cn + GXTB_FIRST_ORDER_CN_EPS;
    if shifted <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "coordination number {cn} is outside the first-order sqrt scaling domain"
        )));
    }
    Ok(shifted.sqrt())
}

fn sqrt_coordination_shift(cn: f64) -> Result<f64> {
    let root = sqrt_one_plus_coordination(cn)?;
    Ok(root - 1.0)
}

fn sqrt_coordination_shift_derivative(cn: f64) -> Result<f64> {
    let root = sqrt_one_plus_coordination(cn)?;
    Ok(0.5 / root)
}

/// Analytic SECOND derivative of the legacy CN shift
/// `shift(cn) = sqrt(1 + cn) - 1`: `shift'' = -0.25 (1 + cn)^(-3/2)`.
fn sqrt_coordination_shift_second_derivative(cn: f64) -> Result<f64> {
    let root = sqrt_one_plus_coordination(cn)?;
    Ok(-0.25 / (root * root * root))
}

fn sqrt_one_plus_coordination(cn: f64) -> Result<f64> {
    if !cn.is_finite() {
        return Err(GxtbError::InvalidInput(
            "coordination number must be finite".to_string(),
        ));
    }
    let shifted = 1.0 + cn;
    if shifted <= 0.0 {
        return Err(GxtbError::InvalidInput(format!(
            "coordination number {cn} is outside the sqrt scaling domain"
        )));
    }
    Ok(shifted.sqrt())
}

fn validate_int_table(store: &ParameterStore, name: &str, expected_len: usize) -> Result<()> {
    let values = store.int_array(name)?;
    if values.len() != expected_len {
        return Err(GxtbError::DimensionMismatch {
            context: format!("g-xTB AES table {name}"),
            expected: format!("{expected_len} entries"),
            actual: format!("{} entries", values.len()),
        });
    }
    Ok(())
}

fn validate_float_table(store: &ParameterStore, name: &str, expected_len: usize) -> Result<()> {
    let values = store.float_array(name)?;
    if values.len() != expected_len {
        return Err(GxtbError::DimensionMismatch {
            context: format!("g-xTB AES table {name}"),
            expected: format!("{expected_len} entries"),
            actual: format!("{} entries", values.len()),
        });
    }
    Ok(())
}

fn parameter_file_error(path: &Path, error: GxtbError) -> GxtbError {
    match error {
        GxtbError::Parse { source, line } => GxtbError::Parse {
            source: format!("{}: {source}", path.display()),
            line,
        },
        other => other,
    }
}

fn load_tsv_str_into_builders(
    text: &str,
    builders: &mut BTreeMap<String, ArrayBuilder>,
) -> Result<()> {
    for (line_index, raw_line) in text.lines().enumerate() {
        let line_no = line_index + 1;
        let line = raw_line.trim_start_matches('\u{feff}').trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with("name\t") || line.starts_with("symbol\t") {
            continue;
        }

        let fields: Vec<_> = line.split('\t').collect();
        let (name, kind, index_field, value) = match fields.len() {
            4 => (fields[0], fields[1], fields[2], fields[3]),
            len if len >= 5 => (fields[0], fields[2], fields[3], fields[4]),
            _ => {
                return Err(GxtbError::Parse {
                    source: "parameter TSV needs name, kind, index0, value".to_string(),
                    line: Some(line_no),
                });
            }
        };

        let index: usize = index_field.parse().map_err(|_| GxtbError::Parse {
            source: format!("invalid index0 '{index_field}'"),
            line: Some(line_no),
        })?;

        let key = alias(name);
        let builder = builders
            .entry(key)
            .or_insert_with(|| ArrayBuilder::new(kind));
        builder.push(name, kind, index, value, line_no)?;
    }
    Ok(())
}

fn alias(symbol: &str) -> String {
    let trimmed = symbol.trim_end_matches('_');
    if let Some((_, rest)) = trimmed.rsplit_once("_mp_") {
        return rest.to_string();
    }
    trimmed.to_string()
}

#[derive(Debug)]
struct ArrayBuilder {
    kind: String,
    float_values: BTreeMap<usize, f64>,
    int_values: BTreeMap<usize, i32>,
}

impl ArrayBuilder {
    fn new(kind: &str) -> Self {
        Self {
            kind: kind.to_string(),
            float_values: BTreeMap::new(),
            int_values: BTreeMap::new(),
        }
    }

    /// Merge another builder for the same symbol (later files override earlier
    /// entries at the same index, matching the sequential loader).
    fn merge(&mut self, other: ArrayBuilder) -> Result<()> {
        if self.kind != other.kind {
            return Err(GxtbError::Parse {
                source: format!(
                    "inconsistent kind for symbol across files: '{}' vs '{}'",
                    self.kind, other.kind
                ),
                line: None,
            });
        }
        self.float_values.extend(other.float_values);
        self.int_values.extend(other.int_values);
        Ok(())
    }

    fn push(
        &mut self,
        name: &str,
        kind: &str,
        index: usize,
        value: &str,
        line_no: usize,
    ) -> Result<()> {
        if self.kind != kind {
            return Err(GxtbError::Parse {
                source: format!(
                    "inconsistent kind for symbol: first '{}', now '{kind}'",
                    self.kind
                ),
                line: Some(line_no),
            });
        }

        match kind {
            "float64" | "real64" | "real(8)" => {
                let parsed = value.parse().map_err(|_| GxtbError::Parse {
                    source: format!("invalid float64 value '{value}'"),
                    line: Some(line_no),
                })?;
                if !f64::is_finite(parsed) {
                    return Err(GxtbError::Parse {
                        source: format!("non-finite parameter {name}[{index}] = {value}"),
                        line: Some(line_no),
                    });
                }
                self.float_values.insert(index, parsed);
            }
            "int32" | "integer4" | "integer(4)" => {
                let parsed = value.parse().map_err(|_| GxtbError::Parse {
                    source: format!("invalid int32 value '{value}'"),
                    line: Some(line_no),
                })?;
                self.int_values.insert(index, parsed);
            }
            other => {
                return Err(GxtbError::Parse {
                    source: format!("unsupported parameter kind '{other}'"),
                    line: Some(line_no),
                });
            }
        }

        Ok(())
    }

    fn finish(self) -> Result<ParameterArray> {
        match self.kind.as_str() {
            "float64" | "real64" | "real(8)" => {
                Ok(ParameterArray::Float64(fill_float(self.float_values)))
            }
            "int32" | "integer4" | "integer(4)" => {
                Ok(ParameterArray::Int32(fill_int(self.int_values)))
            }
            other => Err(GxtbError::Parse {
                source: format!("unsupported parameter kind '{other}'"),
                line: None,
            }),
        }
    }
}

fn fill_float(values: BTreeMap<usize, f64>) -> Vec<f64> {
    let len = values
        .keys()
        .next_back()
        .map(|index| index + 1)
        .unwrap_or(0);
    let mut out = vec![0.0; len];
    for (index, value) in values {
        out[index] = value;
    }
    out
}

fn fill_int(values: BTreeMap<usize, i32>) -> Vec<i32> {
    let len = values
        .keys()
        .next_back()
        .map(|index| index + 1)
        .unwrap_or(0);
    let mut out = vec![0; len];
    for (index, value) in values {
        out[index] = value;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_split_tsv_arrays() {
        let text = "\
name\tkind\tindex0\tvalue
pa_increment\tfloat64\t0\t1.25
pa_increment\tfloat64\t1\t2.50
pa_nshell\tint32\t0\t1
";
        let store = ParameterStore::from_tsv_str(text).unwrap();
        assert_eq!(store.float_element("pa_increment", 1).unwrap(), 1.25);
        assert_eq!(store.float_element("pa_increment", 2).unwrap(), 2.50);
        assert_eq!(store.int_element("pa_nshell", 1).unwrap(), 1);
    }

    #[test]
    fn gxtb_view_increment_uses_element_index() {
        let text = "\
name\tkind\tindex0\tvalue
pa_increment\tfloat64\t0\t99.0
pa_increment\tfloat64\t1\t0.4
pa_increment\tfloat64\t2\t0.8
";
        let store = ParameterStore::from_tsv_str(text).unwrap();
        let view = store.gxtb();
        assert_eq!(view.increment(1).unwrap(), 99.0);
        assert_eq!(view.increment(2).unwrap(), 0.4);
    }

    #[test]
    fn gxtb_view_reads_element_major_shell_tables() {
        let text = "\
name\tkind\tindex0\tvalue
pa_nshell\tint32\t0\t1
pa_nshell\tint32\t1\t2
ps_reference_occ\tfloat64\t0\t10.0
ps_reference_occ\tfloat64\t1\t11.0
ps_reference_occ\tfloat64\t2\t12.0
ps_reference_occ\tfloat64\t3\t13.0
ps_reference_occ\tfloat64\t4\t20.0
ps_reference_occ\tfloat64\t5\t21.0
ps_reference_occ\tfloat64\t6\t22.0
ps_reference_occ\tfloat64\t7\t23.0
ps_tb1_zeffsh\tfloat64\t0\t1.0
ps_tb1_zeffsh\tfloat64\t1\t1.0
ps_tb1_zeffsh\tfloat64\t2\t1.0
ps_tb1_zeffsh\tfloat64\t3\t1.0
ps_tb1_zeffsh\tfloat64\t4\t2.0
ps_tb1_zeffsh\tfloat64\t5\t2.0
ps_tb1_zeffsh\tfloat64\t6\t2.0
ps_tb1_zeffsh\tfloat64\t7\t2.0
";
        let store = ParameterStore::from_tsv_str(text).unwrap();
        let view = store.gxtb();
        assert_eq!(view.nshell(2).unwrap(), 2);
        assert_eq!(view.shell_f64("ps_reference_occ", 2, 0).unwrap(), 20.0);
        assert_eq!(view.shell_f64("ps_reference_occ", 2, 3).unwrap(), 23.0);
        assert_eq!(view.reference_shell_charge(2, 1).unwrap(), 19.0);
    }

    #[test]
    fn gxtb_view_scales_ipea_and_hardness_with_sqrt_cn_slope() {
        let text = "\
name\tkind\tindex0\tvalue
ps_tb1_ipea\tfloat64\t0\t2.0
pa_tb1_ipea_cn\tfloat64\t0\t0.25
pa_hubbard_parameter\tfloat64\t0\t4.0
ps_tb2_shell_hubbard\tfloat64\t0\t0.5
pa_tb2_hubbard_cn\tfloat64\t0\t0.10
";
        let store = ParameterStore::from_tsv_str(text).unwrap();
        let view = store.gxtb();

        let cn_shift = (3.0_f64 + 1.0e-12).sqrt() - 1.0e-6;
        let cn_derivative = 0.5 / (3.0_f64 + 1.0e-12).sqrt();
        assert!((view.shell_ipea_raw(1, 0).unwrap() - 2.0).abs() < 1.0e-14);
        assert!(
            (view.shell_ipea(1, 0, 3.0).unwrap() - 2.0 * (1.0 + 0.25 * cn_shift)).abs() < 1.0e-14
        );
        assert!(
            (view.shell_ipea_cn_derivative(1, 0, 3.0).unwrap() - 2.0 * 0.25 * cn_derivative).abs()
                < 1.0e-14
        );
        assert!((view.shell_ipea_legacy_cn(1, 0, 3.0).unwrap() - 2.5).abs() < 1.0e-14);
        assert!((view.shell_ipea_legacy_cn_derivative(1, 0, 3.0).unwrap() - 0.125).abs() < 1.0e-14);
        assert!((view.shell_hardness(1, 0, 3.0).unwrap() - 2.2).abs() < 1.0e-14);
        assert!((view.shell_hardness_cn_derivative(1, 0, 3.0).unwrap() - 0.05).abs() < 1.0e-14);

        // Analytic second CN derivatives: closed form -0.25 (cn+eps)^(-3/2) (or
        // (1+cn) for legacy), times base*slope. Also a central-FD cross-check of
        // the first derivative (the smooth sqrt form the frozen Hessian relies on).
        let root = (3.0_f64 + 1.0e-12).sqrt();
        let expect_second = 2.0 * 0.25 * (-0.25 / (root * root * root));
        assert!(
            (view.shell_ipea_cn_second_derivative(1, 0, 3.0).unwrap() - expect_second).abs()
                < 1.0e-13,
            "analytic d2(ipea)/dCN2"
        );
        let legacy_root = 4.0_f64.sqrt();
        let expect_second_legacy = 2.0 * 0.25 * (-0.25 / (legacy_root * legacy_root * legacy_root));
        assert!(
            (view
                .shell_ipea_legacy_cn_second_derivative(1, 0, 3.0)
                .unwrap()
                - expect_second_legacy)
                .abs()
                < 1.0e-13,
            "analytic legacy d2(ipea)/dCN2"
        );
        let step = 1.0e-5;
        let fd = (view.shell_ipea_cn_derivative(1, 0, 3.0 + step).unwrap()
            - view.shell_ipea_cn_derivative(1, 0, 3.0 - step).unwrap())
            / (2.0 * step);
        assert!(
            (view.shell_ipea_cn_second_derivative(1, 0, 3.0).unwrap() - fd).abs() < 1.0e-6,
            "analytic d2(ipea)/dCN2 vs central FD"
        );

        // Undercoordinated (CN = 0) atom: the SECOND derivative is finite (never
        // steps into the negative-CN domain the old central FD's cn - step hit).
        assert!(
            view.shell_ipea_cn_second_derivative(1, 0, 0.0)
                .unwrap()
                .is_finite(),
            "d2(ipea)/dCN2 at CN=0 must be finite (single-atom / low-CN robustness)"
        );
    }

    #[test]
    fn gxtb_view_reads_qvszp_shell_and_primitive_tables() {
        let mut store = ParameterStore::new();
        store.insert_int_array("nshell", vec![2]);
        store.insert_int_array("n_prim", vec![3, 2, 0, 0]);
        store.insert_int_array("ang_shell", vec![0, 1, 0, 0]);
        store.insert_int_array("principal_quantum_number", vec![1, 2, 0, 0]);
        let mut exponents = vec![0.0; G_XTB_MAX_SHELLS * QVSZP_MAX_PRIMITIVES];
        let mut coefficients = exponents.clone();
        let mut coefficients_env = exponents.clone();
        exponents[QVSZP_MAX_PRIMITIVES] = 1.25;
        coefficients[QVSZP_MAX_PRIMITIVES + 1] = 0.5;
        coefficients_env[QVSZP_MAX_PRIMITIVES + 1] = -0.1;
        store.insert_float_array("exponents", exponents);
        store.insert_float_array("coefficients", coefficients);
        store.insert_float_array("coefficients_env", coefficients_env);
        store.insert_float_array("p_k0", vec![0.7]);
        store.insert_float_array("p_k1", vec![0.2]);
        store.insert_float_array("p_k2", vec![0.3]);
        store.insert_float_array("p_k3", vec![0.4]);

        let view = store.gxtb();
        assert_eq!(view.qvszp_nshell(1).unwrap(), 2);
        assert_eq!(view.qvszp_n_prim(1, 1).unwrap(), 2);
        assert_eq!(view.qvszp_ang_shell(1, 1).unwrap(), 1);
        assert_eq!(view.qvszp_principal_quantum_number(1, 1).unwrap(), 2);
        assert_eq!(view.qvszp_exponent(1, 1, 0).unwrap(), 1.25);
        assert_eq!(view.qvszp_coefficient(1, 1, 1).unwrap(), 0.5);
        assert_eq!(view.qvszp_coefficient_env(1, 1, 1).unwrap(), -0.1);
        assert_eq!(view.qvszp_p_k0(1).unwrap(), 0.7);
    }

    #[test]
    fn bundled_parameters_cover_validation_elements() {
        let store = ParameterStore::from_path("data/parameters").unwrap();
        let view = store.gxtb();
        for z in [1, 6, 7, 8, 9, 15, 17, 19, 26, 27, 33, 78] {
            assert!(view.cn_rcov(z).is_ok(), "missing covalent radius for Z={z}");
            assert!(view.nshell(z).is_ok(), "missing shell count for Z={z}");
            assert!(
                view.reference_occ(z, 0).is_ok(),
                "missing reference occupation for Z={z}"
            );
            assert!(
                view.h0_shell(z, 0).is_ok(),
                "missing H0 shell data for Z={z}"
            );
            assert!(
                view.shell_hardness(z, 0, 1.0).is_ok(),
                "missing second-order charge hardness for Z={z}"
            );
        }
        assert!(view.h0_anisotropy_alpha().is_ok());
        assert!((view.h0_anisotropy_alpha().unwrap() - 1.5).abs() < 1.0e-14);
        assert!((view.h0_anisotropy_radius(1).unwrap() - 0.761559557447).abs() < 1.0e-12);
        assert!((view.h0_anisotropy_radius(9).unwrap() - 0.9448629745).abs() < 1.0e-12);
        assert!((view.h0_anisotropy_radius(10).unwrap() - 1.15273282889).abs() < 1.0e-12);
        assert!(view.h0_anisotropy_reference_distance(1, 8).is_ok());
        assert!(view.h0_anisotropy_dipole_scale_pair(1, 8).is_ok());
        assert!((view.h0_hamiltonian_diatomic_scale(1, 0).unwrap() - 3.098463414).abs() < 1.0e-12);
        assert!((view.h0_hamiltonian_diatomic_scale(8, 0).unwrap() - 2.1954655683).abs() < 1.0e-12);
        // Per-atom prefactor scale: ignores the shell l and always returns the
        // sigma (l=0) channel, so O-p resolves to the same value as O-s.
        assert!((view.h0_hamiltonian_diatomic_scale(8, 1).unwrap() - 2.1954655683).abs() < 1.0e-12);
        assert!((view.h0_diatomic_scale(8, 1).unwrap() - 2.4402338063).abs() < 1.0e-12);
        assert!((view.h0_diatomic_scale(92, 3).unwrap() - 4.0).abs() < 1.0e-12);
        assert!(view.validate_aes_integral_tables().is_ok());
        assert!(view.aes_dip_scale(1).is_ok());
        assert!(view.aes_multipole_damping().is_ok());
        assert!(view.aes_multipole_pair_radius(1, 8).is_ok());
        assert!(view.validate_spin_tables().is_ok());
        assert!(view.spin_coupling_value(1, 0, 0).is_ok());
        assert!((view.d4_erf_cov_radius(1).unwrap() - 0.8062831465047213).abs() < 1.0e-14);
        assert!((view.d4_erf_cov_radius(8).unwrap() - 1.5873699446811698).abs() < 1.0e-14);
        assert!((view.d4_erf_pauling_en(1).unwrap() - 2.2).abs() < 1.0e-14);
        assert!((view.d4_erf_pauling_en(8).unwrap() - 3.44).abs() < 1.0e-14);
        assert!((view.d4_erf_denominator_exponent().unwrap() - 1.0).abs() < 1.0e-14);
        assert!((view.d4_erf_en_shift().unwrap() - 19.08857).abs() < 1.0e-14);
        assert!((view.d4_erf_en_denominator().unwrap() - 254.55531485519995).abs() < 1.0e-12);
        assert!((view.d4_erf_en_scale().unwrap() - 4.10451).abs() < 1.0e-14);
    }

    #[test]
    fn bundled_parameters_include_eeqbc_rvdw_scale_table() {
        let store = ParameterStore::from_path("data/parameters").unwrap();
        let values = store.float_array("eeqbc_rvdw_scale").unwrap();
        assert_eq!(values.len(), 103);

        let view = store.gxtb();
        assert!((view.eeqbc_rvdw_scale(1).unwrap() - 1.0).abs() < 1.0e-14);
        assert!((view.eeqbc_rvdw_scale(8).unwrap() - 1.08).abs() < 1.0e-14);
        assert!((view.eeqbc_rvdw_scale(9).unwrap() - 1.15).abs() < 1.0e-14);
    }

    #[test]
    fn mfx_reference_distance_is_in_bohr() {
        // GBIN-confirmed (debug_dumps/gbin.txt): the reference implementation's MFX off-site gamma matches r0
        // in BOHR = aes_multipole_pair_radius * BOHR_PER_ANGSTROM. Water reference values:
        // r0(O,H) = 4.278098, r0(H,H) = 4.123949.
        let store = ParameterStore::from_path("data/parameters").unwrap();
        let view = store.gxtb();
        let fock_r0_oh = view.fock_vdw_pair_reference_distance(8, 1).unwrap();
        let fock_r0_hh = view.fock_vdw_pair_reference_distance(1, 1).unwrap();
        let r0_oh = view.mfx_hubbard_exp_reference_distance(8, 1).unwrap();
        let r0_hh = view.mfx_hubbard_exp_reference_distance(1, 1).unwrap();
        assert!(
            (fock_r0_oh - 4.2780980611967259).abs() < 1.0e-9,
            "fock_r0_oh {fock_r0_oh}"
        );
        assert!(
            (fock_r0_hh - 4.1239493217593864).abs() < 1.0e-9,
            "fock_r0_hh {fock_r0_hh}"
        );
        assert!((r0_oh - 4.2780980611967259).abs() < 1.0e-9, "r0_oh {r0_oh}");
        assert!((r0_hh - 4.1239493217593864).abs() < 1.0e-9, "r0_hh {r0_hh}");
    }
}
