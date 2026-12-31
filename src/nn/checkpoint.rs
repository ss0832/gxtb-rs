// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The `GXNN` checkpoint format.
//!
//! A trained model has to round-trip exactly: retraining from a checkpoint that
//! loses the last bits of its weights is not resuming, it is restarting from
//! somewhere nearby. Weights are therefore stored as raw little-endian `f64`
//! bit patterns, not as decimal text.
//!
//! The header records the ARCHITECTURE and the element coverage alongside the
//! weights. Both are load-bearing:
//!
//!  * A weight vector is meaningless without the shape that indexes it, and a
//!    checkpoint loaded into a differently-shaped model would either fail a
//!    length check (best case) or silently reinterpret one layer's weights as
//!    another's.
//!  * The covered elements decide where the model is allowed to speak. An atom
//!    of an element the training set never contained gets a zero shift and
//!    baseline g-xTB, rather than an extrapolated descriptor the network has no
//!    basis for.
//!
//! # Format
//!
//! ```text
//! magic          8 bytes   "GXNNv006" (v005 with single-precision weights)
//!                          "GXNNv005" (independent final heads + global flag)
//!                          "GXNNv004" (independent final heads, no global heads)
//!                          "GXNNv003" (legacy layer-sum readout)
//! layers         u32       architecture (the MACE network, see super::model)
//! lmax           u32
//! hidden_lmax    u32
//! correlation    u32
//! channels       u32
//! radial_basis   u32
//! radial_hidden  u32
//! radial_depth   u32
//! readout_hidden u32
//! global_heads   u32       v005, v006: 1 with the global heads (paper Eq. 21)
//! cutoff         f64       BOHR
//! avg_neighbors  f64
//! n_species      u32
//! species        n × u8    the element rows of the weights, ascending
//! n_elements     u32
//! elements       n × u8    covered atomic numbers, ascending
//! n_parameters   u64
//! parameters     n × f64   little-endian bit patterns (v006: n × f32)
//! n_metadata     u32       0 when the model carries none
//! metadata       n × (u32 key_len, key bytes, u32 value_len, value bytes)
//! ```
//!
//! `GXNNv001` / `GXNNv002` files hold the pre-MACE two-body network (no
//! product basis, no species rows). Their weights have no meaning in the MACE
//! layout, so they are REFUSED by name rather than reinterpreted.
//! v003 MACE models remain supported with their original readout semantics.
//! v004 adds independent three-layer heads; it does not reinterpret v003 weights.
//! v005 records whether the model carries the GLOBAL heads; their weights come
//! after everything else, so a v004 file loads as the same model without them
//! (its per-atom layout is unchanged) and can be grown into one with them.
//!
//! v006 is the format for distributing a finished model at half the size
//! ([`save_compact`]): the weights are rounded to `f32` ONCE, and every reader
//! computes with exactly those values. Training keeps writing v005.
//!
//! v007 and v008 are v005 and v006 of a model with a density head
//! ([`super::density`]), whose weights end the parameter list. Models without
//! one keep their format, byte for byte.
//!
//! Fixed-width and self-describing, so a truncated or foreign file is rejected
//! at the header rather than producing a model of the wrong size.
//!
//! # The metadata section, and why it is strings
//!
//! `v002` appends a small sorted `key → value` map: how many optimizer steps
//! the weights have seen, the loss they reached, the normalization and the
//! dataset they came from. It is what makes `train --resume` able to report
//! what it is resuming, and what makes [`super::weights`]'s JSON export a
//! LOSSLESS round trip — a metadata field the binary format could not carry
//! would come back empty on the second export and break the byte-identity gate.
//!
//! Values are strings, including the numeric ones, which are written in the
//! shortest decimal form that round-trips an `f64`. That keeps the section
//! extensible without a version bump per field and makes it exactly
//! reproducible in both directions.
//!
//! The metadata section has been present since `v002`.

use std::collections::BTreeMap;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use crate::error::{GxtbError, Result};

use super::model::{Architecture, NnModel, ReadoutMode};

const MAGIC: &[u8; 8] = b"GXNNv005";
/// [`MAGIC`] with `f32` weights.
const COMPACT_MAGIC: &[u8; 8] = b"GXNNv006";
/// [`MAGIC`] and [`COMPACT_MAGIC`] of a model with a density head.
const DENSITY_MAGIC: &[u8; 8] = b"GXNNv007";
const COMPACT_DENSITY_MAGIC: &[u8; 8] = b"GXNNv008";
/// Independent heads without the global flag (read only).
const INDEPENDENT_V004_MAGIC: &[u8; 8] = b"GXNNv004";
const MACE_LEGACY_MAGIC: &[u8; 8] = b"GXNNv003";
/// The pre-MACE formats, refused by name.
const LEGACY_MAGICS: [&[u8; 8]; 2] = [b"GXNNv001", b"GXNNv002"];

/// The metadata keys this crate writes. Others are carried through untouched.
pub mod keys {
    /// Total optimizer steps the weights have seen, across resumes.
    pub const STEPS: &str = "steps";
    /// The weighted training loss the run ended at.
    pub const FINAL_LOSS: &str = "final_loss";
    /// The normalization the run used (`none` / `wtmad2`).
    pub const NORMALIZATION: &str = "normalization";
    /// The dataset manifest or frame file the run trained on.
    pub const DATASET: &str = "dataset";
    /// The objective terms that were active, comma-separated.
    pub const OBJECTIVE: &str = "objective";
    /// The crate version that wrote the checkpoint.
    pub const VERSION: &str = "gxtb_rs_version";
}

/// A checkpoint's `key → value` metadata, sorted so the encoding is
/// deterministic.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointMetadata {
    entries: BTreeMap<String, String>,
}

impl CheckpointMetadata {
    /// Set (or replace) a key.
    pub fn set(&mut self, key: &str, value: &str) {
        self.entries.insert(key.to_string(), value.to_string());
    }

    /// Remove stale optimizer metadata in the shared checkpoint API.
    /// Shared by inference and training in every standard build.
    pub(crate) fn remove(&mut self, key: &str) {
        self.entries.remove(key);
    }

    /// Set a numeric key in the shortest decimal form that round-trips.
    pub fn set_number(&mut self, key: &str, value: f64) {
        self.set(key, &value.to_string());
    }

    /// Look a key up.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(String::as_str)
    }

    /// A numeric key, or `None` when absent or unparseable.
    pub fn get_number(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(|text| text.parse().ok())
    }

    /// Every entry, in sorted key order.
    pub fn entries(&self) -> Vec<(&str, &str)> {
        self.entries
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect()
    }

    /// Whether the map carries nothing.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// A one-line summary for a start-up banner.
    pub fn summary(&self) -> String {
        if self.entries.is_empty() {
            return "(none)".to_string();
        }
        self.entries
            .iter()
            .map(|(k, v)| {
                if v.len() > 160 {
                    format!("{k}=<{} bytes>", v.len())
                } else {
                    format!("{k}={v}")
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn read_u32(reader: &mut impl Read) -> Result<u32> {
    let mut buffer = [0u8; 4];
    reader
        .read_exact(&mut buffer)
        .map_err(|e| GxtbError::InvalidInput(format!("truncated GXNN checkpoint: {e}")))?;
    Ok(u32::from_le_bytes(buffer))
}

fn read_u64(reader: &mut impl Read) -> Result<u64> {
    let mut buffer = [0u8; 8];
    reader
        .read_exact(&mut buffer)
        .map_err(|e| GxtbError::InvalidInput(format!("truncated GXNN checkpoint: {e}")))?;
    Ok(u64::from_le_bytes(buffer))
}

fn read_f64(reader: &mut impl Read) -> Result<f64> {
    let mut buffer = [0u8; 8];
    reader
        .read_exact(&mut buffer)
        .map_err(|e| GxtbError::InvalidInput(format!("truncated GXNN checkpoint: {e}")))?;
    Ok(f64::from_le_bytes(buffer))
}

/// Write a model to `path` with no metadata.
pub fn save(model: &NnModel, path: impl AsRef<Path>) -> Result<()> {
    save_with_metadata(model, &CheckpointMetadata::default(), path)
}

/// Write a model and its metadata to `path`.
pub fn save_with_metadata(
    model: &NnModel,
    metadata: &CheckpointMetadata,
    path: impl AsRef<Path>,
) -> Result<()> {
    save_with_hex_vectors(model, metadata, &[], path.as_ref())
}

/// Write a finished model with single-precision weights, half the file.
///
/// The rounding changes the predictions in the seventh digit of the weights;
/// the returned model holds the rounded weights, which are what every load of
/// the file gives. Optimizer state in the metadata is left out.
///
/// # Errors
/// A write failure, a weight beyond the range of `f32`, or a model with the
/// legacy layer-sum readout.
pub fn save_compact(
    model: &NnModel,
    metadata: &CheckpointMetadata,
    path: impl AsRef<Path>,
) -> Result<NnModel> {
    if model.architecture.readout_mode != ReadoutMode::FinalIndependent {
        return Err(GxtbError::InvalidInput(
            "the compact checkpoint holds models with independent final heads only".to_string(),
        ));
    }
    let mut rounded = model.clone();
    for value in &mut rounded.parameters {
        let single = *value as f32;
        if !single.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "the weight {value} has no single-precision value"
            )));
        }
        *value = f64::from(single);
    }
    let mut metadata = metadata.clone();
    metadata
        .entries
        .retain(|key, _| !key.starts_with("adam.") && key != "training_contract");
    write_file(path.as_ref(), &rounded, &metadata, &[], true)?;
    Ok(rounded)
}

/// Write the existing GXNN bytes without materializing optimizer strings or
/// the complete file. Vector entries use exactly the legacy lowercase,
/// sixteen-hex-digits-per-f64 encoding, including signed zero.
pub(crate) fn save_with_hex_vectors(
    model: &NnModel,
    metadata: &CheckpointMetadata,
    vectors: &[(&str, &[f64])],
    path: &Path,
) -> Result<()> {
    write_file(path, model, metadata, vectors, false)
}

fn write_file(
    path: &Path,
    model: &NnModel,
    metadata: &CheckpointMetadata,
    vectors: &[(&str, &[f64])],
    compact: bool,
) -> Result<()> {
    let write_error = |e| {
        GxtbError::InvalidInput(format!(
            "cannot write GXNN checkpoint {}: {e}",
            path.display(),
        ))
    };
    // The reader refuses such a file; do not overwrite a good one with it.
    if let Some(index) = model.parameters.iter().position(|value| !value.is_finite()) {
        return Err(GxtbError::InvalidInput(format!(
            "cannot write GXNN checkpoint {}: weight {index} is {}",
            path.display(),
            model.parameters[index]
        )));
    }
    let file = std::fs::File::create(path).map_err(write_error)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    write_checkpoint(&mut writer, model, metadata, vectors, compact)
        .and_then(|()| writer.flush())
        .map_err(write_error)
}

fn write_checkpoint(
    writer: &mut impl Write,
    model: &NnModel,
    metadata: &CheckpointMetadata,
    vectors: &[(&str, &[f64])],
    compact: bool,
) -> std::io::Result<()> {
    writer.write_all(match model.architecture.readout_mode {
        ReadoutMode::FinalIndependent => match (model.has_density_head(), compact) {
            (false, false) => MAGIC,
            (false, true) => COMPACT_MAGIC,
            (true, false) => DENSITY_MAGIC,
            (true, true) => COMPACT_DENSITY_MAGIC,
        },
        ReadoutMode::LegacyLayerSum => MACE_LEGACY_MAGIC,
    })?;
    let architecture = &model.architecture;
    // `try_from` rather than `as`: an `as u32` on a usize would silently
    // truncate an oversized dimension into a header that loads a
    // differently-shaped model. No representable architecture comes close,
    // so the error path is theoretical — but a corrupt checkpoint is the one
    // failure mode this format exists to rule out.
    let header_u32 = |value: usize| -> std::io::Result<[u8; 4]> {
        let field = u32::try_from(value).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("GXNN checkpoint: dimension {value} does not fit the u32 header field"),
            )
        })?;
        Ok(field.to_le_bytes())
    };
    for value in [
        architecture.layers,
        architecture.lmax,
        architecture.hidden_lmax,
        architecture.correlation,
        architecture.channels,
        architecture.radial_basis,
        architecture.radial_hidden,
        architecture.radial_depth,
        architecture.readout_hidden,
    ] {
        writer.write_all(&header_u32(value)?)?;
    }
    if architecture.readout_mode == ReadoutMode::FinalIndependent {
        writer.write_all(&header_u32(usize::from(architecture.global_heads))?)?;
    }
    writer.write_all(&architecture.cutoff.to_le_bytes())?;
    writer.write_all(&architecture.avg_neighbors.to_le_bytes())?;
    writer.write_all(&header_u32(model.species().len())?)?;
    writer.write_all(model.species())?;
    writer.write_all(&header_u32(model.covered_elements.len())?)?;
    writer.write_all(&model.covered_elements)?;
    writer.write_all(&(model.parameters.len() as u64).to_le_bytes())?;
    for value in &model.parameters {
        if compact {
            writer.write_all(&(*value as f32).to_le_bytes())?;
        } else {
            writer.write_all(&value.to_le_bytes())?;
        }
    }
    enum Value<'a> {
        Text(&'a str),
        Hex(&'a [f64]),
    }
    let mut entries: BTreeMap<&str, Value<'_>> = metadata
        .entries()
        .into_iter()
        .map(|(key, value)| (key, Value::Text(value)))
        .collect();
    for &(key, values) in vectors {
        entries.insert(key, Value::Hex(values));
    }
    writer.write_all(&header_u32(entries.len())?)?;
    for (key, value) in entries {
        writer.write_all(&header_u32(key.len())?)?;
        writer.write_all(key.as_bytes())?;
        match value {
            Value::Text(value) => {
                writer.write_all(&header_u32(value.len())?)?;
                writer.write_all(value.as_bytes())?;
            }
            Value::Hex(values) => {
                let length = values.len().checked_mul(16).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "GXNN vector length overflow",
                    )
                })?;
                writer.write_all(&header_u32(length)?)?;
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let mut buffer = [0u8; 64 * 1024];
                for chunk in values.chunks(buffer.len() / 16) {
                    for (slot, value) in chunk.iter().enumerate() {
                        let bits = value.to_bits();
                        for digit in 0..16 {
                            buffer[slot * 16 + digit] =
                                HEX[((bits >> (60 - 4 * digit)) & 15) as usize];
                        }
                    }
                    writer.write_all(&buffer[..chunk.len() * 16])?;
                }
            }
        }
    }
    Ok(())
}

/// Read a model from `path`, discarding any metadata.
pub fn load(path: impl AsRef<Path>) -> Result<NnModel> {
    Ok(load_with_metadata(path)?.0)
}

/// Read a model and its metadata from `path`.
///
/// A pre-MACE (`v001` / `v002`) file is refused by name.
pub fn load_with_metadata(path: impl AsRef<Path>) -> Result<(NnModel, CheckpointMetadata)> {
    let _scope = crate::profiler::profile_scope("nn.checkpoint.load");
    let path = path.as_ref();
    if path == Path::new(BUNDLED_SELECTOR) {
        return load_bytes(BUNDLED_MODEL);
    }
    let file = std::fs::File::open(path).map_err(|e| {
        GxtbError::InvalidInput(format!(
            "cannot read GXNN checkpoint {}: {e}",
            path.display()
        ))
    })?;
    let length = file.metadata().map_or(u64::MAX, |entry| entry.len());
    read_checkpoint(std::io::BufReader::new(file), length, path)
}

/// Parse a checkpoint from bytes using the same format validation as a file.
pub fn load_bytes(bytes: &[u8]) -> Result<(NnModel, CheckpointMetadata)> {
    read_checkpoint(
        std::io::Cursor::new(bytes),
        bytes.len() as u64,
        Path::new("<GXNN bytes>"),
    )
}

/// The path that names the model that ships with the crate: `--nn bundled`,
/// `nn_model="bundled"`, [`load`]`("bundled")`. A file of that name is
/// reachable as `./bundled`.
pub const BUNDLED_SELECTOR: &str = "bundled";

/// The model that ships with the crate, for molecules. What it was trained on
/// and where it helps and where it does not: `docs/nn-xtb.md`, "The bundled
/// model".
const BUNDLED_MODEL: &[u8] = include_bytes!("../../data/nn/nn-xtb.gxnn");

/// Parse a checkpoint of `length` bytes.
///
/// Every count the file declares is compared with `length` before memory is
/// reserved for it, so a damaged header is an error and not an allocation.
fn read_checkpoint(
    mut cursor: impl Read,
    length: u64,
    path: &Path,
) -> Result<(NnModel, CheckpointMetadata)> {
    let fits = |what: &str, count: u64, width: u64| -> Result<()> {
        if count
            .checked_mul(width)
            .is_some_and(|bytes| bytes <= length)
        {
            return Ok(());
        }
        Err(GxtbError::InvalidInput(format!(
            "truncated GXNN checkpoint {}: it declares {count} {what}, more than its {length} \
             bytes can hold",
            path.display()
        )))
    };
    let mut magic = [0u8; 8];
    cursor.read_exact(&mut magic).map_err(|_| {
        GxtbError::InvalidInput(format!(
            "{} is too short to be a GXNN checkpoint",
            path.display()
        ))
    })?;
    if LEGACY_MAGICS.contains(&&magic) {
        return Err(GxtbError::InvalidInput(format!(
            "{} is a pre-MACE GXNN checkpoint ({}): its weights belong to the two-body network \
             v0.4.2 replaced with MACE and have no meaning in the MACE layout. Retrain the model \
             with this version",
            path.display(),
            String::from_utf8_lossy(&magic)
        )));
    }
    let compact = [COMPACT_MAGIC, COMPACT_DENSITY_MAGIC].contains(&&magic);
    let density_head = [DENSITY_MAGIC, COMPACT_DENSITY_MAGIC].contains(&&magic);
    if &magic != MAGIC
        && !density_head
        && !compact
        && &magic != INDEPENDENT_V004_MAGIC
        && &magic != MACE_LEGACY_MAGIC
    {
        return Err(GxtbError::InvalidInput(format!(
            "{} is not a GXNN checkpoint (magic {:?})",
            path.display(),
            String::from_utf8_lossy(&magic)
        )));
    }

    let layers = read_u32(&mut cursor)? as usize;
    let lmax = read_u32(&mut cursor)? as usize;
    let hidden_lmax = read_u32(&mut cursor)? as usize;
    let correlation = read_u32(&mut cursor)? as usize;
    let channels = read_u32(&mut cursor)? as usize;
    let radial_basis = read_u32(&mut cursor)? as usize;
    let radial_hidden = read_u32(&mut cursor)? as usize;
    let radial_depth = read_u32(&mut cursor)? as usize;
    let readout_hidden = read_u32(&mut cursor)? as usize;
    let global_heads = if &magic == MAGIC || compact || density_head {
        match read_u32(&mut cursor)? {
            0 => false,
            1 => true,
            other => {
                return Err(GxtbError::InvalidInput(format!(
                    "GXNN checkpoint {}: global_heads flag {other} is neither 0 nor 1",
                    path.display()
                )));
            }
        }
    } else {
        false
    };
    let architecture = Architecture {
        layers,
        lmax,
        hidden_lmax,
        correlation,
        channels,
        radial_basis,
        radial_hidden,
        radial_depth,
        readout_hidden,
        readout_mode: if &magic == MACE_LEGACY_MAGIC {
            ReadoutMode::LegacyLayerSum
        } else {
            ReadoutMode::FinalIndependent
        },
        cutoff: read_f64(&mut cursor)?,
        avg_neighbors: read_f64(&mut cursor)?,
        global_heads,
        density_head,
    };
    architecture.validate()?;

    let species_count = read_u32(&mut cursor)? as usize;
    fits("species", species_count as u64, 1)?;
    let mut species = vec![0u8; species_count];
    cursor
        .read_exact(&mut species)
        .map_err(|e| GxtbError::InvalidInput(format!("truncated species list: {e}")))?;

    let element_count = read_u32(&mut cursor)? as usize;
    fits("covered elements", element_count as u64, 1)?;
    let mut covered_elements = vec![0u8; element_count];
    cursor
        .read_exact(&mut covered_elements)
        .map_err(|e| GxtbError::InvalidInput(format!("truncated element coverage: {e}")))?;

    // `try_from` rather than `as`: on a 32-bit target a huge (corrupt) count
    // would otherwise truncate and could collide with the expected length.
    let declared = read_u64(&mut cursor)?;
    fits("parameters", declared, if compact { 4 } else { 8 })?;
    let parameter_count = usize::try_from(declared).map_err(|_| {
        GxtbError::InvalidInput(
            "GXNN checkpoint: the parameter count does not fit this platform's usize".to_string(),
        )
    })?;
    let mut model = {
        let _scope = crate::profiler::profile_scope("nn.checkpoint.layout");
        NnModel::for_checkpoint(architecture, &species, parameter_count)?
    };
    if model.species() != species.as_slice() {
        return Err(GxtbError::InvalidInput(format!(
            "GXNN checkpoint {}: the species list {species:?} is not ascending and unique",
            path.display()
        )));
    }
    if let Some(element) = covered_elements.iter().find(|z| !species.contains(z)) {
        return Err(GxtbError::InvalidInput(format!(
            "GXNN checkpoint {}: element {element} is listed as trained and has no weights",
            path.display()
        )));
    }
    {
        let _scope = crate::profiler::profile_scope("nn.checkpoint.weights");
        for (index, slot) in model.parameters.iter_mut().enumerate() {
            let value = if compact {
                f64::from(f32::from_bits(read_u32(&mut cursor)?))
            } else {
                read_f64(&mut cursor)?
            };
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "GXNN checkpoint {}: weight {index} is {value}",
                    path.display()
                )));
            }
            *slot = value;
        }
    }
    model.covered_elements = covered_elements;

    let mut metadata = CheckpointMetadata::default();
    let count = read_u32(&mut cursor)? as usize;
    for _ in 0..count {
        let mut text = || -> Result<String> {
            let bytes = read_u32(&mut cursor)?;
            fits("metadata bytes", u64::from(bytes), 1)?;
            read_string(&mut cursor, bytes as usize)
        };
        let (key, value) = (text()?, text()?);
        metadata.set(&key, &value);
    }
    let mut rest = [0u8; 1];
    if !matches!(cursor.read(&mut rest), Ok(0)) {
        return Err(GxtbError::InvalidInput(format!(
            "GXNN checkpoint {} goes on after its end",
            path.display()
        )));
    }
    Ok((model, metadata))
}

/// A UTF-8 string of `length` bytes.
fn read_string(reader: &mut impl Read, length: usize) -> Result<String> {
    let mut buffer = vec![0u8; length];
    reader
        .read_exact(&mut buffer)
        .map_err(|e| GxtbError::InvalidInput(format!("truncated GXNN metadata: {e}")))?;
    String::from_utf8(buffer)
        .map_err(|e| GxtbError::InvalidInput(format!("GXNN metadata is not valid UTF-8: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::layers::SplitMix64;

    /// `bundled` is the model in `data/nn`, and only the bare name is
    /// reserved: `./bundled` is an ordinary path.
    #[test]
    fn the_bundled_selector_loads_the_model_of_the_crate() {
        let (model, metadata) = load_with_metadata(BUNDLED_SELECTOR).expect("bundled model");
        let (file, _) = load_with_metadata("data/nn/nn-xtb.gxnn").expect("model file");
        assert_eq!(model, file);
        assert!(model.covered_elements.contains(&6));
        for key in ["license", "training_data", "measured_errors", "gxtb_rs_version"] {
            assert!(metadata.get(key).is_some_and(|text| !text.is_empty()), "{key}");
        }
        match load_with_metadata("./bundled") {
            Err(GxtbError::InvalidInput(message)) => {
                assert!(
                    message.starts_with("cannot read GXNN checkpoint"),
                    "{message}"
                )
            }
            Err(other) => panic!("expected InvalidInput, got {other:?}"),
            Ok(_) => panic!("there is no file ./bundled in the checkout"),
        }
    }

    /// The compact file is half the size, holds the weights rounded once, and
    /// survives another save and load unchanged.
    #[test]
    fn a_compact_checkpoint_rounds_the_weights_once() {
        let mut model = NnModel::with_species(Architecture::lite(), &[1, 6, 8], 5).expect("model");
        let mut rng = SplitMix64::new(9);
        for value in &mut model.parameters {
            *value += 0.1 * rng.next_symmetric();
        }
        let mut metadata = CheckpointMetadata::default();
        metadata.set(keys::DATASET, "corpus");
        metadata.set("adam.step", "12");
        let directory = std::env::temp_dir();
        let stem = format!("gxtb-compact-{}", std::process::id());
        let (full, small) = (
            directory.join(format!("{stem}.gxnn")),
            directory.join(format!("{stem}.v006.gxnn")),
        );
        save_with_metadata(&model, &metadata, &full).expect("v005");
        let rounded = save_compact(&model, &metadata, &small).expect("v006");
        let (loaded, kept) = load_with_metadata(&small).expect("load");
        assert_eq!(loaded, rounded);
        assert_eq!(kept.get(keys::DATASET), Some("corpus"));
        assert_eq!(kept.get("adam.step"), None);
        for (a, b) in model.parameters.iter().zip(&loaded.parameters) {
            assert!((a - b).abs() <= 6.0e-8 * a.abs() + 1.0e-45, "{a} {b}");
        }
        let size = |path: &Path| std::fs::metadata(path).expect("file").len() as usize;
        assert!(size(&small) + 4 * model.parameters.len() <= size(&full));
        // Saving the loaded model in double precision loses nothing.
        save(&loaded, &full).expect("again");
        assert_eq!(load(&full).expect("load"), loaded);

        model.parameters[0] = 1.0e200;
        assert!(save_compact(&model, &metadata, &small).is_err());
        std::fs::remove_file(&full).expect("clean up");
        std::fs::remove_file(&small).expect("clean up");
    }

    /// What a finished model weighs on disk, by width and by the number of
    /// elements it has a row for. The rows are the only part that grows with
    /// the elements, so the size is linear in them, and a small network that
    /// covers every element stays a few megabytes.
    #[test]
    fn a_small_model_stays_small_over_every_element() {
        let path = std::env::temp_dir().join(format!("gxtb-size-{}.gxnn", std::process::id()));
        let narrow = Architecture {
            channels: 16,
            global_heads: false,
            density_head: false,
            ..Architecture::lite()
        };
        let presets = [
            ("16 channels", narrow.clone()),
            (
                "16 channels, 1 layer",
                Architecture {
                    layers: 1,
                    ..narrow
                },
            ),
            ("lite", Architecture::lite()),
            ("medium", Architecture::medium()),
            ("mace", Architecture::mace()),
        ];
        let every: Vec<u8> = (1..=103).collect();
        for (name, architecture) in presets {
            let size = |elements: usize| {
                let model =
                    NnModel::with_species(architecture.clone(), &every[..elements], 1).expect("m");
                save_compact(&model, &CheckpointMetadata::default(), &path).expect("save");
                let bytes = std::fs::metadata(&path).expect("file").len() as usize;
                assert!(bytes < 4 * model.parameters.len() + 1024, "{name}: header");
                (bytes, model.parameters.len())
            };
            let sizes = [2, 10, 40, 103].map(size);
            println!("{name}: {sizes:?}");
            let row = (sizes[1].1 - sizes[0].1) / 8;
            assert_eq!(sizes[3].1 - sizes[2].1, 63 * row, "{name}: linear");
            if ["16 channels", "lite"].contains(&name) {
                assert!(sizes[3].0 < 4_000_000, "{name}: {} bytes", sizes[3].0);
            }
        }
        std::fs::remove_file(&path).expect("clean up");
    }

    /// The recorded v003 fixture: values AND position VJP, bits from the
    /// library that wrote the format, not from this loader.
    ///
    /// Since 0.5.0 the cutoff envelope multiplies the whole edge message, on
    /// purpose, so a v003 model no longer predicts the recorded numbers: 59 of
    /// 90 move, by at most 2.8e-5. The record is therefore compared with the
    /// ungated messages it was made with — that pins the format and the rest
    /// of the network — and the size of the deliberate change is pinned beside
    /// it. The recorded bits must not be regenerated.
    #[test]
    fn v003_reproduces_its_record_up_to_the_edge_envelope() {
        use crate::molecule::{CoordinateUnit, Molecule};
        let path = "tests/fixtures/nn/mace-v003.gxnn";
        let (model, metadata) = load_with_metadata(path).unwrap();
        assert_eq!(model.architecture.readout_mode, ReadoutMode::LegacyLayerSum);
        let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
        // `(actual, recorded)` of every fixture row.
        let compare = || {
            let (shifts, cache) = model.forward(&molecule, true).unwrap();
            let mut cotangent = crate::nn::shifts::NnParameterShifts::zeros(molecule.len(), 4);
            cotangent
                .set("h0_selfenergy", vec![0.3; molecule.len() * 4])
                .unwrap();
            let mut positions = vec![[0.0; 3]; molecule.len()];
            model
                .backward_positions(&molecule, &cache, &cotangent, &mut positions)
                .unwrap();
            include_str!("../../tests/fixtures/nn/mace-v003-water-bits.txt")
                .lines()
                .map(|row| {
                    let fields: Vec<_> = row.split_whitespace().collect();
                    let slot: usize = fields[1].parse().unwrap();
                    let recorded = f64::from_bits(u64::from_str_radix(fields[2], 16).unwrap());
                    let actual = if fields[0] == "position" {
                        positions[slot / 3][slot % 3]
                    } else {
                        shifts.raw(fields[0]).unwrap()[slot]
                    };
                    (actual, recorded)
                })
                .collect::<Vec<_>>()
        };
        let rows = crate::nn::radial::with_ungated_messages(compare);
        assert_eq!(rows.len(), 90);
        for (k, (actual, recorded)) in rows.iter().enumerate() {
            // Not bits: the sweeps were batched and the activation is inlined
            // since the record was made.
            assert!(
                (actual - recorded).abs() <= 1.0e-13 * recorded.abs(),
                "row {k}: {actual:e} against the recorded {recorded:e}"
            );
        }
        let gated = compare();
        let moved = gated.iter().filter(|(a, r)| a.to_bits() != r.to_bits());
        assert_eq!(moved.count(), 59);
        let worst = gated.iter().map(|(a, r)| (a - r).abs()).fold(0.0, f64::max);
        assert!((2.7e-5..2.9e-5).contains(&worst), "{worst:e}");
        let shifts = model.predict(&molecule).unwrap();
        let out = std::env::temp_dir().join("gxtb_nn_v003_compat.gxnn");
        save_with_metadata(&model, &metadata, &out).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), std::fs::read(&out).unwrap());
        let _ = std::fs::remove_file(out);
        // JSON schema 2 also retains the old architecture and tensor names.
        let json = super::super::weights::to_json(&model, &metadata).unwrap();
        assert!(json.contains("\"version\": 2"));
        let (restored, _) = super::super::weights::from_json(&json).unwrap();
        assert_eq!(restored.predict(&molecule).unwrap(), shifts);
    }

    /// A model round-trips through a checkpoint BIT FOR BIT.
    ///
    /// Not "to within a tolerance": resuming training from weights that lost
    /// their last bits is restarting from somewhere nearby, and the difference
    /// only shows up as a training run that will not reproduce.
    #[test]
    fn a_model_round_trips_bit_for_bit() {
        let mut model = NnModel::with_species(
            Architecture {
                layers: 2,
                lmax: 2,
                hidden_lmax: 1,
                correlation: 2,
                channels: 6,
                radial_basis: 5,
                cutoff: 7.5,
                radial_hidden: 7,
                radial_depth: 2,
                readout_hidden: 9,
                readout_mode: crate::nn::model::ReadoutMode::FinalIndependent,
                avg_neighbors: 6.5,
                global_heads: true,
                density_head: false,
            },
            &[1, 6, 7, 8],
            17,
        )
        .expect("model");
        let mut rng = SplitMix64::new(999);
        for slot in model.parameters.iter_mut() {
            *slot = rng.next_symmetric() * 3.0;
        }
        // Include values that decimal round-tripping would damage.
        model.parameters[0] = f64::MIN_POSITIVE;
        model.parameters[1] = f64::from_bits((-0.1_f64).to_bits() - 1);
        model.parameters[2] = 1.0 / 3.0;
        model.covered_elements = vec![1, 6, 7, 8];

        let directory = std::env::temp_dir().join("gxtb_nn_checkpoint_roundtrip");
        std::fs::create_dir_all(&directory).expect("scratch directory");
        let path = directory.join("model.gxnn");
        save(&model, &path).expect("save");
        let loaded = load(&path).expect("load");
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.architecture, model.architecture);
        assert_eq!(loaded.species(), model.species());
        assert_eq!(loaded.covered_elements, model.covered_elements);
        assert_eq!(loaded.parameters.len(), model.parameters.len());
        for (index, (a, b)) in model
            .parameters
            .iter()
            .zip(loaded.parameters.iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "parameter {index} changed: {a:.20e} → {b:.20e}"
            );
        }
    }

    /// A `GXNNv004` file — independent heads, written before the global heads
    /// existed — loads as the same model WITHOUT global heads: same layout,
    /// same predictions, and the global classes at baseline. The v004 bytes are
    /// the v005 bytes of a model without global heads minus the flag word,
    /// which is exactly what the v004 writer produced.
    #[test]
    fn a_v004_file_loads_as_a_model_without_global_heads() {
        use crate::molecule::{CoordinateUnit, Molecule};
        let architecture = Architecture {
            global_heads: false,
            density_head: false,
            ..Architecture::lite()
        };
        let mut model = NnModel::with_species(architecture, &[1, 8], 5).expect("model");
        let mut rng = SplitMix64::new(404);
        for slot in model.parameters.iter_mut() {
            *slot = 0.3 * rng.next_symmetric();
        }
        let directory = std::env::temp_dir().join("gxtb_nn_checkpoint_v004");
        std::fs::create_dir_all(&directory).expect("scratch directory");
        let v005 = directory.join("model_v005.gxnn");
        save(&model, &v005).expect("save");
        let mut bytes = std::fs::read(&v005).expect("read");
        assert_eq!(&bytes[..8], MAGIC);
        // magic (8) + nine u32 architecture fields (36): the flag word follows.
        let flag = 8 + 9 * 4;
        assert_eq!(&bytes[flag..flag + 4], &0u32.to_le_bytes());
        bytes.drain(flag..flag + 4);
        bytes[..8].copy_from_slice(INDEPENDENT_V004_MAGIC);
        let v004 = directory.join("model_v004.gxnn");
        std::fs::write(&v004, &bytes).expect("write");
        let loaded = load(&v004).expect("a v004 file must load");
        let _ = std::fs::remove_file(&v005);
        let _ = std::fs::remove_file(&v004);
        assert!(!loaded.architecture.global_heads);
        assert!(!loaded.has_global_heads());
        assert_eq!(loaded.parameters, model.parameters);
        let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
        let shifts = loaded.predict(&molecule).expect("predict");
        assert_eq!(shifts, model.predict(&molecule).expect("predict"));
        assert!(
            shifts.max_abs() > 0.0,
            "vacuous: the randomized model predicts zero"
        );
        assert_eq!(shifts.raw("h0_kshell").expect("global class"), &[0.0; 4]);
    }

    /// A foreign or truncated file is rejected at the header.
    ///
    /// The alternative is a model of the wrong shape built from whatever bytes
    /// happened to be there, which would run and produce numbers.
    #[test]
    fn a_foreign_file_is_rejected() {
        let directory = std::env::temp_dir().join("gxtb_nn_checkpoint_reject");
        std::fs::create_dir_all(&directory).expect("scratch directory");

        let foreign = directory.join("foreign.bin");
        std::fs::write(&foreign, b"not a checkpoint at all, really").expect("write");
        let error = load(&foreign).expect_err("must be rejected").to_string();
        assert!(
            error.contains("not a GXNN checkpoint"),
            "the refusal must name the problem, got: {error}"
        );

        let legacy = directory.join("legacy.gxnn");
        std::fs::write(&legacy, b"GXNNv002 and whatever followed").expect("write");
        let error = load(&legacy)
            .expect_err("a pre-MACE file must be refused")
            .to_string();
        assert!(
            error.contains("pre-MACE"),
            "the refusal must say why, got: {error}"
        );

        let short = directory.join("short.bin");
        std::fs::write(&short, b"GXNN").expect("write");
        assert!(load(&short).is_err(), "a truncated file must be rejected");

        // A valid header with a truncated body must also fail, rather than
        // loading a partially-initialized model.
        let model = NnModel::new(Architecture::lite(), 1).expect("model");
        let full = directory.join("full.gxnn");
        save(&model, &full).expect("save");
        let mut bytes = std::fs::read(&full).expect("read");
        bytes.truncate(bytes.len() - 16);
        let cut = directory.join("cut.gxnn");
        std::fs::write(&cut, &bytes).expect("write");
        assert!(
            load(&cut).is_err(),
            "a checkpoint truncated mid-weights must be rejected, not partially loaded"
        );

        let _ = std::fs::remove_file(&foreign);
        let _ = std::fs::remove_file(&legacy);
        let _ = std::fs::remove_file(&short);
        let _ = std::fs::remove_file(&full);
        let _ = std::fs::remove_file(&cut);
    }
}
