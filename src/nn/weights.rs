// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Human-readable weight export and import — the JSON side of a `.gxnn`
//! checkpoint.
//!
//! # Why a second format at all
//!
//! [`super::checkpoint`] is the format training reads and writes: fixed-width,
//! little-endian, bit-exact, and completely opaque. That is the right trade for
//! a file the optimizer round-trips, and the wrong one for a file a person
//! wants to look at, diff, or hand to another tool. This module is the other
//! half: the same content as JSON, with the tensor SHAPES spelled out, the
//! class table and its bounds written down, and the training metadata carried
//! along.
//!
//! # Exactness
//!
//! Rust's `f64` display is the shortest decimal that round-trips, and
//! `str::parse::<f64>` is correctly rounded, so decimal text is a LOSSLESS
//! container for an `f64` — `export → import → export` is byte-identical and
//! the imported model reproduces the exporting model's energies exactly, not
//! approximately. Both are gated
//! ([`tests`](self)). A non-finite weight is refused at export rather than
//! written as `NaN`, which is not valid JSON.
//!
//! # The class table is checked on import, not trusted
//!
//! The file records every class's `bound`. Loading weights that were trained
//! against a different bound into a run that uses the registry default (or a
//! configured override) would produce a model whose every shift is scaled by
//! the wrong `tanh` width — a smooth, plausible, entirely wrong potential
//! energy surface. [`import`] refuses by name instead.
//!
//! # No serializer dependency
//!
//! The payload is a fixed schema of numbers, strings and arrays, so the writer
//! is a `String` and the reader is a 200-line recursive-descent parser. This
//! follows the precedent of [`crate::output::orbitals`], for the same reason:
//! the dependency would buy nothing that the schema does not already pin down.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{GxtbError, Result};

use super::checkpoint::CheckpointMetadata;
use super::model::{Architecture, NnModel, ReadoutMode};
use super::registry::implemented_classes;

/// The `format` string every file carries.
pub const FORMAT: &str = "gxtb-rs-nn-weights";
/// The schema version this module writes and reads (2: the MACE network with
/// the legacy layer-sum readout; 3: independent heads; 4: independent heads
/// and the `global_heads` flag — version 1 files hold the pre-MACE two-body
/// network and are refused). A version-3 file reads as a model without global
/// heads, which is what it holds.
pub const VERSION: u32 = 4;

/// The last version without the `global_heads` flag, still read.
const VERSION_WITHOUT_GLOBAL_HEADS: usize = 3;

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// Render `model` as JSON text.
///
/// # Errors
///
/// A non-finite weight: JSON has no way to spell one, and writing `NaN`
/// produces a file that every strict parser rejects while looking fine.
pub fn to_json(model: &NnModel, metadata: &CheckpointMetadata) -> Result<String> {
    for (index, value) in model.parameters.iter().enumerate() {
        if !value.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "weight {index} is {value}, which JSON cannot represent. A checkpoint with a \
                 non-finite weight is a diverged training run, not a model to export"
            )));
        }
    }
    let architecture = &model.architecture;
    let version = if architecture.readout_mode == ReadoutMode::LegacyLayerSum {
        2
    } else {
        VERSION
    };
    let mut out = String::with_capacity(32 * model.parameters.len() + 4096);
    out.push_str("{\n");
    writeln!(out, "  \"format\": \"{FORMAT}\",").expect("String write");
    writeln!(out, "  \"version\": {version},").expect("String write");
    out.push_str("  \"architecture\": {\n");
    for (key, value) in [
        ("layers", architecture.layers),
        ("lmax", architecture.lmax),
        ("hidden_lmax", architecture.hidden_lmax),
        ("correlation", architecture.correlation),
        ("channels", architecture.channels),
        ("radial_basis", architecture.radial_basis),
        ("radial_hidden", architecture.radial_hidden),
        ("radial_depth", architecture.radial_depth),
        ("readout_hidden", architecture.readout_hidden),
    ] {
        writeln!(out, "    \"{key}\": {value},").expect("String write");
    }
    writeln!(out, "    \"cutoff_bohr\": {},", number(architecture.cutoff)).expect("String write");
    if version == VERSION {
        writeln!(
            out,
            "    \"avg_neighbors\": {},",
            number(architecture.avg_neighbors)
        )
        .expect("String write");
        // Written only when set: a file without the key has no density head.
        let more = if architecture.density_head { "," } else { "" };
        writeln!(
            out,
            "    \"global_heads\": {}{more}",
            architecture.global_heads
        )
        .expect("String write");
        if architecture.density_head {
            out.push_str("    \"density_head\": true\n");
        }
    } else {
        writeln!(
            out,
            "    \"avg_neighbors\": {}",
            number(architecture.avg_neighbors)
        )
        .expect("String write");
    }
    out.push_str("  },\n");

    out.push_str("  \"species\": [");
    for (index, element) in model.species().iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write!(out, "{element}").expect("String write");
    }
    out.push_str("],\n");

    out.push_str("  \"covered_elements\": [");
    for (index, element) in model.covered_elements.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write!(out, "{element}").expect("String write");
    }
    out.push_str("],\n");

    // The class table, with the bound each head was trained against: the
    // classes this model predicts (the global ones only with global heads).
    out.push_str("  \"classes\": [\n");
    let classes: Vec<_> = implemented_classes()
        .filter(|entry| model.predicts(entry.id))
        .collect();
    for (index, entry) in classes.iter().enumerate() {
        writeln!(
            out,
            "    {{\"id\": \"{}\", \"array\": \"{}\", \"layout\": \"{:?}\", \"mechanism\": \
             \"{:?}\", \"parameterization\": \"{:?}\", \"bound\": {}}}{}",
            entry.id,
            entry.array,
            entry.layout,
            entry.mechanism,
            entry.parameterization,
            number(entry.bound),
            if index + 1 == classes.len() { "" } else { "," }
        )
        .expect("String write");
    }
    out.push_str("  ],\n");

    // The named tensors, with shapes, as views into the flat vector.
    out.push_str("  \"tensors\": [\n");
    let layout = model.tensor_layout();
    for (index, tensor) in layout.iter().enumerate() {
        write!(out, "    {{\"name\": \"{}\", \"shape\": [", tensor.name).expect("String write");
        for (k, dimension) in tensor.shape.iter().enumerate() {
            if k > 0 {
                out.push_str(", ");
            }
            write!(out, "{dimension}").expect("String write");
        }
        write!(out, "], \"offset\": {}, \"data\": [", tensor.offset).expect("String write");
        for (k, value) in model.parameters[tensor.offset..tensor.offset + tensor.len]
            .iter()
            .enumerate()
        {
            if k > 0 {
                out.push_str(", ");
            }
            out.push_str(&number(*value));
        }
        writeln!(
            out,
            "]}}{}",
            if index + 1 == layout.len() { "" } else { "," }
        )
        .expect("String write");
    }
    out.push_str("  ],\n");
    writeln!(out, "  \"parameter_count\": {},", model.parameters.len()).expect("String write");

    out.push_str("  \"metadata\": {");
    let entries = metadata.entries();
    for (index, (key, value)) in entries.iter().enumerate() {
        write!(
            out,
            "{}\n    \"{}\": \"{}\"",
            if index == 0 { "" } else { "," },
            escape(key),
            escape(value)
        )
        .expect("String write");
    }
    if entries.is_empty() {
        out.push_str("}\n");
    } else {
        out.push_str("\n  }\n");
    }
    out.push_str("}\n");
    Ok(out)
}

/// Write `model` to `path` as JSON.
pub fn export(
    model: &NnModel,
    metadata: &CheckpointMetadata,
    path: impl AsRef<Path>,
) -> Result<()> {
    let text = to_json(model, metadata)?;
    std::fs::write(path.as_ref(), text).map_err(|e| {
        GxtbError::InvalidInput(format!(
            "cannot write weights {}: {e}",
            path.as_ref().display()
        ))
    })
}

/// The shortest decimal that round-trips this `f64`.
///
/// `{}` on an `f64` is Rust's shortest round-tripping form, so parsing the
/// result back gives the SAME bits. An integral value prints without a
/// fractional part (`2` rather than `2.0`), which is still valid JSON and
/// still round-trips.
fn number(value: f64) -> String {
    let text = value.to_string();
    // `-0` and `inf`/`NaN` are the only forms that would not parse back as a
    // JSON number; non-finite values are refused before this is reached.
    text
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// A parsed JSON value — only what this schema uses.
#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    fn kind(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "a boolean",
            Json::Number(_) => "a number",
            Json::String(_) => "a string",
            Json::Array(_) => "an array",
            Json::Object(_) => "an object",
        }
    }

    fn object(&self, what: &str) -> Result<&BTreeMap<String, Json>> {
        match self {
            Json::Object(map) => Ok(map),
            other => Err(GxtbError::InvalidInput(format!(
                "weights file: {what} must be an object, got {}",
                other.kind()
            ))),
        }
    }

    fn array(&self, what: &str) -> Result<&[Json]> {
        match self {
            Json::Array(values) => Ok(values),
            other => Err(GxtbError::InvalidInput(format!(
                "weights file: {what} must be an array, got {}",
                other.kind()
            ))),
        }
    }

    fn number(&self, what: &str) -> Result<f64> {
        match self {
            Json::Number(value) => Ok(*value),
            other => Err(GxtbError::InvalidInput(format!(
                "weights file: {what} must be a number, got {}",
                other.kind()
            ))),
        }
    }

    fn string(&self, what: &str) -> Result<&str> {
        match self {
            Json::String(value) => Ok(value.as_str()),
            other => Err(GxtbError::InvalidInput(format!(
                "weights file: {what} must be a string, got {}",
                other.kind()
            ))),
        }
    }

    fn boolean(&self, what: &str) -> Result<bool> {
        match self {
            Json::Bool(value) => Ok(*value),
            other => Err(GxtbError::InvalidInput(format!(
                "weights file: {what} must be a boolean, got {}",
                other.kind()
            ))),
        }
    }
}

fn field<'a>(map: &'a BTreeMap<String, Json>, key: &str, what: &str) -> Result<&'a Json> {
    map.get(key).ok_or_else(|| {
        GxtbError::InvalidInput(format!("weights file: {what} has no '{key}' field"))
    })
}

fn usize_field(map: &BTreeMap<String, Json>, key: &str, what: &str) -> Result<usize> {
    let value = field(map, key, what)?.number(&format!("{what}.{key}"))?;
    if value < 0.0 || value.fract() != 0.0 || value > usize::MAX as f64 {
        return Err(GxtbError::InvalidInput(format!(
            "weights file: {what}.{key} = {value} is not a non-negative integer"
        )));
    }
    Ok(value as usize)
}

struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            position: 0,
        }
    }

    fn error(&self, message: &str) -> GxtbError {
        GxtbError::InvalidInput(format!(
            "weights file: {message} at byte offset {}",
            self.position
        ))
    }

    fn skip_whitespace(&mut self) {
        while self.position < self.bytes.len() {
            match self.bytes[self.position] {
                b' ' | b'\t' | b'\n' | b'\r' => self.position += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn expect(&mut self, byte: u8) -> Result<()> {
        self.skip_whitespace();
        if self.peek() == Some(byte) {
            self.position += 1;
            Ok(())
        } else {
            Err(self.error(&format!("expected '{}'", byte as char)))
        }
    }

    fn literal(&mut self, text: &str) -> Result<()> {
        if self.bytes[self.position..].starts_with(text.as_bytes()) {
            self.position += text.len();
            Ok(())
        } else {
            Err(self.error(&format!("expected '{text}'")))
        }
    }

    fn value(&mut self) -> Result<Json> {
        self.skip_whitespace();
        match self.peek() {
            None => Err(self.error("unexpected end of input")),
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b't') => {
                self.literal("true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.literal("null")?;
                Ok(Json::Null)
            }
            Some(_) => self.number(),
        }
    }

    fn object(&mut self) -> Result<Json> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.position += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_whitespace();
            let key = self.string()?;
            self.expect(b':')?;
            let value = self.value()?;
            if map.insert(key.clone(), value).is_some() {
                // A duplicate key means one of the two values is silently
                // discarded, and which one depends on the parser.
                return Err(self.error(&format!("duplicate key '{key}'")));
            }
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.position += 1,
                Some(b'}') => {
                    self.position += 1;
                    return Ok(Json::Object(map));
                }
                _ => return Err(self.error("expected ',' or '}'")),
            }
        }
    }

    fn array(&mut self) -> Result<Json> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.position += 1;
            return Ok(Json::Array(values));
        }
        loop {
            values.push(self.value()?);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.position += 1,
                Some(b']') => {
                    self.position += 1;
                    return Ok(Json::Array(values));
                }
                _ => return Err(self.error("expected ',' or ']'")),
            }
        }
    }

    fn string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let Some(byte) = self.peek() else {
                return Err(self.error("unterminated string"));
            };
            self.position += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(escape) = self.peek() else {
                        return Err(self.error("unterminated escape"));
                    };
                    self.position += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.position + 4 > self.bytes.len() {
                                return Err(self.error("truncated \\u escape"));
                            }
                            let hex =
                                std::str::from_utf8(&self.bytes[self.position..self.position + 4])
                                    .map_err(|_| self.error("invalid \\u escape"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| self.error("invalid \\u escape"))?;
                            self.position += 4;
                            out.push(
                                char::from_u32(code)
                                    .ok_or_else(|| self.error("invalid \\u code point"))?,
                            );
                        }
                        _ => return Err(self.error("unknown escape")),
                    }
                }
                _ => {
                    // Re-decode the UTF-8 sequence this byte starts.
                    let start = self.position - 1;
                    let mut end = self.position;
                    while end < self.bytes.len() && (self.bytes[end] & 0xC0) == 0x80 {
                        end += 1;
                    }
                    let piece = std::str::from_utf8(&self.bytes[start..end])
                        .map_err(|_| self.error("invalid UTF-8 in string"))?;
                    out.push_str(piece);
                    self.position = end;
                }
            }
        }
    }

    fn number(&mut self) -> Result<Json> {
        let start = self.position;
        if self.peek() == Some(b'-') {
            self.position += 1;
        }
        while let Some(byte) = self.peek() {
            match byte {
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-' => self.position += 1,
                _ => break,
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.position])
            .map_err(|_| self.error("invalid number"))?;
        let value: f64 = text
            .parse()
            .map_err(|_| self.error(&format!("invalid number '{text}'")))?;
        if !value.is_finite() {
            return Err(self.error(&format!("'{text}' is not a finite number")));
        }
        Ok(Json::Number(value))
    }

    fn finish(&mut self) -> Result<()> {
        self.skip_whitespace();
        if self.position == self.bytes.len() {
            Ok(())
        } else {
            Err(self.error("trailing content after the top-level value"))
        }
    }
}

/// Parse JSON weights text back into a model and its metadata.
///
/// The exact inverse of [`to_json`]: the architecture, the coverage, every
/// weight bit and the metadata come back unchanged.
///
/// # Errors
///
/// Malformed JSON; a wrong `format` or `version`; an architecture that does not
/// produce the stated parameter count; a tensor whose shape does not match its
/// data; a class table that disagrees with the ACTIVE registry (ids or bounds).
pub fn from_json(text: &str) -> Result<(NnModel, CheckpointMetadata)> {
    let mut parser = Parser::new(text);
    let value = parser.value()?;
    parser.finish()?;
    let root = value.object("the top level")?;

    let format = field(root, "format", "the top level")?.string("format")?;
    if format != FORMAT {
        return Err(GxtbError::InvalidInput(format!(
            "weights file: format is '{format}', expected '{FORMAT}'"
        )));
    }
    let version = usize_field(root, "version", "the top level")?;
    if version != VERSION as usize && version != VERSION_WITHOUT_GLOBAL_HEADS && version != 2 {
        return Err(GxtbError::InvalidInput(format!(
            "weights file: version {version}, this build reads {VERSION}"
        )));
    }

    let architecture_map = field(root, "architecture", "the top level")?.object("architecture")?;
    let architecture = Architecture {
        layers: usize_field(architecture_map, "layers", "architecture")?,
        lmax: usize_field(architecture_map, "lmax", "architecture")?,
        hidden_lmax: usize_field(architecture_map, "hidden_lmax", "architecture")?,
        correlation: usize_field(architecture_map, "correlation", "architecture")?,
        channels: usize_field(architecture_map, "channels", "architecture")?,
        radial_basis: usize_field(architecture_map, "radial_basis", "architecture")?,
        radial_hidden: usize_field(architecture_map, "radial_hidden", "architecture")?,
        radial_depth: usize_field(architecture_map, "radial_depth", "architecture")?,
        readout_hidden: usize_field(architecture_map, "readout_hidden", "architecture")?,
        readout_mode: if version == 2 {
            ReadoutMode::LegacyLayerSum
        } else {
            ReadoutMode::FinalIndependent
        },
        cutoff: field(architecture_map, "cutoff_bohr", "architecture")?
            .number("architecture.cutoff_bohr")?,
        avg_neighbors: field(architecture_map, "avg_neighbors", "architecture")?
            .number("architecture.avg_neighbors")?,
        global_heads: if version == VERSION as usize {
            field(architecture_map, "global_heads", "architecture")?
                .boolean("architecture.global_heads")?
        } else {
            false
        },
        density_head: match field(architecture_map, "density_head", "architecture") {
            Ok(value) => value.boolean("architecture.density_head")?,
            Err(_) => false,
        },
    };
    architecture.validate()?;
    let species = element_list(root, "species")?;
    // Seed 0: every weight is overwritten below, exactly as the binary
    // checkpoint loader does.
    let mut model = NnModel::with_species(architecture, &species, 0)?;
    if model.species() != species.as_slice() {
        return Err(GxtbError::InvalidInput(format!(
            "weights file: the species list {species:?} is not ascending and unique"
        )));
    }

    // The class table must be the one this build uses for this architecture
    // (the global classes only with global heads), bounds included.
    let classes = field(root, "classes", "the top level")?.array("classes")?;
    let active: Vec<_> = implemented_classes()
        .filter(|entry| model.predicts(entry.id))
        .collect();
    if classes.len() != active.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "weights file: class table".to_string(),
            expected: format!("{} classes", active.len()),
            actual: format!("{} classes", classes.len()),
        });
    }
    for (stored, entry) in classes.iter().zip(active.iter()) {
        let map = stored.object("a class entry")?;
        let id = field(map, "id", "a class entry")?.string("class id")?;
        if id != entry.id {
            return Err(GxtbError::InvalidInput(format!(
                "weights file: class {id} where this build has {}; the head order is the \
                 registry order, so a different table would put every head on the wrong class",
                entry.id
            )));
        }
        let bound = field(map, "bound", "a class entry")?.number("class bound")?;
        if bound.to_bits() != entry.bound.to_bits() {
            return Err(GxtbError::InvalidInput(format!(
                "weights file: class '{id}' was trained with bound {bound} but this run uses \
                 {}. The bounded shift is B(x) = s*tanh(c*x/s), so loading the weights under a \
                 different s rescales every shift of that class into a smooth, plausible and \
                 wrong potential energy surface. Configure the same [train.bounds] override, or \
                 retrain",
                entry.bound
            )));
        }
    }

    let covered_elements = element_list(root, "covered_elements")?;

    let parameter_count = usize_field(root, "parameter_count", "the top level")?;
    if parameter_count != model.parameters.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "weights file".to_string(),
            expected: format!(
                "{} parameters for this architecture",
                model.parameters.len()
            ),
            actual: format!("{parameter_count} parameters"),
        });
    }

    let tensors = field(root, "tensors", "the top level")?.array("tensors")?;
    let layout = model.tensor_layout();
    if tensors.len() != layout.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "weights file: tensor list".to_string(),
            expected: format!("{} tensors", layout.len()),
            actual: format!("{} tensors", tensors.len()),
        });
    }
    let mut written = vec![false; model.parameters.len()];
    for (stored, spec) in tensors.iter().zip(layout.iter()) {
        let map = stored.object("a tensor")?;
        let name = field(map, "name", "a tensor")?.string("tensor name")?;
        if name != spec.name {
            return Err(GxtbError::InvalidInput(format!(
                "weights file: tensor '{name}' where this architecture has '{}'",
                spec.name
            )));
        }
        let shape = field(map, "shape", "a tensor")?.array("tensor shape")?;
        let stored_shape: Result<Vec<usize>> = shape
            .iter()
            .map(|value| {
                let dimension = value.number("a tensor dimension")?;
                if dimension < 0.0 || dimension.fract() != 0.0 {
                    return Err(GxtbError::InvalidInput(format!(
                        "weights file: tensor '{name}' has a non-integer dimension {dimension}"
                    )));
                }
                Ok(dimension as usize)
            })
            .collect();
        if stored_shape? != spec.shape {
            return Err(GxtbError::InvalidInput(format!(
                "weights file: tensor '{name}' has a shape this architecture does not produce; \
                 expected {:?}",
                spec.shape
            )));
        }
        let data = field(map, "data", "a tensor")?.array("tensor data")?;
        if data.len() != spec.len {
            return Err(GxtbError::DimensionMismatch {
                context: format!("weights file: tensor '{name}'"),
                expected: format!("{} values", spec.len),
                actual: format!("{} values", data.len()),
            });
        }
        for (index, value) in data.iter().enumerate() {
            let slot = spec.offset + index;
            model.parameters[slot] = value.number("a weight")?;
            written[slot] = true;
        }
    }
    if let Some(index) = written.iter().position(|done| !done) {
        return Err(GxtbError::InvalidInput(format!(
            "weights file: parameter {index} is not covered by any tensor, so it would keep the \
             zero-initialized value while the file looked complete"
        )));
    }
    model.covered_elements = covered_elements;

    let mut metadata = CheckpointMetadata::default();
    if let Some(stored) = root.get("metadata") {
        for (key, value) in stored.object("metadata")? {
            metadata.set(key, value.string("a metadata value")?);
        }
    }
    Ok((model, metadata))
}

/// An array of atomic numbers at `key` of the top level.
fn element_list(root: &BTreeMap<String, Json>, key: &str) -> Result<Vec<u8>> {
    let values = field(root, key, "the top level")?.array(key)?;
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        let element = value.number("an element")?;
        if !(1.0..=118.0).contains(&element) || element.fract() != 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "weights file: {key} entry {element} is not an atomic number"
            )));
        }
        out.push(element as u8);
    }
    Ok(out)
}

/// Read JSON weights from `path`.
pub fn import(path: impl AsRef<Path>) -> Result<(NnModel, CheckpointMetadata)> {
    let text = std::fs::read_to_string(path.as_ref()).map_err(|e| {
        GxtbError::InvalidInput(format!(
            "cannot read weights {}: {e}",
            path.as_ref().display()
        ))
    })?;
    from_json(&text)
}

#[cfg(test)]
mod tests;
