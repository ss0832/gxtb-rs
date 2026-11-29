// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! Generate portable standard arrays from the verified offline manifest.
//! Each data file is identified by source and SHA-256 in `data/parameters/manifest.json`.
//! See `docs/axtb-parameter-migration.md` for the upstream revisions and transformations.
//! The generated files follow Cargo's [build script contract](https://doc.rust-lang.org/cargo/reference/build-scripts.html).

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::{fs, io, path::Path};

#[path = "../src/solvation/elements.rs"]
mod elements;

const HEADER: &str =
    "// SPDX-License-Identifier: GPL-3.0-or-later\n// This file is part of gxtb-rs.\n";

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn encode_table(text: &str, arrays: &mut BTreeMap<String, (String, Vec<u8>)>) -> io::Result<()> {
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line == "name\tkind\tindex0\tvalue" {
            continue;
        }
        let fields: Vec<_> = line.split('\t').collect();
        let [name, kind, index, value] = fields.as_slice() else {
            return Err(invalid(format!("invalid parameter row: {line}")));
        };
        let (stored_kind, bytes) = arrays
            .entry((*name).to_owned())
            .or_insert_with(|| ((*kind).into(), Vec::new()));
        let width = match *kind {
            "float64" => 8,
            "int32" => 4,
            _ => return Err(invalid(format!("unknown type: {kind}"))),
        };
        let index: usize = index.parse().map_err(|_| invalid("invalid array index"))?;
        if stored_kind != kind || index != bytes.len() / width {
            return Err(invalid(format!(
                "inconsistent type or index in {name}[{index}]"
            )));
        }
        match *kind {
            "float64" => bytes.extend_from_slice(
                &value
                    .parse::<f64>()
                    .map_err(|_| invalid("invalid float64"))?
                    .to_le_bytes(),
            ),
            _ => bytes.extend_from_slice(
                &value
                    .parse::<i32>()
                    .map_err(|_| invalid("invalid int32"))?
                    .to_le_bytes(),
            ),
        }
    }
    Ok(())
}

type Arrays = BTreeMap<String, (String, Vec<u8>)>;

// CPCM-X v1.1.0 DB/gtb surfaces use angstrom, square angstrom and
// elementary charges per square angstrom. Owners in the input are one-based.
fn encode_surface(text: &str) -> io::Result<Arrays> {
    let mut numbers = Vec::new();
    let mut positions = Vec::new();
    let mut owners = Vec::new();
    let mut segments = Vec::new();
    let append_coordinates = |output: &mut Vec<u8>, fields: &[&str]| -> io::Result<()> {
        for &field in fields {
            let value: f64 = field.parse().map_err(|_| invalid("invalid surface value"))?;
            output.extend_from_slice(&value.to_le_bytes());
        }
        Ok(())
    };
    for line in text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let fields: Vec<_> = line.split('\t').collect();
        let index = fields.get(1).and_then(|v| v.parse::<i32>().ok())
            .ok_or_else(|| invalid(format!("invalid surface index: {line}")))?;
        match fields.as_slice() {
            ["atom", _, symbol, xyz @ ..] if xyz.len() == 3 && index as usize == numbers.len() / 4 + 1 => {
                let z = elements::element_number(symbol).ok_or_else(|| invalid(format!("unknown surface element: {symbol}")))?;
                numbers.extend_from_slice(&i32::from(z).to_le_bytes());
                append_coordinates(&mut positions, xyz)?;
            }
            ["segment", _, row @ ..] if row.len() == 5 && index > 0 && index as usize <= numbers.len() / 4 => {
                owners.extend_from_slice(&(index - 1).to_le_bytes());
                append_coordinates(&mut segments, row)?;
            }
            _ => return Err(invalid(format!("invalid surface record: {line}"))),
        }
    }
    if owners.is_empty() { return Err(invalid("empty solvent surface")); }
    Ok(BTreeMap::from([
        ("atomic_numbers".into(), ("int32".into(), numbers)),
        ("atom_positions".into(), ("float64".into(), positions)),
        ("owners".into(), ("int32".into(), owners)),
        ("segments".into(), ("float64".into(), segments)),
    ]))
}

fn write_group(name: &str, arrays: Arrays, packed: &mut Vec<u8>, inventory: &mut String) {
    writeln!(
        inventory,
        "EmbeddedGroup {{ name: {name:?}, store: OnceLock::new(), arrays: &["
    )
    .unwrap();
    for (symbol, (kind, values)) in arrays {
        let start = packed.len();
        packed.extend(values);
        let end = packed.len();
        let variant = if kind == "float64" {
            "Float64"
        } else {
            "Int32"
        };
        writeln!(
            inventory,
            "({symbol:?}, ArrayKind::{variant}, {start}, {end}),"
        )
        .unwrap();
    }
    inventory.push_str("]},\n");
}

pub fn generate(root: &Path, out: &Path) -> io::Result<()> {
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    let files = manifest["files"]
        .as_object()
        .ok_or_else(|| invalid("missing parameter file inventory"))?;
    let mut groups: BTreeMap<String, Arrays> = BTreeMap::new();
    let mut inventory = String::from(HEADER);
    inventory.push_str("static EMBEDDED_TABLES: &[(&str, &[u8])] = &[\n");
    let assets = out.join("parameter-assets");
    fs::create_dir_all(&assets)?;
    for (name, spec) in files {
        let relative = Path::new(name);
        if !relative
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Err(invalid(format!("invalid manifest path: {name}")));
        }
        let bytes = fs::read(root.join(relative))?;
        if Some(format!("{:x}", Sha256::digest(&bytes)).as_str()) != spec["sha256"].as_str() {
            return Err(invalid(format!("parameter SHA-256 mismatch: {name}")));
        }
        if matches!(relative.parent(), Some(parent) if parent == Path::new("") || parent == Path::new("solvation"))
            && relative.extension().is_some_and(|ext| ext == "tsv")
        {
            let group = if relative.parent() == Some(Path::new("")) {
                ""
            } else {
                name.as_str()
            };
            let arrays = groups.entry(group.to_owned()).or_default();
            encode_table(
                std::str::from_utf8(&bytes).map_err(|_| invalid("invalid parameter text"))?,
                arrays,
            )?;
        } else if relative.parent() == Some(Path::new("solvation/cosmors/segments")) {
            let text = std::str::from_utf8(&bytes).map_err(|_| invalid("invalid solvent surface text"))?;
            groups.insert(name.to_owned(), encode_surface(text)?);
        } else {
            let file = assets.join(relative);
            fs::create_dir_all(
                file.parent()
                    .ok_or_else(|| invalid("missing asset directory"))?,
            )?;
            fs::write(file, bytes)?;
            writeln!(inventory, "({name:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/parameter-assets/\", {name:?}))),").unwrap();
        }
    }
    inventory.push_str("];\n");
    writeln!(
        inventory,
        "static EMBEDDED_GROUPS: [EmbeddedGroup; {}] = [",
        groups.len()
    )
    .unwrap();
    let mut packed = Vec::new();
    if !groups.contains_key("") {
        return Err(invalid("the manifest has no standard parameter arrays"));
    }
    for (name, arrays) in groups {
        write_group(&name, arrays, &mut packed, &mut inventory);
    }
    inventory.push_str("];\n");
    fs::write(out.join("standard-parameters.bin"), packed)?;
    fs::write(out.join("standard-parameters.rs"), inventory)?;
    Ok(())
}
