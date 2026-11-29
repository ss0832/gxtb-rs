// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! Generate the verified library defaults and stage the canonical sources
//! for [Maturin's OUT_DIR include rule](https://www.maturin.rs/config.html).

use std::{env, fs, io, path::Path};

#[path = "build/parameters.rs"]
mod parameters;

fn copy_asset_tree(source: &Path, destination: &Path) -> io::Result<()> {
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let name = entry.file_name();
        let path = entry.path();
        if name.to_string_lossy().starts_with('.')
            || name == "__pycache__"
            || path.extension().is_some_and(|ext| ext == "pyc")
        {
            continue;
        }
        let target = destination.join(name);
        let kind = entry.file_type()?;
        if kind.is_dir() {
            copy_asset_tree(&path, &target)?;
        } else if kind.is_file() {
            fs::copy(path, &target)?;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported package asset: {}", path.display()),
            ));
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/parameters.rs");
    println!("cargo:rerun-if-changed=src/solvation/elements.rs");
    let source = Path::new("data/parameters");
    println!("cargo:rerun-if-changed={}", source.display());
    let out = env::var_os("OUT_DIR").expect("Cargo supplies OUT_DIR");
    parameters::generate(source, Path::new(&out))?;
    if env::var_os("CARGO_FEATURE_PYTHON").is_some() {
        let docs = Path::new("docs");
        println!("cargo:rerun-if-changed={}", docs.display());
        for source in [source, docs] {
            let destination = Path::new(&out).join(source);
            if destination.exists() {
                fs::remove_dir_all(&destination)?;
            }
            copy_asset_tree(source, &destination)?;
        }
    }
    Ok(())
}
