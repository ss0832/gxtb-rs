// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! Standard parameter arrays and lazily accessed solvent assets.
use super::{ParameterArray, ParameterStore};
use crate::error::{GxtbError, Result};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Clone, Copy)]
enum ArrayKind {
    Float64,
    Int32,
}

include!(concat!(env!("OUT_DIR"), "/standard-parameters.rs"));

struct EmbeddedGroup {
    name: &'static str,
    arrays: &'static [(&'static str, ArrayKind, usize, usize)],
    store: OnceLock<ParameterStore>,
}

static PACKED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/standard-parameters.bin"));

impl EmbeddedGroup {
    fn load(&self) -> ParameterStore {
        self.store
            .get_or_init(|| {
                let arrays = self
                    .arrays
                    .iter()
                    .map(|&(name, kind, start, end)| {
                        let bytes = &PACKED[start..end];
                        let array = match kind {
                            ArrayKind::Float64 => ParameterArray::Float64(
                                bytes
                                    .chunks_exact(8)
                                    .map(|word| {
                                        f64::from_le_bytes(word.try_into().expect("binary64 word"))
                                    })
                                    .collect(),
                            ),
                            ArrayKind::Int32 => ParameterArray::Int32(
                                bytes
                                    .chunks_exact(4)
                                    .map(|word| {
                                        i32::from_le_bytes(word.try_into().expect("int32 word"))
                                    })
                                    .collect(),
                            ),
                        };
                        (name.to_owned(), array)
                    })
                    .collect();
                ParameterStore {
                    arrays: std::sync::Arc::new(arrays),
                }
            })
            .clone()
    }
}

impl ParameterStore {
    /// Standard g-xTB data. The immutable allocation is shared until a caller edits a value.
    pub fn standard() -> Self {
        EMBEDDED_GROUPS[0].load()
    }
}

/// Source of the calculation parameters, with an optional subpath for individual assets.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ParameterSource {
    Standard(PathBuf),
    External(PathBuf),
}

impl<P: AsRef<Path>> From<P> for ParameterSource {
    fn from(path: P) -> Self {
        Self::External(path.as_ref().to_owned())
    }
}

impl From<&ParameterSource> for ParameterSource {
    fn from(source: &ParameterSource) -> Self {
        source.clone()
    }
}

impl ParameterSource {
    /// Select an explicit path, GXTB_PARAMS, or the embedded defaults in that order.
    pub fn resolve(explicit: Option<&Path>) -> Result<Self> {
        let path = explicit.map(Path::to_owned).or_else(|| {
            std::env::var_os("GXTB_PARAMS")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        });
        match path {
            Some(path) if path.is_file() => Ok(Self::External(path)),
            Some(path)
                if path.is_dir()
                    && std::fs::read_dir(&path)?.any(|entry| {
                        entry.is_ok_and(|e| {
                            e.path().extension().is_some_and(|ext| ext == "tsv")
                                && e.path().is_file()
                        })
                    }) =>
            {
                Ok(Self::External(path))
            }
            Some(path) => Err(GxtbError::InvalidInput(format!(
                "cannot read the parameter directory or TSV file {}",
                path.display()
            ))),
            None => Ok(Self::Standard(PathBuf::new())),
        }
    }

    pub(crate) fn join(&self, relative: impl AsRef<Path>) -> Self {
        match self {
            Self::Standard(path) => Self::Standard(path.join(relative)),
            Self::External(path) => Self::External(path.join(relative)),
        }
    }

    /// A standalone fitted TSV overrides the electronic parameters. A sibling
    /// solvent tree can override the solvent data independently.
    pub(crate) fn solvation(&self) -> Self {
        if let Self::External(path) = self {
            if path.is_file() {
                let sibling = path.with_file_name("solvation");
                return if sibling.exists() {
                    Self::External(sibling)
                } else {
                    Self::Standard(PathBuf::from("solvation"))
                };
            }
        }
        self.join("solvation")
    }

    pub(crate) fn path(&self) -> &Path {
        match self {
            Self::Standard(p) | Self::External(p) => p,
        }
    }

    pub(crate) fn read_text(&self) -> std::io::Result<Cow<'static, str>> {
        match self {
            Self::External(path) => std::fs::read_to_string(path).map(Cow::Owned),
            Self::Standard(path) => {
                let name = path.to_string_lossy().replace('\\', "/");
                let index = EMBEDDED_TABLES
                    .binary_search_by_key(&name.as_str(), |(key, _)| *key)
                    .map_err(|_| {
                        std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            format!("unknown embedded parameter asset: {name}"),
                        )
                    })?;
                std::str::from_utf8(EMBEDDED_TABLES[index].1)
                    .map(Cow::Borrowed)
                    .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))
            }
        }
    }

    pub fn load(&self) -> Result<ParameterStore> {
        match self {
            Self::Standard(path) if path.as_os_str().is_empty() => Ok(ParameterStore::standard()),
            Self::Standard(path) => {
                let name = path.to_string_lossy().replace('\\', "/");
                let index = EMBEDDED_GROUPS
                    .binary_search_by_key(&name.as_str(), |group| group.name)
                    .map_err(|_| {
                        GxtbError::InvalidInput(format!("unknown embedded parameter group: {name}"))
                    })?;
                Ok(EMBEDDED_GROUPS[index].load())
            }
            Self::External(path) => ParameterStore::from_path(path),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_same_arrays(first: &ParameterStore, second: &ParameterStore) {
        assert_eq!(
            first.names().collect::<Vec<_>>(),
            second.names().collect::<Vec<_>>()
        );
        for name in first.names() {
            match (first.get(name).unwrap(), second.get(name).unwrap()) {
                (ParameterArray::Float64(a), ParameterArray::Float64(b)) => {
                    assert_eq!(a.len(), b.len(), "{name}");
                    for (i, (a, b)) in a.iter().zip(b).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{name}[{i}]");
                    }
                }
                (ParameterArray::Int32(a), ParameterArray::Int32(b)) => assert_eq!(a, b, "{name}"),
                _ => panic!("type differs for {name}"),
            }
        }
    }

    #[test]
    fn embedded_tables_match_the_external_sources_bit_for_bit() {
        let canonical = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/parameters");
        let standard = ParameterStore::standard();
        assert_same_arrays(&standard, &ParameterStore::from_path(&canonical).unwrap());
        let root = ParameterSource::Standard(PathBuf::new());
        for entry in std::fs::read_dir(canonical.join("solvation")).unwrap() {
            let path = entry.unwrap().path();
            if path.is_file() {
                let subpath = path.strip_prefix(&canonical).unwrap();
                assert_same_arrays(
                    &root.join(subpath).load().unwrap(),
                    &ParameterStore::from_path(path).unwrap(),
                );
            }
        }
    }

    #[test]
    fn concurrent_defaults_share_storage_and_fitting_edits_are_isolated() {
        let standard = ParameterStore::standard();
        let name = standard
            .names()
            .find(|name| standard.float_array(name).is_ok())
            .unwrap();
        let value = standard.float_at(name, 0).unwrap();
        std::thread::scope(|scope| {
            let workers: Vec<_> = (1..=4)
                .map(|i| {
                    scope.spawn({
                        let standard = &standard;
                        move || {
                            let mut local = ParameterStore::standard();
                            assert!(std::sync::Arc::ptr_eq(&standard.arrays, &local.arrays));
                            local.set_float_at(name, 0, f64::from(i)).unwrap();
                            assert_eq!(local.float_at(name, 0).unwrap(), f64::from(i));
                            assert_eq!(
                                standard.float_at(name, 0).unwrap().to_bits(),
                                value.to_bits()
                            );
                        }
                    })
                })
                .collect();
            for worker in workers {
                worker.join().unwrap();
            }
        });
    }
}
