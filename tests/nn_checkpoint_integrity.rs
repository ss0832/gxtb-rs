// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! A damaged GXNN checkpoint is refused, whatever part of it is damaged.
//!
//! The bytes are written here field by field from the format's description, not
//! with the library's writer, so that a mistake shared by writer and reader
//! would show.

use gxtb_rs::nn::{
    checkpoint::{self, CheckpointMetadata},
    model::{Architecture, MAX_DEPTH, MAX_WIDTH, NnModel},
};

/// The fields of a file, each as it stands in the file.
#[derive(Clone)]
struct Fields {
    magic: [u8; 8],
    /// layers, lmax, hidden_lmax, correlation, channels, radial_basis,
    /// radial_hidden, radial_depth, readout_hidden, global_heads.
    dimensions: [u32; 10],
    cutoff: f64,
    neighbours: f64,
    species: Vec<u8>,
    covered: Vec<u8>,
    declared: u64,
    weights: Vec<f64>,
    metadata: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Fields {
    fn of(model: &NnModel, magic: &[u8; 8]) -> Self {
        let a = &model.architecture;
        Self {
            magic: *magic,
            dimensions: [
                a.layers,
                a.lmax,
                a.hidden_lmax,
                a.correlation,
                a.channels,
                a.radial_basis,
                a.radial_hidden,
                a.radial_depth,
                a.readout_hidden,
                usize::from(a.global_heads),
            ]
            .map(|value| value as u32),
            cutoff: a.cutoff,
            neighbours: a.avg_neighbors,
            species: model.species().to_vec(),
            covered: model.covered_elements.clone(),
            declared: model.parameters.len() as u64,
            weights: model.parameters.clone(),
            metadata: vec![(b"name".to_vec(), b"test".to_vec())],
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = self.magic.to_vec();
        for value in self.dimensions {
            out.extend(value.to_le_bytes());
        }
        out.extend(self.cutoff.to_le_bytes());
        out.extend(self.neighbours.to_le_bytes());
        for list in [&self.species, &self.covered] {
            out.extend((list.len() as u32).to_le_bytes());
            out.extend(list);
        }
        out.extend(self.declared.to_le_bytes());
        for value in &self.weights {
            if &self.magic == b"GXNNv006" {
                out.extend((*value as f32).to_le_bytes());
            } else {
                out.extend(value.to_le_bytes());
            }
        }
        out.extend((self.metadata.len() as u32).to_le_bytes());
        for text in self.metadata.iter().flat_map(|(key, value)| [key, value]) {
            out.extend((text.len() as u32).to_le_bytes());
            out.extend(text);
        }
        out
    }
}

fn small_model() -> NnModel {
    NnModel::with_species(
        Architecture {
            layers: 2,
            lmax: 1,
            hidden_lmax: 0,
            correlation: 2,
            channels: 2,
            radial_basis: 3,
            radial_hidden: 2,
            radial_depth: 1,
            readout_hidden: 2,
            ..Architecture::lite()
        },
        &[1, 8],
        7,
    )
    .expect("model")
}

const FORMATS: [&[u8; 8]; 2] = [b"GXNNv005", b"GXNNv006"];

fn refusal(fields: &Fields) -> String {
    match checkpoint::load_bytes(&fields.bytes()) {
        Ok(_) => panic!("a damaged checkpoint was read"),
        Err(error) => error.to_string(),
    }
}

/// The control of every test below: the undamaged bytes load, and give the
/// weights that were put in (rounded once in the compact format).
#[test]
fn bytes_written_from_the_format_description_load() {
    let model = small_model();
    for magic in FORMATS {
        let (loaded, metadata) =
            checkpoint::load_bytes(&Fields::of(&model, magic).bytes()).expect("undamaged");
        assert_eq!(loaded.species(), model.species());
        assert_eq!(loaded.covered_elements, model.covered_elements);
        assert_eq!(metadata.get("name"), Some("test"));
        for (&read, &written) in loaded.parameters.iter().zip(&model.parameters) {
            let expected = if magic == b"GXNNv006" {
                f64::from(written as f32)
            } else {
                written
            };
            assert_eq!(read.to_bits(), expected.to_bits());
        }
    }
}

/// Every proper prefix is refused, and so is anything after the end.
#[test]
fn a_file_cut_or_continued_anywhere_is_refused() {
    let model = small_model();
    for magic in FORMATS {
        let bytes = Fields::of(&model, magic).bytes();
        for length in 0..bytes.len() {
            assert!(
                checkpoint::load_bytes(&bytes[..length]).is_err(),
                "a file cut after {length} of {} bytes was read",
                bytes.len()
            );
        }
        for extra in [&b"\0"[..], &bytes] {
            let error = checkpoint::load_bytes(&[&bytes, extra].concat())
                .expect_err("trailing bytes")
                .to_string();
            assert!(error.contains("goes on after its end"), "{error}");
        }
    }
}

/// One bad weight among good ones, at the first, a middle and the last place.
#[test]
fn a_weight_that_is_not_a_number_is_refused_by_reader_and_writer() {
    let model = small_model();
    let last = model.parameters.len() - 1;
    for index in [0, last / 2, last] {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for magic in FORMATS {
                let mut fields = Fields::of(&model, magic);
                fields.weights[index] = value;
                let error = refusal(&fields);
                assert!(error.contains(&format!("weight {index} is")), "{error}");
            }
            let mut damaged = model.clone();
            damaged.parameters[index] = value;
            let path = std::env::temp_dir().join(format!(
                "gxtb_nn_integrity_{}_{index}_{value}.gxnn",
                std::process::id()
            ));
            checkpoint::save(&model, &path).expect("good file");
            assert!(checkpoint::save(&damaged, &path).is_err());
            assert!(
                checkpoint::save_compact(&damaged, &CheckpointMetadata::default(), &path).is_err()
            );
            let kept = checkpoint::load(&path).expect("the good file must survive");
            assert_eq!(kept.parameters, model.parameters);
            std::fs::remove_file(&path).expect("scratch file");
        }
    }
}

/// A count far above what the file holds must be an error, not an allocation:
/// 2^32 bytes of species, 2^64 weights, 4 GiB of metadata.
#[test]
fn a_count_larger_than_the_file_is_refused_before_memory_is_reserved() {
    let model = small_model();
    let good = Fields::of(&model, FORMATS[0]);
    let bytes = good.bytes();
    let species_at = 8 + 4 * 10 + 16;
    let covered_at = species_at + 4 + good.species.len();
    let entry_at = bytes.len() - (4 + 4 + 4 + 4);
    for at in [species_at, covered_at, entry_at] {
        let mut damaged = bytes.clone();
        damaged[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let error = checkpoint::load_bytes(&damaged)
            .expect_err("count")
            .to_string();
        assert!(error.contains("bytes can hold"), "{error}");
    }
    for declared in [u64::MAX, u64::MAX / 8 + 1, 1 << 40] {
        let error = refusal(&Fields {
            declared,
            ..good.clone()
        });
        assert!(error.contains("bytes can hold"), "{error}");
    }
    for declared in [good.declared - 1, good.declared + 1] {
        let error = refusal(&Fields {
            declared,
            ..good.clone()
        });
        assert!(
            error.contains("parameters for this architecture"),
            "{error}"
        );
    }
}

/// Each dimension alone, at zero, one above its limit and at the largest value
/// the field holds. The limits themselves pass the check of the dimension and
/// fail on the number of weights.
#[test]
fn each_dimension_is_checked_by_itself() {
    let good = Fields::of(&small_model(), FORMATS[0]);
    let limits = [
        ("layers", MAX_DEPTH),
        ("lmax", 3),
        ("hidden_lmax", 1),
        ("correlation", 3),
        ("channels", MAX_WIDTH),
        ("radial_basis", MAX_WIDTH),
        ("radial_hidden", MAX_WIDTH),
        ("radial_depth", MAX_DEPTH),
        ("readout_hidden", MAX_WIDTH),
        ("global_heads", 1),
    ];
    for (index, (name, limit)) in limits.into_iter().enumerate() {
        let with = |value: u32| {
            let mut fields = good.clone();
            fields.dimensions[index] = value;
            fields
        };
        for value in [limit as u32 + 1, u32::MAX] {
            let error = refusal(&with(value));
            assert!(error.contains(name), "{name} = {value}: {error}");
        }
        if !["lmax", "hidden_lmax", "global_heads"].contains(&name) {
            let error = refusal(&with(0));
            assert!(error.contains(name), "{name} = 0: {error}");
        }
        if good.dimensions[index] != limit as u32 {
            let error = refusal(&with(limit as u32));
            assert!(
                error.contains("parameters for this architecture"),
                "{name} = {limit}: {error}"
            );
        }
    }
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            refusal(&Fields {
                cutoff: value,
                ..good.clone()
            })
            .contains("cutoff")
        );
        assert!(
            refusal(&Fields {
                neighbours: value,
                ..good.clone()
            })
            .contains("avg_neighbors")
        );
    }
}

/// The element lists: outside the table, unsorted, repeated, empty, and an
/// element called trained that has no weights.
#[test]
fn an_element_list_that_does_not_fit_the_weights_is_refused() {
    let good = Fields::of(&small_model(), FORMATS[0]);
    for species in [vec![0, 8], vec![1, 104], vec![8, 1], vec![1, 1], vec![]] {
        let covered = Vec::new();
        refusal(&Fields {
            species,
            covered,
            ..good.clone()
        });
    }
    let error = refusal(&Fields {
        covered: vec![1, 6],
        ..good.clone()
    });
    assert!(error.contains("element 6"), "{error}");
    // Fewer trained elements than weights is a normal model.
    let fewer = Fields {
        covered: vec![8],
        ..good
    };
    let (model, _) = checkpoint::load_bytes(&fewer.bytes()).expect("a subset is allowed");
    assert_eq!(model.covered_elements, [8]);
}

#[test]
fn metadata_that_is_not_text_is_refused() {
    let mut fields = Fields::of(&small_model(), FORMATS[0]);
    fields.metadata = vec![(b"name".to_vec(), vec![0xff, 0xfe])];
    assert!(refusal(&fields).contains("UTF-8"));
}
