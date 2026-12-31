// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §11 (periodic NN-xTB): the equivariant network's PERIODIC neighbour graph.
//!
//! Before periodic NN-xTB the network built a molecular neighbour list and `--nn` refused
//! a cell, because a periodic system described by a molecular graph is not
//! unavailable — it is WRONG, and it still returns a number. Periodic NN-xTB enumerates
//! every lattice image of every atom within `rc` (no minimum-image convention:
//! `rc` is 5 Å ≈ 9.45 bohr and a cell edge is routinely shorter than `2·rc`),
//! carries the image translation on the edge, and differentiates it with the
//! translation held constant — so a force on an image lands on its home atom.
//!
//! The five gates below are the five ways that can be wrong:
//!
//! | gate | what it would catch |
//! |---|---|
//! | large-box limit | an image enumeration that changes the answer where it must not |
//! | supercell replication | a graph that is periodic in its loop bounds but not in its physics |
//! | translation / rotation under the cell | equivariance broken by the image translations |
//! | the `dΔp/dR` reverse pass | a reverse pass that forgot the translation, or that scattered an image force onto the wrong atom |
//! | more edges than the molecular graph | images that are enumerated and then all discarded — every other gate would still pass |
//!
//! The last one is the non-vacuity leg and it is not decoration: gates 1–4 are
//! all satisfied EXACTLY by a graph that silently ignores every image.

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::layers::SplitMix64;
use gxtb_rs::nn::{Architecture, NnModel, NnParameterShifts, implemented_classes};
use gxtb_rs::periodic::Lattice;

/// A small but genuinely equivariant architecture.
///
/// `lmax = 2` and two layers, so the `l > 0` tensor-product paths and the
/// invariant readout are both exercised; the widths are the smallest that keep
/// the readout non-degenerate. `cutoff = 5.0` bohr against the 4-bohr cells
/// below is the point of the whole exercise: `rc > a/2`, so the minimum image
/// is NOT the only neighbour.
fn architecture() -> Architecture {
    Architecture {
        layers: 2,
        lmax: 2,
        hidden_lmax: 1,
        correlation: 3,
        channels: 5,
        radial_basis: 4,
        cutoff: 5.0,
        radial_hidden: 6,
        radial_depth: 1,
        readout_hidden: 7,
        readout_mode: gxtb_rs::nn::model::ReadoutMode::FinalIndependent,
        avg_neighbors: 8.0,
        // The global heads are inactive under a cell (a unit-cell sum is not
        // supercell-invariant), so the molecular large-box comparisons below
        // are between the per-atom outputs; the inactivity itself is gated in
        // `nn::model`.
        global_heads: false,
        density_head: false,
    }
}

/// A model whose outputs are actually non-zero.
///
/// `NnModel::new` starts with a zeroed readout output layer — an untrained
/// model predicts EXACTLY zero, which would make every comparison below
/// `0 == 0`. The draws are scaled to `±0.35` so the accumulated features stay
/// `O(1)`: the supercell gate compares two different summation ORDERS of the
/// same edges, and its floor is `n_edges · ε · |feature|`.
fn randomized_model(seed: u64) -> NnModel {
    randomized_model_scaled(seed, 0.35)
}

/// [`randomized_model`] at an explicit weight scale.
///
/// The invariance gates want SMALL weights (their floor is the
/// summation-reorder error `n_edges·ε·|feature|`); the derivative gate wants
/// LARGE ones, because its floor is the central difference's `|f|·ε/h` and a
/// bigger signal pushes the residual further above it. One knob, both uses,
/// each stated where it is chosen.
fn randomized_model_scaled(seed: u64, scale: f64) -> NnModel {
    let mut model = NnModel::new(architecture(), seed).expect("model");
    let mut rng = SplitMix64::new(seed ^ 0x5151_5151);
    for slot in model.parameters.iter_mut() {
        *slot = scale * rng.next_symmetric();
    }
    model
}

/// The primitive fixture: two elements in a 4-bohr cube, so `rc = 5 > a`.
fn primitive_atoms() -> Vec<Atom> {
    vec![
        Atom {
            atomic_number: 6,
            position: [0.25, 0.5, 0.75],
        },
        Atom {
            atomic_number: 1,
            position: [1.75, 2.25, 1.5],
        },
    ]
}

const PRIMITIVE_EDGE: f64 = 4.0;

fn primitive_cell() -> Molecule {
    let mut molecule = Molecule::new(primitive_atoms(), 0).expect("primitive");
    molecule.set_cell(Some(
        Lattice::new([
            [PRIMITIVE_EDGE, 0.0, 0.0],
            [0.0, PRIMITIVE_EDGE, 0.0],
            [0.0, 0.0, PRIMITIVE_EDGE],
        ])
        .expect("cell"),
    ));
    molecule
}

/// An `n1 × n2 × n3` replica of [`primitive_cell`].
///
/// Atom ordering is `(copy, atom)` with `copy` running `n1` fastest — recorded
/// here because the invariance gate indexes by it, and a mismatched map would
/// compare the wrong pair of atoms and fail for a reason that has nothing to do
/// with the graph.
fn supercell(n1: usize, n2: usize, n3: usize) -> Molecule {
    let base = primitive_atoms();
    let mut atoms = Vec::with_capacity(base.len() * n1 * n2 * n3);
    for k3 in 0..n3 {
        for k2 in 0..n2 {
            for k1 in 0..n1 {
                for atom in &base {
                    atoms.push(Atom {
                        atomic_number: atom.atomic_number,
                        position: [
                            atom.position[0] + PRIMITIVE_EDGE * k1 as f64,
                            atom.position[1] + PRIMITIVE_EDGE * k2 as f64,
                            atom.position[2] + PRIMITIVE_EDGE * k3 as f64,
                        ],
                    });
                }
            }
        }
    }
    let mut molecule = Molecule::new(atoms, 0).expect("supercell");
    molecule.set_cell(Some(
        Lattice::new([
            [PRIMITIVE_EDGE * n1 as f64, 0.0, 0.0],
            [0.0, PRIMITIVE_EDGE * n2 as f64, 0.0],
            [0.0, 0.0, PRIMITIVE_EDGE * n3 as f64],
        ])
        .expect("supercell cell"),
    ));
    molecule
}

/// Water at its molecular geometry (bohr).
fn water_atoms() -> Vec<Atom> {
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
    ]
}

/// Largest `|Δp_a − Δp_b|` over every class and slot, with an explicit
/// per-slot index map.
fn worst_difference(
    a: &NnParameterShifts,
    b: &NnParameterShifts,
    slot_of: impl Fn(&str, usize) -> Option<usize>,
) -> (f64, String) {
    let mut worst = 0.0f64;
    let mut where_ = String::from("(every compared slot agreed exactly)");
    for entry in implemented_classes() {
        let (Some(left), Some(right)) = (a.raw(entry.id), b.raw(entry.id)) else {
            continue;
        };
        for (slot, value) in left.iter().enumerate() {
            let Some(mapped) = slot_of(entry.id, slot) else {
                continue;
            };
            let difference = (value - right[mapped]).abs();
            if difference > worst {
                worst = difference;
                where_ = format!("{} slot {slot} ↔ {mapped}", entry.id);
            }
        }
    }
    (worst, where_)
}

fn magnitude(shifts: &NnParameterShifts) -> f64 {
    implemented_classes()
        .filter_map(|entry| shifts.raw(entry.id))
        .flat_map(|values| values.iter())
        .fold(0.0f64, |acc, v| acc.max(v.abs()))
}

/// Gate (i): in a box where every image is farther than `rc`, the periodic
/// prediction IS the molecular one.
///
/// This is the containment statement. The periodic code path is entirely
/// different — a different loop, a different displacement expression, a
/// different edge count — and if it did not reduce to the molecular answer in
/// the limit where images cannot contribute, then nothing else it produced
/// could be trusted either.
#[test]
fn a_large_box_reproduces_the_molecular_prediction() {
    let model = randomized_model(7);
    let molecular = Molecule::new(water_atoms(), 0).expect("water");
    let mut boxed = Molecule::new(water_atoms(), 0).expect("water");
    // 60 bohr against `rc = 5` and a molecular extent under 4 bohr: the
    // nearest image is > 55 bohr away, an order of magnitude outside the
    // cutoff.
    boxed.set_cell(Some(
        Lattice::new([[60.0, 0.0, 0.0], [0.0, 60.0, 0.0], [0.0, 0.0, 60.0]]).expect("box"),
    ));

    let reference = model.predict(&molecular).expect("molecular");
    let periodic = model.predict(&boxed).expect("periodic");
    assert!(
        magnitude(&reference) > 1.0e-3,
        "the randomized model predicts {:.3e}; a large-box comparison against ~0 would certify \
         nothing",
        magnitude(&reference)
    );

    let (worst, where_) = worst_difference(&reference, &periodic, |_, slot| Some(slot));
    println!(
        "periodic NN-xTB large box: worst |Δp_periodic − Δp_molecular| = {worst:.3e} at {where_}"
    );
    assert!(
        worst <= 1.0e-12,
        "the large-box periodic prediction differs from the molecular one by {worst:.6e} at \
         {where_} (gate 1e-12); the periodic graph does not reduce to the molecular one where \
         no image can reach"
    );
}

/// Gate (ii): a supercell replica predicts the SAME `Δp` on every copy.
///
/// This is the gate that separates a periodic graph from a loop that merely
/// runs over images. A graph that truncated at the minimum image, or that
/// missed an image shell, would give the copies of an atom in a `2×1×1` cell a
/// DIFFERENT environment from the atom in the primitive cell — and the
/// difference would be a smooth, plausible shift, not a blow-up.
#[test]
fn a_supercell_replica_predicts_the_primitive_shifts_on_every_copy() {
    let model = randomized_model(11);
    let primitive = primitive_cell();
    let reference = model.predict(&primitive).expect("primitive");
    assert!(
        magnitude(&reference) > 1.0e-3,
        "the primitive prediction is {:.3e}; the replication gate would be 0 == 0",
        magnitude(&reference)
    );
    let base_atoms = primitive.len();
    let shells = 4usize;

    for (n1, n2, n3) in [(2usize, 1usize, 1usize), (2, 2, 2)] {
        let replica = supercell(n1, n2, n3);
        let predicted = model.predict(&replica).expect("supercell");
        assert_eq!(replica.len(), base_atoms * n1 * n2 * n3);

        // `predicted` is laid out over the replica's atoms; `reference` over
        // the primitive's. The map is "copy c of primitive atom a", for both
        // the per-atom and the per-(atom, shell) layouts.
        let (worst, where_) = worst_difference(&predicted, &reference, |id, slot| {
            let entry = gxtb_rs::nn::class(id).expect("registered");
            match entry.layout {
                gxtb_rs::nn::Layout::Atom => Some(slot % base_atoms),
                gxtb_rs::nn::Layout::AtomShell => {
                    let atom = slot / shells;
                    let shell = slot % shells;
                    Some((atom % base_atoms) * shells + shell)
                }
                // One value per structure, the same slot in both; under a
                // cell the global heads are inactive, so both are zero.
                gxtb_rs::nn::Layout::Global(_) => Some(slot),
            }
        });
        println!(
            "periodic NN-xTB supercell {n1}×{n2}×{n3} ({} atoms): worst |Δp_replica − Δp_primitive| = \
             {worst:.3e} at {where_}",
            replica.len()
        );
        assert!(
            worst <= 1.0e-12,
            "the {n1}×{n2}×{n3} replica's Δp differs from the primitive's by {worst:.6e} at \
             {where_} (gate 1e-12); the neighbour graph is not periodic — it is a loop over \
             images that does not reproduce the same environment"
        );
    }
}

/// Rodrigues rotation about a unit axis.
fn rotate(vector: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let dot = axis[0] * vector[0] + axis[1] * vector[1] + axis[2] * vector[2];
    let cross = [
        axis[1] * vector[2] - axis[2] * vector[1],
        axis[2] * vector[0] - axis[0] * vector[2],
        axis[0] * vector[1] - axis[1] * vector[0],
    ];
    [
        vector[0] * c + cross[0] * s + axis[0] * dot * (1.0 - c),
        vector[1] * c + cross[1] * s + axis[1] * dot * (1.0 - c),
        vector[2] * c + cross[2] * s + axis[2] * dot * (1.0 - c),
    ]
}

/// Gate (iii): `Δp` is invariant under a rigid translation of the contents and
/// under a rigid rotation of the contents TOGETHER WITH the cell.
///
/// The readout is built from invariants, so `Δp` is a scalar per atom and
/// equivariance means invariance. Under a cell the rotation has to reach the
/// LATTICE VECTORS as well: rotating only the atoms is a different physical
/// system, and a gate that did that would pass on a broken graph and fail on a
/// correct one.
#[test]
fn the_periodic_prediction_is_translation_and_rotation_invariant() {
    let model = randomized_model(13);
    let reference_molecule = primitive_cell();
    let reference = model.predict(&reference_molecule).expect("reference");
    assert!(
        magnitude(&reference) > 1.0e-3,
        "the reference prediction is {:.3e}; the equivariance gate would be 0 == 0",
        magnitude(&reference)
    );

    // --- rigid translation, cell unchanged -------------------------------
    let offset = [1.31, -0.77, 2.09];
    let translated_atoms: Vec<Atom> = primitive_atoms()
        .into_iter()
        .map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: [
                atom.position[0] + offset[0],
                atom.position[1] + offset[1],
                atom.position[2] + offset[2],
            ],
        })
        .collect();
    let mut translated = Molecule::new(translated_atoms, 0).expect("translated");
    translated.set_cell(reference_molecule.cell().cloned());
    let predicted = model.predict(&translated).expect("translated");
    let (worst, where_) = worst_difference(&reference, &predicted, |_, slot| Some(slot));
    println!("periodic NN-xTB translation invariance: worst {worst:.3e} at {where_}");
    assert!(
        worst <= 1.0e-10,
        "a rigid translation inside the cell moved Δp by {worst:.6e} at {where_} (gate 1e-10)"
    );

    // --- rigid rotation of contents AND cell ------------------------------
    let axis = {
        let raw: [f64; 3] = [0.3, -0.7, 0.648_074_069_840_786];
        let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
        [raw[0] / norm, raw[1] / norm, raw[2] / norm]
    };
    let angle = 0.8137;
    let rotated_atoms: Vec<Atom> = primitive_atoms()
        .into_iter()
        .map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: rotate(atom.position, axis, angle),
        })
        .collect();
    let cell = reference_molecule.cell().expect("cell").vectors();
    let rotated_cell = [
        rotate(cell[0], axis, angle),
        rotate(cell[1], axis, angle),
        rotate(cell[2], axis, angle),
    ];
    let mut rotated = Molecule::new(rotated_atoms, 0).expect("rotated");
    rotated.set_cell(Some(Lattice::new(rotated_cell).expect("rotated cell")));
    let predicted = model.predict(&rotated).expect("rotated");
    let (worst, where_) = worst_difference(&reference, &predicted, |_, slot| Some(slot));
    println!("periodic NN-xTB rotation invariance: worst {worst:.3e} at {where_}");
    assert!(
        worst <= 1.0e-10,
        "a rigid rotation of the cell and its contents moved Δp by {worst:.6e} at {where_} \
         (gate 1e-10); the image translations are not being rotated with the lattice"
    );
}

/// Gate (iv): the `dΔp/dR` reverse pass against a central difference of `Δp`
/// on a PERIODIC cell, arbitrated by step halving.
///
/// The reverse pass is contracted against a fixed random cotangent `w`, so the
/// scalar being differentiated is `f(R) = Σ_slots w·Δp(R)` — one number per
/// coordinate, with every class and slot contributing. The image translations
/// are what this is really testing: a reverse pass that recomputed the edge
/// displacement as the HOME pair would still be a consistent derivative of
/// something, just not of `f`.
#[test]
fn the_periodic_position_vjp_matches_an_arbitrated_central_difference() {
    // A deliberately LOW-SYMMETRY fixture: a triclinic cell and three
    // different elements at general positions. The cubic 2-atom cell above is
    // the right fixture for the invariance gates and the wrong one here — its
    // image shells are so symmetric that `dΔp/dR` comes out at `7e-5`, where
    // the central difference's own round-off floor (`|f|·ε/h`) is already a
    // part in `1e-8` of the signal and the gate would be measuring noise.
    let model = randomized_model_scaled(17, 1.0);
    let molecule = {
        let mut molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.31, 0.42, 0.53],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.94, 2.13, 1.27],
                },
                Atom {
                    atomic_number: 8,
                    position: [3.08, 0.81, 3.42],
                },
            ],
            0,
        )
        .expect("triclinic fixture");
        molecule.set_cell(Some(
            Lattice::new([[4.6, 0.0, 0.0], [0.9, 4.1, 0.0], [0.4, -0.6, 5.3]])
                .expect("triclinic cell"),
        ));
        molecule
    };
    let cell = molecule.cell().cloned();

    // A fixed cotangent, so `f` is a genuine scalar function of the geometry.
    let mut cotangent = NnParameterShifts::zeros(molecule.len(), 4);
    let mut rng = SplitMix64::new(99);
    for entry in implemented_classes() {
        let width = entry.layout.width(molecule.len(), 4);
        let values: Vec<f64> = (0..width).map(|_| rng.next_symmetric()).collect();
        cotangent.set(entry.id, values).expect("set");
    }
    let contract = |shifts: &NnParameterShifts| -> f64 {
        let mut total = 0.0;
        for entry in implemented_classes() {
            let (Some(values), Some(weights)) = (shifts.raw(entry.id), cotangent.raw(entry.id))
            else {
                continue;
            };
            for (value, weight) in values.iter().zip(weights.iter()) {
                total += value * weight;
            }
        }
        total
    };

    let (_shifts, cache) = model.forward(&molecule, true).expect("forward");
    let mut analytic = vec![[0.0f64; 3]; molecule.len()];
    model
        .backward_positions(&molecule, &cache, &cotangent, &mut analytic)
        .expect("position vjp");
    let scale = analytic
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    assert!(
        scale > 1.0e-4,
        "the periodic dΔp/dR is {scale:.3e} — too small for this gate to distinguish a correct \
         reverse pass from a zero"
    );
    let reference_value = contract(&_shifts);

    let displaced = |atom: usize, axis: usize, step: f64| -> f64 {
        let mut atoms: Vec<Atom> = molecule.atoms().to_vec();
        atoms[atom].position[axis] += step;
        let mut probe = Molecule::new(atoms, 0).expect("displaced");
        probe.set_cell(cell.clone());
        contract(&model.predict(&probe).expect("displaced prediction"))
    };

    let base = 1.0e-3;
    let mut worst_relative = 0.0f64;
    let mut worst_label = String::new();
    for atom in 0..molecule.len() {
        for axis in 0..3 {
            let difference =
                |h: f64| (displaced(atom, axis, h) - displaced(atom, axis, -h)) / (2.0 * h);
            let coarse = difference(base);
            let medium = difference(0.5 * base);
            let fine = difference(0.25 * base);
            let ratio = (coarse - medium) / (medium - fine);
            let richardson = (4.0 * fine - medium) / 3.0;
            let value = analytic[atom][axis];
            let residual = (value - richardson).abs();
            let relative = residual / scale;
            println!(
                "periodic NN-xTB dΔp/dR atom {atom} axis {axis}: analytic {value:+.9e}  ref \
                 {richardson:+.9e}  abs {residual:.3e}  rel-to-scale {relative:.3e}  ratio \
                 {ratio:.4}"
            );
            // Arbitration is required only where there is a truncation error to
            // measure. A component whose own magnitude is far below the vector
            // scale has its stencil differences at the round-off floor, so its
            // ratio is noise — it is checked absolutely instead.
            if richardson.abs() > 1.0e-4 * scale {
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "atom {atom} axis {axis}: step-halving ratio {ratio:.4} is outside \
                     [3.5, 4.5] (D_h = {coarse:.9e}, D_h/2 = {medium:.9e}, D_h/4 = \
                     {fine:.9e}); the reference is not in its O(h²) regime, so the comparison \
                     is REJECTED rather than reported"
                );
            }
            if relative > worst_relative {
                worst_relative = relative;
                worst_label = format!("atom {atom} axis {axis}");
            }
        }
    }
    // The difference's own ROUND-OFF FLOOR, expressed as a fraction of the
    // gradient scale: `f` carries `|f|·ε` of representation error, the central
    // difference divides it by the step on each of two evaluations, and the
    // Richardson combination amplifies the finest stencil's share by 4/3 and
    // the coarser one's by 1/6 — under 3/2 in total. Printed so the `1e-8` gate
    // below is visibly ABOVE it rather than accidentally at it.
    let floor = 1.5 * reference_value.abs() * f64::EPSILON / (0.25 * base) / scale;
    println!(
        "periodic NN-xTB dΔp/dR: worst residual/scale = {worst_relative:.3e} at {worst_label} (scale \
         {scale:.6e}, f = {reference_value:.6e}, difference round-off floor {floor:.3e} of scale)"
    );
    assert!(
        floor < 1.0e-9,
        "the central difference's own round-off floor is {floor:.3e} of the gradient scale, \
         which is not comfortably below the 1e-8 gate — the gate would be measuring the \
         reference's noise rather than the reverse pass"
    );
    assert!(
        worst_relative <= 1.0e-8,
        "the periodic position VJP disagrees with the arbitrated central difference of Δp by \
         {worst_relative:.6e} of the gradient scale at {worst_label} (gate 1e-8); the reverse \
         pass is not carrying the image translations"
    );
}

/// Gate (v): the periodic graph has MORE edges than the molecular one.
///
/// Non-vacuity. Every other gate in this file is satisfied EXACTLY by a
/// "periodic" graph that enumerates images and then discards all of them — the
/// large-box limit trivially, the supercell invariance trivially, equivariance
/// trivially, and the reverse pass trivially. This is the gate that says the
/// images are actually in the sum, and it reports the counts so the margin is a
/// measured number rather than a boolean.
#[test]
fn the_periodic_graph_really_counts_the_images() {
    let model = randomized_model(23);
    let periodic = primitive_cell();
    let molecular = Molecule::new(primitive_atoms(), 0).expect("molecular");

    let (_, periodic_cache) = model.forward(&periodic, true).expect("periodic forward");
    let (_, molecular_cache) = model.forward(&molecular, true).expect("molecular forward");
    let periodic_edges = periodic_cache.edges.len();
    let molecular_edges = molecular_cache.edges.len();

    // How many of the periodic edges are IMAGE edges, and how many are an
    // atom's own images (which a minimum-image graph cannot produce at all).
    let image_edges = periodic_cache
        .edges
        .iter()
        .filter(|edge| edge.shift.is_some_and(|t| t != [0.0, 0.0, 0.0]))
        .count();
    let self_image_edges = periodic_cache
        .edges
        .iter()
        .filter(|edge| edge.target == edge.source)
        .count();
    println!(
        "periodic NN-xTB edge counts on a {PRIMITIVE_EDGE}-bohr cell with rc = {}: molecular \
         {molecular_edges}, periodic {periodic_edges} (of which {image_edges} are image edges \
         and {self_image_edges} are an atom's own images)",
        model.architecture.cutoff
    );

    assert!(
        periodic_edges > molecular_edges,
        "the periodic graph has {periodic_edges} edges and the molecular one {molecular_edges} \
         — the images are enumerated and then discarded, so every other gate in this file is \
         passing on a molecular graph wearing a cell"
    );
    assert!(
        self_image_edges > 0,
        "no atom sees its own periodic images. With rc = {} against a {PRIMITIVE_EDGE}-bohr \
         cell that is impossible for a correct graph, and it is exactly what a minimum-image \
         convention would produce",
        model.architecture.cutoff
    );
    // `rc = 5` against a 4-bohr cube reaches |n| ≤ 1 in every direction for
    // sure, so each ordered pair has at least the 26 non-home neighbours of the
    // first shell that fall inside the cutoff. The assertion is deliberately
    // loose (the distance check removes most of them); what it rules out is a
    // graph that kept ONE image per pair, which is the minimum-image bug.
    assert!(
        image_edges >= 2 * molecular_edges,
        "only {image_edges} image edges against {molecular_edges} home edges — with rc = {} on \
         a {PRIMITIVE_EDGE}-bohr cell every pair has several images inside the cutoff, so this \
         is a minimum-image graph",
        model.architecture.cutoff
    );
}

/// Full output tensors also differentiate self images correctly at fixed cell.
#[test]
fn periodic_lmax3_output_hessians_match_position_vjp() {
    let mut arch = architecture();
    arch.lmax = 3;
    arch.hidden_lmax = 3;
    arch.channels = 3;
    let mut model = NnModel::with_species(arch, &[1, 6], 78).unwrap();
    let mut rng = SplitMix64::new(905);
    for p in &mut model.parameters {
        *p = 0.7 * rng.next_symmetric();
    }
    let mol = primitive_cell();
    let d = model.nuclear_derivatives(&mol).unwrap();
    let h = 1e-4;
    let mut magnitude = 0.0f64;
    for id in d.values.class_ids() {
        for slot in 0..d.values.raw(id).unwrap().len() {
            let mut cot = NnParameterShifts::zeros(mol.len(), d.values.shells_per_atom());
            let mut v = vec![0.0; d.values.raw(id).unwrap().len()];
            v[slot] = 1.0;
            cot.set(id, v).unwrap();
            for a in 0..6 {
                let mut gradients = Vec::new();
                for sign in [1.0, -1.0] {
                    let mut atoms = mol.atoms().to_vec();
                    atoms[a / 3].position[a % 3] += sign * h;
                    let mut probe = Molecule::new(atoms, 0).unwrap();
                    probe.set_cell(mol.cell().cloned());
                    let (_, cache) = model.forward(&probe, true).unwrap();
                    let mut g = vec![[0.0; 3]; mol.len()];
                    model
                        .backward_positions(&probe, &cache, &cot, &mut g)
                        .unwrap();
                    gradients.push(g);
                }
                for b in 0..6 {
                    let fd = (gradients[0][b / 3][b % 3] - gradients[1][b / 3][b % 3]) / (2.0 * h);
                    let exact = d.hessians[id][slot][(a, b)];
                    magnitude = magnitude.max(exact.abs());
                    assert!(
                        (exact - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                        "{id}[{slot}] ({a},{b}): {exact} vs {fd}"
                    );
                }
            }
        }
    }
    assert!(magnitude > 1e-5, "vacuous: {magnitude}");
}

/// Exercise the fused (>=32 channels) graph, including self images. The older
/// periodic gates use narrow scalar maps and cannot catch fused scatter bugs.
#[test]
fn wide_periodic_fused_derivatives_preserve_images_and_threads() {
    let arch = Architecture {
        channels: 32,
        readout_hidden: 32,
        cutoff: 5.0,
        avg_neighbors: 8.0,
        global_heads: false,
        density_head: false,
        ..Architecture::unified()
    };
    let mut model = NnModel::with_species(arch, &[1, 6], 912).unwrap();
    let mut rng = SplitMix64::new(398);
    for t in model.tensor_layout() {
        if t.name.starts_with("readout.") && t.name.ends_with(".2.weight") {
            for w in &mut model.parameters[t.offset..t.offset + t.len] {
                *w = 0.02 * rng.next_symmetric();
            }
        }
    }
    let mol = primitive_cell();
    let values = model.predict(&mol).unwrap();
    let mut cot = values.clone();
    for id in values.class_ids() {
        cot.set(
            id,
            (0..values.raw(id).unwrap().len())
                .map(|_| rng.next_symmetric())
                .collect(),
        )
        .unwrap();
    }
    let evaluate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let (v, c) = model.forward(&mol, true).unwrap();
                let mut g = vec![[0.0; 3]; mol.len()];
                model.backward_positions(&mol, &c, &cot, &mut g).unwrap();
                (v, g)
            })
    };
    let (v, g) = evaluate(1);
    assert_eq!((v, g.clone()), evaluate(4));
    let d = model.nuclear_derivatives(&mol).unwrap();
    let loss = |v: &NnParameterShifts| {
        v.class_ids()
            .map(|id| {
                v.raw(id)
                    .unwrap()
                    .iter()
                    .zip(cot.raw(id).unwrap())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
            })
            .sum::<f64>()
    };
    assert!(
        g.iter().flatten().any(|x| x.abs() > 1e-7),
        "nonzero force required"
    );
    for axis in 0..3 {
        assert!((g[0][axis] + g[1][axis]).abs() < 1e-12);
    }
    let h = 1e-4;
    for a in 0..6 {
        let mut losses = Vec::new();
        let mut gradients = Vec::new();
        for sign in [1.0, -1.0] {
            let mut atoms = mol.atoms().to_vec();
            atoms[a / 3].position[a % 3] += sign * h;
            let mut probe = Molecule::new(atoms, 0).unwrap();
            probe.set_cell(mol.cell().cloned());
            let (v, c) = model.forward(&probe, true).unwrap();
            losses.push(loss(&v));
            let mut grad = vec![[0.0; 3]; mol.len()];
            model
                .backward_positions(&probe, &c, &cot, &mut grad)
                .unwrap();
            gradients.push(grad);
        }
        let fd = (losses[0] - losses[1]) / (2.0 * h);
        assert!((fd - g[a / 3][a % 3]).abs() <= 2e-8 * (1.0 + fd.abs()));
        for b in 0..6 {
            let exact = d
                .values
                .class_ids()
                .map(|id| {
                    cot.raw(id)
                        .unwrap()
                        .iter()
                        .enumerate()
                        .map(|(slot, w)| w * d.hessians[id][slot][(a, b)])
                        .sum::<f64>()
                })
                .sum::<f64>();
            let fd = (gradients[0][b / 3][b % 3] - gradients[1][b / 3][b % 3]) / (2.0 * h);
            assert!(
                (exact - fd).abs() <= 1e-7 * (1.0 + fd.abs()),
                "({a},{b}): {exact} != {fd}"
            );
        }
    }
}
