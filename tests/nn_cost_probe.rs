// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! What the NN-xTB network COSTS (design §12 (NN-xTB performance)).
//!
//! Every performance survey this project has run profiled `gxtb-rs energy`,
//! and `--nn` is opt-in, so `src/nn/` had never appeared in a profile: 3247
//! lines across `model`, `layers`, `radial`, `spherical` and `clebsch` with
//! zero `profile_scope` calls and zero `rayon`. This file is the instrument
//! that closes that gap, in the shape the crate already uses for a cost that
//! is too large to sit in the default suite (`elph_cost_probe`,
//! `electrostriction_cost_probe`): `#[ignore]`d, printing MEASURED numbers
//! rather than asserting a threshold that hardware would invalidate.
//!
//! # What it measures, and what it does NOT claim
//!
//! The weights come from [`NnModel::new`], which seeds them pseudo-randomly.
//! An untrained network predicts meaningless shifts — but it has exactly the
//! architecture, the edge count and the arithmetic of a trained one, and COST
//! is what is being measured here. No accuracy statement is made or implied.
//!
//! # Why both `lite` and `faithful`
//!
//! `lite` is 2 layers × 32 channels; `faithful` is 4 × 150, the variant the
//! reference work benchmarks. The channel count enters the message loop
//! linearly and the self-interaction quadratically, so a conclusion drawn
//! from `lite` alone would not transfer. Both are reported.
//!
//! # Why the periodic case is separate
//!
//! design §11 (periodic NN-xTB) made the graph periodic with NO minimum-image convention: it
//! enumerates every lattice image within the 5 Å cutoff. The edge count is
//! therefore not the `nat·(nat−1)` a molecular intuition predicts, and the
//! edge loop is where a serial pass hurts first. `nn.forward.edge`'s CALL
//! COUNT is the load-immune quantity that settles it.
//!
//! Run with:
//!
//! ```text
//! RUST_GXTB_PROFILE=1 cargo test --release --test nn_cost_probe -- --ignored //!     --nocapture --test-threads=1
//! ```
//!
//! **`--test-threads=1` is not optional.** `profiler` is one process-global map
//! and `report` clears it, so two of these tests running concurrently interleave
//! their samples and each one's `reset_profile` wipes the other's. Measured on
//! the first run of this file: `nn.forward.self_interaction` came back with 6
//! calls where the architecture makes 8 the only possible number.

use gxtb_rs::nn::clebsch::CgTable;
use gxtb_rs::nn::layers::{Linear, Mlp};
use gxtb_rs::nn::{Architecture, NnModel, NnParameterShifts};
use gxtb_rs::profiler;
use gxtb_rs::{Atom, CoordinateUnit, Molecule};

/// Rigid water monomer, bohr — the same geometry `tools/scaling_probe.rs`
/// builds its clusters from, so a cost here is comparable with the rest of the
/// performance record.
const WATER_MONOMER_BOHR: [(u8, [f64; 3]); 3] = [
    (8, [0.0, 0.0, -0.143_225]),
    (1, [0.0, 1.489_554, 1.136_548]),
    (1, [0.0, -1.489_554, 1.136_548]),
];

/// Cubic grid spacing of the cluster, bohr.
const WATER_SPACING_BOHR: f64 = 6.5;

/// A compact cluster of `molecules` rigid water monomers on a cubic grid.
///
/// Deliberately NOT jittered or rotated: the cost probe wants a reproducible
/// edge count, and a random orientation would move it between runs for no
/// benefit here.
fn water_cluster(molecules: usize) -> Molecule {
    let mut side = 1usize;
    while side * side * side < molecules {
        side += 1;
    }
    let offset = 0.5 * (side as f64 - 1.0) * WATER_SPACING_BOHR;
    let mut atoms = Vec::with_capacity(3 * molecules);
    let mut placed = 0usize;
    'grid: for i in 0..side {
        for j in 0..side {
            for k in 0..side {
                if placed == molecules {
                    break 'grid;
                }
                let centre = [
                    i as f64 * WATER_SPACING_BOHR - offset,
                    j as f64 * WATER_SPACING_BOHR - offset,
                    k as f64 * WATER_SPACING_BOHR - offset,
                ];
                for (atomic_number, position) in WATER_MONOMER_BOHR {
                    atoms.push(Atom {
                        atomic_number,
                        position: [
                            position[0] + centre[0],
                            position[1] + centre[1],
                            position[2] + centre[2],
                        ],
                    });
                }
                placed += 1;
            }
        }
    }
    Molecule::new(atoms, 0).expect("water cluster")
}

/// A periodic water cell whose edge is AT OR BELOW twice the 5 Å network
/// cutoff, which is the regime periodic NN-xTB exists for: the minimum image is one
/// neighbour among several, so the image enumeration is doing real work.
///
/// The spacing is 5 Å and not a comfortable 9: a first version of this fixture
/// used 9 Å and MEASURED 2 edges per atom, i.e. nothing but the intramolecular
/// bonds — the cell was so loose that the periodic probe was really a molecular
/// one. The number to watch is `nn.forward.edge`'s call count per atom.
fn water_crystal(replicate: usize) -> Molecule {
    let spacing = 5.0;
    let a = spacing * replicate as f64;
    let atoms = 3 * replicate * replicate * replicate;
    let mut text = format!("{atoms}\nLattice=\"{a} 0.0 0.0 0.0 {a} 0.0 0.0 0.0 {a}\"\n");
    for i in 0..replicate {
        for j in 0..replicate {
            for k in 0..replicate {
                let shift = [spacing * i as f64, spacing * j as f64, spacing * k as f64];
                for (atomic_number, position) in WATER_MONOMER_BOHR {
                    // The file is Ångström; the monomer constant is bohr.
                    let symbol = if atomic_number == 8 { "O" } else { "H" };
                    text.push_str(&format!(
                        "{symbol} {:.9} {:.9} {:.9}\n",
                        position[0] * 0.529_177_210_903 + shift[0],
                        position[1] * 0.529_177_210_903 + shift[1],
                        position[2] * 0.529_177_210_903 + shift[2],
                    ));
                }
            }
        }
    }
    let path = std::env::temp_dir().join(format!("gxtb_nn_cost_probe_{replicate}.xyz"));
    std::fs::write(&path, text).expect("periodic fixture");
    Molecule::from_xyz_file(&path, CoordinateUnit::Angstrom).expect("periodic water cell")
}

/// A cotangent of ones on every implemented output class, so the reverse
/// passes touch every path the forward one did rather than a sparse subset.
fn unit_cotangent(shifts: &NnParameterShifts) -> NnParameterShifts {
    let mut grad = shifts.clone();
    // The ids are collected first: `class_ids` borrows the map that `set`
    // writes into.
    let ids: Vec<String> = shifts.class_ids().map(str::to_string).collect();
    for id in ids {
        let width = shifts.raw(&id).map(<[f64]>::len).unwrap_or(0);
        grad.set(&id, vec![1.0; width]).expect("cotangent width");
    }
    grad
}

/// Print the profile table this run accumulated, sorted by total time, then
/// clear it so the next case starts from zero.
/// The process's minor page faults so far (`/proc/self/stat`, field 10), or
/// `None` off Linux: every first touch of a freshly mapped page is one, so a
/// pass that allocates large zeroed buffers pays for them here.
fn minor_faults() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rest = &stat[stat.rfind(')')? + 2..];
    rest.split_whitespace().nth(7)?.parse().ok()
}

fn report(label: &str) {
    let mut samples = profiler::profile_snapshot();
    samples.sort_by_key(|sample| std::cmp::Reverse(sample.total));
    println!("--- {label} ---");
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    println!("loadavg: {}", load.trim());
    for sample in &samples {
        if !sample.label.starts_with("nn.") {
            continue;
        }
        println!(
            "  {:<34} calls={:<10} total_ms={:>12.3}",
            sample.label,
            sample.calls,
            sample.total.as_secs_f64() * 1000.0
        );
    }
    profiler::reset_profile();
}

/// One (architecture, molecule) point: forward without a cache, forward with
/// one, then both reverse passes.
fn probe(label: &str, architecture: Architecture, molecule: &Molecule) {
    let model = NnModel::new(architecture, 0x5eed_1234).expect("model");
    profiler::reset_profile();

    let started = std::time::Instant::now();
    let shifts = model.predict(molecule).expect("predict");
    let predict_wall = started.elapsed();

    let started = std::time::Instant::now();
    let (_, cache) = model.forward(molecule, true).expect("forward with cache");
    let cached_wall = started.elapsed();

    let cotangent = unit_cotangent(&shifts);
    let mut grad_parameters = vec![0.0; model.parameter_count()];
    let started = std::time::Instant::now();
    model
        .backward(molecule, &cache, &cotangent, &mut grad_parameters)
        .expect("weight VJP");
    let backward_wall = started.elapsed();

    let mut grad_positions = vec![[0.0f64; 3]; molecule.len()];
    let started = std::time::Instant::now();
    model
        .backward_positions(molecule, &cache, &cotangent, &mut grad_positions)
        .expect("position VJP");
    let positions_wall = started.elapsed();

    println!(
        "{label}: atoms={} parameters={} predict={:.1}ms forward+cache={:.1}ms \
         backward={:.1}ms backward_positions={:.1}ms",
        molecule.len(),
        model.parameter_count(),
        predict_wall.as_secs_f64() * 1000.0,
        cached_wall.as_secs_f64() * 1000.0,
        backward_wall.as_secs_f64() * 1000.0,
        positions_wall.as_secs_f64() * 1000.0,
    );
    report(label);
}

#[test]
#[ignore = "cost probe: minutes at the faithful preset, and it asserts nothing"]
fn what_the_molecular_network_costs_at_two_sizes() {
    for molecules in [16usize, 64] {
        let molecule = water_cluster(molecules);
        probe(
            &format!("molecular lite {} atoms", molecule.len()),
            Architecture::lite(),
            &molecule,
        );
        probe(
            &format!("molecular faithful {} atoms", molecule.len()),
            Architecture::faithful(),
            &molecule,
        );
    }
}

/// design §12 (NN-xTB performance): the `unified` preset (4 layers, 256 channels, `lmax = 3`)
/// is the model whose NN/g-xTB cost ratio is reported, on the two molecules the
/// target's baseline was measured on (caffeine, 24 atoms; imatinib, 68).
#[test]
#[ignore = "cost probe: the unified preset on caffeine and imatinib, and it asserts nothing"]
fn what_the_unified_network_costs() {
    for (name, path) in [
        ("caffeine", "validation/oracle/parity_cases/caffeine.xyz"),
        (
            "imatinib",
            "validation/oracle/official-v2.0.1/drug/dr47_imatinib.optimized.xyz",
        ),
    ] {
        let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("xyz");
        probe(
            &format!("unified {name}"),
            Architecture::unified(),
            &molecule,
        );
    }
}

/// design §12 (NN-xTB performance), THE target ratio: the NN part of an NN-xTB energy +
/// gradient as the production entry point runs it
/// ([`gxtb_rs::nn::consistent_calculate`]: the network forward pass with its
/// cache, the SCF at the shifts, the analytic parameter slopes, the position
/// VJP) minus the plain g-xTB energy + gradient
/// ([`GxtbCalculator::calculate_with_generated_scf`], the streamed route both
/// take), over the latter. Median of three after one warm-up, the model in
/// memory (checkpoint loading is a per-process cost, reported by the CLI runs,
/// not here). The `unified` preset with every final head weight nonzero
/// (`0.02/√width`, the `tests/nn_performance.rs` convention), so no zero-output
/// shortcut is timed. Asserts nothing.
#[test]
#[ignore = "cost probe: NN-xTB over g-xTB energy + gradient, unified preset"]
fn what_the_nn_xtb_gradient_costs_over_g_xtb() {
    use gxtb_rs::GxtbCalculator;
    use gxtb_rs::integrals::GeneratedScfOptions;
    use gxtb_rs::parameters::ParameterStore;
    let median = |run: &mut dyn FnMut()| {
        run();
        let mut times: Vec<f64> = (0..3)
            .map(|_| {
                let started = std::time::Instant::now();
                run();
                started.elapsed().as_secs_f64()
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times[1]
    };
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    for (name, path) in [
        ("caffeine", "validation/oracle/parity_cases/caffeine.xyz"),
        (
            "imatinib",
            "validation/oracle/official-v2.0.1/drug/dr47_imatinib.optimized.xyz",
        ),
    ] {
        let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("xyz");
        // Match the full-element deployment model, not a reduced species table.
        let mut model = NnModel::new(Architecture::unified(), 2026).expect("model");
        let mut rng = gxtb_rs::nn::layers::SplitMix64::new(708);
        for spec in model.tensor_layout() {
            if (spec.name.starts_with("readout.") || spec.name.starts_with("global."))
                && spec.name.ends_with(".2.weight")
            {
                for w in &mut model.parameters[spec.offset..spec.offset + spec.len] {
                    *w = 0.02 * rng.next_symmetric()
                        / (model.architecture.readout_hidden as f64).sqrt();
                }
            }
        }
        let options = GeneratedScfOptions::default();
        let faults_before = minor_faults();
        let base = median(&mut || {
            std::hint::black_box(
                calculator
                    .calculate_with_generated_scf(&molecule, options.clone())
                    .expect("g-xTB"),
            );
        });
        let faults_between = minor_faults();
        profiler::reset_profile();
        let nn = median(&mut || {
            std::hint::black_box(
                gxtb_rs::nn::consistent_calculate(&calculator, &model, &molecule, options.clone())
                    .expect("NN-xTB"),
            );
        });
        if let (Some(a), Some(b), Some(c)) = (faults_before, faults_between, minor_faults()) {
            println!(
                "NN-xTB performance {name}: minor page faults per run: g-xTB {}, NN-xTB {}",
                (b - a) / 4,
                (c - b) / 4
            );
        }
        println!(
            "NN-xTB performance {name} ({} atoms): g-xTB E+grad {base:.4} s, NN-xTB E+grad {nn:.4} s, NN part \
             {:.4} s = {:.1} % of g-xTB",
            molecule.len(),
            nn - base,
            100.0 * (nn - base) / base
        );
        report(&format!("NN-xTB {name} (4 runs)"));
    }
}

#[test]
#[ignore = "cost probe: the periodic image enumeration is the expensive half"]
fn what_the_periodic_network_costs_at_two_sizes() {
    for replicate in [1usize, 2] {
        let molecule = water_crystal(replicate);
        probe(
            &format!("periodic lite {} atoms", molecule.len()),
            Architecture::lite(),
            &molecule,
        );
        probe(
            &format!("periodic faithful {} atoms", molecule.len()),
            Architecture::faithful(),
            &molecule,
        );
    }
}

/// Write an UNTRAINED checkpoint of each preset, so an end-to-end `--nn` run
/// can be timed against the same architecture the probes above report on.
///
/// The shifts it predicts are meaningless; its COST is not. Anything that
/// reads these files must say which of the two it is using them for.
#[test]
#[ignore = "writes checkpoints for an end-to-end --nn cost run; predicts nothing meaningful"]
fn write_untrained_checkpoints_for_an_end_to_end_cost_run() {
    for (name, architecture) in [
        ("lite", Architecture::lite()),
        ("faithful", Architecture::faithful()),
        ("unified", Architecture::unified()),
    ] {
        let model = NnModel::new(architecture, 0x5eed_1234).expect("model");
        // `GXTB_NN_COST_DIR` overrides the system temp dir (which is not
        // always writable or executable-friendly); the checkpoint is data.
        let directory = std::env::var_os("GXTB_NN_COST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = directory.join(format!("gxtb_nn_cost_{name}.gxnn"));
        gxtb_rs::nn::checkpoint::save(&model, &path).expect("checkpoint");
        println!(
            "wrote UNTRAINED {name} checkpoint ({} parameters) to {}",
            model.parameter_count(),
            path.display()
        );
    }
}

/// WHAT THE RADIAL MLP'S TIME IS MADE OF (design §12 (NN-xTB performance)).
///
/// `nn.forward.radial` is 87.2 % of a `faithful` forward pass at 192 atoms.
/// That number says WHERE the time is, not WHAT it is, and the two candidate
/// answers call for opposite fixes: if it is the per-edge ALLOCATION (the MLP
/// allocates its input copy, one cache clone and one output vector per layer,
/// on every edge) the fix is buffer reuse; if it is the ARITHMETIC of a
/// `64 × (paths·channels)` matrix–vector product done one edge at a time, the
/// fix is batching the edges into a matrix–matrix product, and removing the
/// allocations would buy almost nothing.
///
/// This separates them without instrumenting the library: the same weights are
/// driven through `Mlp::forward` (which allocates) and through the identical
/// `Linear::forward` sequence with PRE-ALLOCATED buffers. The difference is the
/// allocation and the cache clones; the remainder is the arithmetic.
#[test]
#[ignore = "cost probe: a micro-benchmark, and it asserts nothing"]
fn what_the_radial_mlp_time_is_made_of() {
    for (name, architecture) in [
        ("lite", Architecture::lite()),
        ("faithful", Architecture::faithful()),
    ] {
        let paths = CgTable::new(architecture.lmax).paths().len();
        let out_width = paths * architecture.channels;
        let widths = [
            architecture.radial_basis,
            architecture.radial_hidden,
            out_width,
        ];
        let (mlp, next) = Mlp::new(&widths, 0);
        let parameters: Vec<f64> = (0..next)
            .map(|index| ((index % 97) as f64 - 48.0) * 1.0e-3)
            .collect();
        let input: Vec<f64> = (0..architecture.radial_basis)
            .map(|index| 0.1 + 0.01 * index as f64)
            .collect();

        // One multiply-add per weight, per layer.
        let fma: usize = widths.windows(2).map(|pair| pair[0] * pair[1]).sum();
        let repeats = 20_000usize;

        let mut cache: Vec<Vec<f64>> = Vec::new();
        let started = std::time::Instant::now();
        let mut sink = 0.0f64;
        for _ in 0..repeats {
            let out = mlp.forward(&parameters, &input, &mut cache);
            sink += out[0];
        }
        let allocating = started.elapsed();

        // The same arithmetic, with every buffer allocated once.
        let mut hidden = vec![0.0; architecture.radial_hidden];
        let mut output = vec![0.0; out_width];
        let hidden_layer = Linear::new(architecture.radial_basis, architecture.radial_hidden, 0);
        let output_layer = Linear::new(
            architecture.radial_hidden,
            out_width,
            hidden_layer.parameter_count(),
        );
        let started = std::time::Instant::now();
        for _ in 0..repeats {
            hidden_layer.forward(&parameters, &input, &mut hidden);
            output_layer.forward(&parameters, &hidden, &mut output);
            sink += output[0];
        }
        let arithmetic_only = started.elapsed();

        let allocating_us = allocating.as_secs_f64() * 1.0e6 / repeats as f64;
        let arithmetic_us = arithmetic_only.as_secs_f64() * 1.0e6 / repeats as f64;
        let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        println!(
            "radial MLP {name}: paths={paths} widths={widths:?} fma={fma}
               Mlp::forward {allocating_us:.2} us/call \
               Linear-only (preallocated) {arithmetic_us:.2} us/call \
               allocation share {:.1} %   arithmetic {:.2} GFLOP/s   loadavg {}   [sink {sink:.3e}]",
            100.0 * (allocating_us - arithmetic_us) / allocating_us,
            2.0 * fma as f64 / (arithmetic_us * 1.0e3),
            load.trim(),
        );
    }
}
