# `tools/` — the developer programs

Everything here is run by a developer, not by the library. It used to be split
between `tools/examples/` and `tools/`, and the split had no rule behind it: an
oracle regenerator, a scaling harness and a stress bisector are not examples of
how to call the crate. One directory, one rule:

> If it is a program you run to produce a measurement, a dataset or a
> diagnosis, it lives here. If it is library code, it lives in `src/`. If it is
> a gate that CI must keep green, it lives in `tests/`.

The Rust programs are declared as `[[example]]` targets in `Cargo.toml` (Cargo
auto-discovers `tools/examples/*.rs` and does not auto-discover `tools/*.rs`, so the
targets are explicit), which keeps the invocation unchanged:

```sh
cargo run --release --example <name> -- [args]
```

| program | what it is for |
|---|---|
| `scaling_probe.rs` | design §12 (the scaling measurement gate): the scaling harness. Self-generated fixtures, a `log t = a + p log N` fit, CPU time and per-stage peak RSS, with a `nao²` derivative-buffer budget that skips a size instead of running it out of memory. `docs/development.md#performance-and-measurement-records` holds its invocations and the baseline table; `tests/scaling_smoke.rs` includes it by path so the harness itself cannot go out of date. |
| `forces_check.rs` | Discriminates whether a residual force is a real gradient defect or a geometry that is simply not at a stationary point. Companion to `stress_bisect.rs`. |
| `stress_bisect.rs` | Bisects a stress discrepancy across the term switches, to name the term that carries it. |
| `sn2_ts.rs` | An SN2 transition-state walk: the smallest fixture that exercises the optimizer, the Hessian and the imaginary mode together. |
| `import_numsa_smd.py` | Imports the NUMSA/SMD tables. The provenance of every constant it writes is part of its output, because CPCM-X parameters are transplanted from CPCM-X gtb/xtb and every surface that reports them has to say so. |

All four Rust programs here, and the oracle regenerator `oracle_run.rs` that
lives with its data in [`validation/oracle/scripts/`](../validation/oracle/README.md#scripts),
are compiled by `cargo check --all-targets`, so the
same `-D warnings` gate that holds the library holds them. None of them is a
stability surface: their arguments may change without a deprecation.

Maintenance and validation scripts are in [scripts/](scripts/). Cargo
examples are in [examples/](examples/) and retain their example target names.
