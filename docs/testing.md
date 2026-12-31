# Testing policy

Each scientific implementation must cite the primary source for its equations,
approximation, units and conventions in its module or method documentation.
For a port, identify the upstream release or commit and the original routine.
Describe project-specific derivations separately and identify the independent
reference values or physical limits used to check them. For packaging or API
contracts, cite the relevant specification or implementation documentation.

## Choosing a test

| Question | Where to test it | Evidence |
| --- | --- | --- |
| Does a numerical kernel implement the equations? | Rust unit tests beside the kernel | Closed forms, limiting values, conservation laws or a separate numerical implementation. Include known failures and nearby controls. |
| Does an observable follow from the electronic state? | Rust integration tests in `tests/` | A calculation through the public API with a saved independent reference. Record geometry, charge, spin, occupations, temperature, numerical settings, units and tolerances. |
| Do callers receive the same physical result? | pytest with the compiled extension, ASE and the CLI from the same build | Compare every applicable tensor component after conversion to common units. Check array shapes, convergence flags, warnings and error paths. |
| Does the distributed artifact work on its own? | Install the wheel and the sdist in separate fresh environments | Run outside the checkout with `GXTB_PARAMS` and `PYTHONPATH` unset. Import the package and calculate a small molecule using the bundled parameters from each installation. |

### Independent numerical references

For each nuclear coordinate, compare the analytic gradient with the four-point energy difference
`(8 * (E(+h) - E(-h)) - (E(+2h) - E(-2h))) / (12*h)`. Re-converge the same electronic state at each displacement. For the Hessian use centered differences of gradients and Richardson extrapolation, `(4*H(h/2) - H(h))/3`. Record the largest error and its indices, the raw Hessian asymmetry before symmetrization, and the translational sum-rule residual. Choose steps and tolerances for the units and numerical resolution of the observable. The release plan calls for four step sizes to establish convergence.

For a discrepancy between self-consistent energies, compare term energies and shell charges at the same saved density where the reference supplies one. Then compare the separately converged solutions, recording occupations, spin and residuals. Select closed-shell, open-shell and finite-temperature controls as applicable. Exercise histories and caches by interleaving two calculations and comparing each to its uninterrupted run. Check restart, reset and a rejected trial against an independently initialized control.

## Coverage and acceptance evidence

- Record implementation availability and test status separately. A result marked verified identifies the model, reference state, boundary conditions, tensor order, public entry point and artifact that passed. Keep failures, untested combinations and named unsupported requests visible.
- Test each distinct parameter provider, tensor assembly, solver and observable through its normal entry point. Check tensor packing, factorials and permutations with an independently populated small model. For iterative response, compare a tractable case with a dense solve and reconstruct the physical residual from the returned solution. Include a nonzero physical control and cases for spin, periodicity and degeneracy where the implementation changes.
- For derivatives, record the error prefactor, fitted order, fit quality and step interval for each independent component. Keep the raw results from unsuccessful intervals. A proposed tolerance change needs an error budget in physical units, including SCF residuals, cancellation and amplification by the inverse step. Preserve the original criterion and outcome.
- Check how a setting reaches nested calculations. Compare omitted defaults, an explicit calculator setting and a per-call override. Independently vary SCF and response convergence limits. Across Rust, CLI, native Python and ASE, verify integer controls, unit conversions, result fields and the distinction between invalid input and an unsupported method. Test a child-solver failure that leaves other stages converged.
- Freeze independent reference data with units, input geometry, options, generator version and provenance. Review regeneration against independent numerical evidence. Record a source or artifact digest when reusing a prior run. Run a representative physical case again for each changed implementation path and retain all listed release tests.

## Formal proofs

[`validation/formal`](../validation/formal/README.md) proves exact properties of selected functions with the Z3 theorem prover: table indices, determinant signs, the k-point reduction, hand-written derivatives, switching functions and the Taylor-jet algebra. The proofs read the functions from `src/`. They treat floating-point formulas as formulas over the real numbers unless a claim says otherwise, so they do not replace the finite-difference and reference tests above. Run `python3 validation/formal/verify.py`. The Rust test `formal_sources` fails when a proved function has changed since the last complete run.

## Rust and external reference programs

Run `python -B tools/scripts/source_headers.py --check --list` for the ownership inventory and exclusion reasons. The checker compares interpreter lines to the executable inventory. Run `python -B tools/scripts/generate_eeqbc_data.py --check` for the generated Rust tables, and `python -B tools/scripts/parameters.py --check` for the canonical parameter bundle and its pinned upstream inputs. Run `python -m pytest tests/test_source_headers.py` to exercise the checker itself.

Use `#[test]` for kernels and `tests/*.rs` for calculations through public entry points. The existing `tools/scripts/check.sh` uses nextest when available, falls back to Cargo, and runs doctests separately. Run `cargo fmt --all --check`, Clippy for all targets, and rustdoc with warnings treated as errors. Check the published CLI and Python feature configurations. Keep the command, build features, tool versions, test counts and failures for each stage.

The routine suite uses saved reference outputs, numerical derivatives and invariants. Run comparisons with live external programs separately and record the program version, executable hash, arguments, input and observed error. Distinguish a missing executable or reference from a failed numerical comparison. Record every skipped group with the reason. A skip leaves that release check pending. A same-build CLI comparison checks the interfaces. Use independent physical evidence to validate the calculation itself.

## Python, ASE and packaging

Install the development extra and the ASE interface in a virtual environment from the project root.

```sh
python -m pip install -e '.[ase,dev]'
```

Use pytest for public Python and ASE behavior. Exercise the installed native extension for numerical acceptance tests. Check physical units, array shape and values against an independently derived result. Exercise the molecular and periodic boundaries of features that support both. Wrapper tests can additionally isolate argument conversion and error propagation.

Use Hypothesis for invariants that hold across a family of inputs. Generate quantities over the physical domain of the observable, such as rotations, path lengths or nonnegative displacement variances. Keep an explicit example for each known failure. Record a minimized failing input as a permanent regression. The EXAFS invariant test evaluates each generated spectrum against the analytic damped wave at every sampled wave number.

Run the checks for affected modules and their tests during development. For a release, run the complete Python tests, type checks and lint checks against the same source revision. Record the commands, tool versions and failures separately. The runtime parity suite checks the published result keys and the agreement of Python, ASE and Rust. Mypy checks annotations and the public extension stubs. Ruff checks Python source and tests.

```sh
python -m pytest python/tests python/test_packaging.py tests/test_axtb_parameter_import.py tests/test_parameter_bundle.py
python -m mypy --check-untyped-defs python/gxtb_rs python/tests
python -m ruff check python/gxtb_rs python/tests
```

Exercise warning propagation with `python -W error -m pytest` on the affected tests. Assert each expected scientific warning by category and diagnostic. Leave unexpected warnings visible as failures. Use Ruff's correctness rules for the Python verification scripts and reference generators as well. For a changed validation rule, include a deliberately broken fixture that demonstrates the intended failure.

For release evidence, hash the tested wheel, sdist and standalone CLI. Compare the packaged parameters, documentation and license files with the frozen source inventory. Check the wheel's `gxtb_rs/docs` resources and the `License-File` entries in both distributions. Exercise the standalone executable, installed console script and Python before adding ASE, then repeat a molecule and a periodic calculation through ASE and compare their energy and stress where applicable.

The Python stage in `tools/scripts/check.sh` uses `GXTB_PYTEST_VENV` and the maturin executable in that environment. Check the actual pytest result in the stage log. For release verification on POSIX, set `GXTB_API_SLOW=1` and `GXTB_RS_BIN` to the matching native executable to exercise the slow and CLI comparisons. Run the mypy and Ruff commands above explicitly. Record skipped, failed and passed results per stage. Build a wheel from the sdist and install it in its own environment as well as testing the original wheel. Check the reported version and numerical output in both installations. Check the original wheel, sdist and rebuilt wheel with `python tools/scripts/check_parameter_artifacts.py path/to/file.whl path/to/source.tar.gz path/to/rebuilt.whl`.

For a `manylinux_2_28_x86_64` wheel, build the release sdist in the official
PyPA Docker image pinned by digest. Provide the locked Cargo sources and
record the Rust and Maturin versions. Run Maturin with `--locked --offline
--compatibility manylinux_2_28 --auditwheel check`, and run `auditwheel show`
on the resulting archive. Verify the installed package and console script
from a clean container with only the wheel and its declared Python runtime
dependencies available. Exercise the minimum declared Python version and
record the actual interpreter versions and wheel tags.
[PyPA manylinux](https://github.com/pypa/manylinux) ·
[Maturin distribution guide](https://www.maturin.rs/distribution.html)

Remap the checkout, vendored Cargo sources and toolchain paths to relative
prefixes with `--remap-path-prefix` when building release binaries. Inspect the
archive entries and the native binaries for build-machine paths and incidental
contact information. Preserve the project maintainer's approved contact and
the author attributions required by references and license notices.
[Rust compiler path remapping](https://doc.rust-lang.org/rustc/remap-source-paths.html).
