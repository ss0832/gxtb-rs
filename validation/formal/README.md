# Formal verification

`verify.py` proves properties of selected functions of gxtb-rs with the
[Z3](https://github.com/Z3Prover/z3) theorem prover. It reads the functions
from `src/` each time, so a proof is about the code as it stands and not about
a copy of its formulas.

This does not replace the numerical validation. A proof here says that a table
index stays in range, that a sign is right, or that a hand-written derivative is
the derivative of the value next to it. It does not say that the energy of a
molecule is accurate, that an iteration converges, or that a parameter has the
right value. Finite differences, reference programs and the test suites remain
the evidence for those.

Users of the library, the command line and the Python package never need Z3.
This folder is not part of the published crate.

## Running it

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r validation/formal/requirements.txt
.venv/bin/python validation/formal/verify.py
```

A complete run takes about one minute on four cores. Other uses:

| Command | Effect |
| --- | --- |
| `verify.py --list` | print the claims |
| `verify.py --only kernel` | check the claims whose name contains `kernel` |
| `verify.py --no-faults` | skip the deliberate faults |
| `verify.py --seed 7` | use another random seed; the outcome must not depend on it |
| `verify.py --write` | complete run that also updates `results.md` and `proved-sources.txt` |
| `verify.py --compare` | compare the evaluator with `rustc` (needs a Rust toolchain) |

The exit status is 0 only if every claim was proved and every deliberate fault
was caught. [`results.md`](results.md) lists the claims with their limits.

## What the domains mean

Each claim belongs to one domain. The domains are different kinds of statement
and are never mixed.

| Domain | Subject | What it leaves open |
| --- | --- | --- |
| integer | Rust integers of any size the type allows. Overflow, division by zero and indices out of range are separate obligations. | the memory a size asks for |
| bit vector | every pattern of a fixed-width word | wider words than stated |
| floating point | IEEE 754 binary64 with round-to-nearest, bit by bit | everything outside the stated facts |
| finite cases | all members of a finite set, computed without a solver | members outside the set |
| real | an `f64` expression read as a formula over the real numbers | **rounding**, overflow of intermediate values, and the accuracy of `exp`, `erf`, `tanh`, `sqrt` and `powf` |

All derivative claims are real-number claims. They exclude a wrong factor, sign,
index or missing term. They do not exclude cancellation: a formula can be right
and still lose digits.

## How a proof is tied to the Rust code

1. `rustsrc.py` parses the function text in `src/`.
2. `evaluate.py` runs it with unknowns in place of the arguments. Every branch
   becomes a separate path with its condition.
3. For a derivative, `calculus.py` differentiates the value function by the
   textbook rules, clears the denominators, names each transcendental term and
   gives Z3 the statement that both sides differ. Z3 may use only elementary
   facts about the named terms, such as `exp(t) > 0` and `sqrt(x)² = x`. Every
   division, root and power that occurs must be shown to be defined.
4. Z3 looks for a counterexample. "Proved" means that none exists.

Three checks guard this chain.

- **Deliberate faults.** Each claim lists changes of the source text, such as a
  flipped sign or a wrong stride. With the change in place the same claim must
  yield a counterexample. A claim that no fault can break would prove nothing.
- **Satisfiable hypotheses.** Before each proof the hypotheses are shown to
  have a solution, so nothing is proved from a contradiction.
- **Comparison with rustc.** `verify.py --compare` pastes the text of the proved
  functions into a program, compiles it and compares it with the evaluator on
  random arguments, including zeros and arguments that panic. Methods and
  functions with other argument types are not compared.

`tests/formal_sources.rs` runs with `cargo test` and needs no Python. It fails
when a function or constant that a proof read has changed since the last
complete run. Comments and white space do not count. After such a change:

1. Run `verify.py`. A refuted claim comes with a counterexample.
2. If the change is intended and the claim still says the right thing, run
   `verify.py --write` and commit both files with the change.

## Choice of properties

A property was chosen when it is exact, when tests can easily miss its failure,
and when a solver can settle it for all inputs:

- packed and periodic indices, pair and permutation tables, sampling grids;
- signs of determinants and time reversal;
- the k-point reduction for any number of points;
- hand-written first, second and third derivatives;
- end values, smoothness, range and partition sums of switching functions;
- the index tables, product and composition of the Taylor jets.

## What is not proved

- Sizes beyond the ones a claim names. The statements about packed indices,
  tori and the k-point reduction hold for every size that can be stored. The determinant signs are
  proved for the word lengths in the source, time reversal for at most 7
  orbitals, and the Taylor jets for the listed shapes, not for every number of
  variables or orders.
- Rounding errors of energies, gradients and responses.
- Convergence and correctness of self-consistent, response and eigenvalue
  solvers; linear algebra in general.
- Integrals over basis functions, quadrature errors and lattice-sum truncation.
- The accuracy of the special functions. `erf` and `erfc` enter as the exact
  functions; their approximations are covered by the unit tests.
- Parameter values, and whether an equation is the one of the cited paper.
- How the kernels are combined into matrices, gradients and Hessians, apart
  from the claims named in `results.md`.
- Constructions that expand near-cancelling expressions into series, unless a
  claim says so. The derivative of the 16-term series of the Born integral and
  the logarithmic fallback of the dispersion charge scaling are examples.
- Combinations of command-line options.
- `unsafe` code, concurrency and the Python bindings.

The proofs also trust Z3, the parser and evaluator in this folder, and the
Rust compiler.

## Adding a claim

Add a function with the `@claim` decorator to the `claims_*.py` module of its
subject. State the domain, one sentence that is true as written, at least one
deliberate fault, and the limits. `Context.is_derivative` covers most
derivatives: name the two functions, the variable and the parameters.
