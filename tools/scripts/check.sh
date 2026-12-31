#!/usr/bin/env bash
# This file is part of gxtb-rs.
# Dev gate: build, lints (clippy + rustdoc), strict bit-parity, full suite.
# Usage: tools/scripts/check.sh [regen]   — 'regen' rewrites the bit-parity baselines.
#        GXTB_CHECK_SKIP_LINTS=1    — skip the lint stage (iteration only).
set -u
cd "$(dirname "$0")/../.."

echo "== project source headers and generated Rust tables =="
python3 -B tools/scripts/source_headers.py --check || exit 1
python3 -B tools/scripts/generate_eeqbc_data.py --check || exit 1

echo "== parameter sources and installation copies =="
if ! python3 -B tools/scripts/parameters.py --check; then
  echo "PARAMETER BUNDLE CHECK FAILED"
  exit 1
fi

echo "== build =="
build_log=$(cargo build --release 2>&1)
build_status=$?
errors=$(printf '%s\n' "$build_log" | grep -cE '^error')
# Cargo-level output-filename-collision warnings are excluded BY NAME below;
# every other warning still counts. `|| true` because `grep -c` exits 1 when it
# matches nothing, which is the GOOD case here and must not trip `set -e`.
collisions=$(printf '%s\n' "$build_log" | grep -cE '^warning: output filename collision' || true)
warnings=$(printf '%s\n' "$build_log" \
  | grep -E '^warning' | grep -vcE '^warning: output filename collision' || true)
echo "errors=$errors warnings=$warnings (excluded $collisions cargo output-filename collisions)"
# Why that exclusion is scoping and not weakening: rustc names the PDB after the
# CRATE name, so the bin `gxtb-rs` normalises onto the lib `gxtb_rs` and both
# plan `target/release/gxtb_rs.pdb`. Neither name can move -- `gxtb-rs` is the
# published CLI (and `[project.scripts]`), `gxtb_rs` is the Python import name --
# so a fresh Windows release build ALWAYS emits it and no edit to this
# repository can silence it. It is therefore excluded by its exact text rather
# than by a blanket filter, still printed, and PINNED: a third colliding target,
# or a different pair, still fails this gate.
if [ "$collisions" -gt 2 ]; then
  echo "OUTPUT FILENAME COLLISIONS ($collisions) — expected at most the 2 known bin/lib PDB collisions"
  printf '%s\n' "$build_log" | grep -E '^warning: output filename collision' -A 3
  exit 1
fi
if [ "$errors" != "0" ] || [ "$build_status" != "0" ]; then
  printf '%s\n' "$build_log" | grep -E '^error' -A 6 | head -50
  exit 1
fi
# Warnings were counted but never gated, so a warning-clean tree could go out of date
# silently between audits. The project's standing bar is ZERO.
#
# NOTE on what this can and cannot see: an up-to-date incremental build emits
# no warnings at all, so a warning-carrying tree passes THIS check whenever
# nothing recompiled. The clippy stage below is the one that actually re-lints
# every target on every run (cargo re-runs clippy even when the build is
# fresh), so it — not this counter — is the standing warning gate. This stays
# as the cheap first look and as the gate for a genuinely fresh build.
if [ "$warnings" != "0" ]; then
  echo "BUILD WARNINGS ($warnings) — the standing bar is zero"
  printf '%s\n' "$build_log" | grep -E '^warning' -A 6 | head -40
  exit 1
fi

# Lints belong in the pre-commit gate, not only in audit rounds: both of these
# were repeatedly run by hand and were the two gates the script never had.
if [ "${GXTB_CHECK_SKIP_LINTS:-0}" != "1" ]; then
  echo "== clippy (all targets, -D warnings) =="
  clippy_log=$(cargo clippy --all-targets --release -- -D warnings 2>&1)
  if [ $? != "0" ]; then
    printf '%s\n' "$clippy_log" | grep -E '^error|^warning' -A 6 | head -60
    echo "clippy FAILED"
    exit 1
  fi
  echo "clippy clean"

  echo "== rustdoc (-D warnings) =="
  doc_log=$(RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --release 2>&1)
  if [ $? != "0" ]; then
    printf '%s\n' "$doc_log" | grep -E '^error|^warning' -A 6 | head -40
    echo "rustdoc FAILED"
    exit 1
  fi
  echo "rustdoc clean"
fi

# Doctests are NOT run by cargo-nextest (it only runs test binaries), so the
# convention registry (`src/response/conventions.rs`, the executable form of
# design §0.4) and the jet table/gate examples were inert under this gate until
# this stage existed. Doctests are TESTS, not lints, so this stage sits
# outside the GXTB_CHECK_SKIP_LINTS guard. Exit code
# captured; a doctest count floor guards against a silently empty run.
echo "== doctests =="
doctest_log=$(cargo test --release --doc 2>&1)
doctest_exit=$?
doctest_summary=$(printf '%s\n' "$doctest_log" | grep -E '^test result' | tail -1)
doctest_passed=$(printf '%s\n' "$doctest_summary" | grep -oE '[0-9]+ passed' | grep -oE '[0-9]+')
echo "$doctest_summary"
if [ "$doctest_exit" != "0" ] || [ -z "$doctest_passed" ] || [ "$doctest_passed" -lt 10 ]; then
  echo "DOCTESTS FAILED (exit $doctest_exit, passed=${doctest_passed:-0}, floor 10)"
  printf '%s\n' "$doctest_log" | grep -E 'FAILED|panicked|^error' -A 6 | head -40
  exit 1
fi

if [ "${1:-}" = "regen" ]; then
  echo "== bit-parity regen =="
  rm -f tests/bitparity/*.hex
  GXTB_BITPARITY=regen cargo test --release --test bitparity_snapshots 2>&1 | grep 'test result'
fi

echo "== bit-parity strict =="
# The exit code MUST be captured, not piped away: `cmd | grep | head` reports
# head's status, so a strict bit-parity FAILURE used to print "test result:
# FAILED" and let the script walk on to "ALL GREEN" — the same hole the
# suite-count floor below exists to close. The full nextest run further down
# re-runs this binary WITHOUT GXTB_BITPARITY, i.e. in TOLERANT mode (1e-10),
# so it cannot catch a strict bit drift: this step is the only strict gate.
bitparity_log=$(GXTB_BITPARITY=strict cargo test --release --test bitparity_snapshots 2>&1)
bitparity_exit=$?
printf '%s\n' "$bitparity_log" | grep -E 'test result|panicked' | head -5
bitparity_ok=$(printf '%s\n' "$bitparity_log" | grep -c 'test result: ok')
if [ "$bitparity_exit" != "0" ] || [ "$bitparity_ok" = "0" ]; then
  echo "STRICT BIT PARITY FAILED (exit $bitparity_exit)"
  printf '%s\n' "$bitparity_log" \
    | grep -E '^error|FAILED|panicked|bit mismatch|snapshot length' -A 4 | head -40
  exit 1
fi

echo "== full suite (no-fail-fast) =="
# cargo-nextest parallelizes ACROSS test binaries (plain `cargo test` runs
# them one at a time, so 16 cores idle behind single long tests). -j caps
# concurrent tests and RAYON_NUM_THREADS caps threads per test: 4x4 fits the
# current 7 GB WSL memory budget (raise GXTB_NEXTEST_J after the WSL cap is
# 12 GB). Falls back to plain cargo test when nextest is not installed.
# Detect through cargo itself: cargo resolves subcommands from $CARGO_HOME/bin,
# which is NOT necessarily on PATH — `command -v cargo-nextest` said "no" on a
# machine where `cargo nextest` worked, and this gate silently took the slow
# path for a full cycle.
if cargo nextest --version >/dev/null 2>&1; then
  nextest_jobs="${GXTB_NEXTEST_J:-4}"
  rayon_threads="${GXTB_RAYON_THREADS:-4}"
  log=$(RAYON_NUM_THREADS="$rayon_threads" cargo nextest run --release \
        --no-fail-fast -j "$nextest_jobs" 2>&1)
  test_exit=$?
  summary=$(printf '%s\n' "$log" | grep -E '^\s*Summary' | tail -1)
  echo "$summary (nextest -j $nextest_jobs, rayon $rayon_threads)"
  tests_run=$(printf '%s\n' "$summary" | grep -oE '[0-9]+ tests run' | grep -oE '[0-9]+')
  failed=$(printf '%s\n' "$summary" | grep -oE '[0-9]+ failed' | grep -oE '[0-9]+')
  failed=${failed:-0}
  if [ "$failed" != "0" ] || [ "$test_exit" != "0" ]; then
    echo "nextest exited $test_exit with $failed failures"
    # The RAW log is written to a file before anything is summarised.
    #
    # Why: this branch used to be `grep ... -A 4 | head -60`, and a 4-failure
    # run printed only 3 of them -- the fourth was past line 60. That is the
    # same hole as the `tail -60` that once hid 2 of 5, and it costs a full
    # 2-hour re-run to recover what the gate already knew. A gate that
    # discards its own evidence makes the NEXT run mandatory.
    #
    # The names come from nextest's own final listing (the `FAIL [` lines),
    # which is one line per failure and therefore cannot be truncated by a
    # bound chosen for readability.
    mkdir -p .scratch
    printf '%s\n' "$log" > .scratch/nextest_full.log
    echo "--- failing tests (complete list) ---"
    printf '%s\n' "$log" | grep -E '^\s+FAIL \[' | sed 's/^[[:space:]]*/  /'
    echo "--- first failures in detail (full log: .scratch/nextest_full.log) ---"
    printf '%s\n' "$log" | grep -E 'FAIL|panicked|^error' -A 4 | head -60
    exit 1
  fi
  # ZERO (or few) tests run is not success — it is what a test-phase COMPILE
  # failure looks like. The floor sits far below the real count (~900) so it
  # never trips on a legitimate reduction.
  if [ -z "$tests_run" ] || [ "$tests_run" -lt 500 ]; then
    echo "CHECK: only ${tests_run:-0} tests ran — test-phase compile failure?"
    printf '%s\n' "$log" | grep -E '^error' -A 6 | head -50
    exit 1
  fi
else
  log=$(cargo test --release --no-fail-fast 2>&1)
  test_exit=$?
  ok=$(printf '%s\n' "$log" | grep -c 'test result: ok')
  failed=$(printf '%s\n' "$log" | grep -c 'test result: FAILED')
  echo "ok_suites=$ok failed_suites=$failed (plain cargo test; install cargo-nextest for the parallel path)"
  if [ "$failed" != "0" ]; then
    printf '%s\n' "$log" | grep -E 'FAILED|panicked' | head -20
    exit 1
  fi
  # ZERO passing suites is not success — it is what a test-phase COMPILE
  # failure looks like (cargo runs nothing, so nothing fails either). This
  # exact hole reported "ALL GREEN" over a broken build once; hence the floor
  # and the exit code check.
  if [ "$ok" -lt 5 ]; then
    echo "CHECK: only $ok suites ran — test-phase compile failure?"
    printf '%s\n' "$log" | grep -E '^error' -A 6 | head -50
    exit 1
  fi
  if [ "$test_exit" != "0" ]; then
    echo "cargo test exited $test_exit"
    printf '%s\n' "$log" | grep -E '^error|FAILED|panicked' -A 4 | head -40
    exit 1
  fi
fi

# The three-surface Python/ASE suite (design §11c (surface completion) / compliance
# a review finding + an audit). `python/tests` was outside every standard gate:
# it was run by hand during the surface-wiring backlog and by nothing afterwards, so a Python or ASE
# surface could go out of date between deliveries while `cargo test` stayed green.
#
# It needs a built extension, which needs maturin and a venv, which is a
# machine-local thing this repository must not hard-code. So the stage is
# OPT-IN through GXTB_PYTEST_VENV — and when it does not run it says so out
# loud. A silent skip is what made this gate absent in the first place.
echo "== python/ase suite =="
pytest_venv="${GXTB_PYTEST_VENV:-}"
if [ -z "$pytest_venv" ] || [ ! -f "$pytest_venv/bin/activate" ]; then
  echo "pytest stage SKIPPED (set GXTB_PYTEST_VENV=/path/to/venv with maturin installed)"
else
  # `set -u` is relaxed across the activate script only: some venv/conda
  # activate scripts expand variables they have not set yet, and under `-u`
  # that would abort the whole gate on the user's shell layout rather than on
  # anything about this repository.
  set +u
  # shellcheck disable=SC1090  # the path is the user's, by design
  . "$pytest_venv/bin/activate"
  # Check the EXECUTABLE, not the module. These are not the same thing: a venv
  # created with --system-site-packages can IMPORT maturin from the parent
  # environment while having no `maturin` on PATH, so the old `import maturin`
  # guard passed and the stage then died on `maturin: command not found` —
  # turning an intended loud SKIP into a hard gate failure.
  set -u
  if ! command -v maturin >/dev/null 2>&1; then
    echo "pytest stage SKIPPED (GXTB_PYTEST_VENV=$pytest_venv has no maturin EXECUTABLE on PATH)"
  else
    develop_log=$(maturin develop --release 2>&1)
    develop_exit=$?
    if [ "$develop_exit" != "0" ]; then
      printf '%s\n' "$develop_log" | tail -20
      echo "maturin develop FAILED (exit $develop_exit)"
      exit 1
    fi
    # R9: the CLI cross-checks in python/tests are gated on GXTB_RS_BIN and
    # were therefore SKIPPED on every run that did not set it — i.e. always.
    # The release binary is right there; point at it so they actually run.
    export GXTB_RS_BIN="$PWD/target/release/gxtb-rs"
    pytest_log=$(python -m pytest python/tests -q 2>&1)
    pytest_exit=$?
    pytest_summary=$(printf '%s\n' "$pytest_log" | tail -3)
    echo "$pytest_summary"
    pytest_passed=$(printf '%s\n' "$pytest_log" \
      | grep -oE '[0-9]+ passed' | tail -1 | grep -oE '[0-9]+')
    # A passed-count floor, for the same reason the nextest stage has one:
    # a collection error reports "no tests ran" with an exit code that is easy
    # to mistake for success, and an empty run is not a green one.
    if [ "$pytest_exit" != "0" ] || [ -z "$pytest_passed" ] || [ "$pytest_passed" -lt 40 ]; then
      echo "PYTEST FAILED (exit $pytest_exit, passed=${pytest_passed:-0}, floor 40)"
      printf '%s\n' "$pytest_log" | grep -E 'FAILED|ERROR|Error' -A 4 | head -40
      exit 1
    fi
  fi
fi
echo "ALL GREEN"
