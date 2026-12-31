// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Central access to environment variables (`DIAG_*` diagnostics and general).
//!
//! The validation effort accumulated a large set of env-gated
//! diagnostics (dump hooks, term toggles, probe scales). They are read
//! through this module so that (a) hot loops pay one hash lookup on a
//! process-wide snapshot instead of repeated `env::var` syscalls, and (b)
//! there is one place to discover what exists (`rg 'DIAG_[A-Z0-9_]+' src`).
//!
//! Conventions:
//! - `DIAG_NO_<TERM>`   disable an energy term (OFX/BOCORR/AES/D4/ACP, ...)
//! - `DIAG_DUMP_<X>`    write matrices/traces for offline comparison
//! - `DIAG_PRINT_<X>`   per-cycle prints (charges, SCC variables, ...)
//! - `DIAG_SCF_<X>`     SCF controls (tolerances, STEP_FROM density hook)
//! - probe scales (fit instruments) default to 1.0 and are no-ops when unset.
//!
//! Besides the `DIAG_*` snapshot, a second process-wide snapshot captures
//! ALL environment variables at first use (`env_flag`/`env_value`/
//! `env_parse_or`), so non-diagnostic controls (`GXTB_*`, `ACP_H0BASIS`,
//! `AES_FOCK_FULL`, ...) also avoid per-call env syscalls.
//!
//! The environment is snapshotted on first use: env vars must be set before
//! the first calculation starts (which is how every harness uses them).

use std::collections::HashMap;
use std::sync::OnceLock;

fn snapshot() -> &'static HashMap<String, String> {
    static SNAPSHOT: OnceLock<HashMap<String, String>> = OnceLock::new();
    SNAPSHOT.get_or_init(|| {
        std::env::vars()
            .filter(|(key, _)| key.starts_with("DIAG_"))
            .collect()
    })
}

fn env_snapshot() -> &'static HashMap<String, String> {
    static SNAPSHOT: OnceLock<HashMap<String, String>> = OnceLock::new();
    SNAPSHOT.get_or_init(|| std::env::vars().collect())
}

/// True when the variable is set (to any value). No prefix restriction.
pub fn env_flag(name: &str) -> bool {
    env_snapshot().contains_key(name)
}

/// The raw value, if set.
pub fn env_value(name: &str) -> Option<&'static str> {
    env_snapshot().get(name).map(String::as_str)
}

/// Parse with fallback: `default` when unset or unparsable.
pub fn env_parse_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    env_value(name)
        .and_then(|raw| raw.trim().parse().ok())
        .unwrap_or(default)
}

/// True when the diagnostic flag is set (to any value).
pub fn flag(name: &str) -> bool {
    debug_assert!(
        name.starts_with("DIAG_"),
        "diagnostic flags start with DIAG_"
    );
    snapshot().contains_key(name)
}

/// The raw value of a diagnostic variable, if set.
pub fn value(name: &str) -> Option<&'static str> {
    snapshot().get(name).map(String::as_str)
}

/// Parse a diagnostic variable, falling back to `default` when unset or
/// unparsable (probe scales, tolerances).
pub fn parse_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    value(name)
        .and_then(|raw| raw.trim().parse().ok())
        .unwrap_or(default)
}

/// The library-level warning sink (design §2.2 "convergence-reporting policy").
///
/// Library code must not `eprintln!`; it emits its WARNING lines here. By
/// default a line is printed to STDOUT immediately, carrying its fixed,
/// searchable prefix (`WARNING [cpscf]` for the response solvers). A caller
/// that wants the lines instead — a test, or a surface that collects
/// diagnostics — wraps the work in [`warning_sink::capture`], which redirects
/// this THREAD's emissions into a buffer. The capture is thread-local so
/// parallel tests never see each other's lines; a consumer that also carries
/// the warnings in its result type (the propagation rule) loses nothing
/// either way.
pub mod warning_sink {
    use std::cell::RefCell;

    thread_local! {
        static CAPTURE: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
    }

    /// Emit one warning line: buffered when a capture is active on this
    /// thread, printed to stdout otherwise.
    pub fn emit(line: &str) {
        let captured = CAPTURE.with(|cell| match cell.borrow_mut().as_mut() {
            Some(buffer) => {
                buffer.push(line.to_string());
                true
            }
            None => false,
        });
        if !captured {
            println!("{line}");
        }
    }

    /// Whether a capture is active on this thread.
    pub fn is_capturing() -> bool {
        CAPTURE.with(|cell| cell.borrow().is_some())
    }

    /// Whether a capture is active on this thread and already holds a line
    /// that starts with `prefix`.
    pub fn captured_with_prefix(prefix: &str) -> bool {
        CAPTURE.with(|cell| {
            cell.borrow().as_ref().is_some_and(|buffer| buffer.iter().any(|seen| seen.starts_with(prefix)))
        })
    }

    /// Run `f` with this thread's emissions buffered; returns its value and
    /// the lines emitted, restoring any outer capture afterwards.
    pub fn capture<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
        let outer = CAPTURE.with(|cell| cell.borrow_mut().replace(Vec::new()));
        let value = f();
        let lines = CAPTURE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let inner = slot.take().unwrap_or_default();
            *slot = outer;
            inner
        });
        (value, lines)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn capture_collects_and_restores() {
            let ((), lines) = capture(|| {
                emit("WARNING [test] one");
                let ((), inner) = capture(|| emit("WARNING [test] nested"));
                assert_eq!(inner, ["WARNING [test] nested".to_string()]);
                emit("WARNING [test] two");
            });
            assert_eq!(
                lines,
                [
                    "WARNING [test] one".to_string(),
                    "WARNING [test] two".to_string()
                ]
            );
        }

        #[test]
        fn a_captured_prefix_is_seen_only_inside_its_capture() {
            assert!(!captured_with_prefix("WARNING [test]"));
            let ((), _) = capture(|| {
                assert!(!captured_with_prefix("WARNING [test]"));
                emit("WARNING [test] seen");
                assert!(captured_with_prefix("WARNING [test]"));
                assert!(!captured_with_prefix("WARNING [other]"));
            });
            assert!(!captured_with_prefix("WARNING [test]"));
        }
    }
}

/// Print one elapsed lap on stderr and restart `clock`.
///
/// The three `DIAG_*_TIMING` lap macros (`frozen_total`, `state_generation`)
/// share this so the reset happens THROUGH a `&mut`: each lap's `Instant` is
/// read by the next lap, and the final section's reset -- which nothing reads,
/// since the run ends there -- is an ordinary store rather than a dead local
/// assignment. That is what lets those functions carry no
/// `allow(unused_assignments)`.
pub(crate) fn report_lap(prefix: &str, label: &str, clock: &mut std::time::Instant) {
    eprintln!("{prefix}: {label} = {:.2?}", clock.elapsed());
    *clock = std::time::Instant::now();
}

/// Print the process's current and peak resident set beside a label when
/// `DIAG_RSS` is set. Linux only (`/proc/self/status`); a no-op elsewhere and
/// when the flag is unset, so it can sit on production paths.
///
/// This exists for design §12 (response caching and streaming (iv)): the scaling probe measures the peak per
/// STAGE, which says how big the wall is but not which allocation builds it.
/// Placed at the family boundaries of `build_generated_cycle` and the legs of
/// `calculator::calculate`, it turns "16 families' worth" into a named list.
pub fn rss_lap(label: &str) {
    if !env_flag("DIAG_RSS") {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            let field = |key: &str| -> Option<u64> {
                status
                    .lines()
                    .find(|line| line.starts_with(key))
                    .and_then(|line| line.split_whitespace().nth(1))
                    .and_then(|value| value.parse::<u64>().ok())
            };
            let rss = field("VmRSS:").unwrap_or(0) as f64 / 1024.0;
            let hwm = field("VmHWM:").unwrap_or(0) as f64 / 1024.0;
            eprintln!("RSS LAP {label:<48} rss={rss:9.1} MiB  hwm={hwm:9.1} MiB");
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        eprintln!("RSS LAP {label:<48} (unavailable on this platform)");
    }
}
