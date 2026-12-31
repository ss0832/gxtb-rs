// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const PROFILE_ENV: &str = "RUST_GXTB_PROFILE";

#[derive(Clone, Debug, PartialEq)]
pub struct ProfileSample {
    pub label: String,
    pub calls: u64,
    pub total: Duration,
}

#[derive(Clone, Copy, Debug, Default)]
struct ProfileEntry {
    calls: u64,
    total: Duration,
}

pub struct ProfileScope {
    state: Option<(&'static str, Instant)>,
}

impl Drop for ProfileScope {
    fn drop(&mut self) {
        if let Some((label, start)) = self.state.take() {
            record_duration(label, start.elapsed());
        }
    }
}

pub fn profile_enabled() -> bool {
    // Snapshotted once: profile_scope sits in hot loops, so the env lookup
    // must not be a per-call syscall. Set RUST_GXTB_PROFILE before the first
    // calculation (same convention as the DIAG_* snapshot in `diagnostics`).
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var(PROFILE_ENV) {
        Ok(value) => {
            let normalized = value.trim().to_ascii_lowercase();
            !normalized.is_empty() && normalized != "0" && normalized != "false"
        }
        Err(_) => false,
    })
}

pub fn profile_scope(label: &'static str) -> ProfileScope {
    if profile_enabled() {
        ProfileScope {
            state: Some((label, Instant::now())),
        }
    } else {
        ProfileScope { state: None }
    }
}

/// Fold `calls` externally timed intervals totalling `total` into `label`,
/// in ONE map update under ONE lock.
///
/// Two independent reasons, both measured, both worth keeping -- this
/// function was written twice on the same day by two contributors and each doc
/// gave only one of them:
///
/// * **Overhead.** A [`ProfileScope`] costs a mutex lock and a `BTreeMap`
///   lookup per interval. That is nothing at the hundreds of calls the
///   integral scopes see and prohibitive at the MILLIONS a per-edge loop sees:
///   the instrument would be most of what it measures.
/// * **Contention.** A scope entered per periodic image takes the GLOBAL
///   mutex, which serializes the rayon workers walking the image list. The
///   profile would then report a cost it had itself created -- a worse
///   failure than overhead, because the number looks plausible.
///
/// A hot loop therefore times itself into a local `Duration`, counts its own
/// iterations, and reports both here exactly once. The profile keeps the
/// LOAD-IMMUNE quantity (the call count) beside the time, which is the half
/// that stays readable on a shared box.
///
/// A no-op unless [`profile_enabled`], so the caller's `Instant::now()` is
/// the only thing left to guard ([`profile_enabled`] is a snapshotted
/// `OnceLock`, not a syscall).
pub fn record_batch(label: &'static str, calls: u64, total: Duration) {
    if !profile_enabled() || calls == 0 {
        return;
    }
    let mut entries = profile_entries().lock().expect("profile mutex poisoned");
    let entry = entries.entry(label).or_default();
    entry.calls += calls;
    entry.total += total;
}

pub fn reset_profile() {
    let mut entries = profile_entries().lock().expect("profile mutex poisoned");
    entries.clear();
}

pub fn profile_snapshot() -> Vec<ProfileSample> {
    let entries = profile_entries().lock().expect("profile mutex poisoned");
    entries
        .iter()
        .map(|(label, entry)| ProfileSample {
            label: (*label).to_string(),
            calls: entry.calls,
            total: entry.total,
        })
        .collect()
}

pub fn format_profile_report() -> Option<String> {
    let snapshot = profile_snapshot();
    if snapshot.is_empty() {
        return None;
    }

    let mut out = String::from("gxtb-rs profile\n");
    out.push_str("label,calls,total_ms,avg_ms\n");
    for sample in snapshot {
        let total_ms = sample.total.as_secs_f64() * 1000.0;
        let avg_ms = total_ms / sample.calls as f64;
        let _ = writeln!(
            out,
            "{},{},{:.6},{:.6}",
            sample.label, sample.calls, total_ms, avg_ms
        );
    }
    Some(out)
}

pub fn print_profile_report() {
    if profile_enabled()
        && let Some(report) = format_profile_report()
    {
        eprintln!("{report}");
    }
}

fn record_duration(label: &'static str, elapsed: Duration) {
    let mut entries = profile_entries().lock().expect("profile mutex poisoned");
    let entry = entries.entry(label).or_default();
    entry.calls += 1;
    entry.total += elapsed;
}

fn profile_entries() -> &'static Mutex<BTreeMap<&'static str, ProfileEntry>> {
    static ENTRIES: OnceLock<Mutex<BTreeMap<&'static str, ProfileEntry>>> = OnceLock::new();
    ENTRIES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_records_accumulates_and_resets_samples() {
        reset_profile();
        record_duration("b.section", Duration::from_millis(2));
        record_duration("a.section", Duration::from_millis(3));
        record_duration("b.section", Duration::from_millis(5));

        let snapshot = profile_snapshot();
        assert_eq!(snapshot[0].label, "a.section");
        assert_eq!(snapshot[0].calls, 1);
        assert_eq!(snapshot[0].total, Duration::from_millis(3));
        assert_eq!(snapshot[1].label, "b.section");
        assert_eq!(snapshot[1].calls, 2);
        assert_eq!(snapshot[1].total, Duration::from_millis(7));

        let report = format_profile_report().unwrap();
        assert!(report.contains("label,calls,total_ms,avg_ms"));
        reset_profile();
        assert!(profile_snapshot().is_empty());
    }
}
