// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Memory admission for the dense algorithms that have no other size limit.
//!
//! A calculation states what it is about to store, and [`admit`] compares the
//! sum with a budget: the limit given by the caller, or the memory that the
//! operating system reports as available. Where neither exists the request is
//! admitted, and the large arrays are reserved fallibly with [`reserve`], so
//! that a refused allocation is an error of the calculation.

use crate::{GxtbError, Result};

/// Bytes that a new allocation can use before the system starts to swap or a
/// container limit stops the process. `None` where the platform does not
/// report it through a file that the standard library can read.
pub fn available_bytes() -> Option<u64> {
    let read = |path: &str| std::fs::read_to_string(path).ok();
    let system = read("/proc/meminfo").and_then(|text| meminfo_available(&text));
    let container = cgroup_headroom(
        read("/sys/fs/cgroup/memory.max").as_deref(),
        read("/sys/fs/cgroup/memory.current").as_deref(),
    )
    .or_else(|| {
        cgroup_headroom(
            read("/sys/fs/cgroup/memory/memory.limit_in_bytes").as_deref(),
            read("/sys/fs/cgroup/memory/memory.usage_in_bytes").as_deref(),
        )
    });
    match (system, container) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn meminfo_available(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let mut fields = line.split_whitespace().skip(1);
    let value = fields.next()?.parse::<u64>().ok()?;
    match fields.next() {
        Some("kB") => value.checked_mul(1024),
        None => Some(value),
        Some(_) => None,
    }
}

fn cgroup_headroom(limit: Option<&str>, used: Option<&str>) -> Option<u64> {
    // "max" is the unlimited group and does not parse.
    let limit = limit?.trim().parse::<u64>().ok()?;
    let used = used?.trim().parse::<u64>().ok()?;
    Some(limit.saturating_sub(used))
}

/// Compare the bytes that `purpose` needs with the caller's limit, or with the
/// available memory when no limit is given. `None` for `required` means that
/// the size does not fit the integer range.
pub fn admit(purpose: &str, required: Option<u64>, limit: Option<u64>) -> Result<()> {
    admit_against(purpose, required, limit, available_bytes)
}

fn admit_against(
    purpose: &str,
    required: Option<u64>,
    limit: Option<u64>,
    available: impl FnOnce() -> Option<u64>,
) -> Result<()> {
    let refuse = |message: String| Err(GxtbError::InvalidInput(message));
    let Some(required) = required.filter(|&n| usize::try_from(n).is_ok()) else {
        return refuse(format!(
            "{purpose}: the required memory exceeds the address range"
        ));
    };
    let (budget, source) = match limit {
        Some(limit) => (limit, "the memory limit is"),
        None => match available() {
            Some(bytes) => (bytes, "the available memory is"),
            None => return Ok(()),
        },
    };
    if required > budget {
        return refuse(format!(
            "{purpose} needs about {}, and {source} {}",
            readable(required),
            readable(budget)
        ));
    }
    Ok(())
}

/// Reserve space for `len` numbers, reporting a refused allocation as an error.
pub fn reserve(purpose: &str, len: usize) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| {
        GxtbError::InvalidInput(format!(
            "{purpose}: the system refused an allocation of {}",
            readable((len as u64).saturating_mul(8))
        ))
    })?;
    Ok(values)
}

fn readable(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_is_read_in_bytes_and_malformed_text_is_ignored() {
        let text = "MemTotal: 100 kB\nMemFree: 7 kB\nMemAvailable:   42 kB\n";
        assert_eq!(meminfo_available(text), Some(42 * 1024));
        assert_eq!(meminfo_available("MemAvailable: 42\n"), Some(42));
        for bad in [
            "",
            "MemTotal: 100 kB\n",
            "MemAvailable:\n",
            "MemAvailable: x kB\n",
            "MemAvailable: -1 kB\n",
            "MemAvailable: 3 MB\n",
            "MemAvailable: 18446744073709551615 kB\n",
        ] {
            assert_eq!(meminfo_available(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn container_headroom_covers_unlimited_exceeded_and_missing_files() {
        assert_eq!(cgroup_headroom(Some("100\n"), Some("40\n")), Some(60));
        assert_eq!(cgroup_headroom(Some("100"), Some("100")), Some(0));
        assert_eq!(cgroup_headroom(Some("100"), Some("140")), Some(0));
        assert_eq!(cgroup_headroom(Some("max\n"), Some("40")), None);
        assert_eq!(cgroup_headroom(Some("100"), None), None);
        assert_eq!(cgroup_headroom(None, Some("40")), None);
    }

    #[test]
    fn the_limit_is_inclusive_and_takes_precedence_over_the_system() {
        let never = || -> Option<u64> { panic!("the system value is not needed") };
        assert!(admit_against("x", Some(10), Some(10), never).is_ok());
        assert!(admit_against("x", Some(11), Some(10), never).is_err());
        assert!(admit_against("x", Some(0), Some(0), never).is_ok());
        assert!(admit_against("x", Some(10), None, || Some(10)).is_ok());
        assert!(admit_against("x", Some(11), None, || Some(10)).is_err());
        assert!(admit_against("x", Some(1 << 40), None, || None).is_ok());
        assert!(admit_against("x", None, Some(u64::MAX), never).is_err());
    }

    #[test]
    fn a_refusal_names_the_purpose_both_sizes_and_their_source() {
        let text = |limit, system: Option<u64>| {
            admit_against("the test array", Some(3 << 30), limit, || system)
                .unwrap_err()
                .to_string()
        };
        let by_limit = text(Some(1 << 20), None);
        assert!(by_limit.contains("the test array needs about 3.0 GiB"));
        assert!(by_limit.contains("the memory limit is 1.0 MiB"));
        assert!(text(None, Some(512)).contains("the available memory is 512 B"));
    }

    #[test]
    fn an_impossible_reservation_is_an_error_and_a_possible_one_has_capacity() {
        assert!(reserve("x", usize::MAX).is_err());
        assert!(reserve("x", 17).unwrap().capacity() >= 17);
        assert!(reserve("x", 0).unwrap().is_empty());
    }
}
