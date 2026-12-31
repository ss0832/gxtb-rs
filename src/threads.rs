// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Thread-pool policy (design §12 (the thread-pool policy)).
//!
//! # The one unconditional rule
//!
//! `rayon` sizes its global pool from `available_parallelism()`, which counts
//! LOGICAL cpus. On a machine with simultaneous multi-threading that is twice
//! the number of physical cores, and this crate's hot loops are dense
//! floating-point kernels over matrices far larger than L2: two hardware
//! threads on one core share the same vector units and the same L1/L2, so the
//! second one adds scheduling, memory traffic and peak residency without
//! adding arithmetic throughput.
//!
//! There is no single best thread count — the knee moves with the system size
//! AND with the stage, so a fixed number would be wrong somewhere. What is NOT
//! conditional is the ceiling: never run more worker threads than there are
//! physical cores unless the caller explicitly asked for more. This module is
//! that ceiling and nothing else.
//!
//! # Why this cannot change a result
//!
//! Every parallel site in this crate uses the fixed-partition / ordered-collect
//! / serial-merge idiom precisely so that a value does not depend on the pool
//! size (design §12; `rayon`'s `fold`/`reduce`/`try_reduce` are forbidden here
//! because they group a sum by thread count and steal pattern, and `f64`
//! addition is not associative). `tests/thread_determinism.rs` is the falsifier
//! at the level a user sees: the molecular and periodic single points must be
//! bit-identical over pool sizes {1, 2, 3, 7, 16}. Changing the DEFAULT pool
//! size is therefore a change to how long a run takes and to how much memory it
//! peaks at, and to nothing else.
//!
//! # The caller keeps control
//!
//! `RAYON_NUM_THREADS` is left alone. If it is set, this module does not build
//! a pool at all and `rayon` reads the variable itself, so an explicit request
//! — including a deliberate oversubscription — is honoured exactly as before.
//! An embedder that has already installed its own global pool likewise keeps
//! it; the policy applies only when nobody has expressed a preference.

use std::sync::OnceLock;

/// `rayon`'s own environment knob. Left untouched on purpose: when it is set,
/// the caller has expressed a thread count and the policy steps aside.
pub const RAYON_THREADS_ENV: &str = "RAYON_NUM_THREADS";

/// Logical cpus, as the standard library reports them.
///
/// This is what `rayon` would use by default, and it is the upper bound on
/// anything this module returns.
pub fn logical_cpu_count() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

/// Physical cores, when the platform can be asked.
///
/// `None` means "not determinable here", which is a different statement from
/// "one core" and is why this is an `Option` rather than a number with a
/// silent fallback baked in.
pub fn physical_core_count() -> Option<usize> {
    detect_physical_cores()
}

/// The pool size this crate installs when nobody has asked for one: physical
/// cores where they can be counted, logical cpus where they cannot.
///
/// Clamped into `1..=logical_cpu_count()`: a topology that reports MORE
/// physical cores than the standard library reports cpus means the process is
/// restricted (a cgroup quota, an affinity mask, a container), and the
/// restriction outranks the hardware.
pub fn default_thread_count() -> usize {
    let logical = logical_cpu_count();
    match detect_physical_cores() {
        Some(physical) => physical.clamp(1, logical),
        None => logical,
    }
}

/// Install the default pool once per process and report the size in force.
///
/// Idempotent: the first call decides, every later call returns the same
/// number. Safe to call from several entry points (the CLI and the Python
/// module both do), and safe to call after an embedder has built its own pool
/// — that pool wins and its size is what comes back.
pub fn configure_global_thread_pool() -> usize {
    static CONFIGURED: OnceLock<usize> = OnceLock::new();
    *CONFIGURED.get_or_init(|| {
        if std::env::var_os(RAYON_THREADS_ENV).is_some() {
            // The caller named a count. `rayon` reads the variable when it
            // builds its global pool, so the right thing to do is nothing;
            // `current_num_threads` triggers that build and reports it.
            return rayon::current_num_threads();
        }
        let threads = default_thread_count();
        match rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
        {
            Ok(()) => threads,
            // A global pool already exists. Whoever built it outranks a
            // default, so the honest answer is its size, not the one that was
            // refused.
            Err(_) => rayon::current_num_threads(),
        }
    })
}

/// Give the calling thread a pool of its own in a process made by `fork`.
///
/// `fork` copies the calling thread alone: the workers of the global pool do
/// not exist in the child, and the first parallel loop there would wait for
/// them without end. The global pool cannot be replaced, so the calling thread
/// becomes the first worker of a new pool of the same size, which every
/// parallel loop that it starts then uses. Other threads of the child still
/// see the pool without workers.
///
/// In a child of such a child the calling thread is still the first worker of
/// a pool whose other workers are gone. It takes the tasks of a loop itself
/// when nobody else does, so its loops finish, one task after another, and
/// there is nothing to renew.
///
/// # Errors
/// The threads cannot be started.
pub fn renew_pool_after_fork() -> std::result::Result<usize, rayon::ThreadPoolBuildError> {
    if rayon::current_thread_index().is_some() {
        return Ok(1);
    }
    let threads = configure_global_thread_pool();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .use_current_thread()
        .build()?;
    // The pool has to live as long as its first worker, the calling thread.
    std::mem::forget(pool);
    Ok(threads)
}

/// Unique `(physical id, core id)` pairs in `/proc/cpuinfo`.
///
/// Records are blank-line separated and the last one need not be terminated,
/// which is why the pending pair is flushed after the loop as well as inside
/// it. A kernel that reports neither field (some virtual machines, and every
/// non-x86 topology that omits them) yields an empty set, reported as `None`.
#[cfg(target_os = "linux")]
fn detect_physical_cores() -> Option<usize> {
    use std::collections::BTreeSet;

    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut cores: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut package: Option<u32> = None;
    let mut core: Option<u32> = None;
    for line in text.lines() {
        if line.trim().is_empty() {
            if let (Some(p), Some(c)) = (package.take(), core.take()) {
                cores.insert((p, c));
            }
            package = None;
            core = None;
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "physical id" => package = value.trim().parse().ok(),
            "core id" => core = value.trim().parse().ok(),
            _ => {}
        }
    }
    if let (Some(p), Some(c)) = (package, core) {
        cores.insert((p, c));
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(not(target_os = "linux"))]
fn detect_physical_cores() -> Option<usize> {
    // No portable topology query in the standard library, and this crate does
    // not take a dependency for one. Returning `None` makes the fallback
    // (logical cpus, i.e. exactly rayon's own default) explicit rather than
    // stating a number that was never measured.
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_pool_never_oversubscribes_the_machine() {
        let logical = logical_cpu_count();
        let threads = default_thread_count();
        assert!(threads >= 1, "the pool must have at least one thread");
        assert!(
            threads <= logical,
            "default {threads} threads exceeds {logical} logical cpus"
        );
        if let Some(physical) = physical_core_count() {
            assert!(
                physical <= logical,
                "physical {physical} exceeds logical {logical}"
            );
            assert_eq!(
                threads,
                physical.clamp(1, logical),
                "the default must be the physical core count where it is known"
            );
        } else {
            assert_eq!(
                threads, logical,
                "with no topology the default must fall back to rayon's own"
            );
        }
    }

    #[test]
    fn configuring_twice_reports_the_same_pool() {
        let first = configure_global_thread_pool();
        let second = configure_global_thread_pool();
        assert_eq!(first, second);
        assert_eq!(
            first,
            rayon::current_num_threads(),
            "the reported size must be the pool actually in force"
        );
    }
}

/// Never hold a OnceLock initialization guard across nested Rayon work.
/// A worker waiting for nested jobs can execute another caller of this cache,
/// which would wait for the initialization suspended on that same worker
/// (`OnceLock::get_or_init` is not re-entrant: the standard library leaves
/// the outcome unspecified and currently deadlocks). Build outside the guard;
/// racing callers may build duplicate values, but all return the single
/// published value. Publication itself runs no Rayon work.
pub(crate) fn initialize_parallel_cache<T>(cache: &OnceLock<T>, build: impl FnOnce() -> T) -> &T {
    if let Some(value) = cache.get() {
        return value;
    }
    let value = build();
    let _ = cache.set(value);
    cache.get().expect("parallel cache has been published")
}
