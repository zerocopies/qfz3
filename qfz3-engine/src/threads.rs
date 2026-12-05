//! Physical-core detection for CPU-backend thread pinning.
//!
//! ggml's CPU backend performs best when its thread count matches the
//! machine's *physical* core count rather than the logical (hyperthreaded)
//! count. Where the OS exposes the physical topology (Linux sysfs) we count
//! unique physical cores; otherwise we fall back to the logical parallelism
//! reported by the platform.

/// Number of physical cores if detectable, clamped by the scheduler's
/// available parallelism (respects cgroup quotas), else that quota. Always >= 1.
pub fn detect_physical_cores() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(target_os = "linux")]
    if let Some(n) = linux_physical_cores() {
        return n.max(1).min(logical);
    }
    logical
}

#[cfg(target_os = "linux")]
fn linux_physical_cores() -> Option<usize> {
    let base = std::path::Path::new("/sys/devices/system/cpu");
    let mut pairs = std::collections::BTreeSet::new();
    let entries = std::fs::read_dir(base).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let topo = entry.path().join("topology");
        let package = std::fs::read_to_string(topo.join("physical_package_id")).ok()?;
        let core = std::fs::read_to_string(topo.join("core_id")).ok()?;
        let package: u32 = package.trim().parse().ok()?;
        let core: u32 = core.trim().parse().ok()?;
        pairs.insert((package, core));
    }
    if pairs.is_empty() {
        None
    } else {
        Some(pairs.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_is_at_least_one() {
        assert!(detect_physical_cores() >= 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_detection_is_consistent() {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let n = linux_physical_cores();
        if let Some(n) = n {
            assert!(n >= 1);
        }
        assert!(detect_physical_cores() <= logical.max(1));
    }
}
