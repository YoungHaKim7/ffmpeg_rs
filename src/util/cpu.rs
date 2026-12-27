//! `libavutil/cpu.c` + `libavutil/aarch64/cpu.c` + `libavutil/x86/cpu.c` +
//! `libavutil/time.c` — runtime SIMD CPU capability detection, OS-level FFI
//! (`sysctlbyname` / `mach_absolute_time` on macOS, `getauxval` /
//! `clock_gettime` / `sysconf` on Linux), and logical core counts.
//!
//! All `AV_CPU_FLAG_*` bit positions match `FFmpeg/libavutil/cpu.h` verbatim
//! so C-ABI callers (`src/ffi/`) see identical bitmasks to upstream FFmpeg.

use std::sync::atomic::{AtomicI32, Ordering};

// ---------------------------------------------------------------------------
// x86 / x86_64 CPU feature flags (FFmpeg/libavutil/cpu.h:27-57)
// ---------------------------------------------------------------------------

pub const AV_CPU_FLAG_MMX: u32 = 0x0001;
pub const AV_CPU_FLAG_MMXEXT: u32 = 0x0002;
pub const AV_CPU_FLAG_MMX2: u32 = 0x0002;
pub const AV_CPU_FLAG_3DNOW: u32 = 0x0004;
pub const AV_CPU_FLAG_SSE: u32 = 0x0008;
pub const AV_CPU_FLAG_SSE2: u32 = 0x0010;
pub const AV_CPU_FLAG_3DNOWEXT: u32 = 0x0020;
pub const AV_CPU_FLAG_SSE3: u32 = 0x0040;
pub const AV_CPU_FLAG_SSSE3: u32 = 0x0080;
pub const AV_CPU_FLAG_SSE4: u32 = 0x0100;
pub const AV_CPU_FLAG_SSE42: u32 = 0x0200;
pub const AV_CPU_FLAG_CMOV: u32 = 0x1000;
pub const AV_CPU_FLAG_AVX: u32 = 0x4000;
pub const AV_CPU_FLAG_AVX2: u32 = 0x8000;
pub const AV_CPU_FLAG_FMA3: u32 = 0x10000;
pub const AV_CPU_FLAG_BMI1: u32 = 0x20000;
pub const AV_CPU_FLAG_BMI2: u32 = 0x40000;
pub const AV_CPU_FLAG_AESNI: u32 = 0x80000;
pub const AV_CPU_FLAG_AVX512: u32 = 0x100000;
pub const AV_CPU_FLAG_AVX512ICL: u32 = 0x200000;
pub const AV_CPU_FLAG_CLMUL: u32 = 0x400000;

// ---------------------------------------------------------------------------
// ARM / AArch64 CPU feature flags (FFmpeg/libavutil/cpu.h:63-82)
// ---------------------------------------------------------------------------

pub const AV_CPU_FLAG_ARMV5TE: u32 = 1 << 0;
pub const AV_CPU_FLAG_ARMV6: u32 = 1 << 1;
pub const AV_CPU_FLAG_ARMV6T2: u32 = 1 << 2;
pub const AV_CPU_FLAG_VFP: u32 = 1 << 3;
pub const AV_CPU_FLAG_VFPV3: u32 = 1 << 4;
pub const AV_CPU_FLAG_NEON: u32 = 1 << 5;
pub const AV_CPU_FLAG_ARMV8: u32 = 1 << 6;
pub const AV_CPU_FLAG_VFP_VM: u32 = 1 << 7;
pub const AV_CPU_FLAG_DOTPROD: u32 = 1 << 8;
pub const AV_CPU_FLAG_I8MM: u32 = 1 << 9;
pub const AV_CPU_FLAG_SVE: u32 = 1 << 10;
pub const AV_CPU_FLAG_SVE2: u32 = 1 << 11;
pub const AV_CPU_FLAG_SME: u32 = 1 << 12;
pub const AV_CPU_FLAG_ARM_CRC: u32 = 1 << 13;
pub const AV_CPU_FLAG_SME2: u32 = 1 << 14;
pub const AV_CPU_FLAG_SME_I16I64: u32 = 1 << 15;
pub const AV_CPU_FLAG_SETEND: u32 = 1 << 16;
pub const AV_CPU_FLAG_PMULL: u32 = 1 << 17;
pub const AV_CPU_FLAG_EOR3: u32 = 1 << 18;
pub const AV_CPU_FLAG_ARM_AES: u32 = 1 << 19;

// ---------------------------------------------------------------------------
// Global cached / forced flags (FFmpeg/libavutil/cpu.c:55-120)
// ---------------------------------------------------------------------------

static CPU_FLAGS_CACHE: AtomicI32 = AtomicI32::new(-1);
static CPU_COUNT_FORCE: AtomicI32 = AtomicI32::new(0);

/// `av_force_cpu_flags` (`libavutil/cpu.c:72`) — force a specific SIMD mask
/// (pass `0` to force scalar-only paths in tests, or `-1` to re-enable auto-detection).
pub fn av_force_cpu_flags(flags: i32) {
    CPU_FLAGS_CACHE.store(flags, Ordering::Relaxed);
}

/// `av_get_cpu_flags` (`libavutil/cpu.c:89`) — returns the active `AV_CPU_FLAG_*`
/// bitmask for the host architecture (cached after first detection).
pub fn av_get_cpu_flags() -> i32 {
    let cached = CPU_FLAGS_CACHE.load(Ordering::Relaxed);
    if cached != -1 {
        return cached;
    }
    let detected = detect_host_cpu_flags() as i32;
    let _ = CPU_FLAGS_CACHE.compare_exchange(-1, detected, Ordering::Relaxed, Ordering::Relaxed);
    CPU_FLAGS_CACHE.load(Ordering::Relaxed)
}

/// `av_cpu_force_count` (`libavutil/cpu.c:218`).
pub fn av_cpu_force_count(count: i32) {
    CPU_COUNT_FORCE.store(count.max(0), Ordering::Relaxed);
}

/// `av_cpu_count` (`libavutil/cpu.c:223`) — logical CPU cores available for
/// parallel row-slice / multi-channel DSP execution.
pub fn av_cpu_count() -> usize {
    let forced = CPU_COUNT_FORCE.load(Ordering::Relaxed);
    if forced > 0 {
        return forced as usize;
    }
    if let Some(os_count) = os_cpu_count()
        && os_count > 0
    {
        return os_count;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// `av_cpu_max_align` (`libavutil/cpu.c:250`) — required byte alignment for
/// SIMD buffers given the currently active CPU flags.
pub fn av_cpu_max_align() -> usize {
    let flags = av_get_cpu_flags() as u32;
    #[cfg(target_arch = "x86_64")]
    {
        if flags & (AV_CPU_FLAG_AVX512 | AV_CPU_FLAG_AVX512ICL) != 0 {
            return 64;
        }
        if flags & (AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_FMA3) != 0 {
            return 32;
        }
        if flags & (AV_CPU_FLAG_SSE | AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_SSE4) != 0
        {
            return 16;
        }
        8
    }
    #[cfg(target_arch = "aarch64")]
    {
        if flags & (AV_CPU_FLAG_SVE | AV_CPU_FLAG_SVE2 | AV_CPU_FLAG_SME) != 0 {
            return 32;
        }
        if flags & AV_CPU_FLAG_NEON != 0 {
            return 16;
        }
        8
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = flags;
        8
    }
}

/// Human-readable description of the detected architecture, OS, and SIMD flags.
pub fn cpu_summary() -> String {
    let flags = av_get_cpu_flags() as u32;
    let mut feats = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        if flags & AV_CPU_FLAG_ARMV8 != 0 {
            feats.push("armv8");
        }
        if flags & AV_CPU_FLAG_NEON != 0 {
            feats.push("neon");
        }
        if flags & AV_CPU_FLAG_DOTPROD != 0 {
            feats.push("dotprod");
        }
        if flags & AV_CPU_FLAG_I8MM != 0 {
            feats.push("i8mm");
        }
        if flags & AV_CPU_FLAG_ARM_CRC != 0 {
            feats.push("crc32");
        }
        if flags & AV_CPU_FLAG_ARM_AES != 0 {
            feats.push("aes");
        }
        if flags & AV_CPU_FLAG_PMULL != 0 {
            feats.push("pmull");
        }
        if flags & AV_CPU_FLAG_SVE != 0 {
            feats.push("sve");
        }
        if flags & AV_CPU_FLAG_SVE2 != 0 {
            feats.push("sve2");
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if flags & AV_CPU_FLAG_SSE2 != 0 {
            feats.push("sse2");
        }
        if flags & AV_CPU_FLAG_SSE3 != 0 {
            feats.push("sse3");
        }
        if flags & AV_CPU_FLAG_SSSE3 != 0 {
            feats.push("ssse3");
        }
        if flags & AV_CPU_FLAG_SSE4 != 0 {
            feats.push("sse4.1");
        }
        if flags & AV_CPU_FLAG_SSE42 != 0 {
            feats.push("sse4.2");
        }
        if flags & AV_CPU_FLAG_AVX != 0 {
            feats.push("avx");
        }
        if flags & AV_CPU_FLAG_AVX2 != 0 {
            feats.push("avx2");
        }
        if flags & AV_CPU_FLAG_FMA3 != 0 {
            feats.push("fma3");
        }
        if flags & AV_CPU_FLAG_AVX512 != 0 {
            feats.push("avx512");
        }
    }
    format!(
        "{}-{} ({} cores, align={}, simd=[{}])",
        std::env::consts::ARCH,
        std::env::consts::OS,
        av_cpu_count(),
        av_cpu_max_align(),
        feats.join(",")
    )
}

// ---------------------------------------------------------------------------
// OS-specific FFI (macOS Darwin & Linux POSIX)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod os_ffi {
    use std::ffi::{CStr, c_char, c_int, c_void};

    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> c_int;
    }

    /// Query a macOS `sysctlbyname` integer knob (mirrors `FFmpeg/libavutil/aarch64/cpu.c:have_feature`).
    pub fn sysctl_i32(name: &CStr) -> Option<i32> {
        let mut val: i32 = 0;
        let mut len: usize = std::mem::size_of::<i32>();
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut val as *mut i32).cast::<c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && len == std::mem::size_of::<i32>() {
            Some(val)
        } else {
            None
        }
    }

    /// Monotonic microsecond clock via Mach `mach_absolute_time` + `mach_timebase_info`.
    pub fn monotonic_us() -> i64 {
        let mut info = MachTimebaseInfo::default();
        let ticks = unsafe {
            mach_timebase_info(&mut info);
            mach_absolute_time()
        };
        if info.denom == 0 {
            return 0;
        }
        // Convert ticks → nanoseconds → microseconds without 64-bit overflow.
        let ns = (ticks as u128 * info.numer as u128) / info.denom as u128;
        (ns / 1000) as i64
    }

    pub fn logical_cpus() -> Option<usize> {
        sysctl_i32(c"hw.logicalcpu")
            .or_else(|| sysctl_i32(c"hw.ncpu"))
            .and_then(|n| (n > 0).then_some(n as usize))
    }
}

#[cfg(target_os = "linux")]
mod os_ffi {
    #[cfg(target_arch = "aarch64")]
    use std::ffi::c_ulong;
    use std::ffi::{c_int, c_long};

    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    const CLOCK_MONOTONIC: c_int = 1;
    const _SC_NPROCESSORS_ONLN: c_int = 84;

    unsafe extern "C" {
        fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
        fn sysconf(name: c_int) -> c_long;
        #[cfg(target_arch = "aarch64")]
        fn getauxval(kind: c_ulong) -> c_ulong;
    }

    pub fn monotonic_us() -> i64 {
        let mut ts = Timespec::default();
        let rc = unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
        if rc == 0 {
            ts.tv_sec.saturating_mul(1_000_000) + ts.tv_nsec / 1_000
        } else {
            0
        }
    }

    pub fn logical_cpus() -> Option<usize> {
        let n = unsafe { sysconf(_SC_NPROCESSORS_ONLN) };
        (n > 0).then_some(n as usize)
    }

    #[cfg(target_arch = "aarch64")]
    pub fn linux_hwcap() -> (u64, u64) {
        const AT_HWCAP: c_ulong = 16;
        const AT_HWCAP2: c_ulong = 26;
        unsafe { (getauxval(AT_HWCAP) as u64, getauxval(AT_HWCAP2) as u64) }
    }
}

fn os_cpu_count() -> Option<usize> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        os_ffi::logical_cpus()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// `av_gettime_relative` (`libavutil/time.c:55`) — monotonic timestamp in
/// microseconds, backed by `mach_absolute_time` on macOS and
/// `clock_gettime(CLOCK_MONOTONIC)` on Linux.
pub fn av_gettime_relative() -> i64 {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        os_ffi::monotonic_us()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        EPOCH.get_or_init(Instant::now).elapsed().as_micros() as i64
    }
}

/// `av_usleep` (`libavutil/time.c:75`).
pub fn av_usleep(usec: u32) {
    std::thread::sleep(std::time::Duration::from_micros(usec as u64));
}

// ---------------------------------------------------------------------------
// Host CPU feature detection (aarch64 + x86_64)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
fn detect_host_cpu_flags() -> u32 {
    // Baseline AArch64 always guarantees ARMv8 + NEON (ASIMD).
    let mut flags = AV_CPU_FLAG_ARMV8 | AV_CPU_FLAG_NEON;

    if std::arch::is_aarch64_feature_detected!("dotprod") {
        flags |= AV_CPU_FLAG_DOTPROD;
    }
    if std::arch::is_aarch64_feature_detected!("i8mm") {
        flags |= AV_CPU_FLAG_I8MM;
    }
    if std::arch::is_aarch64_feature_detected!("crc") {
        flags |= AV_CPU_FLAG_ARM_CRC;
    }
    if std::arch::is_aarch64_feature_detected!("aes") {
        flags |= AV_CPU_FLAG_ARM_AES;
    }
    if std::arch::is_aarch64_feature_detected!("pmull") {
        flags |= AV_CPU_FLAG_PMULL;
    }
    if std::arch::is_aarch64_feature_detected!("sve") {
        flags |= AV_CPU_FLAG_SVE;
    }
    if std::arch::is_aarch64_feature_detected!("sve2") {
        flags |= AV_CPU_FLAG_SVE2;
    }

    // Cross-check with macOS Darwin sysctlbyname (FFmpeg/libavutil/aarch64/cpu.c:106)
    #[cfg(target_os = "macos")]
    {
        if os_ffi::sysctl_i32(c"hw.optional.arm.FEAT_DotProd") == Some(1) {
            flags |= AV_CPU_FLAG_DOTPROD;
        }
        if os_ffi::sysctl_i32(c"hw.optional.arm.FEAT_I8MM") == Some(1) {
            flags |= AV_CPU_FLAG_I8MM;
        }
        if os_ffi::sysctl_i32(c"hw.optional.armv8_crc32") == Some(1) {
            flags |= AV_CPU_FLAG_ARM_CRC;
        }
        if os_ffi::sysctl_i32(c"hw.optional.arm.FEAT_PMULL") == Some(1) {
            flags |= AV_CPU_FLAG_PMULL;
        }
        if os_ffi::sysctl_i32(c"hw.optional.arm.FEAT_AES") == Some(1) {
            flags |= AV_CPU_FLAG_ARM_AES;
        }
    }

    // Cross-check with Linux AT_HWCAP / AT_HWCAP2 (FFmpeg/libavutil/aarch64/cpu.c:40)
    #[cfg(target_os = "linux")]
    {
        let (hwcap, hwcap2) = os_ffi::linux_hwcap();
        const HWCAP_ASIMD: u64 = 1 << 1;
        const HWCAP_AES: u64 = 1 << 3;
        const HWCAP_PMULL: u64 = 1 << 4;
        const HWCAP_CRC32: u64 = 1 << 7;
        const HWCAP_ASIMDDP: u64 = 1 << 20;
        const HWCAP_SVE: u64 = 1 << 22;
        const HWCAP2_SVE2: u64 = 1 << 1;
        const HWCAP2_I8MM: u64 = 1 << 13;
        if hwcap & HWCAP_ASIMD != 0 {
            flags |= AV_CPU_FLAG_NEON;
        }
        if hwcap & HWCAP_AES != 0 {
            flags |= AV_CPU_FLAG_ARM_AES;
        }
        if hwcap & HWCAP_PMULL != 0 {
            flags |= AV_CPU_FLAG_PMULL;
        }
        if hwcap & HWCAP_CRC32 != 0 {
            flags |= AV_CPU_FLAG_ARM_CRC;
        }
        if hwcap & HWCAP_ASIMDDP != 0 {
            flags |= AV_CPU_FLAG_DOTPROD;
        }
        if hwcap & HWCAP_SVE != 0 {
            flags |= AV_CPU_FLAG_SVE;
        }
        if hwcap2 & HWCAP2_SVE2 != 0 {
            flags |= AV_CPU_FLAG_SVE2;
        }
        if hwcap2 & HWCAP2_I8MM != 0 {
            flags |= AV_CPU_FLAG_I8MM;
        }
    }

    flags
}

#[cfg(target_arch = "x86_64")]
fn detect_host_cpu_flags() -> u32 {
    // Baseline x86_64 always guarantees CMOV + MMX + SSE + SSE2.
    let mut flags = AV_CPU_FLAG_CMOV
        | AV_CPU_FLAG_MMX
        | AV_CPU_FLAG_MMXEXT
        | AV_CPU_FLAG_SSE
        | AV_CPU_FLAG_SSE2;

    if std::arch::is_x86_feature_detected!("sse3") {
        flags |= AV_CPU_FLAG_SSE3;
    }
    if std::arch::is_x86_feature_detected!("ssse3") {
        flags |= AV_CPU_FLAG_SSSE3;
    }
    if std::arch::is_x86_feature_detected!("sse4.1") {
        flags |= AV_CPU_FLAG_SSE4;
    }
    if std::arch::is_x86_feature_detected!("sse4.2") {
        flags |= AV_CPU_FLAG_SSE42;
    }
    if std::arch::is_x86_feature_detected!("avx") {
        flags |= AV_CPU_FLAG_AVX;
    }
    if std::arch::is_x86_feature_detected!("avx2") {
        flags |= AV_CPU_FLAG_AVX2;
    }
    if std::arch::is_x86_feature_detected!("fma") {
        flags |= AV_CPU_FLAG_FMA3;
    }
    if std::arch::is_x86_feature_detected!("bmi1") {
        flags |= AV_CPU_FLAG_BMI1;
    }
    if std::arch::is_x86_feature_detected!("bmi2") {
        flags |= AV_CPU_FLAG_BMI2;
    }
    if std::arch::is_x86_feature_detected!("aes") {
        flags |= AV_CPU_FLAG_AESNI;
    }
    if std::arch::is_x86_feature_detected!("pclmulqdq") {
        flags |= AV_CPU_FLAG_CLMUL;
    }
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        flags |= AV_CPU_FLAG_AVX512;
    }

    flags
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn detect_host_cpu_flags() -> u32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_flags_and_count_work_on_host() {
        av_force_cpu_flags(-1);
        let flags = av_get_cpu_flags() as u32;
        #[cfg(target_arch = "aarch64")]
        assert!(flags & AV_CPU_FLAG_NEON != 0, "aarch64 must detect NEON");
        #[cfg(target_arch = "x86_64")]
        assert!(flags & AV_CPU_FLAG_SSE2 != 0, "x86_64 must detect SSE2");

        assert!(av_cpu_count() >= 1);
        assert!(av_cpu_max_align() >= 16);

        let t0 = av_gettime_relative();
        av_usleep(1000);
        let t1 = av_gettime_relative();
        assert!(t1 >= t0, "monotonic clock went backwards: {t0} -> {t1}");
        assert!(!cpu_summary().is_empty());
    }

    #[test]
    fn force_cpu_flags_overrides_and_restores() {
        av_force_cpu_flags(0);
        assert_eq!(av_get_cpu_flags(), 0);
        assert_eq!(av_cpu_max_align(), 8);
        av_force_cpu_flags(-1);
        assert_ne!(av_get_cpu_flags(), 0);
    }
}
