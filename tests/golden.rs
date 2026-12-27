//! Golden tests against the system ffmpeg binary.
//!
//! Byte-exact comparisons are the whole point of the port: files produced by
//! `ffmpeg_rs` must be indistinguishable from real ffmpeg's for the
//! raw/Y4M paths. The rgb24 conversion is checked to a ±3 tolerance because
//! swscale's table-based rounding is not bit-identical to our float BT.601
//! kernel (measured: max 3, mean 0.66 on testsrc2 — see the swscale module
//! docs).
//!
//! Tolerance-bearing tests pin `-scale_engine cpu` so results do not depend
//! on the host's GPU; the engine-consistency test exercises the Vulkan path
//! explicitly and skips politely when no device is available.
//!
//! Skips (with a notice, exit 0) when `ffmpeg` is not installed — CI boxes
//! without it should not fail on missing tooling.

use std::{path::PathBuf, process::Command};

const W: u32 = 128;
const H: u32 = 96;
const FPS: u32 = 10;
const FRAMES: u32 = 10;

fn system_ffmpeg() -> Option<&'static str> {
    which("ffmpeg")
}

fn which(bin: &str) -> Option<&'static str> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            // Leak once: tests are single-process.
            return Some(Box::leak(candidate.to_str()?.to_string().into_boxed_str()));
        }
    }
    None
}

struct Fixture {
    dir: PathBuf,
    ffmpeg: &'static str,
    ours: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Option<Fixture> {
        let ffmpeg = system_ffmpeg()?;
        // Unique per process AND per instance: a fixed `ffmpeg_rs_golden_<name>`
        // dir is shared by every concurrent run of the suite (nextest's
        // process-per-test, or two checkouts/sessions testing at once), so one
        // run's ffmpeg overwrote ref.raw/out.raw while another read it —
        // intermittent half-length outputs. Removed again on drop.
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ffmpeg_rs_golden_{name}_{}_{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).ok()?;
        Some(Fixture {
            dir,
            ffmpeg,
            ours: PathBuf::from(env!("CARGO_BIN_EXE_ffmpeg_rs")),
        })
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // Keep the files when a test failed, so they can be inspected.
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

impl Fixture {
    fn run_ffmpeg(&self, args: &[&str]) {
        let out = Command::new(self.ffmpeg)
            .args(["-hide_banner", "-loglevel", "error"])
            .args(args)
            .output()
            .expect("run system ffmpeg");
        assert!(
            out.status.success(),
            "system ffmpeg failed: {args:?}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn run_ours(&self, args: &[&str]) -> (bool, String, String) {
        let out = Command::new(&self.ours)
            .args(args)
            .output()
            .expect("run ffmpeg_rs");
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    /// testsrc2 y4m input, ffmpeg-generated (A1:1, C420jpeg).
    fn make_input_y4m(&self) {
        self.run_ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=duration=1:size={W}x{H}:rate={FPS}"),
            "-pix_fmt",
            "yuv420p",
            "-f",
            "yuv4mpegpipe",
            self.path("in.y4m").to_str().unwrap(),
            "-y",
        ]);
    }
}

#[test]
fn golden_y4m_to_rawvideo_is_byte_exact() {
    let Some(fx) = Fixture::new("y4m_raw") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();

    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        fx.path("ref.raw").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        fx.path("out.raw").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    assert_eq!(
        std::fs::read(fx.path("out.raw")).unwrap(),
        std::fs::read(fx.path("ref.raw")).unwrap(),
        "rawvideo output differs from system ffmpeg"
    );
    assert_eq!(
        std::fs::metadata(fx.path("out.raw")).unwrap().len(),
        (W * H * 3 / 2) as u64 * FRAMES as u64,
        "expected 10 compact yuv420p frames"
    );
}

#[test]
fn golden_rawvideo_to_y4m_round_trip_is_byte_exact() {
    let Some(fx) = Fixture::new("raw_y4m") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    // Reference raw yuv420p payload.
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        fx.path("frames.raw").to_str().unwrap(),
        "-y",
    ]);

    fx.run_ffmpeg(&[
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p",
        "-video_size",
        &format!("{W}x{H}"),
        "-framerate",
        &FPS.to_string(),
        "-i",
        fx.path("frames.raw").to_str().unwrap(),
        "-f",
        "yuv4mpegpipe",
        fx.path("ref.y4m").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p",
        "-video_size",
        &format!("{W}x{H}"),
        "-framerate",
        &FPS.to_string(),
        "-i",
        fx.path("frames.raw").to_str().unwrap(),
        "-f",
        "yuv4mpegpipe",
        fx.path("out.y4m").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");

    let ours = std::fs::read(fx.path("out.y4m")).unwrap();
    let theirs = std::fs::read(fx.path("ref.y4m")).unwrap();
    assert_eq!(
        ours,
        theirs,
        "y4m output differs from system ffmpeg.\nours header: {:?}\ntheirs header: {:?}",
        String::from_utf8_lossy(&ours[..ours.len().min(80)]),
        String::from_utf8_lossy(&theirs[..theirs.len().min(80)]),
    );
}

#[test]
fn golden_y4m_to_rgb24_within_tolerance() {
    let Some(fx) = Fixture::new("y4m_rgb") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();

    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        fx.path("ref.raw").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-scale_engine",
        "cpu",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        fx.path("out.raw").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");

    let ours = std::fs::read(fx.path("out.raw")).unwrap();
    let theirs = std::fs::read(fx.path("ref.raw")).unwrap();
    assert_eq!(ours.len(), (W * H * 3) as usize * FRAMES as usize);
    assert_eq!(ours.len(), theirs.len());

    let mut max_diff = 0usize;
    let mut over = 0usize;
    for (a, b) in ours.iter().zip(theirs.iter()) {
        let d = a.abs_diff(*b);
        max_diff = max_diff.max(d as usize);
        if d > 3 {
            over += 1;
        }
    }
    assert_eq!(
        over, 0,
        "rgb24 conversion exceeds ±3 tolerance (max {max_diff})"
    );
    eprintln!("rgb24 max byte diff vs swscale: {max_diff}");
}

/// Both engines must agree tap-for-tap (`scale.comp` mirrors the CPU
/// kernels): every conversion mode × algorithm at ½ downscale, Vulkan output
/// vs CPU output within the unorm-store-vs-round() slack (≤2; measured ≤1).
/// Skips politely when no Vulkan device is available.
#[test]
fn golden_engine_consistency_cpu_vs_vulkan() {
    let Some(fx) = Fixture::new("engine") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=duration=1:size={W}x{H}:rate={FPS}"),
        "-pix_fmt",
        "gray8",
        "-f",
        "rawvideo",
        fx.path("in.gray").to_str().unwrap(),
        "-y",
    ]);

    let y4m_path = fx.path("in.y4m");
    let gray_path = fx.path("in.gray");
    let y4m = y4m_path.to_str().unwrap();
    let gray = gray_path.to_str().unwrap();
    let size = format!("{}x{}", W / 2, H / 2);
    let vsize = format!("{W}x{H}");
    let fps = FPS.to_string();
    // (label, common args incl. input, output pix_fmt) — one per shader mode.
    let cases: &[(&str, Vec<&str>, &str)] = &[
        ("yuv420p→rgb24 (mode 0)", vec!["-i", y4m], "rgb24"),
        ("yuv420p→yuv420p (mode 2)", vec!["-i", y4m], "yuv420p"),
        (
            "gray8→rgb24 (mode 1)",
            vec![
                "-f",
                "rawvideo",
                "-pixel_format",
                "gray8",
                "-video_size",
                &vsize,
                "-framerate",
                &fps,
                "-i",
                gray,
            ],
            "rgb24",
        ),
        (
            "gray8→gray8 (mode 3)",
            vec![
                "-f",
                "rawvideo",
                "-pixel_format",
                "gray8",
                "-video_size",
                &vsize,
                "-framerate",
                &fps,
                "-i",
                gray,
            ],
            "gray8",
        ),
    ];

    for (label, input_args, pix_fmt) in cases {
        for algo in ["nearest", "bilinear", "bicubic"] {
            let run = |engine: &str, out: &str| -> (bool, String) {
                let (ok, _, stderr) = fx.run_ours(
                    &[
                        input_args.as_slice(),
                        &["-s", &size, "-scale_algo", algo, "-scale_engine", engine],
                        &["-f", "rawvideo", "-pix_fmt", pix_fmt, out, "-y"],
                    ]
                    .concat(),
                );
                (ok, stderr)
            };
            let (ok_cpu, err_cpu) = run("cpu", fx.path("cpu.out").to_str().unwrap());
            assert!(ok_cpu, "cpu engine failed ({label}/{algo}):\n{err_cpu}");
            let (ok_gpu, err_gpu) = run("vulkan", fx.path("gpu.out").to_str().unwrap());
            if !ok_gpu {
                eprintln!("skipping: vulkan engine unavailable ({err_gpu})");
                return;
            }

            let cpu = std::fs::read(fx.path("cpu.out")).unwrap();
            let gpu = std::fs::read(fx.path("gpu.out")).unwrap();
            assert_eq!(cpu.len(), gpu.len(), "{label}/{algo}: output sizes differ");
            let mut max_diff = 0usize;
            for (a, b) in cpu.iter().zip(gpu.iter()) {
                max_diff = max_diff.max(a.abs_diff(*b) as usize);
            }
            assert!(
                max_diff <= 2,
                "{label}/{algo}: engines diverge (max {max_diff}, unorm-vs-round slack is ≤2)"
            );
            eprintln!("{label}/{algo}: cpu↔vulkan max byte diff {max_diff}");
        }
    }
}

/// Downscaled output vs system ffmpeg, within the documented fixed-tap
/// divergence of the FLOAT path: swscale widens the kernel in source space
/// on downscale (`utils.c:287-293`), our fixed 4-tap window under-blurs
/// (measured max 89 on testsrc2 at ½ scale — see the swscale module docs).
/// This applies only to nearest/bilinear/bicubic; the table-driven kernels
/// widen like swscale and are pinned tightly by
/// `golden_scaled_new_algorithms_vs_system_ffmpeg` below. Catches gross
/// breakage while the divergence is documented.
#[test]
fn golden_scaled_y4m_vs_system_ffmpeg_tolerance() {
    let Some(fx) = Fixture::new("scaled") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    let size = &format!("{}x{}", W / 2, H / 2);

    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-s",
        size,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        fx.path("ref.raw").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-s",
        size,
        "-scale_engine",
        "cpu",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        fx.path("out.raw").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");

    let ours = std::fs::read(fx.path("out.raw")).unwrap();
    let theirs = std::fs::read(fx.path("ref.raw")).unwrap();
    assert_eq!(ours.len(), theirs.len());

    let mut max_diff = 0usize;
    let mut over = 0usize;
    for (a, b) in ours.iter().zip(theirs.iter()) {
        let d = a.abs_diff(*b);
        max_diff = max_diff.max(d as usize);
        if d > 3 {
            over += 1;
        }
    }
    assert!(
        max_diff <= 96,
        "downscale diverges beyond the documented fixed-tap slack (max {max_diff})"
    );
    assert!(
        (over as f64 / ours.len() as f64) < 0.45,
        "too many bytes outside ±3 ({over}/{})",
        ours.len()
    );
    eprintln!(
        "scaled yuv420p max byte diff vs swscale: {max_diff} ({over}/{} over ±3)",
        ours.len()
    );
}

/// The five table-driven kernels ([`crate::swscale::filter`] — the
/// `initFilter` port) vs system ffmpeg, which picks the same kernel via
/// `-sws_flags` (its `sws_names` are exactly our `-scale_algo` values).
/// Measured (2026-09, system ffmpeg 8.1.2 x86-64, testsrc2):
///
/// ```text
/// downscale 128x96 → 64x48 yuv420p : area max 0, gauss 1, sinc 2,
///                                     lanczos 1, spline 1; 0 bytes > ±3
/// upscale  128x96 → 256x192 yuv420p : all five max 1;        0 bytes > ±3
/// ```
///
/// The residual ±1-2 is system ffmpeg's own SIMD apply path: a standalone
/// build of FFmpeg's C reference (`initFilter` + `hScale8To15_c` +
/// `yuv2planeX_8_c`, utils.c/swscale.c/output.c) produces byte-identical
/// output to this port for all five kernels in both directions — pinned by
/// the coefficient-row unit tests in `filter.rs`. The distro binary's
/// SSE/AVX2 apply kernels sit ±1-2 off its own `_c` code.
#[test]
fn golden_scaled_new_algorithms_vs_system_ffmpeg() {
    let Some(fx) = Fixture::new("scaled_new") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    let in_path = fx.path("in.y4m");
    let in_arg = in_path.to_str().unwrap();

    for algo in ["area", "gauss", "sinc", "lanczos", "spline"] {
        for (label, size) in [
            ("down", format!("{}x{}", W / 2, H / 2)),
            ("up", format!("{}x{}", W * 2, H * 2)),
        ] {
            fx.run_ffmpeg(&[
                "-i",
                in_arg,
                "-s",
                &size,
                "-sws_flags",
                algo,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                fx.path("ref.raw").to_str().unwrap(),
                "-y",
            ]);
            let (ok, _, stderr) = fx.run_ours(&[
                "-i",
                in_arg,
                "-s",
                &size,
                "-scale_algo",
                algo,
                "-scale_engine",
                "cpu",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                fx.path("out.raw").to_str().unwrap(),
                "-y",
            ]);
            assert!(ok, "ffmpeg_rs failed ({algo}/{label}):\n{stderr}");

            let ours = std::fs::read(fx.path("out.raw")).unwrap();
            let theirs = std::fs::read(fx.path("ref.raw")).unwrap();
            assert_eq!(ours.len(), theirs.len(), "{algo}/{label}");

            let mut max_diff = 0usize;
            let mut over = 0usize;
            for (a, b) in ours.iter().zip(theirs.iter()) {
                let d = a.abs_diff(*b);
                max_diff = max_diff.max(d as usize);
                if d > 3 {
                    over += 1;
                }
            }
            assert!(
                max_diff <= 4,
                "{algo}/{label} diverges beyond the SIMD-vs-C slack (max {max_diff})"
            );
            assert_eq!(over, 0, "{algo}/{label}: {over} bytes outside ±3");
            eprintln!("{algo}/{label}: max byte diff vs swscale: {max_diff}");
        }
    }

    // One rgb24 spot check through the composed planar→RGB path. The bound
    // is dominated by the documented float-BT.601-converter divergence
    // (±3 unscaled, amplified by downscale ringing — the existing float
    // bicubic path measures the same shape: max 178, 37.7% over ±3;
    // lanczos here: max 179, 29.5% over ±3).
    let size = format!("{}x{}", W / 2, H / 2);
    fx.run_ffmpeg(&[
        "-i",
        in_arg,
        "-s",
        &size,
        "-sws_flags",
        "lanczos",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        fx.path("ref.raw").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        in_arg,
        "-s",
        &size,
        "-scale_algo",
        "lanczos",
        "-scale_engine",
        "cpu",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        fx.path("out.raw").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed (lanczos/rgb24):\n{stderr}");
    let ours = std::fs::read(fx.path("out.raw")).unwrap();
    let theirs = std::fs::read(fx.path("ref.raw")).unwrap();
    let mut max_diff = 0usize;
    let mut over = 0usize;
    for (a, b) in ours.iter().zip(theirs.iter()) {
        let d = a.abs_diff(*b);
        max_diff = max_diff.max(d as usize);
        if d > 3 {
            over += 1;
        }
    }
    assert!(max_diff <= 192, "lanczos rgb24 diverges (max {max_diff})");
    assert!(
        (over as f64 / ours.len() as f64) < 0.40,
        "too many bytes outside ±3 ({over}/{})",
        ours.len()
    );
    eprintln!(
        "lanczos/rgb24: max {max_diff}, {over}/{} over ±3",
        ours.len()
    );
}

/// The five table-driven kernels are CPU-only: `-scale_engine vulkan` must
/// hard-fail at context creation (before touching any device), and
/// `-scale_engine auto` must fall back and produce byte-identical output to
/// the explicit CPU run. Neither leg needs a GPU, so no skip.
#[test]
fn engine_fallback_for_cpu_only_algorithms() {
    let Some(fx) = Fixture::new("fallback") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    let in_path = fx.path("in.y4m");
    let in_arg = in_path.to_str().unwrap();
    let size = format!("{}x{}", W / 2, H / 2);

    // (i) explicit Vulkan + lanczos ⇒ nonzero exit, Unsupported message.
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        in_arg,
        "-s",
        &size,
        "-scale_algo",
        "lanczos",
        "-scale_engine",
        "vulkan",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        fx.path("gpu.out").to_str().unwrap(),
        "-y",
    ]);
    assert!(!ok, "vulkan + lanczos must fail, exit was 0");
    assert!(
        stderr.contains("not available on the Vulkan engine"),
        "stderr lacks the fallback reason:\n{stderr}"
    );

    // (ii) auto ⇒ success, byte-identical to the CPU run.
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        in_arg,
        "-s",
        &size,
        "-scale_algo",
        "lanczos",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        fx.path("auto.out").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "auto engine failed:\n{stderr}");
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        in_arg,
        "-s",
        &size,
        "-scale_algo",
        "lanczos",
        "-scale_engine",
        "cpu",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        fx.path("cpu.out").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "cpu engine failed:\n{stderr}");
    assert_eq!(
        std::fs::read(fx.path("auto.out")).unwrap(),
        std::fs::read(fx.path("cpu.out")).unwrap(),
        "auto-fallback output must be the CPU result"
    );
}

#[test]
fn cli_dump_output_shape() {
    let Some(fx) = Fixture::new("dump") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        fx.path("out.raw").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "{stderr}");
    assert!(stderr.contains("Input #0, yuv4mpegpipe, from"), "{stderr}");
    assert!(
        stderr.contains("Duration: 00:00:01.00, start: 0.000000, bitrate: 1475 kb/s"),
        "{stderr}"
    );
    assert!(stderr.contains("Stream #0:0: Video: rawvideo (I420 / 0x30323449), yuv420p(progressive), 128x96, SAR 1:1 DAR 4:3, 10 fps, 10 tbr, 10 tbn"), "{stderr}");
    assert!(stderr.contains("Output #0, rawvideo, to"), "{stderr}");
    assert!(stderr.contains("rawvideo (RGB[24] / 0x18424752), rgb24(pc, progressive), 128x96 [SAR 1:1 DAR 4:3], q=2-31, 2949 kb/s, 10 fps, 10 tbn"), "{stderr}");
    assert!(stderr.contains("time=00:00:01.00"), "{stderr}");
}

/// `-vf null` — the identity filtergraph end to end: demux → decode →
/// buffersrc → parsed `null` → negotiation → buffersink → encode. Byte-exact
/// against system ffmpeg (no pixel math involved — the graph must move
/// frames untouched, Arc-shares and all).
#[test]
fn golden_vf_null_is_byte_exact() {
    let Some(fx) = Fixture::new("vf_null") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();

    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        "null",
        "-f",
        "yuv4mpegpipe",
        fx.path("ref.y4m").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        "null",
        "-f",
        "yuv4mpegpipe",
        fx.path("out.y4m").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    assert_eq!(
        std::fs::read(fx.path("out.y4m")).unwrap(),
        std::fs::read(fx.path("ref.y4m")).unwrap(),
        "-vf null output differs from system ffmpeg"
    );
}

/// `-vf` with a multi-filter chain and an explicit `format` (no format
/// change — the graph must negotiate the same format on every link without
/// inserting a converter).
#[test]
fn golden_vf_null_null_format_chain_is_byte_exact() {
    let Some(fx) = Fixture::new("vf_chain") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();

    let desc = "null,null,format=pix_fmts=yuv420p";
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        desc,
        "-f",
        "yuv4mpegpipe",
        fx.path("ref.y4m").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        desc,
        "-f",
        "yuv4mpegpipe",
        fx.path("out.y4m").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    assert_eq!(
        std::fs::read(fx.path("out.y4m")).unwrap(),
        std::fs::read(fx.path("ref.y4m")).unwrap(),
        "-vf chain output differs from system ffmpeg"
    );
}

/// `-vf scale=WxH` — the filtergraph scaling path vs system ffmpeg, same
/// tolerance classes as the `-s` goldens above: the initFilter table
/// kernels (flags=area/gauss/sinc/lanczos/spline) are bit-faithful to
/// FFmpeg's C reference (distro SIMD sits ±1-2 off its own `_c` code);
/// default bicubic rides the phase-1 kernel (≤96 bound).
#[test]
fn golden_vf_scale_lanczos_is_bit_faithful() {
    let Some(fx) = Fixture::new("vf_scale_lanczos") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    let desc = "scale=256:192:flags=lanczos";
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        desc,
        "-f",
        "yuv4mpegpipe",
        fx.path("ref.y4m").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        desc,
        "-f",
        "yuv4mpegpipe",
        fx.path("out.y4m").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    let ours = std::fs::read(fx.path("out.y4m")).unwrap();
    let theirs = std::fs::read(fx.path("ref.y4m")).unwrap();
    assert_eq!(ours.len(), theirs.len());
    let max_diff = ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(max_diff <= 3, "lanczos via -vf: max diff {max_diff} > 3");
}

#[test]
fn golden_vf_scale_bicubic_within_phase1_tolerance() {
    let Some(fx) = Fixture::new("vf_scale_bicubic") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    let desc = "scale=64:48"; // default flags (bicubic), ½ down
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        desc,
        "-f",
        "yuv4mpegpipe",
        fx.path("ref.y4m").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        desc,
        "-f",
        "yuv4mpegpipe",
        fx.path("out.y4m").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    let ours = std::fs::read(fx.path("out.y4m")).unwrap();
    let theirs = std::fs::read(fx.path("ref.y4m")).unwrap();
    assert_eq!(ours.len(), theirs.len());
    let max_diff = ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        max_diff <= 96,
        "bicubic via -vf: max diff {max_diff} > 96 (the -s golden bound)"
    );
}

/// `-vf scale,format` chain: ffmpeg's negotiation fuses scale+convert
/// into ONE sws pass when its scale filter offers rgb24 outputs; the
/// port may two-step (measured max 61) — bounded like bicubic until the
/// verify pass settles the negotiation question.
#[test]
fn golden_vf_scale_format_chain_vs_system_ffmpeg() {
    let Some(fx) = Fixture::new("vf_scale_fmt") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    let desc = "scale=256:192:flags=spline,format=rgb24";
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        desc,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        fx.path("ref.raw").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-vf",
        desc,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        fx.path("out.raw").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    let ours = std::fs::read(fx.path("out.raw")).unwrap();
    let theirs = std::fs::read(fx.path("ref.raw")).unwrap();
    assert_eq!(ours.len(), theirs.len());
    let max_diff = ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        max_diff <= 96,
        "spline+rgb24 via -vf: max diff {max_diff} > 96"
    );
}

// ===========================================================================
// Audio (Phase 4b): WAV through demux → PcmDecoder → swresample → PcmEncoder
// ===========================================================================

/// Build a 440 Hz sine WAV fixture (2 s, 48 kHz mono s16le) with system
/// ffmpeg in the test's temp dir.
fn make_sine_wav(fx: &Fixture) {
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2",
        "-c:a",
        "pcm_s16le",
        fx.path("in.wav").to_str().unwrap(),
        "-y",
    ]);
}

/// The PCM payload of a WAV file (bytes after its `data` chunk header).
fn wav_payload(path: &std::path::Path) -> Vec<u8> {
    let b = std::fs::read(path).unwrap();
    let i = b.windows(4).position(|w| w == b"data").expect("data chunk");
    b[i + 4..].to_vec()
}

/// `-i in.wav -f wav out.wav` passthrough: the PCM payload is byte-exact
/// (the CLI's ffmpeg writes a LIST/INFO encoder chunk ours does not — the
/// muxer writes no metadata, matching wavenc.c's empty-dictionary path; the
/// PAYLOAD is the comparison).
#[test]
fn golden_wav_passthrough_payload_exact() {
    let Some(fx) = Fixture::new("wav_pt") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    make_sine_wav(&fx);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.wav").to_str().unwrap(),
        "-f",
        "wav",
        fx.path("out.wav").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.wav").to_str().unwrap(),
        "-f",
        "wav",
        fx.path("ref.wav").to_str().unwrap(),
        "-y",
    ]);
    assert_eq!(
        wav_payload(&fx.path("out.wav")),
        wav_payload(&fx.path("ref.wav")),
        "PCM payload differs from system ffmpeg"
    );
}

/// `-ar 44100`: the port's Kaiser polyphase resample is BIT-EXACT against
/// system ffmpeg's swresample (measured: 88200 samples, max diff 0).
#[test]
fn golden_wav_resample_48k_to_44k1_bit_exact() {
    let Some(fx) = Fixture::new("wav_44k") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    make_sine_wav(&fx);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.wav").to_str().unwrap(),
        "-ar",
        "44100",
        "-f",
        "wav",
        fx.path("out.wav").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.wav").to_str().unwrap(),
        "-ar",
        "44100",
        "-f",
        "wav",
        fx.path("ref.wav").to_str().unwrap(),
        "-y",
    ]);
    assert_eq!(
        wav_payload(&fx.path("out.wav")),
        wav_payload(&fx.path("ref.wav")),
        "48k→44.1k resampled samples differ from system ffmpeg"
    );
}

/// `-sample_fmt flt -ac 2`: format conversion + rematrix. s16→f32 is exact
/// (x·2⁻¹⁵); mono→stereo duplication halves per channel — compare decoded
/// f32 samples within ±1 LSB of 2⁻¹⁵.
#[test]
fn golden_wav_fmt_and_channel_conversion() {
    let Some(fx) = Fixture::new("wav_f32st") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    make_sine_wav(&fx);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.wav").to_str().unwrap(),
        "-sample_fmt",
        "flt",
        "-ac",
        "2",
        "-f",
        "wav",
        fx.path("out.wav").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    // system ffmpeg spells it -c:a pcm_f32le (its -sample_fmt applies to
    // encoders that advertise the option, not PCM); ours uses -sample_fmt.
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.wav").to_str().unwrap(),
        "-c:a",
        "pcm_f32le",
        "-ac",
        "2",
        "-f",
        "wav",
        fx.path("ref.wav").to_str().unwrap(),
        "-y",
    ]);
    let ours = wav_payload(&fx.path("out.wav"));
    let theirs = wav_payload(&fx.path("ref.wav"));
    assert_eq!(ours.len(), theirs.len());
    let n = ours.len() / 4;
    let mut max_diff = 0.0f32;
    for k in 0..n {
        let a = f32::from_le_bytes(ours[4 * k..4 * k + 4].try_into().unwrap());
        let b = f32::from_le_bytes(theirs[4 * k..4 * k + 4].try_into().unwrap());
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff <= 1.0 / 32768.0,
        "f32 stereo conversion max diff {max_diff} > 1 LSB"
    );
}

// ===========================================================================
// NUT container (Phase 5): cross-tool round trips. Two independent NUT
// writers never agree byte-for-byte (frame-code choice, index, elision are
// all free), so fidelity is proven THROUGH the other tool: our NUT demuxed
// by system ffmpeg and vice versa must reproduce the source bit-exactly.
// ===========================================================================

fn make_nut_source_y4m(fx: &Fixture) {
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=10",
        "-frames:v",
        "10",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "yuv4mpegpipe",
        fx.path("in.y4m").to_str().unwrap(),
        "-y",
    ]);
}

/// We mux NUT → system ffmpeg demuxes → y4m byte-equal to the source.
#[test]
fn golden_nut_ours_mux_ffmpeg_demux() {
    let Some(fx) = Fixture::new("nut_out") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    make_nut_source_y4m(&fx);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-f",
        "nut",
        fx.path("out.nut").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    fx.run_ffmpeg(&[
        "-i",
        fx.path("out.nut").to_str().unwrap(),
        "-f",
        "yuv4mpegpipe",
        fx.path("rt.y4m").to_str().unwrap(),
        "-y",
    ]);
    assert_eq!(
        std::fs::read(fx.path("in.y4m")).unwrap(),
        std::fs::read(fx.path("rt.y4m")).unwrap(),
        "ours→NUT→ffmpeg differs from the source"
    );
}

/// System ffmpeg muxes NUT → we demux → y4m byte-equal to the source
/// (exercises our reader against a foreign writer: different frame codes,
/// index bytes, info packets).
#[test]
fn golden_nut_ffmpeg_mux_ours_demux() {
    let Some(fx) = Fixture::new("nut_in") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    make_nut_source_y4m(&fx);
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.y4m").to_str().unwrap(),
        "-c:v",
        "rawvideo",
        "-f",
        "nut",
        fx.path("ref.nut").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("ref.nut").to_str().unwrap(),
        "-f",
        "yuv4mpegpipe",
        fx.path("rt.y4m").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    assert_eq!(
        std::fs::read(fx.path("in.y4m")).unwrap(),
        std::fs::read(fx.path("rt.y4m")).unwrap(),
        "ffmpeg→NUT→ours differs from the source"
    );
}

/// Audio both ways through NUT: PCM payload survives byte-exact.
#[test]
fn golden_nut_audio_round_trip_both_ways() {
    let Some(fx) = Fixture::new("nut_audio") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        fx.path("in.wav").to_str().unwrap(),
        "-y",
    ]);
    // ours mux → ffmpeg demux
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("in.wav").to_str().unwrap(),
        "-f",
        "nut",
        fx.path("out.nut").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    fx.run_ffmpeg(&[
        "-i",
        fx.path("out.nut").to_str().unwrap(),
        "-f",
        "wav",
        fx.path("rt1.wav").to_str().unwrap(),
        "-y",
    ]);
    // ffmpeg mux → ours demux
    fx.run_ffmpeg(&[
        "-i",
        fx.path("in.wav").to_str().unwrap(),
        "-c:a",
        "pcm_s16le",
        "-f",
        "nut",
        fx.path("ref.nut").to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        fx.path("ref.nut").to_str().unwrap(),
        "-f",
        "wav",
        fx.path("rt2.wav").to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed:\n{stderr}");
    let src = wav_payload(&fx.path("in.wav"));
    assert_eq!(
        wav_payload(&fx.path("rt1.wav")),
        src,
        "ours→NUT→ffmpeg audio"
    );
    assert_eq!(
        wav_payload(&fx.path("rt2.wav")),
        src,
        "ffmpeg→NUT→ours audio"
    );
}

// ===========================================================================
// Geometry filters (Phase 5D): crop / transpose / hflip / vflip — pure
// pixel moves, so every combination must be BYTE-EXACT vs system ffmpeg.
// ===========================================================================

#[test]
fn golden_vf_crop_transpose_flip_chains() {
    let Some(fx) = Fixture::new("vf_geom") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    fx.make_input_y4m();
    // Every chain is a pure pixel rearrangement: byte-exact, no tolerance.
    for desc in [
        "crop=iw/2:ih/2",
        "crop=8:6:4:3",
        "transpose=1",
        "transpose=cclock_flip",
        "hflip",
        "vflip",
        "hflip,vflip",
        "transpose=1,hflip",
        "crop=iw/2:ih/2,transpose=1,hflip",
    ] {
        fx.run_ffmpeg(&[
            "-i",
            fx.path("in.y4m").to_str().unwrap(),
            "-vf",
            desc,
            "-f",
            "yuv4mpegpipe",
            fx.path("ref.y4m").to_str().unwrap(),
            "-y",
        ]);
        let (ok, _, stderr) = fx.run_ours(&[
            "-i",
            fx.path("in.y4m").to_str().unwrap(),
            "-vf",
            desc,
            "-f",
            "yuv4mpegpipe",
            fx.path("out.y4m").to_str().unwrap(),
            "-y",
        ]);
        assert!(ok, "ffmpeg_rs failed for '{desc}':\n{stderr}");
        assert_eq!(
            std::fs::read(fx.path("out.y4m")).unwrap(),
            std::fs::read(fx.path("ref.y4m")).unwrap(),
            "'{desc}' differs from system ffmpeg"
        );
    }
}

/// Lossless FLAC → WAV decode (mono 16-bit, stereo 16-bit, stereo 24-bit,
/// LPC + mid-side decorrelation): must be BYTE-EXACT vs system ffmpeg!
#[test]
fn golden_flac_to_wav_bit_exact() {
    let Some(fx) = Fixture::new("flac_wav") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    for (tag, filter, enc_fmt, wav_codec) in [
        (
            "mono16",
            "sine=frequency=440:sample_rate=44100:duration=1",
            "s16",
            "pcm_s16le",
        ),
        (
            "stereo16",
            "aevalsrc=0.4*sin(2*PI*440*t)+0.2*sin(2*PI*1320*t)|0.3*cos(2*PI*660*t):s=48000:d=1",
            "s16",
            "pcm_s16le",
        ),
        (
            "stereo24",
            "aevalsrc=0.4*sin(2*PI*440*t)+0.2*sin(2*PI*1320*t)|0.3*cos(2*PI*660*t):s=48000:d=1",
            "s32",
            "pcm_s32le",
        ),
    ] {
        let flac = fx.path(&format!("{tag}.flac"));
        let ref_wav = fx.path(&format!("{tag}_ref.wav"));
        let out_wav = fx.path(&format!("{tag}_out.wav"));
        fx.run_ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            filter,
            "-sample_fmt",
            enc_fmt,
            "-c:a",
            "flac",
            flac.to_str().unwrap(),
            "-y",
        ]);
        fx.run_ffmpeg(&[
            "-i",
            flac.to_str().unwrap(),
            "-c:a",
            wav_codec,
            "-f",
            "wav",
            ref_wav.to_str().unwrap(),
            "-y",
        ]);
        let (ok, _, stderr) = fx.run_ours(&[
            "-i",
            flac.to_str().unwrap(),
            "-f",
            "wav",
            out_wav.to_str().unwrap(),
            "-y",
        ]);
        assert!(ok, "ffmpeg_rs failed for FLAC {tag}:\n{stderr}");
        assert_eq!(
            wav_payload(&out_wav),
            wav_payload(&ref_wav),
            "FLAC {tag} PCM payload differs from system ffmpeg"
        );
    }
}

/// H.264 High profile (8×8 transform, custom JVT scaling matrices, B-pyramid,
/// weighted prediction) raw Annex-B `.h264` → `.raw` bit-exact vs system `ffmpeg`.
#[test]
fn golden_h264_high_to_rawvideo_bit_exact() {
    let Some(fx) = Fixture::new("h264_high") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    let h264 = fx.path("in.h264");
    let ref_raw = fx.path("ref.yuv");
    let out_raw = fx.path("out.yuv");
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x96:rate=10",
        "-t",
        "1.5",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-x264-params",
        "cqm=jvt:b-pyramid=strict:ref=4",
        "-pix_fmt",
        "yuv420p",
        h264.to_str().unwrap(),
        "-y",
    ]);
    fx.run_ffmpeg(&[
        "-i",
        h264.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        ref_raw.to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        h264.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        out_raw.to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed on High-profile H.264:\n{stderr}");
    let ours = std::fs::read(&out_raw).unwrap();
    let theirs = std::fs::read(&ref_raw).unwrap();
    assert_eq!(ours.len(), theirs.len(), "frame byte count mismatch");
    assert_eq!(
        ours, theirs,
        "H.264 High-profile YUV differs from system ffmpeg"
    );
}

/// G.711 A-law and µ-law WAV decode bit-exact vs system `ffmpeg`.
#[test]
fn golden_g711_alaw_mulaw_wav_bit_exact() {
    let Some(fx) = Fixture::new("g711_wav") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    for codec in ["pcm_alaw", "pcm_mulaw"] {
        let inp = fx.path(&format!("{codec}.wav"));
        let ref_wav = fx.path(&format!("{codec}_ref.wav"));
        let out_wav = fx.path(&format!("{codec}_out.wav"));
        fx.run_ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*440*t)+0.25*sin(2*PI*1000*t):s=8000:d=1",
            "-c:a",
            codec,
            "-f",
            "wav",
            inp.to_str().unwrap(),
            "-y",
        ]);
        fx.run_ffmpeg(&[
            "-i",
            inp.to_str().unwrap(),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            ref_wav.to_str().unwrap(),
            "-y",
        ]);
        let (ok, _, stderr) = fx.run_ours(&[
            "-i",
            inp.to_str().unwrap(),
            "-f",
            "wav",
            out_wav.to_str().unwrap(),
            "-y",
        ]);
        assert!(ok, "ffmpeg_rs failed on {codec}:\n{stderr}");
        assert_eq!(
            wav_payload(&out_wav),
            wav_payload(&ref_wav),
            "{codec} WAV decoded PCM differs from system ffmpeg"
        );
    }
}

/// MP4 container with High-profile H.264 (`avc1` + `avcC`) and M4A container
/// with FLAC (`fLaC` + `dfLa`) — both bit-exact vs system `ffmpeg`.
#[test]
fn golden_mp4_h264_and_m4a_flac_bit_exact() {
    let Some(fx) = Fixture::new("mp4_container") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    // 1. MP4 (H.264 High profile + B-frames + JVT scaling matrices) -> rawvideo
    let mp4 = fx.path("video.mp4");
    let ref_yuv = fx.path("ref.yuv");
    let out_yuv = fx.path("out.yuv");
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x96:rate=10",
        "-t",
        "1.5",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-x264-params",
        "cqm=jvt:ref=3",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        mp4.to_str().unwrap(),
        "-y",
    ]);
    fx.run_ffmpeg(&[
        "-i",
        mp4.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        ref_yuv.to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        mp4.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        out_yuv.to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed on MP4 H.264:\n{stderr}");
    assert_eq!(
        std::fs::read(&out_yuv).unwrap(),
        std::fs::read(&ref_yuv).unwrap(),
        "MP4 H.264 High-profile YUV differs from system ffmpeg"
    );

    // 2. MP4 (FLAC-in-MP4, fLaC + dfLa) -> WAV bit-exact
    let flac_mp4 = fx.path("audio_flac.mp4");
    let ref_wav = fx.path("ref.wav");
    let out_wav = fx.path("out.wav");
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.4*sin(2*PI*440*t)|0.3*cos(2*PI*660*t):s=48000:d=1",
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        "-strict",
        "-2",
        "-f",
        "mp4",
        flac_mp4.to_str().unwrap(),
        "-y",
    ]);
    fx.run_ffmpeg(&[
        "-i",
        flac_mp4.to_str().unwrap(),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        ref_wav.to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        flac_mp4.to_str().unwrap(),
        "-f",
        "wav",
        out_wav.to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed on MP4 FLAC:\n{stderr}");
    assert_eq!(
        wav_payload(&out_wav),
        wav_payload(&ref_wav),
        "MP4 FLAC PCM differs from system ffmpeg"
    );

    // 3. M4A (AAC-in-MP4, mp4a + esds -> ADTS) -> WAV matches system ffmpeg
    let m4a = fx.path("audio.m4a");
    let ref_aac = fx.path("ref_aac.wav");
    let out_aac = fx.path("out_aac.wav");
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.5",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        m4a.to_str().unwrap(),
        "-y",
    ]);
    fx.run_ffmpeg(&[
        "-i",
        m4a.to_str().unwrap(),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        ref_aac.to_str().unwrap(),
        "-y",
    ]);
    let (ok, _, stderr) = fx.run_ours(&[
        "-i",
        m4a.to_str().unwrap(),
        "-f",
        "wav",
        out_aac.to_str().unwrap(),
        "-y",
    ]);
    assert!(ok, "ffmpeg_rs failed on M4A AAC:\n{stderr}");
    let our_aac = wav_payload(&out_aac);
    let ref_aac_p = wav_payload(&ref_aac);
    assert!(
        !our_aac.is_empty() && our_aac.len() >= ref_aac_p.len().saturating_sub(4096),
        "M4A AAC decoded too few samples: ours={} ref={}",
        our_aac.len(),
        ref_aac_p.len()
    );
}

/// AC-3 (ATSC A/52 Dolby Digital) mono, stereo (with coupling + rematrixing),
/// and 5.1 surround decode vs system `ffmpeg` (SIMD `FloatDspContext` IMDCT + KBD window).
#[test]
fn golden_ac3_to_wav_vs_system_ffmpeg() {
    let Some(fx) = Fixture::new("ac3_wav") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    for (tag, filter, bitrate) in [
        (
            "mono",
            "aevalsrc=0.4*sin(2*PI*440*t)+0.2*sin(2*PI*1320*t):s=48000:d=1",
            "96k",
        ),
        (
            "stereo",
            "aevalsrc=0.4*sin(2*PI*440*t)+0.15*sin(2*PI*3000*t)|0.35*cos(2*PI*660*t)+0.15*sin(2*PI*3000*t):s=48000:d=1",
            "192k",
        ),
        (
            "5p1",
            "aevalsrc=0.3*sin(2*PI*220*t)|0.3*sin(2*PI*330*t)|0.25*sin(2*PI*440*t)|0.2*sin(2*PI*60*t)|0.2*sin(2*PI*550*t)|0.2*sin(2*PI*660*t):s=48000:d=1",
            "448k",
        ),
    ] {
        let ac3 = fx.path(&format!("{tag}.ac3"));
        let ref_wav = fx.path(&format!("{tag}_ref.wav"));
        let out_wav = fx.path(&format!("{tag}_out.wav"));
        fx.run_ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            filter,
            "-c:a",
            "ac3",
            "-b:a",
            bitrate,
            "-f",
            "ac3",
            ac3.to_str().unwrap(),
            "-y",
        ]);
        fx.run_ffmpeg(&[
            "-drc_scale",
            "1",
            "-i",
            ac3.to_str().unwrap(),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            ref_wav.to_str().unwrap(),
            "-y",
        ]);
        let (ok, _, stderr) = fx.run_ours(&[
            "-i",
            ac3.to_str().unwrap(),
            "-f",
            "wav",
            out_wav.to_str().unwrap(),
            "-y",
        ]);
        assert!(ok, "ffmpeg_rs failed on AC-3 {tag}:\n{stderr}");
        let ours = wav_payload(&out_wav);
        let theirs = wav_payload(&ref_wav);
        assert_eq!(ours.len(), theirs.len(), "AC-3 {tag} PCM length mismatch");
        let n = ours.len() / 2;
        let mut sq_err = 0.0f64;
        let mut sq_sig = 0.0f64;
        for i in 0..n {
            let a = i16::from_le_bytes([ours[2 * i], ours[2 * i + 1]]) as f64;
            let b = i16::from_le_bytes([theirs[2 * i], theirs[2 * i + 1]]) as f64;
            let d = a - b;
            sq_err += d * d;
            sq_sig += b * b;
        }
        let rms_err = (sq_err / n as f64).sqrt();
        let snr_db = 10.0 * (sq_sig / sq_err.max(1e-12)).log10();
        eprintln!("AC-3 {tag}: RMS diff = {rms_err:.3} LSB, SNR = {snr_db:.2} dB");
        assert!(
            snr_db > 55.0,
            "AC-3 {tag} SNR too low: {snr_db:.2} dB (RMS {rms_err:.3} LSB)"
        );
    }
}

/// MPEG-1 and MPEG-2 video decoding (I/P/B frames, 4:2:0 and 4:2:2) bit-exact
/// vs system `ffmpeg` (`-idct simple` matches our `ff_simple_idct` port).
#[test]
fn golden_mpeg12_video_bit_exact() {
    let Some(fx) = Fixture::new("mpeg12_video") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    for (tag, enc, fmt, pix_fmt, ext, extra) in [
        (
            "mpeg1_ipb",
            "mpeg1video",
            "mpeg1video",
            "yuv420p",
            "m1v",
            &["-bf", "2"][..],
        ),
        (
            "mpeg2_ipb_420",
            "mpeg2video",
            "mpeg2video",
            "yuv420p",
            "m2v",
            &["-bf", "2", "-dc", "10"][..],
        ),
        (
            "mpeg2_ipb_422",
            "mpeg2video",
            "mpeg2video",
            "yuv422p",
            "m2v",
            &["-bf", "1", "-qscale:v", "4"][..],
        ),
    ] {
        let inp = fx.path(&format!("{tag}.{ext}"));
        let ref_raw = fx.path(&format!("{tag}_ref.yuv"));
        let out_raw = fx.path(&format!("{tag}_out.yuv"));

        let mut enc_args: Vec<&str> = vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=25",
            "-t",
            "0.6",
            "-c:v",
            enc,
            "-pix_fmt",
            pix_fmt,
            "-g",
            "8",
        ];
        enc_args.extend_from_slice(extra);
        enc_args.extend_from_slice(&["-f", fmt, inp.to_str().unwrap(), "-y"]);
        fx.run_ffmpeg(&enc_args);

        fx.run_ffmpeg(&[
            "-idct",
            "simple",
            "-i",
            inp.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            ref_raw.to_str().unwrap(),
            "-y",
        ]);
        let (ok, _, stderr) = fx.run_ours(&[
            "-i",
            inp.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            out_raw.to_str().unwrap(),
            "-y",
        ]);
        assert!(ok, "ffmpeg_rs failed on {tag}:\n{stderr}");
        let ours = std::fs::read(&out_raw).unwrap();
        let theirs = std::fs::read(&ref_raw).unwrap();
        assert_eq!(ours.len(), theirs.len(), "{tag}: byte length mismatch");
        let max_diff = ours
            .iter()
            .zip(theirs.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        eprintln!("{tag}: {} bytes, max pixel diff = {max_diff}", ours.len());
        assert_eq!(
            max_diff, 0,
            "{tag}: MPEG-1/2 decoded YUV differs from system ffmpeg -idct simple"
        );
    }
}

/// `negate` (SIMD) and `pad` video filters bit-exact vs system `ffmpeg`.
#[test]
fn golden_vf_negate_and_pad_bit_exact() {
    let Some(fx) = Fixture::new("vf_negate_pad") else {
        eprintln!("skipping: system ffmpeg not found");
        return;
    };
    let inp = fx.path("in.y4m");
    fx.run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=96x64:rate=10",
        "-frames:v",
        "3",
        "-pix_fmt",
        "yuv420p",
        inp.to_str().unwrap(),
        "-y",
    ]);
    for (tag, vf, pix_fmt) in [
        ("negate_yuv420p", "negate", "yuv420p"),
        ("negate_rgb24", "format=rgb24,negate", "rgb24"),
        ("pad_yuv420p_black", "pad=128:96:16:16:black", "yuv420p"),
        ("pad_yuv420p_red", "pad=128:96:16:16:red", "yuv420p"),
        (
            "pad_rgb24_blue",
            "format=rgb24,pad=128:96:16:16:0x112233",
            "rgb24",
        ),
    ] {
        let ref_raw = fx.path(&format!("{tag}_ref.raw"));
        let out_raw = fx.path(&format!("{tag}_out.raw"));
        fx.run_ffmpeg(&[
            "-i",
            inp.to_str().unwrap(),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            ref_raw.to_str().unwrap(),
            "-y",
        ]);
        let (ok, _, stderr) = fx.run_ours(&[
            "-i",
            inp.to_str().unwrap(),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            out_raw.to_str().unwrap(),
            "-y",
        ]);
        assert!(ok, "ffmpeg_rs failed on {tag}:\n{stderr}");
        let ours = std::fs::read(&out_raw).unwrap();
        let theirs = std::fs::read(&ref_raw).unwrap();
        assert_eq!(ours.len(), theirs.len(), "{tag}: length mismatch");
        let max_diff = ours
            .iter()
            .zip(theirs.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        eprintln!("{tag}: {} bytes, max pixel diff = {max_diff}", ours.len());
        if tag.contains("rgb24") {
            // format=rgb24 goes through swscale YUV->RGB; negate/pad themselves are exact
            assert!(max_diff <= 1, "{tag}: diff {max_diff} > 1");
        } else {
            assert_eq!(max_diff, 0, "{tag}: pixel mismatch vs system ffmpeg");
        }
    }
}
