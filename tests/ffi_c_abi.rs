//! C-ABI & FFI verification tests (`src/ffi/mod.rs` + `include/ffmpeg_rs.h`).
//!
//! Exercises the `extern "C"` exports across `libavutil`, `libswscale`, and
//! `libswresample` via unsafe FFI pointers and verifies struct ABI layout
//! compatibility with `./FFmpeg/libavutil/rational.h`.

use std::ffi::c_int;

use ffmpeg_rs::ffi::{
    AVRational, ffrs_av_bessel_i0, ffrs_av_cpu_count, ffrs_av_cpu_max_align, ffrs_av_d2q,
    ffrs_av_freep, ffrs_av_gcd, ffrs_av_get_bytes_per_sample, ffrs_av_get_cpu_flags,
    ffrs_av_get_pix_fmt, ffrs_av_gettime_relative, ffrs_av_mallocz, ffrs_av_reduce,
    ffrs_av_rescale_q, ffrs_scalarproduct_float, ffrs_swr_alloc_init, ffrs_swr_convert,
    ffrs_swr_free, ffrs_sws_freeContext, ffrs_sws_getContext, ffrs_sws_scale,
    ffrs_vector_fmac_scalar, ffrs_vector_fmul,
};

#[test]
fn abi_layout_matches_upstream_ffmpeg() {
    assert_eq!(std::mem::size_of::<AVRational>(), 8);
    assert_eq!(std::mem::align_of::<AVRational>(), 4);
    assert_eq!(std::mem::offset_of!(AVRational, num), 0);
    assert_eq!(std::mem::offset_of!(AVRational, den), 4);
}

#[test]
fn ffi_avutil_cpu_mem_math_and_simd() {
    let flags = ffrs_av_get_cpu_flags();
    assert_ne!(flags, 0, "expected host SIMD flags (NEON or SSE2)");
    assert!(ffrs_av_cpu_count() >= 1);
    assert!(ffrs_av_cpu_max_align() >= 16);
    assert!(ffrs_av_gettime_relative() > 0);

    assert_eq!(ffrs_av_gcd(48000, 44100), 300);
    let q = ffrs_av_d2q(29.97002997, 100_000);
    assert_eq!(
        q,
        AVRational {
            num: 30000,
            den: 1001
        }
    );
    assert_eq!(
        ffrs_av_rescale_q(
            90000,
            AVRational { num: 1, den: 90000 },
            AVRational { num: 1, den: 1000 }
        ),
        1000
    );
    assert!((ffrs_av_bessel_i0(0.0) - 1.0).abs() < 1e-12);
    assert_eq!(ffrs_av_get_bytes_per_sample(1), 2); // AV_SAMPLE_FMT_S16
    assert_eq!(ffrs_av_get_bytes_per_sample(8), 4); // AV_SAMPLE_FMT_FLTP

    unsafe {
        let mut num: c_int = 0;
        let mut den: c_int = 0;
        assert_eq!(
            ffrs_av_reduce(&mut num, &mut den, 48000, 44100, i32::MAX as i64),
            1
        );
        assert_eq!((num, den), (160, 147));

        assert_eq!(ffrs_av_get_pix_fmt(c"yuv420p".as_ptr()), 0);
        assert_eq!(ffrs_av_get_pix_fmt(c"rgb24".as_ptr()), 2);

        // 64-byte SIMD-aligned heap allocation + float_dsp SIMD across C ABI
        let mut p = ffrs_av_mallocz(64 * std::mem::size_of::<f32>());
        assert!(!p.is_null());
        assert_eq!((p as usize) % 64, 0);

        let a: Vec<f32> = (0..64).map(|i| i as f32 * 0.25).collect();
        let b: Vec<f32> = (0..64).map(|i| (64 - i) as f32 * 0.5).collect();
        ffrs_vector_fmul(p.cast::<f32>(), a.as_ptr(), b.as_ptr(), 64);
        ffrs_vector_fmac_scalar(p.cast::<f32>(), a.as_ptr(), 2.0, 64);

        let out = std::slice::from_raw_parts(p.cast::<f32>(), 64);
        for i in 0..64 {
            let expect = a[i] * b[i] + a[i] * 2.0;
            assert!(
                (out[i] - expect).abs() < 1e-4,
                "i={i}: {} vs {expect}",
                out[i]
            );
        }

        let dot = ffrs_scalarproduct_float(a.as_ptr(), b.as_ptr(), 64);
        let expect_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot - expect_dot).abs() < 1e-2);

        ffrs_av_freep(&mut p);
        assert!(p.is_null());
    }
}

#[test]
fn ffi_swscale_and_swresample_roundtrip() {
    // 1) libswscale: 64x48 YUV420P -> 32x24 YUV420P via SWS_LANCZOS (0x200)
    let (sw, sh, dw, dh) = (64usize, 48usize, 32usize, 24usize);
    let y_in = vec![128u8; sw * sh];
    let u_in = vec![128u8; (sw / 2) * (sh / 2)];
    let v_in = vec![128u8; (sw / 2) * (sh / 2)];
    let mut y_out = vec![0u8; dw * dh];
    let mut u_out = vec![0u8; (dw / 2) * (dh / 2)];
    let mut v_out = vec![0u8; (dw / 2) * (dh / 2)];

    unsafe {
        let sws = ffrs_sws_getContext(
            sw as c_int,
            sh as c_int,
            0, // YUV420P
            dw as c_int,
            dh as c_int,
            0,     // YUV420P
            0x200, // SWS_LANCZOS
        );
        assert!(!sws.is_null());
        let src_ptrs = [y_in.as_ptr(), u_in.as_ptr(), v_in.as_ptr()];
        let src_strides = [sw as c_int, (sw / 2) as c_int, (sw / 2) as c_int];
        let dst_ptrs = [y_out.as_mut_ptr(), u_out.as_mut_ptr(), v_out.as_mut_ptr()];
        let dst_strides = [dw as c_int, (dw / 2) as c_int, (dw / 2) as c_int];

        let h = ffrs_sws_scale(
            sws,
            src_ptrs.as_ptr(),
            src_strides.as_ptr(),
            dst_ptrs.as_ptr(),
            dst_strides.as_ptr(),
        );
        assert_eq!(h, dh as c_int);
        assert!(y_out.iter().all(|&p| p == 128));
        assert!(u_out.iter().all(|&p| p == 128));
        assert!(v_out.iter().all(|&p| p == 128));
        ffrs_sws_freeContext(sws);
    }

    // 2) libswresample: stereo S16 48kHz -> 44.1kHz via C ABI
    unsafe {
        let swr = ffrs_swr_alloc_init(2, 1, 44100, 2, 1, 48000);
        assert!(!swr.is_null());
        let in_samples = 4800usize;
        let in_pcm: Vec<u8> = (0..in_samples * 2)
            .map(|i| ((i as f32 * 0.05).sin() * 16000.0) as i16)
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let mut out_pcm = vec![0u8; 5000 * 2 * 2];
        let in_ptrs = [in_pcm.as_ptr()];
        let out_ptrs = [out_pcm.as_mut_ptr()];

        let produced = ffrs_swr_convert(
            swr,
            out_ptrs.as_ptr(),
            5000,
            in_ptrs.as_ptr(),
            in_samples as c_int,
        );
        assert!(
            produced > 4000 && produced <= 4500,
            "unexpected resampled count: {produced}"
        );
        ffrs_swr_free(swr);
    }
}
