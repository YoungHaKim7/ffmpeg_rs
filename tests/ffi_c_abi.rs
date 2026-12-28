//! C-ABI & FFI verification tests (`src/ffi/mod.rs` + `include/ffmpeg_rs.h`).
//!
//! Exercises the `extern "C"` exports across `libavutil`, `libswscale`, and
//! `libswresample` via unsafe FFI pointers and verifies struct ABI layout
//! compatibility with `./FFmpeg/libavutil/rational.h`.

use std::ffi::c_int;

use ffmpeg_rs::ffi::{
    AVRational, ffrs_adpcm_decode, ffrs_adpcm_decoder_alloc, ffrs_adpcm_decoder_free,
    ffrs_av_bessel_i0, ffrs_av_cpu_count, ffrs_av_cpu_max_align, ffrs_av_d2q, ffrs_av_freep,
    ffrs_av_gcd, ffrs_av_get_bytes_per_sample, ffrs_av_get_cpu_flags, ffrs_av_get_pix_fmt,
    ffrs_av_gettime_relative, ffrs_av_mallocz, ffrs_av_reduce, ffrs_av_rescale_q, ffrs_bsf_exists,
    ffrs_bsf_flush, ffrs_bsf_free, ffrs_bsf_graph_alloc, ffrs_bsf_graph_config,
    ffrs_bsf_graph_create_filter, ffrs_bsf_graph_free, ffrs_bsf_graph_link,
    ffrs_bsf_graph_sink_get_packet, ffrs_bsf_graph_source_add_packet,
    ffrs_bsf_graph_source_set_params, ffrs_bsf_init, ffrs_bsf_list_parse_str,
    ffrs_bsf_receive_packet, ffrs_bsf_send_packet, ffrs_bsf_set_params, ffrs_dsd_encode_pack,
    ffrs_dsd2pcm_alloc, ffrs_dsd2pcm_free, ffrs_dsd2pcm_translate, ffrs_g728_decode,
    ffrs_g728_decoder_alloc, ffrs_g728_decoder_free, ffrs_scalarproduct_float, ffrs_swr_alloc_init,
    ffrs_swr_convert, ffrs_swr_free, ffrs_sws_freeContext, ffrs_sws_getContext, ffrs_sws_scale,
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

#[test]
fn ffi_adpcm_g728_dsd_and_bsf_roundtrip() {
    unsafe {
        // 1) ADPCM (IMA Xbox stereo 72-byte block -> 64 samples/ch)
        let adpcm = ffrs_adpcm_decoder_alloc(
            c"adpcm_ima_xbox".as_ptr(),
            2,
            44100,
            72,
            4,
            std::ptr::null(),
            0,
        );
        assert!(!adpcm.is_null());
        let mut pkt = [0x33u8; 72];
        // Valid per-channel 4-byte headers: (predictor=0, step_index=10).
        pkt[0..4].copy_from_slice(&[0, 0, 10, 0]);
        pkt[4..8].copy_from_slice(&[0, 0, 10, 0]);
        let mut pcm = vec![0i16; 256];
        let ns = ffrs_adpcm_decode(adpcm, pkt.as_ptr(), pkt.len(), pcm.as_mut_ptr(), 128);
        assert_eq!(ns, 64);
        ffrs_adpcm_decoder_free(adpcm);

        // 2) G.728 (2 frames = 10 bytes -> 40 float32 samples)
        let g728 = ffrs_g728_decoder_alloc();
        assert!(!g728.is_null());
        let g728_pkt = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x11, 0x22];
        let mut g728_out = [0.0f32; 40];
        let gn = ffrs_g728_decode(
            g728,
            g728_pkt.as_ptr(),
            g728_pkt.len(),
            g728_out.as_mut_ptr(),
            g728_out.len(),
        );
        assert_eq!(gn, 40);
        assert!(g728_out.iter().all(|v| v.is_finite()));
        ffrs_g728_decoder_free(g728);

        // 3) DSD2PCM SIMD + dsd_msbf/lsbf_planar pack
        let dsd = ffrs_dsd2pcm_alloc();
        assert!(!dsd.is_null());
        let silence = [0x69u8; 32];
        let mut dsd_pcm = [0.0f32; 32];
        assert_eq!(
            ffrs_dsd2pcm_translate(dsd, 32, silence.as_ptr(), 1, dsd_pcm.as_mut_ptr(), 1),
            0
        );
        // 0x69 DSD silence sits near 0.0 (exact 0x69 FIR ripple is ~1e-3).
        assert!(dsd_pcm.iter().all(|v| v.abs() < 1e-2));
        let full_pos = [0xFFu8; 24];
        let mut pos_pcm = [0.0f32; 24];
        assert_eq!(
            ffrs_dsd2pcm_translate(dsd, 24, full_pos.as_ptr(), 1, pos_pcm.as_mut_ptr(), 1),
            0
        );
        assert!((pos_pcm[23] - 1.0).abs() < 1e-3);
        ffrs_dsd2pcm_free(dsd);

        let src_dsd = [0x80u8, 0x01, 0xAA, 0x55];
        let mut packed = [0u8; 4];
        assert_eq!(
            ffrs_dsd_encode_pack(3, 2, 2, src_dsd.as_ptr(), packed.as_mut_ptr()),
            4
        );
        // Channel 0 bytes [0x80, 0xAA] bit-reversed -> [0x01, 0x55];
        // Channel 1 bytes [0x01, 0x55] bit-reversed -> [0x80, 0xAA].
        assert_eq!(packed, [0x01, 0x55, 0x80, 0xAA]);

        // 4) Classic BSF API: jpegapp + trim
        assert_eq!(ffrs_bsf_exists(c"null".as_ptr()), 1);
        assert_eq!(ffrs_bsf_exists(c"trim".as_ptr()), 1);
        assert_eq!(ffrs_bsf_exists(c"side_data".as_ptr()), 1);
        assert_eq!(ffrs_bsf_exists(c"jpegapp".as_ptr()), 1);
        assert_eq!(ffrs_bsf_exists(c"nonexistent_bsf".as_ptr()), 0);

        let bsf = ffrs_bsf_list_parse_str(
            c"trim=start=1:start_type=pkt_index:end=3:end_type=pkt_index".as_ptr(),
        );
        assert!(!bsf.is_null());
        assert_eq!(
            ffrs_bsf_set_params(bsf, c"rawvideo".as_ptr(), 0, 0, 0, 1, 25),
            0
        );
        assert_eq!(ffrs_bsf_init(bsf), 0);
        let mut out_pts_list = Vec::new();
        for i in 0..4i64 {
            let payload = [i as u8; 4];
            assert_eq!(
                ffrs_bsf_send_packet(bsf, payload.as_ptr(), payload.len(), i, i, 1, 1),
                0
            );
            let mut buf = [0u8; 16];
            let mut olen = 0usize;
            let mut opts = 0i64;
            let rc = ffrs_bsf_receive_packet(
                bsf,
                buf.as_mut_ptr(),
                buf.len(),
                &mut olen,
                &mut opts,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            if rc == 0 {
                assert_eq!(olen, 4);
                out_pts_list.push(opts);
            }
        }
        assert_eq!(out_pts_list, vec![1, 2]);
        ffrs_bsf_flush(bsf);
        ffrs_bsf_free(bsf);

        // 5) FFmpeg 9.1 BSF Graph API: source -> trim -> sink
        let g = ffrs_bsf_graph_alloc();
        assert!(!g.is_null());
        let src = ffrs_bsf_graph_create_filter(
            g,
            c"source".as_ptr(),
            c"in".as_ptr(),
            c"time_base=1/25".as_ptr(),
        );
        let tr = ffrs_bsf_graph_create_filter(
            g,
            c"trim".as_ptr(),
            c"tr".as_ptr(),
            c"start=2:start_type=pkt_index:end=4:end_type=pkt_index".as_ptr(),
        );
        let sink =
            ffrs_bsf_graph_create_filter(g, c"sink".as_ptr(), c"out".as_ptr(), std::ptr::null());
        assert!(src >= 0 && tr >= 0 && sink >= 0);
        assert_eq!(
            ffrs_bsf_graph_source_set_params(g, src, c"rawvideo".as_ptr(), 0, 0, 0, 1, 25),
            0
        );
        assert_eq!(ffrs_bsf_graph_link(g, src, 0, tr, 0), 0);
        assert_eq!(ffrs_bsf_graph_link(g, tr, 0, sink, 0), 0);
        assert_eq!(ffrs_bsf_graph_config(g), 0);

        for i in 0..5i64 {
            let p = [i as u8; 2];
            let _ = ffrs_bsf_graph_source_add_packet(g, src, p.as_ptr(), p.len(), i, i, 1, 1, 0);
        }
        assert_eq!(
            ffrs_bsf_graph_source_add_packet(g, src, std::ptr::null(), 0, 5, 5, 0, 0, 0),
            0
        );

        let mut got = Vec::new();
        loop {
            let mut buf = [0u8; 8];
            let mut olen = 0usize;
            let mut opts = 0i64;
            let rc = ffrs_bsf_graph_sink_get_packet(
                g,
                sink,
                buf.as_mut_ptr(),
                buf.len(),
                &mut olen,
                &mut opts,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            );
            if rc == -541_478_725 {
                break;
            }
            assert_eq!(rc, 0);
            assert_eq!(olen, 2);
            got.push(opts);
        }
        assert_eq!(got, vec![2, 3]);
        ffrs_bsf_graph_free(g);
    }
}
