//! C-ABI & FFI verification tests (`src/ffi/mod.rs` + `include/ffmpeg_rs.h`).
//!
//! Exercises the `extern "C"` exports across `libavutil`, `libswscale`, and
//! `libswresample` via unsafe FFI pointers and verifies struct ABI layout
//! compatibility with `./FFmpeg/libavutil/rational.h`.

use std::ffi::c_int;

use ffmpeg_rs::ffi::{
    AVRational, FfrsPacketSideData, ffrs_adpcm_codec_supported, ffrs_adpcm_decode,
    ffrs_adpcm_decoder_alloc, ffrs_adpcm_decoder_free, ffrs_adpcm_flush, ffrs_av_bessel_i0,
    ffrs_av_cpu_count, ffrs_av_cpu_max_align, ffrs_av_d2q, ffrs_av_filename_number_test,
    ffrs_av_freep, ffrs_av_gcd, ffrs_av_get_bits_per_pixel, ffrs_av_get_bytes_per_sample,
    ffrs_av_get_cpu_flags, ffrs_av_get_frame_filename2, ffrs_av_get_pix_fmt,
    ffrs_av_gettime_relative, ffrs_av_image_get_buffer_size, ffrs_av_mallocz, ffrs_av_reduce,
    ffrs_av_rescale_q, ffrs_bsf_exists, ffrs_bsf_flush, ffrs_bsf_free,
    ffrs_bsf_get_out_coded_side_data, ffrs_bsf_graph_alloc, ffrs_bsf_graph_config,
    ffrs_bsf_graph_create_filter, ffrs_bsf_graph_free, ffrs_bsf_graph_link,
    ffrs_bsf_graph_sink_get_packet, ffrs_bsf_graph_sink_get_time_base,
    ffrs_bsf_graph_sink_has_coded_side_data, ffrs_bsf_graph_source_add_packet,
    ffrs_bsf_graph_source_close, ffrs_bsf_graph_source_needs_input,
    ffrs_bsf_graph_source_set_coded_side_data, ffrs_bsf_graph_source_set_params, ffrs_bsf_init,
    ffrs_bsf_list_parse_str, ffrs_bsf_receive_packet, ffrs_bsf_receive_packet_ex,
    ffrs_bsf_send_packet, ffrs_bsf_send_packet_ex, ffrs_bsf_set_coded_side_data,
    ffrs_bsf_set_option_bin, ffrs_bsf_set_params, ffrs_dav1d_version, ffrs_dsd_encode_f32,
    ffrs_dsd_encode_pack, ffrs_dsd_encoder_alloc, ffrs_dsd_encoder_free, ffrs_dsd_reverse_bits,
    ffrs_dsd2pcm_alloc, ffrs_dsd2pcm_free, ffrs_dsd2pcm_reset, ffrs_dsd2pcm_translate,
    ffrs_g728_decode, ffrs_g728_decoder_alloc, ffrs_g728_decoder_free, ffrs_g728_flush,
    ffrs_g728_set_postfilter, ffrs_image_decode, ffrs_image_encode, ffrs_ivf_probe,
    ffrs_matroska_probe, ffrs_parser_probe_packet, ffrs_png_add_bytes_l2,
    ffrs_png_add_paeth_prediction, ffrs_scalarproduct_float, ffrs_swr_alloc_init, ffrs_swr_convert,
    ffrs_swr_free, ffrs_sws_freeContext, ffrs_sws_getContext, ffrs_sws_scale,
    ffrs_vector_fmac_scalar, ffrs_vector_fmul, ffrs_video_decoder_alloc, ffrs_video_decoder_free,
    ffrs_video_decoder_receive_frame, ffrs_video_decoder_send_packet, ffrs_vp9_split_superframe,
    ffrs_zlib_version,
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
        // 1) ADPCM (IMA Xbox stereo 72-byte block -> 64 samples/ch + flush + query)
        assert_eq!(ffrs_adpcm_codec_supported(c"adpcm_ima_xbox".as_ptr()), 1);
        assert_eq!(ffrs_adpcm_codec_supported(c"adpcm_ima_citrix".as_ptr()), 1);
        assert_eq!(ffrs_adpcm_codec_supported(c"adpcm_rhetorex".as_ptr()), 1);
        assert_eq!(ffrs_adpcm_codec_supported(c"pcm_s16le".as_ptr()), 0);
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
        ffrs_adpcm_flush(adpcm);
        assert_eq!(
            ffrs_adpcm_decode(adpcm, pkt.as_ptr(), pkt.len(), pcm.as_mut_ptr(), 128),
            64
        );
        ffrs_adpcm_decoder_free(adpcm);

        // 2) G.728 (2 frames = 10 bytes -> 40 float32 samples, raw + SIMD postfilter + flush)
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
        ffrs_g728_flush(g728);
        ffrs_g728_set_postfilter(g728, 1);
        let mut g728_pf = [0.0f32; 40];
        assert_eq!(
            ffrs_g728_decode(
                g728,
                g728_pkt.as_ptr(),
                g728_pkt.len(),
                g728_pf.as_mut_ptr(),
                g728_pf.len()
            ),
            40
        );
        assert!(g728_pf.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        ffrs_g728_decoder_free(g728);

        // 3) DSD2PCM SIMD + SIMD bit-reversal + dsd_msbf/lsbf_planar pack + DSD encoder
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
        ffrs_dsd2pcm_reset(dsd);
        assert_eq!(
            ffrs_dsd2pcm_translate(dsd, 32, silence.as_ptr(), 1, dsd_pcm.as_mut_ptr(), 1),
            0
        );
        assert!(dsd_pcm.iter().all(|v| v.abs() < 1e-2));
        ffrs_dsd2pcm_free(dsd);

        // SIMD 16+ byte bit reversal
        let mut rev_in = [0u8; 37];
        for (i, b) in rev_in.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(13);
        }
        let mut rev_out = [0u8; 37];
        assert_eq!(
            ffrs_dsd_reverse_bits(rev_in.as_ptr(), rev_out.as_mut_ptr(), rev_in.len()),
            0
        );
        for i in 0..rev_in.len() {
            assert_eq!(rev_out[i], rev_in[i].reverse_bits());
        }

        // DSD encoder C-ABI (mode 0 = dsd_msbf, stereo)
        let dsd_enc = ffrs_dsd_encoder_alloc(0, 2, 352_800);
        assert!(!dsd_enc.is_null());
        let pcm_f32 = [0.25f32; 64]; // 32 stereo frames
        let mut enc_out = [0u8; 128];
        let enc_bytes = ffrs_dsd_encode_f32(
            dsd_enc,
            pcm_f32.as_ptr(),
            32,
            enc_out.as_mut_ptr(),
            enc_out.len(),
        );
        assert_eq!(enc_bytes, 64);
        ffrs_dsd_encoder_free(dsd_enc);

        let src_dsd = [0x80u8, 0x01, 0xAA, 0x55];
        let mut packed = [0u8; 4];
        assert_eq!(
            ffrs_dsd_encode_pack(3, 2, 2, src_dsd.as_ptr(), packed.as_mut_ptr()),
            4
        );
        // Channel 0 bytes [0x80, 0xAA] bit-reversed -> [0x01, 0x55];
        // Channel 1 bytes [0x01, 0x55] bit-reversed -> [0x80, 0xAA].
        assert_eq!(packed, [0x01, 0x55, 0x80, 0xAA]);

        // 4) Classic BSF API: trim + side_data (FfrsPacketSideData + coded_side_data) + jpegapp binary option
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

        // side_data BSF across C-ABI (coded_side_data + per-packet FfrsPacketSideData)
        let sd_bsf = ffrs_bsf_list_parse_str(
            c"side_data=select=replaygain:remove=replaygain+icc_profile".as_ptr(),
        );
        assert!(!sd_bsf.is_null());
        let icc = [1u8, 2, 3];
        let dm = [4u8, 5, 6, 7];
        assert_eq!(
            ffrs_bsf_set_coded_side_data(
                sd_bsf,
                28, /* icc_profile */
                icc.as_ptr(),
                icc.len()
            ),
            0
        );
        assert_eq!(
            ffrs_bsf_set_coded_side_data(sd_bsf, 5 /* displaymatrix */, dm.as_ptr(), dm.len()),
            0
        );
        assert_eq!(ffrs_bsf_init(sd_bsf), 0);
        assert_eq!(
            ffrs_bsf_get_out_coded_side_data(
                sd_bsf,
                28,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut()
            ),
            0
        );
        let mut dm_out = [0u8; 8];
        let mut dm_sz = 0usize;
        assert_eq!(
            ffrs_bsf_get_out_coded_side_data(
                sd_bsf,
                5,
                dm_out.as_mut_ptr(),
                dm_out.len(),
                &mut dm_sz
            ),
            1
        );
        assert_eq!(&dm_out[..dm_sz], &dm);

        let rg = [9u8, 8];
        let sds = [
            FfrsPacketSideData {
                kind: 4, // replaygain
                data: rg.as_ptr(),
                size: rg.len(),
            },
            FfrsPacketSideData {
                kind: 5, // displaymatrix
                data: dm.as_ptr(),
                size: dm.len(),
            },
        ];
        let pdata = [0xABu8, 0xCD];
        assert_eq!(
            ffrs_bsf_send_packet_ex(
                sd_bsf,
                pdata.as_ptr(),
                pdata.len(),
                10,
                10,
                1,
                1,
                sds.as_ptr(),
                sds.len(),
            ),
            0
        );
        let mut obuf = [0u8; 8];
        let mut olen = 0usize;
        let mut has_rg = -1;
        let mut sd_cnt = 99usize;
        assert_eq!(
            ffrs_bsf_receive_packet_ex(
                sd_bsf,
                obuf.as_mut_ptr(),
                obuf.len(),
                &mut olen,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                4, // replaygain should have been stripped
                &mut has_rg,
                &mut sd_cnt,
            ),
            0
        );
        assert_eq!(&obuf[..olen], &pdata);
        assert_eq!(has_rg, 0);
        assert_eq!(sd_cnt, 1); // displaymatrix remains
        ffrs_bsf_free(sd_bsf);

        // jpegapp BSF via binary option API (ffrs_bsf_set_option_bin)
        let ja_bsf = ffrs_bsf_list_parse_str(c"jpegapp".as_ptr());
        assert!(!ja_bsf.is_null());
        assert_eq!(
            ffrs_bsf_set_params(ja_bsf, c"mjpeg".as_ptr(), 0, 0, 0, 1, 25),
            0
        );
        let sidecar: [u8; 10] = [0, 0, 0, 6, 0xFF, 0xE1, 0x00, 0x04, b'H', b'I'];
        assert_eq!(
            ffrs_bsf_set_option_bin(ja_bsf, c"sidecar".as_ptr(), sidecar.as_ptr(), sidecar.len()),
            0
        );
        assert_eq!(ffrs_bsf_init(ja_bsf), 0);
        let jpg_in: [u8; 4] = [0xFF, 0xD8, 0xFF, 0xD9];
        assert_eq!(
            ffrs_bsf_send_packet(ja_bsf, jpg_in.as_ptr(), jpg_in.len(), 0, 0, 1, 1),
            0
        );
        let mut jpg_out = [0u8; 32];
        let mut jlen = 0usize;
        assert_eq!(
            ffrs_bsf_receive_packet(
                ja_bsf,
                jpg_out.as_mut_ptr(),
                jpg_out.len(),
                &mut jlen,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            0
        );
        assert_eq!(
            &jpg_out[..jlen],
            &[0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x04, b'H', b'I', 0xFF, 0xD9]
        );
        ffrs_bsf_free(ja_bsf);

        // 5) FFmpeg 9.1 BSF Graph API: source -> trim -> side_data -> sink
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
        let sd = ffrs_bsf_graph_create_filter(
            g,
            c"side_data".as_ptr(),
            c"sd".as_ptr(),
            c"remove=icc_profile".as_ptr(),
        );
        let sink =
            ffrs_bsf_graph_create_filter(g, c"sink".as_ptr(), c"out".as_ptr(), std::ptr::null());
        assert!(src >= 0 && tr >= 0 && sd >= 0 && sink >= 0);
        assert_eq!(
            ffrs_bsf_graph_source_set_params(g, src, c"rawvideo".as_ptr(), 0, 0, 0, 1, 25),
            0
        );
        assert_eq!(
            ffrs_bsf_graph_source_set_coded_side_data(g, src, 28, icc.as_ptr(), icc.len()),
            0
        );
        assert_eq!(
            ffrs_bsf_graph_source_set_coded_side_data(g, src, 5, dm.as_ptr(), dm.len()),
            0
        );
        assert_eq!(ffrs_bsf_graph_link(g, src, 0, tr, 0), 0);
        assert_eq!(ffrs_bsf_graph_link(g, tr, 0, sd, 0), 0);
        assert_eq!(ffrs_bsf_graph_link(g, sd, 0, sink, 0), 0);
        assert_eq!(ffrs_bsf_graph_config(g), 0);
        assert_eq!(
            ffrs_bsf_graph_sink_get_time_base(g, sink),
            AVRational { num: 1, den: 25 }
        );
        assert_eq!(ffrs_bsf_graph_sink_has_coded_side_data(g, sink, 28), 0);
        assert_eq!(ffrs_bsf_graph_sink_has_coded_side_data(g, sink, 5), 1);
        assert_eq!(ffrs_bsf_graph_source_needs_input(g), 0);

        for i in 0..5i64 {
            let p = [i as u8; 2];
            let _ = ffrs_bsf_graph_source_add_packet(g, src, p.as_ptr(), p.len(), i, i, 1, 1, 0);
        }
        assert_eq!(ffrs_bsf_graph_source_close(g, src, 5, 0), 0);
        assert_eq!(ffrs_bsf_graph_source_needs_input(g), -541_478_725);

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

/// Real C11 cross-language ABI verification: compiles a standalone C program
/// `#include "ffmpeg_rs.h"` with `cc -std=c11 -Wall -Wextra -Werror`. When the
/// built shared library (`libffmpeg_rs.dylib` / `libffmpeg_rs.so`) is present
/// in Cargo's target directory, links and executes the compiled C11 binary!
#[test]
fn ffi_real_c11_header_compile_link_and_exec() {
    use std::process::Command;

    if Command::new("cc").arg("--version").output().is_err() {
        eprintln!("skipping C11 FFI test: cc not found");
        return;
    }

    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tmp = std::env::temp_dir().join(format!("ffrs_c11_abi_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let c_src = tmp.join("abi_check.c");
    let c_code = r#"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "ffmpeg_rs.h"

int main(void) {
    /* 1. libavutil ABI, aligned heap, and SIMD float_dsp */
    assert(ffrs_av_get_cpu_flags() != 0);
    assert(ffrs_av_gcd(48000, 44100) == 300);
    FfrsAVRational q = ffrs_av_d2q(29.97002997, 100000);
    assert(q.num == 30000 && q.den == 1001);
    float *buf = (float *)ffrs_av_mallocz(16 * sizeof(float));
    assert(buf != NULL && ((uintptr_t)buf % 64) == 0);
    float a[16], b[16];
    for (int i = 0; i < 16; i++) { a[i] = (float)(i + 1); b[i] = 2.0f; }
    ffrs_vector_fmul(buf, a, b, 16);
    assert(fabsf(buf[15] - 32.0f) < 1e-4f);
    ffrs_av_freep((void **)&buf);
    assert(buf == NULL);

    /* 2. ADPCM (IMA Xbox / IMA Citrix / Rhetorex) */
    assert(ffrs_adpcm_codec_supported("adpcm_ima_xbox") == 1);
    assert(ffrs_adpcm_codec_supported("adpcm_ima_citrix") == 1);
    assert(ffrs_adpcm_codec_supported("adpcm_rhetorex") == 1);
    FfrsAdpcmDecoder *adpcm = ffrs_adpcm_decoder_alloc("adpcm_ima_xbox", 2, 44100, 72, 4, NULL, 0);
    assert(adpcm != NULL);
    uint8_t xbox_pkt[72];
    memset(xbox_pkt, 0x22, sizeof(xbox_pkt));
    xbox_pkt[0] = 0; xbox_pkt[1] = 0; xbox_pkt[2] = 8; xbox_pkt[3] = 0;
    xbox_pkt[4] = 0; xbox_pkt[5] = 0; xbox_pkt[6] = 8; xbox_pkt[7] = 0;
    int16_t pcm16[256];
    assert(ffrs_adpcm_decode(adpcm, xbox_pkt, sizeof(xbox_pkt), pcm16, 128) == 64);
    ffrs_adpcm_flush(adpcm);
    ffrs_adpcm_decoder_free(adpcm);

    /* 3. G.728 + SIMD postfilter */
    FfrsG728Decoder *g728 = ffrs_g728_decoder_alloc();
    assert(g728 != NULL);
    uint8_t g728_in[10] = { 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x11, 0x22 };
    float g728_out[40];
    ffrs_g728_set_postfilter(g728, 1);
    assert(ffrs_g728_decode(g728, g728_in, sizeof(g728_in), g728_out, 40) == 40);
    ffrs_g728_decoder_free(g728);

    /* 4. DSD SIMD dsd2pcm + SIMD bitrev + dsd_msbf encoder */
    FfrsDsd2Pcm *dsd = ffrs_dsd2pcm_alloc();
    assert(dsd != NULL);
    uint8_t sil[32];
    memset(sil, 0x69, sizeof(sil));
    float dpcm[32];
    assert(ffrs_dsd2pcm_translate(dsd, 32, sil, 1, dpcm, 1) == 0);
    ffrs_dsd2pcm_reset(dsd);
    ffrs_dsd2pcm_free(dsd);
    uint8_t rev_src[16] = { 0x80, 0x01, 0xF0, 0x0F, 0xAA, 0x55, 0x00, 0xFF,
                            0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF1 };
    uint8_t rev_dst[16];
    assert(ffrs_dsd_reverse_bits(rev_src, rev_dst, 16) == 0);
    assert(rev_dst[0] == 0x01 && rev_dst[1] == 0x80 && rev_dst[2] == 0x0F);

    /* 5. Classic BSF (jpegapp binary sidecar) + FFmpeg 9.1 BSF Graph */
    FfrsBsfContext *ja = ffrs_bsf_list_parse_str("jpegapp");
    assert(ja != NULL);
    assert(ffrs_bsf_set_params(ja, "mjpeg", 0, 0, 0, 1, 25) == 0);
    const uint8_t sc[10] = { 0, 0, 0, 6, 0xFF, 0xE1, 0x00, 0x04, 'O', 'K' };
    assert(ffrs_bsf_set_option_bin(ja, "sidecar", sc, sizeof(sc)) == 0);
    assert(ffrs_bsf_init(ja) == 0);
    const uint8_t jpg[4] = { 0xFF, 0xD8, 0xFF, 0xD9 };
    assert(ffrs_bsf_send_packet(ja, jpg, sizeof(jpg), 0, 0, 1, 1) == 0);
    uint8_t jout[32];
    size_t jlen = 0;
    assert(ffrs_bsf_receive_packet(ja, jout, sizeof(jout), &jlen, NULL, NULL, NULL, NULL) == 0);
    assert(jlen == 10 && jout[2] == 0xFF && jout[3] == 0xE1 && jout[6] == 'O' && jout[7] == 'K');
    ffrs_bsf_free(ja);

    FfrsBsfGraph *g = ffrs_bsf_graph_alloc();
    assert(g != NULL);
    int src_n  = ffrs_bsf_graph_create_filter(g, "source", "in", "time_base=1/25");
    int trim_n = ffrs_bsf_graph_create_filter(g, "trim", "t", "start=1:start_type=pkt_index:end=3:end_type=pkt_index");
    int sd_n   = ffrs_bsf_graph_create_filter(g, "side_data", "s", "remove=icc_profile");
    int sink_n = ffrs_bsf_graph_create_filter(g, "sink", "out", NULL);
    assert(src_n >= 0 && trim_n >= 0 && sd_n >= 0 && sink_n >= 0);
    assert(ffrs_bsf_graph_source_set_params(g, src_n, "rawvideo", 0, 0, 0, 1, 25) == 0);
    const uint8_t icc[2] = { 7, 8 };
    assert(ffrs_bsf_graph_source_set_coded_side_data(g, src_n, 28, icc, sizeof(icc)) == 0);
    assert(ffrs_bsf_graph_link(g, src_n, 0, trim_n, 0) == 0);
    assert(ffrs_bsf_graph_link(g, trim_n, 0, sd_n, 0) == 0);
    assert(ffrs_bsf_graph_link(g, sd_n, 0, sink_n, 0) == 0);
    assert(ffrs_bsf_graph_config(g) == 0);
    assert(ffrs_bsf_graph_sink_has_coded_side_data(g, sink_n, 28) == 0);
    FfrsAVRational tb = ffrs_bsf_graph_sink_get_time_base(g, sink_n);
    assert(tb.num == 1 && tb.den == 25);
    for (int64_t i = 0; i < 4; i++) {
        uint8_t p[2] = { (uint8_t)i, 0x5A };
        (void)ffrs_bsf_graph_source_add_packet(g, src_n, p, sizeof(p), i, i, 1, 1, 0);
    }
    assert(ffrs_bsf_graph_source_close(g, src_n, 4, 0) == 0);
    int count = 0;
    for (;;) {
        uint8_t ob[8];
        size_t ol = 0;
        int64_t pts = -1;
        int rc = ffrs_bsf_graph_sink_get_packet(g, sink_n, ob, sizeof(ob), &ol, &pts, NULL, NULL, NULL, 0);
        if (rc == FFRS_EOF) break;
        assert(rc == 0 && ol == 2 && pts == (count + 1));
        count++;
    }
    assert(count == 2);
    ffrs_bsf_graph_free(g);

    /* 6. Pixel formats, image2 filenames, zlib FFI, PNG SIMD DSP, & image encode/decode */
    int pf_pal8 = ffrs_av_get_pix_fmt("pal8");
    assert(pf_pal8 >= 1000);
    assert(ffrs_av_get_bits_per_pixel(pf_pal8) == 8);
    assert(ffrs_av_image_get_buffer_size(pf_pal8, 16, 8, 1) == 16 * 8 + 1024);

    assert(ffrs_av_filename_number_test("frame_%03d.png") == 1);
    assert(ffrs_av_filename_number_test("plain.png") == 0);
    char fname[64];
    assert(ffrs_av_get_frame_filename2(fname, sizeof(fname), "frame_%03d.png", 42, 0) == 0);
    assert(strcmp(fname, "frame_042.png") == 0);

    char zver[32];
    assert(ffrs_zlib_version(zver, sizeof(zver)) > 0);

    uint8_t s1[16], s2[16], dst[16];
    for (int i = 0; i < 16; i++) { s1[i] = (uint8_t)(i * 11); s2[i] = (uint8_t)(i * 7 + 3); }
    ffrs_png_add_bytes_l2(dst, s1, s2, 16);
    for (int i = 0; i < 16; i++) assert(dst[i] == (uint8_t)(s1[i] + s2[i]));

    /* Round-trip PNG encode -> decode across C ABI */
    uint8_t rgb[4 * 4 * 3];
    for (int i = 0; i < (int)sizeof(rgb); i++) rgb[i] = (uint8_t)(i * 5 + 1);
    uint8_t png_buf[1024];
    size_t png_len = 0;
    assert(ffrs_image_encode("png", 2, 4, 4, rgb, sizeof(rgb), png_buf, sizeof(png_buf), &png_len) == 0);
    assert(png_len > 20 && png_buf[0] == 0x89 && png_buf[1] == 'P');
    uint8_t dec_rgb[4 * 4 * 3];
    size_t dec_len = 0;
    int dw = 0, dh = 0, dfmt = -1;
    assert(ffrs_image_decode("png", png_buf, png_len, dec_rgb, sizeof(dec_rgb), &dec_len, &dw, &dh, &dfmt) == 0);
    assert(dw == 4 && dh == 4 && dfmt == 2 && dec_len == sizeof(rgb));
    assert(memcmp(rgb, dec_rgb, sizeof(rgb)) == 0);

    /* VP8/VP9/AV1 decoders, dav1d FFI, vp9_superframe_split, parsers, IVF & Matroska */
    assert(ffrs_bsf_exists("vp9_superframe_split") == 1);
    const uint8_t ivf_hdr[8] = {'D','K','I','F', 0, 0, 32, 0};
    assert(ffrs_ivf_probe(ivf_hdr, sizeof(ivf_hdr)) > 50);
    const uint8_t webm_hdr[12] = {0x1A,0x45,0xDF,0xA3, 0x87, 0x42,0x82, 0x84, 'w','e','b','m'};
    assert(ffrs_matroska_probe(webm_hdr, sizeof(webm_hdr)) == 100);
    const uint8_t sf_pkt[9] = {0x80, 0xAA, 0x84, 0xBB, 0xCC, 0xC1, 2, 3, 0xC1};
    size_t sf_off[4] = {0}, sf_sz[4] = {0};
    assert(ffrs_vp9_split_superframe(sf_pkt, sizeof(sf_pkt), sf_off, sf_sz, 4) == 2);
    assert(sf_off[0] == 0 && sf_sz[0] == 2 && sf_off[1] == 2 && sf_sz[1] == 3);
    const uint8_t vp8_kf[10] = {0x10,0,0, 0x9D,0x01,0x2A, 0x80,0x00, 0x60,0x00};
    int pk = -1, pw = 0, ph = 0, psr = 0, pch = 0;
    assert(ffrs_parser_probe_packet("vp8", vp8_kf, sizeof(vp8_kf), &pk, &pw, &ph, &psr, &pch) == 0);
    assert(pk == 1 && pw == 128 && ph == 96);
    const uint8_t mp3_hdr[4] = {0xFF, 0xFB, 0x90, 0x00};
    assert(ffrs_parser_probe_packet("mp3", mp3_hdr, sizeof(mp3_hdr), &pk, &pw, &ph, &psr, &pch) == 0);
    assert(psr == 44100 && pch == 2);
    FfrsVideoDecoder *vdec = ffrs_video_decoder_alloc("vp9");
    assert(vdec != NULL);
    ffrs_video_decoder_free(vdec);
    char dver[64] = {0};
    int dlen = ffrs_dav1d_version(dver, sizeof(dver));
    assert(dlen > 0 || dlen == -38);
    return 0;
}
"#;
    std::fs::write(&c_src, c_code).unwrap();

    // Locate target/<profile> directory where libffmpeg_rs.{dylib,so} is built.
    let exe = std::env::current_exe().unwrap();
    #[cfg(target_os = "macos")]
    let dylib_name = "libffmpeg_rs.dylib";
    #[cfg(not(target_os = "macos"))]
    let dylib_name = "libffmpeg_rs.so";
    let mut candidates = vec![
        manifest_dir.join("target/debug"),
        manifest_dir.join("target/release"),
    ];
    if let Some(p) = exe.parent().and_then(|p| p.parent()) {
        candidates.insert(0, p.to_path_buf());
    }
    let found_dir = candidates.into_iter().find(|d| d.join(dylib_name).exists());

    if let Some(target_profile_dir) = found_dir {
        let bin_out = tmp.join("abi_check");
        let status = Command::new("cc")
            .args([
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                include_dir.to_str().unwrap(),
                c_src.to_str().unwrap(),
                "-L",
                target_profile_dir.to_str().unwrap(),
                "-lffmpeg_rs",
                &format!("-Wl,-rpath,{}", target_profile_dir.display()),
                "-lm",
                "-o",
                bin_out.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(
            status.success(),
            "C11 compile+link against {dylib_name} failed"
        );

        let run = Command::new(&bin_out).output().unwrap();
        assert!(
            run.status.success(),
            "C11 binary execution failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!(
            "C11 FFI binary compiled, linked, and executed OK against {}",
            target_profile_dir.join(dylib_name).display()
        );
    } else {
        // Even before `cargo build --lib` produces the cdylib, verify the C11
        // source compiles cleanly against `include/ffmpeg_rs.h` with -Werror.
        let obj_out = tmp.join("abi_check.o");
        let status = Command::new("cc")
            .args([
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-c",
                "-I",
                include_dir.to_str().unwrap(),
                c_src.to_str().unwrap(),
                "-o",
                obj_out.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(status.success(), "C11 header compilation check failed");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn ffi_image_codecs_image2_png_simd_and_zlib() {
    unsafe {
        let pf_pal8 = ffrs_av_get_pix_fmt(c"pal8".as_ptr());
        assert!(pf_pal8 >= 1000);
        assert_eq!(ffrs_av_get_bits_per_pixel(pf_pal8), 8);
        assert_eq!(
            ffrs_av_image_get_buffer_size(pf_pal8, 16, 8, 1),
            16 * 8 + 1024
        );

        let pf_monob = ffrs_av_get_pix_fmt(c"monob".as_ptr());
        assert_eq!(ffrs_av_get_bits_per_pixel(pf_monob), 1);
        assert_eq!(ffrs_av_image_get_buffer_size(pf_monob, 13, 4, 1), 2 * 4);

        assert_eq!(ffrs_av_filename_number_test(c"img_%04d.qoi".as_ptr()), 1);
        assert_eq!(ffrs_av_filename_number_test(c"single.qoi".as_ptr()), 0);
        let mut fbuf = [0u8; 64];
        assert_eq!(
            ffrs_av_get_frame_filename2(
                fbuf.as_mut_ptr().cast(),
                fbuf.len() as c_int,
                c"img_%04d.qoi".as_ptr(),
                7,
                0
            ),
            0
        );
        let fstr = std::ffi::CStr::from_ptr(fbuf.as_ptr().cast())
            .to_str()
            .unwrap();
        assert_eq!(fstr, "img_0007.qoi");

        let mut zbuf = [0u8; 32];
        let zlen = ffrs_zlib_version(zbuf.as_mut_ptr().cast(), zbuf.len());
        assert!(zlen > 0);

        let s1 = [10u8, 20, 30, 40, 200, 250, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let s2 = [1u8, 2, 3, 4, 100, 20, 255, 254, 1, 2, 3, 4, 5, 6, 7, 8];
        let mut dst = [0u8; 16];
        ffrs_png_add_bytes_l2(dst.as_mut_ptr(), s1.as_ptr(), s2.as_ptr(), 16);
        for i in 0..16 {
            assert_eq!(dst[i], s1[i].wrapping_add(s2[i]));
        }

        let top = [12u8, 34, 56, 78, 90, 12, 34, 56, 78, 90, 12, 34];
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut pdst = [0u8; 12];
        for i in 0..4 {
            pdst[i] = top[i].wrapping_add(src[i]);
        }
        ffrs_png_add_paeth_prediction(pdst.as_mut_ptr(), src.as_ptr(), top.as_ptr(), 12, 4);
        assert_ne!(pdst[4..], [0u8; 8]);

        // Round-trip PNG and QOI encode -> decode through C ABI
        let rgb: Vec<u8> = (0..(8 * 6 * 3))
            .map(|i| ((i * 19 + 5) & 0xFF) as u8)
            .collect();
        for codec in [c"png", c"qoi", c"ppm"] {
            let mut enc = vec![0u8; 4096];
            let mut enc_len = 0usize;
            assert_eq!(
                ffrs_image_encode(
                    codec.as_ptr(),
                    2, // RGB24
                    8,
                    6,
                    rgb.as_ptr(),
                    rgb.len(),
                    enc.as_mut_ptr(),
                    enc.len(),
                    &mut enc_len,
                ),
                0
            );
            let mut dec = vec![0u8; rgb.len()];
            let mut dec_len = 0usize;
            let (mut dw, mut dh, mut dfmt) = (0, 0, -1);
            assert_eq!(
                ffrs_image_decode(
                    codec.as_ptr(),
                    enc.as_ptr(),
                    enc_len,
                    dec.as_mut_ptr(),
                    dec.len(),
                    &mut dec_len,
                    &mut dw,
                    &mut dh,
                    &mut dfmt,
                ),
                0
            );
            assert_eq!((dw, dh, dfmt, dec_len), (8, 6, 2, rgb.len()));
            assert_eq!(dec, rgb);
        }
    }
}

#[test]
fn ffi_vp8_vp9_av1_parsers_bsf_and_containers() {
    unsafe {
        assert_eq!(ffrs_bsf_exists(c"vp9_superframe_split".as_ptr()), 1);

        let ivf_hdr = [b'D', b'K', b'I', b'F', 0, 0, 32, 0];
        assert!(ffrs_ivf_probe(ivf_hdr.as_ptr(), ivf_hdr.len()) > 50);

        let mkv_hdr = [
            0x1A, 0x45, 0xDF, 0xA3, 0x87, 0x42, 0x82, 0x84, b'w', b'e', b'b', b'm',
        ];
        assert_eq!(ffrs_matroska_probe(mkv_hdr.as_ptr(), mkv_hdr.len()), 100);

        // Two-frame VP9 superframe (marker 0xC1 = 1 byte per size, 2 frames)
        let sf = [0x80u8, 0xAA, 0x84, 0xBB, 0xCC, 0xC1, 2, 3, 0xC1];
        let mut offs = [0usize; 4];
        let mut sizes = [0usize; 4];
        assert_eq!(
            ffrs_vp9_split_superframe(
                sf.as_ptr(),
                sf.len(),
                offs.as_mut_ptr(),
                sizes.as_mut_ptr(),
                4
            ),
            2
        );
        assert_eq!((offs[0], sizes[0], offs[1], sizes[1]), (0, 2, 2, 3));

        // Parsers across C ABI (VP8, VP9, AC-3, MP3)
        let mut kf = -1;
        let mut w = 0;
        let mut h = 0;
        let mut sr = 0;
        let mut ch = 0;
        let vp8_kf = [0x10u8, 0, 0, 0x9D, 0x01, 0x2A, 0x40, 0x01, 0xF0, 0x00]; // 320x240
        assert_eq!(
            ffrs_parser_probe_packet(
                c"vp8".as_ptr(),
                vp8_kf.as_ptr(),
                vp8_kf.len(),
                &mut kf,
                &mut w,
                &mut h,
                &mut sr,
                &mut ch
            ),
            0
        );
        assert_eq!((kf, w, h), (1, 320, 240));

        let ac3_hdr = [0x0Bu8, 0x77, 0x00, 0x00, 0x14, 0x40, 0x40];
        assert_eq!(
            ffrs_parser_probe_packet(
                c"ac3".as_ptr(),
                ac3_hdr.as_ptr(),
                ac3_hdr.len(),
                &mut kf,
                &mut w,
                &mut h,
                &mut sr,
                &mut ch
            ),
            0
        );
        assert_eq!((sr, ch), (48000, 2));

        // Streaming decoder handle lifecycle for VP8 / VP9 / AV1
        for name in [c"vp8", c"vp9", c"av1"] {
            let dec = ffrs_video_decoder_alloc(name.as_ptr());
            assert!(!dec.is_null(), "failed to alloc decoder {:?}", name);
            assert_eq!(
                ffrs_video_decoder_send_packet(dec, std::ptr::null(), 0, 0),
                0
            );
            assert_eq!(
                ffrs_video_decoder_receive_frame(
                    dec,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                1 // EOF on empty drain
            );
            ffrs_video_decoder_free(dec);
        }

        let mut dver = [0u8; 64];
        let dlen = ffrs_dav1d_version(dver.as_mut_ptr().cast(), dver.len());
        assert!(dlen > 0, "expected system libdav1d version string");
    }
}
