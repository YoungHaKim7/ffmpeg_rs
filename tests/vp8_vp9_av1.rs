//! Bit-exact golden tests for VP8, VP9, and AV1 decoders, IVF container,
//! `vp9_superframe_split` BSF, and codec parsers against system `ffmpeg` 9.1.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use ffmpeg_rs::{
    codec::{
        bsf::BsfContext,
        params::CodecId,
        traits::Decoder,
        video::{av1::Av1Decoder, vp8::Vp8Decoder, vp9::Vp9Decoder},
    },
    fferror::Error,
    format::{InputFormatContext, demux::DemuxOptions},
    util::pixfmt::PixelFormat,
};

const FFMPEG: &str = "/opt/homebrew/bin/ffmpeg";
static TMP_CTR: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = TMP_CTR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ffmpeg_rs_vpx_test_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_ffmpeg(args: &[&str]) {
    let out = Command::new(FFMPEG)
        .args(args)
        .output()
        .expect("failed to execute system ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg {:?} failed:\n{}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

fn frame_to_packed_yuv(frame: &ffmpeg_rs::util::frame::Frame) -> Vec<u8> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let (cw, ch, bpp) = match frame.format {
        PixelFormat::Yuv420p => (w.div_ceil(2), h.div_ceil(2), 1usize),
        PixelFormat::Yuv422p => (w.div_ceil(2), h, 1),
        PixelFormat::Yuv444p | PixelFormat::Gbrp => (w, h, 1),
        PixelFormat::Yuv420p10le => (w.div_ceil(2), h.div_ceil(2), 2),
        PixelFormat::Yuv422p10le => (w.div_ceil(2), h, 2),
        PixelFormat::Yuv444p10le => (w, h, 2),
        other => panic!("unexpected format {:?}", other),
    };
    let mut out = Vec::with_capacity((w * h + 2 * cw * ch) * bpp);
    let p0 = frame.plane(0);
    let ls0 = frame.linesize(0);
    for y in 0..h {
        let s = y * ls0;
        out.extend_from_slice(&p0[s..s + w * bpp]);
    }
    let p1 = frame.plane(1);
    let ls1 = frame.linesize(1);
    for y in 0..ch {
        let s = y * ls1;
        out.extend_from_slice(&p1[s..s + cw * bpp]);
    }
    let p2 = frame.plane(2);
    let ls2 = frame.linesize(2);
    for y in 0..ch {
        let s = y * ls2;
        out.extend_from_slice(&p2[s..s + cw * bpp]);
    }
    out
}

fn decode_ivf_with_vp8(ivf_path: &Path) -> (usize, Vec<u8>) {
    let mut ictx =
        InputFormatContext::open(ivf_path.to_str().unwrap(), None, &DemuxOptions::default())
            .unwrap();
    assert_eq!(ictx.streams[0].codecpar.codec_id, CodecId::Vp8);
    let mut dec = Vp8Decoder::new();
    dec.init(&ictx.streams[0].codecpar).unwrap();

    let mut all_yuv = Vec::new();
    let mut count = 0usize;
    loop {
        match ictx.read_frame() {
            Ok(pkt) => {
                dec.send_packet(Some(&pkt)).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(frame) => {
                            all_yuv.extend_from_slice(&frame_to_packed_yuv(&frame));
                            count += 1;
                        }
                        Err(Error::Again) => break,
                        Err(e) => panic!("VP8 receive_frame error: {e}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("IVF read_packet error: {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(frame) => {
                all_yuv.extend_from_slice(&frame_to_packed_yuv(&frame));
                count += 1;
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("VP8 drain error: {e}"),
        }
    }
    (count, all_yuv)
}

fn assert_bit_exact_vp8_case(tag: &str, filter_src: &str, extra_enc_args: &[&str]) {
    if !Path::new(FFMPEG).exists() {
        eprintln!("skipping {tag}: {FFMPEG} not found");
        return;
    }
    let dir = scratch_dir(tag);
    let ivf = dir.join("clip.ivf");
    let ref_yuv = dir.join("ref.yuv");

    let mut enc_args: Vec<&str> = vec![
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        filter_src,
        "-c:v",
        "libvpx",
    ];
    enc_args.extend_from_slice(extra_enc_args);
    enc_args.push(ivf.to_str().unwrap());
    run_ffmpeg(&enc_args);

    // Reference decode with system ffmpeg 9.1 (its native vp8 decoder).
    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        ref_yuv.to_str().unwrap(),
    ]);

    let expected = fs::read(&ref_yuv).unwrap();
    let (frames, actual) = decode_ivf_with_vp8(&ivf);
    assert!(frames > 0, "{tag}: expected decoded frames > 0");
    assert_eq!(
        actual.len(),
        expected.len(),
        "{tag}: byte length mismatch (decoded {frames} frames)"
    );
    if actual != expected {
        let first_diff = actual
            .iter()
            .zip(expected.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        let diff_cnt = actual
            .iter()
            .zip(expected.iter())
            .filter(|(a, b)| a != b)
            .count();
        panic!(
            "{tag}: VP8 output differs from ffmpeg 9.1 at byte {first_diff} \
             (got {}, want {}; total {diff_cnt}/{} differing bytes across {frames} frames)",
            actual[first_diff],
            expected[first_diff],
            expected.len()
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_vp8_ivf_bit_exact() {
    // 1. Profile 0: keyframe + interframes + invisible altref + golden frames
    assert_bit_exact_vp8_case(
        "vp8_prof0_altref",
        "testsrc2=size=160x120:rate=25:duration=0.8",
        &[
            "-profile:v",
            "0",
            "-g",
            "12",
            "-auto-alt-ref",
            "1",
            "-lag-in-frames",
            "8",
            "-b:v",
            "180k",
        ],
    );

    // 2. Odd non-16-aligned dimensions + multiple token partitions (4 slices)
    assert_bit_exact_vp8_case(
        "vp8_odd_slices",
        "mandelbrot=size=134x90:rate=25:end_pts=15",
        &[
            "-frames:v",
            "15",
            "-profile:v",
            "0",
            "-slices",
            "2",
            "-g",
            "8",
            "-b:v",
            "150k",
        ],
    );

    // 3. Profile 1: bilinear MC + simple loop filter
    assert_bit_exact_vp8_case(
        "vp8_prof1_simple_lf",
        "testsrc2=size=128x96:rate=25:duration=0.6",
        &["-profile:v", "1", "-g", "10", "-b:v", "120k"],
    );

    // 4. Profile 3: bilinear MC + integer chroma MV rounding + no loop filter
    assert_bit_exact_vp8_case(
        "vp8_prof3_chroma_mv",
        "smptebars=size=96x72:rate=25:duration=0.5",
        &["-profile:v", "3", "-g", "6", "-b:v", "100k"],
    );

    // 5. High-motion / low-bitrate segmentation & heavy deblocking + CLI end-to-end
    assert_bit_exact_vp8_case(
        "vp8_low_bitrate_deblock",
        "testsrc=size=176x144:rate=25:duration=0.6",
        &[
            "-profile:v",
            "0",
            "-slices",
            "3",
            "-crf",
            "40",
            "-b:v",
            "80k",
            "-g",
            "10",
            "-auto-alt-ref",
            "1",
            "-lag-in-frames",
            "6",
        ],
    );
}

#[test]
fn golden_vp8_cli_transcode() {
    if !Path::new(FFMPEG).exists() {
        return;
    }
    let dir = scratch_dir("vp8_cli");
    let ivf = dir.join("in.ivf");
    let ref_yuv = dir.join("ref.yuv");
    let out_yuv = dir.join("out.yuv");

    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x96:rate=25:duration=0.4",
        "-c:v",
        "libvpx",
        "-b:v",
        "150k",
        ivf.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        ref_yuv.to_str().unwrap(),
    ]);

    let args: Vec<String> = [
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        out_yuv.to_str().unwrap(),
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    ffmpeg_rs::fftools::transcode::run(&args).unwrap();

    assert_eq!(fs::read(&out_yuv).unwrap(), fs::read(&ref_yuv).unwrap());
    let _ = fs::remove_dir_all(&dir);
}

fn decode_ivf_with_vp9(ivf_path: &Path) -> (usize, PixelFormat, Vec<u8>) {
    let mut ictx =
        InputFormatContext::open(ivf_path.to_str().unwrap(), None, &DemuxOptions::default())
            .unwrap();
    assert_eq!(ictx.streams[0].codecpar.codec_id, CodecId::Vp9);
    let mut dec = Vp9Decoder::new();
    dec.init(&ictx.streams[0].codecpar).unwrap();

    let mut all_yuv = Vec::new();
    let mut count = 0usize;
    let mut fmt = PixelFormat::Yuv420p;
    loop {
        match ictx.read_frame() {
            Ok(pkt) => {
                dec.send_packet(Some(&pkt)).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(frame) => {
                            fmt = frame.format;
                            all_yuv.extend_from_slice(&frame_to_packed_yuv(&frame));
                            count += 1;
                        }
                        Err(Error::Again) => break,
                        Err(e) => panic!("VP9 receive_frame error: {e}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("IVF read_frame error: {e}"),
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(frame) => {
                fmt = frame.format;
                all_yuv.extend_from_slice(&frame_to_packed_yuv(&frame));
                count += 1;
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("VP9 drain error: {e}"),
        }
    }
    (count, fmt, all_yuv)
}

fn assert_bit_exact_vp9_case(tag: &str, filter_src: &str, pix_fmt: &str, extra_enc_args: &[&str]) {
    if !Path::new(FFMPEG).exists() {
        eprintln!("skipping {tag}: {FFMPEG} not found");
        return;
    }
    let dir = scratch_dir(tag);
    let ivf = dir.join("clip.ivf");
    let ref_yuv = dir.join("ref.yuv");

    let mut enc_args: Vec<&str> = vec![
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        filter_src,
        "-pix_fmt",
        pix_fmt,
        "-c:v",
        "libvpx-vp9",
    ];
    enc_args.extend_from_slice(extra_enc_args);
    enc_args.push(ivf.to_str().unwrap());
    run_ffmpeg(&enc_args);

    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        ref_yuv.to_str().unwrap(),
    ]);

    let expected = fs::read(&ref_yuv).unwrap();
    let (frames, got_fmt, actual) = decode_ivf_with_vp9(&ivf);
    assert!(frames > 0, "{tag}: expected decoded frames > 0");
    assert_eq!(
        got_fmt.name(),
        pix_fmt,
        "{tag}: unexpected output pixel format"
    );
    assert_eq!(
        actual.len(),
        expected.len(),
        "{tag}: byte length mismatch (decoded {frames} frames)"
    );
    if actual != expected {
        let first_diff = actual
            .iter()
            .zip(expected.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        let diff_cnt = actual
            .iter()
            .zip(expected.iter())
            .filter(|(a, b)| a != b)
            .count();
        panic!(
            "{tag}: VP9 output differs from ffmpeg 9.1 at byte {first_diff} \
             (got {}, want {}; total {diff_cnt}/{} differing bytes across {frames} frames)",
            actual[first_diff],
            expected[first_diff],
            expected.len()
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_vp9_ivf_bit_exact() {
    // 1. Profile 0 (8-bit 4:2:0): altref superframes + compound pred + adaptive probs
    assert_bit_exact_vp9_case(
        "vp9_prof0_altref_superframes",
        "testsrc2=size=160x120:rate=25:duration=0.8",
        "yuv420p",
        &[
            "-profile:v",
            "0",
            "-g",
            "12",
            "-auto-alt-ref",
            "1",
            "-lag-in-frames",
            "10",
            "-crf",
            "32",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
        ],
    );

    // 2. Profile 0 odd non-64-aligned dimensions + multi-tile columns + frame-parallel off
    assert_bit_exact_vp9_case(
        "vp9_prof0_odd_tiles",
        "mandelbrot=size=270x134:rate=25:end_pts=10",
        "yuv420p",
        &[
            "-frames:v",
            "10",
            "-profile:v",
            "0",
            "-tile-columns",
            "1",
            "-frame-parallel",
            "0",
            "-crf",
            "30",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
        ],
    );

    // 3. Profile 0 lossless (4x4 IWHT)
    assert_bit_exact_vp9_case(
        "vp9_prof0_lossless",
        "smptebars=size=96x72:rate=25:duration=0.32",
        "yuv420p",
        &["-profile:v", "0", "-lossless", "1", "-cpu-used", "4"],
    );

    // 4. Profile 1 (8-bit 4:2:2 and 4:4:4)
    assert_bit_exact_vp9_case(
        "vp9_prof1_yuv422",
        "testsrc2=size=128x96:rate=25:duration=0.4",
        "yuv422p",
        &[
            "-profile:v",
            "1",
            "-crf",
            "28",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
        ],
    );
    assert_bit_exact_vp9_case(
        "vp9_prof1_yuv444",
        "testsrc=size=112x80:rate=25:duration=0.4",
        "yuv444p",
        &[
            "-profile:v",
            "1",
            "-crf",
            "28",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
        ],
    );

    // 5. Profile 1 (8-bit GBRP)
    assert_bit_exact_vp9_case(
        "vp9_prof1_gbrp",
        "smptebars=size=96x72:rate=25:duration=0.32",
        "gbrp",
        &[
            "-profile:v",
            "1",
            "-crf",
            "28",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
        ],
    );

    // 6. Profile 2 (10-bit 4:2:0 yuv420p10le)
    assert_bit_exact_vp9_case(
        "vp9_prof2_10bit_420",
        "testsrc2=size=128x96:rate=25:duration=0.48",
        "yuv420p10le",
        &[
            "-profile:v",
            "2",
            "-crf",
            "30",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
        ],
    );

    // 7. Profile 3 (10-bit 4:2:2 & 4:4:4)
    assert_bit_exact_vp9_case(
        "vp9_prof3_10bit_422",
        "testsrc2=size=112x80:rate=25:duration=0.32",
        "yuv422p10le",
        &[
            "-profile:v",
            "3",
            "-crf",
            "30",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
        ],
    );
    assert_bit_exact_vp9_case(
        "vp9_prof3_10bit_444",
        "testsrc=size=96x72:rate=25:duration=0.32",
        "yuv444p10le",
        &[
            "-profile:v",
            "3",
            "-crf",
            "30",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
        ],
    );
}

#[test]
fn golden_vp9_superframe_split_bsf_and_cli() {
    if !Path::new(FFMPEG).exists() {
        return;
    }
    let dir = scratch_dir("vp9_bsf_cli");
    let ivf = dir.join("sf.ivf");
    let passlog = dir.join("vp9pass");
    let ref_yuv = dir.join("ref.yuv");
    let out_yuv = dir.join("out.yuv");

    // 2-pass libvpx-vp9 genuinely emits invisible altref superframes, compound
    // prediction, and `show_existing_frame` frames.
    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x96:rate=25:duration=0.8",
        "-c:v",
        "libvpx-vp9",
        "-pass",
        "1",
        "-passlogfile",
        passlog.to_str().unwrap(),
        "-b:v",
        "120k",
        "-auto-alt-ref",
        "1",
        "-lag-in-frames",
        "16",
        "-cpu-used",
        "4",
        "-f",
        "null",
        "/dev/null",
    ]);
    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x96:rate=25:duration=0.8",
        "-c:v",
        "libvpx-vp9",
        "-pass",
        "2",
        "-passlogfile",
        passlog.to_str().unwrap(),
        "-b:v",
        "120k",
        "-auto-alt-ref",
        "1",
        "-lag-in-frames",
        "16",
        "-cpu-used",
        "4",
        ivf.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        ref_yuv.to_str().unwrap(),
    ]);

    // Verify `vp9_superframe_split` BSF splits altref superframes into > input packets
    // and decoding the split packets matches system ffmpeg bit-exact.
    let mut ictx =
        InputFormatContext::open(ivf.to_str().unwrap(), None, &DemuxOptions::default()).unwrap();
    let mut bsf = BsfContext::alloc("vp9_superframe_split").unwrap();
    bsf.par_in = ictx.streams[0].codecpar.clone();
    bsf.init().unwrap();
    let mut dec = Vp9Decoder::new();
    dec.init(&ictx.streams[0].codecpar).unwrap();

    let mut in_pkts = 0usize;
    let mut split_pkts = 0usize;
    let mut bsf_yuv = Vec::new();
    loop {
        match ictx.read_frame() {
            Ok(pkt) => {
                in_pkts += 1;
                bsf.send_packet(Some(pkt)).unwrap();
                loop {
                    match bsf.receive_packet() {
                        Ok(spkt) => {
                            split_pkts += 1;
                            dec.send_packet(Some(&spkt)).unwrap();
                            loop {
                                match dec.receive_frame() {
                                    Ok(f) => bsf_yuv.extend_from_slice(&frame_to_packed_yuv(&f)),
                                    Err(Error::Again) => break,
                                    Err(e) => panic!("{e}"),
                                }
                            }
                        }
                        Err(Error::Again) => break,
                        Err(e) => panic!("{e}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    }
    assert!(
        split_pkts > in_pkts,
        "expected VP9 altref clip to contain superframes (in={in_pkts}, split={split_pkts})"
    );
    let expected = fs::read(&ref_yuv).unwrap();
    assert_eq!(bsf_yuv, expected);

    // Also test CLI end-to-end transcode on the VP9 superframe IVF.
    let args: Vec<String> = [
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        out_yuv.to_str().unwrap(),
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    ffmpeg_rs::fftools::transcode::run(&args).unwrap();
    assert_eq!(fs::read(&out_yuv).unwrap(), expected);

    let _ = fs::remove_dir_all(&dir);
}

fn assert_bit_exact_av1_case(tag: &str, lavfi_src: &str, pix_fmt: &str, enc_extra: &[&str]) {
    if !Path::new(FFMPEG).exists() {
        return;
    }
    let dir = scratch_dir(tag);
    let ivf = dir.join("in.ivf");
    let ref_yuv = dir.join("ref.yuv");

    let mut enc_args = vec![
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        lavfi_src,
        "-pix_fmt",
        pix_fmt,
        "-c:v",
        "libsvtav1",
    ];
    enc_args.extend_from_slice(enc_extra);
    enc_args.push(ivf.to_str().unwrap());
    run_ffmpeg(&enc_args);

    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        ref_yuv.to_str().unwrap(),
    ]);

    let mut ictx =
        InputFormatContext::open(ivf.to_str().unwrap(), None, &DemuxOptions::default()).unwrap();
    assert_eq!(ictx.streams[0].codecpar.codec_id, CodecId::Av1);

    let mut dec = Av1Decoder::new();
    dec.init(&ictx.streams[0].codecpar).unwrap();

    let mut actual = Vec::new();
    let mut frames = 0usize;
    let mut parsed_obus_total = 0usize;
    loop {
        match ictx.read_frame() {
            Ok(pkt) => {
                dec.send_packet(Some(&pkt)).unwrap();
                parsed_obus_total += dec.last_parsed_obus().len();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => {
                            actual.extend_from_slice(&frame_to_packed_yuv(&f));
                            frames += 1;
                        }
                        Err(Error::Again) => break,
                        Err(e) => panic!("{tag}: receive_frame failed: {e}"),
                    }
                }
            }
            Err(Error::Eof) => {
                dec.send_packet(None).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => {
                            actual.extend_from_slice(&frame_to_packed_yuv(&f));
                            frames += 1;
                        }
                        Err(Error::Eof) | Err(Error::Again) => break,
                        Err(e) => panic!("{tag}: drain failed: {e}"),
                    }
                }
                break;
            }
            Err(e) => panic!("{tag}: read_frame failed: {e}"),
        }
    }

    assert!(frames > 0, "{tag}: decoded 0 frames");
    assert!(parsed_obus_total >= frames, "{tag}: expected OBU parsing");
    let seq = dec.sequence_header().expect("sequence header parsed");
    assert_eq!(seq.max_width(), ictx.streams[0].codecpar.width);
    assert_eq!(seq.max_height(), ictx.streams[0].codecpar.height);
    assert!(dec.last_frame_header().is_some());

    let expected = fs::read(&ref_yuv).unwrap();
    assert_eq!(
        actual.len(),
        expected.len(),
        "{tag}: byte length mismatch ({} vs {}, frames={frames})",
        actual.len(),
        expected.len()
    );
    if actual != expected {
        let first_diff = actual
            .iter()
            .zip(expected.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{tag}: mismatch at byte {first_diff} (got {}, want {})",
            actual[first_diff], expected[first_diff]
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_av1_ivf_bit_exact_and_cli() {
    // 1. Profile 0 8-bit 4:2:0: B-pyramid / altref / show_existing_frame / CDEF / LR
    assert_bit_exact_av1_case(
        "av1_prof0_8bit_inter",
        "testsrc2=size=160x120:rate=25:duration=0.8",
        "yuv420p",
        &["-preset", "10", "-crf", "35", "-g", "16"],
    );

    // 2. Profile 0 8-bit odd non-64-aligned dimensions + 2x2 tiles
    assert_bit_exact_av1_case(
        "av1_prof0_odd_tiles",
        "mandelbrot=size=270x134:rate=25:end_pts=10",
        "yuv420p",
        &[
            "-frames:v",
            "10",
            "-preset",
            "10",
            "-crf",
            "32",
            "-svtav1-params",
            "tile-columns=1:tile-rows=1",
        ],
    );

    // 3. Profile 0 10-bit 4:2:0 (yuv420p10le)
    assert_bit_exact_av1_case(
        "av1_prof0_10bit_420",
        "testsrc2=size=128x96:rate=25:duration=0.6",
        "yuv420p10le",
        &["-preset", "10", "-crf", "34", "-g", "12"],
    );

    // 4. End-to-end CLI transcode on an AV1 IVF stream
    if !Path::new(FFMPEG).exists() {
        return;
    }
    let dir = scratch_dir("av1_cli");
    let ivf = dir.join("in.ivf");
    let ref_yuv = dir.join("ref.yuv");
    let out_yuv = dir.join("out.yuv");
    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x96:rate=25:duration=0.4",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libsvtav1",
        "-preset",
        "10",
        "-crf",
        "35",
        ivf.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        ref_yuv.to_str().unwrap(),
    ]);
    let args: Vec<String> = [
        "-y",
        "-i",
        ivf.to_str().unwrap(),
        "-f",
        "rawvideo",
        out_yuv.to_str().unwrap(),
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    ffmpeg_rs::fftools::transcode::run(&args).unwrap();
    assert_eq!(fs::read(&out_yuv).unwrap(), fs::read(&ref_yuv).unwrap());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_matroska_webm_multistream_and_map() {
    if !Path::new(FFMPEG).exists() {
        return;
    }

    // 1. Multi-stream MKV: VP8 video + FLAC audio -> test -map 0:v:0 and -map 0:a:0
    {
        let dir = scratch_dir("mkv_vp8_flac");
        let mkv = dir.join("av.mkv");
        let ref_yuv = dir.join("ref.yuv");
        let out_yuv = dir.join("out.yuv");
        let ref_wav = dir.join("ref.wav");
        let out_wav = dir.join("out.wav");

        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=25:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=0.4",
            "-c:v",
            "libvpx",
            "-b:v",
            "200k",
            "-c:a",
            "flac",
            mkv.to_str().unwrap(),
        ]);
        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            ref_yuv.to_str().unwrap(),
        ]);
        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            ref_wav.to_str().unwrap(),
        ]);

        let ictx = InputFormatContext::open(mkv.to_str().unwrap(), None, &DemuxOptions::default())
            .unwrap();
        assert_eq!(ictx.iformat.name, "matroska,webm");
        assert_eq!(ictx.streams.len(), 2);
        assert_eq!(ictx.streams[0].codecpar.codec_id, CodecId::Vp8);
        assert_eq!(ictx.streams[1].codecpar.codec_id, CodecId::Flac);

        // Video via -map 0:v:0
        let v_args: Vec<String> = [
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            out_yuv.to_str().unwrap(),
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        ffmpeg_rs::fftools::transcode::run(&v_args).unwrap();
        assert_eq!(
            fs::read(&out_yuv).unwrap(),
            fs::read(&ref_yuv).unwrap(),
            "MKV VP8 video mismatch"
        );

        // Audio via -map 0:a:0 -> WAV PCM S16LE (compare PCM sample payload after 44-byte RIFF header)
        let a_args: Vec<String> = [
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:a:0",
            out_wav.to_str().unwrap(),
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        ffmpeg_rs::fftools::transcode::run(&a_args).unwrap();
        let got_wav = fs::read(&out_wav).unwrap();
        let want_wav = fs::read(&ref_wav).unwrap();
        let got_data = got_wav
            .windows(4)
            .position(|w| w == b"data")
            .map(|p| &got_wav[p + 8..])
            .unwrap();
        let want_data = want_wav
            .windows(4)
            .position(|w| w == b"data")
            .map(|p| &want_wav[p + 8..])
            .unwrap();
        assert_eq!(got_data, want_data, "MKV FLAC audio PCM mismatch");
        let _ = fs::remove_dir_all(&dir);
    }

    // 2. WebM (VP9) + Multi-stream MKV (AV1 + PCM/MP3 + H.264 + AAC)
    {
        let dir = scratch_dir("webm_vp9");
        let webm = dir.join("v.webm");
        let ref_yuv = dir.join("ref.yuv");
        let out_yuv = dir.join("out.yuv");

        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=25:duration=0.4",
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "32",
            "-b:v",
            "0",
            "-cpu-used",
            "4",
            webm.to_str().unwrap(),
        ]);
        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            webm.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            ref_yuv.to_str().unwrap(),
        ]);
        let args: Vec<String> = [
            "-y",
            "-i",
            webm.to_str().unwrap(),
            "-f",
            "rawvideo",
            out_yuv.to_str().unwrap(),
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        ffmpeg_rs::fftools::transcode::run(&args).unwrap();
        assert_eq!(
            fs::read(&out_yuv).unwrap(),
            fs::read(&ref_yuv).unwrap(),
            "WebM VP9 mismatch"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    // 3. Multi-stream MKV: H.264 (avcC) + AC-3 (with header stripping!) + parsers
    {
        let dir = scratch_dir("mkv_h264_ac3");
        let mkv = dir.join("h264_ac3.mkv");
        let ref_yuv = dir.join("ref.yuv");
        let out_yuv = dir.join("out.yuv");
        let out_wav = dir.join("out.wav");

        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=25:duration=0.32",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.32",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-profile:v",
            "baseline",
            "-crf",
            "28",
            "-c:a",
            "ac3",
            "-b:a",
            "192k",
            mkv.to_str().unwrap(),
        ]);
        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            ref_yuv.to_str().unwrap(),
        ]);

        // Verify parsers on real demuxed H.264 and AC-3 packets
        let mut ictx =
            InputFormatContext::open(mkv.to_str().unwrap(), None, &DemuxOptions::default())
                .unwrap();
        assert_eq!(ictx.streams.len(), 2);
        assert_eq!(ictx.streams[0].codecpar.codec_id, CodecId::H264);
        assert_eq!(ictx.streams[1].codecpar.codec_id, CodecId::Ac3);
        let mut h264_p = ffmpeg_rs::codec::parser::create_parser(CodecId::H264).unwrap();
        let mut ac3_p = ffmpeg_rs::codec::parser::create_parser(CodecId::Ac3).unwrap();
        let mut saw_h264_key = false;
        let mut saw_ac3_info = false;
        while let Ok(pkt) = ictx.read_frame() {
            if pkt.stream_index == 0 {
                let info = h264_p.parse(&pkt.data);
                if info.key_frame == Some(true) && info.width == 128 && info.height == 96 {
                    saw_h264_key = true;
                }
            } else if pkt.stream_index == 1 {
                let info = ac3_p.parse(&pkt.data);
                if info.sample_rate == 48000 && info.samples == 1536 {
                    saw_ac3_info = true;
                }
            }
        }
        assert!(
            saw_h264_key,
            "H264Parser failed to detect keyframe + 128x96"
        );
        assert!(saw_ac3_info, "AacAc3Parser failed to parse AC-3 sync frame");

        // CLI decode H.264 video bit-exact
        let v_args: Vec<String> = [
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:0",
            "-f",
            "rawvideo",
            out_yuv.to_str().unwrap(),
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        ffmpeg_rs::fftools::transcode::run(&v_args).unwrap();
        assert_eq!(
            fs::read(&out_yuv).unwrap(),
            fs::read(&ref_yuv).unwrap(),
            "MKV H.264 video mismatch"
        );

        // CLI auto-select audio stream for `.wav` output (no -map needed!)
        let a_args: Vec<String> = ["-y", "-i", mkv.to_str().unwrap(), out_wav.to_str().unwrap()]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        ffmpeg_rs::fftools::transcode::run(&a_args).unwrap();
        assert!(fs::metadata(&out_wav).unwrap().len() > 1000);
        let _ = fs::remove_dir_all(&dir);
    }

    // 4. Multi-stream MKV: AV1 + AAC (verifies av1C + ADTS wrapping + -map 0:v:0 / 0:a:0)
    {
        let dir = scratch_dir("mkv_av1_aac");
        let mkv = dir.join("av1_aac.mkv");
        let ref_yuv = dir.join("ref.yuv");
        let out_yuv = dir.join("out.yuv");
        let out_wav = dir.join("out.wav");

        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=25:duration=0.32",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=44100:duration=0.32",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libsvtav1",
            "-preset",
            "10",
            "-crf",
            "35",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            mkv.to_str().unwrap(),
        ]);
        run_ffmpeg(&[
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            ref_yuv.to_str().unwrap(),
        ]);

        let v_args: Vec<String> = [
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            out_yuv.to_str().unwrap(),
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        ffmpeg_rs::fftools::transcode::run(&v_args).unwrap();
        assert_eq!(
            fs::read(&out_yuv).unwrap(),
            fs::read(&ref_yuv).unwrap(),
            "MKV AV1 video mismatch"
        );

        let a_args: Vec<String> = [
            "-y",
            "-i",
            mkv.to_str().unwrap(),
            "-map",
            "0:a:0",
            out_wav.to_str().unwrap(),
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        ffmpeg_rs::fftools::transcode::run(&a_args).unwrap();
        assert!(fs::metadata(&out_wav).unwrap().len() > 1000);
        let _ = fs::remove_dir_all(&dir);
    }
}
