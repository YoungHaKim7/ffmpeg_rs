//! Bit-exact golden tests for image codecs against system `ffmpeg` 9.1.
//!
//! For each codec we verify BOTH directions against `/opt/homebrew/bin/ffmpeg`
//! (or `ffmpeg` on `$PATH`):
//! 1. **Decode parity**: system `ffmpeg` encodes synthetic test imagery -> our
//!    decoder decodes it -> raw frame bytes match system `ffmpeg`'s decode
//!    byte-for-byte!
//! 2. **Encode parity**: our encoder encodes a synthetic `Frame` -> system
//!    `ffmpeg` decodes our encoded bytes -> raw frame bytes match the input
//!    frame byte-for-byte (and where deterministic, our encoded file matches
//!    system `ffmpeg`'s encoded file byte-for-byte)!

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use ffmpeg_rs::{
    Frame, PixelFormat, Rational,
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        traits::{Decoder, Encoder},
        video::image::{
            BmpDecoder, BmpEncoder, GifDecoder, GifEncoder, MjpegDecoder, PcxDecoder, PcxEncoder,
            PngDecoder, PngEncoder, PnmDecoder, PnmEncoder, QoiDecoder, QoiEncoder, SgiDecoder,
            SgiEncoder, SunrastDecoder, SunrastEncoder, TargaDecoder, TargaEncoder, XpmDecoder,
            XwdDecoder,
        },
    },
    format::{DemuxOptions, InputFormatContext, OutputFormatContext, Stream},
    imgutils,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "ffmpeg_rs_img_golden_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn ffmpeg_bin() -> &'static str {
    if Path::new("/opt/homebrew/bin/ffmpeg").exists() {
        "/opt/homebrew/bin/ffmpeg"
    } else {
        "ffmpeg"
    }
}

fn run_ffmpeg(args: &[&str]) {
    let out = Command::new(ffmpeg_bin())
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

fn frame_to_raw(frame: &Frame) -> Vec<u8> {
    let planes: Vec<&[u8]> = frame.planes.iter().map(|p| p.data()).collect();
    let mut ls = [0usize; 4];
    for (i, p) in frame.planes.iter().enumerate().take(4) {
        ls[i] = p.linesize;
    }
    imgutils::copy_to_buffer(frame.format, frame.width, frame.height, 1, &planes, &ls).unwrap()
}

fn ffmpeg_encode_raw(
    raw: &[u8],
    w: u32,
    h: u32,
    pix_fmt: PixelFormat,
    codec: &str,
    out_path: &Path,
    extra: &[&str],
) -> Vec<u8> {
    let raw_path = out_path.with_extension("raw_in");
    fs::write(&raw_path, raw).unwrap();
    let size = format!("{w}x{h}");
    let mut args: Vec<&str> = vec![
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        pix_fmt.name(),
        "-video_size",
        &size,
        "-i",
        raw_path.to_str().unwrap(),
        "-c:v",
        codec,
    ];
    args.extend_from_slice(extra);
    args.push(out_path.to_str().unwrap());
    run_ffmpeg(&args);
    fs::read(out_path).unwrap()
}

fn ffmpeg_decode_to_raw(in_path: &Path, expected_pix_fmt: PixelFormat) -> Vec<u8> {
    let raw_out = in_path.with_extension("raw_out");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-i",
        in_path.to_str().unwrap(),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        expected_pix_fmt.name(),
        raw_out.to_str().unwrap(),
    ]);
    fs::read(&raw_out).unwrap()
}

/// Deterministic test frame with varied gradients, runs, and edges to stress
/// both raw and RLE / predictor paths.
fn make_test_frame(fmt: PixelFormat, w: u32, h: u32) -> Frame {
    let mut f = Frame::alloc(fmt, w, h).unwrap();
    let wu = w as usize;
    let hu = h as usize;
    match fmt {
        PixelFormat::Pal8 => {
            {
                let pal = f.palette_mut().unwrap();
                for i in 0..256usize {
                    let r = ((i * 37 + 13) & 0xFF) as u32;
                    let g = ((i * 73 + 29) & 0xFF) as u32;
                    let b = ((i * 19 + 7) & 0xFF) as u32;
                    let a = if i == 0 { 0x80u32 } else { 0xFFu32 };
                    let argb = (a << 24) | (r << 16) | (g << 8) | b;
                    pal[i * 4..i * 4 + 4].copy_from_slice(&argb.to_ne_bytes());
                }
            }
            let ls = f.linesize(0);
            let p = f.plane_mut(0);
            for y in 0..hu {
                for x in 0..wu {
                    p[y * ls + x] = if x < 5 {
                        (y * 7) as u8
                    } else {
                        ((x * 11 + y * 23) & 0xFF) as u8
                    };
                }
            }
        }
        PixelFormat::Grayf32le | PixelFormat::Grayf32be => {
            let ls = f.linesize(0);
            let p = f.plane_mut(0);
            let be = fmt == PixelFormat::Grayf32be;
            for y in 0..hu {
                for x in 0..wu {
                    let v = ((x + y * wu) as f32) / ((wu * hu) as f32);
                    let bytes = if be { v.to_be_bytes() } else { v.to_le_bytes() };
                    p[y * ls + x * 4..y * ls + x * 4 + 4].copy_from_slice(&bytes);
                }
            }
        }
        PixelFormat::Gbrpf32le | PixelFormat::Gbrpf32be => {
            let be = fmt == PixelFormat::Gbrpf32be;
            for pl in 0..3 {
                let ls = f.linesize(pl);
                let p = f.plane_mut(pl);
                for y in 0..hu {
                    for x in 0..wu {
                        let v = ((x * (pl + 1) + y * 3) as f32) / 100.0;
                        let bytes = if be { v.to_be_bytes() } else { v.to_le_bytes() };
                        p[y * ls + x * 4..y * ls + x * 4 + 4].copy_from_slice(&bytes);
                    }
                }
            }
        }
        _ => {
            for pl in 0..f.planes.len() {
                let ls = f.linesize(pl);
                let rows = f.planes[pl].rows;
                let p = f.plane_mut(pl);
                for y in 0..rows {
                    for x in 0..ls {
                        // Mix runs of identical bytes with high-frequency data.
                        p[y * ls + x] = if x < ls / 3 {
                            ((y * 17 + pl * 31) & 0xFF) as u8
                        } else {
                            ((x * 29 + y * 13 + pl * 7) & 0xFF) as u8
                        };
                    }
                }
            }
        }
    }
    f
}

fn decode_one(mut dec: Box<dyn Decoder>, codec_id: CodecId, data: Vec<u8>) -> Frame {
    let par = CodecParameters {
        codec_type: MediaType::Video,
        codec_id,
        ..Default::default()
    };
    dec.init(&par).unwrap();
    let pkt = Packet::from_vec(data);
    dec.send_packet(Some(&pkt)).unwrap();
    dec.receive_frame().unwrap()
}

fn encode_one(mut enc: Box<dyn Encoder>, codec_id: CodecId, frame: &Frame) -> Vec<u8> {
    let par = CodecParameters {
        codec_type: MediaType::Video,
        codec_id,
        width: frame.width,
        height: frame.height,
        format: frame.format,
        ..Default::default()
    };
    enc.init(&par).unwrap();
    enc.send_frame(Some(frame)).unwrap();
    enc.receive_packet().unwrap().data.to_vec()
}

#[test]
fn golden_pnm_family_dec_and_enc() {
    let dir = temp_dir("pnm");
    let cases: &[(&str, CodecId, PixelFormat, PixelFormat, &str)] = &[
        (
            "pbm",
            CodecId::Pbm,
            PixelFormat::Monowhite,
            PixelFormat::Monowhite,
            "pbm",
        ),
        (
            "pgm",
            CodecId::Pgm,
            PixelFormat::Gray8,
            PixelFormat::Gray8,
            "pgm",
        ),
        (
            "pgm",
            CodecId::Pgm,
            PixelFormat::Gray16be,
            PixelFormat::Gray16le,
            "pgm",
        ),
        (
            "pgmyuv",
            CodecId::Pgmyuv,
            PixelFormat::Yuv420p,
            PixelFormat::Yuv420p,
            "pgmyuv",
        ),
        (
            "ppm",
            CodecId::Ppm,
            PixelFormat::Rgb24,
            PixelFormat::Rgb24,
            "ppm",
        ),
        (
            "ppm",
            CodecId::Ppm,
            PixelFormat::Rgb48be,
            PixelFormat::Rgb48le,
            "ppm",
        ),
        (
            "pam",
            CodecId::Pam,
            PixelFormat::Rgb24,
            PixelFormat::Rgb24,
            "pam",
        ),
        (
            "pam",
            CodecId::Pam,
            PixelFormat::Rgba,
            PixelFormat::Rgba,
            "pam",
        ),
        (
            "pam",
            CodecId::Pam,
            PixelFormat::Gray8,
            PixelFormat::Gray8,
            "pam",
        ),
        (
            "pam",
            CodecId::Pam,
            PixelFormat::Ya8,
            PixelFormat::Ya8,
            "pam",
        ),
        (
            "pam",
            CodecId::Pam,
            PixelFormat::Monoblack,
            PixelFormat::Monoblack,
            "pam",
        ),
        (
            "pam",
            CodecId::Pam,
            PixelFormat::Rgb48be,
            PixelFormat::Rgb48le,
            "pam",
        ),
        (
            "pam",
            CodecId::Pam,
            PixelFormat::Rgba64be,
            PixelFormat::Rgba64le,
            "pam",
        ),
        (
            "pfm",
            CodecId::Pfm,
            PixelFormat::Gbrpf32le,
            PixelFormat::Gbrpf32le,
            "pfm",
        ),
        (
            "pfm",
            CodecId::Pfm,
            PixelFormat::Grayf32le,
            PixelFormat::Grayf32le,
            "pfm",
        ),
    ];

    for (idx, &(codec_name, cid, enc_fmt, dec_fmt, ext)) in cases.iter().enumerate() {
        let (w, h) = (18u32, 12u32);
        let src = make_test_frame(enc_fmt, w, h);
        let src_raw = frame_to_raw(&src);

        // 1. FFmpeg encode -> our decode vs FFmpeg decode.
        let ff_img_path = dir.join(format!("ff_{idx}_{codec_name}.{ext}"));
        let ff_encoded = ffmpeg_encode_raw(&src_raw, w, h, enc_fmt, codec_name, &ff_img_path, &[]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_img_path, dec_fmt);

        let our_decoded = decode_one(Box::new(PnmDecoder::new(cid)), cid, ff_encoded.clone());
        assert_eq!(our_decoded.format, dec_fmt, "{codec_name}/{enc_fmt}");
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "PNM decode mismatch for {codec_name}/{enc_fmt}"
        );

        // 2. Our encode -> byte-exact match against FFmpeg encode + FFmpeg decode verify!
        let our_encoded = encode_one(Box::new(PnmEncoder::new(cid)), cid, &src);
        assert_eq!(
            our_encoded, ff_encoded,
            "PNM encoded bytes mismatch for {codec_name}/{enc_fmt}"
        );
        let our_img_path = dir.join(format!("our_{idx}_{codec_name}.{ext}"));
        fs::write(&our_img_path, &our_encoded).unwrap();
        let ff_redecoded = ffmpeg_decode_to_raw(&our_img_path, dec_fmt);
        assert_eq!(
            ff_redecoded, ff_decoded_raw,
            "FFmpeg redecode mismatch for {codec_name}/{enc_fmt}"
        );
    }

    // ASCII P1/P2/P3 decode parity vs FFmpeg.
    let ascii_cases: &[(&str, CodecId, PixelFormat, &[u8])] = &[
        (
            "p1.pbm",
            CodecId::Pbm,
            PixelFormat::Monowhite,
            b"P1\n# comment\n4 2\n1 0 1 0\n0 1 0 1\n",
        ),
        (
            "p2.pgm",
            CodecId::Pgm,
            PixelFormat::Gray8,
            b"P2\n3 2\n15\n0 7 15\n3 10 12\n",
        ),
        (
            "p3.ppm",
            CodecId::Ppm,
            PixelFormat::Rgb24,
            b"P3\n2 2\n255\n255 0 0  0 255 0\n0 0 255  128 64 32\n",
        ),
    ];
    for &(fname, cid, dec_fmt, data) in ascii_cases {
        let p = dir.join(fname);
        fs::write(&p, data).unwrap();
        let ff_raw = ffmpeg_decode_to_raw(&p, dec_fmt);
        let our = decode_one(Box::new(PnmDecoder::new(cid)), cid, data.to_vec());
        assert_eq!(frame_to_raw(&our), ff_raw, "ASCII PNM mismatch for {fname}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_bmp_dec_and_enc() {
    let dir = temp_dir("bmp");
    let cases: &[(PixelFormat, PixelFormat)] = &[
        (PixelFormat::Bgr24, PixelFormat::Bgr24),
        (PixelFormat::Bgra, PixelFormat::Bgra),
        (PixelFormat::Rgb565le, PixelFormat::Rgb565le),
        (PixelFormat::Rgb555le, PixelFormat::Rgb555le),
        (PixelFormat::Rgb444le, PixelFormat::Rgb444le),
        (PixelFormat::Pal8, PixelFormat::Pal8),
        (PixelFormat::Gray8, PixelFormat::Pal8), // FFmpeg BMP encoder writes 8-bit grayscale with palette
        (PixelFormat::Monoblack, PixelFormat::Pal8),
    ];

    for (idx, &(enc_fmt, dec_fmt)) in cases.iter().enumerate() {
        let (w, h) = (17u32, 13u32); // odd width exercises 4-byte row padding!
        let mut src = make_test_frame(enc_fmt, w, h);
        if enc_fmt == PixelFormat::Bgra {
            // Ensure non-zero alpha so FFmpeg keeps BGRA instead of BGR0.
            src.plane_mut(0)[3] = 255;
        }
        let src_raw = frame_to_raw(&src);

        let ff_path = dir.join(format!("ff_{idx}.bmp"));
        let ff_encoded = ffmpeg_encode_raw(&src_raw, w, h, enc_fmt, "bmp", &ff_path, &[]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_path, dec_fmt);

        let our_decoded = decode_one(
            Box::new(BmpDecoder::new()),
            CodecId::Bmp,
            ff_encoded.clone(),
        );
        assert_eq!(our_decoded.format, dec_fmt, "BMP dec format for {enc_fmt}");
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "BMP decode mismatch for {enc_fmt}"
        );

        let our_encoded = encode_one(Box::new(BmpEncoder::new()), CodecId::Bmp, &src);
        assert_eq!(
            our_encoded, ff_encoded,
            "BMP encoded bytes mismatch for {enc_fmt}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_targa_dec_and_enc() {
    let dir = temp_dir("tga");
    let cases: &[(PixelFormat, bool)] = &[
        (PixelFormat::Bgr24, true),
        (PixelFormat::Bgr24, false),
        (PixelFormat::Bgra, true),
        (PixelFormat::Rgb555le, true),
        (PixelFormat::Gray8, true),
        (PixelFormat::Pal8, true),
    ];

    for (idx, &(fmt, rle)) in cases.iter().enumerate() {
        let (w, h) = (19u32, 11u32);
        let src = make_test_frame(fmt, w, h);
        let src_raw = frame_to_raw(&src);

        let ff_path = dir.join(format!("ff_{idx}.tga"));
        let rle_arg = if rle { "1" } else { "0" };
        let ff_encoded =
            ffmpeg_encode_raw(&src_raw, w, h, fmt, "targa", &ff_path, &["-rle", rle_arg]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_path, fmt);

        let our_decoded = decode_one(
            Box::new(TargaDecoder::new()),
            CodecId::Targa,
            ff_encoded.clone(),
        );
        assert_eq!(our_decoded.format, fmt);
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "TGA decode mismatch for {fmt} rle={rle}"
        );

        let mut enc = TargaEncoder::new();
        enc.rle = rle;
        let our_encoded = encode_one(Box::new(enc), CodecId::Targa, &src);
        assert_eq!(
            our_encoded, ff_encoded,
            "TGA encoded bytes mismatch for {fmt} rle={rle}"
        );

        // Also verify image2 single-file demux auto-detects `.tga` and find_stream_info fills dims!
        let mut ictx =
            InputFormatContext::open(ff_path.to_str().unwrap(), None, &DemuxOptions::default())
                .unwrap();
        ictx.find_stream_info().unwrap();
        assert_eq!(ictx.streams[0].codecpar.codec_id, CodecId::Targa);
        assert_eq!(ictx.streams[0].codecpar.width, w);
        assert_eq!(ictx.streams[0].codecpar.height, h);
        assert_eq!(ictx.streams[0].codecpar.format, fmt);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_qoi_dec_and_enc() {
    let dir = temp_dir("qoi");
    for (idx, &fmt) in [PixelFormat::Rgb24, PixelFormat::Rgba].iter().enumerate() {
        let (w, h) = (23u32, 17u32);
        let src = make_test_frame(fmt, w, h);
        let src_raw = frame_to_raw(&src);

        let ff_path = dir.join(format!("ff_{idx}.qoi"));
        let ff_encoded = ffmpeg_encode_raw(&src_raw, w, h, fmt, "qoi", &ff_path, &[]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_path, fmt);

        let our_decoded = decode_one(
            Box::new(QoiDecoder::new()),
            CodecId::Qoi,
            ff_encoded.clone(),
        );
        assert_eq!(our_decoded.format, fmt);
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "QOI decode mismatch for {fmt}"
        );

        let our_encoded = encode_one(Box::new(QoiEncoder::new()), CodecId::Qoi, &src);
        assert_eq!(
            our_encoded, ff_encoded,
            "QOI encoded bytes mismatch for {fmt}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_sgi_dec_and_enc() {
    let dir = temp_dir("sgi");
    let cases: &[(PixelFormat, PixelFormat, bool)] = &[
        (PixelFormat::Gray8, PixelFormat::Gray8, true),
        (PixelFormat::Gray8, PixelFormat::Gray8, false),
        (PixelFormat::Gray16be, PixelFormat::Gray16be, true),
        (PixelFormat::Rgb24, PixelFormat::Gbrp, true),
        (PixelFormat::Rgb24, PixelFormat::Gbrp, false),
        (PixelFormat::Rgba, PixelFormat::Gbrap, true),
        (PixelFormat::Rgb48be, PixelFormat::Gbrp16be, true),
        (PixelFormat::Rgba64be, PixelFormat::Gbrap16be, true),
    ];

    for (idx, &(enc_fmt, dec_fmt, rle)) in cases.iter().enumerate() {
        let (w, h) = (17u32, 11u32);
        let src = make_test_frame(enc_fmt, w, h);
        let src_raw = frame_to_raw(&src);

        let ff_path = dir.join(format!("ff_{idx}.sgi"));
        let rle_arg = if rle { "1" } else { "0" };
        let ff_encoded =
            ffmpeg_encode_raw(&src_raw, w, h, enc_fmt, "sgi", &ff_path, &["-rle", rle_arg]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_path, dec_fmt);

        let our_decoded = decode_one(
            Box::new(SgiDecoder::new()),
            CodecId::Sgi,
            ff_encoded.clone(),
        );
        assert_eq!(our_decoded.format, dec_fmt, "SGI dec format for {enc_fmt}");
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "SGI decode mismatch for {enc_fmt} rle={rle}"
        );

        let mut enc = SgiEncoder::new();
        enc.rle = rle;
        let our_encoded = encode_one(Box::new(enc), CodecId::Sgi, &src);
        assert_eq!(
            our_encoded, ff_encoded,
            "SGI encoded bytes mismatch for {enc_fmt} rle={rle}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_pcx_dec_and_enc() {
    let dir = temp_dir("pcx");
    let cases: &[(PixelFormat, PixelFormat)] = &[
        (PixelFormat::Rgb24, PixelFormat::Rgb24),
        (PixelFormat::Pal8, PixelFormat::Pal8),
        (PixelFormat::Gray8, PixelFormat::Pal8),
        (PixelFormat::Monoblack, PixelFormat::Pal8),
    ];

    for (idx, &(enc_fmt, dec_fmt)) in cases.iter().enumerate() {
        let (w, h) = (19u32, 13u32); // odd width exercises PCX even-scanline padding!
        let src = make_test_frame(enc_fmt, w, h);
        let src_raw = frame_to_raw(&src);

        let ff_path = dir.join(format!("ff_{idx}.pcx"));
        let ff_encoded = ffmpeg_encode_raw(&src_raw, w, h, enc_fmt, "pcx", &ff_path, &[]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_path, dec_fmt);

        let our_decoded = decode_one(
            Box::new(PcxDecoder::new()),
            CodecId::Pcx,
            ff_encoded.clone(),
        );
        assert_eq!(our_decoded.format, dec_fmt, "PCX dec format for {enc_fmt}");
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "PCX decode mismatch for {enc_fmt}"
        );

        let our_encoded = encode_one(Box::new(PcxEncoder::new()), CodecId::Pcx, &src);
        assert_eq!(
            our_encoded, ff_encoded,
            "PCX encoded bytes mismatch for {enc_fmt}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_sunrast_dec_and_enc() {
    let dir = temp_dir("sunrast");
    let cases: &[(PixelFormat, bool)] = &[
        (PixelFormat::Bgr24, true),
        (PixelFormat::Bgr24, false),
        (PixelFormat::Pal8, true),
        (PixelFormat::Gray8, true),
        (PixelFormat::Monowhite, true),
    ];

    for (idx, &(fmt, rle)) in cases.iter().enumerate() {
        let (w, h) = (17u32, 13u32);
        let src = make_test_frame(fmt, w, h);
        let src_raw = frame_to_raw(&src);

        let ff_path = dir.join(format!("ff_{idx}.ras"));
        let rle_arg = if rle { "1" } else { "0" };
        let ff_encoded =
            ffmpeg_encode_raw(&src_raw, w, h, fmt, "sunrast", &ff_path, &["-rle", rle_arg]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_path, fmt);

        let our_decoded = decode_one(
            Box::new(SunrastDecoder::new()),
            CodecId::Sunrast,
            ff_encoded.clone(),
        );
        assert_eq!(our_decoded.format, fmt);
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "Sunrast decode mismatch for {fmt} rle={rle}"
        );

        let mut enc = SunrastEncoder::new();
        enc.rle = rle;
        let our_encoded = encode_one(Box::new(enc), CodecId::Sunrast, &src);
        assert_eq!(
            our_encoded, ff_encoded,
            "Sunrast encoded bytes mismatch for {fmt} rle={rle}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_xwd_dec() {
    let dir = temp_dir("xwd");
    let formats = [
        PixelFormat::Rgb24,
        PixelFormat::Bgra,
        PixelFormat::Pal8,
        PixelFormat::Gray8,
        PixelFormat::Rgb565le,
        PixelFormat::Monowhite,
    ];
    for (idx, &fmt) in formats.iter().enumerate() {
        let (w, h) = (17u32, 11u32);
        let src = make_test_frame(fmt, w, h);
        let src_raw = frame_to_raw(&src);

        let ff_path = dir.join(format!("ff_{idx}.xwd"));
        let ff_encoded = ffmpeg_encode_raw(&src_raw, w, h, fmt, "xwd", &ff_path, &[]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_path, fmt);

        let our_decoded = decode_one(Box::new(XwdDecoder::new()), CodecId::Xwd, ff_encoded);
        assert_eq!(our_decoded.format, fmt);
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "XWD decode mismatch for {fmt}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_xpm_dec() {
    let dir = temp_dir("xpm");
    let xpm_data = br#"/* XPM */
static char * test_xpm[] = {
/* columns rows colors chars-per-pixel */
"6 4 6 1",
"  c None",
". c Red",
"X c #00FF00",
"o c #00F",
"+ c CornflowerBlue",
"@ c #80112233",
/* pixels */
" .Xo+@",
"@+oX. ",
"..XXoo",
"++@@  "
};
"#;
    let p = dir.join("test.xpm");
    fs::write(&p, xpm_data).unwrap();
    let ff_raw = ffmpeg_decode_to_raw(&p, PixelFormat::Bgra);
    let our = decode_one(Box::new(XpmDecoder::new()), CodecId::Xpm, xpm_data.to_vec());
    assert_eq!(our.format, PixelFormat::Bgra);
    assert_eq!(our.width, 6);
    assert_eq!(our.height, 4);
    assert_eq!(frame_to_raw(&our), ff_raw, "XPM decode mismatch");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_gif_static_and_animated() {
    let dir = temp_dir("gif");
    let (w, h) = (24u32, 16u32);

    // 1. Static single-frame GIFs across PAL8 (with transparency) & GRAY8 & RGB8.
    for (idx, &fmt) in [PixelFormat::Pal8, PixelFormat::Gray8, PixelFormat::Rgb8]
        .iter()
        .enumerate()
    {
        let src = make_test_frame(fmt, w, h);
        let src_raw = frame_to_raw(&src);
        let ff_gif = dir.join(format!("static_{idx}.gif"));
        let _ = ffmpeg_encode_raw(&src_raw, w, h, fmt, "gif", &ff_gif, &[]);
        let ff_bgra = ffmpeg_decode_to_raw(&ff_gif, PixelFormat::Bgra);

        let mut ictx =
            InputFormatContext::open(ff_gif.to_str().unwrap(), None, &DemuxOptions::default())
                .unwrap();
        ictx.find_stream_info().unwrap();
        assert_eq!(ictx.streams[0].codecpar.codec_id, CodecId::Gif);
        assert_eq!(ictx.streams[0].codecpar.width, w);
        assert_eq!(ictx.streams[0].codecpar.height, h);

        let mut dec = GifDecoder::new();
        dec.init(&ictx.streams[0].codecpar).unwrap();
        let pkt = ictx.read_frame().unwrap();
        dec.send_packet(Some(&pkt)).unwrap();
        let decoded = dec.receive_frame().unwrap();
        assert_eq!(decoded.format, PixelFormat::Bgra);
        assert_eq!(
            frame_to_raw(&decoded),
            ff_bgra,
            "GIF static decode mismatch for {fmt}"
        );

        // Encode via our GifEncoder + GifMuxer and verify system ffmpeg decodes identically!
        let our_gif = dir.join(format!("our_static_{idx}.gif"));
        let mut st = Stream::new_video(0);
        st.codecpar = CodecParameters {
            codec_type: MediaType::Video,
            codec_id: CodecId::Gif,
            width: w,
            height: h,
            format: fmt,
            framerate: Rational::new(10, 1),
            ..Default::default()
        };
        st.set_pts_info(1, 100);
        let mut enc = GifEncoder::new();
        enc.init(&st.codecpar).unwrap();
        let mut octx =
            OutputFormatContext::create(our_gif.to_str().unwrap(), Some("gif"), st).unwrap();
        octx.write_header().unwrap();
        enc.send_frame(Some(&src)).unwrap();
        let epkt = enc.receive_packet().unwrap();
        octx.write_frame(&epkt).unwrap();
        octx.write_trailer().unwrap();

        let ff_redecoded = ffmpeg_decode_to_raw(&our_gif, PixelFormat::Bgra);
        assert_eq!(
            ff_redecoded, ff_bgra,
            "GIF static encode->ffmpeg decode mismatch for {fmt}"
        );
    }

    // 2. Animated 4-frame GIF with moving sprite (tests offsetting + transdiff + parser + muxer!).
    let mut anim_frames = Vec::new();
    let mut anim_raw_all = Vec::new();
    for fidx in 0..4usize {
        let mut f = Frame::alloc(PixelFormat::Pal8, w, h).unwrap();
        f.pts = (fidx as i64) * 10;
        f.duration = 10;
        f.time_base = Rational::new(1, 100);
        {
            let pal = f.palette_mut().unwrap();
            for i in 0..256usize {
                let argb = if i == 0 {
                    0xFF10_2030u32
                } else {
                    let r = ((i * 53 + 11) & 0xFF) as u32;
                    let g = ((i * 97 + 23) & 0xFF) as u32;
                    let b = ((i * 31 + 41) & 0xFF) as u32;
                    0xFF00_0000 | (r << 16) | (g << 8) | b
                };
                pal[i * 4..i * 4 + 4].copy_from_slice(&argb.to_ne_bytes());
            }
        }
        let ls = f.linesize(0);
        let p = f.plane_mut(0);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let dx = x as isize - (4 + fidx as isize * 4);
                let dy = y as isize - (3 + fidx as isize * 2);
                p[y * ls + x] = if (0..6).contains(&dx) && (0..5).contains(&dy) {
                    (10 + fidx * 20 + dx as usize + dy as usize) as u8
                } else {
                    ((x + y) % 4) as u8
                };
            }
        }
        anim_raw_all.extend_from_slice(&frame_to_raw(&f));
        anim_frames.push(f);
    }

    // Encode 4-frame animated GIF with system ffmpeg -> decode with our GifDemuxer + GifDecoder.
    let ff_anim_in = dir.join("anim_in.raw");
    let ff_anim_gif = dir.join("ff_anim.gif");
    let ff_anim_out = dir.join("ff_anim_dec.raw");
    fs::write(&ff_anim_in, &anim_raw_all).unwrap();
    let size = format!("{w}x{h}");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "pal8",
        "-video_size",
        &size,
        "-framerate",
        "10",
        "-i",
        ff_anim_in.to_str().unwrap(),
        "-c:v",
        "gif",
        ff_anim_gif.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-i",
        ff_anim_gif.to_str().unwrap(),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgra",
        ff_anim_out.to_str().unwrap(),
    ]);
    let ff_anim_bgra = fs::read(&ff_anim_out).unwrap();
    let frame_bytes = (w * h * 4) as usize;
    assert_eq!(ff_anim_bgra.len(), frame_bytes * 4);

    let mut ictx = InputFormatContext::open(
        ff_anim_gif.to_str().unwrap(),
        None,
        &DemuxOptions::default(),
    )
    .unwrap();
    ictx.find_stream_info().unwrap();
    assert_eq!(ictx.streams[0].nb_frames, 4);

    let mut dec = GifDecoder::new();
    dec.init(&ictx.streams[0].codecpar).unwrap();
    let mut our_anim_bgra = Vec::new();
    while let Ok(pkt) = ictx.read_frame() {
        dec.send_packet(Some(&pkt)).unwrap();
        let f = dec.receive_frame().unwrap();
        our_anim_bgra.extend_from_slice(&frame_to_raw(&f));
    }
    assert_eq!(
        our_anim_bgra, ff_anim_bgra,
        "animated GIF decode mismatch vs ffmpeg"
    );

    // Encode 4-frame animated GIF with our GifEncoder + GifMuxer -> verify system ffmpeg decodes identically!
    let our_anim_gif = dir.join("our_anim.gif");
    let mut st = Stream::new_video(0);
    st.codecpar = CodecParameters {
        codec_type: MediaType::Video,
        codec_id: CodecId::Gif,
        width: w,
        height: h,
        format: PixelFormat::Pal8,
        framerate: Rational::new(10, 1),
        ..Default::default()
    };
    st.set_pts_info(1, 100);
    let mut enc = GifEncoder::new();
    enc.init(&st.codecpar).unwrap();
    let mut octx =
        OutputFormatContext::create(our_anim_gif.to_str().unwrap(), Some("gif"), st).unwrap();
    octx.write_header().unwrap();
    for f in &anim_frames {
        enc.send_frame(Some(f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        octx.write_frame(&pkt).unwrap();
    }
    octx.write_trailer().unwrap();

    let our_redec_raw = dir.join("our_anim_redec.raw");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-i",
        our_anim_gif.to_str().unwrap(),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgra",
        our_redec_raw.to_str().unwrap(),
    ]);
    let our_redec_bgra = fs::read(&our_redec_raw).unwrap();
    assert_eq!(
        our_redec_bgra, ff_anim_bgra,
        "our animated GIF encode -> ffmpeg decode mismatch"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_png_dec_enc_interlaced_and_pipe() {
    let dir = temp_dir("png");

    // 1. All 10 PNG formats: ffmpeg encode -> our decode + our encode -> ffmpeg decode.
    let formats = [
        PixelFormat::Rgb24,
        PixelFormat::Rgba,
        PixelFormat::Rgb48be,
        PixelFormat::Rgba64be,
        PixelFormat::Pal8,
        PixelFormat::Gray8,
        PixelFormat::Ya8,
        PixelFormat::Gray16be,
        PixelFormat::Ya16be,
        PixelFormat::Monoblack,
    ];
    for (idx, &fmt) in formats.iter().enumerate() {
        let (w, h) = (37u32, 23u32); // non-multiple of 8/16 exercises SIMD + scalar tails!
        let src = make_test_frame(fmt, w, h);
        let src_raw = frame_to_raw(&src);

        let ff_path = dir.join(format!("ff_{idx}.png"));
        let ff_encoded = ffmpeg_encode_raw(&src_raw, w, h, fmt, "png", &ff_path, &[]);
        let ff_decoded_raw = ffmpeg_decode_to_raw(&ff_path, fmt);

        let our_decoded = decode_one(Box::new(PngDecoder::new()), CodecId::Png, ff_encoded);
        assert_eq!(our_decoded.format, fmt, "PNG dec format for {fmt}");
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded_raw,
            "PNG decode mismatch for {fmt}"
        );

        let our_encoded = encode_one(Box::new(PngEncoder::new()), CodecId::Png, &src);
        let our_path = dir.join(format!("our_{idx}.png"));
        fs::write(&our_path, &our_encoded).unwrap();
        let ff_redec = ffmpeg_decode_to_raw(&our_path, fmt);
        assert_eq!(
            ff_redec, src_raw,
            "PNG encode->ffmpeg decode mismatch for {fmt}"
        );
    }

    // 2. Every PNG predictor (none, sub, up, avg, paeth, mixed) + Adam7 interlaced.
    let (w, h) = (35u32, 19u32);
    let src_rgba = make_test_frame(PixelFormat::Rgba, w, h);
    let src_rgba_raw = frame_to_raw(&src_rgba);
    for (idx, pred) in ["none", "sub", "up", "avg", "paeth", "mixed"]
        .iter()
        .enumerate()
    {
        let ff_path = dir.join(format!("pred_{pred}.png"));
        let ff_encoded = ffmpeg_encode_raw(
            &src_rgba_raw,
            w,
            h,
            PixelFormat::Rgba,
            "png",
            &ff_path,
            &["-pred", pred],
        );
        let our_decoded = decode_one(Box::new(PngDecoder::new()), CodecId::Png, ff_encoded);
        assert_eq!(
            frame_to_raw(&our_decoded),
            src_rgba_raw,
            "PNG decode mismatch for -pred {pred}"
        );

        let mut enc = PngEncoder::new();
        enc.filter_type = idx as u8;
        let our_encoded = encode_one(Box::new(enc), CodecId::Png, &src_rgba);
        let our_path = dir.join(format!("our_pred_{pred}.png"));
        fs::write(&our_path, &our_encoded).unwrap();
        assert_eq!(
            ffmpeg_decode_to_raw(&our_path, PixelFormat::Rgba),
            src_rgba_raw,
            "PNG encode mismatch for pred={pred}"
        );
    }

    // 3. Adam7 interlaced PNG (produced by ffmpeg -flags +ildct).
    for (idx, &fmt) in [
        PixelFormat::Rgb24,
        PixelFormat::Rgba,
        PixelFormat::Gray8,
        PixelFormat::Monoblack,
    ]
    .iter()
    .enumerate()
    {
        let src = make_test_frame(fmt, 29, 17);
        let raw = frame_to_raw(&src);
        let ff_path = dir.join(format!("interlaced_{idx}.png"));
        let ff_encoded =
            ffmpeg_encode_raw(&raw, 29, 17, fmt, "png", &ff_path, &["-flags", "+ildct"]);
        let our_decoded = decode_one(Box::new(PngDecoder::new()), CodecId::Png, ff_encoded);
        let ff_decoded = ffmpeg_decode_to_raw(&ff_path, fmt);
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded,
            "PNG Adam7 interlaced decode mismatch for {fmt}"
        );
    }

    // 4. Concatenated multi-frame `png_pipe` stream using `split_png_frames` parser!
    let mut pipe_bytes = Vec::new();
    let mut expected_frames = Vec::new();
    for k in 0..3u32 {
        let mut f = make_test_frame(PixelFormat::Rgb24, 16, 12);
        f.plane_mut(0)[0] = (k * 77) as u8;
        expected_frames.push(frame_to_raw(&f));
        pipe_bytes.extend_from_slice(&encode_one(Box::new(PngEncoder::new()), CodecId::Png, &f));
    }
    let pipe_path = dir.join("concat.pngpipe");
    fs::write(&pipe_path, &pipe_bytes).unwrap();
    let mut ictx =
        InputFormatContext::open(pipe_path.to_str().unwrap(), None, &DemuxOptions::default())
            .unwrap();
    assert_eq!(ictx.iformat.name, "png_pipe");
    ictx.find_stream_info().unwrap();
    assert_eq!(ictx.streams[0].codecpar.width, 16);
    assert_eq!(ictx.streams[0].codecpar.height, 12);
    assert_eq!(ictx.streams[0].codecpar.format, PixelFormat::Rgb24);

    let mut dec = PngDecoder::new();
    dec.init(&ictx.streams[0].codecpar).unwrap();
    let mut got = Vec::new();
    while let Ok(pkt) = ictx.read_frame() {
        dec.send_packet(Some(&pkt)).unwrap();
        got.push(frame_to_raw(&dec.receive_frame().unwrap()));
    }
    assert_eq!(got.len(), 3);
    assert_eq!(got, expected_frames);

    let _ = fs::remove_dir_all(&dir);
}

fn ffmpeg_decode_to_raw_with_in_args(
    in_path: &Path,
    pix_fmt: PixelFormat,
    in_extra: &[&str],
) -> Vec<u8> {
    let raw_out = in_path.with_extension("idct.raw");
    let mut args = vec!["-y", "-v", "error"];
    args.extend_from_slice(in_extra);
    args.extend_from_slice(&[
        "-i",
        in_path.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt.name(),
        raw_out.to_str().unwrap(),
    ]);
    run_ffmpeg(&args);
    fs::read(&raw_out).unwrap()
}

#[test]
fn golden_mjpeg_dec_and_parser() {
    let dir = temp_dir("mjpeg");

    // 1. Baseline MJPEG across pixel formats, odd dimensions, qualities, and Huffman modes
    let cases: &[(PixelFormat, u32, u32, &[&str])] = &[
        (
            PixelFormat::Yuvj420p,
            37,
            23,
            &["-q:v", "2", "-huffman", "optimal"],
        ),
        (
            PixelFormat::Yuvj420p,
            48,
            32,
            &["-q:v", "12", "-huffman", "default"],
        ),
        (
            PixelFormat::Yuvj422p,
            37,
            23,
            &["-q:v", "3", "-huffman", "optimal"],
        ),
        (
            PixelFormat::Yuvj444p,
            37,
            23,
            &["-q:v", "2", "-huffman", "optimal"],
        ),
        (
            PixelFormat::Yuv420p,
            32,
            24,
            &["-strict", "-1", "-q:v", "4"],
        ),
        (
            PixelFormat::Yuv422p,
            32,
            24,
            &["-strict", "-1", "-q:v", "4"],
        ),
        (
            PixelFormat::Yuv444p,
            32,
            24,
            &["-strict", "-1", "-q:v", "4"],
        ),
    ];

    for (idx, &(fmt, w, h, extra)) in cases.iter().enumerate() {
        let src = make_test_frame(fmt, w, h);
        let raw = frame_to_raw(&src);
        let ff_path = dir.join(format!("mjpeg_{idx}.jpg"));
        let ff_encoded = ffmpeg_encode_raw(&raw, w, h, fmt, "mjpeg", &ff_path, extra);
        // Exact bit-for-bit parity with FFmpeg's `simple` IDCT (`simple_idct_template.c`)!
        let ff_simple = ffmpeg_decode_to_raw_with_in_args(&ff_path, fmt, &["-idct", "simple"]);
        let our_decoded = decode_one(Box::new(MjpegDecoder::new()), CodecId::Mjpeg, ff_encoded);
        assert_eq!(
            our_decoded.format, fmt,
            "MJPEG format mismatch for case {idx}"
        );
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_simple,
            "MJPEG bit-exact decode mismatch vs -idct simple for case {idx} ({fmt} {w}x{h})"
        );
    }

    // 2. Lossless JPEG (SOF3) via `ljpeg` for both BGR24 (RCT) and YUVJ420P across predictors
    for (idx, &(fmt, pred)) in [
        (PixelFormat::Bgr24, "left"),
        (PixelFormat::Bgr24, "plane"),
        (PixelFormat::Bgr24, "median"),
        (PixelFormat::Yuvj420p, "left"),
        (PixelFormat::Yuvj420p, "median"),
    ]
    .iter()
    .enumerate()
    {
        let src = make_test_frame(fmt, 29, 19);
        let raw = frame_to_raw(&src);
        let ff_path = dir.join(format!("ljpeg_{idx}.jpg"));
        let ff_encoded = ffmpeg_encode_raw(&raw, 29, 19, fmt, "ljpeg", &ff_path, &["-pred", pred]);
        let ff_decoded = ffmpeg_decode_to_raw(&ff_path, fmt);
        let our_decoded = decode_one(Box::new(MjpegDecoder::new()), CodecId::Mjpeg, ff_encoded);
        assert_eq!(
            frame_to_raw(&our_decoded),
            ff_decoded,
            "Lossless JPEG decode mismatch for {fmt} pred={pred}"
        );
        assert_eq!(
            frame_to_raw(&our_decoded),
            raw,
            "Lossless JPEG not lossless for {fmt}"
        );
    }

    // 3. Concatenated multi-frame `jpeg_pipe` stream parsed via `split_mjpeg_frames`
    let mut pipe_bytes = Vec::new();
    let mut expected_frames = Vec::new();
    for k in 0..3u32 {
        let mut f = make_test_frame(PixelFormat::Yuvj420p, 32, 24);
        f.plane_mut(0)[0] = (k * 80) as u8;
        let raw = frame_to_raw(&f);
        let jp = dir.join(format!("pipe_{k}.jpg"));
        let jpg_bytes = ffmpeg_encode_raw(
            &raw,
            32,
            24,
            PixelFormat::Yuvj420p,
            "mjpeg",
            &jp,
            &["-q:v", "4"],
        );
        expected_frames.push(ffmpeg_decode_to_raw_with_in_args(
            &jp,
            PixelFormat::Yuvj420p,
            &["-idct", "simple"],
        ));
        pipe_bytes.extend_from_slice(&jpg_bytes);
    }
    let pipe_path = dir.join("concat.mjpg");
    fs::write(&pipe_path, &pipe_bytes).unwrap();
    let mut ictx =
        InputFormatContext::open(pipe_path.to_str().unwrap(), None, &DemuxOptions::default())
            .unwrap();
    assert_eq!(ictx.iformat.name, "mjpeg");
    ictx.find_stream_info().unwrap();
    assert_eq!(ictx.streams[0].codecpar.width, 32);
    assert_eq!(ictx.streams[0].codecpar.height, 24);
    assert_eq!(ictx.streams[0].codecpar.format, PixelFormat::Yuvj420p);

    let mut dec = MjpegDecoder::new();
    dec.init(&ictx.streams[0].codecpar).unwrap();
    let mut got = Vec::new();
    while let Ok(pkt) = ictx.read_frame() {
        dec.send_packet(Some(&pkt)).unwrap();
        got.push(frame_to_raw(&dec.receive_frame().unwrap()));
    }
    assert_eq!(got.len(), 3);
    assert_eq!(got, expected_frames);

    // Also verify single JPEG stream auto-probes as `jpeg_pipe`
    let single_pipe = dir.join("single.rawjpg");
    fs::write(&single_pipe, fs::read(dir.join("pipe_0.jpg")).unwrap()).unwrap();
    let sctx = InputFormatContext::open(
        single_pipe.to_str().unwrap(),
        None,
        &DemuxOptions::default(),
    )
    .unwrap();
    assert_eq!(sctx.iformat.name, "jpeg_pipe");

    // 4. Progressive (SOF2), Restart Intervals (DRI+RST), Grayscale, and RGB JPEGs via `cjpeg`
    let cjpeg = if Path::new("/opt/homebrew/bin/cjpeg").exists() {
        "/opt/homebrew/bin/cjpeg"
    } else {
        "cjpeg"
    };
    if Path::new(cjpeg).exists() {
        let rgb_src = make_test_frame(PixelFormat::Rgb24, 53, 37);
        let ppm_bytes = encode_one(
            Box::new(PnmEncoder::new(CodecId::Ppm)),
            CodecId::Ppm,
            &rgb_src,
        );
        let ppm_path = dir.join("cjpeg_in.ppm");
        fs::write(&ppm_path, &ppm_bytes).unwrap();

        let cjpeg_cases: &[(&str, &[&str], PixelFormat)] = &[
            (
                "prog_420",
                &["-progressive", "-quality", "85"],
                PixelFormat::Yuvj420p,
            ),
            (
                "prog_rst",
                &["-progressive", "-restart", "2", "-quality", "90"],
                PixelFormat::Yuvj420p,
            ),
            (
                "base_rst",
                &["-restart", "1", "-quality", "80"],
                PixelFormat::Yuvj420p,
            ),
            (
                "gray_prog",
                &["-grayscale", "-progressive"],
                PixelFormat::Gray8,
            ),
            ("rgb_base", &["-rgb", "-quality", "85"], PixelFormat::Gbrp),
            (
                "sample_422_prog",
                &["-sample", "2x1", "-progressive", "-quality", "85"],
                PixelFormat::Yuvj422p,
            ),
            (
                "sample_444_prog",
                &["-sample", "1x1", "-progressive", "-quality", "85"],
                PixelFormat::Yuvj444p,
            ),
        ];
        for &(tag, args, expected_fmt) in cjpeg_cases {
            let jpg_path = dir.join(format!("cjpeg_{tag}.jpg"));
            let out = Command::new(cjpeg)
                .args(args)
                .arg("-outfile")
                .arg(&jpg_path)
                .arg(&ppm_path)
                .output()
                .expect("failed to execute cjpeg");
            assert!(
                out.status.success(),
                "cjpeg {tag} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let jpg_bytes = fs::read(&jpg_path).unwrap();
            let ff_simple =
                ffmpeg_decode_to_raw_with_in_args(&jpg_path, expected_fmt, &["-idct", "simple"]);
            let our_decoded = decode_one(Box::new(MjpegDecoder::new()), CodecId::Mjpeg, jpg_bytes);
            assert_eq!(
                our_decoded.format, expected_fmt,
                "cjpeg {tag} pix_fmt mismatch"
            );
            assert_eq!(
                frame_to_raw(&our_decoded),
                ff_simple,
                "cjpeg {tag} bit-exact decode mismatch vs ffmpeg -idct simple"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn golden_cli_image_pipelines() {
    let dir = temp_dir("cli_img");
    let run_cli = |args: &[&str]| {
        let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        ffmpeg_rs::fftools::transcode::run(&owned)
            .unwrap_or_else(|e| panic!("CLI {:?} failed: {e}", args));
    };

    // 1. Generate a 4-frame Y4M via system ffmpeg -> transcode via CLI to `frame_%03d.png` (`-frames:v 3`)
    let y4m_path = dir.join("in.y4m");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=48x32:rate=10:duration=0.4",
        "-pix_fmt",
        "yuv420p",
        y4m_path.to_str().unwrap(),
    ]);
    let seq_pat = dir.join("frame_%03d.png");
    run_cli(&[
        "-y",
        "-v",
        "error",
        "-i",
        y4m_path.to_str().unwrap(),
        "-frames:v",
        "3",
        seq_pat.to_str().unwrap(),
    ]);
    assert!(dir.join("frame_001.png").exists());
    assert!(dir.join("frame_002.png").exists());
    assert!(dir.join("frame_003.png").exists());
    assert!(!dir.join("frame_004.png").exists());
    // Verify frame_001.png is valid PNG decoded by system ffmpeg and matches our own decode
    let ff_png_raw = ffmpeg_decode_to_raw(&dir.join("frame_001.png"), PixelFormat::Rgb24);
    assert_eq!(ff_png_raw.len(), 48 * 32 * 3);

    // 2. Transcode image2 sequence `frame_%03d.png` -> animated `out.gif` (auto pixel-format negotiation rgb24 -> rgb8)
    let gif_path = dir.join("out.gif");
    run_cli(&[
        "-y",
        "-v",
        "error",
        "-framerate",
        "10",
        "-start_number",
        "1",
        "-i",
        seq_pat.to_str().unwrap(),
        gif_path.to_str().unwrap(),
    ]);
    let gif_raw_out = dir.join("gif_dec.raw");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-i",
        gif_path.to_str().unwrap(),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        gif_raw_out.to_str().unwrap(),
    ]);
    assert_eq!(fs::read(&gif_raw_out).unwrap().len(), 3 * 48 * 32 * 3);

    // 3. JPEG (`yuvj420p`) -> BMP, QOI, and explicit `-c:v targa` via CLI with auto pixel-format negotiation
    let jpg_path = dir.join("in.jpg");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-i",
        dir.join("frame_001.png").to_str().unwrap(),
        "-q:v",
        "3",
        jpg_path.to_str().unwrap(),
    ]);
    let bmp_path = dir.join("from_jpg.bmp");
    let qoi_path = dir.join("from_jpg.qoi");
    let tga_path = dir.join("from_jpg.tga");
    run_cli(&[
        "-y",
        "-v",
        "error",
        "-i",
        jpg_path.to_str().unwrap(),
        bmp_path.to_str().unwrap(),
    ]);
    run_cli(&[
        "-y",
        "-v",
        "error",
        "-i",
        jpg_path.to_str().unwrap(),
        qoi_path.to_str().unwrap(),
    ]);
    run_cli(&[
        "-y",
        "-v",
        "error",
        "-i",
        jpg_path.to_str().unwrap(),
        "-c:v",
        "targa",
        tga_path.to_str().unwrap(),
    ]);
    let bmp_raw = ffmpeg_decode_to_raw(&bmp_path, PixelFormat::Rgb24);
    let qoi_raw = ffmpeg_decode_to_raw(&qoi_path, PixelFormat::Rgb24);
    let tga_raw = ffmpeg_decode_to_raw(&tga_path, PixelFormat::Rgb24);
    assert_eq!(bmp_raw.len(), 48 * 32 * 3);
    assert_eq!(
        bmp_raw, qoi_raw,
        "BMP and QOI CLI outputs from same JPEG should match"
    );
    assert_eq!(
        bmp_raw, tga_raw,
        "BMP and TGA CLI outputs from same JPEG should match"
    );

    // 4. Filtergraph `-vf vflip` on PPM -> PNG
    let ppm_path = dir.join("in.ppm");
    let src_rgb = make_test_frame(PixelFormat::Rgb24, 24, 16);
    fs::write(
        &ppm_path,
        encode_one(
            Box::new(PnmEncoder::new(CodecId::Ppm)),
            CodecId::Ppm,
            &src_rgb,
        ),
    )
    .unwrap();
    let flipped_png = dir.join("flipped.png");
    run_cli(&[
        "-y",
        "-v",
        "error",
        "-i",
        ppm_path.to_str().unwrap(),
        "-vf",
        "vflip",
        flipped_png.to_str().unwrap(),
    ]);
    let flipped_raw = ffmpeg_decode_to_raw(&flipped_png, PixelFormat::Rgb24);
    let orig_raw = frame_to_raw(&src_rgb);
    for y in 0..16 {
        assert_eq!(
            &flipped_raw[y * 24 * 3..(y + 1) * 24 * 3],
            &orig_raw[(15 - y) * 24 * 3..(16 - y) * 24 * 3],
            "CLI PPM -> -vf vflip -> PNG row {y} mismatch"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
