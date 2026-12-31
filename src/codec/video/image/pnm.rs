//! PNM family (`pbm`, `pgm`, `pgmyuv`, `ppm`, `pam`, `pfm`) decoders and
//! encoders — port of `FFmpeg/libavcodec/pnm.c`, `pnmdec.c`, `pnmenc.c`, and
//! `pamenc.c`.

use crate::{
    NOPTS,
    codec::{
        packet::{Packet, PacketFlags},
        params::{CodecId, CodecParameters},
        traits::{Decoder, Encoder},
    },
    fferror::{Error, Result},
    util::{
        color::ColorRange,
        frame::{Frame, PictureType},
        imgutils, pixdesc,
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

#[inline]
fn pnm_space(c: u8) -> bool {
    matches!(c, b' ' | b'\n' | b'\r' | b'\t')
}

struct PnmHeader {
    kind: u8, // 1..=7 or b'F', b'f'
    width: u32,
    height: u32,
    maxval: u32,
    pix_fmt: PixelFormat,
    color_range: ColorRange,
    scale: f32,
    little_endian: bool,
    data_offset: usize,
}

fn pnm_get_token<'a>(buf: &'a [u8], pos: &mut usize) -> &'a [u8] {
    let len = buf.len();
    // Skip whitespace and '#' comments.
    while *pos < len {
        let c = buf[*pos];
        *pos += 1;
        if c == b'#' {
            while *pos < len && buf[*pos - 1] != b'\n' {
                *pos += 1;
            }
        } else if !pnm_space(c) {
            let start = *pos - 1;
            while *pos < len && !pnm_space(buf[*pos]) {
                *pos += 1;
            }
            let end = *pos;
            // Consume the single delimiter byte just like C's `pnm_get`.
            if *pos < len {
                *pos += 1;
            }
            return &buf[start..end];
        }
    }
    &[]
}

fn parse_pnm_header(buf: &[u8], codec_id: CodecId) -> Result<PnmHeader> {
    if buf.len() < 3 || buf[0] != b'P' || !matches!(buf[1], b'1'..=b'7' | b'f' | b'F') {
        return Err(Error::InvalidData("invalid PNM header magic".into()));
    }

    let mut pos = 0usize;
    let magic = pnm_get_token(buf, &mut pos);
    if magic.len() < 2 || magic[0] != b'P' {
        return Err(Error::InvalidData("invalid PNM magic token".into()));
    }
    let m = magic[1];
    let kind = if m.is_ascii_digit() { m - b'0' } else { m };

    if m == b'7' {
        let mut w: i64 = -1;
        let mut h: i64 = -1;
        let mut maxval: i64 = -1;
        let mut depth: i64 = -1;
        let mut has_tupltype = false;

        loop {
            let tok = pnm_get_token(buf, &mut pos);
            if tok.is_empty() {
                return Err(Error::InvalidData("truncated PAM header".into()));
            }
            match tok {
                b"WIDTH" => {
                    let v = std::str::from_utf8(pnm_get_token(buf, &mut pos))
                        .ok()
                        .and_then(|s| s.parse::<i64>().ok())
                        .ok_or_else(|| Error::InvalidData("bad PAM WIDTH".into()))?;
                    w = v;
                }
                b"HEIGHT" => {
                    let v = std::str::from_utf8(pnm_get_token(buf, &mut pos))
                        .ok()
                        .and_then(|s| s.parse::<i64>().ok())
                        .ok_or_else(|| Error::InvalidData("bad PAM HEIGHT".into()))?;
                    h = v;
                }
                b"DEPTH" => {
                    let v = std::str::from_utf8(pnm_get_token(buf, &mut pos))
                        .ok()
                        .and_then(|s| s.parse::<i64>().ok())
                        .ok_or_else(|| Error::InvalidData("bad PAM DEPTH".into()))?;
                    depth = v;
                }
                b"MAXVAL" => {
                    let v = std::str::from_utf8(pnm_get_token(buf, &mut pos))
                        .ok()
                        .and_then(|s| s.parse::<i64>().ok())
                        .ok_or_else(|| Error::InvalidData("bad PAM MAXVAL".into()))?;
                    maxval = v;
                }
                b"TUPLTYPE" | b"TUPLETYPE" => {
                    let t = pnm_get_token(buf, &mut pos);
                    if !t.is_empty() {
                        has_tupltype = true;
                    }
                }
                b"ENDHDR" => break,
                _ => return Err(Error::InvalidData("unknown PAM header keyword".into())),
            }
        }
        if pos == 0 || !pnm_space(buf[pos - 1]) || pos >= buf.len() {
            return Err(Error::InvalidData("truncated PAM header delimiter".into()));
        }
        if w <= 0 || h <= 0 || maxval <= 0 || maxval > 65535 || depth <= 0 || !has_tupltype {
            return Err(Error::InvalidData("invalid PAM header values".into()));
        }
        let w = w as u32;
        let h = h as u32;
        imgutils::check_size(w, h)?;
        let pix_fmt = match depth {
            1 => {
                if maxval == 1 {
                    PixelFormat::Monoblack
                } else if maxval < 256 {
                    PixelFormat::Gray8
                } else {
                    PixelFormat::Gray16le
                }
            }
            2 => {
                if maxval < 256 {
                    PixelFormat::Ya8
                } else {
                    PixelFormat::Ya16le
                }
            }
            3 => {
                if maxval < 256 {
                    PixelFormat::Rgb24
                } else {
                    PixelFormat::Rgb48le
                }
            }
            4 => {
                if maxval < 256 {
                    PixelFormat::Rgba
                } else {
                    PixelFormat::Rgba64le
                }
            }
            _ => return Err(Error::InvalidData(format!("unsupported PAM depth {depth}"))),
        };
        return Ok(PnmHeader {
            kind: 7,
            width: w,
            height: h,
            maxval: maxval as u32,
            pix_fmt,
            color_range: ColorRange::Unspecified,
            scale: 1.0,
            little_endian: true,
            data_offset: pos,
        });
    }

    let mut color_range = ColorRange::Unspecified;
    let mut pix_fmt = match m {
        b'F' => PixelFormat::Gbrpf32le,
        b'f' => PixelFormat::Grayf32le,
        b'1' | b'4' => PixelFormat::Monowhite,
        b'2' | b'5' => {
            if codec_id == CodecId::Pgmyuv {
                color_range = ColorRange::Mpeg;
                PixelFormat::Yuv420p
            } else {
                PixelFormat::Gray8
            }
        }
        b'3' | b'6' => PixelFormat::Rgb24,
        _ => return Err(Error::InvalidData("unsupported PNM type".into())),
    };

    let w: u32 = std::str::from_utf8(pnm_get_token(buf, &mut pos))
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| Error::InvalidData("invalid PNM width".into()))?;
    let mut h: u32 = std::str::from_utf8(pnm_get_token(buf, &mut pos))
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| Error::InvalidData("invalid PNM height".into()))?;
    imgutils::check_size(w, h)?;
    if pos >= buf.len() {
        return Err(Error::InvalidData("truncated PNM header".into()));
    }

    let mut maxval = 1u32;
    let mut scale = 1.0f32;
    let mut little_endian = true;

    if matches!(pix_fmt, PixelFormat::Gbrpf32le | PixelFormat::Grayf32le) {
        let s_tok = std::str::from_utf8(pnm_get_token(buf, &mut pos))
            .map_err(|_| Error::InvalidData("invalid PFM scale".into()))?;
        let raw_scale: f32 = s_tok
            .parse()
            .map_err(|_| Error::InvalidData("invalid PFM scale".into()))?;
        if raw_scale == 0.0 || !raw_scale.is_finite() {
            return Err(Error::InvalidData("invalid PFM scale".into()));
        }
        little_endian = raw_scale < 0.0;
        scale = raw_scale.abs();
        maxval = u32::MAX;
    } else if !matches!(pix_fmt, PixelFormat::Monowhite | PixelFormat::Monoblack) {
        let mv: i64 = std::str::from_utf8(pnm_get_token(buf, &mut pos))
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(255);
        maxval = if mv <= 0 || mv > 65535 {
            255
        } else {
            mv as u32
        };
        if maxval >= 256 {
            pix_fmt = match pix_fmt {
                PixelFormat::Gray8 => PixelFormat::Gray16le,
                PixelFormat::Rgb24 => PixelFormat::Rgb48le,
                PixelFormat::Yuv420p => {
                    if maxval < 1024 {
                        PixelFormat::Yuv420p10le
                    } else {
                        PixelFormat::Yuv420p16le
                    }
                }
                _ => return Err(Error::InvalidData("unsupported PNM maxval format".into())),
            };
        }
    }

    if pos == 0 || !pnm_space(buf[pos - 1]) {
        return Err(Error::InvalidData(
            "missing whitespace after PNM header".into(),
        ));
    }

    let flags = pixdesc::descriptor(pix_fmt).flags;
    if flags.contains(pixdesc::PixFmtFlags::PLANAR) && pix_fmt != PixelFormat::Gbrpf32le {
        if (w & 1) != 0 || (h * 2) % 3 != 0 {
            return Err(Error::InvalidData("invalid PGMYUV dimensions".into()));
        }
        h = (h * 2) / 3;
    }

    Ok(PnmHeader {
        kind,
        width: w,
        height: h,
        maxval,
        pix_fmt,
        color_range,
        scale,
        little_endian,
        data_offset: pos,
    })
}

fn samplecpy(dst: &mut [u8], src: &[u8], maxval: u32) {
    if maxval <= 255 {
        dst.copy_from_slice(src);
    } else {
        for (d, s) in dst
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<2>().0)
        {
            let v = u16::from_be_bytes(*s);
            *d = v.to_ne_bytes();
        }
    }
}

/// PNM decoder supporting `pbm`, `pgm`, `pgmyuv`, `ppm`, `pam`, and `pfm`.
#[derive(Debug, Default)]
pub struct PnmDecoder {
    codec_id: CodecId,
    pending: Option<Frame>,
    eof: bool,
}

impl PnmDecoder {
    pub fn new(codec_id: CodecId) -> Self {
        Self {
            codec_id,
            pending: None,
            eof: false,
        }
    }
}

impl Decoder for PnmDecoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.codec_id != CodecId::None {
            self.codec_id = params.codec_id;
        }
        self.pending = None;
        self.eof = false;
        Ok(())
    }

    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        let Some(pkt) = pkt else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }
        let buf = &pkt.data;
        let hdr = parse_pnm_header(buf, self.codec_id)?;
        let w = hdr.width as usize;
        let h = hdr.height as usize;
        let mut src = &buf[hdr.data_offset..];

        let mut frame = Frame::alloc(hdr.pix_fmt, hdr.width, hdr.height)?;
        frame.pict_type = PictureType::I;
        frame.color_range = hdr.color_range;
        frame.copy_packet_props(pkt);

        match hdr.pix_fmt {
            PixelFormat::Rgba64le
            | PixelFormat::Rgb48le
            | PixelFormat::Rgba
            | PixelFormat::Rgb24
            | PixelFormat::Gray8
            | PixelFormat::Ya8
            | PixelFormat::Gray16le
            | PixelFormat::Ya16le
            | PixelFormat::Monowhite
            | PixelFormat::Monoblack => {
                let (row_bytes, components, sample_bits, upgrade, is_mono) = match hdr.pix_fmt {
                    PixelFormat::Rgba64le => (
                        w * 8,
                        4usize,
                        16u32,
                        if hdr.maxval < 65535 { 2 } else { 0 },
                        false,
                    ),
                    PixelFormat::Rgb48le => {
                        (w * 6, 3, 16, if hdr.maxval < 65535 { 2 } else { 0 }, false)
                    }
                    PixelFormat::Rgba => (w * 4, 4, 8, 0, false),
                    PixelFormat::Rgb24 => {
                        (w * 3, 3, 8, if hdr.maxval < 255 { 1 } else { 0 }, false)
                    }
                    PixelFormat::Gray8 => (w, 1, 8, if hdr.maxval < 255 { 1 } else { 0 }, false),
                    PixelFormat::Ya8 => (w * 2, 2, 8, 0, false),
                    PixelFormat::Gray16le => {
                        (w * 2, 1, 16, if hdr.maxval < 65535 { 2 } else { 0 }, false)
                    }
                    PixelFormat::Ya16le => {
                        (w * 4, 2, 16, if hdr.maxval < 65535 { 2 } else { 0 }, false)
                    }
                    PixelFormat::Monowhite | PixelFormat::Monoblack => {
                        (w.div_ceil(8), 1, 1, 0, true)
                    }
                    _ => unreachable!(),
                };
                if row_bytes * h > src.len() {
                    return Err(Error::InvalidData("PNM payload too small".into()));
                }
                let ls = frame.linesize(0);
                let dst = frame.plane_mut(0);

                if hdr.kind < 4 || (is_mono && hdr.kind == 7) {
                    let mut p = 0usize;
                    let max_out = (1u64 << sample_bits) - 1;
                    let mv = hdr.maxval as u64;
                    for y in 0..h {
                        let row = &mut dst[y * ls..y * ls + ls];
                        if is_mono {
                            row.fill(0);
                        }
                        for j in 0..w * components {
                            if hdr.kind < 4 {
                                while p < src.len() && !src[p].is_ascii_digit() {
                                    p += 1;
                                }
                            }
                            if p >= src.len() {
                                return Err(Error::InvalidData("truncated ASCII PNM".into()));
                            }
                            let v: u64 = if is_mono {
                                let b = src[p] & 1;
                                p += 1;
                                b as u64
                            } else {
                                let mut acc = 0u64;
                                for _ in 0..6 {
                                    if p >= src.len() {
                                        break;
                                    }
                                    let b = src[p];
                                    p += 1;
                                    if !b.is_ascii_digit() {
                                        break;
                                    }
                                    acc = acc * 10 + (b - b'0') as u64;
                                }
                                if acc > mv {
                                    return Err(Error::InvalidData(
                                        "PNM value exceeds maxval".into(),
                                    ));
                                }
                                acc
                            };
                            let scaled = (max_out * v + (mv >> 1)) / mv;
                            match sample_bits {
                                1 => {
                                    if scaled != 0 {
                                        row[j >> 3] |= 0x80 >> (j & 7);
                                    }
                                }
                                8 => row[j] = scaled as u8,
                                16 => row[2 * j..2 * j + 2]
                                    .copy_from_slice(&(scaled as u16).to_ne_bytes()),
                                _ => unreachable!(),
                            }
                        }
                    }
                } else {
                    for y in 0..h {
                        let row = &mut dst[y * ls..y * ls + row_bytes];
                        let srow = &src[y * row_bytes..(y + 1) * row_bytes];
                        match upgrade {
                            0 => samplecpy(row, srow, hdr.maxval),
                            1 => {
                                let f = (255 * 128 + hdr.maxval / 2) / hdr.maxval;
                                for j in 0..row_bytes {
                                    row[j] = ((srow[j] as u32 * f + 64) >> 7) as u8;
                                }
                            }
                            2 => {
                                let f = (65535 * 32768 + hdr.maxval / 2) / hdr.maxval;
                                for j in 0..row_bytes / 2 {
                                    let v =
                                        u16::from_be_bytes([srow[2 * j], srow[2 * j + 1]]) as u32;
                                    let out = ((v * f + 16384) >> 15) as u16;
                                    row[2 * j..2 * j + 2].copy_from_slice(&out.to_ne_bytes());
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            PixelFormat::Yuv420p | PixelFormat::Yuv420p10le => {
                let n = if hdr.maxval >= 256 { w * 2 } else { w };
                if n * h * 3 / 2 > src.len() {
                    return Err(Error::InvalidData("PGMYUV payload too small".into()));
                }
                let ls0 = frame.linesize(0);
                {
                    let y_plane = frame.plane_mut(0);
                    for y in 0..h {
                        samplecpy(&mut y_plane[y * ls0..y * ls0 + n], &src[..n], hdr.maxval);
                        src = &src[n..];
                    }
                }
                let cn = n >> 1;
                let ch = h >> 1;
                let ls1 = frame.linesize(1);
                let ls2 = frame.linesize(2);
                for y in 0..ch {
                    samplecpy(
                        &mut frame.plane_mut(1)[y * ls1..y * ls1 + cn],
                        &src[..cn],
                        hdr.maxval,
                    );
                    src = &src[cn..];
                    samplecpy(
                        &mut frame.plane_mut(2)[y * ls2..y * ls2 + cn],
                        &src[..cn],
                        hdr.maxval,
                    );
                    src = &src[cn..];
                }
            }
            PixelFormat::Yuv420p16le => {
                let f = (65535 * 32768 + hdr.maxval / 2) / hdr.maxval;
                let n = w * 2;
                if n * h * 3 / 2 > src.len() {
                    return Err(Error::InvalidData("PGMYUV16 payload too small".into()));
                }
                let scale16 = |dst_row: &mut [u8], srow: &[u8]| {
                    for j in 0..srow.len() / 2 {
                        let v = u16::from_be_bytes([srow[2 * j], srow[2 * j + 1]]) as u32;
                        let out = ((v * f + 16384) >> 15) as u16;
                        dst_row[2 * j..2 * j + 2].copy_from_slice(&out.to_ne_bytes());
                    }
                };
                let ls0 = frame.linesize(0);
                for y in 0..h {
                    scale16(&mut frame.plane_mut(0)[y * ls0..y * ls0 + n], &src[..n]);
                    src = &src[n..];
                }
                let cn = n >> 1;
                let ch = h >> 1;
                let ls1 = frame.linesize(1);
                let ls2 = frame.linesize(2);
                for y in 0..ch {
                    scale16(&mut frame.plane_mut(1)[y * ls1..y * ls1 + cn], &src[..cn]);
                    src = &src[cn..];
                    scale16(&mut frame.plane_mut(2)[y * ls2..y * ls2 + cn], &src[..cn]);
                    src = &src[cn..];
                }
            }
            PixelFormat::Gbrpf32le => {
                if w * h * 12 > src.len() {
                    return Err(Error::InvalidData("PFM RGB payload too small".into()));
                }
                let inv_scale = 1.0f32 / hdr.scale;
                let ls0 = frame.linesize(0);
                let ls1 = frame.linesize(1);
                let ls2 = frame.linesize(2);
                // PFM is stored bottom-to-top; store top-to-bottom in Frame.
                for i in 0..h {
                    let dst_y = h - 1 - i;
                    for j in 0..w {
                        let read_f32 = |b: &[u8]| -> f32 {
                            let bits = if hdr.little_endian {
                                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                            } else {
                                u32::from_be_bytes([b[0], b[1], b[2], b[3]])
                            };
                            f32::from_bits(bits) * inv_scale
                        };
                        let r = read_f32(&src[0..4]);
                        let g = read_f32(&src[4..8]);
                        let b = read_f32(&src[8..12]);
                        src = &src[12..];
                        frame.plane_mut(2)[dst_y * ls2 + j * 4..dst_y * ls2 + j * 4 + 4]
                            .copy_from_slice(&r.to_ne_bytes());
                        frame.plane_mut(0)[dst_y * ls0 + j * 4..dst_y * ls0 + j * 4 + 4]
                            .copy_from_slice(&g.to_ne_bytes());
                        frame.plane_mut(1)[dst_y * ls1 + j * 4..dst_y * ls1 + j * 4 + 4]
                            .copy_from_slice(&b.to_ne_bytes());
                    }
                }
            }
            PixelFormat::Grayf32le => {
                if w * h * 4 > src.len() {
                    return Err(Error::InvalidData("PFM gray payload too small".into()));
                }
                let inv_scale = 1.0f32 / hdr.scale;
                let ls0 = frame.linesize(0);
                let plane = frame.plane_mut(0);
                for i in 0..h {
                    let dst_y = h - 1 - i;
                    for j in 0..w {
                        let bits = if hdr.little_endian {
                            u32::from_le_bytes([src[0], src[1], src[2], src[3]])
                        } else {
                            u32::from_be_bytes([src[0], src[1], src[2], src[3]])
                        };
                        src = &src[4..];
                        let val = f32::from_bits(bits) * inv_scale;
                        plane[dst_y * ls0 + j * 4..dst_y * ls0 + j * 4 + 4]
                            .copy_from_slice(&val.to_ne_bytes());
                    }
                }
            }
            _ => return Err(Error::InvalidData("unsupported PNM pixel format".into())),
        }

        self.pending = Some(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.pending.take() {
            Some(f) => Ok(f),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}

/// PNM/PAM/PFM encoder (`pnmenc.c` + `pamenc.c`).
#[derive(Debug, Default)]
pub struct PnmEncoder {
    codec_id: CodecId,
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl PnmEncoder {
    pub fn new(codec_id: CodecId) -> Self {
        Self {
            codec_id,
            time_base: Rational::new(1, 25),
            pending: None,
            eof: false,
        }
    }
}

impl Encoder for PnmEncoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.codec_id != CodecId::None {
            self.codec_id = params.codec_id;
        }
        self.time_base = if params.framerate.num > 0 {
            params.framerate.inv()
        } else {
            Rational::new(1, 25)
        };
        self.pending = None;
        self.eof = false;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        let Some(frame) = frame else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }

        let w = frame.width as usize;
        let h = frame.height as usize;
        let mut out = Vec::new();

        if self.codec_id == CodecId::Pam {
            let (n, depth, maxval, tuple_type) = match frame.format {
                PixelFormat::Monoblack => (w, 1, 1, "BLACKANDWHITE"),
                PixelFormat::Gray8 => (w, 1, 255, "GRAYSCALE"),
                PixelFormat::Gray16be => (w * 2, 1, 65535, "GRAYSCALE"),
                PixelFormat::Ya8 => (w * 2, 2, 255, "GRAYSCALE_ALPHA"),
                PixelFormat::Ya16be => (w * 4, 2, 65535, "GRAYSCALE_ALPHA"),
                PixelFormat::Rgb24 => (w * 3, 3, 255, "RGB"),
                PixelFormat::Rgba => (w * 4, 4, 255, "RGB_ALPHA"),
                PixelFormat::Rgb48be => (w * 6, 3, 65535, "RGB"),
                PixelFormat::Rgba64be => (w * 8, 4, 65535, "RGB_ALPHA"),
                other => {
                    return Err(Error::Unsupported(format!(
                        "PAM encoder does not support pixel format '{}'",
                        other.name()
                    )));
                }
            };
            let hdr = format!(
                "P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH {depth}\nMAXVAL {maxval}\nTUPLTYPE {tuple_type}\nENDHDR\n"
            );
            out.reserve(hdr.len() + n * h);
            out.extend_from_slice(hdr.as_bytes());
            let ls = frame.linesize(0);
            let plane = frame.plane(0);
            if frame.format == PixelFormat::Monoblack {
                for y in 0..h {
                    let row = &plane[y * ls..y * ls + ls];
                    for x in 0..w {
                        out.push((row[x >> 3] >> (7 - (x & 7))) & 1);
                    }
                }
            } else {
                for y in 0..h {
                    out.extend_from_slice(&plane[y * ls..y * ls + n]);
                }
            }
        } else {
            let (c, n, h1) = match frame.format {
                PixelFormat::Monowhite => ('4', w.div_ceil(8), h),
                PixelFormat::Gray8 => ('5', w, h),
                PixelFormat::Gray16be => ('5', w * 2, h),
                PixelFormat::Rgb24 => ('6', w * 3, h),
                PixelFormat::Rgb48be => ('6', w * 6, h),
                PixelFormat::Yuv420p => {
                    if (w & 1) != 0 || (h & 1) != 0 {
                        return Err(Error::InvalidArgument(
                            "pgmyuv needs even width and height".into(),
                        ));
                    }
                    ('5', w, (h * 3) / 2)
                }
                PixelFormat::Yuv420p16be => {
                    if (w & 1) != 0 || (h & 1) != 0 {
                        return Err(Error::InvalidArgument(
                            "pgmyuv needs even width and height".into(),
                        ));
                    }
                    ('5', w * 2, (h * 3) / 2)
                }
                PixelFormat::Gbrpf32le | PixelFormat::Gbrpf32be => ('F', w * 4, h),
                PixelFormat::Grayf32le | PixelFormat::Grayf32be => ('f', w * 4, h),
                other => {
                    return Err(Error::Unsupported(format!(
                        "PNM encoder does not support pixel format '{}'",
                        other.name()
                    )));
                }
            };

            out.extend_from_slice(format!("P{c}\n{w} {h1}\n").as_bytes());
            match frame.format {
                PixelFormat::Gbrpf32le | PixelFormat::Grayf32le => {
                    out.extend_from_slice(format!("{:.6}\n", -1.0f32).as_bytes());
                }
                PixelFormat::Gbrpf32be | PixelFormat::Grayf32be => {
                    out.extend_from_slice(format!("{:.6}\n", 1.0f32).as_bytes());
                }
                PixelFormat::Monowhite => {}
                fmt => {
                    let maxdepth = (1u32 << pixdesc::descriptor(fmt).comp[0].depth) - 1;
                    out.extend_from_slice(format!("{maxdepth}\n").as_bytes());
                }
            }

            match frame.format {
                PixelFormat::Gbrpf32le | PixelFormat::Gbrpf32be => {
                    let g_plane = frame.plane(0);
                    let b_plane = frame.plane(1);
                    let r_plane = frame.plane(2);
                    let ls0 = frame.linesize(0);
                    let ls1 = frame.linesize(1);
                    let ls2 = frame.linesize(2);
                    for y in (0..h).rev() {
                        for x in 0..w {
                            out.extend_from_slice(&r_plane[y * ls2 + x * 4..y * ls2 + x * 4 + 4]);
                            out.extend_from_slice(&g_plane[y * ls0 + x * 4..y * ls0 + x * 4 + 4]);
                            out.extend_from_slice(&b_plane[y * ls1 + x * 4..y * ls1 + x * 4 + 4]);
                        }
                    }
                }
                PixelFormat::Grayf32le | PixelFormat::Grayf32be => {
                    let plane = frame.plane(0);
                    let ls0 = frame.linesize(0);
                    for y in (0..h).rev() {
                        out.extend_from_slice(&plane[y * ls0..y * ls0 + w * 4]);
                    }
                }
                _ => {
                    let ls0 = frame.linesize(0);
                    let p0 = frame.plane(0);
                    for y in 0..h {
                        out.extend_from_slice(&p0[y * ls0..y * ls0 + n]);
                    }
                    if matches!(
                        frame.format,
                        PixelFormat::Yuv420p | PixelFormat::Yuv420p16be
                    ) {
                        let ch = h >> 1;
                        let cn = n >> 1;
                        let ls1 = frame.linesize(1);
                        let ls2 = frame.linesize(2);
                        let p1 = frame.plane(1);
                        let p2 = frame.plane(2);
                        for y in 0..ch {
                            out.extend_from_slice(&p1[y * ls1..y * ls1 + cn]);
                            out.extend_from_slice(&p2[y * ls2..y * ls2 + cn]);
                        }
                    }
                }
            }
        }

        let mut pkt = Packet::from_vec(out);
        pkt.pts = frame.pts;
        pkt.dts = frame.pts;
        pkt.duration = if frame.duration > 0 {
            frame.duration
        } else {
            1
        };
        pkt.time_base = if frame.time_base.num > 0 {
            frame.time_base
        } else {
            self.time_base
        };
        if pkt.pts == NOPTS {
            pkt.pts = 0;
            pkt.dts = 0;
        }
        pkt.flags = PacketFlags::KEY;
        self.pending = Some(pkt);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.pending.take() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}
