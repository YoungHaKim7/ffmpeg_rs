//! `image2` / `image2pipe` / `*_pipe` image sequence demuxers & muxers — port
//! of `FFmpeg/libavformat/img2.{h,c}`, `img2dec.c`, `img2enc.c`, and
//! `utils.c` (`av_get_frame_filename*` / `av_filename_number_test`).

use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

use crate::{
    NOPTS,
    codec::{
        packet::{Packet, PacketFlags},
        params::{CodecId, MediaType},
    },
    fferror::{Error, Result},
    util::{pixdesc, pixfmt::PixelFormat, rational::Rational},
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
    mux::Muxer,
};

/// `AVPROBE_SCORE_EXTENSION`.
const PROBE_SCORE_EXTENSION: u32 = 50;
/// `AVPROBE_SCORE_RETRY` (`AVPROBE_SCORE_MAX / 4`).
const PROBE_SCORE_RETRY: u32 = PROBE_SCORE_MAX / 4;

/// `AV_FRAME_FILENAME_FLAGS_MULTIPLE` (`avformat.h`): allow multiple `%d`
/// placeholders in a pattern.
pub const AV_FRAME_FILENAME_FLAGS_MULTIPLE: u32 = 1;

/// `av_get_frame_filename2` / `ff_bprint_get_frame_filename` (`utils.c:289-344`).
///
/// Expands a printf-style `%[0][N]d` sequence pattern with `number`, handling
/// `%%` literal percents and negative numbers (which increment the width by 1
/// for the minus sign, matching C's `%0*lld`).
pub fn get_frame_filename2(path: &str, number: i64, flags: u32) -> Result<String> {
    let bytes = path.as_bytes();
    let mut i = 0usize;
    let mut out = String::with_capacity(path.len() + 16);
    let mut percentd_found = false;

    while i < bytes.len() {
        let mut c = bytes[i];
        i += 1;
        if c == b'%' {
            let mut nd: usize;
            loop {
                nd = 0;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    if nd >= (i32::MAX as usize) / 10 - 255 {
                        return Err(Error::InvalidArgument(
                            "invalid frame filename pattern".into(),
                        ));
                    }
                    nd = nd * 10 + (bytes[i] - b'0') as usize;
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err(Error::InvalidArgument("unterminated '%' in pattern".into()));
                }
                c = bytes[i];
                i += 1;
                if !c.is_ascii_digit() {
                    break;
                }
            }
            match c {
                b'%' => out.push('%'),
                b'd' => {
                    if (flags & AV_FRAME_FILENAME_FLAGS_MULTIPLE) == 0 && percentd_found {
                        return Err(Error::InvalidArgument(
                            "multiple %d placeholders without AV_FRAME_FILENAME_FLAGS_MULTIPLE"
                                .into(),
                        ));
                    }
                    percentd_found = true;
                    if number < 0 {
                        nd += 1;
                    }
                    if nd > 0 {
                        out.push_str(&format!("{number:0width$}", width = nd));
                    } else {
                        out.push_str(&number.to_string());
                    }
                }
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "invalid format specifier '%{}' in frame filename",
                        c as char
                    )));
                }
            }
        } else {
            out.push(c as char);
        }
    }

    if !percentd_found {
        return Err(Error::InvalidArgument(
            "no %d pattern in frame filename".into(),
        ));
    }
    Ok(out)
}

/// `av_get_frame_filename` (`utils.c:356`).
pub fn get_frame_filename(path: &str, number: i64) -> Result<String> {
    get_frame_filename2(path, number, 0)
}

/// `av_filename_number_test` (`utils.c:121`): true iff `filename` is a valid
/// numbered sequence pattern (`%d`, `%03d`, etc.).
pub fn filename_number_test(filename: &str) -> bool {
    get_frame_filename2(filename, 1, 0).is_ok()
}

/// `ff_img_tags[]` (`img2.c:26-102`) — extension → `CodecId` table.
pub const IMG_TAGS: &[(CodecId, &str)] = &[
    (CodecId::Mjpeg, "jpeg"),
    (CodecId::Mjpeg, "jpg"),
    (CodecId::Mjpeg, "jps"),
    (CodecId::Mjpeg, "mpo"),
    (CodecId::Mjpeg, "ljpg"),
    (CodecId::Png, "png"),
    (CodecId::Png, "pns"),
    (CodecId::Ppm, "ppm"),
    (CodecId::Ppm, "pnm"),
    (CodecId::Pgm, "pgm"),
    (CodecId::Pgmyuv, "pgmyuv"),
    (CodecId::Pbm, "pbm"),
    (CodecId::Pam, "pam"),
    (CodecId::Pfm, "pfm"),
    (CodecId::Mpeg1video, "mpg1-img"),
    (CodecId::Mpeg2video, "mpg2-img"),
    (CodecId::Rawvideo, "y"),
    (CodecId::Rawvideo, "raw"),
    (CodecId::Bmp, "bmp"),
    (CodecId::Targa, "tga"),
    (CodecId::Sgi, "sgi"),
    (CodecId::Pcx, "pcx"),
    (CodecId::Sunrast, "sun"),
    (CodecId::Sunrast, "ras"),
    (CodecId::Sunrast, "rs"),
    (CodecId::Sunrast, "im1"),
    (CodecId::Sunrast, "im8"),
    (CodecId::Sunrast, "im24"),
    (CodecId::Sunrast, "im32"),
    (CodecId::Sunrast, "sunras"),
    (CodecId::Xpm, "xpm"),
    (CodecId::Xwd, "xwd"),
    (CodecId::Qoi, "qoi"),
    (CodecId::Gif, "gif"),
];

/// `ff_guess_image2_codec` (`img2.c:127`).
pub fn guess_image2_codec(filename: &str) -> CodecId {
    let Some(ext) = filename.rsplit('.').next() else {
        return CodecId::None;
    };
    if filename.len() == ext.len() {
        return CodecId::None;
    }
    for &(id, tag) in IMG_TAGS {
        if ext.eq_ignore_ascii_case(tag) {
            return id;
        }
    }
    CodecId::None
}

/// Extensions handled by `image2` muxer (`img2enc.c:402-406`).
pub const IMAGE2_MUX_EXTENSIONS: &[&str] = &[
    "bmp", "jpeg", "jpg", "pam", "pbm", "pcx", "pfm", "pgm", "pgmyuv", "png", "ppm", "sgi", "tga",
    "xwd", "sun", "ras", "rs", "im1", "im8", "im24", "im32", "sunras", "qoi", "y",
];

// ===========================================================================
// Probe functions — literal ports from `FFmpeg/libavformat/img2dec.c`
// ===========================================================================

#[inline]
fn rb16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}
#[inline]
fn rl16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn rb32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn rl32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline]
fn rb64(b: &[u8], off: usize) -> u64 {
    u64::from_be_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// `bmp_probe` (`img2dec.c:663`).
pub fn bmp_probe(b: &[u8]) -> u32 {
    if b.len() < 18 || rb16(b, 0) != 0x424D {
        return 0;
    }
    let ihsize = rl32(b, 14);
    if !(12..=255).contains(&ihsize) {
        return 0;
    }
    if rl32(b, 6) == 0 {
        PROBE_SCORE_EXTENSION + 1
    } else {
        PROBE_SCORE_EXTENSION / 4
    }
}

/// `jpeg_probe` (`img2dec.c:731`).
pub fn jpeg_probe(b: &[u8]) -> u32 {
    const SOI: u8 = 0xD8;
    const EOI: u8 = 0xD9;
    const SOS: u8 = 0xDA;
    const DQT: u8 = 0xDB;
    const SOF0: u8 = 0xC0;
    const SOF1: u8 = 0xC1;
    const SOF2: u8 = 0xC2;
    const SOF3: u8 = 0xC3;
    const SOF5: u8 = 0xC5;
    const SOF6: u8 = 0xC6;
    const SOF7: u8 = 0xC7;
    const TEM: u8 = 0x01;
    const JPG: u8 = 0xC8;
    const APP0: u8 = 0xE0;
    const APP1: u8 = 0xE1;
    const APP15: u8 = 0xEF;
    const COM: u8 = 0xFE;

    if b.len() < 4 || rb16(b, 0) != 0xFFD8 || rb32(b, 0) == 0xFFD8_FFF7 {
        return 0;
    }
    let rest = &b[2..];
    let mut state = SOI;
    let mut got_header = 0u32;
    let mut i = 0usize;
    while i + 1 < rest.len() {
        if rest[i] != 0xFF {
            i += 1;
            continue;
        }
        let c = rest[i + 1];
        match c {
            SOI => return 0,
            SOF0 | SOF1 | SOF2 | SOF3 | SOF5 | SOF6 | SOF7 => {
                if i + 4 > rest.len() {
                    break;
                }
                let len = rb16(rest, i + 2) as usize;
                i += len + 2;
                if state != SOI {
                    return 0;
                }
                state = SOF0;
            }
            SOS => {
                if i + 4 > rest.len() {
                    break;
                }
                let len = rb16(rest, i + 2) as usize;
                i += len + 2;
                if state != SOF0 && state != SOS {
                    return 0;
                }
                state = SOS;
            }
            EOI => {
                if state != SOS {
                    return 0;
                }
                state = EOI;
                i += 2;
            }
            APP0..=APP15 | DQT | COM | 0xC4 => {
                if i + 4 > rest.len() {
                    break;
                }
                if c == APP0 && i + 8 <= rest.len() && &rest[i + 4..i + 8] == b"JFIF" {
                    got_header = 1;
                }
                if c == APP1 && i + 8 <= rest.len() && &rest[i + 4..i + 8] == b"Exif" {
                    got_header = 1;
                }
                let len = rb16(rest, i + 2) as usize;
                i += len + 2;
            }
            _ => {
                if (c > TEM && c < SOF0) || c == JPG {
                    return 0;
                }
                i += 1;
            }
        }
    }
    if state == EOI {
        PROBE_SCORE_EXTENSION + 1
    } else if state == SOS {
        PROBE_SCORE_EXTENSION / 2 + got_header
    } else {
        PROBE_SCORE_EXTENSION / 8 + 1
    }
}

/// `mjpeg_probe` (`libavformat/rawdec.c:162`) — raw concatenated MJPEG video probe.
pub fn mjpeg_probe(b: &[u8]) -> u32 {
    let mut state: i32 = -1;
    let mut nb_invalid: usize = 0;
    let mut nb_frames: usize = 0;

    let mut i = 0usize;
    while i + 1 < b.len() {
        if b[i] != 0xFF {
            i += 1;
            continue;
        }
        let c = b[i + 1];
        match c {
            0xD8 => state = 0xD8,
            0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xF7 => {
                if state == 0xD8 {
                    state = 0xC0;
                } else {
                    nb_invalid += 1;
                }
            }
            0xDA => {
                if state == 0xC0 {
                    state = 0xDA;
                } else {
                    nb_invalid += 1;
                }
            }
            0xD9 => {
                if state == 0xDA {
                    state = 0xD9;
                    nb_frames += 1;
                } else {
                    nb_invalid += 1;
                }
            }
            _ => {
                if (0x02..=0xBF).contains(&c) || c == 0xC8 {
                    nb_invalid += 1;
                }
            }
        }
        i += 1;
    }

    if nb_invalid * 4 + 1 < nb_frames {
        const CT_JPEG: &[u8] = b"\r\nContent-Type: image/jpeg\r\n";
        let limit = b.len().saturating_sub(CT_JPEG.len()).min(100);
        for j in 0..limit {
            if &b[j..j + CT_JPEG.len()] == CT_JPEG {
                return PROBE_SCORE_EXTENSION;
            }
        }
        if nb_invalid == 0 && nb_frames > 2 {
            return PROBE_SCORE_EXTENSION / 2;
        }
        return PROBE_SCORE_EXTENSION / 4;
    }
    if nb_invalid == 0 && nb_frames > 0 {
        return PROBE_SCORE_EXTENSION / 4;
    }
    0
}

/// `pcx_probe` (`img2dec.c:838`).
pub fn pcx_probe(b: &[u8]) -> u32 {
    if b.len() < 128
        || b[0] != 10
        || b[1] > 5
        || b[2] > 1
        || b[3].count_ones() != 1
        || b[3] > 8
        || rl16(b, 4) > rl16(b, 8)
        || rl16(b, 6) > rl16(b, 10)
        || b[64] != 0
    {
        return 0;
    }
    for &byte in &b[74..128] {
        if byte != 0 {
            return PROBE_SCORE_EXTENSION / 4;
        }
    }
    PROBE_SCORE_EXTENSION + 1
}

/// `png_probe` (`img2dec.c:882`).
pub fn png_probe(b: &[u8]) -> u32 {
    const PNGSIG: u64 = 0x8950_4E47_0D0A_1A0A;
    if b.len() < 8 || rb64(b, 0) != PNGSIG {
        return 0;
    }
    let size = b.len();
    let mut pos = 8usize;
    while size - pos >= 12 {
        let len = rb32(b, pos) as usize;
        let tag = &b[pos + 4..pos + 8];
        if len > size - pos - 12 {
            break;
        }
        pos += 12 + len;
        if tag == b"IEND" {
            let n = (size - pos).min(8);
            if n > 0 && b[pos..pos + n] != PNGSIG.to_be_bytes()[..n] {
                return PROBE_SCORE_RETRY;
            }
            pos += n;
        }
    }
    PROBE_SCORE_MAX - 1
}

/// `sgi_probe` (`img2dec.c:942`).
pub fn sgi_probe(b: &[u8]) -> u32 {
    if b.len() < 6 {
        return 0;
    }
    if rb16(b, 0) == 474
        && (b[2] & !1) == 0
        && (b[3] & !3) == 0
        && b[3] != 0
        && (rb16(b, 4) & !7) == 0
        && rb16(b, 4) != 0
    {
        PROBE_SCORE_EXTENSION + 1
    } else {
        0
    }
}

/// `sunrast_probe` (`img2dec.c:954`).
pub fn sunrast_probe(b: &[u8]) -> u32 {
    if b.len() >= 4 && rb32(b, 0) == 0x59A6_6A95 {
        PROBE_SCORE_EXTENSION + 1
    } else {
        0
    }
}

fn pnm_probe_body(b: &[u8]) -> u32 {
    if b.len() < 4 {
        return 0;
    }
    let mut i = 2usize;
    while i < b.len() && b[i] == b'\r' {
        i += 1;
    }
    if i + 1 < b.len()
        && (b[i] == b'\n' || b[i] == b' ' || b[i] == b'\t')
        && (b[i + 1] == b'#'
            || b[i + 1].is_ascii_digit()
            || (b[1] == b'7' && b[i + 1].is_ascii_uppercase()))
    {
        PROBE_SCORE_EXTENSION + 2
    } else {
        0
    }
}

pub fn pbm_probe(b: &[u8]) -> u32 {
    if b.len() >= 4 && b[0] == b'P' && (b[1] == b'1' || b[1] == b'4') {
        pnm_probe_body(b)
    } else {
        0
    }
}

pub fn pgm_probe(b: &[u8]) -> u32 {
    if b.len() >= 4 && b[0] == b'P' && (b[1] == b'2' || b[1] == b'5') {
        pnm_probe_body(b)
    } else {
        0
    }
}

pub fn ppm_probe(b: &[u8]) -> u32 {
    if b.len() >= 4 && b[0] == b'P' && (b[1] == b'3' || b[1] == b'6') {
        pnm_probe_body(b)
    } else {
        0
    }
}

pub fn pam_probe(b: &[u8]) -> u32 {
    if b.len() >= 4 && b[0] == b'P' && b[1] == b'7' {
        pnm_probe_body(b)
    } else {
        0
    }
}

pub fn pfm_probe(b: &[u8]) -> u32 {
    if b.len() >= 4 && b[0] == b'P' && (b[1] == b'F' || b[1] == b'f') {
        pnm_probe_body(b)
    } else {
        0
    }
}

/// `xpm_probe` (`img2dec.c:1098`).
pub fn xpm_probe(b: &[u8]) -> u32 {
    if b.len() >= 9 && &b[0..9] == b"/* XPM */" {
        PROBE_SCORE_MAX - 1
    } else {
        0
    }
}

/// `xwd_probe` (`img2dec.c:1107`).
pub fn xwd_probe(b: &[u8]) -> u32 {
    const XWD_HEADER_SIZE: u32 = 100;
    const XWD_VERSION: u32 = 7;
    const XWD_Z_PIXMAP: u32 = 2;

    if b.len() < XWD_HEADER_SIZE as usize {
        return 0;
    }
    let header_size = rb32(b, 0);
    let version = rb32(b, 4);
    let format = rb32(b, 8);
    let depth = rb32(b, 12);
    let width = rb32(b, 16);
    let height = rb32(b, 20);
    let byteorder = rb32(b, 28);
    let bunit = rb32(b, 32);
    let bitorder = rb32(b, 36);
    let bpad = rb32(b, 40);
    let bpp = rb32(b, 44);
    let lsize = rb32(b, 48);
    let colours = rb32(b, 68);

    if header_size < XWD_HEADER_SIZE
        || version != XWD_VERSION
        || format != XWD_Z_PIXMAP
        || depth == 0
        || depth > 32
        || width == 0
        || height == 0
        || byteorder > 1
        || (bunit & !56) != 0
        || bunit.count_ones() != 1
        || bitorder > 1
        || (bpad & !56) != 0
        || bpad.count_ones() != 1
        || bpp == 0
        || bpp > 32
        || colours > 256
    {
        return 0;
    }
    let aligned_bits = (width as u64 * bpp as u64).div_ceil(bpad as u64) * bpad as u64;
    if (lsize as u64) < (aligned_bits >> 3) {
        return 0;
    }
    PROBE_SCORE_MAX / 2 + 1
}

/// `gif_probe` (`img2dec.c:1138`).
pub fn gif_probe(b: &[u8]) -> u32 {
    if b.len() < 10 {
        return 0;
    }
    if &b[0..6] != b"GIF87a" && &b[0..6] != b"GIF89a" {
        return 0;
    }
    if rl16(b, 6) == 0 || rl16(b, 8) == 0 {
        return 0;
    }
    PROBE_SCORE_MAX - 1
}

/// `qoi_probe` (`img2dec.c:1161`).
pub fn qoi_probe(b: &[u8]) -> u32 {
    if b.len() < 14 || &b[0..4] != b"qoif" {
        return 0;
    }
    if rb32(b, 4) == 0 || rb32(b, 8) == 0 {
        return 0;
    }
    if b[12] != 3 && b[12] != 4 {
        return 0;
    }
    if b[13] > 1 {
        return 0;
    }
    PROBE_SCORE_MAX - 1
}

type ImageProbeEntry = (CodecId, fn(&[u8]) -> u32);

/// Probe `buf` against every registered image pipe prober and return the
/// winning `CodecId` (used by `image2` when filename extension is unknown).
pub fn probe_image_codec(buf: &[u8]) -> CodecId {
    let probers: &[ImageProbeEntry] = &[
        (CodecId::Png, png_probe),
        (CodecId::Qoi, qoi_probe),
        (CodecId::Xpm, xpm_probe),
        (CodecId::Gif, gif_probe),
        (CodecId::Mjpeg, jpeg_probe),
        (CodecId::Bmp, bmp_probe),
        (CodecId::Pbm, pbm_probe),
        (CodecId::Pgm, pgm_probe),
        (CodecId::Ppm, ppm_probe),
        (CodecId::Pam, pam_probe),
        (CodecId::Pfm, pfm_probe),
        (CodecId::Sgi, sgi_probe),
        (CodecId::Pcx, pcx_probe),
        (CodecId::Sunrast, sunrast_probe),
        (CodecId::Xwd, xwd_probe),
    ];
    let mut best_score = 0u32;
    let mut best_id = CodecId::None;
    for &(id, f) in probers {
        let score = f(buf);
        if score > best_score {
            best_score = score;
            best_id = id;
        }
    }
    best_id
}

// ===========================================================================
// Options & helpers (sequence range, globbing, rawvideo size inference)
// ===========================================================================

/// `enum PatternType` (`img2.h:30`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PatternType {
    #[default]
    Default,
    Sequence,
    Glob,
    None,
}

impl PatternType {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "default" => Some(Self::Default),
            "sequence" => Some(Self::Sequence),
            "glob" => Some(Self::Glob),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// `ts_from_file` mode (`img2dec.c:619-622`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TsFromFile {
    #[default]
    None,
    Sec,
    Ns,
}

impl TsFromFile {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "0" | "none" => Some(Self::None),
            "1" | "sec" => Some(Self::Sec),
            "2" | "ns" => Some(Self::Ns),
            _ => None,
        }
    }
}

/// `image2` / `image2pipe` demuxer options (`ff_img_options` / `img2pipe_options`).
#[derive(Debug, Clone)]
pub struct Image2DemuxOptions {
    /// Input URL or pattern (populated automatically by `InputFormatContext::open`).
    pub url: String,
    pub pattern_type: PatternType,
    pub start_number: i32,
    pub start_number_range: i32,
    pub framerate: Rational,
    pub pixel_format: Option<PixelFormat>,
    pub video_size: Option<(u32, u32)>,
    pub loop_input: bool,
    pub frame_size: usize,
    pub ts_from_file: TsFromFile,
}

impl Default for Image2DemuxOptions {
    fn default() -> Self {
        Self {
            url: String::new(),
            pattern_type: PatternType::Default,
            start_number: 0,
            start_number_range: 5,
            framerate: Rational::new(25, 1),
            pixel_format: None,
            video_size: None,
            loop_input: false,
            frame_size: 0,
            ts_from_file: TsFromFile::None,
        }
    }
}

/// `image2` / `image2pipe` muxer options (`muxoptions` in `img2enc.c:381`).
#[derive(Debug, Clone)]
pub struct Image2MuxOptions {
    pub url: String,
    pub start_number: i64,
    pub update: bool,
    pub frame_pts: bool,
    pub atomic_writing: bool,
}

impl Default for Image2MuxOptions {
    fn default() -> Self {
        Self {
            url: String::new(),
            start_number: 1,
            update: false,
            frame_pts: false,
            atomic_writing: false,
        }
    }
}

/// `sizes[]` / `infer_size` (`img2dec.c:66-92`).
fn infer_size(size: usize) -> Option<(u32, u32)> {
    const SIZES: &[(u32, u32)] = &[
        (640, 480),
        (720, 480),
        (720, 576),
        (352, 288),
        (352, 240),
        (160, 128),
        (512, 384),
        (640, 352),
        (640, 240),
    ];
    for &(w, h) in SIZES {
        if (w as usize) * (h as usize) == size {
            return Some((w, h));
        }
    }
    None
}

/// `find_image_range` (`img2dec.c:103-155`).
fn find_image_range(path: &str, start_index: i64, start_index_range: i64) -> Result<(i64, i64)> {
    let mut first_index = start_index;
    let limit = start_index.saturating_add(start_index_range.max(1));
    let mut found = false;
    while first_index < limit {
        let name = get_frame_filename(path, first_index)?;
        if Path::new(&name).is_file() {
            found = true;
            break;
        }
        first_index += 1;
    }
    if !found {
        return Err(Error::NotFound(format!(
            "Could find no file or sequence with path '{path}' and index in the range {start_index}-{}",
            limit - 1
        )));
    }

    let mut last_index = first_index;
    loop {
        let mut range = 0i64;
        loop {
            let range1 = if range == 0 { 1 } else { 2 * range };
            let name = get_frame_filename(path, last_index + range1)?;
            if !Path::new(&name).is_file() {
                break;
            }
            range = range1;
            if range >= (1 << 30) {
                return Err(Error::InvalidData("image sequence range overflow".into()));
            }
        }
        if range == 0 {
            break;
        }
        last_index += range;
    }
    Ok((first_index, last_index))
}

/// Simple lexicographically-sorted wildcard matcher for `PatternType::Glob`
/// (`*`, `?`, `[a-z]`). Splits on the directory separator and matches files
/// in the parent directory.
pub fn expand_glob(pattern: &str) -> Result<Vec<PathBuf>> {
    let p = Path::new(pattern);
    let dir = p
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_pat = p
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Error::InvalidArgument(format!("invalid glob pattern '{pattern}'")))?;

    let mut matches = Vec::new();
    let entries = fs::read_dir(dir).map_err(Error::Io)?;
    for entry in entries {
        let entry = entry.map_err(Error::Io)?;
        let fname = entry.file_name();
        let Some(fname_str) = fname.to_str() else {
            continue;
        };
        if glob_match(file_pat, fname_str) {
            matches.push(entry.path());
        }
    }
    matches.sort();
    if matches.is_empty() {
        return Err(Error::NotFound(format!(
            "No files matching glob pattern '{pattern}'"
        )));
    }
    Ok(matches)
}

fn glob_match(pat: &str, text: &str) -> bool {
    let pb = pat.as_bytes();
    let tb = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < tb.len() {
        if pi < pb.len() && pb[pi] == b'?' {
            pi += 1;
            ti += 1;
        } else if pi < pb.len() && pb[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if pi < pb.len() && pb[pi] == b'[' {
            if let Some(close) = pb[pi + 1..].iter().position(|&c| c == b']') {
                let class = &pb[pi + 1..pi + 1 + close];
                let ch = tb[ti];
                let mut matched = false;
                let mut ci = 0;
                let negate = class.first() == Some(&b'!') || class.first() == Some(&b'^');
                if negate {
                    ci += 1;
                }
                while ci < class.len() {
                    if ci + 2 < class.len() && class[ci + 1] == b'-' {
                        if ch >= class[ci] && ch <= class[ci + 2] {
                            matched = true;
                        }
                        ci += 3;
                    } else {
                        if ch == class[ci] {
                            matched = true;
                        }
                        ci += 1;
                    }
                }
                if matched ^ negate {
                    pi += close + 2;
                    ti += 1;
                    continue;
                }
            }
            if let Some(sp) = star_pi {
                star_ti += 1;
                ti = star_ti;
                pi = sp + 1;
            } else {
                return false;
            }
        } else if pi < pb.len() && pb[pi] == tb[ti] {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < pb.len() && pb[pi] == b'*' {
        pi += 1;
    }
    pi == pb.len()
}

/// True if `url` looks like a glob pattern (`*`, `?`, `[`) rather than a
/// literal existing path.
pub fn is_glob_pattern(url: &str) -> bool {
    (url.contains('*') || url.contains('?') || url.contains('[')) && !Path::new(url).exists()
}

// ===========================================================================
// Image2Demuxer (`image2`, AVFMT_NOFILE)
// ===========================================================================

pub struct Image2Demuxer {
    opts: Image2DemuxOptions,
    pattern_type: PatternType,
    img_first: i64,
    img_last: i64,
    img_number: i64,
    pts: i64,
    split_planes: bool,
    glob_paths: Vec<PathBuf>,
    codec_id: CodecId,
    time_base: Rational,
}

impl Image2Demuxer {
    pub fn new(opts: &Image2DemuxOptions) -> Self {
        Self {
            opts: opts.clone(),
            pattern_type: opts.pattern_type,
            img_first: 0,
            img_last: 0,
            img_number: 0,
            pts: 0,
            split_planes: false,
            glob_paths: Vec::new(),
            codec_id: CodecId::None,
            time_base: Rational::new(1, 25),
        }
    }
}

impl Demuxer for Image2Demuxer {
    fn read_header(&mut self, _io: &mut IoContext) -> Result<Stream> {
        let mut st = Stream::new_video(0);
        let url = &self.opts.url;

        match self.opts.ts_from_file {
            TsFromFile::Ns => {
                st.set_pts_info(1, 1_000_000_000);
            }
            TsFromFile::Sec => {
                st.set_pts_info(1, 1);
            }
            TsFromFile::None => {
                let fps = if self.opts.framerate.num > 0 && self.opts.framerate.den > 0 {
                    self.opts.framerate
                } else {
                    Rational::new(25, 1)
                };
                st.set_pts_info(fps.den as i64, fps.num as i64);
                st.avg_frame_rate = fps;
                st.r_frame_rate = fps;
                st.codecpar.framerate = fps;
            }
        }
        self.time_base = st.time_base;

        if let Some((w, h)) = self.opts.video_size {
            st.codecpar.width = w;
            st.codecpar.height = h;
        }
        if let Some(fmt) = self.opts.pixel_format {
            st.codecpar.format = fmt;
        }

        let mut pt = self.opts.pattern_type;
        if pt == PatternType::Default {
            if is_glob_pattern(url) && !filename_number_test(url) {
                pt = PatternType::Glob;
            } else {
                pt = PatternType::Sequence;
            }
        }

        let (first_index, last_index) = match pt {
            PatternType::Sequence => {
                match find_image_range(
                    url,
                    self.opts.start_number as i64,
                    self.opts.start_number_range as i64,
                ) {
                    Ok(range) => range,
                    Err(_) if Path::new(url).is_file() => {
                        pt = PatternType::None;
                        (1, 1)
                    }
                    Err(e) => return Err(e),
                }
            }
            PatternType::Glob => {
                let files = expand_glob(url)?;
                let last = (files.len() - 1) as i64;
                self.glob_paths = files;
                (0, last)
            }
            PatternType::None => {
                if !Path::new(url).is_file() {
                    return Err(Error::NotFound(format!("file not found: '{url}'")));
                }
                (1, 1)
            }
            PatternType::Default => unreachable!(),
        };

        self.pattern_type = pt;
        self.img_first = first_index;
        self.img_last = last_index;
        self.img_number = first_index;
        self.pts = 0;

        if self.opts.ts_from_file == TsFromFile::None {
            st.start_time = 0;
            st.duration = last_index - first_index + 1;
            st.nb_frames = st.duration;
        }

        let first_path = self.path_for_index(first_index)?;
        let ext_is_y = first_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("y"));
        self.split_planes = ext_is_y;

        let mut codec_id = guess_image2_codec(url);
        if codec_id == CodecId::None {
            codec_id = guess_image2_codec(&first_path.to_string_lossy());
        }
        if codec_id == CodecId::None {
            let head = read_head(&first_path, 2048)?;
            codec_id = probe_image_codec(&head);
        }
        if codec_id == CodecId::Rawvideo
            && st.codecpar.width == 0
            && let Ok(meta) = fs::metadata(&first_path)
            && let Some((w, h)) = infer_size(meta.len() as usize)
        {
            st.codecpar.width = w;
            st.codecpar.height = h;
        }
        self.codec_id = codec_id;
        st.codecpar.codec_id = codec_id;
        Ok(st)
    }

    fn read_packet(&mut self, _io: &mut IoContext) -> Result<Packet> {
        if self.opts.loop_input && self.img_number > self.img_last {
            self.img_number = self.img_first;
        }
        if self.img_number > self.img_last {
            return Err(Error::Eof);
        }

        let path = self.path_for_index(self.img_number)?;
        let mut data = fs::read(&path).map_err(Error::Io)?;
        if self.split_planes {
            let base = path.to_string_lossy();
            if let Some(stem) = base.strip_suffix(['y', 'Y']) {
                for ch in ['U', 'V'] {
                    let plane_path = format!("{stem}{ch}");
                    if let Ok(extra) = fs::read(&plane_path) {
                        data.extend_from_slice(&extra);
                    } else {
                        break;
                    }
                }
            }
        }

        let mut pkt = Packet::from_vec(data);
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        pkt.time_base = self.time_base;
        pkt.duration = 1;

        match self.opts.ts_from_file {
            TsFromFile::None => {
                pkt.pts = self.pts;
                pkt.dts = self.pts;
            }
            TsFromFile::Sec => {
                let mtime = fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .map_err(Error::Io)?;
                let secs = mtime
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                pkt.pts = secs;
                pkt.dts = secs;
            }
            TsFromFile::Ns => {
                let mtime = fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .map_err(Error::Io)?;
                let ns = mtime
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as i64)
                    .unwrap_or(0);
                pkt.pts = ns;
                pkt.dts = ns;
            }
        }

        self.img_number += 1;
        self.pts += 1;
        Ok(pkt)
    }
}

impl Image2Demuxer {
    fn path_for_index(&self, idx: i64) -> Result<PathBuf> {
        match self.pattern_type {
            PatternType::None => Ok(PathBuf::from(&self.opts.url)),
            PatternType::Glob => self.glob_paths.get(idx as usize).cloned().ok_or(Error::Eof),
            PatternType::Sequence | PatternType::Default => {
                Ok(PathBuf::from(get_frame_filename(&self.opts.url, idx)?))
            }
        }
    }
}

fn read_head(path: &Path, max_len: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut f = File::open(path).map_err(Error::Io)?;
    let mut buf = vec![0u8; max_len];
    let n = f.read(&mut buf).map_err(Error::Io)?;
    buf.truncate(n);
    Ok(buf)
}

// ===========================================================================
// Image2PipeDemuxer (`image2pipe` and all `*_pipe` demuxers)
// ===========================================================================

/// Optional frame-boundary splitter for concatenated piped image streams
/// (e.g. `png_pipe` / `jpeg_pipe` parsers).
pub type PipeSplitter = fn(&[u8]) -> Vec<Vec<u8>>;

pub struct Image2PipeDemuxer {
    opts: Image2DemuxOptions,
    raw_codec_id: CodecId,
    splitter: Option<PipeSplitter>,
    packets: Vec<Vec<u8>>,
    next_pkt: usize,
    pts: i64,
    time_base: Rational,
    loaded: bool,
}

impl Image2PipeDemuxer {
    pub fn new(
        opts: &Image2DemuxOptions,
        raw_codec_id: CodecId,
        splitter: Option<PipeSplitter>,
    ) -> Self {
        Self {
            opts: opts.clone(),
            raw_codec_id,
            splitter,
            packets: Vec::new(),
            next_pkt: 0,
            pts: 0,
            time_base: Rational::new(1, 25),
            loaded: false,
        }
    }
}

impl Demuxer for Image2PipeDemuxer {
    fn read_header(&mut self, io: &mut IoContext) -> Result<Stream> {
        let mut st = Stream::new_video(0);
        let fps = if self.opts.framerate.num > 0 && self.opts.framerate.den > 0 {
            self.opts.framerate
        } else {
            Rational::new(25, 1)
        };
        st.set_pts_info(fps.den as i64, fps.num as i64);
        st.avg_frame_rate = fps;
        st.r_frame_rate = fps;
        st.codecpar.framerate = fps;
        self.time_base = st.time_base;

        if let Some((w, h)) = self.opts.video_size {
            st.codecpar.width = w;
            st.codecpar.height = h;
        }
        if let Some(fmt) = self.opts.pixel_format {
            st.codecpar.format = fmt;
        }

        let mut codec_id = self.raw_codec_id;
        if codec_id == CodecId::None {
            let head = io.peek(2048)?;
            codec_id = probe_image_codec(&head);
            if codec_id == CodecId::None {
                codec_id = guess_image2_codec(&self.opts.url);
            }
        }
        self.raw_codec_id = codec_id;
        st.codecpar.codec_id = codec_id;
        Ok(st)
    }

    fn read_packet(&mut self, io: &mut IoContext) -> Result<Packet> {
        if self.opts.frame_size > 0 {
            let mut buf = vec![0u8; self.opts.frame_size];
            let mut n = io.read(&mut buf)?;
            if n == 0 && self.opts.loop_input {
                io.seek(0)?;
                n = io.read(&mut buf)?;
            }
            if n == 0 {
                return Err(Error::Eof);
            }
            buf.truncate(n);
            let mut pkt = Packet::from_vec(buf);
            pkt.stream_index = 0;
            pkt.flags = PacketFlags::KEY;
            pkt.pts = self.pts;
            pkt.dts = self.pts;
            pkt.duration = 1;
            pkt.time_base = self.time_base;
            self.pts += 1;
            return Ok(pkt);
        }

        if !self.loaded {
            let all = io.read_to_end()?;
            if all.is_empty() {
                return Err(Error::Eof);
            }
            if let Some(split) = self.splitter {
                let parts = split(&all);
                if !parts.is_empty() {
                    self.packets = parts;
                } else {
                    self.packets = vec![all];
                }
            } else {
                self.packets = vec![all];
            }
            self.loaded = true;
        }

        if self.next_pkt >= self.packets.len() {
            if self.opts.loop_input && !self.packets.is_empty() {
                self.next_pkt = 0;
            } else {
                return Err(Error::Eof);
            }
        }

        let data = self.packets[self.next_pkt].clone();
        self.next_pkt += 1;
        let mut pkt = Packet::from_vec(data);
        pkt.stream_index = 0;
        pkt.flags = PacketFlags::KEY;
        pkt.pts = self.pts;
        pkt.dts = self.pts;
        pkt.duration = 1;
        pkt.time_base = self.time_base;
        self.pts += 1;
        Ok(pkt)
    }
}

// ===========================================================================
// Image2Muxer (`image2`, AVFMT_NOFILE) and Image2PipeMuxer (`image2pipe`)
// ===========================================================================

pub struct Image2Muxer {
    opts: Image2MuxOptions,
    img_number: i64,
    split_planes: bool,
}

impl Image2Muxer {
    pub fn new(opts: Image2MuxOptions) -> Self {
        let img_number = opts.start_number;
        Self {
            opts,
            img_number,
            split_planes: false,
        }
    }
}

impl Muxer for Image2Muxer {
    fn init(&mut self, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::InvalidArgument(
                "image2 requires a video stream".into(),
            ));
        }
        let st = &streams[0];
        if st.codecpar.codec_type != MediaType::Video {
            return Err(Error::InvalidArgument(
                "image2 requires a video stream".into(),
            ));
        }
        Ok(())
    }

    fn write_header(&mut self, _io: &mut IoContext, streams: &[Stream]) -> Result<()> {
        let st = &streams[0];
        let desc = pixdesc::descriptor(st.codecpar.format);
        let ext_is_y = Path::new(&self.opts.url)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("y"));
        self.split_planes = st.codecpar.codec_id == CodecId::Rawvideo
            && ext_is_y
            && streams.len() == 1
            && pixdesc::count_planes(st.codecpar.format) == desc.nb_components as usize
            && desc.nb_components >= 3;
        self.img_number = self.opts.start_number;
        Ok(())
    }

    fn write_packet(
        &mut self,
        _io: &mut IoContext,
        streams: &[Stream],
        pkt: &Packet,
    ) -> Result<()> {
        let par = &streams[0].codecpar;
        let desc = pixdesc::descriptor(par.format);

        let filename = if self.opts.update {
            self.opts.url.clone()
        } else if self.opts.frame_pts {
            let pts = if pkt.pts != NOPTS { pkt.pts } else { 0 };
            get_frame_filename2(&self.opts.url, pts, AV_FRAME_FILENAME_FLAGS_MULTIPLE)?
        } else {
            match get_frame_filename2(
                &self.opts.url,
                self.img_number,
                AV_FRAME_FILENAME_FLAGS_MULTIPLE,
            ) {
                Ok(name) => name,
                Err(_) if self.img_number == self.opts.start_number => self.opts.url.clone(),
                Err(_) => {
                    return Err(Error::InvalidArgument(
                        "Cannot write more than one file with the same name; use -update or a sequence pattern like %03d".into(),
                    ));
                }
            }
        };

        if self.split_planes {
            let ysize = (par.width as usize)
                * (par.height as usize)
                * if desc.comp[0].depth >= 9 { 2 } else { 1 };
            let cw = (par.width as usize).div_ceil(1 << desc.log2_chroma_w);
            let ch = (par.height as usize).div_ceil(1 << desc.log2_chroma_h);
            let usize_bytes = cw * ch * if desc.comp[0].depth >= 9 { 2 } else { 1 };
            let extra = if desc.nb_components > 3 { ysize } else { 0 };
            if pkt.data.len() < ysize + 2 * usize_bytes + extra {
                return Err(Error::InvalidData(
                    "packet too small for split planes".into(),
                ));
            }
            let base = &filename[..filename.len().saturating_sub(1)];
            let slices: Vec<(String, &[u8])> = if desc.nb_components > 3 {
                vec![
                    (filename.clone(), &pkt.data[..ysize]),
                    (format!("{base}U"), &pkt.data[ysize..ysize + usize_bytes]),
                    (
                        format!("{base}V"),
                        &pkt.data[ysize + usize_bytes..ysize + 2 * usize_bytes],
                    ),
                    (
                        format!("{base}A"),
                        &pkt.data[ysize + 2 * usize_bytes..ysize + 2 * usize_bytes + ysize],
                    ),
                ]
            } else {
                vec![
                    (filename.clone(), &pkt.data[..ysize]),
                    (format!("{base}U"), &pkt.data[ysize..ysize + usize_bytes]),
                    (
                        format!("{base}V"),
                        &pkt.data[ysize + usize_bytes..ysize + 2 * usize_bytes],
                    ),
                ]
            };
            for (path, slice) in slices {
                write_one_file(&path, slice, self.opts.atomic_writing)?;
            }
        } else {
            write_one_file(&filename, &pkt.data, self.opts.atomic_writing)?;
        }

        self.img_number += 1;
        Ok(())
    }
}

fn write_one_file(target: &str, data: &[u8], atomic: bool) -> Result<()> {
    if atomic {
        let tmp = format!("{target}.tmp");
        let mut f = File::create(&tmp).map_err(Error::Io)?;
        f.write_all(data).map_err(Error::Io)?;
        f.flush().map_err(Error::Io)?;
        drop(f);
        fs::rename(&tmp, target).map_err(Error::Io)?;
    } else {
        let mut f = File::create(target).map_err(Error::Io)?;
        f.write_all(data).map_err(Error::Io)?;
        f.flush().map_err(Error::Io)?;
    }
    Ok(())
}

/// `ff_image2pipe_muxer` (`img2enc.c:417`).
pub struct Image2PipeMuxer;

impl Muxer for Image2PipeMuxer {
    fn init(&mut self, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() || streams[0].codecpar.codec_type != MediaType::Video {
            return Err(Error::InvalidArgument(
                "image2pipe requires a video stream".into(),
            ));
        }
        Ok(())
    }

    fn write_header(&mut self, _io: &mut IoContext, _streams: &[Stream]) -> Result<()> {
        Ok(())
    }

    fn write_packet(
        &mut self,
        io: &mut IoContext,
        _streams: &[Stream],
        pkt: &Packet,
    ) -> Result<()> {
        io.write_all(&pkt.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_filename_expansion_matches_c() {
        assert_eq!(get_frame_filename("img%03d.png", 1).unwrap(), "img001.png");
        assert_eq!(get_frame_filename("img%03d.png", 42).unwrap(), "img042.png");
        assert_eq!(
            get_frame_filename("img%03d.png", 1234).unwrap(),
            "img1234.png"
        );
        assert_eq!(
            get_frame_filename("frame_%d.ppm", 0).unwrap(),
            "frame_0.ppm"
        );
        assert_eq!(
            get_frame_filename("100%%_%02d.bmp", 7).unwrap(),
            "100%_07.bmp"
        );
        assert_eq!(get_frame_filename("n%03d.png", -5).unwrap(), "n-005.png");
        assert!(get_frame_filename("plain.png", 1).is_err());
        assert!(get_frame_filename("a%02d_%02d.png", 1).is_err());
        assert_eq!(
            get_frame_filename2("a%02d_%02d.png", 3, AV_FRAME_FILENAME_FLAGS_MULTIPLE).unwrap(),
            "a03_03.png"
        );
        assert!(filename_number_test("seq_%04d.jpg"));
        assert!(!filename_number_test("single.jpg"));
    }

    #[test]
    fn guess_codec_by_extension() {
        assert_eq!(guess_image2_codec("foo.PNG"), CodecId::Png);
        assert_eq!(guess_image2_codec("img_%03d.jpg"), CodecId::Mjpeg);
        assert_eq!(guess_image2_codec("a.tga"), CodecId::Targa);
        assert_eq!(guess_image2_codec("a.qoi"), CodecId::Qoi);
        assert_eq!(guess_image2_codec("a.ras"), CodecId::Sunrast);
        assert_eq!(guess_image2_codec("a.xwd"), CodecId::Xwd);
        assert_eq!(guess_image2_codec("a.xpm"), CodecId::Xpm);
        assert_eq!(guess_image2_codec("a.pfm"), CodecId::Pfm);
        assert_eq!(guess_image2_codec("noext"), CodecId::None);
    }

    #[test]
    fn probe_functions_detect_signatures() {
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&0u32.to_be_bytes());
        png.extend_from_slice(b"IEND");
        png.extend_from_slice(&0u32.to_be_bytes());
        assert_eq!(png_probe(&png), PROBE_SCORE_MAX - 1);

        let mut qoi = b"qoif".to_vec();
        qoi.extend_from_slice(&16u32.to_be_bytes());
        qoi.extend_from_slice(&16u32.to_be_bytes());
        qoi.push(3);
        qoi.push(0);
        assert_eq!(qoi_probe(&qoi), PROBE_SCORE_MAX - 1);

        assert_eq!(ppm_probe(b"P6\n16 16\n255\n"), PROBE_SCORE_EXTENSION + 2);
        assert_eq!(pgm_probe(b"P5\n16 16\n255\n"), PROBE_SCORE_EXTENSION + 2);
        assert_eq!(pbm_probe(b"P4\n16 16\n"), PROBE_SCORE_EXTENSION + 2);
        assert_eq!(pam_probe(b"P7\nWIDTH 4\n"), PROBE_SCORE_EXTENSION + 2);
        assert_eq!(pfm_probe(b"PF\n4 4\n-1.0\n"), PROBE_SCORE_EXTENSION + 2);
        assert_eq!(xpm_probe(b"/* XPM */\nstatic char"), PROBE_SCORE_MAX - 1);
        assert_eq!(gif_probe(b"GIF89a\x10\x00\x10\x00"), PROBE_SCORE_MAX - 1);
        assert_eq!(
            sunrast_probe(&[0x59, 0xA6, 0x6A, 0x95]),
            PROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(
            sgi_probe(&[0x01, 0xDA, 0x00, 0x01, 0x00, 0x03]),
            PROBE_SCORE_EXTENSION + 1
        );

        let mut bmp = vec![0u8; 20];
        bmp[0] = b'B';
        bmp[1] = b'M';
        bmp[14] = 40;
        assert_eq!(bmp_probe(&bmp), PROBE_SCORE_EXTENSION + 1);
    }

    #[test]
    fn sequence_mux_and_demux_round_trip() {
        let dir = std::env::temp_dir().join(format!("ffmpeg_rs_img2_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let pat = dir.join("frame_%03d.ppm").to_string_lossy().to_string();

        let mut st = Stream::new_video(0);
        st.codecpar.codec_id = CodecId::Ppm;
        st.codecpar.width = 2;
        st.codecpar.height = 2;
        st.codecpar.format = PixelFormat::Rgb24;

        let mut mux = Image2Muxer::new(Image2MuxOptions {
            url: pat.clone(),
            start_number: 1,
            atomic_writing: true,
            ..Default::default()
        });
        let mut null_io = IoContext::null();
        mux.init(std::slice::from_ref(&st)).unwrap();
        mux.write_header(&mut null_io, std::slice::from_ref(&st))
            .unwrap();
        for i in 0u8..3 {
            let payload = format!("P6\n2 2\n255\n{}", "A".repeat(12)).into_bytes();
            let mut pkt = Packet::from_vec(payload);
            pkt.pts = i as i64;
            mux.write_packet(&mut null_io, std::slice::from_ref(&st), &pkt)
                .unwrap();
        }
        assert!(dir.join("frame_001.ppm").is_file());
        assert!(dir.join("frame_002.ppm").is_file());
        assert!(dir.join("frame_003.ppm").is_file());

        let mut demux = Image2Demuxer::new(&Image2DemuxOptions {
            url: pat,
            start_number: 0,
            start_number_range: 5,
            ..Default::default()
        });
        let dst = demux.read_header(&mut null_io).unwrap();
        assert_eq!(dst.codecpar.codec_id, CodecId::Ppm);
        assert_eq!(dst.duration, 3);
        let mut count = 0;
        while demux.read_packet(&mut null_io).is_ok() {
            count += 1;
        }
        assert_eq!(count, 3);

        // Glob pattern test
        let glob_pat = dir.join("frame_*.ppm").to_string_lossy().to_string();
        let mut gdemux = Image2Demuxer::new(&Image2DemuxOptions {
            url: glob_pat,
            pattern_type: PatternType::Glob,
            ..Default::default()
        });
        let gst = gdemux.read_header(&mut null_io).unwrap();
        assert_eq!(gst.duration, 3);

        let _ = fs::remove_dir_all(&dir);
    }
}
