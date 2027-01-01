//! Codec parsers — port of `FFmpeg/libavcodec/parser.c`, `vp8_parser.c`,
//! `vp9_parser.c`, and `av1_parser.c` (plus H.264 / AAC-AC3 / MPEG-audio
//! header parsers added alongside Matroska/WebM).

use crate::{
    codec::params::CodecId,
    util::{
        color::{ColorPrimaries, ColorRange, ColorSpace, ColorTrc},
        frame::PictureType,
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

/// Parsed frame/packet metadata extracted by a [`CodecParser`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedPacketInfo {
    pub key_frame: Option<bool>,
    pub pict_type: PictureType,
    pub width: u32,
    pub height: u32,
    pub coded_width: u32,
    pub coded_height: u32,
    pub format: Option<PixelFormat>,
    pub profile: Option<i32>,
    pub level: Option<i32>,
    pub color_space: ColorSpace,
    pub color_primaries: ColorPrimaries,
    pub color_trc: ColorTrc,
    pub color_range: ColorRange,
    pub sample_aspect_ratio: Rational,
    pub sample_rate: i32,
    pub channels: usize,
    pub frame_size: usize,
    pub samples: usize,
    pub bit_rate: i64,
}

/// Stateful elementary-stream header/frame parser (`FFCodecParser`).
pub trait CodecParser: Send {
    fn codec_id(&self) -> CodecId;
    /// Inspect one packet payload and extract frame/stream metadata.
    fn parse(&mut self, buf: &[u8]) -> ParsedPacketInfo;
}

/// Create a built-in parser for `codec_id` if available.
pub fn create_parser(codec_id: CodecId) -> Option<Box<dyn CodecParser>> {
    match codec_id {
        CodecId::Vp8 => Some(Box::new(Vp8Parser)),
        CodecId::Vp9 => Some(Box::new(Vp9Parser)),
        CodecId::Av1 => Some(Box::new(Av1Parser::new())),
        CodecId::H264 => Some(Box::new(H264Parser::new())),
        CodecId::Aac => Some(Box::new(AacAc3Parser::new(CodecId::Aac))),
        CodecId::Ac3 => Some(Box::new(AacAc3Parser::new(CodecId::Ac3))),
        CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3 => {
            Some(Box::new(MpegAudioParser::new(codec_id)))
        }
        _ => None,
    }
}

// ===========================================================================
// VP8 parser (`FFmpeg/libavcodec/vp8_parser.c`)
// ===========================================================================

/// Port of `ff_vp8_parser` (`vp8_parser.c`).
#[derive(Debug, Default)]
pub struct Vp8Parser;

impl Vp8Parser {
    pub fn parse_packet(buf: &[u8]) -> ParsedPacketInfo {
        let mut info = ParsedPacketInfo::default();
        if buf.len() < 3 {
            return info;
        }
        let frame_type = buf[0] & 1;
        let profile = (buf[0] >> 1) & 7;
        if profile > 3 {
            return info;
        }
        info.profile = Some(profile as i32);
        info.key_frame = Some(frame_type == 0);
        info.pict_type = if frame_type == 0 {
            PictureType::I
        } else {
            PictureType::P
        };
        info.format = Some(PixelFormat::Yuv420p);

        if frame_type == 0 && buf.len() >= 10 {
            let sync_code = (buf[3] as u32) | ((buf[4] as u32) << 8) | ((buf[5] as u32) << 16);
            if sync_code == 0x002a_019d {
                let width = u16::from_le_bytes([buf[6], buf[7]]) as u32 & 0x3FFF;
                let height = u16::from_le_bytes([buf[8], buf[9]]) as u32 & 0x3FFF;
                info.width = width;
                info.height = height;
                info.coded_width = (width + 15) & !15;
                info.coded_height = (height + 15) & !15;
            }
        }
        info
    }
}

impl CodecParser for Vp8Parser {
    fn codec_id(&self) -> CodecId {
        CodecId::Vp8
    }

    fn parse(&mut self, buf: &[u8]) -> ParsedPacketInfo {
        Self::parse_packet(buf)
    }
}

// ===========================================================================
// VP9 parser (`FFmpeg/libavcodec/vp9_parser.c`)
// ===========================================================================

/// Port of `ff_vp9_parser` (`vp9_parser.c`).
#[derive(Debug, Default)]
pub struct Vp9Parser;

impl Vp9Parser {
    pub fn parse_packet(buf: &[u8]) -> ParsedPacketInfo {
        let mut info = ParsedPacketInfo::default();
        if buf.is_empty() {
            return info;
        }
        let b0 = buf[0];
        let frame_marker = (b0 >> 6) & 3;
        if frame_marker != 2 {
            return info;
        }
        let mut bit_pos = 2usize;
        let read_bit = |pos: &mut usize| -> u8 {
            let bi = *pos >> 3;
            let sh = 7 - (*pos & 7);
            *pos += 1;
            if bi < buf.len() {
                (buf[bi] >> sh) & 1
            } else {
                0
            }
        };

        let mut profile = read_bit(&mut bit_pos);
        profile |= read_bit(&mut bit_pos) << 1;
        if profile == 3 {
            profile += read_bit(&mut bit_pos);
        }
        if profile > 3 {
            return info;
        }
        info.profile = Some(profile as i32);

        let show_existing_frame = read_bit(&mut bit_pos) != 0;
        let keyframe = if show_existing_frame {
            false
        } else {
            read_bit(&mut bit_pos) == 0
        };

        info.key_frame = Some(keyframe);
        info.pict_type = if keyframe {
            PictureType::I
        } else {
            PictureType::P
        };
        info
    }
}

impl CodecParser for Vp9Parser {
    fn codec_id(&self) -> CodecId {
        CodecId::Vp9
    }

    fn parse(&mut self, buf: &[u8]) -> ParsedPacketInfo {
        Self::parse_packet(buf)
    }
}

// ===========================================================================
// AV1 parser (`FFmpeg/libavcodec/av1_parser.c` + OBU framing)
// ===========================================================================

const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_FRAME_HEADER: u8 = 3;
const OBU_FRAME: u8 = 6;

const AV1_FRAME_KEY: u8 = 0;
const AV1_FRAME_INTER: u8 = 1;
const AV1_FRAME_INTRA_ONLY: u8 = 2;
const AV1_FRAME_SWITCH: u8 = 3;

struct BitReader<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }

    fn bits_left(&self) -> usize {
        (self.buf.len() * 8).saturating_sub(self.bit_pos)
    }

    fn read_bit(&mut self) -> Option<u32> {
        if self.bit_pos >= self.buf.len() * 8 {
            return None;
        }
        let b = (self.buf[self.bit_pos >> 3] >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Some(b as u32)
    }

    fn read_bits(&mut self, n: usize) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.bits_left() < n {
            return None;
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Some(v)
    }

    fn read_uvlc(&mut self) -> Option<u32> {
        let mut leading_zeros = 0usize;
        while leading_zeros < 32 {
            if self.read_bit()? != 0 {
                break;
            }
            leading_zeros += 1;
        }
        if leading_zeros >= 32 {
            return Some(u32::MAX);
        }
        let val = self.read_bits(leading_zeros)?;
        Some(val + (1u32 << leading_zeros) - 1)
    }
}

/// Read an AV1 LEB128 unsigned integer from `buf`, returning `(value, bytes_read)`.
pub fn read_av1_leb128(buf: &[u8]) -> Option<(usize, usize)> {
    let mut val = 0u64;
    for (i, &b) in buf.iter().take(8).enumerate() {
        val |= ((b & 0x7F) as u64) << (i * 7);
        if (b & 0x80) == 0 {
            return Some((val as usize, i + 1));
        }
    }
    None
}

/// Sequence-header state retained across packets by [`Av1Parser`].
#[derive(Debug, Clone)]
struct Av1SeqMeta {
    profile: i32,
    level: i32,
    max_width: u32,
    max_height: u32,
    reduced_still_picture_header: bool,
    decoder_model_info_present: bool,
    buffer_delay_length_minus_1: u32,
    frame_id_numbers_present: bool,
    additional_frame_id_length_minus_1: u32,
    delta_frame_id_length_minus_2: u32,
    format: PixelFormat,
    color_space: ColorSpace,
    color_primaries: ColorPrimaries,
    color_trc: ColorTrc,
    color_range: ColorRange,
}

/// Port of `ff_av1_parser` (`av1_parser.c`).
#[derive(Debug, Default)]
pub struct Av1Parser {
    seq: Option<Av1SeqMeta>,
}

impl Av1Parser {
    pub fn new() -> Self {
        Self { seq: None }
    }

    fn parse_sequence_header(payload: &[u8]) -> Option<Av1SeqMeta> {
        let mut br = BitReader::new(payload);
        let seq_profile = br.read_bits(3)? as i32;
        let _still_picture = br.read_bit()?;
        let reduced_still_picture_header = br.read_bit()? != 0;

        let mut level = 0i32;
        let mut decoder_model_info_present = false;
        let mut buffer_delay_length_minus_1 = 0u32;

        if reduced_still_picture_header {
            level = br.read_bits(5)? as i32;
        } else {
            let timing_info_present = br.read_bit()? != 0;
            if timing_info_present {
                let _num_units = br.read_bits(32)?;
                let _time_scale = br.read_bits(32)?;
                let equal_picture_interval = br.read_bit()? != 0;
                if equal_picture_interval {
                    let _ = br.read_uvlc()?;
                }
                decoder_model_info_present = br.read_bit()? != 0;
                if decoder_model_info_present {
                    buffer_delay_length_minus_1 = br.read_bits(5)?;
                    let _ = br.read_bits(32)?;
                    let _ = br.read_bits(5)?;
                    let _ = br.read_bits(5)?;
                }
            }
            let initial_display_delay_present = br.read_bit()? != 0;
            let op_cnt_minus_1 = br.read_bits(5)? as usize;
            for i in 0..=op_cnt_minus_1 {
                let _op_idc = br.read_bits(12)?;
                let seq_level_idx = br.read_bits(5)? as i32;
                if i == 0 {
                    level = seq_level_idx;
                }
                if seq_level_idx > 7 {
                    let _tier = br.read_bit()?;
                }
                if decoder_model_info_present {
                    let dm_present = br.read_bit()? != 0;
                    if dm_present {
                        let n = (buffer_delay_length_minus_1 + 1) as usize;
                        let _ = br.read_bits(n)?;
                        let _ = br.read_bits(n)?;
                        let _ = br.read_bit()?;
                    }
                }
                if initial_display_delay_present && br.read_bit()? != 0 {
                    let _ = br.read_bits(4)?;
                }
            }
        }

        let frame_width_bits = br.read_bits(4)? as usize + 1;
        let frame_height_bits = br.read_bits(4)? as usize + 1;
        let max_width = br.read_bits(frame_width_bits)? + 1;
        let max_height = br.read_bits(frame_height_bits)? + 1;

        let mut frame_id_numbers_present = false;
        let mut delta_frame_id_length_minus_2 = 0u32;
        let mut additional_frame_id_length_minus_1 = 0u32;
        if !reduced_still_picture_header {
            frame_id_numbers_present = br.read_bit()? != 0;
            if frame_id_numbers_present {
                delta_frame_id_length_minus_2 = br.read_bits(4)?;
                additional_frame_id_length_minus_1 = br.read_bits(3)?;
            }
        }
        let _use_128x128_sb = br.read_bit()?;
        let _enable_filter_intra = br.read_bit()?;
        let _enable_intra_edge = br.read_bit()?;
        if !reduced_still_picture_header {
            let _enable_interintra = br.read_bit()?;
            let _enable_masked = br.read_bit()?;
            let _enable_warped = br.read_bit()?;
            let _enable_dual_filter = br.read_bit()?;
            let enable_order_hint = br.read_bit()? != 0;
            if enable_order_hint {
                let _jnt = br.read_bit()?;
                let _ref_frame_mvs = br.read_bit()?;
            }
            let seq_choose_screen = br.read_bit()? != 0;
            let seq_force_screen = if seq_choose_screen { 2 } else { br.read_bit()? };
            if seq_force_screen > 0 && br.read_bit()? == 0 {
                let _ = br.read_bit()?;
            }
            if enable_order_hint {
                let _order_hint_bits = br.read_bits(3)?;
            }
        }
        let _enable_superres = br.read_bit()?;
        let _enable_cdef = br.read_bit()?;
        let _enable_restoration = br.read_bit()?;

        // color_config()
        let high_bitdepth = br.read_bit()? != 0;
        let twelve_bit = if seq_profile == 2 && high_bitdepth {
            br.read_bit()? != 0
        } else {
            false
        };
        let bit_depth = if twelve_bit {
            12
        } else if high_bitdepth {
            10
        } else {
            8
        };
        let mono_chrome = if seq_profile == 1 {
            false
        } else {
            br.read_bit()? != 0
        };
        let color_desc_present = br.read_bit()? != 0;
        let (cp, tc, mc) = if color_desc_present {
            (br.read_bits(8)?, br.read_bits(8)?, br.read_bits(8)?)
        } else {
            (2, 2, 2)
        };
        let (color_range, subsampling_x, subsampling_y) = if mono_chrome {
            let cr = br.read_bit()? != 0;
            (
                if cr {
                    ColorRange::Jpeg
                } else {
                    ColorRange::Mpeg
                },
                1u8,
                1u8,
            )
        } else if cp == 1 && tc == 13 && mc == 0 {
            (ColorRange::Jpeg, 0u8, 0u8)
        } else {
            let cr = br.read_bit()? != 0;
            let (sx, sy) = match seq_profile {
                0 => (1u8, 1u8),
                1 => (0u8, 0u8),
                _ => {
                    if bit_depth == 12 {
                        let sx = br.read_bit()? as u8;
                        let sy = if sx != 0 { br.read_bit()? as u8 } else { 0 };
                        (sx, sy)
                    } else {
                        (1u8, 0u8)
                    }
                }
            };
            if sx != 0 && sy != 0 {
                let _chroma_sample_pos = br.read_bits(2)?;
            }
            (
                if cr {
                    ColorRange::Jpeg
                } else {
                    ColorRange::Mpeg
                },
                sx,
                sy,
            )
        };

        let is_rgb = subsampling_x == 0 && subsampling_y == 0 && cp == 1 && tc == 13 && mc == 0;
        let format = if is_rgb {
            match bit_depth {
                8 => PixelFormat::Gbrp,
                _ => PixelFormat::Gbrp16le,
            }
        } else if mono_chrome {
            match bit_depth {
                8 => PixelFormat::Gray8,
                _ => PixelFormat::Gray16le,
            }
        } else {
            match (bit_depth, subsampling_x, subsampling_y) {
                (8, 1, 1) => PixelFormat::Yuv420p,
                (8, 1, 0) => PixelFormat::Yuv422p,
                (8, 0, 0) => PixelFormat::Yuv444p,
                (10, 1, 1) => PixelFormat::Yuv420p10le,
                (10, 1, 0) => PixelFormat::Yuv422p10le,
                (10, 0, 0) => PixelFormat::Yuv444p10le,
                (_, 1, 1) => PixelFormat::Yuv420p16le,
                (_, 1, 0) => PixelFormat::Yuv422p16le,
                _ => PixelFormat::Yuv444p10le,
            }
        };

        Some(Av1SeqMeta {
            profile: seq_profile,
            level,
            max_width,
            max_height,
            reduced_still_picture_header,
            decoder_model_info_present,
            buffer_delay_length_minus_1,
            frame_id_numbers_present,
            additional_frame_id_length_minus_1,
            delta_frame_id_length_minus_2,
            format,
            color_space: ColorSpace::from_av(mc as u8),
            color_primaries: ColorPrimaries::from_av(cp as u8),
            color_trc: ColorTrc::from_av(tc as u8),
            color_range,
        })
    }

    /// Walk all OBUs in `buf`, updating cached sequence header and extracting
    /// frame metadata (`av1_parser.c`).
    pub fn parse_packet(&mut self, buf: &[u8]) -> ParsedPacketInfo {
        let mut info = ParsedPacketInfo::default();
        let mut pos = 0usize;

        while pos < buf.len() {
            let hdr = buf[pos];
            pos += 1;
            if (hdr & 0x80) != 0 {
                break; // forbidden bit set
            }
            let obu_type = (hdr >> 3) & 0x0F;
            let has_ext = (hdr & 0x04) != 0;
            let has_size = (hdr & 0x02) != 0;
            let mut spatial_id = 0u8;
            if has_ext {
                if pos >= buf.len() {
                    break;
                }
                spatial_id = (buf[pos] >> 3) & 3;
                pos += 1;
            }
            let payload_len = if has_size {
                let Some((sz, n)) = read_av1_leb128(&buf[pos..]) else {
                    break;
                };
                pos += n;
                sz.min(buf.len().saturating_sub(pos))
            } else {
                buf.len().saturating_sub(pos)
            };
            let payload = &buf[pos..pos + payload_len];
            pos += payload_len;

            if obu_type == OBU_SEQUENCE_HEADER
                && let Some(seq) = Self::parse_sequence_header(payload)
            {
                self.seq = Some(seq);
            } else if (obu_type == OBU_FRAME_HEADER || obu_type == OBU_FRAME)
                && spatial_id == 0
                && let Some(seq) = &self.seq
            {
                let mut br = BitReader::new(payload);
                if seq.reduced_still_picture_header {
                    info.key_frame = Some(true);
                    info.pict_type = PictureType::I;
                    info.width = seq.max_width;
                    info.height = seq.max_height;
                } else if let Some(show_existing) = br.read_bit() {
                    if show_existing != 0 {
                        info.key_frame = Some(false);
                        info.pict_type = PictureType::P;
                        info.width = seq.max_width;
                        info.height = seq.max_height;
                    } else if let Some(ft) = br.read_bits(2) {
                        let ft = ft as u8;
                        let show_frame = br.read_bit().unwrap_or(1) != 0;
                        if show_frame {
                            info.key_frame = Some(ft == AV1_FRAME_KEY);
                            info.pict_type = match ft {
                                AV1_FRAME_KEY | AV1_FRAME_INTRA_ONLY => PictureType::I,
                                AV1_FRAME_INTER | AV1_FRAME_SWITCH => PictureType::P,
                                _ => PictureType::None,
                            };
                            info.width = seq.max_width;
                            info.height = seq.max_height;
                        }
                    }
                }
            }
        }

        if let Some(seq) = &self.seq {
            info.profile = Some(seq.profile);
            info.level = Some(seq.level);
            info.format = Some(seq.format);
            info.color_space = seq.color_space;
            info.color_primaries = seq.color_primaries;
            info.color_trc = seq.color_trc;
            info.color_range = seq.color_range;
            if info.width == 0 {
                info.width = seq.max_width;
                info.height = seq.max_height;
            }
            let _ = (
                seq.decoder_model_info_present,
                seq.buffer_delay_length_minus_1,
                seq.frame_id_numbers_present,
                seq.additional_frame_id_length_minus_1,
                seq.delta_frame_id_length_minus_2,
            );
        }

        info
    }
}

impl CodecParser for Av1Parser {
    fn codec_id(&self) -> CodecId {
        CodecId::Av1
    }

    fn parse(&mut self, buf: &[u8]) -> ParsedPacketInfo {
        self.parse_packet(buf)
    }
}

// ===========================================================================
// H.264 / AVC parser (`FFmpeg/libavcodec/h264_parser.c`)
// ===========================================================================

/// Port of `ff_h264_parser` (`FFmpeg/libavcodec/h264_parser.c`).
#[derive(Debug, Default)]
pub struct H264Parser {
    width: u32,
    height: u32,
    profile: Option<i32>,
    level: Option<i32>,
}

impl H264Parser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Find the end offset of the first H.264 Annex-B access unit in `buf`
    /// (`h264_find_frame_end` subset). Returns `None` if no next frame start
    /// was found within `buf`.
    pub fn find_frame_end(buf: &[u8]) -> Option<usize> {
        let mut i = 0usize;
        let mut found_vcl = false;
        while i + 3 < buf.len() {
            let sc_len = if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
                3
            } else if i + 4 < buf.len()
                && buf[i] == 0
                && buf[i + 1] == 0
                && buf[i + 2] == 0
                && buf[i + 3] == 1
            {
                4
            } else {
                i += 1;
                continue;
            };
            let nal_pos = i + sc_len;
            if nal_pos >= buf.len() {
                break;
            }
            let nal_type = buf[nal_pos] & 0x1F;
            if matches!(nal_type, 6..=9) {
                if found_vcl {
                    return Some(i);
                }
            } else if matches!(nal_type, 1 | 2 | 5) {
                let first_mb = parse_ue_from_slice(&buf[nal_pos + 1..]);
                if found_vcl && first_mb == Some(0) {
                    return Some(i);
                }
                found_vcl = true;
            }
            i = nal_pos + 1;
        }
        None
    }

    pub fn parse_packet(&mut self, buf: &[u8]) -> ParsedPacketInfo {
        let mut info = ParsedPacketInfo {
            width: self.width,
            height: self.height,
            coded_width: (self.width + 15) & !15,
            coded_height: (self.height + 15) & !15,
            profile: self.profile,
            level: self.level,
            format: Some(PixelFormat::Yuv420p),
            ..Default::default()
        };

        // Scan Annex-B start codes to extract SPS and slice headers.
        let mut i = 0usize;
        while i + 3 < buf.len() {
            let sc_len = if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
                3
            } else if i + 4 < buf.len()
                && buf[i] == 0
                && buf[i + 1] == 0
                && buf[i + 2] == 0
                && buf[i + 3] == 1
            {
                4
            } else {
                i += 1;
                continue;
            };
            let nal_start = i + sc_len;
            if nal_start >= buf.len() {
                break;
            }
            let nal_type = buf[nal_start] & 0x1F;
            // Find next start code for this NALU's end
            let mut nal_end = nal_start + 1;
            while nal_end + 2 < buf.len() {
                if buf[nal_end] == 0
                    && buf[nal_end + 1] == 0
                    && (buf[nal_end + 2] == 1
                        || (nal_end + 3 < buf.len()
                            && buf[nal_end + 2] == 0
                            && buf[nal_end + 3] == 1))
                {
                    break;
                }
                nal_end += 1;
            }
            if nal_end + 2 >= buf.len() {
                nal_end = buf.len();
            }

            let nalu = &buf[nal_start..nal_end];
            if nal_type == 7 && nalu.len() >= 4 {
                self.profile = Some(i32::from(nalu[1]));
                self.level = Some(i32::from(nalu[3]));
                info.profile = self.profile;
                info.level = self.level;
                if let Some((w, h, _fps)) =
                    crate::codec::video::h264::probe_sps_info(&buf[i..nal_end])
                {
                    self.width = w;
                    self.height = h;
                    info.width = w;
                    info.height = h;
                    info.coded_width = (w + 15) & !15;
                    info.coded_height = (h + 15) & !15;
                }
            } else if matches!(nal_type, 1 | 2 | 5) && nalu.len() >= 2 {
                if nal_type == 5 {
                    info.key_frame = Some(true);
                } else if info.key_frame.is_none() {
                    info.key_frame = Some(false);
                }
                let mut br = BitReader::new(&nalu[1..]);
                let _first_mb = read_ue_golomb(&mut br);
                if let Some(st) = read_ue_golomb(&mut br) {
                    let st_mod = st % 5;
                    info.pict_type = match st_mod {
                        0 | 3 => PictureType::P,
                        1 => PictureType::B,
                        2 | 4 => PictureType::I,
                        _ => PictureType::None,
                    };
                }
            }
            i = nal_end;
        }
        info
    }
}

fn read_ue_golomb(br: &mut BitReader<'_>) -> Option<u32> {
    let mut zeros = 0usize;
    while zeros < 32 {
        if br.read_bit()? != 0 {
            break;
        }
        zeros += 1;
    }
    if zeros >= 32 {
        return None;
    }
    let suffix = br.read_bits(zeros)?;
    Some((1u32 << zeros) - 1 + suffix)
}

fn parse_ue_from_slice(slice: &[u8]) -> Option<u32> {
    let mut br = BitReader::new(slice);
    read_ue_golomb(&mut br)
}

impl CodecParser for H264Parser {
    fn codec_id(&self) -> CodecId {
        CodecId::H264
    }

    fn parse(&mut self, buf: &[u8]) -> ParsedPacketInfo {
        self.parse_packet(buf)
    }
}

// ===========================================================================
// AAC / AC-3 parser (`FFmpeg/libavcodec/{aac_ac3_parser,aac_parser,ac3_parser}.c`)
// ===========================================================================

const AAC_SR_TABLE: [i32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350, 0, 0,
    0,
];
const AAC_CH_TABLE: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 8];

const AC3_SR_TABLE: [i32; 3] = [48000, 44100, 32000];
const AC3_CH_TABLE: [usize; 8] = [2, 1, 2, 3, 3, 4, 4, 5];
const AC3_BITRATE_TABLE: [i64; 19] = [
    32000, 40000, 48000, 56000, 64000, 80000, 96000, 112000, 128000, 160000, 192000, 224000,
    256000, 320000, 384000, 448000, 512000, 576000, 640000,
];
const AC3_FRAME_SIZE_TABLE: [[usize; 3]; 38] = [
    [64, 69, 96],
    [64, 70, 96],
    [80, 87, 120],
    [80, 88, 120],
    [96, 104, 144],
    [96, 105, 144],
    [112, 121, 168],
    [112, 122, 168],
    [128, 139, 192],
    [128, 140, 192],
    [160, 174, 240],
    [160, 175, 240],
    [192, 208, 288],
    [192, 209, 288],
    [224, 243, 336],
    [224, 244, 336],
    [256, 278, 384],
    [256, 279, 384],
    [320, 348, 480],
    [320, 349, 480],
    [384, 417, 576],
    [384, 418, 576],
    [448, 487, 672],
    [448, 488, 672],
    [512, 557, 768],
    [512, 558, 768],
    [640, 696, 960],
    [640, 697, 960],
    [768, 835, 1152],
    [768, 836, 1152],
    [896, 975, 1344],
    [896, 976, 1344],
    [1024, 1114, 1536],
    [1024, 1115, 1536],
    [1152, 1253, 1728],
    [1152, 1254, 1728],
    [1280, 1393, 1920],
    [1280, 1394, 1920],
];

/// Port of `ff_aac_parser` / `ff_ac3_parser` (`aac_ac3_parser.c`).
#[derive(Debug)]
pub struct AacAc3Parser {
    codec_id: CodecId,
}

impl AacAc3Parser {
    pub fn new(codec_id: CodecId) -> Self {
        Self { codec_id }
    }

    pub fn parse_adts(buf: &[u8]) -> ParsedPacketInfo {
        let mut info = ParsedPacketInfo::default();
        if buf.len() < 7 || buf[0] != 0xFF || (buf[1] & 0xF6) != 0xF0 {
            return info;
        }
        let profile = ((buf[2] >> 6) & 0x03) as i32;
        let sr_idx = ((buf[2] >> 2) & 0x0F) as usize;
        let ch_cfg = (((buf[2] & 0x01) << 2) | ((buf[3] >> 6) & 0x03)) as usize;
        let frame_len = (((buf[3] & 0x03) as usize) << 11)
            | ((buf[4] as usize) << 3)
            | (((buf[5] >> 5) & 0x07) as usize);
        let rdb = (buf[6] & 0x03) as usize;
        let sr = AAC_SR_TABLE[sr_idx];
        if sr == 0 || frame_len < 7 {
            return info;
        }
        info.key_frame = Some(true);
        info.profile = Some(profile);
        info.sample_rate = sr;
        info.channels = AAC_CH_TABLE[ch_cfg.min(7)];
        info.frame_size = frame_len;
        info.samples = (rdb + 1) * 1024;
        info.bit_rate = (frame_len as i64 * 8 * sr as i64) / info.samples as i64;
        info
    }

    pub fn parse_ac3(buf: &[u8]) -> ParsedPacketInfo {
        let mut info = ParsedPacketInfo::default();
        if buf.len() < 7 || buf[0] != 0x0B || buf[1] != 0x77 {
            return info;
        }
        let fscod = (buf[4] >> 6) as usize;
        let frmsizecod = (buf[4] & 0x3F) as usize;
        let bsid = (buf[5] >> 3) & 0x1F;
        if fscod >= 3 || frmsizecod >= 38 || bsid > 10 {
            return info;
        }
        let sr = AC3_SR_TABLE[fscod];
        let acmod = (buf[6] >> 5) as usize;
        let mut bit_off = 51usize; // byte 6 bit 3
        if (acmod & 1) != 0 && acmod != 1 {
            bit_off += 2; // cmixlev
        }
        if (acmod & 4) != 0 {
            bit_off += 2; // surmixlev
        }
        if acmod == 2 {
            bit_off += 2; // dsurmod
        }
        let lfeon = if bit_off / 8 < buf.len() {
            ((buf[bit_off / 8] >> (7 - (bit_off & 7))) & 1) as usize
        } else {
            0
        };
        info.key_frame = Some(true);
        info.sample_rate = sr;
        info.channels = AC3_CH_TABLE[acmod] + lfeon;
        info.frame_size = AC3_FRAME_SIZE_TABLE[frmsizecod][fscod] * 2;
        info.samples = 1536;
        info.bit_rate = AC3_BITRATE_TABLE[frmsizecod / 2];
        info
    }
}

impl CodecParser for AacAc3Parser {
    fn codec_id(&self) -> CodecId {
        self.codec_id
    }

    fn parse(&mut self, buf: &[u8]) -> ParsedPacketInfo {
        match self.codec_id {
            CodecId::Ac3 => Self::parse_ac3(buf),
            _ => Self::parse_adts(buf),
        }
    }
}

// ===========================================================================
// MPEG Audio parser (`FFmpeg/libavcodec/{mpegaudio_parser,mpegaudiodecheader}.c`)
// ===========================================================================

const MPA_SR_TABLE: [[i32; 3]; 3] = [
    [44100, 48000, 32000], // MPEG-1
    [22050, 24000, 16000], // MPEG-2
    [11025, 12000, 8000],  // MPEG-2.5
];

const MPA_BITRATE_V1: [[i32; 15]; 3] = [
    [
        0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448,
    ], // L1
    [
        0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
    ], // L2
    [
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
    ], // L3
];

const MPA_BITRATE_V2: [[i32; 15]; 3] = [
    [
        0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
    ], // L1
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160], // L2
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160], // L3
];

/// Port of `ff_mpegaudio_parser` (`mpegaudio_parser.c`).
#[derive(Debug)]
pub struct MpegAudioParser {
    codec_id: CodecId,
}

impl MpegAudioParser {
    pub fn new(codec_id: CodecId) -> Self {
        Self { codec_id }
    }

    pub fn parse_header(buf: &[u8]) -> ParsedPacketInfo {
        let mut info = ParsedPacketInfo::default();
        if buf.len() < 4 {
            return info;
        }
        let h = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if (h & 0xFFE0_0000) != 0xFFE0_0000 {
            return info;
        }
        let ver_bits = (h >> 19) & 3;
        let layer_bits = (h >> 17) & 3;
        let br_idx = ((h >> 12) & 0xF) as usize;
        let sr_idx = ((h >> 10) & 3) as usize;
        let padding = ((h >> 9) & 1) as usize;
        let mode = (h >> 6) & 3;

        if ver_bits == 1 || layer_bits == 0 || br_idx == 0 || br_idx == 15 || sr_idx == 3 {
            return info;
        }
        let layer = (4 - layer_bits) as usize; // 1, 2, 3
        let lsf = ver_bits != 3; // MPEG-2 / 2.5
        let ver_row = match ver_bits {
            3 => 0, // MPEG-1
            2 => 1, // MPEG-2
            0 => 2, // MPEG-2.5
            _ => return info,
        };
        let sr = MPA_SR_TABLE[ver_row][sr_idx];
        let br_kbps = if lsf {
            MPA_BITRATE_V2[layer - 1][br_idx]
        } else {
            MPA_BITRATE_V1[layer - 1][br_idx]
        };
        let bit_rate = i64::from(br_kbps) * 1000;
        let samples = match layer {
            1 => 384,
            2 => 1152,
            _ => {
                if lsf {
                    576
                } else {
                    1152
                }
            }
        };
        let frame_size = match layer {
            1 => ((12 * bit_rate / i64::from(sr) + padding as i64) * 4) as usize,
            2 => (144 * bit_rate / i64::from(sr) + padding as i64) as usize,
            _ => {
                (((if lsf { 72 } else { 144 }) * bit_rate) / i64::from(sr) + padding as i64)
                    as usize
            }
        };
        info.key_frame = Some(true);
        info.sample_rate = sr;
        info.channels = if mode == 3 { 1 } else { 2 };
        info.bit_rate = bit_rate;
        info.samples = samples;
        info.frame_size = frame_size;
        info
    }
}

impl CodecParser for MpegAudioParser {
    fn codec_id(&self) -> CodecId {
        self.codec_id
    }

    fn parse(&mut self, buf: &[u8]) -> ParsedPacketInfo {
        Self::parse_header(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vp8_parser_extracts_keyframe_and_dimensions() {
        // Keyframe (bit0=0), profile 0, sync code 9d 01 2a, 320x240
        let mut pkt = [0u8; 10];
        pkt[0] = 0x10; // keyframe, profile=0, show=1
        pkt[3..6].copy_from_slice(&[0x9D, 0x01, 0x2A]);
        pkt[6..8].copy_from_slice(&320u16.to_le_bytes());
        pkt[8..10].copy_from_slice(&240u16.to_le_bytes());

        let info = Vp8Parser::parse_packet(&pkt);
        assert_eq!(info.key_frame, Some(true));
        assert_eq!(info.pict_type, PictureType::I);
        assert_eq!(info.width, 320);
        assert_eq!(info.height, 240);
        assert_eq!(info.format, Some(PixelFormat::Yuv420p));

        // Inter frame (bit0=1), profile 1
        let inter = [0x03u8, 0x00, 0x00];
        let info2 = Vp8Parser::parse_packet(&inter);
        assert_eq!(info2.key_frame, Some(false));
        assert_eq!(info2.pict_type, PictureType::P);
        assert_eq!(info2.profile, Some(1));
    }

    #[test]
    fn vp9_parser_extracts_profile_and_keyframe() {
        // marker=10 (2), profile=00 (0), show_existing=0, frame_type=0 (key) -> 0b1000_0000 = 0x80
        let key = [0x80u8];
        let info = Vp9Parser::parse_packet(&key);
        assert_eq!(info.profile, Some(0));
        assert_eq!(info.key_frame, Some(true));
        assert_eq!(info.pict_type, PictureType::I);

        // marker=10, profile_low=0, profile_high=1 (profile=2), show_existing=0, frame_type=1 (inter)
        // bits: 10 0 1 0 1 00 = 0x94
        let inter = [0x94u8];
        let info2 = Vp9Parser::parse_packet(&inter);
        assert_eq!(info2.profile, Some(2));
        assert_eq!(info2.key_frame, Some(false));
        assert_eq!(info2.pict_type, PictureType::P);
    }

    #[test]
    fn av1_leb128_roundtrips() {
        assert_eq!(read_av1_leb128(&[0x05]), Some((5, 1)));
        assert_eq!(read_av1_leb128(&[0x81, 0x01]), Some((129, 2)));
        assert_eq!(read_av1_leb128(&[0x80, 0x80, 0x01]), Some((16384, 3)));
    }

    #[test]
    fn h264_aac_ac3_and_mpegaudio_parsers() {
        // H.264 IDR slice (nal_type=5, first_mb=0 => '1', slice_type=2 (I) => '011', bit stream: 1 011 0000 = 0xB0)
        let idr = [0x00u8, 0x00, 0x00, 0x01, 0x65, 0xB0];
        let mut hp = H264Parser::new();
        let hi = hp.parse(&idr);
        assert_eq!(hi.key_frame, Some(true));
        assert_eq!(hi.pict_type, PictureType::I);

        // Two concatenated Annex-B access units -> find_frame_end locates second start code
        let two = [0, 0, 1, 0x65, 0xB0, 0, 0, 1, 0x41, 0x80];
        assert_eq!(H264Parser::find_frame_end(&two), Some(5));

        // ADTS AAC: profile=1 (LC), sr_idx=4 (44100 Hz), ch=2, frame_len=256
        let adts = [0xFFu8, 0xF1, 0x50, 0x80, 0x20, 0x1F, 0xFC];
        let ai = AacAc3Parser::parse_adts(&adts);
        assert_eq!(ai.sample_rate, 44100);
        assert_eq!(ai.channels, 2);
        assert_eq!(ai.frame_size, 256);
        assert_eq!(ai.samples, 1024);

        // AC-3 sync frame: 48 kHz (fscod=0), 192 kbps (frmsizecod=20), bsid=8, acmod=2 (stereo), lfe=0
        let ac3 = [0x0Bu8, 0x77, 0x00, 0x00, 0x14, 0x40, 0x40];
        let ci = AacAc3Parser::parse_ac3(&ac3);
        assert_eq!(ci.sample_rate, 48000);
        assert_eq!(ci.channels, 2);
        assert_eq!(ci.bit_rate, 192000);
        assert_eq!(ci.frame_size, 768);
        assert_eq!(ci.samples, 1536);

        // MPEG-1 Layer III, 128 kbps (idx=9), 44100 Hz (idx=0), padding=0, stereo (mode=0)
        // 0xFF 0xFB 0x90 0x00
        let mp3 = [0xFFu8, 0xFB, 0x90, 0x00];
        let mi = MpegAudioParser::parse_header(&mp3);
        assert_eq!(mi.sample_rate, 44100);
        assert_eq!(mi.channels, 2);
        assert_eq!(mi.bit_rate, 128000);
        assert_eq!(mi.frame_size, 417);
        assert_eq!(mi.samples, 1152);
    }
}
