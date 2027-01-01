//! Matroska / WebM multi-stream container demuxer — port of
//! `FFmpeg/libavformat/{matroska.h, matroska.c, matroskadec.c}`.
//!
//! Supports:
//! - EBML header + DocType probing (`matroska`, `webm`)
//! - Multi-stream `Segment` (`Info`, `Tracks`, `Cluster`, skipping `SeekHead`,
//!   `Cues`, `Tags`, `Chapters`, `Attachments`, `Void`, `CRC32`)
//! - Video codecs: `V_VP8`, `V_VP9`, `V_AV1` (`av1C` extradata),
//!   `V_MPEG4/ISO/AVC` (`avcC` → Annex-B), `V_MPEG1`, `V_MPEG2`, `V_MJPEG`,
//!   `V_UNCOMPRESSED`
//! - Audio codecs: `A_AAC` (+ `AudioSpecificConfig` → ADTS framing),
//!   `A_FLAC` (`fLaC` + `STREAMINFO`), `A_AC3`, `A_MPEG/L1..L3`, `A_OPUS`,
//!   `A_VORBIS`, `A_PCM/INT/LIT`, `A_PCM/INT/BIG`, `A_PCM/FLOAT/IEEE`
//! - Content encodings: Header Stripping (`CompAlgo=3`) and Zlib (`CompAlgo=0`)
//! - Streaming Cluster parser: `SimpleBlock`, `BlockGroup` (`Block`,
//!   `BlockDuration`, `ReferenceBlock`, `DiscardPadding`), and Xiph / Fixed /
//!   EBML lacing

use std::collections::{HashMap, VecDeque};

use crate::{
    NOPTS,
    codec::{
        audio::flac::StreamInfo,
        packet::{Packet, PacketFlags},
        params::{CodecId, CodecParameters, MediaType},
        video::{
            av1::obu::Av1BitstreamState,
            h264::{avcc_to_annex_b, probe_sps_info},
            image::zlib_ffi,
        },
    },
    fferror::{Error, Result},
    util::{
        channel_layout::ChannelLayout,
        color::{ColorPrimaries, ColorRange, ColorSpace, ColorTrc},
        pixfmt::PixelFormat,
        rational::Rational,
        samplefmt::SampleFormat,
    },
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
};

// EBML & Matroska element IDs (`FFmpeg/libavformat/matroska.h`).
const EBML_ID_HEADER: u32 = 0x1A45_DFA3;
const EBML_ID_DOCTYPE: u32 = 0x4282;

const MATROSKA_ID_SEGMENT: u32 = 0x1853_8067;
const MATROSKA_ID_INFO: u32 = 0x1549_A966;
const MATROSKA_ID_TRACKS: u32 = 0x1654_AE6B;
const MATROSKA_ID_CLUSTER: u32 = 0x1F43_B675;

const MATROSKA_ID_TIMECODESCALE: u32 = 0x2A_D7B1;
const MATROSKA_ID_DURATION: u32 = 0x4489;

const MATROSKA_ID_TRACKENTRY: u32 = 0xAE;
const MATROSKA_ID_TRACKNUMBER: u32 = 0xD7;
const MATROSKA_ID_TRACKTYPE: u32 = 0x83;
const MATROSKA_ID_TRACKVIDEO: u32 = 0xE0;
const MATROSKA_ID_TRACKAUDIO: u32 = 0xE1;
const MATROSKA_ID_CODECID: u32 = 0x86;
const MATROSKA_ID_CODECPRIVATE: u32 = 0x63A2;
const MATROSKA_ID_TRACKDEFAULTDURATION: u32 = 0x23_E383;
const MATROSKA_ID_CODECDELAY: u32 = 0x56AA;
const MATROSKA_ID_TRACKCONTENTENCODINGS: u32 = 0x6D80;
const MATROSKA_ID_TRACKCONTENTENCODING: u32 = 0x6240;
const MATROSKA_ID_ENCODINGCOMPRESSION: u32 = 0x5034;
const MATROSKA_ID_ENCODINGCOMPALGO: u32 = 0x4254;
const MATROSKA_ID_ENCODINGCOMPSETTINGS: u32 = 0x4255;

const MATROSKA_ID_VIDEOPIXELWIDTH: u32 = 0xB0;
const MATROSKA_ID_VIDEOPIXELHEIGHT: u32 = 0xBA;
const MATROSKA_ID_VIDEODISPLAYWIDTH: u32 = 0x54B0;
const MATROSKA_ID_VIDEODISPLAYHEIGHT: u32 = 0x54BA;
const MATROSKA_ID_VIDEOCOLOR: u32 = 0x55B0;
const MATROSKA_ID_VIDEOCOLORMATRIXCOEFF: u32 = 0x55B1;
const MATROSKA_ID_VIDEOCOLORBITSPERCHANNEL: u32 = 0x55B2;
const MATROSKA_ID_VIDEOCOLORCHROMASUBHORZ: u32 = 0x55B3;
const MATROSKA_ID_VIDEOCOLORCHROMASUBVERT: u32 = 0x55B4;
const MATROSKA_ID_VIDEOCOLORRANGE: u32 = 0x55B9;
const MATROSKA_ID_VIDEOCOLORTRANSFERCHARACTERISTICS: u32 = 0x55BA;
const MATROSKA_ID_VIDEOCOLORPRIMARIES: u32 = 0x55BB;

const MATROSKA_ID_AUDIOSAMPLINGFREQ: u32 = 0xB5;
const MATROSKA_ID_AUDIOOUTSAMPLINGFREQ: u32 = 0x78B5;
const MATROSKA_ID_AUDIOBITDEPTH: u32 = 0x6264;
const MATROSKA_ID_AUDIOCHANNELS: u32 = 0x9F;

const MATROSKA_ID_CLUSTERTIMECODE: u32 = 0xE7;
const MATROSKA_ID_SIMPLEBLOCK: u32 = 0xA3;
const MATROSKA_ID_BLOCKGROUP: u32 = 0xA0;
const MATROSKA_ID_BLOCK: u32 = 0xA1;
const MATROSKA_ID_BLOCKDURATION: u32 = 0x9B;
const MATROSKA_ID_BLOCKREFERENCE: u32 = 0xFB;
const MATROSKA_ID_DISCARDPADDING: u32 = 0x75A2;

const TRACK_TYPE_VIDEO: u64 = 1;
const TRACK_TYPE_AUDIO: u64 = 2;

const COMP_ALGO_ZLIB: u64 = 0;
const COMP_ALGO_HEADERSTRIP: u64 = 3;

const AAC_SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

/// Port of `matroska_probe` (`FFmpeg/libavformat/matroskadec.c`).
pub fn probe(buf: &[u8]) -> u32 {
    if buf.len() < 4 || buf[..4] != [0x1A, 0x45, 0xDF, 0xA3] {
        return 0;
    }
    let Some((size_opt, n)) = parse_vint_size(&buf[4..]) else {
        return 0;
    };
    let hdr_start = 4 + n;
    let hdr_end = match size_opt {
        Some(sz) => hdr_start.saturating_add(sz as usize).min(buf.len()),
        None => buf.len(),
    };
    let mut pos = hdr_start;
    while pos < hdr_end {
        let Some((id, id_len)) = parse_vint_id(&buf[pos..hdr_end]) else {
            break;
        };
        pos += id_len;
        let Some((elem_sz, sz_len)) = parse_vint_size(&buf[pos..hdr_end]) else {
            break;
        };
        pos += sz_len;
        let len = elem_sz.unwrap_or(0) as usize;
        if pos + len > hdr_end {
            break;
        }
        if id == EBML_ID_DOCTYPE {
            let doc = &buf[pos..pos + len];
            if doc == b"matroska" || doc == b"webm" {
                return PROBE_SCORE_MAX;
            }
        }
        pos += len;
    }
    PROBE_SCORE_MAX / 2
}

// ---------------------------------------------------------------------------
// EBML VINT & primitive readers
// ---------------------------------------------------------------------------

fn parse_vint_id(buf: &[u8]) -> Option<(u32, usize)> {
    let first = *buf.first()?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || len > buf.len() {
        return None;
    }
    let mut val = 0u32;
    for &b in &buf[..len] {
        val = (val << 8) | u32::from(b);
    }
    Some((val, len))
}

/// Returns `(Some(size), bytes_consumed)` or `(None, bytes_consumed)` for
/// EBML unknown/streaming size (all value bits 1).
fn parse_vint_size(buf: &[u8]) -> Option<(Option<u64>, usize)> {
    let first = *buf.first()?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || len > buf.len() {
        return None;
    }
    let mask = if len == 8 {
        0u8
    } else {
        (1u8 << (8 - len)) - 1
    };
    let mut val = u64::from(first & mask);
    for &b in &buf[1..len] {
        val = (val << 8) | u64::from(b);
    }
    let unknown_sentinel = (1u64 << (7 * len)) - 1;
    if val == unknown_sentinel {
        Some((None, len))
    } else {
        Some((Some(val), len))
    }
}

fn parse_vint_signed(buf: &[u8]) -> Option<(i64, usize)> {
    let (size_opt, len) = parse_vint_size(buf)?;
    let raw = size_opt?;
    let bias = (1i64 << (7 * len - 1)) - 1;
    Some((raw as i64 - bias, len))
}

fn read_be_uint(buf: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in buf.iter().take(8) {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn read_be_sint(buf: &[u8]) -> i64 {
    if buf.is_empty() {
        return 0;
    }
    let mut v = if (buf[0] & 0x80) != 0 { -1i64 } else { 0i64 };
    for &b in buf.iter().take(8) {
        v = (v << 8) | i64::from(b);
    }
    v
}

fn read_be_float(buf: &[u8]) -> f64 {
    match buf.len() {
        4 => f32::from_bits(u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])) as f64,
        8 => f64::from_bits(u64::from_be_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ])),
        _ => 0.0,
    }
}

fn io_read_exact(io: &mut IoContext, buf: &mut [u8]) -> Result<()> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = io.read(&mut buf[off..])?;
        if n == 0 {
            return Err(Error::Eof);
        }
        off += n;
    }
    Ok(())
}

/// Read an EBML element header `(id, size_opt)` from `io`. Returns `Ok(None)` on clean EOF.
fn io_read_ebml_header(io: &mut IoContext) -> Result<Option<(u32, Option<u64>)>> {
    let mut b0 = [0u8; 1];
    match io.read(&mut b0) {
        Ok(0) | Err(Error::Eof) => return Ok(None),
        Ok(_) => {}
        Err(e) => return Err(e),
    }
    if b0[0] == 0 {
        return Err(Error::InvalidData("invalid EBML ID byte 0x00".into()));
    }
    let id_len = b0[0].leading_zeros() as usize + 1;
    if id_len > 4 {
        return Err(Error::InvalidData(format!(
            "EBML element ID length {id_len} > 4"
        )));
    }
    let mut id_buf = [0u8; 4];
    id_buf[0] = b0[0];
    if id_len > 1 {
        io_read_exact(io, &mut id_buf[1..id_len])?;
    }
    let (id, _) = parse_vint_id(&id_buf[..id_len])
        .ok_or_else(|| Error::InvalidData("malformed EBML ID".into()))?;

    let mut s0 = [0u8; 1];
    io_read_exact(io, &mut s0)?;
    if s0[0] == 0 {
        return Err(Error::InvalidData("invalid EBML size byte 0x00".into()));
    }
    let sz_len = s0[0].leading_zeros() as usize + 1;
    if sz_len > 8 {
        return Err(Error::InvalidData(format!(
            "EBML element size length {sz_len} > 8"
        )));
    }
    let mut sz_buf = [0u8; 8];
    sz_buf[0] = s0[0];
    if sz_len > 1 {
        io_read_exact(io, &mut sz_buf[1..sz_len])?;
    }
    let (size_opt, _) = parse_vint_size(&sz_buf[..sz_len])
        .ok_or_else(|| Error::InvalidData("malformed EBML size".into()))?;
    Ok(Some((id, size_opt)))
}

fn io_read_vec(io: &mut IoContext, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    if len > 0 {
        io_read_exact(io, &mut buf)?;
    }
    Ok(buf)
}

// ---------------------------------------------------------------------------
// Track metadata & packet transforms
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum ContentDecode {
    None,
    HeaderStrip(Vec<u8>),
    Zlib,
}

#[derive(Clone)]
enum PacketTransform {
    Raw,
    Avcc {
        nal_len_size: usize,
        sps_pps_annex_b: Vec<u8>,
        sent_extradata: bool,
    },
    AacAdts {
        profile_m1: u8,
        sr_index: u8,
        chan_cfg: u8,
    },
}

struct TrackInfo {
    stream_index: u32,
    codec_id: CodecId,
    is_audio: bool,
    sample_rate: i32,
    time_base: Rational,
    default_duration_ticks: i64,
    content_decode: ContentDecode,
    transform: PacketTransform,
}

#[derive(Default)]
struct RawTrack {
    track_number: u64,
    track_type: u64,
    codec_id_str: String,
    codec_private: Vec<u8>,
    default_duration_ns: u64,
    codec_delay_ns: u64,
    // Video
    pixel_width: u32,
    pixel_height: u32,
    display_width: u32,
    display_height: u32,
    color_matrix: Option<u8>,
    color_primaries: Option<u8>,
    color_trc: Option<u8>,
    color_range: Option<u8>,
    bits_per_channel: Option<u8>,
    chroma_sub_h: Option<u8>,
    chroma_sub_v: Option<u8>,
    // Audio
    sampling_freq: f64,
    output_sampling_freq: f64,
    channels: usize,
    bit_depth: u32,
    // Content encoding
    comp_algo: Option<u64>,
    comp_settings: Vec<u8>,
}

fn parse_track_video(buf: &[u8], tr: &mut RawTrack) {
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some((id, il)) = parse_vint_id(&buf[pos..]) else {
            break;
        };
        pos += il;
        let Some((Some(sz), sl)) = parse_vint_size(&buf[pos..]) else {
            break;
        };
        pos += sl;
        let end = pos.saturating_add(sz as usize).min(buf.len());
        let data = &buf[pos..end];
        match id {
            MATROSKA_ID_VIDEOPIXELWIDTH => tr.pixel_width = read_be_uint(data) as u32,
            MATROSKA_ID_VIDEOPIXELHEIGHT => tr.pixel_height = read_be_uint(data) as u32,
            MATROSKA_ID_VIDEODISPLAYWIDTH => tr.display_width = read_be_uint(data) as u32,
            MATROSKA_ID_VIDEODISPLAYHEIGHT => tr.display_height = read_be_uint(data) as u32,
            MATROSKA_ID_VIDEOCOLOR => parse_video_color(data, tr),
            _ => {}
        }
        pos = end;
    }
}

fn parse_video_color(buf: &[u8], tr: &mut RawTrack) {
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some((id, il)) = parse_vint_id(&buf[pos..]) else {
            break;
        };
        pos += il;
        let Some((Some(sz), sl)) = parse_vint_size(&buf[pos..]) else {
            break;
        };
        pos += sl;
        let end = pos.saturating_add(sz as usize).min(buf.len());
        let data = &buf[pos..end];
        match id {
            MATROSKA_ID_VIDEOCOLORMATRIXCOEFF => tr.color_matrix = Some(read_be_uint(data) as u8),
            MATROSKA_ID_VIDEOCOLORPRIMARIES => tr.color_primaries = Some(read_be_uint(data) as u8),
            MATROSKA_ID_VIDEOCOLORTRANSFERCHARACTERISTICS => {
                tr.color_trc = Some(read_be_uint(data) as u8)
            }
            MATROSKA_ID_VIDEOCOLORRANGE => tr.color_range = Some(read_be_uint(data) as u8),
            MATROSKA_ID_VIDEOCOLORBITSPERCHANNEL => {
                tr.bits_per_channel = Some(read_be_uint(data) as u8)
            }
            MATROSKA_ID_VIDEOCOLORCHROMASUBHORZ => tr.chroma_sub_h = Some(read_be_uint(data) as u8),
            MATROSKA_ID_VIDEOCOLORCHROMASUBVERT => tr.chroma_sub_v = Some(read_be_uint(data) as u8),
            _ => {}
        }
        pos = end;
    }
}

fn parse_track_audio(buf: &[u8], tr: &mut RawTrack) {
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some((id, il)) = parse_vint_id(&buf[pos..]) else {
            break;
        };
        pos += il;
        let Some((Some(sz), sl)) = parse_vint_size(&buf[pos..]) else {
            break;
        };
        pos += sl;
        let end = pos.saturating_add(sz as usize).min(buf.len());
        let data = &buf[pos..end];
        match id {
            MATROSKA_ID_AUDIOSAMPLINGFREQ => tr.sampling_freq = read_be_float(data),
            MATROSKA_ID_AUDIOOUTSAMPLINGFREQ => tr.output_sampling_freq = read_be_float(data),
            MATROSKA_ID_AUDIOCHANNELS => tr.channels = read_be_uint(data) as usize,
            MATROSKA_ID_AUDIOBITDEPTH => tr.bit_depth = read_be_uint(data) as u32,
            _ => {}
        }
        pos = end;
    }
}

fn parse_content_encodings(buf: &[u8], tr: &mut RawTrack) {
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some((id, il)) = parse_vint_id(&buf[pos..]) else {
            break;
        };
        pos += il;
        let Some((Some(sz), sl)) = parse_vint_size(&buf[pos..]) else {
            break;
        };
        pos += sl;
        let end = pos.saturating_add(sz as usize).min(buf.len());
        let data = &buf[pos..end];
        if id == MATROSKA_ID_TRACKCONTENTENCODING {
            let mut ep = 0usize;
            while ep < data.len() {
                let Some((eid, eil)) = parse_vint_id(&data[ep..]) else {
                    break;
                };
                ep += eil;
                let Some((Some(esz), esl)) = parse_vint_size(&data[ep..]) else {
                    break;
                };
                ep += esl;
                let eend = ep.saturating_add(esz as usize).min(data.len());
                if eid == MATROSKA_ID_ENCODINGCOMPRESSION {
                    let cdata = &data[ep..eend];
                    let mut cp = 0usize;
                    let mut algo = 0u64; // Matroska default CompAlgo = 0 (zlib)
                    while cp < cdata.len() {
                        let Some((cid, cil)) = parse_vint_id(&cdata[cp..]) else {
                            break;
                        };
                        cp += cil;
                        let Some((Some(csz), csl)) = parse_vint_size(&cdata[cp..]) else {
                            break;
                        };
                        cp += csl;
                        let cend = cp.saturating_add(csz as usize).min(cdata.len());
                        match cid {
                            MATROSKA_ID_ENCODINGCOMPALGO => {
                                algo = read_be_uint(&cdata[cp..cend]);
                            }
                            MATROSKA_ID_ENCODINGCOMPSETTINGS => {
                                tr.comp_settings = cdata[cp..cend].to_vec();
                            }
                            _ => {}
                        }
                        cp = cend;
                    }
                    tr.comp_algo = Some(algo);
                }
                ep = eend;
            }
        }
        pos = end;
    }
}

fn parse_track_entry(buf: &[u8]) -> RawTrack {
    let mut tr = RawTrack {
        sampling_freq: 8000.0,
        channels: 1,
        ..Default::default()
    };
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some((id, il)) = parse_vint_id(&buf[pos..]) else {
            break;
        };
        pos += il;
        let Some((Some(sz), sl)) = parse_vint_size(&buf[pos..]) else {
            break;
        };
        pos += sl;
        let end = pos.saturating_add(sz as usize).min(buf.len());
        let data = &buf[pos..end];
        match id {
            MATROSKA_ID_TRACKNUMBER => tr.track_number = read_be_uint(data),
            MATROSKA_ID_TRACKTYPE => tr.track_type = read_be_uint(data),
            MATROSKA_ID_CODECID => {
                let trimmed = data.split(|&b| b == 0).next().unwrap_or(data);
                tr.codec_id_str = String::from_utf8_lossy(trimmed).into_owned();
            }
            MATROSKA_ID_CODECPRIVATE => tr.codec_private = data.to_vec(),
            MATROSKA_ID_TRACKDEFAULTDURATION => tr.default_duration_ns = read_be_uint(data),
            MATROSKA_ID_CODECDELAY => tr.codec_delay_ns = read_be_uint(data),
            MATROSKA_ID_TRACKVIDEO => parse_track_video(data, &mut tr),
            MATROSKA_ID_TRACKAUDIO => parse_track_audio(data, &mut tr),
            MATROSKA_ID_TRACKCONTENTENCODINGS => parse_content_encodings(data, &mut tr),
            _ => {}
        }
        pos = end;
    }
    tr
}

fn map_codec_id(id_str: &str, bit_depth: u32) -> CodecId {
    match id_str {
        "V_VP8" => CodecId::Vp8,
        "V_VP9" => CodecId::Vp9,
        "V_AV1" => CodecId::Av1,
        "V_MPEG4/ISO/AVC" => CodecId::H264,
        "V_MPEG1" => CodecId::Mpeg1video,
        "V_MPEG2" => CodecId::Mpeg2video,
        "V_MJPEG" => CodecId::Mjpeg,
        "V_UNCOMPRESSED" => CodecId::Rawvideo,
        "A_FLAC" => CodecId::Flac,
        "A_AC3" => CodecId::Ac3,
        "A_MPEG/L1" => CodecId::Mp1,
        "A_MPEG/L2" => CodecId::Mp2,
        "A_MPEG/L3" => CodecId::Mp3,
        "A_OPUS" | "A_OPUS/EXPERIMENTAL" => CodecId::Opus,
        "A_VORBIS" => CodecId::Vorbis,
        "A_PCM/INT/LIT" => match bit_depth {
            8 => CodecId::PcmU8,
            24 => CodecId::PcmS24le,
            32 => CodecId::PcmS32le,
            _ => CodecId::PcmS16le,
        },
        "A_PCM/INT/BIG" => match bit_depth {
            24 => CodecId::PcmS24be,
            32 => CodecId::PcmS32be,
            _ => CodecId::PcmS16be,
        },
        "A_PCM/FLOAT/IEEE" => match bit_depth {
            64 => CodecId::PcmF64le,
            _ => CodecId::PcmF32le,
        },
        s if s == "A_AAC" || s.starts_with("A_AAC/") => CodecId::Aac,
        _ => CodecId::None,
    }
}

fn build_stream_and_track(
    raw: RawTrack,
    stream_index: u32,
    timecode_scale_ns: u64,
    segment_duration_ticks: Option<i64>,
) -> Option<(Stream, TrackInfo)> {
    let codec_id = map_codec_id(&raw.codec_id_str, raw.bit_depth);
    if codec_id == CodecId::None {
        return None;
    }

    let content_decode = match raw.comp_algo {
        Some(COMP_ALGO_HEADERSTRIP) => ContentDecode::HeaderStrip(raw.comp_settings.clone()),
        Some(COMP_ALGO_ZLIB) => ContentDecode::Zlib,
        _ => ContentDecode::None,
    };

    // Container timestamp tick in seconds = timecode_scale_ns / 1_000_000_000.
    let (tb_num, tb_den) =
        Rational::reduce(timecode_scale_ns as i64, 1_000_000_000, i32::MAX as i64);
    let _ = tb_den;
    let time_base = tb_num;
    let default_duration_ticks = if raw.default_duration_ns > 0 && timecode_scale_ns > 0 {
        (raw.default_duration_ns / timecode_scale_ns) as i64
    } else {
        0
    };

    if raw.track_type == TRACK_TYPE_VIDEO {
        let mut st = Stream::new_video(stream_index);
        st.time_base = time_base;
        st.start_time = 0;
        if let Some(d) = segment_duration_ticks {
            st.duration = d;
        }
        if raw.default_duration_ns > 0 {
            let (fps, _) = Rational::reduce(
                1_000_000_000,
                raw.default_duration_ns as i64,
                i32::MAX as i64,
            );
            st.avg_frame_rate = fps;
            st.r_frame_rate = fps;
        }
        st.codecpar = CodecParameters {
            codec_type: MediaType::Video,
            codec_id,
            width: raw.pixel_width,
            height: raw.pixel_height,
            format: infer_video_pix_fmt(&raw, codec_id),
            framerate: st.avg_frame_rate,
            extradata: raw.codec_private.clone(),
            ..CodecParameters::default()
        };
        if let Some(m) = raw.color_matrix {
            st.codecpar.color_space = ColorSpace::from_av(m);
        }
        if let Some(p) = raw.color_primaries {
            st.codecpar.color_primaries = ColorPrimaries::from_av(p);
        }
        if let Some(t) = raw.color_trc {
            st.codecpar.color_trc = ColorTrc::from_av(t);
        }
        if let Some(r) = raw.color_range {
            st.codecpar.color_range = match r {
                1 => ColorRange::Mpeg,
                2 => ColorRange::Jpeg,
                _ => ColorRange::Unspecified,
            };
        }

        let mut transform = PacketTransform::Raw;
        match codec_id {
            CodecId::H264 => {
                if let Some((sps_pps, nal_len_size)) = avcc_to_annex_b(&raw.codec_private) {
                    if let Some((w, h, fps)) = probe_sps_info(&sps_pps) {
                        if st.codecpar.width == 0 {
                            st.codecpar.width = w;
                        }
                        if st.codecpar.height == 0 {
                            st.codecpar.height = h;
                        }
                        if st.avg_frame_rate.num == 0 {
                            st.avg_frame_rate = fps;
                            st.r_frame_rate = fps;
                            st.codecpar.framerate = fps;
                        }
                    }
                    st.codecpar.extradata = sps_pps.clone();
                    transform = PacketTransform::Avcc {
                        nal_len_size,
                        sps_pps_annex_b: sps_pps,
                        sent_extradata: false,
                    };
                }
            }
            CodecId::Av1 => {
                let mut bs = Av1BitstreamState::new();
                if let Ok(Some(seq)) = bs.parse_av1c_extradata(&raw.codec_private) {
                    if st.codecpar.width == 0 {
                        st.codecpar.width = seq.max_width();
                    }
                    if st.codecpar.height == 0 {
                        st.codecpar.height = seq.max_height();
                    }
                    if let Some(fmt) = seq.color_config.pixel_format() {
                        st.codecpar.format = fmt;
                    }
                    st.codecpar.color_primaries = seq.color_config.color_primaries_enum();
                    st.codecpar.color_trc = seq.color_config.color_trc_enum();
                    st.codecpar.color_space = seq.color_config.color_space_enum();
                    st.codecpar.color_range = seq.color_config.color_range_enum();
                }
            }
            _ => {}
        }

        let info = TrackInfo {
            stream_index,
            codec_id,
            is_audio: false,
            sample_rate: 0,
            time_base,
            default_duration_ticks,
            content_decode,
            transform,
        };
        Some((st, info))
    } else if raw.track_type == TRACK_TYPE_AUDIO {
        let mut st = Stream::new_audio(stream_index);
        let mut sample_rate = if raw.output_sampling_freq > 0.0 {
            raw.output_sampling_freq.round() as i32
        } else {
            raw.sampling_freq.round() as i32
        };
        let mut channels = raw.channels.max(1);
        let mut extradata = raw.codec_private.clone();
        let mut sample_fmt = match codec_id {
            CodecId::PcmU8 => SampleFormat::U8,
            CodecId::PcmS16le | CodecId::PcmS16be => SampleFormat::S16,
            CodecId::PcmS24le | CodecId::PcmS24be | CodecId::PcmS32le | CodecId::PcmS32be => {
                SampleFormat::S32
            }
            CodecId::PcmF32le => SampleFormat::Flt,
            CodecId::PcmF64le => SampleFormat::Dbl,
            CodecId::Flac => {
                if raw.bit_depth > 16 {
                    SampleFormat::S32
                } else {
                    SampleFormat::S16
                }
            }
            _ => SampleFormat::Fltp,
        };
        let mut transform = PacketTransform::Raw;

        match codec_id {
            CodecId::Aac => {
                let (profile_m1, sr_index, chan_cfg) =
                    parse_aac_config(&raw.codec_private, &raw.codec_id_str, sample_rate, channels);
                if (sr_index as usize) < AAC_SAMPLE_RATES.len() {
                    sample_rate = AAC_SAMPLE_RATES[sr_index as usize] as i32;
                }
                if chan_cfg > 0 {
                    channels = chan_cfg as usize;
                }
                transform = PacketTransform::AacAdts {
                    profile_m1,
                    sr_index,
                    chan_cfg,
                };
            }
            CodecId::Flac => {
                // Matroska `A_FLAC` CodecPrivate holds `"fLaC"` + metadata blocks.
                // Extract the raw 34-byte STREAMINFO payload for `FlacDecoder`.
                if let Some(si_bytes) = extract_flac_streaminfo(&raw.codec_private) {
                    if let Ok(si) = StreamInfo::parse(si_bytes) {
                        sample_rate = si.sample_rate as i32;
                        channels = si.channels as usize;
                        sample_fmt = if si.bps > 16 {
                            SampleFormat::S32
                        } else {
                            SampleFormat::S16
                        };
                    }
                    extradata = si_bytes.to_vec();
                }
            }
            _ => {}
        }

        st.time_base = time_base;
        st.start_time = 0;
        if let Some(d) = segment_duration_ticks {
            st.duration = d;
        }
        if raw.codec_delay_ns > 0 && sample_rate > 0 {
            st.start_skip_samples =
                ((raw.codec_delay_ns as i128 * sample_rate as i128) / 1_000_000_000) as i64;
        }
        st.codecpar = CodecParameters {
            codec_type: MediaType::Audio,
            codec_id,
            sample_rate,
            ch_layout: ChannelLayout::default_for(channels),
            sample_fmt,
            bits_per_coded_sample: raw.bit_depth as i32,
            extradata,
            ..CodecParameters::default()
        };

        let info = TrackInfo {
            stream_index,
            codec_id,
            is_audio: true,
            sample_rate,
            time_base,
            default_duration_ticks,
            content_decode,
            transform,
        };
        Some((st, info))
    } else {
        None
    }
}

fn infer_video_pix_fmt(raw: &RawTrack, codec_id: CodecId) -> PixelFormat {
    let bpc = raw.bits_per_channel.unwrap_or(8);
    let sub_h = raw.chroma_sub_h.unwrap_or(1);
    let sub_v = raw.chroma_sub_v.unwrap_or(1);
    if raw.color_matrix == Some(0) && sub_h == 0 && sub_v == 0 && bpc == 8 {
        return PixelFormat::Gbrp;
    }
    match (sub_h, sub_v, bpc) {
        (1, 1, 10) => PixelFormat::Yuv420p10le,
        (1, 0, 8) => PixelFormat::Yuv422p,
        (1, 0, 10) => PixelFormat::Yuv422p10le,
        (0, 0, 8) => PixelFormat::Yuv444p,
        (0, 0, 10) => PixelFormat::Yuv444p10le,
        _ => match codec_id {
            CodecId::Mjpeg => PixelFormat::Yuvj420p,
            _ => PixelFormat::Yuv420p,
        },
    }
}

fn parse_aac_config(private: &[u8], codec_id_str: &str, sr: i32, ch: usize) -> (u8, u8, u8) {
    if private.len() >= 2 {
        let aot = (private[0] >> 3) & 0x1F;
        let sr_idx = ((private[0] & 0x07) << 1) | ((private[1] >> 7) & 0x01);
        let chan_cfg = (private[1] >> 3) & 0x0F;
        return (aot.saturating_sub(1), sr_idx, chan_cfg);
    }
    let profile_m1 = if codec_id_str.contains("MAIN") {
        0
    } else if codec_id_str.contains("SSR") {
        2
    } else {
        1 // LC
    };
    let sr_idx = AAC_SAMPLE_RATES
        .iter()
        .position(|&r| r as i32 == sr)
        .unwrap_or(3) as u8;
    (profile_m1, sr_idx, (ch as u8).clamp(1, 7))
}

fn extract_flac_streaminfo(private: &[u8]) -> Option<&[u8]> {
    if private.len() == 34 {
        return Some(private);
    }
    if private.len() >= 42 && &private[..4] == b"fLaC" {
        let block_type = private[4] & 0x7F;
        let len =
            ((private[5] as usize) << 16) | ((private[6] as usize) << 8) | (private[7] as usize);
        if block_type == 0 && len >= 34 && 8 + 34 <= private.len() {
            return Some(&private[8..42]);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Matroska / WebM Demuxer
// ---------------------------------------------------------------------------

/// Port of `ff_matroska_demuxer` (`FFmpeg/libavformat/matroskadec.c`).
pub struct MatroskaDemuxer {
    timecode_scale_ns: u64,
    tracks: HashMap<u64, TrackInfo>,
    pending: VecDeque<Packet>,
    in_cluster: bool,
    cluster_end: Option<u64>,
    cluster_timecode: i64,
    segment_end: Option<u64>,
    eof: bool,
}

impl Default for MatroskaDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MatroskaDemuxer {
    pub fn new() -> Self {
        Self {
            timecode_scale_ns: 1_000_000,
            tracks: HashMap::new(),
            pending: VecDeque::new(),
            in_cluster: false,
            cluster_end: None,
            cluster_timecode: 0,
            segment_end: None,
            eof: false,
        }
    }

    fn parse_info(&mut self, data: &[u8]) -> Option<f64> {
        let mut pos = 0usize;
        let mut duration = None;
        while pos < data.len() {
            let Some((id, il)) = parse_vint_id(&data[pos..]) else {
                break;
            };
            pos += il;
            let Some((Some(sz), sl)) = parse_vint_size(&data[pos..]) else {
                break;
            };
            pos += sl;
            let end = pos.saturating_add(sz as usize).min(data.len());
            match id {
                MATROSKA_ID_TIMECODESCALE => {
                    let v = read_be_uint(&data[pos..end]);
                    if v > 0 {
                        self.timecode_scale_ns = v;
                    }
                }
                MATROSKA_ID_DURATION => {
                    duration = Some(read_be_float(&data[pos..end]));
                }
                _ => {}
            }
            pos = end;
        }
        duration
    }

    fn parse_tracks(&self, data: &[u8]) -> Vec<RawTrack> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            let Some((id, il)) = parse_vint_id(&data[pos..]) else {
                break;
            };
            pos += il;
            let Some((Some(sz), sl)) = parse_vint_size(&data[pos..]) else {
                break;
            };
            pos += sl;
            let end = pos.saturating_add(sz as usize).min(data.len());
            if id == MATROSKA_ID_TRACKENTRY {
                out.push(parse_track_entry(&data[pos..end]));
            }
            pos = end;
        }
        out
    }

    fn parse_block_payload(
        &mut self,
        data: &[u8],
        is_simple: bool,
        block_duration: Option<i64>,
        is_key_group: bool,
        discard_padding_ns: i64,
    ) -> Result<()> {
        let Some((Some(track_num), tn_len)) = parse_vint_size(data) else {
            return Ok(());
        };
        if tn_len + 3 > data.len() {
            return Ok(());
        }
        let rel_tc = i16::from_be_bytes([data[tn_len], data[tn_len + 1]]) as i64;
        let flags = data[tn_len + 2];
        let lacing = (flags >> 1) & 0x03;
        let is_key = if is_simple {
            (flags & 0x80) != 0
        } else {
            is_key_group
        };
        let body = &data[tn_len + 3..];

        let Some(track) = self.tracks.get_mut(&track_num) else {
            return Ok(());
        };

        let slices = unpack_lacing(body, lacing)?;
        let n_frames = slices.len();
        if n_frames == 0 {
            return Ok(());
        }

        let base_pts = self.cluster_timecode.saturating_add(rel_tc);
        let per_frame_dur = if let Some(d) = block_duration {
            d / n_frames as i64
        } else {
            track.default_duration_ticks
        };

        for (fi, frame_slice) in slices.into_iter().enumerate() {
            let decoded = apply_content_decode(&track.content_decode, frame_slice)?;
            let payload = apply_packet_transform(&mut track.transform, &decoded, is_key);

            let mut pkt = Packet::from_vec(payload);
            pkt.stream_index = track.stream_index;
            pkt.time_base = track.time_base;
            pkt.pts = if fi == 0 || per_frame_dur > 0 {
                base_pts + (fi as i64) * per_frame_dur
            } else {
                NOPTS
            };
            pkt.dts = pkt.pts;
            pkt.duration = per_frame_dur;
            if is_key && fi == 0 {
                pkt.flags = pkt.flags.union(PacketFlags::KEY);
            }
            if fi + 1 == n_frames
                && discard_padding_ns > 0
                && track.is_audio
                && track.sample_rate > 0
            {
                pkt.discard_padding = ((discard_padding_ns as i128 * track.sample_rate as i128)
                    / 1_000_000_000) as u32;
            }
            self.pending.push_back(pkt);
        }
        Ok(())
    }

    fn parse_block_group(&mut self, data: &[u8]) -> Result<()> {
        let mut block_slice: Option<&[u8]> = None;
        let mut duration: Option<i64> = None;
        let mut has_ref = false;
        let mut discard_padding_ns = 0i64;

        let mut pos = 0usize;
        while pos < data.len() {
            let Some((id, il)) = parse_vint_id(&data[pos..]) else {
                break;
            };
            pos += il;
            let Some((Some(sz), sl)) = parse_vint_size(&data[pos..]) else {
                break;
            };
            pos += sl;
            let end = pos.saturating_add(sz as usize).min(data.len());
            let elem = &data[pos..end];
            match id {
                MATROSKA_ID_BLOCK => block_slice = Some(elem),
                MATROSKA_ID_BLOCKDURATION => duration = Some(read_be_uint(elem) as i64),
                MATROSKA_ID_BLOCKREFERENCE => has_ref = true,
                MATROSKA_ID_DISCARDPADDING => discard_padding_ns = read_be_sint(elem),
                _ => {}
            }
            pos = end;
        }
        if let Some(blk) = block_slice {
            self.parse_block_payload(blk, false, duration, !has_ref, discard_padding_ns)?;
        }
        Ok(())
    }

    fn pump_next_cluster_item(&mut self, io: &mut IoContext) -> Result<()> {
        loop {
            if !self.pending.is_empty() {
                return Ok(());
            }
            if self.eof {
                return Err(Error::Eof);
            }
            let pos = io.tell();
            if let Some(seg_end) = self.segment_end
                && pos >= seg_end
            {
                self.eof = true;
                return Err(Error::Eof);
            }
            if self.in_cluster
                && let Some(cend) = self.cluster_end
                && pos >= cend
            {
                self.in_cluster = false;
                self.cluster_end = None;
            }

            let Some((id, size_opt)) = io_read_ebml_header(io)? else {
                self.eof = true;
                return Err(Error::Eof);
            };
            let elem_start = io.tell();

            if !self.in_cluster {
                if id == MATROSKA_ID_CLUSTER {
                    self.in_cluster = true;
                    self.cluster_timecode = 0;
                    self.cluster_end = size_opt.map(|sz| elem_start.saturating_add(sz));
                    continue;
                }
                if let Some(sz) = size_opt {
                    io.skip(sz)?;
                    continue;
                } else {
                    self.eof = true;
                    return Err(Error::Eof);
                }
            }

            // Inside a Cluster (which may have unknown size in streaming WebM/MKV):
            // another top-level Segment child terminates an unknown-sized Cluster.
            if matches!(
                id,
                MATROSKA_ID_CLUSTER
                    | MATROSKA_ID_INFO
                    | MATROSKA_ID_TRACKS
                    | 0x1C53_BB6B // Cues
                    | 0x1254_C367 // Tags
                    | 0x114D_9B74 // SeekHead
                    | 0x1941_A469 // Attachments
                    | 0x1043_A770 // Chapters
            ) {
                if id == MATROSKA_ID_CLUSTER {
                    self.cluster_timecode = 0;
                    self.cluster_end = size_opt.map(|sz| elem_start.saturating_add(sz));
                } else {
                    self.in_cluster = false;
                    self.cluster_end = None;
                    if let Some(sz) = size_opt {
                        io.skip(sz)?;
                    }
                }
                continue;
            }

            let Some(sz) = size_opt else {
                self.eof = true;
                return Err(Error::Eof);
            };
            match id {
                MATROSKA_ID_CLUSTERTIMECODE => {
                    let b = io_read_vec(io, sz as usize)?;
                    self.cluster_timecode = read_be_uint(&b) as i64;
                }
                MATROSKA_ID_SIMPLEBLOCK => {
                    let b = io_read_vec(io, sz as usize)?;
                    self.parse_block_payload(&b, true, None, false, 0)?;
                }
                MATROSKA_ID_BLOCKGROUP => {
                    let b = io_read_vec(io, sz as usize)?;
                    self.parse_block_group(&b)?;
                }
                _ => {
                    io.skip(sz)?;
                }
            }
        }
    }
}

fn unpack_lacing(body: &[u8], lacing: u8) -> Result<Vec<&[u8]>> {
    if lacing == 0 {
        return Ok(vec![body]);
    }
    if body.is_empty() {
        return Ok(Vec::new());
    }
    let count = usize::from(body[0]) + 1;
    let rest = &body[1..];
    match lacing {
        1 => {
            // Xiph lacing
            let mut sizes = Vec::with_capacity(count);
            let mut pos = 0usize;
            for _ in 0..count - 1 {
                let mut sz = 0usize;
                loop {
                    if pos >= rest.len() {
                        return Err(Error::InvalidData("truncated Xiph lace".into()));
                    }
                    let b = rest[pos];
                    pos += 1;
                    sz += usize::from(b);
                    if b != 0xFF {
                        break;
                    }
                }
                sizes.push(sz);
            }
            let mut out = Vec::with_capacity(count);
            for sz in sizes {
                if pos + sz > rest.len() {
                    return Err(Error::InvalidData("Xiph lace frame past block end".into()));
                }
                out.push(&rest[pos..pos + sz]);
                pos += sz;
            }
            out.push(&rest[pos..]);
            Ok(out)
        }
        2 => {
            // Fixed-size lacing
            if !rest.len().is_multiple_of(count) {
                return Err(Error::InvalidData("fixed lace size not divisible".into()));
            }
            let sz = rest.len() / count;
            Ok((0..count).map(|i| &rest[i * sz..(i + 1) * sz]).collect())
        }
        3 => {
            // EBML lacing
            let mut sizes = Vec::with_capacity(count);
            let mut pos = 0usize;
            let (Some(first_sz), n0) = parse_vint_size(rest)
                .ok_or_else(|| Error::InvalidData("invalid EBML lace first size".into()))?
            else {
                return Err(Error::InvalidData("unknown EBML lace size".into()));
            };
            pos += n0;
            let mut cur = first_sz as i64;
            sizes.push(cur as usize);
            for _ in 1..count - 1 {
                let (delta, n) = parse_vint_signed(&rest[pos..])
                    .ok_or_else(|| Error::InvalidData("invalid EBML lace delta".into()))?;
                pos += n;
                cur += delta;
                if cur < 0 {
                    return Err(Error::InvalidData("negative EBML lace frame size".into()));
                }
                sizes.push(cur as usize);
            }
            let mut out = Vec::with_capacity(count);
            for sz in sizes {
                if pos + sz > rest.len() {
                    return Err(Error::InvalidData("EBML lace frame past block end".into()));
                }
                out.push(&rest[pos..pos + sz]);
                pos += sz;
            }
            out.push(&rest[pos..]);
            Ok(out)
        }
        _ => Ok(vec![body]),
    }
}

fn apply_content_decode(mode: &ContentDecode, frame: &[u8]) -> Result<Vec<u8>> {
    match mode {
        ContentDecode::None => Ok(frame.to_vec()),
        ContentDecode::HeaderStrip(prefix) => {
            let mut out = Vec::with_capacity(prefix.len() + frame.len());
            out.extend_from_slice(prefix);
            out.extend_from_slice(frame);
            Ok(out)
        }
        ContentDecode::Zlib => {
            let mut inf = zlib_ffi::ZlibInflater::new()?;
            let mut out = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut pos = 0usize;
            loop {
                let (consumed, produced, done) = inf.inflate_chunk(&frame[pos..], &mut tmp)?;
                pos += consumed;
                out.extend_from_slice(&tmp[..produced]);
                if done || (consumed == 0 && produced == 0) {
                    break;
                }
            }
            Ok(out)
        }
    }
}

fn apply_packet_transform(transform: &mut PacketTransform, raw: &[u8], is_key: bool) -> Vec<u8> {
    match transform {
        PacketTransform::Raw => raw.to_vec(),
        PacketTransform::Avcc {
            nal_len_size,
            sps_pps_annex_b,
            sent_extradata,
        } => {
            let prepend = !*sent_extradata || is_key;
            *sent_extradata = true;
            let mut out = Vec::with_capacity(
                raw.len() + if prepend { sps_pps_annex_b.len() } else { 0 } + 16,
            );
            if prepend {
                out.extend_from_slice(sps_pps_annex_b);
            }
            let nls = (*nal_len_size).clamp(1, 4);
            let mut p = 0usize;
            while p + nls <= raw.len() {
                let mut nlen = 0usize;
                for k in 0..nls {
                    nlen = (nlen << 8) | usize::from(raw[p + k]);
                }
                p += nls;
                if nlen == 0 || p + nlen > raw.len() {
                    break;
                }
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(&raw[p..p + nlen]);
                p += nlen;
            }
            out
        }
        PacketTransform::AacAdts {
            profile_m1,
            sr_index,
            chan_cfg,
        } => {
            let frame_len = raw.len() + 7;
            let mut out = Vec::with_capacity(frame_len);
            out.push(0xFF);
            out.push(0xF1);
            out.push(
                ((*profile_m1 & 0x03) << 6) | ((*sr_index & 0x0F) << 2) | ((*chan_cfg >> 2) & 0x01),
            );
            out.push(((*chan_cfg & 0x03) << 6) | (((frame_len >> 11) & 0x03) as u8));
            out.push(((frame_len >> 3) & 0xFF) as u8);
            out.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
            out.push(0xFC);
            out.extend_from_slice(raw);
            out
        }
    }
}

impl Demuxer for MatroskaDemuxer {
    fn read_header(&mut self, io: &mut IoContext) -> Result<Stream> {
        let streams = self.read_header_streams(io)?;
        streams
            .into_iter()
            .next()
            .ok_or_else(|| Error::InvalidData("Matroska file has no supported streams".into()))
    }

    fn read_header_streams(&mut self, io: &mut IoContext) -> Result<Vec<Stream>> {
        // 1. EBML header
        let Some((id, size_opt)) = io_read_ebml_header(io)? else {
            return Err(Error::InvalidData("empty Matroska input".into()));
        };
        if id != EBML_ID_HEADER {
            return Err(Error::InvalidData(format!(
                "expected EBML header 0x1A45DFA3, got 0x{id:X}"
            )));
        }
        if let Some(sz) = size_opt {
            io.skip(sz)?;
        }

        // 2. Locate Segment master element
        loop {
            let Some((sid, ssz)) = io_read_ebml_header(io)? else {
                return Err(Error::InvalidData(
                    "missing Matroska Segment element".into(),
                ));
            };
            let start = io.tell();
            if sid == MATROSKA_ID_SEGMENT {
                self.segment_end = ssz.map(|sz| start.saturating_add(sz));
                break;
            }
            if let Some(sz) = ssz {
                io.skip(sz)?;
            } else {
                return Err(Error::InvalidData(
                    "unexpected unknown-size element before Segment".into(),
                ));
            }
        }

        // 3. Parse Segment children until the first Cluster (or EOF)
        let mut raw_tracks = Vec::new();
        let mut duration_f: Option<f64> = None;
        loop {
            let pos = io.tell();
            if let Some(seg_end) = self.segment_end
                && pos >= seg_end
            {
                break;
            }
            let Some((cid, csz)) = io_read_ebml_header(io)? else {
                break;
            };
            let elem_start = io.tell();
            match cid {
                MATROSKA_ID_INFO => {
                    let sz = csz.ok_or_else(|| {
                        Error::InvalidData("unknown-size Matroska Info element".into())
                    })?;
                    let buf = io_read_vec(io, sz as usize)?;
                    duration_f = self.parse_info(&buf);
                }
                MATROSKA_ID_TRACKS => {
                    let sz = csz.ok_or_else(|| {
                        Error::InvalidData("unknown-size Matroska Tracks element".into())
                    })?;
                    let buf = io_read_vec(io, sz as usize)?;
                    raw_tracks = self.parse_tracks(&buf);
                }
                MATROSKA_ID_CLUSTER => {
                    // Stop header parsing right inside the first Cluster!
                    self.in_cluster = true;
                    self.cluster_timecode = 0;
                    self.cluster_end = csz.map(|sz| elem_start.saturating_add(sz));
                    break;
                }
                _ => {
                    if let Some(sz) = csz {
                        io.skip(sz)?;
                    } else {
                        break;
                    }
                }
            }
        }

        let seg_dur_ticks = duration_f.map(|d| d.round() as i64);
        let mut streams = Vec::new();
        self.tracks.clear();
        for rt in raw_tracks {
            let track_num = rt.track_number;
            let idx = streams.len() as u32;
            if let Some((st, info)) =
                build_stream_and_track(rt, idx, self.timecode_scale_ns, seg_dur_ticks)
            {
                let _ = info.codec_id;
                streams.push(st);
                self.tracks.insert(track_num, info);
            }
        }
        if streams.is_empty() {
            return Err(Error::Unsupported(
                "Matroska/WebM contains no supported audio/video tracks".into(),
            ));
        }
        Ok(streams)
    }

    fn read_packet(&mut self, io: &mut IoContext) -> Result<Packet> {
        if let Some(pkt) = self.pending.pop_front() {
            return Ok(pkt);
        }
        self.pump_next_cluster_item(io)?;
        self.pending.pop_front().ok_or(Error::Eof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matroska_probe_detects_mkv_and_webm_doctypes() {
        // Minimal EBML header with DocType "webm"
        let webm = [
            0x1A, 0x45, 0xDF, 0xA3, 0x87, // EBML header, size 7
            0x42, 0x82, 0x84, b'w', b'e', b'b', b'm',
        ];
        assert_eq!(probe(&webm), PROBE_SCORE_MAX);

        // Minimal EBML header with DocType "matroska"
        let mkv = [
            0x1A, 0x45, 0xDF, 0xA3, 0x8B, // EBML header, size 11
            0x42, 0x82, 0x88, b'm', b'a', b't', b'r', b'o', b's', b'k', b'a',
        ];
        assert_eq!(probe(&mkv), PROBE_SCORE_MAX);
        assert_eq!(probe(b"not ebml"), 0);
    }

    #[test]
    fn ebml_and_xiph_lacing_unpack() {
        // Xiph lacing: 3 frames of lengths 3, 2, 4
        let xiph = [
            2u8, 3, 2, b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h', b'i',
        ];
        let frames = unpack_lacing(&xiph, 1).unwrap();
        assert_eq!(frames, vec![&b"abc"[..], &b"de"[..], &b"fghi"[..]]);

        // Fixed lacing: 3 frames of length 2
        let fixed = [2u8, 1, 2, 3, 4, 5, 6];
        let frames = unpack_lacing(&fixed, 2).unwrap();
        assert_eq!(frames, vec![&[1u8, 2][..], &[3, 4][..], &[5, 6][..]]);

        // EBML lacing: 3 frames of lengths 3, 2 (-1 delta => raw 62 => 0xBE), 4
        let ebml = [
            2u8, 0x83, 0xBE, b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h', b'i',
        ];
        let frames = unpack_lacing(&ebml, 3).unwrap();
        assert_eq!(frames, vec![&b"abc"[..], &b"de"[..], &b"fghi"[..]]);
    }
}
