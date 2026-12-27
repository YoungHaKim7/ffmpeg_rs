//! ISO Base Media File Format (MP4 / MOV / M4A / 3GP) demuxer — port of
//! `FFmpeg/libavformat/mov.c`.
//!
//! Supports:
//! - Box/atom hierarchy (`ftyp`, `moov`, `trak`, `mdia`, `mdhd`, `hdlr`,
//!   `minf`, `stbl`, `stsd`, `stts`, `ctts`, `stsc`, `stsz`, `stco`, `co64`,
//!   `stss`, `avcC`, `esds`, `dfLa`, `mdat`)
//! - **H.264 (`avc1` / `avc3`)**: extracts `avcC` SPS/PPS into Annex-B and
//!   converts length-prefixed AVCC samples to Annex-B start-code packets
//! - **AAC (`mp4a` objectType 0x40)**: parses `esds` `AudioSpecificConfig` and
//!   emits ADTS-framed packets for [`crate::codec::audio::aac::AacDecoder`]
//! - **MP3 (`mp4a` objectType 0x69/0x6B / `.mp3`)**, **FLAC (`fLaC` + `dfLa`)**,
//!   and **PCM** (`sowt`, `twos`, `raw `, `ulaw`, `alaw`, `in24`, `in32`, `fl32`, `fl64`)

use crate::{
    codec::{
        audio::flac::StreamInfo,
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        video::h264::{avcc_to_annex_b, probe_sps_info},
    },
    fferror::{Error, Result},
    util::{
        channel_layout::ChannelLayout, pixfmt::PixelFormat, rational::Rational,
        samplefmt::SampleFormat,
    },
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
};

fn be_u16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}
fn be_u32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn be_i32(b: &[u8], off: usize) -> i32 {
    i32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn be_u64(b: &[u8], off: usize) -> u64 {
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

/// `mov_probe` (`libavformat/mov.c:10305`): validate top-level ISO-BMFF atom.
pub fn probe(buf: &[u8]) -> u32 {
    if buf.len() < 8 {
        return 0;
    }
    let size = be_u32(buf, 0);
    let tag = &buf[4..8];
    match tag {
        b"ftyp" if size >= 16 && size <= 1024 => PROBE_SCORE_MAX,
        b"moov" | b"mdat" | b"wide" | b"free" | b"skip" | b"pnot" if size >= 8 || size == 1 => {
            PROBE_SCORE_MAX / 2 + 10
        }
        _ => 0,
    }
}

struct BoxSlice<'a> {
    tag: [u8; 4],
    payload: &'a [u8],
}

fn iter_boxes<'a>(data: &'a [u8]) -> Vec<BoxSlice<'a>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = be_u32(data, pos) as usize;
        let tag = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (hdr_len, total_len) = if size32 == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let s64 = be_u64(data, pos + 8) as usize;
            if s64 < 16 {
                break;
            }
            (16, s64)
        } else if size32 == 0 {
            (8, data.len() - pos)
        } else {
            if size32 < 8 {
                break;
            }
            (8, size32)
        };
        let end = pos.saturating_add(total_len).min(data.len());
        if end < pos + hdr_len {
            break;
        }
        out.push(BoxSlice {
            tag,
            payload: &data[pos + hdr_len..end],
        });
        pos = end;
    }
    out
}

#[derive(Clone)]
enum SampleTransform {
    Raw,
    /// Convert AVCC length-prefixed NALUs to Annex-B; prepend SPS/PPS on sample 0.
    Avcc {
        nal_len_size: usize,
        sps_pps_annex_b: Vec<u8>,
    },
    /// Wrap raw AAC frame with a 7-byte ADTS header.
    AacAdts {
        profile_m1: u8,
        sr_index: u8,
        chan_cfg: u8,
    },
}

struct SampleEntry {
    offset: usize,
    size: usize,
    dts: i64,
    pts: i64,
    duration: i64,
    keyframe: bool,
}

struct ParsedTrack {
    stream: Stream,
    samples: Vec<SampleEntry>,
    transform: SampleTransform,
}

const AAC_SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

/// Parse MP4 `esds` box (FullBox: 4-byte version/flags + ES_Descriptor).
/// Returns `(object_type_indication, decoder_specific_info)`.
fn parse_esds(payload: &[u8]) -> Option<(u8, Vec<u8>)> {
    if payload.len() < 6 {
        return None;
    }
    let mut pos = 4usize; // skip version+flags
    let read_len = |buf: &[u8], p: &mut usize| -> Option<usize> {
        let mut len = 0usize;
        for _ in 0..4 {
            let b = *buf.get(*p)?;
            *p += 1;
            len = (len << 7) | ((b & 0x7F) as usize);
            if b & 0x80 == 0 {
                return Some(len);
            }
        }
        Some(len)
    };
    let mut oti = 0u8;
    let mut dsi = Vec::new();
    while pos < payload.len() {
        let tag = payload[pos];
        pos += 1;
        let len = read_len(payload, &mut pos)?;
        let end = pos.saturating_add(len).min(payload.len());
        match tag {
            0x03 => {
                // ES_Descriptor: es_id(2) + flags(1) + optional fields
                if pos + 3 > end {
                    return None;
                }
                let flags = payload[pos + 2];
                pos += 3;
                if flags & 0x80 != 0 {
                    pos += 2;
                }
                if flags & 0x40 != 0 {
                    let url_len = *payload.get(pos)? as usize;
                    pos += 1 + url_len;
                }
                if flags & 0x20 != 0 {
                    pos += 2;
                }
            }
            0x04 => {
                // DecoderConfigDescriptor: oti(1) + streamType(1) + bufSize(3) + maxBR(4) + avgBR(4)
                if pos + 13 > end {
                    return None;
                }
                oti = payload[pos];
                pos += 13;
            }
            0x05 => {
                // DecoderSpecificInfo
                dsi = payload[pos..end].to_vec();
                return Some((oti, dsi));
            }
            _ => {
                pos = end;
            }
        }
    }
    if oti != 0 { Some((oti, dsi)) } else { None }
}

fn parse_track(trak_payload: &[u8]) -> Option<ParsedTrack> {
    let mdia = iter_boxes(trak_payload)
        .into_iter()
        .find(|b| &b.tag == b"mdia")?;
    let mdia_boxes = iter_boxes(mdia.payload);

    let mut timescale = 1000u32;
    let mut duration_mdhd = 0i64;
    if let Some(mdhd) = mdia_boxes.iter().find(|b| &b.tag == b"mdhd") {
        let p = mdhd.payload;
        if p.len() >= 24 {
            let ver = p[0];
            if ver == 1 && p.len() >= 32 {
                timescale = be_u32(p, 20).max(1);
                duration_mdhd = be_u64(p, 24) as i64;
            } else {
                timescale = be_u32(p, 12).max(1);
                duration_mdhd = be_u32(p, 16) as i64;
            }
        }
    }

    let hdlr = mdia_boxes.iter().find(|b| &b.tag == b"hdlr")?;
    if hdlr.payload.len() < 12 {
        return None;
    }
    let handler_type = &hdlr.payload[8..12];
    let is_video = handler_type == b"vide";
    let is_audio = handler_type == b"soun";
    if !is_video && !is_audio {
        return None;
    }

    let minf = mdia_boxes.iter().find(|b| &b.tag == b"minf")?;
    let stbl = iter_boxes(minf.payload)
        .into_iter()
        .find(|b| &b.tag == b"stbl")?;
    let stbl_boxes = iter_boxes(stbl.payload);

    // ---- stsd (sample description) ----
    let stsd = stbl_boxes.iter().find(|b| &b.tag == b"stsd")?;
    if stsd.payload.len() < 16 {
        return None;
    }
    let entries = iter_boxes(&stsd.payload[8..]);
    let entry = entries.first()?;

    let mut st;
    let mut transform = SampleTransform::Raw;

    if is_video {
        if entry.payload.len() < 78 {
            return None;
        }
        let width = be_u16(entry.payload, 24) as u32;
        let height = be_u16(entry.payload, 26) as u32;
        let sub_boxes = iter_boxes(&entry.payload[78..]);
        match &entry.tag {
            b"avc1" | b"avc3" => {
                let avcc = sub_boxes.iter().find(|b| &b.tag == b"avcC")?;
                let (sps_pps, nal_len_size) = avcc_to_annex_b(avcc.payload)?;
                let (w, h, fps) =
                    probe_sps_info(&sps_pps).unwrap_or((width, height, Rational::new(25, 1)));
                st = Stream::new_video(0);
                st.codecpar = CodecParameters {
                    codec_type: MediaType::Video,
                    codec_id: CodecId::H264,
                    format: PixelFormat::Yuv420p,
                    width: if w > 0 { w } else { width },
                    height: if h > 0 { h } else { height },
                    framerate: fps,
                    extradata: sps_pps.clone(),
                    ..CodecParameters::default()
                };
                st.avg_frame_rate = fps;
                st.r_frame_rate = fps;
                st.set_pts_info(1, timescale as i64);
                st.duration = duration_mdhd;
                transform = SampleTransform::Avcc {
                    nal_len_size,
                    sps_pps_annex_b: sps_pps,
                };
            }
            _ => return None,
        }
    } else {
        // AudioSampleEntry (ISO 14496-12): 28 bytes for version 0, +16 for version 1, +36 for version 2
        if entry.payload.len() < 28 {
            return None;
        }
        let version = be_u16(entry.payload, 8);
        let mut channels = be_u16(entry.payload, 16) as usize;
        let mut sample_rate = (be_u32(entry.payload, 24) >> 16) as i32;
        let sub_off = match version {
            0 => 28,
            1 => 28 + 16,
            2 => {
                if entry.payload.len() >= 64 {
                    let sr_bits = be_u64(entry.payload, 32);
                    let sr_f = f64::from_bits(sr_bits);
                    if sr_f > 0.0 {
                        sample_rate = sr_f.round() as i32;
                    }
                    channels = be_u32(entry.payload, 40) as usize;
                }
                64
            }
            _ => 28,
        };
        let sub_boxes = if sub_off <= entry.payload.len() {
            iter_boxes(&entry.payload[sub_off..])
        } else {
            Vec::new()
        };

        st = Stream::new_audio(0);
        st.set_pts_info(1, timescale as i64);
        st.duration = duration_mdhd;

        match &entry.tag {
            b"mp4a" => {
                let esds = sub_boxes.iter().find(|b| &b.tag == b"esds")?;
                let (oti, dsi) = parse_esds(esds.payload)?;
                match oti {
                    0x40 => {
                        // MPEG-4 AAC: AudioSpecificConfig (first 2 bytes)
                        if dsi.len() < 2 {
                            return None;
                        }
                        let aot = (dsi[0] >> 3) & 0x1F;
                        let sr_idx = ((dsi[0] & 0x07) << 1) | ((dsi[1] >> 7) & 0x01);
                        let chan_cfg = (dsi[1] >> 3) & 0x0F;
                        if (sr_idx as usize) < AAC_SAMPLE_RATES.len() {
                            sample_rate = AAC_SAMPLE_RATES[sr_idx as usize] as i32;
                        }
                        if chan_cfg > 0 {
                            channels = if chan_cfg == 7 { 8 } else { chan_cfg as usize };
                        }
                        st.codecpar = CodecParameters {
                            codec_type: MediaType::Audio,
                            codec_id: CodecId::Aac,
                            sample_rate,
                            ch_layout: ChannelLayout::default_for(channels.max(1)),
                            sample_fmt: SampleFormat::Fltp,
                            extradata: dsi,
                            ..CodecParameters::default()
                        };
                        transform = SampleTransform::AacAdts {
                            profile_m1: aot.saturating_sub(1),
                            sr_index: sr_idx,
                            chan_cfg,
                        };
                    }
                    0x69 | 0x6B => {
                        st.codecpar = CodecParameters {
                            codec_type: MediaType::Audio,
                            codec_id: CodecId::Mp3,
                            sample_rate,
                            ch_layout: ChannelLayout::default_for(channels.max(1)),
                            sample_fmt: SampleFormat::Fltp,
                            ..CodecParameters::default()
                        };
                    }
                    _ => return None,
                }
            }
            b"fLaC" => {
                let dfla = sub_boxes.iter().find(|b| &b.tag == b"dfLa")?;
                // dfLa FullBox: 4B version/flags + metadata blocks (4B hdr + 34B STREAMINFO)
                if dfla.payload.len() < 4 + 4 + 34 {
                    return None;
                }
                let extradata = dfla.payload[8..42].to_vec();
                let si = StreamInfo::parse(&extradata).ok()?;
                st.codecpar = CodecParameters {
                    codec_type: MediaType::Audio,
                    codec_id: CodecId::Flac,
                    sample_rate: si.sample_rate as i32,
                    ch_layout: ChannelLayout::default_for(si.channels as usize),
                    sample_fmt: if si.bps <= 16 {
                        SampleFormat::S16
                    } else {
                        SampleFormat::S32
                    },
                    extradata,
                    ..CodecParameters::default()
                };
            }
            b".mp3" => {
                st.codecpar = CodecParameters {
                    codec_type: MediaType::Audio,
                    codec_id: CodecId::Mp3,
                    sample_rate,
                    ch_layout: ChannelLayout::default_for(channels.max(1)),
                    sample_fmt: SampleFormat::Fltp,
                    ..CodecParameters::default()
                };
            }
            b"ac-3" => {
                st.codecpar = CodecParameters {
                    codec_type: MediaType::Audio,
                    codec_id: CodecId::Ac3,
                    sample_rate,
                    ch_layout: ChannelLayout::default_for(channels.max(1)),
                    sample_fmt: SampleFormat::Fltp,
                    ..CodecParameters::default()
                };
            }
            b"sowt" | b"twos" | b"raw " | b"ulaw" | b"alaw" | b"in24" | b"in32" | b"fl32"
            | b"fl64" => {
                let (cid, sfmt) = match &entry.tag {
                    b"sowt" => (CodecId::PcmS16le, SampleFormat::S16),
                    b"twos" => (CodecId::PcmS16be, SampleFormat::S16),
                    b"raw " => (CodecId::PcmU8, SampleFormat::U8),
                    b"ulaw" => (CodecId::PcmMulaw, SampleFormat::S16),
                    b"alaw" => (CodecId::PcmAlaw, SampleFormat::S16),
                    b"in24" => (CodecId::PcmS24be, SampleFormat::S32),
                    b"in32" => (CodecId::PcmS32be, SampleFormat::S32),
                    b"fl32" => (CodecId::PcmF32be, SampleFormat::Flt),
                    _ => (CodecId::PcmF64be, SampleFormat::Dbl),
                };
                st.codecpar = CodecParameters {
                    codec_type: MediaType::Audio,
                    codec_id: cid,
                    sample_rate,
                    ch_layout: ChannelLayout::default_for(channels.max(1)),
                    sample_fmt: sfmt,
                    ..CodecParameters::default()
                };
            }
            _ => return None,
        }
    }

    // ---- Sample table: stsz, stsc, stco/co64, stts, ctts, stss ----
    let stsz = stbl_boxes.iter().find(|b| &b.tag == b"stsz")?;
    if stsz.payload.len() < 12 {
        return None;
    }
    let const_size = be_u32(stsz.payload, 4) as usize;
    let sample_count = be_u32(stsz.payload, 8) as usize;
    let mut sample_sizes = Vec::with_capacity(sample_count);
    if const_size != 0 {
        sample_sizes.resize(sample_count, const_size);
    } else {
        if stsz.payload.len() < 12 + sample_count * 4 {
            return None;
        }
        for i in 0..sample_count {
            sample_sizes.push(be_u32(stsz.payload, 12 + i * 4) as usize);
        }
    }

    let chunk_offsets: Vec<usize> =
        if let Some(stco) = stbl_boxes.iter().find(|b| &b.tag == b"stco") {
            if stco.payload.len() < 8 {
                return None;
            }
            let n = be_u32(stco.payload, 4) as usize;
            if stco.payload.len() < 8 + n * 4 {
                return None;
            }
            (0..n)
                .map(|i| be_u32(stco.payload, 8 + i * 4) as usize)
                .collect()
        } else if let Some(co64) = stbl_boxes.iter().find(|b| &b.tag == b"co64") {
            if co64.payload.len() < 8 {
                return None;
            }
            let n = be_u32(co64.payload, 4) as usize;
            if co64.payload.len() < 8 + n * 8 {
                return None;
            }
            (0..n)
                .map(|i| be_u64(co64.payload, 8 + i * 8) as usize)
                .collect()
        } else {
            return None;
        };

    let stsc = stbl_boxes.iter().find(|b| &b.tag == b"stsc")?;
    if stsc.payload.len() < 8 {
        return None;
    }
    let stsc_n = be_u32(stsc.payload, 4) as usize;
    if stsc.payload.len() < 8 + stsc_n * 12 {
        return None;
    }
    let mut stsc_entries = Vec::with_capacity(stsc_n);
    for i in 0..stsc_n {
        let off = 8 + i * 12;
        stsc_entries.push((
            be_u32(stsc.payload, off) as usize,     // first_chunk (1-based)
            be_u32(stsc.payload, off + 4) as usize, // samples_per_chunk
        ));
    }

    // Decode sample durations from stts
    let mut durations = Vec::with_capacity(sample_count);
    if let Some(stts) = stbl_boxes.iter().find(|b| &b.tag == b"stts")
        && stts.payload.len() >= 8
    {
        let n = be_u32(stts.payload, 4) as usize;
        for i in 0..n {
            if 8 + i * 8 + 8 > stts.payload.len() {
                break;
            }
            let cnt = be_u32(stts.payload, 8 + i * 8) as usize;
            let delta = be_u32(stts.payload, 12 + i * 8) as i64;
            let take = cnt.min(sample_count.saturating_sub(durations.len()));
            durations.resize(durations.len() + take, delta);
        }
    }
    durations.resize(sample_count, 1);

    // Composition time offsets from ctts (optional)
    let mut ctts_offs = Vec::new();
    if let Some(ctts) = stbl_boxes.iter().find(|b| &b.tag == b"ctts")
        && ctts.payload.len() >= 8
    {
        let ver = ctts.payload[0];
        let n = be_u32(ctts.payload, 4) as usize;
        for i in 0..n {
            if 8 + i * 8 + 8 > ctts.payload.len() {
                break;
            }
            let cnt = be_u32(ctts.payload, 8 + i * 8) as usize;
            let off = if ver == 1 {
                be_i32(ctts.payload, 12 + i * 8) as i64
            } else {
                be_u32(ctts.payload, 12 + i * 8) as i64
            };
            let take = cnt.min(sample_count.saturating_sub(ctts_offs.len()));
            ctts_offs.resize(ctts_offs.len() + take, off);
        }
    }

    // Sync samples (keyframes) from stss
    let mut keyframes = vec![false; sample_count];
    if let Some(stss) = stbl_boxes.iter().find(|b| &b.tag == b"stss")
        && stss.payload.len() >= 8
    {
        let n = be_u32(stss.payload, 4) as usize;
        for i in 0..n {
            if 8 + i * 4 + 4 > stss.payload.len() {
                break;
            }
            let s = be_u32(stss.payload, 8 + i * 4) as usize;
            if s >= 1 && s <= sample_count {
                keyframes[s - 1] = true;
            }
        }
    } else {
        keyframes.fill(true);
    }

    // Expand chunks into per-sample (offset, size, dts, pts, duration).
    let mut samples = Vec::with_capacity(sample_count);
    let mut cur_dts = 0i64;
    let mut si = 0usize;
    for (ci, &chunk_off) in chunk_offsets.iter().enumerate() {
        let chunk_num = ci + 1;
        let spc = stsc_entries
            .iter()
            .rev()
            .find(|&&(first, _)| first <= chunk_num)
            .map(|&(_, n)| n)
            .unwrap_or(1);
        let mut off = chunk_off;
        for _ in 0..spc {
            if si >= sample_count {
                break;
            }
            let sz = sample_sizes[si];
            let dur = durations[si];
            let cto = ctts_offs.get(si).copied().unwrap_or(0);
            samples.push(SampleEntry {
                offset: off,
                size: sz,
                dts: cur_dts,
                pts: cur_dts + cto,
                duration: dur,
                keyframe: keyframes[si],
            });
            off = off.saturating_add(sz);
            cur_dts += dur;
            si += 1;
        }
        if si >= sample_count {
            break;
        }
    }

    // Refine video avg_frame_rate from stts if we have samples.
    if is_video && !samples.is_empty() && cur_dts > 0 {
        let fps = Rational::reduce(
            (samples.len() as i64).saturating_mul(timescale as i64),
            cur_dts,
            i32::MAX as i64,
        )
        .0;
        if fps.num > 0 && fps.den > 0 {
            st.avg_frame_rate = fps;
            st.r_frame_rate = fps;
            st.codecpar.framerate = fps;
        }
    }

    Some(ParsedTrack {
        stream: st,
        samples,
        transform,
    })
}

pub struct MovDemuxer {
    file: Vec<u8>,
    samples: Vec<SampleEntry>,
    transform: SampleTransform,
    idx: usize,
    time_base: Rational,
}

impl Default for MovDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MovDemuxer {
    pub fn new() -> Self {
        Self {
            file: Vec::new(),
            samples: Vec::new(),
            transform: SampleTransform::Raw,
            idx: 0,
            time_base: Rational::new(1, 1000),
        }
    }
}

impl Demuxer for MovDemuxer {
    fn read_header(&mut self, io: &mut IoContext) -> Result<Stream> {
        let mut all = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match io.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => all.extend_from_slice(&chunk[..n]),
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
        let top = iter_boxes(&all);
        let moov = top
            .iter()
            .find(|b| &b.tag == b"moov")
            .ok_or_else(|| Error::InvalidData("MP4/MOV missing moov box".into()))?;

        let mut video_track: Option<ParsedTrack> = None;
        let mut audio_track: Option<ParsedTrack> = None;
        for b in iter_boxes(moov.payload) {
            if &b.tag == b"trak"
                && let Some(t) = parse_track(b.payload)
            {
                if t.stream.codecpar.codec_type == MediaType::Video && video_track.is_none() {
                    video_track = Some(t);
                } else if t.stream.codecpar.codec_type == MediaType::Audio && audio_track.is_none()
                {
                    audio_track = Some(t);
                }
            }
        }

        let chosen = video_track
            .or(audio_track)
            .ok_or_else(|| Error::Unsupported("MP4/MOV contains no supported A/V track".into()))?;

        self.time_base = chosen.stream.time_base;
        self.samples = chosen.samples;
        self.transform = chosen.transform;
        self.file = all;
        self.idx = 0;
        Ok(chosen.stream)
    }

    fn read_packet(&mut self, _io: &mut IoContext) -> Result<Packet> {
        let Some(s) = self.samples.get(self.idx) else {
            return Err(Error::Eof);
        };
        let end = s.offset.saturating_add(s.size);
        if end > self.file.len() {
            return Err(Error::InvalidData("MP4 sample extends past EOF".into()));
        }
        let raw = &self.file[s.offset..end];
        let payload = match &self.transform {
            SampleTransform::Raw => raw.to_vec(),
            SampleTransform::Avcc {
                nal_len_size,
                sps_pps_annex_b,
            } => {
                let mut out = Vec::with_capacity(
                    raw.len()
                        + if self.idx == 0 {
                            sps_pps_annex_b.len()
                        } else {
                            0
                        }
                        + 16,
                );
                if self.idx == 0 {
                    out.extend_from_slice(sps_pps_annex_b);
                }
                let mut p = 0usize;
                let nls = (*nal_len_size).clamp(1, 4);
                while p + nls <= raw.len() {
                    let mut nlen = 0usize;
                    for k in 0..nls {
                        nlen = (nlen << 8) | raw[p + k] as usize;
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
            SampleTransform::AacAdts {
                profile_m1,
                sr_index,
                chan_cfg,
            } => {
                let frame_len = raw.len() + 7;
                let mut out = Vec::with_capacity(frame_len);
                out.push(0xFF);
                out.push(0xF1); // MPEG-4, Layer 0, no CRC
                out.push(
                    ((profile_m1 & 0x03) << 6)
                        | ((sr_index & 0x0F) << 2)
                        | ((chan_cfg >> 2) & 0x01),
                );
                out.push(((chan_cfg & 0x03) << 6) | (((frame_len >> 11) & 0x03) as u8));
                out.push(((frame_len >> 3) & 0xFF) as u8);
                out.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
                out.push(0xFC);
                out.extend_from_slice(raw);
                out
            }
        };
        self.idx += 1;

        let mut pkt = Packet::from_vec(payload);
        pkt.pts = s.pts;
        pkt.dts = s.dts;
        pkt.duration = s.duration;
        pkt.time_base = self.time_base;
        pkt.stream_index = 0;
        if s.keyframe {
            pkt.flags = pkt.flags.union(crate::codec::packet::PacketFlags::KEY);
        }
        Ok(pkt)
    }
}
