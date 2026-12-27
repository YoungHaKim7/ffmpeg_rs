//! Native FLAC container demuxer — port of `FFmpeg/libavformat/flacdec.c`.
//!
//! Reads the `"fLaC"` magic + metadata blocks (extracting the 34-byte
//! `STREAMINFO` into `codecpar.extradata`), then splits the audio payload into
//! whole CRC-8-verified FLAC frames for [`crate::codec::audio::flac::FlacDecoder`].

use crate::{
    codec::{
        audio::flac::{StreamInfo, parse_frame_header},
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
    },
    fferror::{Error, Result},
    util::{channel_layout::ChannelLayout, samplefmt::SampleFormat},
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    id3,
    io::IoContext,
};

/// `flac_probe` (`libavformat/flacdec.c:291`): `"fLaC"` magic (optionally after ID3v2).
pub fn probe(buf: &[u8]) -> u32 {
    let off = if id3::id3v2_match(buf) {
        id3::id3v2_tag_len(buf)
    } else {
        0
    };
    if buf.get(off..off + 4) == Some(b"fLaC") {
        PROBE_SCORE_MAX
    } else {
        0
    }
}

pub struct FlacDemuxer {
    info: Option<StreamInfo>,
    payload: Vec<u8>,
    pos: usize,
    pts: i64,
}

impl Default for FlacDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl FlacDemuxer {
    pub fn new() -> Self {
        Self {
            info: None,
            payload: Vec::new(),
            pos: 0,
            pts: 0,
        }
    }
}

impl Demuxer for FlacDemuxer {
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
        let mut off = if id3::id3v2_match(&all) {
            id3::id3v2_tag_len(&all)
        } else {
            0
        };
        if all.get(off..off + 4) != Some(b"fLaC") {
            return Err(Error::InvalidData("missing fLaC magic".into()));
        }
        off += 4;

        let mut extradata = Vec::new();
        let mut info: Option<StreamInfo> = None;

        loop {
            if off + 4 > all.len() {
                return Err(Error::InvalidData("truncated FLAC metadata header".into()));
            }
            let h0 = all[off];
            let is_last = (h0 & 0x80) != 0;
            let block_type = h0 & 0x7F;
            let len = ((all[off + 1] as usize) << 16)
                | ((all[off + 2] as usize) << 8)
                | (all[off + 3] as usize);
            off += 4;
            if off + len > all.len() {
                return Err(Error::InvalidData("truncated FLAC metadata block".into()));
            }
            if block_type == 0 && len >= 34 {
                extradata = all[off..off + 34].to_vec();
                info = Some(StreamInfo::parse(&extradata)?);
            }
            off += len;
            if is_last {
                break;
            }
        }

        let si = info.ok_or_else(|| Error::InvalidData("FLAC missing STREAMINFO".into()))?;
        let mut st = Stream::new_audio(0);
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
        st.set_pts_info(1, si.sample_rate as i64);
        if si.total_samples > 0 {
            st.duration = si.total_samples as i64;
        }
        self.info = Some(si);
        self.payload = all[off..].to_vec();
        self.pos = 0;
        self.pts = 0;
        Ok(st)
    }

    fn read_packet(&mut self, _io: &mut IoContext) -> Result<Packet> {
        let buf = &self.payload;
        if self.pos >= buf.len() {
            return Err(Error::Eof);
        }

        // Sync to current frame header
        let mut start = self.pos;
        let hdr = loop {
            if start + 6 > buf.len() {
                self.pos = buf.len();
                return Err(Error::Eof);
            }
            if buf[start] == 0xFF && (buf[start + 1] & 0xFE) == 0xF8 {
                if let Ok(h) = parse_frame_header(&buf[start..], self.info.as_ref()) {
                    break h;
                }
            }
            start += 1;
        };

        // Find the next valid FLAC frame header whose sample_rate/channels/bps match
        // (and validate CRC-16 of the current frame to eliminate false syncs inside payloads).
        let min_step = hdr.header_bytes + 2;
        let mut end = buf.len();
        let mut scan = start + min_step;
        while scan + 6 <= buf.len() {
            if buf[scan] == 0xFF && (buf[scan + 1] & 0xFE) == 0xF8 {
                if let Ok(next_h) = parse_frame_header(&buf[scan..], self.info.as_ref()) {
                    if next_h.sample_rate == hdr.sample_rate
                        && next_h.channels == hdr.channels
                        && next_h.bps == hdr.bps
                        && flac_crc16(&buf[start..scan]) == 0
                    {
                        end = scan;
                        break;
                    }
                }
            }
            scan += 1;
        }

        let mut pkt = Packet::from_vec(buf[start..end].to_vec());
        pkt.pts = self.pts;
        pkt.dts = self.pts;
        pkt.duration = hdr.blocksize as i64;
        pkt.stream_index = 0;
        self.pts += hdr.blocksize as i64;
        self.pos = end;
        Ok(pkt)
    }
}

/// FLAC CRC-16 (polynomial `x^16 + x^15 + x^2 + 1`, `0x8005`).
/// Over a complete frame including its trailing 2-byte big-endian CRC-16,
/// `flac_crc16(frame) == 0`.
fn flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}
