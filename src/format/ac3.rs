//! Raw ATSC A/52 (AC-3) demuxer — port of `FFmpeg/libavformat/ac3dec.c`.

use crate::{
    codec::{
        audio::ac3::parse_ac3_header,
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
    },
    fferror::{Error, Result},
    util::{channel_layout::ChannelLayout, samplefmt::SampleFormat},
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
};

/// `ac3_probe` (`libavformat/ac3dec.c:36`): walk consecutive `0x0B77` syncframes.
pub fn probe(buf: &[u8]) -> u32 {
    let mut max_frames = 0u32;
    let mut pos = 0usize;
    while pos + 7 <= buf.len() {
        if buf[pos] == 0x0B && buf[pos + 1] == 0x77 {
            let mut cur = pos;
            let mut count = 0u32;
            while cur + 7 <= buf.len() {
                let Ok(hdr) = parse_ac3_header(&buf[cur..]) else {
                    break;
                };
                if hdr.frame_size < 16 || cur + hdr.frame_size > buf.len() {
                    if count == 0 && hdr.frame_size >= 16 {
                        count = 1;
                    }
                    break;
                }
                count += 1;
                cur += hdr.frame_size;
            }
            if count > max_frames {
                max_frames = count;
            }
            if max_frames >= 4 {
                break;
            }
        }
        pos += 1;
    }
    if max_frames >= 4 {
        PROBE_SCORE_MAX / 2 + 2
    } else if max_frames >= 2 {
        PROBE_SCORE_MAX / 4 + 2
    } else {
        0
    }
}

pub struct Ac3Demuxer {
    data: Vec<u8>,
    pos: usize,
    pts: i64,
    sample_rate: i64,
}

impl Default for Ac3Demuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Ac3Demuxer {
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
            pts: 0,
            sample_rate: 48000,
        }
    }
}

impl Demuxer for Ac3Demuxer {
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
        let mut start = 0usize;
        let hdr = loop {
            if start + 7 > all.len() {
                return Err(Error::InvalidData("missing AC-3 syncword".into()));
            }
            if all[start] == 0x0B
                && all[start + 1] == 0x77
                && let Ok(h) = parse_ac3_header(&all[start..])
            {
                break h;
            }
            start += 1;
        };

        let mut st = Stream::new_audio(0);
        st.codecpar = CodecParameters {
            codec_type: MediaType::Audio,
            codec_id: CodecId::Ac3,
            sample_rate: hdr.sample_rate as i32,
            bit_rate: hdr.bit_rate as i64,
            ch_layout: ChannelLayout::default_for(hdr.channels as usize),
            sample_fmt: SampleFormat::Fltp,
            ..CodecParameters::default()
        };
        st.set_pts_info(1, hdr.sample_rate as i64);
        self.data = all;
        self.pos = start;
        self.pts = 0;
        self.sample_rate = hdr.sample_rate as i64;
        Ok(st)
    }

    fn read_packet(&mut self, _io: &mut IoContext) -> Result<Packet> {
        while self.pos + 7 <= self.data.len() {
            if self.data[self.pos] == 0x0B
                && self.data[self.pos + 1] == 0x77
                && let Ok(hdr) = parse_ac3_header(&self.data[self.pos..])
            {
                let end = self.pos + hdr.frame_size;
                if end > self.data.len() {
                    self.pos = self.data.len();
                    return Err(Error::Eof);
                }
                let mut pkt = Packet::from_vec(self.data[self.pos..end].to_vec());
                pkt.pts = self.pts;
                pkt.dts = self.pts;
                pkt.duration = 1536;
                pkt.time_base = crate::util::rational::Rational::new(1, self.sample_rate as i32);
                self.pts += 1536;
                self.pos = end;
                return Ok(pkt);
            }
            self.pos += 1;
        }
        Err(Error::Eof)
    }
}
