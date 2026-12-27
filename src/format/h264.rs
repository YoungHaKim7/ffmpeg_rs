//! Raw Annex-B H.264 elementary stream demuxer — port of
//! `FFmpeg/libavformat/h264dec.c` (`h264_probe` + raw video packetization).

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        video::h264::probe_sps_info,
    },
    fferror::{Error, Result},
    util::pixfmt::PixelFormat,
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
};

/// `h264_probe` (`libavformat/h264dec.c:41`): look for Annex-B start codes
/// carrying valid SPS (7), PPS (8), and IDR/non-IDR slices (5/1).
pub fn probe(buf: &[u8]) -> u32 {
    if buf.len() < 8 {
        return 0;
    }
    let mut sps = 0u32;
    let mut pps = 0u32;
    let mut idr = 0u32;
    let mut sli = 0u32;
    let mut res = 0u32;

    let mut i = 0usize;
    while i + 4 < buf.len() {
        let sc = if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            3
        } else if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 0 && buf[i + 3] == 1 {
            4
        } else {
            i += 1;
            continue;
        };
        let hdr = buf[i + sc];
        if hdr & 0x80 != 0 {
            return 0; // forbidden_zero_bit set
        }
        let kind = hdr & 0x1F;
        match kind {
            1 => sli += 1,
            5 => idr += 1,
            7 => sps += 1,
            8 => pps += 1,
            6 | 9 | 10 | 11 | 12 => {}
            0 | 24..=31 => res += 1,
            _ => {}
        }
        i += sc + 1;
    }

    if sps > 0 && pps > 0 && (idr > 0 || sli > 0) && res == 0 {
        PROBE_SCORE_MAX / 2 + 1
    } else if sps > 0 && (idr > 0 || sli > 0) && res == 0 {
        PROBE_SCORE_MAX / 4 + 1
    } else {
        0
    }
}

pub struct H264Demuxer {
    data: Option<Vec<u8>>,
}

impl Default for H264Demuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Demuxer {
    pub fn new() -> Self {
        Self { data: None }
    }
}

impl Demuxer for H264Demuxer {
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
        let (width, height, fps) = probe_sps_info(&all)
            .ok_or_else(|| Error::InvalidData("H.264 stream missing valid SPS".into()))?;
        let mut st = Stream::new_video(0);
        st.codecpar = CodecParameters {
            codec_type: MediaType::Video,
            codec_id: CodecId::H264,
            format: PixelFormat::Yuv420p,
            width,
            height,
            framerate: fps,
            ..CodecParameters::default()
        };
        st.avg_frame_rate = fps;
        st.r_frame_rate = fps;
        st.set_pts_info(fps.den.max(1) as i64, fps.num.max(1) as i64);
        self.data = Some(all);
        Ok(st)
    }

    fn read_packet(&mut self, _io: &mut IoContext) -> Result<Packet> {
        let Some(buf) = self.data.take() else {
            return Err(Error::Eof);
        };
        let mut pkt = Packet::from_vec(buf);
        pkt.pts = 0;
        pkt.dts = 0;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
