//! Raw MPEG-1 / MPEG-2 elementary video stream demuxer — port of
//! `FFmpeg/libavformat/mpegvideodec.c`.

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        video::mpeg2::probe_seq_info,
    },
    fferror::{Error, Result},
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
};

const SEQ_START_CODE: u8 = 0xB3;
const GOP_START_CODE: u8 = 0xB8;
const PIC_START_CODE: u8 = 0x00;
const EXT_START_CODE: u8 = 0xB5;
const SLICE_MIN: u8 = 0x01;
const SLICE_MAX: u8 = 0xAF;

/// `mpegvideo_probe` (`libavformat/mpegvideodec.c`): look for sequence header
/// (`00 00 01 B3`), picture header (`00 00 01 00`), and slice start codes
/// (`00 00 01 01..AF`).
pub fn probe(buf: &[u8]) -> u32 {
    if buf.len() < 12 {
        return 0;
    }
    let mut seq = 0u32;
    let mut pic = 0u32;
    let mut sli = 0u32;
    let mut ext = 0u32;
    let mut i = 0usize;
    while i + 4 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            match buf[i + 3] {
                SEQ_START_CODE => seq += 1,
                PIC_START_CODE => pic += 1,
                EXT_START_CODE => ext += 1,
                SLICE_MIN..=SLICE_MAX => sli += 1,
                _ => {}
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    if seq > 0 && pic > 0 && sli > 0 {
        if ext > 0 {
            PROBE_SCORE_MAX / 2 + 2
        } else {
            PROBE_SCORE_MAX / 2 + 1
        }
    } else {
        0
    }
}

pub struct MpegVideoDemuxer {
    packets: Vec<Vec<u8>>,
    next: usize,
}

impl Default for MpegVideoDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegVideoDemuxer {
    pub fn new() -> Self {
        Self {
            packets: Vec::new(),
            next: 0,
        }
    }
}

/// Split an elementary MPEG-1/2 stream into per-picture access units (each
/// carrying any preceding sequence/GOP headers plus the picture and its slices).
fn split_pictures(data: &[u8]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    let mut cur_start = 0usize;
    let mut has_pic = false;
    let mut i = 0usize;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let code = data[i + 3];
            if has_pic && matches!(code, SEQ_START_CODE | GOP_START_CODE | PIC_START_CODE) {
                units.push(data[cur_start..i].to_vec());
                cur_start = i;
                has_pic = code == PIC_START_CODE;
            } else if code == PIC_START_CODE {
                has_pic = true;
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    if cur_start < data.len() {
        units.push(data[cur_start..].to_vec());
    }
    units
}

impl Demuxer for MpegVideoDemuxer {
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
        let (width, height, fps, pix_fmt, is_mpeg2) = probe_seq_info(&all).ok_or_else(|| {
            Error::InvalidData("MPEG video stream missing sequence header".into())
        })?;
        let mut st = Stream::new_video(0);
        st.codecpar = CodecParameters {
            codec_type: MediaType::Video,
            codec_id: if is_mpeg2 {
                CodecId::Mpeg2video
            } else {
                CodecId::Mpeg1video
            },
            format: pix_fmt,
            width,
            height,
            framerate: fps,
            ..CodecParameters::default()
        };
        st.avg_frame_rate = fps;
        st.r_frame_rate = fps;
        st.set_pts_info(fps.den.max(1) as i64, fps.num.max(1) as i64);
        self.packets = split_pictures(&all);
        self.next = 0;
        Ok(st)
    }

    fn read_packet(&mut self, _io: &mut IoContext) -> Result<Packet> {
        if self.next >= self.packets.len() {
            return Err(Error::Eof);
        }
        let buf = std::mem::take(&mut self.packets[self.next]);
        let idx = self.next as i64;
        self.next += 1;
        let mut pkt = Packet::from_vec(buf);
        pkt.pts = crate::util::NOPTS;
        pkt.dts = idx;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
