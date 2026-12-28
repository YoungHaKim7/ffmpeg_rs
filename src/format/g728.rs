//! Raw ITU-T G.728 demuxer — port of `FFmpeg/libavformat/g728dec.c`.

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
    },
    fferror::{Error, Result},
    util::{channel_layout::ChannelLayout, samplefmt::SampleFormat},
};

use super::{Stream, demux::Demuxer, io::IoContext};

pub struct G728Demuxer {
    next_pts: i64,
}

impl Default for G728Demuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl G728Demuxer {
    pub fn new() -> Self {
        Self { next_pts: 0 }
    }
}

impl Demuxer for G728Demuxer {
    fn read_header(&mut self, _io: &mut IoContext) -> Result<Stream> {
        let mut st = Stream::new_audio(0);
        st.codecpar = CodecParameters {
            codec_type: MediaType::Audio,
            codec_id: CodecId::G728,
            sample_rate: 8000,
            bit_rate: 16000,
            block_align: 5,
            ch_layout: ChannelLayout::MONO,
            sample_fmt: SampleFormat::Flt,
            ..CodecParameters::default()
        };
        st.set_pts_info(1, 8000);
        self.next_pts = 0;
        Ok(st)
    }

    fn read_packet(&mut self, io: &mut IoContext) -> Result<Packet> {
        let mut buf = vec![0u8; 1020]; // divisible by 5 (g728dec.c:43)
        let n = io.read(&mut buf)?;
        if n == 0 {
            return Err(Error::Eof);
        }
        buf.truncate(n);
        let dur = ((n / 5) * 20) as i64;
        let mut pkt = Packet::from_vec(buf);
        pkt.stream_index = 0;
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        pkt.duration = dur;
        self.next_pts += dur;
        Ok(pkt)
    }
}
