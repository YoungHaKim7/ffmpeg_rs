//! On2 IVF container demuxer & muxer — port of `FFmpeg/libavformat/ivfdec.c`
//! and `FFmpeg/libavformat/ivfenc.c`.
//!
//! Container layout:
//! - 32-byte file header: `"DKIF"`, version (`u16` LE = 0), header size (`u16` LE = 32),
//!   FourCC (`"VP80"` / `"VP90"` / `"AV01"`), width (`u16` LE), height (`u16` LE),
//!   timebase den (`u32` LE), timebase num (`u32` LE), frame count (`u32` LE), unused (`u32` LE).
//! - Sequence of frames: 12-byte frame header (`size: u32 LE`, `pts: i64 LE`) + `size` payload bytes.

use crate::{
    codec::{
        packet::{Packet, PacketFlags},
        params::{CodecId, MediaType},
        parser::{CodecParser, create_parser},
    },
    fferror::{Error, Result},
    util::rational::Rational,
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
    mux::Muxer,
};

const IVF_HEADER_SIZE: u16 = 32;

/// `ivfdec.c:probe` — match `"DKIF"`, version 0, header size 32.
pub fn probe(buf: &[u8]) -> u32 {
    if buf.len() >= 8
        && &buf[0..4] == b"DKIF"
        && u16::from_le_bytes([buf[4], buf[5]]) == 0
        && u16::from_le_bytes([buf[6], buf[7]]) == IVF_HEADER_SIZE
    {
        PROBE_SCORE_MAX - 2
    } else {
        0
    }
}

fn fourcc_to_codec_id(tag: &[u8; 4]) -> CodecId {
    match tag {
        b"VP80" => CodecId::Vp8,
        b"VP90" => CodecId::Vp9,
        b"AV01" => CodecId::Av1,
        _ => CodecId::None,
    }
}

fn codec_id_to_fourcc(codec_id: CodecId) -> Option<&'static [u8; 4]> {
    match codec_id {
        CodecId::Vp8 => Some(b"VP80"),
        CodecId::Vp9 => Some(b"VP90"),
        CodecId::Av1 => Some(b"AV01"),
        _ => None,
    }
}

/// Port of `ff_ivf_demuxer` (`FFmpeg/libavformat/ivfdec.c`).
#[derive(Default)]
pub struct IvfDemuxer {
    time_base: Rational,
    parser: Option<Box<dyn CodecParser>>,
}

impl IvfDemuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Demuxer for IvfDemuxer {
    fn read_header(&mut self, io: &mut IoContext) -> Result<Stream> {
        let mut hdr = [0u8; 32];
        if io.read(&mut hdr)? < 32 {
            return Err(Error::InvalidData("truncated IVF header".into()));
        }
        if &hdr[0..4] != b"DKIF" {
            return Err(Error::InvalidData("missing IVF 'DKIF' signature".into()));
        }
        let version = u16::from_le_bytes([hdr[4], hdr[5]]);
        let header_size = u16::from_le_bytes([hdr[6], hdr[7]]);
        if version != 0 || header_size < IVF_HEADER_SIZE {
            return Err(Error::InvalidData(format!(
                "unsupported IVF version={version} header_size={header_size}"
            )));
        }
        if header_size > IVF_HEADER_SIZE {
            io.skip((header_size - IVF_HEADER_SIZE) as u64)?;
        }

        let tag: [u8; 4] = hdr[8..12].try_into().unwrap();
        let codec_id = fourcc_to_codec_id(&tag);
        let width = u16::from_le_bytes([hdr[12], hdr[13]]) as u32;
        let height = u16::from_le_bytes([hdr[14], hdr[15]]) as u32;
        let tb_den = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let tb_num = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
        let nb_frames = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as i64;

        let tb = if tb_den == 0 || tb_num == 0 {
            Rational::new(1, 25)
        } else {
            Rational::new(tb_num as i32, tb_den as i32)
        };
        self.time_base = tb;
        self.parser = create_parser(codec_id);

        let mut st = Stream::new_video(0);
        st.codecpar.codec_type = MediaType::Video;
        st.codecpar.codec_id = codec_id;
        st.codecpar.width = width;
        st.codecpar.height = height;
        st.nb_frames = nb_frames;
        st.duration = nb_frames;
        st.set_pts_info(tb.num as i64, tb.den as i64);
        st.avg_frame_rate = Rational::new(tb.den, tb.num);
        st.r_frame_rate = st.avg_frame_rate;
        st.codecpar.framerate = st.avg_frame_rate;
        if matches!(codec_id, CodecId::Vp8 | CodecId::Vp9 | CodecId::Av1) {
            st.codecpar.format = crate::util::pixfmt::PixelFormat::Yuv420p;
        }
        Ok(st)
    }

    fn read_packet(&mut self, io: &mut IoContext) -> Result<Packet> {
        let pos = io.tell();
        let mut fhdr = [0u8; 12];
        let got = io.read(&mut fhdr)?;
        if got == 0 {
            return Err(Error::Eof);
        }
        if got < 12 {
            return Err(Error::InvalidData("truncated IVF frame header".into()));
        }
        let size = u32::from_le_bytes(fhdr[0..4].try_into().unwrap()) as usize;
        let pts = i64::from_le_bytes(fhdr[4..12].try_into().unwrap());
        let data = if size == 0 {
            Vec::new()
        } else {
            let mut buf = vec![0u8; size];
            let read_n = io.read(&mut buf)?;
            if read_n == 0 {
                return Err(Error::Eof);
            }
            buf.truncate(read_n);
            buf
        };

        let mut pkt = Packet::from_vec(data);
        pkt.stream_index = 0;
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.pos = pos;
        pkt.time_base = self.time_base;
        if let Some(parser) = self.parser.as_mut() {
            let info = parser.parse(&pkt.data);
            if info.key_frame == Some(true) {
                pkt.flags = PacketFlags::KEY;
            }
        }
        Ok(pkt)
    }
}

/// Port of `ff_ivf_muxer` (`FFmpeg/libavformat/ivfenc.c`).
#[derive(Debug, Default)]
pub struct IvfMuxer {
    frame_cnt: u32,
}

impl IvfMuxer {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Muxer for IvfMuxer {
    fn init(&mut self, streams: &[Stream]) -> Result<()> {
        let Some(st) = streams.first() else {
            return Err(Error::InvalidArgument("IVF requires 1 video stream".into()));
        };
        if codec_id_to_fourcc(st.codecpar.codec_id).is_none() {
            return Err(Error::InvalidArgument(format!(
                "IVF only supports VP8, VP9, and AV1 (got '{}')",
                st.codecpar.codec_id.name()
            )));
        }
        Ok(())
    }

    fn write_header(&mut self, io: &mut IoContext, streams: &[Stream]) -> Result<()> {
        let st = &streams[0];
        let tag = codec_id_to_fourcc(st.codecpar.codec_id)
            .ok_or_else(|| Error::InvalidArgument("unsupported IVF codec".into()))?;
        let tb = if st.time_base.num > 0 && st.time_base.den > 0 {
            st.time_base
        } else {
            Rational::new(1, 25)
        };

        let mut hdr = [0u8; 32];
        hdr[0..4].copy_from_slice(b"DKIF");
        hdr[4..6].copy_from_slice(&0u16.to_le_bytes());
        hdr[6..8].copy_from_slice(&IVF_HEADER_SIZE.to_le_bytes());
        hdr[8..12].copy_from_slice(tag);
        hdr[12..14].copy_from_slice(&(st.codecpar.width as u16).to_le_bytes());
        hdr[14..16].copy_from_slice(&(st.codecpar.height as u16).to_le_bytes());
        hdr[16..20].copy_from_slice(&(tb.den as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(tb.num as u32).to_le_bytes());
        hdr[24..28].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        hdr[28..32].copy_from_slice(&0u32.to_le_bytes());
        io.write_all(&hdr)
    }

    fn write_packet(
        &mut self,
        io: &mut IoContext,
        _streams: &[Stream],
        pkt: &Packet,
    ) -> Result<()> {
        let mut fhdr = [0u8; 12];
        fhdr[0..4].copy_from_slice(&(pkt.data.len() as u32).to_le_bytes());
        fhdr[4..12].copy_from_slice(&pkt.pts.to_le_bytes());
        io.write_all(&fhdr)?;
        io.write_all(&pkt.data)?;
        self.frame_cnt = self.frame_cnt.saturating_add(1);
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut IoContext, _streams: &[Stream]) -> Result<()> {
        io.flush()?;
        let end = io.tell();
        if io.seek(24).is_ok() {
            let _ = io.write_all(&self.frame_cnt.to_le_bytes());
            let _ = io.seek(end);
            let _ = io.flush();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{DemuxOptions, InputFormatContext, OutputFormatContext};

    #[test]
    fn ivf_probe_and_roundtrip_vp8_vp9_av1() {
        let dir = std::env::temp_dir().join(format!("ffmpeg_rs_ivf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for (i, codec_id) in [CodecId::Vp8, CodecId::Vp9, CodecId::Av1]
            .into_iter()
            .enumerate()
        {
            let mut st = Stream::new_video(0);
            st.codecpar.codec_id = codec_id;
            st.codecpar.width = 64;
            st.codecpar.height = 48;
            st.set_pts_info(1, 30);

            let path = dir.join(format!("test_{i}.ivf"));
            let mut octx = OutputFormatContext::create(path.to_str().unwrap(), None, st).unwrap();
            octx.write_header().unwrap();
            for pts in 0..3i64 {
                let mut p = Packet::from_vec(vec![0x10, pts as u8, 0x22, 0x33]);
                p.pts = pts;
                octx.write_frame(&p).unwrap();
            }
            octx.write_trailer().unwrap();

            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(probe(&bytes), PROBE_SCORE_MAX - 2);

            let mut ictx =
                InputFormatContext::open(path.to_str().unwrap(), None, &DemuxOptions::default())
                    .unwrap();
            assert_eq!(ictx.iformat.name, "ivf");
            let dst = &ictx.streams[0];
            assert_eq!(dst.codecpar.codec_id, codec_id);
            assert_eq!(dst.codecpar.width, 64);
            assert_eq!(dst.codecpar.height, 48);
            assert_eq!(dst.nb_frames, 3);
            assert_eq!(dst.time_base, Rational::new(1, 30));

            for expected_pts in 0..3i64 {
                let pkt = ictx.read_frame().unwrap();
                assert_eq!(pkt.pts, expected_pts);
                assert_eq!(&*pkt.data, &[0x10, expected_pts as u8, 0x22, 0x33]);
            }
            assert!(matches!(ictx.read_frame(), Err(Error::Eof)));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
