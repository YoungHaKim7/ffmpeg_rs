//! Animated GIF demuxer & muxer — port of `FFmpeg/libavformat/gifdec.c` and
//! `libavformat/gif.c`.

use crate::{
    NOPTS,
    codec::{
        packet::{Packet, PacketFlags},
        params::{CodecId, CodecParameters, MediaType},
        video::image::gif::{
            GIF_APP_EXT_LABEL, GIF_EXTENSION_INTRODUCER, GIF_GCE_EXT_LABEL, GIF_IMAGE_SEPARATOR,
            GIF_TRAILER, GIF87A_SIG, GIF89A_SIG, GifParsedFrame, NETSCAPE_EXT_STR,
            split_gif_frames,
        },
    },
    fferror::{Error, Result},
    util::{pixfmt::PixelFormat, rational::Rational},
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
    mux::Muxer,
};

const GIF_DEFAULT_DELAY: i64 = 10;

/// `gif_probe` (`libavformat/gifdec.c:72`) — returns `PROBE_SCORE_MAX` (100),
/// taking precedence over `gif_pipe` (99) just like FFmpeg.
pub fn probe(buf: &[u8]) -> u32 {
    if buf.len() < 10 {
        return 0;
    }
    if &buf[0..6] != GIF87A_SIG && &buf[0..6] != GIF89A_SIG {
        return 0;
    }
    if u16::from_le_bytes([buf[6], buf[7]]) == 0 || u16::from_le_bytes([buf[8], buf[9]]) == 0 {
        return 0;
    }
    PROBE_SCORE_MAX
}

/// `ff_gif_demuxer` (`libavformat/gifdec.c`).
pub struct GifDemuxer {
    frames: Vec<GifParsedFrame>,
    next_idx: usize,
    pts: i64,
    time_base: Rational,
}

impl Default for GifDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl GifDemuxer {
    pub fn new() -> Self {
        Self {
            frames: Vec::new(),
            next_idx: 0,
            pts: 0,
            time_base: Rational::new(1, 100),
        }
    }
}

fn skip_subblocks(buf: &[u8], pos: &mut usize) {
    while *pos < buf.len() {
        let sb = buf[*pos] as usize;
        *pos += 1;
        if sb == 0 {
            break;
        }
        *pos = (*pos + sb).min(buf.len());
    }
}

impl Demuxer for GifDemuxer {
    fn read_header(&mut self, io: &mut IoContext) -> Result<Stream> {
        let all = io.read_to_end()?;
        let sig_pos = all
            .windows(6)
            .position(|w| w == GIF87A_SIG || w == GIF89A_SIG)
            .ok_or_else(|| Error::InvalidData("missing GIF signature".into()))?;
        let data = &all[sig_pos..];
        if data.len() < 13 {
            return Err(Error::InvalidData("GIF header too short".into()));
        }

        let width = u16::from_le_bytes([data[6], data[7]]) as u32;
        let height = u16::from_le_bytes([data[8], data[9]]) as u32;
        if width == 0 || height == 0 {
            return Err(Error::InvalidData("GIF has zero width/height".into()));
        }
        let flags = data[10];
        let aspect = data[12] as i32;

        // Scan once for frame count and total duration in centiseconds.
        let mut pos = 13usize;
        if (flags & 0x80) != 0 {
            pos += 3 * (1usize << ((flags & 0x07) + 1));
        }
        let mut nb_frames = 0i64;
        let mut duration = 0i64;
        while pos < data.len() {
            let block = data[pos];
            pos += 1;
            if block == GIF_TRAILER {
                break;
            } else if block == GIF_EXTENSION_INTRODUCER {
                if pos >= data.len() {
                    break;
                }
                let subtype = data[pos];
                pos += 1;
                if subtype == GIF_GCE_EXT_LABEL {
                    if pos >= data.len() {
                        break;
                    }
                    let bsz = data[pos] as usize;
                    pos += 1;
                    if bsz == 4 && pos + 4 <= data.len() {
                        let d = u16::from_le_bytes([data[pos + 1], data[pos + 2]]) as i64;
                        duration += if d != 0 { d } else { GIF_DEFAULT_DELAY };
                        pos += 4;
                    } else {
                        pos = (pos + bsz).min(data.len());
                    }
                    skip_subblocks(data, &mut pos);
                } else {
                    skip_subblocks(data, &mut pos);
                }
            } else if block == GIF_IMAGE_SEPARATOR {
                if pos + 9 > data.len() {
                    break;
                }
                let iflags = data[pos + 8];
                pos += 9;
                if (iflags & 0x80) != 0 {
                    pos += 3 * (1usize << ((iflags & 0x07) + 1));
                }
                if pos < data.len() {
                    pos += 1; // LZW min code size
                }
                skip_subblocks(data, &mut pos);
                nb_frames += 1;
            } else {
                break;
            }
        }

        self.frames = split_gif_frames(data);
        self.next_idx = 0;
        self.pts = 0;
        self.time_base = Rational::new(1, 100);

        let mut st = Stream::new_video(0);
        st.set_pts_info(1, 100);
        st.codecpar = CodecParameters {
            codec_type: MediaType::Video,
            codec_id: CodecId::Gif,
            format: PixelFormat::Bgra,
            width,
            height,
            sample_aspect_ratio: if aspect != 0 {
                Rational::new(aspect + 15, 64)
            } else {
                Rational::UNKNOWN
            },
            ..CodecParameters::default()
        };
        if nb_frames > 1 && duration > 0 {
            let (r, _) = Rational::reduce(100, (duration / nb_frames).max(1), i32::MAX as i64);
            st.avg_frame_rate = r;
            st.r_frame_rate = r;
        } else if duration > 0 {
            st.avg_frame_rate = Rational::new(100, duration as i32);
            st.r_frame_rate = st.avg_frame_rate;
        }
        st.codecpar.framerate = st.avg_frame_rate;
        st.start_time = 0;
        st.duration = duration;
        st.nb_frames = nb_frames;
        Ok(st)
    }

    fn read_packet(&mut self, _io: &mut IoContext) -> Result<Packet> {
        if self.next_idx >= self.frames.len() {
            return Err(Error::Eof);
        }
        let f = &self.frames[self.next_idx];
        self.next_idx += 1;
        let mut pkt = Packet::from_vec(f.data.clone());
        pkt.stream_index = 0;
        pkt.pts = self.pts;
        pkt.dts = self.pts;
        pkt.duration = f.delay;
        pkt.time_base = self.time_base;
        if f.keyframe {
            pkt.flags = PacketFlags::KEY;
        }
        self.pts += f.delay;
        Ok(pkt)
    }
}

// ===========================================================================
// GifMuxer (`libavformat/gif.c`)
// ===========================================================================

fn gif_parse_gce_delay_pos(data: &[u8]) -> Option<usize> {
    let mut pos = 0usize;
    while pos < data.len() {
        let x = data[pos];
        pos += 1;
        if x != GIF_EXTENSION_INTRODUCER {
            return None;
        }
        if pos >= data.len() {
            return None;
        }
        let label = data[pos];
        pos += 1;
        if label == GIF_GCE_EXT_LABEL {
            // pos points to block_size (0x04), +1 is flags, +2 is delay_lo
            return Some(pos + 2);
        }
        while pos < data.len() {
            let bsz = data[pos] as usize;
            pos += 1;
            if bsz == 0 {
                break;
            }
            pos = (pos + bsz).min(data.len());
        }
    }
    None
}

/// `ff_gif_muxer` (`libavformat/gif.c`).
pub struct GifMuxer {
    /// Loop count: `0` = infinite loop, `-1` = no NETSCAPE2.0 extension, `>0` = N loops.
    pub loop_count: i32,
    /// Optional forced final frame delay in centiseconds (`-1` = reuse previous).
    pub last_delay: i32,
    duration: u16,
    wrote_header: bool,
    have_end: bool,
    prev_pkt: Option<Packet>,
}

impl Default for GifMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl GifMuxer {
    pub fn new() -> Self {
        Self {
            loop_count: 0,
            last_delay: -1,
            duration: 0,
            wrote_header: false,
            have_end: false,
            prev_pkt: None,
        }
    }

    fn get_delay(&mut self, prev: &Packet, next: Option<&Packet>) -> u16 {
        if let Some(new_pkt) = next
            && new_pkt.pts != NOPTS
            && prev.pts != NOPTS
        {
            self.duration = (new_pkt.pts - prev.pts).clamp(0, u16::MAX as i64) as u16;
        } else if next.is_none() && self.last_delay >= 0 {
            self.duration = self.last_delay.clamp(0, u16::MAX as i32) as u16;
        } else if prev.duration > 0 {
            self.duration = prev.duration.clamp(0, u16::MAX as i64) as u16;
        }
        self.duration
    }

    fn flush_prev(&mut self, io: &mut IoContext, next_pkt: Option<&Packet>) -> Result<()> {
        let Some(pkt) = self.prev_pkt.take() else {
            return Ok(());
        };
        if !pkt.data.is_empty() {
            self.have_end = pkt.data[pkt.data.len() - 1] == GIF_TRAILER;
        }
        let delay = self.get_delay(&pkt, next_pkt);

        if !self.wrote_header {
            self.wrote_header = true;
            let mut off = 13usize;
            if pkt.data.len() < 13 {
                return Err(Error::InvalidData("GIF packet shorter than header".into()));
            }
            if (pkt.data[10] & 0x80) != 0 {
                off += 3 * (1usize << ((pkt.data[10] & 0x07) + 1));
            }
            if pkt.data.len() < off + 2 {
                return Err(Error::InvalidData("GIF packet truncated after GCT".into()));
            }
            io.write_all(&pkt.data[..off])?;

            if pkt.data[off] == GIF_EXTENSION_INTRODUCER && pkt.data[off + 1] == GIF_APP_EXT_LABEL {
                off += 19;
            }
            if pkt.data.len() <= off {
                return Err(Error::InvalidData("GIF packet empty after header".into()));
            }

            if self.loop_count >= 0 {
                let mut ext = Vec::with_capacity(19);
                ext.push(GIF_EXTENSION_INTRODUCER);
                ext.push(GIF_APP_EXT_LABEL);
                ext.push(0x0B);
                ext.extend_from_slice(NETSCAPE_EXT_STR);
                ext.push(0x03);
                ext.push(0x01);
                ext.extend_from_slice(&(self.loop_count as u16).to_le_bytes());
                ext.push(0x00);
                io.write_all(&ext)?;
            }

            let body = &pkt.data[off..];
            if let Some(dpos) = gif_parse_gce_delay_pos(body)
                && dpos + 2 <= body.len()
            {
                io.write_all(&body[..dpos])?;
                io.write_all(&delay.to_le_bytes())?;
                io.write_all(&body[dpos + 2..])?;
            } else {
                io.write_all(body)?;
            }
        } else {
            let body = &pkt.data;
            if let Some(dpos) = gif_parse_gce_delay_pos(body)
                && dpos + 2 <= body.len()
            {
                io.write_all(&body[..dpos])?;
                io.write_all(&delay.to_le_bytes())?;
                io.write_all(&body[dpos + 2..])?;
            } else {
                io.write_all(body)?;
            }
        }
        Ok(())
    }
}

impl Muxer for GifMuxer {
    fn init(&mut self, streams: &[Stream]) -> Result<()> {
        if streams.is_empty() || streams[0].codecpar.codec_type != MediaType::Video {
            return Err(Error::InvalidArgument(
                "GIF muxer requires a video stream".into(),
            ));
        }
        if streams[0].codecpar.codec_id != CodecId::Gif {
            return Err(Error::InvalidArgument(
                "GIF muxer requires GIF codec".into(),
            ));
        }
        Ok(())
    }

    fn write_header(&mut self, _io: &mut IoContext, _streams: &[Stream]) -> Result<()> {
        self.wrote_header = false;
        self.have_end = false;
        self.prev_pkt = None;
        Ok(())
    }

    fn write_packet(
        &mut self,
        io: &mut IoContext,
        _streams: &[Stream],
        pkt: &Packet,
    ) -> Result<()> {
        if self.prev_pkt.is_none() {
            self.prev_pkt = Some(pkt.clone());
            return Ok(());
        }
        self.flush_prev(io, Some(pkt))?;
        self.prev_pkt = Some(pkt.clone());
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut IoContext, _streams: &[Stream]) -> Result<()> {
        if self.prev_pkt.is_none() {
            return Err(Error::InvalidArgument(
                "GIF muxer received no frames".into(),
            ));
        }
        self.flush_prev(io, None)?;
        if !self.have_end {
            io.write_all(&[GIF_TRAILER])?;
        }
        Ok(())
    }
}
