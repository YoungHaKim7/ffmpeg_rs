//! DSD Stream File (DSF) demuxer & muxer — ports of
//! `FFmpeg/libavformat/dsf/demuxer.c`, `FFmpeg/libavformat/dsf/muxer.c`, and
//! `FFmpeg/libavformat/dsf.h` (FFmpeg 9.1).

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
    },
    fferror::{Error, Result},
    util::{
        channel_layout::{ChannelLayout, Order},
        samplefmt::SampleFormat,
    },
};

use super::{
    Stream,
    demux::{Demuxer, PROBE_SCORE_MAX},
    io::IoContext,
    mux::Muxer,
};

const DSF_BLOCK_SIZE: usize = 4096;
const DSF_TOTAL_SIZE_OFFSET: u64 = 12;
const DSF_METADATA_OFFSET: u64 = 20;
const DSF_SAMPLE_COUNT_OFFSET: u64 = 64;
const DSF_DATA_CHUNK_OFFSET: u64 = 80;
const DSF_DATA_SIZE_OFFSET: u64 = 84;

/// `dsf_channel_layout` (`dsf.h:25`): indexed by DSF fmt chunk channel_type 1..=7.
fn dsf_channel_layout(channel_type: u32) -> Option<ChannelLayout> {
    const CH_FL: u64 = 1 << 0;
    const CH_FR: u64 = 1 << 1;
    const CH_FC: u64 = 1 << 2;
    const CH_LFE: u64 = 1 << 3;
    const CH_BL: u64 = 1 << 4;
    const CH_BR: u64 = 1 << 5;
    let mask = match channel_type {
        1 => CH_FC,
        2 => CH_FL | CH_FR,
        3 => CH_FL | CH_FR | CH_FC,
        4 => CH_FL | CH_FR | CH_BL | CH_BR,
        5 => CH_FL | CH_FR | CH_FC | CH_LFE,
        6 => CH_FL | CH_FR | CH_FC | CH_BL | CH_BR,
        7 => CH_FL | CH_FR | CH_FC | CH_LFE | CH_BL | CH_BR,
        _ => return None,
    };
    ChannelLayout::from_mask(mask).ok()
}

fn dsf_channel_type(layout: &ChannelLayout) -> u32 {
    const CH_BL: u64 = 1 << 4;
    const CH_BR: u64 = 1 << 5;
    const CH_SL: u64 = 1 << 9;
    const CH_SR: u64 = 1 << 10;
    let native = match layout.order {
        Order::Native => *layout,
        Order::Unspecified => ChannelLayout::default_for(layout.nb_channels),
    };
    let mut mask = native.mask;
    if (mask & (CH_BL | CH_BR)) == 0 && (mask & CH_SL) != 0 && (mask & CH_SR) != 0 {
        mask ^= CH_SL | CH_SR | CH_BL | CH_BR;
    }
    for t in 1..=7u32 {
        if let Some(l) = dsf_channel_layout(t)
            && l.mask == mask
        {
            return t;
        }
    }
    0
}

/// `dsf_probe` (`dsf/demuxer.c:36`).
pub fn probe(buf: &[u8]) -> u32 {
    if buf.len() < 12 || &buf[..4] != b"DSD " {
        return 0;
    }
    let chunk_size = u64::from_le_bytes(buf[4..12].try_into().unwrap());
    if chunk_size == 28 { PROBE_SCORE_MAX } else { 0 }
}

fn rl32(io: &mut IoContext) -> Result<u32> {
    let mut b = [0u8; 4];
    io.read(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn rl64(io: &mut IoContext) -> Result<u64> {
    let mut b = [0u8; 8];
    io.read(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

// ---------------------------------------------------------------------------
// DsfDemuxer
// ---------------------------------------------------------------------------

pub struct DsfDemuxer {
    data_offset: u64,
    data_end: u64,
    audio_size: u64,
    data_size: u64,
    channels: usize,
    block_align: usize,
}

impl Default for DsfDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl DsfDemuxer {
    pub fn new() -> Self {
        Self {
            data_offset: 0,
            data_end: 0,
            audio_size: 0,
            data_size: 0,
            channels: 0,
            block_align: 0,
        }
    }
}

impl Demuxer for DsfDemuxer {
    fn read_header(&mut self, io: &mut IoContext) -> Result<Stream> {
        let mut magic = [0u8; 4];
        io.read(&mut magic)?;
        if &magic != b"DSD " || rl64(io)? != 28 {
            return Err(Error::InvalidData("DSF invalid DSD chunk".into()));
        }
        let _total_size = rl64(io)?;
        let _id3_pos = rl64(io)?;

        // fmt chunk
        let mut fmt_tag = [0u8; 4];
        io.read(&mut fmt_tag)?;
        if &fmt_tag != b"fmt " || rl64(io)? != 52 {
            return Err(Error::InvalidData("DSF invalid fmt chunk".into()));
        }
        if rl32(io)? != 1 {
            return Err(Error::InvalidData("DSF unknown format version".into()));
        }
        if rl32(io)? != 0 {
            return Err(Error::InvalidData("DSF unknown format id".into()));
        }
        let channel_type = rl32(io)?;
        let channels = rl32(io)? as usize;
        if channels == 0 {
            return Err(Error::InvalidData("DSF zero channels".into()));
        }
        let ch_layout = match dsf_channel_layout(channel_type) {
            Some(l) if l.nb_channels == channels => l,
            Some(_) => return Err(Error::InvalidArgument("DSF channel count mismatch".into())),
            None => ChannelLayout::unspecified(channels),
        };
        let dsd_rate = rl32(io)?;
        let sample_rate = (dsd_rate / 8) as i32;
        if sample_rate <= 0 {
            return Err(Error::InvalidData("DSF invalid sample rate".into()));
        }
        let codec_id = match rl32(io)? {
            1 => CodecId::DsdLsbfPlanar,
            8 => CodecId::DsdMsbfPlanar,
            b => {
                return Err(Error::InvalidData(format!(
                    "DSF unknown bits_per_sample {b}"
                )));
            }
        };
        let sample_count = rl64(io)?;
        let sample_bytes = sample_count / 8;
        self.audio_size = sample_bytes.saturating_mul(channels as u64);
        let blk_per_ch = rl32(io)? as usize;
        if blk_per_ch == 0 {
            return Err(Error::InvalidData(
                "DSF invalid block_size_per_channel".into(),
            ));
        }
        let _reserved = rl32(io)?;

        // data chunk
        let data_chunk_start = io.tell();
        let mut data_tag = [0u8; 4];
        io.read(&mut data_tag)?;
        if &data_tag != b"data" {
            return Err(Error::InvalidData("DSF missing data chunk".into()));
        }
        let chunk_size = rl64(io)?;
        if chunk_size < 12 {
            return Err(Error::InvalidData("DSF invalid data chunk size".into()));
        }
        self.data_offset = io.tell();
        self.data_size = chunk_size - 12;
        self.data_end = data_chunk_start + chunk_size;
        self.channels = channels;
        self.block_align = blk_per_ch * channels;

        let mut st = Stream::new_audio(0);
        st.codecpar = CodecParameters {
            codec_type: MediaType::Audio,
            codec_id,
            sample_rate,
            ch_layout,
            sample_fmt: SampleFormat::Fltp,
            block_align: self.block_align as i32,
            bit_rate: channels as i64 * 8 * sample_rate as i64,
            bits_per_coded_sample: 8,
            ..CodecParameters::default()
        };
        st.set_pts_info(1, sample_rate as i64);
        if self.data_size >= self.audio_size
            && self.data_size - self.audio_size < self.block_align as u64
        {
            st.duration = (self.audio_size / channels as u64) as i64;
        }
        Ok(st)
    }

    fn read_packet(&mut self, io: &mut IoContext) -> Result<Packet> {
        let pos = io.tell();
        if pos >= self.data_end {
            return Err(Error::Eof);
        }
        let ch = self.channels;
        let ba = self.block_align;

        if self.data_size > self.audio_size && pos == self.data_end.saturating_sub(ba as u64) {
            let data_pos = pos.saturating_sub(self.data_offset);
            if self.audio_size <= data_pos {
                return Err(Error::Eof);
            }
            let packet_size = (self.audio_size - data_pos) as usize;
            let skip_size = (self.data_size - data_pos - packet_size as u64) as usize;
            if packet_size == 0 || packet_size > ba || !packet_size.is_multiple_of(ch) {
                return Err(Error::InvalidData("DSF invalid partial last block".into()));
            }
            let per_ch = packet_size / ch;
            let skip_ch = skip_size / ch;
            let mut payload = vec![0u8; packet_size];
            for c in 0..ch {
                let n = io.read(&mut payload[c * per_ch..(c + 1) * per_ch])?;
                if n < per_ch {
                    return Err(Error::Eof);
                }
                if skip_ch > 0 {
                    io.skip(skip_ch as u64)?;
                }
            }
            let mut pkt = Packet::from_vec(payload);
            pkt.pos = pos;
            pkt.stream_index = 0;
            pkt.pts = (data_pos / ch as u64) as i64;
            pkt.dts = pkt.pts;
            pkt.duration = per_ch as i64;
            return Ok(pkt);
        }

        let to_read = (self.data_end - pos).min(ba as u64) as usize;
        let payload = io.get_packet(to_read)?;
        let mut pkt = Packet::from_vec(payload);
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.pts = (pos.saturating_sub(self.data_offset) / ch as u64) as i64;
        pkt.dts = pkt.pts;
        pkt.duration = (ba / ch) as i64;
        Ok(pkt)
    }
}

// ---------------------------------------------------------------------------
// DsfMuxer
// ---------------------------------------------------------------------------

pub struct DsfMuxer {
    channel_type: u32,
    bytes_per_channel: u64,
    padded: bool,
}

impl Default for DsfMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl DsfMuxer {
    pub fn new() -> Self {
        Self {
            channel_type: 0,
            bytes_per_channel: 0,
            padded: false,
        }
    }
}

impl Muxer for DsfMuxer {
    fn init(&mut self, streams: &[Stream]) -> Result<()> {
        if streams.len() != 1 || streams[0].codecpar.codec_type != MediaType::Audio {
            return Err(Error::InvalidArgument(
                "DSF files hold exactly one audio stream".into(),
            ));
        }
        let par = &streams[0].codecpar;
        if !matches!(
            par.codec_id,
            CodecId::DsdLsbfPlanar | CodecId::DsdMsbfPlanar
        ) {
            return Err(Error::InvalidArgument(
                "DSF supports only dsd_lsbf_planar and dsd_msbf_planar".into(),
            ));
        }
        if par.sample_rate <= 0 || par.sample_rate > i32::MAX / 8 {
            return Err(Error::InvalidArgument(format!(
                "DSF invalid sample rate {}",
                par.sample_rate
            )));
        }
        let ct = dsf_channel_type(&par.ch_layout);
        if ct == 0 {
            return Err(Error::InvalidArgument(
                "DSF unsupported channel layout".into(),
            ));
        }
        self.channel_type = ct;
        self.bytes_per_channel = 0;
        self.padded = false;
        Ok(())
    }

    fn write_header(&mut self, io: &mut IoContext, streams: &[Stream]) -> Result<()> {
        let par = &streams[0].codecpar;
        // DSD chunk (28 bytes)
        io.write_all(b"DSD ")?;
        io.write_all(&28u64.to_le_bytes())?;
        io.write_all(&0u64.to_le_bytes())?; // total file size (backpatched)
        io.write_all(&0u64.to_le_bytes())?; // metadata offset

        // fmt chunk (52 bytes)
        io.write_all(b"fmt ")?;
        io.write_all(&52u64.to_le_bytes())?;
        io.write_all(&1u32.to_le_bytes())?; // format version 1
        io.write_all(&0u32.to_le_bytes())?; // format id 0 (DSD raw)
        io.write_all(&self.channel_type.to_le_bytes())?;
        io.write_all(&(par.ch_layout.nb_channels as u32).to_le_bytes())?;
        io.write_all(&((par.sample_rate as u32) * 8).to_le_bytes())?;
        let bps = if par.codec_id == CodecId::DsdLsbfPlanar {
            1u32
        } else {
            8u32
        };
        io.write_all(&bps.to_le_bytes())?;
        io.write_all(&0u64.to_le_bytes())?; // sample count (backpatched)
        io.write_all(&(DSF_BLOCK_SIZE as u32).to_le_bytes())?;
        io.write_all(&0u32.to_le_bytes())?; // reserved

        // data chunk header (12 bytes)
        io.write_all(b"data")?;
        io.write_all(&0u64.to_le_bytes())?; // data chunk size (backpatched)
        Ok(())
    }

    fn write_packet(&mut self, io: &mut IoContext, streams: &[Stream], pkt: &Packet) -> Result<()> {
        let data = pkt.as_slice();
        if data.is_empty() {
            return Ok(());
        }
        let ch = streams[0].codecpar.ch_layout.nb_channels;
        let bpc = data.len() / ch;
        if !data.len().is_multiple_of(ch) || bpc > DSF_BLOCK_SIZE {
            return Err(Error::InvalidArgument(format!(
                "DSF packet of {} bytes is not a valid DSF block",
                data.len()
            )));
        }
        if self.padded {
            return Err(Error::InvalidArgument(
                "DSF only the last packet may hold a partial block".into(),
            ));
        }
        if bpc == DSF_BLOCK_SIZE {
            io.write_all(data)?;
        } else {
            let pad = vec![0u8; DSF_BLOCK_SIZE - bpc];
            for c in 0..ch {
                io.write_all(&data[c * bpc..(c + 1) * bpc])?;
                io.write_all(&pad)?;
            }
            self.padded = true;
        }
        self.bytes_per_channel += bpc as u64;
        Ok(())
    }

    fn write_trailer(&mut self, io: &mut IoContext, _streams: &[Stream]) -> Result<()> {
        io.flush()?;
        let data_end = io.tell();
        let file_size = data_end;

        let mut patch_u64 = |off: u64, val: u64| -> Result<()> {
            io.flush()?;
            io.seek(off)?;
            io.write_all(&val.to_le_bytes())?;
            io.flush()
        };
        patch_u64(DSF_TOTAL_SIZE_OFFSET, file_size)?;
        patch_u64(DSF_METADATA_OFFSET, 0)?;
        patch_u64(DSF_SAMPLE_COUNT_OFFSET, self.bytes_per_channel * 8)?;
        patch_u64(DSF_DATA_SIZE_OFFSET, data_end - DSF_DATA_CHUNK_OFFSET)?;
        io.seek(file_size)?;
        Ok(())
    }
}
