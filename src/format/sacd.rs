//! Super Audio CD (SACD) disc image demuxer — port of
//! `FFmpeg/libavformat/sacddec.c` (FFmpeg 9.1).
//!
//! Reads ISO-2048 and raw-2064 SACD disc images: locates `SACDMTOC` at LSN 510,
//! parses `TWOCHTOC` / `MULCHTOC` Area TOC + `SACDTRL2` track list, parses
//! Audio Sector `Audio_Header` / `Packet_Info` / `Frame_Info`, and assembles
//! 1/75 s plain-DSD (`FRAME_FORMAT_DSD_3_IN_14` / `FRAME_FORMAT_DSD_3_IN_16`)
//! Multiplexed Frames as `CodecId::DsdMsbf` packets at 352,800 Hz (DSD64 / 8).

use crate::{
    codec::{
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

const SECTOR_SIZE: usize = 2048;
const RAW_SECTOR_SIZE: usize = 2064;
const RAW_SECTOR_HEADER: usize = 12;
const MASTER_TOC_LSN: u64 = 510;

const FRAMES_PER_SECOND: i64 = 75;
const SAMPLE_RATE: i32 = 64 * 44100 / 8; // 352,800 bytes/s
const FRAME_SAMPLES: i64 = SAMPLE_RATE as i64 / FRAMES_PER_SECOND; // 4,704

const MAX_FRAME_SECTORS: usize = 16;
const MAX_PACKET_SIZE: usize = SECTOR_SIZE - 3;
const MAX_FRAME_SIZE: usize = MAX_FRAME_SECTORS * MAX_PACKET_SIZE;

const FRAME_FORMAT_DST: u8 = 0;
const FRAME_FORMAT_DSD_3_IN_14: u8 = 2;
const FRAME_FORMAT_DSD_3_IN_16: u8 = 3;
const DATA_TYPE_AUDIO: u16 = 2;

/// `sacd_probe` (`sacddec.c:133`): checks `"SACDMTOC"` at LSN 510 in either
/// 2048-byte or raw 2064-byte (+12) sector layout.
pub fn probe(buf: &[u8]) -> u32 {
    let offsets = [
        MASTER_TOC_LSN as usize * SECTOR_SIZE,
        MASTER_TOC_LSN as usize * RAW_SECTOR_SIZE + RAW_SECTOR_HEADER,
    ];
    for off in offsets {
        if buf.len() >= off + 8 && &buf[off..off + 8] == b"SACDMTOC" {
            return PROBE_SCORE_MAX;
        }
    }
    0
}

fn time_code(tc: &[u8]) -> Option<i32> {
    if tc[1] >= 60 || tc[2] >= FRAMES_PER_SECOND as u8 {
        return None;
    }
    Some((tc[0] as i32 * 60 + tc[1] as i32) * FRAMES_PER_SECOND as i32 + tc[2] as i32)
}

fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

pub struct SacdDemuxer {
    sector_size: usize,
    sector_offset: usize,
    frame_format: u8,
    start_lsn: u64,
    end_lsn: u64,
    nb_frames: i32,
    first_frame: i32,

    lsn: u64,
    frame_idx: i32,
    nb_packets: usize,
    packet_idx: usize,
    info_pos: usize,
    data_pos: usize,
    sector: [u8; SECTOR_SIZE],
    frame_buf: Vec<u8>,
}

impl Default for SacdDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl SacdDemuxer {
    pub fn new() -> Self {
        Self {
            sector_size: SECTOR_SIZE,
            sector_offset: 0,
            frame_format: 0,
            start_lsn: 0,
            end_lsn: 0,
            nb_frames: 0,
            first_frame: 0,
            lsn: 0,
            frame_idx: 0,
            nb_packets: 0,
            packet_idx: 0,
            info_pos: 0,
            data_pos: 0,
            sector: [0u8; SECTOR_SIZE],
            frame_buf: Vec::with_capacity(MAX_FRAME_SIZE),
        }
    }

    fn read_sector(&self, io: &mut IoContext, lsn: u64, dst: &mut [u8; SECTOR_SIZE]) -> Result<()> {
        let pos = lsn * self.sector_size as u64 + self.sector_offset as u64;
        io.seek(pos)?;
        let n = io.read(dst)?;
        if n < SECTOR_SIZE {
            return Err(Error::Eof);
        }
        Ok(())
    }

    fn read_audio_header(&mut self) -> Result<()> {
        let buf = &self.sector;
        let is_dst = self.frame_format == FRAME_FORMAT_DST;
        let nb_packets = (buf[0] >> 5) as usize;
        let mut nb_starts = ((buf[0] >> 2) & 7) as i32;
        let mut size = 1 + 2 * nb_packets + if is_dst { 4 } else { 3 } * (nb_starts as usize);
        if nb_packets == 0 || ((buf[0] & 1) != 0) != is_dst {
            return Err(Error::InvalidData(
                "SACD invalid audio sector header".into(),
            ));
        }
        self.info_pos = 1 + 2 * nb_packets;
        self.data_pos = size;
        for i in 0..nb_packets {
            let info = be16(&buf[1 + 2 * i..]);
            if (info & 0x7FF) == 0 {
                return Err(Error::InvalidData("SACD zero packet length".into()));
            }
            nb_starts -= (info >> 15) as i32;
            size += (info & 0x7FF) as usize;
        }
        if nb_starts != 0 || size > SECTOR_SIZE {
            return Err(Error::InvalidData("SACD sector size mismatch".into()));
        }
        self.nb_packets = nb_packets;
        self.packet_idx = 0;
        Ok(())
    }
}

impl Demuxer for SacdDemuxer {
    fn read_header(&mut self, io: &mut IoContext) -> Result<Stream> {
        let mut mtoc = [0u8; SECTOR_SIZE];
        self.sector_size = SECTOR_SIZE;
        self.sector_offset = 0;
        let mut ok =
            self.read_sector(io, MASTER_TOC_LSN, &mut mtoc).is_ok() && &mtoc[..8] == b"SACDMTOC";
        if !ok {
            self.sector_size = RAW_SECTOR_SIZE;
            self.sector_offset = RAW_SECTOR_HEADER;
            ok = self.read_sector(io, MASTER_TOC_LSN, &mut mtoc).is_ok()
                && &mtoc[..8] == b"SACDMTOC";
        }
        if !ok {
            return Err(Error::InvalidData("SACD missing SACDMTOC signature".into()));
        }

        // Prefer 2-channel stereo plain-DSD area (0x40 TWOCHTOC), fallback to multichannel (0x48 MULCHTOC)
        let candidates: [(u32, &[u8; 8]); 2] = [
            (be32(&mtoc[0x40..]), b"TWOCHTOC"),
            (be32(&mtoc[0x48..]), b"MULCHTOC"),
        ];

        for &(toc_lsn, sig) in &candidates {
            if toc_lsn == 0 {
                continue;
            }
            let mut atoc = [0u8; SECTOR_SIZE];
            if self.read_sector(io, toc_lsn as u64, &mut atoc).is_err() || &atoc[..8] != sig {
                continue;
            }
            if atoc[0x14] != 4 {
                return Err(Error::Unsupported(format!(
                    "SACD unsupported sampling frequency code {}",
                    atoc[0x14]
                )));
            }
            let frame_format = atoc[0x15] & 0xF;
            if frame_format == FRAME_FORMAT_DST {
                return Err(Error::Unsupported(
                    "SACD DST-compressed area is not ported (plain DSD supported)".into(),
                ));
            }
            if frame_format != FRAME_FORMAT_DSD_3_IN_14 && frame_format != FRAME_FORMAT_DSD_3_IN_16
            {
                return Err(Error::Unsupported(format!(
                    "SACD unsupported frame format {frame_format}"
                )));
            }
            let nb_channels = atoc[0x20] as usize;
            let ch_layout = match nb_channels {
                2 => ChannelLayout::STEREO,
                5 => ChannelLayout::default_for(5),
                6 => ChannelLayout::default_for(6),
                _ => return Err(Error::InvalidData("SACD invalid channel count".into())),
            };
            let nb_frames = time_code(&atoc[0x40..])
                .ok_or_else(|| Error::InvalidData("SACD invalid area play time".into()))?;
            let start_lsn = be32(&atoc[0x48..]) as u64;
            let end_lsn = be32(&atoc[0x4c..]) as u64;
            if start_lsn > end_lsn {
                return Err(Error::InvalidData("SACD start_lsn > end_lsn".into()));
            }

            let mut tracks = [0u8; SECTOR_SIZE];
            self.read_sector(io, toc_lsn as u64 + 2, &mut tracks)?;
            if &tracks[..8] != b"SACDTRL2" {
                return Err(Error::InvalidData("SACD missing SACDTRL2".into()));
            }
            let first_frame = time_code(&tracks[8..])
                .ok_or_else(|| Error::InvalidData("SACD invalid track 1 timecode".into()))?;
            if first_frame < 0 || first_frame >= nb_frames {
                return Err(Error::InvalidData("SACD first_frame out of range".into()));
            }

            self.frame_format = frame_format;
            self.start_lsn = start_lsn;
            self.end_lsn = end_lsn;
            self.nb_frames = nb_frames;
            self.first_frame = first_frame;
            self.frame_idx = first_frame;
            self.lsn = start_lsn
                + if frame_format == FRAME_FORMAT_DSD_3_IN_14 {
                    (first_frame as u64 / 3) * 14
                } else {
                    (first_frame as u64 / 3) * 16
                };
            self.nb_packets = 0;
            self.packet_idx = 0;

            let mut st = Stream::new_audio(0);
            st.codecpar = CodecParameters {
                codec_type: MediaType::Audio,
                codec_id: CodecId::DsdMsbf,
                sample_rate: SAMPLE_RATE,
                ch_layout,
                sample_fmt: SampleFormat::Fltp,
                block_align: nb_channels as i32,
                bit_rate: nb_channels as i64 * 8 * SAMPLE_RATE as i64,
                bits_per_coded_sample: 8,
                ..CodecParameters::default()
            };
            st.set_pts_info(1, SAMPLE_RATE as i64);
            st.start_time = 0;
            st.duration = (nb_frames - first_frame) as i64 * FRAME_SAMPLES;
            return Ok(st);
        }

        Err(Error::InvalidData(
            "SACD no playable DSD audio area found".into(),
        ))
    }

    fn read_packet(&mut self, io: &mut IoContext) -> Result<Packet> {
        if self.frame_idx >= self.nb_frames {
            return Err(Error::Eof);
        }
        self.frame_buf.clear();
        let mut collecting = false;
        let mut cur_frame = 0i32;
        let mut pkt_pos = 0u64;

        loop {
            if self.packet_idx == self.nb_packets {
                if self.lsn > self.end_lsn {
                    break;
                }
                let mut sec = [0u8; SECTOR_SIZE];
                self.read_sector(io, self.lsn, &mut sec)?;
                self.sector = sec;
                self.lsn += 1;
                if self.read_audio_header().is_err() {
                    collecting = false;
                    self.frame_buf.clear();
                    continue;
                }
            }

            let info = be16(&self.sector[1 + 2 * self.packet_idx..]);
            let length = (info & 0x7FF) as usize;
            if info & 0x8000 != 0 {
                if collecting && !self.frame_buf.is_empty() {
                    break;
                }
                cur_frame = time_code(&self.sector[self.info_pos..]).unwrap_or(-1);
                self.info_pos += if self.frame_format == FRAME_FORMAT_DST {
                    4
                } else {
                    3
                };
                self.frame_buf.clear();
                collecting = cur_frame >= self.frame_idx;
                if collecting {
                    pkt_pos = (self.lsn - 1) * self.sector_size as u64 + self.sector_offset as u64;
                }
            }

            if collecting && ((info >> 11) & 7) == DATA_TYPE_AUDIO {
                if self.frame_buf.len() + length > MAX_FRAME_SIZE {
                    collecting = false;
                    self.frame_buf.clear();
                } else {
                    self.frame_buf
                        .extend_from_slice(&self.sector[self.data_pos..self.data_pos + length]);
                }
            }

            self.data_pos += length;
            self.packet_idx += 1;
        }

        if !collecting || self.frame_buf.is_empty() {
            self.frame_idx = self.nb_frames;
            return Err(Error::Eof);
        }

        let mut pkt = Packet::from_vec(std::mem::take(&mut self.frame_buf));
        pkt.stream_index = 0;
        pkt.pos = pkt_pos;
        pkt.pts = (cur_frame - self.first_frame) as i64 * FRAME_SAMPLES;
        pkt.dts = pkt.pts;
        pkt.duration = FRAME_SAMPLES;
        self.frame_idx = cur_frame + 1;
        Ok(pkt)
    }
}
