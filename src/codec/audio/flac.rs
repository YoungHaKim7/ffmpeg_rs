//! FLAC lossless audio decoder — port of `FFmpeg/libavcodec/flacdec.c` +
//! `flac_parser.c` + `flacdsp_template.c` with dual-arch SIMD (`aarch64` NEON
//! and `x86_64` SSE2/SSE4.1) for stereo decorrelation and LPC synthesis.
//!
//! Supports:
//! * 1–8 channels, independent + stereo Left-Side / Right-Side / Mid-Side
//! * 8, 12, 16, 20, 24 bit depths (`S16` for ≤16-bit, `S32` shifted for >16-bit,
//!   matching FFmpeg's `flacdec.c:allocate_buffers`)
//! * Constant, Verbatim, Fixed (orders 0–4), and LPC (orders 1–32) subframes
//! * Rice (4-bit param) and Rice2 (5-bit param) residual partitions + wasted bits
//! * CRC-8 frame header verification

use std::collections::VecDeque;

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        traits::AudioDecoder,
    },
    fferror::{Error, Result},
    util::{audio_frame::AudioFrame, channel_layout::ChannelLayout, cpu, samplefmt::SampleFormat},
};

#[cfg(target_arch = "aarch64")]
use crate::util::cpu::AV_CPU_FLAG_NEON;
#[cfg(target_arch = "x86_64")]
use crate::util::cpu::{AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSE4};

/// FLAC CRC-8 (polynomial `x^8 + x^2 + x^1 + 1`, `0x07`).
pub fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Parsed 34-byte FLAC `STREAMINFO` metadata block (`flac.c:ff_flac_parse_streaminfo`).
#[derive(Clone, Debug, Default)]
pub struct StreamInfo {
    pub min_blocksize: u16,
    pub max_blocksize: u16,
    pub min_framesize: u32,
    pub max_framesize: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub bps: u32,
    pub total_samples: u64,
}

impl StreamInfo {
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 34 {
            return Err(Error::InvalidData("FLAC STREAMINFO < 34 bytes".into()));
        }
        let min_blocksize = u16::from_be_bytes([data[0], data[1]]);
        let max_blocksize = u16::from_be_bytes([data[2], data[3]]);
        let min_framesize = ((data[4] as u32) << 16) | ((data[5] as u32) << 8) | data[6] as u32;
        let max_framesize = ((data[7] as u32) << 16) | ((data[8] as u32) << 8) | data[9] as u32;
        let sample_rate =
            ((data[10] as u32) << 12) | ((data[11] as u32) << 4) | ((data[12] as u32) >> 4);
        let channels = (((data[12] >> 1) & 7) as u32) + 1;
        let bps = ((((data[12] & 1) as u32) << 4) | ((data[13] >> 4) as u32)) + 1;
        let total_samples = (((data[13] & 0x0F) as u64) << 32)
            | ((data[14] as u64) << 24)
            | ((data[15] as u64) << 16)
            | ((data[16] as u64) << 8)
            | (data[17] as u64);
        Ok(Self {
            min_blocksize,
            max_blocksize,
            min_framesize,
            max_framesize,
            sample_rate,
            channels,
            bps,
            total_samples,
        })
    }
}

/// MSB-first bit reader for FLAC frames.
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits_left() < n as usize {
            return Err(Error::InvalidData("FLAC bitstream truncated".into()));
        }
        let mut val = 0u32;
        let mut rem = n;
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let take = rem.min(8 - bit_off as u32);
            let shift = 8 - bit_off as u32 - take;
            let mask = ((1u32 << take) - 1) as u8;
            let bits = (self.data[byte_idx] >> shift) & mask;
            val = (val << take) | bits as u32;
            self.bit_pos += take as usize;
            rem -= take;
        }
        Ok(val)
    }

    #[inline]
    fn read_signed(&mut self, n: u32) -> Result<i32> {
        let u = self.read_bits(n)?;
        if n == 0 || n >= 32 {
            return Ok(u as i32);
        }
        let shift = 32 - n;
        Ok(((u << shift) as i32) >> shift)
    }

    /// Count leading zero bits until the terminating `1` bit (unary code).
    #[inline]
    fn read_unary(&mut self) -> Result<u32> {
        let mut count = 0u32;
        let total_bits = self.data.len() * 8;
        while self.bit_pos < total_bits {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let b = self.data[byte_idx] << bit_off;
            if b != 0 {
                let lz = b.leading_zeros();
                self.bit_pos += lz as usize + 1;
                return Ok(count + lz);
            }
            let avail = 8 - bit_off;
            count += avail as u32;
            self.bit_pos += avail;
        }
        Err(Error::InvalidData("FLAC unary code truncated".into()))
    }

    fn read_utf8_u64(&mut self) -> Result<u64> {
        let first = self.read_bits(8)? as u8;
        if first & 0x80 == 0 {
            return Ok(first as u64);
        }
        let ones = (!first).leading_zeros() as usize;
        if !(2..=7).contains(&ones) {
            return Err(Error::InvalidData("invalid FLAC UTF-8 header".into()));
        }
        let mut val = (first & ((1u8 << (7 - ones)) - 1)) as u64;
        for _ in 1..ones {
            let cont = self.read_bits(8)? as u8;
            if cont & 0xC0 != 0x80 {
                return Err(Error::InvalidData("invalid FLAC UTF-8 continuation".into()));
            }
            val = (val << 6) | (cont & 0x3F) as u64;
        }
        Ok(val)
    }
}

#[derive(Clone, Copy, Debug)]
enum ChannelMode {
    Independent(usize),
    LeftSide,
    RightSide,
    MidSide,
}

impl ChannelMode {
    fn channels(self) -> usize {
        match self {
            ChannelMode::Independent(n) => n,
            ChannelMode::LeftSide | ChannelMode::RightSide | ChannelMode::MidSide => 2,
        }
    }
}

/// Decoded FLAC frame header (`FLACFrameInfo`).
#[derive(Clone, Debug)]
pub struct FrameHeader {
    pub blocksize: usize,
    pub sample_rate: u32,
    pub channels: usize,
    pub bps: u32,
    ch_mode: ChannelMode,
    pub header_bytes: usize,
}

/// Parse and CRC-8-verify a FLAC frame header at the start of `data`.
pub fn parse_frame_header(data: &[u8], info: Option<&StreamInfo>) -> Result<FrameHeader> {
    if data.len() < 6 {
        return Err(Error::InvalidData("FLAC frame too short".into()));
    }
    let sync = u16::from_be_bytes([data[0], data[1]]);
    if sync & 0xFFFE != 0xFFF8 {
        return Err(Error::InvalidData("FLAC frame sync lost".into()));
    }
    let mut br = BitReader::new(data);
    let _sync = br.read_bits(15)?;
    let _blocking_strategy = br.read_bits(1)?;
    let bs_code = br.read_bits(4)?;
    let sr_code = br.read_bits(4)?;
    let ch_code = br.read_bits(4)?;
    let bps_code = br.read_bits(3)?;
    let reserved = br.read_bits(1)?;
    if reserved != 0 {
        return Err(Error::InvalidData("FLAC reserved header bit set".into()));
    }
    let _frame_or_sample_num = br.read_utf8_u64()?;

    let blocksize = match bs_code {
        1 => 192,
        2..=5 => 576usize << (bs_code - 2),
        6 => br.read_bits(8)? as usize + 1,
        7 => br.read_bits(16)? as usize + 1,
        8..=15 => 256usize << (bs_code - 8),
        _ => return Err(Error::InvalidData("reserved FLAC blocksize".into())),
    };

    let sample_rate = match sr_code {
        0 => info.map(|s| s.sample_rate).unwrap_or(44100),
        1 => 88200,
        2 => 176400,
        3 => 192000,
        4 => 8000,
        5 => 16000,
        6 => 22050,
        7 => 24000,
        8 => 32000,
        9 => 44100,
        10 => 48000,
        11 => 96000,
        12 => br.read_bits(8)? * 1000,
        13 => br.read_bits(16)?,
        14 => br.read_bits(16)? * 10,
        _ => return Err(Error::InvalidData("invalid FLAC sample rate code".into())),
    };

    let ch_mode = match ch_code {
        0..=7 => ChannelMode::Independent(ch_code as usize + 1),
        8 => ChannelMode::LeftSide,
        9 => ChannelMode::RightSide,
        10 => ChannelMode::MidSide,
        _ => {
            return Err(Error::InvalidData(
                "reserved FLAC channel assignment".into(),
            ));
        }
    };

    let bps = match bps_code {
        0 => info.map(|s| s.bps).unwrap_or(16),
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        _ => return Err(Error::InvalidData("reserved FLAC sample size".into())),
    };

    let hdr_body_bytes = br.bit_pos / 8;
    let expected_crc = br.read_bits(8)? as u8;
    let actual_crc = flac_crc8(&data[..hdr_body_bytes]);
    if actual_crc != expected_crc {
        return Err(Error::InvalidData(format!(
            "FLAC header CRC-8 mismatch ({actual_crc:#04x} != {expected_crc:#04x})"
        )));
    }

    Ok(FrameHeader {
        blocksize,
        sample_rate,
        channels: ch_mode.channels(),
        bps,
        ch_mode,
        header_bytes: hdr_body_bytes + 1,
    })
}

/// `FLACContext` decoder implementing [`AudioDecoder`].
pub struct FlacDecoder {
    info: Option<StreamInfo>,
    sample_rate: u32,
    ch_layout: ChannelLayout,
    sample_fmt: SampleFormat,
    bps: u32,
    pending: VecDeque<AudioFrame>,
    eof: bool,
    pts_samples: i64,
}

impl Default for FlacDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FlacDecoder {
    pub fn new() -> Self {
        Self {
            info: None,
            sample_rate: 0,
            ch_layout: ChannelLayout::default(),
            sample_fmt: SampleFormat::S16,
            bps: 16,
            pending: VecDeque::new(),
            eof: false,
            pts_samples: 0,
        }
    }

    fn decode_frame(&mut self, data: &[u8], pkt_pts: i64) -> Result<AudioFrame> {
        let hdr = parse_frame_header(data, self.info.as_ref())?;
        let mut br = BitReader::new(data);
        br.bit_pos = hdr.header_bytes * 8;

        let n = hdr.blocksize;
        let ch_count = hdr.channels;
        let mut decoded: Vec<Vec<i32>> = vec![vec![0i32; n]; ch_count];

        for (ch, ch_buf) in decoded.iter_mut().enumerate() {
            let mut sub_bps = hdr.bps;
            match hdr.ch_mode {
                ChannelMode::LeftSide if ch == 1 => sub_bps += 1,
                ChannelMode::RightSide if ch == 0 => sub_bps += 1,
                ChannelMode::MidSide if ch == 1 => sub_bps += 1,
                _ => {}
            }
            decode_subframe(&mut br, ch_buf, sub_bps)?;
        }

        // Stereo decorrelation via dual-arch SIMD (NEON / SSE2)
        match hdr.ch_mode {
            ChannelMode::Independent(_) => {}
            ChannelMode::LeftSide => {
                let (left, right) = decoded.split_at_mut(1);
                decorrelate_ls_simd(&left[0], &mut right[0]);
            }
            ChannelMode::RightSide => {
                let (left, right) = decoded.split_at_mut(1);
                decorrelate_rs_simd(&mut left[0], &right[0]);
            }
            ChannelMode::MidSide => {
                let (left, right) = decoded.split_at_mut(1);
                decorrelate_ms_simd(&mut left[0], &mut right[0]);
            }
        }

        // Pack into interleaved S16 or S32 (matching FFmpeg's flacdec.c output)
        let out_fmt = if hdr.bps <= 16 {
            SampleFormat::S16
        } else {
            SampleFormat::S32
        };
        let layout = if self.ch_layout.nb_channels == ch_count {
            self.ch_layout
        } else {
            ChannelLayout::default_for(ch_count)
        };
        let mut frame = AudioFrame::alloc(out_fmt, layout, n)?;
        frame.sample_rate = hdr.sample_rate as i32;
        frame.pts = if pkt_pts != crate::NOPTS {
            pkt_pts
        } else {
            self.pts_samples
        };
        self.pts_samples += n as i64;

        let out = frame.plane_mut(0);
        if out_fmt == SampleFormat::S16 {
            let shift = 16 - hdr.bps;
            for i in 0..n {
                for (ch, ch_buf) in decoded.iter().enumerate() {
                    let s = (ch_buf[i] << shift) as i16;
                    let off = (i * ch_count + ch) * 2;
                    out[off..off + 2].copy_from_slice(&s.to_le_bytes());
                }
            }
        } else {
            let shift = 32 - hdr.bps;
            for i in 0..n {
                for (ch, ch_buf) in decoded.iter().enumerate() {
                    let s = ch_buf[i].wrapping_shl(shift);
                    let off = (i * ch_count + ch) * 4;
                    out[off..off + 4].copy_from_slice(&s.to_le_bytes());
                }
            }
        }

        Ok(frame)
    }
}

impl AudioDecoder for FlacDecoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.codec_id != CodecId::Flac {
            return Err(Error::Unsupported(format!(
                "codec '{}' is not FLAC",
                params.codec_id.name()
            )));
        }
        if params.extradata.len() >= 34 {
            let si = StreamInfo::parse(&params.extradata)?;
            self.sample_rate = si.sample_rate;
            self.bps = si.bps;
            self.ch_layout = if params.ch_layout.nb_channels > 0 {
                params.ch_layout
            } else {
                ChannelLayout::default_for(si.channels as usize)
            };
            self.info = Some(si);
        } else {
            self.sample_rate = params.sample_rate as u32;
            self.ch_layout = params.ch_layout;
            self.bps = 16;
        }
        self.sample_fmt = if self.bps <= 16 {
            SampleFormat::S16
        } else {
            SampleFormat::S32
        };
        self.pending.clear();
        self.eof = false;
        self.pts_samples = 0;
        let _ = MediaType::Audio;
        Ok(())
    }

    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        let Some(pkt) = pkt else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }
        if pkt.as_slice().is_empty() {
            return Ok(());
        }
        let frame = self.decode_frame(pkt.as_slice(), pkt.pts)?;
        self.pending.push_back(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AudioFrame> {
        if let Some(f) = self.pending.pop_front() {
            return Ok(f);
        }
        if self.eof {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }
}

fn decode_subframe(br: &mut BitReader<'_>, out: &mut [i32], mut bps: u32) -> Result<()> {
    let pad = br.read_bits(1)?;
    if pad != 0 {
        return Err(Error::InvalidData(
            "FLAC subframe padding bit non-zero".into(),
        ));
    }
    let kind = br.read_bits(6)?;
    let mut wasted = br.read_bits(1)?;
    if wasted != 0 {
        wasted = br.read_unary()? + 1;
        if wasted >= bps {
            return Err(Error::InvalidData("FLAC wasted_bps >= bps".into()));
        }
        bps -= wasted;
    }

    if kind == 0 {
        // CONSTANT
        let v = br.read_signed(bps)?;
        out.fill(v);
    } else if kind == 1 {
        // VERBATIM
        for s in out.iter_mut() {
            *s = br.read_signed(bps)?;
        }
    } else if (8..=12).contains(&kind) {
        // FIXED (order 0..=4)
        let order = (kind - 8) as usize;
        if order > out.len() {
            return Err(Error::InvalidData("FLAC fixed order > blocksize".into()));
        }
        for s in out.iter_mut().take(order) {
            *s = br.read_signed(bps)?;
        }
        decode_residuals(br, out, order)?;
        decode_fixed(out, order);
    } else if (32..=63).contains(&kind) {
        // LPC (order 1..=32)
        let order = (kind - 31) as usize;
        if order > out.len() {
            return Err(Error::InvalidData("FLAC LPC order > blocksize".into()));
        }
        for s in out.iter_mut().take(order) {
            *s = br.read_signed(bps)?;
        }
        let coeff_prec = br.read_bits(4)? + 1;
        if coeff_prec == 16 {
            return Err(Error::InvalidData("invalid FLAC LPC precision 16".into()));
        }
        let qlevel = br.read_signed(5)?;
        if qlevel < 0 {
            return Err(Error::InvalidData("negative FLAC LPC shift".into()));
        }
        let mut coeffs = [0i32; 32];
        for c in coeffs.iter_mut().take(order) {
            *c = br.read_signed(coeff_prec)?;
        }
        decode_residuals(br, out, order)?;
        lpc_decode_simd(out, &coeffs[..order], qlevel as u32, bps);
    } else {
        return Err(Error::InvalidData(format!(
            "reserved FLAC subframe type {kind}"
        )));
    }

    if wasted > 0 {
        for s in out.iter_mut() {
            *s = s.wrapping_shl(wasted);
        }
    }
    Ok(())
}

fn decode_residuals(br: &mut BitReader<'_>, out: &mut [i32], pred_order: usize) -> Result<()> {
    let method = br.read_bits(2)?;
    if method > 1 {
        return Err(Error::InvalidData(format!(
            "reserved FLAC residual coding method {method}"
        )));
    }
    let param_bits = if method == 0 { 4 } else { 5 };
    let escape_code = (1u32 << param_bits) - 1;
    let porder = br.read_bits(4)?;
    let nparts = 1usize << porder;
    let blocksize = out.len();
    if !blocksize.is_multiple_of(nparts) {
        return Err(Error::InvalidData(
            "FLAC partition count does not divide blocksize".into(),
        ));
    }
    let part_len = blocksize / nparts;
    if part_len < pred_order {
        return Err(Error::InvalidData(
            "FLAC partition smaller than pred_order".into(),
        ));
    }

    let mut idx = pred_order;
    for p in 0..nparts {
        let samples = if p == 0 {
            part_len - pred_order
        } else {
            part_len
        };
        let k = br.read_bits(param_bits)?;
        if k == escape_code {
            let raw_bits = br.read_bits(5)?;
            for _ in 0..samples {
                out[idx] = if raw_bits == 0 {
                    0
                } else {
                    br.read_signed(raw_bits)?
                };
                idx += 1;
            }
        } else {
            for _ in 0..samples {
                let q = br.read_unary()?;
                let r = br.read_bits(k)?;
                let u = (q << k) | r;
                // Zigzag unfold: 0 -> 0, 1 -> -1, 2 -> 1, 3 -> -2, ...
                out[idx] = ((u >> 1) as i32) ^ -((u & 1) as i32);
                idx += 1;
            }
        }
    }
    Ok(())
}

fn decode_fixed(out: &mut [i32], order: usize) {
    let n = out.len();
    match order {
        0 => {}
        1 => {
            for i in 1..n {
                out[i] = out[i].wrapping_add(out[i - 1]);
            }
        }
        2 => {
            for i in 2..n {
                out[i] = out[i].wrapping_add(out[i - 1].wrapping_mul(2).wrapping_sub(out[i - 2]));
            }
        }
        3 => {
            for i in 3..n {
                out[i] = out[i].wrapping_add(
                    out[i - 1]
                        .wrapping_mul(3)
                        .wrapping_sub(out[i - 2].wrapping_mul(3))
                        .wrapping_add(out[i - 3]),
                );
            }
        }
        4 => {
            for i in 4..n {
                out[i] = out[i].wrapping_add(
                    out[i - 1]
                        .wrapping_mul(4)
                        .wrapping_sub(out[i - 2].wrapping_mul(6))
                        .wrapping_add(out[i - 3].wrapping_mul(4))
                        .wrapping_sub(out[i - 4]),
                );
            }
        }
        _ => {}
    }
}

// ===========================================================================
// Dual-architecture SIMD FLAC DSP (LPC synthesis + stereo decorrelation)
// Porting FFmpeg/libavcodec/flacdsp_template.c, aarch64/flacdsp_neon.S,
// and x86/flacdsp.asm.
// ===========================================================================

/// Dual-arch SIMD LPC synthesis (`flac_lpc_16` / `flac_lpc_32`).
/// Uses 64-bit accumulation for exactness across all bit depths (8–24 bit).
pub fn lpc_decode_simd(out: &mut [i32], coeffs: &[i32], qlevel: u32, bps: u32) {
    let order = coeffs.len();
    let n = out.len();
    let flags = cpu::av_get_cpu_flags() as u32;

    // Reverse coefficients so `coeffs_rev[k] = coeffs[order - 1 - k]` aligns
    // contiguously with `out[i - order + k]` for unit-stride SIMD loads!
    let mut crev = [0i32; 32];
    for k in 0..order {
        crev[k] = coeffs[order - 1 - k];
    }

    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 && order >= 4 {
        unsafe { neon::lpc_decode(out, &crev[..order], qlevel, bps) };
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE4 != 0 && order >= 4 && bps <= 16 {
        unsafe { x86::lpc_decode_i32_sse41(out, &crev[..order], qlevel) };
        return;
    }

    let _ = (flags, bps);
    for i in order..n {
        let mut sum = 0i64;
        for k in 0..order {
            sum += out[i - order + k] as i64 * crev[k] as i64;
        }
        out[i] = out[i].wrapping_add((sum >> qlevel) as i32);
    }
}

/// Stereo Left-Side decorrelation: `right[i] = left[i] - side[i]`.
pub fn decorrelate_ls_simd(left: &[i32], right: &mut [i32]) {
    let n = left.len().min(right.len());
    let flags = cpu::av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::decorrelate_ls(left.as_ptr(), right.as_mut_ptr(), n) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE2 != 0 {
        unsafe { x86::decorrelate_ls_sse2(left.as_ptr(), right.as_mut_ptr(), n) };
        return;
    }
    let _ = flags;
    for i in 0..n {
        right[i] = left[i].wrapping_sub(right[i]);
    }
}

/// Stereo Right-Side decorrelation: `left[i] = side[i] + right[i]`.
pub fn decorrelate_rs_simd(left: &mut [i32], right: &[i32]) {
    let n = left.len().min(right.len());
    let flags = cpu::av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::decorrelate_rs(left.as_mut_ptr(), right.as_ptr(), n) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE2 != 0 {
        unsafe { x86::decorrelate_rs_sse2(left.as_mut_ptr(), right.as_ptr(), n) };
        return;
    }
    let _ = flags;
    for i in 0..n {
        left[i] = left[i].wrapping_add(right[i]);
    }
}

/// Stereo Mid-Side decorrelation (`flac_decorrelate_ms_c`).
pub fn decorrelate_ms_simd(left: &mut [i32], right: &mut [i32]) {
    let n = left.len().min(right.len());
    let flags = cpu::av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::decorrelate_ms(left.as_mut_ptr(), right.as_mut_ptr(), n) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE2 != 0 {
        unsafe { x86::decorrelate_ms_sse2(left.as_mut_ptr(), right.as_mut_ptr(), n) };
        return;
    }
    let _ = flags;
    for i in 0..n {
        let s = right[i];
        let m = left[i].wrapping_shl(1).wrapping_add(s & 1);
        left[i] = m.wrapping_add(s) >> 1;
        right[i] = m.wrapping_sub(s) >> 1;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn lpc_decode(out: &mut [i32], crev: &[i32], qlevel: u32, _bps: u32) {
        let order = crev.len();
        let n = out.len();
        let cptr = crev.as_ptr();
        let ptr = out.as_mut_ptr();
        for i in order..n {
            let base = unsafe { ptr.add(i - order) };
            let mut acc = vdupq_n_s64(0);
            let mut k = 0usize;
            while k + 4 <= order {
                let s = unsafe { vld1q_s32(base.add(k)) };
                let c = unsafe { vld1q_s32(cptr.add(k)) };
                acc = vmlal_s32(acc, vget_low_s32(s), vget_low_s32(c));
                acc = vmlal_high_s32(acc, s, c);
                k += 4;
            }
            let mut sum = vaddvq_s64(acc);
            while k < order {
                sum += unsafe { *base.add(k) as i64 * *cptr.add(k) as i64 };
                k += 1;
            }
            unsafe {
                *ptr.add(i) = (*ptr.add(i)).wrapping_add((sum >> qlevel) as i32);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn decorrelate_ls(left: *const i32, right: *mut i32, n: usize) {
        let mut i = 0;
        while i + 4 <= n {
            let l = unsafe { vld1q_s32(left.add(i)) };
            let s = unsafe { vld1q_s32(right.add(i)) };
            unsafe { vst1q_s32(right.add(i), vsubq_s32(l, s)) };
            i += 4;
        }
        while i < n {
            unsafe { *right.add(i) = (*left.add(i)).wrapping_sub(*right.add(i)) };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn decorrelate_rs(left: *mut i32, right: *const i32, n: usize) {
        let mut i = 0;
        while i + 4 <= n {
            let s = unsafe { vld1q_s32(left.add(i)) };
            let r = unsafe { vld1q_s32(right.add(i)) };
            unsafe { vst1q_s32(left.add(i), vaddq_s32(s, r)) };
            i += 4;
        }
        while i < n {
            unsafe { *left.add(i) = (*left.add(i)).wrapping_add(*right.add(i)) };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn decorrelate_ms(left: *mut i32, right: *mut i32, n: usize) {
        let one = vdupq_n_s32(1);
        let mut i = 0;
        while i + 4 <= n {
            let m0 = unsafe { vld1q_s32(left.add(i)) };
            let s = unsafe { vld1q_s32(right.add(i)) };
            let m = vaddq_s32(vshlq_n_s32::<1>(m0), vandq_s32(s, one));
            let l = vshrq_n_s32::<1>(vaddq_s32(m, s));
            let r = vshrq_n_s32::<1>(vsubq_s32(m, s));
            unsafe {
                vst1q_s32(left.add(i), l);
                vst1q_s32(right.add(i), r);
            }
            i += 4;
        }
        while i < n {
            unsafe {
                let s = *right.add(i);
                let m = (*left.add(i)).wrapping_shl(1).wrapping_add(s & 1);
                *left.add(i) = m.wrapping_add(s) >> 1;
                *right.add(i) = m.wrapping_sub(s) >> 1;
            }
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn lpc_decode_i32_sse41(out: &mut [i32], crev: &[i32], qlevel: u32) {
        let order = crev.len();
        let n = out.len();
        let cptr = crev.as_ptr();
        let ptr = out.as_mut_ptr();
        for i in order..n {
            let base = unsafe { ptr.add(i - order) };
            let mut acc = _mm_setzero_si128();
            let mut k = 0usize;
            while k + 4 <= order {
                let s = unsafe { _mm_loadu_si128(base.add(k).cast::<__m128i>()) };
                let c = unsafe { _mm_loadu_si128(cptr.add(k).cast::<__m128i>()) };
                acc = _mm_add_epi32(acc, _mm_mullo_epi32(s, c));
                k += 4;
            }
            let mut lanes = [0i32; 4];
            unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), acc) };
            let mut sum = lanes[0]
                .wrapping_add(lanes[1])
                .wrapping_add(lanes[2])
                .wrapping_add(lanes[3]);
            while k < order {
                sum = sum.wrapping_add(unsafe { (*base.add(k)).wrapping_mul(*cptr.add(k)) });
                k += 1;
            }
            unsafe {
                *ptr.add(i) = (*ptr.add(i)).wrapping_add(sum >> qlevel);
            }
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn decorrelate_ls_sse2(left: *const i32, right: *mut i32, n: usize) {
        let mut i = 0;
        while i + 4 <= n {
            let l = unsafe { _mm_loadu_si128(left.add(i).cast::<__m128i>()) };
            let s = unsafe { _mm_loadu_si128(right.add(i).cast::<__m128i>()) };
            unsafe { _mm_storeu_si128(right.add(i).cast::<__m128i>(), _mm_sub_epi32(l, s)) };
            i += 4;
        }
        while i < n {
            unsafe { *right.add(i) = (*left.add(i)).wrapping_sub(*right.add(i)) };
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn decorrelate_rs_sse2(left: *mut i32, right: *const i32, n: usize) {
        let mut i = 0;
        while i + 4 <= n {
            let s = unsafe { _mm_loadu_si128(left.add(i).cast::<__m128i>()) };
            let r = unsafe { _mm_loadu_si128(right.add(i).cast::<__m128i>()) };
            unsafe { _mm_storeu_si128(left.add(i).cast::<__m128i>(), _mm_add_epi32(s, r)) };
            i += 4;
        }
        while i < n {
            unsafe { *left.add(i) = (*left.add(i)).wrapping_add(*right.add(i)) };
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn decorrelate_ms_sse2(left: *mut i32, right: *mut i32, n: usize) {
        let one = _mm_set1_epi32(1);
        let mut i = 0;
        while i + 4 <= n {
            let m0 = unsafe { _mm_loadu_si128(left.add(i).cast::<__m128i>()) };
            let s = unsafe { _mm_loadu_si128(right.add(i).cast::<__m128i>()) };
            let m = _mm_add_epi32(_mm_slli_epi32(m0, 1), _mm_and_si128(s, one));
            let l = _mm_srai_epi32(_mm_add_epi32(m, s), 1);
            let r = _mm_srai_epi32(_mm_sub_epi32(m, s), 1);
            unsafe {
                _mm_storeu_si128(left.add(i).cast::<__m128i>(), l);
                _mm_storeu_si128(right.add(i).cast::<__m128i>(), r);
            }
            i += 4;
        }
        while i < n {
            unsafe {
                let s = *right.add(i);
                let m = (*left.add(i)).wrapping_shl(1).wrapping_add(s & 1);
                *left.add(i) = m.wrapping_add(s) >> 1;
                *right.add(i) = m.wrapping_sub(s) >> 1;
            }
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flac_simd_lpc_and_decorrelation_match_scalar() {
        let coeffs = [1024, -512, 256, -128, 64, -32, 16, -8];
        let mut a: Vec<i32> = (0..64).map(|i| ((i * 37) % 200) - 100).collect();
        let mut b = a.clone();
        lpc_decode_simd(&mut a, &coeffs, 10, 16);
        for i in coeffs.len()..b.len() {
            let mut sum = 0i64;
            for k in 0..coeffs.len() {
                sum += b[i - 1 - k] as i64 * coeffs[k] as i64;
            }
            b[i] = b[i].wrapping_add((sum >> 10) as i32);
        }
        assert_eq!(a, b);

        let mut l1 = vec![100, -50, 200, 17, -3, 999];
        let mut r1 = vec![11, -7, 4, 3, -9, 1];
        let mut l2 = l1.clone();
        let mut r2 = r1.clone();
        decorrelate_ms_simd(&mut l1, &mut r1);
        for i in 0..l2.len() {
            let s = r2[i];
            let m = (l2[i] << 1) + (s & 1);
            l2[i] = (m + s) >> 1;
            r2[i] = (m - s) >> 1;
        }
        assert_eq!(l1, l2);
        assert_eq!(r1, r2);
    }
}
