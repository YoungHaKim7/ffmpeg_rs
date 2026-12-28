//! Direct Stream Digital (DSD) decoders, encoders, and SIMD `dsd2pcm` — port
//! of `FFmpeg/libavcodec/dsddec.c`, `FFmpeg/libavcodec/dsdenc.c` (FFmpeg 9.1
//! `dsd_msbf` / `dsd_msbf_planar` / `dsd_lsbf_planar` encoders), and
//! `FFmpeg/libswresample/dsd2pcm.c` (96-tap symmetric FIR lowpass).
//!
//! Uses dual-architecture SIMD:
//! - `aarch64` NEON (`vrbitq_u8` 16-byte bit reversal + `float64x2_t` FIR sum)
//! - `x86_64` SSSE3 (`pshufb` 16-byte bit reversal) + SSE2 (`__m128d` FIR sum)

#![allow(clippy::needless_range_loop)]

use std::collections::VecDeque;
use std::sync::OnceLock;

use crate::{
    NOPTS,
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        traits::{AudioDecoder, AudioEncoder},
    },
    fferror::{Error, Result},
    util::{audio_frame::AudioFrame, samplefmt::SampleFormat},
};

// ---------------------------------------------------------------------------
// Constants & tables (libswresample/dsd2pcm.c)
// ---------------------------------------------------------------------------

const DSD_HTAPS: usize = 48;
const DSD_CTABLES: usize = DSD_HTAPS.div_ceil(8); // 6
const DSD_FIFOSIZE: usize = 16;
const DSD_FIFOMASK: usize = DSD_FIFOSIZE - 1;
pub const DSD_PLANAR_FRAME_SIZE: usize = 4096;

/// 2nd half (48 coeffs) of Sebastian Gesemann's 96-tap symmetric lowpass FIR.
#[allow(clippy::excessive_precision)]
const HTAPS: [f64; DSD_HTAPS] = [
    0.09950731974056658,
    0.09562845727714668,
    0.08819647126516944,
    0.07782552527068175,
    0.06534876523171299,
    0.05172629311427257,
    0.0379429484910187,
    0.02490921351762261,
    0.0133774746265897,
    0.003883043418804416,
    -0.003284703416210726,
    -0.008080250212687497,
    -0.01067241812471033,
    -0.01139427235000863,
    -0.0106813877974587,
    -0.009007905078766049,
    -0.006828859761015335,
    -0.004535184322001496,
    -0.002425035959059578,
    -0.0006922187080790708,
    0.0005700762133516592,
    0.001353838005269448,
    0.001713709169690937,
    0.001742046839472948,
    0.001545601648013235,
    0.001226696225277855,
    0.0008704322683580222,
    0.0005381636200535649,
    0.000266446345425276,
    7.002968738383528e-05,
    -5.279407053811266e-05,
    -0.0001140625650874684,
    -0.0001304796361231895,
    -0.0001189970287491285,
    -9.396247155265073e-05,
    -6.577634378272832e-05,
    -4.07492895872535e-05,
    -2.17407957554587e-05,
    -9.163058931391722e-06,
    -2.017460145032201e-06,
    1.249721855219005e-06,
    2.166655190537392e-06,
    1.930520892991082e-06,
    1.319400334374195e-06,
    7.410039764949091e-07,
    3.423230509967409e-07,
    1.244182214744588e-07,
    3.130441005359396e-08,
];

fn ctables() -> &'static [[f64; 256]; DSD_CTABLES] {
    static CT: OnceLock<Box<[[f64; 256]; DSD_CTABLES]>> = OnceLock::new();
    CT.get_or_init(|| {
        let mut ct = Box::new([[0.0f64; 256]; DSD_CTABLES]);
        for e in 0..256usize {
            let mut acc = [0.0f64; DSD_CTABLES];
            for m in 0..8usize {
                let sign = (((e >> (7 - m)) & 1) as i32 * 2 - 1) as f64;
                for t in 0..DSD_CTABLES {
                    acc[t] += sign * HTAPS[t * 8 + m];
                }
            }
            for t in 0..DSD_CTABLES {
                ct[DSD_CTABLES - 1 - t][e] = acc[t];
            }
        }
        ct
    })
}

/// `x86_64` SSSE3 16-byte parallel bit-reversal via two 16-entry nibble `pshufb` LUTs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn reverse_bits_ssse3(src: *const u8, dst: *mut u8, n: usize) -> usize {
    use std::arch::x86_64::*;
    // Bit-reversed 4-bit nibbles for low nibble (placed in high nibble) and
    // high nibble (placed in low nibble).
    let lut_lo = _mm_setr_epi8(
        0x00u8 as i8,
        0x80u8 as i8,
        0x40u8 as i8,
        0xC0u8 as i8,
        0x20u8 as i8,
        0xA0u8 as i8,
        0x60u8 as i8,
        0xE0u8 as i8,
        0x10u8 as i8,
        0x90u8 as i8,
        0x50u8 as i8,
        0xD0u8 as i8,
        0x30u8 as i8,
        0xB0u8 as i8,
        0x70u8 as i8,
        0xF0u8 as i8,
    );
    let lut_hi = _mm_setr_epi8(
        0x00, 0x08, 0x04, 0x0C, 0x02, 0x0A, 0x06, 0x0E, 0x01, 0x09, 0x05, 0x0D, 0x03, 0x0B, 0x07,
        0x0F,
    );
    let mask_lo = _mm_set1_epi8(0x0F);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = unsafe { _mm_loadu_si128(src.add(i).cast::<__m128i>()) };
        let lo = _mm_and_si128(v, mask_lo);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_lo);
        let rev = _mm_or_si128(_mm_shuffle_epi8(lut_lo, lo), _mm_shuffle_epi8(lut_hi, hi));
        unsafe { _mm_storeu_si128(dst.add(i).cast::<__m128i>(), rev) };
        i += 16;
    }
    i
}

/// SIMD-accelerated bytewise bit-reversal (`ff_reverse`) for LSBF <-> MSBF.
pub fn reverse_bits_slice(src: &[u8], dst: &mut [u8]) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON mandatory on aarch64; i + 16 <= n.
        unsafe {
            while i + 16 <= n {
                let v = vld1q_u8(src.as_ptr().add(i));
                vst1q_u8(dst.as_mut_ptr().add(i), vrbitq_u8(v));
                i += 16;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 runtime-checked; src/dst valid for n bytes.
            i = unsafe { reverse_bits_ssse3(src.as_ptr(), dst.as_mut_ptr(), n) };
        }
    }
    while i < n {
        dst[i] = src[i].reverse_bits();
        i += 1;
    }
}

/// Sum 6 pairs of `f64` lookup values using NEON (`float64x2_t`) or SSE2 (`__m128d`).
#[inline]
fn sum6_pairs_simd(a: [f64; 6], b: [f64; 6]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON mandatory on aarch64; arrays have length 6.
        unsafe {
            let a0 = vld1q_f64(a.as_ptr());
            let a1 = vld1q_f64(a.as_ptr().add(2));
            let a2 = vld1q_f64(a.as_ptr().add(4));
            let b0 = vld1q_f64(b.as_ptr());
            let b1 = vld1q_f64(b.as_ptr().add(2));
            let b2 = vld1q_f64(b.as_ptr().add(4));
            let s = vaddq_f64(
                vaddq_f64(vaddq_f64(a0, b0), vaddq_f64(a1, b1)),
                vaddq_f64(a2, b2),
            );
            return vgetq_lane_f64::<0>(s) + vgetq_lane_f64::<1>(s);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 mandatory on x86_64; arrays have length 6.
        unsafe {
            let a0 = _mm_loadu_pd(a.as_ptr());
            let a1 = _mm_loadu_pd(a.as_ptr().add(2));
            let a2 = _mm_loadu_pd(a.as_ptr().add(4));
            let b0 = _mm_loadu_pd(b.as_ptr());
            let b1 = _mm_loadu_pd(b.as_ptr().add(2));
            let b2 = _mm_loadu_pd(b.as_ptr().add(4));
            let s = _mm_add_pd(
                _mm_add_pd(_mm_add_pd(a0, b0), _mm_add_pd(a1, b1)),
                _mm_add_pd(a2, b2),
            );
            let mut out = [0.0f64; 2];
            _mm_storeu_pd(out.as_mut_ptr(), s);
            return out[0] + out[1];
        }
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0.0;
        for i in 0..6 {
            s += a[i] + b[i];
        }
        s
    }
}

/// Per-channel `DSDContext` (`libswresample/dsd2pcm.h`).
#[derive(Clone, Debug)]
pub struct Dsd2PcmChannel {
    buf: [u8; DSD_FIFOSIZE],
    pos: usize,
}

impl Default for Dsd2PcmChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl Dsd2PcmChannel {
    pub fn new() -> Self {
        let _ = ctables();
        Self {
            // FFmpeg audioconvert.c:180 initializes DSDContext.buf to 0x69 (DSD silence)
            buf: [0x69u8; DSD_FIFOSIZE],
            pos: 0,
        }
    }

    /// Reset FIR history back to `0x69` DSD silence (`swri_dsd2pcm_reset`).
    pub fn reset(&mut self) {
        self.buf = [0x69u8; DSD_FIFOSIZE];
        self.pos = 0;
    }

    /// `swri_dsd2pcm_translate` (`dsd2pcm.c:96`): convert `samples` MSB-first
    /// DSD bytes (with `src_stride` bytes between samples) to `f32` PCM
    /// (with `dst_stride` elements between outputs) at 1/8th the DSD bit rate.
    pub fn translate(
        &mut self,
        samples: usize,
        src: &[u8],
        src_stride: usize,
        dst: &mut [f32],
        dst_stride: usize,
    ) {
        let ct = ctables();
        let mut buf = self.buf;
        let mut pos = self.pos;
        let mut si = 0usize;
        let mut di = 0usize;

        for _ in 0..samples {
            buf[pos] = src[si];
            si += src_stride;

            let p_idx = pos.wrapping_sub(DSD_CTABLES) & DSD_FIFOMASK;
            buf[p_idx] = buf[p_idx].reverse_bits();

            let mut a_vals = [0.0f64; DSD_CTABLES];
            let mut b_vals = [0.0f64; DSD_CTABLES];
            for i in 0..DSD_CTABLES {
                let a = buf[pos.wrapping_sub(i) & DSD_FIFOMASK] as usize;
                let b = buf[pos.wrapping_sub(DSD_CTABLES * 2 - 1).wrapping_add(i) & DSD_FIFOMASK]
                    as usize;
                a_vals[i] = ct[i][a];
                b_vals[i] = ct[i][b];
            }
            dst[di] = sum6_pairs_simd(a_vals, b_vals) as f32;
            di += dst_stride;

            pos = (pos + 1) & DSD_FIFOMASK;
        }
        self.buf = buf;
        self.pos = pos;
    }
}

/// Repack DSD packet bytes (`dsd_lsbf`/`dsd_msbf`/`dsd_lsbf_planar`/`dsd_msbf_planar`)
/// into interleaved MSB-first DSD bytes (`AV_SAMPLE_FMT_DSD`).
pub fn repack_to_msbf_interleaved(
    codec_id: CodecId,
    channels: usize,
    src: &[u8],
    dst: &mut [u8],
) -> usize {
    let nb_samples = src.len() / channels;
    let total = nb_samples * channels;
    match codec_id {
        CodecId::DsdMsbf => {
            dst[..total].copy_from_slice(&src[..total]);
        }
        CodecId::DsdLsbf => {
            reverse_bits_slice(&src[..total], &mut dst[..total]);
        }
        CodecId::DsdMsbfPlanar => {
            for ch in 0..channels {
                let plane = &src[ch * nb_samples..(ch + 1) * nb_samples];
                for i in 0..nb_samples {
                    dst[i * channels + ch] = plane[i];
                }
            }
        }
        CodecId::DsdLsbfPlanar => {
            let mut rev = vec![0u8; nb_samples];
            for ch in 0..channels {
                let plane = &src[ch * nb_samples..(ch + 1) * nb_samples];
                reverse_bits_slice(plane, &mut rev);
                for i in 0..nb_samples {
                    dst[i * channels + ch] = rev[i];
                }
            }
        }
        _ => return 0,
    }
    nb_samples
}

/// Pack interleaved MSB-first DSD bytes into a codec packet (`dsdenc.c:pack`).
pub fn pack_from_msbf_interleaved(
    codec_id: CodecId,
    channels: usize,
    src: &[u8],
    dst: &mut [u8],
) -> usize {
    let nb_samples = src.len() / channels;
    let total = nb_samples * channels;
    match codec_id {
        CodecId::DsdMsbf => {
            dst[..total].copy_from_slice(&src[..total]);
        }
        CodecId::DsdLsbf => {
            reverse_bits_slice(&src[..total], &mut dst[..total]);
        }
        CodecId::DsdMsbfPlanar => {
            for ch in 0..channels {
                let plane = &mut dst[ch * nb_samples..(ch + 1) * nb_samples];
                for i in 0..nb_samples {
                    plane[i] = src[i * channels + ch];
                }
            }
        }
        CodecId::DsdLsbfPlanar => {
            let mut tmp = vec![0u8; nb_samples];
            for ch in 0..channels {
                for i in 0..nb_samples {
                    tmp[i] = src[i * channels + ch];
                }
                let plane = &mut dst[ch * nb_samples..(ch + 1) * nb_samples];
                reverse_bits_slice(&tmp, plane);
            }
        }
        _ => return 0,
    }
    total
}

// ---------------------------------------------------------------------------
// DsdDecoder (all 4 DSD codecs -> FLTP via SIMD dsd2pcm)
// ---------------------------------------------------------------------------

pub struct DsdDecoder {
    params: CodecParameters,
    ch_ctx: Vec<Dsd2PcmChannel>,
    scratch: Vec<u8>,
    out_queue: VecDeque<AudioFrame>,
    next_pts: i64,
    eof: bool,
}

impl Default for DsdDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DsdDecoder {
    pub fn new() -> Self {
        Self {
            params: CodecParameters::default(),
            ch_ctx: Vec::new(),
            scratch: Vec::new(),
            out_queue: VecDeque::new(),
            next_pts: 0,
            eof: false,
        }
    }
}

impl AudioDecoder for DsdDecoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if !params.codec_id.is_dsd() {
            return Err(Error::Unsupported(format!(
                "codec '{}' is not DSD",
                params.codec_id.name()
            )));
        }
        let ch = params.ch_layout.nb_channels;
        if ch == 0 {
            return Err(Error::InvalidData("DSD zero channels".into()));
        }
        self.params = params.clone();
        self.params.codec_type = MediaType::Audio;
        self.params.sample_fmt = SampleFormat::Fltp;
        self.ch_ctx = (0..ch).map(|_| Dsd2PcmChannel::new()).collect();
        self.out_queue.clear();
        self.next_pts = 0;
        self.eof = false;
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
        let data = pkt.as_slice();
        let ch = self.params.ch_layout.nb_channels;
        let nb_samples = data.len() / ch;
        if nb_samples == 0 {
            return Ok(());
        }
        self.scratch.resize(nb_samples * ch, 0);
        repack_to_msbf_interleaved(self.params.codec_id, ch, data, &mut self.scratch);

        let mut frame = AudioFrame::alloc(SampleFormat::Fltp, self.params.ch_layout, nb_samples)?;
        frame.sample_rate = self.params.sample_rate;
        let mut fbuf = vec![0.0f32; nb_samples];
        for c in 0..ch {
            self.ch_ctx[c].translate(nb_samples, &self.scratch[c..], ch, &mut fbuf, 1);
            let dst = frame.plane_mut(c);
            for (i, &s) in fbuf.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&s.to_ne_bytes());
            }
        }
        frame.pts = if pkt.pts != NOPTS {
            pkt.pts
        } else {
            let p = self.next_pts;
            self.next_pts += nb_samples as i64;
            p
        };
        self.out_queue.push_back(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AudioFrame> {
        if let Some(f) = self.out_queue.pop_front() {
            Ok(f)
        } else if self.eof {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }
}

// ---------------------------------------------------------------------------
// DsdEncoder (FFmpeg 9.1 dsd_msbf / dsd_msbf_planar / dsd_lsbf_planar)
// ---------------------------------------------------------------------------

/// DSD encoder (`FFmpeg/libavcodec/dsdenc.c` + 2nd-order noise-shaped
/// PCM→DSD modulator for float/PCM inputs).
pub struct DsdEncoder {
    params: CodecParameters,
    /// Per-channel 2nd-order sigma-delta integrator state `(err1, err2)` for PCM→DSD.
    sd_state: Vec<[f64; 2]>,
    /// Accumulator of interleaved MSB-first DSD bytes (flushed in 4096-byte planar
    /// blocks for `dsd_*_planar`, or directly for `dsd_msbf`).
    pending_msbf: Vec<u8>,
    out_queue: VecDeque<Packet>,
    next_pts: i64,
    eof: bool,
}

impl Default for DsdEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DsdEncoder {
    pub fn new() -> Self {
        Self {
            params: CodecParameters::default(),
            sd_state: Vec::new(),
            pending_msbf: Vec::new(),
            out_queue: VecDeque::new(),
            next_pts: 0,
            eof: false,
        }
    }

    /// Encode raw interleaved MSB-first DSD bytes (`AV_SAMPLE_FMT_DSD`) directly
    /// into packets, exact port of `FFmpeg/libavcodec/dsdenc.c`.
    pub fn send_raw_dsd_msbf(&mut self, msbf_interleaved: &[u8]) -> Result<()> {
        self.pending_msbf.extend_from_slice(msbf_interleaved);
        self.emit_packets(false)
    }

    fn emit_packets(&mut self, flush_all: bool) -> Result<()> {
        let ch = self.params.ch_layout.nb_channels;
        if ch == 0 {
            return Ok(());
        }
        let is_planar = matches!(
            self.params.codec_id,
            CodecId::DsdLsbfPlanar | CodecId::DsdMsbfPlanar
        );
        let chunk_samples = if is_planar {
            DSD_PLANAR_FRAME_SIZE
        } else {
            self.pending_msbf.len() / ch
        };
        if chunk_samples == 0 {
            return Ok(());
        }
        let chunk_bytes = chunk_samples * ch;

        while self.pending_msbf.len() >= chunk_bytes {
            let mut pkt_data = vec![0u8; chunk_bytes];
            pack_from_msbf_interleaved(
                self.params.codec_id,
                ch,
                &self.pending_msbf[..chunk_bytes],
                &mut pkt_data,
            );
            self.pending_msbf.drain(..chunk_bytes);
            let mut pkt = Packet::from_vec(pkt_data);
            pkt.pts = self.next_pts;
            pkt.dts = self.next_pts;
            pkt.duration = chunk_samples as i64;
            self.next_pts += chunk_samples as i64;
            self.out_queue.push_back(pkt);
            if !is_planar {
                break;
            }
        }

        if flush_all && !self.pending_msbf.is_empty() {
            let rem_samples = self.pending_msbf.len() / ch;
            if rem_samples > 0 {
                let rem_bytes = rem_samples * ch;
                let mut pkt_data = vec![0u8; rem_bytes];
                pack_from_msbf_interleaved(
                    self.params.codec_id,
                    ch,
                    &self.pending_msbf[..rem_bytes],
                    &mut pkt_data,
                );
                self.pending_msbf.clear();
                let mut pkt = Packet::from_vec(pkt_data);
                pkt.pts = self.next_pts;
                pkt.dts = self.next_pts;
                pkt.duration = rem_samples as i64;
                self.next_pts += rem_samples as i64;
                self.out_queue.push_back(pkt);
            }
        }
        Ok(())
    }
}

impl AudioEncoder for DsdEncoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if !matches!(
            params.codec_id,
            CodecId::DsdMsbf | CodecId::DsdMsbfPlanar | CodecId::DsdLsbfPlanar | CodecId::DsdLsbf
        ) {
            return Err(Error::Unsupported(format!(
                "codec '{}' is not a DSD encoder",
                params.codec_id.name()
            )));
        }
        let ch = params.ch_layout.nb_channels;
        if ch == 0 {
            return Err(Error::InvalidArgument(
                "DSD encoder needs >= 1 channel".into(),
            ));
        }
        self.params = params.clone();
        self.params.codec_type = MediaType::Audio;
        self.params.bits_per_coded_sample = 8;
        self.params.block_align = if matches!(
            params.codec_id,
            CodecId::DsdLsbfPlanar | CodecId::DsdMsbfPlanar
        ) {
            (ch * DSD_PLANAR_FRAME_SIZE) as i32
        } else {
            ch as i32
        };
        self.params.bit_rate = 8 * ch as i64 * params.sample_rate as i64;
        self.sd_state = vec![[0.0; 2]; ch];
        self.pending_msbf.clear();
        self.out_queue.clear();
        self.next_pts = 0;
        self.eof = false;
        Ok(())
    }

    /// Encode an `AudioFrame` (`Flt`, `Fltp`, `S16`, or `U8` raw DSD) into DSD packets.
    fn send_frame(&mut self, frame: Option<&AudioFrame>) -> Result<()> {
        let Some(frame) = frame else {
            self.emit_packets(true)?;
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }
        let ch = self.params.ch_layout.nb_channels;
        let n = frame.nb_samples;
        if frame.format == SampleFormat::U8 {
            // Treat U8 interleaved bytes as direct raw MSB-first DSD bytes
            self.pending_msbf
                .extend_from_slice(&frame.plane(0)[..n * ch]);
            return self.emit_packets(false);
        }

        // 2nd-order noise-shaped 1-bit sigma-delta modulator (8 bits per sample)
        let mut msbf = vec![0u8; n * ch];
        for s in 0..n {
            for c in 0..ch {
                let x: f64 = match frame.format {
                    SampleFormat::Flt => {
                        let off = (s * ch + c) * 4;
                        f32::from_ne_bytes(frame.plane(0)[off..off + 4].try_into().unwrap()) as f64
                    }
                    SampleFormat::Fltp => {
                        let off = s * 4;
                        f32::from_ne_bytes(frame.plane(c)[off..off + 4].try_into().unwrap()) as f64
                    }
                    SampleFormat::S16 => {
                        let off = (s * ch + c) * 2;
                        i16::from_le_bytes(frame.plane(0)[off..off + 2].try_into().unwrap()) as f64
                            / 32768.0
                    }
                    _ => {
                        return Err(Error::Unsupported(format!(
                            "DSD encoder unsupported input sample_fmt '{}'",
                            frame.format.name()
                        )));
                    }
                };
                // Keep within stable modulation depth (~0.5, standard SACD 50% mod)
                let xin = (x * 0.5).clamp(-0.5, 0.5);
                let st = &mut self.sd_state[c];
                let mut byte = 0u8;
                for bit in 0..8 {
                    let v = xin + 2.0 * st[0] - st[1];
                    let q = if v >= 0.0 { 1.0 } else { -1.0 };
                    let err = v - q;
                    st[1] = st[0];
                    st[0] = err.clamp(-4.0, 4.0);
                    if q > 0.0 {
                        byte |= 1 << (7 - bit);
                    }
                }
                msbf[s * ch + c] = byte;
            }
        }
        self.pending_msbf.extend_from_slice(&msbf);
        self.emit_packets(false)
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(p) = self.out_queue.pop_front() {
            Ok(p)
        } else if self.eof {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::channel_layout::ChannelLayout;

    #[test]
    fn dsd2pcm_simd_matches_scalar_reference() {
        let mut src = vec![0u8; 256];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        let mut ch = Dsd2PcmChannel::new();
        let mut out = vec![0.0f32; 256];
        ch.translate(256, &src, 1, &mut out, 1);

        // Exact scalar reference matching libswresample/dsd2pcm.c
        let ct = ctables();
        let mut buf = [0x69u8; DSD_FIFOSIZE];
        let mut pos = 0usize;
        for (idx, &byte) in src.iter().enumerate() {
            buf[pos] = byte;
            let p_idx = pos.wrapping_sub(DSD_CTABLES) & DSD_FIFOMASK;
            buf[p_idx] = buf[p_idx].reverse_bits();
            let mut sum = 0.0f64;
            for i in 0..DSD_CTABLES {
                let a = buf[pos.wrapping_sub(i) & DSD_FIFOMASK] as usize;
                let b = buf[pos.wrapping_sub(DSD_CTABLES * 2 - 1).wrapping_add(i) & DSD_FIFOMASK]
                    as usize;
                sum += ct[i][a] + ct[i][b];
            }
            assert_eq!(out[idx], sum as f32, "dsd2pcm mismatch at {idx}");
            pos = (pos + 1) & DSD_FIFOMASK;
        }
    }

    #[test]
    fn dsd_msbf_and_planar_pack_repack_round_trip() {
        let raw: Vec<u8> = (0..128u8).collect();
        for codec in [
            CodecId::DsdMsbf,
            CodecId::DsdLsbf,
            CodecId::DsdMsbfPlanar,
            CodecId::DsdLsbfPlanar,
        ] {
            let mut packed = vec![0u8; raw.len()];
            pack_from_msbf_interleaved(codec, 2, &raw, &mut packed);
            let mut unpacked = vec![0u8; raw.len()];
            repack_to_msbf_interleaved(codec, 2, &packed, &mut unpacked);
            assert_eq!(unpacked, raw, "round-trip failed for {}", codec.name());
        }

        // Test DsdEncoder for dsd_msbf
        let mut enc = DsdEncoder::new();
        let par = CodecParameters {
            codec_type: MediaType::Audio,
            codec_id: CodecId::DsdMsbf,
            sample_rate: 352800,
            ch_layout: ChannelLayout::STEREO,
            ..CodecParameters::default()
        };
        enc.init(&par).unwrap();
        enc.send_raw_dsd_msbf(&raw).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.as_slice(), raw.as_slice());
    }
}
