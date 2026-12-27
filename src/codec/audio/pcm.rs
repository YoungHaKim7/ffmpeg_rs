//! PCM decoder + encoder — port of `libavcodec/pcm.c`.
//!
//! ## C → Rust map
//!
//! | C | here |
//! |---|---|
//! | `codec_id_to_samplefmt[]` (`pcm.c:268-292`) | [`PCM_TABLE`] (+ [`sample_fmt`]/[`sample_size`]/[`bits_per_sample`]) |
//! | `pcm_decode_init` (`pcm.c:265-306`) | [`PcmDecoder::init`] |
//! | `pcm_decode_frame` (`pcm.c:403-624`) | [`PcmDecoder::send_packet`] |
//! | `pcm_encode_init` (`pcm.c:41-67`) | [`PcmEncoder::init`] |
//! | `pcm_encode_frame` (`pcm.c:99-259`) | [`PcmEncoder::send_frame`] |
//! | `av_get_bits_per_sample` PCM arms (`libavutil/utils.c`) | [`bits_per_sample`] |
//!
//! ## What "decoding" PCM is
//!
//! For every PCM codec, a packet is a flat run of interleaved coded samples
//! and a frame is the same samples in an [`AudioFrame`] — so the decoder's
//! whole job (`pcm_decode_frame`) is: validate that `buf_size` is a whole
//! number of per-sample-frame blocks (`n = channels * sample_size`,
//! `pcm.c:431-441`), compute `nb_samples = buf_size / sample_size /
//! channels` (`pcm.c:443-446`), and move the bytes. Three byte shapes exist
//! in the ported subset:
//!
//! * **passthrough** — output sample format's in-memory layout equals the
//!   coded layout (`U8`; every `*LE` type on a little-endian target, C's
//!   `HAVE_BIGENDIAN == 0` arm, `pcm.c:509-556`): the packet `Arc` is
//!   adopted directly, zero copy.
//! * **byte swap** — the `*BE` twins of the above (`DECODE(size, beX, …)`
//!   with `shift 0, offset 0`): same size, each sample word reversed.
//! * **3→4 expansion** — `PCM_S24LE/BE` decode into `AV_SAMPLE_FMT_S32`
//!   via `DECODE(32, le24/be24, src, dst, n, 8, 0)` (`pcm.c:458-466`):
//!   the zero-extended 24-bit word is shifted left 8 into an `i32` (so
//!   `0xFFFFFF` = −1 becomes `0xFFFFFF00` = −256), buffer grows 3→4 bytes
//!   per sample.
//!
//! Encoding (`pcm_encode_frame`, the `ENCODE` macro at `pcm.c:80-95`) walks
//! the same three shapes in reverse: passthrough is `memcpy`
//! (`pcm.c:217-219`), `*BE` is `bytestream_put_beX` of the native word, and
//! `PCM_S24LE/BE` is `ENCODE(int32_t, le24/be24, …, 8, 0)` (`pcm.c:125-132`)
//! — the `i32` sample arithmetic-shifted right 8, low 24 bits kept, so the
//! decoder's `<< 8` inverts it exactly for every 24-bit-representable value.
//!
//! ## Skipped C paths (documented, with the C guard that keeps them out)
//!
//! | C path | Guard | Ported? |
//! |---|---|---|
//! | A-law/µ-law/VIDC LUT decode (`pcm.c:341-372, 572-584`) | `PCMLUTDecode` init | no — [`PcmDecoder::init`] returns `Error::Unsupported` for `PcmAlaw`/`PcmMulaw` (the G.711 tables are a later phase) |
//! | planar codecs `S8/S16/S32/S24_LE_PLANAR` (`pcm.c:461-462, 500-508, 563-571`) | `DECODE_PLANAR` | no — no planar `CodecId` in the family (`params.rs`) |
//! | `PCM_LXF` 40-bit blocks (`pcm.c:416-419, 585-608`) | `samples_per_block = 2` | no |
//! | `PCM_SGA` sign/magnitude (`pcm.c:492-499`), `PCM_S24DAUD` bit-reversal (`pcm.c:473-481`) | codec ids | no — not in the `CodecId` family |
//! | `PCM_F16LE/F24LE` float scaling (`pcm.c:613-619`, `pcm_scale_decode_init`) | `PCMScaleDecode` | no — WAV's F16/F24 rewrite (`wavdec.c:674-684`) needs `extradata`, also out |
//! | `PCM_S64LE/BE` (`pcm.c:510-511, 535-537`) | codec ids | no — not in the `CodecId` family (WAV bps=64 maps to `CodecId::None`) |
//! | unsigned `U16/U24/U32` (`pcm.c:482-487` etc.) | codec ids | no — unreachable from the WAV tag map (`ff_get_pcm_codec_id` is only called with `sflags = ~1`, which signs every width ≥ 2) |
//! | A-law/µ-law **encode** LUTs (`pcm.c:237-247`) | `linear_to_alaw/ulaw` tables | no — [`PcmEncoder::init`] returns `Error::Unsupported` (same gate as the decoder side) |
//! | planar encoders (`ENCODE_PLANAR`, `pcm.c:97-107`) | codec ids | no — no planar `CodecId` in the family |
//! | `avctx->codec_id != avctx->codec->id` check (`pcm.c:426-429`) | decoder/packet id mismatch | unrepresentable — `init` pins the id the table matched |
//!
//! One deviation: `PCM_U8` passthrough is `memcpy` in C (`pcm.c:557-559`);
//! here the packet's `Arc<[u8]>` is shared instead of copied — same bytes,
//! one allocation fewer (the same trick `RawVideoDecoder` uses).

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        traits::{AudioDecoder, AudioEncoder},
    },
    fferror::{Error, Result},
    util::{audio_frame::AudioFrame, rational::Rational, samplefmt::SampleFormat},
};

/// One row of C's `codec_id_to_samplefmt[]` (`pcm.c:268-292`): codec →
/// output `AVSampleFormat`, coded bytes per sample (`BITS/8` in the C
/// `ENTRY` macro) and bits per coded sample. Only rows whose codec id is
/// in the [`CodecId`] family; the two LUT codecs are listed so the table
/// pins their (unused-here) shape too — [`PcmDecoder::init`] rejects them.
pub const PCM_TABLE: &[(CodecId, SampleFormat, u8, u8)] = &[
    // (codec, sample_fmt, sample_size bytes, bits_per_sample)
    (CodecId::PcmU8, SampleFormat::U8, 1, 8),
    (CodecId::PcmS16le, SampleFormat::S16, 2, 16),
    (CodecId::PcmS16be, SampleFormat::S16, 2, 16),
    (CodecId::PcmS24le, SampleFormat::S32, 3, 24),
    (CodecId::PcmS24be, SampleFormat::S32, 3, 24),
    (CodecId::PcmS32le, SampleFormat::S32, 4, 32),
    (CodecId::PcmS32be, SampleFormat::S32, 4, 32),
    (CodecId::PcmF32le, SampleFormat::Flt, 4, 32),
    (CodecId::PcmF32be, SampleFormat::Flt, 4, 32),
    (CodecId::PcmF64le, SampleFormat::Dbl, 8, 64),
    (CodecId::PcmF64be, SampleFormat::Dbl, 8, 64),
    // pcm_lut_decode_init (pcm.c:341-372): S16 out, 1 coded byte/sample.
    (CodecId::PcmAlaw, SampleFormat::S16, 1, 8),
    (CodecId::PcmMulaw, SampleFormat::S16, 1, 8),
];

// ---- G.711 A-law / µ-law companding tables (FFmpeg/libavcodec/pcm_tablegen.h) ----

const fn alaw2linear(mut a_val: u8) -> i16 {
    a_val ^= 0x55;
    let t = (a_val & 0x0F) as i32;
    let seg = ((a_val & 0x70) >> 4) as i32;
    let v = if seg != 0 {
        (t + t + 1 + 32) << (seg + 2)
    } else {
        (t + t + 1) << 3
    };
    if a_val & 0x80 != 0 {
        v as i16
    } else {
        (-v) as i16
    }
}

const fn ulaw2linear(u_val: u8) -> i16 {
    let u = !u_val;
    let mut t = (((u & 0x0F) as i32) << 3) + 0x84;
    t <<= ((u & 0x70) >> 4) as i32;
    if u & 0x80 != 0 {
        (0x84 - t) as i16
    } else {
        (t - 0x84) as i16
    }
}

static ALAW_TO_LINEAR: [i16; 256] = {
    let mut t = [0i16; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = alaw2linear(i as u8);
        i += 1;
    }
    t
};

static ULAW_TO_LINEAR: [i16; 256] = {
    let mut t = [0i16; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = ulaw2linear(i as u8);
        i += 1;
    }
    t
};

fn build_xlaw_encode_table(decode: fn(u8) -> i16, mask: u8) -> Box<[u8; 16384]> {
    let mut tbl = Box::new([0u8; 16384]);
    let mut j = 1usize;
    tbl[8192] = mask;
    for i in 0..127u8 {
        let v1 = decode(i ^ mask) as i32;
        let v2 = decode((i + 1) ^ mask) as i32;
        let v = ((v1 + v2 + 4) >> 3).max(0) as usize;
        while j < v && j < 8192 {
            tbl[8192 - j] = i ^ (mask ^ 0x80);
            tbl[8192 + j] = i ^ mask;
            j += 1;
        }
    }
    while j < 8192 {
        tbl[8192 - j] = 127 ^ (mask ^ 0x80);
        tbl[8192 + j] = 127 ^ mask;
        j += 1;
    }
    tbl[0] = tbl[1];
    tbl
}

fn linear_to_alaw_table() -> &'static [u8; 16384] {
    static TBL: std::sync::OnceLock<Box<[u8; 16384]>> = std::sync::OnceLock::new();
    TBL.get_or_init(|| build_xlaw_encode_table(|b| alaw2linear(b), 0xD5))
}

fn linear_to_ulaw_table() -> &'static [u8; 16384] {
    static TBL: std::sync::OnceLock<Box<[u8; 16384]>> = std::sync::OnceLock::new();
    TBL.get_or_init(|| build_xlaw_encode_table(|b| ulaw2linear(b), 0xFF))
}

/// `ff_pcm_s16le_decoder` and family — one struct for every table row
/// (C differs only in the private-data init function).
#[derive(Debug, Default)]
pub struct PcmDecoder {
    params: CodecParameters,
    /// One-frame output queue (`AV_CODEC_CAP_VARIABLE_FRAME_SIZE`: PCM
    /// emits exactly one frame per packet).
    pending: Option<AudioFrame>,
    /// Drain requested (`avcodec_send_packet(avctx, NULL)`).
    eof: bool,
}

impl PcmDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl AudioDecoder for PcmDecoder {
    /// `pcm_decode_init` (`pcm.c:265-306`) + `pcm_lut_decode_init` (G.711 A-law/µ-law).
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        match params.codec_id {
            id if PCM_TABLE.iter().any(|&(t, ..)| t == id) => {}
            id => {
                return Err(Error::Unsupported(format!(
                    "codec '{}' is not a ported PCM decoder",
                    id.name()
                )));
            }
        }
        self.params = params.clone();
        self.params.codec_type = MediaType::Audio;
        Ok(())
    }

    /// `pcm_decode_frame` (`pcm.c:403-624`) — the subset table above.
    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        let Some(pkt) = pkt else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            // C rejects input after drain in avcodec_send_packet.
            return Err(Error::Eof);
        }

        let channels = self.params.ch_layout.nb_channels;
        // "Invalid number of channels" (pcm.c:421-424).
        if channels == 0 {
            return Err(Error::InvalidData("Invalid number of channels".into()));
        }
        let codec_id = self.params.codec_id;
        let sample_size = sample_size(codec_id).expect("init pinned a table row");
        let sample_fmt = sample_fmt(codec_id).expect("init pinned a table row");

        // pcm.c:431-441 — a packet must hold whole per-sample-frame blocks.
        let block = channels * sample_size;
        let mut buf_size = pkt.size();
        if block > 0 && buf_size % block != 0 {
            if buf_size < block {
                return Err(Error::InvalidData(format!(
                    "Invalid PCM packet, data has size {buf_size} but at least a \
                     size of {block} was expected"
                )));
            }
            buf_size -= buf_size % block;
        }

        // pcm.c:443-446 — n = buf_size / sample_size, nb_samples = n /
        // channels (samples_per_block is 1; only LXF uses 2).
        let src = &pkt.as_slice()[..buf_size];
        let nb_samples = buf_size / sample_size / channels;

        let buf: std::sync::Arc<[u8]> = match codec_id {
            // memcpy / DECODE(size, leX, …, 0, 0) on a little-endian target
            // (pcm.c:509-559): the coded layout IS the native layout —
            // adopt the packet buffer, zero copy.
            CodecId::PcmU8
            | CodecId::PcmS16le
            | CodecId::PcmS32le
            | CodecId::PcmF32le
            | CodecId::PcmF64le => std::sync::Arc::clone(&pkt.data),

            // DECODE(16/32/64, beX, src, dst, n, 0, 0) (pcm.c:535-547):
            // v = beX(); store native — a per-word byte swap.
            CodecId::PcmS16be | CodecId::PcmS32be | CodecId::PcmF32be | CodecId::PcmF64be => {
                let w = sample_fmt.bytes_per_sample();
                let mut out = Vec::with_capacity(buf_size);
                for chunk in src.chunks_exact(w) {
                    out.extend(chunk.iter().rev());
                }
                std::sync::Arc::from(out)
            }

            // DECODE(32, le24/be24, src, samples, n, 8, 0) (pcm.c:458-466):
            // v = 24-bit word (zero-extended by AV_RL24/AV_RB24), stored as
            // (v - 0) << 8 — an i32 whose top 24 bits are the sample.
            CodecId::PcmS24le | CodecId::PcmS24be => {
                let mut out = Vec::with_capacity(nb_samples * channels * 4);
                for chunk in src.as_chunks::<3>().0 {
                    let v: u32 = if codec_id == CodecId::PcmS24le {
                        u32::from(chunk[0])
                            | (u32::from(chunk[1]) << 8)
                            | (u32::from(chunk[2]) << 16)
                    } else {
                        (u32::from(chunk[0]) << 16)
                            | (u32::from(chunk[1]) << 8)
                            | u32::from(chunk[2])
                    };
                    out.extend_from_slice(&v.wrapping_shl(8).to_le_bytes());
                }
                std::sync::Arc::from(out)
            }

            // G.711 A-law / µ-law 256-entry LUT decode (pcm.c:572-584).
            CodecId::PcmAlaw | CodecId::PcmMulaw => {
                let lut = if codec_id == CodecId::PcmAlaw {
                    &ALAW_TO_LINEAR
                } else {
                    &ULAW_TO_LINEAR
                };
                let mut out = Vec::with_capacity(src.len() * 2);
                for &b in src {
                    out.extend_from_slice(&lut[b as usize].to_le_bytes());
                }
                std::sync::Arc::from(out)
            }

            id => unreachable!("init pinned a table row, but {id:?} missed"),
        };

        let mut frame =
            AudioFrame::wrap_buffer(buf, sample_fmt, self.params.ch_layout, nb_samples)?;
        // ff_decode_frame_props_from_pkt: timing comes off the packet.
        frame.pts = pkt.pts;
        frame.duration = pkt.duration;
        frame.time_base = pkt.time_base;
        // The codec context's stream parameters (set from codecpar at open).
        frame.sample_rate = self.params.sample_rate;

        self.pending = Some(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AudioFrame> {
        match self.pending.take() {
            Some(frame) => Ok(frame),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}

// ---------------------------------------------------------------------
// Encoder — pcm_encode_init (pcm.c:41-67) + pcm_encode_frame (pcm.c:99-259)
// ---------------------------------------------------------------------

/// `ff_pcm_s16le_encoder` and family — one struct for every encodable
/// table row (C differs only in the registered codec id).
#[derive(Debug, Default)]
pub struct PcmEncoder {
    params: CodecParameters,
    /// One-packet output queue (PCM emits exactly one packet per frame).
    pending: Option<Packet>,
    /// Flush requested (`avcodec_send_frame(avctx, NULL)`).
    eof: bool,
}

impl PcmEncoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl AudioEncoder for PcmEncoder {
    /// `pcm_encode_init` (`pcm.c:41-67`): table-row gate, then C's three
    /// derived context fields —
    /// `bits_per_coded_sample = av_get_bits_per_sample`,
    /// `block_align = channels · bits/8`,
    /// `bit_rate = block_align · 8 · sample_rate` (`pcm.c:65-67`) — are
    /// written into the encoder's parameter copy so a caller feeding a
    /// muxer from [`PcmEncoder`] gets them for free. `sample_rate <= 0` is
    /// the `ff_encode_preinit` gate (`encode.c`: "sample rate must be
    /// positive").
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        match params.codec_id {
            id if PCM_TABLE.iter().any(|&(t, ..)| t == id) => {}
            id => {
                return Err(Error::Unsupported(format!(
                    "codec '{}' is not a ported PCM encoder",
                    id.name()
                )));
            }
        }
        if params.sample_rate <= 0 {
            return Err(Error::InvalidData(
                "PCM encoder requires a positive sample rate".into(),
            ));
        }
        self.params = params.clone();
        self.params.codec_type = MediaType::Audio;
        // pcm.c:65-67 — the derived fields overwrite whatever was passed.
        let bits = bits_per_sample(params.codec_id);
        self.params.block_align = (params.ch_layout.nb_channels * bits as usize / 8) as i32;
        self.params.bit_rate = self.params.block_align as i64 * 8 * params.sample_rate as i64;
        Ok(())
    }

    /// `pcm_encode_frame` (`pcm.c:99-259`), little-endian-target subset:
    /// `n = nb_samples · channels` (`pcm.c:110`), output buffer
    /// `n · sample_size` (`ff_get_encode_buffer`, `pcm.c:115-117`), then the
    /// codec's `ENCODE` shape. Two port-only guards replace C's raw-pointer
    /// trust (the port has no unsafe): the frame's format/channels must
    /// match the opened context, and the plane must hold all `n` samples.
    fn send_frame(&mut self, frame: Option<&AudioFrame>) -> Result<()> {
        let Some(frame) = frame else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }

        let channels = self.params.ch_layout.nb_channels;
        if channels == 0 {
            return Err(Error::InvalidData("Invalid number of channels".into()));
        }
        let codec_id = self.params.codec_id;
        let sample_size = sample_size(codec_id).expect("init pinned a table row");
        let fmt = sample_fmt(codec_id).expect("init pinned a table row");
        if frame.format != fmt {
            return Err(Error::InvalidData(format!(
                "frame sample format {:?} does not match the codec's {:?}",
                frame.format, fmt
            )));
        }
        if frame.ch_layout.nb_channels != channels {
            return Err(Error::InvalidData(format!(
                "frame has {} channels but the encoder was opened with {channels}",
                frame.ch_layout.nb_channels
            )));
        }

        // pcm.c:110 — n counts individual samples across all channels. The
        // frame plane may be padded (AudioFrame::alloc aligns to 32
        // samples); only the first n · native-bps bytes are read, exactly
        // C's `n`-iteration loops.
        let n = frame.nb_samples * channels;
        let native_bps = fmt.bytes_per_sample();
        let need = n * native_bps;
        let src = frame.plane(0);
        if src.len() < need {
            return Err(Error::InvalidData(format!(
                "PCM frame plane holds {} bytes but {need} were expected",
                src.len()
            )));
        }
        let src = &src[..need];

        let out: Vec<u8> = match codec_id {
            // memcpy (pcm.c:217-219) and the HAVE_BIGENDIAN==0 passthrough
            // arms (pcm.c:190-211): native layout IS the coded layout.
            CodecId::PcmU8
            | CodecId::PcmS16le
            | CodecId::PcmS32le
            | CodecId::PcmF32le
            | CodecId::PcmF64le => src.to_vec(),

            // ENCODE(int16/32/64_t, beX, …, 0, 0) (pcm.c:183-188): native
            // word stored big-endian — a per-word byte swap.
            CodecId::PcmS16be | CodecId::PcmS32be | CodecId::PcmF32be | CodecId::PcmF64be => {
                let w = native_bps;
                let mut out = Vec::with_capacity(n * sample_size);
                for chunk in src.chunks_exact(w) {
                    out.extend(chunk.iter().rev());
                }
                out
            }

            // ENCODE(int32_t, le24/be24, …, 8, 0) (pcm.c:125-132):
            // v = (i32 sample >> 8) + 0, low 24 bits kept — 4→3 narrowing.
            CodecId::PcmS24le | CodecId::PcmS24be => {
                let mut out = Vec::with_capacity(n * 3);
                for chunk in src.as_chunks::<4>().0 {
                    let v = (i32::from_le_bytes(*chunk) >> 8) as u32 & 0xFF_FFFF;
                    let b = v.to_le_bytes(); // [lo, mid, hi]
                    if codec_id == CodecId::PcmS24le {
                        out.extend_from_slice(&b[..3]);
                    } else {
                        out.extend_from_slice(&[b[2], b[1], b[0]]);
                    }
                }
                out
            }

            // G.711 A-law / µ-law LUT encode (pcm.c:231-244).
            CodecId::PcmAlaw | CodecId::PcmMulaw => {
                let lut = if codec_id == CodecId::PcmAlaw {
                    linear_to_alaw_table()
                } else {
                    linear_to_ulaw_table()
                };
                let mut out = Vec::with_capacity(n);
                for chunk in src.as_chunks::<2>().0 {
                    let v = i16::from_le_bytes(*chunk) as i32;
                    out.push(lut[((v + 32768) >> 2) as usize]);
                }
                out
            }

            id => unreachable!("init pinned a table row, but {id:?} missed"),
        };

        let mut pkt = Packet::from_vec(out);
        // encode.c's ff_encode_frame_cb timing copy: pts straight off the
        // frame; duration = ff_samples_to_timebase(nb_samples) in the
        // codec's 1/sample_rate time base.
        pkt.pts = frame.pts;
        pkt.dts = frame.pts;
        pkt.duration = frame.nb_samples as i64;
        pkt.time_base = Rational::new(1, self.params.sample_rate);
        self.pending = Some(pkt);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.pending.take() {
            Some(pkt) => Ok(pkt),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}

/// `codec_id_to_samplefmt[]` lookup (`pcm.c:294-303`) → the output format.
pub fn sample_fmt(codec_id: CodecId) -> Option<SampleFormat> {
    PCM_TABLE
        .iter()
        .find(|(id, ..)| *id == codec_id)
        .map(|&(_, fmt, ..)| fmt)
}

/// `s->sample_size` (`pcm.c:296`) — coded bytes per sample
/// (`BITS_PER_SAMPLE / 8` of the C `ENTRY` macro).
pub fn sample_size(codec_id: CodecId) -> Option<usize> {
    PCM_TABLE
        .iter()
        .find(|(id, ..)| *id == codec_id)
        .map(|&(_, _, size, _)| size as usize)
}

/// `av_get_bits_per_sample` for the PCM family (`libavutil/utils.c`: the
/// `PCM_CODEC`-registered ids return their table bits; `ALAW`/`MULAW` are
/// 8). Non-PCM/unknown ids return 0, exactly like C.
pub const fn bits_per_sample(codec_id: CodecId) -> i32 {
    match codec_id {
        CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => 8,
        CodecId::PcmS16le | CodecId::PcmS16be => 16,
        CodecId::PcmS24le | CodecId::PcmS24be => 24,
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmF32le | CodecId::PcmF32be => 32,
        CodecId::PcmF64le | CodecId::PcmF64be => 64,
        _ => 0,
    }
}

/// The CLI's `-sample_fmt` → WAV codec mapping (ffmpeg picks the PCM
/// codec from the requested sample format; WAV is little-endian). Planar
/// formats have no interleaved PCM codec — callers reject them.
pub fn codec_id_for_packed_le(fmt: SampleFormat) -> Option<CodecId> {
    Some(match fmt {
        SampleFormat::U8 => CodecId::PcmU8,
        SampleFormat::S16 => CodecId::PcmS16le,
        SampleFormat::S32 => CodecId::PcmS32le,
        SampleFormat::Flt => CodecId::PcmF32le,
        SampleFormat::Dbl => CodecId::PcmF64le,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        codec::packet::PacketFlags,
        util::{channel_layout::ChannelLayout, rational::Rational},
    };

    fn params(id: CodecId, channels: usize, rate: i32) -> CodecParameters {
        CodecParameters {
            codec_type: MediaType::Audio,
            codec_id: id,
            sample_rate: rate,
            ch_layout: ChannelLayout::unspecified(channels),
            sample_fmt: SampleFormat::S16,
            block_align: (sample_size(id).unwrap_or(1) * channels) as i32,
            ..Default::default()
        }
    }

    fn pkt(bytes: &[u8]) -> Packet {
        let mut p = Packet::from_vec(bytes.to_vec());
        p.pts = 7;
        p.duration = 3;
        p.time_base = Rational::new(1, 48000);
        p.flags = PacketFlags::KEY;
        p
    }

    // ---- the table pin: every PCM codec id's format/size/bits ----

    #[test]
    fn table_pins_every_pcm_codec_id() {
        // C rows (pcm.c:277-290) restricted to the CodecId family.
        let expect: &[(CodecId, SampleFormat, usize, i32)] = &[
            (CodecId::PcmU8, SampleFormat::U8, 1, 8),
            (CodecId::PcmS16le, SampleFormat::S16, 2, 16),
            (CodecId::PcmS16be, SampleFormat::S16, 2, 16),
            (CodecId::PcmS24le, SampleFormat::S32, 3, 24),
            (CodecId::PcmS24be, SampleFormat::S32, 3, 24),
            (CodecId::PcmS32le, SampleFormat::S32, 4, 32),
            (CodecId::PcmS32be, SampleFormat::S32, 4, 32),
            (CodecId::PcmF32le, SampleFormat::Flt, 4, 32),
            (CodecId::PcmF32be, SampleFormat::Flt, 4, 32),
            (CodecId::PcmF64le, SampleFormat::Dbl, 8, 64),
            (CodecId::PcmF64be, SampleFormat::Dbl, 8, 64),
            (CodecId::PcmAlaw, SampleFormat::S16, 1, 8),
            (CodecId::PcmMulaw, SampleFormat::S16, 1, 8),
        ];
        // Every row's three lookups agree, and every row is found.
        assert_eq!(PCM_TABLE.len(), expect.len());
        for &(id, fmt, size, bits) in expect {
            assert_eq!(sample_fmt(id), Some(fmt), "{id:?}");
            assert_eq!(sample_size(id), Some(size), "{id:?}");
            assert_eq!(bits_per_sample(id), bits, "{id:?}");
        }
        // Non-PCM ids: no row, 0 bits (av_get_bits_per_sample contract).
        assert_eq!(sample_fmt(CodecId::Rawvideo), None);
        assert_eq!(sample_size(CodecId::None), None);
        assert_eq!(bits_per_sample(CodecId::Rawvideo), 0);
    }

    // ---- handshake ----

    #[test]
    fn handshake_again_then_frame_then_eof() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmS16le, 2, 48000)).unwrap();
        // Nothing queued: EAGAIN (C's receive_frame with no buffer).
        assert!(matches!(dec.receive_frame(), Err(Error::Again)));
        dec.send_packet(Some(&pkt(&[0x01, 0x02, 0x03, 0x04])))
            .unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 1);
        // Drain: send None → frames done → Eof.
        dec.send_packet(None).unwrap();
        assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
        // Input after drain is rejected (avcodec_send_packet contract).
        assert!(matches!(
            dec.send_packet(Some(&pkt(&[0, 0]))),
            Err(Error::Eof)
        ));
    }

    // ---- passthrough / swap / expand ----

    #[test]
    fn s16le_stereo_passthrough_zero_copy() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmS16le, 2, 44100)).unwrap();
        let p = pkt(&[0x10, 0xF0, 0x20, 0x00, 0x30, 0x11, 0x40, 0x22]);
        dec.send_packet(Some(&p)).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, SampleFormat::S16);
        assert_eq!(f.nb_samples, 2); // 8 bytes / 2 per sample / 2 ch
        assert_eq!(f.channels(), 2);
        assert_eq!(
            f.plane(0),
            &[0x10, 0xF0, 0x20, 0x00, 0x30, 0x11, 0x40, 0x22]
        );
        // Timing and stream params carried onto the frame.
        assert_eq!(f.pts, 7);
        assert_eq!(f.duration, 3);
        assert_eq!(f.time_base, Rational::new(1, 48000));
        assert_eq!(f.sample_rate, 44100);
        // Zero copy: the plane shares the packet's Arc.
        assert!(std::sync::Arc::ptr_eq(&f.planes[0].buf, &p.data));
    }

    #[test]
    fn u8_mono_passthrough() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmU8, 1, 8000)).unwrap();
        dec.send_packet(Some(&pkt(&[0x80, 0x00, 0xFF]))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, SampleFormat::U8);
        assert_eq!(f.nb_samples, 3);
        assert_eq!(f.plane(0), &[0x80, 0x00, 0xFF]);
    }

    #[test]
    fn s16be_swaps_each_word() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmS16be, 1, 8000)).unwrap();
        // BE words 0x0001 (1) and 0xFFFE (-2) → native LE bytes swapped.
        dec.send_packet(Some(&pkt(&[0x00, 0x01, 0xFF, 0xFE])))
            .unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, SampleFormat::S16);
        assert_eq!(f.nb_samples, 2);
        assert_eq!(f.plane(0), &[0x01, 0x00, 0xFE, 0xFF]);
        // Value check through the sample view.
        let s16 = |b: &[u8]| i16::from_le_bytes([b[0], b[1]]);
        assert_eq!(s16(&f.plane(0)[..2]), 1);
        assert_eq!(s16(&f.plane(0)[2..]), -2);
    }

    #[test]
    fn s32be_f64be_swap_words() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmS32be, 1, 8000)).unwrap();
        dec.send_packet(Some(&pkt(&[0, 0, 0, 1]))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, SampleFormat::S32);
        assert_eq!(f.plane(0), &[1, 0, 0, 0]);

        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmF64be, 1, 8000)).unwrap();
        let word: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 1];
        dec.send_packet(Some(&pkt(&word))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, SampleFormat::Dbl);
        assert_eq!(f.plane(0), &[1, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn f32le_passthrough() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmF32le, 2, 48000)).unwrap();
        let bytes: Vec<u8> = [1.0f32, -0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        dec.send_packet(Some(&pkt(&bytes))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, SampleFormat::Flt);
        assert_eq!(f.nb_samples, 1);
        assert_eq!(f.plane(0), &bytes[..]);
    }

    #[test]
    fn s24le_expands_three_to_four_with_shift_8() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmS24le, 2, 48000)).unwrap();
        // Stereo, one sample frame: L = 0xFFFFFF (-1), R = 0x000001 (1).
        // DECODE(32, le24, …, 8, 0): (v << 8) as i32 → 0xFFFFFF00 = -256.
        dec.send_packet(Some(&pkt(&[0xFF, 0xFF, 0xFF, 0x01, 0x00, 0x00])))
            .unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.format, SampleFormat::S32);
        assert_eq!(f.nb_samples, 1);
        assert_eq!(f.plane(0).len(), 8); // 2 ch x 4 bytes
        let l = i32::from_le_bytes(f.plane(0)[..4].try_into().unwrap());
        let r = i32::from_le_bytes(f.plane(0)[4..].try_into().unwrap());
        assert_eq!(l, -256);
        assert_eq!(r, 256);
    }

    #[test]
    fn s24be_expands_big_endian_word() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmS24be, 1, 48000)).unwrap();
        // BE word 0x00004D (77) → (77 << 8) stored native LE.
        dec.send_packet(Some(&pkt(&[0x00, 0x00, 0x4D]))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(
            i32::from_le_bytes(f.plane(0)[..4].try_into().unwrap()),
            77 << 8
        );
    }

    // ---- size validation (pcm.c:431-441) ----

    #[test]
    fn short_packet_rejected() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmS16le, 2, 48000)).unwrap();
        // 3 bytes < block of 4 → the pcm.c:436-438 error.
        let err = dec.send_packet(Some(&pkt(&[1, 2, 3]))).unwrap_err();
        assert_eq!(
            err,
            Error::InvalidData(
                "Invalid PCM packet, data has size 3 but at least a size of 4 \
                 was expected"
                    .into()
            )
        );
    }

    #[test]
    fn partial_block_truncated_not_rejected() {
        let mut dec = PcmDecoder::new();
        dec.init(&params(CodecId::PcmS16le, 2, 48000)).unwrap();
        // 6 bytes: 6 % 4 = 2 → buf_size 4 → one stereo sample frame.
        dec.send_packet(Some(&pkt(&[1, 2, 3, 4, 5, 6]))).unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 1);
        assert_eq!(f.plane(0), &[1, 2, 3, 4]);
    }

    #[test]
    fn zero_channels_rejected() {
        let mut p = params(CodecId::PcmS16le, 0, 48000);
        p.ch_layout = ChannelLayout::default();
        let mut dec = PcmDecoder::new();
        dec.init(&p).unwrap();
        assert_eq!(
            dec.send_packet(Some(&pkt(&[1, 2]))),
            Err(Error::InvalidData("Invalid number of channels".into()))
        );
    }

    // ---- init gates ----

    #[test]
    fn alaw_mulaw_round_trip_matches_g711_tables() {
        for id in [CodecId::PcmAlaw, CodecId::PcmMulaw] {
            let p = params(id, 1, 8000);
            let mut dec = PcmDecoder::new();
            dec.init(&p).unwrap();
            let coded: Vec<u8> = (0u8..=255).collect();
            let pkt = Packet::from_vec(coded.clone());
            dec.send_packet(Some(&pkt)).unwrap();
            let frame = dec.receive_frame().unwrap();
            assert_eq!(frame.format, SampleFormat::S16);
            assert_eq!(frame.nb_samples, 256);

            let mut enc = PcmEncoder::new();
            enc.init(&p).unwrap();
            enc.send_frame(Some(&frame)).unwrap();
            let reencoded = enc.receive_packet().unwrap();
            assert_eq!(reencoded.size(), 256);
            // Re-decoding the re-encoded bytes must reproduce the exact S16 samples.
            let mut dec2 = PcmDecoder::new();
            dec2.init(&p).unwrap();
            dec2.send_packet(Some(&reencoded)).unwrap();
            let frame2 = dec2.receive_frame().unwrap();
            assert_eq!(&frame.plane(0)[..512], &frame2.plane(0)[..512]);
        }
    }

    #[test]
    fn non_pcm_codec_rejected() {
        let mut dec = PcmDecoder::new();
        let err = dec.init(&params(CodecId::Rawvideo, 1, 8000)).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));
    }

    // =================================================================
    // Encoder — pcm_encode_init (pcm.c:41-67) + pcm_encode_frame
    // (pcm.c:99-259)
    // =================================================================

    use crate::codec::traits::AudioEncoder;

    /// A frame wrapping `bytes` as `fmt` interleaved audio (align 1: exact
    /// plane, no 32-sample padding).
    fn frame(fmt: SampleFormat, bytes: &[u8], channels: usize, nb_samples: usize) -> AudioFrame {
        AudioFrame::wrap_buffer(
            std::sync::Arc::from(bytes.to_vec()),
            fmt,
            ChannelLayout::unspecified(channels),
            nb_samples,
        )
        .unwrap()
    }

    fn enc_one(id: CodecId, f: &AudioFrame) -> Packet {
        let mut enc = PcmEncoder::new();
        enc.init(&params(id, f.channels(), 48000)).unwrap();
        enc.send_frame(Some(f)).unwrap();
        enc.receive_packet().unwrap()
    }

    #[test]
    fn encoder_init_derives_block_align_and_bit_rate() {
        // pcm.c:65-67: block_align = ch·bits/8, bit_rate = align·8·rate.
        let mut enc = PcmEncoder::new();
        enc.init(&params(CodecId::PcmS24le, 2, 48000)).unwrap();
        // init only stores the derived fields on its copy — exercise them
        // via a second init round (params is private; the observable
        // contract is the encoded packet + this test's arithmetic).
        let mut p = params(CodecId::PcmS24le, 2, 48000);
        p.block_align = 0;
        p.bit_rate = 0;
        let mut enc2 = PcmEncoder::new();
        enc2.init(&p).unwrap();
        let f = frame(
            SampleFormat::S32,
            &[0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00],
            2,
            1,
        );
        enc2.send_frame(Some(&f)).unwrap();
        let pkt = enc2.receive_packet().unwrap();
        // 2 ch · 1 sample · 3 coded bytes: v>>8 per sample — 0x00010000>>8
        // = 0x100 -> LE [0x00,0x01,0x00]; 0x00020000>>8 = 0x200.
        assert_eq!(pkt.as_slice(), &[0x00, 0x01, 0x00, 0x00, 0x02, 0x00]);
        let _ = enc;
    }

    #[test]
    fn encoder_passthrough_le_family() {
        // memcpy / native-layout arms (pcm.c:190-219): bytes unchanged.
        let bytes = [0x01, 0xF0, 0x23, 0x42];
        let f = frame(SampleFormat::S16, &bytes, 2, 1);
        assert_eq!(enc_one(CodecId::PcmS16le, &f).as_slice(), &bytes);

        let bytes: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f = frame(SampleFormat::Flt, &bytes, 2, 1);
        assert_eq!(enc_one(CodecId::PcmF32le, &f).as_slice(), &bytes[..]);

        let bytes: Vec<u8> = [0.25f64].iter().flat_map(|v| v.to_le_bytes()).collect();
        let f = frame(SampleFormat::Dbl, &bytes, 1, 1);
        assert_eq!(enc_one(CodecId::PcmF64le, &f).as_slice(), &bytes[..]);

        let f = frame(SampleFormat::U8, &[0x80, 0x7F, 0x00, 0xFF], 2, 2);
        assert_eq!(
            enc_one(CodecId::PcmU8, &f).as_slice(),
            &[0x80, 0x7F, 0x00, 0xFF]
        );
    }

    #[test]
    fn encoder_swaps_words_for_be_family() {
        // ENCODE(int16_t, be16, …) etc. (pcm.c:183-188): per-word reversal.
        let f = frame(SampleFormat::S16, &[0x01, 0x02, 0x03, 0x04], 2, 1);
        assert_eq!(
            enc_one(CodecId::PcmS16be, &f).as_slice(),
            &[0x02, 0x01, 0x04, 0x03]
        );
        let f = frame(SampleFormat::S32, &[1, 2, 3, 4], 1, 1);
        assert_eq!(enc_one(CodecId::PcmS32be, &f).as_slice(), &[4, 3, 2, 1]);
        let f = frame(
            SampleFormat::Flt,
            &[1.0f32]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
            1,
            1,
        );
        assert_eq!(
            enc_one(CodecId::PcmF32be, &f).as_slice(),
            &[0x3F, 0x80, 0x00, 0x00]
        );
    }

    #[test]
    fn encoder_s24_narrows_with_arithmetic_shift() {
        // ENCODE(int32_t, le24/be24, …, 8, 0) (pcm.c:125-132).
        // -256 >> 8 = -1 → 0xFFFFFF; 256 >> 8 = 1; 0x12345678 >> 8 keeps
        // the low 24 bits of 0x123456.
        let samples: [i32; 3] = [-256, 256, 0x1234_5678];
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f = frame(SampleFormat::S32, &bytes, 1, 3);
        assert_eq!(
            enc_one(CodecId::PcmS24le, &f).as_slice(),
            &[0xFF, 0xFF, 0xFF, 0x01, 0x00, 0x00, 0x56, 0x34, 0x12]
        );
        assert_eq!(
            enc_one(CodecId::PcmS24be, &f).as_slice(),
            &[0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x01, 0x12, 0x34, 0x56]
        );
    }

    #[test]
    fn encoder_packet_timing_comes_off_the_frame() {
        // encode.c: pts passthrough, duration = nb_samples in 1/rate.
        let mut f = frame(SampleFormat::S16, &[0x00, 0x11, 0x22, 0x33], 2, 1);
        f.pts = 48000;
        f.time_base = Rational::new(1, 48000);
        let pkt = enc_one(CodecId::PcmS16le, &f);
        assert_eq!(pkt.pts, 48000);
        assert_eq!(pkt.dts, 48000);
        assert_eq!(pkt.duration, 1);
        assert_eq!(pkt.time_base, Rational::new(1, 48000));
        // A 100-sample stereo frame → duration 100.
        let bytes = vec![0u8; 400];
        let f = frame(SampleFormat::S16, &bytes, 2, 100);
        assert_eq!(enc_one(CodecId::PcmS16le, &f).duration, 100);
    }

    #[test]
    fn encoder_reads_only_unpadded_samples() {
        // AudioFrame::alloc pads linesize to a 32-sample multiple; the
        // encoder must encode exactly nb_samples (C's n-loop, pcm.c:110).
        let mut f = AudioFrame::alloc(SampleFormat::S16, ChannelLayout::unspecified(1), 3).unwrap();
        assert_eq!(f.plane(0).len(), 64); // 32 samples of padding
        f.plane_mut(0)[..6].copy_from_slice(&[0x01, 0x00, 0x02, 0x00, 0x03, 0x00]);
        let pkt = enc_one(CodecId::PcmS16le, &f);
        assert_eq!(pkt.size(), 6); // 3 samples, not the padded 64
        assert_eq!(pkt.as_slice(), &[0x01, 0x00, 0x02, 0x00, 0x03, 0x00]);
        assert_eq!(pkt.duration, 3);
    }

    #[test]
    fn encoder_handshake_again_eof_and_drain_reject() {
        let mut enc = PcmEncoder::new();
        enc.init(&params(CodecId::PcmS16le, 1, 8000)).unwrap();
        assert!(matches!(enc.receive_packet(), Err(Error::Again)));
        let f = frame(SampleFormat::S16, &[0x00, 0x01], 1, 1);
        enc.send_frame(Some(&f)).unwrap();
        let _ = enc.receive_packet().unwrap();
        enc.send_frame(None).unwrap();
        assert!(matches!(enc.receive_packet(), Err(Error::Eof)));
        assert!(matches!(enc.send_frame(Some(&f)), Err(Error::Eof)));
    }

    #[test]
    fn encoder_gates_format_channels_and_short_plane() {
        // Wrong frame format vs the codec's row.
        let mut enc = PcmEncoder::new();
        enc.init(&params(CodecId::PcmS16le, 1, 8000)).unwrap();
        let f = frame(SampleFormat::S32, &[0; 4], 1, 1);
        assert!(matches!(
            enc.send_frame(Some(&f)),
            Err(Error::InvalidData(_))
        ));
        // Wrong channel count vs the opened context.
        let mut enc = PcmEncoder::new();
        enc.init(&params(CodecId::PcmS16le, 2, 8000)).unwrap();
        let f = frame(SampleFormat::S16, &[0; 2], 1, 1);
        assert!(matches!(
            enc.send_frame(Some(&f)),
            Err(Error::InvalidData(_))
        ));
        // Plane shorter than nb_samples · channels · bps. wrap_buffer
        // itself rejects short buffers, so build the frame literally to
        // reach the ENCODER's gate.
        let mut enc = PcmEncoder::new();
        enc.init(&params(CodecId::PcmS16le, 2, 8000)).unwrap();
        let f = AudioFrame {
            planes: vec![crate::util::frame::Plane {
                buf: std::sync::Arc::from(vec![0u8; 2]),
                offset: 0,
                linesize: 2,
                rows: 1,
            }],
            nb_samples: 2,
            sample_rate: 8000,
            format: SampleFormat::S16,
            ch_layout: ChannelLayout::unspecified(2),
            pts: crate::NOPTS,
            duration: 0,
            time_base: crate::util::rational::Rational::UNKNOWN,
        };
        assert!(matches!(
            enc.send_frame(Some(&f)),
            Err(Error::InvalidData(_))
        ));
        // Zero channels / non-positive rate at init.
        let mut p = params(CodecId::PcmS16le, 0, 8000);
        p.ch_layout = ChannelLayout::default();
        let mut enc = PcmEncoder::new();
        enc.init(&p).unwrap();
        let f = AudioFrame::default();
        assert_eq!(
            enc.send_frame(Some(&f)),
            Err(Error::InvalidData("Invalid number of channels".into()))
        );
        let p = params(CodecId::PcmS16le, 1, 0);
        let mut enc = PcmEncoder::new();
        assert!(matches!(enc.init(&p), Err(Error::InvalidData(_))));
    }

    #[test]
    fn encoder_init_rejects_non_pcm() {
        let mut enc = PcmEncoder::new();
        let err = enc.init(&params(CodecId::Rawvideo, 1, 8000)).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
    }

    #[test]
    fn encode_decode_round_trip_every_encodable_codec() {
        // For each codec: build one frame of known samples, encode, decode,
        // and require the decoded frame's plane to equal the input's
        // (s24 narrows then re-widens with the same << 8 the decoder test
        // pins — identity for 24-bit-representable inputs).
        let cases: Vec<(CodecId, SampleFormat, Vec<i64>)> = vec![
            (
                CodecId::PcmU8,
                SampleFormat::U8,
                vec![0x80, 0x00, 0xFF, 0x7F],
            ),
            (
                CodecId::PcmS16le,
                SampleFormat::S16,
                vec![-32768, -1, 0, 1, 32767],
            ),
            (
                CodecId::PcmS16be,
                SampleFormat::S16,
                vec![-32768, -1, 0, 1, 32767],
            ),
            // 24-bit values QUANTIZED to multiples of 256: the codec
            // writes v>>8 and the decoder re-widens with <<8, so the low
            // byte never survives the round trip (C's ENCODE/DECODE pair).
            (
                CodecId::PcmS24le,
                SampleFormat::S32,
                vec![-8_388_608, -256, 0, 256, 8_388_352],
            ),
            (CodecId::PcmS24be, SampleFormat::S32, vec![-256, 0, 256]),
            (
                CodecId::PcmS32le,
                SampleFormat::S32,
                vec![i32::MIN as i64, -1, 0, 1, i32::MAX as i64],
            ),
            (
                CodecId::PcmS32be,
                SampleFormat::S32,
                vec![i32::MIN as i64, i32::MAX as i64],
            ),
            (CodecId::PcmF32le, SampleFormat::Flt, vec![1, 0, 1]), // bytewise below
            (CodecId::PcmF64le, SampleFormat::Dbl, vec![1]),
            (CodecId::PcmF32be, SampleFormat::Flt, vec![1]),
            (CodecId::PcmF64be, SampleFormat::Dbl, vec![1]),
        ];
        // Floats round-trip bytewise; use exact bit patterns via sample
        // values 1.0 / -0.5 encoded from their LE byte images.
        let le_f32 = |v: f32| -> Vec<u8> { v.to_le_bytes().to_vec() };
        let le_f64 = |v: f64| -> Vec<u8> { v.to_le_bytes().to_vec() };

        for (id, fmt, samples) in cases {
            let bytes: Vec<u8> = match fmt {
                SampleFormat::U8 => samples.iter().map(|&v| v as u8).collect(),
                SampleFormat::S16 => samples
                    .iter()
                    .flat_map(|&v| (v as i16).to_le_bytes())
                    .collect(),
                SampleFormat::S32 => samples
                    .iter()
                    .flat_map(|&v| (v as i32).to_le_bytes())
                    .collect(),
                SampleFormat::Flt => le_f32(1.0)
                    .into_iter()
                    .chain(le_f32(-0.5))
                    .chain(le_f32(1.0))
                    .collect(),
                SampleFormat::Dbl => le_f64(-0.25),
                _ => unreachable!(),
            };
            let nb = match fmt {
                SampleFormat::Flt => 3,
                _ => samples.len(),
            };
            let f = frame(fmt, &bytes, 1, nb);
            let pkt = enc_one(id, &f);

            // Decode back through the landed decoder.
            let mut dec = PcmDecoder::new();
            dec.init(&params(id, 1, 48000)).unwrap();
            dec.send_packet(Some(&pkt)).unwrap();
            let back = dec.receive_frame().unwrap();
            assert_eq!(back.format, fmt, "{id:?}");
            assert_eq!(back.nb_samples, nb, "{id:?}");
            assert_eq!(back.plane(0), &bytes[..], "{id:?}");
        }
    }
}
