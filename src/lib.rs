//! # ffmpeg_rs — Pipeline-Faithful Rust Port of FFmpeg 9.1
//!
//! A pipeline-faithful Rust port of [FFmpeg](https://github.com/ffmpeg/ffmpeg)
//! 9.1.git (the sibling `FFmpeg` tree), combining dual-architecture SIMD
//! (**ARM64 NEON** + **x86_64 SSE2/AVX2/FMA3**), multi-threaded slice/row
//! execution, optional Vulkan compute (`swscale`), and a C-compatible ABI
//! (`src/ffi/mod.rs` + `include/ffmpeg_rs.h`) targeting macOS `arm64` and
//! `x86_64` Linux/macOS.
//!
//! ## Module map
//!
//! | module | ports | what it holds |
//! |---|---|---|
//! | [`util`] | `libavutil` | Rational, math, errors, logging, CPU flags, 64B-aligned SIMD heap, `FloatDspContext` (NEON/SSE/AVX2+FMA3), `PixelFormat`, `SampleFormat`, `ChannelLayout`, `Frame`, `AudioFrame` |
//! | [`codec`] | `libavcodec` | `Packet` + 44 `PacketSideData` types, `CodecParameters`, H.264 High profile (CAVLC+CABAC, B-frames, 8×8+CQM, deblock, MMCO), MPEG-1/2 video (SIMD IDCT+MC), PCM/G.711, 59-codec ADPCM family (incl. 8.0/9.1 IMA Xbox/Citrix/Rhetorex), G.728 LD-CELP (SIMD), DSD dec/enc (9.1 `dsd_msbf`/planar + SIMD `dsd2pcm`), MP3, AAC, FLAC, AC-3, and BSF framework (`BsfContext`/`BsfList` + 9.1 `BsfGraph` + `null`/`trim`/`side_data`/`jpegapp`) |
//! | [`format`] | `libavformat` | `IoContext` (avio), 14 demuxers (`y4m`, `rawvideo`, `wav`, `mp3`, `aac`, `flac`, `ac3`, `g728`, `dsf`, `sacd`, `h264`, `mpegvideo`, `mov`/`mp4`, `nut`), 5 muxers (`y4m`, `rawvideo`, `wav`, `dsf`, `nut`) |
//! | [`filter`] | `libavfilter` | `FilterGraph` (`buffer`/`buffersink`, `null`, `scale`, `format`, `crop`, `transpose`, `hflip`, `vflip`, `negate` SIMD, `pad`) |
//! | [`swscale`] | `libswscale` | `ScaleContext`: unscaled converters + resampling (nearest/bilinear/bicubic + table-driven area/gauss/sinc/lanczos/spline), dual-arch SIMD CPU kernels + Vulkan compute engine |
//! | [`swresample`] | `libswresample` | `SwrContext`: Kaiser-windowed polyphase resampler, rematrixing, SIMD audio sample conversion |
//! | [`ffi`] | C-ABI (`ffrs_*`) | `extern "C"` exports for `libavutil`, `libswscale`, `libswresample`, H.264, ADPCM, G.728, DSD, and BSF (classic + 9.1 graph API) |
//! | [`gpu`] | `libavutil/vulkan` | `ComputeGpu`: headless device + queue, one-shot command buffers, staging |
//! | [`shaders`] | `libavfilter/vulkan` | GLSL compute modules (`scale.comp`) |
//! | [`fftools`] | `fftools` | CLI parsing (`-vf`, `-bsf`, `-ar`/`-ac`/`-sample_fmt`, `-s`, `-scale_algo`), `av_dump_format`, transcode loops |
//!
//! ## Verification
//!
//! `cargo test` runs unit tests, `tests/ffi_c_abi.rs`, and `tests/golden.rs`
//! comparing outputs directly against system `ffmpeg 9.1` (bit-exact on
//! rawvideo/Y4M, H.264 High profile, FLAC, G.711, all 13 WAV ADPCM test
//! codecs, DSF/SACD `dsd2pcm`, geometry/negate/pad filters, and `trim`/
//! `jpegapp`/`side_data` BSFs).

pub mod codec;
pub mod fferror;
pub mod ffi;
pub mod fftools;
pub mod filter;
pub mod format;
pub mod gpu;
pub mod shaders;
pub mod swresample;
pub mod swscale;
pub mod util;

// Crate-root re-exports mirroring how C includes libavutil headers:
// `use crate::{Error, Result, Frame, PixelFormat, Rational}`.
pub use fferror::{Error, Result};
pub use filter::{FilterGraph, LinkId, NodeId};
pub use util::{
    NOPTS,
    color::{ChromaLocation, ColorPrimaries, ColorRange, ColorSpace, ColorTrc},
    frame::{Frame, FrameFlags, PictureType},
    imgutils, mathematics,
    pixfmt::PixelFormat,
    rational::Rational,
};
