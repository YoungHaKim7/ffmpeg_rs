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
//! | [`util`] | `libavutil` | Rational, math, errors, logging, CPU flags, 64B-aligned SIMD heap, `FloatDspContext` (NEON/SSE/AVX2+FMA3), 70 `PixelFormat`s + `pixdesc`/`imgutils`, `SampleFormat`, `ChannelLayout`, `Frame`, `AudioFrame` |
//! | [`codec`] | `libavcodec` | `Packet` + 44 `PacketSideData` types, `CodecParameters`, H.264 High profile (CAVLC+CABAC, B-frames, 8×8+CQM, deblock, MMCO), MPEG-1/2 video (SIMD IDCT+MC), 12 image codecs & parsers (MJPEG/JPEG, PNG+zlib FFI+SIMD, GIF+LZW, PNM, BMP, TARGA, QOI, SGI, PCX, Sun Raster, XWD, XPM), PCM/G.711, 59-codec ADPCM family (incl. 8.0/9.1 IMA Xbox/Citrix/Rhetorex), G.728 LD-CELP (SIMD), DSD dec/enc (9.1 `dsd_msbf`/planar + SIMD `dsd2pcm`), MP3, AAC, FLAC, AC-3, and BSF framework (`BsfContext`/`BsfList` + 9.1 `BsfGraph` + `null`/`trim`/`side_data`/`jpegapp`) |
//! | [`format`] | `libavformat` | `IoContext` (avio), 33 demuxers (`y4m`, `rawvideo`, `wav`, `mp3`, `aac`, `flac`, `ac3`, `g728`, `dsf`, `sacd`, `h264`, `mpegvideo`, `mov`/`mp4`, `nut`, `gif`, `mjpeg`, `image2`, `image2pipe`, `*_pipe`), 8 muxers (`y4m`, `rawvideo`, `wav`, `dsf`, `nut`, `gif`, `image2`, `image2pipe`) |
//! | [`filter`] | `libavfilter` | `FilterGraph` (`buffer`/`buffersink`, `null`, `scale`, `format`, `crop`, `transpose`, `hflip`, `vflip`, `negate` SIMD, `pad`) |
//! | [`swscale`] | `libswscale` | `ScaleContext`: unscaled converters + resampling (nearest/bilinear/bicubic + table-driven area/gauss/sinc/lanczos/spline), dual-arch SIMD CPU kernels + Vulkan compute engine + general image pixel-format converter |
//! | [`swresample`] | `libswresample` | `SwrContext`: Kaiser-windowed polyphase resampler, rematrixing, SIMD audio sample conversion |
//! | [`ffi`] | C-ABI (`ffrs_*`) | `extern "C"` exports for `libavutil`, `libswscale`, `libswresample`, H.264, ADPCM, G.728, DSD, BSF (classic + 9.1 graph API), `image2`, PNG SIMD DSP, `zlib` FFI, and image codecs |
//! | [`gpu`] | `libavutil/vulkan` | `ComputeGpu`: headless device + queue, one-shot command buffers, staging |
//! | [`shaders`] | `libavfilter/vulkan` | GLSL compute modules (`scale.comp`) |
//! | [`fftools`] | `fftools` | CLI parsing (`-c:v`, `-vf`, `-bsf`, `-ar`/`-ac`/`-sample_fmt`, `-s`, `-scale_algo`, `image2` options, encoder pix_fmt negotiation), `av_dump_format`, transcode loops |
//!
//! ## Verification
//!
//! `cargo test` runs unit tests, `tests/ffi_c_abi.rs`, `tests/image_codecs.rs`,
//! and `tests/golden.rs` comparing outputs directly against system `ffmpeg 9.1`
//! (bit-exact on rawvideo/Y4M, H.264 High profile, all 12 image codecs &
//! parsers, FLAC, G.711, all 13 WAV ADPCM test codecs, DSF/SACD `dsd2pcm`,
//! geometry/negate/pad filters, and `trim`/`jpegapp`/`side_data` BSFs).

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
