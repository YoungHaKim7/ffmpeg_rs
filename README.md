# ffmpeg_rs

<p align="center">
  <!-- Rust version -->
  <a href="https://www.rust-lang.org/" rel="nofollow noopener noreferrer">
    <img src="https://img.shields.io/badge/Rust-1.98+-orange.svg" alt="Rust">
  </a>
  <!-- Vulkan version -->
  <a href="https://www.vulkan.org/" rel="nofollow noopener noreferrer">
    <img src="https://img.shields.io/badge/Vulkan-1.4-red.svg" alt="Vulkan">
  </a>
</p>

<hr />

A pipeline-faithful Rust port of [FFmpeg](https://github.com/ffmpeg/ffmpeg)
(**FFmpeg 9.1.git** in `./FFmpeg`), featuring dual-architecture SIMD
(**ARM64 NEON** + **x86_64 SSE2/AVX2/FMA3**), multi-threaded parallel
execution, optional Vulkan compute for `swscale`, and a C-compatible FFI ABI
(`include/ffmpeg_rs.h`) targeting macOS `arm64` and `x86_64` Linux/macOS.

## Implemented Capabilities (FFmpeg 9.1 Parity)

* **Video codecs**: Rawvideo (dec/enc), **H.264/AVC High Profile** (CAVLC + CABAC, B-slices, direct mode, weighted prediction, POC reordering, deblocking filter, 8×8 transform + custom JVT scaling matrices, MMCO / long-term refs, SIMD IDCT), **MPEG-1/2 video** (SIMD IDCT & half-pel MC).
* **Audio codecs**: PCM (`u8`/`s16`/`s24`/`s32`/`f32`/`f64` LE/BE + **G.711 A-law/µ-law**), **ADPCM family** (all 59 decoders from `adpcm.c`, including FFmpeg 8.0/9.1 **IMA Xbox**, **IMA Citrix**, **Rhetorex**, **Sanyo**), **ITU-T G.728** LD-CELP (8.0, dual-arch SIMD synthesis + optional ITU-T §4.2 SIMD adaptive postfilter), **DSD** (4 decoders + 9.1 `dsd_msbf`/planar encoder + dual-arch NEON/SSSE3/SSE2 SIMD `dsd2pcm` & bit-reversal), **MP1/MP2/MP3**, **AAC-LC**, **FLAC** (lossless), **AC-3**.
* **Bitstream filters (`libavcodec/bsf`)**: Classic `BsfContext`/`BsfList` (`bsf.c`) + **FFmpeg 9.1 `BsfGraph`** (`bsfgraph.c`), built-in `null`, `trim` (PTS/DTS/index/ms bounds, sample-accurate audio `AV_PKT_DATA_SKIP_SAMPLES`, video keyframe preroll), `side_data` (`remove`/`select` across all 44 FFmpeg 9.1 side-data handles), and `jpegapp` (MJPEG sidecar APP0..APP15 injection/replacement), wired to CLI `-c copy` and `-bsf` / `-bsf:v` / `-bsf:a`.
* **Containers (`libavformat`)**: 14 demuxers (`y4m`, `rawvideo`, `wav`, `mp3`, `aac`, `flac`, `ac3`, `g728`, `dsf`, `sacd`, `h264`, `mpegvideo`, `mov`/`mp4`/`m4a`, `nut`) and 5 muxers (`y4m`, `rawvideo`, `wav`, `dsf`, `nut`).
* **Filters (`libavfilter`)**: `FilterGraph` with `buffer`/`buffersink`, `null`, `scale`, `format`, `crop`, `transpose`, `hflip`, `vflip`, `negate` (NEON/SSE2 SIMD), `pad`.
* **Scaling & Resampling**: `libswscale` (CPU SIMD + Vulkan compute; nearest/bilinear/bicubic/area/gauss/sinc/lanczos/spline) and `libswresample` (Kaiser polyphase resampler, rematrixing, SIMD format conversion).
* **C-ABI (`src/ffi/mod.rs` + `include/ffmpeg_rs.h`)**: `ffrs_*` `extern "C"` exports for `libavutil`, `libswscale`, `libswresample`, H.264, ADPCM, G.728, DSD, and BSF (classic + 9.1 graph API).

```console
$ cargo run -- -i in.y4m -vf "crop=iw/2:ih/2,negate,pad=iw+16:ih+16:8:8" -bsf:v "trim=start=2:start_type=pkt_index:end=6:end_type=pkt_index" out.y4m -y
$ cargo run -- -i in.wav -f dsf out.dsf -y
$ cargo run -- -f sacd -i disc.iso -sample_fmt flt out.wav -y
```

## Layout

| module | ports |
|---|---|
| `src/util` | `libavutil`: `Rational`, math, CPU flags, 64B-aligned SIMD heap, `FloatDspContext` (NEON/SSE/AVX2+FMA3), `PixelFormat`, `SampleFormat`, `ChannelLayout`, `Frame`, `AudioFrame` |
| `src/codec` | `libavcodec`: `Packet` + 44 `PacketSideData` types, H.264 High, MPEG-1/2, PCM/G.711, 59-codec ADPCM, G.728, DSD dec/enc, MP3, AAC, FLAC, AC-3, BSF (`bsf.c` + 9.1 `bsfgraph.c`) |
| `src/format` | `libavformat`: `IoContext`, 14 demuxers (`y4m`, `rawvideo`, `wav`, `mp3`, `aac`, `flac`, `ac3`, `g728`, `dsf`, `sacd`, `h264`, `mpegvideo`, `mov`/`mp4`, `nut`), 5 muxers (`y4m`, `rawvideo`, `wav`, `dsf`, `nut`) |
| `src/filter` | `libavfilter`: `FilterGraph`, `scale`, `format`, `crop`, `transpose`, `hflip`, `vflip`, `negate` (SIMD), `pad` |
| `src/swscale` | `libswscale`: `ScaleContext` (CPU SIMD + Vulkan engines), `initFilter` kernels |
| `src/swresample` | `libswresample`: `SwrContext` (polyphase resampler, rematrix, SIMD conversions) |
| `src/ffi` | C-ABI (`include/ffmpeg_rs.h`): `ffrs_*` exports for `avutil`, `swscale`, `swresample`, H.264, ADPCM, G.728, DSD, BSF |
| `src/gpu` / `src/shaders` | headless Vulkan compute (`scale.comp`) |
| `src/fftools` | CLI (`-vf`, `-bsf`, `-ar`, `-ac`, `-sample_fmt`, `-s`, `-scale_algo`), `av_dump_format`, transcode loops |

## Tests

```console
$ cargo test --offline                  # full unit + C-ABI + golden test suite vs system ffmpeg 9.1
$ cargo test --offline --test golden    # bit-exact & SNR parity goldens
$ cargo test --offline --test ffi_c_abi # C-ABI & FFI verification
```
