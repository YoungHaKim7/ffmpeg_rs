# ffmpeg_rs

<p align="center">
  <!-- Rust version -->
  <a href="https://www.rust-lang.org/" rel="nofollow noopener noreferrer">
    <img src="https://img.shields.io/badge/Rust-1.101.0+-orange.svg" alt="Rust">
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
* **Image codecs & parsers (`libavcodec`)**: **MJPEG/JPEG** decoder (`SOF0`/`SOF1` sequential, `SOF2` progressive DC/AC/refinement, `SOF3` lossless RCT/YUV, restart intervals, `APP0`/`APP14`/`COM`, dual-arch NEON/SSE2 `simple_idct` + `0xFF` scan + 2× upsampling + `mjpeg_parser`), **PNG** dec/enc/parser (runtime `dlopen`/`dlsym` `libz` FFI, dual-arch NEON/SSE2 `add_bytes_l2`/`add_paeth_prediction`/`diff_bytes`, Adam7 interlacing, all 10 pixel formats & 6 predictors), **GIF** dec/enc/parser + **LZW** (`lzw.c`/`lzwenc.c`), **PNM family** (`pbm`/`pgm`/`pgmyuv`/`ppm`/`pam`/`pfm`), **BMP** (incl. bitfields, RLE4/RLE8), **TARGA**, **QOI**, **SGI**, **PCX**, **Sun Raster** (all dec+enc), plus **XWD** & **XPM** (dec).
* **Pixel formats (`libavutil`)**: 70 pixel formats with literal `pixdesc.c` descriptors (incl. `pal8`, `rgb8`/`bgr8`, `monob`/`monow`, `rgb48*`/`rgba64*`, `gray16*`, `ya8`/`ya16*`, `yuvj*`, `rgb555`/`565`, `rgb0`/`bgr0`/`0rgb`/`0bgr`, `grayf32*`/`gbrpf32*`), palette plane allocation, and bitstream-packed geometry.
* **Audio codecs**: PCM (`u8`/`s16`/`s24`/`s32`/`f32`/`f64` LE/BE + **G.711 A-law/µ-law**), **ADPCM family** (all 59 decoders from `adpcm.c`, including FFmpeg 8.0/9.1 **IMA Xbox**, **IMA Citrix**, **Rhetorex**, **Sanyo**), **ITU-T G.728** LD-CELP (8.0, dual-arch SIMD synthesis + optional ITU-T §4.2 SIMD adaptive postfilter), **DSD** (4 decoders + 9.1 `dsd_msbf`/planar encoder + dual-arch NEON/SSSE3/SSE2 SIMD `dsd2pcm` & bit-reversal), **MP1/MP2/MP3**, **AAC-LC**, **FLAC** (lossless), **AC-3**.
* **Bitstream filters (`libavcodec/bsf`)**: Classic `BsfContext`/`BsfList` (`bsf.c`) + **FFmpeg 9.1 `BsfGraph`** (`bsfgraph.c`), built-in `null`, `trim` (PTS/DTS/index/ms bounds, sample-accurate audio `AV_PKT_DATA_SKIP_SAMPLES`, video keyframe preroll), `side_data` (`remove`/`select` across all 44 FFmpeg 9.1 side-data handles), and `jpegapp` (MJPEG sidecar APP0..APP15 injection/replacement), wired to CLI `-c copy` and `-bsf` / `-bsf:v` / `-bsf:a`.
* **Containers (`libavformat`)**: 33 demuxers (`y4m`, `rawvideo`, `wav`, `mp3`, `aac`, `flac`, `ac3`, `g728`, `dsf`, `sacd`, `h264`, `mpegvideo`, `mov`/`mp4`/`m4a`, `nut`, `gif`, `mjpeg`, `image2`, `image2pipe`, and 15 `*_pipe` image pipe demuxers with literal `img2dec.c` probes) and 8 muxers (`y4m`, `rawvideo`, `wav`, `dsf`, `nut`, `gif`, `image2`, `image2pipe`).
* **Filters (`libavfilter`)**: `FilterGraph` with `buffer`/`buffersink`, `null`, `scale`, `format`, `crop`, `transpose`, `hflip`, `vflip`, `negate` (NEON/SSE2 SIMD), `pad`.
* **Scaling & Resampling**: `libswscale` (CPU SIMD + Vulkan compute; nearest/bilinear/bicubic/area/gauss/sinc/lanczos/spline + image pixel-format converter) and `libswresample` (Kaiser polyphase resampler, rematrixing, SIMD format conversion).
* **C-ABI (`src/ffi/mod.rs` + `include/ffmpeg_rs.h`)**: `ffrs_*` `extern "C"` exports for `libavutil` (incl. pixel formats & `imgutils`), `libswscale`, `libswresample`, H.264, ADPCM, G.728, DSD, BSF (classic + 9.1 graph API), `image2` filename helpers, PNG SIMD DSP, runtime `zlib` FFI, and one-shot image decode/encode.

```console
$ cargo run -- -i in.y4m -vf "crop=iw/2:ih/2,negate,pad=iw+16:ih+16:8:8" -bsf:v "trim=start=2:start_type=pkt_index:end=6:end_type=pkt_index" out.y4m -y
$ cargo run -- -i in.y4m -frames:v 5 frame_%03d.png -y
$ cargo run -- -i in.jpg -c:v targa out.tga -y
$ cargo run -- -i in.wav -f dsf out.dsf -y
$ cargo run -- -f sacd -i disc.iso -sample_fmt flt out.wav -y
```

## Layout

| module | ports |
|---|---|
| `src/util` | `libavutil`: `Rational`, math, CPU flags, 64B-aligned SIMD heap, `FloatDspContext` (NEON/SSE/AVX2+FMA3), 70 `PixelFormat`s + `pixdesc`/`imgutils`, `SampleFormat`, `ChannelLayout`, `Frame`, `AudioFrame` |
| `src/codec` | `libavcodec`: `Packet` + 44 `PacketSideData` types, H.264 High, MPEG-1/2, 12 image codecs + parsers (MJPEG/PNG/GIF+LZW/PNM/BMP/TARGA/QOI/SGI/PCX/Sunrast/XWD/XPM), PCM/G.711, 59-codec ADPCM, G.728, DSD dec/enc, MP3, AAC, FLAC, AC-3, BSF (`bsf.c` + 9.1 `bsfgraph.c`) |
| `src/format` | `libavformat`: `IoContext`, 33 demuxers (`y4m`, `rawvideo`, `wav`, `mp3`, `aac`, `flac`, `ac3`, `g728`, `dsf`, `sacd`, `h264`, `mpegvideo`, `mov`/`mp4`, `nut`, `gif`, `mjpeg`, `image2`, `image2pipe`, `*_pipe`), 8 muxers (`y4m`, `rawvideo`, `wav`, `dsf`, `nut`, `gif`, `image2`, `image2pipe`) |
| `src/filter` | `libavfilter`: `FilterGraph`, `scale`, `format`, `crop`, `transpose`, `hflip`, `vflip`, `negate` (SIMD), `pad` |
| `src/swscale` | `libswscale`: `ScaleContext` (CPU SIMD + Vulkan engines), `initFilter` kernels, image pixel-format conversion |
| `src/swresample` | `libswresample`: `SwrContext` (polyphase resampler, rematrix, SIMD conversions) |
| `src/ffi` | C-ABI (`include/ffmpeg_rs.h`): `ffrs_*` exports for `avutil`, `swscale`, `swresample`, H.264, ADPCM, G.728, DSD, BSF, `image2`, PNG SIMD DSP, `zlib`, image dec/enc |
| `src/gpu` / `src/shaders` | headless Vulkan compute (`scale.comp`) |
| `src/fftools` | CLI (`-c:v`, `-vf`, `-bsf`, `-ar`/`-ac`/`-sample_fmt`, `-s`, `-scale_algo`, `image2` options, encoder pix_fmt negotiation), `av_dump_format`, transcode loops |

## Tests

```console
$ cargo test --offline                      # full unit + C-ABI + golden test suite vs system ffmpeg 9.1
$ cargo test --offline --test golden        # bit-exact & SNR parity goldens (video/audio/filter/BSF)
$ cargo test --offline --test image_codecs  # bit-exact image codec, parser, image2, GIF, PNG, MJPEG, & CLI goldens
$ cargo test --offline --test ffi_c_abi     # C-ABI & C11 compiler/linker verification
```
