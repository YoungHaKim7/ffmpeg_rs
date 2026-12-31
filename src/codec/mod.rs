//! `libavcodec` — decode, encode, and bitstream filtering layer.
//!
//! Port map:
//!
//! | FFmpeg | here | status |
//! |---|---|---|
//! | `packet.h` + `packet_internal.h` | [`packet`] | `Packet`, `PacketFlags`, `PacketSideData` (44 handles) |
//! | `codec_par.h` | [`params`] | video + audio `CodecParameters` + `coded_side_data` |
//! | `codec_internal.h` (`FFCodec`) | [`traits`] | send/receive video & audio codec traits |
//! | `rawdec.c` + `rawenc.c` | [`rawvideo`] | uncompressed video dec/enc |
//! | `h264dec.c` (Baseline/Main/High) | [`video::h264`] | CAVLC+CABAC, B-frames, 8×8+CQM, deblock, MMCO, SIMD |
//! | `mpeg12dec.c` | [`video::mpeg2`] | MPEG-1/2 video decoder + NEON/SSE2 IDCT & MC |
//! | `mjpegdec.c` + `mjpeg_parser.c` | [`video::image::mjpeg`] | MJPEG/JPEG dec (seq/prog/lossless) + SIMD + parser |
//! | `png{dec,enc,_parser}.c` + `pngdsp.c` | [`video::image::png`] | PNG dec/enc/parser + NEON/SSE2 DSP + dlopen `zlib` FFI |
//! | `gif{dec,enc,_parser}.c` + `lzw*.c` | [`video::image::gif`] | GIF dec/enc/parser + GIF/TIFF LZW dec/enc |
//! | `pnm`/`bmp`/`targa`/`qoi`/`sgi`/`pcx`/`sunrast`/`xwd`/`xpm` | [`video::image`] | 9 still-image codecs (7 dec+enc, 2 dec-only) |
//! | `pcm.c` | [`audio::pcm`] | PCM U8/S16/S24/S32/F32/F64 + G.711 A-law/µ-law |
//! | `adpcm.c` + `adpcm_data.c` | [`audio::adpcm`] | all 59 ADPCM decoders (incl. 8.0/9.1 Xbox/Citrix/Rhetorex) |
//! | `g728dec.c` (8.0) | [`audio::g728`] | ITU-T G.728 LD-CELP decoder + NEON/SSE2 synthesis |
//! | `dsddec.c` + `dsdenc.c` (9.1) | [`audio::dsd`] | 4 DSD decoders + 9.1 `dsd_msbf`/planar encoder + SIMD `dsd2pcm` |
//! | `mpegaudiodec` / `aacdec` / `flacdec` / `ac3dec` | [`audio`] | MP1/MP2/MP3, AAC-LC, lossless FLAC, AC-3 |
//! | `bsf.c` + `bsfgraph.c` (9.1) | [`bsf`] | classic `BsfList` + 9.1 `BsfGraph` + `null`/`trim`/`side_data`/`jpegapp` |

pub mod audio;
pub mod bsf;
pub mod packet;
pub mod params;
pub mod rawvideo;
pub mod traits;
pub mod video;

pub use bsf::{BsfContext, BsfGraph, BsfList};
pub use packet::{Packet, PacketFlags, PacketSideData, PacketSideDataType};
pub use params::{CodecId, CodecParameters, FieldOrder, MediaType};
pub use rawvideo::{RawVideoDecoder, RawVideoEncoder};
