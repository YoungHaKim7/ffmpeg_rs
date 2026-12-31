//! Image codecs (decoders & encoders) — ports of FFmpeg `libavcodec` still &
//! animated image codecs:
//!
//! - [`pnm`]: PNM family (`pbm`, `pgm`, `pgmyuv`, `ppm`, `pam`, `pfm`) dec + enc
//! - [`bmp`]: Windows/OS2 BMP dec + enc (incl. bitfields, RLE4/RLE8)
//! - [`targa`]: Truevision TARGA dec + enc (raw & RLE)
//! - [`qoi`]: Quite OK Image dec + enc
//! - [`sgi`]: Silicon Graphics Image dec + enc (raw & RLE, 8/16-bit)
//! - [`pcx`]: PC Paintbrush PCX dec + enc
//! - [`sunrast`]: Sun Rasterfile dec + enc (raw & RLE)
//! - [`xwd`]: X Window Dump dec-only
//! - [`xpm`]: X PixMap dec-only
//! - [`gif`] + [`lzw`]: GIF dec + enc + parser & LZW codec
//! - [`png`] + [`zlib_ffi`]: PNG dec + enc + parser + NEON/SSE2 DSP + dlopen zlib FFI
//! - [`mjpeg`]: MJPEG/JPEG dec (baseline/extended/progressive/lossless) + SIMD + parser

pub mod bmp;
pub mod gif;
pub mod lzw;
pub mod mjpeg;
pub mod pcx;
pub mod png;
pub mod pnm;
pub mod qoi;
pub mod sgi;
pub mod sunrast;
pub mod targa;
pub mod xpm;
pub mod xwd;
pub mod zlib_ffi;

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters},
        traits::{Decoder, Encoder},
    },
    fferror::{Error, Result},
    util::{frame::Frame, pixfmt::PixelFormat},
};

pub use bmp::{BmpDecoder, BmpEncoder};
pub use gif::{GifDecoder, GifEncoder};
pub use lzw::{LzwDecoder, LzwEncoder, LzwMode};
pub use mjpeg::MjpegDecoder;
pub use pcx::{PcxDecoder, PcxEncoder};
pub use png::{PngDecoder, PngEncoder};
pub use pnm::{PnmDecoder, PnmEncoder};
pub use qoi::{QoiDecoder, QoiEncoder};
pub use sgi::{SgiDecoder, SgiEncoder};
pub use sunrast::{SunrastDecoder, SunrastEncoder};
pub use targa::{TargaDecoder, TargaEncoder};
pub use xpm::XpmDecoder;
pub use xwd::XwdDecoder;

// ===========================================================================
// Shared RLE helpers (`libavcodec/rle.c` and `libavcodec/msrledec.c`)
// ===========================================================================

/// `ff_rle_count_pixels` (`rle.c:27`) — count consecutive equal (`same=true`)
/// or unequal (`same=false`) pixels of size `bpp`, capped at 127.
pub fn rle_count_pixels(start: &[u8], len: usize, bpp: usize, same: bool) -> usize {
    let max_c = len.min(127);
    let mut count = 1usize;
    while count < max_c {
        let prev = &start[(count - 1) * bpp..count * bpp];
        let cur = &start[count * bpp..(count + 1) * bpp];
        if same != (prev == cur) {
            if !same {
                if bpp == 1 && count + 1 < max_c && start[count] != start[count + 1] {
                    count += 1;
                    continue;
                }
                count -= 1;
            }
            break;
        }
        count += 1;
    }
    count
}

/// `ff_rle_encode` (`rle.c:52`) — returns bytes written, or `None` if `outbuf`
/// is too small.
#[allow(clippy::too_many_arguments)]
pub fn rle_encode(
    outbuf: &mut [u8],
    src: &[u8],
    bpp: usize,
    w: usize,
    add_rep: i32,
    xor_rep: i32,
    add_raw: i32,
    xor_raw: i32,
) -> Option<usize> {
    let mut out_pos = 0usize;
    let mut x = 0usize;
    while x < w {
        let ptr = &src[x * bpp..];
        let mut count = rle_count_pixels(ptr, w - x, bpp, true);
        if count > 1 {
            if out_pos + bpp + 1 > outbuf.len() {
                return None;
            }
            outbuf[out_pos] = (((count as i32) ^ xor_rep) + add_rep) as u8;
            out_pos += 1;
            outbuf[out_pos..out_pos + bpp].copy_from_slice(&ptr[..bpp]);
            out_pos += bpp;
        } else {
            count = rle_count_pixels(ptr, w - x, bpp, false);
            if out_pos + bpp * count >= outbuf.len() {
                return None;
            }
            outbuf[out_pos] = (((count as i32) ^ xor_raw) + add_raw) as u8;
            out_pos += 1;
            outbuf[out_pos..out_pos + bpp * count].copy_from_slice(&ptr[..bpp * count]);
            out_pos += bpp * count;
        }
        x += count;
    }
    Some(out_pos)
}

/// `ff_msrle_decode` (`msrledec.c`) — decode Microsoft RLE4 / RLE8 into `plane`
/// (with positive `linesize`; `top_down_rle8` handles negative-height RLE8 BMPs).
pub fn msrle_decode(
    plane: &mut [u8],
    width: usize,
    height: usize,
    linesize: usize,
    depth: u32,
    data: &[u8],
    top_down_rle8: bool,
) -> Result<()> {
    match depth {
        4 => msrle_decode_pal4(plane, width, height, linesize, data),
        8 => msrle_decode_8(plane, width, height, linesize, data, top_down_rle8),
        _ => Err(Error::InvalidData(format!(
            "unsupported MS RLE depth {depth}"
        ))),
    }
}

fn msrle_decode_pal4(
    plane: &mut [u8],
    width: usize,
    height: usize,
    linesize: usize,
    data: &[u8],
) -> Result<()> {
    let mut pos = 0usize;
    let mut pixel_ptr = 0usize;
    let mut line = height as isize - 1;

    while line >= 0 && pixel_ptr <= width {
        if pos >= data.len() {
            return Err(Error::InvalidData("MS RLE4 overrun".into()));
        }
        let rle_code = data[pos];
        pos += 1;
        if rle_code == 0 {
            if pos >= data.len() {
                return Err(Error::InvalidData("MS RLE4 escape overrun".into()));
            }
            let b = data[pos];
            pos += 1;
            match b {
                0 => {
                    line -= 1;
                    pixel_ptr = 0;
                }
                1 => return Ok(()),
                2 => {
                    if pos + 2 > data.len() {
                        return Err(Error::InvalidData("MS RLE4 delta overrun".into()));
                    }
                    pixel_ptr += data[pos] as usize;
                    line -= data[pos + 1] as isize;
                    pos += 2;
                }
                stream_byte => {
                    let odd_pixel = (stream_byte & 1) != 0;
                    let pairs = (stream_byte as usize).div_ceil(2);
                    let extra_byte = (pairs & 1) != 0;
                    if pixel_ptr + 2 * pairs - usize::from(odd_pixel) > width
                        || pos + pairs > data.len()
                    {
                        return Err(Error::InvalidData("MS RLE4 copy out of bounds".into()));
                    }
                    for i in 0..pairs {
                        let sb = data[pos];
                        pos += 1;
                        if pixel_ptr >= width {
                            break;
                        }
                        plane[(line as usize) * linesize + pixel_ptr] = sb >> 4;
                        pixel_ptr += 1;
                        if i + 1 == pairs && odd_pixel {
                            break;
                        }
                        if pixel_ptr >= width {
                            break;
                        }
                        plane[(line as usize) * linesize + pixel_ptr] = sb & 0x0F;
                        pixel_ptr += 1;
                    }
                    if extra_byte && pos < data.len() {
                        pos += 1;
                    }
                }
            }
        } else {
            if pixel_ptr + rle_code as usize > width + 1 || pos >= data.len() {
                return Err(Error::InvalidData("MS RLE4 run out of bounds".into()));
            }
            let sb = data[pos];
            pos += 1;
            for i in 0..rle_code as usize {
                if pixel_ptr >= width {
                    break;
                }
                plane[(line as usize) * linesize + pixel_ptr] =
                    if (i & 1) == 0 { sb >> 4 } else { sb & 0x0F };
                pixel_ptr += 1;
            }
        }
    }
    Ok(())
}

fn msrle_decode_8(
    plane: &mut [u8],
    width: usize,
    height: usize,
    linesize: usize,
    data: &[u8],
    top_down: bool,
) -> Result<()> {
    let mut pos = 0usize;
    let mut line = height as isize - 1;
    let mut col = 0usize;

    let row_y = |l: isize| -> usize {
        if top_down {
            (height as isize - 1 - l) as usize
        } else {
            l as usize
        }
    };

    while pos < data.len() {
        let p1 = data[pos] as usize;
        pos += 1;
        if p1 == 0 {
            if pos >= data.len() {
                break;
            }
            let p2 = data[pos] as usize;
            pos += 1;
            if p2 == 0 {
                line -= 1;
                if line < 0 {
                    return Ok(());
                }
                col = 0;
            } else if p2 == 1 {
                return Ok(());
            } else if p2 == 2 {
                if pos + 2 > data.len() {
                    return Err(Error::InvalidData("MS RLE8 delta overrun".into()));
                }
                col += data[pos] as usize;
                line -= data[pos + 1] as isize;
                pos += 2;
                if line < 0 || col >= width {
                    return Err(Error::InvalidData("MS RLE8 delta out of bounds".into()));
                }
            } else {
                if col + p2 > linesize {
                    pos = (pos + 2).min(data.len());
                    continue;
                }
                if pos + p2 > data.len() {
                    return Err(Error::InvalidData("MS RLE8 copy overrun".into()));
                }
                let y = row_y(line);
                plane[y * linesize + col..y * linesize + col + p2]
                    .copy_from_slice(&data[pos..pos + p2]);
                pos += p2;
                if (p2 & 1) != 0 && pos < data.len() {
                    pos += 1;
                }
                col += p2;
            }
        } else {
            if col + p1 > linesize || pos >= data.len() {
                continue;
            }
            let val = data[pos];
            pos += 1;
            let y = row_y(line);
            plane[y * linesize + col..y * linesize + col + p1].fill(val);
            col += p1;
        }
    }
    Ok(())
}

// ===========================================================================
// Codec factory & probe helpers
// ===========================================================================

/// Instantiate an image decoder for `codec_id` if supported.
pub fn create_image_decoder(codec_id: CodecId) -> Option<Box<dyn Decoder>> {
    match codec_id {
        CodecId::Pbm
        | CodecId::Pgm
        | CodecId::Pgmyuv
        | CodecId::Ppm
        | CodecId::Pam
        | CodecId::Pfm => Some(Box::new(PnmDecoder::new(codec_id))),
        CodecId::Bmp => Some(Box::new(BmpDecoder::new())),
        CodecId::Targa => Some(Box::new(TargaDecoder::new())),
        CodecId::Qoi => Some(Box::new(QoiDecoder::new())),
        CodecId::Sgi => Some(Box::new(SgiDecoder::new())),
        CodecId::Pcx => Some(Box::new(PcxDecoder::new())),
        CodecId::Sunrast => Some(Box::new(SunrastDecoder::new())),
        CodecId::Xwd => Some(Box::new(XwdDecoder::new())),
        CodecId::Xpm => Some(Box::new(XpmDecoder::new())),
        CodecId::Gif => Some(Box::new(GifDecoder::new())),
        CodecId::Png => Some(Box::new(PngDecoder::new())),
        CodecId::Mjpeg => Some(Box::new(MjpegDecoder::new())),
        _ => None,
    }
}

/// Instantiate an image encoder for `codec_id` if supported.
pub fn create_image_encoder(codec_id: CodecId) -> Option<Box<dyn Encoder>> {
    match codec_id {
        CodecId::Pbm
        | CodecId::Pgm
        | CodecId::Pgmyuv
        | CodecId::Ppm
        | CodecId::Pam
        | CodecId::Pfm => Some(Box::new(PnmEncoder::new(codec_id))),
        CodecId::Bmp => Some(Box::new(BmpEncoder::new())),
        CodecId::Targa => Some(Box::new(TargaEncoder::new())),
        CodecId::Qoi => Some(Box::new(QoiEncoder::new())),
        CodecId::Sgi => Some(Box::new(SgiEncoder::new())),
        CodecId::Pcx => Some(Box::new(PcxEncoder::new())),
        CodecId::Sunrast => Some(Box::new(SunrastEncoder::new())),
        CodecId::Gif => Some(Box::new(GifEncoder::new())),
        CodecId::Png => Some(Box::new(PngEncoder::new())),
        _ => None,
    }
}

/// Supported pixel formats for each image encoder (ordered by FFmpeg preference
/// from each encoder's `CODEC_PIXFMTS(...)` list).
pub fn supported_encoder_pix_fmts(codec_id: CodecId) -> &'static [PixelFormat] {
    match codec_id {
        CodecId::Ppm => &[PixelFormat::Rgb24, PixelFormat::Rgb48be],
        CodecId::Pgm => &[PixelFormat::Gray8, PixelFormat::Gray16be],
        CodecId::Pgmyuv => &[PixelFormat::Yuv420p, PixelFormat::Yuv420p16be],
        CodecId::Pbm => &[PixelFormat::Monowhite],
        CodecId::Pam => &[
            PixelFormat::Rgb24,
            PixelFormat::Rgba,
            PixelFormat::Rgb48be,
            PixelFormat::Rgba64be,
            PixelFormat::Gray8,
            PixelFormat::Ya8,
            PixelFormat::Gray16be,
            PixelFormat::Ya16be,
            PixelFormat::Monoblack,
        ],
        CodecId::Pfm => &[
            PixelFormat::Gbrpf32le,
            PixelFormat::Grayf32le,
            PixelFormat::Gbrpf32be,
            PixelFormat::Grayf32be,
        ],
        CodecId::Bmp => &[
            PixelFormat::Bgra,
            PixelFormat::Bgr24,
            PixelFormat::Rgb565le,
            PixelFormat::Rgb555le,
            PixelFormat::Rgb444le,
            PixelFormat::Rgb8,
            PixelFormat::Bgr8,
            PixelFormat::Rgb4Byte,
            PixelFormat::Bgr4Byte,
            PixelFormat::Gray8,
            PixelFormat::Pal8,
            PixelFormat::Monoblack,
        ],
        CodecId::Targa => &[
            PixelFormat::Bgr24,
            PixelFormat::Bgra,
            PixelFormat::Rgb555le,
            PixelFormat::Gray8,
            PixelFormat::Pal8,
        ],
        CodecId::Qoi => &[PixelFormat::Rgba, PixelFormat::Rgb24],
        CodecId::Sgi => &[
            PixelFormat::Rgb24,
            PixelFormat::Rgba,
            PixelFormat::Rgb48le,
            PixelFormat::Rgb48be,
            PixelFormat::Rgba64le,
            PixelFormat::Rgba64be,
            PixelFormat::Gray16le,
            PixelFormat::Gray16be,
            PixelFormat::Gray8,
        ],
        CodecId::Pcx => &[
            PixelFormat::Rgb24,
            PixelFormat::Rgb8,
            PixelFormat::Bgr8,
            PixelFormat::Rgb4Byte,
            PixelFormat::Bgr4Byte,
            PixelFormat::Gray8,
            PixelFormat::Pal8,
            PixelFormat::Monoblack,
        ],
        CodecId::Sunrast => &[
            PixelFormat::Bgr24,
            PixelFormat::Pal8,
            PixelFormat::Gray8,
            PixelFormat::Monowhite,
        ],
        CodecId::Gif => &[
            PixelFormat::Rgb8,
            PixelFormat::Bgr8,
            PixelFormat::Rgb4Byte,
            PixelFormat::Bgr4Byte,
            PixelFormat::Gray8,
            PixelFormat::Pal8,
        ],
        CodecId::Png => &[
            PixelFormat::Rgb24,
            PixelFormat::Rgba,
            PixelFormat::Rgb48be,
            PixelFormat::Rgba64be,
            PixelFormat::Pal8,
            PixelFormat::Gray8,
            PixelFormat::Ya8,
            PixelFormat::Gray16be,
            PixelFormat::Ya16be,
            PixelFormat::Monoblack,
        ],
        _ => &[],
    }
}

/// Decode one packet using the matching image decoder to populate stream
/// `CodecParameters` during `avformat_find_stream_info`.
pub fn probe_image_frame_info(par: &mut CodecParameters, pkt: &Packet) -> Result<Option<Frame>> {
    let Some(mut dec) = create_image_decoder(par.codec_id) else {
        return Ok(None);
    };
    dec.init(par)?;
    dec.send_packet(Some(pkt))?;
    match dec.receive_frame() {
        Ok(frame) => {
            par.width = frame.width;
            par.height = frame.height;
            par.format = frame.format;
            if frame.color_range != crate::util::color::ColorRange::Unspecified {
                par.color_range = frame.color_range;
            }
            if frame.color_trc != crate::util::color::ColorTrc::Unspecified {
                par.color_trc = frame.color_trc;
            }
            if frame.color_space != crate::util::color::ColorSpace::Unspecified {
                par.color_space = frame.color_space;
            }
            if frame.sample_aspect_ratio.num > 0 && frame.sample_aspect_ratio.den > 0 {
                par.sample_aspect_ratio = frame.sample_aspect_ratio;
            }
            Ok(Some(frame))
        }
        Err(Error::Again) => Ok(None),
        Err(e) => Err(e),
    }
}
