//! BMP (Windows / OS/2 bitmap) decoder & encoder — port of
//! `FFmpeg/libavcodec/bmp.c` and `bmpenc.c`.

use crate::{
    NOPTS,
    codec::{
        packet::{Packet, PacketFlags},
        params::CodecParameters,
        traits::{Decoder, Encoder},
    },
    fferror::{Error, Result},
    util::{
        frame::{Frame, PictureType},
        imgutils,
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

use super::msrle_decode;

const BMP_RGB: u32 = 0;
const BMP_RLE8: u32 = 1;
const BMP_RLE4: u32 = 2;
const BMP_BITFIELDS: u32 = 3;

#[inline]
fn rl16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn rl24(b: &[u8], off: usize) -> u32 {
    (b[off] as u32) | ((b[off + 1] as u32) << 8) | ((b[off + 2] as u32) << 16)
}
#[inline]
fn rl32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// `ff_bmp_decoder`.
#[derive(Debug, Default)]
pub struct BmpDecoder {
    pending: Option<Frame>,
    eof: bool,
}

impl BmpDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for BmpDecoder {
    fn init(&mut self, _params: &CodecParameters) -> Result<()> {
        self.pending = None;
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
        let buf = &pkt.data;
        if buf.len() < 26 || buf[0] != b'B' || buf[1] != b'M' {
            return Err(Error::InvalidData("invalid BMP header".into()));
        }

        let mut fsize = rl32(buf, 2) as usize;
        if buf.len() < fsize {
            fsize = buf.len();
        }
        let hsize = rl32(buf, 10) as usize;
        let ihsize = rl32(buf, 14) as usize;
        if ihsize + 14 > hsize || hsize > buf.len() {
            return Err(Error::InvalidData("invalid BMP header size".into()));
        }
        if fsize == 14 || fsize == ihsize + 14 {
            fsize = buf.len().saturating_sub(2);
        }
        if fsize <= hsize {
            return Err(Error::InvalidData("BMP file size <= header size".into()));
        }

        let (width_i, height_i, pos_after_wh) = match ihsize {
            40 | 56 | 64 | 108 | 124 => {
                if buf.len() < 34 {
                    return Err(Error::InvalidData("truncated WinDIB BMP header".into()));
                }
                (rl32(buf, 18) as i32, rl32(buf, 22) as i32, 26usize)
            }
            12 => (rl16(buf, 18) as i32, rl16(buf, 20) as i32, 22usize),
            _ => {
                return Err(Error::Unsupported(format!(
                    "unsupported BMP info header size {ihsize}"
                )));
            }
        };

        let planes = rl16(buf, pos_after_wh);
        if planes != 1 {
            return Err(Error::InvalidData("invalid BMP planes != 1".into()));
        }
        let depth = rl16(buf, pos_after_wh + 2) as u32;
        let comp = if ihsize >= 40 {
            rl32(buf, pos_after_wh + 4)
        } else {
            BMP_RGB
        };
        if !matches!(comp, BMP_RGB | BMP_BITFIELDS | BMP_RLE4 | BMP_RLE8) {
            return Err(Error::InvalidData(format!(
                "unsupported BMP compression {comp}"
            )));
        }

        let mut rgb = [0u32; 3];
        let mut alpha_mask = 0u32;
        if comp == BMP_BITFIELDS {
            let moff = pos_after_wh + 28;
            if moff + 12 > buf.len() {
                return Err(Error::InvalidData("truncated BMP bitfields".into()));
            }
            rgb[0] = rl32(buf, moff);
            rgb[1] = rl32(buf, moff + 4);
            rgb[2] = rl32(buf, moff + 8);
            if ihsize > 40 && moff + 16 <= buf.len() {
                alpha_mask = rl32(buf, moff + 12);
            }
        }

        if width_i <= 0 || height_i == 0 {
            return Err(Error::InvalidData("invalid BMP dimensions".into()));
        }
        let width = width_i as u32;
        let height = height_i.unsigned_abs();
        let top_down = height_i < 0;
        imgutils::check_size(width, height)?;

        let pix_fmt = match depth {
            32 => {
                if comp == BMP_BITFIELDS {
                    match rgb {
                        [0xFF00_0000, 0x00FF_0000, 0x0000_FF00] => {
                            if alpha_mask != 0 {
                                PixelFormat::Abgr
                            } else {
                                PixelFormat::ZeroBgr
                            }
                        }
                        [0x00FF_0000, 0x0000_FF00, 0x0000_00FF] => {
                            if alpha_mask != 0 {
                                PixelFormat::Bgra
                            } else {
                                PixelFormat::Bgr0
                            }
                        }
                        [0x0000_FF00, 0x00FF_0000, 0xFF00_0000] => {
                            if alpha_mask != 0 {
                                PixelFormat::Argb
                            } else {
                                PixelFormat::ZeroRgb
                            }
                        }
                        [0x0000_00FF, 0x0000_FF00, 0x00FF_0000] => {
                            if alpha_mask != 0 {
                                PixelFormat::Rgba
                            } else {
                                PixelFormat::Rgb0
                            }
                        }
                        _ => {
                            return Err(Error::InvalidArgument(
                                "unknown 32-bit BMP bitfields".into(),
                            ));
                        }
                    }
                } else {
                    PixelFormat::Bgra
                }
            }
            24 => PixelFormat::Bgr24,
            16 => {
                if comp == BMP_RGB {
                    PixelFormat::Rgb555le
                } else if comp == BMP_BITFIELDS {
                    match rgb {
                        [0xF800, 0x07E0, 0x001F] => PixelFormat::Rgb565le,
                        [0x7C00, 0x03E0, 0x001F] => PixelFormat::Rgb555le,
                        [0x0F00, 0x00F0, 0x000F] => PixelFormat::Rgb444le,
                        _ => {
                            return Err(Error::InvalidArgument(
                                "unknown 16-bit BMP bitfields".into(),
                            ));
                        }
                    }
                } else {
                    return Err(Error::InvalidData("invalid 16-bit BMP compression".into()));
                }
            }
            8 => {
                if hsize > ihsize + 14 {
                    PixelFormat::Pal8
                } else {
                    PixelFormat::Gray8
                }
            }
            1 | 4 => {
                if hsize > ihsize + 14 {
                    PixelFormat::Pal8
                } else {
                    return Err(Error::InvalidData("missing palette for 1/4-bpp BMP".into()));
                }
            }
            _ => return Err(Error::InvalidData(format!("unsupported BMP depth {depth}"))),
        };

        let dsize = buf.len() - hsize;
        let mut n = (((width as usize) * (depth as usize) + 31) / 8) & !3;
        if n * (height as usize) > dsize && comp != BMP_RLE4 && comp != BMP_RLE8 {
            n = ((width as usize) * (depth as usize)).div_ceil(8);
            if n * (height as usize) > dsize {
                return Err(Error::InvalidData("BMP pixel data too small".into()));
            }
        }

        let mut frame = Frame::alloc(pix_fmt, width, height)?;
        frame.pict_type = PictureType::I;
        frame.copy_packet_props(pkt);

        // Fill palette for PAL8.
        if pix_fmt == PixelFormat::Pal8 {
            let mut colors = 1usize << depth;
            if ihsize >= 36 && buf.len() >= 50 {
                let t = rl32(buf, 46) as i32;
                if t > 0 && (t as usize) <= (1usize << depth) {
                    colors = t as usize;
                }
            } else {
                colors = ((hsize - ihsize - 14) / 3).min(256);
            }
            let pal_off = 14 + ihsize;
            let pal_bytes = frame.palette_mut().unwrap();
            pal_bytes.fill(0);
            if hsize - ihsize - 14 < (colors << 2) {
                if hsize - ihsize - 14 < colors * 3 {
                    return Err(Error::InvalidData(
                        "BMP palette does not fit in header".into(),
                    ));
                }
                for i in 0..colors {
                    let v = (0xFFu32 << 24) | rl24(buf, pal_off + i * 3);
                    pal_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
                }
            } else {
                for i in 0..colors {
                    let v = (0xFFu32 << 24) | rl32(buf, pal_off + i * 4);
                    pal_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
                }
            }
        }

        let data = &buf[hsize..];
        let w = width as usize;
        let h = height as usize;
        let ls = frame.linesize(0);

        if comp == BMP_RLE4 || comp == BMP_RLE8 {
            frame.plane_mut(0).fill(0);
            msrle_decode(
                frame.plane_mut(0),
                w,
                h,
                ls,
                depth,
                data,
                comp == BMP_RLE8 && top_down,
            )?;
        } else {
            let plane = frame.plane_mut(0);
            for i in 0..h {
                let dst_y = if top_down { i } else { h - 1 - i };
                let row = &mut plane[dst_y * ls..dst_y * ls + ls];
                let srow = &data[i * n..i * n + n];
                match depth {
                    1 => {
                        for j in 0..(w >> 3) {
                            let b = srow[j];
                            row[j * 8] = b >> 7;
                            row[j * 8 + 1] = (b >> 6) & 1;
                            row[j * 8 + 2] = (b >> 5) & 1;
                            row[j * 8 + 3] = (b >> 4) & 1;
                            row[j * 8 + 4] = (b >> 3) & 1;
                            row[j * 8 + 5] = (b >> 2) & 1;
                            row[j * 8 + 6] = (b >> 1) & 1;
                            row[j * 8 + 7] = b & 1;
                        }
                        for j in 0..(w & 7) {
                            row[(w & !7) + j] = (srow[w >> 3] >> (7 - j)) & 1;
                        }
                    }
                    4 => {
                        for (j, &b) in srow.iter().enumerate().take(n) {
                            let x0 = j * 2;
                            if x0 < w {
                                row[x0] = (b >> 4) & 0xF;
                            }
                            if x0 + 1 < w {
                                row[x0 + 1] = b & 0xF;
                            }
                        }
                    }
                    8 | 24 | 32 => {
                        let copy_w = ls.min(n);
                        row[..copy_w].copy_from_slice(&srow[..copy_w]);
                    }
                    16 => {
                        for j in 0..w {
                            let v = rl16(srow, j * 2);
                            row[j * 2..j * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }

        // FFmpeg converts all-zero-alpha 32-bit BGRA BMPs to BGR0.
        if frame.format == PixelFormat::Bgra {
            let plane = frame.plane(0);
            let mut has_alpha = false;
            'scan: for y in 0..h {
                for x in 0..w {
                    if plane[y * ls + x * 4 + 3] != 0 {
                        has_alpha = true;
                        break 'scan;
                    }
                }
            }
            if !has_alpha {
                frame.format = PixelFormat::Bgr0;
            }
        }

        self.pending = Some(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.pending.take() {
            Some(f) => Ok(f),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}

/// `ff_bmp_encoder`.
#[derive(Debug, Default)]
pub struct BmpEncoder {
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl BmpEncoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Encoder for BmpEncoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        self.time_base = if params.framerate.num > 0 {
            params.framerate.inv()
        } else {
            Rational::new(1, 25)
        };
        self.pending = None;
        self.eof = false;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        let Some(frame) = frame else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }

        let bit_count: u16 = match frame.format {
            PixelFormat::Bgra => 32,
            PixelFormat::Bgr24 => 24,
            PixelFormat::Rgb555le | PixelFormat::Rgb565le | PixelFormat::Rgb444le => 16,
            PixelFormat::Rgb8
            | PixelFormat::Bgr8
            | PixelFormat::Rgb4Byte
            | PixelFormat::Bgr4Byte
            | PixelFormat::Gray8
            | PixelFormat::Pal8 => 8,
            PixelFormat::Monoblack => 1,
            other => {
                return Err(Error::Unsupported(format!(
                    "BMP encoder does not support pixel format '{}'",
                    other.name()
                )));
            }
        };

        let mut compression = BMP_RGB;
        let mut pal_vec: Vec<u32> = Vec::new();
        match frame.format {
            PixelFormat::Rgb444le => {
                compression = BMP_BITFIELDS;
                pal_vec.extend_from_slice(&[0x0F00, 0x00F0, 0x000F]);
            }
            PixelFormat::Rgb565le => {
                compression = BMP_BITFIELDS;
                pal_vec.extend_from_slice(&[0xF800, 0x07E0, 0x001F]);
            }
            PixelFormat::Rgb8
            | PixelFormat::Bgr8
            | PixelFormat::Rgb4Byte
            | PixelFormat::Bgr4Byte
            | PixelFormat::Gray8 => {
                let mut pal = [0u32; 256];
                imgutils::set_systematic_pal2(&mut pal, frame.format)?;
                pal_vec.extend_from_slice(&pal);
            }
            PixelFormat::Pal8 => {
                let pal_bytes = frame
                    .palette()
                    .ok_or_else(|| Error::InvalidData("PAL8 frame missing palette".into()))?;
                for chunk in pal_bytes.as_chunks::<4>().0.iter().take(256) {
                    pal_vec.push(u32::from_ne_bytes(*chunk));
                }
            }
            PixelFormat::Monoblack => {
                pal_vec.extend_from_slice(&[0x0000_0000, 0x00FF_FFFF]);
            }
            _ => {}
        }

        let w = frame.width as usize;
        let h = frame.height as usize;
        let n_bytes_per_row = (w * bit_count as usize + 7) >> 3;
        let pad_bytes_per_row = (4 - (n_bytes_per_row & 3)) & 3;
        let n_bytes_image = h * (n_bytes_per_row + pad_bytes_per_row);
        let hsize = 14 + 40 + pal_vec.len() * 4;
        let n_bytes = hsize + n_bytes_image;

        let mut out = Vec::with_capacity(n_bytes);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&(n_bytes as u32).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(hsize as u32).to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&frame.width.to_le_bytes());
        out.extend_from_slice(&frame.height.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&bit_count.to_le_bytes());
        out.extend_from_slice(&compression.to_le_bytes());
        out.extend_from_slice(&(n_bytes_image as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for &c in &pal_vec {
            out.extend_from_slice(&(c & 0x00FF_FFFF).to_le_bytes());
        }

        let ls = frame.linesize(0);
        let plane = frame.plane(0);
        for y in (0..h).rev() {
            out.extend_from_slice(&plane[y * ls..y * ls + n_bytes_per_row]);
            out.resize(out.len() + pad_bytes_per_row, 0);
        }

        let mut pkt = Packet::from_vec(out);
        pkt.pts = if frame.pts != NOPTS { frame.pts } else { 0 };
        pkt.dts = pkt.pts;
        pkt.duration = if frame.duration > 0 {
            frame.duration
        } else {
            1
        };
        pkt.time_base = if frame.time_base.num > 0 {
            frame.time_base
        } else {
            self.time_base
        };
        pkt.flags = PacketFlags::KEY;
        self.pending = Some(pkt);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.pending.take() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}
