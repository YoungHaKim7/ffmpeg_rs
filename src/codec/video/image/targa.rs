//! Truevision Targa (`.tga`) decoder & encoder — port of
//! `FFmpeg/libavcodec/targa.c` and `targaenc.c`.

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

use super::rle_encode;

const TGA_NODATA: u8 = 0;
const TGA_PAL: u8 = 1;
const TGA_RGB: u8 = 2;
const TGA_BW: u8 = 3;
const TGA_RLE: u8 = 8;

const TGA_RIGHTTOLEFT: u8 = 0x10;
const TGA_TOPTOBOTTOM: u8 = 0x20;
const TGA_INTERLEAVE2: u8 = 0x40;
const TGA_INTERLEAVE4: u8 = 0x80;

fn advance_y(y: &mut usize, h: usize, interleave: usize) -> bool {
    *y += interleave;
    if *y < h {
        true
    } else {
        *y = (*y + 1) & (interleave - 1);
        *y != 0 && *y < h
    }
}

/// `ff_targa_decoder`.
#[derive(Debug, Default)]
pub struct TargaDecoder {
    pending: Option<Frame>,
    eof: bool,
}

impl TargaDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for TargaDecoder {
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
        if buf.len() < 18 {
            return Err(Error::InvalidData("TGA packet too small".into()));
        }

        let idlen = buf[0] as usize;
        let pal_flag = buf[1];
        let compr = buf[2];
        let mut first_clr = u16::from_le_bytes([buf[3], buf[4]]) as usize;
        let mut colors = u16::from_le_bytes([buf[5], buf[6]]) as usize;
        let mut csize = buf[7] as usize;
        let w = u16::from_le_bytes([buf[12], buf[13]]) as u32;
        let h = u16::from_le_bytes([buf[14], buf[15]]) as u32;
        let bpp = buf[16] as usize;
        let flags = buf[17];

        if pal_flag == 0 && (first_clr != 0 || colors != 0 || csize != 0) {
            first_clr = 0;
            colors = 0;
            csize = 0;
        }
        let mut pos = 18usize;
        if buf.len() - pos < idlen + 2 * colors {
            return Err(Error::InvalidData("truncated TGA header/id".into()));
        }
        pos += idlen;

        let pix_fmt = match bpp {
            8 => {
                if (compr & !TGA_RLE) == TGA_BW {
                    PixelFormat::Gray8
                } else {
                    PixelFormat::Pal8
                }
            }
            15 | 16 => PixelFormat::Rgb555le,
            24 => PixelFormat::Bgr24,
            32 => PixelFormat::Bgra,
            _ => return Err(Error::InvalidData(format!("unsupported TGA bpp {bpp}"))),
        };

        if colors > 0 && colors + first_clr > 256 {
            return Err(Error::InvalidData("invalid TGA palette range".into()));
        }
        imgutils::check_size(w, h)?;
        if (compr & !TGA_RLE) == TGA_NODATA {
            return Ok(());
        }

        let depth = (bpp + 1) >> 3;
        let w_u = w as usize;
        let h_u = h as usize;
        let img_row = w_u * depth;

        let mut frame = Frame::alloc(pix_fmt, w, h)?;
        frame.pict_type = PictureType::I;
        frame.copy_packet_props(pkt);

        if colors > 0 {
            let pal_sample_size = match csize {
                32 => 4usize,
                24 => 3,
                15 | 16 => 2,
                _ => {
                    return Err(Error::InvalidData(format!(
                        "unsupported TGA palette depth {csize}"
                    )));
                }
            };
            let pal_size = colors * pal_sample_size;
            if buf.len() - pos < pal_size {
                return Err(Error::InvalidData("truncated TGA palette".into()));
            }
            if pix_fmt == PixelFormat::Pal8 {
                let pal = frame.palette_mut().unwrap();
                for t in 0..colors {
                    let argb: u32 = match pal_sample_size {
                        4 => {
                            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                        }
                        3 => {
                            (0xFFu32 << 24)
                                | (buf[pos] as u32)
                                | ((buf[pos + 1] as u32) << 8)
                                | ((buf[pos + 2] as u32) << 16)
                        }
                        2 => {
                            let mut v = u16::from_le_bytes([buf[pos], buf[pos + 1]]) as u32;
                            v = ((v & 0x7C00) << 9) | ((v & 0x03E0) << 6) | ((v & 0x001F) << 3);
                            v |= (v & 0x00E0_E0E0) >> 5;
                            (0xFFu32 << 24) | v
                        }
                        _ => unreachable!(),
                    };
                    pos += pal_sample_size;
                    let idx = (first_clr + t) * 4;
                    pal[idx..idx + 4].copy_from_slice(&argb.to_ne_bytes());
                }
            } else {
                pos += pal_size;
            }
        }

        let top_down = (flags & TGA_TOPTOBOTTOM) != 0;
        let interleave = if (flags & TGA_INTERLEAVE2) != 0 {
            2
        } else if (flags & TGA_INTERLEAVE4) != 0 {
            4
        } else {
            1
        };

        let ls = frame.linesize(0);
        let plane = frame.plane_mut(0);

        if (compr & TGA_RLE) != 0 {
            let mut x = 0usize;
            let mut y = 0usize;
            let mut active = true;
            while active {
                if pos >= buf.len() {
                    return Err(Error::InvalidData("TGA RLE overrun".into()));
                }
                let header = buf[pos];
                pos += 1;
                let mut count = ((header & 0x7F) as usize) + 1;
                if (header & 0x80) == 0 {
                    while active && count > 0 {
                        let n = count.min(w_u - x);
                        let bytes = n * depth;
                        if buf.len() - pos < bytes {
                            return Err(Error::InvalidData("TGA RLE raw overrun".into()));
                        }
                        let dst_y = if top_down { y } else { h_u - 1 - y };
                        let off = dst_y * ls + x * depth;
                        plane[off..off + bytes].copy_from_slice(&buf[pos..pos + bytes]);
                        pos += bytes;
                        count -= n;
                        x += n;
                        if x == w_u {
                            x = 0;
                            active = advance_y(&mut y, h_u, interleave);
                        }
                    }
                } else {
                    if buf.len() - pos < depth {
                        return Err(Error::InvalidData("TGA RLE pixel overrun".into()));
                    }
                    let mut tmp = [0u8; 4];
                    tmp[..depth].copy_from_slice(&buf[pos..pos + depth]);
                    pos += depth;
                    while active && count > 0 {
                        let n = count.min(w_u - x);
                        let dst_y = if top_down { y } else { h_u - 1 - y };
                        let mut off = dst_y * ls + x * depth;
                        for _ in 0..n {
                            plane[off..off + depth].copy_from_slice(&tmp[..depth]);
                            off += depth;
                        }
                        count -= n;
                        x += n;
                        if x == w_u {
                            x = 0;
                            active = advance_y(&mut y, h_u, interleave);
                        }
                    }
                }
                if count > 0 {
                    return Err(Error::InvalidData("TGA RLE packet out of bounds".into()));
                }
            }
        } else {
            if buf.len() - pos < img_row * h_u {
                return Err(Error::InvalidData("TGA raw data too small".into()));
            }
            let mut y = 0usize;
            loop {
                let dst_y = if top_down { y } else { h_u - 1 - y };
                plane[dst_y * ls..dst_y * ls + img_row].copy_from_slice(&buf[pos..pos + img_row]);
                pos += img_row;
                if !advance_y(&mut y, h_u, interleave) {
                    break;
                }
            }
        }

        if (flags & TGA_RIGHTTOLEFT) != 0 {
            for y in 0..h_u {
                let row = &mut plane[y * ls..y * ls + w_u * depth];
                for x in 0..(w_u >> 1) {
                    let a = x * depth;
                    let b = (w_u - 1 - x) * depth;
                    for k in 0..depth {
                        row.swap(a + k, b + k);
                    }
                }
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

/// `ff_targa_encoder` (RLE enabled by default, matching `targaenc.c`).
#[derive(Debug)]
pub struct TargaEncoder {
    pub rle: bool,
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl Default for TargaEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TargaEncoder {
    pub fn new() -> Self {
        Self {
            rle: true,
            time_base: Rational::new(1, 25),
            pending: None,
            eof: false,
        }
    }
}

impl Encoder for TargaEncoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.width > 0xFFFF || params.height > 0xFFFF {
            return Err(Error::InvalidArgument("TGA dimensions exceed 65535".into()));
        }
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
        if frame.width > 0xFFFF || frame.height > 0xFFFF {
            return Err(Error::InvalidArgument("TGA dimensions exceed 65535".into()));
        }

        let w = frame.width as usize;
        let h = frame.height as usize;
        let picsize = imgutils::get_buffer_size(frame.format, frame.width, frame.height, 1)?;
        let mut out = vec![0u8; 18];
        out[12..14].copy_from_slice(&(frame.width as u16).to_le_bytes());
        out[14..16].copy_from_slice(&(frame.height as u16).to_le_bytes());
        out[17] = 0x20
            | if frame.format == PixelFormat::Bgra {
                8
            } else {
                0
            };

        match frame.format {
            PixelFormat::Pal8 => {
                let pal = frame
                    .palette()
                    .ok_or_else(|| Error::InvalidData("PAL8 frame missing palette".into()))?;
                let mut pal_bpp = 24u8;
                for c in pal.as_chunks::<4>().0.iter().take(256) {
                    let v = u32::from_ne_bytes(*c);
                    if (v >> 24) != 0xFF {
                        pal_bpp = 32;
                        break;
                    }
                }
                out[1] = 1;
                out[2] = TGA_PAL;
                out[6] = 1; // 256 entries (LE16 = 0x0100)
                out[7] = pal_bpp;
                out[16] = 8;
                for c in pal.as_chunks::<4>().0.iter().take(256) {
                    let v = u32::from_ne_bytes(*c);
                    let le = v.to_le_bytes();
                    if pal_bpp == 32 {
                        out.extend_from_slice(&le);
                    } else {
                        out.extend_from_slice(&le[..3]);
                    }
                }
            }
            PixelFormat::Gray8 => {
                out[2] = TGA_BW;
                out[16] = 8;
            }
            PixelFormat::Rgb555le => {
                out[2] = TGA_RGB;
                out[16] = 16;
            }
            PixelFormat::Bgr24 => {
                out[2] = TGA_RGB;
                out[16] = 24;
            }
            PixelFormat::Bgra => {
                out[2] = TGA_RGB;
                out[16] = 32;
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "TGA encoder does not support pixel format '{}'",
                    other.name()
                )));
            }
        }
        let bpp = (out[16] >> 3) as usize;
        let ls = frame.linesize(0);
        let plane = frame.plane(0);

        let mut rle_ok = false;
        if self.rle {
            let mut rle_buf = vec![0u8; picsize];
            let mut written = 0usize;
            let mut failed = false;
            for y in 0..h {
                let row = &plane[y * ls..y * ls + w * bpp];
                if let Some(n) = rle_encode(&mut rle_buf[written..], row, bpp, w, 0x7F, 0, -1, 0) {
                    written += n;
                } else {
                    failed = true;
                    break;
                }
            }
            if !failed {
                out[2] |= TGA_RLE;
                out.extend_from_slice(&rle_buf[..written]);
                rle_ok = true;
            }
        }
        if !rle_ok {
            let row_bytes = w * bpp;
            for y in 0..h {
                out.extend_from_slice(&plane[y * ls..y * ls + row_bytes]);
            }
        }
        out.extend_from_slice(b"\0\0\0\0\0\0\0\0TRUEVISION-XFILE.\0");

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
