//! SGI (Silicon Graphics Image) decoder & encoder — port of
//! `FFmpeg/libavcodec/sgidec.c` and `sgienc.c`.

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

use super::rle_count_pixels;

const SGI_MAGIC: u16 = 474;
const SGI_HEADER_SIZE: usize = 512;
const SGI_GRAYSCALE: usize = 1;
const SGI_RGB: usize = 3;
const SGI_RGBA: usize = 4;

fn expand_rle_row8(out: &mut [u8], src: &[u8], start: usize) -> Result<()> {
    let mut pos = start;
    let mut oi = 0usize;
    let width = out.len();
    while oi < width {
        if pos >= src.len() {
            return Err(Error::InvalidData("SGI RLE8 overrun".into()));
        }
        let pixel = src[pos];
        pos += 1;
        let count = (pixel & 0x7F) as usize;
        if count == 0 {
            break;
        }
        if width - oi < count {
            return Err(Error::InvalidData("SGI RLE8 pixel count overflow".into()));
        }
        if (pixel & 0x80) != 0 {
            if pos + count > src.len() {
                return Err(Error::InvalidData("SGI RLE8 raw overrun".into()));
            }
            out[oi..oi + count].copy_from_slice(&src[pos..pos + count]);
            pos += count;
            oi += count;
        } else {
            if pos >= src.len() {
                return Err(Error::InvalidData("SGI RLE8 run overrun".into()));
            }
            let val = src[pos];
            pos += 1;
            out[oi..oi + count].fill(val);
            oi += count;
        }
    }
    if oi != width {
        return Err(Error::InvalidData("SGI RLE8 short row".into()));
    }
    Ok(())
}

fn expand_rle_row16(out: &mut [u8], src: &[u8], start: usize) -> Result<()> {
    let mut pos = start;
    let mut oi = 0usize;
    let width = out.len() / 2;
    while oi < width {
        if pos + 2 > src.len() {
            return Err(Error::InvalidData("SGI RLE16 overrun".into()));
        }
        let pixel = u16::from_be_bytes([src[pos], src[pos + 1]]);
        pos += 2;
        let count = (pixel & 0x7F) as usize;
        if count == 0 {
            break;
        }
        if width - oi < count {
            return Err(Error::InvalidData("SGI RLE16 pixel count overflow".into()));
        }
        if (pixel & 0x80) != 0 {
            if pos + count * 2 > src.len() {
                return Err(Error::InvalidData("SGI RLE16 raw overrun".into()));
            }
            out[oi * 2..(oi + count) * 2].copy_from_slice(&src[pos..pos + count * 2]);
            pos += count * 2;
            oi += count;
        } else {
            if pos + 2 > src.len() {
                return Err(Error::InvalidData("SGI RLE16 run overrun".into()));
            }
            let v0 = src[pos];
            let v1 = src[pos + 1];
            pos += 2;
            for _ in 0..count {
                out[oi * 2] = v0;
                out[oi * 2 + 1] = v1;
                oi += 1;
            }
        }
    }
    if oi != width {
        return Err(Error::InvalidData("SGI RLE16 short row".into()));
    }
    Ok(())
}

/// `ff_sgi_decoder`.
#[derive(Debug, Default)]
pub struct SgiDecoder {
    pending: Option<Frame>,
    eof: bool,
}

impl SgiDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for SgiDecoder {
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
        if buf.len() < SGI_HEADER_SIZE {
            return Err(Error::InvalidData("SGI packet too small".into()));
        }
        if u16::from_be_bytes([buf[0], buf[1]]) != SGI_MAGIC {
            return Err(Error::InvalidData("bad SGI magic".into()));
        }
        let rle = buf[2];
        let bpc = buf[3] as usize;
        let dimension = u16::from_be_bytes([buf[4], buf[5]]);
        let width = u16::from_be_bytes([buf[6], buf[7]]) as u32;
        let height = u16::from_be_bytes([buf[8], buf[9]]) as u32;
        let nb_components = u16::from_be_bytes([buf[10], buf[11]]) as usize;

        if bpc != 1 && bpc != 2 {
            return Err(Error::InvalidData("invalid SGI bytes_per_channel".into()));
        }
        if dimension != 2 && dimension != 3 {
            return Err(Error::InvalidData("invalid SGI dimension".into()));
        }
        let pix_fmt = match nb_components {
            SGI_GRAYSCALE => {
                if bpc == 2 {
                    PixelFormat::Gray16be
                } else {
                    PixelFormat::Gray8
                }
            }
            SGI_RGB => {
                if bpc == 2 {
                    PixelFormat::Gbrp16be
                } else {
                    PixelFormat::Gbrp
                }
            }
            SGI_RGBA => {
                if bpc == 2 {
                    PixelFormat::Gbrap16be
                } else {
                    PixelFormat::Gbrap
                }
            }
            _ => return Err(Error::InvalidData("invalid SGI component count".into())),
        };
        imgutils::check_size(width, height)?;

        let mut frame = Frame::alloc(pix_fmt, width, height)?;
        frame.pict_type = PictureType::I;
        frame.copy_packet_props(pkt);

        // SGI channel index -> Frame plane index (GBRP order is G=0, B=1, R=2, A=3).
        let plane_map: &[usize] = match nb_components {
            SGI_GRAYSCALE => &[0],
            SGI_RGB => &[2, 0, 1],
            SGI_RGBA => &[2, 0, 1, 3],
            _ => unreachable!(),
        };

        let w = width as usize;
        let h = height as usize;
        let row_bytes = w * bpc;

        if rle != 0 {
            let table_len = h * nb_components * 4;
            if SGI_HEADER_SIZE + table_len * 2 > buf.len() {
                return Err(Error::InvalidData("truncated SGI RLE tables".into()));
            }
            let mut tab_pos = SGI_HEADER_SIZE;
            for &dst_plane in plane_map {
                let ls = frame.linesize(dst_plane);
                let plane = frame.plane_mut(dst_plane);
                for i in 0..h {
                    let start_offset = u32::from_be_bytes([
                        buf[tab_pos],
                        buf[tab_pos + 1],
                        buf[tab_pos + 2],
                        buf[tab_pos + 3],
                    ]) as usize;
                    tab_pos += 4;
                    let dst_y = h - 1 - i;
                    let dst_row = &mut plane[dst_y * ls..dst_y * ls + row_bytes];
                    if bpc == 1 {
                        expand_rle_row8(dst_row, buf, start_offset)?;
                    } else {
                        expand_rle_row16(dst_row, buf, start_offset)?;
                    }
                }
            }
        } else {
            let mut pos = SGI_HEADER_SIZE;
            if pos + row_bytes * h * nb_components > buf.len() {
                return Err(Error::InvalidData("truncated uncompressed SGI data".into()));
            }
            for &dst_plane in plane_map {
                let ls = frame.linesize(dst_plane);
                let plane = frame.plane_mut(dst_plane);
                for i in 0..h {
                    let dst_y = h - 1 - i;
                    plane[dst_y * ls..dst_y * ls + row_bytes]
                        .copy_from_slice(&buf[pos..pos + row_bytes]);
                    pos += row_bytes;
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

fn sgi_rle_encode_row(out: &mut Vec<u8>, src: &[u8], w: usize, bpp: usize) -> usize {
    let start = out.len();
    let mut x = 0usize;
    while x < w {
        let count = rle_count_pixels(&src[x * bpp..], w - x, bpp, true);
        if count > 1 {
            if bpp == 1 {
                out.push(count as u8);
                out.push(src[x]);
            } else {
                out.extend_from_slice(&(count as u16).to_be_bytes());
                out.extend_from_slice(&src[x * 2..x * 2 + 2]);
            }
            x += count;
        } else {
            let raw = rle_count_pixels(&src[x * bpp..], w - x, bpp, false);
            if bpp == 1 {
                out.push((raw + 0x80) as u8);
                out.extend_from_slice(&src[x..x + raw]);
            } else {
                out.extend_from_slice(&((raw + 0x80) as u16).to_be_bytes());
                out.extend_from_slice(&src[x * 2..(x + raw) * 2]);
            }
            x += raw;
        }
    }
    out.len() - start
}

/// `ff_sgi_encoder` (RLE enabled by default, matching `sgienc.c`).
#[derive(Debug)]
pub struct SgiEncoder {
    pub rle: bool,
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl Default for SgiEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SgiEncoder {
    pub fn new() -> Self {
        Self {
            rle: true,
            time_base: Rational::new(1, 25),
            pending: None,
            eof: false,
        }
    }
}

impl Encoder for SgiEncoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.width > 65535 || params.height > 65535 {
            return Err(Error::InvalidArgument("SGI dimensions exceed 65535".into()));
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
        if frame.width > 65535 || frame.height > 65535 {
            return Err(Error::InvalidArgument("SGI dimensions exceed 65535".into()));
        }

        let (dimension, depth, bpc, swap_16): (u16, usize, usize, bool) = match frame.format {
            PixelFormat::Gray8 => (2, SGI_GRAYSCALE, 1, false),
            PixelFormat::Rgb24 => (3, SGI_RGB, 1, false),
            PixelFormat::Rgba => (3, SGI_RGBA, 1, false),
            PixelFormat::Gray16le => (2, SGI_GRAYSCALE, 2, true),
            PixelFormat::Gray16be => (2, SGI_GRAYSCALE, 2, false),
            PixelFormat::Rgb48le => (3, SGI_RGB, 2, true),
            PixelFormat::Rgb48be => (3, SGI_RGB, 2, false),
            PixelFormat::Rgba64le => (3, SGI_RGBA, 2, true),
            PixelFormat::Rgba64be => (3, SGI_RGBA, 2, false),
            other => {
                return Err(Error::Unsupported(format!(
                    "SGI encoder does not support pixel format '{}'",
                    other.name()
                )));
            }
        };

        let w = frame.width as usize;
        let h = frame.height as usize;
        let pixmax: u32 = if bpc == 2 { 0xFFFF } else { 0xFF };
        let mut out = vec![0u8; SGI_HEADER_SIZE];
        out[0..2].copy_from_slice(&SGI_MAGIC.to_be_bytes());
        out[2] = u8::from(self.rle);
        out[3] = bpc as u8;
        out[4..6].copy_from_slice(&dimension.to_be_bytes());
        out[6..8].copy_from_slice(&(w as u16).to_be_bytes());
        out[8..10].copy_from_slice(&(h as u16).to_be_bytes());
        out[10..12].copy_from_slice(&(depth as u16).to_be_bytes());
        out[12..16].copy_from_slice(&0u32.to_be_bytes());
        out[16..20].copy_from_slice(&pixmax.to_be_bytes());

        let ls = frame.linesize(0);
        let plane = frame.plane(0);

        if self.rle {
            let tablesize = depth * h * 4;
            let off_table_start = out.len();
            let len_table_start = off_table_start + tablesize;
            out.resize(len_table_start + tablesize, 0);

            let mut encode_buf = vec![0u8; w * bpc];
            let mut idx = 0usize;
            for z in 0..depth {
                for y in (0..h).rev() {
                    let row = &plane[y * ls..y * ls + w * depth * bpc];
                    let off = out.len() as u32;
                    out[off_table_start + idx * 4..off_table_start + idx * 4 + 4]
                        .copy_from_slice(&off.to_be_bytes());

                    if bpc == 1 {
                        for x in 0..w {
                            encode_buf[x] = row[x * depth + z];
                        }
                    } else if swap_16 {
                        for x in 0..w {
                            let s = (x * depth + z) * 2;
                            encode_buf[x * 2] = row[s + 1];
                            encode_buf[x * 2 + 1] = row[s];
                        }
                    } else {
                        for x in 0..w {
                            let s = (x * depth + z) * 2;
                            encode_buf[x * 2] = row[s];
                            encode_buf[x * 2 + 1] = row[s + 1];
                        }
                    }

                    let row_len = sgi_rle_encode_row(&mut out, &encode_buf, w, bpc) as u32;
                    out[len_table_start + idx * 4..len_table_start + idx * 4 + 4]
                        .copy_from_slice(&row_len.to_be_bytes());
                    idx += 1;
                }
            }
        } else {
            for z in 0..depth {
                for y in (0..h).rev() {
                    let row = &plane[y * ls..y * ls + w * depth * bpc];
                    if bpc == 1 {
                        for x in 0..w {
                            out.push(row[x * depth + z]);
                        }
                    } else if swap_16 {
                        for x in 0..w {
                            let s = (x * depth + z) * 2;
                            out.push(row[s + 1]);
                            out.push(row[s]);
                        }
                    } else {
                        for x in 0..w {
                            let s = (x * depth + z) * 2;
                            out.push(row[s]);
                            out.push(row[s + 1]);
                        }
                    }
                }
            }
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
