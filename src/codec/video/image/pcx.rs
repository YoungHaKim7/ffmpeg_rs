//! PC Paintbrush PCX (`.pcx`) decoder & encoder — port of
//! `FFmpeg/libavcodec/pcx.c` and `pcxenc.c`.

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

const PCX_HEADER_SIZE: usize = 128;

fn pcx_rle_decode(buf: &[u8], pos: &mut usize, dst: &mut [u8], compressed: bool) -> Result<()> {
    if *pos >= buf.len() {
        return Err(Error::InvalidData("PCX scanline overrun".into()));
    }
    let len = dst.len();
    let mut i = 0usize;
    if compressed {
        while i < len && *pos < buf.len() {
            let mut run = 1usize;
            let mut val = buf[*pos];
            *pos += 1;
            if val >= 0xC0 && *pos < buf.len() {
                run = (val & 0x3F) as usize;
                val = buf[*pos];
                *pos += 1;
            }
            let take = run.min(len - i);
            dst[i..i + take].fill(val);
            i += take;
        }
    } else {
        let take = len.min(buf.len() - *pos);
        dst[..take].copy_from_slice(&buf[*pos..*pos + take]);
        *pos += take;
        i = take;
    }
    if i < len {
        dst[i..].fill(0);
    }
    Ok(())
}

fn pcx_palette(buf: &[u8], pos: usize, pal_dst: &mut [u8], pallen: usize) {
    let avail = buf.len().saturating_sub(pos) / 3;
    let n = pallen.min(avail).min(256);
    for i in 0..n {
        let r = buf[pos + i * 3] as u32;
        let g = buf[pos + i * 3 + 1] as u32;
        let b = buf[pos + i * 3 + 2] as u32;
        let v = 0xFF00_0000u32 | (r << 16) | (g << 8) | b;
        pal_dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }
    if n < 256 {
        pal_dst[n * 4..256 * 4].fill(0);
    }
}

/// `ff_pcx_decoder`.
#[derive(Debug, Default)]
pub struct PcxDecoder {
    pending: Option<Frame>,
    eof: bool,
}

impl PcxDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for PcxDecoder {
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
        if buf.len() < PCX_HEADER_SIZE {
            return Err(Error::InvalidData("PCX packet too small".into()));
        }
        if buf[0] != 0x0A || buf[1] > 5 {
            return Err(Error::InvalidData("not PCX encoded data".into()));
        }
        let compressed = buf[2] != 0;
        let bits_per_pixel = buf[3] as usize;
        let xmin = u16::from_le_bytes([buf[4], buf[5]]) as u32;
        let ymin = u16::from_le_bytes([buf[6], buf[7]]) as u32;
        let xmax = u16::from_le_bytes([buf[8], buf[9]]) as u32;
        let ymax = u16::from_le_bytes([buf[10], buf[11]]) as u32;
        let sar_num = u16::from_le_bytes([buf[12], buf[13]]) as i32;
        let sar_den = u16::from_le_bytes([buf[14], buf[15]]) as i32;
        if xmax < xmin || ymax < ymin {
            return Err(Error::InvalidData("invalid PCX dimensions".into()));
        }
        let w = xmax - xmin + 1;
        let h = ymax - ymin + 1;
        let nplanes = buf[65] as usize;
        let bytes_per_line = u16::from_le_bytes([buf[66], buf[67]]) as usize;
        let bytes_per_scanline = nplanes * bytes_per_line;

        if bytes_per_scanline < ((w as usize) * bits_per_pixel * nplanes).div_ceil(8)
            || (!compressed && bytes_per_scanline > (buf.len() - PCX_HEADER_SIZE) / (h as usize))
        {
            return Err(Error::InvalidData("corrupted PCX scanline size".into()));
        }

        let pix_fmt = match (nplanes, bits_per_pixel) {
            (3, 8) => PixelFormat::Rgb24,
            (1, 8 | 4 | 2 | 1) | (2..=4, 1) => PixelFormat::Pal8,
            _ => {
                return Err(Error::InvalidData(
                    "invalid PCX planes/bpp combination".into(),
                ));
            }
        };
        imgutils::check_size(w, h)?;

        let mut frame = Frame::alloc(pix_fmt, w, h)?;
        frame.pict_type = PictureType::I;
        if sar_num > 0 && sar_den > 0 {
            frame.sample_aspect_ratio = Rational::new(sar_num, sar_den);
        }
        frame.copy_packet_props(pkt);

        let w_u = w as usize;
        let h_u = h as usize;
        let ls = frame.linesize(0);
        let mut scanline = vec![0u8; bytes_per_scanline];
        let mut pos = PCX_HEADER_SIZE;

        {
            let plane = frame.plane_mut(0);
            if nplanes == 3 && bits_per_pixel == 8 {
                for y in 0..h_u {
                    pcx_rle_decode(buf, &mut pos, &mut scanline, compressed)?;
                    let row = &mut plane[y * ls..y * ls + w_u * 3];
                    for x in 0..w_u {
                        row[3 * x] = scanline[x];
                        row[3 * x + 1] = scanline[x + bytes_per_line];
                        row[3 * x + 2] = scanline[x + (bytes_per_line << 1)];
                    }
                }
            } else if nplanes == 1 && bits_per_pixel == 8 {
                if buf.len() < 769 {
                    return Err(Error::InvalidData(
                        "PCX 8-bpp file too short for palette".into(),
                    ));
                }
                let palstart = buf.len() - 769;
                for y in 0..h_u {
                    pcx_rle_decode(buf, &mut pos, &mut scanline, compressed)?;
                    plane[y * ls..y * ls + w_u].copy_from_slice(&scanline[..w_u]);
                }
                if pos != palstart {
                    pos = palstart;
                }
                if pos >= buf.len() || buf[pos] != 12 {
                    return Err(Error::InvalidData(
                        "missing PCX 256-color palette marker".into(),
                    ));
                }
                pos += 1;
            } else if nplanes == 1 {
                let mask = (1u8 << bits_per_pixel) - 1;
                let ppb = 8 / bits_per_pixel;
                for y in 0..h_u {
                    pcx_rle_decode(buf, &mut pos, &mut scanline, compressed)?;
                    let row = &mut plane[y * ls..y * ls + w_u];
                    for x in 0..w_u {
                        let byte = scanline[x / ppb];
                        let shift = 8 - bits_per_pixel * ((x % ppb) + 1);
                        row[x] = (byte >> shift) & mask;
                    }
                }
            } else {
                for y in 0..h_u {
                    pcx_rle_decode(buf, &mut pos, &mut scanline, compressed)?;
                    let row = &mut plane[y * ls..y * ls + w_u];
                    for x in 0..w_u {
                        let m = 0x80u8 >> (x & 7);
                        let mut v = 0u8;
                        for pl in (0..nplanes).rev() {
                            v = (v << 1)
                                | u8::from((scanline[pl * bytes_per_line + (x >> 3)] & m) != 0);
                        }
                        row[x] = v;
                    }
                }
            }
        }

        if pix_fmt == PixelFormat::Pal8 {
            let pal = frame.palette_mut().unwrap();
            if nplanes == 1 && bits_per_pixel == 8 {
                pcx_palette(buf, pos, pal, 256);
            } else if bits_per_pixel * nplanes == 1 {
                pal.fill(0);
                pal[0..4].copy_from_slice(&0xFF00_0000u32.to_ne_bytes());
                pal[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_ne_bytes());
            } else if bits_per_pixel < 8 {
                pcx_palette(buf, 16, pal, 16);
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

fn put_run(out: &mut Vec<u8>, value: u8, count: usize) {
    if count != 1 || value >= 0xC0 {
        out.push(0xC0 | (count as u8));
    }
    out.push(value);
}

fn pcx_rle_encode_row(out: &mut Vec<u8>, src: &[u8], src_plane_size: usize, nplanes: usize) {
    let pad = src_plane_size & 1;
    for p in 0..nplanes {
        let mut count = 1usize;
        let mut zero_pad = pad != 0;
        let mut prev = src[p];
        for i in 1..src_plane_size {
            let cur = src[p + i * nplanes];
            if cur == prev && count < 0x3F {
                count += 1;
                continue;
            }
            put_run(out, prev, count);
            count = 1;
            prev = cur;
        }
        if zero_pad && prev == 0 && count < 0x3F {
            count += 1;
            zero_pad = false;
        }
        put_run(out, prev, count);
        if zero_pad {
            out.push(0);
        }
    }
}

/// `ff_pcx_encoder`.
#[derive(Debug, Default)]
pub struct PcxEncoder {
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl PcxEncoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Encoder for PcxEncoder {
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
        if frame.width > 65535 || frame.height > 65535 {
            return Err(Error::InvalidArgument("PCX dimensions exceed 65535".into()));
        }

        let mut pal = [0u32; 256];
        let mut has_pal = false;
        let (bpp, nplanes): (usize, usize) = match frame.format {
            PixelFormat::Rgb24 => (8, 3),
            PixelFormat::Rgb8
            | PixelFormat::Bgr8
            | PixelFormat::Rgb4Byte
            | PixelFormat::Bgr4Byte
            | PixelFormat::Gray8 => {
                imgutils::set_systematic_pal2(&mut pal, frame.format)?;
                has_pal = true;
                (8, 1)
            }
            PixelFormat::Pal8 => {
                let pb = frame
                    .palette()
                    .ok_or_else(|| Error::InvalidData("PAL8 frame missing palette".into()))?;
                for (i, c) in pb.as_chunks::<4>().0.iter().take(256).enumerate() {
                    pal[i] = u32::from_ne_bytes(*c);
                }
                has_pal = true;
                (8, 1)
            }
            PixelFormat::Monoblack => {
                pal[0] = 0x0000_0000;
                pal[1] = 0x00FF_FFFF;
                has_pal = true;
                (1, 1)
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "PCX encoder does not support pixel format '{}'",
                    other.name()
                )));
            }
        };

        let w = frame.width as usize;
        let h = frame.height as usize;
        let src_plane_size = (w * bpp + 7) >> 3;
        let line_bytes = (src_plane_size + 1) & !1;

        let mut sw = frame.sample_aspect_ratio.num.max(0);
        let mut sh = if frame.sample_aspect_ratio.den > 0 {
            frame.sample_aspect_ratio.den
        } else {
            1
        };
        if sw > 0xFFFF || sh > 0xFFFF {
            let (r, _) = Rational::reduce(sw as i64, sh as i64, 0xFFFF);
            sw = r.num;
            sh = r.den;
        }

        let mut out = Vec::with_capacity(128 + h * 2 * line_bytes * nplanes + 769);
        out.push(10);
        out.push(5);
        out.push(1);
        out.push(bpp as u8);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&((frame.width - 1) as u16).to_le_bytes());
        out.extend_from_slice(&((frame.height - 1) as u16).to_le_bytes());
        out.extend_from_slice(&(sw as u16).to_le_bytes());
        out.extend_from_slice(&(sh as u16).to_le_bytes());
        for &c in pal.iter().take(16) {
            if has_pal {
                out.push(((c >> 16) & 0xFF) as u8);
                out.push(((c >> 8) & 0xFF) as u8);
                out.push((c & 0xFF) as u8);
            } else {
                out.extend_from_slice(&[0, 0, 0]);
            }
        }
        out.push(0); // reserved
        out.push(nplanes as u8);
        out.extend_from_slice(&(line_bytes as u16).to_le_bytes());
        out.resize(128, 0);

        let ls = frame.linesize(0);
        let plane = frame.plane(0);
        for y in 0..h {
            pcx_rle_encode_row(&mut out, &plane[y * ls..], src_plane_size, nplanes);
        }

        if nplanes == 1 && bpp == 8 {
            out.push(12);
            for &c in &pal {
                out.push(((c >> 16) & 0xFF) as u8);
                out.push(((c >> 8) & 0xFF) as u8);
                out.push((c & 0xFF) as u8);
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
