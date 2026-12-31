//! Sun Rasterfile (`.sun`/`.ras`) decoder & encoder — port of
//! `FFmpeg/libavcodec/sunrast.c` and `sunrastenc.c`.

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

const RAS_MAGIC: u32 = 0x59A6_6A95;
const RMT_NONE: u32 = 0;
const RMT_EQUAL_RGB: u32 = 1;
const RMT_RAW: u32 = 2;

const RT_STANDARD: u32 = 1;
const RT_BYTE_ENCODED: u32 = 2;
const RT_FORMAT_RGB: u32 = 3;
const RT_FORMAT_TIFF: u32 = 4;
const RT_FORMAT_IFF: u32 = 5;
const RLE_TRIGGER: u8 = 0x80;

#[inline]
fn rb32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// `ff_sunrast_decoder`.
#[derive(Debug, Default)]
pub struct SunrastDecoder {
    pending: Option<Frame>,
    eof: bool,
}

impl SunrastDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for SunrastDecoder {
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
        if buf.len() < 32 || rb32(buf, 0) != RAS_MAGIC {
            return Err(Error::InvalidData("invalid Sun Raster header".into()));
        }
        let w = rb32(buf, 4);
        let h = rb32(buf, 8);
        let depth = rb32(buf, 12);
        let kind = rb32(buf, 20);
        let maptype = rb32(buf, 24);
        let maplength = rb32(buf, 28) as usize;

        if kind > RT_FORMAT_IFF || maptype > RMT_RAW || maplength > 768 {
            return Err(Error::InvalidData(
                "invalid Sun Raster header fields".into(),
            ));
        }
        if kind == RT_FORMAT_TIFF || kind == RT_FORMAT_IFF || maptype == RMT_RAW {
            return Err(Error::Unsupported(
                "unsupported Sun Raster type/maptype".into(),
            ));
        }

        let pix_fmt = match depth {
            1 => {
                if maplength != 0 {
                    PixelFormat::Pal8
                } else {
                    PixelFormat::Monowhite
                }
            }
            4 => {
                if maplength != 0 {
                    PixelFormat::Pal8
                } else {
                    return Err(Error::InvalidData(
                        "4-bpp Sun Raster without colormap".into(),
                    ));
                }
            }
            8 => {
                if maplength != 0 {
                    PixelFormat::Pal8
                } else {
                    PixelFormat::Gray8
                }
            }
            24 => {
                if kind == RT_FORMAT_RGB {
                    PixelFormat::Rgb24
                } else {
                    PixelFormat::Bgr24
                }
            }
            32 => {
                if kind == RT_FORMAT_RGB {
                    PixelFormat::ZeroRgb
                } else {
                    PixelFormat::ZeroBgr
                }
            }
            _ => {
                return Err(Error::InvalidData(format!(
                    "invalid Sun Raster depth {depth}"
                )));
            }
        };
        imgutils::check_size(w, h)?;

        let w_u = w as usize;
        let h_u = h as usize;
        let len = ((depth as usize) * w_u + 7) >> 3;
        let alen = len + (len & 1);
        if buf.len() - 32 < maplength {
            return Err(Error::InvalidData("truncated Sun Raster colormap".into()));
        }

        let mut frame = Frame::alloc(pix_fmt, w, h)?;
        frame.pict_type = PictureType::I;
        frame.copy_packet_props(pkt);

        let mut pos = 32usize;
        if depth <= 8 && maplength > 0 {
            if maplength % 3 != 0 {
                return Err(Error::InvalidData(
                    "Sun Raster colormap length not multiple of 3".into(),
                ));
            }
            let ncolors = maplength / 3;
            let pal = frame.palette_mut().unwrap();
            pal.fill(0);
            for x in 0..ncolors {
                let r = buf[pos + x] as u32;
                let g = buf[pos + ncolors + x] as u32;
                let b = buf[pos + 2 * ncolors + x] as u32;
                let v = (0xFFu32 << 24) | (r << 16) | (g << 8) | b;
                pal[x * 4..x * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        pos += maplength;

        let need_unpack = pix_fmt == PixelFormat::Pal8 && depth < 8;
        let tmp_stride = ((w_u + 15) >> 3) * (depth as usize);
        let mut tmp_buf = if need_unpack {
            vec![0u8; tmp_stride * h_u]
        } else {
            Vec::new()
        };

        let (target, stride): (&mut [u8], usize) = if need_unpack {
            (&mut tmp_buf, tmp_stride)
        } else {
            let ls = frame.linesize(0);
            (frame.plane_mut(0), ls)
        };

        let mut y = 0usize;
        let mut x = 0usize;
        if kind == RT_BYTE_ENCODED {
            while y < h_u && pos < buf.len() {
                let mut val = buf[pos];
                pos += 1;
                let mut run = 1usize;
                if val == RLE_TRIGGER {
                    if pos >= buf.len() {
                        break;
                    }
                    run = buf[pos] as usize + 1;
                    pos += 1;
                    if run != 1 {
                        if pos >= buf.len() {
                            break;
                        }
                        val = buf[pos];
                        pos += 1;
                    }
                }
                while run > 0 {
                    run -= 1;
                    if x < len {
                        target[y * stride + x] = val;
                    }
                    x += 1;
                    if x >= alen {
                        x = 0;
                        y += 1;
                        if y >= h_u {
                            break;
                        }
                    }
                }
            }
        } else {
            for row_i in 0..h_u {
                if buf.len() - pos < alen {
                    break;
                }
                target[row_i * stride..row_i * stride + len].copy_from_slice(&buf[pos..pos + len]);
                pos += alen;
                y = row_i + 1;
            }
        }
        while y < h_u {
            target[y * stride + x..y * stride + len].fill(0);
            x = 0;
            y += 1;
        }

        if need_unpack {
            let ls = frame.linesize(0);
            let plane = frame.plane_mut(0);
            for row_i in 0..h_u {
                let srow = &tmp_buf[row_i * tmp_stride..row_i * tmp_stride + len];
                let drow = &mut plane[row_i * ls..row_i * ls + w_u];
                for bx in 0..len {
                    if depth == 1 {
                        let b = srow[bx];
                        for bit in 0..8 {
                            if bx * 8 + bit < w_u {
                                drow[bx * 8 + bit] = (b >> (7 - bit)) & 1;
                            }
                        }
                    } else {
                        let b = srow[bx];
                        if bx * 2 < w_u {
                            drow[bx * 2] = b >> 4;
                        }
                        if bx * 2 + 1 < w_u {
                            drow[bx * 2 + 1] = b & 0xF;
                        }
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

/// `ff_sunrast_encoder` (RLE enabled by default, matching `sunrastenc.c`).
#[derive(Debug)]
pub struct SunrastEncoder {
    pub rle: bool,
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl Default for SunrastEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SunrastEncoder {
    pub fn new() -> Self {
        Self {
            rle: true,
            time_base: Rational::new(1, 25),
            pending: None,
            eof: false,
        }
    }
}

impl Encoder for SunrastEncoder {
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

        let (depth, maptype, maplength): (u32, u32, usize) = match frame.format {
            PixelFormat::Monowhite => (1, RMT_NONE, 0),
            PixelFormat::Pal8 => (8, RMT_EQUAL_RGB, 3 * 256),
            PixelFormat::Gray8 => (8, RMT_NONE, 0),
            PixelFormat::Bgr24 => (24, RMT_NONE, 0),
            other => {
                return Err(Error::Unsupported(format!(
                    "Sun Raster encoder does not support pixel format '{}'",
                    other.name()
                )));
            }
        };

        let w = frame.width as usize;
        let h = frame.height as usize;
        let len = ((depth as usize) * w + 7) >> 3;
        let alen = len + (len & 1);
        let raw_len = (h * alen) as u32;
        let kind = if self.rle {
            RT_BYTE_ENCODED
        } else {
            RT_STANDARD
        };

        let mut out = Vec::with_capacity(32 + maplength + (raw_len as usize) * 2);
        out.extend_from_slice(&RAS_MAGIC.to_be_bytes());
        out.extend_from_slice(&frame.width.to_be_bytes());
        out.extend_from_slice(&frame.height.to_be_bytes());
        out.extend_from_slice(&depth.to_be_bytes());
        out.extend_from_slice(&raw_len.to_be_bytes());
        out.extend_from_slice(&kind.to_be_bytes());
        out.extend_from_slice(&maptype.to_be_bytes());
        out.extend_from_slice(&(maplength as u32).to_be_bytes());

        if maplength > 0 {
            let pal = frame
                .palette()
                .ok_or_else(|| Error::InvalidData("PAL8 frame missing palette".into()))?;
            let n = maplength / 3;
            let mut rs = Vec::with_capacity(n);
            let mut gs = Vec::with_capacity(n);
            let mut bs = Vec::with_capacity(n);
            for c in pal.as_chunks::<4>().0.iter().take(n) {
                let v = u32::from_ne_bytes(*c);
                rs.push(((v >> 16) & 0xFF) as u8);
                gs.push(((v >> 8) & 0xFF) as u8);
                bs.push((v & 0xFF) as u8);
            }
            out.extend_from_slice(&rs);
            out.extend_from_slice(&gs);
            out.extend_from_slice(&bs);
        }

        let ls = frame.linesize(0);
        let plane = frame.plane(0);
        if self.rle {
            let get_val = |x: usize, y: usize| -> u8 {
                if y >= h {
                    0
                } else if x >= len {
                    plane[y * ls + len - 1]
                } else {
                    plane[y * ls + x]
                }
            };
            let mut x = 0usize;
            let mut y = 0usize;
            let mut value2 = get_val(0, 0);
            while y < h {
                let mut run = 1usize;
                let value = value2;
                x += 1;
                if x >= alen {
                    x = 0;
                    y += 1;
                }
                value2 = get_val(x, y);
                while value2 == value && run < 256 && y < h {
                    x += 1;
                    run += 1;
                    if x >= alen {
                        x = 0;
                        y += 1;
                    }
                    value2 = get_val(x, y);
                }
                if run > 2 || value == RLE_TRIGGER {
                    out.push(RLE_TRIGGER);
                    out.push((run - 1) as u8);
                    if run > 1 {
                        out.push(value);
                    }
                } else if run == 1 {
                    out.push(value);
                } else {
                    out.push(value);
                    out.push(value);
                }
            }
            let rle_len = (out.len() - 32 - maplength) as u32;
            out[16..20].copy_from_slice(&rle_len.to_be_bytes());
        } else {
            for y in 0..h {
                out.extend_from_slice(&plane[y * ls..y * ls + len]);
                if len < alen {
                    out.push(0);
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
