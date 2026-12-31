//! XWD (X Window Dump) image decoder — port of `FFmpeg/libavcodec/xwddec.c`.

use crate::{
    codec::{packet::Packet, params::CodecParameters, traits::Decoder},
    fferror::{Error, Result},
    util::{
        frame::{Frame, PictureType},
        imgutils,
        pixfmt::PixelFormat,
    },
};

const XWD_VERSION: u32 = 7;
const XWD_HEADER_SIZE: usize = 100;
const XWD_CMAP_SIZE: usize = 12;
const XWD_Z_PIXMAP: u32 = 2;

const XWD_STATIC_GRAY: u32 = 0;
const XWD_GRAY_SCALE: u32 = 1;
const XWD_STATIC_COLOR: u32 = 2;
const XWD_PSEUDO_COLOR: u32 = 3;
const XWD_TRUE_COLOR: u32 = 4;
const XWD_DIRECT_COLOR: u32 = 5;

#[inline]
fn rb32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// `ff_xwd_decoder`.
#[derive(Debug, Default)]
pub struct XwdDecoder {
    pending: Option<Frame>,
    eof: bool,
}

impl XwdDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for XwdDecoder {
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
        if buf.len() < XWD_HEADER_SIZE {
            return Err(Error::InvalidData("XWD packet too small".into()));
        }
        let header_size = rb32(buf, 0) as usize;
        let version = rb32(buf, 4);
        if version != XWD_VERSION || header_size < XWD_HEADER_SIZE || buf.len() < header_size {
            return Err(Error::InvalidData(
                "invalid XWD version or header size".into(),
            ));
        }
        let pixformat = rb32(buf, 8);
        let pixdepth = rb32(buf, 12);
        let width = rb32(buf, 16);
        let height = rb32(buf, 20);
        let xoffset = rb32(buf, 24);
        let be = rb32(buf, 28);
        let bunit = rb32(buf, 32);
        let bitorder = rb32(buf, 36);
        let bpad = rb32(buf, 40);
        let bpp = rb32(buf, 44);
        let lsize = rb32(buf, 48) as usize;
        let vclass = rb32(buf, 52);
        let rgb = [rb32(buf, 56), rb32(buf, 60), rb32(buf, 64)];
        let ncolors = rb32(buf, 76) as usize;

        imgutils::check_size(width, height)?;
        if pixformat > XWD_Z_PIXMAP
            || pixdepth == 0
            || pixdepth > 32
            || be > 1
            || bitorder > 1
            || !matches!(bunit, 8 | 16 | 32)
            || !matches!(bpad, 8 | 16 | 32)
            || bpp == 0
            || bpp > 32
            || ncolors > 256
        {
            return Err(Error::InvalidData("invalid XWD header fields".into()));
        }
        if xoffset != 0 || pixformat != XWD_Z_PIXMAP {
            return Err(Error::Unsupported(
                "unsupported XWD pixformat or xoffset".into(),
            ));
        }

        let rsize =
            (((width as u64) * (bpp as u64)).div_ceil(bpad as u64) * (bpad as u64) / 8) as usize;
        if lsize < rsize {
            return Err(Error::InvalidData("invalid XWD bytes per scanline".into()));
        }
        let mut pos = header_size;
        if buf.len() - pos < ncolors * XWD_CMAP_SIZE + (height as usize) * lsize {
            return Err(Error::InvalidData("XWD buffer too small".into()));
        }

        let be_flag = be != 0;
        let pix_fmt = match vclass {
            XWD_STATIC_GRAY | XWD_GRAY_SCALE => match (bpp, pixdepth) {
                (1, 1) => PixelFormat::Monowhite,
                (8, 8) => PixelFormat::Gray8,
                _ => return Err(Error::InvalidData("unsupported XWD grayscale depth".into())),
            },
            XWD_STATIC_COLOR | XWD_PSEUDO_COLOR => {
                if bpp == 8 {
                    PixelFormat::Pal8
                } else {
                    return Err(Error::Unsupported("unsupported XWD paletted bpp".into()));
                }
            }
            XWD_TRUE_COLOR | XWD_DIRECT_COLOR => {
                let fmt = match (bpp, pixdepth, rgb) {
                    (16, 15, [0x7C00, 0x03E0, 0x001F]) => {
                        if be_flag {
                            PixelFormat::Rgb555be
                        } else {
                            PixelFormat::Rgb555le
                        }
                    }
                    (16, 15, [0x001F, 0x03E0, 0x7C00]) => {
                        if be_flag {
                            PixelFormat::Bgr555be
                        } else {
                            PixelFormat::Bgr555le
                        }
                    }
                    (16, 16, [0xF800, 0x07E0, 0x001F]) => {
                        if be_flag {
                            PixelFormat::Rgb565be
                        } else {
                            PixelFormat::Rgb565le
                        }
                    }
                    (16, 16, [0x001F, 0x07E0, 0xF800]) => {
                        if be_flag {
                            PixelFormat::Bgr565be
                        } else {
                            PixelFormat::Bgr565le
                        }
                    }
                    (24, _, [0xFF0000, 0xFF00, 0xFF]) => {
                        if be_flag {
                            PixelFormat::Rgb24
                        } else {
                            PixelFormat::Bgr24
                        }
                    }
                    (24, _, [0xFF, 0xFF00, 0xFF0000]) => {
                        if be_flag {
                            PixelFormat::Bgr24
                        } else {
                            PixelFormat::Rgb24
                        }
                    }
                    (32, _, [0xFF0000, 0xFF00, 0xFF]) => {
                        if be_flag {
                            PixelFormat::Argb
                        } else {
                            PixelFormat::Bgra
                        }
                    }
                    (32, _, [0xFF, 0xFF00, 0xFF0000]) => {
                        if be_flag {
                            PixelFormat::Abgr
                        } else {
                            PixelFormat::Rgba
                        }
                    }
                    _ => {
                        return Err(Error::Unsupported(
                            "unsupported XWD truecolor layout".into(),
                        ));
                    }
                };
                pos += ncolors * XWD_CMAP_SIZE;
                fmt
            }
            _ => return Err(Error::InvalidData("invalid XWD visual class".into())),
        };

        let mut frame = Frame::alloc(pix_fmt, width, height)?;
        frame.pict_type = PictureType::I;
        frame.copy_packet_props(pkt);

        if pix_fmt == PixelFormat::Pal8 {
            let pal = frame.palette_mut().unwrap();
            pal.fill(0);
            for i in 0..ncolors {
                let red = buf[pos + 4] as u32;
                let green = buf[pos + 6] as u32;
                let blue = buf[pos + 8] as u32;
                pos += XWD_CMAP_SIZE;
                let v = (0xFFu32 << 24) | (red << 16) | (green << 8) | blue;
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }

        let ls = frame.linesize(0);
        let plane = frame.plane_mut(0);
        let copy_w = rsize.min(ls);
        for y in 0..height as usize {
            plane[y * ls..y * ls + copy_w].copy_from_slice(&buf[pos..pos + copy_w]);
            pos += lsize;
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
