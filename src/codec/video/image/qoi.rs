//! QOI (Quite OK Image) decoder & encoder — port of
//! `FFmpeg/libavcodec/qoidec.c` and `qoienc.c`.

use crate::{
    NOPTS,
    codec::{
        packet::{Packet, PacketFlags},
        params::CodecParameters,
        traits::{Decoder, Encoder},
    },
    fferror::{Error, Result},
    util::{
        color::ColorTrc,
        frame::{Frame, PictureType},
        imgutils,
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

const QOI_OP_INDEX: u8 = 0x00;
const QOI_OP_DIFF: u8 = 0x40;
const QOI_OP_LUMA: u8 = 0x80;
const QOI_OP_RUN: u8 = 0xC0;
const QOI_OP_RGB: u8 = 0xFE;
const QOI_OP_RGBA: u8 = 0xFF;
const QOI_MASK_2: u8 = 0xC0;

#[inline]
fn qoi_hash(px: [u8; 4]) -> usize {
    ((px[0] as usize) * 3 + (px[1] as usize) * 5 + (px[2] as usize) * 7 + (px[3] as usize) * 11)
        & 63
}

/// `ff_qoi_decoder`.
#[derive(Debug, Default)]
pub struct QoiDecoder {
    pending: Option<Frame>,
    eof: bool,
}

impl QoiDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for QoiDecoder {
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
        if buf.len() < 20 || &buf[0..4] != b"qoif" {
            return Err(Error::InvalidData("invalid QOI header".into()));
        }
        let width = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let height = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let channels = buf[12] as usize;
        let space = buf[13];
        if space > 1 {
            return Err(Error::InvalidData("invalid QOI colorspace".into()));
        }
        imgutils::check_size(width, height)?;
        let pix_fmt = match channels {
            3 => PixelFormat::Rgb24,
            4 => PixelFormat::Rgba,
            _ => return Err(Error::InvalidData("invalid QOI channel count".into())),
        };

        let mut frame = Frame::alloc(pix_fmt, width, height)?;
        frame.pict_type = PictureType::I;
        if space == 1 {
            frame.color_trc = ColorTrc::Linear;
        }
        frame.copy_packet_props(pkt);

        let ls = frame.linesize(0);
        let dst = frame.plane_mut(0);
        let mut index = [[0u8; 4]; 64];
        let mut px = [0u8, 0, 0, 255];
        let mut run = 0u8;
        let mut pos = 14usize;
        let end_guard = buf.len().saturating_sub(4);

        let w = width as usize;
        let h = height as usize;
        'rows: for y in 0..h {
            let row = &mut dst[y * ls..y * ls + w * channels];
            for x in 0..w {
                if run > 0 {
                    run -= 1;
                } else if pos < end_guard {
                    let chunk = buf[pos];
                    pos += 1;
                    if chunk == QOI_OP_RGB {
                        if pos + 3 > buf.len() {
                            break 'rows;
                        }
                        px[0] = buf[pos];
                        px[1] = buf[pos + 1];
                        px[2] = buf[pos + 2];
                        pos += 3;
                    } else if chunk == QOI_OP_RGBA {
                        if pos + 4 > buf.len() {
                            break 'rows;
                        }
                        px.copy_from_slice(&buf[pos..pos + 4]);
                        pos += 4;
                    } else if (chunk & QOI_MASK_2) == QOI_OP_INDEX {
                        px = index[chunk as usize];
                    } else if (chunk & QOI_MASK_2) == QOI_OP_DIFF {
                        px[0] = px[0].wrapping_add(((chunk >> 4) & 3).wrapping_sub(2));
                        px[1] = px[1].wrapping_add(((chunk >> 2) & 3).wrapping_sub(2));
                        px[2] = px[2].wrapping_add((chunk & 3).wrapping_sub(2));
                    } else if (chunk & QOI_MASK_2) == QOI_OP_LUMA {
                        if pos >= buf.len() {
                            break 'rows;
                        }
                        let b2 = buf[pos];
                        pos += 1;
                        let vg = (chunk & 0x3F).wrapping_sub(32);
                        px[0] =
                            px[0].wrapping_add(vg.wrapping_sub(8).wrapping_add((b2 >> 4) & 0x0F));
                        px[1] = px[1].wrapping_add(vg);
                        px[2] = px[2].wrapping_add(vg.wrapping_sub(8).wrapping_add(b2 & 0x0F));
                    } else if (chunk & QOI_MASK_2) == QOI_OP_RUN {
                        run = chunk & 0x3F;
                    }
                    index[qoi_hash(px)] = px;
                } else {
                    break 'rows;
                }
                row[x * channels..x * channels + channels].copy_from_slice(&px[..channels]);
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

/// `ff_qoi_encoder`.
#[derive(Debug, Default)]
pub struct QoiEncoder {
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl QoiEncoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Encoder for QoiEncoder {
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
        let channels = match frame.format {
            PixelFormat::Rgb24 => 3usize,
            PixelFormat::Rgba => 4usize,
            other => {
                return Err(Error::Unsupported(format!(
                    "QOI encoder does not support pixel format '{}'",
                    other.name()
                )));
            }
        };

        let w = frame.width as usize;
        let h = frame.height as usize;
        let mut out = Vec::with_capacity(14 + w * h * (channels + 1) + 8);
        out.extend_from_slice(b"qoif");
        out.extend_from_slice(&frame.width.to_be_bytes());
        out.extend_from_slice(&frame.height.to_be_bytes());
        out.push(channels as u8);
        out.push(u8::from(frame.color_trc == ColorTrc::Linear));

        let mut index = [[0u8; 4]; 64];
        let mut px_prev = [0u8, 0, 0, 255];
        let mut px = [0u8, 0, 0, 255];
        let mut run = 0u8;

        let ls = frame.linesize(0);
        let plane = frame.plane(0);
        for y in 0..h {
            let row = &plane[y * ls..y * ls + w * channels];
            for x in 0..w {
                px[..channels].copy_from_slice(&row[x * channels..x * channels + channels]);
                if px == px_prev {
                    run += 1;
                    if run == 62 {
                        out.push(QOI_OP_RUN | (run - 1));
                        run = 0;
                    }
                } else {
                    if run > 0 {
                        out.push(QOI_OP_RUN | (run - 1));
                        run = 0;
                    }
                    let idx = qoi_hash(px);
                    if index[idx] == px {
                        out.push(QOI_OP_INDEX | idx as u8);
                    } else {
                        index[idx] = px;
                        if px[3] == px_prev[3] {
                            let vr = px[0].wrapping_sub(px_prev[0]) as i8;
                            let vg = px[1].wrapping_sub(px_prev[1]) as i8;
                            let vb = px[2].wrapping_sub(px_prev[2]) as i8;
                            let vg_r = vr.wrapping_sub(vg);
                            let vg_b = vb.wrapping_sub(vg);
                            if vr > -3 && vr < 2 && vg > -3 && vg < 2 && vb > -3 && vb < 2 {
                                out.push(
                                    QOI_OP_DIFF
                                        | (((vr + 2) as u8) << 4)
                                        | (((vg + 2) as u8) << 2)
                                        | ((vb + 2) as u8),
                                );
                            } else if vg_r > -9
                                && vg_r < 8
                                && vg > -33
                                && vg < 32
                                && vg_b > -9
                                && vg_b < 8
                            {
                                out.push(QOI_OP_LUMA | ((vg + 32) as u8));
                                out.push((((vg_r + 8) as u8) << 4) | ((vg_b + 8) as u8));
                            } else {
                                out.push(QOI_OP_RGB);
                                out.extend_from_slice(&px[..3]);
                            }
                        } else {
                            out.push(QOI_OP_RGBA);
                            out.extend_from_slice(&px);
                        }
                    }
                }
                px_prev = px;
            }
        }
        if run > 0 {
            out.push(QOI_OP_RUN | (run - 1));
        }
        out.extend_from_slice(&1u64.to_be_bytes());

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
