//! `pad` video filter — port of `FFmpeg/libavfilter/vf_pad.c`.
//!
//! Pads an input frame to `(width, height)` placing the input at `(x, y)` and
//! filling the border with `color` (default `black`). Matches FFmpeg's
//! chroma-aligned dimensions and `ff_draw_color` BT.601 RGB→YUV conversion.

#![allow(clippy::needless_range_loop)]

use crate::{
    fferror::{Error, Result},
    util::{color::ColorRange, frame::Frame, pixdesc, pixfmt::PixelFormat},
};

use super::{
    filter::{FilterDef, FilterFlags, FilterImpl, PadDef, PadRef, filter_frame},
    graph::FilterGraph,
    link::NodeId,
    vf_crop::ceil_rshift,
};

static DEFAULT_PAD: PadDef = PadDef {
    name: "default",
    needs_writable: false,
};

pub static PAD_DEF: FilterDef = FilterDef {
    name: "pad",
    inputs: &[DEFAULT_PAD],
    outputs: &[DEFAULT_PAD],
    flags: FilterFlags(0),
    shorthand: &["width", "height", "x", "y", "color"],
    make: || Box::new(PadContext::default()),
};

const SUPPORTED_FMTS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
    PixelFormat::Gray8,
    PixelFormat::Rgb24,
    PixelFormat::Bgr24,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Argb,
    PixelFormat::Abgr,
];

pub struct PadContext {
    w_expr: String,
    h_expr: String,
    x_expr: String,
    y_expr: String,
    rgba_color: [u8; 4],

    fmt: PixelFormat,
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    x: usize,
    y: usize,
    hsub: u32,
    vsub: u32,
    color_range: ColorRange,
}

impl Default for PadContext {
    fn default() -> Self {
        Self {
            w_expr: "iw".into(),
            h_expr: "ih".into(),
            x_expr: "0".into(),
            y_expr: "0".into(),
            rgba_color: [0, 0, 0, 255],
            fmt: PixelFormat::Yuv420p,
            in_w: 0,
            in_h: 0,
            out_w: 0,
            out_h: 0,
            x: 0,
            y: 0,
            hsub: 0,
            vsub: 0,
            color_range: ColorRange::Mpeg,
        }
    }
}

fn parse_color(s: &str) -> Result<[u8; 4]> {
    let lower = s.trim().to_ascii_lowercase();
    match lower.as_str() {
        "black" => return Ok([0, 0, 0, 255]),
        "white" => return Ok([255, 255, 255, 255]),
        "red" => return Ok([255, 0, 0, 255]),
        "green" => return Ok([0, 128, 0, 255]),
        "lime" => return Ok([0, 255, 0, 255]),
        "blue" => return Ok([0, 0, 255, 255]),
        "yellow" => return Ok([255, 255, 0, 255]),
        "cyan" | "aqua" => return Ok([0, 255, 255, 255]),
        "magenta" | "fuchsia" => return Ok([255, 0, 255, 255]),
        "gray" | "grey" => return Ok([128, 128, 128, 255]),
        _ => {}
    }
    let hex = lower
        .strip_prefix("0x")
        .or_else(|| lower.strip_prefix('#'))
        .ok_or_else(|| Error::InvalidArgument(format!("pad: unknown color '{s}'")))?;
    if hex.len() == 6 {
        let v = u32::from_str_radix(hex, 16)
            .map_err(|_| Error::InvalidArgument(format!("pad: invalid hex color '{s}'")))?;
        Ok([
            ((v >> 16) & 0xFF) as u8,
            ((v >> 8) & 0xFF) as u8,
            (v & 0xFF) as u8,
            255,
        ])
    } else if hex.len() == 8 {
        let v = u32::from_str_radix(hex, 16)
            .map_err(|_| Error::InvalidArgument(format!("pad: invalid hex color '{s}'")))?;
        Ok([
            ((v >> 24) & 0xFF) as u8,
            ((v >> 16) & 0xFF) as u8,
            ((v >> 8) & 0xFF) as u8,
            (v & 0xFF) as u8,
        ])
    } else {
        Err(Error::InvalidArgument(format!("pad: invalid color '{s}'")))
    }
}

/// Evaluate simple pad expressions (`iw`, `ih`, `in_w`, `in_h`, `ow`, `oh`,
/// `out_w`, `out_h`, numbers, `+`, `-`, `*`, `/`, parentheses).
fn eval_pad_expr(expr: &str, iw: f64, ih: f64, ow: f64, oh: f64) -> Result<f64> {
    let bytes = expr.as_bytes();
    let mut pos = 0usize;

    fn skip_ws(b: &[u8], p: &mut usize) {
        while *p < b.len() && b[*p].is_ascii_whitespace() {
            *p += 1;
        }
    }

    fn parse_add(b: &[u8], p: &mut usize, iw: f64, ih: f64, ow: f64, oh: f64) -> Result<f64> {
        let mut lhs = parse_mul(b, p, iw, ih, ow, oh)?;
        loop {
            skip_ws(b, p);
            if *p >= b.len() {
                break;
            }
            match b[*p] {
                b'+' => {
                    *p += 1;
                    lhs += parse_mul(b, p, iw, ih, ow, oh)?;
                }
                b'-' => {
                    *p += 1;
                    lhs -= parse_mul(b, p, iw, ih, ow, oh)?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(b: &[u8], p: &mut usize, iw: f64, ih: f64, ow: f64, oh: f64) -> Result<f64> {
        let mut lhs = parse_unary(b, p, iw, ih, ow, oh)?;
        loop {
            skip_ws(b, p);
            if *p >= b.len() {
                break;
            }
            match b[*p] {
                b'*' => {
                    *p += 1;
                    lhs *= parse_unary(b, p, iw, ih, ow, oh)?;
                }
                b'/' => {
                    *p += 1;
                    let rhs = parse_unary(b, p, iw, ih, ow, oh)?;
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(b: &[u8], p: &mut usize, iw: f64, ih: f64, ow: f64, oh: f64) -> Result<f64> {
        skip_ws(b, p);
        if *p < b.len() && b[*p] == b'-' {
            *p += 1;
            return Ok(-parse_unary(b, p, iw, ih, ow, oh)?);
        }
        if *p < b.len() && b[*p] == b'+' {
            *p += 1;
            return parse_unary(b, p, iw, ih, ow, oh);
        }
        if *p < b.len() && b[*p] == b'(' {
            *p += 1;
            let v = parse_add(b, p, iw, ih, ow, oh)?;
            skip_ws(b, p);
            if *p < b.len() && b[*p] == b')' {
                *p += 1;
            }
            return Ok(v);
        }
        let start = *p;
        while *p < b.len() && (b[*p].is_ascii_alphanumeric() || b[*p] == b'_' || b[*p] == b'.') {
            *p += 1;
        }
        let tok = std::str::from_utf8(&b[start..*p]).unwrap_or("");
        match tok {
            "iw" | "in_w" => Ok(iw),
            "ih" | "in_h" => Ok(ih),
            "ow" | "out_w" => Ok(ow),
            "oh" | "out_h" => Ok(oh),
            "a" => Ok(iw / ih),
            _ => tok
                .parse::<f64>()
                .map_err(|_| Error::InvalidArgument(format!("pad: invalid token '{tok}'"))),
        }
    }

    parse_add(bytes, &mut pos, iw, ih, ow, oh)
}

/// Exact match with `FFmpeg/libavutil/colorspace.h` `RGB_TO_{Y,U,V}_CCIR` /
/// `RGB_TO_{Y,U,V}_JPEG` used by `ff_draw_color` (`drawutils.c`).
fn rgb_to_yuv(rgba: [u8; 4], range: ColorRange) -> [u8; 3] {
    let (r, g, b) = (rgba[0] as i32, rgba[1] as i32, rgba[2] as i32);
    if range == ColorRange::Jpeg {
        let y = ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16).clamp(0, 255) as u8;
        let u = (((-11056 * r - 21712 * g + 32768 * b + 32768) >> 16) + 128).clamp(0, 255) as u8;
        let v = (((32768 * r - 27440 * g - 5328 * b + 32768) >> 16) + 128).clamp(0, 255) as u8;
        [y, u, v]
    } else {
        // FFmpeg colorspace.h:
        // RGB_TO_Y_CCIR: (FIX(0.299*219/255)*R + FIX(0.587*219/255)*G + FIX(0.114*219/255)*B + (ONE_HALF + (16<<SCALEBITS))) >> SCALEBITS
        // SCALEBITS = 10 -> 263, 516, 100; U: -152, -298, 450; V: 450, -377, -73
        let y = ((263 * r + 516 * g + 100 * b + 512 + (16 << 10)) >> 10).clamp(0, 255) as u8;
        let u = ((-152 * r - 298 * g + 450 * b + 512 + (128 << 10)) >> 10).clamp(0, 255) as u8;
        let v = ((450 * r - 377 * g - 73 * b + 512 + (128 << 10)) >> 10).clamp(0, 255) as u8;
        [y, u, v]
    }
}

impl FilterImpl for PadContext {
    fn init(&mut self, g: &mut FilterGraph, node: NodeId) -> Result<()> {
        let entries = std::mem::take(&mut g.nodes[node.0].opts.entries);
        let mut leftovers = Vec::new();
        for (k, v) in entries {
            match k.as_str() {
                "width" | "w" => self.w_expr = v,
                "height" | "h" => self.h_expr = v,
                "x" => self.x_expr = v,
                "y" => self.y_expr = v,
                "color" => self.rgba_color = parse_color(&v)?,
                _ => leftovers.push((k, v)),
            }
        }
        g.nodes[node.0].opts.entries = leftovers;
        Ok(())
    }

    fn query_formats(&mut self, g: &mut FilterGraph, node: NodeId) -> Result<()> {
        let list = g.alloc_pix_list(SUPPORTED_FMTS.to_vec());
        g.set_common_formats(node, list)?;
        Ok(())
    }

    fn config_props(&mut self, g: &mut FilterGraph, node: NodeId, pad: PadRef) -> Result<()> {
        match pad {
            PadRef::In(0) => {
                let inlink = g.inlink(node, 0);
                let l = &g.links[inlink.0];
                let fmt = l.format.expect("pad: format negotiated");
                let desc = pixdesc::descriptor(fmt);
                self.fmt = fmt;
                self.in_w = l.w as usize;
                self.in_h = l.h as usize;
                self.hsub = desc.log2_chroma_w as u32;
                self.vsub = desc.log2_chroma_h as u32;
                self.color_range = l.color_range;

                let iw = self.in_w as f64;
                let ih = self.in_h as f64;
                let mut ow = eval_pad_expr(&self.w_expr, iw, ih, f64::NAN, f64::NAN).unwrap_or(iw);
                let mut oh = eval_pad_expr(&self.h_expr, iw, ih, ow, f64::NAN)?;
                if oh == 0.0 {
                    oh = ih;
                }
                ow = eval_pad_expr(&self.w_expr, iw, ih, ow, oh)?;
                if ow == 0.0 {
                    ow = iw;
                }
                let x = eval_pad_expr(&self.x_expr, iw, ih, ow, oh)?;
                let y = eval_pad_expr(&self.y_expr, iw, ih, ow, oh)?;

                // Align to chroma subsampling grid (vf_pad.c:216-222)
                let h_mask = !((1usize << self.hsub) - 1);
                let v_mask = !((1usize << self.vsub) - 1);
                let out_w = (ow as usize) & h_mask;
                let out_h = (oh as usize) & v_mask;
                let xi = if x < 0.0 {
                    ((out_w.saturating_sub(self.in_w)) / 2) & h_mask
                } else {
                    (x as usize) & h_mask
                };
                let yi = if y < 0.0 {
                    ((out_h.saturating_sub(self.in_h)) / 2) & v_mask
                } else {
                    (y as usize) & v_mask
                };

                if out_w < self.in_w
                    || out_h < self.in_h
                    || xi + self.in_w > out_w
                    || yi + self.in_h > out_h
                {
                    return Err(Error::InvalidArgument(format!(
                        "pad: input area {}x{} at ({xi},{yi}) does not fit in padded {}x{}",
                        self.in_w, self.in_h, out_w, out_h
                    )));
                }
                self.out_w = out_w;
                self.out_h = out_h;
                self.x = xi;
                self.y = yi;
                Ok(())
            }
            PadRef::Out(0) => {
                let outlink = g.outlink(node, 0);
                g.links[outlink.0].w = self.out_w as u32;
                g.links[outlink.0].h = self.out_h as u32;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn filter_frame(
        &mut self,
        g: &mut FilterGraph,
        node: NodeId,
        _pad: usize,
        frame: Frame,
    ) -> Result<()> {
        let outlink = g.outlink(node, 0);
        let mut out = Frame::alloc(self.fmt, self.out_w as u32, self.out_h as u32)?;
        out.copy_props(&frame);

        match self.fmt {
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => {
                let c = if self.fmt == PixelFormat::Rgb24 {
                    [self.rgba_color[0], self.rgba_color[1], self.rgba_color[2]]
                } else {
                    [self.rgba_color[2], self.rgba_color[1], self.rgba_color[0]]
                };
                let sls = frame.planes[0].linesize;
                let dls = out.planes[0].linesize;
                let sdata = frame.planes[0].data();
                let ddata = out.planes[0].data_mut();
                for row in 0..self.out_h {
                    let drow = &mut ddata[row * dls..row * dls + self.out_w * 3];
                    for px in drow.as_chunks_mut::<3>().0 {
                        *px = c;
                    }
                }
                for row in 0..self.in_h {
                    let dst_off = (self.y + row) * dls + self.x * 3;
                    let src_off = row * sls;
                    ddata[dst_off..dst_off + self.in_w * 3]
                        .copy_from_slice(&sdata[src_off..src_off + self.in_w * 3]);
                }
            }
            PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb | PixelFormat::Abgr => {
                let c = match self.fmt {
                    PixelFormat::Rgba => self.rgba_color,
                    PixelFormat::Bgra => [
                        self.rgba_color[2],
                        self.rgba_color[1],
                        self.rgba_color[0],
                        self.rgba_color[3],
                    ],
                    PixelFormat::Argb => [
                        self.rgba_color[3],
                        self.rgba_color[0],
                        self.rgba_color[1],
                        self.rgba_color[2],
                    ],
                    _ => [
                        self.rgba_color[3],
                        self.rgba_color[2],
                        self.rgba_color[1],
                        self.rgba_color[0],
                    ],
                };
                let sls = frame.planes[0].linesize;
                let dls = out.planes[0].linesize;
                let sdata = frame.planes[0].data();
                let ddata = out.planes[0].data_mut();
                for row in 0..self.out_h {
                    let drow = &mut ddata[row * dls..row * dls + self.out_w * 4];
                    for px in drow.as_chunks_mut::<4>().0 {
                        *px = c;
                    }
                }
                for row in 0..self.in_h {
                    let dst_off = (self.y + row) * dls + self.x * 4;
                    let src_off = row * sls;
                    ddata[dst_off..dst_off + self.in_w * 4]
                        .copy_from_slice(&sdata[src_off..src_off + self.in_w * 4]);
                }
            }
            _ => {
                // Planar YUV / Gray8
                let yuv = rgb_to_yuv(self.rgba_color, self.color_range);
                let nb_planes = frame.planes.len();
                for p in 0..nb_planes {
                    let (hsh, vsh) = if p == 1 || p == 2 {
                        (self.hsub, self.vsub)
                    } else {
                        (0, 0)
                    };
                    let fill = yuv[p.min(2)];
                    let iw = ceil_rshift(self.in_w as u32, hsh) as usize;
                    let ih = ceil_rshift(self.in_h as u32, vsh) as usize;
                    let ow = ceil_rshift(self.out_w as u32, hsh) as usize;
                    let oh = ceil_rshift(self.out_h as u32, vsh) as usize;
                    let px = self.x >> hsh;
                    let py = self.y >> vsh;

                    let sls = frame.planes[p].linesize;
                    let dls = out.planes[p].linesize;
                    let sdata = frame.planes[p].data();
                    let ddata = out.planes[p].data_mut();
                    for row in 0..oh {
                        ddata[row * dls..row * dls + ow].fill(fill);
                    }
                    for row in 0..ih {
                        let dst_off = (py + row) * dls + px;
                        let src_off = row * sls;
                        ddata[dst_off..dst_off + iw].copy_from_slice(&sdata[src_off..src_off + iw]);
                    }
                }
            }
        }

        filter_frame(g, outlink, out)
    }
}
