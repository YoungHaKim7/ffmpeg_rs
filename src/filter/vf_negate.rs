//! `negate` video filter — port of `FFmpeg/libavfilter/vf_negate.c`.
//!
//! Negates each requested component (`max - val`), with dual-architecture SIMD
//! (`aarch64` NEON `vmvnq_u8` + `x86_64` SSE2 `_mm_xor_si128`) on 8-bit planar
//! and full-component packed formats.

#![allow(clippy::needless_range_loop)]

use crate::{
    fferror::{Error, Result},
    util::{frame::Frame, pixdesc, pixfmt::PixelFormat},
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

pub static NEGATE_DEF: FilterDef = FilterDef {
    name: "negate",
    inputs: &[DEFAULT_PAD],
    outputs: &[DEFAULT_PAD],
    flags: FilterFlags(0),
    shorthand: &["components", "negate_alpha"],
    make: || Box::new(NegateContext::default()),
};

const COMP_R: u8 = 0x01;
const COMP_G: u8 = 0x02;
const COMP_B: u8 = 0x04;
const COMP_A: u8 = 0x08;
const COMP_Y: u8 = 0x10;
const COMP_U: u8 = 0x20;
const COMP_V: u8 = 0x40;

const SUPPORTED_FMTS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuv420p10le,
    PixelFormat::Yuv422p10le,
    PixelFormat::Yuv444p10le,
    PixelFormat::Yuv420p16le,
    PixelFormat::Yuv444p16le,
    PixelFormat::Gray8,
    PixelFormat::Gray16le,
    PixelFormat::Rgb24,
    PixelFormat::Bgr24,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Argb,
    PixelFormat::Abgr,
    PixelFormat::Gbrp,
    PixelFormat::Gbrap,
];

#[inline]
fn negate_row_u8(src: &[u8], dst: &mut [u8], len: usize) {
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; slice bounds checked by `i + 16 <= len`.
        unsafe {
            while i + 16 <= len {
                let v = vld1q_u8(src.as_ptr().add(i));
                vst1q_u8(dst.as_mut_ptr().add(i), vmvnq_u8(v));
                i += 16;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; slice bounds checked by `i + 16 <= len`.
        unsafe {
            let ff = _mm_set1_epi8(-1i8);
            while i + 16 <= len {
                let v = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
                _mm_storeu_si128(
                    dst.as_mut_ptr().add(i) as *mut __m128i,
                    _mm_xor_si128(v, ff),
                );
                i += 16;
            }
        }
    }
    while i < len {
        dst[i] = 255 - src[i];
        i += 1;
    }
}

pub struct NegateContext {
    requested_components: u8,
    negate_alpha: bool,
    fmt: PixelFormat,
    w: usize,
    h: usize,
    hsub: u32,
    vsub: u32,
    depth: u32,
}

impl Default for NegateContext {
    fn default() -> Self {
        Self {
            requested_components: COMP_R | COMP_G | COMP_B | COMP_Y | COMP_U | COMP_V,
            negate_alpha: false,
            fmt: PixelFormat::Yuv420p,
            w: 0,
            h: 0,
            hsub: 0,
            vsub: 0,
            depth: 8,
        }
    }
}

fn parse_components(val: &str) -> Result<u8> {
    if let Ok(n) = val.parse::<u8>() {
        return Ok(n);
    }
    let mut mask = 0u8;
    for tok in val.split('+') {
        match tok.trim() {
            "y" => mask |= COMP_Y,
            "u" => mask |= COMP_U,
            "v" => mask |= COMP_V,
            "r" => mask |= COMP_R,
            "g" => mask |= COMP_G,
            "b" => mask |= COMP_B,
            "a" => mask |= COMP_A,
            other => {
                return Err(Error::InvalidArgument(format!(
                    "negate: unknown component '{other}'"
                )));
            }
        }
    }
    Ok(mask)
}

impl FilterImpl for NegateContext {
    fn init(&mut self, g: &mut FilterGraph, node: NodeId) -> Result<()> {
        let entries = std::mem::take(&mut g.nodes[node.0].opts.entries);
        let mut leftovers = Vec::new();
        for (k, v) in entries {
            match k.as_str() {
                "components" => self.requested_components = parse_components(&v)?,
                "negate_alpha" => {
                    self.negate_alpha = matches!(v.as_str(), "1" | "true" | "yes" | "on");
                }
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
        if pad != PadRef::In(0) {
            return Ok(());
        }
        let inlink = g.inlink(node, 0);
        let l = &g.links[inlink.0];
        let fmt = l.format.expect("negate: format negotiated before config");
        let desc = pixdesc::descriptor(fmt);
        self.fmt = fmt;
        self.w = l.w as usize;
        self.h = l.h as usize;
        self.hsub = desc.log2_chroma_w as u32;
        self.vsub = desc.log2_chroma_h as u32;
        self.depth = desc.comp[0].depth as u32;
        Ok(())
    }

    fn filter_frame(
        &mut self,
        g: &mut FilterGraph,
        node: NodeId,
        _pad: usize,
        frame: Frame,
    ) -> Result<()> {
        let outlink = g.outlink(node, 0);
        let mut out = Frame::alloc(self.fmt, self.w as u32, self.h as u32)?;
        out.copy_props(&frame);

        let mut comps = self.requested_components;
        if self.negate_alpha {
            comps |= COMP_A;
        }
        let max_val: u16 = ((1u32 << self.depth) - 1) as u16;

        match self.fmt {
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => {
                let flags = if self.fmt == PixelFormat::Rgb24 {
                    [
                        comps & COMP_R != 0,
                        comps & COMP_G != 0,
                        comps & COMP_B != 0,
                    ]
                } else {
                    [
                        comps & COMP_B != 0,
                        comps & COMP_G != 0,
                        comps & COMP_R != 0,
                    ]
                };
                let all_neg = flags[0] && flags[1] && flags[2];
                let sls = frame.planes[0].linesize;
                let dls = out.planes[0].linesize;
                let sdata = frame.planes[0].data();
                let ddata = out.planes[0].data_mut();
                for y in 0..self.h {
                    let srow = &sdata[y * sls..y * sls + self.w * 3];
                    let drow = &mut ddata[y * dls..y * dls + self.w * 3];
                    if all_neg {
                        negate_row_u8(srow, drow, self.w * 3);
                    } else {
                        for x in 0..self.w {
                            for c in 0..3 {
                                drow[x * 3 + c] = if flags[c] {
                                    255 - srow[x * 3 + c]
                                } else {
                                    srow[x * 3 + c]
                                };
                            }
                        }
                    }
                }
            }
            PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Argb | PixelFormat::Abgr => {
                let flags = match self.fmt {
                    PixelFormat::Rgba => [
                        comps & COMP_R != 0,
                        comps & COMP_G != 0,
                        comps & COMP_B != 0,
                        comps & COMP_A != 0,
                    ],
                    PixelFormat::Bgra => [
                        comps & COMP_B != 0,
                        comps & COMP_G != 0,
                        comps & COMP_R != 0,
                        comps & COMP_A != 0,
                    ],
                    PixelFormat::Argb => [
                        comps & COMP_A != 0,
                        comps & COMP_R != 0,
                        comps & COMP_G != 0,
                        comps & COMP_B != 0,
                    ],
                    _ => [
                        comps & COMP_A != 0,
                        comps & COMP_B != 0,
                        comps & COMP_G != 0,
                        comps & COMP_R != 0,
                    ],
                };
                let all_neg = flags[0] && flags[1] && flags[2] && flags[3];
                let sls = frame.planes[0].linesize;
                let dls = out.planes[0].linesize;
                let sdata = frame.planes[0].data();
                let ddata = out.planes[0].data_mut();
                for y in 0..self.h {
                    let srow = &sdata[y * sls..y * sls + self.w * 4];
                    let drow = &mut ddata[y * dls..y * dls + self.w * 4];
                    if all_neg {
                        negate_row_u8(srow, drow, self.w * 4);
                    } else {
                        for x in 0..self.w {
                            for c in 0..4 {
                                drow[x * 4 + c] = if flags[c] {
                                    255 - srow[x * 4 + c]
                                } else {
                                    srow[x * 4 + c]
                                };
                            }
                        }
                    }
                }
            }
            _ => {
                // Planar YUV / Gray / GBR (8-bit or 10/16-bit LE)
                let nb_planes = frame.planes.len();
                let is_gbr = matches!(self.fmt, PixelFormat::Gbrp | PixelFormat::Gbrap);
                let plane_flags: [bool; 4] = if is_gbr {
                    [
                        comps & COMP_G != 0,
                        comps & COMP_B != 0,
                        comps & COMP_R != 0,
                        comps & COMP_A != 0,
                    ]
                } else {
                    [
                        comps & COMP_Y != 0,
                        comps & COMP_U != 0,
                        comps & COMP_V != 0,
                        comps & COMP_A != 0,
                    ]
                };
                for p in 0..nb_planes {
                    let pw = if p == 1 || p == 2 {
                        ceil_rshift(self.w as u32, self.hsub) as usize
                    } else {
                        self.w
                    };
                    let ph = if p == 1 || p == 2 {
                        ceil_rshift(self.h as u32, self.vsub) as usize
                    } else {
                        self.h
                    };
                    let sls = frame.planes[p].linesize;
                    let dls = out.planes[p].linesize;
                    let sdata = frame.planes[p].data();
                    let ddata = out.planes[p].data_mut();
                    let neg = plane_flags[p];
                    if self.depth == 8 {
                        for y in 0..ph {
                            let srow = &sdata[y * sls..y * sls + pw];
                            let drow = &mut ddata[y * dls..y * dls + pw];
                            if neg {
                                negate_row_u8(srow, drow, pw);
                            } else {
                                drow.copy_from_slice(srow);
                            }
                        }
                    } else {
                        for y in 0..ph {
                            let srow = &sdata[y * sls..y * sls + pw * 2];
                            let drow = &mut ddata[y * dls..y * dls + pw * 2];
                            if neg {
                                for x in 0..pw {
                                    let v = u16::from_le_bytes([srow[x * 2], srow[x * 2 + 1]]);
                                    let nv = max_val.saturating_sub(v).to_le_bytes();
                                    drow[x * 2] = nv[0];
                                    drow[x * 2 + 1] = nv[1];
                                }
                            } else {
                                drow.copy_from_slice(srow);
                            }
                        }
                    }
                }
            }
        }

        filter_frame(g, outlink, out)
    }
}
