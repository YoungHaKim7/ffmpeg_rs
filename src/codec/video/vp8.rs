//! VP8 video decoder — port of `FFmpeg/libavcodec/vp8.c`, `vp8data.{h,c}`,
//! `vp8dsp.c`, and VP8 intra prediction from `h264pred.c`.
//!
//! Supports all VP8 profiles (0–3: 6-tap/4-tap epel and bilinear MC, normal and
//! simple loop filters), multi-partition token streams (1/2/4/8 partitions),
//! segmentation (relative and absolute quant/filter deltas + persistent seg
//! map), loop-filter reference/mode deltas, golden/altref reference swapping,
//! invisible altref frames (`show_frame == 0`), and arbitrary odd frame
//! dimensions (cropped cleanly from the 16×16-aligned macroblock planes).

pub mod dsp;
pub mod tables;

use std::sync::Arc;

use crate::{
    codec::{
        packet::Packet, params::CodecParameters, traits::Decoder, video::vpx_rac::VpxRangeCoder,
    },
    fferror::{Error, Result},
    util::{
        color::{ColorRange, ColorSpace},
        frame::Frame,
        pixfmt::PixelFormat,
    },
};

use dsp::{
    SUBPEL_IDX, emulated_edge_mc_8, pred4x4, pred8x8, pred16x16, put_vp8_mc,
    vp8_h_loop_filter_simple, vp8_h_loop_filter8uv, vp8_h_loop_filter8uv_inner,
    vp8_h_loop_filter16y, vp8_h_loop_filter16y_inner, vp8_idct_add, vp8_idct_dc_add,
    vp8_idct_dc_add4uv, vp8_idct_dc_add4y, vp8_luma_dc_wht, vp8_luma_dc_wht_dc,
    vp8_v_loop_filter_simple, vp8_v_loop_filter8uv, vp8_v_loop_filter8uv_inner,
    vp8_v_loop_filter16y, vp8_v_loop_filter16y_inner,
};
use tables::*;

const MARGIN: i32 = 16 << 2;
const EDGE_EMU_LINESIZE: usize = 32;

/// HEV threshold LUT indexed by `[keyframe as usize][filter_level]`.
const HEV_THRESH_LUT: [[u8; 64]; 2] = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        3, 3, 3, 3,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 2, 2, 2,
    ],
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Vp8Mv {
    x: i16,
    y: i16,
}

impl Vp8Mv {
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.x == 0 && self.y == 0
    }

    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            x: self.x.wrapping_neg(),
            y: self.y.wrapping_neg(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct MvBounds {
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
}

impl MvBounds {
    #[inline(always)]
    fn clamp(&self, src: Vp8Mv) -> Vp8Mv {
        let lo_x = self.min_x.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let hi_x = self.max_x.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let lo_y = self.min_y.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let hi_y = self.max_y.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        Vp8Mv {
            x: src.x.clamp(lo_x, hi_x),
            y: src.y.clamp(lo_y, hi_y),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct FilterStrength {
    filter_level: u8,
    inner_limit: u8,
    inner_filter: bool,
}

#[derive(Clone, Copy, Debug)]
struct Vp8Macroblock {
    skip: bool,
    mode: u8,
    ref_frame: u8,
    partitioning: u8,
    chroma_pred_mode: u8,
    segment: u8,
    intra4x4_pred_mode_mb: [u8; 16],
    intra4x4_pred_mode_top: [u8; 4],
    mv: Vp8Mv,
    bmv: [Vp8Mv; 16],
}

impl Default for Vp8Macroblock {
    fn default() -> Self {
        Self {
            skip: false,
            mode: 0,
            ref_frame: VP8_FRAME_CURRENT,
            partitioning: VP8_SPLITMVMODE_NONE,
            chroma_pred_mode: 0,
            segment: 0,
            intra4x4_pred_mode_mb: [0; 16],
            intra4x4_pred_mode_top: [DC_PRED; 4],
            mv: Vp8Mv::default(),
            bmv: [Vp8Mv::default(); 16],
        }
    }
}

#[derive(Clone, Debug)]
struct Vp8Probs {
    segmentid: [u8; 3],
    mbskip: u8,
    intra: u8,
    last: u8,
    golden: u8,
    pred16x16: [u8; 4],
    pred8x8c: [u8; 3],
    token: [[[[u8; 11]; 3]; 16]; 4],
    mvc: [[u8; 19]; 2],
}

impl Default for Vp8Probs {
    fn default() -> Self {
        let mut p = Self {
            segmentid: [255; 3],
            mbskip: 0,
            intra: 0,
            last: 0,
            golden: 0,
            pred16x16: VP8_PRED16X16_PROB_INTER,
            pred8x8c: VP8_PRED8X8C_PROB_INTER,
            token: [[[[0; 11]; 3]; 16]; 4],
            mvc: VP8_MV_DEFAULT_PROB,
        };
        p.reset_tokens();
        p
    }
}

impl Vp8Probs {
    fn reset_tokens(&mut self) {
        for i in 0..4 {
            for j in 0..16 {
                self.token[i][j] = VP8_TOKEN_DEFAULT_PROBS[i][VP8_COEFF_BAND[j]];
            }
        }
    }

    fn reset_keyframe(&mut self) {
        self.reset_tokens();
        self.pred16x16 = VP8_PRED16X16_PROB_INTER;
        self.pred8x8c = VP8_PRED8X8C_PROB_INTER;
        self.mvc = VP8_MV_DEFAULT_PROB;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Segmentation {
    enabled: bool,
    update_map: bool,
    update_feature_data: bool,
    absolute_vals: bool,
    base_quant: [i8; 4],
    filter_level: [i8; 4],
}

#[derive(Clone, Copy, Debug, Default)]
struct LfDelta {
    enabled: bool,
    update: bool,
    ref_delta: [i8; 4],
    mode_delta: [i8; 8],
}

#[derive(Clone, Copy, Debug, Default)]
struct FilterParams {
    simple: bool,
    level: u8,
    sharpness: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct QuantMatrix {
    luma_qmul: [i16; 2],
    luma_dc_qmul: [i16; 2],
    chroma_qmul: [i16; 2],
}

/// Internal reference picture buffer aligned to 16×16 macroblock boundaries.
#[derive(Clone)]
struct RefBuffer {
    width: usize,
    height: usize,
    linesize: usize,
    uvlinesize: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    seg_map: Vec<u8>,
}

impl RefBuffer {
    fn new(width: usize, height: usize) -> Self {
        let mb_w = width.div_ceil(16);
        let mb_h = height.div_ceil(16);
        let linesize = mb_w * 16;
        let uvlinesize = mb_w * 8;
        Self {
            width,
            height,
            linesize,
            uvlinesize,
            y: vec![0u8; linesize * (mb_h * 16)],
            u: vec![0u8; uvlinesize * (mb_h * 8)],
            v: vec![0u8; uvlinesize * (mb_h * 8)],
            seg_map: vec![0u8; mb_w * mb_h],
        }
    }

    /// Crop the 16×16-padded decode buffer into a public [`Frame`] at exact
    /// `(width, height)`.
    fn to_frame(
        &self,
        colorspace: ColorSpace,
        color_range: ColorRange,
        pts: i64,
        duration: i64,
    ) -> Result<Frame> {
        let mut frame = Frame::alloc(PixelFormat::Yuv420p, self.width as u32, self.height as u32)?;
        let cw = self.width.div_ceil(2);
        let ch = self.height.div_ceil(2);

        let dst_ls0 = frame.linesize(0);
        let dst0 = frame.plane_mut(0);
        for row in 0..self.height {
            let src_start = row * self.linesize;
            let dst_start = row * dst_ls0;
            dst0[dst_start..dst_start + self.width]
                .copy_from_slice(&self.y[src_start..src_start + self.width]);
        }
        let dst_ls1 = frame.linesize(1);
        let dst1 = frame.plane_mut(1);
        for row in 0..ch {
            let src_start = row * self.uvlinesize;
            let dst_start = row * dst_ls1;
            dst1[dst_start..dst_start + cw].copy_from_slice(&self.u[src_start..src_start + cw]);
        }
        let dst_ls2 = frame.linesize(2);
        let dst2 = frame.plane_mut(2);
        for row in 0..ch {
            let src_start = row * self.uvlinesize;
            let dst_start = row * dst_ls2;
            dst2[dst_start..dst_start + cw].copy_from_slice(&self.v[src_start..src_start + cw]);
        }
        frame.pts = pts;
        frame.duration = duration;
        frame.color_space = colorspace;
        frame.color_range = color_range;
        Ok(frame)
    }
}

/// Scratch workspace reused across macroblocks during decoding.
struct MbScratch {
    block: [[[i16; 16]; 4]; 6],
    block_dc: [i16; 16],
    non_zero_count_cache: [[u8; 4]; 6],
    left_nnz: [u8; 9],
    edge_emu_buffer: [u8; 21 * EDGE_EMU_LINESIZE],
}

impl Default for MbScratch {
    fn default() -> Self {
        Self {
            block: [[[0; 16]; 4]; 6],
            block_dc: [0; 16],
            non_zero_count_cache: [[0; 4]; 6],
            left_nnz: [0; 9],
            edge_emu_buffer: [0; 21 * EDGE_EMU_LINESIZE],
        }
    }
}

/// Frame-header fields parsed from each VP8 packet.
#[derive(Clone, Copy, Debug)]
struct FrameHeader {
    keyframe: bool,
    profile: u8,
    invisible: bool,
    colorspace: u8,
    fullrange: bool,
    update_last: bool,
    update_golden: i8,
    update_altref: i8,
    update_probabilities: bool,
    mbskip_enabled: bool,
    sign_bias: [u8; 4],
    num_coeff_partitions: usize,
    partition_ranges: [(usize, usize); 8],
    qmat: [QuantMatrix; 4],
    filter: FilterParams,
}

/// Native VP8 video decoder (`FFmpeg/libavcodec/vp8.c`).
pub struct Vp8Decoder {
    width: usize,
    height: usize,
    mb_width: usize,
    mb_height: usize,

    prob: Vp8Probs,
    saved_prob: Vp8Probs,
    segmentation: Segmentation,
    lf_delta: LfDelta,

    /// Reference slots: `[CURRENT, PREVIOUS, GOLDEN, ALTREF]`.
    framep: [Option<Arc<RefBuffer>>; 4],

    // Reusable per-frame tables sized to `mb_width`/`mb_height`.
    macroblocks: Vec<Vp8Macroblock>,
    top_nnz: Vec<[u8; 9]>,
    top_border: Vec<[u8; 32]>,
    filter_strength: Vec<FilterStrength>,
    scratch: MbScratch,

    pending: Option<Frame>,
    draining: bool,
}

impl Default for Vp8Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp8Decoder {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            prob: Vp8Probs::default(),
            saved_prob: Vp8Probs::default(),
            segmentation: Segmentation::default(),
            lf_delta: LfDelta::default(),
            framep: [None, None, None, None],
            macroblocks: Vec::new(),
            top_nnz: Vec::new(),
            top_border: Vec::new(),
            filter_strength: Vec::new(),
            scratch: MbScratch::default(),
            pending: None,
            draining: false,
        }
    }

    /// Flush reference buffers and reset internal decoder state.
    pub fn flush(&mut self) {
        self.framep = [None, None, None, None];
        self.pending = None;
        self.draining = false;
    }

    /// Decode a single VP8 compressed frame packet, returning `Ok(Some(frame))`
    /// for visible frames or `Ok(None)` for invisible altref frames.
    pub fn decode_frame_bytes(
        &mut self,
        data: &[u8],
        pts: i64,
        duration: i64,
    ) -> Result<Option<Frame>> {
        if data.len() < 3 {
            return Err(Error::InvalidData(
                "VP8 packet too short (< 3 bytes)".into(),
            ));
        }

        let keyframe = (data[0] & 1) == 0;
        let profile = (data[0] >> 1) & 7;
        let invisible = (data[0] & 0x10) == 0;
        let header_size =
            ((data[0] as usize) | ((data[1] as usize) << 8) | ((data[2] as usize) << 16)) >> 5;
        let mut pos = 3usize;

        let mut width = self.width;
        let mut height = self.height;

        if keyframe {
            if data.len() < pos + 7 {
                return Err(Error::InvalidData("VP8 keyframe truncated".into()));
            }
            if data[pos] != 0x9D || data[pos + 1] != 0x01 || data[pos + 2] != 0x2A {
                return Err(Error::InvalidData("invalid VP8 keyframe start code".into()));
            }
            width = (u16::from_le_bytes([data[pos + 3], data[pos + 4]]) & 0x3FFF) as usize;
            height = (u16::from_le_bytes([data[pos + 5], data[pos + 6]]) & 0x3FFF) as usize;
            pos += 7;
            if width == 0 || height == 0 {
                return Err(Error::InvalidData("VP8 zero dimensions".into()));
            }
            self.prob.reset_keyframe();
            self.segmentation = Segmentation::default();
            self.lf_delta = LfDelta::default();
        }

        if header_size > data.len() - pos {
            return Err(Error::InvalidData(
                "VP8 partition 0 size exceeds packet length".into(),
            ));
        }

        let mut c = VpxRangeCoder::new(&data[pos..pos + header_size])?;
        pos += header_size;

        let (colorspace, fullrange) = if keyframe {
            let cs = c.get_bit() as u8;
            let fr = c.get_bit();
            (cs, fr)
        } else {
            (0, false)
        };

        // Segmentation header
        self.segmentation.enabled = c.get_bit();
        if self.segmentation.enabled {
            self.parse_segment_info(&mut c);
        } else {
            self.segmentation.update_map = false;
        }

        // Loop filter header
        let filter = FilterParams {
            simple: c.get_bit(),
            level: c.get_uint(6) as u8,
            sharpness: c.get_uint(3) as u8,
        };

        self.lf_delta.enabled = c.get_bit();
        if self.lf_delta.enabled {
            self.lf_delta.update = c.get_bit();
            if self.lf_delta.update {
                self.update_lf_deltas(&mut c);
            }
        }

        // Token partitions
        let num_coeff_partitions = 1usize << c.get_uint(2);
        let size_bytes = 3 * (num_coeff_partitions - 1);
        if data.len() - pos < size_bytes {
            return Err(Error::InvalidData(
                "VP8 partition size table truncated".into(),
            ));
        }
        let sizes_slice = &data[pos..pos + size_bytes];
        pos += size_bytes;

        let mut partition_ranges = [(0usize, 0usize); 8];
        for (i, slot) in partition_ranges
            .iter_mut()
            .enumerate()
            .take(num_coeff_partitions - 1)
        {
            let sz = (sizes_slice[3 * i] as usize)
                | ((sizes_slice[3 * i + 1] as usize) << 8)
                | ((sizes_slice[3 * i + 2] as usize) << 16);
            if data.len() - pos < sz {
                return Err(Error::InvalidData("VP8 token partition truncated".into()));
            }
            *slot = (pos, pos + sz);
            pos += sz;
        }
        partition_ranges[num_coeff_partitions - 1] = (pos, data.len());

        // Update dimensions if changed
        if self.macroblocks.is_empty() || width != self.width || height != self.height {
            self.update_dimensions(width, height);
        }

        let qmat = self.parse_quants(&mut c);

        let mut sign_bias = [0u8; 4];
        let (update_golden, update_altref) = if keyframe {
            (VP8_FRAME_CURRENT as i8, VP8_FRAME_CURRENT as i8)
        } else {
            let ug_flag = c.get_bit();
            let ua_flag = c.get_bit();
            let ug = ref_to_update(&mut c, ug_flag, VP8_FRAME_GOLDEN);
            let ua = ref_to_update(&mut c, ua_flag, VP8_FRAME_ALTREF);
            sign_bias[VP8_FRAME_GOLDEN as usize] = c.get_bit() as u8;
            sign_bias[VP8_FRAME_ALTREF as usize] = c.get_bit() as u8;
            (ug, ua)
        };

        let update_probabilities = c.get_bit();
        if !update_probabilities {
            self.saved_prob = self.prob.clone();
        }

        let update_last = keyframe || c.get_bit();
        self.update_token_probs(&mut c);

        let mbskip_enabled = c.get_bit();
        if mbskip_enabled {
            self.prob.mbskip = c.get_uint(8) as u8;
        }

        if !keyframe {
            self.prob.intra = c.get_uint(8) as u8;
            self.prob.last = c.get_uint(8) as u8;
            self.prob.golden = c.get_uint(8) as u8;
            self.update_mode_and_mv_probs(&mut c);
        }

        if !keyframe
            && (self.framep[VP8_FRAME_PREVIOUS as usize].is_none()
                || self.framep[VP8_FRAME_GOLDEN as usize].is_none()
                || self.framep[VP8_FRAME_ALTREF as usize].is_none())
        {
            if !update_probabilities {
                self.prob = self.saved_prob.clone();
            }
            return Err(Error::InvalidData(
                "VP8 interframe received before any keyframe".into(),
            ));
        }

        let hdr = FrameHeader {
            keyframe,
            profile,
            invisible,
            colorspace,
            fullrange,
            update_last,
            update_golden,
            update_altref,
            update_probabilities,
            mbskip_enabled,
            sign_bias,
            num_coeff_partitions,
            partition_ranges,
            qmat,
            filter,
        };

        let prev_current = self.framep[VP8_FRAME_CURRENT as usize].clone();
        let mut cur = RefBuffer::new(width, height);

        // Pass 1: decode all macroblock modes and motion vectors from partition 0
        // (using 2D `(mb_height + 1) * (mb_width + 1)` grid with row 0 / col 0 sentinels).
        let decode_res = self.decode_all_mb_modes(
            &mut c,
            &hdr,
            &mut cur.seg_map,
            prev_current.as_deref().map(|r| r.seg_map.as_slice()),
        );
        if let Err(e) = decode_res {
            if !hdr.update_probabilities {
                self.prob = self.saved_prob.clone();
            }
            return Err(e);
        }

        // Open coefficient partition range coders.
        let mut coeff_parts: Vec<VpxRangeCoder<'_>> = Vec::with_capacity(hdr.num_coeff_partitions);
        for &(start, end) in &hdr.partition_ranges[..hdr.num_coeff_partitions] {
            match VpxRangeCoder::new(&data[start..end]) {
                Ok(rc) => coeff_parts.push(rc),
                Err(e) => {
                    if !hdr.update_probabilities {
                        self.prob = self.saved_prob.clone();
                    }
                    return Err(e);
                }
            }
        }

        // Pass 2: decode coefficients, intra/inter predict, IDCT, and loop-filter
        // row by row.
        self.top_nnz.fill([0; 9]);
        let deblock_filter = hdr.filter.level > 0;
        let mb_stride = self.mb_width + 1;

        for mb_y in 0..self.mb_height {
            self.scratch.left_nnz = [0; 9];
            let part_idx = mb_y & (hdr.num_coeff_partitions - 1);

            for mb_x in 0..self.mb_width {
                let mb_idx = (mb_y + 1) * mb_stride + (mb_x + 1);
                let mut mb = self.macroblocks[mb_idx];

                if !mb.skip {
                    if coeff_parts[part_idx].is_end() {
                        if !hdr.update_probabilities {
                            self.prob = self.saved_prob.clone();
                        }
                        return Err(Error::InvalidData(
                            "VP8 coefficient partition overrun".into(),
                        ));
                    }
                    let nnz_total =
                        self.decode_mb_coeffs(&mut coeff_parts[part_idx], &hdr, &mb, mb_x);
                    if nnz_total == 0 {
                        mb.skip = true;
                        self.macroblocks[mb_idx].skip = true;
                    }
                }

                if mb.mode <= MODE_I4X4 {
                    self.intra_predict(
                        &mut cur,
                        &mb,
                        mb_x,
                        mb_y,
                        deblock_filter,
                        hdr.filter.simple,
                    );
                } else {
                    self.inter_predict(&mut cur, &mb, mb_x, mb_y, hdr.profile);
                }

                if !mb.skip {
                    self.idct_mb(&mut cur, &mb, mb_x, mb_y);
                } else {
                    self.scratch.left_nnz[..8].fill(0);
                    self.top_nnz[mb_x][..8].fill(0);
                    if mb.mode != MODE_I4X4 && mb.mode != VP8_MVMODE_SPLIT {
                        self.scratch.left_nnz[8] = 0;
                        self.top_nnz[mb_x][8] = 0;
                    }
                }

                if deblock_filter {
                    self.filter_strength[mb_x] = self.filter_level_for_mb(&hdr, &mb);
                }
            }

            if deblock_filter {
                self.filter_mb_row(&mut cur, &hdr, mb_y);
            }
        }

        // Update reference frame slots (`framep` <- `next_framep`).
        let cur_arc = Arc::new(cur);
        self.framep[VP8_FRAME_CURRENT as usize] = Some(Arc::clone(&cur_arc));

        let next_altref = if hdr.update_altref >= 0 {
            self.framep[hdr.update_altref as usize].clone()
        } else {
            self.framep[VP8_FRAME_ALTREF as usize].clone()
        };
        let next_golden = if hdr.update_golden >= 0 {
            self.framep[hdr.update_golden as usize].clone()
        } else {
            self.framep[VP8_FRAME_GOLDEN as usize].clone()
        };
        let next_prev = if hdr.update_last {
            Some(Arc::clone(&cur_arc))
        } else {
            self.framep[VP8_FRAME_PREVIOUS as usize].clone()
        };
        self.framep[VP8_FRAME_ALTREF as usize] = next_altref;
        self.framep[VP8_FRAME_GOLDEN as usize] = next_golden;
        self.framep[VP8_FRAME_PREVIOUS as usize] = next_prev;
        self.framep[VP8_FRAME_CURRENT as usize] = Some(Arc::clone(&cur_arc));

        if !hdr.update_probabilities {
            self.prob = self.saved_prob.clone();
        }

        if hdr.invisible {
            Ok(None)
        } else {
            let cs = if hdr.colorspace == 0 {
                ColorSpace::Bt470bg
            } else {
                ColorSpace::Unspecified
            };
            let cr = if hdr.fullrange {
                ColorRange::Jpeg
            } else {
                ColorRange::Mpeg
            };
            let frame = cur_arc.to_frame(cs, cr, pts, duration)?;
            Ok(Some(frame))
        }
    }

    fn update_dimensions(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
        self.mb_width = width.div_ceil(16);
        self.mb_height = height.div_ceil(16);
        self.framep = [None, None, None, None];
        let grid_size = (self.mb_width + 1) * (self.mb_height + 1);
        self.macroblocks = vec![Vp8Macroblock::default(); grid_size];
        self.top_nnz = vec![[0u8; 9]; self.mb_width];
        self.top_border = vec![[0u8; 32]; self.mb_width + 1];
        self.filter_strength = vec![FilterStrength::default(); self.mb_width];
    }

    fn parse_segment_info(&mut self, c: &mut VpxRangeCoder<'_>) {
        self.segmentation.update_map = c.get_bit();
        self.segmentation.update_feature_data = c.get_bit();
        if self.segmentation.update_feature_data {
            self.segmentation.absolute_vals = c.get_bit();
            for q in &mut self.segmentation.base_quant {
                *q = c.get_sint(7) as i8;
            }
            for f in &mut self.segmentation.filter_level {
                *f = c.get_sint(6) as i8;
            }
        }
        if self.segmentation.update_map {
            for p in &mut self.prob.segmentid {
                *p = if c.get_bit() {
                    c.get_uint(8) as u8
                } else {
                    255
                };
            }
        }
    }

    fn update_lf_deltas(&mut self, c: &mut VpxRangeCoder<'_>) {
        for r in &mut self.lf_delta.ref_delta {
            if c.get_bit() {
                let mut v = c.get_uint(6) as i8;
                if c.get_bit() {
                    v = -v;
                }
                *r = v;
            }
        }
        for m in &mut self.lf_delta.mode_delta[MODE_I4X4 as usize..=VP8_MVMODE_SPLIT as usize] {
            if c.get_bit() {
                let mut v = c.get_uint(6) as i8;
                if c.get_bit() {
                    v = -v;
                }
                *m = v;
            }
        }
    }

    fn parse_quants(&self, c: &mut VpxRangeCoder<'_>) -> [QuantMatrix; 4] {
        let yac_qi = c.get_uint(7) as i32;
        let ydc_delta = c.get_sint(4);
        let y2dc_delta = c.get_sint(4);
        let y2ac_delta = c.get_sint(4);
        let uvdc_delta = c.get_sint(4);
        let uvac_delta = c.get_sint(4);

        let mut qmat = [QuantMatrix::default(); 4];
        for (i, qm) in qmat.iter_mut().enumerate() {
            let base_qi = if self.segmentation.enabled {
                let sq = self.segmentation.base_quant[i] as i32;
                if self.segmentation.absolute_vals {
                    sq
                } else {
                    sq + yac_qi
                }
            } else {
                yac_qi
            };
            qm.luma_qmul[0] = VP8_DC_QLOOKUP[(base_qi + ydc_delta).clamp(0, 127) as usize] as i16;
            qm.luma_qmul[1] = VP8_AC_QLOOKUP[base_qi.clamp(0, 127) as usize] as i16;
            qm.luma_dc_qmul[0] =
                (VP8_DC_QLOOKUP[(base_qi + y2dc_delta).clamp(0, 127) as usize] as i16) * 2;
            let y2ac = ((VP8_AC_QLOOKUP[(base_qi + y2ac_delta).clamp(0, 127) as usize] as i32
                * 101581)
                >> 16)
                .max(8);
            qm.luma_dc_qmul[1] = y2ac as i16;
            qm.chroma_qmul[0] =
                (VP8_DC_QLOOKUP[(base_qi + uvdc_delta).clamp(0, 127) as usize] as i16).min(132);
            qm.chroma_qmul[1] =
                VP8_AC_QLOOKUP[(base_qi + uvac_delta).clamp(0, 127) as usize] as i16;
        }
        qmat
    }

    fn update_token_probs(&mut self, c: &mut VpxRangeCoder<'_>) {
        for i in 0..4 {
            for j in 0..8 {
                for k in 0..3 {
                    for l in 0..11 {
                        if c.get_prob(VP8_TOKEN_UPDATE_PROBS[i][j][k][l]) {
                            let prob = c.get_uint(8) as u8;
                            for &idx in &VP8_COEFF_BAND_INDEXES[j] {
                                if idx < 0 {
                                    break;
                                }
                                self.prob.token[i][idx as usize][k][l] = prob;
                            }
                        }
                    }
                }
            }
        }
    }

    fn update_mode_and_mv_probs(&mut self, c: &mut VpxRangeCoder<'_>) {
        if c.get_bit() {
            for p in &mut self.prob.pred16x16 {
                *p = c.get_uint(8) as u8;
            }
        }
        if c.get_bit() {
            for p in &mut self.prob.pred8x8c {
                *p = c.get_uint(8) as u8;
            }
        }
        for i in 0..2 {
            for j in 0..19 {
                if c.get_prob(VP8_MV_UPDATE_PROB[i][j]) {
                    self.prob.mvc[i][j] = c.get_nn();
                }
            }
        }
    }

    fn decode_all_mb_modes(
        &mut self,
        c: &mut VpxRangeCoder<'_>,
        hdr: &FrameHeader,
        cur_seg_map: &mut [u8],
        prev_seg_map: Option<&[u8]>,
    ) -> Result<()> {
        let mb_stride = self.mb_width + 1;
        // Clear sentinel top row and left column.
        self.macroblocks[..mb_stride].fill(Vp8Macroblock::default());
        for y in 1..=self.mb_height {
            self.macroblocks[y * mb_stride] = Vp8Macroblock::default();
        }

        let mut mv_bounds = MvBounds {
            min_x: 0,
            max_x: 0,
            min_y: -MARGIN,
            max_y: (((self.mb_height as i32) - 1) << 6) + MARGIN,
        };

        for mb_y in 0..self.mb_height {
            let mut intra4x4_left = [DC_PRED; 4];
            mv_bounds.min_x = -MARGIN;
            mv_bounds.max_x = (((self.mb_width as i32) - 1) << 6) + MARGIN;

            for mb_x in 0..self.mb_width {
                if c.is_end() {
                    return Err(Error::InvalidData("VP8 partition 0 overrun".into()));
                }
                let mb_xy = mb_y * self.mb_width + mb_x;
                let mb_idx = (mb_y + 1) * mb_stride + (mb_x + 1);
                let top_idx = mb_y * mb_stride + (mb_x + 1);
                let left_idx = mb_idx - 1;
                let tl_idx = top_idx - 1;

                if mb_y == 0 {
                    self.macroblocks[top_idx].intra4x4_pred_mode_top = [DC_PRED; 4];
                }

                let top_mb = self.macroblocks[top_idx];
                let left_mb = self.macroblocks[left_idx];
                let tl_mb = self.macroblocks[tl_idx];

                let mut mb = Vp8Macroblock::default();

                // Segment ID
                let seg = if self.segmentation.update_map {
                    let bit = c.get_prob_u8(self.prob.segmentid[0]);
                    c.get_prob_u8(self.prob.segmentid[1 + bit as usize]) + 2 * bit
                } else if self.segmentation.enabled {
                    prev_seg_map.map_or(cur_seg_map[mb_xy], |m| m[mb_xy])
                } else {
                    0
                };
                cur_seg_map[mb_xy] = seg;
                mb.segment = seg;

                mb.skip = hdr.mbskip_enabled && c.get_prob(self.prob.mbskip);

                if hdr.keyframe {
                    mb.mode = c.get_tree(&VP8_PRED16X16_TREE_INTRA, &VP8_PRED16X16_PROB_INTRA);
                    if mb.mode == MODE_I4X4 {
                        mb.intra4x4_pred_mode_top = top_mb.intra4x4_pred_mode_top;
                        for y in 0..4 {
                            for x in 0..4 {
                                let t_mode = mb.intra4x4_pred_mode_top[x] as usize;
                                let l_mode = intra4x4_left[y] as usize;
                                let m = c.get_tree(
                                    &VP8_PRED4X4_TREE,
                                    &VP8_PRED4X4_PROB_INTRA[t_mode][l_mode],
                                );
                                mb.intra4x4_pred_mode_mb[y * 4 + x] = m;
                                mb.intra4x4_pred_mode_top[x] = m;
                                intra4x4_left[y] = m;
                            }
                        }
                    } else {
                        let m = VP8_PRED4X4_MODE[mb.mode as usize];
                        mb.intra4x4_pred_mode_top = [m; 4];
                        intra4x4_left = [m; 4];
                    }
                    mb.chroma_pred_mode = c.get_tree(&VP8_PRED8X8C_TREE, &VP8_PRED8X8C_PROB_INTRA);
                    mb.ref_frame = VP8_FRAME_CURRENT;
                } else if c.get_prob(self.prob.intra) {
                    // Inter macroblock
                    mb.ref_frame = if c.get_prob(self.prob.last) {
                        if c.get_prob(self.prob.golden) {
                            VP8_FRAME_ALTREF
                        } else {
                            VP8_FRAME_GOLDEN
                        }
                    } else {
                        VP8_FRAME_PREVIOUS
                    };
                    self.decode_mvs(c, hdr, &mv_bounds, &mut mb, &top_mb, &left_mb, &tl_mb);
                } else {
                    // Intra macroblock inside an interframe
                    mb.mode = c.get_tree(&VP8_PRED16X16_TREE_INTER, &self.prob.pred16x16);
                    if mb.mode == MODE_I4X4 {
                        for m in &mut mb.intra4x4_pred_mode_mb {
                            *m = c.get_tree(&VP8_PRED4X4_TREE, &VP8_PRED4X4_PROB_INTER);
                        }
                    }
                    mb.chroma_pred_mode = c.get_tree(&VP8_PRED8X8C_TREE, &self.prob.pred8x8c);
                    mb.ref_frame = VP8_FRAME_CURRENT;
                    mb.partitioning = VP8_SPLITMVMODE_NONE;
                    mb.bmv[0] = Vp8Mv::default();
                }

                self.macroblocks[mb_idx] = mb;
                mv_bounds.min_x -= 64;
                mv_bounds.max_x -= 64;
            }
            mv_bounds.min_y -= 64;
            mv_bounds.max_y -= 64;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_mvs(
        &self,
        c: &mut VpxRangeCoder<'_>,
        hdr: &FrameHeader,
        mv_bounds: &MvBounds,
        mb: &mut Vp8Macroblock,
        top_mb: &Vp8Macroblock,
        left_mb: &Vp8Macroblock,
        tl_mb: &Vp8Macroblock,
    ) {
        const CNT_ZERO: usize = 0;
        const CNT_NEAREST: usize = 1;
        const CNT_NEAR: usize = 2;
        const CNT_SPLITMV: usize = 3;

        let edges = [top_mb, left_mb, tl_mb];
        let cur_sign_bias = hdr.sign_bias[mb.ref_frame as usize];
        let mut near_mv = [Vp8Mv::default(); 4];
        let mut cnt = [0u8; 4];
        let mut idx = CNT_ZERO;

        for (n, edge) in edges.iter().enumerate() {
            let edge_ref = edge.ref_frame;
            if edge_ref != VP8_FRAME_CURRENT {
                let mut mv = edge.mv;
                if !mv.is_zero() {
                    if cur_sign_bias != hdr.sign_bias[edge_ref as usize] {
                        mv = mv.neg();
                    }
                    if n == 0 || mv != near_mv[idx] {
                        idx += 1;
                        near_mv[idx] = mv;
                    }
                    cnt[idx] += 1 + u8::from(n != 2);
                } else {
                    cnt[CNT_ZERO] += 1 + u8::from(n != 2);
                }
            }
        }

        mb.partitioning = VP8_SPLITMVMODE_NONE;
        if c.get_prob(VP8_MODE_CONTEXTS[cnt[CNT_ZERO] as usize][0]) {
            mb.mode = VP8_MVMODE_MV;

            if cnt[CNT_SPLITMV] != 0 && near_mv[1] == near_mv[3] {
                cnt[CNT_NEAREST] += 1;
            }
            if cnt[CNT_NEAR] > cnt[CNT_NEAREST] {
                cnt.swap(CNT_NEAREST, CNT_NEAR);
                near_mv.swap(CNT_NEAREST, CNT_NEAR);
            }

            if c.get_prob(VP8_MODE_CONTEXTS[cnt[CNT_NEAREST] as usize][1]) {
                if c.get_prob(VP8_MODE_CONTEXTS[cnt[CNT_NEAR] as usize][2]) {
                    let best_idx = CNT_ZERO + usize::from(cnt[CNT_NEAREST] >= cnt[CNT_ZERO]);
                    mb.mv = mv_bounds.clamp(near_mv[best_idx]);
                    let split_ctx = (usize::from(left_mb.mode == VP8_MVMODE_SPLIT)
                        + usize::from(top_mb.mode == VP8_MVMODE_SPLIT))
                        * 2
                        + usize::from(tl_mb.mode == VP8_MVMODE_SPLIT);

                    if c.get_prob(VP8_MODE_CONTEXTS[split_ctx][3]) {
                        mb.mode = VP8_MVMODE_SPLIT;
                        let num = self.decode_splitmvs(c, mb, top_mb, left_mb);
                        mb.mv = mb.bmv[num - 1];
                    } else {
                        mb.mv.y = mb
                            .mv
                            .y
                            .wrapping_add(read_mv_component(c, &self.prob.mvc[0]));
                        mb.mv.x = mb
                            .mv
                            .x
                            .wrapping_add(read_mv_component(c, &self.prob.mvc[1]));
                        mb.bmv[0] = mb.mv;
                    }
                } else {
                    mb.mv = mv_bounds.clamp(near_mv[CNT_NEAR]);
                    mb.bmv[0] = mb.mv;
                }
            } else {
                mb.mv = mv_bounds.clamp(near_mv[CNT_NEAREST]);
                mb.bmv[0] = mb.mv;
            }
        } else {
            mb.mode = VP8_MVMODE_ZERO;
            mb.mv = Vp8Mv::default();
            mb.bmv[0] = mb.mv;
        }
    }

    fn decode_splitmvs(
        &self,
        c: &mut VpxRangeCoder<'_>,
        mb: &mut Vp8Macroblock,
        top_mb: &Vp8Macroblock,
        left_mb: &Vp8Macroblock,
    ) -> usize {
        let part_idx = if c.get_prob(VP8_MBSPLIT_PROB[0]) {
            if c.get_prob(VP8_MBSPLIT_PROB[1]) {
                VP8_SPLITMVMODE_16X8 + c.get_prob_u8(VP8_MBSPLIT_PROB[2])
            } else {
                VP8_SPLITMVMODE_8X8
            }
        } else {
            VP8_SPLITMVMODE_4X4
        };

        let num = VP8_MBSPLIT_COUNT[part_idx as usize] as usize;
        let splits_left = &VP8_MBSPLITS[left_mb.partitioning as usize];
        let splits_top = &VP8_MBSPLITS[top_mb.partitioning as usize];
        let splits_cur = &VP8_MBSPLITS[part_idx as usize];
        let firstidx = &VP8_MBFIRSTIDX[part_idx as usize];
        mb.partitioning = part_idx;

        for n in 0..num {
            let k = firstidx[n] as usize;
            let left = if (k & 3) == 0 {
                left_mb.bmv[splits_left[k + 3] as usize]
            } else {
                mb.bmv[splits_cur[k - 1] as usize]
            };
            let above = if k <= 3 {
                top_mb.bmv[splits_top[k + 12] as usize]
            } else {
                mb.bmv[splits_cur[k - 4] as usize]
            };

            let submv_prob = if left == above {
                &VP8_SUBMV_PROB[4 - usize::from(!left.is_zero())]
            } else if above.is_zero() {
                &VP8_SUBMV_PROB[2]
            } else {
                &VP8_SUBMV_PROB[1 - usize::from(!left.is_zero())]
            };

            mb.bmv[n] = if c.get_prob(submv_prob[0]) {
                if c.get_prob(submv_prob[1]) {
                    if c.get_prob(submv_prob[2]) {
                        Vp8Mv {
                            y: mb
                                .mv
                                .y
                                .wrapping_add(read_mv_component(c, &self.prob.mvc[0])),
                            x: mb
                                .mv
                                .x
                                .wrapping_add(read_mv_component(c, &self.prob.mvc[1])),
                        }
                    } else {
                        Vp8Mv::default()
                    }
                } else {
                    above
                }
            } else {
                left
            };
        }

        num
    }

    fn decode_mb_coeffs(
        &mut self,
        c: &mut VpxRangeCoder<'_>,
        hdr: &FrameHeader,
        mb: &Vp8Macroblock,
        mb_x: usize,
    ) -> usize {
        self.scratch.block = [[[0; 16]; 4]; 6];
        self.scratch.block_dc = [0; 16];

        let seg = mb.segment as usize;
        let mut luma_start = 0usize;
        let mut luma_ctx = 3usize;
        let mut nnz_total = 0usize;
        let mut block_dc = 0u8;

        if mb.mode != MODE_I4X4 && mb.mode != VP8_MVMODE_SPLIT {
            let nnz_pred = (self.top_nnz[mb_x][8] + self.scratch.left_nnz[8]) as usize;
            let nnz = decode_block_coeffs(
                c,
                &mut self.scratch.block_dc,
                &self.prob.token[1],
                0,
                nnz_pred,
                hdr.qmat[seg].luma_dc_qmul,
            );
            let nz_flag = u8::from(nnz != 0);
            self.scratch.left_nnz[8] = nz_flag;
            self.top_nnz[mb_x][8] = nz_flag;
            if nnz != 0 {
                nnz_total += nnz;
                block_dc = 1;
                let y_blocks: &mut [[[i16; 16]; 4]; 4] =
                    (&mut self.scratch.block[0..4]).try_into().unwrap();
                if nnz == 1 {
                    vp8_luma_dc_wht_dc(y_blocks, &mut self.scratch.block_dc);
                } else {
                    vp8_luma_dc_wht(y_blocks, &mut self.scratch.block_dc);
                }
            }
            luma_start = 1;
            luma_ctx = 0;
        }

        // Luma 4x4 blocks
        for y in 0..4 {
            for x in 0..4 {
                let nnz_pred = (self.scratch.left_nnz[y] + self.top_nnz[mb_x][x]) as usize;
                let nnz = decode_block_coeffs(
                    c,
                    &mut self.scratch.block[y][x],
                    &self.prob.token[luma_ctx],
                    luma_start,
                    nnz_pred,
                    hdr.qmat[seg].luma_qmul,
                );
                self.scratch.non_zero_count_cache[y][x] = nnz as u8 + block_dc;
                let nz = u8::from(nnz != 0);
                self.top_nnz[mb_x][x] = nz;
                self.scratch.left_nnz[y] = nz;
                nnz_total += nnz;
            }
        }

        // Chroma 4x4 blocks (U = plane 4, V = plane 5)
        for i in 4..6 {
            for y in 0..2 {
                for x in 0..2 {
                    let nnz_pred =
                        (self.scratch.left_nnz[i + 2 * y] + self.top_nnz[mb_x][i + 2 * x]) as usize;
                    let nnz = decode_block_coeffs(
                        c,
                        &mut self.scratch.block[i][(y << 1) + x],
                        &self.prob.token[2],
                        0,
                        nnz_pred,
                        hdr.qmat[seg].chroma_qmul,
                    );
                    self.scratch.non_zero_count_cache[i][(y << 1) + x] = nnz as u8;
                    let nz = u8::from(nnz != 0);
                    self.top_nnz[mb_x][i + 2 * x] = nz;
                    self.scratch.left_nnz[i + 2 * y] = nz;
                    nnz_total += nnz;
                }
            }
        }

        nnz_total
    }

    fn intra_predict(
        &mut self,
        cur: &mut RefBuffer,
        mb: &Vp8Macroblock,
        mb_x: usize,
        mb_y: usize,
        deblock_filter: bool,
        simple: bool,
    ) {
        let linesize = cur.linesize;
        let uvlinesize = cur.uvlinesize;
        let y_off = mb_y * 16 * linesize + mb_x * 16;
        let uv_off = mb_y * 8 * uvlinesize + mb_x * 8;

        if mb_y > 0 && deblock_filter {
            xchg_mb_border(
                &mut self.top_border,
                cur,
                y_off,
                uv_off,
                mb_x,
                self.mb_width,
                simple,
            );
        }

        if mb.mode < MODE_I4X4 {
            let mode = check_intra_pred8x8_mode_emuedge(mb.mode, mb_x, mb_y);
            pred16x16(mode, &mut cur.y, y_off, linesize);
        } else {
            let tr_top = [127u8; 4];
            let tr_right = if mb_y == 0 {
                tr_top
            } else if mb_x == self.mb_width - 1 {
                let edge_px = cur.y[y_off - linesize + 15];
                [edge_px; 4]
            } else {
                let base = y_off - linesize + 16;
                [
                    cur.y[base],
                    cur.y[base + 1],
                    cur.y[base + 2],
                    cur.y[base + 3],
                ]
            };

            if mb.skip {
                self.scratch.non_zero_count_cache[0..4].fill([0; 4]);
            }

            for y in 0..4 {
                let ptr = y_off + y * 4 * linesize;
                for x in 0..4 {
                    let topright = if (y == 0 || x == 3) && mb_y == 0 {
                        tr_top
                    } else if x == 3 {
                        tr_right
                    } else {
                        let base = ptr + 4 * x + 4 - linesize;
                        [
                            cur.y[base],
                            cur.y[base + 1],
                            cur.y[base + 2],
                            cur.y[base + 3],
                        ]
                    };

                    let have_left = mb_x > 0 || x > 0;
                    let have_top = mb_y > 0 || y > 0;
                    let raw_mode = mb.intra4x4_pred_mode_mb[y * 4 + x];
                    let (mode, copy) =
                        check_intra_pred4x4_mode_emuedge(raw_mode, have_left, have_top);

                    if copy {
                        let mut copy_dst = [0u8; 5 * 8];
                        if !have_top {
                            copy_dst[3] = 127;
                            copy_dst[4..8].fill(127);
                        } else {
                            let tbase = ptr + 4 * x - linesize;
                            copy_dst[4..8].copy_from_slice(&cur.y[tbase..tbase + 4]);
                            copy_dst[3] = if !have_left { 129 } else { cur.y[tbase - 1] };
                        }
                        if !have_left {
                            copy_dst[11] = 129;
                            copy_dst[19] = 129;
                            copy_dst[27] = 129;
                            copy_dst[35] = 129;
                        } else {
                            let lbase = ptr + 4 * x - 1;
                            copy_dst[11] = cur.y[lbase];
                            copy_dst[19] = cur.y[lbase + linesize];
                            copy_dst[27] = cur.y[lbase + 2 * linesize];
                            copy_dst[35] = cur.y[lbase + 3 * linesize];
                        }
                        pred4x4(mode, &mut copy_dst, 12, topright, 8);
                        for r in 0..4 {
                            let d = ptr + 4 * x + r * linesize;
                            let s = 12 + r * 8;
                            cur.y[d..d + 4].copy_from_slice(&copy_dst[s..s + 4]);
                        }
                    } else {
                        pred4x4(mode, &mut cur.y, ptr + 4 * x, topright, linesize);
                    }

                    let nnz = self.scratch.non_zero_count_cache[y][x];
                    if nnz == 1 {
                        vp8_idct_dc_add(
                            &mut cur.y,
                            ptr + 4 * x,
                            linesize,
                            &mut self.scratch.block[y][x],
                        );
                    } else if nnz > 1 {
                        vp8_idct_add(
                            &mut cur.y,
                            ptr + 4 * x,
                            linesize,
                            &mut self.scratch.block[y][x],
                        );
                    }
                }
            }
        }

        let chroma_mode = check_intra_pred8x8_mode_emuedge(mb.chroma_pred_mode, mb_x, mb_y);
        pred8x8(chroma_mode, &mut cur.u, uv_off, uvlinesize);
        pred8x8(chroma_mode, &mut cur.v, uv_off, uvlinesize);

        if mb_y > 0 && deblock_filter {
            // Swap back: restores deblocked row into frame and preserves pre-deblock
            // pixels inside `top_border` for subsequent macroblocks.
            xchg_mb_border(
                &mut self.top_border,
                cur,
                y_off,
                uv_off,
                mb_x,
                self.mb_width,
                simple,
            );
        }
    }

    fn inter_predict(
        &mut self,
        cur: &mut RefBuffer,
        mb: &Vp8Macroblock,
        mb_x: usize,
        mb_y: usize,
        profile: u8,
    ) {
        let x_off = (mb_x << 4) as i32;
        let y_off = (mb_y << 4) as i32;
        let width = self.mb_width * 16;
        let height = self.mb_height * 16;
        let bilinear = profile != 0;
        let ref_buf = Arc::clone(
            self.framep[mb.ref_frame as usize]
                .as_ref()
                .expect("reference frame verified present"),
        );

        match mb.partitioning {
            VP8_SPLITMVMODE_NONE => {
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 0, 0, 16, 16, width, height, mb.mv, profile,
                    bilinear,
                );
            }
            VP8_SPLITMVMODE_16X8 => {
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 0, 0, 16, 8, width, height, mb.bmv[0], profile,
                    bilinear,
                );
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 0, 8, 16, 8, width, height, mb.bmv[1], profile,
                    bilinear,
                );
            }
            VP8_SPLITMVMODE_8X16 => {
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 0, 0, 8, 16, width, height, mb.bmv[0], profile,
                    bilinear,
                );
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 8, 0, 8, 16, width, height, mb.bmv[1], profile,
                    bilinear,
                );
            }
            VP8_SPLITMVMODE_8X8 => {
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 0, 0, 8, 8, width, height, mb.bmv[0], profile,
                    bilinear,
                );
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 8, 0, 8, 8, width, height, mb.bmv[1], profile,
                    bilinear,
                );
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 0, 8, 8, 8, width, height, mb.bmv[2], profile,
                    bilinear,
                );
                self.mc_part(
                    cur, &ref_buf, x_off, y_off, 8, 8, 8, 8, width, height, mb.bmv[3], profile,
                    bilinear,
                );
            }
            VP8_SPLITMVMODE_4X4 => {
                let y_base = (mb_y * 16) * cur.linesize + mb_x * 16;
                for y in 0..4 {
                    for x in 0..4 {
                        self.mc_luma(
                            &mut cur.y,
                            y_base + y * 4 * cur.linesize + x * 4,
                            cur.linesize,
                            &ref_buf.y,
                            ref_buf.linesize,
                            mb.bmv[y * 4 + x],
                            x_off + (x as i32) * 4,
                            y_off + (y as i32) * 4,
                            4,
                            4,
                            width,
                            height,
                            bilinear,
                        );
                    }
                }
                let uv_base = (mb_y * 8) * cur.uvlinesize + mb_x * 8;
                let uv_x = x_off >> 1;
                let uv_y = y_off >> 1;
                let uv_w = width >> 1;
                let uv_h = height >> 1;
                for y in 0..2 {
                    for x in 0..2 {
                        let sx = mb.bmv[(2 * y) * 4 + 2 * x].x as i32
                            + mb.bmv[(2 * y) * 4 + 2 * x + 1].x as i32
                            + mb.bmv[(2 * y + 1) * 4 + 2 * x].x as i32
                            + mb.bmv[(2 * y + 1) * 4 + 2 * x + 1].x as i32;
                        let sy = mb.bmv[(2 * y) * 4 + 2 * x].y as i32
                            + mb.bmv[(2 * y) * 4 + 2 * x + 1].y as i32
                            + mb.bmv[(2 * y + 1) * 4 + 2 * x].y as i32
                            + mb.bmv[(2 * y + 1) * 4 + 2 * x + 1].y as i32;
                        let mut uvmv = Vp8Mv {
                            x: ((sx + 2 + (sx >> 31)) >> 2) as i16,
                            y: ((sy + 2 + (sy >> 31)) >> 2) as i16,
                        };
                        if profile == 3 {
                            uvmv.x &= !7;
                            uvmv.y &= !7;
                        }
                        self.mc_chroma(
                            cur,
                            uv_base + y * 4 * cur.uvlinesize + x * 4,
                            &ref_buf,
                            uvmv,
                            uv_x + (x as i32) * 4,
                            uv_y + (y as i32) * 4,
                            4,
                            4,
                            uv_w,
                            uv_h,
                            bilinear,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mc_part(
        &mut self,
        cur: &mut RefBuffer,
        ref_buf: &RefBuffer,
        x_off: i32,
        y_off: i32,
        bx_off: usize,
        by_off: usize,
        block_w: usize,
        block_h: usize,
        width: usize,
        height: usize,
        mv: Vp8Mv,
        profile: u8,
        bilinear: bool,
    ) {
        let y_dst = ((y_off as usize) + by_off) * cur.linesize + (x_off as usize) + bx_off;
        self.mc_luma(
            &mut cur.y,
            y_dst,
            cur.linesize,
            &ref_buf.y,
            ref_buf.linesize,
            mv,
            x_off + bx_off as i32,
            y_off + by_off as i32,
            block_w,
            block_h,
            width,
            height,
            bilinear,
        );

        let mut uvmv = mv;
        if profile == 3 {
            uvmv.x &= !7;
            uvmv.y &= !7;
        }
        let uv_x = (x_off >> 1) + (bx_off >> 1) as i32;
        let uv_y = (y_off >> 1) + (by_off >> 1) as i32;
        let uv_dst = (uv_y as usize) * cur.uvlinesize + (uv_x as usize);
        self.mc_chroma(
            cur,
            uv_dst,
            ref_buf,
            uvmv,
            uv_x,
            uv_y,
            block_w >> 1,
            block_h >> 1,
            width >> 1,
            height >> 1,
            bilinear,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn mc_luma(
        &mut self,
        dst: &mut [u8],
        dst_off: usize,
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        mv: Vp8Mv,
        x_off: i32,
        y_off: i32,
        block_w: usize,
        block_h: usize,
        width: usize,
        height: usize,
        bilinear: bool,
    ) {
        if mv.is_zero() {
            let s_off = (y_off as usize) * src_stride + (x_off as usize);
            put_vp8_mc(
                dst, dst_off, dst_stride, src, s_off, src_stride, block_w, block_h, 0, 0, bilinear,
            );
            return;
        }
        let mx = ((mv.x as i32) * 2) as usize & 7;
        let my = ((mv.y as i32) * 2) as usize & 7;
        let mx_idx = SUBPEL_IDX[0][mx];
        let my_idx = SUBPEL_IDX[0][my];
        let sx = x_off + ((mv.x as i32) >> 2);
        let sy = y_off + ((mv.y as i32) >> 2);

        let needs_emu = sx < mx_idx as i32
            || sx >= width as i32 - block_w as i32 - SUBPEL_IDX[2][mx] as i32
            || sy < my_idx as i32
            || sy >= height as i32 - block_h as i32 - SUBPEL_IDX[2][my] as i32;

        if needs_emu {
            emulated_edge_mc_8(
                &mut self.scratch.edge_emu_buffer,
                EDGE_EMU_LINESIZE,
                src,
                src_stride,
                block_w + SUBPEL_IDX[1][mx],
                block_h + SUBPEL_IDX[1][my],
                sx - mx_idx as i32,
                sy - my_idx as i32,
                width,
                height,
            );
            let emu_off = my_idx * EDGE_EMU_LINESIZE + mx_idx;
            put_vp8_mc(
                dst,
                dst_off,
                dst_stride,
                &self.scratch.edge_emu_buffer,
                emu_off,
                EDGE_EMU_LINESIZE,
                block_w,
                block_h,
                mx,
                my,
                bilinear,
            );
        } else {
            let s_off = (sy as usize) * src_stride + (sx as usize);
            put_vp8_mc(
                dst, dst_off, dst_stride, src, s_off, src_stride, block_w, block_h, mx, my,
                bilinear,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mc_chroma(
        &mut self,
        cur: &mut RefBuffer,
        dst_off: usize,
        ref_buf: &RefBuffer,
        mv: Vp8Mv,
        x_off: i32,
        y_off: i32,
        block_w: usize,
        block_h: usize,
        width: usize,
        height: usize,
        bilinear: bool,
    ) {
        let stride = cur.uvlinesize;
        let src_stride = ref_buf.uvlinesize;
        if mv.is_zero() {
            let s_off = (y_off as usize) * src_stride + (x_off as usize);
            put_vp8_mc(
                &mut cur.u, dst_off, stride, &ref_buf.u, s_off, src_stride, block_w, block_h, 0, 0,
                bilinear,
            );
            put_vp8_mc(
                &mut cur.v, dst_off, stride, &ref_buf.v, s_off, src_stride, block_w, block_h, 0, 0,
                bilinear,
            );
            return;
        }
        let mx = (mv.x as usize) & 7;
        let my = (mv.y as usize) & 7;
        let mx_idx = SUBPEL_IDX[0][mx];
        let my_idx = SUBPEL_IDX[0][my];
        let sx = x_off + ((mv.x as i32) >> 3);
        let sy = y_off + ((mv.y as i32) >> 3);

        let needs_emu = sx < mx_idx as i32
            || sx >= width as i32 - block_w as i32 - SUBPEL_IDX[2][mx] as i32
            || sy < my_idx as i32
            || sy >= height as i32 - block_h as i32 - SUBPEL_IDX[2][my] as i32;

        if needs_emu {
            let emu_off = my_idx * EDGE_EMU_LINESIZE + mx_idx;
            emulated_edge_mc_8(
                &mut self.scratch.edge_emu_buffer,
                EDGE_EMU_LINESIZE,
                &ref_buf.u,
                src_stride,
                block_w + SUBPEL_IDX[1][mx],
                block_h + SUBPEL_IDX[1][my],
                sx - mx_idx as i32,
                sy - my_idx as i32,
                width,
                height,
            );
            put_vp8_mc(
                &mut cur.u,
                dst_off,
                stride,
                &self.scratch.edge_emu_buffer,
                emu_off,
                EDGE_EMU_LINESIZE,
                block_w,
                block_h,
                mx,
                my,
                bilinear,
            );
            emulated_edge_mc_8(
                &mut self.scratch.edge_emu_buffer,
                EDGE_EMU_LINESIZE,
                &ref_buf.v,
                src_stride,
                block_w + SUBPEL_IDX[1][mx],
                block_h + SUBPEL_IDX[1][my],
                sx - mx_idx as i32,
                sy - my_idx as i32,
                width,
                height,
            );
            put_vp8_mc(
                &mut cur.v,
                dst_off,
                stride,
                &self.scratch.edge_emu_buffer,
                emu_off,
                EDGE_EMU_LINESIZE,
                block_w,
                block_h,
                mx,
                my,
                bilinear,
            );
        } else {
            let s_off = (sy as usize) * src_stride + (sx as usize);
            put_vp8_mc(
                &mut cur.u, dst_off, stride, &ref_buf.u, s_off, src_stride, block_w, block_h, mx,
                my, bilinear,
            );
            put_vp8_mc(
                &mut cur.v, dst_off, stride, &ref_buf.v, s_off, src_stride, block_w, block_h, mx,
                my, bilinear,
            );
        }
    }

    fn idct_mb(&mut self, cur: &mut RefBuffer, mb: &Vp8Macroblock, mb_x: usize, mb_y: usize) {
        let linesize = cur.linesize;
        let uvlinesize = cur.uvlinesize;
        let y_base = mb_y * 16 * linesize + mb_x * 16;
        let uv_base = mb_y * 8 * uvlinesize + mb_x * 8;

        if mb.mode != MODE_I4X4 {
            for y in 0..4 {
                let row_nnz = self.scratch.non_zero_count_cache[y];
                let row_off = y_base + y * 4 * linesize;
                if row_nnz != [0; 4] {
                    if row_nnz.iter().any(|&n| n > 1) {
                        for (x, &n) in row_nnz.iter().enumerate() {
                            if n == 1 {
                                vp8_idct_dc_add(
                                    &mut cur.y,
                                    row_off + x * 4,
                                    linesize,
                                    &mut self.scratch.block[y][x],
                                );
                            } else if n > 1 {
                                vp8_idct_add(
                                    &mut cur.y,
                                    row_off + x * 4,
                                    linesize,
                                    &mut self.scratch.block[y][x],
                                );
                            }
                        }
                    } else {
                        vp8_idct_dc_add4y(
                            &mut cur.y,
                            row_off,
                            linesize,
                            &mut self.scratch.block[y],
                        );
                    }
                }
            }
        }

        for ch in 0..2 {
            let plane = if ch == 0 { &mut cur.u } else { &mut cur.v };
            let c_nnz = self.scratch.non_zero_count_cache[4 + ch];
            if c_nnz != [0; 4] {
                if c_nnz.iter().any(|&n| n > 1) {
                    for y in 0..2 {
                        for x in 0..2 {
                            let idx = (y << 1) + x;
                            let n = c_nnz[idx];
                            let off = uv_base + y * 4 * uvlinesize + x * 4;
                            if n == 1 {
                                vp8_idct_dc_add(
                                    plane,
                                    off,
                                    uvlinesize,
                                    &mut self.scratch.block[4 + ch][idx],
                                );
                            } else if n > 1 {
                                vp8_idct_add(
                                    plane,
                                    off,
                                    uvlinesize,
                                    &mut self.scratch.block[4 + ch][idx],
                                );
                            }
                        }
                    }
                } else {
                    vp8_idct_dc_add4uv(plane, uv_base, uvlinesize, &mut self.scratch.block[4 + ch]);
                }
            }
        }
    }

    fn filter_level_for_mb(&self, hdr: &FrameHeader, mb: &Vp8Macroblock) -> FilterStrength {
        let mut fl = if self.segmentation.enabled {
            let sfl = self.segmentation.filter_level[mb.segment as usize] as i32;
            if self.segmentation.absolute_vals {
                sfl
            } else {
                sfl + hdr.filter.level as i32
            }
        } else {
            hdr.filter.level as i32
        };

        if self.lf_delta.enabled {
            fl += self.lf_delta.ref_delta[mb.ref_frame as usize] as i32;
            fl += self.lf_delta.mode_delta[mb.mode as usize] as i32;
        }
        let fl = fl.clamp(0, 63);

        let mut inner = fl;
        if hdr.filter.sharpness > 0 {
            inner >>= (hdr.filter.sharpness + 3) >> 2;
            inner = inner.min(9 - hdr.filter.sharpness as i32);
        }
        inner = inner.max(1);

        FilterStrength {
            filter_level: fl as u8,
            inner_limit: inner as u8,
            inner_filter: !mb.skip || mb.mode == MODE_I4X4 || mb.mode == VP8_MVMODE_SPLIT,
        }
    }

    fn filter_mb_row(&mut self, cur: &mut RefBuffer, hdr: &FrameHeader, mb_y: usize) {
        let linesize = cur.linesize;
        let uvlinesize = cur.uvlinesize;
        let mut y_off = mb_y * 16 * linesize;
        let mut uv_off = mb_y * 8 * uvlinesize;

        for mb_x in 0..self.mb_width {
            // Backup pre-deblock bottom border before loop-filtering this MB.
            let tb = &mut self.top_border[mb_x + 1];
            let y_bot = y_off + 15 * linesize;
            tb[0..16].copy_from_slice(&cur.y[y_bot..y_bot + 16]);
            if !hdr.filter.simple {
                let uv_bot = uv_off + 7 * uvlinesize;
                tb[16..24].copy_from_slice(&cur.u[uv_bot..uv_bot + 8]);
                tb[24..32].copy_from_slice(&cur.v[uv_bot..uv_bot + 8]);
            }

            let f = self.filter_strength[mb_x];
            let fl = f.filter_level as i32;
            if fl > 0 {
                let inner_lim = f.inner_limit as i32;
                let bedge_lim = 2 * fl + inner_lim;
                let mbedge_lim = bedge_lim + 4;

                if hdr.filter.simple {
                    if mb_x > 0 {
                        vp8_h_loop_filter_simple(&mut cur.y, y_off, linesize, mbedge_lim);
                    }
                    if f.inner_filter {
                        vp8_h_loop_filter_simple(&mut cur.y, y_off + 4, linesize, bedge_lim);
                        vp8_h_loop_filter_simple(&mut cur.y, y_off + 8, linesize, bedge_lim);
                        vp8_h_loop_filter_simple(&mut cur.y, y_off + 12, linesize, bedge_lim);
                    }
                    if mb_y > 0 {
                        vp8_v_loop_filter_simple(&mut cur.y, y_off, linesize, mbedge_lim);
                    }
                    if f.inner_filter {
                        vp8_v_loop_filter_simple(
                            &mut cur.y,
                            y_off + 4 * linesize,
                            linesize,
                            bedge_lim,
                        );
                        vp8_v_loop_filter_simple(
                            &mut cur.y,
                            y_off + 8 * linesize,
                            linesize,
                            bedge_lim,
                        );
                        vp8_v_loop_filter_simple(
                            &mut cur.y,
                            y_off + 12 * linesize,
                            linesize,
                            bedge_lim,
                        );
                    }
                } else {
                    let hev = HEV_THRESH_LUT[usize::from(hdr.keyframe)][fl as usize] as i32;
                    if mb_x > 0 {
                        vp8_h_loop_filter16y(
                            &mut cur.y, y_off, linesize, mbedge_lim, inner_lim, hev,
                        );
                        vp8_h_loop_filter8uv(
                            &mut cur.u, &mut cur.v, uv_off, uvlinesize, mbedge_lim, inner_lim, hev,
                        );
                    }
                    if f.inner_filter {
                        vp8_h_loop_filter16y_inner(
                            &mut cur.y,
                            y_off + 4,
                            linesize,
                            bedge_lim,
                            inner_lim,
                            hev,
                        );
                        vp8_h_loop_filter16y_inner(
                            &mut cur.y,
                            y_off + 8,
                            linesize,
                            bedge_lim,
                            inner_lim,
                            hev,
                        );
                        vp8_h_loop_filter16y_inner(
                            &mut cur.y,
                            y_off + 12,
                            linesize,
                            bedge_lim,
                            inner_lim,
                            hev,
                        );
                        vp8_h_loop_filter8uv_inner(
                            &mut cur.u,
                            &mut cur.v,
                            uv_off + 4,
                            uvlinesize,
                            bedge_lim,
                            inner_lim,
                            hev,
                        );
                    }
                    if mb_y > 0 {
                        vp8_v_loop_filter16y(
                            &mut cur.y, y_off, linesize, mbedge_lim, inner_lim, hev,
                        );
                        vp8_v_loop_filter8uv(
                            &mut cur.u, &mut cur.v, uv_off, uvlinesize, mbedge_lim, inner_lim, hev,
                        );
                    }
                    if f.inner_filter {
                        vp8_v_loop_filter16y_inner(
                            &mut cur.y,
                            y_off + 4 * linesize,
                            linesize,
                            bedge_lim,
                            inner_lim,
                            hev,
                        );
                        vp8_v_loop_filter16y_inner(
                            &mut cur.y,
                            y_off + 8 * linesize,
                            linesize,
                            bedge_lim,
                            inner_lim,
                            hev,
                        );
                        vp8_v_loop_filter16y_inner(
                            &mut cur.y,
                            y_off + 12 * linesize,
                            linesize,
                            bedge_lim,
                            inner_lim,
                            hev,
                        );
                        vp8_v_loop_filter8uv_inner(
                            &mut cur.u,
                            &mut cur.v,
                            uv_off + 4 * uvlinesize,
                            uvlinesize,
                            bedge_lim,
                            inner_lim,
                            hev,
                        );
                    }
                }
            }

            y_off += 16;
            uv_off += 8;
        }
    }
}

impl Decoder for Vp8Decoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        self.flush();
        if params.width > 0 && params.height > 0 {
            self.update_dimensions(params.width as usize, params.height as usize);
        }
        Ok(())
    }

    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        let Some(pkt) = pkt else {
            self.draining = true;
            return Ok(());
        };
        if self.pending.is_some() {
            return Err(Error::Again);
        }
        if let Some(frame) = self.decode_frame_bytes(&pkt.data, pkt.pts, pkt.duration)? {
            self.pending = Some(frame);
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.pending.take() {
            return Ok(frame);
        }
        if self.draining {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }
}

// ============================================================================
// Free Helpers (mirroring `vp8.c`)
// ============================================================================

fn ref_to_update(c: &mut VpxRangeCoder<'_>, update: bool, which: u8) -> i8 {
    if update {
        return VP8_FRAME_CURRENT as i8;
    }
    match c.get_uint(2) {
        1 => VP8_FRAME_PREVIOUS as i8,
        2 => {
            if which == VP8_FRAME_GOLDEN {
                VP8_FRAME_ALTREF as i8
            } else {
                VP8_FRAME_GOLDEN as i8
            }
        }
        _ => -1,
    }
}

#[inline]
fn read_mv_component(c: &mut VpxRangeCoder<'_>, p: &[u8; 19]) -> i16 {
    let mut x = 0i32;
    if c.get_prob(p[0]) {
        for i in 0..3 {
            x += (c.get_prob(p[9 + i]) as i32) << i;
        }
        for i in (4..=9).rev() {
            x += (c.get_prob(p[9 + i]) as i32) << i;
        }
        if (x & 0xFFF0) == 0 || c.get_prob(p[12]) {
            x += 8;
        }
    } else {
        let mut idx = 2usize;
        let bit0 = c.get_prob(p[idx]) as usize;
        idx += 1 + 3 * bit0;
        x += (4 * bit0) as i32;
        let bit1 = c.get_prob(p[idx]) as usize;
        idx += 1 + bit1;
        x += (2 * bit1) as i32;
        x += c.get_prob(p[idx]) as i32;
    }
    let signed = if x != 0 && c.get_prob(p[1]) { -x } else { x };
    signed as i16
}

#[inline]
fn decode_block_coeffs(
    c: &mut VpxRangeCoder<'_>,
    block: &mut [i16; 16],
    probs: &[[[u8; 11]; 3]; 16],
    mut i: usize,
    zero_nhood: usize,
    qmul: [i16; 2],
) -> usize {
    let mut token_prob = &probs[i][zero_nhood];
    if !c.get_prob(token_prob[0]) {
        return 0;
    }

    loop {
        // After skipping EOB check on first entry (or after a zero token).
        while !c.get_prob(token_prob[1]) {
            i += 1;
            if i == 16 {
                return 16;
            }
            token_prob = &probs[i][0];
        }

        let coeff = if !c.get_prob(token_prob[2]) {
            token_prob = if i + 1 < 16 {
                &probs[i + 1][1]
            } else {
                token_prob
            };
            1i32
        } else {
            let val = if !c.get_prob(token_prob[3]) {
                let mut v = c.get_prob(token_prob[4]) as i32;
                if v != 0 {
                    v += c.get_prob(token_prob[5]) as i32;
                }
                v + 2
            } else if !c.get_prob(token_prob[6]) {
                if !c.get_prob(token_prob[7]) {
                    5 + c.get_prob(VP8_DCT_CAT1_PROB[0]) as i32
                } else {
                    7 + ((c.get_prob(VP8_DCT_CAT2_PROB[0]) as i32) << 1)
                        + c.get_prob(VP8_DCT_CAT2_PROB[1]) as i32
                }
            } else {
                let a = c.get_prob(token_prob[8]) as usize;
                let b = c.get_prob(token_prob[9 + a]) as usize;
                let cat = (a << 1) + b;
                3 + (8 << cat) + c.get_coeff(VP8_DCT_CAT_PROB[cat])
            };
            token_prob = if i + 1 < 16 {
                &probs[i + 1][2]
            } else {
                token_prob
            };
            val
        };

        let signed = if c.get_bit() { -coeff } else { coeff };
        block[ZIGZAG_SCAN_4X4[i]] = (signed * qmul[usize::from(i != 0)] as i32) as i16;

        i += 1;
        if i >= 16 {
            return 16;
        }
        if !c.get_prob(token_prob[0]) {
            return i;
        }
    }
}

#[inline]
fn check_intra_pred8x8_mode_emuedge(mode: u8, mb_x: usize, mb_y: usize) -> u8 {
    match mode {
        DC_PRED8X8 => {
            if mb_x == 0 {
                if mb_y > 0 {
                    TOP_DC_PRED8X8
                } else {
                    DC_128_PRED8X8
                }
            } else if mb_y > 0 {
                DC_PRED8X8
            } else {
                LEFT_DC_PRED8X8
            }
        }
        VERT_PRED8X8 => {
            if mb_y == 0 {
                DC_127_PRED8X8
            } else {
                VERT_PRED8X8
            }
        }
        HOR_PRED8X8 => {
            if mb_x == 0 {
                DC_129_PRED8X8
            } else {
                HOR_PRED8X8
            }
        }
        PLANE_PRED8X8 => {
            if mb_x == 0 {
                if mb_y > 0 {
                    VERT_PRED8X8
                } else {
                    DC_129_PRED8X8
                }
            } else if mb_y > 0 {
                PLANE_PRED8X8
            } else {
                HOR_PRED8X8
            }
        }
        other => other,
    }
}

#[inline]
fn check_intra_pred4x4_mode_emuedge(mode: u8, have_left: bool, have_top: bool) -> (u8, bool) {
    match mode {
        VERT_PRED => {
            if !have_left && have_top {
                (VERT_PRED, true)
            } else if !have_top {
                (DC_127_PRED, false)
            } else {
                (VERT_PRED, false)
            }
        }
        DIAG_DOWN_LEFT_PRED | VERT_LEFT_PRED => {
            if !have_top {
                (DC_127_PRED, false)
            } else {
                (mode, false)
            }
        }
        HOR_PRED => {
            if !have_top {
                (HOR_PRED, true)
            } else if !have_left {
                (DC_129_PRED, false)
            } else {
                (HOR_PRED, false)
            }
        }
        HOR_UP_PRED => {
            if !have_left {
                (DC_129_PRED, false)
            } else {
                (HOR_UP_PRED, false)
            }
        }
        TM_VP8_PRED => {
            if !have_left {
                if have_top {
                    (VERT_VP8_PRED, false)
                } else {
                    (DC_129_PRED, false)
                }
            } else if have_top {
                (TM_VP8_PRED, false)
            } else {
                (HOR_VP8_PRED, false)
            }
        }
        DC_PRED | DIAG_DOWN_RIGHT_PRED | VERT_RIGHT_PRED | HOR_DOWN_PRED => {
            (mode, !have_top || !have_left)
        }
        other => (other, false),
    }
}

/// Swap the pre-deblock top border row (`top_border`) with row `-1` above the
/// current macroblock so intra prediction sees pre-deblock reference pixels
/// (`xchg_mb_border` in `vp8.c`).
#[allow(clippy::too_many_arguments)]
fn xchg_mb_border(
    top_border: &mut [[u8; 32]],
    cur: &mut RefBuffer,
    y_off: usize,
    uv_off: usize,
    mb_x: usize,
    mb_width: usize,
    simple: bool,
) {
    let sy = y_off - cur.linesize;
    if mb_x > 0 {
        top_border[mb_x][8..16].swap_with_slice(&mut cur.y[sy - 8..sy]);
    }
    top_border[mb_x + 1][0..16].swap_with_slice(&mut cur.y[sy..sy + 16]);
    if mb_x < mb_width - 1 {
        top_border[mb_x + 2][0..8].swap_with_slice(&mut cur.y[sy + 16..sy + 24]);
    }

    if !simple {
        let suv = uv_off - cur.uvlinesize;
        if mb_x > 0 {
            top_border[mb_x][16..24].swap_with_slice(&mut cur.u[suv - 8..suv]);
            top_border[mb_x][24..32].swap_with_slice(&mut cur.v[suv - 8..suv]);
        }
        top_border[mb_x + 1][16..24].swap_with_slice(&mut cur.u[suv..suv + 8]);
        top_border[mb_x + 1][24..32].swap_with_slice(&mut cur.v[suv..suv + 8]);
    }
}
