//! VP9 video decoder — port of `FFmpeg/libavcodec/vp9.c`, `vp9block.c`,
//! `vp9mvs.c`, `vp9recon.c`, `vp9_mc_template.c`, `vp9lpf.c`, `vp9prob.c`,
//! `vp9data.c`, and `vp9dsp_template.c`.
//!
//! Supports:
//! - Profiles 0, 1, 2, 3 (8-bit and 10-bit YUV 4:2:0 / 4:2:2 / 4:4:4 + GBRP)
//! - Automatic VP9 superframe splitting (reusing
//!   [`crate::codec::bsf::vp9_superframe_split::split_vp9_superframe`])
//! - 8 reference frame slots, `show_existing_frame`, invisible altref frames
//! - Multi-tile columns & rows, recursive 64×64 → 4×4 partitioning
//! - All 10 intra modes (including TM) and single/compound inter prediction
//!   with 8-tap (`smooth`/`regular`/`sharp`) & bilinear filters + scaled refs
//! - 4×4 / 8×8 / 16×16 / 32×32 DCT/ADST and lossless WHT inverse transforms
//! - Full 4/8/16-wide VP9 loop filter with segmentation and ref/mode deltas
//! - Forward differential & backward adaptive probability updates
//! - Dual-arch AArch64 NEON and x86_64 SSE2 SIMD MC kernels

pub mod dsp;
pub mod prob;
pub mod tables;

use std::{collections::VecDeque, sync::Arc};

use crate::{
    codec::{
        bsf::vp9_superframe_split::split_vp9_superframe, packet::Packet, params::CodecParameters,
        traits::Decoder, video::vpx_rac::VpxRangeCoder,
    },
    fferror::{Error, Result},
    util::{
        color::{ColorRange, ColorSpace},
        frame::Frame,
        pixfmt::PixelFormat,
    },
};

use dsp::{
    Vp9Pixel, emulated_edge_mc, vp9_intra_pred, vp9_itxfm_add, vp9_loop_filter_8, vp9_mc,
    vp9_scaled_mc,
};
use prob::{ActiveProbs, FrameProbCtx, Vp9Counts, adapt_probs, update_prob};
use tables::*;

const REF_INVALID_SCALE: u16 = 0xFFFF;

// ============================================================================
// MSB-first Uncompressed Header Bit Reader
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    fn get_bit(&mut self) -> Result<u32> {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return Err(Error::InvalidData(
                "VP9 uncompressed header truncated".into(),
            ));
        }
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(((self.data[byte_idx] >> shift) & 1) as u32)
    }

    #[inline]
    fn get_bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.get_bit()?;
        }
        Ok(v)
    }

    /// Sign bit follows magnitude (`get_sbits_inv` in `vp9.c`).
    #[inline]
    fn get_sbits_inv(&mut self, n: u32) -> Result<i32> {
        let v = self.get_bits(n)? as i32;
        Ok(if self.get_bit()? != 0 { -v } else { v })
    }

    #[inline]
    fn decode012(&mut self) -> Result<u32> {
        if self.get_bit()? == 0 {
            Ok(0)
        } else {
            Ok(1 + self.get_bit()?)
        }
    }

    fn align_byte_offset(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }
}

// ============================================================================
// Internal Frame & Block State
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Vp9Mv {
    x: i16,
    y: i16,
}

#[derive(Clone, Copy, Debug)]
struct Vp9MvRefPair {
    mv: [Vp9Mv; 2],
    ref_id: [i8; 2],
}

impl Default for Vp9MvRefPair {
    fn default() -> Self {
        Self {
            mv: [Vp9Mv::default(); 2],
            ref_id: [-1, -1],
        }
    }
}

#[derive(Clone)]
enum PlaneData {
    U8 {
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
    U16 {
        y: Vec<u16>,
        u: Vec<u16>,
        v: Vec<u16>,
    },
}

/// Internal reference frame padded to `sb_cols * 64 × sb_rows * 64` so all
/// overhanging superblocks and blocks decode directly in-bounds.
#[derive(Clone)]
struct Vp9RefFrame {
    width: usize,
    height: usize,
    pix_fmt: PixelFormat,
    ss_h: usize,
    ss_v: usize,
    colorspace: ColorSpace,
    color_range: ColorRange,
    y_stride: usize,
    uv_stride: usize,
    planes: PlaneData,
    seg_map: Vec<u8>,
    mv: Vec<Vp9MvRefPair>,
}

impl Vp9RefFrame {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        width: usize,
        height: usize,
        pix_fmt: PixelFormat,
        bpp: u8,
        ss_h: usize,
        ss_v: usize,
        colorspace: ColorSpace,
        color_range: ColorRange,
    ) -> Self {
        let sb_cols = width.div_ceil(64);
        let sb_rows = height.div_ceil(64);
        let y_stride = sb_cols * 64;
        let y_h = sb_rows * 64;
        let uv_stride = y_stride >> ss_h;
        let uv_h = y_h >> ss_v;
        let sz8 = 64 * sb_cols * sb_rows;
        let planes = if bpp <= 8 {
            PlaneData::U8 {
                y: vec![0u8; y_stride * y_h],
                u: vec![0u8; uv_stride * uv_h],
                v: vec![0u8; uv_stride * uv_h],
            }
        } else {
            PlaneData::U16 {
                y: vec![0u16; y_stride * y_h],
                u: vec![0u16; uv_stride * uv_h],
                v: vec![0u16; uv_stride * uv_h],
            }
        };
        Self {
            width,
            height,
            pix_fmt,
            ss_h,
            ss_v,
            colorspace,
            color_range,
            y_stride,
            uv_stride,
            planes,
            seg_map: vec![0u8; sz8],
            mv: vec![Vp9MvRefPair::default(); sz8],
        }
    }

    fn to_frame(&self, pts: i64, duration: i64) -> Result<Frame> {
        let mut frame = Frame::alloc(self.pix_fmt, self.width as u32, self.height as u32)?;
        let cw = (self.width + self.ss_h) >> self.ss_h;
        let ch = (self.height + self.ss_v) >> self.ss_v;

        match &self.planes {
            PlaneData::U8 { y, u, v } => {
                let ls0 = frame.linesize(0);
                let p0 = frame.plane_mut(0);
                for row in 0..self.height {
                    p0[row * ls0..row * ls0 + self.width]
                        .copy_from_slice(&y[row * self.y_stride..row * self.y_stride + self.width]);
                }
                let ls1 = frame.linesize(1);
                let p1 = frame.plane_mut(1);
                for row in 0..ch {
                    p1[row * ls1..row * ls1 + cw]
                        .copy_from_slice(&u[row * self.uv_stride..row * self.uv_stride + cw]);
                }
                let ls2 = frame.linesize(2);
                let p2 = frame.plane_mut(2);
                for row in 0..ch {
                    p2[row * ls2..row * ls2 + cw]
                        .copy_from_slice(&v[row * self.uv_stride..row * self.uv_stride + cw]);
                }
            }
            PlaneData::U16 { y, u, v } => {
                let copy_u16_plane =
                    |dst: &mut [u8], ls: usize, src: &[u16], ss: usize, w: usize, h: usize| {
                        for row in 0..h {
                            let srow = &src[row * ss..row * ss + w];
                            let drow = &mut dst[row * ls..row * ls + w * 2];
                            for (x, &px) in srow.iter().enumerate() {
                                let bytes = px.to_le_bytes();
                                drow[x * 2] = bytes[0];
                                drow[x * 2 + 1] = bytes[1];
                            }
                        }
                    };
                let ls0 = frame.linesize(0);
                copy_u16_plane(
                    frame.plane_mut(0),
                    ls0,
                    y,
                    self.y_stride,
                    self.width,
                    self.height,
                );
                let ls1 = frame.linesize(1);
                copy_u16_plane(frame.plane_mut(1), ls1, u, self.uv_stride, cw, ch);
                let ls2 = frame.linesize(2);
                copy_u16_plane(frame.plane_mut(2), ls2, v, self.uv_stride, cw, ch);
            }
        }

        frame.pts = pts;
        frame.duration = duration;
        frame.color_space = self.colorspace;
        frame.color_range = self.color_range;
        Ok(frame)
    }
}

#[derive(Clone, Copy, Default)]
struct SegFeat {
    q_enabled: bool,
    lf_enabled: bool,
    ref_enabled: bool,
    skip_enabled: bool,
    ref_val: u8,
    q_val: i16,
    lf_val: i8,
    qmul: [[i16; 2]; 2],
    lflvl: [[u8; 2]; 4],
}

#[derive(Clone, Copy, Default)]
struct Vp9Segmentation {
    enabled: bool,
    temporal: bool,
    absolute_vals: bool,
    update_map: bool,
    prob: [u8; 7],
    pred_prob: [u8; 3],
    feat: [SegFeat; 8],
}

#[derive(Clone, Copy, Default)]
struct Vp9LfDelta {
    enabled: bool,
    updated: bool,
    ref_delta: [i8; 4],
    mode_delta: [i8; 2],
}

#[derive(Clone, Copy, Default)]
struct Vp9Block {
    seg_id: u8,
    intra: bool,
    comp: bool,
    ref_id: [u8; 2],
    mode: [u8; 4],
    uvmode: u8,
    skip: bool,
    filter: usize,
    mv: [[Vp9Mv; 2]; 4],
    bs: usize,
    tx: usize,
    uvtx: usize,
}

#[derive(Clone, Copy)]
struct Vp9Filter {
    level: [u8; 64],
    mask: [[[[u8; 4]; 8]; 2]; 2],
}

impl Default for Vp9Filter {
    fn default() -> Self {
        Self {
            level: [0; 64],
            mask: [[[[0; 4]; 8]; 2]; 2],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct FrameHeader {
    bpp: u8,
    ss_h: usize,
    ss_v: usize,
    pix_fmt: PixelFormat,
    colorspace: ColorSpace,
    color_range: ColorRange,
    width: usize,
    height: usize,
    keyframe: bool,
    invisible: bool,
    errorres: bool,
    intraonly: bool,
    refreshrefmask: u8,
    highprecisionmvs: bool,
    filtermode: usize,
    refreshctx: bool,
    parallelmode: bool,
    framectxid: usize,
    use_last_frame_mvs: bool,
    refidx: [usize; 3],
    signbias: [bool; 3],
    fixcompref: u8,
    varcompref: [u8; 2],
    filter_level: u8,
    lossless: bool,
    txfmmode: usize,
    comppredmode: u8,
    log2_tile_cols: usize,
    log2_tile_rows: usize,
    tile_cols: usize,
    tile_rows: usize,
    mvscale: [[u16; 2]; 3],
    mvstep: [[u8; 2]; 3],
    header_bytes: usize,
}

/// Scratch tile & block decoding buffers reused across frames.
struct TileWorkspace {
    counts: Vp9Counts,
    left_y_nnz_ctx: [u8; 16],
    left_mode_ctx: [u8; 16],
    left_mv_ctx: [[Vp9Mv; 2]; 16],
    left_uv_nnz_ctx: [[u8; 16]; 2],
    left_partition_ctx: [u8; 8],
    left_skip_ctx: [u8; 8],
    left_txfm_ctx: [u8; 8],
    left_segpred_ctx: [u8; 8],
    left_intra_ctx: [u8; 8],
    left_comp_ctx: [u8; 8],
    left_ref_ctx: [u8; 8],
    left_filter_ctx: [u8; 8],
    block_y: Vec<i32>,
    block_uv: [Vec<i32>; 2],
    eob_y: [u16; 256],
    eob_uv: [[u16; 256]; 2],
    edge_emu_u8: Vec<u8>,
    edge_emu_u16: Vec<u16>,
    min_mv: (i32, i32),
    max_mv: (i32, i32),
    row: usize,
    row7: usize,
    col: usize,
    col7: usize,
    tile_col_start: usize,
}

impl Default for TileWorkspace {
    fn default() -> Self {
        Self {
            counts: Vp9Counts::default(),
            left_y_nnz_ctx: [0; 16],
            left_mode_ctx: [0; 16],
            left_mv_ctx: [[Vp9Mv::default(); 2]; 16],
            left_uv_nnz_ctx: [[0; 16]; 2],
            left_partition_ctx: [0; 8],
            left_skip_ctx: [0; 8],
            left_txfm_ctx: [0; 8],
            left_segpred_ctx: [0; 8],
            left_intra_ctx: [0; 8],
            left_comp_ctx: [0; 8],
            left_ref_ctx: [0; 8],
            left_filter_ctx: [0; 8],
            block_y: vec![0i32; 64 * 64],
            block_uv: [vec![0i32; 64 * 64], vec![0i32; 64 * 64]],
            eob_y: [0; 256],
            eob_uv: [[0; 256]; 2],
            edge_emu_u8: vec![0u8; 135 * 144],
            edge_emu_u16: vec![0u16; 135 * 144],
            min_mv: (0, 0),
            max_mv: (0, 0),
            row: 0,
            row7: 0,
            col: 0,
            col7: 0,
            tile_col_start: 0,
        }
    }
}

/// Native VP9 video decoder (`FFmpeg/libavcodec/vp9.c`).
pub struct Vp9Decoder {
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    sb_cols: usize,
    sb_rows: usize,

    // Persisted cross-frame state
    last_keyframe: bool,
    last_invisible: bool,
    last_pix_fmt: Option<PixelFormat>,
    last_bpp: u8,
    last_ss_h: usize,
    last_ss_v: usize,
    last_colorspace: ColorSpace,
    last_color_range: ColorRange,
    last_sharpness: i8,

    lim_lut: [u8; 64],
    mblim_lut: [u8; 64],
    lf_delta: Vp9LfDelta,
    segmentation: Vp9Segmentation,

    prob_ctx: [FrameProbCtx; 4],
    prob: ActiveProbs,

    refs: [Option<Arc<Vp9RefFrame>>; 8],
    cur_frame: Option<Arc<Vp9RefFrame>>,
    ref_mvpair: Option<Arc<Vp9RefFrame>>,
    ref_segmap: Option<Arc<Vp9RefFrame>>,

    // Per-frame above contexts (sized to `sb_cols`)
    above_partition_ctx: Vec<u8>,
    above_mode_ctx: Vec<u8>,
    above_y_nnz_ctx: Vec<u8>,
    above_uv_nnz_ctx: [Vec<u8>; 2],
    above_skip_ctx: Vec<u8>,
    above_txfm_ctx: Vec<u8>,
    above_segpred_ctx: Vec<u8>,
    above_intra_ctx: Vec<u8>,
    above_comp_ctx: Vec<u8>,
    above_ref_ctx: Vec<u8>,
    above_filter_ctx: Vec<u8>,
    above_mv_ctx: Vec<[Vp9Mv; 2]>,

    // Pre-loopfilter bottom row backup for intra prediction across SB rows
    intra_pred_u8: [Vec<u8>; 3],
    intra_pred_u16: [Vec<u16>; 3],
    lflvl: Vec<Vp9Filter>,
    td: TileWorkspace,

    pending: VecDeque<Frame>,
    draining: bool,
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp9Decoder {
    pub fn new() -> Self {
        Self {
            w: 0,
            h: 0,
            cols: 0,
            rows: 0,
            sb_cols: 0,
            sb_rows: 0,
            last_keyframe: false,
            last_invisible: false,
            last_pix_fmt: None,
            last_bpp: 8,
            last_ss_h: 1,
            last_ss_v: 1,
            last_colorspace: ColorSpace::Bt470bg,
            last_color_range: ColorRange::Mpeg,
            last_sharpness: -1,
            lim_lut: [0; 64],
            mblim_lut: [0; 64],
            lf_delta: Vp9LfDelta::default(),
            segmentation: Vp9Segmentation::default(),
            prob_ctx: [
                FrameProbCtx::default(),
                FrameProbCtx::default(),
                FrameProbCtx::default(),
                FrameProbCtx::default(),
            ],
            prob: ActiveProbs::default(),
            refs: Default::default(),
            cur_frame: None,
            ref_mvpair: None,
            ref_segmap: None,
            above_partition_ctx: Vec::new(),
            above_mode_ctx: Vec::new(),
            above_y_nnz_ctx: Vec::new(),
            above_uv_nnz_ctx: [Vec::new(), Vec::new()],
            above_skip_ctx: Vec::new(),
            above_txfm_ctx: Vec::new(),
            above_segpred_ctx: Vec::new(),
            above_intra_ctx: Vec::new(),
            above_comp_ctx: Vec::new(),
            above_ref_ctx: Vec::new(),
            above_filter_ctx: Vec::new(),
            above_mv_ctx: Vec::new(),
            intra_pred_u8: [Vec::new(), Vec::new(), Vec::new()],
            intra_pred_u16: [Vec::new(), Vec::new(), Vec::new()],
            lflvl: Vec::new(),
            td: TileWorkspace::default(),
            pending: VecDeque::new(),
            draining: false,
        }
    }

    pub fn flush(&mut self) {
        self.refs = Default::default();
        self.cur_frame = None;
        self.ref_mvpair = None;
        self.ref_segmap = None;
        self.pending.clear();
        self.draining = false;
    }

    /// Decode a VP9 packet (automatically splitting VP9 superframes if present)
    /// and push any visible decoded frames onto `self.pending`.
    pub fn decode_packet_bytes(&mut self, data: &[u8], pts: i64, duration: i64) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let ranges = split_vp9_superframe(data)?;
        for (start, end) in ranges {
            if let Some(frame) = self.decode_single_frame(&data[start..end], pts, duration)? {
                self.pending.push_back(frame);
            }
        }
        Ok(())
    }

    /// Decode a single (non-superframe) VP9 frame.
    pub fn decode_single_frame(
        &mut self,
        data: &[u8],
        pts: i64,
        duration: i64,
    ) -> Result<Option<Frame>> {
        if data.is_empty() {
            return Ok(None);
        }

        // Remember prior segmentation state before parsing the new header
        // (matching `vp9.c:1617`).
        let retain_segmap_ref = self.ref_segmap.is_some()
            && (!self.segmentation.enabled || !self.segmentation.update_map);

        let Some(hdr) = self.decode_frame_header(data)? else {
            // `show_existing_frame` handled inside `decode_frame_header`? No —
            // handle explicitly via enum!
            unreachable!();
        };

        match hdr {
            HeaderResult::ShowExisting(ref_idx) => {
                let rf = self.refs[ref_idx].as_ref().ok_or_else(|| {
                    Error::InvalidData(format!("VP9 show_existing_frame ref {ref_idx} missing"))
                })?;
                let frame = rf.to_frame(pts, duration)?;
                Ok(Some(frame))
            }
            HeaderResult::Frame(hdr) => {
                let tile_data = &data[hdr.header_bytes..];

                // Update `ref_segmap` / `ref_mvpair` from previous `cur_frame`
                let prev_src = if !hdr.keyframe && !hdr.intraonly && !hdr.errorres {
                    self.cur_frame.clone()
                } else {
                    None
                };
                if !retain_segmap_ref || hdr.keyframe || hdr.intraonly {
                    self.ref_segmap = prev_src.clone();
                }
                self.ref_mvpair = prev_src;

                let mut cur = Vp9RefFrame::alloc(
                    hdr.width,
                    hdr.height,
                    hdr.pix_fmt,
                    hdr.bpp,
                    hdr.ss_h,
                    hdr.ss_v,
                    hdr.colorspace,
                    hdr.color_range,
                );

                // Invalidate `ref_segmap` if `ref_mvpair` has mismatched dims.
                if let Some(ref mp) = self.ref_mvpair {
                    if mp.width != cur.width || mp.height != cur.height {
                        self.ref_segmap = None;
                    }
                } else {
                    self.ref_segmap = None;
                }

                // Reset above contexts.
                self.above_partition_ctx[..self.cols].fill(0);
                self.above_skip_ctx[..self.cols].fill(0);
                if hdr.keyframe || hdr.intraonly {
                    self.above_mode_ctx[..self.cols * 2].fill(DC_PRED);
                } else {
                    self.above_mode_ctx[..self.cols].fill(NEARESTMV);
                }
                self.above_y_nnz_ctx[..self.sb_cols * 16].fill(0);
                let uv_nnz_len = (self.sb_cols * 16) >> hdr.ss_h;
                self.above_uv_nnz_ctx[0][..uv_nnz_len].fill(0);
                self.above_uv_nnz_ctx[1][..uv_nnz_len].fill(0);
                self.above_segpred_ctx[..self.cols].fill(0);

                if hdr.refreshctx && hdr.parallelmode {
                    let ctx = &mut self.prob_ctx[hdr.framectxid];
                    for i in 0..4 {
                        for j in 0..2 {
                            for k in 0..2 {
                                for l in 0..6 {
                                    for m in 0..6 {
                                        ctx.coef[i][j][k][l][m]
                                            .copy_from_slice(&self.prob.coef[i][j][k][l][m][..3]);
                                    }
                                }
                            }
                        }
                        if hdr.txfmmode == i {
                            break;
                        }
                    }
                    ctx.p = self.prob.p;
                }

                self.decode_tiles(&hdr, &mut cur, tile_data)?;

                if hdr.refreshctx && !hdr.parallelmode {
                    adapt_probs(
                        &mut self.prob_ctx[hdr.framectxid],
                        &self.prob,
                        &self.td.counts,
                        hdr.keyframe,
                        hdr.intraonly,
                        self.last_keyframe,
                        hdr.comppredmode,
                        hdr.txfmmode,
                        hdr.filtermode,
                        hdr.highprecisionmvs,
                    );
                }

                let cur_arc = Arc::new(cur);
                self.cur_frame = Some(Arc::clone(&cur_arc));
                for (i, slot) in self.refs.iter_mut().enumerate() {
                    if (hdr.refreshrefmask & (1 << i)) != 0 {
                        *slot = Some(Arc::clone(&cur_arc));
                    }
                }

                self.last_keyframe = hdr.keyframe;
                self.last_invisible = hdr.invisible;
                self.last_pix_fmt = Some(hdr.pix_fmt);
                self.last_bpp = hdr.bpp;
                self.last_ss_h = hdr.ss_h;
                self.last_ss_v = hdr.ss_v;
                self.last_colorspace = hdr.colorspace;
                self.last_color_range = hdr.color_range;

                if hdr.invisible {
                    Ok(None)
                } else {
                    Ok(Some(cur_arc.to_frame(pts, duration)?))
                }
            }
        }
    }

    fn decode_frame_header(&mut self, data: &[u8]) -> Result<Option<HeaderResult>> {
        let mut gb = BitReader::new(data);
        if gb.get_bits(2)? != 2 {
            return Err(Error::InvalidData("invalid VP9 frame marker".into()));
        }
        let mut profile = gb.get_bit()? as u8;
        profile |= (gb.get_bit()? as u8) << 1;
        if profile == 3 {
            profile += gb.get_bit()? as u8;
        }
        if profile > 3 {
            return Err(Error::InvalidData(format!(
                "unsupported VP9 profile {profile}"
            )));
        }
        if gb.get_bit()? != 0 {
            let ref_idx = gb.get_bits(3)? as usize;
            return Ok(Some(HeaderResult::ShowExisting(ref_idx)));
        }

        let keyframe = gb.get_bit()? == 0;
        let invisible = gb.get_bit()? == 0;
        let errorres = gb.get_bit()? != 0;
        let mut use_last_frame_mvs = !errorres && !self.last_invisible;

        let mut bpp = self.last_bpp;
        let mut bpp_index = ((bpp - 8) / 2) as usize;
        let mut ss_h = self.last_ss_h;
        let mut ss_v = self.last_ss_v;
        let mut pix_fmt = self.last_pix_fmt.unwrap_or(PixelFormat::Yuv420p);
        let mut colorspace = self.last_colorspace;
        let mut color_range = self.last_color_range;
        let mut intraonly = false;
        let mut resetctx = 0u8;
        let refreshrefmask: u8;
        let width: usize;
        let height: usize;
        let mut refidx = [0usize; 3];
        let mut signbias = [false; 3];
        let mut highprecisionmvs = false;
        let mut filtermode = FILTER_8TAP_REGULAR;
        let mut allowcompinter = false;
        let mut fixcompref = 0u8;
        let mut varcompref = [0u8; 2];

        if keyframe {
            if gb.get_bits(24)? != 0x498342 {
                return Err(Error::InvalidData("invalid VP9 sync code".into()));
            }
            let cs = read_colorspace_details(&mut gb, profile)?;
            bpp = cs.bpp;
            bpp_index = cs.bpp_index;
            ss_h = cs.ss_h;
            ss_v = cs.ss_v;
            pix_fmt = cs.pix_fmt;
            colorspace = cs.colorspace;
            color_range = cs.color_range;
            refreshrefmask = 0xFF;
            width = gb.get_bits(16)? as usize + 1;
            height = gb.get_bits(16)? as usize + 1;
            if gb.get_bit()? != 0 {
                let _ = gb.get_bits(32)?;
            }
        } else {
            intraonly = invisible && gb.get_bit()? != 0;
            resetctx = if errorres { 0 } else { gb.get_bits(2)? as u8 };
            if intraonly {
                if gb.get_bits(24)? != 0x498342 {
                    return Err(Error::InvalidData(
                        "invalid VP9 intra-only sync code".into(),
                    ));
                }
                if profile >= 1 {
                    let cs = read_colorspace_details(&mut gb, profile)?;
                    bpp = cs.bpp;
                    bpp_index = cs.bpp_index;
                    ss_h = cs.ss_h;
                    ss_v = cs.ss_v;
                    pix_fmt = cs.pix_fmt;
                    colorspace = cs.colorspace;
                    color_range = cs.color_range;
                } else {
                    ss_h = 1;
                    ss_v = 1;
                    bpp = 8;
                    bpp_index = 0;
                    pix_fmt = PixelFormat::Yuv420p;
                    colorspace = ColorSpace::Bt470bg;
                    color_range = ColorRange::Mpeg;
                }
                refreshrefmask = gb.get_bits(8)? as u8;
                width = gb.get_bits(16)? as usize + 1;
                height = gb.get_bits(16)? as usize + 1;
                if gb.get_bit()? != 0 {
                    let _ = gb.get_bits(32)?;
                }
            } else {
                refreshrefmask = gb.get_bits(8)? as u8;
                for i in 0..3 {
                    refidx[i] = gb.get_bits(3)? as usize;
                    signbias[i] = gb.get_bit()? != 0 && !errorres;
                }
                for &ri in &refidx {
                    if self.refs[ri].is_none() {
                        return Err(Error::InvalidData(format!(
                            "VP9 reference frame {ri} not available"
                        )));
                    }
                }
                let (w, h) = if gb.get_bit()? != 0 {
                    let r = self.refs[refidx[0]].as_ref().unwrap();
                    (r.width, r.height)
                } else if gb.get_bit()? != 0 {
                    let r = self.refs[refidx[1]].as_ref().unwrap();
                    (r.width, r.height)
                } else if gb.get_bit()? != 0 {
                    let r = self.refs[refidx[2]].as_ref().unwrap();
                    (r.width, r.height)
                } else {
                    (gb.get_bits(16)? as usize + 1, gb.get_bits(16)? as usize + 1)
                };
                width = w;
                height = h;
                if let Some(ref cf) = self.cur_frame {
                    use_last_frame_mvs &= cf.width == width && cf.height == height;
                } else {
                    use_last_frame_mvs = false;
                }
                if gb.get_bit()? != 0 {
                    let _ = gb.get_bits(32)?;
                }
                highprecisionmvs = gb.get_bit()? != 0;
                filtermode = if gb.get_bit()? != 0 {
                    FILTER_SWITCHABLE
                } else {
                    gb.get_bits(2)? as usize
                };
                allowcompinter = signbias[0] != signbias[1] || signbias[0] != signbias[2];
                if allowcompinter {
                    if signbias[0] == signbias[1] {
                        fixcompref = 2;
                        varcompref = [0, 1];
                    } else if signbias[0] == signbias[2] {
                        fixcompref = 1;
                        varcompref = [0, 2];
                    } else {
                        fixcompref = 0;
                        varcompref = [1, 2];
                    }
                }
            }
        }

        let refreshctx = !errorres && gb.get_bit()? != 0;
        let parallelmode = errorres || gb.get_bit()? != 0;
        let mut framectxid = gb.get_bits(2)? as usize;
        if keyframe || intraonly {
            framectxid = 0;
        }

        // Loop filter header
        if keyframe || errorres || intraonly {
            self.lf_delta.ref_delta = [1, 0, -1, -1];
            self.lf_delta.mode_delta = [0, 0];
            self.segmentation.feat = [SegFeat::default(); 8];
        }
        let filter_level = gb.get_bits(6)? as u8;
        let filter_sharpness = gb.get_bits(3)? as i8;
        if self.last_sharpness != filter_sharpness {
            for i in 1..=63usize {
                let mut lim = i as i32;
                if filter_sharpness > 0 {
                    lim >>= (filter_sharpness + 3) >> 2;
                    lim = lim.min(9 - filter_sharpness as i32);
                }
                lim = lim.max(1);
                self.lim_lut[i] = lim as u8;
                self.mblim_lut[i] = (2 * (i as i32 + 2) + lim) as u8;
            }
            self.last_sharpness = filter_sharpness;
        }
        self.lf_delta.enabled = gb.get_bit()? != 0;
        if self.lf_delta.enabled {
            self.lf_delta.updated = gb.get_bit()? != 0;
            if self.lf_delta.updated {
                for r in &mut self.lf_delta.ref_delta {
                    if gb.get_bit()? != 0 {
                        *r = gb.get_sbits_inv(6)? as i8;
                    }
                }
                for m in &mut self.lf_delta.mode_delta {
                    if gb.get_bit()? != 0 {
                        *m = gb.get_sbits_inv(6)? as i8;
                    }
                }
            }
        }

        // Quantization header
        let yac_qi = gb.get_bits(8)? as i32;
        let ydc_qdelta = if gb.get_bit()? != 0 {
            gb.get_sbits_inv(4)?
        } else {
            0
        };
        let uvdc_qdelta = if gb.get_bit()? != 0 {
            gb.get_sbits_inv(4)?
        } else {
            0
        };
        let uvac_qdelta = if gb.get_bit()? != 0 {
            gb.get_sbits_inv(4)?
        } else {
            0
        };
        let lossless = yac_qi == 0 && ydc_qdelta == 0 && uvdc_qdelta == 0 && uvac_qdelta == 0;

        // Segmentation header
        self.segmentation.enabled = gb.get_bit()? != 0;
        if self.segmentation.enabled {
            self.segmentation.update_map = gb.get_bit()? != 0;
            if self.segmentation.update_map {
                for p in &mut self.segmentation.prob {
                    *p = if gb.get_bit()? != 0 {
                        gb.get_bits(8)? as u8
                    } else {
                        255
                    };
                }
                self.segmentation.temporal = gb.get_bit()? != 0;
                if self.segmentation.temporal {
                    for p in &mut self.segmentation.pred_prob {
                        *p = if gb.get_bit()? != 0 {
                            gb.get_bits(8)? as u8
                        } else {
                            255
                        };
                    }
                }
            }
            if gb.get_bit()? != 0 {
                self.segmentation.absolute_vals = gb.get_bit()? != 0;
                for f in &mut self.segmentation.feat {
                    f.q_enabled = gb.get_bit()? != 0;
                    if f.q_enabled {
                        f.q_val = gb.get_sbits_inv(8)? as i16;
                    }
                    f.lf_enabled = gb.get_bit()? != 0;
                    if f.lf_enabled {
                        f.lf_val = gb.get_sbits_inv(6)? as i8;
                    }
                    f.ref_enabled = gb.get_bit()? != 0;
                    if f.ref_enabled {
                        f.ref_val = gb.get_bits(2)? as u8;
                    }
                    f.skip_enabled = gb.get_bit()? != 0;
                }
            }
        } else {
            self.segmentation.temporal = false;
            self.segmentation.update_map = false;
        }

        // Compute per-segment qmul & lflvl tables
        let n_seg = if self.segmentation.enabled { 8 } else { 1 };
        for i in 0..n_seg {
            let feat = &mut self.segmentation.feat[i];
            let qyac = if self.segmentation.enabled && feat.q_enabled {
                if self.segmentation.absolute_vals {
                    (feat.q_val as i32).clamp(0, 255)
                } else {
                    (yac_qi + feat.q_val as i32).clamp(0, 255)
                }
            } else {
                yac_qi.clamp(0, 255)
            };
            let qydc = (qyac + ydc_qdelta).clamp(0, 255) as usize;
            let quvdc = (qyac + uvdc_qdelta).clamp(0, 255) as usize;
            let quvac = (qyac + uvac_qdelta).clamp(0, 255) as usize;
            let qyac_u = qyac as usize;

            feat.qmul[0][0] = VP9_DC_QLOOKUP[bpp_index][qydc];
            feat.qmul[0][1] = VP9_AC_QLOOKUP[bpp_index][qyac_u];
            feat.qmul[1][0] = VP9_DC_QLOOKUP[bpp_index][quvdc];
            feat.qmul[1][1] = VP9_AC_QLOOKUP[bpp_index][quvac];

            let sh = usize::from(filter_level >= 32);
            let lflvl = if self.segmentation.enabled && feat.lf_enabled {
                if self.segmentation.absolute_vals {
                    (feat.lf_val as i32).clamp(0, 63)
                } else {
                    (filter_level as i32 + feat.lf_val as i32).clamp(0, 63)
                }
            } else {
                filter_level as i32
            };
            if self.lf_delta.enabled {
                let r0 = (lflvl + ((self.lf_delta.ref_delta[0] as i32) << sh)).clamp(0, 63) as u8;
                feat.lflvl[0] = [r0, r0];
                for j in 1..4 {
                    feat.lflvl[j][0] = (lflvl
                        + (((self.lf_delta.ref_delta[j] + self.lf_delta.mode_delta[0]) as i32)
                            << sh))
                        .clamp(0, 63) as u8;
                    feat.lflvl[j][1] = (lflvl
                        + (((self.lf_delta.ref_delta[j] + self.lf_delta.mode_delta[1]) as i32)
                            << sh))
                        .clamp(0, 63) as u8;
                }
            } else {
                feat.lflvl = [[lflvl as u8; 2]; 4];
            }
        }

        // Update frame dimensions & context buffers
        self.update_size(width, height, bpp);

        // Tiling header
        let mut log2_tile_cols = 0usize;
        while self.sb_cols > (64 << log2_tile_cols) {
            log2_tile_cols += 1;
        }
        let mut max_log2 = 0usize;
        while (self.sb_cols >> max_log2) >= 4 {
            max_log2 += 1;
        }
        max_log2 = max_log2.saturating_sub(1);
        while max_log2 > log2_tile_cols {
            if gb.get_bit()? != 0 {
                log2_tile_cols += 1;
            } else {
                break;
            }
        }
        let log2_tile_rows = gb.decode012()? as usize;
        let tile_cols = 1usize << log2_tile_cols;
        let tile_rows = 1usize << log2_tile_rows;

        // Reference scale factors
        let mut mvscale = [[0u16; 2]; 3];
        let mut mvstep = [[0u8; 2]; 3];
        if !keyframe && !intraonly {
            let mut valid = 0;
            for i in 0..3 {
                let rf = self.refs[refidx[i]].as_ref().unwrap();
                if rf.pix_fmt != pix_fmt {
                    return Err(Error::InvalidData("VP9 ref pix_fmt mismatch".into()));
                }
                if rf.width == width && rf.height == height {
                    mvscale[i] = [0, 0];
                } else if width * 2 < rf.width
                    || height * 2 < rf.height
                    || width > 16 * rf.width
                    || height > 16 * rf.height
                {
                    mvscale[i] = [REF_INVALID_SCALE, REF_INVALID_SCALE];
                    continue;
                } else {
                    mvscale[i][0] = ((rf.width << 14) / width) as u16;
                    mvscale[i][1] = ((rf.height << 14) / height) as u16;
                    mvstep[i][0] = ((16 * mvscale[i][0] as usize) >> 14) as u8;
                    mvstep[i][1] = ((16 * mvscale[i][1] as usize) >> 14) as u8;
                }
                valid += 1;
            }
            if valid == 0 {
                return Err(Error::InvalidData("no valid VP9 reference frame".into()));
            }
        }

        // Reset probability contexts if signaled
        if keyframe || errorres || (intraonly && resetctx == 3) {
            for ctx in &mut self.prob_ctx {
                *ctx = FrameProbCtx::default();
            }
        } else if intraonly && resetctx == 2 {
            self.prob_ctx[framectxid] = FrameProbCtx::default();
        }

        // Compressed header
        let size2 = gb.get_bits(16)? as usize;
        let off2 = gb.align_byte_offset();
        if size2 > data.len().saturating_sub(off2) {
            return Err(Error::InvalidData(
                "invalid VP9 compressed header size".into(),
            ));
        }
        let mut c = VpxRangeCoder::new(&data[off2..off2 + size2])?;
        if c.get_prob(128) {
            return Err(Error::InvalidData(
                "VP9 compressed header marker bit set".into(),
            ));
        }

        if keyframe || intraonly {
            self.td.counts.reset_coef_only();
        } else {
            self.td.counts.reset_all();
        }

        self.prob.p = self.prob_ctx[framectxid].p;

        // Transform mode & probs
        let txfmmode = if lossless {
            TX_4X4
        } else {
            let mut m = c.get_uint(2) as usize;
            if m == 3 {
                m += c.get_bit() as usize;
            }
            if m == TX_SWITCHABLE {
                for p in &mut self.prob.p.tx8p {
                    if c.get_prob(252) {
                        *p = update_prob(&mut c, *p);
                    }
                }
                for row in &mut self.prob.p.tx16p {
                    for p in row {
                        if c.get_prob(252) {
                            *p = update_prob(&mut c, *p);
                        }
                    }
                }
                for row in &mut self.prob.p.tx32p {
                    for p in row {
                        if c.get_prob(252) {
                            *p = update_prob(&mut c, *p);
                        }
                    }
                }
            }
            m
        };

        // Coefficient probability updates + Pareto8 expansion
        for i in 0..4 {
            let do_update = c.get_bit();
            for j in 0..2 {
                for k in 0..2 {
                    for l in 0..6 {
                        for m in 0..6 {
                            if l == 0 && m >= 3 {
                                break;
                            }
                            let r = self.prob_ctx[framectxid].coef[i][j][k][l][m];
                            let p = &mut self.prob.coef[i][j][k][l][m];
                            if do_update {
                                for n in 0..3 {
                                    p[n] = if c.get_prob(252) {
                                        update_prob(&mut c, r[n])
                                    } else {
                                        r[n]
                                    };
                                }
                            } else {
                                p[..3].copy_from_slice(&r);
                            }
                            let p2 = p[2] as usize;
                            p[3..11].copy_from_slice(&VP9_MODEL_PARETO8[p2]);
                        }
                    }
                }
            }
            if txfmmode == i {
                break;
            }
        }

        // Skip probs
        for p in &mut self.prob.p.skip {
            if c.get_prob(252) {
                *p = update_prob(&mut c, *p);
            }
        }

        // Inter mode & MV probability updates
        let mut comppredmode = PRED_SINGLEREF;
        if !keyframe && !intraonly {
            for row in &mut self.prob.p.mv_mode {
                for p in row {
                    if c.get_prob(252) {
                        *p = update_prob(&mut c, *p);
                    }
                }
            }
            if filtermode == FILTER_SWITCHABLE {
                for row in &mut self.prob.p.filter {
                    for p in row {
                        if c.get_prob(252) {
                            *p = update_prob(&mut c, *p);
                        }
                    }
                }
            }
            for p in &mut self.prob.p.intra {
                if c.get_prob(252) {
                    *p = update_prob(&mut c, *p);
                }
            }
            if allowcompinter {
                comppredmode = c.get_bit() as u8;
                if comppredmode != 0 {
                    comppredmode += c.get_bit() as u8;
                }
                if comppredmode == PRED_SWITCHABLE {
                    for p in &mut self.prob.p.comp {
                        if c.get_prob(252) {
                            *p = update_prob(&mut c, *p);
                        }
                    }
                }
            }
            if comppredmode != PRED_COMPREF {
                for pair in &mut self.prob.p.single_ref {
                    if c.get_prob(252) {
                        pair[0] = update_prob(&mut c, pair[0]);
                    }
                    if c.get_prob(252) {
                        pair[1] = update_prob(&mut c, pair[1]);
                    }
                }
            }
            if comppredmode != PRED_SINGLEREF {
                for p in &mut self.prob.p.comp_ref {
                    if c.get_prob(252) {
                        *p = update_prob(&mut c, *p);
                    }
                }
            }
            for row in &mut self.prob.p.y_mode {
                for p in row {
                    if c.get_prob(252) {
                        *p = update_prob(&mut c, *p);
                    }
                }
            }
            for i in 0..4 {
                for row in &mut self.prob.p.partition[3 - i] {
                    for p in row {
                        if c.get_prob(252) {
                            *p = update_prob(&mut c, *p);
                        }
                    }
                }
            }
            for p in &mut self.prob.p.mv_joint {
                if c.get_prob(252) {
                    *p = ((c.get_uint(7) << 1) | 1) as u8;
                }
            }
            for mc in &mut self.prob.p.mv_comp {
                if c.get_prob(252) {
                    mc.sign = ((c.get_uint(7) << 1) | 1) as u8;
                }
                for p in &mut mc.classes {
                    if c.get_prob(252) {
                        *p = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
                if c.get_prob(252) {
                    mc.class0 = ((c.get_uint(7) << 1) | 1) as u8;
                }
                for p in &mut mc.bits {
                    if c.get_prob(252) {
                        *p = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
            }
            for mc in &mut self.prob.p.mv_comp {
                for row in &mut mc.class0_fp {
                    for p in row {
                        if c.get_prob(252) {
                            *p = ((c.get_uint(7) << 1) | 1) as u8;
                        }
                    }
                }
                for p in &mut mc.fp {
                    if c.get_prob(252) {
                        *p = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
            }
            if highprecisionmvs {
                for mc in &mut self.prob.p.mv_comp {
                    if c.get_prob(252) {
                        mc.class0_hp = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                    if c.get_prob(252) {
                        mc.hp = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
            }
        }

        Ok(Some(HeaderResult::Frame(FrameHeader {
            bpp,
            ss_h,
            ss_v,
            pix_fmt,
            colorspace,
            color_range,
            width,
            height,
            keyframe,
            invisible,
            errorres,
            intraonly,
            refreshrefmask,
            highprecisionmvs,
            filtermode,
            refreshctx,
            parallelmode,
            framectxid,
            use_last_frame_mvs,
            refidx,
            signbias,
            fixcompref,
            varcompref,
            filter_level,
            lossless,
            txfmmode,
            comppredmode,
            log2_tile_cols,
            log2_tile_rows,
            tile_cols,
            tile_rows,
            mvscale,
            mvstep,
            header_bytes: off2 + size2,
        })))
    }

    fn update_size(&mut self, w: usize, h: usize, bpp: u8) {
        let cols = w.div_ceil(8);
        let rows = h.div_ceil(8);
        let sb_cols = w.div_ceil(64);
        let sb_rows = h.div_ceil(64);
        self.w = w;
        self.h = h;
        self.cols = cols;
        self.rows = rows;
        if sb_cols != self.sb_cols || self.above_partition_ctx.len() < sb_cols * 8 {
            self.sb_cols = sb_cols;
            self.above_partition_ctx = vec![0; sb_cols * 8];
            self.above_mode_ctx = vec![0; sb_cols * 16];
            self.above_y_nnz_ctx = vec![0; sb_cols * 16];
            self.above_uv_nnz_ctx = [vec![0; sb_cols * 16], vec![0; sb_cols * 16]];
            self.above_skip_ctx = vec![0; sb_cols * 8];
            self.above_txfm_ctx = vec![0; sb_cols * 8];
            self.above_segpred_ctx = vec![0; sb_cols * 8];
            self.above_intra_ctx = vec![0; sb_cols * 8];
            self.above_comp_ctx = vec![0; sb_cols * 8];
            self.above_ref_ctx = vec![0; sb_cols * 8];
            self.above_filter_ctx = vec![0; sb_cols * 8];
            self.above_mv_ctx = vec![[Vp9Mv::default(); 2]; sb_cols * 16];
            self.lflvl = vec![Vp9Filter::default(); sb_cols];
        }
        self.sb_rows = sb_rows;
        let line_len = sb_cols * 64;
        if bpp <= 8 {
            for p in &mut self.intra_pred_u8 {
                if p.len() < line_len {
                    p.resize(line_len, 0);
                }
            }
        } else {
            for p in &mut self.intra_pred_u16 {
                if p.len() < line_len {
                    p.resize(line_len, 0);
                }
            }
        }
    }

    fn decode_tiles(
        &mut self,
        hdr: &FrameHeader,
        cur: &mut Vp9RefFrame,
        mut data: &[u8],
    ) -> Result<()> {
        for tile_row in 0..hdr.tile_rows {
            let (tile_row_start, tile_row_end) =
                tile_offset(tile_row, hdr.log2_tile_rows, self.sb_rows);

            let mut tile_coders: Vec<VpxRangeCoder<'_>> = Vec::with_capacity(hdr.tile_cols);
            for tile_col in 0..hdr.tile_cols {
                let tile_size = if tile_col == hdr.tile_cols - 1 && tile_row == hdr.tile_rows - 1 {
                    data.len()
                } else {
                    if data.len() < 4 {
                        return Err(Error::InvalidData("VP9 tile size truncated".into()));
                    }
                    let sz = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                    data = &data[4..];
                    sz
                };
                if tile_size > data.len() {
                    return Err(Error::InvalidData("VP9 tile exceeds packet length".into()));
                }
                let mut rc = VpxRangeCoder::new(&data[..tile_size])?;
                if rc.get_prob(128) {
                    return Err(Error::InvalidData("VP9 tile marker bit set".into()));
                }
                tile_coders.push(rc);
                data = &data[tile_size..];
            }

            let mut row = tile_row_start;
            while row < tile_row_end {
                let mut lflvl_idx = 0usize;
                for (tile_col, rc) in tile_coders.iter_mut().enumerate() {
                    let (tile_col_start, tile_col_end) =
                        tile_offset(tile_col, hdr.log2_tile_cols, self.sb_cols);
                    self.td.tile_col_start = tile_col_start;
                    self.td.left_partition_ctx = [0; 8];
                    self.td.left_skip_ctx = [0; 8];
                    if hdr.keyframe || hdr.intraonly {
                        self.td.left_mode_ctx = [DC_PRED; 16];
                    } else {
                        self.td.left_mode_ctx[..8].fill(NEARESTMV);
                    }
                    self.td.left_y_nnz_ctx = [0; 16];
                    self.td.left_uv_nnz_ctx = [[0; 16]; 2];
                    self.td.left_segpred_ctx = [0; 8];

                    let mut col = tile_col_start;
                    while col < tile_col_end {
                        self.lflvl[lflvl_idx].mask = [[[[0; 4]; 8]; 2]; 2];
                        if rc.is_end() {
                            return Err(Error::InvalidData("VP9 tile range coder overrun".into()));
                        }
                        self.decode_sb(rc, hdr, cur, row, col, lflvl_idx, BL_64X64)?;
                        col += 8;
                        lflvl_idx += 1;
                    }
                }

                // Backup pre-loopfilter bottom row of this SB row for intra pred
                // of the next SB row.
                if row + 8 < self.rows {
                    let y_row = (row * 8 + 63) * cur.y_stride;
                    let uv_row = (((row * 8) >> hdr.ss_v) + (64 >> hdr.ss_v) - 1) * cur.uv_stride;
                    let y_len = self.cols * 8;
                    let uv_len = (self.cols * 8) >> hdr.ss_h;
                    match &cur.planes {
                        PlaneData::U8 { y, u, v } => {
                            self.intra_pred_u8[0][..y_len]
                                .copy_from_slice(&y[y_row..y_row + y_len]);
                            self.intra_pred_u8[1][..uv_len]
                                .copy_from_slice(&u[uv_row..uv_row + uv_len]);
                            self.intra_pred_u8[2][..uv_len]
                                .copy_from_slice(&v[uv_row..uv_row + uv_len]);
                        }
                        PlaneData::U16 { y, u, v } => {
                            self.intra_pred_u16[0][..y_len]
                                .copy_from_slice(&y[y_row..y_row + y_len]);
                            self.intra_pred_u16[1][..uv_len]
                                .copy_from_slice(&u[uv_row..uv_row + uv_len]);
                            self.intra_pred_u16[2][..uv_len]
                                .copy_from_slice(&v[uv_row..uv_row + uv_len]);
                        }
                    }
                }

                // Loop-filter this SB row.
                if hdr.filter_level > 0 {
                    let mut col = 0usize;
                    let mut sb_x = 0usize;
                    while col < self.cols {
                        self.loopfilter_sb(hdr, cur, sb_x, row, col);
                        col += 8;
                        sb_x += 1;
                    }
                }

                row += 8;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_sb(
        &mut self,
        c: &mut VpxRangeCoder<'_>,
        hdr: &FrameHeader,
        cur: &mut Vp9RefFrame,
        row: usize,
        col: usize,
        lflvl_idx: usize,
        bl: usize,
    ) -> Result<()> {
        let ctx = (((self.above_partition_ctx[col] >> (3 - bl)) & 1)
            | (((self.td.left_partition_ctx[row & 7] >> (3 - bl)) & 1) << 1))
            as usize;
        let p = if hdr.keyframe || hdr.intraonly {
            VP9_DEFAULT_KF_PARTITION_PROBS[bl][ctx]
        } else {
            self.prob.p.partition[bl][ctx]
        };
        let hbs = 4usize >> bl;
        let bp: usize;

        if bl == BL_8X8 {
            bp = c.get_tree(&VP9_PARTITION_TREE, &p) as usize;
            self.decode_block(c, hdr, cur, row, col, lflvl_idx, bl, bp)?;
        } else if col + hbs < self.cols {
            if row + hbs < self.rows {
                bp = c.get_tree(&VP9_PARTITION_TREE, &p) as usize;
                match bp {
                    PARTITION_NONE => {
                        self.decode_block(c, hdr, cur, row, col, lflvl_idx, bl, bp)?;
                    }
                    PARTITION_H => {
                        self.decode_block(c, hdr, cur, row, col, lflvl_idx, bl, bp)?;
                        self.decode_block(c, hdr, cur, row + hbs, col, lflvl_idx, bl, bp)?;
                    }
                    PARTITION_V => {
                        self.decode_block(c, hdr, cur, row, col, lflvl_idx, bl, bp)?;
                        self.decode_block(c, hdr, cur, row, col + hbs, lflvl_idx, bl, bp)?;
                    }
                    PARTITION_SPLIT => {
                        self.decode_sb(c, hdr, cur, row, col, lflvl_idx, bl + 1)?;
                        self.decode_sb(c, hdr, cur, row, col + hbs, lflvl_idx, bl + 1)?;
                        self.decode_sb(c, hdr, cur, row + hbs, col, lflvl_idx, bl + 1)?;
                        self.decode_sb(c, hdr, cur, row + hbs, col + hbs, lflvl_idx, bl + 1)?;
                    }
                    _ => unreachable!(),
                }
            } else if c.get_prob(p[1]) {
                bp = PARTITION_SPLIT;
                self.decode_sb(c, hdr, cur, row, col, lflvl_idx, bl + 1)?;
                self.decode_sb(c, hdr, cur, row, col + hbs, lflvl_idx, bl + 1)?;
            } else {
                bp = PARTITION_H;
                self.decode_block(c, hdr, cur, row, col, lflvl_idx, bl, bp)?;
            }
        } else if row + hbs < self.rows {
            if c.get_prob(p[2]) {
                bp = PARTITION_SPLIT;
                self.decode_sb(c, hdr, cur, row, col, lflvl_idx, bl + 1)?;
                self.decode_sb(c, hdr, cur, row + hbs, col, lflvl_idx, bl + 1)?;
            } else {
                bp = PARTITION_V;
                self.decode_block(c, hdr, cur, row, col, lflvl_idx, bl, bp)?;
            }
        } else {
            bp = PARTITION_SPLIT;
            self.decode_sb(c, hdr, cur, row, col, lflvl_idx, bl + 1)?;
        }

        self.td.counts.partition[bl][ctx][bp] += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block(
        &mut self,
        c: &mut VpxRangeCoder<'_>,
        hdr: &FrameHeader,
        cur: &mut Vp9RefFrame,
        row: usize,
        col: usize,
        lflvl_idx: usize,
        bl: usize,
        bp: usize,
    ) -> Result<()> {
        let bs = bl * 3 + bp;
        let w4 = VP9_BWH_TAB[1][bs][0];
        let h4 = VP9_BWH_TAB[1][bs][1];

        self.td.row = row;
        self.td.row7 = row & 7;
        self.td.col = col;
        self.td.col7 = col & 7;
        self.td.min_mv = (-(128 + (col as i32) * 64), -(128 + (row as i32) * 64));
        self.td.max_mv = (
            128 + ((self.cols as i32) - (col as i32) - (w4 as i32)) * 64,
            128 + ((self.rows as i32) - (row as i32) - (h4 as i32)) * 64,
        );

        let mut b = Vp9Block {
            bs,
            ..Default::default()
        };
        self.decode_mode(c, hdr, cur, &mut b);
        b.uvtx = b.tx
            - usize::from(
                (hdr.ss_h != 0 && w4 * 2 == (1 << b.tx))
                    || (hdr.ss_v != 0 && h4 * 2 == (1 << b.tx)),
            );

        if !b.skip {
            let has_coeffs = self.decode_coeffs(c, hdr, &b);
            if !has_coeffs && b.bs <= BS_8X8 && !b.intra {
                b.skip = true;
                self.above_skip_ctx[col..col + w4].fill(1);
                let r7 = self.td.row7;
                self.td.left_skip_ctx[r7..r7 + h4].fill(1);
            }
        } else {
            let r7 = self.td.row7;
            self.above_y_nnz_ctx[col * 2..col * 2 + w4 * 2].fill(0);
            self.td.left_y_nnz_ctx[r7 * 2..r7 * 2 + h4 * 2].fill(0);
            let uv_aw = w4 << (1 - hdr.ss_h);
            let uv_ac = col << (1 - hdr.ss_h);
            let uv_lh = h4 << (1 - hdr.ss_v);
            let uv_lr = r7 << (1 - hdr.ss_v);
            self.above_uv_nnz_ctx[0][uv_ac..uv_ac + uv_aw].fill(0);
            self.above_uv_nnz_ctx[1][uv_ac..uv_ac + uv_aw].fill(0);
            self.td.left_uv_nnz_ctx[0][uv_lr..uv_lr + uv_lh].fill(0);
            self.td.left_uv_nnz_ctx[1][uv_lr..uv_lr + uv_lh].fill(0);
        }

        if b.intra {
            self.intra_recon(hdr, cur, &b);
        } else {
            self.inter_recon(hdr, cur, &b)?;
        }

        // Mark loop-filter levels and edge masks.
        if hdr.filter_level > 0 {
            let lvl = self.segmentation.feat[b.seg_id as usize].lflvl
                [if b.intra { 0 } else { b.ref_id[0] as usize + 1 }]
                [usize::from(b.mode[3] != ZEROMV)];
            if lvl > 0 {
                let x_end = (self.cols - col).min(w4);
                let y_end = (self.rows - row).min(h4);
                let skip_inter = !b.intra && b.skip;
                let col7 = self.td.col7;
                let row7 = self.td.row7;
                let lf = &mut self.lflvl[lflvl_idx];
                for y in 0..h4 {
                    lf.level[(row7 + y) * 8 + col7..(row7 + y) * 8 + col7 + w4].fill(lvl);
                }
                mask_edges(
                    &mut lf.mask[0],
                    0,
                    0,
                    row7,
                    col7,
                    x_end,
                    y_end,
                    0,
                    0,
                    b.tx,
                    skip_inter,
                );
                if hdr.ss_h != 0 || hdr.ss_v != 0 {
                    let col_end = if (self.cols & 1) != 0 && col + w4 >= self.cols {
                        self.cols & 7
                    } else {
                        0
                    };
                    let row_end = if (self.rows & 1) != 0 && row + h4 >= self.rows {
                        self.rows & 7
                    } else {
                        0
                    };
                    mask_edges(
                        &mut lf.mask[1],
                        hdr.ss_h,
                        hdr.ss_v,
                        row7,
                        col7,
                        x_end,
                        y_end,
                        col_end,
                        row_end,
                        b.uvtx,
                        skip_inter,
                    );
                }
            }
        }

        Ok(())
    }

    fn decode_mode(
        &mut self,
        c: &mut VpxRangeCoder<'_>,
        hdr: &FrameHeader,
        cur: &mut Vp9RefFrame,
        b: &mut Vp9Block,
    ) {
        const LEFT_CTX: [u8; 13] = [
            0x0, 0x8, 0x0, 0x8, 0xC, 0x8, 0xC, 0xE, 0xC, 0xE, 0xF, 0xE, 0xF,
        ];
        const ABOVE_CTX: [u8; 13] = [
            0x0, 0x0, 0x8, 0x8, 0x8, 0xC, 0xC, 0xC, 0xE, 0xE, 0xE, 0xF, 0xF,
        ];
        const MAX_TX: [usize; 13] = [
            TX_32X32, TX_32X32, TX_32X32, TX_32X32, TX_16X16, TX_16X16, TX_16X16, TX_8X8, TX_8X8,
            TX_8X8, TX_4X4, TX_4X4, TX_4X4,
        ];
        const INTER_MODE_CTX_LUT: [[usize; 14]; 14] = [
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 1, 3],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 1, 3],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 0, 3],
            [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 4],
        ];

        let row = self.td.row;
        let col = self.td.col;
        let row7 = self.td.row7;
        let max_tx = MAX_TX[b.bs];
        let bw4 = VP9_BWH_TAB[1][b.bs][0];
        let bh4 = VP9_BWH_TAB[1][b.bs][1];
        let w4 = (self.cols - col).min(bw4);
        let h4 = (self.rows - row).min(bh4);
        let have_a = row > 0;
        let have_l = col > self.td.tile_col_start;

        // Segmentation ID
        if !self.segmentation.enabled {
            b.seg_id = 0;
        } else if hdr.keyframe || hdr.intraonly {
            b.seg_id = if !self.segmentation.update_map {
                0
            } else {
                c.get_tree(&VP9_SEGMENTATION_TREE, &self.segmentation.prob)
            };
        } else if !self.segmentation.update_map
            || (self.segmentation.temporal
                && c.get_prob(
                    self.segmentation.pred_prob
                        [(self.above_segpred_ctx[col] + self.td.left_segpred_ctx[row7]) as usize],
                ))
        {
            b.seg_id = if !hdr.errorres {
                if let Some(ref rseg) = self.ref_segmap {
                    let mut pred = 8u8;
                    for y in 0..h4 {
                        let base = (row + y) * 8 * self.sb_cols + col;
                        for x in 0..w4 {
                            pred = pred.min(rseg.seg_map[base + x]);
                        }
                    }
                    pred
                } else {
                    0
                }
            } else {
                0
            };
            self.above_segpred_ctx[col..col + w4].fill(1);
            self.td.left_segpred_ctx[row7..row7 + h4].fill(1);
        } else {
            b.seg_id = c.get_tree(&VP9_SEGMENTATION_TREE, &self.segmentation.prob);
            self.above_segpred_ctx[col..col + w4].fill(0);
            self.td.left_segpred_ctx[row7..row7 + h4].fill(0);
        }

        if self.segmentation.enabled
            && (self.segmentation.update_map || hdr.keyframe || hdr.intraonly)
        {
            for y in 0..bh4 {
                let base = (row + y) * 8 * self.sb_cols + col;
                cur.seg_map[base..base + bw4].fill(b.seg_id);
            }
        }

        // Skip flag
        b.skip =
            self.segmentation.enabled && self.segmentation.feat[b.seg_id as usize].skip_enabled;
        if !b.skip {
            let ctx = (self.td.left_skip_ctx[row7] + self.above_skip_ctx[col]) as usize;
            let bit = c.get_prob(self.prob.p.skip[ctx]);
            self.td.counts.skip[ctx][usize::from(bit)] += 1;
            b.skip = bit;
        }

        // Intra vs Inter
        if hdr.keyframe || hdr.intraonly {
            b.intra = true;
        } else if self.segmentation.enabled && self.segmentation.feat[b.seg_id as usize].ref_enabled
        {
            b.intra = self.segmentation.feat[b.seg_id as usize].ref_val == 0;
        } else {
            let ctx = if have_a && have_l {
                let mut v = (self.above_intra_ctx[col] + self.td.left_intra_ctx[row7]) as usize;
                if v == 2 {
                    v += 1;
                }
                v
            } else if have_a {
                2 * self.above_intra_ctx[col] as usize
            } else if have_l {
                2 * self.td.left_intra_ctx[row7] as usize
            } else {
                0
            };
            let bit = c.get_prob(self.prob.p.intra[ctx]);
            self.td.counts.intra[ctx][usize::from(bit)] += 1;
            b.intra = !bit;
        }

        // Transform size
        if (b.intra || !b.skip) && hdr.txfmmode == TX_SWITCHABLE {
            let ctx = if have_a {
                if have_l {
                    let a_tx = if self.above_skip_ctx[col] != 0 {
                        max_tx
                    } else {
                        self.above_txfm_ctx[col] as usize
                    };
                    let l_tx = if self.td.left_skip_ctx[row7] != 0 {
                        max_tx
                    } else {
                        self.td.left_txfm_ctx[row7] as usize
                    };
                    usize::from(a_tx + l_tx > max_tx)
                } else {
                    usize::from(
                        self.above_skip_ctx[col] != 0
                            || (self.above_txfm_ctx[col] as usize) * 2 > max_tx,
                    )
                }
            } else if have_l {
                usize::from(
                    self.td.left_skip_ctx[row7] != 0
                        || (self.td.left_txfm_ctx[row7] as usize) * 2 > max_tx,
                )
            } else {
                1
            };
            b.tx = match max_tx {
                TX_32X32 => {
                    let mut tx = c.get_prob(self.prob.p.tx32p[ctx][0]) as usize;
                    if tx != 0 {
                        tx += c.get_prob(self.prob.p.tx32p[ctx][1]) as usize;
                        if tx == 2 {
                            tx += c.get_prob(self.prob.p.tx32p[ctx][2]) as usize;
                        }
                    }
                    self.td.counts.tx32p[ctx][tx] += 1;
                    tx
                }
                TX_16X16 => {
                    let mut tx = c.get_prob(self.prob.p.tx16p[ctx][0]) as usize;
                    if tx != 0 {
                        tx += c.get_prob(self.prob.p.tx16p[ctx][1]) as usize;
                    }
                    self.td.counts.tx16p[ctx][tx] += 1;
                    tx
                }
                TX_8X8 => {
                    let tx = c.get_prob(self.prob.p.tx8p[ctx]) as usize;
                    self.td.counts.tx8p[ctx][tx] += 1;
                    tx
                }
                _ => TX_4X4,
            };
        } else {
            b.tx = max_tx.min(hdr.txfmmode);
        }

        let mut vref = 0u8;
        let mut filter_id = 0u8;

        if hdr.keyframe || hdr.intraonly {
            b.comp = false;
            if b.bs > BS_8X8 {
                let a0 = self.above_mode_ctx[col * 2] as usize;
                let l0 = self.td.left_mode_ctx[row7 * 2] as usize;
                b.mode[0] = c.get_tree(&VP9_INTRAMODE_TREE, &VP9_DEFAULT_KF_YMODE_PROBS[a0][l0]);
                self.above_mode_ctx[col * 2] = b.mode[0];

                if b.bs != BS_8X4 {
                    let a1 = self.above_mode_ctx[col * 2 + 1] as usize;
                    b.mode[1] = c.get_tree(
                        &VP9_INTRAMODE_TREE,
                        &VP9_DEFAULT_KF_YMODE_PROBS[a1][b.mode[0] as usize],
                    );
                } else {
                    b.mode[1] = b.mode[0];
                }
                self.td.left_mode_ctx[row7 * 2] = b.mode[1];
                self.above_mode_ctx[col * 2 + 1] = b.mode[1];

                if b.bs != BS_4X8 {
                    let a0 = self.above_mode_ctx[col * 2] as usize;
                    let l1 = self.td.left_mode_ctx[row7 * 2 + 1] as usize;
                    b.mode[2] =
                        c.get_tree(&VP9_INTRAMODE_TREE, &VP9_DEFAULT_KF_YMODE_PROBS[a0][l1]);
                    self.above_mode_ctx[col * 2] = b.mode[2];
                    if b.bs != BS_8X4 {
                        let a1 = self.above_mode_ctx[col * 2 + 1] as usize;
                        b.mode[3] = c.get_tree(
                            &VP9_INTRAMODE_TREE,
                            &VP9_DEFAULT_KF_YMODE_PROBS[a1][b.mode[2] as usize],
                        );
                    } else {
                        b.mode[3] = b.mode[2];
                    }
                    self.td.left_mode_ctx[row7 * 2 + 1] = b.mode[3];
                    self.above_mode_ctx[col * 2 + 1] = b.mode[3];
                } else {
                    b.mode[2] = b.mode[0];
                    b.mode[3] = b.mode[1];
                    self.td.left_mode_ctx[row7 * 2 + 1] = b.mode[3];
                    self.above_mode_ctx[col * 2 + 1] = b.mode[3];
                }
            } else {
                let a0 = self.above_mode_ctx[col * 2] as usize;
                let l0 = self.td.left_mode_ctx[row7 * 2] as usize;
                let m = c.get_tree(&VP9_INTRAMODE_TREE, &VP9_DEFAULT_KF_YMODE_PROBS[a0][l0]);
                b.mode = [m; 4];
                let aw = VP9_BWH_TAB[0][b.bs][0];
                let lh = VP9_BWH_TAB[0][b.bs][1];
                self.above_mode_ctx[col * 2..col * 2 + aw].fill(m);
                self.td.left_mode_ctx[row7 * 2..row7 * 2 + lh].fill(m);
            }
            b.uvmode = c.get_tree(
                &VP9_INTRAMODE_TREE,
                &VP9_DEFAULT_KF_UVMODE_PROBS[b.mode[3] as usize],
            );
        } else if b.intra {
            b.comp = false;
            if b.bs > BS_8X8 {
                b.mode[0] = c.get_tree(&VP9_INTRAMODE_TREE, &self.prob.p.y_mode[0]);
                self.td.counts.y_mode[0][b.mode[0] as usize] += 1;
                if b.bs != BS_8X4 {
                    b.mode[1] = c.get_tree(&VP9_INTRAMODE_TREE, &self.prob.p.y_mode[0]);
                    self.td.counts.y_mode[0][b.mode[1] as usize] += 1;
                } else {
                    b.mode[1] = b.mode[0];
                }
                if b.bs != BS_4X8 {
                    b.mode[2] = c.get_tree(&VP9_INTRAMODE_TREE, &self.prob.p.y_mode[0]);
                    self.td.counts.y_mode[0][b.mode[2] as usize] += 1;
                    if b.bs != BS_8X4 {
                        b.mode[3] = c.get_tree(&VP9_INTRAMODE_TREE, &self.prob.p.y_mode[0]);
                        self.td.counts.y_mode[0][b.mode[3] as usize] += 1;
                    } else {
                        b.mode[3] = b.mode[2];
                    }
                } else {
                    b.mode[2] = b.mode[0];
                    b.mode[3] = b.mode[1];
                }
            } else {
                const SIZE_GROUP: [usize; 10] = [3, 3, 3, 3, 2, 2, 2, 1, 1, 1];
                let sz = SIZE_GROUP[b.bs];
                let m = c.get_tree(&VP9_INTRAMODE_TREE, &self.prob.p.y_mode[sz]);
                b.mode = [m; 4];
                self.td.counts.y_mode[sz][m as usize] += 1;
            }
            b.uvmode = c.get_tree(
                &VP9_INTRAMODE_TREE,
                &self.prob.p.uv_mode[b.mode[3] as usize],
            );
            self.td.counts.uv_mode[b.mode[3] as usize][b.uvmode as usize] += 1;
        } else {
            // Inter block
            if self.segmentation.enabled && self.segmentation.feat[b.seg_id as usize].ref_enabled {
                b.comp = false;
                b.ref_id[0] = self.segmentation.feat[b.seg_id as usize].ref_val - 1;
            } else {
                // Compound prediction flag
                if hdr.comppredmode != PRED_SWITCHABLE {
                    b.comp = hdr.comppredmode == PRED_COMPREF;
                } else {
                    let ac = self.above_comp_ctx[col] != 0;
                    let lc = self.td.left_comp_ctx[row7] != 0;
                    let ai = self.above_intra_ctx[col] != 0;
                    let li = self.td.left_intra_ctx[row7] != 0;
                    let ar = self.above_ref_ctx[col];
                    let lr = self.td.left_ref_ctx[row7];
                    let ctx = if have_a {
                        if have_l {
                            if ac && lc {
                                4
                            } else if ac {
                                2 + usize::from(li || lr == hdr.fixcompref)
                            } else if lc {
                                2 + usize::from(ai || ar == hdr.fixcompref)
                            } else {
                                usize::from(
                                    (!ai && ar == hdr.fixcompref) ^ (!li && lr == hdr.fixcompref),
                                )
                            }
                        } else if ac {
                            3
                        } else {
                            usize::from(!ai && ar == hdr.fixcompref)
                        }
                    } else if have_l {
                        if lc {
                            3
                        } else {
                            usize::from(!li && lr == hdr.fixcompref)
                        }
                    } else {
                        1
                    };
                    let bit = c.get_prob(self.prob.p.comp[ctx]);
                    self.td.counts.comp[ctx][usize::from(bit)] += 1;
                    b.comp = bit;
                }

                // Reference frame indices
                let ac = self.above_comp_ctx[col] != 0;
                let lc = self.td.left_comp_ctx[row7] != 0;
                let ai = self.above_intra_ctx[col] != 0;
                let li = self.td.left_intra_ctx[row7] != 0;
                let ar = self.above_ref_ctx[col];
                let lr = self.td.left_ref_ctx[row7];

                if b.comp {
                    let fix_idx = usize::from(hdr.signbias[hdr.fixcompref as usize]);
                    let var_idx = 1 - fix_idx;
                    b.ref_id[fix_idx] = hdr.fixcompref;
                    let v1 = hdr.varcompref[1];
                    let v0 = hdr.varcompref[0];
                    let ctx = if have_a {
                        if have_l {
                            if ai {
                                if li { 2 } else { 1 + 2 * usize::from(lr != v1) }
                            } else if li {
                                1 + 2 * usize::from(ar != v1)
                            } else if lr == ar && ar == v1 {
                                0
                            } else if !lc && !ac {
                                if (ar == hdr.fixcompref && lr == v0)
                                    || (lr == hdr.fixcompref && ar == v0)
                                {
                                    4
                                } else if ar == lr {
                                    3
                                } else {
                                    1
                                }
                            } else if !lc {
                                if ar == v1 && lr != v1 {
                                    1
                                } else if lr == v1 && ar != v1 {
                                    2
                                } else {
                                    4
                                }
                            } else if !ac {
                                if lr == v1 && ar != v1 {
                                    1
                                } else if ar == v1 && lr != v1 {
                                    2
                                } else {
                                    4
                                }
                            } else if lr == ar {
                                4
                            } else {
                                2
                            }
                        } else if ai {
                            2
                        } else if ac {
                            4 * usize::from(ar != v1)
                        } else {
                            3 * usize::from(ar != v1)
                        }
                    } else if have_l {
                        if li {
                            2
                        } else if lc {
                            4 * usize::from(lr != v1)
                        } else {
                            3 * usize::from(lr != v1)
                        }
                    } else {
                        2
                    };
                    let bit = c.get_prob(self.prob.p.comp_ref[ctx]) as usize;
                    b.ref_id[var_idx] = hdr.varcompref[bit];
                    self.td.counts.comp_ref[ctx][bit] += 1;
                } else {
                    let ctx0 = if have_a && !ai {
                        if have_l && !li {
                            if lc {
                                if ac {
                                    1 + usize::from(hdr.fixcompref == 0 || lr == 0 || ar == 0)
                                } else {
                                    3 * usize::from(ar == 0)
                                        + usize::from(hdr.fixcompref == 0 || lr == 0)
                                }
                            } else if ac {
                                3 * usize::from(lr == 0)
                                    + usize::from(hdr.fixcompref == 0 || ar == 0)
                            } else {
                                2 * usize::from(lr == 0) + 2 * usize::from(ar == 0)
                            }
                        } else if ac {
                            1 + usize::from(hdr.fixcompref == 0 || ar == 0)
                        } else {
                            4 * usize::from(ar == 0)
                        }
                    } else if have_l && !li {
                        if lc {
                            1 + usize::from(hdr.fixcompref == 0 || lr == 0)
                        } else {
                            4 * usize::from(lr == 0)
                        }
                    } else {
                        2
                    };
                    let bit0 = c.get_prob(self.prob.p.single_ref[ctx0][0]) as usize;
                    self.td.counts.single_ref[ctx0][0][bit0] += 1;
                    if bit0 == 0 {
                        b.ref_id[0] = 0;
                    } else {
                        let ctx1 = if have_a {
                            if have_l {
                                if li {
                                    if ai {
                                        2
                                    } else if ac {
                                        1 + 2 * usize::from(hdr.fixcompref == 1 || ar == 1)
                                    } else if ar == 0 {
                                        3
                                    } else {
                                        4 * usize::from(ar == 1)
                                    }
                                } else if ai {
                                    if lc {
                                        1 + 2 * usize::from(hdr.fixcompref == 1 || lr == 1)
                                    } else if lr == 0 {
                                        3
                                    } else {
                                        4 * usize::from(lr == 1)
                                    }
                                } else if ac {
                                    if lc {
                                        if lr == ar {
                                            3 * usize::from(hdr.fixcompref == 1 || lr == 1)
                                        } else {
                                            2
                                        }
                                    } else if lr == 0 {
                                        1 + 2 * usize::from(hdr.fixcompref == 1 || ar == 1)
                                    } else {
                                        3 * usize::from(lr == 1)
                                            + usize::from(hdr.fixcompref == 1 || ar == 1)
                                    }
                                } else if lc {
                                    if ar == 0 {
                                        1 + 2 * usize::from(hdr.fixcompref == 1 || lr == 1)
                                    } else {
                                        3 * usize::from(ar == 1)
                                            + usize::from(hdr.fixcompref == 1 || lr == 1)
                                    }
                                } else if ar == 0 {
                                    if lr == 0 { 3 } else { 4 * usize::from(lr == 1) }
                                } else if lr == 0 {
                                    4 * usize::from(ar == 1)
                                } else {
                                    2 * usize::from(lr == 1) + 2 * usize::from(ar == 1)
                                }
                            } else if ai || (!ac && ar == 0) {
                                2
                            } else if ac {
                                3 * usize::from(hdr.fixcompref == 1 || ar == 1)
                            } else {
                                4 * usize::from(ar == 1)
                            }
                        } else if have_l {
                            if li || (!lc && lr == 0) {
                                2
                            } else if lc {
                                3 * usize::from(hdr.fixcompref == 1 || lr == 1)
                            } else {
                                4 * usize::from(lr == 1)
                            }
                        } else {
                            2
                        };
                        let bit1 = c.get_prob(self.prob.p.single_ref[ctx1][1]) as usize;
                        self.td.counts.single_ref[ctx1][1][bit1] += 1;
                        b.ref_id[0] = 1 + bit1 as u8;
                    }
                }
            }

            // Inter mode for >= 8x8
            if b.bs <= BS_8X8 {
                if self.segmentation.enabled
                    && self.segmentation.feat[b.seg_id as usize].skip_enabled
                {
                    b.mode = [ZEROMV; 4];
                } else {
                    const OFF: [usize; 10] = [3, 0, 0, 1, 0, 0, 0, 0, 0, 0];
                    let ctx = INTER_MODE_CTX_LUT[self.above_mode_ctx[col + OFF[b.bs]] as usize]
                        [self.td.left_mode_ctx[row7 + OFF[b.bs]] as usize];
                    let m = c.get_tree(&VP9_INTER_MODE_TREE, &self.prob.p.mv_mode[ctx]);
                    b.mode = [m; 4];
                    self.td.counts.mv_mode[ctx][(m - 10) as usize] += 1;
                }
            }

            // Interpolation filter
            if hdr.filtermode == FILTER_SWITCHABLE {
                let ctx = if have_a && self.above_mode_ctx[col] >= NEARESTMV {
                    if have_l && self.td.left_mode_ctx[row7] >= NEARESTMV {
                        if self.above_filter_ctx[col] == self.td.left_filter_ctx[row7] {
                            self.td.left_filter_ctx[row7] as usize
                        } else {
                            3
                        }
                    } else {
                        self.above_filter_ctx[col] as usize
                    }
                } else if have_l && self.td.left_mode_ctx[row7] >= NEARESTMV {
                    self.td.left_filter_ctx[row7] as usize
                } else {
                    3
                };
                filter_id = c.get_tree(&VP9_FILTER_TREE, &self.prob.p.filter[ctx]);
                self.td.counts.filter[ctx][filter_id as usize] += 1;
                b.filter = VP9_FILTER_LUT[filter_id as usize];
            } else {
                b.filter = hdr.filtermode;
            }

            // Motion vectors
            if b.bs > BS_8X8 {
                let ctx = INTER_MODE_CTX_LUT[self.above_mode_ctx[col] as usize]
                    [self.td.left_mode_ctx[row7] as usize];
                b.mode[0] = c.get_tree(&VP9_INTER_MODE_TREE, &self.prob.p.mv_mode[ctx]);
                self.td.counts.mv_mode[ctx][(b.mode[0] - 10) as usize] += 1;
                self.fill_mv(c, hdr, cur, b, 0, b.mode[0], 0);

                if b.bs != BS_8X4 {
                    b.mode[1] = c.get_tree(&VP9_INTER_MODE_TREE, &self.prob.p.mv_mode[ctx]);
                    self.td.counts.mv_mode[ctx][(b.mode[1] - 10) as usize] += 1;
                    self.fill_mv(c, hdr, cur, b, 1, b.mode[1], 1);
                } else {
                    b.mode[1] = b.mode[0];
                    b.mv[1] = b.mv[0];
                }

                if b.bs != BS_4X8 {
                    b.mode[2] = c.get_tree(&VP9_INTER_MODE_TREE, &self.prob.p.mv_mode[ctx]);
                    self.td.counts.mv_mode[ctx][(b.mode[2] - 10) as usize] += 1;
                    self.fill_mv(c, hdr, cur, b, 2, b.mode[2], 2);
                    if b.bs != BS_8X4 {
                        b.mode[3] = c.get_tree(&VP9_INTER_MODE_TREE, &self.prob.p.mv_mode[ctx]);
                        self.td.counts.mv_mode[ctx][(b.mode[3] - 10) as usize] += 1;
                        self.fill_mv(c, hdr, cur, b, 3, b.mode[3], 3);
                    } else {
                        b.mode[3] = b.mode[2];
                        b.mv[3] = b.mv[2];
                    }
                } else {
                    b.mode[2] = b.mode[0];
                    b.mv[2] = b.mv[0];
                    b.mode[3] = b.mode[1];
                    b.mv[3] = b.mv[1];
                }
            } else {
                self.fill_mv(c, hdr, cur, b, 0, b.mode[0], -1);
                b.mv[1] = b.mv[0];
                b.mv[2] = b.mv[0];
                b.mv[3] = b.mv[0];
            }

            vref = b.ref_id[if b.comp {
                usize::from(hdr.signbias[hdr.varcompref[0] as usize])
            } else {
                0
            }];
        }

        // Update above & left contexts
        self.above_skip_ctx[col..col + bw4].fill(u8::from(b.skip));
        self.above_txfm_ctx[col..col + bw4].fill(b.tx as u8);
        self.above_partition_ctx[col..col + bw4].fill(ABOVE_CTX[b.bs]);
        self.td.left_skip_ctx[row7..row7 + bh4].fill(u8::from(b.skip));
        self.td.left_txfm_ctx[row7..row7 + bh4].fill(b.tx as u8);
        self.td.left_partition_ctx[row7..row7 + bh4].fill(LEFT_CTX[b.bs]);

        if !hdr.keyframe && !hdr.intraonly {
            self.above_intra_ctx[col..col + bw4].fill(u8::from(b.intra));
            self.above_comp_ctx[col..col + bw4].fill(u8::from(b.comp));
            self.above_mode_ctx[col..col + bw4].fill(b.mode[3]);
            self.td.left_intra_ctx[row7..row7 + bh4].fill(u8::from(b.intra));
            self.td.left_comp_ctx[row7..row7 + bh4].fill(u8::from(b.comp));
            self.td.left_mode_ctx[row7..row7 + bh4].fill(b.mode[3]);
            if !b.intra {
                self.above_ref_ctx[col..col + bw4].fill(vref);
                self.td.left_ref_ctx[row7..row7 + bh4].fill(vref);
                if hdr.filtermode == FILTER_SWITCHABLE {
                    self.above_filter_ctx[col..col + bw4].fill(filter_id);
                    self.td.left_filter_ctx[row7..row7 + bh4].fill(filter_id);
                }
            }

            if b.bs > BS_8X8 {
                self.td.left_mv_ctx[row7 * 2] = b.mv[1];
                self.td.left_mv_ctx[row7 * 2 + 1] = b.mv[3];
                self.above_mv_ctx[col * 2] = b.mv[2];
                self.above_mv_ctx[col * 2 + 1] = b.mv[3];
            } else {
                self.above_mv_ctx[col * 2..col * 2 + w4 * 2].fill(b.mv[3]);
                self.td.left_mv_ctx[row7 * 2..row7 * 2 + h4 * 2].fill(b.mv[3]);
            }
        }

        // Write `cur.mv` grid for subsequent MV prediction & next frame's `ref_mvpair`.
        let mv_entry = if b.intra {
            Vp9MvRefPair::default()
        } else if b.comp {
            Vp9MvRefPair {
                mv: b.mv[3],
                ref_id: [b.ref_id[0] as i8, b.ref_id[1] as i8],
            }
        } else {
            Vp9MvRefPair {
                mv: [b.mv[3][0], Vp9Mv::default()],
                ref_id: [b.ref_id[0] as i8, -1],
            }
        };
        for y in 0..h4 {
            let base = (row + y) * self.sb_cols * 8 + col;
            cur.mv[base..base + w4].fill(mv_entry);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_mv(
        &mut self,
        c: &mut VpxRangeCoder<'_>,
        hdr: &FrameHeader,
        cur: &Vp9RefFrame,
        b: &mut Vp9Block,
        sub_idx: usize,
        mode: u8,
        sb: i32,
    ) {
        if mode == ZEROMV {
            b.mv[sub_idx] = [Vp9Mv::default(); 2];
            return;
        }
        let n_refs = if b.comp { 2 } else { 1 };
        for z in 0..n_refs {
            let mut mv = self.find_ref_mvs(
                hdr,
                cur,
                b,
                b.ref_id[z] as i8,
                z,
                mode == NEARMV,
                if mode == NEWMV { -1 } else { sb },
            );
            let hp = hdr.highprecisionmvs && mv.x.abs() < 64 && mv.y.abs() < 64;
            if (mode == NEWMV || sb == -1) && !hp {
                if (mv.y & 1) != 0 {
                    mv.y += if mv.y < 0 { 1 } else { -1 };
                }
                if (mv.x & 1) != 0 {
                    mv.x += if mv.x < 0 { 1 } else { -1 };
                }
            }
            if mode == NEWMV {
                let joint = c.get_tree(&VP9_MV_JOINT_TREE, &self.prob.p.mv_joint);
                self.td.counts.mv_joint[joint as usize] += 1;
                if joint >= MV_JOINT_V {
                    mv.y = mv.y.wrapping_add(self.read_mv_component(c, 0, hp));
                }
                if (joint & 1) != 0 {
                    mv.x = mv.x.wrapping_add(self.read_mv_component(c, 1, hp));
                }
            }
            b.mv[sub_idx][z] = mv;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn find_ref_mvs(
        &self,
        hdr: &FrameHeader,
        cur: &Vp9RefFrame,
        b: &Vp9Block,
        ref_id: i8,
        z: usize,
        need_near: bool,
        sb: i32,
    ) -> Vp9Mv {
        const MV_REF_BLK_OFF: [[[i8; 2]; 8]; 13] = [
            [
                [3, -1],
                [-1, 3],
                [4, -1],
                [-1, 4],
                [-1, -1],
                [0, -1],
                [-1, 0],
                [6, -1],
            ],
            [
                [0, -1],
                [-1, 0],
                [4, -1],
                [-1, 2],
                [-1, -1],
                [0, -3],
                [-3, 0],
                [2, -1],
            ],
            [
                [-1, 0],
                [0, -1],
                [-1, 4],
                [2, -1],
                [-1, -1],
                [-3, 0],
                [0, -3],
                [-1, 2],
            ],
            [
                [1, -1],
                [-1, 1],
                [2, -1],
                [-1, 2],
                [-1, -1],
                [0, -3],
                [-3, 0],
                [-3, -3],
            ],
            [
                [0, -1],
                [-1, 0],
                [2, -1],
                [-1, -1],
                [-1, 1],
                [0, -3],
                [-3, 0],
                [-3, -3],
            ],
            [
                [-1, 0],
                [0, -1],
                [-1, 2],
                [-1, -1],
                [1, -1],
                [-3, 0],
                [0, -3],
                [-3, -3],
            ],
            [
                [0, -1],
                [-1, 0],
                [1, -1],
                [-1, 1],
                [-1, -1],
                [0, -3],
                [-3, 0],
                [-3, -3],
            ],
            [
                [0, -1],
                [-1, 0],
                [1, -1],
                [-1, -1],
                [0, -2],
                [-2, 0],
                [-2, -1],
                [-1, -2],
            ],
            [
                [-1, 0],
                [0, -1],
                [-1, 1],
                [-1, -1],
                [-2, 0],
                [0, -2],
                [-1, -2],
                [-2, -1],
            ],
            [
                [0, -1],
                [-1, 0],
                [-1, -1],
                [0, -2],
                [-2, 0],
                [-1, -2],
                [-2, -1],
                [-2, -2],
            ],
            [
                [0, -1],
                [-1, 0],
                [-1, -1],
                [0, -2],
                [-2, 0],
                [-1, -2],
                [-2, -1],
                [-2, -2],
            ],
            [
                [0, -1],
                [-1, 0],
                [-1, -1],
                [0, -2],
                [-2, 0],
                [-1, -2],
                [-2, -1],
                [-2, -2],
            ],
            [
                [0, -1],
                [-1, 0],
                [-1, -1],
                [0, -2],
                [-2, 0],
                [-1, -2],
                [-2, -1],
                [-2, -2],
            ],
        ];

        let clamp = |mv: Vp9Mv| Vp9Mv {
            x: (mv.x as i32).clamp(self.td.min_mv.0, self.td.max_mv.0) as i16,
            y: (mv.y as i32).clamp(self.td.min_mv.1, self.td.max_mv.1) as i16,
        };

        let mut mem: Option<Vp9Mv> = None;
        let mut mem_sub8x8: Option<Vp9Mv> = None;

        macro_rules! try_direct {
            ($mv:expr) => {{
                let m = $mv;
                if !need_near {
                    return m;
                } else if mem.is_none() {
                    mem = Some(m);
                } else if mem != Some(m) {
                    return m;
                }
            }};
        }

        macro_rules! try_mv {
            ($mv:expr) => {{
                let m = $mv;
                if sb > 0 {
                    let tmp = clamp(m);
                    if mem_sub8x8.is_none() {
                        if Some(tmp) != mem {
                            return tmp;
                        }
                        #[allow(unused_assignments)]
                        {
                            mem_sub8x8 = Some(m);
                        }
                    } else if mem_sub8x8 != Some(m) {
                        return if Some(tmp) != mem {
                            tmp
                        } else {
                            Vp9Mv::default()
                        };
                    }
                } else if !need_near {
                    return clamp(m);
                } else if mem.is_none() {
                    #[allow(unused_assignments)]
                    {
                        mem = Some(m);
                    }
                } else if mem != Some(m) {
                    return clamp(m);
                }
            }};
        }

        macro_rules! try_scale_mv {
            ($mv:expr, $neg:expr) => {{
                let m = if $neg {
                    Vp9Mv {
                        x: -$mv.x,
                        y: -$mv.y,
                    }
                } else {
                    $mv
                };
                try_mv!(m);
            }};
        }

        let row = self.td.row;
        let col = self.td.col;
        let row7 = self.td.row7;
        let p = &MV_REF_BLK_OFF[b.bs];
        let stride8 = self.sb_cols * 8;

        let start_i = if sb >= 0 {
            if sb == 1 || sb == 2 {
                try_direct!(b.mv[0][z]);
            } else if sb == 3 {
                try_direct!(b.mv[2][z]);
                try_direct!(b.mv[1][z]);
                try_direct!(b.mv[0][z]);
            }
            if row > 0 {
                let mv = cur.mv[(row - 1) * stride8 + col];
                let idx = 2 * col + (sb as usize & 1);
                if mv.ref_id[0] == ref_id {
                    try_mv!(self.above_mv_ctx[idx][0]);
                } else if mv.ref_id[1] == ref_id {
                    try_mv!(self.above_mv_ctx[idx][1]);
                }
            }
            if col > self.td.tile_col_start {
                let mv = cur.mv[row * stride8 + col - 1];
                let idx = 2 * row7 + (sb as usize >> 1);
                if mv.ref_id[0] == ref_id {
                    try_mv!(self.td.left_mv_ctx[idx][0]);
                } else if mv.ref_id[1] == ref_id {
                    try_mv!(self.td.left_mv_ctx[idx][1]);
                }
            }
            2
        } else {
            0
        };

        // Spatial neighbors (same reference)
        for off in &p[start_i..8] {
            let nc = col as isize + off[0] as isize;
            let nr = row as isize + off[1] as isize;
            if nc >= self.td.tile_col_start as isize
                && nc < self.cols as isize
                && nr >= 0
                && nr < self.rows as isize
            {
                let mv = cur.mv[nr as usize * stride8 + nc as usize];
                if mv.ref_id[0] == ref_id {
                    try_mv!(mv.mv[0]);
                } else if mv.ref_id[1] == ref_id {
                    try_mv!(mv.mv[1]);
                }
            }
        }

        // Temporal neighbor (same reference)
        if hdr.use_last_frame_mvs
            && let Some(ref prev) = self.ref_mvpair
        {
            let mv = prev.mv[row * stride8 + col];
            if mv.ref_id[0] == ref_id {
                try_mv!(mv.mv[0]);
            } else if mv.ref_id[1] == ref_id {
                try_mv!(mv.mv[1]);
            }
        }

        // Spatial neighbors (different reference)
        let ref_bias = hdr.signbias[ref_id as usize];
        for off in p {
            let nc = col as isize + off[0] as isize;
            let nr = row as isize + off[1] as isize;
            if nc >= self.td.tile_col_start as isize
                && nc < self.cols as isize
                && nr >= 0
                && nr < self.rows as isize
            {
                let mv = cur.mv[nr as usize * stride8 + nc as usize];
                if mv.ref_id[0] != ref_id && mv.ref_id[0] >= 0 {
                    try_scale_mv!(mv.mv[0], hdr.signbias[mv.ref_id[0] as usize] != ref_bias);
                }
                if mv.ref_id[1] != ref_id && mv.ref_id[1] >= 0 && mv.mv[0] != mv.mv[1] {
                    try_scale_mv!(mv.mv[1], hdr.signbias[mv.ref_id[1] as usize] != ref_bias);
                }
            }
        }

        // Temporal neighbor (different reference)
        if hdr.use_last_frame_mvs
            && let Some(ref prev) = self.ref_mvpair
        {
            let mv = prev.mv[row * stride8 + col];
            if mv.ref_id[0] != ref_id && mv.ref_id[0] >= 0 {
                try_scale_mv!(mv.mv[0], hdr.signbias[mv.ref_id[0] as usize] != ref_bias);
            }
            if mv.ref_id[1] != ref_id && mv.ref_id[1] >= 0 && mv.mv[0] != mv.mv[1] {
                try_scale_mv!(mv.mv[1], hdr.signbias[mv.ref_id[1] as usize] != ref_bias);
            }
        }

        clamp(Vp9Mv::default())
    }

    fn read_mv_component(&mut self, c: &mut VpxRangeCoder<'_>, idx: usize, hp: bool) -> i16 {
        let mc = self.prob.p.mv_comp[idx];
        let sign = c.get_prob(mc.sign);
        let cls = c.get_tree(&VP9_MV_CLASS_TREE, &mc.classes) as usize;
        let cc = &mut self.td.counts.mv_comp[idx];
        cc.sign[usize::from(sign)] += 1;
        cc.classes[cls] += 1;

        let n: i32 = if cls != 0 {
            let mut val = 0i32;
            for m in 0..cls {
                let bit = c.get_prob(mc.bits[m]);
                val |= (bit as i32) << m;
                cc.bits[m][usize::from(bit)] += 1;
            }
            val <<= 3;
            let fp = c.get_tree(&VP9_MV_FP_TREE, &mc.fp) as i32;
            val |= fp << 1;
            cc.fp[fp as usize] += 1;
            if hp {
                let bit = c.get_prob(mc.hp);
                cc.hp[usize::from(bit)] += 1;
                val |= bit as i32;
            } else {
                val |= 1;
                cc.hp[1] += 1;
            }
            val + (8 << cls)
        } else {
            let d = c.get_prob(mc.class0) as usize;
            cc.class0[d] += 1;
            let fp = c.get_tree(&VP9_MV_FP_TREE, &mc.class0_fp[d]) as i32;
            cc.class0_fp[d][fp as usize] += 1;
            let mut val = ((d as i32) << 3) | (fp << 1);
            if hp {
                let bit = c.get_prob(mc.class0_hp);
                cc.class0_hp[usize::from(bit)] += 1;
                val |= bit as i32;
            } else {
                val |= 1;
                cc.class0_hp[1] += 1;
            }
            val
        };
        let mag = n + 1;
        (if sign { -mag } else { mag }) as i16
    }

    fn decode_coeffs(
        &mut self,
        c: &mut VpxRangeCoder<'_>,
        hdr: &FrameHeader,
        b: &Vp9Block,
    ) -> bool {
        const BAND_COUNTS: [[usize; 6]; 4] = [
            [1, 2, 3, 4, 3, 16 - 13],
            [1, 2, 3, 4, 11, 64 - 21],
            [1, 2, 3, 4, 11, 256 - 21],
            [1, 2, 3, 4, 11, 1024 - 21],
        ];

        let row = self.td.row;
        let col = self.td.col;
        let row7 = self.td.row7;
        let w4 = VP9_BWH_TAB[1][b.bs][0] << 1;
        let h4 = VP9_BWH_TAB[1][b.bs][1] << 1;
        let end_x = (2 * (self.cols - col)).min(w4);
        let end_y = (2 * (self.rows - row)).min(h4);
        let qmul = self.segmentation.feat[b.seg_id as usize].qmul;
        let is_inter = usize::from(!b.intra);
        let tx_scan_idx = 4 * usize::from(hdr.lossless) + b.tx;
        let mut total_coeff = false;

        // Y coefficients
        let step = 1usize << b.tx;
        let is_tx32 = b.tx == TX_32X32;
        merge_nnz(&mut self.above_y_nnz_ctx[col * 2..col * 2 + end_x], step);
        merge_nnz(
            &mut self.td.left_y_nnz_ctx[row7 * 2..row7 * 2 + end_y],
            step,
        );

        let mut n = 0usize;
        let mut y = 0;
        while y < end_y {
            let mut x = 0;
            while x < end_x {
                let mode_idx = if b.tx == TX_4X4 && b.bs > BS_8X8 {
                    n
                } else {
                    0
                };
                let txtp = VP9_INTRA_TXFM_TYPE[b.mode[mode_idx] as usize];
                let nnz_in = (self.above_y_nnz_ctx[col * 2 + x]
                    + self.td.left_y_nnz_ctx[row7 * 2 + y]) as usize;
                let eob = decode_coeffs_block(
                    c,
                    &mut self.td.block_y[16 * n..16 * n + 16 * step * step],
                    16 * step * step,
                    is_tx32,
                    hdr.bpp,
                    &mut self.td.counts.coef[b.tx][0][is_inter],
                    &mut self.td.counts.eob[b.tx][0][is_inter],
                    &self.prob.coef[b.tx][0][is_inter],
                    nnz_in,
                    VP9_SCANS[tx_scan_idx][txtp],
                    VP9_SCANS_NB[tx_scan_idx][txtp],
                    &BAND_COUNTS[b.tx],
                    qmul[0],
                );
                let nz = u8::from(eob != 0);
                self.above_y_nnz_ctx[col * 2 + x] = nz;
                self.td.left_y_nnz_ctx[row7 * 2 + y] = nz;
                total_coeff |= eob != 0;
                self.td.eob_y[n] = eob as u16;
                x += step;
                n += step * step;
            }
            y += step;
        }
        splat_nnz(&mut self.above_y_nnz_ctx[col * 2..col * 2 + end_x], step);
        splat_nnz(
            &mut self.td.left_y_nnz_ctx[row7 * 2..row7 * 2 + end_y],
            step,
        );

        // UV coefficients
        let uv_end_x = end_x >> hdr.ss_h;
        let uv_end_y = end_y >> hdr.ss_v;
        let uv_step = 1usize << b.uvtx;
        let uv_tx32 = b.uvtx == TX_32X32;
        let uv_scan = VP9_SCANS[b.uvtx][DCT_DCT];
        let uv_nb = VP9_SCANS_NB[b.uvtx][DCT_DCT];
        let uv_ac = col << (1 - hdr.ss_h);
        let uv_lr = row7 << (1 - hdr.ss_v);

        for pl in 0..2 {
            merge_nnz(
                &mut self.above_uv_nnz_ctx[pl][uv_ac..uv_ac + uv_end_x],
                uv_step,
            );
            merge_nnz(
                &mut self.td.left_uv_nnz_ctx[pl][uv_lr..uv_lr + uv_end_y],
                uv_step,
            );
            let mut n = 0usize;
            let mut y = 0;
            while y < uv_end_y {
                let mut x = 0;
                while x < uv_end_x {
                    let nnz_in = (self.above_uv_nnz_ctx[pl][uv_ac + x]
                        + self.td.left_uv_nnz_ctx[pl][uv_lr + y])
                        as usize;
                    let eob = decode_coeffs_block(
                        c,
                        &mut self.td.block_uv[pl][16 * n..16 * n + 16 * uv_step * uv_step],
                        16 * uv_step * uv_step,
                        uv_tx32,
                        hdr.bpp,
                        &mut self.td.counts.coef[b.uvtx][1][is_inter],
                        &mut self.td.counts.eob[b.uvtx][1][is_inter],
                        &self.prob.coef[b.uvtx][1][is_inter],
                        nnz_in,
                        uv_scan,
                        uv_nb,
                        &BAND_COUNTS[b.uvtx],
                        qmul[1],
                    );
                    let nz = u8::from(eob != 0);
                    self.above_uv_nnz_ctx[pl][uv_ac + x] = nz;
                    self.td.left_uv_nnz_ctx[pl][uv_lr + y] = nz;
                    total_coeff |= eob != 0;
                    self.td.eob_uv[pl][n] = eob as u16;
                    x += uv_step;
                    n += uv_step * uv_step;
                }
                y += uv_step;
            }
            splat_nnz(
                &mut self.above_uv_nnz_ctx[pl][uv_ac..uv_ac + uv_end_x],
                uv_step,
            );
            splat_nnz(
                &mut self.td.left_uv_nnz_ctx[pl][uv_lr..uv_lr + uv_end_y],
                uv_step,
            );
        }

        total_coeff
    }

    fn intra_recon(&mut self, hdr: &FrameHeader, cur: &mut Vp9RefFrame, b: &Vp9Block) {
        let row = self.td.row;
        let col = self.td.col;
        let y_stride = cur.y_stride;
        let uv_stride = cur.uv_stride;
        match &mut cur.planes {
            PlaneData::U8 { y, u, v } => {
                intra_recon_planes(
                    hdr,
                    b,
                    row,
                    col,
                    self.cols,
                    self.rows,
                    self.td.tile_col_start,
                    y,
                    u,
                    v,
                    y_stride,
                    uv_stride,
                    &self.intra_pred_u8,
                    &mut self.td.block_y,
                    &mut self.td.block_uv,
                    &self.td.eob_y,
                    &self.td.eob_uv,
                );
            }
            PlaneData::U16 { y, u, v } => {
                intra_recon_planes(
                    hdr,
                    b,
                    row,
                    col,
                    self.cols,
                    self.rows,
                    self.td.tile_col_start,
                    y,
                    u,
                    v,
                    y_stride,
                    uv_stride,
                    &self.intra_pred_u16,
                    &mut self.td.block_y,
                    &mut self.td.block_uv,
                    &self.td.eob_y,
                    &self.td.eob_uv,
                );
            }
        }
    }

    fn inter_recon(
        &mut self,
        hdr: &FrameHeader,
        cur: &mut Vp9RefFrame,
        b: &Vp9Block,
    ) -> Result<()> {
        if hdr.mvscale[b.ref_id[0] as usize][0] == REF_INVALID_SCALE
            || (b.comp && hdr.mvscale[b.ref_id[1] as usize][0] == REF_INVALID_SCALE)
        {
            return Err(Error::InvalidData(
                "VP9 reference frame has invalid scaling dimensions".into(),
            ));
        }

        let r0 = Arc::clone(
            self.refs[hdr.refidx[b.ref_id[0] as usize]]
                .as_ref()
                .unwrap(),
        );
        let r1 = if b.comp {
            Some(Arc::clone(
                self.refs[hdr.refidx[b.ref_id[1] as usize]]
                    .as_ref()
                    .unwrap(),
            ))
        } else {
            None
        };

        let row = self.td.row;
        let col = self.td.col;
        let y_stride = cur.y_stride;
        let uv_stride = cur.uv_stride;

        match (&mut cur.planes, &r0.planes) {
            (
                PlaneData::U8 { y, u, v },
                PlaneData::U8 {
                    y: r0y,
                    u: r0u,
                    v: r0v,
                },
            ) => {
                let r1_planes = r1.as_ref().map(|r| match &r.planes {
                    PlaneData::U8 { y, u, v } => (
                        y.as_slice(),
                        u.as_slice(),
                        v.as_slice(),
                        r.y_stride,
                        r.uv_stride,
                        r.width,
                        r.height,
                    ),
                    _ => unreachable!(),
                });
                inter_recon_planes(
                    hdr,
                    b,
                    row,
                    col,
                    self.cols,
                    self.rows,
                    y,
                    u,
                    v,
                    y_stride,
                    uv_stride,
                    (
                        r0y,
                        r0u,
                        r0v,
                        r0.y_stride,
                        r0.uv_stride,
                        r0.width,
                        r0.height,
                    ),
                    r1_planes,
                    &mut self.td.edge_emu_u8,
                    &mut self.td.block_y,
                    &mut self.td.block_uv,
                    &self.td.eob_y,
                    &self.td.eob_uv,
                );
            }
            (
                PlaneData::U16 { y, u, v },
                PlaneData::U16 {
                    y: r0y,
                    u: r0u,
                    v: r0v,
                },
            ) => {
                let r1_planes = r1.as_ref().map(|r| match &r.planes {
                    PlaneData::U16 { y, u, v } => (
                        y.as_slice(),
                        u.as_slice(),
                        v.as_slice(),
                        r.y_stride,
                        r.uv_stride,
                        r.width,
                        r.height,
                    ),
                    _ => unreachable!(),
                });
                inter_recon_planes(
                    hdr,
                    b,
                    row,
                    col,
                    self.cols,
                    self.rows,
                    y,
                    u,
                    v,
                    y_stride,
                    uv_stride,
                    (
                        r0y,
                        r0u,
                        r0v,
                        r0.y_stride,
                        r0.uv_stride,
                        r0.width,
                        r0.height,
                    ),
                    r1_planes,
                    &mut self.td.edge_emu_u16,
                    &mut self.td.block_y,
                    &mut self.td.block_uv,
                    &self.td.eob_y,
                    &self.td.eob_uv,
                );
            }
            _ => {
                return Err(Error::InvalidData(
                    "VP9 reference bit-depth mismatch".into(),
                ));
            }
        }

        Ok(())
    }

    fn loopfilter_sb(
        &self,
        hdr: &FrameHeader,
        cur: &mut Vp9RefFrame,
        sb_x: usize,
        row: usize,
        col: usize,
    ) {
        let lf = &self.lflvl[sb_x];
        let uv_mask_idx = usize::from(hdr.ss_h != 0 || hdr.ss_v != 0);
        let y_off = (row * 8) * cur.y_stride + (col * 8);
        let uv_off = ((row * 8) >> hdr.ss_v) * cur.uv_stride + ((col * 8) >> hdr.ss_h);
        let y_stride = cur.y_stride;
        let uv_stride = cur.uv_stride;

        match &mut cur.planes {
            PlaneData::U8 { y, u, v } => {
                filter_plane_cols(
                    &self.lim_lut,
                    &self.mblim_lut,
                    col,
                    0,
                    0,
                    &lf.level,
                    &lf.mask[0][0],
                    y,
                    y_off,
                    y_stride,
                    hdr.bpp,
                );
                filter_plane_rows(
                    &self.lim_lut,
                    &self.mblim_lut,
                    row,
                    0,
                    0,
                    &lf.level,
                    &lf.mask[0][1],
                    y,
                    y_off,
                    y_stride,
                    hdr.bpp,
                );
                for plane in [u, v] {
                    filter_plane_cols(
                        &self.lim_lut,
                        &self.mblim_lut,
                        col,
                        hdr.ss_h,
                        hdr.ss_v,
                        &lf.level,
                        &lf.mask[uv_mask_idx][0],
                        plane,
                        uv_off,
                        uv_stride,
                        hdr.bpp,
                    );
                    filter_plane_rows(
                        &self.lim_lut,
                        &self.mblim_lut,
                        row,
                        hdr.ss_h,
                        hdr.ss_v,
                        &lf.level,
                        &lf.mask[uv_mask_idx][1],
                        plane,
                        uv_off,
                        uv_stride,
                        hdr.bpp,
                    );
                }
            }
            PlaneData::U16 { y, u, v } => {
                filter_plane_cols(
                    &self.lim_lut,
                    &self.mblim_lut,
                    col,
                    0,
                    0,
                    &lf.level,
                    &lf.mask[0][0],
                    y,
                    y_off,
                    y_stride,
                    hdr.bpp,
                );
                filter_plane_rows(
                    &self.lim_lut,
                    &self.mblim_lut,
                    row,
                    0,
                    0,
                    &lf.level,
                    &lf.mask[0][1],
                    y,
                    y_off,
                    y_stride,
                    hdr.bpp,
                );
                for plane in [u, v] {
                    filter_plane_cols(
                        &self.lim_lut,
                        &self.mblim_lut,
                        col,
                        hdr.ss_h,
                        hdr.ss_v,
                        &lf.level,
                        &lf.mask[uv_mask_idx][0],
                        plane,
                        uv_off,
                        uv_stride,
                        hdr.bpp,
                    );
                    filter_plane_rows(
                        &self.lim_lut,
                        &self.mblim_lut,
                        row,
                        hdr.ss_h,
                        hdr.ss_v,
                        &lf.level,
                        &lf.mask[uv_mask_idx][1],
                        plane,
                        uv_off,
                        uv_stride,
                        hdr.bpp,
                    );
                }
            }
        }
    }
}

impl Decoder for Vp9Decoder {
    fn init(&mut self, _params: &CodecParameters) -> Result<()> {
        self.flush();
        Ok(())
    }

    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        let Some(pkt) = pkt else {
            self.draining = true;
            return Ok(());
        };
        if !self.pending.is_empty() {
            return Err(Error::Again);
        }
        self.decode_packet_bytes(&pkt.data, pkt.pts, pkt.duration)
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.pending.pop_front() {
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
// Free Helper Functions
// ============================================================================

enum HeaderResult {
    ShowExisting(usize),
    Frame(FrameHeader),
}

struct ColorDetails {
    bpp: u8,
    bpp_index: usize,
    ss_h: usize,
    ss_v: usize,
    pix_fmt: PixelFormat,
    colorspace: ColorSpace,
    color_range: ColorRange,
}

fn read_colorspace_details(gb: &mut BitReader<'_>, profile: u8) -> Result<ColorDetails> {
    const CSP_TAB: [ColorSpace; 8] = [
        ColorSpace::Unspecified,
        ColorSpace::Bt470bg,
        ColorSpace::Bt709,
        ColorSpace::Smpte170m,
        ColorSpace::Smpte240m,
        ColorSpace::Bt2020Ncl,
        ColorSpace::Unspecified,
        ColorSpace::Rgb,
    ];
    let bits = if profile <= 1 {
        0usize
    } else {
        1 + gb.get_bit()? as usize
    };
    let bpp = (8 + bits * 2) as u8;
    let colorspace = CSP_TAB[gb.get_bits(3)? as usize];

    if colorspace == ColorSpace::Rgb {
        if (profile & 1) == 0 {
            return Err(Error::InvalidData(format!(
                "VP9 RGB not supported in profile {profile}"
            )));
        }
        if gb.get_bit()? != 0 {
            return Err(Error::InvalidData("VP9 RGB reserved bit set".into()));
        }
        let pix_fmt = match bits {
            0 => PixelFormat::Gbrp,
            _ => {
                return Err(Error::Unsupported(format!(
                    "VP9 {bpp}-bit GBRP pixel format not yet supported"
                )));
            }
        };
        Ok(ColorDetails {
            bpp,
            bpp_index: bits,
            ss_h: 0,
            ss_v: 0,
            pix_fmt,
            colorspace,
            color_range: ColorRange::Jpeg,
        })
    } else {
        let color_range = if gb.get_bit()? != 0 {
            ColorRange::Jpeg
        } else {
            ColorRange::Mpeg
        };
        let (ss_h, ss_v) = if (profile & 1) != 0 {
            let sh = gb.get_bit()? as usize;
            let sv = gb.get_bit()? as usize;
            if sh == 1 && sv == 1 {
                return Err(Error::InvalidData(format!(
                    "VP9 4:2:0 not allowed in profile {profile}"
                )));
            }
            if gb.get_bit()? != 0 {
                return Err(Error::InvalidData(
                    "VP9 color details reserved bit set".into(),
                ));
            }
            (sh, sv)
        } else {
            (1, 1)
        };
        let pix_fmt = match (bits, ss_h, ss_v) {
            (0, 1, 1) => PixelFormat::Yuv420p,
            (0, 1, 0) => PixelFormat::Yuv422p,
            (0, 0, 0) => PixelFormat::Yuv444p,
            (1, 1, 1) => PixelFormat::Yuv420p10le,
            (1, 1, 0) => PixelFormat::Yuv422p10le,
            (1, 0, 0) => PixelFormat::Yuv444p10le,
            _ => {
                return Err(Error::Unsupported(format!(
                    "VP9 {bpp}-bit subsampling ({ss_h}, {ss_v}) not supported"
                )));
            }
        };
        Ok(ColorDetails {
            bpp,
            bpp_index: bits,
            ss_h,
            ss_v,
            pix_fmt,
            colorspace,
            color_range,
        })
    }
}

#[inline]
fn tile_offset(idx: usize, log2_n: usize, n: usize) -> (usize, usize) {
    let sb_start = (idx * n) >> log2_n;
    let sb_end = ((idx + 1) * n) >> log2_n;
    (sb_start.min(n) << 3, sb_end.min(n) << 3)
}

#[inline]
fn merge_nnz(slice: &mut [u8], step: usize) {
    if step <= 1 {
        return;
    }
    let mut i = 0;
    while i < slice.len() {
        let end = (i + step).min(slice.len());
        let any = slice[i..end].iter().any(|&v| v != 0);
        slice[i] = u8::from(any);
        i += step;
    }
}

#[inline]
fn splat_nnz(slice: &mut [u8], step: usize) {
    if step <= 1 {
        return;
    }
    let mut i = 0;
    while i < slice.len() {
        let end = (i + step).min(slice.len());
        let v = slice[i];
        slice[i..end].fill(v);
        i += step;
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_coeffs_block(
    c: &mut VpxRangeCoder<'_>,
    coef: &mut [i32],
    n_coeffs: usize,
    is_tx32: bool,
    bpp: u8,
    cnt: &mut [[[u32; 3]; 6]; 6],
    eob_cnt: &mut [[[u32; 2]; 6]; 6],
    p: &[[[u8; 11]; 6]; 6],
    mut nnz: usize,
    scan: &[u16],
    nb: &[[u16; 2]],
    band_counts: &[usize; 6],
    qmul: [i16; 2],
) -> usize {
    let mut i = 0usize;
    let mut band = 0usize;
    let mut band_left = band_counts[0];
    let mut cache = [0u8; 1024];

    loop {
        let tp = &p[band][nnz];
        let not_eob = c.get_prob(tp[0]);
        eob_cnt[band][nnz][usize::from(not_eob)] += 1;
        if !not_eob {
            return i;
        }

        // Loop over zero tokens (skipping EOB check after each zero token).
        while !c.get_prob(p[band][nnz][1]) {
            cnt[band][nnz][0] += 1;
            band_left -= 1;
            if band_left == 0 && band + 1 < 6 {
                band += 1;
                band_left = band_counts[band];
            }
            cache[scan[i] as usize] = 0;
            nnz = ((1 + cache[nb[i][0] as usize] + cache[nb[i][1] as usize]) >> 1) as usize;
            i += 1;
            if i == n_coeffs {
                return i;
            }
        }

        let tp = &p[band][nnz];
        let rc = scan[i] as usize;
        let val: i32 = if !c.get_prob(tp[2]) {
            cnt[band][nnz][1] += 1;
            cache[rc] = 1;
            1
        } else {
            cnt[band][nnz][2] += 1;
            if !c.get_prob(tp[3]) {
                if !c.get_prob(tp[4]) {
                    cache[rc] = 2;
                    2
                } else {
                    cache[rc] = 3;
                    3 + c.get_prob(tp[5]) as i32
                }
            } else if !c.get_prob(tp[6]) {
                cache[rc] = 4;
                if !c.get_prob(tp[7]) {
                    5 + c.get_prob(159) as i32
                } else {
                    7 + ((c.get_prob(165) as i32) << 1) + c.get_prob(145) as i32
                }
            } else {
                cache[rc] = 5;
                if !c.get_prob(tp[8]) {
                    if !c.get_prob(tp[9]) {
                        11 + ((c.get_prob(173) as i32) << 2)
                            + ((c.get_prob(148) as i32) << 1)
                            + c.get_prob(140) as i32
                    } else {
                        19 + ((c.get_prob(176) as i32) << 3)
                            + ((c.get_prob(155) as i32) << 2)
                            + ((c.get_prob(140) as i32) << 1)
                            + c.get_prob(135) as i32
                    }
                } else if !c.get_prob(tp[10]) {
                    35 + ((c.get_prob(180) as i32) << 4)
                        + ((c.get_prob(157) as i32) << 3)
                        + ((c.get_prob(141) as i32) << 2)
                        + ((c.get_prob(134) as i32) << 1)
                        + c.get_prob(130) as i32
                } else {
                    let mut v = 67i32;
                    if bpp > 8 {
                        if bpp == 12 {
                            v += (c.get_prob(255) as i32) << 17;
                            v += (c.get_prob(255) as i32) << 16;
                        }
                        v += (c.get_prob(255) as i32) << 15;
                        v += (c.get_prob(255) as i32) << 14;
                    }
                    const CAT6_PROBS: [u8; 14] = [
                        254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129,
                    ];
                    for (bit_idx, &prob) in CAT6_PROBS.iter().enumerate() {
                        v += (c.get_prob(prob) as i32) << (13 - bit_idx);
                    }
                    v
                }
            }
        };

        band_left -= 1;
        if band_left == 0 && band + 1 < 6 {
            band += 1;
            band_left = band_counts[band];
        }

        let signed = if c.get_bit() { -val } else { val };
        let dq = signed * (qmul[usize::from(i != 0)] as i32);
        let stored = if is_tx32 { dq / 2 } else { dq };
        coef[rc] = if bpp <= 8 {
            (stored as i16) as i32
        } else {
            stored
        };

        nnz = ((1 + cache[nb[i][0] as usize] + cache[nb[i][1] as usize]) >> 1) as usize;
        i += 1;
        if i == n_coeffs {
            return i;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_intra_mode_and_edges<P: Vp9Pixel>(
    raw_mode: u8,
    plane: &[P],
    dst_off: usize,
    stride: usize,
    intra_pred_row: &[P],
    col: usize,
    x: usize,
    w: usize,
    row: usize,
    y: usize,
    cols: usize,
    rows: usize,
    tile_col_start: usize,
    tx: usize,
    ss_h: usize,
    ss_v: usize,
    bpp: u8,
    a_buf: &mut [P; 96],
    l_buf: &mut [P; 64],
) -> u8 {
    const MODE_CONV: [[[u8; 2]; 2]; 10] = [
        [[DC_127_PRED, VERT_PRED], [DC_127_PRED, VERT_PRED]],
        [[DC_129_PRED, DC_129_PRED], [HOR_PRED, HOR_PRED]],
        [[DC_128_PRED, TOP_DC_PRED], [LEFT_DC_PRED, DC_PRED]],
        [
            [DC_127_PRED, DIAG_DOWN_LEFT_PRED],
            [DC_127_PRED, DIAG_DOWN_LEFT_PRED],
        ],
        [
            [DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_RIGHT_PRED],
            [DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_RIGHT_PRED],
        ],
        [
            [VERT_RIGHT_PRED, VERT_RIGHT_PRED],
            [VERT_RIGHT_PRED, VERT_RIGHT_PRED],
        ],
        [
            [HOR_DOWN_PRED, HOR_DOWN_PRED],
            [HOR_DOWN_PRED, HOR_DOWN_PRED],
        ],
        [[DC_127_PRED, VERT_LEFT_PRED], [DC_127_PRED, VERT_LEFT_PRED]],
        [[DC_129_PRED, DC_129_PRED], [HOR_UP_PRED, HOR_UP_PRED]],
        [[DC_129_PRED, VERT_PRED], [HOR_PRED, TM_VP8_PRED]],
    ];

    let have_top = row > 0 || y > 0;
    let have_left = col > tile_col_start || x > 0;
    let have_right = x < w - 1;
    let mode = MODE_CONV[raw_mode as usize][usize::from(have_left)][usize::from(have_top)];

    let (needs_left, needs_top, needs_tl, needs_tr, invert_left) = match mode {
        VERT_PRED | TOP_DC_PRED => (false, true, false, false, false),
        HOR_PRED | LEFT_DC_PRED => (true, false, false, false, false),
        DC_PRED => (true, true, false, false, false),
        DIAG_DOWN_LEFT_PRED | VERT_LEFT_PRED => (false, true, false, true, false),
        DIAG_DOWN_RIGHT_PRED | VERT_RIGHT_PRED | HOR_DOWN_PRED | TM_VP8_PRED => {
            (true, true, true, false, false)
        }
        HOR_UP_PRED => (true, false, false, false, true),
        _ => (false, false, false, false, false),
    };

    let n_px_need = 4usize << tx;
    let top_off = 32usize;

    if needs_top {
        let n_px_have = (((cols - col) << (1 - ss_h)) - x) * 4;
        let use_backup = (row & 7) == 0 && y == 0;
        let backup_x = col * (8 >> ss_h) + x * 4;

        if have_top {
            let copy_len = n_px_need.min(n_px_have);
            if use_backup {
                a_buf[top_off..top_off + copy_len]
                    .copy_from_slice(&intra_pred_row[backup_x..backup_x + copy_len]);
            } else {
                let s = dst_off - stride;
                a_buf[top_off..top_off + copy_len].copy_from_slice(&plane[s..s + copy_len]);
            }
            if copy_len < n_px_need {
                let last = a_buf[top_off + copy_len - 1];
                a_buf[top_off + copy_len..top_off + n_px_need].fill(last);
            }
        } else {
            let v = P::from_i32_clip((128 << (bpp - 8)) - 1, bpp);
            a_buf[top_off..top_off + n_px_need].fill(v);
        }

        if needs_tl {
            if have_left && have_top {
                a_buf[top_off - 1] = if use_backup {
                    intra_pred_row[backup_x - 1]
                } else {
                    plane[dst_off - stride - 1]
                };
            } else {
                let delta = if have_top { 1 } else { -1 };
                a_buf[top_off - 1] = P::from_i32_clip((128 << (bpp - 8)) + delta, bpp);
            }
        }

        if tx == TX_4X4 && needs_tr {
            if have_top && have_right && n_px_need + 4 <= n_px_have {
                if use_backup {
                    a_buf[top_off + 4..top_off + 8]
                        .copy_from_slice(&intra_pred_row[backup_x + 4..backup_x + 8]);
                } else {
                    let s = dst_off - stride + 4;
                    a_buf[top_off + 4..top_off + 8].copy_from_slice(&plane[s..s + 4]);
                }
            } else {
                let last = a_buf[top_off + 3];
                a_buf[top_off + 4..top_off + 8].fill(last);
            }
        }
    }

    if needs_left {
        if have_left {
            let n_px_have = (((rows - row) << (1 - ss_v)) - y) * 4;
            let copy_len = n_px_need.min(n_px_have);
            if invert_left {
                for i in 0..copy_len {
                    l_buf[i] = plane[dst_off + i * stride - 1];
                }
                if copy_len < n_px_need {
                    let last = l_buf[copy_len - 1];
                    l_buf[copy_len..n_px_need].fill(last);
                }
            } else {
                for i in 0..copy_len {
                    l_buf[n_px_need - 1 - i] = plane[dst_off + i * stride - 1];
                }
                if copy_len < n_px_need {
                    let last = l_buf[n_px_need - copy_len];
                    l_buf[..n_px_need - copy_len].fill(last);
                }
            }
        } else {
            let v = P::from_i32_clip((128 << (bpp - 8)) + 1, bpp);
            l_buf[..n_px_need].fill(v);
        }
    }

    mode
}

#[allow(clippy::too_many_arguments)]
fn intra_recon_planes<P: Vp9Pixel>(
    hdr: &FrameHeader,
    b: &Vp9Block,
    row: usize,
    col: usize,
    cols: usize,
    rows: usize,
    tile_col_start: usize,
    y_plane: &mut [P],
    u_plane: &mut [P],
    v_plane: &mut [P],
    y_stride: usize,
    uv_stride: usize,
    intra_pred_rows: &[Vec<P>; 3],
    block_y: &mut [i32],
    block_uv: &mut [Vec<i32>; 2],
    eob_y: &[u16; 256],
    eob_uv: &[[u16; 256]; 2],
) {
    let w4 = VP9_BWH_TAB[1][b.bs][0] << 1;
    let h4 = VP9_BWH_TAB[1][b.bs][1] << 1;
    let end_x = (2 * (cols - col)).min(w4);
    let end_y = (2 * (rows - row)).min(h4);
    let step1d = 1usize << b.tx;
    let step = 1usize << (b.tx * 2);
    let tx_id = 4 * usize::from(hdr.lossless) + b.tx;

    let mut a_buf = [P::default(); 96];
    let mut l_buf = [P::default(); 64];

    // Y plane
    let y_base = (row * 8) * y_stride + (col * 8);
    let mut n = 0usize;
    let mut y = 0;
    while y < end_y {
        let mut x = 0;
        while x < end_x {
            let sub = if b.bs > BS_8X8 && b.tx == TX_4X4 {
                y * 2 + x
            } else {
                0
            };
            let raw_mode = b.mode[sub];
            let txtp = VP9_INTRA_TXFM_TYPE[raw_mode as usize];
            let dst_off = y_base + y * 4 * y_stride + x * 4;
            let mode = check_intra_mode_and_edges(
                raw_mode,
                y_plane,
                dst_off,
                y_stride,
                &intra_pred_rows[0],
                col,
                x,
                w4,
                row,
                y,
                cols,
                rows,
                tile_col_start,
                b.tx,
                0,
                0,
                hdr.bpp,
                &mut a_buf,
                &mut l_buf,
            );
            vp9_intra_pred(
                b.tx, mode, y_plane, dst_off, y_stride, &l_buf, &a_buf, 32, hdr.bpp,
            );
            let eob = if b.skip { 0 } else { eob_y[n] as usize };
            if eob > 0 {
                vp9_itxfm_add(
                    tx_id,
                    txtp,
                    y_plane,
                    dst_off,
                    y_stride,
                    &mut block_y[16 * n..],
                    eob,
                    hdr.bpp,
                );
            }
            x += step1d;
            n += step;
        }
        y += step1d;
    }

    // U & V planes
    let uv_w4 = w4 >> hdr.ss_h;
    let uv_end_x = end_x >> hdr.ss_h;
    let uv_end_y = end_y >> hdr.ss_v;
    let uv_step1d = 1usize << b.uvtx;
    let uv_step = 1usize << (b.uvtx * 2);
    let uv_tx_id = 4 * usize::from(hdr.lossless) + b.uvtx;
    let uv_base = ((row * 8) >> hdr.ss_v) * uv_stride + ((col * 8) >> hdr.ss_h);

    for (pl, plane) in [u_plane, v_plane].into_iter().enumerate() {
        let mut n = 0usize;
        let mut y = 0;
        while y < uv_end_y {
            let mut x = 0;
            while x < uv_end_x {
                let dst_off = uv_base + y * 4 * uv_stride + x * 4;
                let mode = check_intra_mode_and_edges(
                    b.uvmode,
                    plane,
                    dst_off,
                    uv_stride,
                    &intra_pred_rows[1 + pl],
                    col,
                    x,
                    uv_w4,
                    row,
                    y,
                    cols,
                    rows,
                    tile_col_start,
                    b.uvtx,
                    hdr.ss_h,
                    hdr.ss_v,
                    hdr.bpp,
                    &mut a_buf,
                    &mut l_buf,
                );
                vp9_intra_pred(
                    b.uvtx, mode, plane, dst_off, uv_stride, &l_buf, &a_buf, 32, hdr.bpp,
                );
                let eob = if b.skip { 0 } else { eob_uv[pl][n] as usize };
                if eob > 0 {
                    vp9_itxfm_add(
                        uv_tx_id,
                        DCT_DCT,
                        plane,
                        dst_off,
                        uv_stride,
                        &mut block_uv[pl][16 * n..],
                        eob,
                        hdr.bpp,
                    );
                }
                x += uv_step1d;
                n += uv_step;
            }
            y += uv_step1d;
        }
    }
}

#[inline(always)]
fn rounded_div(a: i32, b: i32) -> i32 {
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

#[inline(always)]
fn mv_avg2(a: Vp9Mv, b: Vp9Mv) -> Vp9Mv {
    Vp9Mv {
        x: rounded_div(a.x as i32 + b.x as i32, 2) as i16,
        y: rounded_div(a.y as i32 + b.y as i32, 2) as i16,
    }
}

#[inline(always)]
fn mv_avg4(a: Vp9Mv, b: Vp9Mv, c: Vp9Mv, d: Vp9Mv) -> Vp9Mv {
    Vp9Mv {
        x: rounded_div(a.x as i32 + b.x as i32 + c.x as i32 + d.x as i32, 4) as i16,
        y: rounded_div(a.y as i32 + b.y as i32 + c.y as i32 + d.y as i32, 4) as i16,
    }
}

#[allow(clippy::too_many_arguments)]
fn mc_luma_one<P: Vp9Pixel>(
    hdr: &FrameHeader,
    dst: &mut [P],
    dst_off: usize,
    dst_stride: usize,
    src: &[P],
    src_stride: usize,
    ref_w: usize,
    ref_h: usize,
    y_pos: i32,
    x_pos: i32,
    mv: Vp9Mv,
    px: i32,
    py: i32,
    pw: i32,
    ph: i32,
    bw: usize,
    bh: usize,
    cols: usize,
    rows: usize,
    filter: usize,
    avg: bool,
    ref_slot: usize,
    emu: &mut [P],
) {
    let scale = hdr.mvscale[ref_slot];
    let step = hdr.mvstep[ref_slot];
    if scale[0] == 0 {
        let sx = x_pos + ((mv.x as i32) >> 3);
        let sy = y_pos + ((mv.y as i32) >> 3);
        let mx = (mv.x as usize) & 7;
        let my = (mv.y as usize) & 7;
        let has_x = usize::from(mx != 0);
        let has_y = usize::from(my != 0);
        let needs_emu = sx < (has_x * 3) as i32
            || sy < (has_y * 3) as i32
            || sx + (has_x * 4) as i32 > ref_w as i32 - bw as i32
            || sy + (has_y * 4) as i32 > ref_h as i32 - bh as i32;
        if needs_emu {
            const EMU_STRIDE: usize = 80;
            emulated_edge_mc(
                emu,
                EMU_STRIDE,
                src,
                src_stride,
                bw + has_x * 7,
                bh + has_y * 7,
                sx - (has_x * 3) as i32,
                sy - (has_y * 3) as i32,
                ref_w,
                ref_h,
            );
            let off = has_y * 3 * EMU_STRIDE + has_x * 3;
            vp9_mc(
                dst,
                dst_off,
                dst_stride,
                emu,
                off,
                EMU_STRIDE,
                bw,
                bh,
                mx << 1,
                my << 1,
                filter,
                avg,
                hdr.bpp,
            );
        } else {
            let off = (sy as usize) * src_stride + (sx as usize);
            vp9_mc(
                dst,
                dst_off,
                dst_stride,
                src,
                off,
                src_stride,
                bw,
                bh,
                mx << 1,
                my << 1,
                filter,
                avg,
                hdr.bpp,
            );
        }
    } else {
        let scale_mv = |n: i64, dim: usize| -> i32 { ((n * scale[dim] as i64) >> 14) as i32 };
        let mvx = (mv.x as i32).clamp(
            -(x_pos + pw - px + 4) * 8,
            (cols as i32 * 8 - x_pos + px + 3) * 8,
        );
        let mvy = (mv.y as i32).clamp(
            -(y_pos + ph - py + 4) * 8,
            (rows as i32 * 8 - y_pos + py + 3) * 8,
        );
        let mx_full = scale_mv((mvx as i64) * 2, 0) + scale_mv((x_pos as i64) * 16, 0);
        let my_full = scale_mv((mvy as i64) * 2, 1) + scale_mv((y_pos as i64) * 16, 1);
        let sx = mx_full >> 4;
        let sy = my_full >> 4;
        let mx = (mx_full & 15) as usize;
        let my = (my_full & 15) as usize;
        let refbw_m1 = ((bw - 1) * step[0] as usize + mx) >> 4;
        let refbh_m1 = ((bh - 1) * step[1] as usize + my) >> 4;
        if sx < 3
            || sy < 3
            || sx + 4 >= ref_w as i32 - refbw_m1 as i32
            || sy + 4 >= ref_h as i32 - refbh_m1 as i32
        {
            const EMU_STRIDE: usize = 144;
            emulated_edge_mc(
                emu,
                EMU_STRIDE,
                src,
                src_stride,
                refbw_m1 + 8,
                refbh_m1 + 8,
                sx - 3,
                sy - 3,
                ref_w,
                ref_h,
            );
            vp9_scaled_mc(
                dst,
                dst_off,
                dst_stride,
                emu,
                3 * EMU_STRIDE + 3,
                EMU_STRIDE,
                bw,
                bh,
                mx,
                my,
                step[0] as usize,
                step[1] as usize,
                filter,
                avg,
                hdr.bpp,
            );
        } else {
            let off = (sy as usize) * src_stride + (sx as usize);
            vp9_scaled_mc(
                dst,
                dst_off,
                dst_stride,
                src,
                off,
                src_stride,
                bw,
                bh,
                mx,
                my,
                step[0] as usize,
                step[1] as usize,
                filter,
                avg,
                hdr.bpp,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mc_chroma_one<P: Vp9Pixel>(
    hdr: &FrameHeader,
    dst_u: &mut [P],
    dst_v: &mut [P],
    dst_off: usize,
    dst_stride: usize,
    src_u: &[P],
    src_v: &[P],
    src_stride: usize,
    ref_w: usize,
    ref_h: usize,
    y_pos: i32,
    x_pos: i32,
    mv: Vp9Mv,
    px: i32,
    py: i32,
    pw: i32,
    ph: i32,
    bw: usize,
    bh: usize,
    cols: usize,
    rows: usize,
    filter: usize,
    avg: bool,
    ref_slot: usize,
    emu: &mut [P],
) {
    let scale = hdr.mvscale[ref_slot];
    let step = hdr.mvstep[ref_slot];
    if scale[0] == 0 {
        let mx_raw = (mv.x as i32) * (1 << (1 - hdr.ss_h));
        let my_raw = (mv.y as i32) * (1 << (1 - hdr.ss_v));
        let sx = x_pos + (mx_raw >> 4);
        let sy = y_pos + (my_raw >> 4);
        let mx = (mx_raw & 15) as usize;
        let my = (my_raw & 15) as usize;
        let has_x = usize::from(mx != 0);
        let has_y = usize::from(my != 0);
        let needs_emu = sx < (has_x * 3) as i32
            || sy < (has_y * 3) as i32
            || sx + (has_x * 4) as i32 > ref_w as i32 - bw as i32
            || sy + (has_y * 4) as i32 > ref_h as i32 - bh as i32;
        if needs_emu {
            const EMU_STRIDE: usize = 80;
            let off = has_y * 3 * EMU_STRIDE + has_x * 3;
            for (dst_p, src_p) in [(dst_u, src_u), (dst_v, src_v)] {
                emulated_edge_mc(
                    emu,
                    EMU_STRIDE,
                    src_p,
                    src_stride,
                    bw + has_x * 7,
                    bh + has_y * 7,
                    sx - (has_x * 3) as i32,
                    sy - (has_y * 3) as i32,
                    ref_w,
                    ref_h,
                );
                vp9_mc(
                    dst_p, dst_off, dst_stride, emu, off, EMU_STRIDE, bw, bh, mx, my, filter, avg,
                    hdr.bpp,
                );
            }
        } else {
            let off = (sy as usize) * src_stride + (sx as usize);
            vp9_mc(
                dst_u, dst_off, dst_stride, src_u, off, src_stride, bw, bh, mx, my, filter, avg,
                hdr.bpp,
            );
            vp9_mc(
                dst_v, dst_off, dst_stride, src_v, off, src_stride, bw, bh, mx, my, filter, avg,
                hdr.bpp,
            );
        }
    } else {
        let scale_mv = |n: i64, dim: usize| -> i32 { ((n * scale[dim] as i64) >> 14) as i32 };
        let mx_full = if hdr.ss_h != 0 {
            let mvx = (mv.x as i32).clamp(
                -(x_pos + pw - px + 4) * 16,
                (cols as i32 * 4 - x_pos + px + 3) * 16,
            );
            scale_mv(mvx as i64, 0)
                + (scale_mv((x_pos as i64) * 16, 0) & !15)
                + (scale_mv((x_pos as i64) * 32, 0) & 15)
        } else {
            let mvx = (mv.x as i32).clamp(
                -(x_pos + pw - px + 4) * 8,
                (cols as i32 * 8 - x_pos + px + 3) * 8,
            );
            scale_mv((mvx as i64) * 2, 0) + scale_mv((x_pos as i64) * 16, 0)
        };
        let my_full = if hdr.ss_v != 0 {
            let mvy = (mv.y as i32).clamp(
                -(y_pos + ph - py + 4) * 16,
                (rows as i32 * 4 - y_pos + py + 3) * 16,
            );
            scale_mv(mvy as i64, 1)
                + (scale_mv((y_pos as i64) * 16, 1) & !15)
                + (scale_mv((y_pos as i64) * 32, 1) & 15)
        } else {
            let mvy = (mv.y as i32).clamp(
                -(y_pos + ph - py + 4) * 8,
                (rows as i32 * 8 - y_pos + py + 3) * 8,
            );
            scale_mv((mvy as i64) * 2, 1) + scale_mv((y_pos as i64) * 16, 1)
        };
        let sx = mx_full >> 4;
        let sy = my_full >> 4;
        let mx = (mx_full & 15) as usize;
        let my = (my_full & 15) as usize;
        let refbw_m1 = ((bw - 1) * step[0] as usize + mx) >> 4;
        let refbh_m1 = ((bh - 1) * step[1] as usize + my) >> 4;
        if sx < 3
            || sy < 3
            || sx + 4 >= ref_w as i32 - refbw_m1 as i32
            || sy + 4 >= ref_h as i32 - refbh_m1 as i32
        {
            const EMU_STRIDE: usize = 144;
            for (dst_p, src_p) in [(dst_u, src_u), (dst_v, src_v)] {
                emulated_edge_mc(
                    emu,
                    EMU_STRIDE,
                    src_p,
                    src_stride,
                    refbw_m1 + 8,
                    refbh_m1 + 8,
                    sx - 3,
                    sy - 3,
                    ref_w,
                    ref_h,
                );
                vp9_scaled_mc(
                    dst_p,
                    dst_off,
                    dst_stride,
                    emu,
                    3 * EMU_STRIDE + 3,
                    EMU_STRIDE,
                    bw,
                    bh,
                    mx,
                    my,
                    step[0] as usize,
                    step[1] as usize,
                    filter,
                    avg,
                    hdr.bpp,
                );
            }
        } else {
            let off = (sy as usize) * src_stride + (sx as usize);
            vp9_scaled_mc(
                dst_u,
                dst_off,
                dst_stride,
                src_u,
                off,
                src_stride,
                bw,
                bh,
                mx,
                my,
                step[0] as usize,
                step[1] as usize,
                filter,
                avg,
                hdr.bpp,
            );
            vp9_scaled_mc(
                dst_v,
                dst_off,
                dst_stride,
                src_v,
                off,
                src_stride,
                bw,
                bh,
                mx,
                my,
                step[0] as usize,
                step[1] as usize,
                filter,
                avg,
                hdr.bpp,
            );
        }
    }
}

type RefPlaneView<'a, P> = (&'a [P], &'a [P], &'a [P], usize, usize, usize, usize);

#[allow(clippy::too_many_arguments)]
fn inter_recon_planes<P: Vp9Pixel>(
    hdr: &FrameHeader,
    b: &Vp9Block,
    row: usize,
    col: usize,
    cols: usize,
    rows: usize,
    y_plane: &mut [P],
    u_plane: &mut [P],
    v_plane: &mut [P],
    y_stride: usize,
    uv_stride: usize,
    r0: RefPlaneView<'_, P>,
    r1: Option<RefPlaneView<'_, P>>,
    emu: &mut [P],
    block_y: &mut [i32],
    block_uv: &mut [Vec<i32>; 2],
    eob_y: &[u16; 256],
    eob_uv: &[[u16; 256]; 2],
) {
    let y_base = (row * 8) * y_stride + (col * 8);
    let uv_base = ((row * 8) >> hdr.ss_v) * uv_stride + ((col * 8) >> hdr.ss_h);
    let is_scaled = hdr.mvscale[b.ref_id[0] as usize][0] != 0
        || (b.comp && hdr.mvscale[b.ref_id[1] as usize][0] != 0);

    let passes: [(RefPlaneView<'_, P>, usize, bool); 2] =
        [(r0, 0, false), (r1.unwrap_or(r0), 1, true)];
    let n_pass = if b.comp { 2 } else { 1 };

    for &(rf, ri, avg) in &passes[..n_pass] {
        let (ry, ru, rv, rys, ruvs, rw, rh) = rf;
        let ref_slot = b.ref_id[ri] as usize;
        let cw = (rw + hdr.ss_h) >> hdr.ss_h;
        let ch = (rh + hdr.ss_v) >> hdr.ss_v;

        if b.bs > BS_8X8 {
            if !is_scaled && b.bs == BS_8X4 {
                mc_luma_one(
                    hdr,
                    y_plane,
                    y_base,
                    y_stride,
                    ry,
                    rys,
                    rw,
                    rh,
                    (row * 8) as i32,
                    (col * 8) as i32,
                    b.mv[0][ri],
                    0,
                    0,
                    8,
                    4,
                    8,
                    4,
                    cols,
                    rows,
                    b.filter,
                    avg,
                    ref_slot,
                    emu,
                );
                mc_luma_one(
                    hdr,
                    y_plane,
                    y_base + 4 * y_stride,
                    y_stride,
                    ry,
                    rys,
                    rw,
                    rh,
                    (row * 8 + 4) as i32,
                    (col * 8) as i32,
                    b.mv[2][ri],
                    0,
                    0,
                    8,
                    4,
                    8,
                    4,
                    cols,
                    rows,
                    b.filter,
                    avg,
                    ref_slot,
                    emu,
                );
                if hdr.ss_v != 0 {
                    let uvmv = mv_avg2(b.mv[0][ri], b.mv[2][ri]);
                    mc_chroma_one(
                        hdr,
                        u_plane,
                        v_plane,
                        uv_base,
                        uv_stride,
                        ru,
                        rv,
                        ruvs,
                        cw,
                        ch,
                        (row * 4) as i32,
                        (col << (3 - hdr.ss_h)) as i32,
                        uvmv,
                        0,
                        0,
                        8 >> hdr.ss_h,
                        4,
                        8 >> hdr.ss_h,
                        4,
                        cols,
                        rows,
                        b.filter,
                        avg,
                        ref_slot,
                        emu,
                    );
                } else {
                    mc_chroma_one(
                        hdr,
                        u_plane,
                        v_plane,
                        uv_base,
                        uv_stride,
                        ru,
                        rv,
                        ruvs,
                        cw,
                        ch,
                        (row * 8) as i32,
                        (col << (3 - hdr.ss_h)) as i32,
                        b.mv[0][ri],
                        0,
                        0,
                        8 >> hdr.ss_h,
                        4,
                        8 >> hdr.ss_h,
                        4,
                        cols,
                        rows,
                        b.filter,
                        avg,
                        ref_slot,
                        emu,
                    );
                    let uvmv = if hdr.ss_h == 0 {
                        b.mv[2][ri]
                    } else {
                        mv_avg2(b.mv[0][ri], b.mv[2][ri])
                    };
                    mc_chroma_one(
                        hdr,
                        u_plane,
                        v_plane,
                        uv_base + 4 * uv_stride,
                        uv_stride,
                        ru,
                        rv,
                        ruvs,
                        cw,
                        ch,
                        (row * 8 + 4) as i32,
                        (col << (3 - hdr.ss_h)) as i32,
                        uvmv,
                        0,
                        0,
                        8 >> hdr.ss_h,
                        4,
                        8 >> hdr.ss_h,
                        4,
                        cols,
                        rows,
                        b.filter,
                        avg,
                        ref_slot,
                        emu,
                    );
                }
            } else if !is_scaled && b.bs == BS_4X8 {
                mc_luma_one(
                    hdr,
                    y_plane,
                    y_base,
                    y_stride,
                    ry,
                    rys,
                    rw,
                    rh,
                    (row * 8) as i32,
                    (col * 8) as i32,
                    b.mv[0][ri],
                    0,
                    0,
                    4,
                    8,
                    4,
                    8,
                    cols,
                    rows,
                    b.filter,
                    avg,
                    ref_slot,
                    emu,
                );
                mc_luma_one(
                    hdr,
                    y_plane,
                    y_base + 4,
                    y_stride,
                    ry,
                    rys,
                    rw,
                    rh,
                    (row * 8) as i32,
                    (col * 8 + 4) as i32,
                    b.mv[1][ri],
                    0,
                    0,
                    4,
                    8,
                    4,
                    8,
                    cols,
                    rows,
                    b.filter,
                    avg,
                    ref_slot,
                    emu,
                );
                if hdr.ss_h != 0 {
                    let uvmv = mv_avg2(b.mv[0][ri], b.mv[1][ri]);
                    mc_chroma_one(
                        hdr,
                        u_plane,
                        v_plane,
                        uv_base,
                        uv_stride,
                        ru,
                        rv,
                        ruvs,
                        cw,
                        ch,
                        (row << (3 - hdr.ss_v)) as i32,
                        (col * 4) as i32,
                        uvmv,
                        0,
                        0,
                        4,
                        8 >> hdr.ss_v,
                        4,
                        8 >> hdr.ss_v,
                        cols,
                        rows,
                        b.filter,
                        avg,
                        ref_slot,
                        emu,
                    );
                } else {
                    mc_chroma_one(
                        hdr,
                        u_plane,
                        v_plane,
                        uv_base,
                        uv_stride,
                        ru,
                        rv,
                        ruvs,
                        cw,
                        ch,
                        (row << (3 - hdr.ss_v)) as i32,
                        (col * 8) as i32,
                        b.mv[0][ri],
                        0,
                        0,
                        4,
                        8 >> hdr.ss_v,
                        4,
                        8 >> hdr.ss_v,
                        cols,
                        rows,
                        b.filter,
                        avg,
                        ref_slot,
                        emu,
                    );
                    mc_chroma_one(
                        hdr,
                        u_plane,
                        v_plane,
                        uv_base + 4,
                        uv_stride,
                        ru,
                        rv,
                        ruvs,
                        cw,
                        ch,
                        (row << (3 - hdr.ss_v)) as i32,
                        (col * 8 + 4) as i32,
                        b.mv[1][ri],
                        0,
                        0,
                        4,
                        8 >> hdr.ss_v,
                        4,
                        8 >> hdr.ss_v,
                        cols,
                        rows,
                        b.filter,
                        avg,
                        ref_slot,
                        emu,
                    );
                }
            } else {
                // 4x4 (or any scaled sub-8x8)
                for sy in 0..2 {
                    for sx in 0..2 {
                        let sub = sy * 2 + sx;
                        mc_luma_one(
                            hdr,
                            y_plane,
                            y_base + sy * 4 * y_stride + sx * 4,
                            y_stride,
                            ry,
                            rys,
                            rw,
                            rh,
                            (row * 8 + sy * 4) as i32,
                            (col * 8 + sx * 4) as i32,
                            b.mv[sub][ri],
                            (sx * 4) as i32,
                            (sy * 4) as i32,
                            8,
                            8,
                            4,
                            4,
                            cols,
                            rows,
                            b.filter,
                            avg,
                            ref_slot,
                            emu,
                        );
                    }
                }
                if hdr.ss_v != 0 {
                    if hdr.ss_h != 0 {
                        let uvmv = mv_avg4(b.mv[0][ri], b.mv[1][ri], b.mv[2][ri], b.mv[3][ri]);
                        mc_chroma_one(
                            hdr,
                            u_plane,
                            v_plane,
                            uv_base,
                            uv_stride,
                            ru,
                            rv,
                            ruvs,
                            cw,
                            ch,
                            (row * 4) as i32,
                            (col * 4) as i32,
                            uvmv,
                            0,
                            0,
                            4,
                            4,
                            4,
                            4,
                            cols,
                            rows,
                            b.filter,
                            avg,
                            ref_slot,
                            emu,
                        );
                    } else {
                        let uvmv0 = mv_avg2(b.mv[0][ri], b.mv[2][ri]);
                        let uvmv1 = mv_avg2(b.mv[1][ri], b.mv[3][ri]);
                        mc_chroma_one(
                            hdr,
                            u_plane,
                            v_plane,
                            uv_base,
                            uv_stride,
                            ru,
                            rv,
                            ruvs,
                            cw,
                            ch,
                            (row * 4) as i32,
                            (col * 8) as i32,
                            uvmv0,
                            0,
                            0,
                            8,
                            4,
                            4,
                            4,
                            cols,
                            rows,
                            b.filter,
                            avg,
                            ref_slot,
                            emu,
                        );
                        mc_chroma_one(
                            hdr,
                            u_plane,
                            v_plane,
                            uv_base + 4,
                            uv_stride,
                            ru,
                            rv,
                            ruvs,
                            cw,
                            ch,
                            (row * 4) as i32,
                            (col * 8 + 4) as i32,
                            uvmv1,
                            4,
                            0,
                            8,
                            4,
                            4,
                            4,
                            cols,
                            rows,
                            b.filter,
                            avg,
                            ref_slot,
                            emu,
                        );
                    }
                } else if hdr.ss_h != 0 {
                    let uvmv0 = mv_avg2(b.mv[0][ri], b.mv[1][ri]);
                    // Exact libvpx/FFmpeg quirk for 4:2:2 4x4 bottom block (issue #993)
                    let uvmv1 = mv_avg2(b.mv[1][ri], b.mv[2][ri]);
                    mc_chroma_one(
                        hdr,
                        u_plane,
                        v_plane,
                        uv_base,
                        uv_stride,
                        ru,
                        rv,
                        ruvs,
                        cw,
                        ch,
                        (row * 8) as i32,
                        (col * 4) as i32,
                        uvmv0,
                        0,
                        0,
                        4,
                        8,
                        4,
                        4,
                        cols,
                        rows,
                        b.filter,
                        avg,
                        ref_slot,
                        emu,
                    );
                    mc_chroma_one(
                        hdr,
                        u_plane,
                        v_plane,
                        uv_base + 4 * uv_stride,
                        uv_stride,
                        ru,
                        rv,
                        ruvs,
                        cw,
                        ch,
                        (row * 8 + 4) as i32,
                        (col * 4) as i32,
                        uvmv1,
                        0,
                        4,
                        4,
                        8,
                        4,
                        4,
                        cols,
                        rows,
                        b.filter,
                        avg,
                        ref_slot,
                        emu,
                    );
                } else {
                    for sy in 0..2 {
                        for sx in 0..2 {
                            let sub = sy * 2 + sx;
                            mc_chroma_one(
                                hdr,
                                u_plane,
                                v_plane,
                                uv_base + sy * 4 * uv_stride + sx * 4,
                                uv_stride,
                                ru,
                                rv,
                                ruvs,
                                cw,
                                ch,
                                (row * 8 + sy * 4) as i32,
                                (col * 8 + sx * 4) as i32,
                                b.mv[sub][ri],
                                (sx * 4) as i32,
                                (sy * 4) as i32,
                                8,
                                8,
                                4,
                                4,
                                cols,
                                rows,
                                b.filter,
                                avg,
                                ref_slot,
                                emu,
                            );
                        }
                    }
                }
            }
        } else {
            let bw = VP9_BWH_TAB[0][b.bs][0] * 4;
            let bh = VP9_BWH_TAB[0][b.bs][1] * 4;
            let uvbw = VP9_BWH_TAB[hdr.ss_h][b.bs][0] * 4;
            let uvbh = VP9_BWH_TAB[hdr.ss_v][b.bs][1] * 4;
            mc_luma_one(
                hdr,
                y_plane,
                y_base,
                y_stride,
                ry,
                rys,
                rw,
                rh,
                (row * 8) as i32,
                (col * 8) as i32,
                b.mv[0][ri],
                0,
                0,
                bw as i32,
                bh as i32,
                bw,
                bh,
                cols,
                rows,
                b.filter,
                avg,
                ref_slot,
                emu,
            );
            mc_chroma_one(
                hdr,
                u_plane,
                v_plane,
                uv_base,
                uv_stride,
                ru,
                rv,
                ruvs,
                cw,
                ch,
                (row << (3 - hdr.ss_v)) as i32,
                (col << (3 - hdr.ss_h)) as i32,
                b.mv[0][ri],
                0,
                0,
                uvbw as i32,
                uvbh as i32,
                uvbw,
                uvbh,
                cols,
                rows,
                b.filter,
                avg,
                ref_slot,
                emu,
            );
        }
    }

    // Residual inverse transform add
    if !b.skip {
        let w4 = VP9_BWH_TAB[1][b.bs][0] << 1;
        let h4 = VP9_BWH_TAB[1][b.bs][1] << 1;
        let end_x = (2 * (cols - col)).min(w4);
        let end_y = (2 * (rows - row)).min(h4);
        let step1d = 1usize << b.tx;
        let step = 1usize << (b.tx * 2);
        let tx_id = 4 * usize::from(hdr.lossless) + b.tx;

        let mut n = 0usize;
        let mut y = 0;
        while y < end_y {
            let mut x = 0;
            while x < end_x {
                let eob = eob_y[n] as usize;
                if eob > 0 {
                    vp9_itxfm_add(
                        tx_id,
                        DCT_DCT,
                        y_plane,
                        y_base + y * 4 * y_stride + x * 4,
                        y_stride,
                        &mut block_y[16 * n..],
                        eob,
                        hdr.bpp,
                    );
                }
                x += step1d;
                n += step;
            }
            y += step1d;
        }

        let uv_end_x = end_x >> hdr.ss_h;
        let uv_end_y = end_y >> hdr.ss_v;
        let uv_step1d = 1usize << b.uvtx;
        let uv_step = 1usize << (b.uvtx * 2);
        let uv_tx_id = 4 * usize::from(hdr.lossless) + b.uvtx;

        for (pl, plane) in [u_plane, v_plane].into_iter().enumerate() {
            let mut n = 0usize;
            let mut y = 0;
            while y < uv_end_y {
                let mut x = 0;
                while x < uv_end_x {
                    let eob = eob_uv[pl][n] as usize;
                    if eob > 0 {
                        vp9_itxfm_add(
                            uv_tx_id,
                            DCT_DCT,
                            plane,
                            uv_base + y * 4 * uv_stride + x * 4,
                            uv_stride,
                            &mut block_uv[pl][16 * n..],
                            eob,
                            hdr.bpp,
                        );
                    }
                    x += uv_step1d;
                    n += uv_step;
                }
                y += uv_step1d;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mask_edges(
    mask: &mut [[[u8; 4]; 8]; 2],
    ss_h: usize,
    ss_v: usize,
    row_and_7: usize,
    col_and_7: usize,
    mut w: usize,
    mut h: usize,
    col_end: usize,
    row_end: usize,
    tx: usize,
    skip_inter: bool,
) {
    const WIDE_COL_MASK: [u8; 2] = [0x11, 0x01];
    const WIDE_ROW_MASK: [usize; 2] = [0x03, 0x07];

    if tx == TX_4X4 && (ss_v | ss_h) != 0 {
        if h == ss_v {
            if (row_and_7 & 1) != 0 {
                return;
            }
            if row_end == 0 {
                h += 1;
            }
        }
        if w == ss_h {
            if (col_and_7 & 1) != 0 {
                return;
            }
            if col_end == 0 {
                w += 1;
            }
        }
    }

    let t = (1u16 << col_and_7) as u8;
    let m_col = (((1u16 << col_and_7) << w) - (1u16 << col_and_7)) as u8;

    if tx == TX_4X4 && !skip_inter {
        let m_row_8 = m_col & WIDE_COL_MASK[ss_h];
        let m_row_4 = m_col - m_row_8;
        for y in row_and_7..h + row_and_7 {
            let col_mask_id = 2 - usize::from((y & WIDE_ROW_MASK[ss_v]) == 0);
            mask[0][y][1] |= m_row_8;
            mask[0][y][2] |= m_row_4;
            if (ss_h & ss_v) != 0 && (col_end & 1) != 0 && (y & 1) != 0 {
                let m_short = (((1u16 << col_and_7) << (w - 1)) - (1u16 << col_and_7)) as u8;
                mask[1][y][col_mask_id] |= m_short;
            } else {
                mask[1][y][col_mask_id] |= m_col;
            }
            if ss_h == 0 {
                mask[0][y][3] |= m_col;
            }
            if ss_v == 0 {
                if ss_h != 0 && (col_end & 1) != 0 {
                    let m_short = (((1u16 << col_and_7) << (w - 1)) - (1u16 << col_and_7)) as u8;
                    mask[1][y][3] |= m_short;
                } else {
                    mask[1][y][3] |= m_col;
                }
            }
        }
    } else if !skip_inter {
        let mask_id = usize::from(tx == TX_8X8);
        const MASKS: [u8; 4] = [0xFF, 0x55, 0x11, 0x01];
        let l2_h = tx + ss_h - 1;
        let m_row = m_col & MASKS[l2_h];

        if ss_h != 0 && tx > TX_8X8 && (w ^ (w - 1)) == 1 {
            let m_row_16 =
                ((((1u16 << col_and_7) << (w - 1)) - (1u16 << col_and_7)) as u8) & MASKS[l2_h];
            let m_row_8 = m_row - m_row_16;
            for row_m in &mut mask[0][row_and_7..h + row_and_7] {
                row_m[0] |= m_row_16;
                row_m[1] |= m_row_8;
            }
        } else {
            for row_m in &mut mask[0][row_and_7..h + row_and_7] {
                row_m[mask_id] |= m_row;
            }
        }

        let l2_v = tx + ss_v - 1;
        let step1d = 1usize << l2_v;
        if ss_v != 0 && tx > TX_8X8 && (h ^ (h - 1)) == 1 {
            let mut y = row_and_7;
            while y < h + row_and_7 - 1 {
                mask[1][y][0] |= m_col;
                y += step1d;
            }
            if y - row_and_7 == h - 1 {
                mask[1][y][1] |= m_col;
            }
        } else {
            let mut y = row_and_7;
            while y < h + row_and_7 {
                mask[1][y][mask_id] |= m_col;
                y += step1d;
            }
        }
    } else if tx != TX_4X4 {
        let mid_v = usize::from(tx == TX_8X8 || h == ss_v);
        mask[1][row_and_7][mid_v] |= m_col;
        let mid_h = usize::from(tx == TX_8X8 || w == ss_h);
        for row_m in &mut mask[0][row_and_7..h + row_and_7] {
            row_m[mid_h] |= t;
        }
    } else {
        let t8 = t & WIDE_COL_MASK[ss_h];
        let t4 = t - t8;
        for row_m in &mut mask[0][row_and_7..h + row_and_7] {
            row_m[2] |= t4;
            row_m[1] |= t8;
        }
        mask[1][row_and_7][2 - usize::from((row_and_7 & WIDE_ROW_MASK[ss_v]) == 0)] |= m_col;
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_plane_cols<P: Vp9Pixel>(
    lim_lut: &[u8; 64],
    mblim_lut: &[u8; 64],
    col: usize,
    ss_h: usize,
    ss_v: usize,
    lvl: &[u8; 64],
    mask: &[[u8; 4]; 8],
    plane: &mut [P],
    mut dst: usize,
    ls: usize,
    bpp: u8,
) {
    let mut y = 0usize;
    let mut lvl_off = 0usize;
    while y < 8 {
        let hmask1 = mask[y];
        let hmask2 = mask[y + 1 + ss_v];
        let hm1 = hmask1[0] | hmask1[1] | hmask1[2];
        let hm13 = hmask1[3];
        let hm2 = hmask2[1] | hmask2[2];
        let hm23 = hmask2[3];
        let hm = hm1 | hm2 | hm13 | hm23;

        let mut ptr = dst;
        let mut l_idx = lvl_off;
        let mut x = 1u16;
        while (hm as u16) & !(x - 1) != 0 {
            let xb = x as u8;
            if col > 0 || x > 1 {
                if (hm1 & xb) != 0 {
                    let l0 = lvl[l_idx] as usize;
                    let (e0, i0, h0) = (mblim_lut[l0] as i32, lim_lut[l0] as i32, (l0 >> 4) as i32);
                    if (hmask1[0] & xb) != 0 {
                        if (hmask2[0] & xb) != 0 {
                            vp9_loop_filter_8(plane, ptr, ls, false, 16, e0, i0, h0, bpp);
                            vp9_loop_filter_8(plane, ptr + 8 * ls, ls, false, 16, e0, i0, h0, bpp);
                        } else {
                            vp9_loop_filter_8(plane, ptr, ls, false, 16, e0, i0, h0, bpp);
                        }
                    } else if (hm2 & xb) != 0 {
                        let wd1 = if (hmask1[1] & xb) != 0 { 8 } else { 4 };
                        let wd2 = if (hmask2[1] & xb) != 0 { 8 } else { 4 };
                        let l1 = lvl[l_idx + (8 << ss_v)] as usize;
                        let (e1, i1, h1) =
                            (mblim_lut[l1] as i32, lim_lut[l1] as i32, (l1 >> 4) as i32);
                        vp9_loop_filter_8(plane, ptr, ls, false, wd1, e0, i0, h0, bpp);
                        vp9_loop_filter_8(plane, ptr + 8 * ls, ls, false, wd2, e1, i1, h1, bpp);
                    } else {
                        let wd1 = if (hmask1[1] & xb) != 0 { 8 } else { 4 };
                        vp9_loop_filter_8(plane, ptr, ls, false, wd1, e0, i0, h0, bpp);
                    }
                } else if (hm2 & xb) != 0 {
                    let l1 = lvl[l_idx + (8 << ss_v)] as usize;
                    let (e1, i1, h1) = (mblim_lut[l1] as i32, lim_lut[l1] as i32, (l1 >> 4) as i32);
                    let wd2 = if (hmask2[1] & xb) != 0 { 8 } else { 4 };
                    vp9_loop_filter_8(plane, ptr + 8 * ls, ls, false, wd2, e1, i1, h1, bpp);
                }
            }
            if ss_h != 0 {
                if (xb & 0xAA) != 0 {
                    l_idx += 2;
                }
            } else {
                if (hm13 & xb) != 0 {
                    let l0 = lvl[l_idx] as usize;
                    let (e0, i0, h0) = (mblim_lut[l0] as i32, lim_lut[l0] as i32, (l0 >> 4) as i32);
                    vp9_loop_filter_8(plane, ptr + 4, ls, false, 4, e0, i0, h0, bpp);
                    if (hm23 & xb) != 0 {
                        let l1 = lvl[l_idx + (8 << ss_v)] as usize;
                        let (e1, i1, h1) =
                            (mblim_lut[l1] as i32, lim_lut[l1] as i32, (l1 >> 4) as i32);
                        vp9_loop_filter_8(plane, ptr + 8 * ls + 4, ls, false, 4, e1, i1, h1, bpp);
                    }
                } else if (hm23 & xb) != 0 {
                    let l1 = lvl[l_idx + (8 << ss_v)] as usize;
                    let (e1, i1, h1) = (mblim_lut[l1] as i32, lim_lut[l1] as i32, (l1 >> 4) as i32);
                    vp9_loop_filter_8(plane, ptr + 8 * ls + 4, ls, false, 4, e1, i1, h1, bpp);
                }
                l_idx += 1;
            }
            x <<= 1;
            ptr += 8 >> ss_h;
        }
        y += 2 << ss_v;
        dst += 16 * ls;
        lvl_off += 16 << ss_v;
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_plane_rows<P: Vp9Pixel>(
    lim_lut: &[u8; 64],
    mblim_lut: &[u8; 64],
    row: usize,
    ss_h: usize,
    ss_v: usize,
    lvl: &[u8; 64],
    mask: &[[u8; 4]; 8],
    plane: &mut [P],
    mut dst: usize,
    ls: usize,
    bpp: u8,
) {
    let mut lvl_off = 0usize;
    for (y, vmask) in mask.iter().enumerate() {
        let vm = vmask[0] | vmask[1] | vmask[2];
        let vm3 = vmask[3];
        let mut ptr = dst;
        let mut l_idx = lvl_off;
        let mut x = 1u16;
        let x_shift = 2 << ss_h;
        let pair_shift = 1 + ss_h;

        while (vm as u16) & !(x - 1) != 0 {
            let xb = x as u8;
            let xb2 = (x << pair_shift) as u8;
            if row > 0 || y > 0 {
                if (vm & xb) != 0 {
                    let l0 = lvl[l_idx] as usize;
                    let (e0, i0, h0) = (mblim_lut[l0] as i32, lim_lut[l0] as i32, (l0 >> 4) as i32);
                    if (vmask[0] & xb) != 0 {
                        if (vmask[0] & xb2) != 0 {
                            vp9_loop_filter_8(plane, ptr, ls, true, 16, e0, i0, h0, bpp);
                            vp9_loop_filter_8(plane, ptr + 8, ls, true, 16, e0, i0, h0, bpp);
                        } else {
                            vp9_loop_filter_8(plane, ptr, ls, true, 16, e0, i0, h0, bpp);
                        }
                    } else if (vm & xb2) != 0 {
                        let wd1 = if (vmask[1] & xb) != 0 { 8 } else { 4 };
                        let wd2 = if (vmask[1] & xb2) != 0 { 8 } else { 4 };
                        let l1 = lvl[l_idx + pair_shift] as usize;
                        let (e1, i1, h1) =
                            (mblim_lut[l1] as i32, lim_lut[l1] as i32, (l1 >> 4) as i32);
                        vp9_loop_filter_8(plane, ptr, ls, true, wd1, e0, i0, h0, bpp);
                        vp9_loop_filter_8(plane, ptr + 8, ls, true, wd2, e1, i1, h1, bpp);
                    } else {
                        let wd1 = if (vmask[1] & xb) != 0 { 8 } else { 4 };
                        vp9_loop_filter_8(plane, ptr, ls, true, wd1, e0, i0, h0, bpp);
                    }
                } else if (vm & xb2) != 0 {
                    let l1 = lvl[l_idx + pair_shift] as usize;
                    let (e1, i1, h1) = (mblim_lut[l1] as i32, lim_lut[l1] as i32, (l1 >> 4) as i32);
                    let wd2 = if (vmask[1] & xb2) != 0 { 8 } else { 4 };
                    vp9_loop_filter_8(plane, ptr + 8, ls, true, wd2, e1, i1, h1, bpp);
                }
            }
            if ss_v == 0 {
                if (vm3 & xb) != 0 {
                    let l0 = lvl[l_idx] as usize;
                    let (e0, i0, h0) = (mblim_lut[l0] as i32, lim_lut[l0] as i32, (l0 >> 4) as i32);
                    vp9_loop_filter_8(plane, ptr + ls * 4, ls, true, 4, e0, i0, h0, bpp);
                    if (vm3 & xb2) != 0 {
                        let l1 = lvl[l_idx + pair_shift] as usize;
                        let (e1, i1, h1) =
                            (mblim_lut[l1] as i32, lim_lut[l1] as i32, (l1 >> 4) as i32);
                        vp9_loop_filter_8(plane, ptr + ls * 4 + 8, ls, true, 4, e1, i1, h1, bpp);
                    }
                } else if (vm3 & xb2) != 0 {
                    let l1 = lvl[l_idx + pair_shift] as usize;
                    let (e1, i1, h1) = (mblim_lut[l1] as i32, lim_lut[l1] as i32, (l1 >> 4) as i32);
                    vp9_loop_filter_8(plane, ptr + ls * 4 + 8, ls, true, 4, e1, i1, h1, bpp);
                }
            }
            x <<= x_shift;
            ptr += 16;
            l_idx += x_shift;
        }

        dst += (8 * ls) >> ss_v;
        if ss_v != 0 {
            if (y & 1) != 0 {
                lvl_off += 16;
            }
        } else {
            lvl_off += 8;
        }
    }
}
