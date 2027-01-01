//! VP9 probability context, differential forward updates (`update_prob`), and
//! backward probability adaptation (`ff_vp9_adapt_probs` from
//! `FFmpeg/libavcodec/vp9prob.c`).

use crate::codec::video::vpx_rac::VpxRangeCoder;

use super::tables::*;

/// Inverse differential probability mapping table (`inv_map_table[255]` in
/// `FFmpeg/libavcodec/vp9.c`).
const INV_MAP_TABLE: [u8; 255] = [
    7, 20, 33, 46, 59, 72, 85, 98, 111, 124, 137, 150, 163, 176, 189, 202, 215, 228, 241, 254, 1,
    2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54,
    55, 56, 57, 58, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 73, 74, 75, 76, 77, 78, 79, 80,
    81, 82, 83, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 99, 100, 101, 102, 103, 104,
    105, 106, 107, 108, 109, 110, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 125,
    126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 138, 139, 140, 141, 142, 143, 144, 145,
    146, 147, 148, 149, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 164, 165, 166,
    167, 168, 169, 170, 171, 172, 173, 174, 175, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186,
    187, 188, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 203, 204, 205, 206, 207,
    208, 209, 210, 211, 212, 213, 214, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227,
    229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 242, 243, 244, 245, 246, 247, 248,
    249, 250, 251, 252, 253, 253,
];

#[inline(always)]
fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if (v & 1) != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

/// Differential forward probability update (`update_prob` in `vp9.c`).
pub fn update_prob(c: &mut VpxRangeCoder<'_>, p: u8) -> u8 {
    let d: usize = if !c.get_bit() {
        c.get_uint(4) as usize
    } else if !c.get_bit() {
        c.get_uint(4) as usize + 16
    } else if !c.get_bit() {
        c.get_uint(5) as usize + 32
    } else {
        let mut v = c.get_uint(7) as usize;
        if v >= 65 {
            v = (v << 1) - 65 + (c.get_bit() as usize);
        }
        (v + 64).min(INV_MAP_TABLE.len() - 1)
    };
    let mapped = INV_MAP_TABLE[d] as i32;
    let p_i = p as i32;
    let res = if p_i <= 128 {
        1 + inv_recenter_nonneg(mapped, p_i - 1)
    } else {
        255 - inv_recenter_nonneg(mapped, 255 - p_i)
    };
    res as u8
}

/// Expanded Pareto-8 coefficient probability table (`[tx][plane][ref][band][ctx][11]`).
pub type CoefProbs11 = [[[[[[u8; 11]; 6]; 6]; 2]; 2]; 4];
/// Coefficient occurrence counts (`[tx][plane][ref][band][ctx][3]`).
pub type CoefCounts3 = [[[[[[u32; 3]; 6]; 6]; 2]; 2]; 4];
/// EOB occurrence counts (`[tx][plane][ref][band][ctx][2]`).
pub type CoefCounts2 = [[[[[[u32; 2]; 6]; 6]; 2]; 2]; 4];

/// Persisted frame probability context (`prob_ctx[4]` in `VP9Context`).
#[derive(Clone)]
pub struct FrameProbCtx {
    pub p: ProbContext,
    pub coef: CoefProbs3,
}

impl Default for FrameProbCtx {
    fn default() -> Self {
        Self {
            p: VP9_DEFAULT_PROBS,
            coef: VP9_DEFAULT_COEF_PROBS,
        }
    }
}

/// Active per-frame probabilities with Pareto-expanded coefficient probabilities
/// (`prob` in `VP9Context`).
#[derive(Clone)]
pub struct ActiveProbs {
    pub p: ProbContext,
    pub coef: CoefProbs11,
}

impl Default for ActiveProbs {
    fn default() -> Self {
        Self {
            p: VP9_DEFAULT_PROBS,
            coef: [[[[[[0u8; 11]; 6]; 6]; 2]; 2]; 4],
        }
    }
}

/// Per-component MV symbol occurrence counters.
#[derive(Clone, Default)]
pub struct MvCompCounts {
    pub sign: [u32; 2],
    pub classes: [u32; 11],
    pub class0: [u32; 2],
    pub bits: [[u32; 2]; 10],
    pub class0_fp: [[u32; 4]; 2],
    pub fp: [u32; 4],
    pub class0_hp: [u32; 2],
    pub hp: [u32; 2],
}

/// Per-frame symbol occurrence counters for backward probability adaptation.
#[derive(Clone, Default)]
pub struct Vp9Counts {
    pub y_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub filter: [[u32; 3]; 4],
    pub mv_mode: [[u32; 4]; 7],
    pub intra: [[u32; 2]; 4],
    pub comp: [[u32; 2]; 5],
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub tx32p: [[u32; 4]; 2],
    pub tx16p: [[u32; 3]; 2],
    pub tx8p: [[u32; 2]; 2],
    pub skip: [[u32; 2]; 3],
    pub mv_joint: [u32; 4],
    pub mv_comp: [MvCompCounts; 2],
    pub partition: [[[u32; 4]; 4]; 4],
    pub coef: CoefCounts3,
    pub eob: CoefCounts2,
}

impl Vp9Counts {
    pub fn reset_all(&mut self) {
        *self = Self::default();
    }

    pub fn reset_coef_only(&mut self) {
        self.coef = [[[[[[0; 3]; 6]; 6]; 2]; 2]; 4];
        self.eob = [[[[[[0; 2]; 6]; 6]; 2]; 2]; 4];
    }
}

#[inline(always)]
fn adapt_prob(p: &mut u8, ct0: u32, ct1: u32, max_count: u32, update_factor: u32) {
    let ct = ct0 + ct1;
    if ct == 0 {
        return;
    }
    let uf = (update_factor * ct.min(max_count) / max_count) as i32;
    let p1 = *p as i32;
    let p2 = ((((ct0 as i64) << 8) + ((ct as i64) >> 1)) / (ct as i64)).clamp(1, 255) as i32;
    *p = (p1 + (((p2 - p1) * uf + 128) >> 8)) as u8;
}

/// `ff_vp9_adapt_probs` (`FFmpeg/libavcodec/vp9prob.c`).
#[allow(clippy::too_many_arguments)]
pub fn adapt_probs(
    ctx: &mut FrameProbCtx,
    active: &ActiveProbs,
    counts: &Vp9Counts,
    keyframe: bool,
    intraonly: bool,
    last_keyframe: bool,
    comppredmode: u8,
    txfmmode: usize,
    filtermode: usize,
    highprecisionmvs: bool,
) {
    let uf = if keyframe || intraonly || !last_keyframe {
        112
    } else {
        128
    };

    // Coefficients
    for i in 0..4 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..6 {
                    for m in 0..6 {
                        if l == 0 && m >= 3 {
                            break;
                        }
                        let pp = &mut ctx.coef[i][j][k][l][m];
                        let e = &counts.eob[i][j][k][l][m];
                        let c = &counts.coef[i][j][k][l][m];
                        adapt_prob(&mut pp[0], e[0], e[1], 24, uf);
                        adapt_prob(&mut pp[1], c[0], c[1] + c[2], 24, uf);
                        adapt_prob(&mut pp[2], c[1], c[2], 24, uf);
                    }
                }
            }
        }
    }

    let p = &mut ctx.p;
    if keyframe || intraonly {
        p.skip = active.p.skip;
        p.tx32p = active.p.tx32p;
        p.tx16p = active.p.tx16p;
        p.tx8p = active.p.tx8p;
        return;
    }

    // Skip flag
    for i in 0..3 {
        adapt_prob(
            &mut p.skip[i],
            counts.skip[i][0],
            counts.skip[i][1],
            20,
            128,
        );
    }
    // Intra/inter flag
    for i in 0..4 {
        adapt_prob(
            &mut p.intra[i],
            counts.intra[i][0],
            counts.intra[i][1],
            20,
            128,
        );
    }
    // Compound prediction flag
    if comppredmode == PRED_SWITCHABLE {
        for i in 0..5 {
            adapt_prob(
                &mut p.comp[i],
                counts.comp[i][0],
                counts.comp[i][1],
                20,
                128,
            );
        }
    }
    // Reference frames
    if comppredmode != PRED_SINGLEREF {
        for i in 0..5 {
            adapt_prob(
                &mut p.comp_ref[i],
                counts.comp_ref[i][0],
                counts.comp_ref[i][1],
                20,
                128,
            );
        }
    }
    if comppredmode != PRED_COMPREF {
        for i in 0..5 {
            let c = &counts.single_ref[i];
            adapt_prob(&mut p.single_ref[i][0], c[0][0], c[0][1], 20, 128);
            adapt_prob(&mut p.single_ref[i][1], c[1][0], c[1][1], 20, 128);
        }
    }
    // Block partitioning
    for i in 0..4 {
        for j in 0..4 {
            let pp = &mut p.partition[i][j];
            let c = &counts.partition[i][j];
            adapt_prob(&mut pp[0], c[0], c[1] + c[2] + c[3], 20, 128);
            adapt_prob(&mut pp[1], c[1], c[2] + c[3], 20, 128);
            adapt_prob(&mut pp[2], c[2], c[3], 20, 128);
        }
    }
    // Transform size
    if txfmmode == TX_SWITCHABLE {
        for i in 0..2 {
            let c16 = &counts.tx16p[i];
            let c32 = &counts.tx32p[i];
            adapt_prob(
                &mut p.tx8p[i],
                counts.tx8p[i][0],
                counts.tx8p[i][1],
                20,
                128,
            );
            adapt_prob(&mut p.tx16p[i][0], c16[0], c16[1] + c16[2], 20, 128);
            adapt_prob(&mut p.tx16p[i][1], c16[1], c16[2], 20, 128);
            adapt_prob(
                &mut p.tx32p[i][0],
                c32[0],
                c32[1] + c32[2] + c32[3],
                20,
                128,
            );
            adapt_prob(&mut p.tx32p[i][1], c32[1], c32[2] + c32[3], 20, 128);
            adapt_prob(&mut p.tx32p[i][2], c32[2], c32[3], 20, 128);
        }
    }
    // Interpolation filter
    if filtermode == FILTER_SWITCHABLE {
        for i in 0..4 {
            let pp = &mut p.filter[i];
            let c = &counts.filter[i];
            adapt_prob(&mut pp[0], c[0], c[1] + c[2], 20, 128);
            adapt_prob(&mut pp[1], c[1], c[2], 20, 128);
        }
    }
    // Inter modes
    for i in 0..7 {
        let pp = &mut p.mv_mode[i];
        let c = &counts.mv_mode[i];
        adapt_prob(&mut pp[0], c[2], c[1] + c[0] + c[3], 20, 128);
        adapt_prob(&mut pp[1], c[0], c[1] + c[3], 20, 128);
        adapt_prob(&mut pp[2], c[1], c[3], 20, 128);
    }
    // MV joints
    {
        let pp = &mut p.mv_joint;
        let c = &counts.mv_joint;
        adapt_prob(&mut pp[0], c[0], c[1] + c[2] + c[3], 20, 128);
        adapt_prob(&mut pp[1], c[1], c[2] + c[3], 20, 128);
        adapt_prob(&mut pp[2], c[2], c[3], 20, 128);
    }
    // MV components
    for i in 0..2 {
        let mc = &mut p.mv_comp[i];
        let cc = &counts.mv_comp[i];
        adapt_prob(&mut mc.sign, cc.sign[0], cc.sign[1], 20, 128);

        let c = &cc.classes;
        let mut sum = c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9] + c[10];
        adapt_prob(&mut mc.classes[0], c[0], sum, 20, 128);
        sum -= c[1];
        adapt_prob(&mut mc.classes[1], c[1], sum, 20, 128);
        sum -= c[2] + c[3];
        adapt_prob(&mut mc.classes[2], c[2] + c[3], sum, 20, 128);
        adapt_prob(&mut mc.classes[3], c[2], c[3], 20, 128);
        sum -= c[4] + c[5];
        adapt_prob(&mut mc.classes[4], c[4] + c[5], sum, 20, 128);
        adapt_prob(&mut mc.classes[5], c[4], c[5], 20, 128);
        sum -= c[6];
        adapt_prob(&mut mc.classes[6], c[6], sum, 20, 128);
        adapt_prob(&mut mc.classes[7], c[7] + c[8], c[9] + c[10], 20, 128);
        adapt_prob(&mut mc.classes[8], c[7], c[8], 20, 128);
        adapt_prob(&mut mc.classes[9], c[9], c[10], 20, 128);

        adapt_prob(&mut mc.class0, cc.class0[0], cc.class0[1], 20, 128);
        for j in 0..10 {
            adapt_prob(&mut mc.bits[j], cc.bits[j][0], cc.bits[j][1], 20, 128);
        }
        for j in 0..2 {
            let cf = &cc.class0_fp[j];
            adapt_prob(
                &mut mc.class0_fp[j][0],
                cf[0],
                cf[1] + cf[2] + cf[3],
                20,
                128,
            );
            adapt_prob(&mut mc.class0_fp[j][1], cf[1], cf[2] + cf[3], 20, 128);
            adapt_prob(&mut mc.class0_fp[j][2], cf[2], cf[3], 20, 128);
        }
        let fp = &cc.fp;
        adapt_prob(&mut mc.fp[0], fp[0], fp[1] + fp[2] + fp[3], 20, 128);
        adapt_prob(&mut mc.fp[1], fp[1], fp[2] + fp[3], 20, 128);
        adapt_prob(&mut mc.fp[2], fp[2], fp[3], 20, 128);

        if highprecisionmvs {
            adapt_prob(&mut mc.class0_hp, cc.class0_hp[0], cc.class0_hp[1], 20, 128);
            adapt_prob(&mut mc.hp, cc.hp[0], cc.hp[1], 20, 128);
        }
    }

    // Y and UV intra modes
    let adapt_intra_tree = |pp: &mut [u8; 9], c: &[u32; 10]| {
        let mut sum = c[0] + c[1] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9];
        adapt_prob(&mut pp[0], c[DC_PRED as usize], sum, 20, 128);
        sum -= c[TM_VP8_PRED as usize];
        adapt_prob(&mut pp[1], c[TM_VP8_PRED as usize], sum, 20, 128);
        sum -= c[VERT_PRED as usize];
        adapt_prob(&mut pp[2], c[VERT_PRED as usize], sum, 20, 128);
        let mut s2 =
            c[HOR_PRED as usize] + c[DIAG_DOWN_RIGHT_PRED as usize] + c[VERT_RIGHT_PRED as usize];
        sum -= s2;
        adapt_prob(&mut pp[3], s2, sum, 20, 128);
        s2 -= c[HOR_PRED as usize];
        adapt_prob(&mut pp[4], c[HOR_PRED as usize], s2, 20, 128);
        adapt_prob(
            &mut pp[5],
            c[DIAG_DOWN_RIGHT_PRED as usize],
            c[VERT_RIGHT_PRED as usize],
            20,
            128,
        );
        sum -= c[DIAG_DOWN_LEFT_PRED as usize];
        adapt_prob(&mut pp[6], c[DIAG_DOWN_LEFT_PRED as usize], sum, 20, 128);
        sum -= c[VERT_LEFT_PRED as usize];
        adapt_prob(&mut pp[7], c[VERT_LEFT_PRED as usize], sum, 20, 128);
        adapt_prob(
            &mut pp[8],
            c[HOR_DOWN_PRED as usize],
            c[HOR_UP_PRED as usize],
            20,
            128,
        );
    };

    for i in 0..4 {
        adapt_intra_tree(&mut p.y_mode[i], &counts.y_mode[i]);
    }
    for i in 0..10 {
        adapt_intra_tree(&mut p.uv_mode[i], &counts.uv_mode[i]);
    }
}
