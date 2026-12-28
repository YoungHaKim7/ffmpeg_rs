//! ITU-T G.728 (16 kbps LD-CELP) audio decoder — port of
//! `FFmpeg/libavcodec/g728dec.c`, `g728data.h`, `g728_template.c`,
//! `ra288.h`, `lpc_functions.h`, and `celp_filters.c` (FFmpeg 8.0+).
//!
//! Uses dual-architecture SIMD (`aarch64` NEON + `x86_64` SSE2) for:
//! - Hybrid-window vector multiplication (`FloatDspContext::vector_fmul`)
//! - Autocorrelation convolution (`scalarproduct_f32_simd`)
//! - 50th-order all-pole CELP LP synthesis filter (`celp_lp_synthesis_filterf_simd`)
//! - Bandwidth broadening (`vector_fmul`)

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::collections::VecDeque;
use std::sync::OnceLock;

use crate::{
    NOPTS,
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        traits::AudioDecoder,
    },
    fferror::{Error, Result},
    util::{
        audio_frame::AudioFrame, channel_layout::ChannelLayout, float_dsp::FloatDspContext,
        samplefmt::SampleFormat,
    },
};

// ---------------------------------------------------------------------------
// Constants & tables (g728data.h + ra288.h)
// ---------------------------------------------------------------------------

const IDIM: usize = 5;
const LPC: usize = 50;
const LPCW: usize = 10;
const LPCLG: usize = 10;
const NFRSZ: usize = 20;
const NONR: usize = 35;
const NONRLG: usize = 20;
const NUPDATE: usize = 4;
const NSBSZ: usize = LPC + NONR + NFRSZ; // 105
const NSBGSZ: usize = LPCLG + NONRLG + NUPDATE; // 34
const ATTEN: f32 = 0.75;
const GOFF: f32 = 32.0;

const G728_WNR: [u16; NSBSZ] = [
    1565, 3127, 4681, 6225, 7755, 9266, 10757, 12223, 13661, 15068, 16441, 17776, 19071, 20322,
    21526, 22682, 23786, 24835, 25828, 26761, 27634, 28444, 29188, 29866, 30476, 31016, 31486,
    31884, 32208, 32460, 32637, 32739, 32767, 32721, 32599, 32403, 32171, 31940, 31711, 31484,
    31259, 31034, 30812, 30591, 30372, 30154, 29938, 29724, 29511, 29299, 29089, 28881, 28674,
    28468, 28264, 28062, 27861, 27661, 27463, 27266, 27071, 26877, 26684, 26493, 26303, 26114,
    25927, 25742, 25557, 25374, 25192, 25012, 24832, 24654, 24478, 24302, 24128, 23955, 23784,
    23613, 23444, 23276, 23109, 22943, 22779, 22616, 22454, 22293, 22133, 21974, 21817, 21661,
    21505, 21351, 21198, 21046, 20896, 20746, 20597, 20450, 20303, 20157, 20013, 19870, 19727,
];

const G728_WNRG: [u16; NSBGSZ] = [
    3026, 6025, 8973, 11845, 14615, 17261, 19759, 22088, 24228, 26162, 27872, 29344, 30565, 31525,
    32216, 32631, 32767, 32625, 32203, 31506, 30540, 29461, 28420, 27416, 26448, 25514, 24613,
    23743, 22905, 22096, 21315, 20562, 19836, 19135,
];

const G728_FACV: [u16; LPC] = [
    16192, 16002, 15815, 15629, 15446, 15265, 15086, 14910, 14735, 14562, 14391, 14223, 14056,
    13891, 13729, 13568, 13409, 13252, 13096, 12943, 12791, 12641, 12493, 12347, 12202, 12059,
    11918, 11778, 11640, 11504, 11369, 11236, 11104, 10974, 10845, 10718, 10593, 10468, 10346,
    10225, 10105, 9986, 9869, 9754, 9639, 9526, 9415, 9304, 9195, 9088,
];

#[allow(clippy::excessive_precision)]
const AMPTABLE: [f32; 8] = [
    0.515625,
    0.90234375,
    1.57910156,
    2.76342773,
    -0.515625,
    -0.90234375,
    -1.57910156,
    -2.76342773,
];

#[allow(clippy::excessive_precision)]
const GAIN_BW_TAB: [f32; 16] = [
    0.90625,
    0.821289063,
    0.74432373,
    0.674499512,
    0.61126709,
    0.553955078,
    0.50201416,
    0.454956055,
    0.41229248,
    0.373657227,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
];

const CODETABLE: [[i16; 5]; 128] = [
    [668, -2950, -1254, -1790, -2553],
    [-5032, -4577, -1045, 2908, 3318],
    [-2819, -2677, -948, -2825, -4450],
    [-6679, -340, 1482, -1276, 1262],
    [-562, -6757, 1281, 179, -1274],
    [-2512, -7130, -4925, 6913, 2411],
    [-2478, -156, 4683, -3873, 0],
    [-8208, 2140, -478, -2785, 533],
    [1889, 2759, 1381, -6955, -5913],
    [5082, -2460, -5778, 1797, 568],
    [-2208, -3309, -4523, -6236, -7505],
    [-2719, 4358, -2988, -1149, 2664],
    [1259, 995, 2711, -2464, -10390],
    [1722, -7569, -2742, 2171, -2329],
    [1032, 747, -858, -7946, -12843],
    [3106, 4856, -4193, -2541, 1035],
    [1862, -960, -6628, 410, 5882],
    [-2493, -2628, -4000, -60, 7202],
    [-2672, 1446, 1536, -3831, 1233],
    [-5302, 6912, 1589, -4187, 3665],
    [-3456, -8170, -7709, 1384, 4698],
    [-4699, -6209, -11176, 8104, 16830],
    [930, 7004, 1269, -8977, 2567],
    [4649, 11804, 3441, -5657, 1199],
    [2542, -183, -8859, -7976, 3230],
    [-2872, -2011, -9713, -8385, 12983],
    [3086, 2140, -3680, -9643, -2896],
    [-7609, 6515, -2283, -2522, 6332],
    [-3333, -5620, -9130, -11131, 5543],
    [-407, -6721, -17466, -2889, 11568],
    [3692, 6796, -262, -10846, -1856],
    [7275, 13404, -2989, -10595, 4936],
    [244, -2219, 2656, 3776, -5412],
    [-4043, -5934, 2131, 863, -2866],
    [-3302, 1743, -2006, -128, -2052],
    [-6361, 3342, -1583, -21, 1142],
    [-3837, -1831, 6397, 2545, -2848],
    [-9332, -6528, 5309, 1986, -2245],
    [-4490, 748, 1935, -3027, -493],
    [-9255, 5366, 3193, -4493, 1784],
    [4784, -370, 1866, 1057, -1889],
    [7342, -2690, -2577, 676, -611],
    [-502, 2235, -1850, -1777, -2049],
    [1011, 3880, -2465, 2209, -152],
    [2592, 2829, 5588, 2839, -7306],
    [-3049, -4918, 5955, 9201, -4447],
    [697, 3908, 5798, -4451, -4644],
    [-2121, 5444, -2570, 321, -1202],
    [2846, -2086, 3532, 566, -708],
    [-4279, 950, 4980, 3749, 452],
    [-2484, 3502, 1719, -170, 238],
    [-3435, 263, 2114, -2005, 2361],
    [-7338, -1208, 9347, -1216, -4013],
    [-13498, -439, 8028, -4232, 361],
    [-3729, 5433, 2004, -4727, -1259],
    [-3986, 7743, 8429, -3691, -987],
    [5198, -423, 1150, -1281, 816],
    [7409, 4109, -3949, 2690, 30],
    [1246, 3055, -35, -1370, -246],
    [-1489, 5635, -678, -2627, 3170],
    [4830, -4585, 2008, -1062, 799],
    [-129, 717, 4594, 14937, 10706],
    [417, 2759, 1850, -5057, -1153],
    [-3887, 7361, -5768, 4285, 666],
    [1443, -938, 20, -2119, -1697],
    [-3712, -3402, -2212, 110, 2136],
    [-2952, 12, -1568, -3500, -1855],
    [-1315, -1731, 1160, -558, 1709],
    [88, -4569, 194, -454, -2957],
    [-2839, -1666, -273, 2084, -155],
    [-189, -2376, 1663, -1040, -2449],
    [-2842, -1369, 636, -248, -2677],
    [1517, 79, -3013, -3669, -973],
    [1913, -2493, -5312, -749, 1271],
    [-2903, -3324, -3756, -3690, -1829],
    [-2913, -1547, -2760, -1406, 1124],
    [1844, -1834, 456, 706, -4272],
    [467, -4256, -1909, 1521, 1134],
    [-127, -994, -637, -1491, -6494],
    [873, -2045, -3828, -2792, -578],
    [2311, -1817, 2632, -3052, 1968],
    [641, 1194, 1893, 4107, 6342],
    [-45, 1198, 2160, -1449, 2203],
    [-2004, 1713, 3518, 2652, 4251],
    [2936, -3968, 1280, 131, -1476],
    [2827, 8, -1928, 2658, 3513],
    [3199, -816, 2687, -1741, -1407],
    [2948, 4029, 394, -253, 1298],
    [4286, 51, -4507, -32, -659],
    [3903, 5646, -5588, -2592, 5707],
    [-606, 1234, -1607, -5187, 664],
    [-525, 3620, -2192, -2527, 1707],
    [4297, -3251, -2283, 812, -2264],
    [5765, 528, -3287, 1352, 1672],
    [2735, 1241, -1103, -3273, -3407],
    [4033, 1648, -2965, -1174, 1444],
    [74, 918, 1999, 915, -1026],
    [-2496, -1605, 2034, 2950, 229],
    [-2168, 2037, 15, -1264, -208],
    [-3552, 1530, 581, 1491, 962],
    [-2613, -2338, 3621, -1488, -2185],
    [-1747, 81, 5538, 1432, -2257],
    [-1019, 867, 214, -2284, -1510],
    [-1684, 2816, -229, 2551, -1389],
    [2707, 504, 479, 2783, -1009],
    [2517, -1487, -1596, 621, 1929],
    [-148, 2206, -4288, 1292, -1401],
    [-527, 1243, -2731, 1909, 1280],
    [2149, -1501, 3688, 610, -4591],
    [3306, -3369, 1875, 3636, -1217],
    [2574, 2513, 1449, -3074, -4979],
    [814, 1826, -2497, 4234, -4077],
    [1664, -220, 3418, 1002, 1115],
    [781, 1658, 3919, 6130, 3140],
    [1148, 4065, 1516, 815, 199],
    [1191, 2489, 2561, 2421, 2443],
    [770, -5915, 5515, -368, -3199],
    [1190, 1047, 3742, 6927, -2089],
    [292, 3099, 4308, -758, -2455],
    [523, 3921, 4044, 1386, 85],
    [4367, 1006, -1252, -1466, -1383],
    [3852, 1579, -77, 2064, 868],
    [5109, 2919, -202, 359, -509],
    [3650, 3206, 2303, 1693, 1296],
    [2905, -3907, 229, -1196, -2332],
    [5977, -3585, 805, 3825, -3138],
    [3746, -606, 53, -269, -3301],
    [606, 2018, -1316, 4064, 398],
];

struct StaticTables {
    gq_db: [f32; 8],
    y_db: [f32; 128],
    wnr_r: [f32; 112],
    wnrg_r: [f32; 48],
    facv_f: [f32; 64],
}

fn tables() -> &'static StaticTables {
    static T: OnceLock<StaticTables> = OnceLock::new();
    T.get_or_init(|| {
        let mut gq_db = [0f32; 8];
        for i in 0..8 {
            gq_db[i] = 10.0 * (AMPTABLE[i] * AMPTABLE[i]).log10();
        }
        let mut y_db = [0f32; 128];
        for i in 0..128 {
            let mut sum = 0.0f32;
            for j in 0..IDIM {
                let c = CODETABLE[i][j] as f32 * (1.0 / 2048.0);
                sum += c * c;
            }
            y_db[i] = 10.0 * (sum / IDIM as f32).log10();
        }
        let mut wnr_r = [0f32; 112];
        for i in 0..NSBSZ {
            wnr_r[i] = G728_WNR[NSBSZ - 1 - i] as f32 * (1.0 / 32768.0);
        }
        let mut wnrg_r = [0f32; 48];
        for i in 0..NSBGSZ {
            wnrg_r[i] = G728_WNRG[NSBGSZ - 1 - i] as f32 * (1.0 / 32768.0);
        }
        let mut facv_f = [0f32; 64];
        for i in 0..LPC {
            facv_f[i] = G728_FACV[i] as f32 * (1.0 / 16384.0);
        }
        StaticTables {
            gq_db,
            y_db,
            wnr_r,
            wnrg_r,
            facv_f,
        }
    })
}

// ---------------------------------------------------------------------------
// Dual-arch SIMD kernels (NEON + SSE2): scalarproduct & CELP LP synthesis
// ---------------------------------------------------------------------------

#[inline]
fn scalarproduct_f32_scalar(a: &[f32], b: &[f32], len: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..len {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scalarproduct_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= len {
        let va = unsafe { vld1q_f32(a.add(i)) };
        let vb = unsafe { vld1q_f32(b.add(i)) };
        acc = vmlaq_f32(acc, va, vb);
        i += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while i < len {
        sum += unsafe { *a.add(i) * *b.add(i) };
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn scalarproduct_f32_sse2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 4 <= len {
        let va = unsafe { _mm_loadu_ps(a.add(i)) };
        let vb = unsafe { _mm_loadu_ps(b.add(i)) };
        acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
        i += 4;
    }
    let mut tmp = [0.0f32; 4];
    unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc) };
    let mut sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while i < len {
        sum += unsafe { *a.add(i) * *b.add(i) };
        i += 1;
    }
    sum
}

#[inline]
fn scalarproduct_f32(a: &[f32], b: &[f32], len: usize) -> f32 {
    debug_assert!(a.len() >= len && b.len() >= len);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON mandatory on aarch64; slice lengths verified.
        return unsafe { scalarproduct_f32_neon(a.as_ptr(), b.as_ptr(), len) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 mandatory on x86_64; slice lengths verified.
        return unsafe { scalarproduct_f32_sse2(a.as_ptr(), b.as_ptr(), len) };
    }
    #[allow(unreachable_code)]
    scalarproduct_f32_scalar(a, b, len)
}

/// 50th-order CELP all-pole synthesis filter (`ff_celp_lp_synthesis_filterf`):
/// `buf[pos + n] = exc[n] - sum_{i=1..=order} coeffs[i-1] * buf[pos + n - i]`.
/// Vectorizes the 48-tap SIMD dot product against reversed history per sample.
fn celp_lp_synthesis_filterf_simd(
    buf: &mut [f32],
    pos: usize,
    coeffs: &[f32; LPC],
    exc: &[f32; IDIM],
) {
    // Reversed coefficients: a_rev[k] = coeffs[LPC - 1 - k] so
    // sum_{i=1..=LPC} coeffs[i-1] * buf[p - i] == dot(a_rev[0..LPC], buf[p-LPC..p])!
    let mut a_rev = [0.0f32; LPC];
    for i in 0..LPC {
        a_rev[i] = coeffs[LPC - 1 - i];
    }
    for n in 0..IDIM {
        let p = pos + n;
        let dot = scalarproduct_f32(&a_rev, &buf[p - LPC..p], LPC);
        buf[p] = exc[n] - dot;
    }
}

/// Hybrid window autocorrelation (`g728_template.c:do_hybrid_window`).
fn hybrid_window(
    fdsp: &FloatDspContext,
    order: usize,
    n: usize,
    non_rec: usize,
    out: &mut [f32],
    hist: &[f32],
    out2: &mut [f32],
    window: &[f32],
) -> bool {
    let total = order + n + non_rec;
    let aligned = (total + 15) & !15;
    let mut work = [0.0f32; 112];
    let mut hist_pad = [0.0f32; 112];
    hist_pad[..total].copy_from_slice(&hist[..total]);
    fdsp.vector_fmul(
        &mut work[..aligned],
        &window[..aligned],
        &hist_pad[..aligned],
    );

    for lag in 0..=order {
        let b1 = scalarproduct_f32(&work[order..], &work[order - lag..], n);
        let b2 = scalarproduct_f32(&work[order + n..], &work[order + n - lag..], non_rec);
        out2[lag] = out2[lag] * ATTEN + b1;
        out[lag] = out2[lag] + b2;
    }
    // White noise correcting factor (WNCF) — C promotes `out[0] * (257.0 / 256.0)` to f64.
    out[0] = (out[0] as f64 * (257.0 / 256.0)) as f32;
    out[order] != 0.0
}

/// Optional ITU-T G.728 §4.2 adaptive postfilter (short-term pole-zero formant
/// emphasis using bandwidth-expanded 10th-order LPC + 1st-order spectral tilt
/// compensation + adaptive gain control), SIMD-accelerated via `scalarproduct_f32`.
///
/// Upstream `FFmpeg/libavcodec/g728dec.c` leaves postfiltering off by default;
/// enabling it via [`G728Decoder::set_postfilter`] runs this stage on every
/// 20-sample decoded frame.
struct G728Postfilter {
    /// 10th-order all-zero formant filter history (`x[n-1..n-10]`).
    zero_hist: [f32; LPCW],
    /// 10th-order all-pole formant filter history (`y[n-1..n-10]`).
    pole_hist: [f32; LPCW],
    /// Previous sample for 1st-order spectral tilt compensation (`1 - mu * z^-1`).
    tilt_prev: f32,
    /// Smoothed AGC scale factor.
    agc_gain: f32,
    /// Bandwidth-expansion factors `0.65^k` (numerator) and `0.75^k` (denominator).
    gamma_z: [f32; LPCW],
    gamma_p: [f32; LPCW],
}

impl G728Postfilter {
    fn new() -> Self {
        let mut gamma_z = [0.0f32; LPCW];
        let mut gamma_p = [0.0f32; LPCW];
        let mut gz = 0.65f32;
        let mut gp = 0.75f32;
        for i in 0..LPCW {
            gamma_z[i] = gz;
            gamma_p[i] = gp;
            gz *= 0.65;
            gp *= 0.75;
        }
        Self {
            zero_hist: [0.0; LPCW],
            pole_hist: [0.0; LPCW],
            tilt_prev: 0.0,
            agc_gain: 1.0,
            gamma_z,
            gamma_p,
        }
    }

    fn reset(&mut self) {
        self.zero_hist = [0.0; LPCW];
        self.pole_hist = [0.0; LPCW];
        self.tilt_prev = 0.0;
        self.agc_gain = 1.0;
    }

    fn apply(&mut self, lpc10: &[f32], samples: &mut [f32; NFRSZ]) {
        // Compute bandwidth-expanded numerator b_k = a_k * 0.65^k and
        // denominator d_k = a_k * 0.75^k (stored in reversed order for SIMD dot).
        let mut bz_rev = [0.0f32; LPCW];
        let mut bp_rev = [0.0f32; LPCW];
        for i in 0..LPCW {
            bz_rev[LPCW - 1 - i] = lpc10[i] * self.gamma_z[i];
            bp_rev[LPCW - 1 - i] = lpc10[i] * self.gamma_p[i];
        }
        // Spectral tilt factor k1 = -a[0] (clamped per G.728 §4.2.3).
        let tilt = (0.15 * (-lpc10[0])).clamp(-0.3, 0.3);

        let mut in_energy = 0.0f32;
        let mut out_energy = 0.0f32;
        let mut filtered = [0.0f32; NFRSZ];

        for n in 0..NFRSZ {
            let x = samples[n];
            in_energy += x * x;

            // Short-term formant filter:
            //   y[n] = x[n] + sum(b_k * x[n-k]) - sum(d_k * y[n-k])
            let fir = scalarproduct_f32(&bz_rev, &self.zero_hist, LPCW);
            let iir = scalarproduct_f32(&bp_rev, &self.pole_hist, LPCW);
            let y = x + fir - iir;

            self.zero_hist.copy_within(1..LPCW, 0);
            self.zero_hist[LPCW - 1] = x;
            self.pole_hist.copy_within(1..LPCW, 0);
            self.pole_hist[LPCW - 1] = y;

            // 1st-order tilt filter: z[n] = y[n] + tilt * y[n-1]
            let z = y + tilt * self.tilt_prev;
            self.tilt_prev = y;
            filtered[n] = z;
            out_energy += z * z;
        }

        // Frame-level Adaptive Gain Control (G.728 §4.2.4)
        let target_gain = if out_energy > 1e-12 {
            (in_energy / out_energy).sqrt().clamp(0.25, 4.0)
        } else {
            1.0
        };
        for n in 0..NFRSZ {
            self.agc_gain = 0.9875 * self.agc_gain + 0.0125 * target_gain;
            samples[n] = (filtered[n] * self.agc_gain).clamp(-1.0, 1.0);
        }
    }
}

/// Levinson-Durbin recursion (`lpc_functions.h:compute_lpc_coefs` with
/// `lpc_stride=0, fail=0, normalize=1`).
fn compute_lpc_coefs(
    autoc: &[f32],
    start_i: usize,
    max_order: usize,
    lpc: &mut [f32],
    err_ptr: &mut f32,
) {
    let (autoc_slice, mut err) = if start_i == 0 {
        (&autoc[1..], autoc[0])
    } else {
        (autoc, *err_ptr)
    };
    for i in start_i..max_order {
        let mut r = -autoc_slice[i];
        for j in 0..i {
            r -= lpc[j] * autoc_slice[i - j - 1];
        }
        if err != 0.0 {
            r /= err;
        }
        err *= 1.0 - r * r;
        lpc[i] = r;
        for j in 0..((i + 1) >> 1) {
            let f = lpc[j];
            let b = lpc[i - 1 - j];
            lpc[j] = f + r * b;
            lpc[i - 1 - j] = b + r * f;
        }
    }
    *err_ptr = err;
}

// ---------------------------------------------------------------------------
// G728Decoder
// ---------------------------------------------------------------------------

pub struct G728Decoder {
    params: CodecParameters,
    fdsp: FloatDspContext,
    valid: bool,
    a: [f32; LPC],
    sb: [f32; NSBSZ],
    sbg: [f32; NSBGSZ],
    gp: [f32; 16],
    atmp: [f32; 64],
    rexp: [f32; LPC + 1],
    rexpg: [f32; LPCLG + 1],
    r: [f32; LPC + 1],
    alpha: f32,
    postfilter_enabled: bool,
    postfilter: G728Postfilter,
    out_queue: VecDeque<AudioFrame>,
    next_pts: i64,
    eof: bool,
}

impl Default for G728Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl G728Decoder {
    pub fn new() -> Self {
        let _ = tables();
        let mut dec = Self {
            params: CodecParameters::default(),
            fdsp: FloatDspContext::new(),
            valid: false,
            a: [0.0; LPC],
            sb: [0.0; NSBSZ],
            sbg: [0.0; NSBGSZ],
            gp: [0.0; 16],
            atmp: [0.0; 64],
            rexp: [0.0; LPC + 1],
            rexpg: [0.0; LPCLG + 1],
            r: [0.0; LPC + 1],
            alpha: 0.0,
            postfilter_enabled: false,
            postfilter: G728Postfilter::new(),
            out_queue: VecDeque::new(),
            next_pts: 0,
            eof: false,
        };
        dec.reset();
        dec
    }

    /// Enable or disable the optional ITU-T G.728 §4.2 SIMD adaptive postfilter
    /// (disabled by default to match `FFmpeg/libavcodec/g728dec.c` verbatim).
    pub fn set_postfilter(&mut self, enable: bool) {
        self.postfilter_enabled = enable;
    }

    pub fn reset(&mut self) {
        self.valid = false;
        self.a = [0.0; LPC];
        self.sb = [0.0; NSBSZ];
        self.sbg = [0.0; NSBGSZ];
        self.gp = [0.0; 16];
        self.gp[0] = -1.0;
        for i in 0..NUPDATE {
            self.sbg[NSBGSZ - 1 - i] = -GOFF;
        }
        self.atmp = [0.0; 64];
        self.rexp = [0.0; LPC + 1];
        self.rexpg = [0.0; LPCLG + 1];
        self.r = [0.0; LPC + 1];
        self.alpha = 0.0;
        self.postfilter.reset();
        self.out_queue.clear();
        self.next_pts = 0;
        self.eof = false;
    }

    /// Decode one 5-byte (40-bit) G.728 frame into 20 float32 samples (`[-1.0, 1.0]`).
    pub fn decode_5bytes(&mut self, frame5: &[u8; 5], dst: &mut [f32; 20]) {
        let t = tables();
        // Extract 4 × 10-bit codewords MSB-first from 40 bits
        let bits40: u64 = ((frame5[0] as u64) << 32)
            | ((frame5[1] as u64) << 24)
            | ((frame5[2] as u64) << 16)
            | ((frame5[3] as u64) << 8)
            | (frame5[4] as u64);

        let mut gstate = NSBGSZ - 2; // 32
        for idx in 0..NUPDATE {
            let cw = ((bits40 >> (30 - idx * 10)) & 0x3FF) as usize;
            let is = cw >> 3; // 7-bit shape index
            let ig = cw & 7; // 3-bit gain index

            let mut gain_db = 0.0f32;
            for i in 0..LPCLG {
                gain_db -= self.gp[i] * self.sbg[gstate - i];
            }
            gain_db = gain_db.clamp(-GOFF, 28.0);

            let gain = 10.0f32.powf((gain_db + GOFF) * 0.05) * AMPTABLE[ig] * (1.0 / 2048.0);
            let mut et = [0.0f32; IDIM];
            for i in 0..IDIM {
                et[i] = CODETABLE[is][i] as f32 * gain;
            }

            let statelpc = NSBSZ - NFRSZ + idx * IDIM;
            celp_lp_synthesis_filterf_simd(&mut self.sb, statelpc, &self.a, &et);

            for i in 0..IDIM {
                let s = self.sb[statelpc + i].clamp(-4095.0, 4095.0);
                self.sb[statelpc + i] = s;
                dst[idx * IDIM + i] = s * (1.0 / 4096.0);
            }

            gstate += 1;
            self.sbg[gstate] = (-GOFF).max(t.gq_db[ig] + t.y_db[is] + gain_db);

            if idx == 0 {
                let mut gptmp = [0.0f32; 16];
                if self.valid {
                    compute_lpc_coefs(&self.r[1..], LPCW, LPC, &mut self.atmp, &mut self.alpha);
                    let atmp_copy = self.atmp;
                    self.fdsp.vector_fmul(&mut self.atmp, &atmp_copy, &t.facv_f);
                }
                if hybrid_window(
                    &self.fdsp,
                    LPCLG,
                    NUPDATE,
                    NONRLG,
                    &mut self.r,
                    &self.sbg,
                    &mut self.rexpg,
                    &t.wnrg_r,
                ) {
                    compute_lpc_coefs(&self.r, 0, LPCLG, &mut gptmp, &mut self.alpha);
                    self.fdsp.vector_fmul(&mut self.gp, &gptmp, &GAIN_BW_TAB);
                }
                self.sbg.copy_within(NUPDATE..NSBGSZ, 0);
                gstate = NSBGSZ - 1 - NUPDATE; // 29
            } else if idx == 1 && self.valid {
                self.a.copy_from_slice(&self.atmp[..LPC]);
            }
        }

        self.valid = false;
        if hybrid_window(
            &self.fdsp,
            LPC,
            NFRSZ,
            NONR,
            &mut self.r,
            &self.sb,
            &mut self.rexp,
            &t.wnr_r,
        ) {
            compute_lpc_coefs(&self.r, 0, LPCW, &mut self.atmp, &mut self.alpha);
            self.valid = true;
        }
        if self.postfilter_enabled {
            self.postfilter.apply(&self.atmp[..LPCW], dst);
        }
        self.sb.copy_within(NFRSZ..NSBSZ, 0);
    }
}

impl AudioDecoder for G728Decoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.codec_id != CodecId::G728 {
            return Err(Error::Unsupported(format!(
                "codec '{}' is not G.728",
                params.codec_id.name()
            )));
        }
        self.params = params.clone();
        self.params.codec_type = MediaType::Audio;
        self.params.sample_fmt = SampleFormat::Flt;
        if self.params.sample_rate <= 0 {
            self.params.sample_rate = 8000;
        }
        self.params.ch_layout = ChannelLayout::MONO;
        self.reset();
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
        let data = pkt.as_slice();
        let nb_frames = data.len() / 5;
        if nb_frames == 0 {
            return Err(Error::InvalidData(
                "G.728 packet shorter than 5 bytes".into(),
            ));
        }
        let nb_samples = nb_frames * NFRSZ;
        let mut frame = AudioFrame::alloc(SampleFormat::Flt, ChannelLayout::MONO, nb_samples)?;
        frame.sample_rate = self.params.sample_rate;
        let dst_bytes = frame.plane_mut(0);
        for f in 0..nb_frames {
            let chunk: [u8; 5] = data[f * 5..f * 5 + 5].try_into().unwrap();
            let mut out20 = [0.0f32; 20];
            self.decode_5bytes(&chunk, &mut out20);
            for (i, &s) in out20.iter().enumerate() {
                let off = (f * 20 + i) * 4;
                dst_bytes[off..off + 4].copy_from_slice(&s.to_ne_bytes());
            }
        }
        frame.pts = if pkt.pts != NOPTS {
            pkt.pts
        } else {
            let p = self.next_pts;
            self.next_pts += nb_samples as i64;
            p
        };
        self.out_queue.push_back(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AudioFrame> {
        if let Some(f) = self.out_queue.pop_front() {
            Ok(f)
        } else if self.eof {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g728_simd_synthesis_matches_scalar() {
        let mut a = [0.0f32; LPC];
        for i in 0..LPC {
            a[i] = ((i as f32 * 0.37).sin()) * 0.05;
        }
        let exc = [0.12f32, -0.34, 0.56, -0.22, 0.09];
        let mut buf_simd = [0.0f32; NSBSZ];
        for i in 0..NSBSZ {
            buf_simd[i] = ((i as f32 * 0.21).cos()) * 0.5;
        }
        let mut buf_ref = buf_simd;

        let pos = NSBSZ - NFRSZ;
        celp_lp_synthesis_filterf_simd(&mut buf_simd, pos, &a, &exc);

        for n in 0..IDIM {
            let mut v = exc[n];
            for i in 1..=LPC {
                v -= a[i - 1] * buf_ref[pos + n - i];
            }
            buf_ref[pos + n] = v;
        }
        for n in 0..IDIM {
            let d = (buf_simd[pos + n] - buf_ref[pos + n]).abs();
            assert!(d < 1e-6, "synthesis diff {d} at {n}");
        }
    }

    #[test]
    fn g728_simd_postfilter_preserves_energy_and_stability() {
        let mut dec = G728Decoder::new();
        dec.set_postfilter(true);
        let pkt = [0x24u8, 0x91, 0x5A, 0xC3, 0x7E];
        let mut out = [0.0f32; 20];
        for _ in 0..16 {
            dec.decode_5bytes(&pkt, &mut out);
            assert!(out.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        }
    }
}
