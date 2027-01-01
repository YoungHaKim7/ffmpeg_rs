//! Pure-Rust AV1 OBU, Sequence Header, Frame Header, Global Motion, Metadata,
//! and Tile Group parser — port of `FFmpeg/libavcodec/{av1.h, av1_parse.{h,c},
//! cbs_av1.{h,c}, cbs_av1_syntax_template.c, av1dec.c}`.

use crate::{
    fferror::{Error, Result},
    util::{
        color::{ColorPrimaries, ColorRange, ColorSpace, ColorTrc},
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

struct BitReader<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }

    fn bits_read(&self) -> usize {
        self.bit_pos
    }

    fn get_bit(&mut self) -> Result<u32> {
        let byte = self.bit_pos >> 3;
        if byte >= self.buf.len() {
            return Err(Error::InvalidData("AV1 bitstream truncated".into()));
        }
        let bit = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(u32::from((self.buf[byte] >> bit) & 1))
    }

    fn get_bits(&mut self, n: usize) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        let mut val = 0u32;
        for _ in 0..n {
            val = (val << 1) | self.get_bit()?;
        }
        Ok(val)
    }
}

// OBU types (AV1 spec §6.2.2, `av1.h`).
pub const AV1_OBU_SEQUENCE_HEADER: u8 = 1;
pub const AV1_OBU_TEMPORAL_DELIMITER: u8 = 2;
pub const AV1_OBU_FRAME_HEADER: u8 = 3;
pub const AV1_OBU_TILE_GROUP: u8 = 4;
pub const AV1_OBU_METADATA: u8 = 5;
pub const AV1_OBU_FRAME: u8 = 6;
pub const AV1_OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub const AV1_OBU_TILE_LIST: u8 = 8;
pub const AV1_OBU_PADDING: u8 = 15;

// Metadata types (§6.7.1).
pub const AV1_METADATA_TYPE_HDR_CLL: u64 = 1;
pub const AV1_METADATA_TYPE_HDR_MDCV: u64 = 2;
pub const AV1_METADATA_TYPE_SCALABILITY: u64 = 3;
pub const AV1_METADATA_TYPE_ITUT_T35: u64 = 4;
pub const AV1_METADATA_TYPE_TIMECODE: u64 = 5;

// Frame types (§6.8.2).
pub const AV1_FRAME_KEY: u8 = 0;
pub const AV1_FRAME_INTER: u8 = 1;
pub const AV1_FRAME_INTRA_ONLY: u8 = 2;
pub const AV1_FRAME_SWITCH: u8 = 3;

// Reference frame indices (§6.10.24).
pub const AV1_REF_FRAME_NONE: i8 = -1;
pub const AV1_REF_FRAME_INTRA: usize = 0;
pub const AV1_REF_FRAME_LAST: usize = 1;
pub const AV1_REF_FRAME_LAST2: usize = 2;
pub const AV1_REF_FRAME_LAST3: usize = 3;
pub const AV1_REF_FRAME_GOLDEN: usize = 4;
pub const AV1_REF_FRAME_BWDREF: usize = 5;
pub const AV1_REF_FRAME_ALTREF2: usize = 6;
pub const AV1_REF_FRAME_ALTREF: usize = 7;

// Constants (§3, `av1.h`).
pub const AV1_MAX_OPERATING_POINTS: usize = 32;
pub const AV1_MAX_TILE_WIDTH: usize = 4096;
pub const AV1_MAX_TILE_AREA: usize = 4096 * 2304;
pub const AV1_MAX_TILE_ROWS: usize = 64;
pub const AV1_MAX_TILE_COLS: usize = 64;
pub const AV1_NUM_REF_FRAMES: usize = 8;
pub const AV1_REFS_PER_FRAME: usize = 7;
pub const AV1_TOTAL_REFS_PER_FRAME: usize = 8;
pub const AV1_PRIMARY_REF_NONE: u8 = 7;
pub const AV1_MAX_SEGMENTS: usize = 8;
pub const AV1_SEG_LVL_MAX: usize = 8;
pub const AV1_SEG_LVL_ALT_Q: usize = 0;
pub const AV1_SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
pub const AV1_SELECT_INTEGER_MV: u8 = 2;
pub const AV1_SUPERRES_NUM: u32 = 8;
pub const AV1_SUPERRES_DENOM_MIN: u32 = 9;
pub const AV1_INTERPOLATION_FILTER_SWITCHABLE: u8 = 4;

pub const AV1_GM_ABS_ALPHA_BITS: u32 = 12;
pub const AV1_GM_ALPHA_PREC_BITS: u32 = 15;
pub const AV1_GM_ABS_TRANS_ONLY_BITS: u32 = 9;
pub const AV1_GM_TRANS_ONLY_PREC_BITS: u32 = 3;
pub const AV1_GM_ABS_TRANS_BITS: u32 = 12;
pub const AV1_GM_TRANS_PREC_BITS: u32 = 6;
pub const AV1_WARPEDMODEL_PREC_BITS: u32 = 16;

pub const AV1_WARP_MODEL_IDENTITY: u8 = 0;
pub const AV1_WARP_MODEL_TRANSLATION: u8 = 1;
pub const AV1_WARP_MODEL_ROTZOOM: u8 = 2;
pub const AV1_WARP_MODEL_AFFINE: u8 = 3;

pub const AV1_RESTORE_NONE: u8 = 0;
pub const AV1_RESTORE_WIENER: u8 = 1;
pub const AV1_RESTORE_SGRPROJ: u8 = 2;
pub const AV1_RESTORE_SWITCHABLE: u8 = 3;

pub const AV1_ONLY_4X4: u8 = 0;
pub const AV1_TX_MODE_LARGEST: u8 = 1;
pub const AV1_TX_MODE_SELECT: u8 = 2;

pub const AV1_CSP_UNKNOWN: u8 = 0;
pub const AV1_CSP_VERTICAL: u8 = 1;
pub const AV1_CSP_COLOCATED: u8 = 2;

pub const AV1_SCALABILITY_SS: u8 = 14;

/// `Div_Lut` table from AV1 spec §7.11.3.7 and `av1dec.c`.
pub const AV1_DIV_LUT: [u16; 257] = [
    16384, 16320, 16257, 16194, 16132, 16070, 16009, 15948, 15888, 15828, 15768, 15709, 15650,
    15592, 15534, 15477, 15420, 15364, 15308, 15252, 15197, 15142, 15087, 15033, 14980, 14926,
    14873, 14821, 14769, 14717, 14665, 14614, 14564, 14513, 14463, 14413, 14364, 14315, 14266,
    14218, 14170, 14122, 14075, 14028, 13981, 13935, 13888, 13843, 13797, 13752, 13707, 13662,
    13618, 13574, 13530, 13487, 13443, 13400, 13358, 13315, 13273, 13231, 13190, 13148, 13107,
    13066, 13026, 12985, 12945, 12906, 12866, 12827, 12788, 12749, 12710, 12672, 12633, 12596,
    12558, 12520, 12483, 12446, 12409, 12373, 12336, 12300, 12264, 12228, 12193, 12157, 12122,
    12087, 12053, 12018, 11984, 11950, 11916, 11882, 11848, 11815, 11782, 11749, 11716, 11683,
    11651, 11619, 11586, 11555, 11523, 11491, 11460, 11429, 11398, 11367, 11336, 11305, 11275,
    11245, 11215, 11185, 11155, 11125, 11096, 11067, 11038, 11009, 10980, 10951, 10923, 10894,
    10866, 10838, 10810, 10782, 10755, 10727, 10700, 10673, 10645, 10618, 10592, 10565, 10538,
    10512, 10486, 10460, 10434, 10408, 10382, 10356, 10331, 10305, 10280, 10255, 10230, 10205,
    10180, 10156, 10131, 10107, 10082, 10058, 10034, 10010, 9986, 9963, 9939, 9916, 9892, 9869,
    9846, 9823, 9800, 9777, 9754, 9732, 9709, 9687, 9664, 9642, 9620, 9598, 9576, 9554, 9533, 9511,
    9489, 9468, 9447, 9425, 9404, 9383, 9362, 9341, 9321, 9300, 9279, 9259, 9239, 9218, 9198, 9178,
    9158, 9138, 9118, 9098, 9079, 9059, 9039, 9020, 9001, 8981, 8962, 8943, 8924, 8905, 8886, 8867,
    8849, 8830, 8812, 8793, 8775, 8756, 8738, 8720, 8702, 8684, 8666, 8648, 8630, 8613, 8595, 8577,
    8560, 8542, 8525, 8508, 8490, 8473, 8456, 8439, 8422, 8405, 8389, 8372, 8355, 8339, 8322, 8306,
    8289, 8273, 8257, 8240, 8224, 8208, 8192,
];

/// Extracted raw OBU slice — port of `AV1OBU` (`av1_parse.h`).
#[derive(Clone, Copy, Debug)]
pub struct Av1Obu<'a> {
    pub obu_type: u8,
    pub temporal_id: u8,
    pub spatial_id: u8,
    pub data: &'a [u8],
    pub size_bits: usize,
    pub raw: &'a [u8],
}

/// Extract a single OBU from `buf` (`ff_av1_extract_obu` + `parse_obu_header`).
pub fn extract_obu(buf: &[u8]) -> Result<(Av1Obu<'_>, usize)> {
    if buf.is_empty() {
        return Err(Error::InvalidData("empty AV1 OBU buffer".into()));
    }
    let header = buf[0];
    if (header & 0x80) != 0 {
        return Err(Error::InvalidData("AV1 OBU forbidden bit set".into()));
    }
    let obu_type = (header >> 3) & 0x0f;
    let extension_flag = (header & 0x04) != 0;
    let has_size_flag = (header & 0x02) != 0;

    let mut pos = 1usize;
    let (temporal_id, spatial_id) = if extension_flag {
        if pos >= buf.len() {
            return Err(Error::InvalidData(
                "truncated AV1 OBU extension header".into(),
            ));
        }
        let ext = buf[pos];
        pos += 1;
        ((ext >> 5) & 0x07, (ext >> 3) & 0x03)
    } else {
        (0, 0)
    };

    let obu_size = if has_size_flag {
        let mut val: u64 = 0;
        let mut ok = false;
        for i in 0..8 {
            if pos >= buf.len() {
                return Err(Error::InvalidData("truncated AV1 OBU leb128 size".into()));
            }
            let b = buf[pos];
            pos += 1;
            val |= u64::from(b & 0x7f) << (i * 7);
            if (b & 0x80) == 0 {
                ok = true;
                break;
            }
        }
        if !ok || val > u64::from(u32::MAX) {
            return Err(Error::InvalidData("invalid AV1 OBU leb128 size".into()));
        }
        val as usize
    } else {
        buf.len() - pos
    };

    let total = pos
        .checked_add(obu_size)
        .ok_or_else(|| Error::InvalidData("AV1 OBU size overflow".into()))?;
    if total > buf.len() {
        return Err(Error::InvalidData("AV1 OBU extends past buffer".into()));
    }
    let payload = &buf[pos..total];
    let size_bits = obu_bit_length(payload, obu_type);
    Ok((
        Av1Obu {
            obu_type,
            temporal_id,
            spatial_id,
            data: payload,
            size_bits,
            raw: &buf[..total],
        },
        total,
    ))
}

/// Port of `get_obu_bit_length` (`av1_parse.h`).
pub fn obu_bit_length(buf: &[u8], obu_type: u8) -> usize {
    if matches!(
        obu_type,
        AV1_OBU_TILE_GROUP | AV1_OBU_TILE_LIST | AV1_OBU_FRAME
    ) {
        return buf.len() * 8;
    }
    let mut size = buf.len();
    while size > 0 && buf[size - 1] == 0 {
        size -= 1;
    }
    if size == 0 {
        return 0;
    }
    let v = buf[size - 1];
    size * 8 - (v.trailing_zeros() as usize + 1)
}

/// Split an AV1 packet into its constituent OBUs (`ff_av1_packet_split`).
pub fn split_obus(buf: &[u8]) -> Result<Vec<Av1Obu<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        let (obu, consumed) = extract_obu(&buf[pos..])?;
        pos += consumed;
        if obu.size_bits == 0
            && obu.obu_type != AV1_OBU_TEMPORAL_DELIMITER
            && obu.obu_type != AV1_OBU_PADDING
        {
            continue;
        }
        out.push(obu);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Av1ColorConfig {
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub mono_chrome: bool,
    pub bit_depth: u8,
    pub num_planes: u8,
    pub color_description_present: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: bool,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: bool,
}

impl Av1ColorConfig {
    /// Map the AV1 color configuration to an `ffmpeg_rs` [`PixelFormat`].
    pub fn pixel_format(&self) -> Option<PixelFormat> {
        if self.mono_chrome {
            return match self.bit_depth {
                8 => Some(PixelFormat::Gray8),
                _ => None,
            };
        }
        if self.subsampling_x == 0
            && self.subsampling_y == 0
            && self.matrix_coefficients == 0
            && self.bit_depth == 8
        {
            return Some(PixelFormat::Gbrp);
        }
        match (self.subsampling_x, self.subsampling_y, self.bit_depth) {
            (1, 1, 8) => Some(PixelFormat::Yuv420p),
            (1, 1, 10) => Some(PixelFormat::Yuv420p10le),
            (1, 0, 8) => Some(PixelFormat::Yuv422p),
            (1, 0, 10) => Some(PixelFormat::Yuv422p10le),
            (0, 0, 8) => Some(PixelFormat::Yuv444p),
            (0, 0, 10) => Some(PixelFormat::Yuv444p10le),
            _ => None,
        }
    }

    pub fn color_primaries_enum(&self) -> ColorPrimaries {
        ColorPrimaries::from_av(self.color_primaries)
    }

    pub fn color_trc_enum(&self) -> ColorTrc {
        ColorTrc::from_av(self.transfer_characteristics)
    }

    pub fn color_space_enum(&self) -> ColorSpace {
        ColorSpace::from_av(self.matrix_coefficients)
    }

    pub fn color_range_enum(&self) -> ColorRange {
        if self.color_range {
            ColorRange::Jpeg
        } else {
            ColorRange::Mpeg
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Av1TimingInfo {
    pub num_units_in_display_tick: u32,
    pub time_scale: u32,
    pub equal_picture_interval: bool,
    pub num_ticks_per_picture_minus_1: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Av1DecoderModelInfo {
    pub buffer_delay_length_minus_1: u8,
    pub num_units_in_decoding_tick: u32,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
}

#[derive(Clone, Debug)]
pub struct Av1SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub timing_info_present: bool,
    pub decoder_model_info_present: bool,
    pub initial_display_delay_present: bool,
    pub operating_points_cnt_minus_1: u8,
    pub timing_info: Av1TimingInfo,
    pub decoder_model_info: Av1DecoderModelInfo,
    pub operating_point_idc: [u16; AV1_MAX_OPERATING_POINTS],
    pub seq_level_idx: [u8; AV1_MAX_OPERATING_POINTS],
    pub seq_tier: [u8; AV1_MAX_OPERATING_POINTS],
    pub decoder_model_present_for_this_op: [bool; AV1_MAX_OPERATING_POINTS],
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width_minus_1: u16,
    pub max_frame_height_minus_1: u16,
    pub frame_id_numbers_present: bool,
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,
    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    pub enable_order_hint: bool,
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    pub seq_force_screen_content_tools: u8,
    pub seq_force_integer_mv: u8,
    pub order_hint_bits_minus_1: u8,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub color_config: Av1ColorConfig,
    pub film_grain_params_present: bool,
}

impl Default for Av1SequenceHeader {
    fn default() -> Self {
        Self {
            seq_profile: 0,
            still_picture: false,
            reduced_still_picture_header: false,
            timing_info_present: false,
            decoder_model_info_present: false,
            initial_display_delay_present: false,
            operating_points_cnt_minus_1: 0,
            timing_info: Av1TimingInfo::default(),
            decoder_model_info: Av1DecoderModelInfo::default(),
            operating_point_idc: [0; AV1_MAX_OPERATING_POINTS],
            seq_level_idx: [0; AV1_MAX_OPERATING_POINTS],
            seq_tier: [0; AV1_MAX_OPERATING_POINTS],
            decoder_model_present_for_this_op: [false; AV1_MAX_OPERATING_POINTS],
            frame_width_bits_minus_1: 0,
            frame_height_bits_minus_1: 0,
            max_frame_width_minus_1: 0,
            max_frame_height_minus_1: 0,
            frame_id_numbers_present: false,
            delta_frame_id_length_minus_2: 0,
            additional_frame_id_length_minus_1: 0,
            use_128x128_superblock: false,
            enable_filter_intra: false,
            enable_intra_edge_filter: false,
            enable_interintra_compound: false,
            enable_masked_compound: false,
            enable_warped_motion: false,
            enable_dual_filter: false,
            enable_order_hint: false,
            enable_jnt_comp: false,
            enable_ref_frame_mvs: false,
            seq_force_screen_content_tools: AV1_SELECT_SCREEN_CONTENT_TOOLS,
            seq_force_integer_mv: AV1_SELECT_INTEGER_MV,
            order_hint_bits_minus_1: 0,
            enable_superres: false,
            enable_cdef: false,
            enable_restoration: false,
            color_config: Av1ColorConfig::default(),
            film_grain_params_present: false,
        }
    }
}

impl Av1SequenceHeader {
    pub fn max_width(&self) -> u32 {
        u32::from(self.max_frame_width_minus_1) + 1
    }

    pub fn max_height(&self) -> u32 {
        u32::from(self.max_frame_height_minus_1) + 1
    }

    /// Port of `ff_av1_framerate` (`av1_parse.c`).
    pub fn framerate(&self) -> Rational {
        if !self.timing_info_present || !self.timing_info.equal_picture_interval {
            return Rational::new(0, 1);
        }
        let ticks = i64::from(self.timing_info.num_ticks_per_picture_minus_1) + 1;
        let units = i64::from(self.timing_info.num_units_in_display_tick);
        let scale = i64::from(self.timing_info.time_scale);
        if ticks > 0
            && units > 0
            && scale > 0
            && let Some(den) = units.checked_mul(ticks)
        {
            return Rational::reduce(scale, den, i64::from(i32::MAX)).0;
        }
        Rational::new(0, 1)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Av1FilmGrainParams {
    pub apply_grain: bool,
    pub grain_seed: u16,
    pub update_grain: bool,
    pub film_grain_params_ref_idx: u8,
    pub num_y_points: u8,
    pub num_cb_points: u8,
    pub num_cr_points: u8,
    pub chroma_scaling_from_luma: bool,
    pub grain_scaling_minus_8: u8,
    pub ar_coeff_lag: u8,
    pub ar_coeff_shift_minus_6: u8,
    pub grain_scale_shift: u8,
    pub overlap_flag: bool,
    pub clip_to_restricted_range: bool,
}

#[derive(Clone, Debug)]
pub struct Av1FrameHeader {
    pub show_existing_frame: bool,
    pub frame_to_show_map_idx: u8,
    pub frame_type: u8,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub current_frame_id: u32,
    pub frame_size_override_flag: bool,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub frame_width: u32,
    pub upscaled_width: u32,
    pub frame_height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub use_superres: bool,
    pub coded_denom: u8,
    pub refresh_frame_flags: u8,
    pub allow_intrabc: bool,
    pub ref_frame_idx: [u8; AV1_REFS_PER_FRAME],
    pub allow_high_precision_mv: bool,
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    pub disable_frame_end_update_cdf: bool,
    pub tile_cols: u16,
    pub tile_rows: u16,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub context_update_tile_id: u16,
    pub tile_size_bytes_minus1: u8,
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub using_qmatrix: bool,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
    pub segmentation_enabled: bool,
    pub segmentation_update_map: bool,
    pub segmentation_temporal_update: bool,
    pub segmentation_update_data: bool,
    pub feature_enabled: [[bool; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub coded_lossless: bool,
    pub all_lossless: bool,
    pub delta_q_present: bool,
    pub delta_q_res: u8,
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,
    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: bool,
    pub loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i8; 2],
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_pri_strength: [u8; 8],
    pub cdef_y_sec_strength: [u8; 8],
    pub cdef_uv_pri_strength: [u8; 8],
    pub cdef_uv_sec_strength: [u8; 8],
    pub lr_type: [u8; 3],
    pub lr_unit_shift: u8,
    pub lr_uv_shift: u8,
    pub tx_mode: u8,
    pub reference_select: bool,
    pub skip_mode_present: bool,
    pub allow_warped_motion: bool,
    pub reduced_tx_set: bool,
    pub gm_type: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub gm_params: [[i32; 6]; AV1_TOTAL_REFS_PER_FRAME],
    pub film_grain: Av1FilmGrainParams,
}

impl Default for Av1FrameHeader {
    fn default() -> Self {
        let mut gm_params = [[0i32; 6]; AV1_TOTAL_REFS_PER_FRAME];
        for p in &mut gm_params {
            p[2] = 1 << AV1_WARPEDMODEL_PREC_BITS;
            p[5] = 1 << AV1_WARPEDMODEL_PREC_BITS;
        }
        Self {
            show_existing_frame: false,
            frame_to_show_map_idx: 0,
            frame_type: AV1_FRAME_KEY,
            show_frame: false,
            showable_frame: false,
            error_resilient_mode: false,
            disable_cdf_update: false,
            allow_screen_content_tools: false,
            force_integer_mv: false,
            current_frame_id: 0,
            frame_size_override_flag: false,
            order_hint: 0,
            primary_ref_frame: AV1_PRIMARY_REF_NONE,
            frame_width: 0,
            upscaled_width: 0,
            frame_height: 0,
            render_width: 0,
            render_height: 0,
            use_superres: false,
            coded_denom: 0,
            refresh_frame_flags: 0,
            allow_intrabc: false,
            ref_frame_idx: [0; AV1_REFS_PER_FRAME],
            allow_high_precision_mv: false,
            interpolation_filter: 0,
            is_motion_mode_switchable: false,
            use_ref_frame_mvs: false,
            disable_frame_end_update_cdf: false,
            tile_cols: 1,
            tile_rows: 1,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            context_update_tile_id: 0,
            tile_size_bytes_minus1: 0,
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_u_dc: 0,
            delta_q_u_ac: 0,
            delta_q_v_dc: 0,
            delta_q_v_ac: 0,
            using_qmatrix: false,
            qm_y: 0,
            qm_u: 0,
            qm_v: 0,
            segmentation_enabled: false,
            segmentation_update_map: false,
            segmentation_temporal_update: false,
            segmentation_update_data: false,
            feature_enabled: [[false; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
            feature_value: [[0; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
            coded_lossless: false,
            all_lossless: false,
            delta_q_present: false,
            delta_q_res: 0,
            delta_lf_present: false,
            delta_lf_res: 0,
            delta_lf_multi: false,
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: false,
            loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            loop_filter_mode_deltas: [0, 0],
            cdef_damping_minus_3: 0,
            cdef_bits: 0,
            cdef_y_pri_strength: [0; 8],
            cdef_y_sec_strength: [0; 8],
            cdef_uv_pri_strength: [0; 8],
            cdef_uv_sec_strength: [0; 8],
            lr_type: [AV1_RESTORE_NONE; 3],
            lr_unit_shift: 0,
            lr_uv_shift: 0,
            tx_mode: AV1_TX_MODE_LARGEST,
            reference_select: false,
            skip_mode_present: false,
            allow_warped_motion: false,
            reduced_tx_set: false,
            gm_type: [AV1_WARP_MODEL_IDENTITY; AV1_TOTAL_REFS_PER_FRAME],
            gm_params,
            film_grain: Av1FilmGrainParams::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Av1TileGroupHeader {
    pub tg_start: u16,
    pub tg_end: u16,
    pub data_offset: usize,
    pub data_size: usize,
}

#[derive(Clone, Debug)]
pub enum Av1Metadata {
    HdrCll {
        max_cll: u16,
        max_fall: u16,
    },
    HdrMdcv {
        primaries: [[u16; 2]; 3],
        white_point: [u16; 2],
        luminance_max: u32,
        luminance_min: u32,
    },
    ItutT35 {
        country_code: u8,
        country_code_ext: u8,
        payload: Vec<u8>,
    },
    Scalability {
        mode_idc: u8,
    },
    Timecode {
        counting_type: u8,
        n_frames: u16,
    },
    Other {
        metadata_type: u64,
    },
}

#[derive(Clone, Debug)]
pub enum Av1ParsedObu {
    SequenceHeader(Av1SequenceHeader),
    TemporalDelimiter,
    FrameHeader(Box<Av1FrameHeader>),
    TileGroup(Av1TileGroupHeader),
    Frame {
        header: Box<Av1FrameHeader>,
        tile_group: Av1TileGroupHeader,
    },
    Metadata(Av1Metadata),
    Padding,
    Other(u8),
}

#[derive(Clone, Debug)]
pub struct Av1ReferenceFrameState {
    pub valid: bool,
    pub frame_id: u32,
    pub upscaled_width: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub frame_type: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub bit_depth: u8,
    pub order_hint: u8,
    pub loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i8; 2],
    pub feature_enabled: [[bool; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    pub gm_params: [[i32; 6]; AV1_TOTAL_REFS_PER_FRAME],
}

impl Default for Av1ReferenceFrameState {
    fn default() -> Self {
        let mut gm_params = [[0i32; 6]; AV1_TOTAL_REFS_PER_FRAME];
        for p in &mut gm_params {
            p[2] = 1 << AV1_WARPEDMODEL_PREC_BITS;
            p[5] = 1 << AV1_WARPEDMODEL_PREC_BITS;
        }
        Self {
            valid: false,
            frame_id: 0,
            upscaled_width: 0,
            frame_width: 0,
            frame_height: 0,
            render_width: 0,
            render_height: 0,
            frame_type: AV1_FRAME_KEY,
            subsampling_x: 1,
            subsampling_y: 1,
            bit_depth: 8,
            order_hint: 0,
            loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            loop_filter_mode_deltas: [0, 0],
            feature_enabled: [[false; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
            feature_value: [[0; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
            gm_params,
        }
    }
}

/// Stateful CBS AV1 parser — port of `CodedBitstreamAV1Context` (`cbs_av1.h`).
#[derive(Clone, Debug, Default)]
pub struct Av1BitstreamState {
    pub sequence_header: Option<Av1SequenceHeader>,
    pub last_frame_header: Option<Av1FrameHeader>,
    pub refs: [Av1ReferenceFrameState; AV1_NUM_REF_FRAMES],
    pub seen_frame_header: bool,
    pub order_hint: u8,
    pub order_hints: [u8; AV1_TOTAL_REFS_PER_FRAME],
    pub ref_frame_sign_bias: [bool; AV1_TOTAL_REFS_PER_FRAME],
    pub tile_cols: u16,
    pub tile_rows: u16,
    pub tile_num: u16,
    pub temporal_id: u8,
    pub spatial_id: u8,
}

impl Av1BitstreamState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Parse ISO BMFF / Matroska `av1C` extradata (4-byte config record +
    /// optional configOBUs).
    pub fn parse_av1c_extradata(&mut self, extradata: &[u8]) -> Result<Option<Av1SequenceHeader>> {
        if extradata.is_empty() {
            return Ok(None);
        }
        let payload = if (extradata[0] & 0x80) != 0 {
            let version = extradata[0] & 0x7f;
            if version != 1 || extradata.len() < 4 {
                return Err(Error::InvalidData("invalid av1C extradata header".into()));
            }
            if extradata.len() == 4 {
                return Ok(None);
            }
            &extradata[4..]
        } else {
            extradata
        };
        let obus = self.parse_packet(payload)?;
        for obu in obus {
            if let Av1ParsedObu::SequenceHeader(seq) = obu {
                return Ok(Some(seq));
            }
        }
        Ok(None)
    }

    /// Parse all OBUs in an AV1 packet, updating sequence/reference state.
    pub fn parse_packet(&mut self, buf: &[u8]) -> Result<Vec<Av1ParsedObu>> {
        let raw_obus = split_obus(buf)?;
        let mut parsed = Vec::with_capacity(raw_obus.len());
        for obu in raw_obus {
            self.temporal_id = obu.temporal_id;
            self.spatial_id = obu.spatial_id;
            match obu.obu_type {
                AV1_OBU_SEQUENCE_HEADER => {
                    let seq = self.parse_sequence_header(obu.data)?;
                    self.sequence_header = Some(seq.clone());
                    self.seen_frame_header = false;
                    parsed.push(Av1ParsedObu::SequenceHeader(seq));
                }
                AV1_OBU_TEMPORAL_DELIMITER => {
                    self.seen_frame_header = false;
                    parsed.push(Av1ParsedObu::TemporalDelimiter);
                }
                AV1_OBU_FRAME_HEADER => {
                    let fh = self.parse_frame_header_obu(obu.data, false)?;
                    if let Some(fh) = fh {
                        self.last_frame_header = Some(fh.clone());
                        parsed.push(Av1ParsedObu::FrameHeader(Box::new(fh)));
                    }
                }
                AV1_OBU_REDUNDANT_FRAME_HEADER => {
                    let fh = self.parse_frame_header_obu(obu.data, true)?;
                    if let Some(fh) = fh {
                        self.last_frame_header = Some(fh.clone());
                        parsed.push(Av1ParsedObu::FrameHeader(Box::new(fh)));
                    }
                }
                AV1_OBU_TILE_GROUP => {
                    let tg = self.parse_tile_group_obu(obu.data, 0)?;
                    parsed.push(Av1ParsedObu::TileGroup(tg));
                }
                AV1_OBU_FRAME => {
                    let (fh, tg) = self.parse_frame_obu(obu.data)?;
                    self.last_frame_header = Some(fh.clone());
                    parsed.push(Av1ParsedObu::Frame {
                        header: Box::new(fh),
                        tile_group: tg,
                    });
                }
                AV1_OBU_METADATA => {
                    let md = self.parse_metadata_obu(obu.data)?;
                    parsed.push(Av1ParsedObu::Metadata(md));
                }
                AV1_OBU_PADDING => parsed.push(Av1ParsedObu::Padding),
                other => parsed.push(Av1ParsedObu::Other(other)),
            }
        }
        Ok(parsed)
    }

    fn parse_sequence_header(&self, data: &[u8]) -> Result<Av1SequenceHeader> {
        let mut gb = BitReader::new(data);
        let mut seq = Av1SequenceHeader {
            seq_profile: gb.get_bits(3)? as u8,
            still_picture: gb.get_bit()? != 0,
            reduced_still_picture_header: gb.get_bit()? != 0,
            ..Default::default()
        };
        if seq.seq_profile > 2 {
            return Err(Error::InvalidData(format!(
                "invalid AV1 seq_profile {}",
                seq.seq_profile
            )));
        }

        if seq.reduced_still_picture_header {
            seq.seq_level_idx[0] = gb.get_bits(5)? as u8;
        } else {
            seq.timing_info_present = gb.get_bit()? != 0;
            if seq.timing_info_present {
                seq.timing_info.num_units_in_display_tick = read_u32_bits(&mut gb)?;
                seq.timing_info.time_scale = read_u32_bits(&mut gb)?;
                seq.timing_info.equal_picture_interval = gb.get_bit()? != 0;
                if seq.timing_info.equal_picture_interval {
                    seq.timing_info.num_ticks_per_picture_minus_1 = read_uvlc(&mut gb)?;
                }
                seq.decoder_model_info_present = gb.get_bit()? != 0;
                if seq.decoder_model_info_present {
                    seq.decoder_model_info.buffer_delay_length_minus_1 = gb.get_bits(5)? as u8;
                    seq.decoder_model_info.num_units_in_decoding_tick = read_u32_bits(&mut gb)?;
                    seq.decoder_model_info.buffer_removal_time_length_minus_1 =
                        gb.get_bits(5)? as u8;
                    seq.decoder_model_info
                        .frame_presentation_time_length_minus_1 = gb.get_bits(5)? as u8;
                }
            }
            seq.initial_display_delay_present = gb.get_bit()? != 0;
            seq.operating_points_cnt_minus_1 = gb.get_bits(5)? as u8;
            for i in 0..=usize::from(seq.operating_points_cnt_minus_1) {
                seq.operating_point_idc[i] = gb.get_bits(12)? as u16;
                seq.seq_level_idx[i] = gb.get_bits(5)? as u8;
                if seq.seq_level_idx[i] > 7 {
                    seq.seq_tier[i] = gb.get_bit()? as u8;
                }
                if seq.decoder_model_info_present {
                    seq.decoder_model_present_for_this_op[i] = gb.get_bit()? != 0;
                    if seq.decoder_model_present_for_this_op[i] {
                        let n = usize::from(seq.decoder_model_info.buffer_delay_length_minus_1) + 1;
                        let _dec_delay = read_var_bits(&mut gb, n)?;
                        let _enc_delay = read_var_bits(&mut gb, n)?;
                        let _low_delay = gb.get_bit()?;
                    }
                }
                if seq.initial_display_delay_present && gb.get_bit()? != 0 {
                    let _delay = gb.get_bits(4)?;
                }
            }
        }

        seq.frame_width_bits_minus_1 = gb.get_bits(4)? as u8;
        seq.frame_height_bits_minus_1 = gb.get_bits(4)? as u8;
        seq.max_frame_width_minus_1 =
            gb.get_bits(usize::from(seq.frame_width_bits_minus_1) + 1)? as u16;
        seq.max_frame_height_minus_1 =
            gb.get_bits(usize::from(seq.frame_height_bits_minus_1) + 1)? as u16;

        if !seq.reduced_still_picture_header {
            seq.frame_id_numbers_present = gb.get_bit()? != 0;
            if seq.frame_id_numbers_present {
                seq.delta_frame_id_length_minus_2 = gb.get_bits(4)? as u8;
                seq.additional_frame_id_length_minus_1 = gb.get_bits(3)? as u8;
            }
        }

        seq.use_128x128_superblock = gb.get_bit()? != 0;
        seq.enable_filter_intra = gb.get_bit()? != 0;
        seq.enable_intra_edge_filter = gb.get_bit()? != 0;

        if !seq.reduced_still_picture_header {
            seq.enable_interintra_compound = gb.get_bit()? != 0;
            seq.enable_masked_compound = gb.get_bit()? != 0;
            seq.enable_warped_motion = gb.get_bit()? != 0;
            seq.enable_dual_filter = gb.get_bit()? != 0;
            seq.enable_order_hint = gb.get_bit()? != 0;
            if seq.enable_order_hint {
                seq.enable_jnt_comp = gb.get_bit()? != 0;
                seq.enable_ref_frame_mvs = gb.get_bit()? != 0;
            }
            let choose_sc = gb.get_bit()? != 0;
            seq.seq_force_screen_content_tools = if choose_sc {
                AV1_SELECT_SCREEN_CONTENT_TOOLS
            } else {
                gb.get_bit()? as u8
            };
            if seq.seq_force_screen_content_tools > 0 {
                let choose_imv = gb.get_bit()? != 0;
                seq.seq_force_integer_mv = if choose_imv {
                    AV1_SELECT_INTEGER_MV
                } else {
                    gb.get_bit()? as u8
                };
            } else {
                seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
            }
            if seq.enable_order_hint {
                seq.order_hint_bits_minus_1 = gb.get_bits(3)? as u8;
            }
        }

        seq.enable_superres = gb.get_bit()? != 0;
        seq.enable_cdef = gb.get_bit()? != 0;
        seq.enable_restoration = gb.get_bit()? != 0;

        seq.color_config = parse_color_config(&mut gb, seq.seq_profile)?;
        seq.film_grain_params_present = gb.get_bit()? != 0;
        Ok(seq)
    }

    fn parse_frame_header_obu(
        &mut self,
        data: &[u8],
        redundant: bool,
    ) -> Result<Option<Av1FrameHeader>> {
        if self.seen_frame_header {
            if redundant {
                return Ok(None);
            }
            return Err(Error::InvalidData(
                "repeated AV1 frame header OBU without tile group".into(),
            ));
        }
        let mut gb = BitReader::new(data);
        let fh = self.parse_uncompressed_header(&mut gb)?;
        self.tile_num = 0;
        self.seen_frame_header = !fh.show_existing_frame;
        Ok(Some(fh))
    }

    fn parse_frame_obu(&mut self, data: &[u8]) -> Result<(Av1FrameHeader, Av1TileGroupHeader)> {
        let mut gb = BitReader::new(data);
        let fh = self.parse_uncompressed_header(&mut gb)?;
        self.tile_num = 0;
        self.seen_frame_header = !fh.show_existing_frame;
        byte_align(&mut gb)?;
        let off = gb.bits_read() / 8;
        let tg = if fh.show_existing_frame {
            Av1TileGroupHeader::default()
        } else {
            self.parse_tile_group_obu(&data[off..], off)?
        };
        Ok((fh, tg))
    }

    fn parse_tile_group_obu(&mut self, data: &[u8], base_off: usize) -> Result<Av1TileGroupHeader> {
        let num_tiles = (usize::from(self.tile_cols) * usize::from(self.tile_rows)).max(1);
        let mut gb = BitReader::new(data);
        let start_and_end = if num_tiles > 1 {
            gb.get_bit()? != 0
        } else {
            false
        };
        let (tg_start, tg_end) = if num_tiles == 1 || !start_and_end {
            (0u16, (num_tiles - 1) as u16)
        } else {
            let tile_bits = tile_log2(1, usize::from(self.tile_cols))
                + tile_log2(1, usize::from(self.tile_rows));
            let s = gb.get_bits(tile_bits)? as u16;
            let e = gb.get_bits(tile_bits)? as u16;
            (s, e)
        };
        self.tile_num = tg_end + 1;
        byte_align(&mut gb)?;
        if usize::from(tg_end) + 1 >= num_tiles {
            self.seen_frame_header = false;
        }
        let header_bytes = gb.bits_read() / 8;
        Ok(Av1TileGroupHeader {
            tg_start,
            tg_end,
            data_offset: base_off + header_bytes,
            data_size: data.len().saturating_sub(header_bytes),
        })
    }

    fn parse_uncompressed_header(&mut self, gb: &mut BitReader<'_>) -> Result<Av1FrameHeader> {
        let seq = self
            .sequence_header
            .as_ref()
            .ok_or_else(|| Error::InvalidData("AV1 frame header without sequence header".into()))?
            .clone();

        let mut fh = Av1FrameHeader::default();
        let id_len = usize::from(seq.additional_frame_id_length_minus_1)
            + usize::from(seq.delta_frame_id_length_minus_2)
            + 3;
        let all_frames = ((1u16 << AV1_NUM_REF_FRAMES) - 1) as u8;

        let frame_is_intra;
        if seq.reduced_still_picture_header {
            fh.show_existing_frame = false;
            fh.frame_type = AV1_FRAME_KEY;
            fh.show_frame = true;
            fh.showable_frame = false;
            frame_is_intra = true;
        } else {
            fh.show_existing_frame = gb.get_bit()? != 0;
            if fh.show_existing_frame {
                fh.frame_to_show_map_idx = gb.get_bits(3)? as u8;
                let r = self.refs[usize::from(fh.frame_to_show_map_idx)].clone();
                if !r.valid {
                    return Err(Error::InvalidData(format!(
                        "AV1 show_existing_frame references invalid slot {}",
                        fh.frame_to_show_map_idx
                    )));
                }
                if seq.decoder_model_info_present && !seq.timing_info.equal_picture_interval {
                    let n = usize::from(
                        seq.decoder_model_info
                            .frame_presentation_time_length_minus_1,
                    ) + 1;
                    let _ = read_var_bits(gb, n)?;
                }
                if seq.frame_id_numbers_present {
                    let _ = read_var_bits(gb, id_len)?;
                }
                fh.frame_type = r.frame_type;
                fh.show_frame = true;
                fh.upscaled_width = r.upscaled_width;
                fh.frame_width = r.frame_width;
                fh.frame_height = r.frame_height;
                fh.render_width = r.render_width;
                fh.render_height = r.render_height;
                fh.order_hint = r.order_hint;
                if fh.frame_type == AV1_FRAME_KEY {
                    fh.refresh_frame_flags = all_frames;
                    fh.current_frame_id = r.frame_id;
                    self.order_hint = r.order_hint;
                    fh.loop_filter_ref_deltas = r.loop_filter_ref_deltas;
                    fh.loop_filter_mode_deltas = r.loop_filter_mode_deltas;
                    fh.feature_enabled = r.feature_enabled;
                    fh.feature_value = r.feature_value;
                    fh.gm_params = r.gm_params;
                    self.update_refs(&seq, &fh);
                }
                return Ok(fh);
            }

            fh.frame_type = gb.get_bits(2)? as u8;
            frame_is_intra =
                fh.frame_type == AV1_FRAME_INTRA_ONLY || fh.frame_type == AV1_FRAME_KEY;
            fh.show_frame = gb.get_bit()? != 0;
            if fh.show_frame
                && seq.decoder_model_info_present
                && !seq.timing_info.equal_picture_interval
            {
                let n = usize::from(
                    seq.decoder_model_info
                        .frame_presentation_time_length_minus_1,
                ) + 1;
                let _ = read_var_bits(gb, n)?;
            }
            fh.showable_frame = if fh.show_frame {
                fh.frame_type != AV1_FRAME_KEY
            } else {
                gb.get_bit()? != 0
            };
            fh.error_resilient_mode = if fh.frame_type == AV1_FRAME_SWITCH
                || (fh.frame_type == AV1_FRAME_KEY && fh.show_frame)
            {
                true
            } else {
                gb.get_bit()? != 0
            };
        }

        if fh.frame_type == AV1_FRAME_KEY && fh.show_frame {
            for r in &mut self.refs {
                r.valid = false;
                r.order_hint = 0;
            }
            for oh in &mut self.order_hints[AV1_REF_FRAME_LAST..] {
                *oh = 0;
            }
        }

        fh.disable_cdf_update = gb.get_bit()? != 0;
        fh.allow_screen_content_tools =
            if seq.seq_force_screen_content_tools == AV1_SELECT_SCREEN_CONTENT_TOOLS {
                gb.get_bit()? != 0
            } else {
                seq.seq_force_screen_content_tools != 0
            };
        fh.force_integer_mv = if fh.allow_screen_content_tools {
            if seq.seq_force_integer_mv == AV1_SELECT_INTEGER_MV {
                gb.get_bit()? != 0
            } else {
                seq.seq_force_integer_mv != 0
            }
        } else {
            false
        };

        if seq.frame_id_numbers_present {
            fh.current_frame_id = read_var_bits(gb, id_len)?;
            let diff_len = u32::from(seq.delta_frame_id_length_minus_2) + 2;
            let diff_max = 1u32 << diff_len;
            let id_max = 1u32 << id_len;
            for r in &mut self.refs {
                if fh.current_frame_id > diff_max {
                    if r.frame_id > fh.current_frame_id
                        || r.frame_id < fh.current_frame_id - diff_max
                    {
                        r.valid = false;
                    }
                } else if r.frame_id > fh.current_frame_id
                    && r.frame_id < id_max + fh.current_frame_id - diff_max
                {
                    r.valid = false;
                }
            }
        }

        fh.frame_size_override_flag = if fh.frame_type == AV1_FRAME_SWITCH {
            true
        } else if seq.reduced_still_picture_header {
            false
        } else {
            gb.get_bit()? != 0
        };

        let order_hint_bits = if seq.enable_order_hint {
            usize::from(seq.order_hint_bits_minus_1) + 1
        } else {
            0
        };
        fh.order_hint = if order_hint_bits > 0 {
            gb.get_bits(order_hint_bits)? as u8
        } else {
            0
        };
        self.order_hint = fh.order_hint;

        fh.primary_ref_frame = if frame_is_intra || fh.error_resilient_mode {
            AV1_PRIMARY_REF_NONE
        } else {
            gb.get_bits(3)? as u8
        };

        if seq.decoder_model_info_present && gb.get_bit()? != 0 {
            let n = usize::from(seq.decoder_model_info.buffer_removal_time_length_minus_1) + 1;
            for i in 0..=usize::from(seq.operating_points_cnt_minus_1) {
                if seq.decoder_model_present_for_this_op[i] {
                    let idc = seq.operating_point_idc[i];
                    let in_t = ((idc >> self.temporal_id) & 1) != 0;
                    let in_s = ((idc >> (self.spatial_id + 8)) & 1) != 0;
                    if idc == 0 || (in_t && in_s) {
                        let _ = read_var_bits(gb, n)?;
                    }
                }
            }
        }

        fh.refresh_frame_flags = if fh.frame_type == AV1_FRAME_SWITCH
            || (fh.frame_type == AV1_FRAME_KEY && fh.show_frame)
        {
            all_frames
        } else {
            gb.get_bits(8)? as u8
        };

        if (!frame_is_intra || fh.refresh_frame_flags != all_frames) && seq.enable_order_hint {
            for r in &mut self.refs {
                let ref_oh = if fh.error_resilient_mode {
                    gb.get_bits(order_hint_bits)? as u8
                } else {
                    r.order_hint
                };
                if ref_oh != r.order_hint {
                    r.valid = false;
                }
            }
        }

        if frame_is_intra {
            parse_frame_size(gb, &seq, &mut fh)?;
            parse_render_size(gb, &mut fh)?;
            fh.allow_intrabc =
                if fh.allow_screen_content_tools && fh.upscaled_width == fh.frame_width {
                    gb.get_bit()? != 0
                } else {
                    false
                };
        } else {
            let short_sig = if seq.enable_order_hint {
                gb.get_bit()? != 0
            } else {
                false
            };
            if short_sig {
                let last_idx = gb.get_bits(3)? as u8;
                let golden_idx = gb.get_bits(3)? as u8;
                self.set_frame_refs(&seq, &mut fh, last_idx, golden_idx);
            }
            for ridx_slot in &mut fh.ref_frame_idx {
                if !short_sig {
                    *ridx_slot = gb.get_bits(3)? as u8;
                }
                if seq.frame_id_numbers_present {
                    let _delta =
                        read_var_bits(gb, usize::from(seq.delta_frame_id_length_minus_2) + 2)?;
                }
            }

            if fh.frame_size_override_flag && !fh.error_resilient_mode {
                let mut found = false;
                for i in 0..AV1_REFS_PER_FRAME {
                    if gb.get_bit()? != 0 {
                        let r = &self.refs[usize::from(fh.ref_frame_idx[i])];
                        if !r.valid {
                            return Err(Error::InvalidData(
                                "missing AV1 reference for frame_size_with_refs".into(),
                            ));
                        }
                        fh.upscaled_width = r.upscaled_width;
                        fh.frame_width = r.upscaled_width;
                        fh.frame_height = r.frame_height;
                        fh.render_width = r.render_width;
                        fh.render_height = r.render_height;
                        found = true;
                        break;
                    }
                }
                if !found {
                    parse_frame_size(gb, &seq, &mut fh)?;
                    parse_render_size(gb, &mut fh)?;
                } else {
                    parse_superres_params(gb, &seq, &mut fh)?;
                }
            } else {
                parse_frame_size(gb, &seq, &mut fh)?;
                parse_render_size(gb, &mut fh)?;
            }

            fh.allow_high_precision_mv = if fh.force_integer_mv {
                false
            } else {
                gb.get_bit()? != 0
            };
            let is_switchable = gb.get_bit()? != 0;
            fh.interpolation_filter = if is_switchable {
                AV1_INTERPOLATION_FILTER_SWITCHABLE
            } else {
                gb.get_bits(2)? as u8
            };
            fh.is_motion_mode_switchable = gb.get_bit()? != 0;
            fh.use_ref_frame_mvs = if fh.error_resilient_mode || !seq.enable_ref_frame_mvs {
                false
            } else {
                gb.get_bit()? != 0
            };
            for i in 0..AV1_REFS_PER_FRAME {
                let rf = AV1_REF_FRAME_LAST + i;
                let hint = self.refs[usize::from(fh.ref_frame_idx[i])].order_hint;
                self.order_hints[rf] = hint;
                self.ref_frame_sign_bias[rf] = seq.enable_order_hint
                    && get_relative_dist(&seq, u32::from(hint), u32::from(fh.order_hint)) > 0;
            }
            fh.allow_intrabc = false;
        }

        fh.disable_frame_end_update_cdf =
            if seq.reduced_still_picture_header || fh.disable_cdf_update {
                true
            } else {
                gb.get_bit()? != 0
            };

        // Tile info
        parse_tile_info(gb, &seq, &mut fh)?;
        self.tile_cols = fh.tile_cols;
        self.tile_rows = fh.tile_rows;

        // Quantization params
        parse_quantization_params(gb, &seq, &mut fh)?;

        // Segmentation params
        self.parse_segmentation_params(gb, &mut fh)?;

        // Delta q / delta lf
        fh.delta_q_present = if fh.base_q_idx > 0 {
            gb.get_bit()? != 0
        } else {
            false
        };
        if fh.delta_q_present {
            fh.delta_q_res = gb.get_bits(2)? as u8;
            fh.delta_lf_present = if !fh.allow_intrabc {
                gb.get_bit()? != 0
            } else {
                false
            };
            if fh.delta_lf_present {
                fh.delta_lf_res = gb.get_bits(2)? as u8;
                fh.delta_lf_multi = gb.get_bit()? != 0;
            }
        }

        // Coded/all lossless derivation
        fh.coded_lossless = true;
        for i in 0..AV1_MAX_SEGMENTS {
            let mut qindex = i32::from(fh.base_q_idx);
            if fh.feature_enabled[i][AV1_SEG_LVL_ALT_Q] {
                qindex += i32::from(fh.feature_value[i][AV1_SEG_LVL_ALT_Q]);
            }
            qindex = qindex.clamp(0, 255);
            if qindex != 0
                || fh.delta_q_y_dc != 0
                || fh.delta_q_u_ac != 0
                || fh.delta_q_u_dc != 0
                || fh.delta_q_v_ac != 0
                || fh.delta_q_v_dc != 0
            {
                fh.coded_lossless = false;
            }
        }
        fh.all_lossless = fh.coded_lossless && fh.frame_width == fh.upscaled_width;

        // Loop filter params
        self.parse_loop_filter_params(gb, &seq, &mut fh)?;

        // CDEF params
        parse_cdef_params(gb, &seq, &mut fh)?;

        // Loop restoration params
        parse_lr_params(gb, &seq, &mut fh)?;

        // TX mode
        fh.tx_mode = if fh.coded_lossless {
            AV1_ONLY_4X4
        } else {
            read_increment(
                gb,
                u32::from(AV1_TX_MODE_LARGEST),
                u32::from(AV1_TX_MODE_SELECT),
            )? as u8
        };

        // Frame reference mode
        fh.reference_select = if frame_is_intra {
            false
        } else {
            gb.get_bit()? != 0
        };

        // Skip mode params
        self.parse_skip_mode_params(gb, &seq, &mut fh)?;

        fh.allow_warped_motion =
            if frame_is_intra || fh.error_resilient_mode || !seq.enable_warped_motion {
                false
            } else {
                gb.get_bit()? != 0
            };
        fh.reduced_tx_set = gb.get_bit()? != 0;

        // Global motion params (including full subexp reconstruction from `av1dec.c`)
        self.parse_global_motion_params(gb, &mut fh)?;

        // Film grain params
        parse_film_grain_params(gb, &seq, &mut fh)?;

        // Update reference frame slots (§7.20)
        self.update_refs(&seq, &fh);
        Ok(fh)
    }

    fn set_frame_refs(
        &self,
        seq: &Av1SequenceHeader,
        fh: &mut Av1FrameHeader,
        last_idx: u8,
        golden_idx: u8,
    ) {
        const REF_LIST: [usize; 5] = [
            AV1_REF_FRAME_LAST2,
            AV1_REF_FRAME_LAST3,
            AV1_REF_FRAME_BWDREF,
            AV1_REF_FRAME_ALTREF2,
            AV1_REF_FRAME_ALTREF,
        ];
        let mut ridx = [AV1_REF_FRAME_NONE; AV1_REFS_PER_FRAME];
        ridx[0] = last_idx as i8;
        ridx[AV1_REF_FRAME_GOLDEN - AV1_REF_FRAME_LAST] = golden_idx as i8;

        let mut used = [false; AV1_NUM_REF_FRAMES];
        used[usize::from(last_idx)] = true;
        used[usize::from(golden_idx)] = true;

        let cur_hint = 1i32 << seq.order_hint_bits_minus_1;
        let mut shifted = [0i32; AV1_NUM_REF_FRAMES];
        for i in 0..AV1_NUM_REF_FRAMES {
            shifted[i] = cur_hint
                + get_relative_dist(
                    seq,
                    u32::from(self.refs[i].order_hint),
                    u32::from(self.order_hint),
                );
        }
        let mut latest = shifted[usize::from(last_idx)];
        let mut earliest = shifted[usize::from(golden_idx)];

        let mut best: i8 = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            if !used[i] && shifted[i] >= cur_hint && (best < 0 || shifted[i] >= latest) {
                best = i as i8;
                latest = shifted[i];
            }
        }
        if best >= 0 {
            ridx[AV1_REF_FRAME_ALTREF - AV1_REF_FRAME_LAST] = best;
            used[best as usize] = true;
        }

        for target in [AV1_REF_FRAME_BWDREF, AV1_REF_FRAME_ALTREF2] {
            let mut pick: i8 = AV1_REF_FRAME_NONE;
            for i in 0..AV1_NUM_REF_FRAMES {
                if !used[i] && shifted[i] >= cur_hint && (pick < 0 || shifted[i] < earliest) {
                    pick = i as i8;
                    earliest = shifted[i];
                }
            }
            if pick >= 0 {
                ridx[target - AV1_REF_FRAME_LAST] = pick;
                used[pick as usize] = true;
            }
        }

        for &rf in &REF_LIST {
            if ridx[rf - AV1_REF_FRAME_LAST] < 0 {
                let mut pick: i8 = AV1_REF_FRAME_NONE;
                for j in 0..AV1_NUM_REF_FRAMES {
                    if !used[j] && shifted[j] < cur_hint && (pick < 0 || shifted[j] >= latest) {
                        pick = j as i8;
                        latest = shifted[j];
                    }
                }
                if pick >= 0 {
                    ridx[rf - AV1_REF_FRAME_LAST] = pick;
                    used[pick as usize] = true;
                }
            }
        }

        let mut fallback: i8 = AV1_REF_FRAME_NONE;
        for (i, &sh) in shifted.iter().enumerate() {
            if fallback < 0 || sh < earliest {
                fallback = i as i8;
                earliest = sh;
            }
        }
        for i in 0..AV1_REFS_PER_FRAME {
            fh.ref_frame_idx[i] = if ridx[i] < 0 {
                fallback.max(0) as u8
            } else {
                ridx[i] as u8
            };
        }
    }

    fn parse_segmentation_params(
        &self,
        gb: &mut BitReader<'_>,
        fh: &mut Av1FrameHeader,
    ) -> Result<()> {
        const BITS: [usize; AV1_SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
        const SIGN: [bool; AV1_SEG_LVL_MAX] = [true, true, true, true, true, false, false, false];
        fh.segmentation_enabled = gb.get_bit()? != 0;
        if !fh.segmentation_enabled {
            return Ok(());
        }
        if fh.primary_ref_frame == AV1_PRIMARY_REF_NONE {
            fh.segmentation_update_map = true;
            fh.segmentation_temporal_update = false;
            fh.segmentation_update_data = true;
        } else {
            fh.segmentation_update_map = gb.get_bit()? != 0;
            fh.segmentation_temporal_update = if fh.segmentation_update_map {
                gb.get_bit()? != 0
            } else {
                false
            };
            fh.segmentation_update_data = gb.get_bit()? != 0;
        }
        for i in 0..AV1_MAX_SEGMENTS {
            for j in 0..AV1_SEG_LVL_MAX {
                if fh.segmentation_update_data {
                    fh.feature_enabled[i][j] = gb.get_bit()? != 0;
                    if fh.feature_enabled[i][j] && BITS[j] > 0 {
                        fh.feature_value[i][j] = if SIGN[j] {
                            read_su(gb, 1 + BITS[j])? as i16
                        } else {
                            gb.get_bits(BITS[j])? as i16
                        };
                    } else {
                        fh.feature_value[i][j] = 0;
                    }
                } else if fh.primary_ref_frame != AV1_PRIMARY_REF_NONE {
                    let prev = &self.refs
                        [usize::from(fh.ref_frame_idx[usize::from(fh.primary_ref_frame)])];
                    fh.feature_enabled[i][j] = prev.feature_enabled[i][j];
                    fh.feature_value[i][j] = prev.feature_value[i][j];
                }
            }
        }
        Ok(())
    }

    fn parse_loop_filter_params(
        &self,
        gb: &mut BitReader<'_>,
        seq: &Av1SequenceHeader,
        fh: &mut Av1FrameHeader,
    ) -> Result<()> {
        const DEF_REF: [i8; AV1_TOTAL_REFS_PER_FRAME] = [1, 0, 0, 0, -1, 0, -1, -1];
        const DEF_MODE: [i8; 2] = [0, 0];

        if fh.coded_lossless || fh.allow_intrabc {
            fh.loop_filter_level = [0; 4];
            fh.loop_filter_ref_deltas = DEF_REF;
            fh.loop_filter_mode_deltas = DEF_MODE;
            return Ok(());
        }

        fh.loop_filter_level[0] = gb.get_bits(6)? as u8;
        fh.loop_filter_level[1] = gb.get_bits(6)? as u8;
        if seq.color_config.num_planes > 1
            && (fh.loop_filter_level[0] != 0 || fh.loop_filter_level[1] != 0)
        {
            fh.loop_filter_level[2] = gb.get_bits(6)? as u8;
            fh.loop_filter_level[3] = gb.get_bits(6)? as u8;
        }
        fh.loop_filter_sharpness = gb.get_bits(3)? as u8;
        fh.loop_filter_delta_enabled = gb.get_bit()? != 0;
        if fh.loop_filter_delta_enabled {
            let (prev_ref, prev_mode) = if fh.primary_ref_frame == AV1_PRIMARY_REF_NONE {
                (DEF_REF, DEF_MODE)
            } else {
                let p =
                    &self.refs[usize::from(fh.ref_frame_idx[usize::from(fh.primary_ref_frame)])];
                (p.loop_filter_ref_deltas, p.loop_filter_mode_deltas)
            };
            let update = gb.get_bit()? != 0;
            for i in 0..AV1_TOTAL_REFS_PER_FRAME {
                fh.loop_filter_ref_deltas[i] = if update && gb.get_bit()? != 0 {
                    read_su(gb, 7)? as i8
                } else {
                    prev_ref[i]
                };
            }
            for i in 0..2 {
                fh.loop_filter_mode_deltas[i] = if update && gb.get_bit()? != 0 {
                    read_su(gb, 7)? as i8
                } else {
                    prev_mode[i]
                };
            }
        } else {
            fh.loop_filter_ref_deltas = DEF_REF;
            fh.loop_filter_mode_deltas = DEF_MODE;
        }
        Ok(())
    }

    fn parse_skip_mode_params(
        &self,
        gb: &mut BitReader<'_>,
        seq: &Av1SequenceHeader,
        fh: &mut Av1FrameHeader,
    ) -> Result<()> {
        if fh.frame_type == AV1_FRAME_KEY
            || fh.frame_type == AV1_FRAME_INTRA_ONLY
            || !fh.reference_select
            || !seq.enable_order_hint
        {
            fh.skip_mode_present = false;
            return Ok(());
        }
        let mut forward_idx: i32 = -1;
        let mut backward_idx: i32 = -1;
        let mut forward_hint = 0u32;
        let mut backward_hint = 0u32;
        for i in 0..AV1_REFS_PER_FRAME {
            let ref_hint = u32::from(self.refs[usize::from(fh.ref_frame_idx[i])].order_hint);
            let dist = get_relative_dist(seq, ref_hint, u32::from(self.order_hint));
            if dist < 0 {
                if forward_idx < 0 || get_relative_dist(seq, ref_hint, forward_hint) > 0 {
                    forward_idx = i as i32;
                    forward_hint = ref_hint;
                }
            } else if dist > 0
                && (backward_idx < 0 || get_relative_dist(seq, ref_hint, backward_hint) < 0)
            {
                backward_idx = i as i32;
                backward_hint = ref_hint;
            }
        }
        let allowed = if forward_idx < 0 {
            false
        } else if backward_idx >= 0 {
            true
        } else {
            let mut second_idx: i32 = -1;
            let mut second_hint = 0u32;
            for i in 0..AV1_REFS_PER_FRAME {
                let ref_hint = u32::from(self.refs[usize::from(fh.ref_frame_idx[i])].order_hint);
                if get_relative_dist(seq, ref_hint, forward_hint) < 0
                    && (second_idx < 0 || get_relative_dist(seq, ref_hint, second_hint) > 0)
                {
                    second_idx = i as i32;
                    second_hint = ref_hint;
                }
            }
            second_idx >= 0
        };
        fh.skip_mode_present = if allowed { gb.get_bit()? != 0 } else { false };
        Ok(())
    }

    fn parse_global_motion_params(
        &self,
        gb: &mut BitReader<'_>,
        fh: &mut Av1FrameHeader,
    ) -> Result<()> {
        if fh.frame_type == AV1_FRAME_KEY || fh.frame_type == AV1_FRAME_INTRA_ONLY {
            return Ok(());
        }
        for r in AV1_REF_FRAME_LAST..=AV1_REF_FRAME_ALTREF {
            let gm_type = if gb.get_bit()? != 0 {
                if gb.get_bit()? != 0 {
                    AV1_WARP_MODEL_ROTZOOM
                } else if gb.get_bit()? != 0 {
                    AV1_WARP_MODEL_TRANSLATION
                } else {
                    AV1_WARP_MODEL_AFFINE
                }
            } else {
                AV1_WARP_MODEL_IDENTITY
            };
            fh.gm_type[r] = gm_type;
            if gm_type >= AV1_WARP_MODEL_ROTZOOM {
                self.read_global_param(gb, fh, gm_type, r, 2)?;
                self.read_global_param(gb, fh, gm_type, r, 3)?;
                if gm_type == AV1_WARP_MODEL_AFFINE {
                    self.read_global_param(gb, fh, gm_type, r, 4)?;
                    self.read_global_param(gb, fh, gm_type, r, 5)?;
                } else {
                    fh.gm_params[r][4] = -fh.gm_params[r][3];
                    fh.gm_params[r][5] = fh.gm_params[r][2];
                }
            }
            if gm_type >= AV1_WARP_MODEL_TRANSLATION {
                self.read_global_param(gb, fh, gm_type, r, 0)?;
                self.read_global_param(gb, fh, gm_type, r, 1)?;
            }
        }
        Ok(())
    }

    fn read_global_param(
        &self,
        gb: &mut BitReader<'_>,
        fh: &mut Av1FrameHeader,
        gm_type: u8,
        r: usize,
        idx: usize,
    ) -> Result<()> {
        let (abs_bits, prec_bits) = if idx < 2 {
            if gm_type == AV1_WARP_MODEL_TRANSLATION {
                let hp = u32::from(!fh.allow_high_precision_mv);
                (
                    AV1_GM_ABS_TRANS_ONLY_BITS - hp,
                    AV1_GM_TRANS_ONLY_PREC_BITS - hp,
                )
            } else {
                (AV1_GM_ABS_TRANS_BITS, AV1_GM_TRANS_PREC_BITS)
            }
        } else {
            (AV1_GM_ABS_ALPHA_BITS, AV1_GM_ALPHA_PREC_BITS)
        };
        let num_syms = (2u32 << abs_bits) + 1;
        let sub_exp = read_subexp(gb, num_syms)?;

        let prev = if fh.primary_ref_frame == AV1_PRIMARY_REF_NONE {
            fh.gm_params[r][idx]
        } else {
            let pf = usize::from(fh.ref_frame_idx[usize::from(fh.primary_ref_frame)]);
            self.refs[pf].gm_params[r][idx]
        };
        let round = if idx % 3 == 2 {
            1i32 << AV1_WARPEDMODEL_PREC_BITS
        } else {
            0
        };
        let prec_diff = AV1_WARPEDMODEL_PREC_BITS - prec_bits;
        let sub = if idx % 3 == 2 { 1i32 << prec_bits } else { 0 };
        let mx = 1i32 << abs_bits;
        let ref_val = (prev >> prec_diff) - sub;
        let decoded = decode_signed_subexp_with_ref(sub_exp, -mx, mx + 1, ref_val);
        fh.gm_params[r][idx] = (decoded << prec_diff) + round;
        Ok(())
    }

    fn update_refs(&mut self, seq: &Av1SequenceHeader, fh: &Av1FrameHeader) {
        for i in 0..AV1_NUM_REF_FRAMES {
            if (fh.refresh_frame_flags & (1u8 << i)) != 0 {
                self.refs[i] = Av1ReferenceFrameState {
                    valid: true,
                    frame_id: fh.current_frame_id,
                    upscaled_width: fh.upscaled_width,
                    frame_width: fh.frame_width,
                    frame_height: fh.frame_height,
                    render_width: fh.render_width,
                    render_height: fh.render_height,
                    frame_type: fh.frame_type,
                    subsampling_x: seq.color_config.subsampling_x,
                    subsampling_y: seq.color_config.subsampling_y,
                    bit_depth: seq.color_config.bit_depth,
                    order_hint: self.order_hint,
                    loop_filter_ref_deltas: fh.loop_filter_ref_deltas,
                    loop_filter_mode_deltas: fh.loop_filter_mode_deltas,
                    feature_enabled: fh.feature_enabled,
                    feature_value: fh.feature_value,
                    gm_params: fh.gm_params,
                };
            }
        }
    }

    fn parse_metadata_obu(&self, data: &[u8]) -> Result<Av1Metadata> {
        let mut gb = BitReader::new(data);
        let mut md_type = 0u64;
        for i in 0..8 {
            let b = gb.get_bits(8)? as u64;
            md_type |= (b & 0x7f) << (i * 7);
            if (b & 0x80) == 0 {
                break;
            }
        }
        match md_type {
            AV1_METADATA_TYPE_HDR_CLL => Ok(Av1Metadata::HdrCll {
                max_cll: gb.get_bits(16)? as u16,
                max_fall: gb.get_bits(16)? as u16,
            }),
            AV1_METADATA_TYPE_HDR_MDCV => {
                let mut primaries = [[0u16; 2]; 3];
                for p in &mut primaries {
                    p[0] = gb.get_bits(16)? as u16;
                    p[1] = gb.get_bits(16)? as u16;
                }
                let wx = gb.get_bits(16)? as u16;
                let wy = gb.get_bits(16)? as u16;
                let lmax = read_u32_bits(&mut gb)?;
                let lmin = read_u32_bits(&mut gb)?;
                Ok(Av1Metadata::HdrMdcv {
                    primaries,
                    white_point: [wx, wy],
                    luminance_max: lmax,
                    luminance_min: lmin,
                })
            }
            AV1_METADATA_TYPE_ITUT_T35 => {
                let cc = gb.get_bits(8)? as u8;
                let ext = if cc == 0xff { gb.get_bits(8)? as u8 } else { 0 };
                let off = gb.bits_read() / 8;
                let mut end = data.len();
                while end > off && data[end - 1] == 0 {
                    end -= 1;
                }
                if end > off {
                    end -= 1; // drop trailing_one_bit byte
                }
                Ok(Av1Metadata::ItutT35 {
                    country_code: cc,
                    country_code_ext: ext,
                    payload: data[off..end].to_vec(),
                })
            }
            AV1_METADATA_TYPE_SCALABILITY => Ok(Av1Metadata::Scalability {
                mode_idc: gb.get_bits(8)? as u8,
            }),
            AV1_METADATA_TYPE_TIMECODE => {
                let counting_type = gb.get_bits(5)? as u8;
                let _full_ts = gb.get_bit()?;
                let _disc = gb.get_bit()?;
                let _dropped = gb.get_bit()?;
                let n_frames = gb.get_bits(9)? as u16;
                Ok(Av1Metadata::Timecode {
                    counting_type,
                    n_frames,
                })
            }
            other => Ok(Av1Metadata::Other {
                metadata_type: other,
            }),
        }
    }
}

fn parse_color_config(gb: &mut BitReader<'_>, seq_profile: u8) -> Result<Av1ColorConfig> {
    let mut c = Av1ColorConfig {
        high_bitdepth: gb.get_bit()? != 0,
        ..Default::default()
    };
    if seq_profile == 2 && c.high_bitdepth {
        c.twelve_bit = gb.get_bit()? != 0;
        c.bit_depth = if c.twelve_bit { 12 } else { 10 };
    } else {
        c.bit_depth = if c.high_bitdepth { 10 } else { 8 };
    }
    c.mono_chrome = if seq_profile == 1 {
        false
    } else {
        gb.get_bit()? != 0
    };
    c.num_planes = if c.mono_chrome { 1 } else { 3 };

    c.color_description_present = gb.get_bit()? != 0;
    if c.color_description_present {
        c.color_primaries = gb.get_bits(8)? as u8;
        c.transfer_characteristics = gb.get_bits(8)? as u8;
        c.matrix_coefficients = gb.get_bits(8)? as u8;
    } else {
        c.color_primaries = 2; // UNSPECIFIED
        c.transfer_characteristics = 2;
        c.matrix_coefficients = 2;
    }

    if c.mono_chrome {
        c.color_range = gb.get_bit()? != 0;
        c.subsampling_x = 1;
        c.subsampling_y = 1;
        c.chroma_sample_position = AV1_CSP_UNKNOWN;
        c.separate_uv_delta_q = false;
    } else if c.color_primaries == 1
        && c.transfer_characteristics == 13
        && c.matrix_coefficients == 0
    {
        c.color_range = true;
        c.subsampling_x = 0;
        c.subsampling_y = 0;
        c.separate_uv_delta_q = gb.get_bit()? != 0;
    } else {
        c.color_range = gb.get_bit()? != 0;
        if seq_profile == 0 {
            c.subsampling_x = 1;
            c.subsampling_y = 1;
        } else if seq_profile == 1 {
            c.subsampling_x = 0;
            c.subsampling_y = 0;
        } else if c.bit_depth == 12 {
            c.subsampling_x = gb.get_bit()? as u8;
            c.subsampling_y = if c.subsampling_x != 0 {
                gb.get_bit()? as u8
            } else {
                0
            };
        } else {
            c.subsampling_x = 1;
            c.subsampling_y = 0;
        }
        if c.subsampling_x != 0 && c.subsampling_y != 0 {
            c.chroma_sample_position = gb.get_bits(2)? as u8;
        }
        c.separate_uv_delta_q = gb.get_bit()? != 0;
    }
    Ok(c)
}

fn parse_superres_params(
    gb: &mut BitReader<'_>,
    seq: &Av1SequenceHeader,
    fh: &mut Av1FrameHeader,
) -> Result<()> {
    fh.use_superres = if seq.enable_superres {
        gb.get_bit()? != 0
    } else {
        false
    };
    let denom = if fh.use_superres {
        fh.coded_denom = gb.get_bits(3)? as u8;
        u32::from(fh.coded_denom) + AV1_SUPERRES_DENOM_MIN
    } else {
        AV1_SUPERRES_NUM
    };
    fh.upscaled_width = fh.frame_width;
    fh.frame_width = (fh.upscaled_width * AV1_SUPERRES_NUM + denom / 2) / denom;
    Ok(())
}

fn parse_frame_size(
    gb: &mut BitReader<'_>,
    seq: &Av1SequenceHeader,
    fh: &mut Av1FrameHeader,
) -> Result<()> {
    if fh.frame_size_override_flag {
        fh.frame_width = gb.get_bits(usize::from(seq.frame_width_bits_minus_1) + 1)? + 1;
        fh.frame_height = gb.get_bits(usize::from(seq.frame_height_bits_minus_1) + 1)? + 1;
    } else {
        fh.frame_width = seq.max_width();
        fh.frame_height = seq.max_height();
    }
    parse_superres_params(gb, seq, fh)
}

fn parse_render_size(gb: &mut BitReader<'_>, fh: &mut Av1FrameHeader) -> Result<()> {
    if gb.get_bit()? != 0 {
        fh.render_width = gb.get_bits(16)? + 1;
        fh.render_height = gb.get_bits(16)? + 1;
    } else {
        fh.render_width = fh.upscaled_width;
        fh.render_height = fh.frame_height;
    }
    Ok(())
}

fn parse_tile_info(
    gb: &mut BitReader<'_>,
    seq: &Av1SequenceHeader,
    fh: &mut Av1FrameHeader,
) -> Result<()> {
    let mi_cols = 2 * ((fh.frame_width as usize + 7) >> 3);
    let mi_rows = 2 * ((fh.frame_height as usize + 7) >> 3);
    let (sb_cols, sb_rows, sb_shift) = if seq.use_128x128_superblock {
        ((mi_cols + 31) >> 5, (mi_rows + 31) >> 5, 5usize)
    } else {
        ((mi_cols + 15) >> 4, (mi_rows + 15) >> 4, 4usize)
    };
    let sb_size = sb_shift + 2;
    let max_tile_width_sb = AV1_MAX_TILE_WIDTH >> sb_size;
    let max_tile_area_sb = AV1_MAX_TILE_AREA >> (2 * sb_size);

    let min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_cols = tile_log2(1, sb_cols.min(AV1_MAX_TILE_COLS));
    let max_log2_rows = tile_log2(1, sb_rows.min(AV1_MAX_TILE_ROWS));
    let min_log2_tiles = min_log2_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let uniform = gb.get_bit()? != 0;
    if uniform {
        let cols_log2 = read_increment(gb, min_log2_cols as u32, max_log2_cols as u32)? as usize;
        let tw_sb = (sb_cols + (1 << cols_log2) - 1) >> cols_log2;
        fh.tile_cols_log2 = cols_log2 as u8;
        fh.tile_cols = sb_cols.div_ceil(tw_sb.max(1)) as u16;

        let min_log2_rows = min_log2_tiles.saturating_sub(cols_log2);
        let rows_log2 = read_increment(gb, min_log2_rows as u32, max_log2_rows as u32)? as usize;
        let th_sb = (sb_rows + (1 << rows_log2) - 1) >> rows_log2;
        fh.tile_rows_log2 = rows_log2 as u8;
        fh.tile_rows = sb_rows.div_ceil(th_sb.max(1)) as u16;
    } else {
        let mut widest = 0usize;
        let mut start = 0usize;
        let mut cols = 0usize;
        while start < sb_cols && cols < AV1_MAX_TILE_COLS {
            let max_w = (sb_cols - start).min(max_tile_width_sb);
            let w = read_ns(gb, max_w as u32)? as usize + 1;
            widest = widest.max(w);
            start += w;
            cols += 1;
        }
        fh.tile_cols = cols as u16;
        fh.tile_cols_log2 = tile_log2(1, cols) as u8;

        let area_sb = if min_log2_tiles > 0 {
            (sb_rows * sb_cols) >> (min_log2_tiles + 1)
        } else {
            sb_rows * sb_cols
        };
        let max_tile_h = (area_sb / widest.max(1)).max(1);
        start = 0;
        let mut rows = 0usize;
        while start < sb_rows && rows < AV1_MAX_TILE_ROWS {
            let max_h = (sb_rows - start).min(max_tile_h);
            let h = read_ns(gb, max_h as u32)? as usize + 1;
            start += h;
            rows += 1;
        }
        fh.tile_rows = rows as u16;
        fh.tile_rows_log2 = tile_log2(1, rows) as u8;
    }

    if fh.tile_cols_log2 > 0 || fh.tile_rows_log2 > 0 {
        let bits = usize::from(fh.tile_cols_log2) + usize::from(fh.tile_rows_log2);
        fh.context_update_tile_id = gb.get_bits(bits)? as u16;
        fh.tile_size_bytes_minus1 = gb.get_bits(2)? as u8;
    } else {
        fh.context_update_tile_id = 0;
    }
    Ok(())
}

fn parse_quantization_params(
    gb: &mut BitReader<'_>,
    seq: &Av1SequenceHeader,
    fh: &mut Av1FrameHeader,
) -> Result<()> {
    fh.base_q_idx = gb.get_bits(8)? as u8;
    fh.delta_q_y_dc = read_delta_q(gb)?;
    if seq.color_config.num_planes > 1 {
        let diff_uv = if seq.color_config.separate_uv_delta_q {
            gb.get_bit()? != 0
        } else {
            false
        };
        fh.delta_q_u_dc = read_delta_q(gb)?;
        fh.delta_q_u_ac = read_delta_q(gb)?;
        if diff_uv {
            fh.delta_q_v_dc = read_delta_q(gb)?;
            fh.delta_q_v_ac = read_delta_q(gb)?;
        } else {
            fh.delta_q_v_dc = fh.delta_q_u_dc;
            fh.delta_q_v_ac = fh.delta_q_u_ac;
        }
    }
    fh.using_qmatrix = gb.get_bit()? != 0;
    if fh.using_qmatrix {
        fh.qm_y = gb.get_bits(4)? as u8;
        fh.qm_u = gb.get_bits(4)? as u8;
        fh.qm_v = if seq.color_config.separate_uv_delta_q {
            gb.get_bits(4)? as u8
        } else {
            fh.qm_u
        };
    }
    Ok(())
}

fn parse_cdef_params(
    gb: &mut BitReader<'_>,
    seq: &Av1SequenceHeader,
    fh: &mut Av1FrameHeader,
) -> Result<()> {
    if fh.coded_lossless || fh.allow_intrabc || !seq.enable_cdef {
        return Ok(());
    }
    fh.cdef_damping_minus_3 = gb.get_bits(2)? as u8;
    fh.cdef_bits = gb.get_bits(2)? as u8;
    for i in 0..(1usize << fh.cdef_bits) {
        fh.cdef_y_pri_strength[i] = gb.get_bits(4)? as u8;
        fh.cdef_y_sec_strength[i] = gb.get_bits(2)? as u8;
        if seq.color_config.num_planes > 1 {
            fh.cdef_uv_pri_strength[i] = gb.get_bits(4)? as u8;
            fh.cdef_uv_sec_strength[i] = gb.get_bits(2)? as u8;
        }
    }
    Ok(())
}

fn parse_lr_params(
    gb: &mut BitReader<'_>,
    seq: &Av1SequenceHeader,
    fh: &mut Av1FrameHeader,
) -> Result<()> {
    if fh.all_lossless || fh.allow_intrabc || !seq.enable_restoration {
        return Ok(());
    }
    let mut uses_lr = false;
    let mut uses_chroma_lr = false;
    for (i, lr) in fh
        .lr_type
        .iter_mut()
        .enumerate()
        .take(usize::from(seq.color_config.num_planes))
    {
        *lr = gb.get_bits(2)? as u8;
        if *lr != AV1_RESTORE_NONE {
            uses_lr = true;
            if i > 0 {
                uses_chroma_lr = true;
            }
        }
    }
    if uses_lr {
        fh.lr_unit_shift = if seq.use_128x128_superblock {
            read_increment(gb, 1, 2)? as u8
        } else {
            read_increment(gb, 0, 2)? as u8
        };
        fh.lr_uv_shift = if seq.color_config.subsampling_x != 0
            && seq.color_config.subsampling_y != 0
            && uses_chroma_lr
        {
            gb.get_bit()? as u8
        } else {
            0
        };
    }
    Ok(())
}

fn parse_film_grain_params(
    gb: &mut BitReader<'_>,
    seq: &Av1SequenceHeader,
    fh: &mut Av1FrameHeader,
) -> Result<()> {
    if !seq.film_grain_params_present || (!fh.show_frame && !fh.showable_frame) {
        return Ok(());
    }
    let fg = &mut fh.film_grain;
    fg.apply_grain = gb.get_bit()? != 0;
    if !fg.apply_grain {
        return Ok(());
    }
    fg.grain_seed = gb.get_bits(16)? as u16;
    fg.update_grain = if fh.frame_type == AV1_FRAME_INTER {
        gb.get_bit()? != 0
    } else {
        true
    };
    if !fg.update_grain {
        fg.film_grain_params_ref_idx = gb.get_bits(3)? as u8;
        return Ok(());
    }
    fg.num_y_points = gb.get_bits(4)? as u8;
    for _ in 0..fg.num_y_points {
        let _ = gb.get_bits(16)?;
    }
    fg.chroma_scaling_from_luma = if seq.color_config.mono_chrome {
        false
    } else {
        gb.get_bit()? != 0
    };
    if !(seq.color_config.mono_chrome
        || fg.chroma_scaling_from_luma
        || (seq.color_config.subsampling_x == 1
            && seq.color_config.subsampling_y == 1
            && fg.num_y_points == 0))
    {
        fg.num_cb_points = gb.get_bits(4)? as u8;
        for _ in 0..fg.num_cb_points {
            let _ = gb.get_bits(16)?;
        }
        fg.num_cr_points = gb.get_bits(4)? as u8;
        for _ in 0..fg.num_cr_points {
            let _ = gb.get_bits(16)?;
        }
    }
    fg.grain_scaling_minus_8 = gb.get_bits(2)? as u8;
    fg.ar_coeff_lag = gb.get_bits(2)? as u8;
    let num_pos_luma = 2 * usize::from(fg.ar_coeff_lag) * (usize::from(fg.ar_coeff_lag) + 1);
    let num_pos_chroma = if fg.num_y_points > 0 {
        for _ in 0..num_pos_luma {
            let _ = gb.get_bits(8)?;
        }
        num_pos_luma + 1
    } else {
        num_pos_luma
    };
    if fg.chroma_scaling_from_luma || fg.num_cb_points > 0 {
        for _ in 0..num_pos_chroma {
            let _ = gb.get_bits(8)?;
        }
    }
    if fg.chroma_scaling_from_luma || fg.num_cr_points > 0 {
        for _ in 0..num_pos_chroma {
            let _ = gb.get_bits(8)?;
        }
    }
    fg.ar_coeff_shift_minus_6 = gb.get_bits(2)? as u8;
    fg.grain_scale_shift = gb.get_bits(2)? as u8;
    if fg.num_cb_points > 0 {
        let _ = gb.get_bits(25)?;
    }
    if fg.num_cr_points > 0 {
        let _ = gb.get_bits(25)?;
    }
    fg.overlap_flag = gb.get_bit()? != 0;
    fg.clip_to_restricted_range = gb.get_bit()? != 0;
    Ok(())
}

// ---------------------------------------------------------------------------
// Low-level AV1 bitstream primitives (`cbs_av1.c` / `av1dec.c`)
// ---------------------------------------------------------------------------

fn read_u32_bits(gb: &mut BitReader<'_>) -> Result<u32> {
    let hi = gb.get_bits(16)?;
    let lo = gb.get_bits(16)?;
    Ok((hi << 16) | lo)
}

fn read_var_bits(gb: &mut BitReader<'_>, n: usize) -> Result<u32> {
    if n == 0 {
        return Ok(0);
    }
    if n <= 24 {
        gb.get_bits(n)
    } else {
        let hi = gb.get_bits(n - 16)?;
        let lo = gb.get_bits(16)?;
        Ok((hi << 16) | lo)
    }
}

fn read_su(gb: &mut BitReader<'_>, n: usize) -> Result<i32> {
    let v = gb.get_bits(n)?;
    let sign_mask = 1u32 << (n - 1);
    if (v & sign_mask) != 0 {
        Ok(v as i32 - (sign_mask << 1) as i32)
    } else {
        Ok(v as i32)
    }
}

fn read_delta_q(gb: &mut BitReader<'_>) -> Result<i8> {
    if gb.get_bit()? != 0 {
        Ok(read_su(gb, 7)? as i8)
    } else {
        Ok(0)
    }
}

fn read_uvlc(gb: &mut BitReader<'_>) -> Result<u32> {
    let mut zeroes = 0usize;
    while zeroes < 32 {
        if gb.get_bit()? != 0 {
            break;
        }
        zeroes += 1;
    }
    if zeroes >= 32 {
        return Ok(u32::MAX);
    }
    let val = read_var_bits(gb, zeroes)?;
    Ok(val.wrapping_add((1u32 << zeroes) - 1))
}

fn read_ns(gb: &mut BitReader<'_>, n: u32) -> Result<u32> {
    if n <= 1 {
        return Ok(0);
    }
    let w = 32 - n.leading_zeros();
    let m = (1u32 << w) - n;
    let v = if w > 1 {
        gb.get_bits((w - 1) as usize)?
    } else {
        0
    };
    if v < m {
        Ok(v)
    } else {
        let extra = gb.get_bit()?;
        Ok((v << 1) - m + extra)
    }
}

fn read_increment(gb: &mut BitReader<'_>, min: u32, max: u32) -> Result<u32> {
    let mut val = min;
    while val < max {
        if gb.get_bit()? != 0 {
            val += 1;
        } else {
            break;
        }
    }
    Ok(val)
}

fn read_subexp(gb: &mut BitReader<'_>, range_max: u32) -> Result<u32> {
    let max_len = (31 - (range_max - 1).leading_zeros()).saturating_sub(3);
    let len = read_increment(gb, 0, max_len)?;
    let (range_bits, range_offset) = if len != 0 {
        (2 + len, 1u32 << (2 + len))
    } else {
        (3, 0)
    };
    let val = if len < max_len {
        gb.get_bits(range_bits as usize)?
    } else {
        read_ns(gb, range_max - range_offset)?
    };
    Ok(val + range_offset)
}

fn byte_align(gb: &mut BitReader<'_>) -> Result<()> {
    let rem = gb.bits_read() & 7;
    if rem != 0 {
        let _ = gb.get_bits(8 - rem)?;
    }
    Ok(())
}

fn tile_log2(blksize: usize, target: usize) -> usize {
    let mut k = 0usize;
    while (blksize << k) < target {
        k += 1;
    }
    k
}

fn get_relative_dist(seq: &Av1SequenceHeader, a: u32, b: u32) -> i32 {
    if !seq.enable_order_hint {
        return 0;
    }
    let diff = a.wrapping_sub(b);
    let m = 1u32 << seq.order_hint_bits_minus_1;
    ((diff & (m - 1)) as i32) - ((diff & m) as i32)
}

fn inverse_recenter(r: i32, v: u32) -> u32 {
    if v > (2 * r) as u32 {
        v
    } else if (v & 1) != 0 {
        (r as u32).wrapping_sub((v + 1) >> 1)
    } else {
        (r as u32).wrapping_add(v >> 1)
    }
}

fn decode_signed_subexp_with_ref(sub_exp: u32, low: i32, high: i32, r: i32) -> i32 {
    let mx = high - low;
    let r_off = r - low;
    let u = if (r_off << 1) <= mx {
        inverse_recenter(r_off, sub_exp) as i32
    } else {
        mx - 1 - inverse_recenter(mx - 1 - r_off, sub_exp) as i32
    };
    u + low
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_obu_stream_and_sequence_header() {
        // Temporal delimiter OBU (type=2, has_size=1, size=0)
        // + Sequence Header OBU (type=1, has_size=1)
        //   seq_profile=0 (3b), still=1 (1b), reduced_still=1 (1b), level=0 (5b),
        //   fw_bits_m1=7 (4b), fh_bits_m1=7 (4b), max_w_m1=127 (8b), max_h_m1=95 (8b),
        //   sb128=0, filt_intra=0, edge_filt=0, superres=0, cdef=1, lr=0,
        //   high_bd=0, mono=0, color_desc=0, range=0, csp=0 (2b), sep_uv_dq=0,
        //   film_grain=0, trailing_one=1
        let mut bits: Vec<u8> = Vec::new();
        let mut push = |val: u32, n: usize| {
            for i in (0..n).rev() {
                bits.push(((val >> i) & 1) as u8);
            }
        };
        push(0, 3); // profile 0
        push(1, 1); // still_picture
        push(1, 1); // reduced_still_picture_header
        push(0, 5); // level 0
        push(7, 4); // width bits - 1 (8 bits)
        push(7, 4); // height bits - 1 (8 bits)
        push(127, 8); // max_width = 128
        push(95, 8); // max_height = 96
        push(0, 1); // sb128
        push(0, 1); // filter_intra
        push(0, 1); // intra_edge_filter
        push(0, 1); // superres
        push(1, 1); // cdef
        push(0, 1); // restoration
        push(0, 1); // high_bitdepth
        push(0, 1); // mono_chrome
        push(0, 1); // color_description_present
        push(0, 1); // color_range
        push(0, 2); // chroma_sample_position
        push(0, 1); // separate_uv_delta_q
        push(0, 1); // film_grain_params_present
        push(1, 1); // trailing_one_bit
        while bits.len() % 8 != 0 {
            bits.push(0);
        }
        let mut seq_payload = Vec::new();
        for chunk in bits.chunks(8) {
            let mut b = 0u8;
            for &bit in chunk {
                b = (b << 1) | bit;
            }
            seq_payload.push(b);
        }

        let mut pkt = vec![(AV1_OBU_TEMPORAL_DELIMITER << 3) | 0x02, 0x00];
        pkt.push((AV1_OBU_SEQUENCE_HEADER << 3) | 0x02);
        pkt.push(seq_payload.len() as u8);
        pkt.extend_from_slice(&seq_payload);

        let mut bs = Av1BitstreamState::new();
        let obus = bs.parse_packet(&pkt).unwrap();
        assert_eq!(obus.len(), 2);
        assert!(matches!(obus[0], Av1ParsedObu::TemporalDelimiter));
        let seq = bs.sequence_header.as_ref().unwrap();
        assert_eq!(seq.seq_profile, 0);
        assert_eq!(seq.max_width(), 128);
        assert_eq!(seq.max_height(), 96);
        assert!(seq.enable_cdef);
        assert!(!seq.enable_restoration);
        assert_eq!(seq.color_config.pixel_format(), Some(PixelFormat::Yuv420p));
    }
}
