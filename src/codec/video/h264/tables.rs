//! H.264 tables — extracted verbatim from `libavcodec/h264_cavlc.c` and
//! `libavcodec/h264data.c` (baseline/CAVLC subset; triangular VLC rows
//! are zero-padded to their C widths exactly as the C initializers see
//! them). Regenerate with the python extractor noted in h264.rs;
//! do not hand-edit — the C arrays are the spec here.
#![allow(clippy::all)]

/// `coeff_token_len[0]` (h264_cavlc.c) — flat [68].
pub static COEFF_TOKEN_LEN_0: [u8; 68] = [
    1, 0, 0, 0, 6, 2, 0, 0, 8, 6, 3, 0, 9, 8, 7, 5, 10, 9, 8, 6, 11, 10, 9, 7, 13, 11, 10, 8, 13,
    13, 11, 9, 13, 13, 13, 10, 14, 14, 13, 11, 14, 14, 14, 13, 15, 15, 14, 14, 15, 15, 15, 14, 16,
    15, 15, 15, 16, 16, 16, 15, 16, 16, 16, 16, 16, 16, 16, 16,
];

/// `coeff_token_len[1]` (h264_cavlc.c) — flat [68].
pub static COEFF_TOKEN_LEN_1: [u8; 68] = [
    2, 0, 0, 0, 6, 2, 0, 0, 6, 5, 3, 0, 7, 6, 6, 4, 8, 6, 6, 4, 8, 7, 7, 5, 9, 8, 8, 6, 11, 9, 9,
    6, 11, 11, 11, 7, 12, 11, 11, 9, 12, 12, 12, 11, 12, 12, 12, 11, 13, 13, 13, 12, 13, 13, 13,
    13, 13, 14, 13, 13, 14, 14, 14, 13, 14, 14, 14, 14,
];

/// `coeff_token_len[2]` (h264_cavlc.c) — flat [68].
pub static COEFF_TOKEN_LEN_2: [u8; 68] = [
    4, 0, 0, 0, 6, 4, 0, 0, 6, 5, 4, 0, 6, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 6, 6, 4, 7, 6, 6, 4,
    8, 7, 7, 5, 8, 8, 7, 6, 9, 8, 8, 7, 9, 9, 8, 8, 9, 9, 9, 8, 10, 9, 9, 9, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10,
];

/// `coeff_token_len[3]` (h264_cavlc.c) — flat [68].
pub static COEFF_TOKEN_LEN_3: [u8; 68] = [
    6, 0, 0, 0, 6, 6, 0, 0, 6, 6, 6, 0, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6,
];

/// `coeff_token_bits[0]` (h264_cavlc.c) — flat [68].
pub static COEFF_TOKEN_BITS_0: [u8; 68] = [
    1, 0, 0, 0, 5, 1, 0, 0, 7, 4, 1, 0, 7, 6, 5, 3, 7, 6, 5, 3, 7, 6, 5, 4, 15, 6, 5, 4, 11, 14, 5,
    4, 8, 10, 13, 4, 15, 14, 9, 4, 11, 10, 13, 12, 15, 14, 9, 12, 11, 10, 13, 8, 15, 1, 9, 12, 11,
    14, 13, 8, 7, 10, 9, 12, 4, 6, 5, 8,
];

/// `coeff_token_bits[1]` (h264_cavlc.c) — flat [68].
pub static COEFF_TOKEN_BITS_1: [u8; 68] = [
    3, 0, 0, 0, 11, 2, 0, 0, 7, 7, 3, 0, 7, 10, 9, 5, 7, 6, 5, 4, 4, 6, 5, 6, 7, 6, 5, 8, 15, 6, 5,
    4, 11, 14, 13, 4, 15, 10, 9, 4, 11, 14, 13, 12, 8, 10, 9, 8, 15, 14, 13, 12, 11, 10, 9, 12, 7,
    11, 6, 8, 9, 8, 10, 1, 7, 6, 5, 4,
];

/// `coeff_token_bits[2]` (h264_cavlc.c) — flat [68].
pub static COEFF_TOKEN_BITS_2: [u8; 68] = [
    15, 0, 0, 0, 15, 14, 0, 0, 11, 15, 13, 0, 8, 12, 14, 12, 15, 10, 11, 11, 11, 8, 9, 10, 9, 14,
    13, 9, 8, 10, 9, 8, 15, 14, 13, 13, 11, 14, 10, 12, 15, 10, 13, 12, 11, 14, 9, 12, 8, 10, 13,
    8, 13, 7, 9, 12, 9, 12, 11, 10, 5, 8, 7, 6, 1, 4, 3, 2,
];

/// `coeff_token_bits[3]` (h264_cavlc.c) — flat [68].
pub static COEFF_TOKEN_BITS_3: [u8; 68] = [
    3, 0, 0, 0, 0, 1, 0, 0, 4, 5, 6, 0, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
    47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
];

/// `chroma_dc_coeff_token_len` (h264_cavlc.c) — flat [4*5].
pub static CHROMA_DC_TOKEN_LEN: [u8; 20] =
    [2, 0, 0, 0, 6, 1, 0, 0, 6, 6, 3, 0, 6, 7, 7, 6, 6, 8, 8, 7];

/// `chroma_dc_coeff_token_bits` (h264_cavlc.c) — flat [4*5].
pub static CHROMA_DC_TOKEN_BITS: [u8; 20] =
    [1, 0, 0, 0, 7, 1, 0, 0, 4, 6, 1, 0, 3, 3, 2, 5, 2, 3, 2, 0];

/// `total_zeros_len[0]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_0: [u8; 16] = [1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9];

/// `total_zeros_len[1]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_1: [u8; 16] = [3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6, 0];

/// `total_zeros_len[2]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_2: [u8; 16] = [4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6, 0, 0];

/// `total_zeros_len[3]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_3: [u8; 16] = [5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5, 0, 0, 0];

/// `total_zeros_len[4]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_4: [u8; 16] = [4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5, 0, 0, 0, 0];

/// `total_zeros_len[5]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_5: [u8; 16] = [6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6, 0, 0, 0, 0, 0];

/// `total_zeros_len[6]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_6: [u8; 16] = [6, 5, 3, 3, 3, 2, 3, 4, 3, 6, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[7]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_7: [u8; 16] = [6, 4, 5, 3, 2, 2, 3, 3, 6, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[8]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_8: [u8; 16] = [6, 6, 4, 2, 2, 3, 2, 5, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[9]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_9: [u8; 16] = [5, 5, 3, 2, 2, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[10]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_10: [u8; 16] = [4, 4, 3, 3, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[11]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_11: [u8; 16] = [4, 4, 2, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[12]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_12: [u8; 16] = [3, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[13]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_13: [u8; 16] = [2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[14]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_14: [u8; 16] = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_len[15]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_LEN_15: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[0]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_0: [u8; 16] = [1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1];

/// `total_zeros_bits[1]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_1: [u8; 16] = [7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0, 0];

/// `total_zeros_bits[2]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_2: [u8; 16] = [5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0, 0, 0];

/// `total_zeros_bits[3]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_3: [u8; 16] = [3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0, 0, 0, 0];

/// `total_zeros_bits[4]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_4: [u8; 16] = [5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0, 0, 0, 0, 0];

/// `total_zeros_bits[5]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_5: [u8; 16] = [1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[6]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_6: [u8; 16] = [1, 1, 5, 4, 3, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[7]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_7: [u8; 16] = [1, 1, 1, 3, 3, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[8]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_8: [u8; 16] = [1, 0, 1, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[9]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_9: [u8; 16] = [1, 0, 1, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[10]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_10: [u8; 16] = [0, 1, 1, 2, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[11]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_11: [u8; 16] = [0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[12]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_12: [u8; 16] = [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[13]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_13: [u8; 16] = [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[14]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_14: [u8; 16] = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `total_zeros_bits[15]` (h264_cavlc.c) — zero-padded.
pub static TOTAL_ZEROS_BITS_15: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `chroma_dc_total_zeros_len[0]` (h264_cavlc.c).
pub static CHROMA_DC_TZ_LEN_0: [u8; 4] = [1, 2, 3, 3];

/// `chroma_dc_total_zeros_len[1]` (h264_cavlc.c).
pub static CHROMA_DC_TZ_LEN_1: [u8; 4] = [1, 2, 2, 0];

/// `chroma_dc_total_zeros_len[2]` (h264_cavlc.c).
pub static CHROMA_DC_TZ_LEN_2: [u8; 4] = [1, 1, 0, 0];

/// `chroma_dc_total_zeros_bits[0]` (h264_cavlc.c).
pub static CHROMA_DC_TZ_BITS_0: [u8; 4] = [1, 1, 1, 0];

/// `chroma_dc_total_zeros_bits[1]` (h264_cavlc.c).
pub static CHROMA_DC_TZ_BITS_1: [u8; 4] = [1, 1, 0, 0];

/// `chroma_dc_total_zeros_bits[2]` (h264_cavlc.c).
pub static CHROMA_DC_TZ_BITS_2: [u8; 4] = [1, 0, 0, 0];

/// `run_len[0]` (h264_cavlc.c) — zero-padded.
pub static RUN_LEN_0: [u8; 16] = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_len[1]` (h264_cavlc.c) — zero-padded.
pub static RUN_LEN_1: [u8; 16] = [1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_len[2]` (h264_cavlc.c) — zero-padded.
pub static RUN_LEN_2: [u8; 16] = [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_len[3]` (h264_cavlc.c) — zero-padded.
pub static RUN_LEN_3: [u8; 16] = [2, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_len[4]` (h264_cavlc.c) — zero-padded.
pub static RUN_LEN_4: [u8; 16] = [2, 2, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_len[5]` (h264_cavlc.c) — zero-padded.
pub static RUN_LEN_5: [u8; 16] = [2, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_len[6]` (h264_cavlc.c) — zero-padded.
pub static RUN_LEN_6: [u8; 16] = [3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0];

/// `run_bits[0]` (h264_cavlc.c) — zero-padded.
pub static RUN_BITS_0: [u8; 16] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_bits[1]` (h264_cavlc.c) — zero-padded.
pub static RUN_BITS_1: [u8; 16] = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_bits[2]` (h264_cavlc.c) — zero-padded.
pub static RUN_BITS_2: [u8; 16] = [3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_bits[3]` (h264_cavlc.c) — zero-padded.
pub static RUN_BITS_3: [u8; 16] = [3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_bits[4]` (h264_cavlc.c) — zero-padded.
pub static RUN_BITS_4: [u8; 16] = [3, 2, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_bits[5]` (h264_cavlc.c) — zero-padded.
pub static RUN_BITS_5: [u8; 16] = [3, 0, 1, 3, 2, 5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// `run_bits[6]` (h264_cavlc.c) — zero-padded.
pub static RUN_BITS_6: [u8; 16] = [7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0];

/// `ff_h264_golomb_to_pict_type[5]` (h264data.c:37).
pub static GOLOMB_TO_PICT_TYPE: [u8; 5] = [2, 3, 1, 4, 5];

/// `ff_h264_i_mb_type_info` (h264data.c:66) as numeric triplets {type, cbp, pred_mode}; type codes are port-internal (0=4x4, 1=16x16, 25=PCM), 255 encodes C's -1.
pub static I_MB_TYPE_INFO: [u8; 78] = [
    0, 255, 255, 1, 0, 2, 1, 0, 1, 1, 0, 0, 1, 0, 3, 1, 16, 2, 1, 16, 1, 1, 16, 0, 1, 16, 3, 1, 32,
    2, 1, 32, 1, 1, 32, 0, 1, 32, 3, 1, 15, 2, 1, 15, 1, 1, 15, 0, 1, 15, 3, 1, 31, 2, 1, 31, 1, 1,
    31, 0, 1, 31, 3, 1, 47, 2, 1, 47, 1, 1, 47, 0, 1, 47, 3, 25, 255, 255,
];

/// `ff_h264_golomb_to_intra4x4_cbp[48]` (h264data.c).
pub static GOLOMB_TO_INTRA4X4_CBP: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// `ff_h264_golomb_to_inter_cbp[48]` (h264data.c).
pub static GOLOMB_TO_INTER_CBP: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// `ff_h264_dequant4_coeff_init[6][3]` (h264data.c) — flat.
pub static DEQUANT4_COEFF_INIT: [u8; 18] = [
    10, 13, 16, 11, 14, 18, 13, 16, 20, 14, 18, 23, 16, 20, 25, 18, 23, 29,
];

/// `ff_h264_quant_div6[QP_MAX_NUM+1]` (h264data.c).
pub static QUANT_DIV6: [u8; 88] = [
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5,
    5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 10, 10, 10,
    10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 14, 14, 14,
    14,
];

/// `ff_h264_quant_rem6[QP_MAX_NUM+1]` (h264data.c).
pub static QUANT_REM6: [u8; 88] = [
    0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1,
    2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3,
    4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3,
];

/// `ff_h264_chroma_dc_scan[4]` (h264data.c:54) — resolved from its (x + y*2)*16 arithmetic.
pub static CHROMA_DC_SCAN: [u8; 4] = [0, 16, 32, 48];

/// `ff_h264_b_mb_type_info` (h264data.c:110) — rows encoded as
/// [shape, count, l0p0, l0p1, l1p0, l1p1]: shape 0=16x16, 1=16x8,
/// 2=8x16, 3=8x8 (row 22 only; row 0 = B_Direct_16x16, decoded in
/// place); l0pN/l1pN = partition N uses list0/list1 (16x16 uses p0).
pub static B_MB_TYPE_INFO: [u8; 23 * 6] = [
    0, 1, 1, 0, 1, 0, // 0: B_Direct_16x16
    0, 1, 1, 0, 0, 0, // 1: B_L0_16x16
    0, 1, 0, 0, 1, 0, // 2: B_L1_16x16
    0, 1, 1, 0, 1, 0, // 3: B_Bi_16x16
    1, 2, 1, 1, 0, 0, // 4: B_L0_L0_16x8
    2, 2, 1, 1, 0, 0, // 5: B_L0_L0_8x16
    1, 2, 0, 0, 1, 1, // 6: B_L1_L1_16x8
    2, 2, 0, 0, 1, 1, // 7: B_L1_L1_8x16
    1, 2, 1, 0, 0, 1, // 8: B_L0_L1_16x8
    2, 2, 1, 0, 0, 1, // 9: B_L0_L1_8x16
    1, 2, 0, 1, 1, 0, // 10: B_L1_L0_16x8
    2, 2, 0, 1, 1, 0, // 11: B_L1_L0_8x16
    1, 2, 1, 1, 0, 1, // 12: B_L0_Bi_16x8
    2, 2, 1, 1, 0, 1, // 13: B_L0_Bi_8x16
    1, 2, 0, 1, 1, 1, // 14: B_L1_Bi_16x8
    2, 2, 0, 1, 1, 1, // 15: B_L1_Bi_8x16
    1, 2, 1, 1, 1, 0, // 16: B_Bi_L0_16x8
    2, 2, 1, 1, 1, 0, // 17: B_Bi_L0_8x16
    1, 2, 1, 0, 1, 1, // 18: B_Bi_L1_16x8
    2, 2, 1, 0, 1, 1, // 19: B_Bi_L1_8x16
    1, 2, 1, 1, 1, 1, // 20: B_Bi_Bi_16x8
    2, 2, 1, 1, 1, 1, // 21: B_Bi_Bi_8x16
    3, 4, 1, 1, 1, 1, // 22: B_8x8
];

/// `ff_h264_b_sub_mb_type_info` (h264data.c:136) — rows
/// [shape, count, l0, l1]: shape 0=sub8x8, 1=sub8x4, 2=sub4x8,
/// 3=sub4x4 (3-4 = B_Direct_8x8 rows, decoded in place).
pub static B_SUB_MB_TYPE_INFO: [u8; 13 * 4] = [
    0, 1, 1, 1, // 0: B_Direct_8x8
    0, 1, 1, 0, // 1: B_L0_8x8
    0, 1, 0, 1, // 2: B_L1_8x8
    0, 1, 1, 1, // 3: B_Bi_8x8
    1, 2, 1, 0, // 4: B_L0_8x4
    2, 2, 1, 0, // 5: B_L0_4x8
    1, 2, 0, 1, // 6: B_L1_8x4
    2, 2, 0, 1, // 7: B_L1_4x8
    1, 2, 1, 1, // 8: B_Bi_8x4
    2, 2, 1, 1, // 9: B_Bi_4x8
    0, 4, 1, 0, // 10: B_L0_4x4
    0, 4, 0, 1, // 11: B_L1_4x4
    0, 4, 1, 1, // 12: B_Bi_4x4
];

/// `default_scaling4[2][16]` (h264_ps.c:42) — JVT default 4×4 matrices (intra, inter).
pub static DEFAULT_SCALING4: [[u8; 16]; 2] = [
    [
        6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42,
    ],
    [
        10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34,
    ],
];

/// `default_scaling8[2][64]` (h264_ps.c:49) — JVT default 8×8 matrices (intra, inter).
pub static DEFAULT_SCALING8: [[u8; 64]; 2] = [
    [
        6, 10, 13, 16, 18, 23, 25, 27, 10, 11, 16, 18, 23, 25, 27, 29, 13, 16, 18, 23, 25, 27, 29,
        31, 16, 18, 23, 25, 27, 29, 31, 33, 18, 23, 25, 27, 29, 31, 33, 36, 23, 25, 27, 29, 31, 33,
        36, 38, 25, 27, 29, 31, 33, 36, 38, 40, 27, 29, 31, 33, 36, 38, 40, 42,
    ],
    [
        9, 13, 15, 17, 19, 21, 22, 24, 13, 13, 17, 19, 21, 22, 24, 25, 15, 17, 19, 21, 22, 24, 25,
        27, 17, 19, 21, 22, 24, 25, 27, 28, 19, 21, 22, 24, 25, 27, 28, 30, 21, 22, 24, 25, 27, 28,
        30, 32, 22, 24, 25, 27, 28, 30, 32, 33, 24, 25, 27, 28, 30, 32, 33, 35,
    ],
];

/// `ff_zigzag_direct[64]` (mathtables.c:137) — untransposed 8×8 zigzag order
/// (used directly by `decode_scaling_list`).
pub static ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `ff_zigzag_scan[16]` (mathtables.c:148) — untransposed 4×4 zigzag order
/// (used by `decode_scaling_list`).
pub static ZIGZAG_SCAN4_RAW: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// `h->zigzag_scan8x8[64]` (`TRANSPOSE(ff_zigzag_direct[i])`, h264_slice.c:796).
pub static ZIGZAG_SCAN8X8: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let x = ZIGZAG_DIRECT[i];
        t[i] = (x >> 3) | ((x & 7) << 3);
        i += 1;
    }
    t
};

/// `h->zigzag_scan8x8_cavlc[64]` (`TRANSPOSE(zigzag_scan8x8_cavlc[i])`, h264_slice.c:99/797).
pub static ZIGZAG_SCAN8X8_CAVLC: [u8; 64] = {
    const RAW: [u8; 64] = [
        0, 9, 17, 18, 12, 40, 27, 7, 35, 57, 29, 30, 58, 38, 53, 47, 1, 2, 24, 11, 19, 48, 20, 14,
        42, 50, 22, 37, 59, 31, 60, 55, 8, 3, 32, 4, 26, 41, 13, 21, 49, 43, 15, 44, 52, 39, 61,
        62, 16, 10, 25, 5, 33, 34, 6, 28, 56, 36, 23, 51, 45, 46, 54, 63,
    ];
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let x = RAW[i];
        t[i] = (x >> 3) | ((x & 7) << 3);
        i += 1;
    }
    t
};

/// `ff_h264_dequant8_coeff_init_scan[16]` (h264data.c:161).
pub static DEQUANT8_COEFF_INIT_SCAN: [u8; 16] = [0, 3, 4, 3, 3, 1, 5, 1, 4, 5, 2, 5, 3, 1, 5, 1];

/// `ff_h264_dequant8_coeff_init[6][6]` (h264data.c:165).
pub static DEQUANT8_COEFF_INIT: [[u8; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// `significant_coeff_flag_offset_8x8[0][63]` (h264_cabac.c:1609, frame mode).
pub static SIG_COEFF_FLAG_OFFSET_8X8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12,
];
