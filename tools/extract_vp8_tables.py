#!/usr/bin/env python3
"""Mechanically extract VP8 static probability and quantizer tables from
FFmpeg/libavcodec/vp8data.{h,c} into src/codec/video/vp8/tables.rs.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
VP8DATA_H = ROOT / "FFmpeg/libavcodec/vp8data.h"
VP8DATA_C = ROOT / "FFmpeg/libavcodec/vp8data.c"
OUT = ROOT / "src/codec/video/vp8/tables.rs"


def strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def extract_c_array(text: str, name: str) -> str:
    m = re.search(rf"\b{re.escape(name)}\s*\[[^\]]*\](?:\s*\[[^\]]*\])*\s*=\s*(\{{.*?\}})\s*;", text, flags=re.S)
    if not m:
        raise ValueError(f"Array {name} not found")
    return m.group(1)


def c_braces_to_rust(body: str) -> str:
    return body.replace("{", "[").replace("}", "]")


def main() -> None:
    h_text = strip_c_comments(VP8DATA_H.read_text())
    c_text = strip_c_comments(VP8DATA_C.read_text())

    mode_contexts = c_braces_to_rust(extract_c_array(h_text, "vp8_mode_contexts"))
    mbsplits = c_braces_to_rust(extract_c_array(h_text, "vp8_mbsplits"))
    mbfirstidx_raw = extract_c_array(h_text, "vp8_mbfirstidx")
    # Pad sub-arrays of vp8_mbfirstidx to length 16 (C zero-initializes tail).
    sub_lists = re.findall(r"\{([^{}]*)\}", mbfirstidx_raw)
    padded_firstidx = []
    for sub in sub_lists:
        vals = [v.strip() for v in sub.split(",") if v.strip()]
        vals += ["0"] * (16 - len(vals))
        padded_firstidx.append("    [" + ", ".join(vals) + "],")
    mbfirstidx = "[\n" + "\n".join(padded_firstidx) + "\n]"

    mbsplit_count = c_braces_to_rust(extract_c_array(h_text, "vp8_mbsplit_count"))
    mbsplit_prob = c_braces_to_rust(extract_c_array(h_text, "vp8_mbsplit_prob"))
    submv_prob = c_braces_to_rust(extract_c_array(h_text, "vp8_submv_prob"))
    pred16x16_prob_intra = c_braces_to_rust(extract_c_array(h_text, "vp8_pred16x16_prob_intra"))
    pred16x16_prob_inter = c_braces_to_rust(extract_c_array(h_text, "vp8_pred16x16_prob_inter"))
    pred8x8c_prob_intra = c_braces_to_rust(extract_c_array(h_text, "vp8_pred8x8c_prob_intra"))
    pred8x8c_prob_inter = c_braces_to_rust(extract_c_array(h_text, "vp8_pred8x8c_prob_inter"))
    pred4x4_prob_inter = c_braces_to_rust(extract_c_array(h_text, "vp8_pred4x4_prob_inter"))
    pred4x4_prob_intra = c_braces_to_rust(extract_c_array(h_text, "vp8_pred4x4_prob_intra"))
    coeff_band = c_braces_to_rust(extract_c_array(h_text, "vp8_coeff_band"))

    # Pad vp8_coeff_band_indexes rows to 10 (trailing -1s / 0s).
    band_raw = extract_c_array(h_text, "vp8_coeff_band_indexes")
    band_rows = re.findall(r"\{([^{}]*)\}", band_raw)
    padded_bands = []
    for row in band_rows:
        vals = [v.strip() for v in row.split(",") if v.strip()]
        vals += ["-1"] * (10 - len(vals))
        padded_bands.append("    [" + ", ".join(vals) + "],")
    coeff_band_indexes = "[\n" + "\n".join(padded_bands) + "\n]"

    token_default_probs = c_braces_to_rust(extract_c_array(h_text, "vp8_token_default_probs"))
    token_update_probs = c_braces_to_rust(extract_c_array(c_text, "ff_vp8_token_update_probs"))
    dc_qlookup = c_braces_to_rust(extract_c_array(h_text, "vp8_dc_qlookup"))
    ac_qlookup = c_braces_to_rust(extract_c_array(h_text, "vp8_ac_qlookup"))
    mv_update_prob = c_braces_to_rust(extract_c_array(h_text, "vp8_mv_update_prob"))
    mv_default_prob = c_braces_to_rust(extract_c_array(h_text, "vp8_mv_default_prob"))

    cat1 = c_braces_to_rust(extract_c_array(h_text, "vp8_dct_cat1_prob"))
    cat2 = c_braces_to_rust(extract_c_array(h_text, "vp8_dct_cat2_prob"))
    cat3 = c_braces_to_rust(extract_c_array(c_text, "vp8_dct_cat3_prob"))
    cat4 = c_braces_to_rust(extract_c_array(c_text, "vp8_dct_cat4_prob"))
    cat5 = c_braces_to_rust(extract_c_array(c_text, "vp8_dct_cat5_prob"))
    cat6 = c_braces_to_rust(extract_c_array(c_text, "vp8_dct_cat6_prob"))

    out = f"""//! VP8 static probability, tree, and dequantization tables — mechanically
//! extracted from `FFmpeg/libavcodec/vp8data.h` and `vp8data.c` by
//! `tools/extract_vp8_tables.py`.

// 4x4 intra prediction mode constants (matching `libavcodec/h264pred.h`).
pub const VERT_PRED: u8 = 0;
pub const HOR_PRED: u8 = 1;
pub const DC_PRED: u8 = 2;
pub const DIAG_DOWN_LEFT_PRED: u8 = 3;
pub const DIAG_DOWN_RIGHT_PRED: u8 = 4;
pub const VERT_RIGHT_PRED: u8 = 5;
pub const HOR_DOWN_PRED: u8 = 6;
pub const VERT_LEFT_PRED: u8 = 7;
pub const HOR_UP_PRED: u8 = 8;
pub const TM_VP8_PRED: u8 = 9;
pub const VERT_VP8_PRED: u8 = 10;
pub const DC_127_PRED: u8 = 12;
pub const DC_129_PRED: u8 = 13;
pub const HOR_VP8_PRED: u8 = 14;

// 8x8 / 16x16 intra prediction mode constants (`h264pred.h`).
pub const DC_PRED8X8: u8 = 0;
pub const HOR_PRED8X8: u8 = 1;
pub const VERT_PRED8X8: u8 = 2;
pub const PLANE_PRED8X8: u8 = 3;
pub const LEFT_DC_PRED8X8: u8 = 4;
pub const TOP_DC_PRED8X8: u8 = 5;
pub const DC_128_PRED8X8: u8 = 6;
pub const DC_127_PRED8X8: u8 = 7;
pub const DC_129_PRED8X8: u8 = 8;

// Macroblock mode constants (`vp8.h`).
pub const MODE_I4X4: u8 = 4;
pub const VP8_MVMODE_ZERO: u8 = 5;
pub const VP8_MVMODE_MV: u8 = 6;
pub const VP8_MVMODE_SPLIT: u8 = 7;

// Split-MV partitioning modes (`vp8.h`).
pub const VP8_SPLITMVMODE_16X8: u8 = 0;
pub const VP8_SPLITMVMODE_8X16: u8 = 1;
pub const VP8_SPLITMVMODE_8X8: u8 = 2;
pub const VP8_SPLITMVMODE_4X4: u8 = 3;
pub const VP8_SPLITMVMODE_NONE: u8 = 4;

// Reference frame indices (`VP8FrameType` in `vp8.h`).
pub const VP8_FRAME_CURRENT: u8 = 0;
pub const VP8_FRAME_PREVIOUS: u8 = 1;
pub const VP8_FRAME_GOLDEN: u8 = 2;
pub const VP8_FRAME_ALTREF: u8 = 3;

/// `ff_zigzag_scan` (4x4 row-major zigzag order from `libavcodec/mathtables.c`).
pub const ZIGZAG_SCAN_4X4: [usize; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

/// Map 16x16 intra mode to equivalent 4x4 mode for neighbor mode tracking.
pub const VP8_PRED4X4_MODE: [u8; 4] = [
    DC_PRED,
    HOR_PRED,
    VERT_PRED,
    TM_VP8_PRED,
];

pub const VP8_PRED16X16_TREE_INTRA: [[i8; 2]; 4] = [
    [-(MODE_I4X4 as i8), 1],
    [2, 3],
    [-(DC_PRED8X8 as i8), -(VERT_PRED8X8 as i8)],
    [-(HOR_PRED8X8 as i8), -(PLANE_PRED8X8 as i8)],
];

pub const VP8_PRED16X16_TREE_INTER: [[i8; 2]; 4] = [
    [-(DC_PRED8X8 as i8), 1],
    [2, 3],
    [-(VERT_PRED8X8 as i8), -(HOR_PRED8X8 as i8)],
    [-(PLANE_PRED8X8 as i8), -(MODE_I4X4 as i8)],
];

pub const VP8_PRED4X4_TREE: [[i8; 2]; 9] = [
    [-(DC_PRED as i8), 1],
    [-(TM_VP8_PRED as i8), 2],
    [-(VERT_PRED as i8), 3],
    [4, 6],
    [-(HOR_PRED as i8), 5],
    [-(DIAG_DOWN_RIGHT_PRED as i8), -(VERT_RIGHT_PRED as i8)],
    [-(DIAG_DOWN_LEFT_PRED as i8), 7],
    [-(VERT_LEFT_PRED as i8), 8],
    [-(HOR_DOWN_PRED as i8), -(HOR_UP_PRED as i8)],
];

pub const VP8_PRED8X8C_TREE: [[i8; 2]; 3] = [
    [-(DC_PRED8X8 as i8), 1],
    [-(VERT_PRED8X8 as i8), 2],
    [-(HOR_PRED8X8 as i8), -(PLANE_PRED8X8 as i8)],
];

pub const VP8_MODE_CONTEXTS: [[u8; 4]; 6] = {mode_contexts};

pub const VP8_MBSPLITS: [[u8; 16]; 5] = {mbsplits};

pub const VP8_MBFIRSTIDX: [[u8; 16]; 4] = {mbfirstidx};

pub const VP8_MBSPLIT_COUNT: [u8; 4] = {mbsplit_count};

pub const VP8_MBSPLIT_PROB: [u8; 3] = {mbsplit_prob};

pub const VP8_SUBMV_PROB: [[u8; 3]; 5] = {submv_prob};

pub const VP8_PRED16X16_PROB_INTRA: [u8; 4] = {pred16x16_prob_intra};
pub const VP8_PRED16X16_PROB_INTER: [u8; 4] = {pred16x16_prob_inter};
pub const VP8_PRED8X8C_PROB_INTRA: [u8; 3] = {pred8x8c_prob_intra};
pub const VP8_PRED8X8C_PROB_INTER: [u8; 3] = {pred8x8c_prob_inter};
pub const VP8_PRED4X4_PROB_INTER: [u8; 9] = {pred4x4_prob_inter};

pub const VP8_PRED4X4_PROB_INTRA: [[[u8; 9]; 10]; 10] = {pred4x4_prob_intra};

pub const VP8_COEFF_BAND: [usize; 16] = {coeff_band};

pub const VP8_COEFF_BAND_INDEXES: [[i8; 10]; 8] = {coeff_band_indexes};

pub const VP8_DCT_CAT1_PROB: [u8; 2] = {cat1};
pub const VP8_DCT_CAT2_PROB: [u8; 3] = {cat2};
pub const VP8_DCT_CAT3_PROB: [u8; 4] = {cat3};
pub const VP8_DCT_CAT4_PROB: [u8; 5] = {cat4};
pub const VP8_DCT_CAT5_PROB: [u8; 6] = {cat5};
pub const VP8_DCT_CAT6_PROB: [u8; 12] = {cat6};

pub const VP8_DCT_CAT_PROB: [&[u8]; 4] = [
    &VP8_DCT_CAT3_PROB,
    &VP8_DCT_CAT4_PROB,
    &VP8_DCT_CAT5_PROB,
    &VP8_DCT_CAT6_PROB,
];

pub const VP8_TOKEN_DEFAULT_PROBS: [[[[u8; 11]; 3]; 8]; 4] = {token_default_probs};

pub const VP8_TOKEN_UPDATE_PROBS: [[[[u8; 11]; 3]; 8]; 4] = {token_update_probs};

pub const VP8_DC_QLOOKUP: [u8; 128] = {dc_qlookup};

pub const VP8_AC_QLOOKUP: [u16; 128] = {ac_qlookup};

pub const VP8_MV_UPDATE_PROB: [[u8; 19]; 2] = {mv_update_prob};

pub const VP8_MV_DEFAULT_PROB: [[u8; 19]; 2] = {mv_default_prob};
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(out)
    print(f"Wrote {OUT} ({len(out)} bytes)")


if __name__ == "__main__":
    main()
