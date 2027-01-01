#!/usr/bin/env python3
"""Mechanically extract VP9 static tables from FFmpeg/libavcodec/vp9data.c and
FFmpeg/libavcodec/vp9dsp.c into src/codec/video/vp9/tables.rs.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
VP9DATA_C = ROOT / "FFmpeg/libavcodec/vp9data.c"
VP9DSP_C = ROOT / "FFmpeg/libavcodec/vp9dsp.c"
OUT = ROOT / "src/codec/video/vp9/tables.rs"


def strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def extract_c_init(text: str, name: str) -> str:
    m = re.search(
        rf"\b{re.escape(name)}\b(?:\s*\[[^\]]*\])*\s*=\s*(\{{.*?\}})\s*;",
        text,
        flags=re.S,
    )
    if not m:
        raise ValueError(f"Initializer for {name} not found")
    return m.group(1)


def c_braces_to_rust(body: str) -> str:
    return body.replace("{", "[").replace("}", "]")


def parse_int_list(body: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", body)]


def format_1d(vals: list[int], per_line: int = 16) -> str:
    lines = []
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(str(v) for v in vals[i : i + per_line])
        lines.append(f"    {chunk},")
    return "[\n" + "\n".join(lines) + "\n]"


def format_nb(vals: list[int], per_line: int = 8) -> str:
    pairs = [f"[{vals[i]}, {vals[i + 1]}]" for i in range(0, len(vals), 2)]
    lines = []
    for i in range(0, len(pairs), per_line):
        lines.append("    " + ", ".join(pairs[i : i + per_line]) + ",")
    return "[\n" + "\n".join(lines) + "\n]"


def main() -> None:
    d_text = strip_c_comments(VP9DATA_C.read_text())
    dsp_text = strip_c_comments(VP9DSP_C.read_text())

    bwh_tab = c_braces_to_rust(extract_c_init(d_text, "ff_vp9_bwh_tab"))
    kf_part = c_braces_to_rust(extract_c_init(d_text, "ff_vp9_default_kf_partition_probs"))
    kf_ymode = c_braces_to_rust(extract_c_init(d_text, "ff_vp9_default_kf_ymode_probs"))
    kf_uvmode = c_braces_to_rust(extract_c_init(d_text, "ff_vp9_default_kf_uvmode_probs"))
    dc_qlookup = c_braces_to_rust(extract_c_init(d_text, "ff_vp9_dc_qlookup"))
    ac_qlookup = c_braces_to_rust(extract_c_init(d_text, "ff_vp9_ac_qlookup"))

    scan_names = [
        ("DEFAULT_SCAN_4X4", "ff_vp9_default_scan_4x4", 16),
        ("COL_SCAN_4X4", "ff_vp9_col_scan_4x4", 16),
        ("ROW_SCAN_4X4", "ff_vp9_row_scan_4x4", 16),
        ("DEFAULT_SCAN_8X8", "ff_vp9_default_scan_8x8", 64),
        ("COL_SCAN_8X8", "ff_vp9_col_scan_8x8", 64),
        ("ROW_SCAN_8X8", "ff_vp9_row_scan_8x8", 64),
        ("DEFAULT_SCAN_16X16", "ff_vp9_default_scan_16x16", 256),
        ("COL_SCAN_16X16", "ff_vp9_col_scan_16x16", 256),
        ("ROW_SCAN_16X16", "ff_vp9_row_scan_16x16", 256),
        ("DEFAULT_SCAN_32X32", "ff_vp9_default_scan_32x32", 1024),
    ]

    scan_defs = []
    for rust_name, c_name, n in scan_names:
        vals = parse_int_list(extract_c_init(d_text, c_name))
        assert len(vals) == n, (c_name, len(vals), n)
        scan_defs.append(f"pub const {rust_name}: [u16; {n}] = {format_1d(vals)};")

        nb_vals = parse_int_list(extract_c_init(d_text, c_name + "_nb"))
        assert len(nb_vals) == n * 2, (c_name + "_nb", len(nb_vals), n * 2)
        scan_defs.append(f"pub const {rust_name}_NB: [[u16; 2]; {n}] = {format_nb(nb_vals)};")

    pareto8 = c_braces_to_rust(extract_c_init(d_text, "ff_vp9_model_pareto8"))

    # ff_vp9_default_coef_probs[4][2][2][6][6][3] has band 0 with only 3 contexts
    # in C (contexts 3..6 are zero-initialized by C). Parse and pad to [6][3].
    def pad_coef_probs(raw: str) -> str:
        # Convert nested C braces to Python lists via ast.literal_eval
        import ast

        arr = ast.literal_eval(c_braces_to_rust(raw))
        assert len(arr) == 4
        lines = ["["]
        for tx in arr:
            assert len(tx) == 2
            lines.append("    [")
            for pl in tx:
                assert len(pl) == 2
                lines.append("        [")
                for ref in pl:
                    assert len(ref) == 6
                    lines.append("            [")
                    for b_idx, band in enumerate(ref):
                        padded = list(band) + [[0, 0, 0]] * (6 - len(band))
                        assert len(padded) == 6
                        inner = ", ".join(f"[{p[0]:3d}, {p[1]:3d}, {p[2]:3d}]" for p in padded)
                        lines.append(f"                [{inner}],")
                    lines.append("            ],")
                lines.append("        ],")
            lines.append("    ],")
        lines.append("]")
        return "\n".join(lines)

    default_coef = pad_coef_probs(extract_c_init(d_text, "ff_vp9_default_coef_probs"))

    # Parse ff_vp9_subpel_filters[3][16][8] ordered by enum FilterMode:
    # FILTER_8TAP_SMOOTH=0, FILTER_8TAP_REGULAR=1, FILTER_8TAP_SHARP=2
    subpel_raw = re.search(
        r"ff_vp9_subpel_filters\)\s*\[3\]\[16\]\[8\]\s*=\s*(\{.*?\})\s*;",
        dsp_text,
        flags=re.S,
    )
    if not subpel_raw:
        raise ValueError("ff_vp9_subpel_filters not found")
    subpel_body = subpel_raw.group(1)

    def extract_filter_block(tag: str) -> str:
        m = re.search(rf"\[{tag}\]\s*=\s*\{{(.*?)\n\s*\}}", subpel_body, flags=re.S)
        if not m:
            raise ValueError(f"filter block {tag} not found")
        vals = parse_int_list(m.group(1))
        assert len(vals) == 16 * 8, (tag, len(vals))
        rows = []
        for i in range(16):
            row = ", ".join(f"{v:4d}" for v in vals[i * 8 : (i + 1) * 8])
            rows.append(f"        [{row}],")
        return "    [\n" + "\n".join(rows) + "\n    ],"

    subpel_rust = (
        "[\n"
        + extract_filter_block("FILTER_8TAP_SMOOTH")
        + "\n"
        + extract_filter_block("FILTER_8TAP_REGULAR")
        + "\n"
        + extract_filter_block("FILTER_8TAP_SHARP")
        + "\n]"
    )

    # Parse ff_vp9_default_probs fields cleanly as sequential integer groups
    dp_raw = extract_c_init(d_text, "ff_vp9_default_probs")
    dp_nums = parse_int_list(dp_raw)
    idx = 0

    def take(n: int) -> list[int]:
        nonlocal idx
        res = dp_nums[idx : idx + n]
        idx += n
        return res

    def shape2(rows: int, cols: int) -> str:
        out = []
        for _ in range(rows):
            out.append("        [" + ", ".join(str(x) for x in take(cols)) + "],")
        return "[\n" + "\n".join(out) + "\n    ]"

    def shape3(d0: int, d1: int, d2: int) -> str:
        out = []
        for _ in range(d0):
            inner = []
            for _ in range(d1):
                inner.append("            [" + ", ".join(str(x) for x in take(d2)) + "],")
            out.append("        [\n" + "\n".join(inner) + "\n        ],")
        return "[\n" + "\n".join(out) + "\n    ]"

    def take_mv_comp() -> str:
        sign = take(1)[0]
        classes = take(10)
        class0 = take(1)[0]
        bits = take(10)
        c0_fp0 = take(3)
        c0_fp1 = take(3)
        fp = take(3)
        c0_hp = take(1)[0]
        hp = take(1)[0]
        return (
            "        MvCompProbs {\n"
            f"            sign: {sign},\n"
            f"            classes: {classes},\n"
            f"            class0: {class0},\n"
            f"            bits: {bits},\n"
            f"            class0_fp: [{c0_fp0}, {c0_fp1}],\n"
            f"            fp: {fp},\n"
            f"            class0_hp: {c0_hp},\n"
            f"            hp: {hp},\n"
            "        }"
        )

    dp_y_mode = shape2(4, 9)
    dp_uv_mode = shape2(10, 9)
    dp_filter = shape2(4, 2)
    dp_mv_mode = shape2(7, 3)
    dp_intra = str(take(4))
    dp_comp = str(take(5))
    dp_single_ref = shape2(5, 2)
    dp_comp_ref = str(take(5))
    dp_tx32p = shape2(2, 3)
    dp_tx16p = shape2(2, 2)
    dp_tx8p = str(take(2))
    dp_skip = str(take(3))
    dp_mv_joint = str(take(3))
    dp_mv_comp0 = take_mv_comp()
    dp_mv_comp1 = take_mv_comp()
    dp_partition = shape3(4, 4, 3)
    assert idx == len(dp_nums), (idx, len(dp_nums))

    out = f"""//! VP9 static probability, scan, quantizer, and subpel filter tables —
//! mechanically extracted from `FFmpeg/libavcodec/vp9data.c` and `vp9dsp.c` by
//! `tools/extract_vp9_tables.py`.

// Transform sizes (`enum TxfmMode` in `vp9.h`)
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_SWITCHABLE: usize = 4;

// Transform types (`enum TxfmType` in `vp9.h`)
pub const DCT_DCT: usize = 0;
pub const DCT_ADST: usize = 1;
pub const ADST_DCT: usize = 2;
pub const ADST_ADST: usize = 3;

// Intra prediction modes (`enum IntraPredMode` in `vp9.h`)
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
pub const LEFT_DC_PRED: u8 = 10;
pub const TOP_DC_PRED: u8 = 11;
pub const DC_128_PRED: u8 = 12;
pub const DC_127_PRED: u8 = 13;
pub const DC_129_PRED: u8 = 14;

// Inter prediction modes (`enum InterPredMode` in `vp9shared.h`)
pub const NEARESTMV: u8 = 10;
pub const NEARMV: u8 = 11;
pub const ZEROMV: u8 = 12;
pub const NEWMV: u8 = 13;

// Filter modes (`enum FilterMode` in `vp9.h`)
pub const FILTER_8TAP_SMOOTH: usize = 0;
pub const FILTER_8TAP_REGULAR: usize = 1;
pub const FILTER_8TAP_SHARP: usize = 2;
pub const FILTER_BILINEAR: usize = 3;
pub const FILTER_SWITCHABLE: usize = 4;

// Compound prediction modes (`enum CompPredMode` in `vp9shared.h`)
pub const PRED_SINGLEREF: u8 = 0;
pub const PRED_COMPREF: u8 = 1;
pub const PRED_SWITCHABLE: u8 = 2;

// Block partition (`enum BlockPartition`)
pub const PARTITION_NONE: usize = 0;
pub const PARTITION_H: usize = 1;
pub const PARTITION_V: usize = 2;
pub const PARTITION_SPLIT: usize = 3;

// Block levels (`enum BlockLevel`)
pub const BL_64X64: usize = 0;
pub const BL_32X32: usize = 1;
pub const BL_16X16: usize = 2;
pub const BL_8X8: usize = 3;

// Block sizes (`enum BlockSize`)
pub const BS_64X64: usize = 0;
pub const BS_64X32: usize = 1;
pub const BS_32X64: usize = 2;
pub const BS_32X32: usize = 3;
pub const BS_32X16: usize = 4;
pub const BS_16X32: usize = 5;
pub const BS_16X16: usize = 6;
pub const BS_16X8: usize = 7;
pub const BS_8X16: usize = 8;
pub const BS_8X8: usize = 9;
pub const BS_8X4: usize = 10;
pub const BS_4X8: usize = 11;
pub const BS_4X4: usize = 12;

// MV Joint (`enum MVJoint`)
pub const MV_JOINT_ZERO: u8 = 0;
pub const MV_JOINT_H: u8 = 1;
pub const MV_JOINT_V: u8 = 2;
pub const MV_JOINT_HV: u8 = 3;

#[derive(Clone, Copy, Debug)]
pub struct MvCompProbs {{
    pub sign: u8,
    pub classes: [u8; 10],
    pub class0: u8,
    pub bits: [u8; 10],
    pub class0_fp: [[u8; 3]; 2],
    pub fp: [u8; 3],
    pub class0_hp: u8,
    pub hp: u8,
}}

#[derive(Clone, Copy, Debug)]
pub struct ProbContext {{
    pub y_mode: [[u8; 9]; 4],
    pub uv_mode: [[u8; 9]; 10],
    pub filter: [[u8; 2]; 4],
    pub mv_mode: [[u8; 3]; 7],
    pub intra: [u8; 4],
    pub comp: [u8; 5],
    pub single_ref: [[u8; 2]; 5],
    pub comp_ref: [u8; 5],
    pub tx32p: [[u8; 3]; 2],
    pub tx16p: [[u8; 2]; 2],
    pub tx8p: [u8; 2],
    pub skip: [u8; 3],
    pub mv_joint: [u8; 3],
    pub mv_comp: [MvCompProbs; 2],
    pub partition: [[[u8; 3]; 4]; 4],
}}

pub const VP9_BWH_TAB: [[[usize; 2]; 13]; 2] = {bwh_tab};

pub const VP9_PARTITION_TREE: [[i8; 2]; 3] = [
    [-(PARTITION_NONE as i8), 1],
    [-(PARTITION_H as i8), 2],
    [-(PARTITION_V as i8), -(PARTITION_SPLIT as i8)],
];

pub const VP9_DEFAULT_KF_PARTITION_PROBS: [[[u8; 3]; 4]; 4] = {kf_part};

pub const VP9_SEGMENTATION_TREE: [[i8; 2]; 7] = [
    [1, 2],
    [3, 4],
    [5, 6],
    [0, -1],
    [-2, -3],
    [-4, -5],
    [-6, -7],
];

pub const VP9_INTRAMODE_TREE: [[i8; 2]; 9] = [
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

pub const VP9_DEFAULT_KF_YMODE_PROBS: [[[u8; 9]; 10]; 10] = {kf_ymode};

pub const VP9_DEFAULT_KF_UVMODE_PROBS: [[u8; 9]; 10] = {kf_uvmode};

pub const VP9_INTER_MODE_TREE: [[i8; 2]; 3] = [
    [-(ZEROMV as i8), 1],
    [-(NEARESTMV as i8), 2],
    [-(NEARMV as i8), -(NEWMV as i8)],
];

pub const VP9_FILTER_TREE: [[i8; 2]; 2] = [
    [0, 1],
    [-1, -2],
];

pub const VP9_FILTER_LUT: [usize; 3] = [
    FILTER_8TAP_REGULAR,
    FILTER_8TAP_SMOOTH,
    FILTER_8TAP_SHARP,
];

pub const VP9_INTRA_TXFM_TYPE: [usize; 14] = [
    ADST_DCT,  // VERT_PRED
    DCT_ADST,  // HOR_PRED
    DCT_DCT,   // DC_PRED
    DCT_DCT,   // DIAG_DOWN_LEFT_PRED
    ADST_ADST, // DIAG_DOWN_RIGHT_PRED
    ADST_DCT,  // VERT_RIGHT_PRED
    DCT_ADST,  // HOR_DOWN_PRED
    ADST_DCT,  // VERT_LEFT_PRED
    DCT_ADST,  // HOR_UP_PRED
    ADST_ADST, // TM_VP8_PRED
    DCT_DCT,   // NEARESTMV
    DCT_DCT,   // NEARMV
    DCT_DCT,   // ZEROMV
    DCT_DCT,   // NEWMV
];

pub const VP9_MV_JOINT_TREE: [[i8; 2]; 3] = [
    [-(MV_JOINT_ZERO as i8), 1],
    [-(MV_JOINT_H as i8), 2],
    [-(MV_JOINT_V as i8), -(MV_JOINT_HV as i8)],
];

pub const VP9_MV_CLASS_TREE: [[i8; 2]; 10] = [
    [0, 1],
    [-1, 2],
    [3, 4],
    [-2, -3],
    [5, 6],
    [-4, -5],
    [-6, 7],
    [8, 9],
    [-7, -8],
    [-9, -10],
];

pub const VP9_MV_FP_TREE: [[i8; 2]; 3] = [
    [0, 1],
    [-1, 2],
    [-2, -3],
];

pub const VP9_DC_QLOOKUP: [[i16; 256]; 3] = {dc_qlookup};

pub const VP9_AC_QLOOKUP: [[i16; 256]; 3] = {ac_qlookup};

pub const VP9_SUBPEL_FILTERS: [[[i16; 8]; 16]; 3] = {subpel_rust};

{chr(10).join(scan_defs)}

pub const VP9_SCANS: [[&[u16]; 4]; 5] = [
    [&DEFAULT_SCAN_4X4, &COL_SCAN_4X4, &ROW_SCAN_4X4, &DEFAULT_SCAN_4X4],
    [&DEFAULT_SCAN_8X8, &COL_SCAN_8X8, &ROW_SCAN_8X8, &DEFAULT_SCAN_8X8],
    [&DEFAULT_SCAN_16X16, &COL_SCAN_16X16, &ROW_SCAN_16X16, &DEFAULT_SCAN_16X16],
    [&DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32],
    [&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4],
];

pub const VP9_SCANS_NB: [[&[[u16; 2]]; 4]; 5] = [
    [&DEFAULT_SCAN_4X4_NB, &COL_SCAN_4X4_NB, &ROW_SCAN_4X4_NB, &DEFAULT_SCAN_4X4_NB],
    [&DEFAULT_SCAN_8X8_NB, &COL_SCAN_8X8_NB, &ROW_SCAN_8X8_NB, &DEFAULT_SCAN_8X8_NB],
    [&DEFAULT_SCAN_16X16_NB, &COL_SCAN_16X16_NB, &ROW_SCAN_16X16_NB, &DEFAULT_SCAN_16X16_NB],
    [&DEFAULT_SCAN_32X32_NB, &DEFAULT_SCAN_32X32_NB, &DEFAULT_SCAN_32X32_NB, &DEFAULT_SCAN_32X32_NB],
    [&DEFAULT_SCAN_4X4_NB, &DEFAULT_SCAN_4X4_NB, &DEFAULT_SCAN_4X4_NB, &DEFAULT_SCAN_4X4_NB],
];

pub const VP9_MODEL_PARETO8: [[u8; 8]; 256] = {pareto8};

pub const VP9_DEFAULT_PROBS: ProbContext = ProbContext {{
    y_mode: {dp_y_mode},
    uv_mode: {dp_uv_mode},
    filter: {dp_filter},
    mv_mode: {dp_mv_mode},
    intra: {dp_intra},
    comp: {dp_comp},
    single_ref: {dp_single_ref},
    comp_ref: {dp_comp_ref},
    tx32p: {dp_tx32p},
    tx16p: {dp_tx16p},
    tx8p: {dp_tx8p},
    skip: {dp_skip},
    mv_joint: {dp_mv_joint},
    mv_comp: [
{dp_mv_comp0},
{dp_mv_comp1},
    ],
    partition: {dp_partition},
}};

pub type CoefProbs3 = [[[[[[u8; 3]; 6]; 6]; 2]; 2]; 4];

pub const VP9_DEFAULT_COEF_PROBS: CoefProbs3 = {default_coef};
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(out)
    print(f"Wrote {OUT} ({len(out)} bytes)")


if __name__ == "__main__":
    main()
