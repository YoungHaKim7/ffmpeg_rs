//! Pixel-format descriptors — port of `libavutil/pixdesc.{h,c}`.

#![allow(clippy::needless_range_loop)]
//!
//! A descriptor describes *memory layout only* (which plane, byte step,
//! offset, bit depth each component lives at) — not colorimetric meaning.
//! Everything that needs to know "how many bytes is a row of plane 1" walks
//! this table, exactly like the C:
//!
//! ```text
//! packed RGB24:  1 plane, comp R {plane 0, step 3, offset 0}
//!                Y plane row = width * 3 bytes
//! planar YUV420: 3 planes, log2_chroma_w/h = 1
//!                U/V planes are ceil(w/2) x ceil(h/2)
//! NV12:          2 planes; U and V share plane 1 at step 2, offsets 0/1
//! ```
//!
//! The table below is a literal transcription of the corresponding entries in
//! `pixdesc.c` (`av_pix_fmt_descriptors[]`) — component tuples are
//! `{plane, step, offset, shift, depth}` exactly as in C. The per-format
//! linesize tests in [`crate::util::imgutils`] are the safety net against
//! transcription slips.

use super::pixfmt::PixelFormat;

const DESC_YUV420P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv420p",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 1,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV422P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv422p",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV444P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv444p",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV420P10LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv420p10le",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 1,
    comp: [
        c(0, 2, 0, 0, 10),
        c(1, 2, 0, 0, 10),
        c(2, 2, 0, 0, 10),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV422P10LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv422p10le",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 10),
        c(1, 2, 0, 0, 10),
        c(2, 2, 0, 0, 10),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV444P10LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv444p10le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 10),
        c(1, 2, 0, 0, 10),
        c(2, 2, 0, 0, 10),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV420P16LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv420p16le",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 1,
    comp: [
        c(0, 2, 0, 0, 16),
        c(1, 2, 0, 0, 16),
        c(2, 2, 0, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV444P16LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv444p16le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 16),
        c(1, 2, 0, 0, 16),
        c(2, 2, 0, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_NV12: PixFmtDescriptor = PixFmtDescriptor {
    name: "nv12",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 1,
    // U and V share plane 1, interleaved at 2-byte steps.
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 2, 0, 0, 8),
        c(1, 2, 1, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_NV21: PixFmtDescriptor = PixFmtDescriptor {
    name: "nv21",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 1,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 2, 1, 0, 8),
        c(1, 2, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUYV422: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuyv422",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 8),
        c(0, 4, 1, 0, 8),
        c(0, 4, 3, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags(0),
};

const DESC_UYVY422: PixFmtDescriptor = PixFmtDescriptor {
    name: "uyvy422",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 1, 0, 8),
        c(0, 4, 0, 0, 8),
        c(0, 4, 2, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags(0),
};

const DESC_GRAY8: PixFmtDescriptor = PixFmtDescriptor {
    name: "gray",
    nb_components: 1,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags(0),
};

const DESC_GRAY16LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "gray16le",
    nb_components: 1,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 16),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags(0),
};

const DESC_RGB24: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb24",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 3, 0, 0, 8),
        c(0, 3, 1, 0, 8),
        c(0, 3, 2, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_BGR24: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr24",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 3, 2, 0, 8),
        c(0, 3, 1, 0, 8),
        c(0, 3, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_RGBA: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgba",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 0, 0, 8),
        c(0, 4, 1, 0, 8),
        c(0, 4, 2, 0, 8),
        c(0, 4, 3, 0, 8),
    ],
    flags: PixFmtFlags::RGB.union(PixFmtFlags::ALPHA),
};

const DESC_BGRA: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgra",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 2, 0, 8),
        c(0, 4, 1, 0, 8),
        c(0, 4, 0, 0, 8),
        c(0, 4, 3, 0, 8),
    ],
    flags: PixFmtFlags::RGB.union(PixFmtFlags::ALPHA),
};

const DESC_ARGB: PixFmtDescriptor = PixFmtDescriptor {
    name: "argb",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 1, 0, 8),
        c(0, 4, 2, 0, 8),
        c(0, 4, 3, 0, 8),
        c(0, 4, 0, 0, 8),
    ],
    flags: PixFmtFlags::RGB.union(PixFmtFlags::ALPHA),
};

const DESC_ABGR: PixFmtDescriptor = PixFmtDescriptor {
    name: "abgr",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 3, 0, 8),
        c(0, 4, 2, 0, 8),
        c(0, 4, 1, 0, 8),
        c(0, 4, 0, 0, 8),
    ],
    flags: PixFmtFlags::RGB.union(PixFmtFlags::ALPHA),
};

const DESC_RGB565LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb565le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    // Sub-byte layout: R at bit 3 of byte 1 (5 bits), G at bit 5 of byte 0
    // (6 bits), B at bit 0 of byte 0 (5 bits).
    comp: [
        c(0, 2, 1, 3, 5),
        c(0, 2, 0, 5, 6),
        c(0, 2, 0, 0, 5),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_GBRP: PixFmtDescriptor = PixFmtDescriptor {
    name: "gbrp",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    // Memory plane order is G, B, R — components name planes 2/0/1.
    comp: [
        c(2, 1, 0, 0, 8),
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR.union(PixFmtFlags::RGB),
};

const DESC_GBRAP: PixFmtDescriptor = PixFmtDescriptor {
    name: "gbrap",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(2, 1, 0, 0, 8),
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(3, 1, 0, 0, 8),
    ],
    flags: PixFmtFlags::PLANAR
        .union(PixFmtFlags::RGB)
        .union(PixFmtFlags::ALPHA),
};

const DESC_PAL8: PixFmtDescriptor = PixFmtDescriptor {
    name: "pal8",
    nb_components: 1,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PAL.union(PixFmtFlags::ALPHA),
};

const DESC_RGB8: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb8",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 5, 3),
        c(0, 1, 0, 2, 3),
        c(0, 1, 0, 0, 2),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_BGR8: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr8",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 3),
        c(0, 1, 0, 3, 3),
        c(0, 1, 0, 6, 2),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_RGB4_BYTE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb4_byte",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 3, 1),
        c(0, 1, 0, 1, 2),
        c(0, 1, 0, 0, 1),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_BGR4_BYTE: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr4_byte",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 1),
        c(0, 1, 0, 1, 2),
        c(0, 1, 0, 3, 1),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_MONOWHITE: PixFmtDescriptor = PixFmtDescriptor {
    name: "monow",
    nb_components: 1,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 1),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BITSTREAM,
};

const DESC_MONOBLACK: PixFmtDescriptor = PixFmtDescriptor {
    name: "monob",
    nb_components: 1,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 7, 1),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BITSTREAM,
};

const DESC_GRAY16BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "gray16be",
    nb_components: 1,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 16),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE,
};

const DESC_YA8: PixFmtDescriptor = PixFmtDescriptor {
    name: "ya8",
    nb_components: 2,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 8),
        c(0, 2, 1, 0, 8),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::ALPHA,
};

const DESC_YA16LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "ya16le",
    nb_components: 2,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 0, 0, 16),
        c(0, 4, 2, 0, 16),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::ALPHA,
};

const DESC_YA16BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "ya16be",
    nb_components: 2,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 0, 0, 16),
        c(0, 4, 2, 0, 16),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE.union(PixFmtFlags::ALPHA),
};

const DESC_RGB48LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb48le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 6, 0, 0, 16),
        c(0, 6, 2, 0, 16),
        c(0, 6, 4, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_RGB48BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb48be",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 6, 0, 0, 16),
        c(0, 6, 2, 0, 16),
        c(0, 6, 4, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB.union(PixFmtFlags::BE),
};

const DESC_BGR48LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr48le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 6, 4, 0, 16),
        c(0, 6, 2, 0, 16),
        c(0, 6, 0, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_BGR48BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr48be",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 6, 4, 0, 16),
        c(0, 6, 2, 0, 16),
        c(0, 6, 0, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE.union(PixFmtFlags::RGB),
};

const DESC_RGBA64LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgba64le",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 8, 0, 0, 16),
        c(0, 8, 2, 0, 16),
        c(0, 8, 4, 0, 16),
        c(0, 8, 6, 0, 16),
    ],
    flags: PixFmtFlags::RGB.union(PixFmtFlags::ALPHA),
};

const DESC_RGBA64BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgba64be",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 8, 0, 0, 16),
        c(0, 8, 2, 0, 16),
        c(0, 8, 4, 0, 16),
        c(0, 8, 6, 0, 16),
    ],
    flags: PixFmtFlags::BE
        .union(PixFmtFlags::RGB)
        .union(PixFmtFlags::ALPHA),
};

const DESC_RGB555LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb555le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 1, 2, 5),
        c(0, 2, 0, 5, 5),
        c(0, 2, 0, 0, 5),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_RGB555BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb555be",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, -1, 2, 5),
        c(0, 2, 0, 5, 5),
        c(0, 2, 0, 0, 5),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE.union(PixFmtFlags::RGB),
};

const DESC_RGB565BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb565be",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, -1, 3, 5),
        c(0, 2, 0, 5, 6),
        c(0, 2, 0, 0, 5),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE.union(PixFmtFlags::RGB),
};

const DESC_BGR555LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr555le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 5),
        c(0, 2, 0, 5, 5),
        c(0, 2, 1, 2, 5),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_BGR555BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr555be",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 5),
        c(0, 2, 0, 5, 5),
        c(0, 2, -1, 2, 5),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE.union(PixFmtFlags::RGB),
};

const DESC_BGR565LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr565le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 5),
        c(0, 2, 0, 5, 6),
        c(0, 2, 1, 3, 5),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_BGR565BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr565be",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 5),
        c(0, 2, 0, 5, 6),
        c(0, 2, -1, 3, 5),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE.union(PixFmtFlags::RGB),
};

const DESC_RGB444LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb444le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 1, 0, 4),
        c(0, 2, 0, 4, 4),
        c(0, 2, 0, 0, 4),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_RGB0: PixFmtDescriptor = PixFmtDescriptor {
    name: "rgb0",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 0, 0, 8),
        c(0, 4, 1, 0, 8),
        c(0, 4, 2, 0, 8),
        c(0, 4, 3, 0, 8),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_BGR0: PixFmtDescriptor = PixFmtDescriptor {
    name: "bgr0",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 2, 0, 8),
        c(0, 4, 1, 0, 8),
        c(0, 4, 0, 0, 8),
        c(0, 4, 3, 0, 8),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_ZERO_RGB: PixFmtDescriptor = PixFmtDescriptor {
    name: "0rgb",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 1, 0, 8),
        c(0, 4, 2, 0, 8),
        c(0, 4, 3, 0, 8),
        c(0, 4, 0, 0, 8),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_ZERO_BGR: PixFmtDescriptor = PixFmtDescriptor {
    name: "0bgr",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 3, 0, 8),
        c(0, 4, 2, 0, 8),
        c(0, 4, 1, 0, 8),
        c(0, 4, 0, 0, 8),
    ],
    flags: PixFmtFlags::RGB,
};

const DESC_YUVJ420P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuvj420p",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 1,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUVJ422P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuvj422p",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUVJ444P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuvj444p",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUVJ440P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuvj440p",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 1,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUVJ411P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuvj411p",
    nb_components: 3,
    log2_chroma_w: 2,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV440P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv440p",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 1,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV411P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv411p",
    nb_components: 3,
    log2_chroma_w: 2,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV422P16LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv422p16le",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 0,
    comp: [
        c(0, 2, 0, 0, 16),
        c(1, 2, 0, 0, 16),
        c(2, 2, 0, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR,
};

const DESC_YUV420P16BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuv420p16be",
    nb_components: 3,
    log2_chroma_w: 1,
    log2_chroma_h: 1,
    comp: [
        c(0, 2, 0, 0, 16),
        c(1, 2, 0, 0, 16),
        c(2, 2, 0, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE.union(PixFmtFlags::PLANAR),
};

const DESC_YUVA420P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuva420p",
    nb_components: 4,
    log2_chroma_w: 1,
    log2_chroma_h: 1,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(3, 1, 0, 0, 8),
    ],
    flags: PixFmtFlags::PLANAR.union(PixFmtFlags::ALPHA),
};

const DESC_YUVA444P: PixFmtDescriptor = PixFmtDescriptor {
    name: "yuva444p",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 1, 0, 0, 8),
        c(1, 1, 0, 0, 8),
        c(2, 1, 0, 0, 8),
        c(3, 1, 0, 0, 8),
    ],
    flags: PixFmtFlags::PLANAR.union(PixFmtFlags::ALPHA),
};

const DESC_GBRP16LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "gbrp16le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(2, 2, 0, 0, 16),
        c(0, 2, 0, 0, 16),
        c(1, 2, 0, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR.union(PixFmtFlags::RGB),
};

const DESC_GBRP16BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "gbrp16be",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(2, 2, 0, 0, 16),
        c(0, 2, 0, 0, 16),
        c(1, 2, 0, 0, 16),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE
        .union(PixFmtFlags::PLANAR)
        .union(PixFmtFlags::RGB),
};

const DESC_GBRAP16BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "gbrap16be",
    nb_components: 4,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(2, 2, 0, 0, 16),
        c(0, 2, 0, 0, 16),
        c(1, 2, 0, 0, 16),
        c(3, 2, 0, 0, 16),
    ],
    flags: PixFmtFlags::BE
        .union(PixFmtFlags::PLANAR)
        .union(PixFmtFlags::RGB)
        .union(PixFmtFlags::ALPHA),
};

const DESC_GRAYF32LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "grayf32le",
    nb_components: 1,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 0, 0, 32),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::FLOAT,
};

const DESC_GRAYF32BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "grayf32be",
    nb_components: 1,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(0, 4, 0, 0, 32),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE.union(PixFmtFlags::FLOAT),
};

const DESC_GBRPF32LE: PixFmtDescriptor = PixFmtDescriptor {
    name: "gbrpf32le",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(2, 4, 0, 0, 32),
        c(0, 4, 0, 0, 32),
        c(1, 4, 0, 0, 32),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::PLANAR
        .union(PixFmtFlags::FLOAT)
        .union(PixFmtFlags::RGB),
};

const DESC_GBRPF32BE: PixFmtDescriptor = PixFmtDescriptor {
    name: "gbrpf32be",
    nb_components: 3,
    log2_chroma_w: 0,
    log2_chroma_h: 0,
    comp: [
        c(2, 4, 0, 0, 32),
        c(0, 4, 0, 0, 32),
        c(1, 4, 0, 0, 32),
        c(0, 0, 0, 0, 0),
    ],
    flags: PixFmtFlags::BE
        .union(PixFmtFlags::PLANAR)
        .union(PixFmtFlags::RGB)
        .union(PixFmtFlags::FLOAT),
};

/// `AVComponentDescriptor` (`pixdesc.h:33`) — where one component lives.
#[derive(Clone, Copy, Debug)]
pub struct ComponentDescriptor {
    /// Which of the (up to 4) image planes the component is stored in.
    pub plane: u8,
    /// Bytes between horizontally adjacent pixels of this component
    /// (bits for bitstream formats, which we do not support).
    pub step: u8,
    /// Byte offset of the component inside `step` (e.g. U in YUYV: step 4,
    /// offset 1).
    pub offset: i8,
    /// Bit offset inside the step's first byte (only non-zero for sub-byte
    /// formats like rgb565: G sits at bit 5).
    pub shift: u8,
    /// Component bit depth (8, 10, 12, 16…).
    pub depth: u8,
}

/// `AV_PIX_FMT_FLAG_*` bitset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PixFmtFlags(pub u32);

impl PixFmtFlags {
    pub const BE: PixFmtFlags = PixFmtFlags(1 << 0);
    pub const PAL: PixFmtFlags = PixFmtFlags(1 << 1);
    pub const BITSTREAM: PixFmtFlags = PixFmtFlags(1 << 2);
    pub const HWACCEL: PixFmtFlags = PixFmtFlags(1 << 3);
    pub const PLANAR: PixFmtFlags = PixFmtFlags(1 << 4);
    pub const RGB: PixFmtFlags = PixFmtFlags(1 << 5);
    pub const ALPHA: PixFmtFlags = PixFmtFlags(1 << 7);
    pub const BAYER: PixFmtFlags = PixFmtFlags(1 << 8);
    pub const FLOAT: PixFmtFlags = PixFmtFlags(1 << 9);
    pub const XYZ: PixFmtFlags = PixFmtFlags(1 << 10);

    pub const fn contains(self, other: PixFmtFlags) -> bool {
        self.0 & other.0 == other.0
    }
    pub const fn intersects(self, other: PixFmtFlags) -> bool {
        self.0 & other.0 != 0
    }
    pub const fn union(self, other: PixFmtFlags) -> PixFmtFlags {
        PixFmtFlags(self.0 | other.0)
    }
}

/// `AVPixFmtDescriptor` (`pixdesc.h:88`) — layout description of one format.
#[derive(Clone, Copy, Debug)]
pub struct PixFmtDescriptor {
    pub name: &'static str,
    pub nb_components: u8,
    /// Chroma subsampling: U/V are stored at
    /// `ceil(w >> log2_chroma_w) x ceil(h >> log2_chroma_h)`.
    pub log2_chroma_w: u8,
    pub log2_chroma_h: u8,
    pub flags: PixFmtFlags,
    /// Components in YUV order, or R/G/B(/A) for RGB formats.
    pub comp: [ComponentDescriptor; 4],
}

/// `av_pix_fmt_desc_get` — total over [`PixelFormat::ALL`].
pub fn descriptor(fmt: PixelFormat) -> &'static PixFmtDescriptor {
    match fmt {
        // ---- planar YUV ------------------------------------------------
        PixelFormat::Yuv420p => &DESC_YUV420P,
        PixelFormat::Yuv422p => &DESC_YUV422P,
        PixelFormat::Yuv444p => &DESC_YUV444P,
        PixelFormat::Yuv420p10le => &DESC_YUV420P10LE,
        PixelFormat::Yuv422p10le => &DESC_YUV422P10LE,
        PixelFormat::Yuv444p10le => &DESC_YUV444P10LE,
        PixelFormat::Yuv420p16le => &DESC_YUV420P16LE,
        PixelFormat::Yuv444p16le => &DESC_YUV444P16LE,
        // ---- bi-planar / packed YUV ------------------------------------
        PixelFormat::Nv12 => &DESC_NV12,
        PixelFormat::Nv21 => &DESC_NV21,
        PixelFormat::Yuyv422 => &DESC_YUYV422,
        PixelFormat::Uyvy422 => &DESC_UYVY422,
        // ---- gray ------------------------------------------------------
        PixelFormat::Gray8 => &DESC_GRAY8,
        PixelFormat::Gray16le => &DESC_GRAY16LE,
        // ---- packed RGB ------------------------------------------------
        PixelFormat::Rgb24 => &DESC_RGB24,
        PixelFormat::Bgr24 => &DESC_BGR24,
        PixelFormat::Rgba => &DESC_RGBA,
        PixelFormat::Bgra => &DESC_BGRA,
        PixelFormat::Argb => &DESC_ARGB,
        PixelFormat::Abgr => &DESC_ABGR,
        PixelFormat::Rgb565le => &DESC_RGB565LE,
        // ---- planar RGB ------------------------------------------------
        PixelFormat::Gbrp => &DESC_GBRP,
        PixelFormat::Gbrap => &DESC_GBRAP,
        // ---- image / extended formats ----------------------------------
        PixelFormat::Pal8 => &DESC_PAL8,
        PixelFormat::Rgb8 => &DESC_RGB8,
        PixelFormat::Bgr8 => &DESC_BGR8,
        PixelFormat::Rgb4Byte => &DESC_RGB4_BYTE,
        PixelFormat::Bgr4Byte => &DESC_BGR4_BYTE,
        PixelFormat::Monowhite => &DESC_MONOWHITE,
        PixelFormat::Monoblack => &DESC_MONOBLACK,
        PixelFormat::Gray16be => &DESC_GRAY16BE,
        PixelFormat::Ya8 => &DESC_YA8,
        PixelFormat::Ya16le => &DESC_YA16LE,
        PixelFormat::Ya16be => &DESC_YA16BE,
        PixelFormat::Rgb48le => &DESC_RGB48LE,
        PixelFormat::Rgb48be => &DESC_RGB48BE,
        PixelFormat::Bgr48le => &DESC_BGR48LE,
        PixelFormat::Bgr48be => &DESC_BGR48BE,
        PixelFormat::Rgba64le => &DESC_RGBA64LE,
        PixelFormat::Rgba64be => &DESC_RGBA64BE,
        PixelFormat::Rgb555le => &DESC_RGB555LE,
        PixelFormat::Rgb555be => &DESC_RGB555BE,
        PixelFormat::Rgb565be => &DESC_RGB565BE,
        PixelFormat::Bgr555le => &DESC_BGR555LE,
        PixelFormat::Bgr555be => &DESC_BGR555BE,
        PixelFormat::Bgr565le => &DESC_BGR565LE,
        PixelFormat::Bgr565be => &DESC_BGR565BE,
        PixelFormat::Rgb444le => &DESC_RGB444LE,
        PixelFormat::Rgb0 => &DESC_RGB0,
        PixelFormat::Bgr0 => &DESC_BGR0,
        PixelFormat::ZeroRgb => &DESC_ZERO_RGB,
        PixelFormat::ZeroBgr => &DESC_ZERO_BGR,
        PixelFormat::Yuvj420p => &DESC_YUVJ420P,
        PixelFormat::Yuvj422p => &DESC_YUVJ422P,
        PixelFormat::Yuvj444p => &DESC_YUVJ444P,
        PixelFormat::Yuvj440p => &DESC_YUVJ440P,
        PixelFormat::Yuvj411p => &DESC_YUVJ411P,
        PixelFormat::Yuv440p => &DESC_YUV440P,
        PixelFormat::Yuv411p => &DESC_YUV411P,
        PixelFormat::Yuv422p16le => &DESC_YUV422P16LE,
        PixelFormat::Yuv420p16be => &DESC_YUV420P16BE,
        PixelFormat::Yuva420p => &DESC_YUVA420P,
        PixelFormat::Yuva444p => &DESC_YUVA444P,
        PixelFormat::Gbrp16le => &DESC_GBRP16LE,
        PixelFormat::Gbrp16be => &DESC_GBRP16BE,
        PixelFormat::Gbrap16be => &DESC_GBRAP16BE,
        PixelFormat::Grayf32le => &DESC_GRAYF32LE,
        PixelFormat::Grayf32be => &DESC_GRAYF32BE,
        PixelFormat::Gbrpf32le => &DESC_GBRPF32LE,
        PixelFormat::Gbrpf32be => &DESC_GBRPF32BE,
    }
}

// Component shorthand: (plane, step, offset, shift, depth).
const fn c(plane: u8, step: u8, offset: i8, shift: u8, depth: u8) -> ComponentDescriptor {
    ComponentDescriptor {
        plane,
        step,
        offset,
        shift,
        depth,
    }
}

/// `av_pix_fmt_count_planes` — highest plane index in use, +1.
pub fn count_planes(fmt: PixelFormat) -> usize {
    let desc = descriptor(fmt);
    let mut max_plane = 0;
    for i in 0..desc.nb_components as usize {
        max_plane = max_plane.max(desc.comp[i].plane as usize);
    }
    max_plane + 1
}

/// `av_get_bits_per_pixel` — average bits per *pixel* (not per sample):
/// luma components are weighted by the chroma subsampling factor, so
/// yuv420p is 12, yuyv422 is 16.
pub fn bits_per_pixel(fmt: PixelFormat) -> usize {
    let desc = descriptor(fmt);
    let log2_pixels = (desc.log2_chroma_w + desc.log2_chroma_h) as usize;
    let mut bits = 0usize;
    for c in 0..desc.nb_components as usize {
        // Chroma components are shared between 2^log2_pixels pixels.
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += (desc.comp[c].depth as usize) << s;
    }
    bits >> log2_pixels
}

/// `av_get_padded_bits_per_pixel` — bits per pixel including padding bits.
pub fn padded_bits_per_pixel(fmt: PixelFormat) -> usize {
    let desc = descriptor(fmt);
    let log2_pixels = (desc.log2_chroma_w + desc.log2_chroma_h) as usize;
    let mut steps = [0usize; 4];
    for i in 0..desc.nb_components as usize {
        let comp = &desc.comp[i];
        let s = if i == 1 || i == 2 { 0 } else { log2_pixels };
        steps[comp.plane as usize] = (comp.step as usize) << s;
    }
    let mut bits: usize = steps.iter().sum();
    if !desc.flags.contains(PixFmtFlags::BITSTREAM) {
        bits *= 8;
    }
    bits >> log2_pixels
}
