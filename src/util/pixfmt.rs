//! Pixel formats — port of `libavutil/pixfmt.h` (`enum AVPixelFormat` subset).
//!
//! Variants keep FFmpeg's enum names upper-camel-cased (`AV_PIX_FMT_YUV420P` →
//! [`PixelFormat::Yuv420p`]) and `name()` returns the exact C string
//! (`"yuv420p"`, `"gray"`, `"monob"`, `"pal8"`, …) so CLI flags and file dumps
//! interoperate with real ffmpeg byte-for-byte.
//!
//! `AV_PIX_FMT_NONE` (−1) is not a variant: Rust models "no format yet" as
//! `Option<PixelFormat>` at the use sites.
//!
//! Existing variants remain in their original enum order (new formats are
//! appended at the end) so C-ABI derived IDs never shift.

/// `enum AVPixelFormat` — supported subset (YUV, RGB, gray, palette, bitstream,
/// big-endian, float, and JPEG full-range `yuvj*` formats).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PixelFormat {
    /// Planar YUV 4:2:0, 8-bit — THE canonical video format.
    Yuv420p,
    /// Planar YUV 4:2:2, 8-bit.
    Yuv422p,
    /// Planar YUV 4:4:4, 8-bit.
    Yuv444p,
    /// Planar YUV 4:2:0, 10-bit little-endian.
    Yuv420p10le,
    /// Planar YUV 4:2:2, 10-bit little-endian.
    Yuv422p10le,
    /// Planar YUV 4:4:4, 10-bit little-endian.
    Yuv444p10le,
    /// Planar YUV 4:2:0, 16-bit little-endian.
    Yuv420p16le,
    /// Planar YUV 4:4:4, 16-bit little-endian.
    Yuv444p16le,
    /// Bi-planar YUV 4:2:0 (Y plane + interleaved UV).
    Nv12,
    /// Bi-planar YUV 4:2:0 (Y plane + interleaved VU).
    Nv21,
    /// Packed YUV 4:2:2 (Y0 U Y1 V).
    Yuyv422,
    /// Packed YUV 4:2:2 (U Y0 V Y1).
    Uyvy422,
    /// Grayscale, 8-bit. Canonical name is "gray".
    Gray8,
    /// Grayscale, 16-bit little-endian.
    Gray16le,
    /// Packed RGB 8:8:8 (byte order R, G, B).
    Rgb24,
    /// Packed RGB 8:8:8 (byte order B, G, R).
    Bgr24,
    /// Packed RGBA 8:8:8:8.
    Rgba,
    /// Packed BGRA 8:8:8:8.
    Bgra,
    /// Packed ARGB 8:8:8:8.
    Argb,
    /// Packed ABGR 8:8:8:8.
    Abgr,
    /// Packed RGB 5:6:5, 16-bit little-endian.
    Rgb565le,
    /// Planar GBR 4:4:4 8-bit (plane order in memory: G, B, R).
    Gbrp,
    /// Planar GBR 4:4:4 8-bit plus alpha plane.
    Gbrap,
    // ---- image / extended formats (appended to preserve existing discriminants) ----
    /// 8-bit paletted (`data[0]` indices, `data[1]` 256×u32 ARGB/BGRA palette).
    Pal8,
    /// Packed RGB 3:3:2, 8bpp.
    Rgb8,
    /// Packed BGR 2:3:3, 8bpp.
    Bgr8,
    /// Packed RGB 1:2:1, 1 byte per pixel.
    Rgb4Byte,
    /// Packed BGR 1:2:1, 1 byte per pixel.
    Bgr4Byte,
    /// 1-bit monochrome, 0=white, 1=black (MSB first). Canonical name `"monow"`.
    Monowhite,
    /// 1-bit monochrome, 0=black, 1=white (MSB first). Canonical name `"monob"`.
    Monoblack,
    /// Grayscale, 16-bit big-endian.
    Gray16be,
    /// 8-bit gray + 8-bit alpha (`"ya8"`, alias `"gray8a"`).
    Ya8,
    /// 16-bit gray + 16-bit alpha, little-endian.
    Ya16le,
    /// 16-bit gray + 16-bit alpha, big-endian.
    Ya16be,
    /// Packed RGB 16:16:16, little-endian.
    Rgb48le,
    /// Packed RGB 16:16:16, big-endian.
    Rgb48be,
    /// Packed BGR 16:16:16, little-endian.
    Bgr48le,
    /// Packed BGR 16:16:16, big-endian.
    Bgr48be,
    /// Packed RGBA 16:16:16:16, little-endian.
    Rgba64le,
    /// Packed RGBA 16:16:16:16, big-endian.
    Rgba64be,
    /// Packed RGB 5:5:5, little-endian.
    Rgb555le,
    /// Packed RGB 5:5:5, big-endian.
    Rgb555be,
    /// Packed RGB 5:6:5, big-endian.
    Rgb565be,
    /// Packed BGR 5:5:5, little-endian.
    Bgr555le,
    /// Packed BGR 5:5:5, big-endian.
    Bgr555be,
    /// Packed BGR 5:6:5, little-endian.
    Bgr565le,
    /// Packed BGR 5:6:5, big-endian.
    Bgr565be,
    /// Packed RGB 4:4:4, little-endian.
    Rgb444le,
    /// Packed RGB 8:8:8 + unused 8 bits.
    Rgb0,
    /// Packed BGR 8:8:8 + unused 8 bits.
    Bgr0,
    /// Unused 8 bits + packed RGB 8:8:8 (`"0rgb"`).
    ZeroRgb,
    /// Unused 8 bits + packed BGR 8:8:8 (`"0bgr"`).
    ZeroBgr,
    /// Planar YUV 4:2:0 full-range (JPEG).
    Yuvj420p,
    /// Planar YUV 4:2:2 full-range (JPEG).
    Yuvj422p,
    /// Planar YUV 4:4:4 full-range (JPEG).
    Yuvj444p,
    /// Planar YUV 4:4:0 full-range (JPEG).
    Yuvj440p,
    /// Planar YUV 4:1:1 full-range (JPEG).
    Yuvj411p,
    /// Planar YUV 4:4:0, 8-bit.
    Yuv440p,
    /// Planar YUV 4:1:1, 8-bit.
    Yuv411p,
    /// Planar YUV 4:2:2, 16-bit little-endian.
    Yuv422p16le,
    /// Planar YUV 4:2:0, 16-bit big-endian.
    Yuv420p16be,
    /// Planar YUV 4:2:0 + alpha, 8-bit.
    Yuva420p,
    /// Planar YUV 4:4:4 + alpha, 8-bit.
    Yuva444p,
    /// Planar GBR 4:4:4, 16-bit little-endian.
    Gbrp16le,
    /// Planar GBR 4:4:4, 16-bit big-endian.
    Gbrp16be,
    /// Planar GBRA 4:4:4:4, 16-bit big-endian.
    Gbrap16be,
    /// Grayscale, 32-bit IEEE float little-endian.
    Grayf32le,
    /// Grayscale, 32-bit IEEE float big-endian.
    Grayf32be,
    /// Planar GBR, 32-bit IEEE float little-endian.
    Gbrpf32le,
    /// Planar GBR, 32-bit IEEE float big-endian.
    Gbrpf32be,
}

impl PixelFormat {
    /// Every supported format, in enum order (`av_pix_fmt_desc_next` analog).
    pub const ALL: &'static [PixelFormat] = &[
        PixelFormat::Yuv420p,
        PixelFormat::Yuv422p,
        PixelFormat::Yuv444p,
        PixelFormat::Yuv420p10le,
        PixelFormat::Yuv422p10le,
        PixelFormat::Yuv444p10le,
        PixelFormat::Yuv420p16le,
        PixelFormat::Yuv444p16le,
        PixelFormat::Nv12,
        PixelFormat::Nv21,
        PixelFormat::Yuyv422,
        PixelFormat::Uyvy422,
        PixelFormat::Gray8,
        PixelFormat::Gray16le,
        PixelFormat::Rgb24,
        PixelFormat::Bgr24,
        PixelFormat::Rgba,
        PixelFormat::Bgra,
        PixelFormat::Argb,
        PixelFormat::Abgr,
        PixelFormat::Rgb565le,
        PixelFormat::Gbrp,
        PixelFormat::Gbrap,
        PixelFormat::Pal8,
        PixelFormat::Rgb8,
        PixelFormat::Bgr8,
        PixelFormat::Rgb4Byte,
        PixelFormat::Bgr4Byte,
        PixelFormat::Monowhite,
        PixelFormat::Monoblack,
        PixelFormat::Gray16be,
        PixelFormat::Ya8,
        PixelFormat::Ya16le,
        PixelFormat::Ya16be,
        PixelFormat::Rgb48le,
        PixelFormat::Rgb48be,
        PixelFormat::Bgr48le,
        PixelFormat::Bgr48be,
        PixelFormat::Rgba64le,
        PixelFormat::Rgba64be,
        PixelFormat::Rgb555le,
        PixelFormat::Rgb555be,
        PixelFormat::Rgb565be,
        PixelFormat::Bgr555le,
        PixelFormat::Bgr555be,
        PixelFormat::Bgr565le,
        PixelFormat::Bgr565be,
        PixelFormat::Rgb444le,
        PixelFormat::Rgb0,
        PixelFormat::Bgr0,
        PixelFormat::ZeroRgb,
        PixelFormat::ZeroBgr,
        PixelFormat::Yuvj420p,
        PixelFormat::Yuvj422p,
        PixelFormat::Yuvj444p,
        PixelFormat::Yuvj440p,
        PixelFormat::Yuvj411p,
        PixelFormat::Yuv440p,
        PixelFormat::Yuv411p,
        PixelFormat::Yuv422p16le,
        PixelFormat::Yuv420p16be,
        PixelFormat::Yuva420p,
        PixelFormat::Yuva444p,
        PixelFormat::Gbrp16le,
        PixelFormat::Gbrp16be,
        PixelFormat::Gbrap16be,
        PixelFormat::Grayf32le,
        PixelFormat::Grayf32be,
        PixelFormat::Gbrpf32le,
        PixelFormat::Gbrpf32be,
    ];

    /// Canonical C name (`desc->name`) — what `-pix_fmt` accepts and
    /// `av_dump_format` prints.
    pub const fn name(self) -> &'static str {
        match self {
            PixelFormat::Yuv420p => "yuv420p",
            PixelFormat::Yuv422p => "yuv422p",
            PixelFormat::Yuv444p => "yuv444p",
            PixelFormat::Yuv420p10le => "yuv420p10le",
            PixelFormat::Yuv422p10le => "yuv422p10le",
            PixelFormat::Yuv444p10le => "yuv444p10le",
            PixelFormat::Yuv420p16le => "yuv420p16le",
            PixelFormat::Yuv444p16le => "yuv444p16le",
            PixelFormat::Nv12 => "nv12",
            PixelFormat::Nv21 => "nv21",
            PixelFormat::Yuyv422 => "yuyv422",
            PixelFormat::Uyvy422 => "uyvy422",
            PixelFormat::Gray8 => "gray",
            PixelFormat::Gray16le => "gray16le",
            PixelFormat::Rgb24 => "rgb24",
            PixelFormat::Bgr24 => "bgr24",
            PixelFormat::Rgba => "rgba",
            PixelFormat::Bgra => "bgra",
            PixelFormat::Argb => "argb",
            PixelFormat::Abgr => "abgr",
            PixelFormat::Rgb565le => "rgb565le",
            PixelFormat::Gbrp => "gbrp",
            PixelFormat::Gbrap => "gbrap",
            PixelFormat::Pal8 => "pal8",
            PixelFormat::Rgb8 => "rgb8",
            PixelFormat::Bgr8 => "bgr8",
            PixelFormat::Rgb4Byte => "rgb4_byte",
            PixelFormat::Bgr4Byte => "bgr4_byte",
            PixelFormat::Monowhite => "monow",
            PixelFormat::Monoblack => "monob",
            PixelFormat::Gray16be => "gray16be",
            PixelFormat::Ya8 => "ya8",
            PixelFormat::Ya16le => "ya16le",
            PixelFormat::Ya16be => "ya16be",
            PixelFormat::Rgb48le => "rgb48le",
            PixelFormat::Rgb48be => "rgb48be",
            PixelFormat::Bgr48le => "bgr48le",
            PixelFormat::Bgr48be => "bgr48be",
            PixelFormat::Rgba64le => "rgba64le",
            PixelFormat::Rgba64be => "rgba64be",
            PixelFormat::Rgb555le => "rgb555le",
            PixelFormat::Rgb555be => "rgb555be",
            PixelFormat::Rgb565be => "rgb565be",
            PixelFormat::Bgr555le => "bgr555le",
            PixelFormat::Bgr555be => "bgr555be",
            PixelFormat::Bgr565le => "bgr565le",
            PixelFormat::Bgr565be => "bgr565be",
            PixelFormat::Rgb444le => "rgb444le",
            PixelFormat::Rgb0 => "rgb0",
            PixelFormat::Bgr0 => "bgr0",
            PixelFormat::ZeroRgb => "0rgb",
            PixelFormat::ZeroBgr => "0bgr",
            PixelFormat::Yuvj420p => "yuvj420p",
            PixelFormat::Yuvj422p => "yuvj422p",
            PixelFormat::Yuvj444p => "yuvj444p",
            PixelFormat::Yuvj440p => "yuvj440p",
            PixelFormat::Yuvj411p => "yuvj411p",
            PixelFormat::Yuv440p => "yuv440p",
            PixelFormat::Yuv411p => "yuv411p",
            PixelFormat::Yuv422p16le => "yuv422p16le",
            PixelFormat::Yuv420p16be => "yuv420p16be",
            PixelFormat::Yuva420p => "yuva420p",
            PixelFormat::Yuva444p => "yuva444p",
            PixelFormat::Gbrp16le => "gbrp16le",
            PixelFormat::Gbrp16be => "gbrp16be",
            PixelFormat::Gbrap16be => "gbrap16be",
            PixelFormat::Grayf32le => "grayf32le",
            PixelFormat::Grayf32be => "grayf32be",
            PixelFormat::Gbrpf32le => "gbrpf32le",
            PixelFormat::Gbrpf32be => "gbrpf32be",
        }
    }

    fn from_name_internal(name: &str) -> Option<PixelFormat> {
        Some(match name {
            "yuv420p" => PixelFormat::Yuv420p,
            "yuv422p" => PixelFormat::Yuv422p,
            "yuv444p" => PixelFormat::Yuv444p,
            "yuv420p10le" => PixelFormat::Yuv420p10le,
            "yuv422p10le" => PixelFormat::Yuv422p10le,
            "yuv444p10le" => PixelFormat::Yuv444p10le,
            "yuv420p16le" => PixelFormat::Yuv420p16le,
            "yuv444p16le" => PixelFormat::Yuv444p16le,
            "nv12" => PixelFormat::Nv12,
            "nv21" => PixelFormat::Nv21,
            "yuyv422" | "yuyv422p" => PixelFormat::Yuyv422,
            "uyvy422" | "uyvy422p" => PixelFormat::Uyvy422,
            "gray" | "gray8" | "y8" => PixelFormat::Gray8,
            "gray16le" | "y16le" => PixelFormat::Gray16le,
            "rgb24" => PixelFormat::Rgb24,
            "bgr24" => PixelFormat::Bgr24,
            "rgba" => PixelFormat::Rgba,
            "bgra" => PixelFormat::Bgra,
            "argb" => PixelFormat::Argb,
            "abgr" => PixelFormat::Abgr,
            "rgb565le" => PixelFormat::Rgb565le,
            "gbrp" | "gbrp8" => PixelFormat::Gbrp,
            "gbrap" => PixelFormat::Gbrap,
            "pal8" => PixelFormat::Pal8,
            "rgb8" => PixelFormat::Rgb8,
            "bgr8" => PixelFormat::Bgr8,
            "rgb4_byte" => PixelFormat::Rgb4Byte,
            "bgr4_byte" => PixelFormat::Bgr4Byte,
            "monow" | "monowhite" => PixelFormat::Monowhite,
            "monob" | "monoblack" => PixelFormat::Monoblack,
            "gray16be" | "y16be" => PixelFormat::Gray16be,
            "ya8" | "gray8a" => PixelFormat::Ya8,
            "ya16le" => PixelFormat::Ya16le,
            "ya16be" => PixelFormat::Ya16be,
            "rgb48le" => PixelFormat::Rgb48le,
            "rgb48be" => PixelFormat::Rgb48be,
            "bgr48le" => PixelFormat::Bgr48le,
            "bgr48be" => PixelFormat::Bgr48be,
            "rgba64le" => PixelFormat::Rgba64le,
            "rgba64be" => PixelFormat::Rgba64be,
            "rgb555le" => PixelFormat::Rgb555le,
            "rgb555be" => PixelFormat::Rgb555be,
            "rgb565be" => PixelFormat::Rgb565be,
            "bgr555le" => PixelFormat::Bgr555le,
            "bgr555be" => PixelFormat::Bgr555be,
            "bgr565le" => PixelFormat::Bgr565le,
            "bgr565be" => PixelFormat::Bgr565be,
            "rgb444le" => PixelFormat::Rgb444le,
            "rgb0" => PixelFormat::Rgb0,
            "bgr0" => PixelFormat::Bgr0,
            "0rgb" => PixelFormat::ZeroRgb,
            "0bgr" => PixelFormat::ZeroBgr,
            "yuvj420p" => PixelFormat::Yuvj420p,
            "yuvj422p" => PixelFormat::Yuvj422p,
            "yuvj444p" => PixelFormat::Yuvj444p,
            "yuvj440p" => PixelFormat::Yuvj440p,
            "yuvj411p" => PixelFormat::Yuvj411p,
            "yuv440p" => PixelFormat::Yuv440p,
            "yuv411p" => PixelFormat::Yuv411p,
            "yuv422p16le" => PixelFormat::Yuv422p16le,
            "yuv420p16be" => PixelFormat::Yuv420p16be,
            "yuva420p" => PixelFormat::Yuva420p,
            "yuva444p" => PixelFormat::Yuva444p,
            "gbrp16le" => PixelFormat::Gbrp16le,
            "gbrp16be" => PixelFormat::Gbrp16be,
            "gbrap16be" => PixelFormat::Gbrap16be,
            "grayf32le" | "yf32le" => PixelFormat::Grayf32le,
            "grayf32be" | "yf32be" => PixelFormat::Grayf32be,
            "gbrpf32le" => PixelFormat::Gbrpf32le,
            "gbrpf32be" => PixelFormat::Gbrpf32be,
            _ => return None,
        })
    }

    /// `av_get_pix_fmt(name)` — canonical name, known alias, `rgb32`/`bgr32`,
    /// or native-endian suffix fallback (`"rgb48"` -> `"rgb48le"` on LE).
    pub fn from_name(name: &str) -> Option<PixelFormat> {
        let name = match name {
            "rgb32" => {
                if cfg!(target_endian = "big") {
                    "argb"
                } else {
                    "bgra"
                }
            }
            "bgr32" => {
                if cfg!(target_endian = "big") {
                    "abgr"
                } else {
                    "rgba"
                }
            }
            other => other,
        };
        if let Some(fmt) = Self::from_name_internal(name) {
            return Some(fmt);
        }
        let ne_suffix = if cfg!(target_endian = "big") {
            "be"
        } else {
            "le"
        };
        if name.len() <= 28 {
            let mut buf = [0u8; 32];
            buf[..name.len()].copy_from_slice(name.as_bytes());
            buf[name.len()..name.len() + 2].copy_from_slice(ne_suffix.as_bytes());
            if let Ok(s) = std::str::from_utf8(&buf[..name.len() + 2]) {
                return Self::from_name_internal(s);
            }
        }
        None
    }
}

impl std::fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
