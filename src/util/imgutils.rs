//! Image geometry utilities — port of `libavutil/imgutils.{h,c}`.

#![allow(clippy::needless_range_loop)]
//!
//! These are the functions every layer uses to answer "how large is a plane
//! row / a plane / a whole frame in format X at size WxH". The C semantics
//! that matter and are preserved exactly:
//!
//! * A plane's linesize is `max_step_of_plane * ceil(width >> chroma_shift)`,
//!   where the chroma shift applies only when the plane's *widest-step
//!   component* is U or V (`max_step_comp == 1 || == 2`) — this is what makes
//!   NV12's UV plane `2 * ceil(w/2)` while a hypothetical 16-bit Y plane in a
//!   subsampled format keeps its own width.
//! * Plane heights: planes 1 and 2 use `ceil(height >> log2_chroma_h)`.
//! * With `align = 1` (the only alignment Phase 1 uses — FFmpeg pads to 32 in
//!   some paths, we allocate compactly and document it) the buffer size is the
//!   plain sum of plane sizes.

use super::{
    pixdesc::{PixFmtDescriptor, PixFmtFlags, descriptor},
    pixfmt::PixelFormat,
    {Error, Result},
};

/// `AV_CEIL_RSHIFT(a, b)` — ceil(a / 2^b).
#[inline]
fn ceil_rshift(a: u32, b: u32) -> u32 {
    (a + (1 << b) - 1) >> b
}

/// `av_image_fill_max_pixsteps` — for each plane, the largest component step
/// and which component (index) provided it. `max_step_comp` drives the
/// chroma-shift decision in [`get_linesize`].
fn fill_max_pixsteps(desc: &PixFmtDescriptor) -> ([u8; 4], [u8; 4]) {
    let mut max_step = [0u8; 4];
    let mut max_step_comp = [0u8; 4];
    for i in 0..4 {
        let comp = &desc.comp[i];
        if comp.step > max_step[comp.plane as usize] {
            max_step[comp.plane as usize] = comp.step;
            max_step_comp[comp.plane as usize] = i as u8;
        }
    }
    (max_step, max_step_comp)
}

/// `image_get_linesize` (imgutils.c:54) — linesize of one plane.
fn image_get_linesize(
    width: u32,
    _plane: usize,
    max_step: u8,
    max_step_comp: u8,
    desc: &PixFmtDescriptor,
) -> Result<usize> {
    // Subsampling applies only when the plane's widest component is chroma.
    let s = if max_step_comp == 1 || max_step_comp == 2 {
        desc.log2_chroma_w
    } else {
        0
    };
    let shifted_w = ceil_rshift(width, s as u32);
    let mut linesize = (max_step as usize)
        .checked_mul(shifted_w as usize)
        .ok_or(Error::OutOfRange)?;
    if desc.flags.contains(PixFmtFlags::BITSTREAM) {
        linesize = (linesize >> 3) + usize::from((linesize & 7) != 0);
    }
    Ok(linesize)
}

/// `av_image_get_linesize`.
pub fn get_linesize(fmt: PixelFormat, width: u32, plane: usize) -> Result<usize> {
    let desc = descriptor(fmt);
    let (max_step, max_step_comp) = fill_max_pixsteps(desc);
    image_get_linesize(width, plane, max_step[plane], max_step_comp[plane], desc)
}

/// `av_image_fill_linesizes` — linesizes for all 4 planes (trailing unused
/// planes are 0).
pub fn fill_linesizes(fmt: PixelFormat, width: u32) -> Result<[usize; 4]> {
    let desc = descriptor(fmt);
    let (max_step, max_step_comp) = fill_max_pixsteps(desc);
    let mut linesizes = [0usize; 4];
    for i in 0..4 {
        linesizes[i] = image_get_linesize(width, i, max_step[i], max_step_comp[i], desc)?;
    }
    Ok(linesizes)
}

/// `av_image_fill_plane_sizes` — byte size of each plane given its linesize
/// and the image height. Planes past `count_planes` stay 0.
pub fn fill_plane_sizes(
    fmt: PixelFormat,
    height: u32,
    linesizes: &[usize; 4],
) -> Result<[usize; 4]> {
    let desc = descriptor(fmt);
    let mut sizes = [0usize; 4];

    sizes[0] = linesizes[0]
        .checked_mul(height as usize)
        .ok_or(Error::OutOfRange)?;

    if desc.flags.contains(PixFmtFlags::PAL) {
        // Palette is stored in plane 1 as 256 32-bit ARGB words (1024 bytes).
        sizes[1] = 256 * 4;
        return Ok(sizes);
    }

    let mut has_plane = [false; 4];
    for i in 0..desc.nb_components as usize {
        has_plane[desc.comp[i].plane as usize] = true;
    }
    for i in 1..4 {
        if !has_plane[i] {
            break; // C loop stops at the first absent plane
        }
        let s = if i == 1 || i == 2 {
            desc.log2_chroma_h
        } else {
            0
        };
        let h = ceil_rshift(height, s as u32);
        sizes[i] = linesizes[i]
            .checked_mul(h as usize)
            .ok_or(Error::OutOfRange)?;
    }
    Ok(sizes)
}

/// `av_image_get_buffer_size` — total bytes of a compact frame
/// (`FFALIGN(linesize, align)` per row; Phase 1 always calls with `align=1`).
pub fn get_buffer_size(fmt: PixelFormat, width: u32, height: u32, align: usize) -> Result<usize> {
    check_size(width, height)?;
    let linesizes = fill_linesizes(fmt, width)?;
    let mut aligned = [0usize; 4];
    for i in 0..4 {
        // FFALIGN
        aligned[i] = linesizes[i].div_ceil(align) * align;
    }
    let sizes = fill_plane_sizes(fmt, height, &aligned)?;
    let total: usize = sizes
        .iter()
        .try_fold(0usize, |acc, &s| acc.checked_add(s))
        .ok_or(Error::OutOfRange)?;
    Ok(total)
}

/// `av_image_check_size` (via `check_size2` with default max_pixels): rejects
/// empty or absurdly large frames before any allocation math.
pub fn check_size(w: u32, h: u32) -> Result<()> {
    if w == 0 || h == 0 || w > i32::MAX as u32 || h > i32::MAX as u32 {
        crate::log_error!(Some("imgutils"), "Picture size {w}x{h} is invalid");
        return Err(Error::OutOfRange);
    }
    Ok(())
}

/// `av_image_check_size2` (imgutils.c:296-303) with max=INT64_MAX,
/// format=0: the stride-overflow guards beyond the plain bounds —
/// `stride = linesize(fmt, w, 0)` (≤0 → 8·w), `stride += 1024`; reject
/// when `stride >= INT_MAX` or `stride·(h+128) >= INT_MAX`.
pub fn check_size2(fmt: PixelFormat, w: u32, h: u32) -> Result<()> {
    let mut stride = get_linesize(fmt, w, 0).unwrap_or(0) as i64;
    if stride <= 0 {
        stride = 8 * w as i64;
    }
    stride += 128 * 8;
    let invalid = w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i32::MAX as i64
        || stride * (h as i64 + 128) >= i32::MAX as i64;
    if invalid {
        crate::log_error!(Some("imgutils"), "Picture size {w}x{h} is invalid");
        return Err(Error::OutOfRange);
    }
    Ok(())
}

/// `av_image_copy_to_buffer` — pack frame planes (each with its own
/// `src_linesize`) into one contiguous buffer, row by row, honoring `align`
/// row padding. Returns the packed buffer; the C version writes into a
/// caller buffer and returns the size, the Rust version allocates.
pub fn copy_to_buffer(
    fmt: PixelFormat,
    width: u32,
    height: u32,
    align: usize,
    planes: &[&[u8]],
    src_linesizes: &[usize; 4],
) -> Result<Vec<u8>> {
    let size = get_buffer_size(fmt, width, height, align)?;
    let desc = descriptor(fmt);
    let linesizes = fill_linesizes(fmt, width)?;
    let nb_planes = {
        let mut n = 0usize;
        for i in 0..desc.nb_components as usize {
            n = n.max(desc.comp[i].plane as usize + 1);
        }
        n
    };

    let mut out = vec![0u8; size];
    let mut dst = out.as_mut_slice();
    for i in 0..nb_planes {
        let shift = if i == 1 || i == 2 {
            desc.log2_chroma_h
        } else {
            0
        };
        let h = ceil_rshift(height, shift as u32) as usize;
        let src = planes.get(i).copied().unwrap_or(&[]);
        for j in 0..h {
            let row = linesizes[i];
            let padded = row.div_ceil(align) * align;
            if dst.len() < padded || src.len() < j * src_linesizes[i] + row {
                return Err(Error::BufferTooSmall);
            }
            dst[..row].copy_from_slice(&src[j * src_linesizes[i]..j * src_linesizes[i] + row]);
            dst = &mut dst[padded..];
        }
    }
    if desc.flags.contains(PixFmtFlags::PAL) {
        let pal = planes.get(1).copied().unwrap_or(&[]);
        if dst.len() < 1024 || pal.len() < 1024 {
            return Err(Error::BufferTooSmall);
        }
        dst[..1024].copy_from_slice(&pal[..1024]);
    }
    Ok(out)
}

/// `avpriv_set_systematic_pal2` (`imgutils.c:171`) — populate a 256-entry
/// `0xAARRGGBB` palette for systematic 8-bit formats (`rgb8`, `bgr8`,
/// `rgb4_byte`, `bgr4_byte`, `gray`).
pub fn set_systematic_pal2(pal: &mut [u32; 256], fmt: PixelFormat) -> Result<()> {
    for (i, entry) in pal.iter_mut().enumerate() {
        let i = i as u32;
        let (r, g, b) = match fmt {
            PixelFormat::Rgb8 => ((i >> 5) * 36, ((i >> 2) & 7) * 36, (i & 3) * 85),
            PixelFormat::Bgr8 => ((i & 7) * 36, ((i >> 3) & 7) * 36, (i >> 6) * 85),
            PixelFormat::Rgb4Byte => ((i >> 3) * 255, ((i >> 1) & 3) * 85, (i & 1) * 255),
            PixelFormat::Bgr4Byte => ((i & 1) * 255, ((i >> 1) & 3) * 85, (i >> 3) * 255),
            PixelFormat::Gray8 => (i, i, i),
            _ => {
                return Err(Error::InvalidArgument(
                    "unsupported systematic pal format".into(),
                ));
            }
        };
        *entry = b + (g << 8) + (r << 16) + (0xFFu32 << 24);
    }
    Ok(())
}
