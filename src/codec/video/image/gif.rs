//! GIF (Graphics Interchange Format) decoder, encoder, and frame parser —
//! port of `FFmpeg/libavcodec/gifdec.c`, `gif.c`, `gif.h`, and `gif_parser.c`.

use crate::{
    NOPTS,
    codec::{
        packet::{Packet, PacketFlags},
        params::CodecParameters,
        traits::{Decoder, Encoder},
    },
    fferror::{Error, Result},
    util::{
        frame::{Frame, FrameFlags, PictureType},
        imgutils,
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

use super::lzw::{LzwDecoder, LzwEncoder, LzwMode};

pub const GIF87A_SIG: &[u8; 6] = b"GIF87a";
pub const GIF89A_SIG: &[u8; 6] = b"GIF89a";

pub const GCE_DISPOSAL_NONE: u8 = 0;
pub const GCE_DISPOSAL_INPLACE: u8 = 1;
pub const GCE_DISPOSAL_BACKGROUND: u8 = 2;
pub const GCE_DISPOSAL_RESTORE: u8 = 3;

pub const GIF_TRAILER: u8 = 0x3B;
pub const GIF_EXTENSION_INTRODUCER: u8 = 0x21;
pub const GIF_IMAGE_SEPARATOR: u8 = 0x2C;
pub const GIF_GCE_EXT_LABEL: u8 = 0xF9;
pub const GIF_COM_EXT_LABEL: u8 = 0xFE;
pub const GIF_APP_EXT_LABEL: u8 = 0xFF;
pub const NETSCAPE_EXT_STR: &[u8] = b"NETSCAPE2.0";

const GIF_TRANSPARENT_COLOR: u32 = 0x00FF_FFFF;
const DEFAULT_TRANSPARENCY_INDEX: u8 = 0x1F;

pub const GF_OFFSETTING: u32 = 1 << 0;
pub const GF_TRANSDIFF: u32 = 1 << 1;

// ===========================================================================
// GIF parser (`gif_parser.c`) — split raw GIF byte stream into per-frame pkts
// ===========================================================================

#[derive(Debug, Clone)]
pub struct GifParsedFrame {
    pub data: Vec<u8>,
    pub delay: i64,
    pub keyframe: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GifParseState {
    Idle,
    Header,
    Extension,
    ExtensionBlock,
    Image,
    ImageBlock,
}

/// Adapter for `gif_pipe` (`Image2PipeDemuxer::PipeSplitter`) returning raw frame payloads.
pub fn split_gif_pipe_frames(buf: &[u8]) -> Vec<Vec<u8>> {
    split_gif_frames(buf).into_iter().map(|f| f.data).collect()
}

/// Exact port of `gif_find_frame_end` + `gif_parse` (`gif_parser.c`) over a
/// complete GIF stream, producing one packet per animation frame.
pub fn split_gif_frames(buf: &[u8]) -> Vec<GifParsedFrame> {
    let mut frames = Vec::new();
    let mut state = GifParseState::Idle;
    let mut found_sig = 0u32;
    let mut found_start = false;
    let mut found_end = false;
    let mut index = 0usize;
    let mut gct_flag = false;
    let mut gct_size = 0usize;
    let mut block_size = 0usize;
    let mut etype = 0u8;
    let mut delay = 0i64;
    let mut keyframe = false;

    let mut frame_start = 0usize;
    let mut i = 0usize;

    while i < buf.len() {
        let mut split_here = false;

        if state == GifParseState::Idle {
            if i + 6 <= buf.len() && (&buf[i..i + 6] == GIF87A_SIG || &buf[i..i + 6] == GIF89A_SIG)
            {
                state = GifParseState::Header;
                found_sig += 1;
                keyframe = true;
            } else if buf[i] == GIF_EXTENSION_INTRODUCER {
                state = GifParseState::Extension;
                found_start = true;
            } else if buf[i] == GIF_IMAGE_SEPARATOR {
                if found_start && found_end && found_sig > 0 {
                    split_here = true;
                    found_start = true;
                    found_end = false;
                    index = 0;
                    gct_flag = false;
                    gct_size = 0;
                    state = GifParseState::Image;
                } else {
                    state = GifParseState::Image;
                }
            } else if buf[i] == GIF_TRAILER {
                state = GifParseState::Idle;
                found_end = true;
                found_sig = 0;
            } else {
                found_sig = 0;
            }
        }

        if split_here && i > frame_start {
            frames.push(GifParsedFrame {
                data: buf[frame_start..i].to_vec(),
                delay: if delay != 0 { delay } else { 10 },
                keyframe,
            });
            keyframe = false;
            delay = 0;
            frame_start = i;
        }

        match state {
            GifParseState::Idle => {}
            GifParseState::Header => {
                if index == 10 {
                    gct_flag = (buf[i] & 0x80) != 0;
                    gct_size = 3 * (1usize << ((buf[i] & 0x07) + 1));
                }
                if index >= 12 + usize::from(gct_flag) * gct_size {
                    state = GifParseState::Idle;
                    index = 0;
                    gct_flag = false;
                    gct_size = 0;
                    i += 1;
                    continue;
                }
                index += 1;
            }
            GifParseState::Extension => {
                if found_start && found_end && found_sig > 0 {
                    if i > frame_start {
                        frames.push(GifParsedFrame {
                            data: buf[frame_start..i].to_vec(),
                            delay: if delay != 0 { delay } else { 10 },
                            keyframe,
                        });
                        keyframe = false;
                        delay = 0;
                        frame_start = i;
                    }
                    found_start = false;
                    found_end = false;
                    index = 0;
                    gct_flag = false;
                    gct_size = 0;
                    state = GifParseState::Idle;
                    // Re-examine byte `i` in Idle state so the new extension starts cleanly.
                    continue;
                }
                if index == 1 {
                    etype = buf[i];
                }
                if index >= 2 {
                    block_size = buf[i] as usize;
                    index = 0;
                    state = GifParseState::ExtensionBlock;
                    i += 1;
                    continue;
                }
                index += 1;
            }
            GifParseState::ImageBlock => {
                if index == 0 {
                    block_size = buf[i] as usize;
                }
                if index >= block_size {
                    index = 0;
                    if block_size == 0 {
                        state = GifParseState::Idle;
                        found_end = true;
                    }
                    i += 1;
                    continue;
                }
                index += 1;
            }
            GifParseState::ExtensionBlock => {
                if etype == GIF_GCE_EXT_LABEL {
                    if index == 0 {
                        delay = 0;
                    }
                    if index == 1 || index == 2 {
                        delay |= (buf[i] as i64) << (8 * (index - 1));
                    }
                }
                if index >= block_size {
                    block_size = buf[i] as usize;
                    index = 0;
                    if block_size == 0 {
                        state = GifParseState::Idle;
                    }
                    i += 1;
                    continue;
                }
                index += 1;
            }
            GifParseState::Image => {
                if index == 9 {
                    gct_flag = (buf[i] & 0x80) != 0;
                    gct_size = 3 * (1usize << ((buf[i] & 0x07) + 1));
                }
                if index >= 10 + usize::from(gct_flag) * gct_size {
                    state = GifParseState::ImageBlock;
                    index = 0;
                    gct_flag = false;
                    gct_size = 0;
                    i += 1;
                    continue;
                }
                index += 1;
            }
        }
        i += 1;
    }

    if frame_start < buf.len() {
        let tail = &buf[frame_start..];
        if tail.contains(&GIF_IMAGE_SEPARATOR) {
            frames.push(GifParsedFrame {
                data: tail.to_vec(),
                delay: if delay != 0 { delay } else { 10 },
                keyframe,
            });
        }
    }
    frames
}

// ===========================================================================
// GifDecoder (`libavcodec/gifdec.c`)
// ===========================================================================

/// `ff_gif_decoder` — decodes single-frame and animated GIF packets to `BGRA`
/// (`AV_PIX_FMT_RGB32` on little-endian), maintaining persistent canvas and
/// GCE disposal state across animation frames.
pub struct GifDecoder {
    canvas: Option<Frame>,
    screen_width: u32,
    screen_height: u32,
    has_global_palette: bool,
    bits_per_pixel: u8,
    bg_color: u32,
    transparent_color_index: i32,
    gce_prev_disposal: u8,
    gce_disposal: u8,
    gce_l: usize,
    gce_t: usize,
    gce_w: usize,
    gce_h: usize,
    stored_img: Vec<u8>,
    stored_bg_color: u32,
    global_palette: [u32; 256],
    local_palette: [u32; 256],
    idx_line: Vec<u8>,
    sar: Rational,
    keyframe: bool,
    keyframe_ok: bool,
    pub trans_color: u32,
    pending: Option<Frame>,
    eof: bool,
}

impl Default for GifDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl GifDecoder {
    pub fn new() -> Self {
        Self {
            canvas: None,
            screen_width: 0,
            screen_height: 0,
            has_global_palette: false,
            bits_per_pixel: 0,
            bg_color: 0,
            transparent_color_index: -1,
            gce_prev_disposal: GCE_DISPOSAL_NONE,
            gce_disposal: GCE_DISPOSAL_NONE,
            gce_l: 0,
            gce_t: 0,
            gce_w: 0,
            gce_h: 0,
            stored_img: Vec::new(),
            stored_bg_color: 0,
            global_palette: [0; 256],
            local_palette: [0; 256],
            idx_line: Vec::new(),
            sar: Rational::UNKNOWN,
            keyframe: false,
            keyframe_ok: false,
            trans_color: GIF_TRANSPARENT_COLOR,
            pending: None,
            eof: false,
        }
    }

    fn read_palette(buf: &[u8], pos: &mut usize, pal: &mut [u32; 256], nb: usize) -> Result<()> {
        if *pos + nb * 3 > buf.len() {
            return Err(Error::InvalidData("truncated GIF palette".into()));
        }
        for entry in pal.iter_mut().take(nb) {
            let r = buf[*pos] as u32;
            let g = buf[*pos + 1] as u32;
            let b = buf[*pos + 2] as u32;
            *pos += 3;
            *entry = (0xFFu32 << 24) | (r << 16) | (g << 8) | b;
        }
        Ok(())
    }

    fn read_header1(&mut self, buf: &[u8], pos: &mut usize) -> Result<()> {
        if buf.len() - *pos < 13 {
            return Err(Error::InvalidData("GIF header too short".into()));
        }
        let sig = &buf[*pos..*pos + 6];
        if sig != GIF87A_SIG && sig != GIF89A_SIG {
            return Err(Error::InvalidData("invalid GIF signature".into()));
        }
        *pos += 6;
        self.transparent_color_index = -1;
        self.screen_width = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as u32;
        self.screen_height = u16::from_le_bytes([buf[*pos + 2], buf[*pos + 3]]) as u32;
        let v = buf[*pos + 4];
        self.has_global_palette = (v & 0x80) != 0;
        self.bits_per_pixel = (v & 0x07) + 1;
        let bg_idx = buf[*pos + 5] as usize;
        let aspect = buf[*pos + 6] as i32;
        *pos += 7;
        if aspect != 0 {
            self.sar = Rational::new(aspect + 15, 64);
        } else {
            self.sar = Rational::UNKNOWN;
        }
        imgutils::check_size(self.screen_width, self.screen_height)?;

        if self.has_global_palette {
            let n = 1usize << self.bits_per_pixel;
            Self::read_palette(buf, pos, &mut self.global_palette, n)?;
            self.bg_color = self.global_palette[bg_idx];
        }
        Ok(())
    }

    fn read_extension(&mut self, buf: &[u8], pos: &mut usize) -> Result<()> {
        if buf.len() - *pos < 2 {
            return Err(Error::InvalidData("truncated GIF extension".into()));
        }
        let ext_code = buf[*pos];
        let mut ext_len = buf[*pos + 1] as usize;
        *pos += 2;

        if ext_code == GIF_GCE_EXT_LABEL && ext_len == 4 {
            if buf.len() - *pos < 5 {
                return Err(Error::InvalidData("truncated GIF GCE".into()));
            }
            let gce_flags = buf[*pos];
            let gce_trans = buf[*pos + 3] as i32;
            *pos += 4;
            self.transparent_color_index = if (gce_flags & 1) != 0 { gce_trans } else { -1 };
            let disp = (gce_flags >> 2) & 0x07;
            self.gce_disposal = if disp > 3 { GCE_DISPOSAL_NONE } else { disp };
            ext_len = buf[*pos] as usize;
            *pos += 1;
        }

        while ext_len != 0 {
            if buf.len() - *pos < ext_len + 1 {
                return Err(Error::InvalidData(
                    "truncated GIF extension sub-block".into(),
                ));
            }
            *pos += ext_len;
            ext_len = buf[*pos] as usize;
            *pos += 1;
        }
        Ok(())
    }

    fn read_image(&mut self, buf: &[u8], pos: &mut usize) -> Result<()> {
        if buf.len() - *pos < 9 {
            return Err(Error::InvalidData("truncated GIF image descriptor".into()));
        }
        let left = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize;
        let top = u16::from_le_bytes([buf[*pos + 2], buf[*pos + 3]]) as usize;
        let mut width = u16::from_le_bytes([buf[*pos + 4], buf[*pos + 5]]) as usize;
        let mut height = u16::from_le_bytes([buf[*pos + 6], buf[*pos + 7]]) as usize;
        let flags = buf[*pos + 8];
        *pos += 9;

        let is_interleaved = (flags & 0x40) != 0;
        let has_local_palette = (flags & 0x80) != 0;
        let bpp = (flags & 0x07) + 1;

        let pal: [u32; 256] = if has_local_palette {
            let pal_size = 1usize << bpp;
            Self::read_palette(buf, pos, &mut self.local_palette, pal_size)?;
            self.local_palette
        } else {
            if !self.has_global_palette {
                return Err(Error::InvalidData(
                    "GIF frame has neither global nor local palette".into(),
                ));
            }
            self.global_palette
        };

        let sw = self.screen_width as usize;
        let sh = self.screen_height as usize;

        if width == 0 || width > sw {
            width = sw;
        }
        if left >= sw {
            return Err(Error::InvalidData("GIF image left >= screen width".into()));
        }
        if height == 0 || height > sh {
            height = sh;
        }
        if top >= sh {
            return Err(Error::InvalidData("GIF image top >= screen height".into()));
        }
        let pw = if left + width > sw { sw - left } else { width };
        if top + height > sh {
            height = sh - top;
        }

        let canvas = self
            .canvas
            .as_mut()
            .ok_or_else(|| Error::InvalidData("missing GIF canvas".into()))?;
        canvas.make_writable()?;
        let ls = canvas.linesize(0);
        let plane = canvas.plane_mut(0);

        if self.keyframe {
            let fill_color = if self.transparent_color_index == -1 && self.has_global_palette {
                self.bg_color
            } else {
                self.trans_color
            };
            let fb = fill_color.to_ne_bytes();
            for y in 0..sh {
                let row = &mut plane[y * ls..y * ls + sw * 4];
                for px in row.as_chunks_mut::<4>().0 {
                    *px = fb;
                }
            }
        }

        if self.gce_prev_disposal == GCE_DISPOSAL_BACKGROUND {
            let fb = self.stored_bg_color.to_ne_bytes();
            for y in self.gce_t..self.gce_t + self.gce_h {
                let row =
                    &mut plane[y * ls + self.gce_l * 4..y * ls + (self.gce_l + self.gce_w) * 4];
                for px in row.as_chunks_mut::<4>().0 {
                    *px = fb;
                }
            }
        } else if self.gce_prev_disposal == GCE_DISPOSAL_RESTORE && self.stored_img.len() >= ls * sh
        {
            for y in self.gce_t..self.gce_t + self.gce_h {
                let off = y * ls + self.gce_l * 4;
                let bytes = self.gce_w * 4;
                plane[off..off + bytes].copy_from_slice(&self.stored_img[off..off + bytes]);
            }
        }

        self.gce_prev_disposal = self.gce_disposal;
        if self.gce_disposal != GCE_DISPOSAL_NONE {
            self.gce_l = left;
            self.gce_t = top;
            self.gce_w = pw;
            self.gce_h = height;
            if self.gce_disposal == GCE_DISPOSAL_BACKGROUND {
                self.stored_bg_color = if self.transparent_color_index >= 0 {
                    self.trans_color
                } else {
                    self.bg_color
                };
            } else if self.gce_disposal == GCE_DISPOSAL_RESTORE {
                self.stored_img.resize(ls * sh, 0);
                for y in top..top + height {
                    let off = y * ls + left * 4;
                    let bytes = pw * 4;
                    self.stored_img[off..off + bytes].copy_from_slice(&plane[off..off + bytes]);
                }
            }
        }

        if buf.len() - *pos < 2 {
            return Err(Error::InvalidData("truncated GIF LZW stream".into()));
        }
        let code_size = buf[*pos] as usize;
        *pos += 1;
        let mut lzw = LzwDecoder::new(code_size, &buf[*pos..], LzwMode::Gif)?;
        self.idx_line.resize(width, 0);

        let mut pass = 0usize;
        let mut y1 = 0usize;
        for _y in 0..height {
            let count = lzw.decode(&mut self.idx_line[..width]);
            if count != width {
                break;
            }
            let row_off = (top + y1) * ls + left * 4;
            for x in 0..pw {
                let idx = self.idx_line[x];
                if idx as i32 != self.transparent_color_index {
                    let c = pal[idx as usize].to_ne_bytes();
                    plane[row_off + x * 4..row_off + x * 4 + 4].copy_from_slice(&c);
                }
            }
            if is_interleaved {
                y1 += match pass {
                    0 | 1 => 8,
                    2 => 4,
                    _ => 2,
                };
                while y1 >= height {
                    y1 = 4 >> pass.min(3);
                    pass += 1;
                    if pass > 4 {
                        break;
                    }
                }
            } else {
                y1 += 1;
            }
        }
        let consumed = lzw.decode_tail();
        *pos = (*pos + consumed).min(buf.len());

        self.transparent_color_index = -1;
        self.gce_disposal = GCE_DISPOSAL_NONE;
        Ok(())
    }

    fn parse_next_image(&mut self, buf: &[u8], pos: &mut usize) -> Result<bool> {
        while *pos < buf.len() {
            let code = buf[*pos];
            *pos += 1;
            match code {
                GIF_IMAGE_SEPARATOR => {
                    self.read_image(buf, pos)?;
                    return Ok(true);
                }
                GIF_EXTENSION_INTRODUCER => self.read_extension(buf, pos)?,
                GIF_TRAILER => return Ok(false),
                _ => {
                    return Err(Error::InvalidData(format!(
                        "unknown GIF block 0x{code:02X}"
                    )));
                }
            }
        }
        Ok(false)
    }
}

impl Decoder for GifDecoder {
    fn init(&mut self, _params: &CodecParameters) -> Result<()> {
        *self = Self::new();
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
        let buf = &pkt.data;
        let mut pos = 0usize;

        self.keyframe = buf.len() >= 6 && (&buf[0..6] == GIF87A_SIG || &buf[0..6] == GIF89A_SIG);
        if self.keyframe {
            self.keyframe_ok = false;
            self.gce_prev_disposal = GCE_DISPOSAL_NONE;
            self.read_header1(buf, &mut pos)?;
            self.canvas = Some(Frame::alloc(
                PixelFormat::Bgra,
                self.screen_width,
                self.screen_height,
            )?);
            self.idx_line.resize(self.screen_width as usize, 0);
        } else if !self.keyframe_ok {
            return Err(Error::InvalidData(
                "cannot decode GIF frame without keyframe".into(),
            ));
        }

        let got = self.parse_next_image(buf, &mut pos)?;
        if !got {
            return Ok(());
        }
        let mut out = self.canvas.as_ref().unwrap().clone();
        out.copy_packet_props(pkt);
        out.pict_type = if self.keyframe {
            PictureType::I
        } else {
            PictureType::P
        };
        out.flags = if self.keyframe {
            FrameFlags::KEY
        } else {
            FrameFlags(0)
        };
        out.sample_aspect_ratio = self.sar;
        self.keyframe_ok |= self.keyframe;
        self.pending = Some(out);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.pending.take() {
            Some(f) => Ok(f),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}

// ===========================================================================
// GifEncoder (`libavcodec/gif.c`)
// ===========================================================================

fn get_palette_transparency_index(pal: Option<&[u32; 256]>) -> i32 {
    let Some(pal) = pal else {
        return -1;
    };
    let mut transparent_idx = -1i32;
    let mut smallest_alpha = 0xFFu32;
    for (i, &v) in pal.iter().enumerate() {
        let a = v >> 24;
        if a < smallest_alpha {
            smallest_alpha = a;
            transparent_idx = i as i32;
        }
    }
    if smallest_alpha < 128 {
        transparent_idx
    } else {
        -1
    }
}

fn shrink_palette(src: &[u32; 256]) -> ([u8; 256], [u32; 256], usize) {
    let mut map = [0u8; 256];
    let mut dst = [0xFFFF_FFFFu32; 256];
    let mut colors_seen = 0usize;
    for i in 0..256 {
        let seen = dst[..colors_seen].contains(&src[i]);
        if !seen {
            dst[colors_seen] = src[i];
            map[i] = colors_seen as u8;
            colors_seen += 1;
        }
    }
    (map, dst, colors_seen)
}

fn pick_palette_entry(
    buf: &[u8],
    linesize: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) -> i32 {
    let mut hist = [0u32; 256];
    for y in y0..y0 + h {
        let row = &buf[y * linesize + x0..y * linesize + x0 + w];
        for &px in row {
            hist[px as usize] += 1;
        }
    }
    for (i, &c) in hist.iter().enumerate() {
        if c == 0 {
            return i as i32;
        }
    }
    -1
}

/// `ff_gif_encoder` (`libavcodec/gif.c`).
pub struct GifEncoder {
    pub flags: u32,
    pub gifimage: bool,
    pub use_global_palette: bool,
    palette: [u32; 256],
    palette_loaded: bool,
    transparent_index: i32,
    last_frame: Option<Frame>,
    frame_num: u64,
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl Default for GifEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl GifEncoder {
    pub fn new() -> Self {
        Self {
            flags: GF_OFFSETTING | GF_TRANSDIFF,
            gifimage: false,
            use_global_palette: true,
            palette: [0; 256],
            palette_loaded: false,
            transparent_index: -1,
            last_frame: None,
            frame_num: 0,
            time_base: Rational::new(1, 100),
            pending: None,
            eof: false,
        }
    }

    fn is_image_translucent(&self, buf: &[u8], ls: usize, w: usize, h: usize) -> bool {
        if self.transparent_index < 0 {
            return false;
        }
        let t = self.transparent_index as u8;
        for y in 0..h {
            if buf[y * ls..y * ls + w].contains(&t) {
                return true;
            }
        }
        false
    }

    fn crop_translucent(
        &self,
        buf: &[u8],
        ls: usize,
        w: usize,
        h: usize,
    ) -> (usize, usize, usize, usize) {
        if (self.flags & GF_OFFSETTING) == 0 || self.transparent_index < 0 {
            return (0, 0, w, h);
        }
        let trans = self.transparent_index as u8;
        let (mut x_start, mut y_start) = (0usize, 0usize);
        let (mut x_end, mut y_end) = (w - 1, h - 1);

        while y_start < y_end
            && buf[y_start * ls..y_start * ls + w]
                .iter()
                .all(|&p| p == trans)
        {
            y_start += 1;
        }
        while y_end > y_start && buf[y_end * ls..y_end * ls + w].iter().all(|&p| p == trans) {
            y_end -= 1;
        }
        while x_start < x_end && (y_start..y_end).all(|y| buf[y * ls + x_start] == trans) {
            x_start += 1;
        }
        while x_end > x_start && (y_start..y_end).all(|y| buf[y * ls + x_end] == trans) {
            x_end -= 1;
        }
        (x_start, y_start, x_end + 1 - x_start, y_end + 1 - y_start)
    }

    fn crop_opaque(
        &self,
        has_local_pal: bool,
        buf: &[u8],
        ls: usize,
        w: usize,
        h: usize,
    ) -> (usize, usize, usize, usize) {
        let Some(ref last) = self.last_frame else {
            return (0, 0, w, h);
        };
        if (self.flags & GF_OFFSETTING) == 0 || has_local_pal {
            return (0, 0, w, h);
        }
        let rbuf = last.plane(0);
        let rls = last.linesize(0);
        let (mut x_start, mut y_start) = (0usize, 0usize);
        let (mut x_end, mut y_end) = (w - 1, h - 1);

        while y_start < y_end
            && rbuf[y_start * rls..y_start * rls + w] == buf[y_start * ls..y_start * ls + w]
        {
            y_start += 1;
        }
        while y_end > y_start
            && rbuf[y_end * rls..y_end * rls + w] == buf[y_end * ls..y_end * ls + w]
        {
            y_end -= 1;
        }
        while x_start < x_end
            && (y_start..=y_end).all(|y| rbuf[y * rls + x_start] == buf[y * ls + x_start])
        {
            x_start += 1;
        }
        while x_end > x_start
            && (y_start..=y_end).all(|y| rbuf[y * rls + x_end] == buf[y * ls + x_end])
        {
            x_end -= 1;
        }
        (x_start, y_start, x_end + 1 - x_start, y_end + 1 - y_start)
    }
}

impl Encoder for GifEncoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.width > 65535 || params.height > 65535 {
            return Err(Error::InvalidArgument("GIF dimensions exceed 65535".into()));
        }
        self.transparent_index = -1;
        self.palette_loaded = false;
        self.last_frame = None;
        self.frame_num = 0;
        self.pending = None;
        self.eof = false;
        self.time_base = Rational::new(1, 100);
        if params.format != PixelFormat::Pal8 {
            imgutils::set_systematic_pal2(&mut self.palette, params.format)?;
        }
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        let Some(frame) = frame else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }
        if frame.width > 65535 || frame.height > 65535 {
            return Err(Error::InvalidArgument("GIF dimensions exceed 65535".into()));
        }

        let mut local_pal_opt: Option<[u32; 256]> = None;
        if frame.format == PixelFormat::Pal8 {
            let pb = frame
                .palette()
                .ok_or_else(|| Error::InvalidData("PAL8 frame missing palette".into()))?;
            let mut cur_pal = [0u32; 256];
            for (i, c) in pb.as_chunks::<4>().0.iter().take(256).enumerate() {
                cur_pal[i] = u32::from_ne_bytes(*c);
            }
            if !self.palette_loaded {
                self.palette = cur_pal;
                self.transparent_index = get_palette_transparency_index(Some(&cur_pal));
                self.palette_loaded = true;
                if !self.use_global_palette {
                    local_pal_opt = Some(cur_pal);
                }
            } else if cur_pal != self.palette {
                local_pal_opt = Some(cur_pal);
            }
        } else if !self.palette_loaded {
            imgutils::set_systematic_pal2(&mut self.palette, frame.format)?;
            self.palette_loaded = true;
        }

        let w = frame.width as usize;
        let h = frame.height as usize;
        let ls = frame.linesize(0);
        let buf = frame.plane(0);

        let mut honor_transparency = (self.flags & GF_TRANSDIFF) != 0
            && self.last_frame.is_some()
            && local_pal_opt.is_none();

        let (x_start, y_start, width, height, disposal) =
            if !self.gifimage && self.is_image_translucent(buf, ls, w, h) {
                let (xs, ys, cw, ch) = self.crop_translucent(buf, ls, w, h);
                honor_transparency = false;
                (xs, ys, cw, ch, GCE_DISPOSAL_BACKGROUND)
            } else {
                let (xs, ys, cw, ch) = self.crop_opaque(local_pal_opt.is_some(), buf, ls, w, h);
                (xs, ys, cw, ch, GCE_DISPOSAL_INPLACE)
            };

        let mut out = Vec::with_capacity(w * h + 1024);

        // GIF logical screen descriptor header on frame 0 (or every frame in gifimage mode).
        if self.gifimage || self.frame_num == 0 {
            let global_pal = local_pal_opt.as_ref().unwrap_or(&self.palette);
            let aspect: u8 =
                if frame.sample_aspect_ratio.num > 0 && frame.sample_aspect_ratio.den > 0 {
                    let a = (frame.sample_aspect_ratio.num as i64) * 64
                        / (frame.sample_aspect_ratio.den as i64)
                        - 15;
                    if (0..=255).contains(&a) { a as u8 } else { 0 }
                } else {
                    0
                };

            out.extend_from_slice(GIF89A_SIG);
            out.extend_from_slice(&(frame.width as u16).to_le_bytes());
            out.extend_from_slice(&(frame.height as u16).to_le_bytes());
            let bcid = get_palette_transparency_index(Some(global_pal));
            let flags_byte = (u8::from(self.use_global_palette) << 7)
                | 0x70
                | if self.use_global_palette { 7 } else { 0 };
            out.push(flags_byte);
            out.push(if bcid < 0 {
                DEFAULT_TRANSPARENCY_INDEX
            } else {
                bcid as u8
            });
            out.push(aspect);
            if self.use_global_palette {
                for &v in global_pal {
                    out.push(((v >> 16) & 0xFF) as u8);
                    out.push(((v >> 8) & 0xFF) as u8);
                    out.push((v & 0xFF) as u8);
                }
            }
        }

        let mut trans = self.transparent_index;
        if honor_transparency && trans < 0 {
            trans = pick_palette_entry(buf, ls, x_start, y_start, width, height);
        }
        if trans < 0 {
            honor_transparency = false;
        }

        let (map, shrunk_pal, shrunk_count) = if local_pal_opt.is_some() || !self.use_global_palette
        {
            let pal = local_pal_opt.as_ref().unwrap_or(&self.palette);
            shrink_palette(pal)
        } else {
            ([0u8; 256], [0xFFFF_FFFFu32; 256], 0usize)
        };

        let bcid = if honor_transparency || disposal == GCE_DISPOSAL_BACKGROUND {
            trans
        } else {
            get_palette_transparency_index(local_pal_opt.as_ref())
        };

        // Graphic Control Extension
        out.push(GIF_EXTENSION_INTRODUCER);
        out.push(GIF_GCE_EXT_LABEL);
        out.push(0x04);
        out.push((disposal << 2) | u8::from(bcid >= 0));
        out.extend_from_slice(&5u16.to_le_bytes()); // default delay = 5 centiseconds
        out.push(if bcid < 0 {
            DEFAULT_TRANSPARENCY_INDEX
        } else if shrunk_count > 0 {
            map[bcid as usize]
        } else {
            bcid as u8
        });
        out.push(0x00);

        // Image Descriptor
        out.push(GIF_IMAGE_SEPARATOR);
        out.extend_from_slice(&(x_start as u16).to_le_bytes());
        out.extend_from_slice(&(y_start as u16).to_le_bytes());
        out.extend_from_slice(&(width as u16).to_le_bytes());
        out.extend_from_slice(&(height as u16).to_le_bytes());

        if local_pal_opt.is_some() || !self.use_global_palette {
            let pow2_count = if shrunk_count <= 1 {
                0u32
            } else {
                (shrunk_count - 1).ilog2()
            };
            out.push((1 << 7) | (pow2_count as u8));
            for &v in shrunk_pal.iter().take(1usize << (pow2_count + 1)) {
                out.push(((v >> 16) & 0xFF) as u8);
                out.push(((v >> 8) & 0xFF) as u8);
                out.push((v & 0xFF) as u8);
            }
        } else {
            out.push(0x00);
        }

        // LZW minimum code size = 8
        out.push(0x08);

        let mut lzw = LzwEncoder::new(12, LzwMode::Gif, true);
        let remapped: Vec<u8> = if shrunk_count > 0 {
            let mut tmp = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    tmp[y * w + x] = map[buf[y * ls + x] as usize];
                }
            }
            tmp
        } else {
            Vec::new()
        };
        let (src_buf, src_ls): (&[u8], usize) = if shrunk_count > 0 {
            (&remapped, w)
        } else {
            (buf, ls)
        };

        if honor_transparency {
            let last = self.last_frame.as_ref().unwrap();
            let rbuf = last.plane(0);
            let rls = last.linesize(0);
            let mut line = vec![0u8; width];
            for y in 0..height {
                let srow = &src_buf[(y_start + y) * src_ls + x_start..][..width];
                let rrow = &rbuf[(y_start + y) * rls + x_start..][..width];
                for x in 0..width {
                    line[x] = if rrow[x] == srow[x] {
                        trans as u8
                    } else {
                        srow[x]
                    };
                }
                lzw.encode(&line);
            }
        } else {
            for y in 0..height {
                let srow = &src_buf[(y_start + y) * src_ls + x_start..][..width];
                lzw.encode(srow);
            }
        }
        let compressed = lzw.finish();
        for chunk in compressed.chunks(255) {
            out.push(chunk.len() as u8);
            out.extend_from_slice(chunk);
        }
        out.push(0x00); // block terminator

        if !self.gifimage {
            self.last_frame = Some(frame.clone());
        }

        let is_key = self.gifimage || self.frame_num == 0;
        self.frame_num += 1;

        let mut pkt = Packet::from_vec(out);
        pkt.pts = if frame.pts != NOPTS {
            if frame.time_base.num > 0 && frame.time_base.den > 0 {
                crate::util::mathematics::rescale_q(frame.pts, frame.time_base, self.time_base)
            } else {
                frame.pts
            }
        } else {
            (self.frame_num as i64 - 1) * 4
        };
        pkt.dts = pkt.pts;
        pkt.duration = if frame.duration > 0 && frame.time_base.num > 0 {
            crate::util::mathematics::rescale_q(frame.duration, frame.time_base, self.time_base)
                .max(1)
        } else {
            4
        };
        pkt.time_base = self.time_base;
        if is_key {
            pkt.flags = PacketFlags::KEY;
        }
        self.pending = Some(pkt);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.pending.take() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}
