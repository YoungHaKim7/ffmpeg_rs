//! XPM (X PixMap) image decoder — port of `FFmpeg/libavcodec/xpmdec.c`.

use crate::{
    codec::{packet::Packet, params::CodecParameters, traits::Decoder},
    fferror::{Error, Result},
    util::{
        frame::{Frame, PictureType},
        imgutils,
        pixfmt::PixelFormat,
    },
};

const MIN_ELEMENT: u8 = b' ';
const MAX_ELEMENT: u8 = 0xFE;
const NB_ELEMENTS: usize = (MAX_ELEMENT - MIN_ELEMENT + 1) as usize;

/// Sorted X11 named color table (exact match to `xpmdec.c:color_table[]`).
const COLOR_TABLE: &[(&str, u32)] = &[
    ("AliceBlue", 0xFFF0F8FF),
    ("AntiqueWhite", 0xFFFAEBD7),
    ("Aqua", 0xFF00FFFF),
    ("Aquamarine", 0xFF7FFFD4),
    ("Azure", 0xFFF0FFFF),
    ("Beige", 0xFFF5F5DC),
    ("Bisque", 0xFFFFE4C4),
    ("Black", 0xFF000000),
    ("BlanchedAlmond", 0xFFFFEBCD),
    ("Blue", 0xFF0000FF),
    ("BlueViolet", 0xFF8A2BE2),
    ("Brown", 0xFFA52A2A),
    ("BurlyWood", 0xFFDEB887),
    ("CadetBlue", 0xFF5F9EA0),
    ("Chartreuse", 0xFF7FFF00),
    ("Chocolate", 0xFFD2691E),
    ("Coral", 0xFFFF7F50),
    ("CornflowerBlue", 0xFF6495ED),
    ("Cornsilk", 0xFFFFF8DC),
    ("Crimson", 0xFFDC143C),
    ("Cyan", 0xFF00FFFF),
    ("DarkBlue", 0xFF00008B),
    ("DarkCyan", 0xFF008B8B),
    ("DarkGoldenRod", 0xFFB8860B),
    ("DarkGray", 0xFFA9A9A9),
    ("DarkGreen", 0xFF006400),
    ("DarkKhaki", 0xFFBDB76B),
    ("DarkMagenta", 0xFF8B008B),
    ("DarkOliveGreen", 0xFF556B2F),
    ("Darkorange", 0xFFFF8C00),
    ("DarkOrchid", 0xFF9932CC),
    ("DarkRed", 0xFF8B0000),
    ("DarkSalmon", 0xFFE9967A),
    ("DarkSeaGreen", 0xFF8FBC8F),
    ("DarkSlateBlue", 0xFF483D8B),
    ("DarkSlateGray", 0xFF2F4F4F),
    ("DarkTurquoise", 0xFF00CED1),
    ("DarkViolet", 0xFF9400D3),
    ("DeepPink", 0xFFFF1493),
    ("DeepSkyBlue", 0xFF00BFFF),
    ("DimGray", 0xFF696969),
    ("DodgerBlue", 0xFF1E90FF),
    ("FireBrick", 0xFFB22222),
    ("FloralWhite", 0xFFFFFAF0),
    ("ForestGreen", 0xFF228B22),
    ("Fuchsia", 0xFFFF00FF),
    ("Gainsboro", 0xFFDCDCDC),
    ("GhostWhite", 0xFFF8F8FF),
    ("Gold", 0xFFFFD700),
    ("GoldenRod", 0xFFDAA520),
    ("Gray", 0xFFBEBEBE),
    ("Green", 0xFF00FF00),
    ("GreenYellow", 0xFFADFF2F),
    ("HoneyDew", 0xFFF0FFF0),
    ("HotPink", 0xFFFF69B4),
    ("IndianRed", 0xFFCD5C5C),
    ("Indigo", 0xFF4B0082),
    ("Ivory", 0xFFFFFFF0),
    ("Khaki", 0xFFF0E68C),
    ("Lavender", 0xFFE6E6FA),
    ("LavenderBlush", 0xFFFFF0F5),
    ("LawnGreen", 0xFF7CFC00),
    ("LemonChiffon", 0xFFFFFACD),
    ("LightBlue", 0xFFADD8E6),
    ("LightCoral", 0xFFF08080),
    ("LightCyan", 0xFFE0FFFF),
    ("LightGoldenRodYellow", 0xFFFAFAD2),
    ("LightGreen", 0xFF90EE90),
    ("LightGrey", 0xFFD3D3D3),
    ("LightPink", 0xFFFFB6C1),
    ("LightSalmon", 0xFFFFA07A),
    ("LightSeaGreen", 0xFF20B2AA),
    ("LightSkyBlue", 0xFF87CEFA),
    ("LightSlateGray", 0xFF778899),
    ("LightSteelBlue", 0xFFB0C4DE),
    ("LightYellow", 0xFFFFFFE0),
    ("Lime", 0xFF00FF00),
    ("LimeGreen", 0xFF32CD32),
    ("Linen", 0xFFFAF0E6),
    ("Magenta", 0xFFFF00FF),
    ("Maroon", 0xFFB03060),
    ("MediumAquaMarine", 0xFF66CDAA),
    ("MediumBlue", 0xFF0000CD),
    ("MediumOrchid", 0xFFBA55D3),
    ("MediumPurple", 0xFF9370D8),
    ("MediumSeaGreen", 0xFF3CB371),
    ("MediumSlateBlue", 0xFF7B68EE),
    ("MediumSpringGreen", 0xFF00FA9A),
    ("MediumTurquoise", 0xFF48D1CC),
    ("MediumVioletRed", 0xFFC71585),
    ("MidnightBlue", 0xFF191970),
    ("MintCream", 0xFFF5FFFA),
    ("MistyRose", 0xFFFFE4E1),
    ("Moccasin", 0xFFFFE4B5),
    ("NavajoWhite", 0xFFFFDEAD),
    ("Navy", 0xFF000080),
    ("None", 0x00000000),
    ("OldLace", 0xFFFDF5E6),
    ("Olive", 0xFF808000),
    ("OliveDrab", 0xFF6B8E23),
    ("Orange", 0xFFFFA500),
    ("OrangeRed", 0xFFFF4500),
    ("Orchid", 0xFFDA70D6),
    ("PaleGoldenRod", 0xFFEEE8AA),
    ("PaleGreen", 0xFF98FB98),
    ("PaleTurquoise", 0xFFAFEEEE),
    ("PaleVioletRed", 0xFFD87093),
    ("PapayaWhip", 0xFFFFEFD5),
    ("PeachPuff", 0xFFFFDAB9),
    ("Peru", 0xFFCD853F),
    ("Pink", 0xFFFFC0CB),
    ("Plum", 0xFFDDA0DD),
    ("PowderBlue", 0xFFB0E0E6),
    ("Purple", 0xFFA020F0),
    ("Red", 0xFFFF0000),
    ("RosyBrown", 0xFFBC8F8F),
    ("RoyalBlue", 0xFF4169E1),
    ("SaddleBrown", 0xFF8B4513),
    ("Salmon", 0xFFFA8072),
    ("SandyBrown", 0xFFF4A460),
    ("SeaGreen", 0xFF2E8B57),
    ("SeaShell", 0xFFFFF5EE),
    ("Sienna", 0xFFA0522D),
    ("Silver", 0xFFC0C0C0),
    ("SkyBlue", 0xFF87CEEB),
    ("SlateBlue", 0xFF6A5ACD),
    ("SlateGray", 0xFF708090),
    ("Snow", 0xFFFFFAFA),
    ("SpringGreen", 0xFF00FF7F),
    ("SteelBlue", 0xFF4682B4),
    ("Tan", 0xFFD2B48C),
    ("Teal", 0xFF008080),
    ("Thistle", 0xFFD8BFD8),
    ("Tomato", 0xFFFF6347),
    ("Turquoise", 0xFF40E0D0),
    ("Violet", 0xFFEE82EE),
    ("Wheat", 0xFFF5DEB3),
    ("White", 0xFFFFFFFF),
    ("WhiteSmoke", 0xFFF5F5F5),
    ("Yellow", 0xFFFFFF00),
    ("YellowGreen", 0xFF9ACD32),
];

#[inline]
fn hex_val(b: u8) -> u32 {
    match b {
        b'0'..=b'9' => (b - b'0') as u32,
        b'a'..=b'f' => (b - b'a' + 10) as u32,
        b'A'..=b'F' => (b - b'A' + 10) as u32,
        _ => 0,
    }
}

fn mod_strcspn(s: &[u8], reject: &[u8]) -> usize {
    let mut i = 0usize;
    while i < s.len() {
        if i + 1 < s.len() && s[i] == b'/' && s[i + 1] == b'*' {
            i += 2;
            while i + 1 < s.len() && !(s[i] == b'*' && s[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(s.len());
        } else if i + 1 < s.len() && s[i] == b'/' && s[i + 1] == b'/' {
            i += 2;
            while i < s.len() && s[i] != b'\n' {
                i += 1;
            }
            if i < s.len() {
                i += 1;
            }
        } else {
            if reject.contains(&s[i]) {
                break;
            }
            i += 1;
        }
    }
    i
}

fn color_string_to_rgba(s: &[u8]) -> u32 {
    let mut ret = 0xFF00_0000u32;
    if s.is_empty() {
        return ret;
    }
    if s[0] == b'#' {
        let p = &s[1..];
        match p.len() {
            3 => {
                ret |= (hex_val(p[2]) << 4) | (hex_val(p[1]) << 12) | (hex_val(p[0]) << 20);
            }
            4 => {
                ret = (hex_val(p[3]) << 4)
                    | (hex_val(p[2]) << 12)
                    | (hex_val(p[1]) << 20)
                    | (hex_val(p[0]) << 28);
            }
            6 => {
                ret |= hex_val(p[5])
                    | (hex_val(p[4]) << 4)
                    | (hex_val(p[3]) << 8)
                    | (hex_val(p[2]) << 12)
                    | (hex_val(p[1]) << 16)
                    | (hex_val(p[0]) << 20);
            }
            8 => {
                ret = hex_val(p[7])
                    | (hex_val(p[6]) << 4)
                    | (hex_val(p[5]) << 8)
                    | (hex_val(p[4]) << 12)
                    | (hex_val(p[3]) << 16)
                    | (hex_val(p[2]) << 20)
                    | (hex_val(p[1]) << 24)
                    | (hex_val(p[0]) << 28);
            }
            _ => {}
        }
        return ret;
    }
    if let Ok(name) = std::str::from_utf8(s) {
        for &(cname, color) in COLOR_TABLE {
            if cname.eq_ignore_ascii_case(name) {
                return color;
            }
        }
    }
    ret
}

fn ascii2index(cpixel: &[u8]) -> Result<usize> {
    let mut n = 0usize;
    let mut m = 1usize;
    for &b in cpixel {
        if !(MIN_ELEMENT..=MAX_ELEMENT).contains(&b) {
            return Err(Error::InvalidData("XPM pixel char out of range".into()));
        }
        n += ((b - MIN_ELEMENT) as usize) * m;
        m *= NB_ELEMENTS;
    }
    Ok(n)
}

/// `ff_xpm_decoder`.
#[derive(Debug, Default)]
pub struct XpmDecoder {
    pending: Option<Frame>,
    eof: bool,
}

impl XpmDecoder {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Decoder for XpmDecoder {
    fn init(&mut self, _params: &CodecParameters) -> Result<()> {
        self.pending = None;
        self.eof = false;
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
        let Some(sig_off) = buf.windows(9).position(|w| w == b"/* XPM */") else {
            return Err(Error::InvalidData("missing /* XPM */ signature".into()));
        };
        let mut s = &buf[sig_off..];
        let q = mod_strcspn(s, b"\"");
        if q >= s.len() {
            return Err(Error::InvalidData("missing XPM header string".into()));
        }
        s = &s[q + 1..];
        let q_end = s
            .iter()
            .position(|&b| b == b'"')
            .ok_or_else(|| Error::InvalidData("unterminated XPM header string".into()))?;
        let hdr_str = std::str::from_utf8(&s[..q_end])
            .map_err(|_| Error::InvalidData("non-UTF8 XPM header".into()))?;
        let nums: Vec<u32> = hdr_str
            .split_whitespace()
            .take(4)
            .filter_map(|t| t.parse::<u32>().ok())
            .collect();
        if nums.len() < 4 {
            return Err(Error::InvalidData("missing XPM image parameters".into()));
        }
        let (width, height, ncolors, cpp) = (nums[0], nums[1], nums[2] as usize, nums[3] as usize);
        imgutils::check_size(width, height)?;
        if cpp == 0 || cpp >= 5 {
            return Err(Error::InvalidData("invalid XPM cpp".into()));
        }
        let mut table_len = 1usize;
        for _ in 0..cpp {
            table_len = table_len
                .checked_mul(NB_ELEMENTS)
                .ok_or(Error::OutOfRange)?;
        }
        if ncolors == 0 || ncolors > table_len {
            return Err(Error::InvalidData("invalid XPM color count".into()));
        }

        // Advance past the comma after header string.
        s = &s[q_end + 1..];
        let comma = mod_strcspn(s, b",");
        if comma >= s.len() {
            return Err(Error::InvalidData("truncated XPM after header".into()));
        }
        s = &s[comma + 1..];

        // Use a flat lookup table for cpp <= 2 (<= 50k entries), HashMap for cpp 3..4.
        let mut flat_lut: Vec<u32> = if cpp <= 2 {
            vec![0u32; table_len]
        } else {
            Vec::new()
        };
        let mut map_lut: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();

        for _ in 0..ncolors {
            let q = mod_strcspn(s, b"\"");
            if q + 1 + cpp > s.len() {
                return Err(Error::InvalidData("truncated XPM color entry".into()));
            }
            s = &s[q + 1..];
            let index = ascii2index(&s[..cpp])?;
            s = &s[cpp..];
            let c_pos = s
                .windows(2)
                .position(|w| w == b"c ")
                .ok_or_else(|| Error::InvalidData("missing 'c ' in XPM color entry".into()))?;
            s = &s[c_pos + 2..];
            let color_len = s
                .iter()
                .position(|&b| b == b'"' || b == b' ' || b == b'\t')
                .unwrap_or(s.len());
            let rgba = color_string_to_rgba(&s[..color_len]);
            if cpp <= 2 {
                flat_lut[index] = rgba;
            } else {
                map_lut.insert(index, rgba);
            }
            let comma = mod_strcspn(s, b",");
            if comma >= s.len() {
                return Err(Error::InvalidData("truncated XPM color table".into()));
            }
            s = &s[comma + 1..];
        }

        let mut frame = Frame::alloc(PixelFormat::Bgra, width, height)?;
        frame.pict_type = PictureType::I;
        frame.copy_packet_props(pkt);
        let ls = frame.linesize(0);
        let plane = frame.plane_mut(0);

        for y in 0..height as usize {
            if s.is_empty() {
                return Err(Error::InvalidData("truncated XPM pixel rows".into()));
            }
            let q = mod_strcspn(s, b"\"");
            if q + 1 > s.len() {
                return Err(Error::InvalidData("missing XPM row quote".into()));
            }
            s = &s[q + 1..];
            let row = &mut plane[y * ls..y * ls + (width as usize) * 4];
            for x in 0..width as usize {
                if s.len() < cpp {
                    return Err(Error::InvalidData("truncated XPM pixel row".into()));
                }
                let idx = ascii2index(&s[..cpp])?;
                let px = if cpp <= 2 {
                    flat_lut[idx]
                } else {
                    map_lut.get(&idx).copied().unwrap_or(0)
                };
                row[x * 4..x * 4 + 4].copy_from_slice(&px.to_ne_bytes());
                s = &s[cpp..];
            }
            let comma = mod_strcspn(s, b",");
            if comma < s.len() {
                s = &s[comma + 1..];
            }
        }

        self.pending = Some(frame);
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
