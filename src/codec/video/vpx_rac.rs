//! Common VP8 / VP9 arithmetic range coder (`libavcodec/vpx_rac.{h,c}` +
//! `libavcodec/vp89_rac.h`).
//!
//! Ported bit-identically from FFmpeg's `VPXRangeCoder`: 24-bit `code_word`
//! window with lazy 16-bit big-endian refills, zero-padded past slice end to
//! mirror FFmpeg's `AV_INPUT_BUFFER_PADDING_SIZE` guarantee.

use crate::fferror::{Error, Result};

/// Leading-zero normalization shift table for `high` in `0..=255`
/// (`ff_vpx_norm_shift` in `libavcodec/vpx_rac.c`).
pub const VPX_NORM_SHIFT: [u8; 256] = [
    8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Binary arithmetic range decoder shared by VP8 and VP9 (`VPXRangeCoder`).
#[derive(Clone, Debug)]
pub struct VpxRangeCoder<'a> {
    high: u32,
    /// Stored negated (`-bits_remaining`) to avoid negation on refill.
    bits: i32,
    buf: &'a [u8],
    pos: usize,
    code_word: u32,
    end_reached: u32,
}

impl<'a> VpxRangeCoder<'a> {
    /// `ff_vpx_init_range_decoder`.
    pub fn new(buf: &'a [u8]) -> Result<Self> {
        if buf.is_empty() {
            return Err(Error::InvalidData("empty VPX range-coder partition".into()));
        }
        let b0 = buf[0] as u32;
        let b1 = buf.get(1).copied().unwrap_or(0) as u32;
        let b2 = buf.get(2).copied().unwrap_or(0) as u32;
        Ok(Self {
            high: 255,
            bits: -16,
            buf,
            pos: 3,
            code_word: (b0 << 16) | (b1 << 8) | b2,
            end_reached: 0,
        })
    }

    /// `vpx_rac_is_end` — returns `true` once the partition has overrun past
    /// its tolerance margin.
    #[inline(always)]
    pub fn is_end(&mut self) -> bool {
        if self.pos >= self.buf.len() && self.bits >= 0 {
            self.end_reached += 1;
        }
        self.end_reached > 10
    }

    /// `vpx_rac_renorm`.
    #[inline(always)]
    pub fn renorm(&mut self) -> u32 {
        let shift = VPX_NORM_SHIFT[self.high as usize] as u32;
        let mut bits = self.bits;
        let mut code_word = self.code_word << shift;

        self.high <<= shift;
        bits += shift as i32;
        if bits >= 0 && self.pos < self.buf.len() {
            let b0 = self.buf[self.pos] as u32;
            let b1 = self.buf.get(self.pos + 1).copied().unwrap_or(0) as u32;
            self.pos += 2;
            code_word |= ((b0 << 8) | b1) << (bits as u32);
            bits -= 16;
        }
        self.bits = bits;
        code_word
    }

    /// `vpx_rac_get_prob` / `vpx_rac_get_prob_branchy`.
    #[inline(always)]
    pub fn get_prob(&mut self, prob: u8) -> bool {
        let code_word = self.renorm();
        let low = 1 + (((self.high - 1) * (prob as u32)) >> 8);
        let low_shift = low << 16;
        if code_word >= low_shift {
            self.high -= low;
            self.code_word = code_word - low_shift;
            true
        } else {
            self.high = low;
            self.code_word = code_word;
            false
        }
    }

    /// `vp89_rac_get` — equiprobable bit (`prob = 128`).
    #[inline(always)]
    pub fn get_bit(&mut self) -> bool {
        self.get_prob(128)
    }

    /// `vp89_rac_get_uint` — unsigned `bits`-bit integer, MSB first.
    #[inline]
    pub fn get_uint(&mut self, bits: u32) -> u32 {
        let mut value = 0u32;
        for _ in 0..bits {
            value = (value << 1) | (self.get_bit() as u32);
        }
        value
    }

    /// `vp8_rac_get_sint` — presence flag followed by `bits`-bit magnitude and
    /// sign flag.
    #[inline]
    pub fn get_sint(&mut self, bits: u32) -> i32 {
        if !self.get_bit() {
            return 0;
        }
        let v = self.get_uint(bits) as i32;
        if self.get_bit() { -v } else { v }
    }

    /// `vp8_rac_get_nn` — VP8 non-zero probability (`(u7 << 1) | (v == 0)`).
    #[inline]
    pub fn get_nn(&mut self) -> u8 {
        let v = (self.get_uint(7) << 1) as u8;
        if v == 0 { 1 } else { v }
    }

    /// `vp8_rac_get_coeff` — zero-terminated probability array extra bits.
    #[inline]
    pub fn get_coeff(&mut self, probs: &[u8]) -> i32 {
        let mut v = 0i32;
        for &p in probs {
            if p == 0 {
                break;
            }
            v = (v << 1) + (self.get_prob(p) as i32);
        }
        v
    }

    /// `vp89_rac_get_tree` — binary decision tree returning the negated leaf
    /// symbol (`<= 0`).
    #[inline(always)]
    pub fn get_tree(&mut self, tree: &[[i8; 2]], probs: &[u8]) -> u8 {
        let mut i = 0i8;
        loop {
            let b = self.get_prob(probs[i as usize]) as usize;
            i = tree[i as usize][b];
            if i <= 0 {
                return (-i) as u8;
            }
        }
    }

    /// `vpx_rac_get_prob_branchy` alias returning `u8` (`0` or `1`) for
    /// arithmetic indexing.
    #[inline(always)]
    pub fn get_prob_u8(&mut self, prob: u8) -> u8 {
        self.get_prob(prob) as u8
    }

    /// Number of bytes consumed (approximate, for diagnostics/tests).
    pub fn bytes_consumed(&self) -> usize {
        self.pos.min(self.buf.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renorm_and_equiprobable_decode() {
        // Known VP8 bool-coded sequence: all zeros -> first bits are 0.
        let data = [0x00u8, 0x00, 0x00, 0x00];
        let mut c = VpxRangeCoder::new(&data).unwrap();
        assert_eq!(c.get_uint(8), 0);
        assert!(!c.is_end());

        // All 0xFF -> all ones.
        let ones = [0xFFu8; 8];
        let mut c = VpxRangeCoder::new(&ones).unwrap();
        assert_eq!(c.get_uint(8), 0xFF);
        assert_eq!(c.get_sint(4), -15);
    }

    #[test]
    fn empty_buffer_rejected() {
        assert!(VpxRangeCoder::new(&[]).is_err());
    }
}
