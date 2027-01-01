//! `vp9_superframe_split` bitstream filter — literal port of
//! `FFmpeg/libavcodec/bsf/vp9_superframe_split.c`.
//!
//! Splits VP9 superframe packets (containing up to 8 frames with a trailing
//! `0xC0..=0xFF` superframe index) into individual single-frame packets,
//! clearing `pts` (`AV_NOPTS_VALUE`) on invisible sub-frames (`show_frame == 0`).

use std::sync::Arc;

use crate::{
    codec::{
        bsf::{BsfImpl, BsfIo},
        packet::Packet,
        params::CodecId,
    },
    fferror::{Error, Result},
    util::frame::NOPTS,
};

static VP9_CODEC_IDS: [CodecId; 1] = [CodecId::Vp9];

/// Pure helper that detects a VP9 superframe index at the tail of `data` and
/// returns the byte slices for each constituent frame (or a single-element slice
/// `&[data]` if `data` is not a superframe).
pub fn split_vp9_superframe(data: &[u8]) -> Result<Vec<(usize, usize)>> {
    if data.is_empty() {
        return Ok(vec![(0, 0)]);
    }
    let marker = data[data.len() - 1];
    if (marker & 0xE0) == 0xC0 {
        let length_size = 1 + (((marker >> 3) & 0x3) as usize);
        let nb_frames = 1 + ((marker & 0x7) as usize);
        let idx_size = 2 + nb_frames * length_size;
        if data.len() >= idx_size && data[data.len() - idx_size] == marker {
            let mut sizes = Vec::with_capacity(nb_frames);
            let mut pos = data.len() + 1 - idx_size;
            let mut total = 0usize;
            for _ in 0..nb_frames {
                let mut frame_size = 0usize;
                for j in 0..length_size {
                    frame_size |= (data[pos + j] as usize) << (j * 8);
                }
                pos += length_size;
                if frame_size == 0 || total.saturating_add(frame_size) > data.len() - idx_size {
                    return Err(Error::InvalidArgument(format!(
                        "Invalid frame size in VP9 superframe: {frame_size}"
                    )));
                }
                sizes.push((total, total + frame_size));
                total += frame_size;
            }
            return Ok(sizes);
        }
    }
    Ok(vec![(0, data.len())])
}

/// Returns `true` if a single VP9 frame's uncompressed header marks it invisible
/// (`show_existing_frame == 0 && show_frame == 0`).
pub fn vp9_frame_is_invisible(frame: &[u8]) -> bool {
    if frame.is_empty() {
        return false;
    }
    // Bit layout (MSB first):
    //   2 bits: frame_marker
    //   1 bit:  profile_low
    //   1 bit:  profile_high
    //   if profile == 3: 1 bit reserved
    //   1 bit:  show_existing_frame
    //   if !show_existing_frame:
    //     1 bit: frame_type
    //     1 bit: show_frame
    let b0 = frame[0];
    let profile = ((b0 >> 5) & 1) | (((b0 >> 4) & 1) << 1);
    let bit_pos = if profile == 3 { 5 } else { 4 };
    let bit = |idx: usize| -> u8 {
        let byte = frame.get(idx / 8).copied().unwrap_or(0);
        (byte >> (7 - (idx % 8))) & 1
    };
    let show_existing = bit(bit_pos) != 0;
    if show_existing {
        false
    } else {
        bit(bit_pos + 2) == 0
    }
}

/// `ff_vp9_superframe_split_bsf`.
pub struct Vp9SuperframeSplitBsf {
    buffer_pkt: Option<Packet>,
    ranges: Vec<(usize, usize)>,
    next_frame: usize,
}

impl Default for Vp9SuperframeSplitBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp9SuperframeSplitBsf {
    pub fn new() -> Self {
        Self {
            buffer_pkt: None,
            ranges: Vec::new(),
            next_frame: 0,
        }
    }
}

impl BsfImpl for Vp9SuperframeSplitBsf {
    fn name(&self) -> &'static str {
        "vp9_superframe_split"
    }

    fn codec_ids(&self) -> Option<&'static [CodecId]> {
        Some(&VP9_CODEC_IDS)
    }

    fn filter(&mut self, io: &mut BsfIo<'_>) -> Result<Packet> {
        if self.buffer_pkt.is_none() {
            let pkt = io.get_packet()?;
            if pkt.data.is_empty() {
                return Ok(pkt);
            }
            let ranges = split_vp9_superframe(&pkt.data)?;
            if ranges.len() == 1 && ranges[0] == (0, pkt.data.len()) {
                return Ok(pkt);
            }
            self.ranges = ranges;
            self.next_frame = 0;
            self.buffer_pkt = Some(pkt);
        }

        let (start, end) = self.ranges[self.next_frame];
        let src = self.buffer_pkt.as_ref().unwrap();
        let slice = &src.data[start..end];
        let mut out = src.clone();
        out.data = Arc::from(slice);
        if vp9_frame_is_invisible(slice) {
            out.pts = NOPTS;
        }

        self.next_frame += 1;
        if self.next_frame >= self.ranges.len() {
            self.buffer_pkt = None;
            self.ranges.clear();
            self.next_frame = 0;
        }
        Ok(out)
    }

    fn flush(&mut self) {
        self.buffer_pkt = None;
        self.ranges.clear();
        self.next_frame = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::bsf::BsfContext;

    #[test]
    fn splits_two_frame_superframe_and_clears_invisible_pts() {
        // Frame 0: marker=2 (10), prof=0 (00), show_existing=0, key=0, show=0 -> invisible: 0x80
        let f0 = [0x80u8, 0x11, 0x22];
        // Frame 1: marker=2 (10), prof=0 (00), show_existing=0, key=1, show=1 -> visible: 0x86
        let f1 = [0x86u8, 0xAA, 0xBB, 0xCC, 0xDD];
        // Superframe marker: 0b110_00_001 = 0xC1 (length_size=1, nb_frames=2)
        let mut sf = Vec::new();
        sf.extend_from_slice(&f0);
        sf.extend_from_slice(&f1);
        sf.push(0xC1);
        sf.push(f0.len() as u8);
        sf.push(f1.len() as u8);
        sf.push(0xC1);

        let mut bsf = BsfContext::alloc("vp9_superframe_split").unwrap();
        bsf.par_in.codec_id = CodecId::Vp9;
        bsf.init().unwrap();

        let mut pkt = Packet::from_vec(sf);
        pkt.pts = 42;
        bsf.send_packet(Some(pkt)).unwrap();

        let p0 = bsf.receive_packet().unwrap();
        assert_eq!(&*p0.data, &f0);
        assert_eq!(p0.pts, NOPTS);

        let p1 = bsf.receive_packet().unwrap();
        assert_eq!(&*p1.data, &f1);
        assert_eq!(p1.pts, 42);

        assert!(matches!(bsf.receive_packet(), Err(Error::Again)));
    }
}
