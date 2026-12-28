//! Null bitstream filter — port of `FFmpeg/libavcodec/bsf/null.c`.
//!
//! Passes packets through completely unchanged.

use crate::{
    codec::{packet::Packet, params::CodecId},
    fferror::Result,
};

use super::{BsfImpl, BsfIo};

pub struct NullBsf;

impl NullBsf {
    pub fn new() -> Self {
        Self
    }
}

impl Default for NullBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl BsfImpl for NullBsf {
    fn name(&self) -> &'static str {
        "null"
    }

    fn codec_ids(&self) -> Option<&'static [CodecId]> {
        None
    }

    fn filter(&mut self, io: &mut BsfIo<'_>) -> Result<Packet> {
        io.get_packet()
    }
}
