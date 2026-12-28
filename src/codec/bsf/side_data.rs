//! Side data bitstream filter — port of `FFmpeg/libavcodec/bsf/side_data.c`
//! (FFmpeg 9.1).
//!
//! Removes side data from both stream parameters (`par_out.coded_side_data`)
//! and packets, or selects packets carrying any of the specified side data
//! types. Options mirror FFmpeg's `side_data` BSF verbatim:
//!
//! - `remove=<type>[+<type>...]` — side data handles (from
//!   `FF_PACKET_SIDE_DATA_HANDLES`) or numeric IDs to strip.
//! - `select=<type>[+<type>...]` — keep only packets carrying at least one of
//!   the listed side data types.

use crate::{
    codec::{
        packet::{Packet, PacketSideDataType},
        params::{CodecId, CodecParameters},
    },
    fferror::{Error, Result},
    util::rational::Rational,
};

use super::{BsfImpl, BsfIo};

#[derive(Default)]
pub struct SideDataBsf {
    remove: Vec<PacketSideDataType>,
    select: Vec<PacketSideDataType>,
}

impl SideDataBsf {
    pub fn new() -> Self {
        Self::default()
    }

    fn parse_type_list(val: &str) -> Result<Vec<PacketSideDataType>> {
        if val.trim().is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for tok in val.split('+') {
            let t = PacketSideDataType::from_handle(tok)
                .ok_or_else(|| Error::InvalidArgument(format!("unknown side data type '{tok}'")))?;
            out.push(t);
        }
        Ok(out)
    }

    fn is_selected(&self, pkt: &Packet) -> bool {
        if self.select.is_empty() {
            return true;
        }
        self.select.iter().any(|&t| {
            pkt.get_side_data(t).is_some()
                || (t == PacketSideDataType::SkipSamples
                    && (pkt.skip_samples != 0 || pkt.discard_padding != 0))
        })
    }
}

impl BsfImpl for SideDataBsf {
    fn name(&self) -> &'static str {
        "side_data"
    }

    fn codec_ids(&self) -> Option<&'static [CodecId]> {
        None
    }

    fn default_option(&self) -> Option<&'static str> {
        Some("remove")
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "remove" => {
                self.remove = Self::parse_type_list(value)?;
                Ok(())
            }
            "select" => {
                self.select = Self::parse_type_list(value)?;
                Ok(())
            }
            other => Err(Error::InvalidArgument(format!(
                "side_data bsf: unknown option '{other}'"
            ))),
        }
    }

    fn init(
        &mut self,
        _par_in: &CodecParameters,
        par_out: &mut CodecParameters,
        _tb_in: Rational,
        _tb_out: &mut Rational,
    ) -> Result<()> {
        for &kind in &self.remove {
            par_out.remove_coded_side_data(kind);
        }
        Ok(())
    }

    fn filter(&mut self, io: &mut BsfIo<'_>) -> Result<Packet> {
        let mut pkt = io.get_packet()?;
        if !self.is_selected(&pkt) {
            return Err(Error::Again);
        }
        for &kind in &self.remove {
            pkt.remove_side_data(kind);
        }
        Ok(pkt)
    }
}
