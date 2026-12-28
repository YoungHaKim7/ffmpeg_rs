//! JPEG APP segment injection bitstream filter — port of
//! `FFmpeg/libavcodec/bsf/jpegapp.c` (FFmpeg 9.1).
//!
//! Sidecar format (big-endian), one record per encoded JPEG packet:
//! ```text
//! u32be length
//! u8    payload[length]
//! ```
//! Payload is zero or more complete JPEG APP segments (`FF E0`..`FF EF`),
//! each with a 16-bit big-endian length that includes those two length bytes.
//! A zero-length record leaves the packet unchanged.
//!
//! After SOI (`FF D8`), the payload is inserted. If the payload starts with
//! `APP0` (`FF E0`) and the two bytes immediately after SOI are `APP0`, the
//! existing APP0 segment is dropped so the sidecar replaces it.
//!
//! A sidecar read or validation error stops further record consumption for this
//! filter context; flushing does not clear `read_error` (matching C verbatim).

use std::sync::Arc;

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters},
    },
    fferror::{Error, Result},
    util::rational::Rational,
};

use super::{BsfImpl, BsfIo};

const JPEGAPP_MAX_RECORD: usize = 16 * 1024 * 1024;
const APP0: u8 = 0xE0;
const APP15: u8 = 0xEF;
static JPEGAPP_CODECS: [CodecId; 1] = [CodecId::Mjpeg];

#[derive(Default)]
pub struct JpegAppBsf {
    sidecar: Vec<u8>,
    pos: usize,
    read_error: Option<String>,
    packet_index: i64,
}

impl JpegAppBsf {
    pub fn new() -> Self {
        Self::default()
    }

    /// Directly set raw sidecar bytes (equivalent to `av_opt_set_bin`).
    pub fn set_sidecar(&mut self, bytes: Vec<u8>) {
        self.sidecar = bytes;
    }

    fn hex_nibble(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }

    /// `set_string_binary` (`libavutil/opt.c:366`): decode even-length hex string.
    fn decode_hex(s: &str) -> Result<Vec<u8>> {
        let bytes = s.as_bytes();
        if bytes.len() % 2 != 0 {
            return Err(Error::InvalidArgument(
                "jpegapp: sidecar hex string must have even length".into(),
            ));
        }
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.as_chunks::<2>().0 {
            let hi = Self::hex_nibble(chunk[0]).ok_or_else(|| {
                Error::InvalidArgument("jpegapp: invalid hex digit in sidecar".into())
            })?;
            let lo = Self::hex_nibble(chunk[1]).ok_or_else(|| {
                Error::InvalidArgument("jpegapp: invalid hex digit in sidecar".into())
            })?;
            out.push((hi << 4) | lo);
        }
        Ok(out)
    }

    /// `jpeg_app_segment_len` (`jpegapp.c:69`).
    fn app_segment_len(data: &[u8]) -> Result<usize> {
        if data.len() < 4 || data[0] != 0xFF || data[1] < APP0 || data[1] > APP15 {
            return Err(Error::InvalidData("invalid JPEG APP segment".into()));
        }
        let len = u16::from_be_bytes([data[2], data[3]]) as usize;
        if len < 2 || len > data.len() - 2 {
            return Err(Error::InvalidData("truncated JPEG APP segment".into()));
        }
        Ok(2 + len)
    }

    /// `jpegapp_validate_payload` (`jpegapp.c:81`).
    fn validate_payload(data: &[u8]) -> Result<()> {
        let mut pos = 0usize;
        while pos < data.len() {
            let n = Self::app_segment_len(&data[pos..])?;
            pos += n;
        }
        Ok(())
    }

    /// `jpegapp_read_record` (`jpegapp.c:108`): advances past the u32be length
    /// and validates the payload bytes without consuming the payload yet.
    fn read_record(&mut self) -> Result<usize> {
        let left = self.sidecar.len().saturating_sub(self.pos);
        if left == 0 {
            return Err(Error::InvalidData(format!(
                "jpegapp: no sidecar record for packet {}",
                self.packet_index
            )));
        }
        if left < 4 {
            return Err(Error::InvalidData(
                "jpegapp: truncated length prefix".into(),
            ));
        }
        let n = u32::from_be_bytes([
            self.sidecar[self.pos],
            self.sidecar[self.pos + 1],
            self.sidecar[self.pos + 2],
            self.sidecar[self.pos + 3],
        ]) as usize;
        self.pos += 4;
        if n > JPEGAPP_MAX_RECORD {
            return Err(Error::InvalidData(format!(
                "jpegapp: record length {n} too large"
            )));
        }
        if n > 0 {
            let rem = self.sidecar.len().saturating_sub(self.pos);
            if n > rem {
                return Err(Error::InvalidData(
                    "jpegapp: truncated record payload".into(),
                ));
            }
            Self::validate_payload(&self.sidecar[self.pos..self.pos + n])?;
        }
        Ok(n)
    }
}

impl BsfImpl for JpegAppBsf {
    fn name(&self) -> &'static str {
        "jpegapp"
    }

    fn codec_ids(&self) -> Option<&'static [CodecId]> {
        Some(&JPEGAPP_CODECS)
    }

    fn default_option(&self) -> Option<&'static str> {
        Some("sidecar")
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "sidecar" => {
                self.sidecar = Self::decode_hex(value)?;
                Ok(())
            }
            other => Err(Error::InvalidArgument(format!(
                "jpegapp bsf: unknown option '{other}'"
            ))),
        }
    }

    fn set_option_bin(&mut self, key: &str, data: &[u8]) -> Result<()> {
        match key {
            "sidecar" => {
                self.sidecar = data.to_vec();
                Ok(())
            }
            other => Err(Error::InvalidArgument(format!(
                "jpegapp bsf: unknown binary option '{other}'"
            ))),
        }
    }

    fn init(
        &mut self,
        _par_in: &CodecParameters,
        _par_out: &mut CodecParameters,
        _tb_in: Rational,
        _tb_out: &mut Rational,
    ) -> Result<()> {
        if self.sidecar.is_empty() {
            return Err(Error::InvalidArgument(
                "jpegapp: Option sidecar is required".into(),
            ));
        }
        self.pos = 0;
        self.read_error = None;
        self.packet_index = 0;
        Ok(())
    }

    fn filter(&mut self, io: &mut BsfIo<'_>) -> Result<Packet> {
        let mut pkt = io.get_packet()?;

        let rec_size = if let Some(msg) = &self.read_error {
            self.packet_index += 1;
            return Err(Error::InvalidData(msg.clone()));
        } else {
            let res = self.read_record();
            self.packet_index += 1;
            match res {
                Ok(n) => n,
                Err(e) => {
                    self.read_error = Some(e.to_string());
                    return Err(e);
                }
            }
        };

        let in_data = pkt.as_slice();
        if in_data.len() < 2 || u16::from_be_bytes([in_data[0], in_data[1]]) != 0xFFD8 {
            return Err(Error::InvalidData(
                "jpegapp: packet is not JPEG (missing SOI)".into(),
            ));
        }

        let rec_payload = &self.sidecar[self.pos..self.pos + rec_size];
        let mut src_off = 2usize;
        if rec_size >= 2
            && rec_payload[0] == 0xFF
            && rec_payload[1] == APP0
            && in_data.len() >= 4
            && in_data[2] == 0xFF
            && in_data[3] == APP0
        {
            let skip = Self::app_segment_len(&in_data[2..])?;
            src_off = 2 + skip;
        }

        if rec_size == 0 {
            return Ok(pkt);
        }

        let tail_len = in_data.len() - src_off;
        let dst_size = 2usize
            .checked_add(rec_size)
            .and_then(|v| v.checked_add(tail_len))
            .ok_or(Error::OutOfRange)?;
        if dst_size > i32::MAX as usize {
            return Err(Error::OutOfRange);
        }

        let mut out_buf = Vec::with_capacity(dst_size);
        out_buf.extend_from_slice(&in_data[..2]);
        out_buf.extend_from_slice(rec_payload);
        out_buf.extend_from_slice(&in_data[src_off..]);
        self.pos += rec_size;

        pkt.data = Arc::from(out_buf);
        Ok(pkt)
    }
}
