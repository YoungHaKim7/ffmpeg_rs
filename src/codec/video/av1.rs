//! AV1 video decoder — port of `FFmpeg/libavcodec/{av1_parse.c, cbs_av1.c,
//! av1dec.c, libdav1d.c}`.
//!
//! Combines:
//! - Pure-Rust OBU framing, Sequence Header, Frame Header, Global Motion,
//!   Metadata, and Tile Group parsing in [`obu`] (`cbs_av1` / `av1dec.c`).
//! - Runtime `dlopen`/`dlsym` FFI bindings to `libdav1d` (API v7) in
//!   [`dav1d_ffi`] (`libdav1d.c`) for bit-exact decoding across all AV1
//!   profiles (0/1/2), 8-bit & 10-bit pixel formats (`gray`, `yuv420p*`,
//!   `yuv422p*`, `yuv444p*`, `gbrp`), superres, CDEF, loop restoration,
//!   tiles, altref/`show_existing_frame`, and film grain synthesis.

pub mod dav1d_ffi;
pub mod obu;

use std::collections::VecDeque;

use crate::{
    codec::{packet::Packet, params::CodecParameters, traits::Decoder},
    fferror::{Error, Result},
    util::frame::Frame,
};

use self::{
    dav1d_ffi::Dav1dSession,
    obu::{Av1BitstreamState, Av1FrameHeader, Av1ParsedObu, Av1SequenceHeader},
};

/// AV1 video decoder implementing the standard [`Decoder`] send/receive API.
pub struct Av1Decoder {
    bs: Av1BitstreamState,
    session: Option<Dav1dSession>,
    queue: VecDeque<Frame>,
    draining: bool,
    apply_grain: bool,
    threads: i32,
    max_frame_delay: i32,
    last_obus: Vec<Av1ParsedObu>,
}

impl Default for Av1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Av1Decoder {
    /// Construct an AV1 decoder with FFmpeg's default `libdav1d` settings
    /// (single-frame low-delay sync compatible with single-threaded transcode
    /// loops, film grain applied).
    pub fn new() -> Self {
        Self {
            bs: Av1BitstreamState::new(),
            session: None,
            queue: VecDeque::new(),
            draining: false,
            apply_grain: true,
            threads: 1,
            max_frame_delay: 1,
            last_obus: Vec::new(),
        }
    }

    /// Most recently parsed AV1 Sequence Header (from pure-Rust `cbs_av1`).
    pub fn sequence_header(&self) -> Option<&Av1SequenceHeader> {
        self.bs.sequence_header.as_ref()
    }

    /// Most recently parsed AV1 Frame Header (from pure-Rust `cbs_av1`).
    pub fn last_frame_header(&self) -> Option<&Av1FrameHeader> {
        self.bs.last_frame_header.as_ref()
    }

    /// OBUs parsed from the most recent input packet.
    pub fn last_parsed_obus(&self) -> &[Av1ParsedObu] {
        &self.last_obus
    }

    /// Flush decoder state and queued frames.
    pub fn flush(&mut self) {
        self.queue.clear();
        self.draining = false;
        self.last_obus.clear();
        if let Some(ref mut sess) = self.session {
            sess.flush();
        }
    }

    fn ensure_session(&mut self) -> Result<&mut Dav1dSession> {
        if self.session.is_none() {
            self.session = Some(Dav1dSession::open(
                self.threads,
                self.max_frame_delay,
                self.apply_grain,
            )?);
        }
        Ok(self.session.as_mut().expect("initialized above"))
    }
}

impl Decoder for Av1Decoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        self.bs.reset();
        self.queue.clear();
        self.draining = false;
        self.last_obus.clear();

        if !params.extradata.is_empty() {
            let _ = self.bs.parse_av1c_extradata(&params.extradata);
        }
        self.session = Some(Dav1dSession::open(
            self.threads,
            self.max_frame_delay,
            self.apply_grain,
        )?);
        Ok(())
    }

    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        if self.draining {
            return Err(Error::Eof);
        }
        match pkt {
            None => {
                self.draining = true;
                if let Some(ref mut sess) = self.session {
                    let mut drained = Vec::new();
                    sess.drain(&mut drained)?;
                    self.queue.extend(drained);
                }
                Ok(())
            }
            Some(p) => {
                if p.data.is_empty() {
                    return Ok(());
                }
                // Pure-Rust OBU / SequenceHeader / FrameHeader / GlobalMotion parse.
                self.last_obus = self.bs.parse_packet(&p.data)?;

                let mut frames = Vec::new();
                let sess = self.ensure_session()?;
                sess.send_packet(&p.data, p.pts, p.duration, &mut frames)?;
                self.queue.extend(frames);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.draining {
            return Err(Error::Eof);
        }
        Err(Error::Again)
    }
}
