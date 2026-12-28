//! Trim bitstream filter — port of `FFmpeg/libavcodec/bsf/trim.c` (FFmpeg 9.1).
//!
//! Trims a packet stream by PTS, DTS, packet index, or millisecond bounds, with
//! optional relative anchors, sub-packet trimming (via `AV_PKT_DATA_SKIP_SAMPLES`
//! for audio or timestamp/duration shifting for non-audio), and video keyframe
//! preroll tagged with [`PacketFlags::DISCARD`].

use std::collections::VecDeque;

use crate::{
    codec::{
        packet::{NOPTS, Packet, PacketFlags, PacketSideDataType},
        params::{CodecId, CodecParameters, MediaType},
    },
    fferror::{Error, Result},
    util::{mathematics::rescale_q, rational::Rational},
};

use super::{BsfImpl, BsfIo, get_audio_frame_duration2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrimType {
    Pts,
    Dts,
    PktIndex,
    MsecPt,
    MsecDt,
    DurTs,
    DurTMsec,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrimAxis {
    Pts,
    Dts,
    Index,
    OutIndex,
}

impl TrimType {
    fn info(self) -> (TrimAxis, bool, bool) {
        match self {
            TrimType::Pts => (TrimAxis::Pts, false, false),
            TrimType::Dts => (TrimAxis::Dts, false, false),
            TrimType::PktIndex => (TrimAxis::Index, false, false),
            TrimType::MsecPt => (TrimAxis::Pts, true, false),
            TrimType::MsecDt => (TrimAxis::Dts, true, false),
            TrimType::DurTs => (TrimAxis::Pts, false, true),
            TrimType::DurTMsec => (TrimAxis::Pts, true, true),
        }
    }

    fn parse_start(s: &str) -> Result<Self> {
        match s.trim() {
            "pts" | "0" => Ok(TrimType::Pts),
            "dts" | "1" => Ok(TrimType::Dts),
            "pkt_index" | "2" => Ok(TrimType::PktIndex),
            "msec_pt" | "3" => Ok(TrimType::MsecPt),
            "msec_dt" | "4" => Ok(TrimType::MsecDt),
            other => Err(Error::InvalidArgument(format!(
                "trim: invalid start_type '{other}'"
            ))),
        }
    }

    fn parse_end(s: &str) -> Result<Self> {
        match s.trim() {
            "pts" | "0" => Ok(TrimType::Pts),
            "dts" | "1" => Ok(TrimType::Dts),
            "pkt_index" | "2" => Ok(TrimType::PktIndex),
            "msec_pt" | "3" => Ok(TrimType::MsecPt),
            "msec_dt" | "4" => Ok(TrimType::MsecDt),
            "dur_ts" | "5" => Ok(TrimType::DurTs),
            "dur_t_msec" | "6" => Ok(TrimType::DurTMsec),
            other => Err(Error::InvalidArgument(format!(
                "trim: invalid end_type '{other}'"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TrimBound {
    active: bool,
    axis: TrimAxis,
    relative: bool,
    offset: i64,
    value: i64,
    pending: bool,
}

impl Default for TrimBound {
    fn default() -> Self {
        Self {
            active: false,
            axis: TrimAxis::Pts,
            relative: false,
            offset: 0,
            value: 0,
            pending: false,
        }
    }
}

impl TrimBound {
    fn init(
        &mut self,
        active: bool,
        mut value: i64,
        ty: TrimType,
        rel: bool,
        tb_in: Rational,
        name: &str,
    ) -> Result<()> {
        self.active = active;
        if !active {
            return Ok(());
        }
        let (axis, msec, ty_rel) = ty.info();
        self.axis = axis;
        self.relative = rel || ty_rel;

        if ty_rel && value < 0 {
            return Err(Error::InvalidArgument(format!(
                "trim: {name} duration must not be negative"
            )));
        }
        if msec {
            let ts = rescale_q(value, Rational::new(1, 1000), tb_in);
            if ts == i64::MIN {
                return Err(Error::OutOfRange);
            }
            value = ts;
        }
        self.offset = value;
        Ok(())
    }

    fn reset(&mut self) {
        self.value = self.offset;
        self.pending = self.relative;
    }

    fn resolve(&mut self, reference: i64) -> Result<()> {
        self.value = self.value.checked_add(reference).ok_or(Error::OutOfRange)?;
        self.pending = false;
        Ok(())
    }
}

pub struct TrimBsf {
    start: i64,
    end: i64,
    start_type: TrimType,
    end_type: TrimType,
    start_rel: bool,
    end_rel: bool,
    trim_packets: bool,
    preroll: bool,
    preroll_size: usize,

    start_bound: TrimBound,
    end_bound: TrimBound,
    audio: bool,
    pkt_idx: i64,
    out_idx: i64,
    skip_carry: i64,
    skip_reason: u8,

    preroll_enabled: bool,
    preroll_fifo: VecDeque<Packet>,
    pending: Option<Packet>,
    preroll_full: bool,

    nb_exported: i64,
    last_pts: i64,
    last_dts: i64,
    last_key: bool,
}

impl Default for TrimBsf {
    fn default() -> Self {
        Self {
            start: i64::MIN,
            end: i64::MAX,
            start_type: TrimType::Pts,
            end_type: TrimType::Pts,
            start_rel: false,
            end_rel: false,
            trim_packets: true,
            preroll: false,
            preroll_size: 300,

            start_bound: TrimBound::default(),
            end_bound: TrimBound::default(),
            audio: false,
            pkt_idx: 0,
            out_idx: 0,
            skip_carry: 0,
            skip_reason: 0,

            preroll_enabled: false,
            preroll_fifo: VecDeque::new(),
            pending: None,
            preroll_full: false,

            nb_exported: 0,
            last_pts: NOPTS,
            last_dts: NOPTS,
            last_key: false,
        }
    }
}

impl TrimBsf {
    pub fn new() -> Self {
        Self::default()
    }

    fn parse_bool(s: &str) -> Result<bool> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "y" | "yes" | "on" | "enable" => Ok(true),
            "0" | "false" | "n" | "no" | "off" | "disable" => Ok(false),
            other => Err(Error::InvalidArgument(format!(
                "trim: invalid boolean '{other}'"
            ))),
        }
    }

    fn packet_axis(&self, pkt: &Packet, axis: TrimAxis) -> i64 {
        match axis {
            TrimAxis::Pts => pkt.pts,
            TrimAxis::Dts => pkt.dts,
            TrimAxis::OutIndex => self.out_idx,
            TrimAxis::Index => self.pkt_idx,
        }
    }

    fn monotonic_axis(axis: TrimAxis) -> TrimAxis {
        if axis == TrimAxis::Pts {
            TrimAxis::Dts
        } else {
            axis
        }
    }

    fn axis_is_time(axis: TrimAxis) -> bool {
        matches!(axis, TrimAxis::Pts | TrimAxis::Dts)
    }

    fn convert_checked(value: i64, from: Rational, to: Rational) -> Result<i64> {
        let converted = rescale_q(value, from, to);
        if converted < 0 {
            return Err(Error::OutOfRange);
        }
        Ok(converted)
    }

    fn time_base_to_samples(par: &CodecParameters, tb_in: Rational, value: i64) -> Result<i64> {
        Self::convert_checked(value, tb_in, Rational::new(1, par.sample_rate))
    }

    fn samples_to_time_base(par: &CodecParameters, tb_in: Rational, value: i64) -> Result<i64> {
        Self::convert_checked(value, Rational::new(1, par.sample_rate), tb_in)
    }

    fn packet_samples(par: &CodecParameters, pkt: &Packet) -> i64 {
        get_audio_frame_duration2(par, pkt.size()).max(0) as i64
    }

    fn packet_skip_consumed(par: &CodecParameters, tb_in: Rational, pkt: &Packet) -> i64 {
        let nb_samples = Self::packet_samples(par, pkt);
        if nb_samples > 0 {
            return nb_samples;
        }
        rescale_q(pkt.duration, tb_in, Rational::new(1, par.sample_rate)).max(0)
    }

    fn packet_span(
        &self,
        par: &CodecParameters,
        tb_in: Rational,
        pkt: &Packet,
        axis: TrimAxis,
    ) -> Result<i64> {
        if !Self::axis_is_time(axis) {
            return Ok(0);
        }
        if self.audio {
            let span = Self::packet_samples(par, pkt);
            return Self::samples_to_time_base(par, tb_in, span);
        }
        Ok(pkt.duration.max(0))
    }

    fn trim_head(&mut self, par: &CodecParameters, tb_in: Rational, pkt: &Packet) -> Result<i64> {
        if !self.start_bound.active {
            return Ok(0);
        }
        let v = self.packet_axis(pkt, self.start_bound.axis);
        if v == NOPTS {
            return Err(Error::Again);
        }
        if self.start_bound.pending {
            self.start_bound.resolve(v)?;
        }
        if v >= self.start_bound.value {
            return Ok(0);
        }
        let span = self.packet_span(par, tb_in, pkt, self.start_bound.axis)?;
        if !self.trim_packets || v.saturating_add(span) <= self.start_bound.value {
            return Err(Error::Again);
        }
        Ok(self.start_bound.value - v)
    }

    fn trim_tail(
        &mut self,
        par: &CodecParameters,
        tb_in: Rational,
        pkt: &Packet,
        head: i64,
    ) -> Result<i64> {
        if !self.end_bound.active {
            return Ok(0);
        }
        if self.end_bound.pending {
            let mut reference = self.packet_axis(pkt, self.end_bound.axis);
            if reference == NOPTS {
                return Err(Error::Again);
            }
            if Self::axis_is_time(self.end_bound.axis) {
                reference = reference.checked_add(head).ok_or(Error::OutOfRange)?;
            }
            self.end_bound.resolve(reference)?;
        }
        let mono_v = self.packet_axis(pkt, Self::monotonic_axis(self.end_bound.axis));
        if mono_v != NOPTS && mono_v >= self.end_bound.value {
            return Err(Error::Eof);
        }
        let v = self.packet_axis(pkt, self.end_bound.axis);
        if v == NOPTS || v >= self.end_bound.value {
            return Err(Error::Again);
        }
        if self.trim_packets {
            let span = self.packet_span(par, tb_in, pkt, self.end_bound.axis)?;
            let past = v.saturating_add(span);
            if past > self.end_bound.value {
                return Ok(past - self.end_bound.value);
            }
        }
        Ok(0)
    }

    fn drop_audio_carry(
        &mut self,
        par: &CodecParameters,
        tb_in: Rational,
        pkt: &Packet,
        head: i64,
        head_reason: u8,
    ) -> Result<()> {
        if head > 0 {
            let consumed = Self::packet_skip_consumed(par, tb_in, pkt);
            if consumed <= 0 {
                return Err(Error::InvalidArgument(format!(
                    "trim: cannot carry a {head} sample skip past a dropped packet of unknown sample count"
                )));
            }
            self.skip_carry = (head - consumed).max(0);
            self.skip_reason = if self.skip_carry != 0 { head_reason } else { 0 };
        }
        Err(Error::Again)
    }

    fn trim_audio(
        &mut self,
        par: &CodecParameters,
        tb_in: Rational,
        pkt: &mut Packet,
        head_tb: i64,
        keep: bool,
    ) -> Result<()> {
        let nb_samples = Self::packet_samples(par, pkt);
        let mut head = Self::time_base_to_samples(par, tb_in, head_tb)?;
        let mut trimming = head != 0;
        let mut head_reason = 0u8;
        let mut tail_reason = 0u8;

        let mut input_head = self.skip_carry;
        let mut input_reason = self.skip_reason;

        // Read existing AV_PKT_DATA_SKIP_SAMPLES (or fallback to pkt.skip_samples).
        let (side_head, side_tail, side_hr, side_tr) =
            if let Some(side) = pkt.get_side_data(PacketSideDataType::SkipSamples) {
                if side.len() >= 8 {
                    let sh = u32::from_le_bytes([side[0], side[1], side[2], side[3]]) as i64;
                    let st = u32::from_le_bytes([side[4], side[5], side[6], side[7]]) as i64;
                    let hr = if side.len() >= 10 { side[8] } else { 0 };
                    let tr = if side.len() >= 10 { side[9] } else { 0 };
                    (Some(sh), Some(st), hr, tr)
                } else {
                    (None, None, 0, 0)
                }
            } else if pkt.skip_samples != 0 || pkt.discard_padding != 0 {
                (
                    Some(pkt.skip_samples as i64),
                    Some(pkt.discard_padding as i64),
                    0,
                    0,
                )
            } else {
                (None, None, 0, 0)
            };

        if let Some(sh) = side_head
            && sh != 0
        {
            input_head = sh;
            input_reason = side_hr;
        }

        if input_head >= head {
            head = input_head;
            head_reason = input_reason;
        }

        if !keep || (trimming && nb_samples > 0 && head >= nb_samples) {
            return self.drop_audio_carry(par, tb_in, pkt, head, head_reason);
        }

        let anchor = Self::samples_to_time_base(par, tb_in, head)?;
        let tail_tb = match self.trim_tail(par, tb_in, pkt, anchor) {
            Ok(t) => t,
            Err(Error::Again) => {
                return self.drop_audio_carry(par, tb_in, pkt, head, head_reason);
            }
            Err(e) => return Err(e),
        };

        trimming |= tail_tb != 0;
        let mut tail = Self::time_base_to_samples(par, tb_in, tail_tb)?;
        if let Some(st) = side_tail
            && st >= tail
        {
            tail = st;
            tail_reason = side_tr;
        }

        if trimming && nb_samples > 0 && head >= nb_samples - tail {
            return self.drop_audio_carry(par, tb_in, pkt, head, head_reason);
        }

        self.skip_carry = 0;
        self.skip_reason = 0;

        if head == 0 && tail == 0 {
            return Ok(());
        }
        if head > u32::MAX as i64 || tail > u32::MAX as i64 {
            return Err(Error::OutOfRange);
        }

        let mut sd = [0u8; 10];
        sd[0..4].copy_from_slice(&(head as u32).to_le_bytes());
        sd[4..8].copy_from_slice(&(tail as u32).to_le_bytes());
        sd[8] = head_reason;
        sd[9] = tail_reason;
        pkt.set_side_data(PacketSideDataType::SkipSamples, sd.to_vec());
        Ok(())
    }

    fn trim_shift(
        &mut self,
        par: &CodecParameters,
        tb_in: Rational,
        pkt: &mut Packet,
        head: i64,
    ) -> Result<()> {
        let tail = self.trim_tail(par, tb_in, pkt, head)?;
        if head == 0 && tail == 0 {
            return Ok(());
        }
        if head >= pkt.duration - tail {
            return Err(Error::Again);
        }
        if pkt.pts != NOPTS {
            pkt.pts = pkt.pts.checked_add(head).ok_or(Error::OutOfRange)?;
        }
        if pkt.dts != NOPTS {
            pkt.dts = pkt.dts.checked_add(head).ok_or(Error::OutOfRange)?;
        }
        pkt.duration -= head + tail;
        Ok(())
    }

    fn preroll_export(&mut self) -> Packet {
        if let Some(mut held) = self.preroll_fifo.pop_front() {
            held.flags = held.flags.union(PacketFlags::DISCARD);
            return held;
        }
        self.pending.take().expect("pending must be present")
    }

    fn preroll_hold(&mut self, pkt: Packet) -> Result<()> {
        if self.preroll_full {
            return Err(Error::Again);
        }
        if self.preroll_fifo.len() >= self.preroll_size {
            self.preroll_fifo.clear();
            self.preroll_full = true;
            return Err(Error::Again);
        }
        self.preroll_fifo.push_back(pkt);
        Err(Error::Again)
    }

    fn packet_exported(&mut self, pkt: &Packet) {
        self.last_pts = pkt.pts;
        self.last_dts = pkt.dts;
        self.last_key = pkt.flags.contains(PacketFlags::KEY);
        self.nb_exported += 1;
    }

    fn reset(&mut self) {
        self.start_bound.reset();
        self.end_bound.reset();
        self.pkt_idx = 0;
        self.out_idx = 0;
        self.nb_exported = 0;
        self.skip_carry = 0;
        self.skip_reason = 0;
        self.preroll_fifo.clear();
        self.pending = None;
        self.preroll_full = false;
    }
}

impl BsfImpl for TrimBsf {
    fn name(&self) -> &'static str {
        "trim"
    }

    fn codec_ids(&self) -> Option<&'static [CodecId]> {
        None
    }

    fn default_option(&self) -> Option<&'static str> {
        Some("start")
    }

    fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "start" => {
                self.start = value.trim().parse().map_err(|_| {
                    Error::InvalidArgument(format!("trim: invalid start '{value}'"))
                })?;
                Ok(())
            }
            "start_type" => {
                self.start_type = TrimType::parse_start(value)?;
                Ok(())
            }
            "start_rel" => {
                self.start_rel = Self::parse_bool(value)?;
                Ok(())
            }
            "end" => {
                self.end = value
                    .trim()
                    .parse()
                    .map_err(|_| Error::InvalidArgument(format!("trim: invalid end '{value}'")))?;
                Ok(())
            }
            "end_type" => {
                self.end_type = TrimType::parse_end(value)?;
                Ok(())
            }
            "end_rel" => {
                self.end_rel = Self::parse_bool(value)?;
                Ok(())
            }
            "trim_packets" => {
                self.trim_packets = Self::parse_bool(value)?;
                Ok(())
            }
            "preroll" => {
                self.preroll = Self::parse_bool(value)?;
                Ok(())
            }
            "preroll_size" => {
                let n: i64 = value.trim().parse().map_err(|_| {
                    Error::InvalidArgument(format!("trim: invalid preroll_size '{value}'"))
                })?;
                if n < 1 || n > i32::MAX as i64 {
                    return Err(Error::InvalidArgument(
                        "trim: preroll_size must be in 1..=INT_MAX".into(),
                    ));
                }
                self.preroll_size = n as usize;
                Ok(())
            }
            other => Err(Error::InvalidArgument(format!(
                "trim bsf: unknown option '{other}'"
            ))),
        }
    }

    fn init(
        &mut self,
        par_in: &CodecParameters,
        _par_out: &mut CodecParameters,
        tb_in: Rational,
        _tb_out: &mut Rational,
    ) -> Result<()> {
        if self.start == i64::MIN && self.end == i64::MAX {
            return Err(Error::InvalidArgument(
                "trim: At least one of start or end must be set".into(),
            ));
        }

        self.start_bound.init(
            self.start != i64::MIN,
            self.start,
            self.start_type,
            self.start_rel,
            tb_in,
            "start",
        )?;
        self.end_bound.init(
            self.end != i64::MAX,
            self.end,
            self.end_type,
            self.end_rel,
            tb_in,
            "end",
        )?;

        if self.end_bound.axis == TrimAxis::Index && self.end_bound.relative {
            self.end_bound.axis = TrimAxis::OutIndex;
        }

        self.audio = false;
        if self.trim_packets && par_in.codec_type == MediaType::Audio {
            if par_in.sample_rate <= 0 || tb_in.num <= 0 || tb_in.den <= 0 {
                return Err(Error::InvalidArgument(
                    "trim: audio trimming requires a positive sample_rate and time_base".into(),
                ));
            }
            self.audio = true;
        }

        self.preroll_enabled =
            self.preroll && self.start_bound.active && par_in.codec_type == MediaType::Video;

        self.reset();
        Ok(())
    }

    fn filter(&mut self, io: &mut BsfIo<'_>) -> Result<Packet> {
        if self.pending.is_some() {
            let pkt = self.preroll_export();
            self.packet_exported(&pkt);
            return Ok(pkt);
        }

        let mut pkt = io.get_packet()?;
        let par_in = io.par_in;
        let tb_in = io.time_base_in;

        if self.preroll_enabled && pkt.flags.contains(PacketFlags::KEY) {
            self.preroll_fifo.clear();
            self.preroll_full = false;
        }

        let head_res = self.trim_head(par_in, tb_in, &pkt);
        let verdict = match head_res {
            Ok(head) => {
                if self.audio {
                    self.trim_audio(par_in, tb_in, &mut pkt, head, true)
                } else {
                    self.trim_shift(par_in, tb_in, &mut pkt, head)
                }
            }
            Err(Error::Again) => {
                if self.audio {
                    self.trim_audio(par_in, tb_in, &mut pkt, 0, false)
                } else if self.preroll_enabled {
                    self.preroll_hold(pkt.clone())
                } else {
                    Err(Error::Again)
                }
            }
            Err(e) => Err(e),
        };

        self.pkt_idx += 1;
        verdict?;

        self.out_idx += 1;
        let out_pkt = if self.preroll_enabled && !self.preroll_fifo.is_empty() {
            self.pending = Some(pkt);
            self.preroll_export()
        } else {
            pkt
        };

        self.packet_exported(&out_pkt);
        Ok(out_pkt)
    }

    fn flush(&mut self) {
        self.reset();
    }
}
