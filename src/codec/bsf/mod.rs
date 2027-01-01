//! Bitstream filters — port of `FFmpeg/libavcodec/bsf.c`, `bsf.h`,
//! `bsfgraph.c` (FFmpeg 9.1), and the built-in filters:
//!
//! | FFmpeg | here | notes |
//! |---|---|---|
//! | `bsf.c` (`AVBSFContext`, `AVBSFList`) | [`BsfContext`], [`BsfList`] | `send_packet`/`receive_packet`, list parsing |
//! | `bsfgraph.c` (`AVBitStreamFilterGraph`) | [`graph::BsfGraph`] | FFmpeg 9.1 graph API (`source` → filters → `sink`) |
//! | `bsf/null.c` | [`null::NullBsf`] | pass-through |
//! | `bsf/trim.c` | [`trim::TrimBsf`] | PTS/DTS/index/msec bounds, audio skip-samples, video preroll |
//! | `bsf/side_data.c` | [`side_data::SideDataBsf`] | `remove` & `select` by `FF_PACKET_SIDE_DATA_HANDLES` |
//! | `bsf/jpegapp.c` | [`jpegapp::JpegAppBsf`] | MJPEG sidecar APP0..APP15 injection/replacement |

pub mod graph;
pub mod jpegapp;
pub mod null;
pub mod side_data;
pub mod trim;
pub mod vp9_superframe_split;

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters},
    },
    fferror::{Error, Result},
    util::rational::Rational,
};

pub use graph::{BsfGraph, BsfNodeId, sink_flags, source_flags};

/// Static metadata for a registered bitstream filter (`AVBitStreamFilter`).
#[derive(Debug, Clone, Copy)]
pub struct BsfDescriptor {
    pub name: &'static str,
    /// Supported codecs (`None` means any codec).
    pub codec_ids: Option<&'static [CodecId]>,
}

static JPEGAPP_IDS: [CodecId; 1] = [CodecId::Mjpeg];
static VP9_SPLIT_IDS: [CodecId; 1] = [CodecId::Vp9];

/// All built-in bitstream filter descriptors (`av_bsf_iterate`).
pub const BSF_DESCRIPTORS: &[BsfDescriptor] = &[
    BsfDescriptor {
        name: "null",
        codec_ids: None,
    },
    BsfDescriptor {
        name: "trim",
        codec_ids: None,
    },
    BsfDescriptor {
        name: "side_data",
        codec_ids: None,
    },
    BsfDescriptor {
        name: "jpegapp",
        codec_ids: Some(&JPEGAPP_IDS),
    },
    BsfDescriptor {
        name: "vp9_superframe_split",
        codec_ids: Some(&VP9_SPLIT_IDS),
    },
];

/// `av_bsf_get_by_name`.
pub fn bsf_get_by_name(name: &str) -> Option<&'static BsfDescriptor> {
    BSF_DESCRIPTORS.iter().find(|d| d.name == name)
}

/// Names of all registered bitstream filters.
pub fn bsf_list_names() -> Vec<&'static str> {
    BSF_DESCRIPTORS.iter().map(|d| d.name).collect()
}

/// Input packet retrieval handle passed into [`BsfImpl::filter`], mirroring
/// `ff_bsf_get_packet_ref(ctx, pkt)` without self-borrowing `BsfContext`.
pub struct BsfIo<'a> {
    pub par_in: &'a CodecParameters,
    pub time_base_in: Rational,
    buffer_pkt: &'a mut Option<Packet>,
    eof: bool,
}

impl BsfIo<'_> {
    /// `ff_bsf_get_packet_ref`: consume the pending input packet, returning
    /// `Err(Error::Eof)` at EOF or `Err(Error::Again)` when empty.
    pub fn get_packet(&mut self) -> Result<Packet> {
        if self.eof {
            return Err(Error::Eof);
        }
        self.buffer_pkt.take().ok_or(Error::Again)
    }
}

/// Internal bitstream filter implementation (`FFBitStreamFilter`).
pub trait BsfImpl: Send {
    fn name(&self) -> &'static str;
    fn codec_ids(&self) -> Option<&'static [CodecId]>;

    /// First option name for shorthand parsing (`bsf=value` without `key=`).
    fn default_option(&self) -> Option<&'static str> {
        None
    }

    fn set_option(&mut self, key: &str, _value: &str) -> Result<()> {
        Err(Error::InvalidArgument(format!(
            "bitstream filter '{}' has no option '{key}'",
            self.name()
        )))
    }

    /// Binary option setter (`av_opt_set_bin`), e.g. `jpegapp`'s `sidecar`.
    fn set_option_bin(&mut self, key: &str, _data: &[u8]) -> Result<()> {
        Err(Error::InvalidArgument(format!(
            "bitstream filter '{}' has no binary option '{key}'",
            self.name()
        )))
    }

    fn init(
        &mut self,
        _par_in: &CodecParameters,
        _par_out: &mut CodecParameters,
        _tb_in: Rational,
        _tb_out: &mut Rational,
    ) -> Result<()> {
        Ok(())
    }

    fn filter(&mut self, io: &mut BsfIo<'_>) -> Result<Packet>;

    fn flush(&mut self) {}
}

/// `AVBSFContext` (`bsf.h:67` / `bsf.c:36`).
pub struct BsfContext {
    pub par_in: CodecParameters,
    pub par_out: CodecParameters,
    pub time_base_in: Rational,
    pub time_base_out: Rational,
    buffer_pkt: Option<Packet>,
    eof: bool,
    initialized: bool,
    inner: Box<dyn BsfImpl>,
}

impl BsfContext {
    /// `av_bsf_alloc`: construct a bitstream filter context by name.
    pub fn alloc(name: &str) -> Result<Self> {
        let inner: Box<dyn BsfImpl> = match name {
            "null" => Box::new(null::NullBsf::new()),
            "trim" => Box::new(trim::TrimBsf::new()),
            "side_data" => Box::new(side_data::SideDataBsf::new()),
            "jpegapp" => Box::new(jpegapp::JpegAppBsf::new()),
            "vp9_superframe_split" => Box::new(vp9_superframe_split::Vp9SuperframeSplitBsf::new()),
            other => {
                return Err(Error::NotFound(format!("bitstream filter '{other}'")));
            }
        };
        Ok(Self::from_impl(inner))
    }

    fn from_impl(inner: Box<dyn BsfImpl>) -> Self {
        Self {
            par_in: CodecParameters::default(),
            par_out: CodecParameters::default(),
            time_base_in: Rational::UNKNOWN,
            time_base_out: Rational::UNKNOWN,
            buffer_pkt: None,
            eof: false,
            initialized: false,
            inner,
        }
    }

    /// Filter name (`ctx->filter->name`).
    pub fn name(&self) -> &'static str {
        self.inner.name()
    }

    /// Set a single filter option (`av_opt_set`).
    pub fn set_option(&mut self, key: &str, value: &str) -> Result<()> {
        self.inner.set_option(key, value)
    }

    /// Set a binary filter option (`av_opt_set_bin`), e.g. `jpegapp` `sidecar`.
    pub fn set_option_bin(&mut self, key: &str, data: &[u8]) -> Result<()> {
        self.inner.set_option_bin(key, data)
    }

    /// Parse FFmpeg's `:`-separated `k=v` option string (with optional
    /// first-option shorthand matching `bsf_list_append_internal` in `bsf.c:455`).
    pub fn set_options_from_str(&mut self, opts: &str) -> Result<()> {
        if opts.trim().is_empty() {
            return Ok(());
        }
        for (idx, part) in split_unescaped(opts, ':').into_iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            if let Some((k, v)) = part.split_once('=') {
                self.inner.set_option(k.trim(), v.trim())?;
            } else if idx == 0 {
                let Some(def_opt) = self.inner.default_option() else {
                    return Err(Error::InvalidArgument(format!(
                        "bitstream filter '{}' takes no shorthand option '{part}'",
                        self.inner.name()
                    )));
                };
                self.inner.set_option(def_opt, part.trim())?;
            } else {
                return Err(Error::InvalidArgument(format!(
                    "bitstream filter '{}': expected key=value in '{part}'",
                    self.inner.name()
                )));
            }
        }
        Ok(())
    }

    /// `av_bsf_init`: validate codec id, copy input parameters & timebase to
    /// outputs, and call the filter's `init`.
    pub fn init(&mut self) -> Result<()> {
        if let Some(ids) = self.inner.codec_ids()
            && !ids.contains(&self.par_in.codec_id)
        {
            return Err(Error::InvalidArgument(format!(
                "Codec '{}' is not supported by bitstream filter '{}'",
                self.par_in.codec_id.name(),
                self.inner.name()
            )));
        }
        self.par_out = self.par_in.clone();
        self.time_base_out = self.time_base_in;
        self.inner.init(
            &self.par_in,
            &mut self.par_out,
            self.time_base_in,
            &mut self.time_base_out,
        )?;
        self.initialized = true;
        Ok(())
    }

    /// `av_bsf_send_packet`: submit a packet (`None` or empty packet signals EOF).
    pub fn send_packet(&mut self, pkt: Option<Packet>) -> Result<()> {
        if !self.initialized {
            return Err(Error::InvalidArgument(
                "bitstream filter not initialized".into(),
            ));
        }
        let Some(pkt) = pkt.filter(|p| !p.is_empty()) else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::InvalidArgument(
                "A non-empty packet sent to BSF after EOF".into(),
            ));
        }
        if self.buffer_pkt.is_some() {
            return Err(Error::Again);
        }
        self.buffer_pkt = Some(pkt);
        Ok(())
    }

    /// `av_bsf_receive_packet`: retrieve the next filtered packet.
    pub fn receive_packet(&mut self) -> Result<Packet> {
        if !self.initialized {
            return Err(Error::InvalidArgument(
                "bitstream filter not initialized".into(),
            ));
        }
        let mut io = BsfIo {
            par_in: &self.par_in,
            time_base_in: self.time_base_in,
            buffer_pkt: &mut self.buffer_pkt,
            eof: self.eof,
        };
        self.inner.filter(&mut io)
    }

    /// `av_bsf_flush`.
    pub fn flush(&mut self) {
        self.eof = false;
        self.buffer_pkt = None;
        self.inner.flush();
    }
}

/// Internal chain filter (`list_bsf` / `BSFListContext` in `bsf.c:267-363`).
struct BsfListFilter {
    bsfs: Vec<BsfContext>,
    idx: usize,
}

impl BsfImpl for BsfListFilter {
    fn name(&self) -> &'static str {
        "bsf_list"
    }

    fn codec_ids(&self) -> Option<&'static [CodecId]> {
        None
    }

    fn init(
        &mut self,
        par_in: &CodecParameters,
        par_out: &mut CodecParameters,
        tb_in: Rational,
        tb_out: &mut Rational,
    ) -> Result<()> {
        let mut par = par_in.clone();
        let mut tb = tb_in;
        for bsf in &mut self.bsfs {
            bsf.par_in = par;
            bsf.time_base_in = tb;
            bsf.init()?;
            par = bsf.par_out.clone();
            tb = bsf.time_base_out;
        }
        *par_out = par;
        *tb_out = tb;
        self.idx = 0;
        Ok(())
    }

    fn filter(&mut self, io: &mut BsfIo<'_>) -> Result<Packet> {
        if self.bsfs.is_empty() {
            return io.get_packet();
        }
        loop {
            let mut eof = false;
            let pkt_opt = if self.idx > 0 {
                match self.bsfs[self.idx - 1].receive_packet() {
                    Ok(p) => Some(p),
                    Err(Error::Again) => {
                        self.idx -= 1;
                        continue;
                    }
                    Err(Error::Eof) => {
                        eof = true;
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                match io.get_packet() {
                    Ok(p) => Some(p),
                    Err(Error::Again) => return Err(Error::Again),
                    Err(Error::Eof) => {
                        eof = true;
                        None
                    }
                    Err(e) => return Err(e),
                }
            };

            if self.idx < self.bsfs.len() {
                self.bsfs[self.idx].send_packet(if eof { None } else { pkt_opt })?;
                self.idx += 1;
            } else if eof {
                return Err(Error::Eof);
            } else {
                return Ok(pkt_opt.unwrap());
            }
        }
    }

    fn flush(&mut self) {
        for bsf in &mut self.bsfs {
            bsf.flush();
        }
        self.idx = 0;
    }
}

/// `AVBSFList` (`bsf.c:414-558`): builder for a chain of bitstream filters.
#[derive(Default)]
pub struct BsfList {
    bsfs: Vec<BsfContext>,
}

impl BsfList {
    /// `av_bsf_list_alloc`.
    pub fn new() -> Self {
        Self::default()
    }

    /// `av_bsf_list_append`.
    pub fn append(&mut self, bsf: BsfContext) {
        self.bsfs.push(bsf);
    }

    /// `av_bsf_list_append2`.
    pub fn append2(&mut self, name: &str, options: Option<&str>) -> Result<()> {
        let mut bsf = BsfContext::alloc(name)?;
        if let Some(opts) = options {
            bsf.set_options_from_str(opts)?;
        }
        self.bsfs.push(bsf);
        Ok(())
    }

    /// `av_bsf_list_finalize`: collapse the list into a single [`BsfContext`].
    pub fn finalize(mut self) -> Result<BsfContext> {
        if self.bsfs.len() == 1 {
            return Ok(self.bsfs.pop().unwrap());
        }
        Ok(BsfContext::from_impl(Box::new(BsfListFilter {
            bsfs: self.bsfs,
            idx: 0,
        })))
    }

    /// `av_bsf_list_parse_str`: parse `bsf1[=opt1=val1:opt2=val2][,bsf2...]`.
    pub fn parse_str(desc: &str) -> Result<BsfContext> {
        if desc.trim().is_empty() {
            return bsf_get_null_filter();
        }
        let mut lst = BsfList::new();
        for item in split_unescaped(desc, ',') {
            let item = item.trim();
            if item.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "empty bitstream filter entry in '{desc}'"
                )));
            }
            let (name, opts) = match item.split_once('=') {
                Some((n, o)) => (n.trim(), Some(o)),
                None => (item, None),
            };
            if name.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "missing bitstream filter name in '{item}'"
                )));
            }
            lst.append2(name, opts)?;
        }
        lst.finalize()
    }
}

/// `av_bsf_get_null_filter`.
pub fn bsf_get_null_filter() -> Result<BsfContext> {
    BsfContext::alloc("null")
}

/// Split `s` on unescaped `sep`, removing `\` escapes on `sep` and `\`.
fn split_unescaped(s: &str, sep: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                cur.push(next);
            }
        } else if c == sep {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    parts.push(cur);
    parts
}

/// `av_get_audio_frame_duration2` (`libavcodec/utils.c`) subset for `trim` BSF.
/// Returns the number of decoded samples per channel for a packet of `frame_bytes`,
/// or `0` when the codec cannot determine it from packet size alone.
pub fn get_audio_frame_duration2(par: &CodecParameters, frame_bytes: usize) -> i32 {
    if frame_bytes == 0 {
        return par.frame_size.max(0);
    }
    let ch = par.ch_layout.nb_channels as i32;
    if ch <= 0 {
        return par.frame_size.max(0);
    }
    match par.codec_id {
        CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => (frame_bytes as i32) / ch,
        CodecId::PcmS16le | CodecId::PcmS16be => (frame_bytes as i32) / (ch * 2),
        CodecId::PcmS24le | CodecId::PcmS24be => (frame_bytes as i32) / (ch * 3),
        CodecId::PcmS32le | CodecId::PcmS32be | CodecId::PcmF32le | CodecId::PcmF32be => {
            (frame_bytes as i32) / (ch * 4)
        }
        CodecId::PcmF64le | CodecId::PcmF64be => (frame_bytes as i32) / (ch * 8),
        CodecId::DsdLsbf | CodecId::DsdMsbf | CodecId::DsdLsbfPlanar | CodecId::DsdMsbfPlanar => {
            (frame_bytes as i32) / ch
        }
        CodecId::G728 => ((frame_bytes / 5) * 20) as i32,
        CodecId::AdpcmImaWav if par.block_align > 0 => {
            let ba = par.block_align as usize;
            let blocks = frame_bytes / ba;
            let per_block = (ba.saturating_sub(4 * ch as usize)) * 2 / ch as usize + 1;
            (blocks * per_block) as i32
        }
        CodecId::AdpcmMs if par.block_align > 0 => {
            let ba = par.block_align as usize;
            let blocks = frame_bytes / ba;
            let per_block = (ba.saturating_sub(7 * ch as usize)) * 2 / ch as usize + 2;
            (blocks * per_block) as i32
        }
        CodecId::AdpcmYamaha | CodecId::AdpcmImaOki => ((frame_bytes * 2) / ch as usize) as i32,
        CodecId::AdpcmZork => (frame_bytes / ch as usize) as i32,
        CodecId::Ac3 => 1536,
        _ => par.frame_size.max(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::packet::{PacketFlags, PacketSideDataType};
    use crate::codec::params::MediaType;
    use crate::util::channel_layout::ChannelLayout;

    #[test]
    fn bsf_null_and_list_round_trip() {
        let mut bsf = BsfList::parse_str("null,null").unwrap();
        bsf.par_in.codec_id = CodecId::Rawvideo;
        bsf.time_base_in = Rational::new(1, 25);
        bsf.init().unwrap();

        let mut p = Packet::from_vec(vec![1, 2, 3, 4]);
        p.pts = 10;
        p.dts = 10;
        p.duration = 1;
        bsf.send_packet(Some(p)).unwrap();
        let out = bsf.receive_packet().unwrap();
        assert_eq!(out.as_slice(), &[1, 2, 3, 4]);
        assert_eq!(out.pts, 10);
        assert_eq!(bsf.receive_packet().unwrap_err(), Error::Again);

        bsf.send_packet(None).unwrap();
        assert_eq!(bsf.receive_packet().unwrap_err(), Error::Eof);
    }

    #[test]
    fn bsf_side_data_remove_and_select() {
        let mut bsf = BsfList::parse_str(
            "side_data=select=replaygain+skip_samples:remove=replaygain+icc_profile",
        )
        .unwrap();
        bsf.par_in
            .set_coded_side_data(PacketSideDataType::IccProfile, vec![9, 8, 7]);
        bsf.par_in
            .set_coded_side_data(PacketSideDataType::Displaymatrix, vec![1, 2, 3]);
        bsf.init().unwrap();

        // Stream coded_side_data stripped of icc_profile, displaymatrix kept.
        assert!(
            bsf.par_out
                .get_coded_side_data(PacketSideDataType::IccProfile)
                .is_none()
        );
        assert_eq!(
            bsf.par_out
                .get_coded_side_data(PacketSideDataType::Displaymatrix),
            Some(&[1, 2, 3][..])
        );

        // Packet without selected side data is dropped (Again).
        let p0 = Packet::from_vec(vec![0xAA]);
        bsf.send_packet(Some(p0)).unwrap();
        assert_eq!(bsf.receive_packet().unwrap_err(), Error::Again);

        // Packet with replaygain is kept, and replaygain is removed while displaymatrix stays.
        let mut p1 = Packet::from_vec(vec![0xBB]);
        p1.set_side_data(PacketSideDataType::Replaygain, vec![1, 2]);
        p1.set_side_data(PacketSideDataType::Displaymatrix, vec![3, 4]);
        bsf.send_packet(Some(p1)).unwrap();
        let out = bsf.receive_packet().unwrap();
        assert_eq!(out.as_slice(), &[0xBB]);
        assert!(out.get_side_data(PacketSideDataType::Replaygain).is_none());
        assert_eq!(
            out.get_side_data(PacketSideDataType::Displaymatrix),
            Some(&[3, 4][..])
        );
    }

    #[test]
    fn bsf_jpegapp_insert_and_replace_app0() {
        // Sidecar:
        //   Record 0: APP1 segment (FF E1 00 06 'E' 'X' 'I' 'F') -> inserted before existing APP0
        //   Record 1: APP0 segment (FF E0 00 05 'N' 'E' 'W') -> replaces existing APP0
        //   Record 2: length 0 -> passthrough
        let rec0: [u8; 8] = [0xFF, 0xE1, 0x00, 0x06, b'E', b'X', b'I', b'F'];
        let rec1: [u8; 7] = [0xFF, 0xE0, 0x00, 0x05, b'N', b'E', b'W'];
        let mut sidecar = Vec::new();
        sidecar.extend_from_slice(&(rec0.len() as u32).to_be_bytes());
        sidecar.extend_from_slice(&rec0);
        sidecar.extend_from_slice(&(rec1.len() as u32).to_be_bytes());
        sidecar.extend_from_slice(&rec1);
        sidecar.extend_from_slice(&0u32.to_be_bytes());
        let hex: String = sidecar.iter().map(|b| format!("{b:02x}")).collect();

        let mut bsf = BsfList::parse_str(&format!("jpegapp=sidecar={hex}")).unwrap();
        bsf.par_in.codec_id = CodecId::Mjpeg;
        bsf.init().unwrap();

        // JPEG packet: SOI + existing APP0 (len 4: "OK") + EOI
        let jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, b'O', b'K', 0xFF, 0xD9];

        // Packet 0: APP1 inserted after SOI, existing APP0 retained
        bsf.send_packet(Some(Packet::from_vec(jpeg.clone())))
            .unwrap();
        let o0 = bsf.receive_packet().unwrap();
        assert_eq!(
            o0.as_slice(),
            &[
                0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x06, b'E', b'X', b'I', b'F', 0xFF, 0xE0, 0x00, 0x04,
                b'O', b'K', 0xFF, 0xD9
            ]
        );

        // Packet 1: APP0 replaces existing APP0 immediately after SOI
        bsf.send_packet(Some(Packet::from_vec(jpeg.clone())))
            .unwrap();
        let o1 = bsf.receive_packet().unwrap();
        assert_eq!(
            o1.as_slice(),
            &[
                0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x05, b'N', b'E', b'W', 0xFF, 0xD9
            ]
        );

        // Packet 2: zero-length record leaves packet unchanged
        bsf.send_packet(Some(Packet::from_vec(jpeg.clone())))
            .unwrap();
        let o2 = bsf.receive_packet().unwrap();
        assert_eq!(o2.as_slice(), jpeg.as_slice());
    }

    #[test]
    fn bsf_trim_video_preroll_and_audio_skip_samples() {
        // Video with preroll: packets 0(KEY),1,2,3(KEY),4,5; start=4, end=6 (pkt_index)
        let mut bsf = BsfList::parse_str(
            "trim=start=4:start_type=pkt_index:end=6:end_type=pkt_index:preroll=1",
        )
        .unwrap();
        bsf.par_in.codec_type = MediaType::Video;
        bsf.par_in.codec_id = CodecId::H264;
        bsf.time_base_in = Rational::new(1, 25);
        bsf.init().unwrap();

        let mut exported = Vec::new();
        for i in 0..7i64 {
            let mut p = Packet::from_vec(vec![i as u8]);
            p.pts = i;
            p.dts = i;
            p.duration = 1;
            if i == 0 || i == 3 {
                p.flags = PacketFlags::KEY;
            }
            bsf.send_packet(Some(p)).unwrap();
            loop {
                match bsf.receive_packet() {
                    Ok(out) => exported.push((out.pts, out.flags.contains(PacketFlags::DISCARD))),
                    Err(Error::Again) => break,
                    Err(Error::Eof) => break,
                    Err(e) => panic!("unexpected err: {e}"),
                }
            }
        }
        // Keyframe 3 exported with DISCARD preroll flag, followed by 4 and 5 normal!
        assert_eq!(exported, vec![(3, true), (4, false), (5, false)]);

        // Audio straddling trim: 48kHz stereo S16LE, 1000 samples/pkt (4000 bytes).
        // Start at 500 samples, end at 1500 samples -> pkt 0 gets head=500, pkt 1 gets tail=500!
        let mut ab = BsfList::parse_str("trim=start=500:end=1500").unwrap();
        ab.par_in.codec_type = MediaType::Audio;
        ab.par_in.codec_id = CodecId::PcmS16le;
        ab.par_in.sample_rate = 48_000;
        ab.par_in.ch_layout = ChannelLayout::default_for(2);
        ab.time_base_in = Rational::new(1, 48_000);
        ab.init().unwrap();

        let mut aout = Vec::new();
        for i in 0..3i64 {
            let mut p = Packet::from_vec(vec![0u8; 4000]);
            p.pts = i * 1000;
            p.dts = i * 1000;
            p.duration = 1000;
            ab.send_packet(Some(p)).unwrap();
            match ab.receive_packet() {
                Ok(out) => aout.push((out.pts, out.skip_samples, out.discard_padding)),
                Err(Error::Again) | Err(Error::Eof) => {}
                Err(e) => panic!("{e}"),
            }
        }
        assert_eq!(aout, vec![(0, 500, 0), (1000, 0, 500)]);
    }

    #[test]
    fn bsf_graph_source_trim_side_data_sink() {
        let mut g = BsfGraph::new();
        let src = g
            .create_filter("source", Some("in"), Some("time_base=1/25"))
            .unwrap();
        let tr = g
            .create_filter(
                "trim",
                Some("tr"),
                Some("start=1:start_type=pkt_index:end=3:end_type=pkt_index"),
            )
            .unwrap();
        let sd = g
            .create_filter("side_data", Some("sd"), Some("remove=replaygain"))
            .unwrap();
        let sink = g.create_filter("sink", Some("out"), None).unwrap();

        let mut par = CodecParameters {
            codec_type: MediaType::Video,
            codec_id: CodecId::Rawvideo,
            ..CodecParameters::default()
        };
        par.set_coded_side_data(PacketSideDataType::Replaygain, vec![1, 2, 3]);
        g.source_parameters_set(src, par, Some(Rational::new(1, 25)))
            .unwrap();

        g.link(src, 0, tr, 0).unwrap();
        g.link(tr, 0, sd, 0).unwrap();
        g.link(sd, 0, sink, 0).unwrap();
        g.config().unwrap();

        assert_eq!(g.sink_get_time_base(sink).unwrap(), Rational::new(1, 25));
        assert!(
            g.sink_get_parameters(sink)
                .unwrap()
                .get_coded_side_data(PacketSideDataType::Replaygain)
                .is_none()
        );
        assert_eq!(g.get_filter("tr"), Some(tr));
        assert_eq!(g.source_needs_input().unwrap(), 0);

        for i in 0..4i64 {
            let mut p = Packet::from_vec(vec![i as u8]);
            p.pts = i;
            p.dts = i;
            p.duration = 1;
            p.set_side_data(PacketSideDataType::Replaygain, vec![9]);
            let _ = g.source_add_packet(src, Some(p), 0);
        }
        g.source_close(src, 4, 0).unwrap();

        let mut got = Vec::new();
        // Test PEEK then normal pop on first output packet
        let peeked = g.sink_get_packet(sink, sink_flags::PEEK).unwrap();
        assert_eq!(peeked.pts, 1);
        loop {
            match g.sink_get_packet(sink, 0) {
                Ok(p) => {
                    assert!(p.get_side_data(PacketSideDataType::Replaygain).is_none());
                    got.push(p.pts);
                }
                Err(Error::Eof) => break,
                Err(Error::Again) => panic!("unexpected Again after EOF"),
                Err(e) => panic!("{e}"),
            }
        }
        assert_eq!(got, vec![1, 2]);
    }
}
