//! Packets — port of `libavcodec/packet.h` (the compressed-data container
//! that flows demuxer → decoder and encoder → muxer).
//!
//! C's `AVPacket` is `{AVBufferRef *buf; uint8_t *data; int size; …}` where
//! `buf` owns, `data`/`size` view. Rust collapses the triple into one
//! `Arc<[u8]>`; `Packet::size()` and `as_slice()` keep the C accessors.
//!
//! Timestamps (`pts`, `dts`, `duration`) are `i64` in `time_base` units with
//! [`crate::util::NOPTS`] for "none" — exactly the C contract.

use std::sync::Arc;

use crate::util::rational::Rational;

pub use crate::util::NOPTS;

/// `AV_PKT_FLAG_*` (`packet.h:650`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PacketFlags(pub u32);

impl PacketFlags {
    /// `AV_PKT_FLAG_KEY` (1 << 0) — decodable without prior data. Y4M and
    /// rawvideo mark every packet KEY.
    pub const KEY: PacketFlags = PacketFlags(1 << 0);
    /// `AV_PKT_FLAG_CORRUPT` (1 << 1).
    pub const CORRUPT: PacketFlags = PacketFlags(1 << 1);
    /// `AV_PKT_FLAG_DISCARD` (1 << 2) — packet should be decoded (e.g.
    /// preroll reference) and dropped before output.
    pub const DISCARD: PacketFlags = PacketFlags(1 << 2);

    pub const fn contains(self, other: PacketFlags) -> bool {
        self.0 & other.0 == other.0
    }
    pub const fn union(self, other: PacketFlags) -> PacketFlags {
        PacketFlags(self.0 | other.0)
    }
}

/// `enum AVPacketSideDataType` (`packet.h` / `packet_internal.h` FFmpeg 9.1).
/// Discriminants match FFmpeg's C enum values 1:1.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PacketSideDataType {
    Palette = 0,
    NewExtradata = 1,
    ParamChange = 2,
    H263MbInfo = 3,
    Replaygain = 4,
    Displaymatrix = 5,
    Stereo3d = 6,
    AudioServiceType = 7,
    QualityStats = 8,
    FallbackTrack = 9,
    CpbProperties = 10,
    SkipSamples = 11,
    JpDualmono = 12,
    StringsMetadata = 13,
    SubtitlePosition = 14,
    MatroskaBlockadditional = 15,
    WebvttIdentifier = 16,
    WebvttSettings = 17,
    MetadataUpdate = 18,
    MpegtsStreamId = 19,
    MasteringDisplayMetadata = 20,
    Spherical = 21,
    ContentLightLevel = 22,
    A53Cc = 23,
    EncryptionInitInfo = 24,
    EncryptionInfo = 25,
    Afd = 26,
    Prft = 27,
    IccProfile = 28,
    DoviConf = 29,
    S12mTimecode = 30,
    DynamicHdr10Plus = 31,
    IamfMixGainParam = 32,
    IamfDemixingInfoParam = 33,
    IamfReconGainInfoParam = 34,
    AmbientViewingEnvironment = 35,
    FrameCropping = 36,
    Lcevc = 37,
    ThreeDReferenceDisplays = 38,
    RtcpSr = 39,
    Exif = 40,
    DynamicHdrSmpte2094App5 = 41,
    HevcConf = 42,
    GainMapParams = 43,
}

impl PacketSideDataType {
    /// Stable lowercase handle from `FF_PACKET_SIDE_DATA_HANDLES`.
    pub const fn handle(self) -> &'static str {
        match self {
            Self::Palette => "palette",
            Self::NewExtradata => "new_extradata",
            Self::ParamChange => "param_change",
            Self::H263MbInfo => "h263_mb_info",
            Self::Replaygain => "replaygain",
            Self::Displaymatrix => "displaymatrix",
            Self::Stereo3d => "stereo3d",
            Self::AudioServiceType => "audio_service_type",
            Self::QualityStats => "quality_stats",
            Self::FallbackTrack => "fallback_track",
            Self::CpbProperties => "cpb_properties",
            Self::SkipSamples => "skip_samples",
            Self::JpDualmono => "jp_dualmono",
            Self::StringsMetadata => "strings_metadata",
            Self::SubtitlePosition => "subtitle_position",
            Self::MatroskaBlockadditional => "matroska_blockadditional",
            Self::WebvttIdentifier => "webvtt_identifier",
            Self::WebvttSettings => "webvtt_settings",
            Self::MetadataUpdate => "metadata_update",
            Self::MpegtsStreamId => "mpegts_stream_id",
            Self::MasteringDisplayMetadata => "mastering_display_metadata",
            Self::Spherical => "spherical",
            Self::ContentLightLevel => "content_light_level",
            Self::A53Cc => "a53_cc",
            Self::EncryptionInitInfo => "encryption_init_info",
            Self::EncryptionInfo => "encryption_info",
            Self::Afd => "afd",
            Self::Prft => "prft",
            Self::IccProfile => "icc_profile",
            Self::DoviConf => "dovi_conf",
            Self::S12mTimecode => "s12m_timecode",
            Self::DynamicHdr10Plus => "hdr10_plus",
            Self::IamfMixGainParam => "iamf_mix_gain_param",
            Self::IamfDemixingInfoParam => "iamf_demixing_info_param",
            Self::IamfReconGainInfoParam => "iamf_recon_gain_info_param",
            Self::AmbientViewingEnvironment => "ambient_viewing_environment",
            Self::FrameCropping => "frame_cropping",
            Self::Lcevc => "lcevc",
            Self::ThreeDReferenceDisplays => "3d_reference_displays",
            Self::RtcpSr => "rtcp_sr",
            Self::Exif => "exif",
            Self::DynamicHdrSmpte2094App5 => "hdr_smpte_2094_app5",
            Self::HevcConf => "hevc_conf",
            Self::GainMapParams => "gain_map_params",
        }
    }

    /// Parse a handle string or numeric `AVPacketSideDataType` id.
    pub fn from_handle(s: &str) -> Option<Self> {
        if let Ok(n) = s.trim().parse::<i32>() {
            return Self::from_c_int(n);
        }
        match s.trim() {
            "palette" => Some(Self::Palette),
            "new_extradata" => Some(Self::NewExtradata),
            "param_change" => Some(Self::ParamChange),
            "h263_mb_info" => Some(Self::H263MbInfo),
            "replaygain" => Some(Self::Replaygain),
            "displaymatrix" => Some(Self::Displaymatrix),
            "stereo3d" => Some(Self::Stereo3d),
            "audio_service_type" => Some(Self::AudioServiceType),
            "quality_stats" => Some(Self::QualityStats),
            "fallback_track" => Some(Self::FallbackTrack),
            "cpb_properties" => Some(Self::CpbProperties),
            "skip_samples" => Some(Self::SkipSamples),
            "jp_dualmono" => Some(Self::JpDualmono),
            "strings_metadata" => Some(Self::StringsMetadata),
            "subtitle_position" => Some(Self::SubtitlePosition),
            "matroska_blockadditional" => Some(Self::MatroskaBlockadditional),
            "webvtt_identifier" => Some(Self::WebvttIdentifier),
            "webvtt_settings" => Some(Self::WebvttSettings),
            "metadata_update" => Some(Self::MetadataUpdate),
            "mpegts_stream_id" => Some(Self::MpegtsStreamId),
            "mastering_display_metadata" => Some(Self::MasteringDisplayMetadata),
            "spherical" => Some(Self::Spherical),
            "content_light_level" => Some(Self::ContentLightLevel),
            "a53_cc" => Some(Self::A53Cc),
            "encryption_init_info" => Some(Self::EncryptionInitInfo),
            "encryption_info" => Some(Self::EncryptionInfo),
            "afd" => Some(Self::Afd),
            "prft" => Some(Self::Prft),
            "icc_profile" => Some(Self::IccProfile),
            "dovi_conf" => Some(Self::DoviConf),
            "s12m_timecode" => Some(Self::S12mTimecode),
            "hdr10_plus" => Some(Self::DynamicHdr10Plus),
            "iamf_mix_gain_param" => Some(Self::IamfMixGainParam),
            "iamf_demixing_info_param" => Some(Self::IamfDemixingInfoParam),
            "iamf_recon_gain_info_param" => Some(Self::IamfReconGainInfoParam),
            "ambient_viewing_environment" => Some(Self::AmbientViewingEnvironment),
            "frame_cropping" => Some(Self::FrameCropping),
            "lcevc" => Some(Self::Lcevc),
            "3d_reference_displays" => Some(Self::ThreeDReferenceDisplays),
            "rtcp_sr" => Some(Self::RtcpSr),
            "exif" => Some(Self::Exif),
            "hdr_smpte_2094_app5" => Some(Self::DynamicHdrSmpte2094App5),
            "hevc_conf" => Some(Self::HevcConf),
            "gain_map_params" => Some(Self::GainMapParams),
            _ => None,
        }
    }

    pub const fn from_c_int(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Palette),
            1 => Some(Self::NewExtradata),
            2 => Some(Self::ParamChange),
            3 => Some(Self::H263MbInfo),
            4 => Some(Self::Replaygain),
            5 => Some(Self::Displaymatrix),
            6 => Some(Self::Stereo3d),
            7 => Some(Self::AudioServiceType),
            8 => Some(Self::QualityStats),
            9 => Some(Self::FallbackTrack),
            10 => Some(Self::CpbProperties),
            11 => Some(Self::SkipSamples),
            12 => Some(Self::JpDualmono),
            13 => Some(Self::StringsMetadata),
            14 => Some(Self::SubtitlePosition),
            15 => Some(Self::MatroskaBlockadditional),
            16 => Some(Self::WebvttIdentifier),
            17 => Some(Self::WebvttSettings),
            18 => Some(Self::MetadataUpdate),
            19 => Some(Self::MpegtsStreamId),
            20 => Some(Self::MasteringDisplayMetadata),
            21 => Some(Self::Spherical),
            22 => Some(Self::ContentLightLevel),
            23 => Some(Self::A53Cc),
            24 => Some(Self::EncryptionInitInfo),
            25 => Some(Self::EncryptionInfo),
            26 => Some(Self::Afd),
            27 => Some(Self::Prft),
            28 => Some(Self::IccProfile),
            29 => Some(Self::DoviConf),
            30 => Some(Self::S12mTimecode),
            31 => Some(Self::DynamicHdr10Plus),
            32 => Some(Self::IamfMixGainParam),
            33 => Some(Self::IamfDemixingInfoParam),
            34 => Some(Self::IamfReconGainInfoParam),
            35 => Some(Self::AmbientViewingEnvironment),
            36 => Some(Self::FrameCropping),
            37 => Some(Self::Lcevc),
            38 => Some(Self::ThreeDReferenceDisplays),
            39 => Some(Self::RtcpSr),
            40 => Some(Self::Exif),
            41 => Some(Self::DynamicHdrSmpte2094App5),
            42 => Some(Self::HevcConf),
            43 => Some(Self::GainMapParams),
            _ => None,
        }
    }

    pub const fn to_c_int(self) -> i32 {
        self as i32
    }
}

/// `AVPacketSideData` — typed binary metadata attached to a [`Packet`] or
/// [`crate::codec::CodecParameters`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PacketSideData {
    pub kind: PacketSideDataType,
    pub data: Vec<u8>,
}

/// `AVPacket` — one chunk of coded data plus its timing.
#[derive(Debug, Clone)]
pub struct Packet {
    /// The payload; `Arc` so a demuxer can hand ownership to a decoder
    /// without copying (and several consumers can share).
    pub data: Arc<[u8]>,
    /// In `time_base` units; `NOPTS` when the container carries none.
    pub pts: i64,
    /// Decompression timestamp; `NOPTS` when absent.
    pub dts: i64,
    /// Which stream of the format context this packet belongs to.
    pub stream_index: u32,
    pub flags: PacketFlags,
    /// Duration in `time_base` units.
    pub duration: i64,
    /// Unit of the timestamps above (stream timebase while in the demuxer,
    /// codec timebase after decode-side rescaling).
    pub time_base: Rational,
    /// Byte position of the packet in the input (0 = unknown in Phase 1).
    pub pos: u64,
    /// `AV_PKT_DATA_SKIP_SAMPLES` (avcodec.h): leading samples the decoder
    /// must drop from the frames fed by this packet (gapless encoder
    /// delay). Kept in sync with `side_data` when set via [`Packet::set_side_data`].
    pub skip_samples: u32,
    /// The same side data's second half: trailing samples to drop from the
    /// last frame decoded from this packet (gapless encoder padding).
    pub discard_padding: u32,
    /// General `AVPacketSideData` entries (`av_packet_side_data_*`).
    pub side_data: Vec<PacketSideData>,
}

impl Default for Packet {
    fn default() -> Self {
        Packet {
            data: Arc::from(Vec::new()),
            pts: NOPTS,
            dts: NOPTS,
            stream_index: 0,
            flags: PacketFlags(0),
            duration: 0,
            time_base: Rational::UNKNOWN,
            pos: 0,
            skip_samples: 0,
            discard_padding: 0,
            side_data: Vec::new(),
        }
    }
}

impl Packet {
    /// `av_new_packet` analog — take ownership of a payload `Vec`.
    pub fn from_vec(data: Vec<u8>) -> Packet {
        Packet {
            data: Arc::from(data),
            ..Packet::default()
        }
    }

    /// `pkt->size`.
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// View of `pkt->data[0..size]`.
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// `AVPACKET_IS_EMPTY(pkt)` (`packet_internal.h:25`).
    pub fn is_empty(&self) -> bool {
        self.data.is_empty() && self.side_data.is_empty()
    }

    /// `av_packet_get_side_data`.
    pub fn get_side_data(&self, kind: PacketSideDataType) -> Option<&[u8]> {
        self.side_data
            .iter()
            .find(|sd| sd.kind == kind)
            .map(|sd| sd.data.as_slice())
    }

    /// Replace or append a side data entry (`av_packet_new_side_data`).
    /// Keeps `skip_samples`/`discard_padding` synchronized for `SkipSamples`.
    pub fn set_side_data(&mut self, kind: PacketSideDataType, data: Vec<u8>) {
        if kind == PacketSideDataType::SkipSamples && data.len() >= 8 {
            self.skip_samples = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
            self.discard_padding = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        }
        if let Some(existing) = self.side_data.iter_mut().find(|sd| sd.kind == kind) {
            existing.data = data;
        } else {
            self.side_data.push(PacketSideData { kind, data });
        }
    }

    /// `av_packet_side_data_remove`.
    pub fn remove_side_data(&mut self, kind: PacketSideDataType) {
        self.side_data.retain(|sd| sd.kind != kind);
        if kind == PacketSideDataType::SkipSamples {
            self.skip_samples = 0;
            self.discard_padding = 0;
        }
    }
}
