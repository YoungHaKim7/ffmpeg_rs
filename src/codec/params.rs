//! Codec parameters — port of `libavcodec/codec_par.h` (`AVCodecParameters`)
//! plus the small enums it references (`AVMediaType`, `AVCodecID`,
//! `AVFieldOrder` from `codec.h`/`avcodec.h`).
//!
//! `AVCodecParameters` is the *serializable* stream description exchanged
//! between libavformat and libavcodec — what a demuxer learns from a
//! container header and what a decoder/encoder is configured from
//! (`avcodec_parameters_to_context`). Field names kept verbatim for
//! grep-ability against C.

use crate::util::{
    color::{ChromaLocation, ColorPrimaries, ColorRange, ColorSpace, ColorTrc},
    pixfmt::PixelFormat,
    rational::Rational,
};

/// `enum AVMediaType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MediaType {
    /// Usually treated like data if no specific media type.
    #[default]
    Unknown,
    Video,
    Audio,
    Data,
    Subtitle,
}

/// `enum AVCodecID` — supported subset (including all 59 `adpcm.c` codecs,
/// G.728, DSD, AC-3, FLAC, AAC, MP3, PCM, H.264, MPEG-1/2, Rawvideo).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CodecId {
    #[default]
    None,
    /// `AV_CODEC_ID_RAWVIDEO` — uncompressed frames.
    Rawvideo,
    /// `AV_CODEC_ID_WRAPPED_AVFRAME`.
    WrappedAvframe,
    /// The PCM family (`AV_CODEC_ID_PCM_*`).
    PcmU8,
    PcmS16le,
    PcmS16be,
    PcmS24le,
    PcmS24be,
    PcmS32le,
    PcmS32be,
    PcmF32le,
    PcmF32be,
    PcmF64le,
    PcmF64be,
    PcmAlaw,
    PcmMulaw,
    /// `AV_CODEC_ID_MP1` — MPEG audio layer 1.
    Mp1,
    /// `AV_CODEC_ID_MP2` — MPEG audio layer 2.
    Mp2,
    /// `AV_CODEC_ID_MP3` — MPEG audio layer 3.
    Mp3,
    /// `AV_CODEC_ID_AAC` — MPEG-2/4 AAC (ADTS / raw LC).
    Aac,
    /// `AV_CODEC_ID_FLAC` — Free Lossless Audio Codec.
    Flac,
    /// `AV_CODEC_ID_AC3` — ATSC A/52 (Dolby Digital).
    Ac3,
    /// `AV_CODEC_ID_G728` — ITU-T G.728 LD-CELP (FFmpeg 8.0).
    G728,
    /// `AV_CODEC_ID_DSD_*` — Direct Stream Digital (FFmpeg 9.1).
    DsdLsbf,
    DsdMsbf,
    DsdLsbfPlanar,
    DsdMsbfPlanar,
    /// `AV_CODEC_ID_ADPCM_*` — all 59 decoders in `FFmpeg/libavcodec/adpcm.c`
    /// (including FFmpeg 8.0/9.1 IMA Xbox, IMA Citrix, Rhetorex, Sanyo, etc.).
    Adpcm4xm,
    AdpcmAfc,
    AdpcmAgm,
    AdpcmAica,
    AdpcmArgo,
    AdpcmCircus,
    AdpcmCt,
    AdpcmDtk,
    AdpcmEa,
    AdpcmEaMaxisXa,
    AdpcmEaR1,
    AdpcmEaR2,
    AdpcmEaR3,
    AdpcmEaXas,
    AdpcmImaAcorn,
    AdpcmImaAlp,
    AdpcmImaAmv,
    AdpcmImaApc,
    AdpcmImaApm,
    AdpcmImaCitrix,
    AdpcmImaCunning,
    AdpcmImaDat4,
    AdpcmImaDk3,
    AdpcmImaDk4,
    AdpcmImaEaEacs,
    AdpcmImaEaSead,
    AdpcmImaEscape,
    AdpcmImaHvqm2,
    AdpcmImaHvqm4,
    AdpcmImaIss,
    AdpcmImaMagix,
    AdpcmImaMoflex,
    AdpcmImaMtf,
    AdpcmImaOki,
    AdpcmImaPda,
    AdpcmImaQt,
    AdpcmImaRad,
    AdpcmImaSmjpeg,
    AdpcmImaSsi,
    AdpcmImaWav,
    AdpcmImaWs,
    AdpcmImaXbox,
    AdpcmMs,
    AdpcmMtaf,
    AdpcmN64,
    AdpcmPsx,
    AdpcmPsxc,
    AdpcmRhetorex,
    AdpcmSanyo,
    AdpcmSbpro2,
    AdpcmSbpro3,
    AdpcmSbpro4,
    AdpcmSwf,
    AdpcmThp,
    AdpcmThpLe,
    AdpcmXa,
    AdpcmXmd,
    AdpcmYamaha,
    AdpcmZork,
    /// `AV_CODEC_ID_H264` — H.264/AVC (Annex-B).
    H264,
    /// `AV_CODEC_ID_MPEG1VIDEO` — MPEG-1 video.
    Mpeg1video,
    /// `AV_CODEC_ID_MPEG2VIDEO` — MPEG-2 video.
    Mpeg2video,
    /// `AV_CODEC_ID_MJPEG` — Motion JPEG (used by `jpegapp` BSF and JPEG/MJPEG decoder).
    Mjpeg,
    /// `AV_CODEC_ID_PBM` — Portable BitMap image.
    Pbm,
    /// `AV_CODEC_ID_PGM` — Portable GrayMap image.
    Pgm,
    /// `AV_CODEC_ID_PGMYUV` — Portable GrayMap YUV image.
    Pgmyuv,
    /// `AV_CODEC_ID_PPM` — Portable PixMap image.
    Ppm,
    /// `AV_CODEC_ID_PAM` — Portable Arbitrary Map image.
    Pam,
    /// `AV_CODEC_ID_PFM` — Portable FloatMap image.
    Pfm,
    /// `AV_CODEC_ID_BMP` — Windows/OS2 BMP image.
    Bmp,
    /// `AV_CODEC_ID_TARGA` — Truevision Targa image.
    Targa,
    /// `AV_CODEC_ID_QOI` — Quite OK Image.
    Qoi,
    /// `AV_CODEC_ID_SGI` — Silicon Graphics Image.
    Sgi,
    /// `AV_CODEC_ID_PCX` — PC Paintbrush PCX image.
    Pcx,
    /// `AV_CODEC_ID_SUNRAST` — Sun Rasterfile image.
    Sunrast,
    /// `AV_CODEC_ID_XWD` — X Window Dump image.
    Xwd,
    /// `AV_CODEC_ID_XPM` — X PixMap image.
    Xpm,
    /// `AV_CODEC_ID_GIF` — CompuServe GIF.
    Gif,
    /// `AV_CODEC_ID_PNG` — Portable Network Graphics.
    Png,
    /// `AV_CODEC_ID_VP8` — On2 / Google VP8 video.
    Vp8,
    /// `AV_CODEC_ID_VP9` — Google VP9 video.
    Vp9,
    /// `AV_CODEC_ID_AV1` — Alliance for Open Media AV1 video.
    Av1,
    /// `AV_CODEC_ID_OPUS` — Opus audio.
    Opus,
    /// `AV_CODEC_ID_VORBIS` — Vorbis audio.
    Vorbis,
}

impl CodecId {
    /// `avcodec_get_name` subset.
    pub const fn name(self) -> &'static str {
        match self {
            CodecId::None => "none",
            CodecId::Rawvideo => "rawvideo",
            CodecId::WrappedAvframe => "wrapped_avframe",
            CodecId::PcmU8 => "pcm_u8",
            CodecId::PcmS16le => "pcm_s16le",
            CodecId::PcmS16be => "pcm_s16be",
            CodecId::PcmS24le => "pcm_s24le",
            CodecId::PcmS24be => "pcm_s24be",
            CodecId::PcmS32le => "pcm_s32le",
            CodecId::PcmS32be => "pcm_s32be",
            CodecId::PcmF32le => "pcm_f32le",
            CodecId::PcmF32be => "pcm_f32be",
            CodecId::PcmF64le => "pcm_f64le",
            CodecId::PcmF64be => "pcm_f64be",
            CodecId::PcmAlaw => "pcm_alaw",
            CodecId::PcmMulaw => "pcm_mulaw",
            CodecId::Mp1 => "mp1",
            CodecId::Mp2 => "mp2",
            CodecId::Mp3 => "mp3",
            CodecId::Aac => "aac",
            CodecId::Flac => "flac",
            CodecId::Ac3 => "ac3",
            CodecId::G728 => "g728",
            CodecId::DsdLsbf => "dsd_lsbf",
            CodecId::DsdMsbf => "dsd_msbf",
            CodecId::DsdLsbfPlanar => "dsd_lsbf_planar",
            CodecId::DsdMsbfPlanar => "dsd_msbf_planar",
            CodecId::Adpcm4xm => "adpcm_4xm",
            CodecId::AdpcmAfc => "adpcm_afc",
            CodecId::AdpcmAgm => "adpcm_agm",
            CodecId::AdpcmAica => "adpcm_aica",
            CodecId::AdpcmArgo => "adpcm_argo",
            CodecId::AdpcmCircus => "adpcm_circus",
            CodecId::AdpcmCt => "adpcm_ct",
            CodecId::AdpcmDtk => "adpcm_dtk",
            CodecId::AdpcmEa => "adpcm_ea",
            CodecId::AdpcmEaMaxisXa => "adpcm_ea_maxis_xa",
            CodecId::AdpcmEaR1 => "adpcm_ea_r1",
            CodecId::AdpcmEaR2 => "adpcm_ea_r2",
            CodecId::AdpcmEaR3 => "adpcm_ea_r3",
            CodecId::AdpcmEaXas => "adpcm_ea_xas",
            CodecId::AdpcmImaAcorn => "adpcm_ima_acorn",
            CodecId::AdpcmImaAlp => "adpcm_ima_alp",
            CodecId::AdpcmImaAmv => "adpcm_ima_amv",
            CodecId::AdpcmImaApc => "adpcm_ima_apc",
            CodecId::AdpcmImaApm => "adpcm_ima_apm",
            CodecId::AdpcmImaCitrix => "adpcm_ima_citrix",
            CodecId::AdpcmImaCunning => "adpcm_ima_cunning",
            CodecId::AdpcmImaDat4 => "adpcm_ima_dat4",
            CodecId::AdpcmImaDk3 => "adpcm_ima_dk3",
            CodecId::AdpcmImaDk4 => "adpcm_ima_dk4",
            CodecId::AdpcmImaEaEacs => "adpcm_ima_ea_eacs",
            CodecId::AdpcmImaEaSead => "adpcm_ima_ea_sead",
            CodecId::AdpcmImaEscape => "adpcm_ima_escape",
            CodecId::AdpcmImaHvqm2 => "adpcm_ima_hvqm2",
            CodecId::AdpcmImaHvqm4 => "adpcm_ima_hvqm4",
            CodecId::AdpcmImaIss => "adpcm_ima_iss",
            CodecId::AdpcmImaMagix => "adpcm_ima_magix",
            CodecId::AdpcmImaMoflex => "adpcm_ima_moflex",
            CodecId::AdpcmImaMtf => "adpcm_ima_mtf",
            CodecId::AdpcmImaOki => "adpcm_ima_oki",
            CodecId::AdpcmImaPda => "adpcm_ima_pda",
            CodecId::AdpcmImaQt => "adpcm_ima_qt",
            CodecId::AdpcmImaRad => "adpcm_ima_rad",
            CodecId::AdpcmImaSmjpeg => "adpcm_ima_smjpeg",
            CodecId::AdpcmImaSsi => "adpcm_ima_ssi",
            CodecId::AdpcmImaWav => "adpcm_ima_wav",
            CodecId::AdpcmImaWs => "adpcm_ima_ws",
            CodecId::AdpcmImaXbox => "adpcm_ima_xbox",
            CodecId::AdpcmMs => "adpcm_ms",
            CodecId::AdpcmMtaf => "adpcm_mtaf",
            CodecId::AdpcmN64 => "adpcm_n64",
            CodecId::AdpcmPsx => "adpcm_psx",
            CodecId::AdpcmPsxc => "adpcm_psxc",
            CodecId::AdpcmRhetorex => "adpcm_rhetorex",
            CodecId::AdpcmSanyo => "adpcm_sanyo",
            CodecId::AdpcmSbpro2 => "adpcm_sbpro_2",
            CodecId::AdpcmSbpro3 => "adpcm_sbpro_3",
            CodecId::AdpcmSbpro4 => "adpcm_sbpro_4",
            CodecId::AdpcmSwf => "adpcm_swf",
            CodecId::AdpcmThp => "adpcm_thp",
            CodecId::AdpcmThpLe => "adpcm_thp_le",
            CodecId::AdpcmXa => "adpcm_xa",
            CodecId::AdpcmXmd => "adpcm_xmd",
            CodecId::AdpcmYamaha => "adpcm_yamaha",
            CodecId::AdpcmZork => "adpcm_zork",
            CodecId::H264 => "h264",
            CodecId::Mpeg1video => "mpeg1video",
            CodecId::Mpeg2video => "mpeg2video",
            CodecId::Mjpeg => "mjpeg",
            CodecId::Pbm => "pbm",
            CodecId::Pgm => "pgm",
            CodecId::Pgmyuv => "pgmyuv",
            CodecId::Ppm => "ppm",
            CodecId::Pam => "pam",
            CodecId::Pfm => "pfm",
            CodecId::Bmp => "bmp",
            CodecId::Targa => "targa",
            CodecId::Qoi => "qoi",
            CodecId::Sgi => "sgi",
            CodecId::Pcx => "pcx",
            CodecId::Sunrast => "sunrast",
            CodecId::Xwd => "xwd",
            CodecId::Xpm => "xpm",
            CodecId::Gif => "gif",
            CodecId::Png => "png",
            CodecId::Vp8 => "vp8",
            CodecId::Vp9 => "vp9",
            CodecId::Av1 => "av1",
            CodecId::Opus => "opus",
            CodecId::Vorbis => "vorbis",
        }
    }

    /// Lookup by canonical FFmpeg codec name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "rawvideo" => Some(CodecId::Rawvideo),
            "pcm_u8" => Some(CodecId::PcmU8),
            "pcm_s16le" => Some(CodecId::PcmS16le),
            "pcm_s16be" => Some(CodecId::PcmS16be),
            "pcm_s24le" => Some(CodecId::PcmS24le),
            "pcm_s24be" => Some(CodecId::PcmS24be),
            "pcm_s32le" => Some(CodecId::PcmS32le),
            "pcm_s32be" => Some(CodecId::PcmS32be),
            "pcm_f32le" => Some(CodecId::PcmF32le),
            "pcm_f32be" => Some(CodecId::PcmF32be),
            "pcm_f64le" => Some(CodecId::PcmF64le),
            "pcm_f64be" => Some(CodecId::PcmF64be),
            "pcm_alaw" => Some(CodecId::PcmAlaw),
            "pcm_mulaw" => Some(CodecId::PcmMulaw),
            "mp1" => Some(CodecId::Mp1),
            "mp2" => Some(CodecId::Mp2),
            "mp3" => Some(CodecId::Mp3),
            "aac" => Some(CodecId::Aac),
            "flac" => Some(CodecId::Flac),
            "ac3" => Some(CodecId::Ac3),
            "g728" => Some(CodecId::G728),
            "dsd_lsbf" => Some(CodecId::DsdLsbf),
            "dsd_msbf" => Some(CodecId::DsdMsbf),
            "dsd_lsbf_planar" => Some(CodecId::DsdLsbfPlanar),
            "dsd_msbf_planar" => Some(CodecId::DsdMsbfPlanar),
            "adpcm_4xm" => Some(CodecId::Adpcm4xm),
            "adpcm_afc" => Some(CodecId::AdpcmAfc),
            "adpcm_agm" => Some(CodecId::AdpcmAgm),
            "adpcm_aica" => Some(CodecId::AdpcmAica),
            "adpcm_argo" => Some(CodecId::AdpcmArgo),
            "adpcm_circus" => Some(CodecId::AdpcmCircus),
            "adpcm_ct" => Some(CodecId::AdpcmCt),
            "adpcm_dtk" => Some(CodecId::AdpcmDtk),
            "adpcm_ea" => Some(CodecId::AdpcmEa),
            "adpcm_ea_maxis_xa" => Some(CodecId::AdpcmEaMaxisXa),
            "adpcm_ea_r1" => Some(CodecId::AdpcmEaR1),
            "adpcm_ea_r2" => Some(CodecId::AdpcmEaR2),
            "adpcm_ea_r3" => Some(CodecId::AdpcmEaR3),
            "adpcm_ea_xas" => Some(CodecId::AdpcmEaXas),
            "adpcm_ima_acorn" => Some(CodecId::AdpcmImaAcorn),
            "adpcm_ima_alp" => Some(CodecId::AdpcmImaAlp),
            "adpcm_ima_amv" => Some(CodecId::AdpcmImaAmv),
            "adpcm_ima_apc" => Some(CodecId::AdpcmImaApc),
            "adpcm_ima_apm" => Some(CodecId::AdpcmImaApm),
            "adpcm_ima_citrix" => Some(CodecId::AdpcmImaCitrix),
            "adpcm_ima_cunning" => Some(CodecId::AdpcmImaCunning),
            "adpcm_ima_dat4" => Some(CodecId::AdpcmImaDat4),
            "adpcm_ima_dk3" => Some(CodecId::AdpcmImaDk3),
            "adpcm_ima_dk4" => Some(CodecId::AdpcmImaDk4),
            "adpcm_ima_ea_eacs" => Some(CodecId::AdpcmImaEaEacs),
            "adpcm_ima_ea_sead" => Some(CodecId::AdpcmImaEaSead),
            "adpcm_ima_escape" => Some(CodecId::AdpcmImaEscape),
            "adpcm_ima_hvqm2" => Some(CodecId::AdpcmImaHvqm2),
            "adpcm_ima_hvqm4" => Some(CodecId::AdpcmImaHvqm4),
            "adpcm_ima_iss" => Some(CodecId::AdpcmImaIss),
            "adpcm_ima_magix" => Some(CodecId::AdpcmImaMagix),
            "adpcm_ima_moflex" => Some(CodecId::AdpcmImaMoflex),
            "adpcm_ima_mtf" => Some(CodecId::AdpcmImaMtf),
            "adpcm_ima_oki" => Some(CodecId::AdpcmImaOki),
            "adpcm_ima_pda" => Some(CodecId::AdpcmImaPda),
            "adpcm_ima_qt" => Some(CodecId::AdpcmImaQt),
            "adpcm_ima_rad" => Some(CodecId::AdpcmImaRad),
            "adpcm_ima_smjpeg" => Some(CodecId::AdpcmImaSmjpeg),
            "adpcm_ima_ssi" => Some(CodecId::AdpcmImaSsi),
            "adpcm_ima_wav" => Some(CodecId::AdpcmImaWav),
            "adpcm_ima_ws" => Some(CodecId::AdpcmImaWs),
            "adpcm_ima_xbox" => Some(CodecId::AdpcmImaXbox),
            "adpcm_ms" => Some(CodecId::AdpcmMs),
            "adpcm_mtaf" => Some(CodecId::AdpcmMtaf),
            "adpcm_n64" => Some(CodecId::AdpcmN64),
            "adpcm_psx" => Some(CodecId::AdpcmPsx),
            "adpcm_psxc" => Some(CodecId::AdpcmPsxc),
            "adpcm_rhetorex" => Some(CodecId::AdpcmRhetorex),
            "adpcm_sanyo" => Some(CodecId::AdpcmSanyo),
            "adpcm_sbpro_2" => Some(CodecId::AdpcmSbpro2),
            "adpcm_sbpro_3" => Some(CodecId::AdpcmSbpro3),
            "adpcm_sbpro_4" => Some(CodecId::AdpcmSbpro4),
            "adpcm_swf" => Some(CodecId::AdpcmSwf),
            "adpcm_thp" => Some(CodecId::AdpcmThp),
            "adpcm_thp_le" => Some(CodecId::AdpcmThpLe),
            "adpcm_xa" => Some(CodecId::AdpcmXa),
            "adpcm_xmd" => Some(CodecId::AdpcmXmd),
            "adpcm_yamaha" => Some(CodecId::AdpcmYamaha),
            "adpcm_zork" => Some(CodecId::AdpcmZork),
            "h264" => Some(CodecId::H264),
            "mpeg1video" => Some(CodecId::Mpeg1video),
            "mpeg2video" => Some(CodecId::Mpeg2video),
            "mjpeg" | "jpeg" | "jpg" => Some(CodecId::Mjpeg),
            "pbm" => Some(CodecId::Pbm),
            "pgm" => Some(CodecId::Pgm),
            "pgmyuv" => Some(CodecId::Pgmyuv),
            "ppm" => Some(CodecId::Ppm),
            "pam" => Some(CodecId::Pam),
            "pfm" => Some(CodecId::Pfm),
            "bmp" => Some(CodecId::Bmp),
            "targa" | "tga" => Some(CodecId::Targa),
            "qoi" => Some(CodecId::Qoi),
            "sgi" => Some(CodecId::Sgi),
            "pcx" => Some(CodecId::Pcx),
            "sunrast" => Some(CodecId::Sunrast),
            "xwd" => Some(CodecId::Xwd),
            "xpm" => Some(CodecId::Xpm),
            "gif" => Some(CodecId::Gif),
            "png" => Some(CodecId::Png),
            "vp8" => Some(CodecId::Vp8),
            "vp9" => Some(CodecId::Vp9),
            "av1" => Some(CodecId::Av1),
            "opus" => Some(CodecId::Opus),
            "vorbis" => Some(CodecId::Vorbis),
            _ => None,
        }
    }

    /// True for still/sequence image codecs handled by the image codec suite.
    pub const fn is_image(self) -> bool {
        matches!(
            self,
            CodecId::Mjpeg
                | CodecId::Pbm
                | CodecId::Pgm
                | CodecId::Pgmyuv
                | CodecId::Ppm
                | CodecId::Pam
                | CodecId::Pfm
                | CodecId::Bmp
                | CodecId::Targa
                | CodecId::Qoi
                | CodecId::Sgi
                | CodecId::Pcx
                | CodecId::Sunrast
                | CodecId::Xwd
                | CodecId::Xpm
                | CodecId::Gif
                | CodecId::Png
        )
    }

    /// True for any of the 59 ADPCM decoder codecs handled by `adpcm.rs`.
    pub const fn is_adpcm(self) -> bool {
        matches!(
            self,
            CodecId::Adpcm4xm
                | CodecId::AdpcmAfc
                | CodecId::AdpcmAgm
                | CodecId::AdpcmAica
                | CodecId::AdpcmArgo
                | CodecId::AdpcmCircus
                | CodecId::AdpcmCt
                | CodecId::AdpcmDtk
                | CodecId::AdpcmEa
                | CodecId::AdpcmEaMaxisXa
                | CodecId::AdpcmEaR1
                | CodecId::AdpcmEaR2
                | CodecId::AdpcmEaR3
                | CodecId::AdpcmEaXas
                | CodecId::AdpcmImaAcorn
                | CodecId::AdpcmImaAlp
                | CodecId::AdpcmImaAmv
                | CodecId::AdpcmImaApc
                | CodecId::AdpcmImaApm
                | CodecId::AdpcmImaCitrix
                | CodecId::AdpcmImaCunning
                | CodecId::AdpcmImaDat4
                | CodecId::AdpcmImaDk3
                | CodecId::AdpcmImaDk4
                | CodecId::AdpcmImaEaEacs
                | CodecId::AdpcmImaEaSead
                | CodecId::AdpcmImaEscape
                | CodecId::AdpcmImaHvqm2
                | CodecId::AdpcmImaHvqm4
                | CodecId::AdpcmImaIss
                | CodecId::AdpcmImaMagix
                | CodecId::AdpcmImaMoflex
                | CodecId::AdpcmImaMtf
                | CodecId::AdpcmImaOki
                | CodecId::AdpcmImaPda
                | CodecId::AdpcmImaQt
                | CodecId::AdpcmImaRad
                | CodecId::AdpcmImaSmjpeg
                | CodecId::AdpcmImaSsi
                | CodecId::AdpcmImaWav
                | CodecId::AdpcmImaWs
                | CodecId::AdpcmImaXbox
                | CodecId::AdpcmMs
                | CodecId::AdpcmMtaf
                | CodecId::AdpcmN64
                | CodecId::AdpcmPsx
                | CodecId::AdpcmPsxc
                | CodecId::AdpcmRhetorex
                | CodecId::AdpcmSanyo
                | CodecId::AdpcmSbpro2
                | CodecId::AdpcmSbpro3
                | CodecId::AdpcmSbpro4
                | CodecId::AdpcmSwf
                | CodecId::AdpcmThp
                | CodecId::AdpcmThpLe
                | CodecId::AdpcmXa
                | CodecId::AdpcmXmd
                | CodecId::AdpcmYamaha
                | CodecId::AdpcmZork
        )
    }

    /// True for any of the 4 DSD codecs handled by `dsd.rs`.
    pub const fn is_dsd(self) -> bool {
        matches!(
            self,
            CodecId::DsdLsbf | CodecId::DsdMsbf | CodecId::DsdLsbfPlanar | CodecId::DsdMsbfPlanar
        )
    }
}

/// `enum AVFieldOrder`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FieldOrder {
    #[default]
    Unknown,
    Progressive,
    /// Top field coded first, top displayed first.
    Tt,
    /// Bottom field coded and displayed first.
    Bb,
    /// Bottom coded first, top displayed first.
    Tb,
    /// Top coded first, bottom displayed first.
    Bt,
}

/// `AVCodecParameters` — video + audio subset (`codec_par.h:49`).
#[derive(Debug, Clone)]
pub struct CodecParameters {
    pub codec_type: MediaType,
    pub codec_id: CodecId,
    /// Pixel format (`codecpar->format`, an `AVPixelFormat` for video).
    pub format: PixelFormat,
    pub width: u32,
    pub height: u32,
    /// `AVRational 0/1` when unspecified.
    pub sample_aspect_ratio: Rational,
    /// `AVRational 0/1` when unspecified (fields != frames).
    pub framerate: Rational,
    pub field_order: FieldOrder,
    pub color_range: ColorRange,
    pub color_primaries: ColorPrimaries,
    pub color_trc: ColorTrc,
    pub color_space: ColorSpace,
    pub chroma_location: ChromaLocation,
    /// Bits per second, 0 when unknown.
    pub bit_rate: i64,
    /// `bits_per_coded_sample` (WAV `wBitsPerSample`, ADPCM nibble/bit depth, etc.).
    pub bits_per_coded_sample: i32,
    /// `sample_rate`.
    pub sample_rate: i32,
    /// `ch_layout`.
    pub ch_layout: crate::util::channel_layout::ChannelLayout,
    /// `format` for audio — the `AVSampleFormat`.
    pub sample_fmt: crate::util::samplefmt::SampleFormat,
    /// `block_align` — bytes per packet/block.
    pub block_align: i32,
    /// `frame_size` — samples per packet.
    pub frame_size: i32,
    /// `extradata` — codec-specific header bytes.
    pub extradata: Vec<u8>,
    /// `coded_side_data` (`AVCodecParameters.coded_side_data`).
    pub coded_side_data: Vec<crate::codec::packet::PacketSideData>,
}

impl Default for CodecParameters {
    fn default() -> Self {
        CodecParameters {
            codec_type: MediaType::Unknown,
            codec_id: CodecId::None,
            format: PixelFormat::Gray8,
            width: 0,
            height: 0,
            sample_aspect_ratio: Rational::UNKNOWN,
            framerate: Rational::UNKNOWN,
            field_order: FieldOrder::Unknown,
            color_range: ColorRange::Unspecified,
            color_primaries: ColorPrimaries::Unspecified,
            color_trc: ColorTrc::Unspecified,
            color_space: ColorSpace::Unspecified,
            chroma_location: ChromaLocation::Unspecified,
            bit_rate: 0,
            bits_per_coded_sample: 0,
            sample_rate: 0,
            ch_layout: crate::util::channel_layout::ChannelLayout::default(),
            sample_fmt: crate::util::samplefmt::SampleFormat::S16,
            block_align: 0,
            frame_size: 0,
            extradata: Vec::new(),
            coded_side_data: Vec::new(),
        }
    }
}

impl CodecParameters {
    /// `av_packet_side_data_get(par->coded_side_data, ...)`.
    pub fn get_coded_side_data(
        &self,
        kind: crate::codec::packet::PacketSideDataType,
    ) -> Option<&[u8]> {
        self.coded_side_data
            .iter()
            .find(|sd| sd.kind == kind)
            .map(|sd| sd.data.as_slice())
    }

    /// Add or replace an entry in `coded_side_data`.
    pub fn set_coded_side_data(
        &mut self,
        kind: crate::codec::packet::PacketSideDataType,
        data: Vec<u8>,
    ) {
        if let Some(existing) = self.coded_side_data.iter_mut().find(|sd| sd.kind == kind) {
            existing.data = data;
        } else {
            self.coded_side_data
                .push(crate::codec::packet::PacketSideData { kind, data });
        }
    }

    /// `av_packet_side_data_remove(par->coded_side_data, ...)`.
    pub fn remove_coded_side_data(&mut self, kind: crate::codec::packet::PacketSideDataType) {
        self.coded_side_data.retain(|sd| sd.kind != kind);
    }
}
