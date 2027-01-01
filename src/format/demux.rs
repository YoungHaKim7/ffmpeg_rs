//! Demuxer registry — port of `libavformat/demux.h` (`FFInputFormat`) and
//! the static list in `demuxer_list.c`.
//!
//! C keeps a public metadata struct (`AVInputFormat`) plus a hidden vtable
//! (`FFInputFormat` with `read_probe`/`read_header`/`read_packet`). Rust
//! folds both into one [`InputFormat`] row: metadata plus two constructor
//! hooks, one plain and one fed demuxer options (the AVOptions of the C
//! priv_data class, typed here instead).

use crate::{
    codec::{packet::Packet, params::CodecId},
    fferror::Result,
    util::{pixfmt::PixelFormat, rational::Rational},
};

use super::{Stream, image2::Image2DemuxOptions, io::IoContext};

/// `AVPROBE_SCORE_MAX`.
pub const PROBE_SCORE_MAX: u32 = 100;

/// The demuxer list (a hand-maintained `demuxer_list.c`).
pub static INPUT_FORMATS: &[InputFormat] = &[
    InputFormat {
        name: "yuv4mpegpipe",
        long_name: "YUV4MPEG pipe",
        extensions: &["y4m"],
        no_file: false,
        probe: Some(super::y4m::probe),
        make: |_| Box::new(super::y4m::Y4mDemuxer::new()),
    },
    InputFormat {
        name: "rawvideo",
        long_name: "raw video",
        extensions: &["yuv", "rgb"],
        no_file: false,
        // C marks rawvideo as not auto-detectable: every file would match.
        probe: None,
        make: |opts| Box::new(super::rawvideo::RawVideoDemuxer::new(&opts.raw_video)),
    },
    InputFormat {
        name: "wav",
        long_name: "WAV / WAVE (Waveform Audio)",
        extensions: &["wav"],
        no_file: false,
        probe: Some(super::wav::probe),
        make: |_| Box::new(super::wav::WavDemuxer::new()),
    },
    InputFormat {
        name: "mp3",
        long_name: "MP3 (MPEG audio layer 3)",
        extensions: &["mp3"],
        no_file: false,
        probe: Some(super::mp3::probe),
        make: |_| Box::new(super::mp3::Mp3Demuxer::new()),
    },
    InputFormat {
        name: "aac",
        long_name: "raw ADTS AAC (Advanced Audio Coding)",
        extensions: &["aac"],
        no_file: false,
        probe: Some(super::aac::probe),
        make: |_| Box::new(super::aac::AdtsDemuxer::new()),
    },
    InputFormat {
        name: "flac",
        long_name: "raw FLAC",
        extensions: &["flac"],
        no_file: false,
        probe: Some(super::flac::probe),
        make: |_| Box::new(super::flac::FlacDemuxer::new()),
    },
    InputFormat {
        name: "ac3",
        long_name: "raw AC-3",
        extensions: &["ac3"],
        no_file: false,
        probe: Some(super::ac3::probe),
        make: |_| Box::new(super::ac3::Ac3Demuxer::new()),
    },
    InputFormat {
        name: "g728",
        long_name: "raw G.728",
        extensions: &["g728"],
        no_file: false,
        probe: None,
        make: |_| Box::new(super::g728::G728Demuxer::new()),
    },
    InputFormat {
        name: "dsf",
        long_name: "DSD Stream File (DSF)",
        extensions: &["dsf"],
        no_file: false,
        probe: Some(super::dsf::probe),
        make: |_| Box::new(super::dsf::DsfDemuxer::new()),
    },
    InputFormat {
        name: "sacd",
        long_name: "Super Audio CD (SACD)",
        extensions: &["iso"],
        no_file: false,
        probe: Some(super::sacd::probe),
        make: |_| Box::new(super::sacd::SacdDemuxer::new()),
    },
    InputFormat {
        name: "h264",
        long_name: "raw H.264 video",
        extensions: &["h264", "264", "h26l"],
        no_file: false,
        probe: Some(super::h264::probe),
        make: |_| Box::new(super::h264::H264Demuxer::new()),
    },
    InputFormat {
        name: "mpegvideo",
        long_name: "raw MPEG-1/2 video",
        extensions: &["m1v", "m2v", "mpeg", "mpg"],
        no_file: false,
        probe: Some(super::mpegvideo::probe),
        make: |_| Box::new(super::mpegvideo::MpegVideoDemuxer::new()),
    },
    InputFormat {
        name: "mov,mp4,m4a,3gp,3g2,mj2",
        long_name: "QuickTime / MOV / MP4",
        extensions: &["mp4", "mov", "m4a", "m4v", "3gp", "3g2"],
        no_file: false,
        probe: Some(super::mov::probe),
        make: |_| Box::new(super::mov::MovDemuxer::new()),
    },
    InputFormat {
        name: "nut",
        long_name: "NUT",
        extensions: &["nut"],
        no_file: false,
        probe: Some(super::nut::probe),
        make: |_| Box::new(super::nut::NutDemuxer::new()),
    },
    InputFormat {
        name: "gif",
        long_name: "CompuServe Graphics Interchange Format (GIF)",
        extensions: &["gif"],
        no_file: false,
        probe: Some(super::gif::probe),
        make: |_| Box::new(super::gif::GifDemuxer::new()),
    },
    InputFormat {
        name: "ivf",
        long_name: "On2 IVF",
        extensions: &["ivf"],
        no_file: false,
        probe: Some(super::ivf::probe),
        make: |_| Box::new(super::ivf::IvfDemuxer::new()),
    },
    InputFormat {
        name: "matroska,webm",
        long_name: "Matroska / WebM",
        extensions: &["mkv", "mk3d", "mka", "mks", "webm"],
        no_file: false,
        probe: Some(super::matroska::probe),
        make: |_| Box::new(super::matroska::MatroskaDemuxer::new()),
    },
    // ---- image2 + image pipe demuxers (img2dec.c) -------------------------
    InputFormat {
        name: "image2",
        long_name: "image2 sequence",
        extensions: &[],
        no_file: true,
        probe: None,
        make: |opts| Box::new(super::image2::Image2Demuxer::new(&opts.image2)),
    },
    InputFormat {
        name: "image2pipe",
        long_name: "piped image2 sequence",
        extensions: &[],
        no_file: false,
        probe: None,
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::None,
                None,
            ))
        },
    },
    InputFormat {
        name: "bmp_pipe",
        long_name: "piped bmp sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::bmp_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Bmp,
                None,
            ))
        },
    },
    InputFormat {
        name: "gif_pipe",
        long_name: "piped gif sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::gif_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Gif,
                Some(crate::codec::video::image::gif::split_gif_pipe_frames),
            ))
        },
    },
    InputFormat {
        name: "mjpeg",
        long_name: "raw MJPEG video",
        extensions: &["mjpg", "mjpeg", "mpo"],
        no_file: false,
        probe: Some(super::image2::mjpeg_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Mjpeg,
                Some(crate::codec::video::image::mjpeg::split_mjpeg_frames),
            ))
        },
    },
    InputFormat {
        name: "jpeg_pipe",
        long_name: "piped jpeg sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::jpeg_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Mjpeg,
                Some(crate::codec::video::image::mjpeg::split_mjpeg_frames),
            ))
        },
    },
    InputFormat {
        name: "pam_pipe",
        long_name: "piped pam sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::pam_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Pam,
                None,
            ))
        },
    },
    InputFormat {
        name: "pbm_pipe",
        long_name: "piped pbm sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::pbm_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Pbm,
                None,
            ))
        },
    },
    InputFormat {
        name: "pcx_pipe",
        long_name: "piped pcx sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::pcx_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Pcx,
                None,
            ))
        },
    },
    InputFormat {
        name: "pfm_pipe",
        long_name: "piped pfm sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::pfm_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Pfm,
                None,
            ))
        },
    },
    InputFormat {
        name: "pgm_pipe",
        long_name: "piped pgm sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::pgm_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Pgm,
                None,
            ))
        },
    },
    InputFormat {
        name: "pgmyuv_pipe",
        long_name: "piped pgmyuv sequence",
        extensions: &[],
        no_file: false,
        probe: None,
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Pgmyuv,
                None,
            ))
        },
    },
    InputFormat {
        name: "png_pipe",
        long_name: "piped png sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::png_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Png,
                Some(crate::codec::video::image::png::split_png_frames),
            ))
        },
    },
    InputFormat {
        name: "ppm_pipe",
        long_name: "piped ppm sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::ppm_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Ppm,
                None,
            ))
        },
    },
    InputFormat {
        name: "qoi_pipe",
        long_name: "piped qoi sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::qoi_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Qoi,
                None,
            ))
        },
    },
    InputFormat {
        name: "sgi_pipe",
        long_name: "piped sgi sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::sgi_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Sgi,
                None,
            ))
        },
    },
    InputFormat {
        name: "sunrast_pipe",
        long_name: "piped sunrast sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::sunrast_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Sunrast,
                None,
            ))
        },
    },
    InputFormat {
        name: "xpm_pipe",
        long_name: "piped xpm sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::xpm_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Xpm,
                None,
            ))
        },
    },
    InputFormat {
        name: "xwd_pipe",
        long_name: "piped xwd sequence",
        extensions: &[],
        no_file: false,
        probe: Some(super::image2::xwd_probe),
        make: |opts| {
            Box::new(super::image2::Image2PipeDemuxer::new(
                &opts.image2,
                CodecId::Xwd,
                None,
            ))
        },
    },
];

/// The demuxer vtable (`FFInputFormat` callbacks).
pub trait Demuxer {
    /// `read_header` — parse the stream header, return the primary stream
    /// description (single-stream demuxers implement this).
    fn read_header(&mut self, io: &mut IoContext) -> Result<Stream>;

    /// `read_header_streams` — multi-stream containers (e.g. Matroska/WebM)
    /// override this to return all parsed streams.
    fn read_header_streams(&mut self, io: &mut IoContext) -> Result<Vec<Stream>> {
        Ok(vec![self.read_header(io)?])
    }

    /// `read_packet` — next packet or `Err(Error::Eof)`.
    fn read_packet(&mut self, io: &mut IoContext) -> Result<Packet>;
}

/// Options only the rawvideo demuxer consumes (its AVOptions
/// `pixel_format`/`video_size`/`framerate`, rawvideodec.c:211-227, typed).
#[derive(Debug, Clone)]
pub struct RawVideoDemuxOptions {
    pub pixel_format: PixelFormat,
    /// Required — C's `av_image_check_size` rejects 0x0.
    pub video_size: Option<(u32, u32)>,
    pub framerate: Rational,
}

impl Default for RawVideoDemuxOptions {
    fn default() -> Self {
        // C defaults: pix_fmt YUV420P, framerate 25, size unset.
        RawVideoDemuxOptions {
            pixel_format: PixelFormat::Yuv420p,
            video_size: None,
            framerate: Rational::new(25, 1),
        }
    }
}

/// Demuxer-specific options bucket (the union of every demuxer's AVOptions).
#[derive(Debug, Clone, Default)]
pub struct DemuxOptions {
    pub raw_video: RawVideoDemuxOptions,
    pub image2: Image2DemuxOptions,
}

/// `FFInputFormat` — one row of the demuxer registry.
pub struct InputFormat {
    /// `p.name` — what `-f` expects.
    pub name: &'static str,
    pub long_name: &'static str,
    /// `p.extensions` split on ','.
    pub extensions: &'static [&'static str],
    /// `AVFMT_NOFILE` — demuxer manages its own file I/O (e.g. `image2`).
    pub no_file: bool,
    /// `read_probe`; `None` = C's "must be forced with -f" (rawvideo).
    pub probe: Option<fn(&[u8]) -> u32>,
    /// `read_header` + `read_packet` owner.
    pub make: fn(&DemuxOptions) -> Box<dyn Demuxer>,
}

/// `av_find_input_format` — registry lookup by `-f` name.
pub fn find_input_format(name: &str) -> Option<&'static InputFormat> {
    INPUT_FORMATS.iter().find(|f| f.name == name)
}

/// Format detection by file extension (`av_match_ext` path in
/// `avformat_open_input`).
pub fn find_input_format_by_extension(url: &str) -> Option<&'static InputFormat> {
    let ext = url.rsplit('.').next()?;
    if ext.len() == url.len() {
        return None;
    }
    INPUT_FORMATS
        .iter()
        .find(|f| f.extensions.iter().any(|e| e.eq_ignore_ascii_case(ext)))
}
