//! Muxer registry — port of `libavformat/mux.h` (`FFOutputFormat`) and the
//! static list in `muxer_list.c`.

use crate::{
    codec::{packet::Packet, params::CodecId},
    fferror::Result,
};

use super::{Stream, image2::Image2MuxOptions, io::IoContext};

/// Muxer-specific options bucket (AVOptions for muxers).
#[derive(Debug, Clone, Default)]
pub struct MuxOptions {
    pub image2: Image2MuxOptions,
}

/// The muxer list.
pub static OUTPUT_FORMATS: &[OutputFormat] = &[
    OutputFormat {
        name: "yuv4mpegpipe",
        long_name: "YUV4MPEG pipe",
        extensions: &["y4m"],
        no_file: false,
        video_codec: CodecId::Rawvideo,
        make: |_| Box::new(super::y4m::Y4mMuxer::new()),
    },
    OutputFormat {
        name: "rawvideo",
        long_name: "raw video",
        extensions: &["yuv", "rgb"],
        no_file: false,
        video_codec: CodecId::Rawvideo,
        make: |_| Box::new(super::rawvideo::RawVideoMuxer),
    },
    OutputFormat {
        name: "wav",
        long_name: "WAV / WAVE (Waveform Audio)",
        extensions: &["wav"],
        no_file: false,
        video_codec: CodecId::None,
        make: |_| Box::new(super::wav::WavMuxer::new()),
    },
    OutputFormat {
        name: "dsf",
        long_name: "DSD Stream File (DSF)",
        extensions: &["dsf"],
        no_file: false,
        video_codec: CodecId::None,
        make: |_| Box::new(super::dsf::DsfMuxer::new()),
    },
    OutputFormat {
        name: "nut",
        long_name: "NUT",
        extensions: &["nut"],
        no_file: false,
        video_codec: CodecId::None,
        make: |_| Box::new(super::nut::NutMuxer::new()),
    },
    OutputFormat {
        name: "gif",
        long_name: "CompuServe Graphics Interchange Format (GIF)",
        extensions: &["gif"],
        no_file: false,
        video_codec: CodecId::Gif,
        make: |_| Box::new(super::gif::GifMuxer::new()),
    },
    OutputFormat {
        name: "ivf",
        long_name: "On2 IVF",
        extensions: &["ivf"],
        no_file: false,
        video_codec: CodecId::Vp8,
        make: |_| Box::new(super::ivf::IvfMuxer::new()),
    },
    OutputFormat {
        name: "image2",
        long_name: "image2 sequence",
        extensions: super::image2::IMAGE2_MUX_EXTENSIONS,
        no_file: true,
        video_codec: CodecId::Mjpeg,
        make: |opts| Box::new(super::image2::Image2Muxer::new(opts.image2.clone())),
    },
    OutputFormat {
        name: "image2pipe",
        long_name: "piped image2 sequence",
        extensions: &[],
        no_file: false,
        video_codec: CodecId::Mjpeg,
        make: |_| Box::new(super::image2::Image2PipeMuxer),
    },
];

/// `FFOutputFormat` — one row of the muxer registry.
pub struct OutputFormat {
    pub name: &'static str,
    pub long_name: &'static str,
    pub extensions: &'static [&'static str],
    /// `AVFMT_NOFILE` — muxer opens per-frame files itself (`image2`).
    pub no_file: bool,
    /// `p.video_codec` — what the muxer expects to be fed.
    pub video_codec: CodecId,
    pub make: fn(&MuxOptions) -> Box<dyn Muxer>,
}

/// The muxer vtable (`FFOutputFormat` callbacks).
pub trait Muxer {
    /// `init` — validate streams before writing (y4m_init's codec/format
    /// gate).
    fn init(&mut self, streams: &[Stream]) -> Result<()>;

    /// `write_header`.
    fn write_header(&mut self, io: &mut IoContext, streams: &[Stream]) -> Result<()>;

    /// `write_packet`.
    fn write_packet(&mut self, io: &mut IoContext, streams: &[Stream], pkt: &Packet) -> Result<()>;

    /// `write_trailer` — default: nothing (raw formats have no trailer).
    fn write_trailer(&mut self, _io: &mut IoContext, _streams: &[Stream]) -> Result<()> {
        Ok(())
    }
}

/// `av_guess_format` by `-f` name.
pub fn find_output_format(name: &str) -> Option<&'static OutputFormat> {
    OUTPUT_FORMATS.iter().find(|f| f.name == name)
}

/// `av_guess_format(NULL, filename, NULL)` — extension match.
pub fn find_output_format_by_extension(url: &str) -> Option<&'static OutputFormat> {
    let ext = url.rsplit('.').next()?;
    if ext.len() == url.len() {
        return None;
    }
    OUTPUT_FORMATS
        .iter()
        .find(|f| f.extensions.iter().any(|e| e.eq_ignore_ascii_case(ext)))
}
