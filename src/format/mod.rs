//! `libavformat` — container (de)muxing.
//!
//! Port map:
//!
//! | FFmpeg | here | status |
//! |---|---|---|
//! | `avio.h` + `aviobuf.c` | [`io`] | file protocol + buffered core |
//! | `demux.h` + `demuxer_list.c` | [`demux`] | 35 demuxers (`y4m`, `rawvideo`, `wav`, `mp3`, `aac`, `flac`, `ac3`, `g728`, `dsf`, `sacd`, `h264`, `mpegvideo`, `mov`/`mp4`, `nut`, `gif`, `ivf`, multi-stream `matroska,webm`, `mjpeg`, `image2`, `image2pipe`, `*_pipe`) |
//! | `mux.h` + `muxer_list.c` | [`mux`] | 9 muxers (`y4m`, `rawvideo`, `wav`, `dsf`, `nut`, `gif`, `ivf`, `image2`, `image2pipe`) |
//! | `ivf{dec,enc}.c` | [`ivf`] | On2 IVF container demuxer & muxer (VP8/VP9/AV1) |
//! | `matroska{,dec}.c` | [`matroska`] | Multi-stream Matroska / WebM demuxer (EBML, lacing, HeaderStrip/Zlib, avcC/av1C/ADTS/FLAC) |
//! | `img2{,dec,enc}.c` | [`image2`] | `image2` sequence/glob/single-file, `image2pipe`, 16 literal probe functions, `av_get_frame_filename2` |
//! | `gif{dec,}.c` | [`gif`] | animated GIF demuxer & muxer (GCE delay patching, NETSCAPE2.0 loop) |
//! | `avformat.h` (contexts) | this module | input/output contexts, `Stream` |
//! | `yuv4mpeg{dec,enc}.c` | [`y4m`] | full subset |
//! | `rawvideodec.c` + `rawenc.c` | [`rawvideo`] | compact-stride subset |
//! | `wavdec.c` + `wavenc.c` + `riff.c` | [`wav`] | PCM, G.711, ADPCM tag table, G.728, compressed tags |
//! | `dsf/{demuxer,muxer}.c` + `sacddec.c` | [`dsf`], [`sacd`] | DSF demux/mux + SACD ISO demux (plain DSD) |
//! | `g728dec.c` | [`g728`] | raw `.g728` packet demuxer |
//! | `mov.c` + `nut{dec,enc}.c` | [`mov`], [`nut`] | MP4/MOV/M4A demuxer + NUT demux/mux |
//!
//! Lifecycle mirrors C exactly:
//!
//! ```text
//! open_input (probe → pick format → read_header)
//!   → find_stream_info (self-describing formats: validation only)
//!   → loop read_frame  … Err(Eof)
//! out: create → write_header → write_frame* → write_trailer
//! ```

pub mod aac;
pub mod ac3;
pub mod demux;
pub mod dsf;
pub mod flac;
pub mod g728;
pub mod gif;
pub mod h264;
pub mod id3;
pub mod image2;
pub mod io;
pub mod ivf;
pub mod matroska;
pub mod mov;
pub mod mp3;
pub mod mpegvideo;
pub mod mux;
pub mod nut;
pub mod rawvideo;
pub mod sacd;
#[cfg(test)]
pub mod testutil;
pub mod wav;
pub mod y4m;

use std::collections::VecDeque;

use crate::{
    NOPTS,
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
    },
    fferror::{Error, Result},
    util::rational::Rational,
};

pub use demux::{DemuxOptions, Demuxer, InputFormat, PROBE_SCORE_MAX};
pub use image2::{
    AV_FRAME_FILENAME_FLAGS_MULTIPLE, Image2DemuxOptions, Image2MuxOptions, PatternType,
    TsFromFile, filename_number_test, get_frame_filename, get_frame_filename2, guess_image2_codec,
};
pub use mux::{MuxOptions, Muxer, OutputFormat};

/// `AVStream` subset (`avformat.h:768`) — one (video) stream of a file.
#[derive(Debug, Clone)]
pub struct Stream {
    pub index: u32,
    /// `codecpar` — the description exchanged with libavcodec.
    pub codecpar: CodecParameters,
    /// `avpriv_set_pts_info` result: packet timestamps are in these units.
    pub time_base: Rational,
    pub avg_frame_rate: Rational,
    pub r_frame_rate: Rational,
    pub sample_aspect_ratio: Rational,
    pub start_time: i64,
    /// In `time_base` units (`NOPTS` when the container can't know).
    pub duration: i64,
    pub nb_frames: i64,
    /// `FFStream.start_skip_samples` (avformat-internal.h): samples the
    /// demuxer wants dropped from the head of the stream — the gapless
    /// encoder delay. `read_frame` turns it into packet `skip_samples`.
    pub start_skip_samples: i64,
    /// `FFStream.first_discard_sample` / `.last_discard_sample`: the
    /// half-open sample range to drop at the tail (gapless padding),
    /// applied by `read_frame` as `discard_padding`.
    pub first_discard_sample: i64,
    pub last_discard_sample: i64,
}

impl Stream {
    /// A fresh video stream (`avformat_new_stream` + type).
    pub fn new_video(index: u32) -> Stream {
        Stream {
            index,
            codecpar: CodecParameters {
                codec_type: MediaType::Video,
                ..CodecParameters::default()
            },
            time_base: Rational::UNKNOWN,
            avg_frame_rate: Rational::UNKNOWN,
            r_frame_rate: Rational::UNKNOWN,
            sample_aspect_ratio: Rational::UNKNOWN,
            start_time: NOPTS,
            duration: NOPTS,
            nb_frames: 0,
            start_skip_samples: 0,
            first_discard_sample: 0,
            last_discard_sample: 0,
        }
    }

    /// A fresh audio stream.
    pub fn new_audio(index: u32) -> Stream {
        Stream {
            index,
            codecpar: CodecParameters {
                codec_type: MediaType::Audio,
                ..CodecParameters::default()
            },
            time_base: Rational::UNKNOWN,
            avg_frame_rate: Rational::UNKNOWN,
            r_frame_rate: Rational::UNKNOWN,
            sample_aspect_ratio: Rational::UNKNOWN,
            start_time: NOPTS,
            duration: NOPTS,
            nb_frames: 0,
            start_skip_samples: 0,
            first_discard_sample: 0,
            last_discard_sample: 0,
        }
    }

    /// `avpriv_set_pts_info(st, 64, m, n)` — time_base `m/n` reduced, and
    /// `avg_frame_rate` its inverse.
    pub fn set_pts_info(&mut self, num: i64, den: i64) {
        let (reduced, _) = Rational::reduce(num, den, (1u64 << 31) as i64 - 1);
        self.time_base = reduced;
        self.avg_frame_rate = reduced.inv();
        self.r_frame_rate = self.avg_frame_rate;
    }
}

/// `AVFormatContext` — input side.
pub struct InputFormatContext {
    pub url: String,
    pub iformat: &'static InputFormat,
    pub streams: Vec<Stream>,
    io: io::IoContext,
    demuxer: Box<dyn Demuxer>,
    /// Buffered packets peeked during `find_stream_info` (replayed by `read_frame`).
    packet_buffer: VecDeque<Packet>,
}

impl InputFormatContext {
    /// `avformat_open_input(url, fmt, opts)` — open I/O, pick the format
    /// (explicit `-f` > numbered/glob `image2` > extension > probe score >
    /// single-file `image2` fallback), run `read_header`.
    pub fn open(url: &str, format_name: Option<&str>, opts: &DemuxOptions) -> Result<Self> {
        let mut eff_opts = opts.clone();
        if eff_opts.image2.url.is_empty() {
            eff_opts.image2.url = url.to_string();
        }

        // Handle explicit NOFILE format or image2 sequence/glob URLs before opening a literal file.
        let preselected: Option<&'static InputFormat> = if let Some(name) = format_name {
            Some(demux::find_input_format(name).ok_or_else(|| {
                Error::NotFound(format!(
                    "demuxer '{name}' (known: {})",
                    demux::INPUT_FORMATS
                        .iter()
                        .map(|f| f.name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?)
        } else if (image2::filename_number_test(url) || image2::is_glob_pattern(url))
            && image2::guess_image2_codec(url) != CodecId::None
        {
            demux::find_input_format("image2")
        } else {
            None
        };

        let (iformat, mut io): (&'static InputFormat, io::IoContext) =
            if let Some(fmt) = preselected {
                let io = if fmt.no_file {
                    io::IoContext::null()
                } else {
                    io::IoContext::open_input(url)?
                };
                (fmt, io)
            } else {
                let mut io = io::IoContext::open_input(url)?;
                let iformat: &'static InputFormat =
                    if let Some(f) = demux::find_input_format_by_extension(url) {
                        f
                    } else {
                        // Probe: prefer score > 50, else accept > 25 (C's AVPROBE_SCORE_RETRY).
                        let head = io.peek(2048)?;
                        let mut best: Option<(&'static InputFormat, u32)> = None;
                        for f in demux::INPUT_FORMATS.iter() {
                            if let Some(probe) = f.probe {
                                let score = probe(&head);
                                if score > 25 && best.map(|(_, s)| score > s).unwrap_or(true) {
                                    best = Some((f, score));
                                }
                            }
                        }
                        if let Some((f, _)) = best {
                            f
                        } else if image2::guess_image2_codec(url) != CodecId::None {
                            // Single-file fallback (e.g. TARGA `.tga`, which has no magic bytes).
                            demux::find_input_format("image2").unwrap()
                        } else {
                            return Err(Error::InvalidData(format!(
                                "Unable to find a suitable input format for '{url}'; \
                                 force one with -f (known: {})",
                                demux::INPUT_FORMATS
                                    .iter()
                                    .map(|f| f.name)
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            )));
                        }
                    };
                (iformat, io)
            };

        let mut demuxer = (iformat.make)(&eff_opts);
        let streams = demuxer.read_header_streams(&mut io)?;

        Ok(InputFormatContext {
            url: url.to_string(),
            iformat,
            streams,
            io,
            demuxer,
            packet_buffer: VecDeque::new(),
        })
    }

    /// `avformat_find_stream_info` — validate stream parameters; for image
    /// streams whose container doesn't carry dimensions (`image2` / `*_pipe`),
    /// peek and buffer the first packet so codec probing can populate them.
    pub fn find_stream_info(&mut self) -> Result<()> {
        if self.streams.is_empty() {
            return Err(Error::InvalidData("input contains no streams".into()));
        }
        let needs_video_probe = self.streams[0].codecpar.codec_type == MediaType::Video
            && (self.streams[0].codecpar.width == 0 || self.streams[0].codecpar.height == 0);
        if needs_video_probe && self.streams[0].codecpar.codec_id.is_image() {
            let pkt = self.demuxer.read_packet(&mut self.io)?;
            let _ = crate::codec::video::image::probe_image_frame_info(
                &mut self.streams[0].codecpar,
                &pkt,
            )?;
            self.packet_buffer.push_back(pkt);
            return Ok(());
        }
        for st in &self.streams {
            match st.codecpar.codec_type {
                MediaType::Video => {
                    if st.codecpar.width == 0 || st.codecpar.height == 0 {
                        return Err(Error::InvalidData("stream dimensions unknown".into()));
                    }
                }
                MediaType::Audio => {
                    if st.codecpar.sample_rate <= 0 {
                        return Err(Error::InvalidData("stream sample rate unknown".into()));
                    }
                    if st.codecpar.ch_layout.nb_channels == 0 {
                        return Err(Error::InvalidData("stream channel count unknown".into()));
                    }
                }
                other => {
                    return Err(Error::Unsupported(format!("non-A/V streams: {other:?}")));
                }
            }
        }
        Ok(())
    }

    /// `av_read_frame` — next packet of any stream, `Err(Error::Eof)` at end.
    pub fn read_frame(&mut self) -> Result<Packet> {
        let mut pkt = if let Some(buffered) = self.packet_buffer.pop_front() {
            buffered
        } else {
            self.demuxer.read_packet(&mut self.io)?
        };

        // The gapless half of demux.c's read_frame_internal (1536-1557):
        // convert the stream's skip/discard sample bookkeeping into
        // per-packet AV_PKT_DATA_SKIP_SAMPLES side data.
        if let Some(st) = self.streams.get(pkt.stream_index as usize) {
            let mut discard_padding = pkt.discard_padding;
            if st.first_discard_sample != 0 && pkt.pts != NOPTS {
                let sample = pkt.pts;
                let duration = pkt.duration.max(st.codecpar.frame_size as i64);
                let end_sample = sample + duration;
                if duration > 0
                    && end_sample >= st.first_discard_sample
                    && sample < st.last_discard_sample
                {
                    discard_padding = (end_sample - st.first_discard_sample).min(duration) as u32;
                }
            }
            let mut skip_samples = pkt.skip_samples;
            if st.start_skip_samples != 0 && pkt.pts == 0 {
                skip_samples = st.start_skip_samples as u32;
            }
            pkt.skip_samples = skip_samples;
            pkt.discard_padding = discard_padding;
        }

        Ok(pkt)
    }

    /// Underlying I/O (used by the dump code for size queries).
    pub fn io(&self) -> &io::IoContext {
        &self.io
    }
}

/// `AVFormatContext` — output side.
pub struct OutputFormatContext {
    pub url: String,
    pub oformat: &'static OutputFormat,
    pub streams: Vec<Stream>,
    io: io::IoContext,
    muxer: Box<dyn Muxer>,
    header_written: bool,
    trailer_written: bool,
}

impl OutputFormatContext {
    /// `avformat_alloc_output_context2` + `avio_open` + `avformat_init`
    /// (single stream with default muxer options).
    pub fn create(url: &str, format_name: Option<&str>, stream: Stream) -> Result<Self> {
        Self::create_with_options(url, format_name, stream, &MuxOptions::default())
    }

    /// `avformat_alloc_output_context2` + `avio_open` + `avformat_init` with
    /// explicit muxer options (e.g. `image2` `-start_number`/`-update`).
    pub fn create_with_options(
        url: &str,
        format_name: Option<&str>,
        stream: Stream,
        opts: &MuxOptions,
    ) -> Result<Self> {
        let oformat: &'static OutputFormat = if let Some(name) = format_name {
            mux::find_output_format(name).ok_or_else(|| {
                Error::NotFound(format!(
                    "muxer '{name}' (known: {})",
                    mux::OUTPUT_FORMATS
                        .iter()
                        .map(|f| f.name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?
        } else if let Some(f) = mux::find_output_format_by_extension(url) {
            f
        } else {
            return Err(Error::InvalidArgument(format!(
                "Unable to infer output format from '{url}'; force one with -f \
                 (known: {})",
                mux::OUTPUT_FORMATS
                    .iter()
                    .map(|f| f.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        };

        let mut eff_opts = opts.clone();
        if eff_opts.image2.url.is_empty() {
            eff_opts.image2.url = url.to_string();
        }
        let io = if oformat.no_file {
            io::IoContext::null()
        } else {
            io::IoContext::open_output(url)?
        };
        let mut muxer = (oformat.make)(&eff_opts);
        let streams = vec![stream];
        muxer.init(&streams)?;

        Ok(OutputFormatContext {
            url: url.to_string(),
            oformat,
            streams,
            io,
            muxer,
            header_written: false,
            trailer_written: false,
        })
    }

    /// `avformat_write_header`.
    pub fn write_header(&mut self) -> Result<()> {
        if self.header_written {
            return Err(Error::InvalidArgument("header already written".into()));
        }
        self.muxer.write_header(&mut self.io, &self.streams)?;
        self.header_written = true;
        Ok(())
    }

    /// `av_write_frame`.
    pub fn write_frame(&mut self, pkt: &Packet) -> Result<()> {
        if !self.header_written || self.trailer_written {
            return Err(Error::InvalidArgument(
                "write_frame outside header/trailer".into(),
            ));
        }
        self.muxer.write_packet(&mut self.io, &self.streams, pkt)
    }

    /// `av_write_trailer` (+ implicit flush).
    pub fn write_trailer(&mut self) -> Result<()> {
        if self.trailer_written {
            return Err(Error::InvalidArgument("trailer already written".into()));
        }
        self.muxer.write_trailer(&mut self.io, &self.streams)?;
        self.io.flush()?;
        self.trailer_written = true;
        Ok(())
    }
}
