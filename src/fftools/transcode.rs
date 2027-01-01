//! The transcode driver — port of the `fftools/ffmpeg.c` main loop, minus
//! the scheduler threads (single stream, in-order, no queues needed — the
//! C threads exist for A/V interleaving we don't have yet).
//!
//! ```text
//! demux (InputFormatContext)          ffmpeg_demux.c  input_thread
//!   → decode (RawVideoDecoder)        ffmpeg_dec.c    decoder_thread
//!     → convert (ScaleContext)        ffmpeg_filter.c filter_thread
//!       → encode (RawVideoEncoder)    ffmpeg_enc.c    encoder_thread
//!         → mux (OutputFormatContext) ffmpeg_mux.c    mux_thread
//! ```
//!
//! Frame count / timestamps flow: packets carry `pts` in stream timebase;
//! the decoder copies them onto frames; the encoder rescales into its own
//! timebase; the muxers don't care (both write raw payloads).

use std::time::Instant;

use crate::{
    codec::{
        bsf::{BsfContext, BsfList},
        packet::{Packet, PacketFlags},
        params::{CodecId, CodecParameters},
        rawvideo::{RawVideoDecoder, RawVideoEncoder},
        traits::{Decoder, Encoder},
    },
    fferror::{Error, Result},
    filter::{FilterGraph, NodeId, buffersink},
    format::{
        demux::DemuxOptions,
        {InputFormatContext, OutputFormatContext, Stream},
    },
    log_error, log_info, log_verbose,
    swscale::{ScaleAlgorithm, ScaleContext, ScaleEngine, ScaleOptions},
    util::{
        color::{ColorRange, ColorSpace},
        frame::Frame,
        imgutils, log, pixdesc,
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

use super::{
    cli::{Cli, Overwrite, parse},
    dump,
};

/// `main()` — parse, banner, run, and translate the pipeline-faithful
/// `Err(Error::Eof)`-style failures into ffmpeg-like exit behavior.
pub fn run(args: &[String]) -> Result<()> {
    let cli = parse(args)?;
    log::set_level(cli.log_level);

    // Banner (opt_common.c print_banner shape, honestly labeled).
    log_info!(
        None,
        "ffmpeg_rs version 0.1.0 Copyright (c) 2026 the ffmpeg_rs authors"
    );
    log_info!(
        None,
        "  built with rustc (FFmpeg 8.0.git pipeline-faithful port, phase 1)"
    );
    log_info!(
        None,
        "  libavutil / libavformat / libavcodec / libswscale subsets — see the crate docs"
    );

    match transcode(&cli) {
        Ok(stats) => {
            print_summary(&stats);
            Ok(())
        }
        Err(e) => {
            log_error!(None, "{}", e);
            Err(e)
        }
    }
}

/// End-of-run counters for the `frame= … Lsize= …` line.
struct Stats {
    frames: u64,
    bytes: u64,
    time_base: Rational,
    last_pts: i64,
    last_duration: i64,
    started: Instant,
}

/// The `-vf` filtergraph runner — ffmpeg_filter.c's single-chain shape:
/// `buffersrc` (fed with decoded frames) → parsed description →
/// `buffersink` (pulled into the encoder). The auto-inserted trailing
/// `scale`/`format` (ffmpeg's `insert_filter` for `-s`/`-pix_fmt`) are
/// folded into the description by the caller before construction.
struct VfGraph {
    g: FilterGraph,
    src: NodeId,
    sink: NodeId,
}

impl VfGraph {
    /// `configure_filtergraph` (ffmpeg_filter.c): create the endpoints,
    /// parse the description, attach the open pads, negotiate formats.
    fn new(
        desc: &str,
        in_st: &Stream,
        scale_algorithm: ScaleAlgorithm,
        scale_engine: ScaleEngine,
    ) -> Result<VfGraph> {
        let mut g = FilterGraph::new();
        // `-scale_algo`/`-scale_engine` reach the graph like ffmpeg's
        // `-sws_flags` flows through graph scale_sws_opts (the graph's
        // scale filters read them when their own `flags` is unset).
        g.scale_algorithm = scale_algorithm;
        g.scale_engine = scale_engine;
        let src = g.create_filter("buffer", &buffersrc_args(in_st))?;
        let (open_inputs, open_outputs) = g.parse_ptr(desc)?;
        let sink = g.create_filter("buffersink", "")?;

        // Attach the endpoints to the parsed graph's open pads — exactly one
        // unnamed open pad on each side for this single-chain CLI
        // (ffmpeg_filter.c errors "Too many inputs"/outputs otherwise).
        let attach = |side: &str, pads: &[crate::filter::InOut]| -> Result<(NodeId, usize)> {
            if pads.len() != 1 {
                return Err(Error::InvalidArgument(format!(
                    "Simple filtergraph description has {n} open {side} pads; this CLI supports exactly one",
                    n = pads.len()
                )));
            }
            Ok((pads[0].node, pads[0].pad))
        };
        if open_inputs.is_empty() {
            // degenerate empty description: wire source straight to sink
            g.link(src, 0, sink, 0)?;
        } else {
            let (node, pad) = attach("input", &open_inputs)?;
            g.link(src, 0, node, pad)?;
        }
        let (out_node, out_pad) = if open_outputs.is_empty() {
            (sink, 0)
        } else {
            attach("output", &open_outputs)?
        };
        g.link(out_node, out_pad, sink, 0)?;

        g.config()?;
        Ok(VfGraph { g, src, sink })
    }

    /// One decoded frame into the source (`av_buffersrc_add_frame`).
    fn push(&mut self, frame: &Frame) -> Result<()> {
        self.g.add_frame(self.src, frame)
    }

    /// One filtered frame out, `Err(Again)` when starved.
    fn pull(&mut self) -> Result<Frame> {
        self.g.get_frame(self.sink)
    }

    /// `av_buffersrc_close` — EOF into the source.
    fn close(&mut self) -> Result<()> {
        self.g.close_source(self.src)
    }

    fn sink_format(&self) -> Result<PixelFormat> {
        buffersink::buffersink_get_format(&self.g, self.sink)?
            .ok_or_else(|| Error::InvalidArgument("buffersink link has no format".into()))
    }

    fn sink_w(&self) -> Result<u32> {
        buffersink::buffersink_get_w(&self.g, self.sink)
    }

    fn sink_h(&self) -> Result<u32> {
        buffersink::buffersink_get_h(&self.g, self.sink)
    }

    fn sink_color_range(&self) -> ColorRange {
        buffersink::buffersink_get_color_range(&self.g, self.sink)
            .unwrap_or(ColorRange::Unspecified)
    }
}

/// `av_buffersrc_parameters_set` via the option string (the port's only
/// parameter path) — video fields only, colorspace/range when declared.
fn buffersrc_args(in_st: &Stream) -> String {
    use std::fmt::Write;
    let par = &in_st.codecpar;
    let mut s = format!(
        "video_size={}x{}:pix_fmt={}:time_base={}/{}:frame_rate={}/{}",
        par.width,
        par.height,
        par.format.name(),
        in_st.time_base.num,
        in_st.time_base.den,
        in_st.avg_frame_rate.num,
        in_st.avg_frame_rate.den,
    );
    if in_st.sample_aspect_ratio.num != 0 || in_st.sample_aspect_ratio.den != 0 {
        let _ = write!(
            s,
            ":sar={}/{}",
            in_st.sample_aspect_ratio.num, in_st.sample_aspect_ratio.den
        );
    }
    let csp_name = |c: ColorSpace| match c {
        ColorSpace::Rgb => "gbr", // av_color_space_name(AVCOL_SPC_RGB)
        ColorSpace::Bt709 => "bt709",
        ColorSpace::Fcc => "fcc",
        ColorSpace::Bt470bg => "bt470bg",
        ColorSpace::Smpte170m => "smpte170m",
        ColorSpace::Smpte240m => "smpte240m",
        ColorSpace::Bt2020Ncl => "bt2020nc",
        _ => "",
    };
    if !csp_name(par.color_space).is_empty() {
        let _ = write!(s, ":colorspace={}", csp_name(par.color_space));
    }
    match par.color_range {
        ColorRange::Mpeg => s.push_str(":range=tv"),
        ColorRange::Jpeg => s.push_str(":range=pc"),
        _ => {}
    }
    s
}

/// The whole pipeline, `transcode()` in fftools/ffmpeg.c.
fn transcode(cli: &Cli) -> Result<Stats> {
    // Output-file overwrite policy (ffmpeg_opt.c's assert_file_overwrite).
    if std::path::Path::new(&cli.output_url).exists() {
        match cli.overwrite {
            Overwrite::Always => {}
            Overwrite::Never | Overwrite::Prompt => {
                log_error!(
                    None,
                    "File '{}' exists. Exiting (use -y to overwrite).",
                    cli.output_url
                );
                return Err(Error::InvalidArgument("output exists".into()));
            }
        }
    }

    // ---- input ------------------------------------------------------------
    // Dispatch by media type: open the input, then hand off to the audio
    // loop when stream 0 is audio (ffmpeg's per-stream-type scheduling
    // collapsed to one branch).
    let demux_opts = DemuxOptions {
        raw_video: crate::format::demux::RawVideoDemuxOptions {
            pixel_format: cli.input_pixel_format.unwrap_or(PixelFormat::Yuv420p),
            video_size: cli.input_video_size,
            framerate: cli.input_framerate.unwrap_or(Rational::new(25, 1)),
        },
        image2: crate::format::image2::Image2DemuxOptions {
            url: cli.input_url.clone(),
            pattern_type: cli.input_pattern_type,
            start_number: cli.input_start_number.unwrap_or(0),
            start_number_range: cli.input_start_number_range.unwrap_or(5),
            framerate: cli.input_framerate.unwrap_or(Rational::new(25, 1)),
            pixel_format: cli.input_pixel_format,
            video_size: cli.input_video_size,
            loop_input: cli.input_loop,
            frame_size: cli.input_frame_size,
            ts_from_file: cli.input_ts_from_file,
        },
    };
    let mut ictx =
        InputFormatContext::open(&cli.input_url, cli.input_format.as_deref(), &demux_opts)?;
    ictx.find_stream_info()?;
    dump::dump_input(&ictx);

    let sel_idx = select_input_stream(&ictx, cli)?;
    let in_st = ictx.streams[sel_idx].clone();
    if cli.output_codec.as_deref() == Some("copy") {
        return transcode_stream_copy(cli, &mut ictx, sel_idx, &in_st);
    }
    if in_st.codecpar.codec_type == crate::codec::params::MediaType::Audio {
        return transcode_audio(cli, &mut ictx, sel_idx, &in_st);
    }

    // ---- filtergraph (-vf) -------------------------------------------------
    // ffmpeg folds `-s`/`-pix_fmt` into the graph as trailing filters
    // (`insert_filter`, ffmpeg_filter.c) — same here.
    let mut vf = match &cli.video_filters {
        Some(desc) => {
            let mut full = desc.clone();
            if let Some((w, h)) = cli.output_size {
                full += &format!(",scale={w}x{h}");
            }
            if let Some(fmt) = cli.output_pix_fmt {
                full += &format!(",format={}", fmt.name());
            }
            log_verbose!(None, "filtergraph description: {full}");
            Some(VfGraph::new(
                &full,
                &in_st,
                cli.scale_algorithm,
                cli.scale_engine,
            )?)
        }
        None => None,
    };

    // ---- output codec & pixel-format negotiation (ffmpeg_mux_init.c) ------
    let out_codec_id = resolve_output_video_codec(cli)?;

    // With a graph running, the pre-negotiation geometry/format come from the
    // negotiated sink link (what C reads off the sink after config).
    let base_pix_fmt = match vf.as_ref() {
        Some(v) => v.sink_format()?,
        None => cli.output_pix_fmt.unwrap_or(in_st.codecpar.format),
    };
    let out_pix_fmt =
        negotiate_encoder_pix_fmt(out_codec_id, base_pix_fmt, cli.output_pix_fmt.is_some())?;
    let (out_w, out_h) = match vf.as_ref() {
        Some(v) => (v.sink_w()?, v.sink_h()?),
        None => cli
            .output_size
            .unwrap_or((in_st.codecpar.width, in_st.codecpar.height)),
    };
    let mut out_par = CodecParameters {
        codec_id: out_codec_id,
        format: out_pix_fmt,
        width: out_w,
        height: out_h,
        sample_aspect_ratio: in_st.sample_aspect_ratio,
        framerate: in_st.avg_frame_rate,
        field_order: in_st.codecpar.field_order,
        ..in_st.codecpar.clone()
    };
    // RGB outputs are full-range by convention (what the auto-inserted
    // swscale conversion produces); YUV stays as decoded. With a graph
    // running, the sink's negotiated range wins.
    if let Some(v) = vf.as_ref() {
        out_par.color_range = v.sink_color_range();
    } else if out_pix_fmt != in_st.codecpar.format
        && pixdesc::descriptor(out_pix_fmt)
            .flags
            .contains(pixdesc::PixFmtFlags::RGB)
    {
        out_par.color_range = crate::util::color::ColorRange::Jpeg;
    }
    // ff_guess_coded_bitrate: frame bytes · 8 · fps (rounded like C's
    // av_rescale_q nearest).
    let frame_bytes =
        imgutils::get_buffer_size(out_pix_fmt, out_par.width, out_par.height, 1)? as i64;
    let fps = out_par.framerate;
    out_par.bit_rate = if fps.den > 0 {
        crate::util::mathematics::rescale_q(
            frame_bytes * 8,
            Rational::new(fps.num, fps.den),
            Rational::ONE,
        )
    } else {
        0
    };

    let mut out_st = Stream::new_video(0);
    out_st.codecpar = out_par;
    out_st.sample_aspect_ratio = in_st.sample_aspect_ratio;
    // Output timebase follows the framerate (what ffmpeg does without
    // -video_track_timescale).
    if in_st.avg_frame_rate.num > 0 {
        out_st.set_pts_info(
            in_st.avg_frame_rate.den as i64,
            in_st.avg_frame_rate.num as i64,
        );
    } else {
        out_st.set_pts_info(1, 25);
    }

    dump::dump_stream_mapping();

    let mux_opts = crate::format::MuxOptions {
        image2: crate::format::image2::Image2MuxOptions {
            url: cli.output_url.clone(),
            start_number: cli.output_start_number.unwrap_or(1),
            update: cli.output_update,
            frame_pts: cli.output_frame_pts,
            atomic_writing: cli.output_atomic_writing,
        },
    };
    let mut octx = OutputFormatContext::create_with_options(
        &cli.output_url,
        cli.output_format.as_deref(),
        out_st.clone(),
        &mux_opts,
    )?;
    octx.write_header()?;
    dump::dump_output(&octx);
    log_info!(None, "Press [q] to stop, [?] for help");

    // ---- codecs + converter ------------------------------------------------
    let in_codec_id = if let Some(ref name) = cli.input_codec {
        CodecId::from_name(name)
            .ok_or_else(|| Error::NotFound(format!("unknown input video codec '{name}'")))?
    } else {
        in_st.codecpar.codec_id
    };
    let mut decoder: Box<dyn Decoder> = match in_codec_id {
        CodecId::Rawvideo => Box::new(RawVideoDecoder::new()),
        CodecId::H264 => Box::new(crate::codec::video::h264::H264Decoder::new()),
        CodecId::Mpeg1video | CodecId::Mpeg2video => {
            Box::new(crate::codec::video::mpeg2::Mpeg2Decoder::new())
        }
        CodecId::Vp8 => Box::new(crate::codec::video::vp8::Vp8Decoder::new()),
        CodecId::Vp9 => Box::new(crate::codec::video::vp9::Vp9Decoder::new()),
        CodecId::Av1 => Box::new(crate::codec::video::av1::Av1Decoder::new()),
        other => crate::codec::video::image::create_image_decoder(other).ok_or_else(|| {
            Error::Unsupported(format!("no video decoder for codec '{}'", other.name()))
        })?,
    };
    decoder.init(&in_st.codecpar)?;

    let mut encoder: Box<dyn Encoder> = match out_codec_id {
        CodecId::Rawvideo => Box::new(RawVideoEncoder::new()),
        other => crate::codec::video::image::create_image_encoder(other).ok_or_else(|| {
            Error::Unsupported(format!("no video encoder for codec '{}'", other.name()))
        })?,
    };
    encoder.init(&out_st.codecpar)?;

    let mut in_bsf = build_bsf(cli.input_bsf.as_deref(), &in_st.codecpar, in_st.time_base)?;
    let mut out_bsf = build_bsf(
        cli.output_bsf.as_deref(),
        &out_st.codecpar,
        out_st.time_base,
    )?;

    // ffmpeg inserts a scale filter when format OR size differs — with `-vf`
    // the graph owns its own chain, and we only run a trailing image format
    // conversion if encoder negotiation changed the sink format.
    let pre_enc_fmt = base_pix_fmt;
    let needs_scale = (vf.is_none()
        && (in_st.codecpar.format != out_pix_fmt
            || (in_st.codecpar.width, in_st.codecpar.height) != (out_w, out_h)))
        || (vf.is_some() && pre_enc_fmt != out_pix_fmt);
    let src_conv_fmt = if vf.is_some() {
        pre_enc_fmt
    } else {
        in_st.codecpar.format
    };
    let src_conv_w = if vf.is_some() {
        out_w
    } else {
        in_st.codecpar.width
    };
    let src_conv_h = if vf.is_some() {
        out_h
    } else {
        in_st.codecpar.height
    };
    let mut use_image_conv = false;
    let mut scaler = if needs_scale {
        if ScaleContext::supports_pair(src_conv_fmt, out_pix_fmt) {
            Some(ScaleContext::new(
                (src_conv_fmt, src_conv_w, src_conv_h),
                (out_pix_fmt, out_w, out_h),
                ScaleOptions {
                    algorithm: cli.scale_algorithm,
                    engine: cli.scale_engine,
                },
            )?)
        } else if crate::swscale::can_convert_image_frame(src_conv_fmt, out_pix_fmt) {
            use_image_conv = true;
            None
        } else {
            return Err(Error::Unsupported(format!(
                "cannot convert {} to {}",
                src_conv_fmt.name(),
                out_pix_fmt.name()
            )));
        }
    } else {
        None
    };
    if let Some(scaler) = scaler.as_ref() {
        log_verbose!(
            None,
            "auto-inserted scale filter: {}x{} {} -> {}x{} {} ({}, {} engine)",
            in_st.codecpar.width,
            in_st.codecpar.height,
            in_st.codecpar.format.name(),
            out_w,
            out_h,
            out_pix_fmt.name(),
            cli.scale_algorithm.name(),
            match scaler_engine_used(scaler) {
                true => "vulkan",
                false => "cpu",
            }
        );
    }

    // ---- the loop ----------------------------------------------------------
    let mut stats = Stats {
        frames: 0,
        bytes: 0,
        time_base: out_st.time_base,
        last_pts: 0,
        last_duration: 1,
        started: Instant::now(),
    };

    let mut eof = false;
    let mut in_bsf_queue: std::collections::VecDeque<Packet> = std::collections::VecDeque::new();
    'pipeline: loop {
        if !eof {
            if let Some(pkt) = in_bsf_queue.pop_front() {
                let discard = pkt.flags.contains(PacketFlags::DISCARD);
                decoder.send_packet(Some(&pkt))?;
                if discard {
                    while decoder.receive_frame().is_ok() {}
                    continue;
                }
            } else {
                match ictx.read_frame() {
                    Ok(pkt) => {
                        if pkt.stream_index as usize != sel_idx {
                            continue;
                        }
                        if let Some(bsf) = in_bsf.as_mut() {
                            match bsf.send_packet(Some(pkt)) {
                                Ok(()) => loop {
                                    match bsf.receive_packet() {
                                        Ok(fp) => in_bsf_queue.push_back(fp),
                                        Err(Error::Again) => break,
                                        Err(Error::Eof) => {
                                            eof = true;
                                            break;
                                        }
                                        Err(e) => return Err(e),
                                    }
                                },
                                Err(Error::Eof) => eof = true,
                                Err(e) => return Err(e),
                            }
                            if let Some(fp) = in_bsf_queue.pop_front() {
                                let discard = fp.flags.contains(PacketFlags::DISCARD);
                                decoder.send_packet(Some(&fp))?;
                                if discard {
                                    while decoder.receive_frame().is_ok() {}
                                    continue;
                                }
                            } else if eof {
                                decoder.send_packet(None)?;
                            } else {
                                continue;
                            }
                        } else {
                            decoder.send_packet(Some(&pkt))?;
                        }
                    }
                    Err(Error::Eof) => {
                        if let Some(bsf) = in_bsf.as_mut() {
                            bsf.send_packet(None)?;
                            loop {
                                match bsf.receive_packet() {
                                    Ok(fp) => in_bsf_queue.push_back(fp),
                                    Err(Error::Again) | Err(Error::Eof) => break,
                                    Err(e) => return Err(e),
                                }
                            }
                        }
                        if let Some(fp) = in_bsf_queue.pop_front() {
                            let discard = fp.flags.contains(PacketFlags::DISCARD);
                            decoder.send_packet(Some(&fp))?;
                            if discard {
                                while decoder.receive_frame().is_ok() {}
                                continue;
                            }
                        } else {
                            decoder.send_packet(None)?;
                            eof = true;
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        loop {
            match decoder.receive_frame() {
                Ok(frame) => {
                    // ffmpeg_filter.c: the frame goes into the graph (if
                    // any), else straight through the standalone scaler.
                    let frames: Vec<Frame> = match vf.as_mut() {
                        Some(vf) => {
                            vf.push(&frame)?;
                            let mut out = Vec::new();
                            while let Ok(f) = vf.pull() {
                                out.push(convert_frame(&f, &mut scaler, use_image_conv, &out_st)?);
                            }
                            out
                        }
                        None => vec![convert_frame(&frame, &mut scaler, use_image_conv, &out_st)?],
                    };
                    for out_frame in frames {
                        if let Some(max) = cli.output_max_frames
                            && stats.frames >= max
                        {
                            break 'pipeline;
                        }
                        encoder.send_frame(Some(&out_frame))?;
                        loop {
                            match encoder.receive_packet() {
                                Ok(pkt) => {
                                    write_packet_filtered(&mut octx, &mut out_bsf, pkt, &mut stats)?
                                }
                                Err(Error::Again) => break,
                                Err(Error::Eof) => break,
                                Err(e) => return Err(e),
                            }
                        }
                    }
                }
                Err(Error::Again) => break,
                Err(Error::Eof) => {
                    // EOF into the graph (av_buffersrc_close), then drain
                    // the sink until it reports Eof.
                    if let Some(vf) = vf.as_mut() {
                        vf.close()?;
                        while let Ok(f) = vf.pull() {
                            let out_f = convert_frame(&f, &mut scaler, use_image_conv, &out_st)?;
                            encoder.send_frame(Some(&out_f))?;
                            loop {
                                match encoder.receive_packet() {
                                    Ok(pkt) => write_packet_filtered(
                                        &mut octx,
                                        &mut out_bsf,
                                        pkt,
                                        &mut stats,
                                    )?,
                                    Err(Error::Again) => break,
                                    Err(Error::Eof) => break,
                                    Err(e) => return Err(e),
                                }
                            }
                        }
                    }
                    break 'pipeline;
                }
                Err(e) => return Err(e),
            }
        }
    }

    // Flush the encoder (encode.c drain).
    encoder.send_frame(None)?;
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => write_packet_filtered(&mut octx, &mut out_bsf, pkt, &mut stats)?,
            Err(Error::Again) => (),
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    flush_output_bsf(&mut octx, &mut out_bsf, &mut stats)?;

    octx.write_trailer()?;
    Ok(stats)
}

/// Whether the scale context ended up on the GPU (for the verbose banner).
fn scaler_engine_used(scaler: &ScaleContext) -> bool {
    scaler.uses_gpu()
}

/// The filter-graph stand-in: insert the scale filter only when format or
/// size differs, else pass the frame through untouched (Arc-shared planes).
fn convert_frame(
    frame: &Frame,
    scaler: &mut Option<ScaleContext>,
    use_image_conv: bool,
    out_st: &Stream,
) -> Result<Frame> {
    if let Some(ctx) = scaler {
        let mut dst = Frame::alloc(
            out_st.codecpar.format,
            out_st.codecpar.width,
            out_st.codecpar.height,
        )?;
        ctx.scale(frame, &mut dst)?;
        // av_frame_copy_props: everything but the pixels.
        dst.pts = frame.pts;
        dst.duration = frame.duration;
        dst.time_base = frame.time_base;
        dst.pict_type = frame.pict_type;
        dst.sample_aspect_ratio = frame.sample_aspect_ratio;
        dst.flags = frame.flags;
        dst.color_range = out_st.codecpar.color_range;
        Ok(dst)
    } else if use_image_conv
        && (frame.format != out_st.codecpar.format
            || frame.width != out_st.codecpar.width
            || frame.height != out_st.codecpar.height)
    {
        crate::swscale::convert_image_frame(
            frame,
            out_st.codecpar.format,
            out_st.codecpar.width,
            out_st.codecpar.height,
        )
    } else {
        Ok(frame.clone())
    }
}

/// Resolve the output video `CodecId` from `-c:v`, output format, or filename.
fn resolve_output_video_codec(cli: &Cli) -> Result<CodecId> {
    if let Some(ref name) = cli.output_codec {
        return CodecId::from_name(name)
            .ok_or_else(|| Error::NotFound(format!("unknown video encoder '{name}'")));
    }
    let oformat = if let Some(ref name) = cli.output_format {
        crate::format::mux::find_output_format(name)
    } else {
        crate::format::mux::find_output_format_by_extension(&cli.output_url)
    };
    if let Some(fmt) = oformat {
        if fmt.name == "gif" {
            return Ok(CodecId::Gif);
        }
        if fmt.name == "image2" || fmt.name == "image2pipe" {
            let guessed = crate::format::image2::guess_image2_codec(&cli.output_url);
            if guessed != CodecId::None {
                return Ok(guessed);
            }
            return Ok(CodecId::Png);
        }
    }
    Ok(CodecId::Rawvideo)
}

/// Negotiate output pixel format against the encoder's supported list
/// (`avcodec_find_best_pix_fmt_of_list` heuristic).
fn negotiate_encoder_pix_fmt(
    codec_id: CodecId,
    desired: PixelFormat,
    explicit: bool,
) -> Result<PixelFormat> {
    let supported = crate::codec::video::image::supported_encoder_pix_fmts(codec_id);
    if supported.is_empty() || supported.contains(&desired) {
        return Ok(desired);
    }
    if explicit {
        return Err(Error::Unsupported(format!(
            "encoder '{}' does not support pixel format '{}' (supported: {})",
            codec_id.name(),
            desired.name(),
            supported
                .iter()
                .map(|f| f.name())
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    let desc = pixdesc::descriptor(desired);
    let has_alpha = desc.flags.contains(pixdesc::PixFmtFlags::ALPHA);
    let is_gray = desc.nb_components <= 2
        && !desc.flags.contains(pixdesc::PixFmtFlags::RGB)
        && !desc.flags.contains(pixdesc::PixFmtFlags::PAL);

    if has_alpha
        && let Some(&f) = supported.iter().find(|&&f| {
            pixdesc::descriptor(f)
                .flags
                .contains(pixdesc::PixFmtFlags::ALPHA)
        })
    {
        return Ok(f);
    }
    if is_gray
        && let Some(&f) = supported.iter().find(|&&f| {
            let d = pixdesc::descriptor(f);
            d.nb_components <= 2
                && !d.flags.contains(pixdesc::PixFmtFlags::RGB)
                && !d.flags.contains(pixdesc::PixFmtFlags::PAL)
        })
    {
        return Ok(f);
    }
    for pref in [
        PixelFormat::Rgb24,
        PixelFormat::Bgr24,
        PixelFormat::Rgba,
        PixelFormat::Bgra,
    ] {
        if supported.contains(&pref) {
            return Ok(pref);
        }
    }
    Ok(supported[0])
}

fn build_bsf(
    desc: Option<&str>,
    par: &CodecParameters,
    time_base: Rational,
) -> Result<Option<BsfContext>> {
    let Some(desc) = desc else {
        return Ok(None);
    };
    let mut bsf = BsfList::parse_str(desc)?;
    bsf.par_in = par.clone();
    bsf.time_base_in = time_base;
    bsf.init()?;
    Ok(Some(bsf))
}

fn write_packet_filtered(
    octx: &mut OutputFormatContext,
    out_bsf: &mut Option<BsfContext>,
    pkt: Packet,
    stats: &mut Stats,
) -> Result<()> {
    let Some(bsf) = out_bsf.as_mut() else {
        return write_packet(octx, &pkt, stats);
    };
    match bsf.send_packet(Some(pkt)) {
        Ok(()) => {}
        Err(Error::Eof) => return Ok(()),
        Err(e) => return Err(e),
    }
    loop {
        match bsf.receive_packet() {
            Ok(out_pkt) => write_packet(octx, &out_pkt, stats)?,
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn flush_output_bsf(
    octx: &mut OutputFormatContext,
    out_bsf: &mut Option<BsfContext>,
    stats: &mut Stats,
) -> Result<()> {
    let Some(bsf) = out_bsf.as_mut() else {
        return Ok(());
    };
    let _ = bsf.send_packet(None);
    loop {
        match bsf.receive_packet() {
            Ok(out_pkt) => write_packet(octx, &out_pkt, stats)?,
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Resolve `-map` (or automatic video/audio default on multi-stream containers)
/// into an input stream index (`0..ictx.streams.len()`).
fn select_input_stream(ictx: &InputFormatContext, cli: &Cli) -> Result<usize> {
    use crate::codec::params::MediaType;

    if let Some(ref spec) = cli.map {
        let s = spec.trim();
        let parts: Vec<&str> = s.split(':').collect();
        let rest: &[&str] = if parts.len() >= 2 && parts[0] == "0" {
            &parts[1..]
        } else {
            &parts[..]
        };
        let pick_by_type = |mt: MediaType, nth: usize| -> Result<usize> {
            ictx.streams
                .iter()
                .enumerate()
                .filter(|(_, st)| st.codecpar.codec_type == mt)
                .nth(nth)
                .map(|(i, _)| i)
                .ok_or_else(|| {
                    Error::NotFound(format!("stream specifier '-map {spec}' matched no stream"))
                })
        };
        return match rest {
            ["v"] => pick_by_type(MediaType::Video, 0),
            ["a"] => pick_by_type(MediaType::Audio, 0),
            ["v", idx] => {
                let n: usize = idx
                    .parse()
                    .map_err(|_| Error::InvalidArgument(format!("invalid -map '{spec}'")))?;
                pick_by_type(MediaType::Video, n)
            }
            ["a", idx] => {
                let n: usize = idx
                    .parse()
                    .map_err(|_| Error::InvalidArgument(format!("invalid -map '{spec}'")))?;
                pick_by_type(MediaType::Audio, n)
            }
            [idx] => {
                let n: usize = idx
                    .parse()
                    .map_err(|_| Error::InvalidArgument(format!("invalid -map '{spec}'")))?;
                if n < ictx.streams.len() {
                    Ok(n)
                } else {
                    Err(Error::NotFound(format!(
                        "stream specifier '-map {spec}' out of range (input has {} streams)",
                        ictx.streams.len()
                    )))
                }
            }
            _ => Err(Error::InvalidArgument(format!(
                "unsupported -map specifier '{spec}'"
            ))),
        };
    }

    if ictx.streams.len() <= 1 {
        return Ok(0);
    }

    // Automatic selection when output is explicitly audio-only (e.g. `.wav`/`.dsf`
    // or audio options `-ar`/`-ac`/`-sample_fmt`).
    let want_audio = matches!(cli.output_format.as_deref(), Some("wav" | "dsf"))
        || cli.output_url.ends_with(".wav")
        || cli.output_url.ends_with(".dsf")
        || cli.output_sample_rate.is_some()
        || cli.output_channels.is_some()
        || cli.output_sample_fmt.is_some();

    if want_audio
        && let Some((i, _)) = ictx
            .streams
            .iter()
            .enumerate()
            .find(|(_, st)| st.codecpar.codec_type == MediaType::Audio)
    {
        return Ok(i);
    }
    if let Some((i, _)) = ictx
        .streams
        .iter()
        .enumerate()
        .find(|(_, st)| st.codecpar.codec_type == MediaType::Video)
    {
        return Ok(i);
    }
    Ok(0)
}

/// Stream-copy pipeline (`-c copy` / `-c:v copy` / `-c:a copy`):
/// `demux -> [input_bsf] -> [output_bsf] -> mux` without decoding or re-encoding.
fn transcode_stream_copy(
    cli: &Cli,
    ictx: &mut InputFormatContext,
    sel_idx: usize,
    in_st: &Stream,
) -> Result<Stats> {
    let mut in_bsf = build_bsf(cli.input_bsf.as_deref(), &in_st.codecpar, in_st.time_base)?;
    let mid_par = in_bsf
        .as_ref()
        .map(|b| b.par_out.clone())
        .unwrap_or_else(|| in_st.codecpar.clone());
    let mid_tb = in_bsf
        .as_ref()
        .map(|b| b.time_base_out)
        .unwrap_or(in_st.time_base);
    let mut out_bsf = build_bsf(cli.output_bsf.as_deref(), &mid_par, mid_tb)?;

    let mut out_st = in_st.clone();
    if let Some(b) = out_bsf.as_ref() {
        out_st.codecpar = b.par_out.clone();
        out_st.time_base = b.time_base_out;
    } else {
        out_st.codecpar = mid_par;
        out_st.time_base = mid_tb;
    }

    let mux_opts = crate::format::MuxOptions {
        image2: crate::format::image2::Image2MuxOptions {
            url: cli.output_url.clone(),
            start_number: cli.output_start_number.unwrap_or(1),
            update: cli.output_update,
            frame_pts: cli.output_frame_pts,
            atomic_writing: cli.output_atomic_writing,
        },
    };
    let mut octx = OutputFormatContext::create_with_options(
        &cli.output_url,
        cli.output_format.as_deref(),
        out_st.clone(),
        &mux_opts,
    )?;
    octx.write_header()?;
    dump::dump_output(&octx);

    let mut stats = Stats {
        frames: 0,
        bytes: 0,
        time_base: out_st.time_base,
        last_pts: 0,
        last_duration: 1,
        started: Instant::now(),
    };

    loop {
        if let Some(max) = cli.output_max_frames
            && stats.frames >= max
        {
            break;
        }
        match ictx.read_frame() {
            Ok(pkt) => {
                if pkt.stream_index as usize != sel_idx {
                    continue;
                }
                if let Some(bsf) = in_bsf.as_mut() {
                    match bsf.send_packet(Some(pkt)) {
                        Ok(()) => {
                            let mut hit_eof = false;
                            loop {
                                match bsf.receive_packet() {
                                    Ok(fp) => write_packet_filtered(
                                        &mut octx,
                                        &mut out_bsf,
                                        fp,
                                        &mut stats,
                                    )?,
                                    Err(Error::Again) => break,
                                    Err(Error::Eof) => {
                                        hit_eof = true;
                                        break;
                                    }
                                    Err(e) => return Err(e),
                                }
                            }
                            if hit_eof {
                                break;
                            }
                        }
                        Err(Error::Eof) => break,
                        Err(e) => return Err(e),
                    }
                } else {
                    write_packet_filtered(&mut octx, &mut out_bsf, pkt, &mut stats)?;
                }
            }
            Err(Error::Eof) => {
                if let Some(bsf) = in_bsf.as_mut() {
                    let _ = bsf.send_packet(None);
                    loop {
                        match bsf.receive_packet() {
                            Ok(fp) => {
                                write_packet_filtered(&mut octx, &mut out_bsf, fp, &mut stats)?
                            }
                            Err(Error::Again) | Err(Error::Eof) => break,
                            Err(e) => return Err(e),
                        }
                    }
                }
                break;
            }
            Err(e) => return Err(e),
        }
    }
    flush_output_bsf(&mut octx, &mut out_bsf, &mut stats)?;
    octx.write_trailer()?;
    Ok(stats)
}

fn write_packet(octx: &mut OutputFormatContext, pkt: &Packet, stats: &mut Stats) -> Result<()> {
    octx.write_frame(pkt)?;
    stats.frames += 1;
    stats.bytes += pkt.size() as u64;
    if pkt.pts != crate::NOPTS {
        stats.last_pts = pkt.pts.max(stats.last_pts);
    }
    stats.last_duration = pkt.duration.max(1);
    Ok(())
}

/// The final `print_report(1, …)` line, ffmpeg-shaped:
/// `frame=   10 fps=0.0 q=-0.0 Lsize=     180KiB time=00:00:01.00 bitrate=1475.5kbits/s speed=591x`
fn print_summary(stats: &Stats) {
    let elapsed = stats.started.elapsed().as_secs_f64();
    let fps = if elapsed > 0.0 {
        stats.frames as f64 / elapsed
    } else {
        0.0
    };
    // Progress time counts through the END of the last frame (pts+duration),
    // which is why ffmpeg prints 00:00:01.00 for 10 frames at 10 fps.
    let end_pts = stats.last_pts + stats.last_duration;
    let secs = end_pts as f64 * stats.time_base.to_f64();
    // print_report: `size=%8.0fKiB` (rounded, width 8).
    let kib = stats.bytes as f64 / 1024.0;
    let bitrate = if secs > 0.0 {
        stats.bytes as f64 * 8.0 / secs / 1000.0
    } else {
        0.0
    };
    let speed = if secs > 0.0 {
        secs / elapsed.max(1e-9)
    } else {
        0.0
    };
    log_info!(
        None,
        "frame={:5} fps={:4.1} q=-0.0 Lsize={kib:8.0}KiB time={} bitrate={bitrate:.1}kbits/s speed={speed:.0}x",
        stats.frames,
        fps,
        dump::progress_time_string(end_pts, stats.time_base),
    );
}

// ---------------------------------------------------------------------------
// Audio path (Phase 4b): demux → PcmDecoder → swresample → PcmEncoder → mux
// ---------------------------------------------------------------------------

/// `-sample_fmt`'s packed mapping plus an explicit planar rejection.
fn cli_sample_fmt(
    cli: &Cli,
    fallback: crate::util::samplefmt::SampleFormat,
) -> Result<crate::util::samplefmt::SampleFormat> {
    use crate::util::samplefmt::SampleFormat;
    let fmt = match &cli.output_sample_fmt {
        Some(name) => SampleFormat::from_name(name)
            .ok_or_else(|| Error::InvalidArgument(format!("Unknown sample format '{name}'")))?,
        None => fallback,
    };
    if fmt.is_planar() {
        return Err(Error::InvalidArgument(format!(
            "planar sample format '{}' cannot be stored in WAV; use a packed format",
            fmt.name()
        )));
    }
    Ok(fmt)
}

/// The audio transcode loop — `transcode()`'s AVMEDIA_TYPE_AUDIO branch.
fn transcode_audio(
    cli: &Cli,
    ictx: &mut InputFormatContext,
    sel_idx: usize,
    in_st: &Stream,
) -> Result<Stats> {
    use crate::{
        codec::{
            audio::pcm::{PcmDecoder, PcmEncoder, codec_id_for_packed_le},
            params::MediaType,
            traits::{AudioDecoder, AudioEncoder},
        },
        util::{audio_frame::AudioFrame, channel_layout::ChannelLayout},
    };

    // ---- decoder ----------------------------------------------------------
    // Codec dispatch: PCM family direct, MP3/AAC through their decoders
    // (FLTP out, resampled to the output format below like every source).
    let mut pcm_decoder;
    let mut mp3_decoder;
    let mut aac_decoder;
    let mut flac_decoder;
    let mut ac3_decoder;
    let mut adpcm_decoder;
    let mut g728_decoder;
    let mut dsd_decoder;
    enum AnyDecoder<'a> {
        Pcm(&'a mut PcmDecoder),
        Mp3(&'a mut crate::codec::audio::mp3::Mp3Decoder),
        Aac(&'a mut crate::codec::audio::aac::AacDecoder),
        Flac(&'a mut crate::codec::audio::flac::FlacDecoder),
        Ac3(&'a mut crate::codec::audio::ac3::Ac3Decoder),
        Adpcm(&'a mut crate::codec::audio::adpcm::AdpcmDecoder),
        G728(&'a mut crate::codec::audio::g728::G728Decoder),
        Dsd(&'a mut crate::codec::audio::dsd::DsdDecoder),
    }
    impl AnyDecoder<'_> {
        fn send_packet(&mut self, p: Option<&Packet>) -> Result<()> {
            match self {
                AnyDecoder::Pcm(d) => AudioDecoder::send_packet(*d, p),
                AnyDecoder::Mp3(d) => AudioDecoder::send_packet(*d, p),
                AnyDecoder::Aac(d) => AudioDecoder::send_packet(*d, p),
                AnyDecoder::Flac(d) => AudioDecoder::send_packet(*d, p),
                AnyDecoder::Ac3(d) => AudioDecoder::send_packet(*d, p),
                AnyDecoder::Adpcm(d) => AudioDecoder::send_packet(*d, p),
                AnyDecoder::G728(d) => AudioDecoder::send_packet(*d, p),
                AnyDecoder::Dsd(d) => AudioDecoder::send_packet(*d, p),
            }
        }
        fn receive_frame(&mut self) -> Result<crate::util::audio_frame::AudioFrame> {
            match self {
                AnyDecoder::Pcm(d) => AudioDecoder::receive_frame(*d),
                AnyDecoder::Mp3(d) => AudioDecoder::receive_frame(*d),
                AnyDecoder::Aac(d) => AudioDecoder::receive_frame(*d),
                AnyDecoder::Flac(d) => AudioDecoder::receive_frame(*d),
                AnyDecoder::Ac3(d) => AudioDecoder::receive_frame(*d),
                AnyDecoder::Adpcm(d) => AudioDecoder::receive_frame(*d),
                AnyDecoder::G728(d) => AudioDecoder::receive_frame(*d),
                AnyDecoder::Dsd(d) => AudioDecoder::receive_frame(*d),
            }
        }
    }
    let mut decoder = match in_st.codecpar.codec_id {
        CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3 => {
            mp3_decoder = crate::codec::audio::mp3::Mp3Decoder::new();
            AudioDecoder::init(&mut mp3_decoder, &in_st.codecpar)?;
            AnyDecoder::Mp3(&mut mp3_decoder)
        }
        CodecId::Aac => {
            aac_decoder = crate::codec::audio::aac::AacDecoder::new();
            AudioDecoder::init(&mut aac_decoder, &in_st.codecpar)?;
            AnyDecoder::Aac(&mut aac_decoder)
        }
        CodecId::Flac => {
            flac_decoder = crate::codec::audio::flac::FlacDecoder::new();
            AudioDecoder::init(&mut flac_decoder, &in_st.codecpar)?;
            AnyDecoder::Flac(&mut flac_decoder)
        }
        CodecId::Ac3 => {
            ac3_decoder = crate::codec::audio::ac3::Ac3Decoder::new();
            AudioDecoder::init(&mut ac3_decoder, &in_st.codecpar)?;
            AnyDecoder::Ac3(&mut ac3_decoder)
        }
        CodecId::G728 => {
            g728_decoder = crate::codec::audio::g728::G728Decoder::new();
            AudioDecoder::init(&mut g728_decoder, &in_st.codecpar)?;
            AnyDecoder::G728(&mut g728_decoder)
        }
        id if id.is_dsd() => {
            dsd_decoder = crate::codec::audio::dsd::DsdDecoder::new();
            AudioDecoder::init(&mut dsd_decoder, &in_st.codecpar)?;
            AnyDecoder::Dsd(&mut dsd_decoder)
        }
        id if id.is_adpcm() => {
            adpcm_decoder = crate::codec::audio::adpcm::AdpcmDecoder::new();
            AudioDecoder::init(&mut adpcm_decoder, &in_st.codecpar)?;
            AnyDecoder::Adpcm(&mut adpcm_decoder)
        }
        id if crate::codec::audio::pcm::sample_fmt(id).is_some() => {
            pcm_decoder = PcmDecoder::new();
            AudioDecoder::init(&mut pcm_decoder, &in_st.codecpar)?;
            AnyDecoder::Pcm(&mut pcm_decoder)
        }
        id => {
            return Err(Error::Unsupported(format!(
                "no decoder for codec '{}' on this path",
                id.name()
            )));
        }
    };

    // ---- output parameters (ffmpeg_filter.c's ofilter for audio) ----------
    let out_rate = cli.output_sample_rate.unwrap_or(in_st.codecpar.sample_rate);
    let out_layout = match cli.output_channels {
        Some(n) => ChannelLayout::default_for(n),
        None => {
            // The graph-negotiation default again: an UNSPEC input layout
            // must not ride into swr as the OUT side (init normalizes
            // s.out_ch_layout to native; unspec frames then compare as
            // CHANGED, swresample_frame.c:84-89).
            if in_st.codecpar.ch_layout.order == crate::util::channel_layout::Order::Unspecified {
                ChannelLayout::default_for(in_st.codecpar.ch_layout.nb_channels)
            } else {
                in_st.codecpar.ch_layout
            }
        }
    };
    let explicit_codec = match cli.output_codec.as_deref() {
        Some(name) => Some(CodecId::from_name(name).ok_or_else(|| {
            Error::InvalidArgument(format!("Unknown audio output codec '{name}'"))
        })?),
        None => None,
    };
    let is_dsf_out = cli.output_format.as_deref() == Some("dsf")
        || (cli.output_format.is_none() && cli.output_url.ends_with(".dsf"))
        || explicit_codec.is_some_and(CodecId::is_dsd);
    let fallback = if is_dsf_out {
        crate::util::samplefmt::SampleFormat::Flt
    } else if let Some(cid) = explicit_codec
        && let Some(fmt) = crate::codec::audio::pcm::sample_fmt(cid)
    {
        fmt
    } else if in_st.codecpar.sample_fmt.is_planar() {
        crate::util::samplefmt::SampleFormat::S16
    } else {
        in_st.codecpar.sample_fmt
    };
    let out_fmt = cli_sample_fmt(cli, fallback)?;
    let codec_id = if let Some(cid) = explicit_codec {
        cid
    } else if is_dsf_out {
        CodecId::DsdLsbfPlanar
    } else {
        codec_id_for_packed_le(out_fmt)
            .ok_or_else(|| Error::Unsupported(format!("no PCM codec for '{}'", out_fmt.name())))?
    };

    let mut out_par = CodecParameters {
        codec_type: MediaType::Audio,
        codec_id,
        sample_rate: out_rate,
        ch_layout: out_layout,
        sample_fmt: out_fmt,
        ..CodecParameters::default()
    };
    if is_dsf_out {
        out_par.block_align =
            (out_layout.nb_channels * crate::codec::audio::dsd::DSD_PLANAR_FRAME_SIZE) as i32;
        out_par.bit_rate = out_layout.nb_channels as i64 * 8 * out_rate as i64;
    } else {
        out_par.block_align = (out_layout.nb_channels * out_fmt.bytes_per_sample()) as i32;
        out_par.bit_rate = out_par.block_align as i64 * 8 * out_rate as i64;
    }

    let mut out_st = Stream::new_audio(0);
    out_st.codecpar = out_par.clone();
    out_st.set_pts_info(1, out_rate as i64);

    let mux_opts = crate::format::MuxOptions {
        image2: crate::format::image2::Image2MuxOptions {
            url: cli.output_url.clone(),
            start_number: cli.output_start_number.unwrap_or(1),
            update: cli.output_update,
            frame_pts: cli.output_frame_pts,
            atomic_writing: cli.output_atomic_writing,
        },
    };
    let mut octx = OutputFormatContext::create_with_options(
        &cli.output_url,
        cli.output_format.as_deref(),
        out_st.clone(),
        &mux_opts,
    )?;
    octx.write_header()?;

    // ---- converter + encoder ----------------------------------------------
    let need_swr = out_rate != in_st.codecpar.sample_rate
        || out_layout.nb_channels != in_st.codecpar.ch_layout.nb_channels
        || out_layout.mask != in_st.codecpar.ch_layout.mask
        || out_fmt != in_st.codecpar.sample_fmt;
    let mut swr = if need_swr {
        let mut s = crate::swresample::SwrContext::alloc_set_opts2(
            None,
            &out_layout,
            out_fmt,
            out_rate,
            &in_st.codecpar.ch_layout,
            in_st.codecpar.sample_fmt,
            in_st.codecpar.sample_rate,
        )?;
        s.init()?;
        Some(s)
    } else {
        None
    };

    let mut encoder: Box<dyn AudioEncoder> = if is_dsf_out {
        Box::new(crate::codec::audio::dsd::DsdEncoder::new())
    } else {
        Box::new(PcmEncoder::new())
    };
    encoder.init(&out_par)?;

    let mut in_bsf = build_bsf(cli.input_bsf.as_deref(), &in_st.codecpar, in_st.time_base)?;
    let mut out_bsf = build_bsf(
        cli.output_bsf.as_deref(),
        &out_st.codecpar,
        out_st.time_base,
    )?;

    let mut stats = Stats {
        frames: 0,
        bytes: 0,
        time_base: out_st.time_base,
        last_pts: 0,
        last_duration: 1,
        started: Instant::now(),
    };

    // The frame pump: decode → (convert) → encode. Output pts run on a
    // sample counter (swr_next_pts's linear-chain equivalent).
    let mut out_pts: i64 = 0;
    let mut push_frame = |swr: &mut Option<crate::swresample::SwrContext>,
                          encoder: &mut Box<dyn AudioEncoder>,
                          out_bsf: &mut Option<BsfContext>,
                          frame: &AudioFrame,
                          octx: &mut OutputFormatContext,
                          stats: &mut Stats|
     -> Result<()> {
        let converted: Vec<AudioFrame> = match swr {
            Some(s) => {
                let mut out = AudioFrame {
                    format: out_fmt,
                    ch_layout: out_layout,
                    sample_rate: out_rate,
                    time_base: out_st.time_base,
                    ..AudioFrame::default()
                };
                let n = s.convert_frame(Some(&mut out), Some(frame))?;
                out.pts = frame.pts;
                if n > 0 {
                    out.nb_samples = n;
                    vec![out]
                } else {
                    vec![]
                }
            }
            None => vec![frame.clone()],
        };
        for f in &converted {
            let mut f = f.clone();
            f.pts = out_pts;
            out_pts += f.nb_samples as i64;
            f.duration = f.nb_samples as i64;
            encoder.send_frame(Some(&f))?;
            loop {
                match encoder.receive_packet() {
                    Ok(pkt) => write_packet_filtered(octx, out_bsf, pkt, stats)?,
                    Err(Error::Again) => break,
                    Err(Error::Eof) => break,
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    };

    let mut eof = false;
    let mut in_bsf_queue: std::collections::VecDeque<Packet> = std::collections::VecDeque::new();
    let apply_pkt_skip = !matches!(
        in_st.codecpar.codec_id,
        CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3 | CodecId::Aac
    );
    let mut pending_skip: usize = 0;
    let mut pending_discard: usize = 0;
    'pipeline: loop {
        if !eof {
            if let Some(pkt) = in_bsf_queue.pop_front() {
                if apply_pkt_skip {
                    if pkt.skip_samples > 0 {
                        pending_skip = pkt.skip_samples as usize;
                    }
                    pending_discard = pkt.discard_padding as usize;
                }
                decoder.send_packet(Some(&pkt))?;
            } else {
                match ictx.read_frame() {
                    Ok(pkt) => {
                        if pkt.stream_index as usize != sel_idx {
                            continue;
                        }
                        if let Some(bsf) = in_bsf.as_mut() {
                            match bsf.send_packet(Some(pkt)) {
                                Ok(()) => loop {
                                    match bsf.receive_packet() {
                                        Ok(fp) => in_bsf_queue.push_back(fp),
                                        Err(Error::Again) => break,
                                        Err(Error::Eof) => {
                                            eof = true;
                                            break;
                                        }
                                        Err(e) => return Err(e),
                                    }
                                },
                                Err(Error::Eof) => eof = true,
                                Err(e) => return Err(e),
                            }
                            if let Some(fp) = in_bsf_queue.pop_front() {
                                if apply_pkt_skip {
                                    if fp.skip_samples > 0 {
                                        pending_skip = fp.skip_samples as usize;
                                    }
                                    pending_discard = fp.discard_padding as usize;
                                }
                                decoder.send_packet(Some(&fp))?;
                            } else if eof {
                                decoder.send_packet(None)?;
                            } else {
                                continue;
                            }
                        } else {
                            if apply_pkt_skip {
                                if pkt.skip_samples > 0 {
                                    pending_skip = pkt.skip_samples as usize;
                                }
                                pending_discard = pkt.discard_padding as usize;
                            }
                            decoder.send_packet(Some(&pkt))?;
                        }
                    }
                    Err(Error::Eof) => {
                        if let Some(bsf) = in_bsf.as_mut() {
                            bsf.send_packet(None)?;
                            loop {
                                match bsf.receive_packet() {
                                    Ok(fp) => in_bsf_queue.push_back(fp),
                                    Err(Error::Again) | Err(Error::Eof) => break,
                                    Err(e) => return Err(e),
                                }
                            }
                        }
                        if let Some(fp) = in_bsf_queue.pop_front() {
                            if apply_pkt_skip {
                                if fp.skip_samples > 0 {
                                    pending_skip = fp.skip_samples as usize;
                                }
                                pending_discard = fp.discard_padding as usize;
                            }
                            decoder.send_packet(Some(&fp))?;
                        } else {
                            decoder.send_packet(None)?;
                            eof = true;
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        loop {
            match decoder.receive_frame() {
                Ok(mut frame) => {
                    // Apply AV_PKT_DATA_SKIP_SAMPLES (leading skip + trailing discard_padding)
                    // just like FFmpeg's libavcodec/decode.c:discard_samples.
                    if apply_pkt_skip && (pending_skip > 0 || pending_discard > 0) {
                        let drop_head = pending_skip.min(frame.nb_samples);
                        pending_skip -= drop_head;
                        let rem = frame.nb_samples - drop_head;
                        let drop_tail = pending_discard.min(rem);
                        pending_discard = 0;
                        let keep = rem - drop_tail;
                        if keep == 0 {
                            continue;
                        }
                        if drop_head > 0 || drop_tail > 0 {
                            frame = slice_audio_frame(&frame, drop_head, keep)?;
                        }
                    }
                    // ffmpeg's filtergraph negotiates REAL layouts before
                    // swr sees a frame (aformat defaults); the port's CLI
                    // path normalizes UNSPEC decoder layouts the same way
                    // (av_channel_layout_compare treats unspec-vs-native
                    // as CHANGED, swresample_frame.c:79-81 + chl.c:820).
                    if frame.ch_layout.order == crate::util::channel_layout::Order::Unspecified {
                        frame.ch_layout = crate::util::channel_layout::ChannelLayout::default_for(
                            frame.ch_layout.nb_channels,
                        );
                    }
                    push_frame(
                        &mut swr,
                        &mut encoder,
                        &mut out_bsf,
                        &frame,
                        &mut octx,
                        &mut stats,
                    )?;
                }
                Err(Error::Again) => break,
                Err(Error::Eof) => {
                    // Drain the resampler's delay (swr_convert with NULL in).
                    if let Some(s) = swr.as_mut() {
                        loop {
                            let mut out = AudioFrame {
                                format: out_fmt,
                                ch_layout: out_layout,
                                sample_rate: out_rate,
                                time_base: out_st.time_base,
                                ..AudioFrame::default()
                            };
                            let n = s.convert_frame(Some(&mut out), None)?;
                            if n == 0 {
                                break;
                            }
                            out.nb_samples = n;
                            out.pts = out_pts;
                            out.duration = n as i64;
                            out_pts += n as i64;
                            encoder.send_frame(Some(&out))?;
                            loop {
                                match encoder.receive_packet() {
                                    Ok(pkt) => write_packet_filtered(
                                        &mut octx,
                                        &mut out_bsf,
                                        pkt,
                                        &mut stats,
                                    )?,
                                    Err(Error::Again) => break,
                                    Err(Error::Eof) => break,
                                    Err(e) => return Err(e),
                                }
                            }
                        }
                    }
                    break 'pipeline;
                }
                Err(e) => return Err(e),
            }
        }
    }

    // Flush the encoder.
    encoder.send_frame(None)?;
    loop {
        match encoder.receive_packet() {
            Ok(pkt) => write_packet_filtered(&mut octx, &mut out_bsf, pkt, &mut stats)?,
            Err(Error::Again) => (),
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    flush_output_bsf(&mut octx, &mut out_bsf, &mut stats)?;

    octx.write_trailer()?;
    Ok(stats)
}

/// Slice `[offset .. offset + nb_samples]` out of an `AudioFrame` (packed or planar).
fn slice_audio_frame(
    src: &crate::util::audio_frame::AudioFrame,
    offset: usize,
    nb_samples: usize,
) -> Result<crate::util::audio_frame::AudioFrame> {
    let mut dst =
        crate::util::audio_frame::AudioFrame::alloc(src.format, src.ch_layout, nb_samples)?;
    dst.sample_rate = src.sample_rate;
    dst.time_base = src.time_base;
    dst.pts = if src.pts != crate::NOPTS {
        src.pts + offset as i64
    } else {
        crate::NOPTS
    };
    dst.duration = nb_samples as i64;
    let bps = src.format.bytes_per_sample();
    let ch = src.ch_layout.nb_channels;
    if src.format.is_planar() {
        let start = offset * bps;
        let len = nb_samples * bps;
        for c in 0..ch {
            dst.plane_mut(c)[..len].copy_from_slice(&src.plane(c)[start..start + len]);
        }
    } else {
        let stride = ch * bps;
        let start = offset * stride;
        let len = nb_samples * stride;
        dst.plane_mut(0)[..len].copy_from_slice(&src.plane(0)[start..start + len]);
    }
    Ok(dst)
}
