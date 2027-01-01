//! Command line parsing — the Phase 1 subset of `fftools/ffmpeg_opt.c`.
//!
//! Hand-rolled (matching the repo convention of no heavyweight deps):
//! ffmpeg's ordered-sections grammar without the general option machinery.
//!
//! ```text
//! ffmpeg_rs [global opts] [input opts] -i INPUT [output opts] OUTPUT
//!
//! global:         -y | -n | -v LEVEL | -loglevel LEVEL | -h | --help
//! input opts:     -f FMT | -pixel_format FMT | -video_size WxH | -framerate R
//! output opts:    -f FMT | -pix_fmt FMT | -s WxH
//!                  | -scale_algo nearest|bilinear|bicubic|area|gauss|sinc|lanczos|spline
//!                  | -scale_engine auto|vulkan|cpu
//! ```
//!
//! `-s` resamples through swscale — on the GPU (`vf_scale_vulkan` port)
//! when a Vulkan device is available. Deliberately absent (later phases):
//! `-r`/`-vf` (filtergraph), `-ss` (seeking), `-t`, `-an/-vn`, multiple
//! inputs/outputs.

use crate::{
    fferror::{Error, Result},
    format::image2::{PatternType, TsFromFile},
    swscale::{ScaleAlgorithm, ScaleEngine},
    util::{log::Level, pixfmt::PixelFormat, rational::Rational},
};

const USAGE: &str = "\
usage: ffmpeg_rs [global options] [[input options] -i INPUT] [output options] OUTPUT

global options:
  -y              overwrite output files without asking
  -n              never overwrite output files
  -v LEVEL        set log level (quiet|panic|fatal|error|warning|info|verbose|debug|trace)
  -h, --help      show this help

input options (before -i):
  -f FMT               force input format (y4m|rawvideo|image2|image2pipe|*_pipe|gif|mjpeg|...)
  -c[:v|:a] CODEC      force input decoder (e.g. mjpeg|png|gif|bmp|ppm|...)
  -bsf[:v|:a] S        input bitstream filter chain (e.g. 'trim=start=2:start_type=pkt_index')
  -pixel_format F      rawvideo/image2: pixel format of the samples
  -video_size WXH      rawvideo/image2: frame size, e.g. 128x96
  -framerate R         rawvideo/image2: frame rate, e.g. 25 or 30000:1001
  -start_number N      image2: first file number in sequence
  -pattern_type TYPE   image2: sequence | glob | none
  -loop 0|1            image2: loop over input image(s)
  -ts_from_file MODE   image2: none | sec | ns

output options (after -i):
  -f FMT               force output format (yuv4mpegpipe|rawvideo|wav|dsf|gif|image2|image2pipe)
  -map SPEC            select input stream (e.g. 0:v:0, 0:a:0, 0:1)
  -c[:v|:a] CODEC      output codec (copy|rawvideo|png|gif|bmp|targa|qoi|sgi|pcx|sunrast|
                       ppm|pgm|pgmyuv|pbm|pam|pfm|pcm_*|dsd_msbf|dsd_msbf_planar|dsd_lsbf_planar)
  -bsf[:v|:a] S        output bitstream filter chain (null|trim|side_data|jpegapp)
  -pix_fmt F           output pixel format (auto-negotiated for image encoders if omitted)
  -s WXH               rescale, e.g. 320x240 (Vulkan compute when available)
  -frames:v N          stop after N video frames
  -start_number N      image2: first output sequence number
  -update 0|1          image2: continuously overwrite a single output file
  -frame_pts 0|1       image2: use frame PTS as output sequence number
  -atomic_writing 0|1  image2: write temp file then atomically rename
  -vf GRAPH            filtergraph between decode and encode, e.g.
                       'null', 'scale=320:240', 'scale=320:240,format=gray'
  -ar RATE             audio: output sample rate (via swresample)
  -ac N                audio: output channel count
  -sample_fmt F        audio: u8|s16|s32|flt|dbl (+p planar variants)
  -scale_algo A        nearest | bilinear | bicubic (default) | area | gauss |
                       sinc | lanczos | spline
  -scale_engine E      auto (default) | vulkan | cpu";

/// What `-y`/`-n` decided about clobbering the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Overwrite {
    /// Neither flag: refuse if the file exists (ffmpeg prompts; a
    /// non-interactive tool errors out instead).
    #[default]
    Prompt,
    /// `-y`.
    Always,
    /// `-n`.
    Never,
}

/// Parsed command line.
#[derive(Debug, Clone)]
pub struct Cli {
    pub log_level: Level,
    pub overwrite: Overwrite,
    pub input_url: String,
    /// `-f` before `-i`.
    pub input_format: Option<String>,
    /// `-c` / `-c:v` / `-vcodec` before `-i` (optional forced input decoder).
    pub input_codec: Option<String>,
    /// `-pixel_format` (rawvideo demuxer option).
    pub input_pixel_format: Option<PixelFormat>,
    /// `-video_size WxH` (rawvideo demuxer option).
    pub input_video_size: Option<(u32, u32)>,
    /// `-framerate n[:d]` (rawvideo demuxer option).
    pub input_framerate: Option<Rational>,
    /// `-bsf` / `-bsf:v` / `-bsf:a` before `-i`: input bitstream filter chain.
    pub input_bsf: Option<String>,
    /// `-start_number N` before `-i` (`image2` demuxer).
    pub input_start_number: Option<i32>,
    /// `-start_number_range N` before `-i` (`image2` demuxer).
    pub input_start_number_range: Option<i32>,
    /// `-pattern_type sequence|glob|none` before `-i` (`image2` demuxer).
    pub input_pattern_type: PatternType,
    /// `-loop 0|1` before `-i` (`image2` / `image2pipe`).
    pub input_loop: bool,
    /// `-frame_size N` before `-i` (`image2pipe`).
    pub input_frame_size: usize,
    /// `-ts_from_file none|sec|ns` before `-i` (`image2` demuxer).
    pub input_ts_from_file: TsFromFile,
    pub output_url: String,
    /// `-map SPEC` after `-i`: input stream selection (e.g. `0:v:0`, `0:a:0`, `0:1`).
    pub map: Option<String>,
    /// `-f` after `-i`.
    pub output_format: Option<String>,
    /// `-c` / `-c:v` / `-c:a` / `-vcodec` / `-acodec` after `-i`.
    pub output_codec: Option<String>,
    /// `-bsf` / `-bsf:v` / `-bsf:a` after `-i`: output bitstream filter chain.
    pub output_bsf: Option<String>,
    /// `-start_number N` after `-i` (`image2` muxer).
    pub output_start_number: Option<i64>,
    /// `-update 0|1` after `-i` (`image2` muxer).
    pub output_update: bool,
    /// `-frame_pts 0|1` after `-i` (`image2` muxer).
    pub output_frame_pts: bool,
    /// `-atomic_writing 0|1` after `-i` (`image2` muxer).
    pub output_atomic_writing: bool,
    /// `-frames:v N` / `-vframes N` after `-i`.
    pub output_max_frames: Option<u64>,
    /// `-pix_fmt`.
    pub output_pix_fmt: Option<PixelFormat>,
    /// `-s WxH` — resample through swscale (Phase 2).
    pub output_size: Option<(u32, u32)>,
    /// `-vf GRAPH` — a filtergraph description run between decode and
    /// encode (Phase 3b): `buffersrc -> GRAPH -> buffersink`.
    pub video_filters: Option<String>,
    /// `-ar RATE` — output sample rate (audio; through swresample).
    pub output_sample_rate: Option<i32>,
    /// `-ac N` — output channel count (audio; rematrixed via swresample).
    pub output_channels: Option<usize>,
    /// `-sample_fmt FMT` — output sample format (u8|s16|s32|flt|dbl|...).
    pub output_sample_fmt: Option<String>,
    /// `-scale_algo` (default bicubic, ffmpeg's default).
    pub scale_algorithm: ScaleAlgorithm,
    /// `-scale_engine` (default auto: GPU when possible).
    pub scale_engine: ScaleEngine,
}

/// `av_parse_video_rate` subset: `n` or `n:d`.
fn parse_rate(s: &str) -> Result<Rational> {
    let bad = || Error::InvalidArgument(format!("Invalid frame rate: {s}"));
    match s.split(':').count() {
        1 => {
            let n: f64 = s.trim().parse().map_err(|_| bad())?;
            Ok(Rational::from_f64(n, i32::MAX))
        }
        2 => {
            let mut it = s.split(':');
            let n: i32 = it.next().unwrap().trim().parse().map_err(|_| bad())?;
            let d: i32 = it.next().unwrap().trim().parse().map_err(|_| bad())?;
            if n <= 0 || d <= 0 {
                return Err(bad());
            }
            Ok(Rational::new(n, d))
        }
        _ => Err(bad()),
    }
}

/// `-video_size WxH`.
fn parse_size(s: &str) -> Result<(u32, u32)> {
    let bad = || Error::InvalidArgument(format!("Invalid video size: {s}"));
    let mut it = s.splitn(2, ['x', 'X']);
    let w: u32 = it.next().unwrap().trim().parse().map_err(|_| bad())?;
    let h: u32 = it
        .next()
        .ok_or_else(bad)?
        .trim()
        .parse()
        .map_err(|_| bad())?;
    if w == 0 || h == 0 {
        return Err(bad());
    }
    Ok((w, h))
}

fn parse_pixfmt(flag: &str, s: &str) -> Result<PixelFormat> {
    PixelFormat::from_name(s).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "Invalid pixel format for {flag}: '{s}' (known: {})",
            PixelFormat::ALL
                .iter()
                .map(|f| f.name())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })
}

/// Parse argv (`ffmpeg_parse_options` subset).
pub fn parse(args: &[String]) -> Result<Cli> {
    let mut cli = Cli {
        log_level: Level::Info,
        overwrite: Overwrite::Prompt,
        input_url: String::new(),
        input_format: None,
        input_codec: None,
        input_pixel_format: None,
        input_video_size: None,
        input_framerate: None,
        input_bsf: None,
        input_start_number: None,
        input_start_number_range: None,
        input_pattern_type: PatternType::Default,
        input_loop: false,
        input_frame_size: 0,
        input_ts_from_file: TsFromFile::None,
        output_url: String::new(),
        map: None,
        output_format: None,
        output_codec: None,
        output_bsf: None,
        output_start_number: None,
        output_update: false,
        output_frame_pts: false,
        output_atomic_writing: false,
        output_max_frames: None,
        output_pix_fmt: None,
        output_size: None,
        video_filters: None,
        output_sample_rate: None,
        output_channels: None,
        output_sample_fmt: None,
        scale_algorithm: ScaleAlgorithm::Bicubic,
        scale_engine: ScaleEngine::Auto,
    };

    let mut i = 0usize;
    let mut have_input = false;
    let mut positional: Vec<String> = Vec::new();

    while i < args.len() {
        let arg = &args[i];
        let mut next = |what: &str| -> Result<String> {
            i += 1;
            args.get(i).cloned().ok_or_else(|| {
                Error::InvalidArgument(format!("Option {what} requires an argument"))
            })
        };

        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "-y" => cli.overwrite = Overwrite::Always,
            "-n" => cli.overwrite = Overwrite::Never,
            "-v" | "-loglevel" => {
                let v = next(arg)?;
                cli.log_level = Level::from_name(&v)
                    .ok_or_else(|| Error::InvalidArgument(format!("Unknown log level '{v}'")))?;
            }
            "-f" => {
                let v = next(arg)?;
                if have_input {
                    cli.output_format = Some(v);
                } else {
                    cli.input_format = Some(v);
                }
            }
            "-map" => {
                let v = next(arg)?;
                cli.map = Some(v);
            }
            "-c" | "-c:v" | "-c:a" | "-vcodec" | "-acodec" => {
                let v = next(arg)?;
                if have_input {
                    cli.output_codec = Some(v);
                } else {
                    cli.input_codec = Some(v);
                }
            }
            "-bsf" | "-bsf:v" | "-bsf:a" => {
                let v = next(arg)?;
                if have_input {
                    cli.output_bsf = Some(v);
                } else {
                    cli.input_bsf = Some(v);
                }
            }
            "-i" => {
                let v = next("-i")?;
                if have_input {
                    return Err(Error::InvalidArgument(
                        "multiple inputs are not supported in phase 1".into(),
                    ));
                }
                cli.input_url = v;
                have_input = true;
            }
            "-pixel_format" => {
                if have_input {
                    return Err(Error::InvalidArgument(
                        "-pixel_format is an input (rawvideo) option; put it before -i".into(),
                    ));
                }
                let v = next(arg)?;
                cli.input_pixel_format = Some(parse_pixfmt(arg, &v)?);
            }
            "-video_size" => {
                if have_input {
                    return Err(Error::InvalidArgument(
                        "-video_size is an input (rawvideo) option; put it before -i".into(),
                    ));
                }
                let v = next(arg)?;
                cli.input_video_size = Some(parse_size(&v)?);
            }
            "-framerate" => {
                if have_input {
                    return Err(Error::InvalidArgument(
                        "-framerate is an input (rawvideo/image2) option; put it before -i".into(),
                    ));
                }
                let v = next(arg)?;
                cli.input_framerate = Some(parse_rate(&v)?);
            }
            "-start_number" => {
                let v = next(arg)?;
                if have_input {
                    cli.output_start_number = Some(v.trim().parse().map_err(|_| {
                        Error::InvalidArgument(format!("Invalid start_number: {v}"))
                    })?);
                } else {
                    cli.input_start_number = Some(v.trim().parse().map_err(|_| {
                        Error::InvalidArgument(format!("Invalid start_number: {v}"))
                    })?);
                }
            }
            "-start_number_range" => {
                let v = next(arg)?;
                cli.input_start_number_range = Some(v.trim().parse().map_err(|_| {
                    Error::InvalidArgument(format!("Invalid start_number_range: {v}"))
                })?);
            }
            "-pattern_type" => {
                let v = next(arg)?;
                cli.input_pattern_type = PatternType::from_name(v.trim()).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "Unknown pattern_type '{v}' (sequence|glob|none)"
                    ))
                })?;
            }
            "-loop" => {
                let v = next(arg)?;
                cli.input_loop = v.trim() != "0" && v.trim() != "false";
            }
            "-frame_size" => {
                let v = next(arg)?;
                cli.input_frame_size = v
                    .trim()
                    .parse()
                    .map_err(|_| Error::InvalidArgument(format!("Invalid frame_size: {v}")))?;
            }
            "-ts_from_file" => {
                let v = next(arg)?;
                cli.input_ts_from_file = TsFromFile::from_name(v.trim()).ok_or_else(|| {
                    Error::InvalidArgument(format!("Unknown ts_from_file '{v}' (none|sec|ns)"))
                })?;
            }
            "-update" => {
                let v = next(arg)?;
                cli.output_update = v.trim() != "0" && v.trim() != "false";
            }
            "-frame_pts" => {
                let v = next(arg)?;
                cli.output_frame_pts = v.trim() != "0" && v.trim() != "false";
            }
            "-atomic_writing" => {
                let v = next(arg)?;
                cli.output_atomic_writing = v.trim() != "0" && v.trim() != "false";
            }
            "-frames:v" | "-vframes" | "-frames" => {
                let v = next(arg)?;
                cli.output_max_frames =
                    Some(v.trim().parse().map_err(|_| {
                        Error::InvalidArgument(format!("Invalid frame limit: {v}"))
                    })?);
            }
            "-pix_fmt" => {
                if !have_input {
                    return Err(Error::InvalidArgument(
                        "-pix_fmt is an output option; put it after -i".into(),
                    ));
                }
                let v = next(arg)?;
                cli.output_pix_fmt = Some(parse_pixfmt(arg, &v)?);
            }
            "-s" => {
                if !have_input {
                    return Err(Error::InvalidArgument(
                        "-s is an output option; put it after -i".into(),
                    ));
                }
                let v = next(arg)?;
                cli.output_size = Some(parse_size(&v)?);
            }
            "-scale_algo" => {
                let v = next(arg)?;
                cli.scale_algorithm = ScaleAlgorithm::from_name(&v).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "Unknown scaling algorithm '{v}' (nearest|bilinear|bicubic|area|gauss|sinc|lanczos|spline)"
                    ))
                })?;
            }
            "-scale_engine" => {
                let v = next(arg)?;
                cli.scale_engine = match v.as_str() {
                    "auto" => ScaleEngine::Auto,
                    "vulkan" => ScaleEngine::Vulkan,
                    "cpu" => ScaleEngine::Cpu,
                    other => {
                        return Err(Error::InvalidArgument(format!(
                            "Unknown scaling engine '{other}' (auto|vulkan|cpu)"
                        )));
                    }
                };
            }
            "-vf" => {
                if !positional.is_empty() {
                    return Err(Error::InvalidArgument(format!(
                        "option {arg} belongs before the output file"
                    )));
                }
                i += 1;
                let desc = args.get(i).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "option {arg} requires a graph description argument"
                    ))
                })?;
                if cli.video_filters.replace(desc.clone()).is_some() {
                    return Err(Error::InvalidArgument(format!("option {arg} given twice")));
                }
            }
            "-ar" => {
                let v = next(arg)?;
                cli.output_sample_rate =
                    Some(v.trim().parse().map_err(|_| {
                        Error::InvalidArgument(format!("Invalid sample rate: {v}"))
                    })?);
            }
            "-ac" => {
                let v = next(arg)?;
                let n: usize = v
                    .trim()
                    .parse()
                    .map_err(|_| Error::InvalidArgument(format!("Invalid channel count: {v}")))?;
                if n == 0 || n > crate::swresample::SWR_CH_MAX {
                    return Err(Error::InvalidArgument(format!(
                        "Invalid channel count: {n} (1..={})",
                        crate::swresample::SWR_CH_MAX
                    )));
                }
                cli.output_channels = Some(n);
            }
            "-sample_fmt" => {
                let v = next(arg)?;
                if crate::util::samplefmt::SampleFormat::from_name(v.trim()).is_none() {
                    return Err(Error::InvalidArgument(format!(
                        "Unknown sample format '{v}'"
                    )));
                }
                cli.output_sample_fmt = Some(v.trim().to_string());
            }
            "-r" | "-ss" => {
                return Err(Error::Unsupported(format!(
                    "option {arg} arrives with a later phase (filtergraph / seeking)"
                )));
            }
            s if s.starts_with('-') => {
                return Err(Error::InvalidArgument(format!(
                    "Unrecognized option '{s}'\n{USAGE}"
                )));
            }
            s => positional.push(s.to_string()),
        }
        i += 1;
    }

    if !have_input {
        return Err(Error::InvalidArgument(format!(
            "No input given (-i)\n{USAGE}"
        )));
    }
    if positional.len() != 1 {
        return Err(Error::InvalidArgument(format!(
            "Exactly one output file is required\n{USAGE}"
        )));
    }
    cli.output_url = positional.remove(0);
    Ok(cli)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn basic_transcode_invocation() {
        let cli = parse(&args(&[
            "-i", "in.y4m", "-f", "rawvideo", "-pix_fmt", "rgb24", "out.raw",
        ]))
        .unwrap();
        assert_eq!(cli.input_url, "in.y4m");
        assert_eq!(cli.output_url, "out.raw");
        assert_eq!(cli.output_format.as_deref(), Some("rawvideo"));
        assert_eq!(cli.output_pix_fmt, Some(PixelFormat::Rgb24));
        assert_eq!(cli.log_level, Level::Info);
    }

    #[test]
    fn input_options_section_ordering() {
        let cli = parse(&args(&[
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            "128x96",
            "-framerate",
            "25",
            "-i",
            "in.raw",
            "out.y4m",
        ]))
        .unwrap();
        assert_eq!(cli.input_format.as_deref(), Some("rawvideo"));
        assert_eq!(cli.input_pixel_format, Some(PixelFormat::Yuv420p));
        assert_eq!(cli.input_video_size, Some((128, 96)));
        assert_eq!(cli.input_framerate, Some(Rational::new(25, 1)));
        // No -f after -i → output inferred from extension.
        assert_eq!(cli.output_format, None);
    }

    #[test]
    fn framerate_accepts_colon_and_decimal() {
        assert_eq!(parse_rate("25").unwrap(), Rational::new(25, 1));
        assert_eq!(
            parse_rate("30000:1001").unwrap(),
            Rational::new(30000, 1001)
        );
        let ntsc = parse_rate("29.97").unwrap();
        assert!((ntsc.to_f64() - 29.97).abs() < 1e-6);
        assert!(parse_rate("0:0").is_err());
    }

    #[test]
    fn scale_options_parse() {
        let cli = parse(&args(&[
            "-i",
            "in.y4m",
            "-s",
            "320x240",
            "-scale_algo",
            "bilinear",
            "-scale_engine",
            "cpu",
            "out.raw",
        ]))
        .unwrap();
        assert_eq!(cli.output_size, Some((320, 240)));
        assert_eq!(cli.scale_algorithm, ScaleAlgorithm::Bilinear);
        assert_eq!(cli.scale_engine, ScaleEngine::Cpu);
        // Defaults: bicubic (ffmpeg's default) on the best engine.
        let cli = parse(&args(&["-i", "in.y4m", "out.raw"])).unwrap();
        assert_eq!(cli.scale_algorithm, ScaleAlgorithm::Bicubic);
        assert_eq!(cli.scale_engine, ScaleEngine::Auto);
        assert!(parse(&args(&["-i", "a", "-s", "320", "b"])).is_err());
        assert!(parse(&args(&["-i", "a", "-scale_algo", "fast", "b"])).is_err());
    }

    /// All eight `-scale_algo` names parse (the accepted-value list exists in
    /// 4 places — from_name, the error string, USAGE, the module doc — this
    /// pins the parsing side of the sync).
    #[test]
    fn scale_algo_new_values_parse() {
        for (name, alg) in [
            ("nearest", ScaleAlgorithm::Nearest),
            ("bilinear", ScaleAlgorithm::Bilinear),
            ("bicubic", ScaleAlgorithm::Bicubic),
            ("area", ScaleAlgorithm::Area),
            ("gauss", ScaleAlgorithm::Gauss),
            ("sinc", ScaleAlgorithm::Sinc),
            ("lanczos", ScaleAlgorithm::Lanczos),
            ("spline", ScaleAlgorithm::Spline),
        ] {
            let cli = parse(&args(&[
                "-i",
                "in.y4m",
                "-s",
                "8x8",
                "-scale_algo",
                name,
                "out.raw",
            ]))
            .unwrap_or_else(|_| panic!("{name} should parse"));
            assert_eq!(cli.scale_algorithm, alg);
        }
        assert!(parse(&args(&["-i", "a", "-scale_algo", "bicublin", "b"])).is_err());
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse(&args(&["out.y4m"])).is_err()); // no -i
        assert!(parse(&args(&["-i", "in.y4m"])).is_err()); // no output
        assert!(parse(&args(&["-i", "a.y4m", "-x", "b.raw"])).is_err()); // unknown flag
        assert!(parse(&args(&["-i", "a.y4m", "-pix_fmt", "nope", "b.raw"])).is_err());
        assert!(parse(&args(&["-v", "loud", "-i", "a.y4m", "b.raw"])).is_err());
    }
}
