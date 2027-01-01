/*
 * ffmpeg_rs C-ABI Header (compatible with macOS arm64 & x86_64 Linux/macOS)
 *
 * Exposes the Rust SIMD (ARM64 NEON / x86_64 SSE2+AVX2+FMA3) and parallel
 * libavutil, libswscale, and libswresample entrypoints with `ffrs_` prefixes
 * so host programs can link alongside upstream FFmpeg without symbol clashes.
 */

#ifndef FFMPEG_RS_H
#define FFMPEG_RS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ABI-identical to FFmpeg's AVRational (libavutil/rational.h) */
typedef struct FfrsAVRational {
    int num;
    int den;
} FfrsAVRational;

typedef struct FfrsSwsContext FfrsSwsContext;
typedef struct FfrsSwrContext FfrsSwrContext;
typedef struct FfrsVideoDecoder FfrsVideoDecoder;

/* libavutil: CPU flags, OS monotonic clock, 64B-aligned SIMD heap */
int     ffrs_av_get_cpu_flags(void);
void    ffrs_av_force_cpu_flags(int flags);
int     ffrs_av_cpu_count(void);
void    ffrs_av_cpu_force_count(int count);
size_t  ffrs_av_cpu_max_align(void);
int64_t ffrs_av_gettime_relative(void);

void   *ffrs_av_malloc(size_t size);
void   *ffrs_av_mallocz(size_t size);
void   *ffrs_av_realloc(void *ptr, size_t size);
void    ffrs_av_free(void *ptr);
void    ffrs_av_freep(void **arg);

/* libavutil: rational & mathematics */
int64_t        ffrs_av_gcd(int64_t a, int64_t b);
int64_t        ffrs_av_rescale(int64_t a, int64_t b, int64_t c);
int64_t        ffrs_av_rescale_rnd(int64_t a, int64_t b, int64_t c, int rnd);
int64_t        ffrs_av_rescale_q(int64_t a, FfrsAVRational bq, FfrsAVRational cq);
int            ffrs_av_reduce(int *dst_num, int *dst_den, int64_t num, int64_t den, int64_t max);
FfrsAVRational ffrs_av_d2q(double d, int max);
double         ffrs_av_bessel_i0(double x);
int            ffrs_av_get_pix_fmt(const char *name);
int            ffrs_av_get_bits_per_pixel(int pix_fmt);
int            ffrs_av_image_get_buffer_size(int pix_fmt, int width, int height, int align);
int            ffrs_av_get_bytes_per_sample(int sample_fmt);

/* libavutil/float_dsp: runtime-dispatched NEON / SSE / AVX2+FMA3 SIMD */
void  ffrs_vector_fmul(float *dst, const float *src0, const float *src1, int len);
void  ffrs_vector_fmac_scalar(float *dst, const float *src, float mul, int len);
float ffrs_scalarproduct_float(const float *v1, const float *v2, int len);

/* libswscale: SIMD + multi-threaded scaling & BT.601 conversion */
FfrsSwsContext *ffrs_sws_getContext(int src_w, int src_h, int src_fmt,
                                    int dst_w, int dst_h, int dst_fmt,
                                    int flags);
int             ffrs_sws_scale(FfrsSwsContext *ctx,
                               const uint8_t *const src_slice[],
                               const int src_stride[],
                               uint8_t *const dst[],
                               const int dst_stride[]);
void            ffrs_sws_freeContext(FfrsSwsContext *ctx);

/* libswresample: SIMD + multi-channel audio resampling */
FfrsSwrContext *ffrs_swr_alloc_init(int out_ch, int out_fmt, int out_rate,
                                    int in_ch, int in_fmt, int in_rate);
int             ffrs_swr_convert(FfrsSwrContext *ctx,
                                 uint8_t *const out[], int out_count,
                                 const uint8_t *const in[], int in_count);
void            ffrs_swr_free(FfrsSwrContext *ctx);

/* libavcodec: H.264 Baseline/Main/High profile decoder */
typedef struct FfrsH264Decoder FfrsH264Decoder;
FfrsH264Decoder *ffrs_h264_decoder_alloc(void);
int              ffrs_h264_decode_annex_b(FfrsH264Decoder *ctx,
                                          const uint8_t *data, size_t data_len,
                                          uint8_t *out_yuv, size_t out_cap,
                                          size_t *out_bytes,
                                          int *out_w, int *out_h);
void             ffrs_h264_decoder_free(FfrsH264Decoder *ctx);

/* libavcodec: ADPCM family (59 codecs incl. IMA Xbox, IMA Citrix, Rhetorex) */
typedef struct FfrsAdpcmDecoder FfrsAdpcmDecoder;
FfrsAdpcmDecoder *ffrs_adpcm_decoder_alloc(const char *codec_name,
                                           int channels, int sample_rate,
                                           int block_align,
                                           int bits_per_coded_sample,
                                           const uint8_t *extradata,
                                           size_t extradata_size);
int               ffrs_adpcm_decode(FfrsAdpcmDecoder *ctx,
                                    const uint8_t *data, size_t data_len,
                                    int16_t *out_i16,
                                    size_t max_samples_per_ch);
void              ffrs_adpcm_flush(FfrsAdpcmDecoder *ctx);
int               ffrs_adpcm_codec_supported(const char *codec_name);
void              ffrs_adpcm_decoder_free(FfrsAdpcmDecoder *ctx);

/* libavcodec: ITU-T G.728 LD-CELP decoder (8 kHz mono f32, SIMD synthesis/postfilter) */
typedef struct FfrsG728Decoder FfrsG728Decoder;
FfrsG728Decoder *ffrs_g728_decoder_alloc(void);
int              ffrs_g728_decode(FfrsG728Decoder *ctx,
                                  const uint8_t *data, size_t data_len,
                                  float *out_f32, size_t max_samples);
void             ffrs_g728_flush(FfrsG728Decoder *ctx);
void             ffrs_g728_set_postfilter(FfrsG728Decoder *ctx, int enable);
void             ffrs_g728_decoder_free(FfrsG728Decoder *ctx);

/* libavcodec / libswresample: DSD (SIMD dsd2pcm/bitrev + 9.1 dsd_msbf/planar enc) */
typedef struct FfrsDsd2Pcm    FfrsDsd2Pcm;
typedef struct FfrsDsdEncoder FfrsDsdEncoder;
FfrsDsd2Pcm    *ffrs_dsd2pcm_alloc(void);
int             ffrs_dsd2pcm_translate(FfrsDsd2Pcm *ctx, size_t samples,
                                       const uint8_t *src, size_t src_stride,
                                       float *dst, size_t dst_stride);
void            ffrs_dsd2pcm_reset(FfrsDsd2Pcm *ctx);
void            ffrs_dsd2pcm_free(FfrsDsd2Pcm *ctx);
int             ffrs_dsd_reverse_bits(const uint8_t *src, uint8_t *dst,
                                      size_t len);
int             ffrs_dsd_encode_pack(int mode, size_t channels, size_t nb_samples,
                                     const uint8_t *src, uint8_t *dst);
FfrsDsdEncoder *ffrs_dsd_encoder_alloc(int mode, int channels, int sample_rate);
int             ffrs_dsd_encode_f32(FfrsDsdEncoder *ctx,
                                    const float *pcm, size_t nb_samples,
                                    uint8_t *out_buf, size_t out_cap);
void            ffrs_dsd_encoder_free(FfrsDsdEncoder *ctx);

/* libavcodec: Bitstream Filter API (bsf.c + FFmpeg 9.1 bsfgraph.c) */
#define FFRS_EAGAIN (-11)
#define FFRS_EOF    (-541478725)

#define FFRS_BSF_SOURCE_FLAG_PUSH     (1u << 0)
#define FFRS_BSF_SOURCE_FLAG_KEEP_REF (1u << 1)
#define FFRS_BSF_SINK_FLAG_PEEK       (1u << 0)
#define FFRS_BSF_SINK_FLAG_NO_REQUEST (1u << 1)

/* AVPacketSideData descriptor matching FFmpeg enum AVPacketSideDataType (0..43) */
typedef struct FfrsPacketSideData {
    int            kind;
    const uint8_t *data;
    size_t         size;
} FfrsPacketSideData;

typedef struct FfrsBsfContext FfrsBsfContext;
typedef struct FfrsBsfGraph   FfrsBsfGraph;

int             ffrs_bsf_exists(const char *name);
FfrsBsfContext *ffrs_bsf_list_parse_str(const char *desc);
int             ffrs_bsf_set_params(FfrsBsfContext *ctx,
                                    const char *codec_name, int media_type,
                                    int sample_rate, int channels,
                                    int tb_num, int tb_den);
int             ffrs_bsf_set_option_bin(FfrsBsfContext *ctx, const char *key,
                                        const uint8_t *data, size_t data_len);
int             ffrs_bsf_set_coded_side_data(FfrsBsfContext *ctx, int kind,
                                             const uint8_t *data, size_t size);
int             ffrs_bsf_get_out_coded_side_data(const FfrsBsfContext *ctx,
                                                 int kind,
                                                 uint8_t *out_buf, size_t out_cap,
                                                 size_t *out_size);
int             ffrs_bsf_init(FfrsBsfContext *ctx);
int             ffrs_bsf_send_packet(FfrsBsfContext *ctx,
                                     const uint8_t *data, size_t data_len,
                                     int64_t pts, int64_t dts,
                                     int64_t duration, uint32_t flags);
int             ffrs_bsf_send_packet_ex(FfrsBsfContext *ctx,
                                        const uint8_t *data, size_t data_len,
                                        int64_t pts, int64_t dts,
                                        int64_t duration, uint32_t flags,
                                        const FfrsPacketSideData *side_data,
                                        size_t nb_side_data);
int             ffrs_bsf_receive_packet(FfrsBsfContext *ctx,
                                        uint8_t *out_buf, size_t out_cap,
                                        size_t *out_len,
                                        int64_t *out_pts, int64_t *out_dts,
                                        int64_t *out_duration,
                                        uint32_t *out_flags);
int             ffrs_bsf_receive_packet_ex(FfrsBsfContext *ctx,
                                           uint8_t *out_buf, size_t out_cap,
                                           size_t *out_len,
                                           int64_t *out_pts, int64_t *out_dts,
                                           int64_t *out_duration,
                                           uint32_t *out_flags,
                                           int query_sd_kind,
                                           int *out_sd_present,
                                           size_t *out_sd_count);
void            ffrs_bsf_flush(FfrsBsfContext *ctx);
void            ffrs_bsf_free(FfrsBsfContext *ctx);

/* FFmpeg 9.1 experimental BSF Graph API */
FfrsBsfGraph   *ffrs_bsf_graph_alloc(void);
int             ffrs_bsf_graph_create_filter(FfrsBsfGraph *graph,
                                             const char *filter_name,
                                             const char *instance_name,
                                             const char *args);
int             ffrs_bsf_graph_source_set_params(FfrsBsfGraph *graph, int src_id,
                                                 const char *codec_name,
                                                 int media_type,
                                                 int sample_rate, int channels,
                                                 int tb_num, int tb_den);
int             ffrs_bsf_graph_source_set_coded_side_data(FfrsBsfGraph *graph,
                                                          int src_id, int kind,
                                                          const uint8_t *data,
                                                          size_t size);
int             ffrs_bsf_graph_sink_has_coded_side_data(const FfrsBsfGraph *graph,
                                                        int sink_id, int kind);
int             ffrs_bsf_graph_link(FfrsBsfGraph *graph,
                                    int src_id, int src_pad,
                                    int dst_id, int dst_pad);
int             ffrs_bsf_graph_config(FfrsBsfGraph *graph);
int             ffrs_bsf_graph_source_add_packet(FfrsBsfGraph *graph, int src_id,
                                                 const uint8_t *data,
                                                 size_t data_len,
                                                 int64_t pts, int64_t dts,
                                                 int64_t duration,
                                                 uint32_t pkt_flags,
                                                 uint32_t src_flags);
int             ffrs_bsf_graph_source_close(FfrsBsfGraph *graph, int src_id,
                                            int64_t pts, uint32_t flags);
int             ffrs_bsf_graph_source_needs_input(const FfrsBsfGraph *graph);
FfrsAVRational  ffrs_bsf_graph_sink_get_time_base(const FfrsBsfGraph *graph,
                                                  int sink_id);
int             ffrs_bsf_graph_run_once(FfrsBsfGraph *graph);
int             ffrs_bsf_graph_sink_get_packet(FfrsBsfGraph *graph, int sink_id,
                                               uint8_t *out_buf, size_t out_cap,
                                               size_t *out_len,
                                               int64_t *out_pts, int64_t *out_dts,
                                               int64_t *out_duration,
                                               uint32_t *out_flags,
                                               uint32_t sink_flags);
void            ffrs_bsf_graph_free(FfrsBsfGraph *graph);

/* libavformat/image2 + libavcodec image codecs, PNG SIMD DSP, & zlib FFI */
int  ffrs_av_get_frame_filename2(char *buf, int buf_size, const char *path,
                                 int number, int flags);
int  ffrs_av_filename_number_test(const char *filename);
int  ffrs_zlib_version(char *out_buf, size_t out_cap);
void ffrs_png_add_bytes_l2(uint8_t *dst, const uint8_t *src1,
                           const uint8_t *src2, size_t len);
void ffrs_png_add_paeth_prediction(uint8_t *dst, const uint8_t *src,
                                   const uint8_t *top, size_t len, size_t bpp);
int  ffrs_image_decode(const char *codec_name,
                       const uint8_t *data, size_t data_len,
                       uint8_t *out_buf, size_t out_cap, size_t *out_bytes,
                       int *out_w, int *out_h, int *out_pix_fmt);
int  ffrs_image_encode(const char *codec_name,
                       int pix_fmt, int width, int height,
                       const uint8_t *src_buf, size_t src_len,
                       uint8_t *out_buf, size_t out_cap, size_t *out_bytes);

/* libavcodec / libavformat: VP8, VP9, AV1 (dav1d), parsers, IVF & Matroska */
FfrsVideoDecoder *ffrs_video_decoder_alloc(const char *codec_name);
int               ffrs_video_decoder_send_packet(FfrsVideoDecoder *ctx,
                                                 const uint8_t *data,
                                                 size_t data_len,
                                                 int64_t pts);
int               ffrs_video_decoder_receive_frame(FfrsVideoDecoder *ctx,
                                                   uint8_t *out_buf,
                                                   size_t out_cap,
                                                   size_t *out_bytes,
                                                   int *out_w, int *out_h,
                                                   int *out_pix_fmt,
                                                   int64_t *out_pts);
void              ffrs_video_decoder_free(FfrsVideoDecoder *ctx);
int               ffrs_dav1d_version(char *out_buf, size_t out_cap);
int               ffrs_vp9_split_superframe(const uint8_t *data,
                                            size_t data_len,
                                            size_t *out_offsets,
                                            size_t *out_sizes,
                                            size_t max_frames);
int               ffrs_parser_probe_packet(const char *codec_name,
                                           const uint8_t *data,
                                           size_t data_len,
                                           int *out_keyframe,
                                           int *out_w, int *out_h,
                                           int *out_sample_rate,
                                           int *out_channels);
int               ffrs_ivf_probe(const uint8_t *data, size_t data_len);
int               ffrs_matroska_probe(const uint8_t *data, size_t data_len);

#ifdef __cplusplus
}
#endif

#endif /* FFMPEG_RS_H */
