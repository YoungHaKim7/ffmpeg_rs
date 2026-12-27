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

#ifdef __cplusplus
}
#endif

#endif /* FFMPEG_RS_H */
