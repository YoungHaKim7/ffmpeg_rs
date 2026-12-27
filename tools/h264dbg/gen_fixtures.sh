#!/bin/bash
# Regenerate the H.264 bit-exactness fixtures in /tmp (the acceptance
# references are DEFAULT ffmpeg decodes of the same files).
# /tmp is wiped periodically — rerun this before testing.
set -e
cd /tmp
for src in testsrc2 gray black; do
  if [ "$src" = testsrc2 ]; then f="testsrc2=size=128x96:rate=10"; else f="color=$src:size=128x96:rate=10"; fi
  # CAVLC baseline (regression)
  ffmpeg -y -loglevel error -f lavfi -i "$f" -t 1.5 -c:v libx264 -profile:v baseline \
    -pix_fmt yuv420p -x264-params ref=3 /tmp/h264_$src.h264
  ffmpeg -y -loglevel error -i /tmp/h264_$src.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_$src.yuv
  # CABAC main, I/P only (bf/weightp off: B slices + weighted pred are Phase C)
  ffmpeg -y -loglevel error -f lavfi -i "$f" -t 1.5 -c:v libx264 -profile:v main -bf 0 -weightp 0 \
    -pix_fmt yuv420p -x264-params ref=3 /tmp/h264_cabac_$src.h264
  ffmpeg -y -loglevel error -i /tmp/h264_cabac_$src.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_cabac_$src.yuv
done
for name in ms cabac_ms; do
  ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 \
    $( [ $name = ms ] && echo "-profile:v baseline" || echo "-profile:v main -bf 0 -weightp 0" ) \
    -pix_fmt yuv420p -x264-params ref=3:slices=4 /tmp/h264_$name.h264
  ffmpeg -y -loglevel error -i /tmp/h264_$name.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_$name.yuv
done
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 -profile:v main \
  -bf 0 -weightp 0 -crf 18 -pix_fmt yuv420p -x264-params ref=3 /tmp/h264_cabac_q18.h264
ffmpeg -y -loglevel error -i /tmp/h264_cabac_q18.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_cabac_q18.yuv
# Phase C: B slices + weighted prediction (x264 defaults: b-adapt + weightp)
for src in testsrc2 gray black; do
  if [ "$src" = testsrc2 ]; then f="testsrc2=size=128x96:rate=10"; else f="color=$src:size=128x96:rate=10"; fi
  ffmpeg -y -loglevel error -f lavfi -i "$f" -t 1.5 -c:v libx264 -profile:v main \
    -pix_fmt yuv420p /tmp/h264_b_$src.h264
  ffmpeg -y -loglevel error -i /tmp/h264_b_$src.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_b_$src.yuv
done
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 -profile:v main \
  -x264-params direct=temporal -pix_fmt yuv420p /tmp/h264_b_tem.h264
ffmpeg -y -loglevel error -i /tmp/h264_b_tem.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_b_tem.yuv
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 -profile:v main \
  -x264-params slices=4 -pix_fmt yuv420p /tmp/h264_b_ms.h264
ffmpeg -y -loglevel error -i /tmp/h264_b_ms.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_b_ms.yuv
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 -profile:v main \
  -weightp 0 -bf 1 -pix_fmt yuv420p /tmp/h264_b_bf1.h264
ffmpeg -y -loglevel error -i /tmp/h264_b_bf1.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_b_bf1.yuv
# Phase D: High profile — 8x8 transform + custom scaling matrices (CABAC + CAVLC)
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 -profile:v high \
  -pix_fmt yuv420p /tmp/h264_hi_testsrc2.h264
ffmpeg -y -loglevel error -i /tmp/h264_hi_testsrc2.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_hi_testsrc2.yuv
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 -profile:v high \
  -x264-params cqm=jvt -pix_fmt yuv420p /tmp/h264_hi_cqm.h264
ffmpeg -y -loglevel error -i /tmp/h264_hi_cqm.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_hi_cqm.yuv
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 -profile:v high \
  -bf 0 -weightp 0 -x264-params cabac=0:cqm=jvt:ref=3 -pix_fmt yuv420p /tmp/h264_hi_cavlc.h264
ffmpeg -y -loglevel error -i /tmp/h264_hi_cavlc.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_hi_cavlc.yuv
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 1.5 -c:v libx264 -profile:v high \
  -crf 18 -x264-params slices=4:direct=temporal:cqm=jvt -pix_fmt yuv420p /tmp/h264_hi_ms_tem.h264
ffmpeg -y -loglevel error -i /tmp/h264_hi_ms_tem.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_hi_ms_tem.yuv
# Phase E: MMCO + complex DPB reference management
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 2.0 -c:v libx264 -profile:v high \
  -x264-params b-pyramid=strict:ref=4:bframes=3:keyint=12 -pix_fmt yuv420p /tmp/h264_e_strict.h264
ffmpeg -y -loglevel error -i /tmp/h264_e_strict.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_e_strict.yuv
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 2.0 -c:v libx264 -profile:v high \
  -x264-params open-gop=1:keyint=10:ref=5:bframes=3 -pix_fmt yuv420p /tmp/h264_e_opengop.h264
ffmpeg -y -loglevel error -i /tmp/h264_e_opengop.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_e_opengop.yuv
ffmpeg -y -loglevel error -f lavfi -i testsrc2=size=128x96:rate=10 -t 2.0 -c:v libx264 -profile:v high \
  -x264-params ref=6:bframes=3:weightp=2:b-pyramid=normal:cqm=jvt -pix_fmt yuv420p /tmp/h264_e_ref6.h264
ffmpeg -y -loglevel error -i /tmp/h264_e_ref6.h264 -f rawvideo -pix_fmt yuv420p /tmp/h264_ref_e_ref6.yuv
ls /tmp/h264_*.h264
