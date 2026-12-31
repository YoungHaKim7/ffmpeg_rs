#!/usr/bin/env python3
"""Extract AVPixFmtDescriptor entries from FFmpeg's libavutil/pixdesc.c.

The pixel-format table in `src/util/pixdesc.rs` is meant to be a literal
transcription of `av_pix_fmt_descriptors[]`. Transcribing ~25 more entries for
the image-codec formats by hand is error-prone, so this script does it:

    python3 tools/extract_pixdesc.py FFmpeg/libavutil/pixdesc.c PAL8 RGB8 ...

and prints the Rust `const DESC_*` blocks plus the `name()` / `from_name()`
match arms for the requested AV_PIX_FMT_* suffixes. The output is pasted into
pixdesc.rs (the module stays a hand-maintained table, same as C).
"""

import re
import sys

FLAG_BITS = {
    "BE": 1 << 0,
    "PAL": 1 << 1,
    "BITSTREAM": 1 << 2,
    "HWACCEL": 1 << 3,
    "PLANAR": 1 << 4,
    "RGB": 1 << 5,
    "ALPHA": 1 << 7,
    "BAYER": 1 << 8,
    "FLOAT": 1 << 9,
    "XYZ": 1 << 10,
}


def camel(suffix: str) -> str:
    """AV_PIX_FMT_RGB48BE -> Rgb48be (the port's variant naming)."""
    if suffix == "0RGB":
        return "ZeroRgb"
    if suffix == "0BGR":
        return "ZeroBgr"
    head, tail = suffix[0], suffix[1:]
    # Everything after the first letter is lower-cased: RGB48BE -> Rgb48be,
    # YUVJ420P -> Yuvj420p, PAL8 -> Pal8, RGB4_BYTE -> Rgb4Byte.
    tail = tail.lower().replace("_byte", "Byte")
    return head + tail


def parse(src: str):
    """Yield (suffix, name, alias, nb_components, log2_w, log2_h, comps, flags)."""
    entry_re = re.compile(r"^\s+\[AV_PIX_FMT_([A-Z0-9_]+)\]\s*=\s*\{", re.M)
    pos = 0
    while True:
        m = entry_re.search(src, pos)
        if not m:
            return
        depth = 1
        i = m.end()
        while i < len(src) and depth > 0:
            ch = src[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        body = src[m.end():i - 1]
        pos = i
        suffix = m.group(1)

        def field(key, conv=str, default=None):
            fm = re.search(r"\.%s\s*=\s*([^,]+)" % key, body)
            return conv(fm.group(1).strip()) if fm else default

        name = field("name").strip('"')
        alias_m = re.search(r'\.alias\s*=\s*"([^"]*)"', body)
        alias = alias_m.group(1) if alias_m else None
        ncomp = field("nb_components", int, 0)
        lw = field("log2_chroma_w", int, 0)
        lh = field("log2_chroma_h", int, 0)
        comps = [
            tuple(int(x) for x in c)
            for c in re.findall(
                r"\{\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\}",
                body,
            )
        ]
        flags_s = field("flags")
        flags = []
        if flags_s and "AV_PIX_FMT_FLAG" in flags_s:
            flags = re.findall(r"AV_PIX_FMT_FLAG_([A-Z]+)", flags_s)
        yield suffix, name, alias, ncomp, lw, lh, comps, flags


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src = open(sys.argv[1], encoding="utf-8").read()
    wanted = sys.argv[2:]
    table = {e[0]: e for e in parse(src)}
    missing = [w for w in wanted if w not in table]
    if missing:
        sys.exit("not found in pixdesc.c: %s" % ", ".join(missing))

    for suffix in wanted:
        _, name, alias, ncomp, lw, lh, comps, flags = table[suffix]
        const_name = "DESC_%s" % (
            "ZERO_RGB" if suffix == "0RGB" else "ZERO_BGR" if suffix == "0BGR" else suffix
        )
        comps = (comps + [(0, 0, 0, 0, 0)] * 4)[:4]
        flag_rs = "PixFmtFlags(0)"
        if flags:
            flag_rs = "PixFmtFlags::" + flags[0]
            for fl in flags[1:]:
                flag_rs += ".union(PixFmtFlags::%s)" % fl
        print("const %s: PixFmtDescriptor = PixFmtDescriptor {" % const_name)
        print('    name: "%s",' % name)
        print("    nb_components: %d," % ncomp)
        print("    log2_chroma_w: %d," % lw)
        print("    log2_chroma_h: %d," % lh)
        print("    comp: [")
        for c in comps:
            print("        c(%d, %d, %d, %d, %d)," % c)
        print("    ],")
        print("    flags: %s," % flag_rs)
        print("};")
        print()

    print("// ---- generated match arms ----")
    for suffix in wanted:
        var = camel(suffix)
        const_name = "DESC_%s" % (
            "ZERO_RGB" if suffix == "0RGB" else "ZERO_BGR" if suffix == "0BGR" else suffix
        )
        print("        PixelFormat::%s => &%s," % (var, const_name))
    print()
    for suffix in wanted:
        _, name, alias, *_ = table[suffix]
        var = camel(suffix)
        print('            PixelFormat::%s => "%s",' % (var, name))
    print()
    for suffix in wanted:
        _, name, alias, *_ = table[suffix]
        var = camel(suffix)
        names = [name]
        if alias:
            for a in alias.split(","):
                a = a.strip()
                if a and a not in names:
                    names.append(a)
        key = " | ".join('"%s"' % n for n in names)
        print("            %s => PixelFormat::%s," % (key, var))


if __name__ == "__main__":
    main()
