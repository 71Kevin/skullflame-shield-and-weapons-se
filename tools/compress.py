"""Compresses the painted texture sources into the game's DDS sets, per resolution package.

  python tools/compress.py <work dir> <fx dir> <out dir> [--sets 8K,4K,2K] [--items shield,sword,axe,mace]

<work dir>/<item>/ holds make_textures.py's output (8192 px diffuse and normal, 4096 px masks); <fx dir> make_fx.py's.
Writes <out dir>/<set>/textures/Tinesh/Skullflame/ (vanilla shaders) and <out dir>/<set>-PBR/textures/pbr/Tinesh/
Skullflame/ (True PBR: albedo, normal, RMAOS, emissive; for PG Patcher). Sets: 8K = full size, 4K = half, 2K = quarter
(the masks are half the diffuse size in every set). BC7 for colour and normal maps (GPU), BC1 for the environment
masks, uncompressed palettes (the NIF flames' grad_*, the effect shader records' ench_*, burn_*, burst_*)."""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_textures import VARIANTS, write_bgra_dds  # noqa: E402

TEXCONV = os.environ.get("MK_TEXCONV", r"C:\Modding\_tools\texconv\texconv.exe")
SHIFT = {"8K": 0, "4K": 1, "2K": 2}


def texconv(src, out_dir, name, fmt, size=None):
    os.makedirs(out_dir, exist_ok=True)
    args = [TEXCONV, "-nologo", "-y", "-f", fmt, "-m", "0", "-o", out_dir]
    if size:
        args += ["-w", str(size), "-h", str(size)]
    if fmt.startswith("BC7"):
        args += ["-bc", "x"] if False else []
    r = subprocess.run(args + [src], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        raise RuntimeError("texconv failed on %s: %s" % (src, r.stdout[-400:]))
    produced = os.path.join(out_dir, os.path.splitext(os.path.basename(src))[0] + ".dds")
    target = os.path.join(out_dir, name)
    if os.path.abspath(produced) != os.path.abspath(target):
        os.replace(produced, target)


def read_bgra_dds(path):
    raw = np.fromfile(path, np.uint8)
    h, w = struct.unpack_from("<II", raw, 12)
    count = struct.unpack_from("<I", raw, 28)[0]
    levels, pos = [], 128
    for i in range(count):
        hh, ww = max(h >> i, 1), max(w >> i, 1)
        levels.append(raw[pos:pos + hh * ww * 4].reshape(hh, ww, 4)[..., [2, 1, 0, 3]])
        pos += hh * ww * 4
    return levels


def resized_png(src, tmp, shift, min_size=256):
    img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    size = max(min_size, img.shape[0] >> shift)
    if size != img.shape[0]:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    path = os.path.join(tmp, os.path.basename(src))
    cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("fx")
    ap.add_argument("out")
    ap.add_argument("--sets", default="8K,4K,2K")
    ap.add_argument("--items", default="shield,sword,axe,mace")
    ap.add_argument("--pbr", action="store_true", help="also the True PBR sets (not shipped in 1.0)")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="skullflame_tex_")
    try:
        for label in a.sets.split(","):
            k = SHIFT[label]
            van = os.path.join(a.out, label, "textures", "Tinesh", "Skullflame")
            pbr = os.path.join(a.out, label + "-PBR", "textures", "pbr", "Tinesh", "Skullflame")
            for item in a.items.split(","):
                src = os.path.join(a.work, item)
                if not os.path.isdir(src):
                    print("skip", item)
                    continue
                # normal + specular: drop mips for the smaller sets, then BC7
                levels = read_bgra_dds(os.path.join(src, item + "_n.dds"))[k:]
                n_tmp = os.path.join(tmp, item + "_n.dds")
                write_bgra_dds(n_tmp, levels)
                texconv(n_tmp, van, item + "_n.dds", "BC7_UNORM")
                if a.pbr:
                    os.makedirs(pbr, exist_ok=True)
                    shutil.copyfile(os.path.join(van, item + "_n.dds"), os.path.join(pbr, item + "_n.dds"))
                    rm = resized_png(os.path.join(src, item + "_rmaos.png"), tmp, k)
                    texconv(rm, pbr, item + "_rmaos.dds", "BC7_UNORM")
                for v in VARIANTS:
                    stem = "%s_%s" % (item, v)
                    texconv(resized_png(os.path.join(src, stem + "_d.png"), tmp, k), van, stem + ".dds", "BC7_UNORM")
                    texconv(resized_png(os.path.join(src, stem + "_m.png"), tmp, k), van, stem + "_m.dds", "BC1_UNORM")
                    texconv(resized_png(os.path.join(src, stem + "_g.png"), tmp, k), van, stem + "_g.dds", "BC7_UNORM")
                    if a.pbr:
                        texconv(resized_png(os.path.join(src, stem + "_albedo.png"), tmp, k), pbr, stem + ".dds", "BC7_UNORM")
                        shutil.copyfile(os.path.join(van, stem + "_g.dds"), os.path.join(pbr, stem + "_g.dds"))
                print(label, item, "done", flush=True)
            fxo = os.path.join(van, "fx")
            for name in ("flame", "licks", "blaze", "embers", "glow"):
                texconv(os.path.join(a.fx, name + ".png"), fxo, name + ".dds", "BC7_UNORM")
            for v in VARIANTS:
                for kind in ("grad", "ench", "burn", "burst"):
                    texconv(os.path.join(a.fx, "%s_%s.png" % (kind, v)), fxo, "%s_%s.dds" % (kind, v), "R8G8B8A8_UNORM")
            print(label, "fx done", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
