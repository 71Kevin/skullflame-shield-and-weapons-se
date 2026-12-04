"""Effect textures, painted by code: a seamless greyscale flame tile (scrolls along V), an ember/spark tile, a soft glow
disc and one colour palette per variant (greyscale-to-palette lookups of the effect shaders and of the effect shader
records).

  python tools/make_fx.py <out dir> [--size 1024]

Writes PNG sources: flame.png (RGBA, grey intensity in RGB and A: thin tongues), blaze.png (fuller flames), embers.png,
glow.png, grad_<variant>.png (256 x 16, left = cold/transparent, right = white-hot)."""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_textures import FIRE, VARIANTS, save_png  # noqa: E402
import noise3 as nz  # noqa: E402  (path set up by make_textures)

F = np.float32


def periodic_value(u, v, freq, seed):
    """2D value noise whose lattice repeats every freq = (fu, fv) cells (seamless tiles)."""
    fu, fv = (freq, freq) if np.ndim(freq) == 0 else freq
    x, y = u * fu, v * fv
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - ix, y - iy
    sx = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    sy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)

    def h(a, b):
        a, b = a % fu, b % fv
        return nz._u01(nz._hash(a, b, np.zeros_like(a), seed))
    return (h(ix, iy) * (1 - sx) * (1 - sy) + h(ix + 1, iy) * sx * (1 - sy) + h(ix, iy + 1) * (1 - sx) * sy +
            h(ix + 1, iy + 1) * sx * sy).astype(F)


def periodic_fbm(u, v, base, octaves, seed, ridged=False):
    fu, fv = (base, base) if np.ndim(base) == 0 else base
    out = np.zeros_like(u, dtype=F)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        n = periodic_value(u, v, (fu * 2 ** o, fv * 2 ** o), seed + 13 * o)
        if ridged:
            n = (1 - np.abs(n * 2 - 1)) ** 2
        out += F(amp) * n
        norm += amp
        amp *= 0.55
    return out / F(norm)


def flame_tile(size):
    """Tongues of flame: thin bright ridges stretched along v (the scroll direction), wavering sideways; seamless."""
    v, u = np.mgrid[0:size, 0:size].astype(F) / F(size)
    warp = periodic_fbm(u, v, (2, 3), 3, 5) - 0.5
    sway = periodic_fbm(u, v, (4, 2), 2, 6) - 0.5
    uu = (u + warp * 0.22 + sway * 0.08) % 1
    tongues = periodic_fbm(uu, v, (7, 2), 4, 7, ridged=True)
    body = periodic_fbm(uu, v, (3, 1), 3, 8)
    f = np.clip((tongues - 0.42) * 2.3, 0, 1) ** 1.6 * (0.55 + 0.6 * body)
    f = f + 0.25 * np.clip((body - 0.45) * 2.0, 0, 1)
    return np.clip(f, 0, 1)


def blaze_tile(size):
    """Fuller flames for the big fires: broad bright bodies stretched along v, split into tongues; seamless."""
    v, u = np.mgrid[0:size, 0:size].astype(F) / F(size)
    warp = periodic_fbm(u, v, (2, 2), 3, 21) - 0.5
    lift = periodic_fbm(u, v, (3, 2), 2, 22) - 0.5
    uu = (u + warp * 0.35) % 1
    vv = (v + lift * 0.15) % 1
    # several columns across the tile: any card (it shows 0.44 of the width) holds a couple of flames
    body = periodic_fbm(uu, vv, (7, 3), 5, 23)
    tongues = periodic_fbm(uu, vv, (11, 2), 4, 24, ridged=True)
    lo, hi = np.percentile(body, [42, 97])
    f = np.clip((body - lo) / (hi - lo), 0, 1) ** 1.4 * np.clip(0.2 + 1.1 * tongues ** 1.4, 0, 1)
    # even out the columns (a card's window must not fall in a dark lane)
    row = np.tile(f.mean(0, keepdims=True), (1, 3))                    # wrap round: blur three copies
    col = cv2.GaussianBlur(row, (0, 0), size * 0.05)[:, size:2 * size]
    f = f * np.clip(f.mean() / np.maximum(col, 1e-4), 0.5, 2.5)
    return np.clip(f * 1.8, 0, 1)


def ember_tile(size, count=70, seed=3):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), F)
    for _ in range(count):
        x, y = rng.uniform(0, size, 2)
        r = rng.uniform(0.6, 2.2) * size / 512
        length = rng.uniform(3, 9) * r
        b = rng.uniform(0.5, 1.0)
        for dx in (-size, 0, size):
            for dy in (-size, 0, size):
                cv2.ellipse(img, (int((x + dx) * 16), int((y + dy) * 16)), (int(r * 16), int(length * 16)), 0, 0, 360,
                            float(b), -1, cv2.LINE_AA, 4)
    img = cv2.GaussianBlur(img, (0, 0), size / 900) + cv2.GaussianBlur(img, (0, 0), size / 180) * 0.6
    return np.clip(img, 0, 1)


def glow_disc(size):
    v, u = np.mgrid[0:size, 0:size].astype(F)
    r = np.hypot(u - (size - 1) / 2, v - (size - 1) / 2) / (size / 2)
    return np.clip(1 - r, 0, 1) ** 2.2


def palette(stops, width=256, height=16):
    t = np.linspace(0, 1, width, dtype=F)
    row = nz.ramp(t, stops)
    return np.repeat(row[None], height, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=1024)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def grey_rgba(x):
        g = np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
        return np.dstack([g, g, g, g])
    save_png(os.path.join(a.out, "flame.png"), grey_rgba(flame_tile(a.size)))
    save_png(os.path.join(a.out, "blaze.png"), grey_rgba(blaze_tile(a.size)))
    save_png(os.path.join(a.out, "embers.png"), grey_rgba(ember_tile(a.size // 2)))
    save_png(os.path.join(a.out, "glow.png"), grey_rgba(glow_disc(256)))
    for v in VARIANTS:
        save_png(os.path.join(a.out, "grad_%s.png" % v), np.clip(np.round(palette(FIRE[v]) * 255), 0, 255).astype(np.uint8))
    print("FX written to", a.out)


if __name__ == "__main__":
    main()
