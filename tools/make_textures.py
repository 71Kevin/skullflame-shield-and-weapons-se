"""Paints the texture sets of one item from its bakes, for the three variants (crimson, emerald, azure).

  python tools/make_textures.py <item> <bake dir> <anchors.json> <work dir> [--size 8192]

Every material is painted from the texel's 3D position (procedural noise in object space: no seams), the baked
ambient occlusion and pointiness, the high-poly normal map and the anchors of the item (eye sockets, blade outline,
the shield's outlines). Output in <work dir> (PNG/DDS sources at full size):
  <item>_n.dds                 normal map (DirectX) + specular in alpha, shared by the variants (BGRA, mip chain)
  <item>_<variant>_d.png       diffuse (ambient occlusion and cavity dirt painted in)
  <item>_<variant>_m.png       environment (reflection) mask, quarter size... (half of the atlas)
  <item>_<variant>_g.png       glow map (emissive colour), half of the atlas
  <item>_<variant>_albedo.png, <item>_<variant>_rmaos.png   PBR sources (albedo; roughness/metallic/AO/specular)
"""
import argparse
import json
import os
import struct
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise3 as nz  # noqa: E402
import shape2d as s2  # noqa: E402
from labels import LABEL, NAMES  # noqa: E402

F = np.float32
T0 = time.time()
VARIANTS = ["crimson", "emerald", "azure"]


def log(*a):
    print("TEX %6.1fs" % (time.time() - T0), *a, flush=True)


def rgb(*c):
    return np.array(c, F)


# ------------------------------------------------------------------ palettes
# Fire in the variant's hue the way real coloured flames look: a dark, smoky body, the colour in the middle tones and a
# pale, almost white core (saturated mid tones read as neon). Used by the NIF flames (make_fx grad_*), the glow maps
# and the painted scorching.
FIRE = {
    "crimson": [(0.0, (0.0, 0.0, 0.0)), (0.2, (0.24, 0.03, 0.01)), (0.42, (0.62, 0.13, 0.03)), (0.62, (0.88, 0.36, 0.08)),
                (0.8, (0.98, 0.62, 0.26)), (0.92, (1.0, 0.84, 0.58)), (1.0, (1.0, 0.95, 0.85))],
    "emerald": [(0.0, (0.0, 0.0, 0.0)), (0.2, (0.02, 0.13, 0.05)), (0.42, (0.08, 0.36, 0.13)), (0.62, (0.25, 0.6, 0.27)),
                (0.8, (0.5, 0.8, 0.48)), (0.92, (0.74, 0.93, 0.7)), (1.0, (0.92, 1.0, 0.9))],
    "azure": [(0.0, (0.0, 0.0, 0.0)), (0.2, (0.02, 0.05, 0.17)), (0.42, (0.07, 0.19, 0.5)), (0.62, (0.2, 0.43, 0.8)),
              (0.8, (0.46, 0.67, 0.94)), (0.92, (0.72, 0.85, 1.0)), (1.0, (0.9, 0.96, 1.0))],
}
# Aged metals (antique gold / bronze under verdigris / old silver), less saturated than new metal, tarnished in broad
# patches, worn bright only on the edges, grimy in the creases. Calibrated on the base game's own textures: its gold,
# Dwarven and silver weapons sit at 0.15-0.3 luminance with grey-leaning hues; its skulls at 0.29-0.4.
PAL = {
    "crimson": dict(metal=rgb(0.5, 0.41, 0.25), metal_hi=rgb(0.8, 0.68, 0.43), crevice=rgb(0.05, 0.04, 0.03),
                    tarnish=rgb(0.2, 0.17, 0.12), patina=None, env=0.7, gem=rgb(0.24, 0.015, 0.025),
                    gem_hi=rgb(0.78, 0.3, 0.22), cavity=rgb(0.06, 0.012, 0.006), bone_tint=rgb(1.0, 0.97, 0.93),
                    steel=rgb(0.2, 0.19, 0.19), steel_edge=rgb(0.6, 0.58, 0.56), scorch=rgb(0.14, 0.05, 0.025),
                    horn=rgb(0.09, 0.08, 0.08), leather=rgb(0.15, 0.085, 0.05), wood=rgb(0.16, 0.095, 0.06),
                    iron=rgb(0.16, 0.155, 0.15)),
    "emerald": dict(metal=rgb(0.42, 0.35, 0.22), metal_hi=rgb(0.7, 0.58, 0.38), crevice=rgb(0.04, 0.05, 0.04),
                    tarnish=rgb(0.16, 0.16, 0.12), patina=rgb(0.22, 0.31, 0.26), env=0.55, gem=rgb(0.015, 0.2, 0.07),
                    gem_hi=rgb(0.36, 0.76, 0.42), cavity=rgb(0.012, 0.045, 0.016), bone_tint=rgb(0.96, 0.98, 0.9),
                    steel=rgb(0.15, 0.165, 0.15), steel_edge=rgb(0.56, 0.6, 0.56), scorch=rgb(0.04, 0.1, 0.045),
                    horn=rgb(0.07, 0.08, 0.07), leather=rgb(0.11, 0.1, 0.065), wood=rgb(0.12, 0.1, 0.07),
                    iron=rgb(0.13, 0.145, 0.13)),
    "azure": dict(metal=rgb(0.44, 0.46, 0.49), metal_hi=rgb(0.72, 0.74, 0.77), crevice=rgb(0.035, 0.04, 0.055),
                  tarnish=rgb(0.14, 0.145, 0.16), patina=None, env=0.6, gem=rgb(0.02, 0.05, 0.26),
                  gem_hi=rgb(0.32, 0.5, 0.86), cavity=rgb(0.008, 0.018, 0.06), bone_tint=rgb(0.96, 0.97, 1.0),
                  steel=rgb(0.14, 0.155, 0.2), steel_edge=rgb(0.62, 0.66, 0.72), scorch=rgb(0.03, 0.055, 0.14),
                  horn=rgb(0.07, 0.075, 0.09), leather=rgb(0.1, 0.09, 0.1), wood=rgb(0.11, 0.1, 0.12),
                  iron=rgb(0.14, 0.15, 0.18)),
}
# the same rotations for every texel: scratches run in a few fixed directions (object space)


def _rotation(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (rz @ ry @ rx).astype(F)


SCRATCH_FRAMES = [_rotation(0.0, 0.0, 0.0), _rotation(0.6, 1.1, 0.4), _rotation(-0.8, 0.3, 1.3), _rotation(1.2, -0.7, -0.5)]


# ------------------------------------------------------------------ inputs
class Bakes:
    def __init__(self, d, size, hi=None):
        self.size = size
        self.label = np.load(os.path.join(d, "label.npy"))
        self.small = {k: np.load(os.path.join(d, k + ".npy")).astype(F) for k in ("pos", "onrm", "curv", "ao")}
        self.cov = np.load(os.path.join(d, "coverage.npy")).astype(F)
        self.s = self.small["ao"].shape[0]
        self.normal = os.path.join(d, "normal.npy")
        hit_path = os.path.join(d, "hit.npy")
        if hi and os.path.exists(hit_path):
            self.fill_misses(np.load(hit_path), hi)

    def fill_misses(self, hit, hi):
        """Texels inside an island whose bake ray missed the high mesh take the label of the nearest high vertex."""
        from scipy.spatial import cKDTree
        k = self.s / self.size
        idx = np.flatnonzero(hit.ravel() == 0)
        rows, cols = idx // self.size, idx % self.size
        inside = self.cov[np.minimum((rows * k).astype(int), self.s - 1), np.minimum((cols * k).astype(int), self.s - 1)] > 0.5
        idx, rows, cols = idx[inside], rows[inside], cols[inside]
        if not len(idx):
            return
        h = np.load(hi)
        tree = cKDTree(h["v"].astype(np.float32))
        pos = self.sample("pos", rows, cols)
        _, near = tree.query(pos, workers=-1)
        self.label.ravel()[idx] = h["label"][near].astype(np.uint8)
        log("labels filled from the high mesh at %d missed texels (%.2f%%)" % (len(idx), 100 * len(idx) / self.label.size))

    def sample(self, name, rows, cols):
        """Bilinear sample of a small map at full-size texel centres."""
        a = self.small[name]
        k = self.s / self.size
        y = np.clip((rows + 0.5) * k - 0.5, 0, self.s - 1.001)
        x = np.clip((cols + 0.5) * k - 0.5, 0, self.s - 1.001)
        y0, x0 = y.astype(np.int32), x.astype(np.int32)
        fy, fx = (y - y0).astype(F), (x - x0).astype(F)
        if a.ndim == 3:
            fy, fx = fy[:, None], fx[:, None]
        return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy) + a[y0 + 1, x0] * (1 - fx) * fy +
                a[y0 + 1, x0 + 1] * fx * fy)


class Ctx:
    """Inputs of one chunk of texels of one material."""

    def __init__(self, bakes, idx, anchors, item):
        self.n = len(idx)
        rows, cols = idx // bakes.size, idx % bakes.size
        self.pos = bakes.sample("pos", rows, cols)
        self.onrm = bakes.sample("onrm", rows, cols) * F(2) - F(1)     # baked as n * 0.5 + 0.5
        self.onrm /= np.maximum(np.linalg.norm(self.onrm, axis=1, keepdims=True), 1e-6)
        self.curv = bakes.sample("curv", rows, cols)
        self.ao = np.clip(bakes.sample("ao", rows, cols), 0, 1)
        self.anchors = anchors
        self.item = item

    def full(self, v):
        return np.full(self.n, v, F)


def convexity(c):
    """Pointiness around 0.5 -> -1 (deep crease) .. +1 (sharp edge)."""
    return np.clip((c.curv - F(0.5)) * F(9.0), -1, 1)


# ------------------------------------------------------------------ surface detail shared by the materials
# Fine detail is sized in texels, not in object units: the shield spreads its 8192 px over a much larger surface than
# the weapons (0.023 against 0.008 units a texel), and a scratch or a pore under two texels wide turns into noise.
DETAIL = [1.0]          # set per item in main(): 1.0 for the weapons' texel density, ~0.35 for the shield's


def scratches(p, seed):
    """Fine scratches (0..1, lines about two texels wide) in four directions, gathered in worn clusters: what use
    leaves on metal."""
    d = F(DETAIL[0])
    out = np.zeros(len(p), F)
    for k, R in enumerate(SCRATCH_FRAMES):
        q = (p @ R.T) * d
        line = nz.ridged(q * F(np.array([8.0, 0.45, 8.0])), 2, seed=seed + 7 * k)
        out = np.maximum(out, nz.smoothstep(0.8, 0.96, line) * nz.smoothstep(0.35, 0.7, nz.value(q * F(0.7), seed + 3 * k)))
    return out * nz.smoothstep(0.4, 0.7, nz.fbm(p * F(0.3), 3, seed=seed + 50))


def pits(p, freq, seed, size=0.16, density=0.5):
    """Small round pits (0..1) at scattered points: corrosion on metal, pores on old bone (freq at the weapons' texel
    density; scaled with DETAIL)."""
    f = F(freq * DETAIL[0])
    d1, _ = nz.cellular(p * f, seed=seed)
    keep = nz.smoothstep(1 - density, 1.2 - density, nz.value(p * (f * F(0.37)), seed + 1))    # not in every cell
    return nz.smoothstep(size, size * 0.35, d1) * keep


# ------------------------------------------------------------------ materials: each returns per-variant
# colour (N,3), env (N,), glow (N,3) or None, plus shared height (N,), spec (N,), rough (N,), metal (N,)
def m_metal(c, groove=None):
    """Aged metal: hammered (shallow dents), tarnished in broad mottled patches, scratched and pitted, polished only on
    the worn edges, grime in the creases. The highlights vary with the wear, so no face reads as smooth plastic."""
    p = c.pos
    d1, d2 = nz.cellular(p * F(0.85), seed=11)
    dent = nz.smoothstep(0.0, 0.55, d1)                     # hammer dents: shallow round hollows
    big = nz.fbm(p * F(0.06), 3, seed=12)
    mid = nz.fbm(p * F(0.45), 4, seed=13)
    fine = nz.fbm(p * F(3.2), 3, seed=14)
    mottle = nz.fbm(p * F(1.4), 3, seed=16)
    tarn = nz.smoothstep(0.38, 0.7, nz.fbm(p * F(0.14), 4, seed=15) + 0.12 * (mottle - 0.5))    # tarnished patches
    scr = scratches(p, 17)
    pit = pits(p, 3.0, 18, size=0.13, density=0.32)
    cx = convexity(c)
    wear = np.clip(nz.smoothstep(0.15, 0.7, cx) * (0.6 + 0.6 * mid) + 0.15 * nz.smoothstep(0.65, 0.85, fine), 0, 1)
    dirt = np.clip((1 - c.ao) ** 1.2 * 1.45 + nz.smoothstep(-0.15, -0.7, cx) * 0.9, 0, 1) * (0.75 + 0.45 * big)
    dirt = np.clip(dirt + 0.12 * nz.smoothstep(0.55, 0.8, mottle) * (1 - wear), 0, 1)        # grime films
    height = F(0.035) * dent + F(0.006) * fine - F(0.012) * pit - F(0.004) * scr
    if groove is not None:
        height = height - F(0.12) * groove
        dirt = np.clip(dirt + 0.85 * groove, 0, 1)
    out = {}
    for v in VARIANTS:
        P = PAL[v]
        # a darker body than painted metal: the reflections and highlights carry the metal (a light, evenly lit
        # colour reads as stone or paint)
        base = P["metal"][None] * (0.7 + 0.22 * big[:, None] + 0.12 * (mid[:, None] - 0.5) + 0.06 * (mottle[:, None] - 0.5))
        base = base + (P["tarnish"][None] - base) * (tarn[:, None] * (1 - wear[:, None]) * 0.4)
        col = base + (P["metal_hi"][None] - base) * np.clip(wear * 0.62 + scr * 0.42, 0, 1)[:, None]
        crev = P["crevice"]
        if P["patina"] is not None:
            # verdigris settles in the creases, the dents and the pits
            pat = np.clip(dirt * 1.4 + 0.45 * nz.smoothstep(0.5, 0.78, mid) + 0.6 * pit - 0.2, 0, 1)
            col = col + (P["patina"][None] - col) * (pat[:, None] * 0.65)
        col = col + (crev[None] - col) * (np.clip(dirt * 0.8 + pit * 0.35, 0, 1)[:, None])
        env = np.clip(F(P["env"]) * (0.6 + 0.4 * wear + 0.3 * scr) * (1 - 0.7 * dirt) * (1 - 0.35 * tarn) *
                      (1 - 0.6 * pit), 0, 1)
        out[v] = (col, env, None)
    spec = np.clip(0.4 + 0.35 * wear + 0.25 * scr - 0.4 * dirt - 0.15 * tarn - 0.3 * pit, 0.04, 1)
    rough = np.clip(0.46 - 0.2 * wear - 0.1 * scr + 0.35 * dirt + 0.15 * tarn + 0.08 * fine, 0.12, 0.92)
    return out, height, spec, rough, c.full(1.0)


def eye_axis(c, radius_key="radius", scale=1.15):
    """For each texel, relative to its nearest eye socket: the distance from the line the socket looks along (through
    the opening's centre, "eye"), in units of the opening's radius, and the outward axis. Glows measured this way
    are centred in the opening as seen from the front, so both eyes look straight ahead."""
    best = np.full(c.n, np.inf, F)
    rr = np.zeros(c.n, F)
    ax = np.zeros((c.n, 3), F)
    for s in c.anchors.get("sockets", []):
        e = np.asarray(s.get("eye", s["centre"]), F)
        a = np.asarray(s["axis"], F)
        w = c.pos - e
        dist = np.linalg.norm(w, axis=1)
        radial = np.linalg.norm(w - (w @ a)[:, None] * a[None], axis=1) / F(s[radius_key] * scale)
        near = dist < best
        best[near] = dist[near]
        rr[near] = radial[near]
        ax[near] = a
    return rr, ax


def has_pupils(c):
    return any("eye_radius" in s for s in c.anchors.get("sockets", []))


def near_socket(c, reach=2.2):
    best = np.zeros(c.n, F)
    for s in c.anchors.get("sockets", []):
        d = np.linalg.norm(c.pos - np.asarray(s["centre"], F), axis=1) / F(s["radius"] * reach)
        best = np.maximum(best, np.clip(1 - d, 0, 1))
    return best


def soot(c):
    """Shield only: the skull is blackened where it grows out of the burning panel (its rim, the back of the jaw)."""
    if c.item != "shield" or "panel" not in c.anchors:
        return c.full(0.0)
    z_panel = F(c.anchors["panel"]["z"])
    wob = nz.fbm(c.pos * F(0.35), 3, seed=29)
    return np.clip(nz.smoothstep(z_panel - 3.5, z_panel - 0.3, c.pos[:, 2] + F(1.4) * (wob - 0.5)), 0, 1)


def m_bone(c, teeth=False):
    """Old, weathered bone like the base game's skulls: grey-ivory going to tea-brown, porous and pitted, mottled,
    streaked where rain ran down it, dark in the creases, scorched round the eyes and sooted where it meets the fire.
    No painted cracks (hairlines read as defects at this scale)."""
    p = c.pos
    stain = nz.fbm(p * F(0.22), 4, seed=21)
    blot = nz.fbm(p * F(0.9), 3, seed=22)
    grain = nz.fbm(p * F(9.0), 2, seed=23)
    mott = nz.fbm(p * F(2.2), 3, seed=24)
    weather = nz.smoothstep(0.5, 0.8, nz.fbm(p * F(0.55), 4, seed=25))         # greyed, weathered patches
    # broad, soft stains run down the bone (y is up): a few texels would read as scratches or cracks
    sx = F(1.1 * max(DETAIL[0], 0.5))
    streak = nz.fbm(p * np.array([sx, 0.1, sx], F), 3, seed=26)
    pore = pits(p, 5.0, 27, size=0.2, density=0.4)
    cx = convexity(c)
    if teeth:
        dirt = np.clip((1 - c.ao) ** 1.4 * 1.1 + nz.smoothstep(-0.2, -0.8, cx) * 0.45, 0, 1)
    else:
        dirt = np.clip((1 - c.ao) ** 1.2 * 1.35 + nz.smoothstep(-0.15, -0.7, cx) * 0.7, 0, 1)
    worn = nz.smoothstep(0.25, 0.8, cx)                    # brows, cheekbones: rubbed smoother and a little paler
    height = F(0.008) * grain + F(0.02) * blot + F(0.006) * mott - F(0.01) * pore
    glow_near = near_socket(c)
    sooty = soot(c)
    out = {}
    for v in VARIANTS:
        P = PAL[v]
        base = rgb(0.53, 0.49, 0.41) if not teeth else rgb(0.58, 0.53, 0.42)
        col = base[None] * P["bone_tint"][None] * (0.84 + 0.18 * blot[:, None] + 0.12 * (mott[:, None] - 0.5) +
                                                   0.06 * (grain[:, None] - 0.5))
        # tea-coloured stains in broad patches, grey weathering, soft streaks of grime running down
        col = col + (rgb(0.33, 0.26, 0.17)[None] - col) * (0.45 * nz.smoothstep(0.42, 0.76, stain)[:, None])
        col = col + (rgb(0.36, 0.35, 0.32)[None] - col) * (0.22 * weather[:, None])
        col = col * (1 - 0.1 * nz.smoothstep(0.45, 0.8, streak))[:, None]
        col = col + (rgb(0.75, 0.7, 0.6)[None] * P["bone_tint"][None] - col) * (0.12 * worn[:, None])
        crease = rgb(0.09, 0.065, 0.045) if not teeth else rgb(0.2, 0.15, 0.1)
        col = col + (crease[None] - col) * (np.clip(dirt * (0.78 if not teeth else 0.65) + 0.28 * pore, 0, 1)[:, None])
        col = col + (rgb(0.05, 0.04, 0.03)[None] - col) * (0.65 * sooty[:, None])
        # fire light around the eyes scorches and tints the bone
        fire = np.asarray(nz.ramp(F(0.55) * np.ones(c.n), FIRE[v]))
        col = col + (P["scorch"][None] - col) * (0.35 * glow_near[:, None] ** 1.5)
        col = col + fire * (0.08 * glow_near[:, None] ** 2)
        out[v] = (col, np.clip(0.04 + 0.04 * blot - 0.04 * dirt, 0, 1), None)
    spec = np.clip(0.12 + 0.08 * blot + 0.08 * worn - 0.11 * dirt - 0.1 * sooty - 0.08 * pore + (0.08 if teeth else 0),
                   0.02, 1)
    rough = np.clip(0.7 + 0.12 * stain + 0.15 * dirt - 0.1 * worn - (0.1 if teeth else 0), 0.3, 0.95)
    return out, height, spec, rough, c.full(0.0)


def m_socket(c):
    """Socket walls. With pupils (the shield): charred and dim, lit red from deep inside, so the ember in the middle
    carries the look. Without (the small skulls of the weapons): the glow itself is centred in the opening, a bright
    core fading to deep red at the rim."""
    rr, _ = eye_axis(c)
    core = np.clip(1 - rr, 0, 1)
    fl = nz.fbm(c.pos * F(1.4), 3, seed=31)
    pup = has_pupils(c)
    out = {}
    for v in VARIANTS:
        if pup:
            t = np.clip(0.05 + 0.34 * core ** 1.8 * (0.8 + 0.4 * fl), 0, 1)
            glow = nz.ramp(t, FIRE[v]) * F(0.75)
        else:
            # an ember deep in the socket: coloured, hottest in the middle, never a white bead
            t = np.clip(0.12 + 0.48 * core ** 1.6 * (0.85 + 0.3 * fl), 0, 1)
            glow = nz.ramp(t, FIRE[v]) * F(0.75)
        col = PAL[v]["scorch"][None] * 0.4 + glow * 0.15
        out[v] = (col, c.full(0.0), glow)
    return out, F(0.01) * fl, c.full(0.1), c.full(0.8), c.full(0.0)


def m_eye(c):
    """The pupils: live coals. A dark, cracked crust with the fire showing through the cracks, hottest where they face
    out of the socket (a smooth glowing bead reads as a toy)."""
    rr, ax = eye_axis(c, "eye_radius", 1.0)
    front = np.clip(np.sum(c.onrm * ax, axis=1), 0, 1)
    fl = nz.fbm(c.pos * F(2.5), 3, seed=35)
    cracks = nz.smoothstep(0.5, 0.82, nz.ridged(c.pos * F(2.6), 3, seed=36))
    out = {}
    for v in VARIANTS:
        t = np.clip(0.24 + 0.2 * front ** 0.8 + 0.36 * cracks * (0.55 + 0.45 * front) + 0.08 * (fl - 0.5), 0, 1)
        glow = nz.ramp(t, FIRE[v]) * F(0.9)
        col = PAL[v]["scorch"][None] * 0.5 + glow * 0.25
        out[v] = (col, c.full(0.0), glow)
    return out, F(0.004) * fl - F(0.006) * cracks, c.full(0.25), c.full(0.5), c.full(0.0)


def m_horn(c):
    p = c.pos
    streak = nz.fbm(p * F(0.5), 4, seed=41)
    fine = nz.fbm(p * F(4.0), 3, seed=42)
    rings = 0.5 + 0.5 * np.sin(F(2.2) * nz.fbm(p * F(0.2), 2, seed=43) * F(40.0))
    cx = convexity(c)
    wear = nz.smoothstep(0.1, 0.7, cx)
    height = F(0.03) * rings + F(0.01) * fine
    out = {}
    for v in VARIANTS:
        base = PAL[v]["horn"][None] * (0.8 + 0.5 * streak[:, None])
        col = base + (rgb(0.36, 0.34, 0.31)[None] * PAL[v]["bone_tint"][None] - base) * (wear[:, None] * 0.5)
        col = col * (0.55 + 0.45 * c.ao[:, None])
        out[v] = (col, np.clip(0.22 + 0.25 * wear + 0.08 * rings, 0, 1), None)
    spec = np.clip(0.3 + 0.3 * wear + 0.12 * rings - 0.1 * streak, 0, 1)
    return out, height, spec, np.clip(0.48 - 0.2 * wear, 0.15, 0.9), c.full(0.6)


def m_leather(c):
    p = c.pos
    d1, d2 = nz.cellular(p * F(3.2), seed=51)
    pebble = nz.smoothstep(0.0, 0.35, d2 - d1)
    big = nz.fbm(p * F(0.35), 3, seed=52)
    cx = convexity(c)
    rub = nz.smoothstep(0.2, 0.7, cx)
    height = F(0.025) * pebble
    out = {}
    for v in VARIANTS:
        col = PAL[v]["leather"][None] * (0.75 + 0.5 * big[:, None]) * (0.75 + 0.25 * pebble[:, None])
        col = col * (1 + 0.6 * rub[:, None])
        col = col * (0.45 + 0.55 * c.ao[:, None])
        out[v] = (col, c.full(0.05), None)
    return out, height, np.clip(0.2 + 0.2 * rub, 0, 1), np.clip(0.7 - 0.25 * rub, 0.3, 0.95), c.full(0.0)


def m_gem(c):
    """A deep-coloured cut stone with a dull fire inside: dark facets, a soft glow in the heart only."""
    n = c.onrm
    facet = nz.value(np.round(n * F(3.0)) * F(7.3), seed=61)            # one tint per facet
    core = np.clip(1 - np.linalg.norm(c.pos - np.asarray(c.anchors.get("gem", [0, 0, 0]), F), axis=1) / F(3.5), 0, 1)
    out = {}
    for v in VARIANTS:
        P = PAL[v]
        col = P["gem"][None] * (0.55 + 0.9 * facet[:, None]) + P["gem_hi"][None] * (0.12 * core[:, None])
        glow = P["gem_hi"][None] * (0.07 + 0.3 * core[:, None] ** 2) * (0.65 + 0.5 * facet[:, None])
        out[v] = (col, c.full(0.75), glow)
    return out, c.full(0.0), c.full(0.85), c.full(0.05), c.full(0.0)


def m_cavity(c):
    """The fire panel: a charred, smouldering bed with veins of fire (the animated flames flow over it and carry the
    brightness)."""
    p = c.pos
    q = np.stack([p[:, 0] * F(0.16), p[:, 1] * F(0.09), p[:, 2] * F(0.16)], 1)
    w = np.stack([nz.fbm(q * F(1.7), 3, seed=71), nz.fbm(q * F(1.7), 3, seed=72), nz.fbm(q * F(1.7), 3, seed=73)], 1)
    flame = nz.ridged(q + w * F(1.3), 4, seed=74)
    flame = nz.smoothstep(0.35, 0.95, flame)
    ember = nz.smoothstep(0.62, 0.9, nz.fbm(p * F(1.6), 3, seed=75))
    # brighter low in the panel and close to the skull (low ambient occlusion there)
    lift = np.clip(0.55 - p[:, 1] * F(0.012), 0.2, 1.0)
    heat = np.clip(flame * (0.55 + 0.45 * lift) + 0.25 * ember + 0.35 * (1 - c.ao), 0, 1)
    height = F(0.05) * flame
    out = {}
    for v in VARIANTS:
        glow = nz.ramp(0.04 + 0.8 * heat ** 1.6, FIRE[v]) * F(0.85)
        col = PAL[v]["cavity"][None] * (0.6 + 0.6 * heat[:, None]) + glow * 0.12
        out[v] = (col, c.full(0.05), glow)
    return out, height, c.full(0.12), c.full(0.85), c.full(0.0)


def m_iron(c):
    """Blackened iron fittings: dark, rust-brown in the creases and pits, bright only where worn."""
    p = c.pos
    big = nz.fbm(p * F(0.3), 3, seed=81)
    fine = nz.fbm(p * F(5.0), 2, seed=82)
    pit = pits(p, 3.0, 83, density=0.4)
    scr = scratches(p, 84)
    wear = nz.smoothstep(0.15, 0.7, convexity(c))
    rust = np.clip((1 - c.ao) * 1.2 + 0.5 * pit + 0.25 * nz.smoothstep(0.55, 0.8, big) - 0.15, 0, 1)
    out = {}
    for v in VARIANTS:
        col = PAL[v]["iron"][None] * (0.78 + 0.4 * big[:, None]) + rgb(0.33, 0.32, 0.31)[None] * (wear * 0.45 + scr * 0.3)[:, None]
        col = col + (rgb(0.13, 0.075, 0.045)[None] - col) * (0.45 * rust[:, None])
        col = col * (0.5 + 0.5 * c.ao[:, None])
        out[v] = (col, np.clip((0.3 + 0.35 * wear + 0.2 * scr) * (1 - 0.6 * rust), 0, 1), None)
    spec = np.clip((0.36 + 0.4 * wear + 0.2 * scr) * (1 - 0.6 * rust), 0, 1)
    return out, F(0.006) * fine - F(0.01) * pit, spec, np.clip(0.45 - 0.2 * wear + 0.3 * rust, 0.15, 0.92), c.full(1.0)


BLADE = {}


def m_steel(c):
    p = c.pos
    outline = BLADE.get(c.item)
    if outline is not None:
        d2 = outline(p[:, :2])
        edge = nz.smoothstep(-1.15, -0.45, d2)          # the polished cutting edge band
    else:
        edge = nz.smoothstep(0.2, 0.7, convexity(c))
    forge = nz.fbm(p * F(np.array([0.9, 0.12, 0.9])), 4, seed=91)
    fine = nz.fbm(p * F(6.0), 2, seed=92)
    scratch = np.maximum(nz.smoothstep(0.82, 0.95, nz.ridged(p * F(np.array([5.0, 0.35, 5.0])), 2, seed=93)) * 0.8,
                         scratches(p, 94))
    scale = nz.smoothstep(0.5, 0.85, nz.fbm(p * F(0.5), 3, seed=95))      # dark forge scale left in soft patches
    pit = pits(p, 3.2, 96, size=0.13, density=0.3)
    near_guard = np.clip(1 - (p[:, 1] - F(11.0)) / F(18.0), 0, 1) if c.item == "sword" else c.full(0.0)
    height = F(0.012) * forge + F(0.004) * fine - F(0.01) * scratch - F(0.008) * pit
    out = {}
    for v in VARIANTS:
        P = PAL[v]
        col = P["steel"][None] * (0.72 + 0.5 * forge[:, None])
        col = col * (1 - 0.2 * scale * (1 - edge))[:, None]
        col = col + (P["steel_edge"][None] - col) * (edge[:, None] * 0.85)
        col = col + rgb(0.45, 0.45, 0.45)[None] * scratch[:, None] * 0.25
        col = col * (1 - 0.5 * pit)[:, None]
        # heat discolouration near the guard, in the variant's fire colour
        col = col + nz.ramp(F(0.5) * np.ones(c.n), FIRE[v]) * (0.2 * near_guard[:, None] ** 2)
        col = col * (0.6 + 0.4 * c.ao[:, None])
        out[v] = (col, np.clip((0.36 + 0.4 * edge + 0.15 * scratch) * (1 - 0.25 * scale * (1 - edge)) * (1 - 0.5 * pit), 0, 1),
                  None)
    spec = np.clip((0.45 + 0.4 * edge + 0.15 * scratch) * (1 - 0.25 * scale * (1 - edge)) * (1 - 0.5 * pit), 0, 1)
    rough = np.clip(0.45 - 0.3 * edge + 0.1 * forge + 0.15 * scale, 0.08, 0.9)
    return out, height, spec, rough, c.full(1.0)


def m_rune(c):
    p = c.pos
    flow = nz.fbm(np.stack([p[:, 0] * F(1.5), p[:, 1] * F(0.22), p[:, 2] * F(1.5)], 1), 4, seed=101)
    pulse = nz.smoothstep(0.3, 0.85, flow)
    out = {}
    for v in VARIANTS:
        glow = nz.ramp(0.36 + 0.46 * pulse, FIRE[v]) * F(0.9)
        col = PAL[v]["scorch"][None] * 0.6 + glow * 0.25
        out[v] = (col, c.full(0.1), glow)
    return out, F(0.01) * flow, c.full(0.3), c.full(0.5), c.full(0.0)


def m_wood(c):
    p = c.pos
    r = np.sqrt(p[:, 0] ** 2 + p[:, 2] ** 2)
    grain = nz.fbm(np.stack([p[:, 0] * F(4.0), p[:, 1] * F(0.15), p[:, 2] * F(4.0)], 1), 4, seed=111)
    rings = 0.5 + 0.5 * np.sin((r * F(9.0) + grain * F(6.0)))
    height = F(0.015) * rings
    out = {}
    for v in VARIANTS:
        col = PAL[v]["wood"][None] * (0.7 + 0.6 * rings[:, None]) * (0.8 + 0.4 * grain[:, None])
        col = col * (0.55 + 0.45 * c.ao[:, None])
        out[v] = (col, c.full(0.08), None)      # oiled, handled wood: a faint sheen, no mirror
    return out, height, np.clip(0.25 + 0.12 * rings, 0, 1), c.full(0.55), c.full(0.0)


def shield_groove(c):
    """Engraving on the shield frame: a double line along the band between the outer bead and the inner lip."""
    if "outer" not in c.anchors:
        return None
    sh = SHIELD_OUTER
    d = sh(c.pos[:, :2])
    g = np.zeros(c.n, F)
    for centre in (-3.55, -4.45):
        g = np.maximum(g, nz.smoothstep(0.17, 0.05, np.abs(d - F(centre))))
    front = nz.smoothstep(-0.3, -0.7, c.onrm[:, 2])            # only on the face of the frame
    return g * front


SHIELD_OUTER = None
PAINTERS = {
    "metal": lambda c: m_metal(c, shield_groove(c)), "bone": m_bone, "teeth": lambda c: m_bone(c, teeth=True),
    "socket": m_socket, "eye": m_eye, "horn": m_horn, "leather": m_leather, "gem": m_gem, "cavity": m_cavity, "iron": m_iron,
    "steel": m_steel, "rune": m_rune, "wood": m_wood,
}


# ------------------------------------------------------------------ DDS helpers
def write_bgra_dds(path, levels):
    h, w = levels[0].shape[:2]
    header = bytearray(128)
    struct.pack_into("<4sIIIIIII", header, 0, b"DDS ", 124, 0x2100F, h, w, w * 4, 0, len(levels))
    struct.pack_into("<IIIIIIII", header, 76, 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    struct.pack_into("<I", header, 108, 0x401008)
    with open(path, "wb") as fh:
        fh.write(header)
        for lvl in levels:
            fh.write(np.ascontiguousarray(lvl[..., [2, 1, 0, 3]]).tobytes())


def normal_levels(rgba):
    """Mip chain for a normal map: averaged then renormalised; alpha (specular) averaged."""
    levels = [rgba]
    cur = rgba
    while cur.shape[0] > 1:
        hh, ww = cur.shape[0] // 2, cur.shape[1] // 2
        nxt = np.empty((hh, ww, 4), np.uint8)
        for r in range(0, hh, 512):
            r1 = min(hh, r + 512)
            blk = cur[2 * r:2 * r1].astype(F) / 255
            blk = blk.reshape(r1 - r, 2, ww, 2, 4).mean(axis=(1, 3))
            n = blk[..., :3] * 2 - 1
            n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
            nxt[r:r1, :, :3] = np.clip(np.round((n * 0.5 + 0.5) * 255), 0, 255)
            nxt[r:r1, :, 3] = np.clip(np.round(blk[..., 3] * 255), 0, 255)
        levels.append(nxt)
        cur = nxt
    return levels


def to_u8(x):
    return np.clip(np.round(np.asarray(x) * 255), 0, 255).astype(np.uint8)


def save_png(path, img):
    if img.ndim == 3 and img.shape[2] == 3:
        img = img[..., ::-1]
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[..., [2, 1, 0, 3]]
    cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 1])


# ------------------------------------------------------------------ main
def main():
    global SHIELD_OUTER
    ap = argparse.ArgumentParser()
    ap.add_argument("item")
    ap.add_argument("bakes")
    ap.add_argument("anchors")
    ap.add_argument("work")
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=1_500_000)
    ap.add_argument("--hi", help="the high mesh (.npz with labels): fills the labels where the bake rays missed")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    anchors = json.load(open(a.anchors, encoding="utf-8-sig"))
    if "outer" in anchors:
        SHIELD_OUTER = s2.Shape2D(np.array(anchors["outer"]), res=0.02)
    if "blade_outline" in anchors:
        BLADE[a.item] = s2.Shape2D(np.array(anchors["blade_outline"]), res=0.01, pad=3.0)
    bk = Bakes(a.bakes, a.size, a.hi)
    texel = estimate_texel_size(bk)
    DETAIL[0] = float(np.clip(0.0085 / texel, 0.3, 1.0))
    log("texel %.4f units: fine detail scale %.2f" % (texel, DETAIL[0]))
    S = a.size
    lab = bk.label.ravel()
    color = {v: np.zeros((S * S, 3), np.uint8) for v in VARIANTS}
    albedo = {v: np.zeros((S * S, 3), np.uint8) for v in VARIANTS}
    env = {v: np.zeros(S * S, np.uint8) for v in VARIANTS}
    glow = {v: np.zeros((S * S, 3), np.uint8) for v in VARIANTS}
    height = np.zeros(S * S, F)
    spec = np.zeros(S * S, np.uint8)
    rough = np.full(S * S, 200, np.uint8)
    metal = np.zeros(S * S, np.uint8)
    ao_full = np.full(S * S, 255, np.uint8)
    for L in np.unique(lab):
        if L == 255 or NAMES.get(int(L)) not in PAINTERS:
            continue
        name = NAMES[int(L)]
        idx_all = np.flatnonzero(lab == L)
        for k in range(0, len(idx_all), a.chunk):
            idx = idx_all[k:k + a.chunk]
            c = Ctx(bk, idx, anchors, a.item)
            out, h, sp, ro, me = PAINTERS[name](c)
            height[idx] = h
            spec[idx] = to_u8(sp)
            rough[idx] = to_u8(ro)
            metal[idx] = to_u8(me)
            ao_full[idx] = to_u8(c.ao)
            for v in VARIANTS:
                col, e, g = out[v]
                color[v][idx] = to_u8(col)
                # albedo for PBR: the same colour without the painted occlusion darkening (approximate)
                albedo[v][idx] = to_u8(np.clip(col / np.maximum(0.45 + 0.55 * c.ao[:, None], 0.3), 0, 1))
                env[v][idx] = to_u8(e)
                if g is not None:
                    glow[v][idx] = to_u8(g)
        log("painted", name, len(idx_all))

    # ---- normal map: baked high-poly normals + painted detail (DirectX: G = -dh/drow ... see notes)
    H = height.reshape(S, S)
    hp = np.pad(H, 1, mode="edge")
    dx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / F(2 * texel)
    dy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / F(2 * texel)
    del hp
    base = np.load(bk.normal).astype(F)
    nx = base[..., 0] * 2 - 1 - dx
    ny = base[..., 1] * 2 - 1 - dy
    nzc = base[..., 2] * 2 - 1
    del base
    inv = 1 / np.sqrt(nx * nx + ny * ny + nzc * nzc + 1e-12)
    nrgba = np.empty((S, S, 4), np.uint8)
    nrgba[..., 0] = to_u8(nx * inv * 0.5 + 0.5)
    nrgba[..., 1] = to_u8(ny * inv * 0.5 + 0.5)
    nrgba[..., 2] = to_u8(nzc * inv * 0.5 + 0.5)
    nrgba[..., 3] = spec.reshape(S, S)
    del nx, ny, nzc, inv
    write_bgra_dds(os.path.join(a.work, a.item + "_n.dds"), normal_levels(nrgba))
    log("normal map written (texel %.4f units)" % texel)
    half = S // 2
    for v in VARIANTS:
        save_png(os.path.join(a.work, "%s_%s_d.png" % (a.item, v)), color[v].reshape(S, S, 3))
        save_png(os.path.join(a.work, "%s_%s_albedo.png" % (a.item, v)), albedo[v].reshape(S, S, 3))
        m = cv2.resize(env[v].reshape(S, S), (half, half), interpolation=cv2.INTER_AREA)
        save_png(os.path.join(a.work, "%s_%s_m.png" % (a.item, v)), m)
        g = cv2.resize(glow[v].reshape(S, S, 3), (half, half), interpolation=cv2.INTER_AREA)
        save_png(os.path.join(a.work, "%s_%s_g.png" % (a.item, v)), g)
        log("variant", v, "written")
    rmaos = np.stack([rough.reshape(S, S), metal.reshape(S, S), ao_full.reshape(S, S), spec.reshape(S, S)], -1)
    save_png(os.path.join(a.work, "%s_rmaos.png" % a.item), cv2.resize(rmaos, (half, half), interpolation=cv2.INTER_AREA))
    log("done")


def estimate_texel_size(bk):
    """World units per full-size texel: median position step between neighbouring covered small texels."""
    p = bk.small["pos"]
    cov = bk.cov > 0.5
    d = np.linalg.norm(p[:, 1:] - p[:, :-1], axis=2)
    ok = cov[:, 1:] & cov[:, :-1]
    step = float(np.median(d[ok]))
    return step * bk.s / bk.size


if __name__ == "__main__":
    main()


