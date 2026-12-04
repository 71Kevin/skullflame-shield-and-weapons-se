"""Game mesh of a blade, built directly from the blade's outline and thickness profile (the same ones the signed
distance model uses), instead of decimating marching cubes: thin edges stay clean and never fold through the other face.

  python tools/blade_lowpoly.py <sword|axe> <out.npz> [--step 0.45]

A regular grid cut by the outline gives the faces (z = +h and -h, with h the lens profile, the sword's fuller pressed
in to its floor), joined along the edge by a narrow rim. Output: v, f."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mk_geom  # noqa: E402
import fxgeom  # noqa: E402
import model_weapons as mw  # noqa: E402

PROFILE = {"sword": (mw.SWORD_BLADE, 0.72, 0.05, 3.0), "axe": (mw.AXE_BLADE, 1.05, 0.05, 4.0)}


def resample_closed(poly, spacing):
    """The closed outline at an even spacing, keeping its sharp corners (tips) as samples."""
    P = np.asarray(poly, float)
    seg = np.roll(P, -1, axis=0) - P
    L = np.linalg.norm(seg, axis=1)
    out = []
    for i in range(len(P)):
        n = max(1, int(np.ceil(L[i] / spacing)))
        for k in range(n):
            out.append(P[i] + seg[i] * (k / n))
    return np.array(out)


def build(item, step):
    """Constrained quality triangulation (Triangle): the evenly resampled outline (and, on the sword, the fuller's rim
    and floor edge) are fixed segments, the inside is filled with near-equilateral triangles of side ~step. The rim
    has its own vertices, so the faces' normals at the edge are not bent by it."""
    import triangle
    outline, spine, edge, ramp = PROFILE[item]
    field = fxgeom.polygon_field(outline)
    rings = [resample_closed(outline, step * 0.75)]
    if item == "sword":
        ful = mw.SWORD_FULLER
        rings.append(resample_closed(ful, 0.6))
        inner = ful.copy()
        inner[:, 0] = np.sign(inner[:, 0]) * np.maximum(np.abs(inner[:, 0]) - 0.3, 0.04)
        inner[:, 1] = np.clip(inner[:, 1], ful[:, 1].min() + 0.3, ful[:, 1].max() - 0.3)
        rings.append(resample_closed(inner, 0.6))
    verts, segs, off = [], [], 0
    for r in rings:
        verts.append(r)
        segs += [(off + i, off + (i + 1) % len(r)) for i in range(len(r))]
        off += len(r)
    pslg = {"vertices": np.vstack(verts), "segments": np.array(segs)}
    res = triangle.triangulate(pslg, "pq20a%.4f" % (step * step * 0.433))
    pts, t = res["vertices"], res["triangles"]
    d = np.minimum(field(pts), 0)
    k = np.clip(-d / ramp, 0, 1)
    h = edge + (spine - edge) * (k * k * (3 - 2 * k))
    if item == "sword":
        df = fxgeom.polygon_field(mw.SWORD_FULLER)(pts)
        w = np.clip(-df / 0.3, 0, 1)
        h = h * (1 - w) + np.minimum(h, 0.36) * w
    n = len(pts)
    top = np.column_stack([pts, h])
    bot = np.column_stack([pts, -h])
    a, b, c = top[t[:, 0]], top[t[:, 1]], top[t[:, 2]]
    flip = np.cross(b - a, c - a)[:, 2] < 0
    t[flip] = t[flip][:, ::-1]
    faces = [t, t[:, ::-1] + n]
    ring = rings[0]
    m = len(ring)
    rim_top = np.column_stack([ring, np.full(m, edge)])
    rim_bot = np.column_stack([ring, np.full(m, -edge)])
    base = 2 * n
    rim = []
    for i in range(m):
        j = (i + 1) % m
        rim += [[base + i, base + m + i, base + j], [base + j, base + m + i, base + m + j]]
    allv = np.vstack([top, bot, rim_top, rim_bot])
    rim = np.array(rim)
    a, b, c = allv[rim[:, 0]], allv[rim[:, 1]], allv[rim[:, 2]]
    nrm = np.cross(b - a, c - a)
    cen = (a + b + c) / 3
    eps = 0.02
    gx = field(cen[:, :2] + [eps, 0]) - field(cen[:, :2] - [eps, 0])
    gy = field(cen[:, :2] + [0, eps]) - field(cen[:, :2] - [0, eps])
    flip = (nrm[:, 0] * gx + nrm[:, 1] * gy) < 0
    rim[flip] = rim[flip][:, ::-1]
    faces.append(rim)
    return allv, np.vstack(faces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("item", choices=list(PROFILE))
    ap.add_argument("out")
    ap.add_argument("--step", type=float, default=0.45)
    a = ap.parse_args()
    v, f = build(a.item, a.step)
    np.savez_compressed(a.out, v=v, f=f)
    print("%s blade: %d verts %d tris, z %.2f..%.2f" % (a.item, len(v), len(f), v[:, 2].min(), v[:, 2].max()))


if __name__ == "__main__":
    main()



