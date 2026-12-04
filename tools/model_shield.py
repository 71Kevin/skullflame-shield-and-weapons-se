"""Skullflame Shield, high-resolution model (signed distance field -> marching cubes).

NIF frame (as the base game's shields): +y up, the face looks along -z, the hand grip at the origin (the left hand
closes round a vertical handle at x ~ 0.6 standing off the back, the forearm runs along -x behind the shield).

Parts: a pointed heater frame with a crest (outer bead, flat band, raised inner lip), a gem in a bezel on the crest,
four riveted clamps holding curved horns, the fire panel recessed inside the frame, the angry skull growing out of
the panel, and on the back two leather straps, a padded arm rest and a leather-wrapped handle. The whole shield is
bent slightly (convex face).

  python tools/model_shield.py <out.npz> <anchors.json> [--step 0.09]"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdf  # noqa: E402
import shape2d as s2  # noqa: E402
from sdf import F  # noqa: E402
import model_skull  # noqa: E402
from labels import LABEL  # noqa: E402

# ------------------------------------------------------------------ outlines (shield plane, before the bend)
OUTER = s2.mirror_closed(s2.path(
    s2.bezier([(0, 42.0), (2.6, 35.5), (6.6, 31.0)], 18),          # crest flank (concave: a spire)
    s2.bezier([(6.6, 31.0), (13.6, 30.3), (20.6, 26.6)], 22),      # top edge
    s2.bezier([(20.6, 26.6), (28.0, 12.0), (23.4, -22.0), (0, -42.6)], 70)))
INNER = s2.mirror_closed(s2.path(
    s2.bezier([(0, 23.4), (8.0, 23.2), (15.3, 21.0)], 18),
    s2.bezier([(15.3, 21.0), (19.1, 7.0), (15.6, -17.0), (0, -31.6)], 60)))
GEM_C = np.array([0.0, 34.6])
GEM = np.array([(0, 4.3), (2.55, 0.0), (0, -4.3), (-2.55, 0.0)]) + GEM_C

Z_BACK = -3.0
Z_FRONT = -8.6
Z_PANEL = -5.6
SKULL_SCALE = 14.4
SKULL_C = np.array([0.0, 1.6, -6.9])
SKULL_TILT = 0.12           # radians, the face looks a little down
SKULL_CUT = -4.0            # the skull is cut flat here (inside the panel)
JAW = 21.0                  # degrees open
LOWER_TEETH = (6, 0.82)     # the lower row: count and half-span (radians), clear of the fire panel behind
BEND = (0.0045, 0.0015)


def bend(p):
    return (BEND[0] * p[:, 0] ** 2 + BEND[1] * p[:, 1] ** 2).astype(F)


def unbend(p):
    q = p.copy()
    q[:, 2] -= bend(p)
    return q


def outline_frame(poly, s):
    """Point on the outline nearest to the 2D point s, with the outward normal there."""
    d = np.linalg.norm(poly - s, axis=1)
    i = int(np.argmin(d))
    t = poly[(i + 1) % len(poly)] - poly[i - 1]
    t /= np.linalg.norm(t)
    n = np.array([t[1], -t[0]])
    c = poly.mean(0)
    if np.dot(n, poly[i] - c) < 0:
        n = -n
    return poly[i], t, n


CLAMP_AT = [(19.8, 25.8), (25.6, 7.5)]
CLAMPS = []
for sx in (1, -1):
    for x, y in CLAMP_AT:
        pt, t, n = outline_frame(OUTER, np.array([sx * x, y]))
        CLAMPS.append({"pt": pt, "t": t, "n": n, "upper": y > 20})


def horn_path(c):
    pt, n = c["pt"], c["n"]
    base = np.array([pt[0], pt[1], -6.0]) - np.array([n[0], n[1], 0]) * 1.0
    N = np.array([n[0], n[1], 0.0])
    up = np.array([0.0, 1.0, 0.0])
    fwd = np.array([0.0, 0.0, -1.0])
    if c["upper"]:
        ctrl = [base, base + N * 5.0 + up * 1.5, base + N * 7.0 + up * 7.5 + fwd * 1.8, base + N * 5.6 + up * 13.0 + fwd * 3.0]
        radii = (2.35, 0.12)
    else:
        ctrl = [base, base + N * 7.5, base + N * 12.5 + up * 2.8 + fwd * 2.0, base + N * 14.2 + up * 9.4 + fwd * 3.2]
        radii = (2.75, 0.14)
    pts = s2.bezier(ctrl, 16)
    s = np.linspace(0, 1, len(pts))
    r = radii[0] + (radii[1] - radii[0]) * s ** 1.15
    return pts, r


HORNS = [horn_path(c) for c in CLAMPS]

outer2 = s2.Shape2D(OUTER, res=0.02)
inner2 = s2.Shape2D(INNER, res=0.02)
gem2 = s2.Shape2D(GEM, res=0.01, pad=3.0)


def skull_space(p):
    q = (p - SKULL_C.astype(F)) / F(SKULL_SCALE)
    q[:, 2] *= -1                                    # the skull's face (+z) looks along -z
    return q @ sdf.rot_x(-SKULL_TILT).T


def gem_field(p):
    """A rhombus-cut gem: full outline at the crest face, shrinking by 1.4 towards a table at z = -11.1 (four sloped
    facets meeting in ridges), embedded behind in the bezel."""
    d2 = gem2(p[:, :2])
    k = 1.4 / 2.5
    facet = (d2 + F(k) * (F(Z_FRONT) - p[:, 2])) * F(1 / np.sqrt(1 + k * k))
    return np.maximum(np.maximum(facet, p[:, 2] - F(-8.0)), F(-11.1) - p[:, 2])


def fields(p):
    """Distance of every component (before the smooth unions), keyed by material label, plus the shield field."""
    q = unbend(p)
    xy = q[:, :2]
    z = q[:, 2]
    dO, dI = outer2(xy), inner2(xy)
    frame = s2.extrude(np.maximum(dO, -dI), z, Z_FRONT, Z_BACK, 1.1)
    bead = s2.extrude(s2.band(dO, -2.6, 0.0), z, Z_FRONT - 1.0, -5.0, 1.0)
    lip = s2.extrude(s2.band(dI, -0.8, 1.9), z, Z_FRONT - 1.4, -5.0, 0.85)
    metal = sdf.smin(sdf.smin(frame, bead, 0.35), lip, 0.35)
    dG = gem2(xy)
    bezel = s2.extrude(s2.band(dG, -0.25, 0.95), z, Z_FRONT - 1.7, Z_FRONT + 0.6, 0.4)
    metal = sdf.smin(metal, bezel, 0.25)
    gem = gem_field(q)
    panel = s2.extrude(dI - F(1.2), z, Z_PANEL, Z_BACK, 0.35)
    # clamps and bolts
    clamps = np.full(len(p), np.inf, F)
    bolts = np.full(len(p), np.inf, F)
    for c in CLAMPS:
        t, n = c["t"], c["n"]
        R = np.array([[t[0], n[0], 0.0], [t[1], n[1], 0.0], [0.0, 0.0, 1.0]], F)
        centre = np.array([c["pt"][0] - n[0] * 1.6, c["pt"][1] - n[1] * 1.6, -6.0])
        clamps = np.minimum(clamps, sdf.round_box(q, centre, (3.5, 4.0, 4.6), 0.75, R))
        for st in (-1.85, 1.85):
            bc = centre + np.array([t[0] * st - n[0] * 1.2, t[1] * st - n[1] * 1.2, -4.6])
            bolts = np.minimum(bolts, sdf.ellipsoid(q, bc, (0.8, 0.8, 0.5)))
            bc2 = bc.copy()
            bc2[2] = -6.0 + 4.6
            bolts = np.minimum(bolts, sdf.ellipsoid(q, bc2, (0.7, 0.7, 0.4)))
    horns = np.full(len(p), np.inf, F)
    for pts, r in HORNS:
        horns = np.minimum(horns, sdf.polyline_capsule(q, pts, r))
    # skull
    sq = skull_space(q)
    bone, teeth, sock = model_skull.skull_fields(sq, JAW, True, rami=False, lower_teeth=LOWER_TEETH[0],
                                                 lower_span=LOWER_TEETH[1])
    eye = model_skull.pupils(sq) * F(SKULL_SCALE)
    cut = z - F(SKULL_CUT)
    bone = np.maximum(bone * F(SKULL_SCALE), cut)
    teeth = np.maximum(teeth * F(SKULL_SCALE), cut)
    # back: the H of straps with the arm rest sits behind the forearm (which runs along -x from the wrist at
    # x ~ -7.6, moving away from the shield), the handle where the base game's shields have it: the fist closes
    # round it at the origin, clear of the straps
    leather = np.full(len(p), np.inf, F)
    iron = bolts
    for sx in (-18.6, -6.6):
        leather = np.minimum(leather, sdf.round_box(q, (sx, 0.0, Z_BACK + 0.45), (1.5, 12.6, 0.55), 0.4))
        for sy in (-1, 1):
            iron = np.minimum(iron, sdf.ellipsoid(q, (sx, sy * 11.3, Z_BACK + 1.05), (0.7, 0.7, 0.36)))
            iron = np.minimum(iron, sdf.ellipsoid(q, (sx, sy * 5.6, Z_BACK + 1.05), (0.55, 0.55, 0.32)))
    leather = np.minimum(leather, sdf.round_box(q, (-12.6, 0.0, Z_BACK + 0.55), (5.2, 3.5, 0.65), 0.6))
    handle = sdf.capsule(q, (0.6, -5.2, 0.75), (0.6, 5.2, 0.75), 1.05)
    for sy in (-1, 1):
        handle = sdf.smin(handle, sdf.capsule(q, (0.6, sy * 5.2, 0.75), (0.6, sy * 6.7, Z_BACK + 0.4), 0.95), 0.4)
        iron = np.minimum(iron, sdf.round_box(q, (0.6, sy * 6.9, Z_BACK + 0.25), (1.5, 1.5, 0.4), 0.3))
    leather = np.minimum(leather, handle)
    comps = {
        "metal": np.minimum(metal, clamps), "gem": gem, "cavity": panel, "horn": horns, "bone": bone,
        "teeth": teeth, "leather": leather, "iron": iron, "eye": eye,
    }
    total = sdf.smin(comps["metal"], panel, 0.3)
    total = sdf.smin(total, bone, 1.1)
    total = np.minimum(total, teeth)
    total = np.minimum(total, eye)
    total = sdf.smin(total, horns, 0.5)
    total = np.minimum(total, gem)
    total = sdf.smin(total, leather, 0.25)
    total = sdf.smin(total, iron, 0.15)
    return total, comps, sock


def total_field(p):
    return fields(p)[0]


def label_points(v):
    _, comps, sock = fields(v.astype(F))
    names = list(comps)
    stack = np.stack([comps[k] for k in names], 1)
    lab = np.array([LABEL[names[i]] for i in np.argmin(stack, 1)], np.int8)
    # eye socket interiors (deep in the sockets of the skull) glow
    in_socket = (lab == LABEL["bone"]) & (sock < 0.01)
    lab[in_socket] = LABEL["socket"]
    # the back of the fire panel is a dark lacquered wooden board
    back = (lab == LABEL["cavity"]) & (unbend(v.astype(F))[:, 2] > F(Z_BACK - 1.3))
    lab[back] = LABEL["wood"]
    return lab


def anchors():
    """Effect anchors in NIF space: eye sockets (centre, axis, radius), horn tips, the gem, the fire panel."""
    out = {"sockets": [], "horn_tips": [], "gem": [float(GEM_C[0]), float(GEM_C[1]), -11.1]}
    R = sdf.rot_x(-SKULL_TILT)

    def to_nif(pt):
        c = np.asarray(pt, float) @ R          # inverse of skull_space's rotation
        c = c * np.array([1, 1, -1]) * SKULL_SCALE + SKULL_C
        c[2] += bend(c[None].astype(F))[0]
        return c
    for s, e in zip(model_skull.socket_frames(JAW), model_skull.eye_centres()):
        a = (np.array(s["axis"]) @ R) * np.array([1, 1, -1])
        out["sockets"].append({"centre": to_nif(s["centre"]).tolist(), "axis": (a / np.linalg.norm(a)).tolist(),
                               "radius": s["radius"] * SKULL_SCALE,
                               "eye": to_nif([e[0], e[1], model_skull.PUPIL_Z]).tolist(),
                               "eye_radius": model_skull.PUPIL_R * SKULL_SCALE})
    # roots of the flames that rise from behind the skull: points just inside the cranium's outline as seen from
    # the front (hidden by the head), from one temple over the top to the other, each with its outward direction
    out["crown"] = []
    zc = 0.05
    for ang in np.radians(np.linspace(-105, 105, 15)):
        d2 = np.array([np.sin(ang), np.cos(ang)])
        r = np.linspace(0.3, 1.4, 1101)
        pts = np.column_stack([d2[0] * r, 0.33 + d2[1] * r, np.full(len(r), zc)]).astype(F)
        bone, _, _ = model_skull.skull_fields(pts, JAW, True, rami=False)
        inside = np.flatnonzero(bone < 0)
        if not len(inside):
            continue
        edge = r[inside[-1]] - 0.07
        out["crown"].append({"base": to_nif([d2[0] * edge, 0.33 + d2[1] * edge, zc]).tolist(),
                             "out": [float(d2[0]), float(d2[1]), 0.0], "angle": float(np.degrees(ang))})
    for pts, r in HORNS:
        tip = pts[-1].copy()
        tip[2] += bend(tip[None].astype(F))[0]
        d = pts[-1] - pts[-3]
        out["horn_tips"].append({"tip": tip.tolist(), "dir": (d / np.linalg.norm(d)).tolist()})
    out["panel"] = {"inner": INNER.tolist(), "z": Z_PANEL, "bend": BEND}
    out["outer"] = OUTER.tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("anchors")
    ap.add_argument("--step", type=float, default=0.09)
    a = ap.parse_args()
    t0 = time.time()
    v, f = sdf.mesh_sparse(total_field, (-42.0, -45.0, -23.5), (42.0, 50.0, 6.5), a.step)
    lab = label_points(v)
    np.savez_compressed(a.out, v=v, f=f, label=lab)
    with open(a.anchors, "w") as fh:
        json.dump(anchors(), fh, indent=1)
    counts = {k: int((lab == i).sum()) for k, i in LABEL.items() if (lab == i).any()}
    print("shield: %d verts %d tris, bbox %s..%s, labels %s, %.0fs" % (len(v), len(f), v.min(0).round(2),
                                                                        v.max(0).round(2), counts, time.time() - t0))


if __name__ == "__main__":
    main()
