"""Skullflame Sword, War Axe and Mace, high-resolution models (signed distance field -> marching cubes).

NIF frame (as the base game's one-handed weapons): the grip around the origin, the blade/head along +y, the leading
edge towards -x, the flat of the blade facing +-z. Shared motifs with the shield: the angry skull (in relief on both
faces of the sword guard and the axe collar, three skulls back to back on the mace), dark curved horns, gilded metal,
a gem in the pommel held by claws, leather grips, glowing eyes.

  python tools/model_weapons.py <sword|axe|mace> <out.npz> <anchors.json> [--step 0.045]"""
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


EXCLUDE = set()          # material labels left out of the field (--exclude): the game mesh body without its blade


def ex(name, d):
    return np.full(len(d), 1e4, F) if name in EXCLUDE else d     # finite: smooth unions with inf give NaN


# ------------------------------------------------------------------ shared parts
def relief_skull(p, centre, scale, depth, jaw=20.0, tilt=0.0):
    """Skull in relief on both faces (+z and -z) of a part centred at `centre`: mirrored across z = centre z, each
    face cut flat at the middle plane, the depth squashed by `depth`. Returns (bone, teeth, socket) in world units."""
    q = (p - np.asarray(centre, F)).astype(F)
    q[:, 2] = np.abs(q[:, 2]) / F(depth)
    q = q / F(scale)
    q[:, 2] -= F(0.16)
    if tilt:
        q = q @ sdf.rot_x(-tilt).T
    bone, teeth, sock = model_skull.skull_fields(q, jaw, True, rami=False)
    k = F(scale * depth)
    cut = -(q[:, 2] + F(0.16)) * k          # nothing behind the middle plane
    return np.maximum(bone * k, cut), np.maximum(teeth * k, cut), sock


def skull_frame(direction, up=(0.0, 1.0, 0.0)):
    """Rotation whose columns are the skull's x, y, z (face) axes for a skull looking along `direction`."""
    zf = np.asarray(direction, float)
    zf /= np.linalg.norm(zf)
    y = np.asarray(up, float)
    y = y - zf * np.dot(y, zf)
    y /= np.linalg.norm(y)
    x = np.cross(y, zf)
    return np.stack([x, y, zf], 1).astype(F)


def full_skull(p, centre, direction, scale, jaw=18.0):
    """A whole skull (not cut) looking along `direction`."""
    R = skull_frame(direction)
    q = ((p - np.asarray(centre, F)) @ R) / F(scale)
    bone, teeth, sock = model_skull.skull_fields(q.astype(F), jaw, False, rami=True)
    return bone * F(scale), teeth * F(scale), sock


def wrapped_grip(p, y0, y1, r, pitch=0.9, depth=0.12):
    """Leather strap wound round the grip: a cylinder with a helical ridge pattern."""
    a = sdf.capsule(p, (0, y0, 0), (0, y1, 0), r)
    ang = np.arctan2(p[:, 2], p[:, 0])
    phase = (p[:, 1] / F(pitch) + ang / F(2 * np.pi)) % F(1.0)
    ridge = F(depth) * (np.abs(phase - F(0.5)) * F(2.0)) ** 3      # narrow grooves between rounded strap turns
    return a + ridge


def ring(p, y, R, r):
    return sdf.torus(p, (0, y, 0), R, r)


def pommel(p, y_top, gem_r=1.7, claw_r=0.42):
    """Gem held by four curved gold claws under a collar, a small spike at the end. Returns (gold, gem)."""
    gy = y_top - 2.9
    gem = sdf.sphere(p, (0, gy, 0), gem_r)
    gold = sdf.capsule(p, (0, y_top + 0.2, 0), (0, y_top - 0.9, 0), 1.25)
    gold = np.minimum(gold, ring(p, y_top - 0.6, 1.35, 0.38))
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2
        d = np.array([np.cos(a), 0.0, np.sin(a)])
        pts = [np.array([0, y_top - 0.7, 0]) + d * 1.1, np.array([0, gy + 0.9, 0]) + d * (gem_r + 0.35),
               np.array([0, gy - 0.6, 0]) + d * (gem_r + 0.15), np.array([0, gy - 1.55, 0]) + d * 0.55]
        gold = sdf.smin(gold, sdf.polyline_capsule(p, pts, [claw_r, claw_r, claw_r * 0.8, claw_r * 0.45]), 0.15)
    gold = sdf.smin(gold, sdf.cone_capsule(p, (0, gy - gem_r - 0.2, 0), (0, gy - gem_r - 2.4, 0), 0.75, 0.08), 0.2)
    return gold, gem


def horn(p, ctrl, r0, r1, n=14):
    pts = s2.bezier(ctrl, n)
    s = np.linspace(0, 1, n)
    return sdf.polyline_capsule(p, pts, r0 + (r1 - r0) * s ** 1.15), pts


def lens_blade(p, shape, half_spine, half_edge, ramp):
    """Blade plate: the 2D outline extruded with a lens profile (thin at the edge, thickest `ramp` inside it)."""
    d2 = shape(p[:, :2])
    k = np.clip(-d2 / F(ramp), 0, 1)
    h = F(half_edge) + F(half_spine - half_edge) * (k * k * (3 - 2 * k))
    return np.maximum(d2, np.abs(p[:, 2]) - h).astype(F), d2


# ------------------------------------------------------------------ sword
SWORD_BLADE = s2.mirror_closed(s2.path(
    s2.bezier([(0.0, 80.0), (1.3, 76.0), (3.4, 68.5), (4.1, 60.0)], 24),
    s2.bezier([(4.1, 60.0), (4.3, 44.0), (4.6, 30.0)], 18),
    # two flame tongues near the base, licking up towards the tip
    s2.bezier([(4.6, 30.0), (4.35, 28.6), (4.25, 27.4)], 6),
    s2.bezier([(4.25, 27.4), (5.4, 27.6), (6.5, 28.4), (7.1, 29.6)], 12),
    s2.bezier([(7.1, 29.6), (7.2, 26.2), (6.2, 23.2), (4.75, 21.4)], 16),
    s2.bezier([(4.75, 21.4), (4.6, 20.6), (4.5, 19.8)], 5),
    s2.bezier([(4.5, 19.8), (5.3, 20.0), (5.9, 20.6), (6.3, 21.6)], 10),
    s2.bezier([(6.3, 21.6), (6.3, 18.4), (5.4, 15.6), (4.9, 13.0)], 14),
    s2.bezier([(4.9, 13.0), (4.9, 10.5), (4.9, 7.5)], 6),
    s2.bezier([(4.9, 7.5), (0.0, 7.5)], 3)))
SWORD_FULLER = s2.mirror_closed(s2.path(
    s2.bezier([(0.0, 58.5), (0.5, 58.2), (0.62, 56.5)], 8),
    s2.bezier([(0.62, 56.5), (0.7, 35.0), (0.72, 13.5)], 12),
    s2.bezier([(0.72, 13.5), (0.6, 12.2), (0.0, 12.0)], 8)))
# everything above the grip sits 3 units higher than first drawn: the right fist closes round y -3..+3.5 (index finger
# at y 2.5, z -2.35 in the WEAPON node's frame), so the guard skull's jaw must start above it
SWORD_LIFT = 3.0
SWORD_BLADE = SWORD_BLADE + np.array([0.0, SWORD_LIFT])
SWORD_FULLER = SWORD_FULLER + np.array([0.0, SWORD_LIFT])
GUARD_Y = 5.4 + SWORD_LIFT


def sword_fields(p):
    blade_shape = SHAPES["sword_blade"]
    blade, d2 = lens_blade(p, blade_shape, 0.72, 0.05, 3.0)
    fuller2 = SHAPES["sword_fuller"](p[:, :2])
    groove = np.maximum(fuller2, -(np.abs(p[:, 2]) - F(0.36)))     # cut the faces down to 0.36 inside the fuller
    steel = ex("steel", np.maximum(blade, -groove))
    rune = ex("rune", np.maximum(fuller2 + F(0.12), np.abs(p[:, 2]) - F(0.4)))   # the fuller floor: glowing channel
    # guard: block, skull relief on both faces, horn quillons
    block = sdf.round_box(p, (0, GUARD_Y - 0.4, 0), (5.8, 2.3, 2.0), 1.0)
    bone, teeth, sock = relief_skull(p, (0, GUARD_Y, 0), 4.0, 0.7, jaw=18.0, tilt=0.1)
    gold = block
    horns = np.full(len(p), np.inf, F)
    anchors = {"horn_tips": []}
    for sx in (-1, 1):
        h, pts = horn(p, [(sx * 5.0, GUARD_Y, 0), (sx * 9.4, GUARD_Y - 0.4, 0), (sx * 12.2, GUARD_Y + 3.0, 0), (sx * 11.8, GUARD_Y + 8.2, 0)], 1.6, 0.12)
        horns = np.minimum(horns, h)
        anchors["horn_tips"].append({"tip": pts[-1].tolist(), "dir": ((pts[-1] - pts[-3]) / np.linalg.norm(pts[-1] - pts[-3])).tolist()})
        gold = sdf.smin(gold, sdf.round_box(p, (sx * 5.4, GUARD_Y, 0), (1.3, 1.9, 1.6), 0.6), 0.3)
    # grip, ferrules, pommel
    leather = wrapped_grip(p, -9.4, 1.4 + SWORD_LIFT, 1.3)
    gold = np.minimum(gold, ring(p, 1.9 + SWORD_LIFT, 1.45, 0.55))
    gold = np.minimum(gold, ring(p, -9.7, 1.45, 0.55))
    pg, gem = pommel(p, -10.0)
    gold = np.minimum(gold, pg)
    comps = {"steel": steel, "rune": rune, "metal": gold, "bone": bone, "teeth": teeth, "horn": horns,
             "leather": leather, "gem": gem}
    total = sdf.smin(steel, gold, 0.3)
    total = np.minimum(total, rune)
    total = sdf.smin(total, bone, 0.35)
    total = np.minimum(total, teeth)
    total = sdf.smin(total, horns, 0.35)
    total = sdf.smin(total, leather, 0.15)
    total = np.minimum(total, gem)
    return total, comps, sock


def sword_anchors():
    out = {"sockets": relief_sockets((0, GUARD_Y, 0), 4.0, 0.7, 18.0, 0.1), "fuller": {"y0": 13.5 + SWORD_LIFT, "y1": 56.5 + SWORD_LIFT},
           "blade_outline": SWORD_BLADE.tolist(), "gem": [0, -12.9, 0]}
    return out


# ------------------------------------------------------------------ war axe
AXE_BLADE = np.vstack([
    s2.bezier([(-1.5, 41.8), (-6.0, 43.0), (-12.0, 45.0), (-16.2, 48.6)], 20),      # upper edge to the horn tip
    s2.bezier([(-16.2, 48.6), (-19.6, 41.5), (-19.8, 31.0), (-15.6, 22.6)], 30),    # cutting edge
    s2.bezier([(-15.6, 22.6), (-11.8, 26.6), (-7.0, 28.2), (-1.5, 28.4)], 20),      # beard back to the collar
])[:-1]
# flame curls cut into the blade near the collar
AXE_CUTS = []


def axe_fields(p):
    blade, d2 = lens_blade(p, SHAPES["axe_blade"], 1.05, 0.05, 4.0)
    for (cx, cy), r in AXE_CUTS:
        blade = sdf.smax(blade, -sdf.capsule(p, (cx, cy, -3), (cx, cy, 3), r), 0.25)
    steel = ex("steel", blade)
    # haft (wood), grip, bands, collar with the skulls, back horn, top spike
    wood = sdf.capsule(p, (0, -9.6, 0), (0, 46.0, 0), 1.32)
    leather = wrapped_grip(p, -9.6, 2.0, 1.48)
    gold = sdf.round_box(p, (0, 35.4, 0), (3.1, 6.4, 2.0), 0.9)
    for y in (2.5, 19.0, 24.2):
        gold = np.minimum(gold, ring(p, y, 1.5, 0.55))
    gold = sdf.smin(gold, sdf.cone_capsule(p, (0, 41.0, 0), (0, 51.5, 0), 1.7, 0.1), 0.4)
    bone, teeth, sock = relief_skull(p, (0, 35.6, 0), 3.25, 0.95, jaw=18.0, tilt=0.06)
    horns, pts = horn(p, [(2.4, 34.8, 0), (7.4, 35.6, 0), (11.2, 39.0, 0), (12.6, 44.2, 0)], 1.7, 0.12)
    pg, gem = pommel(p, -10.0)
    gold = np.minimum(gold, pg)
    comps = {"steel": steel, "metal": gold, "wood": wood, "leather": leather, "bone": bone, "teeth": teeth,
             "horn": horns, "gem": gem}
    total = sdf.smin(steel, gold, 0.35)
    total = sdf.smin(total, wood, 0.2)
    total = sdf.smin(total, leather, 0.15)
    total = sdf.smin(total, bone, 0.35)
    total = np.minimum(total, teeth)
    total = sdf.smin(total, horns, 0.4)
    total = np.minimum(total, gem)
    return total, comps, sock


def axe_anchors():
    return {"sockets": relief_sockets((0, 35.6, 0), 3.25, 0.95, 18.0, 0.06), "blade_outline": AXE_BLADE.tolist(),
            "edge": s2.bezier([(-16.2, 48.6), (-19.6, 41.5), (-19.8, 31.0), (-15.6, 22.6)], 12).tolist(),
            "gem": [0, -12.9, 0], "horn_tips": [{"tip": [12.6, 44.2, 0], "dir": [0.26, 0.96, 0]}]}


# ------------------------------------------------------------------ mace
MACE_C = np.array([0.0, 33.6, 0.0])
MACE_DIRS = [np.array([np.cos(a), 0.0, np.sin(a)]) for a in (np.pi, np.pi + 2 * np.pi / 3, np.pi - 2 * np.pi / 3)]
MACE_SCALE = 3.5


def mace_fields(p):
    bone = teeth = sock = None
    for dvec in MACE_DIRS:
        b, t, s = full_skull(p, MACE_C + dvec * 1.95, dvec, MACE_SCALE, jaw=16.0)
        bone = b if bone is None else sdf.smin(bone, b, 0.6)
        teeth = t if teeth is None else np.minimum(teeth, t)
        sock = s if sock is None else np.minimum(sock, s)
    gold = ring(p, 36.6, 4.7, 0.8)
    for k in range(6):
        a = k * np.pi / 3 + np.pi / 6 + np.pi
        d = np.array([np.cos(a), 0.0, np.sin(a)])
        base = np.array([0, 36.7, 0]) + d * 4.65
        tip = np.array([0, 44.4, 0]) + d * 6.0
        mid = (base + tip) / 2 + d * 0.8
        gold = sdf.smin(gold, sdf.polyline_capsule(p, [base, mid, tip], [0.95, 0.62, 0.1]), 0.3)
    gold = sdf.smin(gold, sdf.cone_capsule(p, (0, 37.4, 0), (0, 48.6, 0), 1.6, 0.12), 0.6)
    gold = sdf.smin(gold, sdf.cone_capsule(p, (0, 23.0, 0), (0, 28.6, 0), 1.55, 3.2), 0.4)
    gold = np.minimum(gold, ring(p, 23.2, 1.6, 0.55))
    gold = np.minimum(gold, ring(p, 2.4, 1.5, 0.55))
    iron = sdf.capsule(p, (0, -9.4, 0), (0, 24.0, 0), 1.3)
    leather = wrapped_grip(p, -9.4, 2.0, 1.45)
    pg, gem = pommel(p, -9.8)
    gold = np.minimum(gold, pg)
    comps = {"metal": gold, "bone": bone, "teeth": teeth, "iron": iron, "leather": leather, "gem": gem}
    total = sdf.smin(bone, gold, 0.45)
    total = np.minimum(total, teeth)
    total = sdf.smin(total, iron, 0.2)
    total = sdf.smin(total, leather, 0.15)
    total = np.minimum(total, gem)
    return total, comps, sock


def mace_anchors():
    socks = []
    for dvec in MACE_DIRS:
        R = skull_frame(dvec)
        for s in model_skull.socket_frames(16.0):
            c = MACE_C + dvec * 1.95 + R @ (np.array(s["centre"]) * MACE_SCALE)
            a = R @ np.array(s["axis"])
            socks.append({"centre": c.tolist(), "axis": a.tolist(), "radius": s["radius"] * MACE_SCALE})
    return {"sockets": socks, "gem": [0, -12.7, 0], "crown_y": 36.6, "spike_tip": [0, 48.6, 0]}


def relief_sockets(centre, scale, depth, jaw, tilt):
    out = []
    R = sdf.rot_x(-tilt)
    for face in (1, -1):
        for s in model_skull.socket_frames(jaw):
            c = np.array(s["centre"]) @ R
            a = np.array(s["axis"]) @ R
            c[2] += 0.16
            pos = np.array(centre) + np.array([c[0] * scale, c[1] * scale, face * c[2] * scale * depth])
            ax = np.array([a[0], a[1], face * a[2] * depth])
            out.append({"centre": pos.tolist(), "axis": (ax / np.linalg.norm(ax)).tolist(),
                        "radius": s["radius"] * scale})
    return out


SHAPES = {}
ITEMS = {
    "sword": (sword_fields, sword_anchors, (-14.5, -17.5, -4.2), (14.5, 84.0, 4.2)),
    "axe": (axe_fields, axe_anchors, (-21.0, -17.5, -4.6), (15.5, 52.5, 4.6)),
    "mace": (mace_fields, mace_anchors, (-10.0, -17.0, -10.0), (10.0, 49.5, 10.0)),
}


def setup(item):
    if item == "sword":
        SHAPES["sword_blade"] = s2.Shape2D(SWORD_BLADE, res=0.01, pad=2.0)
        SHAPES["sword_fuller"] = s2.Shape2D(SWORD_FULLER, res=0.01, pad=2.0)
    elif item == "axe":
        SHAPES["axe_blade"] = s2.Shape2D(AXE_BLADE, res=0.01, pad=2.0)


def label_points(fields_fn, v):
    _, comps, sock = fields_fn(v.astype(F))
    names = list(comps)
    stack = np.stack([comps[k] for k in names], 1)
    lab = np.array([LABEL[names[i]] for i in np.argmin(stack, 1)], np.int8)
    lab[(lab == LABEL["bone"]) & (sock < 0.01)] = LABEL["socket"]
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("item", choices=list(ITEMS))
    ap.add_argument("out")
    ap.add_argument("anchors")
    ap.add_argument("--step", type=float, default=0.045)
    ap.add_argument("--exclude", default="", help="labels left out (e.g. steel,rune: the body without its blade)")
    a = ap.parse_args()
    EXCLUDE.update(x for x in a.exclude.split(",") if x)
    t0 = time.time()
    setup(a.item)
    fields_fn, anchors_fn, lo, hi = ITEMS[a.item]
    v, f = sdf.mesh_sparse(lambda p: fields_fn(p)[0], lo, hi, a.step)
    lab = label_points(fields_fn, v)
    np.savez_compressed(a.out, v=v, f=f, label=lab)
    with open(a.anchors, "w") as fh:
        json.dump(anchors_fn(), fh, indent=1)
    counts = {k: int((lab == i).sum()) for k, i in LABEL.items() if (lab == i).any()}
    print("%s: %d verts %d tris, bbox %s..%s, labels %s, %.0fs" % (a.item, len(v), len(f), v.min(0).round(2),
                                                                    v.max(0).round(2), counts, time.time() - t0))


if __name__ == "__main__":
    main()


