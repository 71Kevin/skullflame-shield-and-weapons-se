"""The Skullflame skull: an angry, open-jawed skull modelled as a signed distance field, meshed at high resolution.

Skull space: x to the skull's left/right, y up, z forward (the face looks along +z); about 2.1 units wide.
Writes cache/skull_<variant>.npz with the high-resolution mesh (v, f), a per-vertex material label (0 bone, 1 teeth,
2 socket interior) and the eye socket centres/axes (where the glow and the flames go).

  python tools/model_skull.py <out.npz> [--step 0.008] [--jaw 24] [--flat-back]

--flat-back cuts the back of the cranium flat (the shield's skull sits in the cavity); --jaw is the jaw opening in
degrees."""
import argparse
import functools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import sdf  # noqa: E402
from sdf import F  # noqa: E402

HINGE = np.array([0.0, -0.36, -0.13])


def teeth_arc(p, y, radius_x, radius_z, z0, angles, size, canine=(), canine_len=1.5, down=True):
    """Row of rounded teeth along a horizontal elliptic arc; canines longer and pointed."""
    d = np.full(len(p), np.inf, F)
    for i, t in enumerate(angles):
        cx, cz = radius_x * np.sin(t), z0 + radius_z * np.cos(t)
        tang = np.array([np.cos(t) * radius_x, 0.0, -np.sin(t) * radius_z])
        tang /= np.linalg.norm(tang)
        out = np.array([np.sin(t) * radius_z, 0.0, np.cos(t) * radius_x])
        out /= np.linalg.norm(out)
        rot = np.stack([tang, [0.0, 1.0, 0.0], out], 1).astype(F)
        w, h, dz = size
        sgn = -1.0 if down else 1.0
        if i in canine:
            tip = np.array([cx, y + sgn * h * canine_len, cz]) + out * 0.01
            base = np.array([cx, y - sgn * h * 0.1, cz])
            d = np.minimum(d, sdf.cone_capsule(p, base, tip, w * 0.95, w * 0.18))
        else:
            c = np.array([cx, y + sgn * h * 0.45, cz])
            box = sdf.round_box(p, c, (w, h * 0.55, dz), min(w, dz) * 0.7, rot)
            # a slight taper at the biting edge
            box = sdf.smax(box, sdf.plane(sdf.local(p, c, rot), (0, -sgn, 0.0), h * 0.55 - 0.004), 0.02)
            d = np.minimum(d, box)
    return d


def cranium(p, flat_back):
    d = sdf.ellipsoid(p, (0, 0.33, -0.12), (0.92, 0.9, 1.06))
    # forehead: fuller and more upright at the front
    d = sdf.smin(d, sdf.ellipsoid(p, (0, 0.38, 0.3), (0.8, 0.76, 0.64)), 0.2)
    # temporal fossae: the sides pinch in above the cheekbones
    for sx in (-1, 1):
        d = sdf.ssub(d, sdf.ellipsoid(p, (sx * 1.0, -0.02, 0.16), (0.2, 0.38, 0.46)), 0.16)
        # the skull base behind the cheekbones, where the jaw hinges
        if not flat_back:
            d = sdf.smin(d, sdf.ellipsoid(p, (sx * 0.6, -0.3, -0.16), (0.17, 0.15, 0.22)), 0.12)
    if flat_back:
        d = sdf.smax(d, sdf.plane(p, (0, 0, -1), 0.55), 0.08)
    return d


def face(p):
    # maxilla block under the eyes
    d = sdf.ellipsoid(p, (0, -0.34, 0.52), (0.6, 0.44, 0.44))
    # cheekbones and the zygomatic arches running back to the skull base
    for sx in (-1, 1):
        d = sdf.smin(d, sdf.ellipsoid(p, (sx * 0.58, -0.24, 0.56), (0.22, 0.15, 0.28), sdf.rot_y(sx * 0.35)), 0.12)
        d = sdf.smin(d, sdf.capsule(p, (sx * 0.66, -0.27, 0.42), (sx * 0.74, -0.26, -0.1), 0.055), 0.1)
    # supraorbital ridges: heavy brows along the slanted socket tops, the inner ends pulled down (the frown)
    for sx in (-1, 1):
        brow = sdf.polyline_capsule(p, [(sx * 0.05, -0.05, 0.98), (sx * 0.28, 0.05, 0.97), (sx * 0.54, 0.15, 0.83),
                                        (sx * 0.72, 0.1, 0.58)], [0.12, 0.14, 0.13, 0.09])
        d = sdf.smin(d, brow, 0.08)
    d = sdf.smin(d, sdf.ellipsoid(p, (0, -0.02, 0.97), (0.13, 0.12, 0.09)), 0.06)
    # alveolar ridge holding the upper teeth
    d = sdf.smin(d, sdf.ellipsoid(p, (0, -0.74, 0.6), (0.45, 0.15, 0.36)), 0.12)
    return d


def sockets(p):
    """Eye sockets: deep ovals whose tops are cut by a slanted brow line (inner corners lower: the angry look)."""
    d = np.full(len(p), np.inf, F)
    for sx in (-1, 1):
        e = sdf.ellipsoid(p, (sx * 0.33, -0.09, 0.86), (0.25, 0.22, 0.42), sdf.rot_z(sx * 0.22))
        n = np.array([-sx * 0.42, 1.0, -0.12])
        brow = (p - np.array([sx * 0.33, 0.035, 0.9], F)) @ (n / np.linalg.norm(n)).astype(F)
        d = np.minimum(d, sdf.smax(e, brow, 0.035))
    return d


def nose(p):
    """Inverted-heart nasal aperture: two lobes leaning together at the top."""
    d = np.full(len(p), np.inf, F)
    for sx in (-1, 1):
        d = np.minimum(d, sdf.ellipsoid(p, (sx * 0.055, -0.36, 0.99), (0.075, 0.165, 0.3), sdf.rot_z(-sx * 0.28)))
    d = sdf.smin(d, sdf.ellipsoid(p, (0, -0.24, 0.98), (0.05, 0.08, 0.28)), 0.03)
    return d


def mandible(p, jaw_deg, rami=True, lower_teeth=8, lower_span=1.05):
    rot = sdf.rot_x(np.radians(jaw_deg))      # opening: the chin swings down and back about the hinge
    q = (p - HINGE) @ rot + HINGE
    # the body is a plate (taller than thick): the capsules run in a space squashed vertically
    squash = np.array([1.0, 1.0 / 1.75, 1.0], F)
    base_y = -1.06
    qs = (q - np.array([0, base_y, 0], F)) * squash + np.array([0, base_y, 0], F)
    arc = [(-0.57, -1.0, -0.1), (-0.5, -1.04, 0.22), (-0.32, -1.08, 0.5), (0.0, -1.11, 0.64), (0.32, -1.08, 0.5),
           (0.5, -1.04, 0.22), (0.57, -1.0, -0.1)]
    arc_s = [((x, (y - base_y) / 1.75 + base_y, z)) for x, y, z in arc]
    d = sdf.polyline_capsule(qs, arc_s, [0.08, 0.088, 0.095, 0.1, 0.095, 0.088, 0.08])
    d = sdf.smin(d, sdf.ellipsoid(q, (0, -1.17, 0.6), (0.24, 0.14, 0.13)), 0.08)
    for sx in ((-1, 1) if rami else ()):
        # ramus: a broad flat plate up to the condyle under the skull base, the coronoid hidden under the arch
        c = np.array([sx * 0.585, -0.72, -0.1])
        axis = np.array([sx * 0.03, 0.6, -0.05])
        axis /= np.linalg.norm(axis)
        side = np.array([1.0, 0.0, 0.0])
        fwd = np.cross(side, axis)
        rotm = np.stack([side, axis, fwd], 1).astype(F)
        d = sdf.smin(d, sdf.ellipsoid(q, c, (0.055, 0.32, 0.13), rotm), 0.07)
        d = sdf.smin(d, sdf.ellipsoid(q, (sx * 0.6, -0.42, -0.15), (0.08, 0.07, 0.09)), 0.05)
        d = sdf.smin(d, sdf.cone_capsule(q, (sx * 0.57, -0.82, 0.04), (sx * 0.58, -0.6, 0.12), 0.06, 0.035), 0.06)
    # lower_teeth/lower_span: a shorter row keeps the back teeth clear of what lies behind a wide-open jaw
    lower = teeth_arc(q, -0.97, 0.35, 0.34, 0.26, np.linspace(-lower_span, lower_span, lower_teeth),
                      (0.058, 0.12, 0.05), canine=(1, lower_teeth - 2), canine_len=1.7, down=False)
    return d, lower


def skull_fields(p, jaw_deg=24.0, flat_back=False, rami=True, lower_teeth=8, lower_span=1.05):
    """(bone, teeth, socket) distances."""
    bone = sdf.smin(cranium(p, flat_back), face(p), 0.22)
    bone = sdf.ssub(bone, sockets(p), 0.05)
    bone = sdf.ssub(bone, nose(p), 0.03)
    jaw, lower = mandible(p, jaw_deg, rami, lower_teeth, lower_span)
    upper = teeth_arc(p, -0.85, 0.37, 0.36, 0.29, np.linspace(-1.08, 1.08, 8), (0.062, 0.13, 0.055),
                      canine=(1, 6), canine_len=1.85, down=True)
    # mouth: the jaw is joined to the skull only at the hinge (no fill between the teeth)
    bone = np.minimum(bone, jaw)
    teeth = np.minimum(upper, lower)
    return bone, teeth, sockets(p)


def skull(p, jaw_deg=24.0, flat_back=False):
    bone, teeth, _ = skull_fields(p, jaw_deg, flat_back)
    return np.minimum(bone, teeth)


@functools.lru_cache(maxsize=None)
def eye_centres(depths=(0.8, 0.88, 0.96), res=0.004):
    """Centre of each socket's opening as seen from the front: the centroid of the socket's cross-sections near the
    face (the slanted brow cuts the top of the oval, so it sits lower than the oval's centre). Pupils go here, on the
    line the face looks along, so both eyes look straight ahead."""
    out = []
    for sx in (-1, 1):
        xs = np.arange(0.0, 0.75, res) * sx
        ys = np.arange(-0.5, 0.25, res)
        X, Y = np.meshgrid(xs, ys)
        acc = []
        for z in depths:
            pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)]).astype(F)
            inside = sockets(pts) < 0
            acc.append(pts[inside, :2].mean(0))
        out.append(np.array([*np.mean(acc, 0), 0.0]))
    return out


PUPIL_Z, PUPIL_R = 0.78, 0.08


def pupils(p, z=PUPIL_Z, radius=PUPIL_R):
    """Glowing embers in the sockets (round: they read the same from every side), at the openings' centres."""
    d = np.full(len(p), np.inf, F)
    for c in eye_centres():
        d = np.minimum(d, sdf.ellipsoid(p, (c[0], c[1], z), (radius, radius, radius * 0.8)))
    return d


def socket_frames(jaw_deg=24.0):
    """Centre (deep in the socket) and outward axis of each eye socket."""
    out = []
    for sx in (-1, 1):
        c = np.array([sx * 0.33, -0.09, 0.62])
        axis = np.array([sx * 0.18, 0.02, 1.0])
        out.append({"centre": c.tolist(), "axis": (axis / np.linalg.norm(axis)).tolist(), "radius": 0.2})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--step", type=float, default=0.008)
    ap.add_argument("--jaw", type=float, default=24.0)
    ap.add_argument("--flat-back", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    fn = lambda p: skull(p, a.jaw, a.flat_back)  # noqa: E731
    vals, origin, step = sdf.evaluate(fn, (-1.12, -1.6, -1.35), (1.12, 1.42, 1.25), a.step)
    v, f = sdf.mesh(vals, origin, step)
    bone, teeth, sock = skull_fields(v.astype(F), a.jaw, a.flat_back)
    label = np.where(teeth < bone, 1, 0)
    label[(label == 0) & (sock > -0.06) & (sock < 0.03)] = 2
    np.savez_compressed(a.out, v=v, f=f, label=label.astype(np.int8), sockets=np.array(socket_frames(a.jaw), dtype=object),
                        jaw=a.jaw)
    print("skull: %d verts, %d tris, bbox %s..%s, %.1fs" % (len(v), len(f), v.min(0).round(3), v.max(0).round(3),
                                                           time.time() - t0))


if __name__ == "__main__":
    main()
