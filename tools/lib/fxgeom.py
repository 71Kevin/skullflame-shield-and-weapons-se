"""Geometry of the fire effects (pure numpy): crossed flame cards, glow halos, overlays of existing triangles and flame
sheets over a 2D outline. Every builder returns (verts, tris, uvs, normals, colours RGBA) ready for an effect-shader
shape (additive, vertex alpha)."""
import numpy as np

COLUMNS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


def _norm(a):
    a = np.asarray(a, float)
    return a / max(np.linalg.norm(a), 1e-9)


def grid_tris(rows, cols, start):
    out = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = start + r * cols + c
            out += [(a, a + 1, a + cols), (a + 1, a + cols + 1, a + cols)]
    return out


def flame_cards(base, direction, up, length, width, cards=3, stations=8, alpha=0.9, u0=0.0, v_repeat=1.0,
                bend=0.6, roll=0.0, u_span=0.44):
    """Crossed cards along a quadratic curve leaving `base` along `direction` and bending towards `up`. Width tapers
    to the tip; vertex alpha fades to the edges, the root and the tip. Texture v runs along the length; each card shows
    u_span of the texture's width (smaller: fewer, broader tongues)."""
    d = _norm(direction)
    up = _norm(up)
    p0 = np.asarray(base, float)
    p1 = p0 + d * 0.45 * length * (1 - bend)
    p2 = p0 + d * length * (1 - bend) * 0.6 + up * length * (0.3 + bend * 0.7)
    side = np.cross(up, d) if abs(np.dot(up, d)) < 0.98 else np.cross([1.0, 0.0, 0.0], d)
    side = _norm(side)
    verts, tris, uvs, nrm, cols = [], [], [], [], []
    for k in range(cards):
        theta = np.pi * k / cards + roll
        start = len(verts)
        for i in range(stations + 1):
            s = i / stations
            q = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s ** 2 * p2
            t = _norm(2 * (1 - s) * (p1 - p0) + 2 * s * (p2 - p1))
            b = _norm(side - np.dot(side, t) * t)
            wdir = np.cos(theta) * b + np.sin(theta) * np.cross(t, b)
            half = 0.5 * width * (1 - s ** 1.6) * (0.75 + 0.25 * np.sin(np.pi * s)) + 0.02 * width
            profile = min(1.0, 0.35 + s / 0.15) * (1 - s) ** 1.1
            cn = _norm(np.cross(t, wdir))
            for x in COLUMNS:
                verts.append(q + wdir * x * half)
                uvs.append((u0 + 0.5 + 0.5 * u_span * x, s * v_repeat))
                nrm.append(cn)
                cols.append((1.0, 1.0, 1.0, alpha * (1 - x * x) * profile))
        tris += grid_tris(stations + 1, len(COLUMNS), start)
    return np.array(verts), np.array(tris), np.array(uvs), np.array(nrm), np.array(cols)


def halo(centre, normal, radius, segments=20, alpha=1.0):
    n = _norm(normal)
    a = _norm(np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0]))
    b = np.cross(n, a)
    c = np.asarray(centre, float)
    verts, uvs = [c], [(0.5, 0.5)]
    for k in range(segments):
        ang = 2 * np.pi * k / segments
        verts.append(c + (a * np.cos(ang) + b * np.sin(ang)) * radius)
        uvs.append((0.5 + 0.5 * np.cos(ang), 0.5 + 0.5 * np.sin(ang)))
    tris = [(0, 1 + k, 1 + (k + 1) % segments) for k in range(segments)]
    nrm = [n] * len(verts)
    cols = [(1.0, 1.0, 1.0, alpha)] * len(verts)
    return np.array(verts), np.array(tris), np.array(uvs), np.array(nrm), np.array(cols)


def overlay(v, t, n, tri_mask, offset, uv_fn, alpha_fn=None):
    """The selected triangles again, pushed out along their normals, with new UVs (uv_fn(points)) and vertex alpha."""
    sel = t[tri_mask]
    used = np.unique(sel)
    remap = -np.ones(len(v), np.int64)
    remap[used] = np.arange(len(used))
    pv = v[used] + n[used] * offset
    uv = uv_fn(pv)
    a = alpha_fn(pv) if alpha_fn else np.ones(len(pv))
    cols = np.column_stack([np.ones((len(pv), 3)), a])
    return pv, remap[sel], uv, n[used], cols


def sheet(field2d, x_range, y_range, z, normal, step, uv_fn, alpha_fn, margin=0.3):
    """Flat grid sheet over the inside of a 2D outline (field2d(xy) < -margin), at height z."""
    xs = np.arange(x_range[0], x_range[1] + step, step)
    ys = np.arange(y_range[0], y_range[1] + step, step)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    inside = (field2d(pts.astype(np.float32)) < -margin).reshape(len(ys), len(xs))
    cols_n = len(xs)
    tris = []
    for r in range(len(ys) - 1):
        for c in range(cols_n - 1):
            if inside[r, c] and inside[r, c + 1] and inside[r + 1, c] and inside[r + 1, c + 1]:
                a = r * cols_n + c
                tris += [(a, a + 1, a + cols_n), (a + 1, a + cols_n + 1, a + cols_n)]
    if not tris:
        return None
    tris = np.array(tris)
    used = np.unique(tris)
    remap = -np.ones(len(pts), np.int64)
    remap[used] = np.arange(len(used))
    p2 = pts[used]
    v = np.column_stack([p2, np.full(len(p2), z)])
    a = alpha_fn(v)
    cols = np.column_stack([np.ones((len(v), 3)), a])
    return v, remap[tris], uv_fn(v), np.tile(_norm(normal), (len(v), 1)), cols


def merge(parts):
    parts = [p for p in parts if p is not None]
    vs, ts, uvs, ns, cs, off = [], [], [], [], [], 0
    for v, t, uv, n, c in parts:
        vs.append(v)
        ts.append(np.asarray(t) + off)
        uvs.append(uv)
        ns.append(n)
        cs.append(c)
        off += len(v)
    return np.vstack(vs), np.vstack(ts), np.vstack(uvs), np.vstack(ns), np.vstack(cs)


def transform(part, fn_points, fn_normals):
    v, t, uv, n, c = part
    return fn_points(v), t, uv, fn_normals(n), c


def polygon_field(poly):
    """Signed distance to a closed polygon (negative inside), numpy only (for the few thousand points of a sheet)."""
    P = np.asarray(poly, float)
    A, B = P, np.roll(P, -1, axis=0)

    def f(pts):
        q = np.asarray(pts, float)[:, None, :]
        ab = (B - A)[None]
        t = np.clip(((q - A[None]) * ab).sum(2) / np.maximum((ab * ab).sum(2), 1e-12), 0, 1)
        d = np.linalg.norm(q - (A[None] + t[..., None] * ab), axis=2).min(1)
        x, y = q[:, 0, 0], q[:, 0, 1]
        inside = np.zeros(len(q), bool)
        for (x1, y1), (x2, y2) in zip(A, B):
            cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1)
            inside ^= cross
        return np.where(inside, -d, d)
    return f
