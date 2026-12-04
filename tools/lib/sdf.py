"""Signed distance field modelling: primitives, smooth booleans, chunked grid evaluation and polygonisation.

Every primitive takes p as an (N, 3) float32 array and returns (N,) distances (negative inside). Shapes are built as
plain Python functions p -> d, composed with the smooth operators below, then meshed with marching cubes
(scikit-image) on a regular grid evaluated in chunks."""
import numpy as np

F = np.float32


def _v(x):
    return np.asarray(x, dtype=F)


# ------------------------------------------------------------------ rotations and frames
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return _v([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return _v([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return _v([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def local(p, center, rot=None):
    """Point in the frame of a primitive placed at center with rotation rot (local -> world)."""
    q = p - _v(center)
    return q @ rot if rot is not None else q


# ------------------------------------------------------------------ primitives
def sphere(p, c, r):
    return np.linalg.norm(p - _v(c), axis=1) - F(r)


def ellipsoid(p, c, r, rot=None):
    """Inigo Quilez' bound-corrected ellipsoid distance."""
    q = local(p, c, rot)
    r = _v(r)
    k0 = np.linalg.norm(q / r, axis=1)
    k1 = np.linalg.norm(q / (r * r), axis=1)
    return (k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)).astype(F)


def capsule(p, a, b, r):
    a, b = _v(a), _v(b)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / F(ba @ ba), 0, 1)
    return (np.linalg.norm(pa - h[:, None] * ba, axis=1) - F(r)).astype(F)


def polyline_capsule(p, pts, r):
    """Union of capsules along a polyline (r scalar or one radius per point, interpolated per segment)."""
    pts = _v(pts)
    rs = np.full(len(pts), r, F) if np.ndim(r) == 0 else _v(r)
    d = np.full(len(p), np.inf, F)
    for i in range(len(pts) - 1):
        d = np.minimum(d, cone_capsule(p, pts[i], pts[i + 1], rs[i], rs[i + 1]))
    return d


def round_box(p, c, half, radius, rot=None):
    q = np.abs(local(p, c, rot)) - _v(half) + F(radius)
    return (np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - F(radius)).astype(F)


def torus(p, c, R, r, rot=None):
    q = local(p, c, rot)
    xz = np.sqrt(q[:, 0] ** 2 + q[:, 2] ** 2) - F(R)
    return np.sqrt(xz ** 2 + q[:, 1] ** 2) - F(r)


def cone_capsule(p, a, b, ra, rb):
    """Round cone between spheres (a, ra) and (b, rb) (IQ's sdRoundCone, exact)."""
    a, b = _v(a), _v(b)
    ba = b - a
    l2 = F(ba @ ba)
    rr = F(ra - rb)
    a2 = l2 - rr * rr
    il2 = F(1.0) / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - y[:, None] * ba
    x2 = (xv * xv).sum(1)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d = np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - F(rb),
                 np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - F(ra),
                          (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - F(ra)))
    return d.astype(F)


def plane(p, n, d):
    n = _v(n) / np.linalg.norm(n)
    return p @ n - F(d)


# ------------------------------------------------------------------ booleans
def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / F(k), 0, 1)
    return (b * (1 - h) + a * h - F(k) * h * (1 - h)).astype(F)


def smax(a, b, k):
    return -smin(-a, -b, k)


def ssub(a, b, k):
    """a minus b."""
    return smax(a, -b, k)


def union(*ds, k=0.0):
    out = ds[0]
    for d in ds[1:]:
        out = smin(out, d, k)
    return out


# ------------------------------------------------------------------ evaluation and meshing
def evaluate(fn, lo, hi, step, chunk=2_000_000, log=print):
    """fn on the grid [lo, hi] with spacing step -> (values (nx, ny, nz) float32, origin, step)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / step).astype(int) + 1
    xs = (lo[0] + np.arange(n[0]) * step).astype(F)
    ys = (lo[1] + np.arange(n[1]) * step).astype(F)
    zs = (lo[2] + np.arange(n[2]) * step).astype(F)
    out = np.empty((n[0], n[1], n[2]), F)
    slab = max(1, chunk // (n[1] * n[2]))
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    yz = np.stack([Y.ravel(), Z.ravel()], 1)
    for i0 in range(0, n[0], slab):
        i1 = min(n[0], i0 + slab)
        X = np.repeat(xs[i0:i1], len(yz))
        P = np.column_stack([X, np.tile(yz[:, 0], i1 - i0), np.tile(yz[:, 1], i1 - i0)]).astype(F)
        out[i0:i1] = fn(P).reshape(i1 - i0, n[1], n[2])
    log("sdf grid %s = %.1f M points" % (tuple(n), n.prod() / 1e6))
    return out, lo, step


def mesh(values, origin, step, level=0.0):
    from skimage.measure import marching_cubes
    v, f, n, _ = marching_cubes(values, level=level, spacing=(step, step, step), allow_degenerate=False)
    v = v + np.asarray(origin)
    # skimage winds the faces outward for a field that grows outward (negative inside): no flip
    return v.astype(np.float64), f.astype(np.int64)


def mesh_sparse(fn, lo, hi, step, block=16, safety=1.6, chunk=3_000_000, log=print):
    """Marching cubes only in the blocks the surface can pass through: fn is evaluated at the block centres first
    (a block is kept when |d| is below its half diagonal times `safety`, which covers fields that are not exact
    distances), then on the fine grid of the kept blocks. Shared block faces get identical vertices (welded)."""
    from skimage.measure import marching_cubes
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    bsize = block * step
    nb = np.ceil((hi - lo) / bsize).astype(int)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in nb], indexing="ij"), -1).reshape(-1, 3)
    centres = (lo + (idx + 0.5) * bsize).astype(F)
    dc = np.concatenate([fn(centres[i:i + chunk]) for i in range(0, len(centres), chunk)])
    keep = idx[np.abs(dc) < safety * bsize * np.sqrt(3) / 2]
    g = np.arange(block + 1)
    local_pts = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    per = len(local_pts)
    vals = np.empty((len(keep), per), F)
    bpc = max(1, chunk // per)
    for i in range(0, len(keep), bpc):
        k = keep[i:i + bpc]
        pts = (lo + (k[:, None, :] * block + local_pts[None]) * step).reshape(-1, 3).astype(F)
        vals[i:i + len(k)] = fn(pts).reshape(len(k), per)
    verts, faces, off = [], [], 0
    for b, k in enumerate(keep):
        vb = vals[b].reshape(block + 1, block + 1, block + 1)
        if vb.min() > 0 or vb.max() < 0:
            continue
        try:
            v, f, _, _ = marching_cubes(vb, level=0.0, spacing=(step, step, step), allow_degenerate=False)
        except (ValueError, RuntimeError):
            continue
        verts.append(v + lo + k * bsize)
        faces.append(f + off)
        off += len(v)
    v = np.concatenate(verts)
    f = np.concatenate(faces)
    key = np.round((v - lo) / (step * 1e-3)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    v = v[first]
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    log("sparse sdf: %d of %d blocks, %.1f M points, %d verts, %d tris" % (len(keep), len(idx), len(keep) * per / 1e6,
                                                                         len(v), len(f)))
    return v.astype(np.float64), f.astype(np.int64)


def gradient_normals(fn, v, eps=1e-3):
    v = v.astype(F)
    e = np.eye(3, dtype=F) * F(eps)
    g = np.stack([fn(v + e[i]) - fn(v - e[i]) for i in range(3)], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
