"""Procedural 3D noise in numpy (value noise, fBm, ridged, cellular), evaluated at texel positions so painted
textures run seamlessly across UV seams."""
import numpy as np

F = np.float32


def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * np.uint32(73856093)) ^ (iy.astype(np.uint32) * np.uint32(19349663)) ^ \
        (iz.astype(np.uint32) * np.uint32(83492791)) ^ np.uint32((seed * 2654435761) & 0xFFFFFFFF)
    h ^= h >> np.uint32(13)
    h *= np.uint32(1274126177)
    h ^= h >> np.uint32(16)
    return h


def _u01(h):
    return (h & np.uint32(0xFFFFFF)).astype(F) * F(1.0 / 16777216.0)


def value(p, seed=0):
    """Value noise in [0, 1] with quintic interpolation; p (N, 3)."""
    p = np.asarray(p, F)
    i = np.floor(p)
    f = p - i
    i = i.astype(np.int64)
    u = f * f * f * (f * (f * F(6) - F(15)) + F(10))
    out = np.zeros(len(p), F)
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1 - u[:, 2]
                out += wx * wy * wz * _u01(_hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed))
    return out


def fbm(p, octaves=4, seed=0, lacunarity=2.03, gain=0.5):
    p = np.asarray(p, F)
    total = np.zeros(len(p), F)
    amp, norm = F(1), F(0)
    for o in range(octaves):
        total += amp * value(p, seed + 101 * o)
        norm += amp
        p = p * F(lacunarity) + F(17.31)
        amp *= F(gain)
    return total / norm


def ridged(p, octaves=4, seed=0):
    p = np.asarray(p, F)
    total = np.zeros(len(p), F)
    amp, norm = F(1), F(0)
    for o in range(octaves):
        n = 1 - np.abs(value(p, seed + 37 * o) * 2 - 1)
        total += amp * n * n
        norm += amp
        p = p * F(2.07) + F(5.17)
        amp *= F(0.5)
    return total / norm


def cellular(p, seed=0, jitter=0.85):
    """(F1, F2) distances to the nearest feature points of a jittered grid (Worley)."""
    p = np.asarray(p, F)
    i = np.floor(p).astype(np.int64)
    f = p - i
    d1 = np.full(len(p), 9.0, F)
    d2 = np.full(len(p), 9.0, F)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                h = _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
                ox = _u01(h)
                oy = _u01(h * np.uint32(48271))
                oz = _u01(h * np.uint32(69621))
                rx = F(dx) + F(0.5) + (ox - F(0.5)) * F(jitter) - f[:, 0]
                ry = F(dy) + F(0.5) + (oy - F(0.5)) * F(jitter) - f[:, 1]
                rz = F(dz) + F(0.5) + (oz - F(0.5)) * F(jitter) - f[:, 2]
                d = np.sqrt(rx * rx + ry * ry + rz * rz)
                closer = d < d1
                d2 = np.where(closer, d1, np.minimum(d2, d))
                d1 = np.where(closer, d, d1)
    return d1, d2


def smoothstep(a, b, x):
    t = np.clip((x - F(a)) / F(b - a), 0, 1)
    return t * t * (F(3) - F(2) * t)


def ramp(t, stops):
    """Colour ramp: t (N,) in [0, 1], stops [(t, (r, g, b)), ...] -> (N, 3)."""
    ts = np.array([s[0] for s in stops], F)
    cs = np.array([s[1] for s in stops], F)
    t = np.clip(np.asarray(t, F), 0, 1)
    return np.stack([np.interp(t, ts, cs[:, k]).astype(F) for k in range(3)], 1)
