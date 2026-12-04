"""2D outlines and their signed distance, for extruded SDF parts (frames, blades, plates).

Shape2D rasterises a closed polygon at a fine resolution and keeps the exact Euclidean distance to its edge (cv2
distance transforms of the inside and the outside), so a 3D field can sample it with bilinear interpolation instead of
measuring every edge segment for millions of points."""
import cv2
import numpy as np

F = np.float32


def bezier(points, n=24):
    """Points of a Bezier curve (any degree) through its control points, endpoints included."""
    P = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    out = np.zeros((n, P.shape[1]))
    deg = len(P) - 1
    from math import comb
    for i, p in enumerate(P):
        out += comb(deg, i) * (1 - t) ** (deg - i) * t ** i * p
    return out


def path(*segments):
    """Concatenate curve segments (each an (n, 2) array) into one polyline without duplicated joints."""
    out = [segments[0]]
    for s in segments[1:]:
        out.append(s[1:] if np.allclose(s[0], out[-1][-1]) else s)
    return np.vstack(out)


def mirror_closed(right_half):
    """Closed outline symmetric about x = 0 from its right half (top point to bottom point, x >= 0)."""
    left = right_half[::-1].copy()
    left[:, 0] *= -1
    return np.vstack([right_half, left[1:-1]])


class Shape2D:
    def __init__(self, poly, res=0.02, pad=6.0):
        poly = np.asarray(poly, float)
        self.lo = poly.min(0) - pad
        self.hi = poly.max(0) + pad
        self.res = res
        w, h = np.ceil((self.hi - self.lo) / res).astype(int) + 1
        mask = np.zeros((h, w), np.uint8)
        pts = np.round((poly - self.lo) / res * 16).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_8, 4)
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        outside = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        self.grid = ((outside - inside) * res).astype(F)   # negative inside
        self.poly = poly

    def __call__(self, xy):
        """Signed distance at (N, 2) points (outside the raster: distance to the raster box, plus its edge value)."""
        g = (np.asarray(xy, F) - self.lo.astype(F)) / F(self.res)
        h, w = self.grid.shape
        gx = np.clip(g[:, 0], 0, w - 1.001)
        gy = np.clip(g[:, 1], 0, h - 1.001)
        x0 = gx.astype(np.int32)
        y0 = gy.astype(np.int32)
        fx, fy = gx - x0, gy - y0
        G = self.grid
        v = (G[y0, x0] * (1 - fx) * (1 - fy) + G[y0, x0 + 1] * fx * (1 - fy) + G[y0 + 1, x0] * (1 - fx) * fy +
             G[y0 + 1, x0 + 1] * fx * fy)
        out = np.hypot(np.maximum(g[:, 0] - gx, 0) + np.maximum(gx - g[:, 0], 0),
                       np.maximum(g[:, 1] - gy, 0) + np.maximum(gy - g[:, 1], 0)) * F(self.res)
        return (v + out).astype(F)


def extrude(d2, z, z0, z1, radius=0.0):
    """Extrusion of a 2D field d2 between z0 and z1 with rounded edges of the given radius (IQ's opExtrusion)."""
    h = (z1 - z0) / 2
    w = np.stack([d2 + F(radius), np.abs(z - F((z0 + z1) / 2)) - F(h) + F(radius)], 1)
    return (np.minimum(w.max(1), 0) + np.linalg.norm(np.maximum(w, 0), axis=1) - F(radius)).astype(F)


def band(d2, inner, outer):
    """2D field of the band where inner <= d2 <= outer (a strip along an outline)."""
    return np.maximum(F(inner) - d2, d2 - F(outer))
