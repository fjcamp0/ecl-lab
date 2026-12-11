"""
regions.py — the region of interest, as a mask on the half-resolution Bayer-cell grid.

A region is drawn in viewer orientation (the frame as the phone was held), on the grid of
2 × 2 Bayer cells, so each cell holds one R, two G and one B photosite. It is turned back to
sensor orientation once, as a boolean mask, and every plane is read through that mask: no
coordinate algebra per site, and circles, rectangles and annuli are all the same thing.

The automatic suggestion takes the brightest frame of the series (the one with most light,
usually the highest standard), smooths it, keeps the cells above Otsu's threshold, and returns
the largest connected blob as a filled disc of the same area and centroid. It is a starting
point for the user to accept or move, never applied silently.

Inputs:  a RawFrame (rawio) or its viewer-oriented shape.
Outputs: Region (shape, parameters, viewer mask), sensor-orientation masks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .rawio import RawFrame, to_sensor, to_viewer


@dataclass
class Region:
    """A region on the viewer-oriented half-resolution grid (cells, not photosites)."""

    kind: str  # 'circle', 'rectangle' or 'annulus'
    cx: float  # centre column
    cy: float  # centre row
    r: float = 0.0  # radius (circle) or outer radius (annulus)
    r_in: float = 0.0  # inner radius (annulus)
    w: float = 0.0  # width (rectangle)
    h: float = 0.0  # height (rectangle)

    def mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Boolean mask of the region on a viewer grid of `shape` (rows, cols)."""
        yy, xx = np.mgrid[: shape[0], : shape[1]]
        if self.kind == "rectangle":
            return (np.abs(xx - self.cx) <= self.w / 2) & (np.abs(yy - self.cy) <= self.h / 2)
        d = np.hypot(xx - self.cx, yy - self.cy)
        if self.kind == "annulus":
            return (d <= self.r) & (d >= self.r_in)
        return d <= self.r

    def as_dict(self) -> dict:
        """Plain dict for YAML export."""
        return {k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v
                for k, v in asdict(self).items()}  # fmt: skip


def viewer_shape(frame: RawFrame) -> tuple[int, int]:
    """Shape of the half-resolution grid in viewer orientation."""
    h, w = frame.channel("R").shape
    return (w, h) if frame.flip in (5, 6) else (h, w)


def sensor_mask(region: Region, frame: RawFrame) -> np.ndarray:
    """The region as a mask on the half-resolution grid in sensor orientation."""
    m = region.mask(viewer_shape(frame))
    out = to_sensor(m, frame.flip)
    if out.shape != frame.channel("R").shape:
        raise ValueError("region grid does not match the frame")
    return out


def default_region(frame: RawFrame) -> Region:
    """A centred circle of a third of the short side: something to start from."""
    h, w = viewer_shape(frame)
    return Region("circle", cx=w / 2, cy=h / 2, r=min(h, w) / 6)


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold of a 1-D sample."""
    v = values[np.isfinite(values)]
    hist, edges = np.histogram(v, bins=bins)
    mids = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids)
    mu0 = m0 / np.maximum(w0, 1)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(mids[int(np.argmax(between))])


def _box(a: np.ndarray, k: int) -> np.ndarray:
    """Box filter of half-width k (integral image), edges by reflection."""
    p = np.pad(a, k + 1, mode="reflect").cumsum(0).cumsum(1)
    n = 2 * k + 1
    s = p[n:, n:] - p[:-n, n:] - p[n:, :-n] + p[:-n, :-n]
    return s[: a.shape[0], : a.shape[1]] / n**2


def _largest_blob(mask: np.ndarray) -> np.ndarray:
    """Largest 4-connected component of a boolean mask (iterative flood fill)."""
    lab = np.zeros(mask.shape, np.int32)
    best, best_n, cur = 0, 0, 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        stack, n = [(y0, x0)], 0
        lab[y0, x0] = cur
        while stack:
            y, x = stack.pop()
            n += 1
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                inside = 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1]
                if inside and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = cur
                    stack.append((yy, xx))
        if n > best_n:
            best, best_n = cur, n
    return lab == best if best else np.zeros_like(mask)


def suggest_region(frame: RawFrame, shrink: float = 0.9) -> tuple[Region, dict]:
    """Disc on the brightest blob of a frame (viewer orientation), shrunk to stay off its edge.

    Works on a coarse grid (the plane binned to at most ~400 cells across) so a 12 MP frame
    takes well under a second.
    """
    lum = to_viewer(sum(frame.channel(c) for c in "RGB"), frame.flip).astype(np.float64)
    f = max(1, int(np.ceil(max(lum.shape) / 400)))
    h, w = (lum.shape[0] // f) * f, (lum.shape[1] // f) * f
    small = lum[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    smooth = _box(small, 2)
    thr = otsu(smooth.ravel())
    blob = _largest_blob(smooth > thr)
    if not blob.any():
        return default_region(frame), {"threshold": thr, "found": False}
    ys, xs = np.nonzero(blob)
    r = np.sqrt(blob.sum() / np.pi) * f * shrink
    region = Region("circle", cx=(xs.mean() + 0.5) * f, cy=(ys.mean() + 0.5) * f, r=float(r))
    contrast = float(smooth[blob].mean() / max(np.median(smooth[~blob]), 1e-9))
    return region, {"threshold": thr, "found": True, "contrast": contrast}
