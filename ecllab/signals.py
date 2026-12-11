"""
signals.py — what each frame recorded inside the region: mean DN, spread, and the tally of
photosites at 0, 1, 2, 3 and 4 or more DN above black.

At low ECL intensity the histogram of a channel is not a bell curve sliding to the right; it is
a count of zeros, ones and twos, and concentration moves photosites out of the zero bin. The
mean DN above black is still the right signal (it is proportional to the photons collected),
but the tally shows how close to the floor a measurement is, and a frame whose region is mostly
zeros is quantised, not noisy.

Each Bayer site is read separately (R, G1, G2, B); G is reported as the mean of G1 and G2.

Inputs:  RawFrame (rawio), a sensor-orientation mask (regions.sensor_mask).
Outputs: one dict per frame and channel (frame_signals), stacked into a DataFrame by the caller.
"""

from __future__ import annotations

import numpy as np

from .rawio import RawFrame

TALLY_BINS = ("0", "1", "2", "3", "4+")


def site_stats(values: np.ndarray, full_scale: float) -> dict:
    """Mean, SD, median, tally and clipped share of one site's photosites in the region."""
    v = values.astype(np.float64)
    n = v.size
    r = np.round(v)
    tally = {
        "0": float(np.mean(r <= 0)),  # at or below black (read noise can go negative)
        "1": float(np.mean(r == 1)),
        "2": float(np.mean(r == 2)),
        "3": float(np.mean(r == 3)),
        "4+": float(np.mean(r >= 4)),
    }
    return {
        "n_px": int(n),
        "mean_dn": float(v.mean()),
        "sd_dn": float(v.std(ddof=1)) if n > 1 else float("nan"),
        "median_dn": float(np.median(v)),
        "clipped_pct": 100.0 * float(np.mean(v >= full_scale - 0.5)),
        **{f"tally_{k}": t for k, t in tally.items()},
    }


def frame_signals(frame: RawFrame, mask: np.ndarray) -> list[dict]:
    """Per-channel statistics of a frame inside a sensor-orientation half-resolution mask."""
    if not mask.any():
        raise ValueError("the region is empty")
    fs = frame.full_scale
    out = []
    g = {}
    for site in ("R", "G1", "G2", "B"):
        g[site] = frame.plane(site)[mask]
    for ch, vals in (("R", g["R"]), ("G", np.concatenate([g["G1"], g["G2"]])), ("B", g["B"])):
        out.append({"channel": ch, **site_stats(vals, fs)})
    return out


def background_signals(frame: RawFrame, mask: np.ndarray) -> dict[str, float]:
    """Mean DN per channel outside the region (a ring of dark electrode or cell), for a check."""
    out = {}
    for ch in ("R", "G", "B"):
        vals = frame.channel(ch)[~mask]
        out[ch] = float(vals.mean()) if vals.size else float("nan")
    return out
