"""
engine.py — the steps the app runs, with no Streamlit in them: scan files, check them,
measure them through a region, and package the results.

A frame is never kept in memory after it is measured (a 12 MP DNG is ~48 MB as float32);
changing the region reads the files again, which takes a fraction of a second per frame.

Inputs:  paths of RAW files (uploaded to a temporary folder or read from a local folder).
Outputs: scan() → one row per file; measure() → one row per file and channel; checks() →
         warnings; export_zip() → CSVs, the run's YAML and a provenance record.
"""

from __future__ import annotations

import io
import json
import platform
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import __version__, calibration, names, rawio, regions, signals

ROLES = ("standard", "blank", "unknown", "dark", "exclude")


def list_raw(folder: Path) -> list[Path]:
    """RAW files under a folder, recursively, sorted by path."""
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and rawio.is_raw(p))


SCAN_COLUMNS = ["file", "folder", "rel", "path", "role", "conc_nM", "guessed_from", "encoding",
                "black", "white", "quantum", "quantum_source", "full_scale_dn", "flip", "grid",
                "iso", "exposure_s", "model", "frame_mean_dn", "pixel_hash", "duplicate_of",
                "error"]  # fmt: skip


def scan(paths: list[Path], root: Path | None = None) -> pd.DataFrame:
    """Read every file once: encoding, orientation, tags, pixel hash and a role guess.

    The DN scale of a frame with too few levels to infer it alone is taken from the other
    frames of the series stored the same way (same black and white level).
    """
    rows = []
    for p in paths:
        role, c, src = names.guess_role(p)
        row = {"file": p.name, "folder": p.parent.name,
               "rel": str(p.relative_to(root)) if root else p.name, "path": str(p),
               "role": role, "conc_nM": c, "guessed_from": src}  # fmt: skip
        try:
            f = rawio.read_frame(p)
        except rawio.READ_ERRORS as e:  # a file rawpy cannot read is listed, not fatal
            rows.append({**row, "role": "exclude", "error": str(e)})
            continue
        h, w = regions.viewer_shape(f)
        row.update(
            encoding=f.encoding,
            black=f.black,
            white=f.white,
            quantum=f.quantum,
            quantum_source="frame" if f.quantum_confident else "uncertain",
            full_scale_dn=round(f.full_scale, 1),
            flip=f.flip,
            grid=f"{w}×{h}",
            iso=f.tags.get("iso"),
            exposure_s=f.tags.get("exposure_s"),
            model=f.tags.get("model"),
            frame_mean_dn=float(np.mean(f.dn)),
            pixel_hash=f.pixel_hash,
            error=None,
        )
        rows.append(row)
    df = pd.DataFrame(rows).reindex(columns=SCAN_COLUMNS)
    df["role"] = df.role.astype(object)
    # Series-level quantum for frames that cannot tell on their own.
    for _, g in df[df.error.isna()].groupby(["black", "white"]):
        sure = g[g.quantum_source == "frame"].quantum
        unsure = g.index[g.quantum_source == "uncertain"]
        if len(sure) and len(unsure):
            q = float(sure.median())
            old = df.loc[unsure, "quantum"].astype(float)
            df.loc[unsure, "frame_mean_dn"] *= old / q
            df.loc[unsure, "full_scale_dn"] = ((g.white.iloc[0] - g.black.iloc[0]) / q).round(1)
            df.loc[unsure, "quantum"] = q
            df.loc[unsure, "quantum_source"] = "series"
    first = {}
    dup = []
    for h, fn in zip(df.pixel_hash, df.rel):
        if isinstance(h, str) and h in first:
            dup.append(first[h])
        else:
            if isinstance(h, str):
                first.setdefault(h, fn)
            dup.append(None)
    df["duplicate_of"] = dup
    # A pixel-identical copy would count one exposure twice: exclude it by default.
    df.loc[df.duplicate_of.notna(), "role"] = "exclude"
    return df


def checks(meta: pd.DataFrame) -> list[str]:
    """Warnings about the set as a whole, worded for the person who took the pictures."""
    out = []
    ok = meta[meta.role != "exclude"]
    if meta.empty or meta.error.notna().all():
        return ["No file could be read as RAW."]
    for _, r in meta[meta.duplicate_of.notna()].iterrows():
        out.append(f"{r.rel} is pixel-identical to {r.duplicate_of}: the same exposure saved "
                   "twice. It is excluded; check which concentration it really is.")  # fmt: skip
    if ok.grid.nunique() > 1:
        out.append(
            f"Frames of different sizes ({', '.join(ok.grid.unique())}): one region "
            "cannot be applied to all; only frames the size of the first are measured."
        )
    if ok.encoding.nunique() > 1:
        out.append("The files store RAW in different ways (" + "; ".join(ok.encoding.unique())
                   + "). ecl-lab puts them all on the sensor's DN scale, but different "
                   "encodings usually mean different app versions or days: check that the "
                   "exposure settings match.")  # fmt: skip
    for _, r in ok[ok.quantum_source == "uncertain"].iterrows():
        out.append(f"{r.rel}: too few distinct levels to tell how the app scaled the data, and "
                   "no other frame stored the same way to take it from. Its DN scale "
                   f"(×{r.quantum:.2f}) is a guess: exclude it or add frames from the same "
                   "session.")  # fmt: skip
    for enc, g in ok.groupby("encoding"):
        q = g.quantum.dropna()
        if len(q) > 1 and q.max() / q.min() > 1.005:
            out.append(
                f"Files stored as '{enc}' give different scale factors "
                f"({q.min():.2f}–{q.max():.2f}): check them before trusting the DN scale."
            )
    for col, label in (("iso", "ISO"), ("exposure_s", "exposure time")):
        v = ok[col].dropna().unique() if col in ok else []
        if len(v) > 1:
            out.append(
                f"Different {label} across frames ({', '.join(f'{x:g}' for x in v)}): "
                "signals are only comparable at one setting."
            )
    nb = int((ok.role == "blank").sum())
    if nb < calibration.MIN_BLANKS:
        out.append(
            f"{nb} blank frame(s): at least {calibration.MIN_BLANKS} are needed for a "
            "detection limit, and three or more for one worth quoting."
        )
    dis = ok[ok.guessed_from.astype(str).str.contains("DISAGREES")]
    if len(dis):
        out.append(f"{len(dis)} file(s) where the file name and the folder give different "
                   "concentrations (e.g. " + dis.rel.iloc[0] + "); the value written with a decimal "
                   "point was used. Check the conc column.")  # fmt: skip
    if (ok.role == "standard").any() and ok[ok.role == "standard"].conc_nM.isna().any():
        out.append("Some standards have no concentration: set it in the table.")
    return out


def eligible(meta: pd.DataFrame) -> pd.DataFrame:
    """Frames that will be measured: not excluded and readable."""
    return meta[(meta.role != "exclude") & meta.error.isna()]


def brightest(meta: pd.DataFrame) -> str | None:
    """Path of the frame with most light, to suggest a region on."""
    ok = eligible(meta)
    return None if ok.empty else str(ok.loc[ok.frame_mean_dn.idxmax(), "path"])


def measure(
    meta: pd.DataFrame, region: regions.Region, grid: str | None = None, progress=None
) -> pd.DataFrame:
    """Signals of the eligible frames of one grid through the region (a row per frame and channel).

    grid: the frame size the region was drawn on ('W×H'); frames of another size are skipped
    (skipped_frames lists them). Default: the grid of the first eligible frame.
    """
    ok = eligible(meta).reset_index(drop=True)
    cols = ["file", "role", "conc_nM", "channel", "n_px", "mean_dn", "sd_dn", "median_dn",
            "clipped_pct", "tally_0", "tally_1", "tally_2", "tally_3", "tally_4+"]  # fmt: skip
    if ok.empty:
        return pd.DataFrame(columns=cols)
    grid = grid or ok.grid.iloc[0]
    rows = []
    for i, r in ok.iterrows():
        if r.grid == grid:
            f = rawio.read_frame(r.path, quantum=r.quantum)
            m = regions.sensor_mask(region, f)
            for s in signals.frame_signals(f, m):
                rows.append({"file": r.rel, "role": r.role, "conc_nM": r.conc_nM, **s})
        if progress:
            progress((i + 1) / len(ok), r.rel)
    return pd.DataFrame(rows).reindex(columns=cols)


def skipped_frames(meta: pd.DataFrame, grid: str) -> list[str]:
    """Eligible frames of another size than the measured grid."""
    ok = eligible(meta)
    return list(ok[ok.grid != grid].rel)


def config_yaml(meta: pd.DataFrame, region: regions.Region, params: dict) -> str:
    """Everything needed to repeat the run: files with roles, region and fit parameters."""
    files = [{"file": r.rel, "role": r.role, "conc_nM": None if pd.isna(r.conc_nM) else float(r.conc_nM),
              "sha256_pixels": getattr(r, "pixel_hash", None)} for r in meta.itertuples()]  # fmt: skip
    doc = _plain({"ecl_lab": __version__, "region": region.as_dict(), "fit": params,
                  "files": files})  # fmt: skip
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def _plain(x):
    """numpy scalars and NaN → plain Python, so YAML and JSON can write them."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def provenance() -> dict:
    """Versions and time of the run."""
    import rawpy

    return {
        "ecl_lab": __version__,
        "python": platform.python_version(),
        "rawpy": rawpy.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def export_zip(
    meta: pd.DataFrame,
    sig: pd.DataFrame,
    fits: list[dict],
    levels: dict,
    region: regions.Region,
    params: dict,
    figures: dict[str, bytes] | None = None,
) -> bytes:
    """A zip with the frame table, signals, fits, level tables, the run's YAML and provenance."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("files.csv", meta.drop(columns=["path"], errors="ignore").to_csv(index=False))
        z.writestr("signals.csv", sig.to_csv(index=False))
        z.writestr("calibration.csv", pd.DataFrame(fits).to_csv(index=False))
        for ch, t in levels.items():
            z.writestr(f"levels_{ch}.csv", t.to_csv(index=False))
        z.writestr("run.yaml", config_yaml(meta, region, params))
        z.writestr("provenance.json", json.dumps(provenance(), indent=2))
        for name, data in (figures or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


def radial_sweep(
    meta: pd.DataFrame,
    cx: float,
    cy: float,
    r_max: float,
    step: float = 2.0,
    grid: str | None = None,
    progress=None,
) -> pd.DataFrame:
    """Mean DN of every frame in discs of growing radius about (cx, cy), one reading per frame.

    Each frame is reduced to sums per ring of width `step` cells; the disc of radius R holds
    the cells with distance <= R, the same rule as Region, so a sweep radius and a circle of
    that radius give the same mean. Radii are in viewer cells.
    """
    ok = eligible(meta).reset_index(drop=True)
    radii = np.arange(1, int(np.ceil(r_max / step)) + 1) * step
    rows = []
    grid = grid or (ok.grid.iloc[0] if not ok.empty else None)
    for i, r in ok.iterrows():
        if r.grid != grid:
            continue
        f = rawio.read_frame(r.path, quantum=r.quantum)
        vh, vw = regions.viewer_shape(f)
        yy, xx = np.mgrid[:vh, :vw]
        d = np.hypot(xx - cx, yy - cy)
        ring = np.maximum(np.ceil(d / step).astype(np.int64) - 1, 0)  # d in ((k)·step, (k+1)·step]
        ring = rawio.to_sensor(ring, f.flip)
        inside = ring < radii.size
        n = np.cumsum(np.bincount(ring[inside], minlength=radii.size))
        for ch in ("R", "G", "B"):
            w = f.channel(ch)[inside].astype(np.float64)
            s = np.cumsum(np.bincount(ring[inside], weights=w, minlength=radii.size))
            with np.errstate(invalid="ignore", divide="ignore"):
                m = s / n
            rows += [{"file": r.rel, "role": r.role, "conc_nM": r.conc_nM, "channel": ch,
                      "radius": float(rad), "mean_dn": float(v), "n_cells": int(c)}
                     for rad, v, c in zip(radii, m, n)]  # fmt: skip
        if progress:
            progress((i + 1) / len(ok), r.rel)
    return pd.DataFrame(
        rows, columns=["file", "role", "conc_nM", "channel", "radius", "mean_dn", "n_cells"]
    )


def activity_map(
    meta: pd.DataFrame,
    channel: str,
    c_max: float | None,
    block: int = 8,
    grid: str | None = None,
    progress=None,
) -> dict:
    """Where the electrode responds: the calibration slope fitted block by block.

    Every standard up to c_max and every blank is read once; each frame's channel is turned to
    viewer orientation and averaged over blocks of `block` × `block` cells, and an ordinary
    least-squares slope of block signal against concentration is accumulated for every block.
    Also returns the net signal map at the highest level in range (that level's mean minus the
    blanks' mean). Descriptive only: a region drawn from this map would be chosen on the data it
    then calibrates.
    """
    ok = eligible(meta)
    ok = ok[ok.role.isin(["standard", "blank"]) & ok.conc_nM.notna()]
    if c_max is not None:
        ok = ok[ok.conc_nM <= c_max]
    grid = grid or (ok.grid.iloc[0] if not ok.empty else None)
    ok = ok[ok.grid == grid].reset_index(drop=True)
    if ok.empty or ok.conc_nM.nunique() < 2:
        raise ValueError("need frames at two concentrations at least (blanks count as 0)")
    top = float(ok.conc_nM.max())
    sx = sxx = sy = sxy = None
    n = 0
    top_sum, top_n, blank_sum, blank_n = 0.0, 0, 0.0, 0
    for i, r in ok.iterrows():
        f = rawio.read_frame(r.path, quantum=r.quantum)
        a = rawio.to_viewer(f.channel(channel).astype(np.float64), f.flip)
        h, w = (a.shape[0] // block) * block, (a.shape[1] // block) * block
        y = a[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
        x = float(r.conc_nM)
        if sx is None:
            sx, sxx = 0.0, 0.0
            sy, sxy = np.zeros_like(y), np.zeros_like(y)
        sx, sxx, n = sx + x, sxx + x * x, n + 1
        sy += y
        sxy += x * y
        if x == top:
            top_sum, top_n = top_sum + y, top_n + 1
        if r.role == "blank" or x == 0:
            blank_sum, blank_n = blank_sum + y, blank_n + 1
        if progress:
            progress((i + 1) / len(ok), r.rel)
    slope = (n * sxy - sx * sy) / (n * sxx - sx**2)
    net_top = top_sum / top_n - (blank_sum / blank_n if blank_n else 0.0)
    return {"slope": slope, "net_top": net_top, "top_nM": top, "block": block,
            "n_frames": n, "has_blank": blank_n > 0}  # fmt: skip


def radial_profile(
    m: np.ndarray, cx: float, cy: float, block: int, step: float = 4.0
) -> pd.DataFrame:
    """Median of a block map in rings about (cx, cy); radii in viewer cells like Region."""
    yy, xx = np.mgrid[: m.shape[0], : m.shape[1]]
    d = np.hypot((xx + 0.5) * block - cx, (yy + 0.5) * block - cy)
    rows = []
    for r0 in np.arange(0, d.max(), max(step, block)):
        sel = (d >= r0) & (d < r0 + max(step, block)) & np.isfinite(m)
        if sel.any():
            rows.append({"radius": r0 + max(step, block) / 2, "value": float(np.median(m[sel])),
                         "blocks": int(sel.sum())})  # fmt: skip
    return pd.DataFrame(rows)


def colour_map(m: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """A map as RGB uint8 through a perceptually ordered dark-to-bright scale (inferno-like)."""
    anchors = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]],
                       dtype=np.float64)  # fmt: skip
    t = np.clip((m - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
    t = np.nan_to_num(t, nan=0.0) * (len(anchors) - 1)
    k = np.minimum(t.astype(int), len(anchors) - 2)
    frac = (t - k)[..., None]
    rgb = anchors[k] * (1 - frac) + anchors[k + 1] * frac
    return rgb.astype(np.uint8)


def frame_map(meta: pd.DataFrame, path: str, channel: str, block: int = 8) -> np.ndarray:
    """Net signal of one frame, block by block, viewer orientation: frame minus the blanks' mean.

    A bright standard outside the fit range shows where the electrode emits without using the
    frames the calibration is built on, so a region drawn from it is not chosen on those data.
    """
    ok = eligible(meta)
    row = ok[ok.path == path].iloc[0]

    def blocks(p, q):
        f = rawio.read_frame(p, quantum=q)
        a = rawio.to_viewer(f.channel(channel).astype(np.float64), f.flip)
        h, w = (a.shape[0] // block) * block, (a.shape[1] // block) * block
        return a[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))

    m = blocks(row.path, row.quantum)
    bl = ok[(ok.role == "blank") & (ok.grid == row.grid)]
    if len(bl):
        m = m - np.mean([blocks(r.path, r.quantum) for r in bl.itertuples()], axis=0)
    return m


def _smooth(m: np.ndarray) -> np.ndarray:
    """3 × 3 box mean (NaN-safe), to keep single noisy blocks from steering the circle."""
    v = np.nan_to_num(m)
    p = np.pad(v, 1, mode="edge")
    return sum(p[i : i + m.shape[0], j : j + m.shape[1]] for i in range(3) for j in range(3)) / 9


def _disc_stats(m: np.ndarray, block: int, cx: float, cy: float, radii: np.ndarray):
    """Sum of the map and number of blocks inside discs about (cx, cy)."""
    yy, xx = np.mgrid[: m.shape[0], : m.shape[1]]
    d = np.hypot((xx + 0.5) * block - cx, (yy + 0.5) * block - cy)
    v = np.nan_to_num(m)
    sums = np.array([v[d <= r].sum() for r in radii], dtype=np.float64)
    counts = np.array([(d <= r).sum() for r in radii], dtype=np.float64)
    return sums, counts


def disc_snr(
    m: np.ndarray, block: int, cx: float, cy: float, radii: np.ndarray, noise: tuple | None = None
) -> np.ndarray:
    """Relative S/N of the mean of discs about (cx, cy).

    noise = (a, b): variance of a disc's mean = a + b / N_cells, with a the part common to the
    whole frame (it does not average away) and b the part independent from cell to cell. With
    noise None the noise is taken as independent (a = 0): S/N ∝ Σs / √N.
    """
    sums, counts = _disc_stats(m, block, cx, cy, radii)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sums / counts
        if noise is None:
            return mean * np.sqrt(counts)
        a, b = noise
        return mean / np.sqrt(a + b / (counts * block**2))


def blank_noise_model(
    meta: pd.DataFrame, channel: str, cx: float, cy: float, r_max: float, grid: str | None = None
) -> dict | None:
    """Fit var(disc mean of the blank frames) = a + b / N_cells over radii; None without 2 blanks.

    The blanks are read through discs of growing radius about (cx, cy); at each radius the
    variance across blank frames of the disc mean is one point, and a, b ≥ 0 are fitted by least
    squares over all radii, which steadies an estimate that three blanks alone could not give.
    """
    bl = meta[(meta.role == "blank")].copy()
    bl = eligible(bl)
    if len(bl) < calibration.MIN_BLANKS:
        return None
    sw = radial_sweep(bl, cx, cy, r_max, step=max(1.0, r_max / 60), grid=grid)
    sw = sw[sw.channel == channel]
    g = sw.groupby("radius").agg(var=("mean_dn", lambda v: float(np.var(v, ddof=1))),
                                 n=("n_cells", "first")).dropna()  # fmt: skip
    g = g[g.n > 0]
    if len(g) < 3:
        return None
    from scipy.optimize import nnls

    A = np.column_stack([np.ones(len(g)), 1.0 / g.n.to_numpy()])
    (a, b), _ = nnls(A, g["var"].to_numpy())
    return {"a": float(a), "b": float(b), "n_blanks": len(bl), "table": g.reset_index()}


def suggest_circle(m: np.ndarray, block: int, noise: tuple | None = None) -> dict:
    """Circle (centre, radius, in viewer cells) that maximises the S/N of a map's mean.

    Centre: centroid of the smoothed map weighted by its values, over the blocks above half its
    maximum. Radius: the disc about that centre with the largest S/N under the noise model
    (see disc_snr); with noise None, the largest Σs / √N.
    """
    s = _smooth(m)
    top = float(np.nanmax(s))
    if not top > 0:
        raise ValueError("the map has no positive response to centre a region on")
    yy, xx = np.mgrid[: s.shape[0], : s.shape[1]]
    wgt = np.where(s >= 0.5 * top, s, 0.0)
    cx = float(((xx + 0.5) * block * wgt).sum() / wgt.sum())
    cy = float(((yy + 0.5) * block * wgt).sum() / wgt.sum())
    r_lim = float(np.hypot(*s.shape) * block / 2)
    radii = np.arange(block, r_lim, max(1.0, block / 2))
    snr = disc_snr(m, block, cx, cy, radii, noise)
    k = int(np.nanargmax(snr))
    return {"cx": cx, "cy": cy, "r": float(radii[k]), "snr": float(snr[k]),
            "curve": pd.DataFrame({"radius": radii, "snr": snr})}  # fmt: skip
