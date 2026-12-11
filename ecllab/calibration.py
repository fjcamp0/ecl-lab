"""
calibration.py — ECL calibration: net signal against concentration, detection limits, and a
test of each level against the blank.

Signal of a frame = mean DN above black inside the region, per channel. Net signal = signal
minus the mean of the blank frames (same channel). The line is fitted by ordinary least squares
to the individual frames of the standards in the chosen range, not to level means, so the
replicate scatter enters the uncertainty of the slope.

Detection limit, from the blanks: LOD = k·s_blank / slope and LOQ = 10·s_blank / slope, where
s_blank is the standard deviation of the blank frames' mean DN, frame to frame. The pixel SD
inside one frame measures something else (the spread of single photosites around the region's
mean, read noise and shot noise of one photosite) and cannot stand in for it. k = 3 by default, as in the
ECLiCare paper; 3.3 (IUPAC, with the t-factor folded in) is an option.

Each level is also compared with the blank by Welch's t-test on the frame means: it says
whether a level is distinguishable at all, which is what a newcomer needs to know first.

Inputs:  a DataFrame of frame signals (one row per frame and channel) with role and conc_nM.
Outputs: fit() → dict of slope, intercept, their SE, R², LOD, LOQ; level_table() → DataFrame.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd

MIN_BLANKS = 2


def blank_stats(df: pd.DataFrame, channel: str) -> dict:
    """Mean and frame-to-frame SD of the blank frames of one channel."""
    b = df[(df.role == "blank") & (df.channel == channel)].mean_dn.to_numpy(float)
    return {
        "n_blank": int(b.size),
        "blank_mean": float(b.mean()) if b.size else float("nan"),
        "s_blank": float(b.std(ddof=1)) if b.size >= MIN_BLANKS else float("nan"),
    }


def fit(
    df: pd.DataFrame,
    channel: str,
    c_max: float | None = None,
    c_min: float | None = None,
    k_lod: float = 3.0,
) -> dict:
    """Least-squares line of net signal against concentration (nM) for one channel."""
    bs = blank_stats(df, channel)
    s = df[(df.role == "standard") & (df.channel == channel) & df.conc_nM.notna()].copy()
    if c_max is not None:
        s = s[s.conc_nM <= c_max]
    if c_min is not None:
        s = s[s.conc_nM >= c_min]
    base = bs["blank_mean"] if np.isfinite(bs["blank_mean"]) else 0.0
    x = s.conc_nM.to_numpy(float)
    y = s.mean_dn.to_numpy(float) - base
    out = {"channel": channel, "n_points": int(x.size), "n_levels": int(np.unique(x).size), **bs}
    nan = float("nan")
    if np.unique(x).size < 2:
        return {**out, "slope": nan, "intercept": nan, "r2": nan, "lod_nM": nan, "loq_nM": nan,
                "se_slope": nan, "se_intercept": nan, "s_yx": nan}  # fmt: skip
    A = np.column_stack([x, np.ones_like(x)])
    (m, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - (m * x + b)
    dof = x.size - 2
    s_yx = float(np.sqrt(res @ res / dof)) if dof > 0 else nan
    sxx = float(((x - x.mean()) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out.update(
        slope=float(m),
        intercept=float(b),
        se_slope=s_yx / np.sqrt(sxx) if dof > 0 else nan,
        se_intercept=s_yx * np.sqrt(1 / x.size + x.mean() ** 2 / sxx) if dof > 0 else nan,
        # The net intercept also carries the uncertainty of the blank mean subtracted from
        # every point; se_intercept above is conditional on that mean.
        se_intercept_incl_blank=float(
            np.sqrt(
                (s_yx**2 * (1 / x.size + x.mean() ** 2 / sxx) if dof > 0 else 0.0)
                + (bs["s_blank"] ** 2 / bs["n_blank"] if bs["n_blank"] >= MIN_BLANKS else np.nan)
            )
        ),
        r2=1 - float(res @ res) / ss_tot if ss_tot > 0 else nan,
        s_yx=s_yx,
        k_lod=k_lod,
        lod_nM=k_lod * bs["s_blank"] / m if m > 0 else nan,
        loq_nM=10 * bs["s_blank"] / m if m > 0 else nan,
    )
    return out


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Welch's t statistic and two-sided p-value of mean(a) ≠ mean(b)."""
    from scipy import stats

    if a.size < 2 or b.size < 2:
        return float("nan"), float("nan")
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def level_table(df: pd.DataFrame, channel: str) -> pd.DataFrame:
    """Per level: frames, mean and SD of the net signal, and Welch's test against the blank."""
    bs = blank_stats(df, channel)
    blanks = df[(df.role == "blank") & (df.channel == channel)].mean_dn.to_numpy(float)
    rows = []
    s = df[(df.role == "standard") & (df.channel == channel) & df.conc_nM.notna()]
    for c, g in s.groupby("conc_nM"):
        v = g.mean_dn.to_numpy(float)
        t, p = welch(v, blanks)
        rows.append(
            {
                "conc_nM": c,
                "n": v.size,
                "net_mean_dn": float(v.mean() - bs["blank_mean"])
                if bs["n_blank"]
                else float(v.mean()),
                "sd_dn": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
                "tally_0_pct": 100 * float(g.tally_0.mean()),
                "welch_t": t,
                "p_vs_blank": p,
                "clipped_pct": float(g.clipped_pct.max()),
            }
        )
    return pd.DataFrame(rows)


def predict(df: pd.DataFrame, f: dict) -> pd.DataFrame:
    """Concentration of 'unknown' frames from the line (nM), per frame."""
    u = df[(df.role == "unknown") & (df.channel == f["channel"])].copy()
    if u.empty or not (np.isfinite(f.get("slope", np.nan)) and f["slope"] > 0):
        return u.assign(conc_pred_nM=np.nan)
    base = f["blank_mean"] if np.isfinite(f["blank_mean"]) else 0.0
    u["conc_pred_nM"] = (u.mean_dn - base - f["intercept"]) / f["slope"]
    return u


def sweep_fits(
    sweep: pd.DataFrame, channel: str, c_max: float | None, k_lod: float = 3.0
) -> pd.DataFrame:
    """Slope, s_blank and LOD for every disc radius of an engine.radial_sweep table."""
    rows = []
    for rad, g in sweep[sweep.channel == channel].groupby("radius"):
        f = fit(g, channel, c_max=c_max, k_lod=k_lod)
        rows.append({"radius": rad, "slope": f["slope"], "s_blank": f["s_blank"],
                     "lod_nM": f["lod_nM"], "r2": f["r2"]})  # fmt: skip
    return pd.DataFrame(rows)


def default_c_max(concs: list[float], jump: float = 10.0) -> float:
    """Highest level before a jump of more than `jump`× between consecutive levels.

    A series often ends with one or two standards of another scale (75 and 300 µM after a
    nanomolar calibration); starting the fit range below them keeps them from deciding the
    line and the axes. The user can always move the limit.
    """
    c = sorted(x for x in concs if x > 0)
    if not c:
        return max(concs) if concs else float("nan")
    for lo, hi in pairwise(c):
        if hi / lo > jump:
            return lo
    return c[-1]


def recommend_radius(sw: pd.DataFrame, keep: float = 0.95, smooth: int = 5) -> dict:
    """Largest disc radius whose slope is still within (1 − keep) of its maximum.

    Inside the emitting area the slope (net DN per nM, a mean over the disc) stays roughly
    constant; once the disc takes in area that does not emit, every new cell dilutes it and the
    slope falls. The edge of that plateau is set by where the electrode emits, not by the noise
    of the blanks, so it does not inherit the optimism of picking the radius with the lowest LOD.
    sw: one channel of calibration.sweep_fits (columns radius, slope, lod_nM).
    """
    d = sw.dropna(subset=["slope"]).sort_values("radius").reset_index(drop=True)
    if len(d) < smooth:
        return {"radius": float("nan"), "reason": "too few radii in the scan"}
    sm = d.slope.rolling(smooth, center=True, min_periods=1).median()
    top = float(sm.max())
    if not top > 0:
        return {"radius": float("nan"), "reason": "no positive slope"}
    ok = sm >= keep * top
    last = int(np.nonzero(ok.to_numpy())[0].max())
    row = d.iloc[last]
    edge = last < len(d) - 1  # False: the slope never fell, so the scan did not reach the edge
    return {
        "radius": float(row.radius),
        "slope": float(row.slope),
        "lod_nM": float(row.lod_nM),
        "slope_max": top,
        "edge_found": bool(edge),
        "reason": "slope within 5 % of its maximum" if edge else
                  "the slope had not fallen by the end of the scan: scan a larger radius",
    }  # fmt: skip
