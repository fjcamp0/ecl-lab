"""
app.py — ecl-lab Streamlit interface.

ECL calibration from phone RAW images, end to end: load a series of DNG frames (a local
folder, a zip that keeps the folders, or loose files), check them, choose the region where the
electrode emits, read every frame as DN above black per Bayer site, and fit net signal against
concentration with detection limits from the blanks.

Run:  streamlit run app.py
"""

from __future__ import annotations

import io
import shutil
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

from ecllab import PAPER, PAPER_DOI, __version__, calibration, engine, figures, rawio, regions

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
LOGOS = [ASSETS / "bcmaterials_logo_short.png", ASSETS / "med_group_logo.png"]
st.set_page_config(page_title="ecl-lab", page_icon=str(ASSETS / "bcmaterials_symbol.png"),
                   layout="wide")  # fmt: skip
st.markdown(
    "<style>[data-testid='stMarkdownContainer'] p, [data-testid='stMarkdownContainer'] li,"
    "[data-testid='stCaptionContainer'] {max-width: 72ch;}</style>",
    unsafe_allow_html=True,
)

BLUE, ORANGE, GREY = "#0D52A0", "#FABA63", "#747373"
CH_COLOURS = {
    "R": "#C0281E",
    "G": "#2E8540",
    "B": "#2A5AA8",
}  # channel colours of the author's figures
TALLY_COLOURS = ["#2E2E2E", "#747373", "#C4C4C4", "#7FCFF0", "#009CDE"]


# ─── State ────────────────────────────────────────────────────────────────────


def _init() -> None:
    ss = st.session_state
    if "tmp" not in ss:  # only once per session; setdefault would make a folder every rerun
        ss.tmp = Path(tempfile.mkdtemp(prefix="ecl-lab_"))
    ss.setdefault("gen", 0)  # data-set generation: keys widgets and caches to one data set
    ss.setdefault("meta", None)
    ss.setdefault("root", None)
    ss.setdefault("region", None)
    ss.setdefault("region_note", "")
    ss.setdefault("sig", None)
    ss.setdefault("sig_key", None)


def _reset() -> None:
    shutil.rmtree(st.session_state.tmp, ignore_errors=True)
    for k in list(st.session_state.keys()):
        del st.session_state[k]


_init()
ss = st.session_state
# Figures drawn in this run, for the export: rebuilt on every rerun, so never stale.
ss.figs = {}


def _keep(name: str, fig) -> None:
    """Remember a figure (Altair chart or PIL image) for the export zip."""
    ss.figs[name] = fig


with st.sidebar:
    # Both logos at one optical height, as in image-lab; BCMaterials short so it reads.
    lg = st.columns([1.25, 1], vertical_alignment="center")
    lg[0].image(str(LOGOS[0]), width="stretch")
    lg[1].image(str(LOGOS[1]), width="stretch")
    st.markdown(f"**ecl-lab** {__version__}")
    st.caption(
        "ECL calibration from phone RAW images. Everything runs on this computer; uploaded "
        "files go to a temporary folder that **Start over** deletes."
    )
    st.caption(f"If you use ecl-lab, please cite: {PAPER} https://doi.org/{PAPER_DOI}")
    st.caption("Designed by F. Javier del Campo, programmed using Claude Code.")
    if st.button("Start over"):
        _reset()
        st.rerun()

st.title("ecl-lab")
tabs = st.tabs(["1 Files", "2 Map", "3 Region", "4 Signals", "5 Calibration", "6 Export", "Manual"])

# The manual is filled first: a tab that stops early (no data yet) must not hide it.
# ─── Manual ───────────────────────────────────────────────────────────────────

with tabs[6]:
    manual = HERE / "MANUAL.md"
    st.markdown(manual.read_text(encoding="utf-8") if manual.exists() else "Manual not found.")


def _load(paths: list[Path], root: Path) -> None:
    """Scan a new data set and forget everything tied to the previous one."""
    ss.root, ss.sig, ss.region, ss.sweep, ss.fits = root, None, None, None, None
    ss.gen += 1
    with st.spinner("Reading the files…"):
        ss.meta = engine.scan(paths, root=root)


MAX_ZIP_BYTES = (
    20 * 2**30
)  # 20 GB uncompressed: a large series, far from filling a disk by accident


def _extract_raw(data: bytes, dest: Path) -> list[str]:
    """Extract only the RAW members of a zip, inside dest, within a size limit; return problems."""
    problems = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = [m for m in z.infolist() if not m.is_dir() and rawio.is_raw(Path(m.filename))]
        if sum(m.file_size for m in members) > MAX_ZIP_BYTES:
            return [
                "the zip would unpack to more than 20 GB; unpack it yourself and read the folder"
            ]
        root = dest.resolve()
        for m in members:
            target = (dest / m.filename).resolve()
            if root not in target.parents:
                problems.append(f"skipped {m.filename}: outside the upload folder")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(m))
    return problems


# ─── 1 Files ──────────────────────────────────────────────────────────────────

with tabs[0]:
    st.markdown(
        "Load one series: the blanks, the standards and any unknowns, all taken with the same "
        "exposure. Concentrations are guessed from the file **and folder** names "
        "(`049nm_IMG….dng`, a folder `0.0488uM`), so a local folder or a zip keeps more "
        "information than loose files."
    )
    c1, c2 = st.columns(2)
    with c1:
        folder = st.text_input("Local folder (read in place, nothing is copied)")
        if st.button("Read folder", disabled=not folder):
            p = Path(folder.strip().strip('"'))
            if not p.is_dir():
                st.error(f"Not a folder: {p}")
            else:
                _load(engine.list_raw(p), p)
    with c2:
        up = st.file_uploader("…or upload DNG files or one zip", accept_multiple_files=True,
                              type=["dng", "zip"])  # fmt: skip
        if up and st.button("Read uploads"):
            dest = ss.tmp / "upload"
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            for f in up:
                name = Path(f.name.replace("\\", "/")).name  # never a path from the browser
                if not name or name in (".", ".."):
                    st.warning(f"Skipped an upload with no usable name: {f.name!r}")
                elif name.lower().endswith(".zip"):
                    try:
                        for msg in _extract_raw(f.getvalue(), dest):
                            st.warning(f"{name}: {msg}")
                    except (zipfile.BadZipFile, RuntimeError, OSError) as e:
                        st.error(f"{name} could not be unpacked: {e}")
                else:
                    (dest / name).write_bytes(f.getvalue())
            _load(engine.list_raw(dest), dest)

    if ss.meta is not None and not ss.meta.empty:
        meta = ss.meta
        st.subheader(f"{len(meta)} files")
        st.caption(
            "Check every role and concentration (nM) before going on: they are guesses. Role "
            "**exclude** leaves a frame out; pixel-identical copies are excluded already."
        )
        show = ["rel", "role", "conc_nM", "guessed_from", "encoding", "grid", "iso", "exposure_s",
                "duplicate_of", "error"]  # fmt: skip
        edited = st.data_editor(
            meta[[c for c in show if c in meta]],
            column_config={
                "role": st.column_config.SelectboxColumn("role", options=list(engine.ROLES)),
                "conc_nM": st.column_config.NumberColumn("conc (nM)", format="%.4g"),
            },
            disabled=[c for c in show if c not in ("role", "conc_nM")],
            hide_index=True,
            width="stretch",
            key=f"files_editor_{ss.gen}",
        )
        if not edited[["role", "conc_nM"]].equals(meta[["role", "conc_nM"]]):
            meta[["role", "conc_nM"]] = edited[["role", "conc_nM"]].to_numpy()
            ss.meta, ss.sig = meta, None
        for w in engine.checks(ss.meta):
            st.warning(w)
    elif ss.meta is not None:
        st.error("No RAW files found there.")


# ─── 2 Region ─────────────────────────────────────────────────────────────────


def _overlay(img: np.ndarray, region: regions.Region) -> Image.Image:
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    if region.kind == "rectangle":
        x0, y0 = region.cx - region.w / 2, region.cy - region.h / 2
        d.rectangle([x0, y0, x0 + region.w, y0 + region.h], outline=ORANGE, width=3)
    else:
        for r in (region.r, region.r_in if region.kind == "annulus" else 0):
            if r > 0:
                d.ellipse([region.cx - r, region.cy - r, region.cx + r, region.cy + r],
                          outline=ORANGE, width=3)  # fmt: skip
    return im


# ─── 2 Map ────────────────────────────────────────────────────────────────────


def _map_image(
    m: np.ndarray, block: int, region: regions.Region, lo: float, hi: float
) -> Image.Image:
    """A block map in colour, enlarged to the cell grid, with the region drawn on it."""
    rgb = engine.colour_map(m, lo, hi)
    im = Image.fromarray(rgb).resize((m.shape[1] * block, m.shape[0] * block), Image.NEAREST)
    return _overlay(np.asarray(im), region)


def _colour_bar(lo: float, hi: float) -> Image.Image:
    bar = engine.colour_map(np.tile(np.linspace(lo, hi, 256), (12, 1)), lo, hi)
    return Image.fromarray(bar)


def _circle(im: Image.Image, cx: float, cy: float, r: float, colour: str, dash: bool = False):
    """Draw a circle (dashed: the suggestion) on a preview at cell scale."""
    d = ImageDraw.Draw(im)
    if not dash:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=3)
        return im
    for a0 in range(0, 360, 12):
        d.arc([cx - r, cy - r, cx + r, cy + r], a0, a0 + 7, fill=colour, width=3)
    return im


with tabs[1]:
    if ss.meta is None or ss.meta.empty:
        st.info("Load files first.")
    elif engine.eligible(ss.meta).empty:
        st.warning("Every frame is excluded or unreadable.")
    else:
        ok = engine.eligible(ss.meta)
        st.markdown(
            "**Look at the electrode first.** The map shows where it emits, block by block, and "
            "suggests the circle whose mean has the best signal-to-noise ratio. Make the map from "
            "a bright frame that is **not** in the calibration (a high standard beyond the linear "
            "range): then the region is set by the electrode, not chosen on the data it calibrates."
        )
        stds = ok[ok.role == "standard"].conc_nM.dropna()
        cmax_def = (ss.params or {}).get("c_max_nM") if ss.get("params") else None
        cmax_def = cmax_def or calibration.default_c_max(sorted(stds.unique()))
        outside = ok[(ok.role == "standard") & (ok.conc_nM > cmax_def)].sort_values("conc_nM")
        sources = {f"frame::{r.path}": f"{r.rel} ({r.conc_nM:g} nM, outside the fit): independent"
                   for r in outside.itertuples()}  # fmt: skip
        sources["slope"] = (f"calibration slope, standards up to {cmax_def:g} nM: the same frames "
                            "as the fit, so the region is optimistic")  # fmt: skip
        c1, c2, c3 = st.columns([3, 1, 1])
        src = c1.selectbox(
            "Map from", list(sources), format_func=sources.get, key=f"map_src_{ss.gen}"
        )
        mch = c2.radio("Channel", ["R", "G", "B"], key="map_ch")
        block = c3.select_slider("Block (cells)", options=[4, 8, 16, 32], value=8,
                                 help="Larger blocks: less noise, less detail.")  # fmt: skip
        key = (
            ss.gen,
            src,
            mch,
            block,
            cmax_def,
            tuple(ss.meta.role),
            tuple(ss.meta.conc_nM.fillna(-1)),
        )
        if st.button("Compute the map", type="primary"):
            with st.spinner("Reading frames…"):
                try:
                    if src == "slope":
                        A = engine.activity_map(ss.meta, mch, cmax_def, block=block)
                        m, unit = A["slope"], "DN per nM"
                    else:
                        m, unit = engine.frame_map(ss.meta, src.split("::", 1)[1], mch, block), "DN"
                    ss.amap = {"m": m, "unit": unit, "block": block, "label": sources[src]}
                    ss.amap_key = key
                except ValueError as e:
                    st.error(str(e))
                    ss.amap = None
        if ss.get("amap") is not None and ss.get("amap_key") != key:
            st.info("The source, channel, block size or file table changed: compute the map again.")
        elif ss.get("amap") is not None:
            A = ss.amap
            m, blk = A["m"], A["block"]
            noise, nm = None, None
            try:
                sug0 = engine.suggest_circle(m, blk)  # centre, and an outer limit for the blanks
                nm = engine.blank_noise_model(
                    ss.meta, mch, sug0["cx"], sug0["cy"], min(3 * sug0["r"], max(m.shape) * blk / 2)
                )
                noise = (nm["a"], nm["b"]) if nm else None
                sug = engine.suggest_circle(m, blk, noise) if noise else sug0
            except ValueError as e:
                sug = None
                st.warning(str(e))
            lo, hi = float(np.nanpercentile(m, 2)), float(np.nanpercentile(m, 98))
            im = Image.fromarray(engine.colour_map(m, lo, hi)).resize(
                (m.shape[1] * blk, m.shape[0] * blk), Image.NEAREST)  # fmt: skip
            reg = ss.region
            if reg is not None and reg.kind != "rectangle":
                im = _circle(im, reg.cx, reg.cy, reg.r, ORANGE)
            if sug:
                im = _circle(im, sug["cx"], sug["cy"], sug["r"], "#7FCFF0", dash=True)
            c1, c2 = st.columns([3, 2])
            with c1:
                st.image(im, width="stretch")
                _keep("map", im)
                st.image(_colour_bar(lo, hi), width="stretch")
                st.caption(f"{A['label']}. Colour: {lo:.3g} → {hi:.3g} {A['unit']} (2nd–98th "
                           "percentile). Orange: the current region. Light blue, dashed: the "
                           "suggested circle.")  # fmt: skip
            with c2:
                if sug:
                    st.markdown(
                        f"**Suggested circle:** centre ({sug['cx']:.0f}, {sug['cy']:.0f}), radius "
                        f"**{sug['r']:.0f} cells**."
                    )
                    curve = sug["curve"].dropna()
                    cur_snr = None
                    if reg is not None and reg.kind != "rectangle":
                        cur_snr = float(
                            engine.disc_snr(m, blk, reg.cx, reg.cy, np.array([reg.r]), noise)[0]
                        )
                    norm = sug["snr"]
                    curve = curve.assign(rel=curve.snr / norm)
                    ch_ = (
                        alt.Chart(curve)
                        .mark_line(color=BLUE)
                        .encode(
                            x=alt.X("radius:Q", title="radius (cells)"),
                            y=alt.Y("rel:Q", title="S/N relative to the best"),
                        )
                    )
                    ch_ = ch_ + alt.Chart(pd.DataFrame({"r": [sug["r"]]})).mark_rule(
                        color="#7FCFF0", strokeDash=[6, 4], size=2).encode(x="r:Q")  # fmt: skip
                    st.altair_chart(ch_.properties(height=200), width="stretch")
                    _keep("map_snr_vs_radius", ch_.properties(height=200))
                    if cur_snr is not None and norm > 0:
                        st.caption(f"The current region reaches {100 * cur_snr / norm:.0f} % of the "
                                   "suggested circle's S/N (on this map).")  # fmt: skip
                    if nm:
                        common = nm["a"] / (nm["a"] + nm["b"] / (np.pi * sug["r"] ** 2))
                        st.caption(
                            f"Noise from the {nm['n_blanks']} blank frames: variance of a disc's "
                            "mean = a + b/N, fitted over all radii. At the suggested radius "
                            f"{100 * common:.0f} % of it is common to the whole frame and does not "
                            "average away with area, which is why a larger disc does not always "
                            "help. A flat top means the exact radius matters little."
                        )
                    else:
                        st.caption(
                            "Fewer than two blank frames: the noise is assumed independent from "
                            "cell to cell (S/N ∝ Σ signal / √N), which favours large discs. Add "
                            "blanks for a suggestion that knows how the noise really behaves."
                        )
                    if st.button("Use this circle as the region"):
                        ss.region = regions.Region("circle", sug["cx"], sug["cy"], r=sug["r"])
                        ss.region_note = f"suggested from the map ({A['label']})"
                        ss.sig, ss.sweep = None, None
                        st.rerun()
            prof = engine.radial_profile(m, sug["cx"] if sug else m.shape[1] * blk / 2,
                                         sug["cy"] if sug else m.shape[0] * blk / 2, blk)  # fmt: skip
            if not prof.empty:
                pc = alt.Chart(prof).mark_line(point=True, color=CH_COLOURS[mch]).encode(
                    x=alt.X("radius:Q", title="distance from the suggested centre (cells)"),
                    y=alt.Y("value:Q", title=f"median ({A['unit']})"),
                    tooltip=["radius", alt.Tooltip("value:Q", format=".3g"), "blocks"],
                )  # fmt: skip
                st.altair_chart(pc.properties(height=220), width="stretch")
                _keep("map_radial_profile", pc.properties(height=220))
                st.caption("Radial profile of the map. A profile that rises towards the edge means "
                           "the rim of the electrode responds more than its centre.")  # fmt: skip


with tabs[2]:
    if ss.meta is None or ss.meta.empty:
        st.info("Load files first.")
    else:
        ok = engine.eligible(ss.meta)
        if ok.empty:
            st.warning("Every frame is excluded or unreadable: nothing to draw a region on.")
            st.stop()
        labels = {
            r.path: f"{r.file} ({r.role}{'' if pd.isna(r.conc_nM) else f', {r.conc_nM:g} nM'})"
            for r in ok.itertuples()
        }
        default = engine.brightest(ss.meta)
        paths = list(labels)
        ref_path = st.selectbox(
            "Frame to draw the region on",
            paths,
            index=paths.index(default) if default in paths else 0,
            format_func=labels.get,
            help="The brightest frame is the default. Better still, a frame that is not in the "
            "fit (a high standard beyond the linear range, or a photo of the electrode under "
            "light): then the region is set by the electrode, not by the data it calibrates.",
        )
        ref_row = ok[ok.path == ref_path].iloc[0]
        ss.grid = ref_row.grid  # frames of this size are measured; others are listed as skipped
        frame = rawio.read_frame(ref_path, quantum=ref_row.quantum)
        h, w = regions.viewer_shape(frame)
        if (
            ss.region is None
            or ss.get("region_ref") != ref_path
            and ss.region_note.startswith("suggested")
        ):
            ss.region, info = regions.suggest_region(frame)
            ss.region_note = (
                "suggested on the chosen frame"
                if info["found"]
                else "default (nothing bright enough to suggest from)"
            )
            ss.sig = None
        ss.region_ref = ref_path
        st.markdown(
            "The region is drawn in cells of the 2 × 2 Bayer grid (one R, two G, one B photosite "
            "each) and the same region is read on every frame. **Click the image** to move its "
            f"centre. Current: {ss.region_note}."
        )
        c1, c2 = st.columns([2, 1])
        with c2:
            r = ss.region
            kind = st.radio(
                "Shape",
                ["circle", "rectangle", "annulus"],
                index=["circle", "rectangle", "annulus"].index(r.kind),
            )
            cx = st.slider("Centre, x (cells)", 0.0, float(w), float(r.cx), 1.0)
            cy = st.slider("Centre, y (cells)", 0.0, float(h), float(r.cy), 1.0)
            if kind == "rectangle":
                rw = st.slider("Width", 2.0, float(w), float(r.w or 2 * r.r or w / 3), 1.0)
                rh = st.slider("Height", 2.0, float(h), float(r.h or 2 * r.r or h / 3), 1.0)
                new = regions.Region("rectangle", cx, cy, w=rw, h=rh)
            else:
                rr = st.slider("Radius", 2.0, float(max(h, w) / 2), float(r.r or w / 6), 1.0)
                ri = (
                    st.slider("Inner radius", 0.0, rr - 1, float(min(r.r_in, rr - 1)), 1.0)
                    if kind == "annulus"
                    else 0.0
                )
                new = regions.Region(kind, cx, cy, r=rr, r_in=ri)
            if new != ss.region:
                ss.region, ss.region_note, ss.sig = new, "set by hand", None
            if st.button("Suggest again"):
                ss.region, info = regions.suggest_region(frame)
                ss.region_note, ss.sig = "suggested on the chosen frame", None
                st.rerun()
            n = int(ss.region.mask((h, w)).sum())
            st.caption(f"{n:,} cells = {4 * n:,} photosites.")
            st.caption(
                "To check that the result does not hang on where the edge is drawn, scan the "
                "radius in the Calibration tab."
            )
        with c1:
            gain = st.slider("Preview brightness (display only)", 0.5, 20.0, 1.0, 0.5)
            img = rawio.preview(frame)
            img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            shown = _overlay(img, ss.region)
            _keep("region", shown)
            click = streamlit_image_coordinates(shown, width=min(900, shown.width), key="roi_click")
            if click and click != ss.get("last_click"):
                ss.last_click = click
                f = shown.width / click["width"]
                ss.region = replace(ss.region, cx=click["x"] * f, cy=click["y"] * f)
                ss.region_note, ss.sig = "centre placed by click", None
                st.rerun()


# ─── 3 Signals ────────────────────────────────────────────────────────────────

with tabs[3]:
    if ss.meta is None or ss.region is None:
        st.info("Load files and set the region first.")
    else:
        key = (ss.gen, ss.get("grid"), ss.region, tuple(ss.meta.role),
               tuple(ss.meta.conc_nM.fillna(-1)))  # fmt: skip
        if ss.sig is None or ss.sig_key != key:
            bar = st.progress(0.0, "Reading frames…")
            ss.sig = engine.measure(
                ss.meta,
                ss.region,
                grid=ss.get("grid"),
                progress=lambda f, name: bar.progress(f, f"Read {name}"),
            )
            ss.sig_key = key
            bar.empty()
        sig = ss.sig
        skipped = engine.skipped_frames(ss.meta, ss.get("grid")) if ss.get("grid") else []
        if skipped:
            st.warning(f"{len(skipped)} frame(s) of another size were not measured: "
                       + ", ".join(skipped))  # fmt: skip
        if sig.empty:
            st.info("No frame to measure.")
            st.stop()
        ch = st.radio("Channel", ["R", "G", "B"], horizontal=True, key="sig_ch")
        s = sig[sig.channel == ch].copy()
        s["label"] = s.apply(lambda r: f"{r.conc_nM:g} nM · {r.file}" if pd.notna(r.conc_nM)
                             else f"{r.role} · {r.file}", axis=1)  # fmt: skip
        s = s.sort_values(["conc_nM", "file"], na_position="first")
        st.markdown(
            "**Mean DN above black** in the region. At low intensity the photosites read 0, 1, "
            "2 … DN: the bars show which share of them sits in each bin. A frame that is mostly "
            "zeros is at the floor of the sensor, and its mean is quantised rather than noisy."
        )
        tally = s.melt(id_vars=["label"], value_vars=[f"tally_{b}" for b in ("0", "1", "2", "3", "4+")],
                       var_name="bin", value_name="share")  # fmt: skip
        tally["bin"] = tally.bin.str.replace("tally_", "") + " DN"
        order = list(s.label)
        chart = (
            alt.Chart(tally)
            .mark_bar()
            .encode(
                y=alt.Y("label:N", sort=order, title=None),
                x=alt.X(
                    "share:Q",
                    stack="normalize",
                    title="share of photosites",
                    axis=alt.Axis(format="%"),
                ),
                color=alt.Color("bin:N", scale=alt.Scale(range=TALLY_COLOURS), title="reads"),
                order=alt.Order("bin:N"),
                tooltip=["label", "bin", alt.Tooltip("share:Q", format=".1%")],
            )
            .properties(height=max(200, 18 * len(order)))
        )
        st.altair_chart(chart, width="stretch")
        _keep(f"signals_tally_{ch}", chart)
        st.dataframe(s[["file", "role", "conc_nM", "mean_dn", "sd_dn", "median_dn", "n_px",
                        "tally_0", "clipped_pct"]], hide_index=True, width="stretch")  # fmt: skip
        if (sig.clipped_pct > 0.1).any():
            st.warning(
                "Some frames have saturated photosites in the region: those levels will "
                "bend the calibration. Shorten the exposure or leave them out of the fit."
            )


# ─── 4 Calibration ────────────────────────────────────────────────────────────

with tabs[4]:
    if ss.sig is None:
        st.info("Open the Signals tab first, so the frames are read.")
    else:
        sig = ss.sig
        concs = sorted(sig[(sig.role == "standard")].conc_nM.dropna().unique())
        c1, c2, c3 = st.columns(3)
        chans = c1.multiselect("Channels", ["R", "G", "B"], default=["R"])
        c_max = (
            c2.select_slider(
                "Fit up to (nM)",
                options=concs,
                value=calibration.default_c_max(concs),
                key=f"cmax_{ss.gen}",
                help="Starts at the last level before a jump of more than 10× in concentration.",
            )
            if concs
            else None
        )
        k = c3.radio(
            "LOD factor k",
            [3.0, 3.3],
            horizontal=True,
            help="LOD = k·s_blank/slope. 3 as in the ECLiCare paper; 3.3 per IUPAC.",
        )
        fits, levels = [], {}
        pts = []
        for ch in chans:
            f = calibration.fit(sig, ch, c_max=c_max, k_lod=k)
            fits.append(f)
            levels[ch] = calibration.level_table(sig, ch)
            s = sig[(sig.channel == ch) & sig.role.isin(["standard", "blank"])].copy()
            s["net_dn"] = s.mean_dn - (f["blank_mean"] if np.isfinite(f["blank_mean"]) else 0)
            s["in_fit"] = (s.role == "standard") & (s.conc_nM <= (c_max or np.inf))
            pts.append(s)
        # Always replace the stored fits, so Export never offers results for an old selection.
        ss.fits = fits or None
        ss.levels = levels
        ss.params = {"c_max_nM": c_max, "k_lod": k, "channels": chans}
        if not fits:
            st.info("Choose at least one channel.")
        if fits:
            P = pd.concat(pts)
            P["conc_nM"] = P.conc_nM.fillna(0)
            above = P.conc_nM > (c_max if c_max is not None else np.inf)
            show_above = st.checkbox(
                f"Show the standards above the fit range ({int(above.sum())} points)",
                value=False,
                disabled=not above.any(),
            )
            # The axes follow what is shown: by default the fit range, so a 300 µM standard
            # does not squash the nanomolar calibration into the corner.
            V = P if show_above else P[~above]
            lines = []
            x_top = float(V.conc_nM.max()) if not V.empty else 1.0
            for f in fits:
                if np.isfinite(f["slope"]):
                    xs = np.array([0.0, c_max if c_max is not None else x_top])
                    lines.append(pd.DataFrame({"conc_nM": xs, "net_dn": f["slope"] * xs + f["intercept"],
                                               "channel": f["channel"]}))  # fmt: skip
            L = (
                pd.concat(lines)
                if lines
                else pd.DataFrame(columns=["conc_nM", "net_dn", "channel"])
            )
            # Level means ± frame-to-frame SD: the scatter the fit and the LOD are built on.
            G = V.groupby(["channel", "conc_nM", "in_fit"], as_index=False).net_dn.agg(
                mean="mean", sd="std", n="count"
            )
            G["lo"] = G["mean"] - G.sd.fillna(0)
            G["hi"] = G["mean"] + G.sd.fillna(0)
            ys = pd.concat([V.net_dn, L.net_dn, G.lo, G.hi]).astype(float)
            pad = 0.05 * float(ys.max() - ys.min()) if len(ys) else 1.0
            xdom = [0.0, 1.03 * x_top]
            ydom = [float(min(ys.min(), 0.0)) - pad, float(ys.max()) + pad] if len(ys) else [0, 1]
            colour = alt.Color(
                "channel:N",
                scale=alt.Scale(domain=list(CH_COLOURS), range=list(CH_COLOURS.values())),
            )
            xenc = alt.X("conc_nM:Q", title="concentration (nM)",
                         scale=alt.Scale(domain=xdom, nice=False))  # fmt: skip
            yenc = alt.Y("net_dn:Q", title="net signal (DN above blank)",
                         scale=alt.Scale(domain=ydom, nice=False))  # fmt: skip
            fit_opacity = alt.condition("datum.in_fit", alt.value(1), alt.value(0.35))
            frames = alt.Chart(V).mark_point(size=18, clip=True, opacity=0.45).encode(
                x=xenc, y=yenc, color=colour,
                tooltip=["file", "channel", "conc_nM", alt.Tooltip("net_dn:Q", format=".4f")],
            )  # fmt: skip
            bars = alt.Chart(G[G.n > 1]).mark_rule(clip=True, strokeWidth=1.5).encode(
                x="conc_nM:Q", y=alt.Y("lo:Q", scale=alt.Scale(domain=ydom, nice=False)),
                y2="hi:Q", color=colour, opacity=fit_opacity,
            )  # fmt: skip
            means = alt.Chart(G).mark_point(filled=True, size=60, clip=True).encode(
                x="conc_nM:Q", y=alt.Y("mean:Q", scale=alt.Scale(domain=ydom, nice=False)),
                color=colour, opacity=fit_opacity,
                tooltip=["channel", "conc_nM", "n", alt.Tooltip("mean:Q", format=".4f"),
                         alt.Tooltip("sd:Q", format=".4f", title="SD")],
            )  # fmt: skip
            chart = frames + bars + means
            if lines:
                chart = chart + alt.Chart(L).mark_line(strokeDash=[4, 3], clip=True).encode(
                    x=xenc, y=yenc, color=alt.Color(
                        "channel:N", legend=None,
                        scale=alt.Scale(domain=list(CH_COLOURS), range=list(CH_COLOURS.values())),
                    ),
                )  # fmt: skip
            st.altair_chart(chart.properties(height=380), width="stretch")
            _keep("calibration", chart.properties(height=380, width=560))
            F = pd.DataFrame(fits)
            st.dataframe(F[["channel", "n_points", "n_levels", "n_blank", "slope", "se_slope",
                            "intercept", "r2", "s_blank", "lod_nM", "loq_nM"]].style.format(
                {"slope": "{:.3g}", "se_slope": "{:.2g}", "intercept": "{:.3g}", "r2": "{:.4f}",
                 "s_blank": "{:.3g}", "lod_nM": "{:.3g}", "loq_nM": "{:.3g}"}),
                hide_index=True, width="stretch")  # fmt: skip
            st.caption(
                "Large points: level means, with bars of ± 1 SD between frames (none where a level "
                "has one frame); small points: the frames. Faded: outside the fit range. "
                "Fitted to the individual frames of the standards up to the chosen concentration. "
                "s_blank is the frame-to-frame SD of the blanks' mean DN. The pixel SD inside one "
                "frame is a different quantity and cannot stand in for it."
            )
            for ch, t in levels.items():
                with st.expander(f"Levels against the blank, {ch}"):
                    st.dataframe(t.style.format({"net_mean_dn": "{:.4f}", "sd_dn": "{:.3g}",
                                                 "p_vs_blank": "{:.2g}", "welch_t": "{:.2f}",
                                                 "tally_0_pct": "{:.0f}"}),
                                 hide_index=True, width="stretch")  # fmt: skip
                    st.caption(
                        "Welch's t-test of each level's frame means against the blank "
                        "frames: p < 0.05 means the level can be told from the blank."
                    )
            unk = pd.concat([calibration.predict(sig, f) for f in fits])
            if not unk.empty:
                st.subheader("Unknowns")
                st.dataframe(unk[["file", "channel", "mean_dn", "conc_pred_nM"]],
                             hide_index=True, width="stretch")  # fmt: skip
            with st.expander("Does the result depend on the size of the region?"):
                st.markdown(
                    "Discs of growing radius about the region's centre, all frames read once. "
                    "A trustworthy region sits on a plateau of the slope and of the LOD. Do "
                    "not pick the radius with the lowest LOD: chosen on the same frames, that "
                    "minimum is optimistic. Pick the plateau, or the electrode's own size."
                )
                if st.button("Scan the radius"):
                    reg = ss.region
                    r_max = 1.5 * (reg.r if reg.kind != "rectangle" else max(reg.w, reg.h) / 2)
                    bar = st.progress(0.0, "Reading frames…")
                    ss.sweep_key = ss.sig_key
                    ss.sweep = engine.radial_sweep(
                        ss.meta,
                        reg.cx,
                        reg.cy,
                        r_max,
                        step=max(1.0, r_max / 60),
                        grid=ss.get("grid"),
                        progress=lambda fr, name: bar.progress(fr, f"Read {name}"),
                    )
                    bar.empty()
                if ss.get("sweep") is not None and ss.get("sweep_key") != ss.sig_key:
                    ss.sweep = None  # region, roles or concentrations changed since the scan
                    st.info("The region or the file table changed: scan again.")
                if ss.get("sweep") is not None:
                    SW = pd.concat(
                        [
                            calibration.sweep_fits(ss.sweep, ch, c_max, k).assign(channel=ch)
                            for ch in chans
                        ]
                    )
                    cur = ss.region.r if ss.region.kind != "rectangle" else None
                    main = chans[0]
                    rec = calibration.recommend_radius(SW[SW.channel == main])
                    col = alt.Color(
                        "channel:N",
                        scale=alt.Scale(domain=list(CH_COLOURS), range=list(CH_COLOURS.values())),
                    )
                    marks = []
                    if cur:
                        marks.append({"r": cur, "which": "current"})
                    if np.isfinite(rec["radius"]):
                        marks.append({"r": rec["radius"], "which": "recommended"})
                    M = pd.DataFrame(marks)
                    for y, title in (("lod_nM:Q", "LOD (nM)"), ("slope:Q", "slope (DN per nM)")):
                        ch_ = (
                            alt.Chart(SW)
                            .mark_line(point=True)
                            .encode(
                                x=alt.X("radius:Q", title="disc radius (cells)"),
                                y=alt.Y(y, title=title),
                                color=col,
                            )
                        )
                        if not M.empty:
                            ch_ = ch_ + alt.Chart(M).mark_rule(size=2).encode(
                                x="r:Q",
                                strokeDash=alt.StrokeDash(
                                    "which:N",
                                    scale=alt.Scale(domain=["current", "recommended"],
                                                    range=[[1, 0], [6, 4]]),
                                    title="radius",
                                ),
                                stroke=alt.Stroke(
                                    "which:N",
                                    scale=alt.Scale(domain=["current", "recommended"],
                                                    range=[ORANGE, BLUE]),
                                    legend=None,
                                ),
                            )  # fmt: skip
                        st.altair_chart(ch_.properties(height=220), width="stretch")
                        _keep(f"radius_scan_{y.split('_')[0].split(':')[0]}",
                              ch_.properties(height=220, width=560))  # fmt: skip

                    def _at(r):
                        g = SW[SW.channel == main]
                        return (
                            g.iloc[(g.radius - r).abs().argsort().iloc[0]]
                            if r and not g.empty
                            else None
                        )

                    rows = []
                    if cur:
                        a_ = _at(cur)
                        rows.append({"radius": "current", "cells": round(cur, 1),
                                     "slope": a_.slope, "LOD (nM)": a_.lod_nM})  # fmt: skip
                    if np.isfinite(rec["radius"]):
                        rows.append({"radius": "recommended", "cells": rec["radius"],
                                     "slope": rec["slope"], "LOD (nM)": rec["lod_nM"]})  # fmt: skip
                    if rows:
                        st.dataframe(
                            pd.DataFrame(rows).style.format(
                                {"cells": "{:.0f}", "slope": "{:.3g}", "LOD (nM)": "{:.3g}"}
                            ),
                            hide_index=True,
                        )
                    st.caption(
                        f"Orange: the current radius. Blue, dashed: the recommended one, for {main}: "
                        f"the largest disc whose slope stays within 5 % of its maximum ({rec['reason']}). "
                        "Beyond it the disc takes in area that does not emit and dilutes the signal. "
                        "The rule follows the slope, set by where the electrode emits, not the LOD, "
                        "which the noise of a few blanks would make jump from one radius to the next."
                    )
                    if (
                        np.isfinite(rec["radius"])
                        and ss.region.kind == "circle"
                        and st.button(f"Use the recommended radius ({rec['radius']:.0f} cells)")
                    ):
                        ss.region = replace(ss.region, r=float(rec["radius"]))
                        ss.region_note, ss.sig, ss.sweep = "recommended radius", None, None
                        st.rerun()


# ─── 6 Export ─────────────────────────────────────────────────────────────────

with tabs[5]:
    if ss.get("fits") is None or ss.sig is None:
        st.info("Calibrate first.")
    else:
        figs = st.checkbox("Include the figures (SVG and PNG)", value=True)
        if st.button("Prepare the results", type="primary"):
            with st.spinner("Rendering the figures…" if figs else "Writing the tables…"):
                out = figures.render(ss.figs) if figs else {}
                if figs and ss.get("amap") is not None:
                    out["figures/map_values.csv"] = (
                        pd.DataFrame(ss.amap["m"]).to_csv(index=False, header=False).encode()
                    )
                ss.export = engine.export_zip(
                    ss.meta, ss.sig, ss.fits, ss.levels, ss.region, ss.params, out
                )
                ss.export_key = (ss.sig_key, tuple(sorted(ss.figs)), figs)
        if ss.get("export") is not None:
            if ss.get("export_key") != (ss.sig_key, tuple(sorted(ss.figs)), figs):
                st.info("Something changed since the zip was prepared: prepare it again.")
            else:
                st.download_button("Download results (zip)", ss.export,
                                   file_name="ecl-lab_results.zip", mime="application/zip")  # fmt: skip
        st.caption(
            "files.csv, signals.csv, calibration.csv, levels_<channel>.csv, run.yaml "
            "(roles, region and fit settings, with a hash of each file's pixels), "
            "provenance.json and, if chosen, figures/: every chart as SVG and PNG (300 dpi), "
            "the map and the region as PNG, and the map's values as CSV. Figures are those of "
            "the tabs as they are now; open a tab (the radius scan, the map) to include it."
        )
