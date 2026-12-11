"""
rawio.py — read a RAW (DNG) frame as digital numbers above black, one plane per Bayer site.

ECL images are dim: the whole signal of a calibration can sit within a few DN of black. So
the frame is never demosaiced, white-balanced or tone-mapped; each photosite is read as the
sensor recorded it, the black level is subtracted, and the four Bayer sites are kept apart.

Phone apps do not all store RAW the same way. Three encodings occur in the ECLiCare data:
  * black 64, white 1023, values as recorded (MotionCam blanks, 25 Nov 2025);
  * black 0, white 65535, every value a multiple of 65535/959 = 68.34 (MotionCam 3.5.5
    rescales its 10-bit data to 16 bits; 12 Nov 2025 calibration);
  * black 64, white 1023, 4000 × 3000 (the ECLiCare app, Feb 2026), with read noise below black.
A rescaled file is detected from its values, not assumed: the quantum q is the step between
the levels that actually occur, and DN = round((raw − black) / q) puts every file on the
sensor's own scale, so frames stored differently can share one calibration.

Inputs:  a DNG (or any RAW rawpy reads).
Outputs: RawFrame (DN planes, quantum, levels, orientation, exposure tags), preview images.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RAW_EXT = {".dng", ".nef", ".cr2", ".cr3", ".arw", ".orf", ".rw2", ".raf", ".pef", ".srw"}
CHANNELS = ("R", "G", "B")  # G is the mean of the two green sites
SITES = ("R", "G1", "G2", "B")


def _read_errors() -> tuple[type[Exception], ...]:
    """Exceptions that mean 'this file cannot be read as RAW', not a bug."""
    import rawpy

    return (rawpy.LibRawError, OSError, ValueError, AttributeError, TypeError)


READ_ERRORS = _read_errors()


@dataclass
class RawFrame:
    """One RAW frame on the sensor's own DN scale, black subtracted."""

    path: Path
    dn: np.ndarray  # (h, w) float32, sensor orientation, DN above black
    sites: dict[str, tuple[int, int]]  # site name → (row, col) offset in the 2 × 2 cell
    black: float  # black level as stored in the file
    white: float  # white level as stored
    quantum: float  # stored units per sensor DN (1 unless the app rescaled)
    flip: int  # rawpy orientation flag: 0 none, 3 180°, 5 90° CCW, 6 90° CW
    pixel_hash: str  # SHA-256 of the raw pixel data: duplicates have the same hash
    tags: dict = field(default_factory=dict)  # ISO, exposure time, model, if readable
    quantum_confident: bool = True  # False: too few levels in this frame to be sure of q

    @property
    def full_scale(self) -> float:
        """Sensor DN at saturation, black subtracted."""
        return (self.white - self.black) / self.quantum

    @property
    def encoding(self) -> str:
        """Short description of how the file stores the data."""
        q = ", rescaled" if self.quantum > 1.0001 else ""
        return f"black {self.black:g}, white {self.white:g}{q}"

    def plane(self, site: str) -> np.ndarray:
        """One Bayer site as a half-resolution plane (sensor orientation)."""
        y, x = self.sites[site]
        return self.dn[y::2, x::2]

    def channel(self, ch: str) -> np.ndarray:
        """R, G or B at half resolution; G averages the two green sites."""
        if ch == "G":
            return 0.5 * (self.plane("G1") + self.plane("G2"))
        return self.plane(ch)


def is_raw(path: Path) -> bool:
    """True for file extensions rawpy reads as RAW."""
    return Path(path).suffix.lower() in RAW_EXT


def site_offsets(pattern: np.ndarray, color_desc: str) -> dict[str, tuple[int, int]]:
    """Map the CFA pattern to site names R, G1, G2, B (G1 the first green in raster order)."""
    names, greens = {}, 0
    for y in range(2):
        for x in range(2):
            c = color_desc[int(pattern[y, x])]
            if c == "G":
                greens += 1
                names[f"G{greens}"] = (y, x)
            elif c in "RB":
                names[c] = (y, x)
    if set(names) != set(SITES):
        raise ValueError(
            f"not an RGGB-type Bayer sensor (pattern {pattern.tolist()}, {color_desc})"
        )
    return names


def quantum_info(values: np.ndarray, black: float, white: float) -> tuple[float, bool]:
    """Stored units per sensor DN, and whether the frame alone is enough evidence for it.

    A native 10–14-bit file has consecutive levels (q = 1). An app that rescales to 16 bits
    leaves gaps of q between them (68, 69, 68, … for 10 bits). Only the lowest levels decide:
    read noise and dim signal usually populate all of them, while the sparse high levels of a
    bright frame have gaps whatever the encoding. q is the slope of the first unbroken run of
    levels against their index, refined on every level, then checked: every level must lie
    within one stored unit of a multiple of q.

    A frame with few distinct levels is ambiguous ([0, 68] could be q = 68 or two native
    levels far apart; [0, 137, 273] could be q = 68 with odd levels empty). Then the answer is
    returned with confident = False, and the caller should take q from the other frames of the
    series stored the same way (engine.scan does). Pass the whole frame, not a subsample.
    """
    u = np.unique(values[values >= black]).astype(np.float64) - black
    u = u[u <= (white - black)]
    if u.size < 3:
        return 1.0, False
    d = np.diff(u[:30])
    step = float(np.median(d))
    if step <= 1.5:
        ones = np.nonzero(d != 1)[0]
        contiguous = int(ones[0]) + 1 if ones.size else d.size + 1
        return 1.0, contiguous >= 5
    gap = np.nonzero(d > 1.5 * step)[0]
    run = u[: gap[0] + 1] if gap.size else u[:30]
    if run.size < 3:
        return 1.0, False
    q = float(np.polyfit(np.arange(run.size, dtype=np.float64), run, 1)[0])
    if not 2**8 <= (white - black) / q <= 2**16:
        return 1.0, False
    # Refine on every level: with q good to a few parts in 10^4 the index of each level is
    # unambiguous, and the slope through all of them pins q down well enough for the top of
    # the scale (an error of 0.01 would put level 900 nine units off its multiple).
    for _ in range(3):
        k = np.round(u / q)
        q = float((u @ k) / (k @ k))
    off = np.abs(u - np.round(u / q) * q)
    if np.mean(off <= 1.0) < 0.99:
        raise ValueError(
            f"levels are spaced by about {q:.2f} but do not fall on its multiples: "
            "the file is stored in a way ecl-lab does not recognise"
        )
    return q, run.size >= 10


def estimate_quantum(values: np.ndarray, black: float, white: float) -> float:
    """Stored units per sensor DN (see quantum_info); the value only."""
    return quantum_info(values, black, white)[0]


def _tags(path: Path) -> dict:
    """ISO, exposure time and camera model from the DNG's TIFF/EXIF tags, when readable."""
    out: dict = {}
    try:
        import logging

        import tifffile

        # Phone DNGs often carry an Orientation tifffile does not know (9); it logs, not fails.
        logging.getLogger("tifffile").setLevel(logging.ERROR)

        with tifffile.TiffFile(str(path)) as tf:
            page = tf.pages[0]
            tags = {t.name: t.value for t in page.tags}
            exif = tags.get("ExifTag") or {}
            out["model"] = str(tags.get("Model", "")).strip("\x00 ") or None
            exp = exif.get("ExposureTime") or tags.get("ExposureTime")
            if isinstance(exp, tuple) and len(exp) == 2 and exp[1]:
                exp = exp[0] / exp[1]
            out["exposure_s"] = float(exp) if exp else None
            iso = (
                exif.get("ISOSpeedRatings")
                or exif.get("PhotographicSensitivity")
                or tags.get("ISOSpeedRatings")
            )
            if isinstance(iso, (tuple, list)):
                iso = iso[0] if iso else None
            out["iso"] = float(iso) if iso else None
    except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as e:
        out["tag_error"] = str(e)  # tags are informative only; a file without them still reads
    return out


def read_frame(path: Path | str, quantum: float | None = None) -> RawFrame:
    """Read a RAW file as DN above black on the sensor's own scale.

    quantum: stored units per DN, when it is known from the series (engine.scan); otherwise
    it is inferred from this frame alone.
    """
    import rawpy

    path = Path(path)
    with rawpy.imread(str(path)) as r:
        raw = r.raw_image_visible.copy()
        pattern = None if r.raw_pattern is None else np.array(r.raw_pattern).copy()
        desc = r.color_desc.decode()
        blacks = list(r.black_level_per_channel)
        white = float(r.white_level)
        flip = int(r.sizes.flip)
    if pattern is None or pattern.shape != (2, 2):
        raise ValueError(f"{path.name}: not a 2 × 2 Bayer sensor (no CFA pattern)")
    if len(set(blacks)) != 1:
        raise ValueError(f"{path.name}: different black levels per channel {blacks}")
    # An odd row or column would leave incomplete Bayer cells and planes of unequal size.
    raw = raw[: raw.shape[0] // 2 * 2, : raw.shape[1] // 2 * 2]
    black = float(blacks[0])
    if quantum is None:
        q, confident = quantum_info(raw, black, white)
    else:
        q, confident = float(quantum), True
    dn = (raw.astype(np.float32) - black) / q
    if q > 1.0001:
        dn = np.round(dn)  # back to the integers the sensor produced
    return RawFrame(
        path=path,
        dn=dn.astype(np.float32),
        sites=site_offsets(pattern, desc),
        black=black,
        white=white,
        quantum=q,
        flip=flip,
        pixel_hash=hashlib.sha256(raw.tobytes()).hexdigest(),
        tags=_tags(path),
        quantum_confident=confident,
    )


# ─── Orientation: the viewer sees the frame as the phone was held ────────────

_K = {0: 0, 3: 2, 5: 1, 6: -1}  # np.rot90 turns that bring sensor → viewer orientation


def to_viewer(a: np.ndarray, flip: int) -> np.ndarray:
    """Rotate a sensor-orientation array to the orientation the photo was taken in."""
    return np.rot90(a, k=_K.get(flip, 0))


def to_sensor(a: np.ndarray, flip: int) -> np.ndarray:
    """Inverse of to_viewer."""
    return np.rot90(a, k=-_K.get(flip, 0))


def preview(frame: RawFrame, gain: float | None = None) -> np.ndarray:
    """Half-resolution RGB preview (uint8, viewer orientation) of the DN planes.

    Linear, no white balance, each channel scaled by one common gain so that the brightest
    0.1 % reach white: what is bright in the preview is bright on the sensor.
    """
    rgb = np.stack([frame.channel(c) for c in CHANNELS], axis=-1)
    rgb = np.clip(rgb, 0, None)
    if gain is None:
        top = float(np.percentile(rgb, 99.9))
        gain = 255.0 / top if top > 0 else 1.0
    img = np.clip(rgb * gain, 0, 255).astype(np.uint8)
    return to_viewer(img, frame.flip)
