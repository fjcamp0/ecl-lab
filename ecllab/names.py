"""
names.py — guess each file's role and concentration from its name and folder.

ECL series are labelled by hand on the phone, so names are short and inconsistent:
'049nm_IMG_…', '98nmA…', '390nMB_IMG_…', '1562nM_A_IMG_…', in folders named '0.0488uM'. The
file name usually carries a rounded label and the folder the exact value; when both parse and
agree within 6 %, the folder's value is used. Concentrations are kept in nM. Everything guessed
here is shown to the user, who can change it, so a wrong guess costs a click, not a result.

Inputs:  a file path.
Outputs: guess_role(path) → (role, concentration_nM or None, source of the guess).
"""

from __future__ import annotations

import re
from pathlib import Path

UNIT_NM = {"pm": 1e-3, "nm": 1.0, "um": 1e3, "µm": 1e3, "mm": 1e6}
BLANK_WORDS = ("blank", "blanco", "control", "ctrl", "bkg", "background", "tpra only", "no_ru")
DARK_WORDS = ("dark", "oscuro")
AGREE_TOL = 0.06

# A number with an optional decimal part, then a concentration unit, not followed by a letter
# that would make it a word ('nm' in 'nmol' is fine to reject); a trailing replicate letter
# (A, B, C) or separator may follow, or the phone's 'IMG' glued on ('98nmAIMG_…').
_CONC = re.compile(
    r"(?<![\d.])(\d+(?:[.,]\d+)?(?:e[-+]?\d+)?)\s*(pm|nm|um|µm|mm)(?=[a-d]?(?:[_\s\-.]|img|$))",
    re.IGNORECASE,
)


def parse_conc_nm(text: str) -> float | None:
    """First concentration with a unit in `text`, in nM; None if there is none."""
    m = _CONC.search(text)
    if not m:
        return None
    v = float(m.group(1).replace(",", ".")) * UNIT_NM[m.group(2).lower()]
    return float(f"{v:.6g}")  # 0.0122 µM × 1000 is 12.2 nM, not 12.200000000000001


def _explicit(text: str) -> bool:
    """True if the concentration in `text` is written with a decimal point or an exponent."""
    m = _CONC.search(text)
    return bool(m) and bool(set(m.group(1).lower()) & set(".,e"))


def _has(text: str, words: tuple[str, ...]) -> bool:
    t = text.lower()
    return any(w in t for w in words)


def guess_role(path: Path) -> tuple[str, float | None, str]:
    """('standard' | 'blank' | 'dark' | 'unknown', concentration in nM, where it came from)."""
    path = Path(path)
    stem, folder = path.stem, path.parent.name
    if _has(stem, DARK_WORDS) or _has(folder, DARK_WORDS):
        return "dark", None, "name"
    c_file, c_dir = parse_conc_nm(stem), parse_conc_nm(folder)
    if c_file is None and c_dir is None:
        if _has(stem, BLANK_WORDS) or _has(folder, BLANK_WORDS):
            return "blank", 0.0, "name"
        return "unknown", None, ""
    if (c_file if c_file is not None else c_dir) == 0:
        return "blank", 0.0, "name (0 concentration)"
    if c_file is not None and c_dir is not None:
        if abs(c_file - c_dir) <= AGREE_TOL * max(c_file, c_dir):
            return "standard", c_dir, "folder (agrees with file name)"
        # Hand-typed labels drop the decimal point ('0012uM' for 0.012 µM); a value written with
        # one ('0.0122uM') is the less ambiguous of the two.
        if _explicit(folder) and not _explicit(stem):
            return "standard", c_dir, "folder: DISAGREES with the file name, check"
        return "standard", c_file, "file name: DISAGREES with the folder, check"
    return (
        ("standard", c_file, "file name") if c_file is not None else ("standard", c_dir, "folder")
    )


def group_levels(concs: list[float], tol: float = AGREE_TOL) -> dict[float, float]:
    """Map each concentration to its level: values within 6 % share the first one seen."""
    levels: list[float] = []
    out = {}
    for c in sorted(concs):
        match = next((g for g in levels if g and abs(c - g) / g < tol), None)
        if match is None:
            levels.append(c)
            match = c
        out[c] = match
    return out
