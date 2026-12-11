"""Against the paper's images; skipped unless ECL_DATA points to them.

ECL_REF_CSV: per-frame red-channel means from an independent analysis of the same images
(columns name, R), for the parity test.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecllab import engine, rawio

DATA = Path(os.environ.get("ECL_DATA", "__unset__"))
REF = Path(os.environ.get("ECL_REF_CSV", "__unset__"))
EXP = DATA / "11112025_ECL_RuBPY in solution" / "Experiment01"
need = pytest.mark.skipif(not EXP.is_dir(), reason="set ECL_DATA to the paper's image folder")
need_ref = pytest.mark.skipif(
    not (EXP.is_dir() and REF.is_file()), reason="set ECL_DATA and ECL_REF_CSV"
)


def _paper_roi():
    # the paper's ROI: viewer rows 339–1676 of the TIFF, 4 px crop → full-res
    m = np.zeros((1920, 1080), bool)
    m[343:1681, 4:1076] = True
    return np.rot90(m, k=1)


@need
@pytest.mark.parametrize(
    "name", ["049nm_IMG_251112_145949", "1562nM_A_IMG_251112_111931", "IMG_251125_163302"]
)
def test_red_mean_matches_reference(name):
    ref = pd.read_csv(REF).set_index("name")
    p = next(DATA.rglob(name + ".dng"))
    f = rawio.read_frame(p)
    y, x = f.sites["R"]
    r = f.dn[y::2, x::2][_paper_roi()[y::2, x::2]].astype(np.float64).mean()
    assert r == pytest.approx(ref.loc[name, "R"], abs=1e-9)


@need
def test_rescaled_file_is_on_sensor_scale():
    p = next((EXP / "75uM").glob("*.dng"))
    f = rawio.read_frame(p)
    assert f.quantum == pytest.approx(65535 / 959, rel=1e-3)
    assert f.full_scale == pytest.approx(959, abs=1)
    assert np.allclose(f.dn, np.round(f.dn))


@need
def test_scan_flags_the_duplicate():
    paths = sorted(EXP.glob("0.0488uM/*.dng")) + sorted(EXP.glob("0.0976uM/*.dng"))
    paths += sorted(EXP.rglob("89nm*.dng"))
    meta = engine.scan(paths, root=EXP)
    dup = meta[meta.duplicate_of.notna()]
    assert len(dup) >= 1 and (dup.role == "exclude").all()


@need
def test_radial_sweep_matches_disc_measurement():
    from ecllab import regions

    paths = sorted((EXP / "0.3905uM").glob("*.dng"))
    meta = engine.scan(paths, root=EXP)
    reg = regions.Region("circle", cx=270.0, cy=470.0, r=100.0)
    sig = engine.measure(meta, reg)
    sw = engine.radial_sweep(meta, reg.cx, reg.cy, 100.0, step=1.0)
    a = sig[sig.channel == "R"].set_index("file").mean_dn.sort_index()
    b = sw[(sw.channel == "R") & (sw.radius == 100.0)].set_index("file").mean_dn.sort_index()
    assert np.allclose(a, b, rtol=1e-9)


@need
def test_scan_uses_relative_paths_and_series_quantum():
    paths = sorted(EXP.glob("0.0976uM/*.dng"))
    meta = engine.scan(paths, root=EXP)
    assert meta.rel.str.contains("0.0976uM").all()
    ok = meta[meta.error.isna()]
    assert (ok.quantum.round(2) == round(65535 / 959, 2)).all()
