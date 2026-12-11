"""Synthetic tests of the core: no data files needed."""

import numpy as np
import pandas as pd
import pytest

from ecllab import calibration, names, rawio, regions


@pytest.mark.parametrize("native", [1023 - 64, 4095 - 256])
def test_quantum_recovers_rescaling(native):
    q_true = 65535 / native
    rng = np.random.default_rng(0)
    dn = np.clip(
        rng.poisson(3.0, 50_000) + rng.integers(0, 200, 50_000) * (rng.random(50_000) < 0.2),
        0,
        native,
    )
    stored = np.round(dn * q_true)
    q = rawio.estimate_quantum(stored, 0.0, 65535.0)
    assert q == pytest.approx(q_true, rel=2e-3)
    assert np.array_equal(np.round(stored / q), dn)


def test_quantum_native_is_one():
    v = 64 + np.random.default_rng(1).poisson(2.0, 10_000)
    assert rawio.estimate_quantum(v, 64.0, 1023.0) == 1.0


def test_site_offsets_rggb_variants():
    s = rawio.site_offsets(np.array([[2, 3], [1, 0]]), "RGBG")
    assert s == {"B": (0, 0), "G1": (0, 1), "G2": (1, 0), "R": (1, 1)}
    with pytest.raises(ValueError):
        rawio.site_offsets(np.array([[0, 0], [0, 0]]), "RGBG")


@pytest.mark.parametrize(
    "path, role, conc",
    [
        ("Experiment01/0.0488uM/049nm_IMG_251112_145949.dng", "standard", 48.8),
        ("Experiment01/0.3905uM/390nMB_IMG_251112_122322.dng", "standard", 390.5),
        ("x/1562nM_A_IMG_251112_111931.dng", "standard", 1562.0),
        ("x/98nmAIMG_251112_161044.dng", "standard", 98.0),
        ("Control experiment/blank_01.dng", "blank", 0.0),
        ("x/dark_01.dng", "dark", None),
        ("x/IMG_251125_163302.dng", "unknown", None),
        ("x/75uM/IMG_1.dng", "standard", 75000.0),
        ("x/1e-3uM_A.dng", "standard", 1.0),
        ("x/1e3nM_A.dng", "standard", 1000.0),
        ("x/0uM/IMG_1.dng", "blank", 0.0),
        ("Experiment02/0.0122uM/0012uM_IMG_251219_163751.dng", "standard", 12.2),
    ],
)
def test_guess_role(path, role, conc):
    from pathlib import Path

    r, c, _ = names.guess_role(Path(path))
    assert r == role
    assert (c is None and conc is None) or c == pytest.approx(conc)


def test_region_mask_round_trip():
    class F:  # the two attributes sensor_mask uses
        flip = 6

        def channel(self, ch):
            return np.zeros((540, 960))

    reg = regions.Region("circle", cx=100, cy=300, r=20)
    vs = regions.viewer_shape(F())
    assert vs == (960, 540)
    m = regions.sensor_mask(reg, F())
    assert m.shape == (540, 960)
    assert m.sum() == reg.mask(vs).sum()
    assert np.array_equal(rawio.to_viewer(m, 6), reg.mask(vs))


def _df(slope=0.001, sb=0.002, n_blank=3):
    rng = np.random.default_rng(2)
    rows = []
    for i in range(n_blank):
        rows += [
            {
                "file": f"b{i}",
                "role": "blank",
                "conc_nM": 0.0,
                "channel": "R",
                "mean_dn": 0.15 + sb * rng.standard_normal(),
                "tally_0": 0.8,
                "clipped_pct": 0.0,
            }
        ]
    for c in (50, 100, 200, 400, 800):
        for j in range(3):
            rows += [
                {
                    "file": f"s{c}{j}",
                    "role": "standard",
                    "conc_nM": float(c),
                    "channel": "R",
                    "mean_dn": 0.15 + slope * c + 0.001 * rng.standard_normal(),
                    "tally_0": 0.5,
                    "clipped_pct": 0.0,
                }
            ]
    return pd.DataFrame(rows)


def test_fit_and_lod():
    df = _df()
    f = calibration.fit(df, "R")
    assert f["slope"] == pytest.approx(0.001, rel=0.05)
    assert f["n_points"] == 15 and f["n_blank"] == 3
    assert f["lod_nM"] == pytest.approx(3 * f["s_blank"] / f["slope"])
    t = calibration.level_table(df, "R")
    assert (t.p_vs_blank < 0.05).all()


def test_fit_range_and_missing_blanks():
    df = _df(n_blank=1)
    f = calibration.fit(df, "R", c_max=200)
    assert f["n_levels"] == 3
    assert np.isnan(f["lod_nM"])


def test_config_yaml_from_meta():
    import yaml

    from ecllab import engine

    meta = pd.DataFrame([{"rel": "a/b.dng", "role": "blank", "conc_nM": 0.0, "pixel_hash": "x"},
                         {"rel": "c.dng", "role": "standard", "conc_nM": np.nan}])  # fmt: skip
    doc = yaml.safe_load(engine.config_yaml(meta, regions.Region("circle", 1.0, 2.0, r=3.0), {}))
    assert doc["files"][0]["sha256_pixels"] == "x"
    assert doc["files"][1]["conc_nM"] is None


def test_quantum_ambiguous_frames_are_not_confident():
    assert rawio.quantum_info(np.array([0.0, 68.0] * 50), 0.0, 65535.0)[1] is False
    _, sure = rawio.quantum_info(np.array([0.0, 137.0, 273.0] * 50), 0.0, 65535.0)
    assert sure is False


def test_scan_takes_quantum_from_the_series(monkeypatch, tmp_path):
    from ecllab import engine

    frames = {"a.dng": (68.337, True), "b.dng": (136.67, False)}

    class F:
        def __init__(self, name):
            self.quantum, self.quantum_confident = frames[name]
            self.encoding, self.black, self.white, self.flip = (
                "black 0, white 65535, rescaled",
                0.0,
                65535.0,
                6,
            )
            self.full_scale, self.tags, self.pixel_hash = 65535 / self.quantum, {}, name
            self.dn = np.ones((4, 4))

        def channel(self, ch):
            return np.zeros((2, 3))

    monkeypatch.setattr(engine.rawio, "read_frame", lambda p, quantum=None: F(Path(p).name))
    from pathlib import Path

    meta = engine.scan([tmp_path / "a.dng", tmp_path / "b.dng"], root=tmp_path)
    assert meta.quantum.tolist() == [68.337, 68.337]
    assert meta.quantum_source.tolist() == ["frame", "series"]


def test_yaml_accepts_numpy_region():
    import yaml

    from ecllab import engine

    reg = regions.Region("circle", np.float64(291.11), np.float64(506.4), r=np.float64(201.3))
    meta = pd.DataFrame([{"rel": "a.dng", "role": "blank", "conc_nM": np.float64(0.0)}])
    doc = yaml.safe_load(engine.config_yaml(meta, reg, {"c_max_nM": np.float64(1562.0)}))
    assert doc["region"]["cx"] == 291.11 and doc["fit"]["c_max_nM"] == 1562.0


def test_predict_refuses_non_positive_slope():
    df = _df()
    df.loc[0, "role"] = "unknown"
    f = calibration.fit(df, "R")
    f["slope"] = 0.0
    assert calibration.predict(df, f).conc_pred_nM.isna().all()


def test_default_c_max_stops_before_a_jump():
    assert (
        calibration.default_c_max([0, 48.8, 97.6, 195.3, 390.5, 781.0, 1562.0, 75000.0, 300000.0])
        == 1562.0
    )
    assert calibration.default_c_max([10.0, 20.0, 40.0]) == 40.0


def test_recommend_radius_finds_the_plateau_edge():
    r = np.arange(2, 302, 2.0)
    slope = np.where(r <= 150, 0.0025, 0.0025 * (150 / r) ** 2)  # constant, then diluted
    sw = pd.DataFrame({"radius": r, "slope": slope, "lod_nM": 2.0})
    rec = calibration.recommend_radius(sw)
    assert 150 <= rec["radius"] <= 156 and rec["edge_found"]
    flat = calibration.recommend_radius(sw[sw.radius <= 140])
    assert not flat["edge_found"]


def test_suggest_circle_on_a_gaussian_spot():
    from ecllab import engine

    yy, xx = np.mgrid[:60, :40]
    m = np.exp(-(((xx - 22) ** 2 + (yy - 31) ** 2) / (2 * 6.0**2)))  # σ = 6 blocks
    c = engine.suggest_circle(m, block=8)
    assert c["cx"] == pytest.approx(22.5 * 8, abs=8) and c["cy"] == pytest.approx(31.5 * 8, abs=8)
    # for a Gaussian the S/N of the mean peaks at r ≈ 1.585 σ
    assert c["r"] == pytest.approx(1.585 * 6 * 8, rel=0.1)
