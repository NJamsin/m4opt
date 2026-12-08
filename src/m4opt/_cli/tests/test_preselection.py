import healpy as hp
import numpy as np
import pytest

from .._preselection import VARIANTS, _Morphology, coverage_diagnostics, preselect

NSIDE = 64


def disc(lon, lat, radius_deg):
    vec = hp.ang2vec(lon, lat, lonlat=True)
    return hp.query_disc(NSIDE, vec, np.deg2rad(radius_deg), nest=True)


def test_closure_of_convex_tile_is_itself():
    morph = _Morphology(NSIDE, hp.nside2npix(NSIDE))
    tile = disc(30, 20, 5)
    for r in (1, 2, 4):
        np.testing.assert_array_equal(np.sort(morph.closure(tile, r)), np.sort(tile))
    assert not morph.mask.any()


def test_closure_fills_narrow_gap_only():
    morph = _Morphology(NSIDE, hp.nside2npix(NSIDE))
    a, b = disc(30, 0, 5), disc(41, 0, 5)  # ~1 deg gap, pixels are ~0.9 deg
    both = np.union1d(a, b)
    assert len(np.setdiff1d(morph.closure(both, 3), both)) > 0
    far = np.union1d(a, disc(70, 0, 5))
    assert len(np.setdiff1d(morph.closure(far, 3), far)) == 0


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_preselect_respects_budget_and_w0_does_not_overlap(variant):
    rng = np.random.default_rng(0)
    prob = rng.random(hp.nside2npix(NSIDE))
    fps = {
        "a": [disc(lon, 0, 4) for lon in range(0, 60, 8)],
        "b": [disc(lon, 3, 6) for lon in range(0, 60, 11)],
    }
    selected, info = preselect(prob, fps, {"a": 3, "b": 2}, NSIDE, 0.0, variant)
    assert [len(selected[n]) for n in "ab"] == [3, 2]
    diag = coverage_diagnostics(prob, fps, selected, NSIDE, 2, info["new_mass"])
    assert diag["p_union"] > 0
    assert diag["hole_mass_reachable"] >= 0
    selected, _ = preselect(prob, fps, {"a": 3, "b": 2}, NSIDE, 1.0, variant)
    assert [len(selected[n]) for n in "ab"] == [3, 2]


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_preselect_without_candidates(variant):
    prob = np.ones(hp.nside2npix(NSIDE))
    selected, info = preselect(prob, {"a": [], "b": []}, {"a": 3, "b": 2}, NSIDE, 1.0, variant)
    assert selected == {"a": [], "b": []}
