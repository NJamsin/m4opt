import healpy as hp
import numpy as np
import pytest

from .._preselection import _Morphology, coverage_diagnostics, hole_radius, preselect

NSIDE = 64


def disc(lon, lat, radius_deg):
    vec = hp.ang2vec(lon, lat, lonlat=True)
    return hp.query_disc(NSIDE, vec, np.deg2rad(radius_deg), nest=True)


@pytest.fixture
def morph():
    return _Morphology(NSIDE, hp.nside2npix(NSIDE))


def test_dilate_layers(morph):
    tile = disc(30, 20, 3)
    res, sizes = morph.dilate(tile, 3, layers=True)
    assert sizes[0] == len(tile)
    np.testing.assert_array_equal(
        np.sort(res[: sizes[1]]), np.sort(morph.dilate(tile, 1))
    )
    assert len(np.unique(res)) == len(res)
    assert not morph.mask.any()


def test_closure_of_convex_tile_is_itself(morph):
    tile = disc(30, 20, 5)
    for r in (1, 2, 4):
        np.testing.assert_array_equal(np.sort(morph.closure(tile, r)), np.sort(tile))
    assert not morph.mask.any()


def test_closure_fills_narrow_gap_only(morph):
    a, b = disc(30, 0, 5), disc(41, 0, 5)  # ~1 deg gap, pixels are ~0.9 deg
    both = np.union1d(a, b)
    assert len(np.setdiff1d(morph.closure(both, 3), both)) > 0
    far = np.union1d(a, disc(70, 0, 5))
    assert len(np.setdiff1d(morph.closure(far, 3), far)) == 0


@pytest.fixture
def network():
    prob = np.random.default_rng(0).random(hp.nside2npix(NSIDE))
    fps = {
        "a": [disc(lon, 0, 4) for lon in range(0, 60, 8)],
        "b": [disc(lon, 3, 6) for lon in range(0, 60, 11)],
    }
    return prob, fps, {"a": 3, "b": 2}


@pytest.mark.parametrize("w", [0.0, 0.5, 1.0])
def test_preselect_respects_budget(network, w):
    prob, fps, max_fields = network
    selected, info = preselect(prob, fps, max_fields, NSIDE, w)
    assert [len(selected[n]) for n in "ab"] == [3, 2]
    assert [len(info["new_mass"][n]) for n in "ab"] == [3, 2]
    diag = coverage_diagnostics(
        prob, fps, selected, NSIDE, hole_radius(fps), info["new_mass"]
    )
    assert diag["p_union"] > 0
    assert diag["hole_mass_reachable"] >= 0


def test_preselect_w0_is_greedy_on_new_probability(network):
    prob, fps, max_fields = network
    _, info = preselect(prob, fps, max_fields, NSIDE, 0.0)
    picks = [m for n in "ab" for m in info["new_mass"][n]]
    # first pick of a plain greedy is the most probable candidate
    assert max(picks) == pytest.approx(
        max(prob[fp].sum() for fl in fps.values() for fp in fl)
    )


def test_preselect_without_candidates():
    prob = np.ones(hp.nside2npix(NSIDE))
    selected, _ = preselect(prob, {"a": [], "b": []}, {"a": 3, "b": 2}, NSIDE, 1.0)
    assert selected == {"a": [], "b": []}
