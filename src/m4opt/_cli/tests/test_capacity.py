"""Tests of the capacity cuts of ``m4opt schedule-network``.

The cuts must never exclude a plan that fits: checked here by enumerating
every order of the exposures of small random problems.
"""

from itertools import combinations, permutations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from .._capacity import capacity_cuts, visits_fit


def fits(fields, begin, end, exptime, slew, visits=1, cadence=0.0):
    """Whether all the visits of these fields fit in their windows.

    Exposures of different fields are separated by the exposure time plus the
    slew between them, those of the same field by the exposure time plus the
    cadence. For a given order of the exposures, starting each one as early as
    possible is best, so it is enough to try every order.
    """
    jobs = [f for f in fields for _ in range(visits)]
    for order in set(permutations(jobs)):
        times = []
        for k, f in enumerate(order):
            t = begin[f] + exptime / 2
            for j in range(k):
                g = order[j]
                gap = exptime + (cadence if g == f else slew[g, f])
                t = max(t, times[j] + gap)
            if t > end[f] - exptime / 2:
                break
            times.append(t)
        else:
            return True
    return False


@st.composite
def problems(draw, max_fields=6):
    n = draw(st.integers(1, max_fields))
    step = 60.0
    begin = np.asarray(draw(st.lists(st.integers(0, 10), min_size=n, max_size=n)))
    length = np.asarray(draw(st.lists(st.integers(1, 6), min_size=n, max_size=n)))
    begin = begin * step
    end = begin + length * step
    exptime = draw(st.sampled_from([30.0, 60.0, 90.0, 120.0]))
    smin = draw(st.sampled_from([0.0, 5.0, 20.0, 45.0]))
    extra = np.asarray(
        draw(st.lists(st.floats(0, 30), min_size=n * n, max_size=n * n))
    ).reshape(n, n)
    slew = smin + np.minimum(extra, extra.T)
    return begin, end, exptime, slew


def check_no_plan_that_fits_is_cut(begin, end, exptime, slew, visits, cadence=0.0):
    n = len(begin)
    smin = slew[~np.eye(n, dtype=bool)].min() if n > 1 else 0.0
    cuts = capacity_cuts(begin, end, np.full(visits, exptime), smin, cadence)
    for size in range(1, n + 1):
        for fields in combinations(range(n), size):
            if fits(fields, begin, end, exptime, slew, visits, cadence):
                for cut_fields, most in cuts:
                    assert len(set(fields) & set(cut_fields)) <= most


@settings(max_examples=300, deadline=None)
@given(problems())
def test_no_plan_that_fits_is_cut(problem):
    check_no_plan_that_fits_is_cut(*problem, visits=1)


@settings(max_examples=100, deadline=None)
@given(problems(max_fields=3))
def test_no_plan_that_fits_is_cut_with_several_visits(problem):
    check_no_plan_that_fits_is_cut(*problem, visits=2)


@settings(max_examples=200, deadline=None)
@given(problems(max_fields=3), st.sampled_from([60.0, 120.0, 180.0, 300.0]))
def test_no_plan_that_fits_is_cut_with_a_cadence(problem, cadence):
    check_no_plan_that_fits_is_cut(*problem, visits=2, cadence=cadence)


@settings(max_examples=50, deadline=None)
@given(problems(max_fields=2), st.sampled_from([30.0, 90.0]))
def test_no_plan_that_fits_is_cut_with_three_visits(problem, cadence):
    check_no_plan_that_fits_is_cut(*problem, visits=3, cadence=cadence)


def bound(width, exptimes, slew, cadence):
    """The bound on a stretch, written out visit by visit."""
    most = np.floor((width + slew) / (sum(exptimes) + slew) + 1e-9)
    for k, e in enumerate(exptimes):
        others = sum(exptimes[j] + cadence for j in range(len(exptimes)) if j != k)
        most = min(most, np.floor((width - others + slew) / (e + slew) + 1e-9))
    return max(int(most), 0)


@settings(max_examples=300, deadline=None)
@given(
    problems(max_fields=8),
    st.sampled_from([1, 2, 3]),
    st.sampled_from([0.0, 60.0, 200.0]),
)
def test_every_bound_is_implied_by_a_cut(problem, visits, cadence):
    """The cuts that are left out are implied by those that are kept."""
    begin, end, exptime, slew = problem
    exptimes, smin = [exptime] * visits, slew.min()
    cuts = capacity_cuts(begin, end, exptimes, smin, cadence)
    for a in np.unique(begin):
        for b in np.unique(end):
            fields = set(np.flatnonzero((begin >= a) & (end <= b)))
            most = bound(b - a, exptimes, smin, cadence)
            if len(fields) > most:
                assert any(
                    fields <= set(cut_fields) and cut_most <= most
                    for cut_fields, cut_most in cuts
                ), (a, b)


@settings(max_examples=300, deadline=None)
@given(
    problems(max_fields=8),
    st.sampled_from([1, 2, 3]),
    st.sampled_from([0.0, 60.0, 200.0]),
)
def test_no_cut_is_implied_by_another(problem, visits, cadence):
    begin, end, exptime, slew = problem
    cuts = capacity_cuts(begin, end, [exptime] * visits, slew.min(), cadence)
    for k, (fields, most) in enumerate(cuts):
        assert len(fields) > most
        for other, (other_fields, other_most) in enumerate(cuts):
            if other != k:
                assert not (set(fields) <= set(other_fields) and other_most <= most)


@pytest.mark.parametrize("slew", [0.0, 5.2, 30.0])
@pytest.mark.parametrize("window", [300.0, 900.0, 1500.0])
def test_the_bound_is_reached_with_equal_slews(window, slew):
    """With all windows the same and all slews equal, as many fields as the
    bound do fit, one more does not."""
    exptime = 60.0
    n = 40
    begin, end = np.zeros(n), np.full(n, window)
    ((fields, most),) = capacity_cuts(begin, end, exptime, slew)
    np.testing.assert_array_equal(fields, np.arange(n))
    # Exposures back to back, each separated by the slew.
    last_center = exptime / 2 + (most - 1) * (exptime + slew)
    assert last_center <= window - exptime / 2
    assert last_center + exptime + slew > window - exptime / 2


@pytest.mark.parametrize("slew", [0.0, 5.2])
@pytest.mark.parametrize("cadence", [1800.0, 2400.0, 3000.0])
def test_the_cadence_bound_is_reached(cadence, slew):
    """Two visits in one hour: all of the first visits back to back, then all
    of the second ones in the same order. As many fields as the bound fit."""
    exptime, window, n = 60.0, 3600.0, 60
    ((fields, most),) = capacity_cuts(
        np.zeros(n), np.full(n, window), [exptime, exptime], slew, cadence
    )
    np.testing.assert_array_equal(fields, np.arange(n))
    assert most < np.floor((window + slew) / (2 * exptime + slew))
    step = exptime + slew
    first = exptime / 2 + step * np.arange(most)
    second = first + exptime + cadence
    assert second[-1] <= window - exptime / 2
    # One more field does not fit: its first visit would end too late.
    assert first[-1] + step + exptime + cadence > window - exptime / 2


def test_no_cut_when_everything_fits():
    begin = np.asarray([0.0, 1000.0, 2000.0])
    assert capacity_cuts(begin, begin + 100, 60.0, 5.0) == []


def test_no_fields():
    assert capacity_cuts(np.asarray([]), np.asarray([]), 60.0, 5.0) == []


def test_a_field_too_short_for_its_visits_is_excluded():
    """Two visits of 60 s do not fit in 100 s."""
    ((fields, most),) = capacity_cuts(np.asarray([0.0]), np.asarray([100.0]), 120.0, 0)
    assert list(fields) == [0] and most == 0


def test_staggered_windows():
    """Fields that rise late: the bound on the late stretch is tighter than the
    bound on the whole window."""
    begin = np.asarray([0.0] * 10 + [1320.0] * 5)
    end = np.full(15, 1500.0)
    cuts = {tuple(f): most for f, most in capacity_cuts(begin, end, 60.0, 5.0)}
    assert cuts == {tuple(range(10, 15)): 2}


def visits_fit_by_search(intervals, exptimes, cadence):
    """Exhaustive search on a half-second grid (enough for integer inputs: an
    earliest center is always a start plus half an exposure, or a previous
    center plus a cadence and half exposures)."""
    grid = np.arange(-1, max(intervals[:, 1].max(), 0) + 1, 0.5)

    def place(k, previous):
        if k == len(exptimes):
            return True
        e = exptimes[k]
        for t in grid:
            if previous is not None:
                p_center, p_exptime = previous
                if t < p_center + cadence + 0.5 * (p_exptime + e):
                    continue
            if any(b + e / 2 <= t <= en - e / 2 for b, en in intervals):
                # The earliest center is enough (later ones only constrain
                # the next visits more).
                return place(k + 1, (t, e))
        return False

    return place(0, None)


@st.composite
def field_windows(draw):
    n = draw(st.integers(1, 3))
    cuts = sorted(
        draw(st.lists(st.integers(0, 40), min_size=2 * n, max_size=2 * n, unique=True))
    )
    intervals = np.asarray(cuts, dtype=float).reshape(n, 2)
    visits = draw(st.integers(1, 3))
    exptimes = draw(st.lists(st.integers(1, 6), min_size=visits, max_size=visits))
    cadence = draw(st.integers(0, 15))
    return intervals, np.asarray(exptimes, dtype=float), float(cadence)


@settings(max_examples=500, deadline=None)
@given(field_windows())
def test_visits_fit_matches_a_search(problem):
    assert visits_fit(*problem) == visits_fit_by_search(*problem)


def test_visits_fit_with_one_visit_needs_one_exposure():
    assert visits_fit(np.asarray([[0.0, 60.0]]), [60.0], 1e6)
    assert not visits_fit(np.asarray([[0.0, 59.0]]), [60.0], 0.0)
