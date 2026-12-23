"""How many fields, and how many visits of a field, fit in time.

Used by ``m4opt schedule-network``: the cuts on the number of observed fields,
and the fields whose windows cannot hold all of their visits.
"""

import numpy as np


def capacity_cuts(begin, end, exptime, slew, cadence=0.0):
    r"""
    Bound the number of fields that fit in each stretch of time.

    A field is observable between `begin` and `end` (the centers of its
    exposures must stay half an exposure time inside). The exposures of two
    different fields are separated by at least the slew time, and those of one
    field do not overlap. So, of the fields whose whole observability window
    lies in :math:`[a, b]`, at most

    .. math::

        \left\lfloor \frac{b - a + s}{E + s} \right\rfloor

    can be observed, with :math:`E` the total exposure time of a field (all of
    its visits) and :math:`s` the shortest slew time. Unlike the bound
    :math:`T / E` on the whole schedule, this counts the slews and the windows
    of the fields: in a tight window, it is what the MILP needs to prove that a
    plan is optimal.

    With several visits, visit :math:`k + 1` of a field starts at least the
    cadence :math:`c` after the end of visit :math:`k`. Visit :math:`k`, of
    exposure time :math:`e_k`, then lies between :math:`a + P_k` and
    :math:`b - Q_k`, with :math:`P_k = \sum_{j < k} (e_j + c)` and
    :math:`Q_k = \sum_{j > k} (e_j + c)`: the visits :math:`k` of all of the
    fields fit in that stretch, so at most

    .. math::

        \left\lfloor \frac{b - a - P_k - Q_k + s}{e_k + s} \right\rfloor

    fields are observed. When the cadence is long compared to the windows (for
    two visits, a window shorter than about twice the cadence), this is
    tighter than the first bound; the least of all of these bounds is used.

    Every pair :math:`(a, b)` of a window start and a window end gives such a
    bound. Only those that are not implied by another one are returned: a
    bound is kept if it is less than the number of fields in :math:`[a, b]`,
    if :math:`[a, b]` is the smallest stretch that holds these fields, and if
    widening it to the next start or end raises the bound.

    Parameters
    ----------
    begin, end : numpy.ndarray
        Start and end of the observability of each field, in seconds. For a
        field observable in several intervals: the start of the first and the
        end of the last.
    exptime : float or numpy.ndarray
        Exposure time of each visit of a field, in seconds. A single number
        counts as one visit.
    slew : float
        Shortest slew time between two of the fields, in seconds (0 or more).
    cadence : float
        Shortest time between the end of a visit of a field and the start of
        its next visit, in seconds.

    Returns
    -------
    list of tuple
        For each bound, the indices of the fields and the most of them that
        can be observed.

    Examples
    --------
    Three fields, each observable for 100 s, with 60 s exposures and 5 s slews:
    two of them overlap, and only one of those two fits.

    >>> import numpy as np
    >>> from m4opt._cli._capacity import capacity_cuts
    >>> capacity_cuts(np.asarray([0, 0, 500]), np.asarray([100, 100, 600]), 60, 5)
    [(array([0, 1]), 1)]

    In 1500 s, 25 exposures of 60 s fit, but only 23 with their slews.

    >>> capacity_cuts(np.zeros(30), np.full(30, 1500.0), 60, 5.2)[0][1]
    23

    Two visits of 60 s with a 30 min cadence, in one hour: 30 fields would fit
    without the cadence, but all of the first visits must end by
    :math:`3600 - 1800 - 60 = 1740` s, so 29 fit.

    >>> capacity_cuts(np.zeros(40), np.full(40, 3600.0), [60, 60], 0, 1800)[0][1]
    29
    """
    begin = np.asarray(begin, dtype=float)
    end = np.asarray(end, dtype=float)
    if len(begin) == 0:
        return []
    starts = np.unique(begin)
    ends = np.unique(end)

    # Bound for every stretch: rows are starts, columns are ends. A tolerance
    # keeps a bound that is an integer up to rounding from dropping by one.
    exptimes = np.atleast_1d(np.asarray(exptime, dtype=float))
    width = ends[np.newaxis, :] - starts[:, np.newaxis]
    cap = np.floor((width + slew) / (exptimes.sum() + slew) + 1e-9)
    if len(exptimes) > 1:
        # Time taken by the visits before and after visit k, with the cadence.
        steps = exptimes + cadence
        before = np.cumsum(steps) - steps
        after = steps.sum() - np.cumsum(steps)
        for e, p, q in zip(exptimes, before, after):
            cap = np.minimum(cap, np.floor((width - p - q + slew) / (e + slew) + 1e-9))
    cap = np.maximum(cap, 0).astype(int)

    # inside[i, j, k]: field k lies in the stretch from starts[i] to ends[j].
    inside = (begin >= starts[:, np.newaxis])[:, np.newaxis, :] & (
        end <= ends[:, np.newaxis]
    )[np.newaxis, :, :]
    count = inside.sum(axis=-1)
    # Keep a stretch only if it is the smallest one that holds its fields (the
    # same fields in a smaller stretch give a smaller bound), and if the bound
    # is less than the number of these fields.
    first = np.where(inside, begin, np.inf).min(axis=-1)
    last = np.where(inside, end, -np.inf).max(axis=-1)
    useful = (
        (count > cap) & (first == starts[:, np.newaxis]) & (last == ends[np.newaxis, :])
    )

    # A wider stretch holds all of these fields and more; its bound is never
    # smaller. If it is the same, the wider one implies this one. lowest[i, j]
    # is the least bound of a useful stretch that contains stretch (i, j).
    lowest = np.where(useful, cap, np.iinfo(int).max)
    lowest = np.minimum.accumulate(lowest, axis=0)
    lowest = np.minimum.accumulate(lowest[:, ::-1], axis=1)[:, ::-1]
    wider = np.full(cap.shape, np.iinfo(int).max)
    wider[1:, :] = lowest[:-1, :]
    wider[:, :-1] = np.minimum(wider[:, :-1], lowest[:, 1:])
    keep = useful & (wider > cap)

    return [
        (np.flatnonzero(inside[i, j]), int(cap[i, j]))
        for i, j in zip(*np.nonzero(keep))
    ]


def energy_cuts(
    begin, end, exptime_min, exptime_max, slew, visits=1, cadence=0.0, max_cuts=500
):
    r"""
    Bound the exposure time that fits in each stretch of time.

    This is the counterpart of `capacity_cuts` for fields that each have their
    own, variable exposure time :math:`e_j`. Count each exposure with the slew
    that follows it, of at least :math:`s`: these stretches do not overlap. If
    all the exposures of a set of fields lie in :math:`[a, b]`, then

    .. math::

        \sum_j (e_j + s r_j) \leq b - a + s

    With several visits, each visit is an exposure of its own. The visits
    before and after it, with their cadence, shorten the time in which it can
    take place.

    Parameters
    ----------
    begin, end : numpy.ndarray
        Start of the first window and end of the last window of each field, in
        seconds.
    exptime_min, exptime_max : numpy.ndarray
        Shortest and longest exposure time of a visit of each field, in
        seconds.
    slew : float
        Shortest slew time between two of the fields, in seconds.
    visits : int
        Number of visits of each field.
    cadence : float
        Shortest time between the end of a visit of a field and the start of
        its next visit, in seconds.
    max_cuts : int
        Return at most this number of cuts, those where the demand for time
        exceeds the time available by the largest factor.

    Returns
    -------
    exptime_coefs, field_coefs : numpy.ndarray
        Coefficients of the exposure time :math:`e_j` and of the binary
        variable :math:`r_j` of each field (columns) in each cut (rows).
    bounds : numpy.ndarray
        Upper bound of each cut, in seconds.

    Examples
    --------
    Two fields that share a window of 100 s, with a slew of 5 s:
    :math:`e_0 + e_1 + 5 (r_0 + r_1) \leq 105`.

    >>> from m4opt._cli._capacity import energy_cuts
    >>> energy_cuts([0, 0], [100, 100], [10, 10], [100, 100], 5)
    (array([[1., 1.]]), array([[5., 5.]]), array([105.]))
    """
    begin, end, exptime_min, exptime_max = (
        np.asarray(x, dtype=float) for x in (begin, end, exptime_min, exptime_max)
    )
    n = len(begin)
    if n == 0:
        return np.empty((0, 0)), np.empty((0, 0)), np.empty(0)
    # One row per visit, one column per field.
    k = np.arange(visits)[:, np.newaxis]
    step = exptime_min + cadence
    first = begin + k * step
    last = end - (visits - 1 - k) * step
    # The next exposure is of another field after the last visit; after the
    # others, it may be the next visit of the same field.
    pad = np.where(k == visits - 1, slew, min(slew, cadence))

    seen = {}
    for a in np.unique(first):
        for b in np.unique(last):
            if b <= a:
                continue
            inside = (first >= a - 1e-6) & (last <= b + 1e-6)
            on_exptime = inside.sum(axis=0).astype(float)
            on_field = np.where(inside, pad, 0.0).sum(axis=0)
            bound = b - a + slew
            most = np.maximum(on_exptime * exptime_max + on_field, 0).sum()
            if most > bound + 1e-6:
                key = on_exptime.tobytes() + np.round(on_field, 6).tobytes()
                if key not in seen or bound < seen[key][2]:
                    seen[key] = on_exptime, on_field, bound, most / bound
    if not seen:
        return np.empty((0, n)), np.empty((0, n)), np.empty(0)
    tightest = sorted(seen.values(), key=lambda cut: -cut[3])[:max_cuts]
    on_exptime, on_field, bounds, _ = map(np.asarray, zip(*tightest))
    # Drop the cuts that another one implies term by term.
    order = np.argsort(bounds, kind="stable")
    on_exptime, on_field, bounds = on_exptime[order], on_field[order], bounds[order]
    keep = np.ones(len(bounds), dtype=bool)
    for i in range(1, len(bounds)):
        keep[i] = not np.any(
            keep[:i]
            & np.all(on_exptime[:i] >= on_exptime[i], axis=1)
            & np.all(on_field[:i] >= on_field[i] - 1e-6, axis=1)
        )
    return on_exptime[keep], on_field[keep], bounds[keep]


def visits_fit(intervals, exptimes, cadence):
    """
    Whether all the visits of one field fit in its observability windows.

    Each visit lies within one of the windows, and visit k + 1 starts at least
    `cadence` after the end of visit k. Placing each visit as early as possible
    is optimal, so this is decided greedily.

    Parameters
    ----------
    intervals : numpy.ndarray
        Start and end of each window of the field, in seconds, shape (n, 2),
        in time order.
    exptimes : numpy.ndarray
        Exposure time of each visit, in seconds.
    cadence : float
        Shortest time between the end of a visit and the start of the next, in
        seconds.

    Returns
    -------
    bool
        True if the visits fit.

    Examples
    --------
    Two visits of 60 s with 20 min between them need 22 min.

    >>> import numpy as np
    >>> from m4opt._cli._capacity import visits_fit
    >>> visits_fit(np.asarray([[0, 1320]]), [60, 60], 1200)
    True
    >>> visits_fit(np.asarray([[0, 1319]]), [60, 60], 1200)
    False

    The second visit may come in a later window.

    >>> visits_fit(np.asarray([[0, 100], [1300, 1400]]), [60, 60], 1200)
    True
    """
    center = -np.inf
    previous = None
    for exptime in exptimes:
        earliest = (
            -np.inf
            if previous is None
            else center + cadence + 0.5 * (previous + exptime)
        )
        for begin, end in intervals:
            start = max(begin + 0.5 * exptime, earliest)
            if start <= end - 0.5 * exptime:
                center = start
                break
        else:
            return False
        previous = exptime
    return True
