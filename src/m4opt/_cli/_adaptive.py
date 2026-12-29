"""Adaptive exposure time of ``m4opt schedule-network``.

The exposure time that detects the source depends on the telescope (detector,
bandpass, site), so the data are computed for one mission at a time. Only the
depth constraints (`add_depth_constraints`) link the missions of the network.
"""

from collections.abc import Callable, Iterable
from itertools import pairwise

import numpy as np
import synphot
from astropy import units as u
from astropy.coordinates import Distance, EarthLocation, SkyCoord
from astropy.time import Time
from ligo.skymap import distance
from scipy import stats
from typer._click.exceptions import UsageError

from ..milp import Model
from ..missions import Mission
from ..synphot import Detector, observing
from ..synphot._detector import exptime_oir_ccd
from ..synphot.extinction import DustExtinction
from ..utils.numpy import full_indices

#: Detection probabilities at which the exposure times are computed when the
#: magnitude of the source has a distribution, as in ``m4opt schedule``.
QUANTILES = np.linspace(0.05, 0.95, 5)


def check_adaptive(
    mission: Mission,
    visit_bandpasses: list,
    visit_exptime_min_s: np.ndarray,
    exptime_max_s: float,
) -> str | None:
    """
    Check that a mission can be scheduled with an adaptive exposure time.

    Parameters
    ----------
    mission
        The mission.
    visit_bandpasses
        Bandpass of each visit; `None` if it was not given.
    visit_exptime_min_s
        Minimum exposure time of each visit, in seconds.
    exptime_max_s
        Maximum exposure time, in seconds.

    Returns
    -------
    :
        The bandpass of all of the visits.
    """
    name = mission.name
    if mission.detector is None:
        raise NotImplementedError(f"Mission '{name}' does not define a detector model.")
    if len(set(visit_bandpasses)) > 1:
        raise NotImplementedError(
            f"Mission '{name}': a variable exposure time is not supported with more "
            "than one bandpass."
        )
    if len(np.unique(visit_exptime_min_s)) > 1:
        raise NotImplementedError(
            f"Mission '{name}': a variable exposure time is the same for all of the "
            "visits of a field, so give a single --exptime-min."
        )
    if exptime_max_s < visit_exptime_min_s[0]:
        raise UsageError(f"Mission '{name}': --exptime-max is less than --exptime-min.")
    bandpass = visit_bandpasses[0]
    options = list(mission.detector.bandpasses)
    if bandpass is None and len(options) > 1 or bandpass not in (None, *options):
        raise UsageError(
            f"Mission '{name}': bandpass {bandpass!r} is not valid. "
            f"Options: {', '.join(map(str, options))}. Different missions can have "
            "different bandpasses with --config."
        )
    return bandpass


def field_exptime_max(
    intervals: np.ndarray, visits: int, cadence_s: float, exptime_max_s: float
) -> float:
    """
    Bound the exposure time of one field by its observability windows.

    Every visit lies within one window, and all of the visits, separated by the
    cadence, lie between the start of the first window and the end of the last.

    Parameters
    ----------
    intervals
        Start and end of each window, in seconds, shape (n, 2), in time order.
    visits
        Number of visits, all with the same exposure time.
    cadence_s
        Shortest time between the end of a visit and the start of the next, in
        seconds.
    exptime_max_s
        Maximum exposure time allowed by the user, in seconds.

    Returns
    -------
    :
        Upper bound of the exposure time of each visit, in seconds. It is
        attained if there is a single window.

    Examples
    --------
    >>> import numpy as np
    >>> from m4opt._cli._adaptive import field_exptime_max
    >>> field_exptime_max(np.asarray([[0, 100], [500, 800]]), 1, 0, np.inf)
    300.0
    >>> field_exptime_max(np.asarray([[0, 3600]]), 2, 1800, np.inf)
    900.0
    >>> field_exptime_max(np.asarray([[0, 3600]]), 2, 1800, 600)
    600.0
    """
    begin, end = np.asarray(intervals, dtype=float).T
    longest = (end - begin).max()
    shared = (end.max() - begin.min() - (visits - 1) * cadence_s) / visits
    return float(min(longest, shared, exptime_max_s))


def exptime_map(
    detector: Detector,
    bandpass: str | None,
    observer_location: EarthLocation,
    obstime: Time,
    coords: SkyCoord,
    snr: float,
    absmag: float,
    distmean: float | None,
) -> np.ndarray:
    """
    Exposure time that detects a source of given absolute magnitude.

    This is the calculation of ``m4opt schedule --absmag-mean
    --no-appmag-dist``: a flat spectrum at the mean distance of the sky map,
    with the dust extinction along each line of sight.

    Parameters
    ----------
    detector
        Detector of the mission.
    bandpass
        Bandpass; may be `None` if the detector has only one.
    observer_location
        Location of the observer.
    obstime
        Time at which the background is evaluated.
    coords
        Lines of sight.
    snr
        Signal to noise ratio for detection.
    absmag
        AB absolute magnitude of the source.
    distmean
        Mean distance of the source, in Mpc, from the header of the sky map.

    Returns
    -------
    :
        Exposure time of each line of sight, in seconds. It is infinite where
        the source cannot be detected, such as close to the Sun.
    """
    if distmean is None:
        raise UsageError(
            "The sky map has no mean distance (DISTMEAN) in its header, so the "
            "apparent magnitude of the source is unknown: --absmag-mean cannot be used."
        )
    if len(coords) == 0:
        return np.empty(0)
    distmod = Distance(distmean * u.Mpc).distmod
    spectrum = (
        synphot.SourceSpectrum(synphot.ConstFlux1D(absmag * u.ABmag + distmod))
        * DustExtinction()
    )
    with observing(
        observer_location=observer_location, target_coord=coords, obstime=obstime
    ):
        exptime_s = detector.get_exptime(snr, spectrum, bandpass).to_value(u.s)
    return np.where(np.isnan(exptime_s), np.inf, exptime_s)


def exptime_quantiles(
    detector: Detector,
    bandpass: str | None,
    observer_location: EarthLocation,
    obstime: Time,
    coords: SkyCoord,
    snr: float,
    absmag_mean: float,
    absmag_stdev: float,
    distmu: np.ndarray,
    distsigma: np.ndarray,
) -> np.ndarray:
    """
    Exposure times that detect the source with the probabilities `QUANTILES`.

    This is the calculation of ``m4opt schedule --absmag-mean --appmag-dist``.
    The absolute magnitude is normal and the distance is log-normal, so the
    apparent magnitude in each pixel is normal.

    Parameters
    ----------
    detector
        Detector of the mission.
    bandpass
        Bandpass; may be `None` if the detector has only one.
    observer_location
        Location of the observer.
    obstime
        Time at which the background is evaluated.
    coords
        Lines of sight.
    snr
        Signal to noise ratio for detection.
    absmag_mean, absmag_stdev
        Mean and standard deviation of the AB absolute magnitude.
    distmu, distsigma
        Parameters of the distance along each line of sight, from the sky map.

    Returns
    -------
    :
        Exposure times in seconds, shape (coords, quantiles). They are infinite
        where the source cannot be detected.
    """
    if len(coords) == 0:
        return np.empty((0, len(QUANTILES)))
    distmean, diststd, _ = distance.parameters_to_moments(
        np.asarray(distmu, dtype=float), np.asarray(distsigma, dtype=float)
    )
    with np.errstate(all="ignore"):
        logdist_var = np.log1p(np.square(diststd / distmean))
        logdist_mu = np.log(distmean) - 0.5 * logdist_var
        a = 5 / np.log(10)
        appmag_mu = absmag_mean + a * logdist_mu + 25
        appmag_sigma = np.sqrt(np.square(absmag_stdev) + np.square(a) * logdist_var)
        # A longer exposure detects a fainter source.
        appmag = appmag_mu[:, np.newaxis] + appmag_sigma[
            :, np.newaxis
        ] * stats.norm.ppf(QUANTILES)
        # The count rate of the source is proportional to its flux, so the
        # spectrum is integrated only once for each line of sight.
        with observing(
            observer_location=observer_location, target_coord=coords, obstime=obstime
        ):
            source, background = detector._get_count_rates(
                synphot.SourceSpectrum(synphot.ConstFlux1D(0 * u.ABmag))
                * DustExtinction(),
                bandpass,
            )
        exptime_s = exptime_oir_ccd(
            snr,
            source[:, np.newaxis] * 10 ** (-0.4 * appmag),
            # One value for all directions if the background is constant.
            np.atleast_1d(background)[:, np.newaxis],
            detector.dark_noise,
            detector.read_noise,
            detector.npix,
            detector.gain,
        ).to_value(u.s)
    # NaN, and longer than any observation, as in `m4opt schedule`.
    return np.where(exptime_s < 1e10, exptime_s, np.inf)


def efficiency(
    exptime_pixel_s: np.ndarray, exptime_s: float | np.ndarray
) -> np.ndarray:
    """
    Probability of detecting the source if it is in a pixel.

    Parameters
    ----------
    exptime_pixel_s
        Either the exposure time that detects the source in each pixel, in
        seconds, shape (pixels,), or those that detect it with the
        probabilities `QUANTILES`, shape (pixels, quantiles). In the second
        case, the probability is interpolated between these exposure times,
        and from zero; it does not increase after the last one.
    exptime_s
        Exposure time, in seconds; one number, or one for each pixel.

    Returns
    -------
    :
        Probability for each pixel.

    Examples
    --------
    >>> import numpy as np
    >>> from m4opt._cli._adaptive import efficiency
    >>> efficiency(np.asarray([10.0, 20.0]), 15.0)
    array([1., 0.])
    >>> eps = np.asarray([[10.0, 20.0, 30.0, 40.0, np.inf]])
    >>> [efficiency(eps, e).item() for e in (5.0, 25.0, 100.0)]
    [0.025, 0.3875, 0.725]
    """
    eps = np.asarray(exptime_pixel_s, dtype=float)
    if eps.ndim == 1:
        return (eps <= exptime_s).astype(float)
    result = np.zeros(len(eps))
    before, reached = 0.0, 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        for after, target in zip(eps.T, QUANTILES):
            width = after - before
            share = np.where(
                width > 0,
                np.clip((exptime_s - before) / width, 0, 1),
                exptime_s >= after,
            )
            result += (target - reached) * np.where(np.isfinite(after), share, 0)
            before, reached = after, target
    return result


def reachable_fields(
    footprints: Iterable[np.ndarray],
    field_max_s: np.ndarray,
    exptime_pixel_s: np.ndarray,
    prob: np.ndarray,
) -> np.ndarray:
    """
    Find the fields that can detect the source in at least one pixel.

    Parameters
    ----------
    footprints
        Pixels of each field.
    field_max_s
        Maximum exposure time of each field, in seconds.
    exptime_pixel_s
        Exposure time that detects the source in each pixel, in seconds, or
        those of each of the `QUANTILES` (see `efficiency`).
    prob
        Probability of each pixel; pixels with zero probability do not count.

    Returns
    -------
    :
        Boolean mask of the fields.

    Examples
    --------
    >>> import numpy as np
    >>> from m4opt._cli._adaptive import reachable_fields
    >>> reachable_fields(
    ...     [np.asarray([0, 1]), np.asarray([1, 2])],
    ...     np.asarray([60, 60]), np.asarray([50, 70, 10]), np.asarray([0.5, 0.5, 0]))
    array([ True, False])
    """
    return np.asarray(
        [
            bool(
                np.any(
                    (efficiency(exptime_pixel_s[pixels], max_s) > 0)
                    & (prob[pixels] > 0)
                )
            )
            for pixels, max_s in zip(footprints, field_max_s)
        ],
        dtype=bool,
    )


def useful_exptime_min(
    footprints: list | np.ndarray,
    exptime_pixel_s: np.ndarray,
    field_max_s: np.ndarray,
    exptime_min_s: float,
    prob: np.ndarray,
) -> np.ndarray:
    """
    Get the shortest exposure time worth giving to each field of a mission.

    A shorter exposure would not detect the source in any pixel, so no optimal
    plan is lost. If the magnitude of the source has a distribution, every
    exposure is useful and this is `exptime_min_s`.

    Parameters
    ----------
    footprints
        Pixels of each field.
    exptime_pixel_s
        Exposure time that detects the source in each pixel, in seconds.
    field_max_s
        Maximum exposure time of each field, in seconds.
    exptime_min_s
        Minimum exposure time of the mission, in seconds.
    prob
        Probability of each pixel.

    Returns
    -------
    :
        Exposure times in seconds, between `exptime_min_s` and `field_max_s`.

    Examples
    --------
    >>> import numpy as np
    >>> from m4opt._cli._adaptive import useful_exptime_min
    >>> eps, prob = np.asarray([20.0, 90.0, 50.0]), np.asarray([0.5, 0.5, 0.0])
    >>> useful_exptime_min([[0, 1], [1, 2]], eps, [100, 100], 30, prob)
    array([30., 90.])
    """
    if np.ndim(exptime_pixel_s) == 2:
        # The probability of detection grows from the first second.
        return np.maximum(exptime_min_s, np.zeros(len(footprints)))
    shortest = [
        exptime_pixel_s[pixels][prob[pixels] > 0].min(initial=np.inf)
        for pixels in map(np.asarray, footprints)
    ]
    return np.clip(
        np.asarray(shortest, dtype=float),
        exptime_min_s,
        np.maximum(field_max_s, exptime_min_s),
    )


def add_exptime_vars(
    model: Model,
    field_vars: np.ndarray,
    exptime_min_s: float | np.ndarray,
    field_max_s: np.ndarray,
) -> np.ndarray:
    r"""
    Add the exposure time of each field, zero if the field is not observed.

    Parameters
    ----------
    model
        The model.
    field_vars
        Binary variables: whether each field is observed.
    exptime_min_s
        Minimum exposure time of each field if it is observed, in seconds.
    field_max_s
        Maximum exposure time of each field, in seconds.

    Returns
    -------
    :
        Exposure time variables :math:`e_j`, in seconds, such that
        :math:`e_\mathrm{min} r_j \leq e_j \leq U_j r_j`.
    """
    # Rounding must not make an observed field infeasible.
    field_max_s = np.maximum(field_max_s, exptime_min_s)
    exptime_vars = model.continuous_vars(len(field_vars), lb=0, ub=field_max_s)
    exptime_min_s = np.broadcast_to(exptime_min_s, np.shape(field_max_s))
    for e, r, e_min, e_max in zip(exptime_vars, field_vars, exptime_min_s, field_max_s):
        model.add_constraint_(e >= float(e_min) * r)
        model.add_constraint_(e <= float(e_max) * r)
    return exptime_vars


def add_slew_constraints(
    model: Model,
    time_vars: np.ndarray,
    field_vars: np.ndarray,
    exptime_vars: np.ndarray,
    field_max_s: np.ndarray,
    first_s: np.ndarray,
    last_s: np.ndarray,
    slew_i: np.ndarray,
    slew_j: np.ndarray,
    slew_s: np.ndarray,
) -> list[tuple]:
    r"""
    Separate the exposures of different fields by the slew time.

    For fields :math:`i` and :math:`j`, and each pair of their visits,

    .. math::

        |t_i - t_j| \geq \frac{e_i + e_j}{2} + \sigma_{ij} (r_i + r_j - 1)
        - \frac{U_j}{2} (1 - r_i) - \frac{U_i}{2} (1 - r_j)

    The last two terms are not in ``m4opt schedule``. They vanish if both
    fields are observed; otherwise, they make the right-hand side negative or
    zero. Without them, a field that is not observed still keeps the exposures
    of the others away from the times in its own observability windows.

    The absolute value is written with one binary variable for the order of
    the two exposures. Each exposure lies between the start of the first window
    and the end of the last window of its field, which bounds how much a
    constraint must be relaxed. If this alone sets the order of the two
    fields, there is no constraint to add.

    Parameters
    ----------
    model
        The model.
    time_vars
        Time of the center of each exposure, shape (fields, visits).
    field_vars
        Binary variables: whether each field is observed.
    exptime_vars
        Exposure time of each field, in seconds; zero if it is not observed.
    field_max_s
        Maximum exposure time of each field, in seconds.
    first_s, last_s
        Start of the first window and end of the last window of each field, in
        seconds.
    slew_i, slew_j
        Indices of the fields of each pair.
    slew_s
        Slew time between the fields of each pair, in seconds.

    Returns
    -------
    :
        For each order variable: the variable, which is 1 if the first exposure
        is after the second one, and the (field, visit) of both exposures.
    """
    r, e = field_vars, exptime_vars
    half_max = 0.5 * np.asarray(field_max_s, dtype=float)
    p, q = full_indices(time_vars.shape[1])
    pairs = [
        (i, j, float(s))
        for i, j, s in zip(slew_i, slew_j, slew_s)
        if last_s[j] + s > first_s[i] and last_s[i] + s > first_s[j]
    ]
    if len(pairs) == 0:
        return []
    after = model.binary_vars((len(pairs), len(p)))
    constraints, order = [], []
    for (i, j, s), after_ij in zip(pairs, after):
        gap = (
            0.5 * (e[i] + e[j])
            + s * (r[i] + r[j] - 1)
            - float(half_max[j]) * (1 - r[i])
            - float(half_max[i]) * (1 - r[j])
        )
        relax_i = float(last_s[j] - first_s[i]) + s
        relax_j = float(last_s[i] - first_s[j]) + s
        for vi, vj, b in zip(p, q, after_ij):
            difference = time_vars[i, vi] - time_vars[j, vj]
            constraints.append(difference >= gap - relax_i * (1 - b))
            constraints.append(-1 * difference >= gap - relax_j * b)
            order.append((b, (i, vi), (j, vj)))
    model.add_constraints_(constraints)
    return order


def add_depth_constraints(
    model: Model,
    footprints: dict,
    field_vars: dict,
    exptime_vars: dict,
    field_max_s: dict,
    exptime_pixel_s: dict,
    prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Count a pixel only if a telescope observes it for long enough.

    The exposure time :math:`\epsilon_{if}` that detects the source in pixel
    :math:`i` depends on the telescope :math:`f`. So there is one binary
    variable :math:`y_{if}` for each pixel and telescope: the pixel is counted
    thanks to that telescope. It obeys

    .. math::

        y_{if} \leq \sum_{j \in J_{if}} r_{fj}, \qquad
        \epsilon_{if} y_{if} \leq \max_{j \in J_{if}} e_{fj}, \qquad
        \sum_f y_{if} \leq 1

    where :math:`J_{if}` are the fields of the telescope that contain the
    pixel and can be exposed for at least :math:`\epsilon_{if}`. The pixels
    with the same :math:`J_{if}` share the variable that stands for the
    maximum.

    Parameters
    ----------
    model
        The model.
    footprints
        Mission name -> list of the pixels of each field.
    field_vars
        Mission name -> whether each field is observed.
    exptime_vars
        Mission name -> exposure time of each field, in seconds.
    field_max_s
        Mission name -> maximum exposure time of each field, in seconds.
    exptime_pixel_s
        Mission name -> exposure time that detects the source in each pixel,
        in seconds.
    prob
        Probability of each pixel.

    Returns
    -------
    detection_vars
        The variables :math:`y_{if}`.
    pixels
        The pixel of each of these variables.
    missions
        The mission name of each of these variables.
    """
    all_vars, all_pixels, all_names = [], [], []
    for name, fields in footprints.items():
        # Every useful (pixel, field) pair of this mission.
        if len(fields) == 0:
            continue
        pixel = np.concatenate(fields).astype(np.intp)
        field = np.repeat(np.arange(len(fields)), [len(f) for f in fields])
        eps = np.asarray(exptime_pixel_s[name], dtype=float)
        u_max = np.asarray(field_max_s[name], dtype=float)
        useful = (eps[pixel] <= u_max[field]) & (prob[pixel] > 0)
        pixel, field = pixel[useful], field[useful]
        if len(pixel) == 0:
            continue
        order = np.lexsort((field, pixel))
        pixel, field = pixel[order], field[order]
        pixels, start = np.unique(pixel, return_index=True)
        y = model.binary_vars(len(pixels))
        r, e = field_vars[name], exptime_vars[name]
        longest = {}  # fields -> longest exposure time and number of observations
        constraints = []
        for y_i, eps_i, members in zip(y, eps[pixels], np.split(field, start[1:])):
            key = tuple(members)
            if key not in longest:
                longest[key] = (
                    _longest_exposure(model, e[members], u_max[members]),
                    model.sum_vars_all_different(r[members]),
                )
            e_max, observed = longest[key]
            constraints.append(y_i <= observed)
            constraints.append(float(eps_i) * y_i <= e_max)
        model.add_constraints_(constraints)
        all_vars.append(y)
        all_pixels.append(pixels)
        all_names += [name] * len(pixels)

    if len(all_vars) == 0:
        return model.binary_vars(0), np.empty(0, dtype=np.intp), np.empty(0, dtype=str)
    detection_vars = np.concatenate(all_vars)
    pixels = np.concatenate(all_pixels)
    # A pixel that several telescopes can detect counts only once.
    order = np.argsort(pixels, kind="stable")
    _, start = np.unique(pixels[order], return_index=True)
    model.add_constraints_(
        [
            model.sum_vars_all_different(detection_vars[same]) <= 1
            for same in np.split(order, start[1:])
            if len(same) > 1
        ]
    )
    return detection_vars, pixels, np.asarray(all_names)


def depth_curve(
    eps: np.ndarray, prob: np.ndarray, exptime_max_s: float, tol: float = 0.005
) -> tuple[np.ndarray, np.ndarray]:
    """
    Approximate the probability that one exposure detects in a set of pixels.

    Parameters
    ----------
    eps
        Exposure times that detect the source with the probabilities
        `QUANTILES` in each pixel, in seconds, shape (pixels, quantiles).
    prob
        Probability of each pixel.
    exptime_max_s
        Maximum exposure time, in seconds.
    tol
        Maximum error, relative to the probability at `exptime_max_s`, at each
        of the exposure times where it is tested.

    Returns
    -------
    exptimes, detected
        Points between which the curve is linear; the first one is zero.
    """
    x, y = _exptime_levels(eps, prob, 0.0, exptime_max_s, 200)
    if y[-1] <= 0:
        return x[:1], y[:1]
    kept = [0, len(x) - 1]
    while True:
        error = np.abs(y - np.interp(x, x[kept], y[kept]))
        worst = int(np.argmax(error))
        if error[worst] <= tol * y[-1]:
            return x[kept], y[kept]
        kept = sorted([*kept, worst])


def add_region_constraints(
    model: Model,
    footprints: dict,
    field_vars: dict,
    exptime_vars: dict,
    field_max_s: dict,
    exptime_pixel_s: dict,
    prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple]]:
    r"""
    Count the probability detected by an exposure if the magnitude is uncertain.

    A region is the set of pixels that lie in exactly the same fields of all of
    the telescopes. The probability :math:`D_{Rf}(E)` that telescope :math:`f`
    detects in region :math:`R` depends only on its longest exposure :math:`E`
    of that region, so one piecewise linear curve (`depth_curve`) is enough for
    all of the pixels of the region. Hence the size of the problem does not
    depend on the resolution of the sky map.

    The curve is cut into concave pieces :math:`p`. With the points
    :math:`(E_k, D_k)` of a piece and weights :math:`\lambda_k \geq 0`,

    .. math::

        \sum_{k \in p} \lambda_k = z_p, \qquad
        \sum_{p \in P_{Rf}} \sum_{k \in p} \lambda_k E_k
        \leq \max_{j \in J_{Rf}} e_{fj}, \qquad
        \sum_f \sum_{p \in P_{Rf}} z_p \leq 1

    where :math:`z_p` is whether the exposure time is on that piece and the
    region is counted thanks to telescope :math:`f`. The region contributes
    :math:`\sum_k \lambda_k D_k`. Special ordered sets would need fewer
    variables, but the presolve of CPLEX then discards some feasible plans.

    One telescope counts for a whole region. In truth, the most sensitive one
    counts in each pixel, so this can only underestimate a plan.

    Parameters
    ----------
    model
        The model.
    footprints
        Mission name -> list of the pixels of each field.
    field_vars
        Mission name -> whether each field is observed.
    exptime_vars
        Mission name -> exposure time of each field, in seconds.
    field_max_s
        Mission name -> maximum exposure time of each field, in seconds.
    exptime_pixel_s
        Mission name -> exposure times that detect the source in each pixel,
        in seconds, shape (pixels, quantiles).
    prob
        Probability of each pixel.

    Returns
    -------
    weights
        The variables :math:`\lambda_k` of all of the pieces.
    detected
        The value :math:`D_k` of each of them.
    curves
        For each piece: index of the region, mission name, indices of the
        fields, variable :math:`z_p`, slice of the weights, and exposure times
        :math:`E_k`.
    """
    # Regions: pixels with the same set of (mission, field).
    names = [name for name, fields in footprints.items() if len(fields) > 0]
    member = [(name, j) for name in names for j in range(len(footprints[name]))]
    inside = np.zeros((len(prob), len(member)), dtype=bool)
    for column, (name, j) in enumerate(member):
        inside[footprints[name][j], column] = True
    pixels = np.flatnonzero(inside.any(axis=1) & (prob > 0))
    if len(pixels) == 0:
        return model.continuous_vars(0), np.empty(0), []
    _, first, region = np.unique(
        np.packbits(inside[pixels], axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    order = np.argsort(region.ravel(), kind="stable")
    start = np.searchsorted(region.ravel()[order], np.arange(1, len(first)))

    weights, detected, curves, constraints, longest = [], [], [], [], {}
    n_weights = 0
    for index, members in enumerate(np.split(pixels[order], start)):
        counted = []
        columns = np.flatnonzero(inside[members[0]])
        for name in names:
            fields = np.asarray([member[c][1] for c in columns if member[c][0] == name])
            if len(fields) == 0:
                continue
            u_max = np.asarray(field_max_s[name], dtype=float)[fields]
            x, y = depth_curve(
                exptime_pixel_s[name][members], prob[members], float(u_max.max())
            )
            if y[-1] <= 0:
                continue
            key = (name, *fields)
            if key not in longest:
                longest[key] = (
                    _longest_exposure(model, exptime_vars[name][fields], u_max),
                    model.sum_vars_all_different(field_vars[name][fields]),
                )
            e_max, observed = longest[key]
            # Cut the curve where its slope increases.
            slopes = np.diff(y) / np.diff(x)
            rises = 1 + np.flatnonzero(np.diff(slopes) > 1e-9 * slopes.max())
            cuts = [0, *rises, len(x) - 1]
            pieces, exptime = [], []
            for a, b in pairwise(cuts):
                x_piece, y_piece = x[a : b + 1], y[a : b + 1]
                z = model.binary_var()
                w = model.continuous_vars(len(x_piece), lb=0, ub=1)
                constraints.append(model.sum_vars_all_different(w) == z)
                exptime.append(model.scal_prod(list(w), x_piece.tolist()))
                pieces.append(z)
                weights.append(w)
                detected.append(y_piece)
                chosen = slice(n_weights, n_weights + len(x_piece))
                curves.append((index, name, fields, z, chosen, x_piece))
                n_weights += len(x_piece)
            constraints.append(model.sum(exptime) <= e_max)
            constraints.append(model.sum_vars_all_different(pieces) <= observed)
            counted += pieces
        if len(counted) > 1:
            constraints.append(model.sum_vars_all_different(counted) <= 1)
    if not weights:
        return model.continuous_vars(0), np.empty(0), []
    model.add_constraints_(constraints)
    return np.concatenate(weights), np.concatenate(detected), curves


def region_start(
    curves: list[tuple], detected: np.ndarray, exptimes_s: dict
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the values of the variables of `add_region_constraints` for a plan.

    Parameters
    ----------
    curves
        From `add_region_constraints`.
    detected
        From `add_region_constraints`.
    exptimes_s
        Mission name -> exposure time of each field, in seconds.

    Returns
    -------
    counted
        Value of :math:`z_p` for each piece.
    weights
        Value of each weight.
    """
    weights = np.zeros(len(detected))
    best: dict[int, tuple] = {}  # region -> value, piece, exposure time
    for i, (region, name, fields, _, chosen, x) in enumerate(curves):
        exptime_s = np.max(np.asarray(exptimes_s[name])[fields])
        value = np.interp(exptime_s, x, detected[chosen])
        if exptime_s > 0 and exptime_s >= x[0] and value > best.get(region, (0,))[0]:
            best[region] = value, i, exptime_s
    counted = np.zeros(len(curves))
    for _, i, exptime_s in best.values():
        counted[i] = 1
        *_, chosen, x = curves[i]
        k = min(max(np.searchsorted(x, exptime_s), 1), len(x) - 1)
        share = min(max((exptime_s - x[k - 1]) / (x[k] - x[k - 1]), 0), 1)
        weights[chosen.start + k - 1] = 1 - share
        weights[chosen.start + k] = share
    return counted, weights


def _longest_exposure(model, exptimes, exptimes_max):
    """Return an expression that can be as large as the largest exposure time."""
    if len(exptimes) == 1:
        return exptimes[0]
    # One of the fields is chosen, and the result is at most its exposure time.
    largest = float(np.max(exptimes_max))
    result = model.continuous_var(lb=0, ub=largest)
    chosen = model.binary_var_list(len(exptimes))
    model.add_constraint_(model.sum_vars_all_different(chosen) == 1)
    for e, w in zip(exptimes, chosen):
        model.add_constraint_(result <= e + largest * (1 - w))
    return result


def plan_efficiency(
    footprints: dict,
    exptimes_s: dict,
    exptime_pixel_s: dict,
    n_pixels: int,
    rtol: float = 0.0,
) -> np.ndarray:
    """
    Find the probability that a plan detects a source in each pixel.

    If several exposures contain the pixel, the most sensitive one counts: a
    source that another one detects is bright enough for this one too.

    Parameters
    ----------
    footprints
        Mission name -> list of the pixels of each field.
    exptimes_s
        Mission name -> exposure time of each field, in seconds; zero if it is
        not observed.
    exptime_pixel_s
        Mission name -> exposure times that detect the source in each pixel,
        in seconds (see `efficiency`).
    n_pixels
        Number of pixels.
    rtol
        Relative tolerance on the exposure times, for those of the solver.

    Returns
    -------
    :
        Probability for each pixel.
    """
    best = np.zeros(n_pixels)
    for name, fields in footprints.items():
        for pixels, exptime_s in zip(fields, exptimes_s[name]):
            if exptime_s > 0:
                found = efficiency(
                    exptime_pixel_s[name][pixels], exptime_s * (1 + rtol)
                )
                best[pixels] = np.maximum(best[pixels], found)
    return best


def detected_pixels(
    footprints: dict,
    exptimes_s: dict,
    exptime_pixel_s: dict,
    n_pixels: int,
    rtol: float = 0.0,
) -> np.ndarray:
    """
    Find the pixels where a plan can detect the source.

    See `plan_efficiency` for the parameters.

    Parameters
    ----------
    footprints, exptimes_s, exptime_pixel_s
        Pixels, exposure times, and exposure times that detect the source.
    n_pixels
        Number of pixels.
    rtol
        Relative tolerance on the exposure times.

    Returns
    -------
    :
        Boolean mask of the pixels.
    """
    return plan_efficiency(footprints, exptimes_s, exptime_pixel_s, n_pixels, rtol) > 0


class _Sequence:
    """
    Exposures of a telescope in order, to which fields can be added.

    The exposures are not frozen: a new one can shift the others within their
    observability windows. For this, the earliest and the latest start of each
    exposure are kept, given the order, the slews and the cadence.

    Parameters
    ----------
    windows
        Observability windows of each field, in seconds.
    slew_s
        Matrix of the slew times between fields, in seconds.
    visits
        Number of visits of each field.
    cadence_s
        Shortest time between the end of a visit and the start of the next.
    """

    def __init__(
        self, windows: list, slew_s: np.ndarray, visits: int, cadence_s: float
    ):
        self.windows = [sorted((float(b), float(e)) for b, e in w) for w in windows]
        self.gap_s = np.asarray(slew_s) + 1e-3  # margin for rounding
        self.visits = visits
        self.cadence_s = cadence_s
        self._set([], [])

    def _set(self, fields, exptimes_s):
        """Set the exposures, and find their earliest and latest starts."""
        n = len(fields)
        self.fields = np.asarray(fields, dtype=int)
        self.exptimes_s = np.asarray(exptimes_s, dtype=float)
        gaps = self.gap_s[self.fields[:-1], self.fields[1:]].tolist()
        self.earliest = np.empty(n)
        self.latest = np.empty(n)
        ready, seen = -np.inf, {}
        for i, (j, exptime_s) in enumerate(zip(fields, exptimes_s)):
            ready = max(ready, seen.get(j, -np.inf))
            start = next(
                max(b, ready)
                for b, e in self.windows[j]
                if max(b, ready) + exptime_s <= e
            )
            self.earliest[i] = start
            seen[j] = start + exptime_s + self.cadence_s
            if i < n - 1:
                ready = start + exptime_s + gaps[i]
        due, seen = np.inf, {}
        for i in range(n - 1, -1, -1):
            j, exptime_s = fields[i], exptimes_s[i]
            due = min(due, seen.get(j, np.inf))
            # The earliest start is a solution, up to rounding.
            start = max(
                (
                    min(e, due) - exptime_s
                    for b, e in self.windows[j]
                    if min(e, due) - exptime_s >= b
                ),
                default=self.earliest[i],
            )
            self.latest[i] = max(start, self.earliest[i])
            seen[j] = self.latest[i] - self.cadence_s
            if i > 0:
                due = self.latest[i] - gaps[i - 1]

    def _places(self, j, exptime_s, first, not_before):
        """Find where an exposure fits, from the best place to the worst."""
        n = len(self.fields)
        before = np.full(n + 1, not_before)
        after = np.full(n + 1, np.inf)
        detour = np.zeros(n + 1)
        if n > 0:
            gap = self.gap_s[j, self.fields]
            before[1:] = np.maximum(before[1:], self.earliest + self.exptimes_s + gap)
            after[:-1] = self.latest - gap
            detour[1:] += gap
            detour[:-1] += gap
            detour[1:-1] -= self.gap_s[self.fields[:-1], self.fields[1:]]
        start = np.full(n + 1, np.inf)
        for b, e in self.windows[j]:
            here = np.maximum(before, b)
            start = np.where((here + exptime_s <= e) & np.isinf(start), here, start)
        fits = start + exptime_s <= after
        fits[:first] = False
        fits &= np.isfinite(start)
        places = np.flatnonzero(fits)
        # Early exposures leave room for the next visits, and short detours leave
        # more time for the other fields. The weight is empirical.
        return places[np.argsort((start + 3 * detour)[places], kind="stable")]

    def add(self, j, exptime_s, max_tries=5):
        """
        Add all of the visits of a field, if they fit.

        For the visits after the first one, only `max_tries` places of the
        previous one are tried.
        """
        fields, exptimes_s = self.fields.tolist(), self.exptimes_s.tolist()
        if not self._add_visits(j, exptime_s, self.visits, 0, -np.inf, max_tries):
            return False
        if self._slews_fit():
            return True
        self._set(fields, exptimes_s)
        return False

    def _slews_fit(self):
        """
        Check the slews between all pairs of exposures.

        Those between consecutive exposures are enough if no slew is longer than
        a detour, but nothing guarantees this.
        """
        end = self.earliest + self.exptimes_s
        margin = self.earliest - end[:, np.newaxis]
        margin -= self.gap_s[np.ix_(self.fields, self.fields)] - 1e-4
        later = np.triu(self.fields[:, np.newaxis] != self.fields, k=1)
        return bool((margin[later] >= 0).all())

    def _add_visits(self, j, exptime_s, visits, first, not_before, max_tries):
        if visits == 0:
            return True
        fields, exptimes_s = self.fields.tolist(), self.exptimes_s.tolist()
        for i in self._places(j, exptime_s, first, not_before)[:max_tries].tolist():
            self._set(
                fields[:i] + [j] + fields[i:],
                exptimes_s[:i] + [exptime_s] + exptimes_s[i:],
            )
            not_before = self.earliest[i] + exptime_s + self.cadence_s
            if self._add_visits(j, exptime_s, visits - 1, i + 1, not_before, max_tries):
                return True
            self._set(fields, exptimes_s)
        return False

    def centers(self, n_fields):
        """Return the center of each exposure, shape (fields, visits)."""
        times = np.full((n_fields, self.visits), np.nan)
        visit = np.zeros(n_fields, dtype=int)
        for j, start, exptime_s in zip(self.fields, self.earliest, self.exptimes_s):
            times[j, visit[j]] = start + 0.5 * exptime_s
            visit[j] += 1
        return times


def _exptime_levels(eps, prob, exptime_min_s, exptime_max_s, n=40):
    """Tabulate the detected probability of some pixels: exposure times, values."""
    knots = eps[(eps > exptime_min_s) & (eps < exptime_max_s)]
    if len(knots) > n:
        knots = np.quantile(knots, np.linspace(0, 1, n))
    exptimes = np.unique(
        np.concatenate(([exptime_min_s], knots, [max(exptime_max_s, exptime_min_s)]))
    )
    return exptimes, np.asarray([prob @ efficiency(eps, e) for e in exptimes])


def greedy_plan(
    footprints: dict,
    windows: dict,
    slew_s: dict,
    exptime_pixel_s: dict,
    field_max_s: dict,
    exptime_min_s: dict,
    prob: np.ndarray,
    visits: int = 1,
    cadence_s: float = 0.0,
    n_levels: int = 8,
    exponents: tuple[float, ...] = (0.0, 0.5, 1.0),
    prices: tuple[float, ...] = (0.1, 0.2, 0.4, 0.8, 1.6),
    max_fields: dict | None = None,
) -> tuple[dict, dict, float]:
    r"""
    Build a feasible plan, from which the solver starts.

    Fields are added one at a time, with one of `n_levels` exposure times. Each
    time, the choice maximizes the new detected probability divided by
    :math:`T^a`, where :math:`T` is the time that the field takes, or minus
    :math:`c T`, where :math:`c` is a price of the time of the telescope. A new
    field can shift the exposures that are already in the plan (`_Sequence`). The
    best plan among those of all of the `exponents` :math:`a` and `prices` is
    returned.

    Parameters
    ----------
    footprints
        Mission name -> list of the pixels of each field.
    windows
        Mission name -> observability windows of each field, in seconds.
    slew_s
        Mission name -> matrix of the slew times between fields, in seconds.
    exptime_pixel_s
        Mission name -> exposure time that detects the source in each pixel.
    field_max_s
        Mission name -> maximum exposure time of each field, in seconds.
    exptime_min_s
        Mission name -> minimum exposure time, in seconds.
    prob
        Probability of each pixel.
    visits
        Number of visits of each field.
    cadence_s
        Shortest time between the end of a visit and the start of the next.
    n_levels
        Number of exposure times to try for each field.
    exponents
        Values of :math:`a`.
    prices
        Values of :math:`c`, relative to a typical price of each telescope: the
        median probability that its best fields can detect, divided by an equal
        share of its time.
    max_fields
        Mission name -> maximum number of observed fields.

    Returns
    -------
    exptimes
        Mission name -> exposure time of each field, in seconds; zero if it is
        not observed.
    times
        Mission name -> center of each exposure, shape (fields, visits); NaN if
        the field is not observed.
    probability
        Probability detected by the plan.
    """
    plans = _greedy_plans(
        footprints,
        windows,
        slew_s,
        exptime_pixel_s,
        field_max_s,
        exptime_min_s,
        prob,
        visits,
        cadence_s,
        n_levels,
        exponents,
        prices,
        max_fields,
    )
    return max(plans, key=lambda plan: plan[2])


def _greedy_plans(
    footprints,
    windows,
    slew_s,
    exptime_pixel_s,
    field_max_s,
    exptime_min_s,
    prob,
    visits=1,
    cadence_s=0.0,
    n_levels=8,
    exponents=(0.0, 0.5, 1.0),
    prices=(0.1, 0.2, 0.4, 0.8, 1.6),
    max_fields=None,
):
    """Yield the plan of each of the exponents and prices (see `greedy_plan`)."""
    # The exposure times to try: they detect equal shares of the field.
    candidates = []
    for name, fields in footprints.items():
        for j, pixels in enumerate(fields):
            eps = exptime_pixel_s[name][pixels]
            if eps.ndim == 2:
                levels = _exptime_levels(
                    eps, prob[pixels], exptime_min_s[name], field_max_s[name][j]
                )
                useful = prob[pixels] > 0
                for level in np.linspace(0, 1, n_levels + 1)[1:] * levels[1][-1]:
                    level = np.interp(level, levels[1], levels[0])
                    candidates.append(
                        (name, j, level, pixels[useful], efficiency(eps[useful], level))
                    )
                continue
            useful = (eps <= field_max_s[name][j]) & (prob[pixels] > 0)
            if not useful.any():
                continue
            pixels, eps = pixels[useful], np.maximum(eps[useful], exptime_min_s[name])
            order = np.argsort(eps)
            share = np.cumsum(prob[pixels[order]])
            wanted = np.linspace(0, 1, n_levels + 1)[1:] * share[-1]
            index = np.minimum(np.searchsorted(share, wanted), len(eps) - 1)
            for level in np.unique(eps[order][index]):
                found = pixels[eps <= level]
                candidates.append((name, j, float(level), found, np.ones(len(found))))

    def new_probability(candidate, reached):
        _, _, _, pixels, found = candidate
        return (prob[pixels] * np.maximum(found - reached[pixels], 0)).sum()

    duration = np.asarray([visits * c[2] for c in candidates])
    nothing = np.zeros(len(prob))
    first_gain = np.asarray([new_probability(c, nothing) for c in candidates])
    # The typical price of the time of each telescope.
    typical = np.zeros(len(candidates))
    names = np.asarray([c[0] for c in candidates])
    for name in np.unique(names):
        best_gain = {}
        for k in np.flatnonzero(names == name):
            j = candidates[k][1]
            best_gain[j] = max(best_gain.get(j, 0), first_gain[k])
        n = len(best_gain)
        if max_fields is not None:
            n = min(n, max_fields[name])
        if n == 0:
            continue
        span = np.concatenate([windows[name][j] for j in best_gain])
        gains = np.sort(list(best_gain.values()))[::-1][:n]
        typical[names == name] = np.median(gains) * n / np.ptp(span)

    for exponent, price in [(a, 0) for a in exponents] + [(0, c) for c in prices]:
        reached = np.zeros(len(prob))  # probability of detection in each pixel
        exptimes = {m: np.zeros(len(f)) for m, f in footprints.items()}
        plans = {
            m: _Sequence(windows[m], slew_s[m], visits, cadence_s) for m in footprints
        }
        cost = duration**exponent
        paid = price * typical * duration
        gain = first_gain.copy()
        alive = np.ones(len(candidates), dtype=bool)
        while alive.any():
            score = np.where(alive, gain / cost - paid, -1)
            k = int(np.argmax(score))
            if score[k] <= 0:
                break
            name, j, exptime_s, pixels, found = candidates[k]
            # The gains only decrease: update the best one before trusting it.
            current = new_probability(candidates[k], reached)
            if current < gain[k]:
                gain[k] = current
                continue
            alive[k] = False
            if exptimes[name][j] > 0 or (
                max_fields is not None
                and np.count_nonzero(exptimes[name]) >= max_fields[name]
            ):
                continue
            if not plans[name].add(j, exptime_s):
                continue
            exptimes[name][j] = exptime_s
            reached[pixels] = np.maximum(reached[pixels], found)
        probability = float(
            prob @ plan_efficiency(footprints, exptimes, exptime_pixel_s, len(prob))
        )
        times = {m: plans[m].centers(len(f)) for m, f in footprints.items()}
        yield exptimes, times, probability


def preselect_depth(
    footprints: dict,
    windows: dict,
    slew_matrix: Callable[[str, np.ndarray], np.ndarray],
    exptime_pixel_s: dict,
    field_max_s: dict,
    exptime_min_s: dict,
    prob: np.ndarray,
    max_fields: dict,
    visits: int = 1,
    cadence_s: float = 0.0,
    pool: int = 10,
) -> tuple[dict, dict]:
    """
    Preselect the candidate fields for an adaptive exposure time.

    The candidates of a mission are first the fields of a greedy plan of the
    whole network (`greedy_plan`), which accounts for the exposure times and
    for the time available to each telescope. The remaining places go to the
    fields with the most detectable probability: that of the pixels where this
    telescope can detect the source within the observability windows of the
    field.

    `greedy_plan` weighs the gain and the time in several ways, and each one
    gives a set of candidates. The probability of these plans says little about
    what the solver finds with their fields. So a new greedy plan is made with
    each set of candidates alone, and the set with the best new plan is selected.

    Parameters
    ----------
    footprints
        Mission name -> list of the pixels of each field.
    windows
        Mission name -> observability windows of each field, in seconds.
    slew_matrix
        Function of a mission name and of indices of fields, which returns the
        matrix of the slew times between these fields, in seconds.
    exptime_pixel_s
        Mission name -> exposure time that detects the source in each pixel.
    field_max_s
        Mission name -> maximum exposure time of each field, in seconds.
    exptime_min_s
        Mission name -> minimum exposure time, in seconds.
    prob
        Probability of each pixel.
    max_fields
        Mission name -> maximum number of fields to select.
    visits
        Number of visits of each field.
    cadence_s
        Shortest time between the end of a visit and the start of the next.
    pool
        The plan is made with the `pool` times `max_fields` fields of each
        mission that have the most detectable probability.

    Returns
    -------
    selected
        Mission name -> sorted indices of the selected fields.
    info
        ``plan_probability``, the probability detected by the greedy plan of the
        selected fields, and ``plan_fields``, its number of fields for each
        mission.
    """
    ranked = {}
    for name, fields in footprints.items():
        detectable = np.asarray(
            [
                (prob[pixels] * efficiency(exptime_pixel_s[name][pixels], max_s)).sum()
                for pixels, max_s in zip(fields, field_max_s[name])
            ]
        )
        order = np.argsort(-detectable, kind="stable")
        ranked[name] = order[detectable[order] > 0]
    pools = {name: rank[: pool * max_fields[name]] for name, rank in ranked.items()}
    slew_s = {name: slew_matrix(name, idx) for name, idx in pools.items()}

    def plan_inputs(chosen):
        """Build the arguments of `greedy_plan` for some fields of the pools."""
        fields = {name: pools[name][k] for name, k in chosen.items()}
        return (
            {name: [footprints[name][j] for j in idx] for name, idx in fields.items()},
            {name: [windows[name][j] for j in idx] for name, idx in fields.items()},
            {name: slew_s[name][np.ix_(k, k)] for name, k in chosen.items()},
            exptime_pixel_s,
            {name: field_max_s[name][idx] for name, idx in fields.items()},
            exptime_min_s,
            prob,
            visits,
            cadence_s,
        )

    everything = {name: np.arange(len(idx)) for name, idx in pools.items()}
    best: tuple | None = None
    seen = set()
    for exptimes, _, _ in _greedy_plans(  # type: ignore[misc]
        *plan_inputs(everything), max_fields=max_fields
    ):
        chosen = {}
        for name in pools:
            # The fields of the pool are ranked.
            planned = np.flatnonzero(exptimes[name] > 0)
            others = np.flatnonzero(exptimes[name] == 0)
            chosen[name] = np.sort(
                np.concatenate((planned, others[: max_fields[name] - len(planned)]))
            )
        key = tuple(tuple(k.tolist()) for k in chosen.values())
        if key in seen:
            continue
        seen.add(key)
        exptimes, _, probability = greedy_plan(*plan_inputs(chosen))
        if best is None or probability > best[2]:
            best = chosen, exptimes, probability
    assert best is not None  # there is at least one plan
    chosen, exptimes, probability = best
    selected = {name: np.sort(pools[name][k]).astype(int) for name, k in chosen.items()}
    plan_fields = {name: int(np.count_nonzero(e)) for name, e in exptimes.items()}
    return selected, {"plan_probability": probability, "plan_fields": plan_fields}
