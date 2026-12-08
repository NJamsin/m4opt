"""Joint greedy preselection of candidate fields for ``schedule-network``.

The functions here only see HEALPix pixel indices (NESTED ordering) and
pixel probabilities, so they can be benchmarked without building missions
(see ``benchmarks/overlap``).
"""

import heapq
import time

import healpy as hp
import numpy as np

__all__ = ["coverage_diagnostics", "preselect", "DEFAULT_VARIANT", "VARIANTS"]


class _Morphology:
    """Pixel-graph morphology on a NESTED HEALPix grid (8-neighbourhood)."""

    def __init__(self, nside, npix):
        self.nside = nside
        self.mask = np.zeros(npix, dtype=bool)  # scratch, all False between calls
        self.mark = np.zeros(npix, dtype=np.int32)  # scratch for dedup

    def unique(self, idx):
        """Distinct values of ``idx`` (unordered), in O(n) without sorting."""
        idx = np.asarray(idx, dtype=np.int64)
        pos = np.arange(len(idx), dtype=np.int32)
        self.mark[idx] = pos
        return idx[self.mark[idx] == pos]

    def neighbours(self, idx):
        nb = hp.get_all_neighbours(self.nside, idx, nest=True)
        return nb

    def dilate(self, idx, r, layers=False):
        """Pixels within ``r`` steps of ``idx`` (including ``idx``).

        The result is ordered by distance; with ``layers=True`` the cumulative
        sizes of the layers (distance 0, 1, ...) are also returned, so that
        ``res[:sizes[k]]`` is the dilation by ``k``.
        """
        idx = self.unique(idx)
        mask = self.mask
        mask[idx] = True
        frontier, out = idx, [idx]
        for _ in range(r):
            if frontier.size == 0:
                break
            nb = self.neighbours(frontier).ravel()
            nb = nb[nb >= 0]
            nb = nb[~mask[nb]]
            if nb.size == 0:
                break
            nb = self.unique(nb)
            mask[nb] = True
            out.append(nb)
            frontier = nb
        res = np.concatenate(out)
        mask[res] = False
        if layers:
            sizes = np.cumsum([len(o) for o in out])
            pad = np.full(max(0, r + 1 - len(sizes)), sizes[-1])
            return res, np.concatenate([sizes, pad]).astype(np.int64)
        return res

    def closure(self, idx, r):
        """Morphological closing (dilation then erosion, radius ``r``)."""
        idx = self.unique(idx)
        if r <= 0 or idx.size == 0:
            return idx
        dil = self.dilate(idx, r)
        mask = self.mask
        mask[dil] = True
        nb = self.neighbours(dil).ravel()
        nb = nb[nb >= 0]
        shell = self.unique(nb[~mask[nb]])  # pixels at distance 1 outside
        mask[dil] = False
        if shell.size == 0:
            return dil
        # Erosion by r removes the pixels within r steps of the complement,
        # i.e. within r steps of its shell.
        removed = self.dilate(shell, r)
        mask[removed] = True
        res = dil[~mask[dil]]
        mask[removed] = False
        return res

    def depth(self, fp, rim_px):
        """Erosion depth of each pixel of ``fp``, capped at ``rim_px``."""
        mask = self.mask
        nb = self.neighbours(fp)
        valid = nb >= 0
        mask[fp] = True
        depth = np.full(len(fp), rim_px, dtype=np.int16)
        alive = np.ones(len(fp), dtype=bool)
        for k in range(rim_px):
            inside = mask[np.where(valid, nb, 0)] & valid
            edge = alive & ~inside.all(axis=0)
            if not edge.any():
                break
            depth[edge] = k
            alive &= ~edge
            mask[fp[edge]] = False
        mask[fp] = False
        return depth


class _Greedy:
    """Lazy-greedy selection with a pluggable gain.

    Subclasses define :meth:`gain` and optionally :meth:`on_select`. The gain
    of a candidate must never increase when tiles are added, so that a stale
    heap key is always an upper bound (exact lazy greedy).
    """

    def __init__(self, pix_prob, fps, nside, overlap_weight):
        self.p = np.asarray(pix_prob, dtype=float)
        self.fps = fps
        self.w = overlap_weight
        self.morph = _Morphology(nside, len(self.p))
        self.counts = np.zeros(len(self.p), dtype=np.int32)

    def setup(self):
        pass

    def gain(self, name, i):
        raise NotImplementedError

    def on_select(self, name, i):
        pass

    def run(self, max_fields):
        self.setup()
        names = list(self.fps)
        selected = {n: [] for n in names}
        new_mass = {n: [] for n in names}
        heap = []
        for name in names:
            for i in range(len(self.fps[name])):
                heapq.heappush(heap, (-self.gain(name, i), name, i))
        version = 0
        gain_version = {}
        full = {n for n in names if max_fields[n] <= 0}
        while heap and len(full) < len(names):
            neg_gain, name, i = heapq.heappop(heap)
            if name in full:
                continue
            if gain_version.get((name, i), -1) != version:
                gain_version[(name, i)] = version
                heapq.heappush(heap, (-self.gain(name, i), name, i))
                continue
            if -neg_gain <= 0:
                break
            fp = self.fps[name][i]
            selected[name].append(i)
            new_mass[name].append(float(self.p[fp][self.counts[fp] == 0].sum()))
            self.on_select(name, i)
            self.counts[fp] += 1
            version += 1
            if len(selected[name]) >= max_fields[name]:
                full.add(name)
        self.iterations = version
        self.new_mass = new_mass
        return selected


class _Old(_Greedy):
    """Plain recount: ``new + w * covered``."""

    def gain(self, name, i):
        fp = self.fps[name][i]
        p, old = self.p[fp], self.counts[fp] > 0
        return p[~old].sum() + self.w * p[old].sum()


class _Current(_Greedy):
    """Gap-aware edge recount (``edgeness * near_open``), commit c9721d5."""

    reach_frac = 0.25
    gamma = 2.0

    def setup(self):
        fps, morph = self.fps, self.morph
        n = len(self.p)
        self.edgeness = np.zeros(n, dtype=np.float32)
        sizes = np.array([np.sqrt(len(fp)) for fl in fps.values() for fp in fl])
        L_ref = np.percentile(sizes, 25)
        self.rim_px = self.R = max(1, int(self.reach_frac * L_ref))

        def tile_rim(fp):
            return min(self.rim_px, max(1, int(0.35 * np.sqrt(len(fp)))))

        def sensitivity(depth, rim_px, gamma):
            x = np.clip(depth / rim_px, 0, 1)
            return ((1.0 - x) ** gamma).astype(np.float32)

        self.cand_edge = {}
        for name, fl in fps.items():
            rims = [tile_rim(fp) for fp in fl]
            self.cand_edge[name] = [
                sensitivity(morph.depth(fp, r), r, self.gamma)
                for fp, r in zip(fl, rims)
            ]
        cand_union = np.zeros(n, bool)
        for fl in fps.values():
            for fp in fl:
                cand_union[fp] = True
        self.open_ = cand_union
        self.near_open = np.ones(n, bool)

    def gain(self, name, i):
        fp = self.fps[name][i]
        p, old = self.p[fp], self.counts[fp] > 0
        fo = fp[old]
        bonus = (p[old] * self.edgeness[fo] * self.near_open[fo]).sum()
        return p[~old].sum() + self.w * bonus

    def on_select(self, name, i):
        fp = self.fps[name][i]
        e = self.cand_edge[name][i]
        self.edgeness[fp] = np.where(
            self.counts[fp] == 0, e, np.minimum(self.edgeness[fp], e)
        )
        R, morph = self.R, self.morph
        self.open_[fp] = False
        self.near_open[morph.dilate(fp, R)] = False
        S = morph.dilate(fp, 2 * R)
        O = S[self.open_[S]]
        if O.size:
            self.near_open[morph.dilate(O, R)] = True


class _Cap(_Old):
    """Recount capped by the new mass: ``new + w * min(covered, lam * new)``.

    A fully stacked tile (new = 0) is worth 0, whatever the tile sizes; a tile
    that fills a hole is worth at most ``(1 + w) * new``. Both terms only
    decrease when tiles are added, so the gain stays monotone. With
    ``lam > 1`` it is still monotone for ``w <= 1``: while the cap is not
    reached the gain is ``(1 - w) new + w (new + covered)``, then
    ``(1 + w lam) new``.
    """

    lam = 1.0

    def gain(self, name, i):
        fp = self.fps[name][i]
        p, old = self.p[fp], self.counts[fp] > 0
        new = p[~old].sum()
        return new + self.w * min(p[old].sum(), self.lam * new)


class _CapCurrent(_Current):
    """Gap-aware edge bonus of ``current``, capped by the new mass."""

    def gain(self, name, i):
        fp = self.fps[name][i]
        p, old = self.p[fp], self.counts[fp] > 0
        fo = fp[old]
        bonus = (p[old] * self.edgeness[fo] * self.near_open[fo]).sum()
        new = p[~old].sum()
        return new + self.w * min(bonus, new)


class _Dist(_Greedy):
    """Recount weighted by the distance to the nearest open pixel.

    ``open`` = candidate union minus covered pixels (only shrinks), ``d`` =
    steps from a covered pixel to the nearest open pixel, weight
    ``max(0, 1 - (d - 1) / R) ** gamma``; ``d`` only grows, so the gain is
    monotone. ``R = reach_frac * L_ref`` with ``L_ref`` the 25th percentile
    of the candidate widths in pixels.
    """

    reach_frac = 0.5
    gamma = 1.0
    capped = False

    def setup(self):
        n = len(self.p)
        widths = np.array([np.sqrt(len(fp)) for fl in self.fps.values() for fp in fl])
        self.R = max(1, int(round(self.reach_frac * np.percentile(widths, 25))))
        self.open_ = np.zeros(n, bool)
        for fl in self.fps.values():
            for fp in fl:
                self.open_[fp] = True
        self.weight = np.ones(n, dtype=np.float32)  # only read on covered pixels

    def gain(self, name, i):
        fp = self.fps[name][i]
        p, old = self.p[fp], self.counts[fp] > 0
        new = p[~old].sum()
        bonus = (p[old] * self.weight[fp[old]]).sum()
        if self.capped:
            bonus = min(bonus, new)
        return new + self.w * bonus

    def on_select(self, name, i):
        fp = self.fps[name][i]
        R, morph, mask = self.R, self.morph, self.morph.mask
        self.open_[fp] = False
        region = morph.dilate(fp, R + 1)
        S = morph.dilate(fp, 2 * R + 1)
        O = S[self.open_[S]]
        d = np.full(len(self.p), R + 1, dtype=np.int16)  # scratch on region only
        if O.size:
            mask[O] = True
            frontier, k = O, 0
            seen = [O]
            while frontier.size and k < R:
                k += 1
                nb = morph.neighbours(frontier).ravel()
                nb = np.unique(nb[nb >= 0])
                nb = nb[~mask[nb]]
                mask[nb] = True
                seen.append(nb)
                d[nb] = k
                frontier = nb
            mask[np.concatenate(seen)] = False
        x = np.clip((d[region] - 1) / R, 0, 1)
        w = ((1 - x) ** self.gamma).astype(np.float32)
        w[d[region] > R] = 0
        self.weight[region] = np.minimum(self.weight[region], w)


class _CapDist(_Dist):
    capped = True


class _Hole(_Greedy):
    """Hole-aware gain: ``new + beta * (new mass inside current holes)``.

    Holes are the pixels of the closure (radius ``r = rho * smallest
    candidate width``) of the covered area that are not covered. The gain is
    not monotone (a pixel becomes a hole when its neighbours get covered), so
    instead of lazy greedy every candidate that intersects the region where
    holes may have changed is re-evaluated after each pick: the heap never
    holds a stale key, the selection is the exact greedy one.
    ``beta = overlap_weight * beta_scale``.
    """

    rho = 0.5
    beta_scale = 1.0

    def setup(self):
        widths = [np.sqrt(len(fp)) for fl in self.fps.values() for fp in fl]
        self.r = max(1, int(round(self.rho * min(widths)))) if widths else 1
        self.beta = self.w * self.beta_scale
        self.hole = np.zeros(len(self.p), bool)
        # pixel -> candidates (CSR), candidates numbered globally
        self.keys = [(n, i) for n, fl in self.fps.items() for i in range(len(fl))]
        pix = np.concatenate([self.fps[n][i] for n, i in self.keys])
        cid = np.repeat(np.arange(len(self.keys)), [len(self.fps[n][i]) for n, i in self.keys])
        order = np.argsort(pix, kind="stable")
        self.pix_sorted, self.cid_sorted = pix[order], cid[order]

    def candidates_touching(self, region):
        lo = np.searchsorted(self.pix_sorted, region, "left")
        hi = np.searchsorted(self.pix_sorted, region, "right")
        n = hi - lo
        start = np.repeat(lo - np.cumsum(n) + n, n)
        idx = start + np.arange(n.sum())
        return np.unique(self.cid_sorted[idx])

    def gain(self, name, i):
        fp = self.fps[name][i]
        p, new = self.p[fp], self.counts[fp] == 0
        return p[new].sum() + self.beta * p[new & self.hole[fp]].sum()

    def update_holes(self, fp):
        r, morph = self.r, self.morph
        local, sizes = morph.dilate(fp, 4 * r, layers=True)
        window = local[: sizes[2 * r]]
        cov = local[self.counts[local] > 0]
        closed = morph.closure(cov, r)
        inside = np.zeros(len(self.p), bool)
        inside[closed] = True
        self.hole[window] = inside[window] & (self.counts[window] == 0)
        return window

    def run(self, max_fields):
        self.setup()
        names = list(self.fps)
        selected = {n: [] for n in names}
        new_mass = {n: [] for n in names}
        stamp = np.zeros(len(self.keys), dtype=np.int64)
        heap = [(-self.gain(n, i), 0, c, n, i) for c, (n, i) in enumerate(self.keys)]
        heapq.heapify(heap)
        full = {n for n in names if max_fields[n] <= 0}
        version = 0
        while heap and len(full) < len(names):
            neg_gain, st, c, name, i = heapq.heappop(heap)
            if st != stamp[c] or name in full:
                continue
            if -neg_gain <= 0:
                break
            fp = self.fps[name][i]
            selected[name].append(i)
            new_mass[name].append(float(self.p[fp][self.counts[fp] == 0].sum()))
            self.counts[fp] += 1
            window = self.update_holes(fp)
            version += 1
            stamp[c] = -1  # never re-selected
            for c2 in self.candidates_touching(window):
                if stamp[c2] < 0:
                    continue
                n2, i2 = self.keys[c2]
                if n2 in full:
                    continue
                stamp[c2] = version
                heapq.heappush(heap, (-self.gain(n2, i2), version, c2, n2, i2))
            if len(selected[name]) >= max_fields[name]:
                full.add(name)
        self.iterations = version
        self.new_mass = new_mass
        return selected


class _HoleCreate(_Hole):
    """``hole`` minus the probability of the holes the tile would create.

    ``gain = new + beta * (new mass in holes - mass of new holes)``, the first
    order change of ln S. ``new + beta * new_in_holes`` is an upper bound of
    the gain, kept exact in the heap as in :class:`_Hole`; the penalty (one
    local closure) is only computed for candidates whose bound exceeds the
    best exact gain found so far for the current pick.
    """

    def exact(self, name, i):
        fp = self.fps[name][i]
        r, morph = self.r, self.morph
        local, sizes = morph.dilate(fp, 4 * r, layers=True)
        window = local[: sizes[2 * r]]
        cov = local[(self.counts[local] > 0) | (np.arange(len(local)) < len(fp))]
        closed = morph.closure(cov, r)
        mask = morph.mask
        mask[closed] = True
        w_in = window[mask[window]]
        mask[closed] = False
        mask[fp] = True
        created = w_in[(self.counts[w_in] == 0) & ~mask[w_in] & ~self.hole[w_in]]
        mask[fp] = False
        return self.gain(name, i) - self.beta * self.p[created].sum()

    def run(self, max_fields):
        self.setup()
        names = list(self.fps)
        selected = {n: [] for n in names}
        new_mass = {n: [] for n in names}
        stamp = np.zeros(len(self.keys), dtype=np.int64)
        heap = [(-self.gain(n, i), 0, c) for c, (n, i) in enumerate(self.keys)]
        heapq.heapify(heap)
        full = {n for n in names if max_fields[n] <= 0}
        version = 0
        self.n_exact = 0
        # exact(c) only depends on counts and holes within dilate(fp_c, 4r);
        # a pick changes them within dilate(fp, 2r), so it invalidates the
        # candidates that touch dilate(fp, 6r).
        cache = {}
        while heap and len(full) < len(names):
            best, best_c, popped = -np.inf, None, []
            while heap:
                neg_bound, st, c = heap[0]
                if st != stamp[c] or self.keys[c][0] in full:
                    heapq.heappop(heap)
                    continue
                if -neg_bound <= best:
                    break
                heapq.heappop(heap)
                popped.append((neg_bound, st, c))
                g = cache.get(c)
                if g is None:
                    g = cache[c] = self.exact(*self.keys[c])
                    self.n_exact += 1
                if g > best:
                    best, best_c = g, c
            if best_c is None or best <= 0:
                break
            for item in popped:
                if item[2] != best_c:
                    heapq.heappush(heap, item)
            name, i = self.keys[best_c]
            fp = self.fps[name][i]
            selected[name].append(i)
            new_mass[name].append(float(self.p[fp][self.counts[fp] == 0].sum()))
            self.counts[fp] += 1
            window = self.update_holes(fp)
            version += 1
            stamp[best_c] = -1
            for c2 in self.candidates_touching(self.morph.dilate(fp, 6 * self.r)):
                cache.pop(c2, None)
            for c2 in self.candidates_touching(window):
                if stamp[c2] < 0 or self.keys[c2][0] in full:
                    continue
                stamp[c2] = version
                heapq.heappush(heap, (-self.gain(*self.keys[c2]), version, c2))
            if len(selected[name]) >= max_fields[name]:
                full.add(name)
        self.iterations = version
        self.new_mass = new_mass
        return selected


class _Default(_HoleCreate):
    """Default gain of ``schedule-network``: ``holec`` with beta = 0.375 w.

    Tuned on toy square-FoV missions (``benchmarks/overlap``): with the
    default ``overlap_weight = 1`` it keeps E >= 0.98 with a near-maximal
    S; ``overlap_weight = 0`` is the plain greedy on new probability.
    """

    beta_scale = 0.375


DEFAULT_VARIANT = "default"

VARIANTS = {
    "default": _Default,
    "holec": _HoleCreate,
    "hole": _Hole,
    **{
        f"hole{b:g}": type(f"_Hole{b:g}", (_Hole,), {"beta_scale": b})
        for b in (2.0, 4.0)
    },
    **{
        f"holer{rho:g}": type(f"_HoleR{rho:g}", (_Hole,), {"rho": rho})
        for rho in (0.25, 0.75, 1.0)
    },
    "old": _Old,
    "current": _Current,
    "cap": _Cap,
    "capcur": _CapCurrent,
    "dist": _Dist,
    "capdist": _CapDist,
    **{
        f"cap{lam:g}": type(f"_Cap{lam:g}", (_Cap,), {"lam": lam})
        for lam in (1.5, 2.0, 3.0, 5.0)
    },
}


def preselect(pix_prob, fps, max_fields, nside, overlap_weight, variant=DEFAULT_VARIANT):
    """Jointly preselect candidate fields of several missions.

    Parameters
    ----------
    pix_prob : array
        Probability of each NESTED HEALPix pixel.
    fps : dict
        Mission name -> list of footprints (arrays of pixel indices).
    max_fields : dict
        Mission name -> maximum number of fields to preselect.
    nside : int
        HEALPix resolution of ``pix_prob``.
    overlap_weight : float
        Weight of the overlap term, between 0 and 1.
    variant : str
        Gain definition, a key of ``VARIANTS``.

    Returns
    -------
    selected : dict
        Mission name -> sorted list of selected candidate indices.
    info : dict
        Iterations, runtime, and new probability brought by each pick.
    """
    t0 = time.perf_counter()
    if not any(len(fl) for fl in fps.values()):
        empty = {n: [] for n in fps}
        info = {"iterations": 0, "runtime_s": 0.0, "new_mass": empty, "order": empty}
        return dict(empty), info
    greedy = VARIANTS[variant](pix_prob, fps, nside, overlap_weight)
    selected = greedy.run(max_fields)
    info = {
        "iterations": greedy.iterations,
        "runtime_s": time.perf_counter() - t0,
        "new_mass": greedy.new_mass,
        "order": {n: list(s) for n, s in selected.items()},
    }
    return {n: sorted(s) for n, s in selected.items()}, info


def coverage_diagnostics(pix_prob, fps, selected, nside, radius_px, new_mass=None):
    """Coverage and hole diagnostics of a preselection.

    Holes are the pixels of the morphological closure (radius ``radius_px``)
    of the covered area that are not covered. They are split into reachable
    holes (inside the union of all candidates) and structural ones.

    Parameters
    ----------
    pix_prob : array
        Probability of each NESTED HEALPix pixel.
    fps : dict
        Mission name -> list of candidate footprints.
    selected : dict
        Mission name -> selected candidate indices.
    nside : int
        HEALPix resolution.
    radius_px : int
        Closure radius in pixels.
    new_mass : dict, optional
        Mission name -> new probability of each pick, in selection order. When
        given, reachable holes are split into holes that some unselected
        candidate could fill with more new probability than the weakest pick
        of its mission (``hole_mass_worth``) and the rest.

    Returns
    -------
    dict
        Probability masses and pixel counts.
    """
    p = np.asarray(pix_prob, dtype=float)
    n = len(p)
    counts = np.zeros(n, dtype=np.int32)
    cand_union = np.zeros(n, bool)
    for name, fl in fps.items():
        for fp in fl:
            cand_union[fp] = True
        for i in selected[name]:
            counts[fl[i]] += 1
    covered = counts > 0
    morph = _Morphology(nside, n)
    closed = morph.closure(np.flatnonzero(covered), radius_px)
    hole = np.zeros(n, bool)
    hole[closed] = True
    hole &= ~covered
    reach = hole & cand_union
    out = {
        "p_union": float(p[covered].sum()),
        "p_redundant": float((p * np.maximum(counts - 1, 0)).sum()),
        "hole_mass_reachable": float(p[reach].sum()),
        "hole_mass_structural": float(p[hole & ~cand_union].sum()),
        "hole_npix_reachable": int(reach.sum()),
        "hole_npix_structural": int((hole & ~cand_union).sum()),
        "n_selected": {k: len(v) for k, v in selected.items()},
    }
    if new_mass is not None:
        worth = np.zeros(n, bool)
        for name, fl in fps.items():
            if not new_mass[name]:
                continue
            threshold = min(new_mass[name])
            chosen = set(selected[name])
            for i, fp in enumerate(fl):
                if i in chosen or not reach[fp].any():
                    continue
                if p[fp][~covered[fp]].sum() >= threshold:
                    worth[fp[reach[fp]]] = True
        out["hole_mass_worth"] = float(p[worth].sum())
    return out
