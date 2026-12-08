"""Preselection variants compared in the overlap benchmark.

``default`` is the production code (``m4opt._cli._preselection``). The other
entries are the earlier definitions and the trials described in
``OVERLAP_CONTEXT.md``, kept here only to reproduce the results.

Each variant is ``select(pix_prob, fps, max_fields, nside, w) -> (selected,
info)`` with the same conventions as :func:`preselect`.
"""

import heapq
import time

import numpy as np

from m4opt._cli._preselection import (
    BETA_PER_WEIGHT,
    HoleAwareGreedy,
    _Morphology,
    hole_radius,
    preselect,
)


# --------------------------------------------------------------------------
# Monotone gains, lazy greedy (baselines and trials 1-3)
# --------------------------------------------------------------------------
class LazyGreedy:
    """Lazy greedy on a gain that never increases when tiles are added."""

    def __init__(self, pix_prob, fps, nside, w):
        self.p = np.asarray(pix_prob, dtype=float)
        self.fps = fps
        self.w = w
        self.morph = _Morphology(nside, len(self.p))
        self.counts = np.zeros(len(self.p), dtype=np.int32)

    def gain(self, name, i):
        raise NotImplementedError

    def on_select(self, name, i):
        pass

    def split(self, name, i):
        fp = self.fps[name][i]
        p, old = self.p[fp], self.counts[fp] > 0
        return fp, p, old

    def run(self, max_fields):
        names = list(self.fps)
        selected = {n: [] for n in names}
        new_mass = {n: [] for n in names}
        heap = [
            (-self.gain(n, i), n, i) for n in names for i in range(len(self.fps[n]))
        ]
        heapq.heapify(heap)
        version, gain_version = 0, {}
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
        return selected, new_mass


class Old(LazyGreedy):
    """Original definition: ``new + w * covered`` (w=1: independent picks)."""

    def gain(self, name, i):
        _, p, old = self.split(name, i)
        return p[~old].sum() + self.w * p[old].sum()


class Cap(Old):
    """Trials 1/3: ``new + w * min(covered, lam * new)``."""

    lam = 1.0

    def gain(self, name, i):
        _, p, old = self.split(name, i)
        new = p[~old].sum()
        return new + self.w * min(p[old].sum(), self.lam * new)


def _depth(morph, fp, rim_px):
    """Erosion depth of each pixel of ``fp``, capped at ``rim_px``."""
    import healpy as hp

    mask = morph.mask
    nb = hp.get_all_neighbours(morph.nside, fp, nest=True)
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


class Current(LazyGreedy):
    """Previous version (commit c9721d5): gap-aware edge recount."""

    capped = False

    def __init__(self, *args):
        super().__init__(*args)
        n, fps = len(self.p), self.fps
        self.edgeness = np.zeros(n, dtype=np.float32)
        L_ref = np.percentile(
            [np.sqrt(len(fp)) for fl in fps.values() for fp in fl], 25
        )
        self.R = max(1, int(0.25 * L_ref))
        self.cand_edge = {}
        for name, fl in fps.items():
            self.cand_edge[name] = []
            for fp in fl:
                rim = min(self.R, max(1, int(0.35 * np.sqrt(len(fp)))))
                x = np.clip(_depth(self.morph, fp, rim) / rim, 0, 1)
                self.cand_edge[name].append(((1.0 - x) ** 2.0).astype(np.float32))
        self.open_ = np.zeros(n, bool)
        for fl in fps.values():
            for fp in fl:
                self.open_[fp] = True
        self.near_open = np.ones(n, bool)

    def gain(self, name, i):
        fp, p, old = self.split(name, i)
        fo = fp[old]
        bonus = (p[old] * self.edgeness[fo] * self.near_open[fo]).sum()
        new = p[~old].sum()
        return new + self.w * (min(bonus, new) if self.capped else bonus)

    def on_select(self, name, i):
        fp, R, morph = self.fps[name][i], self.R, self.morph
        e = self.cand_edge[name][i]
        self.edgeness[fp] = np.where(
            self.counts[fp] == 0, e, np.minimum(self.edgeness[fp], e)
        )
        self.open_[fp] = False
        self.near_open[morph.dilate(fp, R)] = False
        S = morph.dilate(fp, 2 * R)
        O = S[self.open_[S]]
        if O.size:
            self.near_open[morph.dilate(O, R)] = True


class CapCurrent(Current):
    """Trial 1: bonus of ``current`` capped by the new mass."""

    capped = True


class Dist(LazyGreedy):
    """Trial 2: recount weighted by the distance to the nearest open pixel."""

    capped = False

    def __init__(self, *args):
        super().__init__(*args)
        widths = [np.sqrt(len(fp)) for fl in self.fps.values() for fp in fl]
        self.R = max(1, round(0.5 * np.percentile(widths, 25)))
        self.open_ = np.zeros(len(self.p), bool)
        for fl in self.fps.values():
            for fp in fl:
                self.open_[fp] = True
        self.weight = np.ones(len(self.p), dtype=np.float32)

    def gain(self, name, i):
        fp, p, old = self.split(name, i)
        new = p[~old].sum()
        bonus = (p[old] * self.weight[fp[old]]).sum()
        return new + self.w * (min(bonus, new) if self.capped else bonus)

    def on_select(self, name, i):
        fp, R, morph = self.fps[name][i], self.R, self.morph
        self.open_[fp] = False
        region = morph.dilate(fp, R + 1)
        S = morph.dilate(fp, 2 * R + 1)
        O = S[self.open_[S]]
        d = np.full(len(self.p), R + 1, dtype=np.int16)
        if O.size:
            # BFS layers from the open pixels, up to R steps
            layers, sizes = morph.dilate(O, R, layers=True)
            for k in range(1, R + 1):
                d[layers[sizes[k - 1] : sizes[k]]] = k
        x = np.clip((d[region] - 1) / R, 0, 1)
        w = (1 - x).astype(np.float32)
        w[d[region] > R] = 0
        self.weight[region] = np.minimum(self.weight[region], w)


class CapDist(Dist):
    capped = True


# --------------------------------------------------------------------------
# Hole-aware gains (trials 4-6, production)
# --------------------------------------------------------------------------
class HoleOnly(HoleAwareGreedy):
    """Trial 4: hole bonus without the created-hole penalty."""

    def exact(self, c):
        return self.bound(c)


def _timed(cls, pix_prob, fps, max_fields, nside, *args):
    t0 = time.perf_counter()
    if not any(len(fl) for fl in fps.values()):
        return {n: [] for n in fps}, {
            "runtime_s": 0.0,
            "new_mass": {n: [] for n in fps},
        }
    selected, new_mass = cls(pix_prob, fps, nside, *args).run(max_fields)
    info = {"runtime_s": time.perf_counter() - t0, "new_mass": new_mass}
    return {n: sorted(s) for n, s in selected.items()}, info


def _lazy(cls, **attrs):
    if attrs:
        cls = type(cls.__name__, (cls,), attrs)
    return lambda p, fps, mf, nside, w: _timed(cls, p, fps, mf, nside, w)


def _hole(cls, beta_scale, rho=0.5):
    return lambda p, fps, mf, nside, w: _timed(
        cls, p, fps, mf, nside, beta_scale * w, hole_radius(fps, rho)
    )


def tile(p, fps, mf, nside, w):
    """Independent top-N fields per mission, as ``m4opt schedule``."""
    out = {}
    for n, fl in fps.items():
        mass = np.array([p[fp].sum() for fp in fl])
        out[n] = sorted(np.argsort(-mass, kind="stable")[: mf[n]].tolist())
    return out, {"runtime_s": 0.0, "new_mass": None}


VARIANTS = {
    "default": lambda p, fps, mf, nside, w: preselect(p, fps, mf, nside, w),
    "tile": tile,
    "old": _lazy(Old),
    "current": _lazy(Current),
    "cap": _lazy(Cap),
    **{f"cap{lam:g}": _lazy(Cap, lam=lam) for lam in (1.5, 2.0, 3.0, 5.0)},
    "capcur": _lazy(CapCurrent),
    "dist": _lazy(Dist),
    "capdist": _lazy(CapDist),
    "hole": _hole(HoleOnly, 1.0),
    **{f"hole{b:g}": _hole(HoleOnly, b) for b in (2.0, 4.0)},
    **{f"holer{rho:g}": _hole(HoleOnly, 1.0, rho) for rho in (0.25, 0.75, 1.0)},
    "holec": _hole(HoleAwareGreedy, 1.0),
}
assert BETA_PER_WEIGHT == 0.375  # "default" == "holec" with w * 0.375
