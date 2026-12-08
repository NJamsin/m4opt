"""Figures of ``result_page.html`` (written to ``figures/``).

Usage::

    python make_figures.py
"""

from pathlib import Path

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import bench
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from variants import VARIANTS

from m4opt._cli._preselection import (
    BETA_PER_WEIGHT,
    HoleAwareGreedy,
    _Morphology,
    coverage_diagnostics,
    hole_radius,
)

OUT = Path(__file__).parent / "figures"
NSIDE = 256
# Validation case shown on the page
CASE = {"map": "GRB261201a.fit", "family": "toy", "k": 1.1, "rot": 1, "budget": 1}

# class value -> colour
CLASSES = [
    (-2, "#d62728", "structural hole"),
    (-1, "#ff9f1c", "reachable hole"),
    (0, "#e6e6e6", "candidate area"),
    (1, "#9ecae1", "covered once"),
    (2, "#4292c6", "covered twice"),
    (3, "#08306b", "covered 3+ times"),
]


def load(case):
    prob = bench.load_map(case["map"], NSIDE)
    fps = bench.case_footprints(
        case["map"], case["family"], case["k"], case["rot"], NSIDE, prob
    )
    budget = bench.FAMILIES[case["family"]][0]
    max_fields = {n: budget[n] * case["budget"] for n in fps}
    return prob, fps, max_fields


def class_map(prob, fps, selected, r):
    counts = np.zeros(len(prob), int)
    cand = np.zeros(len(prob), bool)
    for n, fl in fps.items():
        for fp in fl:
            cand[fp] = True
        for i in selected[n]:
            counts[fl[i]] += 1
    cov = counts > 0
    hole = np.zeros(len(prob), bool)
    hole[_Morphology(NSIDE, len(prob)).closure(np.flatnonzero(cov), r)] = True
    hole &= ~cov
    img = np.full(len(prob), np.nan)
    img[cand] = 0
    img[cov] = np.minimum(counts[cov], 3)
    img[hole & cand] = -1
    img[hole & ~cand] = -2
    return img


def show(img, rot, ax_index, n, title, reso=4.0, cmap=None, vmin=-2.5, vmax=3.5):
    if cmap is None:
        cmap = ListedColormap([c for _, c, _ in CLASSES])
    cmap.set_bad("white")
    hp.gnomview(
        img,
        rot=rot,
        nest=True,
        reso=reso,
        xsize=520,
        sub=(1, n, ax_index),
        title=title,
        cmap=cmap,
        min=vmin,
        max=vmax,
        cbar=False,
        notext=True,
        badcolor="white",
        fig=plt.gcf().number,
    )
    plt.gca().title.set_fontsize(11)


def legend(classes, ncol):
    plt.gcf().legend(
        handles=[Patch(color=c, label=lab) for _, c, lab in classes],
        loc="lower center",
        ncol=ncol,
        frameon=False,
        fontsize=10,
    )


def peak(prob):
    lon, lat = hp.pix2ang(NSIDE, int(np.argmax(prob)), nest=True, lonlat=True)
    return lon, lat


def fig_maps(configs, name, case=CASE):
    prob, fps, mf = load(case)
    r = hole_radius(fps)
    plt.figure(figsize=(4.2 * len(configs), 5.1))
    for j, (title, variant, w) in enumerate(configs):
        sel, _ = VARIANTS[variant](prob, fps, mf, NSIDE, w)
        d = coverage_diagnostics(prob, fps, sel, NSIDE, r)
        stats = f"P = {d['p_union']:.3f}, holes = {d['hole_mass_reachable']:.3f}"
        show(
            class_map(prob, fps, sel, r),
            peak(prob),
            j + 1,
            len(configs),
            f"{title}\n{stats}",
        )
    legend(CLASSES, 6)
    plt.subplots_adjust(bottom=0.12, top=0.88, wspace=0.03)
    plt.savefig(OUT / name, dpi=110)
    plt.close()


def created_pixels(g, c):
    """Pixels that become holes if candidate ``c`` is added (as in exact)."""
    fp, r, morph = g.fp[c], g.r, g.morph
    local, sizes = morph.dilate(fp, 4 * r, layers=True)
    window = local[: sizes[2 * r]]
    is_tile = np.arange(len(local)) < len(fp)
    closed = morph.closure(local[(g.counts[local] > 0) | is_tile], r)
    inside = np.zeros(len(g.p), bool)
    inside[closed] = True
    w_in = window[inside[window]]
    in_fp = np.zeros(len(g.p), bool)
    in_fp[fp] = True
    return w_in[(g.counts[w_in] == 0) & ~in_fp[w_in] & ~g.hole[w_in]]


def fig_mechanism(name="mechanism.png"):
    """State after a few picks; the candidate that fills a hole best, and the
    candidate that would create the most hole probability."""
    case = {
        "map": "bayestar.multiorder.fits",
        "family": "toy",
        "k": 1.1,
        "rot": 1,
        "budget": 1,
    }
    prob, fps, _ = load(case)
    g = HoleAwareGreedy(prob, fps, NSIDE, BETA_PER_WEIGHT, hole_radius(fps))
    g.run({"s": 6, "m": 4, "l": 2})
    p = g.p
    best_fill, best_create = (0, None), (0, None)
    for c, fp in enumerate(g.fp):
        new = g.counts[fp] == 0
        if not new.any() or (~new).all():
            continue
        fill = p[fp][new & g.hole[fp]].sum()
        if fill > best_fill[0]:
            best_fill = (fill, c)
        if (~new).any():
            created = p[created_pixels(g, c)].sum()
            if created > best_create[0]:
                best_create = (created, c)
    base = np.full(len(p), np.nan)
    for fl in fps.values():
        for fp in fl:
            base[fp] = 0
    base[g.counts > 0] = 1
    base[g.hole] = -1
    cmap = ListedColormap(
        ["#ff9f1c", "#e6e6e6", "#9ecae1", "#2ca25f", "#b8e4c9", "#c51b8a", "#f2c4de"]
    )
    classes = [
        (-1, "#ff9f1c", "hole of the current coverage"),
        (0, "#e6e6e6", "candidate area"),
        (1, "#9ecae1", "covered"),
        (2, "#2ca25f", "N_hole: new pixels in a hole (bonus)"),
        (3, "#b8e4c9", "other new pixels"),
        (4, "#c51b8a", "H_created: holes it would create (malus)"),
        (5, "#f2c4de", "new pixels of that tile"),
    ]
    plt.figure(figsize=(9.2, 5.9))
    for j, (c, label, value) in enumerate(
        [
            (best_fill[1], "tile that fills a hole", best_fill[0]),
            (best_create[1], "tile that would leave a gap", best_create[0]),
        ]
    ):
        img = base.copy()
        fp = g.fp[c]
        new = fp[g.counts[fp] == 0]
        if j == 0:
            img[new] = 3
            img[new[g.hole[new]]] = 2
            text = f"N_hole = {value:.4f}"
        else:
            img[new] = 5
            img[created_pixels(g, c)] = 4
            text = f"H_created = {value:.4f}"
        lon, lat = hp.pix2ang(NSIDE, int(fp[len(fp) // 2]), nest=True, lonlat=True)
        show(
            img,
            (lon, lat),
            j + 1,
            2,
            f"{label} ({text})",
            reso=1.6,
            cmap=cmap,
            vmin=-1.5,
            vmax=5.5,
        )
    legend(classes, 3)
    plt.subplots_adjust(bottom=0.22, top=0.93, wspace=0.03)
    plt.savefig(OUT / name, dpi=110)
    plt.close()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_mechanism()
    fig_maps(
        [
            ("plain greedy (w = 0)", "default", 0.0),
            ("previous version (w = 1)", "current", 1.0),
            ("new default (w = 1)", "default", 1.0),
        ],
        "maps_methods.png",
    )
    fig_maps(
        [(f"new method, w = {w:g}", "default", w) for w in (0.0, 0.5, 1.0, 2.0)],
        "maps_weight.png",
    )
    print("figures written to", OUT)
