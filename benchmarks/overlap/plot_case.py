"""Plot one preselection: tiles, covered area, reachable / structural holes."""

import sys

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import bench
import matplotlib.pyplot as plt
import numpy as np
from variants import VARIANTS

from m4opt._cli._preselection import _Morphology


def plot(case, configs, out):
    nside = case["nside"]
    prob = bench.load_map(case["map"], nside)
    fps = bench.case_footprints(
        case["map"], case["family"], case["k"], case["rot"], nside, prob
    )
    budget0, r_deg = bench.FAMILIES[case["family"]]
    mf = {n: budget0[n] * case["budget"] for n in fps}
    r_px = max(1, round(r_deg / np.sqrt(41252.96 / (12 * nside**2))))
    cu = np.zeros(len(prob), bool)
    for fl in fps.values():
        for fp in fl:
            cu[fp] = True
    ipk = np.argmax(prob)
    lon, lat = hp.pix2ang(nside, ipk, nest=True, lonlat=True)
    fig = plt.figure(figsize=(6 * len(configs), 6))
    for j, (label, variant, w) in enumerate(configs):
        sel, _ = VARIANTS[variant](prob, fps, mf, nside, w)
        counts = np.zeros(len(prob), int)
        for n, fl in fps.items():
            for i in sel[n]:
                counts[fl[i]] += 1
        cov = counts > 0
        closed = _Morphology(nside, len(prob)).closure(np.flatnonzero(cov), r_px)
        hole = np.zeros(len(prob), bool)
        hole[closed] = True
        hole &= ~cov
        img = np.full(len(prob), np.nan)
        img[cu] = 0.0
        img[cov] = np.minimum(counts[cov], 3)
        img[hole & cu] = -1
        img[hole & ~cu] = -2
        from matplotlib.colors import ListedColormap

        # -2 structural hole, -1 reachable hole, 0 candidate area, 1/2/3+ coverage
        cmap = ListedColormap(
            ["red", "orange", "0.85", "#9ecae1", "#3182bd", "#08306b"]
        )
        cmap.set_bad("white")
        hp.gnomview(
            img,
            rot=(lon, lat),
            nest=True,
            reso=case.get("reso", 3),
            xsize=700,
            fig=fig.number,
            sub=(1, len(configs), j + 1),
            title=label,
            cmap=cmap,
            min=-2.5,
            max=3.5,
            cbar=False,
            notext=True,
        )
    plt.savefig(out, dpi=80)


if __name__ == "__main__":
    fam, mapname, k, rot = (
        sys.argv[1],
        sys.argv[2],
        float(sys.argv[3]),
        int(sys.argv[4]),
    )
    case = {
        "map": mapname,
        "family": fam,
        "k": k,
        "rot": rot,
        "budget": 1,
        "nside": 256,
    }
    if len(sys.argv) > 6:
        case["reso"] = float(sys.argv[6])
    cfg = [("greedy0", "old", 0.0)] + bench.parse_configs(sys.argv[7:] or ["current:1"])
    plot(case, cfg, sys.argv[5])
